//! Type representation and bidirectional type inference.
//!
//! Types are interned [`TypeId`]s wrapping [`TypeData`]. Inference variables
//! ([`InferVar`]) are stored in a union-find table ([`InPlaceUnificationTable`]
//! from the `ena` crate) and carry a *constraint* ([`InferValue`]) that records
//! what kind of type they are allowed to be bound to (integer-ish, float, or
//! anything). [`Env`] drives inference over the AST: [`Env::infer_expr`]
//! synthesizes a type for each expression while [`Env::check_expr`] checks one
//! against an expected type, emitting [`Diagnostic`]s through the salsa
//! accumulator when they disagree. [`Env::zonk`] finally replaces every
//! remaining inference variable with a concrete default type.

use std::{collections::HashMap, marker::PhantomData};

use ena::unify::{InPlaceUnificationTable, NoError};
use salsa::{Accumulator, Database};

use crate::{
    ast::{ExprData, ExprId, Ident, PatternData, PatternId, Span},
    bytecode::{self, Type::UInt8},
    diagnostic::Diagnostic,
    input::Source,
    resolve::{self, Item, parse_fn_signature},
};

/// An interned reference to a [`TypeData`] node.
///
/// Interning makes type equality cheap (pointer-like `Copy` handles) and lets
/// types participate in salsa memoization.
#[salsa::interned(debug)]
pub struct TypeId {
    #[returns(clone)]
    pub data: TypeData<'db>,
}

impl<'a> TypeId<'a> {
    /// Renders this type as a human-readable string, for diagnostics.
    pub fn to_string(self, db: &dyn Database) -> String {
        self.data(db).to_string(db)
    }
}

use ena::unify::{UnifyKey, UnifyValue};

/// A key into the inference union-find table, representing a single type
/// variable. The index is only meaningful within one [`Env`].
#[derive(Debug, Hash, Eq, PartialEq, Clone, Copy, salsa::SalsaValue)]
pub struct InferVar<'db>(pub u32, pub PhantomData<&'db ()>);

/// The value attached to an [`InferVar`] in the union-find table.
///
/// Besides the final binding ([`Bound`]), a variable carries a *constraint*
/// that restricts what it may later be bound to:
///
/// - [`Numeric`]: integer-like values only (rejects `bool`).
/// - [`Float`]: floating-point types only (rejects `bool` and integers).
/// - [`Unbound`]: no restriction.
///
/// The constraint lattice is implemented in [`UnifyValue`]: `Numeric` and
/// `Float` unify to `Float`, and anything unifies with `Bound(t)` to `Bound(t)`.
#[derive(Clone, Debug, PartialEq)]
pub enum InferValue<'db> {
    Unbound,
    Numeric,
    Float,
    Bound(TypeId<'db>),
}

impl<'db> UnifyKey for InferVar<'db> {
    type Value = InferValue<'db>;

    fn index(&self) -> u32 {
        self.0
    }
    fn from_index(u: u32) -> Self {
        InferVar(u, PhantomData)
    }
    fn tag() -> &'static str {
        "InferVar"
    }
}

impl<'db> UnifyValue for InferValue<'db> {
    type Error = NoError;

    /// Combines the values of two unified variables.
    ///
    /// Structural checking of the bound types themselves happens in
    /// [`Env::coerce_into`], not here; the `Bound`/`Bound` case therefore only
    /// ever sees variables that were already known to be equal.
    fn unify_values(value1: &Self, value2: &Self) -> Result<Self, Self::Error> {
        match (value1, value2) {
            // If either is bound, the result is bound.
            // (Structural checking happens in `Env::unify`, not here).
            (InferValue::Bound(t1), InferValue::Bound(t2)) => {
                assert_eq!(t1, t2);
                Ok(InferValue::Bound(*t1))
            }
            (InferValue::Bound(t), _) | (_, InferValue::Bound(t)) => Ok(InferValue::Bound(*t)),
            // If either is constrained to be numeric, propagate the constraint.
            (InferValue::Float, InferValue::Numeric) | (InferValue::Numeric, InferValue::Float) => {
                Ok(InferValue::Float)
            }
            (InferValue::Numeric, _) | (_, InferValue::Numeric) => Ok(InferValue::Numeric),
            (InferValue::Float, _) | (_, InferValue::Float) => Ok(InferValue::Float),
            (InferValue::Unbound, InferValue::Unbound) => Ok(InferValue::Unbound),
        }
    }
}

/// The actual structure of a type.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub enum TypeData<'db> {
    /// Poison type produced by earlier errors; coerces into everything.
    Error,

    /// An unresolved inference variable.
    Infer(InferVar<'db>),

    /// A built-in type (`int64`, `bool`, ...).
    Primitive(bytecode::Type),
    /// The type of a `a..b` range expression, laid out as `{start, end}`.
    Range,
    /// A function type with the given signature.
    Fn(FnSig<'db>),
    /// `*T` or `*mut T`; the `bool` records mutability.
    Ptr(TypeId<'db>, bool),
    /// `[]T` or `[]mut T`, laid out as `{ptr, len}`.
    Slice(TypeId<'db>, bool),
    /// A tuple type; the unit type `()` is `Tuple(vec![])`.
    Tuple(Vec<TypeId<'db>>),
    /// A reference to a user-defined `struct` by name.
    Var(Ident<'db>),
    /// A fixed-size array `[N; T]`.
    Array(usize, TypeId<'db>),
}

impl<'db> TypeData<'db> {
    /// Interns this type node and returns it as a [`TypeId`].
    pub fn wrap(self, db: &'db dyn Database) -> TypeId<'db> {
        TypeId::new(db, self)
    }

    /// Renders this type as a human-readable string, for diagnostics.
    pub fn to_string(&self, db: &'db dyn Database) -> String {
        match self {
            TypeData::Error => format!("{:?}", self),
            TypeData::Infer(infer_var) => format!("?{}", infer_var.index()),
            TypeData::Primitive(tp) => format!("{:?}", tp),
            TypeData::Range => "Range".to_string(),
            TypeData::Fn(fn_sig) => {
                format!(
                    "fn({}) -> {}",
                    fn_sig
                        .args
                        .iter()
                        .map(|t| t.to_string(db))
                        .collect::<Vec<String>>()
                        .join(", "),
                    fn_sig.ret.to_string(db)
                )
            }
            TypeData::Ptr(tp, true) => format!("*mut {}", tp.to_string(db)),
            TypeData::Ptr(tp, false) => format!("*{}", tp.to_string(db)),
            TypeData::Slice(tp, true) => format!("[]mut {}", tp.to_string(db)),
            TypeData::Slice(tp, false) => format!("[]{}", tp.to_string(db)),
            TypeData::Tuple(tps) => format!(
                "({})",
                tps.iter()
                    .map(|t| t.to_string(db))
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
            TypeData::Var(ident) => ident.text(db).clone(),
            TypeData::Array(n, tp) => format!("[{}]{}", n, tp.to_string(db)),
        }
    }
}

impl<'db> TypeId<'db> {
    /// Computes the memory layout (size, alignment, fields) of this type.
    ///
    /// Used by the lowerer and codegen; every inference variable must already
    /// have been resolved (zonked) by this point.
    pub(crate) fn layout(&self, db: &dyn Database, sf: Source) -> bytecode::Layout {
        match self.data(db) {
            r @ (TypeData::Error | TypeData::Infer(_)) => panic!("{:?}", r),
            TypeData::Primitive(tp) => bytecode::Layout::primitive(tp),
            TypeData::Range => bytecode::Layout::strct(&[
                bytecode::Layout::primitive(bytecode::Type::UInt64),
                bytecode::Layout::primitive(bytecode::Type::UInt64),
            ]),
            TypeData::Fn(_) => bytecode::Layout::ptr(),
            TypeData::Ptr(_, _) => bytecode::Layout::ptr(),
            TypeData::Slice(_, _) => bytecode::Layout::strct(&[
                bytecode::Layout::ptr(),
                bytecode::Layout::primitive(bytecode::Type::UInt64),
            ]),
            TypeData::Tuple(items) => bytecode::Layout::strct(
                &items.iter().map(|tp| tp.layout(db, sf)).collect::<Vec<_>>()[..],
            ),
            TypeData::Var(tv) => {
                let fields = struct_fields(db, sf, tv)
                    .unwrap_or_else(|| panic!("type '{}' is not a struct", tv.text(db)));
                let mut fields = fields
                    .iter()
                    .map(|(_, (id, tp))| (id, tp))
                    .collect::<Vec<_>>();
                fields.sort_by_key(|(id, _)| **id);
                bytecode::Layout::strct(
                    &fields
                        .iter()
                        .map(|(_, tp)| tp.layout(db, sf))
                        .collect::<Vec<_>>()[..],
                )
            }
            TypeData::Array(n, tp) => bytecode::Layout::array(n, tp.layout(db, sf)),
        }
    }
}

/// Looks up the fields of a user-defined struct, mapping each field name to
/// its declaration index and type, or `None` if `tv` does not name a struct.
pub fn struct_fields<'a>(
    db: &'a dyn Database,
    sf: Source,
    tv: Ident<'a>,
) -> Option<HashMap<Ident<'a>, (usize, TypeId<'a>)>> {
    match resolve::get_item(db, sf, tv) {
        Some(Item::Type { def, .. }) => Some(
            def.fields(db)
                .into_iter()
                .enumerate()
                .map(|(id, (name, tp))| (name, (id, tp)))
                .collect(),
        ),
        _ => None,
    }
}

/// The parameter and return types of a function.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub struct FnSig<'db> {
    pub args: Vec<TypeId<'db>>,
    pub ret: TypeId<'db>,
}

/// The outcome of type-checking one function (or top-level expression):
/// every expression mapped to its (zonked) inferred type.
#[derive(Debug, PartialEq, Clone, salsa::SalsaValue)]
pub struct InferenceResult<'db> {
    pub type_map: HashMap<ExprId<'db>, TypeId<'db>>,
}

/// The mutable state of a single type-checking pass over one scope tree.
///
/// Holds the lexical scopes, the inference union-find table, the
/// expression-to-type map being built up, and diagnostics are emitted through
/// the salsa accumulator using [`Env::source`].
pub struct Env<'a> {
    scopes: Vec<HashMap<Ident<'a>, VarBinding<'a>>>,
    unif_table: InPlaceUnificationTable<InferVar<'a>>,
    source: Source,
    type_map: HashMap<ExprId<'a>, TypeId<'a>>,
    db: &'a dyn Database,
}

impl Diagnostic {
    /// Reported when an expression's inferred type cannot be coerced into the
    /// expected type.
    pub fn type_mismatch(
        db: &dyn Database,
        span: Span,
        exp: TypeId,
        got: TypeId,
        source: Source,
    ) -> Diagnostic {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type mismatch: expected {}, found {}",
                exp.to_string(db),
                got.to_string(db)
            ),
        )
    }

    /// Reported when a call provides fewer arguments than the signature
    /// requires. `id` is the 1-based position of the missing argument.
    pub fn missing_argument(
        db: &dyn Database,
        id: usize,
        span: Span,
        tp: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("missing arg #{} of type {}", id, tp.to_string(db)),
        )
    }

    /// Reported when a call provides more arguments than the signature accepts.
    pub fn unexpected_argument(db: &dyn Database, id: usize, span: Span, source: Source) -> Self {
        Diagnostic::error(db, source, span, format!("unexpected arg #{}", id))
    }

    /// Reported when a variable is used that is not in scope and not a known
    /// top-level item.
    pub fn unbound_var(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unbound variable: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal or type annotation names something
    /// that is not a struct.
    pub fn unknown_struct(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unknown struct: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal initializes the same field twice.
    pub fn duplicate_field(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("duplicate field: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal omits a field.
    pub fn missing_field(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("missing field: {}", name.text(db)),
        )
    }

    /// Reported when a field access names a field the type does not have.
    pub fn no_field_on_type(
        db: &dyn Database,
        span: Span,
        name: Ident,
        tp: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "no field named {} on type {}",
                name.text(db),
                tp.to_string(db)
            ),
        )
    }

    /// Reported when something that is not a function is called.
    pub fn not_a_function(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression is not a function and cannot be called".to_string(),
        )
    }

    /// Reported when assigning to an immutable binding.
    pub fn cannot_assign(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be mutated".to_string(),
        )
    }

    /// Reported when indexing into a type that is neither array nor slice.
    pub fn cannot_index(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be indexed".to_string(),
        )
    }

    /// Reported when an index expression's index is neither an integer nor a
    /// range.
    pub fn cannot_index_with(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be used as an index".to_string(),
        )
    }

    /// Reported when dereferencing a non-pointer.
    pub fn cannot_dereference(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be dereferenced".to_string(),
        )
    }

    /// Reported when a tuple pattern does not match the arity of the value
    /// being bound.
    pub fn unexpected_tuple(
        db: &dyn Database,
        span: Span,
        n: usize,
        tp: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "expected {}, but this matches a {}-element tuple",
                tp.to_string(db),
                n
            ),
        )
    }

    /// Reported when an `if` without an `else` is used in a value position
    /// where its type is not unit.
    pub fn missing_else_branch(db: &dyn Database, span: Span, tp: TypeId, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("missing else branch of type {}", tp.to_string(db)),
        )
    }

    /// Reported when a cast between two types is not allowed. Only
    /// primitive-to-primitive, pointer-to-pointer, and array-to-slice/pointer
    /// conversions are supported.
    pub fn invalid_cast(
        db: &dyn Database,
        span: Span,
        from: TypeId,
        to: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "cannot cast from {} to {}",
                from.to_string(db),
                to.to_string(db)
            ),
        )
    }
}

impl<'a> Env<'a> {
    pub fn new(db: &'a dyn Database, source: Source) -> Self {
        let scopes = vec![HashMap::new()];
        Self {
            scopes,
            source,
            unif_table: InPlaceUnificationTable::new(),
            type_map: HashMap::new(),
            db,
        }
    }

    /// Creates an inference variable constrained to integer-like types.
    pub fn new_numeric_var(&mut self) -> TypeId<'a> {
        let var = self.unif_table.new_key(InferValue::Numeric);
        TypeData::Infer(var).wrap(self.db)
    }

    /// Creates an inference variable constrained to floating-point types.
    pub fn new_float_var(&mut self) -> TypeId<'a> {
        let var = self.unif_table.new_key(InferValue::Float);
        TypeData::Infer(var).wrap(self.db)
    }

    /// Creates a completely unconstrained inference variable.
    pub fn new_unbound_var(&mut self) -> TypeId<'a> {
        let var = self.unif_table.new_key(InferValue::Unbound);
        TypeData::Infer(var).wrap(self.db)
    }

    /// Runs `f` in a fresh lexical scope, discarding any bindings made inside
    /// it afterwards.
    pub fn with_scope<F, R>(&mut self, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        self.scopes.push(HashMap::new());
        let r = f(self);
        self.scopes.pop();
        r
    }

    /// Binds an inference variable to a concrete type, returning `false` if
    /// the variable's constraint forbids it.
    ///
    /// The constraint check is what rejects, e.g., using an integer literal
    /// where a `bool` is expected (`if 1 { ... }`) or passing a float where an
    /// integer is expected (`f(1.5)` for `f(x: int64)`); without it those
    /// programs slip through type checking and crash codegen instead.
    fn bind_var(&mut self, var: InferVar<'a>, ty: TypeId<'a>) -> bool {
        // TODO: occurs check
        match (self.unif_table.probe_value(var), ty.data(self.db)) {
            // Binding to another inference variable is always fine, and
            // unconstrained variables accept anything.
            (_, TypeData::Infer(_)) | (InferValue::Unbound, _) => (),
            // A constrained variable binds only to arithmetic primitives that
            // satisfy its constraint; `bool` and composite types are rejected.
            (InferValue::Numeric, TypeData::Primitive(tp)) if tp.is_numeric() => (),
            (InferValue::Float, TypeData::Primitive(tp)) if tp.is_float() => (),
            _ => return false,
        }
        self.unif_table
            .unify_var_value(var, InferValue::Bound(ty))
            .is_ok()
    }

    /// Checks that a value of type `from` can be used where `into` is
    /// expected, unifying inference variables along the way.
    ///
    /// Returns `false` on a genuine mismatch (the caller reports a diagnostic).
    /// `Error` types coerce into anything so that one error does not cascade
    /// into spurious follow-up errors. Function arguments are checked
    /// contravariantly and return types covariantly.
    pub fn coerce_into(&mut self, from: TypeId<'a>, into: TypeId<'a>) -> bool {
        let db = self.db;
        match (
            self.weak_resolve(from).data(db),
            self.weak_resolve(into).data(db),
        ) {
            (_, TypeData::Error) | (TypeData::Error, _) => true,
            (TypeData::Primitive(tp1), TypeData::Primitive(tp2)) => tp1 == tp2,
            (TypeData::Range, TypeData::Range) => true,
            (TypeData::Infer(v1), TypeData::Infer(v2)) => {
                self.unif_table.unify_var_var(v1, v2).is_ok()
            }

            (TypeData::Infer(var), _) => self.bind_var(var, into),
            (_, TypeData::Infer(var)) => self.bind_var(var, from),
            (TypeData::Var(id1), TypeData::Var(id2)) => id1 == id2,
            (TypeData::Tuple(tps1), TypeData::Tuple(tps2)) => {
                tps1.len() == tps2.len()
                    && tps1
                        .into_iter()
                        .zip(tps2)
                        .all(|(tp1, tp2)| self.coerce_into(tp1, tp2))
            }
            (TypeData::Ptr(tp1, is_mut1), TypeData::Ptr(tp2, is_mut2)) => {
                (!is_mut2 || is_mut1)
                    && self.coerce_into(tp1, tp2)
                    && (!is_mut2 || self.coerce_into(tp2, tp1))
            }
            (TypeData::Slice(tp1, is_mut1), TypeData::Slice(tp2, is_mut2)) => {
                (!is_mut2 || is_mut1)
                    && self.coerce_into(tp1, tp2)
                    && (!is_mut2 || self.coerce_into(tp2, tp1))
            }
            (TypeData::Array(n1, tp1), TypeData::Array(n2, tp2)) => {
                n1 == n2 && self.coerce_into(tp1, tp2) && self.coerce_into(tp2, tp1)
            }
            (
                TypeData::Fn(FnSig {
                    args: args1,
                    ret: ret1,
                }),
                TypeData::Fn(FnSig {
                    args: args2,
                    ret: ret2,
                }),
            ) => {
                args1.len() == args2.len()
                    && args1
                        .into_iter()
                        .zip(args2)
                        .all(|(arg1, arg2)| self.coerce_into(arg2, arg1))
                    && self.coerce_into(ret1, ret2)
            }
            _ => false,
        }
    }

    /// Follows chains of bound inference variables until a non-`Infer` type
    /// (or an unbound variable) is reached.
    pub fn weak_resolve(&mut self, mut tp: TypeId<'a>) -> TypeId<'a> {
        while let TypeData::Infer(var) = tp.data(self.db) {
            match self.unif_table.probe_value(var) {
                InferValue::Bound(bound_tp) => {
                    tp = bound_tp;
                }
                _ => break,
            }
        }
        tp
    }

    /// Infers the type of `e`, recursing into subexpressions and accumulating
    /// diagnostics for anything ill-typed. Returns the type together with
    /// whether the expression is mutable (only relevant for assignment).
    pub fn infer_expr(&mut self, e: ExprId<'a>) -> (TypeId<'a>, bool) {
        let db = self.db;
        let (tp, is_mut) = match e.data(db) {
            ExprData::Int(_) => (self.new_numeric_var(), false),
            ExprData::Float(_) => (self.new_float_var(), false),
            ExprData::Char(_) => (TypeData::Primitive(UInt8).wrap(db), false),
            ExprData::Str(s) => {
                let n = s.text(db).len();
                (
                    TypeData::Array(n + 1, TypeData::Primitive(UInt8).wrap(db)).wrap(db),
                    false,
                )
            }
            ExprData::Binop(op, expr, expr1) => {
                use crate::common::Binop::*;
                let tp = match op {
                    Add | Sub | Mul | Div | Mod => {
                        let tp = self.new_numeric_var();
                        self.check_expr(expr, tp, false);
                        self.check_expr(expr1, tp, false);
                        tp
                    }
                    Eq | Lt | NEq | Gt | Le | Ge => {
                        // Comparisons accept any two operands of the same
                        // type, including `bool`, so the shared type variable
                        // must stay unconstrained.
                        let tp = self.new_unbound_var();
                        self.check_expr(expr, tp, false);
                        self.check_expr(expr1, tp, false);
                        TypeData::Primitive(bytecode::Type::Bool).wrap(db)
                    }
                    And | Or => {
                        self.check_expr(
                            expr,
                            TypeData::Primitive(bytecode::Type::Bool).wrap(db),
                            false,
                        );
                        self.check_expr(
                            expr1,
                            TypeData::Primitive(bytecode::Type::Bool).wrap(db),
                            false,
                        );
                        TypeData::Primitive(bytecode::Type::Bool).wrap(db)
                    }
                };
                (tp, false)
            }
            ExprData::Unop(op, expr) => {
                use crate::common::Unop::*;
                let tp = match op {
                    Neg => {
                        let tp = self.new_numeric_var();
                        self.check_expr(expr, tp, false);
                        tp
                    }
                    Not => {
                        self.check_expr(
                            expr,
                            TypeData::Primitive(bytecode::Type::Bool).wrap(db),
                            false,
                        );
                        TypeData::Primitive(bytecode::Type::Bool).wrap(db)
                    }
                };
                (tp, false)
            }
            ExprData::Let(pat, e1, e2) => {
                let (tp1, _) = self.infer_expr(e1);
                self.with_scope(|env| {
                    let bindings = env.check_pat(pat, tp1);
                    env.extend(bindings);
                    env.infer_expr(e2)
                })
            }
            ExprData::Var(x) => match self.get_var(x) {
                Some(VarBinding { tp, is_mut }) => (tp, is_mut),
                None => {
                    Diagnostic::unbound_var(db, e.span(db), x, self.source).accumulate(db);
                    (TypeData::Error.wrap(db), true)
                }
            },
            ExprData::FnCall(fn_expr, exprs) => {
                let (tp, _) = self.infer_expr(fn_expr);
                let sig = match tp.data(db) {
                    TypeData::Fn(sig) => sig,
                    TypeData::Error => return (TypeData::Error.wrap(db), true),
                    _ => {
                        Diagnostic::not_a_function(db, fn_expr.span(db), self.source)
                            .accumulate(db);
                        return (TypeData::Error.wrap(db), true);
                    }
                };
                let mut tp_args = sig.args.into_iter();
                let mut id = 0;
                for e in exprs {
                    id += 1;
                    let exp_tp = match tp_args.next() {
                        Some(tp) => tp,
                        None => {
                            Diagnostic::unexpected_argument(db, id, e.span(db), self.source)
                                .accumulate(db);
                            continue;
                        }
                    };
                    self.check_expr(e, exp_tp, false);
                }
                if let Some(tp) = tp_args.next() {
                    // `id` counts the arguments provided, so the first missing
                    // one sits at position `id + 1`.
                    Diagnostic::missing_argument(db, id + 1, e.span(db), tp, self.source)
                        .accumulate(db);
                }
                (sig.ret, false)
            }
            ExprData::Error => (TypeData::Error.wrap(db), true),
            ExprData::If(cond, th, el) => {
                self.check_expr(
                    cond,
                    TypeData::Primitive(bytecode::Type::Bool).wrap(db),
                    false,
                );
                let (tp, _) = self.infer_expr(th);
                if let Some(el) = el {
                    self.check_expr(el, tp, false);
                } else {
                    if !self.coerce_into(tp, TypeData::Tuple(vec![]).wrap(db)) {
                        Diagnostic::missing_else_branch(db, e.span(db), tp, self.source)
                            .accumulate(db)
                    }
                }
                (tp, false)
            }
            ExprData::While(cond, body) => {
                self.check_expr(
                    cond,
                    TypeData::Primitive(bytecode::Type::Bool).wrap(db),
                    false,
                );
                self.infer_expr(body);
                (TypeData::Tuple(vec![]).wrap(db), false)
            }
            ExprData::Assign(e1, e2) => {
                let (tp, is_mut) = self.infer_expr(e1);
                if !is_mut {
                    Diagnostic::cannot_assign(db, e1.span(db), self.source).accumulate(db);
                }
                self.check_expr(e2, tp, false);
                (TypeData::Tuple(vec![]).wrap(db), false)
            }
            ExprData::Deref(e) => match self.infer_expr(e).0.data(db) {
                TypeData::Ptr(tp, is_mut) => (tp, is_mut),
                _ => {
                    Diagnostic::cannot_dereference(db, e.span(db), self.source).accumulate(db);
                    (TypeData::Error.wrap(db), true)
                }
            },
            ExprData::AddressOf(e) => {
                let (tp, is_mut) = self.infer_expr(e);
                (TypeData::Ptr(tp, is_mut).wrap(db), false)
            }
            ExprData::Tuple(exprs) => {
                let tps = exprs.into_iter().map(|e| self.infer_expr(e).0).collect();
                (TypeData::Tuple(tps).wrap(db), false)
            }
            ExprData::Bool(_) => (TypeData::Primitive(bytecode::Type::Bool).wrap(db), false),
            ExprData::Seq(e1, e2) => {
                self.infer_expr(e1);
                self.infer_expr(e2)
            }
            ExprData::Struct(name, mut items) => {
                let tp = match struct_fields(db, self.source, name) {
                    Some(fields) => {
                        for (field, tp) in fields {
                            let mut iter = items.extract_if(.., |(name, _)| *name == field);
                            match (iter.next(), iter.next()) {
                                (Some((_, expr)), None) => {
                                    self.check_expr(expr, tp.1, false);
                                }
                                (Some(_), Some(_)) => {
                                    Diagnostic::duplicate_field(db, e.span(db), field, self.source)
                                        .accumulate(db);
                                }
                                (None, _) => {
                                    Diagnostic::missing_field(db, e.span(db), field, self.source)
                                        .accumulate(db);
                                }
                            }
                        }
                        TypeData::Var(name).wrap(db)
                    }
                    None => {
                        Diagnostic::unknown_struct(db, e.span(db), name, self.source)
                            .accumulate(db);
                        TypeData::Error.wrap(db)
                    }
                };
                (tp, false)
            }
            ExprData::Field(expr, ident) => {
                let (tp, is_mut) = self.infer_expr(expr);
                match self.weak_resolve(tp).data(db) {
                    TypeData::Error => (TypeData::Error.wrap(db), true),
                    TypeData::Var(tv) => {
                        if let Some(tp) = struct_fields(db, self.source, tv)
                            .and_then(|fields| fields.get(&ident).copied())
                        {
                            (tp.1, is_mut)
                        } else {
                            Diagnostic::no_field_on_type(db, e.span(db), ident, tp, self.source)
                                .accumulate(db);
                            (TypeData::Error.wrap(db), true)
                        }
                    }
                    TypeData::Slice(_, _) if ident.text(db) == "len" => {
                        (TypeData::Primitive(bytecode::Type::UInt64).wrap(db), false)
                    }
                    _ => {
                        Diagnostic::no_field_on_type(db, e.span(db), ident, tp, self.source)
                            .accumulate(db);
                        (TypeData::Error.wrap(db), true)
                    }
                }
            }
            ExprData::Array(exprs) => {
                if exprs.is_empty() {
                    (TypeData::Tuple(vec![]).wrap(db), false)
                } else {
                    let n = exprs.len();
                    let mut iter = exprs.into_iter();
                    // The first element determines the element type; the rest
                    // are checked against it. (`swap_remove(0)` would scramble
                    // the order and infer one element twice.)
                    let first_expr = iter.next().unwrap();
                    let (tp, _) = self.infer_expr(first_expr);
                    for e in iter {
                        self.check_expr(e, tp, false);
                    }
                    (TypeData::Array(n, tp).wrap(db), false)
                }
            }
            ExprData::Index(e1, e2) => {
                let (tp, is_mut) = self.infer_expr(e1);
                let (tp, is_mut) = match self.weak_resolve(tp).data(db) {
                    TypeData::Error => (TypeData::Error.wrap(db), true),
                    TypeData::Slice(tp, is_mut) => (tp, is_mut),
                    TypeData::Array(_, tp) => (tp, is_mut),
                    _ => {
                        Diagnostic::cannot_index(db, e1.span(db), self.source).accumulate(db);
                        (TypeData::Error.wrap(db), true)
                    }
                };
                let idx_tp = self.infer_expr(e2).0;
                match self.weak_resolve(idx_tp).data(db) {
                    TypeData::Error => (TypeData::Error.wrap(db), true),
                    TypeData::Range => (TypeData::Slice(tp, is_mut).wrap(db), false),
                    TypeData::Primitive(bytecode::Type::UInt64) => (tp, is_mut),
                    TypeData::Infer(var) => {
                        self.bind_var(var, TypeData::Primitive(bytecode::Type::UInt64).wrap(db));
                        (tp, is_mut)
                    }
                    _ => {
                        Diagnostic::cannot_index_with(db, e2.span(db), self.source).accumulate(db);
                        (TypeData::Error.wrap(db), true)
                    }
                }
            }
            ExprData::Range(e1, e2) => {
                self.check_expr(
                    e1,
                    TypeData::Primitive(bytecode::Type::UInt64).wrap(db),
                    false,
                );
                self.check_expr(
                    e2,
                    TypeData::Primitive(bytecode::Type::UInt64).wrap(db),
                    false,
                );
                (TypeData::Range.wrap(db), false)
            }
            ExprData::Cast(expr, tp) => {
                let (from, _) = self.infer_expr(expr);
                let from = self.weak_resolve(from);
                let to = self.weak_resolve(tp);
                let result = match (from.data(db), to.data(db)) {
                    (TypeData::Error, _) | (_, TypeData::Error) => TypeData::Error.wrap(db),
                    // Primitive-to-primitive: smart conversion à la C/Rust.
                    (TypeData::Primitive(_), TypeData::Primitive(_)) => tp,
                    // Pointers convert to any other pointer type.
                    (TypeData::Ptr(..), TypeData::Ptr(..)) => tp,
                    // Arrays smart-cast to slices or to pointers to their
                    // first element, and slices to slices of the same
                    // element type.
                    (TypeData::Array(_, elem_from), TypeData::Slice(elem_to, _))
                    | (TypeData::Array(_, elem_from), TypeData::Ptr(elem_to, _))
                    | (TypeData::Slice(elem_from, _), TypeData::Slice(elem_to, _))
                        if self.coerce_into(elem_from, elem_to)
                            && self.coerce_into(elem_to, elem_from) =>
                    {
                        tp
                    }
                    // An unresolved literal (numeric or float inference
                    // variable) can be cast to any primitive; it picks its
                    // default type later.
                    (TypeData::Infer(_), TypeData::Primitive(_)) => tp,
                    // The target cannot be an inference variable: `as`
                    // targets are always concrete types from the source.
                    (_, TypeData::Infer(_)) => {
                        unreachable!("cast targets are never inference variables")
                    }
                    _ => {
                        Diagnostic::invalid_cast(db, e.span(db), from, to, self.source)
                            .accumulate(db);
                        TypeData::Error.wrap(db)
                    }
                };
                (result, false)
            }
        };
        self.type_map.insert(e, tp);
        (tp, is_mut)
    }

    /// Binds a set of pattern variables into the current scope.
    pub fn extend(&mut self, bindings: Vec<(Ident<'a>, VarBinding<'a>)>) {
        for (name, binding) in bindings {
            self.add_var(name, binding);
        }
    }

    /// Infers the type of `e` and checks it against the expected type `tp`,
    /// reporting a [`Diagnostic::type_mismatch`] if they are incompatible.
    ///
    /// When `exp_mut` is set, `e` must additionally be a mutable place.
    pub fn check_expr(&mut self, e: ExprId<'a>, tp: TypeId<'a>, exp_mut: bool) {
        let (tp_inferred, mut_inferred) = self.infer_expr(e);
        if !(self.coerce_into(tp_inferred, tp) && (!exp_mut || mut_inferred)) {
            Diagnostic::type_mismatch(self.db, e.span(self.db), tp, tp_inferred, self.source)
                .accumulate(self.db);
        }
    }

    /// Adds a single variable binding to the innermost scope.
    pub(crate) fn add_var(&mut self, arg: Ident<'a>, binding: VarBinding<'a>) {
        self.scopes.last_mut().unwrap().insert(arg, binding);
    }

    /// Looks up a variable, first in the lexical scopes (innermost first),
    /// then among top-level items (functions and statics).
    pub fn get_var(&self, x: Ident<'a>) -> Option<VarBinding<'a>> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&x))
            .cloned()
            .or_else(|| match resolve::get_item(self.db, self.source, x) {
                Some(Item::Function { def, .. }) => {
                    let sig = parse_fn_signature(self.db, *def);
                    Some(VarBinding {
                        tp: TypeData::Fn(sig.clone()).wrap(self.db),
                        is_mut: false,
                    })
                }
                Some(Item::Static { is_mut, tp }) => Some(VarBinding {
                    tp: *tp,
                    is_mut: *is_mut,
                }),
                _ => None,
            })
    }

    /// Type-checks a pattern against `tp` and returns the variable bindings
    /// it introduces. Tuple patterns must match the value's arity.
    pub fn check_pat(
        &self,
        pat: PatternId<'a>,
        tp: TypeId<'a>,
    ) -> Vec<(Ident<'a>, VarBinding<'a>)> {
        match pat.data(self.db) {
            PatternData::Wildcard => vec![],
            PatternData::Var(name, is_mut) => {
                vec![(name, VarBinding { tp, is_mut })]
            }
            PatternData::Tuple(pats) => {
                if let TypeData::Tuple(tps) = tp.data(self.db)
                    && tps.len() == pats.len()
                {
                    pats.into_iter()
                        .zip(tps)
                        .flat_map(|(pat, tp)| self.check_pat(pat, tp))
                        .collect()
                } else {
                    Diagnostic::unexpected_tuple(
                        self.db,
                        pat.span(self.db),
                        pats.len(),
                        tp,
                        self.source,
                    )
                    .accumulate(self.db);
                    vec![]
                }
            }
        }
    }

    /// Consumes the environment and zonks every recorded expression type,
    /// producing the final [`InferenceResult`].
    pub fn finish(mut self) -> InferenceResult<'a> {
        let mut type_map = self.type_map.clone();

        for tp in type_map.values_mut() {
            *tp = self.zonk(*tp);
        }
        InferenceResult { type_map }
    }

    /// Recursively replaces inference variables inside `tp` with concrete
    /// types: constrained variables become their default (`Int64`/`Float32`),
    /// unbound ones become [`TypeData::Error`].
    pub fn zonk(&mut self, tp: TypeId<'a>) -> TypeId<'a> {
        let db = self.db;
        let tp = self.weak_resolve(tp);
        match tp.data(db) {
            TypeData::Infer(id) => match self.unif_table.probe_value(id) {
                InferValue::Numeric => TypeData::Primitive(bytecode::Type::Int64).wrap(db),
                InferValue::Float => TypeData::Primitive(bytecode::Type::Float32).wrap(db),
                InferValue::Bound(tp) => self.zonk(tp),
                InferValue::Unbound => TypeData::Error.wrap(db),
            },
            TypeData::Var(_) | TypeData::Error | TypeData::Primitive(_) | TypeData::Range => tp,
            TypeData::Fn(fn_sig) => {
                let args = fn_sig.args.into_iter().map(|tp| self.zonk(tp)).collect();
                let ret = self.zonk(fn_sig.ret);
                let sig = FnSig { args, ret };
                TypeData::Fn(sig).wrap(db)
            }
            TypeData::Ptr(ptr_tp, is_mut) => TypeData::Ptr(self.zonk(ptr_tp), is_mut).wrap(db),
            TypeData::Slice(elem_tp, is_mut) => {
                TypeData::Slice(self.zonk(elem_tp), is_mut).wrap(db)
            }
            TypeData::Tuple(tps) => {
                TypeData::Tuple(tps.into_iter().map(|tp| self.zonk(tp)).collect()).wrap(db)
            }
            TypeData::Array(n, elem_tp) => TypeData::Array(n, self.zonk(elem_tp)).wrap(db),
        }
    }
}

/// A variable bound in a lexical scope: its type and mutability.
#[derive(Debug, Clone)]
pub struct VarBinding<'a> {
    tp: TypeId<'a>,
    is_mut: bool,
}
