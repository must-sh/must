//! Type representation and bidirectional type inference.
//!
//! Types are interned [`TypeId`]s wrapping [`TypeData`]. Inference variables
//! ([`InferVar`]) are stored in a union-find table ([`InPlaceUnificationTable`
//! from the `ena` crate) and carry a *constraint* ([`InferValue`]) that records
//! what kind of type they are allowed to be bound to (integer-ish, float, or
//! anything). [`Env`] drives inference over the AST: [`Env::infer_expr`]
//! synthesizes a type for each expression while [`Env::check_expr`] checks one
//! against an expected type, emitting [`Diagnostic`]s through the salsa
//! accumulator when they disagree. [`Env::zonk`] finally replaces every
//! remaining inference variable with a concrete default type.
//!
//! Named types ([`TypeData::Var`], introduced by `type Name = ...`) are
//! *nominal*: a name denotes a type of its own, and coercion into it is
//! one-way — a value of the underlying type coerces in (an integer becomes a
//! pointer, an anonymous struct becomes a named struct), but a named value
//! never coerces back out. Crossing the boundary requires an explicit `as`
//! cast. See [`Env::coerce_into`] for the full rules.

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

    /// A built-in type (`i64`, `bool`, ...).
    Primitive(bytecode::Type),
    /// The type of a `a..b` range expression, laid out as `{start, end}`.
    Range,
    /// A function type with the given signature.
    Fn(FnSig<'db>),
    /// A struct type `.{ field: type, ... }` — the type of anonymous struct
    /// literals, and the definition behind named struct types. Named struct
    /// types are nominal ([`TypeData::Var`]): an anonymous struct coerces
    /// into one, but a named struct never coerces back out.
    Struct(Vec<(Ident<'db>, TypeId<'db>)>),
    /// `[]T` or `[]mut T` — a CHERI capability, emulated as `{ptr, len}`.
    /// The `bool` records mutability (write permission).
    Slice(TypeId<'db>, bool),
    /// A tuple type; the unit type `()` is `Tuple(vec![])`.
    Tuple(Vec<TypeId<'db>>),
    /// A named type (`type Name = ...`) referenced by name. Named types are
    /// *nominal*: `Name` is a type of its own — distinct from every other
    /// name (even names with identical definitions) and from the type it is
    /// defined as. Coercion is one-way: the underlying type coerces into
    /// `Name`, but `Name` never coerces back out (an explicit `as` cast is
    /// the escape hatch). The definition is still used for layout, field
    /// lookup, and inference constraints, and [`Env::zonk`] expands named
    /// types away in the final inferred types handed to the lowerer.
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
            TypeData::Primitive(tp) => tp.name().to_string(),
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
            TypeData::Struct(fields) => format!(
                ".{{ {} }}",
                fields
                    .iter()
                    .map(|(n, t)| format!("{}: {}", n.text(db), t.to_string(db)))
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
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
            TypeData::Slice(_, _) => bytecode::Layout::strct(&[
                bytecode::Layout::ptr(),
                bytecode::Layout::primitive(bytecode::Type::UInt64),
            ]),
            TypeData::Tuple(items) => bytecode::Layout::strct(
                &items.iter().map(|tp| tp.layout(db, sf)).collect::<Vec<_>>()[..],
            ),
            TypeData::Struct(fields) => bytecode::Layout::strct(
                &fields
                    .iter()
                    .map(|(_, tp)| tp.layout(db, sf))
                    .collect::<Vec<_>>()[..],
            ),
            TypeData::Var(tv) => {
                // Named types expand to their definition; the panic is a
                // backstop — `check_type` rejects undefined and cyclic type
                // names before lowering runs.
                let expanded = expand_type(db, sf, *self)
                    .unwrap_or_else(|| panic!("type '{}' is not a defined type", tv.text(db)));
                expanded.layout(db, sf)
            }
            TypeData::Array(n, tp) => bytecode::Layout::array(n, tp.layout(db, sf)),
        }
    }
}

/// Looks up the right-hand side of a `type Name = ...` definition.
///
/// Returns `None` if `name` does not name a type definition.
pub fn named_type_tp<'a>(db: &'a dyn Database, sf: Source, name: Ident<'a>) -> Option<TypeId<'a>> {
    match resolve::get_item(db, sf, name) {
        Some(Item::Type { def, .. }) => Some(def.tp(db)),
        _ => None,
    }
}

/// Expands `tp` through any chain of `type` alias definitions until a
/// non-`Var` type is reached.
///
/// Returns `None` if the chain passes through a name that does not resolve
/// or if it is cyclic.
pub fn expand_type<'a>(db: &'a dyn Database, sf: Source, tp: TypeId<'a>) -> Option<TypeId<'a>> {
    let mut seen: Vec<Ident<'a>> = vec![];
    let mut tp = tp;
    while let TypeData::Var(id) = tp.data(db) {
        if seen.contains(&id) {
            return None;
        }
        seen.push(id);
        tp = named_type_tp(db, sf, id)?;
    }
    Some(tp)
}

/// Validates a type expression taken from source: every [`TypeData::Var`]
/// must name a type definition, and the chain of definitions must be
/// acyclic. Reports [`Diagnostic::unknown_type`] or
/// [`Diagnostic::cyclic_type`] (pointed at `span`) otherwise.
///
/// `seen` tracks the definitions on the current recursion path, so a name
/// reached twice along one path is a cycle, while a name reached from two
/// independent branches is fine.
pub fn check_type<'a>(
    db: &'a dyn Database,
    sf: Source,
    span: Span,
    tp: TypeId<'a>,
    seen: &mut Vec<Ident<'a>>,
) {
    match tp.data(db) {
        TypeData::Var(id) => {
            if seen.contains(&id) {
                Diagnostic::cyclic_type(db, span, id, sf).accumulate(db);
                return;
            }
            match named_type_tp(db, sf, id) {
                None => Diagnostic::unknown_type(db, span, id, sf).accumulate(db),
                Some(def_tp) => {
                    seen.push(id);
                    check_type(db, sf, span, def_tp, seen);
                    seen.pop();
                }
            }
        }
        TypeData::Struct(fields) => {
            for (_, tp) in &fields {
                check_type(db, sf, span, *tp, seen);
            }
        }
        TypeData::Slice(tp, _) | TypeData::Array(_, tp) => {
            check_type(db, sf, span, tp, seen);
        }
        TypeData::Tuple(tps) => {
            for tp in tps {
                check_type(db, sf, span, tp, seen);
            }
        }
        TypeData::Fn(sig) => {
            for tp in &sig.args {
                check_type(db, sf, span, *tp, seen);
            }
            check_type(db, sf, span, sig.ret, seen);
        }
        _ => (),
    }
}

/// Looks up the fields of a named type, mapping each field name to its
/// declaration index and type, or `None` if `tv` does not name a type whose
/// definition is an anonymous struct.
pub fn struct_fields<'a>(
    db: &'a dyn Database,
    sf: Source,
    tv: Ident<'a>,
) -> Option<HashMap<Ident<'a>, (usize, TypeId<'a>)>> {
    let tp = expand_type(db, sf, TypeData::Var(tv).wrap(db))?;
    match tp.data(db) {
        TypeData::Struct(fields) => Some(
            fields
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

    /// Reported when a type expression or struct literal names something
    /// that is not a type definition.
    pub fn unknown_type(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(db, source, span, format!("unknown type: {}", name.text(db)))
    }

    /// Reported when a struct literal's name resolves to a type whose
    /// definition is not a (anonymous) struct.
    pub fn not_a_struct(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("{} is not a struct type", name.text(db)),
        )
    }

    /// Reported when a chain of `type` definitions contains a cycle.
    pub fn cyclic_type(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("cyclic type definition: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal initializes a field that the type does
    /// not have.
    pub fn unknown_field(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unknown field: {}", name.text(db)),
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
    /// integer is expected (`f(1.5)` for `f(x: i64)`); without it those
    /// programs slip through type checking and crash codegen instead.
    ///
    /// A named type satisfies a constraint when its *definition* does, so an
    /// integer literal can take the pointer type `type ptr = u64`, while
    /// `type Flag = bool` still rejects integers.
    fn bind_var(&mut self, var: InferVar<'a>, ty: TypeId<'a>) -> bool {
        // TODO: occurs check
        // The type the constraint is checked against: for named types,
        // their definition (undefined or cyclic names were already reported
        // by `check_type`, and satisfy nothing).
        let effective = match ty.data(self.db) {
            TypeData::Var(_) => expand_type(self.db, self.source, ty),
            _ => Some(ty),
        }
        .map(|tp| tp.data(self.db));
        match (self.unif_table.probe_value(var), effective) {
            // Binding to another inference variable is always fine, and
            // unconstrained variables accept anything.
            (_, Some(TypeData::Infer(_))) | (InferValue::Unbound, _) => (),
            // A constrained variable binds only to arithmetic primitives that
            // satisfy its constraint; `bool` and composite types are rejected.
            (InferValue::Numeric, Some(TypeData::Primitive(tp))) if tp.is_numeric() => (),
            (InferValue::Float, Some(TypeData::Primitive(tp))) if tp.is_float() => (),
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
    ///
    /// Named types are nominal, so coercion involving them is one-way (see
    /// [`TypeData::Var`]): a named type is only ever the same type as
    /// itself, never coerces *into* another type, but anything matching its
    /// definition coerces *into* it.
    pub fn coerce_into(&mut self, from: TypeId<'a>, into: TypeId<'a>) -> bool {
        let db = self.db;
        // Only inference variables are resolved here. Named types are
        // nominal, so `Var`s must stay visible to the match below;
        // structural inspection elsewhere in the checker expands them via
        // `Env::resolve`.
        let from = self.resolve_infer(from);
        let into = self.resolve_infer(into);
        match (from.data(db), into.data(db)) {
            (_, TypeData::Error) | (TypeData::Error, _) => true,
            (TypeData::Infer(v1), TypeData::Infer(v2)) => {
                self.unif_table.unify_var_var(v1, v2).is_ok()
            }

            (TypeData::Infer(var), _) => self.bind_var(var, into),
            (_, TypeData::Infer(var)) => self.bind_var(var, from),

            // A named type is nominal: it is only ever the same type as
            // itself, and it never coerces *into* another type — that would
            // be a downcast (a pointer used as an integer, one pointer as
            // another, a named struct as an anonymous one).
            (TypeData::Var(id1), TypeData::Var(id2)) => id1 == id2,
            (TypeData::Var(_), _) => false,

            // Coercion *into* a named type is one-way: anything matching its
            // definition coerces in — an integer into `type ptr = u64`, an
            // anonymous struct into a named struct type. Crossing back out
            // requires an explicit `as` cast.
            (_, TypeData::Var(_)) => match expand_type(db, self.source, into) {
                // Anonymous structs match field-wise, again one way: each
                // field coerces into the declared field type of the named
                // struct.
                Some(def) => {
                    let from_data = from.data(db);
                    let def_data = def.data(db);
                    match (from_data, def_data) {
                        (TypeData::Struct(fields1), TypeData::Struct(fields2)) => {
                            fields1.len() == fields2.len()
                                && fields1
                                    .into_iter()
                                    .zip(fields2)
                                    .all(|((_, tp1), (_, tp2))| self.coerce_into(tp1, tp2))
                        }
                        _ => self.coerce_into(from, def),
                    }
                }
                // Unresolvable or cyclic; `check_type` already reported it.
                None => false,
            },

            (TypeData::Primitive(tp1), TypeData::Primitive(tp2)) => tp1 == tp2,
            (TypeData::Range, TypeData::Range) => true,
            (TypeData::Struct(fields1), TypeData::Struct(fields2)) => {
                fields1.len() == fields2.len()
                    && fields1
                        .into_iter()
                        .zip(fields2)
                        .all(|((_, tp1), (_, tp2))| {
                            self.coerce_into(tp1, tp2) && self.coerce_into(tp2, tp1)
                        })
            }
            (TypeData::Tuple(tps1), TypeData::Tuple(tps2)) => {
                tps1.len() == tps2.len()
                    && tps1
                        .into_iter()
                        .zip(tps2)
                        .all(|(tp1, tp2)| self.coerce_into(tp1, tp2))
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
            // No rule for this combination (e.g. a primitive used as a
            // slice).
            _ => false,
        }
    }

    /// Follows chains of bound inference variables until an unbound variable
    /// or a non-variable type is reached.
    ///
    /// Named types are *not* expanded here: [`Env::coerce_into`] needs them
    /// to stay visible so that they remain nominal.
    pub fn resolve_infer(&mut self, mut tp: TypeId<'a>) -> TypeId<'a> {
        loop {
            tp = match tp.data(self.db) {
                TypeData::Infer(var) => match self.unif_table.probe_value(var) {
                    InferValue::Bound(bound_tp) => bound_tp,
                    _ => return tp,
                },
                _ => return tp,
            };
        }
    }

    /// Follows inference variables (via [`Env::resolve_infer`]) and named
    /// type definitions until a type that is neither an [`Infer`] nor a
    /// [`Var`] is reached.
    ///
    /// This is the *structural inspection* resolution: it is used wherever
    /// the checker needs to see through a type's shape — calls, field
    /// access, indexing, casts, layout — but not in [`Env::coerce_into`],
    /// where names must stay nominal. Both steps are always needed together:
    /// an inference variable may be bound to a named type, and a definition
    /// may expand to another named type. Unbound inference variables, and
    /// names that do not resolve or are cyclic (already diagnosed), are
    /// returned unchanged.
    pub fn resolve(&mut self, tp: TypeId<'a>) -> TypeId<'a> {
        let mut seen: Vec<Ident<'a>> = vec![];
        let mut tp = tp;
        loop {
            let resolved = self.resolve_infer(tp);
            match resolved.data(self.db) {
                TypeData::Var(id) => {
                    if seen.contains(&id) {
                        return resolved;
                    }
                    seen.push(id);
                    match named_type_tp(self.db, self.source, id) {
                        Some(def) => tp = def,
                        None => return resolved,
                    }
                }
                _ => return resolved,
            }
        }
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
                let sig = match self.resolve(tp).data(db) {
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
            ExprData::AddressOf(e) => {
                let (tp, is_mut) = self.infer_expr(e);
                // `&e` creates a capability (a slice-like reference) to `e`:
                // over the whole array for `[N; T]`, or over a single element
                // otherwise. Mutability is inherited from the place. The
                // capability's length is materialized by the lowerer, which
                // sees the zonked (alias-expanded) type.
                let cap = match self.resolve(tp).data(db) {
                    TypeData::Error => TypeData::Error.wrap(db),
                    TypeData::Array(_, elem) => TypeData::Slice(elem, is_mut).wrap(db),
                    _ => TypeData::Slice(tp, is_mut).wrap(db),
                };
                (cap, false)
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
            ExprData::Struct(name, mut items) => match name {
                Some(name) => {
                    let tp = match struct_fields(db, self.source, name) {
                        Some(fields) => {
                            for (field, tp) in fields {
                                let mut iter = items.extract_if(.., |(name, _)| *name == field);
                                match (iter.next(), iter.next()) {
                                    (Some((_, expr)), None) => {
                                        self.check_expr(expr, tp.1, false);
                                    }
                                    (Some(_), Some(_)) => {
                                        Diagnostic::duplicate_field(
                                            db,
                                            e.span(db),
                                            field,
                                            self.source,
                                        )
                                        .accumulate(db);
                                    }
                                    (None, _) => {
                                        Diagnostic::missing_field(
                                            db,
                                            e.span(db),
                                            field,
                                            self.source,
                                        )
                                        .accumulate(db);
                                    }
                                }
                            }
                            // Whatever is left over names fields the type does not have.
                            if let Some((field, _)) = items.first() {
                                Diagnostic::unknown_field(db, e.span(db), *field, self.source)
                                    .accumulate(db);
                            }
                            TypeData::Var(name).wrap(db)
                        }
                        None => {
                            // Either the name is unbound, or it names a type
                            // that is not a struct.
                            if named_type_tp(db, self.source, name).is_some() {
                                Diagnostic::not_a_struct(db, e.span(db), name, self.source)
                                    .accumulate(db);
                            } else {
                                Diagnostic::unknown_type(db, e.span(db), name, self.source)
                                    .accumulate(db);
                            }
                            TypeData::Error.wrap(db)
                        }
                    };
                    (tp, false)
                }
                None => {
                    // Anonymous struct literal: its type is built from the
                    // fields, in the order they appear.
                    let mut fields = vec![];
                    let mut seen: Vec<Ident> = vec![];
                    for (field, expr) in items {
                        if seen.contains(&field) {
                            Diagnostic::duplicate_field(db, e.span(db), field, self.source)
                                .accumulate(db);
                        }
                        seen.push(field);
                        let (tp, _) = self.infer_expr(expr);
                        fields.push((field, tp));
                    }
                    (TypeData::Struct(fields).wrap(db), false)
                }
            },
            ExprData::Field(expr, ident) => {
                let (tp, is_mut) = self.infer_expr(expr);
                match self.resolve(tp).data(db) {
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
                    TypeData::Struct(fields) => {
                        if let Some((_, tp)) = fields.iter().find(|(n, _)| *n == ident) {
                            (*tp, is_mut)
                        } else {
                            Diagnostic::no_field_on_type(db, e.span(db), ident, tp, self.source)
                                .accumulate(db);
                            (TypeData::Error.wrap(db), true)
                        }
                    }
                    // Slices project their two components: `len` (the
                    // length) and `ptr` (the raw address, for passing to C
                    // functions — see issue #13).
                    TypeData::Slice(_, _) if matches!(ident.text(db).as_str(), "len" | "ptr") => {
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
                let (tp, is_mut) = match self.resolve(tp).data(db) {
                    TypeData::Error => (TypeData::Error.wrap(db), true),
                    TypeData::Slice(tp, is_mut) => (tp, is_mut),
                    TypeData::Array(_, tp) => (tp, is_mut),
                    _ => {
                        Diagnostic::cannot_index(db, e1.span(db), self.source).accumulate(db);
                        (TypeData::Error.wrap(db), true)
                    }
                };
                let idx_tp = self.infer_expr(e2).0;
                match self.resolve(idx_tp).data(db) {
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
                // Validate the source-level target type (unknown names are
                // reported here rather than surfacing as bad casts later).
                check_type(db, self.source, e.span(db), tp, &mut vec![]);
                let (from_tp, _) = self.infer_expr(expr);
                // The cast rules operate on the resolved structure; the
                // diagnostic below reports the types as the user wrote
                // them, so aliases keep their names.
                let from = self.resolve(from_tp);
                let to = self.resolve(tp);
                let result = match (from.data(db), to.data(db)) {
                    (TypeData::Error, _) | (_, TypeData::Error) => TypeData::Error.wrap(db),
                    // Primitive-to-primitive: smart conversion à la C/Rust.
                    (TypeData::Primitive(_), TypeData::Primitive(_)) => tp,
                    // Arrays smart-cast to slices, and slices to slices of
                    // the same element type.
                    (TypeData::Array(_, elem_from), TypeData::Slice(elem_to, _))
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
                        Diagnostic::invalid_cast(db, e.span(db), from_tp, tp, self.source)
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
    /// unbound ones become [`TypeData::Error`]. Named types are expanded to
    /// their definitions, so final inferred types never mention [`TypeData::Var`].
    pub fn zonk(&mut self, tp: TypeId<'a>) -> TypeId<'a> {
        let db = self.db;
        let tp = self.resolve(tp);
        match tp.data(db) {
            TypeData::Infer(id) => match self.unif_table.probe_value(id) {
                InferValue::Numeric => TypeData::Primitive(bytecode::Type::Int64).wrap(db),
                InferValue::Float => TypeData::Primitive(bytecode::Type::Float32).wrap(db),
                InferValue::Bound(tp) => self.zonk(tp),
                InferValue::Unbound => TypeData::Error.wrap(db),
            },
            // `resolve` has already expanded every resolvable alias; the
            // remaining `Var`s are unresolvable or cyclic. `check_type` has
            // reported them, and the driver aborts before lowering, so
            // `Error` never reaches codegen.
            TypeData::Var(_) => TypeData::Error.wrap(db),
            TypeData::Error | TypeData::Primitive(_) | TypeData::Range => tp,
            TypeData::Fn(fn_sig) => {
                let args = fn_sig.args.into_iter().map(|tp| self.zonk(tp)).collect();
                let ret = self.zonk(fn_sig.ret);
                let sig = FnSig { args, ret };
                TypeData::Fn(sig).wrap(db)
            }
            TypeData::Struct(fields) => TypeData::Struct(
                fields
                    .into_iter()
                    .map(|(n, tp)| (n, self.zonk(tp)))
                    .collect(),
            )
            .wrap(db),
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
