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
//!
//! Generic types ([`TypeData::App`], introduced by `type Name[T, ...] = ...`,
//! issue #8) are named types with type parameters. Use sites apply concrete
//! arguments (`Option[i64]`), which substitute the parameters in the
//! definition; each instantiation is nominal like a named type — an
//! anonymous struct coerces into `Option[i64]`, but an instantiation never
//! coerces back out, and `Option[i64]` is never the same type as
//! `Option[u8]`. Type parameters may be used anywhere in the definition
//! (their layout is only computed once the instantiation is concrete);
//! what must never depend on a type parameter is generated code — see the
//! type-erasure rules for generic functions.

use std::{
    collections::{HashMap, HashSet},
    marker::PhantomData,
};

use ena::unify::{InPlaceUnificationTable, NoError};
use salsa::{Accumulator, Database};

use crate::{
    ast::{CallArg, ExprData, ExprId, Ident, Path, PatternData, PatternId, Span, TypeExprId},
    bytecode::{self, Type::UInt8},
    diagnostic::Diagnostic,
    input::Source,
    module::{DefId, ModuleId, ModuleLoader},
    resolve::{self, Namespace, ResolvedItem, ValueItem},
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
    /// A function type with the given signature. A generic function type
    /// (`fn[T, ...](...) -> ...`) carries its type parameters in the
    /// signature; they are bound inside it, like a generic function
    /// definition's parameters.
    Fn(FnSig<'db>),
    /// A struct type `.{ field: type, ... }` — the type of anonymous struct
    /// literals, and the definition behind named struct types. Named struct
    /// types are nominal ([`TypeData::Var`]): an anonymous struct coerces
    /// into one, but a named struct never coerces back out.
    Struct(Vec<(Ident<'db>, TypeId<'db>)>),
    /// A variant (sum) type `.{ alt: type | alt: type | ... }` — a tagged
    /// union in which exactly one alternative is active at a time. Each
    /// alternative is a (tag name, payload type) pair; a payload type of
    /// `()` marks a data-free alternative (`.{ none }` ≡ `.{ none: () }`).
    /// Introduced by issue #36. Like anonymous structs, anonymous variants
    /// are structural; a named variant (`type Name = .{ ... }`) is nominal
    /// ([`TypeData::Var`]) and an anonymous variant coerces into it, but a
    /// named variant never coerces back out.
    Variant(Vec<(Ident<'db>, TypeId<'db>)>),
    /// `[]T` or `[]mut T` — a CHERI capability, emulated as `{ptr, len}`.
    /// The `bool` records mutability (write permission).
    Slice(TypeId<'db>, bool),
    /// `&T` or `&mut T` — a one-element pointer (a capability to a single
    /// object), represented for now as a plain pointer. The `bool` records
    /// mutability (write permission).
    Ref(TypeId<'db>, bool),
    /// A tuple type; the unit type `()` is `Tuple(vec![])`.
    Tuple(Vec<TypeId<'db>>),
    /// A bound type parameter (`T` in `fn f[T](...)`). Type parameters are
    /// nominal: `T` is only the same type as itself.
    Param(Ident<'db>),
    /// A named type (`type Name = ...`) referenced by its resolved
    /// definition. Named types are *nominal*: `Name` is a type of its own —
    /// distinct from every other name (even names with identical definitions)
    /// and from the type it is defined as. Coercion is one-way: the
    /// underlying type coerces into `Name`, but `Name` never coerces back out
    /// (an explicit `as` cast is the escape hatch). The definition is still
    /// used for layout, field lookup, and inference constraints, and
    /// [`Env::zonk`] expands named types away in the final inferred types
    /// handed to the lowerer.
    Named(DefId<'db>),
    /// A generic type instantiation (`Name[A, B]`), applying the type
    /// arguments `A`, `B` to the type parameters of the generic definition
    /// `Name` (`type Name[T, U] = ...`). Instantiations are nominal like
    /// named types: `Name[A, B]` is only the same type as itself — never
    /// the same as another instantiation, even with identical arguments
    /// spelled differently — and it never coerces back out. The definition
    /// is used for layout (after substituting the arguments) and field
    /// lookup; [`Env::zonk`] expands instantiations away in the final
    /// inferred types handed to the lowerer.
    NamedApp(DefId<'db>, Vec<TypeId<'db>>),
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
                let params = if fn_sig.params.is_empty() {
                    String::new()
                } else {
                    format!(
                        "[{}]",
                        fn_sig
                            .params
                            .iter()
                            .map(|p| p.text(db).clone())
                            .collect::<Vec<String>>()
                            .join(", ")
                    )
                };
                format!(
                    "fn{}({}) -> {}",
                    params,
                    fn_sig
                        .args
                        .iter()
                        .enumerate()
                        .map(|(i, t)| {
                            if fn_sig.is_implicit(i) {
                                format!("~{}", t.to_string(db))
                            } else {
                                t.to_string(db)
                            }
                        })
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
            TypeData::Variant(alts) => format!(
                ".{{ {} }}",
                alts.iter()
                    .map(|(n, t)| format!("{}: {}", n.text(db), t.to_string(db)))
                    .collect::<Vec<String>>()
                    .join(" | ")
            ),
            TypeData::Slice(tp, true) => format!("[]mut {}", tp.to_string(db)),
            TypeData::Slice(tp, false) => format!("[]{}", tp.to_string(db)),
            TypeData::Ref(tp, true) => format!("&mut {}", tp.to_string(db)),
            TypeData::Ref(tp, false) => format!("&{}", tp.to_string(db)),
            TypeData::Tuple(tps) => format!(
                "({})",
                tps.iter()
                    .map(|t| t.to_string(db))
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
            TypeData::Param(ident) => ident.text(db).clone(),
            TypeData::Named(id) => id.qualified.text(db).clone(),
            TypeData::NamedApp(id, args) => format!(
                "{}[{}]",
                id.qualified.text(db),
                args.iter()
                    .map(|tp| tp.to_string(db))
                    .collect::<Vec<String>>()
                    .join(", ")
            ),
            TypeData::Array(n, tp) => format!("[{}]{}", n, tp.to_string(db)),
        }
    }
}

impl<'db> TypeId<'db> {
    /// Computes the memory layout (size, alignment, fields) of this type.
    ///
    /// Used by the lowerer and codegen; every inference variable must already
    /// have been resolved (zonked) by this point.
    pub(crate) fn layout(&self, db: &dyn Database, loader: ModuleLoader) -> bytecode::Layout {
        match self.data(db) {
            r @ (TypeData::Error | TypeData::Infer(_)) => panic!("{:?}", r),
            TypeData::Param(id) => panic!("type parameter `{}` has no layout", id.text(db)),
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
            TypeData::Ref(_, _) => bytecode::Layout::ptr(),
            TypeData::Tuple(items) => bytecode::Layout::strct(
                &items
                    .iter()
                    .map(|tp| tp.layout(db, loader))
                    .collect::<Vec<_>>()[..],
            ),
            TypeData::Struct(fields) => bytecode::Layout::strct(
                &fields
                    .iter()
                    .map(|(_, tp)| tp.layout(db, loader))
                    .collect::<Vec<_>>()[..],
            ),
            TypeData::Variant(alts) => {
                // A variant is a tagged union: a `u64` tag naming the active
                // alternative, followed by a payload region sized to hold the
                // largest alternative. The tag comes first so the discriminant
                // is at a fixed offset; the payload is an opaque union.
                let payload = bytecode::Layout::union(
                    &alts
                        .iter()
                        .map(|(_, tp)| tp.layout(db, loader))
                        .collect::<Vec<_>>()[..],
                );
                bytecode::Layout::strct(&[
                    bytecode::Layout::primitive(bytecode::Type::UInt64),
                    payload,
                ])
            }
            TypeData::Named(id) => {
                // Named types expand to their definition; the panic is a
                // backstop — `check_type` rejects undefined and cyclic type
                // names before lowering runs.
                expand_type(db, loader, *self)
                    .unwrap_or_else(|| panic!("type '{}' is not a defined type", id.display(db)))
                    .layout(db, loader)
            }
            TypeData::NamedApp(..) => {
                // Instantiations expand to their substituted definition;
                // the panic is a backstop — `check_type` rejects unknown,
                // cyclic, and wrongly-arity'd names before lowering runs.
                expand_type(db, loader, *self)
                    .unwrap_or_else(|| panic!("generic type instantiation is invalid"))
                    .layout(db, loader)
            }
            TypeData::Array(n, tp) => bytecode::Layout::array(n, tp.layout(db, loader)),
        }
    }
}

pub struct Subst<'a> {
    map: HashMap<Ident<'a>, TypeId<'a>>,
}

impl<'a> Subst<'a> {
    fn new(params: Vec<Ident<'a>>, args: Vec<TypeId<'a>>) -> Self {
        assert_eq!(params.len(), args.len());

        Self {
            map: params.into_iter().zip(args).collect(),
        }
    }

    /// Builds a substitution mapping each of `params` to a fresh, unbound
    /// inference variable — what an unapplied call instantiates a generic
    /// function's signature with. The variables the arguments leave
    /// unbound are erased to [`bytecode::Type::Irrelevant`] when their
    /// types are zonked: the erasure gate keeps them out of sized
    /// positions, so their value never matters.
    ///
    /// The variables are created one per parameter with a loop, not
    /// `vec![..; n]`: that macro evaluates its element exactly once, so
    /// every parameter would share a single variable, forcing them all to
    /// the same type.
    fn with_fresh(env: &mut Env<'a>, params: Vec<Ident<'a>>) -> Self {
        let mut args = Vec::with_capacity(params.len());
        for _ in &params {
            args.push(env.new_unbound_var());
        }
        Self {
            map: params.into_iter().zip(args).collect(),
        }
    }

    fn mk(&self, db: &'a dyn Database, tp: TypeId<'a>) -> TypeId<'a> {
        match tp.data(db) {
            TypeData::Param(id) => match self.map.get(&id) {
                Some(tp) => *tp,
                None => tp,
            },
            TypeData::Named(_) => tp,
            TypeData::Struct(fields) => TypeData::Struct(
                fields
                    .into_iter()
                    .map(|(n, tp)| (n, self.mk(db, tp)))
                    .collect(),
            )
            .wrap(db),
            TypeData::Variant(alts) => TypeData::Variant(
                alts.into_iter()
                    .map(|(n, tp)| (n, self.mk(db, tp)))
                    .collect(),
            )
            .wrap(db),
            TypeData::Slice(tp, is_mut) => TypeData::Slice(self.mk(db, tp), is_mut).wrap(db),
            TypeData::Ref(tp, is_mut) => TypeData::Ref(self.mk(db, tp), is_mut).wrap(db),
            TypeData::Tuple(tps) => {
                TypeData::Tuple(tps.into_iter().map(|tp| self.mk(db, tp)).collect()).wrap(db)
            }
            TypeData::Array(n, tp) => TypeData::Array(n, self.mk(db, tp)).wrap(db),
            TypeData::Fn(sig) => {
                // Remember to remove fresh params from substitution
                let subst = self.remove_params(&sig.params);
                let fn_args = sig.args.into_iter().map(|tp| subst.mk(db, tp)).collect();
                let ret = subst.mk(db, sig.ret);
                TypeData::Fn(FnSig {
                    args: fn_args,
                    params: sig.params,
                    implicit: sig.implicit,
                    ret,
                })
                .wrap(db)
            }
            TypeData::NamedApp(id, inner_args) => TypeData::NamedApp(
                id,
                inner_args.into_iter().map(|tp| self.mk(db, tp)).collect(),
            )
            .wrap(db),
            _ => tp,
        }
    }

    fn remove_params(&self, params: &[Ident<'a>]) -> Self {
        let mut map = self.map.clone();
        for p in params {
            map.remove(p);
        }
        Self { map }
    }
}

/// The erasure check behind generic functions: does `tp`'s machine layout
/// depend on any of `params`?
///
/// Generic functions are type-erased — compiled exactly once, with no
/// per-instantiation code generation — so their signature (and anything they
/// materialize) may only mention a type parameter in a position whose layout
/// is independent of it:
///
/// - inside a slice `[]T` / `[]mut T` — a slice is `{ptr, len}` whatever the
///   element type is, so the element's size never reaches the machine
///   signature;
/// - inside a struct, tuple, array, or instantiation *composed of* such
///   positions, checked recursively. An instantiation is expanded before
///   being checked, so a phantom parameter — one the definition ignores —
///   disappears and is accepted.
///
/// A parameter may *not* appear where its size matters: by value (`x: T`),
/// inside an array (`[N; T]` scales with the element size), and so on.
///
/// Returns the first offending parameter, or `None` if the layout is
/// independent of all of them. `seen_names` guards against cyclic
/// definitions, which `check_type` has already reported.
pub fn layout_param<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    tp: TypeId<'a>,
    params: &[Ident<'a>],
    seen_names: &mut Vec<DefId<'a>>,
) -> Option<Ident<'a>> {
    match tp.data(db) {
        TypeData::Param(id) => params.contains(&id).then_some(id),
        // A slice is `{ptr, len}` and a reference is a plain pointer, whatever
        // their contents are: parameters behind either are erased harmlessly.
        TypeData::Slice(..) | TypeData::Ref(..) => None,
        // An `fn` type is a code pointer, so the enclosing signature does not
        // depend on its contents. Calling through it, however, needs the
        // callee's signature layout, so a parameter of the enclosing function
        // may still not appear in a sized position of the fn signature. The
        // fn type's own parameters are bound inside it and shadow any
        // enclosing parameter of the same name.
        TypeData::Fn(sig) => {
            let inner_params: Vec<Ident<'a>> = params
                .iter()
                .copied()
                .filter(|p| !sig.params.contains(p))
                .collect();
            sig.args
                .iter()
                .chain(std::iter::once(&sig.ret))
                .find_map(|tp| layout_param(db, loader, *tp, &inner_params, seen_names))
        }
        // A struct's size is the sum of its fields'; a variant's payload is a
        // union sized to its largest alternative. Either way, a parameter in
        // any member position can drive the size, so check every member.
        TypeData::Struct(fields) | TypeData::Variant(fields) => fields
            .iter()
            .find_map(|(_, tp)| layout_param(db, loader, *tp, params, seen_names)),
        TypeData::Tuple(tps) => tps
            .iter()
            .find_map(|tp| layout_param(db, loader, *tp, params, seen_names)),
        // `[N; T]` is `N` elements of `T`: its size scales with the element.
        TypeData::Array(_, tp) => layout_param(db, loader, tp, params, seen_names),
        // An instantiation's layout is its substituted definition's, so a
        // phantom parameter (one the definition ignores) disappears here.
        TypeData::NamedApp(id, _) => {
            if seen_names.contains(&id) {
                return None;
            }
            seen_names.push(id);
            let r = match expand_type(db, loader, tp) {
                Some(exp) => layout_param(db, loader, exp, params, seen_names),
                // Cyclic or invalid: `check_type` already reported it.
                None => None,
            };
            seen_names.pop();
            r
        }
        // Error, Infer, Primitive, Range: fixed layout, nothing to check.
        _ => None,
    }
}

/// Expands `tp` through any chain of `type` alias definitions and generic
/// instantiations until a concrete type is reached.
///
/// Returns `None` if the chain passes through a name that does not resolve,
/// a generic name whose instantiation has the wrong arity, or a cycle.
pub fn expand_type<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    tp: TypeId<'a>,
) -> Option<TypeId<'a>> {
    let mut seen: Vec<DefId<'a>> = vec![];
    let mut tp = tp;
    loop {
        match tp.data(db) {
            TypeData::Named(id) => {
                if seen.contains(&id) {
                    return None;
                }
                seen.push(id);
                let def = resolve::type_def_by_id(db, loader, id)?;
                tp = resolve::resolved_type_def_tp(db, loader, def);
            }
            TypeData::NamedApp(id, args) => {
                if seen.contains(&id) {
                    return None;
                }
                seen.push(id);
                let def = resolve::type_def_by_id(db, loader, id)?;
                let def_params = def.params(db);
                if def_params.len() != args.len() {
                    return None;
                }
                tp = Subst::new(def_params, args)
                    .mk(db, resolve::resolved_type_def_tp(db, loader, def));
            }
            _ => return Some(tp),
        }
    }
}

/// Validates a type expression taken from source: every [`TypeData::Var`]
/// must name a type definition (or be one of `params`, the type parameters
/// of the generic definition being validated), every [`TypeData::App`]
/// must name a generic definition applied to exactly its number of type
/// parameters, and the chain of definitions must be acyclic. Reports
/// [`Diagnostic::unknown_type`], [`Diagnostic::wrong_type_args`],
/// [`Diagnostic::unapplied_type`], or [`Diagnostic::cyclic_type`] (pointed
/// at `span`) otherwise.
///
/// `seen` tracks the definitions on the current recursion path, so a name
/// reached twice along one path is a cycle, while a name reached from two
/// independent branches is fine.
pub fn check_type<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    source: Source,
    span: Span,
    tp: TypeId<'a>,
    seen: &mut Vec<DefId<'a>>,
    params: &[Ident<'a>],
) {
    match tp.data(db) {
        TypeData::Param(id) => {
            if !params.contains(&id) {
                Diagnostic::unbound_type_param(db, span, id, source).accumulate(db);
            }
        }
        TypeData::Named(id) => {
            if seen.contains(&id) {
                Diagnostic::cyclic_type(db, span, id.qualified, source).accumulate(db);
                return;
            }
            match resolve::type_def_by_id(db, loader, id) {
                None => Diagnostic::unknown_type(db, span, id.qualified, source).accumulate(db),
                Some(def) => {
                    let arity = def.params(db).len();
                    if arity > 0 {
                        // A generic type used without its type arguments.
                        Diagnostic::unapplied_type(db, span, id.qualified, arity, source)
                            .accumulate(db);
                        return;
                    }
                    seen.push(id);
                    check_type(
                        db,
                        loader,
                        source,
                        span,
                        resolve::resolved_type_def_tp(db, loader, def),
                        seen,
                        params,
                    );
                    seen.pop();
                }
            }
        }
        TypeData::NamedApp(id, args) => {
            if seen.contains(&id) {
                Diagnostic::cyclic_type(db, span, id.qualified, source).accumulate(db);
                return;
            }
            match resolve::type_def_by_id(db, loader, id) {
                None => Diagnostic::unknown_type(db, span, id.qualified, source).accumulate(db),
                Some(def) => {
                    let def_params = def.params(db);
                    if def_params.len() != args.len() {
                        Diagnostic::wrong_type_args(
                            db,
                            span,
                            id.qualified,
                            def_params.len(),
                            args.len(),
                            source,
                        )
                        .accumulate(db);
                        return;
                    }
                    // Validate the type arguments as written at the use
                    // site.
                    for arg in &args {
                        check_type(db, loader, source, span, *arg, seen, params);
                    }
                    // Then check the definition itself for cycles: walk its
                    // raw right-hand side with the name on the path and the
                    // definition's own parameters treated as bound. Type
                    // arguments are not re-walked here — a parameter
                    // reference stops the walk, and the arguments were just
                    // validated above.
                    seen.push(id);
                    let mut bound = params.to_vec();
                    bound.extend(def_params.iter().copied());
                    check_type(
                        db,
                        loader,
                        source,
                        span,
                        resolve::resolved_type_def_tp(db, loader, def),
                        seen,
                        &bound,
                    );
                    seen.pop();
                }
            }
        }
        TypeData::Struct(fields) | TypeData::Variant(fields) => {
            for (_, tp) in &fields {
                check_type(db, loader, source, span, *tp, seen, params);
            }
        }
        TypeData::Slice(tp, _) | TypeData::Array(_, tp) | TypeData::Ref(tp, _) => {
            check_type(db, loader, source, span, tp, seen, params);
        }
        TypeData::Tuple(tps) => {
            for tp in tps {
                check_type(db, loader, source, span, tp, seen, params);
            }
        }
        TypeData::Fn(sig) => {
            // The fn type's own type parameters are bound inside its
            // signature, shadowing any enclosing ones of the same name.
            let mut bound = params.to_vec();
            let mut seen_params: Vec<Ident<'a>> = vec![];
            for p in &sig.params {
                if seen_params.contains(p) {
                    Diagnostic::duplicate_type_param(db, span, *p, source).accumulate(db);
                }
                seen_params.push(*p);
                bound.push(*p);
            }
            for tp in &sig.args {
                check_type(db, loader, source, span, *tp, seen, &bound);
            }
            check_type(db, loader, source, span, sig.ret, seen, &bound);
            // Generic functions are type-erased, so a `fn[T](...)` type's
            // parameters obey the same rule as a generic function
            // definition's: they may only appear in size-independent
            // positions. Report each offending parameter once.
            let mut erased: Vec<Ident<'a>> = vec![];
            for tp in sig.args.iter().chain(std::iter::once(&sig.ret)) {
                if let Some(param) = layout_param(db, loader, *tp, &sig.params, &mut vec![])
                    && !erased.contains(&param)
                {
                    erased.push(param);
                }
            }
            for param in erased {
                Diagnostic::erased_type_param(db, span, param, source).accumulate(db);
            }
        }
        _ => (),
    }
}

/// Looks up the fields of a named type, mapping each field name to its
/// declaration index and type, or `None` if `tv` does not name a type whose
/// definition is an anonymous struct.
pub fn struct_fields<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    id: DefId<'a>,
) -> Option<HashMap<Ident<'a>, (usize, TypeId<'a>)>> {
    let tp = expand_type(db, loader, TypeData::Named(id).wrap(db))?;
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
///
/// `params` holds the type parameters of a generic function (or generic
/// function type); they are bound inside the signature and erased at
/// runtime. `implicit` is parallel to `args`: `implicit[i]` is true when
/// argument `i` is an implicit parameter (`~T` / `~name: T`, issue #45).
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub struct FnSig<'db> {
    pub args: Vec<TypeId<'db>>,
    pub params: Vec<Ident<'db>>,
    pub implicit: Vec<bool>,
    pub ret: TypeId<'db>,
}

impl FnSig<'_> {
    /// Whether argument `i` is an implicit parameter.
    pub fn is_implicit(&self, i: usize) -> bool {
        self.implicit.get(i).copied().unwrap_or(false)
    }
}

/// The synthetic name under which an unnamed parameter (`_: T` or `~_: T`)
/// is bound. The `$` prefix cannot appear in a source identifier, so it
/// never collides with a user binding.
pub fn unnamed_param_name<'db>(db: &'db dyn Database, index: usize) -> Ident<'db> {
    Ident::new(db, format!("$param{index}"))
}

/// A resolved variable reference: a local binding or a top-level item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, salsa::SalsaValue)]
pub enum VarRef<'db> {
    Local(Ident<'db>),
    Global(DefId<'db>),
}

/// Where an implicit argument resolved to (issue #45): a variable in scope,
/// or a chain of field projections from one (e.g. `x.y.z`).
#[derive(Debug, Clone, PartialEq, Eq, salsa::SalsaValue)]
pub enum ImplicitKind<'db> {
    Var(VarRef<'db>),
    Field {
        base: VarRef<'db>,
        /// The field projections from `base`, outermost first. Each step
        /// pairs the struct type the field is projected from with the field
        /// name, so the lowerer can compute the byte offset of every step.
        path: Vec<(TypeId<'db>, Ident<'db>)>,
    },
}

/// Where a resolved call argument comes from: an expression written at the
/// call site, or an implicit value the type checker resolved from scope.
#[derive(Debug, Clone, PartialEq, Eq, salsa::SalsaValue)]
pub enum ResolvedArgValue<'db> {
    Expr(ExprId<'db>),
    Implicit(ImplicitKind<'db>),
}

/// One argument of a call after implicit resolution, in parameter order.
#[derive(Debug, Clone, PartialEq, Eq, salsa::SalsaValue)]
pub struct ResolvedCallArg<'db> {
    pub value: ResolvedArgValue<'db>,
    /// The parameter type the argument is passed as (zonked by `finish`).
    pub tp: TypeId<'db>,
}

/// The outcome of type-checking one function (or top-level expression):
/// every expression mapped to its (zonked) inferred type.
#[derive(Debug, PartialEq, Clone, salsa::SalsaValue)]
pub struct InferenceResult<'db> {
    pub type_map: HashMap<ExprId<'db>, TypeId<'db>>,
    /// For every call expression, its arguments in parameter order, with
    /// implicit arguments resolved (issue #45).
    pub call_args: HashMap<ExprId<'db>, Vec<ResolvedCallArg<'db>>>,
    /// For every variable expression, the local binding or top-level item it
    /// resolved to, so the lowerer never re-resolves names.
    pub resolved_vars: HashMap<ExprId<'db>, VarRef<'db>>,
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
    loader: ModuleLoader,
    module: ModuleId,
    type_map: HashMap<ExprId<'a>, TypeId<'a>>,
    /// Resolved call arguments, in parameter order (issue #45).
    call_args: HashMap<ExprId<'a>, Vec<ResolvedCallArg<'a>>>,
    resolved_vars: HashMap<ExprId<'a>, VarRef<'a>>,
    db: &'a dyn Database,
    /// The type parameters of the generic function being checked, if any.
    /// Empty for ordinary functions: the erasure gate in [`Env::infer_expr`]
    /// and the source-type checks then have nothing to bind or reject.
    type_params: Vec<Ident<'a>>,
    /// When set, diagnostics are dropped instead of accumulated. Used while
    /// trial-checking type-directed name resolution candidates.
    suppress_diagnostics: bool,
    /// Lazily built list of crate-accessible top-level values, reused across
    /// implicit resolutions within one function.
    global_bindings_cache: Option<Vec<(VarRef<'a>, VarBinding<'a>)>>,
    /// Notes about a shadowed top-level callee, attached to type mismatches
    /// inside the call's arguments.
    shadowed_callee_notes: Vec<String>,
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

    /// Reported when an implicit parameter (issue #45) has no matching value
    /// in any enclosing scope or the global environment.
    pub fn no_implicit_value(
        db: &dyn Database,
        span: Span,
        tp: TypeId,
        param_name: Option<Ident>,
        source: Source,
    ) -> Self {
        let for_param = match param_name {
            Some(name) => format!(" for parameter `{}`", name.text(db)),
            None => String::new(),
        };
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "no implicit value of type {}{} found in scope",
                tp.to_string(db),
                for_param
            ),
        );
        diag.notes.push(
            "add a binding of this type, or pass the value explicitly with `~name = value`"
                .to_string(),
        );
        diag
    }

    /// Reported when more than one value of the required type is visible in
    /// the same scope, so implicit resolution is ambiguous (issue #45).
    pub fn ambiguous_implicit_value(
        db: &dyn Database,
        span: Span,
        tp: TypeId,
        candidates: &[String],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "multiple implicit values of type {} found in scope: {}",
                tp.to_string(db),
                candidates.join(", ")
            ),
        );
        diag.notes
            .push("pass the intended value explicitly with `~name = value`".to_string());
        diag
    }

    /// Reported when an explicit implicit argument names a parameter that
    /// does not exist on the callee.
    pub fn unknown_implicit_arg(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unknown implicit parameter: {}", name.text(db)),
        )
    }

    /// Reported when an explicit implicit argument names a parameter that is
    /// not implicit.
    pub fn not_implicit_param(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("parameter `{}` is not implicit", name.text(db)),
        )
    }

    /// Reported when an explicit implicit argument is given twice for the
    /// same parameter.
    pub fn duplicate_implicit_arg(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("implicit argument `{}` was already provided", name.text(db)),
        )
    }

    /// Reported when an explicit implicit argument is passed by name to a
    /// function value, whose implicit parameters are unnamed.
    pub fn unnamed_implicit_arg(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "cannot pass implicit argument `{}` by name to a function value",
                name.text(db)
            ),
        );
        diag.notes.push(
            "implicit parameters of a function value are unnamed; pass it implicitly or call a named function"
                .to_string(),
        );
        diag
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

    /// Reported when a variant value (issue #36) does not select exactly one
    /// alternative.
    pub fn variant_arity(db: &dyn Database, span: Span, count: usize, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "a variant value must select exactly one alternative, but {} were given",
                count
            ),
        )
    }

    /// Reported when a variant value (issue #36) names a tag that is not one
    /// of the variant's alternatives.
    pub fn unknown_variant_alt(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("`{}` is not an alternative of this variant", name.text(db)),
        )
    }

    /// Reported when the scrutinee of a `match` (issue #36) does not have a
    /// variant type: `match` dispatches on a sum type's runtime tag, so it
    /// can only be applied to a variant.
    pub fn not_a_variant(db: &dyn Database, span: Span, tp: TypeId, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "match requires a variant type, but this expression has type {}",
                tp.to_string(db)
            ),
        )
    }

    /// Reported when a variant pattern (issue #36) appears somewhere other
    /// than the top level of a `match` arm: nested inside another pattern, or
    /// in a `let` / parameter position. Only a `match` arm can dispatch on a
    /// variant's runtime tag.
    pub fn misplaced_variant_pattern(db: &dyn Database, span: Span, source: Source) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            "variant patterns are only allowed at the top level of a match arm".to_string(),
        );
        diag.notes
            .push("only a match arm can dispatch on a variant's runtime tag".to_string());
        diag
    }

    /// Reported when a `match` (issue #36) leaves some alternatives of the
    /// matched variant uncovered. Matching must be exhaustive: every
    /// alternative needs at least one arm. `missing` lists the alternatives
    /// no arm handles.
    pub fn non_exhaustive_match(
        db: &dyn Database,
        span: Span,
        missing: &[Ident],
        source: Source,
    ) -> Self {
        let names: Vec<String> = missing
            .iter()
            .map(|name| format!("`{}`", name.text(db)))
            .collect();
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!("non-exhaustive match: no arm covers {}", names.join(", ")),
        );
        diag.notes
            .push("every alternative of the matched variant must be covered by an arm".to_string());
        diag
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

    /// Reported when a generic type is used without its type arguments.
    pub fn unapplied_type(
        db: &dyn Database,
        span: Span,
        name: Ident,
        arity: usize,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "generic type `{}` requires {} type argument{}: write `{}[{}]`",
                name.text(db),
                arity,
                if arity == 1 { "" } else { "s" },
                name.text(db),
                "_".repeat(arity),
            ),
        )
    }

    /// Reported when a generic function uses a type parameter in a position
    /// whose layout depends on it. Generic functions are type-erased —
    /// compiled once, with no per-instantiation code generation — so a
    /// parameter may only appear in size-independent positions, e.g. inside
    /// a slice. The short message states the requirement; the note explains
    /// why.
    pub fn erased_type_param(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type parameter `{}` must have a known size here",
                name.text(db)
            ),
        );
        diag.notes.push(format!(
            "generic functions are type-erased (compiled once, without instantiations), so `{}` may only appear in size-independent positions, e.g. inside a slice `[]mut {}`",
            name.text(db),
            name.text(db),
        ));
        diag
    }

    /// Reported when a call passes the wrong number of type arguments to a
    /// function, or passes type arguments to a function that is not generic.
    pub fn fn_type_args(
        db: &dyn Database,
        span: Span,
        expected: usize,
        got: usize,
        source: Source,
    ) -> Self {
        let message = if expected == 0 {
            "this function is not generic; it takes no type arguments".to_string()
        } else {
            format!(
                "generic function expects {} type argument{}, got {}",
                expected,
                if expected == 1 { "" } else { "s" },
                got
            )
        };
        Diagnostic::error(db, source, span, message)
    }

    /// Reported when a generic type is applied to the wrong number of type
    /// arguments.
    pub fn wrong_type_args(
        db: &dyn Database,
        span: Span,
        name: Ident,
        expected: usize,
        got: usize,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type `{}` expects {} type argument{}, got {}",
                name.text(db),
                expected,
                if expected == 1 { "" } else { "s" },
                got
            ),
        )
    }

    /// Reported when a generic type definition lists the same type
    /// parameter twice.
    pub fn duplicate_type_param(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("duplicate type parameter: {}", name.text(db)),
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

    /// Reported when an unqualified call name has several accessible
    /// candidates that all match the call's types, so the compiler cannot
    /// choose one.
    pub fn ambiguous_call(
        db: &dyn Database,
        span: Span,
        name: String,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(db, source, span, format!("ambiguous call to `{name}`"));
        diag.notes = candidates
            .iter()
            .map(|(qualified, sig)| format!("candidate `{qualified}`: {sig}"))
            .collect();
        diag
    }

    /// Reported when an unqualified call name has several accessible
    /// candidates but none of them accepts the call's argument types.
    pub fn no_matching_function(
        db: &dyn Database,
        span: Span,
        name: String,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!("no function `{name}` matches this call"),
        );
        diag.notes = candidates
            .iter()
            .map(|(qualified, sig)| format!("candidate `{qualified}`: {sig}"))
            .collect();
        diag
    }

    /// Reported when an unqualified value name has several accessible
    /// candidates that all match the expected type (or no expected type is
    /// known).
    pub fn ambiguous_value(
        db: &dyn Database,
        span: Span,
        name: String,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(db, source, span, format!("ambiguous value `{name}`"));
        diag.notes = candidates
            .iter()
            .map(|(qualified, tp)| format!("candidate `{qualified}`: {tp}"))
            .collect();
        diag
    }

    /// Reported when an unqualified value name has several accessible
    /// candidates but none of them matches the expected type.
    pub fn no_matching_value(
        db: &dyn Database,
        span: Span,
        name: String,
        expected: TypeId,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "no value `{name}` matches expected type {}",
                expected.to_string(db)
            ),
        );
        diag.notes = candidates
            .iter()
            .map(|(qualified, tp)| format!("candidate `{qualified}`: {tp}"))
            .collect();
        diag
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

    /// Reported when dereferencing an expression that is not a one-element
    /// pointer (`&T` / `&mut T`).
    pub fn cannot_dereference(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be dereferenced".to_string(),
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

    /// Reported when a slice is indexed with a range whose start is not 0 and
    /// whose element type is generic: the element size is erased, so the
    /// offset cannot be computed.
    pub fn generic_slice_offset(db: &dyn Database, span: Span, source: Source) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            "cannot offset a slice of a generic type: the element size is erased".to_string(),
        );
        diag.notes
            .push("use a range starting at 0, e.g. `s[0..n]`".to_string());
        diag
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

/// The chain of expansions [`Env::occurs_in`] is walking: which bound
/// inference variables and type definitions have already been followed on
/// the path from the type the check started at.
///
/// Immutable — a step that follows a bound variable or expands a definition
/// extends a *copy* of the path for its subexpression, so an entry can never
/// outlive the subtree that added it. (A shared push/pop stack would leak
/// such entries whenever one `pop` is missed along an early return.) The
/// paths stay shallow — one entry per nested expansion — and the sets tiny,
/// so the copies cost nothing measurable next to the walk itself.
#[derive(Default)]
struct OccursPath<'a> {
    vars: HashSet<InferVar<'a>>,
    names: HashSet<DefId<'a>>,
}

impl<'a> OccursPath<'a> {
    /// The path with one more followed bound variable.
    fn with_var(&self, var: InferVar<'a>) -> Self {
        let mut vars = self.vars.clone();
        vars.insert(var);
        Self {
            vars,
            names: self.names.clone(),
        }
    }

    /// The path with one more expanded definition or instantiation.
    fn with_name(&self, id: DefId<'a>) -> Self {
        let mut names = self.names.clone();
        names.insert(id);
        Self {
            vars: self.vars.clone(),
            names,
        }
    }
}

/// A value candidate considered by type-directed resolution: a local or
/// top-level binding, or a field projected from one (implicit resolution).
#[derive(Clone)]
struct ValueCandidate<'a> {
    kind: ImplicitKind<'a>,
    tp: TypeId<'a>,
}

/// How a candidate is tested during resolution.
enum TrialMode<'m, 'a> {
    /// The candidate's type must coerce into `expected`.
    Coerce { expected: TypeId<'a> },
    /// The candidate must be callable with these arguments and produce a
    /// value coercible into `expected`.
    Call {
        type_args: &'m [TypeId<'a>],
        args: &'m [CallArg<'a>],
        expected: Option<TypeId<'a>>,
    },
}

/// A top-level value resolved as the callee of a call.
struct ResolvedCallee<'a> {
    sig: FnSig<'a>,
    fn_tp: TypeId<'a>,
    implicit_names: Vec<Option<Ident<'a>>>,
    var_ref: VarRef<'a>,
}

impl<'a> Env<'a> {
    pub fn new(
        db: &'a dyn Database,
        loader: ModuleLoader,
        module: ModuleId,
        source: Source,
    ) -> Self {
        let scopes = vec![HashMap::new()];
        Self {
            scopes,
            source,
            loader,
            module,
            unif_table: InPlaceUnificationTable::new(),
            type_map: HashMap::new(),
            call_args: HashMap::new(),
            resolved_vars: HashMap::new(),
            db,
            type_params: vec![],
            suppress_diagnostics: false,
            global_bindings_cache: None,
            shadowed_callee_notes: vec![],
        }
    }

    /// Emits a diagnostic unless diagnostics are currently suppressed (during
    /// a TDNR trial check).
    fn emit(&mut self, diagnostic: Diagnostic) {
        if !self.suppress_diagnostics {
            diagnostic.accumulate(self.db);
        }
    }

    /// Declares the type parameters of the generic function this `Env` is
    /// checking, so that source-level type expressions may name them and
    /// the erasure gate can reject values whose layout depends on them.
    pub fn set_type_params(&mut self, params: Vec<Ident<'a>>) {
        self.type_params = params;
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
    ///
    /// A variable may never be bound to a type that contains itself (the
    /// occurs check): `a = Option[a]` would be an infinite type, and
    /// downstream phases that walk types would not terminate. Such a binding
    /// is rejected like a constraint violation; the caller's `type_mismatch`
    /// diagnostic localizes the problem.
    fn bind_var(&mut self, var: InferVar<'a>, ty: TypeId<'a>) -> bool {
        if self.occurs_in(var, ty, &OccursPath::default()) {
            return false;
        }
        // The type the constraint is checked against: for named types,
        // their definition (undefined or cyclic names were already reported
        // by `check_type`, and satisfy nothing).
        let effective = match ty.data(self.db) {
            TypeData::Named(_) | TypeData::NamedApp(..) => expand_type(self.db, self.loader, ty),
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

    /// The occurs check behind [`Env::bind_var`]: does `var` occur anywhere
    /// inside `ty`?
    ///
    /// Inference variables are followed through the union-find table, and
    /// named types and instantiations are expanded through their definitions
    /// — an instantiation's type arguments are checked directly as well, so
    /// a phantom parameter (one the definition ignores) cannot hide a cycle
    /// inside `Name[ty]`. [`OccursPath`] records the expansions followed so
    /// far on this path: it guards the (possibly cyclic) chains of bound
    /// variables and of expanded definitions; a cyclic definition was
    /// already reported by `check_type`, so it counts as containing nothing.
    fn occurs_in(&mut self, var: InferVar<'a>, ty: TypeId<'a>, path: &OccursPath<'a>) -> bool {
        match ty.data(self.db) {
            TypeData::Infer(v) => {
                if v == var {
                    return true;
                }
                if path.vars.contains(&v) {
                    return false;
                }
                match self.unif_table.probe_value(v) {
                    InferValue::Bound(tp) => self.occurs_in(var, tp, &path.with_var(v)),
                    _ => false,
                }
            }
            TypeData::Named(id) => {
                if path.names.contains(&id) {
                    return false;
                }
                match expand_type(self.db, self.loader, ty) {
                    Some(exp) => self.occurs_in(var, exp, &path.with_name(id)),
                    None => false,
                }
            }
            TypeData::NamedApp(id, args) => {
                if path.names.contains(&id) {
                    return false;
                }
                // The arguments of an instantiation can hold inference
                // variables even when the expansion does not (phantom
                // parameter), so check them before expanding.
                let next = path.with_name(id);
                args.iter().any(|tp| self.occurs_in(var, *tp, &next))
                    || match expand_type(self.db, self.loader, ty) {
                        Some(exp) => self.occurs_in(var, exp, &next),
                        None => false,
                    }
            }
            TypeData::Struct(fields) | TypeData::Variant(fields) => {
                fields.iter().any(|(_, tp)| self.occurs_in(var, *tp, path))
            }
            TypeData::Slice(tp, _) | TypeData::Array(_, tp) | TypeData::Ref(tp, _) => {
                self.occurs_in(var, tp, path)
            }
            TypeData::Tuple(tps) => tps.iter().any(|tp| self.occurs_in(var, *tp, path)),
            TypeData::Fn(sig) => sig
                .args
                .iter()
                .chain(std::iter::once(&sig.ret))
                .any(|tp| self.occurs_in(var, *tp, path)),
            // Error, Primitive, Range: nothing to look into.
            _ => false,
        }
    }

    /// Checks that a value of type `from` can be used where `into` is
    /// expected, unifying inference variables along the way. Returns `false`
    /// on a genuine mismatch.
    ///
    /// `Error` types coerce into anything so that one error does not cascade
    /// into spurious follow-up errors. Function arguments are checked
    /// contravariantly and return types covariantly.
    ///
    /// Named types are nominal, so coercion involving them is one-way (see
    /// [`TypeData::Var`]): a named type is only ever the same type as
    /// itself, never coerces *into* another type, but anything matching its
    /// definition coerces *into* it.
    ///
    /// Every accepted coercion preserves the value's representation, so the
    /// lowerer never needs to rewrite a value at a use site.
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

            // A type parameter is nominal: it is only ever the same type as
            // itself.
            (TypeData::Param(id1), TypeData::Param(id2)) => id1 == id2,
            (TypeData::Param(_), _) => false,

            // A named type is nominal: it is only ever the same type as
            // itself, and it never coerces *into* another type — that would
            // be a downcast (a pointer used as an integer, one pointer as
            // another, a named struct as an anonymous one).
            (TypeData::Named(id1), TypeData::Named(id2)) => id1 == id2,
            (TypeData::Named(_), _) => false,

            // A generic instantiation is nominal like a named type: a
            // different constructor never matches, and it never coerces *into*
            // another type. Its type arguments are compared *invariantly* —
            // mutual coercion, which for concrete types amounts to equality.
            // Deriving `V[T] <: V[U]` from `T <: U` would require `V`'s
            // parameter to be covariant, and Must does not track variance, so
            // one-way coercion here would be unsound. Inference variables are
            // still bound in both directions, so a call can infer its type
            // arguments from the argument types (`stack[i32]` against
            // `stack[T]` binds `T := i32`).
            (TypeData::NamedApp(id1, args1), TypeData::NamedApp(id2, args2)) => {
                if id1 != id2 || args1.len() != args2.len() {
                    return false;
                }
                for (t1, t2) in args1.into_iter().zip(args2) {
                    if !self.coerce_into(t1, t2) || !self.coerce_into(t2, t1) {
                        return false;
                    }
                }
                true
            }
            (TypeData::NamedApp(..), _) => false,

            // Coercion *into* a named type is one-way: anything matching its
            // definition coerces in — an integer into `type ptr = u64`, an
            // anonymous struct into a named struct type. Crossing back out
            // requires an explicit `as` cast.
            (_, TypeData::Named(_)) => match expand_type(db, self.loader, into) {
                // Anonymous structs match field-wise, again one way: each
                // field coerces into the declared field type of the named
                // struct.
                Some(def) => {
                    let from_data = from.data(db);
                    let def_data = def.data(db);
                    match (from_data, def_data) {
                        (TypeData::Struct(fields1), TypeData::Struct(fields2)) => {
                            if fields1.len() != fields2.len() {
                                return false;
                            }
                            for ((_, tp1), (_, tp2)) in fields1.into_iter().zip(fields2) {
                                if !self.coerce_into(tp1, tp2) {
                                    return false;
                                }
                            }
                            true
                        }
                        _ => self.coerce_into(from, def),
                    }
                }
                // Unresolvable or cyclic; `check_type` already reported it.
                None => false,
            },

            // Coercion *into* a generic instantiation is one-way too: an
            // anonymous struct coerces into `Option[i64]` field by field,
            // and anything matching the instantiated definition coerces in.
            (_, TypeData::NamedApp(..)) => match expand_type(db, self.loader, into) {
                Some(def) => {
                    let from_data = from.data(db);
                    let def_data = def.data(db);
                    match (from_data, def_data) {
                        (TypeData::Struct(fields1), TypeData::Struct(fields2)) => {
                            if fields1.len() != fields2.len() {
                                return false;
                            }
                            for ((_, tp1), (_, tp2)) in fields1.into_iter().zip(fields2) {
                                if !self.coerce_into(tp1, tp2) {
                                    return false;
                                }
                            }
                            true
                        }
                        _ => self.coerce_into(from, def),
                    }
                }
                // Unresolvable, cyclic, or wrong arity; `check_type` already
                // reported it.
                None => false,
            },

            (TypeData::Primitive(tp1), TypeData::Primitive(tp2)) => tp1 == tp2,
            (TypeData::Range, TypeData::Range) => true,
            (TypeData::Struct(fields1), TypeData::Struct(fields2)) => {
                if fields1.len() != fields2.len() {
                    return false;
                }
                for ((_, tp1), (_, tp2)) in fields1.into_iter().zip(fields2) {
                    if !self.coerce_into(tp1, tp2) {
                        return false;
                    }
                }
                true
            }
            // Two anonymous variants match when they have the same alternatives
            // in the same order: the tag names are part of a variant's identity
            // (they are what `match` dispatches on), so unlike struct fields
            // they are compared, not ignored.
            (TypeData::Variant(alts1), TypeData::Variant(alts2)) => {
                if alts1.len() != alts2.len() {
                    return false;
                }
                for ((n1, tp1), (n2, tp2)) in alts1.into_iter().zip(alts2) {
                    if n1 != n2 {
                        return false;
                    }
                    if !self.coerce_into(tp1, tp2) || !self.coerce_into(tp2, tp1) {
                        return false;
                    }
                }
                true
            }
            (TypeData::Tuple(tps1), TypeData::Tuple(tps2)) => {
                if tps1.len() != tps2.len() {
                    return false;
                }
                for (tp1, tp2) in tps1.into_iter().zip(tps2) {
                    if !self.coerce_into(tp1, tp2) {
                        return false;
                    }
                }
                true
            }
            // Slices and one-element pointers follow the same mutability
            // rules: `&mut T` coerces to `&T` (and `[]mut T` to `[]T`), and a
            // mutable target requires the element/pointee to match in both
            // directions.
            (TypeData::Slice(tp1, is_mut1), TypeData::Slice(tp2, is_mut2)) => {
                if is_mut2 && !is_mut1 {
                    return false;
                }
                if !self.coerce_into(tp1, tp2) {
                    return false;
                }
                if is_mut2 && !self.coerce_into(tp2, tp1) {
                    return false;
                }
                true
            }
            (TypeData::Ref(tp1, is_mut1), TypeData::Ref(tp2, is_mut2)) => {
                if is_mut2 && !is_mut1 {
                    return false;
                }
                if !self.coerce_into(tp1, tp2) {
                    return false;
                }
                if is_mut2 && !self.coerce_into(tp2, tp1) {
                    return false;
                }
                true
            }
            (TypeData::Array(n1, tp1), TypeData::Array(n2, tp2)) => {
                if n1 != n2 {
                    return false;
                }
                self.coerce_into(tp1, tp2) && self.coerce_into(tp2, tp1)
            }
            (
                TypeData::Fn(FnSig {
                    params: params1,
                    args: args1,
                    implicit: implicit1,
                    ret: ret1,
                }),
                TypeData::Fn(FnSig {
                    args: args2,
                    implicit: implicit2,
                    ret: ret2,
                    ..
                }),
            ) => {
                // A generic function type can be instantiated to a more
                // concrete one: `fn[T]([]mut T) -> u64` is usable where
                // `fn([]mut i64) -> u64` is expected (T := i64), and where
                // another generic type is expected (the fresh variables
                // unify with its bound parameters). Instantiate the source's
                // parameters with fresh inference variables and check the
                // signatures contravariantly/covariantly; the target's own
                // parameters stay bound.
                //
                // Implicit parameters are part of a function's type: a
                // `fn(~T) -> ()` is called differently from `fn(T) -> ()`,
                // so the two do not coerce into each other.
                if implicit1 != implicit2 {
                    return false;
                }
                let subst = Subst::with_fresh(self, params1);
                if args1.len() != args2.len() {
                    return false;
                }
                for (arg1, arg2) in args1.into_iter().zip(args2) {
                    if !self.coerce_into(arg2, subst.mk(db, arg1)) {
                        return false;
                    }
                }
                self.coerce_into(subst.mk(db, ret1), ret2)
            }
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
        let bound = self.type_params.clone();
        self.resolve_bound(tp, &bound)
    }

    /// The implementation of [`Env::resolve`], with `bound` naming type
    /// parameters that are in scope and must not be expanded through a type
    /// definition of the same name.
    fn resolve_bound(&mut self, tp: TypeId<'a>, _bound: &[Ident<'a>]) -> TypeId<'a> {
        let mut seen: Vec<DefId<'a>> = vec![];
        let mut tp: TypeId<'a> = tp;
        loop {
            let resolved = self.resolve_infer(tp);
            match resolved.data(self.db) {
                TypeData::Param(_) => return resolved,
                TypeData::Named(id) => {
                    if seen.contains(&id) {
                        return resolved;
                    }
                    seen.push(id);
                    match resolve::type_def_by_id(self.db, self.loader, id) {
                        Some(def) => tp = resolve::resolved_type_def_tp(self.db, self.loader, def),
                        None => return resolved,
                    }
                }
                TypeData::NamedApp(id, args) => {
                    if seen.contains(&id) {
                        return resolved;
                    }
                    seen.push(id);
                    match resolve::type_def_by_id(self.db, self.loader, id) {
                        Some(def) if def.params(self.db).len() == args.len() => {
                            let def_params = def.params(self.db);
                            let subst = Subst::new(def_params, args);
                            tp = subst.mk(
                                self.db,
                                resolve::resolved_type_def_tp(self.db, self.loader, def),
                            );
                        }
                        // Unknown, cyclic, or wrong arity; `check_type`
                        // already reported it.
                        _ => return resolved,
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
        self.infer_expr_expected(e, None)
    }

    /// Infers the type of `e` with an optional expected type from its
    /// context. The expected type guides type-directed name resolution of
    /// calls; the use site still coerces the result into it.
    fn infer_expr_expected(
        &mut self,
        e: ExprId<'a>,
        expected: Option<TypeId<'a>>,
    ) -> (TypeId<'a>, bool) {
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
                let bindings = self.check_pat(pat, tp1);
                // Sequential `let`s in a block share one lexical scope, so
                // implicit resolution sees all of them together (issue #45).
                // Shadowed bindings are restored when the `let` ends.
                let saved = self.push_bindings(bindings);
                let result = self.infer_expr_expected(e2, expected);
                self.pop_bindings(saved);
                result
            }
            ExprData::Var(path) => match self.resolve_value_use(e, &path, expected) {
                Some((binding, var_ref)) => {
                    self.resolved_vars.insert(e, var_ref);
                    (binding.tp, binding.is_mut)
                }
                None => (TypeData::Error.wrap(db), true),
            },
            ExprData::FnCall(fn_expr, type_args, args) => {
                self.infer_call(e, fn_expr, type_args, args, expected)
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
                } else if !self.coerce_into(tp, TypeData::Tuple(vec![]).wrap(db)) {
                    self.emit(Diagnostic::missing_else_branch(
                        db,
                        e.span(db),
                        tp,
                        self.source,
                    ))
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
                    self.emit(Diagnostic::cannot_assign(db, e1.span(db), self.source));
                }
                self.check_expr(e2, tp, false);
                (TypeData::Tuple(vec![]).wrap(db), false)
            }
            ExprData::AddressOf(e) => {
                let (tp, is_mut) = self.infer_expr(e);
                // `&e` takes the address of `e`, yielding `&T` / `&mut T`.
                // This applies uniformly to slices (`&[]T` is a reference
                // to the slice header, distinct from `[]T`), whole arrays
                // (`&[N]T`, which can be cast to `[]T` with `as`), and
                // single elements or fields (`&T`). Mutability is inherited
                // from the place.
                let result = match self.resolve(tp).data(db) {
                    TypeData::Error => TypeData::Error.wrap(db),
                    _ => TypeData::Ref(tp, is_mut).wrap(db),
                };
                (result, false)
            }
            ExprData::Deref(e) => {
                let (tp, _) = self.infer_expr(e);
                match self.resolve(tp).data(db) {
                    TypeData::Ref(inner, is_mut) => (inner, is_mut),
                    TypeData::Error => (TypeData::Error.wrap(db), true),
                    _ => {
                        self.emit(Diagnostic::cannot_dereference(db, e.span(db), self.source));
                        (TypeData::Error.wrap(db), true)
                    }
                }
            }
            ExprData::Tuple(exprs) => {
                let tps = exprs.into_iter().map(|e| self.infer_expr(e).0).collect();
                (TypeData::Tuple(tps).wrap(db), false)
            }
            ExprData::Bool(_) => (TypeData::Primitive(bytecode::Type::Bool).wrap(db), false),
            ExprData::Seq(e1, e2) => {
                self.infer_expr(e1);
                self.infer_expr_expected(e2, expected)
            }
            ExprData::Struct(name, mut items) => match name {
                Some(path) => {
                    let item = match resolve::resolve_item(
                        db,
                        self.loader,
                        self.module,
                        &path,
                        Namespace::Type,
                    ) {
                        Ok(ResolvedItem::Type(item)) => item,
                        Ok(ResolvedItem::Value(_)) => {
                            self.emit(Diagnostic::unknown_type_path(
                                db,
                                e.span(db),
                                &path,
                                self.source,
                            ));
                            return (TypeData::Error.wrap(db), false);
                        }
                        Err(failure) => {
                            self.emit(Diagnostic::resolve_error(
                                db,
                                e.span(db),
                                &failure,
                                self.source,
                            ));
                            return (TypeData::Error.wrap(db), false);
                        }
                    };
                    // A generic type must be applied to its type arguments;
                    // a bare name is not a type on its own. (Instantiation
                    // syntax in struct literals — `Option[i64] .{ ... }` —
                    // is not parsed yet; anonymous literals coerce into
                    // instantiations instead.)
                    let arity = item.def.params(db).len();
                    if arity > 0 {
                        self.emit(Diagnostic::unapplied_type(
                            db,
                            e.span(db),
                            item.id.qualified,
                            arity,
                            self.source,
                        ));
                        (TypeData::Error.wrap(db), false)
                    } else {
                        let tp = match struct_fields(db, self.loader, item.id) {
                            Some(fields) => {
                                for (field, tp) in fields {
                                    let mut iter = items.extract_if(.., |(name, _)| *name == field);
                                    match (iter.next(), iter.next()) {
                                        (Some((_, expr)), None) => {
                                            self.check_expr(expr, tp.1, false);
                                        }
                                        (Some(_), Some(_)) => {
                                            self.emit(Diagnostic::duplicate_field(
                                                db,
                                                e.span(db),
                                                field,
                                                self.source,
                                            ));
                                        }
                                        (None, _) => {
                                            self.emit(Diagnostic::missing_field(
                                                db,
                                                e.span(db),
                                                field,
                                                self.source,
                                            ));
                                        }
                                    }
                                }
                                // Whatever is left over names fields the type does not have.
                                if let Some((field, _)) = items.first() {
                                    self.emit(Diagnostic::unknown_field(
                                        db,
                                        e.span(db),
                                        *field,
                                        self.source,
                                    ));
                                }
                                TypeData::Named(item.id).wrap(db)
                            }
                            None => {
                                // Issue #36: the name may name a variant type,
                                // in which case `name .{ .. }` is an explicit
                                // up-cast building a variant value. Otherwise
                                // the name is unbound, or names a type that is
                                // not a struct.
                                let variant_tp = TypeData::Named(item.id).wrap(db);
                                if matches!(self.resolve(variant_tp).data(db), TypeData::Variant(_))
                                {
                                    if self.check_variant_selection(e, &items, variant_tp) {
                                        variant_tp
                                    } else {
                                        TypeData::Error.wrap(db)
                                    }
                                } else {
                                    self.emit(Diagnostic::not_a_struct(
                                        db,
                                        e.span(db),
                                        item.id.qualified,
                                        self.source,
                                    ));
                                    TypeData::Error.wrap(db)
                                }
                            }
                        };
                        (tp, false)
                    }
                }
                None => {
                    // Anonymous struct literal: its type is built from the
                    // fields, in the order they appear.
                    let mut fields = vec![];
                    let mut seen: Vec<Ident> = vec![];
                    for (field, expr) in items {
                        if seen.contains(&field) {
                            self.emit(Diagnostic::duplicate_field(
                                db,
                                e.span(db),
                                field,
                                self.source,
                            ));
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
                    TypeData::Named(id) => {
                        if let Some(tp) = struct_fields(db, self.loader, id)
                            .and_then(|fields| fields.get(&ident).copied())
                        {
                            (tp.1, is_mut)
                        } else {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                e.span(db),
                                ident,
                                tp,
                                self.source,
                            ));
                            (TypeData::Error.wrap(db), true)
                        }
                    }
                    TypeData::Struct(fields) => {
                        if let Some((_, tp)) = fields.iter().find(|(n, _)| *n == ident) {
                            (*tp, is_mut)
                        } else {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                e.span(db),
                                ident,
                                tp,
                                self.source,
                            ));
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
                        self.emit(Diagnostic::no_field_on_type(
                            db,
                            e.span(db),
                            ident,
                            tp,
                            self.source,
                        ));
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
            ExprData::ArrayRepeat(elem, n) => {
                let (tp, _) = self.infer_expr(elem);
                (TypeData::Array(n, tp).wrap(db), false)
            }
            ExprData::Index(e1, e2) => {
                let (tp, is_mut) = self.infer_expr(e1);
                let (elem_tp, is_mut, base_is_slice) = match self.resolve(tp).data(db) {
                    TypeData::Error => (TypeData::Error.wrap(db), true, false),
                    TypeData::Slice(tp, is_mut) => (tp, is_mut, true),
                    TypeData::Array(_, tp) => (tp, is_mut, false),
                    _ => {
                        self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                        (TypeData::Error.wrap(db), true, false)
                    }
                };
                let idx_tp = self.infer_expr(e2).0;
                match self.resolve(idx_tp).data(db) {
                    TypeData::Error => (TypeData::Error.wrap(db), true),
                    TypeData::Range => {
                        // Offsetting a slice by a non-zero start needs the
                        // element size, which is erased for a generic element
                        // type; a zero start needs no offset.
                        let start_is_zero = matches!(
                            e2.data(db),
                            ExprData::Range(start, _) if matches!(start.data(db), ExprData::Int(0))
                        );
                        if base_is_slice
                            && !start_is_zero
                            && layout_param(
                                db,
                                self.loader,
                                elem_tp,
                                &self.type_params,
                                &mut vec![],
                            )
                            .is_some()
                        {
                            self.emit(Diagnostic::generic_slice_offset(
                                db,
                                e2.span(db),
                                self.source,
                            ));
                        }
                        (TypeData::Slice(elem_tp, is_mut).wrap(db), false)
                    }
                    TypeData::Primitive(bytecode::Type::UInt64) => (elem_tp, is_mut),
                    TypeData::Infer(var) => {
                        self.bind_var(var, TypeData::Primitive(bytecode::Type::UInt64).wrap(db));
                        (elem_tp, is_mut)
                    }
                    _ => {
                        self.emit(Diagnostic::cannot_index_with(db, e2.span(db), self.source));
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
                let to_tp =
                    resolve::resolve_type(db, self.loader, self.module, tp, &self.type_params);
                // Validate the source-level target type (unknown names are
                // reported here rather than surfacing as bad casts later).
                check_type(
                    db,
                    self.loader,
                    self.source,
                    e.span(db),
                    to_tp,
                    &mut vec![],
                    &self.type_params,
                );
                let (from_tp, _) = self.infer_expr(expr);
                // The cast rules operate on the resolved structure; the
                // diagnostic below reports the types as the user wrote
                // them, so aliases keep their names.
                let from = self.resolve(from_tp);
                let to = self.resolve(to_tp);
                let result = match (from.data(db), to.data(db)) {
                    (TypeData::Error, _) | (_, TypeData::Error) => TypeData::Error.wrap(db),
                    // Primitive-to-primitive: smart conversion à la C/Rust.
                    (TypeData::Primitive(_), TypeData::Primitive(_)) => to_tp,
                    // Arrays smart-cast to slices, and slices to slices of
                    // the same element type.
                    (TypeData::Array(_, elem_from), TypeData::Slice(elem_to, _))
                    | (TypeData::Slice(elem_from, _), TypeData::Slice(elem_to, _))
                        if self.coerce_into(elem_from, elem_to)
                            && self.coerce_into(elem_to, elem_from) =>
                    {
                        to_tp
                    }
                    // One-element pointers convert to any other pointer type.
                    (TypeData::Ref(..), TypeData::Ref(..)) => to_tp,
                    // A reference to a whole array casts to a slice of its
                    // elements: keep the pointer and take the length from the
                    // array type.
                    (TypeData::Ref(inner, _), TypeData::Slice(elem_to, _)) => {
                        match self.resolve(inner).data(db) {
                            TypeData::Array(_, elem_from)
                                if self.coerce_into(elem_from, elem_to)
                                    && self.coerce_into(elem_to, elem_from) =>
                            {
                                to_tp
                            }
                            _ => {
                                self.emit(Diagnostic::invalid_cast(
                                    db,
                                    e.span(db),
                                    from_tp,
                                    to_tp,
                                    self.source,
                                ));
                                TypeData::Error.wrap(db)
                            }
                        }
                    }
                    // A struct with `ptr` and `len` fields casts to a slice:
                    // the pointer and length are reinterpreted as the slice
                    // header. The fields must be in that order so the layout
                    // matches.
                    (TypeData::Struct(fields), TypeData::Slice(elem_to, is_mut_to)) => {
                        let ptr_tp = TypeData::Ref(elem_to, is_mut_to).wrap(db);
                        let len_tp = TypeData::Primitive(bytecode::Type::UInt64).wrap(db);
                        let ok = fields.len() == 2
                            && fields[0].0.text(db) == "ptr"
                            && fields[1].0.text(db) == "len"
                            && self.coerce_into(fields[0].1, ptr_tp)
                            && self.coerce_into(fields[1].1, len_tp);
                        if ok {
                            to_tp
                        } else {
                            self.emit(Diagnostic::invalid_cast(
                                db,
                                e.span(db),
                                from_tp,
                                to_tp,
                                self.source,
                            ));
                            TypeData::Error.wrap(db)
                        }
                    }
                    // An unresolved literal (numeric or float inference
                    // variable) can be cast to any primitive; it picks its
                    // default type later.
                    (TypeData::Infer(_), TypeData::Primitive(_)) => to_tp,
                    // The target cannot be an inference variable: `as`
                    // targets are always concrete types from the source.
                    (_, TypeData::Infer(_)) => {
                        unreachable!("cast targets are never inference variables")
                    }
                    _ => {
                        self.emit(Diagnostic::invalid_cast(
                            db,
                            e.span(db),
                            from_tp,
                            to_tp,
                            self.source,
                        ));
                        TypeData::Error.wrap(db)
                    }
                };
                (result, false)
            }
            ExprData::Match(scrutinee, arms) => {
                // The scrutinee must be a variant: `match` dispatches on its
                // runtime tag. Resolve through aliases / instantiations to
                // see the sum type's alternatives.
                let (scrut_tp, _) = self.infer_expr(scrutinee);
                let alts = match self.resolve(scrut_tp).data(db) {
                    TypeData::Variant(alts) => alts.clone(),
                    TypeData::Error => return (TypeData::Error.wrap(db), false),
                    _ => {
                        self.emit(Diagnostic::not_a_variant(
                            db,
                            scrutinee.span(db),
                            scrut_tp,
                            self.source,
                        ));
                        return (TypeData::Error.wrap(db), false);
                    }
                };
                // Every arm produces the same type; a single shared inference
                // variable lets the first arm fix it and the rest coerce into
                // it (reporting a mismatch where they disagree).
                let ret_tp = self.new_unbound_var();
                // Indices of the alternatives covered by some arm, for the
                // exhaustiveness check below.
                let mut covered: Vec<usize> = vec![];
                for (pat, body) in arms {
                    // A variant pattern dispatches on its tag and destructures
                    // the payload through the sub-pattern. Every other pattern
                    // form is a catch-all that matches all alternatives: a
                    // wildcard binds nothing, a variable binds the whole
                    // scrutinee, and a tuple pattern is a type error against a
                    // variant (reported by `check_pat`).
                    let bindings = match pat.data(db) {
                        PatternData::Variant(tag, sub) => {
                            let alt_idx = match alts.iter().position(|(n, _)| *n == tag) {
                                Some(i) => i,
                                None => {
                                    self.emit(Diagnostic::unknown_variant_alt(
                                        db,
                                        pat.span(db),
                                        tag,
                                        self.source,
                                    ));
                                    continue;
                                }
                            };
                            covered.push(alt_idx);
                            let payload_tp = alts[alt_idx].1;
                            match sub {
                                Some(sub) => self.check_pat(sub, payload_tp),
                                None => vec![],
                            }
                        }
                        _ => {
                            covered.extend(0..alts.len());
                            self.check_pat(pat, scrut_tp)
                        }
                    };
                    // Bind the arm's pattern variables for the arm body only.
                    let saved = self.push_bindings(bindings);
                    self.check_expr(body, ret_tp, false);
                    self.pop_bindings(saved);
                }
                // Exhaustiveness: every alternative must be covered.
                let missing: Vec<Ident> = alts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !covered.contains(i))
                    .map(|(_, (name, _))| *name)
                    .collect();
                if !missing.is_empty() {
                    self.emit(Diagnostic::non_exhaustive_match(
                        db,
                        e.span(db),
                        &missing,
                        self.source,
                    ));
                }
                (ret_tp, false)
            }
        };
        // Erasure gate: inside a generic function, a value whose layout
        // depends on a type parameter cannot be materialized — the function
        // is compiled once, with the parameter's size erased — so report it
        // and poison the type instead of handing the lowerer a `Var(T)`.
        if !self.type_params.is_empty()
            && let Some(param) = layout_param(db, self.loader, tp, &self.type_params, &mut vec![])
        {
            self.emit(Diagnostic::erased_type_param(
                db,
                e.span(db),
                param,
                self.source,
            ));
            let tp = TypeData::Error.wrap(db);
            self.type_map.insert(e, tp);
            return (tp, is_mut);
        }
        self.type_map.insert(e, tp);
        (tp, is_mut)
    }

    /// Binds a set of pattern variables into the current scope.
    pub fn extend(&mut self, bindings: Vec<(Ident<'a>, VarBinding<'a>)>) {
        for (name, binding) in bindings {
            self.add_var(name, binding);
        }
    }

    /// Binds an unnamed parameter (`_: T` or `~_: T`) under a synthetic name
    /// so that it can still be resolved as an implicit inside the function
    /// body.
    pub fn bind_unnamed_param(&mut self, index: usize, tp: TypeId<'a>) {
        let name = unnamed_param_name(self.db, index);
        self.add_var(name, VarBinding { tp, is_mut: false });
    }

    /// Inserts `bindings` into the current scope, returning the previous
    /// bindings they shadow so [`Env::pop_bindings`] can restore them.
    fn push_bindings(
        &mut self,
        bindings: Vec<(Ident<'a>, VarBinding<'a>)>,
    ) -> Vec<(Ident<'a>, Option<VarBinding<'a>>)> {
        let scope = self.scopes.last_mut().unwrap();
        let mut saved = Vec::with_capacity(bindings.len());
        for (name, binding) in bindings {
            let old = scope.insert(name, binding);
            saved.push((name, old));
        }
        saved
    }

    /// Undoes a [`Env::push_bindings`], restoring any shadowed bindings.
    fn pop_bindings(&mut self, saved: Vec<(Ident<'a>, Option<VarBinding<'a>>)>) {
        let scope = self.scopes.last_mut().unwrap();
        for (name, old) in saved.into_iter().rev() {
            match old {
                Some(binding) => {
                    scope.insert(name, binding);
                }
                None => {
                    scope.remove(&name);
                }
            }
        }
    }

    /// Infers the type of `e` and checks it against the expected type `tp`,
    /// reporting a [`Diagnostic::type_mismatch`] if they are incompatible.
    ///
    /// When `exp_mut` is set, `e` must additionally be a mutable place.
    ///
    /// Returns whether the check succeeded: `false` when the inferred type
    /// could not be coerced into `tp` (the mismatch is reported) or when
    /// `e` is not the mutable place `exp_mut` requires. Callers that infer
    /// can use the flag to avoid compounding an already-reported failure
    /// with follow-up diagnostics.
    pub fn check_expr(&mut self, e: ExprId<'a>, tp: TypeId<'a>, exp_mut: bool) -> bool {
        // Issue #36: an anonymous struct literal `.{ .. }` checked against a
        // variant type is a variant value selecting the named alternative.
        // The expected type is what disambiguates the two readings of
        // `.{ .. }` (struct literal vs. variant value). A *named* literal
        // `T .{ .. }` carries its own type and is handled in `infer_expr`.
        if matches!(e.data(self.db), ExprData::Struct(None, _))
            && matches!(self.resolve(tp).data(self.db), TypeData::Variant(_))
        {
            let items = match e.data(self.db) {
                ExprData::Struct(_, items) => items.clone(),
                _ => unreachable!(),
            };
            if self.check_variant_selection(e, &items, tp) {
                self.type_map.insert(e, tp);
                true
            } else {
                self.type_map.insert(e, TypeData::Error.wrap(self.db));
                false
            }
        } else {
            let (tp_inferred, mut_inferred) = self.infer_expr_expected(e, Some(tp));
            let ok = self.coerce_into(tp_inferred, tp) && (!exp_mut || mut_inferred);
            if !ok {
                let mut diag = Diagnostic::type_mismatch(
                    self.db,
                    e.span(self.db),
                    tp,
                    tp_inferred,
                    self.source,
                );
                // If a local binding shadowed a top-level value of the same
                // name, point the user at the explicit path.
                if let ExprData::Var(path) = e.data(self.db)
                    && path.segments.len() == 1
                    && matches!(self.resolved_vars.get(&e), Some(VarRef::Local(_)))
                {
                    diag.notes.extend(self.shadowed_notes(path.segments[0]));
                }
                diag.notes
                    .extend(self.shadowed_callee_notes.iter().cloned());
                self.emit(diag);
            }
            ok
        }
    }

    /// Checks that the struct-literal fields `items` select a valid alternative
    /// of the variant type `variant_tp` (issue #36): there must be exactly one
    /// field, its name must be one of the variant's alternatives, and its value
    /// must coerce to that alternative's payload type. Reports a diagnostic and
    /// returns `false` when the selection itself is invalid; a bad payload is
    /// reported by the recursive [`Env::check_expr`] call. The caller records
    /// the resulting type for the expression.
    fn check_variant_selection(
        &mut self,
        e: ExprId<'a>,
        items: &[(Ident<'a>, ExprId<'a>)],
        variant_tp: TypeId<'a>,
    ) -> bool {
        let db = self.db;
        let alts = match self.resolve(variant_tp).data(db) {
            TypeData::Variant(alts) => alts.clone(),
            _ => unreachable!("caller verified the expected type is a variant"),
        };
        if items.len() != 1 {
            self.emit(Diagnostic::variant_arity(
                db,
                e.span(db),
                items.len(),
                self.source,
            ));
            return false;
        }
        let (tag, expr) = items[0];
        let payload_tp = match alts.iter().find(|(n, _)| *n == tag) {
            Some((_, tp)) => *tp,
            None => {
                self.emit(Diagnostic::unknown_variant_alt(
                    db,
                    e.span(db),
                    tag,
                    self.source,
                ));
                return false;
            }
        };
        self.check_expr(expr, payload_tp, false);
        true
    }

    /// Type-checks a call expression. When the callee is a path to a
    /// top-level value (not shadowed by a local binding), the name is
    /// resolved by type-directed name resolution across the crate; an
    /// explicit path resolves directly.
    fn infer_call(
        &mut self,
        e: ExprId<'a>,
        fn_expr: ExprId<'a>,
        type_args: Vec<TypeExprId<'a>>,
        args: Vec<CallArg<'a>>,
        expected: Option<TypeId<'a>>,
    ) -> (TypeId<'a>, bool) {
        let db = self.db;
        let (callee_path, local_callee_notes) = match fn_expr.data(db) {
            ExprData::Var(path) => {
                // A local binding shadows any top-level value.
                let shadowed = path.segments.len() == 1
                    && self
                        .scopes
                        .iter()
                        .rev()
                        .any(|scope| scope.contains_key(&path.segments[0]));
                if shadowed {
                    (None, self.shadowed_notes(path.segments[0]))
                } else {
                    (Some(path), vec![])
                }
            }
            _ => (None, vec![]),
        };
        let (sig, implicit_names) = if let Some(path) = callee_path {
            match self.resolve_callee(&path, &type_args, &args, expected, fn_expr.span(db)) {
                Some(callee) => {
                    self.resolved_vars.insert(fn_expr, callee.var_ref);
                    self.type_map.insert(fn_expr, callee.fn_tp);
                    (callee.sig, callee.implicit_names)
                }
                None => return (TypeData::Error.wrap(db), false),
            }
        } else {
            let (fn_tp, _) = self.infer_expr(fn_expr);
            let sig = match self.resolve(fn_tp).data(db) {
                TypeData::Fn(sig) => sig,
                TypeData::Error => return (TypeData::Error.wrap(db), true),
                _ => {
                    let mut diag = Diagnostic::not_a_function(db, fn_expr.span(db), self.source);
                    diag.notes.extend(local_callee_notes.clone());
                    self.emit(diag);
                    return (TypeData::Error.wrap(db), true);
                }
            };
            // Function values carry no parameter names, so their implicit
            // parameters can only be resolved automatically.
            (sig, vec![])
        };
        let resolved_type_args: Vec<TypeId> = type_args
            .into_iter()
            .map(|tp| resolve::resolve_type(db, self.loader, self.module, tp, &self.type_params))
            .collect();
        // Instantiate the signature: an unapplied call gets one fresh
        // inference variable per parameter — the arguments determine them,
        // and the ones they leave are erased to `Irrelevant` when their types
        // are zonked — while an applied call substitutes its type arguments
        // as they are.
        let subst = if resolved_type_args.is_empty() {
            Subst::with_fresh(self, sig.params.clone())
        } else {
            // Too many type arguments is an error; too few is allowed
            // and the remaining parameters are inferred from the
            // value arguments (partial type application).
            if resolved_type_args.len() > sig.params.len() {
                self.emit(Diagnostic::fn_type_args(
                    db,
                    fn_expr.span(db),
                    sig.params.len(),
                    resolved_type_args.len(),
                    self.source,
                ));
                return (TypeData::Error.wrap(db), false);
            }
            // The type arguments are types: validate their names,
            // arity, and acyclicity. They may name the caller's own
            // type parameters — a generic function may forward its
            // parameters to another.
            for tp in &resolved_type_args {
                check_type(
                    db,
                    self.loader,
                    self.source,
                    fn_expr.span(db),
                    *tp,
                    &mut vec![],
                    &self.type_params,
                );
            }
            let mut args = resolved_type_args;
            for _ in args.len()..sig.params.len() {
                args.push(self.new_unbound_var());
            }
            Subst::new(sig.params.clone(), args)
        };
        let ret_tp = subst.mk(db, sig.ret);
        let param_tps: Vec<TypeId> = sig.args.iter().map(|tp| subst.mk(db, *tp)).collect();

        // If the callee is a local binding shadowing a top-level value, attach
        // that hint to any type mismatch inside the arguments.
        let saved_callee_notes =
            std::mem::replace(&mut self.shadowed_callee_notes, local_callee_notes);

        // Match the written arguments against the parameters.
        // Positional arguments fill the non-implicit parameters in order;
        // explicit implicit arguments (`~name = expr`) match implicit
        // parameters by name.
        let mut provided: Vec<Option<ResolvedCallArg>> =
            (0..param_tps.len()).map(|_| None).collect();
        let mut positional_index = 0;
        let mut positional_count = 0;
        for arg in args {
            match arg.implicit_name {
                None => {
                    positional_count += 1;
                    while positional_index < param_tps.len() && sig.is_implicit(positional_index) {
                        positional_index += 1;
                    }
                    if positional_index >= param_tps.len() {
                        self.emit(Diagnostic::unexpected_argument(
                            db,
                            positional_count,
                            arg.expr.span(db),
                            self.source,
                        ));
                        continue;
                    }
                    self.check_expr(arg.expr, param_tps[positional_index], false);
                    provided[positional_index] = Some(ResolvedCallArg {
                        value: ResolvedArgValue::Expr(arg.expr),
                        tp: param_tps[positional_index],
                    });
                    positional_index += 1;
                }
                Some(name) => {
                    // Explicit implicit argument: match it by name against
                    // the callee's implicit parameters.
                    let matched = implicit_names
                        .iter()
                        .enumerate()
                        .find(|(i, param_name)| **param_name == Some(name) && sig.is_implicit(*i))
                        .map(|(i, _)| i);
                    let Some(i) = matched else {
                        let is_non_implicit = implicit_names
                            .iter()
                            .enumerate()
                            .any(|(j, n)| *n == Some(name) && !sig.is_implicit(j));
                        if is_non_implicit {
                            self.emit(Diagnostic::not_implicit_param(
                                db,
                                arg.expr.span(db),
                                name,
                                self.source,
                            ));
                        } else if implicit_names.is_empty() && sig.implicit.iter().any(|&b| b) {
                            self.emit(Diagnostic::unnamed_implicit_arg(
                                db,
                                arg.expr.span(db),
                                name,
                                self.source,
                            ));
                        } else {
                            self.emit(Diagnostic::unknown_implicit_arg(
                                db,
                                arg.expr.span(db),
                                name,
                                self.source,
                            ));
                        }
                        continue;
                    };
                    if provided[i].is_some() {
                        self.emit(Diagnostic::duplicate_implicit_arg(
                            db,
                            arg.expr.span(db),
                            name,
                            self.source,
                        ));
                        continue;
                    }
                    self.check_expr(arg.expr, param_tps[i], false);
                    provided[i] = Some(ResolvedCallArg {
                        value: ResolvedArgValue::Expr(arg.expr),
                        tp: param_tps[i],
                    });
                }
            }
        }

        // Build the argument list in parameter order, resolving any
        // implicit parameter that was not passed explicitly.
        let mut resolved_args = Vec::with_capacity(param_tps.len());
        let mut reported_missing = false;
        for (i, (param_tp, provided_arg)) in param_tps.iter().zip(provided).enumerate() {
            if let Some(arg) = provided_arg {
                resolved_args.push(arg);
            } else if sig.is_implicit(i) {
                let param_name = implicit_names.get(i).copied().flatten();
                if let Some(arg) = self.resolve_implicit(*param_tp, e.span(db), param_name) {
                    resolved_args.push(arg);
                }
            } else if !reported_missing {
                self.emit(Diagnostic::missing_argument(
                    db,
                    i + 1,
                    e.span(db),
                    *param_tp,
                    self.source,
                ));
                reported_missing = true;
            }
        }
        self.call_args.insert(e, resolved_args);
        self.shadowed_callee_notes = saved_callee_notes;
        (ret_tp, false)
    }

    /// Resolves the callee of a call. A qualified path resolves directly; an
    /// unqualified name gathers every accessible top-level value with that
    /// name and picks by type when there is more than one candidate.
    fn resolve_callee(
        &mut self,
        path: &Path<'a>,
        type_args: &[TypeExprId<'a>],
        args: &[CallArg<'a>],
        expected: Option<TypeId<'a>>,
        span: Span,
    ) -> Option<ResolvedCallee<'a>> {
        let db = self.db;
        if path.segments.len() > 1 {
            let item =
                match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Value) {
                    Ok(ResolvedItem::Value(item)) => item,
                    Ok(ResolvedItem::Type(_)) => {
                        self.emit(Diagnostic::resolve_error(
                            db,
                            span,
                            &resolve::ResolveFailure::WrongNamespace {
                                name: path.display(db),
                                expected: "value",
                            },
                            self.source,
                        ));
                        return None;
                    }
                    Err(failure) => {
                        self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                        return None;
                    }
                };
            let candidate = self.value_candidate(&item);
            return match self.callee_from_candidate(candidate) {
                Some(callee) => Some(callee),
                None => {
                    self.emit(Diagnostic::not_a_function(db, span, self.source));
                    None
                }
            };
        }

        let name = path.segments[0];
        let items = resolve::accessible_values_named(db, self.loader, self.module, name);
        if items.is_empty() {
            // Nothing callable by this name: report the same resolution error
            // as an ordinary value lookup (unknown value, wrong namespace, or
            // a module name used as a value).
            let failure =
                match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Value) {
                    Err(failure) => failure,
                    Ok(_) => unreachable!("no accessible values with this name"),
                };
            self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
            return None;
        }
        if items.len() == 1 {
            let candidate = self.value_candidate(&items[0]);
            return match self.callee_from_candidate(candidate) {
                Some(callee) => Some(callee),
                None => {
                    self.emit(Diagnostic::not_a_function(db, span, self.source));
                    None
                }
            };
        }

        // Type-directed name resolution: keep the candidates whose signature
        // accepts the arguments (and produces a value usable in context).
        let resolved_type_args: Vec<TypeId> = type_args
            .iter()
            .map(|tp| resolve::resolve_type(db, self.loader, self.module, *tp, &self.type_params))
            .collect();
        let candidates: Vec<ValueCandidate<'a>> = items
            .iter()
            .map(|item| self.value_candidate(item))
            .collect();
        let mode = TrialMode::Call {
            type_args: &resolved_type_args,
            args,
            expected,
        };
        let matches = self.matching_candidates(candidates.clone(), &mode);
        match matches.len() {
            1 => {
                let candidate = matches.into_iter().next().unwrap();
                self.callee_from_candidate(candidate)
            }
            0 => {
                let described = self.describe_candidates(&candidates);
                self.emit(Diagnostic::no_matching_function(
                    db,
                    span,
                    name.text(db).clone(),
                    &described,
                    self.source,
                ));
                None
            }
            _ => {
                let described = self.describe_candidates(&matches);
                self.emit(Diagnostic::ambiguous_call(
                    db,
                    span,
                    name.text(db).clone(),
                    &described,
                    self.source,
                ));
                None
            }
        }
    }

    /// Resolves a value path used as an expression. A local binding with the
    /// name always wins; otherwise unqualified names are resolved by
    /// type-directed name resolution across the crate.
    fn resolve_value_use(
        &mut self,
        e: ExprId<'a>,
        path: &Path<'a>,
        expected: Option<TypeId<'a>>,
    ) -> Option<(VarBinding<'a>, VarRef<'a>)> {
        let db = self.db;
        if path.segments.len() == 1 {
            let name = path.segments[0];
            // A local binding always shadows top-level values of the same name.
            if let Some(binding) = self
                .scopes
                .iter()
                .rev()
                .find_map(|scope| scope.get(&name))
                .cloned()
            {
                return Some((binding, VarRef::Local(name)));
            }
            let items = resolve::accessible_values_named(db, self.loader, self.module, name);
            if items.is_empty() {
                let failure = match resolve::resolve_item(
                    db,
                    self.loader,
                    self.module,
                    path,
                    Namespace::Value,
                ) {
                    Err(failure) => failure,
                    Ok(_) => unreachable!("no accessible values with this name"),
                };
                self.emit(Diagnostic::resolve_error(
                    db,
                    e.span(db),
                    &failure,
                    self.source,
                ));
                return None;
            }
            if items.len() == 1 {
                return Some(self.value_binding(&items[0]));
            }
            let candidates: Vec<ValueCandidate<'a>> = items
                .iter()
                .map(|item| self.value_candidate(item))
                .collect();
            let matches = match expected {
                Some(expected) => {
                    self.matching_candidates(candidates.clone(), &TrialMode::Coerce { expected })
                }
                None => candidates.clone(),
            };
            match matches.len() {
                1 => {
                    let candidate = matches.into_iter().next().unwrap();
                    let var_ref = match candidate.kind {
                        ImplicitKind::Var(var_ref) => var_ref,
                        ImplicitKind::Field { .. } => unreachable!("value candidates are bindings"),
                    };
                    let is_mut = match var_ref {
                        VarRef::Global(id) => matches!(
                            resolve::value_by_id(db, self.loader, id),
                            Some(ValueItem::Static { is_mut: true, .. })
                        ),
                        VarRef::Local(_) => false,
                    };
                    Some((
                        VarBinding {
                            tp: candidate.tp,
                            is_mut,
                        },
                        var_ref,
                    ))
                }
                0 => {
                    let described = self.describe_candidates(&candidates);
                    let expected = expected.unwrap();
                    self.emit(Diagnostic::no_matching_value(
                        db,
                        e.span(db),
                        name.text(db).clone(),
                        expected,
                        &described,
                        self.source,
                    ));
                    None
                }
                _ => {
                    let described = self.describe_candidates(&matches);
                    self.emit(Diagnostic::ambiguous_value(
                        db,
                        e.span(db),
                        name.text(db).clone(),
                        &described,
                        self.source,
                    ));
                    None
                }
            }
        } else {
            match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Value) {
                Ok(ResolvedItem::Value(item)) => Some(self.value_binding(&item)),
                Ok(ResolvedItem::Type(_)) => {
                    self.emit(Diagnostic::resolve_error(
                        db,
                        e.span(db),
                        &resolve::ResolveFailure::WrongNamespace {
                            name: path.display(db),
                            expected: "value",
                        },
                        self.source,
                    ));
                    None
                }
                Err(failure) => {
                    self.emit(Diagnostic::resolve_error(
                        db,
                        e.span(db),
                        &failure,
                        self.source,
                    ));
                    None
                }
            }
        }
    }

    /// The binding and reference for a top-level value item.
    fn value_binding(&self, item: &ValueItem<'a>) -> (VarBinding<'a>, VarRef<'a>) {
        let id = item.id();
        let is_mut = matches!(item, ValueItem::Static { is_mut: true, .. });
        let tp = resolve::value_tp(self.db, self.loader, id);
        (VarBinding { tp, is_mut }, VarRef::Global(id))
    }

    /// Notes describing top-level values with `name` that are shadowed by a
    /// local binding, suggesting an explicit `crate::` path.
    fn shadowed_notes(&self, name: Ident<'a>) -> Vec<String> {
        let items = resolve::accessible_values_named(self.db, self.loader, self.module, name);
        items
            .iter()
            .map(|item| {
                let id = item.id();
                let tp = resolve::value_tp(self.db, self.loader, id);
                format!(
                    "`crate::{}` is available but shadowed by a local binding (type {})",
                    id.display(self.db),
                    tp.to_string(self.db)
                )
            })
            .collect()
    }

    /// Builds a resolution candidate for a top-level value item.
    fn value_candidate(&self, item: &ValueItem<'a>) -> ValueCandidate<'a> {
        let id = item.id();
        ValueCandidate {
            kind: ImplicitKind::Var(VarRef::Global(id)),
            tp: resolve::value_tp(self.db, self.loader, id),
        }
    }

    /// Converts a candidate into a call target, or `None` when its type is
    /// not a function type.
    fn callee_from_candidate(
        &mut self,
        candidate: ValueCandidate<'a>,
    ) -> Option<ResolvedCallee<'a>> {
        let sig = match self.resolve(candidate.tp).data(self.db) {
            TypeData::Fn(sig) => sig,
            _ => return None,
        };
        let implicit_names = self.candidate_implicit_names(&candidate);
        let var_ref = match candidate.kind {
            ImplicitKind::Var(var_ref) => var_ref,
            ImplicitKind::Field { .. } => unreachable!("call candidates are bindings"),
        };
        Some(ResolvedCallee {
            fn_tp: TypeData::Fn(sig.clone()).wrap(self.db),
            sig,
            implicit_names,
            var_ref,
        })
    }

    /// The parameter names of a candidate, used to match explicit implicit
    /// arguments (`~name = expr`, issue #45). Only top-level functions carry
    /// parameter names; locals and statics have none.
    fn candidate_implicit_names(&self, candidate: &ValueCandidate<'a>) -> Vec<Option<Ident<'a>>> {
        match &candidate.kind {
            ImplicitKind::Var(VarRef::Global(id)) => {
                match resolve::value_by_id(self.db, self.loader, *id) {
                    Some(ValueItem::Function { def, .. }) => def
                        .args(self.db)
                        .into_iter()
                        .map(|p| match p.pat.data(self.db) {
                            PatternData::Var(name, _) => Some(name),
                            _ => None,
                        })
                        .collect(),
                    _ => vec![],
                }
            }
            _ => vec![],
        }
    }

    /// Formats candidates for diagnostics: qualified name and type.
    fn describe_candidates(&self, candidates: &[ValueCandidate<'a>]) -> Vec<(String, String)> {
        candidates
            .iter()
            .map(|candidate| {
                let name = match candidate.kind {
                    ImplicitKind::Var(VarRef::Global(id)) => id.display(self.db),
                    ImplicitKind::Var(VarRef::Local(x)) => x.text(self.db).clone(),
                    ImplicitKind::Field { .. } => self.candidate_name(&candidate.kind),
                };
                (name, candidate.tp.to_string(self.db))
            })
            .collect()
    }

    /// Returns the candidates that satisfy `mode`, without committing any
    /// inference bindings or diagnostics.
    fn matching_candidates<'m>(
        &mut self,
        candidates: Vec<ValueCandidate<'a>>,
        mode: &TrialMode<'m, 'a>,
    ) -> Vec<ValueCandidate<'a>> {
        let mut out = vec![];
        for candidate in candidates {
            if self.trial_candidate(&candidate, mode) {
                out.push(candidate);
            }
        }
        out
    }

    /// Tests one candidate against `mode` with a snapshot of the inference
    /// state, rolling back afterwards.
    fn trial_candidate<'m>(
        &mut self,
        candidate: &ValueCandidate<'a>,
        mode: &TrialMode<'m, 'a>,
    ) -> bool {
        match mode {
            TrialMode::Coerce { expected } => {
                let snapshot = self.unif_table.snapshot();
                let ok = self.coerce_into(candidate.tp, *expected);
                self.unif_table.rollback_to(snapshot);
                ok
            }
            TrialMode::Call {
                type_args,
                args,
                expected,
            } => {
                let snapshot = self.unif_table.snapshot();
                let type_map = self.type_map.clone();
                let call_args = self.call_args.clone();
                let resolved_vars = self.resolved_vars.clone();
                let previous = self.suppress_diagnostics;
                self.suppress_diagnostics = true;
                let ok = self.trial_call(candidate, type_args, args, *expected);
                self.suppress_diagnostics = previous;
                self.unif_table.rollback_to(snapshot);
                self.type_map = type_map;
                self.call_args = call_args;
                self.resolved_vars = resolved_vars;
                ok
            }
        }
    }

    /// Checks whether `candidate` is callable with the given arguments and
    /// produces a value coercible to `expected`.
    fn trial_call(
        &mut self,
        candidate: &ValueCandidate<'a>,
        type_args: &[TypeId<'a>],
        args: &[CallArg<'a>],
        expected: Option<TypeId<'a>>,
    ) -> bool {
        let db = self.db;
        let sig = match self.resolve(candidate.tp).data(db) {
            TypeData::Fn(sig) => sig,
            _ => return false,
        };
        if type_args.len() > sig.params.len() {
            return false;
        }
        let mut subst_args: Vec<TypeId<'a>> = type_args.to_vec();
        while subst_args.len() < sig.params.len() {
            subst_args.push(self.new_unbound_var());
        }
        let subst = Subst::new(sig.params.clone(), subst_args);
        let param_tps: Vec<TypeId<'a>> = sig.args.iter().map(|tp| subst.mk(db, *tp)).collect();
        let implicit_names = self.candidate_implicit_names(candidate);
        let mut provided = vec![false; param_tps.len()];
        let mut positional_index = 0;
        for arg in args {
            match arg.implicit_name {
                None => {
                    while positional_index < param_tps.len() && sig.is_implicit(positional_index) {
                        positional_index += 1;
                    }
                    if positional_index >= param_tps.len() {
                        return false;
                    }
                    if !self.check_expr(arg.expr, param_tps[positional_index], false) {
                        return false;
                    }
                    provided[positional_index] = true;
                    positional_index += 1;
                }
                Some(name) => {
                    let matched = implicit_names
                        .iter()
                        .enumerate()
                        .find(|(i, param_name)| **param_name == Some(name) && sig.is_implicit(*i))
                        .map(|(i, _)| i);
                    let Some(i) = matched else {
                        return false;
                    };
                    if provided[i] {
                        return false;
                    }
                    if !self.check_expr(arg.expr, param_tps[i], false) {
                        return false;
                    }
                    provided[i] = true;
                }
            }
        }
        for (i, provided) in provided.iter().enumerate() {
            if !*provided && !sig.is_implicit(i) {
                return false;
            }
        }
        if let Some(expected) = expected {
            let ret = subst.mk(db, sig.ret);
            if !self.coerce_into(ret, expected) {
                return false;
            }
        }
        true
    }

    /// Resolves an implicit parameter of type `expected` from the enclosing
    /// scopes, innermost first, with the global environment as the outermost
    /// scope (issue #45).
    ///
    /// A scope with exactly one matching value supplies it; a scope with
    /// several is ambiguous and reports a diagnostic. Fields of struct-typed
    /// bindings are considered alongside the bindings themselves (recursively,
    /// so `x.y.z` is a candidate too), so a typeclass dictionary's fields are
    /// available to its methods.
    fn resolve_implicit(
        &mut self,
        expected: TypeId<'a>,
        span: Span,
        param_name: Option<Ident<'a>>,
    ) -> Option<ResolvedCallArg<'a>> {
        if matches!(self.resolve(expected).data(self.db), TypeData::Error) {
            return None;
        }
        // Snapshot the visible bindings so the search can call `&mut self`
        // helpers without holding a borrow of `self.scopes`.
        let scopes: Vec<Vec<(VarRef<'a>, VarBinding<'a>)>> = self
            .scopes
            .iter()
            .rev()
            .map(|scope| {
                scope
                    .iter()
                    .map(|(k, v)| (VarRef::Local(*k), v.clone()))
                    .collect()
            })
            .collect();

        for scope in scopes {
            let candidates = self.collect_candidates(&scope);
            if let Some(result) = self.resolve_implicit_group(candidates, expected, span) {
                return result;
            }
        }

        // The global environment is the outermost scope. Its bindings are
        // cached per function so repeated implicit lookups do not rebuild
        // them.
        let globals = match self.global_bindings_cache.take() {
            Some(globals) => globals,
            None => self.build_global_bindings(),
        };
        let candidates = self.collect_candidates(&globals);
        self.global_bindings_cache = Some(globals);
        if let Some(result) = self.resolve_implicit_group(candidates, expected, span) {
            return result;
        }
        self.emit(Diagnostic::no_implicit_value(
            self.db,
            span,
            expected,
            param_name,
            self.source,
        ));
        None
    }

    /// Tries to resolve an implicit from one candidate group. Returns
    /// `Some(Some(arg))` on success, `Some(None)` on ambiguity (diagnostic
    /// emitted), and `None` when the group has no match.
    fn resolve_implicit_group(
        &mut self,
        candidates: Vec<ValueCandidate<'a>>,
        expected: TypeId<'a>,
        span: Span,
    ) -> Option<Option<ResolvedCallArg<'a>>> {
        let mode = TrialMode::Coerce { expected };
        let matches = self.matching_candidates(candidates, &mode);
        match matches.len() {
            0 => None,
            1 => Some(self.commit_candidate(matches.into_iter().next().unwrap(), expected)),
            _ => {
                let mut names: Vec<String> = matches
                    .iter()
                    .map(|c| self.candidate_name(&c.kind))
                    .collect();
                names.sort();
                self.emit(Diagnostic::ambiguous_implicit_value(
                    self.db,
                    span,
                    expected,
                    &names,
                    self.source,
                ));
                Some(None)
            }
        }
    }

    /// Collects the values in `bindings`, including fields of struct-typed
    /// bindings (recursively).
    fn collect_candidates(
        &mut self,
        bindings: &[(VarRef<'a>, VarBinding<'a>)],
    ) -> Vec<ValueCandidate<'a>> {
        let mut out = vec![];
        for (base, binding) in bindings {
            let mut seen = vec![];
            self.collect_candidates_from(*base, binding.tp, &[], &mut seen, &mut out);
        }
        out
    }

    /// Recursively collects `tp` (bound to `base` through `path`) and its
    /// struct fields as candidates. `seen` guards against cyclic struct types.
    fn collect_candidates_from(
        &mut self,
        base: VarRef<'a>,
        tp: TypeId<'a>,
        path: &[(TypeId<'a>, Ident<'a>)],
        seen: &mut Vec<TypeId<'a>>,
        out: &mut Vec<ValueCandidate<'a>>,
    ) {
        let resolved = self.resolve(tp);
        if matches!(resolved.data(self.db), TypeData::Error) {
            return;
        }
        let kind = if path.is_empty() {
            ImplicitKind::Var(base)
        } else {
            ImplicitKind::Field {
                base,
                path: path.to_vec(),
            }
        };
        out.push(ValueCandidate { kind, tp });
        let TypeData::Struct(fields) = resolved.data(self.db) else {
            return;
        };
        if seen.contains(&resolved) {
            return;
        }
        seen.push(resolved);
        for (field_name, field_tp) in fields {
            let mut next_path = path.to_vec();
            next_path.push((resolved, field_name));
            self.collect_candidates_from(base, field_tp, &next_path, seen, out);
        }
        seen.pop();
    }

    /// Commits a chosen implicit candidate, unifying its type with the
    /// parameter type.
    fn commit_candidate(
        &mut self,
        candidate: ValueCandidate<'a>,
        expected: TypeId<'a>,
    ) -> Option<ResolvedCallArg<'a>> {
        if !self.coerce_into(candidate.tp, expected) {
            return None;
        }
        Some(ResolvedCallArg {
            value: ResolvedArgValue::Implicit(candidate.kind),
            tp: expected,
        })
    }

    fn var_ref_name(&self, base: VarRef<'a>) -> String {
        match base {
            VarRef::Local(x) => {
                let text = x.text(self.db);
                if text.starts_with('$') {
                    "_".to_string()
                } else {
                    text.clone()
                }
            }
            VarRef::Global(id) => id.qualified.text(self.db).clone(),
        }
    }

    /// A human-readable name for a candidate, used in ambiguity diagnostics.
    fn candidate_name(&self, kind: &ImplicitKind<'a>) -> String {
        match kind {
            ImplicitKind::Var(base) => self.var_ref_name(*base),
            ImplicitKind::Field { base, path } => {
                let mut name = self.var_ref_name(*base);
                for (_, field) in path {
                    name.push('.');
                    name.push_str(field.text(self.db));
                }
                name
            }
        }
    }

    /// Builds the list of crate-accessible top-level values, used as the
    /// outermost implicit scope.
    fn build_global_bindings(&self) -> Vec<(VarRef<'a>, VarBinding<'a>)> {
        let mut out = vec![];
        for item in resolve::accessible_values(self.db, self.loader, self.module) {
            let id = item.id();
            let is_mut = matches!(item, ValueItem::Static { is_mut: true, .. });
            out.push((
                VarRef::Global(id),
                VarBinding {
                    tp: resolve::value_tp(self.db, self.loader, id),
                    is_mut,
                },
            ));
        }
        out
    }

    /// Adds a single variable binding to the innermost scope.
    pub(crate) fn add_var(&mut self, arg: Ident<'a>, binding: VarBinding<'a>) {
        self.scopes.last_mut().unwrap().insert(arg, binding);
    }

    /// Type-checks a pattern against `tp` and returns the variable bindings
    /// it introduces. Tuple patterns must match the value's arity.
    pub fn check_pat(
        &mut self,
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
                    self.emit(Diagnostic::unexpected_tuple(
                        self.db,
                        pat.span(self.db),
                        pats.len(),
                        tp,
                        self.source,
                    ));
                    vec![]
                }
            }
            PatternData::Variant(_, _) => {
                // A variant pattern is only meaningful at the top level of a
                // `match` arm, where the scrutinee's tag is known and the
                // sub-pattern is checked against the selected alternative's
                // payload; `match`'s type checker handles those itself.
                // Reaching here means the pattern is nested inside another
                // pattern or sits in a `let` / parameter position, none of
                // which can dispatch on a runtime tag.
                self.emit(Diagnostic::misplaced_variant_pattern(
                    self.db,
                    pat.span(self.db),
                    self.source,
                ));
                vec![]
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
        let mut call_args = self.call_args.clone();
        for args in call_args.values_mut() {
            for arg in args.iter_mut() {
                arg.tp = self.zonk(arg.tp);
                if let ResolvedArgValue::Implicit(ImplicitKind::Field { path, .. }) = &mut arg.value
                {
                    for (container_tp, _) in path.iter_mut() {
                        *container_tp = self.zonk(*container_tp);
                    }
                }
            }
        }
        InferenceResult {
            type_map,
            call_args,
            resolved_vars: self.resolved_vars.clone(),
        }
    }

    /// Recursively replaces inference variables inside `tp` with concrete
    /// types: constrained variables become their default (`Int64`/`Float32`),
    /// unconstrained ones become [`bytecode::Type::Irrelevant`] — type
    /// arguments no call site determined, whose layout never matters (the
    /// erasure gate keeps them out of sized positions). Named types are
    /// expanded to their definitions, so final inferred types never mention
    /// [`TypeData::Var`] — except for type parameters bound by the enclosing
    /// generic function or by an enclosing `fn[...]` type, which are not
    /// names to expand.
    pub fn zonk(&mut self, tp: TypeId<'a>) -> TypeId<'a> {
        let bound = self.type_params.clone();
        self.zonk_bound(tp, &bound)
    }

    /// The implementation of [`Env::zonk`], with `bound` naming the type
    /// parameters in scope that must be preserved rather than expanded or
    /// turned into [`TypeData::Error`].
    fn zonk_bound(&mut self, tp: TypeId<'a>, bound: &[Ident<'a>]) -> TypeId<'a> {
        let db = self.db;
        let tp = self.resolve_bound(tp, bound);
        match tp.data(db) {
            TypeData::Infer(id) => match self.unif_table.probe_value(id) {
                InferValue::Numeric => TypeData::Primitive(bytecode::Type::Int64).wrap(db),
                InferValue::Float => TypeData::Primitive(bytecode::Type::Float32).wrap(db),
                InferValue::Bound(tp) => self.zonk_bound(tp, bound),
                InferValue::Unbound => TypeData::Primitive(bytecode::Type::Irrelevant).wrap(db),
            },
            // A bound type parameter is not a named type to expand; keep it.
            TypeData::Param(id) if bound.contains(&id) => tp,
            // `resolve` has already expanded every resolvable alias and
            // instantiation; the remaining `Named`s and `NamedApp`s are
            // unresolvable or cyclic. `check_type` has reported them, and the
            // driver aborts before lowering, so `Error` never reaches codegen.
            TypeData::Param(_) | TypeData::Named(_) | TypeData::NamedApp(..) => {
                TypeData::Error.wrap(db)
            }
            TypeData::Error | TypeData::Primitive(_) | TypeData::Range => tp,
            TypeData::Fn(fn_sig) => {
                // The fn type's own parameters are bound inside its signature.
                let mut inner = bound.to_vec();
                inner.extend(fn_sig.params.iter().copied());
                let args = fn_sig
                    .args
                    .into_iter()
                    .map(|tp| self.zonk_bound(tp, &inner))
                    .collect();
                let ret = self.zonk_bound(fn_sig.ret, &inner);
                let sig = FnSig {
                    args,
                    params: fn_sig.params,
                    implicit: fn_sig.implicit,
                    ret,
                };
                TypeData::Fn(sig).wrap(db)
            }
            TypeData::Struct(fields) => TypeData::Struct(
                fields
                    .into_iter()
                    .map(|(n, tp)| (n, self.zonk_bound(tp, bound)))
                    .collect(),
            )
            .wrap(db),
            TypeData::Variant(alts) => TypeData::Variant(
                alts.into_iter()
                    .map(|(n, tp)| (n, self.zonk_bound(tp, bound)))
                    .collect(),
            )
            .wrap(db),
            TypeData::Slice(elem_tp, is_mut) => {
                TypeData::Slice(self.zonk_bound(elem_tp, bound), is_mut).wrap(db)
            }
            TypeData::Ref(elem_tp, is_mut) => {
                TypeData::Ref(self.zonk_bound(elem_tp, bound), is_mut).wrap(db)
            }
            TypeData::Tuple(tps) => TypeData::Tuple(
                tps.into_iter()
                    .map(|tp| self.zonk_bound(tp, bound))
                    .collect(),
            )
            .wrap(db),
            TypeData::Array(n, elem_tp) => {
                TypeData::Array(n, self.zonk_bound(elem_tp, bound)).wrap(db)
            }
        }
    }
}

/// A variable bound in a lexical scope: its type and mutability.
#[derive(Debug, Clone)]
pub struct VarBinding<'a> {
    tp: TypeId<'a>,
    is_mut: bool,
}
