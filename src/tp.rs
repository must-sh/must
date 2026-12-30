//! Type representation and bidirectional type inference.
//!
//! Types are interned [`TypeId`]s wrapping [`TypeData`]. Inference variables
//! ([`InferVar`]) are stored in a union-find table ([`InPlaceUnificationTable`
//! from the `ena` crate) and carry a *constraint* ([`InferValue`]) that records
//! what kind of type they are allowed to be bound to (integer-ish, float, or
//! anything is allowed to be bound to (integer-ish, float, or
//! anything). [`Env`] drives inference over the AST: [`Env::infer_expr`]
//! synthesizes a type for each expression, builds its typed HIR node
//! ([`crate::hir`]), and, when given an expected type, checks it against that
//! type, emitting [`Diagnostic`]s through the salsa accumulator when they
//! disagree. [`Env::zonk`] finally replaces every remaining inference variable
//! with a concrete default type.
//!
//! Named types ([`TypeData::Named`], introduced by `type Name = ...`) are
//! *nominal*: a name denotes a type of its own, and coercion into it is
//! one-way — a value of the underlying type coerces in (an integer becomes a
//! pointer, an anonymous struct becomes a named struct), but a named value
//! never coerces back out. Crossing the boundary requires an explicit `as`
//! cast. See [`Env::coerce_into`] for the full rules.
//!
//! Generic types ([`TypeData::NamedApp`], introduced by `type Name[T, ...] = ...`,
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
    bytecode,
    diagnostic::Diagnostic,
    hir,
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
    /// types are nominal ([`TypeData::Named`]): an anonymous struct coerces
    /// into one, but a named struct never coerces back out.
    Struct(Vec<(Ident<'db>, TypeId<'db>)>),
    /// A variant (sum) type `.{ alt: type | alt: type | ... }` — a tagged
    /// union in which exactly one alternative is active at a time. Each
    /// alternative is a (tag name, payload type) pair; a payload type of
    /// `()` marks a data-free alternative (`.{ none }` ≡ `.{ none: () }`).
    /// Introduced by issue #36. Like anonymous structs, anonymous variants
    /// are structural; a named variant (`type Name = .{ ... }`) is nominal
    /// ([`TypeData::Named`]) and an anonymous variant coerces into it, but a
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

    /// The poison type produced by earlier errors.
    pub fn error(db: &'db dyn Database) -> TypeId<'db> {
        TypeData::Error.wrap(db)
    }

    /// The `bool` type.
    pub fn bool(db: &'db dyn Database) -> TypeId<'db> {
        TypeData::Primitive(bytecode::Type::Bool).wrap(db)
    }

    /// The `u8` type.
    pub fn u8(db: &'db dyn Database) -> TypeId<'db> {
        TypeData::Primitive(bytecode::Type::UInt8).wrap(db)
    }

    /// The `u64` type.
    pub fn u64(db: &'db dyn Database) -> TypeId<'db> {
        TypeData::Primitive(bytecode::Type::UInt64).wrap(db)
    }

    /// The unit type `()`.
    pub fn unit(db: &'db dyn Database) -> TypeId<'db> {
        TypeData::Tuple(vec![]).wrap(db)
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

/// Validates a type expression taken from source: every [`TypeData::Named`]
/// must name a type definition (or be one of `params`, the type parameters
/// of the generic definition being validated), every [`TypeData::NamedApp`]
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

/// The root variable reference of a place expression (`x`, `x.f`, `x[i]`),
/// or `None` for temporaries and dereferences.
fn place_root<'a>(e: &hir::Expr<'a>) -> Option<VarRef<'a>> {
    match &e.kind {
        hir::ExprKind::Var(var_ref) => Some(*var_ref),
        hir::ExprKind::Field { base, .. } => place_root(base),
        hir::ExprKind::Index(base, _) => place_root(base),
        _ => None,
    }
}

/// Whether `e` is a place expression (a variable, field, element, or deref),
/// as opposed to a temporary value.
fn is_place<'a>(e: &hir::Expr<'a>, db: &'a dyn Database, loader: ModuleLoader) -> bool {
    match &e.kind {
        hir::ExprKind::Var(_) | hir::ExprKind::Deref(_) => true,
        hir::ExprKind::Field { base, field } => {
            let base_tp = expand_type(db, loader, base.tp).unwrap_or(base.tp);
            if matches!(base_tp.data(db), TypeData::Slice(..)) && field.text(db).as_str() == "valid"
            {
                return false;
            }
            is_place(base, db, loader)
        }
        hir::ExprKind::Index(base, idx) => {
            !matches!(idx.tp.data(db), TypeData::Range) && is_place(base, db, loader)
        }
        _ => false,
    }
}

/// The root local variable of a place expression, if any.
fn local_root<'a>(e: &hir::Expr<'a>) -> Option<Ident<'a>> {
    match &e.kind {
        hir::ExprKind::Var(VarRef::Local(name)) => Some(*name),
        hir::ExprKind::Field { base, .. } => local_root(base),
        hir::ExprKind::Index(base, _) => local_root(base),
        _ => None,
    }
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

/// The result of inferring an expression: its type, mutability, whether it
/// coerced into the expected type, and the typed HIR node built for it.
#[derive(Debug, Clone)]
pub struct Checked<'a> {
    pub tp: TypeId<'a>,
    pub is_mut: bool,
    /// Whether the expression coerced into the expected type; always true
    /// when no expected type was supplied.
    pub ok: bool,
    pub expr: hir::Expr<'a>,
    /// The span of a subexpression whose value may be a pointer to a local
    /// variable, if any.
    pub escapes: Option<Span<'a>>,
}

impl<'a> Checked<'a> {
    /// A poisoned result for an expression whose type is already erroneous.
    /// `Error` coerces into every type, so the check counts as successful.
    pub fn error(db: &'a dyn Database, span: Span<'a>) -> Self {
        let tp = TypeData::error(db);
        Self {
            tp,
            is_mut: false,
            ok: true,
            expr: hir::Expr {
                kind: hir::ExprKind::Error,
                tp,
                span,
            },
            escapes: None,
        }
    }

    /// A poisoned result for an expression that failed to match its expected
    /// type (e.g. an invalid variant selection). The type is `Error` so later
    /// checks do not cascade, but `ok` is false so TDNR trial checking rejects
    /// the candidate.
    pub fn mismatch(db: &'a dyn Database, span: Span<'a>) -> Self {
        let mut checked = Self::error(db, span);
        checked.ok = false;
        checked
    }

    /// Replaces the HIR expression while preserving the inferred type,
    /// mutability, and coercion status.
    pub fn map_expr(mut self, f: impl FnOnce(hir::Expr<'a>) -> hir::Expr<'a>) -> Self {
        self.expr = f(self.expr);
        self
    }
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
    db: &'a dyn Database,
    /// The type parameters of the generic function being checked, if any.
    /// Empty for ordinary functions: the erasure gate in [`Env::infer_expr`]
    /// and the source-type checks then have nothing to bind or reject.
    type_params: Vec<Ident<'a>>,
    /// When set, diagnostics are dropped instead of accumulated. Used while
    /// trial-checking type-directed name resolution candidates.
    suppress_diagnostics: bool,
    /// Lazily built list of crate-accessible top-level values, reused across
    /// implicit resolutions within one function. Empty means not built yet.
    global_bindings_cache: Vec<(VarRef<'a>, VarBinding<'a>)>,
    /// Notes about a shadowed top-level callee, attached to type mismatches
    /// inside the call's arguments.
    shadowed_callee_notes: Vec<String>,
    /// Whether the expression being checked is a `static` initializer, where
    /// function calls and some pointer operations are not allowed because the
    /// value is evaluated at compile time.
    in_static: bool,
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
    /// a slice.
    pub fn erased_type_param(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type parameter `{}` must have a known size here",
                name.text(db)
            ),
        )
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
        if let Some((first, _)) = candidates.first() {
            diag.notes.push(format!(
                "disambiguate with an explicit path, e.g. `crate::{first}`"
            ));
        }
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
        if let Some((first, _)) = candidates.first() {
            diag.notes.push(format!(
                "disambiguate with an explicit path, e.g. `crate::{first}`"
            ));
        }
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
    is_mut: bool,
}

/// The outcome of resolving an implicit from one candidate group.
enum ImplicitGroupResult<'a> {
    /// The group had no matching candidate; try the next scope.
    NoMatch,
    /// Exactly one candidate matched and was committed.
    Found(hir::CallArg<'a>),
    /// Several candidates matched; a diagnostic was emitted.
    Ambiguous,
}

/// How a candidate is tested during resolution.
enum TrialMode<'m, 'a> {
    /// No type constraint; every candidate matches.
    Any,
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

impl<'a> Env<'a> {
    pub fn new(
        db: &'a dyn Database,
        loader: ModuleLoader,
        module: ModuleId,
        source: Source,
        in_static: bool,
    ) -> Self {
        let scopes = vec![HashMap::new()];
        Self {
            scopes,
            source,
            loader,
            module,
            unif_table: InPlaceUnificationTable::new(),
            db,
            type_params: vec![],
            suppress_diagnostics: false,
            global_bindings_cache: vec![],
            shadowed_callee_notes: vec![],
            in_static,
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
    /// [`TypeData::Named`]): a named type is only ever the same type as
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
            // itself. The catch-all `false` arm is needed so a parameter does
            // not fall into the coercion-into-named arms below, which expand
            // the target and could otherwise accept `T` into `Id[T]`. There is
            // no `(_, Param)` arm: no other arm matches a parameter target,
            // so it falls through to the final `_ => false`.
            (TypeData::Param(id1), TypeData::Param(id2)) => id1 == id2,
            (TypeData::Param(_), _) => false,

            // A named type is nominal: it is only ever the same type as
            // itself, and it never coerces *into* another type — that would
            // be a downcast (a pointer used as an integer, one pointer as
            // another, a named struct as an anonymous one). The catch-all
            // keeps a named source out of the coercion-into-named arms below.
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
            // Likewise, an instantiation source must not match the
            // coercion-into arms below.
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

    /// Infers the type of `e` and builds its typed HIR node. When `expected`
    /// is `Some(tp)`, also checks that the inferred type coerces into `tp`
    /// and reports a mismatch.
    pub fn infer_expr(&mut self, e: ExprId<'a>, expected: Option<TypeId<'a>>) -> Checked<'a> {
        let db = self.db;
        let span = e.span(db);
        // Issue #36: an anonymous struct literal `.{ .. }` checked against a
        // variant type is a variant value selecting the named alternative.
        // The expected type is what disambiguates the two readings of
        // `.{ .. }` (struct literal vs. variant value). A *named* literal
        // `T .{ .. }` carries its own type and is handled below.
        if let Some(expected) = expected
            && matches!(e.data(db), ExprData::Struct(None, _))
            && matches!(self.resolve(expected).data(db), TypeData::Variant(_))
        {
            let items = match e.data(db) {
                ExprData::Struct(_, items) => items.clone(),
                _ => unreachable!(),
            };
            if let Some((tag_index, payload, escapes)) =
                self.check_variant_selection(e, &items, expected)
            {
                return Checked {
                    tp: expected,
                    is_mut: false,
                    ok: true,
                    expr: hir::Expr {
                        kind: hir::ExprKind::Variant {
                            tag_index,
                            payload: Box::new(payload),
                        },
                        tp: expected,
                        span,
                    },
                    escapes,
                };
            }
            return Checked::mismatch(db, span);
        }
        let (tp, is_mut, kind, escapes) = match e.data(db) {
            ExprData::Int(n) => (self.new_numeric_var(), false, hir::ExprKind::Int(n), None),
            ExprData::Float(s) => (self.new_float_var(), false, hir::ExprKind::Float(s), None),
            ExprData::Char(c) => (TypeData::u8(db), false, hir::ExprKind::Char(c), None),
            ExprData::Str(s) => {
                let n = s.text(db).len();
                (
                    TypeData::Array(n + 1, TypeData::u8(db)).wrap(db),
                    false,
                    hir::ExprKind::Str(s),
                    None,
                )
            }
            ExprData::Binop(op, expr, expr1) => {
                use crate::common::Binop::*;
                let (tp, kind) = match op {
                    Add | Sub | Mul | Div | Mod => {
                        let tp = self.new_numeric_var();
                        let a = self.infer_expr(expr, Some(tp));
                        let b = self.infer_expr(expr1, Some(tp));
                        (
                            tp,
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                    Eq | Lt | NEq | Gt | Le | Ge => {
                        // Comparisons accept any two operands of the same
                        // type, including `bool`, so the shared type variable
                        // must stay unconstrained.
                        let tp = self.new_unbound_var();
                        let a = self.infer_expr(expr, Some(tp));
                        let b = self.infer_expr(expr1, Some(tp));
                        (
                            TypeData::bool(db),
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                    And | Or => {
                        let bool_tp = TypeData::bool(db);
                        let a = self.infer_expr(expr, Some(bool_tp));
                        let b = self.infer_expr(expr1, Some(bool_tp));
                        (
                            bool_tp,
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                };
                (tp, false, kind, None)
            }
            ExprData::Unop(op, expr) => {
                use crate::common::Unop::*;
                let (tp, kind) = match op {
                    Neg => {
                        let tp = self.new_numeric_var();
                        let a = self.infer_expr(expr, Some(tp));
                        (tp, hir::ExprKind::Unop(op, Box::new(a.expr)))
                    }
                    Not => {
                        let bool_tp = TypeData::bool(db);
                        let a = self.infer_expr(expr, Some(bool_tp));
                        (bool_tp, hir::ExprKind::Unop(op, Box::new(a.expr)))
                    }
                };
                (tp, false, kind, None)
            }
            ExprData::Let(pat, e1, e2) => {
                let init = self.infer_expr(e1, None);
                let tp1 = init.tp;
                let (hir_pat, mut bindings) = self.check_pat(pat, tp1);
                for (_, binding) in &mut bindings {
                    binding.escapes = init.escapes.is_some();
                }
                // Sequential `let`s in a block share one lexical scope, so
                // implicit resolution sees all of them together (issue #45).
                // Shadowed bindings are restored when the `let` ends.
                let saved = self.push_bindings(bindings);
                let result = self.infer_expr(e2, expected);
                self.pop_bindings(saved);
                let tp = result.tp;
                return result.map_expr(|body| hir::Expr {
                    kind: hir::ExprKind::Let(hir_pat, Box::new(init.expr), Box::new(body)),
                    tp,
                    span,
                });
            }
            ExprData::Var(path) => match self.resolve_value_use(e, &path, expected) {
                Some((binding, var_ref)) => {
                    let escapes = match var_ref {
                        VarRef::Local(name) if self.local_escapes(name) => Some(span),
                        _ => None,
                    };
                    (
                        binding.tp,
                        binding.is_mut,
                        hir::ExprKind::Var(var_ref),
                        escapes,
                    )
                }
                None => (TypeData::error(db), true, hir::ExprKind::Error, None),
            },
            ExprData::FnCall(fn_expr, type_args, args) => {
                self.infer_call(e, fn_expr, type_args, args, expected)
            }
            ExprData::Error => (TypeData::error(db), true, hir::ExprKind::Error, None),
            ExprData::If(cond, th, el) => {
                let cond = self.infer_expr(cond, Some(TypeData::bool(db)));
                let th = self.infer_expr(th, None);
                let tp = th.tp;
                let el = match el {
                    Some(el) => Some(self.infer_expr(el, Some(tp))),
                    None => {
                        if !self.coerce_into(tp, TypeData::unit(db)) {
                            self.emit(Diagnostic::missing_else_branch(db, span, tp, self.source))
                        }
                        None
                    }
                };
                let escapes = th.escapes.or_else(|| el.as_ref().and_then(|e| e.escapes));
                (
                    tp,
                    false,
                    hir::ExprKind::If(
                        Box::new(cond.expr),
                        Box::new(th.expr),
                        el.map(|e| Box::new(e.expr)),
                    ),
                    escapes,
                )
            }
            ExprData::While(cond, body) => {
                let cond = self.infer_expr(cond, Some(TypeData::bool(db)));
                let body = self.infer_expr(body, None);
                (
                    TypeData::unit(db),
                    false,
                    hir::ExprKind::While(Box::new(cond.expr), Box::new(body.expr)),
                    None,
                )
            }
            ExprData::Assign(e1, e2) => {
                let lhs = self.infer_expr(e1, None);
                if !lhs.is_mut {
                    self.emit(Diagnostic::cannot_assign(db, e1.span(db), self.source));
                }
                if self.in_static && matches!(place_root(&lhs.expr), Some(VarRef::Global(_))) {
                    self.emit(Diagnostic::assign_to_static_in_static(
                        db,
                        e1.span(db),
                        self.source,
                    ));
                }
                let rhs = self.infer_expr(e2, Some(lhs.tp));
                self.record_assignment(&lhs.expr, rhs.escapes.is_some());
                (
                    TypeData::unit(db),
                    false,
                    hir::ExprKind::Assign(Box::new(lhs.expr), Box::new(rhs.expr)),
                    None,
                )
            }
            ExprData::AddressOf(inner) => {
                let inner = self.infer_expr(inner, None);
                if self.in_static && !is_place(&inner.expr, db, self.loader) {
                    self.emit(Diagnostic::temporary_address_in_static(
                        db,
                        span,
                        self.source,
                    ));
                }
                // `&e` takes the address of `e`, yielding `&T` / `&mut T`.
                // This applies uniformly to slices (`&[]T` is a reference
                // to the slice header, distinct from `[]T`), whole arrays
                // (`&[N]T`, which can be cast to `[]T` with `as`), and
                // single elements or fields (`&T`). Mutability is inherited
                // from the place.
                let result = match self.resolve(inner.tp).data(db) {
                    TypeData::Error => TypeData::error(db),
                    _ => TypeData::Ref(inner.tp, inner.is_mut).wrap(db),
                };
                let escapes = if self.in_static && !is_place(&inner.expr, db, self.loader) {
                    None
                } else if self.address_is_local(&inner.expr) {
                    Some(span)
                } else {
                    None
                };
                (
                    result,
                    false,
                    hir::ExprKind::AddressOf(Box::new(inner.expr)),
                    escapes,
                )
            }
            ExprData::Deref(inner_expr) => {
                let inner_span = inner_expr.span(db);
                let inner = self.infer_expr(inner_expr, None);
                let (tp, is_mut) = match self.resolve(inner.tp).data(db) {
                    TypeData::Ref(inner_tp, is_mut) => (inner_tp, is_mut),
                    TypeData::Error => (TypeData::error(db), true),
                    _ => {
                        self.emit(Diagnostic::cannot_dereference(db, inner_span, self.source));
                        (TypeData::error(db), true)
                    }
                };
                let escapes = if inner.escapes.is_some()
                    && self.type_contains_pointer(self.pointee_type(inner.tp))
                {
                    Some(span)
                } else {
                    None
                };
                (
                    tp,
                    is_mut,
                    hir::ExprKind::Deref(Box::new(inner.expr)),
                    escapes,
                )
            }
            ExprData::Tuple(exprs) => {
                let mut tps = Vec::with_capacity(exprs.len());
                let mut hirs = Vec::with_capacity(exprs.len());
                let mut escapes = None;
                for expr in exprs {
                    let checked = self.infer_expr(expr, None);
                    tps.push(checked.tp);
                    hirs.push(checked.expr);
                    if escapes.is_none() {
                        escapes = checked.escapes;
                    }
                }
                (
                    TypeData::Tuple(tps).wrap(db),
                    false,
                    hir::ExprKind::Tuple(hirs),
                    escapes,
                )
            }
            ExprData::Bool(b) => (TypeData::bool(db), false, hir::ExprKind::Bool(b), None),
            ExprData::Seq(e1, e2) => {
                let first = self.infer_expr(e1, None);
                let result = self.infer_expr(e2, expected);
                let tp = result.tp;
                return result.map_expr(|second| hir::Expr {
                    kind: hir::ExprKind::Seq(Box::new(first.expr), Box::new(second)),
                    tp,
                    span,
                });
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
                            self.emit(Diagnostic::unknown_type_path(db, span, &path, self.source));
                            return Checked::error(db, span);
                        }
                        Err(failure) => {
                            self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                            return Checked::error(db, span);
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
                            span,
                            item.id.qualified,
                            arity,
                            self.source,
                        ));
                        (TypeData::error(db), false, hir::ExprKind::Error, None)
                    } else {
                        let named_tp = TypeData::Named(item.id).wrap(db);
                        match struct_fields(db, self.loader, item.id) {
                            Some(fields) => {
                                let mut field_hirs: HashMap<Ident, hir::Expr> = HashMap::new();
                                let mut escapes = None;
                                for (field, tp) in fields {
                                    let mut iter = items.extract_if(.., |(name, _)| *name == field);
                                    match (iter.next(), iter.next()) {
                                        (Some((_, expr)), None) => {
                                            let checked = self.infer_expr(expr, Some(tp.1));
                                            if escapes.is_none() {
                                                escapes = checked.escapes;
                                            }
                                            field_hirs.insert(field, checked.expr);
                                        }
                                        (Some(_), Some(_)) => {
                                            self.emit(Diagnostic::duplicate_field(
                                                db,
                                                span,
                                                field,
                                                self.source,
                                            ));
                                        }
                                        (None, _) => {
                                            self.emit(Diagnostic::missing_field(
                                                db,
                                                span,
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
                                        span,
                                        *field,
                                        self.source,
                                    ));
                                }
                                // Build the HIR fields in declaration order.
                                let decl_fields = match self.resolve(named_tp).data(db) {
                                    TypeData::Struct(fields) => fields,
                                    _ => unreachable!("struct_fields found a struct definition"),
                                };
                                let ordered: Vec<(Ident, hir::Expr)> = decl_fields
                                    .into_iter()
                                    .map(|(name, _)| {
                                        let expr =
                                            field_hirs.remove(&name).unwrap_or_else(|| hir::Expr {
                                                kind: hir::ExprKind::Error,
                                                tp: TypeData::error(db),
                                                span,
                                            });
                                        (name, expr)
                                    })
                                    .collect();
                                (named_tp, false, hir::ExprKind::Struct(ordered), escapes)
                            }
                            None => {
                                // Issue #36: the name may name a variant type,
                                // in which case `name .{ .. }` is an explicit
                                // up-cast building a variant value. Otherwise
                                // the name is unbound, or names a type that is
                                // not a struct.
                                if matches!(self.resolve(named_tp).data(db), TypeData::Variant(_)) {
                                    match self.check_variant_selection(e, &items, named_tp) {
                                        Some((tag_index, payload, escapes)) => (
                                            named_tp,
                                            false,
                                            hir::ExprKind::Variant {
                                                tag_index,
                                                payload: Box::new(payload),
                                            },
                                            escapes,
                                        ),
                                        None => {
                                            (TypeData::error(db), false, hir::ExprKind::Error, None)
                                        }
                                    }
                                } else {
                                    self.emit(Diagnostic::not_a_struct(
                                        db,
                                        span,
                                        item.id.qualified,
                                        self.source,
                                    ));
                                    (TypeData::error(db), false, hir::ExprKind::Error, None)
                                }
                            }
                        }
                    }
                }
                None => {
                    // Anonymous struct literal: its type is built from the
                    // fields, in the order they appear.
                    let mut fields = vec![];
                    let mut hirs = vec![];
                    let mut seen: Vec<Ident> = vec![];
                    let mut escapes = None;
                    for (field, expr) in items {
                        if seen.contains(&field) {
                            self.emit(Diagnostic::duplicate_field(db, span, field, self.source));
                        }
                        seen.push(field);
                        let checked = self.infer_expr(expr, None);
                        if escapes.is_none() {
                            escapes = checked.escapes;
                        }
                        fields.push((field, checked.tp));
                        hirs.push((field, checked.expr));
                    }
                    (
                        TypeData::Struct(fields).wrap(db),
                        false,
                        hir::ExprKind::Struct(hirs),
                        escapes,
                    )
                }
            },
            ExprData::Field(expr, ident) => {
                let base = self.infer_expr(expr, None);
                let (tp, is_mut) = match self.resolve(base.tp).data(db) {
                    TypeData::Error => (TypeData::error(db), true),
                    TypeData::Named(id) => {
                        if let Some(tp) = struct_fields(db, self.loader, id)
                            .and_then(|fields| fields.get(&ident).copied())
                        {
                            (tp.1, base.is_mut)
                        } else {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                span,
                                ident,
                                base.tp,
                                self.source,
                            ));
                            (TypeData::error(db), true)
                        }
                    }
                    TypeData::Struct(fields) => {
                        if let Some((_, tp)) = fields.iter().find(|(n, _)| *n == ident) {
                            (*tp, base.is_mut)
                        } else {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                span,
                                ident,
                                base.tp,
                                self.source,
                            ));
                            (TypeData::error(db), true)
                        }
                    }
                    // Slices expose their capability bounds and tag bit.
                    TypeData::Slice(_, _) => match ident.text(db).as_str() {
                        "start" | "end" => (TypeData::u64(db), false),
                        "valid" => (TypeData::bool(db), false),
                        _ => {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                span,
                                ident,
                                base.tp,
                                self.source,
                            ));
                            (TypeData::error(db), true)
                        }
                    },
                    _ => {
                        self.emit(Diagnostic::no_field_on_type(
                            db,
                            span,
                            ident,
                            base.tp,
                            self.source,
                        ));
                        (TypeData::error(db), true)
                    }
                };
                let base_escapes = base.escapes;
                let escapes = {
                    let base_tp = expand_type(db, self.loader, base.tp).unwrap_or(base.tp);
                    if matches!(base_tp.data(db), TypeData::Slice(..)) {
                        if ident.text(db).as_str() == "valid" {
                            None
                        } else {
                            base_escapes
                        }
                    } else if self.type_contains_pointer(tp) {
                        base_escapes
                    } else {
                        None
                    }
                };
                (
                    tp,
                    is_mut,
                    hir::ExprKind::Field {
                        base: Box::new(base.expr),
                        field: ident,
                    },
                    escapes,
                )
            }
            ExprData::Array(exprs) => {
                if exprs.is_empty() {
                    (
                        TypeData::unit(db),
                        false,
                        hir::ExprKind::Array(vec![]),
                        None,
                    )
                } else {
                    let n = exprs.len();
                    let mut iter = exprs.into_iter();
                    // The first element determines the element type; the rest
                    // are checked against it. (`swap_remove(0)` would scramble
                    // the order and infer one element twice.)
                    let first_expr = iter.next().unwrap();
                    let first = self.infer_expr(first_expr, None);
                    let tp = first.tp;
                    let mut escapes = first.escapes;
                    let mut hirs = vec![first.expr];
                    for e in iter {
                        let checked = self.infer_expr(e, Some(tp));
                        if escapes.is_none() {
                            escapes = checked.escapes;
                        }
                        hirs.push(checked.expr);
                    }
                    (
                        TypeData::Array(n, tp).wrap(db),
                        false,
                        hir::ExprKind::Array(hirs),
                        escapes,
                    )
                }
            }
            ExprData::ArrayRepeat(elem, n) => {
                let elem = self.infer_expr(elem, None);
                let tp = elem.tp;
                let escapes = elem.escapes;
                (
                    TypeData::Array(n, tp).wrap(db),
                    false,
                    hir::ExprKind::ArrayRepeat(Box::new(elem.expr), n),
                    escapes,
                )
            }
            ExprData::Index(e1, e2) => {
                let base = self.infer_expr(e1, None);
                let (elem_tp, is_mut) = match self.resolve(base.tp).data(db) {
                    TypeData::Error => (TypeData::error(db), true),
                    TypeData::Slice(tp, is_mut) => (tp, is_mut),
                    TypeData::Array(_, tp) => (tp, base.is_mut),
                    _ => {
                        self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                        (TypeData::error(db), true)
                    }
                };
                let idx = self.infer_expr(e2, None);
                let (tp, is_mut) = match self.resolve(idx.tp).data(db) {
                    TypeData::Error => (TypeData::error(db), true),
                    TypeData::Range => {
                        // Slicing narrows the capability bounds, which needs
                        // the element size; generic element types have it erased.
                        if let Some(param) =
                            layout_param(db, self.loader, elem_tp, &self.type_params, &mut vec![])
                        {
                            self.emit(Diagnostic::erased_type_param(
                                db,
                                e2.span(db),
                                param,
                                self.source,
                            ));
                        }
                        (TypeData::Slice(elem_tp, is_mut).wrap(db), false)
                    }
                    TypeData::Primitive(bytecode::Type::UInt64) => (elem_tp, is_mut),
                    TypeData::Infer(var) => {
                        self.bind_var(var, TypeData::u64(db));
                        (elem_tp, is_mut)
                    }
                    _ => {
                        self.emit(Diagnostic::cannot_index_with(db, e2.span(db), self.source));
                        (TypeData::error(db), true)
                    }
                };
                if self.in_static
                    && matches!(idx.tp.data(db), TypeData::Range)
                    && !is_place(&base.expr, db, self.loader)
                {
                    self.emit(Diagnostic::temporary_address_in_static(
                        db,
                        span,
                        self.source,
                    ));
                }
                let base_escapes = base.escapes;
                let idx_escapes = idx.escapes;
                let escapes = if matches!(idx.tp.data(db), TypeData::Range) {
                    let base_tp = expand_type(db, self.loader, base.tp).unwrap_or(base.tp);
                    if self.in_static && !is_place(&base.expr, db, self.loader) {
                        None
                    } else if matches!(base_tp.data(db), TypeData::Slice(..)) {
                        base_escapes.or(idx_escapes)
                    } else if self.address_is_local(&base.expr) {
                        Some(span)
                    } else {
                        base_escapes.or(idx_escapes)
                    }
                } else if self.type_contains_pointer(tp) {
                    base_escapes.or(idx_escapes)
                } else {
                    None
                };
                (
                    tp,
                    is_mut,
                    hir::ExprKind::Index(Box::new(base.expr), Box::new(idx.expr)),
                    escapes,
                )
            }
            ExprData::IndexAll(e1) => {
                let base = self.infer_expr(e1, None);
                let base_tp = self.resolve(base.tp);
                let (elem_tp, elem_is_mut, narrows_bounds) = match base_tp.data(db) {
                    TypeData::Error => (TypeData::error(db), true, false),
                    TypeData::Array(_, elem) => (elem, base.is_mut, true),
                    TypeData::Slice(elem, is_mut) => (elem, is_mut, false),
                    TypeData::Ref(inner, is_mut) => match self.resolve(inner).data(db) {
                        TypeData::Array(_, elem) => (elem, is_mut, true),
                        _ => {
                            self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                            (TypeData::error(db), true, false)
                        }
                    },
                    _ => {
                        self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                        (TypeData::error(db), true, false)
                    }
                };
                if narrows_bounds
                    && let Some(param) =
                        layout_param(db, self.loader, elem_tp, &self.type_params, &mut vec![])
                {
                    self.emit(Diagnostic::erased_type_param(db, span, param, self.source));
                }
                if self.in_static
                    && matches!(base_tp.data(db), TypeData::Array(..))
                    && !is_place(&base.expr, db, self.loader)
                {
                    self.emit(Diagnostic::temporary_address_in_static(
                        db,
                        span,
                        self.source,
                    ));
                }
                let escapes = {
                    let base_tp = expand_type(db, self.loader, base.tp).unwrap_or(base.tp);
                    if self.in_static
                        && matches!(base_tp.data(db), TypeData::Array(..))
                        && !is_place(&base.expr, db, self.loader)
                    {
                        None
                    } else if matches!(base_tp.data(db), TypeData::Slice(..)) {
                        base.escapes
                    } else if self.address_is_local(&base.expr) {
                        Some(span)
                    } else {
                        base.escapes
                    }
                };
                (
                    TypeData::Slice(elem_tp, elem_is_mut).wrap(db),
                    false,
                    hir::ExprKind::IndexAll(Box::new(base.expr)),
                    escapes,
                )
            }
            ExprData::Range(e1, e2) => {
                let start = self.infer_expr(e1, Some(TypeData::u64(db)));
                let end = self.infer_expr(e2, Some(TypeData::u64(db)));
                (
                    TypeData::Range.wrap(db),
                    false,
                    hir::ExprKind::Range(Box::new(start.expr), Box::new(end.expr)),
                    None,
                )
            }
            ExprData::Cast(expr, tp_expr) => {
                let to_tp =
                    resolve::resolve_type(db, self.loader, self.module, tp_expr, &self.type_params);
                // Validate the source-level target type (unknown names are
                // reported here rather than surfacing as bad casts later).
                check_type(
                    db,
                    self.loader,
                    self.source,
                    span,
                    to_tp,
                    &mut vec![],
                    &self.type_params,
                );
                let inner = self.infer_expr(expr, None);
                let from_tp = inner.tp;
                // The cast rules operate on the resolved structure; the
                // diagnostic below reports the types as the user wrote
                // them, so aliases keep their names.
                let from = self.resolve(from_tp);
                let to = self.resolve(to_tp);
                let result = match (from.data(db), to.data(db)) {
                    (TypeData::Error, _) | (_, TypeData::Error) => TypeData::error(db),
                    // Primitive-to-primitive: smart conversion à la C/Rust.
                    (TypeData::Primitive(_), TypeData::Primitive(_)) => to_tp,
                    // Slices reinterpret to slices of any element type; the
                    // capability bits are unchanged. Mutability may be dropped
                    // but not added.
                    (TypeData::Slice(_, is_mut_from), TypeData::Slice(_, is_mut_to))
                        if !is_mut_to || is_mut_from =>
                    {
                        to_tp
                    }
                    // One-element pointers convert to any other pointer type.
                    (TypeData::Ref(..), TypeData::Ref(..)) => to_tp,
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
                            span,
                            from_tp,
                            to_tp,
                            self.source,
                        ));
                        TypeData::error(db)
                    }
                };
                let escapes = if self.type_contains_pointer(inner.tp) {
                    inner.escapes
                } else {
                    None
                };
                (
                    result,
                    false,
                    hir::ExprKind::Cast {
                        expr: Box::new(inner.expr),
                        to: to_tp,
                    },
                    escapes,
                )
            }
            ExprData::Match(scrutinee, arms) => {
                // The scrutinee must be a variant: `match` dispatches on its
                // runtime tag. Resolve through aliases / instantiations to
                // see the sum type's alternatives.
                let scrut = self.infer_expr(scrutinee, None);
                let scrut_tp = scrut.tp;
                let alts = match self.resolve(scrut_tp).data(db) {
                    TypeData::Variant(alts) => alts,
                    TypeData::Error => return Checked::error(db, span),
                    _ => {
                        self.emit(Diagnostic::not_a_variant(
                            db,
                            scrutinee.span(db),
                            scrut_tp,
                            self.source,
                        ));
                        return Checked::error(db, span);
                    }
                };
                // Every arm produces the same type; a single shared inference
                // variable lets the first arm fix it and the rest coerce into
                // it (reporting a mismatch where they disagree).
                let ret_tp = self.new_unbound_var();
                // Indices of the alternatives covered by some arm, for the
                // exhaustiveness check below.
                let mut covered: Vec<usize> = vec![];
                let mut hir_arms = Vec::with_capacity(arms.len());
                let mut escapes = None;
                for (pat, body) in arms {
                    // A variant pattern dispatches on its tag and destructures
                    // the payload through the sub-pattern. Every other pattern
                    // form is a catch-all that matches all alternatives: a
                    // wildcard binds nothing, a variable binds the whole
                    // scrutinee, and a tuple pattern is a type error against a
                    // variant (reported by `check_pat`).
                    let (hir_pat, mut bindings) = match pat.data(db) {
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
                            let (payload, bindings) = match sub {
                                Some(sub) => {
                                    let (p, b) = self.check_pat(sub, payload_tp);
                                    (Some(Box::new(p)), b)
                                }
                                None => (None, vec![]),
                            };
                            (
                                hir::Pattern {
                                    kind: hir::PatternKind::Variant {
                                        tag_index: alt_idx,
                                        payload,
                                    },
                                    tp: scrut_tp,
                                    span: pat.span(db),
                                },
                                bindings,
                            )
                        }
                        _ => {
                            covered.extend(0..alts.len());
                            self.check_pat(pat, scrut_tp)
                        }
                    };
                    // Bind the arm's pattern variables for the arm body only.
                    for (_, binding) in &mut bindings {
                        binding.escapes = scrut.escapes.is_some();
                    }
                    let saved = self.push_bindings(bindings);
                    let body = self.infer_expr(body, Some(ret_tp));
                    self.pop_bindings(saved);
                    if escapes.is_none() {
                        escapes = body.escapes;
                    }
                    hir_arms.push(hir::MatchArm {
                        pat: hir_pat,
                        body: body.expr,
                    });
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
                        span,
                        &missing,
                        self.source,
                    ));
                }
                (
                    ret_tp,
                    false,
                    hir::ExprKind::Match {
                        scrutinee: Box::new(scrut.expr),
                        arms: hir_arms,
                    },
                    escapes,
                )
            }
        };
        // Erasure gate: inside a generic function, a value whose layout
        // depends on a type parameter cannot be materialized — the function
        // is compiled once, with the parameter's size erased — so report it
        // and poison the type instead of handing the lowerer a `Var(T)`.
        if !self.type_params.is_empty()
            && let Some(param) = layout_param(db, self.loader, tp, &self.type_params, &mut vec![])
        {
            self.emit(Diagnostic::erased_type_param(db, span, param, self.source));
            let tp = TypeData::error(db);
            return Checked {
                tp,
                is_mut,
                ok: true,
                expr: hir::Expr { kind, tp, span },
                escapes,
            };
        }
        let expr = hir::Expr { kind, tp, span };
        let mut ok = true;
        if let Some(expected) = expected {
            ok = self.coerce_into(tp, expected);
            if !ok {
                let mut diag = Diagnostic::type_mismatch(db, span, expected, tp, self.source);
                // If a local binding shadowed a top-level value of the same
                // name, point the user at the explicit path.
                if let ExprData::Var(path) = e.data(db)
                    && path.segments.len() == 1
                    && matches!(&expr.kind, hir::ExprKind::Var(VarRef::Local(_)))
                {
                    diag.notes.extend(self.shadowed_notes(path.segments[0]));
                }
                diag.notes
                    .extend(self.shadowed_callee_notes.iter().cloned());
                self.emit(diag);
            }
        }
        Checked {
            tp,
            is_mut,
            ok,
            expr,
            escapes,
        }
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
        self.add_var(
            name,
            VarBinding {
                tp,
                is_mut: false,
                escapes: false,
            },
        );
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

    /// Checks that the struct-literal fields `items` select a valid alternative
    /// of the variant type `variant_tp` (issue #36): there must be exactly one
    /// field, its name must be one of the variant's alternatives, and its value
    /// must coerce to that alternative's payload type. Reports a diagnostic and
    /// returns `None` when the selection itself is invalid; a bad payload is
    /// reported by the recursive [`Env::infer_expr`] call. On success returns
    /// the selected alternative's index and the typed payload expression.
    fn check_variant_selection(
        &mut self,
        e: ExprId<'a>,
        items: &[(Ident<'a>, ExprId<'a>)],
        variant_tp: TypeId<'a>,
    ) -> Option<(usize, hir::Expr<'a>, Option<Span<'a>>)> {
        let db = self.db;
        let alts = match self.resolve(variant_tp).data(db) {
            TypeData::Variant(alts) => alts,
            _ => unreachable!("caller verified the expected type is a variant"),
        };
        if items.len() != 1 {
            self.emit(Diagnostic::variant_arity(
                db,
                e.span(db),
                items.len(),
                self.source,
            ));
            return None;
        }
        let (tag, expr) = items[0];
        let alt_idx = match alts.iter().position(|(n, _)| *n == tag) {
            Some(i) => i,
            None => {
                self.emit(Diagnostic::unknown_variant_alt(
                    db,
                    e.span(db),
                    tag,
                    self.source,
                ));
                return None;
            }
        };
        let payload_tp = alts[alt_idx].1;
        let checked = self.infer_expr(expr, Some(payload_tp));
        Some((alt_idx, checked.expr, checked.escapes))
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
    ) -> (TypeId<'a>, bool, hir::ExprKind<'a>, Option<Span<'a>>) {
        let db = self.db;
        let span = e.span(db);
        if self.in_static {
            self.emit(Diagnostic::function_call_in_static(db, span, self.source));
        }
        let resolved_type_args: Vec<TypeId> = type_args
            .into_iter()
            .map(|tp| resolve::resolve_type(db, self.loader, self.module, tp, &self.type_params))
            .collect();
        let (sig, implicit_names, local_callee_notes, callee_hir) = match fn_expr.data(db) {
            ExprData::Var(path) => {
                let mode = TrialMode::Call {
                    type_args: &resolved_type_args,
                    args: &args,
                    expected,
                };
                let candidate = match self.resolve_value(fn_expr.span(db), &path, &mode) {
                    Some(candidate) => candidate,
                    None => return (TypeData::error(db), false, hir::ExprKind::Error, None),
                };
                let implicit_names = self.candidate_implicit_names(&candidate);
                let var_ref = match candidate.kind {
                    ImplicitKind::Var(var_ref) => var_ref,
                    ImplicitKind::Field { .. } => unreachable!("value candidates are bindings"),
                };
                let local_notes = match var_ref {
                    VarRef::Local(name) => self.shadowed_notes(name),
                    VarRef::Global(_) => vec![],
                };
                let sig = match self.resolve(candidate.tp).data(db) {
                    TypeData::Fn(sig) => sig,
                    TypeData::Error => {
                        return (TypeData::error(db), true, hir::ExprKind::Error, None);
                    }
                    _ => {
                        let mut diag =
                            Diagnostic::not_a_function(db, fn_expr.span(db), self.source);
                        diag.notes.extend(local_notes.clone());
                        self.emit(diag);
                        return (TypeData::error(db), true, hir::ExprKind::Error, None);
                    }
                };
                let callee_hir = hir::Expr {
                    kind: hir::ExprKind::Var(var_ref),
                    tp: TypeData::Fn(sig.clone()).wrap(db),
                    span: fn_expr.span(db),
                };
                (sig, implicit_names, local_notes, callee_hir)
            }
            _ => {
                let checked = self.infer_expr(fn_expr, None);
                let fn_tp = checked.tp;
                let sig = match self.resolve(fn_tp).data(db) {
                    TypeData::Fn(sig) => sig,
                    TypeData::Error => {
                        return (TypeData::error(db), true, hir::ExprKind::Error, None);
                    }
                    _ => {
                        self.emit(Diagnostic::not_a_function(
                            db,
                            fn_expr.span(db),
                            self.source,
                        ));
                        return (TypeData::error(db), true, hir::ExprKind::Error, None);
                    }
                };
                // Function values carry no parameter names, so their implicit
                // parameters can only be resolved automatically.
                (sig, vec![], vec![], checked.expr)
            }
        };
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
                return (TypeData::error(db), false, hir::ExprKind::Error, None);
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
            let mut args = resolved_type_args.clone();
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
        let mut provided: Vec<Option<hir::CallArg>> = (0..param_tps.len()).map(|_| None).collect();
        let mut arg_escapes = None;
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
                    let checked = self.infer_expr(arg.expr, Some(param_tps[positional_index]));
                    if arg_escapes.is_none() {
                        arg_escapes = checked.escapes;
                    }
                    provided[positional_index] = Some(hir::CallArg {
                        expr: checked.expr,
                        tp: param_tps[positional_index],
                        implicit: false,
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
                    let checked = self.infer_expr(arg.expr, Some(param_tps[i]));
                    if arg_escapes.is_none() {
                        arg_escapes = checked.escapes;
                    }
                    provided[i] = Some(hir::CallArg {
                        expr: checked.expr,
                        tp: param_tps[i],
                        implicit: false,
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
                if let Some(arg) = self.resolve_implicit(*param_tp, span, param_name) {
                    if arg_escapes.is_none() && self.value_escapes(&arg.expr) {
                        arg_escapes = Some(span);
                    }
                    resolved_args.push(arg);
                }
            } else if !reported_missing {
                self.emit(Diagnostic::missing_argument(
                    db,
                    i + 1,
                    span,
                    *param_tp,
                    self.source,
                ));
                reported_missing = true;
            }
        }
        self.shadowed_callee_notes = saved_callee_notes;
        let escapes = if self.type_contains_pointer(ret_tp) {
            arg_escapes
        } else {
            None
        };
        (
            ret_tp,
            false,
            hir::ExprKind::Call {
                callee: Box::new(callee_hir),
                type_args: resolved_type_args,
                args: resolved_args,
            },
            escapes,
        )
    }

    /// Resolves a value path. A local binding with the name always wins.
    /// Qualified paths resolve directly. An unqualified name with several
    /// top-level candidates is filtered by `mode` (type-directed name
    /// resolution); a single candidate is returned as-is and checked by the
    /// caller.
    fn resolve_value<'m>(
        &mut self,
        span: Span,
        path: &Path<'a>,
        mode: &TrialMode<'m, 'a>,
    ) -> Option<ValueCandidate<'a>> {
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
                return Some(ValueCandidate {
                    kind: ImplicitKind::Var(VarRef::Local(name)),
                    tp: binding.tp,
                    is_mut: binding.is_mut,
                });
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
                self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                return None;
            }
            if items.len() == 1 {
                return Some(self.value_candidate(&items[0]));
            }
            let candidates: Vec<ValueCandidate<'a>> = items
                .iter()
                .map(|item| self.value_candidate(item))
                .collect();
            let matches = self.matching_candidates(candidates.clone(), mode);
            match matches.len() {
                1 => Some(matches.into_iter().next().unwrap()),
                0 => {
                    let described = self.describe_candidates(&candidates);
                    match mode {
                        TrialMode::Call { .. } => self.emit(Diagnostic::no_matching_function(
                            db,
                            span,
                            name.text(db).clone(),
                            &described,
                            self.source,
                        )),
                        TrialMode::Coerce { expected } => self.emit(Diagnostic::no_matching_value(
                            db,
                            span,
                            name.text(db).clone(),
                            *expected,
                            &described,
                            self.source,
                        )),
                        TrialMode::Any => unreachable!("Any mode keeps every candidate"),
                    }
                    None
                }
                _ => {
                    let described = self.describe_candidates(&matches);
                    match mode {
                        TrialMode::Call { .. } => self.emit(Diagnostic::ambiguous_call(
                            db,
                            span,
                            name.text(db).clone(),
                            &described,
                            self.source,
                        )),
                        _ => self.emit(Diagnostic::ambiguous_value(
                            db,
                            span,
                            name.text(db).clone(),
                            &described,
                            self.source,
                        )),
                    }
                    None
                }
            }
        } else {
            match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Value) {
                Ok(ResolvedItem::Value(item)) => Some(self.value_candidate(&item)),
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
                    None
                }
                Err(failure) => {
                    self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                    None
                }
            }
        }
    }

    /// Resolves a value path used as an expression, with type-directed name
    /// resolution for unqualified names.
    fn resolve_value_use(
        &mut self,
        e: ExprId<'a>,
        path: &Path<'a>,
        expected: Option<TypeId<'a>>,
    ) -> Option<(VarBinding<'a>, VarRef<'a>)> {
        let mode = match expected {
            Some(expected) => TrialMode::Coerce { expected },
            None => TrialMode::Any,
        };
        let candidate = self.resolve_value(e.span(self.db), path, &mode)?;
        let var_ref = match candidate.kind {
            ImplicitKind::Var(var_ref) => var_ref,
            ImplicitKind::Field { .. } => unreachable!("value candidates are bindings"),
        };
        Some((
            VarBinding {
                tp: candidate.tp,
                is_mut: candidate.is_mut,
                escapes: false,
            },
            var_ref,
        ))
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
        let is_mut = matches!(item, ValueItem::Static { is_mut: true, .. });
        ValueCandidate {
            kind: ImplicitKind::Var(VarRef::Global(id)),
            tp: resolve::value_tp(self.db, self.loader, id),
            is_mut,
        }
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
        if matches!(mode, TrialMode::Any) {
            return candidates;
        }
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
            TrialMode::Any => true,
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
                let previous = self.suppress_diagnostics;
                self.suppress_diagnostics = true;
                let ok = self.trial_call(candidate, type_args, args, *expected);
                self.suppress_diagnostics = previous;
                self.unif_table.rollback_to(snapshot);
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
                    if !self
                        .infer_expr(arg.expr, Some(param_tps[positional_index]))
                        .ok
                    {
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
                    if !self.infer_expr(arg.expr, Some(param_tps[i])).ok {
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
        span: Span<'a>,
        param_name: Option<Ident<'a>>,
    ) -> Option<hir::CallArg<'a>> {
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
            match self.resolve_implicit_group(candidates, expected, span) {
                ImplicitGroupResult::NoMatch => continue,
                ImplicitGroupResult::Found(arg) => return Some(arg),
                ImplicitGroupResult::Ambiguous => return None,
            }
        }

        // The global environment is the outermost scope. Its bindings are
        // cached per function so repeated implicit lookups do not rebuild
        // them.
        if self.global_bindings_cache.is_empty() {
            let globals = self.build_global_bindings();
            self.global_bindings_cache = globals;
        }
        // `collect_candidates` takes `&mut self`, so move the cached Vec out
        // for the call and put it back afterwards instead of cloning it on
        // every implicit lookup.
        let globals = std::mem::take(&mut self.global_bindings_cache);
        let candidates = self.collect_candidates(&globals);
        self.global_bindings_cache = globals;
        match self.resolve_implicit_group(candidates, expected, span) {
            ImplicitGroupResult::NoMatch => {}
            ImplicitGroupResult::Found(arg) => return Some(arg),
            ImplicitGroupResult::Ambiguous => return None,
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

    /// Tries to resolve an implicit from one candidate group.
    fn resolve_implicit_group(
        &mut self,
        candidates: Vec<ValueCandidate<'a>>,
        expected: TypeId<'a>,
        span: Span<'a>,
    ) -> ImplicitGroupResult<'a> {
        let mode = TrialMode::Coerce { expected };
        let matches = self.matching_candidates(candidates, &mode);
        match matches.len() {
            0 => ImplicitGroupResult::NoMatch,
            1 => match self.commit_candidate(matches.into_iter().next().unwrap(), expected, span) {
                Some(arg) => ImplicitGroupResult::Found(arg),
                None => ImplicitGroupResult::NoMatch,
            },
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
                ImplicitGroupResult::Ambiguous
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
            self.collect_candidates_from(
                *base,
                binding.tp,
                binding.is_mut,
                &[],
                &mut seen,
                &mut out,
            );
        }
        out
    }

    /// Recursively collects `tp` (bound to `base` through `path`) and its
    /// struct fields as candidates. `seen` guards against cyclic struct types.
    fn collect_candidates_from(
        &mut self,
        base: VarRef<'a>,
        tp: TypeId<'a>,
        is_mut: bool,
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
        out.push(ValueCandidate {
            kind,
            tp,
            is_mut: path.is_empty() && is_mut,
        });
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
            self.collect_candidates_from(base, field_tp, false, &next_path, seen, out);
        }
        seen.pop();
    }

    /// Commits a chosen implicit candidate, unifying its type with the
    /// parameter type and materializing it as an ordinary HIR expression.
    fn commit_candidate(
        &mut self,
        candidate: ValueCandidate<'a>,
        expected: TypeId<'a>,
        span: Span<'a>,
    ) -> Option<hir::CallArg<'a>> {
        if !self.coerce_into(candidate.tp, expected) {
            return None;
        }
        let expr = self.implicit_expr(&candidate.kind, candidate.tp, span);
        Some(hir::CallArg {
            expr,
            tp: expected,
            implicit: true,
        })
    }

    /// Builds the HIR expression for a resolved implicit value: a variable,
    /// or a chain of field projections from one. The expression's span is the
    /// call site, since the implicit argument is not written in source.
    fn implicit_expr(
        &self,
        kind: &ImplicitKind<'a>,
        tp: TypeId<'a>,
        span: Span<'a>,
    ) -> hir::Expr<'a> {
        match kind {
            ImplicitKind::Var(var_ref) => hir::Expr {
                kind: hir::ExprKind::Var(*var_ref),
                tp,
                span,
            },
            ImplicitKind::Field { base, path } => {
                // `path[0].0` is the resolved type of the base binding; each
                // subsequent entry's container type is the previous field's
                // resolved type, and the candidate's `tp` is the final
                // field's type.
                let mut expr = hir::Expr {
                    kind: hir::ExprKind::Var(*base),
                    tp: path[0].0,
                    span,
                };
                for (i, (_, field)) in path.iter().enumerate() {
                    let field_tp = if i + 1 < path.len() {
                        path[i + 1].0
                    } else {
                        tp
                    };
                    expr = hir::Expr {
                        kind: hir::ExprKind::Field {
                            base: Box::new(expr),
                            field: *field,
                        },
                        tp: field_tp,
                        span,
                    };
                }
                expr
            }
        }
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
                    escapes: false,
                },
            ));
        }
        out
    }

    /// Adds a single variable binding to the innermost scope.
    pub(crate) fn add_var(&mut self, arg: Ident<'a>, binding: VarBinding<'a>) {
        self.scopes.last_mut().unwrap().insert(arg, binding);
    }

    /// Whether the local binding `name` may hold a pointer to a local
    /// variable.
    fn local_escapes(&self, name: Ident<'a>) -> bool {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&name))
            .map(|b| b.escapes)
            .unwrap_or(false)
    }

    /// Marks the local binding `name` as possibly holding a pointer to a
    /// local variable. Taint is monotonic: once tainted, a binding stays
    /// tainted, which keeps assignments inside branches and loops sound.
    fn set_local_escapes(&mut self, name: Ident<'a>) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(binding) = scope.get_mut(&name) {
                binding.escapes = true;
                return;
            }
        }
    }

    /// Marks every local binding as possibly holding a pointer to a local
    /// variable.
    fn mark_all_escapes(&mut self) {
        for scope in &mut self.scopes {
            for binding in scope.values_mut() {
                binding.escapes = true;
            }
        }
    }

    /// Records that `lhs` is assigned a value that may be a pointer to a
    /// local variable.
    fn record_assignment(&mut self, lhs: &hir::Expr<'a>, escapes: bool) {
        if !escapes {
            return;
        }
        match &lhs.kind {
            hir::ExprKind::Var(VarRef::Local(name)) => self.set_local_escapes(*name),
            hir::ExprKind::Field { base, .. } | hir::ExprKind::Index(base, _) => {
                if let Some(name) = local_root(base) {
                    self.set_local_escapes(name);
                }
            }
            hir::ExprKind::Deref(inner) if self.address_is_local(inner) => {
                self.mark_all_escapes();
            }
            _ => {}
        }
    }

    /// Whether taking the address of `e` yields a pointer to local storage
    /// (a local variable or a temporary) rather than to a static.
    fn address_is_local(&self, e: &hir::Expr<'a>) -> bool {
        match &e.kind {
            hir::ExprKind::Var(VarRef::Local(_)) => true,
            hir::ExprKind::Var(VarRef::Global(_)) => false,
            hir::ExprKind::Field { base, .. } => self.address_is_local(base),
            hir::ExprKind::Index(base, idx) => {
                if matches!(idx.tp.data(self.db), TypeData::Range) {
                    return true;
                }
                let base_tp = expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                    self.value_escapes(base)
                } else {
                    self.address_is_local(base)
                }
            }
            hir::ExprKind::Deref(inner) => self.value_escapes(inner),
            // Any other expression is a temporary on the stack.
            _ => true,
        }
    }

    /// Whether the value of `e` may be or contain a pointer to local storage.
    fn value_escapes(&self, e: &hir::Expr<'a>) -> bool {
        match &e.kind {
            hir::ExprKind::Var(VarRef::Local(name)) => self.local_escapes(*name),
            hir::ExprKind::Var(VarRef::Global(_)) => false,
            hir::ExprKind::Field { base, field } => {
                let base_tp = expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                    field.text(self.db).as_str() != "valid" && self.value_escapes(base)
                } else {
                    self.type_contains_pointer(e.tp) && self.value_escapes(base)
                }
            }
            hir::ExprKind::Index(base, idx) => {
                if matches!(idx.tp.data(self.db), TypeData::Range) {
                    let base_tp = expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                    if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                        self.value_escapes(base)
                    } else {
                        self.address_is_local(base) || self.value_escapes(base)
                    }
                } else {
                    self.type_contains_pointer(e.tp) && self.value_escapes(base)
                }
            }
            hir::ExprKind::IndexAll(base) => {
                let base_tp = expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                    self.value_escapes(base)
                } else {
                    self.address_is_local(base) || self.value_escapes(base)
                }
            }
            hir::ExprKind::Deref(inner) => {
                self.value_escapes(inner) && self.type_contains_pointer(self.pointee_type(inner.tp))
            }
            hir::ExprKind::AddressOf(inner) => self.address_is_local(inner),
            hir::ExprKind::Struct(fields) => fields.iter().any(|(_, f)| self.value_escapes(f)),
            hir::ExprKind::Tuple(exprs) => exprs.iter().any(|f| self.value_escapes(f)),
            hir::ExprKind::Array(exprs) => exprs.iter().any(|f| self.value_escapes(f)),
            hir::ExprKind::ArrayRepeat(expr, _) => self.value_escapes(expr),
            hir::ExprKind::Variant { payload, .. } => self.value_escapes(payload),
            hir::ExprKind::Cast { expr, .. } => {
                self.type_contains_pointer(expr.tp) && self.value_escapes(expr)
            }
            hir::ExprKind::If(_, th, el) => {
                self.value_escapes(th) || el.as_ref().is_some_and(|e| self.value_escapes(e))
            }
            hir::ExprKind::Seq(_, e2) => self.value_escapes(e2),
            hir::ExprKind::Match { arms, .. } => arms.iter().any(|a| self.value_escapes(&a.body)),
            _ => false,
        }
    }

    /// Whether `tp` contains a pointer, slice, or function type anywhere.
    fn type_contains_pointer(&self, tp: TypeId<'a>) -> bool {
        let tp = expand_type(self.db, self.loader, tp).unwrap_or(tp);
        match tp.data(self.db) {
            TypeData::Ref(..) | TypeData::Slice(..) | TypeData::Fn(..) => true,
            TypeData::Struct(fields) => {
                fields.iter().any(|(_, tp)| self.type_contains_pointer(*tp))
            }
            TypeData::Tuple(items) => items.iter().any(|tp| self.type_contains_pointer(*tp)),
            TypeData::Variant(alts) => alts.iter().any(|(_, tp)| self.type_contains_pointer(*tp)),
            TypeData::Array(_, elem) => self.type_contains_pointer(elem),
            _ => false,
        }
    }

    /// The pointee type of a reference type, or `tp` itself if it is not a
    /// reference.
    fn pointee_type(&self, tp: TypeId<'a>) -> TypeId<'a> {
        let tp = expand_type(self.db, self.loader, tp).unwrap_or(tp);
        match tp.data(self.db) {
            TypeData::Ref(inner, _) => inner,
            _ => tp,
        }
    }

    /// Type-checks a pattern against `tp`, returning its typed HIR node and
    /// the variable bindings it introduces. Tuple patterns must match the
    /// value's arity.
    pub fn check_pat(
        &mut self,
        pat: PatternId<'a>,
        tp: TypeId<'a>,
    ) -> (hir::Pattern<'a>, Vec<(Ident<'a>, VarBinding<'a>)>) {
        let span = pat.span(self.db);
        match pat.data(self.db) {
            PatternData::Wildcard => (
                hir::Pattern {
                    kind: hir::PatternKind::Wildcard,
                    tp,
                    span,
                },
                vec![],
            ),
            PatternData::Var(name, is_mut) => (
                hir::Pattern {
                    kind: hir::PatternKind::Var(name, is_mut),
                    tp,
                    span,
                },
                vec![(
                    name,
                    VarBinding {
                        tp,
                        is_mut,
                        escapes: false,
                    },
                )],
            ),
            PatternData::Tuple(pats) => {
                if let TypeData::Tuple(tps) = tp.data(self.db)
                    && tps.len() == pats.len()
                {
                    let mut hir_pats = Vec::with_capacity(pats.len());
                    let mut bindings = vec![];
                    for (pat, tp) in pats.into_iter().zip(tps) {
                        let (p, b) = self.check_pat(pat, tp);
                        hir_pats.push(p);
                        bindings.extend(b);
                    }
                    (
                        hir::Pattern {
                            kind: hir::PatternKind::Tuple(hir_pats),
                            tp,
                            span,
                        },
                        bindings,
                    )
                } else {
                    self.emit(Diagnostic::unexpected_tuple(
                        self.db,
                        span,
                        pats.len(),
                        tp,
                        self.source,
                    ));
                    (
                        hir::Pattern {
                            kind: hir::PatternKind::Error,
                            tp,
                            span,
                        },
                        vec![],
                    )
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
                    span,
                    self.source,
                ));
                (
                    hir::Pattern {
                        kind: hir::PatternKind::Error,
                        tp,
                        span,
                    },
                    vec![],
                )
            }
        }
    }

    /// Consumes the environment and zonks a typed function definition,
    /// replacing every inference variable in its signature and body with its
    /// concrete type.
    pub fn finish_fn(mut self, func: hir::FnDef<'a>) -> hir::FnDef<'a> {
        let hir::FnDef {
            name,
            is_ext,
            is_pub,
            type_params,
            params,
            ret,
            body,
            span,
        } = func;
        let params = params
            .into_iter()
            .map(|param| hir::Param {
                pat: self.zonk_hir_pat(param.pat),
                implicit: param.implicit,
            })
            .collect();
        let ret = self.zonk(ret);
        let body = body.map(|body| self.zonk_hir_expr(body));
        hir::FnDef {
            name,
            is_ext,
            is_pub,
            type_params,
            params,
            ret,
            body,
            span,
        }
    }

    /// Consumes the environment and zonks a typed expression.
    pub fn finish_expr(mut self, expr: hir::Expr<'a>) -> hir::Expr<'a> {
        self.zonk_hir_expr(expr)
    }

    /// Zonks every type inside a typed HIR expression.
    pub fn zonk_hir_expr(&mut self, expr: hir::Expr<'a>) -> hir::Expr<'a> {
        let hir::Expr { kind, tp, span } = expr;
        let tp = self.zonk(tp);
        let kind = match kind {
            hir::ExprKind::Int(n) => hir::ExprKind::Int(n),
            hir::ExprKind::Float(s) => hir::ExprKind::Float(s),
            hir::ExprKind::Bool(b) => hir::ExprKind::Bool(b),
            hir::ExprKind::Char(c) => hir::ExprKind::Char(c),
            hir::ExprKind::Str(s) => hir::ExprKind::Str(s),
            hir::ExprKind::Binop(op, a, b) => hir::ExprKind::Binop(
                op,
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::Unop(op, a) => hir::ExprKind::Unop(op, Box::new(self.zonk_hir_expr(*a))),
            hir::ExprKind::Let(pat, init, body) => hir::ExprKind::Let(
                self.zonk_hir_pat(pat),
                Box::new(self.zonk_hir_expr(*init)),
                Box::new(self.zonk_hir_expr(*body)),
            ),
            hir::ExprKind::Var(v) => hir::ExprKind::Var(v),
            hir::ExprKind::Call {
                callee,
                type_args,
                args,
            } => hir::ExprKind::Call {
                callee: Box::new(self.zonk_hir_expr(*callee)),
                type_args: type_args.into_iter().map(|tp| self.zonk(tp)).collect(),
                args: args
                    .into_iter()
                    .map(|arg| self.zonk_hir_call_arg(arg))
                    .collect(),
            },
            hir::ExprKind::If(cond, th, el) => hir::ExprKind::If(
                Box::new(self.zonk_hir_expr(*cond)),
                Box::new(self.zonk_hir_expr(*th)),
                el.map(|e| Box::new(self.zonk_hir_expr(*e))),
            ),
            hir::ExprKind::While(cond, body) => hir::ExprKind::While(
                Box::new(self.zonk_hir_expr(*cond)),
                Box::new(self.zonk_hir_expr(*body)),
            ),
            hir::ExprKind::Assign(a, b) => hir::ExprKind::Assign(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::AddressOf(a) => {
                hir::ExprKind::AddressOf(Box::new(self.zonk_hir_expr(*a)))
            }
            hir::ExprKind::Deref(a) => hir::ExprKind::Deref(Box::new(self.zonk_hir_expr(*a))),
            hir::ExprKind::Tuple(exprs) => {
                hir::ExprKind::Tuple(exprs.into_iter().map(|e| self.zonk_hir_expr(e)).collect())
            }
            hir::ExprKind::Seq(a, b) => hir::ExprKind::Seq(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::Struct(fields) => hir::ExprKind::Struct(
                fields
                    .into_iter()
                    .map(|(name, e)| (name, self.zonk_hir_expr(e)))
                    .collect(),
            ),
            hir::ExprKind::Variant { tag_index, payload } => hir::ExprKind::Variant {
                tag_index,
                payload: Box::new(self.zonk_hir_expr(*payload)),
            },
            hir::ExprKind::Field { base, field } => hir::ExprKind::Field {
                base: Box::new(self.zonk_hir_expr(*base)),
                field,
            },
            hir::ExprKind::Array(exprs) => {
                hir::ExprKind::Array(exprs.into_iter().map(|e| self.zonk_hir_expr(e)).collect())
            }
            hir::ExprKind::ArrayRepeat(e, n) => {
                hir::ExprKind::ArrayRepeat(Box::new(self.zonk_hir_expr(*e)), n)
            }
            hir::ExprKind::Index(a, b) => hir::ExprKind::Index(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::IndexAll(a) => hir::ExprKind::IndexAll(Box::new(self.zonk_hir_expr(*a))),
            hir::ExprKind::Range(a, b) => hir::ExprKind::Range(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::Cast { expr, to } => hir::ExprKind::Cast {
                expr: Box::new(self.zonk_hir_expr(*expr)),
                to: self.zonk(to),
            },
            hir::ExprKind::Match { scrutinee, arms } => hir::ExprKind::Match {
                scrutinee: Box::new(self.zonk_hir_expr(*scrutinee)),
                arms: arms
                    .into_iter()
                    .map(|arm| hir::MatchArm {
                        pat: self.zonk_hir_pat(arm.pat),
                        body: self.zonk_hir_expr(arm.body),
                    })
                    .collect(),
            },
            hir::ExprKind::Error => hir::ExprKind::Error,
        };
        hir::Expr { kind, tp, span }
    }

    /// Zonks every type inside a typed HIR pattern.
    pub fn zonk_hir_pat(&mut self, pat: hir::Pattern<'a>) -> hir::Pattern<'a> {
        let hir::Pattern { kind, tp, span } = pat;
        let tp = self.zonk(tp);
        let kind = match kind {
            hir::PatternKind::Wildcard => hir::PatternKind::Wildcard,
            hir::PatternKind::Var(name, is_mut) => hir::PatternKind::Var(name, is_mut),
            hir::PatternKind::Tuple(pats) => {
                hir::PatternKind::Tuple(pats.into_iter().map(|p| self.zonk_hir_pat(p)).collect())
            }
            hir::PatternKind::Variant { tag_index, payload } => hir::PatternKind::Variant {
                tag_index,
                payload: payload.map(|p| Box::new(self.zonk_hir_pat(*p))),
            },
            hir::PatternKind::Error => hir::PatternKind::Error,
        };
        hir::Pattern { kind, tp, span }
    }

    /// Zonks a typed call argument.
    fn zonk_hir_call_arg(&mut self, arg: hir::CallArg<'a>) -> hir::CallArg<'a> {
        let hir::CallArg { expr, tp, implicit } = arg;
        hir::CallArg {
            expr: self.zonk_hir_expr(expr),
            tp: self.zonk(tp),
            implicit,
        }
    }

    /// Recursively replaces inference variables inside `tp` with concrete
    /// types: constrained variables become their default (`Int64`/`Float32`),
    /// unconstrained ones become [`bytecode::Type::Irrelevant`] — type
    /// arguments no call site determined, whose layout never matters (the
    /// erasure gate keeps them out of sized positions). Named types are
    /// expanded to their definitions, so final inferred types never mention
    /// [`TypeData::Named`] or [`TypeData::NamedApp`] — except for type
    /// parameters bound by the enclosing generic function or by an enclosing
    /// `fn[...]` type, which are not names to expand.
    pub fn zonk(&mut self, tp: TypeId<'a>) -> TypeId<'a> {
        let bound = self.type_params.clone();
        self.zonk_bound(tp, &bound)
    }

    /// The implementation of [`Env::zonk`], with `bound` naming the type
    /// parameters in scope that must be preserved rather than expanded or
    /// turned into [`TypeData::Error`].
    fn zonk_bound(&mut self, tp: TypeId<'a>, bound: &[Ident<'a>]) -> TypeId<'a> {
        let db = self.db;
        let tp = self.resolve(tp);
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
            TypeData::Param(_) | TypeData::Named(_) | TypeData::NamedApp(..) => TypeData::error(db),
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
    /// Whether this binding's value may be a pointer to a local variable.
    escapes: bool,
}
