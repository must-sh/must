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

mod call;
mod diagnostic;
mod infer;
mod pat;
mod zonk;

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
                if let Some(payload) = niche_variant_payload(db, loader, &alts) {
                    // A two-alternative variant with one unit alternative and
                    // one pointer-like alternative uses the pointer's null
                    // value as the niche: no tag is stored.
                    return payload.layout(db, loader);
                }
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

/// The payload type of a niche variant, if `alts` is a two-alternative
/// variant with one unit alternative and one pointer-like alternative.
fn niche_variant_payload<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    alts: &[(Ident<'db>, TypeId<'db>)],
) -> Option<TypeId<'db>> {
    if alts.len() != 2 {
        return None;
    }
    let mut unit = None;
    let mut payload = None;
    for (i, (_, tp)) in alts.iter().enumerate() {
        let expanded = expand_type(db, loader, *tp).unwrap_or(*tp);
        match expanded.data(db) {
            TypeData::Tuple(items) if items.is_empty() => unit = Some(i),
            TypeData::Ref(..) | TypeData::Fn(_) => payload = Some(i),
            _ => return None,
        }
    }
    match (unit, payload) {
        (Some(_), Some(payload)) => Some(alts[payload].1),
        _ => None,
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
pub(crate) fn is_place<'a>(e: &hir::Expr<'a>, db: &'a dyn Database, loader: ModuleLoader) -> bool {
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
}

/// A variable bound in a lexical scope: its type and mutability.
#[derive(Debug, Clone)]
pub struct VarBinding<'a> {
    tp: TypeId<'a>,
    is_mut: bool,
}
