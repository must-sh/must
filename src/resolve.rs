//! Name resolution across modules.
//!
//! Each module has three independent namespaces: types, values (functions
//! and statics), and modules. A name may be reused across namespaces — e.g. a
//! type `t` and a function `t` can coexist in the same module. A module's own
//! definitions are collected by [`module_defs`]; modules form a tree declared
//! by `module` declarations in their parents.
//!
//! There are no imports. A path names a module relative to the current module
//! (`self::`, `super::`, `crate::`, or a declared child module), and an item
//! in the target module. Unqualified names are looked up in the current
//! module first and then across the whole crate:
//!
//! - `pub` items are accessible from every module in the crate;
//! - private items are accessible only from their own module and its
//!   descendants.
//!
//! When several accessible items share a name, [`resolve_item`] reports an
//! ambiguity; the type checker's type-directed name resolution (TDNR) picks
//! between them using the expected type, and an explicit path always
//! disambiguates.

use std::collections::HashMap;

use salsa::{Accumulator, Database};

use crate::{
    ast::{self, FnDef, Ident, Path, Span, TypeDef, TypeExprId},
    diagnostic::Diagnostic,
    hir, input,
    module::{DefId, ModuleId, ModuleLoader},
    tp::{FnSig, TypeData, TypeId},
};

/// Which namespace a lookup is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Namespace {
    Type,
    Value,
}

impl Namespace {
    /// The noun used in diagnostics ("unknown type", "ambiguous value", ...).
    pub fn expected(self) -> &'static str {
        match self {
            Namespace::Type => "type",
            Namespace::Value => "value",
        }
    }

    fn other(self) -> Namespace {
        match self {
            Namespace::Type => Namespace::Value,
            Namespace::Value => Namespace::Type,
        }
    }
}

/// A named type definition.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct TypeItem<'db> {
    pub def: TypeDef<'db>,
    pub is_pub: bool,
    pub id: DefId<'db>,
    pub span: Span<'db>,
}

/// A function or static.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub enum ValueItem<'db> {
    Function {
        def: FnDef<'db>,
        is_pub: bool,
        id: DefId<'db>,
        /// The symbol emitted in generated code. Non-extern functions use
        /// their qualified name; `extern` functions keep their written C name.
        symbol: String,
        span: Span<'db>,
    },
    Static {
        is_mut: bool,
        is_pub: bool,
        tp: TypeExprId<'db>,
        id: DefId<'db>,
        symbol: String,
        span: Span<'db>,
    },
}

impl<'db> ValueItem<'db> {
    pub fn id(&self) -> DefId<'db> {
        match self {
            ValueItem::Function { id, .. } | ValueItem::Static { id, .. } => *id,
        }
    }

    pub fn is_pub(&self) -> bool {
        match self {
            ValueItem::Function { is_pub, .. } | ValueItem::Static { is_pub, .. } => *is_pub,
        }
    }

    pub fn span(&self) -> Span<'db> {
        match self {
            ValueItem::Function { span, .. } | ValueItem::Static { span, .. } => *span,
        }
    }
}

/// The definitions written directly in one module.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct ModuleDefs<'db> {
    pub types: HashMap<Ident<'db>, TypeItem<'db>>,
    pub values: HashMap<Ident<'db>, ValueItem<'db>>,
}

/// Why a path failed to resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveFailure {
    UnknownModule(String),
    NotAModule(String),
    UnknownItem {
        name: String,
        expected: &'static str,
    },
    PrivateItem {
        name: String,
        expected: &'static str,
    },
    AmbiguousItem {
        name: String,
        expected: &'static str,
        candidates: Vec<String>,
    },
    WrongNamespace {
        name: String,
        expected: &'static str,
    },
    NotAnItem {
        name: String,
        expected: &'static str,
    },
}

impl ResolveFailure {
    pub fn message(&self) -> String {
        match self {
            ResolveFailure::UnknownModule(name) => format!("unknown module `{name}`"),
            ResolveFailure::NotAModule(name) => format!("`{name}` is not a module"),
            ResolveFailure::UnknownItem { name, expected } => {
                format!("unknown {expected} `{name}`")
            }
            ResolveFailure::PrivateItem { name, expected } => {
                format!("{expected} `{name}` is private")
            }
            ResolveFailure::AmbiguousItem {
                name,
                expected,
                candidates,
            } => format!("ambiguous {expected} `{name}`: {}", candidates.join(", ")),
            ResolveFailure::WrongNamespace { name, expected } => {
                format!("`{name}` is not a {expected}")
            }
            ResolveFailure::NotAnItem { name, expected } => {
                format!("`{name}` is a module, not a {expected}")
            }
        }
    }
}

/// A resolved top-level item.
#[derive(Debug, Clone, PartialEq)]
pub enum ResolvedItem<'db> {
    Type(TypeItem<'db>),
    Value(ValueItem<'db>),
}

impl<'db> ResolvedItem<'db> {
    pub fn id(&self) -> DefId<'db> {
        match self {
            ResolvedItem::Type(item) => item.id,
            ResolvedItem::Value(item) => item.id(),
        }
    }

    pub fn is_pub(&self) -> bool {
        match self {
            ResolvedItem::Type(item) => item.is_pub,
            ResolvedItem::Value(item) => item.is_pub(),
        }
    }
}

/// Whether an item defined in `target` with visibility `is_pub` can be named
/// from `from`. `pub` items are accessible crate-wide; private items only
/// from their own module and its descendants.
fn is_accessible(
    db: &dyn Database,
    loader: ModuleLoader,
    from: ModuleId,
    target: ModuleId,
    is_pub: bool,
) -> bool {
    is_pub || loader.is_ancestor(db, target, from)
}

/// Collects the definitions written directly in `module`.
#[salsa::tracked]
pub fn module_defs<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
) -> ModuleDefs<'db> {
    let source = loader.source(db, module);
    let file = input::parse_file(db, source);
    let mut types: HashMap<Ident<'db>, TypeItem<'db>> = HashMap::new();
    let mut values: HashMap<Ident<'db>, ValueItem<'db>> = HashMap::new();

    for def in file.defs(db) {
        match def {
            ast::Def::Fn { def, is_pub } => {
                let name = def.name(db);
                let id = DefId::new(db, loader, module, name);
                let symbol = if def.is_ext(db) {
                    name.text(db).clone()
                } else {
                    id.qualified.text(db).clone()
                };
                let span = def.span(db);
                if let Some(prev) = values.get(&name) {
                    Diagnostic::duplicate_definition(db, span, name, prev.span(), source)
                        .accumulate(db);
                }
                values.insert(
                    name,
                    ValueItem::Function {
                        def,
                        is_pub,
                        id,
                        symbol,
                        span,
                    },
                );
            }
            ast::Def::Type { def, is_pub } => {
                let name = def.name(db);
                let id = DefId::new(db, loader, module, name);
                let span = def.span(db);
                if let Some(prev) = types.get(&name) {
                    Diagnostic::duplicate_definition(db, span, name, prev.span, source)
                        .accumulate(db);
                }
                types.insert(
                    name,
                    TypeItem {
                        def,
                        is_pub,
                        id,
                        span,
                    },
                );
            }
            ast::Def::Static { def, is_pub } => {
                let name = def.name(db);
                let is_mut = def.is_mut(db);
                let tp = def.tp(db);
                let span = def.span(db);
                let id = DefId::new(db, loader, module, name);
                let symbol = id.qualified.text(db).clone();
                if let Some(prev) = values.get(&name) {
                    Diagnostic::duplicate_definition(db, span, name, prev.span(), source)
                        .accumulate(db);
                }
                values.insert(
                    name,
                    ValueItem::Static {
                        is_mut,
                        is_pub,
                        tp,
                        id,
                        symbol,
                        span,
                    },
                );
            }
            ast::Def::Module { .. } => {}
        }
    }

    ModuleDefs { types, values }
}

/// Resolves a module path relative to `current`.
///
/// Leading `self`, `super`, and `crate` segments select the starting module;
/// every remaining segment must name a child module declared in its parent.
pub fn resolve_module_path<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    current: ModuleId,
    segments: &[Ident<'db>],
) -> Result<ModuleId, ResolveFailure> {
    let mut base = current;
    let mut idx = 0;
    while idx < segments.len() {
        match segments[idx].text(db).as_str() {
            "self" => idx += 1,
            "super" => {
                base = loader
                    .parent(db, base)
                    .ok_or_else(|| ResolveFailure::UnknownModule("super".to_string()))?;
                idx += 1;
            }
            "crate" => {
                base = *loader.root(db);
                idx += 1;
            }
            _ => break,
        }
    }

    for seg in &segments[idx..] {
        let name = seg.text(db);
        if let Some(child) = loader.child_named(db, base, name) {
            base = child;
            continue;
        }
        let defs = module_defs(db, loader, base);
        if defs.types.contains_key(seg) || defs.values.contains_key(seg) {
            return Err(ResolveFailure::NotAModule(name.clone()));
        }
        return Err(ResolveFailure::UnknownModule(name.clone()));
    }

    Ok(base)
}

/// Looks up `name` in `module`'s own definitions, without checking
/// visibility.
fn lookup_item_in_module<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    name: Ident<'db>,
    ns: Namespace,
) -> Result<ResolvedItem<'db>, ResolveFailure> {
    let defs = module_defs(db, loader, module);
    let expected = ns.expected();
    match ns {
        Namespace::Type => {
            if let Some(item) = defs.types.get(&name) {
                return Ok(ResolvedItem::Type(item.clone()));
            }
            if defs.values.contains_key(&name) {
                return Err(ResolveFailure::WrongNamespace {
                    name: name.text(db).clone(),
                    expected,
                });
            }
        }
        Namespace::Value => {
            if let Some(item) = defs.values.get(&name) {
                return Ok(ResolvedItem::Value(item.clone()));
            }
            if defs.types.contains_key(&name) {
                return Err(ResolveFailure::WrongNamespace {
                    name: name.text(db).clone(),
                    expected,
                });
            }
        }
    }
    if loader.child_named(db, module, name.text(db)).is_some() {
        return Err(ResolveFailure::NotAnItem {
            name: name.text(db).clone(),
            expected,
        });
    }
    Err(ResolveFailure::UnknownItem {
        name: name.text(db).clone(),
        expected,
    })
}

/// All top-level definitions in the crate, indexed by name. Built once per
/// crate and memoized by salsa, so name lookups are O(1) instead of scanning
/// every module.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct CrateIndex<'db> {
    pub values: HashMap<Ident<'db>, Vec<ValueItem<'db>>>,
    pub types: HashMap<Ident<'db>, Vec<TypeItem<'db>>>,
}

/// Builds the crate-wide name index.
#[salsa::tracked(returns(ref))]
pub fn crate_index<'db>(db: &'db dyn Database, loader: ModuleLoader) -> CrateIndex<'db> {
    let mut values: HashMap<Ident<'db>, Vec<ValueItem<'db>>> = HashMap::new();
    let mut types: HashMap<Ident<'db>, Vec<TypeItem<'db>>> = HashMap::new();
    for i in 0..loader.module_count(db) {
        let m = ModuleId(i as u32);
        let defs = module_defs(db, loader, m);
        for (name, item) in &defs.values {
            values.entry(*name).or_default().push(item.clone());
        }
        for (name, item) in &defs.types {
            types.entry(*name).or_default().push(item.clone());
        }
    }
    CrateIndex { values, types }
}

/// Every accessible item named `name` in namespace `ns`, across the crate.
fn accessible_items_named<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    name: Ident<'db>,
    ns: Namespace,
) -> Vec<ResolvedItem<'db>> {
    let index = crate_index(db, loader);
    let mut out = vec![];
    match ns {
        Namespace::Type => {
            if let Some(items) = index.types.get(&name) {
                for item in items {
                    if is_accessible(db, loader, module, item.id.module, item.is_pub) {
                        out.push(ResolvedItem::Type(item.clone()));
                    }
                }
            }
        }
        Namespace::Value => {
            if let Some(items) = index.values.get(&name) {
                for item in items {
                    if is_accessible(db, loader, module, item.id().module, item.is_pub()) {
                        out.push(ResolvedItem::Value(item.clone()));
                    }
                }
            }
        }
    }
    out
}

/// Every accessible value named `name`, across the crate. This is the
/// candidate set for type-directed name resolution of a call.
pub fn accessible_values_named<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    name: Ident<'db>,
) -> Vec<ValueItem<'db>> {
    accessible_items_named(db, loader, module, name, Namespace::Value)
        .into_iter()
        .filter_map(|item| match item {
            ResolvedItem::Value(item) => Some(item),
            ResolvedItem::Type(_) => None,
        })
        .collect()
}

/// Every accessible value in the crate, for implicit resolution. Sorted by
/// module order and name so candidate selection is deterministic. Memoized
/// per module so repeated implicit lookups do not rebuild the list.
#[salsa::tracked(returns(ref))]
pub fn accessible_values<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
) -> Vec<ValueItem<'db>> {
    let mut out = vec![];
    for i in 0..loader.module_count(db) {
        let m = ModuleId(i as u32);
        let defs = module_defs(db, loader, m);
        let mut items: Vec<(&Ident<'db>, &ValueItem<'db>)> = defs.values.iter().collect();
        items.sort_by(|a, b| a.0.text(db).cmp(b.0.text(db)));
        for (_, item) in items {
            if is_accessible(db, loader, module, m, item.is_pub()) {
                out.push(item.clone());
            }
        }
    }
    out
}

/// Resolves a path to a top-level item in `module`.
///
/// A single-segment path is looked up in the current module first and then
/// crate-wide (reporting an ambiguity when several accessible items share
/// the name). A qualified path names a module relative to the current module
/// and then looks up the item in that module.
pub fn resolve_item<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    path: &Path<'db>,
    ns: Namespace,
) -> Result<ResolvedItem<'db>, ResolveFailure> {
    if path.segments.len() == 1 {
        let name = path.segments[0];
        let expected = ns.expected();
        let own = module_defs(db, loader, module);
        match ns {
            Namespace::Type => {
                if let Some(item) = own.types.get(&name) {
                    return Ok(ResolvedItem::Type(item.clone()));
                }
            }
            Namespace::Value => {
                if let Some(item) = own.values.get(&name) {
                    return Ok(ResolvedItem::Value(item.clone()));
                }
            }
        }
        let candidates = accessible_items_named(db, loader, module, name, ns);
        if candidates.len() == 1 {
            return Ok(candidates.into_iter().next().unwrap());
        }
        if candidates.len() > 1 {
            return Err(ResolveFailure::AmbiguousItem {
                name: name.text(db).clone(),
                expected,
                candidates: candidates
                    .iter()
                    .map(|item| item.id().display(db))
                    .collect(),
            });
        }
        if !accessible_items_named(db, loader, module, name, ns.other()).is_empty() {
            return Err(ResolveFailure::WrongNamespace {
                name: name.text(db).clone(),
                expected,
            });
        }
        if loader.child_named(db, module, name.text(db)).is_some() {
            return Err(ResolveFailure::NotAnItem {
                name: name.text(db).clone(),
                expected,
            });
        }
        return Err(ResolveFailure::UnknownItem {
            name: name.text(db).clone(),
            expected,
        });
    }

    let prefix = &path.segments[..path.segments.len() - 1];
    let target = resolve_module_path(db, loader, module, prefix)?;
    let name = *path.segments.last().unwrap();
    let item = lookup_item_in_module(db, loader, target, name, ns)?;
    if is_accessible(db, loader, module, target, item.is_pub()) {
        Ok(item)
    } else {
        Err(ResolveFailure::PrivateItem {
            name: name.text(db).clone(),
            expected: ns.expected(),
        })
    }
}

/// Resolves a syntactic type expression to its typed HIR form.
///
/// This is the single resolver for type expressions: it emits diagnostics for
/// unknown or ambiguous names and records the resolved definition (or type
/// parameter) alongside each written node, so tooling can navigate type names
/// without the AST.
pub fn resolve_type_expr<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    expr: TypeExprId<'db>,
    type_params: &[Ident<'db>],
) -> hir::TypeExpr<'db> {
    let source = loader.source(db, module);
    let span = expr.span(db);
    let (kind, tp) = match expr.data(db) {
        ast::TypeExprData::Primitive(tp) => (
            hir::TypeExprKind::Primitive(tp),
            TypeData::Primitive(tp).wrap(db),
        ),
        ast::TypeExprData::Name(path) => {
            let name = path.last().unwrap_or_else(|| Ident::new(db, String::new()));
            if path.segments.len() == 1 && type_params.contains(&path.segments[0]) {
                (
                    hir::TypeExprKind::Name {
                        name,
                        def: None,
                        is_param: true,
                    },
                    TypeData::Param(path.segments[0]).wrap(db),
                )
            } else {
                match resolve_item(db, loader, module, &path, Namespace::Type) {
                    Ok(ResolvedItem::Type(item)) => (
                        hir::TypeExprKind::Name {
                            name,
                            def: Some(item.id),
                            is_param: false,
                        },
                        TypeData::Named(item.id).wrap(db),
                    ),
                    Ok(ResolvedItem::Value(_)) => {
                        Diagnostic::unknown_type_path(db, span, &path, source).accumulate(db);
                        (hir::TypeExprKind::Error, TypeData::error(db))
                    }
                    Err(failure) => {
                        Diagnostic::resolve_error(db, span, &failure, source).accumulate(db);
                        (hir::TypeExprKind::Error, TypeData::error(db))
                    }
                }
            }
        }
        ast::TypeExprData::App(path, args) => {
            let name = path.last().unwrap_or_else(|| Ident::new(db, String::new()));
            let args: Vec<hir::TypeExpr> = args
                .into_iter()
                .map(|arg| resolve_type_expr(db, loader, module, arg, type_params))
                .collect();
            match resolve_item(db, loader, module, &path, Namespace::Type) {
                Ok(ResolvedItem::Type(item)) => {
                    let arg_tps = args.iter().map(|arg| arg.tp).collect();
                    (
                        hir::TypeExprKind::App {
                            name,
                            def: Some(item.id),
                            args,
                        },
                        TypeData::NamedApp(item.id, arg_tps).wrap(db),
                    )
                }
                Ok(ResolvedItem::Value(_)) => {
                    Diagnostic::unknown_type_path(db, span, &path, source).accumulate(db);
                    (hir::TypeExprKind::Error, TypeData::error(db))
                }
                Err(failure) => {
                    Diagnostic::resolve_error(db, span, &failure, source).accumulate(db);
                    (hir::TypeExprKind::Error, TypeData::error(db))
                }
            }
        }
        ast::TypeExprData::Struct(fields) => {
            let fields: Vec<(Ident<'db>, hir::TypeExpr<'db>)> = fields
                .into_iter()
                .map(|(name, tp)| (name, resolve_type_expr(db, loader, module, tp, type_params)))
                .collect();
            let tp =
                TypeData::Struct(fields.iter().map(|(name, tp)| (*name, tp.tp)).collect()).wrap(db);
            (hir::TypeExprKind::Struct(fields), tp)
        }
        ast::TypeExprData::Variant(alts) => {
            let alts: Vec<(Ident<'db>, hir::TypeExpr<'db>)> = alts
                .into_iter()
                .map(|(name, tp)| (name, resolve_type_expr(db, loader, module, tp, type_params)))
                .collect();
            let tp =
                TypeData::Variant(alts.iter().map(|(name, tp)| (*name, tp.tp)).collect()).wrap(db);
            (hir::TypeExprKind::Variant(alts), tp)
        }
        ast::TypeExprData::Tuple(tps) => {
            let tps: Vec<hir::TypeExpr> = tps
                .into_iter()
                .map(|tp| resolve_type_expr(db, loader, module, tp, type_params))
                .collect();
            let tp = TypeData::Tuple(tps.iter().map(|tp| tp.tp).collect()).wrap(db);
            (hir::TypeExprKind::Tuple(tps), tp)
        }
        ast::TypeExprData::Slice(tp, is_mut) => {
            let inner = resolve_type_expr(db, loader, module, tp, type_params);
            let tp = TypeData::Slice(inner.tp, is_mut).wrap(db);
            (hir::TypeExprKind::Slice(Box::new(inner), is_mut), tp)
        }
        ast::TypeExprData::Ref(tp, is_mut) => {
            let inner = resolve_type_expr(db, loader, module, tp, type_params);
            let tp = TypeData::Ref(inner.tp, is_mut).wrap(db);
            (hir::TypeExprKind::Ref(Box::new(inner), is_mut), tp)
        }
        ast::TypeExprData::Array(n, tp) => {
            let inner = resolve_type_expr(db, loader, module, tp, type_params);
            let tp = TypeData::Array(n, inner.tp).wrap(db);
            (hir::TypeExprKind::Array(n, Box::new(inner)), tp)
        }
        ast::TypeExprData::Fn(fn_type) => {
            let ast::FnTypeExpr {
                params,
                args: fn_args,
                ret: fn_ret,
            } = fn_type;
            let mut bound = type_params.to_vec();
            bound.extend(params.iter().copied());
            let mut args = Vec::with_capacity(fn_args.len());
            let mut implicit = Vec::with_capacity(fn_args.len());
            let mut arg_exprs = Vec::with_capacity(fn_args.len());
            for (tp, is_implicit) in fn_args {
                let resolved = resolve_type_expr(db, loader, module, tp, &bound);
                args.push(resolved.tp);
                implicit.push(is_implicit);
                arg_exprs.push((resolved, is_implicit));
            }
            let ret = resolve_type_expr(db, loader, module, fn_ret, &bound);
            let tp = TypeData::Fn(FnSig {
                args,
                params: params.clone(),
                implicit,
                ret: ret.tp,
            })
            .wrap(db);
            (
                hir::TypeExprKind::Fn {
                    params,
                    args: arg_exprs,
                    ret: Box::new(ret),
                },
                tp,
            )
        }
        ast::TypeExprData::Error => (hir::TypeExprKind::Error, TypeData::error(db)),
    };
    hir::TypeExpr { kind, tp, span }
}

/// Resolves a syntactic type expression in `module` to a semantic [`TypeId`].
///
/// `type_params` are the type parameters bound by the enclosing definition;
/// a single-segment name matching one of them resolves to
/// [`TypeData::Param`]. Unknown or ambiguous names are reported and produce
/// [`TypeData::Error`].
pub fn resolve_type<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    expr: TypeExprId<'db>,
    type_params: &[Ident<'db>],
) -> TypeId<'db> {
    resolve_type_expr(db, loader, module, expr, type_params).tp
}

/// Resolves the right-hand side of a `type` definition in its own module,
/// returning its typed HIR form.
#[salsa::tracked(returns(clone))]
pub fn resolved_type_def_hir<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    def: TypeDef<'db>,
) -> hir::TypeExpr<'db> {
    let module = loader
        .module_for_source(db, def.sf(db))
        .expect("type definition's module is loaded");
    resolve_type_expr(db, loader, module, def.tp(db), &def.params(db))
}

/// Resolves the right-hand side of a `type` definition in its own module.
#[salsa::tracked(returns(copy))]
pub fn resolved_type_def_tp<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    def: TypeDef<'db>,
) -> TypeId<'db> {
    resolved_type_def_hir(db, loader, def).tp
}

/// A function's resolved signature together with the written type expressions
/// of its parameters and return type.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct ResolvedFnSig<'db> {
    pub sig: FnSig<'db>,
    pub param_types: Vec<hir::TypeExpr<'db>>,
    pub ret_type: Option<hir::TypeExpr<'db>>,
}

/// Resolves a function's signature in its own module, keeping the written type
/// expressions for tooling.
#[salsa::tracked(returns(clone))]
pub fn resolved_fn_sig_hir<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    func: FnDef<'db>,
) -> ResolvedFnSig<'db> {
    let module = loader
        .module_for_source(db, func.sf(db))
        .expect("function definition's module is loaded");
    let params = func.params(db);
    let mut args = Vec::new();
    let mut implicit = Vec::new();
    let mut param_types = Vec::new();
    for param in func.args(db) {
        let tp = resolve_type_expr(db, loader, module, param.tp, &params);
        args.push(tp.tp);
        implicit.push(param.implicit);
        param_types.push(tp);
    }
    let ret_type = func
        .ret(db)
        .map(|tp| resolve_type_expr(db, loader, module, tp, &params));
    let ret = ret_type
        .as_ref()
        .map(|tp| tp.tp)
        .unwrap_or_else(|| TypeData::unit(db));
    ResolvedFnSig {
        sig: FnSig {
            args,
            params,
            implicit,
            ret,
        },
        param_types,
        ret_type,
    }
}

/// Resolves a function's signature in its own module.
#[salsa::tracked(returns(clone))]
pub fn resolved_fn_sig<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    func: FnDef<'db>,
) -> FnSig<'db> {
    resolved_fn_sig_hir(db, loader, func).sig
}

/// Looks up a type definition by its resolved id.
pub fn type_def_by_id<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    id: DefId<'db>,
) -> Option<TypeDef<'db>> {
    module_defs(db, loader, id.module)
        .types
        .get(&id.name)
        .map(|item| item.def)
}

/// Looks up a value item by its resolved id.
pub fn value_by_id<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    id: DefId<'db>,
) -> Option<ValueItem<'db>> {
    module_defs(db, loader, id.module)
        .values
        .get(&id.name)
        .cloned()
}

/// The semantic type of a value item, resolved in the item's own module.
#[salsa::tracked(returns(copy))]
pub fn value_tp<'db>(db: &'db dyn Database, loader: ModuleLoader, id: DefId<'db>) -> TypeId<'db> {
    match value_by_id(db, loader, id) {
        Some(ValueItem::Function { def, .. }) => {
            TypeData::Fn(resolved_fn_sig(db, loader, def)).wrap(db)
        }
        Some(ValueItem::Static { tp, .. }) => resolve_type(db, loader, id.module, tp, &[]),
        None => TypeData::error(db),
    }
}
