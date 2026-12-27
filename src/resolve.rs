//! Name resolution across modules.
//!
//! Each module has three namespaces: types, values (functions and statics),
//! and modules. A module's own definitions are collected by [`module_defs`];
//! [`resolved_modules`] computes, by fixpoint, which items and modules each
//! module can see (`visible_*`) and which it exports (`exported_*`).
//!
//! `import m` binds module `m` and brings its public items into scope.
//! `pub import m` additionally re-exports them. Paths are resolved relative
//! to the current module (`self`, `super`, `crate`, or a child module), and
//! privacy follows module ancestry: a module can see its own and its
//! ancestors' private items, but only another module's exported items.

use std::collections::HashMap;

use salsa::{Accumulator, Database};

use crate::{
    ast::{self, FnDef, Ident, Path, Span, TypeDef, TypeExprId},
    diagnostic::Diagnostic,
    input::{self, Source},
    module::{DefId, ModuleId, ModuleLoader},
    tp::{FnSig, TypeData, TypeId},
};

/// Which namespace a lookup is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Namespace {
    Type,
    Value,
}

/// A named type definition visible in a module.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct TypeItem<'db> {
    pub def: TypeDef<'db>,
    pub is_pub: bool,
    pub id: DefId<'db>,
    pub span: Span<'db>,
}

/// A function or static visible in a module.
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

/// The definitions written directly in one module (no imports).
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct ModuleDefs<'db> {
    pub types: HashMap<Ident<'db>, TypeItem<'db>>,
    pub values: HashMap<Ident<'db>, ValueItem<'db>>,
}

/// One `import` declaration, before resolution.
#[derive(Debug, Clone, PartialEq, Eq, salsa::SalsaValue)]
pub struct ImportInfo<'db> {
    pub path: Path<'db>,
    pub alias: Option<Ident<'db>>,
    pub is_pub: bool,
    pub span: Span<'db>,
}

/// A module binding in a module namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, salsa::SalsaValue)]
pub struct ModuleBinding<'db> {
    pub module: ModuleId,
    pub span: Span<'db>,
}

/// The items and modules visible in, and exported by, one module.
#[derive(Debug, Clone, Default, PartialEq, salsa::SalsaValue)]
pub struct ModuleScope<'db> {
    pub visible_types: HashMap<Ident<'db>, Vec<TypeItem<'db>>>,
    pub visible_values: HashMap<Ident<'db>, Vec<ValueItem<'db>>>,
    pub visible_modules: HashMap<Ident<'db>, Vec<ModuleBinding<'db>>>,
    pub exported_types: HashMap<Ident<'db>, Vec<TypeItem<'db>>>,
    pub exported_values: HashMap<Ident<'db>, Vec<ValueItem<'db>>>,
    pub exported_modules: HashMap<Ident<'db>, Vec<ModuleBinding<'db>>>,
}

/// A resolution error attached to a source span.
#[derive(Debug, Clone, PartialEq, Eq, salsa::SalsaValue)]
pub struct ResolveError<'db> {
    pub source: Source,
    pub span: Span<'db>,
    pub message: String,
}

/// The resolved scopes of every loaded module, plus errors found while
/// resolving imports and re-exports.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct ResolvedModules<'db> {
    pub scopes: Vec<ModuleScope<'db>>,
    pub errors: Vec<ResolveError<'db>>,
}

/// Why a path failed to resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResolveFailure {
    UnknownModule(String),
    PrivateModule(String),
    NotAModule(String),
    AmbiguousModule(String),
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
            ResolveFailure::PrivateModule(name) => format!("module `{name}` is private"),
            ResolveFailure::NotAModule(name) => format!("`{name}` is not a module"),
            ResolveFailure::AmbiguousModule(name) => format!("ambiguous module `{name}`"),
            ResolveFailure::UnknownItem { name, expected } => {
                format!("unknown {expected} `{name}`")
            }
            ResolveFailure::PrivateItem { name, expected } => {
                format!("{expected} `{name}` is private")
            }
            ResolveFailure::AmbiguousItem { name, expected } => {
                format!("ambiguous {expected} `{name}`")
            }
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

fn is_path_keyword(db: &dyn Database, id: Ident) -> bool {
    matches!(id.text(db).as_str(), "self" | "super" | "crate")
}

fn add_type<'db>(
    map: &mut HashMap<Ident<'db>, Vec<TypeItem<'db>>>,
    name: Ident<'db>,
    item: TypeItem<'db>,
) -> bool {
    let entry = map.entry(name).or_default();
    if entry.iter().any(|i| i.id == item.id) {
        false
    } else {
        entry.push(item);
        true
    }
}

fn add_value<'db>(
    map: &mut HashMap<Ident<'db>, Vec<ValueItem<'db>>>,
    name: Ident<'db>,
    item: ValueItem<'db>,
) -> bool {
    let entry = map.entry(name).or_default();
    if entry.iter().any(|i| i.id() == item.id()) {
        false
    } else {
        entry.push(item);
        true
    }
}

fn add_module<'db>(
    map: &mut HashMap<Ident<'db>, Vec<ModuleBinding<'db>>>,
    name: Ident<'db>,
    binding: ModuleBinding<'db>,
) -> bool {
    let entry = map.entry(name).or_default();
    if entry.iter().any(|b| b.module == binding.module) {
        false
    } else {
        entry.push(binding);
        true
    }
}

fn unique_types<'db>(items: &[TypeItem<'db>]) -> Vec<TypeItem<'db>> {
    let mut out: Vec<TypeItem<'db>> = vec![];
    for item in items {
        if !out.iter().any(|i| i.id == item.id) {
            out.push(item.clone());
        }
    }
    out
}

fn unique_values<'db>(items: &[ValueItem<'db>]) -> Vec<ValueItem<'db>> {
    let mut out: Vec<ValueItem<'db>> = vec![];
    for item in items {
        if !out.iter().any(|i| i.id() == item.id()) {
            out.push(item.clone());
        }
    }
    out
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
            ast::Def::Static {
                name,
                is_pub,
                is_mut,
                tp,
                value: _,
                span,
            } => {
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
            ast::Def::Import { .. } => {}
        }
    }

    ModuleDefs { types, values }
}

/// Collects the `import` declarations of `module`.
#[salsa::tracked]
pub fn module_imports<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
) -> Vec<ImportInfo<'db>> {
    let source = loader.source(db, module);
    let file = input::parse_file(db, source);
    let mut out = vec![];
    for def in file.defs(db) {
        if let ast::Def::Import {
            path,
            alias,
            is_pub,
            span,
        } = def
        {
            out.push(ImportInfo {
                path,
                alias,
                is_pub,
                span,
            });
        }
    }
    out
}

/// Resolves a sequence of module segments relative to `current`.
///
/// A module can see its own child modules and its own/ancestors' visible
/// module bindings; for any other module, only its exported modules are
/// accessible.
fn resolve_module_segments<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    scopes: &[ModuleScope<'db>],
    current: ModuleId,
    segments: &[Ident<'db>],
) -> Result<ModuleId, ResolveFailure> {
    let mut base = current;
    let mut idx = 0;
    let mut explicit_root = false;
    while idx < segments.len() {
        match segments[idx].text(db).as_str() {
            "self" => {
                explicit_root = true;
                idx += 1;
            }
            "super" => {
                explicit_root = true;
                base = loader
                    .parent(db, base)
                    .ok_or_else(|| ResolveFailure::UnknownModule("super".to_string()))?;
                idx += 1;
            }
            "crate" => {
                explicit_root = true;
                base = *loader.root(db);
                idx += 1;
            }
            _ => break,
        }
    }

    for seg in &segments[idx..] {
        let name = seg.text(db);
        let base_is_ancestor = loader.is_ancestor(db, base, current);
        let scope = &scopes[base.0 as usize];
        let modules = if base_is_ancestor {
            &scope.visible_modules
        } else {
            &scope.exported_modules
        };

        let mut candidates: Vec<ModuleId> = vec![];
        if let Some(bindings) = modules.get(seg) {
            for binding in bindings {
                candidates.push(binding.module);
            }
        }
        if base_is_ancestor && let Some(child) = loader.child_named(db, base, name) {
            if explicit_root {
                // An explicitly rooted path (`self::`, `super::`, `crate::`)
                // prefers the module's own child over an imported alias.
                base = child;
                continue;
            }
            candidates.push(child);
        }
        let unique = unique_modules_from_ids(&candidates);
        if unique.len() > 1 {
            return Err(ResolveFailure::AmbiguousModule(name.clone()));
        }
        if let Some(target) = unique.first() {
            base = *target;
            continue;
        }

        if !base_is_ancestor && loader.child_named(db, base, name).is_some() {
            return Err(ResolveFailure::PrivateModule(name.clone()));
        }

        let has_type = if base_is_ancestor {
            scope.visible_types.contains_key(seg)
        } else {
            scope.exported_types.contains_key(seg)
        };
        let has_value = if base_is_ancestor {
            scope.visible_values.contains_key(seg)
        } else {
            scope.exported_values.contains_key(seg)
        };
        if has_type || has_value {
            return Err(ResolveFailure::NotAModule(name.clone()));
        }
        return Err(ResolveFailure::UnknownModule(name.clone()));
    }

    Ok(base)
}

fn unique_modules_from_ids(ids: &[ModuleId]) -> Vec<ModuleId> {
    let mut out: Vec<ModuleId> = vec![];
    for id in ids {
        if !out.contains(id) {
            out.push(*id);
        }
    }
    out
}

fn has_value<'db>(scope: &ModuleScope<'db>, name: Ident<'db>, visible: bool) -> bool {
    if visible {
        scope.visible_values.contains_key(&name)
    } else {
        scope.exported_values.contains_key(&name)
    }
}

fn has_module<'db>(scope: &ModuleScope<'db>, name: Ident<'db>, visible: bool) -> bool {
    if visible {
        scope.visible_modules.contains_key(&name)
    } else {
        scope.exported_modules.contains_key(&name)
    }
}

fn lookup_item_in_scope<'db>(
    db: &'db dyn Database,
    scope: &ModuleScope<'db>,
    name: Ident<'db>,
    ns: Namespace,
    visible: bool,
) -> Result<ResolvedItem<'db>, ResolveFailure> {
    match ns {
        Namespace::Type => {
            let map = if visible {
                &scope.visible_types
            } else {
                &scope.exported_types
            };
            if let Some(items) = map.get(&name) {
                let unique = unique_types(items);
                if unique.len() > 1 {
                    return Err(ResolveFailure::AmbiguousItem {
                        name: name.text(db).clone(),
                        expected: "type",
                    });
                }
                if let Some(item) = unique.into_iter().next() {
                    return Ok(ResolvedItem::Type(item));
                }
            }
            if has_value(scope, name, visible) {
                return Err(ResolveFailure::WrongNamespace {
                    name: name.text(db).clone(),
                    expected: "type",
                });
            }
            if has_module(scope, name, visible) {
                return Err(ResolveFailure::NotAnItem {
                    name: name.text(db).clone(),
                    expected: "type",
                });
            }
            Err(ResolveFailure::UnknownItem {
                name: name.text(db).clone(),
                expected: "type",
            })
        }
        Namespace::Value => {
            let map = if visible {
                &scope.visible_values
            } else {
                &scope.exported_values
            };
            if let Some(items) = map.get(&name) {
                let unique = unique_values(items);
                if unique.len() > 1 {
                    return Err(ResolveFailure::AmbiguousItem {
                        name: name.text(db).clone(),
                        expected: "value",
                    });
                }
                if let Some(item) = unique.into_iter().next() {
                    return Ok(ResolvedItem::Value(item));
                }
            }
            let has_type = if visible {
                scope.visible_types.contains_key(&name)
            } else {
                scope.exported_types.contains_key(&name)
            };
            if has_type {
                return Err(ResolveFailure::WrongNamespace {
                    name: name.text(db).clone(),
                    expected: "value",
                });
            }
            if has_module(scope, name, visible) {
                return Err(ResolveFailure::NotAnItem {
                    name: name.text(db).clone(),
                    expected: "value",
                });
            }
            Err(ResolveFailure::UnknownItem {
                name: name.text(db).clone(),
                expected: "value",
            })
        }
    }
}

/// Computes every module's visible and exported items by fixpoint.
///
/// Imports can be cyclic and re-exports can chain; the maps only grow, so
/// iterating until nothing changes terminates. Errors are collected in a
/// final pass once the scopes are stable.
#[salsa::tracked(returns(ref))]
pub fn resolved_modules<'db>(db: &'db dyn Database, loader: ModuleLoader) -> ResolvedModules<'db> {
    let count = loader.module_count(db);
    let mut scopes: Vec<ModuleScope<'db>> = (0..count).map(|_| ModuleScope::default()).collect();

    // Own definitions are visible in their module; `pub` ones are exported.
    for (i, scope) in scopes.iter_mut().enumerate() {
        let module = ModuleId(i as u32);
        let defs = module_defs(db, loader, module);
        for (name, item) in &defs.types {
            add_type(&mut scope.visible_types, *name, item.clone());
            if item.is_pub {
                add_type(&mut scope.exported_types, *name, item.clone());
            }
        }
        for (name, item) in &defs.values {
            let is_pub = item.is_pub();
            add_value(&mut scope.visible_values, *name, item.clone());
            if is_pub {
                add_value(&mut scope.exported_values, *name, item.clone());
            }
        }
    }

    loop {
        let mut changed = false;
        for i in 0..count {
            let module = ModuleId(i as u32);
            let imports = module_imports(db, loader, module);
            for import in imports {
                let Ok(target) =
                    resolve_module_segments(db, loader, &scopes, module, &import.path.segments)
                else {
                    continue;
                };
                let binding_name = match import.alias {
                    Some(alias) => Some(alias),
                    None => import
                        .path
                        .segments
                        .last()
                        .copied()
                        .filter(|id| !is_path_keyword(db, *id)),
                };
                if let Some(name) = binding_name {
                    let binding = ModuleBinding {
                        module: target,
                        span: import.span,
                    };
                    changed |= add_module(&mut scopes[i].visible_modules, name, binding);
                    if import.is_pub {
                        changed |= add_module(&mut scopes[i].exported_modules, name, binding);
                    }
                }

                let target_scope = scopes[target.0 as usize].clone();
                for (name, items) in &target_scope.exported_types {
                    for item in items {
                        changed |= add_type(&mut scopes[i].visible_types, *name, item.clone());
                        if import.is_pub {
                            changed |= add_type(&mut scopes[i].exported_types, *name, item.clone());
                        }
                    }
                }
                for (name, items) in &target_scope.exported_values {
                    for item in items {
                        changed |= add_value(&mut scopes[i].visible_values, *name, item.clone());
                        if import.is_pub {
                            changed |=
                                add_value(&mut scopes[i].exported_values, *name, item.clone());
                        }
                    }
                }
                for (name, bindings) in &target_scope.exported_modules {
                    for binding in bindings {
                        // The imported module's own binding name wins over a
                        // public submodule of the same name: `import m` binds
                        // `m` to the module, and the submodule stays reachable
                        // as `m::m`.
                        if binding_name == Some(*name) && binding.module != target {
                            continue;
                        }
                        changed |= add_module(&mut scopes[i].visible_modules, *name, *binding);
                        if import.is_pub {
                            changed |= add_module(&mut scopes[i].exported_modules, *name, *binding);
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut errors: Vec<ResolveError<'db>> = vec![];
    for err in loader.errors(db) {
        errors.push(ResolveError {
            source: err.source,
            span: Span::new(db, err.start_byte, err.end_byte),
            message: err.message.clone(),
        });
    }
    for i in 0..count {
        let module = ModuleId(i as u32);
        let source = loader.source(db, module);
        let imports = module_imports(db, loader, module);
        for import in imports {
            match resolve_module_segments(db, loader, &scopes, module, &import.path.segments) {
                Ok(_) => {
                    if let Some(alias) = import.alias
                        && is_path_keyword(db, alias)
                    {
                        errors.push(ResolveError {
                            source,
                            span: import.span,
                            message: format!("cannot use `{}` as an import alias", alias.text(db)),
                        });
                    }
                    let binding_name = match import.alias {
                        Some(alias) => Some(alias),
                        None => import
                            .path
                            .segments
                            .last()
                            .copied()
                            .filter(|id| !is_path_keyword(db, *id)),
                    };
                    if binding_name.is_none() {
                        errors.push(ResolveError {
                            source,
                            span: import.span,
                            message: format!(
                                "import of `{}` needs a name; use `import {} as name`",
                                import.path.display(db),
                                import.path.display(db)
                            ),
                        });
                    }
                }
                Err(failure) => errors.push(ResolveError {
                    source,
                    span: import.span,
                    message: failure.message(),
                }),
            }
        }
        for (name, items) in &scopes[i].exported_types {
            if items.len() > 1 {
                errors.push(ResolveError {
                    source,
                    span: items[0].span,
                    message: format!(
                        "ambiguous public type `{}`: exported from multiple modules",
                        name.text(db)
                    ),
                });
            }
        }
        for (name, items) in &scopes[i].exported_values {
            if items.len() > 1 {
                errors.push(ResolveError {
                    source,
                    span: items[0].span(),
                    message: format!(
                        "ambiguous public value `{}`: exported from multiple modules",
                        name.text(db)
                    ),
                });
            }
        }
        for (name, bindings) in &scopes[i].exported_modules {
            if bindings.len() > 1 {
                errors.push(ResolveError {
                    source,
                    span: bindings[0].span,
                    message: format!(
                        "ambiguous public module `{}`: exported from multiple modules",
                        name.text(db)
                    ),
                });
            }
        }
    }

    ResolvedModules { scopes, errors }
}

/// Resolves a path to a top-level item in `module`.
pub fn resolve_item<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    path: &Path<'db>,
    ns: Namespace,
) -> Result<ResolvedItem<'db>, ResolveFailure> {
    let resolved = resolved_modules(db, loader);
    let scopes = &resolved.scopes;
    if path.segments.len() == 1 {
        let name = path.segments[0];
        return lookup_item_in_scope(db, &scopes[module.0 as usize], name, ns, true);
    }
    let explicit_root = path.segments.len() > 1
        && path
            .segments
            .first()
            .is_some_and(|segment| is_path_keyword(db, *segment));
    let prefix = &path.segments[..path.segments.len() - 1];
    let target = resolve_module_segments(db, loader, scopes, module, prefix)?;
    let name = *path.segments.last().unwrap();
    let visible = loader.is_ancestor(db, target, module);
    if explicit_root && visible {
        let defs = module_defs(db, loader, target);
        match ns {
            Namespace::Type => {
                if let Some(item) = defs.types.get(&name) {
                    return Ok(ResolvedItem::Type(item.clone()));
                }
            }
            Namespace::Value => {
                if let Some(item) = defs.values.get(&name) {
                    return Ok(ResolvedItem::Value(item.clone()));
                }
            }
        }
    }
    match lookup_item_in_scope(db, &scopes[target.0 as usize], name, ns, visible) {
        Ok(item) => Ok(item),
        Err(ResolveFailure::UnknownItem { expected, .. }) if !visible => {
            let defs = module_defs(db, loader, target);
            let exists = match ns {
                Namespace::Type => defs.types.contains_key(&name),
                Namespace::Value => defs.values.contains_key(&name),
            };
            if exists {
                Err(ResolveFailure::PrivateItem {
                    name: name.text(db).clone(),
                    expected,
                })
            } else {
                Err(ResolveFailure::UnknownItem {
                    name: name.text(db).clone(),
                    expected,
                })
            }
        }
        Err(failure) => Err(failure),
    }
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
    let source = loader.source(db, module);
    let span = expr.span(db);
    match expr.data(db) {
        ast::TypeExprData::Primitive(tp) => TypeData::Primitive(tp).wrap(db),
        ast::TypeExprData::Name(path) => {
            if path.segments.len() == 1 && type_params.contains(&path.segments[0]) {
                return TypeData::Param(path.segments[0]).wrap(db);
            }
            match resolve_item(db, loader, module, &path, Namespace::Type) {
                Ok(ResolvedItem::Type(item)) => TypeData::Named(item.id).wrap(db),
                Ok(ResolvedItem::Value(_)) => {
                    Diagnostic::unknown_type_path(db, span, &path, source).accumulate(db);
                    TypeData::Error.wrap(db)
                }
                Err(failure) => {
                    Diagnostic::resolve_error(db, span, &failure, source).accumulate(db);
                    TypeData::Error.wrap(db)
                }
            }
        }
        ast::TypeExprData::App(path, args) => {
            let resolved_args = args
                .into_iter()
                .map(|arg| resolve_type(db, loader, module, arg, type_params))
                .collect();
            match resolve_item(db, loader, module, &path, Namespace::Type) {
                Ok(ResolvedItem::Type(item)) => TypeData::NamedApp(item.id, resolved_args).wrap(db),
                Ok(ResolvedItem::Value(_)) => {
                    Diagnostic::unknown_type_path(db, span, &path, source).accumulate(db);
                    TypeData::Error.wrap(db)
                }
                Err(failure) => {
                    Diagnostic::resolve_error(db, span, &failure, source).accumulate(db);
                    TypeData::Error.wrap(db)
                }
            }
        }
        ast::TypeExprData::Struct(fields) => TypeData::Struct(
            fields
                .into_iter()
                .map(|(name, tp)| (name, resolve_type(db, loader, module, tp, type_params)))
                .collect(),
        )
        .wrap(db),
        ast::TypeExprData::Variant(alts) => TypeData::Variant(
            alts.into_iter()
                .map(|(name, tp)| (name, resolve_type(db, loader, module, tp, type_params)))
                .collect(),
        )
        .wrap(db),
        ast::TypeExprData::Tuple(tps) => TypeData::Tuple(
            tps.into_iter()
                .map(|tp| resolve_type(db, loader, module, tp, type_params))
                .collect(),
        )
        .wrap(db),
        ast::TypeExprData::Slice(tp, is_mut) => {
            TypeData::Slice(resolve_type(db, loader, module, tp, type_params), is_mut).wrap(db)
        }
        ast::TypeExprData::Ref(tp, is_mut) => {
            TypeData::Ref(resolve_type(db, loader, module, tp, type_params), is_mut).wrap(db)
        }
        ast::TypeExprData::Array(n, tp) => {
            TypeData::Array(n, resolve_type(db, loader, module, tp, type_params)).wrap(db)
        }
        ast::TypeExprData::Fn(fn_type) => {
            let mut bound = type_params.to_vec();
            bound.extend(fn_type.params.iter().copied());
            let mut args = Vec::with_capacity(fn_type.args.len());
            let mut implicit = Vec::with_capacity(fn_type.args.len());
            for (tp, is_implicit) in fn_type.args {
                args.push(resolve_type(db, loader, module, tp, &bound));
                implicit.push(is_implicit);
            }
            let ret = resolve_type(db, loader, module, fn_type.ret, &bound);
            TypeData::Fn(FnSig {
                args,
                params: fn_type.params,
                implicit,
                ret,
            })
            .wrap(db)
        }
        ast::TypeExprData::Error => TypeData::Error.wrap(db),
    }
}

/// Resolves the right-hand side of a `type` definition in its own module.
#[salsa::tracked(returns(copy))]
pub fn resolved_type_def_tp<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    def: TypeDef<'db>,
) -> TypeId<'db> {
    let module = loader
        .module_for_source(db, def.sf(db))
        .expect("type definition's module is loaded");
    resolve_type(db, loader, module, def.tp(db), &def.params(db))
}

/// Resolves a function's signature in its own module.
#[salsa::tracked(returns(clone))]
pub fn resolved_fn_sig<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    func: FnDef<'db>,
) -> FnSig<'db> {
    let module = loader
        .module_for_source(db, func.sf(db))
        .expect("function definition's module is loaded");
    let params = func.params(db);
    let mut args = Vec::new();
    let mut implicit = Vec::new();
    for param in func.args(db) {
        args.push(resolve_type(db, loader, module, param.tp, &params));
        implicit.push(param.implicit);
    }
    let ret = match func.ret(db) {
        Some(tp) => resolve_type(db, loader, module, tp, &params),
        None => TypeData::Tuple(vec![]).wrap(db),
    };
    FnSig {
        args,
        params,
        implicit,
        ret,
    }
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
