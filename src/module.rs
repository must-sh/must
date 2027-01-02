//! Module identity, loading, and the module tree.
//!
//! A file is a module. The entry file is the crate root (module path `[]`);
//! a child module `m` is declared by its parent with `module m` (or
//! `pub module m` for a module exported from the crate) and loaded from
//! `<parent_dir>/m.must` or `<parent_dir>/m/mod.must`. Its own children live
//! in `<parent_dir>/m/`.
//!
//! Every module has a single owner — the parent that declares it — so only
//! declared modules belong to the crate, and module files are never
//! discovered implicitly.
//!
//! [`build_loader`] discovers and reads every module reachable from the root
//! before type checking starts, and freezes the result into a salsa input
//! ([`ModuleLoader`]). All later queries read module sources and paths from
//! that input, so the same file is never loaded twice.

use std::{
    collections::HashMap,
    fs::read_to_string,
    io,
    path::{Path as FsPath, PathBuf},
};

use salsa::{Database, Setter};

use crate::{
    ast::{self, Ident},
    input::{self, Source},
};

/// A module's identity: an index into the [`ModuleLoader`]'s tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, salsa::SalsaValue)]
pub struct ModuleId(pub u32);

/// A crate's identity: an index into the [`ModuleLoader`]'s crate tables.
///
/// Crate 0 is always the root crate of the build; dependencies follow in
/// discovery order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, salsa::SalsaValue)]
pub struct CrateId(pub u32);

/// A top-level item's identity: its module and its name. `qualified` is the
/// canonical display/symbol name (`name` in the root module, `a::b::name` in
/// a child module).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, salsa::SalsaValue)]
pub struct DefId<'db> {
    pub module: ModuleId,
    pub name: Ident<'db>,
    pub qualified: Ident<'db>,
}

impl<'db> DefId<'db> {
    pub fn new(
        db: &'db dyn Database,
        loader: ModuleLoader,
        module: ModuleId,
        name: Ident<'db>,
    ) -> Self {
        let qualified = qualified_name(db, loader, module, name);
        Self {
            module,
            name,
            qualified,
        }
    }

    /// Renders the qualified name, for diagnostics.
    pub fn display(self, db: &dyn Database) -> String {
        self.qualified.text(db).clone()
    }
}

/// A module load error discovered before type checking (e.g. a missing or
/// ambiguous module file, a duplicate declaration, or an unreadable file).
#[derive(Debug, Clone, PartialEq, Eq, salsa::SalsaValue)]
pub struct LoadError {
    pub source: Source,
    pub start_byte: usize,
    pub end_byte: usize,
    pub message: String,
}

/// The frozen module tree: every module reachable from the root, its source,
/// path, file, parent, name, and whether it is exported. `ModuleId(i)`
/// indexes every vector.
#[salsa::input(debug)]
pub struct ModuleLoader {
    #[returns(ref)]
    pub root: ModuleId,
    #[returns(ref)]
    pub root_dir: PathBuf,
    #[returns(ref)]
    pub sources: Vec<Source>,
    #[returns(ref)]
    pub paths: Vec<Vec<String>>,
    #[returns(ref)]
    pub files: Vec<PathBuf>,
    #[returns(ref)]
    pub parents: Vec<Option<ModuleId>>,
    #[returns(ref)]
    pub names: Vec<String>,
    #[returns(ref)]
    pub exported: Vec<bool>,
    #[returns(ref)]
    pub errors: Vec<LoadError>,
    /// The crate each module belongs to.
    #[returns(ref)]
    pub module_crates: Vec<CrateId>,
    /// The name of each crate (its `[package] name`).
    #[returns(ref)]
    pub crate_names: Vec<String>,
    /// The root module of each crate.
    #[returns(ref)]
    pub crate_roots: Vec<ModuleId>,
    /// The directory each crate's root file lives in.
    #[returns(ref)]
    pub crate_dirs: Vec<PathBuf>,
    /// The direct dependencies of each crate.
    #[returns(ref)]
    pub crate_deps: Vec<Vec<CrateId>>,
}

impl ModuleLoader {
    pub fn source(self, db: &dyn Database, module: ModuleId) -> Source {
        self.sources(db)[module.0 as usize]
    }

    pub fn path(self, db: &dyn Database, module: ModuleId) -> Vec<String> {
        self.paths(db)[module.0 as usize].clone()
    }

    pub fn path_ref(self, db: &dyn Database, module: ModuleId) -> &[String] {
        &self.paths(db)[module.0 as usize]
    }

    pub fn file(self, db: &dyn Database, module: ModuleId) -> PathBuf {
        self.files(db)[module.0 as usize].clone()
    }

    pub fn parent(self, db: &dyn Database, module: ModuleId) -> Option<ModuleId> {
        self.parents(db)[module.0 as usize]
    }

    pub fn name(self, db: &dyn Database, module: ModuleId) -> String {
        self.names(db)[module.0 as usize].clone()
    }

    /// Whether `module` is exported from the crate (`pub module`).
    pub fn is_pub(self, db: &dyn Database, module: ModuleId) -> bool {
        self.exported(db)[module.0 as usize]
    }

    pub fn module_count(self, db: &dyn Database) -> usize {
        self.sources(db).len()
    }

    pub fn find_by_path(self, db: &dyn Database, path: &[String]) -> Option<ModuleId> {
        self.paths(db)
            .iter()
            .position(|p| p.as_slice() == path)
            .map(|i| ModuleId(i as u32))
    }

    pub fn child_named(self, db: &dyn Database, parent: ModuleId, name: &str) -> Option<ModuleId> {
        let parents = self.parents(db);
        let names = self.names(db);
        parents
            .iter()
            .enumerate()
            .find(|(i, p)| **p == Some(parent) && names[*i] == name)
            .map(|(i, _)| ModuleId(i as u32))
    }

    /// Whether `ancestor` is `module` itself or one of its parents.
    pub fn is_ancestor(self, db: &dyn Database, ancestor: ModuleId, mut module: ModuleId) -> bool {
        loop {
            if module == ancestor {
                return true;
            }
            match self.parent(db, module) {
                Some(parent) => module = parent,
                None => return false,
            }
        }
    }

    pub fn module_for_source(self, db: &dyn Database, source: Source) -> Option<ModuleId> {
        self.sources(db)
            .iter()
            .position(|s| *s == source)
            .map(|i| ModuleId(i as u32))
    }

    pub fn module_for_file(self, db: &dyn Database, file: &FsPath) -> Option<ModuleId> {
        self.files(db)
            .iter()
            .position(|f| f == file)
            .map(|i| ModuleId(i as u32))
    }

    /// The crate a module belongs to.
    pub fn crate_of(self, db: &dyn Database, module: ModuleId) -> CrateId {
        self.module_crates(db)[module.0 as usize]
    }

    pub fn crate_count(self, db: &dyn Database) -> usize {
        self.crate_names(db).len()
    }

    pub fn crate_name(self, db: &dyn Database, crate_id: CrateId) -> String {
        self.crate_names(db)[crate_id.0 as usize].clone()
    }

    pub fn crate_root(self, db: &dyn Database, crate_id: CrateId) -> ModuleId {
        self.crate_roots(db)[crate_id.0 as usize]
    }

    pub fn crate_dir(self, db: &dyn Database, crate_id: CrateId) -> PathBuf {
        self.crate_dirs(db)[crate_id.0 as usize].clone()
    }

    pub fn crate_dependencies(self, db: &dyn Database, crate_id: CrateId) -> Vec<CrateId> {
        self.crate_deps(db)[crate_id.0 as usize].clone()
    }

    /// Whether `target` is a direct dependency of `from`.
    pub fn is_direct_dep(self, db: &dyn Database, from: CrateId, target: CrateId) -> bool {
        self.crate_deps(db)[from.0 as usize].contains(&target)
    }

    /// The direct dependency of `from` named `name`, if any.
    pub fn direct_dep_by_name(
        self,
        db: &dyn Database,
        from: CrateId,
        name: &str,
    ) -> Option<CrateId> {
        let names = self.crate_names(db);
        self.crate_deps(db)[from.0 as usize]
            .iter()
            .copied()
            .find(|dep| names[dep.0 as usize] == name)
    }

    /// Whether `module` is exported from its crate: every module on the path
    /// from the crate root to `module` (inclusive) is `pub`.
    pub fn is_exported(self, db: &dyn Database, mut module: ModuleId) -> bool {
        loop {
            if !self.is_pub(db, module) {
                return false;
            }
            match self.parent(db, module) {
                Some(parent) => module = parent,
                None => return true,
            }
        }
    }

    /// The root module of the crate `module` belongs to.
    pub fn crate_root_of(self, db: &dyn Database, module: ModuleId) -> ModuleId {
        self.crate_root(db, self.crate_of(db, module))
    }

    /// The `a::b` prefix of a module's qualified names (empty for the root
    /// crate's root module). For dependency crates the prefix starts with the
    /// crate name, so symbols and diagnostics are crate-qualified.
    pub fn qualified_prefix(self, db: &dyn Database, module: ModuleId) -> String {
        let crate_id = self.crate_of(db, module);
        let path = self.paths(db)[module.0 as usize].join("::");
        if crate_id.0 == 0 {
            path
        } else {
            let name = &self.crate_names(db)[crate_id.0 as usize];
            if path.is_empty() {
                name.clone()
            } else {
                format!("{name}::{path}")
            }
        }
    }
}

/// Whether `name` is reserved for relative module paths (`self::`, `super::`,
/// `crate::`) and therefore cannot name a module.
pub fn is_path_keyword(name: &str) -> bool {
    matches!(name, "self" | "super" | "crate")
}

/// The canonical qualified name of `name` in `module`.
pub fn qualified_name<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    name: Ident<'db>,
) -> Ident<'db> {
    let prefix = loader.qualified_prefix(db, module);
    if prefix.is_empty() {
        name
    } else {
        Ident::new(db, format!("{prefix}::{}", name.text(db)))
    }
}

struct ModuleInfo {
    source: Source,
    path: Vec<String>,
    file: PathBuf,
    parent: Option<ModuleId>,
    name: String,
    is_pub: bool,
    crate_id: CrateId,
}

/// A source of file contents for module discovery.
///
/// The CLI reads from disk ([`DiskFiles`]); the LSP overlays open editor
/// buffers on top of disk so unsaved changes are visible to the loader.
pub trait FileProvider {
    /// Whether `path` exists (on disk or in an overlay).
    fn exists(&self, path: &FsPath) -> bool;
    /// Reads `path`'s contents.
    fn read(&self, path: &FsPath) -> io::Result<String>;
    /// Lists the `.must` files directly inside `dir`.
    fn list_must_files(&self, dir: &FsPath) -> Vec<PathBuf>;
}

/// Reads files from the filesystem.
pub struct DiskFiles;

impl FileProvider for DiskFiles {
    fn exists(&self, path: &FsPath) -> bool {
        path.exists()
    }

    fn read(&self, path: &FsPath) -> io::Result<String> {
        read_to_string(path)
    }

    fn list_must_files(&self, dir: &FsPath) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("must") && path.is_file() {
                    out.push(path);
                }
            }
        }
        out.sort();
        out
    }
}

/// A cache of salsa [`Source`] inputs keyed by file path, so repeated loader
/// rebuilds (e.g. in the LSP) reuse parse results for unchanged files.
#[derive(Default)]
pub struct SourceCache {
    sources: HashMap<PathBuf, Source>,
}

impl SourceCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the [`Source`] for `path`, creating it or updating its text if
    /// it changed.
    ///
    /// Takes `&mut dyn Database` because updating an existing [`Source`] uses
    /// salsa's input setter ([`Setter::to`]), which bumps the database revision
    /// and invalidates queries that read it. Queries themselves only need
    /// `&dyn Database`.
    pub fn source(&mut self, db: &mut dyn Database, path: &FsPath, text: String) -> Source {
        let path = path.to_path_buf();
        if let Some(&source) = self.sources.get(&path) {
            if source.text(&*db) != &text {
                source.set_text(db).to(text);
            }
            source
        } else {
            let source = Source::new(db, text, path.clone());
            self.sources.insert(path, source);
            source
        }
    }
}

/// Discovers and reads every module declared by the crate root and its
/// descendants, returning the frozen [`ModuleLoader`] input.
///
/// Discovery walks `module` declarations: each child is looked up next to its
/// parent (`<dir>/name.must` or `<dir>/name/mod.must`). Files that are not
/// declared by any module are not part of the crate.
///
/// Takes `&mut dyn Database` because it creates and updates [`Source`] inputs
/// through [`SourceCache`]; salsa input setters require exclusive access to
/// the database. Queries only need `&dyn Database`.
pub fn build_loader(db: &mut dyn Database, root_file: &FsPath, root_text: String) -> ModuleLoader {
    let mut cache = SourceCache::new();
    build_loader_with(db, root_file, root_text, &DiskFiles, &mut cache)
}

/// Like [`build_loader`], but reads module files through `fs` and reuses
/// [`Source`] inputs from `cache`.
///
/// Takes `&mut dyn Database` for the same reason as [`build_loader`]: the
/// cache may update existing [`Source`] inputs via salsa setters.
pub fn build_loader_with(
    db: &mut dyn Database,
    root_file: &FsPath,
    root_text: String,
    fs: &dyn FileProvider,
    cache: &mut SourceCache,
) -> ModuleLoader {
    let root_file = root_file.to_path_buf();
    let root_dir = root_file
        .parent()
        .unwrap_or_else(|| FsPath::new("."))
        .to_path_buf();
    let root_name = root_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("main")
        .to_string();
    let mut builder = LoaderBuilder::new();
    builder.add_crate(
        db,
        CrateId(0),
        &root_name,
        &root_file,
        root_text,
        &root_dir,
        vec![],
        vec![],
        fs,
        cache,
    );
    builder.finish(db)
}

/// Incrementally builds a [`ModuleLoader`] from one or more crates.
///
/// The root crate must be added first (crate 0); dependencies follow in
/// discovery order. Each crate's modules are loaded relative to that crate's
/// own directory, and module names that collide with a direct dependency's
/// crate name are rejected.
pub struct LoaderBuilder {
    modules: Vec<ModuleInfo>,
    file_to_id: HashMap<PathBuf, ModuleId>,
    errors: Vec<LoadError>,
    crate_names: Vec<String>,
    crate_roots: Vec<ModuleId>,
    crate_dirs: Vec<PathBuf>,
    crate_deps: Vec<Vec<CrateId>>,
}

impl Default for LoaderBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl LoaderBuilder {
    pub fn new() -> Self {
        Self {
            modules: vec![],
            file_to_id: HashMap::new(),
            errors: vec![],
            crate_names: vec![],
            crate_roots: vec![],
            crate_dirs: vec![],
            crate_deps: vec![],
        }
    }

    /// Loads one crate's root module and all modules it declares.
    ///
    /// `dep_names` are the names of the crate's direct dependencies; a local
    /// module with one of those names would make `name::...` paths ambiguous,
    /// so it is reported as a load error.
    #[allow(clippy::too_many_arguments)]
    pub fn add_crate(
        &mut self,
        db: &mut dyn Database,
        crate_id: CrateId,
        crate_name: &str,
        root_file: &FsPath,
        root_text: String,
        crate_dir: &FsPath,
        deps: Vec<CrateId>,
        dep_names: Vec<String>,
        fs: &dyn FileProvider,
        cache: &mut SourceCache,
    ) {
        assert_eq!(crate_id.0 as usize, self.crate_names.len());
        let root_file = root_file.to_path_buf();
        let crate_dir = crate_dir.to_path_buf();
        let root_source = cache.source(db, &root_file, root_text);
        let root_index = self.modules.len();
        let root_module_id = ModuleId(root_index as u32);
        self.crate_names.push(crate_name.to_string());
        self.crate_roots.push(root_module_id);
        self.crate_dirs.push(crate_dir.clone());
        self.crate_deps.push(deps);
        self.modules.push(ModuleInfo {
            source: root_source,
            path: vec![],
            file: root_file.clone(),
            parent: None,
            name: crate_name.to_string(),
            is_pub: true,
            crate_id,
        });
        self.file_to_id.insert(root_file, root_module_id);

        let mut i = root_index;
        while i < self.modules.len() {
            let source = self.modules[i].source;
            let module_id = ModuleId(i as u32);
            let module_path = self.modules[i].path.clone();
            // Collect the module declarations first so the parse result (and
            // its borrow of `db`) is dropped before we read child files and
            // mutate the source cache.
            let declarations: Vec<(String, bool, usize, usize)> = {
                let file = input::parse_file(&*db, source);
                let mut decls = Vec::new();
                for def in file.defs(&*db) {
                    let ast::Def::Module { name, is_pub, span } = def else {
                        continue;
                    };
                    decls.push((
                        name.text(&*db).clone(),
                        is_pub,
                        span.start_byte(&*db),
                        span.end_byte(&*db),
                    ));
                }
                decls
            };
            let mut declared: Vec<String> = vec![];
            for (seg, is_pub, start_byte, end_byte) in declarations {
                if is_path_keyword(&seg) {
                    self.errors.push(LoadError {
                        source,
                        start_byte,
                        end_byte,
                        message: format!("cannot name a module `{seg}`"),
                    });
                    continue;
                }
                if dep_names.iter().any(|dep| dep == &seg) {
                    self.errors.push(LoadError {
                        source,
                        start_byte,
                        end_byte,
                        message: format!("module `{seg}` conflicts with dependency crate `{seg}`"),
                    });
                    continue;
                }
                if declared.contains(&seg) {
                    self.errors.push(LoadError {
                        source,
                        start_byte,
                        end_byte,
                        message: format!("duplicate module declaration `{seg}`"),
                    });
                    continue;
                }
                declared.push(seg.clone());

                let mut dir = crate_dir.clone();
                for s in &module_path {
                    dir.push(s);
                }
                let file1 = dir.join(format!("{seg}.must"));
                let file2 = dir.join(format!("{seg}/mod.must"));
                let (chosen, other) = match (fs.exists(&file1), fs.exists(&file2)) {
                    (true, true) => (Some(file1.clone()), Some(file2.clone())),
                    (true, false) => (Some(file1.clone()), None),
                    (false, true) => (Some(file2.clone()), None),
                    (false, false) => (None, None),
                };
                if let Some(other) = other {
                    self.errors.push(LoadError {
                        source,
                        start_byte,
                        end_byte,
                        message: format!(
                            "ambiguous module `{seg}`: both `{}` and `{}` exist",
                            file1.display(),
                            other.display()
                        ),
                    });
                }
                let Some(chosen) = chosen else {
                    self.errors.push(LoadError {
                        source,
                        start_byte,
                        end_byte,
                        message: format!(
                            "module `{seg}` not found: expected `{}` or `{}`",
                            file1.display(),
                            file2.display()
                        ),
                    });
                    continue;
                };
                if let Some(existing) = self.file_to_id.get(&chosen).copied() {
                    let existing = &self.modules[existing.0 as usize];
                    let existing_name = if existing.path.is_empty() {
                        format!(
                            "the root of crate `{}`",
                            self.crate_names[existing.crate_id.0 as usize]
                        )
                    } else {
                        format!("module `{}`", existing.path.join("::"))
                    };
                    self.errors.push(LoadError {
                        source,
                        start_byte,
                        end_byte,
                        message: format!(
                            "module `{seg}` resolves to `{}`, which is already loaded as {existing_name}",
                            chosen.display()
                        ),
                    });
                    continue;
                }
                let text = match fs.read(&chosen) {
                    Ok(text) => text,
                    Err(e) => {
                        self.errors.push(LoadError {
                            source,
                            start_byte,
                            end_byte,
                            message: format!(
                                "couldn't read module `{seg}` at `{}`: {e}",
                                chosen.display()
                            ),
                        });
                        continue;
                    }
                };
                let child_source = cache.source(db, &chosen, text);
                let mut child_path = module_path.clone();
                child_path.push(seg.clone());
                let id = ModuleId(self.modules.len() as u32);
                self.modules.push(ModuleInfo {
                    source: child_source,
                    path: child_path,
                    file: chosen.clone(),
                    parent: Some(module_id),
                    name: seg,
                    is_pub,
                    crate_id,
                });
                self.file_to_id.insert(chosen, id);
            }
            i += 1;
        }
    }

    pub fn finish(self, db: &mut dyn Database) -> ModuleLoader {
        let sources = self.modules.iter().map(|m| m.source).collect();
        let paths = self.modules.iter().map(|m| m.path.clone()).collect();
        let files = self.modules.iter().map(|m| m.file.clone()).collect();
        let parents = self.modules.iter().map(|m| m.parent).collect();
        let names = self.modules.iter().map(|m| m.name.clone()).collect();
        let exported = self.modules.iter().map(|m| m.is_pub).collect();
        let module_crates = self.modules.iter().map(|m| m.crate_id).collect();
        let root_dir = self.crate_dirs.first().cloned().unwrap_or_default();
        ModuleLoader::new(
            db,
            ModuleId(0),
            root_dir,
            sources,
            paths,
            files,
            parents,
            names,
            exported,
            self.errors,
            module_crates,
            self.crate_names,
            self.crate_roots,
            self.crate_dirs,
            self.crate_deps,
        )
    }
}
