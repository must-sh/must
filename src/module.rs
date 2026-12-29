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

    /// The `a::b` prefix of a module's qualified names (empty for the root).
    pub fn qualified_prefix(self, db: &dyn Database, module: ModuleId) -> String {
        self.paths(db)[module.0 as usize].join("::")
    }
}

/// The sorted names of the `module` declarations in `source`.
pub fn declared_modules(db: &dyn Database, source: Source) -> Vec<String> {
    let file = input::parse_file(db, source);
    let mut decls = Vec::new();
    for def in file.defs(db) {
        if let ast::Def::Module { name, .. } = def {
            decls.push(name.text(db).clone());
        }
    }
    decls.sort();
    decls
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
    let root_source = cache.source(db, &root_file, root_text);
    let root_name = root_file
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("main")
        .to_string();

    let mut modules = vec![ModuleInfo {
        source: root_source,
        path: vec![],
        file: root_file.clone(),
        parent: None,
        name: root_name,
        is_pub: true,
    }];
    let mut file_to_id: HashMap<PathBuf, ModuleId> = HashMap::new();
    file_to_id.insert(root_file, ModuleId(0));
    let mut errors: Vec<LoadError> = vec![];

    let mut i = 0;
    while i < modules.len() {
        let source = modules[i].source;
        let module_id = ModuleId(i as u32);
        let module_path = modules[i].path.clone();
        // Collect the module declarations first so the parse result (and its
        // borrow of `db`) is dropped before we read child files and mutate
        // the source cache.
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
                errors.push(LoadError {
                    source,
                    start_byte,
                    end_byte,
                    message: format!("cannot name a module `{seg}`"),
                });
                continue;
            }
            if declared.contains(&seg) {
                errors.push(LoadError {
                    source,
                    start_byte,
                    end_byte,
                    message: format!("duplicate module declaration `{seg}`"),
                });
                continue;
            }
            declared.push(seg.clone());

            let mut dir = root_dir.clone();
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
                errors.push(LoadError {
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
                errors.push(LoadError {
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
            if let Some(existing) = file_to_id.get(&chosen).copied() {
                let existing = &modules[existing.0 as usize];
                let existing_name = if existing.path.is_empty() {
                    "the crate root".to_string()
                } else {
                    format!("module `{}`", existing.path.join("::"))
                };
                errors.push(LoadError {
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
                    errors.push(LoadError {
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
            let id = ModuleId(modules.len() as u32);
            modules.push(ModuleInfo {
                source: child_source,
                path: child_path,
                file: chosen.clone(),
                parent: Some(module_id),
                name: seg,
                is_pub,
            });
            file_to_id.insert(chosen, id);
        }
        i += 1;
    }

    let sources = modules.iter().map(|m| m.source).collect();
    let paths = modules.iter().map(|m| m.path.clone()).collect();
    let files = modules.iter().map(|m| m.file.clone()).collect();
    let parents = modules.iter().map(|m| m.parent).collect();
    let names = modules.iter().map(|m| m.name.clone()).collect();
    let exported = modules.iter().map(|m| m.is_pub).collect();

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
        errors,
    )
}
