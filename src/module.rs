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
    path::{Path as FsPath, PathBuf},
};

use salsa::Database;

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

    /// The `a::b` prefix of a module's qualified names (empty for the root).
    pub fn qualified_prefix(self, db: &dyn Database, module: ModuleId) -> String {
        self.paths(db)[module.0 as usize].join("::")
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
}

/// Discovers and reads every module declared by the crate root and its
/// descendants, returning the frozen [`ModuleLoader`] input.
///
/// Discovery walks `module` declarations: each child is looked up next to its
/// parent (`<dir>/name.must` or `<dir>/name/mod.must`). Files that are not
/// declared by any module are not part of the crate.
pub fn build_loader(db: &dyn Database, root_file: &FsPath, root_text: String) -> ModuleLoader {
    let root_file = root_file.to_path_buf();
    let root_dir = root_file
        .parent()
        .unwrap_or_else(|| FsPath::new("."))
        .to_path_buf();
    let root_source = Source::new(db, root_text, root_file.clone());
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
        let file = input::parse_file(db, source);
        let mut declared: Vec<String> = vec![];
        for def in file.defs(db) {
            let ast::Def::Module { name, is_pub, span } = def else {
                continue;
            };
            let seg = name.text(db).clone();
            let start_byte = span.start_byte(db);
            let end_byte = span.end_byte(db);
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
            let (chosen, other) = match (file1.exists(), file2.exists()) {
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
            let text = match read_to_string(&chosen) {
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
            let child_source = Source::new(db, text, chosen.clone());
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
