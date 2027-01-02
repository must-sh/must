//! `must.toml` manifests and `must.lock` lockfiles.
//!
//! A package is a directory with a `must.toml` manifest. It has exactly one
//! crate root: a library (`[lib]`, default `src/lib.must`) or a binary
//! (`[[bin]]`, default `src/main.must`). Dependencies are local paths or git
//! repositories; there is no registry.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

/// The manifest file name.
pub const MANIFEST_FILE: &str = "must.toml";
/// The lockfile file name.
pub const LOCKFILE_FILE: &str = "must.lock";

/// A parsed `must.toml`.
#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub package: Package,
    #[serde(default)]
    pub lib: Option<LibTarget>,
    #[serde(default)]
    pub bin: Vec<BinTarget>,
    #[serde(default)]
    pub dependencies: BTreeMap<String, Dependency>,
}

/// `[package]`.
#[derive(Debug, Clone, Deserialize)]
pub struct Package {
    pub name: String,
    #[serde(default)]
    pub version: Option<String>,
}

/// `[lib]`.
#[derive(Debug, Clone, Deserialize)]
pub struct LibTarget {
    #[serde(default = "default_lib_path")]
    pub path: String,
}

/// `[[bin]]`.
#[derive(Debug, Clone, Deserialize)]
pub struct BinTarget {
    pub name: String,
    #[serde(default = "default_bin_path")]
    pub path: String,
}

fn default_lib_path() -> String {
    "src/lib.must".to_string()
}

fn default_bin_path() -> String {
    "src/main.must".to_string()
}

/// One `[dependencies]` entry: either a local path or a git repository.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Dependency {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub git: Option<String>,
    #[serde(default)]
    pub rev: Option<String>,
    #[serde(default)]
    pub tag: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
}

impl Dependency {
    /// Checks that the dependency names exactly one source and at most one
    /// git ref.
    pub fn validate(&self, name: &str) -> Result<(), String> {
        match (&self.path, &self.git) {
            (Some(_), Some(_)) => Err(format!(
                "dependency `{name}` cannot set both `path` and `git`"
            )),
            (None, None) => Err(format!(
                "dependency `{name}` must set either `path` or `git`"
            )),
            (Some(_), None) => {
                if self.rev.is_some() || self.tag.is_some() || self.branch.is_some() {
                    Err(format!(
                        "dependency `{name}` sets git ref fields (`rev`/`tag`/`branch`) with `path`"
                    ))
                } else {
                    Ok(())
                }
            }
            (None, Some(_)) => {
                let refs = [
                    self.rev.is_some(),
                    self.tag.is_some(),
                    self.branch.is_some(),
                ]
                .into_iter()
                .filter(|set| *set)
                .count();
                if refs > 1 {
                    Err(format!(
                        "dependency `{name}` sets more than one of `rev`, `tag`, `branch`"
                    ))
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// The kind of crate root a package builds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetKind {
    Lib,
    Bin,
}

/// A package's crate root.
#[derive(Debug, Clone)]
pub struct Target {
    pub kind: TargetKind,
    /// The binary name (for `Bin`) or the package name (for `Lib`).
    pub name: String,
    /// The root source file.
    pub path: PathBuf,
}

impl Manifest {
    /// Parses a manifest from `text`; `path` is used in error messages.
    pub fn parse(text: &str, path: &Path) -> Result<Self, String> {
        let manifest: Manifest = toml::from_str(text)
            .map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
        manifest.validate(path)?;
        Ok(manifest)
    }

    /// Reads and parses the manifest at `path`.
    pub fn load(path: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("couldn't read `{}`: {e}", path.display()))?;
        Self::parse(&text, path)
    }

    /// The package name.
    pub fn name(&self) -> &str {
        &self.package.name
    }

    /// The package version (defaults to `0.0.0`).
    pub fn version(&self) -> &str {
        self.package.version.as_deref().unwrap_or("0.0.0")
    }

    /// Validates the package name and dependency entries.
    fn validate(&self, path: &Path) -> Result<(), String> {
        if !is_valid_crate_name(&self.package.name) {
            return Err(format!(
                "`{}`: invalid package name `{}` (crate names must be identifiers and not keywords)",
                path.display(),
                self.package.name
            ));
        }
        for (name, dep) in &self.dependencies {
            if !is_valid_crate_name(name) {
                return Err(format!(
                    "`{}`: invalid dependency name `{name}` (crate names must be identifiers and not keywords)",
                    path.display()
                ));
            }
            dep.validate(name)
                .map_err(|e| format!("`{}`: {e}", path.display()))?;
        }
        Ok(())
    }

    /// Resolves the package's crate root relative to `dir`.
    ///
    /// `is_root` is false for dependencies, which must be libraries.
    pub fn target(&self, dir: &Path, is_root: bool) -> Result<Target, String> {
        let lib = self.lib.as_ref().map(|lib| dir.join(&lib.path));
        let bins: Vec<Target> = self
            .bin
            .iter()
            .map(|bin| Target {
                kind: TargetKind::Bin,
                name: bin.name.clone(),
                path: dir.join(&bin.path),
            })
            .collect();

        if lib.is_some() && !bins.is_empty() {
            return Err(format!(
                "package `{}` cannot define both `[lib]` and `[[bin]]` yet",
                self.package.name
            ));
        }
        if bins.len() > 1 {
            return Err(format!(
                "package `{}` defines multiple `[[bin]]` targets; only one is supported",
                self.package.name
            ));
        }

        let target = if let Some(path) = lib {
            Target {
                kind: TargetKind::Lib,
                name: self.package.name.clone(),
                path,
            }
        } else if let Some(bin) = bins.into_iter().next() {
            bin
        } else {
            let lib_path = dir.join(default_lib_path());
            let bin_path = dir.join(default_bin_path());
            if lib_path.exists() {
                Target {
                    kind: TargetKind::Lib,
                    name: self.package.name.clone(),
                    path: lib_path,
                }
            } else if bin_path.exists() {
                Target {
                    kind: TargetKind::Bin,
                    name: self.package.name.clone(),
                    path: bin_path,
                }
            } else {
                return Err(format!(
                    "package `{}` has no `[lib]` or `[[bin]]` target (expected `{}` or `{}`)",
                    self.package.name,
                    lib_path.display(),
                    bin_path.display()
                ));
            }
        };

        if !is_root && target.kind != TargetKind::Lib {
            return Err(format!(
                "dependency `{}` has no library target",
                self.package.name
            ));
        }
        if !target.path.exists() {
            return Err(format!(
                "package `{}`: crate root `{}` does not exist",
                self.package.name,
                target.path.display()
            ));
        }
        Ok(target)
    }
}

/// Whether `name` can be used as a crate name in source paths.
pub fn is_valid_crate_name(name: &str) -> bool {
    if name == "_" || is_keyword(name) {
        return false;
    }
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Keywords and primitive type names that cannot be used as a crate name in
/// source paths.
fn is_keyword(name: &str) -> bool {
    matches!(
        name,
        "self"
            | "super"
            | "crate"
            | "pub"
            | "module"
            | "static"
            | "mut"
            | "type"
            | "fn"
            | "extern"
            | "let"
            | "in"
            | "if"
            | "else"
            | "while"
            | "match"
            | "as"
            | "true"
            | "false"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "f16"
            | "f32"
            | "f64"
            | "f128"
            | "bool"
    )
}

/// Walks up from `start` (a file or directory) looking for `must.toml`.
pub fn find_manifest(start: &Path) -> Option<PathBuf> {
    let mut dir = if start.is_file() {
        start.parent()?.to_path_buf()
    } else {
        start.to_path_buf()
    };
    loop {
        let candidate = dir.join(MANIFEST_FILE);
        if candidate.is_file() {
            return Some(candidate);
        }
        if !dir.pop() {
            return None;
        }
    }
}

/// A parsed `must.lock`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Lockfile {
    #[serde(default = "default_lock_version")]
    pub version: u32,
    #[serde(default)]
    pub package: Vec<LockedPackage>,
}

fn default_lock_version() -> u32 {
    1
}

impl Default for Lockfile {
    fn default() -> Self {
        Self {
            version: 1,
            package: vec![],
        }
    }
}

/// One locked git dependency.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedPackage {
    pub name: String,
    /// `git+<url>`.
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tag: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
    pub commit: String,
}

impl Lockfile {
    /// Reads the lockfile at `path`, or returns `None` if it does not exist.
    pub fn load(path: &Path) -> Result<Option<Self>, String> {
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("couldn't read `{}`: {e}", path.display()))?;
        let lock: Lockfile = toml::from_str(&text)
            .map_err(|e| format!("failed to parse `{}`: {e}", path.display()))?;
        if lock.version != 1 {
            return Err(format!(
                "`{}`: unsupported lockfile version {} (expected 1)",
                path.display(),
                lock.version
            ));
        }
        Ok(Some(lock))
    }

    /// Writes the lockfile to `path`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let text = toml::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize `{}`: {e}", path.display()))?;
        std::fs::write(path, text).map_err(|e| format!("couldn't write `{}`: {e}", path.display()))
    }

    /// Finds the locked entry for `name` from `source`.
    pub fn find(&self, name: &str, source: &str) -> Option<&LockedPackage> {
        self.package
            .iter()
            .find(|pkg| pkg.name == name && pkg.source == source)
    }
}
