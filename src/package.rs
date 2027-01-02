//! Package resolution: manifests -> crate graph -> module loader.
//!
//! Dependencies are local paths or git repositories. Git dependencies are
//! cloned into a cache (`$MUST_CACHE_DIR`, `$XDG_CACHE_HOME/must`, or
//! `~/.cache/must`) and checked out at a pinned commit recorded in `must.lock`.
//! There is no registry.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use salsa::Database;

use crate::manifest::{self, Dependency, LockedPackage, Lockfile, MANIFEST_FILE, Manifest, Target};
use crate::module::{CrateId, DiskFiles, LoaderBuilder, ModuleLoader, SourceCache};

/// Options controlling dependency resolution.
#[derive(Debug, Clone, Default)]
pub struct ResolveOptions {
    /// Fail if `must.lock` is missing or out of date instead of updating it.
    pub locked: bool,
    /// Use only cached git repositories and checkouts; never run `git fetch`.
    pub offline: bool,
    /// Re-resolve git refs instead of using the commits in `must.lock`.
    pub update: bool,
}

/// Where a crate's source came from.
#[derive(Debug, Clone)]
pub enum CrateSource {
    Path(PathBuf),
    Git {
        url: String,
        commit: String,
        tag: Option<String>,
        rev: Option<String>,
        branch: Option<String>,
    },
}

impl CrateSource {
    /// A key identifying this exact crate source (path or git commit).
    pub fn key(&self) -> String {
        match self {
            CrateSource::Path(dir) => format!("path+{}", dir.display()),
            CrateSource::Git { url, commit, .. } => format!("git+{url}#{commit}"),
        }
    }
}

/// One crate in the resolved graph.
#[derive(Debug, Clone)]
pub struct CrateInfo {
    pub name: String,
    pub version: String,
    pub dir: PathBuf,
    pub manifest_path: PathBuf,
    pub root_file: PathBuf,
    pub source: CrateSource,
    pub deps: Vec<CrateId>,
    pub target: Target,
}

/// The resolved crate graph for a package.
#[derive(Debug, Clone)]
pub struct PackageGraph {
    pub root: CrateId,
    pub crates: Vec<CrateInfo>,
    pub lockfile_path: PathBuf,
}

impl PackageGraph {
    pub fn root_info(&self) -> &CrateInfo {
        &self.crates[self.root.0 as usize]
    }

    pub fn crate_info(&self, id: CrateId) -> &CrateInfo {
        &self.crates[id.0 as usize]
    }
}

/// Resolves the package rooted at `manifest_path` and builds a module loader
/// containing the root crate and every transitive dependency.
pub fn resolve_package(
    db: &mut dyn Database,
    manifest_path: &Path,
    options: &ResolveOptions,
) -> Result<(ModuleLoader, PackageGraph), String> {
    let manifest_path =
        std::fs::canonicalize(manifest_path).unwrap_or_else(|_| manifest_path.to_path_buf());
    let root_dir = manifest_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let lockfile_path = root_dir.join(manifest::LOCKFILE_FILE);
    let existing_lock = Lockfile::load(&lockfile_path)?;

    let mut resolver = Resolver {
        options,
        existing_lock,
        crates: vec![],
        by_name: HashMap::new(),
        visiting: vec![],
    };
    let root_id =
        resolver.resolve_crate(&manifest_path, Some(CrateSource::Path(root_dir)), true)?;
    debug_assert_eq!(root_id, CrateId(0));
    let crates = resolver.crates;

    // Write or verify the lockfile.
    let lock = build_lockfile(&crates);
    if options.locked {
        let existing = Lockfile::load(&lockfile_path)?;
        if existing.is_none() && !lock.package.is_empty() {
            return Err(format!(
                "`{}` is missing; run `must fetch` or `must build` without `--locked`",
                lockfile_path.display()
            ));
        }
        let existing = existing.unwrap_or_default();
        for pkg in &lock.package {
            match existing.find(&pkg.name, &pkg.source) {
                Some(entry) if entry == pkg => {}
                Some(entry) => {
                    return Err(format!(
                        "`{}` is out of date for `{}`: locked {}, required {}; run `must update`",
                        lockfile_path.display(),
                        pkg.name,
                        entry.commit,
                        pkg.commit
                    ));
                }
                None => {
                    return Err(format!(
                        "`{}` is missing an entry for `{}`; run `must update`",
                        lockfile_path.display(),
                        pkg.name
                    ));
                }
            }
        }
    } else if !lock.package.is_empty() || lockfile_path.exists() {
        let new_text = toml::to_string_pretty(&lock)
            .map_err(|e| format!("failed to serialize `{}`: {e}", lockfile_path.display()))?;
        let old_text = std::fs::read_to_string(&lockfile_path).ok();
        if old_text.as_deref() != Some(new_text.as_str()) {
            lock.save(&lockfile_path)?;
        }
    }

    // Build one module loader containing every crate.
    let mut builder = LoaderBuilder::new();
    let mut cache = SourceCache::new();
    let fs = DiskFiles;
    for (i, info) in crates.iter().enumerate() {
        let crate_id = CrateId(i as u32);
        let root_text = std::fs::read_to_string(&info.root_file)
            .map_err(|e| format!("couldn't read `{}`: {e}", info.root_file.display()))?;
        let dep_names: Vec<String> = info
            .deps
            .iter()
            .map(|dep| crates[dep.0 as usize].name.clone())
            .collect();
        let crate_dir = info.root_file.parent().unwrap_or(&info.dir);
        builder.add_crate(
            db,
            crate_id,
            &info.name,
            &info.root_file,
            root_text,
            crate_dir,
            info.deps.clone(),
            dep_names,
            &fs,
            &mut cache,
        );
    }
    let loader = builder.finish(db);
    let graph = PackageGraph {
        root: CrateId(0),
        crates,
        lockfile_path,
    };
    Ok((loader, graph))
}

/// Builds the lockfile entries for all git crates in the graph.
fn build_lockfile(crates: &[CrateInfo]) -> Lockfile {
    let mut package: Vec<LockedPackage> = crates
        .iter()
        .filter_map(|info| match &info.source {
            CrateSource::Git {
                url,
                commit,
                tag,
                rev,
                branch,
            } => Some(LockedPackage {
                name: info.name.clone(),
                source: format!("git+{url}"),
                tag: tag.clone(),
                rev: rev.clone(),
                branch: branch.clone(),
                commit: commit.clone(),
            }),
            CrateSource::Path(_) => None,
        })
        .collect();
    package.sort_by(|a, b| a.name.cmp(&b.name).then(a.source.cmp(&b.source)));
    Lockfile {
        version: 1,
        package,
    }
}

struct Resolver<'a> {
    options: &'a ResolveOptions,
    existing_lock: Option<Lockfile>,
    crates: Vec<CrateInfo>,
    by_name: HashMap<String, CrateId>,
    visiting: Vec<String>,
}

impl Resolver<'_> {
    fn resolve_crate(
        &mut self,
        manifest_path: &Path,
        source: Option<CrateSource>,
        is_root: bool,
    ) -> Result<CrateId, String> {
        let manifest = Manifest::load(manifest_path)?;
        let name = manifest.name().to_string();
        if self.visiting.contains(&name) {
            return Err(format!("cyclic dependency involving crate `{name}`"));
        }
        let dir = manifest_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        let source = source.unwrap_or_else(|| CrateSource::Path(dir.clone()));

        if let Some(&existing) = self.by_name.get(&name) {
            let existing_source = &self.crates[existing.0 as usize].source;
            if existing_source.key() == source.key() {
                return Ok(existing);
            }
            return Err(format!(
                "conflicting versions of crate `{name}`: `{}` and `{}` (only one version of a crate is allowed)",
                existing_source.key(),
                source.key()
            ));
        }

        let target = manifest.target(&dir, is_root)?;
        let id = CrateId(self.crates.len() as u32);
        self.by_name.insert(name.clone(), id);
        self.crates.push(CrateInfo {
            name: name.clone(),
            version: manifest.version().to_string(),
            dir: dir.clone(),
            manifest_path: manifest_path.to_path_buf(),
            root_file: target.path.clone(),
            source,
            deps: vec![],
            target,
        });

        self.visiting.push(name);
        let mut deps = vec![];
        for (dep_name, dep) in &manifest.dependencies {
            let dep_id = self.resolve_dependency(&dir, dep_name, dep)?;
            deps.push(dep_id);
        }
        self.visiting.pop();
        self.crates[id.0 as usize].deps = deps;
        Ok(id)
    }

    fn resolve_dependency(
        &mut self,
        manifest_dir: &Path,
        dep_name: &str,
        dep: &Dependency,
    ) -> Result<CrateId, String> {
        if let Some(path) = &dep.path {
            let dep_dir = std::fs::canonicalize(manifest_dir.join(path)).map_err(|e| {
                format!(
                    "dependency `{dep_name}`: couldn't resolve path `{}`: {e}",
                    manifest_dir.join(path).display()
                )
            })?;
            let dep_manifest = dep_dir.join(MANIFEST_FILE);
            if !dep_manifest.is_file() {
                return Err(format!(
                    "dependency `{dep_name}`: `{}` does not exist",
                    dep_manifest.display()
                ));
            }
            let parsed = Manifest::load(&dep_manifest)?;
            if parsed.name() != dep_name {
                return Err(format!(
                    "dependency `{dep_name}` resolves to package `{}` (dependency keys must match the package name)",
                    parsed.name()
                ));
            }
            return self.resolve_crate(&dep_manifest, Some(CrateSource::Path(dep_dir)), false);
        }

        let url = dep
            .git
            .as_ref()
            .expect("dependency validation requires path or git");
        let source = format!("git+{url}");
        let lock_entry = self
            .existing_lock
            .as_ref()
            .and_then(|lock| lock.find(dep_name, &source));
        let (commit, checkout) = resolve_git(dep_name, url, dep, lock_entry, self.options)?;
        let dep_manifest = checkout.join(MANIFEST_FILE);
        if !dep_manifest.is_file() {
            return Err(format!(
                "dependency `{dep_name}`: `{}` does not exist in `{url}` at {commit}",
                dep_manifest.display()
            ));
        }
        let parsed = Manifest::load(&dep_manifest)?;
        if parsed.name() != dep_name {
            return Err(format!(
                "dependency `{dep_name}` resolves to package `{}` (dependency keys must match the package name)",
                parsed.name()
            ));
        }
        let source = CrateSource::Git {
            url: url.clone(),
            commit,
            tag: dep.tag.clone(),
            rev: dep.rev.clone(),
            branch: dep.branch.clone(),
        };
        self.resolve_crate(&dep_manifest, Some(source), false)
    }
}

/// Resolves a git dependency to a commit and a checked-out directory.
fn resolve_git(
    name: &str,
    url: &str,
    dep: &Dependency,
    lock_entry: Option<&LockedPackage>,
    options: &ResolveOptions,
) -> Result<(String, PathBuf), String> {
    let source = format!("git+{url}");
    let locked_commit = if options.update {
        None
    } else {
        lock_entry
            .filter(|entry| {
                entry.source == source
                    && entry.tag == dep.tag
                    && entry.rev == dep.rev
                    && entry.branch == dep.branch
            })
            .map(|entry| entry.commit.clone())
    };
    if options.locked && locked_commit.is_none() {
        return Err(format!(
            "`must.lock` is missing or out of date for dependency `{name}`; run `must update`"
        ));
    }

    let bare = git_bare_dir(url);
    if options.offline {
        if !bare.exists() {
            return Err(format!(
                "offline: git cache for `{url}` is missing (`{}`)",
                bare.display()
            ));
        }
        let commit = match locked_commit {
            Some(commit) => commit,
            None => resolve_git_ref(&bare, dep)?,
        };
        let checkout = git_checkout_dir(url, &commit);
        if !checkout.exists() {
            return Err(format!(
                "offline: checkout for `{url}` at {commit} is missing (`{}`)",
                checkout.display()
            ));
        }
        return Ok((commit, checkout));
    }

    if !bare.exists() {
        if let Some(parent) = bare.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("couldn't create `{}`: {e}", parent.display()))?;
        }
        let bare_str = bare.to_string_lossy().into_owned();
        run_git(&["clone", "--bare", url, &bare_str])?;
    } else {
        let bare_str = bare.to_string_lossy().into_owned();
        // A bare clone has no fetch refspec, so name the branches and tags
        // explicitly; otherwise `fetch origin` only updates FETCH_HEAD.
        run_git(&[
            "-C",
            &bare_str,
            "fetch",
            "--force",
            "origin",
            "+refs/heads/*:refs/heads/*",
            "+refs/tags/*:refs/tags/*",
        ])?;
    }

    let commit = match locked_commit {
        Some(commit) => {
            let bare_str = bare.to_string_lossy().into_owned();
            let spec = format!("{commit}^{{commit}}");
            if run_git(&["-C", &bare_str, "cat-file", "-e", &spec]).is_err() {
                return Err(format!(
                    "locked commit {commit} for dependency `{name}` was not found in `{url}`; run `must update`"
                ));
            }
            commit
        }
        None => resolve_git_ref(&bare, dep)?,
    };

    let checkout = git_checkout_dir(url, &commit);
    if !checkout.exists() {
        if let Some(parent) = checkout.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("couldn't create `{}`: {e}", parent.display()))?;
        }
        let bare_str = bare.to_string_lossy().into_owned();
        let checkout_str = checkout.to_string_lossy().into_owned();
        run_git(&[
            "-C",
            &bare_str,
            "worktree",
            "add",
            "--detach",
            &checkout_str,
            &commit,
        ])?;
    }
    Ok((commit, checkout))
}

/// Resolves a dependency's `rev`/`tag`/`branch` (or default branch) in a bare
/// repository to a commit hash.
fn resolve_git_ref(bare: &Path, dep: &Dependency) -> Result<String, String> {
    let bare_str = bare.to_string_lossy().into_owned();
    let spec = if let Some(rev) = &dep.rev {
        format!("{rev}^{{commit}}")
    } else if let Some(tag) = &dep.tag {
        format!("refs/tags/{tag}^{{commit}}")
    } else if let Some(branch) = &dep.branch {
        let local = format!("refs/heads/{branch}^{{commit}}");
        if run_git(&["-C", &bare_str, "rev-parse", "--verify", &local]).is_ok() {
            local
        } else {
            format!("refs/remotes/origin/{branch}^{{commit}}")
        }
    } else {
        "HEAD^{commit}".to_string()
    };
    let out = run_git(&["-C", &bare_str, "rev-parse", "--verify", &spec])
        .map_err(|_| format!("couldn't resolve git ref `{spec}` in `{}`", bare.display()))?;
    Ok(out.trim().to_string())
}

fn run_git(args: &[&str]) -> Result<String, String> {
    let output = Command::new("git")
        .args(args)
        .output()
        .map_err(|e| format!("failed to run `git`: {e}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "`git {}` failed: {}",
            args.join(" "),
            stderr.trim()
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// The cache root for git repositories and checkouts.
fn cache_root() -> PathBuf {
    let path = if let Ok(dir) = std::env::var("MUST_CACHE_DIR") {
        PathBuf::from(dir)
    } else if let Ok(dir) = std::env::var("XDG_CACHE_HOME") {
        PathBuf::from(dir).join("must")
    } else if let Ok(home) = std::env::var("HOME") {
        PathBuf::from(home).join(".cache").join("must")
    } else {
        std::env::temp_dir().join("must-cache")
    };
    if path.is_absolute() {
        path
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    }
}

fn git_bare_dir(url: &str) -> PathBuf {
    cache_root()
        .join("git")
        .join(format!("{}.git", hash_str(url)))
}

fn git_checkout_dir(url: &str, commit: &str) -> PathBuf {
    cache_root()
        .join("checkouts")
        .join(hash_str(url))
        .join(commit)
}

/// A stable 64-bit FNV-1a hash, used for cache directory names.
fn hash_str(s: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in s.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{hash:016x}")
}
