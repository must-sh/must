//! `must` — the command-line driver for the Must programming language.
//!
//! The compiler pipeline lives in the `must` library crate; this binary is a
//! thin CLI over it. Compilation aborts with exit code 1 if any diagnostic
//! was produced.

use std::{
    collections::HashMap,
    fs::read_to_string,
    path::{Path, PathBuf},
    process::{Command as ProcessCommand, exit},
};

use clap::Parser;
use salsa::DatabaseImpl;

use must::{
    codegen,
    diagnostic::Diagnostic,
    driver,
    manifest::{self, MANIFEST_FILE},
    module::{self, CrateId, ModuleLoader},
    package::{self, PackageGraph, ResolveOptions},
};

#[derive(clap::Parser)]
#[command(name = "must", version, about = "The Must programming language CLI")]
struct Cli {
    /// Disable colored diagnostics
    #[arg(long, global = true, default_value_t = false)]
    no_color: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Type-check a source file without emitting code
    Check {
        /// Source file to check
        path: String,
    },
    /// Compile a source file to an object file
    Compile {
        /// Source file to compile
        path: String,
        /// Print the selected intermediate representation to stdout and exit
        /// without emitting an object file
        #[arg(long, value_enum)]
        emit_ir: Option<Ir>,
    },
    /// Build a package from its `must.toml` manifest
    Build {
        /// Path to `must.toml` (or the package directory); defaults to the
        /// nearest manifest in the current directory or its parents
        #[arg(long)]
        manifest_path: Option<String>,
        /// Fail if `must.lock` is missing or out of date
        #[arg(long)]
        locked: bool,
        /// Use only cached git dependencies; never run `git fetch`
        #[arg(long)]
        offline: bool,
        /// Build the named binary target
        #[arg(long)]
        bin: Option<String>,
    },
    /// Build and run a package binary
    Run {
        /// Path to `must.toml` (or the package directory); defaults to the
        /// nearest manifest in the current directory or its parents
        #[arg(long)]
        manifest_path: Option<String>,
        /// Fail if `must.lock` is missing or out of date
        #[arg(long)]
        locked: bool,
        /// Use only cached git dependencies; never run `git fetch`
        #[arg(long)]
        offline: bool,
        /// Run the named binary target
        #[arg(long)]
        bin: Option<String>,
        /// Arguments passed to the program
        #[arg(last = true)]
        args: Vec<String>,
    },
    /// Fetch git dependencies and update `must.lock`
    Fetch {
        /// Path to `must.toml` (or the package directory)
        #[arg(long)]
        manifest_path: Option<String>,
        /// Fail if `must.lock` is missing or out of date
        #[arg(long)]
        locked: bool,
        /// Use only cached git dependencies; never run `git fetch`
        #[arg(long)]
        offline: bool,
    },
    /// Re-resolve git dependencies and update `must.lock`
    Update {
        /// Path to `must.toml` (or the package directory)
        #[arg(long)]
        manifest_path: Option<String>,
    },
    /// Start the language server on stdin/stdout
    Lsp,
}

#[derive(Copy, Debug, Clone, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum)]
enum Ir {
    Cranelift,
    Bytecode,
}

fn main() {
    let cli = Cli::parse();
    let mut db = DatabaseImpl::new();
    let color = !cli.no_color;

    match cli.command {
        Command::Check { path } => {
            let loader = load(&mut db, &path);
            let diags = check(&db, loader);
            if report(&db, &diags, color) {
                exit(1);
            }
        }
        Command::Compile { path, emit_ir } => {
            let loader = load(&mut db, &path);
            let diags = check(&db, loader);
            if report(&db, &diags, color) {
                exit(1);
            }
            let prog = match driver::compile(&db, loader) {
                Ok(prog) => prog,
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            };
            match emit_ir {
                Some(Ir::Bytecode) => print!("{prog}"),
                Some(Ir::Cranelift) => {
                    let _ = codegen::compile(prog, true);
                }
                None => {
                    let obj = codegen::compile(prog, false);
                    let bytes = obj.emit().unwrap();
                    let mut obj_path = PathBuf::from(&path);
                    obj_path.set_extension("o");
                    std::fs::write(&obj_path, bytes).unwrap();
                }
            }
        }
        Command::Build {
            manifest_path,
            locked,
            offline,
            bin,
        } => {
            let manifest = match resolve_manifest(manifest_path.as_deref()) {
                Ok(path) => path,
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            };
            let opts = ResolveOptions {
                locked,
                offline,
                update: false,
            };
            let (loader, graph) = match resolve_and_check(&mut db, &manifest, &opts, color) {
                Ok(pair) => pair,
                Err(()) => exit(1),
            };
            match build_package(&db, loader, &graph, bin.as_deref()) {
                Ok(result) => {
                    if let Some(binary) = &result.binary {
                        println!("Built {}", binary.display());
                    } else if let Some(object) = result.objects.first() {
                        println!("Built {}", object.display());
                    }
                }
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            }
        }
        Command::Run {
            manifest_path,
            locked,
            offline,
            bin,
            args,
        } => {
            let manifest = match resolve_manifest(manifest_path.as_deref()) {
                Ok(path) => path,
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            };
            let opts = ResolveOptions {
                locked,
                offline,
                update: false,
            };
            let (loader, graph) = match resolve_and_check(&mut db, &manifest, &opts, color) {
                Ok(pair) => pair,
                Err(()) => exit(1),
            };
            let result = match build_package(&db, loader, &graph, bin.as_deref()) {
                Ok(result) => result,
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            };
            let Some(binary) = result.binary else {
                eprintln!("error: package has no binary target to run");
                exit(1);
            };
            let status = match ProcessCommand::new(&binary).args(&args).status() {
                Ok(status) => status,
                Err(err) => {
                    eprintln!("error: couldn't run `{}`: {err}", binary.display());
                    exit(1);
                }
            };
            exit(status.code().unwrap_or(1));
        }
        Command::Fetch {
            manifest_path,
            locked,
            offline,
        } => {
            let manifest = match resolve_manifest(manifest_path.as_deref()) {
                Ok(path) => path,
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            };
            let opts = ResolveOptions {
                locked,
                offline,
                update: false,
            };
            if let Err(err) = package::resolve_package(&mut db, &manifest, &opts) {
                eprintln!("error: {err}");
                exit(1);
            }
        }
        Command::Update { manifest_path } => {
            let manifest = match resolve_manifest(manifest_path.as_deref()) {
                Ok(path) => path,
                Err(err) => {
                    eprintln!("error: {err}");
                    exit(1);
                }
            };
            let opts = ResolveOptions {
                locked: false,
                offline: false,
                update: true,
            };
            if let Err(err) = package::resolve_package(&mut db, &manifest, &opts) {
                eprintln!("error: {err}");
                exit(1);
            }
        }
        Command::Lsp => {
            if let Err(e) = must::lsp::run() {
                eprintln!("error: language server failed: {e}");
                exit(1);
            }
        }
    }
}

/// Reads `filename` and builds the module loader for its crate.
fn load(db: &mut DatabaseImpl, filename: &str) -> ModuleLoader {
    let text = match read_to_string(filename) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("error: could not read '{}': {}", filename, e);
            exit(1);
        }
    };
    module::build_loader(db, Path::new(filename), text)
}

/// Type-checks the loaded crate and returns all accumulated diagnostics.
fn check(db: &DatabaseImpl, loader: ModuleLoader) -> Vec<&Diagnostic> {
    driver::type_check(db, loader);
    driver::type_check::accumulated::<Diagnostic>(db, loader)
}

/// Prints all diagnostics and returns whether any were produced.
fn report(db: &DatabaseImpl, diags: &[&Diagnostic], color: bool) -> bool {
    for diag in diags {
        let file_name = diag.source.file_name(db).to_str().unwrap();
        diag.as_ariadne_report(file_name, color)
            .eprint((file_name, ariadne::Source::from(&diag.source.text(db))))
            .unwrap();
    }
    if !diags.is_empty() {
        eprintln!("error: aborting due to {} error(s)", diags.len());
        return true;
    }
    false
}

/// Resolves the manifest path from an optional `--manifest-path` argument.
fn resolve_manifest(arg: Option<&str>) -> Result<PathBuf, String> {
    if let Some(arg) = arg {
        let path = PathBuf::from(arg);
        if path.is_dir() {
            let manifest = path.join(MANIFEST_FILE);
            if manifest.is_file() {
                return Ok(manifest);
            }
            return Err(format!("no `{MANIFEST_FILE}` in `{}`", path.display()));
        }
        if path.is_file() {
            return Ok(path);
        }
        return Err(format!("`{}` does not exist", path.display()));
    }
    let cwd = std::env::current_dir()
        .map_err(|e| format!("couldn't determine the current directory: {e}"))?;
    manifest::find_manifest(&cwd)
        .ok_or_else(|| format!("could not find `{MANIFEST_FILE}` in this directory or any parent"))
}

/// Resolves the package, type-checks every crate, and reports diagnostics.
fn resolve_and_check(
    db: &mut DatabaseImpl,
    manifest: &Path,
    opts: &ResolveOptions,
    color: bool,
) -> Result<(ModuleLoader, PackageGraph), ()> {
    let (loader, graph) = match package::resolve_package(db, manifest, opts) {
        Ok(pair) => pair,
        Err(err) => {
            eprintln!("error: {err}");
            return Err(());
        }
    };
    let diags = check(db, loader);
    if report(db, &diags, color) {
        return Err(());
    }
    Ok((loader, graph))
}

/// The output of a package build.
struct BuildResult {
    /// The linked binary, if the root package is a binary.
    binary: Option<PathBuf>,
    /// The object files produced or reused for every crate.
    objects: Vec<PathBuf>,
}

/// Compiles every crate in the graph to an object file (reusing cached
/// objects when the crate's sources and dependencies are unchanged) and links
/// the root binary, if any.
fn build_package(
    db: &DatabaseImpl,
    loader: ModuleLoader,
    graph: &PackageGraph,
    bin: Option<&str>,
) -> Result<BuildResult, String> {
    let root = graph.root_info();
    if let Some(bin) = bin {
        if root.target.kind != manifest::TargetKind::Bin {
            return Err(format!(
                "package `{}` has no binary target `{bin}`",
                root.name
            ));
        }
        if root.target.name != bin {
            return Err(format!(
                "package `{}` has no binary target `{bin}` (found `{}`)",
                root.name, root.target.name
            ));
        }
    }

    let target_dir = root.dir.join("target").join("must");
    std::fs::create_dir_all(&target_dir)
        .map_err(|e| format!("couldn't create `{}`: {e}", target_dir.display()))?;

    let mut hashes: HashMap<CrateId, String> = HashMap::new();
    let mut objects: Vec<PathBuf> = vec![];
    let mut object_by_crate: HashMap<CrateId, PathBuf> = HashMap::new();

    for i in 0..graph.crates.len() {
        let crate_id = CrateId(i as u32);
        let info = graph.crate_info(crate_id);
        let hash = crate_hash(db, loader, graph, crate_id, &mut hashes);
        let obj_path = target_dir.join(format!("{}-{hash}.o", info.name));
        prune_objects(&target_dir, &info.name, &obj_path);
        if !obj_path.exists() {
            let prog = driver::compile_crate(db, loader, crate_id)?;
            let obj = codegen::compile(prog, false);
            let bytes = obj
                .emit()
                .map_err(|e| format!("couldn't emit object for `{}`: {e}", info.name))?;
            std::fs::write(&obj_path, bytes)
                .map_err(|e| format!("couldn't write `{}`: {e}", obj_path.display()))?;
        }
        objects.push(obj_path.clone());
        object_by_crate.insert(crate_id, obj_path);
    }

    let binary = if root.target.kind == manifest::TargetKind::Bin {
        let bin_path = target_dir.join(&root.target.name);
        let cc = std::env::var("MUST_CC").unwrap_or_else(|_| "cc".to_string());
        let mut cmd = ProcessCommand::new(&cc);
        cmd.arg(object_by_crate.get(&graph.root).expect("root object"));
        for i in 1..graph.crates.len() {
            let id = CrateId(i as u32);
            if let Some(obj) = object_by_crate.get(&id) {
                cmd.arg(obj);
            }
        }
        cmd.arg("-o").arg(&bin_path);
        let output = cmd
            .output()
            .map_err(|e| format!("failed to run linker `{cc}`: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "linking failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        Some(bin_path)
    } else {
        None
    };

    Ok(BuildResult { binary, objects })
}

/// Removes stale cached objects for `crate_name`, keeping `keep`.
fn prune_objects(target_dir: &Path, crate_name: &str, keep: &Path) {
    let prefix = format!("{crate_name}-");
    let Ok(entries) = std::fs::read_dir(target_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == keep {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with(&prefix) && name.ends_with(".o") {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Computes a content hash for a crate: its manifest, every module source,
/// the compiler version, and the hashes of its dependencies.
fn crate_hash(
    db: &DatabaseImpl,
    loader: ModuleLoader,
    graph: &PackageGraph,
    crate_id: CrateId,
    memo: &mut HashMap<CrateId, String>,
) -> String {
    if let Some(hash) = memo.get(&crate_id) {
        return hash.clone();
    }
    let info = graph.crate_info(crate_id);
    let mut hash: u64 = 0xcbf29ce484222325;
    fnv_update(&mut hash, env!("CARGO_PKG_VERSION").as_bytes());
    // Invalidate cached objects whenever the compiler binary itself changes
    // (e.g. during development without a version bump).
    if let Ok(exe) = std::env::current_exe()
        && let Ok(meta) = std::fs::metadata(&exe)
    {
        fnv_update(&mut hash, &meta.len().to_le_bytes());
        if let Ok(modified) = meta.modified()
            && let Ok(duration) = modified.duration_since(std::time::UNIX_EPOCH)
        {
            fnv_update(&mut hash, &duration.as_nanos().to_le_bytes());
        }
    }
    fnv_update(&mut hash, info.name.as_bytes());
    fnv_update(&mut hash, info.version.as_bytes());
    if let Ok(manifest) = std::fs::read(&info.manifest_path) {
        fnv_update(&mut hash, &manifest);
    }
    let mut files: Vec<(PathBuf, String)> = vec![];
    for i in 0..loader.module_count(db) {
        let module = module::ModuleId(i as u32);
        if loader.crate_of(db, module) != crate_id {
            continue;
        }
        let file = loader.file(db, module);
        let text = loader.source(db, module).text(db).clone();
        files.push((file, text));
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    for (file, text) in files {
        fnv_update(&mut hash, file.to_string_lossy().as_bytes());
        fnv_update(&mut hash, text.as_bytes());
    }
    let mut deps: Vec<(String, String)> = info
        .deps
        .iter()
        .map(|dep| {
            let dep_hash = crate_hash(db, loader, graph, *dep, memo);
            (graph.crate_info(*dep).name.clone(), dep_hash)
        })
        .collect();
    deps.sort();
    for (name, dep_hash) in deps {
        fnv_update(&mut hash, name.as_bytes());
        fnv_update(&mut hash, dep_hash.as_bytes());
    }
    let result = format!("{hash:016x}");
    memo.insert(crate_id, result.clone());
    result
}

fn fnv_update(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        *hash ^= u64::from(*byte);
        *hash = hash.wrapping_mul(0x100000001b3);
    }
}
