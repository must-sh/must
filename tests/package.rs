//! Integration tests for `must.toml` packages and multi-crate compilation.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn temp_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join("package_tests")
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write(path: &Path, text: &str) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, text).unwrap();
}

fn must_bin() -> &'static str {
    env!("CARGO_BIN_EXE_must")
}

fn run_must(args: &[&str], cache: &Path) -> Output {
    Command::new(must_bin())
        .args(args)
        .env("MUST_CACHE_DIR", cache)
        .output()
        .expect("failed to run must")
}

fn build(manifest: &Path, cache: &Path, extra: &[&str]) -> Output {
    let mut args = vec!["build", "--manifest-path", manifest.to_str().unwrap()];
    args.extend_from_slice(extra);
    run_must(&args, cache)
}

fn run(manifest: &Path, cache: &Path, extra: &[&str]) -> Output {
    let mut args = vec!["run", "--manifest-path", manifest.to_str().unwrap()];
    args.extend_from_slice(extra);
    run_must(&args, cache)
}

fn assert_success(output: &Output, what: &str) {
    assert!(
        output.status.success(),
        "{what} failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

fn assert_failure_contains(output: &Output, needle: &str) {
    assert!(
        !output.status.success(),
        "expected failure containing `{needle}`, but command succeeded:\n{}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(needle),
        "expected stderr to contain `{needle}`, got:\n{stderr}"
    );
}

fn write_dep(dir: &Path, name: &str, lib: &str) {
    write(
        &dir.join("must.toml"),
        &format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/lib.must\"\n"
        ),
    );
    write(&dir.join("src/lib.must"), lib);
}

fn write_app(dir: &Path, name: &str, main: &str, deps: &str) {
    write(
        &dir.join("must.toml"),
        &format!(
            "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n[[bin]]\nname = \"{name}\"\npath = \"src/main.must\"\n\n[dependencies]\n{deps}"
        ),
    );
    write(&dir.join("src/main.must"), main);
}

#[test]
fn path_dependency_builds_and_runs() {
    let root = temp_dir("path_dependency");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(
        &dep,
        "dep",
        "pub fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n",
    );
    write_app(
        &app,
        "app",
        "fn main() -> i64 {\n    dep::add(2, 3)\n}\n",
        "dep = { path = \"../dep\" }\n",
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build");
    let binary = app.join("target/must/app");
    assert!(binary.is_file(), "binary was not produced");

    let status = Command::new(&binary).status().unwrap();
    assert_eq!(status.code(), Some(5));

    let output = run(&app.join("must.toml"), &cache, &[]);
    assert_eq!(output.status.code(), Some(5));
}

#[test]
fn cross_crate_modules_and_visibility() {
    let root = temp_dir("cross_crate_modules");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write(
        &dep.join("must.toml"),
        "[package]\nname = \"dep\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/lib.must\"\n",
    );
    write(
        &dep.join("src/lib.must"),
        "pub module util\nmodule hidden\n",
    );
    write(
        &dep.join("src/util.must"),
        "pub fn foo() -> i64 { 7 }\nfn secret() -> i64 { 9 }\n",
    );
    write(&dep.join("src/hidden.must"), "pub fn bar() -> i64 { 11 }\n");
    write_app(
        &app,
        "app",
        "module sub\nfn main() -> i64 {\n    sub::call()\n}\n",
        "dep = { path = \"../dep\" }\n",
    );
    write(
        &app.join("src/sub.must"),
        "pub fn call() -> i64 {\n    dep::util::foo()\n}\n",
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(7));

    // A `pub` item inside a private module is not exported from the crate.
    write(
        &app.join("src/main.must"),
        "fn main() -> i64 {\n    dep::hidden::bar()\n}\n",
    );
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "private");

    // A private item in an exported module is not accessible either.
    write(
        &app.join("src/main.must"),
        "fn main() -> i64 {\n    dep::util::secret()\n}\n",
    );
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "private");
}

#[test]
fn cross_crate_implicit_resolution() {
    let root = temp_dir("cross_crate_implicit");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(
        &dep,
        "dep",
        "pub type typeinfo[T] = .{ size: u64, align: u64 }\n\
         pub static TI_I64: typeinfo[i64] = .{ size = 8, align = 8 }\n\
         pub fn len[T](slice: []T, ~ti: typeinfo[T]) -> u64 {\n\
             (slice.end - slice.start) / ti.size\n\
         }\n",
    );
    write_app(
        &app,
        "app",
        "fn main() -> i64 {\n    let arr = [1, 2, 3] in\n    dep::len(arr[]) as i64\n}\n",
        "dep = { path = \"../dep\" }\n",
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(3));
}

#[test]
fn cross_crate_types_are_nominal() {
    let root = temp_dir("cross_crate_types");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(
        &dep,
        "dep",
        "pub type Point = .{ x: i64, y: i64 }\n\
         pub fn sum(p: Point) -> i64 { p.x + p.y }\n",
    );
    write_app(
        &app,
        "app",
        "fn main() -> i64 {\n    let p = dep::Point .{ x = 3, y = 4 } in\n    dep::sum(p)\n}\n",
        "dep = { path = \"../dep\" }\n",
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(7));

    // A local `Point` is a distinct nominal type from `dep::Point`.
    write(
        &app.join("src/main.must"),
        "type Point = .{ x: i64, y: i64 }\n\
         fn main() -> i64 {\n\
             let p = Point .{ x = 3, y = 4 } in\n\
             dep::sum(p)\n\
         }\n",
    );
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert!(!output.status.success());
}

#[test]
fn cross_crate_statics_and_function_pointers() {
    let root = temp_dir("cross_crate_statics");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(
        &dep,
        "dep",
        "pub static VALUE: i64 = 10\npub fn add(a: i64, b: i64) -> i64 { a + b }\n",
    );
    write_app(
        &app,
        "app",
        "static TOTAL: i64 = dep::VALUE + 5\nfn main() -> i64 {\n    let f = dep::add in\n    TOTAL + f(1, 2)\n}\n",
        "dep = { path = \"../dep\" }\n",
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(18));
}

#[test]
fn lib_only_package_builds_object() {
    let root = temp_dir("lib_only");
    let cache = root.join("cache");
    let lib = root.join("lib");
    write_dep(&lib, "lib", "pub fn answer() -> i64 { 42 }\n");

    let output = build(&lib.join("must.toml"), &cache, &[]);
    assert_success(&output, "build");
    let objects: Vec<_> = fs::read_dir(lib.join("target/must"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("o"))
        .collect();
    assert!(!objects.is_empty(), "no object file was produced");

    let output = run(&lib.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "no binary target");
}

#[test]
fn caching_tracks_dependency_changes() {
    let root = temp_dir("caching");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(&dep, "dep", "pub fn value() -> i64 { 1 }\n");
    write_app(
        &app,
        "app",
        "fn main() -> i64 {\n    dep::value()\n}\n",
        "dep = { path = \"../dep\" }\n",
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "first build");
    let first: Vec<String> = object_names(&app.join("target/must"));

    // Rebuilding without changes reuses the same objects.
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "second build");
    assert_eq!(first, object_names(&app.join("target/must")));

    // Changing the dependency changes both the dependency's and the app's
    // object hashes.
    write(&dep.join("src/lib.must"), "pub fn value() -> i64 { 2 }\n");
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "third build");
    let second = object_names(&app.join("target/must"));
    assert_ne!(first, second);
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(2));
}

fn object_names(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("o"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

fn git_available() -> bool {
    Command::new("git")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn git(dir: &Path, args: &[&str]) {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .expect("failed to run git");
    assert!(
        output.status.success(),
        "git {args:?} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn git_commit_and_tag(dir: &Path, message: &str, tag: &str) {
    git(dir, &["add", "."]);
    git(
        dir,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            message,
        ],
    );
    git(
        dir,
        &[
            "-c",
            "tag.gpgSign=false",
            "-c",
            "tag.forceSignAnnotated=false",
            "tag",
            "-f",
            tag,
        ],
    );
}

#[test]
fn git_dependency_lockfile_and_update() {
    if !git_available() {
        return;
    }
    let root = temp_dir("git_dependency");
    let cache = root.join("cache");
    let repo = root.join("dep");
    let app = root.join("app");
    write_dep(
        &repo,
        "dep",
        "pub fn add(a: i64, b: i64) -> i64 { a + b }\n",
    );
    git(&repo, &["init", "-q"]);
    git_commit_and_tag(&repo, "first", "v0.1.0");

    let url = format!("file://{}", repo.display());
    write_app(
        &app,
        "app",
        "fn main() -> i64 {\n    dep::add(20, 22)\n}\n",
        &format!("dep = {{ git = \"{url}\", tag = \"v0.1.0\" }}\n"),
    );

    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "git build");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(42));

    let lock = fs::read_to_string(app.join("must.lock")).unwrap();
    assert!(lock.contains("name = \"dep\""));
    assert!(lock.contains("tag = \"v0.1.0\""));
    assert!(lock.contains("commit ="));

    // The lockfile makes `--locked` and `--offline` builds work.
    let output = build(&app.join("must.toml"), &cache, &["--locked"]);
    assert_success(&output, "locked build");
    let output = build(&app.join("must.toml"), &cache, &["--offline"]);
    assert_success(&output, "offline build");

    // Moving the tag does not change a locked build...
    write(
        &repo.join("src/lib.must"),
        "pub fn add(a: i64, b: i64) -> i64 { a + b + 100 }\n",
    );
    git_commit_and_tag(&repo, "second", "v0.1.0");
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build after tag move");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(42));

    // ...until `must update` re-resolves the tag.
    let output = run_must(
        &[
            "update",
            "--manifest-path",
            app.join("must.toml").to_str().unwrap(),
        ],
        &cache,
    );
    assert_success(&output, "update");
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "build after update");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(142));
}

#[test]
fn fetch_writes_lockfile_without_building() {
    if !git_available() {
        return;
    }
    let root = temp_dir("fetch_lockfile");
    let cache = root.join("cache");
    let repo = root.join("dep");
    let app = root.join("app");
    write_dep(&repo, "dep", "pub fn f() -> i64 { 1 }\n");
    git(&repo, &["init", "-q"]);
    git_commit_and_tag(&repo, "first", "v0.1.0");
    let url = format!("file://{}", repo.display());
    write_app(
        &app,
        "app",
        "fn main() -> i64 { dep::f() }\n",
        &format!("dep = {{ git = \"{url}\", tag = \"v0.1.0\" }}\n"),
    );

    let output = run_must(
        &[
            "fetch",
            "--manifest-path",
            app.join("must.toml").to_str().unwrap(),
        ],
        &cache,
    );
    assert_success(&output, "fetch");
    assert!(
        app.join("must.lock").is_file(),
        "fetch did not write must.lock"
    );
    assert!(
        !app.join("target/must").exists(),
        "fetch should not build objects"
    );

    let output = build(&app.join("must.toml"), &cache, &["--locked"]);
    assert_success(&output, "locked build after fetch");
}

#[test]
fn git_branch_dependency_updates() {
    if !git_available() {
        return;
    }
    let root = temp_dir("git_branch");
    let cache = root.join("cache");
    let repo = root.join("dep");
    let app = root.join("app");
    write_dep(&repo, "dep", "pub fn f() -> i64 { 3 }\n");
    git(&repo, &["init", "-q"]);
    git(&repo, &["add", "."]);
    git(
        &repo,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "first",
        ],
    );
    git(&repo, &["branch", "-M", "main"]);

    let url = format!("file://{}", repo.display());
    write_app(
        &app,
        "app",
        "fn main() -> i64 { dep::f() }\n",
        &format!("dep = {{ git = \"{url}\", branch = \"main\" }}\n"),
    );
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "branch build");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(3));

    write(&repo.join("src/lib.must"), "pub fn f() -> i64 { 4 }\n");
    git(&repo, &["add", "."]);
    git(
        &repo,
        &[
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-q",
            "-m",
            "second",
        ],
    );
    let output = run_must(
        &[
            "update",
            "--manifest-path",
            app.join("must.toml").to_str().unwrap(),
        ],
        &cache,
    );
    assert_success(&output, "update");
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_success(&output, "branch build after update");
    let status = Command::new(app.join("target/must/app")).status().unwrap();
    assert_eq!(status.code(), Some(4));
}

#[test]
fn dependency_errors() {
    // Dependency key must match the dependency's package name.
    let root = temp_dir("dep_key_mismatch");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(&dep, "other", "pub fn f() -> i64 { 1 }\n");
    write_app(
        &app,
        "app",
        "fn main() -> i64 { dep::f() }\n",
        "dep = { path = \"../dep\" }\n",
    );
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "dependency keys must match");

    // Cyclic dependencies are rejected.
    let root = temp_dir("dep_cycle");
    let cache = root.join("cache");
    let a = root.join("a");
    let b = root.join("b");
    write_dep(&a, "a", "pub fn f() -> i64 { 1 }\n");
    write(
        &a.join("must.toml"),
        "[package]\nname = \"a\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/lib.must\"\n\n[dependencies]\nb = { path = \"../b\" }\n",
    );
    write_dep(&b, "b", "pub fn f() -> i64 { 1 }\n");
    write(
        &b.join("must.toml"),
        "[package]\nname = \"b\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/lib.must\"\n\n[dependencies]\na = { path = \"../a\" }\n",
    );
    let output = build(&a.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "cyclic dependency");

    // A local module cannot share a name with a dependency crate.
    let root = temp_dir("dep_module_collision");
    let cache = root.join("cache");
    let dep = root.join("dep");
    let app = root.join("app");
    write_dep(&dep, "dep", "pub fn f() -> i64 { 1 }\n");
    write_app(
        &app,
        "app",
        "module dep\nfn main() -> i64 { 0 }\n",
        "dep = { path = \"../dep\" }\n",
    );
    write(&app.join("src/dep.must"), "pub fn g() -> i64 { 2 }\n");
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "conflicts with dependency crate");

    // Two different crates with the same name are rejected.
    let root = temp_dir("dep_conflict");
    let cache = root.join("cache");
    let dep1 = root.join("dep1");
    let dep2 = root.join("dep2");
    let app = root.join("app");
    write_dep(&dep1, "dep", "pub fn f() -> i64 { 1 }\n");
    write_dep(&dep2, "dep", "pub fn f() -> i64 { 2 }\n");
    write_app(
        &app,
        "app",
        "fn main() -> i64 { 0 }\n",
        "dep = { path = \"../dep1\" }\n",
    );
    // Add a second dependency with the same package name through a wrapper.
    let wrapper = root.join("wrapper");
    write_dep(&wrapper, "wrapper", "pub fn g() -> i64 { 3 }\n");
    write(
        &wrapper.join("must.toml"),
        "[package]\nname = \"wrapper\"\nversion = \"0.1.0\"\n\n[lib]\npath = \"src/lib.must\"\n\n[dependencies]\ndep = { path = \"../dep2\" }\n",
    );
    write_app(
        &app,
        "app",
        "fn main() -> i64 { 0 }\n",
        "dep = { path = \"../dep1\" }\nwrapper = { path = \"../wrapper\" }\n",
    );
    let output = build(&app.join("must.toml"), &cache, &[]);
    assert_failure_contains(&output, "conflicting versions of crate `dep`");
}
