use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::{env, fs, str};

fn sanitize_output(output: &str) -> String {
    let current_dir = env::current_dir().unwrap();
    let current_dir_str = current_dir.to_string_lossy();

    // Replace absolute workspace path with a fixed placeholder
    output.replace(&*current_dir_str, "[PROJECT_ROOT]")
}

/// Runs the compiler on `path` with `--no-color` plus any extra arguments.
fn run_compiler(binary_path: &str, path: &Path, extra_args: &[&str]) -> Output {
    Command::new(binary_path)
        .arg(path)
        .arg("--no-color")
        .args(extra_args)
        .output()
        .expect("Failed to execute the must binary")
}

/// Creates a fresh scratch directory under Cargo's integration-test temp dir
/// for one test input, so compiled binaries never collide or pollute the
/// source tree.
fn temp_dir(test_name: &str, path: &Path) -> PathBuf {
    let stem = path.file_stem().unwrap().to_string_lossy();
    let parent = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy())
        .unwrap_or_default();
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(test_name)
        .join(format!("{parent}_{stem}"));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Compiles, links, and runs a passing program, returning the combined
/// compiler/binary output for snapshotting.
fn run_ok_case(binary_path: &str, path: &Path, test_name: &str) -> String {
    let compiler_output = run_compiler(binary_path, path, &[]);
    assert!(
        compiler_output.status.success(),
        "compiler failed for {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&compiler_output.stderr)
    );

    let obj_path = path.with_extension("o");
    let dir = temp_dir(test_name, path);
    let exe_path = dir.join("a.out");

    let cc_output = Command::new("cc")
        .arg(&obj_path)
        .arg("-o")
        .arg(&exe_path)
        .output()
        .expect("Failed to execute cc");
    assert!(
        cc_output.status.success(),
        "cc failed for {}: {}",
        path.display(),
        String::from_utf8_lossy(&cc_output.stderr)
    );

    let binary_output = Command::new(&exe_path)
        .output()
        .expect("Failed to execute the compiled binary");

    let _ = fs::remove_file(&obj_path);
    let _ = fs::remove_dir_all(&dir);

    let c_stdout = str::from_utf8(&compiler_output.stdout).unwrap_or("INVALID UTF-8");
    let c_stderr = str::from_utf8(&compiler_output.stderr).unwrap_or("INVALID UTF-8");
    let b_stdout = str::from_utf8(&binary_output.stdout).unwrap_or("INVALID UTF-8");
    let c_exit_code = compiler_output.status.code().unwrap_or(-1);
    let b_exit_code = binary_output.status.code().unwrap_or(-1);

    format!(
        "COMPILER EXIT CODE: {c_exit_code}\n\n--- COMPILER STDOUT ---\n{c_stdout}\n--- COMPILER STDERR ---\n{c_stderr}\n\nBINARY EXIT CODE: {b_exit_code}\n\n--- BINARY STDOUT ---\n{b_stdout}"
    )
}

#[test]
fn test_compiler_cli_output() {
    let binary_path = env!("CARGO_BIN_EXE_mustc");

    insta::glob!("ok/*.must", |path| {
        let compiler_output = run_compiler(binary_path, path, &[]);
        assert!(
            compiler_output.status.success(),
            "compiler failed for {}:\n{}",
            path.display(),
            String::from_utf8_lossy(&compiler_output.stderr)
        );

        let obj_path = path.with_extension("o");
        let dir = temp_dir("compiler_cli_output", path);
        let exe_path = dir.join("a.out");

        let cc_output = Command::new("cc")
            .arg(&obj_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("Failed to execute cc");
        assert!(
            cc_output.status.success(),
            "cc failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&cc_output.stderr)
        );

        let binary_output = Command::new(&exe_path)
            .output()
            .expect("Failed to execute the compiled binary");

        let _ = fs::remove_file(&obj_path);
        let _ = fs::remove_dir_all(&dir);

        let c_stdout = str::from_utf8(&compiler_output.stdout).unwrap_or("INVALID UTF-8");
        let c_stderr = str::from_utf8(&compiler_output.stderr).unwrap_or("INVALID UTF-8");

        let b_stdout = str::from_utf8(&binary_output.stdout).unwrap_or("INVALID UTF-8");

        let c_exit_code = compiler_output.status.code().unwrap_or(-1);
        let b_exit_code = binary_output.status.code().unwrap_or(-1);

        let combined_output = format!(
            "COMPILER EXIT CODE: {c_exit_code}\n
--- COMPILER STDOUT ---\n{c_stdout}\n--- COMPILER STDERR ---\n{c_stderr}\n
BINARY EXIT CODE: {b_exit_code}\n
--- BINARY STDOUT ---\n{b_stdout}"
        );

        insta::assert_snapshot!(sanitize_output(&combined_output));
    });

    insta::glob!("err/*.must", |path| {
        let compiler_output = run_compiler(binary_path, path, &[]);
        let _ = fs::remove_file(path.with_extension("o"));

        let c_stdout = str::from_utf8(&compiler_output.stdout).unwrap_or("INVALID UTF-8");
        let c_stderr = str::from_utf8(&compiler_output.stderr).unwrap_or("INVALID UTF-8");

        let c_exit_code = compiler_output.status.code().unwrap_or(-1);

        let combined_output = format!(
            "COMPILER EXIT CODE: {c_exit_code}\n
--- COMPILER STDOUT ---\n{c_stdout}\n--- COMPILER STDERR ---\n{c_stderr}\n
"
        );

        insta::assert_snapshot!(sanitize_output(&combined_output));
    });
}

#[test]
fn test_modules() {
    let binary_path = env!("CARGO_BIN_EXE_mustc");

    insta::glob!("modules/*/main.must", |path| {
        let combined_output = run_ok_case(binary_path, path, "modules");
        insta::assert_snapshot!(sanitize_output(&combined_output));
    });
}

#[test]
fn test_module_errors() {
    let binary_path = env!("CARGO_BIN_EXE_mustc");

    insta::glob!("modules_err/*/main.must", |path| {
        let compiler_output = run_compiler(binary_path, path, &[]);
        let _ = fs::remove_file(path.with_extension("o"));

        let c_stdout = str::from_utf8(&compiler_output.stdout).unwrap_or("INVALID UTF-8");
        let c_stderr = str::from_utf8(&compiler_output.stderr).unwrap_or("INVALID UTF-8");
        let c_exit_code = compiler_output.status.code().unwrap_or(-1);

        let combined_output = format!(
            "COMPILER EXIT CODE: {c_exit_code}\n\n--- COMPILER STDOUT ---\n{c_stdout}\n--- COMPILER STDERR ---\n{c_stderr}\n"
        );

        insta::assert_snapshot!(sanitize_output(&combined_output));
    });
}

#[test]
fn test_module_ir() {
    let binary_path = env!("CARGO_BIN_EXE_mustc");

    insta::glob!("modules/*/main.must", |path| {
        let compiler_output = run_compiler(binary_path, path, &["--emit-ir", "bytecode"]);

        let c_stdout = str::from_utf8(&compiler_output.stdout).unwrap_or("INVALID UTF-8");
        let c_stderr = str::from_utf8(&compiler_output.stderr).unwrap_or("INVALID UTF-8");
        let c_exit_code = compiler_output.status.code().unwrap_or(-1);

        let combined_output = format!(
            "COMPILER EXIT CODE: {c_exit_code}\n\n--- COMPILER STDOUT ---\n{c_stdout}\n--- COMPILER STDERR ---\n{c_stderr}\n"
        );

        insta::assert_snapshot!(sanitize_output(&combined_output));
    });
}

#[test]
fn test_bytecode_ir() {
    let binary_path = env!("CARGO_BIN_EXE_mustc");

    insta::glob!("ok/*.must", |path| {
        let compiler_output = run_compiler(binary_path, path, &["--emit-ir", "bytecode"]);

        let c_stdout = str::from_utf8(&compiler_output.stdout).unwrap_or("INVALID UTF-8");
        let c_stderr = str::from_utf8(&compiler_output.stderr).unwrap_or("INVALID UTF-8");

        let c_exit_code = compiler_output.status.code().unwrap_or(-1);

        let combined_output = format!(
            "COMPILER EXIT CODE: {c_exit_code}\n
--- COMPILER STDOUT ---\n{c_stdout}\n--- COMPILER STDERR ---\n{c_stderr}\n
"
        );

        insta::assert_snapshot!(sanitize_output(&combined_output));
    });
}
