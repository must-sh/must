//! `must` — the command-line driver for the Must programming language.
//!
//! The compiler pipeline lives in the `must` library crate; this binary is a
//! thin CLI over it. Compilation aborts with exit code 1 if any diagnostic
//! was produced.

use std::{
    fs::read_to_string,
    path::{Path, PathBuf},
    process::exit,
};

use clap::Parser;
use salsa::DatabaseImpl;

use must::{
    codegen,
    diagnostic::Diagnostic,
    driver,
    module::{self, ModuleLoader},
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
