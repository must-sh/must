//! `mustc` — the compiler driver for the Must programming language.
//!
//! Pipeline: read source -> parse (salsa-memoized) -> type-check (diagnostics
//! accumulated via salsa) -> lower to bytecode IR -> emit a native object
//! file with Cranelift. Compilation aborts with exit code 1 if any diagnostic
//! was produced.

use std::{fs::read_to_string, path::PathBuf, process::exit};

use clap::Parser;
use salsa::DatabaseImpl;

use crate::{diagnostic::Diagnostic, input::Source};

mod ast;
mod bytecode;
mod codegen;
mod common;
mod diagnostic;
mod driver;
mod eval;
mod input;
mod lowerer;
mod resolve;
mod tp;

lalrpop_util::lalrpop_mod!(parser);

#[derive(clap::Parser)]
struct Cli {
    /// Source file to compile
    path: String,
    #[arg(long, default_value_t = false)]
    no_color: bool,
}

#[derive(Copy, Debug, Clone, PartialEq, Eq, PartialOrd, Ord, clap::ValueEnum)]
enum Ir {
    Cranelift,
    Bytecode,
}

fn main() {
    let cli = Cli::parse();
    let db = &DatabaseImpl::new();
    let path = cli.path;
    let prog = check_and_compile(db, &path, !cli.no_color);
    let obj = codegen::compile(prog, false);
    let bytes = obj.emit().unwrap();
    let mut obj_path = PathBuf::from(path);
    obj_path.set_extension("o");
    std::fs::write(&obj_path, bytes).unwrap();
}

/// Type-checks the given file and, if that succeeds, lowers it to bytecode.
///
/// Prints all accumulated diagnostics and exits with code 1 if any were
/// produced; otherwise returns the lowered program.
fn check_and_compile(db: &DatabaseImpl, filename: &str, color: bool) -> bytecode::Prog {
    let text = match read_to_string(filename) {
        Ok(text) => text,
        Err(e) => {
            eprintln!("error: could not read '{}': {}", filename, e);
            exit(1);
        }
    };
    let sf = Source::new(db, text, filename.into());
    driver::type_check(db, sf);
    let diags = driver::type_check::accumulated::<Diagnostic>(db, sf);
    for diag in &diags {
        let file_name = diag.source.file_name(db).to_str().unwrap();
        diag.as_ariadne_report(file_name, color)
            .eprint((file_name, ariadne::Source::from(&diag.source.text(db))))
            .unwrap();
    }
    if !diags.is_empty() {
        eprintln!("error: aborting due to {} error(s)", diags.len());
        exit(1);
    }
    driver::compile(db, sf)
}
