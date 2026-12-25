//! Compiler driver: walks the parsed module tree, type-checks every
//! definition, and lowers the checked program to [`bytecode::Prog`].
//!
//! Imports are followed depth-first: [`type_check`] recurses into imported
//! files, and [`compile`] flattens all modules' definitions into one program
//! (function names are global).

use std::{collections::HashMap, fs::read_to_string};

use salsa::{Accumulator, Database};

use crate::{
    ast, bytecode,
    diagnostic::Diagnostic,
    eval,
    input::{self, Source},
    lowerer, resolve, tp,
};

/// Type-checks a source file and everything it imports.
///
/// Salsa-tracked, so re-running it on an unchanged module tree is free.
#[salsa::tracked]
pub fn type_check(db: &dyn Database, sf: input::Source) {
    let mut sources = vec![sf];
    while let Some(sf) = sources.pop() {
        let ast = input::parse_file(db, sf);

        for def in ast.defs(db) {
            match def {
                ast::Def::Fn(func) => {
                    // Report duplicate type parameters, mirroring the check
                    // for type definitions.
                    let params = func.params(db);
                    let mut seen: Vec<ast::Ident> = vec![];
                    for p in &params {
                        if seen.contains(p) {
                            Diagnostic::duplicate_type_param(db, func.span(db), *p, sf)
                                .accumulate(db);
                        }
                        seen.push(*p);
                    }
                    type_check_func(db, func);
                }
                ast::Def::Type(tp_def) => {
                    // Report duplicate type parameters, then validate the
                    // right-hand side: every named type in it must resolve
                    // (or be one of the definition's own type parameters),
                    // and the chain of definitions must be acyclic.
                    let params = tp_def.params(db);
                    let mut seen: Vec<ast::Ident> = vec![];
                    for p in &params {
                        if seen.contains(p) {
                            Diagnostic::duplicate_type_param(db, tp_def.span(db), *p, sf)
                                .accumulate(db);
                        }
                        seen.push(*p);
                    }
                    tp::check_type(db, sf, tp_def.span(db), tp_def.tp(db), &mut vec![], &params);
                }
                ast::Def::Import(name) => match get_child_sf(db, sf, name) {
                    Ok(child) => {
                        type_check(db, child);
                    }
                    Err(e) => {
                        unreadable_import_error(db, sf, &name, &e).accumulate(db);
                    }
                },
                ast::Def::Static { tp, value, .. } => {
                    tp::check_type(db, sf, value.span(db), tp, &mut vec![], &[]);
                    type_check_expr(db, sf, value, tp);
                }
            }
        }
    }
}

/// Type-checks a single function body against its signature and returns the
/// inferred types of all its expressions.
#[salsa::tracked]
pub fn type_check_func<'db>(
    db: &'db dyn Database,
    func: ast::FnDef<'db>,
) -> tp::InferenceResult<'db> {
    let mut env: tp::Env = tp::Env::new(db, func.sf(db));
    // Generic functions are type-erased: compiled once, with no
    // per-instantiation code generation. Two consequences, both checked
    // here: the signature's type parameters are in scope (source-level
    // names validate against them), and no type parameter may appear in a
    // position whose layout depends on it — the machine signature has to
    // be the same for every instantiation. The body is checked once with
    // the parameters opaque; `Env`'s erasure gate rejects materializing
    // values whose layout depends on one.
    let params = func.params(db);
    env.set_type_params(params.clone());
    // Every type parameter the signature forces into a layout-dependent
    // position, reported once each (a parameter used as both an argument
    // and the return type would otherwise be reported twice).
    let mut erased_params: Vec<ast::Ident> = vec![];
    let mut seen_implicit = false;
    let mut reported_implicit_order = false;
    for param in func.args(db) {
        let tp = param.tp;
        // Validate source-level type names in the signature; undefined or
        // cyclic ones are reported here rather than crashing layout later.
        tp::check_type(db, func.sf(db), func.span(db), tp, &mut vec![], &params);
        if let Some(param) = tp::layout_param(db, func.sf(db), tp, &params, &mut vec![])
            && !erased_params.contains(&param)
        {
            erased_params.push(param);
        }
        // Implicit parameters must come after all non-implicit parameters
        // (issue #45).
        if param.implicit {
            seen_implicit = true;
        } else if seen_implicit && !reported_implicit_order {
            Diagnostic::implicit_param_not_last(db, param.pat.span(db), func.sf(db)).accumulate(db);
            reported_implicit_order = true;
        }
        // An implicit parameter is resolved by type when omitted, so it must
        // be a simple variable binding (or `_` for an unnamed one).
        if param.implicit
            && !matches!(
                param.pat.data(db),
                ast::PatternData::Var(_, _) | ast::PatternData::Wildcard
            )
        {
            Diagnostic::implicit_param_pattern(db, param.pat.span(db), func.sf(db)).accumulate(db);
        }
        let bindings = env.check_pat(param.pat, tp);
        env.extend(bindings);
    }
    let ret_tp = resolve::parse_fn_signature(db, func).ret;
    tp::check_type(db, func.sf(db), func.span(db), ret_tp, &mut vec![], &params);
    if let Some(param) = tp::layout_param(db, func.sf(db), ret_tp, &params, &mut vec![])
        && !erased_params.contains(&param)
    {
        erased_params.push(param);
    }
    for param in erased_params {
        Diagnostic::erased_type_param(db, func.span(db), param, func.sf(db)).accumulate(db);
    }
    match func.body(db) {
        Some(body) => {
            env.check_expr(body, ret_tp, false);
        }
        None => assert!(func.is_ext(db)),
    }
    env.finish()
}

/// Type-checks a standalone expression (e.g. a `static` initializer)
/// against an expected type.
#[salsa::tracked]
pub fn type_check_expr<'db>(
    db: &'db dyn Database,
    sf: Source,
    expr: ast::ExprId<'db>,
    tp: tp::TypeId<'db>,
) -> tp::InferenceResult<'db> {
    let mut env: tp::Env = tp::Env::new(db, sf);
    env.check_expr(expr, tp, false);
    env.finish()
}

/// Lowers a whole module tree into a [`bytecode::Prog`].
///
/// Must run after [`type_check`] has succeeded; expressions are lowered using
/// the types recorded there. Definitions from imported modules are merged
/// into the same flat namespace.
pub fn compile(db: &dyn Database, sf: input::Source) -> bytecode::Prog {
    let mut funcs: HashMap<String, bytecode::Func> = HashMap::new();
    let mut externs: HashMap<String, bytecode::FuncSig> = HashMap::new();
    let mut statics = HashMap::new();

    let mut sources = vec![sf];

    while let Some(sf) = sources.pop() {
        let ast = input::parse_file(db, sf);
        for def in ast.defs(db) {
            match def {
                ast::Def::Fn(func) => match lowerer::Builder::new(db, func).compile() {
                    lowerer::LoweringResult::Function(compiled_func) => {
                        let name = func.name(db).text(db).clone();
                        funcs.insert(name, compiled_func);
                    }
                    lowerer::LoweringResult::Extern(sig) => {
                        let name = func.name(db).text(db).clone();
                        externs.insert(name, sig);
                    }
                },
                ast::Def::Type(_) => (),
                ast::Def::Import(ident) => {
                    // An unreadable import would have been reported by
                    // `type_check`, which always runs before lowering; just
                    // skip it here.
                    if let Ok(child) = get_child_sf(db, sf, ident) {
                        sources.push(child);
                    }
                }
                ast::Def::Static {
                    name,
                    is_mut,
                    tp: _,
                    value,
                } => {
                    let v = eval::eval_expr(db, value);
                    let name = name.text(db).clone();
                    statics.insert(name, (v, is_mut));
                }
            }
        }
    }

    bytecode::Prog {
        funcs,
        externs,
        statics,
    }
}

/// Resolves an `import` declaration to the child source file it names,
/// relative to the importing file's directory.
///
/// Returns [`Err`] if the file cannot be read; callers report the error via
/// [`unreadable_import_error`].
pub fn get_child_sf(
    db: &(dyn Database + 'static),
    sf: input::Source,
    name: ast::StrLit<'_>,
) -> Result<input::Source, std::io::Error> {
    let mut path = sf.file_name(db).clone();
    path.pop();
    path.push(name.text(db).clone());
    let text = read_to_string(&path)?;

    Ok(input::Source::new(db, text, path))
}

/// Builds the diagnostic reported when an imported file cannot be read.
///
/// Import declarations carry no span of their own, so the error is pointed at
/// the start of the importing file.
pub(crate) fn unreadable_import_error(
    db: &dyn Database,
    sf: input::Source,
    name: &ast::StrLit<'_>,
    err: &std::io::Error,
) -> Diagnostic {
    Diagnostic::error(
        db,
        sf,
        ast::Span::new(db, 0, 0),
        format!("couldn't read imported file `{}`: {err}", name.text(db)),
    )
}
