//! Compiler driver: walks the module tree, type-checks every definition,
//! and lowers the checked program to [`bytecode::Prog`].
//!
//! Modules are discovered and loaded before type checking by
//! [`crate::module::build_loader`]. Each module is type-checked once; the
//! lowerer then walks the same module tree and emits one flat program keyed
//! by symbol name.

use std::collections::HashMap;

use salsa::{Accumulator, Database};

use crate::{
    ast, bytecode,
    diagnostic::Diagnostic,
    eval, input, lowerer,
    module::{DefId, ModuleId, ModuleLoader},
    resolve, tp,
};

/// Type-checks every module reachable from the root.
///
/// Salsa-tracked, so re-running it on an unchanged module tree is free.
#[salsa::tracked]
pub fn type_check(db: &dyn Database, loader: ModuleLoader) {
    for err in loader.errors(db) {
        Diagnostic::error(
            db,
            err.source,
            ast::Span::new(db, err.start_byte, err.end_byte),
            err.message.clone(),
        )
        .accumulate(db);
    }

    for i in 0..loader.module_count(db) {
        let module = ModuleId(i as u32);
        let source = loader.source(db, module);
        let file = input::parse_file(db, source);

        for def in file.defs(db) {
            match def {
                ast::Def::Fn { def, .. } => {
                    // Report duplicate type parameters, mirroring the check
                    // for type definitions.
                    let params = def.params(db);
                    let mut seen: Vec<ast::Ident> = vec![];
                    for p in &params {
                        if seen.contains(p) {
                            Diagnostic::duplicate_type_param(db, def.span(db), *p, source)
                                .accumulate(db);
                        }
                        seen.push(*p);
                    }
                    type_check_func(db, loader, def);
                }
                ast::Def::Type { def, .. } => {
                    // Report duplicate type parameters, then validate the
                    // resolved right-hand side: every named type must resolve
                    // and the chain of definitions must be acyclic.
                    let params = def.params(db);
                    let mut seen: Vec<ast::Ident> = vec![];
                    for p in &params {
                        if seen.contains(p) {
                            Diagnostic::duplicate_type_param(db, def.span(db), *p, source)
                                .accumulate(db);
                        }
                        seen.push(*p);
                    }
                    let resolved = resolve::resolved_type_def_tp(db, loader, def);
                    tp::check_type(
                        db,
                        loader,
                        source,
                        def.span(db),
                        resolved,
                        &mut vec![],
                        &params,
                    );
                }
                ast::Def::Module { .. } => {}
                ast::Def::Static {
                    tp: tp_expr, value, ..
                } => {
                    let resolved = resolve::resolve_type(db, loader, module, tp_expr, &[]);
                    tp::check_type(
                        db,
                        loader,
                        source,
                        value.span(db),
                        resolved,
                        &mut vec![],
                        &[],
                    );
                    type_check_expr(db, loader, module, value, resolved);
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
    loader: ModuleLoader,
    func: ast::FnDef<'db>,
) -> tp::InferenceResult<'db> {
    let source = func.sf(db);
    let module = loader
        .module_for_source(db, source)
        .expect("function's module is loaded");
    let mut env: tp::Env = tp::Env::new(db, loader, module, source);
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
    let sig = resolve::resolved_fn_sig(db, loader, func);
    // Every type parameter the signature forces into a layout-dependent
    // position, reported once each (a parameter used as both an argument
    // and the return type would otherwise be reported twice).
    let mut erased_params: Vec<ast::Ident> = vec![];
    for (index, param) in func.args(db).into_iter().enumerate() {
        let tp = sig.args[index];
        // Validate the resolved signature types; undefined or cyclic ones
        // are reported here rather than crashing layout later.
        tp::check_type(db, loader, source, func.span(db), tp, &mut vec![], &params);
        if let Some(param) = tp::layout_param(db, loader, tp, &params, &mut vec![])
            && !erased_params.contains(&param)
        {
            erased_params.push(param);
        }
        let bindings = env.check_pat(param.pat, tp);
        env.extend(bindings);
        // An unnamed parameter (`_: T` or `~_: T`) binds no name, but it must
        // still be visible to implicit resolution inside the function body.
        if matches!(param.pat.data(db), ast::PatternData::Wildcard) {
            env.bind_unnamed_param(index, tp);
        }
    }
    let ret_tp = sig.ret;
    tp::check_type(
        db,
        loader,
        source,
        func.span(db),
        ret_tp,
        &mut vec![],
        &params,
    );
    if let Some(param) = tp::layout_param(db, loader, ret_tp, &params, &mut vec![])
        && !erased_params.contains(&param)
    {
        erased_params.push(param);
    }
    for param in erased_params {
        Diagnostic::erased_type_param(db, func.span(db), param, source).accumulate(db);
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
    loader: ModuleLoader,
    module: ModuleId,
    expr: ast::ExprId<'db>,
    tp: tp::TypeId<'db>,
) -> tp::InferenceResult<'db> {
    let source = loader.source(db, module);
    let mut env: tp::Env = tp::Env::new(db, loader, module, source);
    env.check_expr(expr, tp, false);
    env.finish()
}

/// Lowers a whole module tree into a [`bytecode::Prog`].
///
/// Must run after [`type_check`] has succeeded; expressions are lowered using
/// the types recorded there. Each module's functions and statics are emitted
/// under their symbol names: root-module items keep their written names,
/// child-module items are `module::name`, and `extern` functions keep their
/// written C names.
pub fn compile(db: &dyn Database, loader: ModuleLoader) -> bytecode::Prog {
    let mut funcs: HashMap<String, bytecode::Func> = HashMap::new();
    let mut externs: HashMap<String, bytecode::FuncSig> = HashMap::new();
    let mut statics = HashMap::new();

    for i in 0..loader.module_count(db) {
        let module = ModuleId(i as u32);
        let source = loader.source(db, module);
        let file = input::parse_file(db, source);
        let is_root = loader.path_ref(db, module).is_empty();

        for def in file.defs(db) {
            match def {
                ast::Def::Fn { def, .. } => {
                    let name = def.name(db);
                    let id = DefId::new(db, loader, module, name);
                    let symbol = if def.is_ext(db) {
                        name.text(db).clone()
                    } else {
                        id.qualified.text(db).clone()
                    };
                    let linkage = if def.is_ext(db) || is_root {
                        bytecode::Linkage::Export
                    } else {
                        bytecode::Linkage::Local
                    };
                    match lowerer::Builder::new(db, loader, def).compile() {
                        lowerer::LoweringResult::Function(mut compiled_func) => {
                            compiled_func.linkage = linkage;
                            funcs.insert(symbol, compiled_func);
                        }
                        lowerer::LoweringResult::Extern(sig) => {
                            externs.insert(symbol, sig);
                        }
                    }
                }
                ast::Def::Type { .. } => (),
                ast::Def::Module { .. } => (),
                ast::Def::Static {
                    name,
                    is_mut,
                    tp,
                    value,
                    ..
                } => {
                    let id = DefId::new(db, loader, module, name);
                    let symbol = id.qualified.text(db).clone();
                    let resolved_tp = resolve::resolve_type(db, loader, module, tp, &[]);
                    let v = eval::eval_expr(db, loader, resolved_tp, value);
                    let align = resolved_tp.layout(db, loader).align();
                    let linkage = if is_root {
                        bytecode::Linkage::Export
                    } else {
                        bytecode::Linkage::Local
                    };
                    statics.insert(
                        symbol,
                        bytecode::Static {
                            value: v,
                            is_mut,
                            align,
                            linkage,
                        },
                    );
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
