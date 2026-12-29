//! Compiler driver: walks the module tree, type-checks every definition,
//! and lowers the checked program to [`bytecode::Prog`].
//!
//! Modules are discovered and loaded before type checking by
//! [`crate::module::build_loader`]. Each module is type-checked once; type
//! checking produces typed HIR ([`crate::hir`]), which the lowerer then walks
//! to emit one flat program keyed by symbol name.

use std::collections::HashMap;

use salsa::{Accumulator, Database};

use crate::{
    ast, bytecode,
    diagnostic::Diagnostic,
    eval, hir, input, lowerer,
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
                ast::Def::Fn { def, is_pub } => {
                    type_check_func(db, loader, def, is_pub);
                }
                ast::Def::Type { def, is_pub } => {
                    type_check_type_def(db, loader, def, is_pub);
                }
                ast::Def::Module { .. } => {}
                ast::Def::Static { def, is_pub } => {
                    type_check_static(db, loader, module, def, is_pub);
                }
            }
        }
    }
}

/// Type-checks a single function definition, producing its typed HIR.
#[salsa::tracked]
pub fn type_check_func<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    func: ast::FnDef<'db>,
    is_pub: bool,
) -> hir::FnDef<'db> {
    let source = func.sf(db);
    let module = loader
        .module_for_source(db, source)
        .expect("function's module is loaded");
    let mut env: tp::Env = tp::Env::new(db, loader, module, source);
    let params = func.params(db);
    // Report duplicate type parameters, mirroring the check for type
    // definitions.
    let mut seen: Vec<ast::Ident> = vec![];
    for p in &params {
        if seen.contains(p) {
            Diagnostic::duplicate_type_param(db, func.span(db), *p, source).accumulate(db);
        }
        seen.push(*p);
    }
    // Generic functions are type-erased: compiled once, with no
    // per-instantiation code generation. Two consequences, both checked
    // here: the signature's type parameters are in scope (source-level
    // names validate against them), and no type parameter may appear in a
    // position whose layout depends on it — the machine signature has to
    // be the same for every instantiation. The body is checked once with
    // the parameters opaque; `Env`'s erasure gate rejects materializing
    // values whose layout depends on one.
    env.set_type_params(params.clone());
    let resolve::ResolvedFnSig {
        sig,
        param_types,
        ret_type,
    } = resolve::resolved_fn_sig_hir(db, loader, func);
    // Every type parameter the signature forces into a layout-dependent
    // position, reported once each (a parameter used as both an argument
    // and the return type would otherwise be reported twice).
    let mut erased_params: Vec<ast::Ident> = vec![];
    let mut hir_params = Vec::with_capacity(func.args(db).len());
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
        let (pat, bindings) = env.check_pat(param.pat, tp);
        env.extend(bindings);
        // An unnamed parameter (`_: T` or `~_: T`) binds no name, but it must
        // still be visible to implicit resolution inside the function body.
        if matches!(param.pat.data(db), ast::PatternData::Wildcard) {
            env.bind_unnamed_param(index, tp);
        }
        hir_params.push(hir::Param {
            pat,
            implicit: param.implicit,
        });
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
    let body = match func.body(db) {
        Some(body) => Some(env.infer_expr(body, Some(ret_tp)).expr),
        None => {
            assert!(func.is_ext(db));
            None
        }
    };
    let hir_fn = hir::FnDef {
        name: func.name(db),
        is_ext: func.is_ext(db),
        is_pub,
        type_params: params,
        params: hir_params,
        param_types,
        ret: ret_tp,
        ret_type,
        body,
        span: func.span(db),
    };
    env.finish_fn(hir_fn)
}

/// Type-checks a `type` definition, producing its typed HIR.
#[salsa::tracked]
pub fn type_check_type_def<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    def: ast::TypeDef<'db>,
    is_pub: bool,
) -> hir::TypeDef<'db> {
    let source = def.sf(db);
    let params = def.params(db);
    // Report duplicate type parameters, then validate the resolved
    // right-hand side: every named type must resolve and the chain of
    // definitions must be acyclic.
    let mut seen: Vec<ast::Ident> = vec![];
    for p in &params {
        if seen.contains(p) {
            Diagnostic::duplicate_type_param(db, def.span(db), *p, source).accumulate(db);
        }
        seen.push(*p);
    }
    let rhs = resolve::resolved_type_def_hir(db, loader, def);
    let resolved = rhs.tp;
    tp::check_type(
        db,
        loader,
        source,
        def.span(db),
        resolved,
        &mut vec![],
        &params,
    );
    hir::TypeDef {
        name: def.name(db),
        params,
        tp: resolved,
        rhs,
        is_pub,
        span: def.span(db),
    }
}

/// Type-checks a `static` definition, producing its typed HIR.
#[salsa::tracked]
pub fn type_check_static<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
    def: ast::StaticDef<'db>,
    is_pub: bool,
) -> hir::StaticDef<'db> {
    let source = def.sf(db);
    let name = def.name(db);
    let is_mut = def.is_mut(db);
    let tp_expr = def.tp(db);
    let value = def.value(db);
    let span = def.span(db);
    let tp_expr = resolve::resolve_type_expr(db, loader, module, tp_expr, &[]);
    let resolved = tp_expr.tp;
    tp::check_type(
        db,
        loader,
        source,
        value.span(db),
        resolved,
        &mut vec![],
        &[],
    );
    let mut env: tp::Env = tp::Env::new(db, loader, module, source);
    let checked = env.infer_expr(value, Some(resolved));
    let value = env.finish_expr(checked.expr);
    hir::StaticDef {
        name,
        is_mut,
        is_pub,
        tp: resolved,
        tp_expr,
        value,
        span,
    }
}

/// Type-checks every top-level item of `module`, returning them in source
/// order. This is the HIR view of a module used by tooling (hover, symbols,
/// completion, inlay hints).
#[salsa::tracked(returns(ref))]
pub fn module_items<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    module: ModuleId,
) -> Vec<hir::Item<'db>> {
    let source = loader.source(db, module);
    let file = input::parse_file(db, source);
    let mut items = Vec::new();
    for def in file.defs(db) {
        match def {
            ast::Def::Fn { def, is_pub } => {
                items.push(hir::Item::Fn(
                    type_check_func(db, loader, def, is_pub).clone(),
                ));
            }
            ast::Def::Static { def, is_pub } => {
                items.push(hir::Item::Static(
                    type_check_static(db, loader, module, def, is_pub).clone(),
                ));
            }
            ast::Def::Type { def, is_pub } => {
                items.push(hir::Item::Type(
                    type_check_type_def(db, loader, def, is_pub).clone(),
                ));
            }
            ast::Def::Module { name, is_pub, span } => {
                items.push(hir::Item::Module { name, is_pub, span });
            }
        }
    }
    items
}

/// The type-checked item named by `id`, if it exists.
pub fn item_by_id<'db>(
    db: &'db dyn Database,
    loader: ModuleLoader,
    id: DefId<'db>,
) -> Option<hir::Item<'db>> {
    module_items(db, loader, id.module)
        .iter()
        .find(|item| item.name() == id.name)
        .cloned()
}

/// Lowers a whole module tree into a [`bytecode::Prog`].
///
/// Must run after [`type_check`] has succeeded; expressions are lowered from
/// the typed HIR produced there. Each module's functions and statics are
/// emitted under their symbol names: root-module items keep their written
/// names, child-module items are `module::name`, and `extern` functions keep
/// their written C names.
pub fn compile(db: &dyn Database, loader: ModuleLoader) -> bytecode::Prog {
    let mut funcs: HashMap<String, bytecode::Func> = HashMap::new();
    let mut externs: HashMap<String, bytecode::FuncSig> = HashMap::new();
    let mut statics = HashMap::new();
    let mut lowerer = lowerer::Builder::new(db, loader);

    for i in 0..loader.module_count(db) {
        let module = ModuleId(i as u32);
        let source = loader.source(db, module);
        let file = input::parse_file(db, source);
        let is_root = loader.path_ref(db, module).is_empty();

        for def in file.defs(db) {
            match def {
                ast::Def::Fn { def, is_pub } => {
                    let hir_fn = type_check_func(db, loader, def, is_pub);
                    let name = hir_fn.name;
                    let id = DefId::new(db, loader, module, name);
                    let symbol = if hir_fn.is_ext {
                        name.text(db).clone()
                    } else {
                        id.qualified.text(db).clone()
                    };
                    let linkage = if hir_fn.is_ext || is_root {
                        bytecode::Linkage::Export
                    } else {
                        bytecode::Linkage::Local
                    };
                    match lowerer.compile(hir_fn) {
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
                ast::Def::Static { def, is_pub } => {
                    let hir_static = type_check_static(db, loader, module, def, is_pub);
                    let id = DefId::new(db, loader, module, hir_static.name);
                    let symbol = id.qualified.text(db).clone();
                    let v = eval::eval_expr(db, loader, hir_static.tp, &hir_static.value);
                    let align = hir_static.tp.layout(db, loader).align();
                    let linkage = if is_root {
                        bytecode::Linkage::Export
                    } else {
                        bytecode::Linkage::Local
                    };
                    statics.insert(
                        symbol,
                        bytecode::Static {
                            value: v,
                            is_mut: hir_static.is_mut,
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
