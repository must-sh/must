//! Name resolution: collects the top-level items (functions, type
//! definitions, statics) visible in a source file, including those pulled in
//! by `import`.
//!
//! Results are salsa-tracked per file, so repeated lookups during type
//! checking and lowering are memoized.

use crate::{
    ast::{self, FnDef, Ident},
    driver::{get_child_sf, unreadable_import_error},
    input::{self, Source},
    tp::{FnSig, TypeData, TypeId},
};
use salsa::{Accumulator, Database};
use std::collections::HashMap;

/// All top-level items visible in one file, keyed by name.
#[derive(Debug, PartialEq, Clone, salsa::SalsaValue)]
pub struct ModuleDefs<'db> {
    pub items: HashMap<Ident<'db>, Item<'db>>,
}

/// Computes the parameter and return types of a function definition.
/// A missing return type means the unit type `()`.
#[salsa::tracked]
pub fn parse_fn_signature<'db>(db: &'db dyn Database, func: FnDef<'db>) -> FnSig<'db> {
    let params = func.args(db);
    let args = params.iter().map(|(_, tp)| *tp).collect();
    let implicit = params
        .iter()
        .map(|(pat, _)| matches!(pat.data(db), ast::PatternData::Implicit(_)))
        .collect();
    let ret = if let Some(tp) = func.ret(db) {
        tp
    } else {
        TypeId::new(db, TypeData::Tuple(vec![]))
    };
    FnSig {
        args,
        params: func.params(db),
        implicit,
        ret,
    }
}

/// Collects the items defined (or imported) in one file. Imported items are
/// merged in; later definitions shadow earlier ones with the same name.
#[salsa::tracked]
pub(crate) fn get_defs<'db>(db: &'db dyn Database, sf: Source) -> ModuleDefs<'db> {
    let mut items = HashMap::new();

    let file = input::parse_file(db, sf);

    for def in file.defs(db) {
        match def {
            ast::Def::Fn(func) => {
                let full_name = func.name(db).text(db).clone();
                items.insert(
                    *func.name(db),
                    Item::Function {
                        def: func,
                        full_name,
                    },
                );
            }
            ast::Def::Type(tp_def) => {
                let name = tp_def.name(db);

                let item = Item::Type { def: tp_def };
                items.insert(name, item);
            }
            ast::Def::Import(name) => {
                // Pull the imported file's items into this file's namespace.
                match get_child_sf(db, sf, name) {
                    Ok(child) => {
                        let defs = get_defs(db, child);
                        items.extend(defs.items.clone());
                    }
                    Err(e) => {
                        unreadable_import_error(db, sf, &name, &e).accumulate(db);
                    }
                }
            }
            ast::Def::Static {
                name,
                is_mut,
                tp,
                value: _,
            } => {
                let item = Item::Static { is_mut, tp };
                items.insert(name, item);
            }
        }
    }

    ModuleDefs { items }
}

/// A top-level item reachable by name.
#[derive(Clone, Debug, PartialEq, salsa::SalsaValue)]
pub enum Item<'db> {
    Function {
        /// The name to emit in generated code (currently always the plain
        /// name; kept separate for future module-qualified names).
        full_name: String,
        def: ast::FnDef<'db>,
    },
    Type {
        def: ast::TypeDef<'db>,
    },
    Static {
        is_mut: bool,
        tp: TypeId<'db>,
    },
}

/// Looks up a single item by name in one file (including its imports).
#[salsa::tracked]
pub(crate) fn get_item<'db>(
    db: &'db dyn Database,
    sf: Source,
    name: Ident<'db>,
) -> Option<Item<'db>> {
    get_defs(db, sf).items.get(&name).cloned()
}
