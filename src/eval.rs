//! Constant evaluation for `static` initializers.
//!
//! Statics must be initialized with expressions the compiler can evaluate at
//! compile time; currently only integer literals (and casts thereof) are
//! supported. Everything else is a `todo!()`.

use salsa::Database;

use crate::ast::{ExprData, ExprId};

/// A statically evaluated value.
#[derive(Debug, Clone)]
pub enum Value {
    UInt(u64),
}
impl Value {
    /// The value's little-endian byte representation, used to define the
    /// global in the object file.
    pub(crate) fn as_bytes(&self) -> Box<[u8]> {
        match self {
            Value::UInt(n) => Box::new(n.to_le_bytes()),
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::UInt(n) => write!(f, "{n}"),
        }
    }
}

/// Evaluates a `static` initializer to a constant value.
///
/// # Panics
///
/// Panics on any expression form that is not yet supported.
pub fn eval_expr(db: &dyn Database, e: ExprId) -> Value {
    match e.data(db) {
        ExprData::Int(n) => Value::UInt(n),
        ExprData::Float(_str_lit) => todo!(),
        ExprData::Bool(_) => todo!(),
        ExprData::Char(_) => todo!(),
        ExprData::Str(_str_lit) => todo!(),
        ExprData::Binop(_binop, _expr_id, _expr_id1) => todo!(),
        ExprData::Unop(_unop, _expr_id) => todo!(),
        ExprData::Let(_pattern_id, _expr_id, _expr_id1) => todo!(),
        ExprData::Var(_ident) => todo!(),
        ExprData::FnCall(..) => todo!(),
        ExprData::If(_expr_id, _expr_id1, _expr_id2) => todo!(),
        ExprData::While(_expr_id, _expr_id1) => todo!(),
        ExprData::Assign(_expr_id, _expr_id1) => todo!(),
        ExprData::AddressOf(_expr_id) => todo!(),
        ExprData::Deref(_expr_id) => todo!(),
        ExprData::Tuple(_expr_ids) => todo!(),
        ExprData::Seq(_expr_id, _expr_id1) => todo!(),
        ExprData::Struct(_name, _items) => todo!(),
        ExprData::Field(_expr_id, _ident) => todo!(),
        ExprData::Array(_expr_ids) => todo!(),
        ExprData::Index(_expr_id, _expr_id1) => todo!(),
        ExprData::Range(_expr_id, _expr_id1) => todo!(),
        ExprData::Cast(e, _) => eval_expr(db, e),
        ExprData::Match(_scrutinee, _arms) => todo!(),
        ExprData::Error => todo!(),
        ExprData::Underscore => todo!(),
    }
}
