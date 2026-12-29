//! Constant evaluation for `static` initializers.
//!
//! Statics must be initialized with expressions the compiler can evaluate at
//! compile time. Integer literals, casts, arrays (including `[e; N]` repeats),
//! tuples, and struct literals are supported; everything else is a `todo!()`.

use std::collections::HashMap;

use salsa::Database;

use crate::{
    ast::Ident,
    bytecode::{Fields, Type as PrimType},
    hir,
    module::ModuleLoader,
    tp::{self, TypeData, TypeId},
};

/// A statically evaluated value.
#[derive(Debug, Clone)]
pub enum Value {
    /// A 64-bit integer (kept as a number so the IR dump stays readable).
    UInt(u64),
    /// Raw little-endian bytes of a composite (or non-64-bit) value.
    Bytes(Vec<u8>),
}
impl Value {
    /// The value's little-endian byte representation, used to define the
    /// global in the object file.
    pub(crate) fn as_bytes(&self) -> Box<[u8]> {
        match self {
            Value::UInt(n) => Box::new(n.to_le_bytes()),
            Value::Bytes(bytes) => bytes.clone().into_boxed_slice(),
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::UInt(n) => write!(f, "{n}"),
            Value::Bytes(bytes) => write!(f, "<{} bytes>", bytes.len()),
        }
    }
}

/// Expands named types and generic instantiations to their underlying type.
fn resolve_type<'a>(db: &'a dyn Database, loader: ModuleLoader, tp: TypeId<'a>) -> TypeId<'a> {
    tp::expand_type(db, loader, tp).unwrap_or(tp)
}

/// Evaluates a `static` initializer of declared type `tp` to a constant
/// value.
///
/// `tp` is the declared type rather than `e.tp`: a static's initializer may be
/// an anonymous struct literal coerced into a named struct, and casts
/// reinterpret their operand as the target type. The type therefore flows
/// down through the expression instead of being read from each HIR node.
///
/// # Panics
///
/// Panics on any expression form that is not yet supported.
pub fn eval_expr<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    tp: TypeId<'a>,
    e: &hir::Expr<'a>,
) -> Value {
    eval_expr_as(db, loader, e, tp)
}

/// Evaluates `e` as if it had type `tp`. Casts reinterpret their operand as
/// the cast's target type, so the type flows down through them.
fn eval_expr_as<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    e: &hir::Expr<'a>,
    tp: TypeId<'a>,
) -> Value {
    let layout = tp.layout(db, loader);
    match &e.kind {
        hir::ExprKind::Int(n) => match layout.as_primitive() {
            Some(prim) if prim.is_float() => {
                let f = *n as f64;
                match prim {
                    PrimType::Float32 => Value::Bytes((f as f32).to_le_bytes().to_vec()),
                    PrimType::Float64 => Value::Bytes(f.to_le_bytes().to_vec()),
                    _ => todo!("float type {:?} in static initializer", prim),
                }
            }
            // Keep 64-bit integers as numbers so the IR dump stays readable.
            Some(prim) if prim.size() == 8 => Value::UInt(*n),
            Some(prim) => {
                let size = prim.size() as usize;
                let le = n.to_le_bytes();
                Value::Bytes(le[..size].to_vec())
            }
            None => Value::UInt(*n),
        },
        hir::ExprKind::Float(s) => {
            let f: f64 = s.text(db).parse().unwrap();
            match layout.as_primitive() {
                Some(PrimType::Float32) => Value::Bytes((f as f32).to_le_bytes().to_vec()),
                Some(PrimType::Float64) => Value::Bytes(f.to_le_bytes().to_vec()),
                _ => todo!("float static initializer of non-float type"),
            }
        }
        hir::ExprKind::Bool(b) => Value::Bytes(vec![*b as u8]),
        hir::ExprKind::Char(c) => Value::Bytes(vec![*c]),
        hir::ExprKind::Str(s) => {
            let mut bytes = s.text(db).as_bytes().to_vec();
            bytes.push(0);
            Value::Bytes(bytes)
        }
        hir::ExprKind::Tuple(exprs) => {
            let mut buf = vec![0u8; layout.size()];
            if exprs.is_empty() {
                return Value::Bytes(buf);
            }
            let resolved = resolve_type(db, loader, tp);
            let tps = match resolved.data(db) {
                TypeData::Tuple(tps) => tps,
                _ => todo!(),
            };
            let offsets = match layout.fields {
                Fields::Struct { fields } => fields,
                _ => todo!(),
            };
            for (i, (expr, elem_tp)) in exprs.iter().zip(tps).enumerate() {
                let value = eval_expr_as(db, loader, expr, elem_tp);
                let bytes = value.as_bytes();
                let off = offsets[i].0 as usize;
                buf[off..off + bytes.len()].copy_from_slice(&bytes);
            }
            Value::Bytes(buf)
        }
        hir::ExprKind::Array(exprs) => {
            let mut buf = vec![0u8; layout.size()];
            let resolved = resolve_type(db, loader, tp);
            let elem_tp = match resolved.data(db) {
                TypeData::Array(_, elem) => elem,
                _ => todo!(),
            };
            let stride = match layout.fields {
                Fields::Array { stride } => *stride,
                _ => todo!(),
            };
            for (i, expr) in exprs.iter().enumerate() {
                let value = eval_expr_as(db, loader, expr, elem_tp);
                let bytes = value.as_bytes();
                let off = i * stride.size();
                buf[off..off + bytes.len()].copy_from_slice(&bytes);
            }
            Value::Bytes(buf)
        }
        hir::ExprKind::ArrayRepeat(expr, n) => {
            let mut buf = vec![0u8; layout.size()];
            let resolved = resolve_type(db, loader, tp);
            let elem_tp = match resolved.data(db) {
                TypeData::Array(_, elem) => elem,
                _ => todo!(),
            };
            let stride = match layout.fields {
                Fields::Array { stride } => *stride,
                _ => todo!(),
            };
            let value = eval_expr_as(db, loader, expr, elem_tp);
            let bytes = value.as_bytes();
            for i in 0..*n {
                let off = i * stride.size();
                buf[off..off + bytes.len()].copy_from_slice(&bytes);
            }
            Value::Bytes(buf)
        }
        hir::ExprKind::Struct { fields, .. } => {
            let mut buf = vec![0u8; layout.size()];
            let resolved = resolve_type(db, loader, tp);
            let decl_fields = match resolved.data(db) {
                TypeData::Struct(fields) => fields,
                _ => todo!(),
            };
            let offsets = match layout.fields {
                Fields::Struct { fields } => fields,
                _ => todo!(),
            };
            let mut exprs: HashMap<Ident, &hir::Expr> =
                fields.iter().map(|(name, expr)| (*name, expr)).collect();
            for (i, (field_name, field_tp)) in decl_fields.into_iter().enumerate() {
                if let Some(expr) = exprs.remove(&field_name) {
                    let value = eval_expr_as(db, loader, expr, field_tp);
                    let bytes = value.as_bytes();
                    let off = offsets[i].0 as usize;
                    buf[off..off + bytes.len()].copy_from_slice(&bytes);
                }
            }
            Value::Bytes(buf)
        }
        hir::ExprKind::Cast { expr, .. } => eval_expr_as(db, loader, expr, tp),
        hir::ExprKind::Binop(..) => todo!(),
        hir::ExprKind::Unop(..) => todo!(),
        hir::ExprKind::Let(..) => todo!(),
        hir::ExprKind::Var(_) => todo!(),
        hir::ExprKind::Call { .. } => todo!(),
        hir::ExprKind::If(..) => todo!(),
        hir::ExprKind::While(..) => todo!(),
        hir::ExprKind::Assign(..) => todo!(),
        hir::ExprKind::AddressOf(_) => todo!(),
        hir::ExprKind::Deref(_) => todo!(),
        hir::ExprKind::Seq(..) => todo!(),
        hir::ExprKind::Field { .. } => todo!(),
        hir::ExprKind::Index(..) => todo!(),
        hir::ExprKind::Range(..) => todo!(),
        hir::ExprKind::Match { .. } => todo!(),
        hir::ExprKind::Variant { .. } => todo!(),
        hir::ExprKind::Error => todo!(),
    }
}
