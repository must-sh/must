//! Constant evaluation for `static` initializers.
//!
//! The evaluator walks the simplified typed LIR ([`crate::lir`]) and produces
//! a typed [`Value`]. It never manipulates raw bytes: serialization to bytes
//! and relocations happens later in [`crate::lowerer::serialize_static`].
//!
//! Locals live in a simulated stack, so pointers to locals work
//! (`let mut x = 42 in let p = &x in *p = 13; x`). A pointer to a local may
//! not escape into the static's final value; the serializer rejects it.

use salsa::Database;

use crate::{
    bytecode,
    common::{Binop, Unop},
    driver,
    lir::{self, FloatType, IntType, LirExpr, LirExprKind, LirMatchArm, LirPat, LirType, LirVar},
    module::{DefId, ModuleId, ModuleLoader},
    resolve::{self, ValueItem},
};

/// A pointer value.
#[derive(Debug, Clone, PartialEq)]
pub enum Pointer {
    /// A pointer into a static's data.
    Static {
        symbol: String,
        path: Vec<Access>,
        offset: usize,
    },
    /// A pointer into a local slot on the simulated stack.
    Local {
        slot: usize,
        path: Vec<Access>,
        offset: usize,
    },
}

/// One step in a pointer's access path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Access {
    /// A field of a struct, tuple, slice, variant, or range.
    Field(usize),
    /// An element of an array.
    Index(usize),
}

/// A compile-time value together with its concrete type.
#[derive(Debug, Clone, PartialEq)]
pub struct Value {
    pub kind: ValueKind,
    pub tp: LirType,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ValueKind {
    /// A signed integer, stored in range for its type.
    Int(i128),
    /// An unsigned integer, stored in range for its type.
    UInt(u128),
    Float(f64),
    Bool(bool),
    Unit,
    /// A struct or tuple: fields in declaration order.
    Struct(Vec<Value>),
    /// A fixed-size array.
    Array(Vec<Value>),
    /// A variant value: active alternative index and payload.
    Variant {
        tag: usize,
        payload: Box<Value>,
    },
    /// A slice header: pointer and length.
    Slice {
        ptr: Pointer,
        len: u64,
    },
    /// A pointer (one-element reference or raw pointer value).
    Ptr(Pointer),
    /// A function pointer.
    Fn(String),
    /// A range `{ start, end }`.
    Range {
        start: u64,
        end: u64,
    },
}

impl Value {
    fn unit(tp: LirType) -> Value {
        Value {
            kind: ValueKind::Unit,
            tp,
        }
    }
}

fn as_i128(value: &Value) -> i128 {
    match &value.kind {
        ValueKind::Int(v) => *v,
        ValueKind::UInt(v) => *v as i128,
        _ => unreachable!("expected an integer value"),
    }
}

fn as_u128(value: &Value) -> u128 {
    match &value.kind {
        ValueKind::UInt(v) => *v,
        ValueKind::Int(v) => *v as u128,
        _ => unreachable!("expected an integer value"),
    }
}

fn as_u64(value: &Value) -> u64 {
    as_u128(value) as u64
}

fn as_f64(value: &Value) -> f64 {
    match &value.kind {
        ValueKind::Float(v) => *v,
        _ => unreachable!("expected a float value"),
    }
}

fn as_bool(value: &Value) -> bool {
    match &value.kind {
        ValueKind::Bool(b) => *b,
        _ => unreachable!("expected a boolean value"),
    }
}

fn as_ptr(value: &Value) -> &Pointer {
    match &value.kind {
        ValueKind::Ptr(ptr) => ptr,
        _ => unreachable!("expected a pointer value"),
    }
}

/// Formats a value for the bytecode IR dump.
pub fn display_value(value: &Value) -> String {
    match &value.kind {
        ValueKind::Int(v) => v.to_string(),
        ValueKind::UInt(v) => v.to_string(),
        ValueKind::Float(v) => v.to_string(),
        ValueKind::Bool(b) => b.to_string(),
        ValueKind::Unit => "()".to_string(),
        _ => format!("<{} bytes>", value.tp.size()),
    }
}

/// The byte offset of field `index` within `tp`.
fn field_offset(tp: &LirType, index: usize) -> usize {
    match tp {
        LirType::Struct(_) => match tp.layout().fields {
            bytecode::Fields::Struct { fields } => fields[index].0 as usize,
            _ => unreachable!(),
        },
        LirType::Slice(_) => match index {
            0 => 0,
            1 => 8,
            _ => unreachable!(),
        },
        LirType::Variant(_) => match index {
            0 => 0,
            1 => match tp.layout().fields {
                bytecode::Fields::Struct { fields } => fields[1].0 as usize,
                _ => unreachable!(),
            },
            _ => unreachable!(),
        },
        LirType::Range => match index {
            0 => 0,
            1 => 8,
            _ => unreachable!(),
        },
        _ => unreachable!("field access on non-struct type"),
    }
}

/// Reads the value at `path` within `value`.
fn read_path(value: &Value, path: &[Access]) -> Value {
    let Some((access, rest)) = path.split_first() else {
        return value.clone();
    };
    match (&value.kind, access) {
        (ValueKind::Struct(values), Access::Field(i)) => read_path(&values[*i], rest),
        (ValueKind::Array(elems), Access::Index(i)) => read_path(&elems[*i], rest),
        (ValueKind::Slice { ptr, .. }, Access::Field(0)) => {
            assert!(rest.is_empty(), "cannot project through a slice pointer");
            Value {
                kind: ValueKind::Ptr(ptr.clone()),
                tp: LirType::Int(IntType::U64),
            }
        }
        (ValueKind::Slice { len, .. }, Access::Field(1)) => {
            assert!(rest.is_empty(), "cannot project through a slice length");
            Value {
                kind: ValueKind::UInt(*len as u128),
                tp: LirType::Int(IntType::U64),
            }
        }
        (ValueKind::Variant { tag, .. }, Access::Field(0)) => {
            assert!(rest.is_empty(), "cannot project through a variant tag");
            Value {
                kind: ValueKind::UInt(*tag as u128),
                tp: LirType::Int(IntType::U64),
            }
        }
        (ValueKind::Variant { payload, .. }, Access::Field(1)) => read_path(payload, rest),
        (ValueKind::Range { start, .. }, Access::Field(0)) => {
            assert!(rest.is_empty(), "cannot project through a range start");
            Value {
                kind: ValueKind::UInt(*start as u128),
                tp: LirType::Int(IntType::U64),
            }
        }
        (ValueKind::Range { end, .. }, Access::Field(1)) => {
            assert!(rest.is_empty(), "cannot project through a range end");
            Value {
                kind: ValueKind::UInt(*end as u128),
                tp: LirType::Int(IntType::U64),
            }
        }
        _ => unreachable!("invalid pointer path"),
    }
}

/// Writes `new_value` at `path` within `value`.
fn write_path(value: &mut Value, path: &[Access], new_value: Value) {
    let Some((access, rest)) = path.split_first() else {
        *value = new_value;
        return;
    };
    match (&mut value.kind, access) {
        (ValueKind::Struct(values), Access::Field(i)) => {
            write_path(&mut values[*i], rest, new_value)
        }
        (ValueKind::Array(elems), Access::Index(i)) => write_path(&mut elems[*i], rest, new_value),
        (ValueKind::Slice { ptr, .. }, Access::Field(0)) => {
            assert!(rest.is_empty(), "cannot project through a slice pointer");
            let ValueKind::Ptr(new_ptr) = new_value.kind else {
                unreachable!("slice pointer must be a pointer")
            };
            *ptr = new_ptr;
        }
        (ValueKind::Slice { len, .. }, Access::Field(1)) => {
            assert!(rest.is_empty(), "cannot project through a slice length");
            *len = as_u64(&new_value);
        }
        (ValueKind::Variant { tag, .. }, Access::Field(0)) => {
            assert!(rest.is_empty(), "cannot project through a variant tag");
            *tag = as_u64(&new_value) as usize;
        }
        (ValueKind::Variant { payload, .. }, Access::Field(1)) => {
            write_path(payload, rest, new_value)
        }
        (ValueKind::Range { start, .. }, Access::Field(0)) => {
            assert!(rest.is_empty(), "cannot project through a range start");
            *start = as_u64(&new_value);
        }
        (ValueKind::Range { end, .. }, Access::Field(1)) => {
            assert!(rest.is_empty(), "cannot project through a range end");
            *end = as_u64(&new_value);
        }
        _ => unreachable!("invalid pointer path"),
    }
}

/// A place rooted at a local slot or a static.
enum Place {
    Local {
        slot: usize,
        path: Vec<Access>,
        offset: usize,
    },
    Static {
        symbol: String,
        path: Vec<Access>,
        offset: usize,
    },
}

impl Place {
    fn into_pointer(self) -> Pointer {
        match self {
            Place::Local { slot, path, offset } => Pointer::Local { slot, path, offset },
            Place::Static {
                symbol,
                path,
                offset,
            } => Pointer::Static {
                symbol,
                path,
                offset,
            },
        }
    }

    fn push(self, access: Access, delta: usize) -> Place {
        match self {
            Place::Local {
                slot,
                mut path,
                offset,
            } => {
                path.push(access);
                Place::Local {
                    slot,
                    path,
                    offset: offset + delta,
                }
            }
            Place::Static {
                symbol,
                mut path,
                offset,
            } => {
                path.push(access);
                Place::Static {
                    symbol,
                    path,
                    offset: offset + delta,
                }
            }
        }
    }
}

fn place_from_pointer(ptr: Pointer) -> Place {
    match ptr {
        Pointer::Static {
            symbol,
            path,
            offset,
        } => Place::Static {
            symbol,
            path,
            offset,
        },
        Pointer::Local { slot, path, offset } => Place::Local { slot, path, offset },
    }
}

/// Advances a pointer by `start` elements of type `elem_tp`.
fn advance_pointer(ptr: Pointer, start: usize, elem_tp: &LirType) -> Pointer {
    let delta = start * elem_tp.size();
    let push_index = |path: &mut Vec<Access>| match path.last_mut() {
        Some(Access::Index(i)) => *i += start,
        _ => path.push(Access::Index(start)),
    };
    match ptr {
        Pointer::Static {
            symbol,
            mut path,
            offset,
        } => {
            push_index(&mut path);
            Pointer::Static {
                symbol,
                path,
                offset: offset + delta,
            }
        }
        Pointer::Local {
            slot,
            mut path,
            offset,
        } => {
            push_index(&mut path);
            Pointer::Local {
                slot,
                path,
                offset: offset + delta,
            }
        }
    }
}

/// Adjusts a pointer by a byte delta (raw pointer arithmetic).
fn adjust_pointer(ptr: Pointer, delta: i64) -> Pointer {
    let add = |offset: usize| -> usize {
        if delta >= 0 {
            offset
                .checked_add(delta as usize)
                .expect("pointer offset overflow")
        } else {
            offset
                .checked_sub(delta.unsigned_abs() as usize)
                .expect("pointer offset underflow")
        }
    };
    match ptr {
        Pointer::Static {
            symbol,
            path,
            offset,
        } => Pointer::Static {
            symbol,
            path,
            offset: add(offset),
        },
        Pointer::Local { slot, path, offset } => Pointer::Local {
            slot,
            path,
            offset: add(offset),
        },
    }
}

fn pointer_diff(a: &Pointer, b: &Pointer) -> i64 {
    match (a, b) {
        (
            Pointer::Static {
                symbol: s1,
                offset: o1,
                ..
            },
            Pointer::Static {
                symbol: s2,
                offset: o2,
                ..
            },
        ) if s1 == s2 => *o1 as i64 - *o2 as i64,
        (
            Pointer::Local {
                slot: s1,
                offset: o1,
                ..
            },
            Pointer::Local {
                slot: s2,
                offset: o2,
                ..
            },
        ) if s1 == s2 => *o1 as i64 - *o2 as i64,
        _ => panic!("cannot subtract pointers with different bases"),
    }
}

fn compare_pointers(op: Binop, a: &Pointer, b: &Pointer) -> bool {
    match op {
        Binop::Eq => a == b,
        Binop::NEq => a != b,
        _ => {
            let ordering = match (a, b) {
                (
                    Pointer::Static {
                        symbol: s1,
                        offset: o1,
                        ..
                    },
                    Pointer::Static {
                        symbol: s2,
                        offset: o2,
                        ..
                    },
                ) if s1 == s2 => o1.cmp(o2),
                (
                    Pointer::Local {
                        slot: s1,
                        offset: o1,
                        ..
                    },
                    Pointer::Local {
                        slot: s2,
                        offset: o2,
                        ..
                    },
                ) if s1 == s2 => o1.cmp(o2),
                _ => panic!("cannot order pointers with different bases"),
            };
            compare(op, Some(ordering))
        }
    }
}

fn compare(op: Binop, ordering: Option<std::cmp::Ordering>) -> bool {
    use std::cmp::Ordering::*;
    match op {
        Binop::Eq => ordering == Some(Equal),
        Binop::NEq => ordering != Some(Equal),
        Binop::Lt => ordering == Some(Less),
        Binop::Gt => ordering == Some(Greater),
        Binop::Le => matches!(ordering, Some(Less | Equal)),
        Binop::Ge => matches!(ordering, Some(Greater | Equal)),
        _ => unreachable!("not a comparison operator"),
    }
}

/// Evaluates one `static` initializer.
struct Evaluator<'a> {
    db: &'a dyn Database,
    loader: ModuleLoader,
    locals: Vec<Option<Value>>,
    evaluating: Vec<String>,
    steps: usize,
}

impl<'a> Evaluator<'a> {
    fn new(db: &'a dyn Database, loader: ModuleLoader) -> Self {
        Self {
            db,
            loader,
            locals: vec![],
            evaluating: vec![],
            steps: 10_000_000,
        }
    }

    fn step(&mut self) {
        assert!(
            self.steps > 0,
            "static initializer evaluation exceeded step limit (possible infinite loop)"
        );
        self.steps -= 1;
    }

    fn eval(&mut self, e: &LirExpr) -> Value {
        self.step();
        let kind = match &e.kind {
            LirExprKind::Int(n) => match &e.tp {
                LirType::Int(tp) => {
                    if tp.is_signed() {
                        ValueKind::Int(tp.wrap_i128(*n as i128))
                    } else {
                        ValueKind::UInt(tp.wrap_u128(*n))
                    }
                }
                LirType::Float(ft) => ValueKind::Float(match ft {
                    FloatType::F32 => *n as f32 as f64,
                    FloatType::F64 => *n as f64,
                }),
                _ => unreachable!("integer literal of non-numeric type"),
            },
            LirExprKind::Float(f) => match &e.tp {
                LirType::Float(ft) => ValueKind::Float(match ft {
                    FloatType::F32 => *f as f32 as f64,
                    FloatType::F64 => *f,
                }),
                _ => unreachable!("float literal of non-float type"),
            },
            LirExprKind::Bool(b) => ValueKind::Bool(*b),
            LirExprKind::Char(c) => ValueKind::UInt(*c as u128),
            LirExprKind::Str(s) => ValueKind::Array(
                s.bytes()
                    .chain(std::iter::once(0))
                    .map(|b| Value {
                        kind: ValueKind::UInt(b as u128),
                        tp: LirType::Int(IntType::U8),
                    })
                    .collect(),
            ),
            LirExprKind::Binop(op, e1, e2) => return self.eval_binop(*op, e1, e2, &e.tp),
            LirExprKind::Unop(op, e1) => return self.eval_unop(*op, e1, &e.tp),
            LirExprKind::Let(pat, init, body) => {
                let value = self.eval(init);
                self.bind_pattern(pat, value);
                let result = self.eval(body);
                self.unbind_pattern(pat);
                return result;
            }
            LirExprKind::Var(var) => return self.eval_var(var, &e.tp),
            LirExprKind::If(cond, th, el) => {
                let Value {
                    kind: ValueKind::Bool(cond),
                    ..
                } = self.eval(cond)
                else {
                    unreachable!("if condition is not a boolean")
                };
                if cond {
                    return self.eval(th);
                } else if let Some(el) = el {
                    return self.eval(el);
                } else {
                    return Value::unit(e.tp.clone());
                }
            }
            LirExprKind::While(cond, body) => {
                loop {
                    let Value {
                        kind: ValueKind::Bool(cond),
                        ..
                    } = self.eval(cond)
                    else {
                        unreachable!("while condition is not a boolean")
                    };
                    if !cond {
                        break;
                    }
                    self.eval(body);
                }
                return Value::unit(e.tp.clone());
            }
            LirExprKind::Assign(lhs, rhs) => {
                let rhs = self.eval(rhs);
                let place = self
                    .eval_place(lhs)
                    .expect("invalid assignment target in static initializer");
                self.write_place(place, rhs);
                return Value::unit(e.tp.clone());
            }
            LirExprKind::AddressOf(inner) => ValueKind::Ptr(self.pointer_to_expr(inner)),
            LirExprKind::Deref(inner) => {
                let value = self.eval(inner);
                let ValueKind::Ptr(ptr) = value.kind else {
                    unreachable!("dereferencing a non-pointer")
                };
                return self.read_pointer(&ptr);
            }
            LirExprKind::Tuple(exprs) => {
                if exprs.is_empty() {
                    ValueKind::Unit
                } else {
                    ValueKind::Struct(exprs.iter().map(|e| self.eval(e)).collect())
                }
            }
            LirExprKind::Seq(e1, e2) => {
                self.eval(e1);
                return self.eval(e2);
            }
            LirExprKind::Struct(exprs) => {
                if exprs.is_empty() {
                    ValueKind::Unit
                } else {
                    ValueKind::Struct(exprs.iter().map(|e| self.eval(e)).collect())
                }
            }
            LirExprKind::Variant { tag, payload } => ValueKind::Variant {
                tag: *tag,
                payload: Box::new(self.eval(payload)),
            },
            LirExprKind::Field { base, index } => {
                let base = self.eval(base);
                return read_path(&base, &[Access::Field(*index)]);
            }
            LirExprKind::Array(exprs) => {
                if exprs.is_empty() {
                    ValueKind::Unit
                } else {
                    ValueKind::Array(exprs.iter().map(|e| self.eval(e)).collect())
                }
            }
            LirExprKind::ArrayRepeat(expr, n) => {
                let value = self.eval(expr);
                ValueKind::Array(vec![value; *n])
            }
            LirExprKind::Index(base, idx) => return self.eval_index(base, idx, &e.tp),
            LirExprKind::Range(start, end) => {
                let start = as_u64(&self.eval(start));
                let end = as_u64(&self.eval(end));
                ValueKind::Range { start, end }
            }
            LirExprKind::Cast { expr, to } => return self.eval_cast(expr, to),
            LirExprKind::Match { scrutinee, arms } => return self.eval_match(scrutinee, arms),
        };
        Value {
            kind,
            tp: e.tp.clone(),
        }
    }

    fn eval_var(&mut self, var: &LirVar, tp: &LirType) -> Value {
        match var {
            LirVar::Local(index) => self.locals[*index]
                .clone()
                .unwrap_or_else(|| panic!("use of a local after its scope ended")),
            LirVar::Static(symbol) => self.eval_static(symbol),
            LirVar::Fn(symbol) => Value {
                kind: ValueKind::Fn(symbol.clone()),
                tp: tp.clone(),
            },
        }
    }

    fn eval_static(&mut self, symbol: &str) -> Value {
        assert!(
            !self.evaluating.iter().any(|s| s == symbol),
            "cyclic static initializer involving `{symbol}`"
        );
        let id = self
            .find_static_by_symbol(symbol)
            .unwrap_or_else(|| panic!("unknown static symbol `{symbol}`"));
        let hir_static = driver::type_check_static_by_id(self.db, self.loader, id)
            .clone()
            .expect("static was resolved");
        let lir = lir::lower_expr(self.db, self.loader, &hir_static.value);
        let mut nested = Evaluator::new(self.db, self.loader);
        nested.evaluating = self.evaluating.clone();
        nested.evaluating.push(symbol.to_string());
        nested.eval(&lir)
    }

    fn find_static_by_symbol(&self, symbol: &str) -> Option<DefId<'a>> {
        for i in 0..self.loader.module_count(self.db) {
            let module = ModuleId(i as u32);
            let defs = resolve::module_defs(self.db, self.loader, module);
            for item in defs.values.values() {
                if let ValueItem::Static { symbol: s, id, .. } = item
                    && s == symbol
                {
                    return Some(*id);
                }
            }
        }
        None
    }

    fn eval_binop(&mut self, op: Binop, e1: &LirExpr, e2: &LirExpr, result_tp: &LirType) -> Value {
        let a = self.eval(e1);
        let b = self.eval(e2);
        if matches!(a.kind, ValueKind::Ptr(_)) || matches!(b.kind, ValueKind::Ptr(_)) {
            return eval_ptr_binop(op, &a, &b, result_tp);
        }
        let kind = match &e1.tp {
            LirType::Bool => match op {
                Binop::And => ValueKind::Bool(as_bool(&a) && as_bool(&b)),
                Binop::Or => ValueKind::Bool(as_bool(&a) || as_bool(&b)),
                Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge => {
                    ValueKind::Bool(compare(op, as_bool(&a).partial_cmp(&as_bool(&b))))
                }
                _ => unreachable!("invalid boolean operator"),
            },
            LirType::Int(tp) => {
                if matches!(
                    op,
                    Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge
                ) {
                    let ordering = if tp.is_signed() {
                        as_i128(&a).partial_cmp(&as_i128(&b))
                    } else {
                        as_u128(&a).partial_cmp(&as_u128(&b))
                    };
                    ValueKind::Bool(compare(op, ordering))
                } else if tp.is_signed() {
                    let x = as_i128(&a);
                    let y = as_i128(&b);
                    let r = match op {
                        Binop::Add => x.wrapping_add(y),
                        Binop::Sub => x.wrapping_sub(y),
                        Binop::Mul => x.wrapping_mul(y),
                        Binop::Div => {
                            assert!(y != 0, "division by zero in static initializer");
                            x.wrapping_div(y)
                        }
                        Binop::Mod => {
                            assert!(y != 0, "remainder by zero in static initializer");
                            x.wrapping_rem(y)
                        }
                        _ => unreachable!(),
                    };
                    ValueKind::Int(tp.wrap_i128(r))
                } else {
                    let x = as_u128(&a);
                    let y = as_u128(&b);
                    let r = match op {
                        Binop::Add => x.wrapping_add(y),
                        Binop::Sub => x.wrapping_sub(y),
                        Binop::Mul => x.wrapping_mul(y),
                        Binop::Div => {
                            assert!(y != 0, "division by zero in static initializer");
                            x / y
                        }
                        Binop::Mod => {
                            assert!(y != 0, "remainder by zero in static initializer");
                            x % y
                        }
                        _ => unreachable!(),
                    };
                    ValueKind::UInt(tp.wrap_u128(r))
                }
            }
            LirType::Float(ft) => {
                let x = as_f64(&a);
                let y = as_f64(&b);
                if matches!(
                    op,
                    Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge
                ) {
                    ValueKind::Bool(compare(op, x.partial_cmp(&y)))
                } else {
                    let r = match op {
                        Binop::Add => x + y,
                        Binop::Sub => x - y,
                        Binop::Mul => x * y,
                        Binop::Div => x / y,
                        Binop::Mod => unreachable!("float remainder in static initializer"),
                        _ => unreachable!(),
                    };
                    ValueKind::Float(match ft {
                        FloatType::F32 => r as f32 as f64,
                        FloatType::F64 => r,
                    })
                }
            }
            LirType::Ref(_) => match op {
                Binop::Eq => ValueKind::Bool(as_ptr(&a) == as_ptr(&b)),
                Binop::NEq => ValueKind::Bool(as_ptr(&a) != as_ptr(&b)),
                _ => unreachable!("invalid pointer operator"),
            },
            LirType::Fn(..) => match (&a.kind, &b.kind) {
                (ValueKind::Fn(sa), ValueKind::Fn(sb)) => match op {
                    Binop::Eq => ValueKind::Bool(sa == sb),
                    Binop::NEq => ValueKind::Bool(sa != sb),
                    _ => unreachable!("invalid function pointer operator"),
                },
                _ => unreachable!("expected function pointers"),
            },
            _ => unreachable!("invalid operand type for `{op}`"),
        };
        Value {
            kind,
            tp: result_tp.clone(),
        }
    }

    fn eval_unop(&mut self, op: Unop, e1: &LirExpr, result_tp: &LirType) -> Value {
        let a = self.eval(e1);
        let kind = match op {
            Unop::Not => ValueKind::Bool(!as_bool(&a)),
            Unop::Neg => match &e1.tp {
                LirType::Int(tp) => {
                    if tp.is_signed() {
                        ValueKind::Int(tp.wrap_i128(-as_i128(&a)))
                    } else {
                        ValueKind::UInt(tp.wrap_u128(as_u128(&a).wrapping_neg()))
                    }
                }
                LirType::Float(ft) => ValueKind::Float(match ft {
                    FloatType::F32 => (-as_f64(&a)) as f32 as f64,
                    FloatType::F64 => -as_f64(&a),
                }),
                _ => unreachable!("invalid operand type for negation"),
            },
        };
        Value {
            kind,
            tp: result_tp.clone(),
        }
    }

    fn eval_cast(&mut self, expr: &LirExpr, to: &LirType) -> Value {
        let value = self.eval(expr);
        let kind = match (&expr.tp, to) {
            (LirType::Int(from), LirType::Int(to)) => {
                if let ValueKind::Ptr(ptr) = &value.kind {
                    assert!(
                        to.size() == 8,
                        "cannot cast a pointer to a non-64-bit integer"
                    );
                    ValueKind::Ptr(ptr.clone())
                } else if from.is_signed() && to.is_signed() {
                    ValueKind::Int(to.wrap_i128(as_i128(&value)))
                } else if from.is_signed() {
                    ValueKind::UInt(to.wrap_u128(as_i128(&value) as u128))
                } else if to.is_signed() {
                    ValueKind::Int(to.wrap_i128(as_u128(&value) as i128))
                } else {
                    ValueKind::UInt(to.wrap_u128(as_u128(&value)))
                }
            }
            (LirType::Int(from), LirType::Float(ft)) => {
                let v = if from.is_signed() {
                    as_i128(&value) as f64
                } else {
                    as_u128(&value) as f64
                };
                ValueKind::Float(match ft {
                    FloatType::F32 => v as f32 as f64,
                    FloatType::F64 => v,
                })
            }
            (LirType::Int(_), LirType::Bool) => ValueKind::Bool(as_u128(&value) != 0),
            (LirType::Float(_), LirType::Int(to)) => {
                let v = as_f64(&value);
                if to.is_signed() {
                    ValueKind::Int(to.wrap_i128(v as i128))
                } else {
                    ValueKind::UInt(to.wrap_u128(v as u128))
                }
            }
            (LirType::Float(_), LirType::Float(ft)) => ValueKind::Float(match ft {
                FloatType::F32 => as_f64(&value) as f32 as f64,
                FloatType::F64 => as_f64(&value),
            }),
            (LirType::Float(_), LirType::Bool) => ValueKind::Bool(as_f64(&value) != 0.0),
            (LirType::Bool, LirType::Int(to)) => {
                let v = if as_bool(&value) { 1 } else { 0 };
                if to.is_signed() {
                    ValueKind::Int(v)
                } else {
                    ValueKind::UInt(v as u128)
                }
            }
            (LirType::Bool, LirType::Float(_)) => {
                ValueKind::Float(if as_bool(&value) { 1.0 } else { 0.0 })
            }
            (LirType::Array(n, _), LirType::Slice(_)) => ValueKind::Slice {
                ptr: self.pointer_to_expr(expr),
                len: *n as u64,
            },
            (LirType::Ref(inner), LirType::Slice(_)) => {
                let ValueKind::Ptr(ptr) = value.kind else {
                    unreachable!("expected a pointer value")
                };
                let LirType::Array(n, _) = inner.as_ref() else {
                    unreachable!("reference-to-slice cast requires an array")
                };
                ValueKind::Slice {
                    ptr,
                    len: *n as u64,
                }
            }
            (LirType::Struct(_), LirType::Slice(_)) => {
                let ValueKind::Struct(fields) = value.kind else {
                    unreachable!("expected a struct value")
                };
                let [ptr, len] = fields.as_slice() else {
                    unreachable!("struct-to-slice cast requires two fields")
                };
                let ValueKind::Ptr(ptr) = ptr.kind.clone() else {
                    unreachable!("slice pointer field must be a pointer")
                };
                let ValueKind::UInt(len) = &len.kind else {
                    unreachable!("slice length field must be an integer")
                };
                ValueKind::Slice {
                    ptr,
                    len: *len as u64,
                }
            }
            (LirType::Slice(_), LirType::Slice(_)) | (LirType::Ref(_), LirType::Ref(_)) => {
                value.kind
            }
            _ => unreachable!("invalid cast in static initializer"),
        };
        Value {
            kind,
            tp: to.clone(),
        }
    }

    fn eval_index(&mut self, base: &LirExpr, idx: &LirExpr, result_tp: &LirType) -> Value {
        let base_value = self.eval(base);
        let idx_value = self.eval(idx);
        let is_range = matches!(idx.tp, LirType::Range);
        let kind = match &base.tp {
            LirType::Array(n, elem_tp) => {
                if is_range {
                    let ValueKind::Range { start, end } = idx_value.kind else {
                        unreachable!("expected a range")
                    };
                    assert!(
                        start <= end && end <= *n as u64,
                        "slice range out of bounds in static initializer"
                    );
                    let ptr = self.pointer_to_expr(base);
                    let ptr = advance_pointer(ptr, start as usize, elem_tp);
                    ValueKind::Slice {
                        ptr,
                        len: end - start,
                    }
                } else {
                    let idx = as_u64(&idx_value) as usize;
                    let ValueKind::Array(elems) = base_value.kind else {
                        unreachable!("expected an array value")
                    };
                    return elems[idx].clone();
                }
            }
            LirType::Slice(elem_tp) => {
                let ValueKind::Slice { ptr, len } = base_value.kind else {
                    unreachable!("expected a slice value")
                };
                if is_range {
                    let ValueKind::Range { start, end } = idx_value.kind else {
                        unreachable!("expected a range")
                    };
                    assert!(
                        start <= end && end <= len,
                        "slice range out of bounds in static initializer"
                    );
                    let ptr = advance_pointer(ptr, start as usize, elem_tp);
                    ValueKind::Slice {
                        ptr,
                        len: end - start,
                    }
                } else {
                    let idx = as_u64(&idx_value) as usize;
                    assert!(
                        idx < len as usize,
                        "index out of bounds in static initializer"
                    );
                    return self.read_pointer(&advance_pointer(ptr, idx, elem_tp));
                }
            }
            _ => unreachable!("indexing a non-array/slice"),
        };
        Value {
            kind,
            tp: result_tp.clone(),
        }
    }

    fn eval_match(&mut self, scrutinee: &LirExpr, arms: &[LirMatchArm]) -> Value {
        let scrut = self.eval(scrutinee);
        let ValueKind::Variant { tag, payload } = &scrut.kind else {
            unreachable!("match on a non-variant")
        };
        for arm in arms {
            match &arm.pat {
                LirPat::Variant {
                    tag: arm_tag,
                    payload: arm_payload,
                } => {
                    if *tag == *arm_tag {
                        if let Some(pat) = arm_payload {
                            self.bind_pattern(pat, (**payload).clone());
                        }
                        let result = self.eval(&arm.body);
                        if let Some(pat) = arm_payload {
                            self.unbind_pattern(pat);
                        }
                        return result;
                    }
                }
                _ => {
                    self.bind_pattern(&arm.pat, scrut.clone());
                    let result = self.eval(&arm.body);
                    self.unbind_pattern(&arm.pat);
                    return result;
                }
            }
        }
        unreachable!("no matching match arm")
    }

    fn bind_pattern(&mut self, pat: &LirPat, value: Value) {
        match pat {
            LirPat::Wildcard => {}
            LirPat::Var(index) => {
                if self.locals.len() <= *index {
                    self.locals.resize(*index + 1, None);
                }
                self.locals[*index] = Some(value);
            }
            LirPat::Tuple(pats) => {
                let ValueKind::Struct(values) = value.kind else {
                    unreachable!("tuple pattern matched against a non-tuple value")
                };
                for (pat, value) in pats.iter().zip(values) {
                    self.bind_pattern(pat, value);
                }
            }
            LirPat::Variant { tag, payload } => {
                let ValueKind::Variant {
                    tag: actual,
                    payload: payload_value,
                } = value.kind
                else {
                    unreachable!("variant pattern matched against a non-variant value")
                };
                assert_eq!(*tag, actual);
                if let Some(pat) = payload {
                    self.bind_pattern(pat, *payload_value);
                }
            }
        }
    }

    fn unbind_pattern(&mut self, pat: &LirPat) {
        match pat {
            LirPat::Wildcard => {}
            LirPat::Var(index) => self.locals[*index] = None,
            LirPat::Tuple(pats) => {
                for pat in pats {
                    self.unbind_pattern(pat);
                }
            }
            LirPat::Variant { payload, .. } => {
                if let Some(pat) = payload {
                    self.unbind_pattern(pat);
                }
            }
        }
    }

    fn eval_place(&mut self, e: &LirExpr) -> Option<Place> {
        match &e.kind {
            LirExprKind::Var(LirVar::Local(index)) => Some(Place::Local {
                slot: *index,
                path: vec![],
                offset: 0,
            }),
            LirExprKind::Var(LirVar::Static(symbol)) => Some(Place::Static {
                symbol: symbol.clone(),
                path: vec![],
                offset: 0,
            }),
            LirExprKind::Var(LirVar::Fn(_)) => None,
            LirExprKind::Field { base, index } => {
                let delta = field_offset(&base.tp, *index);
                let place = self.eval_place(base).expect("field base is not a place");
                Some(place.push(Access::Field(*index), delta))
            }
            LirExprKind::Index(base, idx) => {
                let idx_value = self.eval(idx);
                let idx = as_u64(&idx_value) as usize;
                match &base.tp {
                    LirType::Array(n, elem_tp) => {
                        assert!(idx < *n, "index out of bounds in static initializer");
                        let delta = idx * elem_tp.size();
                        let place = self.eval_place(base).expect("array base is not a place");
                        Some(place.push(Access::Index(idx), delta))
                    }
                    LirType::Slice(elem_tp) => {
                        let value = self.eval(base);
                        let ValueKind::Slice { ptr, len } = value.kind else {
                            unreachable!("expected a slice value")
                        };
                        assert!(
                            idx < len as usize,
                            "index out of bounds in static initializer"
                        );
                        Some(place_from_pointer(advance_pointer(ptr, idx, elem_tp)))
                    }
                    _ => unreachable!("indexing a non-array/slice"),
                }
            }
            LirExprKind::Deref(inner) => {
                let value = self.eval(inner);
                let ValueKind::Ptr(ptr) = value.kind else {
                    unreachable!("dereferencing a non-pointer")
                };
                Some(place_from_pointer(ptr))
            }
            _ => None,
        }
    }

    fn pointer_to_expr(&mut self, expr: &LirExpr) -> Pointer {
        self.eval_place(expr)
            .expect("address-of of a temporary was rejected by the type checker")
            .into_pointer()
    }

    fn write_place(&mut self, place: Place, new_value: Value) {
        match place {
            Place::Local { slot, path, .. } => {
                let local = self.locals[slot]
                    .as_mut()
                    .expect("use of a local after its scope ended");
                write_path(local, &path, new_value);
            }
            Place::Static { .. } => {
                panic!("cannot assign to a static in a static initializer")
            }
        }
    }

    fn read_pointer(&mut self, ptr: &Pointer) -> Value {
        match ptr {
            Pointer::Local { slot, path, .. } => {
                let value = self.locals[*slot]
                    .clone()
                    .unwrap_or_else(|| panic!("use of a local after its scope ended"));
                read_path(&value, path)
            }
            Pointer::Static { symbol, path, .. } => {
                let value = self.eval_static(symbol);
                read_path(&value, path)
            }
        }
    }
}

fn eval_ptr_binop(op: Binop, a: &Value, b: &Value, result_tp: &LirType) -> Value {
    let kind = match op {
        Binop::Add => match (&a.kind, &b.kind) {
            (ValueKind::Ptr(ptr), ValueKind::Int(_) | ValueKind::UInt(_)) => {
                ValueKind::Ptr(adjust_pointer(ptr.clone(), as_i128(b) as i64))
            }
            (ValueKind::Int(_) | ValueKind::UInt(_), ValueKind::Ptr(ptr)) => {
                ValueKind::Ptr(adjust_pointer(ptr.clone(), as_i128(a) as i64))
            }
            _ => unreachable!("invalid pointer addition"),
        },
        Binop::Sub => match (&a.kind, &b.kind) {
            (ValueKind::Ptr(ptr), ValueKind::Int(_) | ValueKind::UInt(_)) => {
                ValueKind::Ptr(adjust_pointer(ptr.clone(), -(as_i128(b) as i64)))
            }
            (ValueKind::Ptr(pa), ValueKind::Ptr(pb)) => {
                let diff = pointer_diff(pa, pb);
                let LirType::Int(tp) = result_tp else {
                    unreachable!("pointer difference must be an integer")
                };
                if tp.is_signed() {
                    ValueKind::Int(tp.wrap_i128(diff as i128))
                } else {
                    ValueKind::UInt(tp.wrap_u128(diff as u128))
                }
            }
            _ => unreachable!("invalid pointer subtraction"),
        },
        Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge => {
            let (ValueKind::Ptr(pa), ValueKind::Ptr(pb)) = (&a.kind, &b.kind) else {
                unreachable!("cannot compare a pointer with a non-pointer")
            };
            ValueKind::Bool(compare_pointers(op, pa, pb))
        }
        _ => unreachable!("invalid pointer operator"),
    };
    Value {
        kind,
        tp: result_tp.clone(),
    }
}

/// Evaluates a `static` initializer to a typed value.
pub fn eval_expr(db: &dyn Database, loader: ModuleLoader, e: &LirExpr) -> Value {
    let mut evaluator = Evaluator::new(db, loader);
    evaluator.eval(e)
}
