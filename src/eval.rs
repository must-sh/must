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
    lir::{FloatType, IntType, LirExpr, LirExprKind, LirType, LirVar},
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
    /// A struct or tuple: fields in declaration order. Variants and ranges
    /// are represented as structs too: `{ tag, payload }` and `{ start, end }`.
    Struct(Vec<Value>),
    /// A fixed-size array.
    Array(Vec<Value>),
    /// A slice capability: start pointer and byte bounds length.
    Slice {
        ptr: Pointer,
        byte_len: u64,
    },
    /// A pointer (one-element reference or raw pointer value).
    Ptr(Pointer),
    /// A function pointer.
    Fn(String),
}

impl Value {
    fn unit(tp: LirType) -> Value {
        Value {
            kind: ValueKind::Unit,
            tp,
        }
    }

    fn as_i128(&self) -> i128 {
        match &self.kind {
            ValueKind::Int(v) => *v,
            ValueKind::UInt(v) => *v as i128,
            _ => unreachable!("expected an integer value"),
        }
    }

    fn as_u128(&self) -> u128 {
        match &self.kind {
            ValueKind::UInt(v) => *v,
            ValueKind::Int(v) => *v as u128,
            _ => unreachable!("expected an integer value"),
        }
    }

    fn as_u64(&self) -> u64 {
        self.as_u128() as u64
    }

    fn as_f64(&self) -> f64 {
        match &self.kind {
            ValueKind::Float(v) => *v,
            _ => unreachable!("expected a float value"),
        }
    }

    fn as_bool(&self) -> bool {
        match &self.kind {
            ValueKind::Bool(b) => *b,
            _ => unreachable!("expected a boolean value"),
        }
    }

    fn as_ptr(&self) -> &Pointer {
        match &self.kind {
            ValueKind::Ptr(ptr) => ptr,
            _ => unreachable!("expected a pointer value"),
        }
    }

    fn as_range(&self) -> (u64, u64) {
        let ValueKind::Struct(fields) = &self.kind else {
            unreachable!("expected a range value")
        };
        (fields[0].as_u64(), fields[1].as_u64())
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            ValueKind::Int(v) => write!(f, "{v}"),
            ValueKind::UInt(v) => write!(f, "{v}"),
            ValueKind::Float(v) => write!(f, "{v}"),
            ValueKind::Bool(b) => write!(f, "{b}"),
            ValueKind::Unit => write!(f, "()"),
            _ => write!(f, "<{} bytes>", self.tp.size()),
        }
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
            assert!(rest.is_empty(), "cannot project through a slice start");
            Value {
                kind: ValueKind::Ptr(ptr.clone()),
                tp: LirType::Int(IntType::U64),
            }
        }
        (ValueKind::Slice { ptr, byte_len }, Access::Field(1)) => {
            assert!(rest.is_empty(), "cannot project through a slice end");
            Value {
                kind: ValueKind::Ptr(pointer_add_bytes(ptr, *byte_len)),
                tp: LirType::Int(IntType::U64),
            }
        }
        (ValueKind::Slice { .. }, Access::Field(2)) => {
            assert!(rest.is_empty(), "cannot project through a slice valid bit");
            Value {
                kind: ValueKind::Bool(true),
                tp: LirType::Bool,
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

/// Adds a byte offset to a pointer without changing its access path.
pub fn pointer_add_bytes(ptr: &Pointer, bytes: u64) -> Pointer {
    match ptr {
        Pointer::Static {
            symbol,
            path,
            offset,
        } => Pointer::Static {
            symbol: symbol.clone(),
            path: path.clone(),
            offset: offset + bytes as usize,
        },
        Pointer::Local { slot, path, offset } => Pointer::Local {
            slot: *slot,
            path: path.clone(),
            offset: offset + bytes as usize,
        },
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
            LirExprKind::Let(index, init, body) => {
                let value = self.eval(init);
                self.bind_local(*index, value);
                let result = self.eval(body);
                self.unbind_local(*index);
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
            LirExprKind::Field { base, index } => {
                let base = self.eval(base);
                let mut value = read_path(&base, &[Access::Field(*index)]);
                value.tp = e.tp.clone();
                return value;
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
            LirExprKind::Index(base, idx) => return self.eval_index(base, idx),
            LirExprKind::IndexAll(base) => return self.eval_index_all(base, &e.tp),
            LirExprKind::Slice { base, range } => return self.eval_slice(base, range, &e.tp),
            LirExprKind::IntToInt { expr, to } => return self.eval_int_to_int(expr, *to),
            LirExprKind::IntToFloat { expr, to } => return self.eval_int_to_float(expr, *to),
            LirExprKind::IntToBool { expr } => return self.eval_int_to_bool(expr),
            LirExprKind::FloatToInt { expr, to } => return self.eval_float_to_int(expr, *to),
            LirExprKind::FloatToFloat { expr, to } => return self.eval_float_to_float(expr, *to),
            LirExprKind::FloatToBool { expr } => return self.eval_float_to_bool(expr),
            LirExprKind::BoolToInt { expr, to } => return self.eval_bool_to_int(expr, *to),
            LirExprKind::BoolToFloat { expr, to } => return self.eval_bool_to_float(expr, *to),
            LirExprKind::Call { .. } | LirExprKind::CallDynamic { .. } => {
                unreachable!("function call in static initializer")
            }
            LirExprKind::Switch {
                scrutinee,
                arms,
                default,
            } => {
                let tag = self.eval(scrutinee).as_u64() as usize;
                for (arm_tag, body) in arms {
                    if *arm_tag == tag {
                        return self.eval(body);
                    }
                }
                if let Some(default) = default {
                    return self.eval(default);
                }
                unreachable!("no matching switch arm")
            }
        };
        Value {
            kind,
            tp: e.tp.clone(),
        }
    }

    fn eval_var(&mut self, var: &LirVar, tp: &LirType) -> Value {
        let kind = match var {
            LirVar::Local(index) => {
                self.locals[*index]
                    .clone()
                    .unwrap_or_else(|| panic!("use of a local after its scope ended"))
                    .kind
            }
            LirVar::Static(symbol) => self.eval_static(symbol).kind,
            LirVar::Fn(symbol) => ValueKind::Fn(symbol.clone()),
        };
        Value {
            kind,
            tp: tp.clone(),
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
        let lir = driver::lower_static_by_id(self.db, self.loader, id)
            .as_ref()
            .expect("static was resolved");
        let mut nested = Evaluator::new(self.db, self.loader);
        nested.evaluating = self.evaluating.clone();
        nested.evaluating.push(symbol.to_string());
        nested.eval(lir)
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
                Binop::And => ValueKind::Bool(a.as_bool() && b.as_bool()),
                Binop::Or => ValueKind::Bool(a.as_bool() || b.as_bool()),
                Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge => {
                    ValueKind::Bool(compare(op, a.as_bool().partial_cmp(&b.as_bool())))
                }
                _ => unreachable!("invalid boolean operator"),
            },
            LirType::Int(tp) => {
                if matches!(
                    op,
                    Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge
                ) {
                    let ordering = if tp.is_signed() {
                        a.as_i128().partial_cmp(&b.as_i128())
                    } else {
                        a.as_u128().partial_cmp(&b.as_u128())
                    };
                    ValueKind::Bool(compare(op, ordering))
                } else if tp.is_signed() {
                    let x = a.as_i128();
                    let y = b.as_i128();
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
                    let x = a.as_u128();
                    let y = b.as_u128();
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
                let x = a.as_f64();
                let y = b.as_f64();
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
                Binop::Eq => ValueKind::Bool(a.as_ptr() == b.as_ptr()),
                Binop::NEq => ValueKind::Bool(a.as_ptr() != b.as_ptr()),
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
            Unop::Not => ValueKind::Bool(!a.as_bool()),
            Unop::Neg => match &e1.tp {
                LirType::Int(tp) => {
                    if tp.is_signed() {
                        ValueKind::Int(tp.wrap_i128(-a.as_i128()))
                    } else {
                        ValueKind::UInt(tp.wrap_u128(a.as_u128().wrapping_neg()))
                    }
                }
                LirType::Float(ft) => ValueKind::Float(match ft {
                    FloatType::F32 => (-a.as_f64()) as f32 as f64,
                    FloatType::F64 => -a.as_f64(),
                }),
                _ => unreachable!("invalid operand type for negation"),
            },
        };
        Value {
            kind,
            tp: result_tp.clone(),
        }
    }

    fn eval_int_to_int(&mut self, expr: &LirExpr, to: IntType) -> Value {
        let value = self.eval(expr);
        let from = match &expr.tp {
            LirType::Int(from) => *from,
            _ => unreachable!("expected an integer expression"),
        };
        let kind = if from.is_signed() && to.is_signed() {
            ValueKind::Int(to.wrap_i128(value.as_i128()))
        } else if from.is_signed() {
            ValueKind::UInt(to.wrap_u128(value.as_i128() as u128))
        } else if to.is_signed() {
            ValueKind::Int(to.wrap_i128(value.as_u128() as i128))
        } else {
            ValueKind::UInt(to.wrap_u128(value.as_u128()))
        };
        Value {
            kind,
            tp: LirType::Int(to),
        }
    }

    fn eval_int_to_float(&mut self, expr: &LirExpr, to: FloatType) -> Value {
        let value = self.eval(expr);
        let from = match &expr.tp {
            LirType::Int(from) => *from,
            _ => unreachable!("expected an integer expression"),
        };
        let v = if from.is_signed() {
            value.as_i128() as f64
        } else {
            value.as_u128() as f64
        };
        let kind = ValueKind::Float(match to {
            FloatType::F32 => v as f32 as f64,
            FloatType::F64 => v,
        });
        Value {
            kind,
            tp: LirType::Float(to),
        }
    }

    fn eval_int_to_bool(&mut self, expr: &LirExpr) -> Value {
        let value = self.eval(expr);
        Value {
            kind: ValueKind::Bool(value.as_u128() != 0),
            tp: LirType::Bool,
        }
    }

    fn eval_float_to_int(&mut self, expr: &LirExpr, to: IntType) -> Value {
        let value = self.eval(expr);
        let v = value.as_f64();
        let kind = if to.is_signed() {
            ValueKind::Int(to.wrap_i128(v as i128))
        } else {
            ValueKind::UInt(to.wrap_u128(v as u128))
        };
        Value {
            kind,
            tp: LirType::Int(to),
        }
    }

    fn eval_float_to_float(&mut self, expr: &LirExpr, to: FloatType) -> Value {
        let value = self.eval(expr);
        let kind = ValueKind::Float(match to {
            FloatType::F32 => value.as_f64() as f32 as f64,
            FloatType::F64 => value.as_f64(),
        });
        Value {
            kind,
            tp: LirType::Float(to),
        }
    }

    fn eval_float_to_bool(&mut self, expr: &LirExpr) -> Value {
        let value = self.eval(expr);
        Value {
            kind: ValueKind::Bool(value.as_f64() != 0.0),
            tp: LirType::Bool,
        }
    }

    fn eval_bool_to_int(&mut self, expr: &LirExpr, to: IntType) -> Value {
        let value = self.eval(expr);
        let v = if value.as_bool() { 1 } else { 0 };
        let kind = if to.is_signed() {
            ValueKind::Int(v)
        } else {
            ValueKind::UInt(v as u128)
        };
        Value {
            kind,
            tp: LirType::Int(to),
        }
    }

    fn eval_bool_to_float(&mut self, expr: &LirExpr, to: FloatType) -> Value {
        let value = self.eval(expr);
        Value {
            kind: ValueKind::Float(if value.as_bool() { 1.0 } else { 0.0 }),
            tp: LirType::Float(to),
        }
    }

    fn eval_index(&mut self, base: &LirExpr, idx: &LirExpr) -> Value {
        let base_value = self.eval(base);
        let idx_value = self.eval(idx);
        match &base.tp {
            LirType::Array(n, _) => {
                let idx = idx_value.as_u64() as usize;
                assert!(idx < *n, "index out of bounds in static initializer");
                let ValueKind::Array(elems) = base_value.kind else {
                    unreachable!("expected an array value")
                };
                elems[idx].clone()
            }
            LirType::Slice(elem_tp) => {
                let ValueKind::Slice { ptr, byte_len } = base_value.kind else {
                    unreachable!("expected a slice value")
                };
                let idx = idx_value.as_u64() as usize;
                let elem_size = elem_tp.size();
                assert!(
                    idx * elem_size < byte_len as usize,
                    "index out of bounds in static initializer"
                );
                self.read_pointer(&advance_pointer(ptr, idx, elem_tp))
            }
            _ => unreachable!("indexing a non-array/slice"),
        }
    }

    fn eval_index_all(&mut self, base: &LirExpr, result_tp: &LirType) -> Value {
        let kind = match &base.tp {
            LirType::Array(n, elem_tp) => ValueKind::Slice {
                ptr: self.pointer_to_expr(base),
                byte_len: *n as u64 * elem_tp.size() as u64,
            },
            LirType::Slice(_) => {
                let value = self.eval(base);
                return Value {
                    kind: value.kind,
                    tp: result_tp.clone(),
                };
            }
            LirType::Ref(inner) => match inner.as_ref() {
                LirType::Array(n, elem_tp) => {
                    let value = self.eval(base);
                    let ValueKind::Ptr(ptr) = value.kind else {
                        unreachable!("expected a pointer value")
                    };
                    ValueKind::Slice {
                        ptr,
                        byte_len: *n as u64 * elem_tp.size() as u64,
                    }
                }
                _ => unreachable!("indexing a non-array/slice"),
            },
            _ => unreachable!("indexing a non-array/slice"),
        };
        Value {
            kind,
            tp: result_tp.clone(),
        }
    }

    fn eval_slice(&mut self, base: &LirExpr, range: &LirExpr, result_tp: &LirType) -> Value {
        let base_value = self.eval(base);
        let range_value = self.eval(range);
        let (start, end) = range_value.as_range();
        let kind = match &base.tp {
            LirType::Array(n, elem_tp) => {
                let elem_size = elem_tp.size() as u64;
                assert!(
                    start * elem_size <= end * elem_size
                        && end * elem_size <= *n as u64 * elem_size,
                    "slice range out of bounds in static initializer"
                );
                let ptr = self.pointer_to_expr(base);
                let ptr = advance_pointer(ptr, start as usize, elem_tp);
                ValueKind::Slice {
                    ptr,
                    byte_len: (end - start) * elem_size,
                }
            }
            LirType::Slice(elem_tp) => {
                let ValueKind::Slice { ptr, byte_len } = base_value.kind else {
                    unreachable!("expected a slice value")
                };
                let elem_size = elem_tp.size() as u64;
                assert!(
                    start * elem_size <= end * elem_size && end * elem_size <= byte_len,
                    "slice range out of bounds in static initializer"
                );
                let ptr = advance_pointer(ptr, start as usize, elem_tp);
                ValueKind::Slice {
                    ptr,
                    byte_len: (end - start) * elem_size,
                }
            }
            _ => unreachable!("slicing a non-array/slice"),
        };
        Value {
            kind,
            tp: result_tp.clone(),
        }
    }

    fn bind_local(&mut self, index: usize, value: Value) {
        if self.locals.len() <= index {
            self.locals.resize(index + 1, None);
        }
        self.locals[index] = Some(value);
    }

    fn unbind_local(&mut self, index: usize) {
        self.locals[index] = None;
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
                if matches!(base.tp, LirType::Slice(_)) && *index == 2 {
                    return None;
                }
                let delta = field_offset(&base.tp, *index);
                let place = self.eval_place(base).expect("field base is not a place");
                Some(place.push(Access::Field(*index), delta))
            }
            LirExprKind::Index(base, idx) => {
                let idx_value = self.eval(idx);
                let idx = idx_value.as_u64() as usize;
                match &base.tp {
                    LirType::Array(n, elem_tp) => {
                        assert!(idx < *n, "index out of bounds in static initializer");
                        let delta = idx * elem_tp.size();
                        let place = self.eval_place(base).expect("array base is not a place");
                        Some(place.push(Access::Index(idx), delta))
                    }
                    LirType::Slice(elem_tp) => {
                        let value = self.eval(base);
                        let ValueKind::Slice { ptr, byte_len } = value.kind else {
                            unreachable!("expected a slice value")
                        };
                        let elem_size = elem_tp.size();
                        assert!(
                            idx * elem_size < byte_len as usize,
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
        Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge => {
            let (ValueKind::Ptr(pa), ValueKind::Ptr(pb)) = (&a.kind, &b.kind) else {
                unreachable!("cannot compare a pointer with a non-pointer")
            };
            ValueKind::Bool(compare_pointers(op, pa, pb))
        }
        _ => unreachable!("pointer arithmetic is not supported"),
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
