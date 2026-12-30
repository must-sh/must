//! Constant evaluation for `static` initializers.
//!
//! Statics must be initialized with expressions the compiler can evaluate at
//! compile time. The evaluator walks the typed HIR and produces a typed
//! [`Value`]; serialization to bytes and relocations happens later in the
//! lowerer ([`crate::lowerer::serialize_static`]).
//!
//! Locals live in a simulated stack of [`Slot`]s, so pointers to locals work
//! (`let mut x = 42 in let p = &x in *p = 13; x`). A pointer to a local may
//! not escape into the static's final value; the serializer rejects it.
//! Temporaries whose address is taken (array literals, string literals, etc.)
//! are promoted to the static's extra data instead.

use std::collections::HashMap;

use salsa::Database;

use crate::{
    ast::Ident,
    bytecode::{self, Fields, Type as PrimType},
    common::{Binop, Unop},
    driver, hir,
    module::{DefId, ModuleId, ModuleLoader},
    resolve::{self, ValueItem},
    tp::{self, TypeData, TypeId, VarRef},
};

/// A pointer value: an address into a static's data, a promoted temporary,
/// a local slot on the simulated stack, or a raw integer address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pointer {
    /// A pointer into a static's data.
    Static { symbol: String, offset: usize },
    /// A pointer into the current static's extra data (a promoted temporary).
    Extra { index: usize, offset: usize },
    /// A pointer into a local slot on the simulated stack.
    Local { slot: usize, offset: usize },
    /// A raw integer address.
    Int(u64),
}

/// A primitive integer value. `bits` holds the low `tp.size() * 8` bits;
/// signed types are interpreted as two's complement.
#[derive(Debug, Clone, PartialEq)]
pub enum IntValue {
    Bits(u128),
    Ptr(Pointer),
}

/// A compile-time value.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int {
        value: IntValue,
        tp: PrimType,
    },
    Float {
        value: f64,
        tp: PrimType,
    },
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
    /// A one-element pointer.
    Ref(Pointer),
    /// A function pointer.
    Fn(String),
    /// A range `{ start, end }`.
    Range {
        start: u64,
        end: u64,
    },
}

impl Value {
    fn int(bits: u128, tp: PrimType) -> Value {
        Value::Int {
            value: IntValue::Bits(bits),
            tp,
        }
    }

    fn as_bool(&self) -> Result<bool, String> {
        match self {
            Value::Bool(b) => Ok(*b),
            _ => Err("expected a boolean".into()),
        }
    }

    fn as_float(&self) -> Result<f64, String> {
        match self {
            Value::Float { value, .. } => Ok(*value),
            _ => Err("expected a float".into()),
        }
    }

    fn as_u128(&self) -> Result<u128, String> {
        match self {
            Value::Int {
                value: IntValue::Bits(bits),
                tp,
            } => Ok(mask_bits(*bits, *tp)),
            Value::Int {
                value: IntValue::Ptr(_),
                ..
            } => Err("expected an integer, found a pointer".into()),
            _ => Err("expected an integer".into()),
        }
    }

    fn as_i128(&self) -> Result<i128, String> {
        match self {
            Value::Int {
                value: IntValue::Bits(bits),
                tp,
            } => Ok(sign_extend(*bits, *tp)),
            Value::Int {
                value: IntValue::Ptr(_),
                ..
            } => Err("expected an integer, found a pointer".into()),
            _ => Err("expected an integer".into()),
        }
    }

    fn as_u64(&self) -> Result<u64, String> {
        Ok(self.as_u128()? as u64)
    }

    fn from_i128(value: i128, tp: PrimType) -> Result<Value, String> {
        if tp.is_float() || tp == PrimType::Bool {
            return Err(format!("cannot create integer value of type {:?}", tp));
        }
        Ok(Value::int(mask_bits(value as u128, tp), tp))
    }

    fn from_u128(value: u128, tp: PrimType) -> Result<Value, String> {
        if tp.is_float() || tp == PrimType::Bool {
            return Err(format!("cannot create integer value of type {:?}", tp));
        }
        Ok(Value::int(mask_bits(value, tp), tp))
    }

    fn from_float(value: f64, tp: PrimType) -> Result<Value, String> {
        match tp {
            PrimType::Float32 => Ok(Value::Float {
                value: value as f32 as f64,
                tp,
            }),
            PrimType::Float64 => Ok(Value::Float { value, tp }),
            _ => Err(format!(
                "unsupported float type {:?} in static initializer",
                tp
            )),
        }
    }
}

/// Masks `bits` to the width of `tp`.
fn mask_bits(bits: u128, tp: PrimType) -> u128 {
    let size = tp.size() as usize;
    if size >= 16 {
        bits
    } else {
        bits & ((1u128 << (size * 8)) - 1)
    }
}

/// Sign-extends `bits` from the width of `tp` to 128 bits. Unsigned types are
/// zero-extended.
fn sign_extend(bits: u128, tp: PrimType) -> i128 {
    let size = tp.size() as usize;
    let bits = mask_bits(bits, tp);
    if !tp.is_signed() || size >= 16 {
        return bits as i128;
    }
    let shift = 128 - size * 8;
    ((bits << shift) as i128) >> shift
}

/// Expands named types and generic instantiations to their underlying type.
fn resolve_type<'a>(db: &'a dyn Database, loader: ModuleLoader, tp: TypeId<'a>) -> TypeId<'a> {
    tp::expand_type(db, loader, tp).unwrap_or(tp)
}

/// Offsets of the extra values appended after a static's main value.
pub(crate) fn extra_offsets<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    main_tp: TypeId<'a>,
    extra: &[(Value, TypeId<'a>)],
) -> Vec<usize> {
    let mut offset = main_tp.layout(db, loader).size();
    let mut offsets = Vec::with_capacity(extra.len());
    for (_, tp) in extra {
        let layout = tp.layout(db, loader);
        offset = offset.next_multiple_of(layout.align() as usize);
        offsets.push(offset);
        offset += layout.size();
    }
    offsets
}

/// Replaces pointers into a static's extra data with pointers to that static's
/// symbol, so the value can be copied into another static.
fn resolve_extra_pointers(value: &mut Value, extra_offsets: &[usize], symbol: &str) {
    match value {
        Value::Int {
            value: IntValue::Ptr(ptr),
            ..
        } => resolve_pointer(ptr, extra_offsets, symbol),
        Value::Ref(ptr) => resolve_pointer(ptr, extra_offsets, symbol),
        Value::Slice { ptr, .. } => resolve_pointer(ptr, extra_offsets, symbol),
        Value::Struct(values) | Value::Array(values) => {
            for value in values {
                resolve_extra_pointers(value, extra_offsets, symbol);
            }
        }
        Value::Variant { payload, .. } => {
            resolve_extra_pointers(payload, extra_offsets, symbol);
        }
        _ => {}
    }
}

fn resolve_pointer(ptr: &mut Pointer, extra_offsets: &[usize], symbol: &str) {
    if let Pointer::Extra { index, offset } = ptr {
        *ptr = Pointer::Static {
            symbol: symbol.to_string(),
            offset: extra_offsets[*index] + *offset,
        };
    }
}

/// The result of evaluating a `static` initializer: the typed value, its type,
/// and any temporaries promoted to static storage.
pub struct StaticValue<'a> {
    pub value: Value,
    pub tp: TypeId<'a>,
    pub extra: Vec<(Value, TypeId<'a>)>,
}

/// Formats a value for the bytecode IR dump.
pub fn display_value<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &Value,
    tp: TypeId<'a>,
) -> String {
    match value {
        Value::Int {
            value: IntValue::Bits(bits),
            tp: prim,
        } => {
            if prim.is_signed() {
                sign_extend(*bits, *prim).to_string()
            } else {
                mask_bits(*bits, *prim).to_string()
            }
        }
        Value::Bool(b) => b.to_string(),
        Value::Float { value, .. } => value.to_string(),
        Value::Unit => "()".to_string(),
        _ => format!("<{} bytes>", tp.layout(db, loader).size()),
    }
}

/// The byte offset of `field` within a value of type `tp`.
fn field_offset<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    tp: TypeId<'a>,
    field: Ident<'a>,
) -> Result<usize, String> {
    let resolved = resolve_type(db, loader, tp);
    match resolved.data(db) {
        TypeData::Slice(_, _) => match field.text(db).as_str() {
            "ptr" => Ok(0),
            "len" => Ok(8),
            _ => Err(format!("slice has no field `{}`", field.text(db))),
        },
        TypeData::Struct(fields) => {
            let idx = fields
                .iter()
                .position(|(name, _)| *name == field)
                .ok_or_else(|| format!("struct has no field `{}`", field.text(db)))?;
            let layout = tp.layout(db, loader);
            match layout.fields {
                Fields::Struct { fields: offsets } => Ok(offsets[idx].0 as usize),
                _ => Err("struct layout is not a struct".into()),
            }
        }
        _ => Err(format!(
            "field access on non-struct type in static initializer: `{}`",
            field.text(db)
        )),
    }
}

/// Reads a field of a typed value.
fn field_value<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &Value,
    base_tp: TypeId<'a>,
    field: Ident<'a>,
) -> Result<Value, String> {
    let resolved = resolve_type(db, loader, base_tp);
    match resolved.data(db) {
        TypeData::Struct(fields) => {
            let idx = fields
                .iter()
                .position(|(name, _)| *name == field)
                .ok_or_else(|| format!("struct has no field `{}`", field.text(db)))?;
            let Value::Struct(values) = value else {
                return Err("expected a struct value".into());
            };
            values
                .get(idx)
                .cloned()
                .ok_or_else(|| "struct field out of bounds".into())
        }
        TypeData::Slice(..) => {
            let Value::Slice { ptr, len } = value else {
                return Err("expected a slice value".into());
            };
            match field.text(db).as_str() {
                "ptr" => Ok(Value::Int {
                    value: IntValue::Ptr(ptr.clone()),
                    tp: PrimType::UInt64,
                }),
                "len" => Ok(Value::Int {
                    value: IntValue::Bits(*len as u128),
                    tp: PrimType::UInt64,
                }),
                _ => Err(format!("slice has no field `{}`", field.text(db))),
            }
        }
        _ => Err(format!(
            "field access on non-struct type in static initializer: `{}`",
            field.text(db)
        )),
    }
}

/// Reads a sub-value at byte `offset` within a typed value.
fn read_at<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &Value,
    tp: TypeId<'a>,
    offset: usize,
    result_tp: TypeId<'a>,
) -> Result<Value, String> {
    let tp = resolve_type(db, loader, tp);
    if offset == 0 && resolve_type(db, loader, result_tp) == tp {
        return Ok(value.clone());
    }
    match tp.data(db) {
        TypeData::Primitive(_) => {
            if offset != 0 {
                return Err("primitive read at non-zero offset".into());
            }
            Ok(value.clone())
        }
        TypeData::Tuple(tps) => read_struct_at(db, loader, value, &tps, offset, result_tp),
        TypeData::Struct(fields) => {
            let tps: Vec<TypeId> = fields.iter().map(|(_, tp)| *tp).collect();
            read_struct_at(db, loader, value, &tps, offset, result_tp)
        }
        TypeData::Array(n, elem_tp) => {
            let Value::Array(elems) = value else {
                return Err("expected an array value".into());
            };
            let elem_size = elem_tp.layout(db, loader).size();
            if elem_size == 0 {
                return Err("cannot index a zero-sized array element".into());
            }
            let idx = offset / elem_size;
            let rem = offset % elem_size;
            if idx >= n || idx >= elems.len() {
                return Err("array index out of bounds".into());
            }
            read_at(db, loader, &elems[idx], elem_tp, rem, result_tp)
        }
        TypeData::Slice(..) => {
            let Value::Slice { ptr, len } = value else {
                return Err("expected a slice value".into());
            };
            match offset {
                0 => Ok(Value::Int {
                    value: IntValue::Ptr(ptr.clone()),
                    tp: PrimType::UInt64,
                }),
                8 => Ok(Value::Int {
                    value: IntValue::Bits(*len as u128),
                    tp: PrimType::UInt64,
                }),
                _ => Err("slice read out of bounds".into()),
            }
        }
        TypeData::Variant(alts) => {
            let Value::Variant { tag, payload } = value else {
                return Err("expected a variant value".into());
            };
            if offset < 8 {
                return Ok(Value::Int {
                    value: IntValue::Bits(*tag as u128),
                    tp: PrimType::UInt64,
                });
            }
            let payload_offset = match tp.layout(db, loader).fields {
                Fields::Struct { fields } => {
                    fields.get(1).map(|(off, _)| *off as usize).unwrap_or(8)
                }
                _ => return Err("variant layout is not a struct".into()),
            };
            let payload_tp = alts
                .get(*tag)
                .map(|(_, tp)| *tp)
                .ok_or_else(|| "invalid variant tag".to_string())?;
            read_at(
                db,
                loader,
                payload,
                payload_tp,
                offset - payload_offset,
                result_tp,
            )
        }
        TypeData::Ref(..) | TypeData::Fn(_) => {
            if offset != 0 {
                return Err("pointer read at non-zero offset".into());
            }
            Ok(value.clone())
        }
        TypeData::Range => {
            let Value::Range { start, end } = value else {
                return Err("expected a range value".into());
            };
            match offset {
                0 => Ok(Value::Int {
                    value: IntValue::Bits(*start as u128),
                    tp: PrimType::UInt64,
                }),
                8 => Ok(Value::Int {
                    value: IntValue::Bits(*end as u128),
                    tp: PrimType::UInt64,
                }),
                _ => Err("range read out of bounds".into()),
            }
        }
        TypeData::Named(_) | TypeData::NamedApp(..) => {
            unreachable!("resolve_type expands named types")
        }
        TypeData::Error | TypeData::Infer(_) | TypeData::Param(_) => {
            Err("invalid type in static initializer".into())
        }
    }
}

fn read_struct_at<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &Value,
    field_tps: &[TypeId<'a>],
    offset: usize,
    result_tp: TypeId<'a>,
) -> Result<Value, String> {
    if field_tps.is_empty() {
        return if offset == 0 {
            Ok(Value::Unit)
        } else {
            Err("unit read out of bounds".into())
        };
    }
    let Value::Struct(values) = value else {
        return Err("expected a struct value".into());
    };
    let layout = bytecode::Layout::strct(
        &field_tps
            .iter()
            .map(|tp| tp.layout(db, loader))
            .collect::<Vec<_>>(),
    );
    let offsets = match layout.fields {
        Fields::Struct { fields } => fields,
        _ => return Err("struct layout is not a struct".into()),
    };
    for (i, (field_offset, _)) in offsets.iter().enumerate() {
        let field_offset = *field_offset as usize;
        let field_size = field_tps[i].layout(db, loader).size();
        if offset >= field_offset && offset < field_offset + field_size {
            return read_at(
                db,
                loader,
                &values[i],
                field_tps[i],
                offset - field_offset,
                result_tp,
            );
        }
    }
    Err("field read out of bounds".into())
}

/// Writes `new_value` at byte `offset` within a typed value.
fn write_at<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &mut Value,
    tp: TypeId<'a>,
    offset: usize,
    new_value: Value,
    new_tp: TypeId<'a>,
) -> Result<(), String> {
    let tp = resolve_type(db, loader, tp);
    if offset == 0 && resolve_type(db, loader, new_tp) == tp {
        *value = new_value;
        return Ok(());
    }
    match tp.data(db) {
        TypeData::Primitive(_) => {
            if offset != 0 {
                return Err("primitive write at non-zero offset".into());
            }
            *value = new_value;
            Ok(())
        }
        TypeData::Tuple(tps) => write_struct_at(db, loader, value, &tps, offset, new_value, new_tp),
        TypeData::Struct(fields) => {
            let tps: Vec<TypeId> = fields.iter().map(|(_, tp)| *tp).collect();
            write_struct_at(db, loader, value, &tps, offset, new_value, new_tp)
        }
        TypeData::Array(n, elem_tp) => {
            let Value::Array(elems) = value else {
                return Err("expected an array value".into());
            };
            let elem_size = elem_tp.layout(db, loader).size();
            if elem_size == 0 {
                return Err("cannot index a zero-sized array element".into());
            }
            let idx = offset / elem_size;
            let rem = offset % elem_size;
            if idx >= n || idx >= elems.len() {
                return Err("array index out of bounds".into());
            }
            write_at(db, loader, &mut elems[idx], elem_tp, rem, new_value, new_tp)
        }
        TypeData::Slice(..) => {
            let Value::Slice { ptr, len } = value else {
                return Err("expected a slice value".into());
            };
            match offset {
                0 => {
                    *ptr = match new_value {
                        Value::Ref(ptr) => ptr,
                        Value::Int {
                            value: IntValue::Ptr(ptr),
                            ..
                        } => ptr,
                        Value::Int {
                            value: IntValue::Bits(bits),
                            ..
                        } => Pointer::Int(bits as u64),
                        _ => return Err("invalid slice pointer assignment".into()),
                    };
                    Ok(())
                }
                8 => {
                    *len = new_value.as_u64()?;
                    Ok(())
                }
                _ => Err("slice write out of bounds".into()),
            }
        }
        TypeData::Variant(alts) => {
            let Value::Variant { tag, payload } = value else {
                return Err("expected a variant value".into());
            };
            if offset < 8 {
                *tag = new_value.as_u64()? as usize;
                return Ok(());
            }
            let payload_offset = match tp.layout(db, loader).fields {
                Fields::Struct { fields } => {
                    fields.get(1).map(|(off, _)| *off as usize).unwrap_or(8)
                }
                _ => return Err("variant layout is not a struct".into()),
            };
            let payload_tp = alts
                .get(*tag)
                .map(|(_, tp)| *tp)
                .ok_or_else(|| "invalid variant tag".to_string())?;
            write_at(
                db,
                loader,
                payload,
                payload_tp,
                offset - payload_offset,
                new_value,
                new_tp,
            )
        }
        TypeData::Ref(..) | TypeData::Fn(_) => {
            if offset != 0 {
                return Err("pointer write at non-zero offset".into());
            }
            *value = new_value;
            Ok(())
        }
        TypeData::Range => {
            let Value::Range { start, end } = value else {
                return Err("expected a range value".into());
            };
            match offset {
                0 => {
                    *start = new_value.as_u64()?;
                    Ok(())
                }
                8 => {
                    *end = new_value.as_u64()?;
                    Ok(())
                }
                _ => Err("range write out of bounds".into()),
            }
        }
        TypeData::Named(_) | TypeData::NamedApp(..) => {
            unreachable!("resolve_type expands named types")
        }
        TypeData::Error | TypeData::Infer(_) | TypeData::Param(_) => {
            Err("invalid type in static initializer".into())
        }
    }
}

fn write_struct_at<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &mut Value,
    field_tps: &[TypeId<'a>],
    offset: usize,
    new_value: Value,
    new_tp: TypeId<'a>,
) -> Result<(), String> {
    if field_tps.is_empty() {
        return if offset == 0 {
            *value = new_value;
            Ok(())
        } else {
            Err("unit write out of bounds".into())
        };
    }
    let Value::Struct(values) = value else {
        return Err("expected a struct value".into());
    };
    let layout = bytecode::Layout::strct(
        &field_tps
            .iter()
            .map(|tp| tp.layout(db, loader))
            .collect::<Vec<_>>(),
    );
    let offsets = match layout.fields {
        Fields::Struct { fields } => fields,
        _ => return Err("struct layout is not a struct".into()),
    };
    for (i, (field_offset, _)) in offsets.iter().enumerate() {
        let field_offset = *field_offset as usize;
        let field_size = field_tps[i].layout(db, loader).size();
        if offset >= field_offset && offset < field_offset + field_size {
            return write_at(
                db,
                loader,
                &mut values[i],
                field_tps[i],
                offset - field_offset,
                new_value,
                new_tp,
            );
        }
    }
    Err("field write out of bounds".into())
}

/// A local variable's storage on the simulated stack.
struct Slot<'a> {
    value: Value,
    tp: TypeId<'a>,
    alive: bool,
}

/// A lexical scope: local names mapped to slot indices, plus the slots
/// allocated in this scope (marked dead when the scope ends).
struct Scope<'a> {
    bindings: HashMap<Ident<'a>, usize>,
    slots: Vec<usize>,
}

/// A place rooted at a local slot, a static, or promoted extra data.
enum Place {
    Local { slot: usize, offset: usize },
    Static { symbol: String, offset: usize },
    Extra { index: usize, offset: usize },
}

impl Place {
    fn into_pointer(self) -> Pointer {
        match self {
            Place::Local { slot, offset } => Pointer::Local { slot, offset },
            Place::Static { symbol, offset } => Pointer::Static { symbol, offset },
            Place::Extra { index, offset } => Pointer::Extra { index, offset },
        }
    }

    fn add_offset(self, delta: usize) -> Result<Place, String> {
        let add = |offset: usize| {
            offset
                .checked_add(delta)
                .ok_or_else(|| "place offset overflow".to_string())
        };
        Ok(match self {
            Place::Local { slot, offset } => Place::Local {
                slot,
                offset: add(offset)?,
            },
            Place::Static { symbol, offset } => Place::Static {
                symbol,
                offset: add(offset)?,
            },
            Place::Extra { index, offset } => Place::Extra {
                index,
                offset: add(offset)?,
            },
        })
    }
}

fn place_from_pointer(ptr: Pointer) -> Result<Place, String> {
    match ptr {
        Pointer::Local { slot, offset } => Ok(Place::Local { slot, offset }),
        Pointer::Static { symbol, offset } => Ok(Place::Static { symbol, offset }),
        Pointer::Extra { index, offset } => Ok(Place::Extra { index, offset }),
        Pointer::Int(_) => Err("cannot assign through a raw integer address".into()),
    }
}

/// Evaluates one `static` initializer.
struct Evaluator<'a> {
    db: &'a dyn Database,
    loader: ModuleLoader,
    scopes: Vec<Scope<'a>>,
    slots: Vec<Slot<'a>>,
    /// Temporaries promoted to the static's extra data.
    extra: Vec<(Value, TypeId<'a>)>,
    /// Statics currently being evaluated, for cycle detection.
    evaluating: Vec<DefId<'a>>,
    /// Remaining evaluation steps, bounding loops.
    steps: usize,
}

impl<'a> Evaluator<'a> {
    fn new(db: &'a dyn Database, loader: ModuleLoader) -> Self {
        Self {
            db,
            loader,
            scopes: vec![Scope {
                bindings: HashMap::new(),
                slots: vec![],
            }],
            slots: vec![],
            extra: vec![],
            evaluating: vec![],
            steps: 10_000_000,
        }
    }

    fn step(&mut self) -> Result<(), String> {
        if self.steps == 0 {
            return Err(
                "static initializer evaluation exceeded step limit (possible infinite loop)".into(),
            );
        }
        self.steps -= 1;
        Ok(())
    }

    fn push_scope(&mut self) {
        self.scopes.push(Scope {
            bindings: HashMap::new(),
            slots: vec![],
        });
    }

    fn pop_scope(&mut self) {
        if let Some(scope) = self.scopes.pop() {
            for slot in scope.slots {
                self.slots[slot].alive = false;
            }
        }
    }

    fn alloc_slot(&mut self, value: Value, tp: TypeId<'a>) -> usize {
        let slot = self.slots.len();
        self.slots.push(Slot {
            value,
            tp,
            alive: true,
        });
        if let Some(scope) = self.scopes.last_mut() {
            scope.slots.push(slot);
        }
        slot
    }

    fn bind(&mut self, name: Ident<'a>, value: Value, tp: TypeId<'a>) {
        let slot = self.alloc_slot(value, tp);
        if let Some(scope) = self.scopes.last_mut() {
            scope.bindings.insert(name, slot);
        }
    }

    fn lookup(&self, name: Ident<'a>) -> Option<usize> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.bindings.get(&name).copied())
    }

    fn materialize_extra(&mut self, value: Value, tp: TypeId<'a>) -> usize {
        let index = self.extra.len();
        self.extra.push((value, tp));
        index
    }

    fn eval(&mut self, e: &hir::Expr<'a>) -> Result<Value, String> {
        self.step()?;
        let db = self.db;
        let loader = self.loader;
        match &e.kind {
            hir::ExprKind::Int(n) => {
                let prim =
                    e.tp.layout(db, loader)
                        .as_primitive()
                        .ok_or_else(|| "integer literal of non-primitive type".to_string())?;
                if prim.is_float() {
                    Value::from_float(*n as f64, prim)
                } else {
                    Ok(Value::int(*n as u128, prim))
                }
            }
            hir::ExprKind::Float(s) => {
                let f: f64 = s.text(db).parse().unwrap();
                let prim =
                    e.tp.layout(db, loader)
                        .as_primitive()
                        .ok_or_else(|| "float literal of non-primitive type".to_string())?;
                Value::from_float(f, prim)
            }
            hir::ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            hir::ExprKind::Char(c) => Ok(Value::int(*c as u128, PrimType::UInt8)),
            hir::ExprKind::Str(s) => Ok(Value::Array(
                s.text(db)
                    .bytes()
                    .chain(std::iter::once(0))
                    .map(|b| Value::int(b as u128, PrimType::UInt8))
                    .collect(),
            )),
            hir::ExprKind::Binop(op, e1, e2) => self.eval_binop(*op, e1, e2),
            hir::ExprKind::Unop(op, e1) => self.eval_unop(*op, e1),
            hir::ExprKind::Let(pat, init, body) => {
                let value = self.eval(init)?;
                self.push_scope();
                if let Err(err) = self.bind_pattern(pat, value, pat.tp) {
                    self.pop_scope();
                    return Err(err);
                }
                let result = self.eval(body);
                self.pop_scope();
                result
            }
            hir::ExprKind::Var(var_ref) => self.eval_var(*var_ref),
            hir::ExprKind::Call { .. } => Err("function call in static initializer".into()),
            hir::ExprKind::If(cond, th, el) => {
                let cond = self.eval(cond)?;
                if cond.as_bool()? {
                    self.eval(th)
                } else if let Some(el) = el {
                    self.eval(el)
                } else {
                    Ok(Value::Unit)
                }
            }
            hir::ExprKind::While(cond, body) => {
                loop {
                    let cond = self.eval(cond)?;
                    if !cond.as_bool()? {
                        break;
                    }
                    self.eval(body)?;
                }
                Ok(Value::Unit)
            }
            hir::ExprKind::Assign(lhs, rhs) => {
                let rhs_value = self.eval(rhs)?;
                let place = self
                    .eval_place(lhs)?
                    .ok_or_else(|| "invalid assignment target in static initializer".to_string())?;
                self.write_place(place, rhs_value, rhs.tp)?;
                Ok(Value::Unit)
            }
            hir::ExprKind::AddressOf(inner) => self.eval_address_of(inner),
            hir::ExprKind::Deref(inner) => self.eval_deref(inner, e.tp),
            hir::ExprKind::Tuple(exprs) => {
                if exprs.is_empty() {
                    return Ok(Value::Unit);
                }
                let mut values = Vec::with_capacity(exprs.len());
                for expr in exprs {
                    values.push(self.eval(expr)?);
                }
                Ok(Value::Struct(values))
            }
            hir::ExprKind::Seq(e1, e2) => {
                self.eval(e1)?;
                self.eval(e2)
            }
            hir::ExprKind::Struct(fields) => {
                if fields.is_empty() {
                    return Ok(Value::Unit);
                }
                let mut values = Vec::with_capacity(fields.len());
                for (_, expr) in fields {
                    values.push(self.eval(expr)?);
                }
                Ok(Value::Struct(values))
            }
            hir::ExprKind::Variant { tag_index, payload } => {
                let payload = self.eval(payload)?;
                Ok(Value::Variant {
                    tag: *tag_index,
                    payload: Box::new(payload),
                })
            }
            hir::ExprKind::Field { base, field } => {
                let base_value = self.eval(base)?;
                field_value(db, loader, &base_value, base.tp, *field)
            }
            hir::ExprKind::Array(exprs) => {
                if exprs.is_empty() {
                    return Ok(Value::Unit);
                }
                let mut values = Vec::with_capacity(exprs.len());
                for expr in exprs {
                    values.push(self.eval(expr)?);
                }
                Ok(Value::Array(values))
            }
            hir::ExprKind::ArrayRepeat(expr, n) => {
                let value = self.eval(expr)?;
                Ok(Value::Array(vec![value; *n]))
            }
            hir::ExprKind::Index(base, idx) => self.eval_index(base, idx, e.tp),
            hir::ExprKind::Range(start, end) => {
                let start = self.eval(start)?.as_u64()?;
                let end = self.eval(end)?.as_u64()?;
                Ok(Value::Range { start, end })
            }
            hir::ExprKind::Cast { expr, to } => self.eval_cast(expr, *to),
            hir::ExprKind::Match { scrutinee, arms } => self.eval_match(scrutinee, arms),
            hir::ExprKind::Error => Err("error expression in static initializer".into()),
        }
    }

    fn eval_var(&mut self, var_ref: VarRef<'a>) -> Result<Value, String> {
        match var_ref {
            VarRef::Local(name) => {
                let slot = self.lookup(name).ok_or_else(|| {
                    format!(
                        "unbound local `{}` in static initializer",
                        name.text(self.db)
                    )
                })?;
                let slot = &self.slots[slot];
                if !slot.alive {
                    return Err(format!(
                        "use of local `{}` after its scope ended",
                        name.text(self.db)
                    ));
                }
                Ok(slot.value.clone())
            }
            VarRef::Global(id) => match resolve::value_by_id(self.db, self.loader, id) {
                Some(ValueItem::Function { symbol, .. }) => Ok(Value::Fn(symbol)),
                Some(ValueItem::Static { .. }) => Ok(self.eval_static(id)?.value),
                None => Err(format!(
                    "unresolved global `{}` in static initializer",
                    id.qualified.text(self.db)
                )),
            },
        }
    }

    /// Evaluates another static's initializer (with cycle detection).
    fn eval_static(&mut self, id: DefId<'a>) -> Result<StaticValue<'a>, String> {
        if self.evaluating.contains(&id) {
            return Err(format!(
                "cyclic static initializer involving `{}`",
                id.qualified.text(self.db)
            ));
        }
        let hir_static = driver::type_check_static_by_id(self.db, self.loader, id)
            .clone()
            .ok_or_else(|| format!("static `{}` was not resolved", id.qualified.text(self.db)))?;
        let symbol = match resolve::value_by_id(self.db, self.loader, id) {
            Some(ValueItem::Static { symbol, .. }) => symbol,
            _ => return Err(format!("`{}` is not a static", id.qualified.text(self.db))),
        };
        let mut nested = Evaluator::new(self.db, self.loader);
        nested.evaluating = self.evaluating.clone();
        nested.evaluating.push(id);
        let mut value = nested.eval(&hir_static.value)?;
        let extra = nested.extra;
        let offsets = extra_offsets(self.db, self.loader, hir_static.value.tp, &extra);
        resolve_extra_pointers(&mut value, &offsets, &symbol);
        Ok(StaticValue {
            value,
            tp: hir_static.value.tp,
            extra,
        })
    }

    fn eval_binop(
        &mut self,
        op: Binop,
        e1: &hir::Expr<'a>,
        e2: &hir::Expr<'a>,
    ) -> Result<Value, String> {
        let a = self.eval(e1)?;
        let b = self.eval(e2)?;
        let prim = e1
            .tp
            .layout(self.db, self.loader)
            .as_primitive()
            .ok_or_else(|| format!("non-primitive operand to `{op}` in static initializer"))?;
        match op {
            Binop::And => Ok(Value::Bool(a.as_bool()? && b.as_bool()?)),
            Binop::Or => Ok(Value::Bool(a.as_bool()? || b.as_bool()?)),
            Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge => {
                Ok(Value::Bool(compare_values(op, &a, &b, prim)?))
            }
            Binop::Add | Binop::Sub | Binop::Mul | Binop::Div | Binop::Mod => {
                eval_arith(op, &a, &b, prim)
            }
        }
    }

    fn eval_unop(&mut self, op: Unop, e1: &hir::Expr<'a>) -> Result<Value, String> {
        let a = self.eval(e1)?;
        match op {
            Unop::Not => Ok(Value::Bool(!a.as_bool()?)),
            Unop::Neg => {
                let prim = e1
                    .tp
                    .layout(self.db, self.loader)
                    .as_primitive()
                    .ok_or_else(|| {
                        "non-primitive operand to negation in static initializer".to_string()
                    })?;
                if prim.is_float() {
                    let x = a.as_float()?;
                    Value::from_float(-x, prim)
                } else if prim.is_signed() {
                    let x = a.as_i128()?;
                    Value::from_i128(x.wrapping_neg(), prim)
                } else {
                    let x = a.as_u128()?;
                    Value::from_u128(x.wrapping_neg(), prim)
                }
            }
        }
    }

    fn eval_address_of(&mut self, inner: &hir::Expr<'a>) -> Result<Value, String> {
        let ptr = self.pointer_to_expr(inner)?;
        Ok(Value::Ref(ptr))
    }

    fn eval_deref(&mut self, inner: &hir::Expr<'a>, tp: TypeId<'a>) -> Result<Value, String> {
        let value = self.eval(inner)?;
        match value {
            Value::Ref(ptr) => self.read_pointer(&ptr, 0, tp),
            _ => Err("dereferencing a non-pointer in static initializer".into()),
        }
    }

    /// Evaluates an expression to a pointer to its storage. Places use their
    /// existing storage; temporaries are promoted to the static's extra data.
    fn pointer_to_expr(&mut self, expr: &hir::Expr<'a>) -> Result<Pointer, String> {
        match self.eval_place(expr)? {
            Some(place) => Ok(place.into_pointer()),
            None => {
                let value = self.eval(expr)?;
                let index = self.materialize_extra(value, expr.tp);
                Ok(Pointer::Extra { index, offset: 0 })
            }
        }
    }

    /// Evaluates an expression to a place, or `None` if it is a temporary.
    fn eval_place(&mut self, e: &hir::Expr<'a>) -> Result<Option<Place>, String> {
        match &e.kind {
            hir::ExprKind::Var(var_ref) => match var_ref {
                VarRef::Local(name) => {
                    let slot = self.lookup(*name).ok_or_else(|| {
                        format!(
                            "unbound local `{}` in static initializer",
                            name.text(self.db)
                        )
                    })?;
                    Ok(Some(Place::Local { slot, offset: 0 }))
                }
                VarRef::Global(id) => match resolve::value_by_id(self.db, self.loader, *id) {
                    Some(ValueItem::Static { symbol, .. }) => {
                        Ok(Some(Place::Static { symbol, offset: 0 }))
                    }
                    Some(ValueItem::Function { .. }) => Ok(None),
                    None => Err(format!(
                        "unresolved global `{}` in static initializer",
                        id.qualified.text(self.db)
                    )),
                },
            },
            hir::ExprKind::Field { base, field } => {
                let offset = field_offset(self.db, self.loader, base.tp, *field)?;
                match self.eval_place(base)? {
                    Some(place) => Ok(Some(place.add_offset(offset)?)),
                    None => {
                        let base_value = self.eval(base)?;
                        let index = self.materialize_extra(base_value, base.tp);
                        Ok(Some(Place::Extra { index, offset }))
                    }
                }
            }
            hir::ExprKind::Index(base, idx) => {
                let base_tp = resolve_type(self.db, self.loader, base.tp);
                let idx_value = self.eval(idx)?;
                let idx = idx_value.as_u64()? as usize;
                match base_tp.data(self.db) {
                    TypeData::Array(n, elem_tp) => {
                        if idx >= n {
                            return Err("index out of bounds".into());
                        }
                        let elem_size = elem_tp.layout(self.db, self.loader).size();
                        let offset = idx * elem_size;
                        match self.eval_place(base)? {
                            Some(place) => Ok(Some(place.add_offset(offset)?)),
                            None => {
                                let base_value = self.eval(base)?;
                                let index = self.materialize_extra(base_value, base.tp);
                                Ok(Some(Place::Extra { index, offset }))
                            }
                        }
                    }
                    TypeData::Slice(elem_tp, _) => {
                        let base_value = self.eval(base)?;
                        let Value::Slice { ptr, len } = base_value else {
                            return Err("expected a slice value".into());
                        };
                        if idx >= len as usize {
                            return Err("index out of bounds".into());
                        }
                        let elem_size = elem_tp.layout(self.db, self.loader).size();
                        let ptr = adjust_pointer(&ptr, (idx * elem_size) as i64)?;
                        Ok(Some(place_from_pointer(ptr)?))
                    }
                    _ => Err("indexing a non-array/slice in static initializer".into()),
                }
            }
            hir::ExprKind::Deref(inner) => {
                let value = self.eval(inner)?;
                match value {
                    Value::Ref(ptr) => Ok(Some(place_from_pointer(ptr)?)),
                    _ => Err("dereferencing a non-pointer in static initializer".into()),
                }
            }
            _ => Ok(None),
        }
    }

    fn write_place(
        &mut self,
        place: Place,
        value: Value,
        value_tp: TypeId<'a>,
    ) -> Result<(), String> {
        let db = self.db;
        let loader = self.loader;
        match place {
            Place::Local { slot, offset } => {
                let slot = &mut self.slots[slot];
                if !slot.alive {
                    return Err("use of a local after its scope ended".into());
                }
                write_at(
                    db,
                    loader,
                    &mut slot.value,
                    slot.tp,
                    offset,
                    value,
                    value_tp,
                )
            }
            Place::Extra { index, offset } => {
                let (value_slot, tp) = &mut self.extra[index];
                write_at(db, loader, value_slot, *tp, offset, value, value_tp)
            }
            Place::Static { .. } => Err("cannot assign to a static in a static initializer".into()),
        }
    }

    /// Reads a typed value at `offset` from the memory pointed to by `ptr`.
    fn read_pointer(
        &mut self,
        ptr: &Pointer,
        offset: usize,
        tp: TypeId<'a>,
    ) -> Result<Value, String> {
        let db = self.db;
        let loader = self.loader;
        match ptr {
            Pointer::Local { slot, offset: base } => {
                let slot = &self.slots[*slot];
                if !slot.alive {
                    return Err("use of a local after its scope ended".into());
                }
                read_at(db, loader, &slot.value, slot.tp, base + offset, tp)
            }
            Pointer::Extra {
                index,
                offset: base,
            } => {
                let (value, extra_tp) = &self.extra[*index];
                read_at(db, loader, value, *extra_tp, base + offset, tp)
            }
            Pointer::Static {
                symbol,
                offset: base,
            } => {
                let id = self
                    .find_static_by_symbol(symbol)
                    .ok_or_else(|| format!("unknown static symbol `{symbol}`"))?;
                let sv = self.eval_static(id)?;
                let main_size = sv.tp.layout(db, loader).size();
                let addr = base + offset;
                if addr < main_size {
                    read_at(db, loader, &sv.value, sv.tp, addr, tp)
                } else {
                    let offsets = extra_offsets(db, loader, sv.tp, &sv.extra);
                    for (i, (value, extra_tp)) in sv.extra.iter().enumerate() {
                        let start = offsets[i];
                        let size = extra_tp.layout(db, loader).size();
                        if addr >= start && addr < start + size {
                            return read_at(db, loader, value, *extra_tp, addr - start, tp);
                        }
                    }
                    Err("pointer offset out of bounds".into())
                }
            }
            Pointer::Int(_) => {
                Err("cannot dereference a raw integer address in a static initializer".into())
            }
        }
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

    fn eval_index(
        &mut self,
        base: &hir::Expr<'a>,
        idx: &hir::Expr<'a>,
        result_tp: TypeId<'a>,
    ) -> Result<Value, String> {
        let base_tp = resolve_type(self.db, self.loader, base.tp);
        let idx_value = self.eval(idx)?;
        let is_range = matches!(
            resolve_type(self.db, self.loader, idx.tp).data(self.db),
            TypeData::Range
        );
        match base_tp.data(self.db) {
            TypeData::Array(n, elem_tp) => {
                let elem_size = elem_tp.layout(self.db, self.loader).size();
                if is_range {
                    let Value::Range { start, end } = idx_value else {
                        return Err("expected a range".into());
                    };
                    if start > end || end > n as u64 {
                        return Err("slice range out of bounds".into());
                    }
                    let ptr = self.pointer_to_expr(base)?;
                    let ptr = adjust_pointer(&ptr, (start as usize * elem_size) as i64)?;
                    Ok(Value::Slice {
                        ptr,
                        len: end - start,
                    })
                } else {
                    let idx = idx_value.as_u64()? as usize;
                    if idx >= n {
                        return Err("index out of bounds".into());
                    }
                    let base_value = self.eval(base)?;
                    let Value::Array(elems) = base_value else {
                        return Err("expected an array value".into());
                    };
                    elems
                        .get(idx)
                        .cloned()
                        .ok_or_else(|| "index out of bounds".into())
                }
            }
            TypeData::Slice(elem_tp, _) => {
                let elem_size = elem_tp.layout(self.db, self.loader).size();
                let base_value = self.eval(base)?;
                let Value::Slice { ptr, len } = base_value else {
                    return Err("expected a slice value".into());
                };
                if is_range {
                    let Value::Range { start, end } = idx_value else {
                        return Err("expected a range".into());
                    };
                    if start > end || end > len {
                        return Err("slice range out of bounds".into());
                    }
                    let ptr = adjust_pointer(&ptr, (start as usize * elem_size) as i64)?;
                    Ok(Value::Slice {
                        ptr,
                        len: end - start,
                    })
                } else {
                    let idx = idx_value.as_u64()? as usize;
                    if idx >= len as usize {
                        return Err("index out of bounds".into());
                    }
                    self.read_pointer(&ptr, idx * elem_size, result_tp)
                }
            }
            _ => Err("indexing a non-array/slice in static initializer".into()),
        }
    }

    fn eval_cast(&mut self, expr: &hir::Expr<'a>, to: TypeId<'a>) -> Result<Value, String> {
        let from_tp = resolve_type(self.db, self.loader, expr.tp);
        let to_tp = resolve_type(self.db, self.loader, to);
        match (from_tp.data(self.db), to_tp.data(self.db)) {
            (TypeData::Array(n, _), TypeData::Slice(..)) => {
                let ptr = self.pointer_to_expr(expr)?;
                Ok(Value::Slice { ptr, len: n as u64 })
            }
            (TypeData::Ref(inner, _), TypeData::Slice(..)) => {
                let n = match resolve_type(self.db, self.loader, inner).data(self.db) {
                    TypeData::Array(n, _) => n,
                    _ => return Err("invalid reference-to-slice cast".into()),
                };
                let value = self.eval(expr)?;
                let Value::Ref(ptr) = value else {
                    return Err("expected a reference value".into());
                };
                Ok(Value::Slice { ptr, len: n as u64 })
            }
            (TypeData::Struct(..), TypeData::Slice(..)) => {
                let value = self.eval(expr)?;
                let Value::Struct(fields) = value else {
                    return Err("expected a struct value".into());
                };
                let [ptr_value, len_value] = fields.as_slice() else {
                    return Err("invalid struct-to-slice cast".into());
                };
                let ptr = match ptr_value {
                    Value::Ref(ptr) => ptr.clone(),
                    Value::Int {
                        value: IntValue::Ptr(ptr),
                        ..
                    } => ptr.clone(),
                    _ => return Err("invalid struct-to-slice cast".into()),
                };
                let len = len_value.as_u64()?;
                Ok(Value::Slice { ptr, len })
            }
            (TypeData::Slice(..), TypeData::Slice(..)) | (TypeData::Ref(..), TypeData::Ref(..)) => {
                self.eval(expr)
            }
            (TypeData::Primitive(f), TypeData::Primitive(t)) => {
                let value = self.eval(expr)?;
                cast_primitive(value, f, t)
            }
            _ => Err(format!(
                "unsupported cast in static initializer: `{}` to `{}`",
                from_tp.to_string(self.db),
                to_tp.to_string(self.db)
            )),
        }
    }

    fn eval_match(
        &mut self,
        scrutinee: &hir::Expr<'a>,
        arms: &[hir::MatchArm<'a>],
    ) -> Result<Value, String> {
        let scrut = self.eval(scrutinee)?;
        let Value::Variant { tag, payload } = &scrut else {
            return Err("match on a non-variant in static initializer".into());
        };
        let scrut_tp = resolve_type(self.db, self.loader, scrutinee.tp);
        let alts = match scrut_tp.data(self.db) {
            TypeData::Variant(alts) => alts,
            _ => return Err("match on a non-variant in static initializer".into()),
        };
        for arm in arms {
            match &arm.pat.kind {
                hir::PatternKind::Variant {
                    tag_index,
                    payload: sub,
                } => {
                    if *tag == *tag_index {
                        self.push_scope();
                        if let Some(sub) = sub {
                            let payload_tp = alts
                                .get(*tag_index)
                                .map(|(_, tp)| *tp)
                                .unwrap_or_else(|| TypeData::unit(self.db));
                            if let Err(err) =
                                self.bind_pattern(sub, (**payload).clone(), payload_tp)
                            {
                                self.pop_scope();
                                return Err(err);
                            }
                        }
                        let result = self.eval(&arm.body);
                        self.pop_scope();
                        return result;
                    }
                }
                _ => {
                    self.push_scope();
                    if let Err(err) = self.bind_pattern(&arm.pat, scrut.clone(), scrutinee.tp) {
                        self.pop_scope();
                        return Err(err);
                    }
                    let result = self.eval(&arm.body);
                    self.pop_scope();
                    return result;
                }
            }
        }
        Err("no matching match arm in static initializer".into())
    }

    fn bind_pattern(
        &mut self,
        pat: &hir::Pattern<'a>,
        value: Value,
        tp: TypeId<'a>,
    ) -> Result<(), String> {
        match &pat.kind {
            hir::PatternKind::Wildcard => Ok(()),
            hir::PatternKind::Var(name, _) => {
                self.bind(*name, value, tp);
                Ok(())
            }
            hir::PatternKind::Tuple(pats) => {
                if pats.is_empty() {
                    return Ok(());
                }
                let Value::Struct(values) = value else {
                    return Err("tuple pattern matched against a non-tuple value".into());
                };
                if values.len() != pats.len() {
                    return Err("tuple pattern arity mismatch".into());
                }
                for (sub, value) in pats.iter().zip(values) {
                    self.bind_pattern(sub, value, sub.tp)?;
                }
                Ok(())
            }
            hir::PatternKind::Variant { .. } => {
                Err("variant pattern outside match in static initializer".into())
            }
            hir::PatternKind::Error => Err("error pattern in static initializer".into()),
        }
    }
}

/// Compares two values according to `op`, given their ordering.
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

fn as_pointer(value: &Value) -> Option<&Pointer> {
    match value {
        Value::Ref(ptr) => Some(ptr),
        Value::Int {
            value: IntValue::Ptr(ptr),
            ..
        } => Some(ptr),
        _ => None,
    }
}

fn compare_pointers(op: Binop, a: &Pointer, b: &Pointer) -> Result<bool, String> {
    match op {
        Binop::Eq => Ok(a == b),
        Binop::NEq => Ok(a != b),
        _ => {
            let ordering = match (a, b) {
                (
                    Pointer::Static {
                        symbol: s1,
                        offset: o1,
                    },
                    Pointer::Static {
                        symbol: s2,
                        offset: o2,
                    },
                ) if s1 == s2 => o1.partial_cmp(o2),
                (
                    Pointer::Local {
                        slot: s1,
                        offset: o1,
                    },
                    Pointer::Local {
                        slot: s2,
                        offset: o2,
                    },
                ) if s1 == s2 => o1.partial_cmp(o2),
                (
                    Pointer::Extra {
                        index: i1,
                        offset: o1,
                    },
                    Pointer::Extra {
                        index: i2,
                        offset: o2,
                    },
                ) if i1 == i2 => o1.partial_cmp(o2),
                (Pointer::Int(a), Pointer::Int(b)) => a.partial_cmp(b),
                _ => return Err("cannot order pointers with different bases".into()),
            };
            Ok(compare(op, ordering))
        }
    }
}

fn compare_values(op: Binop, a: &Value, b: &Value, prim: PrimType) -> Result<bool, String> {
    if let (Value::Fn(sa), Value::Fn(sb)) = (a, b) {
        return Ok(compare(op, sa.partial_cmp(sb)));
    }
    if let Some(pa) = as_pointer(a) {
        if let Some(pb) = as_pointer(b) {
            return compare_pointers(op, pa, pb);
        }
        if let Pointer::Int(addr) = pa {
            let other = b.as_u128()? as u64;
            return Ok(compare(op, addr.partial_cmp(&other)));
        }
        return Err("cannot compare a symbolic pointer with an integer".into());
    }
    if let Some(pb) = as_pointer(b) {
        if let Pointer::Int(addr) = pb {
            let other = a.as_u128()? as u64;
            return Ok(compare(op, other.partial_cmp(addr)));
        }
        return Err("cannot compare an integer with a symbolic pointer".into());
    }
    if prim.is_float() {
        let x = a.as_float()?;
        let y = b.as_float()?;
        return Ok(compare(op, x.partial_cmp(&y)));
    }
    if prim == PrimType::Bool {
        let x = a.as_bool()?;
        let y = b.as_bool()?;
        return Ok(compare(op, x.partial_cmp(&y)));
    }
    if prim.is_signed() {
        let x = a.as_i128()?;
        let y = b.as_i128()?;
        return Ok(compare(op, x.partial_cmp(&y)));
    }
    let x = a.as_u128()?;
    let y = b.as_u128()?;
    Ok(compare(op, x.partial_cmp(&y)))
}

fn eval_arith(op: Binop, a: &Value, b: &Value, prim: PrimType) -> Result<Value, String> {
    if prim.is_float() {
        let x = a.as_float()?;
        let y = b.as_float()?;
        let r = match op {
            Binop::Add => x + y,
            Binop::Sub => x - y,
            Binop::Mul => x * y,
            Binop::Div => x / y,
            Binop::Mod => return Err("float remainder in static initializer".into()),
            _ => unreachable!(),
        };
        return Value::from_float(r, prim);
    }
    if prim == PrimType::Bool {
        return Err("arithmetic on booleans in static initializer".into());
    }
    let a_ptr = match a {
        Value::Int {
            value: IntValue::Ptr(p),
            ..
        } => Some(p),
        _ => None,
    };
    let b_ptr = match b {
        Value::Int {
            value: IntValue::Ptr(p),
            ..
        } => Some(p),
        _ => None,
    };
    match (a_ptr, b_ptr) {
        (Some(p), None) => {
            let delta = i64::try_from(b.as_i128()?)
                .map_err(|_| "pointer offset out of range".to_string())?;
            pointer_arith(op, p, delta, prim)
        }
        (None, Some(p)) => {
            if op != Binop::Add {
                return Err("invalid pointer arithmetic".into());
            }
            let delta = i64::try_from(a.as_i128()?)
                .map_err(|_| "pointer offset out of range".to_string())?;
            pointer_arith(op, p, delta, prim)
        }
        (Some(p), Some(q)) => {
            if op != Binop::Sub {
                return Err("invalid pointer arithmetic".into());
            }
            let diff = pointer_diff(p, q)?;
            Value::from_i128(diff as i128, prim)
        }
        (None, None) => {
            if prim.is_signed() {
                let x = a.as_i128()?;
                let y = b.as_i128()?;
                let r = match op {
                    Binop::Add => x.wrapping_add(y),
                    Binop::Sub => x.wrapping_sub(y),
                    Binop::Mul => x.wrapping_mul(y),
                    Binop::Div => {
                        if y == 0 {
                            return Err("division by zero in static initializer".into());
                        }
                        x.wrapping_div(y)
                    }
                    Binop::Mod => {
                        if y == 0 {
                            return Err("remainder by zero in static initializer".into());
                        }
                        x.wrapping_rem(y)
                    }
                    _ => unreachable!(),
                };
                Value::from_i128(r, prim)
            } else {
                let x = a.as_u128()?;
                let y = b.as_u128()?;
                let r = match op {
                    Binop::Add => x.wrapping_add(y),
                    Binop::Sub => x.wrapping_sub(y),
                    Binop::Mul => x.wrapping_mul(y),
                    Binop::Div => {
                        if y == 0 {
                            return Err("division by zero in static initializer".into());
                        }
                        x / y
                    }
                    Binop::Mod => {
                        if y == 0 {
                            return Err("remainder by zero in static initializer".into());
                        }
                        x % y
                    }
                    _ => unreachable!(),
                };
                Value::from_u128(r, prim)
            }
        }
    }
}

fn pointer_arith(op: Binop, ptr: &Pointer, delta: i64, prim: PrimType) -> Result<Value, String> {
    if prim.size() != 8 {
        return Err("pointer arithmetic requires a 64-bit integer type".into());
    }
    let delta = match op {
        Binop::Add => delta,
        Binop::Sub => delta
            .checked_neg()
            .ok_or_else(|| "pointer offset overflow".to_string())?,
        _ => return Err("invalid pointer arithmetic".into()),
    };
    let new_ptr = adjust_pointer(ptr, delta)?;
    Ok(Value::Int {
        value: IntValue::Ptr(new_ptr),
        tp: prim,
    })
}

fn pointer_diff(a: &Pointer, b: &Pointer) -> Result<i64, String> {
    match (a, b) {
        (
            Pointer::Static {
                symbol: s1,
                offset: o1,
            },
            Pointer::Static {
                symbol: s2,
                offset: o2,
            },
        ) if s1 == s2 => Ok(*o1 as i64 - *o2 as i64),
        (
            Pointer::Local {
                slot: s1,
                offset: o1,
            },
            Pointer::Local {
                slot: s2,
                offset: o2,
            },
        ) if s1 == s2 => Ok(*o1 as i64 - *o2 as i64),
        (
            Pointer::Extra {
                index: i1,
                offset: o1,
            },
            Pointer::Extra {
                index: i2,
                offset: o2,
            },
        ) if i1 == i2 => Ok(*o1 as i64 - *o2 as i64),
        (Pointer::Int(a), Pointer::Int(b)) => Ok(*a as i64 - *b as i64),
        _ => Err("cannot subtract pointers with different bases".into()),
    }
}

fn adjust_pointer(ptr: &Pointer, delta: i64) -> Result<Pointer, String> {
    Ok(match ptr {
        Pointer::Static { symbol, offset } => Pointer::Static {
            symbol: symbol.clone(),
            offset: add_offset(*offset, delta)?,
        },
        Pointer::Local { slot, offset } => Pointer::Local {
            slot: *slot,
            offset: add_offset(*offset, delta)?,
        },
        Pointer::Extra { index, offset } => Pointer::Extra {
            index: *index,
            offset: add_offset(*offset, delta)?,
        },
        Pointer::Int(addr) => {
            let new = if delta >= 0 {
                addr.checked_add(delta as u64)
            } else {
                addr.checked_sub(delta.unsigned_abs())
            };
            Pointer::Int(new.ok_or_else(|| "pointer address overflow".to_string())?)
        }
    })
}

fn add_offset(offset: usize, delta: i64) -> Result<usize, String> {
    if delta >= 0 {
        offset
            .checked_add(delta as usize)
            .ok_or_else(|| "pointer offset overflow".to_string())
    } else {
        offset
            .checked_sub(delta.unsigned_abs() as usize)
            .ok_or_else(|| "pointer offset underflow".to_string())
    }
}

fn cast_primitive(value: Value, from: PrimType, to: PrimType) -> Result<Value, String> {
    if from == to {
        return Ok(value);
    }
    if let Value::Int {
        value: IntValue::Ptr(ptr),
        ..
    } = &value
    {
        if to.is_float() || to == PrimType::Bool {
            return Err("cannot cast a pointer to a float or bool".into());
        }
        if to.size() != 8 {
            return Err("cannot cast a pointer to a non-64-bit integer".into());
        }
        return Ok(Value::Int {
            value: IntValue::Ptr(ptr.clone()),
            tp: to,
        });
    }
    if from.is_float() {
        let x = value.as_float()?;
        if to.is_float() {
            return Value::from_float(x, to);
        }
        if to == PrimType::Bool {
            return Ok(Value::Bool(x != 0.0));
        }
        if to.is_signed() {
            return Value::from_i128(x as i128, to);
        }
        return Value::from_u128(x as u128, to);
    }
    if to.is_float() {
        let x = if from == PrimType::Bool {
            if value.as_bool()? { 1.0 } else { 0.0 }
        } else if from.is_signed() {
            value.as_i128()? as f64
        } else {
            value.as_u128()? as f64
        };
        return Value::from_float(x, to);
    }
    if to == PrimType::Bool {
        if from == PrimType::Bool {
            return Ok(value);
        }
        return Ok(Value::Bool(value.as_u128()? != 0));
    }
    if from == PrimType::Bool {
        let b = value.as_bool()?;
        return Value::from_u128(b as u128, to);
    }
    if to.is_signed() {
        let x = if from.is_signed() {
            value.as_i128()?
        } else {
            value.as_u128()? as i128
        };
        Value::from_i128(x, to)
    } else {
        let x = if from.is_signed() {
            value.as_i128()? as u128
        } else {
            value.as_u128()?
        };
        Value::from_u128(x, to)
    }
}

/// Evaluates a `static` initializer to a typed value.
///
/// # Errors
///
/// Returns an error on an expression form that cannot be evaluated at compile
/// time (e.g. a cyclic static reference or an out-of-bounds index). Function
/// calls are rejected earlier by the type checker.
pub fn eval_expr<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    e: &hir::Expr<'a>,
) -> Result<StaticValue<'a>, String> {
    let mut evaluator = Evaluator::new(db, loader);
    let value = evaluator.eval(e)?;
    Ok(StaticValue {
        value,
        tp: e.tp,
        extra: evaluator.extra,
    })
}
