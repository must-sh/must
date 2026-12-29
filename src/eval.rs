//! Constant evaluation for `static` initializers.
//!
//! Statics must be initialized with expressions the compiler can evaluate at
//! compile time. The evaluator walks the typed HIR and produces a [`Value`]:
//! raw little-endian bytes plus relocations for addresses of functions and
//! other statics. Most expression forms are supported — literals, arithmetic,
//! comparisons, `let` bindings, `if`, `while`, `match`, structs, tuples,
//! arrays, variants, field/index access, casts, and references to functions
//! and other statics. Function calls are rejected by the type checker.

use std::collections::HashMap;

use salsa::Database;

use crate::{
    ast::Ident,
    bytecode::{Fields, Type as PrimType},
    common::{Binop, Unop},
    driver, hir,
    module::{DefId, ModuleId, ModuleLoader},
    resolve::{self, ValueItem},
    tp::{self, TypeData, TypeId, VarRef},
};

/// A relocation to be applied to a static's bytes at link time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Reloc {
    /// Byte offset within the static's data.
    pub offset: usize,
    /// Symbol name of the function or static whose address is written at
    /// `offset`.
    pub symbol: String,
    /// Addend added to the symbol's address.
    pub addend: i64,
}

/// A statically evaluated value.
#[derive(Debug, Clone)]
pub enum Value {
    /// A 64-bit integer (kept as a number so the IR dump stays readable).
    UInt(u64),
    /// Raw little-endian bytes of a composite (or non-64-bit) value.
    Bytes(Vec<u8>),
    /// Raw bytes plus address relocations (e.g. a struct holding a function
    /// pointer or a pointer to another static).
    Reloc { bytes: Vec<u8>, relocs: Vec<Reloc> },
}

impl Value {
    fn composite(bytes: Vec<u8>, relocs: Vec<Reloc>) -> Self {
        if relocs.is_empty() {
            Value::Bytes(bytes)
        } else {
            Value::Reloc { bytes, relocs }
        }
    }

    /// The value's little-endian byte representation, used to define the
    /// global in the object file.
    pub(crate) fn as_bytes(&self) -> Box<[u8]> {
        match self {
            Value::UInt(n) => Box::new(n.to_le_bytes()),
            Value::Bytes(bytes) => bytes.clone().into_boxed_slice(),
            Value::Reloc { bytes, .. } => bytes.clone().into_boxed_slice(),
        }
    }

    /// Address relocations to apply to the bytes.
    pub(crate) fn relocs(&self) -> &[Reloc] {
        match self {
            Value::Reloc { relocs, .. } => relocs,
            _ => &[],
        }
    }

    /// The value's bytes as a slice, without allocating.
    fn bytes(&self) -> Vec<u8> {
        self.as_bytes().into_vec()
    }

    /// Reads the low 8 bytes as an unsigned integer (zero-extending shorter
    /// values).
    fn raw_u64(&self) -> u64 {
        let bytes = self.as_bytes();
        let mut buf = [0u8; 8];
        let n = bytes.len().min(8);
        buf[..n].copy_from_slice(&bytes[..n]);
        u64::from_le_bytes(buf)
    }

    /// Reads this value as an integer of primitive type `tp`, sign-extending
    /// signed types narrower than 64 bits.
    fn read_int(&self, tp: PrimType) -> u64 {
        let size = tp.size() as usize;
        if size > 8 {
            panic!("128-bit integers are not supported in static initializers");
        }
        let raw = self.raw_u64();
        let mask = if size >= 8 {
            u64::MAX
        } else {
            (1u64 << (size * 8)) - 1
        };
        let raw = raw & mask;
        if tp.is_signed() && size < 8 {
            let shift = 64 - size * 8;
            ((raw << shift) as i64 >> shift) as u64
        } else {
            raw
        }
    }

    /// Reads this value as a floating-point number of primitive type `tp`.
    fn read_float(&self, tp: PrimType) -> f64 {
        let bytes = self.as_bytes();
        match tp {
            PrimType::Float32 => {
                let mut buf = [0u8; 4];
                let n = bytes.len().min(4);
                buf[..n].copy_from_slice(&bytes[..n]);
                f32::from_le_bytes(buf) as f64
            }
            PrimType::Float64 => {
                let mut buf = [0u8; 8];
                let n = bytes.len().min(8);
                buf[..n].copy_from_slice(&bytes[..n]);
                f64::from_le_bytes(buf)
            }
            _ => panic!("unsupported float type {:?} in static initializer", tp),
        }
    }

    /// Reads this value as a boolean.
    fn read_bool(&self) -> bool {
        self.as_bytes().first().copied().unwrap_or(0) != 0
    }

    /// Builds a value of primitive type `tp` from an integer bit pattern.
    fn from_int(n: u64, tp: PrimType) -> Value {
        if tp.size() == 8 && !tp.is_float() {
            Value::UInt(n)
        } else {
            let size = tp.size() as usize;
            let le = n.to_le_bytes();
            Value::Bytes(le[..size].to_vec())
        }
    }

    /// Builds a value of primitive type `tp` from a floating-point number.
    fn from_float(f: f64, tp: PrimType) -> Value {
        match tp {
            PrimType::Float32 => Value::Bytes((f as f32).to_le_bytes().to_vec()),
            PrimType::Float64 => Value::Bytes(f.to_le_bytes().to_vec()),
            _ => panic!("unsupported float type {:?} in static initializer", tp),
        }
    }
}

impl std::fmt::Display for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Value::UInt(n) => write!(f, "{n}"),
            Value::Bytes(bytes) => write!(f, "<{} bytes>", bytes.len()),
            Value::Reloc { bytes, .. } => write!(f, "<{} bytes>", bytes.len()),
        }
    }
}

/// Expands named types and generic instantiations to their underlying type.
fn resolve_type<'a>(db: &'a dyn Database, loader: ModuleLoader, tp: TypeId<'a>) -> TypeId<'a> {
    tp::expand_type(db, loader, tp).unwrap_or(tp)
}

/// Builds a value from raw bytes and relocations, normalizing 64-bit integers
/// back to [`Value::UInt`] so the IR dump stays readable.
fn value_from_bytes<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    bytes: Vec<u8>,
    relocs: Vec<Reloc>,
    tp: TypeId<'a>,
) -> Value {
    if !relocs.is_empty() {
        return Value::Reloc { bytes, relocs };
    }
    let layout = tp.layout(db, loader);
    if let Some(prim) = layout.as_primitive()
        && prim.size() == 8
        && !prim.is_float()
    {
        let mut buf = [0u8; 8];
        let n = bytes.len().min(8);
        buf[..n].copy_from_slice(&bytes[..n]);
        return Value::UInt(u64::from_le_bytes(buf));
    }
    Value::Bytes(bytes)
}

/// Copies `value`'s bytes into `buf` at `off`, shifting any relocations by
/// `off`.
fn write_value(buf: &mut [u8], off: usize, value: &Value, relocs: &mut Vec<Reloc>) {
    let bytes = value.as_bytes();
    if !bytes.is_empty() {
        buf[off..off + bytes.len()].copy_from_slice(&bytes);
    }
    for reloc in value.relocs() {
        relocs.push(Reloc {
            offset: off + reloc.offset,
            symbol: reloc.symbol.clone(),
            addend: reloc.addend,
        });
    }
}

/// Extracts a sub-value of `size` bytes at `offset` from `value`, keeping any
/// relocations that fall entirely inside the range.
fn extract_value<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    value: &Value,
    offset: usize,
    size: usize,
    tp: TypeId<'a>,
) -> Value {
    let bytes = value.as_bytes();
    let mut out = vec![0u8; size];
    if offset < bytes.len() {
        let end = (offset + size).min(bytes.len());
        out[..end - offset].copy_from_slice(&bytes[offset..end]);
    }
    let mut relocs = Vec::new();
    for reloc in value.relocs() {
        if reloc.offset >= offset && reloc.offset + 8 <= offset + size {
            relocs.push(Reloc {
                offset: reloc.offset - offset,
                symbol: reloc.symbol.clone(),
                addend: reloc.addend,
            });
        }
    }
    value_from_bytes(db, loader, out, relocs, tp)
}

/// The byte offset of `field` within a value of type `tp`.
fn field_offset<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    tp: TypeId<'a>,
    field: Ident<'a>,
) -> usize {
    let resolved = resolve_type(db, loader, tp);
    match resolved.data(db) {
        TypeData::Slice(_, _) => match field.text(db).as_str() {
            "ptr" => 0,
            "len" => 8,
            _ => panic!("slice has no field `{}`", field.text(db)),
        },
        TypeData::Struct(fields) => {
            let idx = fields
                .iter()
                .position(|(name, _)| *name == field)
                .unwrap_or_else(|| panic!("struct has no field `{}`", field.text(db)));
            let layout = tp.layout(db, loader);
            match layout.fields {
                Fields::Struct { fields: offsets } => offsets[idx].0 as usize,
                _ => panic!("struct layout is not a struct"),
            }
        }
        _ => panic!(
            "field access on non-struct type in static initializer: `{}`",
            field.text(db)
        ),
    }
}

/// Writes `value` into `root`'s bytes at `offset`, returning the new bytes and
/// relocations.
fn write_into(root: &Value, offset: usize, value: &Value) -> (Vec<u8>, Vec<Reloc>) {
    let mut bytes = root.bytes();
    let mut relocs: Vec<Reloc> = root.relocs().to_vec();
    let value_bytes = value.as_bytes();
    let end = offset + value_bytes.len();
    if end > bytes.len() {
        bytes.resize(end, 0);
    }
    bytes[offset..end].copy_from_slice(&value_bytes);
    // Drop relocations overwritten by the new value.
    relocs.retain(|r| r.offset + 8 <= offset || r.offset >= end);
    for reloc in value.relocs() {
        relocs.push(Reloc {
            offset: offset + reloc.offset,
            symbol: reloc.symbol.clone(),
            addend: reloc.addend,
        });
    }
    (bytes, relocs)
}

/// A local variable's current value and type.
struct Local<'a> {
    value: Value,
    tp: TypeId<'a>,
}

/// A place rooted at a local variable.
struct Place<'a> {
    name: Ident<'a>,
    offset: usize,
}

/// Evaluates one `static` initializer.
struct Evaluator<'a> {
    db: &'a dyn Database,
    loader: ModuleLoader,
    scopes: Vec<HashMap<Ident<'a>, Local<'a>>>,
    /// Statics currently being evaluated, for cycle detection.
    evaluating: Vec<DefId<'a>>,
    /// Remaining evaluation steps, bounding loops.
    steps: usize,
    /// Symbol of the static being evaluated, for self-referential data.
    symbol: String,
    /// Size of the static's declared value; extra data starts here.
    base_size: usize,
    /// Extra data appended after the static's value (arrays materialized for
    /// slice casts and range indexing).
    extra: Vec<u8>,
    extra_relocs: Vec<Reloc>,
}

impl<'a> Evaluator<'a> {
    fn new(db: &'a dyn Database, loader: ModuleLoader, symbol: String, base_size: usize) -> Self {
        Self {
            db,
            loader,
            scopes: vec![HashMap::new()],
            evaluating: vec![],
            steps: 10_000_000,
            symbol,
            base_size,
            extra: vec![],
            extra_relocs: vec![],
        }
    }

    fn step(&mut self) {
        if self.steps == 0 {
            panic!("static initializer evaluation exceeded step limit (possible infinite loop)");
        }
        self.steps -= 1;
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn bind(&mut self, name: Ident<'a>, value: Value, tp: TypeId<'a>) {
        self.scopes
            .last_mut()
            .expect("at least one scope")
            .insert(name, Local { value, tp });
    }

    fn lookup(&self, name: Ident<'a>) -> Option<&Local<'a>> {
        self.scopes.iter().rev().find_map(|scope| scope.get(&name))
    }

    fn lookup_mut(&mut self, name: Ident<'a>) -> Option<&mut Local<'a>> {
        self.scopes
            .iter_mut()
            .rev()
            .find_map(|scope| scope.get_mut(&name))
    }

    /// Appends `value` to the static's extra data and returns its offset from
    /// the start of the static's data.
    fn materialize_extra(&mut self, value: &Value) -> usize {
        let offset = self.base_size + self.extra.len();
        self.extra.extend_from_slice(&value.as_bytes());
        for reloc in value.relocs() {
            self.extra_relocs.push(Reloc {
                offset: reloc.offset + (offset - self.base_size),
                symbol: reloc.symbol.clone(),
                addend: reloc.addend,
            });
        }
        offset
    }

    /// Combines the evaluated value with any extra data appended to the
    /// static.
    fn finish(self, value: Value) -> Value {
        if self.extra.is_empty() {
            return value;
        }
        let mut bytes = value.bytes();
        if bytes.len() < self.base_size {
            bytes.resize(self.base_size, 0);
        }
        let extra_start = bytes.len();
        let shift = extra_start.saturating_sub(self.base_size);
        bytes.extend_from_slice(&self.extra);
        let mut relocs = value.relocs().to_vec();
        for reloc in &mut relocs {
            if reloc.symbol == self.symbol && reloc.addend >= self.base_size as i64 {
                reloc.addend += shift as i64;
            }
        }
        for reloc in self.extra_relocs {
            relocs.push(Reloc {
                offset: reloc.offset + extra_start,
                symbol: reloc.symbol,
                addend: reloc.addend,
            });
        }
        Value::composite(bytes, relocs)
    }

    fn eval(&mut self, e: &hir::Expr<'a>) -> Value {
        self.step();
        let db = self.db;
        let loader = self.loader;
        match &e.kind {
            hir::ExprKind::Int(n) => {
                let layout = e.tp.layout(db, loader);
                match layout.as_primitive() {
                    Some(prim) if prim.is_float() => Value::from_float(*n as f64, prim),
                    Some(prim) => Value::from_int(*n, prim),
                    None => Value::UInt(*n),
                }
            }
            hir::ExprKind::Float(s) => {
                let f: f64 = s.text(db).parse().unwrap();
                let prim =
                    e.tp.layout(db, loader)
                        .as_primitive()
                        .expect("float static initializer of non-float type");
                Value::from_float(f, prim)
            }
            hir::ExprKind::Bool(b) => Value::Bytes(vec![*b as u8]),
            hir::ExprKind::Char(c) => Value::Bytes(vec![*c]),
            hir::ExprKind::Str(s) => {
                let mut bytes = s.text(db).as_bytes().to_vec();
                bytes.push(0);
                Value::Bytes(bytes)
            }
            hir::ExprKind::Binop(op, e1, e2) => self.eval_binop(*op, e1, e2),
            hir::ExprKind::Unop(op, e1) => self.eval_unop(*op, e1),
            hir::ExprKind::Let(pat, init, body) => {
                let value = self.eval(init);
                self.push_scope();
                self.bind_pattern(pat, value);
                let result = self.eval(body);
                self.pop_scope();
                result
            }
            hir::ExprKind::Var(var_ref) => self.eval_var(*var_ref, e.tp),
            hir::ExprKind::Call { .. } => {
                panic!("function call in static initializer (rejected by the type checker)")
            }
            hir::ExprKind::If(cond, th, el) => {
                let cond = self.eval(cond);
                if cond.read_bool() {
                    self.eval(th)
                } else if let Some(el) = el {
                    self.eval(el)
                } else {
                    Value::Bytes(vec![0u8; e.tp.layout(db, loader).size()])
                }
            }
            hir::ExprKind::While(cond, body) => {
                loop {
                    self.step();
                    let cond = self.eval(cond);
                    if !cond.read_bool() {
                        break;
                    }
                    self.eval(body);
                }
                Value::Bytes(vec![0u8; e.tp.layout(db, loader).size()])
            }
            hir::ExprKind::Assign(lhs, rhs) => {
                let rhs = self.eval(rhs);
                let place = self.eval_place(lhs);
                self.write_place(place, rhs);
                Value::Bytes(vec![0u8; e.tp.layout(db, loader).size()])
            }
            hir::ExprKind::AddressOf(inner) => self.eval_address_of(inner),
            hir::ExprKind::Deref(inner) => self.eval_deref(inner, e.tp),
            hir::ExprKind::Tuple(exprs) => {
                let layout = e.tp.layout(db, loader);
                let mut buf = vec![0u8; layout.size()];
                let offsets = match layout.fields {
                    Fields::Struct { fields } => fields,
                    _ => panic!("tuple layout is not a struct"),
                };
                let mut relocs = Vec::new();
                for (i, expr) in exprs.iter().enumerate() {
                    let value = self.eval(expr);
                    write_value(&mut buf, offsets[i].0 as usize, &value, &mut relocs);
                }
                Value::composite(buf, relocs)
            }
            hir::ExprKind::Seq(e1, e2) => {
                self.eval(e1);
                self.eval(e2)
            }
            hir::ExprKind::Struct(fields) => {
                let layout = e.tp.layout(db, loader);
                let mut buf = vec![0u8; layout.size()];
                let offsets = match layout.fields {
                    Fields::Struct { fields } => fields,
                    _ => panic!("struct layout is not a struct"),
                };
                let mut relocs = Vec::new();
                for (i, (_, expr)) in fields.iter().enumerate() {
                    let value = self.eval(expr);
                    write_value(&mut buf, offsets[i].0 as usize, &value, &mut relocs);
                }
                Value::composite(buf, relocs)
            }
            hir::ExprKind::Variant { tag_index, payload } => {
                let layout = e.tp.layout(db, loader);
                let mut buf = vec![0u8; layout.size()];
                let tag = *tag_index as u64;
                if buf.len() >= 8 {
                    buf[..8].copy_from_slice(&tag.to_le_bytes());
                }
                let payload_offset = match &layout.fields {
                    Fields::Struct { fields } => {
                        fields.get(1).map(|(off, _)| *off as usize).unwrap_or(8)
                    }
                    _ => panic!("variant layout is not a struct"),
                };
                let value = self.eval(payload);
                let mut relocs = Vec::new();
                write_value(&mut buf, payload_offset, &value, &mut relocs);
                Value::composite(buf, relocs)
            }
            hir::ExprKind::Field { base, field } => {
                let base_value = self.eval(base);
                let offset = field_offset(db, loader, base.tp, *field);
                let size = e.tp.layout(db, loader).size();
                extract_value(db, loader, &base_value, offset, size, e.tp)
            }
            hir::ExprKind::Array(exprs) => {
                if exprs.is_empty() {
                    return Value::Bytes(vec![]);
                }
                let layout = e.tp.layout(db, loader);
                let mut buf = vec![0u8; layout.size()];
                let stride = match layout.fields {
                    Fields::Array { stride } => *stride,
                    _ => panic!("array layout is not an array"),
                };
                let mut relocs = Vec::new();
                for (i, expr) in exprs.iter().enumerate() {
                    let value = self.eval(expr);
                    write_value(&mut buf, i * stride.size(), &value, &mut relocs);
                }
                Value::composite(buf, relocs)
            }
            hir::ExprKind::ArrayRepeat(expr, n) => {
                let layout = e.tp.layout(db, loader);
                let mut buf = vec![0u8; layout.size()];
                let stride = match layout.fields {
                    Fields::Array { stride } => *stride,
                    _ => panic!("array layout is not an array"),
                };
                let value = self.eval(expr);
                let mut relocs = Vec::new();
                for i in 0..*n {
                    write_value(&mut buf, i * stride.size(), &value, &mut relocs);
                }
                Value::composite(buf, relocs)
            }
            hir::ExprKind::Index(base, idx) => self.eval_index(base, idx, e.tp),
            hir::ExprKind::Range(start, end) => {
                let layout = e.tp.layout(db, loader);
                let mut buf = vec![0u8; layout.size()];
                let offsets = match layout.fields {
                    Fields::Struct { fields } => fields,
                    _ => panic!("range layout is not a struct"),
                };
                let start_val = self.eval(start);
                let end_val = self.eval(end);
                let mut relocs = Vec::new();
                write_value(&mut buf, offsets[0].0 as usize, &start_val, &mut relocs);
                write_value(&mut buf, offsets[1].0 as usize, &end_val, &mut relocs);
                Value::composite(buf, relocs)
            }
            hir::ExprKind::Cast { expr, to } => self.eval_cast(expr, *to),
            hir::ExprKind::Match { scrutinee, arms } => self.eval_match(scrutinee, arms),
            hir::ExprKind::Error => panic!("error expression in static initializer"),
        }
    }

    fn eval_var(&mut self, var_ref: VarRef<'a>, tp: TypeId<'a>) -> Value {
        match var_ref {
            VarRef::Local(name) => self
                .lookup(name)
                .map(|local| local.value.clone())
                .unwrap_or_else(|| {
                    panic!(
                        "unbound local `{}` in static initializer",
                        name.text(self.db)
                    )
                }),
            VarRef::Global(id) => match resolve::value_by_id(self.db, self.loader, id) {
                Some(ValueItem::Function { symbol, .. }) => {
                    let size = tp.layout(self.db, self.loader).size();
                    Value::Reloc {
                        bytes: vec![0u8; size],
                        relocs: vec![Reloc {
                            offset: 0,
                            symbol,
                            addend: 0,
                        }],
                    }
                }
                Some(ValueItem::Static { .. }) => self.eval_static(id),
                None => panic!(
                    "unresolved global `{}` in static initializer",
                    id.qualified.text(self.db)
                ),
            },
        }
    }

    /// Evaluates another static's initializer (with cycle detection).
    fn eval_static(&mut self, id: DefId<'a>) -> Value {
        if self.evaluating.contains(&id) {
            panic!(
                "cyclic static initializer involving `{}`",
                id.qualified.text(self.db)
            );
        }
        let hir_static = driver::type_check_static_by_id(self.db, self.loader, id)
            .clone()
            .unwrap_or_else(|| panic!("static `{}` was not resolved", id.qualified.text(self.db)));
        let symbol = match resolve::value_by_id(self.db, self.loader, id) {
            Some(ValueItem::Static { symbol, .. }) => symbol,
            _ => panic!("`{}` is not a static", id.qualified.text(self.db)),
        };
        let base_size = hir_static.tp.layout(self.db, self.loader).size();
        let mut nested = Evaluator::new(self.db, self.loader, symbol, base_size);
        nested.evaluating = self.evaluating.clone();
        nested.evaluating.push(id);
        let value = nested.eval(&hir_static.value);
        nested.finish(value)
    }

    fn eval_binop(&mut self, op: Binop, e1: &hir::Expr<'a>, e2: &hir::Expr<'a>) -> Value {
        let a = self.eval(e1);
        let b = self.eval(e2);
        let layout = e1.tp.layout(self.db, self.loader);
        let prim = layout
            .as_primitive()
            .unwrap_or_else(|| panic!("non-primitive operand to `{op}` in static initializer"));
        match op {
            Binop::And => Value::Bytes(vec![(a.read_bool() && b.read_bool()) as u8]),
            Binop::Or => Value::Bytes(vec![(a.read_bool() || b.read_bool()) as u8]),
            Binop::Eq | Binop::NEq | Binop::Lt | Binop::Gt | Binop::Le | Binop::Ge => {
                let result = if prim.is_float() {
                    let x = a.read_float(prim);
                    let y = b.read_float(prim);
                    compare(op, x.partial_cmp(&y))
                } else if prim == PrimType::Bool {
                    let x = a.read_bool();
                    let y = b.read_bool();
                    compare(op, x.partial_cmp(&y))
                } else if prim.is_signed() {
                    let x = a.read_int(prim) as i64;
                    let y = b.read_int(prim) as i64;
                    compare(op, x.partial_cmp(&y))
                } else {
                    let x = a.read_int(prim);
                    let y = b.read_int(prim);
                    compare(op, x.partial_cmp(&y))
                };
                Value::Bytes(vec![result as u8])
            }
            Binop::Add | Binop::Sub | Binop::Mul | Binop::Div | Binop::Mod => {
                if prim.is_float() {
                    match prim {
                        PrimType::Float32 => {
                            let x = a.read_float(prim) as f32;
                            let y = b.read_float(prim) as f32;
                            let r = match op {
                                Binop::Add => x + y,
                                Binop::Sub => x - y,
                                Binop::Mul => x * y,
                                Binop::Div => x / y,
                                Binop::Mod => {
                                    panic!("float remainder in static initializer")
                                }
                                _ => unreachable!(),
                            };
                            Value::Bytes(r.to_le_bytes().to_vec())
                        }
                        PrimType::Float64 => {
                            let x = a.read_float(prim);
                            let y = b.read_float(prim);
                            let r = match op {
                                Binop::Add => x + y,
                                Binop::Sub => x - y,
                                Binop::Mul => x * y,
                                Binop::Div => x / y,
                                Binop::Mod => {
                                    panic!("float remainder in static initializer")
                                }
                                _ => unreachable!(),
                            };
                            Value::Bytes(r.to_le_bytes().to_vec())
                        }
                        _ => panic!("unsupported float type in static initializer"),
                    }
                } else if prim.is_signed() {
                    let x = a.read_int(prim) as i64;
                    let y = b.read_int(prim) as i64;
                    let r = match op {
                        Binop::Add => x.wrapping_add(y),
                        Binop::Sub => x.wrapping_sub(y),
                        Binop::Mul => x.wrapping_mul(y),
                        Binop::Div => {
                            if y == 0 {
                                panic!("division by zero in static initializer");
                            }
                            x.wrapping_div(y)
                        }
                        Binop::Mod => {
                            if y == 0 {
                                panic!("remainder by zero in static initializer");
                            }
                            x.wrapping_rem(y)
                        }
                        _ => unreachable!(),
                    };
                    Value::from_int(r as u64, prim)
                } else {
                    let x = a.read_int(prim);
                    let y = b.read_int(prim);
                    let r = match op {
                        Binop::Add => x.wrapping_add(y),
                        Binop::Sub => x.wrapping_sub(y),
                        Binop::Mul => x.wrapping_mul(y),
                        Binop::Div => {
                            if y == 0 {
                                panic!("division by zero in static initializer");
                            }
                            x / y
                        }
                        Binop::Mod => {
                            if y == 0 {
                                panic!("remainder by zero in static initializer");
                            }
                            x % y
                        }
                        _ => unreachable!(),
                    };
                    Value::from_int(r, prim)
                }
            }
        }
    }

    fn eval_unop(&mut self, op: Unop, e1: &hir::Expr<'a>) -> Value {
        let a = self.eval(e1);
        match op {
            Unop::Not => Value::Bytes(vec![(!a.read_bool()) as u8]),
            Unop::Neg => {
                let prim = e1
                    .tp
                    .layout(self.db, self.loader)
                    .as_primitive()
                    .unwrap_or_else(|| {
                        panic!("non-primitive operand to negation in static initializer")
                    });
                if prim.is_float() {
                    let x = a.read_float(prim);
                    Value::from_float(-x, prim)
                } else if prim.is_signed() {
                    let x = a.read_int(prim) as i64;
                    Value::from_int(x.wrapping_neg() as u64, prim)
                } else {
                    let x = a.read_int(prim);
                    Value::from_int(x.wrapping_neg(), prim)
                }
            }
        }
    }

    fn eval_address_of(&mut self, inner: &hir::Expr<'a>) -> Value {
        if let Some((symbol, offset)) = self.static_place(inner) {
            return Value::Reloc {
                bytes: vec![0u8; 8],
                relocs: vec![Reloc {
                    offset: 0,
                    symbol,
                    addend: offset as i64,
                }],
            };
        }
        panic!("cannot take the address of a non-static place in a static initializer");
    }

    /// If `e` is a place rooted at a top-level static, returns its symbol and
    /// byte offset.
    fn static_place(&mut self, e: &hir::Expr<'a>) -> Option<(String, usize)> {
        match &e.kind {
            hir::ExprKind::Var(VarRef::Global(id)) => {
                match resolve::value_by_id(self.db, self.loader, *id) {
                    Some(ValueItem::Static { symbol, .. }) => Some((symbol, 0)),
                    _ => None,
                }
            }
            hir::ExprKind::Field { base, field } => {
                let (symbol, offset) = self.static_place(base)?;
                let field_off = field_offset(self.db, self.loader, base.tp, *field);
                Some((symbol, offset + field_off))
            }
            hir::ExprKind::Index(base, idx) => {
                let base_tp = resolve_type(self.db, self.loader, base.tp);
                match base_tp.data(self.db) {
                    TypeData::Array(_, elem) => {
                        let (symbol, offset) = self.static_place(base)?;
                        let idx_val = self.eval(idx);
                        let idx = idx_val.read_int(PrimType::UInt64) as usize;
                        let elem_size = elem.layout(self.db, self.loader).size();
                        Some((symbol, offset + idx * elem_size))
                    }
                    TypeData::Slice(elem, _) => {
                        let base_value = self.eval(base);
                        let idx_val = self.eval(idx);
                        let idx = idx_val.read_int(PrimType::UInt64) as usize;
                        let elem_size = elem.layout(self.db, self.loader).size();
                        let ptr = extract_pointer(&base_value);
                        let reloc = ptr.relocs().iter().find(|r| r.offset == 0)?;
                        Some((
                            reloc.symbol.clone(),
                            reloc.addend as usize + idx * elem_size,
                        ))
                    }
                    _ => None,
                }
            }
            hir::ExprKind::Deref(inner) => {
                let ptr = self.eval(inner);
                let reloc = ptr.relocs().iter().find(|r| r.offset == 0)?;
                Some((reloc.symbol.clone(), reloc.addend as usize))
            }
            _ => None,
        }
    }

    fn eval_deref(&mut self, inner: &hir::Expr<'a>, tp: TypeId<'a>) -> Value {
        if let hir::ExprKind::AddressOf(place) = &inner.kind {
            return self.eval(place);
        }
        let ptr = self.eval(inner);
        let size = tp.layout(self.db, self.loader).size();
        self.read_pointer(&ptr, 0, size, tp)
    }

    /// Reads `size` bytes at `offset` from the memory pointed to by `ptr`.
    fn read_pointer(&mut self, ptr: &Value, offset: usize, size: usize, tp: TypeId<'a>) -> Value {
        let Some(reloc) = ptr.relocs().iter().find(|r| r.offset == 0) else {
            panic!("cannot dereference a non-constant pointer in a static initializer");
        };
        let addr = reloc.addend as usize + offset;
        if reloc.symbol == self.symbol {
            if addr < self.base_size {
                panic!("cyclic static initializer: reading the static's own value");
            }
            let extra_off = addr - self.base_size;
            let mut out = vec![0u8; size];
            if extra_off < self.extra.len() {
                let end = (extra_off + size).min(self.extra.len());
                out[..end - extra_off].copy_from_slice(&self.extra[extra_off..end]);
            }
            let mut relocs = Vec::new();
            for r in &self.extra_relocs {
                if r.offset >= extra_off && r.offset + 8 <= extra_off + size {
                    relocs.push(Reloc {
                        offset: r.offset - extra_off,
                        symbol: r.symbol.clone(),
                        addend: r.addend,
                    });
                }
            }
            return value_from_bytes(self.db, self.loader, out, relocs, tp);
        }
        let id = self
            .find_static_by_symbol(&reloc.symbol)
            .unwrap_or_else(|| {
                panic!(
                    "cannot dereference pointer to unknown symbol `{}`",
                    reloc.symbol
                )
            });
        let value = self.eval_static(id);
        extract_value(self.db, self.loader, &value, addr, size, tp)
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
    ) -> Value {
        let base_value = self.eval(base);
        let idx_value = self.eval(idx);
        let base_tp = resolve_type(self.db, self.loader, base.tp);
        let (elem_tp, is_slice) = match base_tp.data(self.db) {
            TypeData::Array(_, elem) => (elem, false),
            TypeData::Slice(elem, _) => (elem, true),
            _ => panic!("indexing a non-array/slice in static initializer"),
        };
        let elem_size = elem_tp.layout(self.db, self.loader).size();

        // Range indexing produces a slice.
        if matches!(
            resolve_type(self.db, self.loader, idx.tp).data(self.db),
            TypeData::Range
        ) {
            let start = extract_value(
                self.db,
                self.loader,
                &idx_value,
                0,
                8,
                TypeData::u64(self.db),
            )
            .read_int(PrimType::UInt64) as usize;
            let end = extract_value(
                self.db,
                self.loader,
                &idx_value,
                8,
                8,
                TypeData::u64(self.db),
            )
            .read_int(PrimType::UInt64) as usize;
            let len = end.saturating_sub(start);
            let ptr = if is_slice {
                let base_ptr = extract_pointer(&base_value);
                offset_pointer(&base_ptr, start * elem_size)
            } else if let Some((symbol, offset)) = self.static_place(base) {
                Value::Reloc {
                    bytes: vec![0u8; 8],
                    relocs: vec![Reloc {
                        offset: 0,
                        symbol,
                        addend: (offset + start * elem_size) as i64,
                    }],
                }
            } else {
                let extra_offset = self.materialize_extra(&base_value);
                Value::Reloc {
                    bytes: vec![0u8; 8],
                    relocs: vec![Reloc {
                        offset: 0,
                        symbol: self.symbol.clone(),
                        addend: (extra_offset + start * elem_size) as i64,
                    }],
                }
            };
            return make_slice(&ptr, len as u64);
        }

        let idx = idx_value.read_int(PrimType::UInt64) as usize;
        let size = result_tp.layout(self.db, self.loader).size();
        if is_slice {
            self.read_pointer(&base_value, idx * elem_size, size, result_tp)
        } else {
            extract_value(
                self.db,
                self.loader,
                &base_value,
                idx * elem_size,
                size,
                result_tp,
            )
        }
    }

    fn eval_cast(&mut self, expr: &hir::Expr<'a>, to: TypeId<'a>) -> Value {
        let from_exp = resolve_type(self.db, self.loader, expr.tp);
        let to_exp = resolve_type(self.db, self.loader, to);
        // An array cast to a slice points at the array's storage. A static
        // array already has a symbol; any other array is materialized in the
        // static's extra data.
        if let (TypeData::Array(n, _), TypeData::Slice(..)) =
            (from_exp.data(self.db), to_exp.data(self.db))
        {
            let ptr = if let Some((symbol, offset)) = self.static_place(expr) {
                Value::Reloc {
                    bytes: vec![0u8; 8],
                    relocs: vec![Reloc {
                        offset: 0,
                        symbol,
                        addend: offset as i64,
                    }],
                }
            } else {
                let value = self.eval(expr);
                let extra_offset = self.materialize_extra(&value);
                Value::Reloc {
                    bytes: vec![0u8; 8],
                    relocs: vec![Reloc {
                        offset: 0,
                        symbol: self.symbol.clone(),
                        addend: extra_offset as i64,
                    }],
                }
            };
            return make_slice(&ptr, n as u64);
        }
        let value = self.eval(expr);
        match (from_exp.data(self.db), to_exp.data(self.db)) {
            (TypeData::Primitive(f), TypeData::Primitive(t)) => {
                if f == t {
                    return value;
                }
                if f.is_float() && t.is_float() {
                    let x = value.read_float(f);
                    Value::from_float(x, t)
                } else if f.is_float() {
                    let x = value.read_float(f);
                    if t == PrimType::Bool {
                        Value::Bytes(vec![(x != 0.0) as u8])
                    } else if t.is_signed() {
                        Value::from_int((x as i64) as u64, t)
                    } else {
                        Value::from_int(x as u64, t)
                    }
                } else if t.is_float() {
                    let x = if f.is_signed() {
                        value.read_int(f) as i64 as f64
                    } else {
                        value.read_int(f) as f64
                    };
                    Value::from_float(x, t)
                } else if t == PrimType::Bool {
                    Value::Bytes(vec![(value.read_int(f) != 0) as u8])
                } else {
                    Value::from_int(value.read_int(f), t)
                }
            }
            (TypeData::Slice(..), TypeData::Slice(..)) => value,
            (TypeData::Ref(..), TypeData::Ref(..)) => value,
            (TypeData::Struct(..), TypeData::Slice(..)) => value,
            (TypeData::Ref(inner, _), TypeData::Slice(..)) => {
                let n = match resolve_type(self.db, self.loader, inner).data(self.db) {
                    TypeData::Array(n, _) => n,
                    _ => panic!("invalid reference-to-slice cast in static initializer"),
                };
                make_slice(&value, n as u64)
            }
            _ => panic!(
                "unsupported cast in static initializer: `{}` to `{}`",
                from_exp.to_string(self.db),
                to_exp.to_string(self.db)
            ),
        }
    }

    fn eval_match(&mut self, scrutinee: &hir::Expr<'a>, arms: &[hir::MatchArm<'a>]) -> Value {
        let scrut = self.eval(scrutinee);
        let scrut_tp = resolve_type(self.db, self.loader, scrutinee.tp);
        let alts = match scrut_tp.data(self.db) {
            TypeData::Variant(alts) => alts,
            _ => panic!("match on a non-variant in static initializer"),
        };
        let tag = scrut.raw_u64();
        let payload_offset = match scrutinee.tp.layout(self.db, self.loader).fields {
            Fields::Struct { fields } => fields.get(1).map(|(off, _)| *off as usize).unwrap_or(8),
            _ => panic!("variant layout is not a struct"),
        };
        for arm in arms {
            match &arm.pat.kind {
                hir::PatternKind::Variant { tag_index, payload } => {
                    if tag == *tag_index as u64 {
                        self.push_scope();
                        if let Some(sub) = payload {
                            let payload_tp = alts
                                .get(*tag_index)
                                .map(|(_, tp)| *tp)
                                .unwrap_or_else(|| TypeData::unit(self.db));
                            let size = payload_tp.layout(self.db, self.loader).size();
                            let payload_value = extract_value(
                                self.db,
                                self.loader,
                                &scrut,
                                payload_offset,
                                size,
                                payload_tp,
                            );
                            self.bind_pattern(sub, payload_value);
                        }
                        let result = self.eval(&arm.body);
                        self.pop_scope();
                        return result;
                    }
                }
                _ => {
                    self.push_scope();
                    self.bind_pattern(&arm.pat, scrut.clone());
                    let result = self.eval(&arm.body);
                    self.pop_scope();
                    return result;
                }
            }
        }
        panic!("no matching match arm in static initializer");
    }

    fn bind_pattern(&mut self, pat: &hir::Pattern<'a>, value: Value) {
        match &pat.kind {
            hir::PatternKind::Wildcard => (),
            hir::PatternKind::Var(name, _) => self.bind(*name, value, pat.tp),
            hir::PatternKind::Tuple(pats) => {
                let layout = pat.tp.layout(self.db, self.loader);
                let offsets = match layout.fields {
                    Fields::Struct { fields } => fields,
                    _ => panic!("tuple pattern layout is not a struct"),
                };
                for (i, sub) in pats.iter().enumerate() {
                    let size = sub.tp.layout(self.db, self.loader).size();
                    let sub_value = extract_value(
                        self.db,
                        self.loader,
                        &value,
                        offsets[i].0 as usize,
                        size,
                        sub.tp,
                    );
                    self.bind_pattern(sub, sub_value);
                }
            }
            hir::PatternKind::Variant { .. } => {
                panic!("variant pattern outside match in static initializer")
            }
            hir::PatternKind::Error => panic!("error pattern in static initializer"),
        }
    }

    fn eval_place(&mut self, e: &hir::Expr<'a>) -> Place<'a> {
        match &e.kind {
            hir::ExprKind::Var(VarRef::Local(name)) => Place {
                name: *name,
                offset: 0,
            },
            hir::ExprKind::Field { base, field } => {
                let mut place = self.eval_place(base);
                place.offset += field_offset(self.db, self.loader, base.tp, *field);
                place
            }
            hir::ExprKind::Index(base, idx) => {
                let mut place = self.eval_place(base);
                let idx_val = self.eval(idx);
                let idx = idx_val.read_int(PrimType::UInt64) as usize;
                let elem_size = match resolve_type(self.db, self.loader, base.tp).data(self.db) {
                    TypeData::Array(_, elem) => elem.layout(self.db, self.loader).size(),
                    _ => panic!("indexing a non-array place in static initializer"),
                };
                place.offset += idx * elem_size;
                place
            }
            hir::ExprKind::Var(VarRef::Global(_)) => {
                panic!("assignment to a static in a static initializer")
            }
            _ => panic!("invalid assignment target in static initializer"),
        }
    }

    fn write_place(&mut self, place: Place<'a>, value: Value) {
        let (bytes, relocs, tp) = {
            let local = self.lookup(place.name).unwrap_or_else(|| {
                panic!(
                    "unbound local `{}` in static initializer",
                    place.name.text(self.db)
                )
            });
            let (bytes, relocs) = write_into(&local.value, place.offset, &value);
            (bytes, relocs, local.tp)
        };
        let new_value = value_from_bytes(self.db, self.loader, bytes, relocs, tp);
        if let Some(local) = self.lookup_mut(place.name) {
            local.value = new_value;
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

/// Extracts the pointer-sized value at offset 0 of `value`, keeping its
/// relocations.
fn extract_pointer(value: &Value) -> Value {
    let bytes = value.as_bytes();
    let mut buf = vec![0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    let relocs: Vec<Reloc> = value
        .relocs()
        .iter()
        .filter(|r| r.offset < 8)
        .cloned()
        .collect();
    Value::composite(buf, relocs)
}

/// Adds `delta` bytes to a pointer value (adjusting a relocation's addend, or
/// the integer value for a non-relocated pointer).
fn offset_pointer(ptr: &Value, delta: usize) -> Value {
    let bytes = ptr.as_bytes();
    let mut buf = vec![0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    let mut relocs: Vec<Reloc> = ptr
        .relocs()
        .iter()
        .filter(|r| r.offset < 8)
        .cloned()
        .collect();
    if relocs.is_empty() {
        let mut raw = [0u8; 8];
        raw.copy_from_slice(&buf);
        let n = u64::from_le_bytes(raw).wrapping_add(delta as u64);
        buf.copy_from_slice(&n.to_le_bytes());
        Value::Bytes(buf)
    } else {
        for reloc in &mut relocs {
            reloc.addend += delta as i64;
        }
        Value::Reloc { bytes: buf, relocs }
    }
}

/// Builds a slice header `{ ptr, len }` from a pointer value and a length.
fn make_slice(ptr: &Value, len: u64) -> Value {
    let ptr_bytes = ptr.as_bytes();
    let mut buf = vec![0u8; 16];
    let n = ptr_bytes.len().min(8);
    buf[..n].copy_from_slice(&ptr_bytes[..n]);
    buf[8..16].copy_from_slice(&len.to_le_bytes());
    let relocs: Vec<Reloc> = ptr
        .relocs()
        .iter()
        .filter(|r| r.offset < 8)
        .cloned()
        .collect();
    Value::composite(buf, relocs)
}

/// Evaluates a `static` initializer of declared type `tp` to a constant value.
///
/// `symbol` is the static's symbol, used for self-referential data such as an
/// array materialized for a slice cast. `tp` is the declared type; the
/// initializer expression may be an anonymous struct literal coerced into a
/// named struct, but the layout is the same.
///
/// # Panics
///
/// Panics on an expression form that cannot be evaluated at compile time.
/// Function calls are rejected earlier by the type checker, so they never
/// reach this function in a valid program.
pub fn eval_expr<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    symbol: &str,
    tp: TypeId<'a>,
    e: &hir::Expr<'a>,
) -> Value {
    let base_size = tp.layout(db, loader).size();
    let mut evaluator = Evaluator::new(db, loader, symbol.to_string(), base_size);
    let value = evaluator.eval(e);
    evaluator.finish(value)
}
