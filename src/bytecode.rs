//! The compiler's intermediate representation ("bytecode").
//!
//! The lowerer translates typed HIR expressions into [`Inst`]
//! instructions over a virtual stack, grouped into basic [`Block`]s ending in
//! a [`Terminator`]. [`Func`] bundles blocks together with the stack-slot
//! [`Layout`]s of every local variable. [`Type`] describes primitive machine
//! types and [`Layout`] describes how values of a type are laid out in memory
//! (including the register/memory passing rules in [`Abi`]). This IR is what
//! [`crate::codegen`] consumes.

use std::{collections::HashMap, fmt::Display};

use salsa::Database;

use crate::{
    common::{Binop, Unop},
    module::ModuleLoader,
    tp::FnSig,
};

/// A single instruction of the virtual stack machine.
///
/// Stack discipline notes are given as comments on the groups below; the
/// codegen in [`crate::codegen`] maintains a matching shadow stack.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum Inst {
    /// Push an integer constant of the given primitive type.
    PushInt(u64, Type),
    /// Push a floating-point constant of the given primitive type.
    PushFloat(f64, Type),
    /// Push a boolean constant.
    PushBool(bool),
    /// Pop two values, apply the operator, push the result.
    Binop(Binop, Type),
    /// Pop one value, apply the operator, push the result.
    Unop(Unop, Type),
    /// Pop a value of primitive type `from` and convert it to `to`
    /// (C/Rust-style numeric conversion; see [`crate::tp`]'s cast rules).
    Cast { from: Type, to: Type },

    /// Pop a value and store it into stack slot `id` at `offset`.
    Set { id: usize, offset: u32 },
    /// Push the value stored in stack slot `id` at `offset`.
    Get { id: usize, offset: u32, tp: Type },
    /// Push the address of stack slot `id` at `offset`.
    LocalAddr { id: usize, offset: u32 },

    /// Indirect load through a pointer. Stack: ptr on top, value second.
    Load { offset: u32, tp: Type },
    /// Indirect store through a pointer.
    Store { offset: u32 },

    /// Copy `size` bytes between two addresses. Stack: src on top, dst second.
    MemCopy { size: usize, align: u32 },

    /// Compute `ptr + offset`. Stack: offset first, ptr second.
    CapOffset,

    /// Discard the top of the stack.
    Drop,
    /// Duplicate the top of the stack.
    Dup,

    /// Call the statically named function.
    Call(String),
    /// Call the function pointer on top of the stack, popping `sig`'s
    /// arguments beneath it.
    CallDynamic(FuncSig),
    /// Push the address of the statically named function.
    FnAddr(String),

    /// Push the address of the statically named global.
    Global(String),
}

impl Display for Inst {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Inst::PushInt(n, tp) => write!(f, "push {n} {tp}"),
            Inst::PushFloat(n, tp) => write!(f, "push {n} {tp}"),
            Inst::PushBool(b) => write!(f, "push {b}"),
            Inst::Binop(op, tp) => write!(f, "{op} {tp}"),
            Inst::Unop(op, tp) => write!(f, "{op} {tp}"),
            Inst::Cast { from, to } => write!(f, "cast {from} -> {to}"),
            Inst::Set { id, offset } => write!(f, "set ${id} +{offset}"),
            Inst::Get { id, offset, tp } => write!(f, "get ${id} +{offset} {tp}"),
            Inst::LocalAddr { id, offset } => write!(f, "addr ${id} +{offset}"),
            Inst::Load { offset, tp } => write!(f, "load +{offset} {tp}"),
            Inst::Store { offset } => write!(f, "store +{offset}"),
            Inst::CapOffset => write!(f, "capoffset"),
            Inst::Drop => write!(f, "drop"),
            Inst::Dup => write!(f, "dup"),
            Inst::Call(name) => write!(f, "call {name:?}"),
            Inst::MemCopy { size, align } => write!(f, "memcpy {size}, {align}"),
            Inst::CallDynamic(sig) => write!(f, "calldyn {sig}"),
            Inst::FnAddr(name) => write!(f, "fnaddr {name:?}"),
            Inst::Global(name) => write!(f, "global {name:?}"),
        }
    }
}

/// A basic block: a sequence of instructions followed by exactly one
/// [`Terminator`].
#[derive(Debug, Clone)]
pub struct Block {
    pub insts: Vec<Inst>,
    pub terminator: Terminator,
}

impl Display for Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for inst in &self.insts {
            writeln!(f, "    {inst}")?
        }
        writeln!(f, "    {}", self.terminator)
    }
}

impl Block {
    pub fn empty() -> Self {
        Self {
            insts: vec![],
            terminator: Terminator::Ret,
        }
    }
}

/// The control-flow successor(s) of a [`Block`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Terminator {
    /// Unconditional jump to the given block.
    Jmp(usize),
    /// Branch to the first block if the top of the stack is truthy, else the
    /// second; pops the condition.
    Br(usize, usize),
    /// Return, popping the function's return value(s) off the stack.
    Ret,
}

impl Display for Terminator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Terminator::Jmp(n) => write!(f, "jmp blk{n}"),
            Terminator::Br(th, el) => write!(f, "br blk{th} blk{el}"),
            Terminator::Ret => write!(f, "ret"),
        }
    }
}

/// How a symbol is emitted in the object file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linkage {
    /// Visible to the linker and other objects.
    Export,
    /// Object-local (e.g. a binary crate's submodule functions).
    Local,
}

/// A lowered function: its basic blocks (block 0 is the entry block), the
/// layouts of its stack slots, its calling signature, and its linkage.
#[derive(Debug, Clone)]
pub struct Func {
    pub blocks: Vec<Block>,
    pub variables: Vec<Layout>,
    pub sig: FuncSig,
    pub linkage: Linkage,
}

/// Primitive machine types.
#[allow(dead_code)]
#[derive(Debug, Hash, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    Int128,
    Int64,
    Int32,
    Int16,
    Int8,

    UInt128,
    UInt64,
    UInt32,
    UInt16,
    UInt8,

    Float16,
    Float32,
    Float64,
    Float128,

    Bool,
    /// The type of a leftover inference variable: a type argument no call
    /// site determined. Such a parameter can only ever appear in
    /// layout-independent positions (the erasure gate keeps it out of
    /// sized positions — e.g. `[]mut ?T` is a `{ptr, len}` pair whatever
    /// `T` is), so its layout never affects a value. It is erased to an
    /// opaque pointer-sized scalar: it takes space and moves like an
    /// integer, carrying a value no type-dependent operation inspects.
    Irrelevant,
}

/// The memory layout of a value: total size, alignment, and a structural
/// description of its fields.
#[derive(Debug, Clone)]
pub struct Layout {
    pub size: usize,
    pub align: u32,
    pub fields: Fields,
}

/// How a value of this layout is passed across a call boundary.
#[derive(Debug, Clone)]
pub enum Abi {
    /// Zero-sized; passed in no registers.
    Unit,
    /// Passed in a single register of the given primitive type.
    Scalar(Type),
    /// Passed indirectly through memory (sret pointer).
    Struct,
}

/// Structural breakdown of a [`Layout`].
#[derive(Debug, Clone)]
pub enum Fields {
    /// A primitive of this type.
    Primitive(Type),
    /// An array with the given element layout.
    Array { stride: Box<Layout> },
    /// A struct or tuple: per-field byte offsets and layouts, in declaration
    /// order.
    Struct { fields: Vec<(u32, Layout)> },
}

impl Layout {
    pub fn size(&self) -> usize {
        self.size
    }

    pub fn align(&self) -> u32 {
        self.align
    }

    /// Layout of a primitive type: size and alignment both equal its width.
    pub fn primitive(tp: Type) -> Self {
        Self {
            size: tp.size() as usize,
            align: tp.size(),
            fields: Fields::Primitive(tp),
        }
    }

    /// Layout of a raw pointer (always 64-bit on the supported target).
    pub fn ptr() -> Self {
        Self {
            size: 8,
            align: 8,
            fields: Fields::Primitive(Type::UInt64),
        }
    }

    /// Computes the layout of a struct/tuple following the System V AMD64
    /// ABI: each field is aligned to its own alignment, and the total size is
    /// padded up to a multiple of the struct's maximum field alignment.
    pub fn strct(tps: &[Layout]) -> Self {
        let mut off = 0;
        let mut max_align = 1;
        let mut fields = Vec::new();

        for tp in tps {
            let align = tp.align;
            max_align = max_align.max(align);

            // Calculate padding needed to satisfy the field's alignment
            let padding = (align - (off % align)) % align;
            off += padding;

            fields.push((off, tp.clone()));
            off += tp.size as u32;
        }

        // The total size must be a multiple of the struct's maximum alignment
        let tail_padding = (max_align - (off % max_align)) % max_align;
        let total_size = off + tail_padding;

        Self {
            size: total_size as usize,
            align: max_align,
            fields: Fields::Struct { fields },
        }
    }

    /// Layout of a fixed-size array: `size` contiguous elements of `lt`.
    pub fn array(size: usize, lt: Layout) -> Self {
        Self {
            size: lt.size * size,
            align: lt.align,
            fields: Fields::Array {
                stride: Box::new(lt),
            },
        }
    }

    /// Layout of a union — the payload region of a tagged union (variant
    /// type, issue #36). A union is a single opaque region sized and aligned
    /// to hold any of its members; the surrounding tag records which member
    /// is active, and that member's own layout interprets the region. The
    /// `fields` are deliberately opaque (an empty struct): nothing inspects
    /// the region's internal structure, only its total size and alignment.
    pub fn union(members: &[Layout]) -> Self {
        let mut size = 0;
        let mut align = 1;
        for m in members {
            size = size.max(m.size);
            align = align.max(m.align);
        }
        Self {
            size,
            align,
            fields: Fields::Struct { fields: vec![] },
        }
    }

    /// Decides how values of this layout cross a call boundary, following the
    /// SysV rule that aggregates of at most 16 bytes are passed in registers
    /// (as an integer of matching width) and larger ones in memory.
    pub fn abi(&self) -> Abi {
        match &self.fields {
            // Base primitives just map directly to Scalar
            Fields::Primitive(tp) => Abi::Scalar(*tp),

            Fields::Array { .. } | Fields::Struct { .. } => {
                match self.size {
                    0 => Abi::Unit,

                    1..=8 => Abi::Scalar(Type::Int64),

                    9..=16 => Abi::Scalar(Type::Int128),

                    // > 16 bytes always goes to memory
                    _ => Abi::Struct,
                }
            }
        }
    }

    /// If this layout is a primitive, returns its [`Type`].
    pub(crate) fn as_primitive(&self) -> Option<Type> {
        match self.fields {
            Fields::Primitive(tp) => Some(tp),
            _ => None,
        }
    }
}

impl Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Display for Layout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.fields {
            Fields::Primitive(tp) => write!(f, "{tp}"),
            Fields::Array { stride } => {
                let count = self.size.checked_div(stride.size).unwrap_or(0);
                write!(
                    f,
                    "[{count}]{stride} (size {}, align {})",
                    self.size, self.align
                )
            }
            Fields::Struct { fields } if fields.is_empty() && self.size == 0 => write!(f, "()"),
            Fields::Struct { fields } => {
                write!(f, "{{")?;
                for (i, (off, lt)) in fields.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "+{off}: {lt}")?;
                }
                write!(f, "}} (size {}, align {})", self.size, self.align)
            }
        }
    }
}

impl Display for FuncSig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "fn(")?;
        for (i, arg) in self.args.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{arg}")?;
        }
        write!(f, ") -> {}", self.ret)
    }
}

impl Type {
    /// The language-level name of this primitive type (e.g. `i32`, `f64`),
    /// as written in source and shown in diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Type::Int8 => "i8",
            Type::Int16 => "i16",
            Type::Int32 => "i32",
            Type::Int64 => "i64",
            Type::Int128 => "i128",
            Type::UInt8 => "u8",
            Type::UInt16 => "u16",
            Type::UInt32 => "u32",
            Type::UInt64 => "u64",
            Type::UInt128 => "u128",
            Type::Float16 => "f16",
            Type::Float32 => "f32",
            Type::Float64 => "f64",
            Type::Float128 => "f128",
            Type::Bool => "bool",
            Type::Irrelevant => "Irrelevant",
        }
    }

    /// Width of this primitive type in bytes.
    pub fn size(&self) -> u32 {
        match self {
            Type::Bool => 1,
            Type::Int8 => 1,
            Type::Int16 => 2,
            Type::Int32 => 4,
            Type::Int64 => 8,
            Type::Int128 => 16,
            Type::UInt8 => 1,
            Type::UInt16 => 2,
            Type::UInt32 => 4,
            Type::UInt64 => 8,
            Type::UInt128 => 16,
            Type::Float16 => 2,
            Type::Float32 => 4,
            Type::Float64 => 8,
            Type::Float128 => 16,
            // Pointer-sized: an opaque scalar, like a machine word.
            Type::Irrelevant => 8,
        }
    }

    /// Whether this is a floating-point type.
    pub fn is_float(self) -> bool {
        matches!(
            self,
            Type::Float16 | Type::Float32 | Type::Float64 | Type::Float128
        )
    }

    /// Whether this is a signed integer type. `bool` is not.
    pub fn is_signed(self) -> bool {
        matches!(
            self,
            Type::Int8 | Type::Int16 | Type::Int32 | Type::Int64 | Type::Int128
        )
    }

    /// Whether this is an arithmetic type (integer or floating point).
    /// `bool` is not numeric.
    pub fn is_numeric(self) -> bool {
        matches!(
            self,
            Type::Int8
                | Type::Int16
                | Type::Int32
                | Type::Int64
                | Type::Int128
                | Type::UInt8
                | Type::UInt16
                | Type::UInt32
                | Type::UInt64
                | Type::UInt128
                | Type::Float16
                | Type::Float32
                | Type::Float64
                | Type::Float128
        )
    }

    /// Truncates `value` to this type's width and sign-extends signed types.
    pub fn wrap_i128(self, value: i128) -> i128 {
        let size = self.size() as usize;
        let bits = value as u128;
        let bits = if size >= 16 {
            bits
        } else {
            bits & ((1u128 << (size * 8)) - 1)
        };
        if self.is_signed() && size < 16 {
            let shift = 128 - size * 8;
            ((bits << shift) as i128) >> shift
        } else {
            bits as i128
        }
    }

    /// Truncates `value` to this type's width.
    pub fn wrap_u128(self, value: u128) -> u128 {
        let size = self.size() as usize;
        if size >= 16 {
            value
        } else {
            value & ((1u128 << (size * 8)) - 1)
        }
    }
}

/// The calling convention of a function in terms of value layouts.
#[derive(Debug, Clone)]
pub struct FuncSig {
    pub args: Vec<Layout>,
    pub ret: Layout,
}

impl FuncSig {
    /// Lowers a type-level signature ([`crate::tp::FnSig`]) into layouts.
    pub fn from_ast_sig(db: &dyn Database, loader: ModuleLoader, sig: FnSig) -> Self {
        let args = sig
            .args
            .into_iter()
            .map(|tp| tp.layout(db, loader))
            .collect();
        let ret = sig.ret.layout(db, loader);
        Self { args, ret }
    }
}

impl Display for Func {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "  sig: {}", self.sig)?;
        for (id, lt) in self.variables.iter().enumerate() {
            writeln!(f, "  var ${id}: {lt}")?;
        }
        for (id, blk) in self.blocks.iter().enumerate() {
            writeln!(f, "  block {id}:")?;
            write!(f, "{blk}")?
        }
        Ok(())
    }
}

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

/// A statically initialized global's data: raw bytes, relocations, alignment,
/// and a human-readable rendering for the IR dump.
#[derive(Debug, Clone)]
pub struct StaticData {
    pub bytes: Vec<u8>,
    pub relocs: Vec<Reloc>,
    pub align: u32,
    pub display: String,
}

impl Display for StaticData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.display)
    }
}

/// A statically initialized global: its value, mutability, and linkage.
#[derive(Debug, Clone)]
pub struct Static {
    pub value: StaticData,
    pub is_mut: bool,
    pub linkage: Linkage,
}

/// A whole lowered program: defined functions, imported (extern) signatures,
/// and statically evaluated globals.
#[derive(Debug, Clone)]
pub struct Prog {
    pub funcs: HashMap<String, Func>,
    pub externs: HashMap<String, FuncSig>,
    pub statics: HashMap<String, Static>,
}

impl Display for Prog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Sort by name so the dump is deterministic across runs (the maps
        // themselves iterate in hash order).
        let mut funcs: Vec<_> = self.funcs.iter().collect();
        funcs.sort_by_key(|(name, _)| *name);
        for (name, func) in funcs {
            writeln!(f, "fn {name:?}:")?;
            write!(f, "{func}")?;
        }

        let mut externs: Vec<_> = self.externs.iter().collect();
        externs.sort_by_key(|(name, _)| *name);
        for (name, sig) in externs {
            writeln!(f, "extern {name:?}: {sig}")?;
        }

        let mut statics: Vec<_> = self.statics.iter().collect();
        statics.sort_by_key(|(name, _)| *name);
        for (name, st) in statics {
            if st.is_mut {
                writeln!(f, "static mut {name:?} = {}", st.value)?;
            } else {
                writeln!(f, "static {name:?} = {}", st.value)?;
            }
        }

        Ok(())
    }
}
