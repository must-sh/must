//! The abstract syntax tree.
//!
//! Nodes are salsa-tracked/interned structs so that the parser's output is
//! memoized and cheap to share across compiler phases. Every expression and
//! pattern carries a [`Span`] (a byte range in its source file) used for
//! diagnostics. The parser is generated from `src/parser.lalrpop`.

use crate::{
    bytecode,
    common::{Binop, Unop},
    input::Source,
    tp::TypeId,
};

/// A byte range `[start_byte, end_byte)` within a single source file.
#[salsa::tracked(debug)]
pub struct Span<'db> {
    #[returns(clone)]
    pub start_byte: usize,
    #[returns(clone)]
    pub end_byte: usize,
}

/// A parsed source file: its top-level definitions.
#[salsa::tracked(debug)]
pub struct File<'db> {
    #[returns(clone)]
    pub defs: Vec<Def<'db>>,
}

/// A top-level definition.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub enum Def<'db> {
    /// `fn name(args) -> ret { body }` (also `extern fn`).
    Fn(FnDef<'db>),
    /// `type Name = <type_expr>` — a named type definition.
    Type(TypeDef<'db>),
    /// `import "path"` — pulls another file's definitions into scope.
    Import(StrLit<'db>),
    /// `static [mut] name: type = value`.
    Static {
        name: Ident<'db>,
        is_mut: bool,
        tp: TypeId<'db>,
        value: ExprId<'db>,
    },
}

/// A `type` definition: `type Name[T, ...] = <type_expr>`. The right-hand
/// side is usually a struct type (`.{ field: type, ... }`), but any type
/// expression is allowed.
///
/// `params` are the type parameters declared by the definition. With an
/// empty list the type is a plain named type (nominal, one-way coercion).
/// With a non-empty list it is *generic*: use sites apply concrete type
/// arguments (`Name[i64, u8]`), which substitute the parameters in the
/// definition. Instantiations are nominal like named types.
#[salsa::tracked(debug)]
pub struct TypeDef<'db> {
    #[returns(clone)]
    pub name: Ident<'db>,
    /// The type parameters of `type Name[T, U] = ...`, in declaration order.
    #[returns(clone)]
    pub params: Vec<Ident<'db>>,
    #[returns(clone)]
    pub span: Span<'db>,
    #[returns(clone)]
    pub tp: TypeId<'db>,
    #[returns(clone)]
    pub sf: Source,
}

/// A function definition. `is_ext` marks `extern` functions, which may lack
/// a body (in which case they are only declared/imported from the C side).
///
/// `params` are the type parameters declared by the definition
/// (`fn name[T, U](...)`). Generic functions are *type-erased*: compiled
/// exactly once, with no per-instantiation code generation, so a type
/// parameter may only appear in size-independent positions (see the
/// erasure check in `driver::type_check_func`).
#[salsa::tracked(debug)]
pub struct FnDef<'db> {
    #[returns(clone)]
    pub is_ext: bool,
    pub name: Ident<'db>,
    /// The type parameters of `fn name[T, U](...)`, in declaration order.
    #[returns(clone)]
    pub params: Vec<Ident<'db>>,
    #[returns(clone)]
    pub span: Span<'db>,
    #[returns(clone)]
    pub args: Vec<(PatternId<'db>, TypeId<'db>)>,
    #[returns(clone)]
    pub ret: Option<TypeId<'db>>,
    #[returns(clone)]
    pub body: Option<ExprId<'db>>,
    #[returns(clone)]
    pub sf: Source,
}

/// An interned expression node.
#[salsa::interned(debug)]
pub struct ExprId {
    #[returns(clone)]
    pub data: ExprData<'db>,
    #[returns(clone)]
    pub span: Span<'db>,
}

/// The data carried by an [`ExprId`].
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub enum ExprData<'db> {
    Int(u64),
    /// Float literal; text is kept unparsed until lowering.
    Float(StrLit<'db>),
    Bool(bool),
    Char(u8),
    /// String literal; the text is already unescaped.
    Str(StrLit<'db>),
    Binop(Binop, ExprId<'db>, ExprId<'db>),
    Unop(Unop, ExprId<'db>),
    /// `let pat = e1 in e2`.
    Let(PatternId<'db>, ExprId<'db>, ExprId<'db>),
    Var(Ident<'db>),
    /// `callee(args)`, or — when `type_args` is non-empty — a call passing
    /// type arguments: `callee[type_args](args)`. The parser produces this
    /// from the ordinary index-and-call syntax `f[i64](y)`; an empty
    /// `type_args` is an ordinary call. Type arguments only make sense on
    /// generic function calls, which the type checker enforces.
    FnCall(ExprId<'db>, Vec<TypeId<'db>>, Vec<ExprId<'db>>),
    /// A primitive type name (`i64`, `bool`, ...) used where a value is
    /// expected. Only produced inside index brackets — `f[i64](y)` — where
    /// the parser reinterprets the contents as type arguments; reaching the
    /// type checker as a value is an error.
    TypeRef(bytecode::Type),
    If(ExprId<'db>, ExprId<'db>, Option<ExprId<'db>>),
    While(ExprId<'db>, ExprId<'db>),
    Assign(ExprId<'db>, ExprId<'db>),

    /// `&e` — creates a capability (a bounds-checked reference) to `e`.
    /// Must has no borrow checker, so this is plain address-of, not a
    /// Rust-style borrow. The result is a slice-like capability: over the
    /// whole array for `[N; T]`, or over a single element otherwise.
    AddressOf(ExprId<'db>),

    Tuple(Vec<ExprId<'db>>),
    /// `e1; e2` — evaluate `e1` for effect, then `e2`.
    Seq(ExprId<'db>, ExprId<'db>),

    /// `Name .{ field = expr, ... }` or anonymous `.{ field = expr, ... }`.
    /// The `Option` name makes the literal's type either the named type or
    /// an anonymous struct built from the fields.
    Struct(Option<Ident<'db>>, Vec<(Ident<'db>, ExprId<'db>)>),
    Field(ExprId<'db>, Ident<'db>),

    Array(Vec<ExprId<'db>>),
    /// `e1[e2]` — indexing. `e2s` holds the bracket contents; an ordinary
    /// index has exactly one, while `f[i64, u8](y)` (type arguments) has
    /// several and is reinterpreted into [`ExprData::FnCall`] by the parser.
    Index(ExprId<'db>, Vec<ExprId<'db>>),

    /// `start..end`.
    Range(ExprId<'db>, ExprId<'db>),

    /// `expr as type`.
    Cast(ExprId<'db>, TypeId<'db>),

    /// Placeholder produced after a parse error; type-checking treats it as
    /// the [`crate::tp::TypeData::Error`] type.
    Error,
}

/// An interned pattern node.
#[salsa::interned(debug)]
pub struct PatternId {
    #[returns(clone)]
    pub data: PatternData<'db>,
    #[returns(clone)]
    pub span: Span<'db>,
}

/// The data carried by a [`PatternId`].
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub enum PatternData<'db> {
    /// `_` — matches anything, binds nothing.
    Wildcard,
    /// A variable name, optionally `mut`.
    Var(Ident<'db>, bool),
    /// `(p1, p2, ...)`.
    Tuple(Vec<PatternId<'db>>),
}

/// An interned identifier (variable, function, field, or type name).
#[salsa::interned(debug)]
pub struct Ident {
    #[returns(ref)]
    pub text: String,
}

/// An interned string-literal payload (used for literals, import paths, and
/// raw float text).
#[salsa::interned(debug)]
pub struct StrLit {
    #[returns(ref)]
    pub text: String,
}
