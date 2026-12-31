//! The abstract syntax tree.
//!
//! Nodes are salsa-tracked/interned structs so that the parser's output is
//! memoized and cheap to share across compiler phases. Every expression and
//! pattern carries a [`Span`] (a byte range in its source file) used for
//! diagnostics. The parser is generated from `src/parser.lalrpop`.
//!
//! Type expressions are *syntactic*: they name types by [`Path`] (e.g.
//! `alloc::BumpCtx` or `T`) and are resolved to semantic [`crate::tp::TypeId`]s
//! by [`crate::resolve::resolve_type`] in the module where they were written.

use crate::{
    bytecode,
    common::{Binop, Unop},
    input::Source,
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

/// A qualified name written in source, e.g. `a::b::Name`.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub struct Path<'db> {
    pub segments: Vec<Ident<'db>>,
}

impl<'db> Path<'db> {
    pub fn new(segments: Vec<Ident<'db>>) -> Self {
        Self { segments }
    }

    pub fn single(ident: Ident<'db>) -> Self {
        Self {
            segments: vec![ident],
        }
    }

    pub fn last(&self) -> Option<Ident<'db>> {
        self.segments.last().copied()
    }

    /// Renders the path as written, for diagnostics.
    pub fn display(&self, db: &dyn salsa::Database) -> String {
        self.segments
            .iter()
            .map(|s| s.text(db).clone())
            .collect::<Vec<_>>()
            .join("::")
    }
}

/// A top-level definition.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub enum Def<'db> {
    /// `[pub] fn name(args) -> ret { body }` (also `extern fn`).
    Fn { def: FnDef<'db>, is_pub: bool },
    /// `[pub] type Name = <type_expr>` — a named type definition.
    Type { def: TypeDef<'db>, is_pub: bool },
    /// `[pub] module name` — declares a child module, loaded from
    /// `name.must` or `name/mod.must` next to this file. `pub` marks the
    /// module as part of the crate's public API (for library crates).
    Module {
        name: Ident<'db>,
        is_pub: bool,
        span: Span<'db>,
    },
    /// `[pub] static [mut] name: type = value`.
    Static { def: StaticDef<'db>, is_pub: bool },
}

/// A `static` definition: `static [mut] name: type = value`.
#[salsa::tracked(debug)]
pub struct StaticDef<'db> {
    #[returns(clone)]
    pub name: Ident<'db>,
    #[returns(clone)]
    pub is_mut: bool,
    #[returns(clone)]
    pub tp: TypeExprId<'db>,
    #[returns(clone)]
    pub value: ExprId<'db>,
    #[returns(clone)]
    pub span: Span<'db>,
    #[returns(clone)]
    pub sf: Source,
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
    pub tp: TypeExprId<'db>,
    #[returns(clone)]
    pub sf: Source,
}

/// One parameter of a function definition: its binding pattern, its type, and
/// whether it is *implicit* (`~name: T`). Implicit parameters are passed
/// automatically at call sites, resolved by type from the enclosing scopes
/// (issue #45); they are ordinary runtime parameters otherwise. Implicit
/// parameters may be interleaved with positional ones.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub struct FnParam<'db> {
    pub pat: PatternId<'db>,
    pub tp: TypeExprId<'db>,
    pub implicit: bool,
}

/// One argument at a call site: either a positional argument or an explicit
/// implicit argument (`~name = expr`).
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub struct CallArg<'db> {
    /// `Some(name)` for `~name = expr`; `None` for a positional argument.
    pub implicit_name: Option<Ident<'db>>,
    pub expr: ExprId<'db>,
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
    #[returns(clone)]
    pub name: Ident<'db>,
    /// The type parameters of `fn name[T, U](...)`, in declaration order.
    #[returns(clone)]
    pub params: Vec<Ident<'db>>,
    #[returns(clone)]
    pub span: Span<'db>,
    #[returns(clone)]
    pub args: Vec<FnParam<'db>>,
    #[returns(clone)]
    pub ret: Option<TypeExprId<'db>>,
    #[returns(clone)]
    pub body: Option<ExprId<'db>>,
    #[returns(clone)]
    pub sf: Source,
}

/// An interned syntactic type expression.
#[salsa::interned(debug)]
pub struct TypeExprId<'db> {
    #[returns(clone)]
    pub data: TypeExprData<'db>,
    #[returns(clone)]
    pub span: Span<'db>,
}

/// The data carried by a [`TypeExprId`].
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub enum TypeExprData<'db> {
    /// A built-in type (`i64`, `bool`, ...).
    Primitive(bytecode::Type),
    /// A named type or type parameter, e.g. `Foo`, `a::Foo`, `T`.
    Name(Path<'db>),
    /// A generic type application, e.g. `Option[i64]`, `a::Vec[T]`.
    App(Path<'db>, Vec<TypeExprId<'db>>),
    /// A struct type `.{ field: type, ... }`.
    Struct(Vec<(Ident<'db>, TypeExprId<'db>)>),
    /// A variant type `.{ alt: type | alt: type | ... }`.
    Variant(Vec<(Ident<'db>, TypeExprId<'db>)>),
    /// A tuple type; the unit type `()` is `Tuple(vec![])`.
    Tuple(Vec<TypeExprId<'db>>),
    /// `[]T` or `[]mut T`.
    Slice(TypeExprId<'db>, bool),
    /// `&T` or `&mut T`.
    Ref(TypeExprId<'db>, bool),
    /// A fixed-size array `[N; T]`.
    Array(usize, TypeExprId<'db>),
    /// A function type, optionally generic: `fn[T, U](args) -> ret`.
    Fn(FnTypeExpr<'db>),
    /// Placeholder produced after a parse error.
    Error,
}

/// The syntactic signature of a `fn(...) -> ...` type.
#[derive(Debug, Hash, Eq, PartialEq, Clone, salsa::SalsaValue)]
pub struct FnTypeExpr<'db> {
    pub params: Vec<Ident<'db>>,
    pub args: Vec<(TypeExprId<'db>, bool)>,
    pub ret: TypeExprId<'db>,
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
    /// A variable or module-qualified item reference.
    Var(Path<'db>),
    /// `callee(args)`, or — when `type_args` is non-empty — a call passing
    /// type arguments: `callee::[i64](args)`. The parser produces this from
    /// the `::` type-application syntax; an empty `type_args` is an ordinary
    /// call. Type arguments only make sense on generic function calls,
    /// which the type checker enforces. Arguments may be positional or
    /// explicit implicit arguments (`~name = expr`, issue #45).
    FnCall(ExprId<'db>, Vec<TypeExprId<'db>>, Vec<CallArg<'db>>),
    If(ExprId<'db>, ExprId<'db>, Option<ExprId<'db>>),
    While(ExprId<'db>, ExprId<'db>),
    Assign(ExprId<'db>, ExprId<'db>),

    /// `&e` — takes the address of `e`, creating a one-element pointer
    /// (`&T` / `&mut T`). Must has no borrow checker, so this is plain
    /// address-of, not a Rust-style borrow. Taking the address of a whole
    /// array `[N]T` yields `&[N]T` (which can be cast to `[]T` with `as`),
    /// taking the address of a slice yields `&[]T` (a reference to the
    /// slice, distinct from the slice itself), and taking the address of an
    /// element or field yields `&T`.
    AddressOf(ExprId<'db>),

    /// `*e` — dereferences a one-element pointer (`&T` / `&mut T`), yielding
    /// the pointed-to place.
    Deref(ExprId<'db>),

    Tuple(Vec<ExprId<'db>>),
    /// `e1; e2` — evaluate `e1` for effect, then `e2`.
    Seq(ExprId<'db>, ExprId<'db>),

    /// `Name .{ field = expr, ... }` or anonymous `.{ field = expr, ... }`.
    /// The `Option` name makes the literal's type either the named type or
    /// an anonymous struct built from the fields.
    Struct(Option<Path<'db>>, Vec<(Ident<'db>, ExprId<'db>)>),
    Field(ExprId<'db>, Ident<'db>),

    Array(Vec<ExprId<'db>>),
    /// `[e; N]` — an array of `N` copies of `e`.
    ArrayRepeat(ExprId<'db>, usize),
    Index(ExprId<'db>, ExprId<'db>),
    /// `expr[]` — a full slice over an array, reference to an array, or slice.
    IndexAll(ExprId<'db>),

    /// `start..end`.
    Range(ExprId<'db>, ExprId<'db>),

    /// `expr as type`.
    Cast(ExprId<'db>, TypeExprId<'db>),

    /// `match scrutinee { .{ tag = pat } -> body ... }` — an exhaustive
    /// pattern match on a variant value (issue #36). Each arm pairs a
    /// variant pattern with the body evaluated when that alternative is
    /// active.
    Match(ExprId<'db>, Vec<(PatternId<'db>, ExprId<'db>)>),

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
    /// `.{ tag }` or `.{ tag = subpattern }` — matches a variant value whose
    /// active alternative is `tag`, binding the payload through `subpattern`
    /// (issue #36). Part of the shared `Pattern` grammar, but only meaningful
    /// at the top level of a `match` arm; the type checker rejects it in a
    /// `let`/parameter position or nested inside another pattern.
    Variant(Ident<'db>, Option<PatternId<'db>>),
}

/// An interned identifier (variable, function, field, or type name).
#[salsa::interned(debug)]
pub struct Ident {
    #[returns(ref)]
    pub text: String,
}

/// An interned string-literal payload (used for literals and raw float text).
#[salsa::interned(debug)]
pub struct StrLit {
    #[returns(ref)]
    pub text: String,
}
