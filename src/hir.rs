//! The typed high-level intermediate representation (HIR).
//!
//! Type checking ([`crate::tp`]) produces HIR directly: every expression and
//! pattern carries its inferred (zonked) type, every name is resolved to a
//! [`VarRef`], every call argument is in parameter order with implicit
//! arguments resolved, and struct/variant literals and patterns are resolved
//! to their declaration order / alternative index. Lowering
//! ([`crate::lowerer`]) and static evaluation ([`crate::eval`]) consume HIR
//! and never consult the AST or the type checker's inference state.
//!
//! HIR is the boundary between the front end (parsing, name resolution, type
//! inference) and the back end (lowering to bytecode, codegen). Keeping it a
//! self-contained tree makes it the natural unit for crate metadata once
//! multi-crate compilation lands.

use crate::{
    ast::StrLit,
    bytecode,
    common::{Binop, Unop},
};

pub use crate::{
    ast::{Ident, Span},
    module::DefId,
    tp::{TypeData, TypeId, VarRef},
};

/// A typed expression.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct Expr<'db> {
    pub kind: ExprKind<'db>,
    /// The expression's inferred type, zonked (no inference variables).
    pub tp: TypeId<'db>,
    pub span: Span<'db>,
}

/// The data carried by a typed [`Expr`].
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub enum ExprKind<'db> {
    Int(u64),
    Float(StrLit<'db>),
    Bool(bool),
    Char(u8),
    Str(StrLit<'db>),
    Binop(Binop, Box<Expr<'db>>, Box<Expr<'db>>),
    Unop(Unop, Box<Expr<'db>>),
    /// `let pat = init in body`.
    Let(Pattern<'db>, Box<Expr<'db>>, Box<Expr<'db>>),
    /// A resolved variable reference (local binding or top-level item).
    Var(VarRef<'db>),
    /// A call with its callee, written type arguments, and arguments in
    /// parameter order (implicit arguments resolved).
    Call {
        callee: Box<Expr<'db>>,
        type_args: Vec<TypeExpr<'db>>,
        args: Vec<CallArg<'db>>,
    },
    If(Box<Expr<'db>>, Box<Expr<'db>>, Option<Box<Expr<'db>>>),
    While(Box<Expr<'db>>, Box<Expr<'db>>),
    Assign(Box<Expr<'db>>, Box<Expr<'db>>),
    AddressOf(Box<Expr<'db>>),
    Deref(Box<Expr<'db>>),
    Tuple(Vec<Expr<'db>>),
    Seq(Box<Expr<'db>>, Box<Expr<'db>>),
    /// A struct literal whose fields are in the struct type's declaration
    /// order. `tp_expr` is the written type name for a named literal
    /// (`Name .{ ... }`).
    Struct {
        tp_expr: Option<TypeExpr<'db>>,
        fields: Vec<(Ident<'db>, Expr<'db>)>,
    },
    /// A variant value selecting alternative `tag_index` with `payload`.
    /// `tp_expr` is the written type name for an explicit up-cast
    /// (`Name .{ tag = ... }`).
    Variant {
        tag_index: usize,
        tp_expr: Option<TypeExpr<'db>>,
        payload: Box<Expr<'db>>,
    },
    Field {
        base: Box<Expr<'db>>,
        field: Ident<'db>,
    },
    Array(Vec<Expr<'db>>),
    ArrayRepeat(Box<Expr<'db>>, usize),
    Index(Box<Expr<'db>>, Box<Expr<'db>>),
    Range(Box<Expr<'db>>, Box<Expr<'db>>),
    Cast {
        expr: Box<Expr<'db>>,
        to: TypeExpr<'db>,
    },
    Match {
        scrutinee: Box<Expr<'db>>,
        arms: Vec<MatchArm<'db>>,
    },
    /// Placeholder produced after an earlier error.
    Error,
}

/// One arm of a `match` expression.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct MatchArm<'db> {
    pub pat: Pattern<'db>,
    pub body: Expr<'db>,
}

/// One argument of a call after implicit resolution, in parameter order.
///
/// Implicit arguments are resolved to ordinary expressions (a variable or a
/// chain of field projections); `implicit` records that the argument was
/// synthesized rather than written at the call site, for tooling such as
/// inlay hints.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct CallArg<'db> {
    pub expr: Expr<'db>,
    /// The parameter type the argument is passed as.
    pub tp: TypeId<'db>,
    pub implicit: bool,
}

/// A typed pattern.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct Pattern<'db> {
    pub kind: PatternKind<'db>,
    /// The type of the value the pattern matches.
    pub tp: TypeId<'db>,
    pub span: Span<'db>,
}

/// The data carried by a typed [`Pattern`].
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub enum PatternKind<'db> {
    /// `_`.
    Wildcard,
    /// A variable binding, optionally `mut`.
    Var(Ident<'db>, bool),
    /// `(p1, p2, ...)`.
    Tuple(Vec<Pattern<'db>>),
    /// `.{ tag }` / `.{ tag = subpattern }` with the alternative index
    /// resolved against the scrutinee's variant type.
    Variant {
        tag_index: usize,
        payload: Option<Box<Pattern<'db>>>,
    },
    /// Placeholder produced after an earlier error.
    Error,
}

/// A written type expression, resolved to its semantic type.
///
/// HIR keeps the written type syntax (with spans) alongside the resolved
/// [`TypeId`] so tooling can answer hover and go-to-definition queries on type
/// names without consulting the AST.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct TypeExpr<'db> {
    pub kind: TypeExprKind<'db>,
    /// The resolved type this expression denotes.
    pub tp: TypeId<'db>,
    pub span: Span<'db>,
}

/// The data carried by a typed [`TypeExpr`].
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub enum TypeExprKind<'db> {
    /// A built-in type (`i64`, `bool`, ...).
    Primitive(bytecode::Type),
    /// A named type or type parameter (`Foo`, `a::Foo`, `T`).
    Name {
        /// The written name (the last path segment).
        name: Ident<'db>,
        /// The resolved type definition, if the name resolved to one.
        def: Option<DefId<'db>>,
        /// Whether the name refers to a type parameter in scope.
        is_param: bool,
    },
    /// A generic type application (`Name[A, B]`).
    App {
        /// The written name (the last path segment).
        name: Ident<'db>,
        /// The resolved type definition, if the name resolved to one.
        def: Option<DefId<'db>>,
        args: Vec<TypeExpr<'db>>,
    },
    /// A struct type `.{ field: type, ... }`.
    Struct(Vec<(Ident<'db>, TypeExpr<'db>)>),
    /// A variant type `.{ alt: type | alt: type | ... }`.
    Variant(Vec<(Ident<'db>, TypeExpr<'db>)>),
    /// A tuple type; the unit type `()` is `Tuple(vec![])`.
    Tuple(Vec<TypeExpr<'db>>),
    /// `[]T` or `[]mut T`.
    Slice(Box<TypeExpr<'db>>, bool),
    /// `&T` or `&mut T`.
    Ref(Box<TypeExpr<'db>>, bool),
    /// A fixed-size array `[N; T]`.
    Array(usize, Box<TypeExpr<'db>>),
    /// A function type, optionally generic: `fn[T, U](args) -> ret`.
    Fn {
        params: Vec<Ident<'db>>,
        args: Vec<(TypeExpr<'db>, bool)>,
        ret: Box<TypeExpr<'db>>,
    },
    /// Placeholder produced after an earlier error.
    Error,
}

/// One parameter of a typed function definition.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct Param<'db> {
    pub pat: Pattern<'db>,
    pub implicit: bool,
}

/// A type-checked function definition.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct FnDef<'db> {
    pub name: Ident<'db>,
    pub is_ext: bool,
    pub is_pub: bool,
    pub type_params: Vec<Ident<'db>>,
    pub params: Vec<Param<'db>>,
    /// The written type expressions of `params`, parallel to `params`.
    pub param_types: Vec<TypeExpr<'db>>,
    pub ret: TypeId<'db>,
    /// The written return type expression, if the function has one.
    pub ret_type: Option<TypeExpr<'db>>,
    pub body: Option<Expr<'db>>,
    pub span: Span<'db>,
}

/// A type-checked `static` definition.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct StaticDef<'db> {
    pub name: Ident<'db>,
    pub is_mut: bool,
    pub is_pub: bool,
    pub tp: TypeId<'db>,
    /// The written type expression of the static.
    pub tp_expr: TypeExpr<'db>,
    pub value: Expr<'db>,
    pub span: Span<'db>,
}

/// A type-checked `type` definition.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct TypeDef<'db> {
    pub name: Ident<'db>,
    pub params: Vec<Ident<'db>>,
    pub tp: TypeId<'db>,
    /// The written right-hand side type expression.
    pub rhs: TypeExpr<'db>,
    pub is_pub: bool,
    pub span: Span<'db>,
}

/// A type-checked top-level item.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub enum Item<'db> {
    Fn(FnDef<'db>),
    Static(StaticDef<'db>),
    Type(TypeDef<'db>),
    Module {
        name: Ident<'db>,
        is_pub: bool,
        span: Span<'db>,
    },
}

impl<'db> Item<'db> {
    /// The item's name.
    pub fn name(&self) -> Ident<'db> {
        match self {
            Item::Fn(def) => def.name,
            Item::Static(def) => def.name,
            Item::Type(def) => def.name,
            Item::Module { name, .. } => *name,
        }
    }
}
