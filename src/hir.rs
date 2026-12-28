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
    ast::{Ident, Span, StrLit},
    common::{Binop, Unop},
    module::ModuleId,
    tp::{ImplicitKind, TypeId, VarRef},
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
        type_args: Vec<TypeId<'db>>,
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
    /// order.
    Struct(Vec<(Ident<'db>, Expr<'db>)>),
    /// A variant value selecting alternative `tag_index` with `payload`.
    Variant {
        tag_index: usize,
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
        to: TypeId<'db>,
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
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct CallArg<'db> {
    pub value: CallArgValue<'db>,
    /// The parameter type the argument is passed as.
    pub tp: TypeId<'db>,
}

/// Where a resolved call argument comes from.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub enum CallArgValue<'db> {
    /// An expression written at the call site.
    Expr(Expr<'db>),
    /// An implicit value the type checker resolved from scope.
    Implicit(ImplicitKind<'db>),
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
    pub ret: TypeId<'db>,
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
    pub value: Expr<'db>,
    pub span: Span<'db>,
}

/// A type-checked `type` definition.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct TypeDef<'db> {
    pub name: Ident<'db>,
    pub params: Vec<Ident<'db>>,
    pub tp: TypeId<'db>,
    pub is_pub: bool,
    pub span: Span<'db>,
}

/// A top-level item in a typed module.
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

/// A typed module: its identity and top-level items.
#[derive(Debug, Clone, PartialEq, salsa::SalsaValue)]
pub struct Module<'db> {
    pub module: ModuleId,
    pub items: Vec<Item<'db>>,
}
