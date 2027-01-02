//! Operator enums shared by the AST, type checker, IR, and codegen.

use std::fmt::Display;

/// Binary operators.
#[derive(Debug, Hash, Eq, PartialEq, Clone, Copy, salsa::SalsaValue)]
pub enum Binop {
    // Arithmetic
    Add,
    Sub,
    Mul,
    Div,
    Mod,

    // Comparison
    Eq,
    Lt,
    Gt,
    Le,
    Ge,
    NEq,

    // Boolean
    And,
    Or,

    // Bitwise
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

impl Display for Binop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let str = match self {
            Binop::Add => "add",
            Binop::Sub => "sub",
            Binop::Mul => "mul",
            Binop::Div => "div",
            Binop::Mod => "mod",
            Binop::Eq => "eq",
            Binop::Lt => "lt",
            Binop::Gt => "gt",
            Binop::Le => "le",
            Binop::Ge => "ge",
            Binop::NEq => "neq",
            Binop::And => "and",
            Binop::Or => "or",
            Binop::BitAnd => "bitand",
            Binop::BitOr => "bitor",
            Binop::BitXor => "bitxor",
            Binop::Shl => "shl",
            Binop::Shr => "shr",
        };
        write!(f, "{}", str)
    }
}

/// Unary operators.
#[derive(Debug, Hash, Eq, PartialEq, Clone, Copy, salsa::SalsaValue)]
pub enum Unop {
    /// Logical negation (`!`).
    Not,
    /// Arithmetic negation (`-`).
    Neg,
}

impl Display for Unop {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let str = match self {
            Unop::Not => "not",
            Unop::Neg => "neg",
        };
        write!(f, "{}", str)
    }
}
