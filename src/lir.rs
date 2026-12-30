//! A simplified typed intermediate representation for constant evaluation.
//!
//! HIR carries rich types (named types, generic instantiations, inference
//! variables) and high-level constructs (implicit arguments, TDNR, field
//! names, patterns). The LIR resolves all of that: types are concrete and
//! structural, field accesses use indices, locals use unique indices, and
//! patterns are desugared into `let`s and `Switch`es. Calls are absent
//! (static initializers cannot call functions).

use std::collections::HashMap;

use salsa::Database;

use crate::{
    ast::Ident,
    bytecode::{self, Type as PrimType},
    common::{Binop, Unop},
    hir,
    module::ModuleLoader,
    resolve::{self, ValueItem},
    tp::{self, TypeData, TypeId, VarRef},
};

/// A concrete integer type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntType {
    I8,
    I16,
    I32,
    I64,
    I128,
    U8,
    U16,
    U32,
    U64,
    U128,
}

impl IntType {
    pub fn is_signed(self) -> bool {
        matches!(
            self,
            IntType::I8 | IntType::I16 | IntType::I32 | IntType::I64 | IntType::I128
        )
    }

    pub fn size(self) -> usize {
        match self {
            IntType::I8 | IntType::U8 => 1,
            IntType::I16 | IntType::U16 => 2,
            IntType::I32 | IntType::U32 => 4,
            IntType::I64 | IntType::U64 => 8,
            IntType::I128 | IntType::U128 => 16,
        }
    }

    /// Truncates `value` to this type's width and sign-extends signed types.
    pub fn wrap_i128(self, value: i128) -> i128 {
        let size = self.size();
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
        let size = self.size();
        if size >= 16 {
            value
        } else {
            value & ((1u128 << (size * 8)) - 1)
        }
    }

    pub fn to_bytecode(self) -> PrimType {
        match self {
            IntType::I8 => PrimType::Int8,
            IntType::I16 => PrimType::Int16,
            IntType::I32 => PrimType::Int32,
            IntType::I64 => PrimType::Int64,
            IntType::I128 => PrimType::Int128,
            IntType::U8 => PrimType::UInt8,
            IntType::U16 => PrimType::UInt16,
            IntType::U32 => PrimType::UInt32,
            IntType::U64 => PrimType::UInt64,
            IntType::U128 => PrimType::UInt128,
        }
    }
}

/// A concrete floating-point type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FloatType {
    F32,
    F64,
}

impl FloatType {
    pub fn size(self) -> usize {
        match self {
            FloatType::F32 => 4,
            FloatType::F64 => 8,
        }
    }

    pub fn to_bytecode(self) -> PrimType {
        match self {
            FloatType::F32 => PrimType::Float32,
            FloatType::F64 => PrimType::Float64,
        }
    }
}

/// A concrete, structural type: no named types, generics, or inference
/// variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LirType {
    Int(IntType),
    Float(FloatType),
    Bool,
    Unit,
    Struct(Vec<LirType>),
    Array(usize, Box<LirType>),
    Union(Vec<LirType>),
    Slice(Box<LirType>),
    Ref(Box<LirType>),
    Fn(Vec<LirType>, Box<LirType>),
}

impl LirType {
    /// The memory layout of this type.
    pub fn layout(&self) -> bytecode::Layout {
        match self {
            LirType::Int(tp) => bytecode::Layout::primitive(tp.to_bytecode()),
            LirType::Float(tp) => bytecode::Layout::primitive(tp.to_bytecode()),
            LirType::Bool => bytecode::Layout::primitive(PrimType::Bool),
            LirType::Unit => bytecode::Layout::strct(&[]),
            LirType::Struct(fields) => {
                bytecode::Layout::strct(&fields.iter().map(|tp| tp.layout()).collect::<Vec<_>>())
            }
            LirType::Array(n, elem) => bytecode::Layout::array(*n, elem.layout()),
            LirType::Union(alts) => {
                bytecode::Layout::union(&alts.iter().map(|tp| tp.layout()).collect::<Vec<_>>())
            }
            LirType::Slice(_) => bytecode::Layout::strct(&[
                bytecode::Layout::ptr(),
                bytecode::Layout::primitive(PrimType::UInt64),
            ]),
            LirType::Ref(_) | LirType::Fn(..) => bytecode::Layout::ptr(),
        }
    }

    pub fn size(&self) -> usize {
        self.layout().size()
    }

    pub fn align(&self) -> u32 {
        self.layout().align()
    }
}

/// A lowered expression with its concrete type.
#[derive(Debug, Clone, PartialEq)]
pub struct LirExpr {
    pub kind: LirExprKind,
    pub tp: LirType,
}

#[derive(Debug, Clone, PartialEq)]
pub enum LirExprKind {
    Int(u128),
    Float(f64),
    Bool(bool),
    Str(String),
    Binop(Binop, Box<LirExpr>, Box<LirExpr>),
    Unop(Unop, Box<LirExpr>),
    /// Binds a fresh local index to `init` for the extent of `body`.
    Let(usize, Box<LirExpr>, Box<LirExpr>),
    Var(LirVar),
    If(Box<LirExpr>, Box<LirExpr>, Option<Box<LirExpr>>),
    While(Box<LirExpr>, Box<LirExpr>),
    Assign(Box<LirExpr>, Box<LirExpr>),
    AddressOf(Box<LirExpr>),
    Deref(Box<LirExpr>),
    Seq(Box<LirExpr>, Box<LirExpr>),
    /// A struct or tuple: fields in declaration order.
    Struct(Vec<LirExpr>),
    Field {
        base: Box<LirExpr>,
        index: usize,
    },
    Array(Vec<LirExpr>),
    ArrayRepeat(Box<LirExpr>, usize),
    Index(Box<LirExpr>, Box<LirExpr>),
    /// `base[]` — a full slice over an array, reference to an array, or slice.
    IndexAll(Box<LirExpr>),
    /// `base[start..end]` — a sub-slice.
    Slice {
        base: Box<LirExpr>,
        range: Box<LirExpr>,
    },
    IntToInt {
        expr: Box<LirExpr>,
        to: IntType,
    },
    IntToFloat {
        expr: Box<LirExpr>,
        to: FloatType,
    },
    IntToBool {
        expr: Box<LirExpr>,
    },
    FloatToInt {
        expr: Box<LirExpr>,
        to: IntType,
    },
    FloatToFloat {
        expr: Box<LirExpr>,
        to: FloatType,
    },
    FloatToBool {
        expr: Box<LirExpr>,
    },
    BoolToInt {
        expr: Box<LirExpr>,
        to: IntType,
    },
    BoolToFloat {
        expr: Box<LirExpr>,
        to: FloatType,
    },
    /// A call to a statically named function.
    Call {
        callee: String,
        args: Vec<LirExpr>,
    },
    /// A call through a function pointer.
    CallDynamic {
        callee: Box<LirExpr>,
        args: Vec<LirExpr>,
    },
    /// Dispatches on an integer tag, selecting the matching arm or the
    /// default. Patterns are desugared before reaching this point.
    Switch {
        scrutinee: Box<LirExpr>,
        arms: Vec<(usize, LirExpr)>,
        default: Option<Box<LirExpr>>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LirVar {
    Local(usize),
    Static(String),
    Fn(String),
}

/// Lowers a resolved type to a concrete LIR type.
pub fn lower_type<'a>(db: &'a dyn Database, loader: ModuleLoader, tp: TypeId<'a>) -> LirType {
    let tp = tp::expand_type(db, loader, tp).unwrap_or(tp);
    match tp.data(db) {
        TypeData::Primitive(prim) => match prim {
            PrimType::Bool => LirType::Bool,
            PrimType::Int8 => LirType::Int(IntType::I8),
            PrimType::Int16 => LirType::Int(IntType::I16),
            PrimType::Int32 => LirType::Int(IntType::I32),
            PrimType::Int64 => LirType::Int(IntType::I64),
            PrimType::Int128 => LirType::Int(IntType::I128),
            PrimType::UInt8 => LirType::Int(IntType::U8),
            PrimType::UInt16 => LirType::Int(IntType::U16),
            PrimType::UInt32 => LirType::Int(IntType::U32),
            PrimType::UInt64 => LirType::Int(IntType::U64),
            PrimType::UInt128 => LirType::Int(IntType::U128),
            PrimType::Float32 => LirType::Float(FloatType::F32),
            PrimType::Float64 => LirType::Float(FloatType::F64),
            other => unreachable!("unsupported primitive type in static initializer: {other:?}"),
        },
        TypeData::Tuple(tps) if tps.is_empty() => LirType::Unit,
        TypeData::Tuple(tps) => LirType::Struct(
            tps.into_iter()
                .map(|tp| lower_type(db, loader, tp))
                .collect(),
        ),
        TypeData::Struct(fields) => LirType::Struct(
            fields
                .into_iter()
                .map(|(_, tp)| lower_type(db, loader, tp))
                .collect(),
        ),
        TypeData::Variant(alts) => LirType::Struct(vec![
            LirType::Int(IntType::U64),
            LirType::Union(
                alts.into_iter()
                    .map(|(_, tp)| lower_type(db, loader, tp))
                    .collect(),
            ),
        ]),
        TypeData::Slice(elem, _) => LirType::Slice(Box::new(lower_type(db, loader, elem))),
        TypeData::Ref(inner, _) => LirType::Ref(Box::new(lower_type(db, loader, inner))),
        TypeData::Array(n, elem) => LirType::Array(n, Box::new(lower_type(db, loader, elem))),
        TypeData::Fn(sig) => LirType::Fn(
            sig.args
                .into_iter()
                .map(|tp| lower_type(db, loader, tp))
                .collect(),
            Box::new(lower_type(db, loader, sig.ret)),
        ),
        TypeData::Range => {
            LirType::Struct(vec![LirType::Int(IntType::U64), LirType::Int(IntType::U64)])
        }
        TypeData::Named(_) | TypeData::NamedApp(..) => {
            unreachable!("expand_type resolves named types")
        }
        TypeData::Error | TypeData::Infer(_) | TypeData::Param(_) => {
            unreachable!("invalid type in static initializer")
        }
    }
}

/// Lowers a type-checked expression to a LIR expression.
pub fn lower_expr<'a>(db: &'a dyn Database, loader: ModuleLoader, e: &hir::Expr<'a>) -> LirExpr {
    let mut lowerer = Lowerer {
        db,
        loader,
        scopes: vec![HashMap::new()],
        next_local: 0,
    };
    lowerer.lower_expr(e)
}

struct Lowerer<'a> {
    db: &'a dyn Database,
    loader: ModuleLoader,
    scopes: Vec<HashMap<Ident<'a>, usize>>,
    next_local: usize,
}

impl<'a> Lowerer<'a> {
    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    fn lookup(&self, name: Ident<'a>) -> Option<usize> {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(&name).copied())
    }

    fn new_local(&mut self) -> usize {
        let index = self.next_local;
        self.next_local += 1;
        index
    }

    fn lower_expr(&mut self, e: &hir::Expr<'a>) -> LirExpr {
        let tp = lower_type(self.db, self.loader, e.tp);
        let kind = match &e.kind {
            hir::ExprKind::Int(n) => LirExprKind::Int(*n as u128),
            hir::ExprKind::Float(s) => LirExprKind::Float(s.text(self.db).parse().unwrap()),
            hir::ExprKind::Bool(b) => LirExprKind::Bool(*b),
            hir::ExprKind::Char(c) => LirExprKind::Int(*c as u128),
            hir::ExprKind::Str(s) => LirExprKind::Str(s.text(self.db).clone()),
            hir::ExprKind::Binop(op, e1, e2) => LirExprKind::Binop(
                *op,
                Box::new(self.lower_expr(e1)),
                Box::new(self.lower_expr(e2)),
            ),
            hir::ExprKind::Unop(op, e1) => LirExprKind::Unop(*op, Box::new(self.lower_expr(e1))),
            hir::ExprKind::Let(pat, init, body) => {
                let init = self.lower_expr(init);
                self.push_scope();
                let result = self.bind_pattern(pat, init, body);
                self.pop_scope();
                return result;
            }
            hir::ExprKind::Var(var_ref) => LirExprKind::Var(self.lower_var(*var_ref)),
            hir::ExprKind::Call { callee, args, .. } => {
                let args = args.iter().map(|arg| self.lower_expr(&arg.expr)).collect();
                match &callee.kind {
                    hir::ExprKind::Var(VarRef::Global(id)) => {
                        match resolve::value_by_id(self.db, self.loader, *id) {
                            Some(ValueItem::Function { symbol, .. }) => LirExprKind::Call {
                                callee: symbol,
                                args,
                            },
                            _ => LirExprKind::CallDynamic {
                                callee: Box::new(self.lower_expr(callee)),
                                args,
                            },
                        }
                    }
                    _ => LirExprKind::CallDynamic {
                        callee: Box::new(self.lower_expr(callee)),
                        args,
                    },
                }
            }
            hir::ExprKind::If(cond, th, el) => LirExprKind::If(
                Box::new(self.lower_expr(cond)),
                Box::new(self.lower_expr(th)),
                el.as_ref().map(|el| Box::new(self.lower_expr(el))),
            ),
            hir::ExprKind::While(cond, body) => LirExprKind::While(
                Box::new(self.lower_expr(cond)),
                Box::new(self.lower_expr(body)),
            ),
            hir::ExprKind::Assign(lhs, rhs) => LirExprKind::Assign(
                Box::new(self.lower_expr(lhs)),
                Box::new(self.lower_expr(rhs)),
            ),
            hir::ExprKind::AddressOf(inner) => {
                LirExprKind::AddressOf(Box::new(self.lower_expr(inner)))
            }
            hir::ExprKind::Deref(inner) => LirExprKind::Deref(Box::new(self.lower_expr(inner))),
            hir::ExprKind::Tuple(exprs) => {
                LirExprKind::Struct(exprs.iter().map(|e| self.lower_expr(e)).collect())
            }
            hir::ExprKind::Seq(e1, e2) => {
                LirExprKind::Seq(Box::new(self.lower_expr(e1)), Box::new(self.lower_expr(e2)))
            }
            hir::ExprKind::Struct(fields) => {
                LirExprKind::Struct(fields.iter().map(|(_, e)| self.lower_expr(e)).collect())
            }
            hir::ExprKind::Variant { tag_index, payload } => LirExprKind::Struct(vec![
                LirExpr {
                    kind: LirExprKind::Int(*tag_index as u128),
                    tp: LirType::Int(IntType::U64),
                },
                self.lower_expr(payload),
            ]),
            hir::ExprKind::Field { base, field } => {
                let index = hir_field_index(self.db, self.loader, base.tp, *field);
                let base = self.lower_expr(base);
                LirExprKind::Field {
                    base: Box::new(base),
                    index,
                }
            }
            hir::ExprKind::Array(exprs) => {
                LirExprKind::Array(exprs.iter().map(|e| self.lower_expr(e)).collect())
            }
            hir::ExprKind::ArrayRepeat(expr, n) => {
                LirExprKind::ArrayRepeat(Box::new(self.lower_expr(expr)), *n)
            }
            hir::ExprKind::Index(base, idx) => {
                let is_range = is_range_type(self.db, self.loader, idx.tp);
                let base = self.lower_expr(base);
                let idx = self.lower_expr(idx);
                if is_range {
                    LirExprKind::Slice {
                        base: Box::new(base),
                        range: Box::new(idx),
                    }
                } else {
                    LirExprKind::Index(Box::new(base), Box::new(idx))
                }
            }
            hir::ExprKind::IndexAll(base) => LirExprKind::IndexAll(Box::new(self.lower_expr(base))),
            hir::ExprKind::Range(start, end) => {
                LirExprKind::Struct(vec![self.lower_expr(start), self.lower_expr(end)])
            }
            hir::ExprKind::Cast { expr, to } => {
                let to_tp = lower_type(self.db, self.loader, *to);
                let inner = self.lower_expr(expr);
                match (&inner.tp, &to_tp) {
                    // Pointer-to-pointer, slice-to-slice, and bool-to-bool
                    // casts are no-ops at runtime; only the type changes.
                    (LirType::Ref(_), LirType::Ref(_))
                    | (LirType::Slice(_), LirType::Slice(_))
                    | (LirType::Bool, LirType::Bool) => {
                        return LirExpr {
                            kind: inner.kind,
                            tp: to_tp,
                        };
                    }
                    (LirType::Int(_), LirType::Int(to)) => LirExprKind::IntToInt {
                        expr: Box::new(inner),
                        to: *to,
                    },
                    (LirType::Int(_), LirType::Float(to)) => LirExprKind::IntToFloat {
                        expr: Box::new(inner),
                        to: *to,
                    },
                    (LirType::Int(_), LirType::Bool) => LirExprKind::IntToBool {
                        expr: Box::new(inner),
                    },
                    (LirType::Float(_), LirType::Int(to)) => LirExprKind::FloatToInt {
                        expr: Box::new(inner),
                        to: *to,
                    },
                    (LirType::Float(_), LirType::Float(to)) => LirExprKind::FloatToFloat {
                        expr: Box::new(inner),
                        to: *to,
                    },
                    (LirType::Float(_), LirType::Bool) => LirExprKind::FloatToBool {
                        expr: Box::new(inner),
                    },
                    (LirType::Bool, LirType::Int(to)) => LirExprKind::BoolToInt {
                        expr: Box::new(inner),
                        to: *to,
                    },
                    (LirType::Bool, LirType::Float(to)) => LirExprKind::BoolToFloat {
                        expr: Box::new(inner),
                        to: *to,
                    },
                    _ => unreachable!("type checker rejected this cast"),
                }
            }
            hir::ExprKind::Match { scrutinee, arms } => {
                return self.lower_match(scrutinee, arms, tp);
            }
            hir::ExprKind::Error => unreachable!("error expression in static initializer"),
        };
        LirExpr { kind, tp }
    }

    fn lower_var(&mut self, var_ref: VarRef<'a>) -> LirVar {
        match var_ref {
            VarRef::Local(name) => {
                let index = self.lookup(name).expect("local was bound");
                LirVar::Local(index)
            }
            VarRef::Global(id) => match resolve::value_by_id(self.db, self.loader, id) {
                Some(ValueItem::Function { symbol, .. }) => LirVar::Fn(symbol),
                Some(ValueItem::Static { symbol, .. }) => LirVar::Static(symbol),
                None => unreachable!("unresolved global in static initializer"),
            },
        }
    }

    /// Lowers `match` into a `Switch` on the scrutinee's tag. The scrutinee is
    /// bound to a local so each arm can project its payload.
    fn lower_match(
        &mut self,
        scrutinee: &hir::Expr<'a>,
        arms: &[hir::MatchArm<'a>],
        tp: LirType,
    ) -> LirExpr {
        let scrutinee = self.lower_expr(scrutinee);
        let scrut_tp = scrutinee.tp.clone();
        let scrut_local = self.new_local();
        let scrut_var = LirExpr {
            kind: LirExprKind::Var(LirVar::Local(scrut_local)),
            tp: scrut_tp,
        };
        let tag = LirExpr {
            kind: LirExprKind::Field {
                base: Box::new(scrut_var.clone()),
                index: 0,
            },
            tp: LirType::Int(IntType::U64),
        };
        let mut switch_arms = vec![];
        let mut default = None;
        for arm in arms {
            match &arm.pat.kind {
                hir::PatternKind::Variant { tag_index, payload } => {
                    self.push_scope();
                    let body = match payload {
                        Some(payload_pat) => {
                            let payload_tp = lower_type(self.db, self.loader, payload_pat.tp);
                            let payload = LirExpr {
                                kind: LirExprKind::Field {
                                    base: Box::new(scrut_var.clone()),
                                    index: 1,
                                },
                                tp: payload_tp,
                            };
                            self.bind_pattern(payload_pat, payload, &arm.body)
                        }
                        None => self.lower_expr(&arm.body),
                    };
                    self.pop_scope();
                    switch_arms.push((*tag_index, body));
                }
                _ => {
                    if default.is_none() {
                        self.push_scope();
                        let body = self.bind_pattern(&arm.pat, scrut_var.clone(), &arm.body);
                        self.pop_scope();
                        default = Some(Box::new(body));
                    }
                }
            }
        }
        let switch = LirExpr {
            kind: LirExprKind::Switch {
                scrutinee: Box::new(tag),
                arms: switch_arms,
                default,
            },
            tp: tp.clone(),
        };
        LirExpr {
            kind: LirExprKind::Let(scrut_local, Box::new(scrutinee), Box::new(switch)),
            tp,
        }
    }

    /// Binds `pat` to `value`, then lowers `body` with the pattern's variables
    /// in scope. Patterns are flattened into a chain of single-local `let`s.
    fn bind_pattern(
        &mut self,
        pat: &hir::Pattern<'a>,
        value: LirExpr,
        body: &hir::Expr<'a>,
    ) -> LirExpr {
        let mut bindings = vec![];
        self.flatten_pat(pat, value, &mut bindings);
        let mut result = self.lower_expr(body);
        for (index, value) in bindings.into_iter().rev() {
            let tp = result.tp.clone();
            result = LirExpr {
                kind: LirExprKind::Let(index, Box::new(value), Box::new(result)),
                tp,
            };
        }
        result
    }

    fn flatten_pat(
        &mut self,
        pat: &hir::Pattern<'a>,
        value: LirExpr,
        bindings: &mut Vec<(usize, LirExpr)>,
    ) {
        match &pat.kind {
            hir::PatternKind::Wildcard => {
                let index = self.new_local();
                bindings.push((index, value));
            }
            hir::PatternKind::Var(name, _) => {
                let index = self.new_local();
                self.scopes
                    .last_mut()
                    .expect("at least one scope")
                    .insert(*name, index);
                bindings.push((index, value));
            }
            hir::PatternKind::Tuple(pats) => {
                let temp = self.new_local();
                let temp_tp = value.tp.clone();
                bindings.push((temp, value));
                for (i, sub) in pats.iter().enumerate() {
                    let field = LirExpr {
                        kind: LirExprKind::Field {
                            base: Box::new(LirExpr {
                                kind: LirExprKind::Var(LirVar::Local(temp)),
                                tp: temp_tp.clone(),
                            }),
                            index: i,
                        },
                        tp: lower_type(self.db, self.loader, sub.tp),
                    };
                    self.flatten_pat(sub, field, bindings);
                }
            }
            hir::PatternKind::Variant { .. } => {
                unreachable!("variant patterns are handled by match lowering")
            }
            hir::PatternKind::Error => unreachable!("error pattern in static initializer"),
        }
    }
}

/// Whether `tp` resolves to the built-in range type.
fn is_range_type<'a>(db: &'a dyn Database, loader: ModuleLoader, tp: TypeId<'a>) -> bool {
    let tp = tp::expand_type(db, loader, tp).unwrap_or(tp);
    matches!(tp.data(db), TypeData::Range)
}

/// Resolves a field name to its index within a HIR type.
fn hir_field_index<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    tp: TypeId<'a>,
    field: Ident<'a>,
) -> usize {
    let tp = tp::expand_type(db, loader, tp).unwrap_or(tp);
    match tp.data(db) {
        TypeData::Struct(fields) => fields
            .iter()
            .position(|(name, _)| *name == field)
            .expect("field was resolved during type checking"),
        TypeData::Slice(..) => match field.text(db).as_str() {
            "start" => 0,
            "end" => 1,
            "valid" => 2,
            _ => unreachable!("slice has no field `{}`", field.text(db)),
        },
        _ => unreachable!("field access on non-struct type"),
    }
}
