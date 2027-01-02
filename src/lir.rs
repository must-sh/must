//! A simplified typed intermediate representation for lowering and constant
//! evaluation.
//!
//! HIR carries rich types (named types, generic instantiations, inference
//! variables) and high-level constructs (implicit arguments, TDNR, field
//! names, patterns). The LIR resolves all of that: types are concrete and
//! structural, field accesses use indices, locals use unique indices, and
//! patterns are desugared into `let`s and `Switch`es. Both the bytecode
//! lowerer and the static evaluator consume LIR, never HIR.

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

/// A concrete, structural type: no named types, generics, or inference
/// variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LirType {
    /// A primitive type (integer, float, or bool).
    Prim(PrimType),
    Unit,
    Struct(Vec<LirType>),
    Array(usize, Box<LirType>),
    /// A variant: a `u64` tag followed by the union of its payload types.
    Variant(Vec<LirType>),
    Slice(Box<LirType>),
    Ref(Box<LirType>),
    Fn(Vec<LirType>, Box<LirType>),
}

impl LirType {
    /// The memory layout of this type.
    pub fn layout(&self) -> bytecode::Layout {
        match self {
            LirType::Prim(tp) => bytecode::Layout::primitive(*tp),
            LirType::Unit => bytecode::Layout::strct(&[]),
            LirType::Struct(fields) => {
                bytecode::Layout::strct(&fields.iter().map(|tp| tp.layout()).collect::<Vec<_>>())
            }
            LirType::Array(n, elem) => bytecode::Layout::array(*n, elem.layout()),
            LirType::Variant(alts) => {
                if let Some(niche) = niche_variant(alts) {
                    // A two-alternative variant with one unit alternative and
                    // one pointer-like alternative uses the pointer's null
                    // value as the niche: no tag is stored.
                    return alts[niche.payload_tag].layout();
                }
                let payload =
                    bytecode::Layout::union(&alts.iter().map(|tp| tp.layout()).collect::<Vec<_>>());
                bytecode::Layout::strct(&[bytecode::Layout::primitive(PrimType::UInt64), payload])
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
    /// `base[idx]` or `base[start..end]`.
    Index(Box<LirExpr>, Box<LirExpr>),
    /// `base[]` — a full slice over an array, reference to an array, or slice.
    IndexAll(Box<LirExpr>),
    /// A primitive conversion; the target type is the expression's `tp`.
    Cast(Box<LirExpr>),
    /// The null/invalid pointer value, used for the unit alternative of a
    /// niche variant.
    Null,
    /// Whether a pointer-like value is null/invalid. Used to recover the tag
    /// of a niche variant.
    IsNull(Box<LirExpr>),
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

/// A lowered function definition.
#[derive(Debug, Clone, PartialEq)]
pub struct LirFn {
    /// The local index and type of each parameter, in declaration order.
    pub params: Vec<LirParam>,
    pub ret: LirType,
    pub body: Option<LirExpr>,
}

/// One lowered function parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct LirParam {
    /// The local index the incoming argument is stored in.
    pub local: usize,
    pub tp: LirType,
}

/// Lowers a resolved type to a concrete LIR type.
pub fn lower_type<'a>(db: &'a dyn Database, loader: ModuleLoader, tp: TypeId<'a>) -> LirType {
    let tp = tp::expand_type(db, loader, tp).unwrap_or(tp);
    match tp.data(db) {
        TypeData::Primitive(prim) => LirType::Prim(prim),
        TypeData::Param(_) => LirType::Prim(PrimType::Irrelevant),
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
        TypeData::Variant(alts) => LirType::Variant(
            alts.into_iter()
                .map(|(_, tp)| lower_type(db, loader, tp))
                .collect(),
        ),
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
        TypeData::Range => LirType::Struct(vec![
            LirType::Prim(PrimType::UInt64),
            LirType::Prim(PrimType::UInt64),
        ]),
        TypeData::Named(_) | TypeData::NamedApp(..) => {
            unreachable!("expand_type resolves named types")
        }
        TypeData::Error | TypeData::Infer(_) => {
            unreachable!("invalid type in LIR lowering")
        }
    }
}

/// Lowers a type-checked function definition to LIR.
pub fn lower_fn<'a>(db: &'a dyn Database, loader: ModuleLoader, func: &hir::FnDef<'a>) -> LirFn {
    let mut lowerer = Lowerer {
        db,
        loader,
        scopes: vec![HashMap::new()],
        next_local: 0,
    };
    let mut params = vec![];
    let mut bindings = vec![];
    for (index, param) in func.params.iter().enumerate() {
        let local = lowerer.new_local();
        let tp = lower_type(db, loader, param.pat.tp);
        params.push(LirParam {
            local,
            tp: tp.clone(),
        });
        match &param.pat.kind {
            hir::PatternKind::Wildcard => {
                let name = tp::unnamed_param_name(db, index);
                lowerer
                    .scopes
                    .last_mut()
                    .expect("at least one scope")
                    .insert(name, local);
            }
            hir::PatternKind::Var(name, _) => {
                lowerer
                    .scopes
                    .last_mut()
                    .expect("at least one scope")
                    .insert(*name, local);
            }
            _ => {
                let value = LirExpr {
                    kind: LirExprKind::Var(LirVar::Local(local)),
                    tp,
                };
                lowerer.flatten_pat(&param.pat, value, &mut bindings);
            }
        }
    }
    let ret = lower_type(db, loader, func.ret);
    let body = func.body.as_ref().map(|body| {
        let mut result = lowerer.lower_expr(body);
        for (index, value) in bindings.into_iter().rev() {
            let tp = result.tp.clone();
            result = LirExpr {
                kind: LirExprKind::Let(index, Box::new(value), Box::new(result)),
                tp,
            };
        }
        result
    });
    LirFn { params, ret, body }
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
            hir::ExprKind::Variant { tag_index, payload } => {
                if let LirType::Variant(alts) = &tp
                    && let Some(niche) = niche_variant(alts)
                {
                    if *tag_index == niche.unit_tag {
                        LirExprKind::Null
                    } else {
                        let payload = self.lower_expr(payload);
                        return LirExpr {
                            kind: payload.kind,
                            tp: tp.clone(),
                        };
                    }
                } else {
                    LirExprKind::Struct(vec![
                        LirExpr {
                            kind: LirExprKind::Int(*tag_index as u128),
                            tp: LirType::Prim(PrimType::UInt64),
                        },
                        self.lower_expr(payload),
                    ])
                }
            }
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
            hir::ExprKind::Index(base, idx) => LirExprKind::Index(
                Box::new(self.lower_expr(base)),
                Box::new(self.lower_expr(idx)),
            ),
            hir::ExprKind::IndexAll(base) => LirExprKind::IndexAll(Box::new(self.lower_expr(base))),
            hir::ExprKind::Range(start, end) => {
                LirExprKind::Struct(vec![self.lower_expr(start), self.lower_expr(end)])
            }
            hir::ExprKind::Cast { expr, to } => {
                let to_tp = lower_type(self.db, self.loader, *to);
                let inner = self.lower_expr(expr);
                if inner.tp == to_tp {
                    return LirExpr {
                        kind: inner.kind,
                        tp: to_tp,
                    };
                }
                match (&inner.tp, &to_tp) {
                    // Pointer-to-pointer and slice-to-slice casts are no-ops
                    // at runtime; only the type changes.
                    (LirType::Ref(_), LirType::Ref(_)) | (LirType::Slice(_), LirType::Slice(_)) => {
                        return LirExpr {
                            kind: inner.kind,
                            tp: to_tp,
                        };
                    }
                    (LirType::Prim(_), LirType::Prim(_)) => LirExprKind::Cast(Box::new(inner)),
                    _ => unreachable!("type checker rejected this cast"),
                }
            }
            hir::ExprKind::Match { scrutinee, arms } => {
                return self.lower_match(scrutinee, arms, tp);
            }
            hir::ExprKind::Error => unreachable!("error expression in LIR lowering"),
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
                None => unreachable!("unresolved global in LIR lowering"),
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
            tp: scrut_tp.clone(),
        };
        let niche = match &scrut_tp {
            LirType::Variant(alts) => niche_variant(alts),
            _ => None,
        };
        let tag = if let Some(niche) = niche {
            let is_null = LirExpr {
                kind: LirExprKind::IsNull(Box::new(scrut_var.clone())),
                tp: LirType::Prim(PrimType::Bool),
            };
            LirExpr {
                kind: LirExprKind::If(
                    Box::new(is_null),
                    Box::new(LirExpr {
                        kind: LirExprKind::Int(niche.unit_tag as u128),
                        tp: LirType::Prim(PrimType::UInt64),
                    }),
                    Some(Box::new(LirExpr {
                        kind: LirExprKind::Int(niche.payload_tag as u128),
                        tp: LirType::Prim(PrimType::UInt64),
                    })),
                ),
                tp: LirType::Prim(PrimType::UInt64),
            }
        } else {
            LirExpr {
                kind: LirExprKind::Field {
                    base: Box::new(scrut_var.clone()),
                    index: 0,
                },
                tp: LirType::Prim(PrimType::UInt64),
            }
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
                            let payload = if let Some(niche) = niche {
                                if *tag_index == niche.payload_tag {
                                    LirExpr {
                                        kind: scrut_var.kind.clone(),
                                        tp: payload_tp,
                                    }
                                } else {
                                    LirExpr {
                                        kind: LirExprKind::Null,
                                        tp: payload_tp,
                                    }
                                }
                            } else {
                                LirExpr {
                                    kind: LirExprKind::Field {
                                        base: Box::new(scrut_var.clone()),
                                        index: 1,
                                    },
                                    tp: payload_tp,
                                }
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
                let (base_local, temp_tp) =
                    if let LirExprKind::Var(LirVar::Local(local)) = &value.kind {
                        (*local, value.tp.clone())
                    } else {
                        let temp = self.new_local();
                        let temp_tp = value.tp.clone();
                        bindings.push((temp, value));
                        (temp, temp_tp)
                    };
                for (i, sub) in pats.iter().enumerate() {
                    let field = LirExpr {
                        kind: LirExprKind::Field {
                            base: Box::new(LirExpr {
                                kind: LirExprKind::Var(LirVar::Local(base_local)),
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
            hir::PatternKind::Error => unreachable!("error pattern in LIR lowering"),
        }
    }
}

/// A niche variant: a two-alternative variant with one unit alternative and
/// one pointer-like alternative, represented as the pointer itself (the null
/// pointer is the unit alternative).
#[derive(Clone, Copy)]
pub(crate) struct Niche {
    pub unit_tag: usize,
    pub payload_tag: usize,
}

/// Detects a niche variant from its lowered alternatives.
pub(crate) fn niche_variant(alts: &[LirType]) -> Option<Niche> {
    if alts.len() != 2 {
        return None;
    }
    let mut unit = None;
    let mut payload = None;
    for (i, tp) in alts.iter().enumerate() {
        match tp {
            LirType::Unit => unit = Some(i),
            LirType::Ref(_) | LirType::Fn(..) => payload = Some(i),
            _ => return None,
        }
    }
    match (unit, payload) {
        (Some(unit_tag), Some(payload_tag)) => Some(Niche {
            unit_tag,
            payload_tag,
        }),
        _ => None,
    }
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
