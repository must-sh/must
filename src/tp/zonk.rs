use super::*;

impl<'a> Env<'a> {
    /// Consumes the environment and zonks a typed function definition,
    /// replacing every inference variable in its signature and body with its
    /// concrete type.
    pub fn finish_fn(mut self, func: hir::FnDef<'a>) -> hir::FnDef<'a> {
        let hir::FnDef {
            name,
            is_ext,
            is_pub,
            type_params,
            params,
            ret,
            body,
            span,
        } = func;
        let params = params
            .into_iter()
            .map(|param| hir::Param {
                pat: self.zonk_hir_pat(param.pat),
                implicit: param.implicit,
            })
            .collect();
        let ret = self.zonk(ret);
        let body = body.map(|body| self.zonk_hir_expr(body));
        hir::FnDef {
            name,
            is_ext,
            is_pub,
            type_params,
            params,
            ret,
            body,
            span,
        }
    }

    /// Consumes the environment and zonks a typed expression.
    pub fn finish_expr(mut self, expr: hir::Expr<'a>) -> hir::Expr<'a> {
        self.zonk_hir_expr(expr)
    }

    /// Zonks every type inside a typed HIR expression.
    pub fn zonk_hir_expr(&mut self, expr: hir::Expr<'a>) -> hir::Expr<'a> {
        let hir::Expr { kind, tp, span } = expr;
        let tp = self.zonk(tp);
        let kind = match kind {
            hir::ExprKind::Int(n) => hir::ExprKind::Int(n),
            hir::ExprKind::Float(s) => hir::ExprKind::Float(s),
            hir::ExprKind::Bool(b) => hir::ExprKind::Bool(b),
            hir::ExprKind::Char(c) => hir::ExprKind::Char(c),
            hir::ExprKind::Str(s) => hir::ExprKind::Str(s),
            hir::ExprKind::Binop(op, a, b) => hir::ExprKind::Binop(
                op,
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::Unop(op, a) => hir::ExprKind::Unop(op, Box::new(self.zonk_hir_expr(*a))),
            hir::ExprKind::Let(pat, init, body) => hir::ExprKind::Let(
                self.zonk_hir_pat(pat),
                Box::new(self.zonk_hir_expr(*init)),
                Box::new(self.zonk_hir_expr(*body)),
            ),
            hir::ExprKind::Var(v) => hir::ExprKind::Var(v),
            hir::ExprKind::Call {
                callee,
                type_args,
                args,
            } => hir::ExprKind::Call {
                callee: Box::new(self.zonk_hir_expr(*callee)),
                type_args: type_args.into_iter().map(|tp| self.zonk(tp)).collect(),
                args: args
                    .into_iter()
                    .map(|arg| self.zonk_hir_call_arg(arg))
                    .collect(),
            },
            hir::ExprKind::If(cond, th, el) => hir::ExprKind::If(
                Box::new(self.zonk_hir_expr(*cond)),
                Box::new(self.zonk_hir_expr(*th)),
                el.map(|e| Box::new(self.zonk_hir_expr(*e))),
            ),
            hir::ExprKind::While(cond, body) => hir::ExprKind::While(
                Box::new(self.zonk_hir_expr(*cond)),
                Box::new(self.zonk_hir_expr(*body)),
            ),
            hir::ExprKind::Assign(a, b) => hir::ExprKind::Assign(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::AddressOf(a) => {
                hir::ExprKind::AddressOf(Box::new(self.zonk_hir_expr(*a)))
            }
            hir::ExprKind::Deref(a) => hir::ExprKind::Deref(Box::new(self.zonk_hir_expr(*a))),
            hir::ExprKind::Tuple(exprs) => {
                hir::ExprKind::Tuple(exprs.into_iter().map(|e| self.zonk_hir_expr(e)).collect())
            }
            hir::ExprKind::Seq(a, b) => hir::ExprKind::Seq(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::Struct(fields) => hir::ExprKind::Struct(
                fields
                    .into_iter()
                    .map(|(name, e)| (name, self.zonk_hir_expr(e)))
                    .collect(),
            ),
            hir::ExprKind::Variant { tag_index, payload } => hir::ExprKind::Variant {
                tag_index,
                payload: Box::new(self.zonk_hir_expr(*payload)),
            },
            hir::ExprKind::Field { base, field } => hir::ExprKind::Field {
                base: Box::new(self.zonk_hir_expr(*base)),
                field,
            },
            hir::ExprKind::Array(exprs) => {
                hir::ExprKind::Array(exprs.into_iter().map(|e| self.zonk_hir_expr(e)).collect())
            }
            hir::ExprKind::ArrayRepeat(e, n) => {
                hir::ExprKind::ArrayRepeat(Box::new(self.zonk_hir_expr(*e)), n)
            }
            hir::ExprKind::Index(a, b) => hir::ExprKind::Index(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::IndexAll(a) => hir::ExprKind::IndexAll(Box::new(self.zonk_hir_expr(*a))),
            hir::ExprKind::Range(a, b) => hir::ExprKind::Range(
                Box::new(self.zonk_hir_expr(*a)),
                Box::new(self.zonk_hir_expr(*b)),
            ),
            hir::ExprKind::Cast { expr, to } => hir::ExprKind::Cast {
                expr: Box::new(self.zonk_hir_expr(*expr)),
                to: self.zonk(to),
            },
            hir::ExprKind::Match { scrutinee, arms } => hir::ExprKind::Match {
                scrutinee: Box::new(self.zonk_hir_expr(*scrutinee)),
                arms: arms
                    .into_iter()
                    .map(|arm| hir::MatchArm {
                        pat: self.zonk_hir_pat(arm.pat),
                        body: self.zonk_hir_expr(arm.body),
                    })
                    .collect(),
            },
            hir::ExprKind::Error => hir::ExprKind::Error,
        };
        hir::Expr { kind, tp, span }
    }

    /// Zonks every type inside a typed HIR pattern.
    pub fn zonk_hir_pat(&mut self, pat: hir::Pattern<'a>) -> hir::Pattern<'a> {
        let hir::Pattern { kind, tp, span } = pat;
        let tp = self.zonk(tp);
        let kind = match kind {
            hir::PatternKind::Wildcard => hir::PatternKind::Wildcard,
            hir::PatternKind::Var(name, is_mut) => hir::PatternKind::Var(name, is_mut),
            hir::PatternKind::Tuple(pats) => {
                hir::PatternKind::Tuple(pats.into_iter().map(|p| self.zonk_hir_pat(p)).collect())
            }
            hir::PatternKind::Variant { tag_index, payload } => hir::PatternKind::Variant {
                tag_index,
                payload: payload.map(|p| Box::new(self.zonk_hir_pat(*p))),
            },
            hir::PatternKind::Error => hir::PatternKind::Error,
        };
        hir::Pattern { kind, tp, span }
    }

    /// Zonks a typed call argument.
    fn zonk_hir_call_arg(&mut self, arg: hir::CallArg<'a>) -> hir::CallArg<'a> {
        let hir::CallArg { expr, tp, implicit } = arg;
        hir::CallArg {
            expr: self.zonk_hir_expr(expr),
            tp: self.zonk(tp),
            implicit,
        }
    }

    /// Recursively replaces inference variables inside `tp` with concrete
    /// types: constrained variables become their default (`Int64`/`Float32`),
    /// unconstrained ones become [`bytecode::Type::Irrelevant`] — type
    /// arguments no call site determined, whose layout never matters (the
    /// erasure gate keeps them out of sized positions). Named types are
    /// expanded to their definitions, so final inferred types never mention
    /// [`TypeData::Named`] or [`TypeData::NamedApp`] — except for type
    /// parameters bound by the enclosing generic function or by an enclosing
    /// `fn[...]` type, which are not names to expand.
    pub fn zonk(&mut self, tp: TypeId<'a>) -> TypeId<'a> {
        let bound = self.type_params.clone();
        self.zonk_bound(tp, &bound)
    }

    /// The implementation of [`Env::zonk`], with `bound` naming the type
    /// parameters in scope that must be preserved rather than expanded or
    /// turned into [`TypeData::Error`].
    fn zonk_bound(&mut self, tp: TypeId<'a>, bound: &[Ident<'a>]) -> TypeId<'a> {
        let db = self.db;
        let tp = self.resolve(tp);
        match tp.data(db) {
            TypeData::Infer(id) => match self.unif_table.probe_value(id) {
                InferValue::Numeric => TypeData::Primitive(bytecode::Type::Int64).wrap(db),
                InferValue::Float => TypeData::Primitive(bytecode::Type::Float32).wrap(db),
                InferValue::Bound(tp) => self.zonk_bound(tp, bound),
                InferValue::Unbound => TypeData::Primitive(bytecode::Type::Irrelevant).wrap(db),
            },
            // A bound type parameter is not a named type to expand; keep it.
            TypeData::Param(id) if bound.contains(&id) => tp,
            // `resolve` has already expanded every resolvable alias and
            // instantiation; the remaining `Named`s and `NamedApp`s are
            // unresolvable or cyclic. `check_type` has reported them, and the
            // driver aborts before lowering, so `Error` never reaches codegen.
            TypeData::Param(_) | TypeData::Named(_) | TypeData::NamedApp(..) => TypeData::error(db),
            TypeData::Error | TypeData::Primitive(_) | TypeData::Range => tp,
            TypeData::Fn(fn_sig) => {
                // The fn type's own parameters are bound inside its signature.
                let mut inner = bound.to_vec();
                inner.extend(fn_sig.params.iter().copied());
                let args = fn_sig
                    .args
                    .into_iter()
                    .map(|tp| self.zonk_bound(tp, &inner))
                    .collect();
                let ret = self.zonk_bound(fn_sig.ret, &inner);
                let sig = FnSig {
                    args,
                    params: fn_sig.params,
                    implicit: fn_sig.implicit,
                    ret,
                };
                TypeData::Fn(sig).wrap(db)
            }
            TypeData::Struct(fields) => TypeData::Struct(
                fields
                    .into_iter()
                    .map(|(n, tp)| (n, self.zonk_bound(tp, bound)))
                    .collect(),
            )
            .wrap(db),
            TypeData::Variant(alts) => TypeData::Variant(
                alts.into_iter()
                    .map(|(n, tp)| (n, self.zonk_bound(tp, bound)))
                    .collect(),
            )
            .wrap(db),
            TypeData::Slice(elem_tp, is_mut) => {
                TypeData::Slice(self.zonk_bound(elem_tp, bound), is_mut).wrap(db)
            }
            TypeData::Ref(elem_tp, is_mut) => {
                TypeData::Ref(self.zonk_bound(elem_tp, bound), is_mut).wrap(db)
            }
            TypeData::Tuple(tps) => TypeData::Tuple(
                tps.into_iter()
                    .map(|tp| self.zonk_bound(tp, bound))
                    .collect(),
            )
            .wrap(db),
            TypeData::Array(n, elem_tp) => {
                TypeData::Array(n, self.zonk_bound(elem_tp, bound)).wrap(db)
            }
        }
    }
}
