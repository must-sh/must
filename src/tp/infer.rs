use super::*;

impl<'a> Env<'a> {
    /// Infers the type of `e` and builds its typed HIR node. When `expected`
    /// is `Some(tp)`, also checks that the inferred type coerces into `tp`
    /// and reports a mismatch.
    pub fn infer_expr(&mut self, e: ExprId<'a>, expected: Option<TypeId<'a>>) -> Checked<'a> {
        let db = self.db;
        let span = e.span(db);
        // Issue #36: an anonymous struct literal `.{ .. }` checked against a
        // variant type is a variant value selecting the named alternative.
        // The expected type is what disambiguates the two readings of
        // `.{ .. }` (struct literal vs. variant value). A *named* literal
        // `T .{ .. }` carries its own type and is handled below.
        if let Some(expected) = expected
            && matches!(e.data(db), ExprData::Struct(None, _))
            && matches!(self.resolve(expected).data(db), TypeData::Variant(_))
        {
            let items = match e.data(db) {
                ExprData::Struct(_, items) => items.clone(),
                _ => unreachable!(),
            };
            if let Some((tag_index, payload)) = self.check_variant_selection(e, &items, expected) {
                return Checked {
                    tp: expected,
                    is_mut: false,
                    ok: true,
                    expr: hir::Expr {
                        kind: hir::ExprKind::Variant {
                            tag_index,
                            payload: Box::new(payload),
                        },
                        tp: expected,
                        span,
                    },
                };
            }
            return Checked::mismatch(db, span);
        }
        let (tp, is_mut, kind) = match e.data(db) {
            ExprData::Int(n) => (self.new_numeric_var(), false, hir::ExprKind::Int(n)),
            ExprData::Float(s) => (self.new_float_var(), false, hir::ExprKind::Float(s)),
            ExprData::Char(c) => (TypeData::u8(db), false, hir::ExprKind::Char(c)),
            ExprData::Str(s) => {
                let n = s.text(db).len();
                (
                    TypeData::Array(n + 1, TypeData::u8(db)).wrap(db),
                    false,
                    hir::ExprKind::Str(s),
                )
            }
            ExprData::Binop(op, expr, expr1) => {
                use crate::common::Binop::*;
                let (tp, kind) = match op {
                    Add | Sub | Mul | Div | Mod => {
                        let tp = self.new_numeric_var();
                        let a = self.infer_expr(expr, Some(tp));
                        let b = self.infer_expr(expr1, Some(tp));
                        (
                            tp,
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                    Eq | Lt | NEq | Gt | Le | Ge => {
                        // Comparisons accept any two operands of the same
                        // type, including `bool`, so the shared type variable
                        // must stay unconstrained.
                        let tp = self.new_unbound_var();
                        let a = self.infer_expr(expr, Some(tp));
                        let b = self.infer_expr(expr1, Some(tp));
                        (
                            TypeData::bool(db),
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                    And | Or => {
                        let bool_tp = TypeData::bool(db);
                        let a = self.infer_expr(expr, Some(bool_tp));
                        let b = self.infer_expr(expr1, Some(bool_tp));
                        (
                            bool_tp,
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                    BitAnd | BitOr | BitXor | Shl | Shr => {
                        let tp = self.new_numeric_var();
                        let a = self.infer_expr(expr, Some(tp));
                        let b = self.infer_expr(expr1, Some(tp));
                        (
                            tp,
                            hir::ExprKind::Binop(op, Box::new(a.expr), Box::new(b.expr)),
                        )
                    }
                };
                (tp, false, kind)
            }
            ExprData::Unop(op, expr) => {
                use crate::common::Unop::*;
                let (tp, kind) = match op {
                    Neg => {
                        let tp = self.new_numeric_var();
                        let a = self.infer_expr(expr, Some(tp));
                        (tp, hir::ExprKind::Unop(op, Box::new(a.expr)))
                    }
                    Not => {
                        let bool_tp = TypeData::bool(db);
                        let a = self.infer_expr(expr, Some(bool_tp));
                        (bool_tp, hir::ExprKind::Unop(op, Box::new(a.expr)))
                    }
                };
                (tp, false, kind)
            }
            ExprData::Let(pat, e1, e2) => {
                let init = self.infer_expr(e1, None);
                let tp1 = init.tp;
                let (hir_pat, bindings) = self.check_pat(pat, tp1);
                // Sequential `let`s in a block share one lexical scope, so
                // implicit resolution sees all of them together (issue #45).
                // Shadowed bindings are restored when the `let` ends.
                let saved = self.push_bindings(bindings);
                let result = self.infer_expr(e2, expected);
                self.pop_bindings(saved);
                let tp = result.tp;
                return result.map_expr(|body| hir::Expr {
                    kind: hir::ExprKind::Let(hir_pat, Box::new(init.expr), Box::new(body)),
                    tp,
                    span,
                });
            }
            ExprData::Var(path) => match self.resolve_value_use(e, &path, expected) {
                Some((binding, var_ref)) => {
                    (binding.tp, binding.is_mut, hir::ExprKind::Var(var_ref))
                }
                None => (TypeData::error(db), true, hir::ExprKind::Error),
            },
            ExprData::FnCall(fn_expr, type_args, args) => {
                self.infer_call(e, fn_expr, type_args, args, expected)
            }
            ExprData::Error => (TypeData::error(db), true, hir::ExprKind::Error),
            ExprData::If(cond, th, el) => {
                let cond = self.infer_expr(cond, Some(TypeData::bool(db)));
                let th = self.infer_expr(th, None);
                let tp = th.tp;
                let el = match el {
                    Some(el) => Some(self.infer_expr(el, Some(tp))),
                    None => {
                        if !self.coerce_into(tp, TypeData::unit(db)) {
                            self.emit(Diagnostic::missing_else_branch(db, span, tp, self.source))
                        }
                        None
                    }
                };
                (
                    tp,
                    false,
                    hir::ExprKind::If(
                        Box::new(cond.expr),
                        Box::new(th.expr),
                        el.map(|e| Box::new(e.expr)),
                    ),
                )
            }
            ExprData::While(cond, body) => {
                let cond = self.infer_expr(cond, Some(TypeData::bool(db)));
                let body = self.infer_expr(body, None);
                (
                    TypeData::unit(db),
                    false,
                    hir::ExprKind::While(Box::new(cond.expr), Box::new(body.expr)),
                )
            }
            ExprData::Assign(e1, e2) => {
                let lhs = self.infer_expr(e1, None);
                if !lhs.is_mut {
                    self.emit(Diagnostic::cannot_assign(db, e1.span(db), self.source));
                }
                if self.in_static && matches!(place_root(&lhs.expr), Some(VarRef::Global(_))) {
                    self.emit(Diagnostic::assign_to_static_in_static(
                        db,
                        e1.span(db),
                        self.source,
                    ));
                }
                let rhs = self.infer_expr(e2, Some(lhs.tp));
                (
                    TypeData::unit(db),
                    false,
                    hir::ExprKind::Assign(Box::new(lhs.expr), Box::new(rhs.expr)),
                )
            }
            ExprData::AddressOf(inner) => {
                let inner = self.infer_expr(inner, None);
                if self.in_static && !is_place(&inner.expr, db, self.loader) {
                    self.emit(Diagnostic::temporary_address_in_static(
                        db,
                        span,
                        self.source,
                    ));
                }
                // `&e` takes the address of `e`, yielding `&T` / `&mut T`.
                // This applies uniformly to slices (`&[]T` is a reference
                // to the slice header, distinct from `[]T`), whole arrays
                // (`&[N]T`, which can be cast to `[]T` with `as`), and
                // single elements or fields (`&T`). Mutability is inherited
                // from the place.
                let result = match self.resolve(inner.tp).data(db) {
                    TypeData::Error => TypeData::error(db),
                    _ => TypeData::Ref(inner.tp, inner.is_mut).wrap(db),
                };
                (
                    result,
                    false,
                    hir::ExprKind::AddressOf(Box::new(inner.expr)),
                )
            }
            ExprData::Deref(inner_expr) => {
                let inner_span = inner_expr.span(db);
                let inner = self.infer_expr(inner_expr, None);
                let (tp, is_mut) = match self.resolve(inner.tp).data(db) {
                    TypeData::Ref(inner_tp, is_mut) => (inner_tp, is_mut),
                    TypeData::Error => (TypeData::error(db), true),
                    _ => {
                        self.emit(Diagnostic::cannot_dereference(db, inner_span, self.source));
                        (TypeData::error(db), true)
                    }
                };
                (tp, is_mut, hir::ExprKind::Deref(Box::new(inner.expr)))
            }
            ExprData::Tuple(exprs) => {
                let mut tps = Vec::with_capacity(exprs.len());
                let mut hirs = Vec::with_capacity(exprs.len());
                for expr in exprs {
                    let checked = self.infer_expr(expr, None);
                    tps.push(checked.tp);
                    hirs.push(checked.expr);
                }
                (
                    TypeData::Tuple(tps).wrap(db),
                    false,
                    hir::ExprKind::Tuple(hirs),
                )
            }
            ExprData::Bool(b) => (TypeData::bool(db), false, hir::ExprKind::Bool(b)),
            ExprData::Seq(e1, e2) => {
                let first = self.infer_expr(e1, None);
                let result = self.infer_expr(e2, expected);
                let tp = result.tp;
                return result.map_expr(|second| hir::Expr {
                    kind: hir::ExprKind::Seq(Box::new(first.expr), Box::new(second)),
                    tp,
                    span,
                });
            }
            ExprData::Struct(name, mut items) => match name {
                Some(path) => {
                    let item = match resolve::resolve_item(
                        db,
                        self.loader,
                        self.module,
                        &path,
                        Namespace::Type,
                    ) {
                        Ok(ResolvedItem::Type(item)) => item,
                        Ok(ResolvedItem::Value(_)) => {
                            self.emit(Diagnostic::unknown_type_path(db, span, &path, self.source));
                            return Checked::error(db, span);
                        }
                        Err(failure) => {
                            self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                            return Checked::error(db, span);
                        }
                    };
                    // A generic type must be applied to its type arguments;
                    // a bare name is not a type on its own. (Instantiation
                    // syntax in struct literals — `Option[i64] .{ ... }` —
                    // is not parsed yet; anonymous literals coerce into
                    // instantiations instead.)
                    let arity = item.def.params(db).len();
                    if arity > 0 {
                        self.emit(Diagnostic::unapplied_type(
                            db,
                            span,
                            item.id.qualified,
                            arity,
                            self.source,
                        ));
                        (TypeData::error(db), false, hir::ExprKind::Error)
                    } else {
                        let named_tp = TypeData::Named(item.id).wrap(db);
                        match struct_fields(db, self.loader, item.id) {
                            Some(fields) => {
                                let mut field_hirs: HashMap<Ident, hir::Expr> = HashMap::new();
                                for (field, tp) in fields {
                                    let mut iter = items.extract_if(.., |(name, _)| *name == field);
                                    match (iter.next(), iter.next()) {
                                        (Some((_, expr)), None) => {
                                            let checked = self.infer_expr(expr, Some(tp.1));
                                            field_hirs.insert(field, checked.expr);
                                        }
                                        (Some(_), Some(_)) => {
                                            self.emit(Diagnostic::duplicate_field(
                                                db,
                                                span,
                                                field,
                                                self.source,
                                            ));
                                        }
                                        (None, _) => {
                                            self.emit(Diagnostic::missing_field(
                                                db,
                                                span,
                                                field,
                                                self.source,
                                            ));
                                        }
                                    }
                                }
                                // Whatever is left over names fields the type does not have.
                                if let Some((field, _)) = items.first() {
                                    self.emit(Diagnostic::unknown_field(
                                        db,
                                        span,
                                        *field,
                                        self.source,
                                    ));
                                }
                                // Build the HIR fields in declaration order.
                                let decl_fields = match self.resolve(named_tp).data(db) {
                                    TypeData::Struct(fields) => fields,
                                    _ => unreachable!("struct_fields found a struct definition"),
                                };
                                let ordered: Vec<(Ident, hir::Expr)> = decl_fields
                                    .into_iter()
                                    .map(|(name, _)| {
                                        let expr =
                                            field_hirs.remove(&name).unwrap_or_else(|| hir::Expr {
                                                kind: hir::ExprKind::Error,
                                                tp: TypeData::error(db),
                                                span,
                                            });
                                        (name, expr)
                                    })
                                    .collect();
                                (named_tp, false, hir::ExprKind::Struct(ordered))
                            }
                            None => {
                                // Issue #36: the name may name a variant type,
                                // in which case `name .{ .. }` is an explicit
                                // up-cast building a variant value. Otherwise
                                // the name is unbound, or names a type that is
                                // not a struct.
                                if matches!(self.resolve(named_tp).data(db), TypeData::Variant(_)) {
                                    match self.check_variant_selection(e, &items, named_tp) {
                                        Some((tag_index, payload)) => (
                                            named_tp,
                                            false,
                                            hir::ExprKind::Variant {
                                                tag_index,
                                                payload: Box::new(payload),
                                            },
                                        ),
                                        None => (TypeData::error(db), false, hir::ExprKind::Error),
                                    }
                                } else {
                                    self.emit(Diagnostic::not_a_struct(
                                        db,
                                        span,
                                        item.id.qualified,
                                        self.source,
                                    ));
                                    (TypeData::error(db), false, hir::ExprKind::Error)
                                }
                            }
                        }
                    }
                }
                None => {
                    // Anonymous struct literal: its type is built from the
                    // fields, in the order they appear.
                    let mut fields = vec![];
                    let mut hirs = vec![];
                    let mut seen: Vec<Ident> = vec![];
                    for (field, expr) in items {
                        if seen.contains(&field) {
                            self.emit(Diagnostic::duplicate_field(db, span, field, self.source));
                        }
                        seen.push(field);
                        let checked = self.infer_expr(expr, None);
                        fields.push((field, checked.tp));
                        hirs.push((field, checked.expr));
                    }
                    (
                        TypeData::Struct(fields).wrap(db),
                        false,
                        hir::ExprKind::Struct(hirs),
                    )
                }
            },
            ExprData::Field(expr, ident) => {
                let base = self.infer_expr(expr, None);
                let (tp, is_mut) = match self.resolve(base.tp).data(db) {
                    TypeData::Error => (TypeData::error(db), true),
                    TypeData::Named(id) => {
                        if let Some(tp) = struct_fields(db, self.loader, id)
                            .and_then(|fields| fields.get(&ident).copied())
                        {
                            (tp.1, base.is_mut)
                        } else {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                span,
                                ident,
                                base.tp,
                                self.source,
                            ));
                            (TypeData::error(db), true)
                        }
                    }
                    TypeData::Struct(fields) => {
                        if let Some((_, tp)) = fields.iter().find(|(n, _)| *n == ident) {
                            (*tp, base.is_mut)
                        } else {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                span,
                                ident,
                                base.tp,
                                self.source,
                            ));
                            (TypeData::error(db), true)
                        }
                    }
                    // Slices expose their capability bounds and tag bit.
                    TypeData::Slice(_, _) => match ident.text(db).as_str() {
                        "start" | "end" => (TypeData::u64(db), false),
                        "valid" => (TypeData::bool(db), false),
                        _ => {
                            self.emit(Diagnostic::no_field_on_type(
                                db,
                                span,
                                ident,
                                base.tp,
                                self.source,
                            ));
                            (TypeData::error(db), true)
                        }
                    },
                    _ => {
                        self.emit(Diagnostic::no_field_on_type(
                            db,
                            span,
                            ident,
                            base.tp,
                            self.source,
                        ));
                        (TypeData::error(db), true)
                    }
                };
                (
                    tp,
                    is_mut,
                    hir::ExprKind::Field {
                        base: Box::new(base.expr),
                        field: ident,
                    },
                )
            }
            ExprData::Array(exprs) => {
                if exprs.is_empty() {
                    (TypeData::unit(db), false, hir::ExprKind::Array(vec![]))
                } else {
                    let n = exprs.len();
                    let mut iter = exprs.into_iter();
                    // The first element determines the element type; the rest
                    // are checked against it. (`swap_remove(0)` would scramble
                    // the order and infer one element twice.)
                    let first_expr = iter.next().unwrap();
                    let first = self.infer_expr(first_expr, None);
                    let tp = first.tp;
                    let mut hirs = vec![first.expr];
                    for e in iter {
                        let checked = self.infer_expr(e, Some(tp));
                        hirs.push(checked.expr);
                    }
                    (
                        TypeData::Array(n, tp).wrap(db),
                        false,
                        hir::ExprKind::Array(hirs),
                    )
                }
            }
            ExprData::ArrayRepeat(elem, n) => {
                let elem = self.infer_expr(elem, None);
                let tp = elem.tp;
                (
                    TypeData::Array(n, tp).wrap(db),
                    false,
                    hir::ExprKind::ArrayRepeat(Box::new(elem.expr), n),
                )
            }
            ExprData::Index(e1, e2) => {
                let base = self.infer_expr(e1, None);
                let (elem_tp, is_mut) = match self.resolve(base.tp).data(db) {
                    TypeData::Error => (TypeData::error(db), true),
                    TypeData::Slice(tp, is_mut) => (tp, is_mut),
                    TypeData::Array(_, tp) => (tp, base.is_mut),
                    _ => {
                        self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                        (TypeData::error(db), true)
                    }
                };
                let idx = self.infer_expr(e2, None);
                let (tp, is_mut) = match self.resolve(idx.tp).data(db) {
                    TypeData::Error => (TypeData::error(db), true),
                    TypeData::Range => {
                        // Slicing narrows the capability bounds, which needs
                        // the element size; generic element types have it erased.
                        if let Some(param) =
                            layout_param(db, self.loader, elem_tp, &self.type_params, &mut vec![])
                        {
                            self.emit(Diagnostic::erased_type_param(
                                db,
                                e2.span(db),
                                param,
                                self.source,
                            ));
                        }
                        (TypeData::Slice(elem_tp, is_mut).wrap(db), false)
                    }
                    TypeData::Primitive(bytecode::Type::UInt64) => (elem_tp, is_mut),
                    TypeData::Infer(var) => {
                        self.bind_var(var, TypeData::u64(db));
                        (elem_tp, is_mut)
                    }
                    _ => {
                        self.emit(Diagnostic::cannot_index_with(db, e2.span(db), self.source));
                        (TypeData::error(db), true)
                    }
                };
                if self.in_static
                    && matches!(idx.tp.data(db), TypeData::Range)
                    && !is_place(&base.expr, db, self.loader)
                {
                    self.emit(Diagnostic::temporary_address_in_static(
                        db,
                        span,
                        self.source,
                    ));
                }
                (
                    tp,
                    is_mut,
                    hir::ExprKind::Index(Box::new(base.expr), Box::new(idx.expr)),
                )
            }
            ExprData::IndexAll(e1) => {
                let base = self.infer_expr(e1, None);
                let base_tp = self.resolve(base.tp);
                let (elem_tp, elem_is_mut, narrows_bounds) = match base_tp.data(db) {
                    TypeData::Error => (TypeData::error(db), true, false),
                    TypeData::Array(_, elem) => (elem, base.is_mut, true),
                    TypeData::Slice(elem, is_mut) => (elem, is_mut, false),
                    TypeData::Ref(inner, is_mut) => match self.resolve(inner).data(db) {
                        TypeData::Array(_, elem) => (elem, is_mut, true),
                        _ => {
                            self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                            (TypeData::error(db), true, false)
                        }
                    },
                    _ => {
                        self.emit(Diagnostic::cannot_index(db, e1.span(db), self.source));
                        (TypeData::error(db), true, false)
                    }
                };
                if narrows_bounds
                    && let Some(param) =
                        layout_param(db, self.loader, elem_tp, &self.type_params, &mut vec![])
                {
                    self.emit(Diagnostic::erased_type_param(db, span, param, self.source));
                }
                if self.in_static
                    && matches!(base_tp.data(db), TypeData::Array(..))
                    && !is_place(&base.expr, db, self.loader)
                {
                    self.emit(Diagnostic::temporary_address_in_static(
                        db,
                        span,
                        self.source,
                    ));
                }
                (
                    TypeData::Slice(elem_tp, elem_is_mut).wrap(db),
                    false,
                    hir::ExprKind::IndexAll(Box::new(base.expr)),
                )
            }
            ExprData::Range(e1, e2) => {
                let start = self.infer_expr(e1, Some(TypeData::u64(db)));
                let end = self.infer_expr(e2, Some(TypeData::u64(db)));
                (
                    TypeData::Range.wrap(db),
                    false,
                    hir::ExprKind::Range(Box::new(start.expr), Box::new(end.expr)),
                )
            }
            ExprData::Cast(expr, tp_expr) => {
                let to_tp =
                    resolve::resolve_type(db, self.loader, self.module, tp_expr, &self.type_params);
                // Validate the source-level target type (unknown names are
                // reported here rather than surfacing as bad casts later).
                check_type(
                    db,
                    self.loader,
                    self.source,
                    span,
                    to_tp,
                    &mut vec![],
                    &self.type_params,
                );
                let inner = self.infer_expr(expr, None);
                let from_tp = inner.tp;
                // The cast rules operate on the resolved structure; the
                // diagnostic below reports the types as the user wrote
                // them, so aliases keep their names.
                let from = self.resolve(from_tp);
                let to = self.resolve(to_tp);
                let result = match (from.data(db), to.data(db)) {
                    (TypeData::Error, _) | (_, TypeData::Error) => TypeData::error(db),
                    // Primitive-to-primitive: smart conversion à la C/Rust.
                    (TypeData::Primitive(_), TypeData::Primitive(_)) => to_tp,
                    // Slices reinterpret to slices of any element type; the
                    // capability bits are unchanged. Mutability may be dropped
                    // but not added.
                    (TypeData::Slice(_, is_mut_from), TypeData::Slice(_, is_mut_to))
                        if !is_mut_to || is_mut_from =>
                    {
                        to_tp
                    }
                    // One-element pointers convert to any other pointer type.
                    (TypeData::Ref(..), TypeData::Ref(..)) => to_tp,
                    // An unresolved literal (numeric or float inference
                    // variable) can be cast to any primitive; it picks its
                    // default type later.
                    (TypeData::Infer(_), TypeData::Primitive(_)) => to_tp,
                    // The target cannot be an inference variable: `as`
                    // targets are always concrete types from the source.
                    (_, TypeData::Infer(_)) => {
                        unreachable!("cast targets are never inference variables")
                    }
                    _ => {
                        self.emit(Diagnostic::invalid_cast(
                            db,
                            span,
                            from_tp,
                            to_tp,
                            self.source,
                        ));
                        TypeData::error(db)
                    }
                };
                (
                    result,
                    false,
                    hir::ExprKind::Cast {
                        expr: Box::new(inner.expr),
                        to: to_tp,
                    },
                )
            }
            ExprData::Match(scrutinee, arms) => {
                // The scrutinee must be a variant: `match` dispatches on its
                // runtime tag. Resolve through aliases / instantiations to
                // see the sum type's alternatives.
                let scrut = self.infer_expr(scrutinee, None);
                let scrut_tp = scrut.tp;
                let alts = match self.resolve(scrut_tp).data(db) {
                    TypeData::Variant(alts) => alts,
                    TypeData::Error => return Checked::error(db, span),
                    _ => {
                        self.emit(Diagnostic::not_a_variant(
                            db,
                            scrutinee.span(db),
                            scrut_tp,
                            self.source,
                        ));
                        return Checked::error(db, span);
                    }
                };
                // Every arm produces the same type. Use the expected type when
                // there is one (so variant literals in arms know their type),
                // otherwise a shared inference variable lets the first arm fix
                // it and the rest coerce into it.
                let ret_tp = expected.unwrap_or_else(|| self.new_unbound_var());
                // Indices of the alternatives covered by some arm, for the
                // exhaustiveness check below.
                let mut covered: Vec<usize> = vec![];
                let mut hir_arms = Vec::with_capacity(arms.len());
                for (pat, body) in arms {
                    // A variant pattern dispatches on its tag and destructures
                    // the payload through the sub-pattern. Every other pattern
                    // form is a catch-all that matches all alternatives: a
                    // wildcard binds nothing, a variable binds the whole
                    // scrutinee, and a tuple pattern is a type error against a
                    // variant (reported by `check_pat`).
                    let (hir_pat, bindings) = match pat.data(db) {
                        PatternData::Variant(tag, sub) => {
                            let alt_idx = match alts.iter().position(|(n, _)| *n == tag) {
                                Some(i) => i,
                                None => {
                                    self.emit(Diagnostic::unknown_variant_alt(
                                        db,
                                        pat.span(db),
                                        tag,
                                        self.source,
                                    ));
                                    continue;
                                }
                            };
                            covered.push(alt_idx);
                            let payload_tp = alts[alt_idx].1;
                            let (payload, bindings) = match sub {
                                Some(sub) => {
                                    let (p, b) = self.check_pat(sub, payload_tp);
                                    (Some(Box::new(p)), b)
                                }
                                None => (None, vec![]),
                            };
                            (
                                hir::Pattern {
                                    kind: hir::PatternKind::Variant {
                                        tag_index: alt_idx,
                                        payload,
                                    },
                                    tp: scrut_tp,
                                    span: pat.span(db),
                                },
                                bindings,
                            )
                        }
                        _ => {
                            covered.extend(0..alts.len());
                            self.check_pat(pat, scrut_tp)
                        }
                    };
                    // Bind the arm's pattern variables for the arm body only.
                    let saved = self.push_bindings(bindings);
                    let body = self.infer_expr(body, Some(ret_tp));
                    self.pop_bindings(saved);
                    hir_arms.push(hir::MatchArm {
                        pat: hir_pat,
                        body: body.expr,
                    });
                }
                // Exhaustiveness: every alternative must be covered.
                let missing: Vec<Ident> = alts
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !covered.contains(i))
                    .map(|(_, (name, _))| *name)
                    .collect();
                if !missing.is_empty() {
                    self.emit(Diagnostic::non_exhaustive_match(
                        db,
                        span,
                        &missing,
                        self.source,
                    ));
                }
                (
                    ret_tp,
                    false,
                    hir::ExprKind::Match {
                        scrutinee: Box::new(scrut.expr),
                        arms: hir_arms,
                    },
                )
            }
        };
        // Erasure gate: inside a generic function, a value whose layout
        // depends on a type parameter cannot be materialized — the function
        // is compiled once, with the parameter's size erased — so report it
        // and poison the type instead of handing the lowerer a `Var(T)`.
        if !self.type_params.is_empty()
            && let Some(param) = layout_param(db, self.loader, tp, &self.type_params, &mut vec![])
        {
            self.emit(Diagnostic::erased_type_param(db, span, param, self.source));
            let tp = TypeData::error(db);
            return Checked {
                tp,
                is_mut,
                ok: true,
                expr: hir::Expr { kind, tp, span },
            };
        }
        let expr = hir::Expr { kind, tp, span };
        let mut ok = true;
        if let Some(expected) = expected {
            ok = self.coerce_into(tp, expected);
            if !ok {
                let mut diag = Diagnostic::type_mismatch(db, span, expected, tp, self.source);
                // If a local binding shadowed a top-level value of the same
                // name, point the user at the explicit path.
                if let ExprData::Var(path) = e.data(db)
                    && path.segments.len() == 1
                    && matches!(&expr.kind, hir::ExprKind::Var(VarRef::Local(_)))
                {
                    diag.notes.extend(self.shadowed_notes(path.segments[0]));
                }
                diag.notes
                    .extend(self.shadowed_callee_notes.iter().cloned());
                self.emit(diag);
            }
        }
        Checked {
            tp,
            is_mut,
            ok,
            expr,
        }
    }

    /// Checks that the struct-literal fields `items` select a valid alternative
    /// of the variant type `variant_tp` (issue #36): there must be exactly one
    /// field, its name must be one of the variant's alternatives, and its value
    /// must coerce to that alternative's payload type. Reports a diagnostic and
    /// returns `None` when the selection itself is invalid; a bad payload is
    /// reported by the recursive [`Env::infer_expr`] call. On success returns
    /// the selected alternative's index and the typed payload expression.
    fn check_variant_selection(
        &mut self,
        e: ExprId<'a>,
        items: &[(Ident<'a>, ExprId<'a>)],
        variant_tp: TypeId<'a>,
    ) -> Option<(usize, hir::Expr<'a>)> {
        let db = self.db;
        let alts = match self.resolve(variant_tp).data(db) {
            TypeData::Variant(alts) => alts,
            _ => unreachable!("caller verified the expected type is a variant"),
        };
        if items.len() != 1 {
            self.emit(Diagnostic::variant_arity(
                db,
                e.span(db),
                items.len(),
                self.source,
            ));
            return None;
        }
        let (tag, expr) = items[0];
        let alt_idx = match alts.iter().position(|(n, _)| *n == tag) {
            Some(i) => i,
            None => {
                self.emit(Diagnostic::unknown_variant_alt(
                    db,
                    e.span(db),
                    tag,
                    self.source,
                ));
                return None;
            }
        };
        let payload_tp = alts[alt_idx].1;
        let payload = self.infer_expr(expr, Some(payload_tp)).expr;
        Some((alt_idx, payload))
    }
}
