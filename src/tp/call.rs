use super::*;

impl<'a> Env<'a> {
    /// Type-checks a call expression. When the callee is a path to a
    /// top-level value (not shadowed by a local binding), the name is
    /// resolved by type-directed name resolution across the crate; an
    /// explicit path resolves directly.
    pub(super) fn infer_call(
        &mut self,
        e: ExprId<'a>,
        fn_expr: ExprId<'a>,
        type_args: Vec<TypeExprId<'a>>,
        args: Vec<CallArg<'a>>,
        expected: Option<TypeId<'a>>,
    ) -> (TypeId<'a>, bool, hir::ExprKind<'a>) {
        let db = self.db;
        let span = e.span(db);
        if self.in_static {
            self.emit(Diagnostic::function_call_in_static(db, span, self.source));
        }
        let resolved_type_args: Vec<TypeId> = type_args
            .into_iter()
            .map(|tp| resolve::resolve_type(db, self.loader, self.module, tp, &self.type_params))
            .collect();
        let (sig, implicit_names, local_callee_notes, callee_hir) = match fn_expr.data(db) {
            ExprData::Var(path) => {
                let mode = TrialMode::Call {
                    type_args: &resolved_type_args,
                    args: &args,
                    expected,
                };
                let candidate = match self.resolve_value(fn_expr.span(db), &path, &mode) {
                    Some(candidate) => candidate,
                    None => return (TypeData::error(db), false, hir::ExprKind::Error),
                };
                let implicit_names = self.candidate_implicit_names(&candidate);
                let var_ref = match candidate.kind {
                    ImplicitKind::Var(var_ref) => var_ref,
                    ImplicitKind::Field { .. } => unreachable!("value candidates are bindings"),
                };
                let local_notes = match var_ref {
                    VarRef::Local(name) => self.shadowed_notes(name),
                    VarRef::Global(_) => vec![],
                };
                let sig = match self.resolve(candidate.tp).data(db) {
                    TypeData::Fn(sig) => sig,
                    TypeData::Error => {
                        return (TypeData::error(db), true, hir::ExprKind::Error);
                    }
                    _ => {
                        let mut diag =
                            Diagnostic::not_a_function(db, fn_expr.span(db), self.source);
                        diag.notes.extend(local_notes.clone());
                        self.emit(diag);
                        return (TypeData::error(db), true, hir::ExprKind::Error);
                    }
                };
                let callee_hir = hir::Expr {
                    kind: hir::ExprKind::Var(var_ref),
                    tp: TypeData::Fn(sig.clone()).wrap(db),
                    span: fn_expr.span(db),
                };
                (sig, implicit_names, local_notes, callee_hir)
            }
            _ => {
                let checked = self.infer_expr(fn_expr, None);
                let fn_tp = checked.tp;
                let sig = match self.resolve(fn_tp).data(db) {
                    TypeData::Fn(sig) => sig,
                    TypeData::Error => {
                        return (TypeData::error(db), true, hir::ExprKind::Error);
                    }
                    _ => {
                        self.emit(Diagnostic::not_a_function(
                            db,
                            fn_expr.span(db),
                            self.source,
                        ));
                        return (TypeData::error(db), true, hir::ExprKind::Error);
                    }
                };
                // Function values carry no parameter names, so their implicit
                // parameters can only be resolved automatically.
                (sig, vec![], vec![], checked.expr)
            }
        };
        // Instantiate the signature: an unapplied call gets one fresh
        // inference variable per parameter — the arguments determine them,
        // and the ones they leave are erased to `Irrelevant` when their types
        // are zonked — while an applied call substitutes its type arguments
        // as they are.
        let subst = if resolved_type_args.is_empty() {
            Subst::with_fresh(self, sig.params.clone())
        } else {
            // Too many type arguments is an error; too few is allowed
            // and the remaining parameters are inferred from the
            // value arguments (partial type application).
            if resolved_type_args.len() > sig.params.len() {
                self.emit(Diagnostic::fn_type_args(
                    db,
                    fn_expr.span(db),
                    sig.params.len(),
                    resolved_type_args.len(),
                    self.source,
                ));
                return (TypeData::error(db), false, hir::ExprKind::Error);
            }
            // The type arguments are types: validate their names,
            // arity, and acyclicity. They may name the caller's own
            // type parameters — a generic function may forward its
            // parameters to another.
            for tp in &resolved_type_args {
                check_type(
                    db,
                    self.loader,
                    self.source,
                    fn_expr.span(db),
                    *tp,
                    &mut vec![],
                    &self.type_params,
                );
            }
            let mut args = resolved_type_args.clone();
            for _ in args.len()..sig.params.len() {
                args.push(self.new_unbound_var());
            }
            Subst::new(sig.params.clone(), args)
        };
        let ret_tp = subst.mk(db, sig.ret);
        let param_tps: Vec<TypeId> = sig.args.iter().map(|tp| subst.mk(db, *tp)).collect();

        // If the callee is a local binding shadowing a top-level value, attach
        // that hint to any type mismatch inside the arguments.
        let saved_callee_notes =
            std::mem::replace(&mut self.shadowed_callee_notes, local_callee_notes);

        // Match the written arguments against the parameters.
        // Positional arguments fill the non-implicit parameters in order;
        // explicit implicit arguments (`~name = expr`) match implicit
        // parameters by name.
        let mut provided: Vec<Option<hir::CallArg>> = (0..param_tps.len()).map(|_| None).collect();
        let mut positional_index = 0;
        let mut positional_count = 0;
        for arg in args {
            match arg.implicit_name {
                None => {
                    positional_count += 1;
                    while positional_index < param_tps.len() && sig.is_implicit(positional_index) {
                        positional_index += 1;
                    }
                    if positional_index >= param_tps.len() {
                        self.emit(Diagnostic::unexpected_argument(
                            db,
                            positional_count,
                            arg.expr.span(db),
                            self.source,
                        ));
                        continue;
                    }
                    let checked = self.infer_expr(arg.expr, Some(param_tps[positional_index]));
                    provided[positional_index] = Some(hir::CallArg {
                        expr: checked.expr,
                        tp: param_tps[positional_index],
                        implicit: false,
                    });
                    positional_index += 1;
                }
                Some(name) => {
                    // Explicit implicit argument: match it by name against
                    // the callee's implicit parameters.
                    let matched = implicit_names
                        .iter()
                        .enumerate()
                        .find(|(i, param_name)| **param_name == Some(name) && sig.is_implicit(*i))
                        .map(|(i, _)| i);
                    let Some(i) = matched else {
                        let is_non_implicit = implicit_names
                            .iter()
                            .enumerate()
                            .any(|(j, n)| *n == Some(name) && !sig.is_implicit(j));
                        if is_non_implicit {
                            self.emit(Diagnostic::not_implicit_param(
                                db,
                                arg.expr.span(db),
                                name,
                                self.source,
                            ));
                        } else if implicit_names.is_empty() && sig.implicit.iter().any(|&b| b) {
                            self.emit(Diagnostic::unnamed_implicit_arg(
                                db,
                                arg.expr.span(db),
                                name,
                                self.source,
                            ));
                        } else {
                            self.emit(Diagnostic::unknown_implicit_arg(
                                db,
                                arg.expr.span(db),
                                name,
                                self.source,
                            ));
                        }
                        continue;
                    };
                    if provided[i].is_some() {
                        self.emit(Diagnostic::duplicate_implicit_arg(
                            db,
                            arg.expr.span(db),
                            name,
                            self.source,
                        ));
                        continue;
                    }
                    let checked = self.infer_expr(arg.expr, Some(param_tps[i]));
                    provided[i] = Some(hir::CallArg {
                        expr: checked.expr,
                        tp: param_tps[i],
                        implicit: false,
                    });
                }
            }
        }

        // Build the argument list in parameter order, resolving any
        // implicit parameter that was not passed explicitly.
        let mut resolved_args = Vec::with_capacity(param_tps.len());
        let mut reported_missing = false;
        for (i, (param_tp, provided_arg)) in param_tps.iter().zip(provided).enumerate() {
            if let Some(arg) = provided_arg {
                resolved_args.push(arg);
            } else if sig.is_implicit(i) {
                let param_name = implicit_names.get(i).copied().flatten();
                if let Some(arg) = self.resolve_implicit(*param_tp, span, param_name) {
                    resolved_args.push(arg);
                }
            } else if !reported_missing {
                self.emit(Diagnostic::missing_argument(
                    db,
                    i + 1,
                    span,
                    *param_tp,
                    self.source,
                ));
                reported_missing = true;
            }
        }
        self.shadowed_callee_notes = saved_callee_notes;
        (
            ret_tp,
            false,
            hir::ExprKind::Call {
                callee: Box::new(callee_hir),
                type_args: resolved_type_args,
                args: resolved_args,
            },
        )
    }

    /// Resolves a value path. A local binding with the name always wins.
    /// Qualified paths resolve directly. An unqualified name with several
    /// top-level candidates is filtered by `mode` (type-directed name
    /// resolution); a single candidate is returned as-is and checked by the
    /// caller.
    fn resolve_value<'m>(
        &mut self,
        span: Span,
        path: &Path<'a>,
        mode: &TrialMode<'m, 'a>,
    ) -> Option<ValueCandidate<'a>> {
        let db = self.db;
        if path.segments.len() == 1 {
            let name = path.segments[0];
            // A local binding always shadows top-level values of the same name.
            if let Some(binding) = self
                .scopes
                .iter()
                .rev()
                .find_map(|scope| scope.get(&name))
                .cloned()
            {
                return Some(ValueCandidate {
                    kind: ImplicitKind::Var(VarRef::Local(name)),
                    tp: binding.tp,
                    is_mut: binding.is_mut,
                });
            }
            let items = resolve::accessible_values_named(db, self.loader, self.module, name);
            if items.is_empty() {
                let failure = match resolve::resolve_item(
                    db,
                    self.loader,
                    self.module,
                    path,
                    Namespace::Value,
                ) {
                    Err(failure) => failure,
                    Ok(_) => unreachable!("no accessible values with this name"),
                };
                self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                return None;
            }
            if items.len() == 1 {
                return Some(self.value_candidate(&items[0]));
            }
            let candidates: Vec<ValueCandidate<'a>> = items
                .iter()
                .map(|item| self.value_candidate(item))
                .collect();
            let matches = self.matching_candidates(candidates.clone(), mode);
            match matches.len() {
                1 => Some(matches.into_iter().next().unwrap()),
                0 => {
                    let described = self.describe_candidates(&candidates);
                    match mode {
                        TrialMode::Call { .. } => self.emit(Diagnostic::no_matching_function(
                            db,
                            span,
                            name.text(db).clone(),
                            &described,
                            self.source,
                        )),
                        TrialMode::Coerce { expected } => self.emit(Diagnostic::no_matching_value(
                            db,
                            span,
                            name.text(db).clone(),
                            *expected,
                            &described,
                            self.source,
                        )),
                        TrialMode::Any => unreachable!("Any mode keeps every candidate"),
                    }
                    None
                }
                _ => {
                    let described = self.describe_candidates(&matches);
                    match mode {
                        TrialMode::Call { .. } => self.emit(Diagnostic::ambiguous_call(
                            db,
                            span,
                            name.text(db).clone(),
                            &described,
                            self.source,
                        )),
                        _ => self.emit(Diagnostic::ambiguous_value(
                            db,
                            span,
                            name.text(db).clone(),
                            &described,
                            self.source,
                        )),
                    }
                    None
                }
            }
        } else {
            match resolve::resolve_item(db, self.loader, self.module, path, Namespace::Value) {
                Ok(ResolvedItem::Value(item)) => Some(self.value_candidate(&item)),
                Ok(ResolvedItem::Type(_)) => {
                    self.emit(Diagnostic::resolve_error(
                        db,
                        span,
                        &resolve::ResolveFailure::WrongNamespace {
                            name: path.display(db),
                            expected: "value",
                        },
                        self.source,
                    ));
                    None
                }
                Err(failure) => {
                    self.emit(Diagnostic::resolve_error(db, span, &failure, self.source));
                    None
                }
            }
        }
    }

    /// Resolves a value path used as an expression, with type-directed name
    /// resolution for unqualified names.
    pub(super) fn resolve_value_use(
        &mut self,
        e: ExprId<'a>,
        path: &Path<'a>,
        expected: Option<TypeId<'a>>,
    ) -> Option<(VarBinding<'a>, VarRef<'a>)> {
        let mode = match expected {
            Some(expected) => TrialMode::Coerce { expected },
            None => TrialMode::Any,
        };
        let candidate = self.resolve_value(e.span(self.db), path, &mode)?;
        let var_ref = match candidate.kind {
            ImplicitKind::Var(var_ref) => var_ref,
            ImplicitKind::Field { .. } => unreachable!("value candidates are bindings"),
        };
        Some((
            VarBinding {
                tp: candidate.tp,
                is_mut: candidate.is_mut,
            },
            var_ref,
        ))
    }

    /// Notes describing top-level values with `name` that are shadowed by a
    /// local binding, suggesting an explicit `crate::` path.
    pub(super) fn shadowed_notes(&self, name: Ident<'a>) -> Vec<String> {
        let items = resolve::accessible_values_named(self.db, self.loader, self.module, name);
        items
            .iter()
            .map(|item| {
                let id = item.id();
                let tp = resolve::value_tp(self.db, self.loader, id);
                format!(
                    "`crate::{}` is available but shadowed by a local binding (type {})",
                    id.display(self.db),
                    tp.to_string(self.db)
                )
            })
            .collect()
    }

    /// Builds a resolution candidate for a top-level value item.
    fn value_candidate(&self, item: &ValueItem<'a>) -> ValueCandidate<'a> {
        let id = item.id();
        let is_mut = matches!(item, ValueItem::Static { is_mut: true, .. });
        ValueCandidate {
            kind: ImplicitKind::Var(VarRef::Global(id)),
            tp: resolve::value_tp(self.db, self.loader, id),
            is_mut,
        }
    }

    /// The parameter names of a candidate, used to match explicit implicit
    /// arguments (`~name = expr`, issue #45). Only top-level functions carry
    /// parameter names; locals and statics have none.
    fn candidate_implicit_names(&self, candidate: &ValueCandidate<'a>) -> Vec<Option<Ident<'a>>> {
        match &candidate.kind {
            ImplicitKind::Var(VarRef::Global(id)) => {
                match resolve::value_by_id(self.db, self.loader, *id) {
                    Some(ValueItem::Function { def, .. }) => def
                        .args(self.db)
                        .into_iter()
                        .map(|p| match p.pat.data(self.db) {
                            PatternData::Var(name, _) => Some(name),
                            _ => None,
                        })
                        .collect(),
                    _ => vec![],
                }
            }
            _ => vec![],
        }
    }

    /// Formats candidates for diagnostics: qualified name and type.
    fn describe_candidates(&self, candidates: &[ValueCandidate<'a>]) -> Vec<(String, String)> {
        candidates
            .iter()
            .map(|candidate| {
                let name = match candidate.kind {
                    ImplicitKind::Var(VarRef::Global(id)) => id.display(self.db),
                    ImplicitKind::Var(VarRef::Local(x)) => x.text(self.db).clone(),
                    ImplicitKind::Field { .. } => self.candidate_name(&candidate.kind),
                };
                (name, candidate.tp.to_string(self.db))
            })
            .collect()
    }

    /// Returns the candidates that satisfy `mode`, without committing any
    /// inference bindings or diagnostics.
    fn matching_candidates<'m>(
        &mut self,
        candidates: Vec<ValueCandidate<'a>>,
        mode: &TrialMode<'m, 'a>,
    ) -> Vec<ValueCandidate<'a>> {
        if matches!(mode, TrialMode::Any) {
            return candidates;
        }
        let mut out = vec![];
        for candidate in candidates {
            if self.trial_candidate(&candidate, mode) {
                out.push(candidate);
            }
        }
        out
    }

    /// Tests one candidate against `mode` with a snapshot of the inference
    /// state, rolling back afterwards.
    fn trial_candidate<'m>(
        &mut self,
        candidate: &ValueCandidate<'a>,
        mode: &TrialMode<'m, 'a>,
    ) -> bool {
        match mode {
            TrialMode::Any => true,
            TrialMode::Coerce { expected } => {
                let snapshot = self.unif_table.snapshot();
                let ok = self.coerce_into(candidate.tp, *expected);
                self.unif_table.rollback_to(snapshot);
                ok
            }
            TrialMode::Call {
                type_args,
                args,
                expected,
            } => {
                let snapshot = self.unif_table.snapshot();
                let previous = self.suppress_diagnostics;
                self.suppress_diagnostics = true;
                let ok = self.trial_call(candidate, type_args, args, *expected);
                self.suppress_diagnostics = previous;
                self.unif_table.rollback_to(snapshot);
                ok
            }
        }
    }

    /// Checks whether `candidate` is callable with the given arguments and
    /// produces a value coercible to `expected`.
    fn trial_call(
        &mut self,
        candidate: &ValueCandidate<'a>,
        type_args: &[TypeId<'a>],
        args: &[CallArg<'a>],
        expected: Option<TypeId<'a>>,
    ) -> bool {
        let db = self.db;
        let sig = match self.resolve(candidate.tp).data(db) {
            TypeData::Fn(sig) => sig,
            _ => return false,
        };
        if type_args.len() > sig.params.len() {
            return false;
        }
        let mut subst_args: Vec<TypeId<'a>> = type_args.to_vec();
        while subst_args.len() < sig.params.len() {
            subst_args.push(self.new_unbound_var());
        }
        let subst = Subst::new(sig.params.clone(), subst_args);
        let param_tps: Vec<TypeId<'a>> = sig.args.iter().map(|tp| subst.mk(db, *tp)).collect();
        let implicit_names = self.candidate_implicit_names(candidate);
        let mut provided = vec![false; param_tps.len()];
        let mut positional_index = 0;
        for arg in args {
            match arg.implicit_name {
                None => {
                    while positional_index < param_tps.len() && sig.is_implicit(positional_index) {
                        positional_index += 1;
                    }
                    if positional_index >= param_tps.len() {
                        return false;
                    }
                    if !self
                        .infer_expr(arg.expr, Some(param_tps[positional_index]))
                        .ok
                    {
                        return false;
                    }
                    provided[positional_index] = true;
                    positional_index += 1;
                }
                Some(name) => {
                    let matched = implicit_names
                        .iter()
                        .enumerate()
                        .find(|(i, param_name)| **param_name == Some(name) && sig.is_implicit(*i))
                        .map(|(i, _)| i);
                    let Some(i) = matched else {
                        return false;
                    };
                    if provided[i] {
                        return false;
                    }
                    if !self.infer_expr(arg.expr, Some(param_tps[i])).ok {
                        return false;
                    }
                    provided[i] = true;
                }
            }
        }
        for (i, provided) in provided.iter().enumerate() {
            if !*provided && !sig.is_implicit(i) {
                return false;
            }
        }
        if let Some(expected) = expected {
            let ret = subst.mk(db, sig.ret);
            if !self.coerce_into(ret, expected) {
                return false;
            }
        }
        true
    }

    /// Resolves an implicit parameter of type `expected` from the enclosing
    /// scopes, innermost first, with the global environment as the outermost
    /// scope (issue #45).
    ///
    /// A scope with exactly one matching value supplies it; a scope with
    /// several is ambiguous and reports a diagnostic. Fields of struct-typed
    /// bindings are considered alongside the bindings themselves (recursively,
    /// so `x.y.z` is a candidate too), so a typeclass dictionary's fields are
    /// available to its methods.
    fn resolve_implicit(
        &mut self,
        expected: TypeId<'a>,
        span: Span<'a>,
        param_name: Option<Ident<'a>>,
    ) -> Option<hir::CallArg<'a>> {
        if matches!(self.resolve(expected).data(self.db), TypeData::Error) {
            return None;
        }
        // Snapshot the visible bindings so the search can call `&mut self`
        // helpers without holding a borrow of `self.scopes`.
        let scopes: Vec<Vec<(VarRef<'a>, VarBinding<'a>)>> = self
            .scopes
            .iter()
            .rev()
            .map(|scope| {
                scope
                    .iter()
                    .map(|(k, v)| (VarRef::Local(*k), v.clone()))
                    .collect()
            })
            .collect();

        for scope in scopes {
            let candidates = self.collect_candidates(&scope);
            match self.resolve_implicit_group(candidates, expected, span) {
                ImplicitGroupResult::NoMatch => continue,
                ImplicitGroupResult::Found(arg) => return Some(arg),
                ImplicitGroupResult::Ambiguous => return None,
            }
        }

        // The global environment is the outermost scope. Its bindings are
        // cached per function so repeated implicit lookups do not rebuild
        // them.
        if self.global_bindings_cache.is_empty() {
            let globals = self.build_global_bindings();
            self.global_bindings_cache = globals;
        }
        // `collect_candidates` takes `&mut self`, so move the cached Vec out
        // for the call and put it back afterwards instead of cloning it on
        // every implicit lookup.
        let globals = std::mem::take(&mut self.global_bindings_cache);
        let candidates = self.collect_candidates(&globals);
        self.global_bindings_cache = globals;
        match self.resolve_implicit_group(candidates, expected, span) {
            ImplicitGroupResult::NoMatch => {}
            ImplicitGroupResult::Found(arg) => return Some(arg),
            ImplicitGroupResult::Ambiguous => return None,
        }
        self.emit(Diagnostic::no_implicit_value(
            self.db,
            span,
            expected,
            param_name,
            self.source,
        ));
        None
    }

    /// Tries to resolve an implicit from one candidate group.
    fn resolve_implicit_group(
        &mut self,
        candidates: Vec<ValueCandidate<'a>>,
        expected: TypeId<'a>,
        span: Span<'a>,
    ) -> ImplicitGroupResult<'a> {
        let mode = TrialMode::Coerce { expected };
        let matches = self.matching_candidates(candidates, &mode);
        match matches.len() {
            0 => ImplicitGroupResult::NoMatch,
            1 => match self.commit_candidate(matches.into_iter().next().unwrap(), expected, span) {
                Some(arg) => ImplicitGroupResult::Found(arg),
                None => ImplicitGroupResult::NoMatch,
            },
            _ => {
                let mut names: Vec<String> = matches
                    .iter()
                    .map(|c| self.candidate_name(&c.kind))
                    .collect();
                names.sort();
                self.emit(Diagnostic::ambiguous_implicit_value(
                    self.db,
                    span,
                    expected,
                    &names,
                    self.source,
                ));
                ImplicitGroupResult::Ambiguous
            }
        }
    }

    /// Collects the values in `bindings`, including fields of struct-typed
    /// bindings (recursively).
    fn collect_candidates(
        &mut self,
        bindings: &[(VarRef<'a>, VarBinding<'a>)],
    ) -> Vec<ValueCandidate<'a>> {
        let mut out = vec![];
        for (base, binding) in bindings {
            let mut seen = vec![];
            self.collect_candidates_from(
                *base,
                binding.tp,
                binding.is_mut,
                &[],
                &mut seen,
                &mut out,
            );
        }
        out
    }

    /// Recursively collects `tp` (bound to `base` through `path`) and its
    /// struct fields as candidates. `seen` guards against cyclic struct types.
    fn collect_candidates_from(
        &mut self,
        base: VarRef<'a>,
        tp: TypeId<'a>,
        is_mut: bool,
        path: &[(TypeId<'a>, Ident<'a>)],
        seen: &mut Vec<TypeId<'a>>,
        out: &mut Vec<ValueCandidate<'a>>,
    ) {
        let resolved = self.resolve(tp);
        if matches!(resolved.data(self.db), TypeData::Error) {
            return;
        }
        let kind = if path.is_empty() {
            ImplicitKind::Var(base)
        } else {
            ImplicitKind::Field {
                base,
                path: path.to_vec(),
            }
        };
        out.push(ValueCandidate {
            kind,
            tp,
            is_mut: path.is_empty() && is_mut,
        });
        let TypeData::Struct(fields) = resolved.data(self.db) else {
            return;
        };
        if seen.contains(&resolved) {
            return;
        }
        seen.push(resolved);
        for (field_name, field_tp) in fields {
            let mut next_path = path.to_vec();
            next_path.push((resolved, field_name));
            self.collect_candidates_from(base, field_tp, false, &next_path, seen, out);
        }
        seen.pop();
    }

    /// Commits a chosen implicit candidate, unifying its type with the
    /// parameter type and materializing it as an ordinary HIR expression.
    fn commit_candidate(
        &mut self,
        candidate: ValueCandidate<'a>,
        expected: TypeId<'a>,
        span: Span<'a>,
    ) -> Option<hir::CallArg<'a>> {
        if !self.coerce_into(candidate.tp, expected) {
            return None;
        }
        let expr = self.implicit_expr(&candidate.kind, candidate.tp, span);
        Some(hir::CallArg {
            expr,
            tp: expected,
            implicit: true,
        })
    }

    /// Builds the HIR expression for a resolved implicit value: a variable,
    /// or a chain of field projections from one. The expression's span is the
    /// call site, since the implicit argument is not written in source.
    fn implicit_expr(
        &self,
        kind: &ImplicitKind<'a>,
        tp: TypeId<'a>,
        span: Span<'a>,
    ) -> hir::Expr<'a> {
        match kind {
            ImplicitKind::Var(var_ref) => hir::Expr {
                kind: hir::ExprKind::Var(*var_ref),
                tp,
                span,
            },
            ImplicitKind::Field { base, path } => {
                // `path[0].0` is the resolved type of the base binding; each
                // subsequent entry's container type is the previous field's
                // resolved type, and the candidate's `tp` is the final
                // field's type.
                let mut expr = hir::Expr {
                    kind: hir::ExprKind::Var(*base),
                    tp: path[0].0,
                    span,
                };
                for (i, (_, field)) in path.iter().enumerate() {
                    let field_tp = if i + 1 < path.len() {
                        path[i + 1].0
                    } else {
                        tp
                    };
                    expr = hir::Expr {
                        kind: hir::ExprKind::Field {
                            base: Box::new(expr),
                            field: *field,
                        },
                        tp: field_tp,
                        span,
                    };
                }
                expr
            }
        }
    }

    fn var_ref_name(&self, base: VarRef<'a>) -> String {
        match base {
            VarRef::Local(x) => {
                let text = x.text(self.db);
                if text.starts_with('$') {
                    "_".to_string()
                } else {
                    text.clone()
                }
            }
            VarRef::Global(id) => id.qualified.text(self.db).clone(),
        }
    }

    /// A human-readable name for a candidate, used in ambiguity diagnostics.
    fn candidate_name(&self, kind: &ImplicitKind<'a>) -> String {
        match kind {
            ImplicitKind::Var(base) => self.var_ref_name(*base),
            ImplicitKind::Field { base, path } => {
                let mut name = self.var_ref_name(*base);
                for (_, field) in path {
                    name.push('.');
                    name.push_str(field.text(self.db));
                }
                name
            }
        }
    }

    /// Builds the list of crate-accessible top-level values, used as the
    /// outermost implicit scope.
    fn build_global_bindings(&self) -> Vec<(VarRef<'a>, VarBinding<'a>)> {
        let mut out = vec![];
        for item in resolve::accessible_values(self.db, self.loader, self.module) {
            let id = item.id();
            let is_mut = matches!(item, ValueItem::Static { is_mut: true, .. });
            out.push((
                VarRef::Global(id),
                VarBinding {
                    tp: resolve::value_tp(self.db, self.loader, id),
                    is_mut,
                },
            ));
        }
        out
    }
}
