use super::*;

impl<'a> Env<'a> {
    /// Binds a set of pattern variables into the current scope.
    pub fn extend(&mut self, bindings: Vec<(Ident<'a>, VarBinding<'a>)>) {
        for (name, binding) in bindings {
            self.add_var(name, binding);
        }
    }

    /// Binds an unnamed parameter (`_: T` or `~_: T`) under a synthetic name
    /// so that it can still be resolved as an implicit inside the function
    /// body.
    pub fn bind_unnamed_param(&mut self, index: usize, tp: TypeId<'a>) {
        let name = unnamed_param_name(self.db, index);
        self.add_var(name, VarBinding { tp, is_mut: false });
    }

    /// Inserts `bindings` into the current scope, returning the previous
    /// bindings they shadow so [`Env::pop_bindings`] can restore them.
    pub(super) fn push_bindings(
        &mut self,
        bindings: Vec<(Ident<'a>, VarBinding<'a>)>,
    ) -> Vec<(Ident<'a>, Option<VarBinding<'a>>)> {
        let scope = self.scopes.last_mut().unwrap();
        let mut saved = Vec::with_capacity(bindings.len());
        for (name, binding) in bindings {
            let old = scope.insert(name, binding);
            saved.push((name, old));
        }
        saved
    }

    /// Undoes a [`Env::push_bindings`], restoring any shadowed bindings.
    pub(super) fn pop_bindings(&mut self, saved: Vec<(Ident<'a>, Option<VarBinding<'a>>)>) {
        let scope = self.scopes.last_mut().unwrap();
        for (name, old) in saved.into_iter().rev() {
            match old {
                Some(binding) => {
                    scope.insert(name, binding);
                }
                None => {
                    scope.remove(&name);
                }
            }
        }
    }
}

impl<'a> Env<'a> {
    /// Adds a single variable binding to the innermost scope.
    pub(crate) fn add_var(&mut self, arg: Ident<'a>, binding: VarBinding<'a>) {
        self.scopes.last_mut().unwrap().insert(arg, binding);
    }

    /// Type-checks a pattern against `tp`, returning its typed HIR node and
    /// the variable bindings it introduces. Tuple patterns must match the
    /// value's arity.
    pub fn check_pat(
        &mut self,
        pat: PatternId<'a>,
        tp: TypeId<'a>,
    ) -> (hir::Pattern<'a>, Vec<(Ident<'a>, VarBinding<'a>)>) {
        let span = pat.span(self.db);
        match pat.data(self.db) {
            PatternData::Wildcard => (
                hir::Pattern {
                    kind: hir::PatternKind::Wildcard,
                    tp,
                    span,
                },
                vec![],
            ),
            PatternData::Var(name, is_mut) => (
                hir::Pattern {
                    kind: hir::PatternKind::Var(name, is_mut),
                    tp,
                    span,
                },
                vec![(name, VarBinding { tp, is_mut })],
            ),
            PatternData::Tuple(pats) => {
                if let TypeData::Tuple(tps) = tp.data(self.db)
                    && tps.len() == pats.len()
                {
                    let mut hir_pats = Vec::with_capacity(pats.len());
                    let mut bindings = vec![];
                    for (pat, tp) in pats.into_iter().zip(tps) {
                        let (p, b) = self.check_pat(pat, tp);
                        hir_pats.push(p);
                        bindings.extend(b);
                    }
                    (
                        hir::Pattern {
                            kind: hir::PatternKind::Tuple(hir_pats),
                            tp,
                            span,
                        },
                        bindings,
                    )
                } else {
                    self.emit(Diagnostic::unexpected_tuple(
                        self.db,
                        span,
                        pats.len(),
                        tp,
                        self.source,
                    ));
                    (
                        hir::Pattern {
                            kind: hir::PatternKind::Error,
                            tp,
                            span,
                        },
                        vec![],
                    )
                }
            }
            PatternData::Variant(_, _) => {
                // A variant pattern is only meaningful at the top level of a
                // `match` arm, where the scrutinee's tag is known and the
                // sub-pattern is checked against the selected alternative's
                // payload; `match`'s type checker handles those itself.
                // Reaching here means the pattern is nested inside another
                // pattern or sits in a `let` / parameter position, none of
                // which can dispatch on a runtime tag.
                self.emit(Diagnostic::misplaced_variant_pattern(
                    self.db,
                    span,
                    self.source,
                ));
                (
                    hir::Pattern {
                        kind: hir::PatternKind::Error,
                        tp,
                        span,
                    },
                    vec![],
                )
            }
        }
    }
}
