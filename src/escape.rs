//! Escape analysis: rejects values that contain a pointer to a local
//! variable. Locals live on the stack (or the evaluator's simulated stack),
//! so a pointer to one would dangle once the function returns or the static
//! is materialized.

use std::collections::HashMap;

use salsa::{Accumulator, Database};

use crate::{
    ast::{Ident, Span},
    diagnostic::Diagnostic,
    hir,
    input::Source,
    module::ModuleLoader,
    tp::{self, TypeData, TypeId, VarRef},
};

/// Checks that `e` (a function body or static initializer) does not produce a
/// value containing a pointer to a local variable.
pub fn check_escapes<'a>(
    db: &'a dyn Database,
    loader: ModuleLoader,
    source: Source,
    in_static: bool,
    e: &hir::Expr<'a>,
) {
    let mut check = EscapeCheck {
        db,
        loader,
        in_static,
        locals: HashMap::new(),
    };
    if let Some(span) = check.check(e) {
        Diagnostic::escaping_local_pointer(db, span, source).accumulate(db);
    }
}

/// Taint analysis: tracks which locals may hold a pointer to a local variable
/// and reports the first expression whose value may contain one.
struct EscapeCheck<'a> {
    db: &'a dyn Database,
    loader: ModuleLoader,
    in_static: bool,
    locals: HashMap<Ident<'a>, bool>,
}

impl<'a> EscapeCheck<'a> {
    /// Returns the span of a subexpression whose value may contain a pointer
    /// to a local variable, or `None` if the value is safe.
    fn check(&mut self, e: &hir::Expr<'a>) -> Option<Span<'a>> {
        match &e.kind {
            hir::ExprKind::AddressOf(inner) => {
                if self.in_static && !tp::is_place(inner, self.db, self.loader) {
                    None
                } else if self.address_is_local(inner) {
                    Some(e.span)
                } else {
                    None
                }
            }
            hir::ExprKind::Var(VarRef::Local(name)) => {
                if self.locals.get(name).copied().unwrap_or(false) {
                    Some(e.span)
                } else {
                    None
                }
            }
            hir::ExprKind::Var(VarRef::Global(_)) => None,
            hir::ExprKind::Field { base, field } => {
                let base_span = self.check(base);
                let base_tp = tp::expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                    if field.text(self.db).as_str() == "valid" {
                        None
                    } else {
                        base_span
                    }
                } else if self.type_contains_pointer(e.tp) {
                    base_span
                } else {
                    None
                }
            }
            hir::ExprKind::Index(base, idx) => {
                let base_span = self.check(base);
                let idx_span = self.check(idx);
                if matches!(idx.tp.data(self.db), TypeData::Range) {
                    let base_tp = tp::expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                    if self.in_static && !tp::is_place(base, self.db, self.loader) {
                        None
                    } else if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                        base_span.or(idx_span)
                    } else if self.address_is_local(base) {
                        Some(e.span)
                    } else {
                        base_span.or(idx_span)
                    }
                } else if self.type_contains_pointer(e.tp) {
                    base_span.or(idx_span)
                } else {
                    None
                }
            }
            hir::ExprKind::IndexAll(base) => {
                let base_span = self.check(base);
                let base_tp = tp::expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                if self.in_static
                    && matches!(base_tp.data(self.db), TypeData::Array(..))
                    && !tp::is_place(base, self.db, self.loader)
                {
                    None
                } else if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                    base_span
                } else if self.address_is_local(base) {
                    Some(e.span)
                } else {
                    base_span
                }
            }
            hir::ExprKind::Deref(inner) => {
                let inner_span = self.check(inner);
                if inner_span.is_some() && self.type_contains_pointer(self.pointee_type(inner.tp)) {
                    Some(e.span)
                } else {
                    None
                }
            }
            hir::ExprKind::Struct(fields) => fields.iter().find_map(|(_, f)| self.check(f)),
            hir::ExprKind::Tuple(exprs) => exprs.iter().find_map(|f| self.check(f)),
            hir::ExprKind::Array(exprs) => exprs.iter().find_map(|f| self.check(f)),
            hir::ExprKind::ArrayRepeat(expr, _) => self.check(expr),
            hir::ExprKind::Variant { payload, .. } => self.check(payload),
            hir::ExprKind::Cast { expr, .. } => {
                let span = self.check(expr);
                if self.type_contains_pointer(expr.tp) {
                    span
                } else {
                    None
                }
            }
            hir::ExprKind::Let(pat, init, body) => {
                let init_span = self.check(init);
                let saved = self.bind_pattern(pat, init_span.is_some());
                let result = self.check(body);
                self.restore(saved);
                result
            }
            hir::ExprKind::If(cond, th, el) => {
                self.check(cond);
                let base = self.locals.clone();
                let th_span = self.check(th);
                let th_locals = std::mem::replace(&mut self.locals, base.clone());
                let el_span = el.as_ref().and_then(|e| self.check(e));
                let el_locals = std::mem::replace(&mut self.locals, base);
                self.merge(th_locals);
                self.merge(el_locals);
                th_span.or(el_span)
            }
            hir::ExprKind::While(cond, body) => {
                self.check(cond);
                let base = self.locals.clone();
                self.check(body);
                let body_locals = std::mem::replace(&mut self.locals, base);
                self.merge(body_locals);
                None
            }
            hir::ExprKind::Assign(lhs, rhs) => {
                let rhs_span = self.check(rhs);
                self.assign(lhs, rhs_span.is_some());
                None
            }
            hir::ExprKind::Seq(e1, e2) => {
                self.check(e1);
                self.check(e2)
            }
            hir::ExprKind::Match { scrutinee, arms } => {
                let scrut_span = self.check(scrutinee);
                let base = self.locals.clone();
                let mut result = None;
                let mut merged = base.clone();
                for arm in arms {
                    self.locals = base.clone();
                    let saved = self.bind_pattern(&arm.pat, scrut_span.is_some());
                    let arm_span = self.check(&arm.body);
                    self.restore(saved);
                    if result.is_none() {
                        result = arm_span;
                    }
                    for (name, tainted) in &self.locals {
                        if *tainted {
                            merged.insert(*name, true);
                        }
                    }
                }
                self.locals = merged;
                result
            }
            _ => None,
        }
    }

    /// Whether taking the address of `e` yields a pointer to local storage
    /// (a local variable or a temporary) rather than to a static.
    fn address_is_local(&mut self, e: &hir::Expr<'a>) -> bool {
        match &e.kind {
            hir::ExprKind::Var(VarRef::Local(_)) => true,
            hir::ExprKind::Var(VarRef::Global(_)) => false,
            hir::ExprKind::Field { base, .. } => self.address_is_local(base),
            hir::ExprKind::Index(base, idx) => {
                if matches!(idx.tp.data(self.db), TypeData::Range) {
                    return true;
                }
                let base_tp = tp::expand_type(self.db, self.loader, base.tp).unwrap_or(base.tp);
                if matches!(base_tp.data(self.db), TypeData::Slice(..)) {
                    self.check(base).is_some()
                } else {
                    self.address_is_local(base)
                }
            }
            hir::ExprKind::Deref(inner) => self.check(inner).is_some(),
            _ => true,
        }
    }

    /// Records that `lhs` is assigned a value whose taint is `tainted`.
    fn assign(&mut self, lhs: &hir::Expr<'a>, tainted: bool) {
        match &lhs.kind {
            hir::ExprKind::Var(VarRef::Local(name)) => {
                self.locals.insert(*name, tainted);
            }
            hir::ExprKind::Field { base, .. } | hir::ExprKind::Index(base, _) => {
                if let Some(name) = local_root(base) {
                    let old = self.locals.get(&name).copied().unwrap_or(false);
                    self.locals.insert(name, old || tainted);
                }
            }
            hir::ExprKind::Deref(inner) if tainted && self.check(inner).is_some() => {
                for value in self.locals.values_mut() {
                    *value = true;
                }
            }
            _ => {}
        }
    }

    /// Binds a pattern's variables with the given taint, returning the
    /// previous bindings so they can be restored.
    fn bind_pattern(
        &mut self,
        pat: &hir::Pattern<'a>,
        tainted: bool,
    ) -> Vec<(Ident<'a>, Option<bool>)> {
        let mut saved = vec![];
        self.bind_pattern_into(pat, tainted, &mut saved);
        saved
    }

    fn bind_pattern_into(
        &mut self,
        pat: &hir::Pattern<'a>,
        tainted: bool,
        saved: &mut Vec<(Ident<'a>, Option<bool>)>,
    ) {
        match &pat.kind {
            hir::PatternKind::Wildcard | hir::PatternKind::Error => {}
            hir::PatternKind::Var(name, _) => {
                let old = self.locals.insert(*name, tainted);
                saved.push((*name, old));
            }
            hir::PatternKind::Tuple(pats) => {
                for p in pats {
                    self.bind_pattern_into(p, tainted, saved);
                }
            }
            hir::PatternKind::Variant { payload, .. } => {
                if let Some(p) = payload {
                    self.bind_pattern_into(p, tainted, saved);
                }
            }
        }
    }

    fn restore(&mut self, saved: Vec<(Ident<'a>, Option<bool>)>) {
        for (name, old) in saved.into_iter().rev() {
            match old {
                Some(v) => {
                    self.locals.insert(name, v);
                }
                None => {
                    self.locals.remove(&name);
                }
            }
        }
    }

    fn merge(&mut self, other: HashMap<Ident<'a>, bool>) {
        for (name, tainted) in other {
            if tainted {
                self.locals.insert(name, true);
            }
        }
    }

    /// Whether `tp` contains a pointer, slice, or function type anywhere.
    fn type_contains_pointer(&self, tp: TypeId<'a>) -> bool {
        let tp = tp::expand_type(self.db, self.loader, tp).unwrap_or(tp);
        match tp.data(self.db) {
            TypeData::Ref(..) | TypeData::Slice(..) | TypeData::Fn(..) => true,
            TypeData::Struct(fields) => {
                fields.iter().any(|(_, tp)| self.type_contains_pointer(*tp))
            }
            TypeData::Tuple(items) => items.iter().any(|tp| self.type_contains_pointer(*tp)),
            TypeData::Variant(alts) => alts.iter().any(|(_, tp)| self.type_contains_pointer(*tp)),
            TypeData::Array(_, elem) => self.type_contains_pointer(elem),
            _ => false,
        }
    }

    /// The pointee type of a reference type, or `tp` itself if it is not a
    /// reference.
    fn pointee_type(&self, tp: TypeId<'a>) -> TypeId<'a> {
        let tp = tp::expand_type(self.db, self.loader, tp).unwrap_or(tp);
        match tp.data(self.db) {
            TypeData::Ref(inner, _) => inner,
            _ => tp,
        }
    }
}

/// The root local variable of a place expression, if any.
fn local_root<'a>(e: &hir::Expr<'a>) -> Option<Ident<'a>> {
    match &e.kind {
        hir::ExprKind::Var(VarRef::Local(name)) => Some(*name),
        hir::ExprKind::Field { base, .. } => local_root(base),
        hir::ExprKind::Index(base, _) => local_root(base),
        _ => None,
    }
}
