use super::*;

impl Diagnostic {
    /// Reported when an expression's inferred type cannot be coerced into the
    /// expected type.
    pub fn type_mismatch(
        db: &dyn Database,
        span: Span,
        exp: TypeId,
        got: TypeId,
        source: Source,
    ) -> Diagnostic {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type mismatch: expected {}, found {}",
                exp.to_string(db),
                got.to_string(db)
            ),
        )
    }

    /// Reported when a call provides fewer arguments than the signature
    /// requires. `id` is the 1-based position of the missing argument.
    pub fn missing_argument(
        db: &dyn Database,
        id: usize,
        span: Span,
        tp: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("missing arg #{} of type {}", id, tp.to_string(db)),
        )
    }

    /// Reported when a call provides more arguments than the signature accepts.
    pub fn unexpected_argument(db: &dyn Database, id: usize, span: Span, source: Source) -> Self {
        Diagnostic::error(db, source, span, format!("unexpected arg #{}", id))
    }

    /// Reported when an implicit parameter (issue #45) has no matching value
    /// in any enclosing scope or the global environment.
    pub fn no_implicit_value(
        db: &dyn Database,
        span: Span,
        tp: TypeId,
        param_name: Option<Ident>,
        source: Source,
    ) -> Self {
        let for_param = match param_name {
            Some(name) => format!(" for parameter `{}`", name.text(db)),
            None => String::new(),
        };
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "no implicit value of type {}{} found in scope",
                tp.to_string(db),
                for_param
            ),
        );
        diag.notes.push(
            "add a binding of this type, or pass the value explicitly with `~name = value`"
                .to_string(),
        );
        diag
    }

    /// Reported when more than one value of the required type is visible in
    /// the same scope, so implicit resolution is ambiguous (issue #45).
    pub fn ambiguous_implicit_value(
        db: &dyn Database,
        span: Span,
        tp: TypeId,
        candidates: &[String],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "multiple implicit values of type {} found in scope: {}",
                tp.to_string(db),
                candidates.join(", ")
            ),
        );
        diag.notes
            .push("pass the intended value explicitly with `~name = value`".to_string());
        diag
    }

    /// Reported when an explicit implicit argument names a parameter that
    /// does not exist on the callee.
    pub fn unknown_implicit_arg(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unknown implicit parameter: {}", name.text(db)),
        )
    }

    /// Reported when an explicit implicit argument names a parameter that is
    /// not implicit.
    pub fn not_implicit_param(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("parameter `{}` is not implicit", name.text(db)),
        )
    }

    /// Reported when an explicit implicit argument is given twice for the
    /// same parameter.
    pub fn duplicate_implicit_arg(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("implicit argument `{}` was already provided", name.text(db)),
        )
    }

    /// Reported when an explicit implicit argument is passed by name to a
    /// function value, whose implicit parameters are unnamed.
    pub fn unnamed_implicit_arg(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "cannot pass implicit argument `{}` by name to a function value",
                name.text(db)
            ),
        );
        diag.notes.push(
            "implicit parameters of a function value are unnamed; pass it implicitly or call a named function"
                .to_string(),
        );
        diag
    }

    /// Reported when a type expression or struct literal names something
    /// that is not a type definition.
    pub fn unknown_type(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(db, source, span, format!("unknown type: {}", name.text(db)))
    }

    /// Reported when a struct literal's name resolves to a type whose
    /// definition is not a (anonymous) struct.
    pub fn not_a_struct(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("{} is not a struct type", name.text(db)),
        )
    }

    /// Reported when a variant value (issue #36) does not select exactly one
    /// alternative.
    pub fn variant_arity(db: &dyn Database, span: Span, count: usize, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "a variant value must select exactly one alternative, but {} were given",
                count
            ),
        )
    }

    /// Reported when a variant value (issue #36) names a tag that is not one
    /// of the variant's alternatives.
    pub fn unknown_variant_alt(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("`{}` is not an alternative of this variant", name.text(db)),
        )
    }

    /// Reported when the scrutinee of a `match` (issue #36) does not have a
    /// variant type: `match` dispatches on a sum type's runtime tag, so it
    /// can only be applied to a variant.
    pub fn not_a_variant(db: &dyn Database, span: Span, tp: TypeId, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "match requires a variant type, but this expression has type {}",
                tp.to_string(db)
            ),
        )
    }

    /// Reported when a variant pattern (issue #36) appears somewhere other
    /// than the top level of a `match` arm: nested inside another pattern, or
    /// in a `let` / parameter position. Only a `match` arm can dispatch on a
    /// variant's runtime tag.
    pub fn misplaced_variant_pattern(db: &dyn Database, span: Span, source: Source) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            "variant patterns are only allowed at the top level of a match arm".to_string(),
        );
        diag.notes
            .push("only a match arm can dispatch on a variant's runtime tag".to_string());
        diag
    }

    /// Reported when a `match` (issue #36) leaves some alternatives of the
    /// matched variant uncovered. Matching must be exhaustive: every
    /// alternative needs at least one arm. `missing` lists the alternatives
    /// no arm handles.
    pub fn non_exhaustive_match(
        db: &dyn Database,
        span: Span,
        missing: &[Ident],
        source: Source,
    ) -> Self {
        let names: Vec<String> = missing
            .iter()
            .map(|name| format!("`{}`", name.text(db)))
            .collect();
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!("non-exhaustive match: no arm covers {}", names.join(", ")),
        );
        diag.notes
            .push("every alternative of the matched variant must be covered by an arm".to_string());
        diag
    }

    /// Reported when a chain of `type` definitions contains a cycle.
    pub fn cyclic_type(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("cyclic type definition: {}", name.text(db)),
        )
    }

    /// Reported when a generic type is used without its type arguments.
    pub fn unapplied_type(
        db: &dyn Database,
        span: Span,
        name: Ident,
        arity: usize,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "generic type `{}` requires {} type argument{}: write `{}[{}]`",
                name.text(db),
                arity,
                if arity == 1 { "" } else { "s" },
                name.text(db),
                "_".repeat(arity),
            ),
        )
    }

    /// Reported when a generic function uses a type parameter in a position
    /// whose layout depends on it. Generic functions are type-erased —
    /// compiled once, with no per-instantiation code generation — so a
    /// parameter may only appear in size-independent positions, e.g. inside
    /// a slice.
    pub fn erased_type_param(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type parameter `{}` must have a known size here",
                name.text(db)
            ),
        )
    }

    /// Reported when a call passes the wrong number of type arguments to a
    /// function, or passes type arguments to a function that is not generic.
    pub fn fn_type_args(
        db: &dyn Database,
        span: Span,
        expected: usize,
        got: usize,
        source: Source,
    ) -> Self {
        let message = if expected == 0 {
            "this function is not generic; it takes no type arguments".to_string()
        } else {
            format!(
                "generic function expects {} type argument{}, got {}",
                expected,
                if expected == 1 { "" } else { "s" },
                got
            )
        };
        Diagnostic::error(db, source, span, message)
    }

    /// Reported when a generic type is applied to the wrong number of type
    /// arguments.
    pub fn wrong_type_args(
        db: &dyn Database,
        span: Span,
        name: Ident,
        expected: usize,
        got: usize,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "type `{}` expects {} type argument{}, got {}",
                name.text(db),
                expected,
                if expected == 1 { "" } else { "s" },
                got
            ),
        )
    }

    /// Reported when a generic type definition lists the same type
    /// parameter twice.
    pub fn duplicate_type_param(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("duplicate type parameter: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal initializes a field that the type does
    /// not have.
    pub fn unknown_field(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unknown field: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal initializes the same field twice.
    pub fn duplicate_field(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("duplicate field: {}", name.text(db)),
        )
    }

    /// Reported when a struct literal omits a field.
    pub fn missing_field(db: &dyn Database, span: Span, name: Ident, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("missing field: {}", name.text(db)),
        )
    }

    /// Reported when a field access names a field the type does not have.
    pub fn no_field_on_type(
        db: &dyn Database,
        span: Span,
        name: Ident,
        tp: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "no field named {} on type {}",
                name.text(db),
                tp.to_string(db)
            ),
        )
    }

    /// Reported when something that is not a function is called.
    pub fn not_a_function(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression is not a function and cannot be called".to_string(),
        )
    }

    /// Reported when an unqualified call name has several accessible
    /// candidates that all match the call's types, so the compiler cannot
    /// choose one.
    pub fn ambiguous_call(
        db: &dyn Database,
        span: Span,
        name: String,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(db, source, span, format!("ambiguous call to `{name}`"));
        diag.notes = candidates
            .iter()
            .map(|(qualified, sig)| format!("candidate `{qualified}`: {sig}"))
            .collect();
        if let Some((first, _)) = candidates.first() {
            diag.notes.push(format!(
                "disambiguate with an explicit path, e.g. `crate::{first}`"
            ));
        }
        diag
    }

    /// Reported when an unqualified call name has several accessible
    /// candidates but none of them accepts the call's argument types.
    pub fn no_matching_function(
        db: &dyn Database,
        span: Span,
        name: String,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!("no function `{name}` matches this call"),
        );
        diag.notes = candidates
            .iter()
            .map(|(qualified, sig)| format!("candidate `{qualified}`: {sig}"))
            .collect();
        diag
    }

    /// Reported when an unqualified value name has several accessible
    /// candidates that all match the expected type (or no expected type is
    /// known).
    pub fn ambiguous_value(
        db: &dyn Database,
        span: Span,
        name: String,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(db, source, span, format!("ambiguous value `{name}`"));
        diag.notes = candidates
            .iter()
            .map(|(qualified, tp)| format!("candidate `{qualified}`: {tp}"))
            .collect();
        if let Some((first, _)) = candidates.first() {
            diag.notes.push(format!(
                "disambiguate with an explicit path, e.g. `crate::{first}`"
            ));
        }
        diag
    }

    /// Reported when an unqualified value name has several accessible
    /// candidates but none of them matches the expected type.
    pub fn no_matching_value(
        db: &dyn Database,
        span: Span,
        name: String,
        expected: TypeId,
        candidates: &[(String, String)],
        source: Source,
    ) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            format!(
                "no value `{name}` matches expected type {}",
                expected.to_string(db)
            ),
        );
        diag.notes = candidates
            .iter()
            .map(|(qualified, tp)| format!("candidate `{qualified}`: {tp}"))
            .collect();
        diag
    }

    /// Reported when assigning to an immutable binding.
    pub fn cannot_assign(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be mutated".to_string(),
        )
    }

    /// Reported when indexing into a type that is neither array nor slice.
    pub fn cannot_index(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be indexed".to_string(),
        )
    }

    /// Reported when dereferencing an expression that is not a one-element
    /// pointer (`&T` / `&mut T`).
    pub fn cannot_dereference(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be dereferenced".to_string(),
        )
    }

    /// Reported when an index expression's index is neither an integer nor a
    /// range.
    pub fn cannot_index_with(db: &dyn Database, span: Span, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "this expression cannot be used as an index".to_string(),
        )
    }

    /// Reported when a tuple pattern does not match the arity of the value
    /// being bound.
    pub fn unexpected_tuple(
        db: &dyn Database,
        span: Span,
        n: usize,
        tp: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "expected {}, but this matches a {}-element tuple",
                tp.to_string(db),
                n
            ),
        )
    }

    /// Reported when an `if` without an `else` is used in a value position
    /// where its type is not unit.
    pub fn missing_else_branch(db: &dyn Database, span: Span, tp: TypeId, source: Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("missing else branch of type {}", tp.to_string(db)),
        )
    }

    /// Reported when a cast between two types is not allowed. Only
    /// primitive-to-primitive, pointer-to-pointer, and array-to-slice/pointer
    /// conversions are supported.
    pub fn invalid_cast(
        db: &dyn Database,
        span: Span,
        from: TypeId,
        to: TypeId,
        source: Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!(
                "cannot cast from {} to {}",
                from.to_string(db),
                to.to_string(db)
            ),
        )
    }
}
