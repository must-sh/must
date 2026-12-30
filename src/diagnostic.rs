//! User-facing diagnostics.
//!
//! Diagnostics are collected through a salsa accumulator, so they survive
//! memoized queries and are deduplicated automatically. Rendering is done
//! with the `ariadne` crate, which draws annotated source snippets.

use std::{fmt::Display, ops::Range};

use ariadne::Config;
use lalrpop_util::ParseError;
use salsa::Database;

use crate::{
    ast::{Ident, Path, Span},
    input,
    resolve::ResolveFailure,
};

/// How severe a diagnostic is. Only errors are currently produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    Error,
}

/// A single compiler diagnostic, pointing at a byte range in one source file.
#[salsa::accumulator]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub start_byte: usize,
    pub end_byte: usize,
    pub message: String,
    pub notes: Vec<String>,
    pub source: input::Source,
}

impl Diagnostic {
    /// Creates an error diagnostic spanning `span` within `source`.
    pub fn error(
        db: &dyn salsa::Database,
        source: input::Source,
        span: Span,
        message: impl Into<String>,
    ) -> Self {
        Self {
            severity: Severity::Error,
            start_byte: span.start_byte(db),
            end_byte: span.end_byte(db),
            message: message.into(),
            notes: vec![],
            source,
        }
    }

    /// Renders this diagnostic as an `ariadne` report with an annotated
    /// source snippet. `filename` is shown in the report header.
    pub fn as_ariadne_report<'a>(
        &self,
        filename: &'a str,
        color: bool,
    ) -> ariadne::Report<'a, (&'a str, Range<usize>)> {
        let mut builder = ariadne::Report::build(
            ariadne::ReportKind::Error,
            (filename, self.start_byte..self.end_byte),
        )
        .with_message(&self.message)
        // ariadne only draws the caret/annotation for a label that has a
        // message, so repeat the message here as well
        .with_label(
            ariadne::Label::new((filename, self.start_byte..self.end_byte))
                .with_message(&self.message),
        )
        // Spans are byte offsets (as produced by the lexer); ariadne's
        // default index type is character offsets, which drifts on any
        // non-ASCII character before the diagnostic.
        .with_config(
            Config::new()
                .with_color(color)
                .with_index_type(ariadne::IndexType::Byte),
        );
        builder.with_notes(&self.notes);
        builder.finish()
    }

    /// Reported when a module defines the same name twice in one namespace.
    pub fn duplicate_definition(
        db: &dyn Database,
        span: Span,
        name: Ident,
        _previous: Span,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("duplicate definition of `{}` in this module", name.text(db)),
        )
    }

    /// Reported when a type expression names something that is not a type.
    pub fn unknown_type_path(
        db: &dyn Database,
        span: Span,
        path: &Path,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unknown type: {}", path.display(db)),
        )
    }

    /// Reported when a path fails to resolve (unknown/private/ambiguous
    /// module or item, wrong namespace, ...).
    pub fn resolve_error(
        db: &dyn Database,
        span: Span,
        failure: &ResolveFailure,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(db, source, span, failure.message())
    }

    /// Reported when a `static` initializer calls a function. Static
    /// initializers are evaluated at compile time, so calls are not allowed.
    pub fn function_call_in_static(db: &dyn Database, span: Span, source: input::Source) -> Self {
        let mut diag = Diagnostic::error(
            db,
            source,
            span,
            "function calls are not allowed in static initializers",
        );
        diag.notes
            .push("static initializers are evaluated at compile time".into());
        diag
    }

    /// Reported when a static initializer refers to itself, directly or
    /// through other statics.
    pub fn cyclic_static(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("cyclic static initializer involving `{}`", name.text(db)),
        )
    }

    /// Reported when a `static` initializer takes the address of a temporary
    /// value (e.g. `&42` or `"hi" as []u8`). The temporary has no stable
    /// storage in the static's data.
    pub fn temporary_address_in_static(
        db: &dyn Database,
        span: Span,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "cannot take the address of a temporary in a static initializer",
        )
    }

    /// Reported when a `static` initializer's value contains a pointer to a
    /// local variable, which does not exist at runtime.
    pub fn escaping_local_pointer(db: &dyn Database, span: Span, source: input::Source) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "pointer to a local variable escapes the static initializer",
        )
    }

    /// Reported when a `static` initializer assigns to a top-level static.
    pub fn assign_to_static_in_static(
        db: &dyn Database,
        span: Span,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            "cannot assign to a static in a static initializer",
        )
    }

    /// Reported when a type parameter is used outside the definition that
    /// binds it.
    pub fn unbound_type_param(
        db: &dyn Database,
        span: Span,
        name: Ident,
        source: input::Source,
    ) -> Self {
        Diagnostic::error(
            db,
            source,
            span,
            format!("unbound type parameter: {}", name.text(db)),
        )
    }

    /// Converts a `lalrpop` parse error into a diagnostic with a useful
    /// message and, where available, a list of expected tokens.
    pub fn parser_error<T: Display, E>(
        err: ParseError<usize, T, E>,
        source: input::Source,
    ) -> Self {
        match err {
            lalrpop_util::ParseError::InvalidToken { location } => Self {
                severity: Severity::Error,
                start_byte: location,
                end_byte: location,
                message: "invalid token".into(),
                notes: vec![],
                source,
            },
            lalrpop_util::ParseError::UnrecognizedEof { location, expected } => Self {
                severity: Severity::Error,
                start_byte: location,
                end_byte: location,
                message: "unexpected end of file".into(),
                notes: vec![format!("expected one of: {}", format_expected(&expected))],
                source,
            },
            lalrpop_util::ParseError::UnrecognizedToken { token, expected } => Self {
                severity: Severity::Error,
                start_byte: token.0,
                end_byte: token.2,
                message: format!("unexpected token: {}", token.1),
                notes: vec![format!("expected one of: {}", format_expected(&expected))],
                source,
            },
            lalrpop_util::ParseError::ExtraToken { token } => Self {
                severity: Severity::Error,
                start_byte: token.0,
                end_byte: token.2,
                message: format!("unexpected token: {}", token.1),
                notes: vec![],
                source,
            },
            lalrpop_util::ParseError::User { .. } => Self {
                severity: Severity::Error,
                start_byte: 0,
                end_byte: 0,
                message: "parser error".into(),
                notes: vec![],
                source,
            },
        }
    }
}

fn format_expected(expected: &[String]) -> String {
    let mut descriptions: Vec<String> = Vec::new();
    for token in expected {
        let description = describe_token(token);
        if !descriptions.contains(&description) {
            descriptions.push(description);
        }
    }
    descriptions.join(", ")
}

/// lalrpop describes regex terminals by their raw pattern, wrapped in `r#"..."#`.
/// Turn those into something a human can read.
fn describe_token(token: &str) -> String {
    let unwrapped = token
        .strip_prefix("r#\"")
        .and_then(|s| s.strip_suffix("\"#"))
        .unwrap_or(token);
    let unwrapped = unwrapped
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(unwrapped);
    if unwrapped.contains("x00-") {
        "string literal".to_string()
    } else if unwrapped.starts_with('\'') {
        "char literal".to_string()
    } else if unwrapped.contains("0[xX]") {
        "integer literal".to_string()
    } else if unwrapped.starts_with("[0-9]") {
        "float literal".to_string()
    } else if unwrapped.starts_with("[a-zA-Z_]") {
        "identifier".to_string()
    } else {
        unwrapped.to_string()
    }
}
