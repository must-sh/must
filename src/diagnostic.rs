use std::{fmt::Display, ops::Range};

use ariadne::Config;
use lalrpop_util::ParseError;

use crate::{ast::Span, input};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Severity {
    Error,
}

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

    pub fn as_ariadne_report<'a>(
        &self,
        filename: &'a String,
        color: bool,
    ) -> ariadne::Report<'a, (&'a String, Range<usize>)> {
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
        .with_config(Config::new().with_color(color));
        builder.with_notes(&self.notes);
        builder.finish()
    }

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
