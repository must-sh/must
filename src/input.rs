//! Source-file inputs and literal parsing helpers.
//!
//! A [`Source`] is a salsa input holding one file's text and path; parsing it
//! is memoized in [`parse_file`]. The `parse_*` helpers turn lexer-level
//! token strings into values, returning `Result`s that the grammar converts
//! into diagnostics (see `src/parser.lalrpop`).

use std::path::PathBuf;

use salsa::{Accumulator, Database};

use crate::{ast::File, diagnostic::Diagnostic, parser};

/// One source file: its full text and path. Using a salsa input means every
/// downstream query is automatically memoized per file.
#[salsa::input(debug)]
pub struct Source {
    #[returns(ref)]
    pub text: String,
    #[returns(ref)]
    pub file_name: PathBuf,
}

/// Parses a source file into a [`File`]. On a syntax error, a diagnostic is
/// accumulated and an empty file is returned, so later phases can still run
/// (and the driver aborts because diagnostics are present).
#[salsa::tracked]
pub fn parse_file<'db>(db: &'db dyn Database, source: Source) -> File<'db> {
    let parser = parser::FileParser::new();
    match parser.parse(db, source, source.text(db)) {
        Ok(file) => file,
        Err(e) => {
            Diagnostic::parser_error(e, source).accumulate(db);
            File::new(db, vec![])
        }
    }
}

/// Unescapes a string literal's contents (JSON-style escapes: `\n`, `\t`,
/// `\\`, `\"`, `\uXXXX`, ...).
///
/// The surrounding quotes are stripped; the input is expected to have been
/// validated by the lexer regex, so errors here mean the regex and this
/// function disagree.
pub fn unescape_json_string(s: &str) -> Result<String, String> {
    // Strip surrounding quotes
    let raw = &s[1..s.len() - 1];

    let mut result = String::new();
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => result.push('"'),
                Some('\\') => result.push('\\'),
                Some('/') => result.push('/'),
                Some('b') => result.push('\u{0008}'),
                Some('f') => result.push('\u{000C}'),
                Some('n') => result.push('\n'),
                Some('r') => result.push('\r'),
                Some('t') => result.push('\t'),
                Some('u') => {
                    // Expect 4 hex digits
                    let code: String = chars.by_ref().take(4).collect();
                    if code.len() == 4 {
                        if let Ok(num) = u16::from_str_radix(&code, 16) {
                            if let Some(ch) = char::from_u32(num as u32) {
                                result.push(ch);
                            } else {
                                return Err(format!("Invalid unicode escape: {}", code));
                            }
                        } else {
                            return Err(format!("Bad hex in unicode escape: {}", code));
                        }
                    } else {
                        return Err("Incomplete unicode escape".into());
                    }
                }
                Some(other) => return Err(format!("Invalid escape: \\{}", other)),
                None => return Err("Incomplete escape".into()),
            }
        } else {
            result.push(c);
        }
    }

    Ok(result)
}

/// Parses a character literal (`'x'`, `'\n'`, `'\xNN'`, ...) into its byte
/// value. Characters outside the ASCII range are rejected: the language
/// represents characters as single bytes.
pub fn parse_char_literal(s: &str) -> Result<u8, String> {
    // Expect format: `'x'` or `'\xNN'` or `'\n'`
    if !s.starts_with('\'') || !s.ends_with('\'') {
        return Err("invalid char literal".into());
    }

    let inner = &s[1..s.len() - 1];
    let bytes = inner.as_bytes();

    // Case 1: normal one-character literal: `'a'`
    if bytes.len() == 1 {
        return Ok(bytes[0]);
    }

    // Case 2: escaped literal: starts with '\'
    if bytes.len() >= 2 && bytes[0] == b'\\' {
        match bytes[1] {
            b'a' => return Ok(0x07),
            b'b' => return Ok(0x08),
            b'f' => return Ok(0x0C),
            b'n' => return Ok(0x0A),
            b'r' => return Ok(0x0D),
            b't' => return Ok(0x09),
            b'v' => return Ok(0x0B),
            b'\\' => return Ok(b'\\'),
            b'\'' => return Ok(b'\''),
            b'"' => return Ok(b'"'),
            b'?' => return Ok(b'?'),
            b'x' => {
                // \xNN (1–2 hex digits)
                let hex = &inner[2..];
                if hex.is_empty() || hex.len() > 2 {
                    return Err("invalid hex escape".into());
                }
                return u8::from_str_radix(hex, 16).map_err(|_| "invalid hex digits".to_string());
            }
            _ => return Err("unknown escape".into()),
        }
    }

    Err("invalid char literal format".into())
}

/// Parses an integer literal in decimal, `0x...`, `0b...`, or `0o...` form,
/// allowing `_` digit separators.
pub fn parse_int(s: &str) -> Result<u64, std::num::ParseIntError> {
    let s = s.replace('_', "");
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
        u64::from_str_radix(bin, 2)
    } else if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
        u64::from_str_radix(oct, 8)
    } else {
        s.parse::<u64>()
    }
}
