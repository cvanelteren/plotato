//! LaTeX-to-Typst 0.15 markup & scientific math translator.

mod chem;
mod environments;
mod parser;
mod symbols;
#[cfg(test)]
mod tests;

use chem::{translate_chem_to_typst_math, try_consume_ce_outside_math};
use parser::translate_math_span;

/// Escape arbitrary text as true verbatim Typst content with zero math parsing or smart typography.
///
/// Emits Typst literal string expressions (`#("...")`) per line joined with ` \ ` so that
/// Typst markup characters (`$`, `#`, `*`, `_`, `[`, `]`, `\`, `@`, `<`, `>`, `` ` ``, `~`,
/// `//`, `/*`, leading `=`/`-`/`+`/`/`) AND Typst smart punctuation (`"..."`, `'...'`, `--`,
/// `---`, `...`) render 100% verbatim in Typst 0.15.
pub fn escape_typst_plain(input: &str) -> String {
    let clean = input.replace('\r', "");
    if clean.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(clean.len() + 16);
    for (idx, line) in clean.split('\n').enumerate() {
        if idx > 0 {
            out.push_str(r" \ ");
        }
        if !line.is_empty() {
            out.push_str("#(\"");
            for ch in line.chars() {
                match ch {
                    '\\' => out.push_str(r"\\"),
                    '"' => out.push_str(r#"\""#),
                    _ => out.push(ch),
                }
            }
            out.push_str("\")");
        }
    }
    out
}

/// Convert arbitrary text with optional `$...$` / `$$...$$` scientific LaTeX math
/// into valid Typst 0.15 markup content.
///
/// - Outside math spans: escapes Typst markup special characters (`#`, `$`, `@`, `<`,
///   `>`, `[`, `]`, `\`, `*`, `_`, `` ` ``, `~`, and `//`/`/*`) safely so arbitrary user
///   text never causes a Typst syntax error. Handles escaped `\$` as literal `\$` and
///   `\ce{...}` mhchem chemical formulas.
/// - Inside `$...$` and `$$...$$`: translates scientific LaTeX math (fractions, roots,
///   integrals, sums, Greek letters, operators, accents, font wrappers, grouping braces
///   in exponents/subscripts, `\ce{...}` chemistry, and auto-sized delimiters) into valid
///   Typst 0.15 math syntax.
pub fn latex_to_typst_content(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut at_line_start = true;

    while i < len {
        if bytes[i] == b'\\' {
            at_line_start = false;
            if let Some((chem_inner, next_i)) = try_consume_ce_outside_math(input, i) {
                let translated = translate_chem_to_typst_math(chem_inner);
                let trimmed = translated.trim();
                if !trimmed.is_empty() {
                    out.push('$');
                    out.push_str(trimmed);
                    out.push('$');
                }
                i = next_i;
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'$' {
                out.push_str(r"\$");
                i += 2;
            } else {
                out.push_str(r"\\");
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'$' {
            at_line_start = false;
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_offset) = find_closing_double_dollar(&input[i + 2..])
            {
                let inner = &input[i + 2..i + 2 + end_offset];
                let translated = translate_math_span(inner);
                let trimmed = translated.trim();
                if !trimmed.is_empty() {
                    out.push_str("$display(");
                    out.push_str(trimmed);
                    out.push_str(")$");
                }
                i = i + 2 + end_offset + 2;
                continue;
            }

            if let Some(end_offset) = find_closing_dollar(&input[i + 1..]) {
                let inner = &input[i + 1..i + 1 + end_offset];
                let translated = translate_math_span(inner);
                let trimmed = translated.trim();
                if !trimmed.is_empty() {
                    out.push('$');
                    out.push_str(trimmed);
                    out.push('$');
                }
                i = i + 1 + end_offset + 1;
                continue;
            }

            // Unmatched `$`: escape literally.
            out.push_str(r"\$");
            i += 1;
            continue;
        }

        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        match ch {
            ' ' | '\t' => {
                out.push(ch);
            }
            '\n' => {
                out.push_str(r" \ ");
                at_line_start = true;
            }
            '\r' => {}
            '=' | '-' | '+' | '/' if at_line_start => {
                out.push('\\');
                out.push(ch);
                at_line_start = false;
            }
            '#' | '@' | '<' | '>' | '[' | ']' | '*' | '_' | '`' | '~' => {
                out.push('\\');
                out.push(ch);
                at_line_start = false;
            }
            '/' if i + 1 < len && (bytes[i + 1] == b'/' || bytes[i + 1] == b'*') => {
                out.push_str(r"\/");
                at_line_start = false;
            }
            _ => {
                out.push(ch);
                at_line_start = false;
            }
        }
        i += ch.len_utf8();
    }

    out
}

fn find_closing_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if let Some(next_ch) = s[i + 1..].chars().next() {
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'$' {
            return Some(i);
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        i += ch.len_utf8();
    }
    None
}

fn find_closing_double_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if let Some(next_ch) = s[i + 1..].chars().next() {
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'$' {
            return Some(i);
        }
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        i += ch.len_utf8();
    }
    None
}
