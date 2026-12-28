//! Pure-Rust `mhchem`-compatible `\ce{...}` chemical formula and reaction preprocessor.
//!
//! Translates LaTeX `mhchem` expressions (`\ce{...}` blocks appearing either inside or
//! outside `$...$` math spans) into clean Unicode / Plotato mathtext with upright
//! element symbols, subscripted stoichiometry, superscripted charges and isotopes,
//! chemical bonds, phase states, hydrate/adduct dot operators (`⋅`, U+22C5), and
//! reaction arrows (`→`, `←`, `⇌`, `↔`, including annotated arrows such as
//! `->[cat][\Delta]`).

mod commands;
mod parser;
mod scripts;
#[cfg(test)]
mod tests;

use parser::ChemParser;
pub(crate) use scripts::{to_subscript_char, to_superscript_char};
/// Expand every balanced `\ce{...}` block in `input` (whether inside or outside
/// `$...$` / `$$...$$` math spans) into clean Unicode / Plotato mathtext.
///
/// - Strings without `\ce` take a fast path and return unchanged.
/// - `\ce` must not be followed by an ASCII alphabetic character (so `\center`,
///   `\cell`, `\cdot`, etc. are left untouched).
/// - Nested braces inside `\ce{...}` (e.g. `\ce{Fe^{3+}}`, `\ce{^{235}_{92}U}`,
///   `\ce{A ->[\text{heat}] B}`) and escaped braces `\{` / `\}` are balanced safely.
/// - Malformed or unclosed `\ce{...` sequences are preserved literally without panicking.
pub fn expand_mhchem_in_text(input: &str) -> String {
    if !input.contains("\\ce") {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    expand_segment(input, OutputContext::OutsideMath, &mut out);
    out
}

/// Format the inner expression of a `\ce{...}` chemical formula or reaction into
/// clean Unicode text.
///
/// Supports:
/// - Stoichiometric subscripts: `H2O` -> `H₂O`, `Ca(OH)2` -> `Ca(OH)₂`,
///   `Fe2(SO4)3` -> `Fe₂(SO₄)₃`
/// - Leading stoichiometric coefficients: `2 H2 + O2 -> 2 H2O` -> `2 H₂ + O₂ → 2 H₂O`,
///   `1/2 O2` -> `1/2 O₂`, `0.5 H2O` -> `0.5 H₂O`
/// - Charges: `Fe^3+`, `Fe^{3+}`, `SO4^2-`, `SO4^{2-}`, `NH4+`, `OH-`, `H+`, `e-`
/// - Isotopes and nuclear notation: `^14C`, `^{235}_{92}U`, `^2H`, `^{0}_{-1}e`
/// - Reaction arrows: `->` (`→`), `<-` (`←`), `<=>` (`⇌`), `<->` (`↔`), and
///   annotated arrows such as `->[cat][\Delta]` (`→[cat / Δ]`)
/// - Hydrates and adducts using U+22C5 dot operator (`⋅`): `CuSO4 * 5 H2O`, `CuSO4.5H2O`
/// - Chemical bonds: single `-`, double `=`, triple `#` (`≡`), and `\bond{...}`
/// - Phase states kept upright: `(aq)`, `(s)`, `(l)`, `(g)`, `(cr)`, `(ads)`, `(sol)`
pub fn format_chem_formula(expr: &str) -> String {
    format_chem_formula_impl(expr, OutputContext::OutsideMath)
}

/// Format the inner expression of a `\ce{...}` block for embedding inside a `$...$`
/// mathtext span (preserving `^{...}` / `_{...}` for positioned script runs and escaping
/// literal TeX metacharacters `\$`, `\{`, `\}`, `\_`, `\^`).
pub(crate) fn format_chem_for_math(expr: &str) -> String {
    format_chem_formula_impl(expr, OutputContext::InMath)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputContext {
    /// Outside `$...$` math mode: plain Unicode / readable fallbacks, no TeX escaping.
    OutsideMath,
    /// Inside `$...$` math mode: `^{...}`/`_{...}` for non-Unicode scripts and TeX-escaped
    /// literal metacharacters (`\$`, `\{`, `\}`, `\_`, `\^`).
    InMath,
    /// Inside `\text{...}` within `$...$`: `mathtext::parse_raw_braced` does not parse
    /// `^{...}`/`_{...}`, so use readable script fallbacks while escaping `\$`, `\{`, `\}`.
    InMathText,
}

#[inline]
fn push_escaped_literal_char(out: &mut String, ch: char, ctx: OutputContext) {
    match ctx {
        OutputContext::OutsideMath => out.push(ch),
        OutputContext::InMath => {
            if matches!(ch, '$' | '{' | '}' | '_' | '^') {
                out.push('\\');
            }
            out.push(ch);
        }
        OutputContext::InMathText => {
            if matches!(ch, '$' | '{' | '}') {
                out.push('\\');
            }
            out.push(ch);
        }
    }
}

fn expand_segment(src: &str, ctx: OutputContext, out: &mut String) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        // Escaped sequences outside/inside math (`\\`, `\$`, etc.)
        if bytes[i] == b'\\' {
            // Check for `\ce` followed by optional whitespace and `{`.
            if let Some((inner, next_idx)) = try_consume_ce(src, i) {
                out.push_str(&format_chem_formula_impl(inner, ctx));
                i = next_idx;
                continue;
            }

            // Inside `$...$`, `\text{...}` / `\textrm{...}` / `\textbf{...}` / `\textit{...}`
            // is parsed raw by `mathtext`, so `\ce{...}` inside it must expand in `InMathText`
            // context rather than emitting raw `^{...}`/`_{...}`.
            if ctx == OutputContext::InMath
                && let Some((prefix, inner, next_idx)) = try_consume_text_wrapper(src, i)
            {
                out.push_str(prefix);
                expand_segment(inner, OutputContext::InMathText, out);
                out.push('}');
                i = next_idx;
                continue;
            }

            // Preserve escaped character pairs (`\\`, `\$`, `\{`, `\}`) as-is so `\\ce{...}`
            // is not mistaken for `\ce{...}` and `\$` does not toggle math mode.
            out.push('\\');
            i += 1;
            if i < len
                && let Some(next_ch) = src[i..].chars().next()
                && !next_ch.is_ascii_alphabetic()
            {
                out.push(next_ch);
                i += next_ch.len_utf8();
            }
            continue;
        }

        // When outside math, detect matched `$$...$$` and `$...$` spans so `\ce{...}`
        // inside math knows `ctx == OutputContext::InMath` without breaking `$` delimiters.
        if ctx == OutputContext::OutsideMath && bytes[i] == b'$' {
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_offset) = find_closing_double_dollar(&src[i + 2..])
            {
                let math_inner = &src[i + 2..i + 2 + end_offset];
                out.push_str("$$");
                expand_segment(math_inner, OutputContext::InMath, out);
                out.push_str("$$");
                i = i + 2 + end_offset + 2;
                continue;
            }

            if let Some(end_offset) = find_closing_dollar(&src[i + 1..]) {
                let math_inner = &src[i + 1..i + 1 + end_offset];
                out.push('$');
                expand_segment(math_inner, OutputContext::InMath, out);
                out.push('$');
                i = i + 1 + end_offset + 1;
                continue;
            }

            out.push('$');
            i += 1;
            continue;
        }

        let Some(ch) = src[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
}

/// If `src[start..]` begins with `\text{...}`, `\textrm{...}`, `\textbf{...}`, or
/// `\textit{...}` (with optional whitespace before `{` and balanced braces), returns
/// `Some((prefix_including_open_brace, inner, byte_index_after_closing_brace))`.
fn try_consume_text_wrapper(src: &str, start: usize) -> Option<(&str, &str, usize)> {
    let rest = src.get(start..)?;
    let after_bs = rest.strip_prefix('\\')?;
    let cmd_len = after_bs
        .bytes()
        .take_while(|b| b.is_ascii_alphabetic())
        .count();
    let cmd = &after_bs[..cmd_len];
    if !matches!(cmd, "text" | "textrm" | "textbf" | "textit") {
        return None;
    }

    let mut offset = 1 + cmd_len;
    while let Some(ch) = rest[offset..].chars().next() {
        if ch.is_whitespace() {
            offset += ch.len_utf8();
        } else {
            break;
        }
    }

    if !rest[offset..].starts_with('{') {
        return None;
    }

    let inner_start = offset + 1;
    let close_rel = find_matching_brace(&rest[inner_start..])?;
    let prefix = &rest[..inner_start];
    let inner = &rest[inner_start..inner_start + close_rel];
    let end_abs = start + inner_start + close_rel + 1;
    Some((prefix, inner, end_abs))
}

/// If `src[start..]` begins with `\ce{...}` (with optional whitespace before `{` and
/// balanced braces), returns `Some((inner, byte_index_after_closing_brace))`.
pub(crate) fn try_consume_ce(src: &str, start: usize) -> Option<(&str, usize)> {
    let rest = src.get(start..)?;
    let after_ce = rest.strip_prefix("\\ce")?;

    // Ensure `\ce` is not a prefix of a longer TeX command (e.g. `\center`, `\cdot`).
    if after_ce
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
    {
        return None;
    }

    let mut offset = 3; // length of `\ce`
    while let Some(ch) = rest[offset..].chars().next() {
        if ch.is_whitespace() {
            offset += ch.len_utf8();
        } else {
            break;
        }
    }

    if !rest[offset..].starts_with('{') {
        return None;
    }

    let inner_start = offset + 1;
    let close_rel = find_matching_brace(&rest[inner_start..])?;
    let inner = &rest[inner_start..inner_start + close_rel];
    let end_abs = start + inner_start + close_rel + 1;
    Some((inner, end_abs))
}

/// Find the byte offset of the `}` matching an already-opened `{`, respecting nested
/// braces and backslash-escaped `\{` / `\}` / `\\`.
fn find_matching_brace(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut depth = 1usize;

    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len()
                && let Some(next_ch) = s[i + 1..].chars().next()
            {
                i += 1 + next_ch.len_utf8();
                continue;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'{' => {
                depth += 1;
                i += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            _ => {
                let ch = s[i..].chars().next()?;
                i += ch.len_utf8();
            }
        }
    }
    None
}

/// Find the byte offset of the `]` matching an already-opened `[`, respecting nested
/// `[...]`, `{...}`, and backslash escapes.
fn find_matching_bracket(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    let mut bracket_depth = 1usize;
    let mut brace_depth = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len()
                && let Some(next_ch) = s[i + 1..].chars().next()
            {
                i += 1 + next_ch.len_utf8();
                continue;
            }
            i += 1;
            continue;
        }
        match bytes[i] {
            b'{' => {
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
            }
            b'[' if brace_depth == 0 => {
                bracket_depth += 1;
                i += 1;
            }
            b']' if brace_depth == 0 => {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    return Some(i);
                }
                i += 1;
            }
            _ => {
                let ch = s[i..].chars().next()?;
                i += ch.len_utf8();
            }
        }
    }
    None
}

/// Find the byte offset of the next unescaped `$` in `s`.
fn find_closing_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len()
                && let Some(next_ch) = s[i + 1..].chars().next()
            {
                i += 1 + next_ch.len_utf8();
                continue;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'$' {
            return Some(i);
        }
        let ch = s[i..].chars().next()?;
        i += ch.len_utf8();
    }
    None
}

/// Find the byte offset of the next unescaped `$$` in `s`.
fn find_closing_double_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len()
                && let Some(next_ch) = s[i + 1..].chars().next()
            {
                i += 1 + next_ch.len_utf8();
                continue;
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'$' {
            return Some(i);
        }
        let ch = s[i..].chars().next()?;
        i += ch.len_utf8();
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PrevToken {
    /// Start of formula or immediately after an operator, arrow, adduct dot, comma,
    /// semicolon, or opening delimiter.
    Start,
    /// Preceded by whitespace.
    Space,
    /// Preceded by a normal (stoichiometric coefficient) digit, e.g. `2` in `2 H2O` or `0` in `0.5`.
    CoeffDigit,
    /// Preceded by an element/formula letter, implicit subscript digit, or closing `)` / `]`.
    Species,
    /// Preceded by an explicit subscript (`_...`), which may still be followed by a trailing charge.
    Subscript,
    /// Preceded by a superscript/charge (`^...`, trailing `+`/`-`) or phase state.
    SuperscriptOrPhase,
    /// Preceded by a chemical bond (`-`, `=`, `#`) or slash (`/`).
    BondOrSlash,
}

fn format_chem_formula_impl(expr: &str, ctx: OutputContext) -> String {
    format_chem_formula_with_prev(expr, ctx).0
}

fn format_chem_formula_with_prev(expr: &str, ctx: OutputContext) -> (String, PrevToken) {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return (String::new(), PrevToken::Start);
    }
    let mut parser = ChemParser {
        src: trimmed,
        pos: 0,
        ctx,
        prev: PrevToken::Start,
    };
    let mut out = String::with_capacity(trimmed.len() + 8);
    parser.parse_into(&mut out, false);
    (out.trim_end().to_string(), parser.prev)
}
