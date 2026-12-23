//! Native scientific TeX/mathtext formatting to Unicode and positioned spans.
//!
//! Converts `$...$` math spans (Greek letters, accents, operators, relations,
//! superscripts, subscripts, and text wrappers) and `\ce{...}` `mhchem` chemical
//! formulas/reactions into crisp Unicode runs and positioned sub/superscript
//! spans that render identically across SVG, PDF, and GPU backends without
//! requiring a TeX engine.

mod parser;
mod symbols;

pub(crate) use parser::format_math_span;
use parser::parse_math_span_runs;
pub(crate) use symbols::{
    apply_combining_accent, is_math_italic_char, is_upright_math_function, lookup_accent_mark,
    lookup_latex_symbol, to_blackboard_bold, to_calligraphic,
};
pub use symbols::{
    command_terminating_space_len, is_combining_mark, is_math_alphanumeric_char,
    is_math_symbol_fallback_char,
};

/// Visual run style produced by [`parse_mathtext_runs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathRunStyle {
    Normal,
    Superscript,
    Subscript,
}

/// A styled text run produced by [`parse_mathtext_runs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathRun {
    pub text: String,
    pub style: MathRunStyle,
    pub italic: bool,
    /// `true` when this run originated inside a `$...$` / `$$...$$` math span or `\ce{...}`
    /// chemical formula (so its `italic` flag is explicit and must NOT be overridden by an outer
    /// prose `fontstyle="italic"`).
    pub in_math: bool,
}

impl MathRun {
    /// Resolve whether this run renders italic given the outer text element's `base_italic`.
    #[inline]
    pub fn effective_italic(&self, base_italic: bool) -> bool {
        if self.in_math {
            self.italic
        } else {
            base_italic || self.italic
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathItalicMode {
    MathAuto,
    Upright,
    ForceItalic,
}

impl MathItalicMode {
    #[inline]
    fn char_is_italic(self, ch: char) -> bool {
        match self {
            Self::MathAuto => is_math_italic_char(ch),
            Self::Upright => false,
            Self::ForceItalic => true,
        }
    }
}

fn push_run(runs: &mut Vec<MathRun>, style: MathRunStyle, italic: bool, in_math: bool, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = runs.last_mut()
        && last.style == style
        && last.italic == italic
        && last.in_math == in_math
    {
        last.text.push_str(text);
        return;
    }
    runs.push(MathRun {
        text: text.to_string(),
        style,
        italic,
        in_math,
    });
}

fn push_run_char(
    runs: &mut Vec<MathRun>,
    style: MathRunStyle,
    italic: bool,
    in_math: bool,
    ch: char,
) {
    if let Some(last) = runs.last_mut()
        && last.style == style
        && last.italic == italic
        && last.in_math == in_math
    {
        last.text.push(ch);
        return;
    }
    let mut s = String::with_capacity(ch.len_utf8());
    s.push(ch);
    runs.push(MathRun {
        text: s,
        style,
        italic,
        in_math,
    });
}

fn push_run_str_with_mode(
    runs: &mut Vec<MathRun>,
    style: MathRunStyle,
    mode: MathItalicMode,
    text: &str,
) {
    for ch in text.chars() {
        push_run_char(runs, style, mode.char_is_italic(ch), true, ch);
    }
}

fn runs_end_with_space(runs: &[MathRun]) -> bool {
    runs.last().is_some_and(|r| r.text.ends_with(' '))
}

/// Parse scientific TeX `$...$` math expressions and `\ce{...}` chemical formulas into positioned runs.
///
/// - Plain text without `$` or `\` takes a zero-inspection fast path.
/// - `\ce{...}` blocks are parsed natively via [`crate::mhchem`] both outside and inside
///   `$...$` math spans (zero overhead when `\ce` is absent).
/// - Inside `$...$` / `$$...$$`, ASCII Latin letters and lowercase Greek letters render italic
///   by default (matching TeX/Matplotlib), while digits, operators, uppercase Greek, standard
///   upright math functions (`\sin`, `\cos`, ...), `\mathrm`/`\text`/`\mathbf`/`\mathsf`/
///   `\mathtt`/`\mathbb`/`\mathcal`, and `\ce{...}` remain upright.
/// - Subscripts/superscripts representable purely in Unicode (`x^2`, `t_0`, `10^{-3}`)
///   remain in [`MathRunStyle::Normal`] for clean SVG/PDF output.
/// - Subscripts/superscripts containing characters without Unicode sub/sup codepoints
///   (`x_{\mathrm{crit}}`, `r_{\mathrm{switch}}`, `x^*`, `h_\pm`, `t_{2.4}`) are emitted
///   as [`MathRunStyle::Subscript`] / [`MathRunStyle::Superscript`] spans so renderers
///   draw them at reduced size with proper vertical offset rather than literal `_(...)`.
pub fn parse_mathtext_runs(input: &str) -> Vec<MathRun> {
    if !input.contains('$') && !input.contains('\\') {
        if input.is_empty() {
            return Vec::new();
        }
        return vec![MathRun {
            text: input.to_string(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: false,
        }];
    }

    let mut runs: Vec<MathRun> = Vec::new();
    let mut i = 0;
    let bytes = input.as_bytes();
    let len = bytes.len();

    while i < len {
        if bytes[i] == b'\\' {
            if let Some((inner, next_idx)) = crate::mhchem::try_consume_ce(input, i) {
                let formatted = crate::mhchem::format_chem_formula(inner);
                push_run(&mut runs, MathRunStyle::Normal, false, true, &formatted);
                i = next_idx;
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'$' {
                push_run_char(&mut runs, MathRunStyle::Normal, false, false, '$');
                i += 2;
            } else if i + 1 < len && bytes[i + 1] == b'\\' {
                push_run(&mut runs, MathRunStyle::Normal, false, false, "\\\\");
                i += 2;
            } else {
                push_run_char(&mut runs, MathRunStyle::Normal, false, false, '\\');
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'$' {
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_offset) = find_closing_double_dollar(&input[i + 2..])
            {
                let math_inner = &input[i + 2..i + 2 + end_offset];
                parse_math_span_runs(math_inner, &mut runs);
                i = i + 2 + end_offset + 2;
                continue;
            }

            if let Some(end_offset) = find_closing_dollar(&input[i + 1..]) {
                let math_inner = &input[i + 1..i + 1 + end_offset];
                parse_math_span_runs(math_inner, &mut runs);
                i = i + 1 + end_offset + 1;
                continue;
            }

            push_run_char(&mut runs, MathRunStyle::Normal, false, false, '$');
            i += 1;
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        push_run_char(&mut runs, MathRunStyle::Normal, false, false, ch);
        i += ch.len_utf8();
    }

    runs
}

/// Parse `input` into lines of positioned [`MathRun`]s (split on `\n`, stripping `\r`).
pub fn parse_mathtext_lines(input: &str) -> Vec<Vec<MathRun>> {
    if input.is_empty() {
        return Vec::new();
    }
    let runs = parse_mathtext_runs(input);
    let mut lines: Vec<Vec<MathRun>> = vec![Vec::new()];
    for run in runs {
        if !run.text.contains('\n') {
            let trimmed = run.text.trim_end_matches('\r');
            if !trimmed.is_empty() {
                push_run(
                    lines.last_mut().unwrap(),
                    run.style,
                    run.italic,
                    run.in_math,
                    trimmed,
                );
            }
            continue;
        }
        let mut parts = run.text.split('\n');
        if let Some(first) = parts.next() {
            let clean = first.trim_end_matches('\r');
            if !clean.is_empty() {
                push_run(
                    lines.last_mut().unwrap(),
                    run.style,
                    run.italic,
                    run.in_math,
                    clean,
                );
            }
        }
        for part in parts {
            lines.push(Vec::new());
            let clean = part.trim_end_matches('\r');
            if !clean.is_empty() {
                push_run(
                    lines.last_mut().unwrap(),
                    run.style,
                    run.italic,
                    run.in_math,
                    clean,
                );
            }
        }
    }
    lines
}

/// Convert scientific TeX `$...$` math expressions and `\ce{...}` chemical formulas
/// in `input` to Unicode text.
///
/// - Plain text without `$` or `\` takes a zero-inspection fast path and returns unchanged.
/// - `\ce{...}` blocks are parsed natively via [`crate::mhchem`] both outside and inside
///   `$...$` math spans (zero overhead when `\ce` is absent).
/// - Text outside `$...$` spans is preserved verbatim (except `\$`, which becomes literal `$`).
/// - Inside `$...$`, common Greek letters, math operators/relations, `\text{...}` /
///   `\mathrm{...}` / `\mathbf{...}`, superscripts (`^x`, `^{...}`), and subscripts
///   (`_x`, `_{...}`) are converted to Unicode glyphs when representable, with readable
///   fallbacks otherwise.
pub fn format_mathtext(input: &str) -> String {
    if !input.contains('$') && !input.contains('\\') {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let bytes = input.as_bytes();
    let len = bytes.len();

    while i < len {
        if bytes[i] == b'\\' {
            if let Some((inner, next_idx)) = crate::mhchem::try_consume_ce(input, i) {
                out.push_str(&crate::mhchem::format_chem_formula(inner));
                i = next_idx;
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'$' {
                out.push('$');
                i += 2;
            } else if i + 1 < len && bytes[i + 1] == b'\\' {
                out.push_str("\\\\");
                i += 2;
            } else {
                out.push('\\');
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'$' {
            // Handle display math `$$...$$` if there is a matching closing `$$`.
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_offset) = find_closing_double_dollar(&input[i + 2..])
            {
                let math_inner = &input[i + 2..i + 2 + end_offset];
                out.push_str(&format_math_span(math_inner));
                i = i + 2 + end_offset + 2;
                continue;
            }

            if let Some(end_offset) = find_closing_dollar(&input[i + 1..]) {
                let math_inner = &input[i + 1..i + 1 + end_offset];
                out.push_str(&format_math_span(math_inner));
                i = i + 1 + end_offset + 1;
                continue;
            }

            // Unmatched `$`: emit literally.
            out.push('$');
            i += 1;
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Find the byte offset of the next unescaped `$` in `s`.
pub(crate) fn find_closing_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            // Skip escaped character (handles `\$` and `\\` safely).
            if i + 1 < bytes.len() {
                let next_ch = s[i + 1..].chars().next().unwrap();
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'$' {
            return Some(i);
        }
        let ch = s[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    None
}

/// Find the byte offset of the next unescaped `$$` in `s`.
pub(crate) fn find_closing_double_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if i + 1 < bytes.len() {
                let next_ch = s[i + 1..].chars().next().unwrap();
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'$' && i + 1 < bytes.len() && bytes[i + 1] == b'$' {
            return Some(i);
        }
        let ch = s[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    None
}

#[cfg(test)]
mod tests;
