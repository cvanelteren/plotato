//! Pure-Rust `mhchem`-compatible `\ce{...}` chemical formula and reaction preprocessor.
//!
//! Translates LaTeX `mhchem` expressions (`\ce{...}` blocks appearing either inside or
//! outside `$...$` math spans) into clean Unicode / Plotato mathtext with upright
//! element symbols, subscripted stoichiometry, superscripted charges and isotopes,
//! chemical bonds, phase states, hydrate/adduct dot operators (`⋅`, U+22C5), and
//! reaction arrows (`→`, `←`, `⇌`, `↔`, including annotated arrows such as
//! `->[cat][\Delta]`).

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

struct ChemParser<'a> {
    src: &'a str,
    pos: usize,
    ctx: OutputContext,
    prev: PrevToken,
}

impl<'a> ChemParser<'a> {
    #[inline]
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    #[inline]
    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    #[inline]
    fn next_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.peek_char() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn parse_into(&mut self, out: &mut String, stop_at_brace: bool) {
        while let Some(ch) = self.peek_char() {
            if ch == '}' {
                if stop_at_brace {
                    self.next_char();
                    break;
                }
                self.next_char();
                continue;
            }

            // Whitespace (collapse runs to a single space)
            if ch.is_whitespace() {
                self.skip_whitespace();
                if !out.is_empty() && !out.ends_with(' ') && self.peek_char().is_some() {
                    out.push(' ');
                }
                self.prev = PrevToken::Space;
                continue;
            }

            // Reaction arrows — check longest tokens first.
            // Special case: `OH-->H2O` or `O_2-->H2O` (species/subscript immediately
            // followed by `-->`): emit the first `-` as a trailing negative charge `⁻`,
            // leaving `->` as the arrow.
            if matches!(self.prev, PrevToken::Species | PrevToken::Subscript)
                && self.rest().starts_with("-->")
            {
                self.pos += 1;
                out.push('⁻');
                self.prev = PrevToken::SuperscriptOrPhase;
                continue;
            }
            if let Some((arrow_glyph, arrow_len)) = match_reaction_arrow(self.rest()) {
                self.pos += arrow_len;
                self.emit_reaction_arrow(out, arrow_glyph);
                continue;
            }

            // Embedded `$...$` math span inside `\ce{...}`
            if ch == '$' {
                if let Some(end_offset) = find_closing_dollar(&self.src[self.pos + 1..]) {
                    let math_inner = &self.src[self.pos + 1..self.pos + 1 + end_offset];
                    self.pos += 1 + end_offset + 1;
                    let formatted = format_inline_math_fragment(math_inner, self.ctx);
                    if !formatted.is_empty() {
                        out.push_str(&formatted);
                        self.prev = PrevToken::Species;
                    }
                } else {
                    self.next_char();
                    push_escaped_literal_char(out, '$', self.ctx);
                    self.prev = PrevToken::Start;
                }
                continue;
            }

            // Backslash LaTeX commands inside `\ce{...}`
            if ch == '\\' {
                self.parse_latex_command(out);
                continue;
            }

            // Explicit superscript `^` or subscript `_`
            if ch == '^' || ch == '_' {
                let is_sup = ch == '^';
                self.next_char();
                let arg = self.parse_script_arg(is_sup);
                if arg.is_empty() {
                    if self.pos == self.src.len() {
                        push_escaped_literal_char(out, ch, self.ctx);
                    }
                } else if is_sup {
                    push_superscript(out, &arg, self.ctx);
                    self.prev = PrevToken::SuperscriptOrPhase;
                } else {
                    push_subscript(out, &arg, self.ctx);
                    self.prev = PrevToken::Subscript;
                }
                continue;
            }

            // Braced sub-group `{...}`: reset adjacency on entry so isolated literal
            // operators like `O{-}H` or `A{+}B` are not misparsed as trailing ion charges.
            if ch == '{' {
                self.next_char();
                self.prev = PrevToken::Start;
                self.parse_into(out, true);
                continue;
            }

            // Phase states `(aq)`, `(s)`, `(l)`, `(g)`, `(cr)`, `(ads)`, `(sol)`
            if ch == '('
                && let Some(phase) = match_phase_state(self.rest())
            {
                self.pos += phase.len();
                out.push_str(phase);
                self.prev = PrevToken::SuperscriptOrPhase;
                continue;
            }

            // Hydrate / adduct `*` -> U+22C5 dot operator `⋅`
            if ch == '*' {
                self.next_char();
                out.push('⋅');
                self.prev = PrevToken::Start;
                continue;
            }

            // Period `.`: decimal point inside a stoichiometric number (`0.5`),
            // otherwise hydrate / adduct / radical dot operator `⋅` (U+22C5).
            if ch == '.' {
                let next_is_digit = self
                    .rest()
                    .get(1..)
                    .and_then(|s| s.chars().next())
                    .is_some_and(|c| c.is_ascii_digit());
                self.next_char();
                if self.prev == PrevToken::CoeffDigit && next_is_digit {
                    out.push('.');
                    self.prev = PrevToken::CoeffDigit;
                } else {
                    out.push('⋅');
                    self.prev = PrevToken::Start;
                }
                continue;
            }

            // Triple bond `#` -> `≡`
            if ch == '#' {
                self.next_char();
                out.push('≡');
                self.prev = PrevToken::BondOrSlash;
                continue;
            }

            // Double bond `=` or single bond/slash `/`
            if ch == '=' || ch == '/' {
                self.next_char();
                out.push(ch);
                self.prev = PrevToken::BondOrSlash;
                continue;
            }

            // `+` and `-`: distinguish trailing ion charges from reaction `+` and bonds `-`
            if ch == '+' || ch == '-' {
                if matches!(self.prev, PrevToken::Species | PrevToken::Subscript) {
                    let after_signs = self.rest().trim_start_matches(ch);
                    let sign_count = self.rest().len() - after_signs.len();

                    // Trailing charge at end of species (e.g. `H+`, `OH-`, `NH4+`, `NH_4+`,
                    // `e-`, `H+(aq)`, `[Ag(NH3)2]+`, `Ca++`) or zwitterion `+` before `-`
                    // bond (`H3N+-CH2-COO-`, `H3N+-(CH2)2-COO-`).
                    let is_zwitterion_plus = ch == '+'
                        && sign_count == 1
                        && after_signs.starts_with('-')
                        && after_signs
                            .get(1..)
                            .and_then(|s| s.chars().next())
                            .is_some_and(|c| c.is_alphabetic() || matches!(c, '(' | '[' | '{'));

                    if is_zwitterion_plus || is_charge_boundary(after_signs) {
                        self.pos += sign_count;
                        let sup = if ch == '+' { '⁺' } else { '⁻' };
                        for _ in 0..sign_count {
                            out.push(sup);
                        }
                        self.prev = PrevToken::SuperscriptOrPhase;
                        continue;
                    }
                }

                self.next_char();
                out.push(ch);
                self.prev = if ch == '-' {
                    PrevToken::BondOrSlash
                } else {
                    PrevToken::Start
                };
                continue;
            }

            // Digits: implicit subscript after a species atom/group, otherwise normal coefficient
            if ch.is_ascii_digit() {
                let start = self.pos;
                while let Some(d) = self.peek_char() {
                    if d.is_ascii_digit() {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let digits = &self.src[start..self.pos];
                if self.prev == PrevToken::Species {
                    for d in digits.chars() {
                        if let Some(sub) = to_subscript_char(d) {
                            out.push(sub);
                        } else {
                            out.push(d);
                        }
                    }
                    self.prev = PrevToken::Species;
                } else {
                    out.push_str(digits);
                    self.prev = PrevToken::CoeffDigit;
                }
                continue;
            }

            // Grouping delimiters
            if matches!(ch, '(' | '[') {
                self.next_char();
                out.push(ch);
                self.prev = PrevToken::Start;
                continue;
            }
            if matches!(ch, ')' | ']') {
                self.next_char();
                out.push(ch);
                self.prev = PrevToken::Species;
                continue;
            }

            // Punctuation separators
            if matches!(ch, ',' | ';' | ':') {
                self.next_char();
                out.push(ch);
                self.prev = PrevToken::Start;
                continue;
            }

            // Element symbols, text letters, and any other UTF-8 characters
            self.next_char();
            // Never propagate circular/middle dots (`·`, `•`, `●`)
            let mapped = match ch {
                '·' | '•' | '●' => '⋅',
                other => other,
            };
            out.push(mapped);
            self.prev = if mapped.is_alphabetic() {
                PrevToken::Species
            } else {
                PrevToken::Start
            };
        }
    }

    fn emit_reaction_arrow(&mut self, out: &mut String, arrow_glyph: &str) {
        // Ensure clean single-space separation before the arrow when reactants precede it.
        while out.ends_with(' ') {
            out.pop();
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(arrow_glyph);

        // Optional `[above]` and `[below]` annotations immediately following the arrow.
        let above = self.try_parse_arrow_annotation();
        let below = if above.is_some() {
            self.try_parse_arrow_annotation()
        } else {
            None
        };

        let above_clean = above.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let below_clean = below.as_deref().map(str::trim).filter(|s| !s.is_empty());

        match (above_clean, below_clean) {
            (Some(top), Some(bot)) => {
                out.push('[');
                out.push_str(top);
                out.push_str(" / ");
                out.push_str(bot);
                out.push(']');
            }
            (Some(label), None) | (None, Some(label)) => {
                out.push('[');
                out.push_str(label);
                out.push(']');
            }
            (None, None) => {}
        }

        self.skip_whitespace();
        if self.peek_char().is_some() && self.peek_char() != Some('}') {
            out.push(' ');
        }
        self.prev = PrevToken::Start;
    }

    fn try_parse_arrow_annotation(&mut self) -> Option<String> {
        if self.peek_char() != Some('[') {
            return None;
        }
        let close_rel = find_matching_bracket(&self.src[self.pos + 1..])?;
        let raw_inner = &self.src[self.pos + 1..self.pos + 1 + close_rel];
        self.pos += 1 + close_rel + 1;
        Some(format_chem_formula_impl(raw_inner, self.ctx))
    }

    fn parse_script_arg(&mut self, is_sup: bool) -> String {
        self.skip_whitespace();
        match self.peek_char() {
            Some('{') => {
                self.next_char();
                self.parse_braced_script()
            }
            Some('$') => {
                if let Some(end_offset) = find_closing_dollar(&self.src[self.pos + 1..]) {
                    let inner = &self.src[self.pos + 1..self.pos + 1 + end_offset];
                    self.pos += 1 + end_offset + 1;
                    format_inline_math_fragment(inner, self.ctx)
                } else {
                    self.next_char();
                    let mut s = String::new();
                    push_escaped_literal_char(&mut s, '$', self.ctx);
                    s
                }
            }
            Some('\\') => {
                let mut tmp = String::new();
                self.parse_latex_command(&mut tmp);
                tmp
            }
            Some('}') | None => String::new(),
            Some(c) if is_sup => {
                // `mhchem` unbraced superscripts:
                // - `^+3`, `^-2`, `^-1` (sign-first numeric superscript)
                // - `^+`, `^-`, `^++`, `^--`
                // - `^14C`, `^2H`, `^235U`, `Fe^3+`, `SO4^2-`
                // - `M^n+`, `M^n++`, `M^x-`, `O2^*`
                if c == '+' || c == '-' {
                    if self
                        .rest()
                        .get(1..)
                        .and_then(|r| r.chars().next())
                        .is_some_and(|d| d.is_ascii_digit())
                    {
                        let start = self.pos;
                        self.pos += 1;
                        while self.peek_char().is_some_and(|d| d.is_ascii_digit()) {
                            self.pos += 1;
                        }
                        return self.src[start..self.pos].to_string();
                    }
                    let start = self.pos;
                    while self.peek_char() == Some(c) {
                        self.pos += 1;
                    }
                    return self.src[start..self.pos].to_string();
                }
                if c.is_ascii_digit() {
                    let start = self.pos;
                    while self.peek_char().is_some_and(|d| d.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    // Consume trailing charge sign(s) as in `Fe^3+` or `SO4^2-`
                    if let Some(sign @ ('+' | '-')) = self.peek_char() {
                        let after_one = &self.rest()[1..];
                        let after_all = self.rest().trim_start_matches(sign);
                        if is_charge_boundary(after_all) {
                            self.pos += self.rest().len() - after_all.len();
                        } else if is_charge_boundary(after_one) {
                            self.pos += 1;
                        }
                    }
                    return self.src[start..self.pos].to_string();
                }
                self.next_char();
                let mut s = c.to_string();
                // Single lowercase variable charge like `M^n+`, `M^n++`, or `X^x--`
                if c.is_ascii_lowercase()
                    && let Some(sign @ ('+' | '-')) = self.peek_char()
                {
                    let after_one = &self.rest()[1..];
                    let after_all = self.rest().trim_start_matches(sign);
                    if is_charge_boundary(after_all) {
                        let sign_len = self.rest().len() - after_all.len();
                        s.push_str(&self.rest()[..sign_len]);
                        self.pos += sign_len;
                    } else if is_charge_boundary(after_one) {
                        s.push(sign);
                        self.pos += 1;
                    }
                }
                s
            }
            Some(c) => {
                // `mhchem` unbraced subscripts:
                // - `_92U`, `_-1e`, `_+1e`, `_2`, `_n`
                if (c == '-' || c == '+')
                    && self
                        .rest()
                        .get(1..)
                        .and_then(|r| r.chars().next())
                        .is_some_and(|d| d.is_ascii_digit())
                {
                    let start = self.pos;
                    self.pos += 1;
                    while self.peek_char().is_some_and(|d| d.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    return self.src[start..self.pos].to_string();
                }
                if c.is_ascii_digit() {
                    let start = self.pos;
                    while self.peek_char().is_some_and(|d| d.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    return self.src[start..self.pos].to_string();
                }
                self.next_char();
                c.to_string()
            }
        }
    }

    fn parse_braced_script(&mut self) -> String {
        let mut out = String::new();
        let mut depth = 1usize;

        while let Some(ch) = self.peek_char() {
            match ch {
                '{' => {
                    self.next_char();
                    depth += 1;
                }
                '}' => {
                    self.next_char();
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                '^' | '_' => {
                    let is_sup = ch == '^';
                    self.next_char();
                    let arg = self.parse_script_arg(is_sup);
                    if arg.is_empty() {
                        if self.pos == self.src.len() {
                            push_escaped_literal_char(&mut out, ch, self.ctx);
                        }
                    } else if is_sup {
                        push_superscript(&mut out, &arg, self.ctx);
                    } else {
                        push_subscript(&mut out, &arg, self.ctx);
                    }
                }
                '$' => {
                    if let Some(end_offset) = find_closing_dollar(&self.src[self.pos + 1..]) {
                        let inner = &self.src[self.pos + 1..self.pos + 1 + end_offset];
                        self.pos += 1 + end_offset + 1;
                        out.push_str(&format_inline_math_fragment(inner, self.ctx));
                    } else {
                        self.next_char();
                        push_escaped_literal_char(&mut out, '$', self.ctx);
                    }
                }
                '\\' => {
                    self.parse_latex_command(&mut out);
                }
                _ => {
                    self.next_char();
                    let mapped = match ch {
                        '·' | '•' | '●' => '⋅',
                        other => other,
                    };
                    out.push(mapped);
                }
            }
        }
        out
    }

    fn parse_raw_braced_text(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() != Some('{') {
            return self.parse_script_arg(false);
        }
        self.next_char();
        let mut out = String::new();
        let mut depth = 1usize;

        while let Some(ch) = self.next_char() {
            match ch {
                '{' => {
                    depth += 1;
                    push_escaped_literal_char(&mut out, '{', self.ctx);
                }
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    push_escaped_literal_char(&mut out, '}', self.ctx);
                }
                '\\' => {
                    if let Some((inner, next_pos)) = try_consume_ce(self.src, self.pos - 1) {
                        self.pos = next_pos;
                        out.push_str(&format_chem_formula_impl(inner, self.ctx));
                        continue;
                    }
                    match self.peek_char() {
                        Some(esc @ ('$' | '%' | '_' | '{' | '}' | '&' | '#' | '^')) => {
                            self.next_char();
                            push_escaped_literal_char(&mut out, esc, self.ctx);
                        }
                        Some('\\' | ' ' | ',' | ';' | ':') => {
                            self.next_char();
                            out.push(' ');
                        }
                        _ => out.push('\\'),
                    }
                }
                '·' | '•' | '●' => out.push('⋅'),
                _ => push_escaped_literal_char(&mut out, ch, self.ctx),
            }
        }
        out
    }

    fn parse_latex_command(&mut self, out: &mut String) {
        // Consume `\`
        self.next_char();

        let Some(first) = self.peek_char() else {
            out.push('\\');
            return;
        };

        // Single-character control symbols
        if !first.is_ascii_alphabetic() {
            self.next_char();
            match first {
                '$' | '%' | '_' | '{' | '}' | '&' | '#' | '|' | '^' => {
                    push_escaped_literal_char(out, first, self.ctx);
                    self.prev = PrevToken::Start;
                }
                '\\' | ',' | ';' | ':' | ' ' => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    self.prev = PrevToken::Space;
                }
                '!' => {}
                _ => {
                    out.push('\\');
                    out.push(first);
                    self.prev = PrevToken::Start;
                }
            }
            return;
        }

        let start = self.pos;
        while let Some(c) = self.peek_char() {
            if c.is_ascii_alphabetic() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        let cmd = &self.src[start..self.pos];

        // Nested `\ce{...}` inside `\ce{...}` (e.g., arrow annotations `->[\ce{H2O}]`)
        if cmd == "ce" {
            if let Some((inner, next_pos)) = try_consume_ce(self.src, start - 1) {
                self.pos = next_pos;
                let (formatted, end_prev) = format_chem_formula_with_prev(inner, self.ctx);
                if !formatted.is_empty() {
                    out.push_str(&formatted);
                    self.prev = end_prev;
                }
                return;
            }
            out.push_str("\\ce");
            self.prev = PrevToken::Start;
            return;
        }

        // Raw text wrappers: preserve content verbatim without parsing scripts or auto-subscripting
        if matches!(cmd, "text" | "textrm" | "textbf" | "textit") {
            let inner = self.parse_raw_braced_text();
            out.push_str(&inner);
            self.prev = if inner.chars().last().is_some_and(|c| c.is_alphabetic()) {
                PrevToken::Species
            } else {
                PrevToken::Start
            };
            return;
        }

        // Math font wrappers: parse inner scripts and commands without auto-subscripting bare digits
        if matches!(
            cmd,
            "mathrm" | "mathbf" | "mathit" | "mathsf" | "mathtt" | "mathcal" | "operatorname"
        ) {
            let inner = self.parse_braced_or_single_chem();
            out.push_str(&inner);
            self.prev = match inner.chars().last() {
                Some(c) if c.is_alphabetic() => PrevToken::Species,
                Some(c) if is_unicode_subscript_char(c) => PrevToken::Subscript,
                Some(c) if is_unicode_superscript_char(c) => PrevToken::SuperscriptOrPhase,
                _ => PrevToken::Start,
            };
            return;
        }

        // `mhchem` `\bond{...}`
        if cmd == "bond" {
            let kind = self.parse_raw_braced_text();
            let sym = match kind.trim() {
                "-" | "1" => "-",
                "=" | "2" => "=",
                "#" | "3" => "≡",
                "~" => "∼",
                "~-" | "-~" => "≃",
                "..." | "...." => "⋯",
                "->" => "→",
                "<-" => "←",
                other => other,
            };
            out.push_str(sym);
            self.prev = PrevToken::BondOrSlash;
            return;
        }

        // Combining accents (`\bar{\nu}`, `\hat{x}`, `\tilde{\nu}`, `\vec{v}`, ...)
        if let Some(combining) = lookup_accent_mark(cmd) {
            let inner = self.parse_braced_or_single_chem();
            if !inner.is_empty() {
                out.push_str(&apply_combining_accent(&inner, combining));
                self.prev = PrevToken::Species;
            }
            return;
        }

        // Explicit spacing commands
        if matches!(cmd, "quad" | "qquad") {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            self.prev = PrevToken::Space;
            return;
        }

        if let Some(sym) = lookup_latex_symbol(cmd) {
            out.push_str(sym);
            self.prev = if sym.chars().last().is_some_and(|c| c.is_alphabetic()) {
                PrevToken::Species
            } else {
                PrevToken::Start
            };
        } else {
            out.push('\\');
            out.push_str(cmd);
            self.prev = PrevToken::Start;
        }
    }

    fn parse_braced_or_single_chem(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            self.parse_braced_script()
        } else {
            self.parse_script_arg(false)
        }
    }
}

/// Format an inline `$...$` fragment embedded inside `\ce{...}` (e.g.
/// `\ce{->[$\Delta$][h$\nu$]}`, `\ce{$\frac{1}{2}$ O2}`, `\ce{A ->[${x^2}$] B}`).
fn format_inline_math_fragment(math: &str, ctx: OutputContext) -> String {
    let formatted = crate::mathtext::format_math_span(math.trim());
    let mut out = String::with_capacity(formatted.len());
    for ch in formatted.chars() {
        let mapped = match ch {
            '·' | '•' | '●' => '⋅',
            other => other,
        };
        push_escaped_literal_char(&mut out, mapped, ctx);
    }
    out
}

/// Match reaction arrows at the start of `s` (longest match first).
fn match_reaction_arrow(s: &str) -> Option<(&'static str, usize)> {
    if s.starts_with("<=>>") || s.starts_with("<<=>") {
        return Some(("⇌", 4));
    }
    if s.starts_with("<=>") {
        return Some(("⇌", 3));
    }
    if s.starts_with("<->") {
        return Some(("↔", 3));
    }
    if s.starts_with("->") {
        return Some(("→", 2));
    }
    if s.starts_with("<-") {
        return Some(("←", 2));
    }
    None
}

/// Match standard lowercase chemical phase states at the start of `s`.
fn match_phase_state(s: &str) -> Option<&'static str> {
    const PHASES: [&str; 7] = ["(aq)", "(s)", "(l)", "(g)", "(cr)", "(ads)", "(sol)"];
    PHASES.into_iter().find(|&phase| s.starts_with(phase))
}

/// Returns `true` if `after` is a valid boundary immediately following a trailing
/// chemical ion charge (end of formula, whitespace, delimiter, phase state, arrow,
/// or TeX spacing/operator escape).
fn is_charge_boundary(after: &str) -> bool {
    let Some(next) = after.chars().next() else {
        return true;
    };
    if next.is_whitespace() || matches!(next, ',' | ';' | ')' | ']' | '}') {
        return true;
    }
    if match_phase_state(after).is_some() || match_reaction_arrow(after).is_some() {
        return true;
    }
    if next == '\\' {
        let rest = &after[1..];
        let Some(first) = rest.chars().next() else {
            return false;
        };
        if matches!(first, ',' | ';' | ':' | '!' | ' ' | '\\') {
            return true;
        }
        if first.is_ascii_alphabetic() {
            let cmd_len = rest.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
            let cmd = &rest[..cmd_len];
            if matches!(
                cmd,
                "quad"
                    | "qquad"
                    | "cdot"
                    | "times"
                    | "pm"
                    | "mp"
                    | "div"
                    | "rightarrow"
                    | "to"
                    | "leftarrow"
                    | "gets"
                    | "leftrightarrow"
                    | "rightleftharpoons"
                    | "Rightarrow"
                    | "Leftarrow"
                    | "Leftrightarrow"
                    | "uparrow"
                    | "downarrow"
                    | "updownarrow"
                    | "approx"
                    | "equiv"
                    | "sim"
                    | "simeq"
                    | "le"
                    | "leq"
                    | "ge"
                    | "geq"
                    | "neq"
                    | "ne"
                    | "propto"
                    | "ldots"
                    | "dots"
                    | "cdots"
            ) {
                return true;
            }
        }
    }
    false
}

fn push_superscript(out: &mut String, arg: &str, ctx: OutputContext) {
    if arg == "∘" || arg == "°" {
        out.push('°');
        return;
    }
    if arg == "′" {
        out.push('′');
        return;
    }

    let mut mapped = String::with_capacity(arg.len() * 3);
    let mut all_ok = true;
    for ch in arg.chars() {
        if let Some(sup) = to_superscript_char(ch) {
            mapped.push(sup);
        } else {
            all_ok = false;
            break;
        }
    }

    if all_ok {
        out.push_str(&mapped);
    } else if ctx == OutputContext::InMath {
        out.push_str("^{");
        out.push_str(arg);
        out.push('}');
    } else if arg.chars().count() == 1 {
        out.push('^');
        out.push_str(arg);
    } else {
        out.push_str("^(");
        out.push_str(arg);
        out.push(')');
    }
}

fn push_subscript(out: &mut String, arg: &str, ctx: OutputContext) {
    let mut mapped = String::with_capacity(arg.len() * 3);
    let mut all_ok = true;
    for ch in arg.chars() {
        if let Some(sub) = to_subscript_char(ch) {
            mapped.push(sub);
        } else {
            all_ok = false;
            break;
        }
    }

    if all_ok {
        out.push_str(&mapped);
    } else if ctx == OutputContext::InMath {
        out.push_str("_{");
        out.push_str(arg);
        out.push('}');
    } else if arg.chars().count() == 1 {
        out.push('_');
        out.push_str(arg);
    } else {
        out.push_str("_(");
        out.push_str(arg);
        out.push(')');
    }
}

#[inline]
fn is_unicode_superscript_char(ch: char) -> bool {
    matches!(
        ch,
        '⁰' | '¹'
            | '²'
            | '³'
            | '⁴'
            | '⁵'
            | '⁶'
            | '⁷'
            | '⁸'
            | '⁹'
            | '⁺'
            | '⁻'
            | '⁼'
            | '⁽'
            | '⁾'
            | 'ᵃ'
            | 'ᵇ'
            | 'ᶜ'
            | 'ᵈ'
            | 'ᵉ'
            | 'ᶠ'
            | 'ᵍ'
            | 'ʰ'
            | 'ⁱ'
            | 'ʲ'
            | 'ᵏ'
            | 'ˡ'
            | 'ᵐ'
            | 'ⁿ'
            | 'ᵒ'
            | 'ᵖ'
            | 'ʳ'
            | 'ˢ'
            | 'ᵗ'
            | 'ᵘ'
            | 'ᵛ'
            | 'ʷ'
            | 'ˣ'
            | 'ʸ'
            | 'ᶻ'
            | '°'
            | '′'
    )
}

#[inline]
fn is_unicode_subscript_char(ch: char) -> bool {
    matches!(
        ch,
        '₀' | '₁'
            | '₂'
            | '₃'
            | '₄'
            | '₅'
            | '₆'
            | '₇'
            | '₈'
            | '₉'
            | '₊'
            | '₋'
            | '₌'
            | '₍'
            | '₎'
            | 'ₐ'
            | 'ₑ'
            | 'ₕ'
            | 'ᵢ'
            | 'ⱼ'
            | 'ₖ'
            | 'ₗ'
            | 'ₘ'
            | 'ₙ'
            | 'ₒ'
            | 'ₚ'
            | 'ᵣ'
            | 'ₛ'
            | 'ₜ'
            | 'ᵤ'
            | 'ᵥ'
            | 'ₓ'
    )
}

fn apply_combining_accent(base: &str, combining: char) -> String {
    let mut chars = base.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(base.len() + combining.len_utf8());
    out.push(first);
    out.push(combining);
    out.push_str(chars.as_str());
    out
}

fn lookup_accent_mark(cmd: &str) -> Option<char> {
    Some(match cmd {
        "hat" | "widehat" => '\u{0302}',
        "tilde" | "widetilde" => '\u{0303}',
        "bar" | "overline" => '\u{0304}',
        "dot" => '\u{0307}',
        "ddot" => '\u{0308}',
        "vec" => '\u{20D7}',
        "check" => '\u{030C}',
        "breve" => '\u{0306}',
        "acute" => '\u{0301}',
        "grave" => '\u{0300}',
        "mathring" => '\u{030A}',
        _ => return None,
    })
}

#[inline]
fn to_superscript_char(ch: char) -> Option<char> {
    Some(match ch {
        '0' => '⁰',
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        '4' => '⁴',
        '5' => '⁵',
        '6' => '⁶',
        '7' => '⁷',
        '8' => '⁸',
        '9' => '⁹',
        '+' => '⁺',
        '-' | '−' => '⁻',
        '=' => '⁼',
        '(' => '⁽',
        ')' => '⁾',
        'a' => 'ᵃ',
        'b' => 'ᵇ',
        'c' => 'ᶜ',
        'd' => 'ᵈ',
        'e' => 'ᵉ',
        'f' => 'ᶠ',
        'g' => 'ᵍ',
        'h' => 'ʰ',
        'i' => 'ⁱ',
        'j' => 'ʲ',
        'k' => 'ᵏ',
        'l' => 'ˡ',
        'm' => 'ᵐ',
        'n' => 'ⁿ',
        'o' => 'ᵒ',
        'p' => 'ᵖ',
        'r' => 'ʳ',
        's' => 'ˢ',
        't' => 'ᵗ',
        'u' => 'ᵘ',
        'v' => 'ᵛ',
        'w' => 'ʷ',
        'x' => 'ˣ',
        'y' => 'ʸ',
        'z' => 'ᶻ',
        '°' => '°',
        '′' => '′',
        _ => return None,
    })
}

#[inline]
fn to_subscript_char(ch: char) -> Option<char> {
    Some(match ch {
        '0' => '₀',
        '1' => '₁',
        '2' => '₂',
        '3' => '₃',
        '4' => '₄',
        '5' => '₅',
        '6' => '₆',
        '7' => '₇',
        '8' => '₈',
        '9' => '₉',
        '+' => '₊',
        '-' | '−' => '₋',
        '=' => '₌',
        '(' => '₍',
        ')' => '₎',
        'a' => 'ₐ',
        'e' => 'ₑ',
        'h' => 'ₕ',
        'i' => 'ᵢ',
        'j' => 'ⱼ',
        'k' => 'ₖ',
        'l' => 'ₗ',
        'm' => 'ₘ',
        'n' => 'ₙ',
        'o' => 'ₒ',
        'p' => 'ₚ',
        'r' => 'ᵣ',
        's' => 'ₛ',
        't' => 'ₜ',
        'u' => 'ᵤ',
        'v' => 'ᵥ',
        'x' => 'ₓ',
        _ => return None,
    })
}

fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Lowercase Greek
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "omicron" => "ο",
        "pi" => "π",
        "rho" => "ρ",
        "sigma" => "σ",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" | "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",

        // Uppercase Greek
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",

        // Arrows and chemical indicators
        "rightarrow" | "to" => "→",
        "leftarrow" | "gets" => "←",
        "leftrightarrow" => "↔",
        "rightleftharpoons" => "⇌",
        "Rightarrow" => "⇒",
        "Leftarrow" => "⇐",
        "Leftrightarrow" => "⇔",
        "uparrow" => "↑",
        "downarrow" => "↓",
        "updownarrow" => "↕",

        // Operators & symbols (note: `\cdot` uses U+22C5 dot operator, never circular bullet)
        "cdot" => "⋅",
        "times" => "×",
        "pm" => "±",
        "mp" => "∓",
        "div" => "÷",
        "circ" => "∘",
        "degree" => "°",
        "infty" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "simeq" => "≃",
        "le" | "leq" => "≤",
        "ge" | "geq" => "≥",
        "neq" | "ne" => "≠",
        "propto" => "∝",
        "dagger" => "†",
        "ddagger" => "‡",
        "prime" => "′",
        "hbar" => "ℏ",
        "ell" => "ℓ",
        "angstrom" | "AA" => "Å",
        "ldots" | "dots" => "…",
        "cdots" => "⋯",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_no_circular_dots(s: &str) {
        assert!(
            !s.contains('·') && !s.contains('•') && !s.contains('●'),
            "output must never contain circular/middle dots (·, •, ●): {s:?}"
        );
    }

    #[test]
    fn inorganic_element_stoichiometry() {
        assert_eq!(format_chem_formula("H2O"), "H₂O");
        assert_eq!(format_chem_formula("CO2"), "CO₂");
        assert_eq!(format_chem_formula("H2SO4"), "H₂SO₄");
        assert_eq!(format_chem_formula("Ca(OH)2"), "Ca(OH)₂");
        assert_eq!(format_chem_formula("Fe2(SO4)3"), "Fe₂(SO₄)₃");
        assert_eq!(format_chem_formula("(NH4)2Cr2O7"), "(NH₄)₂Cr₂O₇");
        assert_eq!(format_chem_formula("Al2(SO4)3"), "Al₂(SO₄)₃");
        assert_eq!(format_chem_formula("K4[Fe(CN)6]"), "K₄[Fe(CN)₆]");
        assert_eq!(format_chem_formula("[Cu(NH3)4]SO4"), "[Cu(NH₃)₄]SO₄");
        assert_eq!(format_chem_formula("[Pt(NH3)2Cl2]"), "[Pt(NH₃)₂Cl₂]");
    }

    #[test]
    fn stoichiometric_coefficients_and_balanced_reactions() {
        assert_eq!(
            format_chem_formula("2 H2 + O2 -> 2 H2O"),
            "2 H₂ + O₂ → 2 H₂O"
        );
        assert_eq!(
            format_chem_formula("4 Fe + 3 O2 -> 2 Fe2O3"),
            "4 Fe + 3 O₂ → 2 Fe₂O₃"
        );
        assert_eq!(
            format_chem_formula("H2 + 1/2 O2 -> H2O"),
            "H₂ + 1/2 O₂ → H₂O"
        );
        assert_eq!(
            format_chem_formula("0.5 O2 + H2 -> H2O"),
            "0.5 O₂ + H₂ → H₂O"
        );
        assert_eq!(
            format_chem_formula("2 KMnO4 + 16 HCl -> 2 KCl + 2 MnCl2 + 5 Cl2 + 8 H2O"),
            "2 KMnO₄ + 16 HCl → 2 KCl + 2 MnCl₂ + 5 Cl₂ + 8 H₂O"
        );
        assert_eq!(format_chem_formula("2H2O"), "2H₂O");
        assert_eq!(format_chem_formula("2 (NH4)2SO4"), "2 (NH₄)₂SO₄");
    }

    #[test]
    fn ions_and_explicit_or_implicit_charges() {
        assert_eq!(format_chem_formula("Fe^3+"), "Fe³⁺");
        assert_eq!(format_chem_formula("Fe^{3+}"), "Fe³⁺");
        assert_eq!(format_chem_formula("SO4^2-"), "SO₄²⁻");
        assert_eq!(format_chem_formula("SO4^{2-}"), "SO₄²⁻");
        assert_eq!(format_chem_formula("NH4+"), "NH₄⁺");
        assert_eq!(format_chem_formula("OH-"), "OH⁻");
        assert_eq!(format_chem_formula("H+"), "H⁺");
        assert_eq!(format_chem_formula("e-"), "e⁻");
        assert_eq!(format_chem_formula("H3O+"), "H₃O⁺");
        assert_eq!(format_chem_formula("PO4^3-"), "PO₄³⁻");
        assert_eq!(format_chem_formula("Cr2O7^2-"), "Cr₂O₇²⁻");
        assert_eq!(format_chem_formula("MnO4-"), "MnO₄⁻");
        assert_eq!(format_chem_formula("[Fe(CN)6]^4-"), "[Fe(CN)₆]⁴⁻");
        assert_eq!(format_chem_formula("[Ag(NH3)2]+"), "[Ag(NH₃)₂]⁺");
        assert_eq!(format_chem_formula("M^{n+}"), "Mⁿ⁺");
        assert_eq!(format_chem_formula("O2^2-"), "O₂²⁻");
        assert_eq!(format_chem_formula("O2-"), "O₂⁻");
        assert_eq!(format_chem_formula("SO4^2-->SO2"), "SO₄²⁻ → SO₂");
    }

    #[test]
    fn electrochemical_half_reactions_and_redox() {
        assert_eq!(
            format_chem_formula("2 H+(aq) + 2 e- -> H2(g)"),
            "2 H⁺(aq) + 2 e⁻ → H₂(g)"
        );
        assert_eq!(
            format_chem_formula("Zn(s) + Cu^2+(aq) -> Zn^2+(aq) + Cu(s)"),
            "Zn(s) + Cu²⁺(aq) → Zn²⁺(aq) + Cu(s)"
        );
        assert_eq!(
            format_chem_formula("MnO4-(aq) + 8 H+(aq) + 5 e- -> Mn^2+(aq) + 4 H2O(l)"),
            "MnO₄⁻(aq) + 8 H⁺(aq) + 5 e⁻ → Mn²⁺(aq) + 4 H₂O(l)"
        );
        assert_eq!(
            format_chem_formula("Cr2O7^2-(aq) + 14 H+(aq) + 6 e- -> 2 Cr^3+(aq) + 7 H2O(l)"),
            "Cr₂O₇²⁻(aq) + 14 H⁺(aq) + 6 e⁻ → 2 Cr³⁺(aq) + 7 H₂O(l)"
        );
        assert_eq!(
            format_chem_formula("O2(g) + 4 H+(aq) + 4 e- -> 2 H2O(l)"),
            "O₂(g) + 4 H⁺(aq) + 4 e⁻ → 2 H₂O(l)"
        );
        assert_eq!(
            format_chem_formula("LiCoO2 <=> Li_{1-x}CoO2 + x Li+ + x e-"),
            "LiCoO₂ ⇌ Li₁₋ₓCoO₂ + x Li⁺ + x e⁻"
        );
    }

    #[test]
    fn nuclear_chemistry_isotopes_and_decay() {
        assert_eq!(format_chem_formula("^14C"), "¹⁴C");
        assert_eq!(format_chem_formula("^{235}_{92}U"), "²³⁵₉₂U");
        assert_eq!(format_chem_formula("^2H"), "²H");
        assert_eq!(format_chem_formula("^235_92U"), "²³⁵₉₂U");
        assert_eq!(format_chem_formula("{}^{238}_{92}U"), "²³⁸₉₂U");
        assert_eq!(
            format_chem_formula(
                "^{235}_{92}U + ^{1}_{0}n -> ^{141}_{56}Ba + ^{92}_{36}Kr + 3 ^{1}_{0}n"
            ),
            "²³⁵₉₂U + ¹₀n → ¹⁴¹₅₆Ba + ⁹²₃₆Kr + 3 ¹₀n"
        );
        assert_eq!(
            format_chem_formula(r"^{14}_{6}C -> ^{14}_{7}N + ^{0}_{-1}e + \bar{\nu}_e"),
            "¹⁴₆C → ¹⁴₇N + ⁰₋₁e + ν\u{0304}ₑ"
        );
        assert_eq!(
            format_chem_formula("^{2}_{1}H + ^{3}_{1}H -> ^{4}_{2}He + ^{1}_{0}n"),
            "²₁H + ³₁H → ⁴₂He + ¹₀n"
        );
        assert_eq!(
            format_chem_formula(r"^{99m}_{43}Tc -> ^{99}_{43}Tc + \gamma"),
            "⁹⁹ᵐ₄₃Tc → ⁹⁹₄₃Tc + γ"
        );
    }

    #[test]
    fn organic_chemistry_bonds_and_functional_groups() {
        assert_eq!(format_chem_formula("C6H12O6"), "C₆H₁₂O₆");
        assert_eq!(format_chem_formula("CH3CH2OH"), "CH₃CH₂OH");
        assert_eq!(format_chem_formula("CH3-CH2-OH"), "CH₃-CH₂-OH");
        assert_eq!(format_chem_formula("CH2=CH2"), "CH₂=CH₂");
        assert_eq!(format_chem_formula("HC#CH"), "HC≡CH");
        assert_eq!(format_chem_formula("N#N"), "N≡N");
        assert_eq!(format_chem_formula("H-C#N"), "H-C≡N");
        assert_eq!(format_chem_formula("CH3(CH2)4CH3"), "CH₃(CH₂)₄CH₃");
        assert_eq!(format_chem_formula("CH3-C(=O)-OH"), "CH₃-C(=O)-OH");
        assert_eq!(format_chem_formula("C_nH_{2n+2}"), "CₙH₂ₙ₊₂");
        assert_eq!(format_chem_formula("C_$n$H_{2$n$+2}"), "CₙH₂ₙ₊₂");
        assert_eq!(format_chem_formula("CH3COO-"), "CH₃COO⁻");
        assert_eq!(format_chem_formula("H3N+-CH2-COO-"), "H₃N⁺-CH₂-COO⁻");
        assert_eq!(format_chem_formula("2-propanol"), "2-propanol");
        assert_eq!(format_chem_formula("1,3-butadiene"), "1,3-butadiene");
        assert_eq!(
            format_chem_formula(r"H3C\bond{-}CH\bond{=}CH\bond{#}CH"),
            "H₃C-CH=CH≡CH"
        );
        assert_eq!(
            format_chem_formula("C6H12O6(aq) + 6 O2(g) -> 6 CO2(g) + 6 H2O(l)"),
            "C₆H₁₂O₆(aq) + 6 O₂(g) → 6 CO₂(g) + 6 H₂O(l)"
        );
    }

    #[test]
    fn reaction_arrows_and_annotations() {
        assert_eq!(format_chem_formula("A -> B"), "A → B");
        assert_eq!(format_chem_formula("A->B"), "A → B");
        assert_eq!(format_chem_formula("A <- B"), "A ← B");
        assert_eq!(format_chem_formula("A <=> B"), "A ⇌ B");
        assert_eq!(format_chem_formula("A <-> B"), "A ↔ B");
        assert_eq!(
            format_chem_formula(r"A ->[cat][\Delta] B"),
            "A →[cat / Δ] B"
        );
        assert_eq!(
            format_chem_formula(r"2 H2O2(aq) ->[MnO2] 2 H2O(l) + O2(g)"),
            "2 H₂O₂(aq) →[MnO₂] 2 H₂O(l) + O₂(g)"
        );
        assert_eq!(
            format_chem_formula(r"CaCO3(s) ->[\Delta] CaO(s) + CO2(g)"),
            "CaCO₃(s) →[Δ] CaO(s) + CO₂(g)"
        );
        assert_eq!(
            format_chem_formula(r"CH3COOH + CH3OH <=>[H2SO4][\Delta] CH3COOCH3 + H2O"),
            "CH₃COOH + CH₃OH ⇌[H₂SO₄ / Δ] CH₃COOCH₃ + H₂O"
        );
        assert_eq!(format_chem_formula(r"A ->[][h\nu] B"), "A →[hν] B");
        assert_eq!(format_chem_formula("O=N-O- <-> ^-O-N=O"), "O=N-O⁻ ↔ ⁻O-N=O");
        assert_eq!(format_chem_formula("OH-->H2O"), "OH⁻ → H₂O");
    }

    #[test]
    fn hydrates_adducts_and_radicals_use_dot_operator_never_circular_dot() {
        let hydrate_spaced = format_chem_formula("CuSO4 * 5 H2O");
        assert_eq!(hydrate_spaced, "CuSO₄ ⋅ 5 H₂O");
        assert_no_circular_dots(&hydrate_spaced);

        let hydrate_compact = format_chem_formula("CuSO4.5H2O");
        assert_eq!(hydrate_compact, "CuSO₄⋅5H₂O");
        assert_no_circular_dots(&hydrate_compact);

        let borax = format_chem_formula("Na2[B4O5(OH)4] * 8 H2O");
        assert_eq!(borax, "Na₂[B₄O₅(OH)₄] ⋅ 8 H₂O");
        assert_no_circular_dots(&borax);

        let alum = format_chem_formula("KAl(SO4)2 * 12 H2O");
        assert_eq!(alum, "KAl(SO₄)₂ ⋅ 12 H₂O");
        assert_no_circular_dots(&alum);

        let radical = format_chem_formula("Cl2 ->[h\\nu] 2 Cl.");
        assert_eq!(radical, "Cl₂ →[hν] 2 Cl⋅");
        assert_no_circular_dots(&radical);

        let hydroxyl = format_chem_formula(".OH");
        assert_eq!(hydroxyl, "⋅OH");
        assert_no_circular_dots(&hydroxyl);

        // Even explicit `\cdot` inside `\ce{...}` maps to U+22C5 `⋅`, never U+00B7 `·`
        let explicit_cdot = format_chem_formula(r"FeSO4 \cdot 7 H2O");
        assert_eq!(explicit_cdot, "FeSO₄ ⋅ 7 H₂O");
        assert_no_circular_dots(&explicit_cdot);
    }

    #[test]
    fn phase_states_stay_upright_normal_text() {
        assert_eq!(
            format_chem_formula("NaCl(s) ->[H2O] Na+(aq) + Cl-(aq)"),
            "NaCl(s) →[H₂O] Na⁺(aq) + Cl⁻(aq)"
        );
        assert_eq!(
            format_chem_formula("Ag+(aq) + Cl-(aq) -> AgCl(s)"),
            "Ag⁺(aq) + Cl⁻(aq) → AgCl(s)"
        );
        assert_eq!(
            format_chem_formula("N2(g) + 3 H2(g) <=> 2 NH3(g)"),
            "N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)"
        );
        assert_eq!(
            format_chem_formula("H2O(s) <=> H2O(l) <=> H2O(g)"),
            "H₂O(s) ⇌ H₂O(l) ⇌ H₂O(g)"
        );
    }

    #[test]
    fn expand_mhchem_in_text_outside_and_inside_math() {
        // Fast path without `\ce`
        assert_eq!(expand_mhchem_in_text("Plain title"), "Plain title");
        assert_eq!(expand_mhchem_in_text(r"\center{H2O}"), r"\center{H2O}");

        // Outside `$...$`
        assert_eq!(
            expand_mhchem_in_text(r"Haber process: \ce{N2(g) + 3 H2(g) <=> 2 NH3(g)}"),
            "Haber process: N₂(g) + 3 H₂(g) ⇌ 2 NH₃(g)"
        );

        // Inside `$...$` and `$$...$$`
        assert_eq!(expand_mhchem_in_text(r"$\ce{H2O}$"), "$H₂O$");
        assert_eq!(
            expand_mhchem_in_text(r"pH = $-\log[\ce{H+}]$"),
            r"pH = $-\log[H⁺]$"
        );
        assert_eq!(
            expand_mhchem_in_text(r"$K_a = \frac{[\ce{H+}][\ce{CH3COO-}]}{[\ce{CH3COOH}]}$"),
            r"$K_a = \frac{[H⁺][CH₃COO⁻]}{[CH₃COOH]}$"
        );
        assert_eq!(
            expand_mhchem_in_text(r"$$\ce{2 H2 + O2 -> 2 H2O}$$"),
            "$$2 H₂ + O₂ → 2 H₂O$$"
        );

        // Mixed math and `\ce{...}` in scientific axis labels
        assert_eq!(
            expand_mhchem_in_text(r"Concentration ($[\ce{Fe^3+}]$, mmol L$^{-1}$)"),
            r"Concentration ($[Fe³⁺]$, mmol L$^{-1}$)"
        );

        // Non-Unicode script fallback preserves `^{...}` inside `$...$` for positioned runs
        // and uses readable `^(...)` outside `$...$`
        assert_eq!(expand_mhchem_in_text(r"\ce{Fe^{III}}"), "Fe^(III)");
        assert_eq!(expand_mhchem_in_text(r"$\ce{Fe^{III}}$"), "$Fe^{III}$");
    }

    #[test]
    fn edge_cases_and_malformed_inputs_never_panic() {
        assert_eq!(format_chem_formula(""), "");
        assert_eq!(format_chem_formula("   "), "");
        assert_eq!(expand_mhchem_in_text(""), "");
        assert_eq!(expand_mhchem_in_text(r"\ce{}"), "");
        assert_eq!(expand_mhchem_in_text(r"\ce{H2O"), r"\ce{H2O");
        assert_eq!(expand_mhchem_in_text(r"\ce{Fe^{3+"), r"\ce{Fe^{3+");
        assert_eq!(expand_mhchem_in_text(r"\ce H2O"), r"\ce H2O");
        assert_eq!(expand_mhchem_in_text(r"\\ce{H2O}"), r"\\ce{H2O}");
        assert_eq!(
            expand_mhchem_in_text(r"Cost \$5 for \ce{H2O}"),
            r"Cost \$5 for H₂O"
        );
        assert_eq!(format_chem_formula("H^"), "H^");
        assert_eq!(format_chem_formula("H_"), "H_");
        assert_eq!(format_chem_formula("{{H2O}}"), "H₂O");
        assert_eq!(format_chem_formula("A ->[unclosed B"), "A → [unclosed B");
        assert_eq!(
            format_chem_formula(r"A ->[$\Delta$][h$\nu$] B"),
            "A →[Δ / hν] B"
        );
        assert_eq!(
            format_chem_formula(r"2 H2O2 ->[\text{cat.}] 2 H2O + O2 \uparrow"),
            "2 H₂O₂ →[cat.] 2 H₂O + O₂ ↑"
        );
    }

    #[test]
    fn audit_nested_braced_scripts_and_explicit_subscript_charges() {
        // HIGH 2: nested braced scripts parsed recursively
        assert_eq!(format_chem_formula(r"E_{Fe^{3+}}"), "E_(Fe³⁺)");
        assert_eq!(format_chem_formula(r"E_{Fe^{3+}/Fe^{2+}}"), "E_(Fe³⁺/Fe²⁺)");
        assert_eq!(
            format_chem_formula(r"A_{C_{12}H_{22}O_{11}}"),
            "A_(C₁₂H₂₂O₁₁)"
        );
        assert_eq!(
            expand_mhchem_in_text(r"$\ce{E_{Fe^{3+}/Fe^{2+}}}$"),
            "$E_{Fe³⁺/Fe²⁺}$"
        );
        assert_eq!(
            expand_mhchem_in_text(r"$\ce{A_{C_{12}H_{22}O_{11}}}$"),
            "$A_{C₁₂H₂₂O₁₁}$"
        );

        // HIGH 3: trailing implicit charges and `-->` after explicit subscript `_`
        assert_eq!(format_chem_formula("NH_4+"), "NH₄⁺");
        assert_eq!(format_chem_formula("O_2-"), "O₂⁻");
        assert_eq!(format_chem_formula("H_2+"), "H₂⁺");
        assert_eq!(format_chem_formula("C_nH_{2n+1}+"), "CₙH₂ₙ₊₁⁺");
        assert_eq!(format_chem_formula("NH_4+(aq)"), "NH₄⁺(aq)");
        assert_eq!(format_chem_formula("O_2-->H2O"), "O₂⁻ → H₂O");
        assert_eq!(format_chem_formula("H_2-O"), "H₂-O");

        // HIGH 4: sign-first unbraced superscripts (`^+3`, `^-2`, `^-1`)
        assert_eq!(format_chem_formula("Fe^+3"), "Fe⁺³");
        assert_eq!(format_chem_formula("SO4^-2"), "SO₄⁻²");
        assert_eq!(format_chem_formula("A^-1"), "A⁻¹");
        assert_eq!(format_chem_formula("A ->[10^-3 M] B"), "A →[10⁻³ M] B");
        // Preserve repeated signs and leading bond/charge syntax
        assert_eq!(format_chem_formula("Ca^++"), "Ca⁺⁺");
        assert_eq!(format_chem_formula("O^--"), "O⁻⁻");
        assert_eq!(format_chem_formula("^-O-N=O"), "⁻O-N=O");
    }

    #[test]
    fn audit_braced_groups_nested_ce_multicharges_inline_math_and_boundaries() {
        // MEDIUM 1: braced sub-groups reset `prev` so isolated operators stay literal
        assert_eq!(format_chem_formula("O{-}H"), "O-H");
        assert_eq!(format_chem_formula("CH3{-}CH3"), "CH₃-CH₃");
        assert_eq!(format_chem_formula("A{+}B"), "A+B");
        assert_eq!(format_chem_formula("CH3{-}2"), "CH₃-2");
        assert_eq!(format_chem_formula("{NH4}+"), "NH₄⁺");
        assert_eq!(format_chem_formula("{NH_4}+"), "NH₄⁺");

        // MEDIUM 2: nested `\ce{...}` inside `\ce{...}` and `\text{...}`
        assert_eq!(format_chem_formula(r"A ->[\ce{H2O}] B"), "A →[H₂O] B");
        assert_eq!(
            format_chem_formula(r"A ->[\text{in \ce{H2O}}] B"),
            "A →[in H₂O] B"
        );
        assert_eq!(format_chem_formula(r"\ce{NH4}+"), "NH₄⁺");

        // MEDIUM 3: unbraced lowercase variable multi-charges preserve all signs
        assert_eq!(format_chem_formula("M^n+"), "Mⁿ⁺");
        assert_eq!(format_chem_formula("M^n++"), "Mⁿ⁺⁺");
        assert_eq!(format_chem_formula("X^x--"), "Xˣ⁻⁻");
        assert_eq!(format_chem_formula("M^n-->X"), "Mⁿ⁻ → X");

        // MEDIUM 4: inline `$...$` delegates to `mathtext` and math font wrappers parse scripts
        assert_eq!(format_chem_formula(r"$\frac{1}{2}$ O2"), "1/2 O₂");
        assert_eq!(format_chem_formula(r"A ->[${x^2}$] B"), "A →[x²] B");
        assert_eq!(
            format_chem_formula(r"A ->[$\sqrt{x+1}$][$\log K$] B"),
            "A →[√(x+1) / log K] B"
        );
        assert_eq!(
            format_chem_formula(r"A ->[$\left(a+b\right)$] B"),
            "A →[(a+b)] B"
        );
        assert_eq!(
            format_chem_formula(r"A ->[$\sum_{i=1}^n x_i$] B"),
            "A →[∑ᵢ₌₁ⁿ xᵢ] B"
        );
        assert_eq!(
            format_chem_formula(r"A ->[$\int_0^1 f(x)$] B"),
            "A →[∫₀¹ f(x)] B"
        );
        let inline_cdot = format_chem_formula(r"CuSO4 $\cdot$ 5 H2O");
        assert_eq!(inline_cdot, "CuSO₄ ⋅ 5 H₂O");
        assert_no_circular_dots(&inline_cdot);

        assert_eq!(format_chem_formula(r"\mathrm{H_2O}"), "H₂O");
        assert_eq!(format_chem_formula(r"\mathbf{Fe^{3+}}"), "Fe³⁺");
        assert_eq!(format_chem_formula(r"\mathsf{SO_4^{2-}}"), "SO₄²⁻");
        assert_eq!(format_chem_formula(r"\mathtt{x_0 + y_1}"), "x₀ + y₁");
        assert_eq!(format_chem_formula(r"\mathrm{NH_4}+"), "NH₄⁺");

        // MEDIUM 5(3): TeX spacing/operator escapes as charge boundaries
        assert_eq!(format_chem_formula(r"Fe^3+\,"), "Fe³⁺");
        assert_eq!(format_chem_formula(r"Fe^3+\,Cl-"), "Fe³⁺ Cl⁻");
        assert_eq!(format_chem_formula(r"H+\quad"), "H⁺");
        assert_eq!(format_chem_formula(r"H+\quad + OH-"), "H⁺ + OH⁻");
        assert_eq!(format_chem_formula(r"Cu^2+\cdot 5 H2O"), "Cu²⁺⋅ 5 H₂O");
        assert_eq!(format_chem_formula(r"H+\rightarrow H2"), "H⁺→ H₂");

        // MEDIUM 5(4): zwitterion `+` before parenthesized/bracketed chain
        assert_eq!(format_chem_formula("H3N+-(CH2)2-COO-"), "H₃N⁺-(CH₂)₂-COO⁻");
        assert_eq!(format_chem_formula("H3N+-[CH2]2-COO-"), "H₃N⁺-[CH₂]₂-COO⁻");

        // MEDIUM 5(5): whitespace after `^`/`_` is skipped rather than captured as script arg
        assert_eq!(format_chem_formula("H^ 2"), "H²");
        assert_eq!(format_chem_formula("H_ 2"), "H₂");
        assert_eq!(format_chem_formula("H^ {3+}"), "H³⁺");
        assert_eq!(format_chem_formula("{H^ }"), "H");
    }

    #[test]
    fn expand_mhchem_in_text_escapes_math_metacharacters_and_text_wrappers() {
        // HIGH 1: literal metacharacters escaped inside `$...$`
        assert_eq!(
            expand_mhchem_in_text(r"$a + \ce{\$5} + x^2$"),
            r"$a + \$5 + x^2$"
        );
        assert_eq!(
            expand_mhchem_in_text(r"$\frac{\ce{A\}B}}{2}$"),
            r"$\frac{A\}B}{2}$"
        );
        assert_eq!(expand_mhchem_in_text(r"$\ce{A\{B\}}$"), r"$A\{B\}$");
        assert_eq!(expand_mhchem_in_text(r"$\ce{A\_2}$"), r"$A\_2$");
        assert_eq!(expand_mhchem_in_text(r"$\ce{A\^2}$"), r"$A\^2$");
        assert_eq!(
            expand_mhchem_in_text(r"$\ce{A ->[\text{k_1}] B}$"),
            r"$A →[k\_1] B$"
        );

        // MEDIUM 5(1): `\ce{...}` inside `\text{...}` within `$...$` uses readable fallbacks
        assert_eq!(
            expand_mhchem_in_text(r"$\text{Ion: \ce{Fe^{III}}}$"),
            r"$\text{Ion: Fe^(III)}$"
        );
        assert_eq!(
            expand_mhchem_in_text(r"$\text{Cost \ce{\$5} and \ce{A\}B}}$"),
            r"$\text{Cost \$5 and A\}B}$"
        );
    }
}
