use super::commands::{
    format_inline_math_fragment, is_charge_boundary, match_phase_state, match_reaction_arrow,
    push_subscript, push_superscript,
};
use super::scripts::to_subscript_char;
use super::{
    OutputContext, PrevToken, find_closing_dollar, find_matching_bracket, format_chem_formula_impl,
    push_escaped_literal_char,
};

pub(super) struct ChemParser<'a> {
    pub(super) src: &'a str,
    pub(super) pos: usize,
    pub(super) ctx: OutputContext,
    pub(super) prev: PrevToken,
}

impl<'a> ChemParser<'a> {
    #[inline]
    pub(super) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    #[inline]
    pub(super) fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

    #[inline]
    pub(super) fn next_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        Some(ch)
    }

    pub(super) fn skip_whitespace(&mut self) {
        while let Some(ch) = self.peek_char() {
            if ch.is_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    pub(super) fn parse_into(&mut self, out: &mut String, stop_at_brace: bool) {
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

    pub(super) fn parse_script_arg(&mut self, is_sup: bool) -> String {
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
}
