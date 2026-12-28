use super::parser::ChemParser;
use super::scripts::{
    is_unicode_subscript_char, is_unicode_superscript_char, to_subscript_char, to_superscript_char,
};
use super::{
    OutputContext, PrevToken, find_closing_dollar, format_chem_formula_impl,
    format_chem_formula_with_prev, push_escaped_literal_char, try_consume_ce,
};
use crate::mathtext::{apply_combining_accent, lookup_accent_mark};

impl<'a> ChemParser<'a> {
    pub(super) fn parse_braced_script(&mut self) -> String {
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

    pub(super) fn parse_raw_braced_text(&mut self) -> String {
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

    pub(super) fn parse_latex_command(&mut self, out: &mut String) {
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
pub(super) fn format_inline_math_fragment(math: &str, ctx: OutputContext) -> String {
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
pub(super) fn match_reaction_arrow(s: &str) -> Option<(&'static str, usize)> {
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
pub(super) fn match_phase_state(s: &str) -> Option<&'static str> {
    const PHASES: [&str; 7] = ["(aq)", "(s)", "(l)", "(g)", "(cr)", "(ads)", "(sol)"];
    PHASES.into_iter().find(|&phase| s.starts_with(phase))
}

/// Returns `true` if `after` is a valid boundary immediately following a trailing
/// chemical ion charge (end of formula, whitespace, delimiter, phase state, arrow,
/// or TeX spacing/operator escape).
pub(super) fn is_charge_boundary(after: &str) -> bool {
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

pub(super) fn push_superscript(out: &mut String, arg: &str, ctx: OutputContext) {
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

pub(super) fn push_subscript(out: &mut String, arg: &str, ctx: OutputContext) {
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
fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    match cmd {
        "rightleftharpoons" => Some("⇌"),
        "cdot" => Some("⋅"),
        _ => crate::mathtext::lookup_latex_symbol(cmd),
    }
}
