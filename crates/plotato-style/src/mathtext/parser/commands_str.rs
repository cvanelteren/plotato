use super::super::*;
use super::MathParser;
use crate::mhchem::{to_subscript_char, to_superscript_char};

impl<'a> MathParser<'a> {
    pub(super) fn parse_script_arg(&mut self) -> String {
        match self.peek_char() {
            Some('{') => {
                self.next_char();
                self.parse_group(true)
            }
            Some('\\') => {
                let mut tmp = String::new();
                let mut dummy_space = false;
                self.parse_command(&mut tmp, &mut dummy_space);
                tmp
            }
            Some('}') => String::new(),
            Some(c) => {
                self.next_char();
                c.to_string()
            }
            None => String::new(),
        }
    }

    /// Parse a single braced argument `{...}` if present (skipping leading whitespace),
    /// otherwise a single character/command.
    pub(super) fn parse_braced_or_single_raw(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            self.parse_raw_braced()
        } else {
            self.parse_script_arg()
        }
    }

    /// Parse raw text inside `\text{...}` preserving internal whitespace and
    /// unescaping `\$`, `\%`, `\_`, `\{`, `\}`, `\&`, `\#`, `\\`.
    pub(super) fn parse_raw_braced(&mut self) -> String {
        let mut out = String::new();
        let mut depth = 1usize;
        while let Some(ch) = self.next_char() {
            match ch {
                '{' => {
                    depth += 1;
                    out.push('{');
                }
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    out.push('}');
                }
                '\\' => {
                    if let Some((inner, next_pos)) =
                        crate::mhchem::try_consume_ce(self.src, self.pos - 1)
                    {
                        self.pos = next_pos;
                        out.push_str(&crate::mhchem::format_chem_formula(inner));
                        continue;
                    }
                    match self.peek_char() {
                        Some(esc @ ('$' | '%' | '_' | '{' | '}' | '&' | '#')) => {
                            self.next_char();
                            out.push(esc);
                        }
                        Some('\\') => {
                            self.next_char();
                            out.push(' ');
                        }
                        Some(' ') | Some(',') | Some(';') | Some(':') => {
                            self.next_char();
                            out.push(' ');
                        }
                        _ => out.push('\\'),
                    }
                }
                _ => out.push(ch),
            }
        }
        out
    }

    pub(super) fn parse_braced_or_single_math(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            self.parse_group(true)
        } else {
            self.parse_script_arg()
        }
    }

    pub(super) fn parse_command(&mut self, out: &mut String, pending_space: &mut bool) {
        // Consume `\`
        self.next_char();

        let Some(first) = self.peek_char() else {
            flush_space(out, pending_space);
            out.push('\\');
            return;
        };

        // Single-character non-alphabetic control symbols
        if !first.is_ascii_alphabetic() {
            self.next_char();
            match first {
                '$' | '%' | '_' | '{' | '}' | '&' | '#' => {
                    flush_space(out, pending_space);
                    out.push(first);
                }
                '|' => {
                    flush_space(out, pending_space);
                    out.push('‖');
                }
                '\\' | ',' | ';' | ':' | ' ' => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    *pending_space = false;
                }
                '!' => {
                    *pending_space = false;
                }
                '^' => {
                    flush_space(out, pending_space);
                    out.push('^');
                }
                _ => {
                    flush_space(out, pending_space);
                    out.push('\\');
                    out.push(first);
                }
            }
            return;
        }

        // Alphabetic control word
        let start = self.pos;
        while let Some(c) = self.peek_char() {
            if c.is_ascii_alphabetic() {
                self.pos += c.len_utf8();
            } else {
                break;
            }
        }
        let cmd = &self.src[start..self.pos];

        // mhchem chemical formula `\ce{...}` inside math mode
        if cmd == "ce"
            && let Some((inner, next_pos)) = crate::mhchem::try_consume_ce(self.src, start - 1)
        {
            self.pos = next_pos;
            let chem = crate::mhchem::format_chem_for_math(inner);
            let formatted = format_math_span(&chem);
            if !formatted.is_empty() {
                if *pending_space && !formatted.starts_with(' ') && !out.ends_with(' ') {
                    out.push(' ');
                }
                *pending_space = false;
                out.push_str(&formatted);
            }
            return;
        }

        // Text wrappers (preserve internal spaces cleanly)
        if matches!(cmd, "text" | "textrm" | "textbf" | "textit") {
            let inner = self.parse_braced_or_single_raw();
            if !inner.is_empty() {
                if *pending_space && !inner.starts_with(' ') && !out.ends_with(' ') {
                    out.push(' ');
                }
                *pending_space = false;
                out.push_str(&inner);
            }
            return;
        }

        // Math accents (\hat{D}, \hat{\lambda}, \hat{\alpha}, \tilde{x}, \bar{x}, \vec{v}, \dot{x}, ...)
        if let Some(combining) = lookup_accent_mark(cmd) {
            let inner = self.parse_braced_or_single_math();
            if !inner.is_empty() {
                flush_space(out, pending_space);
                out.push_str(&apply_combining_accent(&inner, combining));
            }
            return;
        }

        // Blackboard bold (`\mathbb{...}`) and Calligraphic (`\mathcal{...}`) Unicode alphabets
        if cmd == "mathbb" {
            let inner = self.parse_braced_or_single_math();
            if !inner.is_empty() {
                let mapped = to_blackboard_bold(&inner);
                if *pending_space && !mapped.starts_with(' ') && !out.ends_with(' ') {
                    out.push(' ');
                }
                *pending_space = false;
                out.push_str(&mapped);
            }
            return;
        }
        if cmd == "mathcal" {
            let inner = self.parse_braced_or_single_math();
            if !inner.is_empty() {
                let mapped = to_calligraphic(&inner);
                if *pending_space && !mapped.starts_with(' ') && !out.ends_with(' ') {
                    out.push(' ');
                }
                *pending_space = false;
                out.push_str(&mapped);
            }
            return;
        }

        // Math font wrappers and `\underline` (strip wrapper, parse inner math cleanly)
        if matches!(
            cmd,
            "mathrm"
                | "mathbf"
                | "boldsymbol"
                | "mathit"
                | "mathsf"
                | "mathtt"
                | "operatorname"
                | "underline"
        ) {
            let inner = self.parse_braced_or_single_math();
            if !inner.is_empty() {
                if *pending_space && !inner.starts_with(' ') && !out.ends_with(' ') {
                    out.push(' ');
                }
                *pending_space = false;
                out.push_str(&inner);
            }
            return;
        }

        // Inline matrix environments `\begin{pmatrix|bmatrix|vmatrix|Bmatrix|Vmatrix|matrix}`
        if cmd == "begin" {
            let env = self.parse_braced_or_single_raw();
            let trimmed_env = env.trim();
            let delims = match trimmed_env {
                "pmatrix" => Some(("(", ")")),
                "bmatrix" => Some(("[", "]")),
                "vmatrix" => Some(("|", "|")),
                "Bmatrix" => Some(("{", "}")),
                "Vmatrix" => Some(("‖", "‖")),
                "matrix" | "smallmatrix" => Some(("", "")),
                _ => None,
            };
            if let Some((ld, rd)) = delims {
                let end_marker = format!("\\end{{{trimmed_env}}}");
                let body = if let Some(rel) = self.rest().find(&end_marker) {
                    let s = &self.src[self.pos..self.pos + rel];
                    self.pos += rel + end_marker.len();
                    s
                } else {
                    let s = self.rest();
                    self.pos = self.src.len();
                    s
                };
                flush_space(out, pending_space);
                out.push_str(ld);
                let mut first_row = true;
                for raw_row in body.split(r"\\") {
                    if raw_row.trim().is_empty() {
                        continue;
                    }
                    if !first_row {
                        out.push_str("; ");
                    }
                    first_row = false;
                    let mut first_col = true;
                    for raw_col in raw_row.split('&') {
                        if !first_col {
                            out.push_str(", ");
                        }
                        first_col = false;
                        out.push_str(format_math_span(raw_col.trim()).trim());
                    }
                }
                out.push_str(rd);
                return;
            }
        }

        // \frac{num}{den}
        if matches!(cmd, "frac" | "dfrac" | "tfrac") {
            let num = self.parse_braced_or_single_math();
            let den = self.parse_braced_or_single_math();
            flush_space(out, pending_space);
            push_wrapped_fraction_part(out, &num);
            out.push('/');
            push_wrapped_fraction_part(out, &den);
            return;
        }

        // \sqrt{...} or \sqrt[n]{...}
        if cmd == "sqrt" {
            self.skip_whitespace();
            let mut root_deg = None;
            if self.peek_char() == Some('[') {
                self.next_char();
                let mut deg = String::new();
                while let Some(c) = self.next_char() {
                    if c == ']' {
                        break;
                    }
                    deg.push(c);
                }
                if !deg.is_empty() {
                    root_deg = Some(deg);
                }
            }
            let inner = self.parse_braced_or_single_math();
            flush_space(out, pending_space);
            if let Some(deg) = root_deg {
                push_superscript(out, &deg);
            }
            out.push('√');
            if inner.contains(['+', '-', '*', '/', '=', ' ']) {
                out.push('(');
                out.push_str(&inner);
                out.push(')');
            } else {
                out.push_str(&inner);
            }
            return;
        }

        // \left and \right delimiters
        if matches!(cmd, "left" | "right") {
            self.skip_whitespace();
            if self.peek_char() == Some('.') {
                self.next_char();
            }
            return;
        }

        // Explicit spacing commands
        if cmd == "quad" {
            if !out.is_empty() && !out.ends_with("  ") {
                if out.ends_with(' ') {
                    out.push(' ');
                } else {
                    out.push_str("  ");
                }
            }
            *pending_space = false;
            return;
        }
        if cmd == "qquad" {
            if !out.is_empty() {
                out.push_str("    ");
            }
            *pending_space = false;
            return;
        }

        flush_space(out, pending_space);
        if let Some(sym) = lookup_latex_symbol(cmd) {
            out.push_str(sym);
            self.skip_command_terminating_space(cmd);
        } else {
            // Preserve unrecognized command literally so nothing is silently lost.
            out.push('\\');
            out.push_str(cmd);
        }
    }
}

#[inline]
pub(super) fn flush_space(out: &mut String, pending_space: &mut bool) {
    if *pending_space && !out.is_empty() && !out.ends_with(' ') {
        out.push(' ');
    }
    *pending_space = false;
}

fn push_wrapped_fraction_part(out: &mut String, part: &str) {
    let needs_parens = part.contains([' ', '+', '-', '*', '/']);
    if needs_parens {
        out.push('(');
        out.push_str(part);
        out.push(')');
    } else {
        out.push_str(part);
    }
}

pub(super) fn push_superscript(out: &mut String, arg: &str) {
    // Special case: `^\circ` / `^{\circ}` represents degree sign `°`
    if arg == "∘" {
        out.push('°');
        return;
    }

    let mut mapped = String::with_capacity(arg.len());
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
    } else if arg.chars().count() == 1 {
        out.push('^');
        out.push_str(arg);
    } else {
        out.push_str("^(");
        out.push_str(arg);
        out.push(')');
    }
}

pub(super) fn push_subscript(out: &mut String, arg: &str) {
    let mut mapped = String::with_capacity(arg.len());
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
    } else if arg.chars().count() == 1 {
        out.push('_');
        out.push_str(arg);
    } else {
        out.push_str("_(");
        out.push_str(arg);
        out.push(')');
    }
}
