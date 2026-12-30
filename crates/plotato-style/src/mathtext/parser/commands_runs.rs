use super::super::*;
use super::{MathParser, parse_math_span_runs_with_mode, try_unicode_superscript};

impl<'a> MathParser<'a> {
    pub(super) fn parse_command_runs(
        &mut self,
        runs: &mut Vec<MathRun>,
        pending_space: &mut bool,
        italic_mode: MathItalicMode,
    ) {
        if let Some((inner, next_pos)) = crate::mhchem::try_consume_ce(self.src, self.pos) {
            self.pos = next_pos;
            let chem = crate::mhchem::format_chem_for_math(inner);
            let mut inner_runs = Vec::new();
            parse_math_span_runs_with_mode(&chem, MathItalicMode::Upright, &mut inner_runs);
            Self::append_runs_with_space(runs, inner_runs, pending_space);
            return;
        }

        // Consume `\`
        self.next_char();

        let Some(first) = self.peek_char() else {
            Self::flush_runs_space(runs, pending_space);
            push_run_char(runs, MathRunStyle::Normal, false, true, '\\');
            return;
        };

        if !first.is_ascii_alphabetic() {
            self.next_char();
            match first {
                '$' | '%' | '_' | '{' | '}' | '&' | '#' => {
                    Self::flush_runs_space(runs, pending_space);
                    push_run_char(runs, MathRunStyle::Normal, false, true, first);
                }
                '|' => {
                    Self::flush_runs_space(runs, pending_space);
                    push_run_char(runs, MathRunStyle::Normal, false, true, '‖');
                }
                '\\' | ',' | ';' | ':' | ' ' => {
                    if !runs.is_empty() && !runs_end_with_space(runs) {
                        push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                    }
                    *pending_space = false;
                }
                '!' => {
                    *pending_space = false;
                }
                '^' => {
                    Self::flush_runs_space(runs, pending_space);
                    push_run_char(runs, MathRunStyle::Normal, false, true, '^');
                }
                _ => {
                    Self::flush_runs_space(runs, pending_space);
                    push_run(
                        runs,
                        MathRunStyle::Normal,
                        false,
                        true,
                        &format!("\\{first}"),
                    );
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

        // Text wrappers (preserve internal spaces cleanly)
        if matches!(cmd, "text" | "textrm" | "textbf" | "mbox") {
            let inner = self.parse_braced_or_single_raw();
            if !inner.is_empty() {
                if *pending_space
                    && !inner.starts_with(' ')
                    && !runs.is_empty()
                    && !runs_end_with_space(runs)
                {
                    push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                }
                *pending_space = false;
                push_run(runs, MathRunStyle::Normal, false, true, &inner);
            }
            return;
        }
        if cmd == "textit" {
            let inner = self.parse_braced_or_single_raw();
            if !inner.is_empty() {
                if *pending_space
                    && !inner.starts_with(' ')
                    && !runs.is_empty()
                    && !runs_end_with_space(runs)
                {
                    push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                }
                *pending_space = false;
                push_run(runs, MathRunStyle::Normal, true, true, &inner);
            }
            return;
        }

        // Math accents (\hat{D}, \hat{\lambda}, \hat{\alpha}, \tilde{x}, \bar{y}, \vec{v}, \dot{z}, ...)
        if let Some(combining) = lookup_accent_mark(cmd) {
            let mut inner_runs = self.parse_braced_or_single_math_runs(italic_mode);
            if let Some(first_run) = inner_runs.first_mut() {
                first_run.text = apply_combining_accent(&first_run.text, combining);
            }
            Self::append_runs_with_space(runs, inner_runs, pending_space);
            return;
        }

        // Blackboard bold (`\mathbb{...}`) and Calligraphic (`\mathcal{...}`) Unicode alphabets (upright)
        if cmd == "mathbb" {
            let inner = self.parse_braced_or_single_math();
            if !inner.is_empty() {
                let mapped = to_blackboard_bold(&inner);
                if *pending_space
                    && !mapped.starts_with(' ')
                    && !runs.is_empty()
                    && !runs_end_with_space(runs)
                {
                    push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                }
                *pending_space = false;
                push_run(runs, MathRunStyle::Normal, false, true, &mapped);
            }
            return;
        }
        if cmd == "mathcal" {
            let inner = self.parse_braced_or_single_math();
            if !inner.is_empty() {
                let mapped = to_calligraphic(&inner);
                if *pending_space
                    && !mapped.starts_with(' ')
                    && !runs.is_empty()
                    && !runs_end_with_space(runs)
                {
                    push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                }
                *pending_space = false;
                push_run(runs, MathRunStyle::Normal, false, true, &mapped);
            }
            return;
        }

        // Upright math font wrappers
        if matches!(
            cmd,
            "mathrm" | "mathbf" | "mathsf" | "mathtt" | "operatorname"
        ) {
            let inner_runs = self.parse_braced_or_single_math_runs(MathItalicMode::Upright);
            Self::append_runs_with_space(runs, inner_runs, pending_space);
            return;
        }
        if cmd == "mathit" {
            let inner_runs = self.parse_braced_or_single_math_runs(MathItalicMode::ForceItalic);
            Self::append_runs_with_space(runs, inner_runs, pending_space);
            return;
        }
        if matches!(cmd, "boldsymbol" | "underline") {
            let inner_runs = self.parse_braced_or_single_math_runs(italic_mode);
            Self::append_runs_with_space(runs, inner_runs, pending_space);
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
                Self::flush_runs_space(runs, pending_space);
                push_run(runs, MathRunStyle::Normal, false, true, ld);
                let mut first_row = true;
                for raw_row in body.split(r"\\") {
                    if raw_row.trim().is_empty() {
                        continue;
                    }
                    if !first_row {
                        push_run(runs, MathRunStyle::Normal, false, true, "; ");
                    }
                    first_row = false;
                    let mut first_col = true;
                    for raw_col in raw_row.split('&') {
                        if !first_col {
                            push_run(runs, MathRunStyle::Normal, false, true, ", ");
                        }
                        first_col = false;
                        parse_math_span_runs_with_mode(raw_col.trim(), italic_mode, runs);
                    }
                }
                push_run(runs, MathRunStyle::Normal, false, true, rd);
                return;
            }
        }

        // \frac{num}{den}
        if matches!(cmd, "frac" | "dfrac" | "tfrac") {
            let num_runs = self.parse_braced_or_single_math_runs(italic_mode);
            let den_runs = self.parse_braced_or_single_math_runs(italic_mode);
            Self::flush_runs_space(runs, pending_space);
            let num_needs = num_runs
                .iter()
                .any(|r| r.text.contains([' ', '+', '-', '*', '/']));
            if num_needs {
                push_run_char(runs, MathRunStyle::Normal, false, true, '(');
            }
            for r in num_runs {
                push_run(runs, r.style, r.italic, true, &r.text);
            }
            if num_needs {
                push_run_char(runs, MathRunStyle::Normal, false, true, ')');
            }
            push_run_char(runs, MathRunStyle::Normal, false, true, '/');
            let den_needs = den_runs
                .iter()
                .any(|r| r.text.contains([' ', '+', '-', '*', '/']));
            if den_needs {
                push_run_char(runs, MathRunStyle::Normal, false, true, '(');
            }
            for r in den_runs {
                push_run(runs, r.style, r.italic, true, &r.text);
            }
            if den_needs {
                push_run_char(runs, MathRunStyle::Normal, false, true, ')');
            }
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
            let inner_runs = self.parse_braced_or_single_math_runs(italic_mode);
            Self::flush_runs_space(runs, pending_space);
            if let Some(deg) = root_deg {
                if let Some(uni) = try_unicode_superscript(&deg) {
                    push_run(runs, MathRunStyle::Normal, false, true, &uni);
                } else {
                    push_run(runs, MathRunStyle::Superscript, false, true, &deg);
                }
            }
            push_run_char(runs, MathRunStyle::Normal, false, true, '√');
            let needs_parens = inner_runs
                .iter()
                .any(|r| r.text.contains(['+', '-', '*', '/', '=', ' ']));
            if needs_parens {
                push_run_char(runs, MathRunStyle::Normal, false, true, '(');
            }
            for r in inner_runs {
                push_run(runs, r.style, r.italic, true, &r.text);
            }
            if needs_parens {
                push_run_char(runs, MathRunStyle::Normal, false, true, ')');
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
            if !runs.is_empty() {
                if runs.last().is_some_and(|r| r.text.ends_with("  ")) {
                    // already has double space
                } else if runs_end_with_space(runs) {
                    push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                } else {
                    push_run(runs, MathRunStyle::Normal, false, true, "  ");
                }
            }
            *pending_space = false;
            return;
        }
        if cmd == "qquad" {
            if !runs.is_empty() {
                push_run(runs, MathRunStyle::Normal, false, true, "    ");
            }
            *pending_space = false;
            return;
        }

        Self::flush_runs_space(runs, pending_space);
        if let Some(sym) = lookup_latex_symbol(cmd) {
            if is_upright_math_function(cmd) {
                push_run(runs, MathRunStyle::Normal, false, true, sym);
            } else {
                push_run_str_with_mode(runs, MathRunStyle::Normal, italic_mode, sym);
            }
            self.skip_command_terminating_space(cmd);
        } else {
            push_run(runs, MathRunStyle::Normal, false, true, &format!("\\{cmd}"));
        }
    }
}
