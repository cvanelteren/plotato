use super::*;

pub(crate) fn format_math_span(math: &str) -> String {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group(false)
}

pub(super) fn parse_math_span_runs(math: &str, out: &mut Vec<MathRun>) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, MathItalicMode::MathAuto, out);
}

fn parse_math_span_runs_with_mode(math: &str, mode: MathItalicMode, out: &mut Vec<MathRun>) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, mode, out);
}

fn try_unicode_superscript(arg: &str) -> Option<String> {
    if arg == "∘" {
        return Some("°".to_string());
    }
    if arg == "′" {
        return Some("′".to_string());
    }
    if arg.chars().any(char::is_alphabetic) {
        return None;
    }
    let mut mapped = String::with_capacity(arg.len());
    for ch in arg.chars() {
        mapped.push(to_superscript_char(ch)?);
    }
    Some(mapped)
}

fn try_unicode_subscript(arg: &str) -> Option<String> {
    if arg.chars().any(char::is_alphabetic) {
        return None;
    }
    let mut mapped = String::with_capacity(arg.len());
    for ch in arg.chars() {
        mapped.push(to_subscript_char(ch)?);
    }
    Some(mapped)
}

struct MathParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> MathParser<'a> {
    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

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

    fn skip_command_terminating_space(&mut self, cmd: &str) {
        self.pos += command_terminating_space_len(cmd, self.rest());
    }

    /// Parse math tokens until end of input or `}` (when `stop_at_brace` is true).
    fn parse_group(&mut self, stop_at_brace: bool) -> String {
        let mut out = String::with_capacity(self.rest().len());
        let mut pending_space = false;

        while let Some(ch) = self.peek_char() {
            if ch == '}' {
                if stop_at_brace {
                    self.next_char();
                    break;
                }
                // Stray `}` at top level of math span: strip it cleanly.
                self.next_char();
                continue;
            }

            if ch.is_whitespace() {
                self.skip_whitespace();
                if !out.is_empty() {
                    pending_space = true;
                }
                continue;
            }

            if ch == '^' || ch == '_' {
                let is_sup = ch == '^';
                self.next_char();
                // TeX ignores whitespace between `^`/`_` and its argument,
                // and does not insert a space before the script.
                pending_space = false;
                self.skip_whitespace();
                let arg = self.parse_script_arg();
                if arg.is_empty() {
                    if self.pos == self.src.len() {
                        out.push(ch);
                    }
                } else if is_sup {
                    push_superscript(&mut out, &arg);
                } else {
                    push_subscript(&mut out, &arg);
                }
                continue;
            }

            if ch == '{' {
                self.next_char();
                let inner = self.parse_group(true);
                if !inner.is_empty() {
                    if pending_space && !inner.starts_with(' ') && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    pending_space = false;
                    out.push_str(&inner);
                }
                continue;
            }

            if ch == '\\' {
                self.parse_command(&mut out, &mut pending_space);
                continue;
            }

            self.next_char();
            if pending_space && !out.ends_with(' ') {
                out.push(' ');
            }
            pending_space = false;
            out.push(ch);
        }

        out
    }

    /// Parse math tokens into styled [`MathRun`]s (positioned sub/superscript spans + math italics).
    fn parse_group_runs(
        &mut self,
        stop_at_brace: bool,
        italic_mode: MathItalicMode,
        runs: &mut Vec<MathRun>,
    ) {
        let mut pending_space = false;

        while let Some(ch) = self.peek_char() {
            if ch == '}' {
                if stop_at_brace {
                    self.next_char();
                    break;
                }
                self.next_char();
                continue;
            }

            if ch.is_whitespace() {
                self.skip_whitespace();
                if !runs.is_empty() {
                    pending_space = true;
                }
                continue;
            }

            if ch == '^' || ch == '_' {
                let is_sup = ch == '^';
                self.next_char();
                pending_space = false;
                self.skip_whitespace();
                let script_runs = self.parse_script_arg_runs(italic_mode);
                if script_runs.is_empty() {
                    if self.pos == self.src.len() {
                        push_run_char(runs, MathRunStyle::Normal, false, true, ch);
                    }
                } else {
                    let all_normal = script_runs.iter().all(|r| r.style == MathRunStyle::Normal);
                    let flat_text: String = script_runs.iter().map(|r| r.text.as_str()).collect();
                    if is_sup {
                        if all_normal && flat_text == "∘" {
                            push_run(runs, MathRunStyle::Normal, false, true, "°");
                        } else if all_normal && try_unicode_superscript(&flat_text).is_some() {
                            for r in &script_runs {
                                if let Some(uni) = try_unicode_superscript(&r.text) {
                                    push_run(runs, MathRunStyle::Normal, r.italic, true, &uni);
                                }
                            }
                        } else {
                            for r in script_runs {
                                push_run(runs, MathRunStyle::Superscript, r.italic, true, &r.text);
                            }
                        }
                    } else if all_normal && try_unicode_subscript(&flat_text).is_some() {
                        for r in &script_runs {
                            if let Some(uni) = try_unicode_subscript(&r.text) {
                                push_run(runs, MathRunStyle::Normal, r.italic, true, &uni);
                            }
                        }
                    } else {
                        for r in script_runs {
                            push_run(runs, MathRunStyle::Subscript, r.italic, true, &r.text);
                        }
                    }
                }
                continue;
            }

            if ch == '{' {
                self.next_char();
                let before_len = runs.len();
                let mut inner_runs = Vec::new();
                self.parse_group_runs(true, italic_mode, &mut inner_runs);
                if !inner_runs.is_empty() {
                    let starts_space = inner_runs.first().is_some_and(|r| r.text.starts_with(' '));
                    if pending_space
                        && !starts_space
                        && !runs_end_with_space(runs)
                        && before_len > 0
                    {
                        push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
                    }
                    pending_space = false;
                    for r in inner_runs {
                        push_run(runs, r.style, r.italic, true, &r.text);
                    }
                }
                continue;
            }

            if ch == '\\' {
                self.parse_command_runs(runs, &mut pending_space, italic_mode);
                continue;
            }

            self.next_char();
            if pending_space && !runs_end_with_space(runs) {
                push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
            }
            pending_space = false;
            push_run_char(
                runs,
                MathRunStyle::Normal,
                italic_mode.char_is_italic(ch),
                true,
                ch,
            );
        }
    }

    fn parse_script_arg_runs(&mut self, italic_mode: MathItalicMode) -> Vec<MathRun> {
        let mut out = Vec::new();
        match self.peek_char() {
            Some('{') => {
                self.next_char();
                self.parse_group_runs(true, italic_mode, &mut out);
            }
            Some('\\') => {
                let mut dummy_space = false;
                self.parse_command_runs(&mut out, &mut dummy_space, italic_mode);
            }
            Some('}') | None => {}
            Some(c) => {
                self.next_char();
                push_run_char(
                    &mut out,
                    MathRunStyle::Normal,
                    italic_mode.char_is_italic(c),
                    true,
                    c,
                );
            }
        }
        out
    }

    fn parse_braced_or_single_math_runs(&mut self, italic_mode: MathItalicMode) -> Vec<MathRun> {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            let mut out = Vec::new();
            self.parse_group_runs(true, italic_mode, &mut out);
            out
        } else {
            self.parse_script_arg_runs(italic_mode)
        }
    }

    fn flush_runs_space(runs: &mut Vec<MathRun>, pending_space: &mut bool) {
        if *pending_space && !runs.is_empty() && !runs_end_with_space(runs) {
            push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
        }
        *pending_space = false;
    }

    fn append_runs_with_space(
        runs: &mut Vec<MathRun>,
        inner: Vec<MathRun>,
        pending_space: &mut bool,
    ) {
        if inner.is_empty() {
            return;
        }
        let starts_space = inner.first().is_some_and(|r| r.text.starts_with(' '));
        if *pending_space && !starts_space && !runs.is_empty() && !runs_end_with_space(runs) {
            push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
        }
        *pending_space = false;
        for r in inner {
            push_run(runs, r.style, r.italic, true, &r.text);
        }
    }

    fn parse_command_runs(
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
                '$' | '%' | '_' | '{' | '}' | '&' | '#' | '|' => {
                    Self::flush_runs_space(runs, pending_space);
                    push_run_char(runs, MathRunStyle::Normal, false, true, first);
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

    fn parse_script_arg(&mut self) -> String {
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
    fn parse_braced_or_single_raw(&mut self) -> String {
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
    fn parse_raw_braced(&mut self) -> String {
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

    fn parse_braced_or_single_math(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            self.parse_group(true)
        } else {
            self.parse_script_arg()
        }
    }

    fn parse_command(&mut self, out: &mut String, pending_space: &mut bool) {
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
                '$' | '%' | '_' | '{' | '}' | '&' | '#' | '|' => {
                    flush_space(out, pending_space);
                    out.push(first);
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
fn flush_space(out: &mut String, pending_space: &mut bool) {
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

fn push_superscript(out: &mut String, arg: &str) {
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

fn push_subscript(out: &mut String, arg: &str) {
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
        // Note: Unicode BMP has no standard superscript 'q'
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
