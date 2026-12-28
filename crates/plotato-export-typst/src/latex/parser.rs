//! Recursive-descent LaTeX math span parser targeting Typst 0.15 math syntax.

use super::chem::translate_chem_to_typst_math;
use super::environments::{split_top_level_cols, split_top_level_rows};
use super::symbols::{is_typst_math_keyword, lookup_latex_symbol};

pub(super) fn translate_math_span(math: &str) -> String {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group(false)
}

pub(super) fn parse_single_command_at(src: &str, pos: usize) -> (String, usize) {
    let mut sub_parser = MathParser { src, pos };
    let mut tmp = String::new();
    let mut dummy = false;
    sub_parser.parse_command(&mut tmp, &mut dummy);
    (tmp, sub_parser.pos)
}

struct MathParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> MathParser<'a> {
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

    /// Parse math tokens until end of input or `}` (when `stop_at_brace` is true).
    fn parse_group(&mut self, stop_at_brace: bool) -> String {
        let mut out = String::with_capacity(self.rest().len() + 8);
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
                if !out.is_empty() {
                    pending_space = true;
                }
                continue;
            }

            if ch == '^' || ch == '_' {
                let is_sup = ch == '^';
                self.next_char();
                pending_space = false;
                self.skip_whitespace();

                if is_sup && self.peek_is_circ_arg() {
                    self.consume_circ_arg();
                    push_token(&mut out, "degree", &mut pending_space, true);
                    continue;
                }

                out.push(if is_sup { '^' } else { '_' });
                self.parse_script_arg_into(&mut out);
                continue;
            }

            if ch == '{' {
                self.next_char();
                let inner = self.parse_group(true);
                let trimmed = inner.trim();
                if !trimmed.is_empty() {
                    push_token(&mut out, trimmed, &mut pending_space, false);
                }
                continue;
            }

            if ch == '\\' {
                self.parse_command(&mut out, &mut pending_space);
                continue;
            }

            if ch.is_ascii_alphabetic() {
                let start = self.pos;
                while let Some(c) = self.peek_char() {
                    if c.is_ascii_alphabetic() {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let word = &self.src[start..self.pos];
                if word.len() == 1 || is_typst_math_keyword(word) {
                    push_token(&mut out, word, &mut pending_space, true);
                } else {
                    for letter in word.chars() {
                        let mut buf = [0_u8; 1];
                        let s = letter.encode_utf8(&mut buf);
                        push_token(&mut out, s, &mut pending_space, true);
                    }
                }
                continue;
            }

            if ch.is_ascii_digit() {
                let start = self.pos;
                while let Some(c) = self.peek_char() {
                    if c.is_ascii_digit() || c == '.' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let num = &self.src[start..self.pos];
                push_token(&mut out, num, &mut pending_space, false);
                continue;
            }

            self.next_char();
            match ch {
                '#' => push_token(&mut out, r"\#", &mut pending_space, false),
                '"' => push_token(&mut out, r#"\""#, &mut pending_space, false),
                '/' if self.peek_char() == Some('/') || self.peek_char() == Some('*') => {
                    push_token(&mut out, r"\/", &mut pending_space, false);
                }
                ',' | ';' | ':' | ')' | ']' | '!' | '?' => {
                    pending_space = false;
                    out.push(ch);
                }
                '(' | '[' => {
                    if pending_space && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    pending_space = false;
                    out.push(ch);
                }
                '+' | '-' | '=' | '<' | '>' | '*' | '|' => {
                    let unary_sign = matches!(ch, '+' | '-')
                        && (out.trim_end().is_empty()
                            || out.trim_end().ends_with([
                                '(', '[', ',', '=', '<', '>', '+', '-', '*', '^', '_',
                            ]));
                    if !out.is_empty() && !out.ends_with([' ', '(', '[', '^', '_']) {
                        out.push(' ');
                    }
                    pending_space = false;
                    out.push(ch);
                    if !unary_sign
                        && let Some(next) = self.peek_char()
                        && !matches!(next, '=' | '>' | '<' | '|' | ' ')
                        && !out.ends_with('^')
                    {
                        pending_space = true;
                    }
                }
                _ => {
                    let mut buf = [0_u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    push_token(&mut out, s, &mut pending_space, false);
                }
            }
        }

        out
    }

    fn peek_is_circ_arg(&self) -> bool {
        let rest = self.rest();
        if let Some(after_cmd) = rest.strip_prefix(r"\circ") {
            return !after_cmd
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic());
        }
        if let Some(inner) = rest.strip_prefix('{') {
            let trimmed = inner.trim_start();
            if let Some(after_cmd) = trimmed.strip_prefix(r"\circ") {
                let after = after_cmd.trim_start();
                return after.starts_with('}');
            }
        }
        false
    }

    fn consume_circ_arg(&mut self) {
        if self.rest().starts_with(r"\circ") {
            self.pos += r"\circ".len();
            return;
        }
        if self.peek_char() == Some('{') {
            self.next_char();
            self.skip_whitespace();
            if self.rest().starts_with(r"\circ") {
                self.pos += r"\circ".len();
            }
            self.skip_whitespace();
            if self.peek_char() == Some('}') {
                self.next_char();
            }
        }
    }

    fn parse_script_arg_into(&mut self, out: &mut String) {
        match self.peek_char() {
            Some('{') => {
                self.next_char();
                let inner = self.parse_group(true);
                out.push('(');
                out.push_str(inner.trim());
                out.push(')');
            }
            Some('\\') => {
                let mut tmp = String::new();
                let mut dummy = false;
                self.parse_command(&mut tmp, &mut dummy);
                let trimmed = tmp.trim();
                if trimmed.contains(' ') {
                    out.push('(');
                    out.push_str(trimmed);
                    out.push(')');
                } else {
                    out.push_str(trimmed);
                }
            }
            Some('}') => {}
            Some(c) => {
                self.next_char();
                match c {
                    '"' => out.push_str(r#"\""#),
                    '#' => out.push_str(r"\#"),
                    _ => out.push(c),
                }
            }
            None => {}
        }
    }

    fn parse_braced_arg_translated(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            self.parse_group(true).trim().to_string()
        } else if self.peek_char() == Some('\\') {
            let mut tmp = String::new();
            let mut dummy = false;
            self.parse_command(&mut tmp, &mut dummy);
            tmp.trim().to_string()
        } else if let Some(ch) = self.next_char() {
            ch.to_string()
        } else {
            String::new()
        }
    }

    fn parse_braced_raw(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() != Some('{') {
            return self.next_char().map(|c| c.to_string()).unwrap_or_default();
        }
        self.next_char();
        let mut raw = String::new();
        let mut depth = 1_usize;
        while let Some(ch) = self.next_char() {
            match ch {
                '{' => {
                    depth += 1;
                    raw.push(ch);
                }
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    raw.push(ch);
                }
                _ => raw.push(ch),
            }
        }
        raw
    }

    fn parse_optional_bracket_translated(&mut self) -> Option<String> {
        let saved = self.pos;
        self.skip_whitespace();
        if self.peek_char() != Some('[') {
            self.pos = saved;
            return None;
        }
        self.next_char();
        let mut raw = String::new();
        let mut brace_depth = 0_usize;
        while let Some(ch) = self.next_char() {
            match ch {
                '{' => {
                    brace_depth += 1;
                    raw.push(ch);
                }
                '}' => {
                    brace_depth = brace_depth.saturating_sub(1);
                    raw.push(ch);
                }
                ']' if brace_depth == 0 => break,
                _ => raw.push(ch),
            }
        }
        Some(translate_math_span(&raw).trim().to_string())
    }

    fn parse_command(&mut self, out: &mut String, pending_space: &mut bool) {
        self.next_char(); // consume `\`
        let Some(first) = self.peek_char() else {
            return;
        };

        if !first.is_ascii_alphabetic() {
            self.next_char();
            match first {
                ',' => push_token(out, "thin", pending_space, true),
                ':' => push_token(out, "med", pending_space, true),
                ';' => push_token(out, "thick", pending_space, true),
                '!' => push_token(out, "#h(-0.167em)", pending_space, false),
                ' ' => push_token(out, "space", pending_space, true),
                '\\' => {
                    *pending_space = false;
                    out.push_str(r"\ ");
                }
                '{' => push_token(out, r"\{", pending_space, false),
                '}' => push_token(out, r"\}", pending_space, false),
                '|' => push_token(out, "||", pending_space, false),
                '%' | '$' | '&' | '_' | '#' | '"' => {
                    let s = format!(r"\{first}");
                    push_token(out, &s, pending_space, false);
                }
                _ => {
                    let mut buf = [0_u8; 4];
                    let s = first.encode_utf8(&mut buf);
                    push_token(out, s, pending_space, false);
                }
            }
            return;
        }

        let start = self.pos;
        while let Some(c) = self.peek_char() {
            if c.is_ascii_alphabetic() {
                self.pos += 1;
            } else {
                break;
            }
        }
        let cmd = &self.src[start..self.pos];

        match cmd {
            "frac" | "dfrac" | "tfrac" => {
                let num = self.parse_braced_arg_translated();
                let den = self.parse_braced_arg_translated();
                let call = format!("frac({num}, {den})");
                push_token(out, &call, pending_space, true);
            }
            "sqrt" => {
                let opt = self.parse_optional_bracket_translated();
                let arg = self.parse_braced_arg_translated();
                let call = if let Some(n) = opt {
                    format!("root({n}, {arg})")
                } else {
                    format!("sqrt({arg})")
                };
                push_token(out, &call, pending_space, true);
            }
            "text" | "mathrm" | "textrm" | "mbox" => {
                let raw = self.parse_braced_raw();
                let quoted = typst_quoted_text(&raw);
                push_token(out, &quoted, pending_space, false);
            }
            "ce" => {
                let raw = self.parse_braced_raw();
                let chem = translate_chem_to_typst_math(&raw);
                if !chem.trim().is_empty() {
                    push_token(out, chem.trim(), pending_space, false);
                }
            }
            "operatorname" => {
                let raw = self.parse_braced_raw();
                let call = format!("op({})", typst_quoted_text(&raw));
                push_token(out, &call, pending_space, true);
            }
            "begin" => {
                let env_raw = self.parse_braced_raw();
                let env = env_raw.trim();
                let delim_opt = match env {
                    "pmatrix" => Some(Some("(")),
                    "bmatrix" => Some(Some("[")),
                    "vmatrix" => Some(Some("|")),
                    "Bmatrix" => Some(Some("{")),
                    "Vmatrix" => Some(Some("‖")),
                    "matrix" | "smallmatrix" => Some(None),
                    _ => None,
                };
                if let Some(delim) = delim_opt {
                    let body = self.consume_environment_body(env);
                    let mut row_strs: Vec<String> = Vec::new();
                    for raw_row in split_top_level_rows(body) {
                        if raw_row.trim().is_empty() {
                            continue;
                        }
                        let cols: Vec<String> = split_top_level_cols(raw_row)
                            .into_iter()
                            .map(|cell| translate_math_span(cell.trim()).trim().to_string())
                            .collect();
                        row_strs.push(cols.join(", "));
                    }
                    let rows_joined = row_strs.join("; ");
                    let call = match delim {
                        Some("(") => format!("mat({rows_joined})"),
                        Some(d) => format!("mat(delim: \"{d}\", {rows_joined})"),
                        None => format!("mat(delim: #none, {rows_joined})"),
                    };
                    push_token(out, &call, pending_space, true);
                } else {
                    let quoted = typst_quoted_text(env);
                    push_token(out, &quoted, pending_space, false);
                }
            }
            "mathbf" | "boldsymbol" | "textbf" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("bold({arg})");
                push_token(out, &call, pending_space, true);
            }
            "mathit" | "textit" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("italic({arg})");
                push_token(out, &call, pending_space, true);
            }
            "mathsf" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("sans({arg})");
                push_token(out, &call, pending_space, true);
            }
            "mathtt" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("mono({arg})");
                push_token(out, &call, pending_space, true);
            }
            "mathbb" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("bb({arg})");
                push_token(out, &call, pending_space, true);
            }
            "mathcal" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("cal({arg})");
                push_token(out, &call, pending_space, true);
            }
            "hat" | "widehat" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("hat({arg})");
                push_token(out, &call, pending_space, true);
            }
            "bar" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("macron({arg})");
                push_token(out, &call, pending_space, true);
            }
            "vec" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("arrow({arg})");
                push_token(out, &call, pending_space, true);
            }
            "dot" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("dot({arg})");
                push_token(out, &call, pending_space, true);
            }
            "ddot" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("dot.double({arg})");
                push_token(out, &call, pending_space, true);
            }
            "tilde" | "widetilde" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("tilde({arg})");
                push_token(out, &call, pending_space, true);
            }
            "overline" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("overline({arg})");
                push_token(out, &call, pending_space, true);
            }
            "underline" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("underline({arg})");
                push_token(out, &call, pending_space, true);
            }
            "left" | "right" | "middle" => {
                self.parse_delimiter(out, pending_space);
            }
            _ => {
                if let Some(sym) = lookup_latex_symbol(cmd) {
                    let is_word = sym
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '"');
                    push_token(out, sym, pending_space, is_word);
                    // Swallow TeX control-word terminating whitespace before quoted upright
                    // `\mathrm{...}` or escaped delimiters (`\{`, `\}`, `\|`) so Typst does
                    // not emit a visible space before a string literal (`$Delta"x"$` vs `$Delta "x"$`).
                    let ws = plotato_style::command_terminating_space_len(cmd, self.rest());
                    if ws > 0 {
                        let after = &self.rest()[ws..];
                        if let Some(after_bs) = after.strip_prefix('\\') {
                            let is_escaped_delim =
                                matches!(after_bs.chars().next(), Some('{' | '}' | '|'));
                            let is_mathrm = after_bs.strip_prefix("mathrm").is_some_and(|rem| {
                                !rem.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                            });
                            if is_escaped_delim || is_mathrm {
                                self.pos += ws;
                            }
                        }
                    }
                } else {
                    let quoted = typst_quoted_text(cmd);
                    push_token(out, &quoted, pending_space, false);
                }
            }
        }
    }

    /// Consume a `\begin{env} ... \end{env}` body with proper nesting depth tracking so nested
    /// matrix environments (e.g. `\begin{pmatrix} a & \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \\ c & d \end{pmatrix}`)
    /// stay intact for recursive translation.
    fn consume_environment_body(&mut self, expected_env: &str) -> &'a str {
        let start = self.pos;
        let mut depth: usize = 1;
        while self.pos < self.src.len() {
            let rest = self.rest();
            if let Some(after_begin) = rest.strip_prefix(r"\begin")
                && !after_begin
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic())
            {
                let trimmed = after_begin.trim_start();
                if let Some(after_brace) = trimmed.strip_prefix('{')
                    && let Some(close_idx) = after_brace.find('}')
                {
                    depth += 1;
                    let consumed = rest.len() - after_brace[close_idx + 1..].len();
                    self.pos += consumed;
                    continue;
                }
            }
            if let Some(after_end) = rest.strip_prefix(r"\end")
                && !after_end
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphabetic())
            {
                let trimmed = after_end.trim_start();
                if let Some(after_brace) = trimmed.strip_prefix('{')
                    && let Some(close_idx) = after_brace.find('}')
                {
                    let name = after_brace[..close_idx].trim();
                    let consumed = rest.len() - after_brace[close_idx + 1..].len();
                    if depth == 1 && name == expected_env {
                        let body = &self.src[start..self.pos];
                        self.pos += consumed;
                        return body;
                    }
                    depth = depth.saturating_sub(1);
                    self.pos += consumed;
                    continue;
                }
            }
            let Some(ch) = rest.chars().next() else {
                break;
            };
            self.pos += ch.len_utf8();
        }
        &self.src[start..self.pos]
    }

    fn parse_delimiter(&mut self, out: &mut String, pending_space: &mut bool) {
        self.skip_whitespace();
        match self.peek_char() {
            Some('.') => {
                self.next_char();
            }
            Some('\\') => {
                self.next_char();
                match self.peek_char() {
                    Some('{') => {
                        self.next_char();
                        push_token(out, r"\{", pending_space, false);
                    }
                    Some('}') => {
                        self.next_char();
                        push_token(out, r"\}", pending_space, false);
                    }
                    Some('|') => {
                        self.next_char();
                        push_token(out, "||", pending_space, false);
                    }
                    Some(c) if c.is_ascii_alphabetic() => {
                        let start = self.pos;
                        while let Some(n) = self.peek_char() {
                            if n.is_ascii_alphabetic() {
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        let dcmd = &self.src[start..self.pos];
                        if let Some(sym) = lookup_latex_symbol(dcmd) {
                            let is_word = sym
                                .chars()
                                .next()
                                .is_some_and(|c| c.is_ascii_alphanumeric());
                            push_token(out, sym, pending_space, is_word);
                        }
                    }
                    _ => {}
                }
            }
            Some(ch @ ('(' | ')' | '[' | ']' | '|' | '/')) => {
                self.next_char();
                let mut buf = [0_u8; 1];
                let s = ch.encode_utf8(&mut buf);
                if matches!(ch, '(' | '[') {
                    if *pending_space && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    *pending_space = false;
                    out.push(ch);
                } else {
                    *pending_space = false;
                    out.push_str(s);
                }
            }
            _ => {}
        }
    }
}

pub(super) fn push_token(
    out: &mut String,
    tok: &str,
    pending_space: &mut bool,
    is_word_like: bool,
) {
    if tok.is_empty() {
        return;
    }
    let needs_sep = if *pending_space {
        !out.is_empty() && !out.ends_with([' ', '(', '[', '^', '_'])
    } else if is_word_like {
        out.chars()
            .last()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '.' || c == ')')
    } else {
        false
    };

    if needs_sep {
        out.push(' ');
    }
    out.push_str(tok);
    *pending_space = false;
}

pub(super) fn typst_quoted_text(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}
