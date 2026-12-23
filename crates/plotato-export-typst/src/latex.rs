//! LaTeX-to-Typst 0.15 markup & scientific math translator.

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

        let ch = input[i..].chars().next().unwrap();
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

fn find_closing_double_dollar(s: &str) -> Option<usize> {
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

fn translate_math_span(math: &str) -> String {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group(false)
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
                    for raw_row in split_top_level_rows(&body) {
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
            let ch = rest.chars().next().unwrap();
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

fn split_top_level_rows(body: &str) -> Vec<&str> {
    let mut rows = Vec::new();
    let mut start = 0usize;
    let mut env_depth = 0usize;
    let mut brace_depth = 0usize;
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &body[i..];
        if let Some(after) = rest.strip_prefix(r"\begin")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth += 1;
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if let Some(after) = rest.strip_prefix(r"\end")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth = env_depth.saturating_sub(1);
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'\\' && env_depth == 0 && brace_depth == 0 {
                rows.push(&body[start..i]);
                i += 2;
                start = i;
                continue;
            }
            let next_ch = body[i + 1..].chars().next().unwrap();
            i += 1 + next_ch.len_utf8();
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
        } else if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
        }
        let ch = rest.chars().next().unwrap();
        i += ch.len_utf8();
    }
    rows.push(&body[start..]);
    rows
}

fn split_top_level_cols(row: &str) -> Vec<&str> {
    let mut cols = Vec::new();
    let mut start = 0usize;
    let mut env_depth = 0usize;
    let mut brace_depth = 0usize;
    let bytes = row.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &row[i..];
        if let Some(after) = rest.strip_prefix(r"\begin")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth += 1;
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if let Some(after) = rest.strip_prefix(r"\end")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth = env_depth.saturating_sub(1);
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let next_ch = row[i + 1..].chars().next().unwrap();
            i += 1 + next_ch.len_utf8();
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
        } else if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
        } else if bytes[i] == b'&' && env_depth == 0 && brace_depth == 0 {
            cols.push(&row[start..i]);
            i += 1;
            start = i;
            continue;
        }
        let ch = rest.chars().next().unwrap();
        i += ch.len_utf8();
    }
    cols.push(&row[start..]);
    cols
}

fn push_token(out: &mut String, tok: &str, pending_space: &mut bool, is_word_like: bool) {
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

fn typst_quoted_text(s: &str) -> String {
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

fn try_consume_ce_outside_math(input: &str, start: usize) -> Option<(&str, usize)> {
    let rest = input.get(start..)?;
    let after_ce = rest.strip_prefix(r"\ce")?;
    if after_ce
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
    {
        return None;
    }
    let mut offset = 3usize;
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
    let bytes = rest.as_bytes();
    let mut i = inner_start;
    let mut depth = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2.min(bytes.len() - i);
            continue;
        }
        if bytes[i] == b'{' {
            depth += 1;
        } else if bytes[i] == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some((&rest[inner_start..i], start + i + 1));
            }
        }
        i += 1;
    }
    None
}

/// Translate an `mhchem` `\ce{...}` chemical formula/reaction into valid Typst 0.15 math syntax.
///
/// Emits upright element symbols as quoted Typst text literals (`"H"_2 "O"`, `"Fe"^(3+)`,
/// `"SO"_4^(2-)`, `2 "H"_2 + "O"_2 -> 2 "H"_2 "O"`) so Typst never mistakes element/stoichiometry
/// tokens like `H2` or `Fe` for unknown math variables.
fn translate_chem_to_typst_math(expr: &str) -> String {
    let s = expr.trim();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len * 2 + 8);
    let mut i = 0usize;
    // Whether the immediately preceding token was a chemical species atom/group that can take
    // stoichiometric subscripts or trailing ion charges (letters, `)`, `]`, or a subscript).
    let mut after_species = false;
    let mut pending_space = false;

    let emit_sep = |out: &mut String, pending_space: &mut bool| {
        if *pending_space && !out.is_empty() && !out.ends_with([' ', '(', '[', '^', '_']) {
            out.push(' ');
        }
        *pending_space = false;
    };

    while i < len {
        let b = bytes[i];

        if b.is_ascii_whitespace() {
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if !out.is_empty() {
                pending_space = true;
            }
            after_species = false;
            continue;
        }

        // Reaction arrows: `<=>`, `<->`, `->`, `<-`
        if s[i..].starts_with("<=>") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("harpoons.rtlb");
            i += 3;
            pending_space = true;
            after_species = false;
            continue;
        }
        if s[i..].starts_with("<->") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("<->");
            i += 3;
            pending_space = true;
            after_species = false;
            continue;
        }
        if s[i..].starts_with("->") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("->");
            i += 2;
            pending_space = true;
            after_species = false;
            continue;
        }
        if s[i..].starts_with("<-") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("<-");
            i += 2;
            pending_space = true;
            after_species = false;
            continue;
        }

        // Hydrate / adduct dot: `*` or `.` adjacent to species
        if b == b'*' || (b == b'.' && after_species) {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("dot.op");
            pending_space = true;
            after_species = false;
            i += 1;
            continue;
        }

        // Explicit superscript / subscript: `^{...}`, `_{...}`, `^3+`, `^2-`, `^14`, `_2`
        if b == b'^' || b == b'_' {
            let op = b as char;
            // Leading isotope notation (e.g. `^{235}_{92}U` or `^14C`) needs an empty base `""`
            // if not attached to a preceding atom/script.
            if out.is_empty() || out.ends_with([' ', '(', '[']) || pending_space {
                emit_sep(&mut out, &mut pending_space);
                out.push_str("\"\"");
            }
            out.push(op);
            i += 1;
            if i < len && bytes[i] == b'{' {
                let mut depth = 1usize;
                let start = i + 1;
                i += 1;
                while i < len && depth > 0 {
                    if bytes[i] == b'{' {
                        depth += 1;
                    } else if bytes[i] == b'}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    i += 1;
                }
                let inner = s[start..i].trim();
                if i < len && bytes[i] == b'}' {
                    i += 1;
                }
                if !inner.is_empty() {
                    out.push('(');
                    out.push_str(&format_chem_script_inner(inner));
                    out.push(')');
                }
            } else {
                // Consume digits + optional trailing `+`/`-` (e.g. `^3+`, `^2-`, `^14`, `^+`)
                let start = i;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < len && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                } else if i == start && i < len {
                    let ch = s[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                }
                let raw = &s[start..i];
                if raw.chars().count() > 1 {
                    out.push('(');
                    out.push_str(&format_chem_script_inner(raw));
                    out.push(')');
                } else {
                    out.push_str(&format_chem_script_inner(raw));
                }
            }
            after_species = true;
            continue;
        }

        // Element / formula letter run -> quoted upright Typst literal `"H"`, `"Fe"`, `"OH"`, `"SO"`
        if b.is_ascii_alphabetic() {
            let start = i;
            while i < len && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let letters = &s[start..i];
            if !out.is_empty() && !out.ends_with([' ', '(', '[']) {
                // Separate consecutive quoted tokens cleanly (`"H"_2 "O"`)
                out.push(' ');
            }
            pending_space = false;
            out.push_str(&typst_quoted_text(letters));
            after_species = true;
            continue;
        }

        // Digits: stoichiometric subscript after species (`H2` -> `_2`, `H12` -> `_(12)`),
        // or leading stoichiometric coefficient (`2 H2` -> `2 "H"_2`, `0.5 O2`, `1/2 O2`).
        if b.is_ascii_digit() {
            let start = i;
            if after_species {
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let digits = &s[start..i];
                out.push('_');
                if digits.len() > 1 {
                    out.push('(');
                    out.push_str(digits);
                    out.push(')');
                } else {
                    out.push_str(digits);
                }
                after_species = true;
            } else {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'.' || bytes[i] == b'/')
                {
                    i += 1;
                }
                let coeff = &s[start..i];
                emit_sep(&mut out, &mut pending_space);
                out.push_str(coeff);
                pending_space = true;
                after_species = false;
            }
            continue;
        }

        // `+` / `-`: ion charge when attached immediately to a species (`H+`, `OH-`, `NH4+`),
        // otherwise reaction/bond operator (`2 H2 + O2`).
        if b == b'+' || b == b'-' {
            let next_is_boundary = i + 1 >= len
                || bytes[i + 1].is_ascii_whitespace()
                || matches!(bytes[i + 1], b',' | b')' | b']' | b';');
            if after_species && !pending_space && next_is_boundary {
                out.push('^');
                out.push(b as char);
                i += 1;
                continue;
            }
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push(b as char);
            pending_space = true;
            after_species = false;
            i += 1;
            continue;
        }

        // Parentheses / brackets (handles phase states `(aq)`/`(l)`/`(s)`/`(g)` and groups `(OH)2`)
        if b == b'(' || b == b'[' {
            emit_sep(&mut out, &mut pending_space);
            out.push(b as char);
            after_species = false;
            i += 1;
            continue;
        }
        if b == b')' || b == b']' {
            pending_space = false;
            out.push(b as char);
            after_species = true;
            i += 1;
            continue;
        }

        // LaTeX commands inside `\ce{...}` (e.g. `\Delta`, `\text{heat}`)
        if b == b'\\' {
            let mut sub_parser = MathParser { src: s, pos: i };
            let mut tmp = String::new();
            let mut dummy = false;
            sub_parser.parse_command(&mut tmp, &mut dummy);
            i = sub_parser.pos;
            emit_sep(&mut out, &mut pending_space);
            out.push_str(tmp.trim());
            after_species = false;
            continue;
        }

        // Any other character
        let ch = s[i..].chars().next().unwrap();
        emit_sep(&mut out, &mut pending_space);
        match ch {
            '#' => out.push_str("equiv"),
            '"' => out.push_str(r#"\""#),
            _ => out.push(ch),
        }
        after_species = false;
        i += ch.len_utf8();
    }

    out
}

fn format_chem_script_inner(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len() + 4);
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < len && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            out.push_str(&typst_quoted_text(&trimmed[start..i]));
        } else {
            let ch = trimmed[i..].chars().next().unwrap();
            match ch {
                '"' => out.push_str(r#"\""#),
                '#' => out.push_str(r"\#"),
                _ => out.push(ch),
            }
            i += ch.len_utf8();
        }
    }
    out
}

fn is_typst_math_keyword(word: &str) -> bool {
    matches!(
        word,
        "sin"
            | "cos"
            | "tan"
            | "cot"
            | "sec"
            | "csc"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "exp"
            | "log"
            | "ln"
            | "det"
            | "max"
            | "min"
            | "sup"
            | "inf"
            | "lim"
            | "arg"
            | "deg"
            | "dim"
            | "gcd"
            | "hom"
            | "ker"
            | "mod"
            | "Pr"
            | "Re"
            | "Im"
            | "diff"
    )
}

fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Big operators & calculus
        "int" => "integral",
        "iint" => "integral.double",
        "iiint" => "integral.triple",
        "oint" => "integral.cont",
        "sum" => "sum",
        "prod" => "product",
        "lim" => "lim",

        // Symbols, relations & arrows
        "partial" => "partial",
        "nabla" => "nabla",
        "infty" => "infinity",
        "pm" => "plus.minus",
        "mp" => "minus.plus",
        "times" => "times",
        "cdot" => "dot.op",
        "div" => "div",
        "le" | "leq" => "<=",
        "ge" | "geq" => ">=",
        "neq" | "ne" => "!=",
        "approx" => "approx",
        "equiv" => "equiv",
        "sim" => "tilde.op",
        "simeq" => "tilde.eq",
        "cong" => "tilde.equiv",
        "propto" => "prop",
        "rightarrow" | "to" => "->",
        "leftarrow" | "gets" => "<-",
        "leftrightarrow" => "<->",
        "Rightarrow" | "implies" => "=>",
        "Leftarrow" => "arrow.l.double",
        "Leftrightarrow" | "iff" => "<=>",
        "longrightarrow" => "arrow.r.long",
        "longleftarrow" => "arrow.l.long",
        "longleftrightarrow" => "arrow.l.r.long",
        "Longrightarrow" => "arrow.r.double.long",
        "Longleftarrow" => "arrow.l.double.long",
        "Longleftrightarrow" => "arrow.l.r.double.long",
        "longmapsto" => "arrow.r.long.bar",
        "mapsto" => "|->",
        "hookrightarrow" => "arrow.r.hook",
        "hookleftarrow" => "arrow.l.hook",
        "uparrow" => "arrow.t",
        "downarrow" => "arrow.b",
        "updownarrow" => "arrow.t.b",
        "Uparrow" => "arrow.t.double",
        "Downarrow" => "arrow.b.double",
        "Updownarrow" => "arrow.t.b.double",
        "nearrow" => "arrow.tr",
        "searrow" => "arrow.br",
        "swarrow" => "arrow.bl",
        "nwarrow" => "arrow.tl",
        "diamond" => "diamond.stroked.small",
        "Diamond" => "diamond.stroked",
        "lozenge" => "lozenge.stroked",
        "blacklozenge" => "lozenge.filled",
        "blackdiamond" => "diamond.filled",
        "square" | "Box" => "square.stroked",
        "blacksquare" => "square.filled",
        "triangle" | "bigtriangleup" => "triangle.stroked.t",
        "triangledown" | "bigtriangledown" => "triangle.stroked.b",
        "in" => "in",
        "notin" => "in.not",
        "subset" => "subset",
        "subseteq" => "subset.eq",
        "supset" => "supset",
        "supseteq" => "supset.eq",
        "cup" => "union",
        "cap" => "inter",
        "forall" => "forall",
        "exists" => "exists",
        "neg" | "lnot" => "not",
        "emptyset" | "varnothing" => "emptyset",
        "degree" => "degree",
        "circ" => "circle.small",
        "hbar" => "planck",
        "ell" => "ell",
        "angstrom" => "\"Å\"",
        "quad" => "quad",
        "qquad" => "wide",
        "ldots" | "dots" => "dots.h",
        "cdots" => "dots.c",
        "vdots" => "dots.v",
        "ddots" => "dots.down",
        "langle" => "chevron.l",
        "rangle" => "chevron.r",
        "lfloor" => "floor.l",
        "rfloor" => "floor.r",
        "lceil" => "ceil.l",
        "rceil" => "ceil.r",
        "lvert" | "rvert" | "vert" => "|",
        "lVert" | "rVert" | "Vert" => "‖",
        "star" => "star.op",
        "ast" => "ast.op",
        "bullet" => "bullet",
        "odot" => "dot.o",
        "oplus" => "plus.o",
        "otimes" => "times.o",
        "ominus" => "minus.o",
        "oslash" => "slash.o",
        "dagger" => "dagger",
        "ddagger" => "dagger.double",
        "Re" => "Re",
        "Im" => "Im",
        "aleph" => "aleph",
        "prime" => "prime",
        "backslash" => "backslash",

        // Greek lowercase
        "alpha" => "alpha",
        "beta" => "beta",
        "gamma" => "gamma",
        "delta" => "delta",
        "epsilon" | "varepsilon" => "epsilon",
        "zeta" => "zeta",
        "eta" => "eta",
        "theta" => "theta",
        "vartheta" => "theta.alt",
        "iota" => "iota",
        "kappa" => "kappa",
        "lambda" => "lambda",
        "mu" => "mu",
        "nu" => "nu",
        "xi" => "xi",
        "pi" => "pi",
        "varpi" => "pi.alt",
        "rho" => "rho",
        "varrho" => "rho.alt",
        "sigma" => "sigma",
        "varsigma" => "sigma.alt",
        "tau" => "tau",
        "upsilon" => "upsilon",
        "phi" | "varphi" => "phi",
        "chi" => "chi",
        "psi" => "psi",
        "omega" => "omega",

        // Greek uppercase
        "Gamma" => "Gamma",
        "Delta" => "Delta",
        "Theta" => "Theta",
        "Lambda" => "Lambda",
        "Xi" => "Xi",
        "Pi" => "Pi",
        "Sigma" => "Sigma",
        "Upsilon" => "Upsilon",
        "Phi" => "Phi",
        "Psi" => "Psi",
        "Omega" => "Omega",

        // Standard operators
        "sin" => "sin",
        "cos" => "cos",
        "tan" => "tan",
        "cot" => "cot",
        "sec" => "sec",
        "csc" => "csc",
        "arcsin" => "arcsin",
        "arccos" => "arccos",
        "arctan" => "arctan",
        "sinh" => "sinh",
        "cosh" => "cosh",
        "tanh" => "tanh",
        "exp" => "exp",
        "log" => "log",
        "ln" => "ln",
        "det" => "det",
        "max" => "max",
        "min" => "min",
        "sup" => "sup",
        "inf" => "inf",
        "arg" => "arg",
        "deg" => "deg",
        "dim" => "dim",
        "gcd" => "gcd",
        "ker" => "ker",
        "Pr" => "Pr",
        "mod" => "mod",

        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::latex_to_typst_content;

    #[test]
    fn escapes_typst_markup_outside_math() {
        let input = r#"Cost is \$100; tags #foo @bar <tag> [1] *bold* _em_ `code` \path a//b ~"#;
        let out = latex_to_typst_content(input);
        assert_eq!(
            out,
            r#"Cost is \$100; tags \#foo \@bar \<tag\> \[1\] \*bold\* \_em\_ \`code\` \\path a\//b \~"#,
        );
    }

    #[test]
    fn translates_fractions_pde_and_nested_braces() {
        let out =
            latex_to_typst_content(r"Heat: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$");
        assert_eq!(out, r"Heat: $frac(partial u, partial t) = alpha nabla^2 u$");

        let nested = latex_to_typst_content(r"$\frac{1}{1 + \frac{x}{y}}$");
        assert_eq!(nested, r"$frac(1, 1 + frac(x, y))$");
    }

    #[test]
    fn translates_integrals_roots_sums_and_limits() {
        let out = latex_to_typst_content(r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$");
        assert_eq!(
            out,
            r"$integral_0^infinity e^(-x^2) thin d x = frac(sqrt(pi), 2)$"
        );

        let root_sum = latex_to_typst_content(
            r"$\sum_{i=1}^{N} \sqrt[3]{x_i} + \prod_{k=0}^\infty \lim_{n\to\infty}$",
        );
        assert_eq!(
            root_sum,
            r"$sum_(i = 1)^(N) root(3, x_i) + product_(k = 0)^infinity lim_(n->infinity)$"
        );
    }

    #[test]
    fn translates_greek_operators_wrappers_and_units() {
        let out = latex_to_typst_content(
            r"$\alpha\beta\vartheta\varepsilon\varphi\Delta\Omega + \mathbf{F} + \text{m/s} + 10^{-3} + x_{max} + 90^\circ + \hbar\ell\angstrom$",
        );
        assert_eq!(
            out,
            r#"$alpha beta theta.alt epsilon phi Delta Omega + bold(F) + "m/s" + 10^(-3) + x_(max) + 90 degree + planck ell "Å"$"#
        );
    }

    #[test]
    fn translates_accents_delimiters_and_display_math() {
        let out = latex_to_typst_content(
            r"$$\left(\hat{x} + \bar{y} + \vec{v} + \dot{q} + \tilde{z}\right) \in \mathbb{R}$$",
        );
        assert_eq!(
            out,
            r"$display((hat(x) + macron(y) + arrow(v) + dot(q) + tilde(z)) in bb(R))$"
        );
    }

    #[test]
    fn escapes_line_start_block_markup_and_math_double_quotes() {
        assert_eq!(latex_to_typst_content("= Heading"), r"\= Heading");
        assert_eq!(latex_to_typst_content("  - bullet"), r"  \- bullet");
        assert_eq!(latex_to_typst_content("+ item"), r"\+ item");
        assert_eq!(latex_to_typst_content("/ term: desc"), r"\/ term: desc");
        assert_eq!(
            latex_to_typst_content("first\n= second\n- third\n+ fourth\n/ fifth"),
            r"first \ \= second \ \- third \ \+ fourth \ \/ fifth"
        );
        // Inline occurrences not at line start are preserved
        assert_eq!(
            latex_to_typst_content("a = b - c + d / e"),
            "a = b - c + d / e"
        );
        // Double quotes inside math spans must be escaped so Typst does not open an unclosed string
        assert_eq!(latex_to_typst_content(r#"$5"$"#), r#"$5\"$"#);
        assert_eq!(latex_to_typst_content(r#"$x^" + 5"$"#), r#"$x^\" + 5\"$"#);
    }

    #[test]
    fn translates_matrices_alphabets_overline_underline_spacing_and_operatorname() {
        assert_eq!(
            latex_to_typst_content(r"$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$"),
            r"$mat(a, b; c, d)$"
        );
        assert_eq!(
            latex_to_typst_content(r"$\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$"),
            r#"$mat(delim: "[", 1, 0; 0, 1)$"#
        );
        assert_eq!(
            latex_to_typst_content(r"$\begin{vmatrix} a & b \\ c & d \end{vmatrix}$"),
            r#"$mat(delim: "|", a, b; c, d)$"#
        );
        assert_eq!(
            latex_to_typst_content(r"$\begin{Bmatrix} x \\ y \end{Bmatrix}$"),
            r#"$mat(delim: "{", x; y)$"#
        );
        assert_eq!(
            latex_to_typst_content(
                r"$\mathbb{E}[\sqrt[3]{x}] + \mathcal{L} + \overline{a} + \underline{b} + \operatorname{Var}(X)$"
            ),
            r#"$bb(E)[root(3, x)] + cal(L) + overline(a) + underline(b) + op("Var")(X)$"#
        );
        assert_eq!(
            latex_to_typst_content(r"$a\,b\:c\;d\quad e\qquad f$"),
            r"$a thin b med c thick d quad e wide f$"
        );
        // Token separation before Typst function calls (`m\mathbf{a}` -> `m bold(a)`, NOT `mbold(a)`)
        assert_eq!(
            latex_to_typst_content(r"$\mathbf{F} = m\mathbf{a}$"),
            r"$bold(F) = m bold(a)$"
        );
        assert_eq!(
            latex_to_typst_content(r"$2\sqrt{x} + c\frac{a}{b}$"),
            r"$2 sqrt(x) + c frac(a, b)$"
        );
        // Vmatrix uses Unicode double-bar delimiter `‖` (valid in Typst 0.15.1)
        assert_eq!(
            latex_to_typst_content(r"$\begin{Vmatrix} a & b \\ c & d \end{Vmatrix}$"),
            "$mat(delim: \"‖\", a, b; c, d)$"
        );
        // Depth-aware nested matrix translation
        assert_eq!(
            latex_to_typst_content(
                r"$\begin{pmatrix} a & \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix} \\ c & d \end{pmatrix}$"
            ),
            r#"$mat(a, mat(delim: "[", 1, 2; 3, 4); c, d)$"#
        );
    }

    #[test]
    fn escapes_plain_text_with_zero_math_parsing() {
        use super::escape_typst_plain;

        assert_eq!(
            escape_typst_plain("Price: $5 to $10 #tag *bold* _em_ [x]"),
            r#"#("Price: $5 to $10 #tag *bold* _em_ [x]")"#
        );
        assert_eq!(
            escape_typst_plain("= Heading\n- item"),
            r#"#("= Heading") \ #("- item")"#
        );
        assert_eq!(
            escape_typst_plain(r#"Quotes "hi" 'ok' -- --- ... \path"#),
            r#"#("Quotes \"hi\" 'ok' -- --- ... \\path")"#
        );
    }

    #[test]
    fn translates_mhchem_ce_to_valid_typst_math() {
        assert_eq!(latex_to_typst_content(r"\ce{H2O}"), r#"$"H"_2 "O"$"#);
        assert_eq!(latex_to_typst_content(r"$\ce{H2O}$"), r#"$"H"_2 "O"$"#);
        assert_eq!(
            latex_to_typst_content(r"Water (\ce{H2O})"),
            r#"Water ($"H"_2 "O"$)"#
        );
        assert_eq!(
            latex_to_typst_content(r"$\ce{2 H2 + O2 -> 2 H2O}$"),
            r#"$2 "H"_2 + "O"_2 -> 2 "H"_2 "O"$"#
        );
        assert_eq!(latex_to_typst_content(r"$\ce{Fe^{3+}}$"), r#"$"Fe"^(3+)$"#);
        assert_eq!(
            latex_to_typst_content(r"$\ce{SO4^{2-}}$"),
            r#"$"SO"_4^(2-)$"#
        );
        assert_eq!(
            latex_to_typst_content(r"$\ce{Ca(OH)2}$"),
            r#"$"Ca"("OH")_2$"#
        );
    }

    #[test]
    fn translates_long_arrows_and_geometric_symbols_to_typst() {
        assert_eq!(
            latex_to_typst_content(r"$A \longrightarrow B$"),
            "$A arrow.r.long B$"
        );
        assert_eq!(
            latex_to_typst_content(
                r"$\diamond + \Diamond + \longleftarrow + \Longrightarrow + \odot + \ominus + \oslash$"
            ),
            "$diamond.stroked.small + diamond.stroked + arrow.l.long + arrow.r.double.long + dot.o + minus.o + slash.o$"
        );
        let all_syms = latex_to_typst_content(
            r"$\longrightarrow \longleftarrow \longleftrightarrow \Longrightarrow \Longleftarrow \Longleftrightarrow \longmapsto \mapsto \hookrightarrow \hookleftarrow \uparrow \downarrow \updownarrow \Uparrow \Downarrow \Updownarrow \nearrow \searrow \swarrow \nwarrow \diamond \Diamond \lozenge \blacklozenge \square \Box \blacksquare \triangle \bigtriangleup \triangledown \bigtriangledown \star \ast \circ \bullet \odot \oplus \otimes \ominus \oslash \dagger \ddagger$",
        );
        assert!(
            !all_syms.contains('"'),
            "all arrows/geometric commands must map to Typst math symbols, not fallback quoted text: {all_syms}"
        );
    }

    #[test]
    fn swallows_command_space_before_mathrm_and_escaped_braces_in_typst() {
        assert_eq!(
            latex_to_typst_content(r"$\Delta \mathrm{x}$"),
            latex_to_typst_content(r"$\Delta\mathrm{x}$")
        );
        assert_eq!(
            latex_to_typst_content(r"$\Delta \mathrm{x}$"),
            r#"$Delta"x"$"#
        );
        assert_eq!(
            latex_to_typst_content(r"$\Delta \{x\}$"),
            latex_to_typst_content(r"$\Delta\{x\}$")
        );
        assert_eq!(latex_to_typst_content(r"$\Delta \{x\}$"), r"$Delta\{x\}$");
        // Must NOT merge digits into an invalid Typst identifier (`Delta2`)
        assert_eq!(latex_to_typst_content(r"$\Delta 2$"), "$Delta 2$");
        // Explicit space remains intact
        assert_eq!(latex_to_typst_content(r"$\Delta\ x$"), "$Delta space x$");
    }
}
