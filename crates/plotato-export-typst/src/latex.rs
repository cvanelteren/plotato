//! LaTeX-to-Typst 0.15 markup & scientific math translator.

/// Convert arbitrary text with optional `$...$` / `$$...$$` scientific LaTeX math
/// into valid Typst 0.15 markup content.
///
/// - Outside math spans: escapes Typst markup special characters (`#`, `$`, `@`, `<`,
///   `>`, `[`, `]`, `\`, `*`, `_`, `` ` ``, `~`, and `//`/`/*`) safely so arbitrary user
///   text never causes a Typst syntax error. Handles escaped `\$` as literal `\$`.
/// - Inside `$...$` and `$$...$$`: translates scientific LaTeX math (fractions, roots,
///   integrals, sums, Greek letters, operators, accents, font wrappers, grouping braces
///   in exponents/subscripts, and auto-sized delimiters) into valid Typst 0.15 math syntax.
pub fn latex_to_typst_content(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut at_line_start = true;

    while i < len {
        if bytes[i] == b'\\' {
            at_line_start = false;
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
                ';' | ':' => push_token(out, "med", pending_space, true),
                '!' => {}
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
                push_token(out, &call, pending_space, false);
            }
            "sqrt" => {
                let opt = self.parse_optional_bracket_translated();
                let arg = self.parse_braced_arg_translated();
                let call = if let Some(n) = opt {
                    format!("root({n}, {arg})")
                } else {
                    format!("sqrt({arg})")
                };
                push_token(out, &call, pending_space, false);
            }
            "text" | "mathrm" | "textrm" | "mbox" => {
                let raw = self.parse_braced_raw();
                let quoted = typst_quoted_text(&raw);
                push_token(out, &quoted, pending_space, false);
            }
            "mathbf" | "boldsymbol" | "textbf" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("bold({arg})");
                push_token(out, &call, pending_space, false);
            }
            "mathit" | "textit" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("italic({arg})");
                push_token(out, &call, pending_space, false);
            }
            "mathsf" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("sans({arg})");
                push_token(out, &call, pending_space, false);
            }
            "mathtt" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("mono({arg})");
                push_token(out, &call, pending_space, false);
            }
            "mathbb" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("bb({arg})");
                push_token(out, &call, pending_space, false);
            }
            "mathcal" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("cal({arg})");
                push_token(out, &call, pending_space, false);
            }
            "hat" | "widehat" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("hat({arg})");
                push_token(out, &call, pending_space, false);
            }
            "bar" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("macron({arg})");
                push_token(out, &call, pending_space, false);
            }
            "vec" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("arrow({arg})");
                push_token(out, &call, pending_space, false);
            }
            "dot" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("dot({arg})");
                push_token(out, &call, pending_space, false);
            }
            "ddot" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("dot.double({arg})");
                push_token(out, &call, pending_space, false);
            }
            "tilde" | "widetilde" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("tilde({arg})");
                push_token(out, &call, pending_space, false);
            }
            "overline" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("overline({arg})");
                push_token(out, &call, pending_space, false);
            }
            "underline" => {
                let arg = self.parse_braced_arg_translated();
                let call = format!("underline({arg})");
                push_token(out, &call, pending_space, false);
            }
            "left" | "right" => {
                self.parse_delimiter(out, pending_space);
            }
            _ => {
                if let Some(sym) = lookup_latex_symbol(cmd) {
                    let is_word = sym
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '"');
                    push_token(out, sym, pending_space, is_word);
                } else {
                    let quoted = typst_quoted_text(cmd);
                    push_token(out, &quoted, pending_space, false);
                }
            }
        }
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
        "Rightarrow" => "=>",
        "Leftarrow" => "arrow.l.double",
        "Leftrightarrow" => "<=>",
        "mapsto" => "|->",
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
        "star" => "star.op",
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
}
