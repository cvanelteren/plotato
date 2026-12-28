use super::ast::*;
use super::*;

impl<'a> RichParser<'a> {
    pub(super) fn parse_seq(
        &mut self,
        stop: StopCond,
        style: MathFontStyle,
        auto_italic: bool,
        env_end_name: Option<&str>,
    ) -> (Vec<MathNode>, StopReason) {
        let mut nodes: Vec<MathNode> = Vec::new();
        let mut pending_space = false;

        while let Some(ch) = self.peek_char() {
            if ch == '}' {
                if stop == StopCond::Brace {
                    self.next_char();
                    return (nodes, StopReason::Brace);
                }
                self.next_char();
                continue;
            }

            if stop == StopCond::MatrixCell && ch == '&' {
                self.next_char();
                return (nodes, StopReason::Ampersand);
            }

            if ch.is_whitespace() {
                self.skip_whitespace();
                if !nodes.is_empty() {
                    pending_space = true;
                }
                continue;
            }

            if ch == '^' || ch == '_' {
                let is_sup = ch == '^';
                self.next_char();
                pending_space = false;
                self.skip_whitespace();
                let arg = self.parse_script_arg_node(style, auto_italic);
                attach_script(&mut nodes, is_sup, arg);
                continue;
            }

            if ch == '{' {
                self.next_char();
                let (mut inner, _) = self.parse_seq(StopCond::Brace, style, auto_italic, None);
                if !inner.is_empty() {
                    maybe_push_space(&mut nodes, &mut pending_space, style);
                    nodes.push(if inner.len() == 1 {
                        inner.pop().unwrap_or_else(|| MathNode::Row(Vec::new()))
                    } else {
                        MathNode::Row(inner)
                    });
                }
                continue;
            }

            if ch == '\\' {
                // Check matrix row break `\\`
                if stop == StopCond::MatrixCell && self.rest().starts_with(r"\\") {
                    self.pos += 2;
                    return (nodes, StopReason::RowBreak);
                }

                // Check `\end{env}`
                if let Some(expected_env) = env_end_name
                    && let Some(next_pos) = self.try_peek_end_env(expected_env)
                {
                    self.pos = next_pos;
                    return (nodes, StopReason::EndEnv);
                }

                // Check `\right<delim>` and `\middle<delim>`
                if stop == StopCond::RightDelim {
                    if let Some(delim) = self.try_consume_right_delim() {
                        return (nodes, StopReason::RightDelim(delim));
                    }
                    if let Some(delim) = self.try_consume_middle_delim() {
                        return (nodes, StopReason::MiddleDelim(delim));
                    }
                }

                // Check `\ce{...}` inside math (chemical formulas stay upright)
                if let Some((inner, next_pos)) = crate::mhchem::try_consume_ce(self.src, self.pos) {
                    self.pos = next_pos;
                    let chem = crate::mhchem::format_chem_for_math(inner);
                    let mut sub_parser = RichParser::new(&chem);
                    let (chem_nodes, _) = sub_parser.parse_seq(StopCond::End, style, false, None);
                    if !chem_nodes.is_empty() {
                        maybe_push_space(&mut nodes, &mut pending_space, style);
                        nodes.extend(chem_nodes);
                    }
                    continue;
                }

                self.parse_command_node(&mut nodes, &mut pending_space, style, auto_italic);
                continue;
            }

            self.next_char();
            maybe_push_space(&mut nodes, &mut pending_space, style);
            let char_style = if auto_italic && is_math_italic_char(ch) {
                style.with_italic()
            } else {
                style
            };
            push_text_char(&mut nodes, ch, char_style);
        }

        (nodes, StopReason::End)
    }

    fn try_peek_end_env(&self, expected: &str) -> Option<usize> {
        let rest = self.rest().strip_prefix(r"\end")?;
        if rest.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        let trimmed = rest.trim_start();
        let after_open = trimmed.strip_prefix('{')?;
        let close_idx = after_open.find('}')?;
        let env_name = after_open[..close_idx].trim();
        if env_name == expected {
            let consumed = self.rest().len() - after_open[close_idx + 1..].len();
            Some(self.pos + consumed)
        } else {
            None
        }
    }

    fn try_consume_right_delim(&mut self) -> Option<DelimKind> {
        let rest = self.rest().strip_prefix(r"\right")?;
        if rest.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        self.pos += r"\right".len();
        Some(self.parse_delim_kind())
    }

    fn try_consume_middle_delim(&mut self) -> Option<DelimKind> {
        let rest = self.rest().strip_prefix(r"\middle")?;
        if rest.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
            return None;
        }
        self.pos += r"\middle".len();
        Some(self.parse_delim_kind())
    }

    pub(super) fn parse_delim_kind(&mut self) -> DelimKind {
        self.skip_whitespace();
        match self.peek_char() {
            Some('.') => {
                self.next_char();
                DelimKind::None
            }
            Some('(') | Some(')') => {
                self.next_char();
                DelimKind::Paren
            }
            Some('[') | Some(']') => {
                self.next_char();
                DelimKind::Bracket
            }
            Some('|') => {
                self.next_char();
                DelimKind::Bar
            }
            Some('\\') => {
                self.next_char();
                match self.peek_char() {
                    Some('{') | Some('}') => {
                        self.next_char();
                        DelimKind::Brace
                    }
                    Some('|') => {
                        self.next_char();
                        DelimKind::DoubleBar
                    }
                    Some(c) if c.is_ascii_alphabetic() => {
                        let start = self.pos;
                        while let Some(n) = self.peek_char() {
                            if n.is_ascii_alphabetic() {
                                self.pos += n.len_utf8();
                            } else {
                                break;
                            }
                        }
                        match &self.src[start..self.pos] {
                            "langle" | "rangle" => DelimKind::Angle,
                            "lbrace" | "rbrace" => DelimKind::Brace,
                            "lvert" | "rvert" | "vert" => DelimKind::Bar,
                            "lVert" | "rVert" | "Vert" => DelimKind::DoubleBar,
                            "lfloor" => DelimKind::LFloor,
                            "rfloor" => DelimKind::RFloor,
                            "lceil" => DelimKind::LCeil,
                            "rceil" => DelimKind::RCeil,
                            _ => DelimKind::None,
                        }
                    }
                    _ => DelimKind::None,
                }
            }
            _ => DelimKind::None,
        }
    }

    fn parse_script_arg_node(&mut self, style: MathFontStyle, auto_italic: bool) -> MathNode {
        match self.peek_char() {
            Some('{') => {
                self.next_char();
                let (inner, _) = self.parse_seq(StopCond::Brace, style, auto_italic, None);
                collapse_nodes(inner)
            }
            Some('\\') => {
                let mut tmp = Vec::new();
                let mut dummy = false;
                self.parse_command_node(&mut tmp, &mut dummy, style, auto_italic);
                collapse_nodes(tmp)
            }
            Some('}') | None => MathNode::Row(Vec::new()),
            Some(c) => {
                self.next_char();
                let char_style = if auto_italic && is_math_italic_char(c) {
                    style.with_italic()
                } else {
                    style
                };
                MathNode::Text {
                    text: c.to_string(),
                    style: char_style,
                }
            }
        }
    }

    pub(super) fn parse_braced_or_single_node(
        &mut self,
        style: MathFontStyle,
        auto_italic: bool,
    ) -> MathNode {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            let (inner, _) = self.parse_seq(StopCond::Brace, style, auto_italic, None);
            collapse_nodes(inner)
        } else {
            self.parse_script_arg_node(style, auto_italic)
        }
    }

    pub(super) fn parse_braced_raw(&mut self) -> String {
        self.skip_whitespace();
        if self.peek_char() != Some('{') {
            return self.next_char().map(|c| c.to_string()).unwrap_or_default();
        }
        self.next_char();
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
}
