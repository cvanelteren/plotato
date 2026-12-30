use super::ast::*;
use super::*;

impl<'a> RichParser<'a> {
    pub(super) fn parse_command_node(
        &mut self,
        nodes: &mut Vec<MathNode>,
        pending_space: &mut bool,
        style: MathFontStyle,
        auto_italic: bool,
    ) {
        self.next_char(); // consume `\`
        let Some(first) = self.peek_char() else {
            maybe_push_space(nodes, pending_space, style);
            push_text_char(nodes, '\\', style);
            return;
        };

        if !first.is_ascii_alphabetic() {
            self.next_char();
            match first {
                ',' => {
                    *pending_space = false;
                    nodes.push(MathNode::Space(0.167));
                }
                ':' => {
                    *pending_space = false;
                    nodes.push(MathNode::Space(0.222));
                }
                ';' => {
                    *pending_space = false;
                    nodes.push(MathNode::Space(0.278));
                }
                '!' => {
                    *pending_space = false;
                    nodes.push(MathNode::Space(-0.167));
                }
                ' ' => {
                    *pending_space = false;
                    nodes.push(MathNode::Space(0.333));
                }
                '\\' => {
                    *pending_space = false;
                    nodes.push(MathNode::Space(0.333));
                }
                '$' | '%' | '_' | '{' | '}' | '&' | '#' | '^' => {
                    maybe_push_space(nodes, pending_space, style);
                    push_text_char(nodes, first, style);
                }
                '|' => {
                    maybe_push_space(nodes, pending_space, style);
                    push_text_char(nodes, '‖', style);
                }
                _ => {
                    maybe_push_space(nodes, pending_space, style);
                    push_text_str(nodes, &format!("\\{first}"), style);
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

        match cmd {
            "quad" => {
                *pending_space = false;
                nodes.push(MathNode::Space(1.0));
                return;
            }
            "qquad" => {
                *pending_space = false;
                nodes.push(MathNode::Space(2.0));
                return;
            }
            "frac" | "dfrac" | "tfrac" => {
                let scale = match cmd {
                    "dfrac" => 0.86,
                    "tfrac" => 0.70,
                    _ => 0.78,
                };
                let num = self.parse_braced_or_single_node(style, auto_italic);
                let den = self.parse_braced_or_single_node(style, auto_italic);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(MathNode::Frac {
                    num: Box::new(num),
                    den: Box::new(den),
                    scale,
                });
                return;
            }
            "sqrt" => {
                self.skip_whitespace();
                let mut index = None;
                if self.peek_char() == Some('[') {
                    self.next_char();
                    let mut deg = String::new();
                    let mut depth = 0usize;
                    while let Some(c) = self.next_char() {
                        match c {
                            '{' => {
                                depth += 1;
                                deg.push(c);
                            }
                            '}' => {
                                depth = depth.saturating_sub(1);
                                deg.push(c);
                            }
                            ']' if depth == 0 => break,
                            _ => deg.push(c),
                        }
                    }
                    if !deg.trim().is_empty() {
                        let mut p = RichParser::new(deg.trim());
                        let (idx_nodes, _) = p.parse_seq(StopCond::End, style, auto_italic, None);
                        index = Some(Box::new(collapse_nodes(idx_nodes)));
                    }
                }
                let radicand = self.parse_braced_or_single_node(style, auto_italic);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(MathNode::Sqrt {
                    index,
                    radicand: Box::new(radicand),
                });
                return;
            }
            "overline" => {
                let inner = self.parse_braced_or_single_node(style, auto_italic);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(MathNode::Overline(Box::new(inner)));
                return;
            }
            "underline" => {
                let inner = self.parse_braced_or_single_node(style, auto_italic);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(MathNode::Underline(Box::new(inner)));
                return;
            }
            "hat" | "widehat" | "tilde" | "widetilde" | "bar" | "vec" | "dot" | "ddot"
            | "check" | "breve" | "acute" | "grave" => {
                let kind = match cmd {
                    "hat" => AccentKind::Hat,
                    "widehat" => AccentKind::WideHat,
                    "tilde" => AccentKind::Tilde,
                    "widetilde" => AccentKind::WideTilde,
                    "bar" => AccentKind::Bar,
                    "vec" => AccentKind::Vec,
                    "dot" => AccentKind::Dot,
                    "ddot" => AccentKind::Ddot,
                    "check" => AccentKind::Check,
                    "breve" => AccentKind::Breve,
                    "acute" => AccentKind::Acute,
                    _ => AccentKind::Grave,
                };
                let base = self.parse_braced_or_single_node(style, auto_italic);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(MathNode::Accent {
                    kind,
                    base: Box::new(base),
                });
                return;
            }
            "text" | "textrm" | "mbox" => {
                let raw = self.parse_braced_raw();
                if !raw.is_empty() {
                    maybe_push_space(nodes, pending_space, MathFontStyle::Normal);
                    push_text_str(nodes, &raw, MathFontStyle::Normal);
                }
                return;
            }
            "textbf" => {
                let raw = self.parse_braced_raw();
                if !raw.is_empty() {
                    maybe_push_space(nodes, pending_space, MathFontStyle::Bold);
                    push_text_str(nodes, &raw, MathFontStyle::Bold);
                }
                return;
            }
            "textit" => {
                let raw = self.parse_braced_raw();
                if !raw.is_empty() {
                    maybe_push_space(nodes, pending_space, MathFontStyle::Italic);
                    push_text_str(nodes, &raw, MathFontStyle::Italic);
                }
                return;
            }
            "mathrm" | "operatorname" => {
                let inner = self.parse_braced_or_single_node(MathFontStyle::Normal, false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(inner);
                return;
            }
            "mathbf" => {
                let inner = self.parse_braced_or_single_node(MathFontStyle::Bold, false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(inner);
                return;
            }
            "boldsymbol" => {
                let inner = self.parse_braced_or_single_node(style.with_bold(), auto_italic);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(inner);
                return;
            }
            "mathit" => {
                let inner = self.parse_braced_or_single_node(style.with_italic(), false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(inner);
                return;
            }
            "mathsf" => {
                let inner = self.parse_braced_or_single_node(MathFontStyle::Sans, false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(inner);
                return;
            }
            "mathtt" => {
                let inner = self.parse_braced_or_single_node(MathFontStyle::Mono, false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(inner);
                return;
            }
            "mathbb" => {
                let inner = self.parse_braced_or_single_node(MathFontStyle::Normal, false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(map_node_text(inner, to_blackboard_bold));
                return;
            }
            "mathcal" => {
                let inner = self.parse_braced_or_single_node(MathFontStyle::Normal, false);
                maybe_push_space(nodes, pending_space, style);
                nodes.push(map_node_text(inner, to_calligraphic));
                return;
            }
            "left" => {
                let left = self.parse_delim_kind();
                let mut segments = Vec::new();
                let mut middles = Vec::new();
                let right = loop {
                    let (seg_nodes, reason) =
                        self.parse_seq(StopCond::RightDelim, style, auto_italic, None);
                    segments.push(collapse_nodes(seg_nodes));
                    match reason {
                        StopReason::MiddleDelim(md) => {
                            middles.push(md);
                        }
                        StopReason::RightDelim(rd) => break rd,
                        _ => break DelimKind::None,
                    }
                };
                maybe_push_space(nodes, pending_space, style);
                nodes.push(MathNode::Delimited {
                    left,
                    right,
                    segments,
                    middles,
                });
                return;
            }
            "right" => {
                // Stray unmatched `\right`: consume its delimiter gracefully.
                let _ = self.parse_delim_kind();
                return;
            }
            "middle" => {
                let d = self.parse_delim_kind();
                let sym = match d {
                    DelimKind::Bar => "|",
                    DelimKind::DoubleBar => "‖",
                    DelimKind::Paren => "(",
                    DelimKind::Bracket => "[",
                    DelimKind::Brace => "{",
                    DelimKind::Angle => "⟨",
                    DelimKind::LFloor => "⌊",
                    DelimKind::RFloor => "⌋",
                    DelimKind::LCeil => "⌈",
                    DelimKind::RCeil => "⌉",
                    DelimKind::None => "",
                };
                if !sym.is_empty() {
                    maybe_push_space(nodes, pending_space, style);
                    push_text_str(nodes, sym, style);
                }
                return;
            }
            "begin" => {
                let env_name = self.parse_braced_raw();
                let env = env_name.trim();
                let delims = match env {
                    "pmatrix" => Some((DelimKind::Paren, DelimKind::Paren)),
                    "bmatrix" => Some((DelimKind::Bracket, DelimKind::Bracket)),
                    "vmatrix" => Some((DelimKind::Bar, DelimKind::Bar)),
                    "Bmatrix" => Some((DelimKind::Brace, DelimKind::Brace)),
                    "Vmatrix" => Some((DelimKind::DoubleBar, DelimKind::DoubleBar)),
                    "matrix" | "smallmatrix" => Some((DelimKind::None, DelimKind::None)),
                    _ => None,
                };
                if let Some((left, right)) = delims {
                    let mut rows: Vec<Vec<MathNode>> = Vec::new();
                    let mut current_row: Vec<MathNode> = Vec::new();
                    loop {
                        let (cell_nodes, reason) =
                            self.parse_seq(StopCond::MatrixCell, style, auto_italic, Some(env));
                        match reason {
                            StopReason::Ampersand => {
                                current_row.push(collapse_nodes(cell_nodes));
                            }
                            StopReason::RowBreak => {
                                current_row.push(collapse_nodes(cell_nodes));
                                rows.push(std::mem::take(&mut current_row));
                            }
                            StopReason::EndEnv | StopReason::End => {
                                if !cell_nodes.is_empty() || !current_row.is_empty() {
                                    current_row.push(collapse_nodes(cell_nodes));
                                    rows.push(current_row);
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                    maybe_push_space(nodes, pending_space, style);
                    nodes.push(MathNode::Matrix { left, right, rows });
                    return;
                }
            }
            _ => {}
        }

        // Other accents (check, breve, acute, grave, mathring)
        if let Some(combining) = lookup_accent_mark(cmd) {
            let base = self.parse_braced_or_single_node(style, auto_italic);
            maybe_push_space(nodes, pending_space, style);
            nodes.push(map_node_text(base, |s| {
                apply_combining_accent(s, combining)
            }));
            return;
        }

        maybe_push_space(nodes, pending_space, style);
        if let Some(sym) = lookup_latex_symbol(cmd) {
            if is_upright_math_function(cmd) {
                push_text_str(nodes, sym, style);
            } else {
                for ch in sym.chars() {
                    let cs = if auto_italic && is_math_italic_char(ch) {
                        style.with_italic()
                    } else {
                        style
                    };
                    push_text_char(nodes, ch, cs);
                }
            }
            self.pos += command_terminating_space_len(cmd, self.rest());
        } else {
            push_text_str(nodes, &format!("\\{cmd}"), style);
        }
    }
}
