use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DelimKind {
    None,
    Paren,
    Bracket,
    Brace,
    Angle,
    Bar,
    DoubleBar,
    LFloor,
    RFloor,
    LCeil,
    RCeil,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum AccentKind {
    Hat,
    WideHat,
    Tilde,
    WideTilde,
    Bar,
    Vec,
    Dot,
    Ddot,
    Check,
    Breve,
    Acute,
    Grave,
}

#[derive(Debug, Clone)]
pub(super) enum MathNode {
    Text {
        text: String,
        style: MathFontStyle,
    },
    Space(f64),
    Row(Vec<MathNode>),
    Script {
        base: Box<MathNode>,
        sup: Option<Box<MathNode>>,
        sub: Option<Box<MathNode>>,
    },
    Frac {
        num: Box<MathNode>,
        den: Box<MathNode>,
        scale: f64,
    },
    Sqrt {
        index: Option<Box<MathNode>>,
        radicand: Box<MathNode>,
    },
    Overline(Box<MathNode>),
    Underline(Box<MathNode>),
    Accent {
        kind: AccentKind,
        base: Box<MathNode>,
    },
    Delimited {
        left: DelimKind,
        right: DelimKind,
        segments: Vec<MathNode>,
        middles: Vec<DelimKind>,
    },
    Matrix {
        left: DelimKind,
        right: DelimKind,
        rows: Vec<Vec<MathNode>>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopCond {
    End,
    Brace,
    RightDelim,
    MatrixCell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopReason {
    End,
    Brace,
    RightDelim(DelimKind),
    MiddleDelim(DelimKind),
    Ampersand,
    RowBreak,
    EndEnv,
}

pub(super) struct RichParser<'a> {
    pub(super) src: &'a str,
    pub(super) pos: usize,
}

impl<'a> RichParser<'a> {
    pub(super) fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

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
}

pub(super) fn collapse_nodes(mut nodes: Vec<MathNode>) -> MathNode {
    if nodes.len() == 1 {
        nodes.pop().unwrap_or_else(|| MathNode::Row(Vec::new()))
    } else {
        MathNode::Row(nodes)
    }
}

pub(super) fn map_node_text<F: Fn(&str) -> String + Copy>(node: MathNode, f: F) -> MathNode {
    match node {
        MathNode::Text { text, style } => MathNode::Text {
            text: f(&text),
            style,
        },
        MathNode::Row(items) => {
            MathNode::Row(items.into_iter().map(|n| map_node_text(n, f)).collect())
        }
        MathNode::Script { base, sup, sub } => MathNode::Script {
            base: Box::new(map_node_text(*base, f)),
            sup: sup.map(|s| Box::new(map_node_text(*s, f))),
            sub: sub.map(|s| Box::new(map_node_text(*s, f))),
        },
        other => other,
    }
}

pub(super) fn attach_script(nodes: &mut Vec<MathNode>, is_sup: bool, arg: MathNode) {
    if let Some(MathNode::Script { sup, sub, .. }) = nodes.last_mut() {
        if is_sup && sup.is_none() {
            *sup = Some(Box::new(arg));
            return;
        }
        if !is_sup && sub.is_none() {
            *sub = Some(Box::new(arg));
            return;
        }
    }
    let base = match nodes.pop() {
        Some(MathNode::Text { mut text, style }) if text.chars().count() > 1 => match text.pop() {
            Some(last_ch) => {
                nodes.push(MathNode::Text { text, style });
                MathNode::Text {
                    text: last_ch.to_string(),
                    style,
                }
            }
            None => MathNode::Text { text, style },
        },
        Some(n) => n,
        None => MathNode::Row(Vec::new()),
    };
    let (sup, sub) = if is_sup {
        (Some(Box::new(arg)), None)
    } else {
        (None, Some(Box::new(arg)))
    };
    nodes.push(MathNode::Script {
        base: Box::new(base),
        sup,
        sub,
    });
}

pub(super) fn maybe_push_space(
    nodes: &mut Vec<MathNode>,
    pending_space: &mut bool,
    style: MathFontStyle,
) {
    if *pending_space && !nodes.is_empty() {
        let already_space = match nodes.last() {
            Some(MathNode::Text { text, .. }) => text.ends_with(' '),
            Some(MathNode::Space(_)) => true,
            _ => false,
        };
        if !already_space {
            push_text_char(nodes, ' ', style);
        }
    }
    *pending_space = false;
}

pub(super) fn push_text_char(nodes: &mut Vec<MathNode>, ch: char, style: MathFontStyle) {
    if let Some(MathNode::Text { text, style: s }) = nodes.last_mut()
        && *s == style
    {
        text.push(ch);
        return;
    }
    let mut s = String::with_capacity(ch.len_utf8());
    s.push(ch);
    nodes.push(MathNode::Text { text: s, style });
}

pub(super) fn push_text_str(nodes: &mut Vec<MathNode>, val: &str, style: MathFontStyle) {
    if val.is_empty() {
        return;
    }
    if let Some(MathNode::Text { text, style: s }) = nodes.last_mut()
        && *s == style
    {
        text.push_str(val);
        return;
    }
    nodes.push(MathNode::Text {
        text: val.to_string(),
        style,
    });
}

/// Parse a full single line (which may mix prose, `\ce{...}`, and `$...$`/`$$...$$` spans)
/// into a sequence of [`MathNode`]s.
pub(super) fn parse_line_nodes(line: &str, base_style: MathFontStyle) -> Vec<MathNode> {
    if line.is_empty() {
        return Vec::new();
    }
    if !line.contains('$') && !line.contains('\\') {
        return vec![MathNode::Text {
            text: line.to_string(),
            style: base_style,
        }];
    }

    let mut nodes: Vec<MathNode> = Vec::new();
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    let math_base_style = if base_style.is_bold() {
        MathFontStyle::Bold
    } else {
        MathFontStyle::Normal
    };

    while i < len {
        if bytes[i] == b'\\' {
            if let Some((inner, next_idx)) = crate::mhchem::try_consume_ce(line, i) {
                let formatted = crate::mhchem::format_chem_formula(inner);
                push_text_str(&mut nodes, &formatted, math_base_style);
                i = next_idx;
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'$' {
                push_text_char(&mut nodes, '$', base_style);
                i += 2;
            } else if i + 1 < len && bytes[i + 1] == b'\\' {
                push_text_str(&mut nodes, "\\\\", base_style);
                i += 2;
            } else {
                push_text_char(&mut nodes, '\\', base_style);
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'$' {
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_off) = find_closing_double_dollar(&line[i + 2..])
            {
                let inner = &line[i + 2..i + 2 + end_off];
                let mut parser = RichParser::new(inner);
                let (math_nodes, _) = parser.parse_seq(StopCond::End, math_base_style, true, None);
                nodes.extend(math_nodes);
                i = i + 2 + end_off + 2;
                continue;
            }
            if let Some(end_off) = find_closing_dollar(&line[i + 1..]) {
                let inner = &line[i + 1..i + 1 + end_off];
                let mut parser = RichParser::new(inner);
                let (math_nodes, _) = parser.parse_seq(StopCond::End, math_base_style, true, None);
                nodes.extend(math_nodes);
                i = i + 1 + end_off + 1;
                continue;
            }
            push_text_char(&mut nodes, '$', base_style);
            i += 1;
            continue;
        }

        if let Some(ch) = line[i..].chars().next() {
            push_text_char(&mut nodes, ch, base_style);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    nodes
}
