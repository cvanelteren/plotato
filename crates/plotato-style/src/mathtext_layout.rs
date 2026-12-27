//! 2D scientific mathtext AST parser and metric-aware layout engine.
//!
//! Computes exact glyph positions and vector stroke primitives (`Rule`, `Polyline`, `Dot`)
//! using [`crate::measure_plain_run_width`] so `plotato-layout` and all renderers (SVG, PDF,
//! WGPU/CPU) share one single source of truth for:
//! - Fractions (`\frac`, `\dfrac`, `\tfrac`)
//! - Radicals (`\sqrt{expr}`, `\sqrt[n]{expr}`) with exact vinculum overbars
//! - Over/under bars (`\overline`, `\underline`) and accents (`\hat`, `\tilde`, `\bar`,
//!   `\vec`, `\dot`, `\ddot`, `\widehat`, `\widetilde`)
//! - Inline matrices (`pmatrix`, `bmatrix`, `vmatrix`, `Bmatrix`, `Vmatrix`, `matrix`)
//! - Extensible delimiters (`\left...\right` with `( ) [ ] \{ \} \langle \rangle | \| .`)
//! - Math alphabets (`\mathbf`, `\mathrm`, `\text`, `\textrm`, `\operatorname`, `\mathit`,
//!   `\mathsf`, `\mathtt`, `\mathbb`, `\mathcal`)
//! - Exact horizontal spacing (`\,`, `\:`, `\;`, `\!`, `\quad`, `\qquad`, `\ `)

use crate::mathtext::{
    apply_combining_accent, command_terminating_space_len, find_closing_dollar,
    find_closing_double_dollar, is_math_italic_char, is_upright_math_function, lookup_accent_mark,
    lookup_latex_symbol, to_blackboard_bold, to_calligraphic,
};
use crate::theme::DEFAULT_LINESPACING;

/// Font style of a positioned span in a 2D [`MathLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MathFontStyle {
    Normal,
    Bold,
    Italic,
    BoldItalic,
    Sans,
    Mono,
}

impl MathFontStyle {
    #[inline]
    pub fn is_bold(self) -> bool {
        matches!(self, Self::Bold | Self::BoldItalic)
    }

    #[inline]
    pub fn is_italic(self) -> bool {
        matches!(self, Self::Italic | Self::BoldItalic)
    }

    #[inline]
    pub fn with_bold(self) -> Self {
        match self {
            Self::Italic | Self::BoldItalic => Self::BoldItalic,
            _ => Self::Bold,
        }
    }

    #[inline]
    pub fn with_italic(self) -> Self {
        match self {
            Self::Bold | Self::BoldItalic => Self::BoldItalic,
            _ => Self::Italic,
        }
    }
}

/// A single positioned text span inside a [`MathLineLayout`].
///
/// Coordinates are in typographic points (`pt`), relative to the line's left edge (`x = 0`)
/// and the line's main typographic baseline (`y = 0`, positive `y` points downward).
#[derive(Debug, Clone, PartialEq)]
pub struct MathSpan {
    pub text: String,
    pub x_pt: f64,
    pub baseline_y_pt: f64,
    pub font_size_pt: f64,
    pub font_style: MathFontStyle,
}

/// Geometric primitive emitted by 2D mathtext layout (fraction bars, radical hooks & overbars,
/// overline/underline rules, wide accents, and extensible delimiters).
///
/// Coordinates are in typographic points (`pt`), relative to `(line_left_x, line_baseline_y)`
/// with positive `y` pointing downward.
#[derive(Debug, Clone, PartialEq)]
pub enum MathPrimitive {
    /// Horizontal bar (fraction vinculum, radical overbar, `\overline`, `\underline`, `\bar`).
    Rule {
        x0: f64,
        y: f64,
        x1: f64,
        thickness: f64,
    },
    /// Open stroked polyline (radical check hook, `\widehat`, `\widetilde`, `\vec`, delimiters).
    Polyline {
        points: Vec<(f64, f64)>,
        stroke_width: f64,
    },
    /// Filled dot (`\dot`, `\ddot`).
    Dot { cx: f64, cy: f64, radius: f64 },
}

/// A single laid-out line of rich mathtext.
#[derive(Debug, Clone, PartialEq)]
pub struct MathLineLayout {
    pub spans: Vec<MathSpan>,
    pub primitives: Vec<MathPrimitive>,
    pub width_pt: f64,
    /// Distance above the baseline (`y = 0`), positive upward.
    pub ascent_pt: f64,
    /// Distance below the baseline (`y = 0`), positive downward.
    pub descent_pt: f64,
}

/// Multi-line laid-out rich mathtext block.
#[derive(Debug, Clone, PartialEq)]
pub struct MathLayout {
    pub lines: Vec<MathLineLayout>,
    pub width_pt: f64,
    pub height_pt: f64,
    /// Baseline y-coordinate of each line relative to the block's vertical center (`y = 0`),
    /// positive downward.
    pub line_baselines_pt: Vec<f64>,
}

/// Fast check for whether `input` contains rich 2D mathtext constructs that benefit from
/// [`layout_mathtext`] (fractions, radicals, over/under bars, wide accents, matrices,
/// extensible `\left...\right` delimiters, font-style alphabets, or explicit TeX spacing).
///
/// Plain text and simple Greek/script/combining-accent expressions return `false` so existing
/// single-element `<text>`/`<tspan>` fast paths stay untouched.
pub fn has_rich_mathtext(input: &str) -> bool {
    if !input.contains('$') || !input.contains('\\') {
        return false;
    }
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] == b'\\' {
            if let Some(next_ch) = input.get(i + 1..).and_then(|t| t.chars().next()) {
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'$' {
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_off) = find_closing_double_dollar(&input[i + 2..])
            {
                if span_has_rich_construct(&input[i + 2..i + 2 + end_off]) {
                    return true;
                }
                i = i + 2 + end_off + 2;
                continue;
            }
            if let Some(end_off) = find_closing_dollar(&input[i + 1..]) {
                if span_has_rich_construct(&input[i + 1..i + 1 + end_off]) {
                    return true;
                }
                i = i + 1 + end_off + 1;
                continue;
            }
        }
        i += input[i..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

fn span_has_rich_construct(math: &str) -> bool {
    let bytes = math.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] != b'\\' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= len {
            break;
        }
        let b = bytes[i];
        if !b.is_ascii_alphabetic() {
            if matches!(b, b',' | b':' | b';' | b'!') {
                return true;
            }
            i += 1;
            continue;
        }
        let start = i;
        while i < len && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let cmd = &math[start..i];
        if matches!(
            cmd,
            "frac"
                | "dfrac"
                | "tfrac"
                | "sqrt"
                | "overline"
                | "underline"
                | "hat"
                | "widehat"
                | "tilde"
                | "widetilde"
                | "bar"
                | "dot"
                | "ddot"
                | "vec"
                | "check"
                | "breve"
                | "acute"
                | "grave"
                | "begin"
                | "left"
                | "right"
                | "mathbf"
                | "boldsymbol"
                | "textbf"
                | "mathit"
                | "textit"
                | "mathsf"
                | "mathtt"
                | "quad"
                | "qquad"
        ) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DelimKind {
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
enum AccentKind {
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
enum MathNode {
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
enum StopCond {
    End,
    Brace,
    RightDelim,
    MatrixCell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopReason {
    End,
    Brace,
    RightDelim(DelimKind),
    MiddleDelim(DelimKind),
    Ampersand,
    RowBreak,
    EndEnv,
}

struct RichParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> RichParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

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

    fn parse_seq(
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

    fn parse_delim_kind(&mut self) -> DelimKind {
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

    fn parse_braced_or_single_node(&mut self, style: MathFontStyle, auto_italic: bool) -> MathNode {
        self.skip_whitespace();
        if self.peek_char() == Some('{') {
            self.next_char();
            let (inner, _) = self.parse_seq(StopCond::Brace, style, auto_italic, None);
            collapse_nodes(inner)
        } else {
            self.parse_script_arg_node(style, auto_italic)
        }
    }

    fn parse_braced_raw(&mut self) -> String {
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

    fn parse_command_node(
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
                '$' | '%' | '_' | '{' | '}' | '&' | '#' | '|' | '^' => {
                    maybe_push_space(nodes, pending_space, style);
                    push_text_char(nodes, first, style);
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

fn collapse_nodes(mut nodes: Vec<MathNode>) -> MathNode {
    if nodes.len() == 1 {
        nodes.pop().unwrap_or_else(|| MathNode::Row(Vec::new()))
    } else {
        MathNode::Row(nodes)
    }
}

fn map_node_text<F: Fn(&str) -> String + Copy>(node: MathNode, f: F) -> MathNode {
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

fn attach_script(nodes: &mut Vec<MathNode>, is_sup: bool, arg: MathNode) {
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

fn maybe_push_space(nodes: &mut Vec<MathNode>, pending_space: &mut bool, style: MathFontStyle) {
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

fn push_text_char(nodes: &mut Vec<MathNode>, ch: char, style: MathFontStyle) {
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

fn push_text_str(nodes: &mut Vec<MathNode>, val: &str, style: MathFontStyle) {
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
fn parse_line_nodes(line: &str, base_style: MathFontStyle) -> Vec<MathNode> {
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

struct BoxLayout {
    spans: Vec<MathSpan>,
    primitives: Vec<MathPrimitive>,
    width: f64,
    ascent: f64,
    descent: f64,
}

impl BoxLayout {
    fn empty() -> Self {
        Self {
            spans: Vec::new(),
            primitives: Vec::new(),
            width: 0.0,
            ascent: 0.0,
            descent: 0.0,
        }
    }

    fn merge_shifted(&mut self, child: BoxLayout, dx: f64, dy: f64) {
        for mut s in child.spans {
            s.x_pt += dx;
            s.baseline_y_pt += dy;
            self.spans.push(s);
        }
        for p in child.primitives {
            self.primitives.push(shift_primitive(p, dx, dy));
        }
        if child.ascent > 0.0 || child.descent > 0.0 {
            self.ascent = self.ascent.max(child.ascent - dy);
            self.descent = self.descent.max(child.descent + dy);
        }
    }
}

fn shift_primitive(p: MathPrimitive, dx: f64, dy: f64) -> MathPrimitive {
    match p {
        MathPrimitive::Rule {
            x0,
            y,
            x1,
            thickness,
        } => MathPrimitive::Rule {
            x0: x0 + dx,
            y: y + dy,
            x1: x1 + dx,
            thickness,
        },
        MathPrimitive::Polyline {
            mut points,
            stroke_width,
        } => {
            for (px, py) in &mut points {
                *px += dx;
                *py += dy;
            }
            MathPrimitive::Polyline {
                points,
                stroke_width,
            }
        }
        MathPrimitive::Dot { cx, cy, radius } => MathPrimitive::Dot {
            cx: cx + dx,
            cy: cy + dy,
            radius,
        },
    }
}

struct LayoutCtx<'a> {
    base_fs: f64,
    base_bold: bool,
    font_family: &'a str,
}

impl<'a> LayoutCtx<'a> {
    fn measure_text(&self, text: &str, fs: f64, style: MathFontStyle) -> f64 {
        let bold = self.base_bold || style.is_bold();
        let italic = style.is_italic();
        let family = match style {
            MathFontStyle::Mono => "DejaVu Sans Mono, monospace",
            MathFontStyle::Sans => "sans-serif",
            _ => self.font_family,
        };
        crate::measure_plain_run_width(text, fs, bold, italic, family)
    }

    fn layout_node(&self, node: &MathNode, fs: f64) -> BoxLayout {
        match node {
            MathNode::Text { text, style } => {
                if text.is_empty() {
                    return BoxLayout::empty();
                }
                let eff_style = if self.base_bold {
                    style.with_bold()
                } else {
                    *style
                };
                let w = self.measure_text(text, fs, eff_style);
                BoxLayout {
                    spans: vec![MathSpan {
                        text: text.clone(),
                        x_pt: 0.0,
                        baseline_y_pt: 0.0,
                        font_size_pt: fs,
                        font_style: eff_style,
                    }],
                    primitives: Vec::new(),
                    width: w,
                    ascent: 0.76 * fs,
                    descent: 0.24 * fs,
                }
            }
            MathNode::Space(em) => BoxLayout {
                spans: Vec::new(),
                primitives: Vec::new(),
                width: em * fs,
                ascent: 0.0,
                descent: 0.0,
            },
            MathNode::Row(items) => self.layout_row(items, fs),
            MathNode::Script { base, sup, sub } => {
                let mut out = self.layout_node(base, fs);
                let base_w = out.width;
                let base_asc = out.ascent.max(0.72 * fs);
                let base_desc = out.descent.max(0.20 * fs);
                let script_fs = (fs * 0.70).max(0.45 * self.base_fs).max(1.0);
                let mut extra_w = 0.0_f64;

                if let Some(sup_node) = sup {
                    let sup_box = self.layout_node(sup_node, script_fs);
                    extra_w = extra_w.max(sup_box.width);
                    let sup_dy = -(base_asc - 0.34 * fs).max(0.32 * fs);
                    out.merge_shifted(sup_box, base_w, sup_dy);
                }
                if let Some(sub_node) = sub {
                    let sub_box = self.layout_node(sub_node, script_fs);
                    extra_w = extra_w.max(sub_box.width);
                    let sub_dy = (base_desc + 0.06 * fs).max(0.24 * fs);
                    out.merge_shifted(sub_box, base_w, sub_dy);
                }
                out.width = base_w + extra_w;
                out
            }
            MathNode::Frac { num, den, scale } => {
                let child_fs = (fs * *scale).max(0.50 * self.base_fs).max(1.0);
                let num_box = self.layout_node(num, child_fs);
                let den_box = self.layout_node(den, child_fs);
                let axis_y = -0.28 * fs;
                let thick = (0.058 * fs).max(0.55);
                let gap = (0.14 * fs).max(1.0);
                let side_pad = 0.10 * fs;
                let bar_w = num_box.width.max(den_box.width) + 0.16 * fs;

                let mut out = BoxLayout::empty();
                let num_dx = side_pad + 0.5 * (bar_w - num_box.width);
                let num_dy = axis_y - 0.5 * thick - gap - num_box.descent;
                let den_dx = side_pad + 0.5 * (bar_w - den_box.width);
                let den_dy = axis_y + 0.5 * thick + gap + den_box.ascent;

                out.merge_shifted(num_box, num_dx, num_dy);
                out.merge_shifted(den_box, den_dx, den_dy);
                out.primitives.push(MathPrimitive::Rule {
                    x0: side_pad,
                    y: axis_y,
                    x1: side_pad + bar_w,
                    thickness: thick,
                });
                out.width = bar_w + 2.0 * side_pad;
                out
            }
            MathNode::Sqrt { index, radicand } => {
                let rad_box = self.layout_node(radicand, fs);
                let thick = (0.058 * fs).max(0.55);
                let rad_asc = rad_box.ascent.max(0.76 * fs);
                let rad_desc = rad_box.descent.max(0.20 * fs);
                let top_y = -(rad_asc + 0.16 * fs);
                let bot_y = (rad_desc + 0.04 * fs).max(0.20 * fs);
                let h = (bot_y - top_y).max(fs);
                let hook_w = (0.56 * fs).max((0.26 * h).min(0.95 * fs));
                let pad_left_rad = 0.06 * fs;
                let pad_right = 0.10 * fs;

                let mut out = BoxLayout::empty();
                let mut hook_x0 = 0.04 * fs;

                if let Some(idx_node) = index {
                    let idx_fs = (fs * 0.56).max(0.45 * self.base_fs).max(1.0);
                    let idx_box = self.layout_node(idx_node, idx_fs);
                    let notch_y = bot_y - 0.44 * h;
                    let idx_dy = notch_y - 0.14 * fs - idx_box.descent;
                    let ideal_idx_x = hook_x0 + 0.30 * hook_w - idx_box.width;
                    if ideal_idx_x < 0.0 {
                        hook_x0 -= ideal_idx_x;
                    }
                    let idx_x = (hook_x0 + 0.30 * hook_w - idx_box.width).max(0.0);
                    out.merge_shifted(idx_box, idx_x, idx_dy);
                }

                let mid_y = bot_y - 0.40 * h;
                let hook_right_x = hook_x0 + hook_w;
                let bar_end_x = hook_right_x + pad_left_rad + rad_box.width + pad_right;

                // Radical check hook polyline
                out.primitives.push(MathPrimitive::Polyline {
                    points: vec![
                        (hook_x0, mid_y),
                        (hook_x0 + 0.16 * hook_w, mid_y - 0.07 * fs),
                        (hook_x0 + 0.44 * hook_w, bot_y),
                        (hook_right_x, top_y),
                    ],
                    stroke_width: thick,
                });
                // Exact horizontal vinculum overbar spanning the measured radicand
                out.primitives.push(MathPrimitive::Rule {
                    x0: hook_right_x - 0.25 * thick,
                    y: top_y,
                    x1: bar_end_x,
                    thickness: thick,
                });

                out.merge_shifted(rad_box, hook_right_x + pad_left_rad, 0.0);
                out.ascent = out.ascent.max((-top_y) + 0.5 * thick + 0.04 * fs);
                out.descent = out.descent.max(bot_y + 0.5 * thick);
                out.width = bar_end_x + 0.04 * fs;
                out
            }
            MathNode::Overline(inner) => {
                let mut out = self.layout_node(inner, fs);
                let thick = (0.058 * fs).max(0.55);
                let y = -(out.ascent.max(0.76 * fs) + 0.13 * fs);
                out.primitives.push(MathPrimitive::Rule {
                    x0: 0.0,
                    y,
                    x1: out.width.max(0.35 * fs),
                    thickness: thick,
                });
                out.ascent = out.ascent.max((-y) + 0.5 * thick + 0.04 * fs);
                out
            }
            MathNode::Underline(inner) => {
                let mut out = self.layout_node(inner, fs);
                let thick = (0.058 * fs).max(0.55);
                let y = out.descent.max(0.20 * fs) + 0.13 * fs;
                out.primitives.push(MathPrimitive::Rule {
                    x0: 0.0,
                    y,
                    x1: out.width.max(0.35 * fs),
                    thickness: thick,
                });
                out.descent = out.descent.max(y + 0.5 * thick + 0.04 * fs);
                out
            }
            MathNode::Accent { kind, base } => {
                let mut out = self.layout_node(base, fs);
                let thick = (0.055 * fs).max(0.55);
                let base_w = out.width.max(0.36 * fs);
                let base_italic =
                    !out.spans.is_empty() && out.spans.iter().all(|s| s.font_style.is_italic());
                let italic_shift = if base_italic { 0.07 * fs } else { 0.0 };
                let cx = 0.5 * base_w + italic_shift;
                let short_x_height = !out.spans.is_empty()
                    && out.primitives.is_empty()
                    && out.spans.iter().all(|s| {
                        !s.text.is_empty()
                            && s.text.chars().all(|c| {
                                matches!(
                                    c,
                                    'a' | 'c'
                                        | 'e'
                                        | 'g'
                                        | 'm'
                                        | 'n'
                                        | 'o'
                                        | 'p'
                                        | 'q'
                                        | 'r'
                                        | 's'
                                        | 'u'
                                        | 'v'
                                        | 'w'
                                        | 'x'
                                        | 'y'
                                        | 'z'
                                        | 'α'
                                        | 'ε'
                                        | 'η'
                                        | 'ι'
                                        | 'κ'
                                        | 'μ'
                                        | 'ν'
                                        | 'ο'
                                        | 'π'
                                        | 'ρ'
                                        | 'σ'
                                        | 'τ'
                                        | 'υ'
                                        | 'ω'
                                )
                            })
                    });
                let base_top = if short_x_height {
                    0.56 * fs
                } else {
                    out.ascent.max(0.76 * fs)
                };
                let ay = -(base_top + 0.07 * fs);
                let is_wide = matches!(kind, AccentKind::WideHat | AccentKind::WideTilde);
                let acc_w = if is_wide {
                    base_w.max(0.52 * fs)
                } else {
                    (0.50 * fs).min(base_w * 0.92).max(0.32 * fs)
                };

                match kind {
                    AccentKind::Hat | AccentKind::WideHat => {
                        let h = if is_wide {
                            (0.18 * fs).max((0.12 * acc_w).min(0.28 * fs))
                        } else {
                            0.16 * fs
                        };
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![
                                (cx - 0.5 * acc_w, ay),
                                (cx, ay - h),
                                (cx + 0.5 * acc_w, ay),
                            ],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Check => {
                        let h = 0.16 * fs;
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![
                                (cx - 0.5 * acc_w, ay - h),
                                (cx, ay),
                                (cx + 0.5 * acc_w, ay - h),
                            ],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Breve => {
                        let h = 0.14 * fs;
                        let n = 7usize;
                        let mut pts = Vec::with_capacity(n);
                        for k in 0..n {
                            let t = k as f64 / (n - 1) as f64;
                            let u = 2.0 * t - 1.0;
                            let px = cx + 0.5 * acc_w * u;
                            let py = ay - h * u * u;
                            pts.push((px, py));
                        }
                        out.primitives.push(MathPrimitive::Polyline {
                            points: pts,
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Acute => {
                        let h = 0.16 * fs;
                        let w = (0.28 * fs).min(0.6 * acc_w);
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![(cx - 0.35 * w, ay), (cx + 0.65 * w, ay - h)],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Grave => {
                        let h = 0.16 * fs;
                        let w = (0.28 * fs).min(0.6 * acc_w);
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![(cx - 0.65 * w, ay - h), (cx + 0.35 * w, ay)],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(ay - h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Tilde | AccentKind::WideTilde => {
                        let amp = (0.055 * fs).max(0.5);
                        let mid_y = ay - amp;
                        let n = 9usize;
                        let mut pts = Vec::with_capacity(n);
                        for k in 0..n {
                            let t = k as f64 / (n - 1) as f64;
                            let px = cx - 0.5 * acc_w + t * acc_w;
                            let py = mid_y - amp * (std::f64::consts::TAU * t).sin();
                            pts.push((px, py));
                        }
                        out.primitives.push(MathPrimitive::Polyline {
                            points: pts,
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(mid_y - amp) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Bar => {
                        let by = ay - 0.04 * fs;
                        out.primitives.push(MathPrimitive::Rule {
                            x0: cx - 0.5 * acc_w,
                            y: by,
                            x1: cx + 0.5 * acc_w,
                            thickness: thick,
                        });
                        out.ascent = out.ascent.max((-by) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Vec => {
                        let vy = ay - 0.09 * fs;
                        let x0 = cx - 0.5 * acc_w;
                        let x1 = cx + 0.5 * acc_w;
                        let head = (0.14 * fs).min(0.35 * acc_w);
                        let head_h = 0.08 * fs;
                        out.primitives.push(MathPrimitive::Rule {
                            x0,
                            y: vy,
                            x1,
                            thickness: thick,
                        });
                        out.primitives.push(MathPrimitive::Polyline {
                            points: vec![
                                (x1 - head, vy - head_h),
                                (x1, vy),
                                (x1 - head, vy + head_h),
                            ],
                            stroke_width: thick,
                        });
                        out.ascent = out.ascent.max(-(vy - head_h) + 0.5 * thick + 0.04 * fs);
                    }
                    AccentKind::Dot => {
                        let r = (0.068 * fs).max(0.65);
                        let cy = ay - r;
                        out.primitives
                            .push(MathPrimitive::Dot { cx, cy, radius: r });
                        out.ascent = out.ascent.max(-(cy - r) + 0.04 * fs);
                    }
                    AccentKind::Ddot => {
                        let r = (0.065 * fs).max(0.60);
                        let cy = ay - r;
                        let sep = (0.14 * fs).min(0.35 * base_w);
                        out.primitives.push(MathPrimitive::Dot {
                            cx: cx - sep,
                            cy,
                            radius: r,
                        });
                        out.primitives.push(MathPrimitive::Dot {
                            cx: cx + sep,
                            cy,
                            radius: r,
                        });
                        out.ascent = out.ascent.max(-(cy - r) + 0.04 * fs);
                    }
                }
                out
            }
            MathNode::Delimited {
                left,
                right,
                segments,
                middles,
            } => {
                let seg_boxes: Vec<BoxLayout> = segments
                    .iter()
                    .map(|seg| self.layout_node(seg, fs))
                    .collect();
                let axis_y = -0.28 * fs;
                let max_asc = seg_boxes.iter().map(|b| b.ascent).fold(0.0_f64, f64::max);
                let max_desc = seg_boxes.iter().map(|b| b.descent).fold(0.0_f64, f64::max);
                let half_above = (max_asc + axis_y).max(0.55 * fs);
                let half_below = (max_desc - axis_y).max(0.55 * fs);
                let half_h = half_above.max(half_below) + 0.06 * fs;
                let top_y = axis_y - half_h;
                let bot_y = axis_y + half_h;

                let mut out = BoxLayout::empty();
                let mut pen_x = 0.0_f64;
                if *left != DelimKind::None {
                    pen_x +=
                        emit_delimiter(*left, false, pen_x, top_y, bot_y, fs, &mut out.primitives);
                    pen_x += 0.06 * fs;
                }
                for (idx, seg_box) in seg_boxes.into_iter().enumerate() {
                    let sw = seg_box.width;
                    out.merge_shifted(seg_box, pen_x, 0.0);
                    pen_x += sw;
                    if let Some(&mid_delim) = middles.get(idx)
                        && mid_delim != DelimKind::None
                    {
                        pen_x += 0.10 * fs;
                        pen_x += emit_delimiter(
                            mid_delim,
                            false,
                            pen_x,
                            top_y,
                            bot_y,
                            fs,
                            &mut out.primitives,
                        );
                        pen_x += 0.10 * fs;
                    }
                }
                if *right != DelimKind::None {
                    pen_x += 0.06 * fs;
                    pen_x +=
                        emit_delimiter(*right, true, pen_x, top_y, bot_y, fs, &mut out.primitives);
                }
                out.ascent = out.ascent.max(-top_y + 0.04 * fs);
                out.descent = out.descent.max(bot_y + 0.04 * fs);
                out.width = pen_x;
                out
            }
            MathNode::Matrix { left, right, rows } => {
                let cell_fs = (fs * 0.80).max(0.50 * self.base_fs).max(1.0);
                let n_rows = rows.len();
                let n_cols = rows.iter().map(Vec::len).max().unwrap_or(0);
                if n_rows == 0 || n_cols == 0 {
                    return BoxLayout::empty();
                }

                let mut laid_rows: Vec<Vec<BoxLayout>> = Vec::with_capacity(n_rows);
                let mut col_w = vec![0.0_f64; n_cols];
                let mut row_asc = vec![0.74 * cell_fs; n_rows];
                let mut row_desc = vec![0.24 * cell_fs; n_rows];

                for (r, row) in rows.iter().enumerate() {
                    let mut laid_row = Vec::with_capacity(row.len());
                    for (c, cell) in row.iter().enumerate() {
                        let b = self.layout_node(cell, cell_fs);
                        col_w[c] = col_w[c].max(b.width);
                        row_asc[r] = row_asc[r].max(b.ascent);
                        row_desc[r] = row_desc[r].max(b.descent);
                        laid_row.push(b);
                    }
                    laid_rows.push(laid_row);
                }

                let col_gap = 0.55 * fs;
                let row_gap = 0.24 * fs;
                let total_inner_w: f64 =
                    col_w.iter().sum::<f64>() + (n_cols.saturating_sub(1) as f64) * col_gap;
                let total_inner_h: f64 = (0..n_rows).map(|r| row_asc[r] + row_desc[r]).sum::<f64>()
                    + (n_rows.saturating_sub(1) as f64) * row_gap;

                let axis_y = -0.28 * fs;
                let top_content_y = axis_y - 0.5 * total_inner_h;
                let delim_pad_y = 0.12 * fs;
                let top_y = top_content_y - delim_pad_y;
                let bot_y = axis_y + 0.5 * total_inner_h + delim_pad_y;

                let mut out = BoxLayout::empty();
                let mut pen_x = 0.06 * fs;
                if *left != DelimKind::None {
                    pen_x +=
                        emit_delimiter(*left, false, pen_x, top_y, bot_y, fs, &mut out.primitives);
                    pen_x += 0.14 * fs;
                }

                let mut cur_y = top_content_y;
                for (r, laid_row) in laid_rows.into_iter().enumerate() {
                    let baseline_y = cur_y + row_asc[r];
                    let mut cx = pen_x;
                    for (c, cell_box) in laid_row.into_iter().enumerate() {
                        let dx = cx + 0.5 * (col_w[c] - cell_box.width);
                        out.merge_shifted(cell_box, dx, baseline_y);
                        cx += col_w[c] + col_gap;
                    }
                    cur_y += row_asc[r] + row_desc[r] + row_gap;
                }

                pen_x += total_inner_w;
                if *right != DelimKind::None {
                    pen_x += 0.14 * fs;
                    pen_x +=
                        emit_delimiter(*right, true, pen_x, top_y, bot_y, fs, &mut out.primitives);
                }
                pen_x += 0.06 * fs;

                out.ascent = out.ascent.max(-top_y + 0.04 * fs);
                out.descent = out.descent.max(bot_y + 0.04 * fs);
                out.width = pen_x;
                out
            }
        }
    }

    fn layout_row(&self, items: &[MathNode], fs: f64) -> BoxLayout {
        let mut out = BoxLayout::empty();
        let mut pen_x = 0.0_f64;
        for item in items {
            let child = self.layout_node(item, fs);
            let cw = child.width;
            out.merge_shifted(child, pen_x, 0.0);
            pen_x += cw;
        }
        out.width = pen_x.max(0.0);
        out
    }
}

/// Emit geometric primitives for an extensible left/right delimiter spanning `[top_y, bot_y]`,
/// returning its horizontal width in points.
fn emit_delimiter(
    kind: DelimKind,
    is_right: bool,
    x_left: f64,
    top_y: f64,
    bot_y: f64,
    fs: f64,
    primitives: &mut Vec<MathPrimitive>,
) -> f64 {
    let h = (bot_y - top_y).max(fs);
    let sw = (0.060 * fs).max(0.60);
    let mid_y = 0.5 * (top_y + bot_y);

    match kind {
        DelimKind::None => 0.0,
        DelimKind::Paren => {
            let w = (0.26 * fs + 0.045 * h).min(0.56 * fs);
            let n = 15usize;
            let mut pts = Vec::with_capacity(n);
            for i in 0..n {
                let t = (i as f64 / (n - 1) as f64) * 2.0 - 1.0; // -1..1
                let y = mid_y + 0.5 * h * t;
                // Parabolic bow: 0 at center, 1 at tips
                let bow = t * t;
                let x = if is_right {
                    x_left + w * (1.0 - bow)
                } else {
                    x_left + w * bow
                };
                pts.push((x, y));
            }
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Bracket => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            let pts = if is_right {
                vec![
                    (x_left, top_y),
                    (x_left + w, top_y),
                    (x_left + w, bot_y),
                    (x_left, bot_y),
                ]
            } else {
                vec![
                    (x_left + w, top_y),
                    (x_left, top_y),
                    (x_left, bot_y),
                    (x_left + w, bot_y),
                ]
            };
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Brace => {
            let w = (0.34 * fs + 0.04 * h).min(0.60 * fs);
            let x_mid = x_left + 0.5 * w;
            let x_out = if is_right { x_left + w } else { x_left };
            let x_in = if is_right { x_left } else { x_left + w };
            let tip_h = (0.14 * h).min(0.28 * fs);
            let pts = vec![
                (x_in, top_y),
                (x_mid, top_y + 0.35 * tip_h),
                (x_mid, mid_y - tip_h),
                (x_out, mid_y),
                (x_mid, mid_y + tip_h),
                (x_mid, bot_y - 0.35 * tip_h),
                (x_in, bot_y),
            ];
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Angle => {
            let w = (0.30 * fs + 0.04 * h).min(0.54 * fs);
            let pts = if is_right {
                vec![(x_left, top_y), (x_left + w, mid_y), (x_left, bot_y)]
            } else {
                vec![(x_left + w, top_y), (x_left, mid_y), (x_left + w, bot_y)]
            };
            primitives.push(MathPrimitive::Polyline {
                points: pts,
                stroke_width: sw,
            });
            w
        }
        DelimKind::Bar => {
            let w = 0.22 * fs;
            let cx = x_left + 0.5 * w;
            primitives.push(MathPrimitive::Polyline {
                points: vec![(cx, top_y), (cx, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::DoubleBar => {
            let w = 0.36 * fs;
            let x1 = x_left + 0.28 * w;
            let x2 = x_left + 0.72 * w;
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x1, top_y), (x1, bot_y)],
                stroke_width: sw,
            });
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x2, top_y), (x2, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::LFloor => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left, top_y), (x_left, bot_y), (x_left + w, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::RFloor => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left, bot_y), (x_left + w, bot_y), (x_left + w, top_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::LCeil => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left + w, top_y), (x_left, top_y), (x_left, bot_y)],
                stroke_width: sw,
            });
            w
        }
        DelimKind::RCeil => {
            let w = (0.26 * fs + 0.025 * h).min(0.46 * fs);
            primitives.push(MathPrimitive::Polyline {
                points: vec![(x_left, top_y), (x_left + w, top_y), (x_left + w, bot_y)],
                stroke_width: sw,
            });
            w
        }
    }
}

/// Lay out `input` (supporting multi-line text with rich 2D mathtext) using real glyph metrics
/// for `font_family` at `font_size_pt`.
pub fn layout_mathtext(
    input: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> MathLayout {
    layout_mathtext_with_linespacing(input, font_size_pt, bold, DEFAULT_LINESPACING, font_family)
}

/// Lay out `input` with explicit `linespacing` (in multiples of `font_size_pt`).
pub fn layout_mathtext_with_linespacing(
    input: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: f64,
    font_family: &str,
) -> MathLayout {
    layout_mathtext_with_linespacing_styled(
        input,
        font_size_pt,
        bold,
        false,
        linespacing,
        font_family,
    )
}

/// Lay out `input` with explicit `bold`, `italic`, and `linespacing` (in multiples of `font_size_pt`).
pub fn layout_mathtext_with_linespacing_styled(
    input: &str,
    font_size_pt: f64,
    bold: bool,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> MathLayout {
    if input.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return MathLayout {
            lines: Vec::new(),
            width_pt: 0.0,
            height_pt: font_size_pt.max(0.0),
            line_baselines_pt: Vec::new(),
        };
    }

    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let min_line_h = font_size_pt * ls;
    let base_style = match (bold, italic) {
        (false, false) => MathFontStyle::Normal,
        (true, false) => MathFontStyle::Bold,
        (false, true) => MathFontStyle::Italic,
        (true, true) => MathFontStyle::BoldItalic,
    };
    let ctx = LayoutCtx {
        base_fs: font_size_pt,
        base_bold: bold,
        font_family,
    };

    let mut lines = Vec::new();
    let mut max_w = 0.0_f64;

    for raw_line in input.split('\n') {
        let clean = raw_line.trim_end_matches('\r');
        let nodes = parse_line_nodes(clean, base_style);
        let b = ctx.layout_row(&nodes, font_size_pt);
        let ascent = b.ascent.max(0.76 * font_size_pt);
        let descent = b.descent.max(0.24 * font_size_pt);
        max_w = max_w.max(b.width);
        lines.push(MathLineLayout {
            spans: b.spans,
            primitives: b.primitives,
            width_pt: b.width,
            ascent_pt: ascent,
            descent_pt: descent,
        });
    }

    let extra_gap = 0.16 * font_size_pt;
    let mut line_heights = Vec::with_capacity(lines.len());
    for line in &lines {
        let content_h = line.ascent_pt + line.descent_pt;
        line_heights.push(content_h.max(min_line_h));
    }
    let total_h: f64 =
        line_heights.iter().sum::<f64>() + (lines.len().saturating_sub(1) as f64) * extra_gap;

    let mut line_baselines_pt = Vec::with_capacity(lines.len());
    let mut cursor_y = -0.5 * total_h;
    for (idx, line) in lines.iter().enumerate() {
        let lh = line_heights[idx];
        let content_h = line.ascent_pt + line.descent_pt;
        let pad_top = 0.5 * (lh - content_h).max(0.0);
        let baseline_y = cursor_y + pad_top + line.ascent_pt;
        line_baselines_pt.push(baseline_y);
        cursor_y += lh + extra_gap;
    }

    MathLayout {
        lines,
        width_pt: max_w,
        height_pt: total_h,
        line_baselines_pt,
    }
}
