//! Native scientific TeX/mathtext formatting to Unicode and positioned spans.
//!
//! Converts `$...$` math spans (Greek letters, accents, operators, relations,
//! superscripts, subscripts, and text wrappers) and `\ce{...}` `mhchem` chemical
//! formulas/reactions into crisp Unicode runs and positioned sub/superscript
//! spans that render identically across SVG, PDF, and GPU backends without
//! requiring a TeX engine.

/// Visual run style produced by [`parse_mathtext_runs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathRunStyle {
    Normal,
    Superscript,
    Subscript,
}

/// A styled text run produced by [`parse_mathtext_runs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathRun {
    pub text: String,
    pub style: MathRunStyle,
    pub italic: bool,
    /// `true` when this run originated inside a `$...$` / `$$...$$` math span or `\ce{...}`
    /// chemical formula (so its `italic` flag is explicit and must NOT be overridden by an outer
    /// prose `fontstyle="italic"`).
    pub in_math: bool,
}

impl MathRun {
    /// Resolve whether this run renders italic given the outer text element's `base_italic`.
    #[inline]
    pub fn effective_italic(&self, base_italic: bool) -> bool {
        if self.in_math {
            self.italic
        } else {
            base_italic || self.italic
        }
    }
}

/// Returns `true` if `ch` should render italic by default in TeX/Matplotlib math mode:
/// ASCII Latin letters (`a-z`, `A-Z`) and lowercase Greek letters (`α..ω` + variants).
/// Digits, punctuation, operators, and uppercase Greek stay upright.
#[inline]
pub(crate) fn is_math_italic_char(ch: char) -> bool {
    ch.is_ascii_alphabetic()
        || matches!(
            ch,
            'α'..='ω' | 'ϵ' | 'ϑ' | 'ϰ' | 'ϕ' | 'ϱ' | 'ϖ' | 'ı' | 'ȷ'
        )
}

/// Returns `true` for Greek letter LaTeX control words (`\alpha`, `\Delta`, ...).
#[inline]
fn is_greek_cmd(cmd: &str) -> bool {
    matches!(
        cmd,
        "alpha"
            | "beta"
            | "gamma"
            | "delta"
            | "epsilon"
            | "varepsilon"
            | "zeta"
            | "eta"
            | "theta"
            | "vartheta"
            | "iota"
            | "kappa"
            | "varkappa"
            | "lambda"
            | "mu"
            | "nu"
            | "xi"
            | "omicron"
            | "pi"
            | "varpi"
            | "rho"
            | "varrho"
            | "sigma"
            | "varsigma"
            | "tau"
            | "upsilon"
            | "phi"
            | "varphi"
            | "chi"
            | "psi"
            | "omega"
            | "Gamma"
            | "Delta"
            | "Theta"
            | "Lambda"
            | "Xi"
            | "Pi"
            | "Sigma"
            | "Upsilon"
            | "Phi"
            | "Psi"
            | "Omega"
    )
}

/// Returns `true` for symbol/letter/prefix control words whose immediately following
/// ASCII space/tab acts purely as a TeX control-word terminator before a variable,
/// digit, group, or Greek/accented symbol (e.g. `\Delta x` -> `Δx`, `\partial t` -> `∂t`,
/// `\hbar \omega` -> `ℏω`), rather than a binary operator/relation or named function.
#[inline]
fn is_tight_symbol_cmd(cmd: &str) -> bool {
    is_greek_cmd(cmd)
        || matches!(
            cmd,
            "partial"
                | "nabla"
                | "ell"
                | "hbar"
                | "infty"
                | "Re"
                | "Im"
                | "aleph"
                | "wp"
                | "emptyset"
                | "varnothing"
                | "neg"
                | "prime"
        )
}

#[inline]
fn is_tight_following_cmd(next_cmd: &str) -> bool {
    is_greek_cmd(next_cmd)
        || matches!(
            next_cmd,
            "ell"
                | "mathrm"
                | "mathbf"
                | "boldsymbol"
                | "mathit"
                | "mathsf"
                | "mathtt"
                | "mathbb"
                | "mathcal"
                | "hat"
                | "widehat"
                | "tilde"
                | "widetilde"
                | "bar"
                | "overline"
                | "underline"
                | "dot"
                | "ddot"
                | "vec"
                | "check"
                | "breve"
                | "acute"
                | "grave"
                | "mathring"
        )
}

/// Returns the number of leading ASCII space/tab bytes in `rest` that should be
/// swallowed as TeX control-word terminating whitespace after `\cmd`.
///
/// Swallows space when `\cmd` is a letter/Greek/prefix symbol followed by an
/// alphanumeric, opening delimiter (`{`, `(`, `[`), or another variable/Greek/
/// font/accent command (`\hbar \omega`, `-\gamma \Phi`, `\Delta \hat{x}`), while
/// preserving semantic spacing around binary operators/relations/arrows (`\theta + 1`,
/// `\lambda \ge 500`, `\mathbb{E}[X] \in \mathbb{R}`, `$a \times b$`), named upright
/// operators (`\sin x`), explicit spacing commands (`\Delta\ x`), and `\text{...}`.
pub fn command_terminating_space_len(cmd: &str, rest: &str) -> usize {
    if !is_tight_symbol_cmd(cmd) {
        return 0;
    }
    let bytes = rest.as_bytes();
    let mut ws = 0;
    while ws < bytes.len() && matches!(bytes[ws], b' ' | b'\t') {
        ws += 1;
    }
    if ws == 0 || ws >= bytes.len() {
        return 0;
    }
    let after = &rest[ws..];
    let Some(first_ch) = after.chars().next() else {
        return 0;
    };
    if first_ch.is_alphanumeric() || matches!(first_ch, '{' | '(' | '[') {
        return ws;
    }
    if first_ch == '\\' {
        let cmd_start = 1;
        let mut cmd_end = cmd_start;
        while cmd_end < after.len() && after.as_bytes()[cmd_end].is_ascii_alphabetic() {
            cmd_end += 1;
        }
        if cmd_end > cmd_start && is_tight_following_cmd(&after[cmd_start..cmd_end]) {
            return ws;
        }
        if cmd_end == cmd_start && matches!(after[1..].chars().next(), Some('{' | '}' | '|')) {
            return ws;
        }
    }
    0
}

/// Returns `true` for standard upright TeX math operator/function names (`\sin`, `\cos`, ...).
#[inline]
pub(crate) fn is_upright_math_function(cmd: &str) -> bool {
    matches!(
        cmd,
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
            | "log"
            | "ln"
            | "lg"
            | "exp"
            | "lim"
            | "limsup"
            | "liminf"
            | "max"
            | "min"
            | "sup"
            | "inf"
            | "arg"
            | "det"
            | "dim"
            | "deg"
            | "gcd"
            | "hom"
            | "ker"
            | "Pr"
            | "mod"
            | "bmod"
            | "pmod"
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MathItalicMode {
    MathAuto,
    Upright,
    ForceItalic,
}

impl MathItalicMode {
    #[inline]
    fn char_is_italic(self, ch: char) -> bool {
        match self {
            Self::MathAuto => is_math_italic_char(ch),
            Self::Upright => false,
            Self::ForceItalic => true,
        }
    }
}

/// Returns `true` for Unicode combining diacritical marks (e.g. U+0302 circumflex
/// used by `\hat{D}` / `\hat{\lambda}` / `\hat{\alpha}`) that attach to the
/// preceding base glyph with zero horizontal advance.
#[inline]
pub fn is_combining_mark(ch: char) -> bool {
    matches!(ch, '\u{0300}'..='\u{036F}' | '\u{20D0}'..='\u{20FF}')
}

/// Returns `true` for Unicode Mathematical Alphanumeric Symbols (`U+1D400..=U+1D7FF`)
/// and letterlike Blackboard Bold / Script codepoints (`ℂℍℕℙℚℝℤℬℰℱℋℐℒℳℛ`) that require
/// a math-capable fallback font when the primary sans-serif font lacks coverage.
#[inline]
pub fn is_math_alphanumeric_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{1D400}'
            ..='\u{1D7FF}'
                | 'ℂ'
                | 'ℍ'
                | 'ℕ'
                | 'ℙ'
                | 'ℚ'
                | 'ℝ'
                | 'ℤ'
                | 'ℬ'
                | 'ℰ'
                | 'ℱ'
                | 'ℋ'
                | 'ℐ'
                | 'ℒ'
                | 'ℳ'
                | 'ℛ'
    )
}

/// Returns `true` for Unicode math, arrow, and geometric symbol codepoints (`U+2190..=U+2BFF`)
/// that are absent from Plotato's default primary sans face (`TeX Gyre Heros`), so SVG export
/// isolates them in a math-fallback `<tspan>` (preventing `usvg`/`resvg` from bleeding fallback
/// font advances onto adjacent ASCII spaces/`+` operators and ensuring `Noto Sans Math` resolves
/// cleanly on Noto-only hosts).
#[inline]
pub fn is_math_symbol_fallback_char(ch: char) -> bool {
    matches!(ch, '\u{2190}'..='\u{2BFF}')
        && crate::heros_metrics::heros_char_advance_em(ch, false, false).is_none()
}

/// Map ASCII alphanumerics to Unicode Blackboard Bold (`\mathbb{...}`):
/// `A-Z` -> `𝔸..ℤ`, `a-z` -> `𝕒..𝕫`, `0-9` -> `𝟘..𝟡`.
pub(crate) fn to_blackboard_bold(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 4);
    for ch in input.chars() {
        let mapped = match ch {
            'C' => 'ℂ',
            'H' => 'ℍ',
            'N' => 'ℕ',
            'P' => 'ℙ',
            'Q' => 'ℚ',
            'R' => 'ℝ',
            'Z' => 'ℤ',
            'A'..='Z' => char::from_u32(0x1D538 + (ch as u32 - 'A' as u32)).unwrap_or(ch),
            'a'..='z' => char::from_u32(0x1D552 + (ch as u32 - 'a' as u32)).unwrap_or(ch),
            '0'..='9' => char::from_u32(0x1D7D8 + (ch as u32 - '0' as u32)).unwrap_or(ch),
            _ => ch,
        };
        out.push(mapped);
    }
    out
}

/// Map uppercase ASCII letters to Unicode Mathematical Script/Calligraphic (`\mathcal{...}`):
/// `A-Z` -> `𝒜..𝒵`.
pub(crate) fn to_calligraphic(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 4);
    for ch in input.chars() {
        let mapped = match ch {
            'B' => 'ℬ',
            'E' => 'ℰ',
            'F' => 'ℱ',
            'H' => 'ℋ',
            'I' => 'ℐ',
            'L' => 'ℒ',
            'M' => 'ℳ',
            'R' => 'ℛ',
            'A'..='Z' => char::from_u32(0x1D49C + (ch as u32 - 'A' as u32)).unwrap_or(ch),
            _ => ch,
        };
        out.push(mapped);
    }
    out
}

fn push_run(runs: &mut Vec<MathRun>, style: MathRunStyle, italic: bool, in_math: bool, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = runs.last_mut()
        && last.style == style
        && last.italic == italic
        && last.in_math == in_math
    {
        last.text.push_str(text);
        return;
    }
    runs.push(MathRun {
        text: text.to_string(),
        style,
        italic,
        in_math,
    });
}

fn push_run_char(
    runs: &mut Vec<MathRun>,
    style: MathRunStyle,
    italic: bool,
    in_math: bool,
    ch: char,
) {
    if let Some(last) = runs.last_mut()
        && last.style == style
        && last.italic == italic
        && last.in_math == in_math
    {
        last.text.push(ch);
        return;
    }
    let mut s = String::with_capacity(ch.len_utf8());
    s.push(ch);
    runs.push(MathRun {
        text: s,
        style,
        italic,
        in_math,
    });
}

fn push_run_str_with_mode(
    runs: &mut Vec<MathRun>,
    style: MathRunStyle,
    mode: MathItalicMode,
    text: &str,
) {
    for ch in text.chars() {
        push_run_char(runs, style, mode.char_is_italic(ch), true, ch);
    }
}

fn runs_end_with_space(runs: &[MathRun]) -> bool {
    runs.last().is_some_and(|r| r.text.ends_with(' '))
}

/// Parse scientific TeX `$...$` math expressions and `\ce{...}` chemical formulas into positioned runs.
///
/// - Plain text without `$` or `\` takes a zero-inspection fast path.
/// - `\ce{...}` blocks are parsed natively via [`crate::mhchem`] both outside and inside
///   `$...$` math spans (zero overhead when `\ce` is absent).
/// - Inside `$...$` / `$$...$$`, ASCII Latin letters and lowercase Greek letters render italic
///   by default (matching TeX/Matplotlib), while digits, operators, uppercase Greek, standard
///   upright math functions (`\sin`, `\cos`, ...), `\mathrm`/`\text`/`\mathbf`/`\mathsf`/
///   `\mathtt`/`\mathbb`/`\mathcal`, and `\ce{...}` remain upright.
/// - Subscripts/superscripts representable purely in Unicode (`x^2`, `t_0`, `10^{-3}`)
///   remain in [`MathRunStyle::Normal`] for clean SVG/PDF output.
/// - Subscripts/superscripts containing characters without Unicode sub/sup codepoints
///   (`x_{\mathrm{crit}}`, `r_{\mathrm{switch}}`, `x^*`, `h_\pm`, `t_{2.4}`) are emitted
///   as [`MathRunStyle::Subscript`] / [`MathRunStyle::Superscript`] spans so renderers
///   draw them at reduced size with proper vertical offset rather than literal `_(...)`.
pub fn parse_mathtext_runs(input: &str) -> Vec<MathRun> {
    if !input.contains('$') && !input.contains('\\') {
        if input.is_empty() {
            return Vec::new();
        }
        return vec![MathRun {
            text: input.to_string(),
            style: MathRunStyle::Normal,
            italic: false,
            in_math: false,
        }];
    }

    let mut runs: Vec<MathRun> = Vec::new();
    let mut i = 0;
    let bytes = input.as_bytes();
    let len = bytes.len();

    while i < len {
        if bytes[i] == b'\\' {
            if let Some((inner, next_idx)) = crate::mhchem::try_consume_ce(input, i) {
                let formatted = crate::mhchem::format_chem_formula(inner);
                push_run(&mut runs, MathRunStyle::Normal, false, true, &formatted);
                i = next_idx;
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'$' {
                push_run_char(&mut runs, MathRunStyle::Normal, false, false, '$');
                i += 2;
            } else if i + 1 < len && bytes[i + 1] == b'\\' {
                push_run(&mut runs, MathRunStyle::Normal, false, false, "\\\\");
                i += 2;
            } else {
                push_run_char(&mut runs, MathRunStyle::Normal, false, false, '\\');
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'$' {
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_offset) = find_closing_double_dollar(&input[i + 2..])
            {
                let math_inner = &input[i + 2..i + 2 + end_offset];
                parse_math_span_runs(math_inner, &mut runs);
                i = i + 2 + end_offset + 2;
                continue;
            }

            if let Some(end_offset) = find_closing_dollar(&input[i + 1..]) {
                let math_inner = &input[i + 1..i + 1 + end_offset];
                parse_math_span_runs(math_inner, &mut runs);
                i = i + 1 + end_offset + 1;
                continue;
            }

            push_run_char(&mut runs, MathRunStyle::Normal, false, false, '$');
            i += 1;
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        push_run_char(&mut runs, MathRunStyle::Normal, false, false, ch);
        i += ch.len_utf8();
    }

    runs
}

/// Parse `input` into lines of positioned [`MathRun`]s (split on `\n`, stripping `\r`).
pub fn parse_mathtext_lines(input: &str) -> Vec<Vec<MathRun>> {
    if input.is_empty() {
        return Vec::new();
    }
    let runs = parse_mathtext_runs(input);
    let mut lines: Vec<Vec<MathRun>> = vec![Vec::new()];
    for run in runs {
        if !run.text.contains('\n') {
            let trimmed = run.text.trim_end_matches('\r');
            if !trimmed.is_empty() {
                push_run(
                    lines.last_mut().unwrap(),
                    run.style,
                    run.italic,
                    run.in_math,
                    trimmed,
                );
            }
            continue;
        }
        let mut parts = run.text.split('\n');
        if let Some(first) = parts.next() {
            let clean = first.trim_end_matches('\r');
            if !clean.is_empty() {
                push_run(
                    lines.last_mut().unwrap(),
                    run.style,
                    run.italic,
                    run.in_math,
                    clean,
                );
            }
        }
        for part in parts {
            lines.push(Vec::new());
            let clean = part.trim_end_matches('\r');
            if !clean.is_empty() {
                push_run(
                    lines.last_mut().unwrap(),
                    run.style,
                    run.italic,
                    run.in_math,
                    clean,
                );
            }
        }
    }
    lines
}

/// Convert scientific TeX `$...$` math expressions and `\ce{...}` chemical formulas
/// in `input` to Unicode text.
///
/// - Plain text without `$` or `\` takes a zero-inspection fast path and returns unchanged.
/// - `\ce{...}` blocks are parsed natively via [`crate::mhchem`] both outside and inside
///   `$...$` math spans (zero overhead when `\ce` is absent).
/// - Text outside `$...$` spans is preserved verbatim (except `\$`, which becomes literal `$`).
/// - Inside `$...$`, common Greek letters, math operators/relations, `\text{...}` /
///   `\mathrm{...}` / `\mathbf{...}`, superscripts (`^x`, `^{...}`), and subscripts
///   (`_x`, `_{...}`) are converted to Unicode glyphs when representable, with readable
///   fallbacks otherwise.
pub fn format_mathtext(input: &str) -> String {
    if !input.contains('$') && !input.contains('\\') {
        return input.to_string();
    }

    let mut out = String::with_capacity(input.len());
    let mut i = 0;
    let bytes = input.as_bytes();
    let len = bytes.len();

    while i < len {
        if bytes[i] == b'\\' {
            if let Some((inner, next_idx)) = crate::mhchem::try_consume_ce(input, i) {
                out.push_str(&crate::mhchem::format_chem_formula(inner));
                i = next_idx;
                continue;
            }
            if i + 1 < len && bytes[i + 1] == b'$' {
                out.push('$');
                i += 2;
            } else if i + 1 < len && bytes[i + 1] == b'\\' {
                out.push_str("\\\\");
                i += 2;
            } else {
                out.push('\\');
                i += 1;
            }
            continue;
        }

        if bytes[i] == b'$' {
            // Handle display math `$$...$$` if there is a matching closing `$$`.
            if i + 1 < len
                && bytes[i + 1] == b'$'
                && let Some(end_offset) = find_closing_double_dollar(&input[i + 2..])
            {
                let math_inner = &input[i + 2..i + 2 + end_offset];
                out.push_str(&format_math_span(math_inner));
                i = i + 2 + end_offset + 2;
                continue;
            }

            if let Some(end_offset) = find_closing_dollar(&input[i + 1..]) {
                let math_inner = &input[i + 1..i + 1 + end_offset];
                out.push_str(&format_math_span(math_inner));
                i = i + 1 + end_offset + 1;
                continue;
            }

            // Unmatched `$`: emit literally.
            out.push('$');
            i += 1;
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Find the byte offset of the next unescaped `$` in `s`.
pub(crate) fn find_closing_dollar(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            // Skip escaped character (handles `\$` and `\\` safely).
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

/// Find the byte offset of the next unescaped `$$` in `s`.
pub(crate) fn find_closing_double_dollar(s: &str) -> Option<usize> {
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

pub(crate) fn format_math_span(math: &str) -> String {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group(false)
}

fn parse_math_span_runs(math: &str, out: &mut Vec<MathRun>) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, MathItalicMode::MathAuto, out);
}

fn parse_math_span_runs_with_mode(math: &str, mode: MathItalicMode, out: &mut Vec<MathRun>) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, mode, out);
}

pub(crate) fn apply_combining_accent(base: &str, combining: char) -> String {
    if base.is_empty() {
        return String::new();
    }
    let mut chars = base.chars();
    let Some(first) = chars.next() else {
        return String::new();
    };
    let mut out = String::with_capacity(base.len() + combining.len_utf8());
    out.push(first);
    out.push(combining);
    out.push_str(chars.as_str());
    out
}

pub(crate) fn lookup_accent_mark(cmd: &str) -> Option<char> {
    Some(match cmd {
        "hat" | "widehat" => '\u{0302}',     // combining circumflex accent
        "tilde" | "widetilde" => '\u{0303}', // combining tilde
        "bar" | "overline" => '\u{0304}',    // combining macron
        "dot" => '\u{0307}',                 // combining dot above
        "ddot" => '\u{0308}',                // combining diaeresis
        "vec" => '\u{20D7}',                 // combining right arrow above
        "check" => '\u{030C}',               // combining caron
        "breve" => '\u{0306}',               // combining breve
        "acute" => '\u{0301}',               // combining acute accent
        "grave" => '\u{0300}',               // combining grave accent
        "mathring" => '\u{030A}',            // combining ring above
        _ => return None,
    })
}

fn try_unicode_superscript(arg: &str) -> Option<String> {
    if arg == "∘" {
        return Some("°".to_string());
    }
    if arg == "′" {
        return Some("′".to_string());
    }
    let mut mapped = String::with_capacity(arg.len());
    for ch in arg.chars() {
        mapped.push(to_superscript_char(ch)?);
    }
    Some(mapped)
}

fn try_unicode_subscript(arg: &str) -> Option<String> {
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

pub(crate) fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        // Lowercase Greek
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "vartheta" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "varkappa" => "ϰ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "omicron" => "ο",
        "pi" => "π",
        "varpi" => "ϖ",
        "rho" => "ρ",
        "varrho" => "ϱ",
        "sigma" => "σ",
        "varsigma" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" | "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",

        // Uppercase Greek
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",

        // Operators & relations
        "pm" => "±",
        "mp" => "∓",
        "times" => "×",
        "cdot" => "·",
        "div" => "÷",
        "le" | "leq" => "≤",
        "ge" | "geq" => "≥",
        "neq" | "ne" => "≠",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "simeq" => "≃",
        "cong" => "≅",
        "ll" => "≪",
        "gg" => "≫",
        "propto" => "∝",
        "infty" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "sum" => "∑",
        "prod" => "∏",
        "int" => "∫",
        "iint" => "∬",
        "iiint" => "∭",
        "oint" => "∮",
        "forall" => "∀",
        "exists" => "∃",
        "in" => "∈",
        "notin" => "∉",
        "subset" => "⊂",
        "supset" => "⊃",
        "subseteq" => "⊆",
        "supseteq" => "⊇",
        "cup" => "∪",
        "cap" => "∩",
        "emptyset" | "varnothing" => "∅",
        "setminus" => "∖",
        "wedge" => "∧",
        "vee" => "∨",
        "neg" => "¬",
        "rightarrow" | "to" => "→",
        "leftarrow" | "gets" => "←",
        "leftrightarrow" => "↔",
        "Rightarrow" | "implies" => "⇒",
        "Leftarrow" => "⇐",
        "Leftrightarrow" | "iff" => "⇔",
        "longrightarrow" => "⟶",
        "longleftarrow" => "⟵",
        "longleftrightarrow" => "⟷",
        "Longrightarrow" => "⟹",
        "Longleftarrow" => "⟸",
        "Longleftrightarrow" => "⟺",
        "longmapsto" => "⟼",
        "mapsto" => "↦",
        "hookrightarrow" => "↪",
        "hookleftarrow" => "↩",
        "uparrow" => "↑",
        "downarrow" => "↓",
        "updownarrow" => "↕",
        "Uparrow" => "⇑",
        "Downarrow" => "⇓",
        "Updownarrow" => "⇕",
        "nearrow" => "↗",
        "searrow" => "↘",
        "swarrow" => "↙",
        "nwarrow" => "↖",
        "diamond" => "⋄",
        "Diamond" => "◇",
        "lozenge" => "◊",
        "blacklozenge" => "⧫",
        "blackdiamond" => "◆",
        "square" | "Box" => "□",
        "blacksquare" => "■",
        "triangle" | "bigtriangleup" => "△",
        "triangledown" | "bigtriangledown" => "▽",
        "degree" => "°",
        "circ" => "∘",
        "ell" => "ℓ",
        "hbar" => "ℏ",
        "angstrom" | "AA" => "Å",
        "angle" => "∠",
        "langle" => "⟨",
        "rangle" => "⟩",
        "lfloor" => "⌊",
        "rfloor" => "⌋",
        "lceil" => "⌈",
        "rceil" => "⌉",
        "lvert" => "|",
        "rvert" => "|",
        "perp" | "bot" => "⊥",
        "top" => "⊤",
        "parallel" => "∥",
        "mid" => "∣",
        "nmid" => "∤",
        "ldots" | "dots" => "…",
        "cdots" => "⋯",
        "vdots" => "⋮",
        "ddots" => "⋱",
        "prime" => "′",
        "ast" => "∗",
        "star" => "⋆",
        "bullet" => "•",
        "odot" => "⊙",
        "oplus" => "⊕",
        "otimes" => "⊗",
        "ominus" => "⊖",
        "oslash" => "⊘",
        "dagger" => "†",
        "ddagger" => "‡",
        "Re" => "ℜ",
        "Im" => "ℑ",
        "aleph" => "ℵ",
        "wp" => "℘",

        // Standard math function names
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
        "log" => "log",
        "ln" => "ln",
        "lg" => "lg",
        "exp" => "exp",
        "lim" => "lim",
        "limsup" => "limsup",
        "liminf" => "liminf",
        "max" => "max",
        "min" => "min",
        "sup" => "sup",
        "inf" => "inf",
        "arg" => "arg",
        "det" => "det",
        "dim" => "dim",
        "deg" => "deg",
        "gcd" => "gcd",
        "hom" => "hom",
        "ker" => "ker",
        "Pr" => "Pr",
        "mod" | "bmod" | "pmod" => "mod",

        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_strings_take_fast_path_unchanged() {
        assert_eq!(format_mathtext(""), "");
        assert_eq!(format_mathtext("Time (s)"), "Time (s)");
        assert_eq!(
            format_mathtext("Mean Firing Rate (Hz)"),
            "Mean Firing Rate (Hz)"
        );
    }

    #[test]
    fn escaped_dollar_and_unmatched_dollar() {
        assert_eq!(format_mathtext(r"Price is \$5"), "Price is $5");
        assert_eq!(format_mathtext(r"\$10 + $x^2$"), "$10 + x²");
        assert_eq!(format_mathtext(r"$\$$"), "$");
        assert_eq!(format_mathtext(r"$\text{Cost: }\$5$"), "Cost: $5");
        assert_eq!(format_mathtext("Only $5 left"), "Only $5 left");
        assert_eq!(format_mathtext(r"C:\Users\plotato"), r"C:\Users\plotato");
    }

    #[test]
    fn lowercase_and_uppercase_greek_letters() {
        assert_eq!(
            format_mathtext(
                r"$\alpha\beta\gamma\delta\epsilon\zeta\eta\theta\iota\kappa\lambda\mu$"
            ),
            "αβγδεζηθικλμ"
        );
        assert_eq!(
            format_mathtext(r"$\nu\xi\omicron\pi\rho\sigma\tau\upsilon\phi\chi\psi\omega$"),
            "νξοπρστυφχψω"
        );
        assert_eq!(
            format_mathtext(r"$\varepsilon\varphi\vartheta\varrho$"),
            "εφϑϱ"
        );
        assert_eq!(
            format_mathtext(r"$\Gamma\Delta\Theta\Lambda\Xi\Pi\Sigma\Upsilon\Phi\Psi\Omega$"),
            "ΓΔΘΛΞΠΣΥΦΨΩ"
        );
    }

    #[test]
    fn operators_relations_and_special_symbols() {
        assert_eq!(format_mathtext(r"$\pm \mp \times \cdot \div$"), "± ∓ × · ÷");
        assert_eq!(
            format_mathtext(r"$\le \leq \ge \geq \neq \ne \approx \equiv \sim \propto$"),
            "≤ ≤ ≥ ≥ ≠ ≠ ≈ ≡ ∼ ∝"
        );
        assert_eq!(
            format_mathtext(r"$\infty \partial \nabla \sum \prod \int \sqrt{x}$"),
            "∞ ∂ ∇ ∑ ∏ ∫ √x"
        );
        assert_eq!(
            format_mathtext(r"$\forall \exists \in \notin \subset \cup \cap$"),
            "∀ ∃ ∈ ∉ ⊂ ∪ ∩"
        );
        assert_eq!(
            format_mathtext(r"$\rightarrow \to \leftarrow \leftrightarrow \Rightarrow$"),
            "→ → ← ↔ ⇒"
        );
        assert_eq!(
            format_mathtext(r"$\degree \circ \ell \hbar \angstrom$"),
            "° ∘ ℓ ℏ Å"
        );
        assert_eq!(format_mathtext(r"$90^\circ$"), "90°");
        assert_eq!(format_mathtext(r"$30^{\circ}\text{C}$"), "30°C");
    }

    #[test]
    fn superscripts_and_subscripts() {
        assert_eq!(format_mathtext(r"$10^{-3}$"), "10⁻³");
        assert_eq!(format_mathtext(r"$x^2$"), "x²");
        assert_eq!(format_mathtext(r"$x^{n+1}$"), "xⁿ⁺¹");
        assert_eq!(format_mathtext(r"$a^{(0)=i}$"), "a⁽⁰⁾⁼ⁱ");
        assert_eq!(format_mathtext(r"$e^{x+y}$"), "eˣ⁺ʸ");

        assert_eq!(format_mathtext(r"$CO_2$"), "CO₂");
        assert_eq!(format_mathtext(r"$T_{max}$"), "Tₘₐₓ");
        assert_eq!(format_mathtext(r"$x_{0}$"), "x₀");
        assert_eq!(format_mathtext(r"$a_{i+1=j}$"), "aᵢ₊₁₌ⱼ");

        // Readable fallbacks when characters lack Unicode super/subscripts
        assert_eq!(format_mathtext(r"$A^T$"), "A^T");
        assert_eq!(format_mathtext(r"$x^{a/b}$"), "x^(a/b)");
        assert_eq!(format_mathtext(r"$x_y$"), "x_y");
        assert_eq!(format_mathtext(r"$T_{avg}$"), "T_(avg)");
    }

    #[test]
    fn text_wrappers_braces_and_whitespace() {
        assert_eq!(
            format_mathtext(r"$10^{-3}\text{ m}\cdot\mathrm{s}^{-1}$"),
            "10⁻³ m·s⁻¹"
        );
        assert_eq!(format_mathtext(r"$\mathbf{F} = m\mathbf{a}$"), "F = ma");
        assert_eq!(format_mathtext(r"$  {x}^{2}   +   {y}^{2}  $"), "x² + y²");
        assert_eq!(format_mathtext(r"$\mathrm{H_2O}$"), "H₂O");
    }

    #[test]
    fn mixed_prose_and_math() {
        assert_eq!(
            format_mathtext(r"Signal ($\mu$V) vs Time ($10^{-3}$ s)"),
            "Signal (μV) vs Time (10⁻³ s)"
        );
        assert_eq!(
            format_mathtext(r"Concentration ($\Delta[\text{CO}_2]$, $\mu$mol/mol)"),
            "Concentration (Δ[CO₂], μmol/mol)"
        );
        assert_eq!(format_mathtext(r"$$E = mc^2$$"), "E = mc²");
    }

    #[test]
    fn formats_latex_accents_and_positioned_script_runs() {
        assert_eq!(format_mathtext(r"$\hat{D}$"), "D\u{0302}");
        assert_eq!(format_mathtext(r"$\hat{\lambda}$"), "λ\u{0302}");
        assert_eq!(format_mathtext(r"$\hat{\alpha}$"), "α\u{0302}");
        assert_eq!(
            format_mathtext(r"$\tilde{x} + \bar{y} + \dot{z}$"),
            "x\u{0303} + y\u{0304} + z\u{0307}"
        );
        assert_eq!(format_mathtext(r"$\vec{v}$"), "v\u{20D7}");

        assert_eq!(
            parse_mathtext_runs(r"$x_{\mathrm{crit}}$"),
            vec![
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "crit".into(),
                    style: MathRunStyle::Subscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$r_{\mathrm{switch}}$"),
            vec![
                MathRun {
                    text: "r".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "switch".into(),
                    style: MathRunStyle::Subscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$x^*$"),
            vec![
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "*".into(),
                    style: MathRunStyle::Superscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$h_\pm$"),
            vec![
                MathRun {
                    text: "h".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "±".into(),
                    style: MathRunStyle::Subscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$t_{2.4}$"),
            vec![
                MathRun {
                    text: "t".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "2.4".into(),
                    style: MathRunStyle::Subscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$x^2 + t_0$"),
            vec![
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "² + ".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "t".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: "₀".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
            ]
        );
    }

    #[test]
    fn inline_mathtext_variable_italics_rules() {
        // Inline variables inside prose: only math variables are italic
        assert_eq!(
            parse_mathtext_runs("Driving force ($x$)"),
            vec![
                MathRun {
                    text: "Driving force (".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: false,
                },
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: ")".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: false,
                },
            ]
        );

        // Lowercase Greek is italic; uppercase Greek, digits, operators stay upright
        assert_eq!(
            parse_mathtext_runs(r"$\alpha + \Gamma = 2\beta$"),
            vec![
                MathRun {
                    text: "α".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: " + Γ = 2".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "β".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
            ]
        );

        // Upright overrides: \mathrm, \text, \sin, digits
        assert_eq!(
            parse_mathtext_runs(r"$\mathrm{x}$"),
            vec![MathRun {
                text: "x".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            }]
        );
        assert_eq!(
            parse_mathtext_runs(r"$\sin(x) + 2$"),
            vec![
                MathRun {
                    text: "sin(".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: ") + 2".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$2 + 3$"),
            vec![MathRun {
                text: "2 + 3".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            }]
        );

        // Accents preserve italicness of base variable
        assert_eq!(
            parse_mathtext_runs(r"$\hat{x} + \hat{\mathrm{x}}$"),
            vec![
                MathRun {
                    text: "x\u{0302}".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
                MathRun {
                    text: " + x\u{0302}".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
            ]
        );

        // Rich layout also italicizes variables in fractions while keeping \mathrm & \sin upright
        let frac = crate::layout_mathtext(
            r"$\frac{\mathrm{d}x}{\mathrm{d}t} + \sin(x)$",
            12.0,
            false,
            "",
        );
        let spans = &frac.lines[0].spans;
        assert!(
            spans
                .iter()
                .any(|s| s.text == "x" && s.font_style.is_italic())
        );
        assert!(
            spans
                .iter()
                .any(|s| s.text == "t" && s.font_style.is_italic())
        );
        assert!(
            spans
                .iter()
                .any(|s| s.text == "d" && !s.font_style.is_italic())
        );
        assert!(
            spans
                .iter()
                .any(|s| s.text.contains("sin") && !s.font_style.is_italic())
        );

        // Outer italic prose keeps explicit upright math (\mathrm, \sin, digits, uppercase Greek) upright
        let mixed = parse_mathtext_runs(r"Note: $\mathrm{III} + \sin(x) + 2\Omega$");
        let eff: Vec<(&str, bool)> = mixed
            .iter()
            .map(|r| (r.text.as_str(), r.effective_italic(true)))
            .collect();
        assert_eq!(
            eff,
            vec![
                ("Note: ", true),
                ("III + sin(", false),
                ("x", true),
                (") + 2Ω", false),
            ]
        );
        // Same rule in rich layout when outer style is italic
        let rich_mixed = crate::layout_mathtext_with_linespacing_styled(
            r"Note: $\frac{\mathrm{III}}{2} + \sin(x) + \Omega$",
            12.0,
            false,
            true,
            1.25,
            "",
        );
        let rspans = &rich_mixed.lines[0].spans;
        assert!(
            rspans
                .iter()
                .any(|s| s.text.contains("Note:") && s.font_style.is_italic())
        );
        assert!(
            rspans
                .iter()
                .any(|s| s.text == "III" && !s.font_style.is_italic())
        );
        assert!(
            rspans
                .iter()
                .any(|s| s.text == "2" && !s.font_style.is_italic())
        );
        assert!(
            rspans
                .iter()
                .any(|s| s.text.contains("sin") && !s.font_style.is_italic())
        );
        assert!(
            rspans
                .iter()
                .any(|s| s.text == "x" && s.font_style.is_italic())
        );
        assert!(
            rspans
                .iter()
                .any(|s| s.text.contains('Ω') && !s.font_style.is_italic())
        );
    }

    #[test]
    fn mhchem_ce_integration_in_format_and_runs() {
        // Standalone `\ce{...}` outside math
        assert_eq!(format_mathtext(r"\ce{H2O}"), "H₂O");
        assert_eq!(
            format_mathtext(r"\ce{2 H2 + O2 -> 2 H2O}"),
            "2 H₂ + O₂ → 2 H₂O"
        );
        assert_eq!(
            format_mathtext(r"Rate of \ce{CaCO3(s) ->[\Delta] CaO(s) + CO2(g)}"),
            "Rate of CaCO₃(s) →[Δ] CaO(s) + CO₂(g)"
        );

        // `\ce{...}` inside `$...$` combined with TeX math
        assert_eq!(format_mathtext(r"pH = $-\log[\ce{H+}]$"), "pH = -log[H⁺]");
        assert_eq!(
            format_mathtext(r"Concentration ($[\ce{Fe^3+}]$, mmol L$^{-1}$)"),
            "Concentration ([Fe³⁺], mmol L⁻¹)"
        );
        assert_eq!(
            format_mathtext(r"$K_a = \frac{[\ce{H+}][\ce{CH3COO-}]}{[\ce{CH3COOH}]}$"),
            "Kₐ = [H⁺][CH₃COO⁻]/[CH₃COOH]"
        );

        // Positioned runs for `\ce{...}` (both normal Unicode and fallback superscripts inside math)
        assert_eq!(
            parse_mathtext_runs(r"\ce{SO4^2-}"),
            vec![MathRun {
                text: "SO₄²⁻".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            }]
        );
        assert_eq!(
            parse_mathtext_runs(r"$\ce{Fe^{III}}$"),
            vec![
                MathRun {
                    text: "Fe".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "III".into(),
                    style: MathRunStyle::Superscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );

        // Empty and escaped cases never panic
        assert_eq!(format_mathtext(r"\ce{}"), "");
        assert_eq!(parse_mathtext_runs(r"\ce{}"), Vec::<MathRun>::new());
        assert_eq!(
            format_mathtext(r"Cost \$5 for \ce{CuSO4 * 5 H2O}"),
            "Cost $5 for CuSO₄ ⋅ 5 H₂O"
        );
    }

    #[test]
    fn mhchem_audit_metacharacters_nested_scripts_and_boundary_integration() {
        // HIGH 1: literal TeX metacharacters emitted from `\ce{...}` inside `$...$`
        // must not corrupt surrounding mathtext parsing (both direct and via expand_mhchem_in_text).
        let cases = [
            (r"$a + \ce{\$5} + x^2$", "a + $5 + x²"),
            (r"$\frac{\ce{A\}B}}{2}$", "A}B/2"),
            (r"$\ce{A\{B\}}$", "A{B}"),
            (r"$\ce{A\_2}$", "A_2"),
            (r"$\ce{A\^2}$", "A^2"),
            (r"$\ce{A ->[\text{k_1}] B}$", "A →[k_1] B"),
            (r"$\ce{A ->[\text{a^b}] B}$", "A →[a^b] B"),
            (r"$\ce{A ->[\text{a {b} c}] B}$", "A →[a {b} c] B"),
            (r"$\ce{A ->[\text{cost \$5}] B}$", "A →[cost $5] B"),
            (r"\ce{\$5} + \ce{\$10}", "$5 + $10"),
            (r"\ce{\$5} + $x^2$", "$5 + x²"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                format_mathtext(input),
                expected,
                "format_mathtext failed for {input:?}"
            );
            let runs = parse_mathtext_runs(input);
            let joined: String = runs.iter().map(|r| r.text.as_str()).collect();
            assert_eq!(
                joined, expected,
                "parse_mathtext_runs text failed for {input:?}"
            );
            assert!(
                runs.iter().all(|r| r.style == MathRunStyle::Normal),
                "parse_mathtext_runs style failed for {input:?}: {runs:?}"
            );
            // Also verify expand_mhchem_in_text -> format_mathtext round-trip for `$...$` inputs
            if input.starts_with('$') {
                let expanded = crate::mhchem::expand_mhchem_in_text(input);
                assert_eq!(
                    format_mathtext(&expanded),
                    expected,
                    "expanded round-trip failed for {input:?} -> {expanded:?}"
                );
            }
        }

        // HIGH 2: nested braced scripts inside `$...$` preserve full inner scripts
        assert_eq!(
            format_mathtext(r"$\ce{E_{Fe^{3+}/Fe^{2+}}}$"),
            "E_(Fe³⁺/Fe²⁺)"
        );
        assert_eq!(
            parse_mathtext_runs(r"$\ce{E_{Fe^{3+}/Fe^{2+}}}$"),
            vec![
                MathRun {
                    text: "E".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "Fe³⁺/Fe²⁺".into(),
                    style: MathRunStyle::Subscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            format_mathtext(r"$\ce{A_{C_{12}H_{22}O_{11}}}$"),
            "A_(C₁₂H₂₂O₁₁)"
        );
        assert_eq!(
            parse_mathtext_runs(r"$\ce{A_{C_{12}H_{22}O_{11}}}$"),
            vec![
                MathRun {
                    text: "A".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "C₁₂H₂₂O₁₁".into(),
                    style: MathRunStyle::Subscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );

        // MEDIUM 5(1): `\ce{...}` inside `\text{...}` within `$...$` does not leak `^{...}`
        assert_eq!(
            format_mathtext(r"$\text{Ion: \ce{Fe^{III}}}$"),
            "Ion: Fe^(III)"
        );
        assert_eq!(
            parse_mathtext_runs(r"$\text{Ion: \ce{Fe^{III}}}$"),
            vec![MathRun {
                text: "Ion: Fe^(III)".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            }]
        );
        assert_eq!(
            format_mathtext(&crate::mhchem::expand_mhchem_in_text(
                r"$\text{Ion: \ce{Fe^{III}}}$"
            )),
            "Ion: Fe^(III)"
        );
        assert_eq!(
            format_mathtext(r"$\text{Cost \ce{\$5} and \ce{A\}B}}$"),
            "Cost $5 and A}B"
        );

        // MEDIUM 5(2): `\\$` outside math enters math mode consistently with `mhchem.rs`
        assert_eq!(format_mathtext(r"\\$\ce{Fe^{III}}$"), r"\\Fe^(III)");
        assert_eq!(
            parse_mathtext_runs(r"\\$\ce{Fe^{III}}$"),
            vec![
                MathRun {
                    text: r"\\".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: false,
                },
                MathRun {
                    text: "Fe".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "III".into(),
                    style: MathRunStyle::Superscript,
                    italic: false,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            format_mathtext(&crate::mhchem::expand_mhchem_in_text(r"\\$\ce{Fe^{III}}$")),
            r"\\Fe^(III)"
        );
        assert_eq!(format_mathtext(r"\\\$5"), r"\\$5");
        assert_eq!(format_mathtext(r"\\\ce{H2O}"), r"\\H₂O");
        assert_eq!(format_mathtext(r"\\ce{H2O}"), r"\\ce{H2O}");

        // MEDIUM 5(5): whitespace after `^`/`_` inside `\ce{...}` does not emit Superscript(" ")
        assert_eq!(format_mathtext(r"$\ce{H^ 2}$"), "H²");
        assert_eq!(
            parse_mathtext_runs(r"$\ce{H^ 2}$"),
            vec![MathRun {
                text: "H²".into(),
                style: MathRunStyle::Normal,
                italic: false,
                in_math: true,
            }]
        );
    }

    #[test]
    fn bracket_delimiters_langle_rangle_floor_ceil_vert() {
        assert_eq!(format_mathtext(r"$\langle{x}\rangle$"), "⟨x⟩");
        assert_eq!(format_mathtext(r"$\langle x \rangle$"), "⟨ x ⟩");
        assert_eq!(format_mathtext(r"$\left\langle\psi\right\rangle$"), "⟨ψ⟩");
        assert_eq!(format_mathtext(r"$\lfloor{x}\rfloor$"), "⌊x⌋");
        assert_eq!(format_mathtext(r"$\lceil{x}\rceil$"), "⌈x⌉");
        assert_eq!(format_mathtext(r"$\lvert{z}\rvert$"), "|z|");
    }

    #[test]
    fn math_alphabets_blackboard_bold_and_calligraphic() {
        assert_eq!(
            format_mathtext(r"$\mathbb{ABCDEFGHIJKLMNOPQRSTUVWXYZ}$"),
            "𝔸𝔹ℂ𝔻𝔼𝔽𝔾ℍ𝕀𝕁𝕂𝕃𝕄ℕ𝕆ℙℚℝ𝕊𝕋𝕌𝕍𝕎𝕏𝕐ℤ"
        );
        assert_eq!(format_mathtext(r"$\mathbb{0123456789}$"), "𝟘𝟙𝟚𝟛𝟜𝟝𝟞𝟟𝟠𝟡");
        assert_eq!(
            format_mathtext(r"$\mathbb{abcdefghijklmnopqrstuvwxyz}$"),
            "𝕒𝕓𝕔𝕕𝕖𝕗𝕘𝕙𝕚𝕛𝕜𝕝𝕞𝕟𝕠𝕡𝕢𝕣𝕤𝕥𝕦𝕧𝕨𝕩𝕪𝕫"
        );
        assert_eq!(
            format_mathtext(r"$\mathcal{ABCDEFGHIJKLMNOPQRSTUVWXYZ}$"),
            "𝒜ℬ𝒞𝒟ℰℱ𝒢ℋℐ𝒥𝒦ℒℳ𝒩𝒪𝒫𝒬ℛ𝒮𝒯𝒰𝒱𝒲𝒳𝒴𝒵"
        );
        assert_eq!(
            format_mathtext(r"$\mathbb{E}[X] \in \mathbb{R}, \mathcal{L}(\theta)$"),
            "𝔼[X] ∈ ℝ, ℒ(θ)"
        );
    }

    #[test]
    fn rich_mathtext_layout_radicals_fractions_accents_matrices_delims_spacing() {
        use crate::{MathFontStyle, MathPrimitive, has_rich_mathtext, layout_mathtext};

        // Fast-path negatives
        assert!(!has_rich_mathtext("Plain Label (s)"));
        assert!(!has_rich_mathtext(r"$\alpha + \beta = x^2$"));
        assert!(!has_rich_mathtext(r"$\hat{D}, x_{\mathrm{crit}}$"));

        // Rich-path positives
        assert!(has_rich_mathtext(r"$\frac{a}{b}$"));
        assert!(has_rich_mathtext(r"$\sqrt[3]{x^2+y^2}$"));
        assert!(has_rich_mathtext(r"$\overline{x+y} + \underline{z}$"));
        assert!(has_rich_mathtext(r"$\widehat{xy} + \widetilde{ab}$"));
        assert!(has_rich_mathtext(
            r"$\begin{pmatrix} a & b \\ c & d \end{pmatrix}$"
        ));
        assert!(has_rich_mathtext(r"$\left(\frac{a}{b}\right)$"));
        assert!(has_rich_mathtext(
            r"$\mathbf{F} + \mathit{x} + \mathsf{S} + \mathtt{code}$"
        ));
        assert!(has_rich_mathtext(r"$a\,b\:c\;d\!e\quad f\qquad g$"));

        // Radical with root index emits hook polyline + horizontal vinculum rule + index span
        let rad = layout_mathtext(r"$\sqrt[3]{x^2 + y^2}$", 12.0, false, "");
        assert_eq!(rad.lines.len(), 1);
        assert!(rad.width_pt > 20.0);
        assert!(
            rad.lines[0]
                .primitives
                .iter()
                .any(|p| matches!(p, MathPrimitive::Rule { .. }))
        );
        assert!(
            rad.lines[0]
                .primitives
                .iter()
                .any(|p| matches!(p, MathPrimitive::Polyline { .. }))
        );
        assert!(rad.lines[0].spans.iter().any(|s| s.text == "3"));

        // Overline & underline emit horizontal rules above and below baseline
        let bars = layout_mathtext(r"$\overline{AB} + \underline{CD}$", 12.0, false, "");
        let rules: Vec<f64> = bars.lines[0]
            .primitives
            .iter()
            .filter_map(|p| match p {
                MathPrimitive::Rule { y, .. } => Some(*y),
                _ => None,
            })
            .collect();
        assert_eq!(rules.len(), 2);
        assert!(rules[0] < 0.0, "overline rule must sit above baseline");
        assert!(rules[1] > 0.0, "underline rule must sit below baseline");

        // Matrices align columns & draw scaled delimiters taller than single line
        for env in ["pmatrix", "bmatrix", "vmatrix", "Bmatrix"] {
            let expr = format!(r"$\begin{{{env}}} a & b \\ c & d \end{{{env}}}$");
            let mat = layout_mathtext(&expr, 12.0, false, "");
            assert!(
                mat.height_pt > 18.0,
                "{env} height ({}) should exceed single-line height",
                mat.height_pt
            );
            assert!(
                mat.lines[0].primitives.len() >= 2,
                "{env} must emit left and right delimiters"
            );
            assert!(mat.lines[0].spans.len() >= 4);
        }

        // Font styles preserved on spans
        let styled = layout_mathtext(
            r"$\mathbf{B} \mathit{I} \mathsf{S} \mathtt{M}$",
            12.0,
            false,
            "",
        );
        let styles: Vec<MathFontStyle> =
            styled.lines[0].spans.iter().map(|s| s.font_style).collect();
        assert!(styles.contains(&MathFontStyle::Bold));
        assert!(styles.contains(&MathFontStyle::Italic));
        assert!(styles.contains(&MathFontStyle::Sans));
        assert!(styles.contains(&MathFontStyle::Mono));

        // Spacing ordering: \! < base < \, < \: < \; < \quad < \qquad
        let w_neg = layout_mathtext(r"$a\!b$", 10.0, false, "").width_pt;
        let w_base = layout_mathtext(r"$ab$", 10.0, false, "").width_pt;
        let w_thin = layout_mathtext(r"$a\,b$", 10.0, false, "").width_pt;
        let w_med = layout_mathtext(r"$a\:b$", 10.0, false, "").width_pt;
        let w_thick = layout_mathtext(r"$a\;b$", 10.0, false, "").width_pt;
        let w_quad = layout_mathtext(r"$a\quad b$", 10.0, false, "").width_pt;
        let w_qquad = layout_mathtext(r"$a\qquad b$", 10.0, false, "").width_pt;
        assert!(w_neg < w_base);
        assert!(w_base < w_thin);
        assert!(w_thin < w_med);
        assert!(w_med < w_thick);
        assert!(w_thick < w_quad);
        assert!(w_quad < w_qquad);
        assert!((w_quad - w_base - 10.0).abs() < 1e-6);
        assert!((w_qquad - w_base - 20.0).abs() < 1e-6);

        // Extensible delimiters scale around fractions, and \left. / \right. emit invisible delimiters
        let delim = layout_mathtext(r"$\left(\frac{a}{b}\right)$", 12.0, false, "");
        assert!(delim.lines[0].primitives.len() >= 3); // left paren + frac rule + right paren
        let half = layout_mathtext(r"$\left.\frac{a}{b}\right|$", 12.0, false, "");
        assert_eq!(half.lines[0].primitives.len(), 2); // frac rule + right bar only

        // Floor / ceiling delimiters and scaled \middle delimiters
        let floor_lay =
            layout_mathtext(r"$\left\lfloor \frac{a}{b} \right\rfloor$", 12.0, false, "");
        assert_eq!(
            floor_lay.lines[0].primitives.len(),
            3,
            "expected lfloor + frac rule + rfloor"
        );
        let ceil_lay = layout_mathtext(r"$\left\lceil x \right\rceil$", 12.0, false, "");
        assert_eq!(
            ceil_lay.lines[0].primitives.len(),
            2,
            "expected lceil + rceil"
        );
        let mid_lay = layout_mathtext(
            r"$\left( \frac{a}{b} \middle| \frac{c}{d} \right)$",
            12.0,
            false,
            "",
        );
        // left paren + frac1 rule + scaled middle bar + frac2 rule + right paren = 5 primitives
        assert_eq!(mid_lay.lines[0].primitives.len(), 5);
        // Verify middle bar spans the full height of the enclosing left/right parentheses
        let y_spans: Vec<f64> = mid_lay.lines[0]
            .primitives
            .iter()
            .filter_map(|p| match p {
                MathPrimitive::Polyline { points, .. } => {
                    let min_y = points.iter().map(|(_, y)| *y).fold(f64::INFINITY, f64::min);
                    let max_y = points
                        .iter()
                        .map(|(_, y)| *y)
                        .fold(f64::NEG_INFINITY, f64::max);
                    Some(max_y - min_y)
                }
                _ => None,
            })
            .collect();
        assert_eq!(y_spans.len(), 3, "left paren + middle bar + right paren");
        assert!(
            (y_spans[1] - y_spans[0]).abs() < 1e-6 && (y_spans[2] - y_spans[0]).abs() < 1e-6,
            "middle bar height ({}) must match enclosing paren height ({})",
            y_spans[1],
            y_spans[0]
        );
        assert!(
            y_spans[1] > 18.0,
            "scaled delimiters must exceed single-line height"
        );
    }

    #[test]
    fn formats_long_arrows_and_geometric_symbols_flat_and_rich() {
        assert_eq!(format_mathtext(r"$A \longrightarrow B$"), "A ⟶ B");
        assert_eq!(
            format_mathtext(
                r"$\longleftarrow \longleftrightarrow \Longrightarrow \Longleftarrow \Longleftrightarrow \longmapsto \mapsto \hookrightarrow \hookleftarrow$"
            ),
            "⟵ ⟷ ⟹ ⟸ ⟺ ⟼ ↦ ↪ ↩"
        );
        assert_eq!(
            format_mathtext(
                r"$\uparrow \downarrow \updownarrow \Uparrow \Downarrow \Updownarrow \nearrow \searrow \swarrow \nwarrow$"
            ),
            "↑ ↓ ↕ ⇑ ⇓ ⇕ ↗ ↘ ↙ ↖"
        );
        assert_eq!(
            format_mathtext(
                r"$\diamond \Diamond \lozenge \blacklozenge \blackdiamond \square \Box \blacksquare \triangle \bigtriangleup \triangledown \bigtriangledown$"
            ),
            "⋄ ◇ ◊ ⧫ ◆ □ □ ■ △ △ ▽ ▽"
        );
        assert_eq!(
            format_mathtext(
                r"$\star \ast \circ \bullet \odot \oplus \otimes \ominus \oslash \dagger \ddagger$"
            ),
            "⋆ ∗ ∘ • ⊙ ⊕ ⊗ ⊖ ⊘ † ‡"
        );

        // Rich 2D layout uses the same symbol table and never leaves literal backslashes.
        let rich = crate::layout_mathtext(
            r"$\frac{A \longrightarrow B}{\diamond + \Diamond + \odot}$",
            12.0,
            false,
            "",
        );
        let joined: String = rich.lines[0]
            .spans
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert!(joined.contains('⟶'), "missing longrightarrow in {joined:?}");
        assert!(joined.contains('⋄'), "missing diamond in {joined:?}");
        assert!(joined.contains('◇'), "missing Diamond in {joined:?}");
        assert!(joined.contains('⊙'), "missing odot in {joined:?}");
        assert!(!joined.contains('\\'), "unexpected backslash in {joined:?}");

        // Canonical metrics must have exact non-zero widths for long arrows and geometric symbols.
        let _guard = crate::heros_metrics::CanonicalFontMetricsGuard::enter();
        assert!(crate::heros_metrics::dejavu_fallback_char_advance_em('⟶').unwrap() > 1.2);
        assert!(crate::heros_metrics::dejavu_fallback_char_advance_em('⋄').unwrap() > 0.5);
    }

    #[test]
    fn tex_command_terminating_space_semantics_flat_runs_and_rich() {
        // Control-word terminating whitespace after Greek/prefix/letterlike symbols is swallowed
        assert_eq!(format_mathtext(r"$\Delta x$"), "Δx");
        assert_eq!(format_mathtext(r"$\alpha y$"), "αy");
        assert_eq!(format_mathtext(r"$\partial t$"), "∂t");
        assert_eq!(format_mathtext(r"$\nabla f$"), "∇f");
        assert_eq!(format_mathtext(r"$\hbar \omega$"), "ℏω");
        assert_eq!(format_mathtext(r"$\Delta x_i$"), "Δxᵢ");
        assert_eq!(format_mathtext(r"$\ell_1$"), "ℓ₁");
        assert_eq!(format_mathtext(r"$\frac{\Delta x}{\Delta t}$"), "Δx/Δt");
        assert_eq!(format_mathtext(r"$\Delta x + \Delta y$"), "Δx + Δy");
        assert_eq!(format_mathtext(r"$-\gamma \Phi$"), "-γΦ");
        assert_eq!(format_mathtext(r"$\Delta \hat{x}$"), "Δx\u{0302}");
        assert_eq!(format_mathtext(r"$\Delta \{x\}$"), "Δ{x}");
        assert_eq!(format_mathtext(r"$\Delta\{x\}$"), "Δ{x}");
        assert_eq!(format_mathtext(r"$\Delta \|x\|$"), "Δ|x|");
        let brace_runs: String = parse_mathtext_runs(r"$\Delta \{x\}$")
            .into_iter()
            .map(|r| r.text)
            .collect();
        assert_eq!(brace_runs, "Δ{x}");
        let brace_rich = crate::layout_mathtext(r"$\Delta \{x\}$", 12.0, false, "");
        let brace_rich_txt: String = brace_rich.lines[0]
            .spans
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert_eq!(brace_rich_txt, "Δ{x}");

        // Positioned runs have zero stray space between symbol and following variable
        assert_eq!(
            parse_mathtext_runs(r"$\Delta x$"),
            vec![
                MathRun {
                    text: "Δ".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$\alpha y$"),
            vec![MathRun {
                text: "αy".into(),
                style: MathRunStyle::Normal,
                italic: true,
                in_math: true,
            }]
        );
        assert_eq!(
            parse_mathtext_runs(r"$\partial t$"),
            vec![
                MathRun {
                    text: "∂".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "t".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
            ]
        );

        // Explicit spacing commands MUST still emit spacing
        assert_eq!(format_mathtext(r"$\Delta\ x$"), "Δ x");
        assert_eq!(
            parse_mathtext_runs(r"$\Delta\ x$"),
            vec![
                MathRun {
                    text: "Δ ".into(),
                    style: MathRunStyle::Normal,
                    italic: false,
                    in_math: true,
                },
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal,
                    italic: true,
                    in_math: true,
                },
            ]
        );

        // Binary operators, relations, named functions, and \text{...} preserve spacing
        assert_eq!(format_mathtext(r"$\theta + 1$"), "θ + 1");
        assert_eq!(format_mathtext(r"$\sin x$"), "sin x");
        assert_eq!(format_mathtext(r"$\cos \theta$"), "cos θ");
        assert_eq!(format_mathtext(r"$\log x$"), "log x");
        assert_eq!(
            format_mathtext(r"$\mathbb{E}[X] \in \mathbb{R}$"),
            "𝔼[X] ∈ ℝ"
        );
        assert_eq!(format_mathtext(r"$a \times b$"), "a × b");
        assert_eq!(format_mathtext(r"$x \to y$"), "x → y");
        assert_eq!(format_mathtext(r"$\text{hello world}$"), "hello world");
        assert_eq!(format_mathtext(r"$\alpha \text{ vs } \beta$"), "α vs β");

        // Rich 2D layout also swallows command-terminating space inside fractions & expressions
        let frac = crate::layout_mathtext(r"$\frac{\Delta x}{\Delta t}$", 12.0, false, "");
        let frac_spans: Vec<&str> = frac.lines[0]
            .spans
            .iter()
            .map(|s| s.text.as_str())
            .collect();
        assert!(
            !frac_spans.iter().any(|t| t.contains(' ')),
            "rich fraction \\frac{{\\Delta x}}{{\\Delta t}} must not contain stray spaces: {frac_spans:?}"
        );
        assert_eq!(frac_spans, vec!["Δ", "x", "Δ", "t"]);

        // Rich 2D layout preserves explicit `\ ` spacing
        let spaced = crate::layout_mathtext(r"$\Delta\ x$", 12.0, false, "");
        let tight = crate::layout_mathtext(r"$\Delta x$", 12.0, false, "");
        assert!(
            spaced.width_pt > tight.width_pt + 2.0,
            "explicit \\  space ({}) must be wider than tight \\Delta x ({})",
            spaced.width_pt,
            tight.width_pt
        );
    }
}
