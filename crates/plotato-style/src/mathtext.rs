//! Native scientific TeX/mathtext formatting to Unicode and positioned spans.
//!
//! Converts `$...$` math spans (Greek letters, accents, operators, relations,
//! superscripts, subscripts, and text wrappers) into crisp Unicode runs and
//! positioned sub/superscript spans that render identically across SVG, PDF,
//! and GPU backends without requiring a TeX engine.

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
}

/// Returns `true` for Unicode combining diacritical marks (e.g. U+0302 circumflex
/// used by `\hat{D}` / `\hat{\lambda}` / `\hat{\alpha}`) that attach to the
/// preceding base glyph with zero horizontal advance.
#[inline]
pub fn is_combining_mark(ch: char) -> bool {
    matches!(ch, '\u{0300}'..='\u{036F}' | '\u{20D0}'..='\u{20FF}')
}

fn push_run(runs: &mut Vec<MathRun>, style: MathRunStyle, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = runs.last_mut()
        && last.style == style
    {
        last.text.push_str(text);
        return;
    }
    runs.push(MathRun {
        text: text.to_string(),
        style,
    });
}

fn push_run_char(runs: &mut Vec<MathRun>, style: MathRunStyle, ch: char) {
    if let Some(last) = runs.last_mut()
        && last.style == style
    {
        last.text.push(ch);
        return;
    }
    let mut s = String::with_capacity(ch.len_utf8());
    s.push(ch);
    runs.push(MathRun { text: s, style });
}

fn runs_end_with_space(runs: &[MathRun]) -> bool {
    runs.last().is_some_and(|r| r.text.ends_with(' '))
}

/// Parse scientific TeX `$...$` math expressions into positioned runs.
///
/// - Plain text without `$` or `\` takes a zero-inspection fast path.
/// - Subscripts/superscripts representable purely in Unicode (`x^2`, `t_0`, `10^{-3}`)
///   remain in [`MathRunStyle::Normal`] for byte-identical SVG/PDF simplicity.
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
        }];
    }

    let mut runs: Vec<MathRun> = Vec::new();
    let mut i = 0;
    let bytes = input.as_bytes();
    let len = bytes.len();

    while i < len {
        if bytes[i] == b'\\' {
            if i + 1 < len && bytes[i + 1] == b'$' {
                push_run_char(&mut runs, MathRunStyle::Normal, '$');
                i += 2;
            } else {
                push_run_char(&mut runs, MathRunStyle::Normal, '\\');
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

            push_run_char(&mut runs, MathRunStyle::Normal, '$');
            i += 1;
            continue;
        }

        let ch = input[i..].chars().next().unwrap();
        push_run_char(&mut runs, MathRunStyle::Normal, ch);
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
                push_run(lines.last_mut().unwrap(), run.style, trimmed);
            }
            continue;
        }
        let mut parts = run.text.split('\n');
        if let Some(first) = parts.next() {
            let clean = first.trim_end_matches('\r');
            if !clean.is_empty() {
                push_run(lines.last_mut().unwrap(), run.style, clean);
            }
        }
        for part in parts {
            lines.push(Vec::new());
            let clean = part.trim_end_matches('\r');
            if !clean.is_empty() {
                push_run(lines.last_mut().unwrap(), run.style, clean);
            }
        }
    }
    lines
}

/// Convert scientific TeX `$...$` math expressions in `input` to Unicode text.
///
/// - Plain text without `$` or `\` takes a zero-inspection fast path and returns unchanged.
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
            if i + 1 < len && bytes[i + 1] == b'$' {
                out.push('$');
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
fn find_closing_dollar(s: &str) -> Option<usize> {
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

fn format_math_span(math: &str) -> String {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group(false)
}

fn parse_math_span_runs(math: &str, out: &mut Vec<MathRun>) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, out);
}

fn apply_combining_accent(base: &str, combining: char) -> String {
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

fn lookup_accent_mark(cmd: &str) -> Option<char> {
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

    /// Parse math tokens into styled [`MathRun`]s (positioned sub/superscript spans).
    fn parse_group_runs(&mut self, stop_at_brace: bool, runs: &mut Vec<MathRun>) {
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
                let arg = self.parse_script_arg();
                if arg.is_empty() {
                    if self.pos == self.src.len() {
                        push_run_char(runs, MathRunStyle::Normal, ch);
                    }
                } else if is_sup {
                    if let Some(uni) = try_unicode_superscript(&arg) {
                        push_run(runs, MathRunStyle::Normal, &uni);
                    } else {
                        push_run(runs, MathRunStyle::Superscript, &arg);
                    }
                } else if let Some(uni) = try_unicode_subscript(&arg) {
                    push_run(runs, MathRunStyle::Normal, &uni);
                } else {
                    push_run(runs, MathRunStyle::Subscript, &arg);
                }
                continue;
            }

            if ch == '{' {
                self.next_char();
                let before_len = runs.len();
                let mut inner_runs = Vec::new();
                self.parse_group_runs(true, &mut inner_runs);
                if !inner_runs.is_empty() {
                    let starts_space = inner_runs.first().is_some_and(|r| r.text.starts_with(' '));
                    if pending_space
                        && !starts_space
                        && !runs_end_with_space(runs)
                        && before_len > 0
                    {
                        push_run_char(runs, MathRunStyle::Normal, ' ');
                    }
                    pending_space = false;
                    for r in inner_runs {
                        push_run(runs, r.style, &r.text);
                    }
                }
                continue;
            }

            if ch == '\\' {
                let had_prior = !runs.is_empty() && !runs_end_with_space(runs);
                let mut tmp = String::new();
                if had_prior {
                    tmp.push('\x01');
                }
                let mut cmd_space = pending_space && had_prior;
                self.parse_command(&mut tmp, &mut cmd_space);
                let emitted = tmp.strip_prefix('\x01').unwrap_or(&tmp);
                if !emitted.is_empty() {
                    push_run(runs, MathRunStyle::Normal, emitted);
                }
                pending_space = cmd_space;
                continue;
            }

            self.next_char();
            if pending_space && !runs_end_with_space(runs) {
                push_run_char(runs, MathRunStyle::Normal, ' ');
            }
            pending_space = false;
            push_run_char(runs, MathRunStyle::Normal, ch);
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
                '\\' => match self.peek_char() {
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
                },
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

        // Math font wrappers (strip wrapper, parse inner math cleanly)
        if matches!(
            cmd,
            "mathrm" | "mathbf" | "mathit" | "mathsf" | "mathtt" | "mathcal" | "operatorname"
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

fn lookup_latex_symbol(cmd: &str) -> Option<&'static str> {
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
        "uparrow" => "↑",
        "downarrow" => "↓",
        "updownarrow" => "↕",
        "degree" => "°",
        "circ" => "∘",
        "ell" => "ℓ",
        "hbar" => "ℏ",
        "angstrom" | "AA" => "Å",
        "angle" => "∠",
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
        "oplus" => "⊕",
        "otimes" => "⊗",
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
        "ker" => "ker",
        "Pr" => "Pr",
        "mod" => "mod",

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
                    style: MathRunStyle::Normal
                },
                MathRun {
                    text: "crit".into(),
                    style: MathRunStyle::Subscript
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$r_{\mathrm{switch}}$"),
            vec![
                MathRun {
                    text: "r".into(),
                    style: MathRunStyle::Normal
                },
                MathRun {
                    text: "switch".into(),
                    style: MathRunStyle::Subscript
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$x^*$"),
            vec![
                MathRun {
                    text: "x".into(),
                    style: MathRunStyle::Normal
                },
                MathRun {
                    text: "*".into(),
                    style: MathRunStyle::Superscript
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$h_\pm$"),
            vec![
                MathRun {
                    text: "h".into(),
                    style: MathRunStyle::Normal
                },
                MathRun {
                    text: "±".into(),
                    style: MathRunStyle::Subscript
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$t_{2.4}$"),
            vec![
                MathRun {
                    text: "t".into(),
                    style: MathRunStyle::Normal
                },
                MathRun {
                    text: "2.4".into(),
                    style: MathRunStyle::Subscript
                },
            ]
        );
        assert_eq!(
            parse_mathtext_runs(r"$x^2 + t_0$"),
            vec![MathRun {
                text: "x² + t₀".into(),
                style: MathRunStyle::Normal
            }]
        );
    }
}
