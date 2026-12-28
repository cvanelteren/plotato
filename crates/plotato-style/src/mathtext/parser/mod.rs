mod commands_runs;
mod commands_str;

use super::*;
use crate::mhchem::{to_subscript_char, to_superscript_char};
use commands_str::{push_subscript, push_superscript};

pub(crate) fn format_math_span(math: &str) -> String {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group(false)
}

pub(super) fn parse_math_span_runs(math: &str, out: &mut Vec<MathRun>) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, MathItalicMode::MathAuto, out);
}

pub(super) fn parse_math_span_runs_with_mode(
    math: &str,
    mode: MathItalicMode,
    out: &mut Vec<MathRun>,
) {
    let mut parser = MathParser { src: math, pos: 0 };
    parser.parse_group_runs(false, mode, out);
}

pub(super) fn try_unicode_superscript(arg: &str) -> Option<String> {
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

pub(super) fn try_unicode_subscript(arg: &str) -> Option<String> {
    if arg.chars().any(char::is_alphabetic) {
        return None;
    }
    let mut mapped = String::with_capacity(arg.len());
    for ch in arg.chars() {
        mapped.push(to_subscript_char(ch)?);
    }
    Some(mapped)
}

pub(super) struct MathParser<'a> {
    pub(super) src: &'a str,
    pub(super) pos: usize,
}

impl<'a> MathParser<'a> {
    pub(super) fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    pub(super) fn peek_char(&self) -> Option<char> {
        self.rest().chars().next()
    }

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

    pub(super) fn skip_command_terminating_space(&mut self, cmd: &str) {
        self.pos += command_terminating_space_len(cmd, self.rest());
    }

    /// Parse math tokens until end of input or `}` (when `stop_at_brace` is true).
    pub(super) fn parse_group(&mut self, stop_at_brace: bool) -> String {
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
    pub(super) fn parse_group_runs(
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

    pub(super) fn parse_braced_or_single_math_runs(
        &mut self,
        italic_mode: MathItalicMode,
    ) -> Vec<MathRun> {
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

    pub(super) fn flush_runs_space(runs: &mut Vec<MathRun>, pending_space: &mut bool) {
        if *pending_space && !runs.is_empty() && !runs_end_with_space(runs) {
            push_run_char(runs, MathRunStyle::Normal, false, true, ' ');
        }
        *pending_space = false;
    }

    pub(super) fn append_runs_with_space(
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
}
