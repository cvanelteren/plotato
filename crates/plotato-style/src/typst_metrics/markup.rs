use super::math::{lookup_typst_symbol, strip_typst_math_into};

/// Advance past a backslash at `backslash_idx` and the single Unicode scalar value
/// immediately following it (if any), always landing on a valid UTF-8 char boundary.
#[inline]
pub(super) fn skip_escaped(s: &str, backslash_idx: usize) -> usize {
    let next = backslash_idx + 1;
    if next < s.len() {
        next + s[next..].chars().next().map_or(0, char::len_utf8)
    } else {
        s.len()
    }
}

pub(super) fn strip_markup_into(s: &str, out: &mut String) {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let b = bytes[i];

        // Strip carriage returns
        if b == b'\r' {
            i += 1;
            continue;
        }

        // Line comments: `// ...`
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += s[i..].chars().next().map_or(1, char::len_utf8);
            }
            continue;
        }

        // Block comments: `/* ... */` (nested); unterminated comments consume cleanly to EOF
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i < len && depth > 0 {
                if i + 1 < len && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += s[i..].chars().next().map_or(1, char::len_utf8);
                }
            }
            continue;
        }

        // Backslash escape or Typst line break (`\ ` or `\` before newline)
        if b == b'\\' {
            if let Some(next_ch) = s.get(i + 1..).and_then(|t| t.chars().next()) {
                if next_ch == ' ' || next_ch == '\t' || next_ch == '\n' {
                    out.push('\n');
                    i += 1 + next_ch.len_utf8();
                    while i < len && (bytes[i] == b' ' || bytes[i] == b'\t') {
                        i += 1;
                    }
                    if i < len && bytes[i] == b'\n' {
                        i += 1;
                    }
                } else {
                    out.push(next_ch);
                    i += 1 + next_ch.len_utf8();
                }
            } else {
                i += 1;
            }
            continue;
        }

        // Typst math mode: `$...$`
        if b == b'$' {
            if let Some(close_rel) = find_closing_unescaped(s, i + 1, b'$') {
                let inner = &s[i + 1..i + 1 + close_rel];
                strip_typst_math_into(inner, out);
                i = i + 1 + close_rel + 1;
                continue;
            }
            out.push('$');
            i += 1;
            continue;
        }

        // Code expression starting with `#`
        if b == b'#' {
            if let Some(next_i) = consume_hash_expr(s, i, out) {
                i = next_i;
                continue;
            }
            i += 1;
            continue;
        }

        // Raw inline / fenced code: `` `...` `` or ```` ```...``` ````
        if b == b'`' {
            let mut tick_count = 0;
            while i + tick_count < len && bytes[i + tick_count] == b'`' {
                tick_count += 1;
            }
            let start = i + tick_count;
            let delim = &s[i..start];
            if let Some(end_rel) = s[start..].find(delim) {
                let mut inner = &s[start..start + end_rel];
                if tick_count >= 3 {
                    // Strip optional language tag on first line
                    if let Some(nl) = inner.find('\n') {
                        inner = &inner[nl + 1..];
                    }
                }
                out.push_str(inner);
                i = start + end_rel + tick_count;
                continue;
            }
            i = start;
            continue;
        }

        // Strong `*...*`
        if b == b'*' {
            if let Some(close_rel) = find_closing_unescaped(s, i + 1, b'*') {
                strip_markup_into(&s[i + 1..i + 1 + close_rel], out);
                i = i + 1 + close_rel + 1;
                continue;
            }
            i += 1;
            continue;
        }

        // Emphasis `_..._` (avoid stripping word-internal underscores like `foo_bar`)
        if b == b'_' {
            let prev_is_alnum = i > 0
                && s[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric());
            if !prev_is_alnum && let Some(close_rel) = find_closing_emphasis_underscore(s, i + 1) {
                strip_markup_into(&s[i + 1..i + 1 + close_rel], out);
                i = i + 1 + close_rel + 1;
                continue;
            }
            out.push('_');
            i += 1;
            continue;
        }

        // Non-breaking space `~`
        if b == b'~' {
            out.push(' ');
            i += 1;
            continue;
        }

        // Bare content brackets `[...]`
        if b == b'[' {
            if let Some(close_rel) = find_matching_delim(&s[i + 1..], b'[', b']') {
                strip_markup_into(&s[i + 1..i + 1 + close_rel], out);
                i = i + 1 + close_rel + 1;
                continue;
            }
            i += 1;
            continue;
        }

        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
}

pub(super) fn find_closing_unescaped(s: &str, start: usize, delim: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = start;
    while i < len {
        if bytes[i] == b'\\' {
            i = skip_escaped(s, i);
            continue;
        }
        if bytes[i] == delim {
            return Some(i - start);
        }
        i += s[i..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

fn find_closing_emphasis_underscore(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = start;
    while i < len {
        if bytes[i] == b'\\' {
            i = skip_escaped(s, i);
            continue;
        }
        if bytes[i] == b'_' {
            let next_is_alnum = s[i + 1..]
                .chars()
                .next()
                .is_some_and(|c| c.is_alphanumeric());
            if !next_is_alnum {
                return Some(i - start);
            }
            i += 1;
            continue;
        }
        i += s[i..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

pub(super) fn find_matching_delim(s: &str, open: u8, close: u8) -> Option<usize> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    let mut depth = 1usize;
    let mut in_string = false;

    while i < len {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i = skip_escaped(s, i);
                continue;
            }
            if b == b'"' {
                in_string = false;
                i += 1;
                continue;
            }
            i += s[i..].chars().next().map_or(1, char::len_utf8);
            continue;
        }
        if b == b'\\' {
            i = skip_escaped(s, i);
            continue;
        }
        if open == b'(' && b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if b == open {
            depth += 1;
            i += 1;
        } else if b == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
            i += 1;
        } else {
            i += s[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    None
}

pub(super) fn consume_hash_expr(s: &str, hash_idx: usize, out: &mut String) -> Option<usize> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut i = hash_idx + 1;
    if i >= len {
        return None;
    }

    // `#{ ... }` code block -> strip entirely
    if bytes[i] == b'{' {
        if let Some(close_rel) = find_matching_delim(&s[i + 1..], b'{', b'}') {
            return Some(i + 1 + close_rel + 1);
        }
        return Some(len);
    }

    // `#[...]` content block -> unwrap
    if bytes[i] == b'[' {
        if let Some(close_rel) = find_matching_delim(&s[i + 1..], b'[', b']') {
            strip_markup_into(&s[i + 1..i + 1 + close_rel], out);
            return Some(i + 1 + close_rel + 1);
        }
        return Some(i + 1);
    }

    // Parse dotted identifier path: e.g. `text`, `sym.alpha`, `math.bold`, `super`
    let ident_start = i;
    while i < len
        && (bytes[i].is_ascii_alphanumeric()
            || bytes[i] == b'_'
            || bytes[i] == b'-'
            || bytes[i] == b'.')
    {
        i += 1;
    }
    if i == ident_start {
        return None;
    }
    let ident = &s[ident_start..i];

    // Non-content statements (`#set ...`, `#let ...`, `#show ...`, `#import ...`)
    if matches!(ident, "set" | "let" | "show" | "import" | "include") {
        while i < len && bytes[i] != b';' && bytes[i] != b'\n' {
            i += s[i..].chars().next().map_or(1, char::len_utf8);
        }
        if i < len && bytes[i] == b';' {
            i += 1;
        }
        return Some(i);
    }

    // `#sym.<name>`
    if let Some(sym_name) = ident.strip_prefix("sym.") {
        out.push_str(lookup_typst_symbol(sym_name).unwrap_or("α"));
        return Some(i);
    }

    // Optional `(...)` argument list
    let mut args_slice: Option<&str> = None;
    if i < len && bytes[i] == b'(' {
        if let Some(close_rel) = find_matching_delim(&s[i + 1..], b'(', b')') {
            args_slice = Some(&s[i + 1..i + 1 + close_rel]);
            i = i + 1 + close_rel + 1;
        } else {
            return Some(len);
        }
    }

    // Zero or more trailing `[...]` content blocks
    let mut had_content_block = false;
    while i < len && bytes[i] == b'[' {
        if let Some(close_rel) = find_matching_delim(&s[i + 1..], b'[', b']') {
            had_content_block = true;
            strip_markup_into(&s[i + 1..i + 1 + close_rel], out);
            i = i + 1 + close_rel + 1;
        } else {
            break;
        }
    }

    if had_content_block {
        return Some(i);
    }

    // Directives without trailing `[...]`
    match ident {
        "h" => {
            out.push(' ');
            return Some(i);
        }
        "v" | "parbreak" | "pagebreak" | "colbreak" | "place" | "hide" => {
            return Some(i);
        }
        "linebreak" => {
            out.push('\n');
            return Some(i);
        }
        _ => {}
    }

    // If `#fn(...)` had positional content `[...]` or string `"..."` args (e.g. `#text(fill: red, "Peak")`),
    // extract those positional visible payloads.
    if let Some(args) = args_slice {
        extract_positional_visible_args(args, out);
        return Some(i);
    }

    // Bare `#ident` (e.g. user `#let` macro invocation like `#peak`): emit a conservative
    // single-token fallback so layout doesn't collapse it to zero width.
    if let Some(sym) = lookup_typst_symbol(ident) {
        out.push_str(sym);
    } else {
        out.push_str(ident);
    }
    Some(i)
}

fn extract_positional_visible_args(args: &str, out: &mut String) {
    for raw_arg in split_top_level_args(args) {
        let arg = raw_arg.trim();
        if arg.is_empty() || is_named_arg(arg) {
            continue;
        }
        if arg.starts_with('[') && arg.ends_with(']') && arg.len() >= 2 {
            strip_markup_into(&arg[1..arg.len() - 1], out);
        } else if arg.starts_with('"') && arg.ends_with('"') && arg.len() >= 2 {
            unescape_typst_string_into(&arg[1..arg.len() - 1], out);
        }
    }
}

pub(super) fn is_named_arg(arg: &str) -> bool {
    let bytes = arg.as_bytes();
    let mut i = 0;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'-')
    {
        i += 1;
    }
    if i == 0 {
        return false;
    }
    arg[i..].trim_start().starts_with(':')
}

pub(super) fn unescape_typst_string_into(s: &str, out: &mut String) {
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                match next {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    _ => out.push(next),
                }
            }
        } else {
            out.push(c);
        }
    }
}

pub(super) fn split_top_level_args(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    let mut brace = 0usize;
    let mut in_str = false;

    while i < len {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i = skip_escaped(s, i);
                continue;
            }
            if b == b'"' {
                in_str = false;
                i += 1;
                continue;
            }
            i += s[i..].chars().next().map_or(1, char::len_utf8);
            continue;
        }
        if b == b'\\' {
            i = skip_escaped(s, i);
            continue;
        }
        match b {
            b'"' => {
                in_str = true;
                i += 1;
            }
            b'(' => {
                paren += 1;
                i += 1;
            }
            b')' => {
                paren = paren.saturating_sub(1);
                i += 1;
            }
            b'[' => {
                bracket += 1;
                i += 1;
            }
            b']' => {
                bracket = bracket.saturating_sub(1);
                i += 1;
            }
            b'{' => {
                brace += 1;
                i += 1;
            }
            b'}' => {
                brace = brace.saturating_sub(1);
                i += 1;
            }
            b',' if paren == 0 && bracket == 0 && brace == 0 => {
                parts.push(&s[start..i]);
                i += 1;
                start = i;
            }
            _ => {
                i += s[i..].chars().next().map_or(1, char::len_utf8);
            }
        }
    }
    parts.push(&s[start..]);
    parts
}
