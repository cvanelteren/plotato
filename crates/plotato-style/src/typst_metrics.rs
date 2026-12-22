//! Lightweight Typst markup stripper for layout text-size estimation.
//!
//! Extracts the approximate visible display text from common Typst markup and
//! math expressions so layout gutters, legend widths, colorbar spacing, and
//! annotation bounding boxes reflect rendered text dimensions rather than raw
//! Typst source length.

/// Extract approximate visible text from Typst markup for width/height metrics.
///
/// Handles:
/// - `#ident(...)[body]` and `#ident[body]` (recursively unwraps `body`)
/// - `#h(...)` -> single space, `#v(...)` -> empty, `#linebreak()` -> newline
/// - `#sym.<name>` -> single Unicode symbol (e.g. `#sym.alpha` -> `α`)
/// - `*bold*`, `_emph_`, `` `code` `` delimiters -> inner text
/// - `$...$` Typst math -> reduces `frac(a, b)` to wider of `a`/`b`,
///   `sqrt(x)` -> `√x`, `bold(x)`/`upright(x)`/`cal(x)`/`bb(x)` -> `x`,
///   `sum`/`int`/`integral`/`prod`/`product` -> `∑`/`∫`/`∏`, and Greek names
///   `alpha`..`omega` / `Gamma`..`Omega` -> single Greek characters.
pub fn strip_typst_markup_for_metrics(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    strip_markup_into(input, &mut out);
    out
}

/// Return `true` if `input` contains a Typst math span with vertically stacked
/// constructs (`frac(`, `mat(`, `binom(`, `cases(`, `display(`) that need extra
/// vertical headroom in layout.
pub fn has_typst_tall_math(input: &str) -> bool {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i] == b'\\' {
            i = skip_escaped(input, i);
            continue;
        }
        if bytes[i] == b'$' {
            if let Some(close_rel) = find_closing_unescaped(input, i + 1, b'$') {
                let inner = &input[i + 1..i + 1 + close_rel];
                if inner.contains("frac(")
                    || inner.contains("mat(")
                    || inner.contains("binom(")
                    || inner.contains("cases(")
                    || inner.contains("display(")
                {
                    return true;
                }
                i = i + 1 + close_rel + 1;
                continue;
            }
            break;
        }
        let ch = input[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    false
}

/// Return `true` if `input` contains inline Typst bold formatting (`*...*`, `#strong[...]`,
/// or `weight: "bold"` / `"semibold"` / `"extrabold"` / `"black"`) outside `$...$` math spans.
pub fn has_typst_inline_bold(input: &str) -> bool {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        let b = bytes[i];
        if b == b'\\' {
            i = skip_escaped(input, i);
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += input[i..].chars().next().map_or(1, char::len_utf8);
            }
            continue;
        }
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
                    i += input[i..].chars().next().map_or(1, char::len_utf8);
                }
            }
            continue;
        }
        if b == b'$' {
            if let Some(close_rel) = find_closing_unescaped(input, i + 1, b'$') {
                i = i + 1 + close_rel + 1;
                continue;
            }
            break;
        }
        if b == b'*' {
            if let Some(close_rel) = find_closing_unescaped(input, i + 1, b'*')
                && close_rel > 0
            {
                return true;
            }
            i += 1;
            continue;
        }
        if b == b'#' {
            let rest = &input[i + 1..];
            if rest.starts_with("strong[") || rest.starts_with("strong(") {
                return true;
            }
        }
        if input[i..].starts_with("weight:") {
            let after = input[i + "weight:".len()..].trim_start();
            if after.starts_with("\"bold\"")
                || after.starts_with("\"semibold\"")
                || after.starts_with("\"extrabold\"")
                || after.starts_with("\"black\"")
            {
                return true;
            }
        }
        i += input[i..].chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// Advance past a backslash at `backslash_idx` and the single Unicode scalar value
/// immediately following it (if any), always landing on a valid UTF-8 char boundary.
#[inline]
fn skip_escaped(s: &str, backslash_idx: usize) -> usize {
    let next = backslash_idx + 1;
    if next < s.len() {
        next + s[next..].chars().next().map_or(0, char::len_utf8)
    } else {
        s.len()
    }
}

fn strip_markup_into(s: &str, out: &mut String) {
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
                let ch = s[i..].chars().next().unwrap();
                i += ch.len_utf8();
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
                    let ch = s[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                }
            }
            continue;
        }

        // Backslash escape or Typst line break (`\ ` or `\` before newline)
        if b == b'\\' {
            if i + 1 < len {
                let next_ch = s[i + 1..].chars().next().unwrap();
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

        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn find_closing_unescaped(s: &str, start: usize, delim: u8) -> Option<usize> {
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
        let ch = s[i..].chars().next().unwrap();
        i += ch.len_utf8();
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
        let ch = s[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    None
}

fn find_matching_delim(s: &str, open: u8, close: u8) -> Option<usize> {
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
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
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
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
        }
    }
    None
}

fn consume_hash_expr(s: &str, hash_idx: usize, out: &mut String) -> Option<usize> {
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
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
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

fn is_named_arg(arg: &str) -> bool {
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

fn unescape_typst_string_into(s: &str, out: &mut String) {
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

fn split_top_level_args(s: &str) -> Vec<&str> {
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
            let ch = s[i..].chars().next().unwrap();
            i += ch.len_utf8();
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
                let ch = s[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
        }
    }
    parts.push(&s[start..]);
    parts
}

fn strip_typst_math_into(math: &str, out: &mut String) {
    let trimmed = math.trim();
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        let b = bytes[i];

        if b == b'\r' {
            i += 1;
            continue;
        }

        // Escaped char inside math
        if b == b'\\' {
            if i + 1 < len {
                let next_ch = trimmed[i + 1..].chars().next().unwrap();
                if next_ch == ' ' || next_ch == '\n' {
                    out.push(' ');
                } else {
                    out.push(next_ch);
                }
                i += 1 + next_ch.len_utf8();
            } else {
                i += 1;
            }
            continue;
        }

        // Quoted upright text inside Typst math: `"m/s"`
        if b == b'"' {
            let start = i + 1;
            i = start;
            while i < len {
                if bytes[i] == b'\\' {
                    i = skip_escaped(trimmed, i);
                    continue;
                }
                if bytes[i] == b'"' {
                    break;
                }
                let ch = trimmed[i..].chars().next().unwrap();
                i += ch.len_utf8();
            }
            unescape_typst_string_into(&trimmed[start..i.min(len)], out);
            if i < len && bytes[i] == b'"' {
                i += 1;
            }
            continue;
        }

        // Embedded `#...` inside math
        if b == b'#' {
            if let Some(next_i) = consume_hash_expr(trimmed, i, out) {
                i = next_i;
                continue;
            }
            i += 1;
            continue;
        }

        // Subscript / superscript operators: strip `_`/`^` and outer parens of `_(...)`/`^(...)`
        if b == b'_' || b == b'^' {
            i += 1;
            if i < len && bytes[i] == b'(' {
                if let Some(close_rel) = find_matching_delim(&trimmed[i + 1..], b'(', b')') {
                    strip_typst_math_into(&trimmed[i + 1..i + 1 + close_rel], out);
                    i = i + 1 + close_rel + 1;
                }
            }
            continue;
        }

        // Multi-char operators
        if trimmed[i..].starts_with("<->") {
            out.push('↔');
            i += 3;
            continue;
        }
        if trimmed[i..].starts_with("<=>") {
            out.push('⇔');
            i += 3;
            continue;
        }
        if trimmed[i..].starts_with("|->") {
            out.push('↦');
            i += 3;
            continue;
        }
        if trimmed[i..].starts_with("->") {
            out.push('→');
            i += 2;
            continue;
        }
        if trimmed[i..].starts_with("<-") {
            out.push('←');
            i += 2;
            continue;
        }
        if trimmed[i..].starts_with("=>") {
            out.push('⇒');
            i += 2;
            continue;
        }
        if trimmed[i..].starts_with("<=") {
            out.push('≤');
            i += 2;
            continue;
        }
        if trimmed[i..].starts_with(">=") {
            out.push('≥');
            i += 2;
            continue;
        }
        if trimmed[i..].starts_with("!=") {
            out.push('≠');
            i += 2;
            continue;
        }

        // Identifier / function call (including dotted names like `theta.alt`, `dot.op`, `plus.minus`)
        if b.is_ascii_alphabetic() {
            let start = i;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'.') {
                i += 1;
            }
            let word = &trimmed[start..i];
            if i < len && bytes[i] == b'(' {
                if let Some(close_rel) = find_matching_delim(&trimmed[i + 1..], b'(', b')') {
                    let arg_str = &trimmed[i + 1..i + 1 + close_rel];
                    i = i + 1 + close_rel + 1;
                    reduce_typst_math_call(word, arg_str, out);
                    continue;
                }
            }
            if let Some(sym) = lookup_typst_symbol(word) {
                out.push_str(sym);
            } else {
                out.push_str(word);
            }
            continue;
        }

        // Whitespace: collapse runs
        if b.is_ascii_whitespace() {
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            continue;
        }

        let ch = trimmed[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
}

fn reduce_typst_math_call(name: &str, arg_str: &str, out: &mut String) {
    let short = name.strip_prefix("math.").unwrap_or(name);
    let args = split_top_level_args(arg_str);

    match short {
        "frac" => {
            let mut a = String::new();
            let mut b = String::new();
            if let Some(first) = args.first() {
                strip_typst_math_into(first, &mut a);
            }
            if let Some(second) = args.get(1) {
                strip_typst_math_into(second, &mut b);
            }
            if a.chars().count() >= b.chars().count() {
                out.push_str(a.trim());
            } else {
                out.push_str(b.trim());
            }
        }
        "sqrt" => {
            out.push('√');
            if let Some(first) = args.first() {
                strip_typst_math_into(first, out);
            }
        }
        "root" => {
            out.push('√');
            if let Some(radicand) = args.get(1).or_else(|| args.first()) {
                strip_typst_math_into(radicand, out);
            }
        }
        "bold" | "upright" | "italic" | "cal" | "bb" | "sans" | "mono" | "serif" | "frak"
        | "display" | "inline" | "limits" | "scripts" | "op" | "hat" | "bar" | "macron" | "vec"
        | "arrow" | "tilde" | "dot" | "dot.double" | "ddot" | "overline" | "underline"
        | "overbrace" | "underbrace" | "accent" | "cancel" | "lr" | "abs" | "norm" | "floor"
        | "ceil" | "round" | "text" => {
            if let Some(first) = args.iter().find(|a| !is_named_arg(a.trim())) {
                strip_typst_math_into(first, out);
            }
        }
        "binom" => {
            let mut a = String::new();
            let mut b = String::new();
            if let Some(first) = args.first() {
                strip_typst_math_into(first, &mut a);
            }
            if let Some(second) = args.get(1) {
                strip_typst_math_into(second, &mut b);
            }
            out.push('(');
            if a.chars().count() >= b.chars().count() {
                out.push_str(a.trim());
            } else {
                out.push_str(b.trim());
            }
            out.push(')');
        }
        "mat" | "cases" => {
            // Keep widest row across `;`-separated rows
            let mut best = String::new();
            for row in arg_str.split(';') {
                let mut row_txt = String::new();
                for cell in split_top_level_args(row) {
                    let t = cell.trim();
                    if is_named_arg(t) {
                        continue;
                    }
                    if !row_txt.is_empty() {
                        row_txt.push(' ');
                    }
                    strip_typst_math_into(t, &mut row_txt);
                }
                if row_txt.chars().count() > best.chars().count() {
                    best = row_txt;
                }
            }
            out.push('(');
            out.push_str(best.trim());
            out.push(')');
        }
        _ => {
            // Unknown math function: preserve name + simplified args
            out.push_str(short);
            out.push('(');
            let mut first_arg = true;
            for a in args {
                if !first_arg {
                    out.push_str(", ");
                }
                first_arg = false;
                strip_typst_math_into(a, out);
            }
            out.push(')');
        }
    }
}

fn lookup_typst_symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        // Greek lowercase
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "epsilon.alt" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" => "θ",
        "theta.alt" => "ϑ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "omicron" => "ο",
        "pi" => "π",
        "pi.alt" => "ϖ",
        "rho" => "ρ",
        "rho.alt" => "ϱ",
        "sigma" => "σ",
        "sigma.alt" => "ς",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" | "phi.alt" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",

        // Greek uppercase
        "Alpha" => "Α",
        "Beta" => "Β",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Epsilon" => "Ε",
        "Zeta" => "Ζ",
        "Eta" => "Η",
        "Theta" => "Θ",
        "Iota" => "Ι",
        "Kappa" => "Κ",
        "Lambda" => "Λ",
        "Mu" => "Μ",
        "Nu" => "Ν",
        "Xi" => "Ξ",
        "Omicron" => "Ο",
        "Pi" => "Π",
        "Rho" => "Ρ",
        "Sigma" => "Σ",
        "Tau" => "Τ",
        "Upsilon" => "Υ",
        "Phi" => "Φ",
        "Chi" => "Χ",
        "Psi" => "Ψ",
        "Omega" => "Ω",

        // Big operators
        "sum" => "∑",
        "int" | "integral" | "integral.cont" => "∫",
        "integral.double" => "∬",
        "integral.triple" => "∭",
        "prod" | "product" => "∏",

        // Common symbols & spacing
        "infinity" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "plus.minus" => "±",
        "minus.plus" => "∓",
        "times" => "×",
        "dot.op" | "dot.c" => "·",
        "div" => "÷",
        "approx" => "≈",
        "equiv" => "≡",
        "tilde.op" => "∼",
        "tilde.eq" => "≃",
        "tilde.equiv" => "≅",
        "prop" => "∝",
        "arrow.r" => "→",
        "arrow.l" => "←",
        "arrow.l.r" => "↔",
        "arrow.r.double" => "⇒",
        "arrow.l.double" => "⇐",
        "arrow.l.r.double" => "⇔",
        "in" => "∈",
        "in.not" => "∉",
        "subset" => "⊂",
        "subset.eq" => "⊆",
        "supset" => "⊃",
        "supset.eq" => "⊇",
        "union" => "∪",
        "inter" => "∩",
        "forall" => "∀",
        "exists" => "∃",
        "not" => "¬",
        "emptyset" => "∅",
        "degree" => "°",
        "circle.small" => "∘",
        "planck" | "planck.reduce" => "ℏ",
        "ell" => "ℓ",
        "dots.h" | "dots.c" => "…",
        "chevron.l" => "⟨",
        "chevron.r" => "⟩",
        "star.op" => "⋆",
        "dagger" => "†",
        "dagger.double" => "‡",
        "aleph" => "ℵ",
        "prime" => "′",
        "thin" | "med" | "thick" | "quad" | "wide" | "space" => " ",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{has_typst_tall_math, strip_typst_markup_for_metrics};

    #[test]
    fn unwraps_styled_typst_functions_and_inline_markup() {
        assert_eq!(strip_typst_markup_for_metrics("#text(fill: red)[$x$]"), "x");
        assert_eq!(
            strip_typst_markup_for_metrics("#text(fill: red)[*Peak*]"),
            "Peak"
        );
        assert_eq!(
            strip_typst_markup_for_metrics("Signal _alpha_ `v1` #super[2]"),
            "Signal alpha v1 2"
        );
        assert_eq!(
            strip_typst_markup_for_metrics("A#h(4pt)B #sym.alpha"),
            "A B α"
        );
        assert_eq!(
            strip_typst_markup_for_metrics("#highlight(fill: yellow)[#text(weight: \"bold\")[Hi]]"),
            "Hi"
        );
    }

    #[test]
    fn reduces_typst_math_constructs_to_realistic_visible_length() {
        assert_eq!(strip_typst_markup_for_metrics("$frac(a + b, c)$"), "a + b");
        assert_eq!(strip_typst_markup_for_metrics("$sqrt(x)$"), "√x");
        assert_eq!(
            strip_typst_markup_for_metrics("$bold(F) + cal(L) + bb(R) + upright(d) x$"),
            "F + L + R + d x"
        );
        let complex =
            strip_typst_markup_for_metrics("$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$");
        assert!(complex.contains('∑'), "got: {complex}");
        assert!(complex.contains('α'), "got: {complex}");
        assert!(
            complex.chars().count() < 26,
            "expected compact visible length, got {}: {complex}",
            complex.chars().count()
        );
        assert!(has_typst_tall_math("$x_t = frac(a + b, c)$"));
        assert!(!has_typst_tall_math("$x_t = alpha + beta$"));
    }

    #[test]
    fn preserves_word_internal_underscores_and_escapes() {
        assert_eq!(strip_typst_markup_for_metrics("foo_bar"), "foo_bar");
        assert_eq!(strip_typst_markup_for_metrics(r"Cost: \$5"), "Cost: $5");
    }

    #[test]
    fn handles_multibyte_utf8_escapes_and_unterminated_comments_without_panicking() {
        assert_eq!(strip_typst_markup_for_metrics(r"\é"), "é");
        assert!(!has_typst_tall_math(r"\é"));
        assert_eq!(strip_typst_markup_for_metrics("/*é"), "");
        assert_eq!(strip_typst_markup_for_metrics("//é"), "");
        assert_eq!(strip_typst_markup_for_metrics(r"#text[\é]"), "é");
        assert_eq!(strip_typst_markup_for_metrics(r"$\é$"), "é");
        assert_eq!(strip_typst_markup_for_metrics(r"*caf\é*"), "café");
        assert_eq!(strip_typst_markup_for_metrics(r"_caf\é_"), "café");
        assert_eq!(
            strip_typst_markup_for_metrics(r#"#text("caf\é")[hello]"#),
            "hello"
        );
        assert_eq!(strip_typst_markup_for_metrics(r#"$"caf\é"$"#), "café");
    }
}
