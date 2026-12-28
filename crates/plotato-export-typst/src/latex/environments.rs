//! Matrix and alignment environment row/column splitting for LaTeX-to-Typst translation.

pub(super) fn split_top_level_rows(body: &str) -> Vec<&str> {
    let mut rows = Vec::new();
    let mut start = 0usize;
    let mut env_depth = 0usize;
    let mut brace_depth = 0usize;
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &body[i..];
        if let Some(after) = rest.strip_prefix(r"\begin")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth += 1;
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if let Some(after) = rest.strip_prefix(r"\end")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth = env_depth.saturating_sub(1);
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if bytes[i + 1] == b'\\' && env_depth == 0 && brace_depth == 0 {
                rows.push(&body[start..i]);
                i += 2;
                start = i;
                continue;
            }
            if let Some(next_ch) = body[i + 1..].chars().next() {
                i += 1 + next_ch.len_utf8();
            } else {
                break;
            }
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
        } else if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        i += ch.len_utf8();
    }
    rows.push(&body[start..]);
    rows
}

pub(super) fn split_top_level_cols(row: &str) -> Vec<&str> {
    let mut cols = Vec::new();
    let mut start = 0usize;
    let mut env_depth = 0usize;
    let mut brace_depth = 0usize;
    let bytes = row.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &row[i..];
        if let Some(after) = rest.strip_prefix(r"\begin")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth += 1;
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if let Some(after) = rest.strip_prefix(r"\end")
            && !after
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic())
            && let Some(ab) = after.trim_start().strip_prefix('{')
            && let Some(ci) = ab.find('}')
        {
            env_depth = env_depth.saturating_sub(1);
            i += rest.len() - ab[ci + 1..].len();
            continue;
        }
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if let Some(next_ch) = row[i + 1..].chars().next() {
                i += 1 + next_ch.len_utf8();
            } else {
                break;
            }
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
        } else if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
        } else if bytes[i] == b'&' && env_depth == 0 && brace_depth == 0 {
            cols.push(&row[start..i]);
            i += 1;
            start = i;
            continue;
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        i += ch.len_utf8();
    }
    cols.push(&row[start..]);
    cols
}
