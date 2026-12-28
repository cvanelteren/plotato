//! mhchem `\ce{...}` chemical formula parser and Typst math emitter.

use super::parser::{parse_single_command_at, typst_quoted_text};

pub(super) fn try_consume_ce_outside_math(input: &str, start: usize) -> Option<(&str, usize)> {
    let rest = input.get(start..)?;
    let after_ce = rest.strip_prefix(r"\ce")?;
    if after_ce
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic())
    {
        return None;
    }
    let mut offset = 3usize;
    while let Some(ch) = rest[offset..].chars().next() {
        if ch.is_whitespace() {
            offset += ch.len_utf8();
        } else {
            break;
        }
    }
    if !rest[offset..].starts_with('{') {
        return None;
    }
    let inner_start = offset + 1;
    let bytes = rest.as_bytes();
    let mut i = inner_start;
    let mut depth = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2.min(bytes.len() - i);
            continue;
        }
        if bytes[i] == b'{' {
            depth += 1;
        } else if bytes[i] == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some((&rest[inner_start..i], start + i + 1));
            }
        }
        i += 1;
    }
    None
}

/// Translate an `mhchem` `\ce{...}` chemical formula/reaction into valid Typst 0.15 math syntax.
///
/// Emits upright element symbols as quoted Typst text literals (`"H"_2 "O"`, `"Fe"^(3+)`,
/// `"SO"_4^(2-)`, `2 "H"_2 + "O"_2 -> 2 "H"_2 "O"`) so Typst never mistakes element/stoichiometry
/// tokens like `H2` or `Fe` for unknown math variables.
pub(super) fn translate_chem_to_typst_math(expr: &str) -> String {
    let s = expr.trim();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len * 2 + 8);
    let mut i = 0usize;
    // Whether the immediately preceding token was a chemical species atom/group that can take
    // stoichiometric subscripts or trailing ion charges (letters, `)`, `]`, or a subscript).
    let mut after_species = false;
    let mut pending_space = false;

    let emit_sep = |out: &mut String, pending_space: &mut bool| {
        if *pending_space && !out.is_empty() && !out.ends_with([' ', '(', '[', '^', '_']) {
            out.push(' ');
        }
        *pending_space = false;
    };

    while i < len {
        let b = bytes[i];

        if b.is_ascii_whitespace() {
            while i < len && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if !out.is_empty() {
                pending_space = true;
            }
            after_species = false;
            continue;
        }

        // Reaction arrows: `<=>`, `<->`, `->`, `<-`
        if s[i..].starts_with("<=>") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("harpoons.rtlb");
            i += 3;
            pending_space = true;
            after_species = false;
            continue;
        }
        if s[i..].starts_with("<->") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("<->");
            i += 3;
            pending_space = true;
            after_species = false;
            continue;
        }
        if s[i..].starts_with("->") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("->");
            i += 2;
            pending_space = true;
            after_species = false;
            continue;
        }
        if s[i..].starts_with("<-") {
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("<-");
            i += 2;
            pending_space = true;
            after_species = false;
            continue;
        }

        // Hydrate / adduct dot: `*` or `.` adjacent to species
        if b == b'*' || (b == b'.' && after_species) {
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push_str("dot.op");
            pending_space = true;
            after_species = false;
            i += 1;
            continue;
        }

        // Explicit superscript / subscript: `^{...}`, `_{...}`, `^3+`, `^2-`, `^14`, `_2`
        if b == b'^' || b == b'_' {
            let op = b as char;
            // Leading isotope notation (e.g. `^{235}_{92}U` or `^14C`) needs an empty base `""`
            // if not attached to a preceding atom/script.
            if out.is_empty() || out.ends_with([' ', '(', '[']) || pending_space {
                emit_sep(&mut out, &mut pending_space);
                out.push_str("\"\"");
            }
            out.push(op);
            i += 1;
            if i < len && bytes[i] == b'{' {
                let mut depth = 1usize;
                let start = i + 1;
                i += 1;
                while i < len && depth > 0 {
                    if bytes[i] == b'{' {
                        depth += 1;
                    } else if bytes[i] == b'}' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    i += 1;
                }
                let inner = s[start..i].trim();
                if i < len && bytes[i] == b'}' {
                    i += 1;
                }
                if !inner.is_empty() {
                    out.push('(');
                    out.push_str(&format_chem_script_inner(inner));
                    out.push(')');
                }
            } else {
                // Consume digits + optional trailing `+`/`-` (e.g. `^3+`, `^2-`, `^14`, `^+`)
                let start = i;
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < len && matches!(bytes[i], b'+' | b'-') {
                    i += 1;
                } else if i == start
                    && let Some(ch) = s[i..].chars().next()
                {
                    i += ch.len_utf8();
                }
                let raw = &s[start..i];
                if raw.chars().count() > 1 {
                    out.push('(');
                    out.push_str(&format_chem_script_inner(raw));
                    out.push(')');
                } else {
                    out.push_str(&format_chem_script_inner(raw));
                }
            }
            after_species = true;
            continue;
        }

        // Element / formula letter run -> quoted upright Typst literal `"H"`, `"Fe"`, `"OH"`, `"SO"`
        if b.is_ascii_alphabetic() {
            let start = i;
            while i < len && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let letters = &s[start..i];
            if !out.is_empty() && !out.ends_with([' ', '(', '[']) {
                // Separate consecutive quoted tokens cleanly (`"H"_2 "O"`)
                out.push(' ');
            }
            pending_space = false;
            out.push_str(&typst_quoted_text(letters));
            after_species = true;
            continue;
        }

        // Digits: stoichiometric subscript after species (`H2` -> `_2`, `H12` -> `_(12)`),
        // or leading stoichiometric coefficient (`2 H2` -> `2 "H"_2`, `0.5 O2`, `1/2 O2`).
        if b.is_ascii_digit() {
            let start = i;
            if after_species {
                while i < len && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let digits = &s[start..i];
                out.push('_');
                if digits.len() > 1 {
                    out.push('(');
                    out.push_str(digits);
                    out.push(')');
                } else {
                    out.push_str(digits);
                }
                after_species = true;
            } else {
                while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'.' || bytes[i] == b'/')
                {
                    i += 1;
                }
                let coeff = &s[start..i];
                emit_sep(&mut out, &mut pending_space);
                out.push_str(coeff);
                pending_space = true;
                after_species = false;
            }
            continue;
        }

        // `+` / `-`: ion charge when attached immediately to a species (`H+`, `OH-`, `NH4+`),
        // otherwise reaction/bond operator (`2 H2 + O2`).
        if b == b'+' || b == b'-' {
            let next_is_boundary = i + 1 >= len
                || bytes[i + 1].is_ascii_whitespace()
                || matches!(bytes[i + 1], b',' | b')' | b']' | b';');
            if after_species && !pending_space && next_is_boundary {
                out.push('^');
                out.push(b as char);
                i += 1;
                continue;
            }
            emit_sep(&mut out, &mut pending_space);
            if !out.is_empty() && !out.ends_with(' ') {
                out.push(' ');
            }
            out.push(b as char);
            pending_space = true;
            after_species = false;
            i += 1;
            continue;
        }

        // Parentheses / brackets (handles phase states `(aq)`/`(l)`/`(s)`/`(g)` and groups `(OH)2`)
        if b == b'(' || b == b'[' {
            emit_sep(&mut out, &mut pending_space);
            out.push(b as char);
            after_species = false;
            i += 1;
            continue;
        }
        if b == b')' || b == b']' {
            pending_space = false;
            out.push(b as char);
            after_species = true;
            i += 1;
            continue;
        }

        // LaTeX commands inside `\ce{...}` (e.g. `\Delta`, `\text{heat}`)
        if b == b'\\' {
            let (tmp, next_pos) = parse_single_command_at(s, i);
            i = next_pos;
            emit_sep(&mut out, &mut pending_space);
            out.push_str(tmp.trim());
            after_species = false;
            continue;
        }

        // Any other character
        let Some(ch) = s[i..].chars().next() else {
            break;
        };
        emit_sep(&mut out, &mut pending_space);
        match ch {
            '#' => out.push_str("equiv"),
            '"' => out.push_str(r#"\""#),
            _ => out.push(ch),
        }
        after_species = false;
        i += ch.len_utf8();
    }

    out
}

fn format_chem_script_inner(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(trimmed.len() + 4);
    let bytes = trimmed.as_bytes();
    let len = bytes.len();
    let mut i = 0;
    while i < len {
        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            while i < len && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            out.push_str(&typst_quoted_text(&trimmed[start..i]));
        } else if let Some(ch) = trimmed[i..].chars().next() {
            match ch {
                '"' => out.push_str(r#"\""#),
                '#' => out.push_str(r"\#"),
                _ => out.push(ch),
            }
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    out
}
