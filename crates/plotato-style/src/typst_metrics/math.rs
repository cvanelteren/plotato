use super::markup::{
    consume_hash_expr, find_matching_delim, is_named_arg, skip_escaped, split_top_level_args,
    unescape_typst_string_into,
};

pub(super) fn strip_typst_math_into(math: &str, out: &mut String) {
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
            if let Some(next_ch) = trimmed.get(i + 1..).and_then(|t| t.chars().next()) {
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
                i += trimmed[i..].chars().next().map_or(1, char::len_utf8);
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
            if i < len
                && bytes[i] == b'('
                && let Some(close_rel) = find_matching_delim(&trimmed[i + 1..], b'(', b')')
            {
                strip_typst_math_into(&trimmed[i + 1..i + 1 + close_rel], out);
                i = i + 1 + close_rel + 1;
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
            if i < len
                && bytes[i] == b'('
                && let Some(close_rel) = find_matching_delim(&trimmed[i + 1..], b'(', b')')
            {
                let arg_str = &trimmed[i + 1..i + 1 + close_rel];
                i = i + 1 + close_rel + 1;
                reduce_typst_math_call(word, arg_str, out);
                continue;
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

        let Some(ch) = trimmed[i..].chars().next() else {
            break;
        };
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

pub(super) fn lookup_typst_symbol(name: &str) -> Option<&'static str> {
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
