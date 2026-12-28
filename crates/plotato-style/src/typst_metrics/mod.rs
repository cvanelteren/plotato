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
        let Some(ch) = input[i..].chars().next() else {
            break;
        };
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

mod markup;
mod math;
#[cfg(test)]
mod tests;

use markup::{find_closing_unescaped, skip_escaped, strip_markup_into};
