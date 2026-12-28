use plotato_style::Color;
use std::cell::Cell;

/// Adaptive (host-themed) HTML embed chrome context.
///
/// Only installed by [`crate::render_svg_with_layout_adaptive_chrome`]; plain
/// [`crate::render_svg`] / [`crate::render_svg_with_layout`] never install one, so their
/// output stays byte-identical. Records which theme ink roles were explicitly overridden
/// (e.g. via `rc.context(...)` / `FigureSpec::theme_override`) so they are never adapted.
#[derive(Debug, Clone, Copy, Default)]
pub struct AdaptiveChromeCtx {
    pub title_overridden: bool,
    pub suptitle_color_overridden: bool,
    pub edge_overridden: bool,
    pub abc_overridden: bool,
    /// `true` when the label ink (`Theme::label_color`) was explicitly overridden.
    pub label_overridden: bool,
}

impl AdaptiveChromeCtx {
    pub fn from_spec(spec: &plotato_core::FigureSpec) -> Self {
        let ov = spec.theme_override.as_ref();
        Self {
            title_overridden: ov.is_some_and(|o| o.title_color.is_some()),
            suptitle_color_overridden: spec.suptitle_color.is_some()
                || ov.is_some_and(|o| o.suptitle_color.is_some()),
            edge_overridden: ov.is_some_and(|o| o.axes_edgecolor.is_some()),
            abc_overridden: ov.is_some_and(|o| o.abc_color.is_some()),
            label_overridden: ov.is_some_and(|o| o.label_color.is_some()),
        }
    }
}

thread_local! {
    static ADAPTIVE_CHROME: Cell<Option<AdaptiveChromeCtx>> = const { Cell::new(None) };
}

/// RAII guard enabling (or suspending, with `None`) adaptive chrome tagging.
pub(crate) struct AdaptiveChromeGuard {
    prev: Option<AdaptiveChromeCtx>,
}

impl AdaptiveChromeGuard {
    pub(crate) fn set(ctx: Option<AdaptiveChromeCtx>) -> Self {
        let prev = ADAPTIVE_CHROME.with(|cell| cell.replace(ctx));
        Self { prev }
    }
}

impl Drop for AdaptiveChromeGuard {
    fn drop(&mut self) {
        ADAPTIVE_CHROME.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn adaptive_chrome_ctx() -> Option<AdaptiveChromeCtx> {
    ADAPTIVE_CHROME.with(Cell::get)
}

#[inline]
pub(crate) fn adaptive_chrome_active() -> bool {
    adaptive_chrome_ctx().is_some()
}

/// `true` for neutral (near-gray) dark default ink. Intentionally colored theme inks
/// (e.g. a theme with red tick color) are treated as deliberate and never adapted.
pub fn is_neutral_dark_ink(c: Color) -> bool {
    if c.a <= 0.0 {
        return false;
    }
    let max = c.r.max(c.g).max(c.b);
    let min = c.r.min(c.g).min(c.b);
    let luma = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    luma < 0.4 && (max - min) < 0.12
}

/// Purpose of a tagged chrome element group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChromeKind {
    /// Text glyphs (fill adapts; mathtext rules/strokes adapt their stroke).
    Text,
    /// Stroked chrome (spines, outward tick marks, colorbar outlines).
    Stroke,
    /// Outer legend frame (face becomes transparent-ish, stroke adapts).
    Frame,
}

/// Emit `f` and, when adaptive chrome is active and `adaptive` is `true`, tag every element
/// it emitted for its explicit purpose. No color matching is involved: callers decide
/// per element (explicit user color, overridden theme role, interior placement, inset).
pub(crate) fn emit_chrome(
    out: &mut String,
    kind: ChromeKind,
    adaptive: bool,
    f: impl FnOnce(&mut String),
) {
    if !adaptive || !adaptive_chrome_active() {
        f(out);
        return;
    }
    let start = out.len();
    f(out);
    if out.len() > start {
        let tagged = tag_chrome_elements(&out[start..], kind);
        out.truncate(start);
        out.push_str(&tagged);
    }
}

/// Start a chrome tagging span (`None` unless adaptive chrome is active and `adaptive`).
#[inline]
pub(crate) fn chrome_mark(out: &str, adaptive: bool) -> Option<usize> {
    (adaptive && adaptive_chrome_active()).then_some(out.len())
}

/// Tag every element emitted since `mark` (see [`emit_chrome`]).
pub(crate) fn chrome_tag_since(out: &mut String, mark: Option<usize>, kind: ChromeKind) {
    let Some(start) = mark else {
        return;
    };
    if out.len() > start {
        let tagged = tag_chrome_elements(&out[start..], kind);
        out.truncate(start);
        out.push_str(&tagged);
    }
}

fn attr_value<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let pat = format!(" {name}=\"");
    let i = tag.find(&pat)? + pat.len();
    let rest = &tag[i..];
    let j = rest.find('"')?;
    Some(&rest[..j])
}

fn tag_chrome_elements(s: &str, kind: ChromeKind) -> String {
    let mut out = String::with_capacity(s.len() + 128);
    let bytes = s.as_bytes();
    let mut copied = 0;
    let mut i = 0;
    while let Some(rel) = s[i..].find('<') {
        let lt = i + rel;
        let Some(&next) = bytes.get(lt + 1) else {
            break;
        };
        if !next.is_ascii_alphabetic() {
            i = lt + 1;
            continue;
        }
        let mut j = lt + 1;
        let mut in_quote = false;
        while j < bytes.len() {
            match bytes[j] {
                b'"' => in_quote = !in_quote,
                b'>' if !in_quote => break,
                _ => {}
            }
            j += 1;
        }
        if j >= bytes.len() {
            break;
        }
        let tag = &s[lt..j];
        let name_end = tag[1..]
            .find(|c: char| !c.is_ascii_alphanumeric())
            .map_or(tag.len(), |k| k + 1);
        let name = &tag[1..name_end];
        let stroked = attr_value(tag, "stroke").is_some_and(|v| v != "none");
        let mut classes: Vec<&str> = Vec::new();
        if !tag.contains(" class=\"") {
            match kind {
                ChromeKind::Text => match name {
                    "text" | "tspan" | "circle" => classes.push("plt-chrome-text"),
                    "line" | "path" | "polyline" if stroked => {
                        classes.push("plt-chrome-stroke");
                    }
                    _ => {}
                },
                ChromeKind::Stroke => {
                    if name != "g" && stroked {
                        classes.push("plt-chrome-stroke");
                    }
                }
                ChromeKind::Frame => {
                    if name == "rect" {
                        classes.push("plt-chrome-face");
                        if stroked {
                            classes.push("plt-chrome-stroke");
                        }
                    }
                }
            }
        }
        if classes.is_empty() {
            i = j + 1;
            continue;
        }
        let insert_at = if bytes[j - 1] == b'/' { j - 1 } else { j };
        out.push_str(&s[copied..insert_at]);
        out.push_str(" class=\"");
        out.push_str(&classes.join(" "));
        out.push('"');
        copied = insert_at;
        i = j + 1;
    }
    out.push_str(&s[copied..]);
    out
}
