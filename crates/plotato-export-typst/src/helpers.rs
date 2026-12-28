use crate::latex::{escape_typst_plain, latex_to_typst_content};
use plotato_core::{AxesSpec, FormatterSpec, ScaleKind, SeriesSpec, TextMode, scale_normalize};
use plotato_layout::{PositionedText, Rect};
use plotato_style::fmt_fast::{push_fixed2, push_typst_rgb};
use plotato_style::{Color, FontWeight, TextAlign, Theme};
use std::borrow::Cow;

pub(super) fn write_typst_string_escaped(out: &mut String, s: &str) {
    let bytes = s.as_bytes();
    let mut start = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\\' || b == b'"' {
            if i > start {
                out.push_str(&s[start..i]);
            }
            out.push_str(if b == b'\\' { r"\\" } else { r#"\""# });
            start = i + 1;
        }
    }
    if start < bytes.len() {
        out.push_str(&s[start..]);
    }
}

#[derive(Clone, Copy)]
pub(super) struct TypstBbox {
    pub(super) facecolor: Option<Color>,
    pub(super) edgecolor: Option<Color>,
    pub(super) linewidth_pt: f64,
    pub(super) pad_pt: f64,
    pub(super) radius_pt: f64,
}

pub(super) fn annotation_typst_bbox(
    ann: &plotato_core::AnnotationSpec,
    theme: &Theme,
) -> Option<TypstBbox> {
    if ann.bbox_facecolor.is_none() && ann.bbox_edgecolor.is_none() {
        return None;
    }
    let pad_pt = if ann.bbox_pad.is_finite() && ann.bbox_pad >= 0.0 {
        ann.bbox_pad
    } else {
        0.0
    };
    let radius_pt = ann
        .bbox_radius_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(1.5);
    let linewidth_pt = ann
        .bbox_linewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| theme.axes_linewidth.max(0.6));
    Some(TypstBbox {
        facecolor: ann.bbox_facecolor,
        edgecolor: ann.bbox_edgecolor,
        linewidth_pt,
        pad_pt,
        radius_pt,
    })
}

#[inline]
fn write_typst_rgb(out: &mut String, color: Color) {
    push_typst_rgb(out, color);
}

pub(super) struct TypstLabel<'a> {
    pub(super) text: Cow<'a, str>,
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) font_size: f64,
    pub(super) weight: FontWeight,
    pub(super) italic: bool,
    pub(super) color: Color,
    pub(super) align: TextAlign,
    pub(super) rotation_deg: f64,
    /// `true` for auto-generated numeric/geo/polar/colorbar tick labels (which stay
    /// safely escaped even in `TextMode::Typst`), `false` for user-supplied strings.
    pub(super) is_auto_tick: bool,
}

pub(super) fn has_user_x_ticklabels(ax: &AxesSpec) -> bool {
    ax.config.xticklabels.is_some()
        || matches!(ax.config.x_formatter, Some(FormatterSpec::Fixed(_)))
        || matches!(ax.config.xscale, ScaleKind::Categorical(_))
        || ax.series.iter().any(|s| {
            matches!(
                s,
                SeriesSpec::Bar {
                    horizontal: false,
                    category_labels: Some(labels),
                    ..
                } if !labels.is_empty()
            )
        })
}

pub(super) fn has_user_y_ticklabels(ax: &AxesSpec) -> bool {
    ax.config.yticklabels.is_some()
        || matches!(ax.config.y_formatter, Some(FormatterSpec::Fixed(_)))
        || matches!(ax.config.yscale, ScaleKind::Categorical(_))
        || ax.series.iter().any(|s| {
            matches!(
                s,
                SeriesSpec::Bar {
                    horizontal: true,
                    category_labels: Some(labels),
                    ..
                } if !labels.is_empty()
            )
        })
}

pub(super) fn push_positioned<'a>(out: &mut Vec<TypstLabel<'a>>, pt: &'a PositionedText) {
    if pt.text.is_empty() {
        return;
    }
    out.push(TypstLabel {
        text: Cow::Borrowed(&pt.text),
        x: pt.x,
        y: pt.y,
        font_size: pt.font_size,
        weight: pt.weight,
        color: pt.color,
        align: pt.align,
        rotation_deg: pt.rotation_deg,
        italic: false,
        is_auto_tick: false,
    });
}

/// Prepare user-supplied verbatim Typst content for embedding inside `[...]`:
/// - Strips `\r`.
/// - Converts bare single `\n` at top-level content (outside `$...$`, `(...)`, `{...}`,
///   raw backticks, and comments) into explicit Typst line breaks (` \\\n`) so multi-line
///   labels like `"Two\nlines"` match multi-line layout/bbox dimensions.
/// - Appends a trailing `\n` when the content ends inside a `//` line comment so the
///   generated closing `]` of `#mp_label(...)[...]` is never commented out.
fn format_typst_verbatim_content(input: &str) -> String {
    let clean = input.replace('\r', "");
    let bytes = clean.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + 8);
    let mut i = 0usize;
    let mut in_math = false;
    let mut code_paren_depth = 0usize;
    let mut code_brace_depth = 0usize;
    let mut in_string = false;
    let mut in_line_comment = false;
    let mut block_comment_depth = 0usize;
    let mut raw_ticks = 0usize;
    let mut after_hash = false;

    while i < len {
        let b = bytes[i];

        if in_line_comment {
            if b == b'\n' {
                in_line_comment = false;
                out.push('\n');
                i += 1;
            } else if let Some(ch) = clean[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
            continue;
        }

        if block_comment_depth > 0 {
            if i + 1 < len && b == b'/' && bytes[i + 1] == b'*' {
                block_comment_depth += 1;
                out.push_str("/*");
                i += 2;
            } else if i + 1 < len && b == b'*' && bytes[i + 1] == b'/' {
                block_comment_depth -= 1;
                out.push_str("*/");
                i += 2;
            } else if let Some(ch) = clean[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            } else {
                break;
            }
            continue;
        }

        if raw_ticks > 0 {
            if b == b'`' {
                let mut cnt = 0usize;
                while i + cnt < len && bytes[i + cnt] == b'`' {
                    cnt += 1;
                }
                out.push_str(&clean[i..i + cnt]);
                i += cnt;
                if cnt == raw_ticks {
                    raw_ticks = 0;
                }
                continue;
            }
            let Some(ch) = clean[i..].chars().next() else {
                break;
            };
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        if in_string {
            if b == b'\\' {
                out.push('\\');
                i += 1;
                if let Some(ch) = clean[i..].chars().next() {
                    out.push(ch);
                    i += ch.len_utf8();
                }
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            let Some(ch) = clean[i..].chars().next() else {
                break;
            };
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        // Backslash escape
        if b == b'\\' {
            after_hash = false;
            out.push('\\');
            i += 1;
            if let Some(ch) = clean[i..].chars().next() {
                out.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }

        // Comments outside strings/raw
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            after_hash = false;
            in_line_comment = true;
            out.push_str("//");
            i += 2;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            after_hash = false;
            block_comment_depth = 1;
            out.push_str("/*");
            i += 2;
            continue;
        }

        // Raw backticks outside math/code strings
        if b == b'`' && !in_math {
            after_hash = false;
            let mut cnt = 0usize;
            while i + cnt < len && bytes[i + cnt] == b'`' {
                cnt += 1;
            }
            out.push_str(&clean[i..i + cnt]);
            i += cnt;
            raw_ticks = cnt;
            continue;
        }

        // Math delimiter `$`
        if b == b'$' && code_paren_depth == 0 && code_brace_depth == 0 {
            after_hash = false;
            in_math = !in_math;
            out.push('$');
            i += 1;
            continue;
        }

        // Track `#ident(...)` / `#{...}` code regions so multiline function calls keep raw `\n`
        if b == b'#' {
            after_hash = true;
            out.push('#');
            i += 1;
            continue;
        }

        if (code_paren_depth > 0 || code_brace_depth > 0 || in_math) && b == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }

        if b == b'(' && (after_hash || code_paren_depth > 0 || code_brace_depth > 0) {
            after_hash = false;
            code_paren_depth += 1;
            out.push('(');
            i += 1;
            continue;
        }
        if b == b')' && code_paren_depth > 0 {
            code_paren_depth -= 1;
            out.push(')');
            i += 1;
            continue;
        }
        if b == b'{' && (after_hash || code_brace_depth > 0 || code_paren_depth > 0) {
            after_hash = false;
            code_brace_depth += 1;
            out.push('{');
            i += 1;
            continue;
        }
        if b == b'}' && code_brace_depth > 0 {
            code_brace_depth -= 1;
            out.push('}');
            i += 1;
            continue;
        }

        if after_hash && !(b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.') {
            after_hash = false;
        }

        // Single bare newline at content level -> explicit Typst linebreak (` \\\n`)
        if b == b'\n' && !in_math && code_paren_depth == 0 && code_brace_depth == 0 {
            let prev_is_linebreak = out.trim_end_matches([' ', '\t']).ends_with('\\');
            let next_is_newline = i + 1 < len && bytes[i + 1] == b'\n';
            let prev_was_newline = out.ends_with('\n');
            if !prev_is_linebreak && !next_is_newline && !prev_was_newline {
                out.push_str(" \\\n");
            } else {
                out.push('\n');
            }
            i += 1;
            continue;
        }

        let Some(ch) = clean[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    // Ensure a trailing `//` line comment never comments out the closing `]` of `mp_label`.
    if in_line_comment && !out.ends_with('\n') {
        out.push('\n');
    }

    out
}

/// Rotate the unrotated vertical alignment center `(px, cy)` around the original anchor `(px, py)`
/// by `rotation_deg` (screen Y-down CW-positive convention, matching SVG `rotate(deg, px, py)`).
#[inline]
pub(super) fn rotated_annotation_center(
    px: f64,
    py: f64,
    cy: f64,
    rotation_deg: f64,
) -> (f64, f64) {
    let dy = cy - py;
    if rotation_deg.is_finite() && rotation_deg.abs() > 1e-6 && dy.abs() > 1e-6 {
        let (sin_r, cos_r) = rotation_deg.to_radians().sin_cos();
        (px - dy * sin_r, py + dy * cos_r)
    } else {
        (px, cy)
    }
}

pub(super) fn emit_typst_label(
    out: &mut String,
    lbl: &TypstLabel<'_>,
    bbox: Option<TypstBbox>,
    text_mode: TextMode,
) {
    if lbl.text.is_empty()
        || !lbl.x.is_finite()
        || !lbl.y.is_finite()
        || !lbl.font_size.is_finite()
        || lbl.font_size <= 0.0
    {
        return;
    }

    let align_str = match lbl.align {
        TextAlign::Left => "left",
        TextAlign::Center => "center",
        TextAlign::Right => "right",
    };
    let weight_str = match lbl.weight {
        FontWeight::Normal => "regular",
        FontWeight::Medium => "medium",
        FontWeight::Bold => "bold",
    };
    let rot = if lbl.rotation_deg.abs() > 1e-6 && lbl.rotation_deg.is_finite() {
        lbl.rotation_deg
    } else {
        0.0
    };
    let raw_content = match text_mode {
        TextMode::MathText => latex_to_typst_content(&lbl.text),
        TextMode::Plain => escape_typst_plain(&lbl.text),
        TextMode::Typst => {
            if lbl.is_auto_tick {
                latex_to_typst_content(&lbl.text)
            } else {
                format_typst_verbatim_content(&lbl.text)
            }
        }
    };
    let content = if lbl.italic {
        format!("#text(style: \"italic\")[{raw_content}]")
    } else {
        raw_content
    };

    if let Some(bb) = bbox {
        out.push_str("#mp_boxed_label(");
        push_fixed2(out, lbl.x);
        out.push_str("pt, ");
        push_fixed2(out, lbl.y);
        out.push_str("pt, \"");
        out.push_str(align_str);
        out.push_str("\", ");
        push_fixed2(out, rot);
        out.push_str(", ");
        push_fixed2(out, lbl.font_size);
        out.push_str("pt, \"");
        out.push_str(weight_str);
        out.push_str("\", ");
        write_typst_rgb(out, lbl.color);
        out.push_str(", ");
        if let Some(fc) = bb.facecolor
            && fc.a > 0.0
        {
            write_typst_rgb(out, fc);
        } else {
            out.push_str("none");
        }
        out.push_str(", ");
        if let Some(ec) = bb.edgecolor
            && ec.a > 0.0
            && bb.linewidth_pt > 0.0
        {
            push_fixed2(out, bb.linewidth_pt);
            out.push_str("pt + ");
            write_typst_rgb(out, ec);
        } else {
            out.push_str("none");
        }
        out.push_str(", ");
        push_fixed2(out, bb.radius_pt);
        out.push_str("pt, ");
        push_fixed2(out, bb.pad_pt);
        out.push_str("pt)[");
        out.push_str(&content);
        out.push_str("]\n");
        return;
    }

    out.push_str("#mp_label(");
    push_fixed2(out, lbl.x);
    out.push_str("pt, ");
    push_fixed2(out, lbl.y);
    out.push_str("pt, \"");
    out.push_str(align_str);
    out.push_str("\", ");
    push_fixed2(out, rot);
    out.push_str(", ");
    push_fixed2(out, lbl.font_size);
    out.push_str("pt, \"");
    out.push_str(weight_str);
    out.push_str("\", ");
    write_typst_rgb(out, lbl.color);
    out.push_str(")[");
    out.push_str(&content);
    out.push_str("]\n");
}

pub(super) struct Mapper2D<'a> {
    pub(super) plot_box: Rect,
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
    pub(super) xscale: &'a ScaleKind,
    pub(super) yscale: &'a ScaleKind,
    pub(super) invert_x: bool,
    pub(super) invert_y: bool,
}

impl<'a> Mapper2D<'a> {
    pub(super) fn map_x(&self, x: f64) -> f64 {
        let mut t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if self.invert_x {
            t = 1.0 - t;
        }
        self.plot_box.x + t * self.plot_box.width
    }

    pub(super) fn map_y(&self, y: f64) -> f64 {
        let mut t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if self.invert_y {
            t = 1.0 - t;
        }
        self.plot_box.y + (1.0 - t) * self.plot_box.height
    }

    pub(super) fn map_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        plotato_core::render_math::finite_point_2d(self.map_x(x), self.map_y(y))
    }
}
