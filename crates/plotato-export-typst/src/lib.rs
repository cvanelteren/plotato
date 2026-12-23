//! Publication Typst backend for Plotato with native LaTeX-to-Typst math typesetting.
//!
//! Renders 100% vector plot geometry via `plotato-export-svg` (stripping SVG `<text>` elements)
//! and overlays every title, tick label, axis label, legend, colorbar, annotation, and math
//! expression directly from `(FigureSpec, LayoutResult)` using Typst 0.15 typography.

pub mod latex;

pub use latex::{escape_typst_plain, latex_to_typst_content};

use glam::Vec3;
use plotato_core::{
    AxesProjection, AxesSpec, BackendKind, ColorNorm, FigureSpec, FormatterSpec, GuideSpec,
    LocatorSpec, PatchSpec, RenderBackend, RenderOptions, RenderOutput, ScaleKind, SeriesSpec,
    Side, TextMode, compute_ticks, format_tick_with_spec, scale_normalize,
};
use plotato_geo::{
    GeoProjection, geo_tick_labels, project_lonlat, project_lonlat_shifted,
    projection_extent_bounds,
};
use plotato_layout::{
    AxesLayout, ColorbarLayout, LayoutError, LayoutResult, LegendLayout, PositionedText, Rect,
    solve_layout,
};
use plotato_style::{Color, FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};
use std::borrow::Cow;
use std::fmt::Write as _;
use std::io::{ErrorKind, Write as _};
use std::process::{Command, Stdio};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum TypstError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("svg error: {0}")]
    Svg(#[from] plotato_export_svg::SvgError),
    #[error("typst compile error: {0}")]
    Compile(String),
}

/// Pluggable Typst [`RenderBackend`] implementation.
#[derive(Debug, Clone, Copy, Default)]
pub struct TypstBackend;

impl RenderBackend for TypstBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Typst
    }

    fn name(&self) -> &'static str {
        "typst"
    }

    fn render(&self, spec: &FigureSpec, _options: &RenderOptions) -> Result<RenderOutput, String> {
        render_typst(spec)
            .map(RenderOutput::Typst)
            .map_err(|e| e.to_string())
    }
}

/// Render a [`FigureSpec`] to a self-contained Typst 0.15 source document.
pub fn render_typst(spec: &FigureSpec) -> Result<String, TypstError> {
    let layout = solve_layout(spec)?;
    render_typst_with_layout(spec, &layout)
}

/// Build the Typst `font: (...)` argument from `theme.font_family_stack()`, preserving
/// the default sans fallback list when the primary family is default sans.
fn format_typst_font_list(theme: &Theme) -> String {
    let stack = theme.font_family_stack();
    let mut fonts: Vec<String> = Vec::new();
    fn push_unique(fonts: &mut Vec<String>, name: &str) {
        let trimmed = name.trim().trim_matches('"').trim_matches('\'');
        if trimmed.is_empty() {
            return;
        }
        if !fonts.iter().any(|f| f.eq_ignore_ascii_case(trimmed)) {
            fonts.push(trimmed.to_string());
        }
    }

    let mut is_default_sans = false;
    for raw in stack.split(',') {
        let trimmed = raw.trim().trim_matches('"').trim_matches('\'');
        if trimmed.is_empty() {
            continue;
        }
        match trimmed.to_ascii_lowercase().as_str() {
            "sans-serif" => {
                is_default_sans = true;
                push_unique(&mut fonts, "DejaVu Sans");
                push_unique(&mut fonts, "Liberation Sans");
            }
            "serif" => {
                push_unique(&mut fonts, "DejaVu Serif");
            }
            "monospace" => {
                push_unique(&mut fonts, "DejaVu Sans Mono");
            }
            "cursive" | "fantasy" => {}
            _ => {
                if fonts.is_empty() && trimmed.eq_ignore_ascii_case("TeX Gyre Heros") {
                    is_default_sans = true;
                }
                push_unique(&mut fonts, trimmed);
            }
        }
    }

    if fonts.is_empty() {
        for f in [
            "TeX Gyre Heros",
            "DejaVu Sans",
            "Helvetica",
            "Liberation Sans",
        ] {
            push_unique(&mut fonts, f);
        }
    } else if is_default_sans {
        push_unique(&mut fonts, "Liberation Sans");
    }

    let mut out = String::from("(");
    for (idx, f) in fonts.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push('"');
        write_typst_string_escaped(&mut out, f);
        out.push('"');
    }
    if fonts.len() == 1 {
        // Single-element tuple vs string: Typst accepts `font: ("Name",)` or `font: "Name"`.
        out.push(',');
    }
    out.push(')');
    out
}

/// Render a [`FigureSpec`] with a pre-solved [`LayoutResult`] to a Typst 0.15 source document.
pub fn render_typst_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, TypstError> {
    let svg_full = plotato_export_svg::render_svg_for_typst_underlay(spec, layout)?;
    let svg_vector_only = strip_svg_text_elements(&svg_full);

    let theme = &layout.theme;
    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;
    let base_pt = theme.font_size.max(1.0);
    let font_list = format_typst_font_list(theme);

    let mut labels = Vec::with_capacity(64);
    let mut bboxes: std::collections::HashMap<usize, TypstBbox> = std::collections::HashMap::new();
    collect_figure_labels(spec, layout, &mut labels, &mut bboxes);

    let mut out = String::with_capacity(svg_vector_only.len() + labels.len() * 96 + 512);
    let _ = writeln!(
        out,
        "#set page(width: {w:.2}pt, height: {h:.2}pt, margin: 0pt, fill: none)"
    );
    let _ = writeln!(out, "#set text(font: {font_list}, size: {base_pt:.2}pt)");
    if let Some(preamble) = spec.typst_preamble.as_deref()
        && !preamble.trim().is_empty()
    {
        let clean = preamble.replace('\r', "");
        out.push_str(&clean);
        if !clean.ends_with('\n') {
            out.push('\n');
        }
    }
    out.push_str(
        "#let mp_label(x, y, ax, rot, sz, wt, col, body) = {\n  \
         let al = if ax == \"center\" { center } else if ax == \"right\" { right } else { left }\n  \
         let styled = align(al, text(size: sz, weight: wt, fill: col, body))\n  \
         place(top + left, dx: x, dy: y, context {\n    \
           let m = measure(styled)\n    \
           let ox = if ax == \"center\" { -m.width / 2 } else if ax == \"right\" { -m.width } else { 0pt }\n    \
           let oy = -m.height / 2\n    \
           let orig = if ax == \"center\" { horizon + center } else if ax == \"right\" { horizon + right } else { horizon + left }\n    \
           move(dx: ox, dy: oy, if rot != 0 { rotate(rot * 1deg, origin: orig, styled) } else { styled })\n  \
         })\n\
         }\n",
    );
    if !bboxes.is_empty() {
        out.push_str(
            "#let mp_boxed_label(x, y, ax, rot, sz, wt, col, fill_col, stroke_spec, rad, pad, body) = {\n  \
             let al = if ax == \"center\" { center } else if ax == \"right\" { right } else { left }\n  \
             let inner = align(al, text(size: sz, weight: wt, fill: col, top-edge: \"bounds\", bottom-edge: \"bounds\", body))\n  \
             let boxed = box(fill: fill_col, stroke: stroke_spec, radius: rad, inset: pad, inner)\n  \
             place(top + left, dx: x, dy: y, context {\n    \
               let m = measure(boxed)\n    \
               let base_ox = if ax == \"center\" { -m.width / 2 } else if ax == \"right\" { -m.width } else { 0pt }\n    \
               let pad_shift = if ax == \"left\" { -pad } else if ax == \"right\" { pad } else { 0pt }\n    \
               let ang = rot * 1deg\n    \
               let ox = base_ox + pad_shift * calc.cos(ang)\n    \
               let oy = -m.height / 2 + pad_shift * calc.sin(ang)\n    \
               let orig = if ax == \"center\" { horizon + center } else if ax == \"right\" { horizon + right } else { horizon + left }\n    \
               move(dx: ox, dy: oy, if rot != 0 { rotate(ang, origin: orig, boxed) } else { boxed })\n  \
             })\n\
             }\n",
        );
    }

    out.push_str("#place(top + left, image(bytes(\"");
    write_typst_string_escaped(&mut out, &svg_vector_only);
    let _ = writeln!(
        out,
        "\"), format: \"svg\", width: {w:.2}pt, height: {h:.2}pt))"
    );

    for (idx, lbl) in labels.iter().enumerate() {
        emit_typst_label(&mut out, lbl, bboxes.get(&idx).copied(), spec.text_mode);
    }

    Ok(out)
}

/// Compile a [`FigureSpec`] to PDF bytes using the system `typst` CLI.
pub fn compile_typst_pdf(spec: &FigureSpec) -> Result<Vec<u8>, TypstError> {
    let typst_src = render_typst(spec)?;
    run_typst_compile(&typst_src, &["compile", "--format", "pdf", "-", "-"])
}

/// Compile a [`FigureSpec`] to an SVG string using the system `typst` CLI.
pub fn compile_typst_svg(spec: &FigureSpec) -> Result<String, TypstError> {
    let typst_src = render_typst(spec)?;
    let bytes = run_typst_compile(&typst_src, &["compile", "--format", "svg", "-", "-"])?;
    String::from_utf8(bytes)
        .map_err(|e| TypstError::Compile(format!("invalid UTF-8 from typst svg output: {e}")))
}

/// Compile a [`FigureSpec`] to PNG bytes at the given DPI using the system `typst` CLI.
pub fn compile_typst_png(spec: &FigureSpec, dpi: f64) -> Result<Vec<u8>, TypstError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(TypstError::Compile(format!("invalid dpi: {dpi}")));
    }
    let typst_src = render_typst(spec)?;
    let ppi = format!("{dpi:.2}");
    run_typst_compile(
        &typst_src,
        &["compile", "--format", "png", "--ppi", &ppi, "-", "-"],
    )
}

fn run_typst_compile(typst_src: &str, args: &[&str]) -> Result<Vec<u8>, TypstError> {
    let spawn = |bin: &str| {
        Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    };

    let missing_cli_msg = |err: std::io::Error| {
        TypstError::Compile(format!(
            "Typst CLI (`typst`) not found ({err}). Install Typst from https://typst.app or via \
             `cargo install typst-cli`. Note: `to_typst()` works without the `typst` CLI."
        ))
    };

    let mut child = if let Ok(explicit_bin) = std::env::var("PLOTATO_TYPST_BIN")
        && !explicit_bin.trim().is_empty()
    {
        spawn(explicit_bin.trim()).map_err(|e| {
            if e.kind() == ErrorKind::NotFound {
                missing_cli_msg(e)
            } else {
                TypstError::Compile(format!("failed to invoke typst: {e}"))
            }
        })?
    } else {
        match spawn("typst") {
            Ok(c) => c,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                spawn("/usr/bin/typst").map_err(|err| {
                    if err.kind() == ErrorKind::NotFound {
                        missing_cli_msg(err)
                    } else {
                        TypstError::Compile(format!("failed to invoke typst: {err}"))
                    }
                })?
            }
            Err(e) => return Err(TypstError::Compile(format!("failed to invoke typst: {e}"))),
        }
    };

    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| TypstError::Compile("failed to open typst stdin pipe".to_string()))?;

    let write_res = std::thread::scope(|s| {
        let writer = s.spawn(move || {
            let res = stdin.write_all(typst_src.as_bytes());
            drop(stdin);
            res
        });
        let output = child.wait_with_output();
        (writer.join(), output)
    });

    if let Ok(Err(io_err)) = write_res.0 {
        // Only treat stdin write error as primary if wait_with_output didn't give stderr.
        if let Ok(out) = &write_res.1
            && !out.status.success()
        {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(TypstError::Compile(stderr.into_owned()));
        }
        return Err(TypstError::Compile(format!(
            "failed writing Typst source to stdin: {io_err}"
        )));
    }

    let output = write_res
        .1
        .map_err(|e| TypstError::Compile(format!("failed waiting for typst: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(TypstError::Compile(stderr.into_owned()));
    }

    Ok(output.stdout)
}

/// Strip `<text ...>...</text>` and `<text .../>` elements from an SVG string.
fn strip_svg_text_elements(svg: &str) -> String {
    let mut out = String::with_capacity(svg.len());
    let bytes = svg.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while i < len {
        if bytes[i] == b'<'
            && svg[i..].starts_with("<text")
            && bytes
                .get(i + 5)
                .is_some_and(|&b| b.is_ascii_whitespace() || b == b'>' || b == b'/')
        {
            let mut j = i + 5;
            let mut quote: Option<u8> = None;
            let mut self_closing = false;

            while j < len {
                let b = bytes[j];
                if let Some(q) = quote {
                    if b == q {
                        quote = None;
                    }
                    j += 1;
                } else if b == b'"' || b == b'\'' {
                    quote = Some(b);
                    j += 1;
                } else if b == b'>' {
                    self_closing = j > i && bytes[j - 1] == b'/';
                    j += 1;
                    break;
                } else {
                    j += 1;
                }
            }

            if self_closing {
                if bytes.get(j) == Some(&b'\n') {
                    j += 1;
                }
                i = j;
                continue;
            }

            if let Some(close_rel) = svg[j..].find("</text>") {
                let mut end = j + close_rel + "</text>".len();
                if bytes.get(end) == Some(&b'\n') {
                    end += 1;
                }
                i = end;
                continue;
            }
        }

        let ch = svg[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn write_typst_string_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str(r"\\"),
            '"' => out.push_str(r#"\""#),
            _ => out.push(ch),
        }
    }
}

#[derive(Clone, Copy)]
struct TypstBbox {
    facecolor: Option<Color>,
    edgecolor: Option<Color>,
    linewidth_pt: f64,
    pad_pt: f64,
    radius_pt: f64,
}

fn annotation_typst_bbox(ann: &plotato_core::AnnotationSpec, theme: &Theme) -> Option<TypstBbox> {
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

fn write_typst_rgb(out: &mut String, color: Color) {
    let [r, g, b, a] = color.to_rgba8();
    let _ = write!(out, "rgb(\"#{r:02X}{g:02X}{b:02X}");
    if a < 255 {
        let _ = write!(out, "{a:02X}");
    }
    out.push_str("\")");
}

struct TypstLabel<'a> {
    text: Cow<'a, str>,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    italic: bool,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
    /// `true` for auto-generated numeric/geo/polar/colorbar tick labels (which stay
    /// safely escaped even in `TextMode::Typst`), `false` for user-supplied strings.
    is_auto_tick: bool,
}

fn has_user_x_ticklabels(ax: &AxesSpec) -> bool {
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

fn has_user_y_ticklabels(ax: &AxesSpec) -> bool {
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

fn push_positioned<'a>(out: &mut Vec<TypstLabel<'a>>, pt: &'a PositionedText) {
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
            } else {
                let ch = clean[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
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
            } else {
                let ch = clean[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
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
            let ch = clean[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        if in_string {
            if b == b'\\' {
                out.push('\\');
                i += 1;
                if i < len {
                    let ch = clean[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            let ch = clean[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        // Backslash escape
        if b == b'\\' {
            after_hash = false;
            out.push('\\');
            i += 1;
            if i < len {
                let ch = clean[i..].chars().next().unwrap();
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

        let ch = clean[i..].chars().next().unwrap();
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
fn rotated_annotation_center(px: f64, py: f64, cy: f64, rotation_deg: f64) -> (f64, f64) {
    let dy = cy - py;
    if rotation_deg.is_finite() && rotation_deg.abs() > 1e-6 && dy.abs() > 1e-6 {
        let (sin_r, cos_r) = rotation_deg.to_radians().sin_cos();
        (px - dy * sin_r, py + dy * cos_r)
    } else {
        (px, cy)
    }
}

fn emit_typst_label(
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
        let _ = write!(
            out,
            "#mp_boxed_label({:.2}pt, {:.2}pt, \"{align_str}\", {rot:.2}, {:.2}pt, \"{weight_str}\", ",
            lbl.x, lbl.y, lbl.font_size
        );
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
            let _ = write!(out, "{:.2}pt + ", bb.linewidth_pt);
            write_typst_rgb(out, ec);
        } else {
            out.push_str("none");
        }
        let _ = writeln!(
            out,
            ", {:.2}pt, {:.2}pt)[{content}]",
            bb.radius_pt, bb.pad_pt
        );
        return;
    }

    let _ = write!(
        out,
        "#mp_label({:.2}pt, {:.2}pt, \"{align_str}\", {rot:.2}, {:.2}pt, \"{weight_str}\", ",
        lbl.x, lbl.y, lbl.font_size
    );
    write_typst_rgb(out, lbl.color);
    let _ = writeln!(out, ")[{content}]");
}

fn collect_figure_labels<'a>(
    spec: &'a FigureSpec,
    layout: &'a LayoutResult,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    let theme = &layout.theme;
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            collect_axes_labels(ax, al, theme, out, bboxes);
        }
    }
    let cb_fixed_flags: Vec<bool> = spec
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Colorbar { formatter, .. } => {
                Some(matches!(formatter, Some(FormatterSpec::Fixed(_))))
            }
            _ => None,
        })
        .collect();
    for (idx, cb) in layout.colorbars.iter().enumerate() {
        let user_ticks = cb_fixed_flags.get(idx).copied().unwrap_or(false);
        collect_colorbar_labels(cb, theme, !user_ticks, out);
    }
    for leg in &layout.legends {
        collect_legend_labels(leg, theme, out);
    }
    for span_lbl in &layout.span_labels {
        push_positioned(out, span_lbl);
    }
    if let Some(suptitle) = &layout.suptitle {
        push_positioned(out, suptitle);
    }
    for ann in &spec.annotations {
        if ann.text.is_empty() {
            continue;
        }
        let px = ann.x * layout.figure_width_pt;
        let py = (1.0 - ann.y) * layout.figure_height_pt;
        if px.is_finite() && py.is_finite() {
            let fs = ann.font_size.unwrap_or(theme.font_size);
            let n_lines = ann.text.split('\n').count().max(1);
            let ls = ann
                .linespacing
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(plotato_style::DEFAULT_LINESPACING);
            let cy =
                plotato_style::valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
            let rot = if ann.rotation_deg.is_finite() {
                ann.rotation_deg
            } else {
                0.0
            };
            let (lx, ly) = rotated_annotation_center(px, py, cy, rot);
            if let Some(bb) = annotation_typst_bbox(ann, theme) {
                bboxes.insert(out.len(), bb);
            }
            out.push(TypstLabel {
                text: Cow::Borrowed(&ann.text),
                x: lx,
                y: ly,
                font_size: fs,
                weight: ann.font_weight,
                italic: ann.italic,
                color: ann.color.unwrap_or(theme.label_color),
                align: ann.align,
                rotation_deg: rot,
                is_auto_tick: false,
            });
        }
    }
}

fn collect_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            collect_axes_2d_labels(ax, al, theme, out);
        }
        AxesProjection::ThreeD(cam) => {
            collect_axes_3d_labels(ax, al, cam, theme, out);
        }
        AxesProjection::Polar => {
            collect_axes_polar_labels(ax, al, theme, out);
        }
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            ..
        } => {
            collect_axes_geo_labels(
                ax,
                al,
                *projection,
                *center_lon,
                *lonlim,
                *latlim,
                *boundinglat,
                *lon_step,
                *lat_step,
                *show_labels,
                *show_lon_labels,
                *show_lat_labels,
                *dms,
                theme,
                out,
            );
        }
        AxesProjection::Globe3D { .. } => {}
        AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks,
            theta_unit,
            corr_label,
        } => {
            collect_axes_taylor_labels(
                al,
                *quadrant,
                *std_max,
                *ref_std,
                *show_rmsd,
                corr_ticks,
                theta_unit.as_deref(),
                corr_label.as_deref(),
                theme,
                out,
            );
        }
    }

    collect_axes_annotations(ax, al, theme, out, bboxes);
    collect_secondary_axes_labels(ax, al, theme, out);

    if let Some(title) = &al.title {
        push_positioned(out, title);
    }
    for extra in &al.extra_titles {
        push_positioned(out, extra);
    }
    if let Some(abc) = &al.abc_label {
        push_positioned(out, abc);
    }
    if let Some(xlabel) = &al.xlabel {
        push_positioned(out, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned(out, ylabel);
    }

    for (panel_spec, panel_layout) in ax.panels.iter().zip(al.panels.iter()) {
        collect_axes_labels(&panel_spec.axes, &panel_layout.axes, theme, out, bboxes);
    }

    for (inset_spec, inset_layout) in ax.insets.iter().zip(al.insets.iter()) {
        collect_axes_labels(&inset_spec.axes, &inset_layout.axes, theme, out, bboxes);
    }
}

struct Mapper2D<'a> {
    plot_box: Rect,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    xscale: &'a ScaleKind,
    yscale: &'a ScaleKind,
    invert_x: bool,
    invert_y: bool,
}

impl<'a> Mapper2D<'a> {
    fn map_x(&self, x: f64) -> f64 {
        let mut t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if self.invert_x {
            t = 1.0 - t;
        }
        self.plot_box.x + t * self.plot_box.width
    }

    fn map_y(&self, y: f64) -> f64 {
        let mut t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if self.invert_y {
            t = 1.0 - t;
        }
        self.plot_box.y + (1.0 - t) * self.plot_box.height
    }

    fn map_point(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let px = self.map_x(x);
        let py = self.map_y(y);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }
}

fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
}

fn collect_pie_labels<'a>(
    ax: &'a AxesSpec,
    pb: Rect,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let mut order: Vec<usize> = (0..ax.series.len()).collect();
    order.sort_by_key(|&i| series_zorder(&ax.series[i]));
    let cx = pb.center_x();
    let cy = pb.center_y();
    let min_dim = pb.width.min(pb.height);
    if min_dim <= 2.0 {
        return;
    }

    for idx in order {
        let SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            ..
        } = &ax.series[idx]
        else {
            continue;
        };

        let total: f64 = values
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .sum();
        if total <= 0.0 || !total.is_finite() {
            continue;
        }

        let has_labels = labels.iter().any(|l| !l.trim().is_empty());
        let max_explode = explode
            .iter()
            .copied()
            .filter(|e| e.is_finite() && *e > 0.0)
            .fold(0.0_f64, f64::max);
        let base_r = (if has_labels {
            min_dim * 0.34
        } else {
            min_dim * 0.42
        }) / (1.0 + max_explode * 0.5).max(1.0);

        let mut cur_deg = if start_angle_deg.is_finite() {
            *start_angle_deg
        } else {
            0.0
        };

        for (i, &val) in values.iter().enumerate() {
            if !val.is_finite() || val <= 0.0 {
                continue;
            }
            let frac = val / total;
            let sweep_deg = frac * 360.0;
            let amid = (cur_deg + 0.5 * sweep_deg).to_radians();
            let exp_dist = explode
                .get(i)
                .copied()
                .filter(|e| e.is_finite() && *e > 0.0)
                .unwrap_or(0.0)
                * base_r;
            let wcx = cx + exp_dist * amid.cos();
            let wcy = cy - exp_dist * amid.sin();

            let col = colors
                .get(i)
                .copied()
                .unwrap_or_else(|| theme.cycle.color_at(i));

            if *show_pct && frac >= 0.02 {
                let pct_str = format!("{:.1}%", frac * 100.0);
                let px = wcx + 0.62 * base_r * amid.cos();
                let py = wcy - 0.62 * base_r * amid.sin();
                out.push(TypstLabel {
                    text: Cow::Owned(pct_str),
                    x: px,
                    y: py,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Medium,
                    color: col.contrasting_text_color(),
                    align: TextAlign::Center,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: true,
                });
            }

            if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
                let lx = wcx + 1.14 * base_r * amid.cos();
                let ly = wcy - 1.14 * base_r * amid.sin();
                let cos_m = amid.cos();
                let align = if cos_m > 0.2 {
                    TextAlign::Left
                } else if cos_m < -0.2 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                out.push(TypstLabel {
                    text: Cow::Borrowed(lbl),
                    x: lx,
                    y: ly,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: theme.label_color,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: false,
                });
            }

            cur_deg += sweep_deg;
        }
    }
}

fn collect_arrow_patch_labels<'a>(
    patches: &'a [PatchSpec],
    mapper: &Mapper2D<'_>,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    for patch in patches {
        if let PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            font_size,
            ..
        } = patch
            && let (Some((tx, ty)), Some((sx, sy))) = (
                mapper.map_point(*x, *y),
                mapper.map_point(xytext[0], xytext[1]),
            )
            && let Some(lbl) = text.as_deref().map(str::trim).filter(|s| !s.is_empty())
        {
            let dx = tx - sx;
            let dy = ty - sy;
            let len = dx.hypot(dy);
            let align = if dx > 2.0 {
                TextAlign::Right
            } else if dx < -2.0 {
                TextAlign::Left
            } else {
                TextAlign::Center
            };
            let (ox, oy) = if len > 1e-3 {
                (-2.5 * dx / len, -2.5 * dy / len)
            } else {
                (0.0, 0.0)
            };
            out.push(TypstLabel {
                text: Cow::Borrowed(lbl),
                x: sx + ox,
                y: sy + oy,
                font_size: font_size.unwrap_or(theme.font_size),
                weight: FontWeight::Normal,
                color: *color,
                align,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}

fn collect_axes_2d_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let mapper = Mapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    if is_pie_only(ax) {
        collect_pie_labels(ax, pb, theme, out);
        return;
    }

    collect_pie_labels(ax, pb, theme, out);
    collect_arrow_patch_labels(&ax.patches, &mapper, theme, out);

    let dir_x = al.tick_dir_x.unwrap_or(theme.tick_direction);
    let dir_y = al.tick_dir_y.unwrap_or(theme.tick_direction);
    let major_len_x = al
        .xtick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let major_len_y = al
        .ytick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_out_x = match dir_x {
        TickDirection::Out | TickDirection::InOut => major_len_x,
        TickDirection::In => 0.0,
    };
    let tick_out_y = match dir_y {
        TickDirection::Out | TickDirection::InOut => major_len_y,
        TickDirection::In => 0.0,
    };
    let tick_fs_x = al
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = al
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);

    let x_spine_centered = al.x_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let y_spine_centered = al.y_spine_loc.as_deref().is_some_and(|l| {
        matches!(
            l.trim().to_ascii_lowercase().as_str(),
            "zero" | "center" | "centre"
        )
    });
    let x_spine_y = match al.x_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let py = mapper.map_y(0.0);
            if py.is_finite() {
                py.clamp(pb.y, pb.bottom())
            } else {
                pb.bottom()
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_y()
        }
        Some(l) if l.eq_ignore_ascii_case("top") => pb.y,
        _ => pb.bottom(),
    };
    let y_spine_x = match al.y_spine_loc.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("zero") => {
            let px = mapper.map_x(0.0);
            if px.is_finite() {
                px.clamp(pb.x, pb.right())
            } else {
                pb.x
            }
        }
        Some(l) if l.eq_ignore_ascii_case("center") || l.eq_ignore_ascii_case("centre") => {
            pb.center_x()
        }
        Some(l) if l.eq_ignore_ascii_case("right") => pb.right(),
        _ => pb.x,
    };

    let x_on_top = al.x_tick_loc == Some(Side::Top);
    let x_tick_y = if al.x_tick_loc.is_none() && x_spine_centered {
        x_spine_y
    } else if x_on_top {
        pb.y
    } else {
        pb.bottom()
    };

    // X major tick labels
    if al.show_x_ticklabels {
        for t in &al.x_ticks.major {
            let px = mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, tick_fs_x, false);
            let rot = al.tick_rotation_x;
            let cos_t = rot.to_radians().cos().abs();
            let (anchor_y, align) = if x_on_top {
                let ay = x_tick_y - tick_out_x - theme.tick_major_pad - 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Right
                } else if rot < -1e-6 {
                    TextAlign::Left
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            } else {
                let ay = x_tick_y + tick_out_x + theme.tick_major_pad + 0.5 * th * cos_t;
                let aln = if rot > 1e-6 {
                    TextAlign::Left
                } else if rot < -1e-6 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (ay, aln)
            };
            let x_tick_label_col = ax
                .config
                .tick_label_color_x
                .or(ax.config.x_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: anchor_y,
                font_size: tick_fs_x,
                weight: FontWeight::Normal,
                color: x_tick_label_col,
                align,
                rotation_deg: rot,
                italic: false,
                is_auto_tick: !has_user_x_ticklabels(ax),
            });
        }
    }

    let y_on_right = al.y_tick_loc == Some(Side::Right);
    let y_tick_x = if al.y_tick_loc.is_none() && y_spine_centered {
        y_spine_x
    } else if y_on_right {
        pb.right()
    } else {
        pb.x
    };

    // Y major tick labels
    if al.show_y_ticklabels {
        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (label_x, align) = if y_on_right {
                (
                    y_tick_x + tick_out_y + theme.tick_major_pad,
                    TextAlign::Left,
                )
            } else {
                (
                    y_tick_x - tick_out_y - theme.tick_major_pad,
                    TextAlign::Right,
                )
            };
            let y_tick_label_col = ax
                .config
                .tick_label_color_y
                .or(ax.config.y_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: label_x,
                y: py,
                font_size: tick_fs_y,
                weight: FontWeight::Normal,
                color: y_tick_label_col,
                align,
                rotation_deg: al.tick_rotation_y,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(ax),
            });
        }
    }

    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };

    // Twin-X right ticks & label
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        let twin_mapper = Mapper2D {
            plot_box: pb,
            x_bounds: al.x_bounds,
            y_bounds: tx_layout.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        collect_arrow_patch_labels(&tx.patches, &twin_mapper, theme, out);
        for t in &tx_layout.ticks.major {
            let py = twin_mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty() {
                continue;
            }
            let tx_tick_label_col = tx
                .config
                .tick_label_color_y
                .or(tx.config.y_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: pb.right() + tick_out + theme.tick_major_pad,
                y: py,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: tx_tick_label_col,
                align: TextAlign::Left,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(tx),
            });
        }
        if let Some(lbl) = &tx_layout.label {
            push_positioned(out, lbl);
        }
    }

    // Twin-Y top ticks & label
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        let twin_mapper = Mapper2D {
            plot_box: pb,
            x_bounds: ty_layout.bounds,
            y_bounds: al.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        collect_arrow_patch_labels(&ty.patches, &twin_mapper, theme, out);
        for t in &ty_layout.ticks.major {
            let px = twin_mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let ty_tick_label_col = ty
                .config
                .tick_label_color_x
                .or(ty.config.x_color)
                .unwrap_or(theme.tick_color);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: pb.y - tick_out - theme.tick_major_pad - 0.5 * th,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: ty_tick_label_col,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_x_ticklabels(ty),
            });
        }
        if let Some(lbl) = &ty_layout.label {
            push_positioned(out, lbl);
        }
    }
}

fn collect_secondary_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    if al.secondary_axes.is_empty() {
        return;
    }

    let pb = al.plot_box;
    let mapper = Mapper2D {
        plot_box: pb,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let hides_cartesian = matches!(
        ax.projection,
        AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. }
    ) || is_pie_only(ax);

    let xtick_space = if al.show_x_ticklabels && !al.x_ticks.major.is_empty() {
        let theta = ax.config.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = al
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_h
    } else if !hides_cartesian && !al.x_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let xlabel_space = al
        .xlabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let ytick_space = if al.show_y_ticklabels && !al.y_ticks.major.is_empty() {
        let max_w = al
            .y_ticks
            .major
            .iter()
            .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
            .fold(0.0_f64, f64::max);
        tick_mark + theme.tick_major_pad + max_w
    } else if !hides_cartesian && !al.y_ticks.major.is_empty() {
        tick_mark
    } else {
        0.0
    };

    let ylabel_space = al
        .ylabel
        .as_ref()
        .map(|lbl| {
            let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
            theme.label_pad + h
        })
        .unwrap_or(0.0);

    let twin_x_space = al
        .twin_x
        .as_deref()
        .map(|tx| {
            let ts = if !tx.ticks.major.is_empty() {
                let max_w = tx
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_w
            } else {
                0.0
            };
            let ls = tx
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let twin_y_space = al
        .twin_y
        .as_deref()
        .map(|ty| {
            let ts = if !ty.ticks.major.is_empty() {
                let max_h = ty
                    .ticks
                    .major
                    .iter()
                    .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                    .fold(0.0_f64, f64::max);
                tick_mark + theme.tick_major_pad + max_h
            } else {
                0.0
            };
            let ls = ty
                .label
                .as_ref()
                .map(|lbl| {
                    let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                    theme.label_pad + h
                })
                .unwrap_or(0.0);
            ts + ls
        })
        .unwrap_or(0.0);

    let mut top_off = twin_y_space;
    let mut right_off = twin_x_space;
    let mut bottom_off = xtick_space + xlabel_space;
    let mut left_off = ytick_space + ylabel_space;

    for sec in &al.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let sec_tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };

        for (val, tick_lbl) in &sec.ticks {
            if tick_lbl.is_empty() || !val.is_finite() {
                continue;
            }
            let (_, th) = estimate_text_size(tick_lbl, theme.tick_label_size, false);
            match sec.side {
                Side::Top => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: px,
                        y: pb.y - top_off - tick_mark - theme.tick_major_pad - 0.5 * th,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Bottom => {
                    let px = mapper.map_x(*val);
                    if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: px,
                        y: pb.bottom() + bottom_off + tick_mark + theme.tick_major_pad + 0.5 * th,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Right => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: pb.right() + right_off + tick_mark + theme.tick_major_pad,
                        y: py,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Left,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
                Side::Left => {
                    let py = mapper.map_y(*val);
                    if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 {
                        continue;
                    }
                    out.push(TypstLabel {
                        text: Cow::Borrowed(tick_lbl),
                        x: pb.x - left_off - tick_mark - theme.tick_major_pad,
                        y: py,
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align: TextAlign::Right,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                }
            }
        }

        let sec_label_space = sec
            .label
            .as_ref()
            .map(|lbl| {
                push_positioned(out, lbl);
                let (_, h) = estimate_text_size(&lbl.text, theme.label_size, false);
                theme.label_pad + h
            })
            .unwrap_or(0.0);

        let total = sec_tick_space + sec_label_space;
        match sec.side {
            Side::Top => top_off += total,
            Side::Right => right_off += total,
            Side::Bottom => bottom_off += total,
            Side::Left => left_off += total,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_axes_geo_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    lon_step_opt: Option<f64>,
    lat_step_opt: Option<f64>,
    show_labels: bool,
    show_lon_labels: Option<bool>,
    show_lat_labels: Option<bool>,
    dms: bool,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let emit_lon = show_lon_labels.unwrap_or(show_labels);
    let emit_lat = show_lat_labels.unwrap_or(show_labels);
    if !emit_lon && !emit_lat {
        return;
    }
    let default_step = if matches!(projection, GeoProjection::Orthographic { .. }) {
        20.0
    } else {
        30.0
    };
    let resolve_step = |explicit: Option<f64>, span: Option<f64>| -> f64 {
        if let Some(s) = explicit
            && s.is_finite()
            && s > 0.0
        {
            return s;
        }
        if let Some(sp) = span
            && sp.is_finite()
            && sp > 0.0
        {
            if sp <= 6.0 {
                return 1.0;
            }
            if sp <= 14.0 {
                return 2.0;
            }
            if sp <= 30.0 {
                return 5.0;
            }
            if sp <= 60.0 {
                return 10.0;
            }
            if sp <= 100.0 {
                return 15.0;
            }
            if sp <= 160.0 {
                return 20.0;
            }
        }
        default_step
    };
    let lon_span = lonlim.map(|(a, b)| (b - a).abs());
    let lat_span = latlim.map(|(a, b)| (b - a).abs()).or_else(|| {
        boundinglat
            .filter(|b| b.is_finite())
            .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
    });
    let lon_step = resolve_step(lon_step_opt, lon_span);
    let lat_step = resolve_step(lat_step_opt, lat_span);

    let ext_bounds = projection_extent_bounds(projection, center_lon, lonlim, latlim, boundinglat);
    let mapper = Mapper2D {
        plot_box: al.plot_box,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };
    let (map_cx, map_cy) = mapper
        .map_point(
            0.5 * (ext_bounds.0 + ext_bounds.1),
            0.5 * (ext_bounds.2 + ext_bounds.3),
        )
        .unwrap_or_else(|| (al.plot_box.center_x(), al.plot_box.center_y()));

    let ticks = geo_tick_labels(
        projection,
        center_lon,
        lon_step,
        lat_step,
        lonlim,
        latlim,
        boundinglat,
        dms,
    );
    let fs = (theme.tick_label_size * 0.92).max(6.5);
    let pad = theme.tick_major_pad.max(3.0) + 1.5;
    let is_polar_rim = projection.is_polar() && lonlim.is_none() && latlim.is_none();
    let collapses_poles = matches!(
        projection,
        GeoProjection::Mollweide
            | GeoProjection::Hammer
            | GeoProjection::Aitoff
            | GeoProjection::Sinusoidal
            | GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Polyconic { .. }
            | GeoProjection::Bonne { .. }
    ) && lonlim.is_none()
        && latlim.is_none();

    for tick in ticks {
        if (tick.is_lon && !emit_lon) || (!tick.is_lon && !emit_lat) {
            continue;
        }
        let Some((sx, sy)) = mapper.map_point(tick.x, tick.y) else {
            continue;
        };
        let (_, th) = estimate_text_size(&tick.label, fs, false);
        let (lx, ly, align) = if is_polar_rim {
            let dx = sx - map_cx;
            let dy = sy - map_cy;
            let dist = dx.hypot(dy).max(1e-6);
            let ux = dx / dist;
            let uy = dy / dist;
            let mut py = sy + uy * pad;
            if uy.abs() > 0.7 {
                py += uy.signum() * 0.35 * th;
            }
            let align = if ux > 0.25 {
                TextAlign::Left
            } else if ux < -0.25 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            (sx + ux * pad, py, align)
        } else if collapses_poles && tick.is_lon {
            (sx, sy + 0.5 * th + 2.0, TextAlign::Center)
        } else {
            match tick.side {
                0 => (sx, sy + pad + 0.5 * th, TextAlign::Center),
                1 => (sx, sy - pad - 0.5 * th, TextAlign::Center),
                2 => (sx - pad, sy, TextAlign::Right),
                _ => (sx + pad, sy, TextAlign::Left),
            }
        };
        out.push(TypstLabel {
            text: Cow::Owned(tick.label),
            x: lx,
            y: ly,
            font_size: fs,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: true,
        });
    }
}

fn collect_axes_polar_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let min_dim = pb.width.min(pb.height);
    let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
    let radius = (0.5 * min_dim - label_margin).max(8.0);
    let (r_min, r_max) = al.y_bounds;
    let cx = pb.center_x();
    let cy = pb.center_y();
    let polar = &ax.config.polar;
    let r_origin = polar
        .r0
        .filter(|v| v.is_finite())
        .map(|r0| if r0 < r_min { r0 } else { r_min })
        .unwrap_or(r_min);
    let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
    let theta0_rad = if polar.theta0_deg.is_finite() {
        polar.theta0_deg.to_radians()
    } else {
        0.0
    };
    let theta_dir = if polar.theta_dir.is_finite() && polar.theta_dir < 0.0 {
        -1.0
    } else {
        1.0
    };
    let screen_angle = |theta_rad: f64| theta0_rad + theta_dir * theta_rad;

    let log_lo = if r_origin > 0.0 {
        r_origin
    } else if r_min > 0.0 {
        r_min
    } else {
        (r_max * 1e-3).min(1.0).max(1e-12)
    };
    let r_to_px = |r: f64| -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if r_scale_log {
            if r <= 0.0 || r_max <= log_lo {
                return None;
            }
            let ls = r_max.log10() - log_lo.log10();
            if ls.abs() < 1e-30 {
                return None;
            }
            Some(((r.log10() - log_lo.log10()) / ls).max(0.0) * radius)
        } else {
            let span = r_max - r_origin;
            if !span.is_finite() || span.abs() < 1e-30 {
                return None;
            }
            Some(((r - r_origin) / span).max(0.0) * radius)
        }
    };
    let r_inner = if r_origin < r_min {
        r_to_px(r_min)
            .unwrap_or(0.0)
            .clamp(0.0, (radius - 1.0).max(0.0))
    } else {
        0.0
    };

    let sector_deg = polar.thetalim.and_then(|(a, b)| {
        let span = (b - a).abs();
        if a.is_finite() && b.is_finite() && span > 1e-6 && span < 360.0 - 1e-6 {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });

    let r_ticks_owned;
    let r_ticks = if r_scale_log
        && !matches!(ax.config.yscale, ScaleKind::Log { .. })
        && ax.config.y_locator.is_none()
        && ax.config.yticks.is_none()
    {
        r_ticks_owned = compute_ticks(log_lo, r_max, &ScaleKind::Log { base: 10.0 }, 5);
        &r_ticks_owned
    } else {
        &al.y_ticks
    };

    let r_pos_deg = if let Some((t0, t1)) = sector_deg {
        polar.r_label_pos_deg.clamp(t0, t1)
    } else {
        polar.r_label_pos_deg
    };
    let label_angle = screen_angle(r_pos_deg.to_radians());
    for t in &r_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if let Some(pr) = r_to_px(t.value)
            && pr > r_inner + 2.0
            && pr <= radius + 0.5
        {
            out.push(TypstLabel {
                text: Cow::Owned(t.label.clone()),
                x: cx + pr * label_angle.cos(),
                y: cy - pr * label_angle.sin(),
                font_size: (theme.tick_label_size * 0.9).max(6.0),
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(ax),
            });
        }
    }

    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| match ax.config.x_locator.as_ref() {
            Some(LocatorSpec::Multiple { base, .. }) if base.is_finite() && *base > 0.0 => {
                Some(*base)
            }
            _ => None,
        })
        .unwrap_or_else(|| {
            if let Some((t0, t1)) = sector_deg {
                let span = (t1 - t0).abs();
                if span <= 60.0 {
                    15.0
                } else if span <= 135.0 {
                    30.0
                } else {
                    45.0
                }
            } else {
                45.0
            }
        });
    let mut spoke_degs = Vec::new();
    if let Some((t0, t1)) = sector_deg {
        let k_min = (t0 / step_deg).ceil() as i32;
        let k_max = (t1 / step_deg).floor() as i32;
        for k in k_min..=k_max {
            spoke_degs.push((k as f64) * step_deg);
        }
    } else {
        let mut i = 0i32;
        loop {
            let deg = (i as f64) * step_deg;
            if deg >= 360.0 - 1e-6 || i > 360 {
                break;
            }
            spoke_degs.push(deg);
            i += 1;
        }
    }

    let label_pad = 4.0;
    for (idx, &deg) in spoke_degs.iter().enumerate() {
        let lbl = match ax.config.x_formatter.as_ref() {
            Some(FormatterSpec::Null) => continue,
            Some(fmt) => format_tick_with_spec(deg, &ScaleKind::Linear, step_deg, fmt, idx),
            None => {
                if (deg - deg.round()).abs() < 1e-6 {
                    format!("{}°", deg.round() as i64)
                } else {
                    format!("{deg:.1}°")
                }
            }
        };
        if lbl.is_empty() {
            continue;
        }
        let rad = screen_angle(deg.to_radians());
        let cos_a = rad.cos();
        let sin_a = rad.sin();
        let (_, th) = estimate_text_size(&lbl, theme.tick_label_size, false);
        let r_lbl = radius + label_pad;
        let lx = cx + r_lbl * cos_a;
        let mut ly = cy - r_lbl * sin_a;
        if sin_a.abs() > 0.7 {
            ly -= sin_a.signum() * 0.35 * th;
        }
        let align = if cos_a > 0.25 {
            TextAlign::Left
        } else if cos_a < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        out.push(TypstLabel {
            text: Cow::Owned(lbl),
            x: lx,
            y: ly,
            font_size: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: !has_user_x_ticklabels(ax),
        });
    }

    if let Some(rlbl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let r_mid = (0.55 * (r_inner + radius)).clamp(r_inner + 4.0, radius - 4.0);
        let perp_off = (theme.tick_label_size + 4.0).min(14.0);
        out.push(TypstLabel {
            text: Cow::Borrowed(rlbl),
            x: cx + r_mid * label_angle.cos() - perp_off * label_angle.sin(),
            y: cy - r_mid * label_angle.sin() - perp_off * label_angle.cos(),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: false,
        });
    }

    if let Some(tlbl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (lx, ly) = if let Some((t0, t1)) = sector_deg {
            let s0 = screen_angle(t0.to_radians());
            let s1 = screen_angle(t1.to_radians());
            let mid = 0.5 * (s0 + s1);
            let r_pos = radius + theme.tick_label_size + 12.0;
            (cx + r_pos * mid.cos(), cy - r_pos * mid.sin())
        } else {
            (
                cx,
                (cy + radius + theme.tick_label_size + 12.0).min(al.outer_box.bottom() - 4.0),
            )
        };
        out.push(TypstLabel {
            text: Cow::Borrowed(tlbl),
            x: lx,
            y: ly,
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: false,
        });
    }
}

struct TaylorGeom {
    ox: f64,
    oy: f64,
    r_outer: f64,
    smax: f64,
    q: u8,
    taylor_box: Rect,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
}

fn taylor_geometry(
    pb: Rect,
    y_max_bound: f64,
    quadrant: u8,
    std_max: Option<f64>,
    theme: &Theme,
) -> TaylorGeom {
    let q = quadrant.clamp(1, 4);
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(y_max_bound)
        .max(1e-12);
    let (ox, oy, r_outer, taylor_box) = if q == 2 {
        let pad_x = (pb.width * 0.05).clamp(10.0, 18.0);
        let pad_bottom = (pb.height * 0.07).clamp(10.0, 16.0);
        let pad_top = (pb.height * 0.07).clamp(10.0, 18.0);
        let r = ((pb.width - 2.0 * pad_x) * 0.5)
            .min(pb.height - pad_top - pad_bottom)
            .max(12.0);
        let ox = pb.center_x();
        let avail_h = pb.height - pad_top - pad_bottom;
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - r).max(0.0);
        (ox, oy, r, Rect::new(ox - r, oy - r, 2.0 * r, r))
    } else if q >= 3 {
        let pad_x = (pb.width * 0.095).clamp(16.0, 26.0);
        let pad_y = (pb.height * 0.095).clamp(16.0, 26.0);
        let r = (0.5 * (pb.width - 2.0 * pad_x).min(pb.height - 2.0 * pad_y)).max(12.0);
        let ox = pb.center_x();
        let oy = pb.center_y();
        (ox, oy, r, Rect::new(ox - r, oy - r, 2.0 * r, 2.0 * r))
    } else {
        let _ = theme;
        let pad_left = (pb.width * 0.095).clamp(18.0, 26.0);
        let pad_bottom = (pb.height * 0.065).clamp(12.0, 18.0);
        let pad_top = (pb.height * 0.055).clamp(10.0, 15.0);
        let pad_right = (pb.width * 0.095).clamp(18.0, 28.0);
        let avail_w = pb.width - pad_left - pad_right;
        let avail_h = pb.height - pad_top - pad_bottom;
        let r = avail_w.min(avail_h).max(12.0);
        let ox = pb.x + pad_left + 0.5 * (avail_w - r).max(0.0);
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - r).max(0.0);
        (ox, oy, r, Rect::new(ox, oy - r, r, r))
    };
    let x_bounds = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let y_bounds = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    TaylorGeom {
        ox,
        oy,
        r_outer,
        smax,
        q,
        taylor_box,
        x_bounds,
        y_bounds,
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_axes_taylor_labels<'a>(
    al: &'a AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&'a str>,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let g = taylor_geometry(pb, al.y_bounds.1, quadrant, std_max, theme);
    let q = g.q;
    let tick_len = theme.tick_major_size;
    let ty_bot = g.oy + tick_len + theme.tick_major_pad + 0.5 * theme.tick_label_size;

    for t in &al.x_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if q == 1 && (t.value < -1e-12 || t.value > g.smax + 1e-9) {
            continue;
        }
        if q == 3 && t.value < -1e-12 {
            continue;
        }
        let d = (t.value / g.smax) * g.r_outer;
        if d.abs() > g.r_outer + 0.5 {
            continue;
        }
        out.push(TypstLabel {
            text: Cow::Owned(t.label.clone()),
            x: g.ox + d,
            y: ty_bot,
            font_size: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: true,
        });
    }
    if q == 1 || q == 3 {
        for t in &al.y_ticks.major {
            if t.label.is_empty() {
                continue;
            }
            if q == 1 && (t.value <= 1e-9 || t.value > g.smax + 1e-9) {
                continue;
            }
            if q == 3 && (t.value >= -1e-9 || t.value < -g.smax - 1e-9) {
                continue;
            }
            let d = (t.value / g.smax) * g.r_outer;
            out.push(TypstLabel {
                text: Cow::Owned(t.label.clone()),
                x: g.ox - tick_len - theme.tick_major_pad,
                y: g.oy - d,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: true,
            });
        }
    }

    if show_rmsd && let Some(rs) = ref_std.filter(|v| v.is_finite() && *v > 0.0) {
        let rx = g.ox + (rs / g.smax) * g.r_outer;
        let max_rmsd = if q >= 2 {
            g.smax + rs
        } else {
            g.smax.hypot(rs)
        };
        let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
        let rmsd_col = Color::from_rgba8(0x2A, 0x7B, 0x76, 175);
        for t in &rmsd_ticks.major {
            if t.value <= 1e-12 || !t.value.is_finite() || t.label.is_empty() {
                continue;
            }
            let rad = (t.value / g.smax) * g.r_outer;
            for &deg in &[135.0_f64, 115.0, 90.0, 60.0, 45.0] {
                let a = deg.to_radians();
                let lx = rx + rad * a.cos();
                let ly = g.oy - rad * a.sin();
                let dist_o = (lx - g.ox).hypot(ly - g.oy);
                if dist_o < g.r_outer - 8.0
                    && (q >= 3 || ly < g.oy - 6.0)
                    && (q >= 2 || lx > g.ox + 6.0)
                {
                    out.push(TypstLabel {
                        text: Cow::Owned(t.label.clone()),
                        x: lx,
                        y: ly,
                        font_size: (theme.tick_label_size * 0.82).max(5.5),
                        weight: FontWeight::Normal,
                        color: rmsd_col,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                    break;
                }
            }
        }
    }

    const CORR_Q1: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    const CORR_Q2: &[f64] = &[
        -0.99, -0.95, -0.9, -0.8, -0.7, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95,
        0.99,
    ];
    let is_deg_or_rad = matches!(
        theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("deg" | "degree" | "degrees" | "rad" | "radian" | "radians")
    );
    let tau = std::f64::consts::TAU;
    let mut corr_samples: Vec<(f64, f64)> = Vec::new();
    if !corr_ticks.is_empty() {
        for &r in corr_ticks {
            if !r.is_finite() || !(-1.0..=1.0).contains(&r) {
                continue;
            }
            if q == 1 && r < -1e-9 {
                continue;
            }
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && (-1.0 + 1e-6..=1e-6).contains(&r) {
                corr_samples.push((tau - theta, r));
            } else if q == 4 && r.abs() < 1.0 - 1e-6 {
                corr_samples.push((tau - theta, r));
            }
        }
    } else if is_deg_or_rad {
        let degs: &[f64] = match q {
            1 => &[0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
            2 => &[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
            3 => &[
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0,
            ],
            _ => &[
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0,
            ],
        };
        for &deg in degs {
            let th = deg.to_radians();
            corr_samples.push((th, th.cos()));
        }
    } else {
        let base = if q == 1 { CORR_Q1 } else { CORR_Q2 };
        for &r in base {
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && r <= 1e-6 {
                corr_samples.push((tau - theta, r));
            } else if q == 4 {
                corr_samples.push((tau - theta, r));
            }
        }
    }

    let corr_lbl_r = g.r_outer + theme.tick_major_size + theme.tick_major_pad + 1.5;
    let tick_fs = (theme.tick_label_size * 0.92).max(6.0);
    for &(theta, r) in &corr_samples {
        let (sa, ca) = theta.sin_cos();
        let lbl = match theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("deg" | "degree" | "degrees") => {
                let deg = theta.to_degrees();
                if (deg - deg.round()).abs() < 0.05 {
                    format!("{}°", deg.round() as i64)
                } else {
                    format!("{deg:.1}°")
                }
            }
            Some("rad" | "radian" | "radians") => {
                if theta.abs() < 1e-6 {
                    "0".to_string()
                } else {
                    format!("{theta:.2}")
                }
            }
            _ => {
                if r.abs() < 1e-9 {
                    "0.0".to_string()
                } else if (r * 10.0 - (r * 10.0).round()).abs() < 1e-6 {
                    format!("{r:.1}")
                } else if (r * 100.0 - (r * 100.0).round()).abs() < 1e-6 {
                    format!("{r:.2}")
                } else {
                    let s = format!("{r:.3}");
                    s.trim_end_matches('0').trim_end_matches('.').to_string()
                }
            }
        };
        let lx = g.ox + corr_lbl_r * ca;
        let ly = g.oy - corr_lbl_r * sa - 0.35 * tick_fs * sa;
        let align = if ca > 0.25 {
            TextAlign::Left
        } else if ca < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        out.push(TypstLabel {
            text: Cow::Owned(lbl),
            x: lx,
            y: ly,
            font_size: tick_fs,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: true,
        });
    }

    let eff_corr_label = match corr_label {
        Some(s) => s.trim(),
        None => "Correlation",
    };
    if !eff_corr_label.is_empty() {
        if q == 1 {
            let a45 = std::f64::consts::FRAC_PI_4;
            let r_title = g.r_outer + theme.tick_major_size + theme.tick_major_pad + tick_fs * 1.9;
            out.push(TypstLabel {
                text: Cow::Borrowed(eff_corr_label),
                x: g.ox + r_title * a45.cos(),
                y: g.oy - r_title * a45.sin(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 45.0,
                italic: false,
                is_auto_tick: false,
            });
        } else {
            out.push(TypstLabel {
                text: Cow::Borrowed(eff_corr_label),
                x: g.ox,
                y: (g.oy
                    - g.r_outer
                    - theme.tick_major_size
                    - theme.tick_major_pad
                    - tick_fs * 1.45)
                    .max(al.outer_box.y + 4.0),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}

fn collect_axes_3d_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    cam: &plotato_core::Camera3D,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let eye = cam.eye_position();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    let fx: f32 = -bx;
    let fy: f32 = -by;

    let project = |p: Vec3| cam.project_normalized(p, pb.x, pb.y, pb.width, pb.height);
    let unit_dir_2d = |from: [f64; 3], to: [f64; 3]| -> (f64, f64) {
        let dx = to[0] - from[0];
        let dy = to[1] - from[1];
        let len = dx.hypot(dy);
        if len < 1e-6 {
            (0.0, 1.0)
        } else {
            (dx / len, dy / len)
        }
    };
    let align_from_dir = |ox: f64| -> TextAlign {
        if ox > 0.25 {
            TextAlign::Left
        } else if ox < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        }
    };

    let tick_len = theme.tick_major_size;
    let tick_col = theme.tick_color;

    if al.show_x_ticklabels {
        let p_in = project(Vec3::new(0.0, by, bz));
        let p_out = project(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        let align = align_from_dir(ox);
        for t in &al.x_ticks.major {
            let mut nx = scale_normalize(t.value, al.x_bounds.0, al.x_bounds.1, &ax.config.xscale);
            if !nx.is_finite() {
                continue;
            }
            if ax.config.invert_x {
                nx = 1.0 - nx;
            }
            let nxf = (nx - 0.5) as f32;
            if (-0.501..=0.501).contains(&nxf) {
                let p = project(Vec3::new(nxf, fy, bz));
                out.push(TypstLabel {
                    text: Cow::Borrowed(&t.label),
                    x: p[0] + ox * dist,
                    y: p[1] + oy * dist,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: tick_col,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: !has_user_x_ticklabels(ax),
                });
            }
        }
    }

    if al.show_y_ticklabels {
        let p_in = project(Vec3::new(bx, 0.0, bz));
        let p_out = project(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        let align = align_from_dir(ox);
        for t in &al.y_ticks.major {
            let mut ny = scale_normalize(t.value, al.y_bounds.0, al.y_bounds.1, &ax.config.yscale);
            if !ny.is_finite() {
                continue;
            }
            if ax.config.invert_y {
                ny = 1.0 - ny;
            }
            let nyf = (ny - 0.5) as f32;
            if (-0.501..=0.501).contains(&nyf) {
                let p = project(Vec3::new(fx, nyf, bz));
                out.push(TypstLabel {
                    text: Cow::Borrowed(&t.label),
                    x: p[0] + ox * dist,
                    y: p[1] + oy * dist,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: tick_col,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: !has_user_y_ticklabels(ax),
                });
            }
        }
    }

    if let Some(zt) = &al.z_ticks {
        let cand_a = project(Vec3::new(fx, by, 0.0));
        let cand_b = project(Vec3::new(bx, fy, 0.0));
        let center = project(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = project(Vec3::new(zx, zy, 0.0));
        let ox = if edge_pt[0] >= center[0] { 1.0 } else { -1.0 };
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
        let dist = tick_len + theme.tick_major_pad + 1.0;
        for t in &zt.major {
            let nz = scale_normalize(t.value, z_bounds.0, z_bounds.1, &ax.config.zscale);
            if !nz.is_finite() {
                continue;
            }
            let nzf = (nz - 0.5) as f32;
            if (-0.501..=0.501).contains(&nzf) {
                let p = project(Vec3::new(zx, zy, nzf));
                out.push(TypstLabel {
                    text: Cow::Borrowed(&t.label),
                    x: p[0] + ox * dist,
                    y: p[1],
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: tick_col,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: true,
                });
            }
        }
        if let Some(zlabel) = ax
            .config
            .zlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let p_mid = project(Vec3::new(zx, zy, 0.0));
            let label_offset = tick_len + theme.tick_major_pad + 26.0;
            out.push(TypstLabel {
                text: Cow::Borrowed(zlabel),
                x: p_mid[0] + ox * label_offset,
                y: p_mid[1],
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}

fn collect_axes_annotations<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    collect_annotations_with_bounds(ax, al, al.x_bounds, al.y_bounds, theme, out, bboxes);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_annotations_with_bounds(tx, al, al.x_bounds, tl.bounds, theme, out, bboxes);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_annotations_with_bounds(ty, al, tl.bounds, al.y_bounds, theme, out, bboxes);
    }
}

fn globe_disc_rect(plot_box: Rect) -> Rect {
    let size = plot_box.width.min(plot_box.height).max(0.0);
    let radius_pt = 0.44 * size;
    let cx = plot_box.center_x();
    let cy = plot_box.center_y();
    Rect::new(
        cx - radius_pt,
        cy - radius_pt,
        2.0 * radius_pt,
        2.0 * radius_pt,
    )
}

fn collect_annotations_with_bounds<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
    bboxes: &mut std::collections::HashMap<usize, TypstBbox>,
) {
    if ax.annotations.is_empty() {
        return;
    }
    let cart_mapper = Mapper2D {
        plot_box: al.plot_box,
        x_bounds,
        y_bounds,
        xscale: &ax.config.xscale,
        yscale: &ax.config.yscale,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };

    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            match &ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    cart_mapper.map_point(ann.x, ann.y)
                }
                AxesProjection::ThreeD(_) => None,
                AxesProjection::Polar => {
                    let pb = al.plot_box;
                    let min_dim = pb.width.min(pb.height);
                    let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
                    let radius = (0.5 * min_dim - label_margin).max(8.0);
                    let (r_min, r_max) = al.y_bounds;
                    let polar = &ax.config.polar;
                    let r_origin = polar
                        .r0
                        .filter(|v| v.is_finite())
                        .map(|r0| if r0 < r_min { r0 } else { r_min })
                        .unwrap_or(r_min);
                    let r_scale_log =
                        polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
                    let theta0_rad = if polar.theta0_deg.is_finite() {
                        polar.theta0_deg.to_radians()
                    } else {
                        0.0
                    };
                    let theta_dir = if polar.theta_dir.is_finite() && polar.theta_dir < 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                    let pr_opt = if !ann.x.is_finite() || !ann.y.is_finite() {
                        None
                    } else if r_scale_log {
                        let lo = if r_origin > 0.0 {
                            r_origin
                        } else if r_min > 0.0 {
                            r_min
                        } else {
                            (r_max * 1e-3).min(1.0).max(1e-12)
                        };
                        if ann.y > 0.0 && r_max > lo {
                            let ls = r_max.log10() - lo.log10();
                            (ls.abs() >= 1e-30)
                                .then(|| ((ann.y.log10() - lo.log10()) / ls).max(0.0) * radius)
                        } else {
                            None
                        }
                    } else {
                        let span = r_max - r_origin;
                        (span.is_finite() && span.abs() >= 1e-30)
                            .then(|| ((ann.y - r_origin) / span).max(0.0) * radius)
                    };
                    pr_opt.and_then(|pr| {
                        let ang = theta0_rad + theta_dir * ann.x;
                        let px = pb.center_x() + pr * ang.cos();
                        let py = pb.center_y() - pr * ang.sin();
                        (px.is_finite() && py.is_finite()).then_some((px, py))
                    })
                }
                AxesProjection::Geo {
                    projection,
                    center_lon,
                    ..
                } => project_lonlat_shifted(ann.x, ann.y, *projection, *center_lon).and_then(|p| {
                    let gm = Mapper2D {
                        plot_box: al.plot_box,
                        x_bounds: al.x_bounds,
                        y_bounds: al.y_bounds,
                        xscale: &ScaleKind::Linear,
                        yscale: &ScaleKind::Linear,
                        invert_x: ax.config.invert_x,
                        invert_y: ax.config.invert_y,
                    };
                    gm.map_point(p[0], p[1])
                }),
                AxesProjection::Globe3D { camera, .. } => {
                    let proj = GeoProjection::Orthographic {
                        center_lon: camera.azim_deg,
                        center_lat: camera.elev_deg,
                    };
                    project_lonlat(ann.x, ann.y, proj).and_then(|p| {
                        let gm = Mapper2D {
                            plot_box: globe_disc_rect(al.plot_box),
                            x_bounds: (-1.0, 1.0),
                            y_bounds: (-1.0, 1.0),
                            xscale: &ScaleKind::Linear,
                            yscale: &ScaleKind::Linear,
                            invert_x: false,
                            invert_y: false,
                        };
                        gm.map_point(p[0], p[1])
                    })
                }
                AxesProjection::Taylor {
                    quadrant, std_max, ..
                } => {
                    let g = taylor_geometry(al.plot_box, al.y_bounds.1, *quadrant, *std_max, theme);
                    let tm = Mapper2D {
                        plot_box: g.taylor_box,
                        x_bounds: g.x_bounds,
                        y_bounds: g.y_bounds,
                        xscale: &ScaleKind::Linear,
                        yscale: &ScaleKind::Linear,
                        invert_x: false,
                        invert_y: false,
                    };
                    tm.map_point(ann.x, ann.y)
                }
            }
        };
        if let Some((px, py)) = pos {
            let fs = ann.font_size.unwrap_or(theme.font_size);
            let n_lines = ann.text.split('\n').count().max(1);
            let ls = ann
                .linespacing
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(plotato_style::DEFAULT_LINESPACING);
            let cy =
                plotato_style::valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
            let rot = if ann.rotation_deg.is_finite() {
                ann.rotation_deg
            } else {
                0.0
            };
            let (lx, ly) = rotated_annotation_center(px, py, cy, rot);
            if let Some(bb) = annotation_typst_bbox(ann, theme) {
                bboxes.insert(out.len(), bb);
            }
            out.push(TypstLabel {
                text: Cow::Borrowed(&ann.text),
                x: lx,
                y: ly,
                font_size: fs,
                weight: ann.font_weight,
                italic: ann.italic,
                color: ann.color.unwrap_or(theme.label_color),
                align: ann.align,
                rotation_deg: rot,
                is_auto_tick: false,
            });
        }
    }
}

fn typst_clean_sorted_boundaries(boundaries: &[f64]) -> Option<Vec<f64>> {
    let mut clean: Vec<f64> = boundaries
        .iter()
        .copied()
        .filter(|b| b.is_finite())
        .collect();
    if clean.len() < 2 {
        return None;
    }
    if !clean.windows(2).all(|w| w[0] <= w[1]) {
        clean.sort_by(|a, b| a.total_cmp(b));
    }
    clean.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * a.abs().max(b.abs()).max(1.0));
    if clean.len() < 2 {
        return None;
    }
    Some(clean)
}

fn typst_colorbar_value_to_frac(v: f64, vmin: f64, vmax: f64, norm: &ColorNorm) -> Option<f64> {
    if !v.is_finite() {
        return None;
    }
    match norm {
        ColorNorm::Boundary(edges) | ColorNorm::Segmented(edges) => {
            if let Some(clean) = typst_clean_sorted_boundaries(edges) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
        }
        ColorNorm::Discrete { boundaries, inner } => {
            if let Some(clean) = typst_clean_sorted_boundaries(boundaries) {
                let n_bins = clean.len() - 1;
                let lo = clean[0];
                let hi = clean[n_bins];
                let span = (hi - lo).abs();
                if span < 1e-30 {
                    return None;
                }
                let tol = 1e-6 * span;
                if v < lo - tol || v > hi + tol {
                    return None;
                }
                if v <= lo {
                    return Some(0.0);
                }
                if v >= hi {
                    return Some(1.0);
                }
                let idx = clean
                    .partition_point(|&b| b <= v)
                    .saturating_sub(1)
                    .min(n_bins - 1);
                let e0 = clean[idx];
                let e1 = clean[idx + 1];
                let local = if (e1 - e0).abs() < 1e-30 {
                    0.0
                } else {
                    ((v - e0) / (e1 - e0)).clamp(0.0, 1.0)
                };
                return Some(((idx as f64 + local) / n_bins as f64).clamp(0.0, 1.0));
            }
            return typst_colorbar_value_to_frac(v, vmin, vmax, inner);
        }
        _ => {}
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        return None;
    }
    let (lo, hi) = if vmin <= vmax {
        (vmin, vmax)
    } else {
        (vmax, vmin)
    };
    let span = hi - lo;
    if span.abs() < 1e-30 {
        return ((v - lo).abs() <= 1e-12 * lo.abs().max(1.0)).then_some(0.5);
    }
    let raw_u = (v - lo) / span;
    if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
        return None;
    }
    let u = match norm {
        ColorNorm::Log | ColorNorm::SymLog { .. } => norm.normalize(v, lo, hi),
        _ => raw_u,
    };
    Some(u.clamp(0.0, 1.0))
}

fn collect_colorbar_labels<'a>(
    cb: &'a ColorbarLayout,
    theme: &Theme,
    ticks_are_auto: bool,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let r = cb.bar_rect;
    let has_min = matches!(
        cb.extend,
        plotato_core::ColorbarExtend::Min | plotato_core::ColorbarExtend::Both
    );
    let has_max = matches!(
        cb.extend,
        plotato_core::ColorbarExtend::Max | plotato_core::ColorbarExtend::Both
    );
    let (thickness, length) = if cb.horizontal {
        (r.height, r.width)
    } else {
        (r.width, r.height)
    };
    let cap_len = if has_min || has_max {
        if let Some(custom_cap) = cb.extend_size_pt.filter(|v| v.is_finite() && *v > 0.0) {
            custom_cap.min(length * 0.35)
        } else {
            (thickness * 0.7).min(length * 0.14).max(0.0)
        }
    } else {
        0.0
    };
    let body = if cb.horizontal {
        let bx = r.x + if has_min { cap_len } else { 0.0 };
        let br = r.right() - if has_max { cap_len } else { 0.0 };
        Rect::new(bx, r.y, (br - bx).max(1.0), r.height)
    } else {
        let by = r.y + if has_max { cap_len } else { 0.0 };
        let bb = r.bottom() - if has_min { cap_len } else { 0.0 };
        Rect::new(r.x, by, r.width, (bb - by).max(1.0))
    };

    let raw_tick_len = cb
        .tick_len_pt
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.tick_major_size);
    let tick_len = match cb.tick_dir.unwrap_or(TickDirection::Out) {
        TickDirection::In => 0.0,
        TickDirection::Out | TickDirection::InOut => raw_tick_len,
    };
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let tick_fs = cb
        .tick_label_size
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_side = match (cb.horizontal, cb.tick_loc) {
        (true, Some(s @ (Side::Top | Side::Bottom))) => s,
        (false, Some(s @ (Side::Left | Side::Right))) => s,
        _ => cb.side,
    };

    for t in &cb.ticks.major {
        if !t.value.is_finite() || t.label.is_empty() {
            continue;
        }
        let Some(u) = typst_colorbar_value_to_frac(t.value, cb.vmin, cb.vmax, &cb.norm) else {
            continue;
        };
        let (_, th) = estimate_text_size(&t.label, tick_fs, false);
        let (x, y, align) = match tick_side {
            Side::Right => (
                body.right() + tick_len + tick_pad,
                body.bottom() - u * body.height,
                TextAlign::Left,
            ),
            Side::Left => (
                body.x - tick_len - tick_pad,
                body.bottom() - u * body.height,
                TextAlign::Right,
            ),
            Side::Bottom => (
                body.x + u * body.width,
                body.bottom() + tick_len + tick_pad + 0.5 * th,
                TextAlign::Center,
            ),
            Side::Top => (
                body.x + u * body.width,
                body.y - tick_len - tick_pad - 0.5 * th,
                TextAlign::Center,
            ),
        };
        out.push(TypstLabel {
            text: Cow::Borrowed(&t.label),
            x,
            y,
            font_size: tick_fs,
            weight: FontWeight::Normal,
            color: tick_col,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: ticks_are_auto,
        });
    }

    if let Some(label) = &cb.label {
        push_positioned(out, label);
    }
}

fn collect_legend_labels<'a>(
    legend: &'a LegendLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    if legend.items.is_empty() && legend.title.is_none() {
        return;
    }
    if let Some(title) = &legend.title {
        push_positioned(out, title);
    }
    for item in &legend.items {
        if item.entry.label.is_empty() {
            continue;
        }
        out.push(TypstLabel {
            text: Cow::Borrowed(&item.entry.label),
            x: item.label_x,
            y: item.label_y,
            font_size: legend.fontsize,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Left,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: false,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{
        AnnotationSpec, GuideSpec, GuideTarget, LegendEntry, LegendLocation, LegendSwatchKind,
        SeriesSpec, Side,
    };
    use plotato_style::{Color, LineStyle, MarkerShape};

    fn build_scientific_figure() -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 2).with_suptitle(
            r"Diffusion & Gaussian: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$",
        );

        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 0.3679, 0.1353, 0.0498],
            Some(r"$e^{-x^2}$ decay"),
        )
        .unwrap();
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.set_title(r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$")
            .set_xlabel(r"Time $t$ ($\mu\text{s}$)")
            .set_ylabel(r"Flux $\frac{\partial u}{\partial t}$");
        ax0.config.tick_rotation_x = -30.0;
        ax0.add_annotation(AnnotationSpec {
            text: r"Peak: $10^{-3}$ & #1 [raw]".to_string(),
            x: 0.5,
            y: 0.75,
            in_axes_fraction: true,
            color: None,
            font_size: Some(8.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
        });

        fig.axes_mut(1).unwrap().series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.4, 0.7, 1.0],
            nrows: 2,
            ncols: 2,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        });
        fig.axes_mut(1)
            .unwrap()
            .set_title(r"Field $\Delta\Omega$ ($\hbar\omega$)")
            .set_xlabel(r"$x_{max}$ (m)")
            .set_ylabel(r"$y$ (m)");

        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(1),
            side: Side::Right,
            colormap: "Viridis".to_string(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some(r"Intensity ($\mathrm{W/m^2}$)".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: plotato_core::ColorbarExtend::Neither,
            inset: None,
            norm: None,
            length_frac: None,
            draw_edges: false,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        fig.guides.push(GuideSpec::Legend {
            target: GuideTarget::Axes(0),
            loc: LegendLocation::UpperRight,
            entries: vec![LegendEntry {
                label: r"$\alpha = 10^{-3}$".to_string(),
                color: Color::from_hex("#2b5b84").unwrap(),
                kind: LegendSwatchKind::Line {
                    linewidth: 1.45,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::None,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
            }],
            title: Some(r"Params ($\mathbf{k}$)".to_string()),
            ncols: None,
            frameon: None,
            fontsize: None,
            order: None,
            center: false,
            alphabetize: false,
            reverse: false,
            facecolor: None,
            edgecolor: None,
            frame_alpha: None,
            align: plotato_core::GuideAlign::Center,
            fancybox: None,
            shadow: false,
            columnspacing_pt: None,
            pad_pt: None,
            bbox_to_anchor: None,
            bbox_to_anchor_size: None,
        });

        fig
    }

    #[test]
    fn render_typst_strips_svg_text_and_emits_raw_latex_math() {
        let fig = build_scientific_figure();
        let typst_src = render_typst(&fig).expect("render_typst should succeed");

        assert!(typst_src.contains("#set page(width:"));
        assert!(typst_src.contains("image(bytes(\""));
        // Stripped vector SVG should contain zero `<text` elements.
        assert!(!typst_src.contains("<text "));
        assert!(!typst_src.contains("</text>"));

        // Typst native math translated from raw LaTeX
        assert!(typst_src.contains(r"$frac(partial u, partial t) = alpha nabla^2 u$"));
        assert!(typst_src.contains(r"$integral_0^infinity e^(-x^2) thin d x = frac(sqrt(pi), 2)$"));
        assert!(typst_src.contains(r"$10^(-3)$"));
        assert!(typst_src.contains(r"\#1 \[raw\]"));
        assert!(typst_src.contains(r"$x_(max)$"));
        assert!(typst_src.contains(r"$planck omega$"));
    }

    fn typst_cli_available() -> bool {
        Command::new("typst")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
            || Command::new("/usr/bin/typst")
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
    }

    #[test]
    fn compile_typst_pdf_svg_and_png_with_real_typst_cli() {
        if !typst_cli_available() {
            eprintln!("skipping Typst CLI compilation check: `typst` binary not found in PATH");
            return;
        }
        let fig = build_scientific_figure();

        let pdf = compile_typst_pdf(&fig).expect("typst PDF compilation should succeed");
        assert!(pdf.starts_with(b"%PDF-"), "expected valid PDF header");

        let svg = compile_typst_svg(&fig).expect("typst SVG compilation should succeed");
        assert!(svg.contains("<svg"), "expected valid SVG output");

        let png = compile_typst_png(&fig, 150.0).expect("typst PNG compilation should succeed");
        assert!(
            png.starts_with(b"\x89PNG\r\n\x1a\n"),
            "expected valid PNG header"
        );
    }

    #[test]
    fn typst_backend_trait_returns_typst_output() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("y = x"))
            .unwrap();
        let backend = TypstBackend;
        assert_eq!(backend.kind(), BackendKind::Typst);
        assert_eq!(backend.name(), "typst");
        let out = backend
            .render(&fig, &RenderOptions::default())
            .expect("TypstBackend::render should succeed");
        assert!(matches!(out, RenderOutput::Typst(s) if s.contains("#set page(")));
    }

    #[test]
    fn strip_svg_text_handles_normal_and_self_closing_tags() {
        let svg = "<svg><rect x=\"0\"/><text x=\"1\" y=\"2\">a > b</text>\n<text x=\"3\"/><circle r=\"1\"/></svg>";
        let stripped = strip_svg_text_elements(svg);
        assert_eq!(stripped, "<svg><rect x=\"0\"/><circle r=\"1\"/></svg>");
    }

    #[test]
    fn compiles_polar_pie_3d_twin_and_arrow_labels_with_typst() {
        use plotato_core::{AxesSpec, Camera3D, GridCell, StepMode};

        let mut fig = FigureSpec::subplots(2, 2);

        // Panel 0: Twin-X + Arrow patch
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 4.0], None)
            .unwrap();
        let mut twin = AxesSpec::new(
            100,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        twin.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![10.0, 20.0, 15.0],
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Dashed,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        twin.set_ylabel(r"Twin $\sigma$");
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.twin_x = Some(Box::new(twin));
        ax0.patches.push(PatchSpec::Arrow {
            x: 1.0,
            y: 2.0,
            xytext: [0.4, 3.2],
            text: Some(r"Inflection $\nabla f = 0$".to_string()),
            color: Color::BLACK,
            linewidth: 1.0,
            head_length: 5.0,
            head_width: 3.0,
            font_size: Some(8.0),
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            zorder: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
        });

        // Panel 1: Polar
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Polar;
        ax1.set_title(r"Polar $r(\theta)$");
        ax1.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![1.0, 2.0, 1.5, 2.5],
            label: None,
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.4,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 4.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        // Panel 2: Pie
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.series.push(SeriesSpec::Pie {
            values: vec![40.0, 35.0, 25.0],
            labels: vec![r"$\alpha$".into(), r"$\beta$".into(), r"$\gamma$".into()],
            colors: vec![],
            explode: vec![0.0, 0.05, 0.0],
            start_angle_deg: 90.0,
            show_pct: true,
            alpha: 1.0,
            zorder: 1,
        });

        // Panel 3: 3D
        let ax3 = fig.axes_mut(3).unwrap();
        ax3.projection = AxesProjection::ThreeD(Camera3D::default());
        ax3.config.zlabel = Some(r"Height $z$".to_string());
        ax3.series.push(SeriesSpec::Line3D {
            x: vec![0.0, 1.0, 2.0],
            y: vec![0.0, 1.0, 0.5],
            z: vec![0.0, 0.5, 1.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            linewidth: 1.5,
            alpha: 1.0,
            label: None,
        });

        let typst_src = render_typst(&fig).expect("render_typst multi-projection should succeed");
        assert!(typst_src.contains(r"$sigma$"));
        assert!(typst_src.contains(r"$nabla f = 0$"));
        assert!(typst_src.contains("40.0%"));
        assert!(typst_src.contains("180°"));
        assert!(typst_src.contains(r"$z$"));

        if typst_cli_available() {
            let pdf =
                compile_typst_pdf(&fig).expect("multi-projection typst PDF compile should succeed");
            assert!(pdf.starts_with(b"%PDF-"));
        }
    }

    #[test]
    fn compiles_inset_secondary_axis_tricontour_and_barbs_with_typst() {
        use plotato_core::{AxesSpec, GridCell, InsetSpec, SecondaryAxisSpec};

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        // Axes 0: TriContour + InsetSpec + SecondaryAxisSpec (Top + Right)
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.set_title(r"Triangulated $\Phi(x,y)$")
            .set_xlabel(r"$x$ (m)")
            .set_ylabel(r"$y$ (m)");
        ax0.add_series(SeriesSpec::TriContour {
            x: vec![0.0, 2.0, 2.0, 0.0, 1.0],
            y: vec![0.0, 0.0, 2.0, 2.0, 1.0],
            z: vec![0.0, 0.5, 1.0, 0.5, 1.5],
            triangles: None,
            levels: vec![0.25, 0.75, 1.25],
            filled: true,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.5),
            linewidth: 0.8,
            alpha: 0.9,
            label: Some(r"$\Phi$".to_string()),
            zorder: 1,
        });
        ax0.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec![r"$0$".into(), r"$\pi$".into(), r"$2\pi$".into()],
            label: Some(r"Phase $\theta$ (rad)".to_string()),
        });
        ax0.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Right,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["273".into(), "300".into(), "327".into()],
            label: Some(r"Temp $T$ (K)".to_string()),
        });

        let mut inset_ax = AxesSpec::new(
            10,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        inset_ax
            .set_title(r"Zoom $\Delta$")
            .set_xlabel(r"$x_{\mathrm{in}}$")
            .set_ylabel(r"$y_{\mathrm{in}}$");
        inset_ax.config.xlim = Some((0.5, 1.5));
        inset_ax.config.ylim = Some((0.5, 1.5));
        inset_ax.series.push(SeriesSpec::Line {
            x: vec![0.5, 1.0, 1.5],
            y: vec![0.6, 1.4, 0.8],
            label: None,
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.2,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::Circle,
            markersize: 3.0,
            alpha: 1.0,
            step: plotato_core::StepMode::None,
            zorder: 2,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax0.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.38, 0.35],
            indicate_zoom: true,
            indicator_color: Color::from_hex("#22252A").unwrap(),
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });

        // Axes 1: Barbs + SecondaryAxisSpec (Bottom + Left)
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.set_title(r"Wind Barbs $\vec{u}$")
            .set_xlabel(r"Lon ($\degree$)")
            .set_ylabel(r"Lat ($\degree$)");
        ax1.add_series(SeriesSpec::Barbs {
            x: vec![0.0, 1.0, 2.0, 1.0],
            y: vec![0.0, 1.0, 0.5, 2.0],
            u: vec![10.0, -15.0, 25.0, 5.0],
            v: vec![5.0, 10.0, -10.0, 20.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            length_pt: 12.0,
            linewidth: 0.9,
            alpha: 1.0,
            label: Some("Wind".to_string()),
            zorder: 1,
        });
        ax1.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Bottom,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["0 km".into(), "100 km".into(), "200 km".into()],
            label: Some(r"Distance $d$".to_string()),
        });
        ax1.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Left,
            tick_values: vec![0.0, 1.0, 2.0],
            tick_labels: vec!["1013".into(), "950".into(), "850".into()],
            label: Some(r"Pressure $p$ (hPa)".to_string()),
        });

        let typst_src = render_typst(&fig).expect("render_typst v0.3.0 should succeed");
        // Secondary axis math labels & tick labels
        assert!(typst_src.contains(r"Phase $theta$ (rad)"));
        assert!(typst_src.contains(r"[$2 pi$]"));
        assert!(typst_src.contains(r"Temp $T$ (K)"));
        assert!(typst_src.contains(r"Distance $d$"));
        assert!(typst_src.contains(r"Pressure $p$ (hPa)"));
        // Inset title, xlabel, ylabel, and ticks emitted recursively
        assert!(typst_src.contains(r"Zoom $Delta$"));
        assert!(typst_src.contains(r#"[$x_("in")$]"#));
        assert!(typst_src.contains(r#"[$y_("in")$]"#));

        if typst_cli_available() {
            let pdf = compile_typst_pdf(&fig).expect("v0.3.0 typst PDF compile should succeed");
            assert!(pdf.starts_with(b"%PDF-"));
        }
    }

    #[test]
    fn extra_titles_and_taylor_projection_render_in_typst() {
        let mut fig = FigureSpec::subplots(1, 2);
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.set_title("Center Title");
            ax0.config.ltitle = Some("LeftT".to_string());
            ax0.config.rtitle = Some("RightT".to_string());
            ax0.config.ultitle = Some("UL".to_string());
            ax0.config.lrtitle = Some("LR".to_string());
            ax0.add_series(SeriesSpec::Line {
                x: vec![0.0, 1.0],
                y: vec![0.0, 1.0],
                label: None,
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.2,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 4.0,
                alpha: 1.0,
                step: plotato_core::StepMode::None,
                zorder: 0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::Taylor {
                quadrant: 1,
                std_max: Some(1.5),
                ref_std: Some(1.0),
                show_rmsd: true,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            };
            ax1.set_title("Taylor Diagram");
            ax1.add_series(SeriesSpec::Scatter {
                x: vec![0.8],
                y: vec![0.6],
                sizes: vec![20.0],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.5,
                alpha: 1.0,
                label: None,
                zorder: 1,
                source_len: None,
                source_indices: None,
            });
            ax1.annotations.push(plotato_core::AnnotationSpec {
                text: "Model A".to_string(),
                x: 0.8,
                y: 0.65,
                in_axes_fraction: false,
                font_size: Some(8.0),
                color: None,
                align: TextAlign::Center,
                valign: Default::default(),
                font_weight: Default::default(),
                linespacing: None,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
            });
        }

        let typst_src =
            render_typst(&fig).expect("render_typst extra_titles + taylor should succeed");
        assert!(typst_src.contains("Center Title"));
        assert!(typst_src.contains("LeftT"));
        assert!(typst_src.contains("RightT"));
        assert!(typst_src.contains("UL"));
        assert!(typst_src.contains("LR"));
        assert!(typst_src.contains("Taylor Diagram"));
        assert!(typst_src.contains("Correlation"));
        assert!(typst_src.contains("Model A"));
    }

    #[test]
    fn wave_b_new_scales_and_geo_projections_typst() {
        use plotato_core::ScaleKind;
        use plotato_geo::GeoProjection;

        let mut fig = FigureSpec::subplots(2, 3);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;

        fig.add_line(
            0,
            vec![0.05, 0.25, 0.5, 0.75, 0.95],
            vec![0.1, 0.3, 0.5, 0.7, 0.9],
            None,
        )
        .unwrap();
        fig.axes[0].config.xscale = ScaleKind::Logit;
        fig.axes[0].config.yscale = ScaleKind::Logit;

        fig.add_line(
            1,
            vec![-9.0, -4.0, 0.0, 4.0, 9.0],
            vec![0.0, 1.0, 4.0, 9.0, 16.0],
            None,
        )
        .unwrap();
        fig.axes[1].config.xscale = ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        };

        fig.add_line(2, vec![1.0, 2.0, 5.0, 10.0], vec![1.0, 2.0, 4.0, 8.0], None)
            .unwrap();
        fig.axes[2].config.xscale = ScaleKind::Inverse;

        fig.add_line(3, vec![0.0, 1.0, 2.0], vec![-60.0, 0.0, 60.0], None)
            .unwrap();
        fig.axes[3].config.yscale = ScaleKind::SineLat;

        fig.add_line(4, vec![0.0, 1.0, 2.0], vec![-70.0, 0.0, 70.0], None)
            .unwrap();
        fig.axes[4].config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };

        fig.axes[5].projection = AxesProjection::Geo {
            projection: GeoProjection::KavrayskiyVII { center_lon: 0.0 },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
        };

        let typst_src = render_typst(&fig).expect("Typst with new ScaleKinds should render");
        assert!(typst_src.contains("#set page("));

        for proj in [
            GeoProjection::WinkelTripel { center_lon: 0.0 },
            GeoProjection::NorthPolarLaea { center_lon: 0.0 },
            GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
            GeoProjection::Healpix { center_lon: 0.0 },
            GeoProjection::Spilhaus,
            GeoProjection::ObliqueMercator {
                center_lon: 0.0,
                center_lat: 0.0,
                azimuth_deg: 45.0,
            },
            GeoProjection::NaturalEarth { center_lon: 0.0 },
            GeoProjection::NaturalEarthII { center_lon: 0.0 },
            GeoProjection::WagnerIV { center_lon: 0.0 },
            GeoProjection::WagnerVII { center_lon: 0.0 },
            GeoProjection::Bonne {
                center_lon: 0.0,
                std_parallel: 40.0,
            },
            GeoProjection::TwoPointEquidistant {
                lon1: -60.0,
                lat1: 30.0,
                lon2: 60.0,
                lat2: 30.0,
            },
        ] {
            let mut gfig = FigureSpec::subplots(1, 1);
            gfig.axes[0].projection = AxesProjection::Geo {
                projection: proj,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: None,
                land_color: None,
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim: None,
                latlim: None,
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: true,
                show_lon_labels: None,
                show_lat_labels: None,
                dms: false,
                show_lakes: false,
                round_boundary: true,
                show_minor_graticules: None,
                coast_color: None,
                border_color: None,
                river_color: None,
                lake_color: None,
                show_innerborders: false,
                innerborders_color: None,
            };
            let gtyp = render_typst(&gfig).expect("Typst with new GeoProjection should render");
            assert!(gtyp.contains("#set page("));
        }

        // Logicle biexponential scale Typst rendering
        let mut lfig = FigureSpec::subplots(1, 1);
        lfig.add_line(
            0,
            vec![-300.0, 0.0, 100.0, 10_000.0, 200_000.0],
            vec![-100.0, 0.0, 500.0, 25_000.0, 150_000.0],
            Some("Logicle"),
        )
        .unwrap();
        lfig.axes[0].config.xscale = ScaleKind::logicle_default();
        lfig.axes[0].config.yscale = ScaleKind::logicle_default();
        let ltyp = render_typst(&lfig).expect("Typst with Logicle scale should render");
        assert!(ltyp.contains("#set page("));
    }

    #[test]
    fn wave_2_custom_cmap_theme_override_scales_and_per_axis_ticks_typst() {
        use plotato_core::{ColorNorm, ColorbarExtend, GuideSpec, ScaleKind, ThemeOverride};
        use plotato_style::TickDirection;

        let mut fig = FigureSpec::subplots(1, 2);
        fig.grid.share_x = plotato_core::ShareMode::None;
        fig.grid.share_y = plotato_core::ShareMode::None;
        fig.custom_colormaps.insert(
            "custom_duo".to_string(),
            vec![[255, 0, 0, 255], [0, 255, 0, 255]],
        );
        fig.theme_override = Some(ThemeOverride {
            font_size: Some(11.0),
            tick_label_size: Some(9.5),
            ..Default::default()
        });

        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0], None)
            .unwrap();
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.xscale = ScaleKind::Exp {
            a: 2.0,
            b: 1.0,
            c: 1.0,
            inverse: false,
        };
        ax0.config.yscale = ScaleKind::Asinh { linear_width: 1.0 };
        ax0.config.x_tick_loc = Some(Side::Top);
        ax0.config.y_tick_loc = Some(Side::Right);
        ax0.config.tick_dir_x = Some(TickDirection::In);
        ax0.config.tick_rotation_y = 30.0;
        ax0.config.tick_label_size_x = Some(10.5);
        ax0.add_annotation(AnnotationSpec {
            text: "Tilted".to_string(),
            x: 0.5,
            y: 0.5,
            color: None,
            font_size: None,
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 25.0,
            border_color: Some(Color::WHITE),
            border_width: 1.5,
            bbox_facecolor: Some(Color::from_hex("#f0f0f0").unwrap()),
            bbox_edgecolor: None,
            bbox_pad: 2.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
        });

        fig.axes_mut(1).unwrap().add_series(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![1.0, 2.0, 3.0, 4.0],
            nrows: 2,
            ncols: 2,
            colormap: "custom_duo".to_string(),
            vmin: Some(0.0),
            vmax: Some(5.0),
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        });
        fig.axes_mut(1).unwrap().config.xscale = ScaleKind::Cutoff {
            thresholds: vec![0.5, 1.5],
            scales: vec![1.0, 2.0, 1.0],
        };
        fig.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(1),
            side: Side::Right,
            colormap: "custom_duo".to_string(),
            vmin: 0.0,
            vmax: 5.0,
            label: Some("Custom".to_string()),
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: Some(ColorNorm::Discrete {
                boundaries: vec![0.0, 2.0, 5.0],
                inner: Box::new(ColorNorm::Linear),
            }),
            length_frac: None,
            draw_edges: true,
            reverse: true,
            tick_loc: Some(Side::Left),
            locator: None,
            formatter: None,
            align: plotato_core::GuideAlign::Center,
            tick_len_pt: None,
            tick_dir: None,
            minor_ticks: false,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });

        let typst_src = render_typst(&fig).expect("Wave 2 Typst should render");
        assert!(typst_src.contains("size: 11.00pt"));
        assert!(typst_src.contains("Tilted"));
        assert!(typst_src.contains("25.00"));
        assert!(typst_src.contains("30.00"));
        assert!(typst_src.contains("10.50pt"));
    }

    #[test]
    fn typst_escapes_math_quotes_and_line_start_block_markup_end_to_end() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("= Heading with $5\"$")
            .set_xlabel("- item")
            .set_ylabel("+ value");
        ax.add_annotation(plotato_core::AnnotationSpec {
            text: "/ term: desc".to_string(),
            x: 0.5,
            y: 0.5,
            color: None,
            font_size: None,
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
        });

        let typst_src = render_typst(&fig).expect("Typst source should render");
        assert!(typst_src.contains(r#"[\= Heading with $5\"$]"#));
        assert!(typst_src.contains(r"[\- item]"));
        assert!(typst_src.contains(r"[\+ value]"));
        assert!(typst_src.contains(r"[\/ term: desc]"));

        // If system `typst` binary is installed, verify the generated source actually compiles!
        if std::process::Command::new("typst")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            let svg = compile_typst_svg(&fig)
                .expect("Typst source with $5\"$ and block markup must compile");
            assert!(svg.contains("<svg"));
        }
    }

    #[test]
    fn text_mode_typst_plain_and_mhchem_compile_with_typst_cli() {
        // 1. TextMode::Typst with raw Typst markup, custom preamble macro, custom font family,
        //    explicit xticklabels with Typst markup, auto numeric y-ticks, italic annotation, and bbox.
        let mut fig = FigureSpec::subplots(1, 1)
            .with_text_mode(TextMode::Typst)
            .with_typst_preamble(
                "#let badge(x) = box(fill: luma(230), inset: 2pt, radius: 2pt)[#x]",
            )
            .with_suptitle("#text(fill: blue)[*Typst Mode* #badge[v1]]");
        fig.theme.font_families = vec!["DejaVu Serif".to_string(), "serif".to_string()];

        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0],
            vec![0.5, 2.0, 1.2],
            Some("#text(fill: red)[*Peak*] #super[2]"),
        )
        .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$")
            .set_xlabel("Phase $phi$ (#sub[0])")
            .set_ylabel("Response $y$");
        ax.config.xticks = Some(vec![0.0, 1.0, 2.0]);
        ax.config.xticklabels = Some(vec![
            "#text(fill: blue)[$t_0$]".to_string(),
            "*Mid*".to_string(),
            "$t_1$".to_string(),
        ]);
        ax.add_annotation(AnnotationSpec {
            text: "#text(fill: red)[*Peak*]".to_string(),
            x: 0.5,
            y: 0.7,
            in_axes_fraction: true,
            color: None,
            font_size: Some(9.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::from_hex("#FFF8DC").unwrap()),
            bbox_edgecolor: Some(Color::BLACK),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(2.0),
            bbox_linewidth: Some(0.8),
            italic: true,
        });
        fig.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperRight,
            None,
            Some("*Legend*"),
        );

        let typst_src = render_typst(&fig).expect("TextMode::Typst should render");
        assert!(typst_src.contains("#set text(font: (\"DejaVu Serif\""));
        assert!(typst_src.contains("#let badge(x) ="));
        assert!(typst_src.contains("[#text(fill: blue)[*Typst Mode* #badge[v1]]]"));
        assert!(typst_src.contains("[$x_t = frac(a + b, c) + sum_(i=1)^n alpha_i$]"));
        assert!(typst_src.contains("[#text(fill: red)[*Peak*] #super[2]]"));
        assert!(typst_src.contains("[#text(fill: blue)[$t_0$]]"));
        assert!(typst_src.contains("[*Mid*]"));
        // Italic annotation uses `#text(style: "italic")[...]`, NOT `#emph[...]`
        assert!(typst_src.contains("#text(style: \"italic\")[#text(fill: red)[*Peak*]]"));
        assert!(!typst_src.contains("#emph["));
        // Vector bbox rect is preserved inside embedded SVG
        assert!(typst_src.contains("#fff8dc") || typst_src.contains("#FFF8DC"));

        // 2. TextMode::Plain with literal `$5 to $10` and `#tag`
        let mut fig_plain = FigureSpec::subplots(1, 1)
            .with_text_mode(TextMode::Plain)
            .with_suptitle("Cost: $5 to $10 #tag *raw*");
        fig_plain
            .add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Item $1"))
            .unwrap();
        let plain_src = render_typst(&fig_plain).expect("TextMode::Plain should render");
        assert!(plain_src.contains(r##"[#("Cost: $5 to $10 #tag *raw*")]"##));

        // 3. TextMode::MathText with `\ce{H2O}` and reaction
        let mut fig_chem =
            FigureSpec::subplots(1, 1).with_suptitle(r"Reaction: $\ce{2 H2 + O2 -> 2 H2O}$");
        fig_chem
            .add_line(
                0,
                vec![0.0, 1.0],
                vec![0.0, 1.0],
                Some(r"\ce{H2O} + \ce{Fe^{3+}}"),
            )
            .unwrap();
        fig_chem
            .axes_mut(0)
            .unwrap()
            .set_title(r"Water: $\ce{H2O}$ & $\ce{SO4^{2-}}$");
        let chem_src = render_typst(&fig_chem).expect("MathText with \\ce should render");
        assert!(chem_src.contains(r#""H"_2 "O""#));

        // Live compile ALL three with system `typst` CLI to PDF, SVG, and PNG!
        if std::process::Command::new("typst")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            for (name, spec_ref) in [
                ("typst_mode", &fig),
                ("plain_mode", &fig_plain),
                ("mhchem_mathtext", &fig_chem),
            ] {
                let pdf = compile_typst_pdf(spec_ref)
                    .unwrap_or_else(|e| panic!("{name} compile_typst_pdf failed: {e}"));
                assert!(pdf.starts_with(b"%PDF-"), "{name} PDF header");

                let svg = compile_typst_svg(spec_ref)
                    .unwrap_or_else(|e| panic!("{name} compile_typst_svg failed: {e}"));
                assert!(svg.contains("<svg"), "{name} SVG root");

                let png = compile_typst_png(spec_ref, 120.0)
                    .unwrap_or_else(|e| panic!("{name} compile_typst_png failed: {e}"));
                assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n", "{name} PNG header");
            }
        }
    }
}
