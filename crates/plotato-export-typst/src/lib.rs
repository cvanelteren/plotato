//! Publication Typst backend for Plotato with native LaTeX-to-Typst math typesetting.
//!
//! Renders 100% vector plot geometry via `plotato-export-svg` (stripping SVG `<text>` elements)
//! and overlays every title, tick label, axis label, legend, colorbar, annotation, and math
//! expression directly from `(FigureSpec, LayoutResult)` using Typst 0.15 typography.

mod axes;
mod display_list;
mod guides;
mod helpers;
pub mod latex;
mod projections;
#[cfg(test)]
mod tests;

pub use latex::{escape_typst_plain, latex_to_typst_content};

use axes::collect_figure_labels;
use helpers::{TypstBbox, emit_typst_label, write_typst_string_escaped};
use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput};
use plotato_layout::{LayoutError, LayoutResult, solve_layout};
use plotato_style::Theme;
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

/// Options controlling Typst export layout and SVG passthrough behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TypstExportOptions {
    /// When `true` (default), emits `#set page(width: ..., height: ..., margin: 0pt, fill: none)`
    /// for a standalone Typst document. When `false`, emits a self-contained `#box(width: ..., height: ...)[...]`
    /// fragment suitable for `#include` or pasting inside an existing Typst manuscript without
    /// altering host page setup.
    pub standalone: bool,
    /// When `true`, embeds Plotato's complete vector SVG (including Plotato's native SVG text
    /// and mathtext) directly via Typst `#image(bytes(...), format: "svg", ...)` without
    /// stripping `<text>` elements or re-measuring glyph metrics.
    pub svg_passthrough: bool,
}

impl Default for TypstExportOptions {
    fn default() -> Self {
        Self {
            standalone: true,
            svg_passthrough: false,
        }
    }
}

/// Render a [`FigureSpec`] to a self-contained Typst 0.15 source document.
pub fn render_typst(spec: &FigureSpec) -> Result<String, TypstError> {
    let layout = solve_layout(spec)?;
    render_typst_with_layout_and_options(spec, &layout, TypstExportOptions::default())
}

/// Render a [`FigureSpec`] to Typst source using explicit [`TypstExportOptions`].
pub fn render_typst_with_options(
    spec: &FigureSpec,
    options: TypstExportOptions,
) -> Result<String, TypstError> {
    let layout = if options.svg_passthrough {
        plotato_layout::solve_layout_with_text_mode(
            spec,
            match spec.text_mode {
                plotato_core::TextMode::Typst => plotato_core::TextMode::Plain,
                other => other,
            },
        )?
    } else {
        solve_layout(spec)?
    };
    render_typst_with_layout_and_options(spec, &layout, options)
}

/// Convenience helper rendering a Typst SVG passthrough document or embeddable fragment.
pub fn render_typst_svg_passthrough(
    spec: &FigureSpec,
    standalone: bool,
) -> Result<String, TypstError> {
    render_typst_with_options(
        spec,
        TypstExportOptions {
            standalone,
            svg_passthrough: true,
        },
    )
}

/// Build the Typst `font: (...)` argument from `theme.font_family_stack()`, preserving
/// the default sans fallback list when the primary family is default sans and appending
/// CJK fallback families when `include_cjk` is `true`.
fn format_typst_font_list(theme: &Theme, include_cjk: bool) -> String {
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

    if include_cjk {
        for f in [
            "Noto Sans CJK SC",
            "Noto Sans CJK JP",
            "Noto Sans CJK KR",
            "IBM Plex Sans JP",
            "IBM Plex Sans TC",
            "NanumSquare",
            "WenQuanYi Micro Hei",
            "PingFang SC",
            "Hiragino Sans",
            "Microsoft YaHei",
        ] {
            push_unique(&mut fonts, f);
        }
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
    render_typst_with_layout_and_options(spec, layout, TypstExportOptions::default())
}

/// Render a [`FigureSpec`] with a pre-solved [`LayoutResult`] and explicit [`TypstExportOptions`].
pub fn render_typst_with_layout_and_options(
    spec: &FigureSpec,
    layout: &LayoutResult,
    options: TypstExportOptions,
) -> Result<String, TypstError> {
    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;

    if options.svg_passthrough {
        let svg_full = plotato_export_svg::render_svg_with_layout(spec, layout)?;
        let mut out = String::with_capacity(svg_full.len() + svg_full.len() / 6 + 256);
        if options.standalone {
            let _ = writeln!(
                out,
                "#set page(width: {w:.2}pt, height: {h:.2}pt, margin: 0pt, fill: none)"
            );
            out.push_str("#image(bytes(\"");
            write_typst_string_escaped(&mut out, &svg_full);
            let _ = writeln!(
                out,
                "\"), format: \"svg\", width: {w:.2}pt, height: {h:.2}pt)"
            );
        } else {
            let _ = writeln!(out, "#box(width: {w:.2}pt, height: {h:.2}pt)[");
            out.push_str("  #image(bytes(\"");
            write_typst_string_escaped(&mut out, &svg_full);
            let _ = writeln!(
                out,
                "\"), format: \"svg\", width: {w:.2}pt, height: {h:.2}pt)"
            );
            out.push_str("]\n");
        }
        return Ok(out);
    }

    let svg_full = plotato_export_svg::render_svg_for_typst_underlay(spec, layout)?;

    let theme = &layout.theme;
    let base_pt = theme.font_size.max(1.0);

    let mut labels = Vec::with_capacity(64);
    let mut bboxes: std::collections::HashMap<usize, TypstBbox> = std::collections::HashMap::new();
    collect_figure_labels(spec, layout, &mut labels, &mut bboxes);

    let has_cjk = labels.iter().any(|l| plotato_style::contains_cjk(&l.text));
    let font_list = format_typst_font_list(theme, has_cjk);

    let mut out =
        String::with_capacity(svg_full.len() + svg_full.len() / 6 + labels.len() * 96 + 1024);
    if options.standalone {
        let _ = writeln!(
            out,
            "#set page(width: {w:.2}pt, height: {h:.2}pt, margin: 0pt, fill: none)"
        );
    } else {
        let _ = writeln!(out, "#box(width: {w:.2}pt, height: {h:.2}pt)[");
    }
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
    write_svg_without_text_typst_escaped(&mut out, &svg_full);
    let _ = writeln!(
        out,
        "\"), format: \"svg\", width: {w:.2}pt, height: {h:.2}pt))"
    );

    for (idx, lbl) in labels.iter().enumerate() {
        emit_typst_label(&mut out, lbl, bboxes.get(&idx).copied(), spec.text_mode);
    }

    if !options.standalone {
        out.push_str("]\n");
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
    compile_typst_svg_with_options(spec, TypstExportOptions::default())
}

/// Compile a [`FigureSpec`] to an SVG string using the system `typst` CLI and explicit options.
pub fn compile_typst_svg_with_options(
    spec: &FigureSpec,
    options: TypstExportOptions,
) -> Result<String, TypstError> {
    let typst_src = render_typst_with_options(
        spec,
        TypstExportOptions {
            standalone: true,
            svg_passthrough: options.svg_passthrough,
        },
    )?;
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

/// Visit all non-`<text>` slices of `svg` in order with zero intermediate allocation.
fn visit_svg_without_text(svg: &str, mut emit: impl FnMut(&str)) {
    let bytes = svg.as_bytes();
    let len = bytes.len();
    let mut i = 0;

    while let Some(rel) = svg[i..].find("<text") {
        let tag_start = i + rel;
        let is_text_elem = bytes
            .get(tag_start + 5)
            .is_some_and(|&b| b.is_ascii_whitespace() || b == b'>' || b == b'/');
        if !is_text_elem {
            emit(&svg[i..tag_start + 5]);
            i = tag_start + 5;
            continue;
        }

        let mut j = tag_start + 5;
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
                self_closing = j > tag_start && bytes[j - 1] == b'/';
                j += 1;
                break;
            } else {
                j += 1;
            }
        }

        if self_closing {
            if tag_start > i {
                emit(&svg[i..tag_start]);
            }
            if bytes.get(j) == Some(&b'\n') {
                j += 1;
            }
            i = j;
            continue;
        }

        if let Some(close_rel) = svg[j..].find("</text>") {
            if tag_start > i {
                emit(&svg[i..tag_start]);
            }
            let mut end = j + close_rel + "</text>".len();
            if bytes.get(end) == Some(&b'\n') {
                end += 1;
            }
            i = end;
            continue;
        }

        // Unclosed `<text`: preserve verbatim.
        emit(&svg[i..tag_start + 5]);
        i = tag_start + 5;
    }

    if i < len {
        emit(&svg[i..]);
    }
}

/// Stream `svg` directly into `out` as a Typst-escaped string literal while skipping
/// `<text ...>...</text>` and `<text .../>` elements in a single pass with zero intermediate
/// SVG buffer allocation.
fn write_svg_without_text_typst_escaped(out: &mut String, svg: &str) {
    visit_svg_without_text(svg, |chunk| write_typst_string_escaped(out, chunk));
}

#[cfg(test)]
fn strip_svg_text_elements(svg: &str) -> String {
    let mut out = String::with_capacity(svg.len());
    visit_svg_without_text(svg, |chunk| out.push_str(chunk));
    out
}
