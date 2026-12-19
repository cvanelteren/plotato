//! Publication Typst backend for MegaPlot with native LaTeX-to-Typst math typesetting.
//!
//! Renders 100% vector plot geometry via `megaplot-export-svg` (stripping SVG `<text>` elements)
//! and overlays every title, tick label, axis label, legend, colorbar, annotation, and math
//! expression directly from `(FigureSpec, LayoutResult)` using Typst 0.15 typography.

pub mod latex;

pub use latex::latex_to_typst_content;

use glam::Vec3;
use megaplot_core::{
    AxesProjection, AxesSpec, BackendKind, ColorNorm, FigureSpec, PatchSpec, RenderBackend,
    RenderOptions, RenderOutput, ScaleKind, SeriesSpec, Side, scale_normalize,
};
use megaplot_geo::{GeoProjection, project_lonlat};
use megaplot_layout::{
    AxesLayout, ColorbarLayout, LayoutError, LayoutResult, LegendLayout, PositionedText, Rect,
    solve_layout,
};
use megaplot_style::{Color, FontWeight, TextAlign, Theme, TickDirection, estimate_text_size};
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
    Svg(#[from] megaplot_export_svg::SvgError),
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

/// Render a [`FigureSpec`] with a pre-solved [`LayoutResult`] to a Typst 0.15 source document.
pub fn render_typst_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Result<String, TypstError> {
    let svg_full = megaplot_export_svg::render_svg_with_layout(spec, layout)?;
    let svg_vector_only = strip_svg_text_elements(&svg_full);

    let w = layout.figure_width_pt;
    let h = layout.figure_height_pt;
    let base_pt = spec.theme.font_size.max(1.0);

    let mut labels = Vec::with_capacity(64);
    collect_figure_labels(spec, layout, &mut labels);

    let mut out = String::with_capacity(svg_vector_only.len() + labels.len() * 96 + 512);
    let _ = writeln!(out, "#set page(width: {w:.2}pt, height: {h:.2}pt, margin: 0pt)");
    let _ = writeln!(
        out,
        "#set text(font: (\"Helvetica\", \"Liberation Sans\", \"DejaVu Sans\"), size: {base_pt:.2}pt)"
    );
    out.push_str(
        "#let mp_label(x, y, ax, rot, sz, wt, col, body) = {\n  \
         let styled = text(size: sz, weight: wt, fill: col, body)\n  \
         place(top + left, dx: x, dy: y, context {\n    \
           let m = measure(styled)\n    \
           let ox = if ax == \"center\" { -m.width / 2 } else if ax == \"right\" { -m.width } else { 0pt }\n    \
           let oy = -m.height / 2\n    \
           let orig = if ax == \"center\" { horizon + center } else if ax == \"right\" { horizon + right } else { horizon + left }\n    \
           move(dx: ox, dy: oy, if rot != 0 { rotate(rot * 1deg, origin: orig, styled) } else { styled })\n  \
         })\n\
         }\n",
    );

    out.push_str("#place(top + left, image(bytes(\"");
    write_typst_string_escaped(&mut out, &svg_vector_only);
    let _ = writeln!(
        out,
        "\"), format: \"svg\", width: {w:.2}pt, height: {h:.2}pt))"
    );

    for lbl in &labels {
        emit_typst_label(&mut out, lbl);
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

    let mut child = match spawn("typst") {
        Ok(c) => c,
        Err(e) if e.kind() == ErrorKind::NotFound => spawn("/usr/bin/typst")
            .map_err(|err| TypstError::Compile(format!("failed to invoke typst: {err}")))?,
        Err(e) => return Err(TypstError::Compile(format!("failed to invoke typst: {e}"))),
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

struct TypstLabel<'a> {
    text: Cow<'a, str>,
    x: f64,
    y: f64,
    font_size: f64,
    weight: FontWeight,
    color: Color,
    align: TextAlign,
    rotation_deg: f64,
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
    });
}

fn emit_typst_label(out: &mut String, lbl: &TypstLabel<'_>) {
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
    let [r, g, b, a] = lbl.color.to_rgba8();
    let content = latex_to_typst_content(&lbl.text);

    let _ = write!(
        out,
        "#mp_label({:.2}pt, {:.2}pt, \"{align_str}\", {rot:.2}, {:.2}pt, \"{weight_str}\", rgb(\"#{r:02X}{g:02X}{b:02X}",
        lbl.x, lbl.y, lbl.font_size
    );
    if a < 255 {
        let _ = write!(out, "{a:02X}");
    }
    let _ = writeln!(out, "\"))[{content}]");
}

fn collect_figure_labels<'a>(
    spec: &'a FigureSpec,
    layout: &'a LayoutResult,
    out: &mut Vec<TypstLabel<'a>>,
) {
    for al in &layout.axes {
        if let Some(ax) = spec.axes_ref(al.axes_id) {
            collect_axes_labels(ax, al, &spec.theme, out);
        }
    }
    for cb in &layout.colorbars {
        collect_colorbar_labels(cb, &spec.theme, out);
    }
    for leg in &layout.legends {
        collect_legend_labels(leg, &spec.theme, out);
    }
    for span_lbl in &layout.span_labels {
        push_positioned(out, span_lbl);
    }
    if let Some(suptitle) = &layout.suptitle {
        push_positioned(out, suptitle);
    }
}

fn collect_axes_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    match &ax.projection {
        AxesProjection::Cartesian2D => {
            collect_axes_2d_labels(ax, al, theme, out);
        }
        AxesProjection::ThreeD(cam) => {
            collect_axes_3d_labels(ax, al, cam, theme, out);
        }
        AxesProjection::Polar => {
            collect_axes_polar_labels(al, theme, out);
        }
        AxesProjection::Geo { .. } | AxesProjection::Globe3D { .. } => {}
    }

    collect_axes_annotations(ax, al, theme, out);

    if let Some(title) = &al.title {
        push_positioned(out, title);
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
        collect_axes_labels(&panel_spec.axes, &panel_layout.axes, theme, out);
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
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty() && ax.series.iter().all(|s| matches!(s, SeriesSpec::Pie { .. }))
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

    let tick_out = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };

    // X major tick labels
    if al.show_x_ticklabels {
        for t in &al.x_ticks.major {
            let px = mapper.map_x(t.value);
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty() {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let rot = ax.config.tick_rotation_x;
            let cos_t = rot.to_radians().cos().abs();
            let anchor_y = pb.bottom() + tick_out + theme.tick_major_pad + 0.5 * th * cos_t;
            let align = if rot > 1e-6 {
                TextAlign::Left
            } else if rot < -1e-6 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: anchor_y,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align,
                rotation_deg: rot,
            });
        }
    }

    // Y major tick labels
    if al.show_y_ticklabels {
        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty()
            {
                continue;
            }
            let label_x = pb.x - tick_out - theme.tick_major_pad;
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: label_x,
                y: py,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
            });
        }
    }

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
            if !py.is_finite() || py < pb.y - 0.5 || py > pb.bottom() + 0.5 || t.label.is_empty()
            {
                continue;
            }
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: pb.right() + tick_out + theme.tick_major_pad,
                y: py,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Left,
                rotation_deg: 0.0,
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
            if !px.is_finite() || px < pb.x - 0.5 || px > pb.right() + 0.5 || t.label.is_empty()
            {
                continue;
            }
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: px,
                y: pb.y - tick_out - theme.tick_major_pad - 0.5 * th,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
        if let Some(lbl) = &ty_layout.label {
            push_positioned(out, lbl);
        }
    }
}

fn collect_axes_polar_labels<'a>(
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
    let span = r_max - r_min;

    let label_angle = 22.5_f64.to_radians();
    for t in &al.y_ticks.major {
        if t.label.is_empty() || !t.value.is_finite() || !span.is_finite() || span.abs() < 1e-30 {
            continue;
        }
        let pr = ((t.value - r_min) / span).max(0.0) * radius;
        if pr > 2.0 && pr <= radius + 0.5 {
            out.push(TypstLabel {
                text: Cow::Borrowed(&t.label),
                x: cx + pr * label_angle.cos(),
                y: cy - pr * label_angle.sin(),
                font_size: (theme.tick_label_size * 0.9).max(6.0),
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
            });
        }
    }

    let label_pad = 4.0;
    for deg in (0..360).step_by(45) {
        let rad = (deg as f64).to_radians();
        let cos_a = rad.cos();
        let sin_a = rad.sin();
        let lbl = format!("{deg}°");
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
        });
    }
}

fn collect_axes_3d_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    cam: &megaplot_core::Camera3D,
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
            });
        }
    }
}

fn collect_axes_annotations<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    collect_annotations_with_bounds(ax, al, al.x_bounds, al.y_bounds, theme, out);
    if let (Some(tx), Some(tl)) = (ax.twin_x.as_deref(), al.twin_x.as_deref()) {
        collect_annotations_with_bounds(tx, al, al.x_bounds, tl.bounds, theme, out);
    }
    if let (Some(ty), Some(tl)) = (ax.twin_y.as_deref(), al.twin_y.as_deref()) {
        collect_annotations_with_bounds(ty, al, tl.bounds, al.y_bounds, theme, out);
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
                AxesProjection::Cartesian2D => cart_mapper.map_point(ann.x, ann.y),
                AxesProjection::ThreeD(_) => None,
                AxesProjection::Polar => {
                    let pb = al.plot_box;
                    let min_dim = pb.width.min(pb.height);
                    let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
                    let radius = (0.5 * min_dim - label_margin).max(8.0);
                    let (r_min, r_max) = al.y_bounds;
                    let span = r_max - r_min;
                    if ann.x.is_finite()
                        && ann.y.is_finite()
                        && span.is_finite()
                        && span.abs() >= 1e-30
                    {
                        let pr = ((ann.y - r_min) / span).max(0.0) * radius;
                        let px = pb.center_x() + pr * ann.x.cos();
                        let py = pb.center_y() - pr * ann.x.sin();
                        (px.is_finite() && py.is_finite()).then_some((px, py))
                    } else {
                        None
                    }
                }
                AxesProjection::Geo { projection, .. } => {
                    project_lonlat(ann.x, ann.y, *projection).and_then(|p| {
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
                    })
                }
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
            }
        };
        if let Some((px, py)) = pos {
            out.push(TypstLabel {
                text: Cow::Borrowed(&ann.text),
                x: px,
                y: py,
                font_size: ann.font_size.unwrap_or(theme.font_size),
                weight: FontWeight::Normal,
                color: ann.color.unwrap_or(theme.label_color),
                align: ann.align,
                rotation_deg: 0.0,
            });
        }
    }
}

fn collect_colorbar_labels<'a>(
    cb: &'a ColorbarLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let r = cb.bar_rect;
    let tick_len = theme.tick_major_size;
    let tick_pad = theme.tick_major_pad;
    let tick_col = theme.tick_color;
    let span = cb.vmax - cb.vmin;

    for t in &cb.ticks.major {
        if !t.value.is_finite() || !span.is_finite() || span.abs() < 1e-30 || t.label.is_empty() {
            continue;
        }
        let raw_u = (t.value - cb.vmin) / span;
        if !(-1e-6..=1.0 + 1e-6).contains(&raw_u) {
            continue;
        }
        let u = match &cb.norm {
            ColorNorm::Log => cb.norm.normalize(t.value, cb.vmin, cb.vmax),
            _ => raw_u.clamp(0.0, 1.0),
        };
        let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
        let (x, y, align) = match cb.side {
            Side::Right => (
                r.right() + tick_len + tick_pad,
                r.bottom() - u * r.height,
                TextAlign::Left,
            ),
            Side::Left => (
                r.x - tick_len - tick_pad,
                r.bottom() - u * r.height,
                TextAlign::Right,
            ),
            Side::Bottom => (
                r.x + u * r.width,
                r.bottom() + tick_len + tick_pad + 0.5 * th,
                TextAlign::Center,
            ),
            Side::Top => (
                r.x + u * r.width,
                r.y - tick_len - tick_pad - 0.5 * th,
                TextAlign::Center,
            ),
        };
        out.push(TypstLabel {
            text: Cow::Borrowed(&t.label),
            x,
            y,
            font_size: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: tick_col,
            align,
            rotation_deg: 0.0,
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
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use megaplot_core::{
        AnnotationSpec, GuideSpec, GuideTarget, LegendEntry, LegendLocation, LegendSwatchKind,
        SeriesSpec, Side,
    };
    use megaplot_style::{Color, LineStyle, MarkerShape};

    fn build_scientific_figure() -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 2)
            .with_suptitle(r"Diffusion & Gaussian: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$");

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
            }],
            title: Some(r"Params ($\mathbf{k}$)".to_string()),
            ncols: None,
            frameon: None,
            fontsize: None,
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

    #[test]
    fn compile_typst_pdf_svg_and_png_with_real_typst_cli() {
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
        use megaplot_core::{AxesSpec, Camera3D, GridCell, StepMode};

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

        let pdf = compile_typst_pdf(&fig).expect("multi-projection typst PDF compile should succeed");
        assert!(pdf.starts_with(b"%PDF-"));
    }
}
