//! Scientific projections and specialized coordinate systems.

pub mod broken_axis;
pub mod poincare;
pub mod quaternary;
pub mod skewt;
pub mod smith;
pub mod stereonet;

pub use broken_axis::*;
pub use poincare::*;
pub use quaternary::*;
pub use skewt::*;
pub use smith::*;
pub use stereonet::*;

use crate::scale::ScaleKind;
use crate::spec::{AnnotationSpec, AxesSpec, SeriesSpec, StepMode};
use plotato_style::{
    Color, FontWeight, LineStyle, MarkerShape, SpineVisibility, TextAlign, TextVAlign,
};
use std::f64::consts::TAU;

const NO_SPINES: SpineVisibility = SpineVisibility {
    left: false,
    right: false,
    top: false,
    bottom: false,
};

#[derive(Clone, Copy)]
struct StrokeSpec {
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    zorder: i32,
}

impl StrokeSpec {
    #[inline]
    fn new(color: Color, linewidth: f64, linestyle: LineStyle, alpha: f32, zorder: i32) -> Self {
        Self {
            color,
            linewidth,
            linestyle,
            alpha,
            zorder,
        }
    }

    #[inline]
    fn solid(color: Color, linewidth: f64, alpha: f32, zorder: i32) -> Self {
        Self::new(color, linewidth, LineStyle::Solid, alpha, zorder)
    }
}

#[derive(Clone, Copy)]
struct ScatterStyle {
    color: Color,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    zorder: i32,
}

#[inline]
fn sanitize_alpha(val: f32, fallback: f32) -> f32 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

#[inline]
fn positive_or(val: f64, fallback: f64) -> f64 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        fallback
    }
}

#[inline]
fn non_neg_or(val: f64, fallback: f64) -> f64 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        fallback
    }
}

#[inline]
fn theme_color(
    override_col: Option<Color>,
    dark: bool,
    dark_rgb: (u8, u8, u8),
    light: Color,
) -> Color {
    override_col.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(dark_rgb.0, dark_rgb.1, dark_rgb.2)
        } else {
            light
        }
    })
}

fn configure_hidden_cartesian_axes(ax: &mut AxesSpec, xlim: (f64, f64), ylim: (f64, f64)) {
    ax.config.xlim = Some(xlim);
    ax.config.ylim = Some(ylim);
    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Linear;
    ax.config.invert_x = false;
    ax.config.invert_y = false;
    ax.config.aspect = Some(1.0);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.spines = Some(NO_SPINES);
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config.yticklabels = Some(Vec::new());
    ax.config.margin_x = Some(0.0);
    ax.config.margin_y = Some(0.0);
}

fn sample_circle(cx: f64, cy: f64, radius: f64, n_steps: usize) -> (Vec<f64>, Vec<f64>) {
    let steps = n_steps.max(24);
    let mut xs = Vec::with_capacity(steps + 1);
    let mut ys = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let (s, c) = (TAU * (i as f64) / (steps as f64)).sin_cos();
        xs.push(cx + radius * c);
        ys.push(cy + radius * s);
    }
    (xs, ys)
}

#[inline]
fn outward_align(dx: f64, dy: f64, thresh: f64) -> (TextAlign, TextVAlign) {
    let align = if dx > thresh {
        TextAlign::Left
    } else if dx < -thresh {
        TextAlign::Right
    } else {
        TextAlign::Center
    };
    let valign = if dy > thresh {
        TextVAlign::Bottom
    } else if dy < -thresh {
        TextVAlign::Top
    } else {
        TextVAlign::Center
    };
    (align, valign)
}

fn fmt_compact_num(val: f64, decimals: usize) -> String {
    if !val.is_finite() {
        return String::new();
    }
    let clean = if val.abs() < 1e-12 { 0.0 } else { val };
    let s = format!("{clean:.decimals$}");
    let trimmed = if decimals > 0 {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s.as_str()
    };
    if trimmed == "-0" || trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn push_marked_line(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    label: Option<String>,
    stroke: StrokeSpec,
    marker: MarkerShape,
    markersize: f64,
) {
    if x.is_empty() || x.len() != y.len() {
        return;
    }
    ax.series.push(SeriesSpec::Line {
        x,
        y,
        label,
        color: stroke.color,
        linewidth: stroke.linewidth,
        linestyle: stroke.linestyle,
        marker,
        markersize,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        alpha: sanitize_alpha(stroke.alpha, 1.0),
        step: StepMode::None,
        zorder: stroke.zorder,
        bounds_override: None,
        exclude_from_bounds: false,
    });
}

fn push_line(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    label: Option<String>,
    stroke: StrokeSpec,
) {
    if x.len() < 2 || x.len() != y.len() {
        return;
    }
    push_marked_line(ax, x, y, label, stroke, MarkerShape::None, 0.0);
}

fn push_points_line(
    ax: &mut AxesSpec,
    pts: &[[f64; 2]],
    label: Option<String>,
    stroke: StrokeSpec,
) {
    if pts.len() < 2 {
        return;
    }
    let mut x = Vec::with_capacity(pts.len());
    let mut y = Vec::with_capacity(pts.len());
    for &[px, py] in pts {
        if px.is_finite() && py.is_finite() {
            x.push(px);
            y.push(py);
        }
    }
    push_line(ax, x, y, label, stroke);
}

fn push_scatter(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    sizes: Vec<f64>,
    label: Option<String>,
    style: ScatterStyle,
) {
    ax.series.push(SeriesSpec::Scatter {
        x,
        y,
        sizes,
        color: style.color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: style.marker,
        edgecolor: style.edgecolor,
        edgewidth: style.edgewidth,
        alpha: sanitize_alpha(style.alpha, 1.0),
        label,
        zorder: style.zorder,
        source_len: None,
        source_indices: None,
    });
}

fn make_annotation(
    text: String,
    pos: [f64; 2],
    color: Color,
    font_size: f64,
    align: TextAlign,
    valign: TextVAlign,
) -> AnnotationSpec {
    AnnotationSpec {
        text,
        x: pos[0],
        y: pos[1],
        color: Some(color),
        font_size: Some(font_size),
        align,
        valign,
        font_weight: FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    }
}

fn push_annotation(
    ax: &mut AxesSpec,
    text: String,
    pos: [f64; 2],
    color: Color,
    font_size: f64,
    align: TextAlign,
    valign: TextVAlign,
) {
    if !pos[0].is_finite() || !pos[1].is_finite() || text.is_empty() {
        return;
    }
    ax.annotations
        .push(make_annotation(text, pos, color, font_size, align, valign));
}

#[cfg(test)]
fn test_axes() -> AxesSpec {
    use crate::spec::GridCell;
    AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    )
}
