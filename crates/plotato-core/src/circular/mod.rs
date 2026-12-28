//! Native pure-Rust layout and geometry engines for circular and multidimensional plots:
//!
//! - **Chord Diagram**: Proportional annular sector arcs (`PatchSpec::Polygon`),
//!   quadratic-Bezier flow ribbons (`PatchSpec::Polygon`), and radial/aligned
//!   [`AnnotationSpec`] labels for symmetric or directed flow matrices.
//! - **Parallel Coordinates**: Per-column `[0, 1]` normalization or shared scale,
//!   crisp vertical feature rails (`PatchSpec::VLine`), bottom/top column bound
//!   annotations, and straight or smooth cubic Catmull-Rom observation curves
//!   grouped by class with automatic legend entries.
//! - **Radar / Spider Chart**: Concentric polygonal or circular grid rings, radial
//!   spokes, outer spoke [`AnnotationSpec`] labels, translucent filled series
//!   polygons (`PatchSpec::Polygon`), crisp perimeter [`SeriesSpec::Line`] with
//!   vertex markers, and automatic legend support.
//!
//! All three plots emit native [`AxesSpec`] primitives so every Plotato backend
//! (`wgpu`, CPU raster, SVG, PDF, Typst, HTML) renders identical geometry.

mod chord;
mod parallel_coords;
mod radar;
#[cfg(test)]
mod tests;

pub use chord::{ChordConfig, ChordLayout, ChordSector, apply_chord};
pub use parallel_coords::{ParallelCoordsConfig, ParallelCoordsLayout, apply_parallel_coords};
pub use radar::{RadarConfig, RadarLayout, apply_radar};

use crate::spec::{AnnotationSpec, AxesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, SpineVisibility, TextAlign, Theme};

// ===========================================================================
// Shared formatting and geometry helpers
// ===========================================================================

fn format_compact_value(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let clean = if v.abs() < 1e-12 { 0.0 } else { v };
    let abs = clean.abs();
    if abs >= 1e5 || (abs > 0.0 && abs < 1e-3) {
        format!("{clean:.2e}")
    } else if (clean - clean.round()).abs() < 1e-9 {
        format!("{:.0}", clean.round())
    } else {
        let s = format!("{clean:.3}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    }
}

fn quad_bezier_points(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], steps: usize) -> Vec<[f64; 2]> {
    let n = steps.max(4);
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let omt = 1.0 - t;
        let x = omt * omt * p0[0] + 2.0 * omt * t * p1[0] + t * t * p2[0];
        let y = omt * omt * p0[1] + 2.0 * omt * t * p1[1] + t * t * p2[1];
        pts.push([x, y]);
    }
    pts
}

fn arc_points(radius: f64, theta0: f64, theta1: f64, min_steps: usize) -> Vec<[f64; 2]> {
    let span = (theta1 - theta0).abs();
    let steps = min_steps.max(2).max((span / 0.05).ceil() as usize + 1);
    let mut pts = Vec::with_capacity(steps);
    for i in 0..steps {
        let frac = (i as f64) / ((steps - 1) as f64);
        let th = theta0 + frac * (theta1 - theta0);
        pts.push([radius * th.cos(), radius * th.sin()]);
    }
    pts
}

fn annular_sector_polygon(
    r_inner: f64,
    r_outer: f64,
    theta0: f64,
    theta1: f64,
    min_steps: usize,
) -> Vec<[f64; 2]> {
    let mut pts = arc_points(r_outer, theta0, theta1, min_steps);
    let inner = arc_points(r_inner, theta1, theta0, min_steps);
    pts.extend(inner);
    pts
}

#[allow(clippy::too_many_arguments)]
fn push_annotation(
    ax: &mut AxesSpec,
    text: String,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    align: TextAlign,
    rotation_deg: f64,
) {
    ax.annotations.push(AnnotationSpec {
        text,
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg,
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
    });
}

fn theme_text_color(theme: &Theme) -> Color {
    if is_dark_theme(theme) {
        Color::from_srgb_u8(0xe6, 0xed, 0xf3)
    } else {
        Color::from_srgb_u8(0x22, 0x25, 0x2a)
    }
}

fn theme_muted_text_color(theme: &Theme) -> Color {
    if is_dark_theme(theme) {
        Color::from_srgb_u8(0x9b, 0xa7, 0xb4)
    } else {
        Color::from_srgb_u8(0x5b, 0x64, 0x70)
    }
}

fn resolve_palette_color(
    explicit: Option<&[Color]>,
    ax: &AxesSpec,
    theme: &Theme,
    idx: usize,
) -> Color {
    if let Some(colors) = explicit
        && !colors.is_empty()
    {
        return colors[idx % colors.len()];
    }
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    cycle.color_at(idx)
}

fn no_spines() -> SpineVisibility {
    SpineVisibility {
        top: false,
        right: false,
        bottom: false,
        left: false,
    }
}

fn configure_circular_axes(ax: &mut AxesSpec, pad: f64) {
    ax.config.xlim = Some((-pad, pad));
    ax.config.ylim = Some((-pad, pad));
    ax.config.aspect = Some(1.0);
    ax.config.spines = Some(no_spines());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
}
