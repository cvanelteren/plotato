//! Clinical oncology, structural biology, genomics, and flow cytometry plotting
//! primitives in pure Rust.
//!
//! All six engines emit standard [`SeriesSpec`], [`PatchSpec`], and
//! [`AnnotationSpec`] nodes into [`AxesSpec`] so every Plotato backend
//! (`wgpu`, CPU raster, SVG, PDF, Typst, and interactive HTML) renders
//! identical publication-grade output:
//!
//! 1. **Waterfall Plot** ([`apply_waterfall`]) -- sorted best tumor-change
//!    percentage bars colored by RECIST 1.1 response category (CR/PR/SD/PD)
//!    with `+20%` and `-30%` clinical threshold reference lines.
//! 2. **Swimmer Plot** ([`apply_swimmer`]) -- horizontal patient timeline bars
//!    sorted by treatment duration, cohort color coding, milestone event
//!    markers, and directional ongoing-treatment arrows.
//! 3. **OncoPrint / Comut** ([`apply_oncoprint`]) -- `(n_genes x n_samples)`
//!    alteration matrix with memoSort mutual-exclusivity sample ordering,
//!    background grey tiles, layered alteration glyphs (full-height CNA
//!    amplification/deletion rectangles plus mid-height SNV/splice/fusion
//!    bars), and right-side per-gene mutation frequency percentage labels.
//! 4. **Ramachandran Plot** ([`apply_ramachandran`]) -- `[-180, 180]^2`
//!    backbone torsion $(\phi, \psi)$ plot with built-in favored and allowed
//!    structural polygons ($\alpha_R$, $\beta$, $\alpha_L$), $\phi=0$/$\psi=0$
//!    crosshairs, and warm-accent outlier highlighting.
//! 5. **Circos Ideogram Tracks** ([`apply_circos_ideogram`]) -- circular
//!    chromosome arcs with angular gap padding, cytobands, outward genomic
//!    ticks and labels, radial scatter/bar/line tracks, and interior
//!    cubic-Bezier synteny ribbons.
//! 6. **Logicle Biexponential Transform & Cytometry Gates**
//!    ([`logicle_forward`], [`logicle_inverse`], [`point_in_polygon`],
//!    [`apply_cytometry_gate`]) -- Parks/Moore/Roederer biexponential logicle
//!    scale with safeguarded Newton inversion ($< 10^{-9}$), exact ray-casting
//!    point-in-polygon gating, polygon gate overlays, and automatic `% gated`
//!    centroid annotations.

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign,
    TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::PI;

mod circos;
mod cytometry;
mod oncology;
mod ramachandran;

pub use circos::*;
pub use cytometry::*;
pub use oncology::*;
pub use ramachandran::*;

// ===========================================================================
// Shared helpers
// ===========================================================================

#[inline]
const fn rgb_u8(r: u8, g: u8, b: u8) -> Color {
    Color::rgb(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0)
}

#[inline]
fn theme_pick(theme: &Theme, dark: Color, light: Color) -> Color {
    if is_dark_theme(theme) { dark } else { light }
}

#[inline]
fn theme_text_color(theme: &Theme) -> Color {
    theme_pick(
        theme,
        Color::from_srgb_u8(0xe6, 0xed, 0xf3),
        Color::from_srgb_u8(0x22, 0x25, 0x2a),
    )
}

#[inline]
fn theme_muted_color(theme: &Theme) -> Color {
    theme_pick(
        theme,
        Color::from_srgb_u8(0x9b, 0xa7, 0xb4),
        Color::from_srgb_u8(0x5b, 0x64, 0x70),
    )
}

#[inline]
pub(super) fn bio_validate_pos(ctx: &str, name: &str, val: f64) -> Result<(), CoreError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{ctx}: {name} must be finite and > 0, got {val}"
        )));
    }
    Ok(())
}

#[inline]
fn validate_unit_open_lo(name: &str, val: f64) -> Result<(), CoreError> {
    if !val.is_finite() || val <= 0.0 || val > 1.0 {
        return Err(CoreError::InvalidSpec(format!(
            "{name} must be finite and in (0, 1], got {val}"
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn bio_clean_pos(val: f64, default: f64) -> f64 {
    if val.is_finite() && val > 0.0 {
        val
    } else {
        default
    }
}

#[inline]
pub(super) fn bio_clean_nonneg(val: f64, default: f64) -> f64 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        default
    }
}

#[inline]
pub(super) fn bio_no_spines() -> SpineVisibility {
    SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    }
}

#[inline]
fn radial_align(cos_theta: f64) -> TextAlign {
    if cos_theta > 0.25 {
        TextAlign::Left
    } else if cos_theta < -0.25 {
        TextAlign::Right
    } else {
        TextAlign::Center
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bio_push_text(
    ax: &mut AxesSpec,
    text: String,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    align: TextAlign,
    valign: TextVAlign,
    font_weight: FontWeight,
    rotation_deg: f64,
) {
    ax.annotations.push(AnnotationSpec {
        text,
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align,
        valign,
        font_weight,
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

fn push_polygon(
    ax: &mut AxesSpec,
    points: Vec<[f64; 2]>,
    facecolor: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    ax.patches.push(PatchSpec::Polygon {
        points,
        facecolor,
        edgecolor,
        edgewidth,
        alpha,
        hatch: HatchPattern::None,
        zorder: None,
        exclude_from_bounds: false,
    });
}

fn push_rect(ax: &mut AxesSpec, x: f64, y: f64, width: f64, height: f64, facecolor: Color) {
    ax.patches.push(PatchSpec::Rect {
        x,
        y,
        width,
        height,
        facecolor,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: None,
    });
}

pub(super) fn bio_push_hline(
    ax: &mut AxesSpec,
    y: f64,
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    zorder: i32,
) {
    ax.patches.push(PatchSpec::HLine {
        y,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color,
        linewidth,
        linestyle,
        alpha,
        label: None,
        zorder: Some(zorder),
        dash_pattern: None,
        dash_offset: None,
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bio_push_line(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    label: Option<String>,
    step: StepMode,
    zorder: i32,
) {
    ax.series.push(SeriesSpec::Line {
        x,
        y,
        label,
        color,
        linewidth,
        linestyle,
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        alpha,
        step,
        zorder,
        bounds_override: None,
        exclude_from_bounds: false,
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bio_push_scatter(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    size: f64,
    color: Color,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    label: Option<String>,
    zorder: i32,
) {
    let n = x.len();
    ax.series.push(SeriesSpec::Scatter {
        x,
        y,
        sizes: vec![size; n],
        color,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker,
        edgecolor,
        edgewidth,
        alpha,
        label,
        zorder,
        source_len: None,
        source_indices: None,
    });
}

#[allow(clippy::too_many_arguments)]
fn push_bar(
    ax: &mut AxesSpec,
    positions: Vec<f64>,
    heights: Vec<f64>,
    bottoms: Option<Vec<f64>>,
    width: f64,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    label: Option<String>,
    zorder: i32,
) {
    ax.series.push(SeriesSpec::Bar {
        positions,
        heights,
        bottoms,
        width,
        horizontal,
        color,
        edgecolor,
        edgewidth,
        alpha,
        label,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder,
    });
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

fn cubic_bezier_points(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    steps: usize,
) -> Vec<[f64; 2]> {
    let n = steps.max(4);
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let t = (i as f64) / ((n - 1) as f64);
        let u = 1.0 - t;
        let u2 = u * u;
        let u3 = u2 * u;
        let t2 = t * t;
        let t3 = t2 * t;
        let x = u3 * p0[0] + 3.0 * u2 * t * p1[0] + 3.0 * u * t2 * p2[0] + t3 * p3[0];
        let y = u3 * p0[1] + 3.0 * u2 * t * p1[1] + 3.0 * u * t2 * p2[1] + t3 * p3[1];
        pts.push([x, y]);
    }
    pts
}

fn nice_tick_step(span: f64, target_ticks: usize) -> f64 {
    if !span.is_finite() || span <= 0.0 {
        return 1.0;
    }
    let target = target_ticks.max(2) as f64;
    let raw = span / target;
    let mag = 10.0_f64.powf(raw.log10().floor());
    let norm = raw / mag;
    let step = if norm <= 1.5 {
        1.0
    } else if norm <= 3.0 {
        2.0
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    step * mag
}

fn format_genomic_tick(v: f64) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    let abs = v.abs();
    for &(scale, unit) in &[(1e9, "Gb"), (1e6, "Mb"), (1e3, "kb")] {
        if abs >= scale {
            let s = format!("{:.1}", v / scale);
            return format!("{}{unit}", s.trim_end_matches(".0"));
        }
    }
    if (v - v.round()).abs() < 1e-6 {
        format!("{:.0}", v.round())
    } else {
        format!("{v:.1}")
    }
}

/// Emit a zero-geometry proxy bar series so `PatchSpec::Rect` layers appear in
/// the automatic legend across all backends.
fn push_patch_legend_proxy(
    ax: &mut AxesSpec,
    label: String,
    color: Color,
    edgecolor: Option<Color>,
    alpha: f32,
    zorder: i32,
) {
    push_bar(
        ax,
        Vec::new(),
        Vec::new(),
        None,
        0.8,
        false,
        color,
        edgecolor,
        0.5,
        alpha,
        Some(label),
        zorder,
    );
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests;
