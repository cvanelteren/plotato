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
// 1. Waterfall Plot (Clinical RECIST Tumor Response)
// ===========================================================================

/// RECIST 1.1 best overall tumor response category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RecistResponse {
    /// Complete Response (CR): target lesion disappearance (`<= -100%`).
    CompleteResponse,
    /// Partial Response (PR): at least `30%` decrease (`<= -30%`).
    PartialResponse,
    /// Stable Disease (SD): between `-30%` and `+20%`.
    StableDisease,
    /// Progressive Disease (PD): at least `20%` increase (`>= +20%`).
    ProgressiveDisease,
}

impl RecistResponse {
    /// All four categories in canonical clinical legend order (CR, PR, SD, PD).
    pub const ALL: [Self; 4] = [
        Self::CompleteResponse,
        Self::PartialResponse,
        Self::StableDisease,
        Self::ProgressiveDisease,
    ];

    /// Classify a percent tumor size change using standard RECIST 1.1 cutoffs
    /// (`pd_threshold` defaults to `+20.0`, `pr_threshold` defaults to `-30.0`).
    pub fn from_change_pct(change_pct: f64, pd_threshold: f64, pr_threshold: f64) -> Self {
        if change_pct <= -99.999 {
            Self::CompleteResponse
        } else if change_pct <= pr_threshold {
            Self::PartialResponse
        } else if change_pct >= pd_threshold {
            Self::ProgressiveDisease
        } else {
            Self::StableDisease
        }
    }

    /// Parse a RECIST category from a short code or full name.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "cr" | "complete" | "complete response" | "complete_response" => {
                Ok(Self::CompleteResponse)
            }
            "pr" | "partial" | "partial response" | "partial_response" => Ok(Self::PartialResponse),
            "sd" | "stable" | "stable disease" | "stable_disease" => Ok(Self::StableDisease),
            "pd"
            | "progressive"
            | "progression"
            | "progressive disease"
            | "progressive_disease" => Ok(Self::ProgressiveDisease),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid RECIST response {other:?}; expected 'CR', 'PR', 'SD', or 'PD'"
            ))),
        }
    }

    /// Short two-letter clinical abbreviation (`CR`, `PR`, `SD`, `PD`).
    pub const fn short_code(self) -> &'static str {
        match self {
            Self::CompleteResponse => "CR",
            Self::PartialResponse => "PR",
            Self::StableDisease => "SD",
            Self::ProgressiveDisease => "PD",
        }
    }

    /// Full legend label.
    pub const fn legend_label(self) -> &'static str {
        match self {
            Self::CompleteResponse => "Complete response (CR)",
            Self::PartialResponse => "Partial response (PR)",
            Self::StableDisease => "Stable disease (SD)",
            Self::ProgressiveDisease => "Progressive disease (PD)",
        }
    }

    /// Default colorblind-friendly clinical oncology palette color.
    pub const fn default_color(self) -> Color {
        match self {
            Self::CompleteResponse => rgb_u8(0x1b, 0x6c, 0xa8),
            Self::PartialResponse => rgb_u8(0x2a, 0x9d, 0x8f),
            Self::StableDisease => rgb_u8(0xe6, 0x9f, 0x00),
            Self::ProgressiveDisease => rgb_u8(0xd6, 0x45, 0x41),
        }
    }
}

/// Single patient observation for [`apply_waterfall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterfallEntry {
    /// Patient identifier.
    pub patient_id: String,
    /// Best percentage change in target lesion sum from baseline (e.g. `-45.0` or `+32.0`).
    pub change_pct: f64,
    /// Optional explicit RECIST category; inferred automatically from `change_pct` when `None`.
    pub response: Option<RecistResponse>,
}

impl WaterfallEntry {
    /// Create a patient waterfall entry with automatic RECIST classification.
    pub fn new(patient_id: impl Into<String>, change_pct: f64) -> Self {
        Self {
            patient_id: patient_id.into(),
            change_pct,
            response: None,
        }
    }

    /// Override the RECIST response category explicitly (e.g. PD due to new lesions).
    pub fn with_response(mut self, response: RecistResponse) -> Self {
        self.response = Some(response);
        self
    }
}

/// Configuration for [`apply_waterfall`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterfallConfig {
    /// Sort bars descending from largest growth (`+`) on left to deepest shrinkage (`-`) on right (default `true`).
    pub sort_descending: bool,
    /// Bar width in category units in `(0, 1]` (default `0.78`).
    pub bar_width: f64,
    /// Bar fill opacity (default `0.92`).
    pub alpha: f32,
    /// Optional bar edge color (`None` uses theme-aware subtle contrast).
    pub edgecolor: Option<Color>,
    /// Bar outline stroke width in pt (default `0.45`).
    pub edgewidth: f64,
    /// RECIST progressive disease threshold in `%` (default `+20.0`).
    pub pd_threshold: f64,
    /// RECIST partial response threshold in `%` (default `-30.0`).
    pub pr_threshold: f64,
    /// Draw dashed RECIST threshold reference lines at `pd_threshold` and `pr_threshold` (default `true`).
    pub show_thresholds: bool,
    /// Draw solid zero-change baseline at `0%` (default `true`).
    pub show_zero_line: bool,
    /// Annotate `+20% (PD)` and `-30% (PR)` on the right edge (default `true`).
    pub show_threshold_labels: bool,
    /// Display patient ID tick labels along the x-axis (`None` auto-enables when `<= 30` patients).
    pub show_patient_labels: Option<bool>,
    /// Attach legend labels to each present response category (default `true`).
    pub show_legend: bool,
    /// Optional display clamp `(min_pct, max_pct)` for extreme growth outliers.
    pub clamp_pct: Option<(f64, f64)>,
    /// Optional color override for CR bars.
    pub cr_color: Option<Color>,
    /// Optional color override for PR bars.
    pub pr_color: Option<Color>,
    /// Optional color override for SD bars.
    pub sd_color: Option<Color>,
    /// Optional color override for PD bars.
    pub pd_color: Option<Color>,
    /// Base z-order for waterfall bars (default `4`).
    pub zorder: Option<i32>,
}

impl Default for WaterfallConfig {
    fn default() -> Self {
        Self {
            sort_descending: true,
            bar_width: 0.78,
            alpha: 0.92,
            edgecolor: None,
            edgewidth: 0.45,
            pd_threshold: 20.0,
            pr_threshold: -30.0,
            show_thresholds: true,
            show_zero_line: true,
            show_threshold_labels: true,
            show_patient_labels: None,
            show_legend: true,
            clamp_pct: None,
            cr_color: None,
            pr_color: None,
            sd_color: None,
            pd_color: None,
            zorder: None,
        }
    }
}

impl WaterfallConfig {
    fn color_for(&self, resp: RecistResponse) -> Color {
        let ov = match resp {
            RecistResponse::CompleteResponse => self.cr_color,
            RecistResponse::PartialResponse => self.pr_color,
            RecistResponse::StableDisease => self.sd_color,
            RecistResponse::ProgressiveDisease => self.pd_color,
        };
        ov.unwrap_or_else(|| resp.default_color())
    }
}

/// Summary layout returned by [`apply_waterfall`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WaterfallLayout {
    /// Original entry indices in left-to-right plotted order.
    pub sorted_indices: Vec<usize>,
    /// Count of Complete Response patients.
    pub cr_count: usize,
    /// Count of Partial Response patients.
    pub pr_count: usize,
    /// Count of Stable Disease patients.
    pub sd_count: usize,
    /// Count of Progressive Disease patients.
    pub pd_count: usize,
    /// Objective Response Rate `(CR + PR) / N * 100`.
    pub orr_pct: f64,
    /// Disease Control Rate `(CR + PR + SD) / N * 100`.
    pub dcr_pct: f64,
}

/// Emit a clinical RECIST waterfall plot into `ax`.
pub fn apply_waterfall(
    ax: &mut AxesSpec,
    entries: &[WaterfallEntry],
    cfg: &WaterfallConfig,
    theme: &Theme,
) -> Result<WaterfallLayout, CoreError> {
    validate_unit_open_lo("waterfall bar_width", cfg.bar_width)?;
    if !cfg.pd_threshold.is_finite() || !cfg.pr_threshold.is_finite() {
        return Err(CoreError::InvalidSpec(
            "waterfall RECIST thresholds must be finite".to_string(),
        ));
    }

    let mut valid: Vec<(usize, f64, RecistResponse)> = entries
        .iter()
        .enumerate()
        .filter_map(|(idx, e)| {
            if !e.change_pct.is_finite() {
                return None;
            }
            let resp = e.response.unwrap_or_else(|| {
                RecistResponse::from_change_pct(e.change_pct, cfg.pd_threshold, cfg.pr_threshold)
            });
            let val = if let Some((lo, hi)) = cfg.clamp_pct
                && lo.is_finite()
                && hi.is_finite()
                && lo < hi
            {
                e.change_pct.clamp(lo, hi)
            } else {
                e.change_pct
            };
            Some((idx, val, resp))
        })
        .collect();

    if valid.is_empty() {
        return Ok(WaterfallLayout::default());
    }

    valid.sort_by(|a, b| {
        let ord = if cfg.sort_descending {
            b.1.total_cmp(&a.1)
        } else {
            a.1.total_cmp(&b.1)
        };
        ord.then_with(|| a.0.cmp(&b.0))
    });

    let n = valid.len();
    let z = cfg.zorder.unwrap_or(4);
    let edge_col = cfg.edgecolor.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::rgba(0.95, 0.97, 1.0, 0.35),
            Color::rgba(0.15, 0.18, 0.22, 0.45),
        )
    });

    let mut layout = WaterfallLayout {
        sorted_indices: valid.iter().map(|&(i, _, _)| i).collect(),
        ..WaterfallLayout::default()
    };

    let mut min_y = cfg.pr_threshold.min(-35.0);
    let mut max_y = cfg.pd_threshold.max(25.0);

    for resp in RecistResponse::ALL {
        let mut positions = Vec::new();
        let mut heights = Vec::new();
        for (slot, &(_, val, r)) in valid.iter().enumerate() {
            if r == resp {
                positions.push(slot as f64);
                heights.push(val);
                min_y = min_y.min(val);
                max_y = max_y.max(val);
            }
        }
        let count = positions.len();
        match resp {
            RecistResponse::CompleteResponse => layout.cr_count = count,
            RecistResponse::PartialResponse => layout.pr_count = count,
            RecistResponse::StableDisease => layout.sd_count = count,
            RecistResponse::ProgressiveDisease => layout.pd_count = count,
        }
        if count > 0 {
            push_bar(
                ax,
                positions,
                heights,
                None,
                cfg.bar_width,
                false,
                cfg.color_for(resp),
                Some(edge_col),
                cfg.edgewidth.max(0.0),
                cfg.alpha.clamp(0.0, 1.0),
                cfg.show_legend.then(|| resp.legend_label().to_string()),
                z,
            );
        }
    }

    let nf = n as f64;
    layout.orr_pct = 100.0 * ((layout.cr_count + layout.pr_count) as f64) / nf;
    layout.dcr_pct = 100.0 * ((layout.cr_count + layout.pr_count + layout.sd_count) as f64) / nf;

    let text_col = theme_text_color(theme);

    if cfg.show_zero_line {
        bio_push_hline(
            ax,
            0.0,
            text_col.with_alpha(0.65),
            0.9,
            LineStyle::Solid,
            0.8,
            z + 2,
        );
    }

    if cfg.show_thresholds {
        let pd_col = cfg.color_for(RecistResponse::ProgressiveDisease);
        let pr_col = cfg.color_for(RecistResponse::PartialResponse);

        bio_push_hline(
            ax,
            cfg.pd_threshold,
            pd_col,
            1.1,
            LineStyle::Dashed,
            0.85,
            z + 3,
        );
        bio_push_hline(
            ax,
            cfg.pr_threshold,
            pr_col,
            1.1,
            LineStyle::Dashed,
            0.85,
            z + 3,
        );

        if cfg.show_threshold_labels {
            let dy = 0.025 * (max_y - min_y).abs().max(20.0);
            let x_anchor = nf - 0.55;
            let pd_sign = if cfg.pd_threshold > 0.0 { "+" } else { "" };
            bio_push_text(
                ax,
                format!("{pd_sign}{:.0}% (PD)", cfg.pd_threshold),
                x_anchor,
                cfg.pd_threshold + dy,
                pd_col,
                7.8,
                TextAlign::Right,
                TextVAlign::Bottom,
                FontWeight::Medium,
                0.0,
            );
            bio_push_text(
                ax,
                format!("{:.0}% (PR)", cfg.pr_threshold),
                x_anchor,
                cfg.pr_threshold - dy,
                pr_col,
                7.8,
                TextAlign::Right,
                TextVAlign::Top,
                FontWeight::Medium,
                0.0,
            );
        }
    }

    // Configure clean axes framing.
    ax.config.xlim.get_or_insert((-0.65, nf - 0.35));
    ax.config.ylim.get_or_insert_with(|| {
        let y_pad = ((max_y - min_y).abs() * 0.10).max(8.0);
        let lo = (min_y - y_pad).min(-100.0_f64.max(min_y - y_pad));
        (lo, max_y + y_pad)
    });

    if cfg.show_patient_labels.unwrap_or(n <= 30) {
        ax.config.xticks = Some((0..n).map(|i| i as f64).collect());
        ax.config.xticklabels = Some(
            valid
                .iter()
                .map(|&(idx, _, _)| entries[idx].patient_id.clone())
                .collect(),
        );
        if n > 10 && ax.config.tick_rotation_x == 0.0 {
            ax.config.tick_rotation_x = 45.0;
        }
    } else {
        ax.config.xticks = Some(Vec::new());
    }

    ax.config
        .xlabel
        .get_or_insert_with(|| "Patients".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| r"Best tumor change ($\Delta$, %)".to_string());
    ax.config.grid_x.get_or_insert(false);
    ax.config.grid_y.get_or_insert(true);

    Ok(layout)
}

// ===========================================================================
// 2. Swimmer Plot (Horizontal Clinical Timelines & Milestones)
// ===========================================================================

/// Milestone event type placed along a patient's treatment bar in [`apply_swimmer`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SwimmerEventKind {
    /// Initial objective response onset.
    ResponseOnset,
    /// Complete response achievement.
    CompleteResponse,
    /// Partial response achievement.
    PartialResponse,
    /// Documented disease progression.
    Progression,
    /// Treatment discontinuation or end of therapy.
    TreatmentEnd,
    /// Notable adverse event.
    AdverseEvent,
    /// Custom named clinical milestone.
    Custom(String),
}

impl SwimmerEventKind {
    /// Parse a milestone kind from a descriptive string.
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "response" | "response_onset" | "response onset" | "onset" => Self::ResponseOnset,
            "cr" | "complete_response" | "complete response" => Self::CompleteResponse,
            "pr" | "partial_response" | "partial response" => Self::PartialResponse,
            "pd" | "progression" | "progressive_disease" | "relapse" => Self::Progression,
            "end" | "treatment_end" | "treatment end" | "off_treatment" | "discontinued" => {
                Self::TreatmentEnd
            }
            "ae" | "adverse" | "adverse_event" | "adverse event" | "toxicity" => Self::AdverseEvent,
            _ => Self::Custom(name.trim().to_string()),
        }
    }

    fn legend_label(&self) -> String {
        match self {
            Self::ResponseOnset => "Response onset".to_string(),
            Self::CompleteResponse => "Complete response (CR)".to_string(),
            Self::PartialResponse => "Partial response (PR)".to_string(),
            Self::Progression => "Disease progression".to_string(),
            Self::TreatmentEnd => "Treatment end".to_string(),
            Self::AdverseEvent => "Adverse event".to_string(),
            Self::Custom(s) => s.clone(),
        }
    }

    fn default_style(&self) -> (MarkerShape, Color) {
        match self {
            Self::ResponseOnset => (
                MarkerShape::TriangleUp,
                Color::from_srgb_u8(0x1b, 0x9e, 0x77),
            ),
            Self::CompleteResponse => (MarkerShape::Star, Color::from_srgb_u8(0x1b, 0x6c, 0xa8)),
            Self::PartialResponse => (MarkerShape::Circle, Color::from_srgb_u8(0x2a, 0x9d, 0x8f)),
            Self::Progression => (MarkerShape::Cross, Color::from_srgb_u8(0xd6, 0x27, 0x28)),
            Self::TreatmentEnd => (MarkerShape::Square, Color::from_srgb_u8(0x37, 0x41, 0x51)),
            Self::AdverseEvent => (MarkerShape::Diamond, Color::from_srgb_u8(0xe6, 0x7e, 0x22)),
            Self::Custom(_) => (MarkerShape::Hexagon, Color::from_srgb_u8(0x75, 0x70, 0xb3)),
        }
    }
}

/// Single milestone event on a patient's swimmer lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwimmerEvent {
    /// Time of the event along the horizontal timeline axis.
    pub time: f64,
    /// Milestone classification.
    pub kind: SwimmerEventKind,
    /// Optional short callout text above the marker.
    pub label: Option<String>,
}

impl SwimmerEvent {
    /// Construct a milestone event at `time`.
    pub fn new(time: f64, kind: SwimmerEventKind) -> Self {
        Self {
            time,
            kind,
            label: None,
        }
    }
}

/// Single patient timeline entry for [`apply_swimmer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwimmerPatient {
    /// Patient identifier displayed on the y-axis.
    pub patient_id: String,
    /// Treatment start time (default `0.0`).
    pub start_time: f64,
    /// Total bar duration (`>= 0.0`).
    pub duration: f64,
    /// Cohort / arm name used for bar coloring and legend grouping.
    pub cohort: String,
    /// Whether the patient remains on therapy (renders a directional arrow at bar tip).
    pub ongoing: bool,
    /// Clinical milestone events along this patient's timeline.
    pub events: Vec<SwimmerEvent>,
}

impl SwimmerPatient {
    /// Create a patient timeline starting at `t = 0`.
    pub fn new(patient_id: impl Into<String>, duration: f64) -> Self {
        Self {
            patient_id: patient_id.into(),
            start_time: 0.0,
            duration,
            cohort: "Cohort".to_string(),
            ongoing: false,
            events: Vec::new(),
        }
    }

    /// Assign a treatment cohort or arm name.
    pub fn with_cohort(mut self, cohort: impl Into<String>) -> Self {
        self.cohort = cohort.into();
        self
    }

    /// Set a non-zero start time.
    pub fn with_start_time(mut self, start_time: f64) -> Self {
        self.start_time = start_time;
        self
    }

    /// Mark whether treatment is ongoing (draws a right-pointing arrow at the bar tip).
    pub fn with_ongoing(mut self, ongoing: bool) -> Self {
        self.ongoing = ongoing;
        self
    }

    /// Append a milestone event to this patient's timeline.
    pub fn with_event(mut self, time: f64, kind: SwimmerEventKind) -> Self {
        self.events.push(SwimmerEvent::new(time, kind));
        self
    }
}

/// Configuration for [`apply_swimmer`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwimmerConfig {
    /// Sort patients by duration so the longest timeline sits at the top (default `true`).
    pub sort_by_duration: bool,
    /// Horizontal bar thickness in lane units in `(0, 1]` (default `0.68`).
    pub bar_height: f64,
    /// Bar fill opacity (default `0.86`).
    pub alpha: f32,
    /// Bar border width in pt (default `0.45`).
    pub edgewidth: f64,
    /// Milestone marker area in pt^2 (default `46.0`).
    pub marker_size: f64,
    /// Ongoing arrow extension as a fraction of maximum end time (default `0.055`).
    pub arrow_length_frac: f64,
    /// Ongoing arrow head length in pt (default `6.8`).
    pub arrow_head_length: f64,
    /// Ongoing arrow head width in pt (default `5.2`).
    pub arrow_head_width: f64,
    /// Optional explicit cohort color palette (`None` uses the axes/theme cycle).
    pub cohort_colors: Option<Vec<Color>>,
    /// Display patient IDs as y-axis tick labels (default `true`).
    pub show_patient_labels: bool,
    /// Attach legend entries for cohorts and present event kinds (default `true`).
    pub show_legend: bool,
    /// Time unit string used in default x-axis label (default `"months"`).
    pub time_unit: String,
    /// Base z-order for timeline bars (default `3`).
    pub zorder: Option<i32>,
}

impl Default for SwimmerConfig {
    fn default() -> Self {
        Self {
            sort_by_duration: true,
            bar_height: 0.68,
            alpha: 0.86,
            edgewidth: 0.45,
            marker_size: 46.0,
            arrow_length_frac: 0.055,
            arrow_head_length: 6.8,
            arrow_head_width: 5.2,
            cohort_colors: None,
            show_patient_labels: true,
            show_legend: true,
            time_unit: "months".to_string(),
            zorder: None,
        }
    }
}

/// Summary layout returned by [`apply_swimmer`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SwimmerLayout {
    /// Original patient indices ordered bottom (`y = 0`) to top (`y = n - 1`).
    pub sorted_indices: Vec<usize>,
    /// Distinct cohorts in appearance order.
    pub cohorts: Vec<String>,
    /// Count of ongoing patients rendered with continuation arrows.
    pub ongoing_count: usize,
    /// Maximum timeline end value across valid patients.
    pub max_end_time: f64,
}

/// Emit a clinical swimmer plot into `ax`.
pub fn apply_swimmer(
    ax: &mut AxesSpec,
    patients: &[SwimmerPatient],
    cfg: &SwimmerConfig,
    theme: &Theme,
) -> Result<SwimmerLayout, CoreError> {
    validate_unit_open_lo("swimmer bar_height", cfg.bar_height)?;
    bio_validate_pos("swimmer", "marker_size", cfg.marker_size)?;

    let mut valid: Vec<usize> = patients
        .iter()
        .enumerate()
        .filter_map(|(idx, p)| {
            if p.duration.is_finite() && p.duration >= 0.0 && p.start_time.is_finite() {
                Some(idx)
            } else {
                None
            }
        })
        .collect();

    if valid.is_empty() {
        return Ok(SwimmerLayout::default());
    }

    if cfg.sort_by_duration {
        // Ascending y so the longest duration sits at the top lane (y = n - 1).
        valid.sort_by(|&a, &b| {
            patients[a]
                .duration
                .total_cmp(&patients[b].duration)
                .then_with(|| a.cmp(&b))
        });
    }

    // Collect distinct cohorts in deterministic first-seen order.
    fn cohort_of(p: &SwimmerPatient) -> &str {
        if p.cohort.trim().is_empty() {
            "Cohort"
        } else {
            p.cohort.as_str()
        }
    }
    let mut cohorts: Vec<String> = Vec::new();
    for &idx in &valid {
        let cname = cohort_of(&patients[idx]);
        if !cohorts.iter().any(|c| c == cname) {
            cohorts.push(cname.to_string());
        }
    }

    let z = cfg.zorder.unwrap_or(3);
    let text_col = theme_text_color(theme);
    let edge_col = theme_pick(
        theme,
        Color::rgba(0.95, 0.97, 1.0, 0.30),
        Color::rgba(0.15, 0.18, 0.22, 0.35),
    );

    let (min_start, max_end) =
        valid
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &idx| {
                let p = &patients[idx];
                (lo.min(p.start_time), hi.max(p.start_time + p.duration))
            });
    let span = (max_end - min_start).max(1.0);
    let arrow_dx = (cfg.arrow_length_frac.clamp(0.01, 0.25)) * span;

    // Emit one horizontal Bar series per cohort for clean grouped legends.
    for (c_idx, cohort_name) in cohorts.iter().enumerate() {
        let (mut positions, mut durations, mut bottoms) = (Vec::new(), Vec::new(), Vec::new());
        for (lane, &p_idx) in valid.iter().enumerate() {
            let p = &patients[p_idx];
            if cohort_of(p) == cohort_name.as_str() {
                positions.push(lane as f64);
                durations.push(p.duration);
                bottoms.push(p.start_time);
            }
        }
        if !positions.is_empty() {
            let col = resolve_palette_color(cfg.cohort_colors.as_deref(), ax, theme, c_idx);
            push_bar(
                ax,
                positions,
                durations,
                Some(bottoms),
                cfg.bar_height,
                true,
                col,
                Some(edge_col),
                cfg.edgewidth.max(0.0),
                cfg.alpha.clamp(0.0, 1.0),
                cfg.show_legend.then(|| cohort_name.clone()),
                z,
            );
        }
    }

    // Ongoing continuation arrows and milestone event aggregation.
    let mut ongoing_count = 0_usize;
    let mut events_by_kind: BTreeMap<SwimmerEventKind, (Vec<f64>, Vec<f64>)> = BTreeMap::new();

    for (lane, &p_idx) in valid.iter().enumerate() {
        let p = &patients[p_idx];
        let y = lane as f64;
        if p.ongoing {
            ongoing_count += 1;
            let bar_end = p.start_time + p.duration;
            ax.patches.push(PatchSpec::Arrow {
                x: bar_end + arrow_dx,
                y,
                xytext: [bar_end, y],
                text: None,
                color: text_col,
                linewidth: 1.35,
                head_length: cfg.arrow_head_length.max(2.0),
                head_width: cfg.arrow_head_width.max(2.0),
                font_size: None,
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
        }

        for ev in &p.events {
            if !ev.time.is_finite() {
                continue;
            }
            let entry = events_by_kind.entry(ev.kind.clone()).or_default();
            entry.0.push(ev.time);
            entry.1.push(y);

            if let Some(ref lbl) = ev.label
                && !lbl.trim().is_empty()
            {
                bio_push_text(
                    ax,
                    lbl.clone(),
                    ev.time,
                    y + 0.36 * cfg.bar_height,
                    text_col,
                    7.2,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                    FontWeight::Normal,
                    0.0,
                );
            }
        }
    }

    // Emit milestone event markers above bars with deduplicated legend labels.
    let marker_edge = theme_pick(theme, Color::from_srgb_u8(0x12, 0x15, 0x1a), Color::WHITE);
    for (kind, (ex, ey)) in events_by_kind {
        let (shape, color) = kind.default_style();
        bio_push_scatter(
            ax,
            ex,
            ey,
            cfg.marker_size,
            color,
            shape,
            Some(marker_edge),
            0.9,
            1.0,
            cfg.show_legend.then(|| kind.legend_label()),
            z + 5,
        );
    }

    let n = valid.len();
    ax.config.xlim.get_or_insert_with(|| {
        let right_pad = if ongoing_count > 0 {
            arrow_dx * 2.1
        } else {
            0.06 * span
        };
        let left_pad = if min_start >= 0.0 { 0.0 } else { 0.04 * span };
        (min_start - left_pad, max_end + right_pad)
    });
    ax.config.ylim.get_or_insert((-0.65, (n as f64) - 0.35));
    if cfg.show_patient_labels {
        ax.config.yticks = Some((0..n).map(|i| i as f64).collect());
        ax.config.yticklabels = Some(
            valid
                .iter()
                .map(|&idx| patients[idx].patient_id.clone())
                .collect(),
        );
    }
    ax.config.xlabel.get_or_insert_with(|| {
        let unit = cfg.time_unit.trim();
        if unit.is_empty() {
            r"Treatment duration ($t$)".to_string()
        } else {
            format!(r"Treatment duration ($t$, {unit})")
        }
    });
    ax.config
        .ylabel
        .get_or_insert_with(|| "Patient".to_string());
    ax.config.grid_x.get_or_insert(true);
    ax.config.grid_y.get_or_insert(false);

    Ok(SwimmerLayout {
        sorted_indices: valid,
        cohorts,
        ongoing_count,
        max_end_time: max_end,
    })
}

// ===========================================================================
// 3. OncoPrint / Comut Matrix
// ===========================================================================

/// Genomic alteration category rendered in [`apply_oncoprint`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AlterationKind {
    /// Copy-number amplification (full-height crimson rectangle).
    Amplification,
    /// Copy-number deep deletion (full-height royal-blue rectangle).
    DeepDeletion,
    /// Truncating / nonsense / frameshift mutation (mid-height charcoal bar).
    Truncating,
    /// Missense point mutation (mid-height green bar).
    Missense,
    /// Splice-site alteration (mid-height orange bar).
    Splice,
    /// In-frame insertion or deletion (mid-height sienna bar).
    Inframe,
    /// Structural gene fusion (mid-height purple bar).
    Fusion,
    /// Promoter / regulatory alteration (mid-height teal bar).
    Promoter,
}

impl AlterationKind {
    /// Canonical legend display order.
    pub const ALL: [Self; 8] = [
        Self::Amplification,
        Self::DeepDeletion,
        Self::Truncating,
        Self::Missense,
        Self::Splice,
        Self::Inframe,
        Self::Fusion,
        Self::Promoter,
    ];

    /// Parse an alteration kind from a string name or cBioPortal abbreviation.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "amp" | "amplification" | "cna_amp" | "gain" => Ok(Self::Amplification),
            "del" | "homdel" | "deep_deletion" | "deep deletion" | "cna_del" | "deletion" => {
                Ok(Self::DeepDeletion)
            }
            "trunc" | "truncating" | "nonsense" | "frameshift" | "lof" => Ok(Self::Truncating),
            "missense" | "snv" | "mut" | "mutation" => Ok(Self::Missense),
            "splice" | "splice_site" | "splice site" => Ok(Self::Splice),
            "inframe" | "indel" | "in_frame" => Ok(Self::Inframe),
            "fusion" | "sv" | "structural" => Ok(Self::Fusion),
            "promoter" | "regulatory" => Ok(Self::Promoter),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid OncoPrint alteration kind {other:?}"
            ))),
        }
    }

    /// Returns `true` for copy-number alterations drawn as full-height cell fills.
    pub const fn is_cna(self) -> bool {
        matches!(self, Self::Amplification | Self::DeepDeletion)
    }

    /// Priority rank (higher sorts earlier within the same gene block).
    pub const fn priority(self) -> u8 {
        match self {
            Self::Amplification => 8,
            Self::DeepDeletion => 7,
            Self::Truncating => 6,
            Self::Missense => 5,
            Self::Splice => 4,
            Self::Inframe => 3,
            Self::Fusion => 2,
            Self::Promoter => 1,
        }
    }

    /// Human-readable legend label.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Amplification => "Amplification",
            Self::DeepDeletion => "Deep deletion",
            Self::Truncating => "Truncating mutation",
            Self::Missense => "Missense mutation",
            Self::Splice => "Splice mutation",
            Self::Inframe => "In-frame indel",
            Self::Fusion => "Fusion",
            Self::Promoter => "Promoter mutation",
        }
    }

    /// Standard cBioPortal-inspired alteration color.
    pub const fn default_color(self) -> Color {
        match self {
            Self::Amplification => rgb_u8(0xd6, 0x27, 0x28),
            Self::DeepDeletion => rgb_u8(0x1f, 0x77, 0xb4),
            Self::Truncating => rgb_u8(0x26, 0x26, 0x2a),
            Self::Missense => rgb_u8(0x2c, 0xa0, 0x2c),
            Self::Splice => rgb_u8(0xff, 0x7f, 0x0e),
            Self::Inframe => rgb_u8(0x8c, 0x56, 0x4b),
            Self::Fusion => rgb_u8(0x94, 0x67, 0xbd),
            Self::Promoter => rgb_u8(0x17, 0xbe, 0xcf),
        }
    }
}

/// Configuration for [`apply_oncoprint`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OncoPrintConfig {
    /// Sort gene rows descending by alteration frequency (default `true`).
    pub sort_genes_by_freq: bool,
    /// Sort sample columns by memoSort mutual exclusivity (default `true`).
    pub sort_samples_memo: bool,
    /// Horizontal gap between sample tiles in cell units in `[0, 0.5)` (default `0.14`).
    pub col_gap: f64,
    /// Vertical gap between gene rows in cell units in `[0, 0.5)` (default `0.18`).
    pub row_gap: f64,
    /// Height of mid-height SNV/splice/fusion bars as a fraction of tile height (default `0.42`).
    pub mutation_height_frac: f64,
    /// Optional background tile color (`None` uses theme-aware soft grey).
    pub background_color: Option<Color>,
    /// Show right-side per-gene alteration frequency percentage labels (default `true`).
    pub show_frequency_labels: bool,
    /// Font size in pt for frequency labels (default `8.2`).
    pub frequency_fontsize: f64,
    /// Show sample labels along the x-axis (default `false`).
    pub show_sample_labels: bool,
    /// Emit deduplicated legend entries for present alteration kinds (default `true`).
    pub show_legend: bool,
    /// Optional custom color overrides per alteration kind.
    pub custom_colors: BTreeMap<AlterationKind, Color>,
}

impl Default for OncoPrintConfig {
    fn default() -> Self {
        Self {
            sort_genes_by_freq: true,
            sort_samples_memo: true,
            col_gap: 0.14,
            row_gap: 0.18,
            mutation_height_frac: 0.42,
            background_color: None,
            show_frequency_labels: true,
            frequency_fontsize: 8.2,
            show_sample_labels: false,
            show_legend: true,
            custom_colors: BTreeMap::new(),
        }
    }
}

/// Summary layout returned by [`apply_oncoprint`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OncoPrintLayout {
    /// Original gene indices ordered top-to-bottom as displayed.
    pub gene_order: Vec<usize>,
    /// Original sample indices ordered left-to-right as displayed.
    pub sample_order: Vec<usize>,
    /// Per-gene altered sample fraction in `[0, 1]`, aligned with `gene_order`.
    pub gene_frequencies: Vec<f64>,
    /// Fraction of samples harboring at least one alteration in any gene.
    pub altered_sample_fraction: f64,
}

/// Compute exact lexicographic memoSort sample ordering for mutual exclusivity.
///
/// Given a gene display order `gene_order` and the `(n_genes x n_samples)` matrix,
/// returns sample indices sorted so samples altered in the top-most gene appear
/// first (creating the classic OncoPrint mutual-exclusivity staircase) without
/// floating-point exponent overflow for arbitrary gene counts. Out-of-bounds
/// gene indices or ragged sample rows are treated safely as empty cells.
pub fn sort_oncoprint_samples(
    alterations: &[Vec<Vec<AlterationKind>>],
    gene_order: &[usize],
    n_samples: usize,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n_samples).collect();
    let n_ordered = gene_order.len();
    if n_samples <= 1 || n_ordered == 0 {
        return order;
    }

    // Precompute contiguous sample-major u8 bitmasks so sorting performs linear
    // cache-friendly scans and preserves co-occurring alteration combinations.
    let mut masks = vec![0u8; n_samples * n_ordered];
    for (pos, &g) in gene_order.iter().enumerate() {
        if let Some(row) = alterations.get(g) {
            let cols = row.len().min(n_samples);
            for (s, cell) in row.iter().take(cols).enumerate() {
                let mut mask = 0u8;
                for &alt in cell {
                    mask |= 1u8 << (alt.priority() - 1);
                }
                masks[s * n_ordered + pos] = mask;
            }
        }
    }

    order.sort_by(|&sa, &sb| {
        let row_a = &masks[sa * n_ordered..(sa + 1) * n_ordered];
        let row_b = &masks[sb * n_ordered..(sb + 1) * n_ordered];
        // Primary pass: presence/absence waterfall across ordered genes.
        for (&ma, &mb) in row_a.iter().zip(row_b.iter()) {
            let a_has = ma != 0;
            let b_has = mb != 0;
            if a_has != b_has {
                return b_has.cmp(&a_has);
            }
        }
        // Secondary pass: group identical alteration combinations descending by full bitmask.
        row_b.cmp(row_a).then_with(|| sa.cmp(&sb))
    });
    order
}

/// Emit an OncoPrint / Comut genomic alteration matrix into `ax`.
///
/// `alterations` has shape `n_genes` rows by `n_samples` columns, where each
/// cell holds zero or more [`AlterationKind`] events for that `(gene, sample)`.
pub fn apply_oncoprint(
    ax: &mut AxesSpec,
    gene_names: &[&str],
    sample_names: &[&str],
    alterations: &[Vec<Vec<AlterationKind>>],
    cfg: &OncoPrintConfig,
    theme: &Theme,
) -> Result<OncoPrintLayout, CoreError> {
    let n_genes = alterations.len();
    if gene_names.len() != n_genes {
        return Err(CoreError::DataLengthMismatch(format!(
            "oncoprint gene_names length ({}) != alteration rows ({n_genes})",
            gene_names.len()
        )));
    }
    if n_genes == 0 {
        return Ok(OncoPrintLayout::default());
    }
    let n_samples = alterations[0].len();
    for (g, row) in alterations.iter().enumerate() {
        if row.len() != n_samples {
            return Err(CoreError::DataLengthMismatch(format!(
                "oncoprint row {g} length ({}) != n_samples ({n_samples})",
                row.len()
            )));
        }
    }
    if !sample_names.is_empty() && sample_names.len() != n_samples {
        return Err(CoreError::DataLengthMismatch(format!(
            "oncoprint sample_names length ({}) != n_samples ({n_samples})",
            sample_names.len()
        )));
    }
    if n_samples == 0 {
        return Ok(OncoPrintLayout::default());
    }
    if !cfg.col_gap.is_finite() || !(0.0..0.9).contains(&cfg.col_gap) {
        return Err(CoreError::InvalidSpec(format!(
            "oncoprint col_gap must be in [0, 0.9), got {}",
            cfg.col_gap
        )));
    }
    if !cfg.row_gap.is_finite() || !(0.0..0.9).contains(&cfg.row_gap) {
        return Err(CoreError::InvalidSpec(format!(
            "oncoprint row_gap must be in [0, 0.9), got {}",
            cfg.row_gap
        )));
    }
    if !cfg.mutation_height_frac.is_finite() || !(0.05..=1.0).contains(&cfg.mutation_height_frac) {
        return Err(CoreError::InvalidSpec(format!(
            "oncoprint mutation_height_frac must be in [0.05, 1.0], got {}",
            cfg.mutation_height_frac
        )));
    }

    // Per-gene alteration counts.
    let gene_counts: Vec<usize> = alterations
        .iter()
        .map(|row| row.iter().filter(|cell| !cell.is_empty()).count())
        .collect();

    let mut gene_order: Vec<usize> = (0..n_genes).collect();
    if cfg.sort_genes_by_freq {
        gene_order.sort_by(|&a, &b| gene_counts[b].cmp(&gene_counts[a]).then_with(|| a.cmp(&b)));
    }

    let sample_order = if cfg.sort_samples_memo {
        sort_oncoprint_samples(alterations, &gene_order, n_samples)
    } else {
        (0..n_samples).collect()
    };

    let altered_samples = (0..n_samples)
        .filter(|&s| (0..n_genes).any(|g| !alterations[g][s].is_empty()))
        .count();

    let bg_tile = cfg.background_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x2b, 0x31, 0x3a),
            Color::from_srgb_u8(0xe5, 0xe7, 0xeb),
        )
    });
    let text_col = theme_text_color(theme);

    let cell_w = 1.0 - cfg.col_gap;
    let cell_h = 1.0 - cfg.row_gap;
    let mut_band_h = cell_h * cfg.mutation_height_frac;

    let mut present_kinds: BTreeMap<AlterationKind, bool> = BTreeMap::new();
    let color_of = |kind: AlterationKind| -> Color {
        cfg.custom_colors
            .get(&kind)
            .copied()
            .unwrap_or_else(|| kind.default_color())
    };
    let emit_stacked =
        |ax: &mut AxesSpec, x0: f64, y_start: f64, band_h: f64, items: &mut [AlterationKind]| {
            if items.is_empty() {
                return;
            }
            items.sort_by_key(|a| std::cmp::Reverse(a.priority()));
            let slice_h = band_h / (items.len() as f64);
            for (k, &alt) in items.iter().enumerate() {
                push_rect(
                    ax,
                    x0,
                    y_start + (k as f64) * slice_h,
                    cell_w,
                    slice_h,
                    color_of(alt),
                );
            }
        };

    let mut gene_frequencies = Vec::with_capacity(n_genes);
    let freq_fs = bio_clean_pos(cfg.frequency_fontsize, 8.2);

    for (display_row, &g_idx) in gene_order.iter().enumerate() {
        // Place most-frequently altered gene at the top row.
        let yc = (n_genes - 1 - display_row) as f64;
        let freq = (gene_counts[g_idx] as f64) / (n_samples as f64);
        gene_frequencies.push(freq);

        for (display_col, &s_idx) in sample_order.iter().enumerate() {
            let x0 = (display_col as f64) - 0.5 * cell_w;
            let y0 = yc - 0.5 * cell_h;
            push_rect(ax, x0, y0, cell_w, cell_h, bg_tile);

            let cell = &alterations[g_idx][s_idx];
            if cell.is_empty() {
                continue;
            }

            // Partition into full-height CNAs and mid-height point/structural alterations.
            let (mut cnas, mut muts) = (Vec::new(), Vec::new());
            for &alt in cell {
                present_kinds.insert(alt, true);
                let bucket = if alt.is_cna() { &mut cnas } else { &mut muts };
                if !bucket.contains(&alt) {
                    bucket.push(alt);
                }
            }
            emit_stacked(ax, x0, y0, cell_h, &mut cnas);
            emit_stacked(ax, x0, yc - 0.5 * mut_band_h, mut_band_h, &mut muts);
        }

        // Right-side gene mutation frequency percentage label.
        if cfg.show_frequency_labels {
            let pct = 100.0 * freq;
            let pct_text = if (pct - pct.round()).abs() < 0.05 {
                format!("{:.0}%", pct.round())
            } else {
                format!("{pct:.1}%")
            };
            bio_push_text(
                ax,
                pct_text,
                (n_samples as f64) - 0.5 + 0.35,
                yc,
                text_col,
                freq_fs,
                TextAlign::Left,
                TextVAlign::Center,
                FontWeight::Medium,
                0.0,
            );
        }
    }

    // Legend proxies for present alteration categories.
    if cfg.show_legend {
        for kind in AlterationKind::ALL {
            if present_kinds.contains_key(&kind) {
                push_patch_legend_proxy(ax, kind.label().to_string(), color_of(kind), None, 1.0, 5);
            }
        }
    }

    // Configure OncoPrint axes.
    let right_pad = if cfg.show_frequency_labels {
        ((n_samples as f64) * 0.14).max(1.8)
    } else {
        0.55
    };
    ax.config
        .xlim
        .get_or_insert((-0.55, (n_samples as f64) - 0.5 + right_pad));
    ax.config.ylim.get_or_insert((-0.6, (n_genes as f64) - 0.4));

    // Y-axis ticks placed from bottom (y=0) to top (y=n_genes-1).
    ax.config.yticks = Some((0..n_genes).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(
        gene_order
            .iter()
            .rev()
            .map(|&g| gene_names[g].to_string())
            .collect(),
    );

    if cfg.show_sample_labels && !sample_names.is_empty() {
        ax.config.xticks = Some((0..n_samples).map(|i| i as f64).collect());
        ax.config.xticklabels = Some(
            sample_order
                .iter()
                .map(|&s| sample_names[s].to_string())
                .collect(),
        );
        if ax.config.tick_rotation_x == 0.0 {
            ax.config.tick_rotation_x = 90.0;
        }
    } else {
        ax.config.xticks = Some(Vec::new());
    }

    ax.config.spines.get_or_insert_with(bio_no_spines);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);

    Ok(OncoPrintLayout {
        gene_order,
        sample_order,
        gene_frequencies,
        altered_sample_fraction: (altered_samples as f64) / (n_samples as f64),
    })
}

// ===========================================================================
// 4. Ramachandran Plot (Protein Backbone Torsion Angles)
// ===========================================================================

/// Structural region classification for a backbone $(\phi, \psi)$ torsion pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RamachandranClass {
    /// Core favored conformation ($\alpha_R$, $\beta$, or $\alpha_L$).
    Favored,
    /// Generously allowed structural conformation.
    Allowed,
    /// Sterically disallowed outlier conformation.
    Outlier,
}

/// Optional named residue observation for [`apply_ramachandran`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RamachandranResidue {
    /// Backbone $\phi$ torsion angle in degrees.
    pub phi: f64,
    /// Backbone $\psi$ torsion angle in degrees.
    pub psi: f64,
    /// Optional residue label (rendered for outliers when `label_outliers` is enabled).
    pub label: Option<String>,
}

impl RamachandranResidue {
    /// Create an unlabeled residue observation.
    pub fn new(phi: f64, psi: f64) -> Self {
        Self {
            phi,
            psi,
            label: None,
        }
    }

    /// Attach a residue identifier such as `"ALA 42"`.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }
}

const RAMACHANDRAN_FAVORED: &[&[[f64; 2]]] = &[
    // Right-handed alpha-helix (alpha_R)
    &[
        [-118.0, -52.0],
        [-72.0, -60.0],
        [-48.0, -48.0],
        [-45.0, -25.0],
        [-56.0, -6.0],
        [-82.0, 6.0],
        [-108.0, -4.0],
        [-122.0, -28.0],
    ],
    // Beta-sheet and PPII region (beta)
    &[
        [-168.0, 112.0],
        [-122.0, 102.0],
        [-78.0, 110.0],
        [-56.0, 126.0],
        [-56.0, 158.0],
        [-84.0, 174.0],
        [-134.0, 174.0],
        [-168.0, 158.0],
    ],
    // Left-handed alpha-helix (alpha_L)
    &[
        [44.0, 18.0],
        [64.0, 12.0],
        [78.0, 28.0],
        [76.0, 54.0],
        [58.0, 62.0],
        [42.0, 44.0],
    ],
];

const RAMACHANDRAN_ALLOWED: &[&[[f64; 2]]] = &[
    // Right-handed alpha-helix + bridge allowed envelope
    &[
        [-175.0, -58.0],
        [-110.0, -76.0],
        [-52.0, -70.0],
        [-30.0, -46.0],
        [-28.0, -10.0],
        [-45.0, 24.0],
        [-75.0, 48.0],
        [-118.0, 52.0],
        [-162.0, 32.0],
        [-178.0, -12.0],
    ],
    // Beta-sheet + PPII allowed envelope (upper-left)
    &[
        [-180.0, 86.0],
        [-135.0, 74.0],
        [-72.0, 82.0],
        [-42.0, 106.0],
        [-38.0, 162.0],
        [-64.0, 180.0],
        [-180.0, 180.0],
    ],
    // Toroidal wrap-around beta continuation at bottom-left
    &[
        [-180.0, -180.0],
        [-65.0, -180.0],
        [-78.0, -162.0],
        [-145.0, -158.0],
        [-180.0, -162.0],
    ],
    // Left-handed alpha-helix allowed envelope
    &[
        [28.0, -12.0],
        [62.0, -18.0],
        [96.0, 6.0],
        [104.0, 54.0],
        [82.0, 82.0],
        [44.0, 82.0],
        [26.0, 46.0],
    ],
];

/// Built-in Lovell/Top500-inspired favored Ramachandran polygons:
/// 1. Right-handed $\alpha$-helix ($\alpha_R$)
/// 2. Extended $\beta$-sheet and polyproline II ($\beta$)
/// 3. Left-handed $\alpha$-helix ($\alpha_L$)
pub fn ramachandran_favored_regions() -> Vec<Vec<[f64; 2]>> {
    RAMACHANDRAN_FAVORED.iter().map(|p| p.to_vec()).collect()
}

/// Built-in allowed Ramachandran polygons enclosing the favored basins
/// (including the toroidal $\beta$ wrap-around strip at $\psi \in [-180^\circ, -158^\circ]$).
pub fn ramachandran_allowed_regions() -> Vec<Vec<[f64; 2]>> {
    RAMACHANDRAN_ALLOWED.iter().map(|p| p.to_vec()).collect()
}

/// Wrap an angle in degrees into `[-180.0, 180.0]`.
#[inline]
fn wrap_angle_deg(deg: f64) -> f64 {
    if !deg.is_finite() {
        return f64::NAN;
    }
    let mut a = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if a == -180.0 && deg > 0.0 {
        a = 180.0;
    }
    a
}

/// Classify a single $(\phi, \psi)$ angle pair against the built-in Ramachandran regions.
pub fn classify_ramachandran(phi: f64, psi: f64) -> Option<RamachandranClass> {
    if !phi.is_finite() || !psi.is_finite() {
        return None;
    }
    let pt = [wrap_angle_deg(phi), wrap_angle_deg(psi)];
    if RAMACHANDRAN_FAVORED
        .iter()
        .any(|poly| point_in_polygon(pt, poly))
    {
        Some(RamachandranClass::Favored)
    } else if RAMACHANDRAN_ALLOWED
        .iter()
        .any(|poly| point_in_polygon(pt, poly))
    {
        Some(RamachandranClass::Allowed)
    } else {
        Some(RamachandranClass::Outlier)
    }
}

/// Configuration for [`apply_ramachandran`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RamachandranConfig {
    /// Fill color for favored structural basins (default soft steel blue `#2b6cb0`).
    pub favored_region_color: Option<Color>,
    /// Fill opacity for favored polygons (default `0.36`).
    pub favored_region_alpha: f32,
    /// Fill color for allowed structural envelopes (default soft sky blue `#63b3ed`).
    pub allowed_region_color: Option<Color>,
    /// Fill opacity for allowed polygons (default `0.20`).
    pub allowed_region_alpha: f32,
    /// Marker color for favored residues (default deep navy `#1e3a5f`).
    pub favored_point_color: Option<Color>,
    /// Marker color for allowed residues (default slate teal `#2c7a7b`).
    pub allowed_point_color: Option<Color>,
    /// Marker color for outlier residues (default warm red-orange `#e04f16`).
    pub outlier_point_color: Option<Color>,
    /// Marker size in pt^2 for favored/allowed residues (default `18.0`).
    pub marker_size: f64,
    /// Marker size in pt^2 for outlier residues (default `32.0`).
    pub outlier_marker_size: f64,
    /// Point opacity (default `0.82`).
    pub point_alpha: f32,
    /// Draw $\phi=0^\circ$ and $\psi=0^\circ$ crosshairs (default `true`).
    pub show_crosshairs: bool,
    /// Annotate $\alpha_R$, $\beta$, and $\alpha_L$ basin labels (default `true`).
    pub show_region_labels: bool,
    /// Annotate outlier residue names when provided on [`RamachandranResidue`] (default `true`).
    pub label_outliers: bool,
    /// Attach legend entries for favored, allowed, and outlier populations (default `true`).
    pub show_legend: bool,
    /// Base z-order for residue scatter layers (default `6`).
    pub zorder: Option<i32>,
}

impl Default for RamachandranConfig {
    fn default() -> Self {
        Self {
            favored_region_color: None,
            favored_region_alpha: 0.36,
            allowed_region_color: None,
            allowed_region_alpha: 0.20,
            favored_point_color: None,
            allowed_point_color: None,
            outlier_point_color: None,
            marker_size: 18.0,
            outlier_marker_size: 32.0,
            point_alpha: 0.82,
            show_crosshairs: true,
            show_region_labels: true,
            label_outliers: true,
            show_legend: true,
            zorder: None,
        }
    }
}

/// Summary layout returned by [`apply_ramachandran`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RamachandranLayout {
    pub favored_count: usize,
    pub allowed_count: usize,
    pub outlier_count: usize,
    pub total_valid: usize,
    pub favored_pct: f64,
    pub allowed_pct: f64,
    pub outlier_pct: f64,
    /// Per-input classification (`None` for non-finite inputs).
    pub classifications: Vec<Option<RamachandranClass>>,
}

/// Emit a publication-grade Ramachandran $(\phi, \psi)$ torsion plot into `ax`.
pub fn apply_ramachandran(
    ax: &mut AxesSpec,
    residues: &[RamachandranResidue],
    cfg: &RamachandranConfig,
    theme: &Theme,
) -> Result<RamachandranLayout, CoreError> {
    bio_validate_pos("ramachandran", "marker_size", cfg.marker_size)?;
    bio_validate_pos(
        "ramachandran",
        "outlier_marker_size",
        cfg.outlier_marker_size,
    )?;

    let dark = is_dark_theme(theme);
    let allowed_fill = cfg.allowed_region_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x4a, 0x90, 0xd9),
            Color::from_srgb_u8(0x63, 0xb3, 0xed),
        )
    });
    let favored_fill = cfg.favored_region_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x31, 0x82, 0xce),
            Color::from_srgb_u8(0x2b, 0x6c, 0xb0),
        )
    });
    let favored_pt = cfg.favored_point_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x90, 0xcd, 0xf4),
            Color::from_srgb_u8(0x1e, 0x3a, 0x5f),
        )
    });
    let allowed_pt = cfg.allowed_point_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x4f, 0xd1, 0xc5),
            Color::from_srgb_u8(0x2c, 0x7a, 0x7b),
        )
    });
    let outlier_pt = cfg
        .outlier_point_color
        .unwrap_or_else(|| Color::from_srgb_u8(0xe0, 0x4f, 0x16));

    // 1. Background allowed envelopes then favored core basins.
    for poly in RAMACHANDRAN_ALLOWED {
        push_polygon(
            ax,
            poly.to_vec(),
            allowed_fill,
            Some(allowed_fill.with_alpha(0.55)),
            0.7,
            cfg.allowed_region_alpha.clamp(0.0, 1.0),
        );
    }
    for poly in RAMACHANDRAN_FAVORED {
        push_polygon(
            ax,
            poly.to_vec(),
            favored_fill,
            Some(favored_fill.with_alpha(0.75)),
            0.85,
            cfg.favored_region_alpha.clamp(0.0, 1.0),
        );
    }

    // 2. phi = 0 and psi = 0 crosshairs.
    let z = cfg.zorder.unwrap_or(6);
    let muted = theme_muted_color(theme);
    if cfg.show_crosshairs {
        ax.patches.push(PatchSpec::VLine {
            x: 0.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: muted,
            linewidth: 0.9,
            linestyle: LineStyle::Dashed,
            alpha: 0.65,
            label: None,
            zorder: Some(z - 1),
        });
        bio_push_hline(ax, 0.0, muted, 0.9, LineStyle::Dashed, 0.65, z - 1);
    }

    // 3. Classify residues and scatter by class.
    let (mut fav_x, mut fav_y) = (Vec::new(), Vec::new());
    let (mut all_x, mut all_y) = (Vec::new(), Vec::new());
    let (mut out_x, mut out_y) = (Vec::new(), Vec::new());
    let mut classifications = Vec::with_capacity(residues.len());

    for r in residues {
        let Some(cls) = classify_ramachandran(r.phi, r.psi) else {
            classifications.push(None);
            continue;
        };
        let (phi, psi) = (wrap_angle_deg(r.phi), wrap_angle_deg(r.psi));
        match cls {
            RamachandranClass::Favored => {
                fav_x.push(phi);
                fav_y.push(psi);
            }
            RamachandranClass::Allowed => {
                all_x.push(phi);
                all_y.push(psi);
            }
            RamachandranClass::Outlier => {
                out_x.push(phi);
                out_y.push(psi);
                if cfg.label_outliers
                    && let Some(ref lbl) = r.label
                    && !lbl.trim().is_empty()
                {
                    bio_push_text(
                        ax,
                        lbl.clone(),
                        phi + 4.5,
                        psi + 4.5,
                        outlier_pt,
                        7.4,
                        TextAlign::Left,
                        TextVAlign::Bottom,
                        FontWeight::Medium,
                        0.0,
                    );
                }
            }
        }
        classifications.push(Some(cls));
    }

    let (favored_count, allowed_count, outlier_count) = (fav_x.len(), all_x.len(), out_x.len());
    let total_valid = favored_count + allowed_count + outlier_count;
    let pt_alpha = cfg.point_alpha.clamp(0.0, 1.0);

    if favored_count > 0 {
        bio_push_scatter(
            ax,
            fav_x,
            fav_y,
            cfg.marker_size,
            favored_pt,
            MarkerShape::Circle,
            None,
            0.0,
            pt_alpha,
            cfg.show_legend.then(|| "Favored".to_string()),
            z,
        );
    }
    if allowed_count > 0 {
        bio_push_scatter(
            ax,
            all_x,
            all_y,
            cfg.marker_size,
            allowed_pt,
            MarkerShape::Circle,
            None,
            0.0,
            pt_alpha,
            cfg.show_legend.then(|| "Allowed".to_string()),
            z + 1,
        );
    }
    if outlier_count > 0 {
        let out_edge = if dark { Color::BLACK } else { Color::WHITE };
        bio_push_scatter(
            ax,
            out_x,
            out_y,
            cfg.outlier_marker_size,
            outlier_pt,
            MarkerShape::Diamond,
            Some(out_edge),
            0.85,
            0.96,
            cfg.show_legend.then(|| "Outlier".to_string()),
            z + 2,
        );
    }

    // 4. Optional structural basin labels.
    if cfg.show_region_labels {
        let lbl_col = favored_fill.with_alpha(0.95);
        for &(text, x, y) in &[
            (r"$\beta$", -115.0, 142.0),
            (r"$\alpha_R$", -78.0, -32.0),
            (r"$\alpha_L$", 60.0, 38.0),
        ] {
            bio_push_text(
                ax,
                text.to_string(),
                x,
                y,
                lbl_col,
                10.5,
                TextAlign::Center,
                TextVAlign::Center,
                FontWeight::Bold,
                0.0,
            );
        }
    }

    // 5. Standard [-180, 180]^2 square torsion framing.
    ax.config.xlim = Some((-180.0, 180.0));
    ax.config.ylim = Some((-180.0, 180.0));
    ax.config.aspect = Some(1.0);
    let ticks = vec![-180.0, -120.0, -60.0, 0.0, 60.0, 120.0, 180.0];
    ax.config.xticks.get_or_insert_with(|| ticks.clone());
    ax.config.yticks.get_or_insert(ticks);
    ax.config
        .xlabel
        .get_or_insert_with(|| r"Backbone torsion ($\phi$, deg)".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| r"Backbone torsion ($\psi$, deg)".to_string());

    let (favored_pct, allowed_pct, outlier_pct) = if total_valid > 0 {
        let t = total_valid as f64;
        (
            100.0 * (favored_count as f64) / t,
            100.0 * (allowed_count as f64) / t,
            100.0 * (outlier_count as f64) / t,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    Ok(RamachandranLayout {
        favored_count,
        allowed_count,
        outlier_count,
        total_valid,
        favored_pct,
        allowed_pct,
        outlier_pct,
        classifications,
    })
}

// ===========================================================================
// 5. Circos Ideogram Tracks & Synteny Ribbons
// ===========================================================================

/// Optional cytogenetic band rendered inside a chromosome ideogram arc.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cytoband {
    pub start: f64,
    pub end: f64,
    pub name: Option<String>,
    pub color: Option<Color>,
}

/// Chromosome specification for [`apply_circos_ideogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromosomeSpec {
    pub name: String,
    pub length: f64,
    pub color: Option<Color>,
    pub bands: Vec<Cytoband>,
}

impl ChromosomeSpec {
    /// Construct a chromosome ideogram sector with positive genomic length.
    pub fn new(name: impl Into<String>, length: f64) -> Self {
        Self {
            name: name.into(),
            length,
            color: None,
            bands: Vec::new(),
        }
    }

    /// Assign an explicit sector color.
    pub fn with_color(mut self, color: Color) -> Self {
        self.color = Some(color);
        self
    }

    /// Attach cytogenetic sub-bands rendered inside the ideogram arc.
    pub fn with_bands(mut self, bands: Vec<Cytoband>) -> Self {
        self.bands = bands;
        self
    }
}

/// Visual representation for a concentric Circos data track ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CircosTrackKind {
    /// Radial scatter points mapped into `[r_inner, r_outer]`.
    Scatter,
    /// Radial bar wedges extending from `baseline` (default `vmin`) to value.
    Bar,
    /// Continuous radial polyline per chromosome.
    Line,
}

/// Single genomic measurement placed on a [`CircosTrackSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosTrackPoint {
    pub chrom_idx: usize,
    pub pos: f64,
    pub value: f64,
    pub color: Option<Color>,
}

impl CircosTrackPoint {
    /// Create a data point at `(chrom_idx, pos)` with numeric `value`.
    pub fn new(chrom_idx: usize, pos: f64, value: f64) -> Self {
        Self {
            chrom_idx,
            pos,
            value,
            color: None,
        }
    }
}

/// Concentric radial scatter, bar, or line track specification for Circos.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosTrackSpec {
    pub kind: CircosTrackKind,
    pub points: Vec<CircosTrackPoint>,
    /// Inner track radius (must satisfy `0 < r_inner < r_outer`).
    pub r_inner: f64,
    /// Outer track radius.
    pub r_outer: f64,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub baseline: Option<f64>,
    pub color: Option<Color>,
    pub marker_size: f64,
    /// Angular width of each radial bar as a fraction of the local point spacing (default `0.72`).
    pub bar_width_frac: f64,
    pub alpha: f32,
    pub show_ring_guides: bool,
    pub label: Option<String>,
}

impl CircosTrackSpec {
    /// Create a radial track spanning `[r_inner, r_outer]`.
    pub fn new(
        kind: CircosTrackKind,
        r_inner: f64,
        r_outer: f64,
        points: Vec<CircosTrackPoint>,
    ) -> Self {
        Self {
            kind,
            points,
            r_inner,
            r_outer,
            vmin: None,
            vmax: None,
            baseline: None,
            color: None,
            marker_size: 16.0,
            bar_width_frac: 0.72,
            alpha: 0.85,
            show_ring_guides: true,
            label: None,
        }
    }
}

/// Interior cubic-Bezier synteny ribbon connecting two genomic intervals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyntenyRibbon {
    pub src_chrom: usize,
    pub src_start: f64,
    pub src_end: f64,
    pub dst_chrom: usize,
    pub dst_start: f64,
    pub dst_end: f64,
    pub color: Option<Color>,
    pub alpha: Option<f32>,
    /// When `true`, twists the ribbon to denote an inverted synteny block.
    pub inverted: bool,
}

impl SyntenyRibbon {
    /// Create a direct synteny ribbon between two chromosome intervals.
    pub fn new(
        src_chrom: usize,
        src_start: f64,
        src_end: f64,
        dst_chrom: usize,
        dst_start: f64,
        dst_end: f64,
    ) -> Self {
        Self {
            src_chrom,
            src_start,
            src_end,
            dst_chrom,
            dst_start,
            dst_end,
            color: None,
            alpha: None,
            inverted: false,
        }
    }
}

/// Configuration for [`apply_circos_ideogram`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosConfig {
    /// Inner radius of outer chromosome ideogram ring (default `0.90`).
    pub ideogram_r_inner: f64,
    /// Outer radius of chromosome ideogram ring (default `1.00`).
    pub ideogram_r_outer: f64,
    /// Angular gap padding in degrees between adjacent chromosomes (default `2.5`).
    pub gap_deg: f64,
    /// Starting angle in degrees for the first chromosome (default `90.0`, 12 o'clock clockwise).
    pub start_angle_deg: f64,
    /// Attachment radius for interior synteny ribbons (`None` places just inside innermost track).
    pub ribbon_radius: Option<f64>,
    /// Cubic-Bezier radial pull factor in `[0.0, 0.85]` controlling interior curvature (default `0.18`).
    pub bezier_tension: f64,
    /// Default opacity of synteny ribbons (default `0.45`).
    pub ribbon_alpha: f32,
    /// Number of sample points along each cubic-Bezier ribbon edge (default `28`).
    pub bezier_steps: usize,
    /// Optional explicit genomic tick spacing (`None` chooses a clean automatic step).
    pub tick_step: Option<f64>,
    /// Draw outward chromosome genomic tick marks and numeric tick labels (default `true`).
    pub show_ticks: bool,
    /// Draw chromosome name labels around the outer perimeter (default `true`).
    pub show_labels: bool,
    /// Font size in pt for chromosome labels (default `8.5`).
    pub label_fontsize: f64,
    /// Font size in pt for genomic tick labels (default `6.2`).
    pub tick_fontsize: f64,
}

impl Default for CircosConfig {
    fn default() -> Self {
        Self {
            ideogram_r_inner: 0.90,
            ideogram_r_outer: 1.00,
            gap_deg: 2.5,
            start_angle_deg: 90.0,
            ribbon_radius: None,
            bezier_tension: 0.18,
            ribbon_alpha: 0.45,
            bezier_steps: 28,
            tick_step: None,
            show_ticks: true,
            show_labels: true,
            label_fontsize: 8.5,
            tick_fontsize: 6.2,
        }
    }
}

/// Computed angular span for a single chromosome arc in [`CircosLayout`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircosArcLayout {
    pub chrom_idx: usize,
    pub name: String,
    pub length: f64,
    /// Start angle in radians (clockwise convention: `theta_start >= theta_end`).
    pub theta_start: f64,
    /// End angle in radians.
    pub theta_end: f64,
}

/// Summary layout returned by [`apply_circos_ideogram`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CircosLayout {
    pub arcs: Vec<CircosArcLayout>,
    pub ribbon_count: usize,
    pub track_point_count: usize,
}

fn configure_circos_axes(ax: &mut AxesSpec, pad: f64) {
    ax.config.xlim = Some((-pad, pad));
    ax.config.ylim = Some((-pad, pad));
    ax.config.aspect = Some(1.0);
    ax.config.spines = Some(bio_no_spines());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.xticks = Some(Vec::new());
    ax.config.yticks = Some(Vec::new());
}

/// Emit a Circos ideogram figure with chromosome arcs, band ticks/labels,
/// concentric scatter/bar/line tracks, and interior cubic-Bezier synteny ribbons.
pub fn apply_circos_ideogram(
    ax: &mut AxesSpec,
    chromosomes: &[ChromosomeSpec],
    tracks: &[CircosTrackSpec],
    ribbons: &[SyntenyRibbon],
    cfg: &CircosConfig,
    theme: &Theme,
) -> Result<CircosLayout, CoreError> {
    if !cfg.ideogram_r_inner.is_finite()
        || !cfg.ideogram_r_outer.is_finite()
        || cfg.ideogram_r_inner <= 0.0
        || cfg.ideogram_r_inner >= cfg.ideogram_r_outer
    {
        return Err(CoreError::InvalidSpec(format!(
            "circos requires 0 < ideogram_r_inner ({}) < ideogram_r_outer ({})",
            cfg.ideogram_r_inner, cfg.ideogram_r_outer
        )));
    }
    if !cfg.gap_deg.is_finite() || cfg.gap_deg < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "circos gap_deg must be finite and >= 0, got {}",
            cfg.gap_deg
        )));
    }

    let r_out = cfg.ideogram_r_outer;
    let r_in = cfg.ideogram_r_inner;
    let pad = if cfg.show_labels {
        1.20 * r_out
    } else if cfg.show_ticks {
        1.12 * r_out
    } else {
        1.06 * r_out
    };

    let valid_chroms: Vec<(usize, &ChromosomeSpec)> = chromosomes
        .iter()
        .enumerate()
        .filter(|(_, c)| c.length.is_finite() && c.length > 0.0)
        .collect();

    if valid_chroms.is_empty() {
        configure_circos_axes(ax, pad);
        return Ok(CircosLayout::default());
    }

    let n_chrom = valid_chroms.len();
    let total_len: f64 = valid_chroms.iter().map(|(_, c)| c.length).sum();
    let total_gap_rad = ((cfg.gap_deg * (n_chrom as f64)).min(180.0)).to_radians();
    let gap_rad = total_gap_rad / (n_chrom as f64);
    let avail_rad = (2.0 * PI - total_gap_rad).max(1e-6);

    // Map original chrom_idx -> computed CircosArcLayout.
    let mut arcs = Vec::with_capacity(n_chrom);
    let mut arc_by_orig: Vec<Option<usize>> = vec![None; chromosomes.len()];
    let mut cursor = cfg.start_angle_deg.to_radians();

    for (slot, &(orig_idx, ch)) in valid_chroms.iter().enumerate() {
        let span = avail_rad * (ch.length / total_len);
        let theta_start = cursor;
        let theta_end = cursor - span;
        arc_by_orig[orig_idx] = Some(slot);
        arcs.push(CircosArcLayout {
            chrom_idx: orig_idx,
            name: ch.name.clone(),
            length: ch.length,
            theta_start,
            theta_end,
        });
        cursor = theta_end - gap_rad;
    }

    let pos_to_theta = |chrom_idx: usize, pos: f64| -> Option<f64> {
        let slot = *arc_by_orig.get(chrom_idx)?.as_ref()?;
        let arc = &arcs[slot];
        if !pos.is_finite() {
            return None;
        }
        let frac = (pos / arc.length).clamp(0.0, 1.0);
        Some(arc.theta_start + frac * (arc.theta_end - arc.theta_start))
    };

    let text_col = theme_text_color(theme);
    let muted_col = theme_muted_color(theme);
    let edge_col = theme_pick(
        theme,
        Color::rgba(0.92, 0.95, 1.0, 0.45),
        Color::rgba(0.15, 0.18, 0.22, 0.55),
    );

    // 1. Interior cubic-Bezier synteny ribbons (drawn first so ideograms & tracks frame them cleanly).
    let innermost_track_r = tracks
        .iter()
        .filter(|t| t.r_inner.is_finite() && t.r_inner > 0.0)
        .map(|t| t.r_inner)
        .fold(r_in, f64::min);
    let r_rib = cfg
        .ribbon_radius
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or_else(|| (innermost_track_r - 0.035 * r_out).max(0.15 * r_out));
    let tension = cfg.bezier_tension.clamp(0.0, 0.85);
    let bez_steps = cfg.bezier_steps.clamp(8, 96);

    let mut ribbon_count = 0_usize;
    for (r_idx, rib) in ribbons.iter().enumerate() {
        let (Some(sa), Some(sb), Some(da), Some(db)) = (
            pos_to_theta(rib.src_chrom, rib.src_start.min(rib.src_end)),
            pos_to_theta(rib.src_chrom, rib.src_start.max(rib.src_end)),
            pos_to_theta(rib.dst_chrom, rib.dst_start.min(rib.dst_end)),
            pos_to_theta(rib.dst_chrom, rib.dst_start.max(rib.dst_end)),
        ) else {
            continue;
        };

        let (dst0, dst1) = if rib.inverted { (db, da) } else { (da, db) };
        let polar = |th: f64| [r_rib * th.cos(), r_rib * th.sin()];
        let (p_src0, p_src1, p_dst0, p_dst1) = (polar(sa), polar(sb), polar(dst0), polar(dst1));
        let ctrl = |p: [f64; 2]| [tension * p[0], tension * p[1]];

        let mut poly = arc_points(r_rib, sa, sb, 6);
        let curve1 = cubic_bezier_points(p_src1, ctrl(p_src1), ctrl(p_dst0), p_dst0, bez_steps);
        poly.extend_from_slice(&curve1[1..]);
        let dst_arc = arc_points(r_rib, dst0, dst1, 6);
        poly.extend_from_slice(&dst_arc[1..]);
        let curve2 = cubic_bezier_points(p_dst1, ctrl(p_dst1), ctrl(p_src0), p_src0, bez_steps);
        poly.extend_from_slice(&curve2[1..curve2.len() - 1]);

        let src_slot = arc_by_orig[rib.src_chrom].unwrap_or(r_idx);
        let rib_col = rib.color.unwrap_or_else(|| {
            chromosomes[rib.src_chrom]
                .color
                .unwrap_or_else(|| resolve_palette_color(None, ax, theme, src_slot))
        });

        push_polygon(
            ax,
            poly,
            rib_col,
            Some(rib_col.with_alpha(0.65)),
            0.3,
            rib.alpha.unwrap_or(cfg.ribbon_alpha).clamp(0.0, 1.0),
        );
        ribbon_count += 1;
    }

    // 2. Outer chromosome ideogram arcs, cytobands, outward ticks, and labels.
    let tick_step = cfg
        .tick_step
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or_else(|| nice_tick_step(total_len, 24));
    let (mut tick_xs, mut tick_ys) = (Vec::new(), Vec::new());
    let tick_len = 0.028 * r_out;

    for (slot, arc) in arcs.iter().enumerate() {
        let ch = &chromosomes[arc.chrom_idx];
        let base_col = ch
            .color
            .unwrap_or_else(|| resolve_palette_color(None, ax, theme, slot));

        let sector_poly = annular_sector_polygon(r_in, r_out, arc.theta_start, arc.theta_end, 12);
        push_polygon(ax, sector_poly, base_col, Some(edge_col), 0.7, 0.94);

        // Optional cytoband sub-sectors inside the ideogram ring.
        for (b_idx, band) in ch.bands.iter().enumerate() {
            if !band.start.is_finite() || !band.end.is_finite() || band.end <= band.start {
                continue;
            }
            let (Some(tb0), Some(tb1)) = (
                pos_to_theta(arc.chrom_idx, band.start),
                pos_to_theta(arc.chrom_idx, band.end),
            ) else {
                continue;
            };
            let b_col = band.color.unwrap_or_else(|| {
                if b_idx % 2 == 0 {
                    Color::rgba(0.12, 0.14, 0.18, 0.30)
                } else {
                    Color::rgba(0.95, 0.97, 1.0, 0.25)
                }
            });
            let band_poly =
                annular_sector_polygon(r_in + 0.004 * r_out, r_out - 0.004 * r_out, tb0, tb1, 6);
            push_polygon(ax, band_poly, b_col, None, 0.0, b_col.a);
        }

        // Outward genomic band ticks.
        if cfg.show_ticks && tick_step > 0.0 {
            let max_ticks_this_chrom = ((arc.length / tick_step).floor() as usize).min(64);
            for k in 0..=max_ticks_this_chrom {
                let pos = (k as f64) * tick_step;
                if pos > arc.length * (1.0 + 1e-9) {
                    break;
                }
                let Some(th) = pos_to_theta(arc.chrom_idx, pos) else {
                    continue;
                };
                let (ct, st) = (th.cos(), th.sin());
                tick_xs.extend_from_slice(&[r_out * ct, (r_out + tick_len) * ct, f64::NAN]);
                tick_ys.extend_from_slice(&[r_out * st, (r_out + tick_len) * st, f64::NAN]);

                if k % 2 == 0 {
                    let r_tl = r_out + tick_len * 2.1;
                    bio_push_text(
                        ax,
                        format_genomic_tick(pos),
                        r_tl * ct,
                        r_tl * st,
                        muted_col,
                        cfg.tick_fontsize.max(4.5),
                        radial_align(ct),
                        TextVAlign::Center,
                        FontWeight::Normal,
                        0.0,
                    );
                }
            }
        }

        // Outer chromosome name label.
        if cfg.show_labels && !arc.name.trim().is_empty() {
            let mid_th = 0.5 * (arc.theta_start + arc.theta_end);
            let r_lbl = r_out * if cfg.show_ticks { 1.17 } else { 1.09 };
            let (ct, st) = (mid_th.cos(), mid_th.sin());
            bio_push_text(
                ax,
                arc.name.clone(),
                r_lbl * ct,
                r_lbl * st,
                text_col,
                cfg.label_fontsize.max(5.0),
                radial_align(ct),
                TextVAlign::Center,
                FontWeight::Bold,
                0.0,
            );
        }
    }

    if !tick_xs.is_empty() {
        bio_push_line(
            ax,
            tick_xs,
            tick_ys,
            muted_col,
            0.7,
            LineStyle::Solid,
            0.85,
            None,
            StepMode::None,
            5,
        );
    }

    // 3. Concentric radial data tracks (Scatter, Bar, Line).
    let mut track_point_count = 0_usize;
    for (t_idx, track) in tracks.iter().enumerate() {
        if !track.r_inner.is_finite()
            || !track.r_outer.is_finite()
            || track.r_inner <= 0.0
            || track.r_inner >= track.r_outer
        {
            return Err(CoreError::InvalidSpec(format!(
                "circos track {t_idx} requires 0 < r_inner ({}) < r_outer ({})",
                track.r_inner, track.r_outer
            )));
        }

        if track.show_ring_guides {
            let (mut gx, mut gy) = (Vec::new(), Vec::new());
            for &r_guide in &[track.r_inner, track.r_outer] {
                for arc in &arcs {
                    for pt in arc_points(r_guide, arc.theta_start, arc.theta_end, 10) {
                        gx.push(pt[0]);
                        gy.push(pt[1]);
                    }
                    gx.push(f64::NAN);
                    gy.push(f64::NAN);
                }
            }
            bio_push_line(
                ax,
                gx,
                gy,
                muted_col,
                0.5,
                LineStyle::Dotted,
                0.45,
                None,
                StepMode::None,
                2,
            );
        }

        let finite_vals: Vec<f64> = track
            .points
            .iter()
            .filter(|p| {
                p.pos.is_finite()
                    && p.value.is_finite()
                    && pos_to_theta(p.chrom_idx, p.pos).is_some()
            })
            .map(|p| p.value)
            .collect();
        if finite_vals.is_empty() {
            continue;
        }

        let (data_min, data_max) = finite_vals
            .iter()
            .copied()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        let vmin = track.vmin.filter(|v| v.is_finite()).unwrap_or(data_min);
        let vmax = track.vmax.filter(|v| v.is_finite()).unwrap_or(data_max);
        let vspan = if (vmax - vmin).abs() > 1e-12 {
            vmax - vmin
        } else {
            1.0
        };
        let val_to_r = |v: f64| -> f64 {
            track.r_inner + ((v - vmin) / vspan).clamp(0.0, 1.0) * (track.r_outer - track.r_inner)
        };

        let track_col = track
            .color
            .unwrap_or_else(|| resolve_palette_color(None, ax, theme, t_idx));
        let alpha = track.alpha.clamp(0.0, 1.0);
        let z_track = 6 + (t_idx as i32);

        match track.kind {
            CircosTrackKind::Scatter => {
                let (mut sx, mut sy) = (Vec::new(), Vec::new());
                for pt in &track.points {
                    if !pt.value.is_finite() {
                        continue;
                    }
                    if let Some(th) = pos_to_theta(pt.chrom_idx, pt.pos) {
                        let r = val_to_r(pt.value);
                        sx.push(r * th.cos());
                        sy.push(r * th.sin());
                    }
                }
                track_point_count += sx.len();
                if !sx.is_empty() {
                    bio_push_scatter(
                        ax,
                        sx,
                        sy,
                        track.marker_size.max(2.0),
                        track_col,
                        MarkerShape::Circle,
                        None,
                        0.0,
                        alpha,
                        track.label.clone(),
                        z_track,
                    );
                }
            }
            CircosTrackKind::Bar => {
                let r_base = val_to_r(track.baseline.filter(|b| b.is_finite()).unwrap_or(vmin));
                let default_dtheta = (avail_rad / (finite_vals.len().max(12) as f64))
                    * track.bar_width_frac.clamp(0.15, 0.98)
                    * 0.5;
                let mut emitted_any = false;
                for pt in &track.points {
                    if !pt.value.is_finite() {
                        continue;
                    }
                    let Some(th) = pos_to_theta(pt.chrom_idx, pt.pos) else {
                        continue;
                    };
                    let arc = &arcs[arc_by_orig[pt.chrom_idx].unwrap_or(0)];
                    let half_w = default_dtheta.min(0.45 * (arc.theta_start - arc.theta_end).abs());
                    let r_val = val_to_r(pt.value);
                    let (ra, rb) = (r_val.min(r_base), r_val.max(r_base));
                    if (rb - ra).abs() < 1e-6 {
                        continue;
                    }
                    let bar_poly = annular_sector_polygon(ra, rb, th + half_w, th - half_w, 3);
                    push_polygon(
                        ax,
                        bar_poly,
                        pt.color.unwrap_or(track_col),
                        None,
                        0.0,
                        alpha,
                    );
                    track_point_count += 1;
                    emitted_any = true;
                }
                if emitted_any && let Some(ref lbl) = track.label {
                    push_patch_legend_proxy(ax, lbl.clone(), track_col, None, alpha, z_track);
                }
            }
            CircosTrackKind::Line => {
                let mut per_chrom: BTreeMap<usize, Vec<(f64, f64)>> = BTreeMap::new();
                for pt in &track.points {
                    if pt.pos.is_finite()
                        && pt.value.is_finite()
                        && pos_to_theta(pt.chrom_idx, pt.pos).is_some()
                    {
                        per_chrom
                            .entry(pt.chrom_idx)
                            .or_default()
                            .push((pt.pos, pt.value));
                    }
                }
                let (mut lx, mut ly) = (Vec::new(), Vec::new());
                for (c_idx, mut pts) in per_chrom {
                    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for (pos, val) in pts {
                        if let Some(th) = pos_to_theta(c_idx, pos) {
                            let r = val_to_r(val);
                            lx.push(r * th.cos());
                            ly.push(r * th.sin());
                            track_point_count += 1;
                        }
                    }
                    lx.push(f64::NAN);
                    ly.push(f64::NAN);
                }
                if !lx.is_empty() {
                    bio_push_line(
                        ax,
                        lx,
                        ly,
                        track_col,
                        1.25,
                        LineStyle::Solid,
                        alpha,
                        track.label.clone(),
                        StepMode::None,
                        z_track,
                    );
                }
            }
        }
    }

    configure_circos_axes(ax, pad);

    Ok(CircosLayout {
        arcs,
        ribbon_count,
        track_point_count,
    })
}

// ===========================================================================
// 6. Logicle Biexponential Transform & Cytometry Polygon Gates
// ===========================================================================

/// Parameters for the Parks / Moore / Roederer Logicle biexponential transform.
///
/// The standard defaults (`T = 262144`, `M = 4.5`, `W = 0.5`, `A = 0.0`) match
/// an 18-bit flow cytometer with `4.5` asymptotic decades and `0.5` decade of
/// near-zero linearization width.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LogicleParams {
    /// Top-of-scale data intensity $T > 0$ (maps to display coordinate `1.0`).
    pub t: f64,
    /// Full display width in asymptotic decades $M > 0$ (default `4.5`).
    pub m: f64,
    /// Linearization half-width in asymptotic decades $W \ge 0$ (default `0.5`).
    pub w: f64,
    /// Additional negative display decades $A$ (default `0.0`, satisfies $-W \le A$ and $W + A < M$).
    pub a: f64,
}

impl Default for LogicleParams {
    fn default() -> Self {
        Self {
            t: 262_144.0,
            m: 4.5,
            w: 0.5,
            a: 0.0,
        }
    }
}

impl LogicleParams {
    /// Create explicit Logicle parameters `(T, M, W, A)`.
    pub const fn new(t: f64, m: f64, w: f64, a: f64) -> Self {
        Self { t, m, w, a }
    }
}

/// Precomputed Parks / Moore / Roederer Logicle biexponential engine.
///
/// Uses the cancellation-free zero-centered form around $x_1 = (W + A)/(M + A)$:
/// $$B(y) = A_0\,\operatorname{expm1}\!\big(b(y - x_1)\big) - C_0\,\operatorname{expm1}\!\big(-d(y - x_1)\big)$$
/// where $B(x_1) = 0$, $B''(x_1) = 0$, $B(1) = T$, and $B'(y) > 0$ strictly for all $y \in \mathbb{R}$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogicleTransform {
    params: LogicleParams,
    coeffs: crate::scale::LogicleCoeffs,
}

impl LogicleTransform {
    /// Validate parameters and precompute biexponential coefficients.
    pub fn new(params: &LogicleParams) -> Result<Self, CoreError> {
        let coeffs = crate::scale::LogicleCoeffs::try_new(params.t, params.w, params.m, params.a)
            .map_err(CoreError::InvalidSpec)?;
        Ok(Self {
            params: *params,
            coeffs,
        })
    }

    /// Return the validated parameter struct.
    #[inline]
    pub const fn params(&self) -> LogicleParams {
        self.params
    }

    /// Display coordinate corresponding to raw data value `0.0`.
    #[inline]
    pub const fn zero_position(&self) -> f64 {
        self.coeffs.x1()
    }

    /// Inverse Logicle transform: map Logicle display coordinate `y` to raw fluorescence intensity.
    pub fn inverse(&self, y: f64) -> f64 {
        self.coeffs.inverse(y)
    }

    /// Forward Logicle transform: map raw fluorescence intensity `x` to Logicle display coordinate `y`
    /// using safeguarded Newton-Raphson inversion (accuracy `< 1e-12`, well below `1e-9`).
    pub fn forward(&self, x: f64) -> f64 {
        self.coeffs.forward(x)
    }
}

/// Forward Parks/Moore/Roederer Logicle transform (raw intensity -> display coordinate).
///
/// Returns `f64::NAN` if `x` is `NaN` or `params` are invalid.
pub fn logicle_forward(x: f64, params: &LogicleParams) -> f64 {
    match crate::scale::logicle_coeffs_cached(params.t, params.w, params.m, params.a) {
        Some(coeffs) => coeffs.forward(x),
        None => f64::NAN,
    }
}

/// Inverse Parks/Moore/Roederer Logicle transform (display coordinate -> raw intensity).
///
/// Returns `f64::NAN` if `y` is `NaN` or `params` are invalid.
pub fn logicle_inverse(y: f64, params: &LogicleParams) -> f64 {
    match crate::scale::logicle_coeffs_cached(params.t, params.w, params.m, params.a) {
        Some(coeffs) => coeffs.inverse(y),
        None => f64::NAN,
    }
}

/// Scale-aware, overflow-safe distance-to-segment check used to classify boundary points as inside.
fn point_on_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    const SEG_REL_TOL: f64 = 1e-12;
    let edge_scale = a[0].abs().max(a[1].abs()).max(b[0].abs()).max(b[1].abs());
    let norm = edge_scale.max(p[0].abs()).max(p[1].abs());
    if norm == 0.0 {
        return true;
    }

    let [ax, ay, bx, by, px, py] = [a[0], a[1], b[0], b[1], p[0], p[1]].map(|v| v / norm);
    let (abx, aby, apx, apy) = (bx - ax, by - ay, px - ax, py - ay);
    let ab_len = abx.hypot(aby);
    let eps = SEG_REL_TOL * (edge_scale / norm);
    if ab_len <= eps {
        return apx.hypot(apy) <= eps;
    }
    let (ux, uy) = (abx / ab_len, aby / ab_len);
    let proj = (apx * ux + apy * uy).clamp(0.0, ab_len);
    ((ax + proj * ux) - px).hypot((ay + proj * uy) - py) <= eps
}

/// Ray-casting point-in-polygon test with inclusive vertex/edge boundary handling.
///
/// Returns `false` for non-finite coordinates, polygons with fewer than 3
/// vertices, or polygons containing non-finite vertices.
pub fn point_in_polygon(point: [f64; 2], polygon: &[[f64; 2]]) -> bool {
    if !point[0].is_finite() || !point[1].is_finite() || polygon.len() < 3 {
        return false;
    }
    if polygon
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite())
    {
        return false;
    }

    let [px, py] = point;
    let n = polygon.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let vi = polygon[i];
        let vj = polygon[j];
        if point_on_segment(point, vj, vi) {
            return true;
        }
        if (vi[1] > py) != (vj[1] > py) {
            let dy = vj[1] - vi[1];
            let t = if dy.is_finite() {
                (py - vi[1]) / dy
            } else {
                let half_vi_y = 0.5 * vi[1];
                let half_vj_y = 0.5 * vj[1];
                (0.5 * py - half_vi_y) / (half_vj_y - half_vi_y)
            };
            let dx = vj[0] - vi[0];
            let x_int = if dx.is_finite() {
                vi[0] + dx * t
            } else {
                let half_vi_x = 0.5 * vi[0];
                let half_vj_x = 0.5 * vj[0];
                2.0 * (half_vi_x + (half_vj_x - half_vi_x) * t)
            };
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Compute the shoelace area centroid of a simple polygon, falling back to the
/// arithmetic mean of finite vertices for degenerate zero-area polygons.
pub fn polygon_centroid(polygon: &[[f64; 2]]) -> Option<[f64; 2]> {
    let mut finite: Vec<[f64; 2]> = polygon
        .iter()
        .copied()
        .filter(|v| v[0].is_finite() && v[1].is_finite())
        .collect();
    if finite.is_empty() {
        return None;
    }
    // Strip trailing duplicate closing vertices so degenerate fallbacks do not double-count.
    while finite.len() > 1 && finite.last() == finite.first() {
        finite.pop();
    }
    let n = finite.len();
    if n == 1 {
        return Some(finite[0]);
    }
    if n == 2 {
        return Some([
            0.5 * finite[0][0] + 0.5 * finite[1][0],
            0.5 * finite[0][1] + 0.5 * finite[1][1],
        ]);
    }

    let [ox, oy] = finite[0];
    let max_abs = finite.iter().fold(0.0_f64, |acc, p| {
        acc.max((p[0] - ox).abs()).max((p[1] - oy).abs())
    });
    if max_abs == 0.0 {
        return Some([ox, oy]);
    }
    if !max_abs.is_finite() {
        let inv_n = 1.0 / (n as f64);
        let sx: f64 = finite.iter().map(|v| v[0] * inv_n).sum();
        let sy: f64 = finite.iter().map(|v| v[1] * inv_n).sum();
        return Some([sx, sy]);
    }

    let (mut area2, mut cx, mut cy) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut min_u, mut max_u, mut min_v, mut max_v) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n {
        let j = (i + 1) % n;
        let (u0, v0) = ((finite[i][0] - ox) / max_abs, (finite[i][1] - oy) / max_abs);
        let (u1, v1) = ((finite[j][0] - ox) / max_abs, (finite[j][1] - oy) / max_abs);
        min_u = min_u.min(u0);
        max_u = max_u.max(u0);
        min_v = min_v.min(v0);
        max_v = max_v.max(v0);
        let cross = u0 * v1 - u1 * v0;
        area2 += cross;
        cx += (u0 + u1) * cross;
        cy += (v0 + v1) * cross;
    }

    let bbox_area = (max_u - min_u) * (max_v - min_v);
    let area_thresh = 1e-12 * bbox_area.max(f64::MIN_POSITIVE);
    if area2.abs() > area_thresh {
        Some([
            ox + (cx / (3.0 * area2)) * max_abs,
            oy + (cy / (3.0 * area2)) * max_abs,
        ])
    } else {
        let inv_n = 1.0 / (n as f64);
        let su: f64 = finite.iter().map(|v| ((v[0] - ox) / max_abs) * inv_n).sum();
        let sv: f64 = finite.iter().map(|v| ((v[1] - oy) / max_abs) * inv_n).sum();
        Some([ox + su * max_abs, oy + sv * max_abs])
    }
}

/// Event rendering mode for [`apply_cytometry_gate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CytometryPlotMode {
    /// Emit scatter points partitioned into gated (accent) and ungated (muted) series.
    #[default]
    Scatter,
    /// Emit a density hexbin background behind the polygon gate overlay.
    HexBin,
    /// Do not emit event points; overlay only the polygon gate and `% gated` annotation.
    OverlayOnly,
}

/// Configuration for [`apply_cytometry_gate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytometryGateConfig {
    /// Optional human-readable gate name (e.g. `"CD4+ T cells"`).
    pub gate_name: Option<String>,
    /// How to render the underlying flow cytometry events (default `Scatter`).
    pub plot_mode: CytometryPlotMode,
    /// Optional Logicle transform applied to X event coordinates.
    pub x_logicle: Option<LogicleParams>,
    /// Optional Logicle transform applied to Y event coordinates.
    pub y_logicle: Option<LogicleParams>,
    /// When `true`, also transform `gate_polygon` vertices through `x_logicle`/`y_logicle` (default `false`).
    pub transform_gate_vertices: bool,
    /// Gate boundary stroke color (default crimson/coral `#d62728`).
    pub gate_edgecolor: Option<Color>,
    /// Gate interior fill color (defaults to `gate_edgecolor`).
    pub gate_facecolor: Option<Color>,
    /// Gate interior fill opacity (default `0.14`).
    pub gate_fill_alpha: f32,
    /// Gate outline stroke width in pt (default `1.7`).
    pub gate_linewidth: f64,
    /// Gate outline line style (default `LineStyle::Solid`).
    pub gate_linestyle: LineStyle,
    /// Scatter color for events inside the gate (default `#1f77b4`).
    pub gated_color: Option<Color>,
    /// Scatter color for events outside the gate (default muted slate `#94a3b8`).
    pub ungated_color: Option<Color>,
    /// Scatter marker size in pt^2 (default `8.0`).
    pub marker_size: f64,
    /// Scatter opacity (default `0.62`).
    pub point_alpha: f32,
    /// Hexbin grid resolution when `plot_mode == CytometryPlotMode::HexBin` (default `40`).
    pub hexbin_gridsize: usize,
    /// Hexbin colormap name when `plot_mode == CytometryPlotMode::HexBin` (default `"viridis"`).
    pub hexbin_colormap: String,
    /// Include `(gated/total)` count alongside `% gated` in the centroid annotation (default `false`).
    pub show_counts: bool,
    /// Annotation font size in pt (default `8.8`).
    pub label_fontsize: f64,
    /// Attach legend entries (default `true`).
    pub show_legend: bool,
    /// Base z-order (default `5`).
    pub zorder: Option<i32>,
}

impl Default for CytometryGateConfig {
    fn default() -> Self {
        Self {
            gate_name: None,
            plot_mode: CytometryPlotMode::Scatter,
            x_logicle: None,
            y_logicle: None,
            transform_gate_vertices: false,
            gate_edgecolor: None,
            gate_facecolor: None,
            gate_fill_alpha: 0.14,
            gate_linewidth: 1.7,
            gate_linestyle: LineStyle::Solid,
            gated_color: None,
            ungated_color: None,
            marker_size: 8.0,
            point_alpha: 0.62,
            hexbin_gridsize: 40,
            hexbin_colormap: "viridis".to_string(),
            show_counts: false,
            label_fontsize: 8.8,
            show_legend: true,
            zorder: None,
        }
    }
}

/// Summary statistics returned by [`apply_cytometry_gate`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CytometryGateResult {
    /// Total number of finite `(x, y)` events evaluated.
    pub total_events: usize,
    /// Number of events inside or on the boundary of the polygon gate.
    pub gated_events: usize,
    /// Percentage of finite events inside the gate (`0.0` when `total_events == 0`).
    pub gated_pct: f64,
    /// Computed centroid `[x, y]` of the plotted gate polygon.
    pub centroid: [f64; 2],
    /// Per-input boolean mask (`false` for non-finite coordinates).
    pub inside_mask: Vec<bool>,
}

fn logicle_decade_ticks(tr: &LogicleTransform) -> (Vec<f64>, Vec<String>) {
    let candidates: &[(f64, &str)] = &[
        (-1_000.0, r"$-10^3$"),
        (0.0, "0"),
        (100.0, r"$10^2$"),
        (1_000.0, r"$10^3$"),
        (10_000.0, r"$10^4$"),
        (100_000.0, r"$10^5$"),
    ];
    let mut ticks: Vec<f64> = Vec::new();
    let mut labels: Vec<String> = Vec::new();
    for &(raw, lbl) in candidates {
        if raw > tr.params().t * 1.05 {
            continue;
        }
        let pos = tr.forward(raw);
        if pos.is_finite() && (-0.05..=1.05).contains(&pos) {
            // Avoid crowding adjacent ticks near zero.
            if let Some(&prev) = ticks.last()
                && (pos - prev).abs() < 0.065
            {
                continue;
            }
            ticks.push(pos);
            labels.push(lbl.to_string());
        }
    }
    (ticks, labels)
}

/// Overlay a cytometry polygon gate onto scatter or density axes with automatic
/// `% gated` count annotation at the gate centroid.
pub fn apply_cytometry_gate(
    ax: &mut AxesSpec,
    x: &[f64],
    y: &[f64],
    gate_polygon: &[[f64; 2]],
    cfg: &CytometryGateConfig,
    theme: &Theme,
) -> Result<CytometryGateResult, CoreError> {
    if x.len() != y.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "cytometry gate x length ({}) != y length ({})",
            x.len(),
            y.len()
        )));
    }
    if gate_polygon.len() < 3 {
        return Err(CoreError::InvalidSpec(format!(
            "cytometry gate polygon requires at least 3 vertices, got {}",
            gate_polygon.len()
        )));
    }
    if gate_polygon
        .iter()
        .any(|v| !v[0].is_finite() || !v[1].is_finite())
    {
        return Err(CoreError::InvalidSpec(
            "cytometry gate polygon vertices must be finite".to_string(),
        ));
    }

    let x_tr = cfg
        .x_logicle
        .as_ref()
        .map(LogicleTransform::new)
        .transpose()?;
    let y_tr = cfg
        .y_logicle
        .as_ref()
        .map(LogicleTransform::new)
        .transpose()?;

    let map_pt = |xv: f64, yv: f64| {
        [
            x_tr.as_ref().map_or(xv, |tr| tr.forward(xv)),
            y_tr.as_ref().map_or(yv, |tr| tr.forward(yv)),
        ]
    };

    // Transform gate vertices if requested.
    let poly: Vec<[f64; 2]> = if cfg.transform_gate_vertices {
        gate_polygon
            .iter()
            .map(|&[gx, gy]| map_pt(gx, gy))
            .collect()
    } else {
        gate_polygon.to_vec()
    };

    if poly.iter().any(|v| !v[0].is_finite() || !v[1].is_finite()) {
        return Err(CoreError::InvalidSpec(
            "transformed cytometry gate polygon contains non-finite coordinates".to_string(),
        ));
    }

    let mut inside_mask = Vec::with_capacity(x.len());
    let (mut all_tx, mut all_ty) = (Vec::with_capacity(x.len()), Vec::with_capacity(y.len()));
    let (mut in_x, mut in_y, mut out_x, mut out_y) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());

    for (&xv, &yv) in x.iter().zip(y.iter()) {
        if !xv.is_finite() || !yv.is_finite() {
            inside_mask.push(false);
            continue;
        }
        let [tx, ty] = map_pt(xv, yv);
        if !tx.is_finite() || !ty.is_finite() {
            inside_mask.push(false);
            continue;
        }
        all_tx.push(tx);
        all_ty.push(ty);
        let is_in = point_in_polygon([tx, ty], &poly);
        inside_mask.push(is_in);
        if is_in {
            in_x.push(tx);
            in_y.push(ty);
        } else {
            out_x.push(tx);
            out_y.push(ty);
        }
    }

    let total_events = all_tx.len();
    let gated_events = in_x.len();
    let gated_pct = if total_events > 0 {
        100.0 * (gated_events as f64) / (total_events as f64)
    } else {
        0.0
    };

    let z = cfg.zorder.unwrap_or(5);
    let gated_col = cfg
        .gated_color
        .unwrap_or_else(|| Color::from_srgb_u8(0x1f, 0x77, 0xb4));
    let ungated_col = cfg.ungated_color.unwrap_or_else(|| {
        theme_pick(
            theme,
            Color::from_srgb_u8(0x64, 0x74, 0x8b),
            Color::from_srgb_u8(0x94, 0xa3, 0xb8),
        )
    });
    let gate_edge = cfg
        .gate_edgecolor
        .unwrap_or_else(|| Color::from_srgb_u8(0xd6, 0x27, 0x28));
    let gate_face = cfg.gate_facecolor.unwrap_or(gate_edge);
    let fmt_gate_label = |fallback: &str| {
        cfg.gate_name
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|s| format!("{s} ({gated_pct:.1}%)"))
            .unwrap_or_else(|| format!("{fallback} ({gated_pct:.1}%)"))
    };

    // 1. Optional event layer (Scatter or HexBin).
    match cfg.plot_mode {
        CytometryPlotMode::Scatter => {
            let ms = bio_clean_pos(cfg.marker_size, 8.0);
            let alpha = cfg.point_alpha.clamp(0.0, 1.0);
            if !out_x.is_empty() {
                bio_push_scatter(
                    ax,
                    out_x,
                    out_y,
                    ms,
                    ungated_col,
                    MarkerShape::Circle,
                    None,
                    0.0,
                    (alpha * 0.75).clamp(0.0, 1.0),
                    cfg.show_legend.then(|| "Ungated".to_string()),
                    z,
                );
            }
            if !in_x.is_empty() {
                bio_push_scatter(
                    ax,
                    in_x,
                    in_y,
                    ms,
                    gated_col,
                    MarkerShape::Circle,
                    None,
                    0.0,
                    alpha,
                    cfg.show_legend.then(|| fmt_gate_label("Gated")),
                    z + 1,
                );
            }
        }
        CytometryPlotMode::HexBin => {
            if !all_tx.is_empty() {
                ax.series.push(SeriesSpec::HexBin {
                    x: all_tx,
                    y: all_ty,
                    gridsize: cfg.hexbin_gridsize.max(8),
                    colormap: cfg.hexbin_colormap.clone(),
                    vmin: None,
                    vmax: None,
                    norm: crate::norm::ColorNorm::Linear,
                    alpha: 0.92,
                    label: None,
                    zorder: z,
                });
            }
        }
        CytometryPlotMode::OverlayOnly => {}
    }

    // 2. Translucent gate polygon fill + crisp closed outline polyline.
    let gate_lw = cfg.gate_linewidth.max(0.5);
    push_polygon(
        ax,
        poly.clone(),
        gate_face,
        Some(gate_edge),
        gate_lw,
        cfg.gate_fill_alpha.clamp(0.0, 1.0),
    );

    let mut ring_x: Vec<f64> = poly.iter().map(|v| v[0]).collect();
    let mut ring_y: Vec<f64> = poly.iter().map(|v| v[1]).collect();
    ring_x.push(poly[0][0]);
    ring_y.push(poly[0][1]);

    let gate_line_label = (cfg.show_legend && cfg.plot_mode != CytometryPlotMode::Scatter)
        .then(|| fmt_gate_label("Gate"));
    bio_push_line(
        ax,
        ring_x,
        ring_y,
        gate_edge,
        gate_lw,
        cfg.gate_linestyle,
        0.98,
        gate_line_label,
        StepMode::None,
        z + 4,
    );

    // 3. Automatic % gated annotation centered inside the polygon centroid.
    let centroid = polygon_centroid(&poly).unwrap_or(poly[0]);
    let pct_line = if cfg.show_counts {
        format!("{gated_pct:.1}% ({gated_events}/{total_events})")
    } else {
        format!("{gated_pct:.1}%")
    };
    let ann_text = match cfg.gate_name.as_deref().map(str::trim) {
        Some(name) if !name.is_empty() => format!("{name}\n{pct_line}"),
        _ => pct_line,
    };
    let pill_bg = theme_pick(
        theme,
        Color::rgba(0.10, 0.12, 0.16, 0.80),
        Color::rgba(1.0, 1.0, 1.0, 0.84),
    );
    ax.annotations.push(AnnotationSpec {
        text: ann_text,
        x: centroid[0],
        y: centroid[1],
        color: Some(theme_text_color(theme)),
        font_size: Some(bio_clean_pos(cfg.label_fontsize, 8.8)),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Bold,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(pill_bg),
        bbox_edgecolor: Some(gate_edge.with_alpha(0.65)),
        bbox_pad: 3.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
    });

    // 4. Optional Logicle decade ticks when Logicle transforms are active.
    for (tr, ticks_slot, labels_slot) in [
        (&x_tr, &mut ax.config.xticks, &mut ax.config.xticklabels),
        (&y_tr, &mut ax.config.yticks, &mut ax.config.yticklabels),
    ] {
        if let Some(tr) = tr
            && ticks_slot.is_none()
        {
            let (ticks, labels) = logicle_decade_ticks(tr);
            *ticks_slot = Some(ticks);
            *labels_slot = Some(labels);
        }
    }

    Ok(CytometryGateResult {
        total_events,
        gated_events,
        gated_pct,
        centroid,
        inside_mask,
    })
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::FigureSpec;

    fn fresh_axes() -> (AxesSpec, Theme) {
        let fig = FigureSpec::subplots(1, 1);
        (fig.axes[0].clone(), fig.theme)
    }

    // -----------------------------------------------------------------------
    // Logicle biexponential transform tests
    // -----------------------------------------------------------------------

    #[test]
    fn logicle_roundtrip_accuracy_below_1e_8() {
        let param_sets = [
            LogicleParams::default(),
            LogicleParams::new(262_144.0, 4.5, 0.5, 0.0),
            LogicleParams::new(262_144.0, 4.5, 0.5, 0.5),
            LogicleParams::new(10_000.0, 4.0, 0.75, 0.0),
            LogicleParams::new(1_000_000.0, 5.0, 0.0, 0.0),
            LogicleParams::new(65_536.0, 4.5, 1.0, 0.25),
        ];

        let raw_values = [
            -2500.0, -500.0, -50.0, -1.0, -1e-4, 0.0, 1e-4, 1.0, 25.0, 500.0, 5000.0, 50_000.0,
            262_144.0,
        ];

        for params in &param_sets {
            let tr = LogicleTransform::new(params).expect("valid logicle params");

            // Zero maps identically to x1 = (W + A) / (M + A), and T maps to 1.0.
            let y_zero = logicle_forward(0.0, params);
            let expected_x1 = (params.w + params.a) / (params.m + params.a);
            assert!(
                (y_zero - expected_x1).abs() < 1e-12,
                "zero mismatch: {y_zero} vs {expected_x1}"
            );
            assert!((logicle_inverse(y_zero, params)).abs() < 1e-12);

            let y_top = logicle_forward(params.t, params);
            assert!(
                (y_top - 1.0).abs() < 1e-10,
                "top-of-scale mismatch: {y_top} vs 1.0"
            );
            assert!((logicle_inverse(1.0, params) - params.t).abs() < 1e-7);

            // Strictly monotone and accurate roundtrip across negative/zero/positive intensities.
            let mut prev_y = f64::NEG_INFINITY;
            for &x in &raw_values {
                let y = tr.forward(x);
                assert!(y.is_finite(), "forward({x}) not finite for {params:?}");
                assert!(y > prev_y, "logicle_forward must be strictly increasing");
                prev_y = y;

                let x_back = tr.inverse(y);
                let abs_err = (x_back - x).abs();
                let rel_err = abs_err / (1.0 + x.abs());
                assert!(
                    rel_err < 1e-9,
                    "roundtrip error too large for x={x} ({params:?}): got {x_back}, rel_err={rel_err}"
                );

                // Verify inverse -> forward roundtrip as well (< 1e-8).
                let y_back = logicle_forward(x_back, params);
                assert!(
                    (y_back - y).abs() < 1e-8,
                    "display roundtrip error: {y_back} vs {y}"
                );
            }
        }
    }

    #[test]
    fn logicle_handles_non_finite_and_invalid_params_safely() {
        let p = LogicleParams::default();
        assert!(logicle_forward(f64::NAN, &p).is_nan());
        assert!(logicle_inverse(f64::NAN, &p).is_nan());
        assert!(logicle_forward(f64::INFINITY, &p).is_infinite());
        assert!(logicle_inverse(f64::NEG_INFINITY, &p).is_infinite());

        let bad = LogicleParams::new(-100.0, 4.5, 0.5, 0.0);
        assert!(LogicleTransform::new(&bad).is_err());
        assert!(logicle_forward(100.0, &bad).is_nan());
        assert!(logicle_inverse(0.5, &bad).is_nan());

        // Domain validation matches scale.rs (2*W < M and W + A < M).
        assert!(LogicleTransform::new(&LogicleParams::new(262_144.0, 4.5, 2.5, 1.0)).is_err());
        assert!(LogicleTransform::new(&LogicleParams::new(262_144.0, 4.5, 0.5, 4.0)).is_err());

        // Large |x| does not overflow/diverge and matches scale.rs bit-for-bit.
        let tr = LogicleTransform::new(&p).unwrap();
        let scale = crate::scale::ScaleKind::logicle_default();
        for &x in &[-1e300, -1e100, -1e-14, 0.0, 4e-14, 5e-14, 1e100, 1e300] {
            let y_bio = tr.forward(x);
            let y_scale = crate::scale::scale_forward(x, &scale);
            assert!(y_bio.is_finite(), "forward({x}) not finite");
            assert_eq!(y_bio.to_bits(), y_scale.to_bits());
        }
        assert!(tr.forward(4e-14) <= tr.forward(5e-14));
        assert!(tr.forward(f64::MAX).is_finite());
        assert!(tr.forward(-f64::MAX).is_finite());
    }

    #[test]
    fn point_in_polygon_cytometry_diagonal_tiny_and_huge_coords() {
        // 1. Cytometry-scale [0, 262_144]^2 diagonal quad: exact boundary points must be inside.
        let cyto_quad = [
            [0.0, 0.0],
            [262_144.0, 131_072.0],
            [262_144.0, 262_144.0],
            [131_072.0, 262_144.0],
        ];
        for i in 0..cyto_quad.len() {
            let a = cyto_quad[i];
            let b = cyto_quad[(i + 1) % cyto_quad.len()];
            for &t in &[0.0, 0.1, 0.3, 1.0 / 3.0, 0.7, 0.9, 1.0] {
                let p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
                assert!(
                    point_in_polygon(p, &cyto_quad),
                    "missed diagonal boundary point {p:?} on edge {a:?}->{b:?}"
                );
            }
        }
        assert!(point_in_polygon([150_000.0, 150_000.0], &cyto_quad));
        assert!(!point_in_polygon([200_000.0, 50_000.0], &cyto_quad));

        // 2. Tiny polygon (side 1e-9): fixed 1e-11 eps must NOT inflate outside points as inside.
        let tiny = [[0.0, 0.0], [1e-9, 0.0], [1e-9, 1e-9], [0.0, 1e-9]];
        assert!(point_in_polygon([0.5e-9, 0.5e-9], &tiny));
        assert!(point_in_polygon([0.5e-9, 0.0], &tiny));
        assert!(!point_in_polygon([1.05e-9, 0.5e-9], &tiny));
        assert!(!point_in_polygon([0.5e-9, -1e-11], &tiny));

        // 3. Large coordinates (>= 1e155 and opposite-sign near f64::MAX) must not overflow.
        let huge = [[0.0, 0.0], [1e200, 0.0], [1e200, 1e200], [0.0, 1e200]];
        assert!(point_in_polygon([0.5e200, 0.5e200], &huge));
        assert!(point_in_polygon([1e200, 0.5e200], &huge));
        assert!(!point_in_polygon([1.5e200, 0.5e200], &huge));

        let extreme = [
            [-1e308, -1e308],
            [1e308, -1e308],
            [1e308, 1e308],
            [-1e308, 1e308],
        ];
        assert!(point_in_polygon([0.0, 0.0], &extreme));
        assert!(point_in_polygon([1e308, 0.0], &extreme));
        assert!(!point_in_polygon([1.5e308, 0.0], &extreme));
    }

    #[test]
    fn polygon_centroid_offset_tiny_and_closed_degenerate() {
        // 1. Offset 10x10 L-shaped gate at [1e8, 1e8] avoids catastrophic cancellation.
        let ox = 1e8;
        let oy = 1e8;
        let offset_l = [
            [ox, oy],
            [ox + 10.0, oy],
            [ox + 10.0, oy + 2.0],
            [ox + 2.0, oy + 2.0],
            [ox + 2.0, oy + 10.0],
            [ox, oy + 10.0],
        ];
        let c = polygon_centroid(&offset_l).expect("centroid exists");
        let expected = 29.0 / 9.0;
        assert!(
            ((c[0] - ox) - expected).abs() < 1e-6,
            "offset centroid x lost precision: got {}, expected {}",
            c[0] - ox,
            expected
        );
        assert!(
            ((c[1] - oy) - expected).abs() < 1e-6,
            "offset centroid y lost precision: got {}, expected {}",
            c[1] - oy,
            expected
        );

        // 2. Small L-shaped polygon (side 1e-8) uses true shoelace area centroid, not vertex mean.
        let s = 1e-9;
        let tiny_l = [
            [0.0, 0.0],
            [10.0 * s, 0.0],
            [10.0 * s, 2.0 * s],
            [2.0 * s, 2.0 * s],
            [2.0 * s, 10.0 * s],
            [0.0, 10.0 * s],
        ];
        let ct = polygon_centroid(&tiny_l).expect("tiny centroid exists");
        assert!(
            (ct[0] - expected * s).abs() < 1e-18,
            "tiny polygon fell back to vertex mean: got {}, expected {}",
            ct[0],
            expected * s
        );

        // 3. Explicitly closed degenerate collinear polygon does not double-count closing vertex.
        let closed_line = [[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [0.0, 0.0]];
        let cl = polygon_centroid(&closed_line).expect("degenerate centroid exists");
        assert!((cl[0] - 2.0).abs() < 1e-12, "got {}", cl[0]);
        assert!(cl[1].abs() < 1e-12, "got {}", cl[1]);
    }

    #[test]
    fn oncoprint_sort_bounds_safety_cooccurring_bitmask_and_cna_stacking() {
        // 1. Out-of-bounds gene_order and ragged rows never panic.
        let ragged = vec![
            vec![vec![AlterationKind::Missense], vec![]],
            vec![vec![AlterationKind::Amplification]],
        ];
        let order = sort_oncoprint_samples(&ragged, &[0, 99, 1, 5], 4);
        assert_eq!(order.len(), 4);
        let mut sorted_check = order.clone();
        sorted_check.sort_unstable();
        assert_eq!(sorted_check, vec![0, 1, 2, 3]);
        assert_eq!(order[0], 0); // Sample 0 altered in both gene 0 and gene 1.

        // 2. Secondary sort groups co-occurring alteration combinations by full bitmask.
        let cooccur = vec![vec![
            vec![AlterationKind::Amplification],
            vec![AlterationKind::Amplification, AlterationKind::Missense],
            vec![AlterationKind::Amplification, AlterationKind::Truncating],
            vec![AlterationKind::Amplification],
            vec![AlterationKind::Amplification, AlterationKind::Truncating],
        ]];
        let co_order = sort_oncoprint_samples(&cooccur, &[0], 5);
        // [Amp+Trunc] (2, 4) > [Amp+Missense] (1) > [Amp] (0, 3).
        assert_eq!(co_order, vec![2, 4, 1, 0, 3]);

        // 3. CNA sub-rect stacking order is priority-sorted regardless of input Vec order.
        let (mut ax_a, theme) = fresh_axes();
        let (mut ax_b, _) = fresh_axes();
        let mat_a = vec![vec![vec![
            AlterationKind::Amplification,
            AlterationKind::DeepDeletion,
        ]]];
        let mat_b = vec![vec![vec![
            AlterationKind::DeepDeletion,
            AlterationKind::Amplification,
        ]]];
        apply_oncoprint(
            &mut ax_a,
            &["MYC"],
            &["S0"],
            &mat_a,
            &OncoPrintConfig::default(),
            &theme,
        )
        .unwrap();
        apply_oncoprint(
            &mut ax_b,
            &["MYC"],
            &["S0"],
            &mat_b,
            &OncoPrintConfig::default(),
            &theme,
        )
        .unwrap();
        assert_eq!(ax_a.patches, ax_b.patches);
    }

    // -----------------------------------------------------------------------
    // Point-in-polygon tests
    // -----------------------------------------------------------------------

    #[test]
    fn point_in_polygon_convex_concave_boundary_and_edge_cases() {
        // Convex square [0, 2] x [0, 2].
        let square = [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        assert!(point_in_polygon([1.0, 1.0], &square));
        assert!(point_in_polygon([0.0, 0.0], &square)); // vertex
        assert!(point_in_polygon([1.0, 0.0], &square)); // bottom edge
        assert!(point_in_polygon([2.0, 1.5], &square)); // right edge
        assert!(!point_in_polygon([-0.01, 1.0], &square));
        assert!(!point_in_polygon([2.01, 1.0], &square));
        assert!(!point_in_polygon([f64::NAN, 1.0], &square));

        // Concave L-shape: [0,3]x[0,3] minus top-right [1,3]x[1,3].
        let l_shape = [
            [0.0, 0.0],
            [3.0, 0.0],
            [3.0, 1.0],
            [1.0, 1.0],
            [1.0, 3.0],
            [0.0, 3.0],
        ];
        assert!(point_in_polygon([0.5, 0.5], &l_shape));
        assert!(point_in_polygon([2.5, 0.5], &l_shape));
        assert!(point_in_polygon([0.5, 2.5], &l_shape));
        assert!(!point_in_polygon([2.0, 2.0], &l_shape)); // inside concave cutout
        assert!(point_in_polygon([1.0, 1.0], &l_shape)); // inner reflex corner

        // Degenerate / invalid polygons never panic.
        assert!(!point_in_polygon([0.0, 0.0], &[]));
        assert!(!point_in_polygon([0.0, 0.0], &[[0.0, 0.0], [1.0, 1.0]]));
        assert!(!point_in_polygon(
            [0.5, 0.5],
            &[[0.0, 0.0], [f64::NAN, 0.0], [0.0, 1.0]]
        ));
    }

    // -----------------------------------------------------------------------
    // 1. Waterfall plot tests
    // -----------------------------------------------------------------------

    #[test]
    fn waterfall_sorts_colors_and_emits_recist_thresholds() {
        let (mut ax, theme) = fresh_axes();
        let entries = vec![
            WaterfallEntry::new("P01", -100.0),
            WaterfallEntry::new("P02", 42.0),
            WaterfallEntry::new("P03", -45.0),
            WaterfallEntry::new("P04", 5.0),
            WaterfallEntry::new("P05", f64::NAN), // gracefully skipped
            WaterfallEntry::new("P06", -15.0).with_response(RecistResponse::ProgressiveDisease),
        ];

        let layout = apply_waterfall(&mut ax, &entries, &WaterfallConfig::default(), &theme)
            .expect("waterfall succeeds");

        // Descending order: P02 (+42), P04 (+5), P06 (-15), P03 (-45), P01 (-100).
        assert_eq!(layout.sorted_indices, vec![1, 3, 5, 2, 0]);
        assert_eq!(layout.cr_count, 1);
        assert_eq!(layout.pr_count, 1);
        assert_eq!(layout.sd_count, 1);
        assert_eq!(layout.pd_count, 2);
        assert!((layout.orr_pct - 40.0).abs() < 1e-9);
        assert!((layout.dcr_pct - 60.0).abs() < 1e-9);

        // 4 bar series (CR/PR/SD/PD) + 3 HLines (0%, +20%, -30%) + 2 threshold annotations.
        assert_eq!(ax.series.len(), 4);
        let hline_ys: Vec<f64> = ax
            .patches
            .iter()
            .filter_map(|p| match p {
                PatchSpec::HLine { y, .. } => Some(*y),
                _ => None,
            })
            .collect();
        assert!(hline_ys.contains(&0.0));
        assert!(hline_ys.contains(&20.0));
        assert!(hline_ys.contains(&-30.0));
        assert_eq!(ax.annotations.len(), 2);
    }

    // -----------------------------------------------------------------------
    // 2. Swimmer plot tests
    // -----------------------------------------------------------------------

    #[test]
    fn swimmer_sorts_emits_ongoing_arrows_and_milestones() {
        let (mut ax, theme) = fresh_axes();
        let patients = vec![
            SwimmerPatient::new("PT-01", 14.5)
                .with_cohort("Arm A")
                .with_ongoing(true)
                .with_event(3.2, SwimmerEventKind::ResponseOnset)
                .with_event(9.0, SwimmerEventKind::CompleteResponse),
            SwimmerPatient::new("PT-02", 6.0)
                .with_cohort("Arm B")
                .with_event(5.5, SwimmerEventKind::Progression),
            SwimmerPatient::new("PT-03", 21.0)
                .with_cohort("Arm A")
                .with_ongoing(true)
                .with_event(4.0, SwimmerEventKind::ResponseOnset),
            SwimmerPatient::new("PT-BAD", -3.0), // gracefully skipped
        ];

        let layout = apply_swimmer(&mut ax, &patients, &SwimmerConfig::default(), &theme)
            .expect("swimmer succeeds");

        // Ascending y so longest bar (PT-03, 21.0) is on top lane.
        assert_eq!(layout.sorted_indices, vec![1, 0, 2]);
        assert_eq!(layout.cohorts, vec!["Arm B", "Arm A"]);
        assert_eq!(layout.ongoing_count, 2);
        assert!((layout.max_end_time - 21.0).abs() < 1e-12);

        let arrows = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Arrow { .. }))
            .count();
        assert_eq!(arrows, 2);

        let bar_series = ax
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Bar {
                        horizontal: true,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(bar_series, 2);

        let scatter_series = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
            .count();
        assert_eq!(scatter_series, 3); // ResponseOnset, CompleteResponse, Progression
    }

    // -----------------------------------------------------------------------
    // 3. OncoPrint / Comut tests
    // -----------------------------------------------------------------------

    #[test]
    fn oncoprint_memosort_layered_glyphs_and_frequency_labels() {
        let (mut ax, theme) = fresh_axes();
        let genes = ["KRAS", "TP53", "EGFR"];
        let samples = ["S0", "S1", "S2", "S3", "S4"];

        // TP53 altered in 4/5 (80%), EGFR in 2/5 (40%), KRAS in 1/5 (20%).
        // S2 has BOTH Amplification + Missense in TP53 -> layered CNA + SNV glyphs!
        let alterations = vec![
            // KRAS (1/5): S4
            vec![
                vec![],
                vec![],
                vec![],
                vec![],
                vec![AlterationKind::Missense],
            ],
            // TP53 (4/5): S0, S1, S2, S3
            vec![
                vec![AlterationKind::Truncating],
                vec![AlterationKind::DeepDeletion],
                vec![AlterationKind::Amplification, AlterationKind::Missense],
                vec![AlterationKind::Splice],
                vec![],
            ],
            // EGFR (2/5): S1, S4
            vec![
                vec![],
                vec![AlterationKind::Amplification],
                vec![],
                vec![],
                vec![AlterationKind::Amplification],
            ],
        ];

        let layout = apply_oncoprint(
            &mut ax,
            &genes,
            &samples,
            &alterations,
            &OncoPrintConfig::default(),
            &theme,
        )
        .expect("oncoprint succeeds");

        // Gene order by descending frequency: TP53 (1), EGFR (2), KRAS (0).
        assert_eq!(layout.gene_order, vec![1, 2, 0]);
        assert!((layout.gene_frequencies[0] - 0.8).abs() < 1e-12);
        assert!((layout.gene_frequencies[1] - 0.4).abs() < 1e-12);
        assert!((layout.gene_frequencies[2] - 0.2).abs() < 1e-12);

        // MemoSort mutual exclusivity:
        // S1 has TP53+EGFR -> must come first;
        // then S2 (TP53 amp > trunc > splice), S0 (TP53 trunc), S3 (TP53 splice);
        // finally S4 (no TP53, has EGFR+KRAS).
        assert_eq!(layout.sample_order, vec![1, 2, 0, 3, 4]);
        assert!((layout.altered_sample_fraction - 1.0).abs() < 1e-12);

        // 15 background tiles + 8 alteration rects (including both amp + missense in TP53/S2).
        let rect_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Rect { .. }))
            .count();
        assert_eq!(rect_count, 15 + 8);

        // Right-side frequency labels: "80%", "40%", "20%".
        let ann_texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert_eq!(ann_texts, vec!["80%", "40%", "20%"]);
    }

    #[test]
    fn oncoprint_memosort_handles_many_genes_without_overflow() {
        // 70 genes (> 64 bits) to verify exact lexicographic memoSort never overflows.
        let n_genes = 70;
        let n_samples = 4;
        let mut mat = vec![vec![Vec::new(); n_samples]; n_genes];
        mat[69][2].push(AlterationKind::Missense);
        mat[0][3].push(AlterationKind::Amplification);
        let gene_order: Vec<usize> = (0..n_genes).collect();
        let sample_order = sort_oncoprint_samples(&mat, &gene_order, n_samples);
        assert_eq!(sample_order[0], 3);
        assert_eq!(sample_order[1], 2);
    }

    // -----------------------------------------------------------------------
    // 4. Ramachandran plot tests
    // -----------------------------------------------------------------------

    #[test]
    fn ramachandran_classifies_regions_and_emits_polygons_and_crosshairs() {
        let (mut ax, theme) = fresh_axes();
        let residues = vec![
            RamachandranResidue::new(-63.0, -43.0),  // alpha_R favored
            RamachandranResidue::new(-139.0, 135.0), // beta favored
            RamachandranResidue::new(57.0, 47.0),    // alpha_L favored
            RamachandranResidue::new(-140.0, 40.0),  // allowed bridge
            RamachandranResidue::new(120.0, -120.0).with_label("GLY 88"), // outlier
            RamachandranResidue::new(f64::NAN, 10.0), // skipped
        ];

        let layout = apply_ramachandran(&mut ax, &residues, &RamachandranConfig::default(), &theme)
            .expect("ramachandran succeeds");

        assert_eq!(layout.favored_count, 3);
        assert_eq!(layout.allowed_count, 1);
        assert_eq!(layout.outlier_count, 1);
        assert_eq!(layout.total_valid, 5);
        assert_eq!(layout.classifications[0], Some(RamachandranClass::Favored));
        assert_eq!(layout.classifications[3], Some(RamachandranClass::Allowed));
        assert_eq!(layout.classifications[4], Some(RamachandranClass::Outlier));
        assert_eq!(layout.classifications[5], None);

        assert_eq!(ax.config.xlim, Some((-180.0, 180.0)));
        assert_eq!(ax.config.ylim, Some((-180.0, 180.0)));
        assert_eq!(ax.config.aspect, Some(1.0));

        // 4 allowed + 3 favored polygons + 2 crosshairs (phi=0, psi=0).
        let poly_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Polygon { .. }))
            .count();
        assert_eq!(poly_count, 7);
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::VLine { x, .. } if *x == 0.0))
        );
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::HLine { y, .. } if *y == 0.0))
        );
        assert_eq!(ax.series.len(), 3); // Favored, Allowed, Outlier scatter series
    }

    // -----------------------------------------------------------------------
    // 5. Circos ideogram tests
    // -----------------------------------------------------------------------

    #[test]
    fn circos_emits_ideograms_tracks_and_bezier_ribbons() {
        let (mut ax, theme) = fresh_axes();
        let chroms = vec![
            ChromosomeSpec::new("chr1", 250_000_000.0).with_bands(vec![Cytoband {
                start: 50_000_000.0,
                end: 110_000_000.0,
                name: Some("p21".to_string()),
                color: None,
            }]),
            ChromosomeSpec::new("chr2", 240_000_000.0),
            ChromosomeSpec::new("chr3", 198_000_000.0),
        ];

        let scatter_track = CircosTrackSpec::new(
            CircosTrackKind::Scatter,
            0.76,
            0.86,
            vec![
                CircosTrackPoint::new(0, 40_000_000.0, 0.2),
                CircosTrackPoint::new(0, 160_000_000.0, 0.85),
                CircosTrackPoint::new(1, 100_000_000.0, 0.5),
                CircosTrackPoint::new(2, 90_000_000.0, 0.95),
            ],
        );
        let bar_track = CircosTrackSpec::new(
            CircosTrackKind::Bar,
            0.62,
            0.72,
            vec![
                CircosTrackPoint::new(0, 80_000_000.0, 1.0),
                CircosTrackPoint::new(1, 140_000_000.0, 2.5),
                CircosTrackPoint::new(2, 120_000_000.0, 1.8),
            ],
        );
        let ribbons = vec![
            SyntenyRibbon::new(
                0,
                20_000_000.0,
                60_000_000.0,
                1,
                100_000_000.0,
                150_000_000.0,
            ),
            SyntenyRibbon {
                inverted: true,
                ..SyntenyRibbon::new(
                    1,
                    30_000_000.0,
                    70_000_000.0,
                    2,
                    50_000_000.0,
                    110_000_000.0,
                )
            },
        ];

        let layout = apply_circos_ideogram(
            &mut ax,
            &chroms,
            &[scatter_track, bar_track],
            &ribbons,
            &CircosConfig::default(),
            &theme,
        )
        .expect("circos succeeds");

        assert_eq!(layout.arcs.len(), 3);
        assert_eq!(layout.ribbon_count, 2);
        assert!(layout.track_point_count >= 6);
        assert_eq!(ax.config.aspect, Some(1.0));
        assert!(ax.annotations.iter().any(|a| a.text == "chr1"));
        assert!(ax.annotations.iter().any(|a| a.text == "chr2"));
        assert!(ax.annotations.iter().any(|a| a.text == "chr3"));

        // Verify ribbon polygons + ideogram arcs + cytoband + radial bars exist.
        let poly_count = ax
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Polygon { .. }))
            .count();
        assert!(poly_count >= 2 + 3 + 1 + 2);
    }

    // -----------------------------------------------------------------------
    // 6. Cytometry gate tests
    // -----------------------------------------------------------------------

    #[test]
    fn cytometry_gate_counts_logicle_events_and_annotates_centroid() {
        let (mut ax, theme) = fresh_axes();
        let params = LogicleParams::default();

        // 4 events: 2 inside gate (high CD4, low CD8), 2 outside, plus 1 NaN.
        let raw_x = [50_000.0, 80_000.0, 10.0, -50.0, f64::NAN];
        let raw_y = [50.0, 120.0, 40_000.0, 80_000.0, 100.0];

        // Gate polygon defined in raw coordinates and transformed with logicle.
        let gate_raw = [
            [10_000.0, -200.0],
            [200_000.0, -200.0],
            [200_000.0, 1_000.0],
            [10_000.0, 1_000.0],
        ];

        let cfg = CytometryGateConfig {
            gate_name: Some("CD4+".to_string()),
            x_logicle: Some(params),
            y_logicle: Some(params),
            transform_gate_vertices: true,
            show_counts: true,
            ..CytometryGateConfig::default()
        };

        let res = apply_cytometry_gate(&mut ax, &raw_x, &raw_y, &gate_raw, &cfg, &theme)
            .expect("cytometry gate succeeds");

        assert_eq!(res.total_events, 4);
        assert_eq!(res.gated_events, 2);
        assert!((res.gated_pct - 50.0).abs() < 1e-9);
        assert_eq!(res.inside_mask, vec![true, true, false, false, false]);

        // Gate polygon patch + closed border line + centroid annotation with "50.0%".
        assert!(
            ax.patches
                .iter()
                .any(|p| matches!(p, PatchSpec::Polygon { .. }))
        );
        assert!(
            ax.series
                .iter()
                .any(|s| matches!(s, SeriesSpec::Line { .. }))
        );
        assert_eq!(ax.annotations.len(), 1);
        assert!(ax.annotations[0].text.contains("CD4+"));
        assert!(ax.annotations[0].text.contains("50.0%"));
        assert!(ax.annotations[0].text.contains("2/4"));
        assert!(ax.config.xticks.is_some());
        assert!(ax.config.yticks.is_some());
    }

    #[test]
    fn all_emitters_handle_empty_inputs_gracefully() {
        let theme = Theme::ultraplot();

        let (mut ax1, _) = fresh_axes();
        let w = apply_waterfall(&mut ax1, &[], &WaterfallConfig::default(), &theme).unwrap();
        assert!(w.sorted_indices.is_empty());

        let (mut ax2, _) = fresh_axes();
        let s = apply_swimmer(&mut ax2, &[], &SwimmerConfig::default(), &theme).unwrap();
        assert!(s.sorted_indices.is_empty());

        let (mut ax3, _) = fresh_axes();
        let o =
            apply_oncoprint(&mut ax3, &[], &[], &[], &OncoPrintConfig::default(), &theme).unwrap();
        assert!(o.gene_order.is_empty());

        let (mut ax4, _) = fresh_axes();
        let r = apply_ramachandran(&mut ax4, &[], &RamachandranConfig::default(), &theme).unwrap();
        assert_eq!(r.total_valid, 0);

        let (mut ax5, _) = fresh_axes();
        let c = apply_circos_ideogram(&mut ax5, &[], &[], &[], &CircosConfig::default(), &theme)
            .unwrap();
        assert!(c.arcs.is_empty());

        let (mut ax6, _) = fresh_axes();
        let gate = [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]];
        let g = apply_cytometry_gate(
            &mut ax6,
            &[],
            &[],
            &gate,
            &CytometryGateConfig::default(),
            &theme,
        )
        .unwrap();
        assert_eq!(g.total_events, 0);
        assert_eq!(g.gated_events, 0);
        assert_eq!(g.gated_pct, 0.0);
    }
}
