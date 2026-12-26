//! Pure-Rust cartographic primitives: great-circle geodesic routes, Tissot's indicatrices,
//! crisp two-tone cartographic North arrows, and latitude-aware geodesic map scalebars.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], [`AnnotationSpec`], and
//! transparent borderless [`InsetSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, Typst,
//! and interactive HTML render identically.

use crate::CoreError;
use crate::spec::{
    AnnotationSpec, AxesProjection, AxesSpec, InsetSpec, PatchSpec, SeriesSpec, StepMode,
};
use plotato_geo::{
    GeoProjection, geodesic_arc, haversine_km, inverse_project_lonlat, project_lonlat_shifted,
    projection_extent_bounds, tissot_circle,
};
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// 1. Great-Circle Geodesic Routes
// ---------------------------------------------------------------------------

/// Configuration for [`apply_great_circle`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GreatCircleConfig {
    /// Number of slerp samples along the geodesic (default `128`).
    pub n_points: usize,
    /// Optional stroke color (defaults to next theme color cycle entry).
    pub color: Option<Color>,
    /// Line stroke width in pt (default `1.8`).
    pub linewidth: f64,
    /// Line dash style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label (attached only to the first emitted segment to prevent duplicates).
    pub label: Option<String>,
    /// Number of directional arrowheads placed along the geodesic (`0` disables; default `1`).
    pub arrows: usize,
    /// Directional arrowhead length in pt (default `7.5`).
    pub arrow_head_length: f64,
    /// Directional arrowhead width in pt (default `5.5`).
    pub arrow_head_width: f64,
    /// Whether to draw markers at origin and destination endpoints (default `true`).
    pub show_endpoints: bool,
    /// Endpoint marker shape (default [`MarkerShape::Circle`]).
    pub endpoint_marker: MarkerShape,
    /// Endpoint marker area in pt^2 (default `28.0`).
    pub endpoint_size: f64,
    /// Optional override color for endpoint markers (defaults to route stroke color).
    pub endpoint_color: Option<Color>,
    /// Optional zorder override.
    pub zorder: Option<i32>,
}

impl Default for GreatCircleConfig {
    fn default() -> Self {
        Self {
            n_points: 128,
            color: None,
            linewidth: 1.8,
            linestyle: LineStyle::Solid,
            alpha: 0.95,
            label: None,
            arrows: 1,
            arrow_head_length: 7.5,
            arrow_head_width: 5.5,
            show_endpoints: true,
            endpoint_marker: MarkerShape::Circle,
            endpoint_size: 28.0,
            endpoint_color: None,
            zorder: None,
        }
    }
}

/// Emit an antimeridian-safe spherical great-circle geodesic between `(lon0, lat0)` and
/// `(lon1, lat1)` into `ax` as `SeriesSpec::Line` segment(s), optional shaftless
/// `PatchSpec::Arrow` directional arrowhead(s), and optional endpoint markers.
///
/// Returns the geodesic distance in kilometers (`haversine_km`).
pub fn apply_great_circle(
    ax: &mut AxesSpec,
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    cfg: &GreatCircleConfig,
    theme: &Theme,
) -> Result<f64, CoreError> {
    validate_lonlat(lon0, lat0, "great_circle start")?;
    validate_lonlat(lon1, lat1, "great_circle end")?;

    let dist_km = haversine_km(lon0, lat0, lon1, lat1);
    let segments = geodesic_arc(lon0, lat0, lon1, lat1, cfg.n_points.max(2));
    if segments.is_empty() {
        return Err(CoreError::InvalidSpec(
            "great_circle produced no geodesic segments".to_string(),
        ));
    }

    let color = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        theme.line_width
    };
    let base_zorder = cfg.zorder.unwrap_or_else(|| ax.series.len() as i32 + 5);

    for (seg_idx, seg) in segments.iter().enumerate() {
        if seg.len() < 2 {
            continue;
        }
        let x: Vec<f64> = seg.iter().map(|&(lon, _)| lon).collect();
        let y: Vec<f64> = seg.iter().map(|&(_, lat)| lat).collect();
        ax.series.push(SeriesSpec::Line {
            x,
            y,
            label: if seg_idx == 0 {
                cfg.label.clone()
            } else {
                None
            },
            color,
            linewidth: lw,
            linestyle: cfg.linestyle,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha,
            step: StepMode::None,
            zorder: base_zorder,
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

    // Place evenly spaced shaftless directional arrowheads along total arc length.
    if cfg.arrows > 0 && dist_km > 1e-6 {
        let mut seg_cum: Vec<Vec<f64>> = Vec::with_capacity(segments.len());
        let mut total_len = 0.0f64;
        for seg in &segments {
            let mut cum = Vec::with_capacity(seg.len());
            cum.push(total_len);
            for w in seg.windows(2) {
                total_len += (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
                cum.push(total_len);
            }
            seg_cum.push(cum);
        }

        if total_len > 1e-9 {
            let arrow_col = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
            let head_len = cfg.arrow_head_length.max(2.0);
            let head_w = cfg.arrow_head_width.max(1.5);
            for k in 0..cfg.arrows {
                let frac = (k + 1) as f64 / (cfg.arrows + 1) as f64;
                let target_s = frac * total_len;
                if let Some((tail, tip)) = sample_tangent_pair(&segments, &seg_cum, target_s) {
                    ax.patches.push(PatchSpec::Arrow {
                        x: tip.0,
                        y: tip.1,
                        xytext: [tail.0, tail.1],
                        text: None,
                        color: arrow_col,
                        linewidth: 0.0, // shaftless directional arrowhead
                        head_length: head_len,
                        head_width: head_w,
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
            }
        }
    }

    if cfg.show_endpoints && cfg.endpoint_marker != MarkerShape::None {
        let ep_col = cfg.endpoint_color.unwrap_or(color);
        let ep_area = if cfg.endpoint_size.is_finite() && cfg.endpoint_size > 0.0 {
            cfg.endpoint_size
        } else {
            28.0
        };
        ax.series.push(SeriesSpec::Scatter {
            x: vec![normalize_lon(lon0), normalize_lon(lon1)],
            y: vec![lat0, lat1],
            sizes: vec![ep_area],
            color: ep_col,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: cfg.endpoint_marker,
            edgecolor: Some(ax.config.facecolor.unwrap_or(theme.axes_facecolor)),
            edgewidth: 0.9,
            alpha,
            label: None,
            zorder: base_zorder + 1,
            source_len: None,
            source_indices: None,
        });
    }

    Ok(dist_km)
}

fn sample_tangent_pair(
    segments: &[Vec<(f64, f64)>],
    seg_cum: &[Vec<f64>],
    target_s: f64,
) -> Option<((f64, f64), (f64, f64))> {
    for (seg, cum) in segments.iter().zip(seg_cum.iter()) {
        if seg.len() < 2 {
            continue;
        }
        let s_start = *cum.first()?;
        let s_end = *cum.last()?;
        if target_s >= s_start && target_s <= s_end && s_end > s_start + 1e-12 {
            for i in 0..seg.len() - 1 {
                let s0 = cum[i];
                let s1 = cum[i + 1];
                if target_s >= s0 && target_s <= s1 && s1 > s0 + 1e-12 {
                    let t = ((target_s - s0) / (s1 - s0)).clamp(0.0, 1.0);
                    let p0 = seg[i];
                    let p1 = seg[i + 1];
                    let tip = (p0.0 + t * (p1.0 - p0.0), p0.1 + t * (p1.1 - p0.1));
                    let dx = p1.0 - p0.0;
                    let dy = p1.1 - p0.1;
                    let seg_len = dx.hypot(dy);
                    if seg_len <= 1e-12 {
                        continue;
                    }
                    let step = (seg_len * 0.25).min(0.5);
                    let tail = (tip.0 - (dx / seg_len) * step, tip.1 - (dy / seg_len) * step);
                    return Some((tail, tip));
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// 2. Tissot's Indicatrix Circles
// ---------------------------------------------------------------------------

/// Configuration for [`apply_tissot`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TissotConfig {
    /// Number of vertices sampled around each spherical circle (default `64`).
    pub n_points: usize,
    /// Optional fill color (defaults to next theme cycle color).
    pub facecolor: Option<Color>,
    /// Optional outline stroke color (defaults to `facecolor`).
    pub edgecolor: Option<Color>,
    /// Outline stroke width in pt (default `0.9`).
    pub edgewidth: f64,
    /// Opacity in `[0.0, 1.0]` (default `0.38`).
    pub alpha: f32,
    /// Optional hatch pattern (default [`HatchPattern::None`]).
    pub hatch: HatchPattern,
}

impl Default for TissotConfig {
    fn default() -> Self {
        Self {
            n_points: 64,
            facecolor: None,
            edgecolor: None,
            edgewidth: 0.9,
            alpha: 0.38,
            hatch: HatchPattern::None,
        }
    }
}

/// Emit Tissot's indicatrix spherical circles of true geodesic radius `radius_km` centered at
/// each `(lons[i], lats[i])` into `ax` as [`PatchSpec::Polygon`] patches.
///
/// Automatically splits circles that straddle the map's cut meridian (`center_lon ± 180°`) and
/// skips back-hemisphere circles on orthographic globes. Returns the number of polygon patches
/// emitted.
pub fn apply_tissot(
    ax: &mut AxesSpec,
    lons: &[f64],
    lats: &[f64],
    radius_km: f64,
    cfg: &TissotConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    if lons.len() != lats.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "tissot lons.len() ({}) != lats.len() ({})",
            lons.len(),
            lats.len()
        )));
    }
    if !radius_km.is_finite() || radius_km <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "tissot radius_km must be finite and > 0, got {radius_km}"
        )));
    }

    let facecolor = cfg.facecolor.unwrap_or_else(|| ax.next_cycle_color(theme));
    let edgecolor = cfg.edgecolor.or(Some(facecolor));
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth >= 0.0 {
        cfg.edgewidth
    } else {
        0.9
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let n_pts = cfg.n_points.max(12);

    let geo_ctx = match &ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } => Some((*projection, *center_lon)),
        _ => None,
    };

    let mut emitted = 0usize;
    for (&lon, &lat) in lons.iter().zip(lats.iter()) {
        validate_lonlat(lon, lat, "tissot center")?;
        let circle = tissot_circle(lon, lat, radius_km, n_pts);
        if circle.len() < 3 {
            continue;
        }

        if let Some((proj, center_lon)) = geo_ctx {
            let eff_center = proj.effective_center_lon(center_lon);
            // On orthographic/near-sided projections, skip circles with < 3 visible vertices.
            let visible_count = circle
                .iter()
                .filter(|&&(lo, la)| project_lonlat_shifted(lo, la, proj, center_lon).is_some())
                .count();
            if visible_count < 3 {
                continue;
            }

            let pieces = split_polygon_at_cut_meridian(&circle, eff_center);
            for piece in pieces {
                if piece.len() < 3 {
                    continue;
                }
                let points: Vec<[f64; 2]> = piece.into_iter().map(|(lo, la)| [lo, la]).collect();
                ax.patches.push(PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    hatch: cfg.hatch,
                    zorder: None,
                    exclude_from_bounds: false,
                });
                emitted += 1;
            }
        } else {
            let pieces = split_polygon_at_cut_meridian(&circle, 0.0);
            for piece in pieces {
                if piece.len() < 3 {
                    continue;
                }
                let points: Vec<[f64; 2]> = piece.into_iter().map(|(lo, la)| [lo, la]).collect();
                ax.patches.push(PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    hatch: cfg.hatch,
                    zorder: None,
                    exclude_from_bounds: false,
                });
                emitted += 1;
            }
        }
    }

    Ok(emitted)
}

/// Split a spherical polygon cleanly if it crosses the map cut meridian `center_lon ± 180°`.
fn split_polygon_at_cut_meridian(poly: &[(f64, f64)], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let shifted: Vec<(f64, f64)> = poly
        .iter()
        .map(|&(lon, lat)| (normalize_lon(lon - center_lon), lat))
        .collect();

    let wraps = shifted
        .iter()
        .enumerate()
        .any(|(i, &(lon_a, _))| (shifted[(i + 1) % shifted.len()].0 - lon_a).abs() > 180.0);
    if !wraps {
        return vec![poly.to_vec()];
    }

    // Unwrap vertices continuously into a single non-jumping longitude band, then clip to
    // [-180, 180] and the shifted copy (+360 or -360) before shifting back by +center_lon.
    let mut unwrapped = Vec::with_capacity(shifted.len());
    unwrapped.push(shifted[0]);
    for &(lon, lat) in &shifted[1..] {
        let prev = unwrapped.last().unwrap().0;
        let mut u = lon;
        while u - prev > 180.0 {
            u -= 360.0;
        }
        while u - prev < -180.0 {
            u += 360.0;
        }
        unwrapped.push((u, lat));
    }

    let mut pieces = Vec::new();
    for shift_deg in [-360.0, 0.0, 360.0] {
        let shifted_copy: Vec<(f64, f64)> = unwrapped
            .iter()
            .map(|&(u, lat)| (u + shift_deg, lat))
            .collect();
        let clipped = clip_poly_lon_band(&shifted_copy, -179.999, 179.999);
        if clipped.len() >= 3 {
            pieces.push(
                clipped
                    .into_iter()
                    .map(|(lo, la)| (normalize_lon(lo + center_lon), la))
                    .collect(),
            );
        }
    }
    pieces
}

fn clip_poly_lon_band(poly: &[(f64, f64)], lo: f64, hi: f64) -> Vec<(f64, f64)> {
    let left = clip_poly_halfplane(poly, |p| p.0 >= lo, lo);
    clip_poly_halfplane(&left, |p| p.0 <= hi, hi)
}

fn clip_poly_halfplane(
    poly: &[(f64, f64)],
    inside: impl Fn((f64, f64)) -> bool,
    bound_lon: f64,
) -> Vec<(f64, f64)> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let a_in = inside(a);
        let b_in = inside(b);
        if a_in != b_in {
            let denom = b.0 - a.0;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((bound_lon - a.0) / denom).clamp(0.0, 1.0)
            };
            out.push((bound_lon, (a.1 + t * (b.1 - a.1)).clamp(-90.0, 90.0)));
        }
        if b_in {
            out.push(b);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3. Cartographic Two-Tone North Arrow
// ---------------------------------------------------------------------------

/// Configuration for [`apply_north_arrow`], a crisp two-tone cartographic compass arrow
/// plus `"N"` label placed in axes-fraction coordinates `[0, 1] x [0, 1]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NorthArrowConfig {
    /// Horizontal center in axes-fraction coordinates `[0, 1]` (default `0.92`).
    pub x: f64,
    /// Vertical center in axes-fraction coordinates `[0, 1]` (default `0.86`).
    pub y: f64,
    /// Overall widget size in axes-fraction units (default `0.11`).
    pub size: f64,
    /// Cardinal label above the compass arrow (default `"N"`).
    pub label: String,
    /// Primary (filled dark/ink) half color (auto-contrasts with map background when `None`).
    pub primary_color: Option<Color>,
    /// Secondary (light/highlight) half color (auto-contrasts with map background when `None`).
    pub secondary_color: Option<Color>,
    /// Optional label font size in pt (default `9.5`).
    pub font_size: Option<f64>,
    /// Outline stroke width in pt around the two arrow halves (default `0.85`).
    pub edgewidth: f64,
}

impl Default for NorthArrowConfig {
    fn default() -> Self {
        Self {
            x: 0.92,
            y: 0.86,
            size: 0.11,
            label: "N".to_string(),
            primary_color: None,
            secondary_color: None,
            font_size: Some(9.5),
            edgewidth: 0.85,
        }
    }
}

/// Add a crisp two-tone cartographic compass North arrow and `"N"` label to `ax` at the
/// axes-fraction coordinates specified by `cfg`.
///
/// Emitted inside a borderless, transparent, 1:1-aspect [`InsetSpec`] overlay using native
/// [`PatchSpec::Polygon`] halves and an [`AnnotationSpec`] label so it never warps under map
/// projections and renders identically across SVG, PDF, WGPU, Typst, and HTML.
pub fn apply_north_arrow(
    ax: &mut AxesSpec,
    cfg: &NorthArrowConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    if !cfg.x.is_finite() || !cfg.y.is_finite() || !cfg.size.is_finite() || cfg.size <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "north_arrow x/y/size must be finite with size > 0, got ({}, {}, {})",
            cfg.x, cfg.y, cfg.size
        )));
    }

    let size = cfg.size.clamp(0.03, 0.45);
    let x0 = (cfg.x - 0.5 * size).clamp(0.0, 1.0 - size);
    let y0 = (cfg.y - 0.5 * size).clamp(0.0, 1.0 - size);

    let (default_primary, default_secondary) = contrast_pair_for_axes(ax, theme);
    let primary = cfg.primary_color.unwrap_or(default_primary);
    let secondary = cfg.secondary_color.unwrap_or(default_secondary);
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth >= 0.0 {
        cfg.edgewidth
    } else {
        0.85
    };

    let mut overlay = make_transparent_overlay_axes(ax, true);

    // Classic split-chevron cartographic North arrow in [0, 1] x [0, 1] square space:
    // Left half solid primary, right half contrasting secondary with primary outline.
    let tip = [0.50, 0.72];
    let left_wing = [0.24, 0.08];
    let notch = [0.50, 0.25];
    let right_wing = [0.76, 0.08];

    overlay.patches.push(PatchSpec::Polygon {
        points: vec![tip, left_wing, notch],
        facecolor: primary,
        edgecolor: Some(primary),
        edgewidth,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: None,
        exclude_from_bounds: false,
    });
    overlay.patches.push(PatchSpec::Polygon {
        points: vec![tip, notch, right_wing],
        facecolor: secondary,
        edgecolor: Some(primary),
        edgewidth,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: None,
        exclude_from_bounds: false,
    });

    if !cfg.label.trim().is_empty() {
        overlay.annotations.push(AnnotationSpec {
            text: cfg.label.clone(),
            x: 0.50,
            y: 0.89,
            color: Some(primary),
            font_size: cfg.font_size.or(Some(9.5)),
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
            clip_on: None,
        });
    }

    ax.insets.push(InsetSpec {
        bounds_frac: [x0, y0, size, size],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::TRANSPARENT,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(overlay),
    });

    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Geodesic Map Scalebar
// ---------------------------------------------------------------------------

/// Distance unit for [`GeoScalebarConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScalebarUnit {
    #[default]
    Km,
    Miles,
}

impl ScalebarUnit {
    /// Parse a scalebar unit name (`"km"`, `"kilometers"`, `"mi"`, `"miles"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => Ok(Self::Km),
            "mi" | "mile" | "miles" => Ok(Self::Miles),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid scalebar unit {other:?}; expected 'km' or 'mi'"
            ))),
        }
    }

    /// Short display suffix (`"km"` or `"mi"`).
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Km => "km",
            Self::Miles => "mi",
        }
    }

    /// Conversion factor from this unit into kilometers.
    pub fn km_per_unit(self) -> f64 {
        match self {
            Self::Km => 1.0,
            Self::Miles => 1.609_344,
        }
    }
}

/// Configuration for [`apply_geo_scalebar`], a latitude-aware alternating cartographic scalebar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoScalebarConfig {
    /// Bottom-left horizontal anchor in axes-fraction coordinates `[0, 1]` (default `0.06`).
    pub x: f64,
    /// Bottom-left vertical anchor in axes-fraction coordinates `[0, 1]` (default `0.06`).
    pub y: f64,
    /// Target fraction of the map width covered by the scalebar (default `0.22`).
    pub width_frac: f64,
    /// Widget height in axes-fraction units (default `0.065`).
    pub height_frac: f64,
    /// Distance unit (`Km` or `Miles`, default [`ScalebarUnit::Km`]).
    pub unit: ScalebarUnit,
    /// Optional explicit scalebar length in `unit` (`None` auto-picks a clean cartographic step).
    pub length: Option<f64>,
    /// Number of alternating dark/light segments along the bar (default `4`).
    pub segments: usize,
    /// Primary (dark/ink) bar color (auto-contrasts with map background when `None`).
    pub primary_color: Option<Color>,
    /// Secondary (light/highlight) bar color (auto-contrasts with map background when `None`).
    pub secondary_color: Option<Color>,
    /// Optional label font size in pt (default `8.0`).
    pub font_size: Option<f64>,
    /// Optional explicit reference latitude in degrees (defaults to the map center latitude).
    pub ref_lat: Option<f64>,
}

impl Default for GeoScalebarConfig {
    fn default() -> Self {
        Self {
            x: 0.06,
            y: 0.06,
            width_frac: 0.22,
            height_frac: 0.065,
            unit: ScalebarUnit::Km,
            length: None,
            segments: 4,
            primary_color: None,
            secondary_color: None,
            font_size: Some(8.0),
            ref_lat: None,
        }
    }
}

/// Nice rounded cartographic distance ladder (includes `100 / 250 / 500 / 1000 / 2000`).
const NICE_SCALEBAR_STEPS: &[f64] = &[
    0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0,
    1000.0, 2000.0, 2500.0, 5000.0, 10000.0,
];

/// Compute a nice rounded geodesic distance at the map's center latitude using `haversine_km`,
/// emit a crisp alternating cartographic scalebar and tick labels into `ax`, and return the
/// chosen scalebar length in the configured unit (`km` or `mi`).
pub fn apply_geo_scalebar(
    ax: &mut AxesSpec,
    cfg: &GeoScalebarConfig,
    theme: &Theme,
) -> Result<f64, CoreError> {
    if !cfg.x.is_finite()
        || !cfg.y.is_finite()
        || !cfg.width_frac.is_finite()
        || cfg.width_frac <= 0.0
        || !cfg.height_frac.is_finite()
        || cfg.height_frac <= 0.0
    {
        return Err(CoreError::InvalidSpec(
            "geo_scalebar x/y/width_frac/height_frac must be finite with positive width/height"
                .to_string(),
        ));
    }
    if let Some(len) = cfg.length
        && (!len.is_finite() || len <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_scalebar explicit length must be finite and > 0, got {len}"
        )));
    }
    if let Some(lat) = cfg.ref_lat
        && (!lat.is_finite() || lat.abs() > 89.9)
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_scalebar ref_lat must be finite and in [-89.9, 89.9], got {lat}"
        )));
    }

    let map_width_km = estimate_map_width_km(ax, cfg.ref_lat);
    let target_frac = cfg.width_frac.clamp(0.04, 0.65);

    let chosen_len = if let Some(explicit) = cfg.length {
        explicit
    } else {
        let raw_units = (map_width_km * target_frac) / cfg.unit.km_per_unit();
        pick_nice_distance(raw_units)
    };

    let actual_bar_frac =
        ((chosen_len * cfg.unit.km_per_unit()) / map_width_km.max(1e-6)).clamp(0.05, 0.65);
    let h = cfg.height_frac.clamp(0.03, 0.25);
    let x0 = cfg.x.clamp(0.0, (1.0 - actual_bar_frac).max(0.0));
    let y0 = cfg.y.clamp(0.0, (1.0 - h).max(0.0));

    let (default_primary, default_secondary) = contrast_pair_for_axes(ax, theme);
    let primary = cfg.primary_color.unwrap_or(default_primary);
    let secondary = cfg.secondary_color.unwrap_or(default_secondary);
    let fs = cfg.font_size.unwrap_or(8.0);
    let n_seg = cfg.segments.clamp(1, 10);

    let mut overlay = make_transparent_overlay_axes(ax, false);

    // Alternating cartographic bar segments spanning x in [0, 1], y in [0.12, 0.42]
    let bar_y = 0.12;
    let bar_h = 0.30;
    let seg_w = 1.0 / (n_seg as f64);
    for k in 0..n_seg {
        let fill = if k.is_multiple_of(2) {
            primary
        } else {
            secondary
        };
        overlay.patches.push(PatchSpec::Rect {
            x: (k as f64) * seg_w,
            y: bar_y,
            width: seg_w,
            height: bar_h,
            facecolor: fill,
            edgecolor: Some(primary),
            edgewidth: 0.75,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });
    }

    // Crisp scalebar annotations cleanly above the bar
    let label_y = 0.78;
    let end_label = format!(
        "{} {}",
        format_distance_value(chosen_len),
        cfg.unit.suffix()
    );
    if n_seg >= 2 {
        overlay.annotations.push(AnnotationSpec {
            text: "0".to_string(),
            x: 0.0,
            y: label_y,
            color: Some(primary),
            font_size: Some(fs),
            align: TextAlign::Left,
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
            clip_on: None,
        });
        if n_seg.is_multiple_of(2) {
            overlay.annotations.push(AnnotationSpec {
                text: format_distance_value(0.5 * chosen_len),
                x: 0.5,
                y: label_y,
                color: Some(primary),
                font_size: Some(fs),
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
                clip_on: None,
            });
        }
        overlay.annotations.push(AnnotationSpec {
            text: end_label,
            x: 1.0,
            y: label_y,
            color: Some(primary),
            font_size: Some(fs),
            align: TextAlign::Right,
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
            clip_on: None,
        });
    } else {
        overlay.annotations.push(AnnotationSpec {
            text: end_label,
            x: 0.5,
            y: label_y,
            color: Some(primary),
            font_size: Some(fs),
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
            clip_on: None,
        });
    }

    ax.insets.push(InsetSpec {
        bounds_frac: [x0, y0, actual_bar_frac, h],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::TRANSPARENT,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(overlay),
    });

    Ok(chosen_len)
}

fn estimate_map_width_km(ax: &AxesSpec, ref_lat: Option<f64>) -> f64 {
    match &ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            ..
        } => estimate_geo_projection_width_km(
            *projection,
            *center_lon,
            *lonlim,
            *latlim,
            *boundinglat,
            ref_lat,
        ),
        _ => {
            let lat_c = ref_lat
                .or_else(|| ax.config.ylim.map(|(a, b)| 0.5 * (a + b)))
                .unwrap_or(0.0)
                .clamp(-85.0, 85.0);
            let lon_span = ax
                .config
                .xlim
                .map(|(a, b)| (b - a).abs())
                .filter(|&s| s.is_finite() && s > 0.0)
                .unwrap_or(360.0);
            haversine_km(0.0, lat_c, 1.0, lat_c) * lon_span
        }
    }
}

fn estimate_geo_projection_width_km(
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    ref_lat: Option<f64>,
) -> f64 {
    let (xmin, xmax, ymin, ymax) =
        projection_extent_bounds(projection, center_lon, lonlim, latlim, boundinglat);
    let proj_w = (xmax - xmin).abs();

    // Determine center (lon, lat) cleanly via explicit limits or inverse projection at map center.
    let mid_x = 0.5 * (xmin + xmax);
    let mid_y = 0.5 * (ymin + ymax);
    let inv_center = inverse_project_lonlat(mid_x, mid_y, projection).map(|(lo, la)| {
        let shift = if projection.has_own_center_lon() {
            0.0
        } else {
            center_lon
        };
        (normalize_lon(lo + shift), la)
    });

    let lon_c = lonlim
        .map(|(a, b)| 0.5 * (a + b))
        .or_else(|| inv_center.map(|(lo, _)| lo))
        .unwrap_or_else(|| projection.effective_center_lon(center_lon));

    let lat_c = ref_lat
        .or_else(|| latlim.map(|(a, b)| 0.5 * (a + b)))
        .or_else(|| {
            boundinglat.map(|b| {
                if b >= 0.0 {
                    0.5 * (b + 90.0)
                } else {
                    0.5 * (b - 90.0)
                }
            })
        })
        .or_else(|| inv_center.map(|(_, la)| la))
        .unwrap_or(0.0)
        .clamp(-85.0, 85.0);

    // Measure local projected scale (km per projected unit) directly at (lon_c, lat_c)
    let lon_span_hint = lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|&s| s.is_finite() && s > 0.0)
        .unwrap_or(360.0);
    let dlon = (lon_span_hint * 0.02).clamp(1e-3, 2.0);
    let lat_probe = if lat_c.abs() > 88.0 {
        lat_c.signum() * 80.0
    } else {
        lat_c
    };

    if proj_w.is_finite()
        && proj_w > 1e-12
        && let (Some(p0), Some(p1)) = (
            project_lonlat_shifted(lon_c - 0.5 * dlon, lat_probe, projection, center_lon),
            project_lonlat_shifted(lon_c + 0.5 * dlon, lat_probe, projection, center_lon),
        )
    {
        let d_proj = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        let d_km = haversine_km(lon_c - 0.5 * dlon, lat_probe, lon_c + 0.5 * dlon, lat_probe);
        if d_proj.is_finite() && d_proj > 1e-12 && d_km.is_finite() && d_km > 0.0 {
            return (proj_w * (d_km / d_proj)).max(0.1);
        }
    }

    // Analytic fallback if probe point could not project cleanly
    (haversine_km(0.0, lat_probe, 1.0, lat_probe) * lon_span_hint).max(0.1)
}

fn pick_nice_distance(raw: f64) -> f64 {
    if !raw.is_finite() || raw <= 0.0 {
        return 100.0;
    }
    let mut best = NICE_SCALEBAR_STEPS[0];
    let mut best_err = f64::INFINITY;
    for &cand in NICE_SCALEBAR_STEPS {
        let err = (cand / raw).ln().abs();
        if err < best_err {
            best_err = err;
            best = cand;
        }
    }
    best
}

fn format_distance_value(val: f64) -> String {
    if (val - val.round()).abs() < 1e-6 {
        format!("{}", val.round() as i64)
    } else {
        let s = format!("{val:.1}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

#[inline]
fn normalize_lon(lon: f64) -> f64 {
    if (lon - 180.0).abs() <= 1e-12 {
        return 180.0;
    }
    if (lon + 180.0).abs() <= 1e-12 {
        return -180.0;
    }
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if (wrapped + 180.0).abs() <= 1e-12 && lon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

fn validate_lonlat(lon: f64, lat: f64, context: &str) -> Result<(), CoreError> {
    if !lon.is_finite() || !lat.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "{context} coordinate must be finite, got ({lon}, {lat})"
        )));
    }
    if !(-90.0..=90.0).contains(&lat) {
        return Err(CoreError::InvalidSpec(format!(
            "{context} latitude must be in [-90, 90], got {lat}"
        )));
    }
    Ok(())
}

fn contrast_pair_for_axes(ax: &AxesSpec, theme: &Theme) -> (Color, Color) {
    let bg = match &ax.projection {
        AxesProjection::Geo {
            ocean_color: Some(c),
            ..
        } => *c,
        AxesProjection::Globe3D { ocean_color, .. } => *ocean_color,
        _ => ax.config.facecolor.unwrap_or(theme.axes_facecolor),
    };
    let lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if lum < 0.45 {
        // Dark or blueprint map -> crisp ice-white primary, deep slate secondary
        (
            Color::from_rgba8(241, 245, 249, 255),
            Color::from_rgba8(15, 23, 42, 255),
        )
    } else {
        // Light map -> deep ink primary, pure white secondary
        (
            Color::from_rgba8(30, 41, 59, 255),
            Color::from_rgba8(255, 255, 255, 255),
        )
    }
}

fn collect_used_ids(ax: &AxesSpec, used: &mut HashSet<usize>) {
    used.insert(ax.id);
    if let Some(tx) = &ax.twin_x {
        collect_used_ids(tx, used);
    }
    if let Some(ty) = &ax.twin_y {
        collect_used_ids(ty, used);
    }
    for twin in &ax.extra_twins {
        collect_used_ids(twin, used);
    }
    for panel in &ax.panels {
        collect_used_ids(&panel.axes, used);
    }
    for inset in &ax.insets {
        collect_used_ids(&inset.axes, used);
    }
}

fn next_overlay_axes_id(ax: &AxesSpec) -> usize {
    let mut used = HashSet::new();
    collect_used_ids(ax, &mut used);
    let mut candidate = 1_000_000usize
        .saturating_add(ax.id.saturating_mul(1024))
        .saturating_add(ax.insets.len());
    while used.contains(&candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

fn make_transparent_overlay_axes(host: &AxesSpec, square_aspect: bool) -> AxesSpec {
    let mut overlay = AxesSpec::new(next_overlay_axes_id(host), host.cell);
    overlay.projection = AxesProjection::Cartesian2D;
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.aspect = square_aspect.then_some(1.0);
    overlay.config.facecolor = Some(Color::TRANSPARENT);
    overlay.config.spines = Some(SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    overlay.config.xticks = Some(Vec::new());
    overlay.config.yticks = Some(Vec::new());
    overlay.config.grid_x = Some(false);
    overlay.config.grid_y = Some(false);
    overlay.config.minor_ticks_x = Some(false);
    overlay.config.minor_ticks_y = Some(false);
    overlay.config.margin_x = Some(0.0);
    overlay.config.margin_y = Some(0.0);
    overlay
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{BasemapPreset, FigureSpec};

    fn make_geo_fig(
        proj: GeoProjection,
        lonlim: Option<(f64, f64)>,
        latlim: Option<(f64, f64)>,
    ) -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim,
            latlim,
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
        fig
    }

    #[test]
    fn apply_great_circle_splits_trans_pacific_and_emits_arrow_and_endpoints() {
        let theme = Theme::default();
        let mut fig = make_geo_fig(GeoProjection::Robinson, None, None);
        let cfg = GreatCircleConfig {
            label: Some("TYO -> SFO".to_string()),
            arrows: 2,
            show_endpoints: true,
            ..GreatCircleConfig::default()
        };

        let dist_km =
            apply_great_circle(&mut fig.axes[0], 139.7, 35.7, -122.4, 37.8, &cfg, &theme).unwrap();
        assert!(
            (dist_km - 8280.0).abs() < 40.0,
            "expected Tokyo->SF ~8280 km, got {dist_km}"
        );
        assert!(fig.validate().is_ok());

        let lines: Vec<&SeriesSpec> = fig.axes[0]
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { .. }))
            .collect();
        assert_eq!(
            lines.len(),
            2,
            "trans-Pacific geodesic should split into 2 line segments"
        );

        // Legend label attached only to first segment
        let labels: Vec<Option<&str>> = lines
            .iter()
            .map(|s| match s {
                SeriesSpec::Line { label, .. } => label.as_deref(),
                _ => None,
            })
            .collect();
        assert_eq!(labels, vec![Some("TYO -> SFO"), None]);

        // Every line segment has no antimeridian jump > 180°
        for s in lines {
            if let SeriesSpec::Line { x, .. } = s {
                for w in x.windows(2) {
                    assert!((w[1] - w[0]).abs() < 180.0);
                }
            }
        }

        // 2 shaftless directional arrows
        assert_eq!(fig.axes[0].patches.len(), 2);
        for p in &fig.axes[0].patches {
            match p {
                PatchSpec::Arrow { linewidth, .. } => assert_eq!(*linewidth, 0.0),
                other => panic!("expected shaftless PatchSpec::Arrow, got {other:?}"),
            }
        }

        // 1 endpoint scatter series with 2 points
        let scatters: Vec<&SeriesSpec> = fig.axes[0]
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Scatter { .. }))
            .collect();
        assert_eq!(scatters.len(), 1);
    }

    #[test]
    fn apply_tissot_emits_projected_polygons_and_handles_antimeridian_and_ortho() {
        let theme = Theme::default();
        let mut fig = make_geo_fig(GeoProjection::Mercator, None, None);
        let lons = [-120.0, 0.0, 120.0, 180.0];
        let lats = [0.0, 30.0, 60.0, 0.0];
        let cfg = TissotConfig::default();

        let count = apply_tissot(&mut fig.axes[0], &lons, &lats, 500.0, &cfg, &theme).unwrap();
        // 3 interior circles + 1 antimeridian circle split into 2 halves = 5 polygons
        assert_eq!(count, 5);
        assert_eq!(fig.axes[0].patches.len(), 5);
        assert!(fig.validate().is_ok());
        for p in &fig.axes[0].patches {
            match p {
                PatchSpec::Polygon { points, .. } => {
                    assert!(points.len() >= 3);
                    for w in points.windows(2) {
                        assert!(
                            (w[1][0] - w[0][0]).abs() < 180.0,
                            "Tissot polygon should not streak across antimeridian"
                        );
                    }
                }
                other => panic!("expected PatchSpec::Polygon, got {other:?}"),
            }
        }

        // Back-hemisphere circle on Orthographic is skipped cleanly
        let mut ortho_fig = make_geo_fig(
            GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 0.0,
            },
            None,
            None,
        );
        let ortho_count = apply_tissot(
            &mut ortho_fig.axes[0],
            &[0.0, 180.0],
            &[0.0, 0.0],
            400.0,
            &cfg,
            &theme,
        )
        .unwrap();
        assert_eq!(ortho_count, 1);
    }

    #[test]
    fn apply_north_arrow_creates_two_tone_compass_overlay_and_adapts_contrast() {
        let theme = Theme::default();
        let mut fig = make_geo_fig(GeoProjection::PlateCarree, None, None);
        fig.axes[0].apply_basemap(BasemapPreset::Dark);

        apply_north_arrow(&mut fig.axes[0], &NorthArrowConfig::default(), &theme).unwrap();
        assert!(fig.validate().is_ok());
        assert_eq!(fig.axes[0].insets.len(), 1);

        let ins = &fig.axes[0].insets[0];
        assert!(!ins.indicate_zoom);
        assert_eq!(ins.axes.config.aspect, Some(1.0));
        assert_eq!(
            ins.axes.patches.len(),
            2,
            "two-tone left/right compass halves"
        );
        assert_eq!(ins.axes.annotations.len(), 1);
        assert_eq!(ins.axes.annotations[0].text, "N");
        assert!(ins.axes.annotations[0].in_axes_fraction);

        // On Dark basemap, primary compass half should be light/high-contrast
        if let PatchSpec::Polygon { facecolor, .. } = &ins.axes.patches[0] {
            let lum = 0.2126 * facecolor.r + 0.7152 * facecolor.g + 0.0722 * facecolor.b;
            assert!(
                lum > 0.7,
                "expected high-contrast light ink on Dark basemap, lum={lum}"
            );
        } else {
            panic!("expected PatchSpec::Polygon");
        }
    }

    #[test]
    fn apply_geo_scalebar_computes_nice_geodesic_lengths_for_km_and_miles() {
        let theme = Theme::default();

        // Regional Europe map (~40° lon span at 50°N -> width ≈ 2860 km; 22% ≈ 630 km -> 500 km)
        let mut europe = make_geo_fig(
            GeoProjection::PlateCarree,
            Some((-10.0, 30.0)),
            Some((35.0, 65.0)),
        );
        let len_km =
            apply_geo_scalebar(&mut europe.axes[0], &GeoScalebarConfig::default(), &theme).unwrap();
        assert_eq!(len_km, 500.0);
        assert!(europe.validate().is_ok());
        assert_eq!(europe.axes[0].insets.len(), 1);
        let ins = &europe.axes[0].insets[0];
        assert_eq!(ins.axes.patches.len(), 4, "default 4 alternating segments");
        assert!(
            ins.axes.annotations.iter().any(|a| a.text == "500 km"),
            "expected '500 km' label in {:?}",
            ins.axes.annotations
        );

        // Regional US map in miles (~60° lon span at 38°N -> ~5250 km ≈ 3260 mi; 22% ≈ 717 mi -> 500 or 1000 mi)
        let mut us = make_geo_fig(
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 38.0,
                std_parallels: (33.0, 45.0),
            },
            Some((-125.0, -65.0)),
            Some((24.0, 50.0)),
        );
        let mi_cfg = GeoScalebarConfig {
            unit: ScalebarUnit::Miles,
            ..GeoScalebarConfig::default()
        };
        let len_mi = apply_geo_scalebar(&mut us.axes[0], &mi_cfg, &theme).unwrap();
        assert!(
            [500.0, 1000.0].contains(&len_mi),
            "expected clean US mile scalebar (500 or 1000 mi), got {len_mi}"
        );
        assert!(us.validate().is_ok());
        assert!(
            us.axes[0].insets[0]
                .axes
                .annotations
                .iter()
                .any(|a| a.text.ends_with(" mi"))
        );

        // Combined north arrow + scalebar on same axes produces unique inset IDs and validates
        apply_north_arrow(&mut europe.axes[0], &NorthArrowConfig::default(), &theme).unwrap();
        assert_eq!(europe.axes[0].insets.len(), 2);
        assert!(europe.validate().is_ok());
    }
}
