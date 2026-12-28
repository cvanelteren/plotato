use crate::CoreError;
use crate::spec::{
    AnnotationSpec, AxesProjection, AxesSpec, InsetSpec, PatchSpec, SeriesSpec, StepMode,
};
use plotato_geo::{geodesic_arc, haversine_km, project_lonlat_shifted, tissot_circle};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme};
use serde::{Deserialize, Serialize};

use super::{
    contrast_pair_for_axes, make_transparent_overlay_axes, normalize_lon, validate_lonlat,
};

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

/// Split a spherical polygon cleanly if it crosses the map cut meridian `center_lon ± 180°`
/// or encloses the North/South Pole.
fn split_polygon_at_cut_meridian(poly: &[(f64, f64)], center_lon: f64) -> Vec<Vec<(f64, f64)>> {
    plotato_geo::split_polygon_antimeridian(poly, center_lon)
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
            font_family: None,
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
