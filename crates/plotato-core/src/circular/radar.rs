use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

use super::{
    arc_points, configure_circular_axes, format_compact_value, push_annotation,
    resolve_palette_color, theme_muted_text_color, theme_text_color,
};

// ===========================================================================
// 3. Radar / Spider Chart
// ===========================================================================

/// Configuration for [`apply_radar`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadarConfig {
    /// Number of concentric radial grid rings (default `4`).
    pub n_rings: usize,
    /// When `true`, draw smooth circular grid rings; when `false` (default), draw polygonal rings.
    pub circular: bool,
    /// Optional explicit radial scale `(r_min, r_max)`. When `None`, uses `(0.0, max_value)`.
    pub r_lim: Option<(f64, f64)>,
    /// Fill each series polygon with translucent color (default `true`).
    pub fill: bool,
    /// Fill opacity of series polygons in `[0.0, 1.0]` (default `0.24`).
    pub fill_alpha: f32,
    /// Stroke width of series perimeter lines in pt (default `1.8`).
    pub linewidth: f64,
    /// Vertex marker shape on series perimeter lines (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Vertex marker size in pt (default `3.8`).
    pub markersize: f64,
    /// Starting angle in degrees for axis 0 (default `90.0` = 12 o'clock, proceeding clockwise).
    pub start_angle_deg: f64,
    /// Whether to draw outer spoke labels (default `true`).
    pub show_labels: bool,
    /// Whether to draw numeric value labels on radial grid rings (default `true`).
    pub show_ring_labels: bool,
    /// Font size in pt for outer spoke labels (default `8.2`).
    pub fontsize: f64,
    /// Optional background fill inside the outer radar web.
    pub bg_color: Option<Color>,
    /// Optional explicit grid/spoke stroke color (`None` uses theme-aware contrast).
    pub grid_color: Option<Color>,
    /// Grid/spoke stroke width in pt (default `0.7`).
    pub grid_linewidth: f64,
    /// Optional explicit per-series color palette.
    pub colors: Option<Vec<Color>>,
}

impl Default for RadarConfig {
    fn default() -> Self {
        Self {
            n_rings: 4,
            circular: false,
            r_lim: None,
            fill: true,
            fill_alpha: 0.24,
            linewidth: 1.8,
            marker: MarkerShape::Circle,
            markersize: 3.8,
            start_angle_deg: 90.0,
            show_labels: true,
            show_ring_labels: true,
            fontsize: 8.2,
            bg_color: None,
            grid_color: None,
            grid_linewidth: 0.7,
            colors: None,
        }
    }
}

/// Summary layout returned by [`apply_radar`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RadarLayout {
    /// Spoke angles in radians for each axis.
    pub angles_rad: Vec<f64>,
    /// Effective radial domain `(r_min, r_max)`.
    pub r_lim: (f64, f64),
    /// Number of plotted data series.
    pub series_count: usize,
}

/// Emit a native radar / spider chart into `ax`.
///
/// Draws concentric radial grid rings (polygonal or circular), spoke lines from the
/// origin to each axis vertex, crisp outer spoke [`AnnotationSpec`] labels, translucent
/// filled series polygons (`PatchSpec::Polygon`), and crisp perimeter [`SeriesSpec::Line`]
/// curves with vertex markers and automatic legend support.
pub fn apply_radar(
    ax: &mut AxesSpec,
    axes_labels: &[&str],
    series: &[(&str, &[f64])],
    cfg: &RadarConfig,
    theme: &Theme,
) -> Result<RadarLayout, CoreError> {
    let n_vars = if !axes_labels.is_empty() {
        axes_labels.len()
    } else if let Some(&(_, first)) = series.first() {
        first.len()
    } else {
        0
    };

    if n_vars < 3 {
        return Err(CoreError::InvalidSpec(format!(
            "radar chart requires at least 3 axes, got {n_vars}"
        )));
    }
    for (idx, (_, vals)) in series.iter().enumerate() {
        if vals.len() != n_vars {
            return Err(CoreError::DataLengthMismatch(format!(
                "radar series {idx} length ({}) != number of axes ({n_vars})",
                vals.len()
            )));
        }
    }

    let (r_min, r_max) = match cfg.r_lim {
        Some((lo, hi)) => {
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return Err(CoreError::InvalidSpec(format!(
                    "radar r_lim must be finite with r_max > r_min, got ({lo}, {hi})"
                )));
            }
            (lo, hi)
        }
        None => {
            let mut max_v = f64::NEG_INFINITY;
            for (_, vals) in series {
                for &v in *vals {
                    if v.is_finite() && v > max_v {
                        max_v = v;
                    }
                }
            }
            let r_hi = if max_v.is_finite() && max_v > 0.0 {
                max_v
            } else {
                1.0
            };
            (0.0, r_hi)
        }
    };
    let r_span = r_max - r_min;

    let start_rad = if cfg.start_angle_deg.is_finite() {
        cfg.start_angle_deg.to_radians()
    } else {
        0.5 * PI
    };
    let angles: Vec<f64> = (0..n_vars)
        .map(|j| start_rad - 2.0 * PI * (j as f64) / (n_vars as f64))
        .collect();
    let cos_a: Vec<f64> = angles.iter().map(|a| a.cos()).collect();
    let sin_a: Vec<f64> = angles.iter().map(|a| a.sin()).collect();

    let dark = is_dark_theme(theme);
    let grid_col = cfg.grid_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x4b, 0x55, 0x63)
        } else {
            Color::from_srgb_u8(0xd0, 0xd4, 0xd9)
        }
    });
    let grid_lw = if cfg.grid_linewidth.is_finite() && cfg.grid_linewidth > 0.0 {
        cfg.grid_linewidth
    } else {
        0.7
    };
    let ring_lbl_col = theme_muted_text_color(theme);
    let spoke_lbl_col = theme_text_color(theme);
    let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
        cfg.fontsize
    } else {
        8.2
    };

    // Optional subtle background web polygon.
    if let Some(bg) = cfg.bg_color {
        let bg_pts: Vec<[f64; 2]> = if cfg.circular {
            arc_points(1.0, 0.0, 2.0 * PI, 96)
        } else {
            (0..n_vars).map(|j| [cos_a[j], sin_a[j]]).collect()
        };
        let bg_alpha = bg.a.min(0.28);
        ax.patches.push(PatchSpec::Polygon {
            points: bg_pts,
            facecolor: bg,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: bg_alpha,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    // Concentric radial grid rings (polygonal or circular).
    let n_rings = cfg.n_rings.max(1);
    let circle_steps = 97usize;
    let ring_lbl_angle = start_rad - 8.0_f64.to_radians();

    for ring in 1..=n_rings {
        let r = (ring as f64) / (n_rings as f64);
        let (rx, ry) = if cfg.circular {
            let mut xs = Vec::with_capacity(circle_steps);
            let mut ys = Vec::with_capacity(circle_steps);
            for k in 0..circle_steps {
                let th = 2.0 * PI * (k as f64) / ((circle_steps - 1) as f64);
                xs.push(r * th.cos());
                ys.push(r * th.sin());
            }
            (xs, ys)
        } else {
            let mut xs = Vec::with_capacity(n_vars + 1);
            let mut ys = Vec::with_capacity(n_vars + 1);
            for j in 0..n_vars {
                xs.push(r * cos_a[j]);
                ys.push(r * sin_a[j]);
            }
            xs.push(r * cos_a[0]);
            ys.push(r * sin_a[0]);
            (xs, ys)
        };

        ax.series.push(SeriesSpec::Line {
            x: rx,
            y: ry,
            label: None,
            color: grid_col,
            linewidth: grid_lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 0.9,
            step: StepMode::None,
            zorder: -20,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        if cfg.show_ring_labels {
            let val = r_min + r * r_span;
            push_annotation(
                ax,
                format_compact_value(val),
                r * ring_lbl_angle.cos(),
                r * ring_lbl_angle.sin(),
                ring_lbl_col,
                6.5,
                TextAlign::Left,
                0.0,
            );
        }
    }

    // Radial spokes from center to each outer vertex + outer spoke labels.
    for j in 0..n_vars {
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, cos_a[j]],
            y: vec![0.0, sin_a[j]],
            label: None,
            color: grid_col,
            linewidth: grid_lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 0.9,
            step: StepMode::None,
            zorder: -19,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        if cfg.show_labels {
            let lbl = if axes_labels.is_empty() {
                format!("V{j}")
            } else if let Some(&s) = axes_labels.get(j) {
                if s.is_empty() {
                    continue;
                }
                s.to_string()
            } else {
                continue;
            };
            let lx = 1.16 * cos_a[j];
            let ly = 1.16 * sin_a[j];
            let ha = if cos_a[j].abs() < 0.22 {
                TextAlign::Center
            } else if cos_a[j] > 0.0 {
                TextAlign::Left
            } else {
                TextAlign::Right
            };
            push_annotation(ax, lbl, lx, ly, spoke_lbl_col, fontsize, ha, 0.0);
        }
    }

    // Series filled polygons + crisp perimeter lines with vertex markers + legend support.
    let fill_alpha = cfg.fill_alpha.clamp(0.0, 1.0);
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.8
    };
    let ms = if cfg.markersize.is_finite() && cfg.markersize >= 0.0 {
        cfg.markersize
    } else {
        3.8
    };

    for (s_idx, &(name, vals)) in series.iter().enumerate() {
        let col = resolve_palette_color(cfg.colors.as_deref(), ax, theme, s_idx);
        let mut pts = Vec::with_capacity(n_vars);
        let mut xs = Vec::with_capacity(n_vars + 1);
        let mut ys = Vec::with_capacity(n_vars + 1);

        for j in 0..n_vars {
            let raw = vals[j];
            let frac = if raw.is_finite() {
                ((raw - r_min) / r_span).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = frac * cos_a[j];
            let py = frac * sin_a[j];
            pts.push([px, py]);
            xs.push(px);
            ys.push(py);
        }
        xs.push(pts[0][0]);
        ys.push(pts[0][1]);

        if cfg.fill && fill_alpha > 0.0 {
            ax.patches.push(PatchSpec::Polygon {
                points: pts,
                facecolor: col,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: fill_alpha,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }

        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: (!name.is_empty()).then(|| name.to_string()),
            color: col,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: cfg.marker,
            markersize: ms,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 10 + (s_idx as i32),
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

    let pad = if cfg.show_labels { 1.38 } else { 1.12 };
    configure_circular_axes(ax, pad);

    Ok(RadarLayout {
        angles_rad: angles,
        r_lim: (r_min, r_max),
        series_count: series.len(),
    })
}
