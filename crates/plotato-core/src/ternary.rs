//! Native ternary (barycentric simplex) coordinate projection and frame rendering.
//!
//! Follows the standard equilateral triangle convention (matching `mpltern`):
//! - Top vertex `T = (0.5, sqrt(3)/2)` represents `(t = scale, l = 0, r = 0)`.
//! - Bottom-left vertex `L = (0.0, 0.0)` represents `(t = 0, l = scale, r = 0)`.
//! - Bottom-right vertex `R = (1.0, 0.0)` represents `(t = 0, l = 0, r = scale)`.

use crate::spec::{AnnotationSpec, AxesSpec, SeriesSpec, StepMode};
use plotato_style::{Color, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme};
use serde::{Deserialize, Serialize};

/// Exact height of the unit-side equilateral triangle (`sqrt(3) / 2`).
pub const SQRT3_OVER_2: f64 = 0.866_025_403_784_438_6;

/// Heuristic helper to determine whether a [`Theme`] uses a dark background.
#[inline]
pub fn is_dark_theme(theme: &Theme) -> bool {
    let c = theme.axes_facecolor;
    let luma = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
    luma < 0.45
}

/// Configuration for a native ternary simplex diagram frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TernaryConfig {
    /// Simplex sum scale used for tick labels (e.g. `1.0` or `100.0`).
    pub scale: f64,
    /// Number of equal intervals along each triangle edge (clamped to `>= 2`).
    pub nticks: usize,
    /// Whether to draw the 3-way dashed interior simplex gridlines.
    pub grid: bool,
    /// Whether to draw outward ticks and numeric tick labels on all 3 edges.
    pub show_ticks: bool,
    /// Optional custom color for interior gridlines.
    pub grid_color: Option<Color>,
    /// Opacity `[0.0, 1.0]` for interior gridlines.
    pub grid_alpha: f32,
    /// Optional custom color for the outer triangle border and ticks.
    pub edge_color: Option<Color>,
    /// Optional label placed above the top vertex (`T`).
    pub tlabel: Option<String>,
    /// Optional label placed near the bottom-left vertex (`L`).
    pub llabel: Option<String>,
    /// Optional label placed near the bottom-right vertex (`R`).
    pub rlabel: Option<String>,
}

impl Default for TernaryConfig {
    fn default() -> Self {
        Self {
            scale: 1.0,
            nticks: 5,
            grid: true,
            show_ticks: true,
            grid_color: None,
            grid_alpha: 0.32,
            edge_color: None,
            tlabel: None,
            llabel: None,
            rlabel: None,
        }
    }
}

/// Convert barycentric `(t, l, r)` coordinates to 2D equilateral triangle `(x, y)`.
///
/// Each point is normalized by `t + l + r` when that sum is non-zero; if the sum
/// is near zero, `scale` (when positive) or `1.0` is used as a safe fallback denominator.
#[inline]
pub fn barycentric_to_cartesian(t: f64, l: f64, r: f64, scale: Option<f64>) -> (f64, f64) {
    let total = t + l + r;
    let safe_total = if total.abs() > 1e-12 {
        total
    } else if let Some(s) = scale
        && s > 0.0
    {
        s
    } else {
        1.0
    };
    let tn = t / safe_total;
    let rn = r / safe_total;
    let x = 0.5 * (2.0 * rn + tn);
    let y = SQRT3_OVER_2 * tn;
    (x, y)
}

/// Vectorized [`barycentric_to_cartesian`] over equal-length slices.
pub fn barycentric_to_cartesian_slice(
    t: &[f64],
    l: &[f64],
    r: &[f64],
    scale: Option<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let n = t.len().min(l.len()).min(r.len());
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let (x, y) = barycentric_to_cartesian(t[i], l[i], r[i], scale);
        xs.push(x);
        ys.push(y);
    }
    (xs, ys)
}

/// Convert 2D equilateral triangle `(x, y)` coordinates back to barycentric `(t, l, r)`.
#[inline]
pub fn cartesian_to_barycentric(x: f64, y: f64, scale: f64) -> (f64, f64, f64) {
    let t = y / SQRT3_OVER_2;
    let r = x - 0.5 * t;
    let l = 1.0 - t - r;
    (t * scale, l * scale, r * scale)
}

/// Vectorized [`cartesian_to_barycentric`] over equal-length slices.
pub fn cartesian_to_barycentric_slice(
    x: &[f64],
    y: &[f64],
    scale: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len().min(y.len());
    let mut ts = Vec::with_capacity(n);
    let mut ls = Vec::with_capacity(n);
    let mut rs = Vec::with_capacity(n);
    for i in 0..n {
        let (t, l, r) = cartesian_to_barycentric(x[i], y[i], scale);
        ts.push(t);
        ls.push(l);
        rs.push(r);
    }
    (ts, ls, rs)
}

fn fmt_tick(val: f64, scale: f64) -> String {
    if (val - val.round()).abs() < 1e-6 {
        let rounded = val.round();
        let clean = if rounded == 0.0 { 0.0 } else { rounded };
        format!("{clean:.0}")
    } else {
        let s = if (scale - 100.0).abs() < 1e-6 {
            format!("{val:.2}")
        } else {
            format!("{val:.6}")
        };
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" || trimmed.is_empty() {
            "0".to_string()
        } else {
            trimmed.to_string()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_line(
    axes: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    zorder: i32,
) {
    axes.series.push(SeriesSpec::Line {
        x,
        y,
        label: None,
        color,
        linewidth,
        linestyle,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha,
        step: StepMode::None,
        zorder,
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

fn push_text(
    axes: &mut AxesSpec,
    text: String,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    align: TextAlign,
) {
    axes.annotations.push(AnnotationSpec {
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

/// Add a single vertex label (`"t"`, `"l"`, or `"r"`) onto an axes configured for ternary display.
pub fn add_ternary_vertex_label(
    axes: &mut AxesSpec,
    side: &str,
    text: impl Into<String>,
    color: Option<Color>,
    font_size: f64,
    dark: bool,
) -> bool {
    let label_col = color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xfa, 0xf4, 0xec)
        } else {
            Color::from_srgb_u8(0x11, 0x18, 0x27)
        }
    });
    match side.trim().to_ascii_lowercase().as_str() {
        "t" | "top" | "a" => {
            push_text(
                axes,
                text.into(),
                0.5,
                SQRT3_OVER_2 + 0.06,
                label_col,
                font_size,
                TextAlign::Center,
            );
            true
        }
        "l" | "left" | "b" => {
            push_text(
                axes,
                text.into(),
                -0.02,
                -0.105,
                label_col,
                font_size,
                TextAlign::Right,
            );
            true
        }
        "r" | "right" | "c" => {
            push_text(
                axes,
                text.into(),
                1.02,
                -0.105,
                label_col,
                font_size,
                TextAlign::Left,
            );
            true
        }
        _ => false,
    }
}

/// Configure `axes` as a ternary simplex diagram and emit its 3-way gridlines,
/// equilateral triangle border, outward ticks, tick labels, and vertex labels
/// natively into [`AxesSpec`] so all backends (`wgpu`, SVG, PDF, Typst, HTML) render identically.
pub fn apply_ternary_frame(axes: &mut AxesSpec, cfg: &TernaryConfig, dark: bool) {
    let scale = if cfg.scale.is_finite() && cfg.scale > 0.0 {
        cfg.scale
    } else {
        1.0
    };
    let steps = cfg.nticks.max(2);

    let edge_col = cfg.edge_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0xc8, 0xb8, 0xaa)
        } else {
            Color::from_srgb_u8(0x22, 0x25, 0x2a)
        }
    });
    let grid_col = cfg.grid_color.unwrap_or_else(|| {
        if dark {
            Color::from_srgb_u8(0x8f, 0x7b, 0x70)
        } else {
            Color::from_srgb_u8(0x9a, 0xa0, 0xa6)
        }
    });
    let tick_col = if dark {
        Color::from_srgb_u8(0xcf, 0xc0, 0xb8)
    } else {
        Color::from_srgb_u8(0x37, 0x41, 0x51)
    };
    let label_col = if dark {
        Color::from_srgb_u8(0xfa, 0xf4, 0xec)
    } else {
        Color::from_srgb_u8(0x11, 0x18, 0x27)
    };

    // Configure equal-aspect bounds and hide standard rectangular spines/ticks
    axes.config.xlim = Some((-0.17, 1.17));
    axes.config.ylim = Some((-0.15, SQRT3_OVER_2 + 0.14));
    axes.config.aspect = Some(1.0);
    axes.config.grid_x = Some(false);
    axes.config.grid_y = Some(false);
    axes.config.spines = Some(SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    axes.config.xticks = Some(Vec::new());
    axes.config.yticks = Some(Vec::new());
    axes.config.xticklabels = Some(Vec::new());
    axes.config.yticklabels = Some(Vec::new());
    axes.config.margin_x = Some(0.0);
    axes.config.margin_y = Some(0.0);

    let grid_alpha = cfg.grid_alpha.clamp(0.0, 1.0);

    if cfg.grid {
        for i in 1..steps {
            let f = i as f64 / steps as f64;
            // Constant t = f: from (l = 1-f, r = 0) to (l = 0, r = 1-f)
            let (x1a, y1a) = barycentric_to_cartesian(f, 1.0 - f, 0.0, None);
            let (x1b, y1b) = barycentric_to_cartesian(f, 0.0, 1.0 - f, None);
            push_line(
                axes,
                vec![x1a, x1b],
                vec![y1a, y1b],
                grid_col,
                0.65,
                LineStyle::Dashed,
                grid_alpha,
                8,
            );
            // Constant l = f: from (t = 1-f, r = 0) to (t = 0, r = 1-f)
            let (x2a, y2a) = barycentric_to_cartesian(1.0 - f, f, 0.0, None);
            let (x2b, y2b) = barycentric_to_cartesian(0.0, f, 1.0 - f, None);
            push_line(
                axes,
                vec![x2a, x2b],
                vec![y2a, y2b],
                grid_col,
                0.65,
                LineStyle::Dashed,
                grid_alpha,
                8,
            );
            // Constant r = f: from (t = 1-f, l = 0) to (t = 0, l = 1-f)
            let (x3a, y3a) = barycentric_to_cartesian(1.0 - f, 0.0, f, None);
            let (x3b, y3b) = barycentric_to_cartesian(0.0, 1.0 - f, f, None);
            push_line(
                axes,
                vec![x3a, x3b],
                vec![y3a, y3b],
                grid_col,
                0.65,
                LineStyle::Dashed,
                grid_alpha,
                8,
            );
        }
    }

    // Outer equilateral triangle border
    push_line(
        axes,
        vec![0.0, 1.0, 0.5, 0.0],
        vec![0.0, 0.0, SQRT3_OVER_2, 0.0],
        edge_col,
        1.25,
        LineStyle::Solid,
        0.95,
        12,
    );

    if cfg.show_ticks {
        let tick_len = 0.026;
        for i in 1..steps {
            let f = i as f64 / steps as f64;
            let val_str = fmt_tick(f * scale, scale);

            // Left edge (r = 0, t = f, l = 1-f): outward tick points left (-1, 0)
            let (lx, ly) = barycentric_to_cartesian(f, 1.0 - f, 0.0, None);
            push_line(
                axes,
                vec![lx, lx - tick_len],
                vec![ly, ly],
                edge_col,
                0.85,
                LineStyle::Solid,
                1.0,
                12,
            );
            push_text(
                axes,
                val_str.clone(),
                lx - tick_len - 0.022,
                ly - 0.014,
                tick_col,
                7.5,
                TextAlign::Right,
            );

            // Bottom edge (t = 0, l = f, r = 1-f): outward tick points down-left (-0.5, -sqrt3/2)
            let (bx, by) = barycentric_to_cartesian(0.0, f, 1.0 - f, None);
            push_line(
                axes,
                vec![bx, bx - 0.5 * tick_len],
                vec![by, by - SQRT3_OVER_2 * tick_len],
                edge_col,
                0.85,
                LineStyle::Solid,
                1.0,
                12,
            );
            push_text(
                axes,
                val_str.clone(),
                bx - 0.5 * tick_len - 0.008,
                by - SQRT3_OVER_2 * tick_len - 0.055,
                tick_col,
                7.5,
                TextAlign::Center,
            );

            // Right edge (l = 0, r = f, t = 1-f): outward tick points up-right (+0.5, +sqrt3/2)
            let (rx, ry) = barycentric_to_cartesian(1.0 - f, 0.0, f, None);
            push_line(
                axes,
                vec![rx, rx + 0.5 * tick_len],
                vec![ry, ry + SQRT3_OVER_2 * tick_len],
                edge_col,
                0.85,
                LineStyle::Solid,
                1.0,
                12,
            );
            push_text(
                axes,
                val_str,
                rx + 0.5 * tick_len + 0.02,
                ry + SQRT3_OVER_2 * tick_len - 0.006,
                tick_col,
                7.5,
                TextAlign::Left,
            );
        }
    }

    if let Some(ref text) = cfg.tlabel {
        add_ternary_vertex_label(axes, "t", text.clone(), Some(label_col), 9.5, dark);
    }
    if let Some(ref text) = cfg.llabel {
        add_ternary_vertex_label(axes, "l", text.clone(), Some(label_col), 9.5, dark);
    }
    if let Some(ref text) = cfg.rlabel {
        add_ternary_vertex_label(axes, "r", text.clone(), Some(label_col), 9.5, dark);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    #[test]
    fn barycentric_vertices_and_roundtrip() {
        let vertices = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)];
        let expected_xy = [(0.5, SQRT3_OVER_2), (0.0, 0.0), (1.0, 0.0)];

        for ((t, l, r), (ex, ey)) in vertices.into_iter().zip(expected_xy) {
            let (x, y) = barycentric_to_cartesian(t, l, r, None);
            assert!((x - ex).abs() < 1e-12, "x={x} expected {ex}");
            assert!((y - ey).abs() < 1e-12, "y={y} expected {ey}");

            let (rt, rl, rr) = cartesian_to_barycentric(x, y, 100.0);
            assert!((rt - t * 100.0).abs() < 1e-12);
            assert!((rl - l * 100.0).abs() < 1e-12);
            assert!((rr - r * 100.0).abs() < 1e-12);
        }
    }

    #[test]
    fn barycentric_auto_normalizes_percent_and_zero_fallback() {
        let (x1, y1) = barycentric_to_cartesian(50.0, 25.0, 25.0, Some(100.0));
        let (x2, y2) = barycentric_to_cartesian(0.5, 0.25, 0.25, None);
        assert!((x1 - x2).abs() < 1e-12);
        assert!((y1 - y2).abs() < 1e-12);
        assert!((x1 - 0.5).abs() < 1e-12);
        assert!((y1 - 0.5 * SQRT3_OVER_2).abs() < 1e-12);

        // Degenerate zero triple falls back safely without NaN
        let (xz, yz) = barycentric_to_cartesian(0.0, 0.0, 0.0, Some(100.0));
        assert!(xz.is_finite() && yz.is_finite());
    }

    #[test]
    fn apply_ternary_frame_emits_grid_border_ticks_and_labels() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        let cfg = TernaryConfig {
            scale: 100.0,
            nticks: 5,
            grid: true,
            show_ticks: true,
            tlabel: Some("Clay (%)".to_string()),
            llabel: Some("Silt (%)".to_string()),
            rlabel: Some("Sand (%)".to_string()),
            ..TernaryConfig::default()
        };

        apply_ternary_frame(&mut ax, &cfg, false);

        assert_eq!(ax.config.xlim, Some((-0.17, 1.17)));
        assert_eq!(ax.config.ylim, Some((-0.15, SQRT3_OVER_2 + 0.14)));
        assert_eq!(ax.config.aspect, Some(1.0));
        assert_eq!(
            ax.config.spines,
            Some(SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            })
        );
        // 4*3 = 12 gridlines + 1 outer border + 4*3 = 12 outward ticks = 25 line series
        assert_eq!(ax.series.len(), 25);
        // 4*3 = 12 tick labels + 3 vertex labels = 15 annotations
        assert_eq!(ax.annotations.len(), 15);
        assert!(ax.annotations.iter().any(|a| a.text == "Clay (%)"));
        assert!(ax.annotations.iter().any(|a| a.text == "Silt (%)"));
        assert!(ax.annotations.iter().any(|a| a.text == "Sand (%)"));
        assert!(ax.annotations.iter().any(|a| a.text == "20"));
        assert!(ax.annotations.iter().any(|a| a.text == "80"));
    }

    #[test]
    fn fmt_tick_preserves_fractional_percentage_ticks() {
        assert_eq!(fmt_tick(20.0, 100.0), "20");
        assert_eq!(fmt_tick(12.5, 100.0), "12.5");
        assert_eq!(fmt_tick(33.33, 100.0), "33.33");
        assert_eq!(fmt_tick(100.0 / 3.0, 100.0), "33.33");
        assert_eq!(fmt_tick(200.0 / 3.0, 100.0), "66.67");
        assert_eq!(fmt_tick(6.25, 100.0), "6.25");
        assert_eq!(fmt_tick(0.25, 1.0), "0.25");
        assert_eq!(fmt_tick(-0.0, 100.0), "0");

        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        let cfg = TernaryConfig {
            scale: 100.0,
            nticks: 8,
            ..TernaryConfig::default()
        };
        apply_ternary_frame(&mut ax, &cfg, false);
        assert!(ax.annotations.iter().any(|a| a.text == "12.5"));
        assert!(ax.annotations.iter().any(|a| a.text == "37.5"));
    }
}
