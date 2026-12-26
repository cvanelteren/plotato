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

use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec, SeriesSpec, StepMode};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::f64::consts::PI;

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

// ===========================================================================
// 1. Native Chord Diagram
// ===========================================================================

/// Angular span of a single node sector in a [`ChordLayout`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChordSector {
    /// Node index in `0..n`.
    pub index: usize,
    /// Starting angle in radians (clockwise convention: `theta_start >= theta_end`).
    pub theta_start: f64,
    /// Ending angle in radians.
    pub theta_end: f64,
    /// Total flow magnitude represented by this node.
    pub total: f64,
}

/// Summary layout returned by [`apply_chord`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChordLayout {
    /// Computed sector arcs for each node.
    pub sectors: Vec<ChordSector>,
    /// Number of flow chord ribbons emitted.
    pub chord_count: usize,
    /// Whether the input matrix was detected as symmetric (undirected).
    pub is_symmetric: bool,
}

/// Configuration for [`apply_chord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChordConfig {
    /// Angular gap in degrees between adjacent outer sectors (default `1.2`).
    pub gap_deg: f64,
    /// Outer arc radius (default `1.0`).
    pub radius: f64,
    /// Inner arc radius where flow chords attach (default `0.92`).
    pub inner_radius: f64,
    /// Fill opacity of flow chord ribbons in `[0.0, 1.0]` (default `0.52`).
    pub alpha: f32,
    /// Fill opacity of outer node arc segments in `[0.0, 1.0]` (default `0.96`).
    pub arc_alpha: f32,
    /// Optional stroke color around outer arc segments (`None` uses theme-aware contrast).
    pub arc_edgecolor: Option<Color>,
    /// Stroke width of outer arc segments in pt (default `0.65`).
    pub arc_edgewidth: f64,
    /// Optional subtle stroke color for flow chord ribbons (`None` uses theme-aware hairline).
    pub ribbon_edgecolor: Option<Color>,
    /// Stroke width of flow chord ribbons in pt (default `0.25`).
    pub ribbon_edgewidth: f64,
    /// Whether to draw radial node labels outside `radius` (default `true`).
    pub show_labels: bool,
    /// When `true`, rotate labels radially outward (kept upright on both hemispheres);
    /// when `false` (default), align labels horizontally by quadrant.
    pub rotate_labels: bool,
    /// Radial distance multiplier for node labels relative to `radius` (default `1.07`).
    pub label_radius_scale: f64,
    /// Font size in pt for node labels (default `8.2`).
    pub fontsize: f64,
    /// Starting angle in degrees for the first sector (default `90.0` = 12 o'clock, clockwise).
    pub start_angle_deg: f64,
    /// Number of sample points along each quadratic Bezier ribbon curve (default `24`).
    pub bezier_steps: usize,
    /// Optional explicit per-node color palette.
    pub colors: Option<Vec<Color>>,
}

impl Default for ChordConfig {
    fn default() -> Self {
        Self {
            gap_deg: 1.2,
            radius: 1.0,
            inner_radius: 0.92,
            alpha: 0.52,
            arc_alpha: 0.96,
            arc_edgecolor: None,
            arc_edgewidth: 0.65,
            ribbon_edgecolor: None,
            ribbon_edgewidth: 0.25,
            show_labels: true,
            rotate_labels: false,
            label_radius_scale: 1.07,
            fontsize: 8.2,
            start_angle_deg: 90.0,
            bezier_steps: 24,
            colors: None,
        }
    }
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

/// Emit a native publication-grade circular chord diagram into `ax`.
///
/// `matrix` is a row-major `n * n` flow matrix with non-negative entries. Symmetric
/// matrices are rendered as undirected chords (one ribbon per unordered pair `i <= j`);
/// asymmetric matrices split each node's arc into outgoing and incoming sub-arcs.
pub fn apply_chord(
    ax: &mut AxesSpec,
    matrix: &[f64],
    n: usize,
    labels: &[&str],
    cfg: &ChordConfig,
    theme: &Theme,
) -> Result<ChordLayout, CoreError> {
    let expected = n.checked_mul(n).ok_or_else(|| {
        CoreError::InvalidSpec(format!("chord matrix dimension overflow: {n}x{n}"))
    })?;
    if matrix.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "chord matrix length ({}) != n*n ({expected})",
            matrix.len()
        )));
    }
    if !cfg.radius.is_finite()
        || !cfg.inner_radius.is_finite()
        || cfg.radius <= 0.0
        || cfg.inner_radius <= 0.0
        || cfg.inner_radius >= cfg.radius
    {
        return Err(CoreError::InvalidSpec(format!(
            "chord requires 0 < inner_radius ({}) < radius ({})",
            cfg.inner_radius, cfg.radius
        )));
    }
    if !cfg.gap_deg.is_finite() || cfg.gap_deg < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "chord gap_deg must be finite and non-negative, got {}",
            cfg.gap_deg
        )));
    }
    if matrix.iter().any(|&v| v.is_finite() && v < 0.0) {
        return Err(CoreError::InvalidSpec(
            "chord matrix entries must be non-negative".to_string(),
        ));
    }

    let r_out = cfg.radius;
    let r_in = cfg.inner_radius;
    let pad = if cfg.show_labels {
        1.38 * r_out
    } else {
        1.08 * r_out
    };

    if n == 0 {
        configure_circular_axes(ax, pad);
        return Ok(ChordLayout::default());
    }

    // Sanitize non-finite values to 0.0 while keeping finite non-negative values exact.
    let mat: Vec<f64> = matrix
        .iter()
        .map(|&v| if v.is_finite() && v > 0.0 { v } else { 0.0 })
        .collect();

    let mut is_sym = true;
    'sym: for i in 0..n {
        for j in (i + 1)..n {
            let a = mat[i * n + j];
            let b = mat[j * n + i];
            if (a - b).abs() > 1e-12 * (1.0 + a.max(b)) {
                is_sym = false;
                break 'sym;
            }
        }
    }

    let mut row_sums = vec![0.0; n];
    let mut col_sums = vec![0.0; n];
    for i in 0..n {
        for j in 0..n {
            let v = mat[i * n + j];
            row_sums[i] += v;
            col_sums[j] += v;
        }
    }
    let totals: Vec<f64> = (0..n)
        .map(|i| {
            if is_sym {
                row_sums[i]
            } else {
                row_sums[i] + col_sums[i]
            }
        })
        .collect();
    let grand_total: f64 = totals.iter().sum();

    if grand_total <= 0.0 {
        configure_circular_axes(ax, pad);
        return Ok(ChordLayout {
            sectors: Vec::new(),
            chord_count: 0,
            is_symmetric: is_sym,
        });
    }

    let mut gap_rad = cfg.gap_deg.to_radians();
    if gap_rad * (n as f64) >= 1.8 * PI {
        gap_rad = (0.5 * PI) / (n as f64);
    }
    let usable_rad = 2.0 * PI - gap_rad * (n as f64);

    let start_rad = if cfg.start_angle_deg.is_finite() {
        cfg.start_angle_deg.to_radians()
    } else {
        0.5 * PI
    };

    let mut cursor = start_rad;
    let mut sectors = Vec::with_capacity(n);
    for (i, &tot) in totals.iter().enumerate() {
        let span = usable_rad * (tot / grand_total);
        let t_start = cursor;
        let t_end = cursor - span;
        sectors.push(ChordSector {
            index: i,
            theta_start: t_start,
            theta_end: t_end,
            total: tot,
        });
        cursor = t_end - gap_rad;
    }

    let palette: Vec<Color> = (0..n)
        .map(|i| resolve_palette_color(cfg.colors.as_deref(), ax, theme, i))
        .collect();

    let dark = is_dark_theme(theme);
    let arc_ec = cfg.arc_edgecolor.or_else(|| {
        Some(if dark {
            Color::from_srgb_u8(0xd8, 0xe0, 0xe8)
        } else {
            Color::from_srgb_u8(0x22, 0x25, 0x2a)
        })
    });
    let ribbon_ec = cfg.ribbon_edgecolor.or_else(|| {
        Some(if dark {
            Color::from_srgb_u8(0x16, 0x1b, 0x22)
        } else {
            Color::WHITE
        })
    });
    let ribbon_alpha = cfg.alpha.clamp(0.0, 1.0);
    let arc_alpha = cfg.arc_alpha.clamp(0.0, 1.0);
    let ribbon_ew = if cfg.ribbon_edgewidth.is_finite() && cfg.ribbon_edgewidth >= 0.0 {
        cfg.ribbon_edgewidth
    } else {
        0.25
    };
    let arc_ew = if cfg.arc_edgewidth.is_finite() && cfg.arc_edgewidth >= 0.0 {
        cfg.arc_edgewidth
    } else {
        0.65
    };
    let bezier_steps = cfg.bezier_steps.max(8);

    // Emit flow chord ribbons first so outer arc borders sit crisply on top.
    let mut chord_count = 0usize;
    let mut push_ribbon = |a0: f64, a1: f64, b0: f64, b1: f64, col: Color, self_loop: bool| {
        let p_a0 = [r_in * a0.cos(), r_in * a0.sin()];
        let p_a1 = [r_in * a1.cos(), r_in * a1.sin()];
        let p_b0 = [r_in * b0.cos(), r_in * b0.sin()];
        let p_b1 = [r_in * b1.cos(), r_in * b1.sin()];

        let points = if self_loop {
            let tm = 0.5 * (a0 + b1);
            let ctrl = [0.30 * r_in * tm.cos(), 0.30 * r_in * tm.sin()];
            let mut poly = arc_points(r_in, a0, b1, 10);
            let curve = quad_bezier_points(p_b1, ctrl, p_a0, bezier_steps);
            if curve.len() > 2 {
                poly.extend_from_slice(&curve[1..curve.len() - 1]);
            }
            poly
        } else {
            let ctrl = [0.0, 0.0];
            let c1 = quad_bezier_points(p_a1, ctrl, p_b0, bezier_steps);
            let arc_b = arc_points(r_in, b0, b1, 6);
            let c2 = quad_bezier_points(p_b1, ctrl, p_a0, bezier_steps);
            let arc_a = arc_points(r_in, a0, a1, 6);
            let mut poly = Vec::with_capacity(c1.len() + arc_b.len() + c2.len() + arc_a.len());
            poly.extend_from_slice(&c1);
            if arc_b.len() > 1 {
                poly.extend_from_slice(&arc_b[1..]);
            }
            if c2.len() > 1 {
                poly.extend_from_slice(&c2[1..]);
            }
            if arc_a.len() > 2 {
                poly.extend_from_slice(&arc_a[1..arc_a.len() - 1]);
            }
            poly
        };

        ax.patches.push(PatchSpec::Polygon {
            points,
            facecolor: col,
            edgecolor: ribbon_ec,
            edgewidth: ribbon_ew,
            alpha: ribbon_alpha,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        chord_count += 1;
    };

    if is_sym {
        let mut sub_cursor: Vec<f64> = sectors.iter().map(|s| s.theta_start).collect();
        for i in 0..n {
            if totals[i] <= 0.0 {
                continue;
            }
            let span_i = sectors[i].theta_start - sectors[i].theta_end;
            for j in i..n {
                let val = mat[i * n + j];
                if val <= 0.0 || totals[j] <= 0.0 {
                    continue;
                }
                if i == j {
                    let da = span_i * (val / totals[i]);
                    let a0 = sub_cursor[i];
                    let a1 = a0 - da;
                    sub_cursor[i] = a1;
                    push_ribbon(a0, a1, a0, a1, palette[i], true);
                } else {
                    let span_j = sectors[j].theta_start - sectors[j].theta_end;
                    let da = span_i * (val / totals[i]);
                    let db = span_j * (val / totals[j]);
                    let a0 = sub_cursor[i];
                    let a1 = a0 - da;
                    sub_cursor[i] = a1;
                    let b0 = sub_cursor[j];
                    let b1 = b0 - db;
                    sub_cursor[j] = b1;
                    push_ribbon(a0, a1, b0, b1, palette[i], false);
                }
            }
        }
    } else {
        let mut out_cursor: Vec<f64> = sectors.iter().map(|s| s.theta_start).collect();
        let mut in_cursor: Vec<f64> = (0..n)
            .map(|i| {
                if totals[i] > 0.0 {
                    let span_i = sectors[i].theta_start - sectors[i].theta_end;
                    sectors[i].theta_start - span_i * (row_sums[i] / totals[i])
                } else {
                    sectors[i].theta_start
                }
            })
            .collect();
        for i in 0..n {
            if totals[i] <= 0.0 {
                continue;
            }
            let span_i = sectors[i].theta_start - sectors[i].theta_end;
            for j in 0..n {
                let val = mat[i * n + j];
                if val <= 0.0 || totals[j] <= 0.0 {
                    continue;
                }
                let span_j = sectors[j].theta_start - sectors[j].theta_end;
                let da = span_i * (val / totals[i]);
                let db = span_j * (val / totals[j]);
                let a0 = out_cursor[i];
                let a1 = a0 - da;
                out_cursor[i] = a1;
                let b0 = in_cursor[j];
                let b1 = b0 - db;
                in_cursor[j] = b1;
                push_ribbon(a0, a1, b0, b1, palette[i], i == j);
            }
        }
    }

    // Emit outer annular arc segments on top of ribbon endpoints.
    for (i, sec) in sectors.iter().enumerate() {
        if (sec.theta_start - sec.theta_end).abs() > 1e-9 {
            let poly = annular_sector_polygon(r_in, r_out, sec.theta_start, sec.theta_end, 10);
            ax.patches.push(PatchSpec::Polygon {
                points: poly,
                facecolor: palette[i],
                edgecolor: arc_ec,
                edgewidth: arc_ew,
                alpha: arc_alpha,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }
    }

    // Emit radial/aligned node labels outside the outer radius.
    if cfg.show_labels {
        let lbl_col = theme_text_color(theme);
        let fontsize = if cfg.fontsize.is_finite() && cfg.fontsize > 0.0 {
            cfg.fontsize
        } else {
            8.2
        };
        let r_lbl = r_out
            * if cfg.label_radius_scale.is_finite() && cfg.label_radius_scale > 1.0 {
                cfg.label_radius_scale
            } else {
                1.07
            };

        for (i, sec) in sectors.iter().enumerate() {
            let text = if labels.is_empty() {
                format!("N{i}")
            } else if let Some(&lbl) = labels.get(i) {
                if lbl.is_empty() {
                    continue;
                }
                lbl.to_string()
            } else {
                continue;
            };
            let tm = 0.5 * (sec.theta_start + sec.theta_end);
            let lx = r_lbl * tm.cos();
            let ly = r_lbl * tm.sin();

            let (align, rotation_deg) = if cfg.rotate_labels {
                let deg = tm.to_degrees().rem_euclid(360.0);
                if deg > 90.0 && deg < 270.0 {
                    (TextAlign::Right, deg - 180.0)
                } else {
                    let rot = if deg > 270.0 { deg - 360.0 } else { deg };
                    (TextAlign::Left, rot)
                }
            } else {
                let c = tm.cos();
                let ha = if c.abs() < 0.25 {
                    TextAlign::Center
                } else if c > 0.0 {
                    TextAlign::Left
                } else {
                    TextAlign::Right
                };
                (ha, 0.0)
            };

            push_annotation(ax, text, lx, ly, lbl_col, fontsize, align, rotation_deg);
        }
    }

    configure_circular_axes(ax, pad);

    Ok(ChordLayout {
        sectors,
        chord_count,
        is_symmetric: is_sym,
    })
}

// ===========================================================================
// 2. Parallel Coordinates
// ===========================================================================

/// Configuration for [`apply_parallel_coords`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParallelCoordsConfig {
    /// Normalize each column independently to `[0, 1]` (default `true`).
    /// When `false`, all columns share the global `[min, max]` vertical scale.
    pub normalize: bool,
    /// Render observation curves as smooth cubic Catmull-Rom splines (default `false`).
    pub curved: bool,
    /// Interpolation subdivisions per column span when `curved == true` (default `16`).
    pub curve_steps: usize,
    /// Stroke width of observation lines in pt (default `1.25`).
    pub linewidth: f64,
    /// Line opacity of observation curves in `[0.0, 1.0]` (default `0.65`).
    pub alpha: f32,
    /// Optional color of vertical column axis rails (`None` uses theme axes edgecolor).
    pub rail_color: Option<Color>,
    /// Line width of vertical column axis rails in pt (default `0.9`).
    pub rail_linewidth: f64,
    /// Whether to annotate each column's min and max values at the bottom and top (default `true`).
    pub show_bounds: bool,
    /// Font size in pt for min/max bound annotations (default `7.0`).
    pub bounds_fontsize: f64,
    /// Optional explicit per-group color palette.
    pub colors: Option<Vec<Color>>,
}

impl Default for ParallelCoordsConfig {
    fn default() -> Self {
        Self {
            normalize: true,
            curved: false,
            curve_steps: 16,
            linewidth: 1.25,
            alpha: 0.65,
            rail_color: None,
            rail_linewidth: 0.9,
            show_bounds: true,
            bounds_fontsize: 7.0,
            colors: None,
        }
    }
}

/// Summary layout returned by [`apply_parallel_coords`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParallelCoordsLayout {
    /// `(min, max)` finite data bounds for each column.
    pub column_bounds: Vec<(f64, f64)>,
    /// Number of plotted observation curves.
    pub curve_count: usize,
    /// Number of distinct groups observed.
    pub group_count: usize,
}

fn catmull_rom_parallel_curve(xs_in: &[f64], ys_in: &[f64], steps: usize) -> (Vec<f64>, Vec<f64>) {
    let k = xs_in.len();
    if k <= 2 {
        return (xs_in.to_vec(), ys_in.to_vec());
    }
    let s = steps.max(4);
    let mut xs = Vec::with_capacity((k - 1) * s + 1);
    let mut ys = Vec::with_capacity((k - 1) * s + 1);

    for i in 0..(k - 1) {
        let p0 = ys_in[i.saturating_sub(1)];
        let p1 = ys_in[i];
        let p2 = ys_in[i + 1];
        let p3 = ys_in[(i + 2).min(k - 1)];
        let x1 = xs_in[i];
        let x2 = xs_in[i + 1];

        let n_seg = if i + 1 == k - 1 { s + 1 } else { s };
        for step in 0..n_seg {
            let t = (step as f64) / (s as f64);
            let t2 = t * t;
            let t3 = t2 * t;
            let y_val = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            xs.push(x1 + t * (x2 - x1));
            ys.push(y_val);
        }
    }

    (xs, ys)
}

/// Emit a native parallel coordinates plot into `ax`.
///
/// - Each feature column in `columns` is drawn as a vertical rail (`PatchSpec::VLine`)
///   at `x = 0, 1, ..., n_cols - 1`, with min/max annotations at bottom and top.
/// - Each observation row is drawn as a colored polyline (or cubic Catmull-Rom curve
///   when `cfg.curved == true`) colored by its class in `group_ids`.
/// - The first observation of each class attaches its label from `group_labels` so
///   `ax` legends show one entry per class.
pub fn apply_parallel_coords(
    ax: &mut AxesSpec,
    columns: &[&str],
    rows: &[&[f64]],
    group_ids: &[usize],
    group_labels: &[&str],
    cfg: &ParallelCoordsConfig,
    theme: &Theme,
) -> Result<ParallelCoordsLayout, CoreError> {
    let n_cols = columns.len();
    if n_cols < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "parallel_coords requires at least 2 columns, got {n_cols}"
        )));
    }
    for (r_idx, row) in rows.iter().enumerate() {
        if row.len() != n_cols {
            return Err(CoreError::DataLengthMismatch(format!(
                "parallel_coords row {r_idx} length ({}) != columns length ({n_cols})",
                row.len()
            )));
        }
    }
    if !group_ids.is_empty() && group_ids.len() != rows.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "parallel_coords group_ids length ({}) != rows length ({})",
            group_ids.len(),
            rows.len()
        )));
    }

    // Compute per-column and global finite min/max.
    let mut col_bounds = Vec::with_capacity(n_cols);
    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;

    for c in 0..n_cols {
        let mut cmin = f64::INFINITY;
        let mut cmax = f64::NEG_INFINITY;
        for row in rows {
            let v = row[c];
            if v.is_finite() {
                if v < cmin {
                    cmin = v;
                }
                if v > cmax {
                    cmax = v;
                }
                if v < global_min {
                    global_min = v;
                }
                if v > global_max {
                    global_max = v;
                }
            }
        }
        if !cmin.is_finite() || !cmax.is_finite() {
            cmin = 0.0;
            cmax = 1.0;
        }
        col_bounds.push((cmin, cmax));
    }

    if !global_min.is_finite() || !global_max.is_finite() {
        global_min = 0.0;
        global_max = 1.0;
    }

    let (y_lo, y_hi) = if cfg.normalize {
        (0.0, 1.0)
    } else if (global_max - global_min).abs() > 1e-15 {
        (global_min, global_max)
    } else {
        (global_min - 1.0, global_max + 1.0)
    };
    let y_span = (y_hi - y_lo).max(1e-12);
    let y_pad = 0.14 * y_span;
    let ylim_lo = y_lo - y_pad;
    let ylim_hi = y_hi + y_pad;
    let rail_ymin_frac = y_pad / (y_span + 2.0 * y_pad);
    let rail_ymax_frac = 1.0 - rail_ymin_frac;

    let rail_col = cfg.rail_color.unwrap_or(theme.axes_edgecolor);
    let rail_lw = if cfg.rail_linewidth.is_finite() && cfg.rail_linewidth > 0.0 {
        cfg.rail_linewidth
    } else {
        0.9
    };
    let bounds_col = theme_muted_text_color(theme);
    let bounds_fs = if cfg.bounds_fontsize.is_finite() && cfg.bounds_fontsize > 0.0 {
        cfg.bounds_fontsize
    } else {
        7.0
    };

    // Emit crisp vertical axis rails and column min/max annotations.
    for (c, &(cmin, cmax)) in col_bounds.iter().enumerate() {
        let xc = c as f64;
        ax.patches.push(PatchSpec::VLine {
            x: xc,
            ymin_frac: rail_ymin_frac,
            ymax_frac: rail_ymax_frac,
            color: rail_col,
            linewidth: rail_lw,
            linestyle: LineStyle::Solid,
            alpha: 0.78,
            label: None,
            zorder: None,
        });

        if cfg.show_bounds {
            let (lbl_lo, lbl_hi) = if cfg.normalize {
                (cmin, cmax)
            } else {
                (cmin, cmax)
            };
            push_annotation(
                ax,
                format_compact_value(lbl_lo),
                xc,
                y_lo - 0.075 * y_span,
                bounds_col,
                bounds_fs,
                TextAlign::Center,
                0.0,
            );
            push_annotation(
                ax,
                format_compact_value(lbl_hi),
                xc,
                y_hi + 0.055 * y_span,
                bounds_col,
                bounds_fs,
                TextAlign::Center,
                0.0,
            );
        }
    }

    // Plot each observation grouped by class.
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.25
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let curve_steps = cfg.curve_steps.max(4);

    let mut seen_groups: HashSet<usize> = HashSet::new();
    let mut curve_count = 0usize;

    for (r_idx, row) in rows.iter().enumerate() {
        let gid = group_ids.get(r_idx).copied().unwrap_or(0);
        let is_first_for_group = seen_groups.insert(gid);
        let col = resolve_palette_color(cfg.colors.as_deref(), ax, theme, gid);

        let mut group_label = if is_first_for_group {
            group_labels
                .get(gid)
                .filter(|s| !s.is_empty())
                .map(|s| (*s).to_string())
        } else {
            None
        };

        // Split observation into contiguous finite runs so NaNs never corrupt paths.
        let mut run_x: Vec<f64> = Vec::with_capacity(n_cols);
        let mut run_y: Vec<f64> = Vec::with_capacity(n_cols);

        let mut flush_run = |rx: &mut Vec<f64>, ry: &mut Vec<f64>, lbl: &mut Option<String>| {
            if rx.len() >= 2 {
                let (px, py) = if cfg.curved {
                    catmull_rom_parallel_curve(rx, ry, curve_steps)
                } else {
                    (rx.clone(), ry.clone())
                };
                let zorder = ax.series.len() as i32;
                ax.series.push(SeriesSpec::Line {
                    x: px,
                    y: py,
                    label: lbl.take(),
                    color: col,
                    linewidth: lw,
                    linestyle: LineStyle::Solid,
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
                curve_count += 1;
            }
            rx.clear();
            ry.clear();
        };

        for (c, &v) in row.iter().enumerate() {
            if v.is_finite() {
                let yv = if cfg.normalize {
                    let (cmin, cmax) = col_bounds[c];
                    let span = cmax - cmin;
                    if span.abs() > 1e-15 {
                        (v - cmin) / span
                    } else {
                        0.5
                    }
                } else {
                    v
                };
                run_x.push(c as f64);
                run_y.push(yv);
            } else {
                flush_run(&mut run_x, &mut run_y, &mut group_label);
            }
        }
        flush_run(&mut run_x, &mut run_y, &mut group_label);
    }

    // Configure clean feature column x-ticks and axes framing.
    ax.config.xlim = Some((-0.35, (n_cols - 1) as f64 + 0.35));
    ax.config.ylim = Some((ylim_lo, ylim_hi));
    ax.config.xticks = Some((0..n_cols).map(|i| i as f64).collect());
    ax.config.xticklabels = Some(columns.iter().map(|s| (*s).to_string()).collect());
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);

    if cfg.normalize {
        ax.config.yticks = Some(Vec::new());
        ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            left: false,
            bottom: true,
        });
    } else {
        ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            left: true,
            bottom: true,
        });
    }

    Ok(ParallelCoordsLayout {
        column_bounds: col_bounds,
        curve_count,
        group_count: seen_groups.len(),
    })
}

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
        let bg_alpha = (bg.a as f32).min(0.28);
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

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    fn fresh_axes() -> AxesSpec {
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

    #[test]
    fn chord_symmetric_and_directed_emit_arcs_ribbons_and_labels() {
        let theme = Theme::ultraplot();

        // Symmetric 3x3 matrix with a self-loop on node 0
        let mut ax_sym = fresh_axes();
        let sym = [
            2.0, 5.0, 3.0, //
            5.0, 0.0, 4.0, //
            3.0, 4.0, 0.0, //
        ];
        let layout = apply_chord(
            &mut ax_sym,
            &sym,
            3,
            &["North", "East", "West"],
            &ChordConfig::default(),
            &theme,
        )
        .expect("symmetric chord succeeds");

        assert!(layout.is_symmetric);
        assert_eq!(layout.sectors.len(), 3);
        // Pairs: (0,0), (0,1), (0,2), (1,2) => 4 ribbons
        assert_eq!(layout.chord_count, 4);
        // 4 ribbons + 3 outer arc polygons = 7 polygon patches
        assert_eq!(ax_sym.patches.len(), 7);
        assert_eq!(ax_sym.annotations.len(), 3);
        assert_eq!(ax_sym.config.aspect, Some(1.0));
        assert_eq!(ax_sym.config.spines, Some(no_spines()));
        assert_eq!(ax_sym.config.xticks, Some(Vec::new()));
        assert_eq!(ax_sym.config.yticks, Some(Vec::new()));
        let (xlo, xhi) = ax_sym.config.xlim.unwrap();
        let (ylo, yhi) = ax_sym.config.ylim.unwrap();
        assert!((xlo - ylo).abs() < 1e-12 && (xhi - yhi).abs() < 1e-12);

        // Total angular span + gaps sums to 2*pi
        let gap_rad = ChordConfig::default().gap_deg.to_radians();
        let sum_span: f64 = layout
            .sectors
            .iter()
            .map(|s| s.theta_start - s.theta_end)
            .sum();
        assert!((sum_span + 3.0 * gap_rad - 2.0 * PI).abs() < 1e-9);

        // Directed asymmetric 3x3 matrix with rotated radial labels
        let mut ax_dir = fresh_axes();
        let dir = [
            0.0, 6.0, 2.0, //
            1.0, 0.0, 5.0, //
            4.0, 0.0, 1.0, //
        ];
        let cfg_rot = ChordConfig {
            rotate_labels: true,
            gap_deg: 2.5,
            ..ChordConfig::default()
        };
        let dir_layout = apply_chord(&mut ax_dir, &dir, 3, &["A", "B", "C"], &cfg_rot, &theme)
            .expect("directed chord succeeds");
        assert!(!dir_layout.is_symmetric);
        assert_eq!(dir_layout.chord_count, 6);
        assert_eq!(ax_dir.patches.len(), 6 + 3);
        assert_eq!(ax_dir.annotations.len(), 3);
        // Upright rotation stays within [-90, 90]
        for ann in &ax_dir.annotations {
            assert!(
                ann.rotation_deg >= -90.0 - 1e-9 && ann.rotation_deg <= 90.0 + 1e-9,
                "rotation {} out of upright range",
                ann.rotation_deg
            );
        }
    }

    #[test]
    fn chord_validation_catches_bad_dimensions_radii_and_negatives() {
        let theme = Theme::ultraplot();
        let mut ax = fresh_axes();

        // Wrong flat length
        assert!(matches!(
            apply_chord(
                &mut ax,
                &[1.0, 2.0, 3.0],
                2,
                &[],
                &ChordConfig::default(),
                &theme
            ),
            Err(CoreError::DataLengthMismatch(_))
        ));

        // Negative matrix entry
        assert!(matches!(
            apply_chord(
                &mut ax,
                &[0.0, -1.0, 1.0, 0.0],
                2,
                &[],
                &ChordConfig::default(),
                &theme
            ),
            Err(CoreError::InvalidSpec(_))
        ));

        // inner_radius >= radius
        let bad_cfg = ChordConfig {
            radius: 1.0,
            inner_radius: 1.0,
            ..ChordConfig::default()
        };
        assert!(matches!(
            apply_chord(&mut ax, &[0.0, 1.0, 1.0, 0.0], 2, &[], &bad_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
    }

    #[test]
    fn parallel_coords_normalized_and_curved_with_group_legends() {
        let theme = Theme::ultraplot();
        let cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"];
        let r0 = [5.1, 3.5, 1.4, 0.2];
        let r1 = [4.9, 3.0, 1.4, 0.2];
        let r2 = [7.0, 3.2, 4.7, 1.4];
        let r3 = [6.3, 3.3, 6.0, 2.5];
        let rows: [&[f64]; 4] = [&r0, &r1, &r2, &r3];
        let gids = [0, 0, 1, 2];
        let glabels = ["Setosa", "Versicolor", "Virginica"];

        // Straight normalized
        let mut ax_norm = fresh_axes();
        let layout = apply_parallel_coords(
            &mut ax_norm,
            &cols,
            &rows,
            &gids,
            &glabels,
            &ParallelCoordsConfig::default(),
            &theme,
        )
        .expect("parallel_coords succeeds");

        assert_eq!(layout.column_bounds.len(), 4);
        assert!((layout.column_bounds[0].0 - 4.9).abs() < 1e-12);
        assert!((layout.column_bounds[0].1 - 7.0).abs() < 1e-12);
        assert_eq!(layout.curve_count, 4);
        assert_eq!(layout.group_count, 3);
        // 4 VLine rails
        assert_eq!(ax_norm.patches.len(), 4);
        assert!(
            ax_norm
                .patches
                .iter()
                .all(|p| matches!(p, PatchSpec::VLine { .. }))
        );
        // 2 bound annotations (min + max) per column = 8
        assert_eq!(ax_norm.annotations.len(), 8);
        // Column names on x-ticks
        assert_eq!(
            ax_norm.config.xticklabels.as_deref(),
            Some(
                &[
                    "Sepal L".to_string(),
                    "Sepal W".to_string(),
                    "Petal L".to_string(),
                    "Petal W".to_string()
                ][..]
            )
        );
        // Exactly 3 legend entries (one per class, no duplicate for group 0)
        assert_eq!(ax_norm.auto_legend_entries().len(), 3);

        // Check normalized y endpoints lie in [0, 1]
        for ser in &ax_norm.series {
            if let SeriesSpec::Line { y, .. } = ser {
                assert_eq!(y.len(), 4);
                assert!(y.iter().all(|&v| (-1e-12..=1.0 + 1e-12).contains(&v)));
            }
        }

        // Smooth curved + unnormalized shared scale
        let mut ax_curved = fresh_axes();
        let cfg_curved = ParallelCoordsConfig {
            normalize: false,
            curved: true,
            curve_steps: 12,
            ..ParallelCoordsConfig::default()
        };
        apply_parallel_coords(
            &mut ax_curved,
            &cols,
            &rows,
            &gids,
            &glabels,
            &cfg_curved,
            &theme,
        )
        .expect("curved parallel_coords succeeds");

        // 3 intervals * 12 steps + 1 = 37 samples per Catmull-Rom curve
        if let SeriesSpec::Line { x, y, .. } = &ax_curved.series[0] {
            assert_eq!(x.len(), 37);
            assert_eq!(y.len(), 37);
            // Passes exactly through each column data point
            assert!((y[0] - 5.1).abs() < 1e-12);
            assert!((y[12] - 3.5).abs() < 1e-12);
            assert!((y[24] - 1.4).abs() < 1e-12);
            assert!((y[36] - 0.2).abs() < 1e-12);
        } else {
            panic!("expected Line series");
        }
        // Unnormalized keeps left spine and yticks auto
        assert!(ax_curved.config.yticks.is_none());
        assert!(ax_curved.config.spines.unwrap().left);
    }

    #[test]
    fn parallel_coords_validation_errors() {
        let theme = Theme::ultraplot();
        let mut ax = fresh_axes();
        let row = [1.0, 2.0];

        // Fewer than 2 columns
        assert!(matches!(
            apply_parallel_coords(
                &mut ax,
                &["OnlyOne"],
                &[],
                &[],
                &[],
                &ParallelCoordsConfig::default(),
                &theme
            ),
            Err(CoreError::InvalidSpec(_))
        ));

        // Mismatched row width
        assert!(matches!(
            apply_parallel_coords(
                &mut ax,
                &["A", "B", "C"],
                &[&row[..]],
                &[],
                &[],
                &ParallelCoordsConfig::default(),
                &theme
            ),
            Err(CoreError::DataLengthMismatch(_))
        ));

        // Mismatched group_ids length
        assert!(matches!(
            apply_parallel_coords(
                &mut ax,
                &["A", "B"],
                &[&row[..]],
                &[0, 1],
                &[],
                &ParallelCoordsConfig::default(),
                &theme
            ),
            Err(CoreError::DataLengthMismatch(_))
        ));
    }

    #[test]
    fn radar_polygonal_and_circular_emit_grid_spokes_polygons_and_legend() {
        let theme = Theme::ultraplot();
        let axes_labels = ["Speed", "Power", "Range", "Accuracy", "Cost"];
        let s_a = [0.9, 0.7, 0.8, 0.85, 0.6];
        let s_b = [0.6, 0.95, 0.65, 0.75, 0.9];
        let series: [(&str, &[f64]); 2] = [("Model A", &s_a), ("Model B", &s_b)];

        // Default polygonal web with 4 rings
        let mut ax_poly = fresh_axes();
        let layout = apply_radar(
            &mut ax_poly,
            &axes_labels,
            &series,
            &RadarConfig::default(),
            &theme,
        )
        .expect("polygonal radar succeeds");

        assert_eq!(layout.angles_rad.len(), 5);
        assert_eq!(layout.series_count, 2);
        assert!((layout.r_lim.0 - 0.0).abs() < 1e-12);
        assert!((layout.r_lim.1 - 0.95).abs() < 1e-12);
        // 2 filled series polygons
        assert_eq!(ax_poly.patches.len(), 2);
        // 4 grid rings + 5 spokes + 2 series perimeters = 11 Line series
        assert_eq!(ax_poly.series.len(), 4 + 5 + 2);
        // 4 ring value labels + 5 spoke labels = 9 annotations
        assert_eq!(ax_poly.annotations.len(), 9);
        // 2 legend entries for Model A & Model B
        let entries = ax_poly.auto_legend_entries();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].label, "Model A");
        assert_eq!(entries[1].label, "Model B");
        // Clean hidden Cartesian chrome + equal aspect
        assert_eq!(ax_poly.config.aspect, Some(1.0));
        assert_eq!(ax_poly.config.spines, Some(no_spines()));
        assert_eq!(ax_poly.config.xticks, Some(Vec::new()));
        assert_eq!(ax_poly.config.yticks, Some(Vec::new()));

        // Circular rings + explicit r_lim + bg_color
        let mut ax_circ = fresh_axes();
        let cfg_circ = RadarConfig {
            n_rings: 5,
            circular: true,
            r_lim: Some((0.0, 1.0)),
            bg_color: Some(Color::from_srgb_u8(0xf4, 0xf6, 0xf9)),
            ..RadarConfig::default()
        };
        apply_radar(&mut ax_circ, &axes_labels, &series, &cfg_circ, &theme)
            .expect("circular radar succeeds");
        // 1 bg polygon + 2 series polygons = 3 patches
        assert_eq!(ax_circ.patches.len(), 3);
        // First ring has 97 circular points
        if let SeriesSpec::Line { x, .. } = &ax_circ.series[0] {
            assert_eq!(x.len(), 97);
        } else {
            panic!("expected circular ring Line");
        }
    }

    #[test]
    fn radar_validation_errors() {
        let theme = Theme::ultraplot();
        let mut ax = fresh_axes();
        let v2 = [1.0, 2.0];
        let v3 = [1.0, 2.0, 3.0];

        // Fewer than 3 axes
        assert!(matches!(
            apply_radar(
                &mut ax,
                &["A", "B"],
                &[("S", &v2)],
                &RadarConfig::default(),
                &theme
            ),
            Err(CoreError::InvalidSpec(_))
        ));

        // Mismatched series length
        assert!(matches!(
            apply_radar(
                &mut ax,
                &["A", "B", "C", "D"],
                &[("S", &v3)],
                &RadarConfig::default(),
                &theme
            ),
            Err(CoreError::DataLengthMismatch(_))
        ));

        // Invalid r_lim
        let bad_cfg = RadarConfig {
            r_lim: Some((5.0, 2.0)),
            ..RadarConfig::default()
        };
        assert!(matches!(
            apply_radar(&mut ax, &["A", "B", "C"], &[("S", &v3)], &bad_cfg, &theme),
            Err(CoreError::InvalidSpec(_))
        ));
    }
}
