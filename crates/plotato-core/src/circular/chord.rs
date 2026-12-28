use crate::CoreError;
use crate::spec::{AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, HatchPattern, TextAlign, Theme};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

use super::{
    annular_sector_polygon, arc_points, configure_circular_axes, push_annotation,
    quad_bezier_points, resolve_palette_color, theme_text_color,
};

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
