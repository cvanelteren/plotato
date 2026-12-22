//! Binary and ternary phase-diagram tie-lines with exact lever-rule fractions,
//! plus a pure-Rust 2D skeletal chemical structure renderer.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], [`AnnotationSpec`],
//! and optional 1:1 [`InsetSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU,
//! Typst, and interactive HTML render identically:
//! - [`apply_tie_line`] and [`apply_ternary_tie_line`] — binary isothermal and
//!   barycentric ternary tie-lines with overall composition markers, exact lever-rule
//!   phase fractions (`f_alpha + f_beta = 1`), and optional lever-arm caliper brackets
//!   with percentage labels.
//! - [`Molecule2D`], [`Atom2D`], [`Bond2D`], [`BondOrder`], and [`apply_molecule2d`] —
//!   pure-Rust 2D skeletal structure primitive supporting single, double, triple,
//!   aromatic, filled-wedge, and hashed-dash bonds, CPK heteroatom coloring,
//!   implicit skeletal carbons, white-halo element labels, direct or inset placement,
//!   and built-in presets (`benzene`, `caffeine`, `aspirin`, `water`).

use super::{
    configure_blank_axes, halo_color_for_axes, make_annotation, make_fill_between,
    make_line_series, make_scatter_series, sanitize_alpha, sanitize_positive, srgb_hex,
    trimmed_non_empty, validate_finite, validate_non_negative_finite, validate_positive_finite,
    with_halo,
};
use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, InsetSpec, PatchSpec, SeriesSpec};
use crate::ternary::{SQRT3_OVER_2, barycentric_to_cartesian};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

/// Default accent color for overall composition markers (`#c0392b`, crimson).
const DEFAULT_OVERALL_COLOR: Color = srgb_hex(0xc0, 0x39, 0x2b);

/// Maximum perpendicular distance in unit-triangle coordinates for a ternary overall
/// composition to be considered collinear with the tie-line (mass-balance gating).
const TERNARY_COLLINEAR_TOL: f64 = 1e-6;

// ============================================================================
// 1. Binary & Ternary Tie-Lines + Lever Rule
// ============================================================================

/// Exact lever-rule phase fractions and projected coordinates for a tie-line.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LeverRuleResult {
    /// Phase fraction of the alpha phase: `(x_beta - x_0) / (x_beta - x_alpha)`
    /// (or the exact barycentric/Cartesian projection fraction along a ternary tie-line).
    pub f_alpha: f64,
    /// Phase fraction of the beta phase (`1.0 - f_alpha`).
    pub f_beta: f64,
    /// `true` when the overall composition lies on the closed segment between the two
    /// phase boundary endpoints (`0.0 <= f_alpha <= 1.0`, within floating-point tolerance,
    /// and `off_line_distance <= 1e-6` for ternary tie-lines so mass conservation holds).
    pub on_segment: bool,
    /// Perpendicular distance from the overall composition to the tie-line
    /// (always `0.0` for binary isothermal tie-lines).
    pub off_line_distance: f64,
    /// Cartesian `(x, y)` coordinates of the alpha phase endpoint.
    pub alpha_xy: (f64, f64),
    /// Cartesian `(x, y)` coordinates of the beta phase endpoint.
    pub beta_xy: (f64, f64),
    /// Cartesian `(x, y)` coordinates of the overall composition point.
    pub overall_xy: (f64, f64),
}

/// Visual and annotation configuration for [`apply_tie_line`] and [`apply_ternary_tie_line`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TieLineConfig {
    /// Tie-line stroke color (defaults to `theme.label_color`).
    pub color: Option<Color>,
    /// Tie-line stroke width in pt (default `1.8`).
    pub linewidth: f64,
    /// Tie-line dash style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Opacity `[0.0, 1.0]` for tie-line and brackets (default `0.95`).
    pub alpha: f32,
    /// Optional legend label attached to the tie-line segment.
    pub label: Option<String>,
    /// Whether to draw phase-boundary endpoint markers (default `true`).
    pub show_endpoints: bool,
    /// Whether to draw the overall composition marker at `x0` (default `true`).
    pub show_overall: bool,
    /// Color for the overall composition marker (defaults to `#c0392b`).
    pub overall_color: Option<Color>,
    /// Marker area in pt^2 for endpoints and overall marker (default `42.0`).
    pub marker_size: f64,
    /// Whether to draw crisp lever-arm brackets with percentage labels (default `true`).
    pub show_brackets: bool,
    /// Color for the lever-arm brackets and labels (defaults to tie-line `color`).
    pub bracket_color: Option<Color>,
    /// Perpendicular offset of lever-arm brackets as a fraction of axes span (default `0.06`;
    /// negative values place the brackets on the opposite/lower side of the tie-line).
    pub bracket_offset: f64,
    /// Height of the caliper end-ticks as a fraction of axes span (default `0.024`).
    pub bracket_tick_height: f64,
    /// Optional target y-coordinate for vertical composition drop-lines on binary diagrams.
    pub drop_y: Option<f64>,
    /// Display symbol/name for the alpha phase in lever-arm labels (default `"\\alpha"`).
    pub alpha_phase_name: String,
    /// Display symbol/name for the beta phase in lever-arm labels (default `"\\beta"`).
    pub beta_phase_name: String,
    /// Optional callout label near the overall composition marker (e.g. `Some("$x_0$")`).
    pub overall_label: Option<String>,
    /// Decimal places for percentage labels (default `1`, e.g. `62.5%`).
    pub percent_decimals: usize,
    /// Font size in pt for bracket and composition labels (default `8.5`).
    pub font_size: f64,
    /// Optional simplex scale divisor for ternary tie-lines (must be finite and `> 0` when set,
    /// e.g. `1.0`, `100.0`, or `1e-6` for trace-scale compositions; default `None`).
    pub ternary_scale: Option<f64>,
    /// Base z-order (default `10`).
    pub zorder: Option<i32>,
}

impl Default for TieLineConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.8,
            linestyle: LineStyle::Solid,
            alpha: 0.95,
            label: None,
            show_endpoints: true,
            show_overall: true,
            overall_color: None,
            marker_size: 42.0,
            show_brackets: true,
            bracket_color: None,
            bracket_offset: 0.06,
            bracket_tick_height: 0.024,
            drop_y: None,
            alpha_phase_name: "\\alpha".to_string(),
            beta_phase_name: "\\beta".to_string(),
            overall_label: None,
            percent_decimals: 1,
            font_size: 8.5,
            ternary_scale: None,
            zorder: None,
        }
    }
}

/// Compute exact binary isothermal lever-rule phase fractions without mutating an axes.
///
/// Uses `f_alpha = (x_beta - x0) / (x_beta - x_alpha)` and `f_beta = 1.0 - f_alpha`.
/// Returns an error if any coordinate is non-finite or if `x_alpha` and `x_beta` coincide.
pub fn compute_lever_rule(
    x_alpha: f64,
    x_beta: f64,
    x0: f64,
    temperature: f64,
) -> Result<LeverRuleResult, CoreError> {
    if !x_alpha.is_finite() || !x_beta.is_finite() || !x0.is_finite() || !temperature.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "tie-line coordinates must be finite, got x_alpha={x_alpha}, x_beta={x_beta}, x0={x0}, T={temperature}"
        )));
    }
    let denom = x_beta - x_alpha;
    if denom.abs() <= 1e-12 {
        return Err(CoreError::InvalidSpec(format!(
            "tie-line endpoints coincide (x_alpha={x_alpha}, x_beta={x_beta})"
        )));
    }

    let f_alpha = (x_beta - x0) / denom;
    let f_beta = 1.0 - f_alpha;
    let on_segment = (-1e-12..=1.0 + 1e-12).contains(&f_alpha);

    Ok(LeverRuleResult {
        f_alpha,
        f_beta,
        on_segment,
        off_line_distance: 0.0,
        alpha_xy: (x_alpha, temperature),
        beta_xy: (x_beta, temperature),
        overall_xy: (x0, temperature),
    })
}

/// Compute exact ternary lever-rule phase fractions from barycentric `(t, l, r)` compositions.
///
/// Because [`barycentric_to_cartesian`] is an affine bijection from the normalized simplex
/// onto the unit equilateral triangle, collinearity and lever-arm ratios are preserved
/// identically. For points slightly off the tie-line due to experimental noise, `f_alpha`
/// and `f_beta` are computed via orthogonal projection onto the segment and `off_line_distance`
/// records the perpendicular residual in equilateral-triangle units.
pub fn compute_ternary_lever_rule(
    alpha: (f64, f64, f64),
    beta: (f64, f64, f64),
    overall: (f64, f64, f64),
    scale: Option<f64>,
) -> Result<LeverRuleResult, CoreError> {
    let scale_div = match scale {
        Some(s) => {
            if !s.is_finite() || s <= 0.0 {
                return Err(CoreError::InvalidSpec(format!(
                    "ternary tie-line scale must be finite and > 0, got {s}"
                )));
            }
            s
        }
        None => 1.0,
    };

    let normalize_bary = |name: &str,
                          (t, l, r): (f64, f64, f64)|
     -> Result<(f64, f64, f64), CoreError> {
        if !t.is_finite() || !l.is_finite() || !r.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "ternary tie-line {name} coordinates must be finite, got ({t}, {l}, {r})"
            )));
        }
        let st = t / scale_div;
        let sl = l / scale_div;
        let sr = r / scale_div;
        if !st.is_finite() || !sl.is_finite() || !sr.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "ternary tie-line {name} coordinates overflow after scaling by {scale_div}"
            )));
        }
        let sum = st + sl + sr;
        if !sum.is_finite() || sum.abs() <= 1e-12 {
            return Err(CoreError::InvalidSpec(format!(
                "ternary tie-line {name} composition sum must be non-zero relative to scale {scale_div}, got ({t}, {l}, {r})"
            )));
        }
        Ok((st, sl, sr))
    };
    let a_s = normalize_bary("alpha", alpha)?;
    let b_s = normalize_bary("beta", beta)?;
    let o_s = normalize_bary("overall", overall)?;

    let alpha_xy = barycentric_to_cartesian(a_s.0, a_s.1, a_s.2, Some(1.0));
    let beta_xy = barycentric_to_cartesian(b_s.0, b_s.1, b_s.2, Some(1.0));
    let overall_xy = barycentric_to_cartesian(o_s.0, o_s.1, o_s.2, Some(1.0));

    let dx = beta_xy.0 - alpha_xy.0;
    let dy = beta_xy.1 - alpha_xy.1;
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-24 {
        return Err(CoreError::InvalidSpec(
            "ternary tie-line endpoints coincide after barycentric projection".to_string(),
        ));
    }

    // u = 0 at alpha, u = 1 at beta => f_alpha = 1 - u, f_beta = u.
    let f_alpha = ((beta_xy.0 - overall_xy.0) * dx + (beta_xy.1 - overall_xy.1) * dy) / len_sq;
    let f_beta = 1.0 - f_alpha;
    let cross = (overall_xy.0 - alpha_xy.0) * dy - (overall_xy.1 - alpha_xy.1) * dx;
    let off_line_distance = cross.abs() / len_sq.sqrt();
    let on_segment =
        (-1e-9..=1.0 + 1e-9).contains(&f_alpha) && off_line_distance <= TERNARY_COLLINEAR_TOL;

    Ok(LeverRuleResult {
        f_alpha,
        f_beta,
        on_segment,
        off_line_distance,
        alpha_xy,
        beta_xy,
        overall_xy,
    })
}

fn validate_tie_line_config(cfg: &TieLineConfig) -> Result<(), CoreError> {
    validate_non_negative_finite("tie_line linewidth", cfg.linewidth)?;
    validate_positive_finite("tie_line marker_size", cfg.marker_size)?;
    validate_finite("tie_line bracket_offset", cfg.bracket_offset)?;
    validate_finite("tie_line bracket_tick_height", cfg.bracket_tick_height)?;
    if let Some(s) = cfg.ternary_scale {
        validate_positive_finite("tie_line ternary_scale", s)?;
    }
    Ok(())
}

fn estimate_axes_span(ax: &AxesSpec, extra_pts: &[(f64, f64)]) -> (f64, f64) {
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);

    let mut add_x = |xv: f64| {
        if xv.is_finite() {
            xmin = xmin.min(xv);
            xmax = xmax.max(xv);
        }
    };
    let mut add_y = |yv: f64| {
        if yv.is_finite() {
            ymin = ymin.min(yv);
            ymax = ymax.max(yv);
        }
    };

    for s in &ax.series {
        match s {
            SeriesSpec::Line { x, y, .. }
            | SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::ErrorBar { x, y, .. } => {
                for (&xv, &yv) in x.iter().zip(y.iter()) {
                    add_x(xv);
                    add_y(yv);
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                for ((&xv, &y1v), &y2v) in x.iter().zip(y1.iter()).zip(y2.iter()) {
                    add_x(xv);
                    add_y(y1v);
                    add_y(y2v);
                }
            }
            _ => {}
        }
    }
    for p in &ax.patches {
        match p {
            PatchSpec::HLine { y, .. } => add_y(*y),
            PatchSpec::VLine { x, .. } => add_x(*x),
            PatchSpec::HSpan {
                ymin: y0, ymax: y1, ..
            } => {
                add_y(*y0);
                add_y(*y1);
            }
            PatchSpec::VSpan {
                xmin: x0, xmax: x1, ..
            } => {
                add_x(*x0);
                add_x(*x1);
            }
            PatchSpec::Rect {
                x,
                y,
                width,
                height,
                ..
            } => {
                add_x(*x);
                add_x(*x + *width);
                add_y(*y);
                add_y(*y + *height);
            }
            PatchSpec::Circle { cx, cy, radius, .. } => {
                let r = radius.abs();
                add_x(*cx - r);
                add_x(*cx + r);
                add_y(*cy - r);
                add_y(*cy + r);
            }
            PatchSpec::Polygon { points, .. } => {
                for &[px, py] in points {
                    add_x(px);
                    add_y(py);
                }
            }
            PatchSpec::Arrow { x, y, xytext, .. } => {
                add_x(*x);
                add_y(*y);
                add_x(xytext[0]);
                add_y(xytext[1]);
            }
        }
    }
    for &(xv, yv) in extra_pts {
        add_x(xv);
        add_y(yv);
    }

    let resolve_span = |lim: Option<(f64, f64)>, lo_d: f64, hi_d: f64| -> f64 {
        if let Some((lo, hi)) = lim
            && lo.is_finite()
            && hi.is_finite()
            && (hi - lo).abs() > 1e-12
        {
            (hi - lo).abs()
        } else if lo_d.is_finite() && hi_d.is_finite() && (hi_d - lo_d) > 1e-12 {
            hi_d - lo_d
        } else if lo_d.is_finite() {
            (lo_d.abs() * 0.25).max(1.0)
        } else {
            1.0
        }
    };
    (
        resolve_span(ax.config.xlim, xmin, xmax),
        resolve_span(ax.config.ylim, ymin, ymax),
    )
}

fn format_phase_fraction_label(phase_name: &str, fraction: f64, decimals: usize) -> String {
    let pct = fraction * 100.0;
    let trimmed = phase_name.trim();
    if trimmed.is_empty() {
        return format!("{pct:.decimals$}%");
    }
    let inner = trimmed
        .strip_prefix('$')
        .and_then(|s| s.strip_suffix('$'))
        .unwrap_or(trimmed);
    if inner.starts_with('\\') || inner.chars().count() == 1 {
        format!("$f_{{{inner}}}$ = {pct:.decimals$}%")
    } else {
        format!("$f_{{\\mathrm{{{inner}}}}}$ = {pct:.decimals$}%")
    }
}

fn emit_tie_line_geometry(
    ax: &mut AxesSpec,
    result: &LeverRuleResult,
    cfg: &TieLineConfig,
    theme: &Theme,
    isotropic: bool,
) {
    let line_col = cfg.color.unwrap_or(theme.label_color);
    let overall_col = cfg.overall_color.unwrap_or(DEFAULT_OVERALL_COLOR);
    let bracket_col = cfg.bracket_color.unwrap_or(line_col);
    let bg = halo_color_for_axes(ax, theme);
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let z = cfg.zorder.unwrap_or(10);
    let font_size = sanitize_positive(cfg.font_size, 8.5);

    let (ax_x, ax_y) = result.alpha_xy;
    let (bx_x, bx_y) = result.beta_xy;
    let (ox_x, ox_y) = result.overall_xy;

    // 1. Optional vertical drop-lines on binary diagrams.
    if !isotropic
        && let Some(y_base) = cfg.drop_y
        && y_base.is_finite()
    {
        for (i, (xv, col)) in [(ax_x, line_col), (ox_x, overall_col), (bx_x, line_col)]
            .into_iter()
            .enumerate()
        {
            if i == 1 && !cfg.show_overall {
                continue;
            }
            ax.series.push(make_line_series(
                vec![xv, xv],
                vec![ax_y, y_base],
                col,
                (cfg.linewidth * 0.65).max(0.8),
                LineStyle::Dotted,
                alpha * 0.75,
                None,
                z.saturating_sub(1),
            ));
        }
    }

    // 2. Main tie-line connecting alpha and beta phase boundaries.
    ax.series.push(make_line_series(
        vec![ax_x, bx_x],
        vec![ax_y, bx_y],
        line_col,
        cfg.linewidth,
        cfg.linestyle,
        alpha,
        cfg.label.clone(),
        z,
    ));

    // 3. Phase-boundary endpoint markers.
    if cfg.show_endpoints {
        ax.series.push(make_scatter_series(
            vec![ax_x, bx_x],
            vec![ax_y, bx_y],
            vec![cfg.marker_size, cfg.marker_size],
            bg,
            MarkerShape::Circle,
            Some(line_col),
            (cfg.linewidth * 0.85).max(1.2),
            alpha,
            None,
            z.saturating_add(1),
        ));
    }

    // 4. Overall composition marker x0.
    if cfg.show_overall {
        ax.series.push(make_scatter_series(
            vec![ox_x],
            vec![ox_y],
            vec![cfg.marker_size * 1.15],
            overall_col,
            MarkerShape::Diamond,
            Some(bg),
            1.0,
            1.0,
            None,
            z.saturating_add(2),
        ));
    }

    // Compute unit-consistent perpendicular normal for brackets and labels.
    let (x_span, y_span) = if isotropic {
        (1.0, 1.0)
    } else {
        estimate_axes_span(ax, &[(ax_x, ax_y), (bx_x, bx_y), (ox_x, ox_y)])
    };

    let (nx, ny) = if isotropic {
        let (dx, dy) = (bx_x - ax_x, bx_y - ax_y);
        let len = dx.hypot(dy).max(1e-12);
        let mut perp = (-dy / len, dx / len);
        if perp.1 < -1e-9 || (perp.1.abs() <= 1e-9 && perp.0 < 0.0) {
            perp = (-perp.0, -perp.1);
        }
        perp
    } else {
        (0.0, 1.0)
    };

    let sign = if cfg.bracket_offset >= 0.0 { 1.0 } else { -1.0 };
    let abs_off = cfg.bracket_offset.abs();
    let tick_h = cfg.bracket_tick_height.abs();
    let scale_vec = |s: f64| -> (f64, f64) { (nx * s * x_span, ny * s * y_span) };

    // Optional overall composition label placed opposite the lever brackets to avoid overlap,
    // and offset away from any binary vertical drop-line at `x0`.
    if cfg.show_overall
        && let Some(lbl) = trimmed_non_empty(cfg.overall_label.as_deref())
    {
        let shift_mag = (abs_off * 0.72).max(0.038);
        let drop_collides = !isotropic
            && cfg
                .drop_y
                .is_some_and(|y_base| y_base.is_finite() && (y_base - ox_y) * (-sign) > 1e-12);
        let brackets_drawn = cfg.show_brackets && result.on_segment;

        let (lbl_x, lbl_y, align) = if drop_collides && !brackets_drawn {
            let lbl_shift = scale_vec(sign * shift_mag);
            (ox_x + lbl_shift.0, ox_y + lbl_shift.1, TextAlign::Center)
        } else if drop_collides {
            let lbl_shift = scale_vec(-sign * shift_mag);
            let target_x = if (bx_x - ox_x).abs() >= (ox_x - ax_x).abs() {
                bx_x
            } else {
                ax_x
            };
            let h_dir = if target_x >= ox_x { 1.0 } else { -1.0 };
            let align = if h_dir > 0.0 {
                TextAlign::Left
            } else {
                TextAlign::Right
            };
            (ox_x + h_dir * 0.028 * x_span, ox_y + lbl_shift.1, align)
        } else {
            let lbl_shift = scale_vec(-sign * shift_mag);
            (ox_x + lbl_shift.0, ox_y + lbl_shift.1, TextAlign::Center)
        };

        ax.annotations.push(with_halo(
            make_annotation(
                lbl.to_string(),
                (lbl_x, lbl_y),
                overall_col,
                font_size,
                align,
                TextVAlign::Center,
                FontWeight::Medium,
                false,
            ),
            bg,
            2.4,
        ));
    }

    // 5. Lever-arm caliper brackets + percentage labels (drawn when overall lies on segment).
    if cfg.show_brackets && result.on_segment {
        let u = result.f_beta.clamp(0.0, 1.0);
        let px = ax_x + u * (bx_x - ax_x);
        let py = ax_y + u * (bx_y - ax_y);

        let off_v = scale_vec(sign * abs_off);
        let tick_v = scale_vec(sign * tick_h);
        let lbl_v = scale_vec(sign * (abs_off + tick_h * 0.65 + 0.028));
        let bracket_lw = (cfg.linewidth * 0.65).max(0.95);

        let draw_arm =
            |ax: &mut AxesSpec, start: (f64, f64), end: (f64, f64), phase_name: &str, frac: f64| {
                if (end.0 - start.0).hypot(end.1 - start.1) <= 1e-9 {
                    return;
                }
                let x_pts = vec![
                    start.0 + off_v.0 - tick_v.0,
                    start.0 + off_v.0,
                    end.0 + off_v.0,
                    end.0 + off_v.0 - tick_v.0,
                ];
                let y_pts = vec![
                    start.1 + off_v.1 - tick_v.1,
                    start.1 + off_v.1,
                    end.1 + off_v.1,
                    end.1 + off_v.1 - tick_v.1,
                ];
                ax.series.push(make_line_series(
                    x_pts,
                    y_pts,
                    bracket_col,
                    bracket_lw,
                    LineStyle::Solid,
                    alpha * 0.92,
                    None,
                    z.saturating_add(1),
                ));
                ax.annotations.push(with_halo(
                    make_annotation(
                        format_phase_fraction_label(phase_name, frac, cfg.percent_decimals),
                        (
                            0.5 * (start.0 + end.0) + lbl_v.0,
                            0.5 * (start.1 + end.1) + lbl_v.1,
                        ),
                        bracket_col,
                        font_size,
                        TextAlign::Center,
                        TextVAlign::Center,
                        FontWeight::Normal,
                        false,
                    ),
                    bg,
                    2.5,
                ));
            };

        // By the lever rule:
        // - Arm [alpha -> overall] has length proportional to f_beta.
        // - Arm [overall -> beta] has length proportional to f_alpha.
        draw_arm(
            ax,
            (ax_x, ax_y),
            (px, py),
            &cfg.beta_phase_name,
            result.f_beta,
        );
        draw_arm(
            ax,
            (px, py),
            (bx_x, bx_y),
            &cfg.alpha_phase_name,
            result.f_alpha,
        );
    }
}

/// Draw a binary isothermal tie-line from `(x_alpha, temperature)` to `(x_beta, temperature)`,
/// mark the overall composition `x0`, compute exact lever-rule fractions, and optionally render
/// lever-arm caliper brackets with percentage labels.
pub fn apply_tie_line(
    ax: &mut AxesSpec,
    x_alpha: f64,
    x_beta: f64,
    temperature: f64,
    x0: f64,
    cfg: &TieLineConfig,
    theme: &Theme,
) -> Result<LeverRuleResult, CoreError> {
    validate_tie_line_config(cfg)?;
    let result = compute_lever_rule(x_alpha, x_beta, x0, temperature)?;
    emit_tie_line_geometry(ax, &result, cfg, theme, false);
    Ok(result)
}

/// Draw a ternary tie-line connecting barycentric phase boundaries `alpha = (t, l, r)` and
/// `beta = (t, l, r)`, mark the overall composition `overall = (t, l, r)`, compute exact
/// lever-rule fractions, and optionally render perpendicular lever-arm brackets with labels.
pub fn apply_ternary_tie_line(
    ax: &mut AxesSpec,
    alpha: (f64, f64, f64),
    beta: (f64, f64, f64),
    overall: (f64, f64, f64),
    cfg: &TieLineConfig,
    theme: &Theme,
) -> Result<LeverRuleResult, CoreError> {
    validate_tie_line_config(cfg)?;
    let result = compute_ternary_lever_rule(alpha, beta, overall, cfg.ternary_scale)?;
    emit_tie_line_geometry(ax, &result, cfg, theme, true);
    Ok(result)
}

// ============================================================================
// 2. Pure-Rust 2D Skeletal Molecule Primitive
// ============================================================================

/// Chemical bond order and stereochemical representation for [`Bond2D`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BondOrder {
    /// Standard single covalent bond.
    Single,
    /// Double covalent bond (two parallel lines; ring-inward when endocyclic).
    Double,
    /// Triple covalent bond (three parallel lines).
    Triple,
    /// Aromatic bond (solid perimeter line paired with a dashed parallel inner line).
    Aromatic,
    /// Solid filled stereochemical wedge projecting toward the viewer (`from -> to`).
    Wedge,
    /// Hashed stereochemical dash receding away from the viewer (`from -> to`).
    Dash,
}

impl BondOrder {
    /// Parse a bond order from a human-friendly name or shorthand string.
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "single" | "1" | "-" => Ok(Self::Single),
            "double" | "2" | "=" => Ok(Self::Double),
            "triple" | "3" | "#" => Ok(Self::Triple),
            "aromatic" | "ar" | "1.5" | ":" => Ok(Self::Aromatic),
            "wedge" | "up" | "solid_wedge" | "solid-wedge" => Ok(Self::Wedge),
            "dash" | "down" | "hash" | "hashed" | "wedged_dash" | "wedged-dash" => Ok(Self::Dash),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid bond order {other:?}; expected 'single', 'double', 'triple', 'aromatic', 'wedge', or 'dash'"
            ))),
        }
    }
}

/// A 2D atom vertex in a [`Molecule2D`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Atom2D {
    /// Element symbol (e.g. `"C"`, `"O"`, `"N"`, `"S"`, `"F"`, `"Cl"`, `"P"`, `"H"`).
    pub element: String,
    /// 2D horizontal coordinate in molecular space (typically Angstroms).
    pub x: f64,
    /// 2D vertical coordinate in molecular space (typically Angstroms).
    pub y: f64,
    /// Optional explicit label override (rendered verbatim when `Some`).
    pub label: Option<String>,
    /// Formal charge (e.g. `+1`, `-1`, `0`).
    pub charge: i8,
    /// Explicit attached hydrogen count rendered next to the element symbol (e.g. `OH`, `CH$_3$`).
    pub explicit_hydrogens: u8,
    /// Optional visibility override (`None` = automatic skeletal convention: hide interior `C`).
    pub show_label: Option<bool>,
}

impl Atom2D {
    /// Construct an atom with element symbol and 2D coordinates.
    pub fn new(element: impl Into<String>, x: f64, y: f64) -> Self {
        Self {
            element: element.into(),
            x,
            y,
            label: None,
            charge: 0,
            explicit_hydrogens: 0,
            show_label: None,
        }
    }

    /// Set an explicit verbatim display label for this atom.
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        let s = label.into();
        if !s.trim().is_empty() {
            self.label = Some(s);
        }
        self
    }

    /// Attach explicit hydrogens (e.g. `1` -> `OH`, `3` -> `CH$_3$` / `H$_3$C`).
    pub fn with_hydrogens(mut self, count: u8) -> Self {
        self.explicit_hydrogens = count;
        self
    }

    /// Set the formal atomic charge.
    pub fn with_charge(mut self, charge: i8) -> Self {
        self.charge = charge;
        self
    }

    /// Force-show or force-hide this atom's text label.
    pub fn with_show_label(mut self, show: bool) -> Self {
        self.show_label = Some(show);
        self
    }
}

/// A covalent or stereochemical bond connecting two atom indices in a [`Molecule2D`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Bond2D {
    /// Source atom index (for `Wedge`/`Dash`, this is the narrow stereocenter end).
    pub from: usize,
    /// Target atom index (for `Wedge`/`Dash`, this is the wide substituent end).
    pub to: usize,
    /// Covalent bond order or stereobond style.
    pub order: BondOrder,
}

impl Bond2D {
    /// Construct a bond between `from` and `to` with the given [`BondOrder`].
    pub fn new(from: usize, to: usize, order: BondOrder) -> Self {
        Self { from, to, order }
    }
}

/// A pure-Rust 2D skeletal chemical structure specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Molecule2D {
    pub atoms: Vec<Atom2D>,
    pub bonds: Vec<Bond2D>,
    pub name: Option<String>,
    pub formula: Option<String>,
}

impl Molecule2D {
    /// Construct a molecule from explicit atoms and bonds.
    pub fn new(atoms: Vec<Atom2D>, bonds: Vec<Bond2D>) -> Self {
        Self {
            atoms,
            bonds,
            name: None,
            formula: None,
        }
    }

    /// Attach a display name (e.g. `"Caffeine"`).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        let s = name.into();
        if !s.trim().is_empty() {
            self.name = Some(s);
        }
        self
    }

    /// Attach a chemical formula caption (e.g. `"C$_8$H$_{10}$N$_4$O$_2$"`).
    pub fn with_formula(mut self, formula: impl Into<String>) -> Self {
        let s = formula.into();
        if !s.trim().is_empty() {
            self.formula = Some(s);
        }
        self
    }

    /// Return the finite bounding box `(xmin, xmax, ymin, ymax)` of all atoms, or `None` if empty.
    pub fn bounds(&self) -> Option<(f64, f64, f64, f64)> {
        let mut xmin = f64::INFINITY;
        let mut xmax = f64::NEG_INFINITY;
        let mut ymin = f64::INFINITY;
        let mut ymax = f64::NEG_INFINITY;
        let mut any = false;
        for a in &self.atoms {
            if a.x.is_finite() && a.y.is_finite() {
                xmin = xmin.min(a.x);
                xmax = xmax.max(a.x);
                ymin = ymin.min(a.y);
                ymax = ymax.max(a.y);
                any = true;
            }
        }
        any.then_some((xmin, xmax, ymin, ymax))
    }

    /// Built-in preset: Water (`H2O`, bent 104.5 deg geometry).
    pub fn water() -> Self {
        let r = 1.05;
        let half_angle = (104.5_f64 * 0.5).to_radians();
        let dx = r * half_angle.sin();
        let dy = r * half_angle.cos();
        let atoms = vec![
            Atom2D::new("O", 0.0, 0.32),
            Atom2D::new("H", -dx, 0.32 - dy),
            Atom2D::new("H", dx, 0.32 - dy),
        ];
        let bonds = vec![
            Bond2D::new(0, 1, BondOrder::Single),
            Bond2D::new(0, 2, BondOrder::Single),
        ];
        Self::new(atoms, bonds)
            .with_name("Water")
            .with_formula("H$_2$O")
    }

    /// Built-in preset: Benzene (`C6H6`, regular aromatic hexagon).
    pub fn benzene() -> Self {
        let r = 1.40;
        let mut atoms = Vec::with_capacity(6);
        for k in 0..6 {
            let theta = (90.0 - 60.0 * k as f64).to_radians();
            atoms.push(Atom2D::new("C", r * theta.cos(), r * theta.sin()));
        }
        let bonds = (0..6)
            .map(|k| Bond2D::new(k, (k + 1) % 6, BondOrder::Aromatic))
            .collect();
        Self::new(atoms, bonds)
            .with_name("Benzene")
            .with_formula("C$_6$H$_6$")
    }

    /// Built-in preset: Caffeine (`C8H10N4O2`, 1,3,7-trimethylxanthine).
    pub fn caffeine() -> Self {
        let l = 1.40;
        let hex_pt = |deg: f64| -> (f64, f64) {
            let rad = deg.to_radians();
            (l * rad.cos(), l * rad.sin())
        };

        // 6-membered pyrimidinedione ring (clockwise from C6 at top):
        let (c6x, c6y) = hex_pt(90.0);
        let (c5x, c5y) = hex_pt(30.0);
        let (c4x, c4y) = hex_pt(-30.0);
        let (n3x, n3y) = hex_pt(-90.0);
        let (c2x, c2y) = hex_pt(-150.0);
        let (n1x, n1y) = hex_pt(150.0);

        // Fused regular 5-membered imidazole ring on the right of C5-C4:
        let a18 = 18.0_f64.to_radians();
        let a54 = 54.0_f64.to_radians();
        let (n7x, n7y) = (c5x + l * a18.cos(), c5y + l * a18.sin());
        let (n9x, n9y) = (c4x + l * a18.cos(), c4y - l * a18.sin());
        let (c8x, c8y) = (n7x + l * a54.cos(), 0.0);

        // Exocyclic carbonyls and N-methyl groups:
        let (o6x, o6y) = (c6x, c6y + l);
        let a150 = 150.0_f64.to_radians();
        let (o2x, o2y) = (c2x + l * (-a150).cos(), c2y + l * (-a150).sin());
        let (m1x, m1y) = (n1x + l * a150.cos(), n1y + l * a150.sin());
        let (m3x, m3y) = (n3x, n3y - l);
        let a72 = 72.0_f64.to_radians();
        let (m7x, m7y) = (n7x + l * a72.cos(), n7y + l * a72.sin());

        let atoms = vec![
            Atom2D::new("C", c6x, c6y),                   // 0: C6
            Atom2D::new("C", c5x, c5y),                   // 1: C5
            Atom2D::new("C", c4x, c4y),                   // 2: C4
            Atom2D::new("N", n3x, n3y),                   // 3: N3
            Atom2D::new("C", c2x, c2y),                   // 4: C2
            Atom2D::new("N", n1x, n1y),                   // 5: N1
            Atom2D::new("N", n7x, n7y),                   // 6: N7
            Atom2D::new("C", c8x, c8y),                   // 7: C8
            Atom2D::new("N", n9x, n9y),                   // 8: N9
            Atom2D::new("O", o6x, o6y),                   // 9: =O on C6
            Atom2D::new("O", o2x, o2y),                   // 10: =O on C2
            Atom2D::new("C", m1x, m1y).with_hydrogens(3), // 11: CH3 on N1
            Atom2D::new("C", m3x, m3y).with_hydrogens(3), // 12: CH3 on N3
            Atom2D::new("C", m7x, m7y).with_hydrogens(3), // 13: CH3 on N7
        ];

        let bonds = vec![
            // 6-ring
            Bond2D::new(0, 1, BondOrder::Single),
            Bond2D::new(1, 2, BondOrder::Double),
            Bond2D::new(2, 3, BondOrder::Single),
            Bond2D::new(3, 4, BondOrder::Single),
            Bond2D::new(4, 5, BondOrder::Single),
            Bond2D::new(5, 0, BondOrder::Single),
            // 5-ring
            Bond2D::new(1, 6, BondOrder::Single),
            Bond2D::new(6, 7, BondOrder::Single),
            Bond2D::new(7, 8, BondOrder::Double),
            Bond2D::new(8, 2, BondOrder::Single),
            // Exocyclic substituents
            Bond2D::new(0, 9, BondOrder::Double),
            Bond2D::new(4, 10, BondOrder::Double),
            Bond2D::new(5, 11, BondOrder::Single),
            Bond2D::new(3, 12, BondOrder::Single),
            Bond2D::new(6, 13, BondOrder::Single),
        ];

        Self::new(atoms, bonds)
            .with_name("Caffeine")
            .with_formula("C$_8$H$_{10}$N$_4$O$_2$")
    }

    /// Built-in preset: Aspirin (`C9H8O4`, acetylsalicylic acid).
    pub fn aspirin() -> Self {
        let l = 1.40;
        let dx = l * SQRT3_OVER_2;
        let dy = 0.5 * l;

        // Pointy-top phenyl ring (C1 top, C2 top-right, ..., C6 top-left):
        let atoms = vec![
            Atom2D::new("C", 0.0, l),   // 0: C1
            Atom2D::new("C", dx, dy),   // 1: C2
            Atom2D::new("C", dx, -dy),  // 2: C3
            Atom2D::new("C", 0.0, -l),  // 3: C4
            Atom2D::new("C", -dx, -dy), // 4: C5
            Atom2D::new("C", -dx, dy),  // 5: C6
            // Carboxylic acid (-COOH) on C1:
            Atom2D::new("C", 0.0, 2.0 * l), // 6: C_acid
            Atom2D::new("O", -dx, 2.5 * l), // 7: =O (acid)
            Atom2D::new("O", dx, 2.5 * l).with_hydrogens(1), // 8: -OH
            // Acetoxy ester (-O-C(=O)-CH3) on C2:
            Atom2D::new("O", 2.0 * dx, l),   // 9: -O- (ester)
            Atom2D::new("C", 3.0 * dx, dy),  // 10: C_acetyl
            Atom2D::new("O", 3.0 * dx, -dy), // 11: =O (acetyl)
            Atom2D::new("C", 4.0 * dx, l).with_hydrogens(3), // 12: -CH3
        ];

        let bonds = vec![
            // Phenyl ring (Kekule alternating double/single)
            Bond2D::new(0, 1, BondOrder::Double),
            Bond2D::new(1, 2, BondOrder::Single),
            Bond2D::new(2, 3, BondOrder::Double),
            Bond2D::new(3, 4, BondOrder::Single),
            Bond2D::new(4, 5, BondOrder::Double),
            Bond2D::new(5, 0, BondOrder::Single),
            // Carboxylic acid
            Bond2D::new(0, 6, BondOrder::Single),
            Bond2D::new(6, 7, BondOrder::Double),
            Bond2D::new(6, 8, BondOrder::Single),
            // Acetoxy ester
            Bond2D::new(1, 9, BondOrder::Single),
            Bond2D::new(9, 10, BondOrder::Single),
            Bond2D::new(10, 11, BondOrder::Double),
            Bond2D::new(10, 12, BondOrder::Single),
        ];

        Self::new(atoms, bonds)
            .with_name("Aspirin")
            .with_formula("C$_9$H$_8$O$_4$")
    }
}

/// Standard publication-grade CPK heteroatom color mapping.
///
/// - `O` -> red (`#d62728`)
/// - `N` -> blue (`#2563eb`)
/// - `S` -> amber (`#d97706`)
/// - `F` / `Cl` -> green (`#16a34a`)
/// - `P` -> orange (`#ea580c`)
/// - `Br` -> dark crimson (`#991b1b`), `I` -> purple (`#7e22ce`), `B` -> rose (`#e11d48`)
/// - `C`, `H`, and other elements -> `default_ink`
pub fn cpk_color(element: &str, default_ink: Color) -> Color {
    match element.trim().to_ascii_uppercase().as_str() {
        "O" => Color::from_srgb_u8(0xd6, 0x27, 0x28),
        "N" => Color::from_srgb_u8(0x25, 0x63, 0xeb),
        "S" => Color::from_srgb_u8(0xd9, 0x77, 0x06),
        "F" | "CL" => Color::from_srgb_u8(0x16, 0xa3, 0x4a),
        "P" => Color::from_srgb_u8(0xea, 0x58, 0x0c),
        "BR" => Color::from_srgb_u8(0x99, 0x1b, 0x1b),
        "I" => Color::from_srgb_u8(0x7e, 0x22, 0xce),
        "B" => Color::from_srgb_u8(0xe1, 0x1d, 0x48),
        _ => default_ink,
    }
}

/// Coordinate placement mode for [`apply_molecule2d`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum MoleculePlacement {
    /// Emit geometry directly into `ax` in data coordinates (applying `scale` and `offset`).
    ///
    /// Scales isotropically in data space; on a fresh empty axes with `auto_configure_axes = true`,
    /// `apply_molecule2d` configures `aspect = 1.0` for distortion-free rendering. On an existing
    /// axes with unequal x/y data-to-pixel aspect, use [`Self::AxesInset`] to preserve 1:1 visual
    /// bond angles and parallel offsets.
    #[default]
    Direct,
    /// Fit the molecule with isotropic data-coordinate scaling inside a data-coordinate rectangle
    /// `[x, x + width] x [y, y + height]`.
    ///
    /// Preserves 1:1 visual aspect only when the host axes itself uses equal data-to-pixel aspect
    /// (`aspect = 1.0`). When overlaying a molecule on a host plot with unequal x/y data scales,
    /// prefer [`Self::AxesInset`] for true 1:1 visual aspect.
    DataBox {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    /// Emit the molecule inside a borderless (or optionally framed) 1:1-aspect [`InsetSpec`]
    /// positioned at `bounds_frac = [x0, y0, width, height]` in axes-fraction coordinates.
    AxesInset { bounds_frac: [f64; 4] },
}

/// Visual and layout configuration for [`apply_molecule2d`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Molecule2DConfig {
    /// Placement mode (direct data space, data box, or axes-fraction 1:1 inset).
    pub placement: MoleculePlacement,
    /// Primary bond stroke color (defaults to `theme.label_color`).
    pub bond_color: Option<Color>,
    /// Primary bond line width in pt (default `1.6`).
    pub bond_width: f64,
    /// Parallel line separation for double/triple/aromatic bonds as a fraction of mean bond length
    /// (default `0.15`).
    pub bond_offset: f64,
    /// Maximum half-width of filled `Wedge` and hashed `Dash` stereobonds as a fraction of mean
    /// bond length (default `0.11`).
    pub wedge_half_width: f64,
    /// Number of transverse hash bars drawn for [`BondOrder::Dash`] stereobonds (default `6`).
    pub dash_count: usize,
    /// Endpoint trim distance around visible atom labels as a fraction of mean bond length
    /// (default `0.24`).
    pub label_trim: f64,
    /// Atom symbol font size in pt (default `10.0`).
    pub font_size: f64,
    /// Halo outline color behind atom labels (defaults to `Color::WHITE` on light/transparent
    /// backgrounds or the axes background on dark themes).
    pub halo_color: Option<Color>,
    /// Halo stroke width in pt around atom labels (default `2.8`).
    pub halo_width: f64,
    /// Show terminal carbons (degree <= 1) while keeping interior skeletal carbons implicit
    /// (default `true`).
    pub show_terminal_carbons: bool,
    /// Show every carbon atom explicitly (default `false`).
    pub show_all_carbons: bool,
    /// Color heteroatom labels using CPK colors (default `true`).
    pub cpk_coloring: bool,
    /// Split single bonds at their midpoint into each endpoint's CPK color (default `false`).
    pub color_bonds_by_atom: bool,
    /// Render the molecule's `name` caption below the structure when available (default `false`).
    pub show_title: bool,
    /// Optional background fill color for `DataBox` or `AxesInset` frames.
    pub box_facecolor: Option<Color>,
    /// Optional border stroke color for `DataBox` or `AxesInset` frames.
    pub box_edgecolor: Option<Color>,
    /// Border stroke width in pt for `DataBox` or `AxesInset` frames (default `0.9`).
    pub box_edgewidth: f64,
    /// Relative margin inside `DataBox`, `AxesInset`, or auto-fitted `Direct` axes (default `0.16`).
    pub padding: f64,
    /// Uniform scale multiplier for [`MoleculePlacement::Direct`] (default `1.0`).
    pub scale: f64,
    /// Translation `(dx, dy)` for [`MoleculePlacement::Direct`] (default `(0.0, 0.0)`).
    pub offset: (f64, f64),
    /// In `Direct` mode on a fresh empty axes, automatically configure 1:1 aspect, clean limits,
    /// and hidden spines/ticks/grid (default `true`).
    pub auto_configure_axes: bool,
    /// Global opacity in `[0.0, 1.0]` (default `1.0`).
    pub alpha: f32,
    /// Base z-order (default `10`).
    pub zorder: Option<i32>,
}

impl Default for Molecule2DConfig {
    fn default() -> Self {
        Self {
            placement: MoleculePlacement::Direct,
            bond_color: None,
            bond_width: 1.6,
            bond_offset: 0.15,
            wedge_half_width: 0.11,
            dash_count: 6,
            label_trim: 0.24,
            font_size: 10.0,
            halo_color: None,
            halo_width: 2.8,
            show_terminal_carbons: true,
            show_all_carbons: false,
            cpk_coloring: true,
            color_bonds_by_atom: false,
            show_title: false,
            box_facecolor: None,
            box_edgecolor: None,
            box_edgewidth: 0.9,
            padding: 0.16,
            scale: 1.0,
            offset: (0.0, 0.0),
            auto_configure_axes: true,
            alpha: 1.0,
            zorder: None,
        }
    }
}

/// Determine the inward normal sign (`+1.0` for `+(nx, ny)`, `-1.0` for `-(nx, ny)`) of the
/// shortest ring (3..=32 vertices) containing bond `(u, v)`, used to place inner double/aromatic
/// lines strictly inside both convex and concave rings (including macrocycles).
///
/// Uses the detected cycle's signed shoelace area so CCW cycles orient inward to the left normal
/// `+(nx, ny)` and CW cycles orient inward to the right normal `-(nx, ny)`, falling back to the
/// vertex-mean centroid only for degenerate zero-area cycles.
fn find_ring_inward_side(
    u: usize,
    v: usize,
    adj: &[Vec<usize>],
    coords: &[(f64, f64)],
    nx: f64,
    ny: f64,
) -> Option<f64> {
    const MAX_RING_LEN: usize = 32;
    let n = adj.len();
    let mut parent = vec![usize::MAX; n];
    let mut dist = vec![usize::MAX; n];
    let mut q = VecDeque::new();
    dist[u] = 0;
    q.push_back(u);

    while let Some(cur) = q.pop_front() {
        let d = dist[cur];
        if d >= MAX_RING_LEN - 1 {
            continue;
        }
        for &nb in &adj[cur] {
            // Skip the direct edge (u, v) so we only find true ring cycles.
            if (cur == u && nb == v) || (cur == v && nb == u) {
                continue;
            }
            if dist[nb] == usize::MAX {
                dist[nb] = d + 1;
                parent[nb] = cur;
                if nb == v {
                    // Reconstruct cycle vertices [v, parent[v], ..., u], whose closing edge
                    // cycle[last] -> cycle[0] is the directed bond u -> v.
                    let mut cycle = Vec::with_capacity(d + 2);
                    let mut node = v;
                    while node != usize::MAX {
                        cycle.push(node);
                        if node == u {
                            break;
                        }
                        node = parent[node];
                    }
                    if cycle.len() < 3 {
                        return None;
                    }
                    let mut twice_area = 0.0;
                    for i in 0..cycle.len() {
                        let p = coords[cycle[i]];
                        let q_pt = coords[cycle[(i + 1) % cycle.len()]];
                        twice_area += p.0 * q_pt.1 - q_pt.0 * p.1;
                    }
                    if twice_area.abs() > 1e-12 {
                        return Some(if twice_area > 0.0 { 1.0 } else { -1.0 });
                    }
                    // Degenerate zero-area fallback: use vertex-mean centroid.
                    let inv_len = 1.0 / cycle.len() as f64;
                    let cx: f64 = cycle.iter().map(|&idx| coords[idx].0).sum::<f64>() * inv_len;
                    let cy: f64 = cycle.iter().map(|&idx| coords[idx].1).sum::<f64>() * inv_len;
                    let mx = 0.5 * (coords[u].0 + coords[v].0);
                    let my = 0.5 * (coords[u].1 + coords[v].1);
                    return Some(if (cx - mx) * nx + (cy - my) * ny >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    });
                }
                q.push_back(nb);
            }
        }
    }
    None
}

fn is_carbon(element: &str) -> bool {
    element.trim().eq_ignore_ascii_case("C")
}

fn should_show_atom_label(atom: &Atom2D, degree: usize, cfg: &Molecule2DConfig) -> bool {
    if let Some(explicit) = atom.show_label {
        return explicit;
    }
    if atom.label.is_some() || atom.charge != 0 {
        return true;
    }
    if !is_carbon(&atom.element) {
        return true;
    }
    if cfg.show_all_carbons || atom.explicit_hydrogens > 0 {
        return true;
    }
    cfg.show_terminal_carbons && degree <= 1
}

fn format_atom_label(atom: &Atom2D, neighbor_on_right: bool) -> String {
    if let Some(lbl) = atom
        .label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return lbl.to_string();
    }
    let elem = atom.element.trim();
    let h_str = match atom.explicit_hydrogens {
        0 => String::new(),
        1 => "H".to_string(),
        n => format!("H$_{{{n}}}$"),
    };
    let charge_str = match atom.charge {
        0 => String::new(),
        1 => "$^+$".to_string(),
        -1 => "$^-$".to_string(),
        c if c > 1 => format!("$^{{{c}+}}$"),
        c => format!("$^{{{}-}}$", c.unsigned_abs()),
    };

    if h_str.is_empty() {
        format!("{elem}{charge_str}")
    } else if neighbor_on_right && charge_str.is_empty() {
        // Classic ChemDraw left-hanging substituent orientation (e.g. H3C- or HO-).
        format!("{h_str}{elem}")
    } else {
        format!("{elem}{h_str}{charge_str}")
    }
}

fn collect_used_axes_ids(ax: &AxesSpec, used: &mut HashSet<usize>) {
    used.insert(ax.id);
    if let Some(t) = &ax.twin_x {
        collect_used_axes_ids(t, used);
    }
    if let Some(t) = &ax.twin_y {
        collect_used_axes_ids(t, used);
    }
    for t in &ax.extra_twins {
        collect_used_axes_ids(t, used);
    }
    for p in &ax.panels {
        collect_used_axes_ids(&p.axes, used);
    }
    for inset in &ax.insets {
        collect_used_axes_ids(&inset.axes, used);
    }
}

fn next_mol_inset_id(ax: &AxesSpec) -> usize {
    let mut used = HashSet::new();
    collect_used_axes_ids(ax, &mut used);
    let mut candidate = 2_000_000usize
        .saturating_add(ax.id.saturating_mul(1024))
        .saturating_add(ax.insets.len());
    while used.contains(&candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

fn make_molecule_inset_axes(host: &AxesSpec, cfg: &Molecule2DConfig) -> AxesSpec {
    let mut overlay = AxesSpec::new(next_mol_inset_id(host), host.cell);
    overlay.projection = AxesProjection::Cartesian2D;
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.facecolor = Some(cfg.box_facecolor.unwrap_or(Color::TRANSPARENT));
    configure_blank_axes(&mut overlay);
    overlay
}

#[derive(Clone, Copy)]
struct BondStroke {
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    alpha: f32,
    zorder: i32,
}

fn push_bond_segment(ax: &mut AxesSpec, p1: (f64, f64), p2: (f64, f64), stroke: BondStroke) {
    ax.series.push(make_line_series(
        vec![p1.0, p2.0],
        vec![p1.1, p2.1],
        stroke.color,
        stroke.linewidth,
        stroke.linestyle,
        stroke.alpha,
        None,
        stroke.zorder,
    ));
}

/// Emit a filled 2D triangle as `SeriesSpec::FillBetween` (or a vertical `Line` if degenerate)
/// so it obeys `zorder` identically across SVG, PDF, WGPU, CPU, Typst, and HTML backends.
fn push_filled_triangle(
    ax: &mut AxesSpec,
    p0: (f64, f64),
    p1: (f64, f64),
    p2: (f64, f64),
    color: Color,
    alpha: f32,
    zorder: i32,
) {
    let mut verts = [p0, p1, p2];
    verts.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [v0, v1, v2] = verts;
    let dx_total = v2.0 - v0.0;
    if dx_total <= 1e-12 {
        let y_min = v0.1.min(v1.1).min(v2.1);
        let y_max = v0.1.max(v1.1).max(v2.1);
        push_bond_segment(
            ax,
            (v0.0, y_min),
            (v0.0, y_max),
            BondStroke {
                color,
                linewidth: 1.0,
                linestyle: LineStyle::Solid,
                alpha,
                zorder,
            },
        );
        return;
    }

    let (x, y1, y2) = if (v1.0 - v0.0).abs() <= 1e-12 {
        (
            vec![v0.0, v2.0],
            vec![v0.1.min(v1.1), v2.1],
            vec![v0.1.max(v1.1), v2.1],
        )
    } else if (v2.0 - v1.0).abs() <= 1e-12 {
        (
            vec![v0.0, v2.0],
            vec![v0.1, v1.1.min(v2.1)],
            vec![v0.1, v1.1.max(v2.1)],
        )
    } else {
        let t = (v1.0 - v0.0) / dx_total;
        let y_mid = v0.1 + t * (v2.1 - v0.1);
        (
            vec![v0.0, v1.0, v2.0],
            vec![v0.1, v1.1.min(y_mid), v2.1],
            vec![v0.1, v1.1.max(y_mid), v2.1],
        )
    };

    ax.series
        .push(make_fill_between(x, y1, y2, color, alpha, zorder));
}

/// Compute endpoints for a parallel inner/flank bond line whose desired end inset is measured
/// from the original atom centers (`t1.max(target_inset)` / `t2.max(target_inset)`), avoiding
/// double-trimming endpoints that were already trimmed for visible atom labels.
#[allow(clippy::too_many_arguments)]
fn inset_parallel_endpoints(
    a: (f64, f64),
    b: (f64, f64),
    ux: f64,
    uy: f64,
    nx: f64,
    ny: f64,
    t1: f64,
    t2: f64,
    eff_len: f64,
    target_inset: f64,
    lateral_offset: f64,
) -> Option<((f64, f64), (f64, f64))> {
    let mut adv1 = (target_inset - t1).max(0.0);
    let mut adv2 = (target_inset - t2).max(0.0);
    let max_total = 0.70 * eff_len;
    let total = adv1 + adv2;
    if total > max_total && total > 1e-12 {
        let scale = max_total / total;
        adv1 *= scale;
        adv2 *= scale;
    }
    if eff_len - adv1 - adv2 <= 1e-9 {
        return None;
    }
    let a_off = (
        a.0 + ux * adv1 + nx * lateral_offset,
        a.1 + uy * adv1 + ny * lateral_offset,
    );
    let b_off = (
        b.0 - ux * adv2 + nx * lateral_offset,
        b.1 - uy * adv2 + ny * lateral_offset,
    );
    Some((a_off, b_off))
}

fn emit_molecule_into_axes(
    target: &mut AxesSpec,
    mol: &Molecule2D,
    coords: &[(f64, f64)],
    mean_bond_len: f64,
    cfg: &Molecule2DConfig,
    theme: &Theme,
    halo_bg: Color,
) {
    let n = mol.atoms.len();
    let bond_col = cfg.bond_color.unwrap_or(theme.label_color);
    let alpha = sanitize_alpha(cfg.alpha, 1.0);
    let z = cfg.zorder.unwrap_or(10);
    let font_size = sanitize_positive(cfg.font_size, 10.0);
    let halo_width = if cfg.halo_width.is_finite() && cfg.halo_width >= 0.0 {
        cfg.halo_width
    } else {
        2.8
    };

    // Build adjacency list for degree calculation, ring detection, and H-orientation.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for b in &mol.bonds {
        if b.from != b.to && b.from < n && b.to < n {
            adj[b.from].push(b.to);
            adj[b.to].push(b.from);
        }
    }

    let visible: Vec<bool> = (0..n)
        .map(|i| should_show_atom_label(&mol.atoms[i], adj[i].len(), cfg))
        .collect();

    let sep = (cfg.bond_offset.abs() * mean_bond_len).max(1e-6);
    let wedge_hw = (cfg.wedge_half_width.abs() * mean_bond_len).max(1e-6);
    let label_trim = if cfg.label_trim.is_finite() {
        cfg.label_trim.clamp(0.0, 0.45)
    } else {
        0.24
    };
    let trim_dist = label_trim * mean_bond_len;
    let dash_count = cfg.dash_count.clamp(3, 16);

    // Emit bonds.
    for bond in &mol.bonds {
        if bond.from == bond.to || bond.from >= n || bond.to >= n {
            continue;
        }
        let p1 = coords[bond.from];
        let p2 = coords[bond.to];
        let dx = p2.0 - p1.0;
        let dy = p2.1 - p1.1;
        let len = dx.hypot(dy);
        if !len.is_finite() || len <= 1e-12 {
            continue;
        }

        let ux = dx / len;
        let uy = dy / len;
        let nx = -uy;
        let ny = ux;

        // Trim ends near visible atom labels so bonds never stab through letters.
        let t1 = if visible[bond.from] {
            trim_dist.min(0.38 * len)
        } else {
            0.0
        };
        let t2 = if visible[bond.to] {
            trim_dist.min(0.38 * len)
        } else {
            0.0
        };
        let a = (p1.0 + ux * t1, p1.1 + uy * t1);
        let b = (p2.0 - ux * t2, p2.1 - uy * t2);
        let eff_len = (b.0 - a.0).hypot(b.1 - a.1);
        if eff_len <= 1e-9 {
            continue;
        }

        let base_stroke = BondStroke {
            color: bond_col,
            linewidth: cfg.bond_width,
            linestyle: LineStyle::Solid,
            alpha,
            zorder: z,
        };

        let push_inward = |target: &mut AxesSpec, side: f64, inset: f64, stroke: BondStroke| {
            if let Some((a_in, b_in)) =
                inset_parallel_endpoints(a, b, ux, uy, nx, ny, t1, t2, eff_len, inset, side * sep)
            {
                push_bond_segment(target, a_in, b_in, stroke);
            }
        };

        match bond.order {
            BondOrder::Single => {
                if cfg.color_bonds_by_atom && cfg.cpk_coloring {
                    let c1 = cpk_color(&mol.atoms[bond.from].element, bond_col);
                    let c2 = cpk_color(&mol.atoms[bond.to].element, bond_col);
                    if c1 != c2 {
                        let mid = (0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1));
                        push_bond_segment(
                            target,
                            a,
                            mid,
                            BondStroke {
                                color: c1,
                                ..base_stroke
                            },
                        );
                        push_bond_segment(
                            target,
                            mid,
                            b,
                            BondStroke {
                                color: c2,
                                ..base_stroke
                            },
                        );
                        continue;
                    }
                }
                push_bond_segment(target, a, b, base_stroke);
            }
            BondOrder::Double => {
                if let Some(side) = find_ring_inward_side(bond.from, bond.to, &adj, coords, nx, ny)
                {
                    push_bond_segment(target, a, b, base_stroke);
                    push_inward(
                        target,
                        side,
                        0.14 * len,
                        BondStroke {
                            linewidth: (cfg.bond_width * 0.92).max(0.8),
                            ..base_stroke
                        },
                    );
                } else {
                    for off in [0.5 * sep, -0.5 * sep] {
                        push_bond_segment(
                            target,
                            (a.0 + nx * off, a.1 + ny * off),
                            (b.0 + nx * off, b.1 + ny * off),
                            base_stroke,
                        );
                    }
                }
            }
            BondOrder::Triple => {
                let flank_stroke = BondStroke {
                    linewidth: (cfg.bond_width * 0.88).max(0.8),
                    ..base_stroke
                };
                push_bond_segment(target, a, b, base_stroke);
                for side in [-1.0_f64, 1.0_f64] {
                    push_inward(target, side, 0.06 * len, flank_stroke);
                }
            }
            BondOrder::Aromatic => {
                let side =
                    find_ring_inward_side(bond.from, bond.to, &adj, coords, nx, ny).unwrap_or(1.0);
                push_bond_segment(target, a, b, base_stroke);
                push_inward(
                    target,
                    side,
                    0.14 * len,
                    BondStroke {
                        linewidth: (cfg.bond_width * 0.85).max(0.8),
                        linestyle: LineStyle::Dashed,
                        ..base_stroke
                    },
                );
            }
            BondOrder::Wedge => {
                // Filled stereochemical wedge triangle flaring from `a` to `b`, emitted as
                // `SeriesSpec::FillBetween` so it strictly respects `cfg.zorder` across all backends.
                let base_pos = (b.0 + nx * wedge_hw, b.1 + ny * wedge_hw);
                let base_neg = (b.0 - nx * wedge_hw, b.1 - ny * wedge_hw);
                push_filled_triangle(target, a, base_pos, base_neg, bond_col, alpha, z);
            }
            BondOrder::Dash => {
                // Hashed stereochemical dash: transverse bars widening from `a` toward `b`.
                let hash_stroke = BondStroke {
                    linewidth: (cfg.bond_width * 0.85).max(0.8),
                    ..base_stroke
                };
                for k in 0..dash_count {
                    let frac = (k as f64 + 0.5) / (dash_count as f64);
                    let cx = a.0 + frac * (b.0 - a.0);
                    let cy = a.1 + frac * (b.1 - a.1);
                    let hw = wedge_hw * (0.22 + 0.78 * frac);
                    let left = (cx - nx * hw, cy - ny * hw);
                    let right = (cx + nx * hw, cy + ny * hw);
                    push_bond_segment(target, left, right, hash_stroke);
                }
            }
        }
    }

    // Emit crisp element labels with white/canvas halo.
    for (i, atom) in mol.atoms.iter().enumerate() {
        if !visible[i] {
            continue;
        }
        let neighbor_on_right = if adj[i].len() == 1 {
            let nb = adj[i][0];
            coords[nb].0 > coords[i].0 + 0.15 * mean_bond_len
        } else {
            false
        };
        let text = format_atom_label(atom, neighbor_on_right);
        if text.is_empty() {
            continue;
        }
        let col = if cfg.cpk_coloring {
            cpk_color(&atom.element, bond_col)
        } else {
            bond_col
        };
        target.annotations.push(with_halo(
            make_annotation(
                text,
                coords[i],
                col,
                font_size,
                TextAlign::Center,
                TextVAlign::Center,
                FontWeight::Medium,
                false,
            ),
            halo_bg,
            halo_width,
        ));
    }
}

/// Isotropically fit `mol` inside a rectangle `(x, y, width, height)` with optional bottom
/// title reserve, returning transformed atom coordinates and the isotropic scale factor.
fn fit_molecule_in_box(
    mol: &Molecule2D,
    (xmin, xmax, ymin, ymax): (f64, f64, f64, f64),
    raw_mean_bond: f64,
    (x, y, width, height): (f64, f64, f64, f64),
    pad: f64,
    title_reserve_frac: f64,
) -> (Vec<(f64, f64)>, f64) {
    let mol_w = (xmax - xmin).max(raw_mean_bond);
    let mol_h = (ymax - ymin).max(raw_mean_bond);
    let title_reserve = title_reserve_frac * height;
    let avail_w = width * (1.0 - 2.0 * pad);
    let avail_h = (height - title_reserve) * (1.0 - 2.0 * pad);
    let s = (avail_w / mol_w).min(avail_h / mol_h);

    let (cx_mol, cy_mol) = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax));
    let cx_box = x + 0.5 * width;
    let cy_box = y + title_reserve + 0.5 * (height - title_reserve);
    let coords = mol
        .atoms
        .iter()
        .map(|a| (cx_box + (a.x - cx_mol) * s, cy_box + (a.y - cy_mol) * s))
        .collect();
    (coords, s)
}

/// Render a pure-Rust 2D skeletal chemical structure ([`Molecule2D`]) into `ax`,
/// either directly in data coordinates, fitted isotropically into a data-coordinate box
/// (1:1 visual aspect on equal-aspect host axes), or as a distortion-free 1:1 axes-fraction
/// [`InsetSpec`].
pub fn apply_molecule2d(
    ax: &mut AxesSpec,
    mol: &Molecule2D,
    cfg: &Molecule2DConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    validate_non_negative_finite("molecule2d bond_width", cfg.bond_width)?;
    validate_finite("molecule2d bond_offset", cfg.bond_offset)?;
    validate_finite("molecule2d wedge_half_width", cfg.wedge_half_width)?;
    validate_positive_finite("molecule2d scale", cfg.scale)?;
    validate_finite("molecule2d offset.0", cfg.offset.0)?;
    validate_finite("molecule2d offset.1", cfg.offset.1)?;

    if mol.atoms.is_empty() {
        return Ok(());
    }

    let n = mol.atoms.len();
    for (i, atom) in mol.atoms.iter().enumerate() {
        if !atom.x.is_finite() || !atom.y.is_finite() {
            return Err(CoreError::InvalidSpec(format!(
                "molecule2d atom {i} ({}) has non-finite coordinates ({}, {})",
                atom.element, atom.x, atom.y
            )));
        }
    }
    for (i, bond) in mol.bonds.iter().enumerate() {
        if bond.from >= n || bond.to >= n {
            return Err(CoreError::InvalidSpec(format!(
                "molecule2d bond {i} references out-of-range atom ({} -> {}, atom count {n})",
                bond.from, bond.to
            )));
        }
    }

    let bounds @ (xmin, xmax, ymin, ymax) = mol
        .bounds()
        .ok_or_else(|| CoreError::InvalidSpec("molecule2d has no finite atoms".to_string()))?;

    // Compute raw mean bond length for consistent relative spacing/trimming.
    let (mut bond_sum, mut bond_cnt) = (0.0, 0usize);
    for b in &mol.bonds {
        if b.from != b.to {
            let d = (mol.atoms[b.to].x - mol.atoms[b.from].x)
                .hypot(mol.atoms[b.to].y - mol.atoms[b.from].y);
            if d.is_finite() && d > 1e-9 {
                bond_sum += d;
                bond_cnt += 1;
            }
        }
    }
    let raw_mean_bond = if bond_cnt > 0 {
        bond_sum / bond_cnt as f64
    } else {
        1.40
    };

    let pad = if cfg.padding.is_finite() {
        cfg.padding.clamp(0.02, 0.42)
    } else {
        0.16
    };
    let alpha = sanitize_alpha(cfg.alpha, 1.0);
    let font_size = sanitize_positive(cfg.font_size, 10.0);
    let box_edgewidth = if cfg.box_edgewidth.is_finite() {
        cfg.box_edgewidth.max(0.0)
    } else {
        0.9
    };
    let title_opt = cfg
        .show_title
        .then(|| trimmed_non_empty(mol.name.as_deref()))
        .flatten();
    let title_col = cfg.bond_color.unwrap_or(theme.label_color);
    let halo_bg = cfg
        .halo_color
        .unwrap_or_else(|| halo_color_for_axes(ax, theme));
    let framed_halo = cfg
        .halo_color
        .unwrap_or_else(|| cfg.box_facecolor.filter(|c| c.a >= 0.05).unwrap_or(halo_bg));

    match cfg.placement {
        MoleculePlacement::Direct => {
            let coords: Vec<(f64, f64)> = mol
                .atoms
                .iter()
                .map(|a| {
                    (
                        a.x * cfg.scale + cfg.offset.0,
                        a.y * cfg.scale + cfg.offset.1,
                    )
                })
                .collect();
            let mean_bond = raw_mean_bond * cfg.scale;

            let was_empty = ax.series.is_empty()
                && ax.patches.is_empty()
                && ax.annotations.is_empty()
                && ax.config.xlim.is_none()
                && ax.config.ylim.is_none();

            emit_molecule_into_axes(ax, mol, &coords, mean_bond, cfg, theme, halo_bg);

            let (t_xmin, t_xmax) = (
                xmin * cfg.scale + cfg.offset.0,
                xmax * cfg.scale + cfg.offset.0,
            );
            let (t_ymin, t_ymax) = (
                ymin * cfg.scale + cfg.offset.1,
                ymax * cfg.scale + cfg.offset.1,
            );
            let span = (t_xmax - t_xmin).max(t_ymax - t_ymin).max(mean_bond);
            let margin = (span * pad).max(0.55 * mean_bond);

            if let Some(title) = title_opt {
                ax.annotations.push(with_halo(
                    make_annotation(
                        title.to_string(),
                        (0.5 * (t_xmin + t_xmax), t_ymin - 0.65 * margin),
                        title_col,
                        (font_size * 0.95).max(7.5),
                        TextAlign::Center,
                        TextVAlign::Top,
                        FontWeight::Medium,
                        false,
                    ),
                    halo_bg,
                    2.0,
                ));
            }

            if cfg.auto_configure_axes && was_empty {
                let extra_bottom = if title_opt.is_some() {
                    0.85 * margin
                } else {
                    0.0
                };
                ax.config.xlim = Some((t_xmin - margin, t_xmax + margin));
                ax.config.ylim = Some((t_ymin - margin - extra_bottom, t_ymax + margin));
                configure_blank_axes(ax);
            }
        }
        MoleculePlacement::DataBox {
            x,
            y,
            width,
            height,
        } => {
            if !x.is_finite()
                || !y.is_finite()
                || !width.is_finite()
                || !height.is_finite()
                || width <= 0.0
                || height <= 0.0
            {
                return Err(CoreError::InvalidSpec(format!(
                    "molecule2d DataBox requires finite x/y and positive width/height, got ({x}, {y}, {width}, {height})"
                )));
            }

            let bg_zorder = cfg.zorder.unwrap_or(10).saturating_sub(1);
            if let Some(fc) = cfg.box_facecolor
                && fc.a > 0.0
            {
                ax.series.push(make_fill_between(
                    vec![x, x + width],
                    vec![y, y],
                    vec![y + height, y + height],
                    fc,
                    alpha,
                    bg_zorder,
                ));
            }
            if let Some(ec) = cfg.box_edgecolor
                && box_edgewidth > 0.0
            {
                ax.series.push(make_line_series(
                    vec![x, x + width, x + width, x, x],
                    vec![y, y, y + height, y + height, y],
                    ec,
                    box_edgewidth,
                    LineStyle::Solid,
                    alpha,
                    None,
                    bg_zorder,
                ));
            }

            let title_reserve_frac = if title_opt.is_some() { 0.14 } else { 0.0 };
            let (coords, s) = fit_molecule_in_box(
                mol,
                bounds,
                raw_mean_bond,
                (x, y, width, height),
                pad,
                title_reserve_frac,
            );
            emit_molecule_into_axes(ax, mol, &coords, raw_mean_bond * s, cfg, theme, framed_halo);

            if let Some(title) = title_opt {
                ax.annotations.push(with_halo(
                    make_annotation(
                        title.to_string(),
                        (x + 0.5 * width, y + 0.06 * height),
                        title_col,
                        (font_size * 0.90).max(7.0),
                        TextAlign::Center,
                        TextVAlign::Bottom,
                        FontWeight::Medium,
                        false,
                    ),
                    framed_halo,
                    2.0,
                ));
            }
        }
        MoleculePlacement::AxesInset { bounds_frac } => {
            if bounds_frac.iter().any(|&v| !v.is_finite())
                || bounds_frac[2] <= 0.0
                || bounds_frac[3] <= 0.0
            {
                return Err(CoreError::InvalidSpec(format!(
                    "molecule2d AxesInset bounds_frac {:?} must be finite with positive width and height",
                    bounds_frac
                )));
            }

            let mut overlay = make_molecule_inset_axes(ax, cfg);
            if cfg.box_edgecolor.is_some() && box_edgewidth > 0.0 {
                overlay.patches.push(PatchSpec::Rect {
                    x: 0.01,
                    y: 0.01,
                    width: 0.98,
                    height: 0.98,
                    facecolor: Color::TRANSPARENT,
                    edgecolor: cfg.box_edgecolor,
                    edgewidth: box_edgewidth,
                    alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                });
            }

            let title_reserve_frac = if title_opt.is_some() { 0.15 } else { 0.0 };
            let (coords, s) = fit_molecule_in_box(
                mol,
                bounds,
                raw_mean_bond,
                (0.0, 0.0, 1.0, 1.0),
                pad,
                title_reserve_frac,
            );
            emit_molecule_into_axes(
                &mut overlay,
                mol,
                &coords,
                raw_mean_bond * s,
                cfg,
                theme,
                framed_halo,
            );

            if let Some(title) = title_opt {
                overlay.annotations.push(with_halo(
                    make_annotation(
                        title.to_string(),
                        (0.5, 0.05),
                        title_col,
                        (font_size * 0.90).max(7.0),
                        TextAlign::Center,
                        TextVAlign::Bottom,
                        FontWeight::Medium,
                        true,
                    ),
                    framed_halo,
                    2.0,
                ));
            }

            ax.insets.push(InsetSpec {
                bounds_frac,
                indicate_zoom: false,
                indicator_color: Color::TRANSPARENT,
                indicator_linewidth: None,
                indicator_facecolor: None,
                indicator_dashed: false,
                axes: Box::new(overlay),
            });
        }
    }

    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::test_axes as fresh_axes;

    #[test]
    fn binary_lever_rule_mass_conservation_and_exact_fractions() {
        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = TieLineConfig {
            drop_y: Some(300.0),
            overall_label: Some("$x_0$".to_string()),
            ..TieLineConfig::default()
        };

        let res = apply_tie_line(&mut ax, 0.20, 0.80, 650.0, 0.35, &cfg, &theme)
            .expect("binary tie-line should succeed");

        assert!(res.on_segment);
        assert_eq!(res.off_line_distance, 0.0);
        // f_alpha = (0.80 - 0.35) / (0.80 - 0.20) = 0.45 / 0.60 = 0.75
        assert!((res.f_alpha - 0.75).abs() < 1e-12);
        assert!((res.f_beta - 0.25).abs() < 1e-12);
        assert!((res.f_alpha + res.f_beta - 1.0).abs() < 1e-15);

        // Verify bracket annotations contain expected percentage labels.
        let texts: Vec<&str> = ax.annotations.iter().map(|a| a.text.as_str()).collect();
        assert!(texts.iter().any(|t| t.contains("75.0%")));
        assert!(texts.iter().any(|t| t.contains("25.0%")));
        assert!(texts.iter().any(|t| t.contains("$x_0$")));
        assert!(ax.validate().is_ok());

        // Reversed endpoint ordering (x_alpha > x_beta) still conserves mass.
        let rev = compute_lever_rule(0.80, 0.20, 0.35, 650.0).expect("reversed endpoints valid");
        assert!((rev.f_alpha - 0.25).abs() < 1e-12);
        assert!((rev.f_beta - 0.75).abs() < 1e-12);
        assert!((rev.f_alpha + rev.f_beta - 1.0).abs() < 1e-15);
    }

    #[test]
    fn ternary_lever_rule_mass_conservation_and_collinear_projection() {
        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = TieLineConfig::default();

        // Alpha = (0.10, 0.80, 0.10), Beta = (0.50, 0.10, 0.40)
        // Overall = 0.65 * Alpha + 0.35 * Beta = (0.24, 0.555, 0.205)
        let alpha = (0.10, 0.80, 0.10);
        let beta = (0.50, 0.10, 0.40);
        let overall = (
            0.65 * alpha.0 + 0.35 * beta.0,
            0.65 * alpha.1 + 0.35 * beta.1,
            0.65 * alpha.2 + 0.35 * beta.2,
        );

        let res = apply_ternary_tie_line(&mut ax, alpha, beta, overall, &cfg, &theme)
            .expect("ternary tie-line should succeed");

        assert!(res.on_segment);
        assert!(res.off_line_distance < 1e-12);
        assert!((res.f_alpha - 0.65).abs() < 1e-12);
        assert!((res.f_beta - 0.35).abs() < 1e-12);
        assert!((res.f_alpha + res.f_beta - 1.0).abs() < 1e-15);

        // Scale invariance (percentage inputs summing to 100 give identical fractions).
        let pct_res = compute_ternary_lever_rule(
            (10.0, 80.0, 10.0),
            (50.0, 10.0, 40.0),
            (24.0, 55.5, 20.5),
            Some(100.0),
        )
        .expect("percentage barycentric inputs valid");
        assert!((pct_res.f_alpha - 0.65).abs() < 1e-12);
        assert!((pct_res.f_beta - 0.35).abs() < 1e-12);
        assert!((pct_res.f_alpha + pct_res.f_beta - 1.0).abs() < 1e-15);
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn tie_line_rejects_nan_and_coincident_endpoints_gracefully() {
        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = TieLineConfig::default();

        assert!(apply_tie_line(&mut ax, f64::NAN, 0.8, 500.0, 0.4, &cfg, &theme).is_err());
        assert!(apply_tie_line(&mut ax, 0.5, 0.5, 500.0, 0.5, &cfg, &theme).is_err());
        assert!(
            apply_ternary_tie_line(
                &mut ax,
                (0.0, 0.0, 0.0),
                (0.5, 0.25, 0.25),
                (0.25, 0.25, 0.5),
                &cfg,
                &theme,
            )
            .is_err()
        );
        assert!(
            apply_ternary_tie_line(
                &mut ax,
                (0.2, 0.3, 0.5),
                (0.2, 0.3, 0.5),
                (0.2, 0.3, 0.5),
                &cfg,
                &theme,
            )
            .is_err()
        );
    }

    #[test]
    fn molecule2d_renders_all_six_bond_orders_and_cpk_colors() {
        // Construct a synthetic molecule showcasing all 6 BondOrder variants and all CPK elements.
        let atoms = vec![
            Atom2D::new("C", 0.0, 0.0), // 0: interior chiral-like carbon (degree 4 -> implicit)
            Atom2D::new("O", 1.4, 0.0), // 1: red
            Atom2D::new("N", -1.4, 0.0), // 2: blue
            Atom2D::new("S", 0.0, 1.4), // 3: amber
            Atom2D::new("Cl", 0.0, -1.4), // 4: green
            Atom2D::new("P", 2.8, 0.0), // 5: orange
            Atom2D::new("F", -2.8, 0.0), // 6: green
        ];
        let bonds = vec![
            Bond2D::new(0, 1, BondOrder::Single),
            Bond2D::new(0, 2, BondOrder::Double),
            Bond2D::new(2, 6, BondOrder::Triple),
            Bond2D::new(1, 5, BondOrder::Aromatic),
            Bond2D::new(0, 3, BondOrder::Wedge),
            Bond2D::new(0, 4, BondOrder::Dash),
        ];
        let mol = Molecule2D::new(atoms, bonds);

        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = Molecule2DConfig {
            dash_count: 6,
            ..Molecule2DConfig::default()
        };
        apply_molecule2d(&mut ax, &mol, &cfg, &theme).expect("molecule2d should render");

        // Wedge emits 1 filled FillBetween triangle honoring zorder (no overlay PatchSpec::Polygon).
        let wedge_fills: Vec<i32> = ax
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::FillBetween { zorder, .. } => Some(*zorder),
                _ => None,
            })
            .collect();
        assert_eq!(
            wedge_fills,
            vec![10],
            "Wedge bond must emit a FillBetween triangle at default zorder 10"
        );
        assert!(
            ax.patches.is_empty(),
            "Wedge bond should not emit a PatchSpec::Polygon overlay"
        );

        // Expected line series count:
        // Single (1) + Double (2) + Triple (3) + Aromatic (2: 1 solid + 1 dashed) + Dash (6 hashes) = 14
        let line_count = ax
            .series
            .iter()
            .filter(|s| matches!(s, SeriesSpec::Line { .. }))
            .count();
        assert_eq!(line_count, 14);

        // Aromatic must emit at least one dashed line series.
        let dashed_count = ax
            .series
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    SeriesSpec::Line {
                        linestyle: LineStyle::Dashed,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(dashed_count, 1);

        // Interior carbon (index 0, degree 4) is skeletal implicit; 6 heteroatoms are labeled.
        assert_eq!(ax.annotations.len(), 6);
        assert!(ax.annotations.iter().all(|a| a.text != "C"));
        // Every visible atom label carries a white halo.
        assert!(
            ax.annotations
                .iter()
                .all(|a| a.border_color == Some(Color::WHITE) && a.border_width > 0.0)
        );

        // Verify CPK colors for O, N, S, F, Cl, P.
        let find_color = |sym: &str| {
            ax.annotations
                .iter()
                .find(|a| a.text == sym)
                .and_then(|a| a.color)
                .expect("heteroatom label present")
        };
        let ink = theme.label_color;
        assert_eq!(find_color("O"), cpk_color("O", ink));
        assert_eq!(find_color("N"), cpk_color("N", ink));
        assert_eq!(find_color("S"), cpk_color("S", ink));
        assert_eq!(find_color("Cl"), cpk_color("Cl", ink));
        assert_eq!(find_color("F"), cpk_color("F", ink));
        assert_eq!(find_color("P"), cpk_color("P", ink));
        assert_eq!(cpk_color("F", ink), cpk_color("Cl", ink));
        assert_ne!(cpk_color("O", ink), cpk_color("N", ink));
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn molecule2d_presets_and_placements_validate_cleanly() {
        let theme = Theme::default();
        let presets = [
            Molecule2D::benzene(),
            Molecule2D::caffeine(),
            Molecule2D::aspirin(),
            Molecule2D::water(),
        ];

        for mol in &presets {
            // 1. Direct placement
            let mut ax_direct = fresh_axes();
            apply_molecule2d(
                &mut ax_direct,
                mol,
                &Molecule2DConfig {
                    show_title: true,
                    ..Molecule2DConfig::default()
                },
                &theme,
            )
            .expect("direct preset render");
            assert!(ax_direct.validate().is_ok());

            // 2. DataBox placement
            let mut ax_box = fresh_axes();
            apply_molecule2d(
                &mut ax_box,
                mol,
                &Molecule2DConfig {
                    placement: MoleculePlacement::DataBox {
                        x: 10.0,
                        y: 20.0,
                        width: 40.0,
                        height: 30.0,
                    },
                    box_facecolor: Some(Color::WHITE.with_alpha(0.9)),
                    box_edgecolor: Some(Color::from_srgb_u8(0x94, 0xa3, 0xb8)),
                    ..Molecule2DConfig::default()
                },
                &theme,
            )
            .expect("databox preset render");
            assert!(ax_box.validate().is_ok());

            // 3. AxesInset placement
            let mut ax_inset = fresh_axes();
            apply_molecule2d(
                &mut ax_inset,
                mol,
                &Molecule2DConfig {
                    placement: MoleculePlacement::AxesInset {
                        bounds_frac: [0.58, 0.56, 0.38, 0.38],
                    },
                    show_title: true,
                    ..Molecule2DConfig::default()
                },
                &theme,
            )
            .expect("inset preset render");
            assert_eq!(ax_inset.insets.len(), 1);
            assert!(ax_inset.validate().is_ok());
        }

        // Benzene has 6 implicit ring carbons -> zero atom text annotations when show_title=false.
        let mut ax_benz = fresh_axes();
        apply_molecule2d(
            &mut ax_benz,
            &Molecule2D::benzene(),
            &Molecule2DConfig::default(),
            &theme,
        )
        .expect("benzene render");
        assert!(ax_benz.annotations.is_empty());
        assert_eq!(ax_benz.series.len(), 12); // 6 aromatic bonds * (1 solid + 1 dashed)
    }

    #[test]
    fn molecule2d_handles_empty_and_invalid_inputs_without_panicking() {
        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = Molecule2DConfig::default();

        // Empty molecule is a clean no-op.
        let empty = Molecule2D::new(vec![], vec![]);
        assert!(apply_molecule2d(&mut ax, &empty, &cfg, &theme).is_ok());

        // NaN atom coordinate returns Err instead of panicking.
        let bad_coord = Molecule2D::new(vec![Atom2D::new("O", f64::NAN, 0.0)], vec![]);
        assert!(apply_molecule2d(&mut ax, &bad_coord, &cfg, &theme).is_err());

        // Out-of-bounds bond atom index returns Err.
        let bad_bond = Molecule2D::new(
            vec![Atom2D::new("C", 0.0, 0.0)],
            vec![Bond2D::new(0, 5, BondOrder::Single)],
        );
        assert!(apply_molecule2d(&mut ax, &bad_bond, &cfg, &theme).is_err());

        // Invalid bond order string returns Err.
        assert!(BondOrder::from_name("quadruple").is_err());
        assert_eq!(
            BondOrder::from_name("aromatic").unwrap(),
            BondOrder::Aromatic
        );
        assert_eq!(BondOrder::from_name("wedge").unwrap(), BondOrder::Wedge);
        assert_eq!(BondOrder::from_name("dash").unwrap(), BondOrder::Dash);
    }

    #[test]
    fn ternary_non_collinear_composition_gates_on_segment_and_suppresses_brackets() {
        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = TieLineConfig {
            show_brackets: true,
            ..TieLineConfig::default()
        };

        // Non-collinear composition in the perpendicular strip between alpha and beta:
        // projection f_alpha == 0.5, yet off_line_distance ~ 0.606 violates mass conservation.
        let res = apply_ternary_tie_line(
            &mut ax,
            (0.8, 0.1, 0.1),
            (0.1, 0.8, 0.1),
            (0.1, 0.1, 0.8),
            &cfg,
            &theme,
        )
        .expect("off-line ternary tie-line computes projection without error");

        assert!((res.f_alpha - 0.5).abs() < 1e-12);
        assert!(
            res.off_line_distance > 0.5,
            "expected large off_line_distance, got {}",
            res.off_line_distance
        );
        assert!(
            !res.on_segment,
            "non-collinear ternary composition must report on_segment = false"
        );
        // No lever-arm percentage annotations should be emitted when mass balance fails.
        assert!(
            ax.annotations.is_empty(),
            "off-line ternary composition must not draw false lever-arm brackets"
        );
        assert!(ax.validate().is_ok());

        // Even a small 0.01 off-line perturbation must fail collinearity gating.
        let slightly_off =
            compute_ternary_lever_rule((0.1, 0.8, 0.1), (0.5, 0.1, 0.4), (0.26, 0.54, 0.20), None)
                .expect("perturbed projection succeeds");
        assert!(slightly_off.off_line_distance > 0.01);
        assert!(!slightly_off.on_segment);
    }

    #[test]
    fn databox_backdrop_uses_lower_zorder_series_and_no_overlay_rect_patch() {
        let mut ax = fresh_axes();
        let theme = Theme::default();
        let cfg = Molecule2DConfig {
            placement: MoleculePlacement::DataBox {
                x: 2.0,
                y: 5.0,
                width: 10.0,
                height: 8.0,
            },
            box_facecolor: Some(Color::WHITE),
            box_edgecolor: Some(Color::BLACK),
            box_edgewidth: 1.2,
            zorder: Some(15),
            ..Molecule2DConfig::default()
        };

        apply_molecule2d(&mut ax, &Molecule2D::benzene(), &cfg, &theme)
            .expect("DataBox render should succeed");

        assert!(
            ax.patches.is_empty(),
            "DataBox must not emit overlay PatchSpec::Rect on top of bonds"
        );

        let mut backdrop_fills = 0usize;
        let mut backdrop_borders = 0usize;
        let mut bond_zorders = Vec::new();
        for s in &ax.series {
            match s {
                SeriesSpec::FillBetween {
                    x, y1, y2, zorder, ..
                } if *zorder == 14 => {
                    assert_eq!(x, &vec![2.0, 12.0]);
                    assert_eq!(y1, &vec![5.0, 5.0]);
                    assert_eq!(y2, &vec![13.0, 13.0]);
                    backdrop_fills += 1;
                }
                SeriesSpec::Line { x, y, zorder, .. } if *zorder == 14 => {
                    assert_eq!(x.len(), 5);
                    assert_eq!(y.len(), 5);
                    assert_eq!(x.first(), x.last());
                    assert_eq!(y.first(), y.last());
                    backdrop_borders += 1;
                }
                SeriesSpec::Line { zorder, .. } | SeriesSpec::FillBetween { zorder, .. } => {
                    bond_zorders.push(*zorder);
                }
                _ => {}
            }
        }
        assert_eq!(backdrop_fills, 1, "expected 1 FillBetween backdrop");
        assert_eq!(backdrop_borders, 1, "expected 1 closed 5-point Line border");
        assert_eq!(bond_zorders.len(), 12);
        assert!(
            bond_zorders.iter().all(|&z| z == 15),
            "all molecule bonds must draw strictly above backdrop zorder 14"
        );
        assert!(ax.validate().is_ok());
    }

    #[test]
    fn visible_endpoints_do_not_double_trim_double_aromatic_or_triple_bonds() {
        let theme = Theme::default();

        // 1. Caffeine endocyclic C8=N9 double bond: C8 is implicit (t1=0), N9 is visible (t2=0.24*L).
        // Inner parallel bond should have length L - 0.14*L - 0.24*L = 0.62*L (not 0.48*L).
        let caff = Molecule2D::caffeine();
        let mut ax_caff = fresh_axes();
        apply_molecule2d(&mut ax_caff, &caff, &Molecule2DConfig::default(), &theme)
            .expect("caffeine render");

        let p_c8 = (caff.atoms[7].x, caff.atoms[7].y);
        let p_n9 = (caff.atoms[8].x, caff.atoms[8].y);
        let bond_len = (p_n9.0 - p_c8.0).hypot(p_n9.1 - p_c8.1);
        let line_lens: Vec<f64> = ax_caff
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Line { x, y, .. } if x.len() == 2 => {
                    Some((x[1] - x[0]).hypot(y[1] - y[0]))
                }
                _ => None,
            })
            .collect();
        let expected_c8_n9_inner = bond_len * (1.0 - 0.14 - 0.24);
        assert!(
            line_lens
                .iter()
                .any(|&d| (d - expected_c8_n9_inner).abs() < 1e-6),
            "expected C8=N9 inner bond length ~{expected_c8_n9_inner:.4}, got {line_lens:?}"
        );

        // 2. Benzene with show_all_carbons=true: t1 = t2 = 0.24*L > 0.14*L, so inner dashed
        // aromatic bonds must keep full eff_len = 0.52*L (no double-trim to 0.24*L).
        let benz = Molecule2D::benzene();
        let mut ax_benz = fresh_axes();
        apply_molecule2d(
            &mut ax_benz,
            &benz,
            &Molecule2DConfig {
                show_all_carbons: true,
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("benzene show_all_carbons render");
        let benz_edge =
            (benz.atoms[1].x - benz.atoms[0].x).hypot(benz.atoms[1].y - benz.atoms[0].y);
        let expected_eff = benz_edge * (1.0 - 2.0 * 0.24);
        for s in &ax_benz.series {
            if let SeriesSpec::Line {
                x,
                y,
                linestyle: LineStyle::Dashed,
                ..
            } = s
            {
                let d = (x[1] - x[0]).hypot(y[1] - y[0]);
                assert!(
                    (d - expected_eff).abs() < 1e-6,
                    "aromatic inner line was double-trimmed: expected {expected_eff:.4}, got {d:.4}"
                );
            }
        }

        // 3. Triple bond C#N with show_all_carbons=true: flanking lines must match eff_len = 0.52*L.
        let cn = Molecule2D::new(
            vec![Atom2D::new("C", 0.0, 0.0), Atom2D::new("N", 1.4, 0.0)],
            vec![Bond2D::new(0, 1, BondOrder::Triple)],
        );
        let mut ax_cn = fresh_axes();
        apply_molecule2d(
            &mut ax_cn,
            &cn,
            &Molecule2DConfig {
                show_all_carbons: true,
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("triple bond render");
        let expected_cn_eff = 1.4 * (1.0 - 2.0 * 0.24);
        assert_eq!(ax_cn.series.len(), 3);
        for s in &ax_cn.series {
            if let SeriesSpec::Line { x, y, .. } = s {
                let d = (x[1] - x[0]).hypot(y[1] - y[0]);
                assert!(
                    (d - expected_cn_eff).abs() < 1e-6,
                    "triple bond line double-trimmed: expected {expected_cn_eff:.4}, got {d:.4}"
                );
            }
        }
    }

    #[test]
    fn ring_detection_handles_macrocycles_and_concave_rings() {
        let theme = Theme::default();

        // 1. 12-membered aromatic macrocycle (> 8 atoms) must orient every dashed inner bond
        // strictly closer to the ring center (0, 0) than its outer perimeter bond.
        let r = 3.0;
        let n = 12usize;
        let atoms_macro: Vec<Atom2D> = (0..n)
            .map(|k| {
                let theta = 2.0 * std::f64::consts::PI * (k as f64) / (n as f64);
                Atom2D::new("C", r * theta.cos(), r * theta.sin())
            })
            .collect();
        let bonds_macro: Vec<Bond2D> = (0..n)
            .map(|k| Bond2D::new(k, (k + 1) % n, BondOrder::Aromatic))
            .collect();
        let macrocycle = Molecule2D::new(atoms_macro, bonds_macro);
        let mut ax_macro = fresh_axes();
        apply_molecule2d(
            &mut ax_macro,
            &macrocycle,
            &Molecule2DConfig::default(),
            &theme,
        )
        .expect("macrocycle render");

        let mut solid_radii = Vec::new();
        let mut dashed_radii = Vec::new();
        for s in &ax_macro.series {
            if let SeriesSpec::Line {
                x, y, linestyle, ..
            } = s
            {
                let mx = 0.5 * (x[0] + x[1]);
                let my = 0.5 * (y[0] + y[1]);
                let rad = mx.hypot(my);
                if *linestyle == LineStyle::Dashed {
                    dashed_radii.push(rad);
                } else {
                    solid_radii.push(rad);
                }
            }
        }
        assert_eq!(solid_radii.len(), n);
        assert_eq!(dashed_radii.len(), n);
        for (sr, dr) in solid_radii.iter().zip(dashed_radii.iter()) {
            assert!(
                dr < sr,
                "macrocycle aromatic inner bond must lie inside ring (dr={dr:.4} >= sr={sr:.4})"
            );
        }

        // 2. Concave U-shaped 6-ring where the unweighted centroid lies on the wrong (notch)
        // side of indented edge 3->4: (3,4) -> (2,1).
        // Signed area is +22 (CCW), so inward normal of 3->4 points down-right (+x, -y),
        // strictly inside the right arm of the U, NOT up-left into the notch!
        let concave_atoms = vec![
            Atom2D::new("C", 0.0, 0.0),
            Atom2D::new("C", 4.0, 0.0),
            Atom2D::new("C", 4.0, 4.0),
            Atom2D::new("C", 3.0, 4.0),
            Atom2D::new("C", 2.0, 1.0),
            Atom2D::new("C", 1.0, 4.0),
        ];
        let concave_bonds = vec![
            Bond2D::new(0, 1, BondOrder::Single),
            Bond2D::new(1, 2, BondOrder::Single),
            Bond2D::new(2, 3, BondOrder::Single),
            Bond2D::new(3, 4, BondOrder::Double),
            Bond2D::new(4, 5, BondOrder::Single),
            Bond2D::new(5, 0, BondOrder::Single),
        ];
        let concave = Molecule2D::new(concave_atoms, concave_bonds);
        let mut ax_conc = fresh_axes();
        apply_molecule2d(&mut ax_conc, &concave, &Molecule2DConfig::default(), &theme)
            .expect("concave ring render");

        // Bond 3->4 is index 3, so its outer segment is ax_conc.series[3] and inner segment is [4].
        let (outer_mid, inner_mid) = match (&ax_conc.series[3], &ax_conc.series[4]) {
            (SeriesSpec::Line { x: ox, y: oy, .. }, SeriesSpec::Line { x: ix, y: iy, .. }) => (
                (0.5 * (ox[0] + ox[1]), 0.5 * (oy[0] + oy[1])),
                (0.5 * (ix[0] + ix[1]), 0.5 * (iy[0] + iy[1])),
            ),
            other => panic!("expected two Line segments for concave double bond, got {other:?}"),
        };
        // Inward shift from (2.5, 2.5) must move toward +x and -y (into the solid right arm).
        assert!(
            inner_mid.0 > outer_mid.0 && inner_mid.1 < outer_mid.1,
            "concave double bond flipped into notch: outer={outer_mid:?}, inner={inner_mid:?}"
        );
    }

    #[test]
    fn wedge_honors_zorder_all_orientations_and_nan_alpha_is_sanitized() {
        let theme = Theme::default();
        // Test horizontal right, horizontal left, vertical up, vertical down, and diagonal wedges.
        let atoms = vec![
            Atom2D::new("C", 0.0, 0.0),
            Atom2D::new("H", 1.4, 0.0),
            Atom2D::new("H", -1.4, 0.0),
            Atom2D::new("H", 0.0, 1.4),
            Atom2D::new("H", 0.0, -1.4),
            Atom2D::new("H", 1.0, 1.0),
        ];
        let bonds = vec![
            Bond2D::new(0, 1, BondOrder::Wedge),
            Bond2D::new(0, 2, BondOrder::Wedge),
            Bond2D::new(0, 3, BondOrder::Wedge),
            Bond2D::new(0, 4, BondOrder::Wedge),
            Bond2D::new(0, 5, BondOrder::Wedge),
        ];
        let mol = Molecule2D::new(atoms, bonds);

        let mut ax = fresh_axes();
        let cfg = Molecule2DConfig {
            zorder: Some(25),
            alpha: f32::NAN,
            ..Molecule2DConfig::default()
        };
        apply_molecule2d(&mut ax, &mol, &cfg, &theme).expect("wedges render with NaN alpha");
        assert!(ax.patches.is_empty());

        let fills: Vec<(i32, f32, usize)> = ax
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::FillBetween {
                    x, alpha, zorder, ..
                } => Some((*zorder, *alpha, x.len())),
                _ => None,
            })
            .collect();
        assert_eq!(fills.len(), 5);
        assert!(
            fills
                .iter()
                .all(|&(z, a, len)| z == 25 && a == 1.0 && (len == 2 || len == 3))
        );
        assert!(ax.validate().is_ok());

        // Verify NaN alpha is also sanitized in DataBox and AxesInset frames.
        let mut ax_box = fresh_axes();
        apply_molecule2d(
            &mut ax_box,
            &Molecule2D::water(),
            &Molecule2DConfig {
                placement: MoleculePlacement::DataBox {
                    x: 0.0,
                    y: 0.0,
                    width: 10.0,
                    height: 10.0,
                },
                box_facecolor: Some(Color::WHITE),
                box_edgecolor: Some(Color::BLACK),
                alpha: f32::NAN,
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("DataBox with NaN alpha should succeed");
        for s in &ax_box.series {
            match s {
                SeriesSpec::FillBetween { alpha, .. } | SeriesSpec::Line { alpha, .. } => {
                    assert!(alpha.is_finite() && *alpha == 1.0);
                }
                _ => {}
            }
        }

        let mut ax_inset = fresh_axes();
        apply_molecule2d(
            &mut ax_inset,
            &Molecule2D::water(),
            &Molecule2DConfig {
                placement: MoleculePlacement::AxesInset {
                    bounds_frac: [0.5, 0.5, 0.4, 0.4],
                },
                box_edgecolor: Some(Color::BLACK),
                alpha: f32::INFINITY,
                ..Molecule2DConfig::default()
            },
            &theme,
        )
        .expect("AxesInset with Inf alpha should succeed");
        for p in &ax_inset.insets[0].axes.patches {
            if let PatchSpec::Rect { alpha, .. } = p {
                assert!(alpha.is_finite() && *alpha == 1.0);
            }
        }
    }

    #[test]
    fn tie_line_span_estimation_drop_label_clearance_and_ternary_scale() {
        let theme = Theme::default();

        // 1. estimate_axes_span includes FillBetween and PatchSpec bounds.
        let mut ax_span = fresh_axes();
        ax_span.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0],
            y1: vec![200.0, 200.0],
            y2: vec![1000.0, 1000.0],
            color: Color::WHITE,
            alpha: 0.5,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax_span.patches.push(PatchSpec::Rect {
            x: 0.0,
            y: 100.0,
            width: 2.0,
            height: 1100.0,
            facecolor: Color::TRANSPARENT,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });
        let (x_sp, y_sp) = estimate_axes_span(&ax_span, &[]);
        assert!((x_sp - 2.0).abs() < 1e-12);
        assert!((y_sp - 1100.0).abs() < 1e-12);

        // 2. Degenerate high-temperature tie-line without ylim or drop_y uses scale-aware y_span
        // (1000 * 0.25 = 250.0) instead of collapsing to 1.0.
        let mut ax_hi_t = fresh_axes();
        apply_tie_line(
            &mut ax_hi_t,
            0.2,
            0.8,
            1000.0,
            0.4,
            &TieLineConfig::default(),
            &theme,
        )
        .expect("high-T tie-line should succeed");
        let bracket_y_max = ax_hi_t
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Line { y, .. } if y.len() == 4 => y.get(1).copied(),
                _ => None,
            })
            .fold(f64::NEG_INFINITY, f64::max);
        // bracket_offset = 0.06, y_span = 250.0 -> bracket bar at 1000 + 15.0 = 1015.0
        assert!(
            (bracket_y_max - 1015.0).abs() < 1e-6,
            "expected scale-aware bracket y ~1015.0, got {bracket_y_max}"
        );

        // 3. overall_label clears vertical drop-line at x0 (both with and without brackets).
        let mut ax_drop = fresh_axes();
        apply_tie_line(
            &mut ax_drop,
            0.20,
            0.80,
            650.0,
            0.35,
            &TieLineConfig {
                drop_y: Some(300.0),
                overall_label: Some("$x_0$".to_string()),
                bracket_offset: 0.06,
                show_brackets: true,
                ..TieLineConfig::default()
            },
            &theme,
        )
        .expect("tie-line with drop_y and brackets should succeed");
        let x0_ann = ax_drop
            .annotations
            .iter()
            .find(|a| a.text == "$x_0$")
            .expect("overall_label present");
        assert!(
            x0_ann.x > 0.35,
            "overall_label should shift right into longer arm to clear drop-line at x0=0.35, got x={}",
            x0_ann.x
        );
        assert_eq!(x0_ann.align, TextAlign::Left);

        let mut ax_drop_nobracket = fresh_axes();
        apply_tie_line(
            &mut ax_drop_nobracket,
            0.20,
            0.80,
            650.0,
            0.35,
            &TieLineConfig {
                drop_y: Some(300.0),
                overall_label: Some("$x_0$".to_string()),
                bracket_offset: 0.06,
                show_brackets: false,
                ..TieLineConfig::default()
            },
            &theme,
        )
        .expect("tie-line with drop_y and no brackets should succeed");
        let x0_ann_above = ax_drop_nobracket
            .annotations
            .iter()
            .find(|a| a.text == "$x_0$")
            .expect("overall_label present");
        assert!(
            x0_ann_above.y > 650.0,
            "without brackets, overall_label should flip above tie-line to clear downward drop-line"
        );

        // 4. ternary_scale validates invalid scales and enables trace-scale (1e-15) compositions.
        assert!(
            compute_ternary_lever_rule(
                (0.1, 0.8, 0.1),
                (0.5, 0.1, 0.4),
                (0.24, 0.555, 0.205),
                Some(0.0)
            )
            .is_err()
        );
        assert!(
            compute_ternary_lever_rule(
                (0.1, 0.8, 0.1),
                (0.5, 0.1, 0.4),
                (0.24, 0.555, 0.205),
                Some(f64::NAN)
            )
            .is_err()
        );
        let trace = compute_ternary_lever_rule(
            (0.1e-15, 0.8e-15, 0.1e-15),
            (0.5e-15, 0.1e-15, 0.4e-15),
            (0.24e-15, 0.555e-15, 0.205e-15),
            Some(1e-15),
        )
        .expect("trace-scale ternary lever rule should succeed with matching ternary_scale");
        assert!(trace.on_segment);
        assert!((trace.f_alpha - 0.65).abs() < 1e-12);
        assert!((trace.f_beta - 0.35).abs() < 1e-12);
    }
}
