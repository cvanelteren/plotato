use super::*;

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

pub(super) fn estimate_axes_span(ax: &AxesSpec, extra_pts: &[(f64, f64)]) -> (f64, f64) {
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
