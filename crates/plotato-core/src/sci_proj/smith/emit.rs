use super::super::{
    ScatterStyle, StrokeSpec, configure_hidden_cartesian_axes, fmt_compact_num, outward_align,
    positive_or, push_annotation, push_line, push_marked_line, push_scatter, sample_circle,
    sanitize_alpha, theme_color,
};
use super::math::*;
use crate::CoreError;
use crate::spec::{AxesSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, MarkerShape, TextAlign, TextVAlign, Theme};
use std::f64::consts::{FRAC_1_SQRT_2, TAU};

/// Sample the exact interior arc of a constant-reactance circle `x != 0` clipped to `|Gamma| <= 1`.
///
/// Parametrizes `phi in [0, 2 * atan(|x|)]` starting from the open-circuit point `(1, 0)`
/// using the cancellation-free half-angle identities
/// `gx = 1 - sin(phi) / |x|`, `gy = sign(x) * 2 * sin^2(phi / 2) / |x|` so small `|x|`
/// never escapes the unit disk or suffers catastrophic cancellation.
/// When `negate` is true, returns the 180-degree rotated constant-susceptance arc for the
/// dual admittance Smith grid.
pub(super) fn sample_reactance_arc(
    x: f64,
    n_full_circle: usize,
    negate: bool,
) -> (Vec<f64>, Vec<f64>) {
    let abs_x = x.abs();
    let x_sign = x.signum();
    let span = 2.0 * abs_x.atan();
    let steps = (((n_full_circle as f64) * (span / TAU)).ceil() as usize).clamp(24, n_full_circle);

    let sign = if negate { -1.0 } else { 1.0 };
    let mut xs = Vec::with_capacity(steps + 1);
    let mut ys = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let phi = (i as f64 / steps as f64) * span;
        let half_sin = (0.5 * phi).sin();
        let gx = 1.0 - phi.sin() / abs_x;
        let gy = x_sign * (2.0 * half_sin * half_sin) / abs_x;
        xs.push(sign * gx);
        ys.push(sign * gy);
    }
    (xs, ys)
}

fn emit_smith_mesh(
    ax: &mut AxesSpec,
    resistances: &[f64],
    reactances: &[f64],
    samples: usize,
    negate: bool,
    stroke: StrokeSpec,
) {
    let sign = if negate { -1.0 } else { 1.0 };
    for &r in resistances {
        if !r.is_finite() || r <= 0.0 {
            continue;
        }
        let (xs, ys) = sample_circle(sign * r / (r + 1.0), 0.0, 1.0 / (r + 1.0), samples);
        push_line(ax, xs, ys, None, stroke);
    }
    for &x in reactances {
        if !x.is_finite() || x.abs() <= 1e-12 {
            continue;
        }
        let (xs, ys) = sample_reactance_arc(x, samples, negate);
        push_line(ax, xs, ys, None, stroke);
    }
}

fn push_radial_callout(
    ax: &mut AxesSpec,
    text: &str,
    pos: [f64; 2],
    offset: f64,
    fallback_dir: (f64, f64),
    color: Color,
    font_size: f64,
) {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return;
    }
    let rad = pos[0].hypot(pos[1]);
    let (ux, uy) = if rad > 0.08 {
        (pos[0] / rad, pos[1] / rad)
    } else {
        fallback_dir
    };
    let (align, valign) = outward_align(ux, uy, 0.15);
    push_annotation(
        ax,
        trimmed.to_string(),
        [pos[0] + offset * ux, pos[1] + offset * uy],
        color,
        font_size,
        align,
        valign,
    );
}

/// Next cycle color counting logical plotted data traces rather than grid lines or
/// individual NaN-split segments, so toggling Smith grid overlays, NaN-splitting a trace,
/// emitting a single-point `Scatter`-only trace, or overriding `zorder` all advance the
/// palette consistently.
fn next_data_cycle_color(ax: &AxesSpec, theme: &Theme) -> Color {
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    let bg_col = theme.axes_facecolor;
    let mut trace_count = 0usize;
    let mut cur_color: Option<Color> = None;
    let mut cur_max_zorder = i32::MIN;
    let mut cur_has_label = false;

    for series in &ax.series {
        let (col, zorder, has_label) = match series {
            // Grid lines from `apply_smith_grid` always have `markersize == 0.0`, no label,
            // and `zorder <= 5`.
            SeriesSpec::Line {
                label: None,
                markersize,
                zorder,
                ..
            } if *markersize == 0.0 && *zorder <= 5 => continue,
            SeriesSpec::Line {
                color,
                zorder,
                label,
                ..
            } => (*color, *zorder, label.is_some()),
            SeriesSpec::Scatter {
                color,
                edgecolor,
                zorder,
                label,
                ..
            } => {
                // Open-ring start markers use `color = bg_col` and `edgecolor = Some(trace_col)`.
                let resolved = if *color == bg_col {
                    edgecolor.unwrap_or(*color)
                } else {
                    *color
                };
                (resolved, *zorder, label.is_some())
            }
            _ => continue,
        };

        let starts_new_trace =
            cur_color != Some(col) || zorder < cur_max_zorder || (has_label && cur_has_label);
        if starts_new_trace {
            trace_count += 1;
            cur_color = Some(col);
            cur_max_zorder = zorder;
            cur_has_label = has_label;
        } else {
            cur_max_zorder = cur_max_zorder.max(zorder);
            cur_has_label |= has_label;
        }
    }

    cycle.color_at(trace_count)
}

// ===========================================================================
// Public scene-graph primitives
// ===========================================================================

/// Configure `ax` as an equal-aspect Smith chart with hidden Cartesian spines and
/// emit the unit circle `|Gamma| = 1`, real axis `x = 0`, constant-resistance circles,
/// clipped constant-reactance arcs, optional dual admittance grid, optional VSWR circles,
/// and crisp resistance/reactance labels into [`AxesSpec`].
pub fn apply_smith_grid(ax: &mut AxesSpec, cfg: &SmithConfig, theme: &Theme) {
    let dark = is_dark_theme(theme);
    let samples = cfg.curve_samples.max(24);

    let border_col = theme_color(
        cfg.border_color,
        dark,
        (0xd0, 0xd7, 0xde),
        theme.axes_edgecolor,
    );
    let grid_col = theme_color(
        cfg.grid_color,
        dark,
        (0x64, 0x74, 0x8b),
        Color::from_srgb_u8(0x94, 0xa3, 0xb8),
    );
    let adm_col = theme_color(
        cfg.admittance_color,
        dark,
        (0x60, 0xa5, 0xfa),
        Color::from_srgb_u8(0x3b, 0x82, 0xf6),
    );
    let vswr_col = theme_color(
        cfg.vswr_color,
        dark,
        (0xf5, 0x9e, 0x0b),
        Color::from_srgb_u8(0xd9, 0x5f, 0x2b),
    );
    let label_col = theme_color(cfg.label_color, dark, (0xe6, 0xed, 0xf3), theme.label_color);

    let border_lw = positive_or(cfg.border_linewidth, 1.25);
    let grid_lw = positive_or(cfg.grid_linewidth, 0.65);
    let adm_lw = positive_or(cfg.admittance_linewidth, 0.55);
    let vswr_lw = positive_or(cfg.vswr_linewidth, 0.85);
    let label_fs = positive_or(cfg.label_fontsize, 7.8);

    // Configure equal-aspect circular bounds and hide standard Cartesian spines/ticks.
    let lim = if cfg.show_labels { 1.24 } else { 1.08 };
    configure_hidden_cartesian_axes(ax, (-lim, lim), (-lim, lim));

    // 1. Optional dual admittance grid (zorder = 1): exact 180-degree rotation of Z grid.
    if cfg.admittance_grid {
        let adm_stroke = StrokeSpec::new(
            adm_col,
            adm_lw,
            cfg.admittance_linestyle,
            sanitize_alpha(cfg.admittance_alpha, 0.38),
            1,
        );
        emit_smith_mesh(
            ax,
            &cfg.resistance_circles,
            &cfg.reactance_arcs,
            samples,
            true,
            adm_stroke,
        );
    }

    // 2. Primary impedance grid (zorder = 2): horizontal real axis (x = 0),
    //    constant-resistance circles, and clipped constant-reactance arcs.
    let grid_stroke = StrokeSpec::solid(grid_col, grid_lw, sanitize_alpha(cfg.grid_alpha, 0.65), 2);
    push_line(ax, vec![-1.0, 1.0], vec![0.0, 0.0], None, grid_stroke);
    emit_smith_mesh(
        ax,
        &cfg.resistance_circles,
        &cfg.reactance_arcs,
        samples,
        false,
        grid_stroke,
    );

    // 3. Optional concentric VSWR circles (zorder = 3).
    let vswr_stroke = StrokeSpec::new(
        vswr_col,
        vswr_lw,
        cfg.vswr_linestyle,
        sanitize_alpha(cfg.vswr_alpha, 0.78),
        3,
    );
    for &s in &cfg.vswr_circles {
        if !s.is_finite() || s <= 1.0 {
            continue;
        }
        if let Some(rho) = gamma_radius_from_vswr(s)
            && rho > 1e-9
            && rho < 1.0
        {
            let (xs, ys) = sample_circle(0.0, 0.0, rho, samples);
            push_line(ax, xs, ys, None, vswr_stroke);
            if cfg.show_labels && cfg.show_vswr_labels {
                push_annotation(
                    ax,
                    format!("VSWR {}", fmt_compact_num(s, 4)),
                    [0.0, -rho - 0.018],
                    vswr_col,
                    (label_fs * 0.9).max(6.0),
                    TextAlign::Center,
                    TextVAlign::Top,
                );
            }
        }
    }

    // 4. Outer unit circle |Gamma| = 1 (zorder = 5).
    let (rim_x, rim_y) = sample_circle(0.0, 0.0, 1.0, samples);
    push_line(
        ax,
        rim_x,
        rim_y,
        None,
        StrokeSpec::solid(border_col, border_lw, 0.95, 5),
    );

    // 5. Crisp resistance labels along the horizontal axis and reactance labels along the rim.
    if cfg.show_labels {
        push_annotation(
            ax,
            "0".to_string(),
            [-1.06, 0.0],
            label_col,
            label_fs,
            TextAlign::Right,
            TextVAlign::Center,
        );
        push_annotation(
            ax,
            "∞".to_string(),
            [1.06, 0.0],
            label_col,
            label_fs,
            TextAlign::Left,
            TextVAlign::Center,
        );

        // Resistance labels positioned cleanly above the real axis and slightly left of each
        // circle's vertical tangent crossing at Gamma = ((r - 1) / (r + 1), 0).
        for &r in &cfg.resistance_circles {
            if !r.is_finite() || r <= 0.0 {
                continue;
            }
            let [gr, _] = z_to_gamma(r, 0.0);
            if gr.is_finite() {
                push_annotation(
                    ax,
                    fmt_compact_num(r, 4),
                    [gr - 0.018, 0.022],
                    label_col,
                    label_fs,
                    TextAlign::Right,
                    TextVAlign::Bottom,
                );
            }
        }

        // Reactance labels radiating cleanly outside the unit circle rim at Gamma(0, x).
        let rim_label_r = 1.065;
        for &x in &cfg.reactance_arcs {
            if !x.is_finite() || x.abs() <= 1e-12 {
                continue;
            }
            let [u, v] = z_to_gamma(0.0, x);
            if !u.is_finite() || !v.is_finite() {
                continue;
            }
            let (align, valign) = outward_align(u, v, 0.15);
            let sign_prefix = if x > 0.0 { "+j" } else { "-j" };
            push_annotation(
                ax,
                format!("{sign_prefix}{}", fmt_compact_num(x.abs(), 4)),
                [u * rim_label_r, v * rim_label_r],
                label_col,
                label_fs,
                align,
                valign,
            );
        }
    }
}

/// Normalize complex impedance samples `(z_real, z_imag)` by characteristic impedance `z0`,
/// map them to reflection coefficients `Gamma = (z/z0 - 1) / (z/z0 + 1)`, and emit the
/// Smith chart curve plus optional frequency markers and start/end highlights into `ax`.
///
/// Returns the mapped `[Gamma_r, Gamma_i]` vector aligned 1-to-1 with the input slices
/// (`[NaN, NaN]` at invalid or pole samples).
pub fn apply_smith_impedance(
    ax: &mut AxesSpec,
    z_real: &[f64],
    z_imag: &[f64],
    z0: f64,
    cfg: &SmithImpedanceConfig,
    theme: &Theme,
) -> Result<Vec<[f64; 2]>, CoreError> {
    if z_real.len() != z_imag.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "smith impedance length mismatch: z_real={}, z_imag={}",
            z_real.len(),
            z_imag.len()
        )));
    }
    if !z0.is_finite() || z0 <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "characteristic impedance z0 must be finite and > 0, got {z0}"
        )));
    }
    if !cfg.linewidth.is_finite() || cfg.linewidth <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "smith impedance linewidth must be finite and > 0, got {}",
            cfg.linewidth
        )));
    }
    if z_real.is_empty() {
        return Ok(Vec::new());
    }

    let trace_col = cfg
        .color
        .unwrap_or_else(|| next_data_cycle_color(ax, theme));
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let base_z = cfg.zorder.unwrap_or(DATA_ZORDER_BASE);
    let bg_col = theme.axes_facecolor;
    let text_col = theme_color(
        None,
        is_dark_theme(theme),
        (0xe6, 0xed, 0xf3),
        theme.label_color,
    );

    // Map all impedance samples into the reflection-coefficient plane.
    let gammas: Vec<[f64; 2]> = z_real
        .iter()
        .zip(z_imag.iter())
        .map(|(&zr, &zi)| z_to_gamma(zr / z0, zi / z0))
        .collect();

    // Partition into NaN-free continuous runs so invalid points create clean breaks.
    let mut runs: Vec<(Vec<f64>, Vec<f64>, usize)> = Vec::new();
    let mut cur_x: Vec<f64> = Vec::new();
    let mut cur_y: Vec<f64> = Vec::new();
    let mut cur_start: usize = 0;
    let mut first_finite: Option<usize> = None;
    let mut last_finite: Option<usize> = None;

    for (idx, &[gr, gi]) in gammas.iter().enumerate() {
        if gr.is_finite() && gi.is_finite() {
            if cur_x.is_empty() {
                cur_start = idx;
            }
            first_finite.get_or_insert(idx);
            last_finite = Some(idx);
            cur_x.push(gr);
            cur_y.push(gi);
        } else if !cur_x.is_empty() {
            runs.push((
                std::mem::take(&mut cur_x),
                std::mem::take(&mut cur_y),
                cur_start,
            ));
        }
    }
    if !cur_x.is_empty() {
        runs.push((cur_x, cur_y, cur_start));
    }

    let mut emitted_label = false;
    let mut take_label = || {
        (!emitted_label)
            .then(|| {
                emitted_label = true;
                cfg.label.clone()
            })
            .flatten()
    };
    let markersize = positive_or(cfg.markersize, 4.0);
    let ep_size = positive_or(cfg.endpoint_marker_size, 48.0);
    let trace_stroke = StrokeSpec::new(trace_col, cfg.linewidth, cfg.linestyle, alpha, base_z);

    for (rx, ry, start_idx) in runs {
        if rx.len() >= 2 {
            push_marked_line(
                ax,
                rx,
                ry,
                take_label(),
                trace_stroke,
                cfg.marker,
                markersize,
            );
        } else if rx.len() == 1 {
            let covered_by_start = cfg.show_start_marker && first_finite == Some(start_idx);
            let covered_by_end = cfg.show_end_marker && last_finite == Some(start_idx);
            if !covered_by_start && !covered_by_end {
                push_scatter(
                    ax,
                    rx,
                    ry,
                    vec![ep_size],
                    take_label(),
                    ScatterStyle {
                        color: trace_col,
                        marker: if cfg.marker == MarkerShape::None {
                            MarkerShape::Circle
                        } else {
                            cfg.marker
                        },
                        edgecolor: Some(bg_col),
                        edgewidth: 1.0,
                        alpha,
                        zorder: base_z,
                    },
                );
            }
        }
    }

    // Optional frequency markers with radial callout labels.
    let fm_fs = positive_or(cfg.freq_label_fontsize, 7.8);
    if !cfg.freq_markers.is_empty() {
        let fm_size = positive_or(cfg.freq_marker_size, 36.0);
        let mut fm_x = Vec::new();
        let mut fm_y = Vec::new();

        for fm in &cfg.freq_markers {
            let Some(&pos @ [gr, gi]) = gammas.get(fm.index) else {
                continue;
            };
            if !gr.is_finite() || !gi.is_finite() {
                continue;
            }
            fm_x.push(gr);
            fm_y.push(gi);
            push_radial_callout(
                ax,
                &fm.label,
                pos,
                0.055,
                (FRAC_1_SQRT_2, FRAC_1_SQRT_2),
                text_col,
                fm_fs,
            );
        }

        if !fm_x.is_empty() {
            push_scatter(
                ax,
                fm_x,
                fm_y,
                vec![fm_size],
                None,
                ScatterStyle {
                    color: trace_col,
                    marker: if cfg.freq_marker_shape == MarkerShape::None {
                        MarkerShape::Circle
                    } else {
                        cfg.freq_marker_shape
                    },
                    edgecolor: Some(bg_col),
                    edgewidth: 1.1,
                    alpha: 1.0,
                    zorder: base_z + 2,
                },
            );
        }
    }

    // Optional start (open ring) and end (filled circle) highlights.
    let endpoints = [
        (
            cfg.show_start_marker.then_some(first_finite).flatten(),
            bg_col,
            trace_col,
            1.6,
            base_z + 3,
            cfg.start_label.as_deref(),
            (-FRAC_1_SQRT_2, FRAC_1_SQRT_2),
        ),
        (
            cfg.show_end_marker
                .then_some(last_finite)
                .flatten()
                .filter(|&idx| !cfg.show_start_marker || first_finite != Some(idx)),
            trace_col,
            bg_col,
            1.1,
            base_z + 4,
            cfg.end_label.as_deref(),
            (FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        ),
    ];
    for (maybe_idx, fill, edge, ew, zorder, lbl, fallback_dir) in endpoints {
        let Some(idx) = maybe_idx else {
            continue;
        };
        let pos = gammas[idx];
        push_scatter(
            ax,
            vec![pos[0]],
            vec![pos[1]],
            vec![ep_size],
            take_label(),
            ScatterStyle {
                color: fill,
                marker: MarkerShape::Circle,
                edgecolor: Some(edge),
                edgewidth: ew,
                alpha: 1.0,
                zorder,
            },
        );
        if let Some(text) = lbl {
            push_radial_callout(ax, text, pos, 0.06, fallback_dir, text_col, fm_fs);
        }
    }

    Ok(gammas)
}
