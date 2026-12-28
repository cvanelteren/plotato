use crate::sci_proj::{
    ScatterStyle, StrokeSpec, configure_hidden_cartesian_axes, fmt_compact_num, make_annotation,
    outward_align, positive_or, push_line, push_points_line, push_scatter, sample_circle,
    sanitize_alpha, theme_color,
};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, FontWeight, HatchPattern, TextAlign, TextVAlign, Theme};

use super::{
    StereonetConfig, StereonetPlanesConfig, pole_to_plane, project_plunge_trend,
    project_strike_dip_plane, small_circle,
};

// ============================================================================
// Shared AxesSpec emission helpers
// ============================================================================

pub(super) fn resolve_cycle_color(ax: &AxesSpec, theme: &Theme, idx: usize) -> Color {
    ax.config
        .cycle
        .as_ref()
        .unwrap_or(&theme.cycle)
        .color_at(idx)
}

/// Count logical data-series color groups already emitted on `ax`, ignoring stereonet grid
/// lines (`zorder <= 6`, unlabeled) so repeated calls to planes/poles/small-circle emitters
/// advance the color cycle automatically.
pub(super) fn next_data_cycle_index(ax: &AxesSpec) -> usize {
    let mut count = 0usize;
    let mut prev_col: Option<Color> = None;
    let mut prev_has_label = false;

    for series in &ax.series {
        let (col, has_label) = match series {
            SeriesSpec::Line {
                label: None,
                zorder,
                ..
            } if *zorder <= 6 => continue,
            SeriesSpec::Line { color, label, .. } | SeriesSpec::Scatter { color, label, .. } => {
                (*color, label.is_some())
            }
            _ => continue,
        };
        if prev_col != Some(col) || (has_label && prev_has_label) {
            count += 1;
            prev_col = Some(col);
            prev_has_label = has_label;
        } else {
            prev_has_label |= has_label;
        }
    }
    count
}

pub(super) fn theme_primitive_color(theme: &Theme) -> Color {
    theme_color(
        None,
        is_dark_theme(theme),
        (0xd6, 0xde, 0xe8),
        Color::from_srgb_u8(0x22, 0x25, 0x2a),
    )
}

pub(super) fn theme_grid_color(theme: &Theme) -> Color {
    theme_color(
        None,
        is_dark_theme(theme),
        (0x8a, 0x97, 0xa8),
        Color::from_srgb_u8(0x8c, 0x94, 0x9e),
    )
}

pub(super) fn push_label(
    ax: &mut AxesSpec,
    text: String,
    pos: [f64; 2],
    color: Color,
    font_size: f64,
    (align, valign): (TextAlign, TextVAlign),
    weight: FontWeight,
) {
    if !pos[0].is_finite() || !pos[1].is_finite() || text.is_empty() {
        return;
    }
    let mut ann = make_annotation(text, pos, color, font_size, align, valign);
    ann.font_weight = weight;
    ax.annotations.push(ann);
}

fn is_multiple_of(angle_deg: f64, step: f64) -> bool {
    step.is_finite() && step > 0.0 && (angle_deg - (angle_deg / step).round() * step).abs() < 1e-6
}

// ============================================================================
// Public AxesSpec emitters
// ============================================================================

/// Configure `ax` as a lower-hemisphere Wulff or Schmidt stereonet and emit the
/// unit-circle primitive, N/E/S/W cardinal ticks and labels, great-circle meridians,
/// and small-circle parallels natively into [`AxesSpec`].
pub fn apply_stereonet_grid(ax: &mut AxesSpec, cfg: &StereonetConfig, theme: &Theme) {
    let pad = if cfg.show_cardinals || cfg.show_azimuth_ticks {
        1.20
    } else {
        1.06
    };
    configure_hidden_cartesian_axes(ax, (-pad, pad), (-pad, pad));

    let prim_col = cfg
        .primitive_color
        .unwrap_or_else(|| theme_primitive_color(theme));
    let grid_col = cfg.grid_color.unwrap_or_else(|| theme_grid_color(theme));
    let prim_lw = positive_or(cfg.primitive_linewidth, 1.35);
    let grid_lw = positive_or(cfg.grid_linewidth, 0.45);
    let minor_alpha = sanitize_alpha(cfg.grid_alpha, 0.34);
    let major_alpha = sanitize_alpha(cfg.major_grid_alpha, 0.56);
    let n_pts = cfg.n_pts.clamp(16, 1024);
    let spacing = positive_or(cfg.grid_spacing_deg, 10.0).clamp(1.0, 90.0);
    let major_step = cfg.major_spacing_deg.filter(|&s| s.is_finite() && s > 0.0);

    // Optional filled background disk inside the primitive circle.
    if let Some(bg) = cfg.facecolor {
        ax.patches.push(PatchSpec::Circle {
            cx: 0.0,
            cy: 0.0,
            radius: 1.0,
            facecolor: bg,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: sanitize_alpha(bg.a, 1.0),
            hatch: HatchPattern::None,
            zorder: None,
        });
    }

    if cfg.show_grid {
        // Great-circle meridians (dipping East at strike 0 and dipping West at strike 180).
        let mut deg = spacing;
        while deg < 90.0 - 1e-6 {
            let major = major_step.is_some_and(|m| is_multiple_of(deg, m));
            let stroke = StrokeSpec::solid(
                grid_col,
                if major { grid_lw * 1.35 } else { grid_lw },
                if major { major_alpha } else { minor_alpha },
                if major { cfg.zorder + 1 } else { cfg.zorder },
            );

            push_points_line(
                ax,
                &project_strike_dip_plane(0.0, deg, cfg.kind, n_pts),
                None,
                stroke,
            );
            push_points_line(
                ax,
                &project_strike_dip_plane(180.0, deg, cfg.kind, n_pts),
                None,
                stroke,
            );

            // Small-circle parallels around the N-S axis (returns both North and South arcs).
            for arc in small_circle(0.0, 0.0, deg, cfg.kind, n_pts) {
                push_points_line(ax, &arc, None, stroke);
            }

            deg += spacing;
        }

        // Central N-S meridian (strike 0, dip 90) and E-W equator (strike 90, dip 90).
        let axis_stroke = StrokeSpec::solid(grid_col, grid_lw * 1.45, major_alpha, cfg.zorder + 1);
        for seg in [[[0.0, 1.0], [0.0, -1.0]], [[-1.0, 0.0], [1.0, 0.0]]] {
            push_points_line(ax, &seg, None, axis_stroke);
        }
    } else {
        // Minimal center cross so vertical (plunge = 90 deg) remains visually anchored.
        let r = 0.032;
        let cross_stroke =
            StrokeSpec::solid(prim_col, (prim_lw * 0.65).max(0.5), 0.75, cfg.zorder + 2);
        for seg in [[[-r, 0.0], [r, 0.0]], [[0.0, -r], [0.0, r]]] {
            push_points_line(ax, &seg, None, cross_stroke);
        }
    }

    // Primitive unit circle border emitted as a dense closed polyline so all 6 backends match.
    let (prim_x, prim_y) = sample_circle(0.0, 0.0, 1.0, 180);
    push_line(
        ax,
        prim_x,
        prim_y,
        None,
        StrokeSpec::solid(prim_col, prim_lw, 1.0, cfg.zorder + 4),
    );

    // N / E / S / W cardinal ticks and labels.
    let base_cardinal_fs = positive_or(cfg.cardinal_fontsize, 10.0);
    if cfg.show_cardinals {
        let (tick_outer, label_r) = (1.045, 1.085);
        let tick_stroke =
            StrokeSpec::solid(prim_col, (prim_lw * 0.85).max(0.75), 1.0, cfg.zorder + 4);
        let cardinals = [
            ("N", 0.0, 1.0, (TextAlign::Center, TextVAlign::Bottom)),
            ("E", 1.0, 0.0, (TextAlign::Left, TextVAlign::Center)),
            ("S", 0.0, -1.0, (TextAlign::Center, TextVAlign::Top)),
            ("W", -1.0, 0.0, (TextAlign::Right, TextVAlign::Center)),
        ];
        for (name, dx, dy, align) in cardinals {
            push_points_line(
                ax,
                &[[dx, dy], [dx * tick_outer, dy * tick_outer]],
                None,
                tick_stroke,
            );
            push_label(
                ax,
                name.to_string(),
                [dx * label_r, dy * label_r],
                prim_col,
                base_cardinal_fs,
                align,
                FontWeight::Bold,
            );
        }
    }

    // Optional perimeter azimuth degree ticks.
    if cfg.show_azimuth_ticks {
        let step = positive_or(cfg.azimuth_tick_spacing_deg, 30.0).clamp(5.0, 90.0);
        let tick_stroke =
            StrokeSpec::solid(prim_col, (prim_lw * 0.65).max(0.6), 0.85, cfg.zorder + 4);
        let (tick_outer, label_r) = (1.032, 1.075);
        let font_size = (base_cardinal_fs * 0.78).clamp(6.0, 11.0);
        let mut az = 0.0;
        while az < 360.0 - 1e-6 {
            if !(cfg.show_cardinals && is_multiple_of(az, 90.0)) {
                let (dx, dy) = az.to_radians().sin_cos();
                push_points_line(
                    ax,
                    &[[dx, dy], [dx * tick_outer, dy * tick_outer]],
                    None,
                    tick_stroke,
                );
                let num = fmt_compact_num(az, 2);
                if !num.is_empty() {
                    push_label(
                        ax,
                        format!("{num}\u{00b0}"),
                        [dx * label_r, dy * label_r],
                        prim_col,
                        font_size,
                        outward_align(dx, dy, 0.25),
                        FontWeight::Normal,
                    );
                }
            }
            az += step;
        }
    }
}

/// Project and emit lower-hemisphere great-circle traces for planar features
/// `(strikes_deg[i], dips_deg[i])` into `ax`.
///
/// Non-finite entries are skipped gracefully. When `cfg.show_poles` is enabled,
/// the corresponding normal poles are also emitted as scatter markers.
pub fn apply_stereonet_planes(
    ax: &mut AxesSpec,
    strikes_deg: &[f64],
    dips_deg: &[f64],
    cfg: &StereonetPlanesConfig,
    theme: &Theme,
) {
    let n = strikes_deg.len().min(dips_deg.len());
    if n == 0 {
        return;
    }
    let n_pts = cfg.n_pts.clamp(2, 2048);
    let lw = positive_or(cfg.linewidth, 1.35);
    let alpha = sanitize_alpha(cfg.alpha, 0.92);

    let base_cycle_idx = next_data_cycle_index(ax);
    let uniform_col = cfg
        .color
        .unwrap_or_else(|| resolve_cycle_color(ax, theme, base_cycle_idx));
    let per_plane_cycle = cfg.cycle_colors && cfg.color.is_none();
    let pole_ms = positive_or(cfg.pole_markersize, 30.0);
    let pole_style_base = ScatterStyle {
        color: uniform_col,
        marker: cfg.pole_marker,
        edgecolor: Some(theme_primitive_color(theme)),
        edgewidth: 0.6,
        alpha,
        zorder: cfg.zorder + 2,
    };

    let mut legend_emitted = false;
    let mut valid_idx = 0usize;
    let mut pole_x = Vec::new();
    let mut pole_y = Vec::new();

    for i in 0..n {
        let (strike, dip) = (strikes_deg[i], dips_deg[i]);
        if !strike.is_finite() || !dip.is_finite() {
            continue;
        }
        let trace = project_strike_dip_plane(strike, dip, cfg.kind, n_pts);
        if trace.len() < 2 {
            continue;
        }
        let col = if per_plane_cycle {
            resolve_cycle_color(ax, theme, base_cycle_idx + valid_idx)
        } else {
            uniform_col
        };
        valid_idx += 1;
        let label = (!legend_emitted)
            .then(|| {
                legend_emitted = true;
                cfg.label.clone()
            })
            .flatten();
        push_points_line(
            ax,
            &trace,
            label,
            StrokeSpec::new(col, lw, cfg.linestyle, alpha, cfg.zorder),
        );

        if cfg.show_poles {
            let (ptrend, pplunge) = pole_to_plane(strike, dip);
            let [px, py] = project_plunge_trend(ptrend, pplunge, cfg.kind);
            if px.is_finite() && py.is_finite() {
                if per_plane_cycle {
                    let mut st = pole_style_base;
                    st.color = col;
                    push_scatter(ax, vec![px], vec![py], vec![pole_ms], None, st);
                } else {
                    pole_x.push(px);
                    pole_y.push(py);
                }
            }
        }
    }

    if cfg.show_poles && !per_plane_cycle && !pole_x.is_empty() {
        let count = pole_x.len();
        push_scatter(
            ax,
            pole_x,
            pole_y,
            vec![pole_ms; count],
            None,
            pole_style_base,
        );
    }
}
