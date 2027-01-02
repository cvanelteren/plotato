use std::f64::consts::{PI, TAU};

use crate::sci_proj::{
    ScatterStyle, StrokeSpec, configure_hidden_cartesian_axes, fmt_compact_num, non_neg_or,
    positive_or, push_annotation, push_line, push_points_line, push_scatter, sample_circle,
    sanitize_alpha, theme_color,
};
use crate::spec::{AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, HatchPattern, LineStyle, TextAlign, TextVAlign, Theme};

use super::geometry::{
    c_norm, c_norm2, geodesic_points, horocycle_points, hyperbolic_tiling_edges_rotated,
    is_finite_point, mobius_translate, sanitize_closed_disk_point,
};
use super::{PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig};

// ===========================================================================
// Internal Scene Emission Helpers
// ===========================================================================

pub(super) fn maybe_translate(p: [f64; 2], origin: Option<[f64; 2]>) -> Option<[f64; 2]> {
    let p = sanitize_closed_disk_point(p)?;
    match origin {
        Some(orig) => {
            let shifted = mobius_translate(p, orig);
            if !is_finite_point(shifted) {
                return None;
            }
            let r = c_norm(shifted);
            if !r.is_finite() {
                return None;
            }
            // Mobius translation is a closed-disk automorphism; clamp any floating-point
            // rounding overshoot radially back onto the unit circle rather than dropping p.
            if r > 1.0 {
                Some([shifted[0] / r, shifted[1] / r])
            } else {
                Some(shifted)
            }
        }
        None => Some(p),
    }
}

/// Analytically map a horocycle `(angle_rad, radius)` under Mobius translation `T_origin`
/// into its exact image horocycle `(angle_rad', radius')` so sampling in the image disk
/// stays perfectly uniform even when `origin` approaches the ideal tangency point.
fn transform_horocycle(angle_rad: f64, radius: f64, origin: [f64; 2]) -> Option<(f64, f64)> {
    if !angle_rad.is_finite() || !radius.is_finite() || radius <= 0.0 || radius >= 1.0 {
        return None;
    }
    let (s, c) = angle_rad.sin_cos();
    let q = [c, s];
    let p = [(1.0 - 2.0 * radius) * c, (1.0 - 2.0 * radius) * s];

    let q_img_raw = mobius_translate(q, origin);
    let q_norm = c_norm(q_img_raw);
    if !is_finite_point(q_img_raw) || !q_norm.is_finite() || q_norm <= 0.0 {
        return None;
    }
    let q_img = [q_img_raw[0] / q_norm, q_img_raw[1] / q_norm];
    let p_img = maybe_translate(p, Some(origin))?;

    let diff2 = (q_img[0] - p_img[0]).powi(2) + (q_img[1] - p_img[1]).powi(2);
    let denom = 2.0 * (1.0 - (p_img[0] * q_img[0] + p_img[1] * q_img[1]));
    if !diff2.is_finite() || !denom.is_finite() || denom <= 0.0 {
        return None;
    }
    let r_img = diff2 / denom;
    if !r_img.is_finite() || r_img <= 0.0 || r_img >= 1.0 {
        return None;
    }
    let angle_img = q_img[1].atan2(q_img[0]);
    Some((angle_img, r_img))
}

// ===========================================================================
// Public AxesSpec Scene Emission Functions
// ===========================================================================

/// Configure `ax` as a Poincare disk projection and emit its reference geometry:
/// - Equal aspect ratio (`aspect = Some(1.0)`) and symmetric bounds around `[-1, 1]^2`.
/// - Hidden Cartesian spines, ticks, tick labels, and rectangular gridlines.
/// - Optional disk interior fill (`PatchSpec::Circle`), regular `{p, q}` hyperbolic
///   tiling, radial geodesic rays, concentric hyperbolic distance rings at
///   `r = tanh(d / 2)` with optional distance annotations, optional horocycles,
///   and the outer unit boundary circle.
pub fn apply_poincare_grid(ax: &mut AxesSpec, cfg: &PoincareConfig, theme: &Theme) {
    let bound = 1.0 + non_neg_or(cfg.pad, 0.08);
    let n_circle = cfg.n_circle_pts.max(24);
    let dark = is_dark_theme(theme);

    configure_hidden_cartesian_axes(ax, (-bound, bound), (-bound, bound));

    let boundary_col = theme_color(
        cfg.boundary_color,
        dark,
        (0xd0, 0xd7, 0xde),
        theme.axes_edgecolor,
    );
    let boundary_lw = positive_or(cfg.boundary_linewidth, 1.4);
    let grid_col = theme_color(cfg.grid_color, dark, (0x8b, 0x94, 0x9e), theme.grid_color);
    let grid_lw = positive_or(cfg.grid_linewidth, 0.65);
    let grid_alpha = sanitize_alpha(cfg.grid_alpha, 0.45);
    let label_col = theme_color(
        None,
        dark,
        (0x9b, 0xa7, 0xb4),
        Color::from_srgb_u8(0x5b, 0x64, 0x70),
    );

    // Optional interior fill circle
    if let Some(facecolor) = cfg.disk_facecolor {
        ax.patches.push(PatchSpec::Circle {
            cx: 0.0,
            cy: 0.0,
            radius: 1.0,
            facecolor,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: sanitize_alpha(cfg.disk_face_alpha, 1.0),
            hatch: HatchPattern::None,
            zorder: None,
        });
    }

    // Optional regular {p, q} hyperbolic tiling
    if let Some(ref tiling) = cfg.tiling {
        let tile_edges =
            hyperbolic_tiling_edges_rotated(tiling.p, tiling.q, tiling.depth, tiling.rotation_rad);
        let tile_stroke = StrokeSpec::solid(
            tiling.color.unwrap_or(grid_col),
            positive_or(tiling.linewidth, 0.65),
            sanitize_alpha(tiling.alpha, 0.45),
            2,
        );
        for (u, v) in tile_edges {
            if let (Some(u_t), Some(v_t)) = (
                maybe_translate(u, cfg.origin),
                maybe_translate(v, cfg.origin),
            ) {
                push_points_line(ax, &geodesic_points(u_t, v_t, 28), None, tile_stroke);
            }
        }
    }

    // Radial geodesic rays from the origin to the ideal boundary
    let ray_stroke = StrokeSpec::new(grid_col, grid_lw, cfg.grid_linestyle, grid_alpha * 0.85, 3);
    for k in 0..cfg.n_radial_rays {
        let (s, c) = (TAU * (k as f64 / cfg.n_radial_rays as f64)).sin_cos();
        push_line(ax, vec![0.0, c], vec![0.0, s], None, ray_stroke);
    }

    // Concentric hyperbolic distance rings: r = tanh(d / 2)
    let label_angle = if cfg.ring_label_angle_deg.is_finite() {
        cfg.ring_label_angle_deg.to_radians()
    } else {
        PI / 4.0
    };
    let (label_sin, label_cos) = label_angle.sin_cos();
    let ring_stroke = StrokeSpec::new(grid_col, grid_lw, cfg.grid_linestyle, grid_alpha, 4);

    for &d in &cfg.distance_rings {
        if !d.is_finite() || d <= 0.0 {
            continue;
        }
        let r = (0.5 * d).tanh();
        if !r.is_finite() || r <= 0.0 || r >= 1.0 {
            continue;
        }
        let (xs, ys) = sample_circle(0.0, 0.0, r, n_circle);
        push_line(ax, xs, ys, None, ring_stroke);
        if cfg.show_ring_labels {
            let num = fmt_compact_num(d, 3);
            if !num.is_empty() {
                let rad_lbl = (r + 0.025).min(0.97);
                let align = if label_cos > 0.25 {
                    TextAlign::Left
                } else if label_cos < -0.25 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                push_annotation(
                    ax,
                    format!("d = {num}"),
                    [rad_lbl * label_cos, rad_lbl * label_sin],
                    label_col,
                    7.2,
                    align,
                    TextVAlign::default(),
                );
            }
        }
    }

    // Optional horocycles
    if !cfg.horocycles.is_empty() {
        let horo_col = cfg
            .horocycle_color
            .unwrap_or_else(|| ax.config.cycle.as_ref().unwrap_or(&theme.cycle).color_at(0));
        let horo_stroke = StrokeSpec::new(
            horo_col,
            positive_or(cfg.horocycle_linewidth, 0.85),
            LineStyle::DashDot,
            sanitize_alpha(cfg.horocycle_alpha, 0.72),
            5,
        );

        for hc in &cfg.horocycles {
            let Some((angle, radius)) = (match cfg.origin {
                Some(orig) => transform_horocycle(hc.angle_rad, hc.radius, orig),
                None => Some((hc.angle_rad, hc.radius)),
            }) else {
                continue;
            };
            let pts = horocycle_points(angle, radius, n_circle);
            if pts.len() >= 3 {
                push_points_line(ax, &pts, None, horo_stroke);
            }
        }
    }

    // Unit disk boundary circle (ideal boundary |z| = 1)
    let (bx, by) = sample_circle(0.0, 0.0, 1.0, n_circle);
    push_line(
        ax,
        bx,
        by,
        None,
        StrokeSpec::solid(boundary_col, boundary_lw, 0.96, 8),
    );
}

/// Emit hyperbolic geodesic arcs for `edges` into `ax`.
///
/// Each edge `(u, v)` is optionally re-centered by `cfg.origin`, sampled with
/// [`geodesic_points`], and emitted as a [`SeriesSpec::Line`]. Edges containing
/// non-finite coordinates or points strictly outside the closed unit disk are
/// skipped gracefully without panicking.
pub fn apply_poincare_geodesics(
    ax: &mut AxesSpec,
    edges: &[([f64; 2], [f64; 2])],
    cfg: &PoincareGeodesicConfig,
    theme: &Theme,
) {
    if edges.is_empty() {
        return;
    }
    let default_col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let lw = positive_or(cfg.linewidth, 1.2);
    let n_pts = cfg.n_pts.max(2);
    let alpha = sanitize_alpha(cfg.alpha, 0.88);
    let mut attached_legend = false;

    for (idx, &(u, v)) in edges.iter().enumerate() {
        let (Some(u_t), Some(v_t)) = (
            maybe_translate(u, cfg.origin),
            maybe_translate(v, cfg.origin),
        ) else {
            continue;
        };
        let pts = geodesic_points(u_t, v_t, n_pts);
        if pts.len() < 2 {
            continue;
        }
        let col = match cfg.colors.as_deref() {
            Some(palette) if !palette.is_empty() => palette[idx % palette.len()],
            _ => default_col,
        };
        let label = (!attached_legend)
            .then(|| {
                attached_legend = true;
                cfg.label.clone()
            })
            .flatten();
        push_points_line(
            ax,
            &pts,
            label,
            StrokeSpec::new(col, lw, cfg.linestyle, alpha, cfg.zorder),
        );
    }
}

/// Emit hyperbolic nodes and optional text labels into `ax`.
///
/// Nodes are optionally re-centered via `cfg.origin`, sized uniformly or by
/// the squared Poincare conformal factor `(1 - |z|^2)^2`, and emitted as
/// [`SeriesSpec::Scatter`] plus [`AnnotationSpec`] labels. Invalid (non-finite
/// or out-of-disk) nodes are skipped gracefully without panicking.
pub fn apply_poincare_nodes(
    ax: &mut AxesSpec,
    nodes: &[[f64; 2]],
    labels: &[String],
    cfg: &PoincareNodesConfig,
    theme: &Theme,
) {
    if nodes.is_empty() {
        return;
    }

    let base_col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let edge_col = cfg
        .edgecolor
        .or(ax.config.facecolor)
        .unwrap_or(theme.axes_facecolor);
    let ew = non_neg_or(cfg.edgewidth, 0.8);
    let base_size = positive_or(cfg.marker_size, 42.0);
    let min_size = positive_or(cfg.min_marker_size, 6.0).min(base_size);
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let label_col = theme_color(
        cfg.label_color,
        is_dark_theme(theme),
        (0xe6, 0xed, 0xf3),
        theme.label_color,
    );
    let font_size = positive_or(cfg.label_fontsize, 8.0);
    let offset = non_neg_or(cfg.label_offset, 0.045);

    let mut valid_indices = Vec::with_capacity(nodes.len());
    let mut xs = Vec::with_capacity(nodes.len());
    let mut ys = Vec::with_capacity(nodes.len());
    let mut sizes = Vec::with_capacity(nodes.len());

    for (idx, &pt) in nodes.iter().enumerate() {
        let Some(p) = maybe_translate(pt, cfg.origin) else {
            continue;
        };
        let node_base_size = cfg
            .marker_sizes
            .as_deref()
            .and_then(|v| v.get(idx).copied())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(base_size);
        let size = if cfg.scale_by_conformal_factor {
            let cf = (1.0 - c_norm2(p).min(1.0)).max(0.0);
            (node_base_size * cf * cf).max(min_size.min(node_base_size))
        } else {
            node_base_size
        };
        valid_indices.push(idx);
        xs.push(p[0]);
        ys.push(p[1]);
        sizes.push(size);
    }

    if xs.is_empty() {
        return;
    }

    let base_style = ScatterStyle {
        color: base_col,
        marker: cfg.marker,
        edgecolor: Some(edge_col),
        edgewidth: ew,
        alpha,
        zorder: cfg.zorder,
    };

    match cfg.colors.as_deref() {
        Some(palette) if palette.len() > 1 => {
            let mut attached_legend = false;
            for (k, &orig_idx) in valid_indices.iter().enumerate() {
                let legend = (!attached_legend)
                    .then(|| {
                        attached_legend = true;
                        cfg.label.clone()
                    })
                    .flatten();
                let mut style = base_style;
                style.color = palette[orig_idx % palette.len()];
                push_scatter(ax, vec![xs[k]], vec![ys[k]], vec![sizes[k]], legend, style);
            }
        }
        other => {
            let mut style = base_style;
            if let Some([single]) = other {
                style.color = *single;
            }
            push_scatter(ax, xs.clone(), ys.clone(), sizes, cfg.label.clone(), style);
        }
    }

    if cfg.show_labels && !labels.is_empty() {
        for (k, &orig_idx) in valid_indices.iter().enumerate() {
            let Some(trimmed) = labels
                .get(orig_idx)
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let (x, y) = (xs[k], ys[k]);
            let r = x.hypot(y);
            let (lx, ly, align) = if r < 1e-6 {
                (x, y + offset, TextAlign::Center)
            } else {
                let (ux, uy) = (x / r, y / r);
                let align = if ux > 0.35 {
                    TextAlign::Left
                } else if ux < -0.35 {
                    TextAlign::Right
                } else {
                    TextAlign::Center
                };
                (x + offset * ux, y + offset * uy, align)
            };
            push_annotation(
                ax,
                trimmed.to_string(),
                [lx, ly],
                label_col,
                font_size,
                align,
                TextVAlign::default(),
            );
        }
    }
}
