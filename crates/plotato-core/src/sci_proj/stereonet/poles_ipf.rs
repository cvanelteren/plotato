use std::f64::consts::PI;

use crate::sci_proj::{
    ScatterStyle, StrokeSpec, configure_hidden_cartesian_axes, non_neg_or, positive_or,
    push_points_line, push_scatter, sanitize_alpha,
};
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign, Theme};

use super::grid_planes::{
    next_data_cycle_index, push_label, resolve_cycle_color, theme_grid_color, theme_primitive_color,
};
use super::projection::project_lower_hemisphere_unit;
use super::{
    IpfTriangleConfig, StereonetPlanesConfig, StereonetPolesConfig, ipf_cubic_color,
    ipf_triangle_boundary, pole_to_plane, project_ipf_direction, project_plunge_trend,
    small_circle,
};

/// Project and emit lower-hemisphere pole or lineation markers `(trends_deg[i], plunges_deg[i])`
/// into `ax`.
///
/// Non-finite entries are skipped gracefully (keeping `c_values` and `point_labels` aligned
/// with valid points).
pub fn apply_stereonet_poles(
    ax: &mut AxesSpec,
    trends_deg: &[f64],
    plunges_deg: &[f64],
    cfg: &StereonetPolesConfig,
    theme: &Theme,
) {
    let n = trends_deg.len().min(plunges_deg.len());
    if n == 0 {
        return;
    }
    let col = cfg
        .color
        .unwrap_or_else(|| resolve_cycle_color(ax, theme, next_data_cycle_index(ax)));
    let ms = positive_or(cfg.markersize, 36.0);
    let ew = non_neg_or(cfg.edgewidth, 0.75);
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let font_size = positive_or(cfg.label_fontsize, 8.0);

    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    let mut filtered_c = cfg.c_values.as_ref().map(|_| Vec::with_capacity(n));
    let mut label_items: Vec<(f64, f64, String)> = Vec::new();

    for i in 0..n {
        let [px, py] = project_plunge_trend(trends_deg[i], plunges_deg[i], cfg.kind);
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        xs.push(px);
        ys.push(py);
        if let (Some(src), Some(dst)) = (cfg.c_values.as_ref(), filtered_c.as_mut()) {
            dst.push(src.get(i).copied().unwrap_or(f64::NAN));
        }
        if let Some(lbl) = cfg
            .point_labels
            .as_ref()
            .and_then(|v| v.get(i))
            .filter(|s| !s.trim().is_empty())
        {
            label_items.push((px, py, lbl.clone()));
        }
    }

    if xs.is_empty() {
        return;
    }

    let c_vals = filtered_c.filter(|v| v.len() == xs.len() && v.iter().any(|c| c.is_finite()));
    let count = xs.len();
    ax.series.push(SeriesSpec::Scatter {
        x: xs,
        y: ys,
        sizes: vec![ms; count],
        color: col,
        c_values: c_vals,
        colormap: cfg.colormap.clone(),
        vmin: cfg.vmin.filter(|v| v.is_finite()),
        vmax: cfg.vmax.filter(|v| v.is_finite()),
        marker: cfg.marker,
        edgecolor: cfg.edgecolor,
        edgewidth: ew,
        alpha,
        label: cfg.label.clone(),
        zorder: cfg.zorder,
        source_len: None,
        source_indices: None,
    });

    let txt_col = theme_primitive_color(theme);
    for (px, py, text) in label_items {
        push_label(
            ax,
            text,
            [px + 0.035, py + 0.035],
            txt_col,
            font_size,
            (TextAlign::Left, TextVAlign::Bottom),
            FontWeight::Normal,
        );
    }
}

/// Convenience helper: compute normal poles from right-hand-rule `(strikes_deg, dips_deg)`
/// via [`pole_to_plane`] and emit them with [`apply_stereonet_poles`].
pub fn apply_stereonet_plane_poles(
    ax: &mut AxesSpec,
    strikes_deg: &[f64],
    dips_deg: &[f64],
    cfg: &StereonetPolesConfig,
    theme: &Theme,
) {
    let n = strikes_deg.len().min(dips_deg.len());
    if n == 0 {
        return;
    }
    let (trends, plunges): (Vec<f64>, Vec<f64>) = (0..n)
        .map(|i| pole_to_plane(strikes_deg[i], dips_deg[i]))
        .unzip();
    apply_stereonet_poles(ax, &trends, &plunges, cfg, theme);
}

/// Project and emit a conical small circle around `(trend_deg, plunge_deg)` with
/// angular radius `half_angle_deg` into `ax`.
pub fn apply_stereonet_small_circle(
    ax: &mut AxesSpec,
    trend_deg: f64,
    plunge_deg: f64,
    half_angle_deg: f64,
    cfg: &StereonetPlanesConfig,
    theme: &Theme,
) {
    let n_pts = cfg.n_pts.clamp(2, 2048);
    let stroke = StrokeSpec::new(
        cfg.color
            .unwrap_or_else(|| resolve_cycle_color(ax, theme, next_data_cycle_index(ax))),
        positive_or(cfg.linewidth, 1.25),
        cfg.linestyle,
        sanitize_alpha(cfg.alpha, 0.92),
        cfg.zorder,
    );

    let segs = small_circle(trend_deg, plunge_deg, half_angle_deg, cfg.kind, n_pts);
    for (idx, seg) in segs.iter().enumerate() {
        let label = (idx == 0).then(|| cfg.label.clone()).flatten();
        push_points_line(ax, seg, label, stroke);
    }
}

/// Configure `ax` as a cubic `[001]-[101]-[111]` inverse pole figure (IPF) triangle,
/// emit the fundamental-sector frame, optional crystallographic grid and vertex labels,
/// and plot the symmetry-reduced projections of `directions`.
pub fn apply_ipf_triangle(
    ax: &mut AxesSpec,
    directions: &[[f64; 3]],
    cfg: &IpfTriangleConfig,
    theme: &Theme,
) {
    let p001 = project_ipf_direction([0.0, 0.0, 1.0], cfg.kind);
    let p101 = project_ipf_direction([1.0, 0.0, 1.0], cfg.kind);
    let p111 = project_ipf_direction([1.0, 1.0, 1.0], cfg.kind);

    let x_max = p101[0].max(p111[0]).max(0.2);
    let y_max = p111[1].max(0.2);
    let (pad_l, pad_r, pad_b, pad_t) = if cfg.show_vertex_labels {
        (0.16 * x_max, 0.22 * x_max, 0.18 * y_max, 0.18 * y_max)
    } else {
        (0.06 * x_max, 0.06 * x_max, 0.06 * y_max, 0.06 * y_max)
    };
    configure_hidden_cartesian_axes(ax, (-pad_l, x_max + pad_r), (-pad_b, y_max + pad_t));

    let edge_col = cfg
        .edge_color
        .unwrap_or_else(|| theme_primitive_color(theme));
    let grid_col = cfg.grid_color.unwrap_or_else(|| theme_grid_color(theme));
    let edge_lw = positive_or(cfg.edge_linewidth, 1.35);
    let grid_alpha = sanitize_alpha(cfg.grid_alpha, 0.34);
    let boundary = ipf_triangle_boundary(cfg.kind, cfg.n_arc_pts.clamp(12, 1024));

    // Optional filled background polygon for the fundamental triangle.
    if let Some(bg) = cfg.facecolor {
        ax.patches.push(PatchSpec::Polygon {
            points: boundary.clone(),
            facecolor: bg,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: sanitize_alpha(bg.a, 1.0),
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    // Optional interior polar (angle from [001]) and azimuthal gridlines clipped to the triangle.
    if cfg.show_grid {
        let step_deg = positive_or(cfg.grid_spacing_deg, 15.0).clamp(2.0, 45.0);
        let grid_stroke = StrokeSpec::new(
            grid_col,
            (edge_lw * 0.42).max(0.45),
            LineStyle::Dashed,
            grid_alpha,
            cfg.zorder,
        );
        let max_polar_rad = (2.0_f64).sqrt().atan(); // atan(sqrt(2)) ~ 54.7356 deg ([111])
        let steps = 40usize;

        // Constant-azimuth meridians from [001] out to the x = z boundary (tan(theta) = 1 / cos(alpha)).
        let mut az_deg = step_deg;
        while az_deg < 45.0 - 1e-6 {
            let (sin_a, cos_a) = az_deg.to_radians().sin_cos();
            let th_max = (1.0 / cos_a).atan();
            let pts: Vec<[f64; 2]> = (0..steps)
                .map(|i| {
                    let (sin_t, cos_t) = (th_max * (i as f64) / ((steps - 1) as f64)).sin_cos();
                    project_lower_hemisphere_unit([sin_t * cos_a, sin_t * sin_a, cos_t], cfg.kind)
                })
                .collect();
            push_points_line(ax, &pts, None, grid_stroke);
            az_deg += step_deg;
        }

        // Constant-polar-angle parallels clipped to [alpha_min(theta), 45 deg].
        let mut pol_deg = step_deg;
        while pol_deg.to_radians() < max_polar_rad - 1e-6 {
            let (sin_t, cos_t) = pol_deg.to_radians().sin_cos();
            let cot_t = cos_t / sin_t;
            let az_min = if cot_t >= 1.0 {
                0.0
            } else {
                cot_t.clamp(-1.0, 1.0).acos()
            };
            let az_max = PI / 4.0;
            if az_max - az_min > 1e-6 {
                let pts: Vec<[f64; 2]> = (0..steps)
                    .map(|i| {
                        let az = az_min + (az_max - az_min) * (i as f64) / ((steps - 1) as f64);
                        let (sin_a, cos_a) = az.sin_cos();
                        project_lower_hemisphere_unit(
                            [sin_t * cos_a, sin_t * sin_a, cos_t],
                            cfg.kind,
                        )
                    })
                    .collect();
                push_points_line(ax, &pts, None, grid_stroke);
            }
            pol_deg += step_deg;
        }
    }

    // Outer [001]-[101]-[111] border.
    push_points_line(
        ax,
        &boundary,
        None,
        StrokeSpec::solid(edge_col, edge_lw, 1.0, cfg.zorder + 2),
    );

    // Vertex labels.
    if cfg.show_vertex_labels {
        let fs = positive_or(cfg.vertex_fontsize, 10.0);
        let verts = [
            (
                &cfg.label_001,
                [p001[0] - 0.025 * x_max, p001[1] - 0.045 * y_max],
                (TextAlign::Right, TextVAlign::Top),
            ),
            (
                &cfg.label_101,
                [p101[0] + 0.025 * x_max, p101[1] - 0.045 * y_max],
                (TextAlign::Left, TextVAlign::Top),
            ),
            (
                &cfg.label_111,
                [p111[0] + 0.025 * x_max, p111[1] + 0.040 * y_max],
                (TextAlign::Left, TextVAlign::Bottom),
            ),
        ];
        for (text, pos, align) in verts {
            push_label(ax, text.clone(), pos, edge_col, fs, align, FontWeight::Bold);
        }
    }

    // Projected crystal direction markers.
    if directions.is_empty() {
        return;
    }
    let ms = positive_or(cfg.markersize, 38.0);
    let ew = non_neg_or(cfg.edgewidth, 0.75);
    let alpha = sanitize_alpha(cfg.alpha, 0.95);
    let lbl_fs = positive_or(cfg.label_fontsize, 8.0);
    let marker_edge = cfg.edgecolor.or(Some(edge_col));

    let mut projected: Vec<([f64; 2], Color, Option<String>)> =
        Vec::with_capacity(directions.len());
    for (i, &dir) in directions.iter().enumerate() {
        let [px, py] = project_ipf_direction(dir, cfg.kind);
        if !px.is_finite() || !py.is_finite() {
            continue;
        }
        let col = if let Some(c) = cfg.color {
            c
        } else if cfg.color_by_ipf {
            ipf_cubic_color(dir)
        } else {
            resolve_cycle_color(ax, theme, 0)
        };
        let dlabel = cfg
            .direction_labels
            .as_ref()
            .and_then(|v| v.get(i))
            .filter(|s| !s.trim().is_empty())
            .cloned();
        projected.push(([px, py], col, dlabel));
    }

    if projected.is_empty() {
        return;
    }

    let base_style = ScatterStyle {
        color: projected[0].1,
        marker: cfg.marker,
        edgecolor: marker_edge,
        edgewidth: ew,
        alpha,
        zorder: cfg.zorder + 4,
    };

    if cfg.color.is_none() && cfg.color_by_ipf {
        for (idx, &([px, py], col, _)) in projected.iter().enumerate() {
            let mut st = base_style;
            st.color = col;
            let label = (idx == 0).then(|| cfg.label.clone()).flatten();
            push_scatter(ax, vec![px], vec![py], vec![ms], label, st);
        }
    } else {
        let xs: Vec<f64> = projected.iter().map(|p| p.0[0]).collect();
        let ys: Vec<f64> = projected.iter().map(|p| p.0[1]).collect();
        let count = xs.len();
        push_scatter(ax, xs, ys, vec![ms; count], cfg.label.clone(), base_style);
    }

    for ([px, py], _, maybe_lbl) in projected {
        if let Some(text) = maybe_lbl {
            push_label(
                ax,
                text,
                [px + 0.025 * x_max, py + 0.025 * y_max],
                edge_col,
                lbl_fs,
                (TextAlign::Left, TextVAlign::Bottom),
                FontWeight::Normal,
            );
        }
    }
}
