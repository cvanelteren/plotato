use super::super::{
    StrokeSpec, configure_hidden_cartesian_axes, outward_align, positive_or, push_annotation,
    push_line, push_marked_line, sanitize_alpha, theme_color,
};
use super::geometry::*;
use crate::CoreError;
use crate::spec::{AxesSpec, SeriesSpec};
use plotato_style::{LineStyle, MarkerShape, Theme};

/// Configure `ax` as a 4-component quaternary tetrahedral diagram and emit its interior face
/// gridlines, depth-classified dashed back edges, solid front edges, and vertex labels natively
/// into [`AxesSpec`].
pub fn apply_quaternary_frame(ax: &mut AxesSpec, cfg: &QuaternaryConfig, theme: &Theme) {
    let (azim, elev) = sanitize_camera(cfg.azim_deg, cfg.elev_deg);
    let dark = is_dark_axes(ax, theme);

    let edge_col = theme_color(
        cfg.edge_color,
        dark,
        (0xc8, 0xb8, 0xaa),
        theme.axes_edgecolor,
    );
    let grid_col = theme_color(cfg.grid_color, dark, (0x8f, 0x7b, 0x70), theme.grid_color);
    let label_col = cfg.label_color.unwrap_or(theme.label_color);

    let front_lw = positive_or(cfg.front_edge_width, 1.25);
    let back_lw = positive_or(cfg.back_edge_width, 0.95);
    let grid_lw = positive_or(cfg.grid_width, 0.55);
    let label_fs = positive_or(cfg.label_fontsize, 9.5);
    let back_alpha = sanitize_alpha(cfg.back_edge_alpha, 0.55);
    let grid_alpha = sanitize_alpha(cfg.grid_alpha, 0.24);
    let pad_frac = if cfg.pad_frac.is_finite() {
        cfg.pad_frac.clamp(0.05, 1.0)
    } else {
        0.22
    };

    // Project all 4 vertices once.
    let mut proj_xy = [[0.0_f64; 2]; 4];
    let mut proj_depth = [0.0_f64; 4];
    let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);

    for (k, &v3) in TET_VERTICES.iter().enumerate() {
        let (xy, d) = project_tet_3d(v3, azim, elev);
        proj_xy[k] = xy;
        proj_depth[k] = d;
        umin = umin.min(xy[0]);
        umax = umax.max(xy[0]);
        vmin = vmin.min(xy[1]);
        vmax = vmax.max(xy[1]);
    }

    // Configure equal-aspect bounds and hide standard Cartesian spines, ticks, and grid.
    let pad = (umax - umin).max(vmax - vmin).max(0.5) * pad_frac;
    configure_hidden_cartesian_axes(ax, (umin - pad, umax + pad), (vmin - pad, vmax + pad));

    // 1. Subtle ternary gridlines on back-facing (interior-visible) faces.
    if cfg.show_grid && grid_alpha > 0.0 {
        let steps = cfg.grid_steps.max(2);
        let grid_stroke = StrokeSpec::solid(grid_col, grid_lw, grid_alpha, 2);
        for (face_idx, &[i, j, k]) in TET_FACES.iter().enumerate() {
            if proj_depth[3 - face_idx] <= 1e-9 {
                continue;
            }
            let (vi, vj, vk) = (TET_VERTICES[i], TET_VERTICES[j], TET_VERTICES[k]);
            for s in 1..steps {
                let t = 1.0 - (s as f64 / steps as f64);
                for (p0, p1) in [
                    (lerp3(vi, vj, t), lerp3(vi, vk, t)),
                    (lerp3(vj, vi, t), lerp3(vj, vk, t)),
                    (lerp3(vk, vi, t), lerp3(vk, vj, t)),
                ] {
                    let (q0, _) = project_tet_3d(p0, azim, elev);
                    let (q1, _) = project_tet_3d(p1, azim, elev);
                    push_line(
                        ax,
                        vec![q0[0], q1[0]],
                        vec![q0[1], q1[1]],
                        None,
                        grid_stroke,
                    );
                }
            }
        }
    }

    // 2. Depth-classified edges: back edges dashed (z=4), front edges solid (z=6).
    let mut classified = classify_tet_edges(azim, elev);
    classified.sort_by(|&(a0, a1, ab), &(b0, b1, bb)| {
        let da = 0.5 * (proj_depth[a0] + proj_depth[a1]);
        let db = 0.5 * (proj_depth[b0] + proj_depth[b1]);
        bb.cmp(&ab).then_with(|| da.total_cmp(&db))
    });

    for (i, j, is_back) in classified {
        let (p0, p1) = (proj_xy[i], proj_xy[j]);
        let stroke = if is_back {
            StrokeSpec::new(edge_col, back_lw, LineStyle::Dashed, back_alpha, 4)
        } else {
            StrokeSpec::solid(edge_col, front_lw, 0.95, 6)
        };
        push_line(ax, vec![p0[0], p1[0]], vec![p0[1], p1[1]], None, stroke);
    }

    // 3. Outward-positioned vertex labels for components A, B, C, D.
    // Cap offset strictly inside `pad` so small `pad_frac` never pushes labels outside xlim/ylim.
    let label_offset = 0.075_f64.min(0.6 * pad);
    for (k, text) in cfg.labels.iter().enumerate() {
        if text.trim().is_empty() {
            continue;
        }
        let [u, v] = proj_xy[k];
        let r = u.hypot(v);
        let (dx, dy) = if r > 1e-6 { (u / r, v / r) } else { (0.0, 1.0) };
        let (align, valign) = outward_align(dx, dy, 0.35);
        push_annotation(
            ax,
            text.clone(),
            [u + dx * label_offset, v + dy * label_offset],
            label_col,
            label_fs,
            align,
            valign,
        );
    }
}

/// Plot 4-component quaternary compositions `(a, b, c, d)` as back-to-front depth-sorted
/// scatter points with optional vertical drop-lines to the base `(A, B, C)` triangle.
///
/// Non-finite compositions are skipped gracefully. Returns the number of plotted points.
pub fn apply_quaternary_scatter(
    ax: &mut AxesSpec,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    cfg: &QuaternaryScatterConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    validate_quad_lengths("scatter", a, b, c, d)?;
    if let Some(ref cv) = cfg.c_values
        && cv.len() != a.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "quaternary scatter c_values length {} != data length {}",
            cv.len(),
            a.len()
        )));
    }
    if let Some(ref sz) = cfg.sizes
        && sz.len() != a.len()
        && sz.len() != 1
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "quaternary scatter sizes length {} != data length {}",
            sz.len(),
            a.len()
        )));
    }
    if !cfg.marker_size.is_finite() || cfg.marker_size <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary scatter marker_size must be finite and > 0, got {}",
            cfg.marker_size
        )));
    }
    if !cfg.edgewidth.is_finite() || cfg.edgewidth < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary scatter edgewidth must be finite and >= 0, got {}",
            cfg.edgewidth
        )));
    }
    if cfg.drop_lines && (!cfg.drop_line_width.is_finite() || cfg.drop_line_width <= 0.0) {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary scatter drop_line_width must be finite and > 0, got {}",
            cfg.drop_line_width
        )));
    }
    if a.is_empty() {
        return Ok(0);
    }

    let (azim, elev) = sanitize_camera(cfg.azim_deg, cfg.elev_deg);
    let depth_scale = if cfg.depth_size_scale.is_finite() && cfg.depth_size_scale > 0.0 {
        cfg.depth_size_scale.clamp(0.0, 0.75)
    } else {
        0.0
    };

    struct ProjectedPoint {
        orig_idx: usize,
        p3: [f64; 3],
        xy: [f64; 2],
        depth: f64,
        size: f64,
        c_val: Option<f64>,
    }

    let mut pts = Vec::with_capacity(a.len());
    for i in 0..a.len() {
        let p3 = barycentric4_to_3d(a[i], b[i], c[i], d[i]);
        if !p3[0].is_finite() || !p3[1].is_finite() || !p3[2].is_finite() {
            continue;
        }
        let (xy, depth) = project_tet_3d(p3, azim, elev);
        if !xy[0].is_finite() || !xy[1].is_finite() || !depth.is_finite() {
            continue;
        }
        let raw_size = match cfg.sizes.as_deref() {
            Some([single]) => *single,
            Some(slice) => slice[i],
            None => cfg.marker_size,
        };
        let base_size = positive_or(raw_size, cfg.marker_size);
        let final_size = if depth_scale > 0.0 {
            let d_norm = (depth / TET_CIRCUMRADIUS).clamp(-1.0, 1.0);
            base_size * (1.0 + depth_scale * d_norm).max(0.25)
        } else {
            base_size
        };
        pts.push(ProjectedPoint {
            orig_idx: i,
            p3,
            xy,
            depth,
            size: final_size,
            c_val: cfg.c_values.as_ref().map(|cv| cv[i]),
        });
    }

    if pts.is_empty() {
        return Ok(0);
    }

    // Back-to-front painter's sort: smallest depth (farthest back) drawn first,
    // largest depth (closest to viewer) drawn last.
    pts.sort_by(|lhs, rhs| {
        lhs.depth
            .total_cmp(&rhs.depth)
            .then_with(|| lhs.orig_idx.cmp(&rhs.orig_idx))
    });

    let has_c = cfg.c_values.is_some();
    let col = cfg.color.unwrap_or_else(|| {
        if has_c {
            theme_color(
                None,
                is_dark_axes(ax, theme),
                (0xc8, 0xb8, 0xaa),
                theme.axes_edgecolor,
            )
        } else {
            ax.next_cycle_color(theme)
        }
    });
    let alpha = sanitize_alpha(cfg.alpha, 0.9);
    let base_z = cfg.zorder.unwrap_or(12);

    // Optional vertical drop-lines down to the base (A, B, C) triangle.
    if cfg.drop_lines {
        let drop_stroke = StrokeSpec::new(
            cfg.drop_line_color.unwrap_or(col),
            cfg.drop_line_width,
            cfg.drop_line_style,
            sanitize_alpha(cfg.drop_line_alpha, 0.45),
            base_z.saturating_sub(1),
        );
        for pt in &pts {
            if (pt.p3[2] - TET_BASE_Z).abs() <= 1e-9 {
                continue;
            }
            let (base_xy, _) = project_tet_3d([pt.p3[0], pt.p3[1], TET_BASE_Z], azim, elev);
            if base_xy[0].is_finite() && base_xy[1].is_finite() {
                push_line(
                    ax,
                    vec![pt.xy[0], base_xy[0]],
                    vec![pt.xy[1], base_xy[1]],
                    None,
                    drop_stroke,
                );
            }
        }
    }

    let n = pts.len();
    let xs = pts.iter().map(|pt| pt.xy[0]).collect();
    let ys = pts.iter().map(|pt| pt.xy[1]).collect();
    let sizes = pts.iter().map(|pt| pt.size).collect();
    let c_values = has_c.then(|| pts.iter().filter_map(|pt| pt.c_val).collect());

    ax.series.push(SeriesSpec::Scatter {
        x: xs,
        y: ys,
        sizes,
        color: col,
        c_values,
        colormap: cfg.colormap.clone(),
        vmin: cfg.vmin,
        vmax: cfg.vmax,
        marker: cfg.marker,
        edgecolor: cfg.edgecolor,
        edgewidth: cfg.edgewidth,
        alpha,
        label: cfg.label.clone(),
        zorder: base_z,
        source_len: None,
        source_indices: None,
    });

    Ok(n)
}

/// Plot a 4-component quaternary composition path `(a, b, c, d)` inside the projected tetrahedron.
///
/// Non-finite points split the path cleanly into contiguous finite segments (with the legend label
/// attached only to the first emitted segment). Returns the total number of finite vertices plotted.
pub fn apply_quaternary_line(
    ax: &mut AxesSpec,
    a: &[f64],
    b: &[f64],
    c: &[f64],
    d: &[f64],
    cfg: &QuaternaryLineConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    validate_quad_lengths("line", a, b, c, d)?;
    if !cfg.linewidth.is_finite() || cfg.linewidth <= 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary line linewidth must be finite and > 0, got {}",
            cfg.linewidth
        )));
    }
    if !cfg.markersize.is_finite() || cfg.markersize < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "quaternary line markersize must be finite and >= 0, got {}",
            cfg.markersize
        )));
    }
    if a.is_empty() {
        return Ok(0);
    }

    let (azim, elev) = sanitize_camera(cfg.azim_deg, cfg.elev_deg);

    let mut segments: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut cur_x = Vec::new();
    let mut cur_y = Vec::new();

    for i in 0..a.len() {
        let p3 = barycentric4_to_3d(a[i], b[i], c[i], d[i]);
        let (xy, depth) = project_tet_3d(p3, azim, elev);
        if xy[0].is_finite() && xy[1].is_finite() && depth.is_finite() {
            cur_x.push(xy[0]);
            cur_y.push(xy[1]);
        } else if !cur_x.is_empty() {
            segments.push((std::mem::take(&mut cur_x), std::mem::take(&mut cur_y)));
        }
    }
    if !cur_x.is_empty() {
        segments.push((cur_x, cur_y));
    }

    let min_len = if cfg.marker == MarkerShape::None {
        2
    } else {
        1
    };
    segments.retain(|(sx, _)| sx.len() >= min_len);
    if segments.is_empty() {
        return Ok(0);
    }

    let stroke = StrokeSpec::new(
        cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme)),
        cfg.linewidth,
        cfg.linestyle,
        sanitize_alpha(cfg.alpha, 1.0),
        cfg.zorder.unwrap_or(10),
    );

    let mut total_pts = 0usize;
    let mut emitted_label = false;
    for (sx, sy) in segments {
        total_pts += sx.len();
        let label = (!emitted_label)
            .then(|| {
                emitted_label = true;
                cfg.label.clone()
            })
            .flatten();
        push_marked_line(ax, sx, sy, label, stroke, cfg.marker, cfg.markersize);
    }

    Ok(total_pts)
}
