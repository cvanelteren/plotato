use super::easing::{
    Easing, lerp_camera, lerp_color_linear_rgb, lerp_f64_preserve_nan, lerp_limits, lerp_opt_color,
    lerp_opt_f64, lerp_opt_pos_f64, lerp_pos_f64, lerp_vec_pos_f64_len, scale_series_alpha,
};
use super::series::interpolate_series;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec, GridSpec, ScaleKind, SeriesSpec};
use std::mem::discriminant;

fn interpolate_series_list(
    from_list: &[SeriesSpec],
    to_list: &[SeriesSpec],
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Vec<SeriesSpec> {
    let mut matched_to = vec![false; to_list.len()];
    let mut from_to_pair: Vec<Option<usize>> = vec![None; from_list.len()];

    // Pass 1: match by non-empty label + same series variant.
    for (fi, fs) in from_list.iter().enumerate() {
        let Some(flbl) = fs.label().filter(|s| !s.is_empty()) else {
            continue;
        };
        let fdisc = discriminant(fs);
        if let Some(ti) = to_list.iter().enumerate().position(|(ti, ts)| {
            !matched_to[ti]
                && discriminant(ts) == fdisc
                && ts.label().filter(|s| !s.is_empty()) == Some(flbl)
        }) {
            matched_to[ti] = true;
            from_to_pair[fi] = Some(ti);
        }
    }

    // Pass 2: match remaining series by same variant order.
    for (fi, fs) in from_list.iter().enumerate() {
        if from_to_pair[fi].is_some() {
            continue;
        }
        let fdisc = discriminant(fs);
        if let Some(ti) = to_list
            .iter()
            .enumerate()
            .position(|(ti, ts)| !matched_to[ti] && discriminant(ts) == fdisc)
        {
            matched_to[ti] = true;
            from_to_pair[fi] = Some(ti);
        }
    }

    let mut out = Vec::with_capacity(from_list.len().max(to_list.len()));

    // Emit matched (updated) and exiting source series.
    let exit_fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
    for (fi, fs) in from_list.iter().enumerate() {
        if let Some(ti) = from_to_pair[fi] {
            out.push(interpolate_series(fs, &to_list[ti], raw_t, eased, unit_t));
        } else if exit_fade > 0.0 {
            let mut exiting = fs.clone();
            scale_series_alpha(&mut exiting, exit_fade);
            out.push(exiting);
        }
    }

    // Emit entering target series (alpha 0 -> target_alpha).
    let enter_fade = unit_t.clamp(0.0, 1.0) as f32;
    for (ti, ts) in to_list.iter().enumerate() {
        if !matched_to[ti] {
            let mut entering = ts.clone();
            scale_series_alpha(&mut entering, enter_fade);
            out.push(entering);
        }
    }

    out
}

fn interpolate_projection(
    from: &AxesProjection,
    to: &AxesProjection,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> AxesProjection {
    match (from, to) {
        (AxesProjection::ThreeD(c0), AxesProjection::ThreeD(c1)) => {
            AxesProjection::ThreeD(lerp_camera(c0, c1, raw_t, eased, unit_t))
        }
        (
            AxesProjection::Globe3D {
                camera: c0,
                ocean_color: oc0,
                land_color: lc0,
                ..
            },
            AxesProjection::Globe3D {
                camera: c1,
                ocean_color: oc1,
                land_color: lc1,
                ..
            },
        ) => {
            let mut base = if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            };
            if let AxesProjection::Globe3D {
                camera,
                ocean_color,
                land_color,
                ..
            } = &mut base
            {
                *camera = lerp_camera(c0, c1, raw_t, eased, unit_t);
                *ocean_color = lerp_color_linear_rgb(*oc0, *oc1, unit_t);
                *land_color = lerp_color_linear_rgb(*lc0, *lc1, unit_t);
            }
            base
        }
        (
            AxesProjection::Geo {
                projection: p0,
                center_lon: cl0,
                lonlim: ll0,
                latlim: la0,
                ocean_color: oc0,
                land_color: lc0,
                ..
            },
            AxesProjection::Geo {
                projection: p1,
                center_lon: cl1,
                lonlim: ll1,
                latlim: la1,
                ocean_color: oc1,
                land_color: lc1,
                ..
            },
        ) if p0 == p1 => {
            let mut base = if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            };
            if let AxesProjection::Geo {
                center_lon,
                lonlim,
                latlim,
                ocean_color,
                land_color,
                ..
            } = &mut base
            {
                *center_lon = lerp_f64_preserve_nan(*cl0, *cl1, raw_t, eased);
                *lonlim = lerp_limits(*ll0, *ll1, &ScaleKind::Linear, raw_t, eased, unit_t);
                *latlim = lerp_limits(*la0, *la1, &ScaleKind::Linear, raw_t, eased, unit_t);
                *ocean_color = lerp_opt_color(*oc0, *oc1, unit_t);
                *land_color = lerp_opt_color(*lc0, *lc1, unit_t);
            }
            base
        }
        _ => {
            if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            }
        }
    }
}

fn interpolate_axes(
    from: &AxesSpec,
    to: &AxesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> AxesSpec {
    let mut out = if raw_t < 0.5 {
        from.clone()
    } else {
        to.clone()
    };

    out.projection = interpolate_projection(&from.projection, &to.projection, raw_t, eased, unit_t);

    let xscale = out.config.xscale.clone();
    let yscale = out.config.yscale.clone();
    let zscale = out.config.zscale.clone();

    out.config.xlim = lerp_limits(
        from.config.xlim,
        to.config.xlim,
        &xscale,
        raw_t,
        eased,
        unit_t,
    );
    out.config.ylim = lerp_limits(
        from.config.ylim,
        to.config.ylim,
        &yscale,
        raw_t,
        eased,
        unit_t,
    );
    out.config.zlim = lerp_limits(
        from.config.zlim,
        to.config.zlim,
        &zscale,
        raw_t,
        eased,
        unit_t,
    );
    out.config.margin_x = lerp_opt_pos_f64(from.config.margin_x, to.config.margin_x, unit_t, 0.0);
    out.config.margin_y = lerp_opt_pos_f64(from.config.margin_y, to.config.margin_y, unit_t, 0.0);
    out.config.tick_rotation_x = lerp_f64_preserve_nan(
        from.config.tick_rotation_x,
        to.config.tick_rotation_x,
        raw_t,
        eased,
    );
    out.config.tick_rotation_y = lerp_f64_preserve_nan(
        from.config.tick_rotation_y,
        to.config.tick_rotation_y,
        raw_t,
        eased,
    );
    out.config.facecolor = lerp_opt_color(from.config.facecolor, to.config.facecolor, unit_t);
    out.config.title_color = lerp_opt_color(from.config.title_color, to.config.title_color, unit_t);
    out.config.xlabel_color =
        lerp_opt_color(from.config.xlabel_color, to.config.xlabel_color, unit_t);
    out.config.ylabel_color =
        lerp_opt_color(from.config.ylabel_color, to.config.ylabel_color, unit_t);
    out.config.x_color = lerp_opt_color(from.config.x_color, to.config.x_color, unit_t);
    out.config.y_color = lerp_opt_color(from.config.y_color, to.config.y_color, unit_t);
    out.config.grid_color = lerp_opt_color(from.config.grid_color, to.config.grid_color, unit_t);
    out.config.grid_alpha =
        lerp_opt_pos_f64(from.config.grid_alpha, to.config.grid_alpha, unit_t, 0.0)
            .map(|v| v.clamp(0.0, 1.0));
    out.config.grid_linewidth = lerp_opt_pos_f64(
        from.config.grid_linewidth,
        to.config.grid_linewidth,
        unit_t,
        0.0,
    );
    out.config.spine_linewidth = lerp_opt_pos_f64(
        from.config.spine_linewidth,
        to.config.spine_linewidth,
        unit_t,
        0.0,
    );

    out.series = interpolate_series_list(&from.series, &to.series, raw_t, eased, unit_t);

    out.twin_x = match (from.twin_x.as_deref(), to.twin_x.as_deref()) {
        (Some(a), Some(b)) => Some(Box::new(interpolate_axes(a, b, raw_t, eased, unit_t))),
        (Some(a), None) => {
            let mut ex = a.clone();
            let fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
            for s in &mut ex.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(ex))
        }
        (None, Some(b)) => {
            let mut en = b.clone();
            let fade = unit_t.clamp(0.0, 1.0) as f32;
            for s in &mut en.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(en))
        }
        (None, None) => None,
    };

    out.twin_y = match (from.twin_y.as_deref(), to.twin_y.as_deref()) {
        (Some(a), Some(b)) => Some(Box::new(interpolate_axes(a, b, raw_t, eased, unit_t))),
        (Some(a), None) => {
            let mut ex = a.clone();
            let fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
            for s in &mut ex.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(ex))
        }
        (None, Some(b)) => {
            let mut en = b.clone();
            let fade = unit_t.clamp(0.0, 1.0) as f32;
            for s in &mut en.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(en))
        }
        (None, None) => None,
    };

    out
}

fn interpolate_grid(from: &GridSpec, to: &GridSpec, raw_t: f64, unit_t: f64) -> GridSpec {
    let mut g = if raw_t < 0.5 {
        from.clone()
    } else {
        to.clone()
    };
    g.ref_width_in = lerp_pos_f64(from.ref_width_in, to.ref_width_in, unit_t, 0.5);
    g.ref_aspect = lerp_pos_f64(from.ref_aspect, to.ref_aspect, unit_t, 0.05);
    g.inner_pad_pt = lerp_pos_f64(from.inner_pad_pt, to.inner_pad_pt, unit_t, 0.0);
    g.outer_pad_pt = lerp_pos_f64(from.outer_pad_pt, to.outer_pad_pt, unit_t, 0.0);
    g.wspace_pt = lerp_opt_pos_f64(from.wspace_pt, to.wspace_pt, unit_t, 0.0);
    g.hspace_pt = lerp_opt_pos_f64(from.hspace_pt, to.hspace_pt, unit_t, 0.0);
    g.left_pad_pt = lerp_opt_pos_f64(from.left_pad_pt, to.left_pad_pt, unit_t, 0.0);
    g.right_pad_pt = lerp_opt_pos_f64(from.right_pad_pt, to.right_pad_pt, unit_t, 0.0);
    g.top_pad_pt = lerp_opt_pos_f64(from.top_pad_pt, to.top_pad_pt, unit_t, 0.0);
    g.bottom_pad_pt = lerp_opt_pos_f64(from.bottom_pad_pt, to.bottom_pad_pt, unit_t, 0.0);
    g.panel_pad_pt = lerp_opt_pos_f64(from.panel_pad_pt, to.panel_pad_pt, unit_t, 0.0);
    if from.width_ratios.len() == to.width_ratios.len() && !from.width_ratios.is_empty() {
        g.width_ratios = lerp_vec_pos_f64_len(
            &from.width_ratios,
            &to.width_ratios,
            from.width_ratios.len(),
            unit_t,
            1e-3,
        );
    }
    if from.height_ratios.len() == to.height_ratios.len() && !from.height_ratios.is_empty() {
        g.height_ratios = lerp_vec_pos_f64_len(
            &from.height_ratios,
            &to.height_ratios,
            from.height_ratios.len(),
            unit_t,
            1e-3,
        );
    }
    g
}

/// Deterministically interpolate two [`FigureSpec`] states at `progress` in `[0.0, 1.0]`
/// using the specified [`Easing`] curve.
///
/// - At `progress <= 0.0` (or non-finite), returns `from.clone()`.
/// - At `progress >= 1.0`, returns `to.clone()` cleanly (dropping any exiting series).
/// - For intermediate frames, smoothly interpolates figure size/padding, matching axes
///   limits/projections, matching series data/colors/styles, and applies D3-style alpha
///   enter/exit fades for newly added or removed series.
pub fn interpolate_specs(
    from: &FigureSpec,
    to: &FigureSpec,
    progress: f64,
    easing: Easing,
) -> FigureSpec {
    if !progress.is_finite() || progress <= 0.0 {
        return from.clone();
    }
    if progress >= 1.0 {
        return to.clone();
    }

    let raw_t = progress.clamp(0.0, 1.0);
    let eased = easing.eval(raw_t);
    let unit_t = eased.clamp(0.0, 1.0);

    let mut out = if raw_t < 0.5 {
        from.clone()
    } else {
        to.clone()
    };

    out.size_in = match (from.size_in, to.size_in) {
        (Some((w0, h0)), Some((w1, h1))) => Some((
            lerp_pos_f64(w0, w1, unit_t, 0.5),
            lerp_pos_f64(h0, h1, unit_t, 0.5),
        )),
        (Some(s), None) => {
            if raw_t < 0.5 {
                Some(s)
            } else {
                None
            }
        }
        (None, Some(s)) => {
            if raw_t < 0.5 {
                None
            } else {
                Some(s)
            }
        }
        (None, None) => None,
    };
    out.dpi = lerp_pos_f64(from.dpi, to.dpi, unit_t, 36.0);
    out.grid = interpolate_grid(&from.grid, &to.grid, raw_t, unit_t);
    out.suptitle_color = lerp_opt_color(from.suptitle_color, to.suptitle_color, unit_t);
    out.suptitle_x = lerp_opt_f64(from.suptitle_x, to.suptitle_x, raw_t, eased);
    out.suptitle_y = lerp_opt_f64(from.suptitle_y, to.suptitle_y, raw_t, eased);

    // Match top-level axes by id, falling back to positional index when IDs do not match.
    let mut matched_to = vec![false; to.axes.len()];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut unmatched_from: Vec<usize> = Vec::new();

    for (fi, fax) in from.axes.iter().enumerate() {
        if let Some(ti) = to
            .axes
            .iter()
            .enumerate()
            .position(|(ti, tax)| !matched_to[ti] && tax.id == fax.id)
        {
            matched_to[ti] = true;
            pairs.push((fi, ti));
        } else {
            unmatched_from.push(fi);
        }
    }

    let mut remaining_from = Vec::new();
    for fi in unmatched_from {
        if let Some(ti) = (0..to.axes.len()).find(|&ti| !matched_to[ti]) {
            matched_to[ti] = true;
            pairs.push((fi, ti));
        } else {
            remaining_from.push(fi);
        }
    }

    let mut axes_out = Vec::with_capacity(from.axes.len().max(to.axes.len()));
    for (fi, ti) in pairs {
        axes_out.push(interpolate_axes(
            &from.axes[fi],
            &to.axes[ti],
            raw_t,
            eased,
            unit_t,
        ));
    }

    // Only emit unmatched extra axes when grid dimensions match; otherwise midpoint-switch grid.
    if from.grid.nrows == to.grid.nrows && from.grid.ncols == to.grid.ncols {
        let exit_fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
        for fi in remaining_from {
            let mut ex = from.axes[fi].clone();
            for s in &mut ex.series {
                scale_series_alpha(s, exit_fade);
            }
            axes_out.push(ex);
        }
        let enter_fade = unit_t.clamp(0.0, 1.0) as f32;
        for (ti, tax) in to.axes.iter().enumerate() {
            if !matched_to[ti] {
                let mut en = tax.clone();
                for s in &mut en.series {
                    scale_series_alpha(s, enter_fade);
                }
                axes_out.push(en);
            }
        }
    }

    out.axes = axes_out;

    if out.validate().is_err() {
        return if raw_t < 0.5 {
            from.clone()
        } else {
            to.clone()
        };
    }

    out
}
