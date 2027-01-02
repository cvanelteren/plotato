use super::inbounds::{collect_inbounds_x_acc, collect_inbounds_y_acc};
use super::{AxisAccumulator, RawAxesData};
use plotato_core::{
    AxesProjection, AxesSpec, PatchSpec, ScaleKind, SeriesSpec, TwinKind, compute_box_stats,
    compute_histogram,
};

pub(super) fn collect_axes_raw(ax: &AxesSpec) -> RawAxesData {
    let mut x_acc = AxisAccumulator::new(&ax.config.xscale);
    let mut y_acc = AxisAccumulator::new(&ax.config.yscale);
    let mut z_acc = AxisAccumulator::new(&ax.config.zscale);
    let mut has_3d = matches!(ax.projection, AxesProjection::ThreeD(_));
    let mut has_tight_series = false;

    for s in &ax.series {
        match s {
            SeriesSpec::Line {
                x,
                y,
                bounds_override,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    if let Some((xb, yb)) = bounds_override {
                        x_acc.push_non_bar(xb[0]);
                        x_acc.push_non_bar(xb[1]);
                        y_acc.push_non_bar(yb[0]);
                        y_acc.push_non_bar(yb[1]);
                    } else {
                        x_acc.push_slice_non_bar(x);
                        y_acc.push_slice_non_bar(y);
                    }
                }
            }
            SeriesSpec::Scatter { x, y, .. } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    if x[i].is_finite() && y[i].is_finite() {
                        x_acc.push_non_bar(x[i]);
                        y_acc.push_non_bar(y[i]);
                    }
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                width,
                horizontal,
                ..
            } => {
                let n = positions.len().min(heights.len());
                let half_w = 0.5 * width.abs();
                let (cat_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                if bottoms.is_none() && n > 0 {
                    val_acc.has_zero_anchored_bar = true;
                }
                for i in 0..n {
                    let pos = positions[i];
                    if pos.is_finite() {
                        cat_acc.push_non_bar(pos - half_w);
                        cat_acc.push_non_bar(pos + half_w);
                    }
                    let b = bottoms
                        .as_ref()
                        .and_then(|bs| bs.get(i).copied())
                        .unwrap_or(0.0);
                    let h = heights[i];
                    if b.is_finite() && h.is_finite() {
                        val_acc.push(b);
                        val_acc.push(b + h);
                    }
                }
            }
            SeriesSpec::Histogram {
                values,
                bins,
                range,
                density,
                cumulative,
                horizontal,
                ..
            } => {
                let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
                let (bin_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                if hist.edges.len() >= 2 && !hist.counts.is_empty() {
                    for &e in &hist.edges {
                        bin_acc.push_non_bar(e);
                    }
                    val_acc.push(0.0);
                    val_acc.has_zero_anchored_bar = true;
                    for &c in &hist.counts {
                        val_acc.push(c);
                    }
                }
            }
            SeriesSpec::BoxPlot {
                groups,
                positions,
                width,
                horizontal,
                show_fliers,
                ..
            } => {
                let half_w = 0.5 * width.abs();
                let (cat_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                for (i, g) in groups.iter().enumerate() {
                    let pos = positions.get(i).copied().unwrap_or(i as f64);
                    if pos.is_finite() {
                        cat_acc.push_non_bar(pos - half_w);
                        cat_acc.push_non_bar(pos + half_w);
                    }
                    if *show_fliers {
                        val_acc.push_slice_non_bar(&g.values);
                    } else if g.values.iter().any(|v| v.is_finite()) {
                        let stats = compute_box_stats(&g.values);
                        val_acc.push_non_bar(stats.min_whisker);
                        val_acc.push_non_bar(stats.max_whisker);
                    }
                }
            }
            SeriesSpec::ViolinPlot {
                groups,
                positions,
                width,
                horizontal,
                side,
                ..
            } => {
                let half_w = 0.5 * width.abs();
                let (lo_w, hi_w) = match side {
                    plotato_core::ViolinSide::Both => (half_w, half_w),
                    plotato_core::ViolinSide::Low => (half_w, 0.05 * half_w),
                    plotato_core::ViolinSide::High => (0.05 * half_w, half_w),
                };
                let (cat_acc, val_acc) = if *horizontal {
                    (&mut y_acc, &mut x_acc)
                } else {
                    (&mut x_acc, &mut y_acc)
                };
                for (i, g) in groups.iter().enumerate() {
                    let pos = positions.get(i).copied().unwrap_or(i as f64);
                    if pos.is_finite() {
                        cat_acc.push_non_bar(pos - lo_w);
                        cat_acc.push_non_bar(pos + hi_w);
                    }
                    val_acc.push_slice_non_bar(&g.values);
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y1);
                y_acc.push_slice_non_bar(y2);
            }
            SeriesSpec::ErrorBar {
                x,
                y,
                xerr,
                yerr,
                xerr_low,
                yerr_low,
                ..
            } => {
                let n = x.len().min(y.len());
                for i in 0..n {
                    let xv = x[i];
                    if xv.is_finite() {
                        let x_up = xerr
                            .as_ref()
                            .and_then(|v| v.get(i).copied())
                            .filter(|v| v.is_finite() && *v >= 0.0);
                        let x_dn = match xerr_low {
                            Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                            None => x_up,
                        };
                        x_acc.push_non_bar(xv);
                        if let Some(d) = x_dn {
                            x_acc.push_non_bar(xv - d);
                        }
                        if let Some(u) = x_up {
                            x_acc.push_non_bar(xv + u);
                        }
                    }
                    let yv = y[i];
                    if yv.is_finite() {
                        let y_up = yerr
                            .as_ref()
                            .and_then(|v| v.get(i).copied())
                            .filter(|v| v.is_finite() && *v >= 0.0);
                        let y_dn = match yerr_low {
                            Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                            None => y_up,
                        };
                        y_acc.push_non_bar(yv);
                        if let Some(d) = y_dn {
                            y_acc.push_non_bar(yv - d);
                        }
                        if let Some(u) = y_up {
                            y_acc.push_non_bar(yv + u);
                        }
                    }
                }
            }
            SeriesSpec::Image {
                nrows,
                ncols,
                extent,
                ..
            } => {
                has_tight_series = true;
                if let Some([xmin, xmax, ymin, ymax]) = extent {
                    x_acc.push_non_bar(*xmin);
                    x_acc.push_non_bar(*xmax);
                    y_acc.push_non_bar(*ymin);
                    y_acc.push_non_bar(*ymax);
                } else if *ncols > 0 && *nrows > 0 {
                    x_acc.push_non_bar(-0.5);
                    x_acc.push_non_bar(*ncols as f64 - 0.5);
                    y_acc.push_non_bar(-0.5);
                    y_acc.push_non_bar(*nrows as f64 - 0.5);
                }
            }
            SeriesSpec::GeoRaster {
                x_bounds, y_bounds, ..
            } => {
                has_tight_series = true;
                x_acc.push_non_bar(x_bounds.0);
                x_acc.push_non_bar(x_bounds.1);
                y_acc.push_non_bar(y_bounds.0);
                y_acc.push_non_bar(y_bounds.1);
            }
            SeriesSpec::QuadMesh {
                x_edges, y_edges, ..
            } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x_edges);
                y_acc.push_slice_non_bar(y_edges);
            }
            SeriesSpec::GeoMesh { lons, lats, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(lons);
                y_acc.push_slice_non_bar(lats);
            }
            SeriesSpec::Contour { x, y, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Quiver { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Surface3D { x, y, z, .. }
            | SeriesSpec::Scatter3D { x, y, z, .. }
            | SeriesSpec::Line3D { x, y, z, .. } => {
                has_3d = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
                z_acc.push_slice_non_bar(z);
            }
            SeriesSpec::Mesh3D { vertices, .. } => {
                has_3d = true;
                for &[vx, vy, vz] in vertices {
                    x_acc.push_non_bar(vx);
                    y_acc.push_non_bar(vy);
                    z_acc.push_non_bar(vz);
                }
            }
            SeriesSpec::HexBin { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Stem { x, y, baseline, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
                if !x.is_empty() || !y.is_empty() {
                    y_acc.push_non_bar(*baseline);
                }
            }
            SeriesSpec::Pie { .. } => {
                has_tight_series = true;
                x_acc.push_non_bar(-1.2);
                x_acc.push_non_bar(1.2);
                y_acc.push_non_bar(-1.2);
                y_acc.push_non_bar(1.2);
            }
            SeriesSpec::StreamPlot { x, y, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::Barbs { x, y, .. } => {
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::TriColor { x, y, .. } | SeriesSpec::TriContour { x, y, .. } => {
                has_tight_series = true;
                x_acc.push_slice_non_bar(x);
                y_acc.push_slice_non_bar(y);
            }
            SeriesSpec::DisplayList { display_list, .. } => {
                if !display_list.exclude_from_bounds
                    && let Some((xb, yb)) = display_list.data_bounds()
                {
                    if display_list.tight_bounds {
                        has_tight_series = true;
                    }
                    x_acc.push_non_bar(xb[0]);
                    x_acc.push_non_bar(xb[1]);
                    y_acc.push_non_bar(yb[0]);
                    y_acc.push_non_bar(yb[1]);
                }
            }
            SeriesSpec::Layer(l) => {
                if l.is_3d() {
                    has_3d = true;
                    if let Some((xb, yb, zb)) = l.bounds() {
                        x_acc.push_non_bar(xb[0]);
                        x_acc.push_non_bar(xb[1]);
                        y_acc.push_non_bar(yb[0]);
                        y_acc.push_non_bar(yb[1]);
                        z_acc.push_non_bar(zb[0]);
                        z_acc.push_non_bar(zb[1]);
                    }
                } else if let Some((xb, yb)) = l.slice_2d_bounds() {
                    has_tight_series = true;
                    x_acc.push_non_bar(xb[0]);
                    x_acc.push_non_bar(xb[1]);
                    y_acc.push_non_bar(yb[0]);
                    y_acc.push_non_bar(yb[1]);
                }
            }
        }
    }

    // Geometric patches that have explicit data extents contribute to bounds;
    // reference lines/spans and arrows do not force empty axes to collapse.
    for patch in &ax.patches {
        match patch {
            PatchSpec::Rect {
                x,
                y,
                width,
                height,
                ..
            } => {
                if x.is_finite() && width.is_finite() {
                    x_acc.push_non_bar(*x);
                    x_acc.push_non_bar(*x + *width);
                }
                if y.is_finite() && height.is_finite() {
                    y_acc.push_non_bar(*y);
                    y_acc.push_non_bar(*y + *height);
                }
            }
            PatchSpec::Circle { cx, cy, radius, .. } => {
                if cx.is_finite() && cy.is_finite() && radius.is_finite() {
                    let r = radius.abs();
                    x_acc.push_non_bar(*cx - r);
                    x_acc.push_non_bar(*cx + r);
                    y_acc.push_non_bar(*cy - r);
                    y_acc.push_non_bar(*cy + r);
                }
            }
            PatchSpec::Polygon {
                points,
                exclude_from_bounds,
                ..
            } => {
                if !*exclude_from_bounds {
                    for &[px, py] in points {
                        x_acc.push_non_bar(px);
                        y_acc.push_non_bar(py);
                    }
                }
            }
            PatchSpec::HLine { .. }
            | PatchSpec::VLine { .. }
            | PatchSpec::HSpan { .. }
            | PatchSpec::VSpan { .. }
            | PatchSpec::Arrow { .. } => {}
        }
    }

    // Twin axes share one axis with their host: include twin_x's X data and twin_y's Y data
    if let Some(tx) = &ax.twin_x
        && let Some((lo, hi)) = collect_axes_raw(tx).x_raw
    {
        x_acc.push_non_bar(lo);
        x_acc.push_non_bar(hi);
    }
    if let Some(ty) = &ax.twin_y
        && let Some((lo, hi)) = collect_axes_raw(ty).y_raw
    {
        y_acc.push_non_bar(lo);
        y_acc.push_non_bar(hi);
    }
    for twin in &ax.extra_twins {
        let kind = twin.twin_kind.unwrap_or(TwinKind::TwinX);
        let raw = collect_axes_raw(twin);
        match kind {
            TwinKind::TwinX => {
                if let Some((lo, hi)) = raw.x_raw {
                    x_acc.push_non_bar(lo);
                    x_acc.push_non_bar(hi);
                }
            }
            TwinKind::TwinY => {
                if let Some((lo, hi)) = raw.y_raw {
                    y_acc.push_non_bar(lo);
                    y_acc.push_non_bar(hi);
                }
            }
        }
    }

    // 1D inbounds auto-bounds: when one axis has explicit limits and the other is auto,
    // recompute the auto axis strictly from in-bounds points (falling back to full data if empty).
    if ax.config.inbounds {
        if let Some((xlo, xhi)) = ax.config.xlim
            && ax.config.ylim.is_none()
            && xlo.is_finite()
            && xhi.is_finite()
        {
            let y_in = collect_inbounds_y_acc(ax, (xlo, xhi));
            if y_in.raw_bounds().is_some() {
                y_acc = y_in;
            }
        } else if let Some((ylo, yhi)) = ax.config.ylim
            && ax.config.xlim.is_none()
            && ylo.is_finite()
            && yhi.is_finite()
        {
            let x_in = collect_inbounds_x_acc(ax, (ylo, yhi));
            if x_in.raw_bounds().is_some() {
                x_acc = x_in;
            }
        }
    }

    // If Categorical scale has labels and no series provided bounds, span [-0.5, N - 0.5]
    let mut x_raw = x_acc.raw_bounds();
    if x_raw.is_none()
        && let ScaleKind::Categorical(cats) = &ax.config.xscale
        && !cats.is_empty()
    {
        x_raw = Some((-0.5, cats.len() as f64 - 0.5));
    }
    let mut y_raw = y_acc.raw_bounds();
    if y_raw.is_none()
        && let ScaleKind::Categorical(cats) = &ax.config.yscale
        && !cats.is_empty()
    {
        y_raw = Some((-0.5, cats.len() as f64 - 0.5));
    }

    let anchor_x_min_zero = x_acc.has_zero_anchored_bar
        && !x_acc.has_non_bar_below_zero
        && !x_acc.is_log
        && !x_acc.is_logit
        && x_raw.is_some_and(|(lo, _)| lo >= 0.0);
    let anchor_x_max_zero = x_acc.has_zero_anchored_bar
        && !x_acc.has_non_bar_above_zero
        && !x_acc.is_log
        && !x_acc.is_logit
        && x_raw.is_some_and(|(_, hi)| hi <= 0.0);

    let anchor_y_min_zero = y_acc.has_zero_anchored_bar
        && !y_acc.has_non_bar_below_zero
        && !y_acc.is_log
        && !y_acc.is_logit
        && y_raw.is_some_and(|(lo, _)| lo >= 0.0);
    let anchor_y_max_zero = y_acc.has_zero_anchored_bar
        && !y_acc.has_non_bar_above_zero
        && !y_acc.is_log
        && !y_acc.is_logit
        && y_raw.is_some_and(|(_, hi)| hi <= 0.0);

    RawAxesData {
        x_raw,
        y_raw,
        z_raw: z_acc.raw_bounds(),
        has_3d,
        has_tight_series,
        anchor_x_min_zero,
        anchor_x_max_zero,
        anchor_y_min_zero,
        anchor_y_max_zero,
    }
}
