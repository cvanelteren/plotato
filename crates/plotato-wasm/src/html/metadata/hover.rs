use super::super::payload::{
    LegendItemMeta, LegendMeta, MAX_HOVER_POINTS, SeriesHoverMeta, SeriesTargetMeta,
};
use super::super::scene3d::sampled_indices;
use crate::WasmError;
use plotato_core::{
    AxesSpec, FigureSpec, GuideSpec, GuideTarget, SeriesSpec, compute_box_stats, compute_hexbin,
    compute_histogram, compute_streamlines, compute_violin_stats,
};
use plotato_geo::{GeoProjection, project_lonlat_shifted};
use plotato_layout::LayoutResult;
use plotato_style::{Color, Theme};

pub(super) fn project_geo_hover_meta(
    meta: &mut SeriesHoverMeta,
    proj: GeoProjection,
    center_lon: f64,
) {
    let mut new_pts = Vec::with_capacity(meta.points.len());
    let mut new_lonlat = Vec::with_capacity(meta.points.len());
    let mut new_idx = Vec::with_capacity(meta.points.len());
    let mut any_dropped = false;
    for (pos, &[lon, lat]) in meta.points.iter().enumerate() {
        let orig_i = meta
            .point_indices
            .as_ref()
            .and_then(|v| v.get(pos).copied())
            .unwrap_or(pos);
        if let Some(p) = project_lonlat_shifted(lon, lat, proj, center_lon) {
            new_pts.push(p);
            new_lonlat.push([lon, lat]);
            new_idx.push(orig_i);
        } else {
            any_dropped = true;
        }
    }
    if any_dropped || meta.point_indices.is_some() {
        meta.point_indices = Some(new_idx);
    }
    meta.points = new_pts;
    meta.lonlat = (!new_lonlat.is_empty()).then_some(new_lonlat);
}

pub(super) fn sample_xy_pairs_with_indices(
    x: &[f64],
    y: &[f64],
    max_pts: usize,
) -> (Vec<[f64; 2]>, Option<Vec<usize>>, Option<usize>) {
    let n = x.len().min(y.len());
    if n == 0 || max_pts == 0 {
        return (Vec::new(), None, None);
    }
    if n <= max_pts {
        let mut pts = Vec::with_capacity(n);
        let mut idxs = Vec::with_capacity(n);
        let mut skipped = false;
        for i in 0..n {
            if x[i].is_finite() && y[i].is_finite() {
                pts.push([x[i], y[i]]);
                idxs.push(i);
            } else {
                skipped = true;
            }
        }
        if skipped {
            let total = pts.len();
            return (pts, Some(idxs), Some(total));
        }
        return (pts, None, None);
    }

    let total_finite = (0..n)
        .filter(|&i| x[i].is_finite() && y[i].is_finite())
        .count();
    let mut pts = Vec::with_capacity(max_pts);
    let mut idxs = Vec::with_capacity(max_pts);
    for idx in sampled_indices(n, max_pts) {
        if x[idx].is_finite() && y[idx].is_finite() {
            pts.push([x[idx], y[idx]]);
            idxs.push(idx);
        }
    }
    (pts, Some(idxs), Some(total_finite))
}

pub(super) fn make_hover_meta_xy(
    series_idx: usize,
    label: &Option<String>,
    color: String,
    x: &[f64],
    y: &[f64],
) -> SeriesHoverMeta {
    let n = x.len().min(y.len());
    let (points, point_indices, total_points) =
        sample_xy_pairs_with_indices(x, y, MAX_HOVER_POINTS);
    let orig_len = (n != points.len()).then_some(n);
    SeriesHoverMeta {
        series_idx,
        label: label.clone(),
        color,
        points,
        lonlat: None,
        point_indices,
        total_points,
        orig_len,
    }
}

pub(super) fn extract_2d_hover_series(
    spec: &FigureSpec,
    series_idx: usize,
    series: &SeriesSpec,
    theme: &Theme,
) -> Result<Option<SeriesHoverMeta>, WasmError> {
    let meta = match series {
        SeriesSpec::Line {
            x, y, label, color, ..
        } => Some(make_hover_meta_xy(
            series_idx,
            label,
            color.to_svg_rgb(),
            x,
            y,
        )),
        SeriesSpec::Scatter {
            x,
            y,
            label,
            color,
            source_len,
            source_indices,
            ..
        } => {
            let mut meta = make_hover_meta_xy(series_idx, label, color.to_svg_rgb(), x, y);
            if let Some(src_idxs) = source_indices {
                let mapped: Vec<usize> = match meta.point_indices {
                    Some(local_idxs) => local_idxs
                        .into_iter()
                        .map(|i| src_idxs.get(i).copied().unwrap_or(i))
                        .collect(),
                    None => (0..meta.points.len())
                        .map(|i| src_idxs.get(i).copied().unwrap_or(i))
                        .collect(),
                };
                meta.point_indices = Some(mapped);
            }
            let eff_orig_len = source_len.unwrap_or_else(|| x.len().min(y.len()));
            meta.orig_len = (eff_orig_len != meta.points.len()).then_some(eff_orig_len);
            Some(meta)
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            horizontal,
            color,
            label,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let mut pts = Vec::with_capacity(n.min(MAX_HOVER_POINTS));
            let mut idxs = Vec::with_capacity(n.min(MAX_HOVER_POINTS));
            let ids = sampled_indices(n, MAX_HOVER_POINTS);
            let mut skipped = n > MAX_HOVER_POINTS;
            for i in ids {
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                let top = b + heights[i];
                let p = positions[i];
                if p.is_finite() && top.is_finite() {
                    pts.push(if *horizontal { [top, p] } else { [p, top] });
                    idxs.push(i);
                } else {
                    skipped = true;
                }
            }
            let orig_len = (n != pts.len()).then_some(n);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: skipped.then_some(idxs),
                total_points: skipped.then_some(n),
                orig_len,
            })
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            label,
            ..
        } => {
            let hist = compute_histogram(values, *bins, *range, *density, *cumulative);
            let mut pts = Vec::with_capacity(hist.counts.len());
            for (i, &v) in hist.counts.iter().enumerate() {
                let c = 0.5 * (hist.edges[i] + hist.edges[i + 1]);
                if c.is_finite() && v.is_finite() {
                    pts.push(if *horizontal { [v, c] } else { [c, v] });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: None,
                total_points: None,
                orig_len: None,
            })
        }
        SeriesSpec::BoxPlot {
            groups,
            positions,
            horizontal,
            color,
            label,
            ..
        } => {
            let mut pts = Vec::with_capacity(groups.len());
            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let stats = compute_box_stats(&g.values);
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                if pos.is_finite() && stats.median.is_finite() {
                    pts.push(if *horizontal {
                        [stats.median, pos]
                    } else {
                        [pos, stats.median]
                    });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: None,
                total_points: None,
                orig_len: None,
            })
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            horizontal,
            color,
            label,
            ..
        } => {
            let mut pts = Vec::with_capacity(groups.len());
            for (i, g) in groups.iter().enumerate() {
                if !g.values.iter().any(|v| v.is_finite()) {
                    continue;
                }
                let stats = compute_violin_stats(&g.values, 64);
                let pos = positions.get(i).copied().unwrap_or(i as f64);
                if pos.is_finite() && stats.box_stats.median.is_finite() {
                    pts.push(if *horizontal {
                        [stats.box_stats.median, pos]
                    } else {
                        [pos, stats.box_stats.median]
                    });
                }
            }
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: color.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: None,
                total_points: None,
                orig_len: None,
            })
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            label,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let mut ym = Vec::with_capacity(n);
            for i in 0..n {
                ym.push(0.5 * (y1[i] + y2[i]));
            }
            Some(make_hover_meta_xy(
                series_idx,
                label,
                color.to_svg_rgb(),
                x,
                &ym,
            ))
        }
        SeriesSpec::ErrorBar {
            x, y, color, label, ..
        }
        | SeriesSpec::Quiver {
            x, y, color, label, ..
        }
        | SeriesSpec::Barbs {
            x, y, color, label, ..
        } => Some(make_hover_meta_xy(
            series_idx,
            label,
            color.to_svg_rgb(),
            x,
            y,
        )),
        SeriesSpec::TriColor {
            x,
            y,
            colormap,
            label,
            ..
        }
        | SeriesSpec::TriContour {
            x,
            y,
            colormap,
            label,
            ..
        } => {
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            Some(make_hover_meta_xy(
                series_idx,
                label,
                col.to_svg_rgb(),
                x,
                y,
            ))
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            label,
            ..
        } => {
            let cells = compute_hexbin(x, y, *gridsize);
            let total_cells = cells.len();
            let ids = sampled_indices(total_cells, MAX_HOVER_POINTS);
            let mut pts = Vec::with_capacity(ids.len());
            let mut idxs = Vec::with_capacity(ids.len());
            let mut skipped = total_cells > MAX_HOVER_POINTS;
            for i in ids {
                let c = &cells[i];
                if c.cx.is_finite() && c.cy.is_finite() {
                    pts.push([c.cx, c.cy]);
                    idxs.push(i);
                } else {
                    skipped = true;
                }
            }
            let col = spec.resolve_colormap(colormap)?.sample(0.6);
            let orig_len = (total_cells != pts.len()).then_some(total_cells);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: col.to_svg_rgb(),
                points: pts,
                lonlat: None,
                point_indices: skipped.then_some(idxs),
                total_points: skipped.then_some(total_cells),
                orig_len,
            })
        }
        SeriesSpec::Stem {
            x,
            y,
            line_color,
            marker_color,
            label,
            ..
        } => {
            let col = if marker_color.a > 0.0 {
                *marker_color
            } else {
                *line_color
            };
            Some(make_hover_meta_xy(
                series_idx,
                label,
                col.to_svg_rgb(),
                x,
                y,
            ))
        }
        SeriesSpec::StreamPlot {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            label,
            ..
        } => {
            let streamlines = compute_streamlines(x, y, u, v, *nrows, *ncols, *density);
            let total_pts: usize = streamlines.iter().map(|s| s.points.len()).sum();
            let mut all_pts = Vec::with_capacity(total_pts.min(MAX_HOVER_POINTS));
            let mut idxs = Vec::with_capacity(total_pts.min(MAX_HOVER_POINTS));
            let sampled = total_pts > MAX_HOVER_POINTS;
            if !sampled {
                for sl in &streamlines {
                    for &[px, py] in &sl.points {
                        if px.is_finite() && py.is_finite() {
                            all_pts.push([px, py]);
                        }
                    }
                }
            } else {
                let mut flat = Vec::with_capacity(total_pts);
                for sl in &streamlines {
                    flat.extend_from_slice(&sl.points);
                }
                for idx in sampled_indices(flat.len(), MAX_HOVER_POINTS) {
                    let [px, py] = flat[idx];
                    if px.is_finite() && py.is_finite() {
                        all_pts.push([px, py]);
                        idxs.push(idx);
                    }
                }
            }
            let resolved_color = if let Some(c) = color {
                *c
            } else if let Some(name) = colormap.as_deref() {
                spec.resolve_colormap(name)?.sample(0.5)
            } else {
                theme.cycle.color_at(0)
            };
            let orig_len = (total_pts != all_pts.len()).then_some(total_pts);
            Some(SeriesHoverMeta {
                series_idx,
                label: label.clone(),
                color: resolved_color.to_svg_rgb(),
                points: all_pts,
                lonlat: None,
                point_indices: sampled.then_some(idxs),
                total_points: sampled.then_some(total_pts),
                orig_len,
            })
        }
        SeriesSpec::Pie { .. }
        | SeriesSpec::Image { .. }
        | SeriesSpec::GeoRaster { .. }
        | SeriesSpec::QuadMesh { .. }
        | SeriesSpec::GeoMesh { .. }
        | SeriesSpec::Contour { .. }
        | SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. }
        | SeriesSpec::DisplayList { .. }
        | SeriesSpec::Layer(_) => None,
    };
    Ok(meta)
}

pub(super) fn extract_legend_bindings(spec: &FigureSpec, layout: &LayoutResult) -> Vec<LegendMeta> {
    let non_empty_legend_guides: Vec<&GuideSpec> = spec
        .guides
        .iter()
        .filter(|g| match g {
            GuideSpec::Legend { entries, title, .. } => !entries.is_empty() || title.is_some(),
            GuideSpec::Colorbar { .. } => false,
        })
        .collect();

    layout
        .legends
        .iter()
        .enumerate()
        .map(|(legend_idx, leg)| {
            let target = non_empty_legend_guides
                .get(legend_idx)
                .and_then(|g| match g {
                    GuideSpec::Legend { target, .. } => Some(target),
                    GuideSpec::Colorbar { .. } => None,
                });

            let items = leg
                .items
                .iter()
                .enumerate()
                .map(|(item_idx, item)| {
                    let targets =
                        find_matching_series(spec, target, &item.entry.label, item.entry.color);
                    LegendItemMeta {
                        item_idx,
                        label: item.entry.label.clone(),
                        color: item.entry.color.to_svg_rgb(),
                        targets,
                    }
                })
                .collect();

            LegendMeta { legend_idx, items }
        })
        .collect()
}

pub(super) fn collect_search_axes<'a>(ax: &'a AxesSpec, out: &mut Vec<&'a AxesSpec>) {
    out.push(ax);
    if let Some(tx) = ax.twin_x.as_deref() {
        out.push(tx);
    }
    if let Some(ty) = ax.twin_y.as_deref() {
        out.push(ty);
    }
    for p in &ax.panels {
        collect_search_axes(&p.axes, out);
    }
    for ins in &ax.insets {
        collect_search_axes(&ins.axes, out);
    }
}

pub(super) fn find_matching_series(
    spec: &FigureSpec,
    target: Option<&GuideTarget>,
    label: &str,
    color: Color,
) -> Vec<SeriesTargetMeta> {
    let mut candidate_axes: Vec<&AxesSpec> = Vec::new();
    match target {
        Some(GuideTarget::Axes(id)) => {
            if let Some(ax) = spec.axes_ref(*id) {
                candidate_axes.push(ax);
            }
        }
        Some(GuideTarget::GridSpan {
            row_start,
            row_end,
            col_start,
            col_end,
        }) => {
            for ax in &spec.axes {
                if ax.cell.row >= *row_start
                    && ax.cell.row <= *row_end
                    && ax.cell.col >= *col_start
                    && ax.cell.col <= *col_end
                {
                    candidate_axes.push(ax);
                }
            }
        }
        Some(GuideTarget::Figure) | None => {
            candidate_axes.extend(spec.axes.iter());
        }
    }

    let target_rgb = color.to_svg_rgb();
    let mut exact = Vec::new();
    let mut label_only = Vec::new();

    for ax in candidate_axes {
        let mut search_axes: Vec<&AxesSpec> = Vec::new();
        collect_search_axes(ax, &mut search_axes);
        for sax in search_axes {
            for (series_idx, s) in sax.series.iter().enumerate() {
                if s.label() == Some(label) {
                    let st = SeriesTargetMeta {
                        axes_id: sax.id,
                        series_idx,
                    };
                    if let Some(entry) = s.legend_entry()
                        && entry.color.to_svg_rgb() == target_rgb
                    {
                        exact.push(st);
                    } else {
                        label_only.push(SeriesTargetMeta {
                            axes_id: sax.id,
                            series_idx,
                        });
                    }
                }
            }
        }
    }

    if !exact.is_empty() { exact } else { label_only }
}
