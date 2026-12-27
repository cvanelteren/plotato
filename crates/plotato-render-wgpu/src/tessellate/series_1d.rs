//! 1D & categorical 2D series tessellation: lines, scatter, bars, distributions, fills, errorbars.

use plotato_core::{
    BoxGroupData, ColorNorm, SeriesSpec, StepMode, ViolinGroupData, compute_box_stats,
    compute_histogram, compute_violin_stats,
};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, Theme, pt_to_px};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate_v2;
use crate::tessellate_v3;

use super::series_2d::{
    tessellate_contour, tessellate_geo_mesh_2d, tessellate_geo_raster, tessellate_image,
    tessellate_quadmesh, tessellate_quiver,
};
use super::{
    DataMapper2D, MeshBuilder2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax,
};

pub(crate) fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::GeoMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

pub(super) fn tessellate_series_2d(
    sb: &mut SceneBuilder<'_>,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let theme = sb.theme;
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            step,
            ..
        } => {
            tessellate_line(
                sb,
                x,
                y,
                *color,
                *linewidth,
                *linestyle,
                dash_pattern.as_deref(),
                *dash_offset,
                *capstyle,
                *marker,
                *markersize,
                *markerfacecolor,
                *markeredgecolor,
                *markeredgewidth,
                *alpha,
                *step,
                mapper,
            );
        }
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            tessellate_scatter(
                sb,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                color_norm,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            horizontal,
            color,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            tessellate_bar(
                &mut sb.b2,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *horizontal,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
            );
        }
        SeriesSpec::Histogram {
            values,
            bins,
            range,
            density,
            cumulative,
            horizontal,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            tessellate_histogram(
                &mut sb.b2,
                values,
                *bins,
                *range,
                *density,
                *cumulative,
                *horizontal,
                *color,
                *edgecolor,
                *alpha,
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
            );
        }
        SeriesSpec::BoxPlot {
            groups,
            positions,
            width,
            horizontal,
            show_fliers,
            show_means,
            color,
            edgecolor,
            alpha,
            hatch,
            ..
        } => {
            tessellate_boxplot(
                &mut sb.b2,
                groups,
                positions,
                *width,
                *horizontal,
                *show_fliers,
                *show_means,
                *color,
                *edgecolor,
                *alpha,
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
            );
        }
        SeriesSpec::ViolinPlot {
            groups,
            positions,
            width,
            horizontal,
            side,
            show_box,
            show_median,
            color,
            edgecolor,
            alpha,
            ..
        } => {
            tessellate_violinplot(
                &mut sb.b2,
                groups,
                positions,
                *width,
                *horizontal,
                *side,
                *show_box,
                *show_median,
                *color,
                *edgecolor,
                *alpha,
                mapper,
                theme,
            );
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            tessellate_fill_between(
                &mut sb.b2,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                tessellate_v3::effective_hatch(*hatch, default_hatch),
                mapper,
                theme,
            );
        }
        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            xerr_low,
            yerr_low,
            color,
            ecolor,
            linewidth,
            elinewidth,
            capsize,
            capthick,
            marker,
            markersize,
            alpha,
            ..
        } => {
            tessellate_errorbar(
                &mut sb.b2,
                x,
                y,
                xerr.as_deref(),
                yerr.as_deref(),
                xerr_low.as_deref(),
                yerr_low.as_deref(),
                *color,
                *ecolor,
                *linewidth,
                *elinewidth,
                *capsize,
                *capthick,
                *marker,
                *markersize,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha,
            ..
        } => {
            tessellate_image(
                sb,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *origin_lower,
                *interpolation,
                *alpha,
                mapper,
            )?;
        }
        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            source_crs,
            affine,
            ..
        } => {
            tessellate_geo_raster(
                sb,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *interpolation,
                *alpha,
                *source_crs,
                *affine,
                mapper,
            )?;
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            z,
            nrows,
            ncols,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            tessellate_quadmesh(
                sb, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, color_norm,
                *alpha, *edgecolor, *linewidth, mapper,
            )?;
        }
        SeriesSpec::GeoMesh {
            lons,
            lats,
            cell_offsets,
            values,
            colormap,
            vmin,
            vmax,
            alpha,
            edgecolor,
            linewidth,
            ..
        } => {
            tessellate_geo_mesh_2d(
                sb,
                lons,
                lats,
                cell_offsets,
                values,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *alpha,
                *edgecolor,
                *linewidth,
                mapper,
            )?;
        }
        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            linestyles,
            alpha,
            ..
        } => {
            let fast_lod = !sb.options.msaa;
            tessellate_contour(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                z,
                *nrows,
                *ncols,
                levels,
                *filled,
                *extend,
                colormap,
                *vmin,
                *vmax,
                color_norm,
                *linewidth,
                linestyles.as_deref(),
                *alpha,
                fast_lod,
                mapper,
            )?;
        }
        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            tessellate_quiver(
                &mut sb.b2,
                x,
                y,
                u,
                v,
                *color,
                *scale,
                *linewidth,
                *head_length,
                *head_width,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            norm,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_hexbin(
                &mut sb.b2, sb.spec, x, y, *gridsize, colormap, *vmin, *vmax, norm, *alpha, mapper,
            )?;
        }
        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_stem(
                sb,
                x,
                y,
                *baseline,
                *line_color,
                *marker_color,
                *linewidth,
                *markersize,
                *alpha,
                mapper,
            );
        }
        SeriesSpec::Pie {
            values,
            labels,
            colors,
            explode,
            start_angle_deg,
            show_pct,
            alpha,
            ..
        } => {
            tessellate_v2::tessellate_pie(
                sb,
                values,
                labels,
                colors,
                explode,
                *start_angle_deg,
                *show_pct,
                *alpha,
                mapper,
            );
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
            linewidth,
            arrow_size,
            alpha,
            vmin,
            vmax,
            linewidth_range,
            linewidth_field,
            ..
        } => {
            tessellate_v2::tessellate_streamplot(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                u,
                v,
                *nrows,
                *ncols,
                *density,
                *color,
                colormap.as_deref(),
                *linewidth,
                *arrow_size,
                *alpha,
                *vmin,
                *vmax,
                *linewidth_range,
                linewidth_field.as_deref(),
                color_norm,
                mapper,
                theme,
            )?;
        }
        SeriesSpec::Barbs {
            x,
            y,
            u,
            v,
            color,
            length_pt,
            linewidth,
            alpha,
            increments,
            flip_barb,
            c_values,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            tessellate_v3::tessellate_barbs(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                u,
                v,
                *color,
                *length_pt,
                *linewidth,
                *alpha,
                *increments,
                flip_barb.as_ref(),
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                color_norm,
                mapper,
            );
        }
        SeriesSpec::TriColor {
            x,
            y,
            z,
            triangles,
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            tessellate_v3::tessellate_tricolor(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                z,
                triangles.as_deref(),
                colormap,
                *vmin,
                *vmax,
                *edgecolor,
                *edgewidth,
                *alpha,
                color_norm,
                mapper,
            )?;
        }
        SeriesSpec::TriContour {
            x,
            y,
            z,
            triangles,
            levels,
            filled,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            tessellate_v3::tessellate_tricontour(
                &mut sb.b2,
                sb.spec,
                x,
                y,
                z,
                triangles.as_deref(),
                levels,
                *filled,
                colormap,
                *vmin,
                *vmax,
                *linewidth,
                *alpha,
                color_norm,
                mapper,
            )?;
        }
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {}
    }
    Ok(())
}

/// Exact screen-space min/max line decimation for monotonic-x finite data.
///
/// Buckets points into integer pixel columns (`0..plot_width_px`) and emits at most
/// `[first, min_y, max_y, last]` per non-empty column, preserving every peak/trough.
pub(crate) fn decimate_line_minmax(
    x: &[f64],
    y: &[f64],
    mapper: &DataMapper2D<'_>,
    dpi: f64,
) -> Option<Vec<(f64, f64)>> {
    let n = x.len().min(y.len());
    let pb = mapper.plot_box;
    if n < 2 || !pb.width.is_finite() || pb.width <= 0.0 || !dpi.is_finite() || dpi <= 0.0 {
        return None;
    }
    let plot_width_px = pt_to_px(pb.width, dpi).ceil().max(1.0) as usize;
    if n <= 2 * plot_width_px {
        return None;
    }

    let mut non_dec = true;
    let mut non_inc = true;
    let mut prev_x = x[0];
    if !prev_x.is_finite() || !y[0].is_finite() {
        return None;
    }
    for i in 1..n {
        let xi = x[i];
        let yi = y[i];
        if !xi.is_finite() || !yi.is_finite() {
            return None;
        }
        if xi < prev_x {
            non_dec = false;
        }
        if xi > prev_x {
            non_inc = false;
        }
        if !non_dec && !non_inc {
            return None;
        }
        prev_x = xi;
    }

    #[derive(Clone, Copy)]
    struct Bucket {
        first: (f64, f64),
        min_y: (f64, f64),
        max_y: (f64, f64),
        last: (f64, f64),
        min_idx: usize,
        max_idx: usize,
        count: u32,
    }

    let mut buckets = vec![
        Bucket {
            first: (0.0, 0.0),
            min_y: (0.0, 0.0),
            max_y: (0.0, 0.0),
            last: (0.0, 0.0),
            min_idx: 0,
            max_idx: 0,
            count: 0,
        };
        plot_width_px
    ];

    let px_ascending = (non_dec && !mapper.invert_x) || (non_inc && mapper.invert_x && !non_dec);
    let mut left_anchor: Option<(f64, f64)> = None;
    let mut right_anchor: Option<(f64, f64)> = None;

    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            return None;
        };
        if px < pb.x {
            if px_ascending || left_anchor.is_none() {
                left_anchor = Some((px, py));
            }
        } else if px >= pb.x + pb.width {
            if !px_ascending || right_anchor.is_none() {
                right_anchor = Some((px, py));
            }
        } else {
            let col = (((px - pb.x) / pb.width) * plot_width_px as f64)
                .floor()
                .clamp(0.0, (plot_width_px - 1) as f64) as usize;
            let b = &mut buckets[col];
            if b.count == 0 {
                b.first = (px, py);
                b.min_y = (px, py);
                b.max_y = (px, py);
                b.last = (px, py);
                b.min_idx = i;
                b.max_idx = i;
                b.count = 1;
            } else {
                if py < b.min_y.1 {
                    b.min_y = (px, py);
                    b.min_idx = i;
                }
                if py > b.max_y.1 {
                    b.max_y = (px, py);
                    b.max_idx = i;
                }
                b.last = (px, py);
                b.count += 1;
            }
        }
    }

    let mut out = Vec::with_capacity(plot_width_px * 4 + 2);
    let push_dedup = |out: &mut Vec<(f64, f64)>, pt: (f64, f64)| {
        if out
            .last()
            .is_none_or(|&prev| (prev.0 - pt.0).abs() > 1e-9 || (prev.1 - pt.1).abs() > 1e-9)
        {
            out.push(pt);
        }
    };
    let emit_bucket = |out: &mut Vec<(f64, f64)>, b: &Bucket| {
        if b.count == 0 {
            return;
        }
        push_dedup(out, b.first);
        if b.count >= 3 {
            if b.min_idx <= b.max_idx {
                push_dedup(out, b.min_y);
                push_dedup(out, b.max_y);
            } else {
                push_dedup(out, b.max_y);
                push_dedup(out, b.min_y);
            }
        }
        if b.count >= 2 {
            push_dedup(out, b.last);
        }
    };

    if px_ascending {
        if let Some(la) = left_anchor {
            push_dedup(&mut out, la);
        }
        for b in &buckets {
            emit_bucket(&mut out, b);
        }
        if let Some(ra) = right_anchor {
            push_dedup(&mut out, ra);
        }
    } else {
        if let Some(ra) = right_anchor {
            push_dedup(&mut out, ra);
        }
        for b in buckets.iter().rev() {
            emit_bucket(&mut out, b);
        }
        if let Some(la) = left_anchor {
            push_dedup(&mut out, la);
        }
    }

    Some(out)
}

#[allow(clippy::too_many_arguments)]
fn tessellate_line(
    sb: &mut SceneBuilder<'_>,
    x: &[f64],
    y: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    capstyle: Option<plotato_style::LineCap>,
    marker: MarkerShape,
    markersize: f64,
    markerfacecolor: Option<Color>,
    markeredgecolor: Option<Color>,
    markeredgewidth: Option<f64>,
    alpha: f32,
    step: StepMode,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let line_col = color_to_arr(color, alpha);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && line_col[3] > 0.0 {
        if sb.options.decimate_lines
            && step == StepMode::None
            && let Some(decimated) = decimate_line_minmax(x, y, mapper, sb.options.dpi)
        {
            if decimated.len() >= 2 {
                sb.b2.push_polyline_styled(
                    &decimated,
                    linewidth,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                    capstyle,
                    line_col,
                );
            }
        } else if sb.options.decimate_lines && step == StepMode::None && n > 4000 {
            // Fast path for large non-monotonic polylines: cull off-screen segments and thin
            // consecutive sub-pixel points (< 0.45 pt) while preserving visual silhouette.
            let pb = mapper.plot_box;
            let pad = linewidth.max(2.0);
            let min_x = pb.x - pad;
            let max_x = pb.right() + pad;
            let min_y = pb.y - pad;
            let max_y = pb.bottom() + pad;
            let mut run: Vec<(f64, f64)> = Vec::new();
            let mut prev_pt: Option<(f64, f64)> = None;
            let mut prev_in = false;
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    let cur_in = px >= min_x && px <= max_x && py >= min_y && py <= max_y;
                    if let Some((ax, ay)) = prev_pt {
                        let seg_visible = cur_in
                            || prev_in
                            || !(ax.max(px) < min_x
                                || ax.min(px) > max_x
                                || ay.max(py) < min_y
                                || ay.min(py) > max_y);
                        if seg_visible {
                            if run.is_empty() {
                                run.push((ax, ay));
                                run.push((px, py));
                            } else if let Some(&(lx, ly)) = run.last()
                                && ((px - lx).abs() + (py - ly).abs() >= 0.45 || !cur_in)
                            {
                                run.push((px, py));
                            }
                        } else if run.len() >= 2 {
                            sb.b2.push_polyline_styled(
                                &run,
                                linewidth,
                                linestyle,
                                dash_pattern,
                                dash_offset,
                                capstyle,
                                line_col,
                            );
                            run.clear();
                        } else {
                            run.clear();
                        }
                    } else if cur_in {
                        run.push((px, py));
                    }
                    prev_pt = Some((px, py));
                    prev_in = cur_in;
                } else {
                    if run.len() >= 2 {
                        sb.b2.push_polyline_styled(
                            &run,
                            linewidth,
                            linestyle,
                            dash_pattern,
                            dash_offset,
                            capstyle,
                            line_col,
                        );
                    }
                    run.clear();
                    prev_pt = None;
                    prev_in = false;
                }
            }
            if run.len() >= 2 {
                sb.b2.push_polyline_styled(
                    &run,
                    linewidth,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                    capstyle,
                    line_col,
                );
            }
        } else {
            let mut run: Vec<(f64, f64)> = Vec::new();
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    if let Some(&(ax, ay)) = run.last() {
                        match step {
                            StepMode::None => run.push((px, py)),
                            StepMode::Pre => {
                                run.push((ax, py));
                                run.push((px, py));
                            }
                            StepMode::Post => {
                                run.push((px, ay));
                                run.push((px, py));
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                run.push((mx, ay));
                                run.push((mx, py));
                                run.push((px, py));
                            }
                        }
                    } else {
                        run.push((px, py));
                    }
                } else if !run.is_empty() {
                    sb.b2.push_polyline_styled(
                        &run,
                        linewidth,
                        linestyle,
                        dash_pattern,
                        dash_offset,
                        capstyle,
                        line_col,
                    );
                    run.clear();
                }
            }
            if !run.is_empty() {
                sb.b2.push_polyline_styled(
                    &run,
                    linewidth,
                    linestyle,
                    dash_pattern,
                    dash_offset,
                    capstyle,
                    line_col,
                );
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let m_fill = markerfacecolor.unwrap_or(color);
        let m_edge = markeredgecolor.filter(|ec| ec.a > 0.0);
        let m_ew = match (m_edge, markeredgewidth) {
            (Some(_), Some(w)) if w.is_finite() && w >= 0.0 => w,
            (Some(_), _) => sb.theme.patch_linewidth.max(0.8),
            (None, _) => 0.0,
        };
        if sb.options.instanced_markers
            && let Some(shape_id) = marker_shape_id(marker)
        {
            let inst_start = sb.marker_instances.len() as u32;
            let raw_fill = color_to_arr(m_fill, alpha);
            let edge = m_edge.map(|ec| color_to_arr(ec, alpha)).unwrap_or([0.0; 4]);
            let fill = if marker.is_stroke_only() && edge[3] > 0.0 {
                edge
            } else {
                raw_fill
            };
            let rad = (0.5 * markersize) as f32;
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.marker_instances.push(MarkerInstance {
                        cx: px as f32,
                        cy: py as f32,
                        radius: rad,
                        shape_id,
                        fill_color: fill,
                        edge_color: edge,
                        edge_width: m_ew as f32,
                    });
                }
            }
            let inst_end = sb.marker_instances.len() as u32;
            sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
        } else {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    sb.b2
                        .push_marker(marker, px, py, markersize, m_fill, m_edge, m_ew, alpha);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_scatter(
    sb: &mut SceneBuilder<'_>,
    x: &[f64],
    y: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    color_norm: &ColorNorm,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), WgpuError> {
    if marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let theme = sb.theme;
    let cmap_ctx = if let Some(cv) = c_values {
        let cmap = resolve_cmap(sb.spec, colormap.unwrap_or(&theme.cmap_sequential));
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;

    if sb.options.instanced_markers
        && let Some(shape_id) = marker_shape_id(marker)
    {
        let inst_start = sb.marker_instances.len() as u32;
        let explicit_ec = edgecolor
            .map(|ec| color_to_arr(ec, alpha))
            .filter(|arr| arr[3] > 0.0);
        let ec_arr = explicit_ec
            .filter(|_| edgewidth.is_finite() && edgewidth > 0.0)
            .unwrap_or([0.0; 4]);
        let ew = if ec_arr[3] > 0.0 {
            edgewidth as f32
        } else {
            0.0
        };
        let pb = mapper.plot_box;
        for i in 0..n {
            let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
                continue;
            };
            let area = if sizes.is_empty() {
                default_area
            } else if sizes.len() == 1 {
                sizes[0]
            } else {
                sizes.get(i).copied().unwrap_or(default_area)
            };
            if !area.is_finite() || area <= 0.0 {
                continue;
            }
            let rad = 0.5 * area.sqrt();
            if px + rad + edgewidth < pb.x
                || px - rad - edgewidth > pb.right()
                || py + rad + edgewidth < pb.y
                || py - rad - edgewidth > pb.bottom()
            {
                continue;
            }
            let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                let v = cv.get(i).copied().unwrap_or(f64::NAN);
                if !v.is_finite() {
                    continue;
                }
                cmap.sample(color_norm.normalize(v, lo, hi))
            } else {
                color
            };
            let raw_fill = color_to_arr(pt_col, alpha);
            let fill = if marker.is_stroke_only()
                && let Some(ec) = explicit_ec
            {
                ec
            } else {
                raw_fill
            };
            if fill[3] <= 0.0 && ec_arr[3] <= 0.0 {
                continue;
            }
            sb.marker_instances.push(MarkerInstance {
                cx: px as f32,
                cy: py as f32,
                radius: rad as f32,
                shape_id,
                fill_color: fill,
                edge_color: ec_arr,
                edge_width: ew,
            });
        }
        let inst_end = sb.marker_instances.len() as u32;
        sb.push_marker_instances(Some(mapper.plot_box), inst_start, inst_end);
        return Ok(());
    }

    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let area = if sizes.is_empty() {
            default_area
        } else if sizes.len() == 1 {
            sizes[0]
        } else {
            sizes.get(i).copied().unwrap_or(default_area)
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let diam = area.sqrt();
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        sb.b2
            .push_marker(marker, px, py, diam, pt_col, edgecolor, edgewidth, alpha);
    }
    Ok(())
}

fn map_val_with_log_base_fallback(v: f64, mapper: &DataMapper2D<'_>, is_x: bool) -> f64 {
    let mapped = if is_x {
        mapper.map_x(v)
    } else {
        mapper.map_y(v)
    };
    if mapped.is_finite() {
        return mapped;
    }
    if v == 0.0 {
        if is_x {
            if mapper.invert_x {
                mapper.plot_box.right()
            } else {
                mapper.plot_box.x
            }
        } else if mapper.invert_y {
            mapper.plot_box.y
        } else {
            mapper.plot_box.bottom()
        }
    } else {
        f64::NAN
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_bar(
    b2: &mut MeshBuilder2D,
    positions: &[f64],
    heights: &[f64],
    bottoms: Option<&[f64]>,
    width: f64,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let n = positions.len().min(heights.len());
    if n == 0 || !width.is_finite() || width == 0.0 {
        return;
    }
    let half_w = 0.5 * width.abs();
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = tessellate_v3::resolve_hatch_color(color, edgecolor, theme, alpha);

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x(pos - half_w),
                map_val_with_log_base_fallback(b, mapper, false),
                mapper.map_x(pos + half_w),
                mapper.map_y(b + h),
            )
        } else {
            (
                map_val_with_log_base_fallback(b, mapper, true),
                mapper.map_y(pos - half_w),
                mapper.map_x(b + h),
                mapper.map_y(pos + half_w),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        b2.push_rect(rx, ry, rw, rh, fill_col);
        if !hatch.is_none() {
            tessellate_v3::push_hatch_rect(b2, rx, ry, rw, rh, hatch, hatch_col);
        }
        if let Some(ec) = edge_col {
            b2.push_rect_outline(rx, ry, rw, rh, edgewidth, ec);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_histogram(
    b2: &mut MeshBuilder2D,
    values: &[f64],
    bins: usize,
    range: Option<(f64, f64)>,
    density: bool,
    cumulative: bool,
    horizontal: bool,
    color: Color,
    edgecolor: Option<Color>,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = tessellate_v3::resolve_hatch_color(color, edgecolor, theme, alpha);
    let edgewidth = theme.patch_linewidth;

    for (i, &c) in hist.counts.iter().enumerate() {
        let e0 = hist.edges[i];
        let e1 = hist.edges[i + 1];
        if !e0.is_finite() || !e1.is_finite() || !c.is_finite() {
            continue;
        }
        let (cx0, cy0, cx1, cy1) = if !horizontal {
            (
                mapper.map_x(e0),
                map_val_with_log_base_fallback(0.0, mapper, false),
                mapper.map_x(e1),
                mapper.map_y(c),
            )
        } else {
            (
                map_val_with_log_base_fallback(0.0, mapper, true),
                mapper.map_y(e0),
                mapper.map_x(c),
                mapper.map_y(e1),
            )
        };
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();
        b2.push_rect(rx, ry, rw, rh, fill_col);
        if !hatch.is_none() {
            tessellate_v3::push_hatch_rect(b2, rx, ry, rw, rh, hatch, hatch_col);
        }
        if let Some(ec) = edge_col {
            b2.push_rect_outline(rx, ry, rw, rh, edgewidth, ec);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_boxplot(
    b2: &mut MeshBuilder2D,
    groups: &[BoxGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    show_fliers: bool,
    show_means: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    if groups.is_empty() || !width.is_finite() || width == 0.0 {
        return;
    }
    let hw = 0.5 * width.abs();
    let cw = 0.25 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let median_w = (stroke_w * 1.8).max(1.3);
    let fill_col = color_to_arr(color, alpha);
    let edge_col = color_to_arr(edgecolor, alpha);
    let hatch_col = tessellate_v3::resolve_hatch_color(color, Some(edgecolor), theme, alpha);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_box_stats(&group.values);
        let map_pv = |p: f64, v: f64| -> Option<(f64, f64)> {
            if horizontal {
                mapper.map_point(v, p)
            } else {
                mapper.map_point(p, v)
            }
        };

        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.min_whisker), map_pv(pos, stats.q1))
        {
            b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.q3), map_pv(pos, stats.max_whisker))
        {
            b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
        }
        for &wval in &[stats.min_whisker, stats.max_whisker] {
            if let (Some((x0, y0)), Some((x1, y1))) =
                (map_pv(pos - cw, wval), map_pv(pos + cw, wval))
            {
                b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
            }
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos - hw, stats.q1), map_pv(pos + hw, stats.q3))
        {
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs();
            let rh = (y1 - y0).abs();
            b2.push_rect(rx, ry, rw, rh, fill_col);
            if !hatch.is_none() {
                tessellate_v3::push_hatch_rect(b2, rx, ry, rw, rh, hatch, hatch_col);
            }
            b2.push_rect_outline(rx, ry, rw, rh, stroke_w, edge_col);
        }
        if let (Some((x0, y0)), Some((x1, y1))) = (
            map_pv(pos - hw, stats.median),
            map_pv(pos + hw, stats.median),
        ) {
            b2.push_line_segment(x0, y0, x1, y1, median_w, edge_col);
        }
        if show_means && let Some((mx, my)) = map_pv(pos, stats.mean) {
            b2.push_marker(
                MarkerShape::Diamond,
                mx,
                my,
                (theme.marker_size * 1.15).max(4.5),
                Color::WHITE,
                Some(edgecolor),
                stroke_w,
                alpha,
            );
        }
        if show_fliers {
            for &flier in &stats.fliers {
                if let Some((fx, fy)) = map_pv(pos, flier) {
                    b2.push_marker(
                        MarkerShape::Circle,
                        fx,
                        fy,
                        3.5,
                        Color::TRANSPARENT,
                        Some(edgecolor),
                        stroke_w,
                        alpha,
                    );
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_violinplot(
    b2: &mut MeshBuilder2D,
    groups: &[ViolinGroupData],
    positions: &[f64],
    width: f64,
    horizontal: bool,
    side: plotato_core::ViolinSide,
    show_box: bool,
    show_median: bool,
    color: Color,
    edgecolor: Color,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    if groups.is_empty() || !width.is_finite() || width == 0.0 {
        return;
    }
    let hw = 0.5 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let fill_col = color_to_arr(color, alpha);
    let edge_col = color_to_arr(edgecolor, alpha);

    for (i, group) in groups.iter().enumerate() {
        if !group.values.iter().any(|v| v.is_finite()) {
            continue;
        }
        let pos = positions.get(i).copied().unwrap_or(i as f64);
        if !pos.is_finite() {
            continue;
        }
        let stats = compute_violin_stats(&group.values, 64);
        if stats.grid.is_empty() || stats.grid.len() != stats.density.len() {
            continue;
        }
        let max_d = stats.density.iter().copied().fold(0.0_f64, f64::max);
        if max_d <= 0.0 || !max_d.is_finite() {
            continue;
        }

        let map_pv = |p: f64, v: f64| -> Option<(f64, f64)> {
            if horizontal {
                mapper.map_point(v, p)
            } else {
                mapper.map_point(p, v)
            }
        };

        let mut left_pts = Vec::with_capacity(stats.grid.len());
        let mut right_pts = Vec::with_capacity(stats.grid.len());
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()) {
            let off_lo = match side {
                plotato_core::ViolinSide::High => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::Low => (d / max_d) * hw,
            };
            let off_hi = match side {
                plotato_core::ViolinSide::Low => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::High => (d / max_d) * hw,
            };
            if let (Some(lp), Some(rp)) = (map_pv(pos - off_lo, g), map_pv(pos + off_hi, g)) {
                left_pts.push(lp);
                right_pts.push(rp);
            }
        }
        if left_pts.len() >= 2 {
            for k in 0..(left_pts.len() - 1) {
                b2.push_quad(
                    left_pts[k],
                    right_pts[k],
                    right_pts[k + 1],
                    left_pts[k + 1],
                    fill_col,
                );
            }
            if edge_col[3] > 0.0 && stroke_w > 0.0 {
                let mut outline = Vec::with_capacity(left_pts.len() * 2 + 1);
                outline.extend_from_slice(&right_pts);
                outline.extend(left_pts.iter().rev().copied());
                outline.push(right_pts[0]);
                b2.push_solid_polyline(&outline, stroke_w, edge_col);
            }
        }

        let bs = &stats.box_stats;
        let inner_hw = hw * 0.14;
        let (box_lo, box_hi, center_pos) = match side {
            plotato_core::ViolinSide::Both => (pos - inner_hw, pos + inner_hw, pos),
            plotato_core::ViolinSide::Low => (pos - inner_hw, pos, pos - 0.5 * inner_hw),
            plotato_core::ViolinSide::High => (pos, pos + inner_hw, pos + 0.5 * inner_hw),
        };
        if show_box {
            if let (Some((x0, y0)), Some((x1, y1))) = (
                map_pv(center_pos, bs.min_whisker),
                map_pv(center_pos, bs.max_whisker),
            ) {
                b2.push_line_segment(x0, y0, x1, y1, stroke_w, edge_col);
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(box_lo, bs.q1), map_pv(box_hi, bs.q3))
            {
                let (rx, ry, mut rw, mut rh) =
                    (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                let min_bar_px = 2.6;
                let (adj_rx, adj_ry) = if !horizontal && rw < min_bar_px {
                    let cx = rx + 0.5 * rw;
                    rw = min_bar_px;
                    (cx - 0.5 * rw, ry)
                } else if horizontal && rh < min_bar_px {
                    let cy = ry + 0.5 * rh;
                    rh = min_bar_px;
                    (rx, cy - 0.5 * rh)
                } else {
                    (rx, ry)
                };
                b2.push_rect(adj_rx, adj_ry, rw, rh, edge_col);
            }
        }
        if show_median && let Some((mx, my)) = map_pv(center_pos, bs.median) {
            b2.push_marker(
                MarkerShape::Circle,
                mx,
                my,
                3.6,
                Color::WHITE,
                Some(edgecolor),
                stroke_w,
                alpha,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn tessellate_fill_between(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y1: &[f64],
    y2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }
    let fill_col = color_to_arr(color, alpha);
    let edge_col = edgecolor.map(|ec| color_to_arr(ec, alpha));
    let hatch_col = tessellate_v3::resolve_hatch_color(color, edgecolor, theme, alpha);

    let mut top_run: Vec<(f64, f64)> = Vec::new();
    let mut bot_run: Vec<(f64, f64)> = Vec::new();

    let flush = |b2: &mut MeshBuilder2D, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            if fill_col[3] > 0.0 {
                for i in 0..(top.len() - 1) {
                    b2.push_quad(top[i], top[i + 1], bot[i + 1], bot[i], fill_col);
                }
            }
            if !hatch.is_none() {
                let mut poly = Vec::with_capacity(top.len() + bot.len());
                poly.extend_from_slice(top);
                poly.extend(bot.iter().rev().copied());
                tessellate_v3::push_hatch_polygon(b2, &poly, hatch, hatch_col);
            }
            if let Some(ec) = edge_col
                && edgewidth > 0.0
                && ec[3] > 0.0
            {
                b2.push_solid_polyline(top, edgewidth, ec);
                b2.push_solid_polyline(bot, edgewidth, ec);
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        if let (Some(p1), Some(p2)) = (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i]))
        {
            top_run.push(p1);
            bot_run.push(p2);
        } else {
            flush(b2, &mut top_run, &mut bot_run);
        }
    }
    flush(b2, &mut top_run, &mut bot_run);
}

#[allow(clippy::too_many_arguments)]
fn tessellate_errorbar(
    b2: &mut MeshBuilder2D,
    x: &[f64],
    y: &[f64],
    xerr: Option<&[f64]>,
    yerr: Option<&[f64]>,
    xerr_low: Option<&[f64]>,
    yerr_low: Option<&[f64]>,
    color: Color,
    ecolor: Option<Color>,
    linewidth: f64,
    elinewidth: Option<f64>,
    capsize: f64,
    capthick: Option<f64>,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let col = color_to_arr(color, alpha);
    let err_col = color_to_arr(ecolor.unwrap_or(color), alpha);
    let stem_lw = elinewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| linewidth.max(0.8));
    let cap_lw = capthick
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(stem_lw);

    if linewidth > 0.0 && col[3] > 0.0 {
        let mut run: Vec<(f64, f64)> = Vec::new();
        for i in 0..n {
            if let Some(p) = mapper.map_point(x[i], y[i]) {
                run.push(p);
            } else if run.len() >= 2 {
                b2.push_solid_polyline(&run, linewidth, col);
                run.clear();
            } else {
                run.clear();
            }
        }
        if run.len() >= 2 {
            b2.push_solid_polyline(&run, linewidth, col);
        }
    }

    if err_col[3] > 0.0 {
        for i in 0..n {
            let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
                continue;
            };
            let x_up = xerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let x_dn = match xerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => x_up,
            };
            if (x_up.is_some() || x_dn.is_some())
                && let (Some((x_lo, _)), Some((x_hi, _))) = (
                    mapper.map_point(x[i] - x_dn.unwrap_or(0.0), y[i]),
                    mapper.map_point(x[i] + x_up.unwrap_or(0.0), y[i]),
                )
            {
                if stem_lw > 0.0 {
                    b2.push_line_segment(x_lo, py, x_hi, py, stem_lw, err_col);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if x_dn.is_some() {
                        b2.push_line_segment(
                            x_lo,
                            py - capsize,
                            x_lo,
                            py + capsize,
                            cap_lw,
                            err_col,
                        );
                    }
                    if x_up.is_some() {
                        b2.push_line_segment(
                            x_hi,
                            py - capsize,
                            x_hi,
                            py + capsize,
                            cap_lw,
                            err_col,
                        );
                    }
                }
            }
            let y_up = yerr
                .and_then(|v| v.get(i).copied())
                .filter(|v| v.is_finite() && *v >= 0.0);
            let y_dn = match yerr_low {
                Some(v) => v.get(i).copied().filter(|d| d.is_finite() && *d >= 0.0),
                None => y_up,
            };
            if (y_up.is_some() || y_dn.is_some())
                && let (Some((_, y_lo)), Some((_, y_hi))) = (
                    mapper.map_point(x[i], y[i] - y_dn.unwrap_or(0.0)),
                    mapper.map_point(x[i], y[i] + y_up.unwrap_or(0.0)),
                )
            {
                if stem_lw > 0.0 {
                    b2.push_line_segment(px, y_lo, px, y_hi, stem_lw, err_col);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if y_dn.is_some() {
                        b2.push_line_segment(
                            px - capsize,
                            y_lo,
                            px + capsize,
                            y_lo,
                            cap_lw,
                            err_col,
                        );
                    }
                    if y_up.is_some() {
                        b2.push_line_segment(
                            px - capsize,
                            y_hi,
                            px + capsize,
                            y_hi,
                            cap_lw,
                            err_col,
                        );
                    }
                }
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                b2.push_marker(marker, px, py, markersize, color, None, 0.0, alpha);
            }
        }
    }
}
