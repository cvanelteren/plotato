//! 1D & categorical 2D series tessellation: lines, scatter, and shared mark dispatch.

use plotato_core::marks::lower_series_with_context;
use plotato_core::{ColorNorm, SeriesSpec, StepMode};
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, pt_to_px};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};
use crate::tessellate_v2;
use crate::tessellate_v3;

use super::series_2d::{
    tessellate_contour, tessellate_geo_mesh_2d, tessellate_geo_raster, tessellate_image,
    tessellate_quadmesh, tessellate_quiver,
};
use super::{DataMapper2D, SceneBuilder, color_to_arr, resolve_cmap, resolve_vmin_vmax};

pub(crate) use plotato_core::render_math::series_zorder;

pub(super) fn tessellate_series_2d(
    sb: &mut SceneBuilder<'_>,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let theme = sb.theme;
    let mut sink = super::sink::MeshSink {
        b2: &mut sb.b2,
        mapper,
        theme,
    };
    if lower_series_with_context(series, sb.spec, color_norm, default_hatch, theme, &mut sink)
        .map_err(|e| WgpuError::Device(e.to_string()))?
    {
        return Ok(());
    }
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
        SeriesSpec::DisplayList { display_list, .. } => {
            super::display_list::paint_display_list(sb, display_list, mapper, default_hatch)?;
        }
        SeriesSpec::Layer(l) => {
            return Err(WgpuError::Device(
                plotato_core::scene3d::unsupported_layer_error(l, "wgpu").to_string(),
            ));
        }
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {}
        _ => {}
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
        let (px, py) = mapper.map_point(x[i], y[i])?;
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
