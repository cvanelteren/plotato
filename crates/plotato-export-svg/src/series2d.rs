use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch, resolve_hatch_color};
use crate::markers::push_marker;
use crate::util::{
    DataMapper2D, push_custom_dash_attr, push_dash_attr, push_opacity_attr, push_text,
    resolve_vmin_vmax,
};
use base64::Engine as _;
use plotato_core::{
    ColorNorm, ColorbarExtend, FigureSpec, Interpolation, SeriesSpec, StepMode, compute_box_stats,
    compute_contours, compute_hexbin, compute_histogram, compute_streamlines,
    compute_tricontour_filled_bands, compute_tricontours, compute_violin_stats,
    delaunay_triangulate,
};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineCap, LineStyle, MarkerShape, TextAlign, Theme,
};
use std::fmt::Write as _;

pub fn render_series_2d(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    ax_hatch: HatchPattern,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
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
            render_line(
                out,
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
            render_scatter(
                out,
                spec,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
                theme,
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
            render_bar(
                out,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *horizontal,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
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
            render_histogram(
                out,
                values,
                *bins,
                *range,
                *density,
                *cumulative,
                *horizontal,
                *color,
                *edgecolor,
                *alpha,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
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
            render_boxplot(
                out,
                groups,
                positions,
                *width,
                *horizontal,
                *show_fliers,
                *show_means,
                *color,
                *edgecolor,
                *alpha,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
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
            render_violinplot(
                out,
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
            render_fill_between(
                out,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                resolve_hatch(*hatch, ax_hatch),
                mapper,
                theme,
                hatches,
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
            render_errorbar(
                out,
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
            render_image(
                out,
                spec,
                data,
                *nrows,
                *ncols,
                *extent,
                colormap,
                *vmin,
                *vmax,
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
            ..
        } => {
            render_geo_raster(
                out,
                spec,
                values,
                rgba.as_deref(),
                *nrows,
                *ncols,
                *x_bounds,
                *y_bounds,
                colormap,
                *vmin,
                *vmax,
                *interpolation,
                *alpha,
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
            render_quadmesh(
                out, spec, x_edges, y_edges, z, *nrows, *ncols, colormap, *vmin, *vmax, *alpha,
                *edgecolor, *linewidth, mapper,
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
            render_contour(
                out,
                spec,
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
                *linewidth,
                linestyles.as_deref(),
                *alpha,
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
            render_quiver(
                out,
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
            render_hexbin(
                out, spec, x, y, *gridsize, colormap, *vmin, *vmax, norm, *alpha, mapper,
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
            render_stem(
                out,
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
            render_pie(
                out,
                values,
                labels,
                colors,
                explode,
                *start_angle_deg,
                *show_pct,
                *alpha,
                mapper,
                theme,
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
            ..
        } => {
            render_streamplot(
                out,
                spec,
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
            ..
        } => {
            render_barbs(
                out, x, y, u, v, *color, *length_pt, *linewidth, *alpha, mapper,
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
            render_tricolor(
                out,
                spec,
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
            render_tricontour(
                out,
                spec,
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
                mapper,
            )?;
        }
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => {
            // 3D series are handled by the 3D scene renderer when projection is ThreeD.
        }
    }
    Ok(())
}

const DENSE_LINE_POINT_THRESHOLD: usize = 2_000;

/// Fast 4-decimal fixed-point formatter for dense SVG polylines (`>= 2,000` points).
///
/// Uses scaled `i64` arithmetic for `|v| <= 1e11` (avoiding `std::fmt` float formatting
/// overhead and eliminating 2-decimal staircase quantization), normalizing `-0.0` to
/// `"0.0000"`, and falling back safely to `write!("{v:.4}")` for very large or non-finite values.
#[inline]
fn push_fixed4(out: &mut String, v: f64) {
    if !v.is_finite() || v.abs() > 1e11 {
        let _ = write!(out, "{v:.4}");
        return;
    }
    let scaled = (v * 10_000.0).round() as i64;
    if scaled == 0 {
        out.push_str("0.0000");
        return;
    }
    if scaled < 0 {
        out.push('-');
    }
    let abs = scaled.unsigned_abs();
    let int_part = abs / 10_000;
    let frac_part = (abs % 10_000) as u32;

    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    if int_part == 0 {
        pos -= 1;
        buf[pos] = b'0';
    } else {
        let mut n = int_part;
        while n > 0 {
            pos -= 1;
            buf[pos] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    // SAFETY: `buf[pos..]` contains only ASCII digits `b'0'..=b'9'`.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[pos..]) });

    let frac_bytes = [
        b'.',
        b'0' + (frac_part / 1_000) as u8,
        b'0' + ((frac_part / 100) % 10) as u8,
        b'0' + ((frac_part / 10) % 10) as u8,
        b'0' + (frac_part % 10) as u8,
    ];
    // SAFETY: `frac_bytes` contains only `'.'` and ASCII digits.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&frac_bytes) });
}

#[inline]
fn push_cmd_xy4(out: &mut String, prefix: &str, x: f64, y: f64) {
    out.push_str(prefix);
    push_fixed4(out, x);
    out.push(' ');
    push_fixed4(out, y);
}

#[allow(clippy::too_many_arguments)]
fn render_line(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    dash_pattern: Option<&[f64]>,
    dash_offset: Option<f64>,
    capstyle: Option<LineCap>,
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
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);

    let has_custom_dash = dash_pattern.is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    if (linestyle != LineStyle::None || has_custom_dash) && linewidth > 0.0 && eff_alpha > 0.0 {
        let use_dense_fixed4 = n >= DENSE_LINE_POINT_THRESHOLD;
        let cap = if use_dense_fixed4 {
            let per_pt = match step {
                StepMode::None => 22,
                StepMode::Pre | StepMode::Post => 44,
                StepMode::Mid => 66,
            };
            n.saturating_mul(per_pt)
        } else {
            0
        };
        let mut path_d = String::with_capacity(cap);
        let mut prev_pt: Option<(f64, f64)> = None;
        let mut seg_len = 0usize;
        let mut seg_start_pt: Option<(f64, f64)> = None;

        if use_dense_fixed4 {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    if let Some((ax, ay)) = prev_pt {
                        if seg_len == 1
                            && let Some((sx, sy)) = seg_start_pt
                        {
                            push_cmd_xy4(&mut path_d, "M ", sx, sy);
                        }
                        match step {
                            StepMode::None => {
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                            StepMode::Pre => {
                                push_cmd_xy4(&mut path_d, " L ", ax, py);
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                            StepMode::Post => {
                                push_cmd_xy4(&mut path_d, " L ", px, ay);
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                push_cmd_xy4(&mut path_d, " L ", mx, ay);
                                push_cmd_xy4(&mut path_d, " L ", mx, py);
                                push_cmd_xy4(&mut path_d, " L ", px, py);
                            }
                        }
                        seg_len += 1;
                    } else {
                        if !path_d.is_empty() {
                            path_d.push(' ');
                        }
                        seg_start_pt = Some((px, py));
                        seg_len = 1;
                    }
                    prev_pt = Some((px, py));
                } else {
                    prev_pt = None;
                    seg_start_pt = None;
                    seg_len = 0;
                }
            }
        } else {
            for i in 0..n {
                if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                    if let Some((ax, ay)) = prev_pt {
                        if seg_len == 1
                            && let Some((sx, sy)) = seg_start_pt
                        {
                            let _ = write!(path_d, "M {sx:.2} {sy:.2}");
                        }
                        match step {
                            StepMode::None => {
                                let _ = write!(path_d, " L {px:.2} {py:.2}");
                            }
                            StepMode::Pre => {
                                let _ = write!(path_d, " L {ax:.2} {py:.2} L {px:.2} {py:.2}");
                            }
                            StepMode::Post => {
                                let _ = write!(path_d, " L {px:.2} {ay:.2} L {px:.2} {py:.2}");
                            }
                            StepMode::Mid => {
                                let mx = 0.5 * (ax + px);
                                let _ = write!(
                                    path_d,
                                    " L {mx:.2} {ay:.2} L {mx:.2} {py:.2} L {px:.2} {py:.2}"
                                );
                            }
                        }
                        seg_len += 1;
                    } else {
                        if !path_d.is_empty() {
                            path_d.push(' ');
                        }
                        seg_start_pt = Some((px, py));
                        seg_len = 1;
                    }
                    prev_pt = Some((px, py));
                } else {
                    prev_pt = None;
                    seg_start_pt = None;
                    seg_len = 0;
                }
            }
        }

        if !path_d.is_empty() {
            let linecap = capstyle.map_or(
                if has_custom_dash { "butt" } else { "round" },
                LineCap::as_svg_str,
            );
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"{linecap}\" stroke-linejoin=\"round\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", eff_alpha);
            push_custom_dash_attr(out, linestyle, linewidth, dash_pattern, dash_offset);
            out.push_str("/>\n");
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        let mfc = markerfacecolor.unwrap_or(color);
        let mec = markeredgecolor;
        let mew = markeredgewidth
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(if mec.is_some() { 0.8 } else { 0.0 });
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                push_marker(out, marker, px, py, markersize, mfc, mec, mew, alpha);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_scatter(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), SvgError> {
    if marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }

    let cmap_ctx = if let Some(cv) = c_values {
        let cmap_name = colormap.unwrap_or(&theme.cmap_sequential);
        let cmap = spec.resolve_colormap(cmap_name)?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;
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
        let pt_color = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(mapper.color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        push_marker(
            out, marker, px, py, diam, pt_color, edgecolor, edgewidth, alpha,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_bar(
    out: &mut String,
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
    hatches: &mut HatchRegistry,
) {
    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }

        let rect = if !horizontal {
            let x0 = mapper.map_x(pos - half_w);
            let x1 = mapper.map_x(pos + half_w);
            let y0 = map_val_with_log_base_fallback(b, mapper, false);
            let y1 = mapper.map_y(b + h);
            (x0, y0, x1, y1)
        } else {
            let x0 = map_val_with_log_base_fallback(b, mapper, true);
            let x1 = mapper.map_x(b + h);
            let y0 = mapper.map_y(pos - half_w);
            let y1 = mapper.map_y(pos + half_w);
            (x0, y0, x1, y1)
        };

        let (cx0, cy0, cx1, cy1) = rect;
        if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
            continue;
        }
        let rx = cx0.min(cx1);
        let ry = cy0.min(cy1);
        let rw = (cx1 - cx0).abs();
        let rh = (cy1 - cy0).abs();

        emit_hatched_rect(
            out,
            rx,
            ry,
            rw,
            rh,
            color,
            fill_alpha,
            edgecolor,
            edgewidth,
            alpha,
            hatch_id.as_deref(),
        );
    }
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
fn emit_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    color: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) {
    emit_hatched_rect(
        out, rx, ry, rw, rh, color, fill_alpha, edgecolor, edgewidth, alpha, None,
    );
}

#[allow(clippy::too_many_arguments)]
fn emit_hatched_rect(
    out: &mut String,
    rx: f64,
    ry: f64,
    rw: f64,
    rh: f64,
    color: Color,
    fill_alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch_id: Option<&str>,
) {
    if let Some(pat_id) = hatch_id {
        if fill_alpha > 0.0 {
            let _ = write!(
                out,
                "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"{}\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(
            out,
            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" fill=\"url(#{pat_id})\""
        );
        if let Some(ec) = edgecolor
            && edgewidth > 0.0
        {
            let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                    ec.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            }
        }
        out.push_str("/>\n");
        return;
    }

    let _ = write!(
        out,
        "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\""
    );
    if fill_alpha > 0.0 {
        let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
        push_opacity_attr(out, "fill-opacity", fill_alpha);
    } else {
        out.push_str(" fill=\"none\"");
    }
    if let Some(ec) = edgecolor
        && edgewidth > 0.0
    {
        let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
        if stroke_alpha > 0.0 {
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
        }
    }
    out.push_str("/>\n");
}

#[allow(clippy::too_many_arguments)]
fn render_histogram(
    out: &mut String,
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
    hatches: &mut HatchRegistry,
) {
    let hist = compute_histogram(values, bins, range, density, cumulative);
    if hist.counts.is_empty() || hist.edges.len() != hist.counts.len() + 1 {
        return;
    }
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edgewidth = theme.patch_linewidth;
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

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
        emit_hatched_rect(
            out,
            rx,
            ry,
            rw,
            rh,
            color,
            fill_alpha,
            edgecolor,
            edgewidth,
            alpha,
            hatch_id.as_deref(),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn render_boxplot(
    out: &mut String,
    groups: &[plotato_core::BoxGroupData],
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
    hatches: &mut HatchRegistry,
) {
    let hw = 0.5 * width.abs();
    let cw = 0.25 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let median_w = (stroke_w * 1.8).max(1.3);
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edge_alpha = (edgecolor.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, Some(edgecolor), theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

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

        // Whiskers
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.min_whisker), map_pv(pos, stats.q1))
        {
            push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
        }
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos, stats.q3), map_pv(pos, stats.max_whisker))
        {
            push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
        }

        // End caps
        for &wval in &[stats.min_whisker, stats.max_whisker] {
            if let (Some((x0, y0)), Some((x1, y1))) =
                (map_pv(pos - cw, wval), map_pv(pos + cw, wval))
            {
                push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
            }
        }

        // IQR Box
        if let (Some((x0, y0)), Some((x1, y1))) =
            (map_pv(pos - hw, stats.q1), map_pv(pos + hw, stats.q3))
        {
            let rx = x0.min(x1);
            let ry = y0.min(y1);
            let rw = (x1 - x0).abs();
            let rh = (y1 - y0).abs();
            emit_hatched_rect(
                out,
                rx,
                ry,
                rw,
                rh,
                color,
                fill_alpha,
                Some(edgecolor),
                stroke_w,
                alpha,
                hatch_id.as_deref(),
            );
        }

        // Median line
        if let (Some((x0, y0)), Some((x1, y1))) = (
            map_pv(pos - hw, stats.median),
            map_pv(pos + hw, stats.median),
        ) {
            push_simple_line(out, x0, y0, x1, y1, edgecolor, median_w, edge_alpha);
        }

        // Mean diamond
        if show_means && let Some((mx, my)) = map_pv(pos, stats.mean) {
            push_marker(
                out,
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

        // Fliers
        if show_fliers {
            for &flier in &stats.fliers {
                if let Some((fx, fy)) = map_pv(pos, flier) {
                    push_marker(
                        out,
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
fn render_violinplot(
    out: &mut String,
    groups: &[plotato_core::ViolinGroupData],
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
    let hw = 0.5 * width.abs();
    let stroke_w = theme.patch_linewidth.max(0.8);
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let edge_alpha = (edgecolor.a * alpha).clamp(0.0, 1.0);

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

        let mut pts = Vec::with_capacity(stats.grid.len() * 2);
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()) {
            let off_hi = match side {
                plotato_core::ViolinSide::Low => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::High => (d / max_d) * hw,
            };
            if let Some(pt) = map_pv(pos + off_hi, g) {
                pts.push(pt);
            }
        }
        for (&g, &d) in stats.grid.iter().zip(stats.density.iter()).rev() {
            let off_lo = match side {
                plotato_core::ViolinSide::High => 0.0,
                plotato_core::ViolinSide::Both | plotato_core::ViolinSide::Low => (d / max_d) * hw,
            };
            if let Some(pt) = map_pv(pos - off_lo, g) {
                pts.push(pt);
            }
        }

        if pts.len() >= 3 {
            out.push_str("<polygon points=\"");
            for (idx, &(px, py)) in pts.iter().enumerate() {
                if idx > 0 {
                    out.push(' ');
                }
                let _ = write!(out, "{px:.2},{py:.2}");
            }
            out.push('"');
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if edge_alpha > 0.0 && stroke_w > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{stroke_w:.2}\"",
                    edgecolor.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", edge_alpha);
            }
            out.push_str("/>\n");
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
                push_simple_line(out, x0, y0, x1, y1, edgecolor, stroke_w, edge_alpha);
            }
            if let (Some((x0, y0)), Some((x1, y1))) = (map_pv(box_lo, bs.q1), map_pv(box_hi, bs.q3))
            {
                let (rx, ry, mut rw, mut rh) =
                    (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs());
                // Ensure miniature IQR bar remains clearly visible even at narrow widths.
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
                emit_rect(
                    out, adj_rx, adj_ry, rw, rh, edgecolor, edge_alpha, None, 0.0, alpha,
                );
            }
        }

        if show_median && let Some((mx, my)) = map_pv(center_pos, bs.median) {
            push_marker(
                out,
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
fn render_fill_between(
    out: &mut String,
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
    hatches: &mut HatchRegistry,
) {
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return;
    }

    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();

    let flush_run = |out: &mut String, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            let mut path_d = String::new();
            let _ = write!(path_d, "M {:.2} {:.2}", top[0].0, top[0].1);
            for &(px, py) in &top[1..] {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            for &(px, py) in bot.iter().rev() {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            path_d.push_str(" Z");

            if let Some(pat_id) = hatch_id.as_deref() {
                if fill_alpha > 0.0 {
                    let _ = write!(out, "<path d=\"{path_d}\" fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    out.push_str(" stroke=\"none\"/>\n");
                }
                let _ = write!(out, "<path d=\"{path_d}\" fill=\"url(#{pat_id})\"");
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            } else {
                let _ = write!(out, "<path d=\"{path_d}\"");
                if fill_alpha > 0.0 {
                    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                } else {
                    out.push_str(" fill=\"none\"");
                }
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let stroke_alpha = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        if let (Some(p1), Some(p2)) = (mapper.map_point(x[i], y1[i]), mapper.map_point(x[i], y2[i]))
        {
            run_top.push(p1);
            run_bot.push(p2);
        } else {
            flush_run(out, &mut run_top, &mut run_bot);
        }
    }
    flush_run(out, &mut run_top, &mut run_bot);
}

#[allow(clippy::too_many_arguments)]
fn render_errorbar(
    out: &mut String,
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
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let err_col = ecolor.unwrap_or(color);
    let err_alpha = (err_col.a * alpha).clamp(0.0, 1.0);
    let stem_lw = elinewidth
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or_else(|| linewidth.max(0.8));
    let cap_lw = capthick
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(stem_lw);

    // Connecting data line (split on NaN/Inf)
    if linewidth > 0.0 && eff_alpha > 0.0 {
        render_line(
            out,
            x,
            y,
            color,
            linewidth,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            alpha,
            StepMode::None,
            mapper,
        );
    }

    // Error bars + perpendicular end caps
    if err_alpha > 0.0 {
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
                    push_simple_line(out, x_lo, py, x_hi, py, err_col, stem_lw, err_alpha);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if x_dn.is_some() {
                        push_simple_line(
                            out,
                            x_lo,
                            py - capsize,
                            x_lo,
                            py + capsize,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                    if x_up.is_some() {
                        push_simple_line(
                            out,
                            x_hi,
                            py - capsize,
                            x_hi,
                            py + capsize,
                            err_col,
                            cap_lw,
                            err_alpha,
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
                    push_simple_line(out, px, y_lo, px, y_hi, err_col, stem_lw, err_alpha);
                }
                if capsize > 0.0 && cap_lw > 0.0 {
                    if y_dn.is_some() {
                        push_simple_line(
                            out,
                            px - capsize,
                            y_lo,
                            px + capsize,
                            y_lo,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                    if y_up.is_some() {
                        push_simple_line(
                            out,
                            px - capsize,
                            y_hi,
                            px + capsize,
                            y_hi,
                            err_col,
                            cap_lw,
                            err_alpha,
                        );
                    }
                }
            }
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(x[i], y[i]) {
                push_marker(out, marker, px, py, markersize, color, None, 0.0, alpha);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_image(
    out: &mut String,
    spec: &FigureSpec,
    data: &[f64],
    nrows: usize,
    ncols: usize,
    extent: Option<[f64; 4]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    origin_lower: bool,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0 || ncols == 0 || data.len() != nrows * ncols {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(data, vmin, vmax);
    let [xmin, xmax, ymin, ymax] =
        extent.unwrap_or([-0.5, ncols as f64 - 0.5, -0.5, nrows as f64 - 0.5]);

    let Some((cx0, cy0)) = mapper.map_point(xmin, ymin) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(xmax, ymax) else {
        return Ok(());
    };

    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    let flip_y = origin_lower ^ (cy0 < cy1);
    let eff_alpha = alpha.clamp(0.0, 1.0);

    let mut rgba = Vec::with_capacity(nrows * ncols * 4);
    for py_r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        for px_c in 0..ncols {
            let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
            let val = data[src_r * ncols + src_c];
            if !val.is_finite() {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let t = mapper.color_norm.normalize(val, lo, hi);
                let mut px = cmap.sample(t).to_rgba8();
                px[3] = ((px[3] as f32) * eff_alpha).round() as u8;
                rgba.extend_from_slice(&px);
            }
        }
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, ncols as u32, nrows as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);

    let _ = write!(
        out,
        "<image href=\"data:image/png;base64,{b64}\" x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" preserveAspectRatio=\"none\""
    );
    if interpolation == Interpolation::Nearest {
        out.push_str(" image-rendering=\"pixelated\"");
    }
    out.push_str("/>\n");
    Ok(())
}

/// Render a pre-reprojected [`SeriesSpec::GeoRaster`] directly in projected map coordinates
/// as an embedded RGBA PNG `<image>` where `NaN` / out-of-domain pixels are 100% transparent.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_geo_raster(
    out: &mut String,
    spec: &FigureSpec,
    values: &[f64],
    src_rgba: Option<&[u8]>,
    nrows: usize,
    ncols: usize,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    interpolation: Interpolation,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0 || ncols == 0 {
        return Ok(());
    }
    let Some((cx0, cy0)) = mapper.map_point(x_bounds.0, y_bounds.0) else {
        return Ok(());
    };
    let Some((cx1, cy1)) = mapper.map_point(x_bounds.1, y_bounds.1) else {
        return Ok(());
    };

    let rx = cx0.min(cx1);
    let ry = cy0.min(cy1);
    let rw = (cx1 - cx0).abs();
    let rh = (cy1 - cy0).abs();
    if rw <= 0.0 || rh <= 0.0 {
        return Ok(());
    }

    let flip_x = cx0 > cx1;
    // GeoRaster row 0 is at y_bounds.1 (top / origin_lower = false).
    let flip_y = cy0 < cy1;
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return Ok(());
    }

    let mut rgba = Vec::with_capacity(nrows * ncols * 4);
    if let Some(buf) = src_rgba {
        if buf.len() != nrows * ncols * 4 {
            return Ok(());
        }
        for py_r in 0..nrows {
            let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
            for px_c in 0..ncols {
                let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
                let base = (src_r * ncols + src_c) * 4;
                let a = ((buf[base + 3] as f32) * eff_alpha).round() as u8;
                rgba.extend_from_slice(&[buf[base], buf[base + 1], buf[base + 2], a]);
            }
        }
    } else {
        if values.len() != nrows * ncols {
            return Ok(());
        }
        let cmap = spec.resolve_colormap(colormap)?;
        let (lo, hi) = resolve_vmin_vmax(values, vmin, vmax);
        for py_r in 0..nrows {
            let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
            for px_c in 0..ncols {
                let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
                let val = values[src_r * ncols + src_c];
                if !val.is_finite() {
                    rgba.extend_from_slice(&[0, 0, 0, 0]);
                } else {
                    let t = mapper.color_norm.normalize(val, lo, hi);
                    let mut px = cmap.sample(t).to_rgba8();
                    px[3] = ((px[3] as f32) * eff_alpha).round() as u8;
                    rgba.extend_from_slice(&px);
                }
            }
        }
    }

    let mut png_bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png_bytes, ncols as u32, nrows as u32);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder
            .write_header()
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
        writer
            .write_image_data(&rgba)
            .map_err(|e| SvgError::Encoding(e.to_string()))?;
    }
    let b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);

    let _ = write!(
        out,
        "<image href=\"data:image/png;base64,{b64}\" x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\" preserveAspectRatio=\"none\""
    );
    if interpolation == Interpolation::Nearest {
        out.push_str(" image-rendering=\"pixelated\"");
    }
    out.push_str("/>\n");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_quadmesh(
    out: &mut String,
    spec: &FigureSpec,
    x_edges: &[f64],
    y_edges: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    alpha: f32,
    edgecolor: Option<Color>,
    linewidth: Option<f64>,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows == 0
        || ncols == 0
        || x_edges.len() != ncols + 1
        || y_edges.len() != nrows + 1
        || z.len() != nrows * ncols
    {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let (lo, hi) = resolve_vmin_vmax(z, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    let eff_lw = linewidth.filter(|v| v.is_finite()).unwrap_or(0.5);
    let active_ec = edgecolor.filter(|c| c.a > 0.0 && eff_lw > 0.0);

    out.push_str("<g shape-rendering=\"crispEdges\">\n");
    for r in 0..nrows {
        for c in 0..ncols {
            let val = z[r * ncols + c];
            if !val.is_finite() {
                continue;
            }
            let Some((cx0, cy0)) = mapper.map_point(x_edges[c], y_edges[r]) else {
                continue;
            };
            let Some((cx1, cy1)) = mapper.map_point(x_edges[c + 1], y_edges[r + 1]) else {
                continue;
            };
            let rx = cx0.min(cx1);
            let ry = cy0.min(cy1);
            let rw = (cx1 - cx0).abs();
            let rh = (cy1 - cy0).abs();
            let col = cmap.sample(mapper.color_norm.normalize(val, lo, hi));
            let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
            if fill_alpha > 0.0 {
                emit_rect(out, rx, ry, rw, rh, col, fill_alpha, None, 0.0, eff_alpha);
            }
        }
    }
    out.push_str("</g>\n");

    if let Some(ec) = active_ec {
        let stroke_alpha = (ec.a * eff_alpha).clamp(0.0, 1.0);
        if stroke_alpha > 0.0 {
            let _ = write!(
                out,
                "<g fill=\"none\" stroke=\"{}\" stroke-width=\"{eff_lw:.2}\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", stroke_alpha);
            out.push_str(">\n");
            for r in 0..nrows {
                for c in 0..ncols {
                    let val = z[r * ncols + c];
                    if !val.is_finite() {
                        continue;
                    }
                    let Some((cx0, cy0)) = mapper.map_point(x_edges[c], y_edges[r]) else {
                        continue;
                    };
                    let Some((cx1, cy1)) = mapper.map_point(x_edges[c + 1], y_edges[r + 1]) else {
                        continue;
                    };
                    let rx = cx0.min(cx1);
                    let ry = cy0.min(cy1);
                    let rw = (cx1 - cx0).abs();
                    let rh = (cy1 - cy0).abs();
                    if rw > 0.0 && rh > 0.0 {
                        let _ = writeln!(
                            out,
                            "<rect x=\"{rx:.2}\" y=\"{ry:.2}\" width=\"{rw:.2}\" height=\"{rh:.2}\"/>"
                        );
                    }
                }
            }
            out.push_str("</g>\n");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_contour(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    nrows: usize,
    ncols: usize,
    levels: &[f64],
    filled: bool,
    extend: ColorbarExtend,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth: f64,
    linestyles: Option<&[LineStyle]>,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    if nrows < 2 || ncols < 2 || z.len() != nrows * ncols {
        return Ok(());
    }
    let is_1d = x.len() == ncols && y.len() == nrows;
    let is_2d = x.len() == nrows * ncols && y.len() == nrows * ncols;
    if !is_1d && !is_2d {
        return Ok(());
    }

    let cmap = spec.resolve_colormap(colormap)?;
    let (zmin, zmax) = resolve_vmin_vmax(z, None, None);

    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> =
            plotato_core::compute_ticks(zmin, zmax, &plotato_core::ScaleKind::Linear, 9)
                .major
                .into_iter()
                .map(|t| t.value)
                .filter(|v| v.is_finite())
                .collect();
        if nice.len() >= 2 {
            resolved_levels = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved_levels = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let n_inner = resolved_levels.len().saturating_sub(1);
        if n_inner == 0 {
            return Ok(());
        }
        let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
        let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
        let first = resolved_levels[0];
        let last = resolved_levels[n_inner];
        let lo_sentinel = zmin.min(first) - 1e6;
        let hi_sentinel = zmax.max(last) + 1e6;

        let mut bands: Vec<(f64, f64, Color)> =
            Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
        if extend_min {
            bands.push((lo_sentinel, first, cmap.sample(0.0)));
        }
        for b in 0..n_inner {
            let blo = resolved_levels[b];
            let bhi = resolved_levels[b + 1];
            let mid = 0.5 * (blo + bhi);
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            bands.push((blo, bhi, col));
        }
        if extend_max {
            bands.push((last, hi_sentinel, cmap.sample(1.0)));
        }

        let mut band_paths = vec![String::new(); bands.len()];
        let last_band_idx = bands.len() - 1;

        let get_pt = |r: usize, c: usize| -> ([f64; 2], f64) {
            let v = z[r * ncols + c];
            if is_1d {
                ([x[c], y[r]], v)
            } else {
                let idx = r * ncols + c;
                ([x[idx], y[idx]], v)
            }
        };

        for r in 0..(nrows - 1) {
            for c in 0..(ncols - 1) {
                let (p0, v0) = get_pt(r, c);
                let (p1, v1) = get_pt(r, c + 1);
                let (p2, v2) = get_pt(r + 1, c + 1);
                let (p3, v3) = get_pt(r + 1, c);
                if !v0.is_finite()
                    || !v1.is_finite()
                    || !v2.is_finite()
                    || !v3.is_finite()
                    || !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                    || !p2[0].is_finite()
                    || !p2[1].is_finite()
                    || !p3[0].is_finite()
                    || !p3[1].is_finite()
                {
                    continue;
                }

                let tris = [
                    [(p0, v0), (p1, v1), (p2, v2)],
                    [(p0, v0), (p2, v2), (p3, v3)],
                ];
                for tri in &tris {
                    let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                    let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                    for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                        if extend_min && b == 0 {
                            if tmin >= first {
                                continue;
                            }
                        } else if extend_max && b == last_band_idx {
                            if tmax <= last {
                                continue;
                            }
                        } else if tmax < blo || tmin > bhi {
                            continue;
                        }
                        let poly = clip_tri_to_band(tri, blo, bhi);
                        if poly.len() < 3 {
                            continue;
                        }
                        let mut mapped = Vec::with_capacity(poly.len());
                        let mut all_ok = true;
                        for &(px, py) in &poly {
                            if let Some(mp) = mapper.map_point(px, py) {
                                mapped.push(mp);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        if !all_ok || mapped.len() < 3 {
                            continue;
                        }
                        let path = &mut band_paths[b];
                        if !path.is_empty() {
                            path.push(' ');
                        }
                        let _ = write!(path, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                        for &(mx, my) in &mapped[1..] {
                            let _ = write!(path, " L {mx:.2} {my:.2}");
                        }
                        path.push_str(" Z");
                    }
                }
            }
        }

        for ((_, _, col), path_d) in bands.into_iter().zip(band_paths.into_iter()) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str("/>\n");
        }
    } else {
        let contour_levels = compute_contours(x, y, z, nrows, ncols, &resolved_levels);
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        let custom_ls = linestyles.filter(|v| !v.is_empty());
        for (level_idx, cl) in contour_levels.into_iter().enumerate() {
            let level_ls = custom_ls.map(|v| v[level_idx % v.len()]);
            if level_ls == Some(LineStyle::None) {
                continue;
            }
            let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
            let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for poly in &cl.polylines {
                let mut started = false;
                for &[px, py] in poly {
                    if let Some((mx, my)) = mapper.map_point(px, py) {
                        if !started {
                            if !path_d.is_empty() {
                                path_d.push(' ');
                            }
                            let _ = write!(path_d, "M {mx:.2} {my:.2}");
                            started = true;
                        } else {
                            let _ = write!(path_d, " L {mx:.2} {my:.2}");
                        }
                    } else {
                        started = false;
                    }
                }
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    col.to_svg_rgb()
                );
                if let Some(ls) = level_ls {
                    push_dash_attr(out, ls, lw);
                } else if neg_dashed && cl.level < 0.0 {
                    out.push_str(" stroke-dasharray=\"4.5,3\"");
                }
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                out.push_str("/>\n");
            }
        }
    }

    Ok(())
}

/// Clip a triangle of `(point, value)` pairs to the scalar interval `[blo, bhi]`.
pub(crate) fn clip_tri_to_band(tri: &[([f64; 2], f64); 3], blo: f64, bhi: f64) -> Vec<(f64, f64)> {
    let mut poly: Vec<([f64; 2], f64)> = tri.to_vec();
    poly = clip_poly_halfplane(&poly, blo, true);
    if poly.len() < 3 {
        return Vec::new();
    }
    poly = clip_poly_halfplane(&poly, bhi, false);
    if poly.len() < 3 {
        return Vec::new();
    }
    poly.into_iter().map(|(p, _)| (p[0], p[1])).collect()
}

fn clip_poly_halfplane(
    poly: &[([f64; 2], f64)],
    thresh: f64,
    keep_ge: bool,
) -> Vec<([f64; 2], f64)> {
    let inside = |v: f64| if keep_ge { v >= thresh } else { v <= thresh };
    let intersect = |a: ([f64; 2], f64), b: ([f64; 2], f64)| -> ([f64; 2], f64) {
        let dv = b.1 - a.1;
        let t = if dv.abs() < 1e-18 {
            0.5
        } else {
            ((thresh - a.1) / dv).clamp(0.0, 1.0)
        };
        (
            [
                a.0[0] + t * (b.0[0] - a.0[0]),
                a.0[1] + t * (b.0[1] - a.0[1]),
            ],
            thresh,
        )
    };

    let mut out = Vec::with_capacity(poly.len() + 2);
    if poly.is_empty() {
        return out;
    }
    let mut prev = poly[poly.len() - 1];
    let mut prev_in = inside(prev.1);
    for &curr in poly {
        let curr_in = inside(curr.1);
        if curr_in {
            if !prev_in {
                out.push(intersect(prev, curr));
            }
            out.push(curr);
        } else if prev_in {
            out.push(intersect(prev, curr));
        }
        prev = curr;
        prev_in = curr_in;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_quiver(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let mut max_mag = 0.0_f64;
    for i in 0..n {
        if u[i].is_finite() && v[i].is_finite() {
            let m = u[i].hypot(v[i]);
            if m > max_mag {
                max_mag = m;
            }
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt = (mapper.plot_box.width.min(mapper.plot_box.height)
        / ((n as f64).sqrt().max(2.0) * 1.4))
        .clamp(10.0, 26.0);
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };
    let lw = linewidth.max(0.6);

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some((ex, ey)) = mapper.map_point(x[i] + u[i] * s, y[i] + v[i] * s) {
                (ex, ey)
            } else {
                continue;
            }
        } else {
            let factor = target_max_pt / max_mag;
            (px + u[i] * factor * sx_dir, py + v[i] * factor * sy_dir)
        };

        let dx = tx - px;
        let dy = ty - py;
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            continue;
        }
        let ux = dx / len;
        let uy = dy / len;
        let perp_x = -uy;
        let perp_y = ux;

        let hl = head_length.max(1.5).min(len * 0.65);
        let hw = 0.5 * head_width.max(1.0);
        let sx_end = tx - ux * hl;
        let sy_end = ty - uy * hl;

        push_simple_line(out, px, py, sx_end, sy_end, color, lw, eff_alpha);

        let bx1 = sx_end + perp_x * hw;
        let by1 = sy_end + perp_y * hw;
        let bx2 = sx_end - perp_x * hw;
        let by2 = sy_end - perp_y * hw;
        let _ = write!(
            out,
            "<polygon points=\"{tx:.2},{ty:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(out, "fill-opacity", eff_alpha);
        out.push_str("/>\n");
    }
}

#[allow(clippy::too_many_arguments)]
fn render_hexbin(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    gridsize: usize,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: &ColorNorm,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let cells = compute_hexbin(x, y, gridsize);
    if cells.is_empty() {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_vmin_vmax(&counts, vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);

    out.push_str("<g shape-rendering=\"crispEdges\">\n");
    for cell in &cells {
        let t = norm.normalize(cell.count as f64, lo, hi);
        let col = cmap.sample(t);
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);
        if fill_alpha <= 0.0 {
            continue;
        }
        let mut pts = [(0.0, 0.0); 6];
        let mut ok = true;
        for (idx, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = mapper.map_point(vx, vy) {
                pts[idx] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let rgb = col.to_svg_rgb();
        let _ = write!(
            out,
            "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
            pts[0].0,
            pts[0].1,
            pts[1].0,
            pts[1].1,
            pts[2].0,
            pts[2].1,
            pts[3].0,
            pts[3].1,
            pts[4].0,
            pts[4].1,
            pts[5].0,
            pts[5].1,
        );
        push_opacity_attr(out, "fill-opacity", fill_alpha);
        let _ = write!(out, " stroke=\"{rgb}\" stroke-width=\"0.35\"");
        push_opacity_attr(out, "stroke-opacity", fill_alpha);
        out.push_str("/>\n");
    }
    out.push_str("</g>\n");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_stem(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    baseline: f64,
    line_color: Color,
    marker_color: Color,
    linewidth: f64,
    markersize: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let lw = linewidth.max(0.5);
    let line_alpha = (line_color.a * alpha).clamp(0.0, 1.0);

    // Horizontal baseline across the stem data x-span
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    for i in 0..n {
        if x[i].is_finite() && y[i].is_finite() {
            min_x = min_x.min(x[i]);
            max_x = max_x.max(x[i]);
        }
    }
    if min_x.is_finite()
        && max_x.is_finite()
        && baseline.is_finite()
        && let (Some((bx0, by0)), Some((bx1, _))) = (
            mapper.map_point(min_x, baseline),
            mapper.map_point(max_x, baseline),
        )
    {
        let (x_start, x_end) = if (bx1 - bx0).abs() < 1.0 {
            (mapper.plot_box.x, mapper.plot_box.right())
        } else {
            (bx0, bx1)
        };
        push_simple_line(
            out,
            x_start,
            by0,
            x_end,
            by0,
            line_color,
            (lw * 0.85).max(0.5),
            (line_alpha * 0.75).clamp(0.0, 1.0),
        );
    }

    // Stems & head markers
    for i in 0..n {
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let Some((bx, by)) = mapper.map_point(x[i], baseline) else {
            continue;
        };
        push_simple_line(out, bx, by, px, py, line_color, lw, line_alpha);
        if markersize > 0.0 {
            push_marker(
                out,
                MarkerShape::Circle,
                px,
                py,
                markersize,
                marker_color,
                None,
                0.0,
                alpha,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pie(
    out: &mut String,
    values: &[f64],
    labels: &[String],
    colors: &[Color],
    explode: &[f64],
    start_angle_deg: f64,
    show_pct: bool,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) {
    let total: f64 = values
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .sum();
    if total <= 0.0 || !total.is_finite() {
        return;
    }

    let pb = mapper.plot_box;
    let cx = pb.center_x();
    let cy = pb.center_y();
    let min_dim = pb.width.min(pb.height);
    if min_dim <= 2.0 {
        return;
    }

    let has_labels = labels.iter().any(|l| !l.trim().is_empty());
    let max_explode = explode
        .iter()
        .copied()
        .filter(|e| e.is_finite() && *e > 0.0)
        .fold(0.0_f64, f64::max);
    let base_r = (if has_labels {
        min_dim * 0.34
    } else {
        min_dim * 0.42
    }) / (1.0 + max_explode * 0.5).max(1.0);

    let sep_col = theme.axes_facecolor;
    let mut cur_deg = if start_angle_deg.is_finite() {
        start_angle_deg
    } else {
        0.0
    };

    for (i, &val) in values.iter().enumerate() {
        if !val.is_finite() || val <= 0.0 {
            continue;
        }
        let frac = val / total;
        let sweep_deg = frac * 360.0;
        let a0 = cur_deg.to_radians();
        let a1 = (cur_deg + sweep_deg).to_radians();
        let amid = (cur_deg + 0.5 * sweep_deg).to_radians();
        let exp_dist = explode
            .get(i)
            .copied()
            .filter(|e| e.is_finite() && *e > 0.0)
            .unwrap_or(0.0)
            * base_r;
        let wcx = cx + exp_dist * amid.cos();
        let wcy = cy - exp_dist * amid.sin();

        let col = colors
            .get(i)
            .copied()
            .unwrap_or_else(|| theme.cycle.color_at(i));
        let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);

        if sweep_deg >= 359.999 {
            let _ = write!(
                out,
                "<circle cx=\"{wcx:.2}\" cy=\"{wcy:.2}\" r=\"{base_r:.2}\" fill=\"{}\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"0.80\"/>\n",
                sep_col.to_svg_rgb()
            );
        } else {
            let x0 = wcx + base_r * a0.cos();
            let y0 = wcy - base_r * a0.sin();
            let x1 = wcx + base_r * a1.cos();
            let y1 = wcy - base_r * a1.sin();
            let large_arc = if sweep_deg > 180.0 { 1 } else { 0 };
            let _ = write!(
                out,
                "<path d=\"M {wcx:.2} {wcy:.2} L {x0:.2} {y0:.2} A {base_r:.2} {base_r:.2} 0 {large_arc} 0 {x1:.2} {y1:.2} Z\" fill=\"{}\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"0.80\" stroke-linejoin=\"round\"/>\n",
                sep_col.to_svg_rgb()
            );
        }

        if show_pct && frac >= 0.02 {
            let pct_str = format!("{:.1}%", frac * 100.0);
            let px = wcx + 0.62 * base_r * amid.cos();
            let py = wcy - 0.62 * base_r * amid.sin();
            push_text(
                out,
                &pct_str,
                px,
                py,
                theme.tick_label_size,
                FontWeight::Medium,
                col.contrasting_text_color(),
                TextAlign::Center,
                0.0,
            );
        }

        if let Some(lbl) = labels.get(i).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let lx = wcx + 1.14 * base_r * amid.cos();
            let ly = wcy - 1.14 * base_r * amid.sin();
            let cos_m = amid.cos();
            let align = if cos_m > 0.2 {
                TextAlign::Left
            } else if cos_m < -0.2 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            push_text(
                out,
                lbl,
                lx,
                ly,
                theme.tick_label_size,
                FontWeight::Normal,
                theme.label_color,
                align,
                0.0,
            );
        }

        cur_deg += sweep_deg;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_streamplot(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
    color: Option<Color>,
    colormap: Option<&str>,
    linewidth: f64,
    arrow_size: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), SvgError> {
    let streams = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streams.is_empty() {
        return Ok(());
    }
    let cmap = match colormap {
        Some(name) => Some(spec.resolve_colormap(name)?),
        None => None,
    };
    let (smin, smax) = if cmap.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for st in &streams {
            for &sp in &st.speeds {
                if sp.is_finite() {
                    lo = lo.min(sp);
                    hi = hi.max(sp);
                }
            }
        }
        if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else {
            (lo, hi)
        }
    } else {
        (0.0, 1.0)
    };

    let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let lw = linewidth.max(0.5);
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;

    for st in &streams {
        if st.points.len() < 2 {
            continue;
        }
        let mut mapped: Vec<(f64, f64, f64)> = Vec::with_capacity(st.points.len());
        for (idx, &[px, py]) in st.points.iter().enumerate() {
            if let Some((mx, my)) = mapper.map_point(px, py) {
                let sp = st.speeds.get(idx).copied().unwrap_or(0.0);
                mapped.push((mx, my, sp));
            }
        }
        if mapped.len() < 2 {
            continue;
        }

        if let Some(ref cm) = cmap {
            for seg in mapped.windows(2) {
                let sp = 0.5 * (seg[0].2 + seg[1].2);
                let col = cm.sample(mapper.color_norm.normalize(sp, smin, smax));
                let sa = (col.a * alpha).clamp(0.0, 1.0);
                push_simple_line(out, seg[0].0, seg[0].1, seg[1].0, seg[1].1, col, lw, sa);
            }
        } else {
            let sa = (base_col.a * alpha).clamp(0.0, 1.0);
            if sa > 0.0 {
                let mut path_d = String::new();
                let _ = write!(path_d, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                for &(mx, my, _) in &mapped[1..] {
                    let _ = write!(path_d, " L {mx:.2} {my:.2}");
                }
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    base_col.to_svg_rgb()
                );
                push_opacity_attr(out, "stroke-opacity", sa);
                out.push_str("/>\n");
            }
        }

        if arrow_size > 0.0 {
            let mid = mapped.len() / 2;
            let (ax, ay, sp) = mapped[mid];
            let prev = mapped[mid.saturating_sub(1)];
            let next = mapped[(mid + 1).min(mapped.len() - 1)];
            let dx = next.0 - prev.0;
            let dy = next.1 - prev.1;
            let len = dx.hypot(dy);
            if len > 1e-3 && len.is_finite() {
                let ux = dx / len;
                let uy = dy / len;
                let perp_x = -uy;
                let perp_y = ux;
                let tip_x = ax + 0.5 * head_len * ux;
                let tip_y = ay + 0.5 * head_len * uy;
                let base_x = ax - 0.5 * head_len * ux;
                let base_y = ay - 0.5 * head_len * uy;
                let bx1 = base_x + perp_x * head_hw;
                let by1 = base_y + perp_y * head_hw;
                let bx2 = base_x - perp_x * head_hw;
                let by2 = base_y - perp_y * head_hw;

                let acol = if let Some(ref cm) = cmap {
                    cm.sample(mapper.color_norm.normalize(sp, smin, smax))
                } else {
                    base_col
                };
                let fa = (acol.a * alpha).clamp(0.0, 1.0);
                if fa > 0.0 {
                    let _ = write!(
                        out,
                        "<polygon points=\"{tip_x:.2},{tip_y:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
                        acol.to_svg_rgb()
                    );
                    push_opacity_attr(out, "fill-opacity", fa);
                    out.push_str("/>\n");
                }
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_barbs(
    out: &mut String,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
    if eff_alpha <= 0.0 {
        return;
    }

    let len_pt = length_pt.max(6.0);
    let lw = linewidth.max(0.5);
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };
    let rgb = color.to_svg_rgb();

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
            continue;
        };
        let speed = u[i].hypot(v[i]);
        let units = (speed / 5.0).round() as usize;

        if units == 0 {
            let r = (len_pt * 0.16).clamp(1.8, 3.5);
            let _ = write!(
                out,
                "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{r:.2}\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"{lw:.2}\""
            );
            push_opacity_attr(out, "stroke-opacity", eff_alpha);
            out.push_str("/>\n");
            continue;
        }

        let wx = u[i] * sx_dir;
        let wy = v[i] * sy_dir;
        let wlen = wx.hypot(wy);
        if wlen < 1e-12 || !wlen.is_finite() {
            continue;
        }
        let dx = wx / wlen;
        let dy = wy / wlen;
        // Shaft extends from station into the wind (-dx, -dy); barbs sit on the left of wind.
        let sx = -dx;
        let sy = -dy;
        let bx_dir = dy;
        let by_dir = -dx;

        let tip_x = px + sx * len_pt;
        let tip_y = py + sy * len_pt;
        push_simple_line(out, px, py, tip_x, tip_y, color, lw, eff_alpha);

        let n50 = units / 10;
        let rem = units % 10;
        let n10 = rem / 2;
        let n5 = rem % 2;

        let barb_len = len_pt * 0.40;
        let slant = len_pt * 0.14;
        let total_weight = n50 as f64 * 1.6 + (n10 + n5) as f64;
        let unit_step = if total_weight > 0.0 {
            (len_pt * 0.14).min((len_pt * 0.76) / total_weight)
        } else {
            len_pt * 0.14
        };

        let mut cursor = len_pt;
        for _ in 0..n50 {
            let pos2 = (cursor - 1.3 * unit_step).max(0.0);
            let b1x = px + sx * cursor;
            let b1y = py + sy * cursor;
            let b2x = px + sx * pos2;
            let b2y = py + sy * pos2;
            let apx = b1x + sx * slant + bx_dir * barb_len;
            let apy = b1y + sy * slant + by_dir * barb_len;
            let _ = write!(
                out,
                "<polygon points=\"{b1x:.2},{b1y:.2} {b2x:.2},{b2y:.2} {apx:.2},{apy:.2}\" fill=\"{rgb}\""
            );
            push_opacity_attr(out, "fill-opacity", eff_alpha);
            out.push_str("/>\n");
            cursor = (pos2 - 0.3 * unit_step).max(0.0);
        }

        for _ in 0..n10 {
            let bx = px + sx * cursor;
            let by = py + sy * cursor;
            let fx = bx + sx * slant + bx_dir * barb_len;
            let fy = by + sy * slant + by_dir * barb_len;
            push_simple_line(out, bx, by, fx, fy, color, lw, eff_alpha);
            cursor = (cursor - unit_step).max(0.0);
        }

        if n5 == 1 {
            let pos = if n50 == 0 && n10 == 0 {
                0.82 * len_pt
            } else {
                cursor
            };
            let bx = px + sx * pos;
            let by = py + sy * pos;
            let fx = bx + sx * (0.5 * slant) + bx_dir * (0.5 * barb_len);
            let fy = by + sy * (0.5 * slant) + by_dir * (0.5 * barb_len);
            push_simple_line(out, bx, by, fx, fy, color, lw, eff_alpha);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn render_tricolor(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&x[..n], &y[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (lo, hi) = resolve_vmin_vmax(&z[..n], vmin, vmax);
    let eff_alpha = alpha.clamp(0.0, 1.0);
    let has_edges = edgecolor.is_some_and(|ec| (ec.a * eff_alpha) > 0.0) && edgewidth > 0.0;

    if !has_edges {
        out.push_str("<g shape-rendering=\"crispEdges\">\n");
    }
    for &[i0, i1, i2] in tris {
        let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
        if u0 >= n || u1 >= n || u2 >= n {
            continue;
        }
        let (z0, z1, z2) = (z[u0], z[u1], z[u2]);
        if !z0.is_finite() || !z1.is_finite() || !z2.is_finite() {
            continue;
        }
        let Some((p0x, p0y)) = mapper.map_point(x[u0], y[u0]) else {
            continue;
        };
        let Some((p1x, p1y)) = mapper.map_point(x[u1], y[u1]) else {
            continue;
        };
        let Some((p2x, p2y)) = mapper.map_point(x[u2], y[u2]) else {
            continue;
        };
        let z_mean = (z0 + z1 + z2) / 3.0;
        let col = cmap.sample(mapper.color_norm.normalize(z_mean, lo, hi));
        let fill_alpha = (col.a * eff_alpha).clamp(0.0, 1.0);

        let _ = write!(
            out,
            "<polygon points=\"{p0x:.2},{p0y:.2} {p1x:.2},{p1y:.2} {p2x:.2},{p2y:.2}\""
        );
        if fill_alpha > 0.0 {
            let _ = write!(out, " fill=\"{}\"", col.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fill_alpha);
        } else {
            out.push_str(" fill=\"none\"");
        }
        if has_edges && let Some(ec) = edgecolor {
            let sa = (ec.a * eff_alpha).clamp(0.0, 1.0);
            let _ = write!(
                out,
                " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                ec.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", sa);
        }
        out.push_str("/>\n");
    }
    if !has_edges {
        out.push_str("</g>\n");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_tricontour(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    triangles: Option<&[[u32; 3]]>,
    levels: &[f64],
    filled: bool,
    colormap: &str,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth: f64,
    alpha: f32,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = x.len().min(y.len()).min(z.len());
    if n < 3 {
        return Ok(());
    }
    let cmap = spec.resolve_colormap(colormap)?;
    let owned_tris;
    let tris: &[[u32; 3]] = match triangles {
        Some(t) => t,
        None => {
            owned_tris = delaunay_triangulate(&x[..n], &y[..n]);
            &owned_tris
        }
    };
    if tris.is_empty() {
        return Ok(());
    }

    let (zmin, zmax) = resolve_vmin_vmax(&z[..n], None, None);
    let mut resolved_levels: Vec<f64> = levels.iter().copied().filter(|v| v.is_finite()).collect();
    resolved_levels.sort_by(|a, b| a.total_cmp(b));
    resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);

    if resolved_levels.is_empty() || (filled && resolved_levels.len() < 2) {
        let nice: Vec<f64> =
            plotato_core::compute_ticks(zmin, zmax, &plotato_core::ScaleKind::Linear, 9)
                .major
                .into_iter()
                .map(|t| t.value)
                .filter(|v| v.is_finite())
                .collect();
        if nice.len() >= 2 {
            resolved_levels = nice;
        } else {
            let n_auto = 8usize;
            let span = if (zmax - zmin).abs() < 1e-15 {
                1.0
            } else {
                zmax - zmin
            };
            resolved_levels = (0..=n_auto)
                .map(|i| zmin + span * (i as f64 / n_auto as f64))
                .collect();
        }
    }

    let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
    let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
    let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
    let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

    if filled {
        let bands =
            compute_tricontour_filled_bands(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
        for (band_idx, band_tris) in bands {
            if band_idx + 1 >= resolved_levels.len() {
                continue;
            }
            let mid = 0.5 * (resolved_levels[band_idx] + resolved_levels[band_idx + 1]);
            let col = cmap.sample(mapper.color_norm.normalize(mid, lo, hi));
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for tri in band_tris {
                let (Some((p0x, p0y)), Some((p1x, p1y)), Some((p2x, p2y))) = (
                    mapper.map_point(tri[0][0], tri[0][1]),
                    mapper.map_point(tri[1][0], tri[1][1]),
                    mapper.map_point(tri[2][0], tri[2][1]),
                ) else {
                    continue;
                };
                if !path_d.is_empty() {
                    path_d.push(' ');
                }
                let _ = write!(
                    path_d,
                    "M {p0x:.2} {p0y:.2} L {p1x:.2} {p1y:.2} L {p2x:.2} {p2y:.2} Z"
                );
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                    col.to_svg_rgb()
                );
                push_opacity_attr(out, "fill-opacity", fill_alpha);
                out.push_str("/>\n");
            }
        }
    } else {
        let contour_levels = compute_tricontours(&x[..n], &y[..n], &z[..n], tris, &resolved_levels);
        let lw = linewidth.max(0.5);
        let neg_dashed = colormap.starts_with("__mono_dash_");
        for cl in contour_levels {
            let col = cmap.sample(mapper.color_norm.normalize(cl.level, lo, hi));
            let stroke_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if stroke_alpha <= 0.0 {
                continue;
            }
            let mut path_d = String::new();
            for poly in &cl.polylines {
                let mut started = false;
                for &[px, py] in poly {
                    if let Some((mx, my)) = mapper.map_point(px, py) {
                        if !started {
                            if !path_d.is_empty() {
                                path_d.push(' ');
                            }
                            let _ = write!(path_d, "M {mx:.2} {my:.2}");
                            started = true;
                        } else {
                            let _ = write!(path_d, " L {mx:.2} {my:.2}");
                        }
                    } else {
                        started = false;
                    }
                }
            }
            if !path_d.is_empty() {
                let _ = write!(
                    out,
                    "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                    col.to_svg_rgb()
                );
                if neg_dashed && cl.level < 0.0 {
                    out.push_str(" stroke-dasharray=\"4.5,3\"");
                }
                push_opacity_attr(out, "stroke-opacity", stroke_alpha);
                out.push_str("/>\n");
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_simple_line(
    out: &mut String,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
    color: Color,
    width: f64,
    alpha: f32,
) {
    if alpha <= 0.0 || !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
        return;
    }
    let _ = write!(
        out,
        "<line x1=\"{x1:.2}\" y1=\"{y1:.2}\" x2=\"{x2:.2}\" y2=\"{y2:.2}\" stroke=\"{}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\"",
        color.to_svg_rgb()
    );
    push_opacity_attr(out, "stroke-opacity", alpha);
    out.push_str("/>\n");
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::ScaleKind;
    use plotato_layout::Rect;

    fn fmt4(v: f64) -> String {
        let mut s = String::new();
        push_fixed4(&mut s, v);
        s
    }

    #[test]
    fn push_fixed4_handles_zero_negatives_rounding_and_large_values() {
        assert_eq!(fmt4(0.0), "0.0000");
        assert_eq!(fmt4(-0.0), "0.0000");
        assert_eq!(fmt4(-0.00001), "0.0000");
        assert_eq!(fmt4(-0.00006), "-0.0001");
        assert_eq!(fmt4(0.00006), "0.0001");
        assert_eq!(fmt4(-12.34567), "-12.3457");
        assert_eq!(fmt4(123.45674), "123.4567");
        assert_eq!(fmt4(9.99999), "10.0000");
        assert_eq!(fmt4(-9.99999), "-10.0000");
        assert_eq!(fmt4(100000.0), "100000.0000");
        // Overflow fallback for |v| > 1e11
        assert_eq!(fmt4(1.5e12), format!("{:.4}", 1.5e12_f64));
        assert_eq!(fmt4(-2.25e12), format!("{:.4}", -2.25e12_f64));
        // Non-finite fallback never panics
        assert_eq!(fmt4(f64::NAN), "NaN");
        assert_eq!(fmt4(f64::INFINITY), "inf");
    }

    #[test]
    fn dense_line_uses_4_decimal_precision_while_ordinary_line_stays_2_decimal() {
        let scale = ScaleKind::Linear;
        let norm = ColorNorm::Linear;
        let mapper = DataMapper2D {
            plot_box: Rect::new(10.0, 20.0, 200.0, 100.0),
            x_bounds: (0.0, 1.0),
            y_bounds: (0.0, 1.0),
            xscale: &scale,
            yscale: &scale,
            invert_x: false,
            invert_y: false,
            color_norm: &norm,
        };

        // Ordinary (< 2,000 points) stays 2-decimal
        let xs_small: Vec<f64> = (0..10).map(|i| i as f64 / 9.0).collect();
        let ys_small: Vec<f64> = xs_small.iter().map(|&x| x * x).collect();
        let mut svg_small = String::new();
        render_line(
            &mut svg_small,
            &xs_small,
            &ys_small,
            Color::BLACK,
            1.2,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            1.0,
            StepMode::None,
            &mapper,
        );
        assert!(svg_small.contains("M 10.00 120.00"));
        assert!(!svg_small.contains("M 10.0000 120.0000"));

        // Dense (>= 2,000 points) uses 4-decimal formatting and handles NaN gap cleanly
        let n = 2_500usize;
        let mut xs_dense: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let mut ys_dense: Vec<f64> = xs_dense
            .iter()
            .map(|&x| (x * 6.28).sin() * 0.5 + 0.5)
            .collect();
        xs_dense[1000] = f64::NAN;
        ys_dense[1000] = f64::NAN;
        let mut svg_dense = String::new();
        render_line(
            &mut svg_dense,
            &xs_dense,
            &ys_dense,
            Color::BLACK,
            1.2,
            LineStyle::Solid,
            None,
            None,
            None,
            MarkerShape::None,
            0.0,
            None,
            None,
            None,
            1.0,
            StepMode::None,
            &mapper,
        );
        assert!(svg_dense.contains("M 10.0000 "));
        // Two M subpaths due to NaN gap at index 1000
        assert_eq!(svg_dense.matches("M ").count(), 2);
        // Verify 4 decimal places on L coordinates
        let l_idx = svg_dense.find(" L ").expect("L segment present");
        let token = svg_dense[l_idx + 3..]
            .split_whitespace()
            .next()
            .expect("x token");
        let frac = token.split('.').nth(1).expect("decimal part");
        assert_eq!(frac.len(), 4, "expected 4 decimal digits, got {token:?}");
    }
}
