//! Geographic `Line`, `Scatter`, `FillBetween`, `HexBin`, and `PatchSpec` lowering.

use crate::norm::ColorNorm;
use crate::spec::{FigureSpec, PatchSpec, SeriesSpec};
use crate::{CoreError, compute_hexbin};
use plotato_geo::geo_marks::{
    geo_circle_lonlat, geo_hline_lonlat, geo_jump_thresholds, geo_vline_lonlat,
    project_geo_polygon, project_geo_polyline,
};
use plotato_geo::{project_lonlat_shifted, project_polyline_lonlat_shifted};
use plotato_style::{HatchPattern, LineStyle, MarkerShape, Theme};

use super::{
    GeoCtx, GeoFillStyle, GeoLineStyle, GeoPatchArrowStyle, GeoSink, resolve_geo_bounds,
    resolve_geo_cmap,
};

/// Lower `SeriesSpec::Line` on geographic axes.
pub fn lower_geo_line<S: GeoSink>(series: &SeriesSpec, geo: GeoCtx, theme: &Theme, sink: &mut S) {
    let SeriesSpec::Line {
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
        ..
    } = series
    else {
        return;
    };
    let n = x.len().min(y.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
    let has_custom_dash = S::PROFILE.line_supports_custom_dash
        && dash_pattern
            .as_ref()
            .is_some_and(|p| p.iter().any(|v| v.is_finite() && *v > 0.0));
    let pairs: Vec<(f64, f64)> = (0..n).map(|i| (x[i], y[i])).collect();

    if (*linestyle != LineStyle::None || has_custom_dash)
        && *linewidth > 0.0
        && (eff_alpha > 0.0 || !S::PROFILE.line_supports_custom_dash)
    {
        let segs = project_geo_polyline(&pairs, geo.projection, geo.center_lon);
        let style = GeoLineStyle {
            color: *color,
            linewidth: *linewidth,
            linestyle: *linestyle,
            dash_pattern: if S::PROFILE.line_supports_custom_dash {
                dash_pattern.as_deref()
            } else {
                None
            },
            dash_offset: if S::PROFILE.line_supports_custom_dash {
                *dash_offset
            } else {
                None
            },
            capstyle: if S::PROFILE.line_supports_custom_dash {
                *capstyle
            } else {
                None
            },
            alpha: *alpha,
            round_caps: false,
        };
        sink.stroke_geo_polylines(&segs, &style);
    }

    if *marker != MarkerShape::None && *markersize > 0.0 {
        let mfc = markerfacecolor.unwrap_or(*color);
        let mec = *markeredgecolor;
        let default_ew = if S::PROFILE.line_marker_use_theme_patch_lw {
            theme.patch_linewidth.max(0.8)
        } else {
            0.8
        };
        let mew = markeredgewidth
            .filter(|w| w.is_finite() && *w >= 0.0)
            .unwrap_or(if mec.is_some() { default_ew } else { 0.0 });
        for &(lon, lat) in &pairs {
            if let Some([px, py]) = project_lonlat_shifted(lon, lat, geo.projection, geo.center_lon)
                && let Some(pos) = sink.map_proj(px, py)
            {
                sink.emit_marker(
                    pos,
                    *marker,
                    *markersize,
                    mfc,
                    mec.map(|c| (c, mew)),
                    *alpha,
                );
            }
        }
    }
}

/// Lower `SeriesSpec::Scatter` on geographic axes.
pub fn lower_geo_scatter<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::Scatter {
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
    } = series
    else {
        return Ok(());
    };
    if *marker == MarkerShape::None {
        return Ok(());
    }
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let cmap_ctx = if let Some(cv) = c_values.as_deref() {
        let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
        let cmap = resolve_geo_cmap(spec, name, &theme.cmap_sequential, S::PROFILE)?;
        let (lo, hi) = resolve_geo_bounds(cv, *vmin, *vmax, S::PROFILE.expand_constant_bounds);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };
    let default_area = theme.marker_size * theme.marker_size;
    let mut points = Vec::with_capacity(n);
    for i in 0..n {
        let Some([px, py]) = project_lonlat_shifted(x[i], y[i], geo.projection, geo.center_lon)
        else {
            continue;
        };
        let Some(pos) = sink.map_proj(px, py) else {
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
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(color_norm.normalize(v, lo, hi))
        } else {
            *color
        };
        points.push((pos, area.sqrt(), pt_col));
    }
    sink.emit_scatter(
        &points,
        *marker,
        *edgecolor,
        *edgewidth,
        *alpha,
        c_values.is_some(),
    );
    Ok(())
}

/// Lower `SeriesSpec::FillBetween` on geographic axes.
pub fn lower_geo_fill_between<S: GeoSink>(
    series: &SeriesSpec,
    geo: GeoCtx,
    axes_hatch: HatchPattern,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::FillBetween {
        x,
        y1,
        y2,
        color,
        alpha,
        edgecolor,
        edgewidth,
        hatch,
        ..
    } = series
    else {
        return Ok(());
    };
    let n = x.len().min(y1.len()).min(y2.len());
    if n < 2 {
        return Ok(());
    }
    let style = GeoFillStyle {
        color: *color,
        alpha: *alpha,
        edgecolor: *edgecolor,
        edgewidth: *edgewidth,
        hatch: sink.resolve_hatch(*hatch, axes_hatch),
    };
    sink.fill_between_begin(&style);

    if !S::PROFILE.fill_between_split_jumps {
        let mut top = Vec::with_capacity(n);
        let mut bot = Vec::with_capacity(n);
        for i in 0..n {
            if let (Some([gx1, gy1]), Some([gx2, gy2])) = (
                project_lonlat_shifted(x[i], y1[i], geo.projection, geo.center_lon),
                project_lonlat_shifted(x[i], y2[i], geo.projection, geo.center_lon),
            ) && let (Some(s1), Some(s2)) = (sink.map_proj(gx1, gy1), sink.map_proj(gx2, gy2))
            {
                top.push(s1);
                bot.push(s2);
            }
        }
        if top.len() >= 2 {
            sink.fill_between_run(&top, &bot, &style)?;
        }
        return Ok(());
    }

    let (jump_x, jump_y) = geo_jump_thresholds(geo.projection, S::PROFILE.jump_min_span);
    let mut run_top: Vec<[f64; 2]> = Vec::new();
    let mut run_bot: Vec<[f64; 2]> = Vec::new();
    let mut prev_proj: Option<([f64; 2], [f64; 2])> = None;

    for i in 0..n {
        let Some(p1) = project_lonlat_shifted(x[i], y1[i], geo.projection, geo.center_lon) else {
            if run_top.len() >= 2 {
                sink.fill_between_run(&run_top, &run_bot, &style)?;
            }
            run_top.clear();
            run_bot.clear();
            prev_proj = None;
            continue;
        };
        let Some(p2) = project_lonlat_shifted(x[i], y2[i], geo.projection, geo.center_lon) else {
            if run_top.len() >= 2 {
                sink.fill_between_run(&run_top, &run_bot, &style)?;
            }
            run_top.clear();
            run_bot.clear();
            prev_proj = None;
            continue;
        };
        if (p1[0] - p2[0]).abs() > jump_x || (p1[1] - p2[1]).abs() > jump_y {
            if run_top.len() >= 2 {
                sink.fill_between_run(&run_top, &run_bot, &style)?;
            }
            run_top.clear();
            run_bot.clear();
            prev_proj = None;
            continue;
        }
        let (Some(s1), Some(s2)) = (sink.map_proj(p1[0], p1[1]), sink.map_proj(p2[0], p2[1]))
        else {
            if run_top.len() >= 2 {
                sink.fill_between_run(&run_top, &run_bot, &style)?;
            }
            run_top.clear();
            run_bot.clear();
            prev_proj = None;
            continue;
        };
        if let Some((prev1, prev2)) = prev_proj
            && ((p1[0] - prev1[0]).abs() > jump_x
                || (p1[1] - prev1[1]).abs() > jump_y
                || (p2[0] - prev2[0]).abs() > jump_x
                || (p2[1] - prev2[1]).abs() > jump_y)
        {
            if run_top.len() >= 2 {
                sink.fill_between_run(&run_top, &run_bot, &style)?;
            }
            run_top.clear();
            run_bot.clear();
        }
        run_top.push(s1);
        run_bot.push(s2);
        prev_proj = Some((p1, p2));
    }
    if run_top.len() >= 2 {
        sink.fill_between_run(&run_top, &run_bot, &style)?;
    }
    Ok(())
}

/// Lower `SeriesSpec::HexBin` on geographic axes.
pub fn lower_geo_hexbin<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::HexBin {
        x,
        y,
        gridsize,
        colormap,
        vmin,
        vmax,
        norm,
        alpha,
        ..
    } = series
    else {
        return Ok(());
    };
    let n = x.len().min(y.len());
    if n == 0 {
        return Ok(());
    }
    let eff_alpha = alpha.clamp(0.0, 1.0);
    if eff_alpha <= 0.0 && !S::PROFILE.strict_colormap {
        return Ok(());
    }
    let mut proj_x = Vec::with_capacity(n);
    let mut proj_y = Vec::with_capacity(n);
    for i in 0..n {
        if let Some([px, py]) = project_lonlat_shifted(x[i], y[i], geo.projection, geo.center_lon) {
            proj_x.push(px);
            proj_y.push(py);
        }
    }
    let cells = compute_hexbin(&proj_x, &proj_y, *gridsize);
    if cells.is_empty() {
        return Ok(());
    }
    let cmap = resolve_geo_cmap(spec, colormap, &theme.cmap_sequential, S::PROFILE)?;
    if eff_alpha <= 0.0 {
        return Ok(());
    }
    let counts: Vec<f64> = cells.iter().map(|c| c.count as f64).collect();
    let (lo, hi) = resolve_geo_bounds(&counts, *vmin, *vmax, false);

    sink.hexbin_begin();
    for cell in &cells {
        let col = cmap.sample(norm.normalize(cell.count as f64, lo, hi));
        let mut pts = [[0.0_f64; 2]; 6];
        let mut ok = true;
        for (k, &[vx, vy]) in cell.vertices.iter().enumerate() {
            if let Some(mp) = sink.map_proj(vx, vy) {
                pts[k] = mp;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            sink.hexbin_cell(&pts, col, eff_alpha);
        }
    }
    sink.hexbin_end();
    Ok(())
}

/// Lower a geographic [`PatchSpec`] (`Polygon`, `Circle`, `HLine`, `VLine`, `Rect`, `Arrow`) into `sink`.
pub fn try_lower_geo_patch<S: GeoSink>(
    patch: &PatchSpec,
    geo: GeoCtx,
    theme: &Theme,
    sink: &mut S,
) -> bool {
    match patch {
        PatchSpec::Polygon {
            points,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            if points.len() < 3 {
                return true;
            }
            let lonlat: Vec<(f64, f64)> = points.iter().map(|&[lon, lat]| (lon, lat)).collect();
            let projected =
                project_geo_polygon(&lonlat, geo.projection, geo.center_lon, geo.clip(), true);
            if !projected.fills.is_empty() {
                sink.patch_polygon(
                    &projected.fills,
                    *facecolor,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    *hatch,
                );
            }
            true
        }
        PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } => {
            if S::PROFILE.circle_patch_screen_space {
                if let Some([px, py]) =
                    project_lonlat_shifted(*cx, *cy, geo.projection, geo.center_lon)
                    && let Some(pos) = sink.map_proj(px, py)
                {
                    sink.patch_screen_circle(
                        pos, *radius, *facecolor, *edgecolor, *edgewidth, *alpha,
                    );
                }
                return true;
            }
            if !cx.is_finite() || !cy.is_finite() || !radius.is_finite() || *radius <= 0.0 {
                return true;
            }
            let lonlat = geo_circle_lonlat(*cx, *cy, *radius, 48);
            let projected = project_geo_polygon(
                &lonlat,
                geo.projection,
                geo.center_lon,
                geo.clip(),
                S::PROFILE.circle_patch_non_meridian_seam,
            );
            if !projected.fills.is_empty() {
                sink.patch_polygon(
                    &projected.fills,
                    *facecolor,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    *hatch,
                );
            }
            true
        }
        PatchSpec::HLine {
            y,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let sa = (color.a * *alpha).clamp(0.0, 1.0);
            if S::PROFILE.hline_vline_skip_none
                && (*linewidth <= 0.0 || sa <= 0.0 || *linestyle == LineStyle::None)
            {
                return true;
            }
            let pts = geo_hline_lonlat(*y);
            let segs = project_polyline_lonlat_shifted(&pts, geo.projection, geo.center_lon);
            let style = GeoLineStyle {
                color: *color,
                linewidth: *linewidth,
                linestyle: *linestyle,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: *alpha,
                round_caps: false,
            };
            sink.patch_line(&segs, &style);
            true
        }
        PatchSpec::VLine {
            x,
            color,
            linewidth,
            linestyle,
            alpha,
            ..
        } => {
            let sa = (color.a * *alpha).clamp(0.0, 1.0);
            if S::PROFILE.hline_vline_skip_none
                && (*linewidth <= 0.0 || sa <= 0.0 || *linestyle == LineStyle::None)
            {
                return true;
            }
            let pts = geo_vline_lonlat(*x);
            let segs = project_polyline_lonlat_shifted(&pts, geo.projection, geo.center_lon);
            let style = GeoLineStyle {
                color: *color,
                linewidth: *linewidth,
                linestyle: *linestyle,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: *alpha,
                round_caps: false,
            };
            sink.patch_line(&segs, &style);
            true
        }
        PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor,
            edgecolor,
            edgewidth,
            alpha,
            hatch,
            ..
        } if S::PROFILE.support_rect_arrow_patch => {
            let lonlat = [
                (*x, *y),
                (*x + *width, *y),
                (*x + *width, *y + *height),
                (*x, *y + *height),
            ];
            let projected =
                project_geo_polygon(&lonlat, geo.projection, geo.center_lon, geo.clip(), false);
            if !projected.fills.is_empty() {
                sink.patch_polygon(
                    &projected.fills,
                    *facecolor,
                    *edgecolor,
                    *edgewidth,
                    *alpha,
                    *hatch,
                );
            }
            true
        }
        PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color,
            linewidth,
            head_length,
            head_width,
            font_size,
            ..
        } if S::PROFILE.support_rect_arrow_patch => {
            let map_ll = |lon: f64, lat: f64| -> Option<[f64; 2]> {
                project_lonlat_shifted(lon, lat, geo.projection, geo.center_lon)
                    .and_then(|p| sink.map_proj(p[0], p[1]))
            };
            if let (Some(tail), Some(tip)) = (map_ll(xytext[0], xytext[1]), map_ll(*x, *y)) {
                sink.patch_arrow(
                    tail,
                    tip,
                    &GeoPatchArrowStyle {
                        text: text.as_deref(),
                        color: *color,
                        linewidth: *linewidth,
                        head_length: *head_length,
                        head_width: *head_width,
                        font_size: font_size.unwrap_or(theme.font_size),
                    },
                );
            }
            true
        }
        _ => false,
    }
}
