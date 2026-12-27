use crate::SvgError;
use crate::util::{DataMapper2D, push_opacity_attr};
use plotato_core::{
    BarbFlip, BarbIncrements, FigureSpec, build_barb_geometry, compute_geo_streamlines,
    resolve_barb_flip, resolve_barb_scalar_bounds, resolve_stream_segment_linewidth,
    stream_arrow_anchors,
};
use plotato_geo::{GeoProjection, project_lonlat_shifted, transform_vector};
use plotato_style::{Color, Theme};
use std::fmt::Write as _;

#[inline]
fn geo_screen_scale(mapper: &DataMapper2D<'_>) -> (f64, f64, f64, f64) {
    let sx_scale = mapper.plot_box.width / (mapper.x_bounds.1 - mapper.x_bounds.0).abs().max(1e-12);
    let sy_scale =
        mapper.plot_box.height / (mapper.y_bounds.1 - mapper.y_bounds.0).abs().max(1e-12);
    let sx_sign = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_sign = if mapper.invert_y { 1.0 } else { -1.0 };
    (sx_scale, sy_scale, sx_sign, sy_sign)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_quiver(
    out: &mut String,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    scale: Option<f64>,
    linewidth: f64,
    head_length: f64,
    head_width: f64,
    alpha: f32,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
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
            max_mag = max_mag.max(u[i].hypot(v[i]));
        }
    }
    if max_mag <= 0.0 {
        return;
    }

    let target_max_pt = (mapper.plot_box.width.min(mapper.plot_box.height)
        / ((n as f64).sqrt().max(2.0) * 1.4))
        .clamp(10.0, 26.0);
    let lw = linewidth.max(0.6);
    let (sx_scale, sy_scale, sx_sign, sy_sign) = geo_screen_scale(mapper);

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let mag = u[i].hypot(v[i]);
        if !mag.is_finite() || mag <= 1e-12 {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((sx, sy)) = mapper.map_point(p0x, p0y) else {
            continue;
        };
        let Some([ut, vt]) = transform_vector(lon[i], lat[i], u[i], v[i], projection, center_lon)
        else {
            continue;
        };
        let vx_s = ut * sx_scale * sx_sign;
        let vy_s = vt * sy_scale * sy_sign;
        let vlen = vx_s.hypot(vy_s);
        if !vlen.is_finite() || vlen <= 1e-12 {
            continue;
        }

        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            (sx + vx_s * s, sy + vy_s * s)
        } else {
            let desired = (mag / max_mag) * target_max_pt;
            (sx + (vx_s / vlen) * desired, sy + (vy_s / vlen) * desired)
        };

        let dx = tx - sx;
        let dy = ty - sy;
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
        let shaft_x = tx - ux * hl;
        let shaft_y = ty - uy * hl;

        let _ = write!(
            out,
            "<line x1=\"{sx:.2}\" y1=\"{sy:.2}\" x2=\"{shaft_x:.2}\" y2=\"{shaft_y:.2}\" stroke=\"{}\" stroke-width=\"{lw:.2}\" stroke-linecap=\"round\"",
            color.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", eff_alpha);
        out.push_str("/>\n");

        let bx1 = shaft_x + perp_x * hw;
        let by1 = shaft_y + perp_y * hw;
        let bx2 = shaft_x - perp_x * hw;
        let by2 = shaft_y - perp_y * hw;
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
fn push_geo_simple_line(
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

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_barbs(
    out: &mut String,
    spec: &FigureSpec,
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
    alpha: f32,
    increments: Option<BarbIncrements>,
    flip_barb: Option<&BarbFlip>,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = lon.len().min(lat.len()).min(u.len()).min(v.len());
    if n == 0 {
        return Ok(());
    }
    let cmap = match colormap {
        Some(name) => Some(spec.resolve_colormap(name)?),
        None => None,
    };
    let (cmin, cmax) = if cmap.is_some() {
        resolve_barb_scalar_bounds(&u[..n], &v[..n], c_values, vmin, vmax)
    } else {
        (0.0, 1.0)
    };
    let inc = increments.unwrap_or_default();
    let lw = linewidth.max(0.5);
    let (sx_scale, sy_scale, sx_sign, sy_sign) = geo_screen_scale(mapper);

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((px, py)) = mapper.map_point(p0x, p0y) else {
            continue;
        };
        let speed = u[i].hypot(v[i]);
        if !speed.is_finite() {
            continue;
        }

        let pt_col = if let Some(ref cm) = cmap {
            let scalar = c_values.and_then(|cv| cv.get(i).copied()).unwrap_or(speed);
            if !scalar.is_finite() {
                continue;
            }
            cm.sample(mapper.color_norm.normalize(scalar, cmin, cmax))
        } else {
            color
        };
        let eff_alpha = (pt_col.a * alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            continue;
        }
        let rgb = pt_col.to_svg_rgb();

        let (wx, wy) = if speed > 1e-12 {
            let Some([ut, vt]) =
                transform_vector(lon[i], lat[i], u[i], v[i], projection, center_lon)
            else {
                continue;
            };
            (ut * sx_scale * sx_sign, vt * sy_scale * sy_sign)
        } else {
            (0.0, 0.0)
        };
        let flip = resolve_barb_flip(flip_barb, i, true, lat[i]);
        let geom = build_barb_geometry(px, py, wx, wy, speed, length_pt, flip, inc);

        if let Some(r) = geom.calm_radius {
            let _ = write!(
                out,
                "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{r:.2}\" fill=\"none\" stroke=\"{rgb}\" stroke-width=\"{lw:.2}\""
            );
            push_opacity_attr(out, "stroke-opacity", eff_alpha);
            out.push_str("/>\n");
            continue;
        }
        if let Some((a, b)) = geom.shaft {
            push_geo_simple_line(out, a[0], a[1], b[0], b[1], pt_col, lw, eff_alpha);
        }
        for tri in &geom.flags {
            let _ = write!(
                out,
                "<polygon points=\"{:.2},{:.2} {:.2},{:.2} {:.2},{:.2}\" fill=\"{rgb}\"",
                tri[0][0], tri[0][1], tri[1][0], tri[1][1], tri[2][0], tri[2][1]
            );
            push_opacity_attr(out, "fill-opacity", eff_alpha);
            out.push_str("/>\n");
        }
        for &(a, b) in &geom.barbs {
            push_geo_simple_line(out, a[0], a[1], b[0], b[1], pt_col, lw, eff_alpha);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_geo_stream_arrow(
    out: &mut String,
    pos: [f64; 2],
    dir: [f64; 2],
    head_len: f64,
    head_hw: f64,
    col: Color,
    alpha: f32,
) {
    let fa = (col.a * alpha).clamp(0.0, 1.0);
    if fa <= 0.0 {
        return;
    }
    let ux = dir[0];
    let uy = dir[1];
    let perp_x = -uy;
    let perp_y = ux;
    let tip_x = pos[0] + 0.5 * head_len * ux;
    let tip_y = pos[1] + 0.5 * head_len * uy;
    let base_x = pos[0] - 0.5 * head_len * ux;
    let base_y = pos[1] - 0.5 * head_len * uy;
    let bx1 = base_x + perp_x * head_hw;
    let by1 = base_y + perp_y * head_hw;
    let bx2 = base_x - perp_x * head_hw;
    let by2 = base_y - perp_y * head_hw;
    let _ = write!(
        out,
        "<polygon points=\"{tip_x:.2},{tip_y:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
        col.to_svg_rgb()
    );
    push_opacity_attr(out, "fill-opacity", fa);
    out.push_str("/>\n");
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_geo_streamplot(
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
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth_range: Option<(f64, f64)>,
    linewidth_field: Option<&[f64]>,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), SvgError> {
    let streams = compute_geo_streamlines(
        x,
        y,
        u,
        v,
        linewidth_field,
        nrows,
        ncols,
        density,
        projection,
        center_lon,
        lonlim,
        latlim,
        boundinglat,
    );
    if streams.is_empty() {
        return Ok(());
    }
    let cmap = match colormap {
        Some(name) => Some(spec.resolve_colormap(name)?),
        None => None,
    };
    let (smin, smax) = if cmap.is_some() || linewidth_range.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for st in &streams {
            for seg_sp in &st.speed_segments {
                for &sp in seg_sp {
                    if sp.is_finite() {
                        lo = lo.min(sp);
                        hi = hi.max(sp);
                    }
                }
            }
        }
        let dlo = if lo.is_finite() { lo } else { 0.0 };
        let dhi = if hi.is_finite() { hi } else { 1.0 };
        (
            vmin.filter(|v| v.is_finite()).unwrap_or(dlo),
            vmax.filter(|v| v.is_finite()).unwrap_or(dhi),
        )
    } else {
        (0.0, 1.0)
    };

    let base_col = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let base_lw = linewidth.max(0.5);
    let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;

    for st in &streams {
        for (seg_idx, seg) in st.segments.iter().enumerate() {
            let spds = &st.speed_segments[seg_idx];
            let wds = st.width_segments.get(seg_idx);
            let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(seg.len());
            let mut mapped_sp: Vec<f64> = Vec::with_capacity(seg.len());
            let mut mapped_wd: Vec<Option<f64>> = Vec::with_capacity(seg.len());
            for (k, &[px, py]) in seg.iter().enumerate() {
                if let Some((mx, my)) = mapper.map_point(px, py) {
                    mapped.push([mx, my]);
                    mapped_sp.push(spds.get(k).copied().unwrap_or(0.0));
                    mapped_wd.push(wds.and_then(|v| v.get(k).copied()));
                }
            }
            if mapped.len() < 2 {
                continue;
            }

            if cmap.is_some() || vary_lw {
                for k in 0..(mapped.len() - 1) {
                    let sp = 0.5 * (mapped_sp[k] + mapped_sp[k + 1]);
                    let flw = match (mapped_wd[k], mapped_wd[k + 1]) {
                        (Some(a), Some(b)) => Some(0.5 * (a + b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    let seg_lw = resolve_stream_segment_linewidth(
                        sp,
                        flw,
                        base_lw,
                        linewidth_range,
                        smin,
                        smax,
                        mapper.color_norm,
                    );
                    let col = if let Some(ref cm) = cmap {
                        cm.sample(mapper.color_norm.normalize(sp, smin, smax))
                    } else {
                        base_col
                    };
                    let sa = (col.a * alpha).clamp(0.0, 1.0);
                    push_geo_simple_line(
                        out,
                        mapped[k][0],
                        mapped[k][1],
                        mapped[k + 1][0],
                        mapped[k + 1][1],
                        col,
                        seg_lw,
                        sa,
                    );
                }
            } else {
                let sa = (base_col.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let mut path_d = String::new();
                    let _ = write!(path_d, "M {:.2} {:.2}", mapped[0][0], mapped[0][1]);
                    for p in &mapped[1..] {
                        let _ = write!(path_d, " L {:.2} {:.2}", p[0], p[1]);
                    }
                    let _ = write!(
                        out,
                        "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{base_lw:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                        base_col.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                    out.push_str("/>\n");
                }
            }

            if arrow_size > 0.0 {
                for anchor in stream_arrow_anchors(&mapped, head_len) {
                    let sp = mapped_sp.get(anchor.vertex_idx).copied().unwrap_or(0.0);
                    let flw = mapped_wd.get(anchor.vertex_idx).copied().flatten();
                    let seg_lw = resolve_stream_segment_linewidth(
                        sp,
                        flw,
                        base_lw,
                        linewidth_range,
                        smin,
                        smax,
                        mapper.color_norm,
                    );
                    let scale_h = if vary_lw {
                        (seg_lw / base_lw.max(0.5)).sqrt().clamp(0.75, 1.45)
                    } else {
                        1.0
                    };
                    let acol = if let Some(ref cm) = cmap {
                        cm.sample(mapper.color_norm.normalize(sp, smin, smax))
                    } else {
                        base_col
                    };
                    emit_geo_stream_arrow(
                        out,
                        anchor.pos,
                        anchor.dir,
                        head_len * scale_h,
                        head_hw * scale_h,
                        acol,
                        alpha,
                    );
                }
            }
        }
    }

    Ok(())
}
