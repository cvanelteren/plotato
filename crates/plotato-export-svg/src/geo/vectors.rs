use super::orthographic::{orthographic_clip_polyline, project_geo_polyline_with_speeds};
use crate::SvgError;
use crate::util::{DataMapper2D, push_opacity_attr};
use plotato_core::{FigureSpec, compute_streamlines};
use plotato_geo::{GeoProjection, project_lonlat_shifted, project_polyline_lonlat_shifted};
use plotato_style::{Color, Theme};
use std::fmt::Write as _;

#[inline]
fn geo_local_tangent(
    lon: f64,
    lat: f64,
    sx: f64,
    sy: f64,
    projection: GeoProjection,
    center_lon: f64,
    mapper: &DataMapper2D<'_>,
) -> ((f64, f64), (f64, f64)) {
    let eps = 0.05;
    let dl = if lon + eps > 180.0 { -eps } else { eps };
    let da = if lat + eps > 89.5 { -eps } else { eps };
    let ex_dir = project_lonlat_shifted(lon + dl, lat, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = dl.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((1.0, 0.0));
    let ny_dir = project_lonlat_shifted(lon, lat + da, projection, center_lon)
        .and_then(|p| mapper.map_point(p[0], p[1]))
        .map(|(px, py)| {
            let sign = da.signum();
            let dx = (px - sx) * sign;
            let dy = (py - sy) * sign;
            let l = dx.hypot(dy).max(1e-9);
            (dx / l, dy / l)
        })
        .unwrap_or((0.0, -1.0));
    (ex_dir, ny_dir)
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

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(lon[i], lat[i], projection, center_lon)
        else {
            continue;
        };
        let Some((sx, sy)) = mapper.map_point(p0x, p0y) else {
            continue;
        };

        let (tx, ty) = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            if let Some([p1x, p1y]) =
                project_lonlat_shifted(lon[i] + u[i] * s, lat[i] + v[i] * s, projection, center_lon)
                && let Some((ex, ey)) = mapper.map_point(p1x, p1y)
            {
                (ex, ey)
            } else {
                continue;
            }
        } else {
            let (ex_dir, ny_dir) =
                geo_local_tangent(lon[i], lat[i], sx, sy, projection, center_lon, mapper);

            let factor = target_max_pt / max_mag;
            let vec_x = (u[i] * ex_dir.0 + v[i] * ny_dir.0) * factor;
            let vec_y = (u[i] * ex_dir.1 + v[i] * ny_dir.1) * factor;
            (sx + vec_x, sy + vec_y)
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
    lon: &[f64],
    lat: &[f64],
    u: &[f64],
    v: &[f64],
    color: Color,
    length_pt: f64,
    linewidth: f64,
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

    let len_pt = length_pt.max(6.0);
    let lw = linewidth.max(0.5);
    let rgb = color.to_svg_rgb();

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
        let units = (speed / 5.0).round().clamp(0.0, 200.0) as usize;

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

        let (ex_dir, ny_dir) =
            geo_local_tangent(lon[i], lat[i], px, py, projection, center_lon, mapper);
        let wx = u[i] * ex_dir.0 + v[i] * ny_dir.0;
        let wy = u[i] * ex_dir.1 + v[i] * ny_dir.1;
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
        push_geo_simple_line(out, px, py, tip_x, tip_y, color, lw, eff_alpha);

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
            push_geo_simple_line(out, bx, by, fx, fy, color, lw, eff_alpha);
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
            push_geo_simple_line(out, bx, by, fx, fy, color, lw, eff_alpha);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_geo_stream_arrow(
    out: &mut String,
    mapped: &[(f64, f64)],
    head_len: f64,
    head_hw: f64,
    col: Color,
    alpha: f32,
) {
    if mapped.len() < 2 {
        return;
    }
    let mid = mapped.len() / 2;
    let (ax, ay) = mapped[mid];
    let prev = mapped[mid.saturating_sub(1)];
    let next = mapped[(mid + 1).min(mapped.len() - 1)];
    let dx = next.0 - prev.0;
    let dy = next.1 - prev.1;
    let len = dx.hypot(dy);
    if len <= 1e-3 || !len.is_finite() {
        return;
    }
    let fa = (col.a * alpha).clamp(0.0, 1.0);
    if fa <= 0.0 {
        return;
    }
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
    projection: GeoProjection,
    center_lon: f64,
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
        if let Some(ref cm) = cmap {
            let proj_segs =
                project_geo_polyline_with_speeds(&st.points, &st.speeds, projection, center_lon);
            for seg in proj_segs {
                let mut mapped: Vec<(f64, f64, f64)> = Vec::with_capacity(seg.len());
                for (p, sp) in seg {
                    if let Some((mx, my)) = mapper.map_point(p[0], p[1]) {
                        mapped.push((mx, my, sp));
                    }
                }
                if mapped.len() < 2 {
                    continue;
                }
                for w in mapped.windows(2) {
                    let sp = 0.5 * (w[0].2 + w[1].2);
                    let col = cm.sample(mapper.color_norm.normalize(sp, smin, smax));
                    let sa = (col.a * alpha).clamp(0.0, 1.0);
                    push_geo_simple_line(out, w[0].0, w[0].1, w[1].0, w[1].1, col, lw, sa);
                }
                if arrow_size > 0.0 {
                    let mid = mapped.len() / 2;
                    let acol = cm.sample(mapper.color_norm.normalize(mapped[mid].2, smin, smax));
                    let pts_xy: Vec<(f64, f64)> =
                        mapped.iter().map(|&(mx, my, _)| (mx, my)).collect();
                    emit_geo_stream_arrow(out, &pts_xy, head_len, head_hw, acol, alpha);
                }
            }
        } else {
            let pts: Vec<(f64, f64)> = st.points.iter().map(|&[px, py]| (px, py)).collect();
            let proj_segs = if let GeoProjection::Orthographic {
                center_lon: ortho_lon,
                center_lat: ortho_lat,
            } = projection
            {
                orthographic_clip_polyline(&pts, ortho_lon, ortho_lat)
            } else {
                project_polyline_lonlat_shifted(&pts, projection, center_lon)
            };
            let sa = (base_col.a * alpha).clamp(0.0, 1.0);
            for seg in proj_segs {
                let mut mapped: Vec<(f64, f64)> = Vec::with_capacity(seg.len());
                for &[px, py] in &seg {
                    if let Some(mp) = mapper.map_point(px, py) {
                        mapped.push(mp);
                    }
                }
                if mapped.len() < 2 {
                    continue;
                }
                if sa > 0.0 {
                    let mut path_d = String::new();
                    let _ = write!(path_d, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                    for &(mx, my) in &mapped[1..] {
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
                if arrow_size > 0.0 {
                    emit_geo_stream_arrow(out, &mapped, head_len, head_hw, base_col, alpha);
                }
            }
        }
    }

    Ok(())
}
