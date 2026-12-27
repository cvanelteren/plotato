use super::push_simple_line;
use crate::SvgError;
use crate::markers::push_marker;
use crate::util::{DataMapper2D, push_opacity_attr, resolve_vmin_vmax};
use plotato_core::{
    BarbFlip, BarbIncrements, ColorNorm, FigureSpec, build_barb_geometry, compute_hexbin,
    compute_streamlines, resolve_barb_flip, resolve_barb_scalar_bounds,
    resolve_stream_segment_linewidth, sample_regular_grid_2d,
};
use plotato_style::{Color, MarkerShape, Theme};
use std::fmt::Write as _;

#[allow(clippy::too_many_arguments)]
pub(super) fn render_scatter(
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
pub(super) fn render_quiver(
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
pub(super) fn render_hexbin(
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
pub(super) fn render_streamplot(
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
    let (smin, smax) = if cmap.is_some() || linewidth_range.is_some() {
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
        if st.points.len() < 2 {
            continue;
        }
        let mut mapped: Vec<(f64, f64, f64, Option<f64>)> = Vec::with_capacity(st.points.len());
        for (idx, &[px, py]) in st.points.iter().enumerate() {
            if let Some((mx, my)) = mapper.map_point(px, py) {
                let sp = st.speeds.get(idx).copied().unwrap_or(0.0);
                let flw = linewidth_field
                    .and_then(|f| sample_regular_grid_2d(x, y, f, nrows, ncols, px, py));
                mapped.push((mx, my, sp, flw));
            }
        }
        if mapped.len() < 2 {
            continue;
        }

        if cmap.is_some() || vary_lw {
            for seg in mapped.windows(2) {
                let sp = 0.5 * (seg[0].2 + seg[1].2);
                let flw = match (seg[0].3, seg[1].3) {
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
                push_simple_line(out, seg[0].0, seg[0].1, seg[1].0, seg[1].1, col, seg_lw, sa);
            }
        } else {
            let sa = (base_col.a * alpha).clamp(0.0, 1.0);
            if sa > 0.0 {
                let mut path_d = String::new();
                let _ = write!(path_d, "M {:.2} {:.2}", mapped[0].0, mapped[0].1);
                for &(mx, my, _, _) in &mapped[1..] {
                    let _ = write!(path_d, " L {mx:.2} {my:.2}");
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
            let mid = mapped.len() / 2;
            let (ax, ay, sp, _) = mapped[mid];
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
pub(super) fn render_barbs(
    out: &mut String,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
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
    mapper: &DataMapper2D<'_>,
) -> Result<(), SvgError> {
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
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
    let sx_dir = if mapper.invert_x { -1.0 } else { 1.0 };
    let sy_dir = if mapper.invert_y { 1.0 } else { -1.0 };

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some((px, py)) = mapper.map_point(x[i], y[i]) else {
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
        let flip = resolve_barb_flip(flip_barb, i, false, y[i]);
        let geom = build_barb_geometry(
            px,
            py,
            u[i] * sx_dir,
            v[i] * sy_dir,
            speed,
            length_pt,
            flip,
            inc,
        );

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
            push_simple_line(out, a[0], a[1], b[0], b[1], pt_col, lw, eff_alpha);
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
            push_simple_line(out, a[0], a[1], b[0], b[1], pt_col, lw, eff_alpha);
        }
    }

    Ok(())
}
