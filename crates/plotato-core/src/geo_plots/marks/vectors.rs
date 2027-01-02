//! Geographic `Quiver`, `Barbs`, and `StreamPlot` vector-field lowering.

use crate::geo_vectors::compute_geo_streamlines;
use crate::norm::ColorNorm;
use crate::spec::{FigureSpec, SeriesSpec};
use crate::{
    CoreError, build_barb_geometry, resolve_barb_flip, resolve_barb_scalar_bounds,
    resolve_stream_segment_linewidth, stream_arrow_anchors,
};
use plotato_geo::{project_lonlat_shifted, transform_vector};
use plotato_style::Theme;

use super::{GeoArrowStyle, GeoCtx, GeoSink, resolve_geo_cmap};

/// Lower `SeriesSpec::Quiver` on geographic axes.
pub fn lower_geo_quiver<S: GeoSink>(series: &SeriesSpec, geo: GeoCtx, sink: &mut S) {
    let SeriesSpec::Quiver {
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
    } = series
    else {
        return;
    };
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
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

    let (pw, ph) = sink.plot_size_pt();
    let target_max_pt = (pw.min(ph) / ((n as f64).sqrt().max(2.0) * 1.4)).clamp(10.0, 26.0);
    let (sx_scale, sy_scale, sx_sign, sy_sign) = sink.screen_scale();

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let mag = u[i].hypot(v[i]);
        if !mag.is_finite() || mag <= 1e-12 {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(x[i], y[i], geo.projection, geo.center_lon)
        else {
            continue;
        };
        let Some(tail) = sink.map_proj(p0x, p0y) else {
            continue;
        };
        let Some([ut, vt]) =
            transform_vector(x[i], y[i], u[i], v[i], geo.projection, geo.center_lon)
        else {
            continue;
        };
        let vx_s = ut * sx_scale * sx_sign;
        let vy_s = vt * sy_scale * sy_sign;
        let vlen = vx_s.hypot(vy_s);
        if !vlen.is_finite() || vlen <= 1e-12 {
            continue;
        }
        let tip = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
            [tail[0] + vx_s * s, tail[1] + vy_s * s]
        } else {
            let desired = (mag / max_mag) * target_max_pt;
            [
                tail[0] + (vx_s / vlen) * desired,
                tail[1] + (vy_s / vlen) * desired,
            ]
        };
        sink.quiver_arrow(
            tail,
            tip,
            &GeoArrowStyle {
                color: *color,
                linewidth: *linewidth,
                head_length: *head_length,
                head_width: *head_width,
                alpha: *alpha,
            },
        );
    }
}

/// Lower `SeriesSpec::Barbs` on geographic axes.
pub fn lower_geo_barbs<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::Barbs {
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
    } = series
    else {
        return Ok(());
    };
    let n = x.len().min(y.len()).min(u.len()).min(v.len());
    if n == 0 {
        return Ok(());
    }
    let cmap = match colormap.as_deref() {
        Some(name) => Some(resolve_geo_cmap(
            spec,
            name,
            &theme.cmap_sequential,
            S::PROFILE,
        )?),
        None => None,
    };
    let (cmin, cmax) = if cmap.is_some() {
        resolve_barb_scalar_bounds(&u[..n], &v[..n], c_values.as_deref(), *vmin, *vmax)
    } else {
        (0.0, 1.0)
    };
    let inc = increments.unwrap_or_default();
    let lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else if S::PROFILE.barb_lw_fallback > 0.0 {
        S::PROFILE.barb_lw_fallback
    } else {
        0.5
    };
    let (sx_scale, sy_scale, sx_sign, sy_sign) = sink.screen_scale();

    for i in 0..n {
        if !u[i].is_finite() || !v[i].is_finite() {
            continue;
        }
        let Some([p0x, p0y]) = project_lonlat_shifted(x[i], y[i], geo.projection, geo.center_lon)
        else {
            continue;
        };
        let Some([px, py]) = sink.map_proj(p0x, p0y) else {
            continue;
        };
        let speed = u[i].hypot(v[i]);
        if !speed.is_finite() {
            continue;
        }
        let pt_col = if let Some(ref cm) = cmap {
            let scalar = c_values
                .as_deref()
                .and_then(|cv| cv.get(i).copied())
                .unwrap_or(speed);
            if !scalar.is_finite() {
                continue;
            }
            cm.sample(color_norm.normalize(scalar, cmin, cmax))
        } else {
            *color
        };
        let eff_alpha = (pt_col.a * *alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            continue;
        }

        let (wx, wy) = if speed > 1e-12 {
            let Some([ut, vt]) =
                transform_vector(x[i], y[i], u[i], v[i], geo.projection, geo.center_lon)
            else {
                continue;
            };
            (ut * sx_scale * sx_sign, vt * sy_scale * sy_sign)
        } else {
            (0.0, 0.0)
        };
        let flip = resolve_barb_flip(flip_barb.as_ref(), i, true, y[i]);
        let geom = build_barb_geometry(px, py, wx, wy, speed, *length_pt, flip, inc);

        if let Some(r) = geom.calm_radius {
            sink.barb_calm([px, py], r, pt_col, lw, *alpha);
            continue;
        }
        if let Some((a, b)) = geom.shaft {
            sink.barb_segment(a, b, pt_col, lw, *alpha);
        }
        for tri in &geom.flags {
            sink.barb_flag(tri, pt_col, *alpha);
        }
        for &(a, b) in &geom.barbs {
            sink.barb_segment(a, b, pt_col, lw, *alpha);
        }
    }
    Ok(())
}

/// Lower `SeriesSpec::StreamPlot` on geographic axes.
pub fn lower_geo_streamplot<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut S,
) -> Result<(), CoreError> {
    let SeriesSpec::StreamPlot {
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
    } = series
    else {
        return Ok(());
    };
    let streams = compute_geo_streamlines(
        x,
        y,
        u,
        v,
        linewidth_field.as_deref(),
        *nrows,
        *ncols,
        *density,
        geo.projection,
        geo.center_lon,
        geo.lonlim,
        geo.latlim,
        geo.boundinglat,
    );
    if streams.is_empty() {
        return Ok(());
    }
    let cmap = match colormap.as_deref() {
        Some(name) => Some(resolve_geo_cmap(
            spec,
            name,
            &theme.cmap_sequential,
            S::PROFILE,
        )?),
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
    let base_lw = if linewidth.is_finite() {
        linewidth.max(0.5)
    } else if S::PROFILE.stream_lw_fallback > 0.0 {
        S::PROFILE.stream_lw_fallback
    } else {
        0.5
    };
    let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
    let draw_arrows = arrow_size.is_finite() && *arrow_size > 0.0;
    let head_len = arrow_size.max(3.5);
    let head_hw = 0.42 * head_len;
    let a_mul = alpha.clamp(0.0, 1.0);

    for st in &streams {
        for (seg_idx, seg) in st.segments.iter().enumerate() {
            let spds = &st.speed_segments[seg_idx];
            let wds = st.width_segments.get(seg_idx);
            let mut mapped: Vec<[f64; 2]> = Vec::with_capacity(seg.len());
            let mut mapped_sp: Vec<f64> = Vec::with_capacity(seg.len());
            let mut mapped_wd: Vec<Option<f64>> = Vec::with_capacity(seg.len());
            for (k, &[px, py]) in seg.iter().enumerate() {
                if let Some(mp) = sink.map_proj(px, py) {
                    mapped.push(mp);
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
                        *linewidth_range,
                        smin,
                        smax,
                        color_norm,
                    );
                    if seg_lw <= 0.0 {
                        continue;
                    }
                    let col = if let Some(ref cm) = cmap {
                        cm.sample(color_norm.normalize(sp, smin, smax))
                    } else {
                        base_col
                    };
                    sink.stream_segment(mapped[k], mapped[k + 1], col, seg_lw, a_mul);
                }
            } else {
                sink.stream_polyline(&mapped, base_col, base_lw, a_mul);
            }

            if draw_arrows {
                for anchor in stream_arrow_anchors(&mapped, head_len) {
                    let sp = mapped_sp.get(anchor.vertex_idx).copied().unwrap_or(0.0);
                    let flw = mapped_wd.get(anchor.vertex_idx).copied().flatten();
                    let seg_lw = resolve_stream_segment_linewidth(
                        sp,
                        flw,
                        base_lw,
                        *linewidth_range,
                        smin,
                        smax,
                        color_norm,
                    );
                    if seg_lw <= 0.0 {
                        continue;
                    }
                    let scale_h = if vary_lw {
                        (seg_lw / base_lw.max(0.5)).sqrt().clamp(0.75, 1.45)
                    } else {
                        1.0
                    };
                    let acol = if let Some(ref cm) = cmap {
                        cm.sample(color_norm.normalize(sp, smin, smax))
                    } else {
                        base_col
                    };
                    let hl = head_len * scale_h;
                    let hw = head_hw * scale_h;
                    let ux = anchor.dir[0];
                    let uy = anchor.dir[1];
                    let px = -uy;
                    let py = ux;
                    let tip = [anchor.pos[0] + 0.5 * hl * ux, anchor.pos[1] + 0.5 * hl * uy];
                    let base = [anchor.pos[0] - 0.5 * hl * ux, anchor.pos[1] - 0.5 * hl * uy];
                    let b1 = [base[0] + px * hw, base[1] + py * hw];
                    let b2 = [base[0] - px * hw, base[1] - py * hw];
                    sink.stream_arrow(&[tip, b1, b2], acol, a_mul);
                }
            }
        }
    }
    Ok(())
}
