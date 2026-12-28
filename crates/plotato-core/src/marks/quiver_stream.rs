//! Shared 2D Cartesian lowering for `Quiver` and `StreamPlot`.

use super::{Ink, MarkSink, QuiverDialect, Role, Scalar, ShapeStyle, StreamDialect};
use crate::{
    ColorNorm, CoreError, FigureSpec, compute_streamlines, resolve_stream_segment_linewidth,
    sample_regular_grid_2d,
};
use plotato_style::{Color, HatchPattern, Theme};

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::Quiver`.
pub struct QuiverMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub color: Color,
    pub scale: Option<f64>,
    pub linewidth: f64,
    pub head_length: f64,
    pub head_width: f64,
    pub alpha: f32,
}

/// Lower a Cartesian `Quiver` series into `k`.
pub fn lower_quiver<K: MarkSink>(m: &QuiverMark<'_>, k: &mut K) {
    let n = m.x.len().min(m.y.len()).min(m.u.len()).min(m.v.len());
    if n == 0 {
        return;
    }
    let dialect = K::PROFILE.quiver_dialect;
    match dialect {
        QuiverDialect::Svg | QuiverDialect::Wgpu => {
            if (m.color.a * m.alpha).clamp(0.0, 1.0) <= 0.0 {
                return;
            }
            let mut max_mag = 0.0_f64;
            for i in 0..n {
                if m.u[i].is_finite() && m.v[i].is_finite() {
                    max_mag = max_mag.max(m.u[i].hypot(m.v[i]));
                }
            }
            if max_mag <= 0.0 {
                return;
            }
            let pb = k.plot_box_pt();
            let (invert_x, invert_y) = k.axis_invert();
            let sx_dir = if invert_x { -1.0 } else { 1.0 };
            let sy_dir = if invert_y { 1.0 } else { -1.0 };
            let (target_max_pt, lw, eff_hl, eff_hw) = match dialect {
                QuiverDialect::Svg => (
                    (pb[2].min(pb[3]) / ((n as f64).sqrt().max(2.0) * 1.4)).clamp(10.0, 26.0),
                    m.linewidth.max(0.6),
                    m.head_length.max(1.5),
                    m.head_width.max(1.0),
                ),
                QuiverDialect::Wgpu => (
                    (pb[2].min(pb[3]) / ((n as f64).sqrt().max(2.0) * 0.90)).clamp(14.0, 34.0),
                    if m.linewidth.is_finite() {
                        (m.linewidth * 0.72).clamp(0.55, 2.2)
                    } else {
                        0.75
                    },
                    if m.head_length.is_finite() {
                        (m.head_length * 1.12).clamp(2.5, 8.0)
                    } else {
                        4.5
                    },
                    if m.head_width.is_finite() {
                        (m.head_width * 0.95).clamp(1.8, 6.0)
                    } else {
                        2.8
                    },
                ),
                QuiverDialect::Pdf => unreachable!(),
            };
            let hw = 0.5 * eff_hw;
            for i in 0..n {
                if !m.u[i].is_finite() || !m.v[i].is_finite() {
                    continue;
                }
                let Some((px, py)) = k.map_pt(m.x[i], m.y[i]) else {
                    continue;
                };
                let (tx, ty) = if let Some(s) = m.scale.filter(|s| s.is_finite() && *s > 0.0) {
                    let Some(end) = k.map_pt(m.x[i] + m.u[i] * s, m.y[i] + m.v[i] * s) else {
                        continue;
                    };
                    end
                } else {
                    let factor = target_max_pt / max_mag;
                    (px + m.u[i] * factor * sx_dir, py + m.v[i] * factor * sy_dir)
                };
                let dx = tx - px;
                let dy = ty - py;
                let len = dx.hypot(dy);
                if len < 1e-3 || !len.is_finite() {
                    continue;
                }
                let ux = dx / len;
                let uy = dy / len;
                let (perp_x, perp_y) = (-uy, ux);
                let hl = eff_hl.min(len * 0.65);
                let sx_end = tx - ux * hl;
                let sy_end = ty - uy * hl;
                k.segment(
                    Role::Round,
                    (K::S::from_f64(px), K::S::from_f64(py)),
                    (K::S::from_f64(sx_end), K::S::from_f64(sy_end)),
                    Ink {
                        color: m.color,
                        alpha: m.alpha,
                        width_pt: lw,
                    },
                );
                let head = [
                    (K::S::from_f64(tx), K::S::from_f64(ty)),
                    (
                        K::S::from_f64(sx_end + perp_x * hw),
                        K::S::from_f64(sy_end + perp_y * hw),
                    ),
                    (
                        K::S::from_f64(sx_end - perp_x * hw),
                        K::S::from_f64(sy_end - perp_y * hw),
                    ),
                ];
                k.convex_polygon(
                    &head,
                    ShapeStyle::new(m.color, None, m.alpha, HatchPattern::None),
                );
            }
        }
        QuiverDialect::Pdf => {
            let lw = m.linewidth.max(0.5);
            let data_scale = if let Some(s) = m.scale.filter(|s| s.is_finite() && *s > 0.0) {
                s
            } else {
                let max_mag = (0..n)
                    .filter_map(|i| {
                        let mag = (m.u[i] * m.u[i] + m.v[i] * m.v[i]).sqrt();
                        mag.is_finite().then_some(mag)
                    })
                    .fold(0.0_f64, f64::max)
                    .max(1e-12);
                let (xb, yb) = k.data_bounds();
                let span_x = (xb.1 - xb.0).abs().max(1e-12);
                let span_y = (yb.1 - yb.0).abs().max(1e-12);
                0.08 * span_x.min(span_y) / max_mag
            };
            let hl = (m.head_length * lw).clamp(2.5, 14.0);
            let hw = (m.head_width * lw).clamp(1.8, 10.0);
            for i in 0..n {
                if !m.u[i].is_finite() || !m.v[i].is_finite() {
                    continue;
                }
                let (Some((p0x, p0y)), Some((p1x, p1y))) = (
                    k.map_pt(m.x[i], m.y[i]),
                    k.map_pt(m.x[i] + m.u[i] * data_scale, m.y[i] + m.v[i] * data_scale),
                ) else {
                    continue;
                };
                let dx = p1x - p0x;
                let dy = p1y - p0y;
                let len = dx.hypot(dy);
                if !len.is_finite() || len < 1e-3 {
                    continue;
                }
                let ux = dx / len;
                let uy = dy / len;
                let (nx, ny) = (-uy, ux);
                let eff_hl = hl.min(len * 0.65);
                let bx = p1x - ux * eff_hl;
                let by = p1y - uy * eff_hl;
                let head = [
                    (K::S::from_f64(p1x), K::S::from_f64(p1y)),
                    (
                        K::S::from_f64(bx + nx * 0.5 * hw),
                        K::S::from_f64(by + ny * 0.5 * hw),
                    ),
                    (
                        K::S::from_f64(bx - nx * 0.5 * hw),
                        K::S::from_f64(by - ny * 0.5 * hw),
                    ),
                ];
                k.convex_polygon(
                    &head,
                    ShapeStyle::new(m.color, None, m.alpha, HatchPattern::None),
                );
                k.segment(
                    Role::Plain,
                    (K::S::from_f64(p0x), K::S::from_f64(p0y)),
                    (K::S::from_f64(bx), K::S::from_f64(by)),
                    Ink {
                        color: m.color,
                        alpha: m.alpha,
                        width_pt: lw,
                    },
                );
            }
        }
    }
}

/// Borrowed parameters for lowering a Cartesian `SeriesSpec::StreamPlot`.
pub struct StreamPlotMark<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub u: &'a [f64],
    pub v: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
    pub density: f64,
    pub color: Option<Color>,
    pub colormap: Option<&'a str>,
    pub linewidth: f64,
    pub arrow_size: f64,
    pub alpha: f32,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub linewidth_range: Option<(f64, f64)>,
    pub linewidth_field: Option<&'a [f64]>,
}

/// Lower a Cartesian `StreamPlot` series into `k`.
pub fn lower_streamplot<K: MarkSink>(
    m: &StreamPlotMark<'_>,
    spec: &FigureSpec,
    color_norm: &ColorNorm,
    theme: &Theme,
    k: &mut K,
) -> Result<(), CoreError> {
    if k.try_streamplot_fast(m, spec, color_norm, theme)? {
        return Ok(());
    }
    let streams = compute_streamlines(m.x, m.y, m.u, m.v, m.nrows, m.ncols, m.density);
    if streams.is_empty() {
        return Ok(());
    }
    let dialect = K::PROFILE.stream_dialect;
    let cmap = match dialect {
        StreamDialect::Pdf => {
            if m.color.is_none() || m.colormap.is_some() {
                let name = m.colormap.or(if m.color.is_none() {
                    Some(theme.cmap_sequential.as_str())
                } else {
                    None
                });
                match name {
                    Some(n) => Some(k.resolve_colormap(spec, n)?),
                    None => None,
                }
            } else {
                None
            }
        }
        StreamDialect::Svg | StreamDialect::Wgpu => match m.colormap {
            Some(name) => Some(k.resolve_colormap(spec, name)?),
            None => None,
        },
    };

    let (smin, smax) = if cmap.is_some() || m.linewidth_range.is_some() {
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
        let dhi = if hi.is_finite() {
            if dialect == StreamDialect::Pdf && (hi - dlo).abs() < 1e-15 {
                dlo + 1.0
            } else {
                hi
            }
        } else {
            1.0
        };
        (
            m.vmin.filter(|v| v.is_finite()).unwrap_or(dlo),
            m.vmax.filter(|v| v.is_finite()).unwrap_or(dhi),
        )
    } else {
        (0.0, 1.0)
    };

    let base_col = m.color.unwrap_or_else(|| theme.cycle.color_at(0));
    let base_lw = match dialect {
        StreamDialect::Svg => m.linewidth.max(0.5),
        StreamDialect::Pdf => m.linewidth.max(0.4),
        StreamDialect::Wgpu => {
            if m.linewidth.is_finite() {
                m.linewidth.max(0.6)
            } else {
                1.0
            }
        }
    };
    let vary_lw = m.linewidth_range.is_some() || m.linewidth_field.is_some();
    let eff_alpha = if dialect == StreamDialect::Pdf {
        m.alpha.clamp(0.0, 1.0)
    } else {
        m.alpha
    };

    let mut mapped: Vec<(f64, f64, f64, Option<f64>)> = Vec::with_capacity(64);
    let mut poly_pts: Vec<(K::S, K::S)> = Vec::with_capacity(64);
    for st in &streams {
        if st.points.len() < 2 {
            continue;
        }
        mapped.clear();
        for (idx, &[px, py]) in st.points.iter().enumerate() {
            if let Some((mx, my)) = k.map_pt(px, py) {
                let sp = st.speeds.get(idx).copied().unwrap_or(0.0);
                let flw = m
                    .linewidth_field
                    .and_then(|f| sample_regular_grid_2d(m.x, m.y, f, m.nrows, m.ncols, px, py));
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
                    m.linewidth_range,
                    smin,
                    smax,
                    color_norm,
                );
                let col = if let Some(ref cm) = cmap {
                    cm.sample(color_norm.normalize(sp, smin, smax))
                } else {
                    base_col
                };
                k.segment(
                    Role::Round,
                    (K::S::from_f64(seg[0].0), K::S::from_f64(seg[0].1)),
                    (K::S::from_f64(seg[1].0), K::S::from_f64(seg[1].1)),
                    Ink {
                        color: col,
                        alpha: eff_alpha,
                        width_pt: seg_lw,
                    },
                );
            }
        } else {
            poly_pts.clear();
            poly_pts.extend(
                mapped
                    .iter()
                    .map(|&(mx, my, _, _)| (K::S::from_f64(mx), K::S::from_f64(my))),
            );
            k.solid_polyline(
                &poly_pts,
                Ink {
                    color: base_col,
                    alpha: eff_alpha,
                    width_pt: base_lw,
                },
            );
        }

        emit_stream_arrow(
            dialect,
            &mapped,
            m.arrow_size,
            cmap.as_ref(),
            base_col,
            eff_alpha,
            smin,
            smax,
            color_norm,
            k,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn emit_stream_arrow<K: MarkSink>(
    dialect: StreamDialect,
    mapped: &[(f64, f64, f64, Option<f64>)],
    arrow_size: f64,
    cmap: Option<&plotato_style::Colormap>,
    base_col: Color,
    eff_alpha: f32,
    smin: f64,
    smax: f64,
    color_norm: &ColorNorm,
    k: &mut K,
) {
    match dialect {
        StreamDialect::Svg => {
            if arrow_size <= 0.0 {
                return;
            }
            let head_len = arrow_size.max(3.5);
            let head_hw = 0.42 * head_len;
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
                let (px, py) = (-uy, ux);
                let tip_x = ax + 0.5 * head_len * ux;
                let tip_y = ay + 0.5 * head_len * uy;
                let base_x = ax - 0.5 * head_len * ux;
                let base_y = ay - 0.5 * head_len * uy;
                let acol = cmap
                    .map(|cm| cm.sample(color_norm.normalize(sp, smin, smax)))
                    .unwrap_or(base_col);
                if (acol.a * eff_alpha).clamp(0.0, 1.0) > 0.0 {
                    let head = [
                        (K::S::from_f64(tip_x), K::S::from_f64(tip_y)),
                        (
                            K::S::from_f64(base_x + px * head_hw),
                            K::S::from_f64(base_y + py * head_hw),
                        ),
                        (
                            K::S::from_f64(base_x - px * head_hw),
                            K::S::from_f64(base_y - py * head_hw),
                        ),
                    ];
                    k.convex_polygon(
                        &head,
                        ShapeStyle::new(acol, None, eff_alpha, HatchPattern::None),
                    );
                }
            }
        }
        StreamDialect::Pdf => {
            let hl = (5.0 * arrow_size.max(0.4)).clamp(2.5, 14.0);
            let hw = (3.6 * arrow_size.max(0.4)).clamp(1.8, 10.0);
            let mid_idx = (mapped.len() / 2).clamp(1, mapped.len() - 1);
            let p_prev = mapped[mid_idx - 1];
            let p_curr = mapped[mid_idx];
            let acol = cmap
                .map(|cm| {
                    let s_mid = 0.5 * (p_prev.2 + p_curr.2);
                    cm.sample(color_norm.normalize(s_mid, smin, smax))
                })
                .unwrap_or(base_col);
            let dx = p_curr.0 - p_prev.0;
            let dy = p_curr.1 - p_prev.1;
            let seg_len = dx.hypot(dy);
            if seg_len > 1e-3 {
                let ux = dx / seg_len;
                let uy = dy / seg_len;
                let tip_x = p_curr.0 + ux * 0.5 * hl;
                let tip_y = p_curr.1 + uy * 0.5 * hl;
                let tdx = tip_x - p_prev.0;
                let tdy = tip_y - p_prev.1;
                let tlen = tdx.hypot(tdy);
                if tlen.is_finite() && tlen >= 1e-3 {
                    let tux = tdx / tlen;
                    let tuy = tdy / tlen;
                    let (nx, ny) = (-tuy, tux);
                    let eff_hl = hl.min(tlen * 0.95);
                    let bx = tip_x - tux * eff_hl;
                    let by = tip_y - tuy * eff_hl;
                    let head = [
                        (K::S::from_f64(tip_x), K::S::from_f64(tip_y)),
                        (
                            K::S::from_f64(bx + nx * 0.5 * hw),
                            K::S::from_f64(by + ny * 0.5 * hw),
                        ),
                        (
                            K::S::from_f64(bx - nx * 0.5 * hw),
                            K::S::from_f64(by - ny * 0.5 * hw),
                        ),
                    ];
                    k.convex_polygon(
                        &head,
                        ShapeStyle::new(acol, None, eff_alpha, HatchPattern::None),
                    );
                }
            }
        }
        StreamDialect::Wgpu => {
            if !arrow_size.is_finite() || arrow_size <= 0.0 {
                return;
            }
            let scaled = if arrow_size <= 2.5 {
                arrow_size * 5.2
            } else {
                arrow_size * 0.75
            };
            let head_len = scaled.clamp(3.6, 6.5);
            let head_w = head_len * 0.62;
            let mut total_len = 0.0_f64;
            for seg in mapped.windows(2) {
                total_len += (seg[1].0 - seg[0].0).hypot(seg[1].1 - seg[0].1);
            }
            if total_len < 12.0 {
                return;
            }
            let half_len = 0.5 * total_len;
            let mut accum = 0.0_f64;
            for seg_idx in 0..(mapped.len() - 1) {
                let p0 = mapped[seg_idx];
                let p1 = mapped[seg_idx + 1];
                let dx = p1.0 - p0.0;
                let dy = p1.1 - p0.1;
                let seg_len = dx.hypot(dy);
                if seg_len <= 1e-6 {
                    continue;
                }
                if accum + seg_len >= half_len || seg_idx == mapped.len() - 2 {
                    let t = ((half_len - accum) / seg_len).clamp(0.0, 1.0);
                    let mx = p0.0 + dx * t;
                    let my = p0.1 + dy * t;
                    let ux = dx / seg_len;
                    let uy = dy / seg_len;
                    let (px, py) = (-uy, ux);
                    let tip_x = mx + ux * (0.5 * head_len);
                    let tip_y = my + uy * (0.5 * head_len);
                    let base_x = tip_x - ux * head_len;
                    let base_y = tip_y - uy * head_len;
                    let hw = 0.5 * head_w;
                    let acol = cmap
                        .map(|cm| {
                            let sp = (1.0 - t) * p0.2 + t * p1.2;
                            cm.sample(color_norm.normalize(sp, smin, smax))
                        })
                        .unwrap_or(base_col);
                    let head = [
                        (K::S::from_f64(tip_x), K::S::from_f64(tip_y)),
                        (
                            K::S::from_f64(base_x + px * hw),
                            K::S::from_f64(base_y + py * hw),
                        ),
                        (
                            K::S::from_f64(base_x - px * hw),
                            K::S::from_f64(base_y - py * hw),
                        ),
                    ];
                    k.convex_polygon(
                        &head,
                        ShapeStyle::new(acol, None, eff_alpha, HatchPattern::None),
                    );
                    break;
                }
                accum += seg_len;
            }
        }
    }
}
