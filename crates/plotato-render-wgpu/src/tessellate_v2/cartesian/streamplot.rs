//! Cartesian 2D streamline field (`StreamPlot`) tessellation.

use plotato_core::{ColorNorm, FigureSpec, compute_streamlines};
use plotato_style::{Color, Theme};

use crate::WgpuError;
use crate::tessellate::{DataMapper2D, MeshBuilder2D, color_to_arr, resolve_cmap};

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_streamplot(
    b2: &mut MeshBuilder2D,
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
    norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let streamlines = compute_streamlines(x, y, u, v, nrows, ncols, density);
    if streamlines.is_empty() {
        return Ok(());
    }

    let cmap = colormap.map(|name| resolve_cmap(spec, name));
    let (sp_lo, sp_hi) = if cmap.is_some() || linewidth_range.is_some() {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for sl in &streamlines {
            for &s in &sl.speeds {
                if s.is_finite() {
                    lo = lo.min(s);
                    hi = hi.max(s);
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

    let base_color = color.unwrap_or_else(|| theme.cycle.color_at(0));
    let base_lw = if linewidth.is_finite() {
        linewidth.max(0.6)
    } else {
        1.0
    };
    let vary_lw = linewidth_range.is_some() || linewidth_field.is_some();
    let draw_arrows = arrow_size.is_finite() && arrow_size > 0.0;
    let head_len = if draw_arrows {
        let scaled = if arrow_size <= 2.5 {
            arrow_size * 5.2
        } else {
            arrow_size * 0.75
        };
        scaled.clamp(3.6, 6.5)
    } else {
        0.0
    };
    let head_w = head_len * 0.62;

    let mut mapped_pts = Vec::with_capacity(64);
    let mut mapped_speeds = Vec::with_capacity(64);
    let mut mapped_widths = Vec::with_capacity(64);
    for sl in &streamlines {
        if sl.points.len() < 2 {
            continue;
        }
        mapped_pts.clear();
        mapped_speeds.clear();
        mapped_widths.clear();
        for (idx, &[px, py]) in sl.points.iter().enumerate() {
            if let Some(mp) = mapper.map_point(px, py) {
                mapped_pts.push(mp);
                mapped_speeds.push(sl.speeds.get(idx).copied().unwrap_or(0.0));
                let flw = linewidth_field.and_then(|f| {
                    plotato_core::sample_regular_grid_2d(x, y, f, nrows, ncols, px, py)
                });
                mapped_widths.push(flw);
            }
        }
        if mapped_pts.len() < 2 {
            continue;
        }

        if cmap.is_some() || vary_lw {
            for seg_idx in 0..(mapped_pts.len() - 1) {
                let p0 = mapped_pts[seg_idx];
                let p1 = mapped_pts[seg_idx + 1];
                let sp = 0.5 * (mapped_speeds[seg_idx] + mapped_speeds[seg_idx + 1]);
                let flw = match (mapped_widths[seg_idx], mapped_widths[seg_idx + 1]) {
                    (Some(a), Some(b)) => Some(0.5 * (a + b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => None,
                };
                let seg_lw = plotato_core::resolve_stream_segment_linewidth(
                    sp,
                    flw,
                    base_lw,
                    linewidth_range,
                    sp_lo,
                    sp_hi,
                    norm,
                );
                let col = if let Some(ref cm) = cmap {
                    color_to_arr(cm.sample(norm.normalize(sp, sp_lo, sp_hi)), alpha)
                } else {
                    color_to_arr(base_color, alpha)
                };
                b2.push_line_segment(p0.0, p0.1, p1.0, p1.1, seg_lw, col);
            }
        } else {
            let col = color_to_arr(base_color, alpha);
            b2.push_solid_polyline(&mapped_pts, base_lw, col);
        }

        if !draw_arrows {
            continue;
        }

        let mut total_len = 0.0_f64;
        for seg in mapped_pts.windows(2) {
            total_len += (seg[1].0 - seg[0].0).hypot(seg[1].1 - seg[0].1);
        }
        if total_len < 12.0 {
            continue;
        }

        // Draw one crisp small arrowhead centered at the arc-length midpoint of the streamline.
        let half_len = 0.5 * total_len;
        let mut accum = 0.0_f64;
        for seg_idx in 0..(mapped_pts.len() - 1) {
            let p0 = mapped_pts[seg_idx];
            let p1 = mapped_pts[seg_idx + 1];
            let dx = p1.0 - p0.0;
            let dy = p1.1 - p0.1;
            let seg_len = dx.hypot(dy);
            if seg_len <= 1e-6 {
                continue;
            }
            if accum + seg_len >= half_len || seg_idx == mapped_pts.len() - 2 {
                let t = ((half_len - accum) / seg_len).clamp(0.0, 1.0);
                let mx = p0.0 + dx * t;
                let my = p0.1 + dy * t;
                let ux = dx / seg_len;
                let uy = dy / seg_len;
                let px = -uy;
                let py = ux;
                let tip_x = mx + ux * (0.5 * head_len);
                let tip_y = my + uy * (0.5 * head_len);
                let base_x = tip_x - ux * head_len;
                let base_y = tip_y - uy * head_len;
                let hw = 0.5 * head_w;
                let arrow_col = if let Some(ref cm) = cmap {
                    let sp = (1.0 - t) * mapped_speeds[seg_idx] + t * mapped_speeds[seg_idx + 1];
                    color_to_arr(cm.sample(norm.normalize(sp, sp_lo, sp_hi)), alpha)
                } else {
                    color_to_arr(base_color, alpha)
                };
                let head = [
                    (tip_x, tip_y),
                    (base_x + px * hw, base_y + py * hw),
                    (base_x - px * hw, base_y - py * hw),
                ];
                b2.push_convex_poly(&head, arrow_col);
                break;
            }
            accum += seg_len;
        }
    }

    Ok(())
}
