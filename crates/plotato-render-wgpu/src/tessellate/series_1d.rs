//! 1D & categorical 2D series tessellation: GPU line decimation, instanced markers, and shared mark dispatch.

use plotato_core::marks::{LineMark, ScatterMark, ScatterResolved, try_lower_cartesian_series};
use plotato_core::{ColorNorm, SeriesSpec, StepMode};
use plotato_style::{Color, HatchPattern, pt_to_px};

use crate::WgpuError;
use crate::context::{MarkerInstance, marker_shape_id};

use super::{DataMapper2D, SceneBuilder, color_to_arr};

pub(crate) use plotato_core::render_math::series_zorder;

pub(super) fn tessellate_series_2d(
    sb: &mut SceneBuilder<'_>,
    series: &SeriesSpec,
    mapper: &DataMapper2D<'_>,
    color_norm: &ColorNorm,
    default_hatch: HatchPattern,
) -> Result<(), WgpuError> {
    let spec = sb.spec;
    let theme = sb.theme;
    let mut sink = super::sink::MeshSink::new(sb, mapper);
    try_lower_cartesian_series(series, spec, color_norm, default_hatch, theme, &mut sink)
        .map_err(|e| WgpuError::Device(e.to_string()))?;
    sink.take_error()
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

pub(super) fn try_tessellate_line_decimated(
    sb: &mut SceneBuilder<'_>,
    m: &LineMark<'_>,
    mapper: &DataMapper2D<'_>,
) -> bool {
    if !sb.options.decimate_lines || m.step != StepMode::None {
        return false;
    }
    let n = m.x.len().min(m.y.len());
    let line_col = color_to_arr(m.color, m.alpha);
    if let Some(decimated) = decimate_line_minmax(m.x, m.y, mapper, sb.options.dpi) {
        if decimated.len() >= 2 {
            sb.b2.push_polyline_styled(
                &decimated,
                m.linewidth,
                m.linestyle,
                (m.dash_pattern, m.dash_offset),
                m.capstyle,
                line_col,
            );
        }
        return true;
    }
    if n <= 4000 {
        return false;
    }

    let pb = mapper.plot_box;
    let pad = m.linewidth.max(2.0);
    let min_x = pb.x - pad;
    let max_x = pb.right() + pad;
    let min_y = pb.y - pad;
    let max_y = pb.bottom() + pad;
    let mut run: Vec<(f64, f64)> = Vec::new();
    let mut prev_pt: Option<(f64, f64)> = None;
    let mut prev_in = false;
    for i in 0..n {
        if let Some((px, py)) = mapper.map_point(m.x[i], m.y[i]) {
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
                        m.linewidth,
                        m.linestyle,
                        (m.dash_pattern, m.dash_offset),
                        m.capstyle,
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
                    m.linewidth,
                    m.linestyle,
                    (m.dash_pattern, m.dash_offset),
                    m.capstyle,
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
            m.linewidth,
            m.linestyle,
            (m.dash_pattern, m.dash_offset),
            m.capstyle,
            line_col,
        );
    }
    true
}

pub(super) fn try_tessellate_line_markers_instanced(
    sb: &mut SceneBuilder<'_>,
    m: &LineMark<'_>,
    m_fill: Color,
    m_edge: Option<Color>,
    m_ew: f64,
    mapper: &DataMapper2D<'_>,
) -> bool {
    if !sb.options.instanced_markers {
        return false;
    }
    let Some(shape_id) = marker_shape_id(m.marker) else {
        return false;
    };
    let n = m.x.len().min(m.y.len());
    sb.marker_instances.reserve(n);
    let inst_start = sb.marker_instances.len() as u32;
    let raw_fill = color_to_arr(m_fill, m.alpha);
    let edge = m_edge
        .map(|ec| color_to_arr(ec, m.alpha))
        .unwrap_or([0.0; 4]);
    let fill = if m.marker.is_stroke_only() && edge[3] > 0.0 {
        edge
    } else {
        raw_fill
    };
    let rad = (0.5 * m.markersize) as f32;
    for i in 0..n {
        if let Some((px, py)) = mapper.map_point(m.x[i], m.y[i]) {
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
    true
}

pub(super) fn try_tessellate_scatter_instanced(
    sb: &mut SceneBuilder<'_>,
    m: &ScatterMark<'_>,
    resolved: &ScatterResolved,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
) -> bool {
    if !sb.options.instanced_markers {
        return false;
    }
    let Some(shape_id) = marker_shape_id(m.marker) else {
        return false;
    };
    let n = m.x.len().min(m.y.len());
    sb.marker_instances.reserve(n);
    let default_area = resolved.default_area;
    let uniform_area = if m.sizes.is_empty() {
        Some(default_area)
    } else if m.sizes.len() == 1 {
        Some(m.sizes[0])
    } else {
        None
    };
    if let Some(a) = uniform_area
        && (!a.is_finite() || a <= 0.0)
    {
        return true;
    }
    let inst_start = sb.marker_instances.len() as u32;
    let explicit_ec = m
        .edgecolor
        .map(|ec| color_to_arr(ec, m.alpha))
        .filter(|arr| arr[3] > 0.0);
    let ec_arr = explicit_ec
        .filter(|_| m.edgewidth.is_finite() && m.edgewidth > 0.0)
        .unwrap_or([0.0; 4]);
    let ew = if ec_arr[3] > 0.0 {
        m.edgewidth as f32
    } else {
        0.0
    };
    let stroke_only_ec = if m.marker.is_stroke_only() {
        explicit_ec
    } else {
        None
    };
    let uniform_fill = color_to_arr(m.color, m.alpha);
    let pb = mapper.plot_box;
    for i in 0..n {
        let Some((px, py)) = mapper.map_point(m.x[i], m.y[i]) else {
            continue;
        };
        let area = match uniform_area {
            Some(a) => a,
            None => m.sizes.get(i).copied().unwrap_or(default_area),
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let rad = 0.5 * area.sqrt();
        if px + rad + m.edgewidth < pb.x
            || px - rad - m.edgewidth > pb.right()
            || py + rad + m.edgewidth < pb.y
            || py - rad - m.edgewidth > pb.bottom()
        {
            continue;
        }
        let fill = if let Some(ec) = stroke_only_ec {
            ec
        } else if let (Some(cv), Some((cmap, lo, hi))) = (m.c_values, resolved.cmap.as_ref()) {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            color_to_arr(cmap.sample(color_norm.normalize(v, *lo, *hi)), m.alpha)
        } else {
            uniform_fill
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
    true
}
