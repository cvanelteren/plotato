//! Hoisted, IEEE-754 bit-exact, and parallel chunked GPU marker instance packing.

#[cfg(not(target_arch = "wasm32"))]
use std::mem::MaybeUninit;

use plotato_core::marks::{ScatterMark, ScatterResolved};
use plotato_core::render_math::effective_alpha;
use plotato_core::{ColorNorm, ScaleKind, scale_forward};
use plotato_style::{Color, Colormap};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use crate::context::MarkerInstance;

use super::{DataMapper2D, color_to_arr};

#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_THRESHOLD: usize = 16_384;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_CHUNK_SIZE: usize = 2_048;

#[derive(Clone, Copy)]
enum AxisScaleFast<'a> {
    Linear,
    Log(f64),
    General(&'a ScaleKind),
}

/// Loop-invariant 1D axis mapping producing bit-identical `f64` coordinates to [`DataMapper2D`].
#[derive(Clone, Copy)]
pub(super) struct AxisMap1D<'a> {
    scale: AxisScaleFast<'a>,
    fmin: f64,
    span: f64,
    degenerate: bool,
    invert: bool,
    y_down: bool,
    origin: f64,
    extent: f64,
}

impl<'a> AxisMap1D<'a> {
    pub(super) fn from_x(mapper: &DataMapper2D<'a>) -> Self {
        Self::new(
            mapper.x_bounds,
            mapper.xscale,
            mapper.invert_x,
            false,
            mapper.plot_box.x,
            mapper.plot_box.width,
        )
    }

    pub(super) fn from_y(mapper: &DataMapper2D<'a>) -> Self {
        Self::new(
            mapper.y_bounds,
            mapper.yscale,
            mapper.invert_y,
            true,
            mapper.plot_box.y,
            mapper.plot_box.height,
        )
    }

    fn new(
        bounds: (f64, f64),
        scale: &'a ScaleKind,
        invert: bool,
        y_down: bool,
        origin: f64,
        extent: f64,
    ) -> Self {
        let fmin = scale_forward(bounds.0, scale);
        let fmax = scale_forward(bounds.1, scale);
        let span = fmax - fmin;
        let degenerate = !span.is_finite() || span.abs() < 1e-30;
        let fast = match scale {
            ScaleKind::Linear | ScaleKind::Categorical(_) | ScaleKind::DateTime => {
                AxisScaleFast::Linear
            }
            ScaleKind::Log { base } => AxisScaleFast::Log(*base),
            _ => AxisScaleFast::General(scale),
        };
        Self {
            scale: fast,
            fmin,
            span,
            degenerate,
            invert,
            y_down,
            origin,
            extent,
        }
    }

    #[inline(always)]
    fn is_non_inverted_linear(&self) -> bool {
        matches!(self.scale, AxisScaleFast::Linear) && !self.degenerate && !self.invert
    }

    #[inline(always)]
    pub(super) fn map(&self, v: f64) -> f64 {
        let mut t = if self.degenerate {
            0.5
        } else {
            let fv = match self.scale {
                AxisScaleFast::Linear => v,
                AxisScaleFast::Log(base) => {
                    if v <= 0.0 || !v.is_finite() {
                        f64::NAN
                    } else {
                        v.log(base)
                    }
                }
                AxisScaleFast::General(s) => scale_forward(v, s),
            };
            (fv - self.fmin) / self.span
        };
        if self.invert {
            t = 1.0 - t;
        }
        if self.y_down {
            self.origin + (1.0 - t) * self.extent
        } else {
            self.origin + t * self.extent
        }
    }
}

/// Precomputed `(base_rgba, delta_rgba)` colormap table in `f32` for exact, division-free sampling.
struct PrecomputedColormap<'a> {
    entries: &'a [([f32; 4], [f32; 4])],
    max_idx: usize,
    max_idx_f64: f64,
    alpha_f64: f64,
    const_alpha: Option<f32>,
    empty_fallback: [f32; 4],
}

fn fill_colormap_entries(lut: &[[u8; 4]], dst: &mut [([f32; 4], [f32; 4])]) {
    let n = lut.len();
    let to_f32 = |c: [u8; 4]| -> [f32; 4] {
        [
            c[0] as f32 / 255.0,
            c[1] as f32 / 255.0,
            c[2] as f32 / 255.0,
            c[3] as f32 / 255.0,
        ]
    };
    for (i, slot) in dst.iter_mut().take(n).enumerate() {
        let c0 = to_f32(lut[i]);
        let c1 = to_f32(lut[(i + 1).min(n - 1)]);
        let dc = [c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2], c1[3] - c0[3]];
        *slot = (c0, dc);
    }
}

impl<'a> PrecomputedColormap<'a> {
    fn from_storage(
        cmap: &Colormap,
        extra_alpha: f32,
        stack: &'a mut [([f32; 4], [f32; 4]); 256],
        heap: &'a mut Vec<([f32; 4], [f32; 4])>,
    ) -> Self {
        let n = cmap.lut.len();
        let alpha_f64 = f64::from(extra_alpha);
        let empty_fallback = color_to_arr(Color::BLACK, extra_alpha);
        if n == 0 {
            return Self {
                entries: &[],
                max_idx: 0,
                max_idx_f64: 0.0,
                alpha_f64,
                const_alpha: None,
                empty_fallback,
            };
        }
        let all_opaque = cmap.lut.iter().all(|c| c[3] == 255);
        let const_alpha = all_opaque.then(|| effective_alpha(1.0, alpha_f64) as f32);
        let entries: &'a [([f32; 4], [f32; 4])] = if n <= stack.len() {
            fill_colormap_entries(&cmap.lut, &mut stack[..n]);
            &stack[..n]
        } else {
            heap.resize(n, ([0.0_f32; 4], [0.0_f32; 4]));
            fill_colormap_entries(&cmap.lut, heap.as_mut_slice());
            heap.as_slice()
        };
        Self {
            entries,
            max_idx: n - 1,
            max_idx_f64: (n - 1) as f64,
            alpha_f64,
            const_alpha,
            empty_fallback,
        }
    }

    #[inline(always)]
    fn sample_arr(&self, t: f64) -> [f32; 4] {
        let slice = self.entries;
        if slice.is_empty() {
            return self.empty_fallback;
        }
        let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        let scaled = clamped * self.max_idx_f64;
        // `scaled` is finite and `>= 0.0`, so truncating cast equals `floor()` without a `libm` call.
        let lo = (scaled as usize).min(self.max_idx);
        let frac = ((scaled - lo as f64) as f32).clamp(0.0, 1.0);
        let (c0, dc) = slice[lo];
        let r = (c0[0] + dc[0] * frac).clamp(0.0, 1.0);
        let g = (c0[1] + dc[1] * frac).clamp(0.0, 1.0);
        let b = (c0[2] + dc[2] * frac).clamp(0.0, 1.0);
        let a = match self.const_alpha {
            Some(ca) => ca,
            None => {
                let ca = c0[3] + dc[3] * frac;
                effective_alpha(f64::from(ca), self.alpha_f64) as f32
            }
        };
        [r, g, b, a]
    }
}

#[derive(Clone, Copy)]
enum ColorNormFast<'a> {
    Linear {
        lo: f64,
        span: f64,
        degenerate: bool,
    },
    Log {
        lmin: f64,
        lspan: f64,
        valid: bool,
    },
    General {
        norm: &'a ColorNorm,
        lo: f64,
        hi: f64,
    },
}

impl<'a> ColorNormFast<'a> {
    fn new(norm: &'a ColorNorm, lo: f64, hi: f64) -> Self {
        match norm {
            ColorNorm::Linear => {
                let span = hi - lo;
                let degenerate = !lo.is_finite() || !hi.is_finite() || span.abs() < 1e-30;
                Self::Linear {
                    lo,
                    span,
                    degenerate,
                }
            }
            ColorNorm::Log => {
                let valid_bounds = lo.is_finite() && hi.is_finite() && lo > 0.0 && hi > 0.0;
                let (lmin, lspan, valid) = if valid_bounds {
                    let lmin = lo.ln();
                    let lspan = hi.ln() - lmin;
                    (lmin, lspan, lspan.abs() >= 1e-30)
                } else {
                    (0.0, 1.0, false)
                };
                Self::Log { lmin, lspan, valid }
            }
            _ => Self::General { norm, lo, hi },
        }
    }

    /// Normalize a finite scalar `v` identically to [`ColorNorm::normalize`].
    #[inline(always)]
    fn normalize_finite(&self, v: f64) -> f64 {
        match *self {
            Self::Linear {
                lo,
                span,
                degenerate,
            } => {
                if degenerate {
                    0.5
                } else {
                    ((v - lo) / span).clamp(0.0, 1.0)
                }
            }
            Self::Log { lmin, lspan, valid } => {
                if v <= 0.0 {
                    0.0
                } else if !valid {
                    0.5
                } else {
                    ((v.ln() - lmin) / lspan).clamp(0.0, 1.0)
                }
            }
            Self::General { norm, lo, hi } => norm.normalize(v, lo, hi),
        }
    }
}

struct PackParams<'a> {
    x: &'a [f64],
    y: &'a [f64],
    sizes: &'a [f64],
    default_area: f64,
    uniform_rad: Option<(f64, f32)>,
    x_map: AxisMap1D<'a>,
    y_map: AxisMap1D<'a>,
    pb_x: f64,
    pb_right: f64,
    pb_y: f64,
    pb_bottom: f64,
    edgewidth_f64: f64,
    edge_color: [f32; 4],
    edge_width: f32,
    shape_id: u32,
}

enum ColorSource<'a> {
    Uniform([f32; 4]),
    Mapped {
        c_values: &'a [f64],
        cmap: PrecomputedColormap<'a>,
        norm: ColorNormFast<'a>,
    },
}

#[inline(always)]
fn pack_one(p: &PackParams<'_>, color_src: &ColorSource<'_>, idx: usize) -> Option<MarkerInstance> {
    let px = p.x_map.map(p.x[idx]);
    let py = p.y_map.map(p.y[idx]);
    if !px.is_finite() || !py.is_finite() {
        return None;
    }
    let (rad, rad_f32) = match p.uniform_rad {
        Some(pair) => pair,
        None => {
            let area = p.sizes.get(idx).copied().unwrap_or(p.default_area);
            if !area.is_finite() || area <= 0.0 {
                return None;
            }
            let r = 0.5 * area.sqrt();
            (r, r as f32)
        }
    };
    if px + rad + p.edgewidth_f64 < p.pb_x
        || px - rad - p.edgewidth_f64 > p.pb_right
        || py + rad + p.edgewidth_f64 < p.pb_y
        || py - rad - p.edgewidth_f64 > p.pb_bottom
    {
        return None;
    }
    let fill = match color_src {
        ColorSource::Uniform(col) => *col,
        ColorSource::Mapped {
            c_values,
            cmap,
            norm,
        } => {
            let v = c_values[idx];
            if !v.is_finite() {
                return None;
            }
            let col = cmap.sample_arr(norm.normalize_finite(v));
            if col[3] <= 0.0 && p.edge_color[3] <= 0.0 {
                return None;
            }
            col
        }
    };
    Some(MarkerInstance {
        cx: px as f32,
        cy: py as f32,
        radius: rad_f32,
        shape_id: p.shape_id,
        fill_color: fill,
        edge_color: p.edge_color,
        edge_width: p.edge_width,
    })
}

/// Emit instances for `start..start + len` through `emit`, specialized for the hot linear-axis
/// uniform-radius paths with zero per-point enum dispatch.
fn pack_range_with<F>(
    p: &PackParams<'_>,
    color_src: &ColorSource<'_>,
    start: usize,
    len: usize,
    mut emit: F,
) where
    F: FnMut(MarkerInstance),
{
    let linear_axes = p.x_map.is_non_inverted_linear() && p.y_map.is_non_inverted_linear();
    let end = start + len;

    if let (
        true,
        Some((rad, rad_f32)),
        ColorSource::Mapped {
            c_values,
            cmap,
            norm:
                ColorNormFast::Linear {
                    lo: c_lo,
                    span: c_span,
                    degenerate: false,
                },
        },
    ) = (linear_axes, p.uniform_rad, color_src)
        && let Some(const_alpha) = cmap.const_alpha
        && !cmap.entries.is_empty()
    {
        if const_alpha <= 0.0 && p.edge_color[3] <= 0.0 {
            return;
        }
        let lut = cmap.entries;
        let max_idx_f64 = cmap.max_idx_f64;
        let x_fmin = p.x_map.fmin;
        let x_span = p.x_map.span;
        let y_fmin = p.y_map.fmin;
        let y_span = p.y_map.span;
        let pb_x = p.pb_x;
        let pb_w = p.x_map.extent;
        let pb_right = p.pb_right;
        let pb_y = p.pb_y;
        let pb_h = p.y_map.extent;
        let pb_bottom = p.pb_bottom;
        let ew_f64 = p.edgewidth_f64;
        let edge_color = p.edge_color;
        let edge_width = p.edge_width;
        let shape_id = p.shape_id;
        let xs = &p.x[start..end];
        let ys = &p.y[start..end];
        let cs = &c_values[start..end];
        let lut_last = lut.len() - 1;
        for ((&xi, &yi), &v) in xs.iter().zip(ys.iter()).zip(cs.iter()) {
            let px = pb_x + ((xi - x_fmin) / x_span) * pb_w;
            let py = pb_y + (1.0 - (yi - y_fmin) / y_span) * pb_h;
            if !px.is_finite() || !py.is_finite() {
                continue;
            }
            if px + rad + ew_f64 < pb_x
                || px - rad - ew_f64 > pb_right
                || py + rad + ew_f64 < pb_y
                || py - rad - ew_f64 > pb_bottom
            {
                continue;
            }
            if !v.is_finite() {
                continue;
            }
            let t = ((v - c_lo) / c_span).clamp(0.0, 1.0);
            let scaled = t * max_idx_f64;
            // `scaled` is finite and `>= 0.0`, so truncating cast equals `floor()` without a `libm` call.
            let lo_idx = (scaled as usize).min(lut_last);
            let frac = ((scaled - lo_idx as f64) as f32).clamp(0.0, 1.0);
            let (c0, dc) = lut[lo_idx];
            let fill = [
                (c0[0] + dc[0] * frac).clamp(0.0, 1.0),
                (c0[1] + dc[1] * frac).clamp(0.0, 1.0),
                (c0[2] + dc[2] * frac).clamp(0.0, 1.0),
                const_alpha,
            ];
            emit(MarkerInstance {
                cx: px as f32,
                cy: py as f32,
                radius: rad_f32,
                shape_id,
                fill_color: fill,
                edge_color,
                edge_width,
            });
        }
        return;
    }

    if let (true, Some((rad, rad_f32)), ColorSource::Uniform(fill)) =
        (linear_axes, p.uniform_rad, color_src)
    {
        let x_fmin = p.x_map.fmin;
        let x_span = p.x_map.span;
        let y_fmin = p.y_map.fmin;
        let y_span = p.y_map.span;
        let pb_x = p.pb_x;
        let pb_w = p.x_map.extent;
        let pb_right = p.pb_right;
        let pb_y = p.pb_y;
        let pb_h = p.y_map.extent;
        let pb_bottom = p.pb_bottom;
        let ew_f64 = p.edgewidth_f64;
        let edge_color = p.edge_color;
        let edge_width = p.edge_width;
        let shape_id = p.shape_id;
        let fill = *fill;
        let xs = &p.x[start..end];
        let ys = &p.y[start..end];
        for (&xi, &yi) in xs.iter().zip(ys.iter()) {
            let px = pb_x + ((xi - x_fmin) / x_span) * pb_w;
            let py = pb_y + (1.0 - (yi - y_fmin) / y_span) * pb_h;
            if !px.is_finite() || !py.is_finite() {
                continue;
            }
            if px + rad + ew_f64 < pb_x
                || px - rad - ew_f64 > pb_right
                || py + rad + ew_f64 < pb_y
                || py - rad - ew_f64 > pb_bottom
            {
                continue;
            }
            emit(MarkerInstance {
                cx: px as f32,
                cy: py as f32,
                radius: rad_f32,
                shape_id,
                fill_color: fill,
                edge_color,
                edge_width,
            });
        }
        return;
    }

    for idx in start..end {
        if let Some(inst) = pack_one(p, color_src, idx) {
            emit(inst);
        }
    }
}

/// Pack GPU [`MarkerInstance`]s for a [`ScatterMark`] with hoisted mapping, exact colormap
/// lookup, and deterministic parallel chunking for large series (`n >= 16_384`).
pub(super) fn pack_scatter_instances(
    out: &mut Vec<MarkerInstance>,
    m: &ScatterMark<'_>,
    resolved: &ScatterResolved,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
    shape_id: u32,
) {
    let raw_n = m.x.len().min(m.y.len());
    if raw_n == 0 {
        return;
    }

    let default_area = resolved.default_area;
    let uniform_area = if m.sizes.is_empty() {
        Some(default_area)
    } else if m.sizes.len() == 1 {
        Some(m.sizes[0])
    } else {
        None
    };
    let uniform_rad = match uniform_area {
        Some(a) => {
            if !a.is_finite() || a <= 0.0 {
                return;
            }
            let r = 0.5 * a.sqrt();
            Some((r, r as f32))
        }
        None => None,
    };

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

    let mut cmap_stack = [([0.0_f32; 4], [0.0_f32; 4]); 256];
    let mut cmap_heap = Vec::new();
    let (n, color_src) = if let Some(ec) = stroke_only_ec {
        (raw_n, ColorSource::Uniform(ec))
    } else if let (Some(cv), Some((cmap, lo, hi))) = (m.c_values, resolved.cmap.as_ref()) {
        let eff_n = raw_n.min(cv.len());
        if eff_n == 0 {
            return;
        }
        (
            eff_n,
            ColorSource::Mapped {
                c_values: cv,
                cmap: PrecomputedColormap::from_storage(
                    cmap,
                    m.alpha,
                    &mut cmap_stack,
                    &mut cmap_heap,
                ),
                norm: ColorNormFast::new(color_norm, *lo, *hi),
            },
        )
    } else {
        if uniform_fill[3] <= 0.0 && ec_arr[3] <= 0.0 {
            return;
        }
        (raw_n, ColorSource::Uniform(uniform_fill))
    };

    let pb = mapper.plot_box;
    let params = PackParams {
        x: m.x,
        y: m.y,
        sizes: m.sizes,
        default_area,
        uniform_rad,
        x_map: AxisMap1D::from_x(mapper),
        y_map: AxisMap1D::from_y(mapper),
        pb_x: pb.x,
        pb_right: pb.right(),
        pb_y: pb.y,
        pb_bottom: pb.bottom(),
        edgewidth_f64: m.edgewidth,
        edge_color: ec_arr,
        edge_width: ew,
        shape_id,
    };

    #[cfg(not(target_arch = "wasm32"))]
    if n >= PARALLEL_THRESHOLD {
        pack_parallel_into_spare(&params, &color_src, n, out);
        return;
    }

    out.reserve(n);
    pack_range_with(&params, &color_src, 0, n, |inst| out.push(inst));
}

#[cfg(not(target_arch = "wasm32"))]
fn pack_parallel_into_spare(
    params: &PackParams<'_>,
    color_src: &ColorSource<'_>,
    n: usize,
    out: &mut Vec<MarkerInstance>,
) {
    let base = out.len();
    out.reserve(n);
    let spare: &mut [MaybeUninit<MarkerInstance>] = &mut out.spare_capacity_mut()[..n];

    let counts: Vec<usize> = spare
        .par_chunks_mut(PARALLEL_CHUNK_SIZE)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let start = chunk_idx * PARALLEL_CHUNK_SIZE;
            let mut written = 0usize;
            pack_range_with(params, color_src, start, chunk.len(), |inst| {
                chunk[written].write(inst);
                written += 1;
            });
            written
        })
        .collect();

    let mut write_pos = 0usize;
    let mut any_culled = false;
    for (chunk_idx, &cnt) in counts.iter().enumerate() {
        let start = chunk_idx * PARALLEL_CHUNK_SIZE;
        let chunk_len = (n - start).min(PARALLEL_CHUNK_SIZE);
        if any_culled && cnt > 0 {
            spare.copy_within(start..start + cnt, write_pos);
        }
        if cnt < chunk_len {
            any_culled = true;
        }
        write_pos += cnt;
    }

    // SAFETY: Each chunk `chunk_idx` initialized `spare[start..start + cnt]` via `write`,
    // and the compaction loop moved every initialized prefix contiguously into
    // `spare[0..write_pos]`, where `write_pos <= n <= out.capacity() - base`.
    unsafe {
        out.set_len(base + write_pos);
    }
}

#[cfg(test)]
#[path = "scatter_pack_tests.rs"]
mod tests;
