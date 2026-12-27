//! Pure-Rust LRU ring slot allocator, prefetch planner, and CPU fallback coloring for
//! interactive 4D [`plotato_core::ImageCubeLayer`] slicing.

use crate::{RgbaImage, WgpuError};
use plotato_core::cube::{cube_resolved_limits, extract_cube_slice_f32};
use plotato_core::{ColorNorm, FigureSpec, ImageCubeLayer, Interpolation, SliceAxis};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};

/// Maximum number of resident 2D planes held in the `R32Float` `texture_2d_array` LRU ring.
pub const MAX_SLICE_CACHE_LAYERS: u32 = 256;

/// Number of neighboring slices prefetched on each side of the active slice index.
pub const SLICE_PREFETCH_RADIUS: u32 = 2;

/// Cache key identifying one 2D slice plane within a 4D image cube.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlicePlaneKey {
    /// Deterministic hash identifying the underlying cube payload and geometry.
    pub cube_key: u64,
    /// Slice normal axis (`X`, `Y`, or `Z`).
    pub axis: SliceAxis,
    /// Spatial index along `axis`.
    pub index: u32,
    /// Time index `t`.
    pub time: u32,
}

impl Hash for SlicePlaneKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.cube_key.hash(state);
        let tag: u8 = match self.axis {
            SliceAxis::X => 0,
            SliceAxis::Y => 1,
            SliceAxis::Z => 2,
        };
        tag.hash(state);
        self.index.hash(state);
        self.time.hash(state);
    }
}

/// Pure-Rust LRU ring slot allocator for up to [`MAX_SLICE_CACHE_LAYERS`] texture array layers.
#[derive(Debug, Clone)]
pub struct SliceLruCache {
    capacity: u32,
    tick: u64,
    slots: Vec<Option<(SlicePlaneKey, u64)>>,
    index: HashMap<SlicePlaneKey, u32>,
}

impl SliceLruCache {
    /// Create an empty LRU cache with `capacity` layers (clamped to `1..=MAX_SLICE_CACHE_LAYERS`).
    pub fn new(capacity: u32) -> Self {
        let cap = capacity.clamp(1, MAX_SLICE_CACHE_LAYERS);
        Self {
            capacity: cap,
            tick: 0,
            slots: vec![None; cap as usize],
            index: HashMap::with_capacity(cap as usize),
        }
    }

    /// Number of currently resident slice planes.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Return `true` when no planes are cached.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Capacity of the ring in layers.
    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Look up `key`; on hit, refreshes its LRU timestamp and returns `Some(layer)`.
    pub fn get_touch(&mut self, key: SlicePlaneKey) -> Option<u32> {
        let &layer = self.index.get(&key)?;
        self.tick = self.tick.wrapping_add(1);
        self.slots[layer as usize] = Some((key, self.tick));
        Some(layer)
    }

    /// Insert or refresh `key`, returning `(layer, was_hit)`. Evicts LRU on full miss.
    pub fn acquire(&mut self, key: SlicePlaneKey) -> (u32, bool) {
        if let Some(layer) = self.get_touch(key) {
            return (layer, true);
        }
        self.tick = self.tick.wrapping_add(1);
        let chosen = if let Some(empty_idx) = self.slots.iter().position(Option::is_none) {
            empty_idx as u32
        } else {
            let (evict_idx, _) = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, entry)| entry.map_or(0, |(_, ts)| ts))
                .expect("capacity >= 1");
            if let Some((old_key, _)) = self.slots[evict_idx] {
                self.index.remove(&old_key);
            }
            evict_idx as u32
        };
        self.slots[chosen as usize] = Some((key, self.tick));
        self.index.insert(key, chosen);
        (chosen, false)
    }

    /// Clear all cached entries.
    pub fn clear(&mut self) {
        self.slots.fill(None);
        self.index.clear();
        self.tick = 0;
    }
}

/// Compute neighbor slice indices within `±SLICE_PREFETCH_RADIUS` of `index`, clamped to `0..axis_len`.
pub fn prefetch_neighbor_indices(index: u32, axis_len: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for delta in 1..=SLICE_PREFETCH_RADIUS {
        if let Some(lo) = index.checked_sub(delta) {
            out.push(lo);
        }
        let hi = index.saturating_add(delta);
        if hi < axis_len {
            out.push(hi);
        }
    }
    out
}

/// Return `true` when `norm` with `(vmin, vmax)` can run directly in `slice.wgsl`.
#[inline]
pub fn supports_shader_norm(norm: &ColorNorm, vmin: f64, vmax: f64) -> bool {
    match norm {
        ColorNorm::Linear => vmin.is_finite() && vmax.is_finite() && vmax > vmin,
        ColorNorm::Log => vmin.is_finite() && vmax.is_finite() && vmin > 0.0 && vmax > vmin,
        _ => false,
    }
}

pub(crate) fn cube_content_key(layer: &ImageCubeLayer) -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for d in layer.dims {
        h = (h ^ u64::from(d)).wrapping_mul(FNV_PRIME);
    }
    h = (h ^ (layer.data.as_ptr() as usize as u64)).wrapping_mul(FNV_PRIME);
    h = (h ^ (layer.data.len() as u64)).wrapping_mul(FNV_PRIME);
    let step = (layer.data.len() / 64).max(1);
    for &v in layer.data.iter().step_by(step) {
        h = (h ^ u64::from(v.to_bits())).wrapping_mul(FNV_PRIME);
    }
    h
}

/// CPU fallback coloring for an [`ImageCubeLayer`] slice supporting every [`ColorNorm`].
pub fn render_slice_cpu_rgba(
    spec: &FigureSpec,
    layer: &ImageCubeLayer,
    width: u32,
    height: u32,
) -> Result<RgbaImage, WgpuError> {
    let (vals, nrows, ncols, _ext) =
        extract_cube_slice_f32(layer).map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    let cmap = spec
        .resolve_colormap(&layer.map.colormap)
        .map_err(|e| WgpuError::CpuRaster(e.to_string()))?;
    let (vmin, vmax) = cube_resolved_limits(layer);
    let alpha_mul = layer.common.alpha.clamp(0.0, 1.0);
    let w = width.max(1) as usize;
    let h = height.max(1) as usize;
    let mut pixels = vec![0u8; w * h * 4];

    for py in 0..h {
        let v_uv = 1.0 - (py as f64 + 0.5) / (h as f64);
        for px in 0..w {
            let u_uv = (px as f64 + 0.5) / (w as f64);
            let sample = sample_slice_cpu(&vals, nrows, ncols, u_uv, v_uv, layer.interpolation);
            if let Some(val) = sample {
                let t = layer.map.norm.normalize(val, vmin, vmax);
                let col = cmap.sample(t);
                let rgba = col
                    .with_alpha((col.a * alpha_mul).clamp(0.0, 1.0))
                    .to_rgba8();
                let dst = (py * w + px) * 4;
                pixels[dst..dst + 4].copy_from_slice(&rgba);
            }
        }
    }
    Ok(RgbaImage {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

fn sample_slice_cpu(
    vals: &[f32],
    nrows: usize,
    ncols: usize,
    u_uv: f64,
    v_uv: f64,
    interp: Interpolation,
) -> Option<f64> {
    match interp {
        Interpolation::Nearest => {
            let c = ((u_uv * ncols as f64).floor() as isize).clamp(0, ncols as isize - 1) as usize;
            let r = ((v_uv * nrows as f64).floor() as isize).clamp(0, nrows as isize - 1) as usize;
            let val = vals[r * ncols + c];
            val.is_finite().then_some(f64::from(val))
        }
        Interpolation::Bilinear => {
            let fx = u_uv * ncols as f64 - 0.5;
            let fy = v_uv * nrows as f64 - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, ncols as isize - 1) as usize;
            let x1 = (fx.floor() as isize + 1).clamp(0, ncols as isize - 1) as usize;
            let y0 = (fy.floor() as isize).clamp(0, nrows as isize - 1) as usize;
            let y1 = (fy.floor() as isize + 1).clamp(0, nrows as isize - 1) as usize;
            let tx = (fx - fx.floor()).clamp(0.0, 1.0);
            let ty = (fy - fy.floor()).clamp(0.0, 1.0);
            let corners = [
                (vals[y0 * ncols + x0], (1.0 - tx) * (1.0 - ty)),
                (vals[y0 * ncols + x1], tx * (1.0 - ty)),
                (vals[y1 * ncols + x0], (1.0 - tx) * ty),
                (vals[y1 * ncols + x1], tx * ty),
            ];
            let (mut acc, mut wsum) = (0.0, 0.0);
            for (val, wt) in corners {
                if val.is_finite() {
                    acc += f64::from(val) * wt;
                    wsum += wt;
                }
            }
            (wsum > 0.0).then_some(acc / wsum)
        }
    }
}
