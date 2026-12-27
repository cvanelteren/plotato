//! Pluggable fixed-point point binner seam, quantization lattice helpers, and retained
//! point-cloud rebinning for compute-shader datashading.

use crate::CoreError;
use crate::datashade::{
    DatashadeAgg, DatashadeConfig, DatashadeGrid, MAX_DATASHADE_DIM, MIN_DATASHADE_DIM,
    aggregate_points, in_scale_domain, validate_config, validate_point_inputs,
};
use crate::scale::{ScaleKind, scale_forward};
use std::sync::Arc;

/// Maximum valid quantized coordinate (`2^32 - 2`); `u32::MAX` is reserved as an invalid sentinel.
pub const Q_COORD_MAX: u32 = u32::MAX - 1;

/// Sentinel stored in quantized coordinate or value buffers to mark invalid/NaN points.
pub const Q_SENTINEL: u32 = u32::MAX;

/// 24-bit unsigned value quantization range used for GPU `Sum` and `Mean` reductions.
pub const Q_SUM_MAX: u32 = (1 << 24) - 1;

/// 20-bit unsigned value quantization range used for GPU `Std` reductions.
pub const Q_STD_MAX: u32 = (1 << 20) - 1;

/// Maximum number of points supported by GPU `Std` (`2^24 * (2^20 - 1)^2 < 2^64`).
pub const MAX_GPU_STD_POINTS: usize = 1 << 24;

/// Fixed-point quantized 2D point binning job passed to a [`PointBinner`] accelerator.
#[derive(Debug, Clone, Copy)]
pub struct FixedPointJob<'a> {
    /// Quantized `[qx, qy]` point coordinates over the full dataset range.
    pub points_q: &'a [[u32; 2]],
    /// Optional quantized scalar values aligned with `points_q`.
    pub values_q: Option<&'a [u32]>,
    /// Lower quantized window corner `[q_x0, q_y0]`.
    pub q_lo: [u32; 2],
    /// Quantized window span `[q_dx, q_dy]`.
    pub q_span: [u32; 2],
    /// Target raster grid dimensions `[width, height]`.
    pub dims: [u32; 2],
    /// Requested reduction operation.
    pub agg: DatashadeAgg,
    /// Scalar value dequantization range `(val_min, val_max)` for value reductions.
    pub val_range: (f64, f64),
}

/// Optional accelerator (such as a GPU compute shader) for fixed-point 2D point datashading.
pub trait PointBinner {
    /// Bin the quantized points in `job` onto a [`DatashadeGrid`].
    ///
    /// Returns `Ok(None)` when this configuration is unsupported; the caller then uses the CPU.
    fn bin(&self, job: &FixedPointJob<'_>) -> Result<Option<DatashadeGrid>, String>;
}

/// Compute exact 32-bit fixed-point division parameters `(shift, m_hi, m_lo)` for
/// `floor(d * dim / q_span)` via `M = floor(dim * 2^64 / (q_span << shift)) + 1`.
///
/// Matches `cell_1d` in `bin.wgsl` and the Lean 4 `cell_exact` theorem. Returns `None` if
/// `q_span == 0`, `dim == 0`, or `dim > MAX_DATASHADE_DIM`.
#[inline]
pub fn compute_fixed_point_mul(q_span: u32, dim: u32) -> Option<(u32, u32, u32)> {
    if q_span == 0 || dim == 0 || (dim as usize) > MAX_DATASHADE_DIM {
        return None;
    }
    let shift = q_span.leading_zeros();
    let w = (u64::from(q_span) << shift) as u128;
    let m = ((u128::from(dim) << 64) / w) + 1;
    debug_assert!(m <= u128::from(u64::MAX));
    let m64 = m as u64;
    Some((shift, (m64 >> 32) as u32, m64 as u32))
}

/// CPU mirror of WGSL `mulhi(a, c)`: high 32 bits of `a * c`.
#[inline]
pub fn mulhi_u32(a: u32, c: u32) -> u32 {
    let a0 = a & 0xffff;
    let a1 = a >> 16;
    let c0 = c & 0xffff;
    let c1 = c >> 16;
    let p01 = a0 * c1 + ((a0 * c0) >> 16);
    let p10 = a1 * c0 + (p01 & 0xffff);
    a1 * c1 + (p01 >> 16) + (p10 >> 16)
}

/// CPU mirror of WGSL `cell_1d`: exact `floor(d_in * dim / q_span)` for all `d_in < q_span`,
/// returning `dim` when `d_in == q_span` (clamped by caller to `dim - 1`).
#[inline]
pub fn fixed_point_cell_1d(d_in: u32, shift: u32, m_hi: u32, m_lo: u32) -> u32 {
    let d = d_in << shift;
    let lo = d.wrapping_mul(m_hi);
    let s = lo.wrapping_add(mulhi_u32(d, m_lo));
    mulhi_u32(d, m_hi) + u32::from(s < lo)
}

/// Encode a finite `f32` into an order-preserving `u32` key in `(0, u32::MAX)` suitable for
/// `atomicMin` / `atomicMax` in WGSL. Non-finite values map to [`Q_SENTINEL`].
#[inline]
pub fn encode_order_preserving_f32(v: f32) -> u32 {
    if !v.is_finite() {
        return Q_SENTINEL;
    }
    let canon = if v == 0.0 { 0.0_f32 } else { v };
    let bits = canon.to_bits();
    if (bits & 0x8000_0000) == 0 {
        bits ^ 0x8000_0000
    } else {
        !bits
    }
}

/// Decode an order-preserving `u32` key produced by [`encode_order_preserving_f32`] back to `f32`.
#[inline]
pub fn decode_order_preserving_f32(key: u32) -> f32 {
    if (key & 0x8000_0000) != 0 {
        f32::from_bits(key ^ 0x8000_0000)
    } else {
        f32::from_bits(!key)
    }
}

/// Quantize a single scale-transformed coordinate `t` over `[t_min, t_max]` into `0..=Q_COORD_MAX`.
///
/// Returns `None` if `t` is non-finite or outside `[t_min, t_max]`, or if `t_max <= t_min`.
#[inline]
pub fn quantize_coord_f64(t: f64, t_min: f64, t_max: f64) -> Option<u32> {
    let span = t_max - t_min;
    if !t.is_finite() || !span.is_finite() || span <= 0.0 || t < t_min || t > t_max {
        return None;
    }
    let u = ((t - t_min) / span).clamp(0.0, 1.0);
    let q = (u * f64::from(Q_COORD_MAX)).round();
    Some((q as u64).min(u64::from(Q_COORD_MAX)) as u32)
}

/// Quantize `(x, y)` coordinates in `f64` after applying `(xscale, yscale)` over `[tx_bounds, ty_bounds]`.
///
/// Points outside the scale domain or outside the bounds receive `[Q_SENTINEL, Q_SENTINEL]`.
pub fn quantize_points(
    x: &[f64],
    y: &[f64],
    tx_bounds: (f64, f64),
    ty_bounds: (f64, f64),
    xscale: &ScaleKind,
    yscale: &ScaleKind,
) -> Vec<[u32; 2]> {
    let linear_both = matches!(xscale, ScaleKind::Linear) && matches!(yscale, ScaleKind::Linear);
    let mut out = Vec::with_capacity(x.len());
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let (tx, ty) = if linear_both {
            (xi, yi)
        } else if in_scale_domain(xi, xscale) && in_scale_domain(yi, yscale) {
            (scale_forward(xi, xscale), scale_forward(yi, yscale))
        } else {
            out.push([Q_SENTINEL, Q_SENTINEL]);
            continue;
        };
        match (
            quantize_coord_f64(tx, tx_bounds.0, tx_bounds.1),
            quantize_coord_f64(ty, ty_bounds.0, ty_bounds.1),
        ) {
            (Some(qx), Some(qy)) => out.push([qx, qy]),
            _ => out.push([Q_SENTINEL, Q_SENTINEL]),
        }
    }
    out
}

/// Quantize scalar values for the requested [`DatashadeAgg`] reduction.
///
/// Returns `None` when `agg` is unsupported for the given values (for example `Std` with more than
/// [`MAX_GPU_STD_POINTS`] points, or `Min`/`Max` containing finite `f64` values that overflow `f32`).
pub fn quantize_values(values: &[f64], agg: DatashadeAgg) -> Option<(Vec<u32>, (f64, f64))> {
    match agg {
        DatashadeAgg::Count | DatashadeAgg::Any => Some((Vec::new(), (0.0, 1.0))),
        DatashadeAgg::Min | DatashadeAgg::Max => {
            let mut out = Vec::with_capacity(values.len());
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in values {
                if !v.is_finite() {
                    out.push(Q_SENTINEL);
                } else {
                    let vf = v as f32;
                    if !vf.is_finite() {
                        return None;
                    }
                    lo = lo.min(v);
                    hi = hi.max(v);
                    out.push(encode_order_preserving_f32(vf));
                }
            }
            let range = if lo.is_finite() && hi.is_finite() {
                (lo, hi)
            } else {
                (0.0, 1.0)
            };
            Some((out, range))
        }
        DatashadeAgg::Sum | DatashadeAgg::Mean | DatashadeAgg::Std => {
            if agg == DatashadeAgg::Std && values.len() > MAX_GPU_STD_POINTS {
                return None;
            }
            let q_max = if agg == DatashadeAgg::Std {
                Q_STD_MAX
            } else {
                Q_SUM_MAX
            };
            let mut lo = f64::INFINITY;
            let mut hi = f64::NEG_INFINITY;
            for &v in values {
                if v.is_finite() {
                    if v < lo {
                        lo = v;
                    }
                    if v > hi {
                        hi = v;
                    }
                }
            }
            if !lo.is_finite() || !hi.is_finite() {
                return Some((vec![Q_SENTINEL; values.len()], (0.0, 1.0)));
            }
            let span = hi - lo;
            if !span.is_finite() {
                return None;
            }
            let mut out = Vec::with_capacity(values.len());
            if span == 0.0 {
                for &v in values {
                    out.push(if v.is_finite() { 0 } else { Q_SENTINEL });
                }
            } else {
                let scale = f64::from(q_max) / span;
                for &v in values {
                    if !v.is_finite() {
                        out.push(Q_SENTINEL);
                    } else {
                        let q = (((v - lo) * scale).round()).clamp(0.0, f64::from(q_max)) as u32;
                        out.push(q);
                    }
                }
            }
            Some((out, (lo, hi)))
        }
    }
}

/// Retained pre-quantized 2D point cloud supporting fast zoom/pan rebinning via any [`PointBinner`]
/// with automatic deterministic CPU fallback.
#[derive(Debug, Clone)]
pub struct RetainedPointCloud {
    x_raw: Arc<[f64]>,
    y_raw: Arc<[f64]>,
    values_raw: Option<Arc<[f64]>>,
    points_q: Vec<[u32; 2]>,
    values_q: Option<Vec<u32>>,
    val_range: (f64, f64),
    full_x_bounds: (f64, f64),
    full_y_bounds: (f64, f64),
    full_tx: (f64, f64),
    full_ty: (f64, f64),
    xscale: ScaleKind,
    yscale: ScaleKind,
    agg: DatashadeAgg,
}

impl RetainedPointCloud {
    /// Quantize `(x, y)` (and optional `values`) once over the full dataset range.
    pub fn new(
        x: Arc<[f64]>,
        y: Arc<[f64]>,
        values: Option<Arc<[f64]>>,
        xscale: ScaleKind,
        yscale: ScaleKind,
        agg: DatashadeAgg,
    ) -> Result<Self, CoreError> {
        let vals_opt = validate_point_inputs(&x, &y, values.as_deref(), agg)?;
        let probe_cfg = DatashadeConfig {
            xscale: xscale.clone(),
            yscale: yscale.clone(),
            agg,
            ..DatashadeConfig::default()
        };
        let bounds = crate::datashade::aggregate::resolve_bounds(
            &x,
            &y,
            vals_opt,
            agg.requires_values(),
            &probe_cfg,
        )?;

        let points_q = quantize_points(
            &x,
            &y,
            (bounds.tx0, bounds.tx1),
            (bounds.ty0, bounds.ty1),
            &xscale,
            &yscale,
        );

        let (values_q, val_range) = if agg.requires_values() {
            match vals_opt.and_then(|v| quantize_values(v, agg)) {
                Some((vq, vr)) => (Some(vq), vr),
                None => (None, (0.0, 1.0)),
            }
        } else {
            (None, (0.0, 1.0))
        };

        Ok(Self {
            x_raw: x,
            y_raw: y,
            values_raw: values,
            points_q,
            values_q,
            val_range,
            full_x_bounds: bounds.x_bounds,
            full_y_bounds: bounds.y_bounds,
            full_tx: (bounds.tx0, bounds.tx1),
            full_ty: (bounds.ty0, bounds.ty1),
            xscale,
            yscale,
            agg,
        })
    }

    /// Borrow the full pre-quantized coordinate buffer.
    pub fn points_q(&self) -> &[[u32; 2]] {
        &self.points_q
    }

    /// Borrow the optional pre-quantized value buffer.
    pub fn values_q(&self) -> Option<&[u32]> {
        self.values_q.as_deref()
    }

    /// Full dataset bounds `((xmin, xmax), (ymin, ymax))`.
    pub fn full_bounds(&self) -> ((f64, f64), (f64, f64)) {
        (self.full_x_bounds, self.full_y_bounds)
    }

    /// Scalar value dequantization range `(vmin, vmax)`.
    pub fn val_range(&self) -> (f64, f64) {
        self.val_range
    }

    /// Build a [`FixedPointJob`] for the requested zoom window `view_x`, `view_y` and grid `nx × ny`.
    ///
    /// Returns `None` when the view extends outside the retained quantization domain, collapses to
    /// zero quantized width, exceeds dimension limits, or lacks compatible quantized values.
    pub fn fixed_point_job(
        &self,
        view_x: (f64, f64),
        view_y: (f64, f64),
        nx: usize,
        ny: usize,
    ) -> Option<FixedPointJob<'_>> {
        if !(MIN_DATASHADE_DIM..=MAX_DATASHADE_DIM).contains(&nx)
            || !(MIN_DATASHADE_DIM..=MAX_DATASHADE_DIM).contains(&ny)
        {
            return None;
        }
        if self.agg.requires_values() && self.values_q.is_none() {
            return None;
        }
        if self.agg == DatashadeAgg::Std && self.points_q.len() > MAX_GPU_STD_POINTS {
            return None;
        }
        if !in_scale_domain(view_x.0, &self.xscale)
            || !in_scale_domain(view_x.1, &self.xscale)
            || !in_scale_domain(view_y.0, &self.yscale)
            || !in_scale_domain(view_y.1, &self.yscale)
        {
            return None;
        }
        let vx0 = scale_forward(view_x.0, &self.xscale);
        let vx1 = scale_forward(view_x.1, &self.xscale);
        let vy0 = scale_forward(view_y.0, &self.yscale);
        let vy1 = scale_forward(view_y.1, &self.yscale);
        if !vx0.is_finite() || !vx1.is_finite() || vx0 >= vx1 {
            return None;
        }
        if !vy0.is_finite() || !vy1.is_finite() || vy0 >= vy1 {
            return None;
        }

        let qx0 = quantize_coord_f64(vx0, self.full_tx.0, self.full_tx.1)?;
        let qx1 = quantize_coord_f64(vx1, self.full_tx.0, self.full_tx.1)?;
        let qy0 = quantize_coord_f64(vy0, self.full_ty.0, self.full_ty.1)?;
        let qy1 = quantize_coord_f64(vy1, self.full_ty.0, self.full_ty.1)?;
        if qx1 <= qx0 || qy1 <= qy0 {
            return None;
        }

        Some(FixedPointJob {
            points_q: &self.points_q,
            values_q: self.values_q.as_deref(),
            q_lo: [qx0, qy0],
            q_span: [qx1 - qx0, qy1 - qy0],
            dims: [nx as u32, ny as u32],
            agg: self.agg,
            val_range: self.val_range,
        })
    }

    /// Rebin the retained point cloud for updated `view_limits = (x_range, y_range)`.
    ///
    /// Uses `binner` when supplied and supported for this view; otherwise transparently falls back
    /// to deterministic CPU [`aggregate_points`].
    pub fn rebin(
        &self,
        binner: Option<&dyn PointBinner>,
        view_limits: ((f64, f64), (f64, f64)),
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeGrid, CoreError> {
        let mut view_cfg = cfg.clone();
        view_cfg.x_range = Some(view_limits.0);
        view_cfg.y_range = Some(view_limits.1);
        validate_config(&view_cfg)?;

        if let Some(acc) = binner
            && self.agg == view_cfg.agg
            && self.xscale == view_cfg.xscale
            && self.yscale == view_cfg.yscale
            && let Some(job) =
                self.fixed_point_job(view_limits.0, view_limits.1, view_cfg.nx, view_cfg.ny)
        {
            match acc.bin(&job) {
                Ok(Some(mut grid)) => {
                    grid.x_bounds = view_limits.0;
                    grid.y_bounds = view_limits.1;
                    apply_grid_limits(&mut grid, view_cfg.vmin, view_cfg.vmax);
                    return Ok(grid);
                }
                Ok(None) => {}
                Err(msg) => {
                    return Err(CoreError::InvalidSpec(format!(
                        "datashade PointBinner failed: {msg}"
                    )));
                }
            }
        }

        aggregate_points(
            &self.x_raw,
            &self.y_raw,
            self.values_raw.as_deref(),
            &view_cfg,
        )
    }
}

/// Apply explicit optional `(cfg_vmin, cfg_vmax)` overrides onto a [`DatashadeGrid`].
pub fn apply_grid_limits(grid: &mut DatashadeGrid, cfg_vmin: Option<f64>, cfg_vmax: Option<f64>) {
    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for (&v, &c) in grid.values.iter().zip(grid.counts.iter()) {
        if c > 0 && v.is_finite() {
            if v < data_min {
                data_min = v;
            }
            if v > data_max {
                data_max = v;
            }
        }
    }
    if !data_min.is_finite() || !data_max.is_finite() {
        data_min = 0.0;
        data_max = 1.0;
    }
    let mut vmin = cfg_vmin.unwrap_or(data_min);
    let mut vmax = cfg_vmax.unwrap_or(data_max);
    if vmin > vmax {
        std::mem::swap(&mut vmin, &mut vmax);
    }
    grid.vmin = vmin;
    grid.vmax = vmax;
}

/// Aggregate 2D points using an optional [`PointBinner`] accelerator with seamless CPU fallback
/// whenever `binner` is `None` or returns `Ok(None)`.
pub fn aggregate_points_with_binner(
    x: &[f64],
    y: &[f64],
    values: Option<&[f64]>,
    cfg: &DatashadeConfig,
    binner: Option<&dyn PointBinner>,
) -> Result<DatashadeGrid, CoreError> {
    validate_config(cfg)?;
    let vals_opt = validate_point_inputs(x, y, values, cfg.agg)?;
    let Some(acc) = binner else {
        return aggregate_points(x, y, values, cfg);
    };
    let bounds = crate::datashade::aggregate::resolve_bounds(
        x,
        y,
        vals_opt,
        cfg.agg.requires_values(),
        cfg,
    )?;
    if !bounds.has_data || x.is_empty() {
        return aggregate_points(x, y, values, cfg);
    }

    let points_q = quantize_points(
        x,
        y,
        (bounds.tx0, bounds.tx1),
        (bounds.ty0, bounds.ty1),
        &cfg.xscale,
        &cfg.yscale,
    );
    let (values_q_owned, val_range) = if cfg.agg.requires_values() {
        let Some((vq, vr)) = vals_opt.and_then(|v| quantize_values(v, cfg.agg)) else {
            return aggregate_points(x, y, values, cfg);
        };
        (Some(vq), vr)
    } else {
        (None, (0.0, 1.0))
    };

    let job = FixedPointJob {
        points_q: &points_q,
        values_q: values_q_owned.as_deref(),
        q_lo: [0, 0],
        q_span: [Q_COORD_MAX, Q_COORD_MAX],
        dims: [cfg.nx as u32, cfg.ny as u32],
        agg: cfg.agg,
        val_range,
    };

    match acc.bin(&job) {
        Ok(Some(mut grid)) => {
            grid.x_bounds = bounds.x_bounds;
            grid.y_bounds = bounds.y_bounds;
            apply_grid_limits(&mut grid, cfg.vmin, cfg.vmax);
            Ok(grid)
        }
        Ok(None) => aggregate_points(x, y, values, cfg),
        Err(msg) => Err(CoreError::InvalidSpec(format!(
            "datashade PointBinner failed: {msg}"
        ))),
    }
}
