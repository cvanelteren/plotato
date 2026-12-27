//! Pluggable fixed-point point binner seam for compute-shader datashading (implemented in PR-C).

use crate::datashade::{DatashadeAgg, DatashadeGrid};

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
