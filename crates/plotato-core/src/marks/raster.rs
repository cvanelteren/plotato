//! Shared 2D Cartesian raster/grid mark descriptors (`Image`, `GeoRaster`, `QuadMesh`)
//! and RGBA pixel buffer assembly helpers.

use crate::{ColorNorm, Interpolation};
use plotato_style::{Color, Colormap};

/// Borrowed parameters for dispatching a Cartesian `SeriesSpec::Image`.
pub struct ImageMark<'a> {
    pub data: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
    pub extent: Option<[f64; 4]>,
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub origin_lower: bool,
    pub interpolation: Interpolation,
    pub alpha: f32,
}

/// Borrowed parameters for dispatching a Cartesian `SeriesSpec::GeoRaster`.
pub struct GeoRasterMark<'a> {
    pub values: &'a [f64],
    pub rgba: Option<&'a [u8]>,
    pub nrows: usize,
    pub ncols: usize,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub interpolation: Interpolation,
    pub alpha: f32,
    pub source_crs: Option<plotato_geo::InputCrs>,
    pub affine: Option<[f64; 6]>,
}

/// Borrowed parameters for dispatching a Cartesian `SeriesSpec::QuadMesh`.
pub struct QuadMeshMark<'a> {
    pub x_edges: &'a [f64],
    pub y_edges: &'a [f64],
    pub z: &'a [f64],
    pub nrows: usize,
    pub ncols: usize,
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub alpha: f32,
    pub edgecolor: Option<Color>,
    pub linewidth: Option<f64>,
}

/// Assemble an `nrows * ncols * 4` straight-alpha RGBA8 buffer from a scalar grid with
/// optional axis flips. `NaN`/non-finite values emit `[0, 0, 0, 0]`.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_scalar_grid_rgba(
    data: &[f64],
    nrows: usize,
    ncols: usize,
    flip_x: bool,
    flip_y: bool,
    cmap: &Colormap,
    color_norm: &ColorNorm,
    lo: f64,
    hi: f64,
    eff_alpha: f32,
    use_color_with_alpha: bool,
) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(nrows * ncols * 4);
    for py_r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        for px_c in 0..ncols {
            let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
            let val = data[src_r * ncols + src_c];
            if !val.is_finite() {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                let c = cmap.sample(color_norm.normalize(val, lo, hi));
                let px = if use_color_with_alpha {
                    c.with_alpha(c.a * eff_alpha).to_rgba8()
                } else {
                    let mut raw = c.to_rgba8();
                    raw[3] = ((raw[3] as f32) * eff_alpha).round() as u8;
                    raw
                };
                rgba.extend_from_slice(&px);
            }
        }
    }
    rgba
}

/// Assemble an `nrows * ncols * 4` straight-alpha RGBA8 buffer from an existing RGBA8 buffer
/// with optional axis flips and alpha scaling.
pub fn rasterize_rgba_grid(
    buf: &[u8],
    nrows: usize,
    ncols: usize,
    flip_x: bool,
    flip_y: bool,
    eff_alpha: f32,
) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(nrows * ncols * 4);
    for py_r in 0..nrows {
        let src_r = if flip_y { nrows - 1 - py_r } else { py_r };
        for px_c in 0..ncols {
            let src_c = if flip_x { ncols - 1 - px_c } else { px_c };
            let base = (src_r * ncols + src_c) * 4;
            let a = ((buf[base + 3] as f32) * eff_alpha).round() as u8;
            rgba.extend_from_slice(&[buf[base], buf[base + 1], buf[base + 2], a]);
        }
    }
    rgba
}
