//! Pure-Rust inverse-projection geospatial raster reprojection across all 51 projections.
//!
//! Uses inverse-projection scanlines: for each output pixel `(px, py)` in projected
//! `(x_bounds, y_bounds)`, maps `(x, y)` back to geographic `(lon, lat)` via
//! [`crate::inverse_project_lonlat_shifted`], verifies forward round-trip consistency to
//! reject outside-limb / outside-domain artifacts, wraps longitude cleanly into the source
//! raster extent (`[-180, 180]`, `[0, 360]`, or antimeridian-crossing regional domains),
//! and samples using nearest-neighbor or nodata-aware bilinear interpolation.

use crate::projections::{
    GeoProjection, inverse_project_lonlat_shifted, project_lonlat_shifted, projection_bounds,
    projection_extent_bounds,
};
use serde::{Deserialize, Serialize};

/// Resampling kernel for geospatial raster reprojection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RasterInterp {
    /// Nearest source pixel center (preserves discrete / categorical raster values).
    Nearest,
    /// Bilinear interpolation over finite non-nodata source neighbors (default).
    #[default]
    Bilinear,
}

impl RasterInterp {
    /// Parse an interpolation name (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "nearest" | "near" | "nn" => Some(Self::Nearest),
            "bilinear" | "linear" => Some(Self::Bilinear),
            _ => None,
        }
    }
}

/// Geographic bounding extent of a source lat/lon raster grid.
///
/// Row `0` of the source grid is located at `lat_max` (north-up GeoTIFF / `origin="upper"`
/// convention) and row `src_rows - 1` is located at `lat_min`. Passing `lat_min > lat_max`
/// seamlessly supports bottom-up / descending-extent rasters (row `0` at `lat_max`, row
/// `src_rows - 1` at `lat_min`). Both `[-180, 180]` and `[0, 360]` (as well as
/// antimeridian-crossing regional bounds like `[170, 190]`) are supported automatically.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GeoRasterExtent {
    pub lon_min: f64,
    pub lon_max: f64,
    pub lat_min: f64,
    pub lat_max: f64,
}

impl Default for GeoRasterExtent {
    fn default() -> Self {
        Self::global()
    }
}

impl GeoRasterExtent {
    /// Full global geographic extent `[-180, 180] x [-90, 90]`.
    pub const fn global() -> Self {
        Self {
            lon_min: -180.0,
            lon_max: 180.0,
            lat_min: -90.0,
            lat_max: 90.0,
        }
    }

    /// Create a new geographic raster extent.
    pub const fn new(lon_min: f64, lon_max: f64, lat_min: f64, lat_max: f64) -> Self {
        Self {
            lon_min,
            lon_max,
            lat_min,
            lat_max,
        }
    }

    /// Returns `true` when all bounds are finite and span non-zero width and height.
    pub fn is_valid(&self) -> bool {
        self.lon_min.is_finite()
            && self.lon_max.is_finite()
            && self.lat_min.is_finite()
            && self.lat_max.is_finite()
            && (self.lon_max - self.lon_min).abs() > 1e-12
            && (self.lat_max - self.lat_min).abs() > 1e-12
    }
}

/// Reprojected scalar raster in target map-projection coordinates.
///
/// Row `0` corresponds to `y_bounds.1` (top / north) and row `height - 1` corresponds
/// to `y_bounds.0` (bottom / south). Invalid, outside-projection, outside-limb, or
/// nodata pixels have `values[i] = f64::NAN` and `valid_mask[i] = false`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReprojectedRaster {
    pub width: usize,
    pub height: usize,
    pub values: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
}

/// Reprojected straight RGBA8 raster in target map-projection coordinates.
///
/// Row `0` corresponds to `y_bounds.1` (top / north) and row `height - 1` corresponds
/// to `y_bounds.0` (bottom / south). Invalid, outside-projection, or outside-limb pixels
/// have RGBA `[0, 0, 0, 0]` and `valid_mask[i] = false`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReprojectedRgbaRaster {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
    pub valid_mask: Vec<bool>,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
}

#[inline]
fn is_nodata(val: f64, nodata: Option<f64>) -> bool {
    if !val.is_finite() {
        return true;
    }
    if let Some(nd) = nodata {
        if nd.is_nan() {
            return false;
        }
        let tol = 1e-12 * nd.abs().max(1.0);
        if (val - nd).abs() <= tol {
            return true;
        }
    }
    false
}

/// Map a geographic longitude `lon` (typically in `[-180, 180]`) into `[lon_lo, lon_hi]`,
/// cleanly supporting `[-180, 180]`, `[0, 360]`, and antimeridian-crossing ranges.
#[inline]
fn wrap_lon_into_range(lon: f64, lon_lo: f64, lon_hi: f64) -> Option<f64> {
    const EPS: f64 = 1e-9;
    if lon >= lon_lo - EPS && lon <= lon_hi + EPS {
        return Some(lon.clamp(lon_lo, lon_hi));
    }
    let shifted = lon_lo + (lon - lon_lo).rem_euclid(360.0);
    if shifted <= lon_hi + EPS {
        return Some(shifted.clamp(lon_lo, lon_hi));
    }
    let shifted_down = shifted - 360.0;
    if shifted_down >= lon_lo - EPS {
        return Some(shifted_down.clamp(lon_lo, lon_hi));
    }
    None
}

#[inline]
fn lonlat_to_fractional_rc(
    lon: f64,
    lat: f64,
    extent: GeoRasterExtent,
    src_rows: usize,
    src_cols: usize,
) -> Option<(f64, f64, bool)> {
    let lat_lo = extent.lat_min.min(extent.lat_max);
    let lat_hi = extent.lat_min.max(extent.lat_max);
    if lat < lat_lo - 1e-9 || lat > lat_hi + 1e-9 {
        return None;
    }
    let lat_c = lat.clamp(lat_lo, lat_hi);

    let lon_lo = extent.lon_min.min(extent.lon_max);
    let lon_hi = extent.lon_min.max(extent.lon_max);
    let lon_w = wrap_lon_into_range(lon, lon_lo, lon_hi)?;

    let frac_x = (lon_w - extent.lon_min) / (extent.lon_max - extent.lon_min);
    let frac_y = (extent.lat_max - lat_c) / (extent.lat_max - extent.lat_min);
    if !frac_x.is_finite() || !frac_y.is_finite() {
        return None;
    }
    let fx = frac_x.clamp(0.0, 1.0);
    let fy = frac_y.clamp(0.0, 1.0);
    let wrap_x = (extent.lon_max - extent.lon_min).abs() >= 359.5;
    let u = fx * (src_cols as f64) - 0.5;
    let v = fy * (src_rows as f64) - 0.5;
    Some((u, v, wrap_x))
}

#[inline]
fn sample_scalar(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    u: f64,
    v: f64,
    wrap_x: bool,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> Option<f64> {
    match interp {
        RasterInterp::Nearest => {
            let mut c = u.round() as isize;
            if wrap_x {
                c = c.rem_euclid(src_cols as isize);
            } else {
                c = c.clamp(0, src_cols as isize - 1);
            }
            let r = (v.round() as isize).clamp(0, src_rows as isize - 1) as usize;
            let val = src[r * src_cols + c as usize];
            if is_nodata(val, nodata) {
                None
            } else {
                Some(val)
            }
        }
        RasterInterp::Bilinear => {
            let v_clamped = v.clamp(0.0, (src_rows - 1) as f64);
            let r0 = v_clamped.floor() as usize;
            let r1 = (r0 + 1).min(src_rows - 1);
            let ty = v_clamped - (r0 as f64);

            let (c0, c1, tx) = if wrap_x {
                let u_floor = u.floor();
                let c0_i = (u_floor as isize).rem_euclid(src_cols as isize) as usize;
                let c1_i = (c0_i + 1) % src_cols;
                (c0_i, c1_i, u - u_floor)
            } else {
                let u_clamped = u.clamp(0.0, (src_cols - 1) as f64);
                let c0_i = u_clamped.floor() as usize;
                let c1_i = (c0_i + 1).min(src_cols - 1);
                (c0_i, c1_i, u_clamped - (c0_i as f64))
            };

            let w00 = (1.0 - tx) * (1.0 - ty);
            let w01 = tx * (1.0 - ty);
            let w10 = (1.0 - tx) * ty;
            let w11 = tx * ty;

            let samples = [
                (w00, src[r0 * src_cols + c0]),
                (w01, src[r0 * src_cols + c1]),
                (w10, src[r1 * src_cols + c0]),
                (w11, src[r1 * src_cols + c1]),
            ];

            let mut sum = 0.0;
            let mut w_sum = 0.0;
            for (w, val) in samples {
                if w > 0.0 && !is_nodata(val, nodata) {
                    sum += w * val;
                    w_sum += w;
                }
            }
            if w_sum >= 0.5 - 1e-12 {
                Some(sum / w_sum)
            } else {
                None
            }
        }
    }
}

#[inline]
fn sample_rgba(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    u: f64,
    v: f64,
    wrap_x: bool,
    interp: RasterInterp,
) -> Option<[u8; 4]> {
    let pixel_at = |r: usize, c: usize| -> [u8; 4] {
        let base = (r * src_cols + c) * 4;
        [
            src_rgba[base],
            src_rgba[base + 1],
            src_rgba[base + 2],
            src_rgba[base + 3],
        ]
    };

    match interp {
        RasterInterp::Nearest => {
            let mut c = u.round() as isize;
            if wrap_x {
                c = c.rem_euclid(src_cols as isize);
            } else {
                c = c.clamp(0, src_cols as isize - 1);
            }
            let r = (v.round() as isize).clamp(0, src_rows as isize - 1) as usize;
            let px = pixel_at(r, c as usize);
            if px[3] == 0 { None } else { Some(px) }
        }
        RasterInterp::Bilinear => {
            let v_clamped = v.clamp(0.0, (src_rows - 1) as f64);
            let r0 = v_clamped.floor() as usize;
            let r1 = (r0 + 1).min(src_rows - 1);
            let ty = v_clamped - (r0 as f64);

            let (c0, c1, tx) = if wrap_x {
                let u_floor = u.floor();
                let c0_i = (u_floor as isize).rem_euclid(src_cols as isize) as usize;
                let c1_i = (c0_i + 1) % src_cols;
                (c0_i, c1_i, u - u_floor)
            } else {
                let u_clamped = u.clamp(0.0, (src_cols - 1) as f64);
                let c0_i = u_clamped.floor() as usize;
                let c1_i = (c0_i + 1).min(src_cols - 1);
                (c0_i, c1_i, u_clamped - (c0_i as f64))
            };

            let w00 = (1.0 - tx) * (1.0 - ty);
            let w01 = tx * (1.0 - ty);
            let w10 = (1.0 - tx) * ty;
            let w11 = tx * ty;

            let samples = [
                (w00, pixel_at(r0, c0)),
                (w01, pixel_at(r0, c1)),
                (w10, pixel_at(r1, c0)),
                (w11, pixel_at(r1, c1)),
            ];

            let mut r_acc = 0.0;
            let mut g_acc = 0.0;
            let mut b_acc = 0.0;
            let mut a_acc = 0.0;
            let mut rgb_w = 0.0;
            let mut valid_w = 0.0;

            for (w, px) in samples {
                if w > 0.0 {
                    let af = (px[3] as f64) / 255.0;
                    if px[3] > 0 {
                        let pw = w * af;
                        r_acc += pw * (px[0] as f64);
                        g_acc += pw * (px[1] as f64);
                        b_acc += pw * (px[2] as f64);
                        rgb_w += pw;
                        valid_w += w;
                    }
                    a_acc += w * (px[3] as f64);
                }
            }
            if valid_w < 0.5 - 1e-12 || rgb_w <= 1e-12 {
                return None;
            }
            let r_u8 = (r_acc / rgb_w).round().clamp(0.0, 255.0) as u8;
            let g_u8 = (g_acc / rgb_w).round().clamp(0.0, 255.0) as u8;
            let b_u8 = (b_acc / rgb_w).round().clamp(0.0, 255.0) as u8;
            let a_u8 = a_acc.round().clamp(0.0, 255.0) as u8;
            if a_u8 == 0 {
                None
            } else {
                Some([r_u8, g_u8, b_u8, a_u8])
            }
        }
    }
}

#[inline]
fn roundtrip_tol(proj: GeoProjection) -> f64 {
    let (gx0, gx1, gy0, gy1) = projection_bounds(proj);
    let diag = (gx1 - gx0).hypot(gy1 - gy0);
    (diag * 1e-3).max(1e-6)
}

#[inline]
fn inverse_and_verify(
    x: f64,
    y: f64,
    proj: GeoProjection,
    center_lon: f64,
    tol: f64,
) -> Option<(f64, f64)> {
    let (lon, lat) = inverse_project_lonlat_shifted(x, y, proj, center_lon)?;
    if !lon.is_finite() || !lat.is_finite() || !(-90.0001..=90.0001).contains(&lat) {
        return None;
    }
    let [fx, fy] = project_lonlat_shifted(lon, lat, proj, center_lon)?;
    if !fx.is_finite() || !fy.is_finite() {
        return None;
    }
    if (fx - x).hypot(fy - y) > tol {
        return None;
    }
    Some((lon, lat.clamp(-90.0, 90.0)))
}

#[inline]
fn within_target_domain(
    lon: f64,
    lat: f64,
    proj: GeoProjection,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> bool {
    const EPS: f64 = 1e-6;
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                if lat < blat - EPS {
                    return false;
                }
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                if lat > blat + EPS {
                    return false;
                }
            }
            _ => {}
        }
    }
    if let Some((a, b)) = target_latlim
        && a.is_finite()
        && b.is_finite()
    {
        let (lat_lo, lat_hi) = if a <= b { (a, b) } else { (b, a) };
        if lat < lat_lo - EPS || lat > lat_hi + EPS {
            return false;
        }
    }
    if let Some((a, b)) = target_lonlim
        && a.is_finite()
        && b.is_finite()
    {
        let (lon_lo, lon_hi) = if a <= b { (a, b) } else { (b, a) };
        if (lon_hi - lon_lo) < 360.0 - EPS && wrap_lon_into_range(lon, lon_lo, lon_hi).is_none() {
            return false;
        }
    }
    true
}

/// Reproject a 2D scalar lat/lon raster into any of the 51 built-in [`GeoProjection`]s,
/// honoring an axes `center_lon` shift and optional polar `boundinglat`.
#[allow(clippy::too_many_arguments)]
pub fn reproject_scalar_raster_shifted(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> ReprojectedRaster {
    let eff_clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let (x_min, x_max, y_min, y_max) =
        projection_extent_bounds(*proj, eff_clon, target_lonlim, target_latlim, boundinglat);

    let total = out_rows.saturating_mul(out_cols);
    let mut values = vec![f64::NAN; total];
    let mut valid_mask = vec![false; total];

    if src_rows == 0
        || src_cols == 0
        || out_rows == 0
        || out_cols == 0
        || src.len() != src_rows.saturating_mul(src_cols)
        || !extent.is_valid()
        || !x_min.is_finite()
        || !x_max.is_finite()
        || !y_min.is_finite()
        || !y_max.is_finite()
        || x_max <= x_min
        || y_max <= y_min
    {
        return ReprojectedRaster {
            width: out_cols,
            height: out_rows,
            values,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    }

    let dx = (x_max - x_min) / (out_cols as f64);
    let dy = (y_max - y_min) / (out_rows as f64);
    let tol = roundtrip_tol(*proj);

    for py in 0..out_rows {
        let y = y_max - ((py as f64) + 0.5) * dy;
        let row_offset = py * out_cols;
        for px in 0..out_cols {
            let x = x_min + ((px as f64) + 0.5) * dx;
            let Some((lon, lat)) = inverse_and_verify(x, y, *proj, eff_clon, tol) else {
                continue;
            };
            if !within_target_domain(lon, lat, *proj, target_lonlim, target_latlim, boundinglat) {
                continue;
            }
            let Some((u, v, wrap_x)) =
                lonlat_to_fractional_rc(lon, lat, extent, src_rows, src_cols)
            else {
                continue;
            };
            if let Some(val) = sample_scalar(src, src_rows, src_cols, u, v, wrap_x, interp, nodata)
            {
                let idx = row_offset + px;
                values[idx] = val;
                valid_mask[idx] = true;
            }
        }
    }

    ReprojectedRaster {
        width: out_cols,
        height: out_rows,
        values,
        valid_mask,
        x_bounds: (x_min, x_max),
        y_bounds: (y_min, y_max),
    }
}

/// Reproject a 2D scalar lat/lon raster into any of the 51 built-in [`GeoProjection`]s
/// via inverse-projection scanlines.
///
/// Outside-projection, outside-limb, out-of-extent, and nodata pixels are returned as
/// `f64::NAN` with `valid_mask[i] = false` so renderers composite them transparently.
#[allow(clippy::too_many_arguments)]
pub fn reproject_scalar_raster(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> ReprojectedRaster {
    reproject_scalar_raster_shifted(
        src,
        src_rows,
        src_cols,
        extent,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        0.0,
        None,
        interp,
        nodata,
    )
}

/// Reproject a straight RGBA8 satellite / basemap raster (`src_rows * src_cols * 4` bytes)
/// into any of the 51 built-in [`GeoProjection`]s, honoring an axes `center_lon` shift and
/// optional polar `boundinglat`.
#[allow(clippy::too_many_arguments)]
pub fn reproject_rgba_raster_shifted(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    interp: RasterInterp,
) -> ReprojectedRgbaRaster {
    let eff_clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let (x_min, x_max, y_min, y_max) =
        projection_extent_bounds(*proj, eff_clon, target_lonlim, target_latlim, boundinglat);

    let total = out_rows.saturating_mul(out_cols);
    let mut rgba = vec![0u8; total.saturating_mul(4)];
    let mut valid_mask = vec![false; total];

    let expected_src = src_rows.saturating_mul(src_cols).saturating_mul(4);
    if src_rows == 0
        || src_cols == 0
        || out_rows == 0
        || out_cols == 0
        || src_rgba.len() != expected_src
        || !extent.is_valid()
        || !x_min.is_finite()
        || !x_max.is_finite()
        || !y_min.is_finite()
        || !y_max.is_finite()
        || x_max <= x_min
        || y_max <= y_min
    {
        return ReprojectedRgbaRaster {
            width: out_cols,
            height: out_rows,
            rgba,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    }

    let dx = (x_max - x_min) / (out_cols as f64);
    let dy = (y_max - y_min) / (out_rows as f64);
    let tol = roundtrip_tol(*proj);

    for py in 0..out_rows {
        let y = y_max - ((py as f64) + 0.5) * dy;
        let row_offset = py * out_cols;
        for px in 0..out_cols {
            let x = x_min + ((px as f64) + 0.5) * dx;
            let Some((lon, lat)) = inverse_and_verify(x, y, *proj, eff_clon, tol) else {
                continue;
            };
            if !within_target_domain(lon, lat, *proj, target_lonlim, target_latlim, boundinglat) {
                continue;
            }
            let Some((u, v, wrap_x)) =
                lonlat_to_fractional_rc(lon, lat, extent, src_rows, src_cols)
            else {
                continue;
            };
            if let Some(px_rgba) = sample_rgba(src_rgba, src_rows, src_cols, u, v, wrap_x, interp) {
                let idx = row_offset + px;
                let base = idx * 4;
                rgba[base..base + 4].copy_from_slice(&px_rgba);
                valid_mask[idx] = true;
            }
        }
    }

    ReprojectedRgbaRaster {
        width: out_cols,
        height: out_rows,
        rgba,
        valid_mask,
        x_bounds: (x_min, x_max),
        y_bounds: (y_min, y_max),
    }
}

/// Reproject a straight RGBA8 satellite / basemap raster (`src_rows * src_cols * 4` bytes)
/// into any of the 51 built-in [`GeoProjection`]s.
#[allow(clippy::too_many_arguments)]
pub fn reproject_rgba_raster(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    interp: RasterInterp,
) -> ReprojectedRgbaRaster {
    reproject_rgba_raster_shifted(
        src_rgba,
        src_rows,
        src_cols,
        extent,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        0.0,
        None,
        interp,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_global_field(rows: usize, cols: usize, lon_0_360: bool) -> Vec<f64> {
        let mut out = vec![0.0; rows * cols];
        let lon0 = if lon_0_360 { 0.0 } else { -180.0 };
        for r in 0..rows {
            let lat = 90.0 - ((r as f64 + 0.5) / rows as f64) * 180.0;
            for c in 0..cols {
                let lon = lon0 + ((c as f64 + 0.5) / cols as f64) * 360.0;
                out[r * cols + c] = lat.to_radians().cos() * lon.to_radians().cos() + 0.01 * lat;
            }
        }
        out
    }

    #[test]
    fn reproject_all_51_projections_succeed_with_valid_pixels() {
        let rows = 36;
        let cols = 72;
        let src = synthetic_global_field(rows, cols, false);
        let ext = GeoRasterExtent::global();

        for &name in GeoProjection::builtin_names() {
            let proj = GeoProjection::from_name(name, None, None)
                .unwrap_or_else(|| panic!("unknown builtin projection {name}"));
            let res = reproject_scalar_raster(
                &src,
                rows,
                cols,
                ext,
                &proj,
                48,
                24,
                None,
                None,
                RasterInterp::Bilinear,
                None,
            );
            assert_eq!(res.width, 48);
            assert_eq!(res.height, 24);
            assert_eq!(res.values.len(), 48 * 24);
            assert_eq!(res.valid_mask.len(), 48 * 24);
            let valid_count = res.valid_mask.iter().filter(|&&v| v).count();
            assert!(
                valid_count > 100,
                "projection `{name}` produced too few valid pixels: {valid_count}"
            );
            for (v, &m) in res.values.iter().zip(res.valid_mask.iter()) {
                assert_eq!(
                    v.is_finite(),
                    m,
                    "mask/NaN mismatch for projection `{name}`"
                );
            }
        }
    }

    #[test]
    fn outside_limb_and_boundary_corners_are_masked_transparent() {
        let rows = 36;
        let cols = 72;
        let src = vec![42.0; rows * cols];
        let ext = GeoRasterExtent::global();

        for proj in [
            GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 0.0,
            },
            GeoProjection::Mollweide,
            GeoProjection::Robinson,
            GeoProjection::EqualEarth,
            GeoProjection::NaturalEarth { center_lon: 0.0 },
            GeoProjection::Healpix { center_lon: 0.0 },
        ] {
            let res = reproject_scalar_raster(
                &src,
                rows,
                cols,
                ext,
                &proj,
                64,
                32,
                None,
                None,
                RasterInterp::Bilinear,
                None,
            );
            // Top-left corner (0, 0) lies strictly outside the map limb/boundary.
            assert!(
                !res.valid_mask[0] && res.values[0].is_nan(),
                "corner (0, 0) must be invalid/NaN for {proj:?}"
            );
            // Bottom-right corner also lies outside the map boundary.
            let last = res.values.len() - 1;
            assert!(
                !res.valid_mask[last] && res.values[last].is_nan(),
                "corner (w-1, h-1) must be invalid/NaN for {proj:?}"
            );
            // Center pixel must be valid and equal to 42.0.
            let mid = (res.height / 2) * res.width + (res.width / 2);
            assert!(
                res.valid_mask[mid] && (res.values[mid] - 42.0).abs() < 1e-9,
                "center pixel should be valid for {proj:?}"
            );
        }

        // Spilhaus covers the ocean-centered square cleanly without NaNs at interior points.
        let spil = reproject_scalar_raster(
            &src,
            rows,
            cols,
            ext,
            &GeoProjection::Spilhaus,
            48,
            48,
            None,
            None,
            RasterInterp::Bilinear,
            None,
        );
        let valid_spil = spil.valid_mask.iter().filter(|&&v| v).count();
        assert!(valid_spil > 48 * 48 / 2);
    }

    #[test]
    fn bilinear_outperforms_nearest_on_smooth_field() {
        let rows = 18;
        let cols = 36;
        let src = synthetic_global_field(rows, cols, false);
        let ext = GeoRasterExtent::global();
        let proj = GeoProjection::Robinson;

        let out_w = 120;
        let out_h = 60;
        let near = reproject_scalar_raster(
            &src,
            rows,
            cols,
            ext,
            &proj,
            out_w,
            out_h,
            None,
            None,
            RasterInterp::Nearest,
            None,
        );
        let bilin = reproject_scalar_raster(
            &src,
            rows,
            cols,
            ext,
            &proj,
            out_w,
            out_h,
            None,
            None,
            RasterInterp::Bilinear,
            None,
        );

        let (x_min, x_max) = bilin.x_bounds;
        let (y_min, y_max) = bilin.y_bounds;
        let dx = (x_max - x_min) / out_w as f64;
        let dy = (y_max - y_min) / out_h as f64;

        let mut err_near = 0.0;
        let mut err_bilin = 0.0;
        let mut count = 0usize;
        for py in 4..(out_h - 4) {
            let y = y_max - (py as f64 + 0.5) * dy;
            for px in 4..(out_w - 4) {
                let idx = py * out_w + px;
                if !near.valid_mask[idx] || !bilin.valid_mask[idx] {
                    continue;
                }
                let x = x_min + (px as f64 + 0.5) * dx;
                let (lon, lat) = inverse_project_lonlat_shifted(x, y, proj, 0.0).unwrap();
                let truth = lat.to_radians().cos() * lon.to_radians().cos() + 0.01 * lat;
                err_near += (near.values[idx] - truth).abs();
                err_bilin += (bilin.values[idx] - truth).abs();
                count += 1;
            }
        }
        assert!(count > 1000);
        let mae_near = err_near / count as f64;
        let mae_bilin = err_bilin / count as f64;
        assert!(
            mae_bilin < mae_near * 0.5,
            "expected bilinear MAE ({mae_bilin:.5}) < 0.5 * nearest MAE ({mae_near:.5})"
        );
    }

    #[test]
    fn longitude_0_360_matches_minus_180_180_and_wraps_antimeridian() {
        let rows = 36;
        let cols = 72;
        let src_180 = synthetic_global_field(rows, cols, false);
        let src_360 = synthetic_global_field(rows, cols, true);
        let ext_180 = GeoRasterExtent::new(-180.0, 180.0, -90.0, 90.0);
        let ext_360 = GeoRasterExtent::new(0.0, 360.0, -90.0, 90.0);

        for proj in [
            GeoProjection::PlateCarree,
            GeoProjection::Mollweide,
            GeoProjection::Orthographic {
                center_lon: 180.0,
                center_lat: 0.0,
            },
        ] {
            let r180 = reproject_scalar_raster(
                &src_180,
                rows,
                cols,
                ext_180,
                &proj,
                64,
                32,
                None,
                None,
                RasterInterp::Bilinear,
                None,
            );
            let r360 = reproject_scalar_raster(
                &src_360,
                rows,
                cols,
                ext_360,
                &proj,
                64,
                32,
                None,
                None,
                RasterInterp::Bilinear,
                None,
            );
            let mut compared = 0usize;
            for i in 0..r180.values.len() {
                assert_eq!(r180.valid_mask[i], r360.valid_mask[i]);
                if r180.valid_mask[i] {
                    assert!(
                        (r180.values[i] - r360.values[i]).abs() < 1e-6,
                        "mismatch at idx {i} for {proj:?}: {} vs {}",
                        r180.values[i],
                        r360.values[i]
                    );
                    compared += 1;
                }
            }
            assert!(compared > 500);
        }
    }

    #[test]
    fn descending_lat_rows_and_nan_nodata_masking_work_cleanly() {
        let rows = 10;
        let cols = 20;
        // Row 0 = South (-90), Row 9 = North (+90) when passed with lat_min=90, lat_max=-90
        let mut src_bottom_up = vec![0.0; rows * cols];
        for r in 0..rows {
            let lat = -90.0 + ((r as f64 + 0.5) / rows as f64) * 180.0;
            for c in 0..cols {
                src_bottom_up[r * cols + c] = lat;
            }
        }
        // Inject explicit nodata sentinel and NaN
        src_bottom_up[5 * cols + 10] = -9999.0;
        src_bottom_up[2 * cols + 4] = f64::NAN;

        let ext = GeoRasterExtent::new(-180.0, 180.0, 90.0, -90.0);
        let res = reproject_scalar_raster(
            &src_bottom_up,
            rows,
            cols,
            ext,
            &GeoProjection::PlateCarree,
            20,
            10,
            None,
            None,
            RasterInterp::Bilinear,
            Some(-9999.0),
        );

        // Output row 0 is North (+90 -> ~+81), output row 9 is South (-90 -> ~-81).
        assert!(
            res.values[0] > 70.0,
            "top row should be northern hemisphere: {}",
            res.values[0]
        );
        assert!(
            res.values[9 * 20] < -70.0,
            "bottom row should be southern hemisphere: {}",
            res.values[9 * 20]
        );
        // The nodata cell at src row 5 (out row 4, col 10) and NaN at src row 2 (out row 7, col 4) must be NaN.
        assert!(!res.valid_mask[4 * 20 + 10] && res.values[4 * 20 + 10].is_nan());
        assert!(!res.valid_mask[7 * 20 + 4] && res.values[7 * 20 + 4].is_nan());
        // Adjacent finite cells must not be contaminated by -9999.0.
        for &v in &res.values {
            if v.is_finite() {
                assert!(
                    v > -100.0 && v < 100.0,
                    "nodata leaked into valid value: {v}"
                );
            }
        }
    }

    #[test]
    fn reproject_rgba_raster_masks_outside_limb_transparent() {
        let rows = 18;
        let cols = 36;
        let mut src_rgba = vec![0u8; rows * cols * 4];
        for i in 0..(rows * cols) {
            src_rgba[i * 4] = 200;
            src_rgba[i * 4 + 1] = 100;
            src_rgba[i * 4 + 2] = 50;
            src_rgba[i * 4 + 3] = 255;
        }
        let proj = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let res = reproject_rgba_raster(
            &src_rgba,
            rows,
            cols,
            GeoRasterExtent::global(),
            &proj,
            40,
            40,
            None,
            None,
            RasterInterp::Bilinear,
        );
        // Corner (0, 0) outside orthographic disc must be transparent [0, 0, 0, 0]
        assert!(!res.valid_mask[0]);
        assert_eq!(&res.rgba[0..4], &[0, 0, 0, 0]);
        // Center pixel must match [200, 100, 50, 255]
        let mid = 20 * 40 + 20;
        assert!(res.valid_mask[mid]);
        assert_eq!(&res.rgba[mid * 4..mid * 4 + 4], &[200, 100, 50, 255]);
    }

    #[test]
    fn npstere_boundinglat_masks_all_pixels_south_of_60n() {
        let rows = 36;
        let cols = 72;
        let src = vec![1.0; rows * cols];
        let proj = GeoProjection::NorthPolarStereo { center_lon: 0.0 };
        let res = reproject_scalar_raster_shifted(
            &src,
            rows,
            cols,
            GeoRasterExtent::global(),
            &proj,
            96,
            96,
            None,
            None,
            0.0,
            Some(60.0),
            RasterInterp::Bilinear,
            None,
        );
        let (x_min, x_max) = res.x_bounds;
        let (y_min, y_max) = res.y_bounds;
        let dx = (x_max - x_min) / res.width as f64;
        let dy = (y_max - y_min) / res.height as f64;
        let mut south_valid = 0usize;
        let mut north_valid = 0usize;
        for py in 0..res.height {
            let y = y_max - (py as f64 + 0.5) * dy;
            for px in 0..res.width {
                let x = x_min + (px as f64 + 0.5) * dx;
                let idx = py * res.width + px;
                if let Some((_lon, lat)) = inverse_project_lonlat_shifted(x, y, proj, 0.0) {
                    if lat < 60.0 - 1e-4 {
                        if res.valid_mask[idx] || res.values[idx].is_finite() {
                            south_valid += 1;
                        }
                    } else if res.valid_mask[idx] {
                        north_valid += 1;
                    }
                }
            }
        }
        assert_eq!(south_valid, 0, "no pixels south of 60N may be valid");
        assert!(north_valid > 4000, "interior polar cap must be valid");
    }
}
