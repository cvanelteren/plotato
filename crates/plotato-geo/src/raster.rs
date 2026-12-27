//! Pure-Rust inverse-projection geospatial raster reprojection across all 51 projections.
//!
//! Uses inverse-projection scanlines: for each output pixel `(px, py)` in projected
//! `(x_bounds, y_bounds)`, maps `(x, y)` back to geographic `(lon, lat)` via
//! [`crate::inverse_project_lonlat_shifted`], verifies forward round-trip consistency to
//! reject outside-limb / outside-domain artifacts, wraps longitude cleanly into the source
//! raster extent (`[-180, 180]`, `[0, 360]`, or antimeridian-crossing regional domains),
//! and samples using nearest-neighbor or nodata-aware bilinear interpolation.

use crate::crs::{InputCrs, WGS84_A};
use crate::projections::{
    GeoProjection, inverse_project_lonlat_shifted, project_lonlat_shifted, projection_bounds,
    projection_extent_bounds,
};
use serde::{Deserialize, Serialize};

/// Full equatorial circumference in spherical Web Mercator (`2 * pi * WGS84_A` meters).
const WEB_MERCATOR_WORLD_WIDTH: f64 = 2.0 * std::f64::consts::PI * WGS84_A;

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

/// Precomputed exact 2×2 inverse of a 6-element GDAL/GeoTIFF affine geotransform
/// `[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`:
/// ```text
/// src_x = origin_x + col * px_x + row * rot_x
/// src_y = origin_y + col * rot_y + row * px_y
/// ```
#[derive(Debug, Clone, Copy)]
struct AffineInverse {
    origin_x: f64,
    origin_y: f64,
    inv_xx: f64,
    inv_xy: f64,
    inv_yx: f64,
    inv_yy: f64,
    wrap_x: bool,
}

impl AffineInverse {
    fn from_gdal(gt: [f64; 6], geographic: bool, src_cols: usize) -> Option<Self> {
        if gt.iter().any(|v| !v.is_finite()) {
            return None;
        }
        let [origin_x, px_x, rot_x, origin_y, rot_y, px_y] = gt;
        let det = px_x * px_y - rot_x * rot_y;
        if !det.is_finite() || det.abs() <= 1e-24 {
            return None;
        }
        let inv_det = 1.0 / det;
        let wrap_x = geographic
            && rot_x.abs() < 1e-12
            && rot_y.abs() < 1e-12
            && (px_x * (src_cols as f64)).abs() >= 359.5;
        Some(Self {
            origin_x,
            origin_y,
            inv_xx: px_y * inv_det,
            inv_xy: -rot_x * inv_det,
            inv_yx: -rot_y * inv_det,
            inv_yy: px_x * inv_det,
            wrap_x,
        })
    }

    fn from_extent(extent: GeoRasterExtent, src_rows: usize, src_cols: usize) -> Option<Self> {
        if !extent.is_valid() || src_rows == 0 || src_cols == 0 {
            return None;
        }
        let px_x = (extent.lon_max - extent.lon_min) / (src_cols as f64);
        let px_y = (extent.lat_min - extent.lat_max) / (src_rows as f64);
        Self::from_gdal(
            [extent.lon_min, px_x, 0.0, extent.lat_max, 0.0, px_y],
            false,
            src_cols,
        )
    }

    /// Map `(src_x, src_y)` in source CRS units to pixel-center coordinates `(u, v)` if inside
    /// the `[0, src_cols] x [0, src_rows]` raster footprint.
    #[inline]
    fn xy_to_uv(&self, sx: f64, sy: f64, src_rows: usize, src_cols: usize) -> Option<(f64, f64)> {
        const EPS: f64 = 1e-9;
        let dx = sx - self.origin_x;
        let dy = sy - self.origin_y;
        let col_edge = self.inv_xx * dx + self.inv_xy * dy;
        let row_edge = self.inv_yx * dx + self.inv_yy * dy;
        let max_c = src_cols as f64;
        let max_r = src_rows as f64;
        if col_edge < -EPS || col_edge > max_c + EPS || row_edge < -EPS || row_edge > max_r + EPS {
            return None;
        }
        let u = col_edge.clamp(0.0, max_c) - 0.5;
        let v = row_edge.clamp(0.0, max_r) - 0.5;
        Some((u, v))
    }
}

/// Precomputed source coordinate sampler (either geographic extent fast-path or projected/affine).
#[derive(Debug, Clone, Copy)]
enum SourceMapper {
    GeographicExtent(GeoRasterExtent),
    GeographicAffine(AffineInverse),
    ProjectedAffine {
        crs: InputCrs,
        inv: AffineInverse,
        /// Optional conservative WGS84 bounding box `(lon_min, lon_max, lat_min, lat_max)`
        /// for O(1) rejection of out-of-footprint scanline pixels.
        wgs84_bbox: Option<(f64, f64, f64, f64)>,
    },
}

impl SourceMapper {
    fn new(
        extent: GeoRasterExtent,
        source_crs: InputCrs,
        affine: Option<[f64; 6]>,
        src_rows: usize,
        src_cols: usize,
    ) -> Option<Self> {
        if !source_crs.is_valid() || src_rows == 0 || src_cols == 0 {
            return None;
        }
        let compute_bbox = || -> Option<(f64, f64, f64, f64)> {
            // Geostationary full-disk / limb scans may have off-Earth corners, so skip
            // the heuristic edge-sampled bbox filter and evaluate the exact O(1) projection.
            if matches!(source_crs, InputCrs::Geostationary { .. }) {
                return None;
            }
            let b = source_raster_wgs84_bounds(src_rows, src_cols, extent, source_crs, affine)?;
            // Skip bbox optimization if near poles or crossing antimeridian
            if b.lat_min < -84.0 || b.lat_max > 84.0 || (b.lon_max - b.lon_min) > 170.0 {
                return None;
            }
            Some((
                b.lon_min - 2.0,
                b.lon_max + 2.0,
                (b.lat_min - 2.0).max(-90.0),
                (b.lat_max + 2.0).min(90.0),
            ))
        };
        match (source_crs, affine) {
            (InputCrs::Geographic, None) => {
                extent.is_valid().then_some(Self::GeographicExtent(extent))
            }
            (InputCrs::Geographic, Some(gt)) => {
                AffineInverse::from_gdal(gt, true, src_cols).map(Self::GeographicAffine)
            }
            (crs, Some(gt)) => {
                AffineInverse::from_gdal(gt, false, src_cols).map(|inv| Self::ProjectedAffine {
                    crs,
                    inv,
                    wgs84_bbox: compute_bbox(),
                })
            }
            (crs, None) => AffineInverse::from_extent(extent, src_rows, src_cols).map(|inv| {
                Self::ProjectedAffine {
                    crs,
                    inv,
                    wgs84_bbox: compute_bbox(),
                }
            }),
        }
    }

    #[inline]
    fn lonlat_to_uv(
        &self,
        lon: f64,
        lat: f64,
        src_rows: usize,
        src_cols: usize,
    ) -> Option<(f64, f64, bool)> {
        match *self {
            Self::GeographicExtent(ext) => {
                lonlat_to_fractional_rc(lon, lat, ext, src_rows, src_cols)
            }
            Self::GeographicAffine(inv) => {
                if let Some((u, v)) = inv.xy_to_uv(lon, lat, src_rows, src_cols) {
                    return Some((u, v, inv.wrap_x));
                }
                if let Some((u, v)) = inv.xy_to_uv(lon + 360.0, lat, src_rows, src_cols) {
                    return Some((u, v, inv.wrap_x));
                }
                if let Some((u, v)) = inv.xy_to_uv(lon - 360.0, lat, src_rows, src_cols) {
                    return Some((u, v, inv.wrap_x));
                }
                None
            }
            Self::ProjectedAffine {
                crs,
                inv,
                wgs84_bbox,
            } => {
                if let Some((lon_lo, lon_hi, lat_lo, lat_hi)) = wgs84_bbox {
                    if lat < lat_lo || lat > lat_hi {
                        return None;
                    }
                    if lon < lon_lo || lon > lon_hi {
                        let lon_p = lon + 360.0;
                        let lon_m = lon - 360.0;
                        if (lon_p < lon_lo || lon_p > lon_hi) && (lon_m < lon_lo || lon_m > lon_hi)
                        {
                            return None;
                        }
                    }
                }
                let (sx, sy) = crs.forward(lon, lat)?;
                let (u, v) = inv.xy_to_uv(sx, sy, src_rows, src_cols).or_else(|| {
                    if matches!(crs, InputCrs::WebMercator) {
                        inv.xy_to_uv(sx + WEB_MERCATOR_WORLD_WIDTH, sy, src_rows, src_cols)
                            .or_else(|| {
                                inv.xy_to_uv(sx - WEB_MERCATOR_WORLD_WIDTH, sy, src_rows, src_cols)
                            })
                    } else if matches!(crs, InputCrs::RotatedPole { .. }) {
                        inv.xy_to_uv(sx + 360.0, sy, src_rows, src_cols)
                            .or_else(|| inv.xy_to_uv(sx - 360.0, sy, src_rows, src_cols))
                    } else {
                        None
                    }
                })?;
                Some((u, v, false))
            }
        }
    }
}

/// Compute the approximate WGS84 `(lon_min, lon_max, lat_min, lat_max)` bounding box of a
/// source raster defined by `(src_rows, src_cols)`, `extent`, `source_crs`, and optional
/// 6-element GDAL `affine`.
pub fn source_raster_wgs84_bounds(
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    source_crs: InputCrs,
    affine: Option<[f64; 6]>,
) -> Option<GeoRasterExtent> {
    if src_rows == 0 || src_cols == 0 || !source_crs.is_valid() {
        return None;
    }
    if source_crs.is_geographic() && affine.is_none() {
        return extent.is_valid().then_some(GeoRasterExtent::new(
            extent.lon_min.min(extent.lon_max),
            extent.lon_min.max(extent.lon_max),
            extent.lat_min.min(extent.lat_max),
            extent.lat_min.max(extent.lat_max),
        ));
    }

    let gt = if let Some(a) = affine {
        if a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        a
    } else {
        if !extent.is_valid() {
            return None;
        }
        [
            extent.lon_min,
            (extent.lon_max - extent.lon_min) / (src_cols as f64),
            0.0,
            extent.lat_max,
            0.0,
            (extent.lat_min - extent.lat_max) / (src_rows as f64),
        ]
    };

    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;

    let steps = 16usize;
    let mut sample_pt = |c_frac: f64, r_frac: f64| {
        let col = c_frac * (src_cols as f64);
        let row = r_frac * (src_rows as f64);
        let sx = gt[0] + col * gt[1] + row * gt[2];
        let sy = gt[3] + col * gt[4] + row * gt[5];
        if let Some((lon, lat)) = source_crs.inverse(sx, sy) {
            if lon.is_finite() && lat.is_finite() {
                lon_min = lon_min.min(lon);
                lon_max = lon_max.max(lon);
                lat_min = lat_min.min(lat);
                lat_max = lat_max.max(lat);
            }
        }
    };

    for i in 0..=steps {
        let t = (i as f64) / (steps as f64);
        sample_pt(t, 0.0);
        sample_pt(t, 1.0);
        sample_pt(0.0, t);
        sample_pt(1.0, t);
    }
    // Include interior grid points so polar caps covering the pole get lat = ±90
    for r in 1..4 {
        for c in 1..4 {
            sample_pt((c as f64) / 4.0, (r as f64) / 4.0);
        }
    }

    // Analytically test North and South Poles via inverse affine so pole-containing rasters
    // (e.g. rotated/skewed EPSG:3413 or EPSG:3031) never truncate the polar cap on ordinary axes.
    if let Some(inv) = AffineInverse::from_gdal(gt, source_crs.is_geographic(), src_cols) {
        for pole_lat in [90.0_f64, -90.0_f64] {
            if let Some((px, py)) = source_crs.forward(0.0, pole_lat) {
                if inv.xy_to_uv(px, py, src_rows, src_cols).is_some() {
                    lon_min = -180.0;
                    lon_max = 180.0;
                    if pole_lat > 0.0 {
                        lat_max = 90.0;
                    } else {
                        lat_min = -90.0;
                    }
                }
            }
        }
    }

    let bounds = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
    bounds.is_valid().then_some(bounds)
}

/// Reproject a 2D scalar raster in any built-in [`InputCrs`] with an optional 6-element
/// GDAL/GeoTIFF affine geotransform `[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`
/// directly onto any of the 51 built-in [`GeoProjection`]s in a single pass.
///
/// Single-pass inverse-projection scanline mapping:
/// `(out_x, out_y) -> inverse_output_proj -> (lon, lat) -> source_crs.forward -> (src_x, src_y) -> inverse_affine -> (col, row)`.
#[allow(clippy::too_many_arguments)]
pub fn reproject_scalar_raster_crs(
    src: &[f64],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    source_crs: InputCrs,
    affine: Option<[f64; 6]>,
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

    let Some(mapper) = SourceMapper::new(extent, source_crs, affine, src_rows, src_cols) else {
        return ReprojectedRaster {
            width: out_cols,
            height: out_rows,
            values,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    };

    if src_rows == 0
        || src_cols == 0
        || out_rows == 0
        || out_cols == 0
        || src.len() != src_rows.saturating_mul(src_cols)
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
            let Some((u, v, wrap_x)) = mapper.lonlat_to_uv(lon, lat, src_rows, src_cols) else {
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
    reproject_scalar_raster_crs(
        src,
        src_rows,
        src_cols,
        extent,
        InputCrs::Geographic,
        None,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        center_lon,
        boundinglat,
        interp,
        nodata,
    )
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

/// Reproject a straight RGBA8 raster in any built-in [`InputCrs`] with an optional 6-element
/// GDAL/GeoTIFF affine geotransform directly onto any of the 51 built-in [`GeoProjection`]s.
#[allow(clippy::too_many_arguments)]
pub fn reproject_rgba_raster_crs(
    src_rgba: &[u8],
    src_rows: usize,
    src_cols: usize,
    extent: GeoRasterExtent,
    source_crs: InputCrs,
    affine: Option<[f64; 6]>,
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

    let Some(mapper) = SourceMapper::new(extent, source_crs, affine, src_rows, src_cols) else {
        return ReprojectedRgbaRaster {
            width: out_cols,
            height: out_rows,
            rgba,
            valid_mask,
            x_bounds: (x_min, x_max),
            y_bounds: (y_min, y_max),
        };
    };

    let expected_src = src_rows.saturating_mul(src_cols).saturating_mul(4);
    if src_rows == 0
        || src_cols == 0
        || out_rows == 0
        || out_cols == 0
        || src_rgba.len() != expected_src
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
            let Some((u, v, wrap_x)) = mapper.lonlat_to_uv(lon, lat, src_rows, src_cols) else {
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
    reproject_rgba_raster_crs(
        src_rgba,
        src_rows,
        src_cols,
        extent,
        InputCrs::Geographic,
        None,
        proj,
        out_cols,
        out_rows,
        target_lonlim,
        target_latlim,
        center_lon,
        boundinglat,
        interp,
    )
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

    #[test]
    fn utm31n_projected_raster_reprojects_accurately_onto_multiple_projections() {
        // Build a synthetic 64x64 UTM 31N raster over Western Europe (600 km x 600 km)
        // Easting [200_000, 800_000], Northing [5_100_000, 5_700_000]
        // Value = lat_deg + 0.1 * lon_deg at every pixel center so we can verify exact spatial alignment!
        let crs = InputCrs::from_epsg(32631).unwrap();
        let rows = 64usize;
        let cols = 64usize;
        let x0 = 200_000.0;
        let x1 = 800_000.0;
        let y0 = 5_100_000.0;
        let y1 = 5_700_000.0;
        let ext = GeoRasterExtent::new(x0, x1, y0, y1);
        let mut src = vec![0.0; rows * cols];
        for r in 0..rows {
            let ny = y1 - ((r as f64 + 0.5) / rows as f64) * (y1 - y0);
            for c in 0..cols {
                let ex = x0 + ((c as f64 + 0.5) / cols as f64) * (x1 - x0);
                let (lon, lat) = crs.inverse(ex, ny).unwrap();
                src[r * cols + c] = lat + 0.1 * lon;
            }
        }

        for proj in [
            GeoProjection::PlateCarree,
            GeoProjection::Robinson,
            GeoProjection::Orthographic {
                center_lon: 3.0,
                center_lat: 48.8,
            },
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        ] {
            let (lonlim, latlim, out_w, out_h) = match proj {
                GeoProjection::PlateCarree => (Some((-4.0, 10.0)), Some((44.0, 54.0)), 160, 100),
                GeoProjection::Robinson => (None, None, 320, 160),
                _ => (None, None, 160, 160),
            };
            let res = reproject_scalar_raster_crs(
                &src,
                rows,
                cols,
                ext,
                crs,
                None,
                &proj,
                out_w,
                out_h,
                lonlim,
                latlim,
                0.0,
                None,
                RasterInterp::Bilinear,
                None,
            );
            let valid_count = res.valid_mask.iter().filter(|&&m| m).count();
            assert!(
                valid_count > 10,
                "UTM 31N raster must produce valid pixels on {proj:?}, got {valid_count}"
            );
            // Outside footprint (top-left corner far outside Europe) must be transparent/NaN
            assert!(!res.valid_mask[0] && res.values[0].is_nan());

            // Verify every valid interior pixel matches true `lat + 0.1 * lon`
            let (xb0, xb1) = res.x_bounds;
            let (yb0, yb1) = res.y_bounds;
            let dx = (xb1 - xb0) / res.width as f64;
            let dy = (yb1 - yb0) / res.height as f64;
            let mut max_err = 0.0_f64;
            for py in 1..(res.height - 1) {
                let y = yb1 - (py as f64 + 0.5) * dy;
                for px in 1..(res.width - 1) {
                    let idx = py * res.width + px;
                    if !res.valid_mask[idx] {
                        continue;
                    }
                    // Check strictly interior pixels (all 4 cardinal neighbors valid)
                    if !(res.valid_mask[idx - 1]
                        && res.valid_mask[idx + 1]
                        && res.valid_mask[idx - res.width]
                        && res.valid_mask[idx + res.width])
                    {
                        continue;
                    }
                    let x = xb0 + (px as f64 + 0.5) * dx;
                    let (lon, lat) = inverse_project_lonlat_shifted(x, y, proj, 0.0).unwrap();
                    let expected = lat + 0.1 * lon;
                    max_err = max_err.max((res.values[idx] - expected).abs());
                }
            }
            assert!(
                max_err < 0.01,
                "UTM 31N interior alignment error too large on {proj:?}: max_err={max_err:.5}"
            );
        }
    }

    #[test]
    fn webmercator_and_polar_stereographic_rasters_align_exactly() {
        // 1. Web Mercator EPSG:3857 tile over New York
        let crs_3857 = InputCrs::WebMercator;
        let (x_min, y_min) = crs_3857.forward(-78.0, 38.0).unwrap();
        let (x_max, y_max) = crs_3857.forward(-70.0, 44.0).unwrap();
        let rows = 32;
        let cols = 32;
        let mut src = vec![0.0; rows * cols];
        for r in 0..rows {
            let y = y_max - ((r as f64 + 0.5) / rows as f64) * (y_max - y_min);
            for c in 0..cols {
                let x = x_min + ((c as f64 + 0.5) / cols as f64) * (x_max - x_min);
                let (lon, lat) = crs_3857.inverse(x, y).unwrap();
                src[r * cols + c] = 2.0 * lat - lon;
            }
        }
        let res = reproject_scalar_raster_crs(
            &src,
            rows,
            cols,
            GeoRasterExtent::new(x_min, x_max, y_min, y_max),
            crs_3857,
            None,
            &GeoProjection::PlateCarree,
            80,
            60,
            Some((-80.0, -68.0)),
            Some((36.0, 46.0)),
            0.0,
            None,
            RasterInterp::Bilinear,
            None,
        );
        let mid_idx = 30 * 80 + 40; // ~(-74, 41)
        assert!(res.valid_mask[mid_idx]);
        assert!((res.values[mid_idx] - (2.0 * 41.0 - (-74.0))).abs() < 0.3);
        assert!(!res.valid_mask[0]); // (-80, 46) outside tile

        // 2. EPSG:3413 North Polar Stereographic over Greenland -> NorthPolarStereo
        let crs_3413 = InputCrs::EPSG_3413;
        let ext_3413 = GeoRasterExtent::new(-500_000.0, 500_000.0, -2_500_000.0, -1_500_000.0);
        let mut src_gl = vec![0.0; rows * cols];
        for r in 0..rows {
            let y = ext_3413.lat_max - ((r as f64 + 0.5) / rows as f64) * 1_000_000.0;
            for c in 0..cols {
                let x = ext_3413.lon_min + ((c as f64 + 0.5) / cols as f64) * 1_000_000.0;
                let (_lon, lat) = crs_3413.inverse(x, y).unwrap();
                src_gl[r * cols + c] = lat;
            }
        }
        let res_gl = reproject_scalar_raster_crs(
            &src_gl,
            rows,
            cols,
            ext_3413,
            crs_3413,
            None,
            &GeoProjection::NorthPolarStereo { center_lon: -45.0 },
            128,
            128,
            None,
            None,
            -45.0,
            Some(60.0),
            RasterInterp::Bilinear,
            None,
        );
        let valid_gl = res_gl.valid_mask.iter().filter(|&&m| m).count();
        assert!(
            valid_gl > 200,
            "expected >200 Greenland pixels, got {valid_gl}"
        );
        assert!(!res_gl.valid_mask[0]);
        let (xb0, xb1) = res_gl.x_bounds;
        let (yb0, yb1) = res_gl.y_bounds;
        let dx_gl = (xb1 - xb0) / 128.0;
        let dy_gl = (yb1 - yb0) / 128.0;
        let mut gl_max_err = 0.0_f64;
        for py in 1..127 {
            let y = yb1 - (py as f64 + 0.5) * dy_gl;
            for px in 1..127 {
                let idx = py * 128 + px;
                if res_gl.valid_mask[idx]
                    && res_gl.valid_mask[idx - 1]
                    && res_gl.valid_mask[idx + 1]
                    && res_gl.valid_mask[idx - 128]
                    && res_gl.valid_mask[idx + 128]
                {
                    let x = xb0 + (px as f64 + 0.5) * dx_gl;
                    let (_lon, lat) = inverse_project_lonlat_shifted(
                        x,
                        y,
                        GeoProjection::NorthPolarStereo { center_lon: -45.0 },
                        -45.0,
                    )
                    .unwrap();
                    gl_max_err = gl_max_err.max((res_gl.values[idx] - lat).abs());
                }
            }
        }
        assert!(
            gl_max_err < 0.05,
            "EPSG:3413 Greenland lat alignment error {gl_max_err}"
        );

        // 3. EPSG:3031 Antarctic Polar Stereographic -> SouthPolarStereo
        let crs_3031 = InputCrs::EPSG_3031;
        let ext_3031 = GeoRasterExtent::new(-1_000_000.0, 1_000_000.0, -1_000_000.0, 1_000_000.0);
        let src_ant = vec![-85.0; rows * cols];
        let res_ant = reproject_scalar_raster_crs(
            &src_ant,
            rows,
            cols,
            ext_3031,
            crs_3031,
            None,
            &GeoProjection::SouthPolarStereo { center_lon: 0.0 },
            64,
            64,
            None,
            None,
            0.0,
            Some(-60.0),
            RasterInterp::Bilinear,
            None,
        );
        // Center pixel is the South Pole (inside [-1e6, 1e6]^2)
        let mid_ant = 32 * 64 + 32;
        assert!(res_ant.valid_mask[mid_ant]);
        assert!((res_ant.values[mid_ant] - (-85.0)).abs() < 1e-9);
        assert!(!res_ant.valid_mask[0]);
    }

    #[test]
    fn rotated_affine_geotiff_warps_exact_rotated_footprint() {
        // 30-degree rotated geographic raster centered around (lon=10, lat=45)
        let rows = 40usize;
        let cols = 40usize;
        let theta = 30.0_f64.to_radians();
        let px = 0.2;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        // GDAL affine: x = ox + col*(px*cos) + row*(px*sin), y = oy + col*(px*sin) - row*(px*cos)
        let affine = [
            10.0 - 20.0 * (px * cos_t + px * sin_t),
            px * cos_t,
            px * sin_t,
            45.0 - 20.0 * (px * sin_t - px * cos_t),
            px * sin_t,
            -px * cos_t,
        ];
        let mut src = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let col = c as f64 + 0.5;
                let row = r as f64 + 0.5;
                let lon = affine[0] + col * affine[1] + row * affine[2];
                let lat = affine[3] + col * affine[4] + row * affine[5];
                src[r * cols + c] = lon + 2.0 * lat;
            }
        }

        let res = reproject_scalar_raster_crs(
            &src,
            rows,
            cols,
            GeoRasterExtent::global(),
            InputCrs::Geographic,
            Some(affine),
            &GeoProjection::PlateCarree,
            100,
            100,
            Some((0.0, 20.0)),
            Some((35.0, 55.0)),
            0.0,
            None,
            RasterInterp::Bilinear,
            None,
        );

        let valid_count = res.valid_mask.iter().filter(|&&m| m).count();
        // Footprint is an 8x8 deg rotated square inside a 20x20 deg box (~16% of 10000 = ~1600 pixels)
        assert!(
            (1300..=1900).contains(&valid_count),
            "expected ~1600 valid pixels inside rotated footprint, got {valid_count}"
        );
        // All 4 corners of the 20x20 deg box are strictly outside the rotated square
        assert!(!res.valid_mask[0]);
        assert!(!res.valid_mask[99]);
        assert!(!res.valid_mask[99 * 100]);
        assert!(!res.valid_mask[99 * 100 + 99]);

        // Verify strictly interior pixels match linear field `lon + 2 * lat` to machine precision!
        let (xb0, xb1) = res.x_bounds;
        let (yb0, yb1) = res.y_bounds;
        let dx = (xb1 - xb0) / 100.0;
        let dy = (yb1 - yb0) / 100.0;
        let mut interior_max_err = 0.0_f64;
        let mut interior_count = 0usize;
        for py in 1..99 {
            let lat = yb1 - (py as f64 + 0.5) * dy;
            for px_i in 1..99 {
                let idx = py * 100 + px_i;
                if res.valid_mask[idx]
                    && res.valid_mask[idx - 1]
                    && res.valid_mask[idx + 1]
                    && res.valid_mask[idx - 100]
                    && res.valid_mask[idx + 100]
                {
                    let lon = xb0 + (px_i as f64 + 0.5) * dx;
                    interior_max_err =
                        interior_max_err.max((res.values[idx] - (lon + 2.0 * lat)).abs());
                    interior_count += 1;
                }
            }
        }
        assert!(interior_count > 1000);
        assert!(
            interior_max_err < 1e-9,
            "rotated affine interior bilinear alignment error too large: {interior_max_err:.3e}"
        );
    }

    #[test]
    fn webmercator_dateline_raster_fills_both_sides_of_antimeridian() {
        // Exact Astra Blocker #5 repro: 20x20 EPSG:3857 over (170K, 190K, -10K, 10K)
        // projected to global PlateCarree 360x720 nearest at center_lon=0 and center_lon=180.
        let k = WGS84_A * std::f64::consts::PI / 180.0;
        let extent = GeoRasterExtent::new(170.0 * k, 190.0 * k, -10.0 * k, 10.0 * k);
        let src_scalar = vec![7.5_f64; 20 * 20];
        let mut src_rgba = vec![0u8; 20 * 20 * 4];
        for px in src_rgba.chunks_exact_mut(4) {
            px.copy_from_slice(&[10, 200, 30, 255]);
        }

        for center_lon in [0.0_f64, 180.0_f64] {
            let res_s = reproject_scalar_raster_crs(
                &src_scalar,
                20,
                20,
                extent,
                InputCrs::WebMercator,
                None,
                &GeoProjection::PlateCarree,
                720,
                360,
                None,
                None,
                center_lon,
                None,
                RasterInterp::Nearest,
                None,
            );
            let valid_s = res_s.valid_mask.iter().filter(|&&m| m).count();
            assert_eq!(
                valid_s, 1600,
                "WebMercator dateline scalar at center_lon={center_lon} must fill all 1600 pixels, got {valid_s}"
            );

            let res_r = reproject_rgba_raster_crs(
                &src_rgba,
                20,
                20,
                extent,
                InputCrs::WebMercator,
                None,
                &GeoProjection::PlateCarree,
                720,
                360,
                None,
                None,
                center_lon,
                None,
                RasterInterp::Nearest,
            );
            let valid_r = res_r.valid_mask.iter().filter(|&&m| m).count();
            assert_eq!(
                valid_r, 1600,
                "WebMercator dateline RGBA at center_lon={center_lon} must fill all 1600 pixels, got {valid_r}"
            );
        }
    }

    #[test]
    fn pole_containing_epsg3413_affine_bounds_include_full_polar_cap() {
        // Exact Astra Blocker #6 repro: 20x20 EPSG:3413 with GDAL affine covering North Pole at (col 4.246, row 6.686)
        let affine = [
            -2_300_000.0,
            400_000.0,
            90_000.0,
            1_800_000.0,
            80_000.0,
            -320_000.0,
        ];
        let bounds = source_raster_wgs84_bounds(
            20,
            20,
            GeoRasterExtent::global(),
            InputCrs::EPSG_3413,
            Some(affine),
        )
        .expect("EPSG:3413 bounds");
        assert_eq!(
            bounds.lat_max, 90.0,
            "North Pole must be included in lat_max"
        );
        assert_eq!(
            bounds.lon_min, -180.0,
            "Pole-containing raster must span full longitude"
        );
        assert_eq!(
            bounds.lon_max, 180.0,
            "Pole-containing raster must span full longitude"
        );
    }
}
