use crate::crs::WGS84_A;
use crate::projections::{
    GeoProjection, inverse_project_lonlat_shifted, project_lonlat_shifted, projection_bounds,
};
use serde::{Deserialize, Serialize};

/// Full equatorial circumference in spherical Web Mercator (`2 * pi * WGS84_A` meters).
pub(super) const WEB_MERCATOR_WORLD_WIDTH: f64 = 2.0 * std::f64::consts::PI * WGS84_A;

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
pub(super) fn is_nodata(val: f64, nodata: Option<f64>) -> bool {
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
pub(super) fn wrap_lon_into_range(lon: f64, lon_lo: f64, lon_hi: f64) -> Option<f64> {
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
pub(super) fn lonlat_to_fractional_rc(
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
pub(super) fn sample_scalar(
    src: &[f64],
    dims: (usize, usize),
    uv: (f64, f64),
    wrap_x: bool,
    interp: RasterInterp,
    nodata: Option<f64>,
) -> Option<f64> {
    let (src_rows, src_cols) = dims;
    let (u, v) = uv;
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
pub(super) fn sample_rgba(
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
pub(super) fn roundtrip_tol(proj: GeoProjection) -> f64 {
    let (gx0, gx1, gy0, gy1) = projection_bounds(proj);
    let diag = (gx1 - gx0).hypot(gy1 - gy0);
    (diag * 1e-3).max(1e-6)
}

#[inline]
pub(super) fn inverse_and_verify(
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
pub(super) fn within_target_domain(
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
            | GeoProjection::NorthPolarGnomonic { .. }
                if lat < blat - EPS =>
            {
                return false;
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. }
                if lat > blat + EPS =>
            {
                return false;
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
pub(super) struct AffineInverse {
    origin_x: f64,
    origin_y: f64,
    inv_xx: f64,
    inv_xy: f64,
    inv_yx: f64,
    inv_yy: f64,
    pub(super) wrap_x: bool,
}

impl AffineInverse {
    pub(super) fn from_gdal(gt: [f64; 6], geographic: bool, src_cols: usize) -> Option<Self> {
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

    pub(super) fn from_extent(
        extent: GeoRasterExtent,
        src_rows: usize,
        src_cols: usize,
    ) -> Option<Self> {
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
    pub(super) fn xy_to_uv(
        &self,
        sx: f64,
        sy: f64,
        src_rows: usize,
        src_cols: usize,
    ) -> Option<(f64, f64)> {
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
