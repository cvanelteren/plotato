//! Pure-Rust HEALPix spherical pixelization (Górski et al. 2005).
//!
//! Provides exact RING and NESTED indexing (`ang2pix`, `pix2ang`, `ring2nest`, `nest2ring`),
//! exact spherical pixel boundary polygon extraction (`pix_boundaries`, `healpix_cell_polygons`),
//! and fast O(1)-per-pixel direct inverse-projection rasterization (`rasterize_healpix_map`)
//! across all 51 Plotato map projections with zero external C/C++ dependencies.

use crate::projections::{
    GeoProjection, inverse_project_lonlat_shifted, project_lonlat_shifted, projection_bounds,
    projection_extent_bounds,
};
use crate::raster::ReprojectedRaster;
use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};

/// Maximum supported `Nside` (`2^13 = 8192`, `Npix = 805,306,368`), keeping all intermediate
/// signed/unsigned arithmetic strictly overflow-free on 64-bit platforms.
pub const MAX_HEALPIX_NSIDE: u32 = 1 << 13;

/// Base-pixel ring offset `jrll` for the 12 HEALPix base faces (Górski et al. 2005).
const JRLL: [i64; 12] = [2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4];
/// Base-pixel longitude offset `jpll` for the 12 HEALPix base faces (Górski et al. 2005).
const JPLL: [i64; 12] = [1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7];

/// `sqrt(6)` for cancellation-free polar cap computations.
const SQRT_6: f64 = 2.449_489_742_783_178;

/// HEALPix pixel ordering scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HealpixOrder {
    /// Iso-latitude ring ordering from North Pole to South Pole (default).
    #[default]
    Ring,
    /// Hierarchical quadtree / Morton Z-order inside each of the 12 base faces.
    Nested,
}

impl HealpixOrder {
    /// Parse a HEALPix ordering string (`"ring"`, `"nested"`, `"nest"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ring" => Some(Self::Ring),
            "nested" | "nest" => Some(Self::Nested),
            _ => None,
        }
    }
}

/// Returns `true` when `nside` is a valid HEALPix resolution parameter (power of two,
/// `1 <= nside <= MAX_HEALPIX_NSIDE`).
#[inline]
pub const fn nside_is_valid(nside: u32) -> bool {
    nside >= 1 && nside <= MAX_HEALPIX_NSIDE && nside.is_power_of_two()
}

/// Returns the total number of spherical pixels `Npix = 12 * nside^2`.
#[inline]
pub const fn nside_to_npix(nside: u32) -> u64 {
    let n = nside as u64;
    12 * n * n
}

/// Infer `nside` from a map buffer length `npix = 12 * nside^2`, returning `None` if `npix`
/// is not a valid HEALPix pixel count.
#[inline]
pub fn npix_to_nside(npix: usize) -> Option<u32> {
    if npix == 0 || !npix.is_multiple_of(12) {
        return None;
    }
    let face_pix = (npix / 12) as u64;
    let nside = (face_pix as f64).sqrt().round() as u64;
    if nside * nside != face_pix || nside > MAX_HEALPIX_NSIDE as u64 {
        return None;
    }
    let n = nside as u32;
    nside_is_valid(n).then_some(n)
}

#[inline]
fn normalize_lon_180(lon_deg: f64) -> f64 {
    let mut d = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if d == -180.0 && lon_deg > 0.0 {
        d = 180.0;
    }
    d
}

/// Interleave the lower 16 bits of `x` (even bits) and `y` (odd bits) into a 32-bit Morton index.
#[inline]
fn xy_to_morton(x: u32, y: u32) -> u64 {
    #[inline]
    fn spread(mut v: u64) -> u64 {
        v &= 0x0000_ffff;
        v = (v | (v << 8)) & 0x00ff_00ff;
        v = (v | (v << 4)) & 0x0f0f_0f0f;
        v = (v | (v << 2)) & 0x3333_3333;
        v = (v | (v << 1)) & 0x5555_5555;
        v
    }
    spread(x as u64) | (spread(y as u64) << 1)
}

/// De-interleave a 32-bit Morton index into `(x, y)` (each in `0..nside`).
#[inline]
fn morton_to_xy(m: u64) -> (u32, u32) {
    #[inline]
    fn compact(mut v: u64) -> u32 {
        v &= 0x5555_5555;
        v = (v | (v >> 1)) & 0x3333_3333;
        v = (v | (v >> 2)) & 0x0f0f_0f0f;
        v = (v | (v >> 4)) & 0x00ff_00ff;
        v = (v | (v >> 8)) & 0x0000_ffff;
        v as u32
    }
    (compact(m), compact(m >> 1))
}

/// Decompose a NESTED pixel index into `(face, ix, iy)` where `face in 0..12` and
/// `ix, iy in 0..nside`.
#[inline]
fn nest_to_face_xy(nside: u32, ipix: u64) -> Option<(usize, u32, u32)> {
    if !nside_is_valid(nside) {
        return None;
    }
    let npix = nside_to_npix(nside);
    if ipix >= npix {
        return None;
    }
    let npface = (nside as u64) * (nside as u64);
    let face = (ipix / npface) as usize;
    let rem = ipix % npface;
    let (ix, iy) = morton_to_xy(rem);
    Some((face, ix, iy))
}

/// Compose `(face, ix, iy)` into a NESTED pixel index.
#[inline]
fn face_xy_to_nest(nside: u32, face: usize, ix: u32, iy: u32) -> u64 {
    let npface = (nside as u64) * (nside as u64);
    (face as u64) * npface + xy_to_morton(ix, iy)
}

/// Decompose a RING pixel index into `(face, ix, iy)`.
#[inline]
fn ring_to_face_xy(nside: u32, ipix: u64) -> Option<(usize, u32, u32)> {
    if !nside_is_valid(nside) {
        return None;
    }
    let n = nside as i64;
    let npix = nside_to_npix(nside);
    if ipix >= npix {
        return None;
    }
    let ncap = 2 * (nside as u64) * (nside as u64 - 1);

    if ipix < ncap {
        // North polar cap: rings 1..nside
        let mut ir = (0.5 * (1.0 + (1.0 + 2.0 * (ipix as f64)).sqrt())).floor() as u64;
        if ir == 0 {
            ir = 1;
        }
        while 2 * ir * (ir - 1) > ipix {
            ir -= 1;
        }
        while 2 * ir * (ir + 1) <= ipix {
            ir += 1;
        }
        let j_zero = ipix - 2 * ir * (ir - 1); // 0..4*ir
        let face = (j_zero / ir) as usize;
        let jp_local = (j_zero % ir) as i64 + 1; // 1..=ir
        let ix = (n - ir as i64 + jp_local - 1) as u32;
        let iy = (n - jp_local) as u32;
        Some((face, ix, iy))
    } else if ipix < npix - ncap {
        // Equatorial belt: rings nside..=3*nside
        let ip = ipix - ncap;
        let nl4 = 4 * (nside as u64);
        let i_eq = (ip / nl4) as i64; // 0..=2*nside
        let j_zero = (ip % nl4) as i64; // 0..4*nside
        let kshift = i_eq & 1;

        let s_lon = 2 * j_zero + 1 - kshift;
        let v_plus = s_lon + i_eq;
        let v_minus = s_lon - i_eq;
        let step = 2 * n;

        let f_p = v_plus.div_euclid(step);
        let r_p = v_plus.rem_euclid(step);
        let f_m = v_minus.div_euclid(step);
        let r_m = v_minus.rem_euclid(step);

        let iy = (n - 1 - r_p / 2) as u32;
        let ix = (r_m / 2) as u32;
        let face = match f_p - f_m {
            0 => f_m.rem_euclid(4) as usize,
            1 => (4 + f_p.rem_euclid(4)) as usize,
            _ => (8 + (f_p - 1).rem_euclid(4)) as usize,
        };
        Some((face, ix, iy))
    } else {
        // South polar cap: mirror of North polar cap
        let ip_s = npix - 1 - ipix;
        let mut ir = (0.5 * (1.0 + (1.0 + 2.0 * (ip_s as f64)).sqrt())).floor() as u64;
        if ir == 0 {
            ir = 1;
        }
        while 2 * ir * (ir - 1) > ip_s {
            ir -= 1;
        }
        while 2 * ir * (ir + 1) <= ip_s {
            ir += 1;
        }
        let j_zero = 4 * ir - 1 - (ip_s - 2 * ir * (ir - 1)); // 0..4*ir
        let face = 8 + (j_zero / ir) as usize;
        let jp_local = (j_zero % ir) as i64 + 1; // 1..=ir
        let ix = (jp_local - 1) as u32;
        let iy = (ir as i64 - jp_local) as u32;
        Some((face, ix, iy))
    }
}

/// Convert a NESTED pixel index to the equivalent RING pixel index.
pub fn nest2ring(nside: u32, ipix_nest: u64) -> Option<u64> {
    let (face, ix, iy) = nest_to_face_xy(nside, ipix_nest)?;
    let n = nside as i64;
    let npix = nside_to_npix(nside) as i64;
    let ncap = 2 * n * (n - 1);

    let jr = JRLL[face] * n - (ix as i64) - (iy as i64) - 1;
    let (nr, kshift, n_before) = if jr < n {
        let nr = jr;
        (nr, 0, 2 * nr * (nr - 1))
    } else if jr > 3 * n {
        let nr = 4 * n - jr;
        (nr, 0, npix - 2 * nr * (nr + 1))
    } else {
        let nr = n;
        let kshift = (jr - n) & 1;
        (nr, kshift, ncap + (jr - n) * 4 * n)
    };

    let nl4 = 4 * nr;
    let jp_num = JPLL[face] * nr + (ix as i64) - (iy as i64) + 1 + kshift;
    let jp = (jp_num.div_euclid(2) - 1).rem_euclid(nl4);
    Some((n_before + jp) as u64)
}

/// Convert a RING pixel index to the equivalent NESTED pixel index.
pub fn ring2nest(nside: u32, ipix_ring: u64) -> Option<u64> {
    let (face, ix, iy) = ring_to_face_xy(nside, ipix_ring)?;
    Some(face_xy_to_nest(nside, face, ix, iy))
}

/// Map normalized continuous face coordinates `(u, v) in [0, 1] x [0, 1]` on base face
/// `face in 0..12` to geographic `(lon_deg, lat_deg)` with `lon_deg in [-180, 180]`.
#[inline]
fn face_uv_to_lonlat(face: usize, u: f64, v: f64) -> (f64, f64) {
    let jr_f = (JRLL[face] as f64) - u - v;
    let (z, phi) = if jr_f < 1.0 {
        let nr_f = jr_f.max(0.0);
        let z = (1.0 - nr_f * nr_f / 3.0).clamp(-1.0, 1.0);
        let phi = if nr_f <= 1e-14 {
            (JPLL[face] as f64) * FRAC_PI_4
        } else {
            (FRAC_PI_4 / nr_f) * ((JPLL[face] as f64) * nr_f + u - v)
        };
        (z, phi)
    } else if jr_f > 3.0 {
        let nr_f = (4.0 - jr_f).max(0.0);
        let z = (-1.0 + nr_f * nr_f / 3.0).clamp(-1.0, 1.0);
        let phi = if nr_f <= 1e-14 {
            (JPLL[face] as f64) * FRAC_PI_4
        } else {
            (FRAC_PI_4 / nr_f) * ((JPLL[face] as f64) * nr_f + u - v)
        };
        (z, phi)
    } else {
        let z = ((2.0 - jr_f) * (2.0 / 3.0)).clamp(-1.0, 1.0);
        let phi = FRAC_PI_4 * ((JPLL[face] as f64) + u - v);
        (z, phi)
    };
    let lat_deg = z.asin().to_degrees();
    let lon_deg = normalize_lon_180(phi.to_degrees());
    (lon_deg, lat_deg)
}

/// Compute geographic center `(lon_deg, lat_deg)` of a RING-ordered HEALPix pixel.
pub fn pix2ang_ring(nside: u32, ipix: u64) -> Option<(f64, f64)> {
    if !nside_is_valid(nside) {
        return None;
    }
    let npix = nside_to_npix(nside);
    if ipix >= npix {
        return None;
    }
    let n = nside as f64;
    let ncap = 2 * (nside as u64) * (nside as u64 - 1);

    let (z, phi) = if ipix < ncap {
        let mut ir = (0.5 * (1.0 + (1.0 + 2.0 * (ipix as f64)).sqrt())).floor() as u64;
        if ir == 0 {
            ir = 1;
        }
        while 2 * ir * (ir - 1) > ipix {
            ir -= 1;
        }
        while 2 * ir * (ir + 1) <= ipix {
            ir += 1;
        }
        let j = (ipix - 2 * ir * (ir - 1) + 1) as f64;
        let ir_f = ir as f64;
        let z = 1.0 - (ir_f * ir_f) / (3.0 * n * n);
        let phi = (j - 0.5) * FRAC_PI_2 / ir_f;
        (z, phi)
    } else if ipix < npix - ncap {
        let ip = ipix - ncap;
        let nl4 = 4 * (nside as u64);
        let i_eq = ip / nl4;
        let j = (ip % nl4) as f64;
        let i_ring = (i_eq + nside as u64) as f64;
        let shift = if i_eq.is_multiple_of(2) { 0.5 } else { 0.0 };
        let z = (4.0 / 3.0) - (2.0 * i_ring) / (3.0 * n);
        let phi = (FRAC_PI_2 / n) * (j + shift);
        (z, phi)
    } else {
        let ip_s = npix - 1 - ipix;
        let mut ir = (0.5 * (1.0 + (1.0 + 2.0 * (ip_s as f64)).sqrt())).floor() as u64;
        if ir == 0 {
            ir = 1;
        }
        while 2 * ir * (ir - 1) > ip_s {
            ir -= 1;
        }
        while 2 * ir * (ir + 1) <= ip_s {
            ir += 1;
        }
        let j = (4 * ir - (ip_s - 2 * ir * (ir - 1))) as f64;
        let ir_f = ir as f64;
        let z = -1.0 + (ir_f * ir_f) / (3.0 * n * n);
        let phi = (j - 0.5) * FRAC_PI_2 / ir_f;
        (z, phi)
    };

    let lat_deg = z.clamp(-1.0, 1.0).asin().to_degrees();
    let lon_deg = normalize_lon_180(phi.to_degrees());
    Some((lon_deg, lat_deg))
}

/// Compute geographic center `(lon_deg, lat_deg)` of a NESTED-ordered HEALPix pixel.
pub fn pix2ang_nest(nside: u32, ipix: u64) -> Option<(f64, f64)> {
    let (face, ix, iy) = nest_to_face_xy(nside, ipix)?;
    let inv_n = 1.0 / (nside as f64);
    let u = (ix as f64 + 0.5) * inv_n;
    let v = (iy as f64 + 0.5) * inv_n;
    Some(face_uv_to_lonlat(face, u, v))
}

/// Compute geographic center `(lon_deg, lat_deg)` of a HEALPix pixel under `order`.
pub fn pix2ang(nside: u32, ipix: u64, order: HealpixOrder) -> Option<(f64, f64)> {
    match order {
        HealpixOrder::Ring => pix2ang_ring(nside, ipix),
        HealpixOrder::Nested => pix2ang_nest(nside, ipix),
    }
}

/// Locate the RING-ordered HEALPix pixel containing `(lon_deg, lat_deg)`.
pub fn ang2pix_ring(nside: u32, lon_deg: f64, lat_deg: f64) -> Option<u64> {
    if !nside_is_valid(nside) || !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lat_c = lat_deg.clamp(-90.0, 90.0);
    let phi = lon_deg.rem_euclid(360.0).to_radians();
    let z = lat_c.to_radians().sin();
    let za = z.abs();
    let tt = (phi / FRAC_PI_2).rem_euclid(4.0);
    let n = nside as i64;
    let nf = nside as f64;
    let ncap = 2 * n * (n - 1);
    let nl4 = 4 * n;

    if za <= 2.0 / 3.0 {
        let temp1 = nf * (0.5 + tt);
        let temp2 = nf * z * 0.75;
        let jp = (temp1 - temp2).floor() as i64;
        let jm = (temp1 + temp2).floor() as i64;
        let ir = n + 1 + jp - jm; // 1..=2*n+1
        let kshift = 1 - (ir & 1);
        let ip = (jp + jm - n + kshift + 1).div_euclid(2).rem_euclid(nl4);
        Some((ncap + (ir - 1) * nl4 + ip) as u64)
    } else {
        let tp = tt - tt.floor();
        // Cancellation-free sigma = sqrt(3 * (1 - |sin(lat)|)) = sqrt(6) * sin((90 - |lat|) / 2).
        let half_colat = 0.5 * (90.0 - lat_c.abs()).to_radians();
        let tmp = nf * SQRT_6 * half_colat.sin();
        let jp = (tp * tmp).floor() as i64;
        let jm = ((1.0 - tp) * tmp).floor() as i64;
        let ir = (jp + jm + 1).clamp(1, n);
        let ip = (tt * (ir as f64)).floor() as i64;
        let ip_wrapped = ip.rem_euclid(4 * ir);
        if z > 0.0 {
            Some((2 * ir * (ir - 1) + ip_wrapped) as u64)
        } else {
            let npix = nside_to_npix(nside) as i64;
            Some((npix - 2 * ir * (ir + 1) + ip_wrapped) as u64)
        }
    }
}

/// Locate the NESTED-ordered HEALPix pixel containing `(lon_deg, lat_deg)`.
pub fn ang2pix_nest(nside: u32, lon_deg: f64, lat_deg: f64) -> Option<u64> {
    let ring = ang2pix_ring(nside, lon_deg, lat_deg)?;
    ring2nest(nside, ring)
}

/// Locate the HEALPix pixel containing `(lon_deg, lat_deg)` under `order`.
pub fn ang2pix(nside: u32, lon_deg: f64, lat_deg: f64, order: HealpixOrder) -> Option<u64> {
    match order {
        HealpixOrder::Ring => ang2pix_ring(nside, lon_deg, lat_deg),
        HealpixOrder::Nested => ang2pix_nest(nside, lon_deg, lat_deg),
    }
}

/// Compute the spherical boundary polygon `[(lon_deg, lat_deg)]` of a single HEALPix pixel,
/// subdividing each of the 4 pixel edges into `step.max(1)` segments (returning `4 * step.max(1)`
/// vertices ordered counter-clockwise around the pixel: N -> W -> S -> E).
pub fn pix_boundaries(
    nside: u32,
    ipix: u64,
    order: HealpixOrder,
    step: usize,
) -> Option<Vec<(f64, f64)>> {
    let (face, ix, iy) = match order {
        HealpixOrder::Ring => ring_to_face_xy(nside, ipix)?,
        HealpixOrder::Nested => nest_to_face_xy(nside, ipix)?,
    };
    let s = step.max(1);
    let inv_n = 1.0 / (nside as f64);
    let u0 = (ix as f64) * inv_n;
    let u1 = ((ix + 1) as f64) * inv_n;
    let v0 = (iy as f64) * inv_n;
    let v1 = ((iy + 1) as f64) * inv_n;

    // Corners in face (u, v): North=(u1, v1), West=(u0, v1), South=(u0, v0), East=(u1, v0)
    let corners = [(u1, v1), (u0, v1), (u0, v0), (u1, v0)];
    let mut pts = Vec::with_capacity(4 * s);
    for e in 0..4 {
        let a = corners[e];
        let b = corners[(e + 1) % 4];
        for k in 0..s {
            let t = (k as f64) / (s as f64);
            let u = a.0 + (b.0 - a.0) * t;
            let v = a.1 + (b.1 - a.1) * t;
            pts.push(face_uv_to_lonlat(face, u, v));
        }
    }
    Some(pts)
}

/// Build flat CSR spherical polygon rings `(lons, lats, cell_offsets)` for all `12 * nside^2`
/// pixels of a HEALPix grid in `order`, with `step.max(1)` segments per diamond edge.
pub fn healpix_cell_polygons(
    nside: u32,
    order: HealpixOrder,
    step: usize,
) -> Option<(Vec<f64>, Vec<f64>, Vec<usize>)> {
    if !nside_is_valid(nside) {
        return None;
    }
    let npix = nside_to_npix(nside) as usize;
    let verts_per_cell = 4 * step.max(1);
    let mut lons = Vec::with_capacity(npix * verts_per_cell);
    let mut lats = Vec::with_capacity(npix * verts_per_cell);
    let mut offsets = Vec::with_capacity(npix + 1);
    offsets.push(0);
    for ipix in 0..(npix as u64) {
        let poly = pix_boundaries(nside, ipix, order, step)?;
        for (lon, lat) in poly {
            lons.push(lon);
            lats.push(lat);
        }
        offsets.push(lons.len());
    }
    Some((lons, lats, offsets))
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

#[inline]
fn wrap_lon_in_bounds(lon: f64, lon_lo: f64, lon_hi: f64) -> bool {
    const EPS: f64 = 1e-6;
    if lon >= lon_lo - EPS && lon <= lon_hi + EPS {
        return true;
    }
    let shifted = lon_lo + (lon - lon_lo).rem_euclid(360.0);
    shifted <= lon_hi + EPS || (shifted - 360.0) >= lon_lo - EPS
}

#[inline]
fn within_domain(
    lon: f64,
    lat: f64,
    proj: GeoProjection,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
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
    if let Some((a, b)) = latlim
        && a.is_finite()
        && b.is_finite()
    {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        if lat < lo - EPS || lat > hi + EPS {
            return false;
        }
    }
    if let Some((a, b)) = lonlim
        && a.is_finite()
        && b.is_finite()
    {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        if (hi - lo) < 360.0 - EPS && !wrap_lon_in_bounds(lon, lo, hi) {
            return false;
        }
    }
    true
}

/// Directly rasterize a HEALPix scalar map (`values.len() == 12 * nside^2`) onto any of the
/// 51 built-in [`GeoProjection`]s in a single inverse-projection scanline pass (`O(out_rows * out_cols)`).
///
/// Outside-domain, outside-limb, and nodata pixels are filled with `f64::NAN` and
/// `valid_mask[i] = false` for 100% transparent compositing across SVG, PDF, PNG, and WGPU.
#[allow(clippy::too_many_arguments)]
pub fn rasterize_healpix_map(
    values: &[f64],
    order: HealpixOrder,
    proj: &GeoProjection,
    out_cols: usize,
    out_rows: usize,
    target_lonlim: Option<(f64, f64)>,
    target_latlim: Option<(f64, f64)>,
    center_lon: f64,
    boundinglat: Option<f64>,
    nodata: Option<f64>,
) -> Option<ReprojectedRaster> {
    let nside = npix_to_nside(values.len())?;
    if out_cols == 0 || out_rows == 0 {
        return None;
    }

    let eff_clon = if center_lon.is_finite() {
        center_lon
    } else {
        0.0
    };
    let (x_min, x_max, y_min, y_max) =
        projection_extent_bounds(*proj, eff_clon, target_lonlim, target_latlim, boundinglat);
    if !x_min.is_finite()
        || !x_max.is_finite()
        || !y_min.is_finite()
        || !y_max.is_finite()
        || x_max <= x_min
        || y_max <= y_min
    {
        return None;
    }

    let (gx0, gx1, gy0, gy1) = projection_bounds(*proj);
    let tol = ((gx1 - gx0).hypot(gy1 - gy0) * 1e-3).max(1e-6);

    let total = out_rows.checked_mul(out_cols)?;
    let mut out_vals = vec![f64::NAN; total];
    let mut valid_mask = vec![false; total];

    let dx = (x_max - x_min) / (out_cols as f64);
    let dy = (y_max - y_min) / (out_rows as f64);

    for r in 0..out_rows {
        let y = y_max - (r as f64 + 0.5) * dy;
        let row_off = r * out_cols;
        for c in 0..out_cols {
            let x = x_min + (c as f64 + 0.5) * dx;
            let Some((lon, lat)) = inverse_project_lonlat_shifted(x, y, *proj, eff_clon) else {
                continue;
            };
            if !lon.is_finite() || !lat.is_finite() || !(-90.0001..=90.0001).contains(&lat) {
                continue;
            }
            let Some([fx, fy]) = project_lonlat_shifted(lon, lat, *proj, eff_clon) else {
                continue;
            };
            if !fx.is_finite() || !fy.is_finite() || (fx - x).hypot(fy - y) > tol {
                continue;
            }
            let lat_c = lat.clamp(-90.0, 90.0);
            if !within_domain(lon, lat_c, *proj, target_lonlim, target_latlim, boundinglat) {
                continue;
            }
            let Some(ipix) = ang2pix(nside, lon, lat_c, order) else {
                continue;
            };
            let v = values[ipix as usize];
            if !is_nodata(v, nodata) {
                out_vals[row_off + c] = v;
                valid_mask[row_off + c] = true;
            }
        }
    }

    Some(ReprojectedRaster {
        width: out_cols,
        height: out_rows,
        values: out_vals,
        valid_mask,
        x_bounds: (x_min, x_max),
        y_bounds: (y_min, y_max),
    })
}

/// Compute approximate spherical excess area (steradians) of a small spherical polygon on the unit
/// sphere using L'Huilier's triangle fan formula.
#[cfg(test)]
fn spherical_polygon_area_sr(pts: &[(f64, f64)]) -> f64 {
    fn to_vec(lon_deg: f64, lat_deg: f64) -> [f64; 3] {
        let (sl, cl) = lat_deg.to_radians().sin_cos();
        let (sp, cp) = lon_deg.to_radians().sin_cos();
        [cl * cp, cl * sp, sl]
    }
    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    }
    if pts.len() < 3 {
        return 0.0;
    }
    let v0 = to_vec(pts[0].0, pts[0].1);
    let mut total = 0.0;
    for i in 1..(pts.len() - 1) {
        let v1 = to_vec(pts[i].0, pts[i].1);
        let v2 = to_vec(pts[i + 1].0, pts[i + 1].1);
        let num = dot(v0, cross(v1, v2));
        let den = 1.0 + dot(v0, v1) + dot(v1, v2) + dot(v2, v0);
        total += 2.0 * num.atan2(den);
    }
    total.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angular_lon_diff(a: f64, b: f64) -> f64 {
        let mut d = (a - b).rem_euclid(360.0);
        if d > 180.0 {
            d -= 360.0;
        }
        d.abs()
    }

    #[test]
    fn nside_and_npix_validation() {
        assert!(!nside_is_valid(0));
        assert!(nside_is_valid(1));
        assert!(nside_is_valid(2));
        assert!(!nside_is_valid(3));
        assert!(nside_is_valid(64));
        assert_eq!(nside_to_npix(1), 12);
        assert_eq!(nside_to_npix(8), 768);
        assert_eq!(npix_to_nside(12), Some(1));
        assert_eq!(npix_to_nside(48), Some(2));
        assert_eq!(npix_to_nside(768), Some(8));
        assert_eq!(npix_to_nside(100), None);
        assert_eq!(npix_to_nside(12 * 9), None); // nside=3 not power of 2
    }

    #[test]
    fn ring_and_nest_exact_bijection_and_center_consistency() {
        for nside in [1u32, 2, 4, 8, 16, 32] {
            let npix = nside_to_npix(nside);
            let mut seen_ring = vec![false; npix as usize];
            let mut seen_nest = vec![false; npix as usize];

            for p in 0..npix {
                let r_from_n = nest2ring(nside, p).expect("nest2ring");
                let n_back = ring2nest(nside, r_from_n).expect("ring2nest");
                assert_eq!(
                    n_back, p,
                    "nside={nside}, nest={p} -> ring={r_from_n} -> {n_back}"
                );
                seen_ring[r_from_n as usize] = true;

                let n_from_r = ring2nest(nside, p).expect("ring2nest");
                let r_back = nest2ring(nside, n_from_r).expect("nest2ring");
                assert_eq!(
                    r_back, p,
                    "nside={nside}, ring={p} -> nest={n_from_r} -> {r_back}"
                );
                seen_nest[n_from_r as usize] = true;

                // pix2ang_nest(p) must match pix2ang_ring(nest2ring(p))
                let (lon_n, lat_n) = pix2ang_nest(nside, p).unwrap();
                let (lon_r, lat_r) = pix2ang_ring(nside, r_from_n).unwrap();
                assert!(
                    angular_lon_diff(lon_n, lon_r) < 1e-11,
                    "nside={nside}, nest={p}, ring={r_from_n}: lon {lon_n} vs {lon_r}"
                );
                assert!(
                    (lat_n - lat_r).abs() < 1e-11,
                    "nside={nside}, nest={p}, ring={r_from_n}: lat {lat_n} vs {lat_r}"
                );

                // ang2pix must recover the exact pixel for its own center in both schemes!
                assert_eq!(
                    ang2pix_ring(nside, lon_r, lat_r),
                    Some(r_from_n),
                    "ang2pix_ring mismatch at nside={nside}, ring={r_from_n}, ({lon_r}, {lat_r})"
                );
                assert_eq!(
                    ang2pix_nest(nside, lon_n, lat_n),
                    Some(p),
                    "ang2pix_nest mismatch at nside={nside}, nest={p}, ({lon_n}, {lat_n})"
                );
            }
            assert!(seen_ring.into_iter().all(|v| v));
            assert!(seen_nest.into_iter().all(|v| v));
        }
    }

    #[test]
    fn nside1_matches_gorski_2005_canonical_centers() {
        // North polar base pixels 0..3: lat = asin(2/3), lon = 45, 135, -135, -45
        let lat_cap = (2.0_f64 / 3.0).asin().to_degrees();
        let expected_lons = [45.0, 135.0, -135.0, -45.0];
        for (i, &elon) in expected_lons.iter().enumerate() {
            let (lon, lat) = pix2ang_ring(1, i as u64).unwrap();
            assert!(angular_lon_diff(lon, elon) < 1e-12);
            assert!((lat - lat_cap).abs() < 1e-12);
        }
        // Equatorial base pixels 4..7: lat = 0, lon = 0, 90, 180, -90
        let eq_lons = [0.0, 90.0, 180.0, -90.0];
        for (i, &elon) in eq_lons.iter().enumerate() {
            let (lon, lat) = pix2ang_ring(1, (4 + i) as u64).unwrap();
            assert!(angular_lon_diff(lon, elon) < 1e-12);
            assert!(lat.abs() < 1e-12);
        }
        // South polar base pixels 8..11: lat = -asin(2/3)
        for (i, &elon) in expected_lons.iter().enumerate() {
            let (lon, lat) = pix2ang_ring(1, (8 + i) as u64).unwrap();
            assert!(angular_lon_diff(lon, elon) < 1e-12);
            assert!((lat + lat_cap).abs() < 1e-12);
        }
    }

    #[test]
    fn healpix_boundaries_are_equal_area() {
        let nside = 8u32;
        let npix = nside_to_npix(nside);
        let expected_area = 4.0 * std::f64::consts::PI / (npix as f64);
        // Sample polar, transition, and equatorial pixels with finely subdivided curved boundaries
        for ipix in [0u64, 3, 20, 100, 384, 512, npix - 1] {
            let poly = pix_boundaries(nside, ipix, HealpixOrder::Ring, 32).unwrap();
            assert_eq!(poly.len(), 128);
            let area = spherical_polygon_area_sr(&poly);
            let rel_err = (area - expected_area).abs() / expected_area;
            assert!(
                rel_err < 2e-4,
                "pixel {ipix} area mismatch: got {area}, expected {expected_area} (rel={rel_err})"
            );
        }
    }

    #[test]
    fn rasterize_healpix_map_matches_ring_and_nested_across_projections() {
        let nside = 16u32;
        let npix = nside_to_npix(nside) as usize;
        // Latitude-dependent smooth test field: sin(lat) + 0.5*cos(lon)
        let mut ring_vals = vec![0.0; npix];
        let mut nest_vals = vec![0.0; npix];
        for p in 0..(npix as u64) {
            let (lon, lat) = pix2ang_ring(nside, p).unwrap();
            let v = lat.to_radians().sin() + 0.5 * lon.to_radians().cos();
            ring_vals[p as usize] = v;
            let pn = ring2nest(nside, p).unwrap();
            nest_vals[pn as usize] = v;
        }

        for proj in [
            GeoProjection::Mollweide,
            GeoProjection::EqualEarth,
            GeoProjection::Robinson,
            GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 20.0,
            },
            GeoProjection::Healpix { center_lon: 0.0 },
        ] {
            let r_ring = rasterize_healpix_map(
                &ring_vals,
                HealpixOrder::Ring,
                &proj,
                128,
                64,
                None,
                None,
                0.0,
                None,
                None,
            )
            .expect("ring raster");
            let r_nest = rasterize_healpix_map(
                &nest_vals,
                HealpixOrder::Nested,
                &proj,
                128,
                64,
                None,
                None,
                0.0,
                None,
                None,
            )
            .expect("nest raster");

            assert_eq!(r_ring.valid_mask, r_nest.valid_mask);
            let valid_count = r_ring.valid_mask.iter().filter(|&&v| v).count();
            assert!(valid_count > 1000, "too few valid pixels for {proj:?}");
            for i in 0..r_ring.values.len() {
                if r_ring.valid_mask[i] {
                    assert!(
                        (r_ring.values[i] - r_nest.values[i]).abs() < 1e-12,
                        "ring vs nest pixel mismatch at {i} for {proj:?}"
                    );
                } else {
                    assert!(r_ring.values[i].is_nan());
                }
            }
        }
    }
}
