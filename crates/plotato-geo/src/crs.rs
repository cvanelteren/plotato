//! Pure-Rust built-in projected Coordinate Reference Systems (CRS) for geospatial rasters & vectors.
//!
//! Provides exact WGS84 ellipsoidal forward & inverse transformations (`(lon, lat) <-> (x, y)`)
//! with zero external C/PROJ dependencies (and full `wasm32-unknown-unknown` compatibility):
//! - [`InputCrs::Geographic`]: WGS84 / geographic lon/lat degrees (`EPSG:4326`, `EPSG:4269`, `CRS:84`)
//! - [`InputCrs::WebMercator`]: Spherical Web Mercator (`EPSG:3857`, `EPSG:900913`, `a = 6378137.0`)
//! - [`InputCrs::Utm`]: WGS84 Universal Transverse Mercator (`EPSG:32601..=32660` North,
//!   `EPSG:32701..=32760` South) using Karney (2011) / Krüger 6th-order series with complex
//!   Clenshaw summation (sub-millimeter accuracy across UTM zones)
//! - [`InputCrs::PolarStereographic`]: General WGS84 ellipsoidal Polar Stereographic covering
//!   `EPSG:3413` (NSIDC North: `lon0 = -45°`, `lat_ts = 70°`) and `EPSG:3031` (Antarctic South:
//!   `lon0 = 0°`, `lat_ts = -71°`)

use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
use std::hash::{Hash, Hasher};

/// WGS84 semi-major axis in meters.
pub const WGS84_A: f64 = 6_378_137.0;
/// WGS84 inverse flattening.
pub const WGS84_INV_F: f64 = 298.257_223_563;
/// WGS84 flattening `f = 1 / 298.257223563`.
pub const WGS84_F: f64 = 1.0 / WGS84_INV_F;
/// WGS84 first eccentricity squared `e^2 = f * (2 - f)`.
pub const WGS84_E2: f64 = WGS84_F * (2.0 - WGS84_F);
/// WGS84 first eccentricity `e = sqrt(e^2)`.
pub const WGS84_E: f64 = 0.081_819_190_842_621_49;
/// WGS84 third flattening `n = f / (2 - f)`.
const WGS84_N: f64 = WGS84_F / (2.0 - WGS84_F);

/// UTM central scale factor.
const UTM_K0: f64 = 0.9996;
/// UTM false easting (meters).
const UTM_E0: f64 = 500_000.0;
/// UTM false northing for southern hemisphere (meters).
const UTM_N0_SOUTH: f64 = 10_000_000.0;

/// Maximum longitude offset from UTM central meridian accepted by `forward()` (degrees).
/// Prevents opposite-hemisphere wraparound from ghost-sampling into a UTM raster footprint.
const UTM_MAX_DLON_DEG: f64 = 75.0;

/// Geographic EPSG codes treated as WGS84-compatible lon/lat degrees.
const GEOGRAPHIC_EPSG_CODES: &[u32] = &[
    4326,   // WGS 84
    4269,   // NAD83
    4267,   // NAD27
    4258,   // ETRS89
    4283,   // GDA94
    4019,   // Unknown datum based upon GRS 1980
    4167,   // NZGD2000
    4322,   // WGS 72
    4979,   // WGS 84 3D
    4612,   // JGD2000
    4674,   // SIRGAS 2000
    4490,   // CGCS2000
    4148,   // Hartebeesthoek94
    4277,   // OSGB36
    4230,   // ED50
    404000, // CRS:84 / spherical earth
];

/// Built-in input Coordinate Reference Systems natively supported in pure Rust.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum InputCrs {
    /// WGS84 geographic longitude/latitude in degrees (`EPSG:4326`, `EPSG:4269`, `CRS:84`).
    #[default]
    Geographic,
    /// Spherical Web Mercator (`EPSG:3857`, `EPSG:900913`, `a = 6378137.0 m`).
    ///
    /// Latitude policy: `forward()` rejects `|lat| >= 89.9999°` (singularity at poles) and
    /// permits latitudes up to `89.9999°` (including e.g. `86°`) without imposing the
    /// standard web-tile clamp at `±85.0511°`; raster extents/affines clip out-of-bounds pixels.
    WebMercator,
    /// WGS84 Universal Transverse Mercator (`EPSG:32601..=32660` North, `EPSG:32701..=32760` South).
    Utm { zone: u8, south: bool },
    /// WGS84 ellipsoidal Polar Stereographic (e.g. `EPSG:3413` North, `EPSG:3031` South).
    PolarStereographic {
        south: bool,
        central_meridian: f64,
        standard_parallel: f64,
    },
}

/// Precomputed Karney (2011) / Krüger 6th-order Transverse Mercator constants for WGS84.
struct UtmConstants {
    a_rect: f64,
    alpha: [f64; 6],
    beta: [f64; 6],
}

#[inline]
const fn utm_constants() -> UtmConstants {
    let n = WGS84_N;
    let n2 = n * n;
    let n3 = n2 * n;
    let n4 = n2 * n2;
    let n5 = n4 * n;
    let n6 = n3 * n3;

    let a_rect = (WGS84_A / (1.0 + n)) * (1.0 + n2 / 4.0 + n4 / 64.0 + n6 / 256.0);

    let alpha = [
        n / 2.0 - (2.0 / 3.0) * n2 + (5.0 / 16.0) * n3 + (41.0 / 180.0) * n4 - (127.0 / 288.0) * n5
            + (7891.0 / 37800.0) * n6,
        (13.0 / 48.0) * n2 - (3.0 / 5.0) * n3 + (557.0 / 1440.0) * n4 + (281.0 / 630.0) * n5
            - (1_983_433.0 / 1_935_360.0) * n6,
        (61.0 / 240.0) * n3 - (103.0 / 140.0) * n4
            + (15_061.0 / 26_880.0) * n5
            + (167_603.0 / 181_440.0) * n6,
        (49_561.0 / 161_280.0) * n4 - (179.0 / 168.0) * n5 + (6_601_661.0 / 7_257_600.0) * n6,
        (34_729.0 / 80_640.0) * n5 - (3_418_889.0 / 1_995_840.0) * n6,
        (212_378_941.0 / 319_334_400.0) * n6,
    ];

    let beta = [
        n / 2.0 - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3 - (1.0 / 360.0) * n4 - (81.0 / 512.0) * n5
            + (96_199.0 / 604_800.0) * n6,
        (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4 + (46.0 / 105.0) * n5
            - (1_118_711.0 / 3_870_720.0) * n6,
        (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4 - (209.0 / 4480.0) * n5
            + (5569.0 / 90_720.0) * n6,
        (4397.0 / 161_280.0) * n4 - (11.0 / 504.0) * n5 - (830_251.0 / 7_257_600.0) * n6,
        (4583.0 / 161_280.0) * n5 - (108_847.0 / 3_991_680.0) * n6,
        (20_648_693.0 / 638_668_800.0) * n6,
    ];

    UtmConstants {
        a_rect,
        alpha,
        beta,
    }
}

const UTM_CONST: UtmConstants = utm_constants();

/// Complex Clenshaw summation for `sum_{j=1..=6} coeffs[j-1] * sin(2 * j * (xi + i * eta))`.
#[inline]
fn clenshaw_sin_complex(coeffs: &[f64; 6], xi: f64, eta: f64) -> (f64, f64) {
    let (sin_2xi, cos_2xi) = (2.0 * xi).sin_cos();
    let sinh_2eta = (2.0 * eta).sinh();
    let cosh_2eta = (2.0 * eta).cosh();

    // 2 * cos(2*(xi + i*eta)) = 2 * (cos(2*xi)*cosh(2*eta) - i*sin(2*xi)*sinh(2*eta))
    let zr = 2.0 * cos_2xi * cosh_2eta;
    let zi = -2.0 * sin_2xi * sinh_2eta;

    let mut hr1 = 0.0;
    let mut hi1 = 0.0;
    let mut hr2 = 0.0;
    let mut hi2 = 0.0;

    let mut idx = 6;
    while idx > 0 {
        idx -= 1;
        let hr = coeffs[idx] + zr * hr1 - zi * hi1 - hr2;
        let hi = zr * hi1 + zi * hr1 - hi2;
        hr2 = hr1;
        hi2 = hi1;
        hr1 = hr;
        hi1 = hi;
    }

    // sin(2*(xi + i*eta)) = sin(2*xi)*cosh(2*eta) + i*cos(2*xi)*sinh(2*eta)
    let sr = sin_2xi * cosh_2eta;
    let si = cos_2xi * sinh_2eta;
    (sr * hr1 - si * hi1, sr * hi1 + si * hr1)
}

#[inline]
fn wrap_lon_180(lon: f64) -> f64 {
    let mut d = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if d <= -180.0 && lon > 0.0 {
        d = 180.0;
    }
    d
}

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v.is_nan() {
        0x7ff8_0000_0000_0000
    } else if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Ellipsoidal isometric `t(phi)` for Polar Stereographic (`phi` in radians, positive in target hemisphere).
#[inline]
fn polar_stereo_t(phi: f64) -> f64 {
    let sin_phi = phi.sin();
    let e_sin = WGS84_E * sin_phi;
    let term = ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * WGS84_E);
    (FRAC_PI_4 - 0.5 * phi).tan() / term
}

/// Ellipsoidal `m(phi) = cos(phi) / sqrt(1 - e^2 * sin^2(phi))`.
#[inline]
fn polar_stereo_m(phi: f64) -> f64 {
    let (sin_phi, cos_phi) = phi.sin_cos();
    cos_phi / (1.0 - WGS84_E2 * sin_phi * sin_phi).sqrt()
}

/// Radius scaling factor `rho_scale` for ellipsoidal Polar Stereographic with standard parallel `|lat_ts|`.
#[inline]
fn polar_stereo_rho_scale(standard_parallel_deg: f64) -> f64 {
    let phi_c = standard_parallel_deg.abs().to_radians();
    if phi_c >= FRAC_PI_2 - 1e-10 {
        2.0 * WGS84_A
            / ((1.0 + WGS84_E).powf(1.0 + WGS84_E) * (1.0 - WGS84_E).powf(1.0 - WGS84_E)).sqrt()
    } else {
        WGS84_A * polar_stereo_m(phi_c) / polar_stereo_t(phi_c)
    }
}

/// Convert conformal latitude `chi` (radians) to geodetic latitude `phi` (radians) on WGS84
/// via 4th-order (`e^8`) Clenshaw summation (accurate to `< 1e-11` rad / `< 0.1 mm`).
#[inline]
fn conformal_to_geodetic_lat(chi: f64) -> f64 {
    const E2: f64 = WGS84_E2;
    const E4: f64 = E2 * E2;
    const E6: f64 = E4 * E2;
    const E8: f64 = E4 * E4;
    const C2: f64 = E2 / 2.0 + 5.0 * E4 / 24.0 + E6 / 12.0 + 13.0 * E8 / 360.0;
    const C4: f64 = 7.0 * E4 / 48.0 + 29.0 * E6 / 240.0 + 811.0 * E8 / 11_520.0;
    const C6: f64 = 7.0 * E6 / 120.0 + 81.0 * E8 / 1120.0;
    const C8: f64 = 4279.0 * E8 / 161_280.0;

    let (sin_2chi, cos_2chi) = (2.0 * chi).sin_cos();
    let u = 2.0 * cos_2chi;
    let b4 = C8;
    let b3 = C6 + u * b4;
    let b2 = C4 + u * b3 - b4;
    let b1 = C2 + u * b2 - b3;
    chi + sin_2chi * b1
}

impl InputCrs {
    /// NSIDC Sea Ice Polar Stereographic North (`EPSG:3413`).
    pub const EPSG_3413: Self = Self::PolarStereographic {
        south: false,
        central_meridian: -45.0,
        standard_parallel: 70.0,
    };

    /// Antarctic Polar Stereographic (`EPSG:3031`).
    pub const EPSG_3031: Self = Self::PolarStereographic {
        south: true,
        central_meridian: 0.0,
        standard_parallel: -71.0,
    };

    /// Construct a built-in [`InputCrs`] from an EPSG authority code.
    ///
    /// Returns `None` for unsupported/exotic EPSG codes so callers can fall back to `pyproj`
    /// or return an actionable error instead of silently treating a projected CRS as geographic.
    pub fn from_epsg(code: u32) -> Option<Self> {
        if GEOGRAPHIC_EPSG_CODES.contains(&code) {
            return Some(Self::Geographic);
        }
        match code {
            3857 | 900913 | 3785 | 102100 | 102113 => Some(Self::WebMercator),
            32601..=32660 => Some(Self::Utm {
                zone: (code - 32600) as u8,
                south: false,
            }),
            32701..=32760 => Some(Self::Utm {
                zone: (code - 32700) as u8,
                south: true,
            }),
            3413 => Some(Self::EPSG_3413),
            3031 => Some(Self::EPSG_3031),
            _ => None,
        }
    }

    /// Parse a CRS string (EPSG code, WKT1/WKT2, PROJ4 string, or short alias) into a built-in [`InputCrs`].
    ///
    /// Strictly returns `None` for unknown projected CRSs (such as `EPSG:2154`, `EPSG:5070`,
    /// `rotated_latitude_longitude`, or malformed/unknown `PROJCS`/`PROJCRS` WKT strings)
    /// rather than falsely matching [`InputCrs::Geographic`].
    pub fn parse(crs_str: &str) -> Option<Self> {
        let trimmed = crs_str.trim();
        if trimmed.is_empty() {
            return None;
        }
        let low = trimmed.to_ascii_lowercase();

        // 1. Canonical internal Polar Stereographic format: POLAR_STEREO:N:-45:70
        if let Some(rest) = trimmed
            .strip_prefix("POLAR_STEREO:")
            .or_else(|| trimmed.strip_prefix("polar_stereo:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 3 {
                let south = match parts[0].trim().to_ascii_uppercase().as_str() {
                    "S" | "SOUTH" => true,
                    "N" | "NORTH" => false,
                    _ => return None,
                };
                let cm: f64 = parts[1].trim().parse().ok()?;
                let sp: f64 = parts[2].trim().parse().ok()?;
                let crs = Self::PolarStereographic {
                    south,
                    central_meridian: cm,
                    standard_parallel: sp,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }

        // 2. WKT1 / WKT2 strings (contain `[` and `]`)
        if trimmed.contains('[') && trimmed.contains(']') {
            return parse_wkt_crs(trimmed);
        }

        // 3. PROJ4 strings (contain `+proj=`)
        if low.contains("+proj=") {
            return parse_proj4_crs(trimmed);
        }

        // 4. Explicit EPSG:<code> string (e.g. "EPSG:32631", "epsg: 3857")
        if let Some(code) = parse_epsg_authority_str(&low) {
            return Self::from_epsg(code);
        }

        // 5. Short geographic aliases
        if matches!(
            low.as_str(),
            "crs:84"
                | "ogc:crs84"
                | "crs84"
                | "wgs84"
                | "wgs 84"
                | "wgs_84"
                | "nad83"
                | "nad27"
                | "etrs89"
                | "lonlat"
                | "latlon"
                | "latitude_longitude"
                | "geographic"
        ) {
            return Some(Self::Geographic);
        }

        // 6. Short projected aliases
        if matches!(
            low.as_str(),
            "web_mercator" | "webmercator" | "web mercator" | "pseudo_mercator" | "mercator_3857"
        ) {
            return Some(Self::WebMercator);
        }

        // Short UTM alias like "utm31n", "utm 31n", "utm_56s"
        if let Some(utm) = parse_short_utm_str(&low) {
            return Some(utm);
        }

        None
    }

    /// Returns `true` if the CRS parameters are valid and finite.
    pub fn is_valid(&self) -> bool {
        match *self {
            Self::Geographic | Self::WebMercator => true,
            Self::Utm { zone, .. } => (1..=60).contains(&zone),
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => {
                central_meridian.is_finite()
                    && standard_parallel.is_finite()
                    && standard_parallel.abs() > 0.0
                    && standard_parallel.abs() <= 90.0
                    && (if south {
                        standard_parallel < 0.0
                    } else {
                        standard_parallel > 0.0
                    })
            }
        }
    }

    /// Returns `true` when this CRS is geographic lon/lat degrees.
    #[inline]
    pub const fn is_geographic(&self) -> bool {
        matches!(self, Self::Geographic)
    }

    /// Return a canonical CRS identifier string that round-trips through [`InputCrs::parse`].
    pub fn canonical_name(&self) -> String {
        match *self {
            Self::Geographic => "EPSG:4326".to_string(),
            Self::WebMercator => "EPSG:3857".to_string(),
            Self::Utm { zone, south } => {
                let code = if south {
                    32700 + u32::from(zone)
                } else {
                    32600 + u32::from(zone)
                };
                format!("EPSG:{code}")
            }
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => {
                if !south
                    && (central_meridian - (-45.0)).abs() < 1e-9
                    && (standard_parallel - 70.0).abs() < 1e-9
                {
                    "EPSG:3413".to_string()
                } else if south
                    && central_meridian.abs() < 1e-9
                    && (standard_parallel - (-71.0)).abs() < 1e-9
                {
                    "EPSG:3031".to_string()
                } else {
                    let hemi = if south { 'S' } else { 'N' };
                    format!("POLAR_STEREO:{hemi}:{central_meridian:.9}:{standard_parallel:.9}")
                }
            }
        }
    }

    /// Deterministic hash helper (suitable for WGPU texture cache keys).
    pub fn hash_into(&self, hasher: &mut impl Hasher) {
        match *self {
            Self::Geographic => 0u8.hash(hasher),
            Self::WebMercator => 1u8.hash(hasher),
            Self::Utm { zone, south } => {
                2u8.hash(hasher);
                zone.hash(hasher);
                south.hash(hasher);
            }
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => {
                3u8.hash(hasher);
                south.hash(hasher);
                canonical_f64_bits(central_meridian).hash(hasher);
                canonical_f64_bits(standard_parallel).hash(hasher);
            }
        }
    }

    /// Forward transform: WGS84 geographic `(lon_deg, lat_deg)` -> projected `(x, y)` in CRS units.
    #[inline]
    pub fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0001..=90.0001).contains(&lat_deg)
        {
            return None;
        }
        let lat_c = lat_deg.clamp(-90.0, 90.0);
        match *self {
            Self::Geographic => Some((lon_deg, lat_c)),
            Self::WebMercator => {
                if lat_c.abs() >= 89.9999 {
                    return None;
                }
                let x = WGS84_A * lon_deg.to_radians();
                let y = WGS84_A * lat_c.to_radians().tan().asinh();
                (x.is_finite() && y.is_finite()).then_some((x, y))
            }
            Self::Utm { zone, south } => utm_forward(lon_deg, lat_c, zone, south),
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => polar_stereo_forward(lon_deg, lat_c, south, central_meridian, standard_parallel),
        }
    }

    /// Inverse transform: projected `(x, y)` in CRS units -> WGS84 geographic `(lon_deg, lat_deg)`.
    #[inline]
    pub fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match *self {
            Self::Geographic => {
                if !(-90.0001..=90.0001).contains(&y) {
                    return None;
                }
                Some((x, y.clamp(-90.0, 90.0)))
            }
            Self::WebMercator => {
                let lon_deg = (x / WGS84_A).to_degrees();
                let u = y / WGS84_A;
                let lat_rad = if u.abs() < 20.0 {
                    u.sinh().atan()
                } else {
                    u.signum() * (FRAC_PI_2 - 2.0 * (-u.abs()).exp().atan())
                };
                let lat_deg = lat_rad.to_degrees();
                (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
            }
            Self::Utm { zone, south } => utm_inverse(x, y, zone, south),
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => polar_stereo_inverse(x, y, south, central_meridian, standard_parallel),
        }
    }

    /// Batch transform `(xs, ys)` in this CRS to WGS84 `(lons_deg, lats_deg)`.
    /// Invalid points produce `(f64::NAN, f64::NAN)`.
    pub fn transform_points_to_wgs84(&self, xs: &[f64], ys: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = xs.len().min(ys.len());
        let mut lons = Vec::with_capacity(n);
        let mut lats = Vec::with_capacity(n);
        if matches!(self, Self::Geographic) {
            lons.extend_from_slice(&xs[..n]);
            lats.extend_from_slice(&ys[..n]);
            return (lons, lats);
        }
        for i in 0..n {
            match self.inverse(xs[i], ys[i]) {
                Some((lon, lat)) => {
                    lons.push(lon);
                    lats.push(lat);
                }
                None => {
                    lons.push(f64::NAN);
                    lats.push(f64::NAN);
                }
            }
        }
        (lons, lats)
    }

    /// Batch transform WGS84 `(lons_deg, lats_deg)` to projected `(xs, ys)` in this CRS.
    /// Invalid points produce `(f64::NAN, f64::NAN)`.
    pub fn transform_points_from_wgs84(&self, lons: &[f64], lats: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = lons.len().min(lats.len());
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        if matches!(self, Self::Geographic) {
            xs.extend_from_slice(&lons[..n]);
            ys.extend_from_slice(&lats[..n]);
            return (xs, ys);
        }
        for i in 0..n {
            match self.forward(lons[i], lats[i]) {
                Some((x, y)) => {
                    xs.push(x);
                    ys.push(y);
                }
                None => {
                    xs.push(f64::NAN);
                    ys.push(f64::NAN);
                }
            }
        }
        (xs, ys)
    }

    /// Batch transform a slice of `[x, y]` coordinates (polyline/ring/point vertices) to WGS84 `[lon, lat]`.
    pub fn transform_coords_to_wgs84(&self, coords: &[[f64; 2]]) -> Vec<[f64; 2]> {
        if matches!(self, Self::Geographic) {
            return coords.to_vec();
        }
        coords
            .iter()
            .map(|&[x, y]| match self.inverse(x, y) {
                Some((lon, lat)) => [lon, lat],
                None => [f64::NAN, f64::NAN],
            })
            .collect()
    }

    /// Batch transform a polygon (outer ring + optional hole rings) from this CRS to WGS84 `[lon, lat]`.
    pub fn transform_polygon_to_wgs84(&self, rings: &[Vec<[f64; 2]>]) -> Vec<Vec<[f64; 2]>> {
        rings
            .iter()
            .map(|ring| self.transform_coords_to_wgs84(ring))
            .collect()
    }
}

/// WGS84 ellipsoidal Transverse Mercator (UTM) forward via Karney (2011) / Krüger 6th-order series.
#[inline]
fn utm_forward(lon_deg: f64, lat_deg: f64, zone: u8, south: bool) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) {
        return None;
    }
    let lon0_deg = (zone as f64) * 6.0 - 183.0;
    let dlon_deg = wrap_lon_180(lon_deg - lon0_deg);
    if dlon_deg.abs() > UTM_MAX_DLON_DEG {
        return None;
    }

    let dlam = dlon_deg.to_radians();
    let phi = lat_deg.to_radians();

    let (xi_p, eta_p) = if lat_deg.abs() >= 90.0 - 1e-12 {
        (lat_deg.signum() * FRAC_PI_2, 0.0)
    } else {
        let tau = phi.tan();
        let tau_hypot = (1.0 + tau * tau).sqrt();
        let sigma = (WGS84_E * (WGS84_E * tau / tau_hypot).atanh()).sinh();
        let tau_p = tau * (1.0 + sigma * sigma).sqrt() - sigma * tau_hypot;
        let (sin_dlam, cos_dlam) = dlam.sin_cos();
        let xi_p = tau_p.atan2(cos_dlam);
        let eta_p = (sin_dlam / tau_p.hypot(cos_dlam)).asinh();
        (xi_p, eta_p)
    };

    let (d_xi, d_eta) = clenshaw_sin_complex(&UTM_CONST.alpha, xi_p, eta_p);
    let xi = xi_p + d_xi;
    let eta = eta_p + d_eta;

    let n0 = if south { UTM_N0_SOUTH } else { 0.0 };
    let scale = UTM_K0 * UTM_CONST.a_rect;
    let easting = UTM_E0 + scale * eta;
    let northing = n0 + scale * xi;
    (easting.is_finite() && northing.is_finite()).then_some((easting, northing))
}

/// WGS84 ellipsoidal Transverse Mercator (UTM) inverse via Karney (2011) / Krüger 6th-order series.
#[inline]
fn utm_inverse(easting: f64, northing: f64, zone: u8, south: bool) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) {
        return None;
    }
    let n0 = if south { UTM_N0_SOUTH } else { 0.0 };
    let scale = UTM_K0 * UTM_CONST.a_rect;
    let xi = (northing - n0) / scale;
    let eta = (easting - UTM_E0) / scale;

    // Reject extreme out-of-domain coordinates where cosh(2*eta) would overflow.
    if eta.abs() > 5.0 || xi.abs() > PI {
        return None;
    }

    let (d_xi, d_eta) = clenshaw_sin_complex(&UTM_CONST.beta, xi, eta);
    let xi_p = xi - d_xi;
    let eta_p = eta - d_eta;

    let (sin_xip, cos_xip) = xi_p.sin_cos();
    let sinh_etap = eta_p.sinh();
    let denom = sinh_etap.hypot(cos_xip);

    let lon0_deg = (zone as f64) * 6.0 - 183.0;
    let dlam = sinh_etap.atan2(cos_xip);
    let lon_deg = wrap_lon_180(lon0_deg + dlam.to_degrees());

    let lat_deg = if denom < 1e-15 {
        xi_p.signum() * 90.0
    } else {
        let chi = sin_xip.atan2(denom);
        conformal_to_geodetic_lat(chi).to_degrees()
    };

    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// WGS84 ellipsoidal Polar Stereographic forward (`EPSG:3413`, `EPSG:3031`, and general).
#[inline]
fn polar_stereo_forward(
    lon_deg: f64,
    lat_deg: f64,
    south: bool,
    central_meridian: f64,
    standard_parallel: f64,
) -> Option<(f64, f64)> {
    if !central_meridian.is_finite()
        || !standard_parallel.is_finite()
        || standard_parallel.abs() <= 0.0
        || standard_parallel.abs() > 90.0
    {
        return None;
    }
    // Reject the antipodal pole (singularity at infinity).
    if (!south && lat_deg <= -89.999) || (south && lat_deg >= 89.999) {
        return None;
    }
    let sign = if south { -1.0 } else { 1.0 };
    let phi = sign * lat_deg.to_radians();
    let rho_scale = polar_stereo_rho_scale(standard_parallel);
    let rho = if phi >= FRAC_PI_2 - 1e-14 {
        0.0
    } else {
        rho_scale * polar_stereo_t(phi)
    };
    let dlam = (lon_deg - central_meridian).to_radians();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();
    let x = rho * sin_dlam;
    let y = if south {
        rho * cos_dlam
    } else {
        -rho * cos_dlam
    };
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Polar Stereographic inverse (`EPSG:3413`, `EPSG:3031`, and general).
#[inline]
fn polar_stereo_inverse(
    x: f64,
    y: f64,
    south: bool,
    central_meridian: f64,
    standard_parallel: f64,
) -> Option<(f64, f64)> {
    if !central_meridian.is_finite()
        || !standard_parallel.is_finite()
        || standard_parallel.abs() <= 0.0
        || standard_parallel.abs() > 90.0
    {
        return None;
    }
    let rho = x.hypot(y);
    let rho_scale = polar_stereo_rho_scale(standard_parallel);
    let t_val = rho / rho_scale;

    let dlam = if rho < 1e-12 {
        0.0
    } else if south {
        x.atan2(y)
    } else {
        x.atan2(-y)
    };
    let lon_deg = wrap_lon_180(central_meridian + dlam.to_degrees());

    let chi = FRAC_PI_2 - 2.0 * t_val.atan();
    let mut phi = conformal_to_geodetic_lat(chi);
    // 2 fixed-point refinement iterations for full 53-bit precision
    if t_val > 1e-14 {
        for _ in 0..2 {
            let e_sin = WGS84_E * phi.sin();
            let factor = ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * WGS84_E);
            phi = FRAC_PI_2 - 2.0 * (t_val * factor).atan();
        }
    } else {
        phi = FRAC_PI_2;
    }
    let sign = if south { -1.0 } else { 1.0 };
    let lat_deg = (sign * phi).to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

// ─────────────────────────────────────────────────────────────────────────────
// CRS String / WKT / PROJ4 Parsing Helpers
// ─────────────────────────────────────────────────────────────────────────────

fn parse_finite_f64(s: &str) -> Option<f64> {
    let v: f64 = s.trim().parse().ok()?;
    v.is_finite().then_some(v)
}

fn parse_ascii_u32(s: &str) -> Option<u32> {
    let t = s.trim();
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<u32>().ok()
}

fn parse_epsg_authority_str(low: &str) -> Option<u32> {
    let rest = low.strip_prefix("epsg")?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':')?;
    parse_ascii_u32(rest)
}

fn parse_short_utm_str(low: &str) -> Option<InputCrs> {
    let rest = low.strip_prefix("utm")?;
    let rest = rest.trim_start_matches([' ', '_', '-', ':']);
    if rest.len() < 2 {
        return None;
    }
    let last = rest.as_bytes()[rest.len() - 1] as char;
    let south = match last {
        'n' => false,
        's' => true,
        _ => return None,
    };
    let digits = rest[..rest.len() - 1].trim();
    let zone_u32 = parse_ascii_u32(digits)?;
    if (1..=60).contains(&zone_u32) {
        Some(InputCrs::Utm {
            zone: zone_u32 as u8,
            south,
        })
    } else {
        None
    }
}

/// Extract the top-level WKT keyword (e.g. `PROJCS`, `PROJCRS`, `GEOGCS`) and body inside `[...]`.
fn split_wkt_outer(wkt: &str) -> Option<(&str, &str)> {
    let open = wkt.find('[')?;
    let close = wkt.rfind(']')?;
    if close <= open {
        return None;
    }
    let keyword = wkt[..open].trim();
    let body = &wkt[open + 1..close];
    Some((keyword, body))
}

/// Split a WKT node body into top-level comma-separated children (respecting `[...]` and `"..."`).
fn split_wkt_children(body: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut in_quotes = false;
    let mut start = 0usize;
    let bytes = body.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => in_quotes = !in_quotes,
            b'[' if !in_quotes => depth += 1,
            b']' if !in_quotes => depth = depth.saturating_sub(1),
            b',' if !in_quotes && depth == 0 => {
                parts.push(body[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    if start <= body.len() {
        let tail = body[start..].trim();
        if !tail.is_empty() {
            parts.push(tail);
        }
    }
    parts
}

fn unquote_wkt(s: &str) -> &str {
    s.trim().trim_matches('"').trim()
}

/// Extract an EPSG code from top-level `AUTHORITY["EPSG","32631"]` or `ID["EPSG",32631]` children.
fn extract_top_level_wkt_epsg(children: &[&str]) -> Option<u32> {
    for child in children {
        let Some((kw, body)) = split_wkt_outer(child) else {
            continue;
        };
        if kw.eq_ignore_ascii_case("AUTHORITY") || kw.eq_ignore_ascii_case("ID") {
            let args = split_wkt_children(body);
            if args.len() >= 2 && unquote_wkt(args[0]).eq_ignore_ascii_case("EPSG") {
                if let Some(code) = parse_ascii_u32(unquote_wkt(args[1])) {
                    return Some(code);
                }
            }
        }
    }
    None
}

/// Collect `PARAMETER["name", value]` pairs from WKT1 top-level or WKT2 `CONVERSION[...]` children.
/// Returns `None` if any encountered numeric parameter is non-finite (`NaN`/`Inf`).
fn extract_wkt_parameters(children: &[&str]) -> Option<Vec<(String, f64)>> {
    let mut params = Vec::new();
    for child in children {
        let Some((kw, body)) = split_wkt_outer(child) else {
            continue;
        };
        if kw.eq_ignore_ascii_case("PARAMETER") {
            let args = split_wkt_children(body);
            if args.len() >= 2 {
                let name = unquote_wkt(args[0]).to_ascii_lowercase();
                let val = parse_finite_f64(unquote_wkt(args[1]))?;
                params.push((name, val));
            }
        } else if kw.eq_ignore_ascii_case("CONVERSION") {
            let sub = split_wkt_children(body);
            params.extend(extract_wkt_parameters(&sub)?);
        }
    }
    Some(params)
}

fn find_wkt_param(params: &[(String, f64)], names: &[&str]) -> Option<f64> {
    for (k, v) in params {
        if names.iter().any(|n| k == n) {
            return Some(*v);
        }
    }
    None
}

fn wkt_datum_is_wgs84_compatible(wkt_low: &str) -> bool {
    wkt_low.contains("wgs_1984")
        || wkt_low.contains("wgs 84")
        || wkt_low.contains("wgs84")
        || wkt_low.contains("world geodetic system 1984")
        || wkt_low.contains("grs 1980")
        || wkt_low.contains("grs_1980")
        || wkt_low.contains("nad83")
        || wkt_low.contains("etrs89")
}

fn parse_utm_from_title(title_low: &str) -> Option<InputCrs> {
    let idx = title_low.find("utm zone ")?;
    let rest = &title_low[idx + "utm zone ".len()..];
    let digits_end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if digits_end == 0 {
        return None;
    }
    let zone: u8 = rest[..digits_end].parse().ok()?;
    if !(1..=60).contains(&zone) {
        return None;
    }
    let hemi = rest[digits_end..].trim_start();
    let south = if hemi.starts_with('s') {
        true
    } else if hemi.starts_with('n') {
        false
    } else {
        return None;
    };
    Some(InputCrs::Utm { zone, south })
}

fn parse_wkt_crs(wkt: &str) -> Option<InputCrs> {
    let (kw, body) = split_wkt_outer(wkt)?;
    let kw_low = kw.to_ascii_lowercase();
    let wkt_low = wkt.to_ascii_lowercase();
    let children = split_wkt_children(body);
    let title_low = children
        .first()
        .map(|s| unquote_wkt(s).to_ascii_lowercase())
        .unwrap_or_default();

    // Geographic WKT — MUST reject derived/rotated geographic CRSs (e.g. WKT2 rotated pole
    // containing DERIVINGCONVERSION[...] or BASEGEOGCRS[...] or Pole rotation)!
    if matches!(kw_low.as_str(), "geogcs" | "geogcrs" | "geographiccrs") {
        let is_derived_or_rotated = children.iter().any(|c| {
            split_wkt_outer(c).is_some_and(|(ck, _)| {
                ck.eq_ignore_ascii_case("DERIVINGCONVERSION")
                    || ck.eq_ignore_ascii_case("BASEGEOGCRS")
                    || ck.eq_ignore_ascii_case("BASEGEODCRS")
            })
        }) || wkt_low.contains("derivingconversion")
            || wkt_low.contains("pole rotation")
            || wkt_low.contains("rotated_latitude_longitude")
            || title_low.contains("rotated");
        if is_derived_or_rotated {
            return None;
        }
        if let Some(code) = extract_top_level_wkt_epsg(&children) {
            return InputCrs::from_epsg(code);
        }
        return Some(InputCrs::Geographic);
    }

    // Projected WKT — NEVER fall back to Geographic!
    if matches!(kw_low.as_str(), "projcs" | "projcrs" | "projectedcrs") {
        // 1. Authoritative top-level EPSG code wins immediately (unknown EPSG -> None!)
        if let Some(code) = extract_top_level_wkt_epsg(&children) {
            return InputCrs::from_epsg(code);
        }

        // 2. Web Mercator WKT without EPSG code
        if title_low.contains("pseudo-mercator")
            || title_low.contains("pseudo mercator")
            || title_low.contains("web mercator")
            || wkt_low.contains("popular visualisation pseudo mercator")
            || wkt_low.contains("mercator_auxiliary_sphere")
        {
            return Some(InputCrs::WebMercator);
        }

        // 3. WGS84 UTM by title or Transverse_Mercator parameters
        if wkt_datum_is_wgs84_compatible(&wkt_low) {
            let params = extract_wkt_parameters(&children)?;
            if let Some(utm) = parse_utm_from_title(&title_low) {
                return Some(utm);
            }
            if wkt_low.contains("transverse_mercator") || wkt_low.contains("transverse mercator") {
                let lat0 = find_wkt_param(
                    &params,
                    &["latitude_of_origin", "latitude of natural origin"],
                )
                .unwrap_or(0.0);
                let lon0 = find_wkt_param(
                    &params,
                    &["central_meridian", "longitude of natural origin"],
                );
                let k0 =
                    find_wkt_param(&params, &["scale_factor", "scale factor at natural origin"])
                        .unwrap_or(1.0);
                let fe =
                    find_wkt_param(&params, &["false_easting", "false easting"]).unwrap_or(0.0);
                let fn_val =
                    find_wkt_param(&params, &["false_northing", "false northing"]).unwrap_or(0.0);
                if lat0.abs() < 1e-9
                    && (k0 - UTM_K0).abs() < 1e-7
                    && (fe - UTM_E0).abs() < 1e-3
                    && (fn_val.abs() < 1e-3 || (fn_val - UTM_N0_SOUTH).abs() < 1e-3)
                {
                    if let Some(cm) = lon0 {
                        let z_f = (cm + 183.0) / 6.0;
                        let z_r = z_f.round();
                        if (z_f - z_r).abs() < 1e-6 && (1.0..=60.0).contains(&z_r) {
                            return Some(InputCrs::Utm {
                                zone: z_r as u8,
                                south: fn_val > 1_000_000.0,
                            });
                        }
                    }
                }
            }

            // 4. Polar Stereographic WKT
            if title_low.contains("nsidc sea ice polar stereographic north") {
                return Some(InputCrs::EPSG_3413);
            }
            if title_low.contains("antarctic polar stereographic") {
                return Some(InputCrs::EPSG_3031);
            }
            if wkt_low.contains("polar_stereographic") || wkt_low.contains("polar stereographic") {
                let fe =
                    find_wkt_param(&params, &["false_easting", "false easting"]).unwrap_or(0.0);
                let fn_val =
                    find_wkt_param(&params, &["false_northing", "false northing"]).unwrap_or(0.0);
                let k0 =
                    find_wkt_param(&params, &["scale_factor", "scale factor at natural origin"]);
                if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                    return None;
                }
                if let Some(k) = k0 {
                    if (k - 1.0).abs() > 1e-9 {
                        return None;
                    }
                }
                let cm = find_wkt_param(
                    &params,
                    &[
                        "central_meridian",
                        "longitude of origin",
                        "straight_vertical_longitude_from_pole",
                    ],
                )
                .unwrap_or(0.0);
                let sp = find_wkt_param(
                    &params,
                    &[
                        "latitude_of_origin",
                        "standard_parallel_1",
                        "latitude of standard parallel",
                    ],
                )?;
                if sp.abs() > 0.0 && sp.abs() <= 90.0 {
                    return Some(InputCrs::PolarStereographic {
                        south: sp < 0.0,
                        central_meridian: cm,
                        standard_parallel: sp,
                    });
                }
            }
        }

        return None;
    }

    // Compound, Bound, Local, or unknown WKT -> reject cleanly
    None
}

fn parse_proj4_crs(proj_str: &str) -> Option<InputCrs> {
    let mut proj: Option<String> = None;
    let mut zone: Option<u8> = None;
    let mut south = false;
    let mut lat_0: Option<f64> = None;
    let mut lat_ts: Option<f64> = None;
    let mut lon_0: f64 = 0.0;
    let mut x_0: f64 = 0.0;
    let mut y_0: f64 = 0.0;
    let mut k_0: Option<f64> = None;
    let mut has_o_proj = false;
    let mut datum_ok = true;
    let mut has_explicit_ellps_or_datum = false;
    let mut is_sphere_nadgrids = false;
    let mut a_param: Option<f64> = None;
    let mut b_param: Option<f64> = None;
    let mut r_param: Option<f64> = None;
    let mut has_flattening_or_shift = false;

    for raw_tok in proj_str.split_whitespace() {
        let tok = raw_tok.trim_start_matches('+');
        if tok.is_empty() {
            continue;
        }
        if let Some((k, v)) = tok.split_once('=') {
            let kl = k.to_ascii_lowercase();
            let vl = v.to_ascii_lowercase();
            match kl.as_str() {
                "proj" => proj = Some(vl),
                "o_proj" => has_o_proj = true,
                "zone" => {
                    let z = parse_ascii_u32(&vl)?;
                    if !(1..=60).contains(&z) {
                        return None;
                    }
                    zone = Some(z as u8);
                }
                "lat_0" => lat_0 = Some(parse_finite_f64(&vl)?),
                "lat_ts" => lat_ts = Some(parse_finite_f64(&vl)?),
                "lon_0" => lon_0 = parse_finite_f64(&vl)?,
                "x_0" => x_0 = parse_finite_f64(&vl)?,
                "y_0" => y_0 = parse_finite_f64(&vl)?,
                "k" | "k_0" => k_0 = Some(parse_finite_f64(&vl)?),
                "a" => a_param = Some(parse_finite_f64(&vl)?),
                "b" => b_param = Some(parse_finite_f64(&vl)?),
                "r" => r_param = Some(parse_finite_f64(&vl)?),
                "rf" | "f" | "e" | "es" | "towgs84" | "pm" => {
                    has_flattening_or_shift = true;
                }
                "datum" => {
                    has_explicit_ellps_or_datum = true;
                    if !matches!(vl.as_str(), "wgs84" | "nad83" | "etrs89") {
                        datum_ok = false;
                    }
                }
                "ellps" => {
                    has_explicit_ellps_or_datum = true;
                    if !matches!(vl.as_str(), "wgs84" | "grs80") {
                        datum_ok = false;
                    }
                }
                "nadgrids" => {
                    if vl == "@null" {
                        is_sphere_nadgrids = true;
                    } else {
                        has_flattening_or_shift = true;
                    }
                }
                "units" => {
                    if vl != "m" {
                        return None;
                    }
                }
                _ => {}
            }
        } else if tok.eq_ignore_ascii_case("south") {
            south = true;
        }
    }

    if has_o_proj || has_flattening_or_shift {
        return None;
    }

    let custom_radii = a_param.is_some() || b_param.is_some() || r_param.is_some();

    match proj.as_deref()? {
        "longlat" | "latlong" => {
            if !datum_ok || custom_radii {
                return None;
            }
            Some(InputCrs::Geographic)
        }
        "utm" => {
            if !datum_ok || custom_radii || x_0.abs() > 1e-3 || y_0.abs() > 1e-3 {
                return None;
            }
            if let Some(k) = k_0 {
                if (k - UTM_K0).abs() > 1e-7 {
                    return None;
                }
            }
            let z = zone?;
            (1..=60)
                .contains(&z)
                .then_some(InputCrs::Utm { zone: z, south })
        }
        "merc" => {
            // Strictly distinguish spherical Web Mercator (EPSG:3857) from ellipsoidal Mercator
            // (e.g. `+proj=merc +datum=WGS84 +units=m`, EPSG:3395, which differs by >40 km at 70 deg!).
            if x_0.abs() > 1e-3 || y_0.abs() > 1e-3 || lon_0.abs() > 1e-9 {
                return None;
            }
            if let Some(lts) = lat_ts {
                if lts.abs() > 1e-9 {
                    return None;
                }
            }
            if let Some(k) = k_0 {
                if (k - 1.0).abs() > 1e-9 {
                    return None;
                }
            }
            let explicit_wgs84_sphere = match (a_param, b_param, r_param) {
                (Some(a), Some(b), None) => (a - WGS84_A).abs() < 1.0 && (b - WGS84_A).abs() < 1.0,
                (None, None, Some(r)) => !has_explicit_ellps_or_datum && (r - WGS84_A).abs() < 1.0,
                _ => false,
            };
            // Only accept WebMercator when explicitly spherical (a=b=6378137 or R=6378137);
            // reject ellipsoidal `+proj=merc +datum=WGS84` so it delegates to pyproj!
            let _ = is_sphere_nadgrids;
            explicit_wgs84_sphere.then_some(InputCrs::WebMercator)
        }
        "stere" => {
            if !datum_ok || custom_radii || x_0.abs() > 1e-3 || y_0.abs() > 1e-3 {
                return None;
            }
            // Reject non-unit scale factor (e.g. UPS `+k=0.994`) so it delegates cleanly to pyproj!
            if let Some(k) = k_0 {
                if (k - 1.0).abs() > 1e-9 {
                    return None;
                }
            }
            let l0 = lat_0?;
            if (l0.abs() - 90.0).abs() > 1e-6 {
                return None;
            }
            let is_south = l0 < 0.0;
            let sp = lat_ts.unwrap_or(l0);
            let crs = InputCrs::PolarStereographic {
                south: is_south,
                central_meridian: lon_0,
                standard_parallel: sp,
            };
            crs.is_valid().then_some(crs)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authoritative_wgs84_reference_coordinates_match_sub_millimeter() {
        // Authoritative PROJ / pyproj 3.7.1 WGS84 reference coordinates
        let cases: &[(&str, InputCrs, f64, f64, f64, f64)] = &[
            (
                "Eiffel Tower (UTM 31N)",
                InputCrs::from_epsg(32631).unwrap(),
                2.294481,
                48.858370,
                448_250.576_820,
                5_411_951.588_030,
            ),
            (
                "London (UTM 30N)",
                InputCrs::from_epsg(32630).unwrap(),
                -0.127758,
                51.507351,
                699_319.362_287,
                5_710_158.424_592,
            ),
            (
                "Sydney Opera House (UTM 56S)",
                InputCrs::from_epsg(32756).unwrap(),
                151.215297,
                -33.856784,
                334_900.261_292,
                6_252_290.522_406,
            ),
            (
                "Equator Zone 1N",
                InputCrs::from_epsg(32601).unwrap(),
                -177.0,
                0.0,
                500_000.0,
                0.0,
            ),
            (
                "High North Tromso (UTM 33N)",
                InputCrs::from_epsg(32633).unwrap(),
                18.955324,
                69.649205,
                653_422.081_360,
                7_731_721.699_846,
            ),
            (
                "New York (WebMercator)",
                InputCrs::from_epsg(3857).unwrap(),
                -74.0060,
                40.7128,
                -8_238_310.235_647,
                4_970_071.579_142,
            ),
            (
                "Greenland Summit (EPSG:3413)",
                InputCrs::from_epsg(3413).unwrap(),
                -38.46,
                72.58,
                216_534.546_403,
                -1_888_774.828_224,
            ),
            (
                "North Pole (EPSG:3413)",
                InputCrs::from_epsg(3413).unwrap(),
                -45.0,
                90.0,
                0.0,
                0.0,
            ),
            (
                "McMurdo Station (EPSG:3031)",
                InputCrs::from_epsg(3031).unwrap(),
                166.6667,
                -77.8419,
                305_746.584_092,
                -1_290_049.621_049,
            ),
            (
                "South Pole (EPSG:3031)",
                InputCrs::from_epsg(3031).unwrap(),
                0.0,
                -90.0,
                0.0,
                0.0,
            ),
        ];

        for &(name, crs, lon, lat, exp_x, exp_y) in cases {
            let (x, y) = crs
                .forward(lon, lat)
                .unwrap_or_else(|| panic!("{name}: forward returned None"));
            let err_m = (x - exp_x).hypot(y - exp_y);
            assert!(
                err_m < 1e-3,
                "{name}: forward error {err_m:.6} m >= 1 mm (got ({x:.6}, {y:.6}), expected ({exp_x:.6}, {exp_y:.6}))"
            );

            let (rt_lon, rt_lat) = crs
                .inverse(x, y)
                .unwrap_or_else(|| panic!("{name}: inverse returned None"));
            let lat_err = (rt_lat - lat).abs();
            assert!(
                lat_err < 1e-8,
                "{name}: inverse lat error {lat_err:.3e} deg"
            );
            if lat.abs() < 89.999 {
                let lon_err = wrap_lon_180(rt_lon - lon).abs();
                assert!(
                    lon_err < 1e-8,
                    "{name}: inverse lon error {lon_err:.3e} deg"
                );
            }
        }
    }

    #[test]
    fn utm_rejects_opposite_hemisphere_and_roundtrips_all_60_zones() {
        let utm31n = InputCrs::Utm {
            zone: 31,
            south: false,
        };
        // Opposite side of Earth (lon = -177 is 180 deg from lon0 = +3) must return None!
        assert!(utm31n.forward(-177.0, 48.0).is_none());
        assert!(utm31n.forward(100.0, 0.0).is_none());

        for zone in 1..=60u8 {
            let lon0 = (zone as f64) * 6.0 - 183.0;
            for south in [false, true] {
                let crs = InputCrs::Utm { zone, south };
                let lat = if south { -42.5 } else { 52.3 };
                for dlon in [-2.8, 0.0, 2.8] {
                    let lon = wrap_lon_180(lon0 + dlon);
                    let (x, y) = crs.forward(lon, lat).unwrap();
                    let (lon2, lat2) = crs.inverse(x, y).unwrap();
                    assert!(
                        wrap_lon_180(lon2 - lon).abs() < 1e-9,
                        "zone {zone} south={south} lon roundtrip failed"
                    );
                    assert!(
                        (lat2 - lat).abs() < 1e-9,
                        "zone {zone} south={south} lat roundtrip failed"
                    );
                }
            }
        }
    }

    #[test]
    fn parse_epsg_wkt_proj4_and_rejects_unknown_projected() {
        assert_eq!(InputCrs::parse("EPSG:4326"), Some(InputCrs::Geographic));
        assert_eq!(InputCrs::parse("CRS:84"), Some(InputCrs::Geographic));
        assert_eq!(InputCrs::parse("epsg:3857"), Some(InputCrs::WebMercator));
        assert_eq!(
            InputCrs::parse("EPSG:32631"),
            Some(InputCrs::Utm {
                zone: 31,
                south: false
            })
        );
        assert_eq!(
            InputCrs::parse("EPSG:32756"),
            Some(InputCrs::Utm {
                zone: 56,
                south: true
            })
        );
        assert_eq!(InputCrs::parse("EPSG:3413"), Some(InputCrs::EPSG_3413));
        assert_eq!(InputCrs::parse("EPSG:3031"), Some(InputCrs::EPSG_3031));

        // WKT1 UTM 31N with nested GEOGCS EPSG:4326
        let utm_wkt = r#"PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Transverse_Mercator"],AUTHORITY["EPSG","32631"]]"#;
        assert_eq!(
            InputCrs::parse(utm_wkt),
            Some(InputCrs::Utm {
                zone: 31,
                south: false
            })
        );

        // WKT2 with ID["EPSG",3031]
        let wkt2_3031 = r#"PROJCRS["WGS 84 / Antarctic Polar Stereographic",BASEGEOGCRS["WGS 84",ID["EPSG",4326]],ID["EPSG",3031]]"#;
        assert_eq!(InputCrs::parse(wkt2_3031), Some(InputCrs::EPSG_3031));

        // Unknown projected WKT containing nested GEOGCS["WGS 84", AUTHORITY["EPSG","4326"]] MUST return None!
        let lcc_wkt = r#"PROJCS["RGF93 / Lambert-93",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","2154"]]"#;
        assert_eq!(InputCrs::parse(lcc_wkt), None);

        // Unknown projected EPSG codes and CF rotated pole MUST return None!
        assert_eq!(InputCrs::parse("EPSG:2154"), None);
        assert_eq!(InputCrs::parse("EPSG:5070"), None);
        assert_eq!(InputCrs::parse("EPSG:2056"), None);
        assert_eq!(InputCrs::parse("rotated_latitude_longitude"), None);
        assert_eq!(InputCrs::parse(""), None);

        // PROJ4 strings
        assert_eq!(
            InputCrs::parse("+proj=utm +zone=31 +datum=WGS84 +units=m +no_defs"),
            Some(InputCrs::Utm {
                zone: 31,
                south: false
            })
        );
        assert_eq!(
            InputCrs::parse("+proj=utm +zone=56 +south +datum=WGS84 +units=m"),
            Some(InputCrs::Utm {
                zone: 56,
                south: true
            })
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=merc +a=6378137 +b=6378137 +lat_ts=0 +lon_0=0 +x_0=0 +y_0=0 +nadgrids=@null +units=m +no_defs"
            ),
            Some(InputCrs::WebMercator)
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
            ),
            Some(InputCrs::EPSG_3413)
        );
        // PROJ4 with non-zero false easting or unsupported projection returns None
        assert_eq!(
            InputCrs::parse(
                "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +x_0=100000 +y_0=0 +datum=WGS84"
            ),
            None
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=lcc +lat_1=49 +lat_2=44 +lat_0=46.5 +lon_0=3 +x_0=700000 +y_0=6600000"
            ),
            None
        );

        // Canonical roundtrip for custom Polar Stereographic
        let custom_ps = InputCrs::PolarStereographic {
            south: false,
            central_meridian: 10.0,
            standard_parallel: 60.0,
        };
        assert_eq!(
            InputCrs::parse(&custom_ps.canonical_name()),
            Some(custom_ps)
        );

        // Regression tests for Astra audit blockers #3, #4, and minor #1:
        // 1. Ellipsoidal Mercator (EPSG:3395) MUST NOT match spherical WebMercator (EPSG:3857)
        assert_eq!(InputCrs::parse("+proj=merc +datum=WGS84 +units=m"), None);
        // 2. Polar stereographic with scale factor k != 1 (UPS) MUST NOT drop k
        assert_eq!(
            InputCrs::parse("+proj=stere +lat_0=90 +lon_0=0 +k=0.994 +datum=WGS84"),
            None
        );
        // 3. Non-finite parameters MUST be rejected
        assert_eq!(
            InputCrs::parse("+proj=merc +a=6378137 +b=6378137 +lon_0=nan"),
            None
        );
        assert_eq!(InputCrs::parse("+proj=utm +zone=32 +x_0=NaN"), None);
        assert_eq!(InputCrs::parse("+proj=stere +lat_0=NaN +lat_ts=70"), None);
        assert_eq!(InputCrs::parse("+proj=utm +zone=32 +y_0=inf"), None);
        // 4. Rotated-pole WKT2 derived GEOGCRS MUST NOT silently match Geographic
        let rot_wkt2 = r#"GEOGCRS["undefined",BASEGEOGCRS["undefined",DATUM["WGS 84"]],DERIVINGCONVERSION["Pole rotation (netCDF CF convention)",METHOD["Pole rotation (netCDF CF convention)"]]]"#;
        assert_eq!(InputCrs::parse(rot_wkt2), None);
        // 5. Malformed EPSG codes with leading '+' or decimal suffix MUST be rejected
        assert_eq!(InputCrs::parse("EPSG:+4326"), None);
        assert_eq!(InputCrs::parse("EPSG:4326.1"), None);
    }

    #[test]
    fn batch_transform_and_serde_roundtrip() {
        let crs = InputCrs::Utm {
            zone: 31,
            south: false,
        };
        let (xs, ys) = crs.transform_points_from_wgs84(&[2.294481, 3.0], &[48.858370, 45.0]);
        let (lons, lats) = crs.transform_points_to_wgs84(&xs, &ys);
        assert!((lons[0] - 2.294481).abs() < 1e-8);
        assert!((lats[0] - 48.858370).abs() < 1e-8);
        assert!((lons[1] - 3.0).abs() < 1e-8);
        assert!((lats[1] - 45.0).abs() < 1e-8);

        let json = serde_json::to_string(&crs).unwrap();
        let parsed: InputCrs = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, crs);
    }
}
