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
//! - [`InputCrs::LambertAzimuthalEqualArea`]: WGS84 ellipsoidal LAEA (e.g. `EPSG:3035` Europe)
//! - [`InputCrs::AlbersEqualArea`]: WGS84 ellipsoidal Albers Equal-Area Conic (e.g. `EPSG:5070` CONUS)
//! - [`InputCrs::LambertConformalConic`]: WGS84 ellipsoidal LCC 1SP/2SP (e.g. `EPSG:2154`, `EPSG:3347`)
//! - [`InputCrs::TransverseMercator`]: WGS84 ellipsoidal general Transverse Mercator (e.g. `EPSG:27700`)
//! - [`InputCrs::RotatedPole`]: CF-Convention `rotated_latitude_longitude` (e.g. EURO-CORDEX)
//! - [`InputCrs::Geostationary`]: WGS84 ellipsoidal GOES-R (`sweep_x = true`) & Meteosat SEVIRI (`sweep_x = false`)
//! - [`InputCrs::EaseGrid2North`], [`InputCrs::EaseGrid2South`], [`InputCrs::EaseGrid2Global`]:
//!   NSIDC EASE-Grid 2.0 (`EPSG:6931`, `EPSG:6932`, `EPSG:6933`)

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
pub(super) const WGS84_N: f64 = WGS84_F / (2.0 - WGS84_F);

/// UTM central scale factor.
pub(super) const UTM_K0: f64 = 0.9996;
/// UTM false easting (meters).
pub(super) const UTM_E0: f64 = 500_000.0;
/// UTM false northing for southern hemisphere (meters).
pub(super) const UTM_N0_SOUTH: f64 = 10_000_000.0;

/// Maximum longitude offset from UTM central meridian accepted by `forward()` (degrees).
/// Prevents opposite-hemisphere wraparound from ghost-sampling into a UTM raster footprint.
pub(super) const UTM_MAX_DLON_DEG: f64 = 75.0;

/// Geographic EPSG codes treated as WGS84-compatible lon/lat degrees.
pub(super) const GEOGRAPHIC_EPSG_CODES: &[u32] = &[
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
    /// WGS84 ellipsoidal Lambert Azimuthal Equal-Area (e.g. `EPSG:3035` ETRS89-LAEA Europe).
    LambertAzimuthalEqualArea {
        lon0: f64,
        lat0: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// WGS84 ellipsoidal Albers Equal-Area Conic (e.g. `EPSG:5070` CONUS Albers).
    AlbersEqualArea {
        lon0: f64,
        lat0: f64,
        lat1: f64,
        lat2: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// WGS84 ellipsoidal Lambert Conformal Conic 1SP/2SP (e.g. `EPSG:2154`, `EPSG:3347`).
    LambertConformalConic {
        lon0: f64,
        lat0: f64,
        lat1: f64,
        lat2: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// WGS84 ellipsoidal general Transverse Mercator (e.g. `EPSG:27700` British National Grid).
    TransverseMercator {
        lon0: f64,
        lat0: f64,
        k0: f64,
        false_easting: f64,
        false_northing: f64,
    },
    /// CF-Convention rotated pole geographic CRS (`rotated_latitude_longitude`, e.g. EURO-CORDEX).
    ///
    /// Coordinates `(x, y)` are rotated longitude and rotated latitude `(rlon, rlat)` in degrees.
    RotatedPole {
        pole_lon_deg: f64,
        pole_lat_deg: f64,
        north_pole_lon_deg: f64,
    },
    /// WGS84 ellipsoidal Geostationary Satellite projection (GOES-R `sweep_x = true`, Meteosat SEVIRI `sweep_x = false`).
    ///
    /// Coordinates `(x, y)` are scanning-angle meters `height_m * angle_rad`.
    Geostationary {
        lon0_deg: f64,
        height_m: f64,
        sweep_x: bool,
    },
    /// NSIDC EASE-Grid 2.0 North (`EPSG:6931`, WGS84 ellipsoidal North Polar LAEA).
    EaseGrid2North,
    /// NSIDC EASE-Grid 2.0 South (`EPSG:6932`, WGS84 ellipsoidal South Polar LAEA).
    EaseGrid2South,
    /// NSIDC EASE-Grid 2.0 Global (`EPSG:6933`, WGS84 ellipsoidal Cylindrical Equal-Area, `lat_ts = 30°`).
    EaseGrid2Global,
}

/// Precomputed Karney (2011) / Krüger 6th-order Transverse Mercator constants for WGS84.
pub(super) struct UtmConstants {
    a_rect: f64,
    pub(super) alpha: [f64; 6],
    pub(super) beta: [f64; 6],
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

pub(super) const UTM_CONST: UtmConstants = utm_constants();

/// Complex Clenshaw summation for `sum_{j=1..=6} coeffs[j-1] * sin(2 * j * (xi + i * eta))`.
#[inline]
pub(super) fn clenshaw_sin_complex(coeffs: &[f64; 6], xi: f64, eta: f64) -> (f64, f64) {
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
pub(super) fn wrap_lon_180(lon: f64) -> f64 {
    let mut d = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if d <= -180.0 && lon > 0.0 {
        d = 180.0;
    }
    d
}

#[inline]
pub(super) fn canonical_f64_bits(v: f64) -> u64 {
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
pub(super) fn polar_stereo_t(phi: f64) -> f64 {
    let sin_phi = phi.sin();
    let e_sin = WGS84_E * sin_phi;
    let term = ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * WGS84_E);
    (FRAC_PI_4 - 0.5 * phi).tan() / term
}

/// Ellipsoidal `m(phi) = cos(phi) / sqrt(1 - e^2 * sin^2(phi))`.
#[inline]
pub(super) fn polar_stereo_m(phi: f64) -> f64 {
    let (sin_phi, cos_phi) = phi.sin_cos();
    cos_phi / (1.0 - WGS84_E2 * sin_phi * sin_phi).sqrt()
}

/// Radius scaling factor `rho_scale` for ellipsoidal Polar Stereographic with standard parallel `|lat_ts|`.
#[inline]
pub(super) fn polar_stereo_rho_scale(standard_parallel_deg: f64) -> f64 {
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
pub(super) fn conformal_to_geodetic_lat(chi: f64) -> f64 {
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

mod identity;
mod math_conic;
mod math_misc;
mod math_tmerc_laea;
mod methods;
mod parse_cf;
mod parse_proj4;
mod parse_wkt;
#[cfg(test)]
mod tests;
mod transform;

pub(crate) use math_misc::inverse_project_geojson_geometry;
