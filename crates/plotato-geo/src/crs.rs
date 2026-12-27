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

    /// ETRS89-LAEA Europe (`EPSG:3035`).
    pub const EPSG_3035: Self = Self::LambertAzimuthalEqualArea {
        lon0: 10.0,
        lat0: 52.0,
        false_easting: 4_321_000.0,
        false_northing: 3_210_000.0,
    };

    /// NAD83 / Conus Albers (`EPSG:5070`).
    pub const EPSG_5070: Self = Self::AlbersEqualArea {
        lon0: -96.0,
        lat0: 23.0,
        lat1: 29.5,
        lat2: 45.5,
        false_easting: 0.0,
        false_northing: 0.0,
    };

    /// RGF93 / Lambert-93 France (`EPSG:2154`).
    pub const EPSG_2154: Self = Self::LambertConformalConic {
        lon0: 3.0,
        lat0: 46.5,
        lat1: 44.0,
        lat2: 49.0,
        k0: 1.0,
        false_easting: 700_000.0,
        false_northing: 6_600_000.0,
    };

    /// NAD83 / Statistics Canada Lambert (`EPSG:3347`).
    pub const EPSG_3347: Self = Self::LambertConformalConic {
        lon0: -91.866_666_666_666_66,
        lat0: 63.390_675,
        lat1: 49.0,
        lat2: 77.0,
        k0: 1.0,
        false_easting: 6_200_000.0,
        false_northing: 3_000_000.0,
    };

    /// OSGB36 / British National Grid (`EPSG:27700`, evaluated on WGS84 ellipsoid).
    pub const EPSG_27700: Self = Self::TransverseMercator {
        lon0: -2.0,
        lat0: 49.0,
        k0: 0.999_601_271_7,
        false_easting: 400_000.0,
        false_northing: -100_000.0,
    };

    /// EURO-CORDEX standard rotated-pole grid (`pole_lon = -162.0°`, `pole_lat = 39.25°`).
    pub const EURO_CORDEX: Self = Self::RotatedPole {
        pole_lon_deg: -162.0,
        pole_lat_deg: 39.25,
        north_pole_lon_deg: 0.0,
    };

    /// GOES-16 / GOES-East geostationary fixed grid (`lon0 = -75.0°`, `h = 35_786_023 m`, `sweep_x = true`).
    pub const GOES_EAST: Self = Self::Geostationary {
        lon0_deg: -75.0,
        height_m: 35_786_023.0,
        sweep_x: true,
    };

    /// GOES-18 / GOES-West geostationary fixed grid (`lon0 = -137.0°`, `h = 35_786_023 m`, `sweep_x = true`).
    pub const GOES_WEST: Self = Self::Geostationary {
        lon0_deg: -137.0,
        height_m: 35_786_023.0,
        sweep_x: true,
    };

    /// Meteosat SEVIRI geostationary fixed grid (`lon0 = 0.0°`, `h = 35_785_831 m`, `sweep_x = false`).
    pub const METEOSAT_SEVIRI: Self = Self::Geostationary {
        lon0_deg: 0.0,
        height_m: 35_785_831.0,
        sweep_x: false,
    };

    /// NSIDC EASE-Grid 2.0 North (`EPSG:6931`).
    pub const EPSG_6931: Self = Self::EaseGrid2North;

    /// NSIDC EASE-Grid 2.0 South (`EPSG:6932`).
    pub const EPSG_6932: Self = Self::EaseGrid2South;

    /// NSIDC EASE-Grid 2.0 Global (`EPSG:6933`).
    pub const EPSG_6933: Self = Self::EaseGrid2Global;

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
            3035 => Some(Self::EPSG_3035),
            5070 => Some(Self::EPSG_5070),
            2154 => Some(Self::EPSG_2154),
            3347 => Some(Self::EPSG_3347),
            27700 => Some(Self::EPSG_27700),
            6931 => Some(Self::EaseGrid2North),
            6932 => Some(Self::EaseGrid2South),
            6933 => Some(Self::EaseGrid2Global),
            _ => None,
        }
    }

    /// Parse a CF-Convention `grid_mapping` attribute dictionary into a built-in [`InputCrs`].
    ///
    /// Supports `rotated_latitude_longitude`, `geostationary`, `lambert_azimuthal_equal_area`,
    /// `lambert_cylindrical_equal_area` (EASE-Grid 2.0 Global), `albers_conical_equal_area`,
    /// `lambert_conformal_conic`, `transverse_mercator`, `polar_stereographic`, `mercator`
    /// (spherical Web Mercator), and `latitude_longitude`.
    pub fn from_cf_grid_mapping(mapping: &serde_json::Value) -> Option<Self> {
        parse_cf_grid_mapping(mapping)
    }

    /// Parse an ESRI or OGC WKT1 / WKT2 CRS definition string into a built-in [`InputCrs`].
    ///
    /// Recognizes top-level `AUTHORITY`/`ID` EPSG codes as well as `PROJECTION` / `METHOD`
    /// and `PARAMETER` blocks for LAEA, Albers Equal-Area, Lambert Conformal Conic (1SP/2SP),
    /// Transverse Mercator / UTM, Web Mercator, Polar Stereographic, and geographic WGS84.
    pub fn from_wkt(wkt: &str) -> Option<Self> {
        let trimmed = wkt.trim();
        if trimmed.is_empty() || !trimmed.contains('[') || !trimmed.contains(']') {
            return None;
        }
        parse_wkt_crs(trimmed)
    }

    /// Parse a CRS string (EPSG code, WKT1/WKT2, PROJ4 string, or short alias) into a built-in [`InputCrs`].
    ///
    /// Strictly returns `None` for unknown projected CRSs (such as `EPSG:2056`,
    /// `rotated_latitude_longitude`, or malformed/unknown `PROJCS`/`PROJCRS` WKT strings)
    /// rather than falsely matching [`InputCrs::Geographic`].
    pub fn parse(crs_str: &str) -> Option<Self> {
        let trimmed = crs_str.trim();
        if trimmed.is_empty() {
            return None;
        }
        let low = trimmed.to_ascii_lowercase();

        // 1. Canonical internal formats: POLAR_STEREO / LAEA / AEA / LCC / TMERC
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
                let cm = parse_finite_f64(parts[1])?;
                let sp = parse_finite_f64(parts[2])?;
                let crs = Self::PolarStereographic {
                    south,
                    central_meridian: cm,
                    standard_parallel: sp,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }
        if let Some(rest) = trimmed
            .strip_prefix("LAEA:")
            .or_else(|| trimmed.strip_prefix("laea:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 4 {
                let crs = Self::LambertAzimuthalEqualArea {
                    lon0: parse_finite_f64(parts[0])?,
                    lat0: parse_finite_f64(parts[1])?,
                    false_easting: parse_finite_f64(parts[2])?,
                    false_northing: parse_finite_f64(parts[3])?,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }
        if let Some(rest) = trimmed
            .strip_prefix("AEA:")
            .or_else(|| trimmed.strip_prefix("aea:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 6 {
                let crs = Self::AlbersEqualArea {
                    lon0: parse_finite_f64(parts[0])?,
                    lat0: parse_finite_f64(parts[1])?,
                    lat1: parse_finite_f64(parts[2])?,
                    lat2: parse_finite_f64(parts[3])?,
                    false_easting: parse_finite_f64(parts[4])?,
                    false_northing: parse_finite_f64(parts[5])?,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }
        if let Some(rest) = trimmed
            .strip_prefix("LCC:")
            .or_else(|| trimmed.strip_prefix("lcc:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 7 {
                let crs = Self::LambertConformalConic {
                    lon0: parse_finite_f64(parts[0])?,
                    lat0: parse_finite_f64(parts[1])?,
                    lat1: parse_finite_f64(parts[2])?,
                    lat2: parse_finite_f64(parts[3])?,
                    k0: parse_finite_f64(parts[4])?,
                    false_easting: parse_finite_f64(parts[5])?,
                    false_northing: parse_finite_f64(parts[6])?,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }
        if let Some(rest) = trimmed
            .strip_prefix("TMERC:")
            .or_else(|| trimmed.strip_prefix("tmerc:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 5 {
                let crs = Self::TransverseMercator {
                    lon0: parse_finite_f64(parts[0])?,
                    lat0: parse_finite_f64(parts[1])?,
                    k0: parse_finite_f64(parts[2])?,
                    false_easting: parse_finite_f64(parts[3])?,
                    false_northing: parse_finite_f64(parts[4])?,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }
        if let Some(rest) = trimmed
            .strip_prefix("ROTATED_POLE:")
            .or_else(|| trimmed.strip_prefix("rotated_pole:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 3 {
                let crs = Self::RotatedPole {
                    pole_lon_deg: parse_finite_f64(parts[0])?,
                    pole_lat_deg: parse_finite_f64(parts[1])?,
                    north_pole_lon_deg: parse_finite_f64(parts[2])?,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }
        if let Some(rest) = trimmed
            .strip_prefix("GEOS:")
            .or_else(|| trimmed.strip_prefix("geos:"))
        {
            let parts: Vec<&str> = rest.split(':').collect();
            if parts.len() == 3 {
                let sweep_x = match parts[0].trim().to_ascii_uppercase().as_str() {
                    "X" => true,
                    "Y" => false,
                    _ => return None,
                };
                let crs = Self::Geostationary {
                    lon0_deg: parse_finite_f64(parts[1])?,
                    height_m: parse_finite_f64(parts[2])?,
                    sweep_x,
                };
                return crs.is_valid().then_some(crs);
            }
            return None;
        }

        // 2. WKT1 / WKT2 strings (contain `[` and `]`)
        if trimmed.contains('[') && trimmed.contains(']') {
            return Self::from_wkt(trimmed);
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
        if matches!(low.as_str(), "euro_cordex" | "euro-cordex") {
            return Some(Self::EURO_CORDEX);
        }
        if matches!(
            low.as_str(),
            "ease2_north" | "ease_grid_2_north" | "ease_grid_2.0_north"
        ) {
            return Some(Self::EaseGrid2North);
        }
        if matches!(
            low.as_str(),
            "ease2_south" | "ease_grid_2_south" | "ease_grid_2.0_south"
        ) {
            return Some(Self::EaseGrid2South);
        }
        if matches!(
            low.as_str(),
            "ease2_global" | "ease_grid_2_global" | "ease_grid_2.0_global"
        ) {
            return Some(Self::EaseGrid2Global);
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
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => {
                lon0.is_finite()
                    && lat0.is_finite()
                    && lat0.abs() <= 90.0
                    && false_easting.is_finite()
                    && false_northing.is_finite()
            }
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => {
                lon0.is_finite()
                    && lat0.is_finite()
                    && lat1.is_finite()
                    && lat2.is_finite()
                    && lat0.abs() <= 90.0
                    && lat1.abs() < 90.0
                    && lat2.abs() < 90.0
                    && (lat1 + lat2).abs() > 1e-6
                    && false_easting.is_finite()
                    && false_northing.is_finite()
            }
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => {
                lon0.is_finite()
                    && lat0.is_finite()
                    && lat1.is_finite()
                    && lat2.is_finite()
                    && k0.is_finite()
                    && k0 > 0.0
                    && lat0.abs() <= 90.0
                    && lat1.abs() < 90.0
                    && lat2.abs() < 90.0
                    && (lat1 + lat2).abs() > 1e-6
                    && false_easting.is_finite()
                    && false_northing.is_finite()
            }
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => {
                lon0.is_finite()
                    && lat0.is_finite()
                    && lat0.abs() <= 90.0
                    && k0.is_finite()
                    && k0 > 0.0
                    && false_easting.is_finite()
                    && false_northing.is_finite()
            }
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => {
                pole_lon_deg.is_finite()
                    && pole_lat_deg.is_finite()
                    && pole_lat_deg.abs() <= 90.0
                    && north_pole_lon_deg.is_finite()
            }
            Self::Geostationary {
                lon0_deg, height_m, ..
            } => lon0_deg.is_finite() && height_m.is_finite() && height_m > 0.0,
            Self::EaseGrid2North | Self::EaseGrid2South | Self::EaseGrid2Global => true,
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
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => {
                if (lon0 - 10.0).abs() < 1e-9
                    && (lat0 - 52.0).abs() < 1e-9
                    && (false_easting - 4_321_000.0).abs() < 1e-6
                    && (false_northing - 3_210_000.0).abs() < 1e-6
                {
                    "EPSG:3035".to_string()
                } else {
                    format!("LAEA:{lon0:.9}:{lat0:.9}:{false_easting:.6}:{false_northing:.6}")
                }
            }
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => {
                if (lon0 - (-96.0)).abs() < 1e-9
                    && (lat0 - 23.0).abs() < 1e-9
                    && (((lat1 - 29.5).abs() < 1e-9 && (lat2 - 45.5).abs() < 1e-9)
                        || ((lat1 - 45.5).abs() < 1e-9 && (lat2 - 29.5).abs() < 1e-9))
                    && false_easting.abs() < 1e-6
                    && false_northing.abs() < 1e-6
                {
                    "EPSG:5070".to_string()
                } else {
                    format!(
                        "AEA:{lon0:.9}:{lat0:.9}:{lat1:.9}:{lat2:.9}:{false_easting:.6}:{false_northing:.6}"
                    )
                }
            }
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => {
                if (lon0 - 3.0).abs() < 1e-9
                    && (lat0 - 46.5).abs() < 1e-9
                    && (((lat1 - 44.0).abs() < 1e-9 && (lat2 - 49.0).abs() < 1e-9)
                        || ((lat1 - 49.0).abs() < 1e-9 && (lat2 - 44.0).abs() < 1e-9))
                    && (k0 - 1.0).abs() < 1e-9
                    && (false_easting - 700_000.0).abs() < 1e-6
                    && (false_northing - 6_600_000.0).abs() < 1e-6
                {
                    "EPSG:2154".to_string()
                } else if (lon0 - (-91.866_666_666_666_66)).abs() < 1e-7
                    && (lat0 - 63.390_675).abs() < 1e-7
                    && (((lat1 - 49.0).abs() < 1e-9 && (lat2 - 77.0).abs() < 1e-9)
                        || ((lat1 - 77.0).abs() < 1e-9 && (lat2 - 49.0).abs() < 1e-9))
                    && (k0 - 1.0).abs() < 1e-9
                    && (false_easting - 6_200_000.0).abs() < 1e-6
                    && (false_northing - 3_000_000.0).abs() < 1e-6
                {
                    "EPSG:3347".to_string()
                } else {
                    format!(
                        "LCC:{lon0:.9}:{lat0:.9}:{lat1:.9}:{lat2:.9}:{k0:.10}:{false_easting:.6}:{false_northing:.6}"
                    )
                }
            }
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => {
                if (lon0 - (-2.0)).abs() < 1e-9
                    && (lat0 - 49.0).abs() < 1e-9
                    && (k0 - 0.999_601_271_7).abs() < 1e-10
                    && (false_easting - 400_000.0).abs() < 1e-6
                    && (false_northing - (-100_000.0)).abs() < 1e-6
                {
                    "EPSG:27700".to_string()
                } else {
                    format!(
                        "TMERC:{lon0:.9}:{lat0:.9}:{k0:.10}:{false_easting:.6}:{false_northing:.6}"
                    )
                }
            }
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => {
                format!("ROTATED_POLE:{pole_lon_deg:.9}:{pole_lat_deg:.9}:{north_pole_lon_deg:.9}")
            }
            Self::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            } => {
                let sweep = if sweep_x { 'X' } else { 'Y' };
                format!("GEOS:{sweep}:{lon0_deg:.9}:{height_m:.6}")
            }
            Self::EaseGrid2North => "EPSG:6931".to_string(),
            Self::EaseGrid2South => "EPSG:6932".to_string(),
            Self::EaseGrid2Global => "EPSG:6933".to_string(),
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
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => {
                4u8.hash(hasher);
                canonical_f64_bits(lon0).hash(hasher);
                canonical_f64_bits(lat0).hash(hasher);
                canonical_f64_bits(false_easting).hash(hasher);
                canonical_f64_bits(false_northing).hash(hasher);
            }
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => {
                5u8.hash(hasher);
                canonical_f64_bits(lon0).hash(hasher);
                canonical_f64_bits(lat0).hash(hasher);
                canonical_f64_bits(lat1).hash(hasher);
                canonical_f64_bits(lat2).hash(hasher);
                canonical_f64_bits(false_easting).hash(hasher);
                canonical_f64_bits(false_northing).hash(hasher);
            }
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => {
                6u8.hash(hasher);
                canonical_f64_bits(lon0).hash(hasher);
                canonical_f64_bits(lat0).hash(hasher);
                canonical_f64_bits(lat1).hash(hasher);
                canonical_f64_bits(lat2).hash(hasher);
                canonical_f64_bits(k0).hash(hasher);
                canonical_f64_bits(false_easting).hash(hasher);
                canonical_f64_bits(false_northing).hash(hasher);
            }
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => {
                7u8.hash(hasher);
                canonical_f64_bits(lon0).hash(hasher);
                canonical_f64_bits(lat0).hash(hasher);
                canonical_f64_bits(k0).hash(hasher);
                canonical_f64_bits(false_easting).hash(hasher);
                canonical_f64_bits(false_northing).hash(hasher);
            }
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => {
                8u8.hash(hasher);
                canonical_f64_bits(pole_lon_deg).hash(hasher);
                canonical_f64_bits(pole_lat_deg).hash(hasher);
                canonical_f64_bits(north_pole_lon_deg).hash(hasher);
            }
            Self::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            } => {
                9u8.hash(hasher);
                canonical_f64_bits(lon0_deg).hash(hasher);
                canonical_f64_bits(height_m).hash(hasher);
                sweep_x.hash(hasher);
            }
            Self::EaseGrid2North => 10u8.hash(hasher),
            Self::EaseGrid2South => 11u8.hash(hasher),
            Self::EaseGrid2Global => 12u8.hash(hasher),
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
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => laea_forward(lon_deg, lat_c, lon0, lat0, false_easting, false_northing),
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => albers_forward(
                lon_deg,
                lat_c,
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            ),
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => lcc_forward(
                lon_deg,
                lat_c,
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            ),
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => tmerc_forward(
                lon_deg,
                lat_c,
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            ),
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => rotated_pole_forward(
                lon_deg,
                lat_c,
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            ),
            Self::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            } => geostationary_forward(lon_deg, lat_c, lon0_deg, height_m, sweep_x),
            Self::EaseGrid2North => laea_forward(lon_deg, lat_c, 0.0, 90.0, 0.0, 0.0),
            Self::EaseGrid2South => laea_forward(lon_deg, lat_c, 0.0, -90.0, 0.0, 0.0),
            Self::EaseGrid2Global => ease_grid2_global_forward(lon_deg, lat_c),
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
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => laea_inverse(x, y, lon0, lat0, false_easting, false_northing),
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => albers_inverse(x, y, lon0, lat0, lat1, lat2, false_easting, false_northing),
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => lcc_inverse(
                x,
                y,
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            ),
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => tmerc_inverse(x, y, lon0, lat0, k0, false_easting, false_northing),
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => rotated_pole_inverse(x, y, pole_lon_deg, pole_lat_deg, north_pole_lon_deg),
            Self::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            } => geostationary_inverse(x, y, lon0_deg, height_m, sweep_x),
            Self::EaseGrid2North => laea_inverse(x, y, 0.0, 90.0, 0.0, 0.0),
            Self::EaseGrid2South => laea_inverse(x, y, 0.0, -90.0, 0.0, 0.0),
            Self::EaseGrid2Global => ease_grid2_global_inverse(x, y),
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
    let n0 = if south { UTM_N0_SOUTH } else { 0.0 };
    tmerc_forward(lon_deg, lat_deg, lon0_deg, 0.0, UTM_K0, UTM_E0, n0)
}

/// WGS84 ellipsoidal Transverse Mercator (UTM) inverse via Karney (2011) / Krüger 6th-order series.
#[inline]
fn utm_inverse(easting: f64, northing: f64, zone: u8, south: bool) -> Option<(f64, f64)> {
    if !(1..=60).contains(&zone) {
        return None;
    }
    let lon0_deg = (zone as f64) * 6.0 - 183.0;
    let n0 = if south { UTM_N0_SOUTH } else { 0.0 };
    tmerc_inverse(easting, northing, lon0_deg, 0.0, UTM_K0, UTM_E0, n0)
}

/// Rectifying-arc `xi_0 = M(lat0) / A_rect` along the central meridian for general Transverse Mercator.
#[inline]
fn tmerc_meridian_xi(lat0_deg: f64) -> f64 {
    if lat0_deg.abs() < 1e-14 {
        return 0.0;
    }
    if lat0_deg.abs() >= 90.0 - 1e-12 {
        return lat0_deg.signum() * FRAC_PI_2;
    }
    let phi0 = lat0_deg.to_radians();
    let tau = phi0.tan();
    let tau_hypot = (1.0 + tau * tau).sqrt();
    let sigma = (WGS84_E * (WGS84_E * tau / tau_hypot).atanh()).sinh();
    let tau_p = tau * (1.0 + sigma * sigma).sqrt() - sigma * tau_hypot;
    let xi0_p = tau_p.atan();
    let (d_xi0, _) = clenshaw_sin_complex(&UTM_CONST.alpha, xi0_p, 0.0);
    xi0_p + d_xi0
}

/// General WGS84 ellipsoidal Transverse Mercator forward via Karney (2011) 6th-order series.
#[inline]
#[allow(clippy::too_many_arguments)]
fn tmerc_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    k0: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !k0.is_finite()
        || k0 <= 0.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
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

    let xi_0 = tmerc_meridian_xi(lat0_deg);
    let scale = k0 * UTM_CONST.a_rect;
    let easting = false_easting + scale * eta;
    let northing = false_northing + scale * (xi - xi_0);
    (easting.is_finite() && northing.is_finite()).then_some((easting, northing))
}

/// General WGS84 ellipsoidal Transverse Mercator inverse via Karney (2011) 6th-order series.
#[inline]
#[allow(clippy::too_many_arguments)]
fn tmerc_inverse(
    easting: f64,
    northing: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    k0: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !k0.is_finite()
        || k0 <= 0.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let scale = k0 * UTM_CONST.a_rect;
    let xi_0 = tmerc_meridian_xi(lat0_deg);
    let xi = (northing - false_northing) / scale + xi_0;
    let eta = (easting - false_easting) / scale;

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

/// Ellipsoidal authalic `q(phi)` on WGS84 (Snyder eq. 3-12).
#[inline]
fn authalic_q(phi: f64) -> f64 {
    let sin_phi = phi.sin();
    let e_sin = WGS84_E * sin_phi;
    (1.0 - WGS84_E2) * (sin_phi / (1.0 - e_sin * e_sin) + e_sin.atanh() / WGS84_E)
}

/// Ellipsoidal polar authalic `q_p = q(pi / 2)` on WGS84.
#[inline]
fn authalic_qp() -> f64 {
    1.0 + ((1.0 - WGS84_E2) / WGS84_E) * WGS84_E.atanh()
}

/// Invert authalic `q` to geodetic latitude `phi` (radians) on WGS84 via Snyder series + Newton refinement.
#[inline]
fn authalic_q_to_lat(q: f64) -> f64 {
    let qp = authalic_qp();
    let sin_beta = (q / qp).clamp(-1.0, 1.0);
    if sin_beta.abs() >= 1.0 - 1e-15 {
        return sin_beta.signum() * FRAC_PI_2;
    }
    let beta = sin_beta.asin();
    const E2: f64 = WGS84_E2;
    const E4: f64 = E2 * E2;
    const E6: f64 = E4 * E2;
    let mut phi = beta
        + (E2 / 3.0 + 31.0 * E4 / 180.0 + 517.0 * E6 / 5040.0) * (2.0 * beta).sin()
        + (23.0 * E4 / 360.0 + 251.0 * E6 / 3780.0) * (4.0 * beta).sin()
        + (761.0 * E6 / 45_360.0) * (6.0 * beta).sin();

    // 2 Newton-Raphson iterations for full IEEE-754 double precision
    for _ in 0..2 {
        let (sin_p, cos_p) = phi.sin_cos();
        if cos_p.abs() < 1e-12 {
            break;
        }
        let one_m_e2s2 = 1.0 - WGS84_E2 * sin_p * sin_p;
        let dq = 2.0 * (1.0 - WGS84_E2) * cos_p / (one_m_e2s2 * one_m_e2s2);
        let err = authalic_q(phi) - q;
        phi = (phi - err / dq).clamp(-FRAC_PI_2, FRAC_PI_2);
    }
    phi
}

/// WGS84 ellipsoidal Lambert Azimuthal Equal-Area forward (Snyder pp. 187-190).
#[inline]
fn laea_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let phi = lat_deg.to_radians();
    let phi0 = lat0_deg.to_radians();
    let dlam = wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();
    let qp = authalic_qp();
    let q = authalic_q(phi);

    // Polar aspects
    if phi0.abs() >= FRAC_PI_2 - 1e-10 {
        let is_north = phi0 > 0.0;
        let diff = if is_north { qp - q } else { qp + q };
        if diff < -1e-12 {
            return None;
        }
        let rho = WGS84_A * diff.max(0.0).sqrt();
        let x = false_easting + rho * sin_dlam;
        let y = if is_north {
            false_northing - rho * cos_dlam
        } else {
            false_northing + rho * cos_dlam
        };
        return (x.is_finite() && y.is_finite()).then_some((x, y));
    }

    // Oblique / equatorial aspect
    let rq = WGS84_A * (0.5 * qp).sqrt();
    let sin_b1 = (authalic_q(phi0) / qp).clamp(-1.0, 1.0);
    let cos_b1 = (1.0 - sin_b1 * sin_b1).max(0.0).sqrt();
    let sin_b = (q / qp).clamp(-1.0, 1.0);
    let cos_b = (1.0 - sin_b * sin_b).max(0.0).sqrt();
    let m1 = polar_stereo_m(phi0);
    let d_param = WGS84_A * m1 / (rq * cos_b1);
    let denom = 1.0 + sin_b1 * sin_b + cos_b1 * cos_b * cos_dlam;
    if denom <= 1e-15 {
        return None;
    }
    let b_scale = rq * (2.0 / denom).sqrt();
    let x = false_easting + b_scale * d_param * cos_b * sin_dlam;
    let y = false_northing + (b_scale / d_param) * (cos_b1 * sin_b - sin_b1 * cos_b * cos_dlam);
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Lambert Azimuthal Equal-Area inverse (Snyder pp. 187-190).
#[inline]
fn laea_inverse(
    x: f64,
    y: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite()
        || !lat0_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || !false_easting.is_finite()
        || !false_northing.is_finite()
    {
        return None;
    }
    let dx = x - false_easting;
    let dy = y - false_northing;
    let phi0 = lat0_deg.to_radians();
    let qp = authalic_qp();
    let rq = WGS84_A * (0.5 * qp).sqrt();

    if phi0.abs() >= FRAC_PI_2 - 1e-10 {
        let is_north = phi0 > 0.0;
        let rho = dx.hypot(dy);
        if rho > 2.0 * rq + 1e-6 {
            return None;
        }
        let q = if is_north {
            qp - (rho * rho) / (WGS84_A * WGS84_A)
        } else {
            -qp + (rho * rho) / (WGS84_A * WGS84_A)
        };
        let phi = authalic_q_to_lat(q.clamp(-qp, qp));
        let dlam = if rho < 1e-12 {
            0.0
        } else if is_north {
            dx.atan2(-dy)
        } else {
            dx.atan2(dy)
        };
        let lon_deg = wrap_lon_180(lon0_deg + dlam.to_degrees());
        let lat_deg = phi.to_degrees();
        return (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg));
    }

    let sin_b1 = (authalic_q(phi0) / qp).clamp(-1.0, 1.0);
    let cos_b1 = (1.0 - sin_b1 * sin_b1).max(0.0).sqrt();
    let m1 = polar_stereo_m(phi0);
    let d_param = WGS84_A * m1 / (rq * cos_b1);
    let rho = (dx / d_param).hypot(d_param * dy);
    if rho > 2.0 * rq + 1e-6 {
        return None;
    }
    if rho < 1e-12 {
        return Some((wrap_lon_180(lon0_deg), lat0_deg));
    }
    let ce = 2.0 * (rho / (2.0 * rq)).clamp(-1.0, 1.0).asin();
    let (sin_ce, cos_ce) = ce.sin_cos();
    let sin_b = (cos_ce * sin_b1 + (d_param * dy * sin_ce * cos_b1) / rho).clamp(-1.0, 1.0);
    let phi = authalic_q_to_lat(qp * sin_b);
    let dlam = (dx * sin_ce)
        .atan2(d_param * rho * cos_b1 * cos_ce - d_param * d_param * dy * sin_b1 * sin_ce);
    let lon_deg = wrap_lon_180(lon0_deg + dlam.to_degrees());
    let lat_deg = phi.to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Precompute Albers Equal-Area Conic constants `(n, c_const, rho0)`.
#[inline]
fn albers_constants(lat0_deg: f64, lat1_deg: f64, lat2_deg: f64) -> Option<(f64, f64, f64)> {
    if !lat0_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lat2_deg.is_finite()
        || lat0_deg.abs() > 90.0
        || lat1_deg.abs() >= 90.0
        || lat2_deg.abs() >= 90.0
    {
        return None;
    }
    let phi0 = lat0_deg.to_radians();
    let phi1 = lat1_deg.to_radians();
    let phi2 = lat2_deg.to_radians();
    let m1 = polar_stereo_m(phi1);
    let q1 = authalic_q(phi1);
    let n = if (phi1 - phi2).abs() < 1e-10 {
        phi1.sin()
    } else {
        let m2 = polar_stereo_m(phi2);
        let q2 = authalic_q(phi2);
        let denom = q2 - q1;
        if denom.abs() < 1e-15 {
            return None;
        }
        (m1 * m1 - m2 * m2) / denom
    };
    if !n.is_finite() || n.abs() < 1e-12 {
        return None;
    }
    let c_const = m1 * m1 + n * q1;
    let rad0 = c_const - n * authalic_q(phi0);
    if rad0 < -1e-12 {
        return None;
    }
    let rho0 = (WGS84_A / n) * rad0.max(0.0).sqrt();
    Some((n, c_const, rho0))
}

/// WGS84 ellipsoidal Albers Equal-Area Conic forward (Snyder pp. 101-102).
#[inline]
#[allow(clippy::too_many_arguments)]
fn albers_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    lat1_deg: f64,
    lat2_deg: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, c_const, rho0) = albers_constants(lat0_deg, lat1_deg, lat2_deg)?;
    let q = authalic_q(lat_deg.to_radians());
    let rad = c_const - n * q;
    if rad < -1e-12 {
        return None;
    }
    let rho = (WGS84_A / n) * rad.max(0.0).sqrt();
    let theta = n * wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let x = false_easting + rho * sin_t;
    let y = false_northing + rho0 - rho * cos_t;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Albers Equal-Area Conic inverse (Snyder pp. 101-102).
#[inline]
#[allow(clippy::too_many_arguments)]
fn albers_inverse(
    x: f64,
    y: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    lat1_deg: f64,
    lat2_deg: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, c_const, rho0) = albers_constants(lat0_deg, lat1_deg, lat2_deg)?;
    let dx = x - false_easting;
    let dy = rho0 - (y - false_northing);
    let rho = dx.hypot(dy);
    let theta = if n >= 0.0 {
        dx.atan2(dy)
    } else {
        (-dx).atan2(-dy)
    };
    let qp = authalic_qp();
    let rho_n_a = rho * n / WGS84_A;
    let q = (c_const - rho_n_a * rho_n_a) / n;
    if q.abs() > qp + 1e-6 {
        return None;
    }
    let phi = authalic_q_to_lat(q.clamp(-qp, qp));
    let lon_deg = wrap_lon_180(lon0_deg + (theta / n).to_degrees());
    let lat_deg = phi.to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Precompute Lambert Conformal Conic constants `(n, f_const, rho0)`.
#[inline]
fn lcc_constants(lat0_deg: f64, lat1_deg: f64, lat2_deg: f64, k0: f64) -> Option<(f64, f64, f64)> {
    if !lat0_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lat2_deg.is_finite()
        || !k0.is_finite()
        || k0 <= 0.0
        || lat0_deg.abs() > 90.0
        || lat1_deg.abs() >= 90.0
        || lat2_deg.abs() >= 90.0
    {
        return None;
    }
    let phi0 = lat0_deg.to_radians();
    let phi1 = lat1_deg.to_radians();
    let phi2 = lat2_deg.to_radians();
    let m1 = polar_stereo_m(phi1);
    let t1 = polar_stereo_t(phi1);
    let n = if (phi1 - phi2).abs() < 1e-10 {
        phi1.sin()
    } else {
        let m2 = polar_stereo_m(phi2);
        let t2 = polar_stereo_t(phi2);
        let denom = t1.ln() - t2.ln();
        if denom.abs() < 1e-15 {
            return None;
        }
        (m1.ln() - m2.ln()) / denom
    };
    if !n.is_finite() || n.abs() < 1e-12 {
        return None;
    }
    let f_const = k0 * m1 / (n * t1.powf(n));
    if !f_const.is_finite() {
        return None;
    }
    let rho0 = if phi0.abs() >= FRAC_PI_2 - 1e-12 {
        0.0
    } else {
        WGS84_A * f_const * polar_stereo_t(phi0).powf(n)
    };
    Some((n, f_const, rho0))
}

/// WGS84 ellipsoidal Lambert Conformal Conic (1SP / 2SP) forward (Snyder pp. 107-109).
#[inline]
#[allow(clippy::too_many_arguments)]
fn lcc_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    lat1_deg: f64,
    lat2_deg: f64,
    k0: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, f_const, rho0) = lcc_constants(lat0_deg, lat1_deg, lat2_deg, k0)?;
    let phi = lat_deg.to_radians();
    // Reject antipodal pole singularity
    if (n > 0.0 && phi <= -FRAC_PI_2 + 1e-6) || (n < 0.0 && phi >= FRAC_PI_2 - 1e-6) {
        return None;
    }
    let rho = if (n > 0.0 && phi >= FRAC_PI_2 - 1e-12) || (n < 0.0 && phi <= -FRAC_PI_2 + 1e-12) {
        0.0
    } else {
        WGS84_A * f_const * polar_stereo_t(phi).powf(n)
    };
    let theta = n * wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_t, cos_t) = theta.sin_cos();
    let x = false_easting + rho * sin_t;
    let y = false_northing + rho0 - rho * cos_t;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Lambert Conformal Conic (1SP / 2SP) inverse (Snyder pp. 107-109).
#[inline]
#[allow(clippy::too_many_arguments)]
fn lcc_inverse(
    x: f64,
    y: f64,
    lon0_deg: f64,
    lat0_deg: f64,
    lat1_deg: f64,
    lat2_deg: f64,
    k0: f64,
    false_easting: f64,
    false_northing: f64,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !false_easting.is_finite() || !false_northing.is_finite() {
        return None;
    }
    let (n, f_const, rho0) = lcc_constants(lat0_deg, lat1_deg, lat2_deg, k0)?;
    let dx = x - false_easting;
    let dy = rho0 - (y - false_northing);
    let rho_mag = dx.hypot(dy);
    if rho_mag < 1e-12 {
        return Some((wrap_lon_180(lon0_deg), n.signum() * 90.0));
    }
    let rho = n.signum() * rho_mag;
    let theta = if n >= 0.0 {
        dx.atan2(dy)
    } else {
        (-dx).atan2(-dy)
    };
    let ratio = rho / (WGS84_A * f_const);
    if ratio <= 0.0 || !ratio.is_finite() {
        return None;
    }
    let t_val = ratio.powf(1.0 / n);
    let chi = FRAC_PI_2 - 2.0 * t_val.atan();
    let mut phi = conformal_to_geodetic_lat(chi);
    for _ in 0..2 {
        let e_sin = WGS84_E * phi.sin();
        let factor = ((1.0 - e_sin) / (1.0 + e_sin)).powf(0.5 * WGS84_E);
        phi = FRAC_PI_2 - 2.0 * (t_val * factor).atan();
    }
    let lon_deg = wrap_lon_180(lon0_deg + (theta / n).to_degrees());
    let lat_deg = phi.to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Recursively inverse-project every `[x, y]` coordinate in a GeoJSON geometry object
/// from `crs` into WGS84 `[lon, lat]` degrees.
pub(crate) fn inverse_project_geojson_geometry(
    crs: &InputCrs,
    geom: &mut serde_json::Value,
) -> Result<(), String> {
    use serde_json::Value;
    if crs.is_geographic() || geom.is_null() {
        return Ok(());
    }
    let Some(obj) = geom.as_object_mut() else {
        return Ok(());
    };
    let gtype = obj
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if gtype == "GeometryCollection" {
        if let Some(Value::Array(geoms)) = obj.get_mut("geometries") {
            for child in geoms {
                inverse_project_geojson_geometry(crs, child)?;
            }
        }
        return Ok(());
    }
    if let Some(coords) = obj.get_mut("coordinates") {
        inverse_project_coord_tree(crs, coords)?;
    }
    Ok(())
}

fn inverse_project_coord_tree(crs: &InputCrs, node: &mut serde_json::Value) -> Result<(), String> {
    use serde_json::Value;
    let Some(arr) = node.as_array_mut() else {
        return Ok(());
    };
    if arr.len() >= 2 && arr[0].is_number() && arr[1].is_number() {
        let x = arr[0]
            .as_f64()
            .ok_or_else(|| "non-numeric X coordinate".to_string())?;
        let y = arr[1]
            .as_f64()
            .ok_or_else(|| "non-numeric Y coordinate".to_string())?;
        let (lon, lat) = crs.inverse(x, y).ok_or_else(|| {
            format!(
                "failed to inverse-project ({x}, {y}) from {}",
                crs.canonical_name()
            )
        })?;
        arr[0] = Value::from(lon);
        arr[1] = Value::from(lat);
    } else {
        for item in arr {
            inverse_project_coord_tree(crs, item)?;
        }
    }
    Ok(())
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

/// CF-Convention rotated pole forward transform: standard WGS84 `(lon, lat)` -> rotated `(rlon, rlat)` degrees.
///
/// Matches CF `rotated_latitude_longitude` / PROJ `Pole rotation (netCDF CF convention)`.
#[inline]
fn rotated_pole_forward(
    lon_deg: f64,
    lat_deg: f64,
    pole_lon_deg: f64,
    pole_lat_deg: f64,
    north_pole_lon_deg: f64,
) -> Option<(f64, f64)> {
    if !pole_lon_deg.is_finite()
        || !pole_lat_deg.is_finite()
        || pole_lat_deg.abs() > 90.0
        || !north_pole_lon_deg.is_finite()
    {
        return None;
    }
    let phi = lat_deg.to_radians();
    let phi_p = pole_lat_deg.to_radians();
    let dlam = (lon_deg - pole_lon_deg).to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (sin_p, cos_p) = phi_p.sin_cos();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();

    let xp = -sin_p * cos_phi * cos_dlam + cos_p * sin_phi;
    let yp = -cos_phi * sin_dlam;
    let zp = cos_p * cos_phi * cos_dlam + sin_p * sin_phi;

    let rlon = wrap_lon_180(yp.atan2(xp).to_degrees() + north_pole_lon_deg);
    let rlat = zp.atan2(xp.hypot(yp)).to_degrees();
    (rlon.is_finite() && rlat.is_finite()).then_some((rlon, rlat))
}

/// CF-Convention rotated pole inverse transform: rotated `(rlon, rlat)` -> standard WGS84 `(lon, lat)` degrees.
#[inline]
fn rotated_pole_inverse(
    rlon_deg: f64,
    rlat_deg: f64,
    pole_lon_deg: f64,
    pole_lat_deg: f64,
    north_pole_lon_deg: f64,
) -> Option<(f64, f64)> {
    if !pole_lon_deg.is_finite()
        || !pole_lat_deg.is_finite()
        || pole_lat_deg.abs() > 90.0
        || !north_pole_lon_deg.is_finite()
        || !(-90.0001..=90.0001).contains(&rlat_deg)
    {
        return None;
    }
    let rphi = rlat_deg.clamp(-90.0, 90.0).to_radians();
    let rlam = (rlon_deg - north_pole_lon_deg).to_radians();
    let phi_p = pole_lat_deg.to_radians();
    let (sin_rphi, cos_rphi) = rphi.sin_cos();
    let (sin_rlam, cos_rlam) = rlam.sin_cos();
    let (sin_p, cos_p) = phi_p.sin_cos();

    let xp = cos_rphi * cos_rlam;
    let yp = cos_rphi * sin_rlam;
    let zp = sin_rphi;

    let xs = -sin_p * xp + cos_p * zp;
    let ys = -yp;
    let zs = cos_p * xp + sin_p * zp;

    let lon = wrap_lon_180(pole_lon_deg + ys.atan2(xs).to_degrees());
    let lat = zs.atan2(xs.hypot(ys)).to_degrees();
    (lon.is_finite() && lat.is_finite()).then_some((lon, lat))
}

/// WGS84 ellipsoidal Geostationary Satellite forward transform (GOES-R `sweep_x = true`, Meteosat `sweep_x = false`).
///
/// Returns scanning-angle meters `(x, y) = (height_m * angle_x_rad, height_m * angle_y_rad)`.
/// Returns `None` for points beyond the satellite horizon (back hemisphere of the ellipsoid).
#[inline]
fn geostationary_forward(
    lon_deg: f64,
    lat_deg: f64,
    lon0_deg: f64,
    height_m: f64,
    sweep_x: bool,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !height_m.is_finite() || height_m <= 0.0 {
        return None;
    }
    let orbit_r = WGS84_A + height_m;
    let phi = lat_deg.to_radians();
    let dlam = wrap_lon_180(lon_deg - lon0_deg).to_radians();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let (sin_dlam, cos_dlam) = dlam.sin_cos();

    let n_rad = WGS84_A / (1.0 - WGS84_E2 * sin_phi * sin_phi).sqrt();
    let px = n_rad * cos_phi * cos_dlam;
    let py = n_rad * cos_phi * sin_dlam;
    let pz = n_rad * (1.0 - WGS84_E2) * sin_phi;

    // Exact ellipsoidal horizon visibility test: dot(outward_normal, to_satellite) >= 0 <=> px >= a^2 / H.
    if px < (WGS84_A * WGS84_A) / orbit_r {
        return None;
    }

    let vx = orbit_r - px;
    let vy = py;
    let vz = pz;

    let (ax, ay) = if sweep_x {
        (vy.atan2(vx.hypot(vz)), vz.atan2(vx))
    } else {
        (vy.atan2(vx), vz.atan2(vx.hypot(vy)))
    };

    let x = height_m * ax;
    let y = height_m * ay;
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal Geostationary Satellite inverse transform.
///
/// Maps scanning-angle meters `(x, y)` back to WGS84 `(lon_deg, lat_deg)`, returning `None`
/// for rays that miss the WGS84 ellipsoid (outer space / off-limb pixels).
#[inline]
fn geostationary_inverse(
    x: f64,
    y: f64,
    lon0_deg: f64,
    height_m: f64,
    sweep_x: bool,
) -> Option<(f64, f64)> {
    if !lon0_deg.is_finite() || !height_m.is_finite() || height_m <= 0.0 {
        return None;
    }
    let ax = x / height_m;
    let ay = y / height_m;
    if ax.abs() >= FRAC_PI_2 || ay.abs() >= FRAC_PI_2 {
        return None;
    }
    let (sin_ax, cos_ax) = ax.sin_cos();
    let (sin_ay, cos_ay) = ay.sin_cos();

    let (dx, dy, dz) = if sweep_x {
        (cos_ax * cos_ay, sin_ax, cos_ax * sin_ay)
    } else {
        (cos_ay * cos_ax, cos_ay * sin_ax, sin_ay)
    };

    let orbit_r = WGS84_A + height_m;
    let rab = 1.0 / (1.0 - WGS84_E2);
    let a_coef = dx * dx + dy * dy + rab * dz * dz;
    let b_coef = orbit_r * dx;
    let c_coef = orbit_r * orbit_r - WGS84_A * WGS84_A;
    let disc = b_coef * b_coef - a_coef * c_coef;
    if disc < 0.0 || !disc.is_finite() || a_coef <= 0.0 {
        return None;
    }
    let t = (b_coef - disc.sqrt()) / a_coef;
    if t <= 0.0 || !t.is_finite() {
        return None;
    }

    let px = orbit_r - t * dx;
    let py = t * dy;
    let pz = t * dz;

    let lon_deg = wrap_lon_180(lon0_deg + py.atan2(px).to_degrees());
    let lat_deg = (rab * pz).atan2(px.hypot(py)).to_degrees();
    (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
}

/// Standard parallel (`30°`) scale factor `k0` for NSIDC EASE-Grid 2.0 Global (`EPSG:6933`).
#[inline]
fn ease_grid2_global_k0() -> f64 {
    polar_stereo_m(30.0_f64.to_radians())
}

/// WGS84 ellipsoidal NSIDC EASE-Grid 2.0 Global (`EPSG:6933`) forward transform (Brodzik et al. 2012).
#[inline]
fn ease_grid2_global_forward(lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
    let k0 = ease_grid2_global_k0();
    let x = WGS84_A * k0 * wrap_lon_180(lon_deg).to_radians();
    let y = WGS84_A * authalic_q(lat_deg.to_radians()) / (2.0 * k0);
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// WGS84 ellipsoidal NSIDC EASE-Grid 2.0 Global (`EPSG:6933`) inverse transform (Brodzik et al. 2012).
#[inline]
fn ease_grid2_global_inverse(x: f64, y: f64) -> Option<(f64, f64)> {
    let k0 = ease_grid2_global_k0();
    let qp = authalic_qp();
    let max_x = PI * WGS84_A * k0;
    let max_y = WGS84_A * qp / (2.0 * k0);
    if x.abs() > max_x + 1e-3 || y.abs() > max_y + 1e-3 {
        return None;
    }
    let q = ((2.0 * k0 * y) / WGS84_A).clamp(-qp, qp);
    let lat_deg = authalic_q_to_lat(q).to_degrees();
    let lon_deg = (x / (WGS84_A * k0)).to_degrees().clamp(-180.0, 180.0);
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
            if args.len() >= 2
                && unquote_wkt(args[0]).eq_ignore_ascii_case("EPSG")
                && let Some(code) = parse_ascii_u32(unquote_wkt(args[1]))
            {
                return Some(code);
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
        } else if kw.eq_ignore_ascii_case("CONVERSION")
            || kw.eq_ignore_ascii_case("DERIVINGCONVERSION")
        {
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
        || wkt_low.contains("grs80")
        || wkt_low.contains("nad83")
        || wkt_low.contains("north_american_datum_1983")
        || wkt_low.contains("north_american_1983")
        || wkt_low.contains("etrs89")
        || wkt_low.contains("etrs_1989")
        || wkt_low.contains("european_terrestrial_reference_system_1989")
        || wkt_low.contains("rgf93")
        || wkt_low.contains("rgf_1993")
        || wkt_low.contains("reseau_geodesique_francais_1993")
        || wkt_low.contains("osgb_1936")
        || wkt_low.contains("osgb36")
        || wkt_low.contains("british_national_grid")
        || (wkt_low.contains("6378137") && wkt_low.contains("298.25722"))
}

/// Extract projection method name from WKT1 `PROJECTION["..."]` or WKT2 `CONVERSION[..., METHOD["..."]]`.
fn extract_wkt_projection_name(children: &[&str]) -> Option<String> {
    for child in children {
        let Some((kw, body)) = split_wkt_outer(child) else {
            continue;
        };
        if kw.eq_ignore_ascii_case("PROJECTION") || kw.eq_ignore_ascii_case("METHOD") {
            let args = split_wkt_children(body);
            if let Some(first) = args.first() {
                return Some(unquote_wkt(first).to_ascii_lowercase());
            }
        } else if kw.eq_ignore_ascii_case("CONVERSION") {
            let sub = split_wkt_children(body);
            if let Some(name) = extract_wkt_projection_name(&sub) {
                return Some(name);
            }
        }
    }
    None
}

/// Verify top-level projected linear `UNIT[...]` / `LENGTHUNIT[...]` is meters (when present).
fn wkt_linear_unit_is_meters(children: &[&str]) -> bool {
    for child in children {
        let Some((kw, body)) = split_wkt_outer(child) else {
            continue;
        };
        if kw.eq_ignore_ascii_case("UNIT") || kw.eq_ignore_ascii_case("LENGTHUNIT") {
            let args = split_wkt_children(body);
            if args.len() >= 2
                && let Some(factor) = parse_finite_f64(unquote_wkt(args[1]))
            {
                return (factor - 1.0).abs() < 1e-6;
            }
        } else if kw.eq_ignore_ascii_case("CS") {
            let sub = split_wkt_children(body);
            if !wkt_linear_unit_is_meters(&sub) {
                return false;
            }
        }
    }
    true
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

    // Geographic WKT — parse WKT2 CF rotated-pole DERIVINGCONVERSION when explicit pole
    // parameters are provided, and reject incomplete/other derived geographic CRSs cleanly!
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
            if wkt_low.contains("pole rotation (netcdf cf convention)")
                || wkt_low.contains("rotated_latitude_longitude")
            {
                let params = extract_wkt_parameters(&children)?;
                let pole_lat = find_wkt_param(
                    &params,
                    &[
                        "grid north pole latitude (netcdf cf convention)",
                        "grid_north_pole_latitude",
                    ],
                )?;
                let pole_lon = find_wkt_param(
                    &params,
                    &[
                        "grid north pole longitude (netcdf cf convention)",
                        "grid_north_pole_longitude",
                    ],
                )?;
                let north_pole_lon = find_wkt_param(
                    &params,
                    &[
                        "north pole grid longitude (netcdf cf convention)",
                        "north_pole_grid_longitude",
                    ],
                )
                .unwrap_or(0.0);
                let crs = InputCrs::RotatedPole {
                    pole_lon_deg: pole_lon,
                    pole_lat_deg: pole_lat,
                    north_pole_lon_deg: north_pole_lon,
                };
                return crs.is_valid().then_some(crs);
            }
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

        if !wkt_linear_unit_is_meters(&children) {
            return None;
        }

        let proj_name = extract_wkt_projection_name(&children).unwrap_or_default();

        // 2. Web Mercator WKT without EPSG code
        if title_low.contains("pseudo-mercator")
            || title_low.contains("pseudo mercator")
            || title_low.contains("web mercator")
            || proj_name.contains("popular visualisation pseudo mercator")
            || proj_name.contains("mercator_auxiliary_sphere")
            || wkt_low.contains("popular visualisation pseudo mercator")
            || wkt_low.contains("mercator_auxiliary_sphere")
        {
            return Some(InputCrs::WebMercator);
        }

        // 3. Parse parameterized projections on WGS84-compatible datums
        if wkt_datum_is_wgs84_compatible(&wkt_low) {
            let params = extract_wkt_parameters(&children)?;
            let fe = find_wkt_param(
                &params,
                &[
                    "false_easting",
                    "false easting",
                    "easting at false origin",
                    "easting at projection centre",
                ],
            )
            .unwrap_or(0.0);
            let fn_val = find_wkt_param(
                &params,
                &[
                    "false_northing",
                    "false northing",
                    "northing at false origin",
                    "northing at projection centre",
                ],
            )
            .unwrap_or(0.0);

            // 3a. Lambert Azimuthal Equal-Area (e.g. EPSG:3035)
            if proj_name.contains("lambert_azimuthal_equal_area")
                || proj_name.contains("lambert azimuthal equal area")
                || wkt_low.contains("lambert_azimuthal_equal_area")
                || wkt_low.contains("lambert azimuthal equal area")
            {
                let lat0 = find_wkt_param(
                    &params,
                    &[
                        "latitude_of_center",
                        "latitude_of_origin",
                        "latitude of natural origin",
                        "latitude of projection centre",
                    ],
                )
                .unwrap_or(0.0);
                let lon0 = find_wkt_param(
                    &params,
                    &[
                        "longitude_of_center",
                        "central_meridian",
                        "longitude of natural origin",
                        "longitude of projection centre",
                    ],
                )
                .unwrap_or(0.0);
                let crs = InputCrs::LambertAzimuthalEqualArea {
                    lon0,
                    lat0,
                    false_easting: fe,
                    false_northing: fn_val,
                };
                return crs.is_valid().then_some(crs);
            }

            // 3b. Albers Equal-Area Conic (e.g. EPSG:5070)
            if proj_name.contains("albers")
                || wkt_low.contains("albers_conic_equal_area")
                || wkt_low.contains("albers_equal_area")
                || wkt_low.contains("albers equal area")
            {
                let lat1 = find_wkt_param(
                    &params,
                    &["standard_parallel_1", "latitude of 1st standard parallel"],
                )?;
                let lat2 = find_wkt_param(
                    &params,
                    &["standard_parallel_2", "latitude of 2nd standard parallel"],
                )
                .unwrap_or(lat1);
                let lat0 = find_wkt_param(
                    &params,
                    &[
                        "latitude_of_center",
                        "latitude_of_origin",
                        "latitude of false origin",
                        "latitude of natural origin",
                    ],
                )
                .unwrap_or(0.0);
                let lon0 = find_wkt_param(
                    &params,
                    &[
                        "longitude_of_center",
                        "central_meridian",
                        "longitude of false origin",
                        "longitude of natural origin",
                    ],
                )
                .unwrap_or(0.0);
                let crs = InputCrs::AlbersEqualArea {
                    lon0,
                    lat0,
                    lat1,
                    lat2,
                    false_easting: fe,
                    false_northing: fn_val,
                };
                return crs.is_valid().then_some(crs);
            }

            // 3c. Lambert Conformal Conic 1SP/2SP (e.g. EPSG:2154, EPSG:3347)
            if proj_name.contains("lambert_conformal_conic")
                || proj_name.contains("lambert conic conformal")
                || wkt_low.contains("lambert_conformal_conic")
                || wkt_low.contains("lambert conic conformal")
            {
                let lat0 = find_wkt_param(
                    &params,
                    &[
                        "latitude_of_origin",
                        "latitude of false origin",
                        "latitude of natural origin",
                    ],
                )
                .unwrap_or(0.0);
                let lon0 = find_wkt_param(
                    &params,
                    &[
                        "central_meridian",
                        "longitude of false origin",
                        "longitude of natural origin",
                    ],
                )
                .unwrap_or(0.0);
                let lat1 = find_wkt_param(
                    &params,
                    &["standard_parallel_1", "latitude of 1st standard parallel"],
                )
                .unwrap_or(lat0);
                let lat2 = find_wkt_param(
                    &params,
                    &["standard_parallel_2", "latitude of 2nd standard parallel"],
                )
                .unwrap_or(lat1);
                let k0 =
                    find_wkt_param(&params, &["scale_factor", "scale factor at natural origin"])
                        .unwrap_or(1.0);
                let crs = InputCrs::LambertConformalConic {
                    lon0,
                    lat0,
                    lat1,
                    lat2,
                    k0,
                    false_easting: fe,
                    false_northing: fn_val,
                };
                return crs.is_valid().then_some(crs);
            }

            // 3d. UTM by title or general Transverse Mercator (e.g. EPSG:27700)
            if let Some(utm) = parse_utm_from_title(&title_low) {
                return Some(utm);
            }
            if proj_name.contains("transverse_mercator")
                || proj_name.contains("transverse mercator")
                || wkt_low.contains("transverse_mercator")
                || wkt_low.contains("transverse mercator")
            {
                let lat0 = find_wkt_param(
                    &params,
                    &["latitude_of_origin", "latitude of natural origin"],
                )
                .unwrap_or(0.0);
                let lon0 = find_wkt_param(
                    &params,
                    &["central_meridian", "longitude of natural origin"],
                )
                .unwrap_or(0.0);
                let k0 =
                    find_wkt_param(&params, &["scale_factor", "scale factor at natural origin"])
                        .unwrap_or(1.0);
                if lat0.abs() < 1e-9
                    && (k0 - UTM_K0).abs() < 1e-7
                    && (fe - UTM_E0).abs() < 1e-3
                    && (fn_val.abs() < 1e-3 || (fn_val - UTM_N0_SOUTH).abs() < 1e-3)
                {
                    let z_f = (lon0 + 183.0) / 6.0;
                    let z_r = z_f.round();
                    if (z_f - z_r).abs() < 1e-6 && (1.0..=60.0).contains(&z_r) {
                        return Some(InputCrs::Utm {
                            zone: z_r as u8,
                            south: fn_val > 1_000_000.0,
                        });
                    }
                }
                let crs = InputCrs::TransverseMercator {
                    lon0,
                    lat0,
                    k0,
                    false_easting: fe,
                    false_northing: fn_val,
                };
                return crs.is_valid().then_some(crs);
            }

            // 3e. NSIDC EASE-Grid 2.0 (North / South / Global)
            if title_low.contains("ease-grid 2.0 north")
                || title_low.contains("ease_grid_2_0_north")
            {
                return Some(InputCrs::EaseGrid2North);
            }
            if title_low.contains("ease-grid 2.0 south")
                || title_low.contains("ease_grid_2_0_south")
            {
                return Some(InputCrs::EaseGrid2South);
            }
            if title_low.contains("ease-grid 2.0 global")
                || title_low.contains("ease_grid_2_0_global")
            {
                return Some(InputCrs::EaseGrid2Global);
            }
            if proj_name.contains("cylindrical_equal_area")
                || proj_name.contains("lambert cylindrical equal area")
                || wkt_low.contains("cylindrical_equal_area")
                || wkt_low.contains("lambert cylindrical equal area")
            {
                let lat_ts = find_wkt_param(
                    &params,
                    &[
                        "standard_parallel_1",
                        "latitude of 1st standard parallel",
                        "standard_parallel",
                    ],
                )
                .unwrap_or(0.0);
                let lon0 = find_wkt_param(
                    &params,
                    &["central_meridian", "longitude of natural origin"],
                )
                .unwrap_or(0.0);
                if (lat_ts - 30.0).abs() < 1e-6
                    && lon0.abs() < 1e-9
                    && fe.abs() < 1e-3
                    && fn_val.abs() < 1e-3
                {
                    return Some(InputCrs::EaseGrid2Global);
                }
            }

            // 3f. Geostationary Satellite (GOES-R / Meteosat SEVIRI)
            if proj_name.contains("geostationary")
                || wkt_low.contains("geostationary_satellite")
                || wkt_low.contains("geostationary satellite")
            {
                if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                    return None;
                }
                let lat0 = find_wkt_param(
                    &params,
                    &["latitude_of_origin", "latitude of natural origin"],
                )
                .unwrap_or(0.0);
                if lat0.abs() > 1e-6 {
                    return None;
                }
                let height_m = find_wkt_param(
                    &params,
                    &[
                        "satellite_height",
                        "satellite height",
                        "perspective_point_height",
                    ],
                )?;
                let lon0_deg = find_wkt_param(
                    &params,
                    &[
                        "central_meridian",
                        "longitude of natural origin",
                        "longitude_of_origin",
                        "longitude_of_projection_origin",
                    ],
                )
                .unwrap_or(0.0);
                let sweep_x = proj_name.contains("sweep x")
                    || proj_name.contains("sweep_x")
                    || wkt_low.contains("sweep x")
                    || wkt_low.contains("+sweep=x");
                let crs = InputCrs::Geostationary {
                    lon0_deg,
                    height_m,
                    sweep_x,
                };
                return crs.is_valid().then_some(crs);
            }

            // 3g. Polar Stereographic WKT
            if title_low.contains("nsidc sea ice polar stereographic north") {
                return Some(InputCrs::EPSG_3413);
            }
            if title_low.contains("antarctic polar stereographic") {
                return Some(InputCrs::EPSG_3031);
            }
            if proj_name.contains("polar_stereographic")
                || proj_name.contains("polar stereographic")
                || proj_name.contains("stereographic_north_pole")
                || proj_name.contains("stereographic_south_pole")
                || wkt_low.contains("polar_stereographic")
                || wkt_low.contains("polar stereographic")
            {
                let k0 =
                    find_wkt_param(&params, &["scale_factor", "scale factor at natural origin"]);
                if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                    return None;
                }
                if let Some(k) = k0
                    && (k - 1.0).abs() > 1e-9
                {
                    return None;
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
    let mut lat_1: Option<f64> = None;
    let mut lat_2: Option<f64> = None;
    let mut lat_ts: Option<f64> = None;
    let mut lon_0: f64 = 0.0;
    let mut x_0: f64 = 0.0;
    let mut y_0: f64 = 0.0;
    let mut k_0: Option<f64> = None;
    let mut o_proj: Option<String> = None;
    let mut o_lat_p: Option<f64> = None;
    let mut o_lon_p: Option<f64> = None;
    let mut h_param: Option<f64> = None;
    let mut sweep: Option<String> = None;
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
                "o_proj" => o_proj = Some(vl),
                "o_lat_p" => o_lat_p = Some(parse_finite_f64(&vl)?),
                "o_lon_p" => o_lon_p = Some(parse_finite_f64(&vl)?),
                "h" => h_param = Some(parse_finite_f64(&vl)?),
                "sweep" => sweep = Some(vl),
                "zone" => {
                    let z = parse_ascii_u32(&vl)?;
                    if !(1..=60).contains(&z) {
                        return None;
                    }
                    zone = Some(z as u8);
                }
                "lat_0" => lat_0 = Some(parse_finite_f64(&vl)?),
                "lat_1" => lat_1 = Some(parse_finite_f64(&vl)?),
                "lat_2" => lat_2 = Some(parse_finite_f64(&vl)?),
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
                "units" if vl != "m" => return None,
                _ => {}
            }
        } else if tok.eq_ignore_ascii_case("south") {
            south = true;
        }
    }

    if has_flattening_or_shift {
        return None;
    }

    let custom_radii = a_param.is_some() || b_param.is_some() || r_param.is_some();

    let proj_name = proj.as_deref()?;
    if proj_name != "ob_tran" && o_proj.is_some() {
        return None;
    }

    match proj_name {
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
            if let Some(k) = k_0
                && (k - UTM_K0).abs() > 1e-7
            {
                return None;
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
            if let Some(lts) = lat_ts
                && lts.abs() > 1e-9
            {
                return None;
            }
            if let Some(k) = k_0
                && (k - 1.0).abs() > 1e-9
            {
                return None;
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
            if let Some(k) = k_0
                && (k - 1.0).abs() > 1e-9
            {
                return None;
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
        "laea" => {
            if !datum_ok || custom_radii {
                return None;
            }
            let crs = InputCrs::LambertAzimuthalEqualArea {
                lon0: lon_0,
                lat0: lat_0.unwrap_or(0.0),
                false_easting: x_0,
                false_northing: y_0,
            };
            crs.is_valid().then_some(crs)
        }
        "aea" => {
            if !datum_ok || custom_radii {
                return None;
            }
            let l1 = lat_1?;
            let l2 = lat_2.unwrap_or(l1);
            let crs = InputCrs::AlbersEqualArea {
                lon0: lon_0,
                lat0: lat_0.unwrap_or(0.0),
                lat1: l1,
                lat2: l2,
                false_easting: x_0,
                false_northing: y_0,
            };
            crs.is_valid().then_some(crs)
        }
        "lcc" => {
            if !datum_ok || custom_radii {
                return None;
            }
            let l0 = lat_0.unwrap_or(0.0);
            let l1 = lat_1.unwrap_or(l0);
            let l2 = lat_2.unwrap_or(l1);
            let crs = InputCrs::LambertConformalConic {
                lon0: lon_0,
                lat0: l0,
                lat1: l1,
                lat2: l2,
                k0: k_0.unwrap_or(1.0),
                false_easting: x_0,
                false_northing: y_0,
            };
            crs.is_valid().then_some(crs)
        }
        "tmerc" => {
            if !datum_ok || custom_radii {
                return None;
            }
            let crs = InputCrs::TransverseMercator {
                lon0: lon_0,
                lat0: lat_0.unwrap_or(0.0),
                k0: k_0.unwrap_or(1.0),
                false_easting: x_0,
                false_northing: y_0,
            };
            crs.is_valid().then_some(crs)
        }
        "geos" => {
            if !datum_ok || custom_radii || x_0.abs() > 1e-3 || y_0.abs() > 1e-3 {
                return None;
            }
            if let Some(l0) = lat_0
                && l0.abs() > 1e-6
            {
                return None;
            }
            let height_m = h_param?;
            let sweep_x = match sweep.as_deref() {
                None | Some("y") => false,
                Some("x") => true,
                _ => return None,
            };
            let crs = InputCrs::Geostationary {
                lon0_deg: lon_0,
                height_m,
                sweep_x,
            };
            crs.is_valid().then_some(crs)
        }
        "cea" => {
            if !datum_ok
                || custom_radii
                || x_0.abs() > 1e-3
                || y_0.abs() > 1e-3
                || lon_0.abs() > 1e-9
            {
                return None;
            }
            let ts = lat_ts?;
            ((ts - 30.0).abs() < 1e-6).then_some(InputCrs::EaseGrid2Global)
        }
        "ob_tran" => {
            if !datum_ok
                || custom_radii
                || !matches!(o_proj.as_deref(), Some("longlat" | "latlong"))
            {
                return None;
            }
            let pole_lat_deg = o_lat_p?;
            let pole_lon_deg = wrap_lon_180(lon_0 - 180.0);
            let north_pole_lon_deg = o_lon_p.unwrap_or(0.0);
            let crs = InputCrs::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            };
            crs.is_valid().then_some(crs)
        }
        _ => None,
    }
}

fn cf_extract_f64_value(v: &serde_json::Value) -> Option<f64> {
    match v {
        serde_json::Value::Number(n) => n.as_f64().filter(|x| x.is_finite()),
        serde_json::Value::String(s) => parse_finite_f64(s),
        serde_json::Value::Array(arr) if arr.len() == 1 => cf_extract_f64_value(&arr[0]),
        _ => None,
    }
}

fn cf_get_f64(obj: &serde_json::Map<String, serde_json::Value>, keys: &[&str]) -> Option<f64> {
    for &k in keys {
        if let Some(v) = obj.get(k) {
            return cf_extract_f64_value(v);
        }
    }
    None
}

fn cf_get_f64_checked(
    obj: &serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
    default: f64,
) -> Option<f64> {
    for &k in keys {
        if let Some(v) = obj.get(k) {
            return cf_extract_f64_value(v);
        }
    }
    Some(default)
}

fn cf_get_standard_parallels(
    obj: &serde_json::Map<String, serde_json::Value>,
) -> Option<(f64, f64)> {
    if let Some(v) = obj.get("standard_parallel") {
        return match v {
            serde_json::Value::Array(arr) => match arr.len() {
                1 => {
                    let p1 = cf_extract_f64_value(&arr[0])?;
                    Some((p1, p1))
                }
                2 => {
                    let p1 = cf_extract_f64_value(&arr[0])?;
                    let p2 = cf_extract_f64_value(&arr[1])?;
                    Some((p1, p2))
                }
                _ => None,
            },
            _ => {
                let p1 = cf_extract_f64_value(v)?;
                Some((p1, p1))
            }
        };
    }
    if let Some(p1) = cf_get_f64(obj, &["standard_parallel_1"]) {
        let p2 = cf_get_f64(obj, &["standard_parallel_2"]).unwrap_or(p1);
        return Some((p1, p2));
    }
    None
}

fn parse_cf_grid_mapping(mapping: &serde_json::Value) -> Option<InputCrs> {
    let obj = mapping.as_object()?;
    let Some(name_raw) = obj
        .get("grid_mapping_name")
        .and_then(serde_json::Value::as_str)
    else {
        // Optional fallback to embedded WKT or EPSG code if grid_mapping_name is omitted.
        if let Some(wkt) = obj
            .get("crs_wkt")
            .or_else(|| obj.get("spatial_ref"))
            .and_then(serde_json::Value::as_str)
        {
            return InputCrs::from_wkt(wkt);
        }
        if let Some(code_str) = obj.get("epsg_code").and_then(serde_json::Value::as_str) {
            return InputCrs::parse(code_str);
        }
        return None;
    };
    let name = name_raw.trim().to_ascii_lowercase();

    let fe = cf_get_f64_checked(obj, &["false_easting"], 0.0)?;
    let fn_val = cf_get_f64_checked(obj, &["false_northing"], 0.0)?;

    match name.as_str() {
        "latitude_longitude" => Some(InputCrs::Geographic),
        "rotated_latitude_longitude" => {
            let pole_lon_deg = cf_get_f64(obj, &["grid_north_pole_longitude"])?;
            let pole_lat_deg = cf_get_f64(obj, &["grid_north_pole_latitude"])?;
            let north_pole_lon_deg = cf_get_f64_checked(obj, &["north_pole_grid_longitude"], 0.0)?;
            let crs = InputCrs::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            };
            crs.is_valid().then_some(crs)
        }
        "geostationary" => {
            if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                return None;
            }
            let lat0 = cf_get_f64_checked(obj, &["latitude_of_projection_origin"], 0.0)?;
            if lat0.abs() > 1e-6 {
                return None;
            }
            let lon0_deg = cf_get_f64_checked(obj, &["longitude_of_projection_origin"], 0.0)?;
            let height_m = cf_get_f64(obj, &["perspective_point_height", "satellite_height"])?;
            let sweep_x = if let Some(s) = obj
                .get("sweep_angle_axis")
                .and_then(serde_json::Value::as_str)
            {
                match s.trim().to_ascii_lowercase().as_str() {
                    "x" => true,
                    "y" => false,
                    _ => return None,
                }
            } else if let Some(f) = obj
                .get("fixed_angle_axis")
                .and_then(serde_json::Value::as_str)
            {
                match f.trim().to_ascii_lowercase().as_str() {
                    "y" => true,
                    "x" => false,
                    _ => return None,
                }
            } else {
                false
            };
            let crs = InputCrs::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            };
            crs.is_valid().then_some(crs)
        }
        "lambert_azimuthal_equal_area" => {
            let lon0 = cf_get_f64_checked(obj, &["longitude_of_projection_origin"], 0.0)?;
            let lat0 = cf_get_f64_checked(obj, &["latitude_of_projection_origin"], 0.0)?;
            let crs = InputCrs::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting: fe,
                false_northing: fn_val,
            };
            crs.is_valid().then_some(crs)
        }
        "lambert_cylindrical_equal_area" => {
            if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                return None;
            }
            let lon0 = cf_get_f64_checked(obj, &["longitude_of_central_meridian"], 0.0)?;
            let (p1, _) = cf_get_standard_parallels(obj)?;
            (lon0.abs() < 1e-9 && (p1 - 30.0).abs() < 1e-6).then_some(InputCrs::EaseGrid2Global)
        }
        "albers_conical_equal_area" => {
            let (lat1, lat2) = cf_get_standard_parallels(obj)?;
            let lon0 = cf_get_f64_checked(
                obj,
                &[
                    "longitude_of_central_meridian",
                    "longitude_of_projection_origin",
                ],
                0.0,
            )?;
            let lat0 = cf_get_f64_checked(obj, &["latitude_of_projection_origin"], 0.0)?;
            let crs = InputCrs::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting: fe,
                false_northing: fn_val,
            };
            crs.is_valid().then_some(crs)
        }
        "lambert_conformal_conic" => {
            let lon0 = cf_get_f64_checked(
                obj,
                &[
                    "longitude_of_central_meridian",
                    "longitude_of_projection_origin",
                ],
                0.0,
            )?;
            let lat0 = cf_get_f64_checked(obj, &["latitude_of_projection_origin"], 0.0)?;
            let (lat1, lat2) = cf_get_standard_parallels(obj).unwrap_or((lat0, lat0));
            let k0 = cf_get_f64_checked(
                obj,
                &["scale_factor_at_projection_origin", "scale_factor"],
                1.0,
            )?;
            let crs = InputCrs::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting: fe,
                false_northing: fn_val,
            };
            crs.is_valid().then_some(crs)
        }
        "transverse_mercator" => {
            let lon0 = cf_get_f64_checked(
                obj,
                &[
                    "longitude_of_central_meridian",
                    "longitude_of_projection_origin",
                ],
                0.0,
            )?;
            let lat0 = cf_get_f64_checked(obj, &["latitude_of_projection_origin"], 0.0)?;
            let k0 = cf_get_f64_checked(
                obj,
                &[
                    "scale_factor_at_central_meridian",
                    "scale_factor_at_projection_origin",
                    "scale_factor",
                ],
                1.0,
            )?;
            let crs = InputCrs::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting: fe,
                false_northing: fn_val,
            };
            crs.is_valid().then_some(crs)
        }
        "polar_stereographic" => {
            if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                return None;
            }
            let lat0 = cf_get_f64(obj, &["latitude_of_projection_origin"])?;
            if (lat0.abs() - 90.0).abs() > 1e-6 {
                return None;
            }
            let south = lat0 < 0.0;
            let cm = cf_get_f64_checked(
                obj,
                &[
                    "straight_vertical_longitude_from_pole",
                    "longitude_of_projection_origin",
                ],
                0.0,
            )?;
            let sp = if let Some(sp_val) = cf_get_f64(obj, &["standard_parallel"]) {
                sp_val
            } else {
                let k0 = cf_get_f64_checked(obj, &["scale_factor_at_projection_origin"], 1.0)?;
                if (k0 - 1.0).abs() > 1e-9 {
                    return None;
                }
                lat0
            };
            let crs = InputCrs::PolarStereographic {
                south,
                central_meridian: cm,
                standard_parallel: sp,
            };
            crs.is_valid().then_some(crs)
        }
        "mercator" => {
            if fe.abs() > 1e-3 || fn_val.abs() > 1e-3 {
                return None;
            }
            let lon0 = cf_get_f64_checked(obj, &["longitude_of_projection_origin"], 0.0)?;
            let sp = cf_get_f64_checked(obj, &["standard_parallel"], 0.0)?;
            let k0 = cf_get_f64_checked(obj, &["scale_factor_at_projection_origin"], 1.0)?;
            if lon0.abs() > 1e-9 || sp.abs() > 1e-9 || (k0 - 1.0).abs() > 1e-9 {
                return None;
            }
            // Reject explicitly ellipsoidal Mercator (e.g. EPSG:3395) unless CRS WKT declares EPSG:3857.
            if let Some(inv_f) = cf_get_f64(obj, &["inverse_flattening"])
                && inv_f > 0.0
            {
                return None;
            }
            if let (Some(a), Some(b)) = (
                cf_get_f64(obj, &["semi_major_axis"]),
                cf_get_f64(obj, &["semi_minor_axis"]),
            ) && (a - b).abs() > 1.0
            {
                return None;
            }
            Some(InputCrs::WebMercator)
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
            (
                "Brussels (EPSG:3035 LAEA Europe)",
                InputCrs::from_epsg(3035).unwrap(),
                4.3517,
                50.8503,
                3_923_672.021_212,
                3_097_434.536_659,
            ),
            (
                "Amsterdam (EPSG:3035 LAEA Europe)",
                InputCrs::from_epsg(3035).unwrap(),
                4.9041,
                52.3676,
                3_974_221.271_532,
                3_263_047.394_556,
            ),
            (
                "Kansas (EPSG:5070 CONUS Albers)",
                InputCrs::from_epsg(5070).unwrap(),
                -98.4842,
                39.0119,
                -213_089.885_977,
                1_779_029.171_275,
            ),
            (
                "New York (EPSG:5070 CONUS Albers)",
                InputCrs::from_epsg(5070).unwrap(),
                -74.0060,
                40.7128,
                1_826_303.968_843,
                2_179_112.026_635,
            ),
            (
                "Paris (EPSG:2154 Lambert-93)",
                InputCrs::from_epsg(2154).unwrap(),
                2.3522,
                48.8566,
                652_469.022_710,
                6_862_035.259_422,
            ),
            (
                "Ottawa (EPSG:3347 Statistics Canada Lambert)",
                InputCrs::from_epsg(3347).unwrap(),
                -75.6972,
                45.4215,
                7_471_241.788_502,
                1_190_644.009_620,
            ),
            (
                "London (EPSG:27700 BNG WGS84)",
                InputCrs::from_epsg(27700).unwrap(),
                -0.127758,
                51.507351,
                529_931.517_389,
                180_453.080_139,
            ),
            (
                "Chicago (LCC-1SP with k0)",
                InputCrs::LambertConformalConic {
                    lon0: -90.0,
                    lat0: 45.0,
                    lat1: 45.0,
                    lat2: 45.0,
                    k0: 0.9999,
                    false_easting: 500_000.0,
                    false_northing: 100_000.0,
                },
                -87.6298,
                41.8781,
                696_985.692_411,
                -244_100.082_108,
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

        // Built-in regional projected EPSG codes
        assert_eq!(InputCrs::parse("EPSG:3035"), Some(InputCrs::EPSG_3035));
        assert_eq!(InputCrs::parse("EPSG:5070"), Some(InputCrs::EPSG_5070));
        assert_eq!(InputCrs::parse("EPSG:2154"), Some(InputCrs::EPSG_2154));
        assert_eq!(InputCrs::parse("EPSG:3347"), Some(InputCrs::EPSG_3347));
        assert_eq!(InputCrs::parse("EPSG:27700"), Some(InputCrs::EPSG_27700));

        // WKT1 with EPSG:2154 parses to Lambert-93
        let lcc_wkt = r#"PROJCS["RGF93 / Lambert-93",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Lambert_Conformal_Conic_2SP"],AUTHORITY["EPSG","2154"]]"#;
        assert_eq!(InputCrs::from_wkt(lcc_wkt), Some(InputCrs::EPSG_2154));

        // Unknown projected WKT containing nested GEOGCS["WGS 84", AUTHORITY["EPSG","4326"]] MUST return None!
        let swiss_wkt = r#"PROJCS["CH1903+ / LV95",GEOGCS["WGS 84",DATUM["WGS_1984"],AUTHORITY["EPSG","4326"]],PROJECTION["Hotine_Oblique_Mercator_Azimuth_Center"],AUTHORITY["EPSG","2056"]]"#;
        assert_eq!(InputCrs::parse(swiss_wkt), None);

        // Unknown projected EPSG codes and CF rotated pole MUST return None!
        assert_eq!(InputCrs::parse("EPSG:2056"), None);
        assert_eq!(InputCrs::parse("rotated_latitude_longitude"), None);
        assert_eq!(InputCrs::parse(""), None);

        // Parameterized ESRI/OGC WKT1/WKT2 parsing without top-level EPSG code
        let laea_prj = r#"PROJCS["ETRS89_LAEA_Europe",GEOGCS["GCS_ETRS_1989",DATUM["D_ETRS_1989",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Lambert_Azimuthal_Equal_Area"],PARAMETER["latitude_of_center",52],PARAMETER["longitude_of_center",10],PARAMETER["false_easting",4321000],PARAMETER["false_northing",3210000],UNIT["Meter",1]]"#;
        assert_eq!(InputCrs::from_wkt(laea_prj), Some(InputCrs::EPSG_3035));

        let albers_prj = r#"PROJCS["NAD_1983_Contiguous_USA_Albers",GEOGCS["GCS_North_American_1983",DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Albers"],PARAMETER["standard_parallel_1",29.5],PARAMETER["standard_parallel_2",45.5],PARAMETER["latitude_of_center",23],PARAMETER["longitude_of_center",-96],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["Meter",1]]"#;
        assert_eq!(InputCrs::from_wkt(albers_prj), Some(InputCrs::EPSG_5070));

        let lcc_param_prj = r#"PROJCS["RGF93_Lambert_93",GEOGCS["GCS_RGF_1993",DATUM["D_RGF_1993",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Lambert_Conformal_Conic"],PARAMETER["standard_parallel_1",44],PARAMETER["standard_parallel_2",49],PARAMETER["latitude_of_origin",46.5],PARAMETER["central_meridian",3],PARAMETER["false_easting",700000],PARAMETER["false_northing",6600000],UNIT["Meter",1]]"#;
        assert_eq!(InputCrs::from_wkt(lcc_param_prj), Some(InputCrs::EPSG_2154));

        let bng_prj = r#"PROJCS["British_National_Grid",GEOGCS["GCS_OSGB_1936",DATUM["D_OSGB_1936",SPHEROID["Airy_1830",6377563.396,299.3249646]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",49],PARAMETER["central_meridian",-2],PARAMETER["scale_factor",0.9996012717],PARAMETER["false_easting",400000],PARAMETER["false_northing",-100000],UNIT["Meter",1]]"#;
        assert_eq!(InputCrs::from_wkt(bng_prj), Some(InputCrs::EPSG_27700));

        let geog_prj = r#"GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]]"#;
        assert_eq!(InputCrs::from_wkt(geog_prj), Some(InputCrs::Geographic));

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
        // PROJ4 with non-zero false easting for polar stereo still returns None
        assert_eq!(
            InputCrs::parse(
                "+proj=stere +lat_0=90 +lat_ts=70 +lon_0=-45 +x_0=100000 +y_0=0 +datum=WGS84"
            ),
            None
        );
        // PROJ4 LCC / LAEA / Albers / Transverse Mercator now supported
        assert_eq!(
            InputCrs::parse(
                "+proj=lcc +lat_1=44 +lat_2=49 +lat_0=46.5 +lon_0=3 +x_0=700000 +y_0=6600000 +datum=WGS84 +units=m"
            ),
            Some(InputCrs::EPSG_2154)
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=laea +lat_0=52 +lon_0=10 +x_0=4321000 +y_0=3210000 +datum=WGS84 +units=m"
            ),
            Some(InputCrs::EPSG_3035)
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=aea +lat_0=23 +lon_0=-96 +lat_1=29.5 +lat_2=45.5 +x_0=0 +y_0=0 +datum=WGS84 +units=m"
            ),
            Some(InputCrs::EPSG_5070)
        );

        // Canonical roundtrip for all new CRS variants
        for crs in [
            InputCrs::EPSG_3035,
            InputCrs::EPSG_5070,
            InputCrs::EPSG_2154,
            InputCrs::EPSG_3347,
            InputCrs::EPSG_27700,
            InputCrs::LambertAzimuthalEqualArea {
                lon0: 20.0,
                lat0: 45.0,
                false_easting: 1_000_000.0,
                false_northing: 500_000.0,
            },
            InputCrs::AlbersEqualArea {
                lon0: -100.0,
                lat0: 40.0,
                lat1: 30.0,
                lat2: 50.0,
                false_easting: 100_000.0,
                false_northing: 200_000.0,
            },
            InputCrs::LambertConformalConic {
                lon0: -90.0,
                lat0: 40.0,
                lat1: 33.0,
                lat2: 45.0,
                k0: 1.0,
                false_easting: 0.0,
                false_northing: 0.0,
            },
            InputCrs::TransverseMercator {
                lon0: 15.0,
                lat0: 50.0,
                k0: 0.9996,
                false_easting: 500_000.0,
                false_northing: 0.0,
            },
        ] {
            let name = crs.canonical_name();
            assert_eq!(
                InputCrs::parse(&name),
                Some(crs),
                "canonical roundtrip failed for {name}"
            );
        }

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

    #[test]
    fn roundtrips_all_regional_projected_crs_variants() {
        let test_sets: &[(InputCrs, &[(f64, f64)])] = &[
            (
                InputCrs::EPSG_3035,
                &[(-9.14, 38.72), (10.0, 52.0), (24.94, 60.17), (12.50, 41.90)],
            ),
            (
                InputCrs::LambertAzimuthalEqualArea {
                    lon0: 0.0,
                    lat0: 90.0,
                    false_easting: 0.0,
                    false_northing: 0.0,
                },
                &[(0.0, 90.0), (45.0, 75.0), (-120.0, 60.0)],
            ),
            (
                InputCrs::LambertAzimuthalEqualArea {
                    lon0: 0.0,
                    lat0: -90.0,
                    false_easting: 0.0,
                    false_northing: 0.0,
                },
                &[(0.0, -90.0), (150.0, -70.0), (-60.0, -55.0)],
            ),
            (
                InputCrs::EPSG_5070,
                &[
                    (-122.42, 37.77),
                    (-96.0, 23.0),
                    (-71.06, 42.36),
                    (-80.19, 25.76),
                ],
            ),
            (
                // Southern hemisphere Albers (e.g. Australia)
                InputCrs::AlbersEqualArea {
                    lon0: 132.0,
                    lat0: 0.0,
                    lat1: -18.0,
                    lat2: -36.0,
                    false_easting: 0.0,
                    false_northing: 0.0,
                },
                &[(151.21, -33.86), (115.86, -31.95), (130.84, -12.46)],
            ),
            (
                InputCrs::EPSG_2154,
                &[(-4.49, 48.39), (3.0, 46.5), (7.75, 48.58), (5.37, 43.30)],
            ),
            (
                InputCrs::EPSG_3347,
                &[(-123.12, 49.28), (-91.87, 63.39), (-63.57, 44.65)],
            ),
            (
                // Southern hemisphere LCC
                InputCrs::LambertConformalConic {
                    lon0: 145.0,
                    lat0: -37.0,
                    lat1: -36.0,
                    lat2: -38.0,
                    k0: 1.0,
                    false_easting: 2_500_000.0,
                    false_northing: 2_500_000.0,
                },
                &[(144.96, -37.81), (149.13, -35.28)],
            ),
            (
                InputCrs::EPSG_27700,
                &[(-5.0, 50.1), (-2.0, 49.0), (-3.19, 55.95), (1.30, 52.63)],
            ),
        ];

        for &(crs, pts) in test_sets {
            assert!(crs.is_valid(), "CRS {:?} should be valid", crs);
            for &(lon, lat) in pts {
                let (x, y) = crs
                    .forward(lon, lat)
                    .unwrap_or_else(|| panic!("forward failed for {crs:?} at ({lon}, {lat})"));
                let (rt_lon, rt_lat) = crs
                    .inverse(x, y)
                    .unwrap_or_else(|| panic!("inverse failed for {crs:?} at ({x}, {y})"));
                assert!(
                    (rt_lat - lat).abs() < 1e-6,
                    "lat roundtrip failed for {crs:?}: got {rt_lat}, expected {lat}"
                );
                if lat.abs() < 89.999 {
                    assert!(
                        wrap_lon_180(rt_lon - lon).abs() < 1e-6,
                        "lon roundtrip failed for {crs:?}: got {rt_lon}, expected {lon}"
                    );
                }
            }
        }
    }

    #[test]
    fn climate_and_cryosphere_crs_match_authoritative_pyproj_references() {
        // Authoritative pyproj 3.7.1 WGS84 reference coordinates for EURO-CORDEX, GOES-16/18,
        // Meteosat SEVIRI, and NSIDC EASE-Grid 2.0 (EPSG:6931 / 6932 / 6933).
        let rot_cases: &[(&str, InputCrs, f64, f64, f64, f64)] = &[
            (
                "EURO-CORDEX Paris (nplon=0)",
                InputCrs::EURO_CORDEX,
                2.3522,
                48.8566,
                -10.223_074_620,
                -0.811_139_801,
            ),
            (
                "EURO-CORDEX Berlin (nplon=0)",
                InputCrs::EURO_CORDEX,
                13.4050,
                52.5200,
                -2.795_566_288,
                1.856_818_830,
            ),
            (
                "EURO-CORDEX Madrid (nplon=0)",
                InputCrs::EURO_CORDEX,
                -3.7038,
                40.4168,
                -16.514_373_575,
                -7.907_583_373,
            ),
            (
                "EURO-CORDEX North Pole (nplon=0)",
                InputCrs::EURO_CORDEX,
                0.0,
                90.0,
                0.0,
                39.25,
            ),
            (
                "EURO-CORDEX Paris (nplon=15)",
                InputCrs::RotatedPole {
                    pole_lon_deg: -162.0,
                    pole_lat_deg: 39.25,
                    north_pole_lon_deg: 15.0,
                },
                2.3522,
                48.8566,
                4.776_925_380,
                -0.811_139_801,
            ),
        ];

        for &(name, crs, lon, lat, exp_rlon, exp_rlat) in rot_cases {
            let (rlon, rlat) = crs
                .forward(lon, lat)
                .unwrap_or_else(|| panic!("{name}: forward returned None"));
            assert!(
                wrap_lon_180(rlon - exp_rlon).abs() < 1e-6 && (rlat - exp_rlat).abs() < 1e-6,
                "{name}: got ({rlon:.9}, {rlat:.9}), expected ({exp_rlon:.9}, {exp_rlat:.9})"
            );
            let (rt_lon, rt_lat) = crs
                .inverse(rlon, rlat)
                .unwrap_or_else(|| panic!("{name}: inverse returned None"));
            assert!(
                (rt_lat - lat).abs() < 1e-8,
                "{name}: inverse lat error {:.3e}",
                (rt_lat - lat).abs()
            );
            if lat.abs() < 89.999 {
                assert!(
                    wrap_lon_180(rt_lon - lon).abs() < 1e-8,
                    "{name}: inverse lon error {:.3e}",
                    wrap_lon_180(rt_lon - lon).abs()
                );
            }
        }

        let metric_cases: &[(&str, InputCrs, f64, f64, f64, f64)] = &[
            (
                "GOES-16 Sub-Satellite",
                InputCrs::GOES_EAST,
                -75.0,
                0.0,
                0.0,
                0.0,
            ),
            (
                "GOES-16 Miami",
                InputCrs::GOES_EAST,
                -80.19,
                25.76,
                -509_134.303_269,
                2_700_571.125_920,
            ),
            (
                "GOES-16 NYC",
                InputCrs::GOES_EAST,
                -74.006,
                40.7128,
                80_037.906_407,
                3_951_696.330_309,
            ),
            (
                "GOES-16 Bogota",
                InputCrs::GOES_EAST,
                -74.072,
                4.711,
                102_878.229_084,
                519_980.672_793,
            ),
            (
                "GOES-18 Hawaii",
                InputCrs::GOES_WEST,
                -155.5,
                19.6,
                -1_866_938.230_209,
                2_084_148.307_143,
            ),
            (
                "GOES-18 San Francisco",
                InputCrs::GOES_WEST,
                -122.42,
                37.77,
                1_212_850.799_718,
                3_716_315.284_943,
            ),
            (
                "Meteosat Sub-Satellite",
                InputCrs::METEOSAT_SEVIRI,
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            (
                "Meteosat London",
                InputCrs::METEOSAT_SEVIRI,
                -0.127_758,
                51.507_351,
                -8_312.623_106,
                4_630_540.508_856,
            ),
            (
                "Meteosat Cape Town",
                InputCrs::METEOSAT_SEVIRI,
                18.4241,
                -33.9249,
                1_612_356.613_240,
                -3_396_999.548_825,
            ),
            (
                "Meteosat Cairo",
                InputCrs::METEOSAT_SEVIRI,
                31.2357,
                30.0444,
                2_733_584.191_242,
                3_018_412.778_573,
            ),
            (
                "EASE-Grid 2.0 North Pole (EPSG:6931)",
                InputCrs::from_epsg(6931).unwrap(),
                0.0,
                90.0,
                0.0,
                0.0,
            ),
            (
                "EASE-Grid 2.0 North Greenland (EPSG:6931)",
                InputCrs::from_epsg(6931).unwrap(),
                -38.46,
                72.58,
                -1_205_146.597_006,
                -1_517_249.916_808,
            ),
            (
                "EASE-Grid 2.0 North Tromso (EPSG:6931)",
                InputCrs::from_epsg(6931).unwrap(),
                18.955_324,
                69.649_205,
                734_182.776_063,
                -2_137_634.837_019,
            ),
            (
                "EASE-Grid 2.0 South Pole (EPSG:6932)",
                InputCrs::from_epsg(6932).unwrap(),
                0.0,
                -90.0,
                0.0,
                0.0,
            ),
            (
                "EASE-Grid 2.0 South McMurdo (EPSG:6932)",
                InputCrs::from_epsg(6932).unwrap(),
                166.6667,
                -77.8419,
                312_538.360_952,
                -1_318_706.455_240,
            ),
            (
                "EASE-Grid 2.0 Global Origin (EPSG:6933)",
                InputCrs::from_epsg(6933).unwrap(),
                0.0,
                0.0,
                0.0,
                0.0,
            ),
            (
                "EASE-Grid 2.0 Global NYC (EPSG:6933)",
                InputCrs::from_epsg(6933).unwrap(),
                -74.006,
                40.7128,
                -7_140_563.656_248,
                4_776_769.115_606,
            ),
            (
                "EASE-Grid 2.0 Global Brussels (EPSG:6933)",
                InputCrs::from_epsg(6933).unwrap(),
                4.3517,
                50.8503,
                419_879.345_768,
                5_683_710.696_561,
            ),
            (
                "EASE-Grid 2.0 Global Sydney (EPSG:6933)",
                InputCrs::from_epsg(6933).unwrap(),
                151.215_297,
                -33.856_784,
                14_590_201.524_565,
                -4_077_862.482_877,
            ),
            (
                "EASE-Grid 2.0 Global 30N (EPSG:6933)",
                InputCrs::from_epsg(6933).unwrap(),
                10.0,
                30.0,
                964_862.802_509,
                3_658_789.324_855,
            ),
        ];

        for &(name, crs, lon, lat, exp_x, exp_y) in metric_cases {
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
            assert!(
                (rt_lat - lat).abs() < 1e-6,
                "{name}: inverse lat error {:.3e} deg",
                (rt_lat - lat).abs()
            );
            if lat.abs() < 89.999 {
                assert!(
                    wrap_lon_180(rt_lon - lon).abs() < 1e-6,
                    "{name}: inverse lon error {:.3e} deg",
                    wrap_lon_180(rt_lon - lon).abs()
                );
            }
        }

        // Geostationary far-hemisphere & off-limb rejection checks
        assert!(InputCrs::GOES_EAST.forward(105.0, 0.0).is_none());
        assert!(InputCrs::METEOSAT_SEVIRI.forward(180.0, 0.0).is_none());
        assert!(
            InputCrs::GOES_EAST
                .inverse(6_500_000.0, 6_500_000.0)
                .is_none()
        );
        assert!(
            InputCrs::METEOSAT_SEVIRI
                .inverse(7_000_000.0, 0.0)
                .is_none()
        );

        // EASE-Grid 2.0 Global out-of-domain rejection
        assert!(
            InputCrs::EaseGrid2Global
                .inverse(0.0, 9_000_000.0)
                .is_none()
        );
        assert!(
            InputCrs::EaseGrid2Global
                .inverse(20_000_000.0, 0.0)
                .is_none()
        );
    }

    #[test]
    fn parses_cf_grid_mapping_wkt_proj4_and_epsg_for_climate_cryosphere() {
        use serde_json::json;

        // EPSG & canonical roundtrip
        assert_eq!(InputCrs::from_epsg(6931), Some(InputCrs::EaseGrid2North));
        assert_eq!(InputCrs::from_epsg(6932), Some(InputCrs::EaseGrid2South));
        assert_eq!(InputCrs::from_epsg(6933), Some(InputCrs::EaseGrid2Global));
        assert_eq!(InputCrs::parse("EPSG:6931"), Some(InputCrs::EaseGrid2North));
        assert_eq!(InputCrs::parse("EPSG:6932"), Some(InputCrs::EaseGrid2South));
        assert_eq!(
            InputCrs::parse("EPSG:6933"),
            Some(InputCrs::EaseGrid2Global)
        );
        assert_eq!(InputCrs::parse("euro_cordex"), Some(InputCrs::EURO_CORDEX));

        for crs in [
            InputCrs::EURO_CORDEX,
            InputCrs::RotatedPole {
                pole_lon_deg: -162.0,
                pole_lat_deg: 39.25,
                north_pole_lon_deg: 15.0,
            },
            InputCrs::GOES_EAST,
            InputCrs::GOES_WEST,
            InputCrs::METEOSAT_SEVIRI,
            InputCrs::EaseGrid2North,
            InputCrs::EaseGrid2South,
            InputCrs::EaseGrid2Global,
        ] {
            assert!(crs.is_valid());
            let name = crs.canonical_name();
            assert_eq!(
                InputCrs::parse(&name),
                Some(crs),
                "canonical roundtrip failed for {name}"
            );
        }

        // PROJ4 strings
        assert_eq!(
            InputCrs::parse(
                "+proj=ob_tran +o_proj=longlat +o_lon_p=0 +o_lat_p=39.25 +lon_0=18 +datum=WGS84 +no_defs"
            ),
            Some(InputCrs::EURO_CORDEX)
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=geos +sweep=x +lon_0=-75 +h=35786023 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
            ),
            Some(InputCrs::GOES_EAST)
        );
        assert_eq!(
            InputCrs::parse(
                "+proj=geos +lon_0=0 +h=35785831 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs"
            ),
            Some(InputCrs::METEOSAT_SEVIRI)
        );
        assert_eq!(
            InputCrs::parse("+proj=cea +lat_ts=30 +lon_0=0 +x_0=0 +y_0=0 +datum=WGS84 +units=m"),
            Some(InputCrs::EaseGrid2Global)
        );

        // WKT1 / WKT2 strings (real pyproj-formatted definitions)
        let rot_wkt2_full = r#"GEOGCRS["undefined",BASEGEOGCRS["undefined",DATUM["World Geodetic System 1984"]],DERIVINGCONVERSION["Pole rotation (netCDF CF convention)",METHOD["Pole rotation (netCDF CF convention)"],PARAMETER["Grid north pole latitude (netCDF CF convention)",39.25],PARAMETER["Grid north pole longitude (netCDF CF convention)",-162],PARAMETER["North pole grid longitude (netCDF CF convention)",15]]]"#;
        assert_eq!(
            InputCrs::from_wkt(rot_wkt2_full),
            Some(InputCrs::RotatedPole {
                pole_lon_deg: -162.0,
                pole_lat_deg: 39.25,
                north_pole_lon_deg: 15.0,
            })
        );

        let goes_wkt2 = r#"PROJCRS["undefined",BASEGEOGCRS["WGS 84",DATUM["World Geodetic System 1984"]],CONVERSION["unknown",METHOD["Geostationary Satellite (Sweep X)"],PARAMETER["Satellite height",35786023],PARAMETER["Latitude of natural origin",0],PARAMETER["Longitude of natural origin",-75],PARAMETER["False easting",0],PARAMETER["False northing",0]],CS[Cartesian,2]]"#;
        assert_eq!(InputCrs::from_wkt(goes_wkt2), Some(InputCrs::GOES_EAST));

        let meteosat_wkt1 = r#"PROJCS["undefined",GEOGCS["undefined",DATUM["undefined",SPHEROID["undefined",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],PROJECTION["Geostationary_Satellite"],PARAMETER["satellite_height",35785831],PARAMETER["Latitude of natural origin",0],PARAMETER["central_meridian",0],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
        assert_eq!(
            InputCrs::from_wkt(meteosat_wkt1),
            Some(InputCrs::METEOSAT_SEVIRI)
        );

        let ease_global_wkt = r#"PROJCS["WGS 84 / NSIDC EASE-Grid 2.0 Global",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]]],PROJECTION["Cylindrical_Equal_Area"],PARAMETER["standard_parallel_1",30],PARAMETER["central_meridian",0],PARAMETER["false_easting",0],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
        assert_eq!(
            InputCrs::from_wkt(ease_global_wkt),
            Some(InputCrs::EaseGrid2Global)
        );

        // CF-Convention grid_mapping dicts: all 9 required mappings + lambert_cylindrical_equal_area
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "rotated_latitude_longitude",
                "grid_north_pole_longitude": -162.0,
                "grid_north_pole_latitude": 39.25
            })),
            Some(InputCrs::EURO_CORDEX)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "geostationary",
                "longitude_of_projection_origin": -75.0,
                "perspective_point_height": 35_786_023.0,
                "sweep_angle_axis": "x"
            })),
            Some(InputCrs::GOES_EAST)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "geostationary",
                "longitude_of_projection_origin": 0.0,
                "perspective_point_height": 35_785_831.0,
                "sweep_angle_axis": "y"
            })),
            Some(InputCrs::METEOSAT_SEVIRI)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "lambert_azimuthal_equal_area",
                "longitude_of_projection_origin": 10.0,
                "latitude_of_projection_origin": 52.0,
                "false_easting": 4_321_000.0,
                "false_northing": 3_210_000.0
            })),
            Some(InputCrs::EPSG_3035)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "lambert_cylindrical_equal_area",
                "longitude_of_central_meridian": 0.0,
                "standard_parallel": 30.0
            })),
            Some(InputCrs::EaseGrid2Global)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "albers_conical_equal_area",
                "standard_parallel": [29.5, 45.5],
                "longitude_of_central_meridian": -96.0,
                "latitude_of_projection_origin": 23.0
            })),
            Some(InputCrs::EPSG_5070)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "lambert_conformal_conic",
                "standard_parallel": [44.0, 49.0],
                "longitude_of_central_meridian": 3.0,
                "latitude_of_projection_origin": 46.5,
                "false_easting": 700_000.0,
                "false_northing": 6_600_000.0
            })),
            Some(InputCrs::EPSG_2154)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "transverse_mercator",
                "longitude_of_central_meridian": -2.0,
                "latitude_of_projection_origin": 49.0,
                "scale_factor_at_central_meridian": 0.999_601_271_7,
                "false_easting": 400_000.0,
                "false_northing": -100_000.0
            })),
            Some(InputCrs::EPSG_27700)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "polar_stereographic",
                "straight_vertical_longitude_from_pole": -45.0,
                "latitude_of_projection_origin": 90.0,
                "standard_parallel": 70.0
            })),
            Some(InputCrs::EPSG_3413)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "mercator",
                "longitude_of_projection_origin": 0.0,
                "standard_parallel": 0.0
            })),
            Some(InputCrs::WebMercator)
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "latitude_longitude"
            })),
            Some(InputCrs::Geographic)
        );
        // Reject unknown / incomplete / ellipsoidal-mercator CF dicts cleanly
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "rotated_latitude_longitude"
            })),
            None
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "mercator",
                "inverse_flattening": 298.257_223_563
            })),
            None
        );
        assert_eq!(
            InputCrs::from_cf_grid_mapping(&json!({
                "grid_mapping_name": "vertical_perspective"
            })),
            None
        );
    }
}
