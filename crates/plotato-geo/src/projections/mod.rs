//! Pure-Rust geographic map projections, boundary outlines, polyline splitting, and graticules.

mod bounds;
mod forward;
mod graticule;
mod inverse;
mod math;
mod methods;
#[cfg(test)]
mod tests;

pub use bounds::*;
pub use forward::*;
pub use graticule::*;
pub use inverse::*;
use math::*;

use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, PI, SQRT_2};

const SQRT_3: f64 = 1.732_050_807_568_877_2;
const EARTH_RADIUS_M: f64 = 6_378_137.0;
const UTM_K0: f64 = 0.9996;
/// Transition latitude (40°44'11.8") between Sinusoidal and Mollweide in Goode Homolosine.
const GOODE_SWITCH_LAT_DEG: f64 = 40.736_666_666_666_665;
/// Exact vertical offset `sqrt(2) * sin(theta_s) - phi_s` so Mollweide meets Sinusoidal smoothly.
const GOODE_Y_OFFSET: f64 = 0.052_803_527_454_2;
/// Maximum `|y + phi0|` of the spherical American Polyconic projection at `|dlon| = pi` (`lat ≈ 40.909°`).
const POLYCONIC_YMAX: f64 = 2.407_633_359_629;

fn default_39() -> f64 {
    39.0
}

fn default_90() -> f64 {
    90.0
}

fn default_utm_zone() -> u8 {
    31
}

fn default_lcc_parallels() -> (f64, f64) {
    (33.0, 45.0)
}

fn default_geo_height() -> f64 {
    35_785_831.0
}

fn default_nsper_height() -> f64 {
    35_785_831.0
}

fn default_40() -> f64 {
    40.0
}

fn default_45() -> f64 {
    45.0
}

fn default_tpeqd_lon1() -> f64 {
    -60.0
}

fn default_tpeqd_lat1() -> f64 {
    30.0
}

fn default_tpeqd_lon2() -> f64 {
    60.0
}

fn default_tpeqd_lat2() -> f64 {
    30.0
}

// Arthur H. Robinson (1974) lookup table for |lat| = 0, 5, ..., 90 deg.
const ROBINSON_X: [f64; 19] = [
    1.0000, 0.9986, 0.9954, 0.9900, 0.9822, 0.9730, 0.9600, 0.9427, 0.9216, 0.8962, 0.8679, 0.8350,
    0.7986, 0.7597, 0.7186, 0.6732, 0.6213, 0.5722, 0.5322,
];

const ROBINSON_Y: [f64; 19] = [
    0.0000, 0.0620, 0.1240, 0.1860, 0.2480, 0.3100, 0.3720, 0.4340, 0.4958, 0.5571, 0.6176, 0.6769,
    0.7346, 0.7903, 0.8435, 0.8936, 0.9394, 0.9761, 1.0000,
];

const ROBINSON_FXC: f64 = 0.8487;
const ROBINSON_FYC: f64 = 1.3523;

// Šavrič, Patterson & Jenny (2018) Equal Earth polynomial coefficients.
const EQUAL_EARTH_A1: f64 = 1.340264;
const EQUAL_EARTH_A2: f64 = -0.081106;
const EQUAL_EARTH_A3: f64 = 0.000893;
const EQUAL_EARTH_A4: f64 = 0.003796;

/// Supported geographic map projections (51 native Rust projections).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum GeoProjection {
    PlateCarree,
    Mercator,
    #[default]
    Robinson,
    Mollweide,
    Orthographic {
        center_lon: f64,
        center_lat: f64,
    },
    EqualEarth,
    Hammer,
    Aitoff,
    Sinusoidal,
    EckertIV,
    NorthPolarStereo {
        center_lon: f64,
    },
    SouthPolarStereo {
        center_lon: f64,
    },
    KavrayskiyVII {
        center_lon: f64,
    },
    WinkelTripel {
        center_lon: f64,
    },
    NorthPolarAeqd {
        center_lon: f64,
    },
    SouthPolarAeqd {
        center_lon: f64,
    },
    NorthPolarLaea {
        center_lon: f64,
    },
    SouthPolarLaea {
        center_lon: f64,
    },
    NorthPolarGnomonic {
        center_lon: f64,
    },
    SouthPolarGnomonic {
        center_lon: f64,
    },
    LambertConformal {
        #[serde(default)]
        center_lon: f64,
        #[serde(default = "default_39")]
        center_lat: f64,
        #[serde(default = "default_lcc_parallels")]
        std_parallels: (f64, f64),
    },
    AlbersEqualArea {
        #[serde(default)]
        center_lon: f64,
        #[serde(default = "default_39")]
        center_lat: f64,
        #[serde(default = "default_lcc_parallels")]
        std_parallels: (f64, f64),
    },
    LambertAzimuthalEqualArea {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    AzimuthalEquidistant {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    Stereographic {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    Gnomonic {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    TransverseMercator {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    Miller {
        #[serde(default)]
        center_lon: f64,
    },
    EquidistantConic {
        #[serde(default)]
        center_lon: f64,
        #[serde(default = "default_39")]
        center_lat: f64,
        #[serde(default = "default_lcc_parallels")]
        std_parallels: (f64, f64),
    },
    Geostationary {
        #[serde(default)]
        center_lon: f64,
        #[serde(default = "default_geo_height")]
        satellite_height: f64,
    },
    RotatedPole {
        #[serde(default)]
        pole_lon: f64,
        #[serde(default = "default_90")]
        pole_lat: f64,
        #[serde(default)]
        central_rotated_lon: f64,
    },
    InterruptedGoodeHomolosine {
        #[serde(default)]
        center_lon: f64,
    },
    UTM {
        #[serde(default = "default_utm_zone")]
        zone: u8,
        #[serde(default)]
        southern: bool,
    },
    NearsidePerspective {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
        #[serde(default = "default_nsper_height")]
        satellite_height: f64,
    },
    EckertI {
        #[serde(default)]
        center_lon: f64,
    },
    EckertII {
        #[serde(default)]
        center_lon: f64,
    },
    EckertIII {
        #[serde(default)]
        center_lon: f64,
    },
    EckertV {
        #[serde(default)]
        center_lon: f64,
    },
    EckertVI {
        #[serde(default)]
        center_lon: f64,
    },
    Cassini {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    Polyconic {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
    },
    CylindricalEqualArea {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        std_parallel: f64,
    },
    Healpix {
        #[serde(default)]
        center_lon: f64,
    },
    Spilhaus,
    ObliqueMercator {
        #[serde(default)]
        center_lon: f64,
        #[serde(default)]
        center_lat: f64,
        #[serde(default = "default_45")]
        azimuth_deg: f64,
    },
    NaturalEarth {
        #[serde(default)]
        center_lon: f64,
    },
    NaturalEarthII {
        #[serde(default)]
        center_lon: f64,
    },
    WagnerIV {
        #[serde(default)]
        center_lon: f64,
    },
    WagnerVII {
        #[serde(default)]
        center_lon: f64,
    },
    Bonne {
        #[serde(default)]
        center_lon: f64,
        #[serde(default = "default_40")]
        std_parallel: f64,
    },
    TwoPointEquidistant {
        #[serde(default = "default_tpeqd_lon1")]
        lon1: f64,
        #[serde(default = "default_tpeqd_lat1")]
        lat1: f64,
        #[serde(default = "default_tpeqd_lon2")]
        lon2: f64,
        #[serde(default = "default_tpeqd_lat2")]
        lat2: f64,
    },
}

const BUILTIN_PROJECTION_NAMES: &[&str] = &[
    "plate_carree",
    "mercator",
    "robinson",
    "mollweide",
    "orthographic",
    "equal_earth",
    "hammer",
    "aitoff",
    "sinusoidal",
    "eckert_iv",
    "north_polar_stereo",
    "south_polar_stereo",
    "kavrayskiy_vii",
    "winkel_tripel",
    "north_polar_azimuthal_equidistant",
    "south_polar_azimuthal_equidistant",
    "north_polar_lambert_azimuthal_equal_area",
    "south_polar_lambert_azimuthal_equal_area",
    "north_polar_gnomonic",
    "south_polar_gnomonic",
    "lambert_conformal",
    "albers_equal_area",
    "lambert_azimuthal_equal_area",
    "azimuthal_equidistant",
    "stereographic",
    "gnomonic",
    "transverse_mercator",
    "miller",
    "equidistant_conic",
    "geostationary",
    "rotated_pole",
    "interrupted_goode_homolosine",
    "utm",
    "nearside_perspective",
    "eckert_i",
    "eckert_ii",
    "eckert_iii",
    "eckert_v",
    "eckert_vi",
    "cassini",
    "polyconic",
    "cylindrical_equal_area",
    "healpix",
    "spilhaus",
    "oblique_mercator",
    "natural_earth",
    "natural_earth2",
    "wagner4",
    "wagner7",
    "bonne",
    "two_point_equidistant",
];
