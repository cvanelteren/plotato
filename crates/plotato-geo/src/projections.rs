//! Pure-Rust geographic map projections, boundary outlines, polyline splitting, and graticules.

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

impl GeoProjection {
    /// Returns all 51 canonical built-in geographic projection names.
    pub fn builtin_names() -> &'static [&'static str] {
        BUILTIN_PROJECTION_NAMES
    }

    /// Parses a projection name (case-insensitive) with optional center coordinates.
    pub fn from_name(name: &str, center_lon: Option<f64>, center_lat: Option<f64>) -> Option<Self> {
        let clon = center_lon.unwrap_or(0.0);
        let clat = center_lat.unwrap_or(0.0);
        match name.trim().to_ascii_lowercase().as_str() {
            "platecarree" | "plate_carree" | "plate-carree" | "equirectangular" | "pcarree"
            | "cyl" => Some(Self::PlateCarree),
            "mercator" | "merc" => Some(Self::Mercator),
            "robinson" | "robin" => Some(Self::Robinson),
            "mollweide" | "moll" => Some(Self::Mollweide),
            "orthographic" | "ortho" => Some(Self::Orthographic {
                center_lon: clon,
                center_lat: clat,
            }),
            "equal_earth" | "equalearth" | "equal-earth" | "eqearth" => Some(Self::EqualEarth),
            "hammer" => Some(Self::Hammer),
            "aitoff" => Some(Self::Aitoff),
            "sinusoidal" | "sinu" => Some(Self::Sinusoidal),
            "eckert4" | "eck4" | "eckert_iv" | "eckert-iv" => Some(Self::EckertIV),
            "npstere" | "northpolarstereo" | "north_polar_stereo" | "north-polar-stereo" => {
                Some(Self::NorthPolarStereo { center_lon: clon })
            }
            "spstere" | "southpolarstereo" | "south_polar_stereo" | "south-polar-stereo" => {
                Some(Self::SouthPolarStereo { center_lon: clon })
            }
            "kav7" | "kavrayskiy7" | "kavrayskiyvii" | "kavrayskiy_vii" | "kavrayskiy-vii" => {
                Some(Self::KavrayskiyVII { center_lon: clon })
            }
            "wintri" | "winkel_tripel" | "winkeltripel" | "winkel-tripel" => {
                Some(Self::WinkelTripel { center_lon: clon })
            }
            "npaeqd"
            | "north_polar_azimuthal_equidistant"
            | "northpolarazimuthalequidistant"
            | "north-polar-azimuthal-equidistant" => {
                Some(Self::NorthPolarAeqd { center_lon: clon })
            }
            "spaeqd"
            | "south_polar_azimuthal_equidistant"
            | "southpolarazimuthalequidistant"
            | "south-polar-azimuthal-equidistant" => {
                Some(Self::SouthPolarAeqd { center_lon: clon })
            }
            "nplaea"
            | "north_polar_lambert_azimuthal_equal_area"
            | "northpolarlambertazimuthalequalarea"
            | "north-polar-lambert-azimuthal-equal-area" => {
                Some(Self::NorthPolarLaea { center_lon: clon })
            }
            "splaea"
            | "south_polar_lambert_azimuthal_equal_area"
            | "southpolarlambertazimuthalequalarea"
            | "south-polar-lambert-azimuthal-equal-area" => {
                Some(Self::SouthPolarLaea { center_lon: clon })
            }
            "npgnom" | "north_polar_gnomonic" | "northpolargnomonic" | "north-polar-gnomonic" => {
                Some(Self::NorthPolarGnomonic { center_lon: clon })
            }
            "spgnom" | "south_polar_gnomonic" | "southpolargnomonic" | "south-polar-gnomonic" => {
                Some(Self::SouthPolarGnomonic { center_lon: clon })
            }
            "lcc"
            | "lambertconformal"
            | "lambert_conformal"
            | "lambert-conformal"
            | "lambert_conformal_conic"
            | "lambertconformalconic" => Some(Self::LambertConformal {
                center_lon: clon,
                center_lat: center_lat.unwrap_or_else(default_39),
                std_parallels: default_lcc_parallels(),
            }),
            "aea" | "albers" | "albersequalarea" | "albers_equal_area" | "albers-equal-area" => {
                Some(Self::AlbersEqualArea {
                    center_lon: clon,
                    center_lat: center_lat.unwrap_or_else(default_39),
                    std_parallels: default_lcc_parallels(),
                })
            }
            "laea"
            | "lambertazimuthalequalarea"
            | "lambert_azimuthal_equal_area"
            | "lambert-azimuthal-equal-area" => Some(Self::LambertAzimuthalEqualArea {
                center_lon: clon,
                center_lat: clat,
            }),
            "aeqd" | "azimuthalequidistant" | "azimuthal_equidistant" | "azimuthal-equidistant" => {
                Some(Self::AzimuthalEquidistant {
                    center_lon: clon,
                    center_lat: clat,
                })
            }
            "stere" | "stereographic" => Some(Self::Stereographic {
                center_lon: clon,
                center_lat: clat,
            }),
            "gnom" | "gnomonic" => Some(Self::Gnomonic {
                center_lon: clon,
                center_lat: clat,
            }),
            "tmerc" | "transversemercator" | "transverse_mercator" | "transverse-mercator" => {
                Some(Self::TransverseMercator {
                    center_lon: clon,
                    center_lat: clat,
                })
            }
            "mill" | "miller" => Some(Self::Miller { center_lon: clon }),
            "eqdc" | "equidistantconic" | "equidistant_conic" | "equidistant-conic" => {
                Some(Self::EquidistantConic {
                    center_lon: clon,
                    center_lat: center_lat.unwrap_or_else(default_39),
                    std_parallels: default_lcc_parallels(),
                })
            }
            "geos" | "geostationary" => Some(Self::Geostationary {
                center_lon: clon,
                satellite_height: default_geo_height(),
            }),
            "rotpole" | "rotatedpole" | "rotated_pole" | "rotated-pole" => {
                Some(Self::RotatedPole {
                    pole_lon: clon,
                    pole_lat: center_lat.unwrap_or_else(default_90),
                    central_rotated_lon: 0.0,
                })
            }
            "igh"
            | "goode"
            | "goodehomolosine"
            | "goode_homolosine"
            | "goode-homolosine"
            | "interruptedgoodehomolosine"
            | "interrupted_goode_homolosine"
            | "interrupted-goode-homolosine" => {
                Some(Self::InterruptedGoodeHomolosine { center_lon: clon })
            }
            "utm" => {
                let zone = match center_lon {
                    Some(lon) if lon.is_finite() => {
                        let wrapped = normalize_lon_keep_180(lon);
                        (((wrapped + 180.0) / 6.0).floor() as i32).clamp(0, 59) as u8 + 1
                    }
                    _ => default_utm_zone(),
                };
                let southern = center_lat.is_some_and(|lat| lat.is_finite() && lat < 0.0);
                Some(Self::UTM { zone, southern })
            }
            "nsper" | "nearsideperspective" | "nearside_perspective" | "nearside-perspective" => {
                Some(Self::NearsidePerspective {
                    center_lon: clon,
                    center_lat: clat,
                    satellite_height: default_nsper_height(),
                })
            }
            "eck1" | "eckert1" | "eckert_i" | "eckert-i" => {
                Some(Self::EckertI { center_lon: clon })
            }
            "eck2" | "eckert2" | "eckert_ii" | "eckert-ii" => {
                Some(Self::EckertII { center_lon: clon })
            }
            "eck3" | "eckert3" | "eckert_iii" | "eckert-iii" => {
                Some(Self::EckertIII { center_lon: clon })
            }
            "eck5" | "eckert5" | "eckert_v" | "eckert-v" => {
                Some(Self::EckertV { center_lon: clon })
            }
            "eck6" | "eckert6" | "eckert_vi" | "eckert-vi" => {
                Some(Self::EckertVI { center_lon: clon })
            }
            "cass" | "cassini" | "cassini_soldner" | "cassini-soldner" => Some(Self::Cassini {
                center_lon: clon,
                center_lat: clat,
            }),
            "poly" | "polyconic" => Some(Self::Polyconic {
                center_lon: clon,
                center_lat: clat,
            }),
            "cea"
            | "cylindricalequalarea"
            | "cylindrical_equal_area"
            | "cylindrical-equal-area"
            | "lambertcylindrical"
            | "lambert_cylindrical"
            | "lambert-cylindrical"
            | "lambert_cylindrical_equal_area"
            | "lambert-cylindrical-equal-area"
            | "lambertcylindricalequalarea" => Some(Self::CylindricalEqualArea {
                center_lon: clon,
                std_parallel:
                    crate::extra_proj::historic_and_presets::LAMBERT_CYLINDRICAL_STD_PARALLEL_DEG,
            }),
            "behrmann" => Some(Self::CylindricalEqualArea {
                center_lon: clon,
                std_parallel: crate::extra_proj::historic_and_presets::BEHRMANN_STD_PARALLEL_DEG,
            }),
            "gall" | "peters" | "gall_peters" | "gall-peters" | "gallpeters" => {
                Some(Self::CylindricalEqualArea {
                    center_lon: clon,
                    std_parallel:
                        crate::extra_proj::historic_and_presets::GALL_PETERS_STD_PARALLEL_DEG,
                })
            }
            "hobo_dyer" | "hobo-dyer" | "hobodyer" => Some(Self::CylindricalEqualArea {
                center_lon: clon,
                std_parallel: crate::extra_proj::historic_and_presets::HOBO_DYER_STD_PARALLEL_DEG,
            }),
            "europp" | "euro_pp" | "euro-pp" => Some(Self::UTM {
                zone: crate::extra_proj::historic_and_presets::EUROPP_UTM_ZONE,
                southern: crate::extra_proj::historic_and_presets::EUROPP_UTM_SOUTHERN,
            }),
            "osgb" | "osgb36" | "osgb_1936" | "osgb-1936" | "british_national_grid" | "bng" => {
                Some(Self::TransverseMercator {
                    center_lon: center_lon
                        .unwrap_or(crate::extra_proj::historic_and_presets::OSGB_CENTER_LON_DEG),
                    center_lat: center_lat
                        .unwrap_or(crate::extra_proj::historic_and_presets::OSGB_CENTER_LAT_DEG),
                })
            }
            "healpix" | "hpx" => Some(Self::Healpix { center_lon: clon }),
            "spilhaus" => Some(Self::Spilhaus),
            "oblique_mercator"
            | "obliquemercator"
            | "oblique-mercator"
            | "omerc"
            | "hotine"
            | "hotine_oblique_mercator"
            | "hotine-oblique-mercator" => Some(Self::ObliqueMercator {
                center_lon: clon,
                center_lat: clat,
                azimuth_deg: default_45(),
            }),
            "natural_earth" | "naturalearth" | "natural-earth" | "natearth" | "ne1"
            | "natural_earth1" | "natural-earth1" | "natural_earth_i" | "natural-earth-i" => {
                Some(Self::NaturalEarth { center_lon: clon })
            }
            "natural_earth2" | "naturalearth2" | "natural-earth2" | "natural_earth_2"
            | "natural-earth-2" | "natural_earth_ii" | "natural-earth-ii" | "natearth2" | "ne2" => {
                Some(Self::NaturalEarthII { center_lon: clon })
            }
            "wagner4" | "wag4" | "wagner_iv" | "wagner-iv" | "wagneriv" | "wagner_4"
            | "wagner-4" | "putp2p" => Some(Self::WagnerIV { center_lon: clon }),
            "wagner7" | "wag7" | "wagner_vii" | "wagner-vii" | "wagnervii" | "wagner_7"
            | "wagner-7" => Some(Self::WagnerVII { center_lon: clon }),
            "bonne" => Some(Self::Bonne {
                center_lon: clon,
                std_parallel: center_lat.unwrap_or_else(default_40),
            }),
            "werner" => Some(Self::Bonne {
                center_lon: clon,
                std_parallel: 90.0,
            }),
            "two_point_equidistant" | "twopointequidistant" | "two-point-equidistant" | "tpeqd" => {
                Some(Self::TwoPointEquidistant {
                    lon1: match center_lon {
                        Some(c) if c.is_finite() => normalize_lon_keep_180(c - 60.0),
                        _ => default_tpeqd_lon1(),
                    },
                    lat1: match center_lat {
                        Some(c) if c.is_finite() => c.clamp(-80.0, 80.0),
                        _ => default_tpeqd_lat1(),
                    },
                    lon2: match center_lon {
                        Some(c) if c.is_finite() => normalize_lon_keep_180(c + 60.0),
                        _ => default_tpeqd_lon2(),
                    },
                    lat2: match center_lat {
                        Some(c) if c.is_finite() => c.clamp(-80.0, 80.0),
                        _ => default_tpeqd_lat2(),
                    },
                })
            }
            _ => None,
        }
    }

    /// Returns the canonical snake_case identifier for this projection.
    pub fn canonical_name(&self) -> &'static str {
        match self {
            Self::PlateCarree => "plate_carree",
            Self::Mercator => "mercator",
            Self::Robinson => "robinson",
            Self::Mollweide => "mollweide",
            Self::Orthographic { .. } => "orthographic",
            Self::EqualEarth => "equal_earth",
            Self::Hammer => "hammer",
            Self::Aitoff => "aitoff",
            Self::Sinusoidal => "sinusoidal",
            Self::EckertIV => "eckert_iv",
            Self::NorthPolarStereo { .. } => "north_polar_stereo",
            Self::SouthPolarStereo { .. } => "south_polar_stereo",
            Self::KavrayskiyVII { .. } => "kavrayskiy_vii",
            Self::WinkelTripel { .. } => "winkel_tripel",
            Self::NorthPolarAeqd { .. } => "north_polar_azimuthal_equidistant",
            Self::SouthPolarAeqd { .. } => "south_polar_azimuthal_equidistant",
            Self::NorthPolarLaea { .. } => "north_polar_lambert_azimuthal_equal_area",
            Self::SouthPolarLaea { .. } => "south_polar_lambert_azimuthal_equal_area",
            Self::NorthPolarGnomonic { .. } => "north_polar_gnomonic",
            Self::SouthPolarGnomonic { .. } => "south_polar_gnomonic",
            Self::LambertConformal { .. } => "lambert_conformal",
            Self::AlbersEqualArea { .. } => "albers_equal_area",
            Self::LambertAzimuthalEqualArea { .. } => "lambert_azimuthal_equal_area",
            Self::AzimuthalEquidistant { .. } => "azimuthal_equidistant",
            Self::Stereographic { .. } => "stereographic",
            Self::Gnomonic { .. } => "gnomonic",
            Self::TransverseMercator { .. } => "transverse_mercator",
            Self::Miller { .. } => "miller",
            Self::EquidistantConic { .. } => "equidistant_conic",
            Self::Geostationary { .. } => "geostationary",
            Self::RotatedPole { .. } => "rotated_pole",
            Self::InterruptedGoodeHomolosine { .. } => "interrupted_goode_homolosine",
            Self::UTM { .. } => "utm",
            Self::NearsidePerspective { .. } => "nearside_perspective",
            Self::EckertI { .. } => "eckert_i",
            Self::EckertII { .. } => "eckert_ii",
            Self::EckertIII { .. } => "eckert_iii",
            Self::EckertV { .. } => "eckert_v",
            Self::EckertVI { .. } => "eckert_vi",
            Self::Cassini { .. } => "cassini",
            Self::Polyconic { .. } => "polyconic",
            Self::CylindricalEqualArea { .. } => "cylindrical_equal_area",
            Self::Healpix { .. } => "healpix",
            Self::Spilhaus => "spilhaus",
            Self::ObliqueMercator { .. } => "oblique_mercator",
            Self::NaturalEarth { .. } => "natural_earth",
            Self::NaturalEarthII { .. } => "natural_earth2",
            Self::WagnerIV { .. } => "wagner4",
            Self::WagnerVII { .. } => "wagner7",
            Self::Bonne { .. } => "bonne",
            Self::TwoPointEquidistant { .. } => "two_point_equidistant",
        }
    }

    /// Alias for [`Self::canonical_name`].
    pub fn name(&self) -> &'static str {
        self.canonical_name()
    }

    /// Returns `true` if this is one of the 8 polar-aspect projections.
    pub fn is_polar(&self) -> bool {
        matches!(
            self,
            Self::NorthPolarStereo { .. }
                | Self::SouthPolarStereo { .. }
                | Self::NorthPolarAeqd { .. }
                | Self::SouthPolarAeqd { .. }
                | Self::NorthPolarLaea { .. }
                | Self::SouthPolarLaea { .. }
                | Self::NorthPolarGnomonic { .. }
                | Self::SouthPolarGnomonic { .. }
        )
    }

    /// Returns `true` if this projection covers the full globe without hemisphere/polar clipping.
    pub fn is_global(&self) -> bool {
        matches!(
            self,
            Self::PlateCarree
                | Self::Mercator
                | Self::Robinson
                | Self::Mollweide
                | Self::EqualEarth
                | Self::Hammer
                | Self::Aitoff
                | Self::Sinusoidal
                | Self::EckertIV
                | Self::KavrayskiyVII { .. }
                | Self::WinkelTripel { .. }
                | Self::Miller { .. }
                | Self::RotatedPole { .. }
                | Self::InterruptedGoodeHomolosine { .. }
                | Self::EckertI { .. }
                | Self::EckertII { .. }
                | Self::EckertIII { .. }
                | Self::EckertV { .. }
                | Self::EckertVI { .. }
                | Self::Cassini { .. }
                | Self::Polyconic { .. }
                | Self::CylindricalEqualArea { .. }
                | Self::Healpix { .. }
                | Self::Spilhaus
                | Self::NaturalEarth { .. }
                | Self::NaturalEarthII { .. }
                | Self::WagnerIV { .. }
                | Self::WagnerVII { .. }
                | Self::Bonne { .. }
                | Self::TwoPointEquidistant { .. }
        )
    }

    /// Returns `true` if this projection variant carries its own `center_lon` field.
    pub fn has_own_center_lon(&self) -> bool {
        !matches!(
            self,
            Self::PlateCarree
                | Self::Mercator
                | Self::Robinson
                | Self::Mollweide
                | Self::EqualEarth
                | Self::Hammer
                | Self::Aitoff
                | Self::Sinusoidal
                | Self::EckertIV
        )
    }

    /// Returns the projection's own `center_lon` if present, otherwise `fallback_center_lon`.
    pub fn effective_center_lon(&self, fallback_center_lon: f64) -> f64 {
        match *self {
            Self::Orthographic { center_lon, .. }
            | Self::NorthPolarStereo { center_lon }
            | Self::SouthPolarStereo { center_lon }
            | Self::KavrayskiyVII { center_lon }
            | Self::WinkelTripel { center_lon }
            | Self::NorthPolarAeqd { center_lon }
            | Self::SouthPolarAeqd { center_lon }
            | Self::NorthPolarLaea { center_lon }
            | Self::SouthPolarLaea { center_lon }
            | Self::NorthPolarGnomonic { center_lon }
            | Self::SouthPolarGnomonic { center_lon }
            | Self::LambertConformal { center_lon, .. }
            | Self::AlbersEqualArea { center_lon, .. }
            | Self::LambertAzimuthalEqualArea { center_lon, .. }
            | Self::AzimuthalEquidistant { center_lon, .. }
            | Self::Stereographic { center_lon, .. }
            | Self::Gnomonic { center_lon, .. }
            | Self::TransverseMercator { center_lon, .. }
            | Self::Miller { center_lon }
            | Self::EquidistantConic { center_lon, .. }
            | Self::Geostationary { center_lon, .. }
            | Self::InterruptedGoodeHomolosine { center_lon }
            | Self::NearsidePerspective { center_lon, .. }
            | Self::EckertI { center_lon }
            | Self::EckertII { center_lon }
            | Self::EckertIII { center_lon }
            | Self::EckertV { center_lon }
            | Self::EckertVI { center_lon }
            | Self::Cassini { center_lon, .. }
            | Self::Polyconic { center_lon, .. }
            | Self::CylindricalEqualArea { center_lon, .. }
            | Self::Healpix { center_lon }
            | Self::ObliqueMercator { center_lon, .. }
            | Self::NaturalEarth { center_lon }
            | Self::NaturalEarthII { center_lon }
            | Self::WagnerIV { center_lon }
            | Self::WagnerVII { center_lon }
            | Self::Bonne { center_lon, .. } => center_lon,
            Self::Spilhaus => crate::extra_proj::spilhaus::SPILHAUS_CENTER_LON_DEG,
            Self::TwoPointEquidistant {
                lon1,
                lat1,
                lon2,
                lat2,
            } => tpeqd_half_sep_and_mid_lon(lon1, lat1, lon2, lat2)
                .map(|(_, mid_lon)| mid_lon)
                .unwrap_or(fallback_center_lon),
            Self::UTM { zone, .. } => utm_central_meridian(zone),
            Self::RotatedPole {
                central_rotated_lon,
                ..
            } => central_rotated_lon,
            _ => fallback_center_lon,
        }
    }

    /// Returns the central longitude (in degrees) of this projection (`0.0` if unshifted).
    pub fn center_lon(&self) -> f64 {
        self.effective_center_lon(0.0)
    }

    /// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, or `None` if hidden/invalid.
    pub fn project(&self, lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
        project_lonlat(lon_deg, lat_deg, *self)
    }

    /// Inverse-projects map coordinates `(x, y)` back to `(lon_deg, lat_deg)`, or `None` if outside the projection domain.
    pub fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        inverse_project_lonlat(x, y, *self)
    }

    /// Returns `(xmin, xmax, ymin, ymax)` projected bounds for this projection.
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        projection_bounds(*self)
    }
}

#[inline]
fn normalize_lon_keep_180(lon_deg: f64) -> f64 {
    if (-180.0..=180.0).contains(&lon_deg) {
        lon_deg
    } else {
        let wrapped = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
        if wrapped == -180.0 && lon_deg > 0.0 {
            180.0
        } else {
            wrapped
        }
    }
}

/// Smooth C1 Catmull-Rom Hermite interpolation over Robinson's 5-degree table.
#[inline]
fn robinson_interp(table: &[f64; 19], abs_lat_deg: f64, even_symmetry: bool) -> f64 {
    let clamped = abs_lat_deg.clamp(0.0, 90.0);
    if clamped >= 90.0 {
        return table[18];
    }
    let pos = clamped / 5.0;
    let idx = (pos.floor() as usize).min(17);
    let t = pos - (idx as f64);

    let p1 = table[idx];
    let p2 = table[idx + 1];
    let p0 = if idx == 0 {
        if even_symmetry { table[1] } else { -table[1] }
    } else {
        table[idx - 1]
    };
    let p3 = if idx + 2 <= 18 {
        table[idx + 2]
    } else {
        // Quadratic extrapolation for ghost sample at 95 deg.
        3.0 * table[18] - 3.0 * table[17] + table[16]
    };

    let m1 = 0.5 * (p2 - p0);
    let m2 = 0.5 * (p3 - p1);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    h00 * p1 + h10 * m1 + h01 * p2 + h11 * m2
}

#[inline]
fn mollweide_theta(lat_rad: f64) -> f64 {
    if lat_rad.abs() >= FRAC_PI_2 - 1e-12 {
        return lat_rad.signum() * FRAC_PI_2;
    }
    let target = PI * lat_rad.sin();
    let mut theta = lat_rad;
    for _ in 0..32 {
        let two_t = 2.0 * theta;
        let f = two_t + two_t.sin() - target;
        let df = 2.0 + 2.0 * two_t.cos();
        if df.abs() < 1e-14 {
            break;
        }
        let delta = f / df;
        theta = (theta - delta).clamp(-FRAC_PI_2, FRAC_PI_2);
        if delta.abs() < 1e-13 {
            break;
        }
    }
    theta
}

#[inline]
fn equal_earth_y(theta: f64) -> f64 {
    let t2 = theta * theta;
    let t6 = t2 * t2 * t2;
    theta * (EQUAL_EARTH_A1 + EQUAL_EARTH_A2 * t2 + t6 * (EQUAL_EARTH_A3 + EQUAL_EARTH_A4 * t2))
}

#[derive(Debug, Clone, Copy)]
enum LccParams {
    Cylindrical { phi0: f64 },
    Conic { n: f64, f: f64, rho0: f64 },
}

#[inline]
fn lcc_params(center_lat: f64, std_parallels: (f64, f64)) -> Option<LccParams> {
    let (p1_deg, p2_deg) = std_parallels;
    if !center_lat.is_finite() || !p1_deg.is_finite() || !p2_deg.is_finite() {
        return None;
    }
    let phi0 = center_lat.clamp(-89.9, 89.9).to_radians();
    let phi1 = p1_deg.clamp(-89.9, 89.9).to_radians();
    let phi2 = p2_deg.clamp(-89.9, 89.9).to_radians();
    if (phi1 + phi2).abs() < 1e-7 {
        return Some(LccParams::Cylindrical { phi0 });
    }
    let n = if (phi1 - phi2).abs() < 1e-7 {
        phi1.sin()
    } else {
        let num = (phi1.cos() / phi2.cos()).ln();
        let den = ((FRAC_PI_4 + 0.5 * phi2).tan() / (FRAC_PI_4 + 0.5 * phi1).tan()).ln();
        if den.abs() < 1e-14 {
            return Some(LccParams::Cylindrical { phi0 });
        }
        num / den
    };
    if !n.is_finite() || n.abs() < 1e-7 {
        return Some(LccParams::Cylindrical { phi0 });
    }
    let f = (phi1.cos() * (FRAC_PI_4 + 0.5 * phi1).tan().powf(n)) / n;
    let rho0 = f / (FRAC_PI_4 + 0.5 * phi0).tan().powf(n);
    Some(LccParams::Conic { n, f, rho0 })
}

#[derive(Debug, Clone, Copy)]
enum AlbersParams {
    Cylindrical { cos_phi1: f64, sin_phi0: f64 },
    Conic { n: f64, c: f64, rho0: f64 },
}

#[inline]
fn albers_params(center_lat: f64, std_parallels: (f64, f64)) -> Option<AlbersParams> {
    let (p1_deg, p2_deg) = std_parallels;
    if !center_lat.is_finite() || !p1_deg.is_finite() || !p2_deg.is_finite() {
        return None;
    }
    let phi0 = center_lat.clamp(-90.0, 90.0).to_radians();
    let phi1 = p1_deg.clamp(-89.9, 89.9).to_radians();
    let phi2 = p2_deg.clamp(-89.9, 89.9).to_radians();
    let n = 0.5 * (phi1.sin() + phi2.sin());
    if n.abs() < 1e-7 {
        return Some(AlbersParams::Cylindrical {
            cos_phi1: phi1.cos().max(1e-7),
            sin_phi0: phi0.sin(),
        });
    }
    let c = phi1.cos().powi(2) + 2.0 * n * phi1.sin();
    let rho0 = (c - 2.0 * n * phi0.sin()).max(0.0).sqrt() / n;
    Some(AlbersParams::Conic { n, c, rho0 })
}

#[derive(Debug, Clone, Copy)]
enum EqdcParams {
    Cylindrical { cos_phi1: f64, phi0: f64 },
    Conic { n: f64, g: f64, rho0: f64 },
}

#[inline]
fn eqdc_params(center_lat: f64, std_parallels: (f64, f64)) -> Option<EqdcParams> {
    let (p1_deg, p2_deg) = std_parallels;
    if !center_lat.is_finite() || !p1_deg.is_finite() || !p2_deg.is_finite() {
        return None;
    }
    let phi0 = center_lat.clamp(-90.0, 90.0).to_radians();
    let phi1 = p1_deg.clamp(-89.9, 89.9).to_radians();
    let phi2 = p2_deg.clamp(-89.9, 89.9).to_radians();
    if (phi1 + phi2).abs() < 1e-7 {
        return Some(EqdcParams::Cylindrical {
            cos_phi1: phi1.cos().max(1e-7),
            phi0,
        });
    }
    let n = if (phi1 - phi2).abs() < 1e-7 {
        phi1.sin()
    } else {
        (phi1.cos() - phi2.cos()) / (phi2 - phi1)
    };
    if !n.is_finite() || n.abs() < 1e-7 {
        return Some(EqdcParams::Cylindrical {
            cos_phi1: phi1.cos().max(1e-7),
            phi0,
        });
    }
    let g = phi1.cos() / n + phi1;
    let rho0 = g - phi0;
    Some(EqdcParams::Conic { n, g, rho0 })
}

#[inline]
fn geostationary_radius(satellite_height: f64) -> Option<(f64, f64)> {
    if !satellite_height.is_finite() || satellite_height <= 0.0 {
        return None;
    }
    let p = 1.0 + satellite_height / EARTH_RADIUS_M;
    let rmax = ((p - 1.0) / (p + 1.0)).sqrt();
    Some((p, rmax))
}

#[inline]
fn utm_central_meridian(zone: u8) -> f64 {
    let z = zone.clamp(1, 60) as f64;
    (z - 1.0) * 6.0 - 180.0 + 3.0
}

/// Returns `(lon_lo_deg, lon_hi_deg, central_meridian_deg)` for the 6 standard land-centered
/// lobes of the Interrupted Goode Homolosine projection.
#[inline]
fn goode_lobe(dlon_deg: f64, north: bool) -> (f64, f64, f64) {
    if north {
        if dlon_deg <= -40.0 {
            (-180.0, -40.0, -100.0)
        } else {
            (-40.0, 180.0, 30.0)
        }
    } else if dlon_deg <= -100.0 {
        (-180.0, -100.0, -160.0)
    } else if dlon_deg <= -20.0 {
        (-100.0, -20.0, -60.0)
    } else if dlon_deg <= 80.0 {
        (-20.0, 80.0, 20.0)
    } else {
        (80.0, 180.0, 140.0)
    }
}

#[inline]
fn goode_project_lobe(dlon_deg: f64, lat_deg: f64, lon_m_deg: f64) -> [f64; 2] {
    let lon_m = lon_m_deg.to_radians();
    let dlon = (dlon_deg - lon_m_deg).to_radians();
    let lat_rad = lat_deg.to_radians();
    if lat_deg.abs() <= GOODE_SWITCH_LAT_DEG {
        [lon_m + dlon * lat_rad.cos(), lat_rad]
    } else {
        let theta = mollweide_theta(lat_rad);
        let cos_theta = if lat_deg.abs() >= 90.0 - 1e-12 {
            0.0
        } else {
            theta.cos()
        };
        let x = lon_m + (2.0 * SQRT_2 / PI) * dlon * cos_theta;
        let y = lat_deg.signum() * (SQRT_2 * theta.abs().sin() - GOODE_Y_OFFSET);
        [x, y]
    }
}

#[inline]
fn eckert6_theta(lat_rad: f64) -> f64 {
    let target = (1.0 + FRAC_PI_2) * lat_rad.sin();
    let mut th = lat_rad;
    for _ in 0..24 {
        let (st, ct) = th.sin_cos();
        let f = th + st - target;
        let df = 1.0 + ct;
        if df.abs() < 1e-14 {
            break;
        }
        let d = f / df;
        th = (th - d).clamp(-FRAC_PI_2, FRAC_PI_2);
        if d.abs() < 1e-13 {
            break;
        }
    }
    th
}

#[inline]
fn nearside_perspective_inverse(
    x: f64,
    y: f64,
    center_lon: f64,
    center_lat: f64,
    satellite_height: f64,
) -> Option<(f64, f64)> {
    if !center_lon.is_finite() || !center_lat.is_finite() {
        return None;
    }
    let (p, rmax) = geostationary_radius(satellite_height)?;
    let rho = x.hypot(y);
    if rho > rmax + 1e-6 {
        return None;
    }
    let clat_c = center_lat.clamp(-90.0, 90.0);
    if rho < 1e-12 {
        return Some((normalize_lon_keep_180(center_lon), clat_c));
    }
    let rho_c = rho.min(rmax);
    let u = rho_c / (p - 1.0);
    let u2 = u * u;
    let disc = (1.0 - rho_c * rho_c * (p + 1.0) / (p - 1.0)).max(0.0);
    let cos_c = (u2 * p + disc.sqrt()) / (1.0 + u2);
    let sin_c = u * (p - cos_c);
    let (s0, c0) = clat_c.to_radians().sin_cos();
    let lat = (cos_c * s0 + (y * sin_c * c0) / rho)
        .clamp(-1.0, 1.0)
        .asin()
        .to_degrees();
    let dlon = (x * sin_c)
        .atan2(rho * c0 * cos_c - y * s0 * sin_c)
        .to_degrees();
    Some((normalize_lon_keep_180(center_lon + dlon), lat))
}

/// 2D Newton-Raphson inverse for pseudocylindrical/compromise projections without closed-form inverse
/// (`Aitoff`, `WinkelTripel`).
fn newton_2d_inverse(x: f64, y: f64, proj: GeoProjection, center_lon: f64) -> Option<(f64, f64)> {
    let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
    if x < xmin - 1e-6 || x > xmax + 1e-6 || y < ymin - 1e-6 || y > ymax + 1e-6 {
        return None;
    }
    let mut lon = (x / xmax.max(1e-9) * 180.0).clamp(-180.0, 180.0);
    let mut lat = (y / ymax.max(1e-9) * 90.0).clamp(-89.999, 89.999);
    let eps = 1e-5;
    for _ in 0..24 {
        let [fx, fy] = project_lonlat(lon + center_lon, lat, proj)?;
        let rx = fx - x;
        let ry = fy - y;
        if rx.abs() < 1e-11 && ry.abs() < 1e-11 {
            return Some((
                normalize_lon_keep_180(lon + center_lon),
                lat.clamp(-90.0, 90.0),
            ));
        }
        let lon_p = (lon + eps).min(180.0);
        let lon_m = (lon - eps).max(-180.0);
        let dlon_step = (lon_p - lon_m).max(1e-9);
        let [fx_lp, fy_lp] = project_lonlat(lon_p + center_lon, lat, proj)?;
        let [fx_lm, fy_lm] = project_lonlat(lon_m + center_lon, lat, proj)?;

        let lat_p = (lat + eps).min(90.0);
        let lat_m = (lat - eps).max(-90.0);
        let dlat_step = (lat_p - lat_m).max(1e-9);
        let [fx_bp, fy_bp] = project_lonlat(lon + center_lon, lat_p, proj)?;
        let [fx_bm, fy_bm] = project_lonlat(lon + center_lon, lat_m, proj)?;

        let j00 = (fx_lp - fx_lm) / dlon_step;
        let j10 = (fy_lp - fy_lm) / dlon_step;
        let j01 = (fx_bp - fx_bm) / dlat_step;
        let j11 = (fy_bp - fy_bm) / dlat_step;
        let det = j00 * j11 - j01 * j10;
        if det.abs() < 1e-14 {
            break;
        }
        let step_lon = (j11 * rx - j01 * ry) / det;
        let step_lat = (-j10 * rx + j00 * ry) / det;
        lon = (lon - step_lon.clamp(-30.0, 30.0)).clamp(-180.0, 180.0);
        lat = (lat - step_lat.clamp(-20.0, 20.0)).clamp(-90.0, 90.0);
    }
    let [fx, fy] = project_lonlat(lon + center_lon, lat, proj)?;
    if (fx - x).hypot(fy - y) < 1e-4 {
        Some((
            normalize_lon_keep_180(lon + center_lon),
            lat.clamp(-90.0, 90.0),
        ))
    } else {
        None
    }
}

#[inline]
fn conic_sector_bounds(rho0: f64, rho_a: f64, rho_b: f64, n: f64) -> (f64, f64, f64, f64) {
    let theta_max = (n.abs() * PI).min(PI);
    let mut angles = Vec::with_capacity(7);
    angles.push(-theta_max);
    angles.push(0.0);
    angles.push(theta_max);
    if theta_max >= FRAC_PI_2 {
        angles.push(-FRAC_PI_2);
        angles.push(FRAC_PI_2);
    }
    if theta_max >= PI {
        angles.push(-PI);
        angles.push(PI);
    }
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for rho in [rho_a, rho_b] {
        for &theta in &angles {
            let x = rho * theta.sin();
            let y = rho0 - rho * theta.cos();
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    }
    (xmin, xmax, ymin, ymax)
}

#[inline]
fn oblique_mercator_v_max() -> f64 {
    85.0_f64.to_radians().sin().atanh()
}

#[inline]
fn oblique_mercator_bounds(azimuth_deg: f64) -> (f64, f64, f64, f64) {
    let vmax = oblique_mercator_v_max();
    if !azimuth_deg.is_finite() {
        return (-PI, PI, -vmax, vmax);
    }
    let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
    let xmax = PI * sa.abs() + vmax * ca.abs();
    let ymax = PI * ca.abs() + vmax * sa.abs();
    (-xmax, xmax, -ymax, ymax)
}

fn oblique_mercator_boundary(azimuth_deg: f64) -> Vec<[f64; 2]> {
    let vmax = oblique_mercator_v_max();
    if !azimuth_deg.is_finite() {
        return rect_boundary(-PI, PI, -vmax, vmax);
    }
    let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
    let corners = [
        [-PI, -vmax],
        [PI, -vmax],
        [PI, vmax],
        [-PI, vmax],
        [-PI, -vmax],
    ];
    corners
        .into_iter()
        .map(|[u, v]| [u * sa - v * ca, u * ca + v * sa])
        .collect()
}

#[inline]
fn tpeqd_half_sep_and_mid_lon(
    lon1_deg: f64,
    lat1_deg: f64,
    lon2_deg: f64,
    lat2_deg: f64,
) -> Option<(f64, f64)> {
    if !lon1_deg.is_finite()
        || !lat1_deg.is_finite()
        || !lon2_deg.is_finite()
        || !lat2_deg.is_finite()
    {
        return None;
    }
    let (s1, c1) = lat1_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    let (sl1, cl1) = lon1_deg.to_radians().sin_cos();
    let p1 = [c1 * cl1, c1 * sl1, s1];

    let (s2, c2) = lat2_deg.clamp(-90.0, 90.0).to_radians().sin_cos();
    let (sl2, cl2) = lon2_deg.to_radians().sin_cos();
    let p2 = [c2 * cl2, c2 * sl2, s2];

    let sum = [p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2]];
    let diff = [p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]];
    let sum_norm = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
    let diff_norm = (diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2]).sqrt();
    if sum_norm < 1e-9 || diff_norm < 1e-9 {
        return None;
    }
    let d = diff_norm.atan2(sum_norm);
    if d <= 1e-9 || (FRAC_PI_2 - d) <= 1e-9 {
        return None;
    }
    let mid_lon = normalize_lon_keep_180(sum[1].atan2(sum[0]).to_degrees());
    Some((d, mid_lon))
}

fn bonne_bounds(std_parallel: f64) -> (f64, f64, f64, f64) {
    if !std_parallel.is_finite() {
        return (-PI, PI, -FRAC_PI_2, FRAC_PI_2);
    }
    let std_lat = std_parallel.clamp(-90.0, 90.0);
    if std_lat.abs() < 1e-6 {
        return (-PI, PI, -FRAC_PI_2, FRAC_PI_2);
    }
    let phi1 = std_lat.to_radians();
    let cot_phi1 = if (phi1.abs() - FRAC_PI_2).abs() < 1e-12 {
        0.0
    } else {
        phi1.cos() / phi1.sin()
    };
    let mut xmax = 0.0_f64;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    const STEPS: usize = 360;
    for i in 0..=STEPS {
        let lat = -90.0 + 180.0 * (i as f64) / (STEPS as f64);
        if let Some([_, y0]) =
            crate::extra_proj::historic_and_presets::bonne_forward(0.0, lat, 0.0, std_lat)
        {
            ymin = ymin.min(y0);
            ymax = ymax.max(y0);
        }
        if let Some([x_limb, y_limb]) =
            crate::extra_proj::historic_and_presets::bonne_forward(180.0, lat, 0.0, std_lat)
        {
            xmax = xmax.max(x_limb.abs());
            ymin = ymin.min(y_limb);
            ymax = ymax.max(y_limb);
        }
        let phi = lat.to_radians();
        let rho = cot_phi1 + phi1 - phi;
        if rho.abs() > 1e-12 {
            let e_max = (PI * phi.cos() / rho).abs();
            if e_max > FRAC_PI_2 {
                xmax = xmax.max(rho.abs());
                ymin = ymin.min(cot_phi1);
                ymax = ymax.max(cot_phi1);
            }
        }
    }
    if xmax > 0.0 && ymin.is_finite() && ymax.is_finite() && ymin < ymax {
        (-xmax, xmax, ymin, ymax)
    } else {
        (-PI, PI, -FRAC_PI_2, FRAC_PI_2)
    }
}

#[inline]
fn healpix_polar_lobe(lon_deg: f64, lat_deg: f64, center_lon: f64) -> Option<(bool, isize)> {
    let sin_lat = lat_deg.clamp(-90.0, 90.0).to_radians().sin();
    if sin_lat.abs() <= 2.0 / 3.0 {
        return None;
    }
    let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
    let lobe = (((dlon + PI) * std::f64::consts::FRAC_2_PI).floor() as isize).clamp(0, 3);
    Some((lat_deg >= 0.0, lobe))
}

fn ellipse_boundary(a: f64, b: f64) -> Vec<[f64; 2]> {
    const N: usize = 128;
    let mut pts = Vec::with_capacity(N + 1);
    for i in 0..=N {
        if i == 0 || i == N {
            pts.push([a, 0.0]);
        } else {
            let angle = (2.0 * PI * (i as f64)) / (N as f64);
            pts.push([a * angle.cos(), b * angle.sin()]);
        }
    }
    pts
}

/// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, or `None` if hidden/invalid.
pub fn project_lonlat(lon_deg: f64, lat_deg: f64, proj: GeoProjection) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lat_deg = lat_deg.clamp(-90.0, 90.0);

    match proj {
        GeoProjection::PlateCarree => {
            let lon = normalize_lon_keep_180(lon_deg);
            Some([lon, lat_deg])
        }
        GeoProjection::Mercator => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
            let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln();
            Some([lon_rad, y])
        }
        GeoProjection::Robinson => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let abs_lat = lat_deg.abs();
            let xf = robinson_interp(&ROBINSON_X, abs_lat, true);
            let yf = robinson_interp(&ROBINSON_Y, abs_lat, false);
            let x = ROBINSON_FXC * lon_rad * xf;
            let y = if lat_deg == 0.0 {
                0.0
            } else {
                ROBINSON_FYC * lat_deg.signum() * yf
            };
            Some([x, y])
        }
        GeoProjection::Mollweide => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let theta = mollweide_theta(lat_deg.to_radians());
            let cos_theta = if lat_deg.abs() >= 90.0 - 1e-12 {
                0.0
            } else {
                theta.cos()
            };
            let x = (2.0 * SQRT_2 / PI) * lon_rad * cos_theta;
            let y = SQRT_2 * theta.sin();
            Some([x, y])
        }
        GeoProjection::Orthographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lon = lon_deg.to_radians();
            let lat = lat_deg.to_radians();
            let lon0 = center_lon.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = lon - lon0;
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < -1e-12 {
                return None;
            }
            let x = lat.cos() * dlon.sin();
            let y = lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos();
            Some([x, y])
        }
        GeoProjection::EqualEarth => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let sin_theta = (SQRT_3 * 0.5 * lat_rad.sin()).clamp(-1.0, 1.0);
            let theta = sin_theta.asin();
            let t2 = theta * theta;
            let t6 = t2 * t2 * t2;
            let denom = 3.0
                * (EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2));
            let x = (2.0 * SQRT_3 * lon_rad * theta.cos()) / denom;
            let y = equal_earth_y(theta);
            Some([x, y])
        }
        GeoProjection::Hammer => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let half = 0.5 * lon_rad;
            let denom = (1.0 + lat_rad.cos() * half.cos()).max(1e-12).sqrt();
            let x = 2.0 * SQRT_2 * lat_rad.cos() * half.sin() / denom;
            let y = SQRT_2 * lat_rad.sin() / denom;
            Some([x, y])
        }
        GeoProjection::Aitoff => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let half = 0.5 * lon_rad;
            let alpha = (lat_rad.cos() * half.cos()).clamp(-1.0, 1.0).acos();
            let sinc = if alpha.abs() < 1e-12 {
                1.0
            } else {
                alpha.sin() / alpha
            };
            let x = 2.0 * lat_rad.cos() * half.sin() / sinc;
            let y = lat_rad.sin() / sinc;
            Some([x, y])
        }
        GeoProjection::Sinusoidal => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            Some([lon_rad * lat_rad.cos(), lat_rad])
        }
        GeoProjection::EckertIV => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let target = (2.0 + FRAC_PI_2) * lat_rad.sin();
            let mut th = 0.5 * lat_rad;
            for _ in 0..16 {
                let (st, ct) = th.sin_cos();
                let f = th + st * ct + 2.0 * st - target;
                let df = 2.0 * ct * (1.0 + ct);
                if df.abs() < 1e-12 {
                    break;
                }
                let d = f / df;
                th = (th - d).clamp(-FRAC_PI_2, FRAC_PI_2);
                if d.abs() < 1e-12 {
                    break;
                }
            }
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * (PI / (4.0 + PI)).sqrt();
            Some([c_x * lon_rad * (1.0 + th.cos()), c_y * th.sin()])
        }
        GeoProjection::NorthPolarStereo { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let colat = (90.0 - lat_deg).to_radians();
            let r = (0.5 * colat).tan();
            Some([r * dlon.sin(), -r * dlon.cos()])
        }
        GeoProjection::SouthPolarStereo { center_lon } => {
            if !center_lon.is_finite() || lat_deg > 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let colat = (90.0 + lat_deg).to_radians();
            let r = (0.5 * colat).tan();
            Some([r * dlon.sin(), r * dlon.cos()])
        }
        GeoProjection::KavrayskiyVII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            let x =
                (3.0 * dlon / (2.0 * PI)) * ((PI * PI / 3.0) - lat_rad * lat_rad).max(0.0).sqrt();
            Some([x, lat_rad])
        }
        GeoProjection::WinkelTripel { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            let phi1 = (2.0 / PI).acos();
            let alpha = (lat_rad.cos() * (0.5 * dlon).cos()).clamp(-1.0, 1.0).acos();
            let sinc = if alpha.abs() < 1e-12 {
                1.0
            } else {
                alpha.sin() / alpha
            };
            let x = 0.5 * (dlon * phi1.cos() + 2.0 * lat_rad.cos() * (0.5 * dlon).sin() / sinc);
            let y = 0.5 * (lat_rad + lat_rad.sin() / sinc);
            Some([x, y])
        }
        GeoProjection::NorthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = FRAC_PI_2 - lat_deg.to_radians();
            Some([rho * dlon.sin(), -rho * dlon.cos()])
        }
        GeoProjection::SouthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() || lat_deg > 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = FRAC_PI_2 + lat_deg.to_radians();
            Some([rho * dlon.sin(), rho * dlon.cos()])
        }
        GeoProjection::NorthPolarLaea { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = 2.0 * (0.5 * (FRAC_PI_2 - lat_deg.to_radians())).sin();
            Some([rho * dlon.sin(), -rho * dlon.cos()])
        }
        GeoProjection::SouthPolarLaea { center_lon } => {
            if !center_lon.is_finite() || lat_deg > 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = 2.0 * (0.5 * (FRAC_PI_2 + lat_deg.to_radians())).sin();
            Some([rho * dlon.sin(), rho * dlon.cos()])
        }
        GeoProjection::NorthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 30.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = (FRAC_PI_2 - lat_deg.to_radians()).tan();
            Some([rho * dlon.sin(), -rho * dlon.cos()])
        }
        GeoProjection::SouthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() || lat_deg > -30.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = (FRAC_PI_2 + lat_deg.to_radians()).tan();
            Some([rho * dlon.sin(), rho * dlon.cos()])
        }
        GeoProjection::LambertConformal {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let params = lcc_params(center_lat, std_parallels)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            match params {
                LccParams::Cylindrical { phi0 } => {
                    let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
                    let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln()
                        - (FRAC_PI_4 + 0.5 * phi0).tan().ln();
                    Some([dlon, y])
                }
                LccParams::Conic { n, f, rho0 } => {
                    if (n > 0.0 && lat_deg < -75.0) || (n < 0.0 && lat_deg > 75.0) {
                        return None;
                    }
                    let rho = if (n > 0.0 && lat_deg >= 90.0 - 1e-9)
                        || (n < 0.0 && lat_deg <= -90.0 + 1e-9)
                    {
                        0.0
                    } else {
                        let lat_rad = lat_deg.to_radians();
                        f / (FRAC_PI_4 + 0.5 * lat_rad).tan().powf(n)
                    };
                    let theta = n * dlon;
                    let x = rho * theta.sin();
                    let y = rho0 - rho * theta.cos();
                    if x.is_finite() && y.is_finite() {
                        Some([x, y])
                    } else {
                        None
                    }
                }
            }
        }
        GeoProjection::AlbersEqualArea {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let params = albers_params(center_lat, std_parallels)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            match params {
                AlbersParams::Cylindrical { cos_phi1, sin_phi0 } => {
                    Some([dlon * cos_phi1, (lat_rad.sin() - sin_phi0) / cos_phi1])
                }
                AlbersParams::Conic { n, c, rho0 } => {
                    let rho = (c - 2.0 * n * lat_rad.sin()).max(0.0).sqrt() / n;
                    let theta = n * dlon;
                    Some([rho * theta.sin(), rho0 - rho * theta.cos()])
                }
            }
        }
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let d = 1.0 + lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if d < 1e-10 {
                return None;
            }
            let k = (2.0 / d).sqrt();
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::AzimuthalEquidistant {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let cos_c =
                (lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos()).clamp(-1.0, 1.0);
            let c = cos_c.acos();
            if c > PI - 1e-7 {
                return None;
            }
            let k = if c < 1e-12 { 1.0 } else { c / c.sin() };
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::Stereographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < -1e-12 {
                return None;
            }
            let k = 2.0 / (1.0 + cos_c);
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::Gnomonic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < 0.5 - 1e-12 {
                return None;
            }
            let k = 1.0 / cos_c;
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::TransverseMercator {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            if dlon.abs() > FRAC_PI_2 + 1e-12 {
                return None;
            }
            let lat = lat_deg.to_radians();
            let b = lat.cos() * dlon.sin();
            let b_max = 85.0_f64.to_radians().sin();
            if b.abs() > b_max + 1e-12 {
                return None;
            }
            let x = b.clamp(-b_max, b_max).atanh();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let y = lat.sin().atan2(lat.cos() * dlon.cos()) - lat0;
            Some([x, y])
        }
        GeoProjection::Miller { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            let y = 1.25 * (FRAC_PI_4 + 0.4 * lat_rad).tan().ln();
            Some([dlon, y])
        }
        GeoProjection::EquidistantConic {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let params = eqdc_params(center_lat, std_parallels)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            match params {
                EqdcParams::Cylindrical { cos_phi1, phi0 } => {
                    Some([dlon * cos_phi1, lat_rad - phi0])
                }
                EqdcParams::Conic { n, g, rho0 } => {
                    let rho = g - lat_rad;
                    let theta = n * dlon;
                    Some([rho * theta.sin(), rho0 - rho * theta.cos()])
                }
            }
        }
        GeoProjection::Geostationary {
            center_lon,
            satellite_height,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let (p, _) = geostationary_radius(satellite_height)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let cos_c = lat.cos() * dlon.cos();
            if cos_c < (1.0 / p) - 1e-12 {
                return None;
            }
            let k = (p - 1.0) / (p - cos_c);
            let x = k * lat.cos() * dlon.sin();
            let y = k * lat.sin();
            Some([x, y])
        }
        GeoProjection::RotatedPole {
            pole_lon,
            pole_lat,
            central_rotated_lon,
        } => {
            if !pole_lon.is_finite() || !pole_lat.is_finite() || !central_rotated_lon.is_finite() {
                return None;
            }
            let pole_lat_c = pole_lat.clamp(-90.0, 90.0);
            if (90.0 - pole_lat_c).abs() < 1e-12 {
                let lon_r = normalize_lon_keep_180(lon_deg - pole_lon - central_rotated_lon);
                return Some([lon_r, lat_deg]);
            }
            let dlon = (lon_deg - pole_lon).to_radians();
            let lat = lat_deg.to_radians();
            let (sin_p, cos_p) = pole_lat_c.to_radians().sin_cos();
            let (sin_lat, cos_lat) = lat.sin_cos();
            let (sin_dlon, cos_dlon) = dlon.sin_cos();
            let x_g = cos_lat * cos_dlon;
            let y_g = cos_lat * sin_dlon;
            let z_g = sin_lat;
            let x_r = sin_p * x_g - cos_p * z_g;
            let y_r = y_g;
            let z_r = cos_p * x_g + sin_p * z_g;
            let lon_r = normalize_lon_keep_180(y_r.atan2(x_r).to_degrees() - central_rotated_lon);
            let lat_r = z_r.atan2(x_r.hypot(y_r)).to_degrees();
            Some([lon_r, lat_r])
        }
        GeoProjection::InterruptedGoodeHomolosine { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon_deg = normalize_lon_keep_180(lon_deg - center_lon);
            let (_, _, lon_m_deg) = goode_lobe(dlon_deg, lat_deg >= 0.0);
            Some(goode_project_lobe(dlon_deg, lat_deg, lon_m_deg))
        }
        GeoProjection::UTM { zone, southern } => {
            let lon0 = utm_central_meridian(zone);
            let dlon = normalize_lon_keep_180(lon_deg - lon0).to_radians();
            if dlon.abs() > FRAC_PI_2 + 1e-12 {
                return None;
            }
            let lat = lat_deg.to_radians();
            let b = lat.cos() * dlon.sin();
            let b_max = 85.0_f64.to_radians().sin();
            if b.abs() > b_max + 1e-12 {
                return None;
            }
            let x = UTM_K0 * b.clamp(-b_max, b_max).atanh();
            let false_northing = if southern { UTM_K0 * FRAC_PI_2 } else { 0.0 };
            let y = UTM_K0 * lat.sin().atan2(lat.cos() * dlon.cos()) + false_northing;
            Some([x, y])
        }
        GeoProjection::NearsidePerspective {
            center_lon,
            center_lat,
            satellite_height,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let (p, _) = geostationary_radius(satellite_height)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let (s0, c0) = lat0.sin_cos();
            let (sl, cl) = lat.sin_cos();
            let cos_c = s0 * sl + c0 * cl * dlon.cos();
            if cos_c < (1.0 / p) - 1e-12 {
                return None;
            }
            let k = (p - 1.0) / (p - cos_c);
            let x = k * cl * dlon.sin();
            let y = k * (c0 * sl - s0 * cl * dlon.cos());
            Some([x, y])
        }
        GeoProjection::EckertI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let c = (8.0 / (3.0 * PI)).sqrt();
            Some([c * dlon * (1.0 - lat.abs() / PI), c * lat])
        }
        GeoProjection::EckertII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let u = (4.0 - 3.0 * lat.abs().sin()).max(0.0).sqrt();
            let x = 2.0 * dlon * u / (6.0 * PI).sqrt();
            let y = lat.signum() * (2.0 * PI / 3.0).sqrt() * (2.0 - u);
            Some([x, if lat == 0.0 { 0.0 } else { y }])
        }
        GeoProjection::EckertIII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * c_x;
            let t = 2.0 * lat / PI;
            let x = c_x * dlon * (1.0 + (1.0 - t * t).max(0.0).sqrt());
            let y = c_y * lat;
            Some([x, y])
        }
        GeoProjection::EckertV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let c = 1.0 / (2.0 + PI).sqrt();
            Some([c * dlon * (1.0 + lat.cos()), 2.0 * c * lat])
        }
        GeoProjection::EckertVI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let th = eckert6_theta(lat);
            let c = 1.0 / (2.0 + PI).sqrt();
            Some([c * dlon * (1.0 + th.cos()), 2.0 * c * th])
        }
        GeoProjection::Cassini {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let b = (lat.cos() * dlon.sin()).clamp(-1.0, 1.0);
            let x = b.asin();
            let y = lat.sin().atan2(lat.cos() * dlon.cos()) - lat0;
            Some([x, y])
        }
        GeoProjection::Polyconic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            if lat.abs() < 1e-10 {
                Some([dlon, -lat0])
            } else {
                let (sl, cl) = lat.sin_cos();
                let cot = cl / sl;
                let e = dlon * sl;
                let x = cot * e.sin();
                let y = (lat - lat0) + cot * (1.0 - e.cos());
                Some([x, y])
            }
        }
        GeoProjection::CylindricalEqualArea {
            center_lon,
            std_parallel,
        } => {
            if !center_lon.is_finite() || !std_parallel.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let k0 = std_parallel.clamp(-89.0, 89.0).to_radians().cos();
            Some([dlon * k0, lat.sin() / k0])
        }
        GeoProjection::Healpix { center_lon } => {
            crate::extra_proj::healpix::forward(lon_deg, lat_deg, center_lon)
        }
        GeoProjection::Spilhaus => crate::extra_proj::spilhaus::forward(lon_deg, lat_deg),
        GeoProjection::ObliqueMercator {
            center_lon,
            center_lat,
            azimuth_deg,
        } => {
            let [x, y] = crate::extra_proj::oblique_mercator::forward(
                lon_deg,
                lat_deg,
                center_lon,
                center_lat,
                azimuth_deg,
            )?;
            let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
            let v = -x * ca + y * sa;
            if v.abs() > oblique_mercator_v_max() + 1e-12 {
                return None;
            }
            Some([x, y])
        }
        GeoProjection::NaturalEarth { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::natural_earth_forward(dlon, lat_deg)
        }
        GeoProjection::NaturalEarthII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::natural_earth2_forward(dlon, lat_deg)
        }
        GeoProjection::WagnerIV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::wagner4_forward(dlon, lat_deg)
        }
        GeoProjection::WagnerVII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::wagner7_forward(dlon, lat_deg)
        }
        GeoProjection::Bonne {
            center_lon,
            std_parallel,
        } => crate::extra_proj::historic_and_presets::bonne_forward(
            lon_deg,
            lat_deg,
            center_lon,
            std_parallel,
        ),
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => crate::extra_proj::historic_and_presets::tpeqd_forward(
            lon_deg, lat_deg, lon1, lat1, lon2, lat2,
        ),
    }
}

/// Inverse-projects map coordinates `(x, y)` back to geographic `(lon_deg, lat_deg)`,
/// or `None` if `(x, y)` lies outside the projection's valid domain.
pub fn inverse_project_lonlat(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    match proj {
        GeoProjection::PlateCarree => {
            if x.abs() <= 180.0 + 1e-6 && y.abs() <= 90.0 + 1e-6 {
                Some((normalize_lon_keep_180(x), y.clamp(-90.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::Mercator => {
            if x.abs() > PI + 1e-6 {
                return None;
            }
            let lat = (2.0 * y.exp().atan() - FRAC_PI_2).to_degrees();
            if lat.abs() <= 85.0 + 1e-4 {
                Some((
                    normalize_lon_keep_180(x.to_degrees()),
                    lat.clamp(-85.0, 85.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::Robinson => {
            if y.abs() > ROBINSON_FYC + 1e-6 {
                return None;
            }
            let target_yf = (y.abs() / ROBINSON_FYC).clamp(0.0, 1.0);
            let mut lo = 0.0_f64;
            let mut hi = 90.0_f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if robinson_interp(&ROBINSON_Y, mid, false) < target_yf {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let abs_lat = 0.5 * (lo + hi);
            let xf = robinson_interp(&ROBINSON_X, abs_lat, true);
            let lon_rad = x / (ROBINSON_FXC * xf);
            if lon_rad.abs() > PI + 1e-6 {
                return None;
            }
            let lat = if y == 0.0 { 0.0 } else { y.signum() * abs_lat };
            Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
        }
        GeoProjection::Mollweide => {
            if y.abs() > SQRT_2 + 1e-6 {
                return None;
            }
            let theta = (y / SQRT_2).clamp(-1.0, 1.0).asin();
            let cos_theta = theta.cos();
            let lat = ((2.0 * theta + (2.0 * theta).sin()) / PI)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let lon_rad = if cos_theta.abs() < 1e-10 {
                if x.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                x * PI / (2.0 * SQRT_2 * cos_theta)
            };
            if lon_rad.abs() <= PI + 1e-6 {
                Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
            } else {
                None
            }
        }
        GeoProjection::Orthographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > 1.0 + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = rho.min(1.0).asin();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::EqualEarth => {
            let ymax = equal_earth_y(FRAC_PI_3);
            if y.abs() > ymax + 1e-6 {
                return None;
            }
            let mut th = (y / EQUAL_EARTH_A1).clamp(-FRAC_PI_3, FRAC_PI_3);
            for _ in 0..24 {
                let t2 = th * th;
                let t6 = t2 * t2 * t2;
                let f = equal_earth_y(th) - y;
                let df = EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2);
                let d = f / df;
                th = (th - d).clamp(-FRAC_PI_3, FRAC_PI_3);
                if d.abs() < 1e-13 {
                    break;
                }
            }
            let t2 = th * th;
            let t6 = t2 * t2 * t2;
            let denom = 3.0
                * (EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2));
            let lon_rad = x * denom / (2.0 * SQRT_3 * th.cos());
            if lon_rad.abs() > PI + 1e-6 {
                return None;
            }
            let lat = ((2.0 / SQRT_3) * th.sin())
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
        }
        GeoProjection::Hammer => {
            let z2 = 1.0 - (0.25 * x).powi(2) - (0.5 * y).powi(2);
            if z2 < -1e-6 {
                return None;
            }
            let z = z2.max(0.0).sqrt();
            let lon_rad = 2.0 * (z * x).atan2(2.0 * (2.0 * z * z - 1.0));
            let lat_rad = (z * y).clamp(-1.0, 1.0).asin();
            if lon_rad.abs() <= PI + 1e-6 {
                Some((
                    normalize_lon_keep_180(lon_rad.to_degrees()),
                    lat_rad.to_degrees(),
                ))
            } else {
                None
            }
        }
        GeoProjection::Aitoff => newton_2d_inverse(x, y, proj, 0.0),
        GeoProjection::Sinusoidal => {
            if y.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_rad = y.clamp(-FRAC_PI_2, FRAC_PI_2);
            let cos_lat = lat_rad.cos();
            let lon_rad = if cos_lat.abs() < 1e-10 {
                if x.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                x / cos_lat
            };
            if lon_rad.abs() <= PI + 1e-6 {
                Some((
                    normalize_lon_keep_180(lon_rad.to_degrees()),
                    lat_rad.to_degrees(),
                ))
            } else {
                None
            }
        }
        GeoProjection::EckertIV => {
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * (PI / (4.0 + PI)).sqrt();
            if y.abs() > c_y + 1e-6 {
                return None;
            }
            let th = (y / c_y).clamp(-1.0, 1.0).asin();
            let lon_rad = x / (c_x * (1.0 + th.cos()));
            if lon_rad.abs() > PI + 1e-6 {
                return None;
            }
            let (st, ct) = th.sin_cos();
            let sin_lat = (th + st * ct + 2.0 * st) / (2.0 + FRAC_PI_2);
            let lat = sin_lat.clamp(-1.0, 1.0).asin().to_degrees();
            Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
        }
        GeoProjection::NorthPolarStereo { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = 90.0 - 2.0 * r.atan().to_degrees();
            if lat >= -1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(-y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(0.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarStereo { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = -90.0 + 2.0 * r.atan().to_degrees();
            if lat <= 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(-90.0, 0.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::KavrayskiyVII { center_lon } => {
            if !center_lon.is_finite() || y.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_rad = y.clamp(-FRAC_PI_2, FRAC_PI_2);
            let rad_term = ((PI * PI / 3.0) - lat_rad * lat_rad).max(1e-12).sqrt();
            let dlon = (2.0 * PI * x) / (3.0 * rad_term);
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_rad.to_degrees(),
            ))
        }
        GeoProjection::WinkelTripel { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            newton_2d_inverse(x, y, proj, center_lon)
        }
        GeoProjection::NorthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = 90.0 - r.to_degrees();
            if lat >= -1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(-y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(0.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = -90.0 + r.to_degrees();
            if lat <= 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(-90.0, 0.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::NorthPolarLaea { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            if r > SQRT_2 + 1e-6 {
                return None;
            }
            let lat = 90.0 - 2.0 * (0.5 * r).min(1.0).asin().to_degrees();
            let dlon = if r < 1e-12 {
                0.0
            } else {
                x.atan2(-y).to_degrees()
            };
            Some((
                normalize_lon_keep_180(center_lon + dlon),
                lat.clamp(0.0, 90.0),
            ))
        }
        GeoProjection::SouthPolarLaea { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            if r > SQRT_2 + 1e-6 {
                return None;
            }
            let lat = -90.0 + 2.0 * (0.5 * r).min(1.0).asin().to_degrees();
            let dlon = if r < 1e-12 {
                0.0
            } else {
                x.atan2(y).to_degrees()
            };
            Some((
                normalize_lon_keep_180(center_lon + dlon),
                lat.clamp(-90.0, 0.0),
            ))
        }
        GeoProjection::NorthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = 90.0 - r.atan().to_degrees();
            if lat >= 30.0 - 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(-y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(30.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = -90.0 + r.atan().to_degrees();
            if lat <= -30.0 + 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(-90.0, -30.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::LambertConformal {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            match lcc_params(center_lat, std_parallels)? {
                LccParams::Cylindrical { phi0 } => {
                    if x.abs() > PI + 1e-6 {
                        return None;
                    }
                    let y0 = (FRAC_PI_4 + 0.5 * phi0).tan().ln();
                    let lat = (2.0 * (y + y0).exp().atan() - FRAC_PI_2).to_degrees();
                    if lat.abs() <= 85.0 + 1e-4 {
                        Some((
                            normalize_lon_keep_180(center_lon + x.to_degrees()),
                            lat.clamp(-85.0, 85.0),
                        ))
                    } else {
                        None
                    }
                }
                LccParams::Conic { n, f, rho0 } => {
                    let dy = rho0 - y;
                    let rho = n.signum() * x.hypot(dy);
                    let theta = if n > 0.0 {
                        x.atan2(dy)
                    } else {
                        (-x).atan2(-dy)
                    };
                    let dlon = theta / n;
                    if dlon.abs() > PI + 1e-6 {
                        return None;
                    }
                    let lat = if rho.abs() < 1e-12 {
                        if n > 0.0 { 90.0 } else { -90.0 }
                    } else {
                        let ratio = f / rho;
                        if ratio <= 0.0 {
                            return None;
                        }
                        (2.0 * ratio.powf(1.0 / n).atan() - FRAC_PI_2).to_degrees()
                    };
                    if (n > 0.0 && lat < -75.0 - 1e-4) || (n < 0.0 && lat > 75.0 + 1e-4) {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        lat.clamp(-90.0, 90.0),
                    ))
                }
            }
        }
        GeoProjection::AlbersEqualArea {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            match albers_params(center_lat, std_parallels)? {
                AlbersParams::Cylindrical { cos_phi1, sin_phi0 } => {
                    let dlon = x / cos_phi1;
                    let sin_lat = y * cos_phi1 + sin_phi0;
                    if dlon.abs() > PI + 1e-6 || sin_lat.abs() > 1.0 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        sin_lat.clamp(-1.0, 1.0).asin().to_degrees(),
                    ))
                }
                AlbersParams::Conic { n, c, rho0 } => {
                    let dy = rho0 - y;
                    let rho = x.hypot(dy);
                    let theta = if n > 0.0 {
                        x.atan2(dy)
                    } else {
                        (-x).atan2(-dy)
                    };
                    let dlon = theta / n;
                    if dlon.abs() > PI + 1e-6 {
                        return None;
                    }
                    let sin_lat = (c - (rho * n).powi(2)) / (2.0 * n);
                    if sin_lat.abs() > 1.0 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        sin_lat.clamp(-1.0, 1.0).asin().to_degrees(),
                    ))
                }
            }
        }
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > 2.0 + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = 2.0 * (0.5 * rho).min(1.0).asin();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::AzimuthalEquidistant {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > PI - 1e-7 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let (sc, cc) = rho.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Stereographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > 2.0 + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = 2.0 * (0.5 * rho).atan();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Gnomonic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > FRAC_PI_3.tan() + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = rho.atan();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::TransverseMercator {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let xmax = 85.0_f64.to_radians().sin().atanh();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let d = y + lat0;
            if x.abs() > xmax + 1e-6 || d.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat = (d.sin() / x.cosh()).clamp(-1.0, 1.0).asin().to_degrees();
            let dlon = x.sinh().atan2(d.cos()).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Miller { center_lon } => {
            if !center_lon.is_finite() || x.abs() > PI + 1e-6 {
                return None;
            }
            let lat = (2.5 * ((0.8 * y).exp().atan() - FRAC_PI_4)).to_degrees();
            if lat.abs() <= 90.0 + 1e-4 {
                Some((
                    normalize_lon_keep_180(x.to_degrees() + center_lon),
                    lat.clamp(-90.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::EquidistantConic {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            match eqdc_params(center_lat, std_parallels)? {
                EqdcParams::Cylindrical { cos_phi1, phi0 } => {
                    let dlon = x / cos_phi1;
                    let lat_rad = y + phi0;
                    if dlon.abs() > PI + 1e-6 || lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2).to_degrees(),
                    ))
                }
                EqdcParams::Conic { n, g, rho0 } => {
                    let dy = rho0 - y;
                    let rho = n.signum() * x.hypot(dy);
                    let theta = if n > 0.0 {
                        x.atan2(dy)
                    } else {
                        (-x).atan2(-dy)
                    };
                    let dlon = theta / n;
                    let lat_rad = g - rho;
                    if dlon.abs() > PI + 1e-6 || lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2).to_degrees(),
                    ))
                }
            }
        }
        GeoProjection::Geostationary {
            center_lon,
            satellite_height,
        } => nearside_perspective_inverse(x, y, center_lon, 0.0, satellite_height),
        GeoProjection::RotatedPole {
            pole_lon,
            pole_lat,
            central_rotated_lon,
        } => {
            if !pole_lon.is_finite() || !pole_lat.is_finite() || !central_rotated_lon.is_finite() {
                return None;
            }
            if x.abs() > 180.0 + 1e-6 || y.abs() > 90.0 + 1e-6 {
                return None;
            }
            let pole_lat_c = pole_lat.clamp(-90.0, 90.0);
            if (90.0 - pole_lat_c).abs() < 1e-12 {
                let lon = normalize_lon_keep_180(x + pole_lon + central_rotated_lon);
                return Some((lon, y.clamp(-90.0, 90.0)));
            }
            let lon_r = (x + central_rotated_lon).to_radians();
            let lat_r = y.clamp(-90.0, 90.0).to_radians();
            let (sin_p, cos_p) = pole_lat_c.to_radians().sin_cos();
            let (sin_lr, cos_lr) = lat_r.sin_cos();
            let (sin_lon, cos_lon) = lon_r.sin_cos();
            let x_r = cos_lr * cos_lon;
            let y_r = cos_lr * sin_lon;
            let z_r = sin_lr;
            let x_g = sin_p * x_r + cos_p * z_r;
            let y_g = y_r;
            let z_g = -cos_p * x_r + sin_p * z_r;
            let lat = z_g.atan2(x_g.hypot(y_g)).to_degrees();
            let lon = normalize_lon_keep_180(y_g.atan2(x_g).to_degrees() + pole_lon);
            Some((lon, lat))
        }
        GeoProjection::InterruptedGoodeHomolosine { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let ymax = SQRT_2 - GOODE_Y_OFFSET;
            if x.abs() > PI + 1e-6 || y.abs() > ymax + 1e-6 {
                return None;
            }
            let (lon_lo, lon_hi, lon_m_deg) = goode_lobe(x.to_degrees(), y >= 0.0);
            let lon_m = lon_m_deg.to_radians();
            let switch_rad = GOODE_SWITCH_LAT_DEG.to_radians();
            let (dlon_rad, lat_rad) = if y.abs() <= switch_rad {
                let lat = y;
                let cos_lat = lat.cos();
                let dlon = if cos_lat.abs() < 1e-10 {
                    if (x - lon_m).abs() > 1e-4 {
                        return None;
                    }
                    0.0
                } else {
                    (x - lon_m) / cos_lat
                };
                (dlon, lat)
            } else {
                let sin_abs_theta = (y.abs() + GOODE_Y_OFFSET) / SQRT_2;
                if sin_abs_theta > 1.0 + 1e-6 {
                    return None;
                }
                let theta = y.signum() * sin_abs_theta.clamp(0.0, 1.0).asin();
                let cos_theta = theta.cos();
                let lat = ((2.0 * theta + (2.0 * theta).sin()) / PI)
                    .clamp(-1.0, 1.0)
                    .asin();
                let dlon = if cos_theta.abs() < 1e-10 {
                    if (x - lon_m).abs() > 1e-4 {
                        return None;
                    }
                    0.0
                } else {
                    (x - lon_m) * PI / (2.0 * SQRT_2 * cos_theta)
                };
                (dlon, lat)
            };
            let rel_lon_deg = lon_m_deg + dlon_rad.to_degrees();
            if rel_lon_deg < lon_lo - 1e-5 || rel_lon_deg > lon_hi + 1e-5 {
                return None;
            }
            Some((
                normalize_lon_keep_180(rel_lon_deg + center_lon),
                lat_rad.to_degrees(),
            ))
        }
        GeoProjection::UTM { zone, southern } => {
            let lon0 = utm_central_meridian(zone);
            let false_northing = if southern { UTM_K0 * FRAC_PI_2 } else { 0.0 };
            let x_u = x / UTM_K0;
            let y_u = (y - false_northing) / UTM_K0;
            let xmax = 85.0_f64.to_radians().sin().atanh();
            if x_u.abs() > xmax + 1e-6 || y_u.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat = (y_u.sin() / x_u.cosh())
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = x_u.sinh().atan2(y_u.cos()).to_degrees();
            Some((normalize_lon_keep_180(lon0 + dlon), lat))
        }
        GeoProjection::NearsidePerspective {
            center_lon,
            center_lat,
            satellite_height,
        } => nearside_perspective_inverse(x, y, center_lon, center_lat, satellite_height),
        GeoProjection::EckertI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c = (8.0 / (3.0 * PI)).sqrt();
            let lat_rad = y / c;
            if lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_c = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
            let dlon = x / (c * (1.0 - lat_c.abs() / PI));
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_c.to_degrees(),
            ))
        }
        GeoProjection::EckertII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let ymax = (2.0 * PI / 3.0).sqrt();
            if y.abs() > ymax + 1e-6 {
                return None;
            }
            let u = (2.0 - y.abs() / ymax).clamp(1.0, 2.0);
            let sin_abs_lat = ((4.0 - u * u) / 3.0).clamp(0.0, 1.0);
            let lat = if y == 0.0 {
                0.0
            } else {
                y.signum() * sin_abs_lat.asin().to_degrees()
            };
            let dlon = x * (6.0 * PI).sqrt() / (2.0 * u);
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((normalize_lon_keep_180(center_lon + dlon.to_degrees()), lat))
        }
        GeoProjection::EckertIII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * c_x;
            let lat_rad = y / c_y;
            if lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_c = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
            let t = 2.0 * lat_c / PI;
            let w = 1.0 + (1.0 - t * t).max(0.0).sqrt();
            let dlon = x / (c_x * w);
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_c.to_degrees(),
            ))
        }
        GeoProjection::EckertV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c = 1.0 / (2.0 + PI).sqrt();
            let lat_rad = y / (2.0 * c);
            if lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_c = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
            let dlon = x / (c * (1.0 + lat_c.cos()));
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_c.to_degrees(),
            ))
        }
        GeoProjection::EckertVI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c = 1.0 / (2.0 + PI).sqrt();
            let th = y / (2.0 * c);
            if th.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let th_c = th.clamp(-FRAC_PI_2, FRAC_PI_2);
            let dlon = x / (c * (1.0 + th_c.cos()));
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            let sin_lat = ((th_c + th_c.sin()) / (1.0 + FRAC_PI_2)).clamp(-1.0, 1.0);
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                sin_lat.asin().to_degrees(),
            ))
        }
        GeoProjection::Cassini {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let d = y + lat0;
            if x.abs() > FRAC_PI_2 + 1e-6 || d.abs() > PI + 1e-6 {
                return None;
            }
            let (sx, cx) = x.clamp(-FRAC_PI_2, FRAC_PI_2).sin_cos();
            let (sd, cd) = d.sin_cos();
            let lat = (sd * cx).clamp(-1.0, 1.0).asin().to_degrees();
            let dlon = sx.atan2(cx * cd).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Polyconic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let a = y + lat0;
            if a.abs() < 1e-10 {
                if x.abs() > PI + 1e-6 {
                    return None;
                }
                return Some((normalize_lon_keep_180(center_lon + x.to_degrees()), 0.0));
            }
            let b = x * x + a * a;
            let mut phi = a.clamp(-1.2, 1.2);
            for _ in 0..32 {
                let (sp, cp) = phi.sin_cos();
                let g = a * (phi * sp + cp) - phi * cp - 0.5 * (phi * phi + b) * sp;
                let dg = -0.5 * ((phi - a) * (phi - a) + x * x + 2.0) * cp;
                if dg.abs() < 1e-14 {
                    break;
                }
                let step = g / dg;
                phi = (phi - step).clamp(-FRAC_PI_2, FRAC_PI_2);
                if step.abs() < 1e-13 {
                    break;
                }
            }
            let (sp, cp) = phi.sin_cos();
            let residual = a * (phi * sp + cp) - phi * cp - 0.5 * (phi * phi + b) * sp;
            if residual.abs() > 1e-6 {
                return None;
            }
            let dlon = if phi.abs() < 1e-10 {
                x
            } else if (FRAC_PI_2 - phi.abs()) < 1e-9 {
                if x.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                let e = (x * sp).atan2(cp - (a - phi) * sp);
                e / sp
            };
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                phi.to_degrees(),
            ))
        }
        GeoProjection::CylindricalEqualArea {
            center_lon,
            std_parallel,
        } => {
            if !center_lon.is_finite() || !std_parallel.is_finite() {
                return None;
            }
            let k0 = std_parallel.clamp(-89.0, 89.0).to_radians().cos();
            let dlon = x / k0;
            let sin_lat = y * k0;
            if dlon.abs() > PI + 1e-6 || sin_lat.abs() > 1.0 + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                sin_lat.clamp(-1.0, 1.0).asin().to_degrees(),
            ))
        }
        GeoProjection::Healpix { center_lon } => {
            crate::extra_proj::healpix::inverse(x, y, center_lon).map(|[lon, lat]| (lon, lat))
        }
        GeoProjection::Spilhaus => {
            crate::extra_proj::spilhaus::inverse(x, y).map(|[lon, lat]| (lon, lat))
        }
        GeoProjection::ObliqueMercator {
            center_lon,
            center_lat,
            azimuth_deg,
        } => {
            if !azimuth_deg.is_finite() {
                return None;
            }
            let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
            let u = x * sa + y * ca;
            let v = -x * ca + y * sa;
            if u.abs() > PI + 1e-6 || v.abs() > oblique_mercator_v_max() + 1e-6 {
                return None;
            }
            crate::extra_proj::oblique_mercator::inverse(x, y, center_lon, center_lat, azimuth_deg)
                .map(|[lon, lat]| (lon, lat))
        }
        GeoProjection::NaturalEarth { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::natural_earth_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::NaturalEarthII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::natural_earth2_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::WagnerIV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::wagner4_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::WagnerVII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::wagner7_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::Bonne {
            center_lon,
            std_parallel,
        } => crate::extra_proj::historic_and_presets::bonne_inverse(x, y, center_lon, std_parallel),
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => crate::extra_proj::historic_and_presets::tpeqd_inverse(x, y, lon1, lat1, lon2, lat2),
    }
}

/// Alias for [`inverse_project_lonlat`], mapping projected `(x, y)` back to `(lon_deg, lat_deg)`.
pub fn unproject_xy(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    inverse_project_lonlat(x, y, proj)
}

/// Inverse-projects map coordinates `(x, y)` back to geographic `(lon_deg, lat_deg)`,
/// shifting longitude by `center_lon` for global projections that do not carry their own
/// `center_lon` field (matching [`project_lonlat_shifted`]).
pub fn inverse_project_lonlat_shifted(
    x: f64,
    y: f64,
    proj: GeoProjection,
    center_lon: f64,
) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() || !center_lon.is_finite() {
        return None;
    }
    let (lon, lat) = inverse_project_lonlat(x, y, proj)?;
    if proj.has_own_center_lon() || center_lon == 0.0 {
        Some((lon, lat))
    } else {
        Some((normalize_lon_keep_180(lon + center_lon), lat))
    }
}

/// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, shifting longitude by `center_lon`
/// for global projections that do not carry their own `center_lon` field, and delegating directly
/// for projections that do.
pub fn project_lonlat_shifted(
    lon_deg: f64,
    lat_deg: f64,
    proj: GeoProjection,
    center_lon: f64,
) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !center_lon.is_finite() {
        return None;
    }
    if proj.has_own_center_lon() {
        project_lonlat(lon_deg, lat_deg, proj)
    } else {
        let shifted = if center_lon == 0.0 {
            lon_deg
        } else {
            normalize_lon_keep_180(lon_deg - center_lon)
        };
        project_lonlat(shifted, lat_deg, proj)
    }
}

/// Returns `(xmin, xmax, ymin, ymax)` projected bounds for the given projection.
pub fn projection_bounds(proj: GeoProjection) -> (f64, f64, f64, f64) {
    match proj {
        GeoProjection::PlateCarree => (-180.0, 180.0, -90.0, 90.0),
        GeoProjection::Mercator => {
            let ymax = (FRAC_PI_4 + 0.5 * 85.0_f64.to_radians()).tan().ln();
            (-PI, PI, -ymax, ymax)
        }
        GeoProjection::Robinson => {
            let xmax = ROBINSON_FXC * PI;
            let ymax = ROBINSON_FYC;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::Mollweide | GeoProjection::Hammer => {
            (-2.0 * SQRT_2, 2.0 * SQRT_2, -SQRT_2, SQRT_2)
        }
        GeoProjection::Aitoff | GeoProjection::Sinusoidal => (-PI, PI, -FRAC_PI_2, FRAC_PI_2),
        GeoProjection::EckertIV => {
            let xmax = 4.0 * PI / (PI * (4.0 + PI)).sqrt();
            let ymax = 2.0 * (PI / (4.0 + PI)).sqrt();
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::Orthographic { .. }
        | GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::SouthPolarStereo { .. } => (-1.0, 1.0, -1.0, 1.0),
        GeoProjection::EqualEarth => {
            let xmax = (2.0 * SQRT_3 * PI) / (3.0 * EQUAL_EARTH_A1);
            let ymax = equal_earth_y(FRAC_PI_3);
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::KavrayskiyVII { .. } => {
            let xmax = 1.5 * (PI * PI / 3.0).sqrt();
            (-xmax, xmax, -FRAC_PI_2, FRAC_PI_2)
        }
        GeoProjection::WinkelTripel { .. } => {
            let xmax = 1.0 + FRAC_PI_2;
            (-xmax, xmax, -FRAC_PI_2, FRAC_PI_2)
        }
        GeoProjection::NorthPolarAeqd { .. } | GeoProjection::SouthPolarAeqd { .. } => {
            (-FRAC_PI_2, FRAC_PI_2, -FRAC_PI_2, FRAC_PI_2)
        }
        GeoProjection::NorthPolarLaea { .. } | GeoProjection::SouthPolarLaea { .. } => {
            (-SQRT_2, SQRT_2, -SQRT_2, SQRT_2)
        }
        GeoProjection::NorthPolarGnomonic { .. }
        | GeoProjection::SouthPolarGnomonic { .. }
        | GeoProjection::Gnomonic { .. } => {
            let rmax = FRAC_PI_3.tan();
            (-rmax, rmax, -rmax, rmax)
        }
        GeoProjection::LambertConformal {
            center_lat,
            std_parallels,
            ..
        } => match lcc_params(center_lat, std_parallels) {
            Some(LccParams::Cylindrical { phi0 }) => {
                let y0 = (FRAC_PI_4 + 0.5 * phi0).tan().ln();
                let ymax_raw = (FRAC_PI_4 + 0.5 * 85.0_f64.to_radians()).tan().ln();
                (-PI, PI, -ymax_raw - y0, ymax_raw - y0)
            }
            Some(LccParams::Conic { n, f, rho0 }) => {
                let (rho_a, rho_b) = if n > 0.0 {
                    let rho_min = 0.0;
                    let rho_max = f / (FRAC_PI_4 + 0.5 * (-75.0_f64).to_radians()).tan().powf(n);
                    (rho_min, rho_max)
                } else {
                    let rho_min = 0.0;
                    let rho_max = f / (FRAC_PI_4 + 0.5 * 75.0_f64.to_radians()).tan().powf(n);
                    (rho_min, rho_max)
                };
                conic_sector_bounds(rho0, rho_a, rho_b, n)
            }
            None => (-PI, PI, -FRAC_PI_2, FRAC_PI_2),
        },
        GeoProjection::AlbersEqualArea {
            center_lat,
            std_parallels,
            ..
        } => match albers_params(center_lat, std_parallels) {
            Some(AlbersParams::Cylindrical { cos_phi1, sin_phi0 }) => {
                let xmax = PI * cos_phi1;
                (
                    -xmax,
                    xmax,
                    (-1.0 - sin_phi0) / cos_phi1,
                    (1.0 - sin_phi0) / cos_phi1,
                )
            }
            Some(AlbersParams::Conic { n, c, rho0 }) => {
                let rho_s = (c + 2.0 * n).max(0.0).sqrt() / n;
                let rho_n = (c - 2.0 * n).max(0.0).sqrt() / n;
                conic_sector_bounds(rho0, rho_s, rho_n, n)
            }
            None => (-PI, PI, -FRAC_PI_2, FRAC_PI_2),
        },
        GeoProjection::LambertAzimuthalEqualArea { .. } | GeoProjection::Stereographic { .. } => {
            (-2.0, 2.0, -2.0, 2.0)
        }
        GeoProjection::AzimuthalEquidistant { .. } => (-PI, PI, -PI, PI),
        GeoProjection::TransverseMercator { center_lat, .. } => {
            let xmax = 85.0_f64.to_radians().sin().atanh();
            let lat0 = if center_lat.is_finite() {
                center_lat.clamp(-90.0, 90.0).to_radians()
            } else {
                0.0
            };
            (-xmax, xmax, -FRAC_PI_2 - lat0, FRAC_PI_2 - lat0)
        }
        GeoProjection::Miller { .. } => {
            let ymax = 1.25 * (FRAC_PI_4 + 0.4 * FRAC_PI_2).tan().ln();
            (-PI, PI, -ymax, ymax)
        }
        GeoProjection::EquidistantConic {
            center_lat,
            std_parallels,
            ..
        } => match eqdc_params(center_lat, std_parallels) {
            Some(EqdcParams::Cylindrical { cos_phi1, phi0 }) => {
                let xmax = PI * cos_phi1;
                (-xmax, xmax, -FRAC_PI_2 - phi0, FRAC_PI_2 - phi0)
            }
            Some(EqdcParams::Conic { n, g, rho0 }) => {
                let rho_s = g + FRAC_PI_2;
                let rho_n = g - FRAC_PI_2;
                conic_sector_bounds(rho0, rho_s, rho_n, n)
            }
            None => (-PI, PI, -FRAC_PI_2, FRAC_PI_2),
        },
        GeoProjection::Geostationary {
            satellite_height, ..
        }
        | GeoProjection::NearsidePerspective {
            satellite_height, ..
        } => {
            let rmax = geostationary_radius(satellite_height)
                .map(|(_, r)| r)
                .unwrap_or(1.0);
            (-rmax, rmax, -rmax, rmax)
        }
        GeoProjection::RotatedPole { .. } => (-180.0, 180.0, -90.0, 90.0),
        GeoProjection::InterruptedGoodeHomolosine { .. } => {
            let ymax = SQRT_2 - GOODE_Y_OFFSET;
            (-PI, PI, -ymax, ymax)
        }
        GeoProjection::UTM { southern, .. } => {
            let xmax = UTM_K0 * 85.0_f64.to_radians().sin().atanh();
            let half_y = UTM_K0 * FRAC_PI_2;
            if southern {
                (-xmax, xmax, 0.0, 2.0 * half_y)
            } else {
                (-xmax, xmax, -half_y, half_y)
            }
        }
        GeoProjection::EckertI { .. } => {
            let c = (8.0 / (3.0 * PI)).sqrt();
            let xmax = c * PI;
            let ymax = c * FRAC_PI_2;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::EckertII { .. } => {
            let ymax = (2.0 * PI / 3.0).sqrt();
            let xmax = 2.0 * ymax;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::EckertIII { .. } => {
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let ymax = 2.0 * c_x * FRAC_PI_2;
            let xmax = 2.0 * ymax;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::EckertV { .. } | GeoProjection::EckertVI { .. } => {
            let ymax = PI / (2.0 + PI).sqrt();
            let xmax = 2.0 * ymax;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::Cassini { center_lat, .. } => {
            let lat0 = if center_lat.is_finite() {
                center_lat.clamp(-90.0, 90.0).to_radians()
            } else {
                0.0
            };
            (-FRAC_PI_2, FRAC_PI_2, -PI - lat0, PI - lat0)
        }
        GeoProjection::Polyconic { center_lat, .. } => {
            let lat0 = if center_lat.is_finite() {
                center_lat.clamp(-90.0, 90.0).to_radians()
            } else {
                0.0
            };
            (-PI, PI, -POLYCONIC_YMAX - lat0, POLYCONIC_YMAX - lat0)
        }
        GeoProjection::CylindricalEqualArea { std_parallel, .. } => {
            let k0 = if std_parallel.is_finite() {
                std_parallel.clamp(-89.0, 89.0).to_radians().cos()
            } else {
                1.0
            };
            let xmax = PI * k0;
            let ymax = 1.0 / k0;
            (-xmax, xmax, -ymax, ymax)
        }
        GeoProjection::Healpix { .. } => (-PI, PI, -FRAC_PI_2, FRAC_PI_2),
        GeoProjection::Spilhaus => (-1.0, 1.0, -1.0, 1.0),
        GeoProjection::ObliqueMercator { azimuth_deg, .. } => oblique_mercator_bounds(azimuth_deg),
        GeoProjection::NaturalEarth { .. } => {
            crate::extra_proj::pseudocylindrical::natural_earth_bounds()
        }
        GeoProjection::NaturalEarthII { .. } => {
            crate::extra_proj::pseudocylindrical::natural_earth2_bounds()
        }
        GeoProjection::WagnerIV { .. } => crate::extra_proj::pseudocylindrical::wagner4_bounds(),
        GeoProjection::WagnerVII { .. } => crate::extra_proj::pseudocylindrical::wagner7_bounds(),
        GeoProjection::Bonne { std_parallel, .. } => bonne_bounds(std_parallel),
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => match tpeqd_half_sep_and_mid_lon(lon1, lat1, lon2, lat2) {
            Some((d, _)) => {
                let a = PI - d;
                let b = (PI * (PI - 2.0 * d)).max(0.0).sqrt();
                (-a, a, -b, b)
            }
            None => (-PI, PI, -PI, PI),
        },
    }
}

fn circle_boundary(radius: f64) -> Vec<[f64; 2]> {
    const N: usize = 128;
    let mut pts = Vec::with_capacity(N + 1);
    for i in 0..=N {
        if i == 0 || i == N {
            pts.push([radius, 0.0]);
        } else {
            let angle = (2.0 * PI * (i as f64)) / (N as f64);
            pts.push([radius * angle.cos(), radius * angle.sin()]);
        }
    }
    pts
}

fn rect_boundary(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Vec<[f64; 2]> {
    vec![
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ]
}

fn trace_lonlat_box_boundary(
    proj: GeoProjection,
    center_lon: f64,
    lon0: f64,
    lon1: f64,
    lat0: f64,
    lat1: f64,
) -> Vec<[f64; 2]> {
    const STEPS: usize = 64;
    let mut pts = Vec::with_capacity(4 * STEPS + 1);
    let mut push_pt = |lon: f64, lat: f64| {
        if let Some(p) = project_lonlat_shifted(lon, lat, proj, center_lon) {
            if pts.last().is_none_or(|last: &[f64; 2]| {
                (last[0] - p[0]).abs() > 1e-12 || (last[1] - p[1]).abs() > 1e-12
            }) {
                pts.push(p);
            }
        }
    };
    // South edge: lon0 -> lon1 at lat0
    for i in 0..=STEPS {
        let lon = lon0 + (lon1 - lon0) * (i as f64) / (STEPS as f64);
        push_pt(lon, lat0);
    }
    // East edge: lat0 -> lat1 at lon1
    for i in 1..=STEPS {
        let lat = lat0 + (lat1 - lat0) * (i as f64) / (STEPS as f64);
        push_pt(lon1, lat);
    }
    // North edge: lon1 -> lon0 at lat1
    for i in 1..=STEPS {
        let lon = lon1 - (lon1 - lon0) * (i as f64) / (STEPS as f64);
        push_pt(lon, lat1);
    }
    // West edge: lat1 -> lat0 at lon0
    for i in 1..=STEPS {
        let lat = lat1 - (lat1 - lat0) * (i as f64) / (STEPS as f64);
        push_pt(lon0, lat);
    }
    if let Some(&first) = pts.first()
        && let Some(last) = pts.last_mut()
    {
        if (last[0] - first[0]).abs() <= 1e-12 && (last[1] - first[1]).abs() <= 1e-12 {
            *last = first;
        } else {
            pts.push(first);
        }
    }
    pts
}

fn default_lat_range(proj: GeoProjection) -> (f64, f64) {
    match proj {
        GeoProjection::Mercator => (-85.0, 85.0),
        GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::NorthPolarAeqd { .. }
        | GeoProjection::NorthPolarLaea { .. } => (0.0, 90.0),
        GeoProjection::SouthPolarStereo { .. }
        | GeoProjection::SouthPolarAeqd { .. }
        | GeoProjection::SouthPolarLaea { .. } => (-90.0, 0.0),
        GeoProjection::NorthPolarGnomonic { .. } => (30.0, 90.0),
        GeoProjection::SouthPolarGnomonic { .. } => (-90.0, -30.0),
        GeoProjection::LambertConformal {
            center_lat,
            std_parallels,
            ..
        } => match lcc_params(center_lat, std_parallels) {
            Some(LccParams::Cylindrical { .. }) => (-85.0, 85.0),
            Some(LccParams::Conic { n, .. }) if n < 0.0 => (-90.0, 75.0),
            _ => (-75.0, 90.0),
        },
        _ => (-90.0, 90.0),
    }
}

fn polar_radius_at_lat(proj: GeoProjection, boundinglat: f64) -> Option<f64> {
    if !boundinglat.is_finite() {
        return None;
    }
    match proj {
        GeoProjection::NorthPolarStereo { .. } => {
            let lat = boundinglat.clamp(0.0, 89.9);
            Some((0.5 * (90.0 - lat).to_radians()).tan())
        }
        GeoProjection::SouthPolarStereo { .. } => {
            let lat = boundinglat.clamp(-89.9, 0.0);
            Some((0.5 * (90.0 + lat).to_radians()).tan())
        }
        GeoProjection::NorthPolarAeqd { .. } => {
            let lat = boundinglat.clamp(0.0, 89.9);
            Some(FRAC_PI_2 - lat.to_radians())
        }
        GeoProjection::SouthPolarAeqd { .. } => {
            let lat = boundinglat.clamp(-89.9, 0.0);
            Some(FRAC_PI_2 + lat.to_radians())
        }
        GeoProjection::NorthPolarLaea { .. } => {
            let lat = boundinglat.clamp(0.0, 89.9);
            Some(2.0 * (0.5 * (FRAC_PI_2 - lat.to_radians())).sin())
        }
        GeoProjection::SouthPolarLaea { .. } => {
            let lat = boundinglat.clamp(-89.9, 0.0);
            Some(2.0 * (0.5 * (FRAC_PI_2 + lat.to_radians())).sin())
        }
        GeoProjection::NorthPolarGnomonic { .. } => {
            let lat = boundinglat.clamp(30.0, 89.9);
            Some((FRAC_PI_2 - lat.to_radians()).tan())
        }
        GeoProjection::SouthPolarGnomonic { .. } => {
            let lat = boundinglat.clamp(-89.9, -30.0);
            Some((FRAC_PI_2 + lat.to_radians()).tan())
        }
        _ => None,
    }
}

fn goode_boundary() -> Vec<[f64; 2]> {
    const STEPS: usize = 36;
    let mut pts = Vec::with_capacity(12 * STEPS + 4);
    let mut push_edge = |lon_deg: f64, lon_m_deg: f64, lat_start: f64, lat_end: f64| {
        for i in 0..=STEPS {
            let lat = lat_start + (lat_end - lat_start) * (i as f64) / (STEPS as f64);
            let p = goode_project_lobe(lon_deg, lat, lon_m_deg);
            if pts.last().is_none_or(|last: &[f64; 2]| {
                (last[0] - p[0]).abs() > 1e-12 || (last[1] - p[1]).abs() > 1e-12
            }) {
                pts.push(p);
            }
        }
    };
    // Northern lobes (west to east)
    push_edge(-180.0, -100.0, 0.0, 90.0);
    push_edge(-40.0, -100.0, 90.0, 0.0);
    push_edge(-40.0, 30.0, 0.0, 90.0);
    push_edge(180.0, 30.0, 90.0, 0.0);
    // Southern lobes (east to west)
    push_edge(180.0, 140.0, 0.0, -90.0);
    push_edge(80.0, 140.0, -90.0, 0.0);
    push_edge(80.0, 20.0, 0.0, -90.0);
    push_edge(-20.0, 20.0, -90.0, 0.0);
    push_edge(-20.0, -60.0, 0.0, -90.0);
    push_edge(-100.0, -60.0, -90.0, 0.0);
    push_edge(-100.0, -160.0, 0.0, -90.0);
    push_edge(-180.0, -160.0, -90.0, 0.0);
    if let Some(&first) = pts.first()
        && let Some(last) = pts.last_mut()
    {
        if (last[0] - first[0]).abs() <= 1e-12 && (last[1] - first[1]).abs() <= 1e-12 {
            *last = first;
        } else {
            pts.push(first);
        }
    }
    pts
}

/// Returns a closed outline polygon `[x, y]` for the map projection boundary.
pub fn projection_boundary(proj: GeoProjection) -> Vec<[f64; 2]> {
    match proj {
        GeoProjection::PlateCarree
        | GeoProjection::Mercator
        | GeoProjection::Miller { .. }
        | GeoProjection::TransverseMercator { .. }
        | GeoProjection::RotatedPole { .. }
        | GeoProjection::UTM { .. }
        | GeoProjection::Cassini { .. }
        | GeoProjection::CylindricalEqualArea { .. } => {
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            rect_boundary(xmin, xmax, ymin, ymax)
        }
        GeoProjection::InterruptedGoodeHomolosine { .. } => goode_boundary(),
        GeoProjection::Healpix { .. } => crate::extra_proj::healpix::boundary_points(8),
        GeoProjection::Spilhaus => crate::extra_proj::spilhaus::boundary_points(16),
        GeoProjection::ObliqueMercator { azimuth_deg, .. } => {
            oblique_mercator_boundary(azimuth_deg)
        }
        GeoProjection::NaturalEarth { .. } => {
            crate::extra_proj::pseudocylindrical::natural_earth_boundary()
        }
        GeoProjection::NaturalEarthII { .. } => {
            crate::extra_proj::pseudocylindrical::natural_earth2_boundary()
        }
        GeoProjection::WagnerIV { .. } => crate::extra_proj::pseudocylindrical::wagner4_boundary(),
        GeoProjection::WagnerVII { .. } => crate::extra_proj::pseudocylindrical::wagner7_boundary(),
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => match tpeqd_half_sep_and_mid_lon(lon1, lat1, lon2, lat2) {
            Some((d, _)) => {
                let a = PI - d;
                let b = (PI * (PI - 2.0 * d)).max(0.0).sqrt();
                ellipse_boundary(a, b)
            }
            None => circle_boundary(PI),
        },
        GeoProjection::Orthographic { .. }
        | GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::SouthPolarStereo { .. } => circle_boundary(1.0),
        GeoProjection::NorthPolarAeqd { .. } | GeoProjection::SouthPolarAeqd { .. } => {
            circle_boundary(FRAC_PI_2)
        }
        GeoProjection::NorthPolarLaea { .. } | GeoProjection::SouthPolarLaea { .. } => {
            circle_boundary(SQRT_2)
        }
        GeoProjection::NorthPolarGnomonic { .. }
        | GeoProjection::SouthPolarGnomonic { .. }
        | GeoProjection::Gnomonic { .. } => circle_boundary(FRAC_PI_3.tan()),
        GeoProjection::LambertAzimuthalEqualArea { .. } | GeoProjection::Stereographic { .. } => {
            circle_boundary(2.0)
        }
        GeoProjection::AzimuthalEquidistant { .. } => circle_boundary(PI),
        GeoProjection::Geostationary {
            satellite_height, ..
        }
        | GeoProjection::NearsidePerspective {
            satellite_height, ..
        } => {
            let rmax = geostationary_radius(satellite_height)
                .map(|(_, r)| r)
                .unwrap_or(1.0);
            circle_boundary(rmax)
        }
        GeoProjection::LambertConformal {
            center_lat,
            std_parallels,
            ..
        } => {
            let (lat0, lat1) = default_lat_range(proj);
            let eval_proj = GeoProjection::LambertConformal {
                center_lon: 0.0,
                center_lat,
                std_parallels,
            };
            trace_lonlat_box_boundary(eval_proj, 0.0, -180.0, 180.0, lat0, lat1)
        }
        GeoProjection::AlbersEqualArea {
            center_lat,
            std_parallels,
            ..
        } => {
            let eval_proj = GeoProjection::AlbersEqualArea {
                center_lon: 0.0,
                center_lat,
                std_parallels,
            };
            trace_lonlat_box_boundary(eval_proj, 0.0, -180.0, 180.0, -90.0, 90.0)
        }
        GeoProjection::EquidistantConic {
            center_lat,
            std_parallels,
            ..
        } => {
            let eval_proj = GeoProjection::EquidistantConic {
                center_lon: 0.0,
                center_lat,
                std_parallels,
            };
            trace_lonlat_box_boundary(eval_proj, 0.0, -180.0, 180.0, -90.0, 90.0)
        }
        GeoProjection::Robinson
        | GeoProjection::Mollweide
        | GeoProjection::EqualEarth
        | GeoProjection::Hammer
        | GeoProjection::Aitoff
        | GeoProjection::Sinusoidal
        | GeoProjection::EckertIV
        | GeoProjection::KavrayskiyVII { .. }
        | GeoProjection::WinkelTripel { .. }
        | GeoProjection::EckertI { .. }
        | GeoProjection::EckertII { .. }
        | GeoProjection::EckertIII { .. }
        | GeoProjection::EckertV { .. }
        | GeoProjection::EckertVI { .. }
        | GeoProjection::Polyconic { .. }
        | GeoProjection::Bonne { .. } => {
            // Center at 0 deg so +/-180 deg always traces the exact outer limb.
            let eval_proj = match proj {
                GeoProjection::KavrayskiyVII { .. } => {
                    GeoProjection::KavrayskiyVII { center_lon: 0.0 }
                }
                GeoProjection::WinkelTripel { .. } => {
                    GeoProjection::WinkelTripel { center_lon: 0.0 }
                }
                GeoProjection::EckertI { .. } => GeoProjection::EckertI { center_lon: 0.0 },
                GeoProjection::EckertII { .. } => GeoProjection::EckertII { center_lon: 0.0 },
                GeoProjection::EckertIII { .. } => GeoProjection::EckertIII { center_lon: 0.0 },
                GeoProjection::EckertV { .. } => GeoProjection::EckertV { center_lon: 0.0 },
                GeoProjection::EckertVI { .. } => GeoProjection::EckertVI { center_lon: 0.0 },
                GeoProjection::Polyconic { center_lat, .. } => GeoProjection::Polyconic {
                    center_lon: 0.0,
                    center_lat,
                },
                GeoProjection::Bonne { std_parallel, .. } => GeoProjection::Bonne {
                    center_lon: 0.0,
                    std_parallel,
                },
                other => other,
            };
            const LAT_STEPS: usize = 90; // 2-degree spacing
            let mut pts = Vec::with_capacity(2 * (LAT_STEPS + 1) + 1);
            // East limb: lon = +180 from -90 to +90
            for i in 0..=LAT_STEPS {
                let lat = -90.0 + 180.0 * (i as f64) / (LAT_STEPS as f64);
                if let Some(p) = project_lonlat(180.0, lat, eval_proj) {
                    pts.push(p);
                }
            }
            // West limb: lon = -180 from +90 down to -90
            for i in 0..=LAT_STEPS {
                let lat = 90.0 - 180.0 * (i as f64) / (LAT_STEPS as f64);
                if let Some(p) = project_lonlat(-180.0, lat, eval_proj) {
                    if pts.last().is_some_and(|last| {
                        (last[0] - p[0]).abs() < 1e-12 && (last[1] - p[1]).abs() < 1e-12
                    }) {
                        continue;
                    }
                    pts.push(p);
                }
            }
            if let Some(&first) = pts.first()
                && let Some(last) = pts.last_mut()
            {
                if (last[0] - first[0]).abs() <= 1e-12 && (last[1] - first[1]).abs() <= 1e-12 {
                    *last = first;
                } else {
                    pts.push(first);
                }
            }
            pts
        }
    }
}

/// Computes tight projected `(xmin, xmax, ymin, ymax)` bounds for a regional extent
/// (`lonlim`, `latlim`) or polar `boundinglat`, falling back to `projection_bounds(proj)`.
pub fn projection_extent_bounds(
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> (f64, f64, f64, f64) {
    if lonlim.is_none() && latlim.is_none() {
        if let Some(blat) = boundinglat
            && let Some(r) = polar_radius_at_lat(proj, blat)
        {
            return (-r, r, -r, r);
        }
        return projection_bounds(proj);
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let (lon0, lon1) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            if a <= b {
                (a, b)
            } else {
                (b, a)
            }
        }
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };
    let (def_lat0, def_lat1) = default_lat_range(proj);
    let (mut lat0, mut lat1) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            let lo = a.min(b).clamp(-90.0, 90.0);
            let hi = a.max(b).clamp(-90.0, 90.0);
            (lo, hi)
        }
        _ => (def_lat0, def_lat1),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat0 = lat0.max(blat.clamp(def_lat0, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat1 = lat1.min(blat.clamp(-89.9, def_lat1));
            }
            _ => {}
        }
    }
    if lat0 > lat1 {
        return projection_bounds(proj);
    }

    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;

    let mut sample = |lon: f64, lat: f64| {
        if let Some([x, y]) = project_lonlat_shifted(lon, lat, proj, center_lon) {
            xmin = xmin.min(x);
            xmax = xmax.max(x);
            ymin = ymin.min(y);
            ymax = ymax.max(y);
        }
    };

    // Dense perimeter sampling (64 intervals per edge)
    const PERIM_STEPS: usize = 64;
    for i in 0..=PERIM_STEPS {
        let t = (i as f64) / (PERIM_STEPS as f64);
        let lon = lon0 + (lon1 - lon0) * t;
        let lat = lat0 + (lat1 - lat0) * t;
        sample(lon, lat0);
        sample(lon, lat1);
        sample(lon0, lat);
        sample(lon1, lat);
    }

    // Interior grid sampling (17 x 17)
    const GRID_STEPS: usize = 16;
    for iy in 1..GRID_STEPS {
        let lat = lat0 + (lat1 - lat0) * (iy as f64) / (GRID_STEPS as f64);
        for ix in 1..GRID_STEPS {
            let lon = lon0 + (lon1 - lon0) * (ix as f64) / (GRID_STEPS as f64);
            sample(lon, lat);
        }
    }

    if xmin.is_finite()
        && xmax.is_finite()
        && ymin.is_finite()
        && ymax.is_finite()
        && xmin < xmax
        && ymin < ymax
    {
        (xmin, xmax, ymin, ymax)
    } else {
        projection_bounds(proj)
    }
}

/// Returns a closed outline polygon `[x, y]` for the map projection clipped to the requested
/// regional extent (`lonlim`/`latlim`) or polar `boundinglat`, respecting `round` for polar/regional frames.
pub fn projection_extent_boundary(
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round: bool,
) -> Vec<[f64; 2]> {
    if lonlim.is_none() && latlim.is_none() {
        if proj.is_polar() {
            let (xmin, xmax, ymin, ymax) =
                projection_extent_bounds(proj, center_lon, None, None, boundinglat);
            if round {
                return circle_boundary(xmax);
            }
            return rect_boundary(xmin, xmax, ymin, ymax);
        }
        return projection_boundary(proj);
    }

    let (xmin, xmax, ymin, ymax) =
        projection_extent_bounds(proj, center_lon, lonlim, latlim, boundinglat);
    if !round {
        return rect_boundary(xmin, xmax, ymin, ymax);
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let (lon0, lon1) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };
    let (def_lat0, def_lat1) = default_lat_range(proj);
    let (lat0, lat1) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-90.0, 90.0), a.max(b).clamp(-90.0, 90.0))
        }
        _ => (def_lat0, def_lat1),
    };
    let traced = trace_lonlat_box_boundary(proj, center_lon, lon0, lon1, lat0, lat1);
    if traced.len() >= 4 {
        traced
    } else {
        rect_boundary(xmin, xmax, ymin, ymax)
    }
}

/// Projects a `(lon_deg, lat_deg)` polyline, splitting at invisible points or antimeridian jumps.
pub fn project_polyline_lonlat(pts: &[(f64, f64)], proj: GeoProjection) -> Vec<Vec<[f64; 2]>> {
    project_polyline_lonlat_shifted(pts, proj, 0.0)
}

/// Projects a `(lon_deg, lat_deg)` polyline with `center_lon` shifting for global projections
/// that do not carry their own `center_lon`, splitting at invisible points or seam jumps.
pub fn project_polyline_lonlat_shifted(
    pts: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
    if matches!(proj, GeoProjection::Spilhaus) {
        return crate::extra_proj::spilhaus::project_polyline(pts);
    }

    let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
    let jump_threshold_x = 0.45 * (xmax - xmin);
    let jump_threshold_y = 0.45 * (ymax - ymin);

    let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::new();
    let mut prev_goode: Option<(bool, f64, f64)> = None;
    let mut prev_healpix: Option<(bool, isize)> = None;

    for &(lon, lat) in pts {
        match project_lonlat_shifted(lon, lat, proj, center_lon) {
            Some(p) => {
                let goode_lobe_jump = if let GeoProjection::InterruptedGoodeHomolosine {
                    center_lon: proj_clon,
                } = proj
                {
                    let dlon_deg = normalize_lon_keep_180(lon - proj_clon);
                    let north = lat >= 0.0;
                    let (_, _, lon_m) = goode_lobe(dlon_deg, north);
                    let crossed = prev_goode.is_some_and(|(prev_north, prev_lon_m, prev_lat)| {
                        let diff_lobe = (lon_m - prev_lon_m).abs() > 1e-6;
                        if !diff_lobe {
                            false
                        } else if prev_north == north {
                            lat.abs() > 1e-6 || prev_lat.abs() > 1e-6
                        } else {
                            prev_lat.abs().min(lat.abs()) > 5.0
                        }
                    });
                    prev_goode = Some((north, lon_m, lat));
                    crossed
                } else {
                    false
                };

                let healpix_lobe_jump = if let GeoProjection::Healpix {
                    center_lon: proj_clon,
                } = proj
                {
                    let curr = healpix_polar_lobe(lon, lat, proj_clon);
                    let crossed = match (prev_healpix, curr) {
                        (Some((pn, pl)), Some((cn, cl))) => pn != cn || pl != cl,
                        _ => false,
                    };
                    prev_healpix = curr;
                    crossed
                } else {
                    false
                };

                if let Some(&prev) = current.last()
                    && (goode_lobe_jump
                        || healpix_lobe_jump
                        || (p[0] - prev[0]).abs() > jump_threshold_x
                        || (p[1] - prev[1]).abs() > jump_threshold_y)
                {
                    if current.len() >= 2 {
                        segments.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                }
                current.push(p);
            }
            None => {
                prev_goode = None;
                prev_healpix = None;
                if current.len() >= 2 {
                    segments.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }
    }

    if current.len() >= 2 {
        segments.push(current);
    }
    segments
}

/// Generates projected meridian and parallel graticule polylines sampled at <= 3 degrees.
pub fn graticule_lines(
    proj: GeoProjection,
    lon_step_deg: f64,
    lat_step_deg: f64,
) -> Vec<Vec<[f64; 2]>> {
    graticule_lines_shifted(proj, 0.0, lon_step_deg, lat_step_deg, None, None, None)
}

/// Generates projected meridian and parallel graticule polylines with optional `center_lon`
/// shifting and regional `lonlim`/`latlim`/`boundinglat` clipping.
#[allow(clippy::too_many_arguments)]
pub fn graticule_lines_shifted(
    proj: GeoProjection,
    center_lon: f64,
    lon_step_deg: f64,
    lat_step_deg: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let mut lines = Vec::new();
    let (def_lat_min, def_lat_max) = default_lat_range(proj);
    let (mut lat_min, mut lat_max) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (
            a.min(b).clamp(def_lat_min, def_lat_max),
            a.max(b).clamp(def_lat_min, def_lat_max),
        ),
        _ => (def_lat_min, def_lat_max),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat_min = lat_min.max(blat.clamp(def_lat_min, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat_max = lat_max.min(blat.clamp(-89.9, def_lat_max));
            }
            _ => {}
        }
    }
    if lat_min >= lat_max {
        return lines;
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let (lon_min, lon_max) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };

    if lon_step_deg.is_finite() && lon_step_deg > 0.0 {
        let k_min = (lon_min / lon_step_deg).ceil() as i32;
        let k_max = (lon_max / lon_step_deg).floor() as i32;
        let n_samples = ((lat_max - lat_min) / 3.0).ceil().max(1.0) as usize;
        let mut pts = Vec::with_capacity(n_samples + 1);
        for k in k_min..=k_max {
            let lon = ((k as f64) * lon_step_deg).clamp(lon_min, lon_max);
            pts.clear();
            for i in 0..=n_samples {
                let lat = lat_min + (lat_max - lat_min) * (i as f64) / (n_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat_shifted(&pts, proj, center_lon));
        }
    }

    if lat_step_deg.is_finite() && lat_step_deg > 0.0 {
        let k_min = (lat_min / lat_step_deg).ceil() as i32;
        let k_max = (lat_max / lat_step_deg).floor() as i32;
        let lon_span = (lon_max - lon_min).max(1e-6);
        let lon_samples = (lon_span / 3.0).ceil().clamp(2.0, 120.0) as usize;
        let mut pts = Vec::with_capacity(lon_samples + 1);
        for k in k_min..=k_max {
            let lat = (k as f64) * lat_step_deg;
            if lat.abs() >= 90.0 - 1e-9 {
                continue;
            }
            if lat < lat_min - 1e-9 || lat > lat_max + 1e-9 {
                continue;
            }
            if matches!(proj, GeoProjection::Mercator) && lat.abs() >= 85.0 - 1e-9 {
                continue;
            }
            pts.clear();
            for i in 0..=lon_samples {
                let lon = lon_min + lon_span * (i as f64) / (lon_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat_shifted(&pts, proj, center_lon));
        }
    }

    lines
}

/// A meridian or parallel tick label positioned along a map boundary edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoTickLabel {
    pub x: f64,
    pub y: f64,
    pub label: String,
    /// `true` for longitude (meridian) labels, `false` for latitude (parallel) labels.
    pub is_lon: bool,
    /// Boundary side: `0 = bottom`, `1 = top`, `2 = left`, `3 = right`.
    pub side: u8,
}

/// Formats a geographic meridian or parallel coordinate as degrees (e.g. `"60°W"`, `"0°"`,
/// `"30°E"`, `"30°N"`, `"60°S"`) or degrees-minutes-seconds (`"45°30'N"`) when `dms == true`.
pub fn format_geo_tick_label(value_deg: f64, is_lon: bool, dms: bool) -> String {
    let val = if is_lon {
        normalize_lon_keep_180(value_deg)
    } else {
        value_deg.clamp(-90.0, 90.0)
    };
    let abs_val = val.abs();
    let hemi = if is_lon {
        if val < -1e-9 {
            "W"
        } else if val > 1e-9 {
            "E"
        } else {
            ""
        }
    } else if val < -1e-9 {
        "S"
    } else if val > 1e-9 {
        "N"
    } else {
        ""
    };

    if dms {
        let total_arcsec = (abs_val * 3600.0).round() as i64;
        let deg = total_arcsec / 3600;
        let rem = total_arcsec % 3600;
        let min = rem / 60;
        let sec = rem % 60;
        let suffix = if deg == 0 && min == 0 && sec == 0 {
            ""
        } else if is_lon && deg == 180 && min == 0 && sec == 0 {
            ""
        } else {
            hemi
        };
        if sec > 0 {
            format!("{deg}°{min}'{sec}\"{suffix}")
        } else if min > 0 {
            format!("{deg}°{min}'{suffix}")
        } else {
            format!("{deg}°{suffix}")
        }
    } else if (abs_val - abs_val.round()).abs() < 1e-6 {
        let deg = abs_val.round() as i64;
        if deg == 0 || (is_lon && deg == 180) {
            format!("{deg}°")
        } else {
            format!("{deg}°{hemi}")
        }
    } else {
        let s = format!("{abs_val:.2}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}°{hemi}")
    }
}

/// Computes meridian (bottom/top edges) and parallel (left/right edges) boundary tick labels
/// for any of the 51 native projections, supporting `center_lon`, regional `lonlim`/`latlim`,
/// polar `boundinglat`, and degree or DMS formatting.
#[allow(clippy::too_many_arguments)]
pub fn geo_tick_labels(
    proj: GeoProjection,
    center_lon: f64,
    lon_step: f64,
    lat_step: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    dms: bool,
) -> Vec<GeoTickLabel> {
    let mut ticks = Vec::new();
    let eff_clon = proj.effective_center_lon(center_lon);
    let (def_lat_min, def_lat_max) = default_lat_range(proj);
    let (mut lat_min, mut lat_max) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-90.0, 90.0), a.max(b).clamp(-90.0, 90.0))
        }
        _ => (def_lat_min, def_lat_max),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat_min = lat_min.max(blat.clamp(def_lat_min, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat_max = lat_max.min(blat.clamp(-89.9, def_lat_max));
            }
            _ => {}
        }
    }

    // Polar projections without regional lonlim/latlim: place meridian labels around the outer rim.
    if proj.is_polar() && lonlim.is_none() && latlim.is_none() {
        let rim_lat = match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => lat_min,
            _ => lat_max,
        };
        if lon_step.is_finite() && lon_step > 0.0 {
            let k_min = (-180.0 / lon_step).ceil() as i32;
            let k_max = (180.0 / lon_step).floor() as i32;
            for k in k_min..=k_max {
                let lon = (k as f64) * lon_step;
                if (lon + 180.0).abs() < 1e-6 {
                    // Avoid duplicate -180 and +180 on the closed polar circle.
                    continue;
                }
                if let Some([x, y]) = project_lonlat_shifted(lon, rim_lat, proj, center_lon) {
                    let side = if y.abs() >= x.abs() {
                        if y >= 0.0 { 1 } else { 0 }
                    } else if x >= 0.0 {
                        3
                    } else {
                        2
                    };
                    ticks.push(GeoTickLabel {
                        x,
                        y,
                        label: format_geo_tick_label(lon, true, dms),
                        is_lon: true,
                        side,
                    });
                }
            }
        }
        return ticks;
    }

    let (lon_min, lon_max) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };
    let (xmin, xmax, ymin, ymax) =
        projection_extent_bounds(proj, center_lon, lonlim, latlim, boundinglat);
    let eps_x = 1e-6 * (xmax - xmin).max(1.0);
    let eps_y = 1e-6 * (ymax - ymin).max(1.0);
    let in_bounds = |p: [f64; 2]| {
        p[0] >= xmin - eps_x && p[0] <= xmax + eps_x && p[1] >= ymin - eps_y && p[1] <= ymax + eps_y
    };

    let collapses_poles = matches!(
        proj,
        GeoProjection::Mollweide
            | GeoProjection::Hammer
            | GeoProjection::Aitoff
            | GeoProjection::Sinusoidal
            | GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Polyconic { .. }
            | GeoProjection::Bonne { .. }
    );
    let limb_culled = matches!(
        proj,
        GeoProjection::Orthographic { .. }
            | GeoProjection::Geostationary { .. }
            | GeoProjection::NearsidePerspective { .. }
            | GeoProjection::Gnomonic { .. }
            | GeoProjection::Stereographic { .. }
            | GeoProjection::TransverseMercator { .. }
            | GeoProjection::ObliqueMercator { .. }
            | GeoProjection::UTM { .. }
    );

    // Meridian ticks (bottom = 0, top = 1)
    if lon_step.is_finite() && lon_step > 0.0 {
        let k_min = (lon_min / lon_step).ceil() as i32;
        let k_max = (lon_max / lon_step).floor() as i32;
        for k in k_min..=k_max {
            let lon = (k as f64) * lon_step;
            let label = format_geo_tick_label(lon, true, dms);
            if collapses_poles && lonlim.is_none() && latlim.is_none() {
                // Poles collapse to a single point; place meridian ticks cleanly along equator.
                if let Some(p) = project_lonlat_shifted(lon, 0.0, proj, center_lon)
                    && in_bounds(p)
                {
                    ticks.push(GeoTickLabel {
                        x: p[0],
                        y: p[1],
                        label,
                        is_lon: true,
                        side: 0,
                    });
                }
                continue;
            }

            let bottom_pt = project_lonlat_shifted(lon, lat_min, proj, center_lon).or_else(|| {
                if limb_culled {
                    // Scan northward from lat_min to find first visible point on meridian
                    (0..=90)
                        .map(|i| lat_min + (lat_max - lat_min) * (i as f64) / 90.0)
                        .find_map(|lat| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = bottom_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label: label.clone(),
                    is_lon: true,
                    side: 0,
                });
            }

            let top_pt = project_lonlat_shifted(lon, lat_max, proj, center_lon).or_else(|| {
                if limb_culled {
                    (0..=90)
                        .map(|i| lat_max - (lat_max - lat_min) * (i as f64) / 90.0)
                        .find_map(|lat| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = top_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label,
                    is_lon: true,
                    side: 1,
                });
            }
        }
    }

    // Parallel ticks (left = 2, right = 3)
    if lat_step.is_finite() && lat_step > 0.0 {
        let k_min = (lat_min / lat_step).ceil() as i32;
        let k_max = (lat_max / lat_step).floor() as i32;
        for k in k_min..=k_max {
            let lat = (k as f64) * lat_step;
            if lat.abs() >= 90.0 - 1e-6 {
                continue;
            }
            if matches!(proj, GeoProjection::Mercator) && lat.abs() > 85.0 + 1e-6 {
                continue;
            }
            let label = format_geo_tick_label(lat, false, dms);

            let left_pt = project_lonlat_shifted(lon_min, lat, proj, center_lon).or_else(|| {
                if limb_culled {
                    (0..=180)
                        .map(|i| lon_min + (lon_max - lon_min) * (i as f64) / 180.0)
                        .find_map(|lon| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = left_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label: label.clone(),
                    is_lon: false,
                    side: 2,
                });
            }

            let right_pt = project_lonlat_shifted(lon_max, lat, proj, center_lon).or_else(|| {
                if limb_culled {
                    (0..=180)
                        .map(|i| lon_max - (lon_max - lon_min) * (i as f64) / 180.0)
                        .find_map(|lon| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = right_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label,
                    is_lon: false,
                    side: 3,
                });
            }
        }
    }

    ticks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_name_aliases_and_case() {
        assert_eq!(
            GeoProjection::from_name("PlateCarree", None, None),
            Some(GeoProjection::PlateCarree)
        );
        assert_eq!(
            GeoProjection::from_name("equirectangular", None, None),
            Some(GeoProjection::PlateCarree)
        );
        assert_eq!(
            GeoProjection::from_name("MERCATOR", None, None),
            Some(GeoProjection::Mercator)
        );
        assert_eq!(
            GeoProjection::from_name("robinson", None, None),
            Some(GeoProjection::Robinson)
        );
        assert_eq!(
            GeoProjection::from_name("mollweide", None, None),
            Some(GeoProjection::Mollweide)
        );
        assert_eq!(
            GeoProjection::from_name("ortho", Some(-45.0), Some(30.0)),
            Some(GeoProjection::Orthographic {
                center_lon: -45.0,
                center_lat: 30.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("orthographic", None, None),
            Some(GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 0.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("equal_earth", None, None),
            Some(GeoProjection::EqualEarth)
        );
        assert_eq!(
            GeoProjection::from_name("EqualEarth", None, None),
            Some(GeoProjection::EqualEarth)
        );
        assert_eq!(GeoProjection::from_name("unknown", None, None), None);
    }

    #[test]
    fn plate_carree_and_mercator_math() {
        assert_eq!(
            project_lonlat(-120.5, 42.25, GeoProjection::PlateCarree),
            Some([-120.5, 42.25])
        );
        assert_eq!(
            projection_bounds(GeoProjection::PlateCarree),
            (-180.0, 180.0, -90.0, 90.0)
        );

        let origin = project_lonlat(0.0, 0.0, GeoProjection::Mercator).unwrap();
        assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);

        let clamped_n = project_lonlat(180.0, 90.0, GeoProjection::Mercator).unwrap();
        let at_85 = project_lonlat(180.0, 85.0, GeoProjection::Mercator).unwrap();
        assert!((clamped_n[0] - PI).abs() < 1e-12);
        assert!((clamped_n[1] - at_85[1]).abs() < 1e-12);

        let (_, _, ymin, ymax) = projection_bounds(GeoProjection::Mercator);
        assert!((ymax - at_85[1]).abs() < 1e-12);
        assert!((ymin + at_85[1]).abs() < 1e-12);
    }

    #[test]
    fn robinson_exact_table_and_smoothness() {
        for (idx, (&xf, &yf)) in ROBINSON_X.iter().zip(ROBINSON_Y.iter()).enumerate() {
            let lat = (idx as f64) * 5.0;
            let p = project_lonlat(180.0, lat, GeoProjection::Robinson).unwrap();
            assert!((p[0] - ROBINSON_FXC * PI * xf).abs() < 1e-12);
            assert!((p[1] - ROBINSON_FYC * yf).abs() < 1e-12);
        }
        // Check intermediate point stays monotonic and within bounds
        let (xmin, xmax, ymin, ymax) = projection_bounds(GeoProjection::Robinson);
        for lat_i in -90..=90 {
            let p = project_lonlat(180.0, lat_i as f64 + 0.37, GeoProjection::Robinson).unwrap();
            assert!(p[0] >= xmin && p[0] <= xmax);
            assert!(p[1] >= ymin && p[1] <= ymax);
        }
    }

    #[test]
    fn mollweide_convergence_and_bounds() {
        let eq = project_lonlat(180.0, 0.0, GeoProjection::Mollweide).unwrap();
        assert!((eq[0] - 2.0 * SQRT_2).abs() < 1e-12);
        assert!(eq[1].abs() < 1e-12);

        let pole = project_lonlat(75.0, 90.0, GeoProjection::Mollweide).unwrap();
        assert!(pole[0].abs() < 1e-12);
        assert!((pole[1] - SQRT_2).abs() < 1e-12);

        // Verify area-preserving parametric equation residual at arbitrary latitudes
        for &lat in &[-89.9, -60.0, -23.5, 15.0, 45.0, 72.3, 89.9] {
            let p = project_lonlat(45.0, lat, GeoProjection::Mollweide).unwrap();
            let sin_theta = p[1] / SQRT_2;
            let theta = sin_theta.asin();
            let lhs = 2.0 * theta + (2.0 * theta).sin();
            let rhs = PI * lat.to_radians().sin();
            assert!((lhs - rhs).abs() < 1e-11, "lat={lat}: {lhs} != {rhs}");
        }
    }

    #[test]
    fn equal_earth_polynomial_and_bounds() {
        let origin = project_lonlat(0.0, 0.0, GeoProjection::EqualEarth).unwrap();
        assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);

        let (xmin, xmax, ymin, ymax) = projection_bounds(GeoProjection::EqualEarth);
        let eq_east = project_lonlat(180.0, 0.0, GeoProjection::EqualEarth).unwrap();
        let pole_n = project_lonlat(0.0, 90.0, GeoProjection::EqualEarth).unwrap();
        assert!((eq_east[0] - xmax).abs() < 1e-12);
        assert!((pole_n[1] - ymax).abs() < 1e-12);
        assert!((xmin + xmax).abs() < 1e-12 && (ymin + ymax).abs() < 1e-12);
    }

    #[test]
    fn orthographic_hemisphere_culling() {
        let proj = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        };
        let center = project_lonlat(0.0, 20.0, proj).unwrap();
        assert!(center[0].abs() < 1e-12 && center[1].abs() < 1e-12);

        // Antimeridian / back hemisphere must be culled
        assert!(project_lonlat(180.0, -20.0, proj).is_none());
        assert!(project_lonlat(120.0, 0.0, proj).is_none());

        // Front points must lie inside unit disk
        let front = project_lonlat(30.0, 45.0, proj).unwrap();
        assert!(front[0] * front[0] + front[1] * front[1] <= 1.0 + 1e-12);
    }

    #[test]
    fn boundary_polygons_are_closed_and_within_bounds() {
        let projs = [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::Orthographic {
                center_lon: 10.0,
                center_lat: 20.0,
            },
            GeoProjection::EqualEarth,
        ];
        for proj in projs {
            let b = projection_boundary(proj);
            assert!(b.len() >= 5);
            assert_eq!(b.first(), b.last());
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            for p in &b {
                assert!(
                    p[0] >= xmin - 1e-9
                        && p[0] <= xmax + 1e-9
                        && p[1] >= ymin - 1e-9
                        && p[1] <= ymax + 1e-9
                );
            }
        }
        let ortho_b = projection_boundary(GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        });
        assert_eq!(ortho_b.len(), 129);
    }

    #[test]
    fn polyline_antimeridian_and_back_hemisphere_splitting() {
        let crossing = [(-170.0, 10.0), (-178.0, 10.0), (178.0, 10.0), (170.0, 10.0)];
        for proj in [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::EqualEarth,
        ] {
            let segs = project_polyline_lonlat(&crossing, proj);
            assert_eq!(segs.len(), 2);
            let (xmin, xmax, _, _) = projection_bounds(proj);
            let max_jump = 0.45 * (xmax - xmin);
            for seg in segs {
                for w in seg.windows(2) {
                    assert!((w[1][0] - w[0][0]).abs() <= max_jump);
                }
            }
        }

        // Orthographic splits across back hemisphere
        let ortho = GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let ring = [
            (-40.0, 0.0),
            (0.0, 0.0),
            (40.0, 0.0),
            (120.0, 0.0),
            (180.0, 0.0),
            (-120.0, 0.0),
            (-30.0, 10.0),
            (20.0, 10.0),
        ];
        let segs = project_polyline_lonlat(&ring, ortho);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 3);
        assert_eq!(segs[1].len(), 2);
    }

    #[test]
    fn graticule_lines_generated_cleanly() {
        for proj in all_20_projections() {
            let lines = graticule_lines(proj, 30.0, 30.0);
            assert!(!lines.is_empty(), "empty graticules for {proj:?}");
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            for line in &lines {
                assert!(line.len() >= 2);
                for p in line {
                    assert!(
                        p[0] >= xmin - 1e-9
                            && p[0] <= xmax + 1e-9
                            && p[1] >= ymin - 1e-9
                            && p[1] <= ymax + 1e-9,
                        "graticule out of bounds for {proj:?}: {p:?}"
                    );
                }
            }
        }
    }

    fn all_20_projections() -> [GeoProjection; 20] {
        [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 25.0,
            },
            GeoProjection::EqualEarth,
            GeoProjection::Hammer,
            GeoProjection::Aitoff,
            GeoProjection::Sinusoidal,
            GeoProjection::EckertIV,
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
            GeoProjection::KavrayskiyVII { center_lon: 0.0 },
            GeoProjection::WinkelTripel { center_lon: 0.0 },
            GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
            GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
            GeoProjection::NorthPolarLaea { center_lon: 0.0 },
            GeoProjection::SouthPolarLaea { center_lon: 0.0 },
            GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
            GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
        ]
    }

    #[test]
    fn all_20_projections_aliases_and_canonical_round_trip() {
        for proj in all_20_projections() {
            let name = proj.canonical_name();
            let (clon, clat) = match proj {
                GeoProjection::Orthographic {
                    center_lon,
                    center_lat,
                } => (Some(center_lon), Some(center_lat)),
                GeoProjection::NorthPolarStereo { center_lon }
                | GeoProjection::SouthPolarStereo { center_lon }
                | GeoProjection::KavrayskiyVII { center_lon }
                | GeoProjection::WinkelTripel { center_lon }
                | GeoProjection::NorthPolarAeqd { center_lon }
                | GeoProjection::SouthPolarAeqd { center_lon }
                | GeoProjection::NorthPolarLaea { center_lon }
                | GeoProjection::SouthPolarLaea { center_lon }
                | GeoProjection::NorthPolarGnomonic { center_lon }
                | GeoProjection::SouthPolarGnomonic { center_lon } => (Some(center_lon), None),
                _ => (None, None),
            };
            assert_eq!(GeoProjection::from_name(name, clon, clat), Some(proj));
        }

        // Check new projection aliases
        for alias in ["kav7", "kavrayskiy7", "kavrayskiyvii", "kavrayskiy_vii"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(15.0), None),
                Some(GeoProjection::KavrayskiyVII { center_lon: 15.0 })
            );
        }
        for alias in ["wintri", "winkel_tripel", "winkeltripel"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-20.0), None),
                Some(GeoProjection::WinkelTripel { center_lon: -20.0 })
            );
        }
        for alias in ["npaeqd", "north_polar_azimuthal_equidistant"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::NorthPolarAeqd { center_lon: 10.0 })
            );
        }
        for alias in ["spaeqd", "south_polar_azimuthal_equidistant"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::SouthPolarAeqd { center_lon: 10.0 })
            );
        }
        for alias in ["nplaea", "north_polar_lambert_azimuthal_equal_area"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::NorthPolarLaea { center_lon: 10.0 })
            );
        }
        for alias in ["splaea", "south_polar_lambert_azimuthal_equal_area"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::SouthPolarLaea { center_lon: 10.0 })
            );
        }
        for alias in ["npgnom", "north_polar_gnomonic"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::NorthPolarGnomonic { center_lon: 10.0 })
            );
        }
        for alias in ["spgnom", "south_polar_gnomonic"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::SouthPolarGnomonic { center_lon: 10.0 })
            );
        }
    }

    #[test]
    fn all_20_projections_boundaries_and_bounds() {
        for proj in all_20_projections() {
            let b = projection_boundary(proj);
            assert!(b.len() >= 5, "boundary too short for {proj:?}");
            assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            assert!(xmin < xmax && ymin < ymax);
            for p in &b {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(
                    p[0] >= xmin - 1e-9
                        && p[0] <= xmax + 1e-9
                        && p[1] >= ymin - 1e-9
                        && p[1] <= ymax + 1e-9,
                    "boundary point out of bounds for {proj:?}: {p:?}"
                );
            }
        }
    }

    #[test]
    fn kavrayskiy7_and_winkel_tripel_math() {
        let kav = GeoProjection::KavrayskiyVII { center_lon: 0.0 };
        let origin = project_lonlat(0.0, 0.0, kav).unwrap();
        assert!(origin[0].abs() < 1e-12 && origin[1].abs() < 1e-12);
        let eq_east = project_lonlat(180.0, 0.0, kav).unwrap();
        let (_, xmax_k, _, ymax_k) = projection_bounds(kav);
        assert!((eq_east[0] - xmax_k).abs() < 1e-12);
        let pole_n = project_lonlat(0.0, 90.0, kav).unwrap();
        assert!((pole_n[1] - ymax_k).abs() < 1e-12);
        // Center longitude shift
        let shifted = GeoProjection::KavrayskiyVII { center_lon: 45.0 };
        let c = project_lonlat(45.0, 0.0, shifted).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);

        let win = GeoProjection::WinkelTripel { center_lon: 0.0 };
        let origin_w = project_lonlat(0.0, 0.0, win).unwrap();
        assert!(origin_w[0].abs() < 1e-12 && origin_w[1].abs() < 1e-12);
        let eq_w = project_lonlat(180.0, 0.0, win).unwrap();
        let (_, xmax_w, _, ymax_w) = projection_bounds(win);
        assert!((eq_w[0] - xmax_w).abs() < 1e-12);
        assert!((xmax_w - (1.0 + FRAC_PI_2)).abs() < 1e-12);
        let pole_w = project_lonlat(0.0, 90.0, win).unwrap();
        assert!((pole_w[1] - ymax_w).abs() < 1e-12);
        // Standard parallel phi1 = acos(2/pi): dx/dlon at equator == cos(phi1)? No:
        // At (dlon, 0), x = 0.5 * (dlon * (2/pi) + 2 * sin(dlon/2) / (dlon/2 / sin(dlon/2))) = 0.5 * (2*dlon/pi + dlon)
        let p_test = project_lonlat(60.0, 30.0, win).unwrap();
        let dlon = 60.0_f64.to_radians();
        let lat = 30.0_f64.to_radians();
        let alpha = (lat.cos() * (0.5 * dlon).cos()).acos();
        let sinc = alpha.sin() / alpha;
        let expected_x = 0.5 * (dlon * (2.0 / PI) + 2.0 * lat.cos() * (0.5 * dlon).sin() / sinc);
        let expected_y = 0.5 * (lat + lat.sin() / sinc);
        assert!((p_test[0] - expected_x).abs() < 1e-12);
        assert!((p_test[1] - expected_y).abs() < 1e-12);
    }

    #[test]
    fn polar_aeqd_laea_gnomonic_math_and_clipping() {
        // AEQD
        let np_aeqd = GeoProjection::NorthPolarAeqd { center_lon: 0.0 };
        assert!(project_lonlat(0.0, -1.0, np_aeqd).is_none());
        let p0 = project_lonlat(0.0, 90.0, np_aeqd).unwrap();
        assert!(p0[0].abs() < 1e-12 && p0[1].abs() < 1e-12);
        let eq = project_lonlat(90.0, 0.0, np_aeqd).unwrap();
        assert!((eq[0] - FRAC_PI_2).abs() < 1e-12 && eq[1].abs() < 1e-12);

        let sp_aeqd = GeoProjection::SouthPolarAeqd { center_lon: 0.0 };
        assert!(project_lonlat(0.0, 1.0, sp_aeqd).is_none());
        let sp0 = project_lonlat(0.0, -90.0, sp_aeqd).unwrap();
        assert!(sp0[0].abs() < 1e-12 && sp0[1].abs() < 1e-12);
        let sp_eq = project_lonlat(0.0, 0.0, sp_aeqd).unwrap();
        assert!(sp_eq[0].abs() < 1e-12 && (sp_eq[1] - FRAC_PI_2).abs() < 1e-12);

        // LAEA
        let np_laea = GeoProjection::NorthPolarLaea { center_lon: 0.0 };
        assert!(project_lonlat(0.0, -5.0, np_laea).is_none());
        let laea_eq = project_lonlat(0.0, 0.0, np_laea).unwrap();
        assert!(laea_eq[0].abs() < 1e-12 && (laea_eq[1] + SQRT_2).abs() < 1e-12);

        let sp_laea = GeoProjection::SouthPolarLaea { center_lon: 0.0 };
        assert!(project_lonlat(0.0, 5.0, sp_laea).is_none());
        let sp_laea_eq = project_lonlat(0.0, 0.0, sp_laea).unwrap();
        assert!(sp_laea_eq[0].abs() < 1e-12 && (sp_laea_eq[1] - SQRT_2).abs() < 1e-12);

        // Gnomonic (clipped at +/- 30 deg)
        let np_gnom = GeoProjection::NorthPolarGnomonic { center_lon: 0.0 };
        assert!(project_lonlat(0.0, 29.9, np_gnom).is_none());
        assert!(project_lonlat(0.0, 0.0, np_gnom).is_none());
        let gnom_30 = project_lonlat(0.0, 30.0, np_gnom).unwrap();
        assert!(gnom_30[0].abs() < 1e-12 && (gnom_30[1] + FRAC_PI_3.tan()).abs() < 1e-12);

        let sp_gnom = GeoProjection::SouthPolarGnomonic { center_lon: 0.0 };
        assert!(project_lonlat(0.0, -29.9, sp_gnom).is_none());
        assert!(project_lonlat(0.0, 0.0, sp_gnom).is_none());
        let sp_gnom_30 = project_lonlat(0.0, -30.0, sp_gnom).unwrap();
        assert!(sp_gnom_30[0].abs() < 1e-12 && (sp_gnom_30[1] - FRAC_PI_3.tan()).abs() < 1e-12);
    }

    fn all_30_projections() -> [GeoProjection; 30] {
        [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 25.0,
            },
            GeoProjection::EqualEarth,
            GeoProjection::Hammer,
            GeoProjection::Aitoff,
            GeoProjection::Sinusoidal,
            GeoProjection::EckertIV,
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
            GeoProjection::KavrayskiyVII { center_lon: 0.0 },
            GeoProjection::WinkelTripel { center_lon: 0.0 },
            GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
            GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
            GeoProjection::NorthPolarLaea { center_lon: 0.0 },
            GeoProjection::SouthPolarLaea { center_lon: 0.0 },
            GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
            GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            GeoProjection::AlbersEqualArea {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            GeoProjection::LambertAzimuthalEqualArea {
                center_lon: 10.0,
                center_lat: 52.0,
            },
            GeoProjection::AzimuthalEquidistant {
                center_lon: 0.0,
                center_lat: 40.0,
            },
            GeoProjection::Stereographic {
                center_lon: -10.0,
                center_lat: 50.0,
            },
            GeoProjection::Gnomonic {
                center_lon: 0.0,
                center_lat: 30.0,
            },
            GeoProjection::TransverseMercator {
                center_lon: 15.0,
                center_lat: 0.0,
            },
            GeoProjection::Miller { center_lon: 0.0 },
            GeoProjection::EquidistantConic {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            GeoProjection::Geostationary {
                center_lon: -75.0,
                satellite_height: 35_785_831.0,
            },
        ]
    }

    #[test]
    fn all_30_projections_builtin_names_aliases_and_round_trip() {
        assert_eq!(GeoProjection::builtin_names().len(), 51);
        for &name in GeoProjection::builtin_names() {
            let proj = GeoProjection::from_name(name, None, None)
                .unwrap_or_else(|| panic!("builtin name {name} failed to parse"));
            assert_eq!(proj.canonical_name(), name);
        }

        // Verify all 10 new short Cartopy/PROJ aliases
        assert!(matches!(
            GeoProjection::from_name("lcc", Some(-96.0), None),
            Some(GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0)
            })
        ));
        assert!(matches!(
            GeoProjection::from_name("aea", Some(-96.0), None),
            Some(GeoProjection::AlbersEqualArea {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0)
            })
        ));
        assert_eq!(
            GeoProjection::from_name("laea", Some(10.0), Some(50.0)),
            Some(GeoProjection::LambertAzimuthalEqualArea {
                center_lon: 10.0,
                center_lat: 50.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("aeqd", Some(-20.0), Some(30.0)),
            Some(GeoProjection::AzimuthalEquidistant {
                center_lon: -20.0,
                center_lat: 30.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("stere", Some(0.0), Some(45.0)),
            Some(GeoProjection::Stereographic {
                center_lon: 0.0,
                center_lat: 45.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("gnom", Some(5.0), Some(40.0)),
            Some(GeoProjection::Gnomonic {
                center_lon: 5.0,
                center_lat: 40.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("tmerc", Some(9.0), Some(0.0)),
            Some(GeoProjection::TransverseMercator {
                center_lon: 9.0,
                center_lat: 0.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("mill", Some(180.0), None),
            Some(GeoProjection::Miller { center_lon: 180.0 })
        );
        assert!(matches!(
            GeoProjection::from_name("eqdc", Some(-96.0), None),
            Some(GeoProjection::EquidistantConic {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0)
            })
        ));
        assert!(matches!(
            GeoProjection::from_name("geos", Some(-75.0), None),
            Some(GeoProjection::Geostationary {
                center_lon: -75.0,
                satellite_height
            }) if (satellite_height - 35_785_831.0).abs() < 1e-6
        ));
    }

    #[test]
    fn all_30_projections_boundaries_bounds_and_graticules() {
        for proj in all_30_projections() {
            let b = projection_boundary(proj);
            assert!(b.len() >= 5, "boundary too short for {proj:?}");
            assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            assert!(xmin < xmax && ymin < ymax, "invalid bounds for {proj:?}");
            for p in &b {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(
                    p[0] >= xmin - 1e-6
                        && p[0] <= xmax + 1e-6
                        && p[1] >= ymin - 1e-6
                        && p[1] <= ymax + 1e-6,
                    "boundary point out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                );
            }

            let lines = graticule_lines(proj, 30.0, 30.0);
            assert!(!lines.is_empty(), "empty graticules for {proj:?}");
            for line in &lines {
                assert!(line.len() >= 2);
                for p in line {
                    assert!(
                        p[0] >= xmin - 1e-6
                            && p[0] <= xmax + 1e-6
                            && p[1] >= ymin - 1e-6
                            && p[1] <= ymax + 1e-6,
                        "graticule out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                    );
                }
            }
        }
    }

    #[test]
    fn new_10_projections_exact_math() {
        // 1. LambertConformal: center projects to (0, 0), north pole projects to x=0
        let lcc = GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        };
        let c = project_lonlat(-96.0, 39.0, lcc).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let east = project_lonlat(-75.0, 35.0, lcc).unwrap();
        let west = project_lonlat(-117.0, 35.0, lcc).unwrap();
        assert!((east[0] + west[0]).abs() < 1e-12);
        assert!((east[1] - west[1]).abs() < 1e-12);
        assert!(east[0] > 0.0);
        // Far south clipped
        assert!(project_lonlat(-96.0, -80.0, lcc).is_none());

        // 2. AlbersEqualArea: center projects to (0, 0), symmetric E/W
        let aea = GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        };
        let c = project_lonlat(-96.0, 39.0, aea).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let p_e = project_lonlat(-80.0, 40.0, aea).unwrap();
        let p_w = project_lonlat(-112.0, 40.0, aea).unwrap();
        assert!((p_e[0] + p_w[0]).abs() < 1e-12 && (p_e[1] - p_w[1]).abs() < 1e-12);

        // 3. LambertAzimuthalEqualArea: center -> (0,0), antipode -> None, 90 deg away -> r = sqrt(2)
        let laea = GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let c = project_lonlat(0.0, 0.0, laea).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        assert!(project_lonlat(180.0, 0.0, laea).is_none());
        let q = project_lonlat(90.0, 0.0, laea).unwrap();
        assert!((q[0] - SQRT_2).abs() < 1e-12 && q[1].abs() < 1e-12);

        // 4. AzimuthalEquidistant: distance from center equals angular distance in radians
        let aeqd = GeoProjection::AzimuthalEquidistant {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let c = project_lonlat(0.0, 0.0, aeqd).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let q = project_lonlat(90.0, 0.0, aeqd).unwrap();
        assert!((q[0] - FRAC_PI_2).abs() < 1e-12 && q[1].abs() < 1e-12);
        assert!(project_lonlat(180.0, 0.0, aeqd).is_none());

        // 5. Stereographic: center -> (0,0), 90 deg away -> r = 2.0, back hemisphere -> None
        let stere = GeoProjection::Stereographic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let c = project_lonlat(0.0, 0.0, stere).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let q = project_lonlat(90.0, 0.0, stere).unwrap();
        assert!((q[0] - 2.0).abs() < 1e-12 && q[1].abs() < 1e-12);
        assert!(project_lonlat(120.0, 0.0, stere).is_none());

        // 6. Gnomonic: center -> (0,0), 45 deg -> tan(45) = 1.0, >60 deg -> None
        let gnom = GeoProjection::Gnomonic {
            center_lon: 0.0,
            center_lat: 0.0,
        };
        let c = project_lonlat(0.0, 0.0, gnom).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let q = project_lonlat(45.0, 0.0, gnom).unwrap();
        assert!((q[0] - 1.0).abs() < 1e-12 && q[1].abs() < 1e-12);
        assert!(project_lonlat(65.0, 0.0, gnom).is_none());

        // 7. TransverseMercator: center -> (0,0), central meridian y = lat - lat0
        let tmerc = GeoProjection::TransverseMercator {
            center_lon: 15.0,
            center_lat: 10.0,
        };
        let c = project_lonlat(15.0, 10.0, tmerc).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let north = project_lonlat(15.0, 55.0, tmerc).unwrap();
        assert!(north[0].abs() < 1e-12 && (north[1] - 45.0_f64.to_radians()).abs() < 1e-12);
        assert!(project_lonlat(120.0, 0.0, tmerc).is_none());

        // 8. Miller: center -> (0,0), poles finite at 1.25 * ln(tan(81 deg))
        let mill = GeoProjection::Miller { center_lon: 30.0 };
        let c = project_lonlat(30.0, 0.0, mill).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let pole = project_lonlat(30.0, 90.0, mill).unwrap();
        let expected_ymax = 1.25 * (FRAC_PI_4 + 0.4 * FRAC_PI_2).tan().ln();
        assert!((pole[1] - expected_ymax).abs() < 1e-12);

        // 9. EquidistantConic: center -> (0,0), central meridian spacing equals delta-lat in radians
        let eqdc = GeoProjection::EquidistantConic {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        };
        let c = project_lonlat(-96.0, 39.0, eqdc).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let p_n = project_lonlat(-96.0, 49.0, eqdc).unwrap();
        assert!(p_n[0].abs() < 1e-12 && (p_n[1] - 10.0_f64.to_radians()).abs() < 1e-12);

        // 10. Geostationary: sub-satellite -> (0,0), back hemisphere -> None, horizon radius exact
        let geos = GeoProjection::Geostationary {
            center_lon: -75.0,
            satellite_height: 35_785_831.0,
        };
        let c = project_lonlat(-75.0, 0.0, geos).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        assert!(project_lonlat(105.0, 0.0, geos).is_none());
        let (_, rmax, _, _) = projection_bounds(geos);
        let front = project_lonlat(-45.0, 30.0, geos).unwrap();
        assert!(front[0] * front[0] + front[1] * front[1] < rmax * rmax);
    }

    #[test]
    fn center_lon_shifting_for_global_projections() {
        for proj in [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::EqualEarth,
            GeoProjection::Hammer,
            GeoProjection::Aitoff,
            GeoProjection::Sinusoidal,
            GeoProjection::EckertIV,
        ] {
            // Point at center_lon should map to x == 0
            let p = project_lonlat_shifted(180.0, 0.0, proj, 180.0).unwrap();
            assert!(
                p[0].abs() < 1e-12 && p[1].abs() < 1e-12,
                "failed for {proj:?}"
            );
            // Shifted with center_lon = 0 matches unshifted project_lonlat
            let a = project_lonlat_shifted(-45.0, 30.0, proj, 0.0).unwrap();
            let b = project_lonlat(-45.0, 30.0, proj).unwrap();
            assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
        }

        // Polyline crossing the prime meridian splits when centered at 180° (seam is at 0°)
        let crossing_zero = [(-10.0, 0.0), (-2.0, 0.0), (2.0, 0.0), (10.0, 0.0)];
        let segs = project_polyline_lonlat_shifted(&crossing_zero, GeoProjection::Robinson, 180.0);
        assert_eq!(segs.len(), 2);

        // Projections with their own center_lon ignore the external center_lon argument
        let ortho = GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 0.0,
        };
        assert_eq!(
            project_lonlat_shifted(-30.0, 0.0, ortho, 90.0),
            project_lonlat(-30.0, 0.0, ortho)
        );
    }

    #[test]
    fn regional_extent_bounds_and_polar_boundinglat() {
        // Regional PlateCarree
        let (xmin, xmax, ymin, ymax) = projection_extent_bounds(
            GeoProjection::PlateCarree,
            0.0,
            Some((-130.0, -65.0)),
            Some((24.0, 50.0)),
            None,
        );
        assert!((xmin - (-130.0)).abs() < 1e-9);
        assert!((xmax - (-65.0)).abs() < 1e-9);
        assert!((ymin - 24.0).abs() < 1e-9);
        assert!((ymax - 50.0).abs() < 1e-9);

        // Polar boundinglat exact radius
        let np = GeoProjection::NorthPolarStereo { center_lon: 0.0 };
        let (xmin, xmax, ymin, ymax) = projection_extent_bounds(np, 0.0, None, None, Some(60.0));
        let expected_r = (0.5 * 30.0_f64.to_radians()).tan();
        assert!((xmax - expected_r).abs() < 1e-12);
        assert!((xmin + expected_r).abs() < 1e-12);
        assert!((ymax - expected_r).abs() < 1e-12);
        assert!((ymin + expected_r).abs() < 1e-12);

        // Polar boundary: round == true -> circle (129 pts), round == false -> square (5 pts)
        let b_round = projection_extent_boundary(np, 0.0, None, None, Some(60.0), true);
        assert_eq!(b_round.len(), 129);
        assert_eq!(b_round.first(), b_round.last());
        let b_square = projection_extent_boundary(np, 0.0, None, None, Some(60.0), false);
        assert_eq!(b_square.len(), 5);
        assert_eq!(b_square.first(), b_square.last());

        // Regional LCC curved boundary vs rectangular boundary
        let lcc = GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        };
        let b_curved = projection_extent_boundary(
            lcc,
            0.0,
            Some((-125.0, -67.0)),
            Some((24.0, 50.0)),
            None,
            true,
        );
        assert!(b_curved.len() > 10);
        assert_eq!(b_curved.first(), b_curved.last());
        let b_rect = projection_extent_boundary(
            lcc,
            0.0,
            Some((-125.0, -67.0)),
            Some((24.0, 50.0)),
            None,
            false,
        );
        assert_eq!(b_rect.len(), 5);
    }

    #[test]
    fn geo_tick_label_formatting_and_generation() {
        assert_eq!(format_geo_tick_label(-60.0, true, false), "60°W");
        assert_eq!(format_geo_tick_label(0.0, true, false), "0°");
        assert_eq!(format_geo_tick_label(30.0, true, false), "30°E");
        assert_eq!(format_geo_tick_label(180.0, true, false), "180°");
        assert_eq!(format_geo_tick_label(30.0, false, false), "30°N");
        assert_eq!(format_geo_tick_label(-60.0, false, false), "60°S");
        assert_eq!(format_geo_tick_label(0.0, false, false), "0°");
        assert_eq!(format_geo_tick_label(45.5, false, true), "45°30'N");
        assert_eq!(format_geo_tick_label(-122.25, true, true), "122°15'W");

        // PlateCarree regional ticks
        let ticks = geo_tick_labels(
            GeoProjection::PlateCarree,
            0.0,
            30.0,
            15.0,
            Some((-120.0, -60.0)),
            Some((15.0, 45.0)),
            None,
            false,
        );
        assert!(
            ticks
                .iter()
                .any(|t| t.is_lon && t.side == 0 && t.label == "90°W")
        );
        assert!(
            ticks
                .iter()
                .any(|t| t.is_lon && t.side == 1 && t.label == "60°W")
        );
        assert!(
            ticks
                .iter()
                .any(|t| !t.is_lon && t.side == 2 && t.label == "30°N")
        );
        assert!(
            ticks
                .iter()
                .any(|t| !t.is_lon && t.side == 3 && t.label == "45°N")
        );

        // Polar ticks with boundinglat
        let polar_ticks = geo_tick_labels(
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            0.0,
            60.0,
            30.0,
            None,
            None,
            Some(60.0),
            false,
        );
        assert_eq!(polar_ticks.len(), 6);
        assert!(polar_ticks.iter().any(|t| t.label == "0°"));
        assert!(polar_ticks.iter().any(|t| t.label == "60°E"));
        assert!(polar_ticks.iter().any(|t| t.label == "60°W"));
        assert!(polar_ticks.iter().any(|t| t.label == "180°"));
    }

    fn all_42_projections() -> Vec<GeoProjection> {
        let mut v = all_30_projections().to_vec();
        v.extend([
            GeoProjection::RotatedPole {
                pole_lon: -170.0,
                pole_lat: 40.0,
                central_rotated_lon: 0.0,
            },
            GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 },
            GeoProjection::UTM {
                zone: 18,
                southern: false,
            },
            GeoProjection::NearsidePerspective {
                center_lon: -75.0,
                center_lat: 35.0,
                satellite_height: 35_785_831.0,
            },
            GeoProjection::EckertI { center_lon: 0.0 },
            GeoProjection::EckertII { center_lon: 0.0 },
            GeoProjection::EckertIII { center_lon: 0.0 },
            GeoProjection::EckertV { center_lon: 0.0 },
            GeoProjection::EckertVI { center_lon: 0.0 },
            GeoProjection::Cassini {
                center_lon: 10.0,
                center_lat: 20.0,
            },
            GeoProjection::Polyconic {
                center_lon: -96.0,
                center_lat: 39.0,
            },
            GeoProjection::CylindricalEqualArea {
                center_lon: 0.0,
                std_parallel: 30.0,
            },
        ]);
        v
    }

    #[test]
    fn new_12_projections_from_name_aliases() {
        for alias in ["rotpole", "rotatedpole", "rotated_pole", "rotated-pole"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-162.0), Some(39.25)),
                Some(GeoProjection::RotatedPole {
                    pole_lon: -162.0,
                    pole_lat: 39.25,
                    central_rotated_lon: 0.0,
                })
            );
        }
        assert_eq!(
            GeoProjection::from_name("rotpole", None, None),
            Some(GeoProjection::RotatedPole {
                pole_lon: 0.0,
                pole_lat: 90.0,
                central_rotated_lon: 0.0,
            })
        );

        for alias in [
            "igh",
            "goode",
            "goodehomolosine",
            "interruptedgoodehomolosine",
            "interrupted_goode_homolosine",
        ] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(15.0), None),
                Some(GeoProjection::InterruptedGoodeHomolosine { center_lon: 15.0 })
            );
        }

        assert_eq!(
            GeoProjection::from_name("utm", None, None),
            Some(GeoProjection::UTM {
                zone: 31,
                southern: false,
            })
        );
        assert_eq!(
            GeoProjection::from_name("utm", Some(-122.0), Some(-30.0)),
            Some(GeoProjection::UTM {
                zone: 10,
                southern: true,
            })
        );

        for alias in ["nsper", "nearsideperspective", "nearside_perspective"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-75.0), Some(40.0)),
                Some(GeoProjection::NearsidePerspective {
                    center_lon: -75.0,
                    center_lat: 40.0,
                    satellite_height: 35_785_831.0,
                })
            );
        }

        for alias in ["eck1", "eckert1", "eckert_i"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::EckertI { center_lon: 10.0 })
            );
        }
        for alias in ["eck2", "eckert2", "eckert_ii"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::EckertII { center_lon: 10.0 })
            );
        }
        for alias in ["eck3", "eckert3", "eckert_iii"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::EckertIII { center_lon: 10.0 })
            );
        }
        for alias in ["eck5", "eckert5", "eckert_v"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::EckertV { center_lon: 10.0 })
            );
        }
        for alias in ["eck6", "eckert6", "eckert_vi"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::EckertVI { center_lon: 10.0 })
            );
        }
        for alias in ["cass", "cassini"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-2.0), Some(53.0)),
                Some(GeoProjection::Cassini {
                    center_lon: -2.0,
                    center_lat: 53.0,
                })
            );
        }
        for alias in ["poly", "polyconic"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-96.0), Some(39.0)),
                Some(GeoProjection::Polyconic {
                    center_lon: -96.0,
                    center_lat: 39.0,
                })
            );
        }
        for alias in ["cea", "lambertcylindrical", "cylindrical_equal_area"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(5.0), None),
                Some(GeoProjection::CylindricalEqualArea {
                    center_lon: 5.0,
                    std_parallel: 0.0,
                })
            );
        }
        assert_eq!(
            GeoProjection::from_name("behrmann", Some(5.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 5.0,
                std_parallel: 30.0,
            })
        );
        for alias in ["gall", "peters", "gall_peters"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(5.0), None),
                Some(GeoProjection::CylindricalEqualArea {
                    center_lon: 5.0,
                    std_parallel: 45.0,
                })
            );
        }
    }

    #[test]
    fn all_42_projections_boundaries_bounds_graticules_and_metadata() {
        let projs = all_42_projections();
        assert_eq!(projs.len(), 42);
        for proj in projs {
            assert_eq!(proj.bounds(), projection_bounds(proj));
            let b = projection_boundary(proj);
            assert!(b.len() >= 5, "boundary too short for {proj:?}");
            assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
            let (xmin, xmax, ymin, ymax) = proj.bounds();
            assert!(xmin < xmax && ymin < ymax, "invalid bounds for {proj:?}");
            for p in &b {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(
                    p[0] >= xmin - 1e-6
                        && p[0] <= xmax + 1e-6
                        && p[1] >= ymin - 1e-6
                        && p[1] <= ymax + 1e-6,
                    "boundary point out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                );
            }

            let lines = graticule_lines(proj, 30.0, 30.0);
            assert!(!lines.is_empty(), "empty graticules for {proj:?}");
            for line in &lines {
                assert!(line.len() >= 2);
                for p in line {
                    assert!(
                        p[0] >= xmin - 1e-6
                            && p[0] <= xmax + 1e-6
                            && p[1] >= ymin - 1e-6
                            && p[1] <= ymax + 1e-6,
                        "graticule out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                    );
                }
            }
        }

        // Verify is_global() and center_lon()
        assert!(GeoProjection::InterruptedGoodeHomolosine { center_lon: 10.0 }.is_global());
        assert!(GeoProjection::EckertVI { center_lon: 20.0 }.is_global());
        assert!(
            GeoProjection::CylindricalEqualArea {
                center_lon: 0.0,
                std_parallel: 30.0,
            }
            .is_global()
        );
        assert!(
            !GeoProjection::NearsidePerspective {
                center_lon: 0.0,
                center_lat: 0.0,
                satellite_height: 35_785_831.0,
            }
            .is_global()
        );
        assert!(
            !GeoProjection::UTM {
                zone: 18,
                southern: false,
            }
            .is_global()
        );
        assert!(
            (GeoProjection::UTM {
                zone: 18,
                southern: false,
            }
            .center_lon()
                - (-75.0))
                .abs()
                < 1e-12
        );
    }

    #[test]
    fn all_42_projections_forward_inverse_round_trip() {
        for proj in all_42_projections() {
            // Choose test points guaranteed to be visible for each projection
            let test_points: Vec<(f64, f64)> = match proj {
                GeoProjection::NorthPolarStereo { center_lon }
                | GeoProjection::NorthPolarAeqd { center_lon }
                | GeoProjection::NorthPolarLaea { center_lon }
                | GeoProjection::NorthPolarGnomonic { center_lon } => {
                    vec![
                        (center_lon, 60.0),
                        (center_lon + 45.0, 75.0),
                        (center_lon - 90.0, 50.0),
                    ]
                }
                GeoProjection::SouthPolarStereo { center_lon }
                | GeoProjection::SouthPolarAeqd { center_lon }
                | GeoProjection::SouthPolarLaea { center_lon }
                | GeoProjection::SouthPolarGnomonic { center_lon } => {
                    vec![
                        (center_lon, -60.0),
                        (center_lon + 45.0, -75.0),
                        (center_lon - 90.0, -50.0),
                    ]
                }
                GeoProjection::Orthographic {
                    center_lon,
                    center_lat,
                }
                | GeoProjection::Gnomonic {
                    center_lon,
                    center_lat,
                }
                | GeoProjection::Stereographic {
                    center_lon,
                    center_lat,
                }
                | GeoProjection::NearsidePerspective {
                    center_lon,
                    center_lat,
                    ..
                } => vec![
                    (center_lon, center_lat),
                    (
                        normalize_lon_keep_180(center_lon + 15.0),
                        (center_lat + 10.0).clamp(-80.0, 80.0),
                    ),
                    (
                        normalize_lon_keep_180(center_lon - 20.0),
                        (center_lat - 12.0).clamp(-80.0, 80.0),
                    ),
                ],
                GeoProjection::Geostationary { center_lon, .. } => vec![
                    (center_lon, 0.0),
                    (normalize_lon_keep_180(center_lon + 25.0), 20.0),
                    (normalize_lon_keep_180(center_lon - 30.0), -25.0),
                ],
                GeoProjection::UTM { zone, .. } => {
                    let lon0 = utm_central_meridian(zone);
                    vec![(lon0, 0.0), (lon0 + 2.5, 40.5), (lon0 - 2.0, -33.2)]
                }
                GeoProjection::TransverseMercator {
                    center_lon,
                    center_lat,
                } => vec![
                    (center_lon, center_lat),
                    (normalize_lon_keep_180(center_lon + 20.0), 35.0),
                    (normalize_lon_keep_180(center_lon - 15.0), -25.0),
                ],
                _ => vec![
                    (-120.0, 35.0),
                    (-60.0, -20.0),
                    (0.0, 0.0),
                    (25.0, 52.0),
                    (135.0, -30.0),
                    (100.0, 65.0),
                ],
            };

            for (lon, lat) in test_points {
                let [x, y] = proj
                    .project(lon, lat)
                    .unwrap_or_else(|| panic!("project failed for {proj:?} at ({lon}, {lat})"));
                let (rlon, rlat) = proj.inverse(x, y).unwrap_or_else(|| {
                    panic!("inverse failed for {proj:?} at ({x}, {y}) from ({lon}, {lat})")
                });
                let dlon = normalize_lon_keep_180(rlon - lon).abs();
                let dlat = (rlat - lat).abs();
                assert!(
                    dlon < 1e-4 && dlat < 1e-4,
                    "round-trip mismatch for {proj:?}: ({lon}, {lat}) -> ({x}, {y}) -> ({rlon}, {rlat})"
                );
            }
        }
    }

    #[test]
    fn new_12_projections_exact_math_and_clipping() {
        // 1. RotatedPole: pole maps to +90°, identity when pole_lat=90, out-of-bounds inverse -> None
        let rp = GeoProjection::RotatedPole {
            pole_lon: -170.0,
            pole_lat: 40.0,
            central_rotated_lon: 0.0,
        };
        let pole_pt = rp.project(-170.0, 40.0).unwrap();
        assert!((pole_pt[1] - 90.0).abs() < 1e-9);
        assert!(rp.inverse(200.0, 0.0).is_none());
        let rp_id = GeoProjection::RotatedPole {
            pole_lon: 0.0,
            pole_lat: 90.0,
            central_rotated_lon: 0.0,
        };
        assert_eq!(rp_id.project(-45.0, 30.0), Some([-45.0, 30.0]));

        // 2. InterruptedGoodeHomolosine: smooth transition at 40.7367°, 6 lobes, gore gap -> None
        let igh = GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 };
        let below = igh.project(-100.0, 40.73).unwrap();
        let above = igh.project(-100.0, 40.74).unwrap();
        assert!((below[0] - above[0]).abs() < 1e-9);
        assert!((above[1] - below[1]).abs() < 1e-3);
        // Point inside northern ocean gore between N1 (-100°) and N2 (+30°) at x = -40°_rad, lat = 70°
        let gore_x = (-40.0_f64).to_radians();
        let gore_y = 1.25;
        assert!(
            igh.inverse(gore_x, gore_y).is_none(),
            "expected None inside IGH gore"
        );

        // 3. UTM: central meridian, 0.9996 scale, southern false northing, >90° clipping
        let utm_n = GeoProjection::UTM {
            zone: 18,
            southern: false,
        };
        let utm_s = GeoProjection::UTM {
            zone: 18,
            southern: true,
        };
        let p_n = utm_n.project(-75.0, 45.0).unwrap();
        assert!(p_n[0].abs() < 1e-12);
        assert!((p_n[1] - UTM_K0 * FRAC_PI_4).abs() < 1e-12);
        let p_s = utm_s.project(-75.0, 0.0).unwrap();
        assert!((p_s[1] - UTM_K0 * FRAC_PI_2).abs() < 1e-12);
        assert!(utm_n.project(105.0, 0.0).is_none());

        // 4. NearsidePerspective: matches Geostationary at center_lat=0, clips behind horizon
        let nsper = GeoProjection::NearsidePerspective {
            center_lon: -75.0,
            center_lat: 0.0,
            satellite_height: 35_785_831.0,
        };
        let geos = GeoProjection::Geostationary {
            center_lon: -75.0,
            satellite_height: 35_785_831.0,
        };
        let a = nsper.project(-50.0, 25.0).unwrap();
        let b = geos.project(-50.0, 25.0).unwrap();
        assert!((a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12);
        assert!(nsper.project(105.0, 0.0).is_none());
        assert!(nsper.inverse(2.0, 0.0).is_none());

        // 5. Eckert I, II, III, V, VI: origin (0,0), 2:1 aspect ratio, out-of-domain inverse -> None
        for proj in [
            GeoProjection::EckertI { center_lon: 0.0 },
            GeoProjection::EckertII { center_lon: 0.0 },
            GeoProjection::EckertIII { center_lon: 0.0 },
            GeoProjection::EckertV { center_lon: 0.0 },
            GeoProjection::EckertVI { center_lon: 0.0 },
        ] {
            let o = proj.project(0.0, 0.0).unwrap();
            assert!(o[0].abs() < 1e-12 && o[1].abs() < 1e-12);
            let (xmin, xmax, ymin, ymax) = proj.bounds();
            assert!(((xmax - xmin) / (ymax - ymin) - 2.0).abs() < 1e-12);
            assert!(proj.inverse(xmax + 0.1, 0.0).is_none());
            assert!(proj.inverse(0.0, ymax + 0.1).is_none());
        }

        // 6. Cassini: central meridian y = lat - lat0, equator x = dlon
        let cass = GeoProjection::Cassini {
            center_lon: 10.0,
            center_lat: 20.0,
        };
        let c = cass.project(10.0, 20.0).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let n = cass.project(10.0, 50.0).unwrap();
        assert!(n[0].abs() < 1e-12 && (n[1] - 30.0_f64.to_radians()).abs() < 1e-12);

        // 7. Polyconic: equator x = dlon, central meridian y = lat - lat0
        let poly = GeoProjection::Polyconic {
            center_lon: -96.0,
            center_lat: 39.0,
        };
        let c = poly.project(-96.0, 39.0).unwrap();
        assert!(c[0].abs() < 1e-12 && c[1].abs() < 1e-12);
        let eq = poly.project(-66.0, 0.0).unwrap();
        assert!((eq[0] - 30.0_f64.to_radians()).abs() < 1e-12);
        assert!((eq[1] + 39.0_f64.to_radians()).abs() < 1e-12);

        // 8. CylindricalEqualArea: Behrmann (30°), Gall-Peters (45°), Lambert (0°)
        let behr = GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        };
        let k0 = 30.0_f64.to_radians().cos();
        let p = behr.project(60.0, 30.0).unwrap();
        assert!((p[0] - 60.0_f64.to_radians() * k0).abs() < 1e-12);
        assert!((p[1] - 0.5 / k0).abs() < 1e-12);
    }

    #[test]
    fn goode_homolosine_splits_ocean_gore_lobe_transitions_without_streaking() {
        let igh = GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 };

        // Northern parallel at 45°N crosses 1 gore at -40° -> 2 clean segments
        let north_par: Vec<(f64, f64)> =
            (-180..=180).step_by(3).map(|l| (l as f64, 45.0)).collect();
        let north_segs = project_polyline_lonlat(&north_par, igh);
        assert_eq!(north_segs.len(), 2, "expected 2 northern lobe segments");

        // Southern parallel at 45°S crosses 3 gores at -100°, -20°, +80° -> 4 clean segments
        let south_par: Vec<(f64, f64)> =
            (-180..=180).step_by(3).map(|l| (l as f64, -45.0)).collect();
        let south_segs = project_polyline_lonlat(&south_par, igh);
        assert_eq!(south_segs.len(), 4, "expected 4 southern lobe segments");

        // Equator is continuous across all lobes -> 1 segment
        let eq: Vec<(f64, f64)> = (-180..=180).step_by(3).map(|l| (l as f64, 0.0)).collect();
        let eq_segs = project_polyline_lonlat(&eq, igh);
        assert_eq!(eq_segs.len(), 1, "equator should remain continuous");

        // Meridian crossing the equator at lon=100° remains 1 continuous segment
        let mer: Vec<(f64, f64)> = (-84..=84).step_by(3).map(|b| (100.0, b as f64)).collect();
        let mer_segs = project_polyline_lonlat(&mer, igh);
        assert_eq!(mer_segs.len(), 1, "meridian should cross equator cleanly");
    }

    fn all_51_projections() -> Vec<GeoProjection> {
        let mut v = all_42_projections();
        v.extend([
            GeoProjection::Healpix { center_lon: 0.0 },
            GeoProjection::Spilhaus,
            GeoProjection::ObliqueMercator {
                center_lon: 10.0,
                center_lat: 45.0,
                azimuth_deg: 45.0,
            },
            GeoProjection::NaturalEarth { center_lon: 0.0 },
            GeoProjection::NaturalEarthII { center_lon: 0.0 },
            GeoProjection::WagnerIV { center_lon: 0.0 },
            GeoProjection::WagnerVII { center_lon: 0.0 },
            GeoProjection::Bonne {
                center_lon: 0.0,
                std_parallel: 40.0,
            },
            GeoProjection::TwoPointEquidistant {
                lon1: -60.0,
                lat1: 30.0,
                lon2: 60.0,
                lat2: 30.0,
            },
        ]);
        v
    }

    #[test]
    fn new_9_projections_and_presets_aliases_and_names() {
        assert_eq!(GeoProjection::builtin_names().len(), 51);
        for &name in GeoProjection::builtin_names() {
            let proj = GeoProjection::from_name(name, None, None)
                .unwrap_or_else(|| panic!("builtin name {name} failed to parse"));
            assert_eq!(proj.canonical_name(), name);
            assert_eq!(proj.name(), name);
        }

        // HEALPix
        for alias in ["healpix", "hpx"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(15.0), None),
                Some(GeoProjection::Healpix { center_lon: 15.0 })
            );
        }
        // Spilhaus
        assert_eq!(
            GeoProjection::from_name("spilhaus", None, None),
            Some(GeoProjection::Spilhaus)
        );
        // Oblique Mercator
        for alias in ["oblique_mercator", "omerc", "oblique-mercator"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), Some(45.0)),
                Some(GeoProjection::ObliqueMercator {
                    center_lon: 10.0,
                    center_lat: 45.0,
                    azimuth_deg: 45.0,
                })
            );
        }
        // Natural Earth & Natural Earth II
        for alias in ["natural_earth", "ne1", "natearth"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-20.0), None),
                Some(GeoProjection::NaturalEarth { center_lon: -20.0 })
            );
        }
        for alias in ["natural_earth2", "ne2", "natural_earth_ii", "natearth2"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(30.0), None),
                Some(GeoProjection::NaturalEarthII { center_lon: 30.0 })
            );
        }
        // Wagner IV & VII
        for alias in ["wagner4", "wag4", "wagner_iv"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(12.0), None),
                Some(GeoProjection::WagnerIV { center_lon: 12.0 })
            );
        }
        for alias in ["wagner7", "wag7", "wagner_vii"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(-12.0), None),
                Some(GeoProjection::WagnerVII { center_lon: -12.0 })
            );
        }
        // Bonne
        assert_eq!(
            GeoProjection::from_name("bonne", Some(5.0), None),
            Some(GeoProjection::Bonne {
                center_lon: 5.0,
                std_parallel: 40.0,
            })
        );
        assert_eq!(
            GeoProjection::from_name("bonne", Some(5.0), Some(45.0)),
            Some(GeoProjection::Bonne {
                center_lon: 5.0,
                std_parallel: 45.0,
            })
        );
        // Two-Point Equidistant
        for alias in ["tpeqd", "two_point_equidistant", "two-point-equidistant"] {
            assert_eq!(
                GeoProjection::from_name(alias, None, None),
                Some(GeoProjection::TwoPointEquidistant {
                    lon1: -60.0,
                    lat1: 30.0,
                    lon2: 60.0,
                    lat2: 30.0,
                })
            );
        }
        // Presets
        for alias in ["gall_peters", "peters", "gall-peters"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(0.0), None),
                Some(GeoProjection::CylindricalEqualArea {
                    center_lon: 0.0,
                    std_parallel: 45.0,
                })
            );
        }
        assert_eq!(
            GeoProjection::from_name("behrmann", Some(0.0), None),
            Some(GeoProjection::CylindricalEqualArea {
                center_lon: 0.0,
                std_parallel: 30.0,
            })
        );
        for alias in ["lambert_cylindrical", "cea"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(0.0), None),
                Some(GeoProjection::CylindricalEqualArea {
                    center_lon: 0.0,
                    std_parallel: 0.0,
                })
            );
        }
        for alias in ["hobo_dyer", "hobo-dyer", "hobodyer"] {
            assert_eq!(
                GeoProjection::from_name(alias, Some(10.0), None),
                Some(GeoProjection::CylindricalEqualArea {
                    center_lon: 10.0,
                    std_parallel: 37.5,
                })
            );
        }
        for alias in ["europp", "euro_pp", "euro-pp"] {
            assert_eq!(
                GeoProjection::from_name(alias, None, None),
                Some(GeoProjection::UTM {
                    zone: 32,
                    southern: false,
                })
            );
        }
        for alias in ["osgb", "osgb36", "british_national_grid", "bng"] {
            assert_eq!(
                GeoProjection::from_name(alias, None, None),
                Some(GeoProjection::TransverseMercator {
                    center_lon: -2.0,
                    center_lat: 49.0,
                })
            );
        }
    }

    #[test]
    fn all_51_projections_bounds_boundaries_graticules_and_roundtrip() {
        let projs = all_51_projections();
        assert_eq!(projs.len(), 51);
        for proj in &projs[42..] {
            let proj = *proj;
            assert_eq!(proj.bounds(), projection_bounds(proj));
            let b = projection_boundary(proj);
            assert!(b.len() >= 5, "boundary too short for {proj:?}");
            assert_eq!(b.first(), b.last(), "boundary not closed for {proj:?}");
            let (xmin, xmax, ymin, ymax) = proj.bounds();
            assert!(xmin < xmax && ymin < ymax, "invalid bounds for {proj:?}");
            for p in &b {
                assert!(p[0].is_finite() && p[1].is_finite());
                assert!(
                    p[0] >= xmin - 1e-6
                        && p[0] <= xmax + 1e-6
                        && p[1] >= ymin - 1e-6
                        && p[1] <= ymax + 1e-6,
                    "boundary point out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                );
            }

            let lines = graticule_lines(proj, 30.0, 30.0);
            assert!(!lines.is_empty(), "empty graticules for {proj:?}");
            for line in &lines {
                assert!(line.len() >= 2);
                for p in line {
                    assert!(
                        p[0] >= xmin - 1e-6
                            && p[0] <= xmax + 1e-6
                            && p[1] >= ymin - 1e-6
                            && p[1] <= ymax + 1e-6,
                        "graticule out of bounds for {proj:?}: {p:?} vs ({xmin}, {xmax}, {ymin}, {ymax})"
                    );
                }
            }

            // Roundtrip via project_lonlat and unproject_xy
            let pts: &[(f64, f64)] = match proj {
                GeoProjection::ObliqueMercator {
                    center_lon,
                    center_lat,
                    ..
                } => &[
                    (center_lon, center_lat),
                    (center_lon + 15.0, center_lat + 10.0),
                    (center_lon - 20.0, center_lat - 12.0),
                ],
                _ => &[
                    (-120.0, 35.0),
                    (-60.0, -20.0),
                    (0.0, 0.0),
                    (25.0, 52.0),
                    (135.0, -30.0),
                    (100.0, 65.0),
                ],
            };
            for &(lon, lat) in pts {
                let [x, y] = project_lonlat(lon, lat, proj)
                    .unwrap_or_else(|| panic!("project failed for {proj:?} at ({lon}, {lat})"));
                let (rlon, rlat) = unproject_xy(x, y, proj).unwrap_or_else(|| {
                    panic!("unproject_xy failed for {proj:?} at ({x}, {y}) from ({lon}, {lat})")
                });
                let dlon = normalize_lon_keep_180(rlon - lon).abs();
                let dlat = (rlat - lat).abs();
                assert!(
                    dlon < 1e-6 && dlat < 1e-6,
                    "roundtrip mismatch for {proj:?}: ({lon}, {lat}) -> ({x}, {y}) -> ({rlon}, {rlat})"
                );
            }

            // Non-finite inputs return None gracefully
            assert!(project_lonlat(f64::NAN, 0.0, proj).is_none());
            assert!(project_lonlat(0.0, f64::INFINITY, proj).is_none());
            assert!(unproject_xy(f64::NAN, 0.0, proj).is_none());
            assert!(unproject_xy(0.0, f64::NEG_INFINITY, proj).is_none());
        }

        // Verify shifted center_lon roundtrip on pseudocylindrical variants
        for proj in [
            GeoProjection::NaturalEarth { center_lon: 30.0 },
            GeoProjection::NaturalEarthII { center_lon: -45.0 },
            GeoProjection::WagnerIV { center_lon: 120.0 },
            GeoProjection::WagnerVII { center_lon: -150.0 },
            GeoProjection::Healpix { center_lon: 60.0 },
            GeoProjection::Bonne {
                center_lon: -20.0,
                std_parallel: 40.0,
            },
        ] {
            let clon = proj.center_lon();
            let [x, y] = project_lonlat(clon, 0.0, proj).unwrap();
            assert!(
                x.abs() < 1e-12,
                "center_lon did not map to x=0 for {proj:?}"
            );
            let (rlon, rlat) = unproject_xy(x, y, proj).unwrap();
            assert!(normalize_lon_keep_180(rlon - clon).abs() < 1e-9);
            assert!(rlat.abs() < 1e-9);
        }

        // HEALPix splits high-latitude parallel cleanly into 4 polar lobes
        let hpx = GeoProjection::Healpix { center_lon: 0.0 };
        let par60: Vec<(f64, f64)> = (-180..=180).step_by(3).map(|l| (l as f64, 60.0)).collect();
        let segs = project_polyline_lonlat(&par60, hpx);
        assert_eq!(
            segs.len(),
            4,
            "HEALPix 60N parallel should split into 4 polar lobes"
        );

        // Spilhaus graticules split cleanly across the oblique antimeridian with no wrap chords
        let spil_grat = graticule_lines(GeoProjection::Spilhaus, 15.0, 15.0);
        assert!(!spil_grat.is_empty());
        for seg in &spil_grat {
            for w in seg.windows(2) {
                let dx = (w[1][0] - w[0][0]).abs();
                let dy = (w[1][1] - w[0][1]).abs();
                assert!(
                    dx < 0.4 && dy < 0.4,
                    "Spilhaus graticule seam chord detected: {:?} -> {:?}",
                    w[0],
                    w[1]
                );
            }
        }
    }

    #[test]
    fn new_9_projections_serde_defaults() {
        let omerc: GeoProjection = serde_json::from_str(r#"{"ObliqueMercator":{}}"#).unwrap();
        assert_eq!(
            omerc,
            GeoProjection::ObliqueMercator {
                center_lon: 0.0,
                center_lat: 0.0,
                azimuth_deg: 45.0,
            }
        );
        let bonne: GeoProjection = serde_json::from_str(r#"{"Bonne":{}}"#).unwrap();
        assert_eq!(
            bonne,
            GeoProjection::Bonne {
                center_lon: 0.0,
                std_parallel: 40.0,
            }
        );
        let tpeqd: GeoProjection = serde_json::from_str(r#"{"TwoPointEquidistant":{}}"#).unwrap();
        assert_eq!(
            tpeqd,
            GeoProjection::TwoPointEquidistant {
                lon1: -60.0,
                lat1: 30.0,
                lon2: 60.0,
                lat2: 30.0,
            }
        );
        let hpx: GeoProjection = serde_json::from_str(r#"{"Healpix":{}}"#).unwrap();
        assert_eq!(hpx, GeoProjection::Healpix { center_lon: 0.0 });
        let spil: GeoProjection = serde_json::from_str(r#""Spilhaus""#).unwrap();
        assert_eq!(spil, GeoProjection::Spilhaus);
    }
}
