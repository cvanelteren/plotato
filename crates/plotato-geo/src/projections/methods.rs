use super::*;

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
