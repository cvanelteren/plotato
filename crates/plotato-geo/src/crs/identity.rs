use super::*;

impl InputCrs {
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
}
