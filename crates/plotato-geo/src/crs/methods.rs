use super::parse_cf::parse_cf_grid_mapping;
use super::parse_proj4::parse_proj4_crs;
use super::parse_wkt::parse_wkt_crs;
use super::*;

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
}

pub(super) fn parse_finite_f64(s: &str) -> Option<f64> {
    let v: f64 = s.trim().parse().ok()?;
    v.is_finite().then_some(v)
}

pub(super) fn parse_ascii_u32(s: &str) -> Option<u32> {
    let t = s.trim();
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse::<u32>().ok()
}

pub(super) fn parse_epsg_authority_str(low: &str) -> Option<u32> {
    let rest = low.strip_prefix("epsg")?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix(':')?;
    parse_ascii_u32(rest)
}

pub(super) fn parse_short_utm_str(low: &str) -> Option<InputCrs> {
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

pub(super) fn parse_utm_from_title(title_low: &str) -> Option<InputCrs> {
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
