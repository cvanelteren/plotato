use super::methods::{parse_ascii_u32, parse_finite_f64};
use super::*;

pub(super) fn parse_proj4_crs(proj_str: &str) -> Option<InputCrs> {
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
