use super::methods::parse_finite_f64;
use super::*;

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

pub(super) fn parse_cf_grid_mapping(mapping: &serde_json::Value) -> Option<InputCrs> {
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
