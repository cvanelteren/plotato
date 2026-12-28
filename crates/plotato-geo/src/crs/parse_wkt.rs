use super::methods::{parse_ascii_u32, parse_finite_f64, parse_utm_from_title};
use super::*;

/// Extract the top-level WKT keyword (e.g. `PROJCS`, `PROJCRS`, `GEOGCS`, `GEOGCRS`) and inner body.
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

pub(super) fn parse_wkt_crs(wkt: &str) -> Option<InputCrs> {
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
