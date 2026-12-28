use super::boundary::*;
use super::polylines::{effective_geo_ranges, resolve_grid_values};
use super::*;

/// Computes exact meridian and parallel boundary-intersection tick labels with outward unit
/// normals, tangent angles, and cardinal priorities for any of the 51 native projections.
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
    geo_tick_labels_with_options(
        proj,
        center_lon,
        lon_step,
        lat_step,
        None,
        None,
        lonlim,
        latlim,
        boundinglat,
        true,
        dms,
    )
}

/// Full-featured boundary-intersection graticule label computation supporting explicit meridian /
/// parallel lists (`lon_lines`, `lat_lines`), rectangular vs curved frames (`round_boundary`),
/// regional extents (`lonlim`, `latlim`, `boundinglat`), and DMS formatting.
#[allow(clippy::too_many_arguments)]
pub fn geo_tick_labels_with_options(
    proj: GeoProjection,
    center_lon: f64,
    lon_step: f64,
    lat_step: f64,
    lon_lines: Option<&[f64]>,
    lat_lines: Option<&[f64]>,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round_boundary: bool,
    dms: bool,
) -> Vec<GeoTickLabel> {
    let mut ticks = Vec::new();
    let ((lon_min, lon_max), (lat_min, lat_max)) =
        effective_geo_ranges(proj, center_lon, lonlim, latlim, boundinglat);
    if lat_min > lat_max {
        return ticks;
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let bounds = projection_extent_bounds(proj, center_lon, lonlim, latlim, boundinglat);
    let (xmin, xmax, ymin, ymax) = bounds;
    let diag = (xmax - xmin).abs().hypot((ymax - ymin).abs()).max(1e-6);
    let eps_x = 1e-4 * (xmax - xmin).abs().max(1.0);
    let eps_y = 1e-4 * (ymax - ymin).abs().max(1.0);
    let in_bounds = |p: [f64; 2]| {
        p[0].is_finite()
            && p[1].is_finite()
            && p[0] >= xmin - eps_x
            && p[0] <= xmax + eps_x
            && p[1] >= ymin - eps_y
            && p[1] <= ymax + eps_y
    };

    let lon_values = resolve_grid_values(lon_lines, lon_step, lon_min, lon_max);
    let lat_values = resolve_grid_values(lat_lines, lat_step, lat_min, lat_max);

    // Mode 1: Full Polar Circular Rim (round_boundary == true, no regional lonlim/latlim)
    if proj.is_polar() && lonlim.is_none() && latlim.is_none() && round_boundary {
        let rim_lat = match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => lat_min,
            _ => lat_max,
        };
        let r_rim = polar_radius_at_lat(proj, rim_lat).unwrap_or(xmax.abs().max(1e-6));
        let has_pos_180 = lon_values
            .iter()
            .any(|&v| (normalize_lon_keep_180(v) - 180.0).abs() < 1e-6);
        for &lon in &lon_values {
            if has_pos_180 && (normalize_lon_keep_180(lon) + 180.0).abs() < 1e-6 {
                // Avoid duplicate -180 and +180 on the closed polar circle.
                continue;
            }
            if let Some(p) = project_lonlat_shifted(lon, rim_lat, proj, center_lon) {
                let r = p[0].hypot(p[1]).max(1e-12);
                let exact_p = [p[0] * (r_rim / r), p[1] * (r_rim / r)];
                let normal = [exact_p[0] / r_rim, exact_p[1] / r_rim];
                let tangent = [-normal[1], normal[0]];
                let side = if normal[1].abs() >= normal[0].abs() {
                    if normal[1] >= 0.0 { 1 } else { 0 }
                } else if normal[0] >= 0.0 {
                    3
                } else {
                    2
                };
                ticks.push(make_tick_label(
                    exact_p, lon, true, side, dms, normal, tangent, false,
                ));
            }
        }
        return ticks;
    }

    // Mode 2: Rectangular Frame (!round_boundary OR inherently rectangular projection)
    if !round_boundary || is_inherently_rectangular(proj) {
        if is_strictly_rectilinear(proj) {
            for &lon in &lon_values {
                if let Some(p_bot) = project_lonlat_shifted(lon, lat_min, proj, center_lon)
                    && in_bounds(p_bot)
                {
                    let (n, t) = rect_side_normal_and_tangent(0);
                    ticks.push(make_tick_label(
                        [p_bot[0], ymin],
                        lon,
                        true,
                        0,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
                if let Some(p_top) = project_lonlat_shifted(lon, lat_max, proj, center_lon)
                    && in_bounds(p_top)
                {
                    let (n, t) = rect_side_normal_and_tangent(1);
                    ticks.push(make_tick_label(
                        [p_top[0], ymax],
                        lon,
                        true,
                        1,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
            }
            for &lat in &lat_values {
                if lat.abs() >= 90.0 - 1e-6 {
                    continue;
                }
                if matches!(proj, GeoProjection::Mercator) && lat.abs() > 85.0 + 1e-6 {
                    continue;
                }
                if let Some(p_left) = project_lonlat_shifted(lon_min, lat, proj, center_lon)
                    && in_bounds(p_left)
                {
                    let (n, t) = rect_side_normal_and_tangent(2);
                    ticks.push(make_tick_label(
                        [xmin, p_left[1]],
                        lat,
                        false,
                        2,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
                if let Some(p_right) = project_lonlat_shifted(lon_max, lat, proj, center_lon)
                    && in_bounds(p_right)
                {
                    let (n, t) = rect_side_normal_and_tangent(3);
                    ticks.push(make_tick_label(
                        [xmax, p_right[1]],
                        lat,
                        false,
                        3,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
            }
            return ticks;
        }

        // Non-rectilinear projection clipped to a rectangular frame: bisect exact crossings
        let (scan_lon0, scan_lon1) = if lonlim.is_none() {
            (eff_clon - 180.0, eff_clon + 180.0)
        } else {
            // Pad slightly so curves exiting side edges of the bounding box are caught cleanly
            let pad = ((lon_max - lon_min) * 0.25).min(45.0);
            (
                (lon_min - pad).max(eff_clon - 180.0),
                (lon_max + pad).min(eff_clon + 180.0),
            )
        };
        let (scan_lat0, scan_lat1) = if latlim.is_none() {
            (lat_min, lat_max)
        } else {
            let (dmin, dmax) = default_lat_range(proj);
            let pad = ((lat_max - lat_min) * 0.25).min(20.0);
            ((lat_min - pad).max(dmin), (lat_max + pad).min(dmax))
        };
        let rect_lons = resolve_grid_values(lon_lines, lon_step, scan_lon0, scan_lon1);
        let rect_lats = resolve_grid_values(lat_lines, lat_step, scan_lat0, scan_lat1);
        let has_pos_180 = rect_lons
            .iter()
            .any(|&v| (normalize_lon_keep_180(v) - 180.0).abs() < 1e-6);

        for &lon in &rect_lons {
            if proj.is_polar()
                && lonlim.is_none()
                && has_pos_180
                && (normalize_lon_keep_180(lon) + 180.0).abs() < 1e-6
            {
                continue;
            }
            let hits = find_rect_boundary_intersections(
                |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                scan_lat0,
                scan_lat1,
                bounds,
                160,
            );
            for (p, side) in hits {
                let (n, t) = rect_side_normal_and_tangent(side);
                ticks.push(make_tick_label(p, lon, true, side, dms, n, t, false));
            }
        }
        for &lat in &rect_lats {
            if lat.abs() >= 90.0 - 1e-6 {
                continue;
            }
            let hits = find_rect_boundary_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                scan_lon0,
                scan_lon1,
                bounds,
                180,
            );
            for (p, side) in hits {
                let (n, t) = rect_side_normal_and_tangent(side);
                ticks.push(make_tick_label(p, lat, false, side, dms, n, t, false));
            }
        }
        return ticks;
    }

    // Mode 3: Global Circular Limb Projections (Orthographic, Geostationary, NearsidePerspective, etc.)
    if is_circular_limb_projection(proj) && lonlim.is_none() && latlim.is_none() {
        let radius = xmax.abs().max(1e-6);
        let is_equatorial_ortho = matches!(
            proj,
            GeoProjection::Orthographic { center_lat, .. }
                | GeoProjection::NearsidePerspective { center_lat, .. }
                | GeoProjection::Stereographic { center_lat, .. }
                | GeoProjection::Gnomonic { center_lat, .. }
                if center_lat.abs() < 1e-3
        ) || matches!(proj, GeoProjection::Geostationary { .. });

        let has_pos_180 = lon_values
            .iter()
            .any(|&v| (normalize_lon_keep_180(v) - 180.0).abs() < 1e-6);

        for &lon in &lon_values {
            if has_pos_180 && (normalize_lon_keep_180(lon) + 180.0).abs() < 1e-6 {
                continue;
            }
            if is_equatorial_ortho {
                // All visible meridians converge at the North & South poles (0, +/-R);
                // place meridian labels cleanly along the equator for readability.
                if let Some(p) = project_lonlat_shifted(lon, 0.0, proj, center_lon)
                    && p[0].hypot(p[1]) <= radius * 0.985
                {
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        0,
                        dms,
                        [0.0, -1.0],
                        [1.0, 0.0],
                        true,
                    ));
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        1,
                        dms,
                        [0.0, 1.0],
                        [1.0, 0.0],
                        true,
                    ));
                }
                continue;
            }

            let hits = find_circular_limb_intersections(
                |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                -90.0,
                90.0,
                radius,
                240,
            );
            for p in hits {
                let normal = [p[0] / radius, p[1] / radius];
                let tangent = [-normal[1], normal[0]];
                let side = if normal[1] <= 0.05 { 0 } else { 1 };
                ticks.push(make_tick_label(
                    p, lon, true, side, dms, normal, tangent, false,
                ));
            }
        }

        for &lat in &lat_values {
            if lat.abs() >= 90.0 - 1e-6 {
                continue;
            }
            let hits = find_circular_limb_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                eff_clon - 180.0,
                eff_clon + 180.0,
                radius,
                360,
            );
            for p in hits {
                let normal = [p[0] / radius, p[1] / radius];
                let tangent = [-normal[1], normal[0]];
                let side = if normal[0] <= 0.0 { 2 } else { 3 };
                ticks.push(make_tick_label(
                    p, lat, false, side, dms, normal, tangent, false,
                ));
            }
        }

        return ticks;
    }

    // Mode 4: Curved Pseudocylindrical, Conic, and Regional Curved Wedges (round_boundary == true)
    let measure_parallel_edge_span = |lat_edge: f64| -> f64 {
        let mut pts = Vec::with_capacity(7);
        for i in 0..=6 {
            let lon = lon_min + (lon_max - lon_min) * (i as f64) / 6.0;
            if let Some(p) = project_lonlat_shifted(lon, lat_edge, proj, center_lon) {
                pts.push(p);
            }
        }
        let mut max_d = 0.0_f64;
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                max_d = max_d.max((pts[i][0] - pts[j][0]).hypot(pts[i][1] - pts[j][1]));
            }
        }
        max_d
    };

    let bottom_collapsed = measure_parallel_edge_span(lat_min) < 1e-4 * diag;
    let top_collapsed = measure_parallel_edge_span(lat_max) < 1e-4 * diag;
    let global_poles_collapse =
        bottom_collapsed && top_collapsed && lonlim.is_none() && latlim.is_none();
    let d_lon = ((lon_max - lon_min) * 1e-3).clamp(1e-4, 0.25);
    let d_lat = ((lat_max - lat_min) * 1e-3).clamp(1e-4, 0.25);
    let d_in_lon = ((lon_max - lon_min) * 0.02).clamp(1e-3, 1.5);
    let d_in_lat = ((lat_max - lat_min) * 0.02).clamp(1e-3, 1.5);

    // Meridian ticks (bottom = 0, top = 1)
    for &lon in &lon_values {
        if global_poles_collapse {
            if let Some(p) = project_lonlat_shifted(lon, 0.0, proj, center_lon)
                && in_bounds(p)
            {
                ticks.push(make_tick_label(
                    p,
                    lon,
                    true,
                    0,
                    dms,
                    [0.0, -1.0],
                    [1.0, 0.0],
                    true,
                ));
                ticks.push(make_tick_label(
                    p,
                    lon,
                    true,
                    1,
                    dms,
                    [0.0, 1.0],
                    [1.0, 0.0],
                    true,
                ));
            }
            continue;
        }

        if !bottom_collapsed {
            if let Some(p) = project_lonlat_shifted(lon, lat_min, proj, center_lon)
                && in_bounds(p)
            {
                let la = (lon - d_lon).max(lon_min);
                let lb = (lon + d_lon).min(lon_max);
                let pa = project_lonlat_shifted(la, lat_min, proj, center_lon);
                let pb = project_lonlat_shifted(lb, lat_min, proj, center_lon);
                let pin = project_lonlat_shifted(
                    lon,
                    (lat_min + d_in_lat).min(lat_max),
                    proj,
                    center_lon,
                );
                let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [0.0, -1.0]);
                ticks.push(make_tick_label(p, lon, true, 0, dms, n, t, false));
            } else if is_circular_limb_projection(proj) {
                let radius = projection_bounds(proj).1.abs().max(1e-6);
                let hits = find_circular_limb_intersections(
                    |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                    lat_min,
                    lat_max,
                    radius,
                    120,
                );
                if let Some(&p) = hits.iter().min_by(|a, b| a[1].total_cmp(&b[1]))
                    && in_bounds(p)
                {
                    let n = normalize_vec2([p[0], p[1]], [0.0, -1.0]);
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        0,
                        dms,
                        n,
                        [-n[1], n[0]],
                        false,
                    ));
                }
            }
        }

        if !top_collapsed {
            if let Some(p) = project_lonlat_shifted(lon, lat_max, proj, center_lon)
                && in_bounds(p)
            {
                let la = (lon - d_lon).max(lon_min);
                let lb = (lon + d_lon).min(lon_max);
                let pa = project_lonlat_shifted(la, lat_max, proj, center_lon);
                let pb = project_lonlat_shifted(lb, lat_max, proj, center_lon);
                let pin = project_lonlat_shifted(
                    lon,
                    (lat_max - d_in_lat).max(lat_min),
                    proj,
                    center_lon,
                );
                let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [0.0, 1.0]);
                ticks.push(make_tick_label(p, lon, true, 1, dms, n, t, false));
            } else if is_circular_limb_projection(proj) {
                let radius = projection_bounds(proj).1.abs().max(1e-6);
                let hits = find_circular_limb_intersections(
                    |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                    lat_min,
                    lat_max,
                    radius,
                    120,
                );
                if let Some(&p) = hits.iter().max_by(|a, b| a[1].total_cmp(&b[1]))
                    && in_bounds(p)
                {
                    let n = normalize_vec2([p[0], p[1]], [0.0, 1.0]);
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        1,
                        dms,
                        n,
                        [-n[1], n[0]],
                        false,
                    ));
                }
            }
        }
    }

    // Parallel ticks (left = 2, right = 3)
    for &lat in &lat_values {
        if lat.abs() >= 90.0 - 1e-6 {
            continue;
        }
        if matches!(proj, GeoProjection::Mercator) && lat.abs() > 85.0 + 1e-6 {
            continue;
        }

        // Left curved boundary (lon = lon_min)
        if let Some(p) = project_lonlat_shifted(lon_min, lat, proj, center_lon)
            && in_bounds(p)
        {
            let fa = (lat - d_lat).max(lat_min);
            let fb = (lat + d_lat).min(lat_max);
            let pa = project_lonlat_shifted(lon_min, fa, proj, center_lon);
            let pb = project_lonlat_shifted(lon_min, fb, proj, center_lon);
            let pin =
                project_lonlat_shifted((lon_min + d_in_lon).min(lon_max), lat, proj, center_lon);
            let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [-1.0, 0.0]);
            ticks.push(make_tick_label(p, lat, false, 2, dms, n, t, false));
        } else if is_circular_limb_projection(proj) {
            let radius = projection_bounds(proj).1.abs().max(1e-6);
            let hits = find_circular_limb_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                lon_min,
                lon_max,
                radius,
                180,
            );
            if let Some(&p) = hits.iter().min_by(|a, b| a[0].total_cmp(&b[0]))
                && in_bounds(p)
            {
                let n = normalize_vec2([p[0], p[1]], [-1.0, 0.0]);
                ticks.push(make_tick_label(
                    p,
                    lat,
                    false,
                    2,
                    dms,
                    n,
                    [-n[1], n[0]],
                    false,
                ));
            }
        }

        // Right curved boundary (lon = lon_max)
        if let Some(p) = project_lonlat_shifted(lon_max, lat, proj, center_lon)
            && in_bounds(p)
        {
            let fa = (lat - d_lat).max(lat_min);
            let fb = (lat + d_lat).min(lat_max);
            let pa = project_lonlat_shifted(lon_max, fa, proj, center_lon);
            let pb = project_lonlat_shifted(lon_max, fb, proj, center_lon);
            let pin =
                project_lonlat_shifted((lon_max - d_in_lon).max(lon_min), lat, proj, center_lon);
            let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [1.0, 0.0]);
            ticks.push(make_tick_label(p, lat, false, 3, dms, n, t, false));
        } else if is_circular_limb_projection(proj) {
            let radius = projection_bounds(proj).1.abs().max(1e-6);
            let hits = find_circular_limb_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                lon_min,
                lon_max,
                radius,
                180,
            );
            if let Some(&p) = hits.iter().max_by(|a, b| a[0].total_cmp(&b[0]))
                && in_bounds(p)
            {
                let n = normalize_vec2([p[0], p[1]], [1.0, 0.0]);
                ticks.push(make_tick_label(
                    p,
                    lat,
                    false,
                    3,
                    dms,
                    n,
                    [-n[1], n[0]],
                    false,
                ));
            }
        }
    }

    ticks
}
