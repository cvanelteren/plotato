use super::super::*;
use super::core::*;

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
/// that do not carry their own `center_lon`, splitting cleanly at `effective_center_lon ± 180°`
/// cut meridians (with exact boundary intersections) as well as invisible points or seam jumps.
pub fn project_polyline_lonlat_shifted(
    pts: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
    if matches!(proj, GeoProjection::Spilhaus) {
        return crate::extra_proj::spilhaus::project_polyline(pts);
    }
    let prep = PreparedProjection::new(proj, center_lon);
    let bounds = projection_bounds(proj);
    project_polyline_prepared(pts, &prep, center_lon, bounds)
}

/// Projects a `(lon_deg, lat_deg)` polyline using precomputed [`PreparedProjection`] and
/// `bounds = projection_bounds(proj)`, avoiding per-polyline constant recomputation.
pub fn project_polyline_prepared(
    pts: &[(f64, f64)],
    prep: &PreparedProjection,
    center_lon: f64,
    bounds: (f64, f64, f64, f64),
) -> Vec<Vec<[f64; 2]>> {
    let proj = prep.projection();
    if matches!(proj, GeoProjection::Spilhaus) {
        return crate::extra_proj::spilhaus::project_polyline(pts);
    }

    if crate::clip::projection_has_meridian_cut(proj) {
        let eff_clon = proj.effective_center_lon(center_lon);
        let split_pieces = crate::clip::split_polyline_antimeridian(pts, eff_clon);
        let mut out = Vec::with_capacity(split_pieces.len());
        for piece in &split_pieces {
            out.extend(project_polyline_prepared_raw(piece, prep, bounds));
        }
        return out;
    }

    project_polyline_prepared_raw(pts, prep, bounds)
}

fn project_polyline_prepared_raw(
    pts: &[(f64, f64)],
    prep: &PreparedProjection,
    bounds: (f64, f64, f64, f64),
) -> Vec<Vec<[f64; 2]>> {
    let proj = prep.projection();
    let (xmin, xmax, ymin, ymax) = bounds;
    let jump_threshold_x = 0.45 * (xmax - xmin);
    let jump_threshold_y = 0.45 * (ymax - ymin);

    let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut current: Vec<[f64; 2]> = Vec::with_capacity(pts.len().min(64));
    let mut prev_goode: Option<(bool, f64, f64)> = None;
    let mut prev_healpix: Option<(bool, isize)> = None;

    for &(lon, lat) in pts {
        match prep.project(lon, lat) {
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
