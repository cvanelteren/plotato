use super::*;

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

pub(super) fn circle_boundary(radius: f64) -> Vec<[f64; 2]> {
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

pub(super) fn rect_boundary(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Vec<[f64; 2]> {
    vec![
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ]
}

pub(super) fn trace_lonlat_box_boundary(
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

pub(super) fn default_lat_range(proj: GeoProjection) -> (f64, f64) {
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

pub(super) fn polar_radius_at_lat(proj: GeoProjection, boundinglat: f64) -> Option<f64> {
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

pub(super) fn goode_boundary() -> Vec<[f64; 2]> {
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

    if crate::clip::projection_has_meridian_cut(proj) {
        let eff_clon = proj.effective_center_lon(center_lon);
        let split_pieces = crate::clip::split_polyline_antimeridian(pts, eff_clon);
        let mut out = Vec::with_capacity(split_pieces.len());
        for piece in &split_pieces {
            out.extend(project_polyline_lonlat_shifted_raw(piece, proj, center_lon));
        }
        return out;
    }

    project_polyline_lonlat_shifted_raw(pts, proj, center_lon)
}

fn project_polyline_lonlat_shifted_raw(
    pts: &[(f64, f64)],
    proj: GeoProjection,
    center_lon: f64,
) -> Vec<Vec<[f64; 2]>> {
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
