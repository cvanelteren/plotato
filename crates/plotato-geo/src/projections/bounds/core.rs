use super::super::*;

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

pub(in super::super) fn circle_boundary(radius: f64) -> Vec<[f64; 2]> {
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

pub(in super::super) fn rect_boundary(xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Vec<[f64; 2]> {
    vec![
        [xmin, ymin],
        [xmax, ymin],
        [xmax, ymax],
        [xmin, ymax],
        [xmin, ymin],
    ]
}

pub(in super::super) fn trace_lonlat_box_boundary(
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
        if let Some(p) = project_lonlat_shifted(lon, lat, proj, center_lon)
            && pts.last().is_none_or(|last: &[f64; 2]| {
                (last[0] - p[0]).abs() > 1e-12 || (last[1] - p[1]).abs() > 1e-12
            })
        {
            pts.push(p);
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

pub(in super::super) fn default_lat_range(proj: GeoProjection) -> (f64, f64) {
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

pub(in super::super) fn polar_radius_at_lat(proj: GeoProjection, boundinglat: f64) -> Option<f64> {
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

pub(in super::super) fn goode_boundary() -> Vec<[f64; 2]> {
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
