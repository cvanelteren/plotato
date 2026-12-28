mod regional;

use super::*;
use regional::{project_azimuthal_and_polar, project_conic_and_specialized};

/// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, or `None` if hidden/invalid.
pub fn project_lonlat(lon_deg: f64, lat_deg: f64, proj: GeoProjection) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lat_deg = lat_deg.clamp(-90.0, 90.0);

    match proj {
        GeoProjection::PlateCarree
        | GeoProjection::Mercator
        | GeoProjection::Robinson
        | GeoProjection::Mollweide
        | GeoProjection::EqualEarth
        | GeoProjection::Hammer
        | GeoProjection::Aitoff
        | GeoProjection::Sinusoidal
        | GeoProjection::EckertIV
        | GeoProjection::KavrayskiyVII { .. }
        | GeoProjection::WinkelTripel { .. }
        | GeoProjection::Miller { .. }
        | GeoProjection::InterruptedGoodeHomolosine { .. }
        | GeoProjection::EckertI { .. }
        | GeoProjection::EckertII { .. }
        | GeoProjection::EckertIII { .. }
        | GeoProjection::EckertV { .. }
        | GeoProjection::EckertVI { .. }
        | GeoProjection::CylindricalEqualArea { .. }
        | GeoProjection::NaturalEarth { .. }
        | GeoProjection::NaturalEarthII { .. }
        | GeoProjection::WagnerIV { .. }
        | GeoProjection::WagnerVII { .. } => {
            project_world_pseudocylindrical(lon_deg, lat_deg, proj)
        }

        GeoProjection::Orthographic { .. }
        | GeoProjection::NorthPolarStereo { .. }
        | GeoProjection::SouthPolarStereo { .. }
        | GeoProjection::NorthPolarAeqd { .. }
        | GeoProjection::SouthPolarAeqd { .. }
        | GeoProjection::NorthPolarLaea { .. }
        | GeoProjection::SouthPolarLaea { .. }
        | GeoProjection::NorthPolarGnomonic { .. }
        | GeoProjection::SouthPolarGnomonic { .. }
        | GeoProjection::LambertAzimuthalEqualArea { .. }
        | GeoProjection::AzimuthalEquidistant { .. }
        | GeoProjection::Stereographic { .. }
        | GeoProjection::Gnomonic { .. }
        | GeoProjection::Geostationary { .. }
        | GeoProjection::NearsidePerspective { .. } => {
            project_azimuthal_and_polar(lon_deg, lat_deg, proj)
        }

        GeoProjection::LambertConformal { .. }
        | GeoProjection::AlbersEqualArea { .. }
        | GeoProjection::TransverseMercator { .. }
        | GeoProjection::EquidistantConic { .. }
        | GeoProjection::RotatedPole { .. }
        | GeoProjection::UTM { .. }
        | GeoProjection::Cassini { .. }
        | GeoProjection::Polyconic { .. }
        | GeoProjection::Healpix { .. }
        | GeoProjection::Spilhaus
        | GeoProjection::ObliqueMercator { .. }
        | GeoProjection::Bonne { .. }
        | GeoProjection::TwoPointEquidistant { .. } => {
            project_conic_and_specialized(lon_deg, lat_deg, proj)
        }
    }
}

fn project_world_pseudocylindrical(
    lon_deg: f64,
    lat_deg: f64,
    proj: GeoProjection,
) -> Option<[f64; 2]> {
    match proj {
        GeoProjection::PlateCarree => {
            let lon = normalize_lon_keep_180(lon_deg);
            Some([lon, lat_deg])
        }
        GeoProjection::Mercator => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
            let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln();
            Some([lon_rad, y])
        }
        GeoProjection::Robinson => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let abs_lat = lat_deg.abs();
            let xf = robinson_interp(&ROBINSON_X, abs_lat, true);
            let yf = robinson_interp(&ROBINSON_Y, abs_lat, false);
            let x = ROBINSON_FXC * lon_rad * xf;
            let y = if lat_deg == 0.0 {
                0.0
            } else {
                ROBINSON_FYC * lat_deg.signum() * yf
            };
            Some([x, y])
        }
        GeoProjection::Mollweide => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let theta = mollweide_theta(lat_deg.to_radians());
            let cos_theta = if lat_deg.abs() >= 90.0 - 1e-12 {
                0.0
            } else {
                theta.cos()
            };
            let x = (2.0 * SQRT_2 / PI) * lon_rad * cos_theta;
            let y = SQRT_2 * theta.sin();
            Some([x, y])
        }
        GeoProjection::EqualEarth => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let sin_theta = (SQRT_3 * 0.5 * lat_rad.sin()).clamp(-1.0, 1.0);
            let theta = sin_theta.asin();
            let t2 = theta * theta;
            let t6 = t2 * t2 * t2;
            let denom = 3.0
                * (EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2));
            let x = (2.0 * SQRT_3 * lon_rad * theta.cos()) / denom;
            let y = equal_earth_y(theta);
            Some([x, y])
        }
        GeoProjection::Hammer => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let half = 0.5 * lon_rad;
            let denom = (1.0 + lat_rad.cos() * half.cos()).max(1e-12).sqrt();
            let x = 2.0 * SQRT_2 * lat_rad.cos() * half.sin() / denom;
            let y = SQRT_2 * lat_rad.sin() / denom;
            Some([x, y])
        }
        GeoProjection::Aitoff => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let half = 0.5 * lon_rad;
            let alpha = (lat_rad.cos() * half.cos()).clamp(-1.0, 1.0).acos();
            let sinc = if alpha.abs() < 1e-12 {
                1.0
            } else {
                alpha.sin() / alpha
            };
            let x = 2.0 * lat_rad.cos() * half.sin() / sinc;
            let y = lat_rad.sin() / sinc;
            Some([x, y])
        }
        GeoProjection::Sinusoidal => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            Some([lon_rad * lat_rad.cos(), lat_rad])
        }
        GeoProjection::EckertIV => {
            let lon_rad = normalize_lon_keep_180(lon_deg).to_radians();
            let lat_rad = lat_deg.to_radians();
            let target = (2.0 + FRAC_PI_2) * lat_rad.sin();
            let mut th = 0.5 * lat_rad;
            for _ in 0..16 {
                let (st, ct) = th.sin_cos();
                let f = th + st * ct + 2.0 * st - target;
                let df = 2.0 * ct * (1.0 + ct);
                if df.abs() < 1e-12 {
                    break;
                }
                let d = f / df;
                th = (th - d).clamp(-FRAC_PI_2, FRAC_PI_2);
                if d.abs() < 1e-12 {
                    break;
                }
            }
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * (PI / (4.0 + PI)).sqrt();
            Some([c_x * lon_rad * (1.0 + th.cos()), c_y * th.sin()])
        }
        GeoProjection::KavrayskiyVII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            let x =
                (3.0 * dlon / (2.0 * PI)) * ((PI * PI / 3.0) - lat_rad * lat_rad).max(0.0).sqrt();
            Some([x, lat_rad])
        }
        GeoProjection::WinkelTripel { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            let phi1 = (2.0 / PI).acos();
            let alpha = (lat_rad.cos() * (0.5 * dlon).cos()).clamp(-1.0, 1.0).acos();
            let sinc = if alpha.abs() < 1e-12 {
                1.0
            } else {
                alpha.sin() / alpha
            };
            let x = 0.5 * (dlon * phi1.cos() + 2.0 * lat_rad.cos() * (0.5 * dlon).sin() / sinc);
            let y = 0.5 * (lat_rad + lat_rad.sin() / sinc);
            Some([x, y])
        }
        GeoProjection::Miller { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            let y = 1.25 * (FRAC_PI_4 + 0.4 * lat_rad).tan().ln();
            Some([dlon, y])
        }
        GeoProjection::InterruptedGoodeHomolosine { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon_deg = normalize_lon_keep_180(lon_deg - center_lon);
            let (_, _, lon_m_deg) = goode_lobe(dlon_deg, lat_deg >= 0.0);
            Some(goode_project_lobe(dlon_deg, lat_deg, lon_m_deg))
        }
        GeoProjection::EckertI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let c = (8.0 / (3.0 * PI)).sqrt();
            Some([c * dlon * (1.0 - lat.abs() / PI), c * lat])
        }
        GeoProjection::EckertII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let u = (4.0 - 3.0 * lat.abs().sin()).max(0.0).sqrt();
            let x = 2.0 * dlon * u / (6.0 * PI).sqrt();
            let y = lat.signum() * (2.0 * PI / 3.0).sqrt() * (2.0 - u);
            Some([x, if lat == 0.0 { 0.0 } else { y }])
        }
        GeoProjection::EckertIII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * c_x;
            let t = 2.0 * lat / PI;
            let x = c_x * dlon * (1.0 + (1.0 - t * t).max(0.0).sqrt());
            let y = c_y * lat;
            Some([x, y])
        }
        GeoProjection::EckertV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let c = 1.0 / (2.0 + PI).sqrt();
            Some([c * dlon * (1.0 + lat.cos()), 2.0 * c * lat])
        }
        GeoProjection::EckertVI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let th = eckert6_theta(lat);
            let c = 1.0 / (2.0 + PI).sqrt();
            Some([c * dlon * (1.0 + th.cos()), 2.0 * c * th])
        }
        GeoProjection::CylindricalEqualArea {
            center_lon,
            std_parallel,
        } => {
            if !center_lon.is_finite() || !std_parallel.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let k0 = std_parallel.clamp(-89.0, 89.0).to_radians().cos();
            Some([dlon * k0, lat.sin() / k0])
        }
        GeoProjection::NaturalEarth { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::natural_earth_forward(dlon, lat_deg)
        }
        GeoProjection::NaturalEarthII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::natural_earth2_forward(dlon, lat_deg)
        }
        GeoProjection::WagnerIV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::wagner4_forward(dlon, lat_deg)
        }
        GeoProjection::WagnerVII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon);
            crate::extra_proj::pseudocylindrical::wagner7_forward(dlon, lat_deg)
        }
        _ => None,
    }
}
