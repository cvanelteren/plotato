use super::*;

pub(super) fn inverse_pseudocylindrical(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    match proj {
        GeoProjection::Robinson => {
            if y.abs() > ROBINSON_FYC + 1e-6 {
                return None;
            }
            let target_yf = (y.abs() / ROBINSON_FYC).clamp(0.0, 1.0);
            let mut lo = 0.0_f64;
            let mut hi = 90.0_f64;
            for _ in 0..48 {
                let mid = 0.5 * (lo + hi);
                if robinson_interp(&ROBINSON_Y, mid, false) < target_yf {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let abs_lat = 0.5 * (lo + hi);
            let xf = robinson_interp(&ROBINSON_X, abs_lat, true);
            let lon_rad = x / (ROBINSON_FXC * xf);
            if lon_rad.abs() > PI + 1e-6 {
                return None;
            }
            let lat = if y == 0.0 { 0.0 } else { y.signum() * abs_lat };
            Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
        }
        GeoProjection::Mollweide => {
            if y.abs() > SQRT_2 + 1e-6 {
                return None;
            }
            let theta = (y / SQRT_2).clamp(-1.0, 1.0).asin();
            let cos_theta = theta.cos();
            let lat = ((2.0 * theta + (2.0 * theta).sin()) / PI)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let lon_rad = if cos_theta.abs() < 1e-10 {
                if x.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                x * PI / (2.0 * SQRT_2 * cos_theta)
            };
            if lon_rad.abs() <= PI + 1e-6 {
                Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
            } else {
                None
            }
        }
        GeoProjection::EqualEarth => {
            let ymax = equal_earth_y(FRAC_PI_3);
            if y.abs() > ymax + 1e-6 {
                return None;
            }
            let mut th = (y / EQUAL_EARTH_A1).clamp(-FRAC_PI_3, FRAC_PI_3);
            for _ in 0..24 {
                let t2 = th * th;
                let t6 = t2 * t2 * t2;
                let f = equal_earth_y(th) - y;
                let df = EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2);
                let d = f / df;
                th = (th - d).clamp(-FRAC_PI_3, FRAC_PI_3);
                if d.abs() < 1e-13 {
                    break;
                }
            }
            let t2 = th * th;
            let t6 = t2 * t2 * t2;
            let denom = 3.0
                * (EQUAL_EARTH_A1
                    + 3.0 * EQUAL_EARTH_A2 * t2
                    + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2));
            let lon_rad = x * denom / (2.0 * SQRT_3 * th.cos());
            if lon_rad.abs() > PI + 1e-6 {
                return None;
            }
            let lat = ((2.0 / SQRT_3) * th.sin())
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
        }
        GeoProjection::Hammer => {
            let z2 = 1.0 - (0.25 * x).powi(2) - (0.5 * y).powi(2);
            if z2 < -1e-6 {
                return None;
            }
            let z = z2.max(0.0).sqrt();
            let lon_rad = 2.0 * (z * x).atan2(2.0 * (2.0 * z * z - 1.0));
            let lat_rad = (z * y).clamp(-1.0, 1.0).asin();
            if lon_rad.abs() <= PI + 1e-6 {
                Some((
                    normalize_lon_keep_180(lon_rad.to_degrees()),
                    lat_rad.to_degrees(),
                ))
            } else {
                None
            }
        }
        GeoProjection::Aitoff => newton_2d_inverse(x, y, proj, 0.0),
        GeoProjection::Sinusoidal => {
            if y.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_rad = y.clamp(-FRAC_PI_2, FRAC_PI_2);
            let cos_lat = lat_rad.cos();
            let lon_rad = if cos_lat.abs() < 1e-10 {
                if x.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                x / cos_lat
            };
            if lon_rad.abs() <= PI + 1e-6 {
                Some((
                    normalize_lon_keep_180(lon_rad.to_degrees()),
                    lat_rad.to_degrees(),
                ))
            } else {
                None
            }
        }
        GeoProjection::EckertIV => {
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * (PI / (4.0 + PI)).sqrt();
            if y.abs() > c_y + 1e-6 {
                return None;
            }
            let th = (y / c_y).clamp(-1.0, 1.0).asin();
            let lon_rad = x / (c_x * (1.0 + th.cos()));
            if lon_rad.abs() > PI + 1e-6 {
                return None;
            }
            let (st, ct) = th.sin_cos();
            let sin_lat = (th + st * ct + 2.0 * st) / (2.0 + FRAC_PI_2);
            let lat = sin_lat.clamp(-1.0, 1.0).asin().to_degrees();
            Some((normalize_lon_keep_180(lon_rad.to_degrees()), lat))
        }
        GeoProjection::KavrayskiyVII { center_lon } => {
            if !center_lon.is_finite() || y.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_rad = y.clamp(-FRAC_PI_2, FRAC_PI_2);
            let rad_term = ((PI * PI / 3.0) - lat_rad * lat_rad).max(1e-12).sqrt();
            let dlon = (2.0 * PI * x) / (3.0 * rad_term);
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_rad.to_degrees(),
            ))
        }
        GeoProjection::WinkelTripel { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            newton_2d_inverse(x, y, proj, center_lon)
        }
        GeoProjection::InterruptedGoodeHomolosine { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let ymax = SQRT_2 - GOODE_Y_OFFSET;
            if x.abs() > PI + 1e-6 || y.abs() > ymax + 1e-6 {
                return None;
            }
            let (lon_lo, lon_hi, lon_m_deg) = goode_lobe(x.to_degrees(), y >= 0.0);
            let lon_m = lon_m_deg.to_radians();
            let switch_rad = GOODE_SWITCH_LAT_DEG.to_radians();
            let (dlon_rad, lat_rad) = if y.abs() <= switch_rad {
                let lat = y;
                let cos_lat = lat.cos();
                let dlon = if cos_lat.abs() < 1e-10 {
                    if (x - lon_m).abs() > 1e-4 {
                        return None;
                    }
                    0.0
                } else {
                    (x - lon_m) / cos_lat
                };
                (dlon, lat)
            } else {
                let sin_abs_theta = (y.abs() + GOODE_Y_OFFSET) / SQRT_2;
                if sin_abs_theta > 1.0 + 1e-6 {
                    return None;
                }
                let theta = y.signum() * sin_abs_theta.clamp(0.0, 1.0).asin();
                let cos_theta = theta.cos();
                let lat = ((2.0 * theta + (2.0 * theta).sin()) / PI)
                    .clamp(-1.0, 1.0)
                    .asin();
                let dlon = if cos_theta.abs() < 1e-10 {
                    if (x - lon_m).abs() > 1e-4 {
                        return None;
                    }
                    0.0
                } else {
                    (x - lon_m) * PI / (2.0 * SQRT_2 * cos_theta)
                };
                (dlon, lat)
            };
            let rel_lon_deg = lon_m_deg + dlon_rad.to_degrees();
            if rel_lon_deg < lon_lo - 1e-5 || rel_lon_deg > lon_hi + 1e-5 {
                return None;
            }
            Some((
                normalize_lon_keep_180(rel_lon_deg + center_lon),
                lat_rad.to_degrees(),
            ))
        }
        GeoProjection::EckertI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c = (8.0 / (3.0 * PI)).sqrt();
            let lat_rad = y / c;
            if lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_c = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
            let dlon = x / (c * (1.0 - lat_c.abs() / PI));
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_c.to_degrees(),
            ))
        }
        GeoProjection::EckertII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let ymax = (2.0 * PI / 3.0).sqrt();
            if y.abs() > ymax + 1e-6 {
                return None;
            }
            let u = (2.0 - y.abs() / ymax).clamp(1.0, 2.0);
            let sin_abs_lat = ((4.0 - u * u) / 3.0).clamp(0.0, 1.0);
            let lat = if y == 0.0 {
                0.0
            } else {
                y.signum() * sin_abs_lat.asin().to_degrees()
            };
            let dlon = x * (6.0 * PI).sqrt() / (2.0 * u);
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((normalize_lon_keep_180(center_lon + dlon.to_degrees()), lat))
        }
        GeoProjection::EckertIII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c_x = 2.0 / (PI * (4.0 + PI)).sqrt();
            let c_y = 2.0 * c_x;
            let lat_rad = y / c_y;
            if lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_c = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
            let t = 2.0 * lat_c / PI;
            let w = 1.0 + (1.0 - t * t).max(0.0).sqrt();
            let dlon = x / (c_x * w);
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_c.to_degrees(),
            ))
        }
        GeoProjection::EckertV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c = 1.0 / (2.0 + PI).sqrt();
            let lat_rad = y / (2.0 * c);
            if lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat_c = lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2);
            let dlon = x / (c * (1.0 + lat_c.cos()));
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                lat_c.to_degrees(),
            ))
        }
        GeoProjection::EckertVI { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let c = 1.0 / (2.0 + PI).sqrt();
            let th = y / (2.0 * c);
            if th.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let th_c = th.clamp(-FRAC_PI_2, FRAC_PI_2);
            let dlon = x / (c * (1.0 + th_c.cos()));
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            let sin_lat = ((th_c + th_c.sin()) / (1.0 + FRAC_PI_2)).clamp(-1.0, 1.0);
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                sin_lat.asin().to_degrees(),
            ))
        }
        GeoProjection::Healpix { center_lon } => {
            crate::extra_proj::healpix::inverse(x, y, center_lon).map(|[lon, lat]| (lon, lat))
        }
        GeoProjection::Spilhaus => {
            crate::extra_proj::spilhaus::inverse(x, y).map(|[lon, lat]| (lon, lat))
        }
        GeoProjection::NaturalEarth { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::natural_earth_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::NaturalEarthII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::natural_earth2_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::WagnerIV { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::wagner4_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        GeoProjection::WagnerVII { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            crate::extra_proj::pseudocylindrical::wagner7_inverse(x, y)
                .map(|(lon, lat)| (normalize_lon_keep_180(lon + center_lon), lat))
        }
        _ => unreachable!("inverse_pseudocylindrical called with non-member projection"),
    }
}
