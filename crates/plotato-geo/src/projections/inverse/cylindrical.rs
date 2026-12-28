use super::*;

pub(super) fn inverse_cylindrical(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    match proj {
        GeoProjection::PlateCarree => {
            if x.abs() <= 180.0 + 1e-6 && y.abs() <= 90.0 + 1e-6 {
                Some((normalize_lon_keep_180(x), y.clamp(-90.0, 90.0)))
            } else {
                None
            }
        }
        GeoProjection::Mercator => {
            if x.abs() > PI + 1e-6 {
                return None;
            }
            let lat = (2.0 * y.exp().atan() - FRAC_PI_2).to_degrees();
            if lat.abs() <= 85.0 + 1e-4 {
                Some((
                    normalize_lon_keep_180(x.to_degrees()),
                    lat.clamp(-85.0, 85.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::TransverseMercator {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let xmax = 85.0_f64.to_radians().sin().atanh();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let d = y + lat0;
            if x.abs() > xmax + 1e-6 || d.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat = (d.sin() / x.cosh()).clamp(-1.0, 1.0).asin().to_degrees();
            let dlon = x.sinh().atan2(d.cos()).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Miller { center_lon } => {
            if !center_lon.is_finite() || x.abs() > PI + 1e-6 {
                return None;
            }
            let lat = (2.5 * ((0.8 * y).exp().atan() - FRAC_PI_4)).to_degrees();
            if lat.abs() <= 90.0 + 1e-4 {
                Some((
                    normalize_lon_keep_180(x.to_degrees() + center_lon),
                    lat.clamp(-90.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::RotatedPole {
            pole_lon,
            pole_lat,
            central_rotated_lon,
        } => {
            if !pole_lon.is_finite() || !pole_lat.is_finite() || !central_rotated_lon.is_finite() {
                return None;
            }
            if x.abs() > 180.0 + 1e-6 || y.abs() > 90.0 + 1e-6 {
                return None;
            }
            let pole_lat_c = pole_lat.clamp(-90.0, 90.0);
            if (90.0 - pole_lat_c).abs() < 1e-12 {
                let lon = normalize_lon_keep_180(x + pole_lon + central_rotated_lon);
                return Some((lon, y.clamp(-90.0, 90.0)));
            }
            let lon_r = (x + central_rotated_lon).to_radians();
            let lat_r = y.clamp(-90.0, 90.0).to_radians();
            let (sin_p, cos_p) = pole_lat_c.to_radians().sin_cos();
            let (sin_lr, cos_lr) = lat_r.sin_cos();
            let (sin_lon, cos_lon) = lon_r.sin_cos();
            let x_r = cos_lr * cos_lon;
            let y_r = cos_lr * sin_lon;
            let z_r = sin_lr;
            let x_g = sin_p * x_r + cos_p * z_r;
            let y_g = y_r;
            let z_g = -cos_p * x_r + sin_p * z_r;
            let lat = z_g.atan2(x_g.hypot(y_g)).to_degrees();
            let lon = normalize_lon_keep_180(y_g.atan2(x_g).to_degrees() + pole_lon);
            Some((lon, lat))
        }
        GeoProjection::UTM { zone, southern } => {
            let lon0 = utm_central_meridian(zone);
            let false_northing = if southern { UTM_K0 * FRAC_PI_2 } else { 0.0 };
            let x_u = x / UTM_K0;
            let y_u = (y - false_northing) / UTM_K0;
            let xmax = 85.0_f64.to_radians().sin().atanh();
            if x_u.abs() > xmax + 1e-6 || y_u.abs() > FRAC_PI_2 + 1e-6 {
                return None;
            }
            let lat = (y_u.sin() / x_u.cosh())
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = x_u.sinh().atan2(y_u.cos()).to_degrees();
            Some((normalize_lon_keep_180(lon0 + dlon), lat))
        }
        GeoProjection::Cassini {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let d = y + lat0;
            if x.abs() > FRAC_PI_2 + 1e-6 || d.abs() > PI + 1e-6 {
                return None;
            }
            let (sx, cx) = x.clamp(-FRAC_PI_2, FRAC_PI_2).sin_cos();
            let (sd, cd) = d.sin_cos();
            let lat = (sd * cx).clamp(-1.0, 1.0).asin().to_degrees();
            let dlon = sx.atan2(cx * cd).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::CylindricalEqualArea {
            center_lon,
            std_parallel,
        } => {
            if !center_lon.is_finite() || !std_parallel.is_finite() {
                return None;
            }
            let k0 = std_parallel.clamp(-89.0, 89.0).to_radians().cos();
            let dlon = x / k0;
            let sin_lat = y * k0;
            if dlon.abs() > PI + 1e-6 || sin_lat.abs() > 1.0 + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                sin_lat.clamp(-1.0, 1.0).asin().to_degrees(),
            ))
        }
        GeoProjection::ObliqueMercator {
            center_lon,
            center_lat,
            azimuth_deg,
        } => {
            if !azimuth_deg.is_finite() {
                return None;
            }
            let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
            let u = x * sa + y * ca;
            let v = -x * ca + y * sa;
            if u.abs() > PI + 1e-6 || v.abs() > oblique_mercator_v_max() + 1e-6 {
                return None;
            }
            crate::extra_proj::oblique_mercator::inverse(x, y, center_lon, center_lat, azimuth_deg)
                .map(|[lon, lat]| (lon, lat))
        }
        _ => unreachable!("inverse_cylindrical called with non-member projection"),
    }
}
