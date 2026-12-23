use super::*;

/// Inverse-projects map coordinates `(x, y)` back to geographic `(lon_deg, lat_deg)`,
/// or `None` if `(x, y)` lies outside the projection's valid domain.
pub fn inverse_project_lonlat(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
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
        GeoProjection::Orthographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > 1.0 + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = rho.min(1.0).asin();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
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
        GeoProjection::NorthPolarStereo { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = 90.0 - 2.0 * r.atan().to_degrees();
            if lat >= -1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(-y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(0.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarStereo { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = -90.0 + 2.0 * r.atan().to_degrees();
            if lat <= 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(-90.0, 0.0),
                ))
            } else {
                None
            }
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
        GeoProjection::NorthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = 90.0 - r.to_degrees();
            if lat >= -1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(-y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(0.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = -90.0 + r.to_degrees();
            if lat <= 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(-90.0, 0.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::NorthPolarLaea { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            if r > SQRT_2 + 1e-6 {
                return None;
            }
            let lat = 90.0 - 2.0 * (0.5 * r).min(1.0).asin().to_degrees();
            let dlon = if r < 1e-12 {
                0.0
            } else {
                x.atan2(-y).to_degrees()
            };
            Some((
                normalize_lon_keep_180(center_lon + dlon),
                lat.clamp(0.0, 90.0),
            ))
        }
        GeoProjection::SouthPolarLaea { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            if r > SQRT_2 + 1e-6 {
                return None;
            }
            let lat = -90.0 + 2.0 * (0.5 * r).min(1.0).asin().to_degrees();
            let dlon = if r < 1e-12 {
                0.0
            } else {
                x.atan2(y).to_degrees()
            };
            Some((
                normalize_lon_keep_180(center_lon + dlon),
                lat.clamp(-90.0, 0.0),
            ))
        }
        GeoProjection::NorthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = 90.0 - r.atan().to_degrees();
            if lat >= 30.0 - 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(-y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(30.0, 90.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::SouthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let r = x.hypot(y);
            let lat = -90.0 + r.atan().to_degrees();
            if lat <= -30.0 + 1e-6 {
                let dlon = if r < 1e-12 {
                    0.0
                } else {
                    x.atan2(y).to_degrees()
                };
                Some((
                    normalize_lon_keep_180(center_lon + dlon),
                    lat.clamp(-90.0, -30.0),
                ))
            } else {
                None
            }
        }
        GeoProjection::LambertConformal {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            match lcc_params(center_lat, std_parallels)? {
                LccParams::Cylindrical { phi0 } => {
                    if x.abs() > PI + 1e-6 {
                        return None;
                    }
                    let y0 = (FRAC_PI_4 + 0.5 * phi0).tan().ln();
                    let lat = (2.0 * (y + y0).exp().atan() - FRAC_PI_2).to_degrees();
                    if lat.abs() <= 85.0 + 1e-4 {
                        Some((
                            normalize_lon_keep_180(center_lon + x.to_degrees()),
                            lat.clamp(-85.0, 85.0),
                        ))
                    } else {
                        None
                    }
                }
                LccParams::Conic { n, f, rho0 } => {
                    let dy = rho0 - y;
                    let rho = n.signum() * x.hypot(dy);
                    let theta = if n > 0.0 {
                        x.atan2(dy)
                    } else {
                        (-x).atan2(-dy)
                    };
                    let dlon = theta / n;
                    if dlon.abs() > PI + 1e-6 {
                        return None;
                    }
                    let lat = if rho.abs() < 1e-12 {
                        if n > 0.0 { 90.0 } else { -90.0 }
                    } else {
                        let ratio = f / rho;
                        if ratio <= 0.0 {
                            return None;
                        }
                        (2.0 * ratio.powf(1.0 / n).atan() - FRAC_PI_2).to_degrees()
                    };
                    if (n > 0.0 && lat < -75.0 - 1e-4) || (n < 0.0 && lat > 75.0 + 1e-4) {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        lat.clamp(-90.0, 90.0),
                    ))
                }
            }
        }
        GeoProjection::AlbersEqualArea {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            match albers_params(center_lat, std_parallels)? {
                AlbersParams::Cylindrical { cos_phi1, sin_phi0 } => {
                    let dlon = x / cos_phi1;
                    let sin_lat = y * cos_phi1 + sin_phi0;
                    if dlon.abs() > PI + 1e-6 || sin_lat.abs() > 1.0 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        sin_lat.clamp(-1.0, 1.0).asin().to_degrees(),
                    ))
                }
                AlbersParams::Conic { n, c, rho0 } => {
                    let dy = rho0 - y;
                    let rho = x.hypot(dy);
                    let theta = if n > 0.0 {
                        x.atan2(dy)
                    } else {
                        (-x).atan2(-dy)
                    };
                    let dlon = theta / n;
                    if dlon.abs() > PI + 1e-6 {
                        return None;
                    }
                    let sin_lat = (c - (rho * n).powi(2)) / (2.0 * n);
                    if sin_lat.abs() > 1.0 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        sin_lat.clamp(-1.0, 1.0).asin().to_degrees(),
                    ))
                }
            }
        }
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > 2.0 + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = 2.0 * (0.5 * rho).min(1.0).asin();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::AzimuthalEquidistant {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > PI - 1e-7 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let (sc, cc) = rho.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Stereographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > 2.0 + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = 2.0 * (0.5 * rho).atan();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
        }
        GeoProjection::Gnomonic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let rho = x.hypot(y);
            if rho > FRAC_PI_3.tan() + 1e-6 {
                return None;
            }
            let clat_c = center_lat.clamp(-90.0, 90.0);
            if rho < 1e-12 {
                return Some((normalize_lon_keep_180(center_lon), clat_c));
            }
            let c = rho.atan();
            let (sc, cc) = c.sin_cos();
            let (s0, c0) = clat_c.to_radians().sin_cos();
            let lat = (cc * s0 + (y * sc * c0) / rho)
                .clamp(-1.0, 1.0)
                .asin()
                .to_degrees();
            let dlon = (x * sc).atan2(rho * c0 * cc - y * s0 * sc).to_degrees();
            Some((normalize_lon_keep_180(center_lon + dlon), lat))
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
        GeoProjection::EquidistantConic {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            match eqdc_params(center_lat, std_parallels)? {
                EqdcParams::Cylindrical { cos_phi1, phi0 } => {
                    let dlon = x / cos_phi1;
                    let lat_rad = y + phi0;
                    if dlon.abs() > PI + 1e-6 || lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2).to_degrees(),
                    ))
                }
                EqdcParams::Conic { n, g, rho0 } => {
                    let dy = rho0 - y;
                    let rho = n.signum() * x.hypot(dy);
                    let theta = if n > 0.0 {
                        x.atan2(dy)
                    } else {
                        (-x).atan2(-dy)
                    };
                    let dlon = theta / n;
                    let lat_rad = g - rho;
                    if dlon.abs() > PI + 1e-6 || lat_rad.abs() > FRAC_PI_2 + 1e-6 {
                        return None;
                    }
                    Some((
                        normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                        lat_rad.clamp(-FRAC_PI_2, FRAC_PI_2).to_degrees(),
                    ))
                }
            }
        }
        GeoProjection::Geostationary {
            center_lon,
            satellite_height,
        } => nearside_perspective_inverse(x, y, center_lon, 0.0, satellite_height),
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
        GeoProjection::NearsidePerspective {
            center_lon,
            center_lat,
            satellite_height,
        } => nearside_perspective_inverse(x, y, center_lon, center_lat, satellite_height),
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
        GeoProjection::Polyconic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let a = y + lat0;
            if a.abs() < 1e-10 {
                if x.abs() > PI + 1e-6 {
                    return None;
                }
                return Some((normalize_lon_keep_180(center_lon + x.to_degrees()), 0.0));
            }
            let b = x * x + a * a;
            let mut phi = a.clamp(-1.2, 1.2);
            for _ in 0..32 {
                let (sp, cp) = phi.sin_cos();
                let g = a * (phi * sp + cp) - phi * cp - 0.5 * (phi * phi + b) * sp;
                let dg = -0.5 * ((phi - a) * (phi - a) + x * x + 2.0) * cp;
                if dg.abs() < 1e-14 {
                    break;
                }
                let step = g / dg;
                phi = (phi - step).clamp(-FRAC_PI_2, FRAC_PI_2);
                if step.abs() < 1e-13 {
                    break;
                }
            }
            let (sp, cp) = phi.sin_cos();
            let residual = a * (phi * sp + cp) - phi * cp - 0.5 * (phi * phi + b) * sp;
            if residual.abs() > 1e-6 {
                return None;
            }
            let dlon = if phi.abs() < 1e-10 {
                x
            } else if (FRAC_PI_2 - phi.abs()) < 1e-9 {
                if x.abs() > 1e-4 {
                    return None;
                }
                0.0
            } else {
                let e = (x * sp).atan2(cp - (a - phi) * sp);
                e / sp
            };
            if dlon.abs() > PI + 1e-6 {
                return None;
            }
            Some((
                normalize_lon_keep_180(center_lon + dlon.to_degrees()),
                phi.to_degrees(),
            ))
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
        GeoProjection::Healpix { center_lon } => {
            crate::extra_proj::healpix::inverse(x, y, center_lon).map(|[lon, lat]| (lon, lat))
        }
        GeoProjection::Spilhaus => {
            crate::extra_proj::spilhaus::inverse(x, y).map(|[lon, lat]| (lon, lat))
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
        GeoProjection::Bonne {
            center_lon,
            std_parallel,
        } => crate::extra_proj::historic_and_presets::bonne_inverse(x, y, center_lon, std_parallel),
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => crate::extra_proj::historic_and_presets::tpeqd_inverse(x, y, lon1, lat1, lon2, lat2),
    }
}

/// Alias for [`inverse_project_lonlat`], mapping projected `(x, y)` back to `(lon_deg, lat_deg)`.
pub fn unproject_xy(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    inverse_project_lonlat(x, y, proj)
}

/// Inverse-projects map coordinates `(x, y)` back to geographic `(lon_deg, lat_deg)`,
/// shifting longitude by `center_lon` for global projections that do not carry their own
/// `center_lon` field (matching [`project_lonlat_shifted`]).
pub fn inverse_project_lonlat_shifted(
    x: f64,
    y: f64,
    proj: GeoProjection,
    center_lon: f64,
) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() || !center_lon.is_finite() {
        return None;
    }
    let (lon, lat) = inverse_project_lonlat(x, y, proj)?;
    if proj.has_own_center_lon() || center_lon == 0.0 {
        Some((lon, lat))
    } else {
        Some((normalize_lon_keep_180(lon + center_lon), lat))
    }
}

/// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, shifting longitude by `center_lon`
/// for global projections that do not carry their own `center_lon` field, and delegating directly
/// for projections that do.
pub fn project_lonlat_shifted(
    lon_deg: f64,
    lat_deg: f64,
    proj: GeoProjection,
    center_lon: f64,
) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() || !center_lon.is_finite() {
        return None;
    }
    if proj.has_own_center_lon() {
        project_lonlat(lon_deg, lat_deg, proj)
    } else {
        let shifted = if center_lon == 0.0 {
            lon_deg
        } else {
            normalize_lon_keep_180(lon_deg - center_lon)
        };
        project_lonlat(shifted, lat_deg, proj)
    }
}
