use super::*;

pub(super) fn inverse_azimuthal_conic(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    match proj {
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
        GeoProjection::NearsidePerspective {
            center_lon,
            center_lat,
            satellite_height,
        } => nearside_perspective_inverse(x, y, center_lon, center_lat, satellite_height),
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
        _ => unreachable!("inverse_azimuthal_conic called with non-member projection"),
    }
}
