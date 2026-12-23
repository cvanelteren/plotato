use super::*;

/// Projects `(lon_deg, lat_deg)` into map coordinates `[x, y]`, or `None` if hidden/invalid.
pub fn project_lonlat(lon_deg: f64, lat_deg: f64, proj: GeoProjection) -> Option<[f64; 2]> {
    if !lon_deg.is_finite() || !lat_deg.is_finite() {
        return None;
    }
    let lat_deg = lat_deg.clamp(-90.0, 90.0);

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
        GeoProjection::Orthographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lon = lon_deg.to_radians();
            let lat = lat_deg.to_radians();
            let lon0 = center_lon.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = lon - lon0;
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < -1e-12 {
                return None;
            }
            let x = lat.cos() * dlon.sin();
            let y = lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos();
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
        GeoProjection::NorthPolarStereo { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let colat = (90.0 - lat_deg).to_radians();
            let r = (0.5 * colat).tan();
            Some([r * dlon.sin(), -r * dlon.cos()])
        }
        GeoProjection::SouthPolarStereo { center_lon } => {
            if !center_lon.is_finite() || lat_deg > 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let colat = (90.0 + lat_deg).to_radians();
            let r = (0.5 * colat).tan();
            Some([r * dlon.sin(), r * dlon.cos()])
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
        GeoProjection::NorthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = FRAC_PI_2 - lat_deg.to_radians();
            Some([rho * dlon.sin(), -rho * dlon.cos()])
        }
        GeoProjection::SouthPolarAeqd { center_lon } => {
            if !center_lon.is_finite() || lat_deg > 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = FRAC_PI_2 + lat_deg.to_radians();
            Some([rho * dlon.sin(), rho * dlon.cos()])
        }
        GeoProjection::NorthPolarLaea { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = 2.0 * (0.5 * (FRAC_PI_2 - lat_deg.to_radians())).sin();
            Some([rho * dlon.sin(), -rho * dlon.cos()])
        }
        GeoProjection::SouthPolarLaea { center_lon } => {
            if !center_lon.is_finite() || lat_deg > 0.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = 2.0 * (0.5 * (FRAC_PI_2 + lat_deg.to_radians())).sin();
            Some([rho * dlon.sin(), rho * dlon.cos()])
        }
        GeoProjection::NorthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() || lat_deg < 30.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = (FRAC_PI_2 - lat_deg.to_radians()).tan();
            Some([rho * dlon.sin(), -rho * dlon.cos()])
        }
        GeoProjection::SouthPolarGnomonic { center_lon } => {
            if !center_lon.is_finite() || lat_deg > -30.0 {
                return None;
            }
            let dlon = (lon_deg - center_lon).to_radians();
            let rho = (FRAC_PI_2 + lat_deg.to_radians()).tan();
            Some([rho * dlon.sin(), rho * dlon.cos()])
        }
        GeoProjection::LambertConformal {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let params = lcc_params(center_lat, std_parallels)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            match params {
                LccParams::Cylindrical { phi0 } => {
                    let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
                    let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln()
                        - (FRAC_PI_4 + 0.5 * phi0).tan().ln();
                    Some([dlon, y])
                }
                LccParams::Conic { n, f, rho0 } => {
                    if (n > 0.0 && lat_deg < -75.0) || (n < 0.0 && lat_deg > 75.0) {
                        return None;
                    }
                    let rho = if (n > 0.0 && lat_deg >= 90.0 - 1e-9)
                        || (n < 0.0 && lat_deg <= -90.0 + 1e-9)
                    {
                        0.0
                    } else {
                        let lat_rad = lat_deg.to_radians();
                        f / (FRAC_PI_4 + 0.5 * lat_rad).tan().powf(n)
                    };
                    let theta = n * dlon;
                    let x = rho * theta.sin();
                    let y = rho0 - rho * theta.cos();
                    if x.is_finite() && y.is_finite() {
                        Some([x, y])
                    } else {
                        None
                    }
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
            let params = albers_params(center_lat, std_parallels)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            match params {
                AlbersParams::Cylindrical { cos_phi1, sin_phi0 } => {
                    Some([dlon * cos_phi1, (lat_rad.sin() - sin_phi0) / cos_phi1])
                }
                AlbersParams::Conic { n, c, rho0 } => {
                    let rho = (c - 2.0 * n * lat_rad.sin()).max(0.0).sqrt() / n;
                    let theta = n * dlon;
                    Some([rho * theta.sin(), rho0 - rho * theta.cos()])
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
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let d = 1.0 + lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if d < 1e-10 {
                return None;
            }
            let k = (2.0 / d).sqrt();
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::AzimuthalEquidistant {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let cos_c =
                (lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos()).clamp(-1.0, 1.0);
            let c = cos_c.acos();
            if c > PI - 1e-7 {
                return None;
            }
            let k = if c < 1e-12 { 1.0 } else { c / c.sin() };
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::Stereographic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < -1e-12 {
                return None;
            }
            let k = 2.0 / (1.0 + cos_c);
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::Gnomonic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let dlon = (lon_deg - center_lon).to_radians();
            let cos_c = lat0.sin() * lat.sin() + lat0.cos() * lat.cos() * dlon.cos();
            if cos_c < 0.5 - 1e-12 {
                return None;
            }
            let k = 1.0 / cos_c;
            let x = k * lat.cos() * dlon.sin();
            let y = k * (lat0.cos() * lat.sin() - lat0.sin() * lat.cos() * dlon.cos());
            Some([x, y])
        }
        GeoProjection::TransverseMercator {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            if dlon.abs() > FRAC_PI_2 + 1e-12 {
                return None;
            }
            let lat = lat_deg.to_radians();
            let b = lat.cos() * dlon.sin();
            let b_max = 85.0_f64.to_radians().sin();
            if b.abs() > b_max + 1e-12 {
                return None;
            }
            let x = b.clamp(-b_max, b_max).atanh();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let y = lat.sin().atan2(lat.cos() * dlon.cos()) - lat0;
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
        GeoProjection::EquidistantConic {
            center_lon,
            center_lat,
            std_parallels,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let params = eqdc_params(center_lat, std_parallels)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat_rad = lat_deg.to_radians();
            match params {
                EqdcParams::Cylindrical { cos_phi1, phi0 } => {
                    Some([dlon * cos_phi1, lat_rad - phi0])
                }
                EqdcParams::Conic { n, g, rho0 } => {
                    let rho = g - lat_rad;
                    let theta = n * dlon;
                    Some([rho * theta.sin(), rho0 - rho * theta.cos()])
                }
            }
        }
        GeoProjection::Geostationary {
            center_lon,
            satellite_height,
        } => {
            if !center_lon.is_finite() {
                return None;
            }
            let (p, _) = geostationary_radius(satellite_height)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let cos_c = lat.cos() * dlon.cos();
            if cos_c < (1.0 / p) - 1e-12 {
                return None;
            }
            let k = (p - 1.0) / (p - cos_c);
            let x = k * lat.cos() * dlon.sin();
            let y = k * lat.sin();
            Some([x, y])
        }
        GeoProjection::RotatedPole {
            pole_lon,
            pole_lat,
            central_rotated_lon,
        } => {
            if !pole_lon.is_finite() || !pole_lat.is_finite() || !central_rotated_lon.is_finite() {
                return None;
            }
            let pole_lat_c = pole_lat.clamp(-90.0, 90.0);
            if (90.0 - pole_lat_c).abs() < 1e-12 {
                let lon_r = normalize_lon_keep_180(lon_deg - pole_lon - central_rotated_lon);
                return Some([lon_r, lat_deg]);
            }
            let dlon = (lon_deg - pole_lon).to_radians();
            let lat = lat_deg.to_radians();
            let (sin_p, cos_p) = pole_lat_c.to_radians().sin_cos();
            let (sin_lat, cos_lat) = lat.sin_cos();
            let (sin_dlon, cos_dlon) = dlon.sin_cos();
            let x_g = cos_lat * cos_dlon;
            let y_g = cos_lat * sin_dlon;
            let z_g = sin_lat;
            let x_r = sin_p * x_g - cos_p * z_g;
            let y_r = y_g;
            let z_r = cos_p * x_g + sin_p * z_g;
            let lon_r = normalize_lon_keep_180(y_r.atan2(x_r).to_degrees() - central_rotated_lon);
            let lat_r = z_r.atan2(x_r.hypot(y_r)).to_degrees();
            Some([lon_r, lat_r])
        }
        GeoProjection::InterruptedGoodeHomolosine { center_lon } => {
            if !center_lon.is_finite() {
                return None;
            }
            let dlon_deg = normalize_lon_keep_180(lon_deg - center_lon);
            let (_, _, lon_m_deg) = goode_lobe(dlon_deg, lat_deg >= 0.0);
            Some(goode_project_lobe(dlon_deg, lat_deg, lon_m_deg))
        }
        GeoProjection::UTM { zone, southern } => {
            let lon0 = utm_central_meridian(zone);
            let dlon = normalize_lon_keep_180(lon_deg - lon0).to_radians();
            if dlon.abs() > FRAC_PI_2 + 1e-12 {
                return None;
            }
            let lat = lat_deg.to_radians();
            let b = lat.cos() * dlon.sin();
            let b_max = 85.0_f64.to_radians().sin();
            if b.abs() > b_max + 1e-12 {
                return None;
            }
            let x = UTM_K0 * b.clamp(-b_max, b_max).atanh();
            let false_northing = if southern { UTM_K0 * FRAC_PI_2 } else { 0.0 };
            let y = UTM_K0 * lat.sin().atan2(lat.cos() * dlon.cos()) + false_northing;
            Some([x, y])
        }
        GeoProjection::NearsidePerspective {
            center_lon,
            center_lat,
            satellite_height,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let (p, _) = geostationary_radius(satellite_height)?;
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let (s0, c0) = lat0.sin_cos();
            let (sl, cl) = lat.sin_cos();
            let cos_c = s0 * sl + c0 * cl * dlon.cos();
            if cos_c < (1.0 / p) - 1e-12 {
                return None;
            }
            let k = (p - 1.0) / (p - cos_c);
            let x = k * cl * dlon.sin();
            let y = k * (c0 * sl - s0 * cl * dlon.cos());
            Some([x, y])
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
        GeoProjection::Cassini {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            let b = (lat.cos() * dlon.sin()).clamp(-1.0, 1.0);
            let x = b.asin();
            let y = lat.sin().atan2(lat.cos() * dlon.cos()) - lat0;
            Some([x, y])
        }
        GeoProjection::Polyconic {
            center_lon,
            center_lat,
        } => {
            if !center_lon.is_finite() || !center_lat.is_finite() {
                return None;
            }
            let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
            let lat = lat_deg.to_radians();
            let lat0 = center_lat.clamp(-90.0, 90.0).to_radians();
            if lat.abs() < 1e-10 {
                Some([dlon, -lat0])
            } else {
                let (sl, cl) = lat.sin_cos();
                let cot = cl / sl;
                let e = dlon * sl;
                let x = cot * e.sin();
                let y = (lat - lat0) + cot * (1.0 - e.cos());
                Some([x, y])
            }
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
        GeoProjection::Healpix { center_lon } => {
            crate::extra_proj::healpix::forward(lon_deg, lat_deg, center_lon)
        }
        GeoProjection::Spilhaus => crate::extra_proj::spilhaus::forward(lon_deg, lat_deg),
        GeoProjection::ObliqueMercator {
            center_lon,
            center_lat,
            azimuth_deg,
        } => {
            let [x, y] = crate::extra_proj::oblique_mercator::forward(
                lon_deg,
                lat_deg,
                center_lon,
                center_lat,
                azimuth_deg,
            )?;
            let (sa, ca) = azimuth_deg.rem_euclid(360.0).to_radians().sin_cos();
            let v = -x * ca + y * sa;
            if v.abs() > oblique_mercator_v_max() + 1e-12 {
                return None;
            }
            Some([x, y])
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
        GeoProjection::Bonne {
            center_lon,
            std_parallel,
        } => crate::extra_proj::historic_and_presets::bonne_forward(
            lon_deg,
            lat_deg,
            center_lon,
            std_parallel,
        ),
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => crate::extra_proj::historic_and_presets::tpeqd_forward(
            lon_deg, lat_deg, lon1, lat1, lon2, lat2,
        ),
    }
}
