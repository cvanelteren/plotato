use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use super::spec::{CelestialFrame, WcsProjection, WcsSpec, transform_celestial_frame};

impl WcsSpec {
    /// Returns the parsed native celestial frame of this WCS.
    #[inline]
    pub fn celestial_frame(&self) -> CelestialFrame {
        CelestialFrame::parse(&self.frame)
    }

    /// Returns `true` when axis 0 should format as sexagesimal hours (`HHh MMm SSs`).
    #[inline]
    pub fn is_equatorial(&self) -> bool {
        self.celestial_frame().is_equatorial()
    }

    #[inline]
    fn cd_inverse(&self) -> Option<[[f64; 2]; 2]> {
        let a = self.cd[0][0];
        let b = self.cd[0][1];
        let c = self.cd[1][0];
        let d = self.cd[1][1];
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-24 {
            return None;
        }
        Some([[d / det, -b / det], [-c / det, a / det]])
    }

    /// Transform 0-indexed pixel `(px, py)` → native-frame celestial `(lon_deg, lat_deg)`.
    pub fn pixel_to_world(&self, px: f64, py: f64) -> Option<(f64, f64)> {
        if !px.is_finite() || !py.is_finite() {
            return None;
        }
        let u_raw = px - (self.crpix[0] - 1.0);
        let v_raw = py - (self.crpix[1] - 1.0);
        let (dx, dy) = match &self.sip {
            Some(sip) => sip.forward(u_raw, v_raw),
            None => (u_raw, v_raw),
        };
        let xi = self.cd[0][0] * dx + self.cd[0][1] * dy;
        let eta = self.cd[1][0] * dx + self.cd[1][1] * dy;
        if self.projection == WcsProjection::Ncp {
            return ncp_pixel_to_world(xi, eta, self.crval);
        }
        let (phi, theta) = deproject_native(self.projection, xi, eta)?;
        let (alpha, delta) = native_to_celestial(self.projection, phi, theta, self.crval);
        if alpha.is_finite() && delta.is_finite() {
            Some((alpha.rem_euclid(360.0), delta.clamp(-90.0, 90.0)))
        } else {
            None
        }
    }

    /// Transform native-frame celestial `(lon_deg, lat_deg)` → 0-indexed pixel `(px, py)`.
    pub fn world_to_pixel(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let inv = self.cd_inverse()?;
        let (xi, eta) = if self.projection == WcsProjection::Ncp {
            ncp_world_to_plane(lon_deg, lat_deg, self.crval)?
        } else {
            let (phi, theta) = celestial_to_native(self.projection, lon_deg, lat_deg, self.crval);
            project_native(self.projection, phi, theta)?
        };
        let dx = inv[0][0] * xi + inv[0][1] * eta;
        let dy = inv[1][0] * xi + inv[1][1] * eta;
        let (u_raw, v_raw) = match &self.sip {
            Some(sip) => sip.inverse(dx, dy),
            None => (dx, dy),
        };
        let px = u_raw + (self.crpix[0] - 1.0);
        let py = v_raw + (self.crpix[1] - 1.0);
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }

    /// Transform 0-indexed pixel `(px, py)` → celestial `(lon_deg, lat_deg)` in `target_frame`.
    pub fn pixel_to_world_in_frame(
        &self,
        px: f64,
        py: f64,
        target_frame: CelestialFrame,
    ) -> Option<(f64, f64)> {
        let (lon, lat) = self.pixel_to_world(px, py)?;
        Some(transform_celestial_frame(
            lon,
            lat,
            self.celestial_frame(),
            target_frame,
        ))
    }

    /// Transform celestial `(lon_deg, lat_deg)` in `source_frame` → 0-indexed pixel `(px, py)`.
    pub fn world_to_pixel_in_frame(
        &self,
        lon_deg: f64,
        lat_deg: f64,
        source_frame: CelestialFrame,
    ) -> Option<(f64, f64)> {
        let (native_lon, native_lat) =
            transform_celestial_frame(lon_deg, lat_deg, source_frame, self.celestial_frame());
        self.world_to_pixel(native_lon, native_lat)
    }

    /// Compute local angular scale in `deg/pixel` (mean) and local North direction vector
    /// `(nx_px, ny_px)` (unit vector in pixel space pointing toward increasing Dec/Lat).
    pub fn local_scale_and_north(&self, px: f64, py: f64) -> (f64, (f64, f64)) {
        let fallback_scale =
            ((self.cd[0][0].hypot(self.cd[1][0]) + self.cd[0][1].hypot(self.cd[1][1])) * 0.5)
                .max(1e-9);
        let Some((ra0, dec0)) = self.pixel_to_world(px, py) else {
            return (fallback_scale, (0.0, 1.0));
        };
        let step_deg = (fallback_scale * 5.0).clamp(1e-5, 0.5);
        let target_dec = if dec0 + step_deg < 89.9 {
            dec0 + step_deg
        } else {
            dec0 - step_deg
        };
        let sign = if target_dec >= dec0 { 1.0 } else { -1.0 };
        if let Some((px_n, py_n)) = self.world_to_pixel(ra0, target_dec) {
            let dx = (px_n - px) * sign;
            let dy = (py_n - py) * sign;
            let dist_px = dx.hypot(dy);
            if dist_px > 1e-9 && dist_px.is_finite() {
                let deg_per_px = step_deg / dist_px;
                return (deg_per_px, (dx / dist_px, dy / dist_px));
            }
        }
        (fallback_scale, (0.0, 1.0))
    }
}

pub(super) fn ncp_pixel_to_world(xi_deg: f64, eta_deg: f64, crval: [f64; 2]) -> Option<(f64, f64)> {
    let d0 = crval[1].to_radians();
    let sd0 = d0.sin();
    let cd0 = d0.cos();
    if sd0.abs() < 1e-6 {
        let (phi, theta) = deproject_native(WcsProjection::Sin, xi_deg, eta_deg)?;
        return Some(native_to_celestial(WcsProjection::Sin, phi, theta, crval));
    }
    let x = xi_deg.to_radians();
    let y = eta_deg.to_radians();
    let term = cd0 - y * sd0;
    let da = x.atan2(term);
    let cos_d = x.hypot(term);
    if cos_d > 1.0 + 1e-9 {
        return None;
    }
    let mut delta = cos_d.min(1.0).acos();
    if d0 < 0.0 {
        delta = -delta;
    }
    let alpha = (crval[0] + da.to_degrees()).rem_euclid(360.0);
    Some((alpha, delta.to_degrees()))
}

pub(super) fn ncp_world_to_plane(
    lon_deg: f64,
    lat_deg: f64,
    crval: [f64; 2],
) -> Option<(f64, f64)> {
    let d0 = crval[1].to_radians();
    let sd0 = d0.sin();
    let cd0 = d0.cos();
    if sd0.abs() < 1e-6 {
        let (phi, theta) = celestial_to_native(WcsProjection::Sin, lon_deg, lat_deg, crval);
        return project_native(WcsProjection::Sin, phi, theta);
    }
    let d = lat_deg.to_radians();
    let da = (lon_deg - crval[0]).to_radians();
    let x = d.cos() * da.sin();
    let y = (cd0 - d.cos() * da.cos()) / sd0;
    Some((x.to_degrees(), y.to_degrees()))
}

/// Deproject intermediate world plane `(xi, eta)` (degrees) → native spherical `(phi, theta)` (radians).
fn deproject_native(proj: WcsProjection, xi_deg: f64, eta_deg: f64) -> Option<(f64, f64)> {
    match proj {
        WcsProjection::Tan => {
            let r_deg = xi_deg.hypot(eta_deg);
            let phi = if r_deg < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = if r_deg < 1e-15 {
                FRAC_PI_2
            } else {
                (180.0 / (PI * r_deg)).atan()
            };
            Some((phi, theta))
        }
        WcsProjection::Sin | WcsProjection::Ncp => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            if r_rad > 1.0 + 1e-12 {
                return None;
            }
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = r_rad.min(1.0).acos();
            Some((phi, theta))
        }
        WcsProjection::Arc => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            if r_rad > PI + 1e-12 {
                return None;
            }
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = FRAC_PI_2 - r_rad;
            Some((phi, theta))
        }
        WcsProjection::Stg => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = FRAC_PI_2 - 2.0 * (0.5 * r_rad).atan();
            Some((phi, theta))
        }
        WcsProjection::Zea => {
            let r_rad = xi_deg.hypot(eta_deg).to_radians();
            if r_rad > 2.0 + 1e-12 {
                return None;
            }
            let phi = if r_rad < 1e-15 {
                0.0
            } else {
                xi_deg.atan2(-eta_deg)
            };
            let theta = FRAC_PI_2 - 2.0 * (0.5 * r_rad).min(1.0).asin();
            Some((phi, theta))
        }
        WcsProjection::Car => {
            if xi_deg.abs() > 180.0 + 1e-9 || eta_deg.abs() > 90.0 + 1e-9 {
                return None;
            }
            Some((xi_deg.to_radians(), eta_deg.to_radians()))
        }
        WcsProjection::Mer => {
            if xi_deg.abs() > 180.0 + 1e-9 {
                return None;
            }
            let phi = xi_deg.to_radians();
            let theta = 2.0 * eta_deg.to_radians().exp().atan() - FRAC_PI_2;
            Some((phi, theta))
        }
        WcsProjection::Cea => {
            if xi_deg.abs() > 180.0 + 1e-9 {
                return None;
            }
            let s = eta_deg.to_radians();
            if s.abs() > 1.0 + 1e-12 {
                return None;
            }
            Some((xi_deg.to_radians(), s.clamp(-1.0, 1.0).asin()))
        }
        WcsProjection::Sfl => {
            if eta_deg.abs() > 90.0 + 1e-9 {
                return None;
            }
            let theta = eta_deg.to_radians();
            let cos_t = theta.cos();
            let phi = if cos_t.abs() < 1e-12 {
                0.0
            } else {
                xi_deg.to_radians() / cos_t
            };
            if phi.abs() > PI + 1e-9 {
                return None;
            }
            Some((phi, theta))
        }
        WcsProjection::Par => {
            let s = eta_deg / 180.0;
            if s.abs() > 0.5 + 1e-12 {
                return None;
            }
            let theta = 3.0 * s.clamp(-0.5, 0.5).asin();
            let denom = 2.0 * (2.0 * theta / 3.0).cos() - 1.0;
            let phi = if denom.abs() < 1e-12 {
                0.0
            } else {
                xi_deg.to_radians() / denom
            };
            if phi.abs() > PI + 1e-9 {
                return None;
            }
            Some((phi, theta))
        }
        WcsProjection::Cyp => {
            if xi_deg.abs() > 180.0 + 1e-9 {
                return None;
            }
            let phi = xi_deg.to_radians();
            let theta = 2.0 * (0.5 * eta_deg.to_radians()).atan();
            Some((phi, theta))
        }
        WcsProjection::Ait => {
            let x = xi_deg.to_radians();
            let y = eta_deg.to_radians();
            let z2 = 1.0 - (x / 4.0).powi(2) - (y / 2.0).powi(2);
            if z2 < 0.5 - 1e-12 {
                return None;
            }
            let z = z2.max(0.0).sqrt();
            let phi = 2.0 * (z * x / 2.0).atan2(2.0 * z * z - 1.0);
            let sin_t = (y * z).clamp(-1.0, 1.0);
            Some((phi, sin_t.asin()))
        }
        WcsProjection::Mol => {
            let x = xi_deg.to_radians();
            let y = eta_deg.to_radians();
            let r2 = 2.0_f64.sqrt();
            let s = y / r2;
            if s.abs() > 1.0 + 1e-12 {
                return None;
            }
            let gamma = s.clamp(-1.0, 1.0).asin();
            let cos_g = gamma.cos();
            let sin_t = ((2.0 * gamma + (2.0 * gamma).sin()) / PI).clamp(-1.0, 1.0);
            let phi = if cos_g.abs() < 1e-12 {
                0.0
            } else {
                (PI * x) / (2.0 * r2 * cos_g)
            };
            if phi.abs() > PI + 1e-9 {
                return None;
            }
            Some((phi, sin_t.asin()))
        }
    }
}

pub(super) fn wrap_pi(mut p: f64) -> f64 {
    while p > PI {
        p -= 2.0 * PI;
    }
    while p <= -PI {
        p += 2.0 * PI;
    }
    p
}

/// Project native spherical `(phi, theta)` (radians) → intermediate world `(xi, eta)` (degrees).
fn project_native(proj: WcsProjection, phi: f64, theta: f64) -> Option<(f64, f64)> {
    match proj {
        WcsProjection::Tan => {
            let sin_t = theta.sin();
            if sin_t <= 1e-6 {
                return None;
            }
            let r_deg = (180.0 / PI) * theta.cos() / sin_t;
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Sin | WcsProjection::Ncp => {
            if theta < -1e-9 {
                return None;
            }
            let r_deg = (180.0 / PI) * theta.cos();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Arc => {
            let r_deg = (FRAC_PI_2 - theta).to_degrees();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Stg => {
            let half = 0.5 * (FRAC_PI_2 - theta);
            if half.cos().abs() < 1e-6 {
                return None;
            }
            let r_deg = (360.0 / PI) * half.tan();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Zea => {
            let half = 0.5 * (FRAC_PI_2 - theta);
            let r_deg = (360.0 / PI) * half.sin();
            Some((r_deg * phi.sin(), -r_deg * phi.cos()))
        }
        WcsProjection::Car => Some((wrap_pi(phi).to_degrees(), theta.to_degrees())),
        WcsProjection::Mer => {
            let t = theta.clamp(-89.5_f64.to_radians(), 89.5_f64.to_radians());
            let eta_rad = (FRAC_PI_4 + 0.5 * t).tan().ln();
            Some((wrap_pi(phi).to_degrees(), eta_rad.to_degrees()))
        }
        WcsProjection::Cea => Some((wrap_pi(phi).to_degrees(), theta.sin().to_degrees())),
        WcsProjection::Sfl => {
            let p = wrap_pi(phi);
            Some(((p * theta.cos()).to_degrees(), theta.to_degrees()))
        }
        WcsProjection::Par => {
            let p = wrap_pi(phi);
            let xi_deg = p.to_degrees() * (2.0 * (2.0 * theta / 3.0).cos() - 1.0);
            let eta_deg = 180.0 * (theta / 3.0).sin();
            Some((xi_deg, eta_deg))
        }
        WcsProjection::Cyp => {
            let p = wrap_pi(phi);
            let eta_rad = 2.0 * (0.5 * theta).tan();
            Some((p.to_degrees(), eta_rad.to_degrees()))
        }
        WcsProjection::Ait => {
            let p = wrap_pi(phi);
            let half_p = 0.5 * p;
            let cos_t = theta.cos();
            let denom = (1.0 + cos_t * half_p.cos()).max(1e-12).sqrt();
            let gamma = (180.0 / PI) * (2.0_f64.sqrt() / denom);
            Some((2.0 * gamma * cos_t * half_p.sin(), gamma * theta.sin()))
        }
        WcsProjection::Mol => {
            let p = wrap_pi(phi);
            let target = PI * theta.sin();
            let mut g = theta;
            for _ in 0..8 {
                let f = 2.0 * g + (2.0 * g).sin() - target;
                let df = 2.0 + 2.0 * (2.0 * g).cos();
                if df.abs() < 1e-12 {
                    break;
                }
                let step = f / df;
                g -= step;
                if step.abs() < 1e-12 {
                    break;
                }
            }
            let r2 = 2.0_f64.sqrt();
            let xi_rad = (2.0 * r2 / PI) * p * g.cos();
            let eta_rad = r2 * g.sin();
            Some((xi_rad.to_degrees(), eta_rad.to_degrees()))
        }
    }
}

/// FITS Paper II spherical rotation: native `(phi, theta)` (rad) → celestial `(alpha, delta)` (deg).
fn native_to_celestial(proj: WcsProjection, phi: f64, theta: f64, crval: [f64; 2]) -> (f64, f64) {
    let a0 = crval[0].to_radians();
    let d0 = crval[1].to_radians();
    if proj.is_zenithal() {
        let (st, ct) = theta.sin_cos();
        let (sd0, cd0) = d0.sin_cos();
        let (sp, cp) = phi.sin_cos();
        let sin_d = (st * sd0 - ct * cd0 * cp).clamp(-1.0, 1.0);
        let delta = sin_d.asin();
        let num = ct * sp;
        let den = st * cd0 + ct * sd0 * cp;
        let alpha = a0 + num.atan2(den);
        (alpha.to_degrees().rem_euclid(360.0), delta.to_degrees())
    } else {
        if d0.abs() < 1e-12 {
            return (
                (a0 + phi).to_degrees().rem_euclid(360.0),
                theta.to_degrees(),
            );
        }
        let (phi_p, alpha_p) = if d0 >= 0.0 { (0.0, a0 + PI) } else { (PI, a0) };
        let delta_p = FRAC_PI_2 - d0.abs();
        let (st, ct) = theta.sin_cos();
        let (sdp, cdp) = delta_p.sin_cos();
        let dphi = phi - phi_p;
        let (sp, cp) = dphi.sin_cos();
        let sin_d = (st * sdp + ct * cdp * cp).clamp(-1.0, 1.0);
        let delta = sin_d.asin();
        let alpha = alpha_p + (-ct * sp).atan2(st * cdp - ct * sdp * cp);
        (alpha.to_degrees().rem_euclid(360.0), delta.to_degrees())
    }
}

/// FITS Paper II inverse spherical rotation: celestial `(alpha, delta)` (deg) → native `(phi, theta)` (rad).
pub(super) fn celestial_to_native(
    proj: WcsProjection,
    alpha_deg: f64,
    delta_deg: f64,
    crval: [f64; 2],
) -> (f64, f64) {
    let a = alpha_deg.to_radians();
    let d = delta_deg.to_radians();
    let a0 = crval[0].to_radians();
    let d0 = crval[1].to_radians();
    if proj.is_zenithal() {
        let (sd, cd) = d.sin_cos();
        let (sd0, cd0) = d0.sin_cos();
        let da = a - a0;
        let (sda, cda) = da.sin_cos();
        let sin_t = (sd * sd0 + cd * cd0 * cda).clamp(-1.0, 1.0);
        let theta = sin_t.asin();
        let phi = PI + (-cd * sda).atan2(sd * cd0 - cd * sd0 * cda);
        (phi, theta)
    } else {
        if d0.abs() < 1e-12 {
            return (a - a0, d);
        }
        let (phi_p, alpha_p) = if d0 >= 0.0 { (0.0, a0 + PI) } else { (PI, a0) };
        let delta_p = FRAC_PI_2 - d0.abs();
        let (sd, cd) = d.sin_cos();
        let (sdp, cdp) = delta_p.sin_cos();
        let da = a - alpha_p;
        let (sda, cda) = da.sin_cos();
        let sin_t = (sd * sdp + cd * cdp * cda).clamp(-1.0, 1.0);
        let theta = sin_t.asin();
        let phi = phi_p + (-cd * sda).atan2(sd * cdp - cd * sdp * cda);
        (phi, theta)
    }
}
