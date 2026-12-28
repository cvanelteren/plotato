//! Precomputed projection state (`PreparedProjection`) that hoists projection-invariant
//! constants and latitude-row invariants out of hot polygon, polyline, and grid loops
//! while producing bit-identical coordinates to [`crate::project_lonlat_shifted`].

use super::super::*;
use super::project_lonlat;

#[derive(Debug, Clone, Copy)]
pub(super) enum PreparedKind {
    PlateCarree,
    Mercator,
    Robinson,
    Mollweide,
    EqualEarth,
    Sinusoidal,
    Hammer,
    Aitoff,
    EckertIV {
        c_x: f64,
        c_y: f64,
    },
    Orthographic {
        lon0: f64,
        sin_lat0: f64,
        cos_lat0: f64,
    },
    Laea {
        center_lon: f64,
        sin_lat0: f64,
        cos_lat0: f64,
    },
    Aeqd {
        center_lon: f64,
        sin_lat0: f64,
        cos_lat0: f64,
    },
    Stereographic {
        center_lon: f64,
        sin_lat0: f64,
        cos_lat0: f64,
    },
    Gnomonic {
        center_lon: f64,
        sin_lat0: f64,
        cos_lat0: f64,
    },
    Geostationary {
        center_lon: f64,
        p: f64,
        min_cos_c: f64,
    },
    NearsidePerspective {
        center_lon: f64,
        sin_lat0: f64,
        cos_lat0: f64,
        p: f64,
        min_cos_c: f64,
    },
    LccCyl {
        center_lon: f64,
        y0: f64,
    },
    LccConic {
        center_lon: f64,
        n: f64,
        f: f64,
        rho0: f64,
    },
    AlbersCyl {
        center_lon: f64,
        cos_phi1: f64,
        sin_phi0: f64,
    },
    AlbersConic {
        center_lon: f64,
        n: f64,
        c: f64,
        rho0: f64,
    },
    EqdcCyl {
        center_lon: f64,
        cos_phi1: f64,
        phi0: f64,
    },
    EqdcConic {
        center_lon: f64,
        n: f64,
        g: f64,
        rho0: f64,
    },
    Invalid,
    Fallback(GeoProjection),
}

/// Precomputed forward projection state for fast repeated projection of points, polylines,
/// polygons, and rectilinear grids.
#[derive(Debug, Clone, Copy)]
pub struct PreparedProjection {
    proj: GeoProjection,
    shift_lon: f64,
    valid: bool,
    kind: PreparedKind,
}

impl PreparedProjection {
    /// Prepare `proj` with optional global `center_lon` shift once before projecting a batch.
    pub fn new(proj: GeoProjection, center_lon: f64) -> Self {
        if !center_lon.is_finite() {
            return Self {
                proj,
                shift_lon: 0.0,
                valid: false,
                kind: PreparedKind::Invalid,
            };
        }
        let shift_lon = if proj.has_own_center_lon() {
            0.0
        } else {
            center_lon
        };
        let kind = match proj {
            GeoProjection::PlateCarree => PreparedKind::PlateCarree,
            GeoProjection::Mercator => PreparedKind::Mercator,
            GeoProjection::Robinson => PreparedKind::Robinson,
            GeoProjection::Mollweide => PreparedKind::Mollweide,
            GeoProjection::EqualEarth => PreparedKind::EqualEarth,
            GeoProjection::Sinusoidal => PreparedKind::Sinusoidal,
            GeoProjection::Hammer => PreparedKind::Hammer,
            GeoProjection::Aitoff => PreparedKind::Aitoff,
            GeoProjection::EckertIV => PreparedKind::EckertIV {
                c_x: 2.0 / (PI * (4.0 + PI)).sqrt(),
                c_y: 2.0 * (PI / (4.0 + PI)).sqrt(),
            },
            GeoProjection::Orthographic {
                center_lon: cl,
                center_lat: ca,
            } => {
                if !cl.is_finite() || !ca.is_finite() {
                    PreparedKind::Invalid
                } else {
                    let lat0 = ca.clamp(-90.0, 90.0).to_radians();
                    PreparedKind::Orthographic {
                        lon0: cl.to_radians(),
                        sin_lat0: lat0.sin(),
                        cos_lat0: lat0.cos(),
                    }
                }
            }
            GeoProjection::LambertAzimuthalEqualArea {
                center_lon: cl,
                center_lat: ca,
            } => {
                if !cl.is_finite() || !ca.is_finite() {
                    PreparedKind::Invalid
                } else {
                    let lat0 = ca.clamp(-90.0, 90.0).to_radians();
                    PreparedKind::Laea {
                        center_lon: cl,
                        sin_lat0: lat0.sin(),
                        cos_lat0: lat0.cos(),
                    }
                }
            }
            GeoProjection::AzimuthalEquidistant {
                center_lon: cl,
                center_lat: ca,
            } => {
                if !cl.is_finite() || !ca.is_finite() {
                    PreparedKind::Invalid
                } else {
                    let lat0 = ca.clamp(-90.0, 90.0).to_radians();
                    PreparedKind::Aeqd {
                        center_lon: cl,
                        sin_lat0: lat0.sin(),
                        cos_lat0: lat0.cos(),
                    }
                }
            }
            GeoProjection::Stereographic {
                center_lon: cl,
                center_lat: ca,
            } => {
                if !cl.is_finite() || !ca.is_finite() {
                    PreparedKind::Invalid
                } else {
                    let lat0 = ca.clamp(-90.0, 90.0).to_radians();
                    PreparedKind::Stereographic {
                        center_lon: cl,
                        sin_lat0: lat0.sin(),
                        cos_lat0: lat0.cos(),
                    }
                }
            }
            GeoProjection::Gnomonic {
                center_lon: cl,
                center_lat: ca,
            } => {
                if !cl.is_finite() || !ca.is_finite() {
                    PreparedKind::Invalid
                } else {
                    let lat0 = ca.clamp(-90.0, 90.0).to_radians();
                    PreparedKind::Gnomonic {
                        center_lon: cl,
                        sin_lat0: lat0.sin(),
                        cos_lat0: lat0.cos(),
                    }
                }
            }
            GeoProjection::Geostationary {
                center_lon: cl,
                satellite_height,
            } => {
                if !cl.is_finite() {
                    PreparedKind::Invalid
                } else if let Some((p, _)) = geostationary_radius(satellite_height) {
                    PreparedKind::Geostationary {
                        center_lon: cl,
                        p,
                        min_cos_c: (1.0 / p) - 1e-12,
                    }
                } else {
                    PreparedKind::Invalid
                }
            }
            GeoProjection::NearsidePerspective {
                center_lon: cl,
                center_lat: ca,
                satellite_height,
            } => {
                if !cl.is_finite() || !ca.is_finite() {
                    PreparedKind::Invalid
                } else if let Some((p, _)) = geostationary_radius(satellite_height) {
                    let lat0 = ca.clamp(-90.0, 90.0).to_radians();
                    let (sin_lat0, cos_lat0) = lat0.sin_cos();
                    PreparedKind::NearsidePerspective {
                        center_lon: cl,
                        sin_lat0,
                        cos_lat0,
                        p,
                        min_cos_c: (1.0 / p) - 1e-12,
                    }
                } else {
                    PreparedKind::Invalid
                }
            }
            GeoProjection::LambertConformal {
                center_lon: cl,
                center_lat: ca,
                std_parallels,
            } => {
                if !cl.is_finite() {
                    PreparedKind::Invalid
                } else {
                    match lcc_params(ca, std_parallels) {
                        Some(LccParams::Cylindrical { phi0 }) => PreparedKind::LccCyl {
                            center_lon: cl,
                            y0: (FRAC_PI_4 + 0.5 * phi0).tan().ln(),
                        },
                        Some(LccParams::Conic { n, f, rho0 }) => PreparedKind::LccConic {
                            center_lon: cl,
                            n,
                            f,
                            rho0,
                        },
                        None => PreparedKind::Invalid,
                    }
                }
            }
            GeoProjection::AlbersEqualArea {
                center_lon: cl,
                center_lat: ca,
                std_parallels,
            } => {
                if !cl.is_finite() {
                    PreparedKind::Invalid
                } else {
                    match albers_params(ca, std_parallels) {
                        Some(AlbersParams::Cylindrical { cos_phi1, sin_phi0 }) => {
                            PreparedKind::AlbersCyl {
                                center_lon: cl,
                                cos_phi1,
                                sin_phi0,
                            }
                        }
                        Some(AlbersParams::Conic { n, c, rho0 }) => PreparedKind::AlbersConic {
                            center_lon: cl,
                            n,
                            c,
                            rho0,
                        },
                        None => PreparedKind::Invalid,
                    }
                }
            }
            GeoProjection::EquidistantConic {
                center_lon: cl,
                center_lat: ca,
                std_parallels,
            } => {
                if !cl.is_finite() {
                    PreparedKind::Invalid
                } else {
                    match eqdc_params(ca, std_parallels) {
                        Some(EqdcParams::Cylindrical { cos_phi1, phi0 }) => PreparedKind::EqdcCyl {
                            center_lon: cl,
                            cos_phi1,
                            phi0,
                        },
                        Some(EqdcParams::Conic { n, g, rho0 }) => PreparedKind::EqdcConic {
                            center_lon: cl,
                            n,
                            g,
                            rho0,
                        },
                        None => PreparedKind::Invalid,
                    }
                }
            }
            other => PreparedKind::Fallback(other),
        };
        Self {
            proj,
            shift_lon,
            valid: !matches!(kind, PreparedKind::Invalid),
            kind,
        }
    }

    /// Return the underlying [`GeoProjection`].
    #[inline]
    pub fn projection(&self) -> GeoProjection {
        self.proj
    }

    #[inline]
    pub(super) fn is_valid(&self) -> bool {
        self.valid
    }

    #[inline]
    pub(super) fn kind(&self) -> PreparedKind {
        self.kind
    }

    #[inline]
    pub(super) fn shifted_lon(&self, lon_deg: f64) -> f64 {
        if self.shift_lon == 0.0 {
            lon_deg
        } else {
            normalize_lon_keep_180(lon_deg - self.shift_lon)
        }
    }

    /// Project a single `(lon_deg, lat_deg)` point using precomputed projection constants.
    #[inline]
    pub fn project(&self, lon_deg: f64, lat_deg: f64) -> Option<[f64; 2]> {
        if !self.valid || !lon_deg.is_finite() || !lat_deg.is_finite() {
            return None;
        }
        let lat_deg = lat_deg.clamp(-90.0, 90.0);
        match self.kind {
            PreparedKind::PlateCarree => {
                let lon = normalize_lon_keep_180(self.shifted_lon(lon_deg));
                Some([lon, lat_deg])
            }
            PreparedKind::Mercator => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
                let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln();
                Some([lon_rad, y])
            }
            PreparedKind::Robinson => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                let (xf, yf) = robinson_interp_xy(lat_deg.abs());
                let x = ROBINSON_FXC * lon_rad * xf;
                let y = if lat_deg == 0.0 {
                    0.0
                } else {
                    ROBINSON_FYC * lat_deg.signum() * yf
                };
                Some([x, y])
            }
            PreparedKind::Mollweide => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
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
            PreparedKind::EqualEarth => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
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
            PreparedKind::Sinusoidal => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                let lat_rad = lat_deg.to_radians();
                Some([lon_rad * lat_rad.cos(), lat_rad])
            }
            PreparedKind::Hammer => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                let lat_rad = lat_deg.to_radians();
                let half = 0.5 * lon_rad;
                let cos_lat = lat_rad.cos();
                let denom = (1.0 + cos_lat * half.cos()).max(1e-12).sqrt();
                let x = 2.0 * SQRT_2 * cos_lat * half.sin() / denom;
                let y = SQRT_2 * lat_rad.sin() / denom;
                Some([x, y])
            }
            PreparedKind::Aitoff => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                let lat_rad = lat_deg.to_radians();
                let half = 0.5 * lon_rad;
                let cos_lat = lat_rad.cos();
                let alpha = (cos_lat * half.cos()).clamp(-1.0, 1.0).acos();
                let sinc = if alpha.abs() < 1e-12 {
                    1.0
                } else {
                    alpha.sin() / alpha
                };
                let x = 2.0 * cos_lat * half.sin() / sinc;
                let y = lat_rad.sin() / sinc;
                Some([x, y])
            }
            PreparedKind::EckertIV { c_x, c_y } => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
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
                Some([c_x * lon_rad * (1.0 + th.cos()), c_y * th.sin()])
            }
            PreparedKind::Orthographic {
                lon0,
                sin_lat0,
                cos_lat0,
            } => {
                let lon = lon_deg.to_radians();
                let lat = lat_deg.to_radians();
                let dlon = lon - lon0;
                let sin_lat = lat.sin();
                let cos_lat = lat.cos();
                let cos_dlon = dlon.cos();
                let cos_c = sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon;
                if cos_c < -1e-12 {
                    return None;
                }
                let x = cos_lat * dlon.sin();
                let y = cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon;
                Some([x, y])
            }
            PreparedKind::Laea {
                center_lon,
                sin_lat0,
                cos_lat0,
            } => {
                let lat = lat_deg.to_radians();
                let dlon = (lon_deg - center_lon).to_radians();
                let sin_lat = lat.sin();
                let cos_lat = lat.cos();
                let cos_dlon = dlon.cos();
                let d = 1.0 + sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon;
                if d < 1e-10 {
                    return None;
                }
                let k = (2.0 / d).sqrt();
                let x = k * cos_lat * dlon.sin();
                let y = k * (cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon);
                Some([x, y])
            }
            PreparedKind::Aeqd {
                center_lon,
                sin_lat0,
                cos_lat0,
            } => {
                let lat = lat_deg.to_radians();
                let dlon = (lon_deg - center_lon).to_radians();
                let sin_lat = lat.sin();
                let cos_lat = lat.cos();
                let cos_dlon = dlon.cos();
                let cos_c = (sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon).clamp(-1.0, 1.0);
                let c = cos_c.acos();
                if c > PI - 1e-7 {
                    return None;
                }
                let k = if c < 1e-12 { 1.0 } else { c / c.sin() };
                let x = k * cos_lat * dlon.sin();
                let y = k * (cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon);
                Some([x, y])
            }
            PreparedKind::Stereographic {
                center_lon,
                sin_lat0,
                cos_lat0,
            } => {
                let lat = lat_deg.to_radians();
                let dlon = (lon_deg - center_lon).to_radians();
                let sin_lat = lat.sin();
                let cos_lat = lat.cos();
                let cos_dlon = dlon.cos();
                let cos_c = sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon;
                if cos_c < -1e-12 {
                    return None;
                }
                let k = 2.0 / (1.0 + cos_c);
                let x = k * cos_lat * dlon.sin();
                let y = k * (cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon);
                Some([x, y])
            }
            PreparedKind::Gnomonic {
                center_lon,
                sin_lat0,
                cos_lat0,
            } => {
                let lat = lat_deg.to_radians();
                let dlon = (lon_deg - center_lon).to_radians();
                let sin_lat = lat.sin();
                let cos_lat = lat.cos();
                let cos_dlon = dlon.cos();
                let cos_c = sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon;
                if cos_c < 0.5 - 1e-12 {
                    return None;
                }
                let k = 1.0 / cos_c;
                let x = k * cos_lat * dlon.sin();
                let y = k * (cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon);
                Some([x, y])
            }
            PreparedKind::Geostationary {
                center_lon,
                p,
                min_cos_c,
            } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat = lat_deg.to_radians();
                let cos_lat = lat.cos();
                let cos_c = cos_lat * dlon.cos();
                if cos_c < min_cos_c {
                    return None;
                }
                let k = (p - 1.0) / (p - cos_c);
                Some([k * cos_lat * dlon.sin(), k * lat.sin()])
            }
            PreparedKind::NearsidePerspective {
                center_lon,
                sin_lat0,
                cos_lat0,
                p,
                min_cos_c,
            } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat = lat_deg.to_radians();
                let (sl, cl) = lat.sin_cos();
                let cos_dlon = dlon.cos();
                let cos_c = sin_lat0 * sl + cos_lat0 * cl * cos_dlon;
                if cos_c < min_cos_c {
                    return None;
                }
                let k = (p - 1.0) / (p - cos_c);
                Some([
                    k * cl * dlon.sin(),
                    k * (cos_lat0 * sl - sin_lat0 * cl * cos_dlon),
                ])
            }
            PreparedKind::LccCyl { center_lon, y0 } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat_rad = lat_deg.clamp(-85.0, 85.0).to_radians();
                let y = (FRAC_PI_4 + 0.5 * lat_rad).tan().ln() - y0;
                Some([dlon, y])
            }
            PreparedKind::LccConic {
                center_lon,
                n,
                f,
                rho0,
            } => {
                if (n > 0.0 && lat_deg < -75.0) || (n < 0.0 && lat_deg > 75.0) {
                    return None;
                }
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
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
            PreparedKind::AlbersCyl {
                center_lon,
                cos_phi1,
                sin_phi0,
            } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat_rad = lat_deg.to_radians();
                Some([dlon * cos_phi1, (lat_rad.sin() - sin_phi0) / cos_phi1])
            }
            PreparedKind::AlbersConic {
                center_lon,
                n,
                c,
                rho0,
            } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat_rad = lat_deg.to_radians();
                let rho = (c - 2.0 * n * lat_rad.sin()).max(0.0).sqrt() / n;
                let theta = n * dlon;
                Some([rho * theta.sin(), rho0 - rho * theta.cos()])
            }
            PreparedKind::EqdcCyl {
                center_lon,
                cos_phi1,
                phi0,
            } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat_rad = lat_deg.to_radians();
                Some([dlon * cos_phi1, lat_rad - phi0])
            }
            PreparedKind::EqdcConic {
                center_lon,
                n,
                g,
                rho0,
            } => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let lat_rad = lat_deg.to_radians();
                let rho = g - lat_rad;
                let theta = n * dlon;
                Some([rho * theta.sin(), rho0 - rho * theta.cos()])
            }
            PreparedKind::Invalid => None,
            PreparedKind::Fallback(proj) => {
                project_lonlat(self.shifted_lon(lon_deg), lat_deg, proj)
            }
        }
    }
}
