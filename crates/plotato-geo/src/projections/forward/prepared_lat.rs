//! Latitude-row precomputation for rectilinear lat/lon grid projection via [`PreparedProjection`].

use super::super::*;
use super::prepared::{PreparedKind, PreparedProjection};

/// Precomputed latitude-row state for rectilinear lat/lon grid projection.
#[derive(Debug, Clone, Copy)]
pub struct PreparedLat {
    lat_deg: f64,
    kind: PreparedLatKind,
}

#[derive(Debug, Clone, Copy)]
enum PreparedLatKind {
    Direct,
    Mercator { y: f64 },
    Robinson { xf: f64, y: f64 },
    Mollweide { cos_theta: f64, y: f64 },
    EqualEarth { cos_theta: f64, denom: f64, y: f64 },
    Sinusoidal { cos_lat: f64, lat_rad: f64 },
    Orthographic { sin_lat: f64, cos_lat: f64 },
    LccConic { rho: f64 },
    AlbersConic { rho: f64 },
}

impl PreparedProjection {
    /// Precompute latitude-dependent terms once for a full row of constant `lat_deg`.
    #[inline]
    pub fn prepare_lat(&self, lat_deg: f64) -> Option<PreparedLat> {
        if !self.is_valid() || !lat_deg.is_finite() {
            return None;
        }
        let lat_c = lat_deg.clamp(-90.0, 90.0);
        let kind = match self.kind() {
            PreparedKind::Mercator => {
                let lat_rad = lat_c.clamp(-85.0, 85.0).to_radians();
                PreparedLatKind::Mercator {
                    y: (FRAC_PI_4 + 0.5 * lat_rad).tan().ln(),
                }
            }
            PreparedKind::Robinson => {
                let (xf, yf) = robinson_interp_xy(lat_c.abs());
                let y = if lat_c == 0.0 {
                    0.0
                } else {
                    ROBINSON_FYC * lat_c.signum() * yf
                };
                PreparedLatKind::Robinson { xf, y }
            }
            PreparedKind::Mollweide => {
                let theta = mollweide_theta(lat_c.to_radians());
                let cos_theta = if lat_c.abs() >= 90.0 - 1e-12 {
                    0.0
                } else {
                    theta.cos()
                };
                PreparedLatKind::Mollweide {
                    cos_theta,
                    y: SQRT_2 * theta.sin(),
                }
            }
            PreparedKind::EqualEarth => {
                let lat_rad = lat_c.to_radians();
                let sin_theta = (SQRT_3 * 0.5 * lat_rad.sin()).clamp(-1.0, 1.0);
                let theta = sin_theta.asin();
                let t2 = theta * theta;
                let t6 = t2 * t2 * t2;
                let denom = 3.0
                    * (EQUAL_EARTH_A1
                        + 3.0 * EQUAL_EARTH_A2 * t2
                        + t6 * (7.0 * EQUAL_EARTH_A3 + 9.0 * EQUAL_EARTH_A4 * t2));
                PreparedLatKind::EqualEarth {
                    cos_theta: theta.cos(),
                    denom,
                    y: equal_earth_y(theta),
                }
            }
            PreparedKind::Sinusoidal => {
                let lat_rad = lat_c.to_radians();
                PreparedLatKind::Sinusoidal {
                    cos_lat: lat_rad.cos(),
                    lat_rad,
                }
            }
            PreparedKind::Orthographic { .. } => {
                let lat = lat_c.to_radians();
                PreparedLatKind::Orthographic {
                    sin_lat: lat.sin(),
                    cos_lat: lat.cos(),
                }
            }
            PreparedKind::LccConic { n, f, .. } => {
                if (n > 0.0 && lat_c < -75.0) || (n < 0.0 && lat_c > 75.0) {
                    return None;
                }
                let rho = if (n > 0.0 && lat_c >= 90.0 - 1e-9) || (n < 0.0 && lat_c <= -90.0 + 1e-9)
                {
                    0.0
                } else {
                    let lat_rad = lat_c.to_radians();
                    f / (FRAC_PI_4 + 0.5 * lat_rad).tan().powf(n)
                };
                PreparedLatKind::LccConic { rho }
            }
            PreparedKind::AlbersConic { n, c, .. } => {
                let lat_rad = lat_c.to_radians();
                let rho = (c - 2.0 * n * lat_rad.sin()).max(0.0).sqrt() / n;
                PreparedLatKind::AlbersConic { rho }
            }
            _ => PreparedLatKind::Direct,
        };
        Some(PreparedLat {
            lat_deg: lat_c,
            kind,
        })
    }

    /// Project a longitude along a precomputed latitude row (`prepare_lat`).
    #[inline]
    pub fn project_at_lat(&self, lon_deg: f64, row: &PreparedLat) -> Option<[f64; 2]> {
        if !lon_deg.is_finite() {
            return None;
        }
        match (self.kind(), row.kind) {
            (PreparedKind::Mercator, PreparedLatKind::Mercator { y }) => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                Some([lon_rad, y])
            }
            (PreparedKind::Robinson, PreparedLatKind::Robinson { xf, y }) => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                Some([ROBINSON_FXC * lon_rad * xf, y])
            }
            (PreparedKind::Mollweide, PreparedLatKind::Mollweide { cos_theta, y }) => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                Some([(2.0 * SQRT_2 / PI) * lon_rad * cos_theta, y])
            }
            (
                PreparedKind::EqualEarth,
                PreparedLatKind::EqualEarth {
                    cos_theta,
                    denom,
                    y,
                },
            ) => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                Some([(2.0 * SQRT_3 * lon_rad * cos_theta) / denom, y])
            }
            (PreparedKind::Sinusoidal, PreparedLatKind::Sinusoidal { cos_lat, lat_rad }) => {
                let lon_rad = normalize_lon_keep_180(self.shifted_lon(lon_deg)).to_radians();
                Some([lon_rad * cos_lat, lat_rad])
            }
            (
                PreparedKind::Orthographic {
                    lon0,
                    sin_lat0,
                    cos_lat0,
                },
                PreparedLatKind::Orthographic { sin_lat, cos_lat },
            ) => {
                let dlon = lon_deg.to_radians() - lon0;
                let cos_dlon = dlon.cos();
                let cos_c = sin_lat0 * sin_lat + cos_lat0 * cos_lat * cos_dlon;
                if cos_c < -1e-12 {
                    return None;
                }
                let x = cos_lat * dlon.sin();
                let y = cos_lat0 * sin_lat - sin_lat0 * cos_lat * cos_dlon;
                Some([x, y])
            }
            (
                PreparedKind::LccConic {
                    center_lon,
                    n,
                    rho0,
                    ..
                },
                PreparedLatKind::LccConic { rho },
            ) => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let theta = n * dlon;
                let x = rho * theta.sin();
                let y = rho0 - rho * theta.cos();
                if x.is_finite() && y.is_finite() {
                    Some([x, y])
                } else {
                    None
                }
            }
            (
                PreparedKind::AlbersConic {
                    center_lon,
                    n,
                    rho0,
                    ..
                },
                PreparedLatKind::AlbersConic { rho },
            ) => {
                let dlon = normalize_lon_keep_180(lon_deg - center_lon).to_radians();
                let theta = n * dlon;
                Some([rho * theta.sin(), rho0 - rho * theta.cos()])
            }
            _ => self.project(lon_deg, row.lat_deg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projections::project_lonlat_shifted;

    #[test]
    fn prepared_projection_and_lat_row_are_bit_identical_to_shifted() {
        let projs = [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::EqualEarth,
            GeoProjection::Sinusoidal,
            GeoProjection::Hammer,
            GeoProjection::Aitoff,
            GeoProjection::EckertIV,
            GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 20.0,
            },
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            GeoProjection::AlbersEqualArea {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (29.5, 45.5),
            },
            GeoProjection::EquidistantConic {
                center_lon: 10.0,
                center_lat: 50.0,
                std_parallels: (40.0, 60.0),
            },
            GeoProjection::LambertAzimuthalEqualArea {
                center_lon: 0.0,
                center_lat: 45.0,
            },
            GeoProjection::Stereographic {
                center_lon: 15.0,
                center_lat: -25.0,
            },
        ];
        for proj in projs {
            for clon in [0.0, -45.0, 120.0] {
                let prep = PreparedProjection::new(proj, clon);
                for lat in (-85..=85).step_by(17) {
                    let lat_f = lat as f64;
                    let row = prep.prepare_lat(lat_f);
                    for lon in (-180..=180).step_by(30) {
                        let lon_f = lon as f64;
                        let expected = project_lonlat_shifted(lon_f, lat_f, proj, clon);
                        let got_pt = prep.project(lon_f, lat_f);
                        let got_row = row.and_then(|r| prep.project_at_lat(lon_f, &r));
                        assert_eq!(
                            got_pt.map(|p| [p[0].to_bits(), p[1].to_bits()]),
                            expected.map(|p| [p[0].to_bits(), p[1].to_bits()]),
                            "project mismatch for {proj:?} clon={clon} ({lon_f}, {lat_f})"
                        );
                        assert_eq!(
                            got_row.map(|p| [p[0].to_bits(), p[1].to_bits()]),
                            expected.map(|p| [p[0].to_bits(), p[1].to_bits()]),
                            "project_at_lat mismatch for {proj:?} clon={clon} ({lon_f}, {lat_f})"
                        );
                    }
                }
            }
        }
    }
}
