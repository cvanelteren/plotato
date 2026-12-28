use super::math_conic::*;
use super::math_misc::*;
use super::math_tmerc_laea::*;
use super::*;

impl InputCrs {
    /// Forward transform: WGS84 geographic `(lon_deg, lat_deg)` -> projected `(x, y)` in CRS units.
    #[inline]
    pub fn forward(&self, lon_deg: f64, lat_deg: f64) -> Option<(f64, f64)> {
        if !lon_deg.is_finite() || !lat_deg.is_finite() || !(-90.0001..=90.0001).contains(&lat_deg)
        {
            return None;
        }
        let lat_c = lat_deg.clamp(-90.0, 90.0);
        match *self {
            Self::Geographic => Some((lon_deg, lat_c)),
            Self::WebMercator => {
                if lat_c.abs() >= 89.9999 {
                    return None;
                }
                let x = WGS84_A * lon_deg.to_radians();
                let y = WGS84_A * lat_c.to_radians().tan().asinh();
                (x.is_finite() && y.is_finite()).then_some((x, y))
            }
            Self::Utm { zone, south } => utm_forward(lon_deg, lat_c, zone, south),
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => polar_stereo_forward(lon_deg, lat_c, south, central_meridian, standard_parallel),
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => laea_forward(lon_deg, lat_c, lon0, lat0, false_easting, false_northing),
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => albers_forward(
                lon_deg,
                lat_c,
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            ),
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => lcc_forward(
                lon_deg,
                lat_c,
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            ),
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => tmerc_forward(
                lon_deg,
                lat_c,
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            ),
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => rotated_pole_forward(
                lon_deg,
                lat_c,
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            ),
            Self::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            } => geostationary_forward(lon_deg, lat_c, lon0_deg, height_m, sweep_x),
            Self::EaseGrid2North => laea_forward(lon_deg, lat_c, 0.0, 90.0, 0.0, 0.0),
            Self::EaseGrid2South => laea_forward(lon_deg, lat_c, 0.0, -90.0, 0.0, 0.0),
            Self::EaseGrid2Global => ease_grid2_global_forward(lon_deg, lat_c),
        }
    }

    /// Inverse transform: projected `(x, y)` in CRS units -> WGS84 geographic `(lon_deg, lat_deg)`.
    #[inline]
    pub fn inverse(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        match *self {
            Self::Geographic => {
                if !(-90.0001..=90.0001).contains(&y) {
                    return None;
                }
                Some((x, y.clamp(-90.0, 90.0)))
            }
            Self::WebMercator => {
                let lon_deg = (x / WGS84_A).to_degrees();
                let u = y / WGS84_A;
                let lat_rad = if u.abs() < 20.0 {
                    u.sinh().atan()
                } else {
                    u.signum() * (FRAC_PI_2 - 2.0 * (-u.abs()).exp().atan())
                };
                let lat_deg = lat_rad.to_degrees();
                (lon_deg.is_finite() && lat_deg.is_finite()).then_some((lon_deg, lat_deg))
            }
            Self::Utm { zone, south } => utm_inverse(x, y, zone, south),
            Self::PolarStereographic {
                south,
                central_meridian,
                standard_parallel,
            } => polar_stereo_inverse(x, y, south, central_meridian, standard_parallel),
            Self::LambertAzimuthalEqualArea {
                lon0,
                lat0,
                false_easting,
                false_northing,
            } => laea_inverse(x, y, lon0, lat0, false_easting, false_northing),
            Self::AlbersEqualArea {
                lon0,
                lat0,
                lat1,
                lat2,
                false_easting,
                false_northing,
            } => albers_inverse(x, y, lon0, lat0, lat1, lat2, false_easting, false_northing),
            Self::LambertConformalConic {
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            } => lcc_inverse(
                x,
                y,
                lon0,
                lat0,
                lat1,
                lat2,
                k0,
                false_easting,
                false_northing,
            ),
            Self::TransverseMercator {
                lon0,
                lat0,
                k0,
                false_easting,
                false_northing,
            } => tmerc_inverse(x, y, lon0, lat0, k0, false_easting, false_northing),
            Self::RotatedPole {
                pole_lon_deg,
                pole_lat_deg,
                north_pole_lon_deg,
            } => rotated_pole_inverse(x, y, pole_lon_deg, pole_lat_deg, north_pole_lon_deg),
            Self::Geostationary {
                lon0_deg,
                height_m,
                sweep_x,
            } => geostationary_inverse(x, y, lon0_deg, height_m, sweep_x),
            Self::EaseGrid2North => laea_inverse(x, y, 0.0, 90.0, 0.0, 0.0),
            Self::EaseGrid2South => laea_inverse(x, y, 0.0, -90.0, 0.0, 0.0),
            Self::EaseGrid2Global => ease_grid2_global_inverse(x, y),
        }
    }

    /// Batch transform `(xs, ys)` in this CRS to WGS84 `(lons_deg, lats_deg)`.
    /// Invalid points produce `(f64::NAN, f64::NAN)`.
    pub fn transform_points_to_wgs84(&self, xs: &[f64], ys: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = xs.len().min(ys.len());
        let mut lons = Vec::with_capacity(n);
        let mut lats = Vec::with_capacity(n);
        if matches!(self, Self::Geographic) {
            lons.extend_from_slice(&xs[..n]);
            lats.extend_from_slice(&ys[..n]);
            return (lons, lats);
        }
        for i in 0..n {
            match self.inverse(xs[i], ys[i]) {
                Some((lon, lat)) => {
                    lons.push(lon);
                    lats.push(lat);
                }
                None => {
                    lons.push(f64::NAN);
                    lats.push(f64::NAN);
                }
            }
        }
        (lons, lats)
    }

    /// Batch transform WGS84 `(lons_deg, lats_deg)` to projected `(xs, ys)` in this CRS.
    /// Invalid points produce `(f64::NAN, f64::NAN)`.
    pub fn transform_points_from_wgs84(&self, lons: &[f64], lats: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = lons.len().min(lats.len());
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        if matches!(self, Self::Geographic) {
            xs.extend_from_slice(&lons[..n]);
            ys.extend_from_slice(&lats[..n]);
            return (xs, ys);
        }
        for i in 0..n {
            match self.forward(lons[i], lats[i]) {
                Some((x, y)) => {
                    xs.push(x);
                    ys.push(y);
                }
                None => {
                    xs.push(f64::NAN);
                    ys.push(f64::NAN);
                }
            }
        }
        (xs, ys)
    }

    /// Batch transform a slice of `[x, y]` coordinates (polyline/ring/point vertices) to WGS84 `[lon, lat]`.
    pub fn transform_coords_to_wgs84(&self, coords: &[[f64; 2]]) -> Vec<[f64; 2]> {
        if matches!(self, Self::Geographic) {
            return coords.to_vec();
        }
        coords
            .iter()
            .map(|&[x, y]| match self.inverse(x, y) {
                Some((lon, lat)) => [lon, lat],
                None => [f64::NAN, f64::NAN],
            })
            .collect()
    }

    /// Batch transform a polygon (outer ring + optional hole rings) from this CRS to WGS84 `[lon, lat]`.
    pub fn transform_polygon_to_wgs84(&self, rings: &[Vec<[f64; 2]>]) -> Vec<Vec<[f64; 2]>> {
        rings
            .iter()
            .map(|ring| self.transform_coords_to_wgs84(ring))
            .collect()
    }
}
