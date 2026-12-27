mod azimuthal_conic;
mod cylindrical;
mod pseudocylindrical;

use super::*;

/// Inverse-projects map coordinates `(x, y)` back to geographic `(lon_deg, lat_deg)`,
/// or `None` if `(x, y)` lies outside the projection's valid domain.
pub fn inverse_project_lonlat(x: f64, y: f64, proj: GeoProjection) -> Option<(f64, f64)> {
    if !x.is_finite() || !y.is_finite() {
        return None;
    }
    match proj {
        GeoProjection::PlateCarree
        | GeoProjection::Mercator
        | GeoProjection::TransverseMercator { .. }
        | GeoProjection::Miller { .. }
        | GeoProjection::RotatedPole { .. }
        | GeoProjection::UTM { .. }
        | GeoProjection::Cassini { .. }
        | GeoProjection::CylindricalEqualArea { .. }
        | GeoProjection::ObliqueMercator { .. } => cylindrical::inverse_cylindrical(x, y, proj),
        GeoProjection::Robinson
        | GeoProjection::Mollweide
        | GeoProjection::EqualEarth
        | GeoProjection::Hammer
        | GeoProjection::Aitoff
        | GeoProjection::Sinusoidal
        | GeoProjection::EckertIV
        | GeoProjection::KavrayskiyVII { .. }
        | GeoProjection::WinkelTripel { .. }
        | GeoProjection::InterruptedGoodeHomolosine { .. }
        | GeoProjection::EckertI { .. }
        | GeoProjection::EckertII { .. }
        | GeoProjection::EckertIII { .. }
        | GeoProjection::EckertV { .. }
        | GeoProjection::EckertVI { .. }
        | GeoProjection::Healpix { .. }
        | GeoProjection::Spilhaus
        | GeoProjection::NaturalEarth { .. }
        | GeoProjection::NaturalEarthII { .. }
        | GeoProjection::WagnerIV { .. }
        | GeoProjection::WagnerVII { .. } => {
            pseudocylindrical::inverse_pseudocylindrical(x, y, proj)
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
        | GeoProjection::LambertConformal { .. }
        | GeoProjection::AlbersEqualArea { .. }
        | GeoProjection::LambertAzimuthalEqualArea { .. }
        | GeoProjection::AzimuthalEquidistant { .. }
        | GeoProjection::Stereographic { .. }
        | GeoProjection::Gnomonic { .. }
        | GeoProjection::EquidistantConic { .. }
        | GeoProjection::Geostationary { .. }
        | GeoProjection::NearsidePerspective { .. }
        | GeoProjection::Polyconic { .. }
        | GeoProjection::Bonne { .. }
        | GeoProjection::TwoPointEquidistant { .. } => {
            azimuthal_conic::inverse_azimuthal_conic(x, y, proj)
        }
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
