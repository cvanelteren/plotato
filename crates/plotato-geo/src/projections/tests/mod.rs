use super::*;

fn all_20_projections() -> [GeoProjection; 20] {
    [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 25.0,
        },
        GeoProjection::EqualEarth,
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::KavrayskiyVII { center_lon: 0.0 },
        GeoProjection::WinkelTripel { center_lon: 0.0 },
        GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
        GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
        GeoProjection::NorthPolarLaea { center_lon: 0.0 },
        GeoProjection::SouthPolarLaea { center_lon: 0.0 },
        GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
    ]
}

fn all_30_projections() -> [GeoProjection; 30] {
    [
        GeoProjection::PlateCarree,
        GeoProjection::Mercator,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: -30.0,
            center_lat: 25.0,
        },
        GeoProjection::EqualEarth,
        GeoProjection::Hammer,
        GeoProjection::Aitoff,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::KavrayskiyVII { center_lon: 0.0 },
        GeoProjection::WinkelTripel { center_lon: 0.0 },
        GeoProjection::NorthPolarAeqd { center_lon: 0.0 },
        GeoProjection::SouthPolarAeqd { center_lon: 0.0 },
        GeoProjection::NorthPolarLaea { center_lon: 0.0 },
        GeoProjection::SouthPolarLaea { center_lon: 0.0 },
        GeoProjection::NorthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::SouthPolarGnomonic { center_lon: 0.0 },
        GeoProjection::LambertConformal {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 10.0,
            center_lat: 52.0,
        },
        GeoProjection::AzimuthalEquidistant {
            center_lon: 0.0,
            center_lat: 40.0,
        },
        GeoProjection::Stereographic {
            center_lon: -10.0,
            center_lat: 50.0,
        },
        GeoProjection::Gnomonic {
            center_lon: 0.0,
            center_lat: 30.0,
        },
        GeoProjection::TransverseMercator {
            center_lon: 15.0,
            center_lat: 0.0,
        },
        GeoProjection::Miller { center_lon: 0.0 },
        GeoProjection::EquidistantConic {
            center_lon: -96.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::Geostationary {
            center_lon: -75.0,
            satellite_height: 35_785_831.0,
        },
    ]
}

fn all_42_projections() -> Vec<GeoProjection> {
    let mut v = all_30_projections().to_vec();
    v.extend([
        GeoProjection::RotatedPole {
            pole_lon: -170.0,
            pole_lat: 40.0,
            central_rotated_lon: 0.0,
        },
        GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 },
        GeoProjection::UTM {
            zone: 18,
            southern: false,
        },
        GeoProjection::NearsidePerspective {
            center_lon: -75.0,
            center_lat: 35.0,
            satellite_height: 35_785_831.0,
        },
        GeoProjection::EckertI { center_lon: 0.0 },
        GeoProjection::EckertII { center_lon: 0.0 },
        GeoProjection::EckertIII { center_lon: 0.0 },
        GeoProjection::EckertV { center_lon: 0.0 },
        GeoProjection::EckertVI { center_lon: 0.0 },
        GeoProjection::Cassini {
            center_lon: 10.0,
            center_lat: 20.0,
        },
        GeoProjection::Polyconic {
            center_lon: -96.0,
            center_lat: 39.0,
        },
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        },
    ]);
    v
}

fn all_51_projections() -> Vec<GeoProjection> {
    let mut v = all_42_projections();
    v.extend([
        GeoProjection::Healpix { center_lon: 0.0 },
        GeoProjection::Spilhaus,
        GeoProjection::ObliqueMercator {
            center_lon: 10.0,
            center_lat: 45.0,
            azimuth_deg: 45.0,
        },
        GeoProjection::NaturalEarth { center_lon: 0.0 },
        GeoProjection::NaturalEarthII { center_lon: 0.0 },
        GeoProjection::WagnerIV { center_lon: 0.0 },
        GeoProjection::WagnerVII { center_lon: 0.0 },
        GeoProjection::Bonne {
            center_lon: 0.0,
            std_parallel: 40.0,
        },
        GeoProjection::TwoPointEquidistant {
            lon1: -60.0,
            lat1: 30.0,
            lon2: 60.0,
            lat2: 30.0,
        },
    ]);
    v
}

mod core_and_20_catalog;
mod fifty_one_and_boundaries;
mod forty_two_catalog;
mod thirty_catalog_and_regional;
