//! Bundled simplified (~110m Natural Earth style) internal administrative borders
//! (US states, Canadian provinces/territories, and Australian states/territories)
//! in `(lon_deg, lat_deg)`.
//!
//! Packed at 0.01-degree fixed-point precision (`data/world_innerborders.bin`,
//! 87 polylines / 382 vertices) and decoded lazily once on first access.

use std::sync::OnceLock;

use crate::coastlines::decode_polygons;

static WORLD_INNERBORDERS_BYTES: &[u8] = include_bytes!("../data/world_innerborders.bin");

/// Returns bundled internal administrative borders (US states, Canadian provinces/territories,
/// and Australian states/territories) as `(lon_deg, lat_deg)` polylines.
pub fn world_innerborders() -> &'static [&'static [(f64, f64)]] {
    static INNERBORDERS: OnceLock<&'static [&'static [(f64, f64)]]> = OnceLock::new();
    INNERBORDERS.get_or_init(|| decode_polygons(WORLD_INNERBORDERS_BYTES))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coastlines::fnv1a_polylines;
    use crate::projections::{GeoProjection, project_polyline_lonlat, projection_bounds};

    #[test]
    fn world_innerborders_coordinates_are_valid_and_cover_us_ca_au() {
        let borders = world_innerborders();
        assert_eq!(borders.len(), 87);
        assert_eq!(fnv1a_polylines(borders), 0xb2c91c2477e72752);

        let mut has_us = false;
        let mut has_ca = false;
        let mut has_au = false;

        for (i, line) in borders.iter().enumerate() {
            assert!(line.len() >= 2, "innerborder {i} has fewer than 2 points");
            for &(lon, lat) in *line {
                assert!(
                    lon.is_finite() && lat.is_finite(),
                    "non-finite coord in innerborder {i}"
                );
                assert!(
                    (-180.0..=180.0).contains(&lon) && (-90.0..=90.0).contains(&lat),
                    "out-of-range coord ({lon}, {lat}) in innerborder {i}"
                );
                if (-125.0..=-66.0).contains(&lon) && (24.0..=49.5).contains(&lat) {
                    has_us = true;
                }
                if (-140.0..=-55.0).contains(&lon) && (49.5..=70.0).contains(&lat) {
                    has_ca = true;
                }
                if (112.0..=155.0).contains(&lon) && (-44.0..=-10.0).contains(&lat) {
                    has_au = true;
                }
            }
        }
        assert!(has_us, "missing US state borders");
        assert!(has_ca, "missing Canadian province/territory borders");
        assert!(has_au, "missing Australian state/territory borders");
    }

    #[test]
    fn world_innerborders_project_cleanly_across_projections() {
        let projs = [
            GeoProjection::PlateCarree,
            GeoProjection::Robinson,
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            GeoProjection::InterruptedGoodeHomolosine { center_lon: 0.0 },
            GeoProjection::NearsidePerspective {
                center_lon: -95.0,
                center_lat: 40.0,
                satellite_height: 35_785_831.0,
            },
        ];
        for proj in projs {
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            let mut total_segs = 0usize;
            for line in world_innerborders() {
                for seg in project_polyline_lonlat(line, proj) {
                    assert!(seg.len() >= 2);
                    total_segs += 1;
                    for p in seg {
                        assert!(p[0].is_finite() && p[1].is_finite());
                        assert!(
                            p[0] >= xmin - 1e-6
                                && p[0] <= xmax + 1e-6
                                && p[1] >= ymin - 1e-6
                                && p[1] <= ymax + 1e-6,
                            "projected innerborder out of bounds for {proj:?}: {p:?}"
                        );
                    }
                }
            }
            assert!(total_segs > 0, "no projected segments for {proj:?}");
        }
    }
}
