//! Public-domain Natural Earth 110m international land borders and major world rivers in `(lon_deg, lat_deg)` (CC0).
//!
//! Packed at 0.01-degree fixed-point precision (`data/world_borders.bin`, 333 polylines /
//! 2,992 vertices; `data/world_rivers.bin`, 13 polylines / 1,147 vertices) and decoded
//! lazily once on first access.

use std::sync::OnceLock;

use crate::coastlines::decode_polygons;

static WORLD_BORDERS_BYTES: &[u8] = include_bytes!("../data/world_borders.bin");
static WORLD_RIVERS_BYTES: &[u8] = include_bytes!("../data/world_rivers.bin");

/// Returns Natural Earth 110m international land border polylines as `(lon_deg, lat_deg)` slices.
pub fn world_borders() -> &'static [&'static [(f64, f64)]] {
    static BORDERS: OnceLock<&'static [&'static [(f64, f64)]]> = OnceLock::new();
    BORDERS.get_or_init(|| decode_polygons(WORLD_BORDERS_BYTES))
}

/// Returns Natural Earth 110m major world river polylines as `(lon_deg, lat_deg)` slices.
pub fn world_rivers() -> &'static [&'static [(f64, f64)]] {
    static RIVERS: OnceLock<&'static [&'static [(f64, f64)]]> = OnceLock::new();
    RIVERS.get_or_init(|| decode_polygons(WORLD_RIVERS_BYTES))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coastlines::fnv1a_polylines;
    use crate::projections::{GeoProjection, project_polyline_lonlat, projection_bounds};

    fn validate_polylines(name: &str, lines: &[&[(f64, f64)]]) {
        assert!(!lines.is_empty(), "{name} should not be empty");
        for (idx, line) in lines.iter().enumerate() {
            assert!(line.len() >= 2, "{name}[{idx}] must have len >= 2");
            for (pt_idx, &(lon, lat)) in line.iter().enumerate() {
                assert!(
                    lon.is_finite() && lat.is_finite(),
                    "{name}[{idx}][{pt_idx}] is not finite: ({lon}, {lat})"
                );
                assert!(
                    (-180.0..=180.0).contains(&lon) && (-90.0..=90.0).contains(&lat),
                    "{name}[{idx}][{pt_idx}] out of bounds: ({lon}, {lat})"
                );
            }
            for w in line.windows(2) {
                assert_ne!(w[0], w[1], "{name}[{idx}] has duplicate consecutive vertex");
            }
        }
    }

    fn validate_projections(name: &str, lines: &[&[(f64, f64)]]) {
        let all_projs = [
            GeoProjection::PlateCarree,
            GeoProjection::Mercator,
            GeoProjection::Robinson,
            GeoProjection::Mollweide,
            GeoProjection::EqualEarth,
            GeoProjection::Orthographic {
                center_lon: 0.0,
                center_lat: 20.0,
            },
        ];

        for proj in all_projs {
            let (xmin, xmax, ymin, ymax) = projection_bounds(proj);
            let max_jump = 0.45 * (xmax - xmin);
            let mut projected_segments = 0usize;

            for (idx, line) in lines.iter().enumerate() {
                let segs = project_polyline_lonlat(line, proj);
                for seg in segs {
                    projected_segments += 1;
                    assert!(
                        seg.len() >= 2,
                        "{name}[{idx}] produced short segment on {proj:?}"
                    );
                    for p in &seg {
                        assert!(
                            p[0].is_finite() && p[1].is_finite(),
                            "{name}[{idx}] produced non-finite point on {proj:?}: {p:?}"
                        );
                        assert!(
                            p[0] >= xmin - 1e-9
                                && p[0] <= xmax + 1e-9
                                && p[1] >= ymin - 1e-9
                                && p[1] <= ymax + 1e-9,
                            "{name}[{idx}] out of projection bounds on {proj:?}: {p:?}"
                        );
                    }
                    for w in seg.windows(2) {
                        assert!(
                            (w[1][0] - w[0][0]).abs() <= max_jump + 1e-9,
                            "{name}[{idx}] antimeridian/hemisphere jump on {proj:?}"
                        );
                    }
                }
            }

            assert!(
                projected_segments > 0,
                "{name} produced no segments for {proj:?}"
            );
            if !matches!(proj, GeoProjection::Orthographic { .. }) {
                assert!(
                    projected_segments >= lines.len(),
                    "{name} dropped lines on global projection {proj:?}"
                );
            }
        }

        // Verify every border/river is visible in at least one orthographic hemisphere view.
        let ortho_views = [
            GeoProjection::Orthographic {
                center_lon: -80.0,
                center_lat: 20.0,
            },
            GeoProjection::Orthographic {
                center_lon: 20.0,
                center_lat: 20.0,
            },
            GeoProjection::Orthographic {
                center_lon: 105.0,
                center_lat: 25.0,
            },
        ];
        for (idx, line) in lines.iter().enumerate() {
            let visible_somewhere = ortho_views
                .iter()
                .any(|&proj| !project_polyline_lonlat(line, proj).is_empty());
            assert!(
                visible_somewhere,
                "{name}[{idx}] was not visible in any orthographic hemisphere view"
            );
        }
    }

    #[test]
    fn world_borders_are_valid_and_project_cleanly() {
        let borders = world_borders();
        assert_eq!(borders.len(), 333);
        assert_eq!(fnv1a_polylines(borders), 0xb08288b1268fa8d4);
        validate_polylines("world_borders", borders);
        validate_projections("world_borders", borders);
    }

    #[test]
    fn world_rivers_are_valid_and_project_cleanly() {
        let rivers = world_rivers();
        assert_eq!(rivers.len(), 13);
        assert_eq!(fnv1a_polylines(rivers), 0xdef3ec2009ce0db4);
        validate_polylines("world_rivers", rivers);
        validate_projections("world_rivers", rivers);
    }
}
