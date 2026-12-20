//! Bundled simplified polygons for major world lakes in `(lon_deg, lat_deg)`.
//!
//! Each polygon is a closed ring (`first == last`) packed at 0.01-degree
//! fixed-point precision (`data/world_lakes.bin`, 17 polygons / 222 vertices)
//! and decoded lazily once on first access.

use std::sync::OnceLock;

use crate::coastlines::decode_polygons;

static WORLD_LAKES_BYTES: &[u8] = include_bytes!("../data/world_lakes.bin");

/// Returns 17 bundled simplified polygons for major world lakes in `(lon_deg, lat_deg)`.
pub fn world_lakes() -> &'static [&'static [(f64, f64)]] {
    static LAKES: OnceLock<&'static [&'static [(f64, f64)]]> = OnceLock::new();
    LAKES.get_or_init(|| decode_polygons(WORLD_LAKES_BYTES))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coastlines::fnv1a_polylines;

    #[test]
    fn world_lakes_are_valid_closed_polygons() {
        let lakes = world_lakes();
        assert_eq!(lakes.len(), 17);
        assert_eq!(fnv1a_polylines(lakes), 0xd8c8fc06a3d14b73);
        for (idx, poly) in lakes.iter().enumerate() {
            assert!(poly.len() >= 5, "lake {idx} too short");
            assert_eq!(poly.first(), poly.last(), "lake {idx} is not closed");
            for &(lon, lat) in *poly {
                assert!(
                    (-180.0..=180.0).contains(&lon),
                    "lake {idx} lon out of range: {lon}"
                );
                assert!(
                    (-90.0..=90.0).contains(&lat),
                    "lake {idx} lat out of range: {lat}"
                );
            }
        }
    }
}
