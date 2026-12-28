//! Pure-Rust read-only OGC GeoPackage (`.gpkg`) reader with zero C dependencies.
//!
//! Embeds a compact, bounds-checked pure-Rust SQLite3 B-tree page reader (supporting
//! interior & leaf table B-tree pages, overflow page chains, varint decoding, serial types
//! 0..=13+ including blobs/UTF-8/UTF-16/integers/IEEE-754 floats, and `INTEGER PRIMARY KEY`
//! rowid aliases) that reads `sqlite_master` -> `gpkg_contents` -> `gpkg_geometry_columns`
//! -> `gpkg_spatial_ref_sys` -> feature tables, strips OGC GeoPackage Binary (`GP`) headers
//! and optional envelopes, decodes WKB via [`crate::wkb::parse_wkb_to_geojson_value`], and
//! automatically inverse-projects supported projected SRS layers to WGS84 `(lon, lat)`.

mod gpkg;
mod sqlite;
#[cfg(test)]
mod tests;

pub use gpkg::{list_geopackage_layers, read_geopackage_bytes, read_geopackage_file};
