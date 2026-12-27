//! Multi-resolution Natural Earth cache (`110m`, `50m`, `10m`) with offline-safe fallback
//! to Plotato's bundled `110m` datasets.
//!
//! Checks a user-configurable local cache directory (`PLOTATO_NE_CACHE_DIR`,
//! `$XDG_CACHE_HOME/plotato/natural_earth`, or `$HOME/.cache/plotato/natural_earth`)
//! for cached GeoJSON or TopoJSON `50m` / `10m` Natural Earth layers. When a higher-resolution
//! dataset is not present locally (or offline), transparently falls back to the bundled
//! `110m` datasets without failing or requiring network access.

use crate::coastlines::world_coastlines;
use crate::countries::{CountryRecord, world_countries};
use crate::features::{world_borders, world_rivers};
use crate::geojson::GeoJsonFeature;
use crate::lakes::world_lakes;
use crate::topojson::parse_geo_features_auto;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Supported Natural Earth scale resolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum NaturalEarthResolution {
    #[default]
    Res110m,
    Res50m,
    Res10m,
}

impl NaturalEarthResolution {
    /// Parse a resolution name (`"110m"`, `"50m"`, `"10m"`, `"low"`, `"medium"`, `"high"`).
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "110m" | "110" | "low" | "coarse" | "bundled" => Ok(Self::Res110m),
            "50m" | "50" | "medium" | "med" => Ok(Self::Res50m),
            "10m" | "10" | "high" | "fine" => Ok(Self::Res10m),
            other => Err(format!(
                "invalid Natural Earth resolution {other:?}; expected '110m', '50m', or '10m'"
            )),
        }
    }

    /// Canonical short label (`"110m"`, `"50m"`, or `"10m"`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Res110m => "110m",
            Self::Res50m => "50m",
            Self::Res10m => "10m",
        }
    }
}

/// Natural Earth dataset layers supported by the multi-resolution cache loader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NaturalEarthLayer {
    Countries,
    Coastlines,
    Land,
    Borders,
    Rivers,
    Lakes,
}

impl NaturalEarthLayer {
    /// Parse a Natural Earth layer name.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "countries" | "admin_0_countries" | "country" => Ok(Self::Countries),
            "coastlines" | "coastline" | "coast" => Ok(Self::Coastlines),
            "land" => Ok(Self::Land),
            "borders" | "admin_0_boundary_lines_land" | "boundary" => Ok(Self::Borders),
            "rivers" | "rivers_lake_centerlines" => Ok(Self::Rivers),
            "lakes" => Ok(Self::Lakes),
            other => Err(format!(
                "invalid Natural Earth layer {other:?}; expected 'countries', 'coastlines', 'land', 'borders', 'rivers', or 'lakes'"
            )),
        }
    }

    /// Canonical layer identifier used in cache filenames.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Countries => "countries",
            Self::Coastlines => "coastlines",
            Self::Land => "land",
            Self::Borders => "borders",
            Self::Rivers => "rivers",
            Self::Lakes => "lakes",
        }
    }

    /// Upstream public-domain Natural Earth GeoJSON filename (nvkelso/natural-earth-vector).
    pub fn upstream_geojson_path(self, res: NaturalEarthResolution) -> String {
        let r = res.as_str();
        match self {
            Self::Countries => format!("geojson/ne_{r}_admin_0_countries.geojson"),
            Self::Coastlines => format!("geojson/ne_{r}_coastline.geojson"),
            Self::Land => format!("geojson/ne_{r}_land.geojson"),
            Self::Borders => format!("geojson/ne_{r}_admin_0_boundary_lines_land.geojson"),
            Self::Rivers => format!("geojson/ne_{r}_rivers_lake_centerlines.geojson"),
            Self::Lakes => format!("geojson/ne_{r}_lakes.geojson"),
        }
    }
}

/// Return the default local cache directory for downloaded/seeded Natural Earth datasets.
pub fn default_natural_earth_cache_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PLOTATO_NE_CACHE_DIR")
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.trim().is_empty()
    {
        return PathBuf::from(xdg).join("plotato").join("natural_earth");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.trim().is_empty()
    {
        return PathBuf::from(home)
            .join(".cache")
            .join("plotato")
            .join("natural_earth");
    }
    if let Ok(local) = std::env::var("LOCALAPPDATA")
        && !local.trim().is_empty()
    {
        return PathBuf::from(local).join("plotato").join("natural_earth");
    }
    std::env::temp_dir().join("plotato_natural_earth")
}

/// Return the canonical cache file path for `(res, layer)` inside `cache_dir`.
pub fn natural_earth_cache_path(
    res: NaturalEarthResolution,
    layer: NaturalEarthLayer,
    cache_dir: Option<&Path>,
) -> PathBuf {
    let dir = cache_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_natural_earth_cache_dir);
    dir.join(format!("ne_{}_{}.geojson", res.as_str(), layer.as_str()))
}

fn find_cached_file(
    res: NaturalEarthResolution,
    layer: NaturalEarthLayer,
    cache_dir: Option<&Path>,
) -> Option<PathBuf> {
    let dir = cache_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_natural_earth_cache_dir);
    let stem = format!("ne_{}_{}", res.as_str(), layer.as_str());
    for ext in ["geojson", "topojson", "json"] {
        let cand = dir.join(format!("{stem}.{ext}"));
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

/// Write a GeoJSON or TopoJSON payload into the Natural Earth cache directory for `(res, layer)`.
pub fn store_natural_earth_cache(
    res: NaturalEarthResolution,
    layer: NaturalEarthLayer,
    payload: &str,
    cache_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    // Validate JSON before storing.
    let probe: Value =
        serde_json::from_str(payload).map_err(|e| format!("invalid Natural Earth JSON: {e}"))?;
    let is_topo = probe
        .as_object()
        .and_then(|m| m.get("type"))
        .and_then(Value::as_str)
        == Some("Topology");
    let dir = cache_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_natural_earth_cache_dir);
    std::fs::create_dir_all(&dir)
        .map_err(|e| format!("failed to create Natural Earth cache dir: {e}"))?;
    let ext = if is_topo { "topojson" } else { "geojson" };
    let dest = dir.join(format!("ne_{}_{}.{ext}", res.as_str(), layer.as_str()));
    std::fs::write(&dest, payload)
        .map_err(|e| format!("failed to write Natural Earth cache file: {e}"))?;
    Ok(dest)
}

/// Result returned when loading Natural Earth country polygons at a requested resolution.
#[derive(Debug, Clone)]
pub struct NaturalEarthCountriesResult {
    pub requested: NaturalEarthResolution,
    pub resolved: NaturalEarthResolution,
    pub from_cache: bool,
    pub used_fallback: bool,
    pub cache_path: Option<PathBuf>,
    pub countries: Vec<CountryRecord>,
}

/// Result returned when loading Natural Earth polyline/polygon feature geometries.
#[derive(Debug, Clone)]
pub struct NaturalEarthLinesResult {
    pub requested: NaturalEarthResolution,
    pub resolved: NaturalEarthResolution,
    pub from_cache: bool,
    pub used_fallback: bool,
    pub cache_path: Option<PathBuf>,
    pub lines: Vec<Vec<(f64, f64)>>,
}

fn prop_str(props: &serde_json::Map<String, Value>, keys: &[&str]) -> String {
    for &k in keys {
        if let Some(Value::String(s)) = props.get(k) {
            let t = s.trim();
            if !t.is_empty() && t != "-99" {
                return t.to_string();
            }
        }
    }
    String::new()
}

fn feature_to_country_record(feat: GeoJsonFeature, idx: usize) -> CountryRecord {
    let iso_a3 = {
        let s = prop_str(
            &feat.properties,
            &["ISO_A3", "ADM0_A3", "iso_a3", "adm0_a3"],
        );
        if !s.is_empty() {
            s
        } else {
            feat.id.clone().unwrap_or_else(|| format!("R{idx:02}"))
        }
    };
    let iso_a2 = prop_str(&feat.properties, &["ISO_A2", "ISO_A2_EH", "iso_a2"]);
    let name = {
        let s = prop_str(&feat.properties, &["NAME", "ADMIN", "name", "admin"]);
        if !s.is_empty() { s } else { iso_a3.clone() }
    };
    CountryRecord {
        iso_a3,
        iso_a2,
        name,
        rings: feat.rings,
    }
}

/// Load Natural Earth country polygons at `resolution` (`110m`, `50m`, or `10m`) from local cache,
/// falling back cleanly to bundled `110m` when offline / uncached.
pub fn load_natural_earth_countries(
    resolution: NaturalEarthResolution,
    cache_dir: Option<&Path>,
) -> Result<NaturalEarthCountriesResult, String> {
    if resolution == NaturalEarthResolution::Res110m {
        return Ok(NaturalEarthCountriesResult {
            requested: resolution,
            resolved: NaturalEarthResolution::Res110m,
            from_cache: false,
            used_fallback: false,
            cache_path: None,
            countries: world_countries().to_vec(),
        });
    }

    if let Some(path) = find_cached_file(resolution, NaturalEarthLayer::Countries, cache_dir) {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read cached Natural Earth file: {e}"))?;
        let feats = parse_geo_features_auto(&text, None)?;
        let countries: Vec<CountryRecord> = feats
            .into_iter()
            .enumerate()
            .filter(|(_, f)| !f.rings.is_empty())
            .map(|(i, f)| feature_to_country_record(f, i))
            .collect();
        if !countries.is_empty() {
            return Ok(NaturalEarthCountriesResult {
                requested: resolution,
                resolved: resolution,
                from_cache: true,
                used_fallback: false,
                cache_path: Some(path),
                countries,
            });
        }
    }

    // Offline-safe fallback to bundled 110m countries
    Ok(NaturalEarthCountriesResult {
        requested: resolution,
        resolved: NaturalEarthResolution::Res110m,
        from_cache: false,
        used_fallback: true,
        cache_path: None,
        countries: world_countries().to_vec(),
    })
}

fn extract_lines_from_json_value(val: &Value, out: &mut Vec<Vec<(f64, f64)>>) {
    let Some(obj) = val.as_object() else {
        return;
    };
    let gtype = obj.get("type").and_then(Value::as_str).unwrap_or("");
    match gtype {
        "FeatureCollection" => {
            if let Some(arr) = obj.get("features").and_then(Value::as_array) {
                for f in arr {
                    extract_lines_from_json_value(f, out);
                }
            }
        }
        "Feature" => {
            if let Some(g) = obj.get("geometry") {
                extract_lines_from_json_value(g, out);
            }
        }
        "GeometryCollection" => {
            if let Some(arr) = obj.get("geometries").and_then(Value::as_array) {
                for g in arr {
                    extract_lines_from_json_value(g, out);
                }
            }
        }
        "LineString" => {
            if let Some(coords) = obj.get("coordinates").and_then(Value::as_array) {
                let line: Vec<(f64, f64)> = coords
                    .iter()
                    .filter_map(|p| {
                        let a = p.as_array()?;
                        Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                    })
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                    .collect();
                if line.len() >= 2 {
                    out.push(line);
                }
            }
        }
        "MultiLineString" | "Polygon" => {
            if let Some(rings) = obj.get("coordinates").and_then(Value::as_array) {
                for r in rings {
                    if let Some(coords) = r.as_array() {
                        let line: Vec<(f64, f64)> = coords
                            .iter()
                            .filter_map(|p| {
                                let a = p.as_array()?;
                                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                            })
                            .filter(|(x, y)| x.is_finite() && y.is_finite())
                            .collect();
                        if line.len() >= 2 {
                            out.push(line);
                        }
                    }
                }
            }
        }
        "MultiPolygon" => {
            if let Some(polys) = obj.get("coordinates").and_then(Value::as_array) {
                for poly in polys {
                    if let Some(rings) = poly.as_array()
                        && let Some(ext) = rings.first().and_then(Value::as_array)
                    {
                        let line: Vec<(f64, f64)> = ext
                            .iter()
                            .filter_map(|p| {
                                let a = p.as_array()?;
                                Some((a.first()?.as_f64()?, a.get(1)?.as_f64()?))
                            })
                            .filter(|(x, y)| x.is_finite() && y.is_finite())
                            .collect();
                        if line.len() >= 2 {
                            out.push(line);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn bundled_layer_lines(layer: NaturalEarthLayer) -> Vec<Vec<(f64, f64)>> {
    match layer {
        NaturalEarthLayer::Coastlines | NaturalEarthLayer::Land => {
            world_coastlines().iter().map(|s| s.to_vec()).collect()
        }
        NaturalEarthLayer::Borders => world_borders().iter().map(|s| s.to_vec()).collect(),
        NaturalEarthLayer::Rivers => world_rivers().iter().map(|s| s.to_vec()).collect(),
        NaturalEarthLayer::Lakes => world_lakes().iter().map(|s| s.to_vec()).collect(),
        NaturalEarthLayer::Countries => world_countries()
            .iter()
            .flat_map(|c| c.rings.iter().cloned())
            .collect(),
    }
}

/// Load Natural Earth polyline/polygon geometry layer (`coastlines`, `land`, `borders`,
/// `rivers`, `lakes`, or `countries`) at `resolution`, using the local cache when available
/// and falling back cleanly to bundled `110m` when offline.
pub fn load_natural_earth_lines(
    resolution: NaturalEarthResolution,
    layer: NaturalEarthLayer,
    cache_dir: Option<&Path>,
) -> Result<NaturalEarthLinesResult, String> {
    if resolution == NaturalEarthResolution::Res110m {
        return Ok(NaturalEarthLinesResult {
            requested: resolution,
            resolved: NaturalEarthResolution::Res110m,
            from_cache: false,
            used_fallback: false,
            cache_path: None,
            lines: bundled_layer_lines(layer),
        });
    }

    if let Some(path) = find_cached_file(resolution, layer, cache_dir) {
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("failed to read cached Natural Earth file: {e}"))?;
        let val: Value =
            serde_json::from_str(&text).map_err(|e| format!("invalid cached JSON: {e}"))?;
        let geo_val = if val
            .as_object()
            .and_then(|m| m.get("type"))
            .and_then(Value::as_str)
            == Some("Topology")
        {
            crate::topojson::topojson_to_geojson_value(&text, None)?
        } else {
            val
        };
        let mut lines = Vec::new();
        extract_lines_from_json_value(&geo_val, &mut lines);
        if !lines.is_empty() {
            return Ok(NaturalEarthLinesResult {
                requested: resolution,
                resolved: resolution,
                from_cache: true,
                used_fallback: false,
                cache_path: Some(path),
                lines,
            });
        }
    }

    Ok(NaturalEarthLinesResult {
        requested: resolution,
        resolved: NaturalEarthResolution::Res110m,
        from_cache: false,
        used_fallback: true,
        cache_path: None,
        lines: bundled_layer_lines(layer),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_fallback_and_seeded_cache_roundtrip() {
        let tmp = std::env::temp_dir().join(format!(
            "plotato_ne_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Uncached 50m cleanly falls back to bundled 110m offline
        let fb = load_natural_earth_countries(NaturalEarthResolution::Res50m, Some(&tmp)).unwrap();
        assert_eq!(fb.requested, NaturalEarthResolution::Res50m);
        assert_eq!(fb.resolved, NaturalEarthResolution::Res110m);
        assert!(fb.used_fallback);
        assert!(!fb.from_cache);
        assert!(fb.countries.len() >= 170);

        // 2. Seed a synthetic 50m GeoJSON file and verify cache hit
        let synthetic_50m = r#"{
            "type": "FeatureCollection",
            "features": [{
                "type": "Feature",
                "properties": {"ISO_A3": "TST", "ISO_A2": "TS", "NAME": "Testland"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[-2.0, 48.0], [2.0, 48.0], [2.0, 52.0], [-2.0, 52.0], [-2.0, 48.0]]]
                }
            }]
        }"#;
        let stored = store_natural_earth_cache(
            NaturalEarthResolution::Res50m,
            NaturalEarthLayer::Countries,
            synthetic_50m,
            Some(&tmp),
        )
        .unwrap();
        assert!(stored.exists());

        let hit = load_natural_earth_countries(NaturalEarthResolution::Res50m, Some(&tmp)).unwrap();
        assert_eq!(hit.resolved, NaturalEarthResolution::Res50m);
        assert!(hit.from_cache);
        assert!(!hit.used_fallback);
        assert_eq!(hit.countries.len(), 1);
        assert_eq!(hit.countries[0].iso_a3, "TST");
        assert_eq!(hit.countries[0].name, "Testland");

        // 3. Seed a 10m TopoJSON coastline layer and verify cache hit
        let synthetic_10m_topo = r#"{
            "type": "Topology",
            "arcs": [[[-5.0, 50.0], [0.0, 51.0], [5.0, 52.0]]],
            "objects": {
                "coast": {
                    "type": "GeometryCollection",
                    "geometries": [{"type": "LineString", "arcs": [0]}]
                }
            }
        }"#;
        store_natural_earth_cache(
            NaturalEarthResolution::Res10m,
            NaturalEarthLayer::Coastlines,
            synthetic_10m_topo,
            Some(&tmp),
        )
        .unwrap();
        let lines = load_natural_earth_lines(
            NaturalEarthResolution::Res10m,
            NaturalEarthLayer::Coastlines,
            Some(&tmp),
        )
        .unwrap();
        assert_eq!(lines.resolved, NaturalEarthResolution::Res10m);
        assert!(lines.from_cache);
        assert_eq!(lines.lines.len(), 1);
        assert_eq!(lines.lines[0].len(), 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
