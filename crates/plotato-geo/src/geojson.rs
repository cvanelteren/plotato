//! Pure-Rust GeoJSON polygon feature parser.
//!
//! Supports `FeatureCollection`, `Feature`, `Polygon`, `MultiPolygon`, and
//! `GeometryCollection`, extracting exterior polygon rings in `(lon, lat)` order
//! alongside feature `id` and `properties`.

use serde_json::{Map, Value};

/// A parsed GeoJSON feature containing its optional identifier, property map,
/// and extracted exterior polygon rings in `(lon, lat)` degree coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoJsonFeature {
    pub id: Option<String>,
    pub properties: Map<String, Value>,
    pub rings: Vec<Vec<(f64, f64)>>,
}

fn parse_position(val: &Value) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "GeoJSON position must be an array".to_string())?;
    if arr.len() < 2 {
        return Err("GeoJSON position must contain at least [lon, lat]".to_string());
    }
    let lon = arr[0]
        .as_f64()
        .ok_or_else(|| "GeoJSON longitude must be a finite number".to_string())?;
    let lat = arr[1]
        .as_f64()
        .ok_or_else(|| "GeoJSON latitude must be a finite number".to_string())?;
    if !lon.is_finite() || !lat.is_finite() {
        return Err("GeoJSON coordinate must be finite".to_string());
    }
    Ok((lon, lat))
}

fn parse_linear_ring(val: &Value) -> Result<Option<Vec<(f64, f64)>>, String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "GeoJSON linear ring must be an array of positions".to_string())?;
    let mut ring: Vec<(f64, f64)> = Vec::with_capacity(arr.len());
    for pos in arr {
        let pt = parse_position(pos)?;
        let is_dup = ring
            .last()
            .is_some_and(|&(px, py)| (px - pt.0).abs() < 1e-12 && (py - pt.1).abs() < 1e-12);
        if !is_dup {
            ring.push(pt);
        }
    }
    if ring.len() >= 2
        && (ring[0].0 - ring[ring.len() - 1].0).abs() < 1e-12
        && (ring[0].1 - ring[ring.len() - 1].1).abs() < 1e-12
    {
        ring.pop();
    }
    if ring.len() < 3 {
        Ok(None)
    } else {
        Ok(Some(ring))
    }
}

fn parse_polygon_coords(coords: &Value, out: &mut Vec<Vec<(f64, f64)>>) -> Result<(), String> {
    let rings = coords
        .as_array()
        .ok_or_else(|| "GeoJSON Polygon coordinates must be an array of rings".to_string())?;
    // First ring is the exterior ring (holes are ignored for exterior extraction).
    if let Some(exterior) = rings.first()
        && let Some(ring) = parse_linear_ring(exterior)?
    {
        out.push(ring);
    }
    Ok(())
}

fn extract_geometry_rings(geom: &Value, out: &mut Vec<Vec<(f64, f64)>>) -> Result<(), String> {
    if geom.is_null() {
        return Ok(());
    }
    let obj = geom
        .as_object()
        .ok_or_else(|| "GeoJSON geometry must be an object or null".to_string())?;
    let gtype = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "GeoJSON geometry missing string 'type'".to_string())?;

    match gtype {
        "Polygon" => {
            let coords = obj
                .get("coordinates")
                .ok_or_else(|| "GeoJSON Polygon missing 'coordinates'".to_string())?;
            parse_polygon_coords(coords, out)?;
        }
        "MultiPolygon" => {
            let polys = obj
                .get("coordinates")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    "GeoJSON MultiPolygon 'coordinates' must be an array of polygons".to_string()
                })?;
            for poly in polys {
                parse_polygon_coords(poly, out)?;
            }
        }
        "GeometryCollection" => {
            let geoms = obj
                .get("geometries")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    "GeoJSON GeometryCollection 'geometries' must be an array".to_string()
                })?;
            for child in geoms {
                extract_geometry_rings(child, out)?;
            }
        }
        // Non-polygonal GeoJSON geometry types produce no polygon rings.
        "Point" | "MultiPoint" | "LineString" | "MultiLineString" => {}
        other => {
            return Err(format!("unsupported GeoJSON geometry type '{other}'"));
        }
    }
    Ok(())
}

fn parse_feature_object(val: &Value) -> Result<GeoJsonFeature, String> {
    let obj = val
        .as_object()
        .ok_or_else(|| "GeoJSON Feature must be an object".to_string())?;
    let ftype = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "GeoJSON Feature missing string 'type'".to_string())?;
    if ftype != "Feature" {
        return Err(format!("expected GeoJSON 'Feature', found '{ftype}'"));
    }

    let id = match obj.get("id") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Number(n)) => Some(n.to_string()),
        Some(_) => return Err("GeoJSON Feature 'id' must be a string or number".to_string()),
    };

    let properties = match obj.get("properties") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(map)) => map.clone(),
        Some(_) => {
            return Err("GeoJSON Feature 'properties' must be an object or null".to_string());
        }
    };

    let mut rings = Vec::new();
    if let Some(geom) = obj.get("geometry") {
        extract_geometry_rings(geom, &mut rings)?;
    }

    Ok(GeoJsonFeature {
        id,
        properties,
        rings,
    })
}

/// Parse a GeoJSON string into a vector of [`GeoJsonFeature`] items.
///
/// Accepts top-level `FeatureCollection`, `Feature`, `Polygon`, `MultiPolygon`,
/// or `GeometryCollection` objects. Exterior rings are extracted as `(lon, lat)` pairs.
pub fn parse_geojson_features(json: &str) -> Result<Vec<GeoJsonFeature>, String> {
    let root: Value = serde_json::from_str(json).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "GeoJSON root must be a JSON object".to_string())?;
    let root_type = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "GeoJSON root missing string 'type'".to_string())?;

    match root_type {
        "FeatureCollection" => {
            let arr = obj
                .get("features")
                .and_then(Value::as_array)
                .ok_or_else(|| "GeoJSON FeatureCollection missing 'features' array".to_string())?;
            let mut features = Vec::with_capacity(arr.len());
            for item in arr {
                features.push(parse_feature_object(item)?);
            }
            Ok(features)
        }
        "Feature" => Ok(vec![parse_feature_object(&root)?]),
        "Polygon" | "MultiPolygon" | "GeometryCollection" => {
            let mut rings = Vec::new();
            extract_geometry_rings(&root, &mut rings)?;
            Ok(vec![GeoJsonFeature {
                id: None,
                properties: Map::new(),
                rings,
            }])
        }
        other => Err(format!("unsupported GeoJSON root type '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_polygon_extracts_exterior_ring_and_ignores_holes() {
        let json = r#"{
            "type": "Polygon",
            "coordinates": [
                [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [0.0, 0.0]],
                [[2.0, 2.0], [4.0, 2.0], [4.0, 4.0], [2.0, 4.0], [2.0, 2.0]]
            ]
        }"#;
        let feats = parse_geojson_features(json).unwrap();
        assert_eq!(feats.len(), 1);
        assert!(feats[0].id.is_none());
        assert!(feats[0].properties.is_empty());
        assert_eq!(feats[0].rings.len(), 1);
        assert_eq!(
            feats[0].rings[0],
            vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        );
    }

    #[test]
    fn parse_multipolygon_and_geometry_collection() {
        let mp = r#"{
            "type": "MultiPolygon",
            "coordinates": [
                [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                [[[5, 5], [7, 5], [7, 7], [5, 7], [5, 5]]]
            ]
        }"#;
        let feats = parse_geojson_features(mp).unwrap();
        assert_eq!(feats.len(), 1);
        assert_eq!(feats[0].rings.len(), 2);
        assert_eq!(feats[0].rings[0].len(), 3);
        assert_eq!(feats[0].rings[1].len(), 4);

        let gc = r#"{
            "type": "GeometryCollection",
            "geometries": [
                {"type": "Point", "coordinates": [1.0, 2.0]},
                {"type": "Polygon", "coordinates": [[[-10, -10], [10, -10], [0, 10], [-10, -10]]]},
                {"type": "MultiPolygon", "coordinates": [[[[20, 0], [25, 0], [25, 5], [20, 0]]]]}
            ]
        }"#;
        let gc_feats = parse_geojson_features(gc).unwrap();
        assert_eq!(gc_feats.len(), 1);
        assert_eq!(gc_feats[0].rings.len(), 2);
    }

    #[test]
    fn parse_feature_collection_preserves_ids_and_properties() {
        let fc = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "id": "region-a",
                    "properties": {"name": "Alpha", "gdp": 42.5},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-5, 40], [5, 40], [5, 50], [-5, 50], [-5, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "id": 99,
                    "properties": {"name": "Beta", "gdp": null},
                    "geometry": null
                }
            ]
        }"#;
        let feats = parse_geojson_features(fc).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0].id.as_deref(), Some("region-a"));
        assert_eq!(feats[0].properties["gdp"].as_f64(), Some(42.5));
        assert_eq!(feats[0].rings.len(), 1);
        assert_eq!(feats[1].id.as_deref(), Some("99"));
        assert!(feats[1].rings.is_empty());
    }

    #[test]
    fn parse_invalid_geojson_returns_err() {
        assert!(parse_geojson_features("not json").is_err());
        assert!(parse_geojson_features(r#"{"type": "Unknown"}"#).is_err());
        assert!(parse_geojson_features(r#"{"type": "FeatureCollection"}"#).is_err());
        assert!(
            parse_geojson_features(r#"{"type": "Polygon", "coordinates": [[[1.0]]]}"#).is_err()
        );
    }
}
