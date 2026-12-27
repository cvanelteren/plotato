//! Pure-Rust TopoJSON v1 parser and arc-decoder into GeoJSON features and geometries.
//!
//! Decodes quantized delta-encoded arcs (using optional `transform.scale` and
//! `transform.translate`), forward (`i >= 0`) and reversed (`~i < 0`) arc indices,
//! and all TopoJSON object geometry types (`Point`, `MultiPoint`, `LineString`,
//! `MultiLineString`, `Polygon`, `MultiPolygon`, `GeometryCollection`).

use crate::geojson::{GeoJsonFeature, parse_geojson_features};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Copy)]
struct TopoTransform {
    scale: [f64; 2],
    translate: [f64; 2],
}

fn parse_transform(root: &Map<String, Value>) -> Result<Option<TopoTransform>, String> {
    let Some(tf_val) = root.get("transform") else {
        return Ok(None);
    };
    if tf_val.is_null() {
        return Ok(None);
    }
    let tf = tf_val
        .as_object()
        .ok_or_else(|| "TopoJSON 'transform' must be an object".to_string())?;
    let scale_arr = tf
        .get("scale")
        .and_then(Value::as_array)
        .ok_or_else(|| "TopoJSON 'transform.scale' must be a 2-element array".to_string())?;
    let trans_arr = tf
        .get("translate")
        .and_then(Value::as_array)
        .ok_or_else(|| "TopoJSON 'transform.translate' must be a 2-element array".to_string())?;
    if scale_arr.len() < 2 || trans_arr.len() < 2 {
        return Err("TopoJSON 'transform' scale/translate require at least 2 elements".to_string());
    }
    let sx = scale_arr[0]
        .as_f64()
        .ok_or_else(|| "TopoJSON transform.scale[0] must be finite".to_string())?;
    let sy = scale_arr[1]
        .as_f64()
        .ok_or_else(|| "TopoJSON transform.scale[1] must be finite".to_string())?;
    let tx = trans_arr[0]
        .as_f64()
        .ok_or_else(|| "TopoJSON transform.translate[0] must be finite".to_string())?;
    let ty = trans_arr[1]
        .as_f64()
        .ok_or_else(|| "TopoJSON transform.translate[1] must be finite".to_string())?;
    if !sx.is_finite() || !sy.is_finite() || !tx.is_finite() || !ty.is_finite() {
        return Err("TopoJSON transform parameters must be finite".to_string());
    }
    Ok(Some(TopoTransform {
        scale: [sx, sy],
        translate: [tx, ty],
    }))
}

fn parse_pair(val: &Value) -> Result<(f64, f64), String> {
    let arr = val
        .as_array()
        .ok_or_else(|| "TopoJSON coordinate must be an array".to_string())?;
    if arr.len() < 2 {
        return Err("TopoJSON coordinate must contain at least 2 numbers".to_string());
    }
    let x = arr[0]
        .as_f64()
        .ok_or_else(|| "TopoJSON coordinate x must be finite".to_string())?;
    let y = arr[1]
        .as_f64()
        .ok_or_else(|| "TopoJSON coordinate y must be finite".to_string())?;
    if !x.is_finite() || !y.is_finite() {
        return Err("TopoJSON coordinate values must be finite".to_string());
    }
    Ok((x, y))
}

fn decode_arcs(
    arcs_val: Option<&Value>,
    transform: Option<TopoTransform>,
) -> Result<Vec<Vec<(f64, f64)>>, String> {
    let Some(val) = arcs_val else {
        return Ok(Vec::new());
    };
    let arcs_arr = val
        .as_array()
        .ok_or_else(|| "TopoJSON 'arcs' must be an array".to_string())?;
    let mut decoded = Vec::with_capacity(arcs_arr.len());
    for (arc_idx, arc_val) in arcs_arr.iter().enumerate() {
        let pts_arr = arc_val
            .as_array()
            .ok_or_else(|| format!("TopoJSON arc {arc_idx} must be an array of positions"))?;
        let mut pts = Vec::with_capacity(pts_arr.len());
        if let Some(tf) = transform {
            let mut acc_x = 0.0_f64;
            let mut acc_y = 0.0_f64;
            for p_val in pts_arr {
                let (dx, dy) = parse_pair(p_val)?;
                acc_x += dx;
                acc_y += dy;
                pts.push((
                    acc_x * tf.scale[0] + tf.translate[0],
                    acc_y * tf.scale[1] + tf.translate[1],
                ));
            }
        } else {
            for p_val in pts_arr {
                pts.push(parse_pair(p_val)?);
            }
        }
        decoded.push(pts);
    }
    Ok(decoded)
}

fn transform_point(pt: (f64, f64), transform: Option<TopoTransform>) -> (f64, f64) {
    if let Some(tf) = transform {
        (
            pt.0 * tf.scale[0] + tf.translate[0],
            pt.1 * tf.scale[1] + tf.translate[1],
        )
    } else {
        pt
    }
}

fn stitch_arc_chain(
    arc_indices: &[Value],
    arcs: &[Vec<(f64, f64)>],
) -> Result<Vec<(f64, f64)>, String> {
    let mut out: Vec<(f64, f64)> = Vec::new();
    for (pos_in_chain, idx_val) in arc_indices.iter().enumerate() {
        let raw_idx = idx_val
            .as_i64()
            .ok_or_else(|| "TopoJSON arc reference must be an integer".to_string())?;
        let (arc_idx, reversed) = if raw_idx < 0 {
            ((!raw_idx) as usize, true)
        } else {
            (raw_idx as usize, false)
        };
        let arc = arcs
            .get(arc_idx)
            .ok_or_else(|| format!("TopoJSON arc index {raw_idx} out of range ({})", arcs.len()))?;
        if arc.is_empty() {
            continue;
        }
        let skip_first = pos_in_chain > 0 && !out.is_empty();
        if reversed {
            let iter = arc.iter().rev();
            if skip_first {
                out.extend(iter.skip(1).copied());
            } else {
                out.extend(iter.copied());
            }
        } else {
            let iter = arc.iter();
            if skip_first {
                out.extend(iter.skip(1).copied());
            } else {
                out.extend(iter.copied());
            }
        }
    }
    Ok(out)
}

fn coords_to_json_ring(pts: &[(f64, f64)], close_ring: bool) -> Value {
    let mut arr: Vec<Value> = pts.iter().map(|&(x, y)| json!([x, y])).collect();
    if close_ring && pts.len() >= 3 {
        let first = pts[0];
        let last = pts[pts.len() - 1];
        if (first.0 - last.0).abs() > 1e-12 || (first.1 - last.1).abs() > 1e-12 {
            arr.push(json!([first.0, first.1]));
        }
    }
    Value::Array(arr)
}

fn decode_polygon_rings(rings_val: &Value, arcs: &[Vec<(f64, f64)>]) -> Result<Vec<Value>, String> {
    let rings_arr = rings_val.as_array().ok_or_else(|| {
        "TopoJSON Polygon 'arcs' must be an array of ring index arrays".to_string()
    })?;
    let mut out_rings = Vec::with_capacity(rings_arr.len());
    for ring_val in rings_arr {
        let idx_arr = ring_val
            .as_array()
            .ok_or_else(|| "TopoJSON polygon ring must be an array of arc indices".to_string())?;
        let pts = stitch_arc_chain(idx_arr, arcs)?;
        if pts.len() >= 3 {
            out_rings.push(coords_to_json_ring(&pts, true));
        }
    }
    Ok(out_rings)
}

fn decode_geometry_object(
    obj: &Map<String, Value>,
    arcs: &[Vec<(f64, f64)>],
    transform: Option<TopoTransform>,
) -> Result<Value, String> {
    let gtype = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "TopoJSON geometry object missing string 'type'".to_string())?;

    match gtype {
        "Point" => {
            let coords = obj
                .get("coordinates")
                .ok_or_else(|| "TopoJSON Point missing 'coordinates'".to_string())?;
            let p = transform_point(parse_pair(coords)?, transform);
            Ok(json!({"type": "Point", "coordinates": [p.0, p.1]}))
        }
        "MultiPoint" => {
            let coords = obj
                .get("coordinates")
                .and_then(Value::as_array)
                .ok_or_else(|| "TopoJSON MultiPoint missing 'coordinates' array".to_string())?;
            let mut out = Vec::with_capacity(coords.len());
            for c in coords {
                let p = transform_point(parse_pair(c)?, transform);
                out.push(json!([p.0, p.1]));
            }
            Ok(json!({"type": "MultiPoint", "coordinates": out}))
        }
        "LineString" => {
            let arc_list = obj
                .get("arcs")
                .and_then(Value::as_array)
                .ok_or_else(|| "TopoJSON LineString missing 'arcs' array".to_string())?;
            let pts = stitch_arc_chain(arc_list, arcs)?;
            Ok(json!({
                "type": "LineString",
                "coordinates": coords_to_json_ring(&pts, false)
            }))
        }
        "MultiLineString" => {
            let lines_arr = obj
                .get("arcs")
                .and_then(Value::as_array)
                .ok_or_else(|| "TopoJSON MultiLineString missing 'arcs' array".to_string())?;
            let mut lines = Vec::with_capacity(lines_arr.len());
            for line_val in lines_arr {
                let idx_arr = line_val.as_array().ok_or_else(|| {
                    "TopoJSON MultiLineString element must be an array of arc indices".to_string()
                })?;
                let pts = stitch_arc_chain(idx_arr, arcs)?;
                lines.push(coords_to_json_ring(&pts, false));
            }
            Ok(json!({"type": "MultiLineString", "coordinates": lines}))
        }
        "Polygon" => {
            let rings_val = obj
                .get("arcs")
                .ok_or_else(|| "TopoJSON Polygon missing 'arcs'".to_string())?;
            let rings = decode_polygon_rings(rings_val, arcs)?;
            Ok(json!({"type": "Polygon", "coordinates": rings}))
        }
        "MultiPolygon" => {
            let polys_arr = obj
                .get("arcs")
                .and_then(Value::as_array)
                .ok_or_else(|| "TopoJSON MultiPolygon missing 'arcs' array".to_string())?;
            let mut polys = Vec::with_capacity(polys_arr.len());
            for poly_val in polys_arr {
                let rings = decode_polygon_rings(poly_val, arcs)?;
                if !rings.is_empty() {
                    polys.push(Value::Array(rings));
                }
            }
            Ok(json!({"type": "MultiPolygon", "coordinates": polys}))
        }
        "GeometryCollection" => {
            let geoms_arr = obj
                .get("geometries")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    "TopoJSON GeometryCollection missing 'geometries' array".to_string()
                })?;
            let mut geoms = Vec::with_capacity(geoms_arr.len());
            for g in geoms_arr {
                if g.is_null() {
                    continue;
                }
                let g_obj = g
                    .as_object()
                    .ok_or_else(|| "TopoJSON geometry entry must be an object".to_string())?;
                geoms.push(decode_geometry_object(g_obj, arcs, transform)?);
            }
            Ok(json!({"type": "GeometryCollection", "geometries": geoms}))
        }
        other => Err(format!("unsupported TopoJSON geometry type '{other}'")),
    }
}

fn object_to_feature_value(
    obj: &Map<String, Value>,
    arcs: &[Vec<(f64, f64)>],
    transform: Option<TopoTransform>,
) -> Result<Value, String> {
    let mut feat = Map::new();
    feat.insert("type".to_string(), Value::String("Feature".to_string()));
    if let Some(id) = obj.get("id")
        && !id.is_null()
    {
        feat.insert("id".to_string(), id.clone());
    }
    let props = match obj.get("properties") {
        Some(Value::Object(m)) => Value::Object(m.clone()),
        _ => Value::Object(Map::new()),
    };
    feat.insert("properties".to_string(), props);
    let geom = if obj.get("type").is_none() || obj.get("type").and_then(Value::as_str).is_none() {
        Value::Null
    } else {
        decode_geometry_object(obj, arcs, transform)?
    };
    feat.insert("geometry".to_string(), geom);
    Ok(Value::Object(feat))
}

/// List all named geometry object keys inside a TopoJSON `Topology`.
pub fn topojson_object_names(topojson: &str) -> Result<Vec<String>, String> {
    let root: Value = serde_json::from_str(topojson).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "TopoJSON root must be an object".to_string())?;
    let rtype = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "TopoJSON root missing 'type'".to_string())?;
    if rtype != "Topology" {
        return Err(format!("expected TopoJSON 'Topology', found '{rtype}'"));
    }
    let objects = obj
        .get("objects")
        .and_then(Value::as_object)
        .ok_or_else(|| "TopoJSON missing 'objects' map".to_string())?;
    Ok(objects.keys().cloned().collect())
}

/// Convert a TopoJSON string into a GeoJSON `FeatureCollection` [`serde_json::Value`].
///
/// When `object_name` is `Some(name)`, decodes only `objects[name]`. When `None`,
/// decodes the first object (if there is only one) or merges all objects into one
/// `FeatureCollection`.
pub fn topojson_to_geojson_value(
    topojson: &str,
    object_name: Option<&str>,
) -> Result<Value, String> {
    let root: Value = serde_json::from_str(topojson).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "TopoJSON root must be an object".to_string())?;
    let rtype = obj
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| "TopoJSON root missing 'type'".to_string())?;
    if rtype != "Topology" {
        return Err(format!("expected TopoJSON 'Topology', found '{rtype}'"));
    }

    let transform = parse_transform(obj)?;
    let arcs = decode_arcs(obj.get("arcs"), transform)?;
    let objects = obj
        .get("objects")
        .and_then(Value::as_object)
        .ok_or_else(|| "TopoJSON missing 'objects' map".to_string())?;

    let selected: Vec<&Value> = if let Some(name) = object_name {
        let target = objects
            .get(name)
            .ok_or_else(|| format!("TopoJSON object '{name}' not found"))?;
        vec![target]
    } else {
        objects.values().collect()
    };

    let mut features: Vec<Value> = Vec::new();
    for target in selected {
        let t_obj = target
            .as_object()
            .ok_or_else(|| "TopoJSON object entry must be a JSON object".to_string())?;
        let t_type = t_obj.get("type").and_then(Value::as_str).unwrap_or("");
        if t_type == "GeometryCollection" {
            let geoms = t_obj
                .get("geometries")
                .and_then(Value::as_array)
                .ok_or_else(|| {
                    "TopoJSON GeometryCollection missing 'geometries' array".to_string()
                })?;
            for g in geoms {
                if let Some(g_obj) = g.as_object() {
                    features.push(object_to_feature_value(g_obj, &arcs, transform)?);
                }
            }
        } else {
            features.push(object_to_feature_value(t_obj, &arcs, transform)?);
        }
    }

    Ok(json!({
        "type": "FeatureCollection",
        "features": features
    }))
}

/// Convert a TopoJSON string into a serialized GeoJSON `FeatureCollection` string.
pub fn topojson_to_geojson(topojson: &str, object_name: Option<&str>) -> Result<String, String> {
    let val = topojson_to_geojson_value(topojson, object_name)?;
    serde_json::to_string(&val).map_err(|e| format!("failed to serialize GeoJSON: {e}"))
}

/// Parse a TopoJSON string directly into [`GeoJsonFeature`] polygon records.
pub fn parse_topojson_features(
    topojson: &str,
    object_name: Option<&str>,
) -> Result<Vec<GeoJsonFeature>, String> {
    let geojson_str = topojson_to_geojson(topojson, object_name)?;
    parse_geojson_features(&geojson_str)
}

/// Auto-detect GeoJSON vs TopoJSON (`"type": "Topology"`) and extract [`GeoJsonFeature`]s.
pub fn parse_geo_features_auto(
    json_str: &str,
    topojson_object: Option<&str>,
) -> Result<Vec<GeoJsonFeature>, String> {
    let probe: Value = serde_json::from_str(json_str).map_err(|e| format!("invalid JSON: {e}"))?;
    let rtype = probe
        .as_object()
        .and_then(|m| m.get("type"))
        .and_then(Value::as_str)
        .ok_or_else(|| "geographic JSON root missing string 'type'".to_string())?;
    if rtype == "Topology" {
        parse_topojson_features(json_str, topojson_object)
    } else {
        parse_geojson_features(json_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_quantized_delta_arcs_and_reversed_shared_borders() {
        // Two adjacent squares sharing a central edge (arc 1):
        // Left square: [0,0]->[10,0]->[10,10]->[0,10]->[0,0]
        // Right square: [10,0]->[20,0]->[20,10]->[10,10]->[10,0]
        // Scale = [0.1, 0.1], Translate = [0, 0] -> integer grid 0..200
        let topo = r#"{
            "type": "Topology",
            "transform": {
                "scale": [0.1, 0.1],
                "translate": [0.0, 0.0]
            },
            "arcs": [
                [[0, 0], [100, 0]],
                [[100, 0], [0, 100]],
                [[100, 100], [-100, 0], [0, -100]],
                [[100, 0], [100, 0], [0, 100], [-100, 0]]
            ],
            "objects": {
                "regions": {
                    "type": "GeometryCollection",
                    "geometries": [
                        {
                            "type": "Polygon",
                            "id": "left",
                            "properties": {"name": "West", "val": 12.5},
                            "arcs": [[0, 1, 2]]
                        },
                        {
                            "type": "Polygon",
                            "id": "right",
                            "properties": {"name": "East", "val": 37.5},
                            "arcs": [[3, -2]]
                        }
                    ]
                }
            }
        }"#;

        let names = topojson_object_names(topo).unwrap();
        assert_eq!(names, vec!["regions"]);

        let feats = parse_topojson_features(topo, Some("regions")).unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0].id.as_deref(), Some("left"));
        assert_eq!(feats[0].properties["name"].as_str(), Some("West"));
        assert_eq!(
            feats[0].rings[0],
            vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        );

        assert_eq!(feats[1].id.as_deref(), Some("right"));
        assert_eq!(feats[1].properties["val"].as_f64(), Some(37.5));
        // Arc 3: (10,0)->(20,0)->(20,10)->(10,10); ~1 = -2 reversed: (10,10)->(10,0)
        assert_eq!(
            feats[1].rings[0],
            vec![(10.0, 0.0), (20.0, 0.0), (20.0, 10.0), (10.0, 10.0)]
        );
    }

    #[test]
    fn decodes_unquantized_multipolygon_linestring_and_point() {
        let topo = r#"{
            "type": "Topology",
            "arcs": [
                [[-5.0, 40.0], [5.0, 40.0], [5.0, 50.0], [-5.0, 50.0], [-5.0, 40.0]],
                [[10.0, 40.0], [15.0, 40.0], [15.0, 45.0], [10.0, 40.0]],
                [[0.0, 0.0], [5.0, 5.0]]
            ],
            "objects": {
                "mixed": {
                    "type": "GeometryCollection",
                    "geometries": [
                        {"type": "MultiPolygon", "properties": {"k": 1}, "arcs": [[[0]], [[1]]]},
                        {"type": "LineString", "properties": {"k": 2}, "arcs": [2]},
                        {"type": "Point", "properties": {"k": 3}, "coordinates": [2.0, 48.0]}
                    ]
                }
            }
        }"#;
        let fc = topojson_to_geojson_value(topo, None).unwrap();
        let arr = fc["features"].as_array().unwrap();
        assert_eq!(arr.len(), 3);
        assert_eq!(arr[0]["geometry"]["type"], "MultiPolygon");
        assert_eq!(arr[1]["geometry"]["type"], "LineString");
        assert_eq!(arr[2]["geometry"]["type"], "Point");
        assert_eq!(arr[2]["geometry"]["coordinates"], json!([2.0, 48.0]));

        let poly_feats = parse_geo_features_auto(topo, None).unwrap();
        assert_eq!(poly_feats.len(), 3);
        assert_eq!(poly_feats[0].rings.len(), 2);
    }

    #[test]
    fn rejects_invalid_topojson_and_out_of_range_arcs() {
        assert!(topojson_to_geojson(r#"{"type": "FeatureCollection"}"#, None).is_err());
        let bad_arc = r#"{
            "type": "Topology",
            "arcs": [[[0, 0], [1, 1]]],
            "objects": {"x": {"type": "Polygon", "arcs": [[5]]}}
        }"#;
        assert!(topojson_to_geojson(bad_arc, None).is_err());
    }
}
