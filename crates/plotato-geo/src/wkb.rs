//! Pure-Rust OGC / ISO / EWKB binary geometry decoder for GeoParquet and vector ingestion.
//!
//! Supports little-endian (`1`) and big-endian (`0`) byte orders, 2D / Z / M / ZM coordinates,
//! EWKB SRID headers, and all 7 OGC simple feature geometry types:
//! `Point`, `LineString`, `Polygon`, `MultiPoint`, `MultiLineString`, `MultiPolygon`, and
//! `GeometryCollection`.

use serde_json::{Map, Value, json};

struct WkbCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> WkbCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        if self.pos >= self.buf.len() {
            return Err("truncated WKB buffer".to_string());
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(b)
    }

    fn read_u32(&mut self, little_endian: bool) -> Result<u32, String> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| "WKB offset overflow".to_string())?;
        let bytes: [u8; 4] = self
            .buf
            .get(self.pos..end)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| "truncated WKB u32 field".to_string())?;
        self.pos = end;
        Ok(if little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    }

    fn read_f64(&mut self, little_endian: bool) -> Result<f64, String> {
        let end = self
            .pos
            .checked_add(8)
            .ok_or_else(|| "WKB offset overflow".to_string())?;
        let bytes: [u8; 8] = self
            .buf
            .get(self.pos..end)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| "truncated WKB f64 coordinate".to_string())?;
        self.pos = end;
        let val = if little_endian {
            f64::from_le_bytes(bytes)
        } else {
            f64::from_be_bytes(bytes)
        };
        if !val.is_finite() {
            return Err("WKB coordinate must be finite".to_string());
        }
        Ok(val)
    }

    fn read_point(&mut self, little_endian: bool, extra_dims: usize) -> Result<(f64, f64), String> {
        let x = self.read_f64(little_endian)?;
        let y = self.read_f64(little_endian)?;
        let skip = extra_dims * 8;
        if self.pos + skip > self.buf.len() {
            return Err("truncated WKB Z/M coordinate payload".to_string());
        }
        self.pos += skip;
        Ok((x, y))
    }

    fn read_points(
        &mut self,
        count: usize,
        little_endian: bool,
        extra_dims: usize,
    ) -> Result<Vec<(f64, f64)>, String> {
        let stride = (2 + extra_dims) * 8;
        let needed = count
            .checked_mul(stride)
            .ok_or_else(|| "WKB coordinate count overflow".to_string())?;
        if self.pos + needed > self.buf.len() {
            return Err(format!(
                "truncated WKB coordinate sequence: need {needed} bytes at offset {}, buffer len {}",
                self.pos,
                self.buf.len()
            ));
        }
        let mut pts = Vec::with_capacity(count);
        for _ in 0..count {
            pts.push(self.read_point(little_endian, extra_dims)?);
        }
        Ok(pts)
    }

    fn parse_geom(&mut self) -> Result<Value, String> {
        let byte_order = self.read_u8()?;
        let le = match byte_order {
            1 => true,
            0 => false,
            other => return Err(format!("invalid WKB byte order flag {other}")),
        };
        let raw_type = self.read_u32(le)?;

        let mut has_z = (raw_type & 0x8000_0000) != 0;
        let mut has_m = (raw_type & 0x4000_0000) != 0;
        let has_srid = (raw_type & 0x2000_0000) != 0;
        let mut base_type = raw_type & 0x0FFF_FFFF;

        if base_type >= 3000 {
            has_z = true;
            has_m = true;
            base_type -= 3000;
        } else if base_type >= 2000 {
            has_m = true;
            base_type -= 2000;
        } else if base_type >= 1000 {
            has_z = true;
            base_type -= 1000;
        }

        if has_srid {
            let _srid = self.read_u32(le)?;
        }

        let extra_dims = usize::from(has_z) + usize::from(has_m);

        match base_type {
            1 => {
                let (x, y) = self.read_point(le, extra_dims)?;
                Ok(json!({"type": "Point", "coordinates": [x, y]}))
            }
            2 => {
                let n = self.read_u32(le)? as usize;
                let pts = self.read_points(n, le, extra_dims)?;
                let coords: Vec<Value> = pts.into_iter().map(|(x, y)| json!([x, y])).collect();
                Ok(json!({"type": "LineString", "coordinates": coords}))
            }
            3 => {
                let n_rings = self.read_u32(le)? as usize;
                let mut rings = Vec::with_capacity(n_rings);
                for _ in 0..n_rings {
                    let n_pts = self.read_u32(le)? as usize;
                    let pts = self.read_points(n_pts, le, extra_dims)?;
                    let ring: Vec<Value> = pts.into_iter().map(|(x, y)| json!([x, y])).collect();
                    rings.push(Value::Array(ring));
                }
                Ok(json!({"type": "Polygon", "coordinates": rings}))
            }
            4 => {
                let n = self.read_u32(le)? as usize;
                let mut coords = Vec::with_capacity(n);
                for _ in 0..n {
                    let sub = self.parse_geom()?;
                    if let Some(c) = sub.get("coordinates") {
                        coords.push(c.clone());
                    }
                }
                Ok(json!({"type": "MultiPoint", "coordinates": coords}))
            }
            5 => {
                let n = self.read_u32(le)? as usize;
                let mut lines = Vec::with_capacity(n);
                for _ in 0..n {
                    let sub = self.parse_geom()?;
                    if let Some(c) = sub.get("coordinates") {
                        lines.push(c.clone());
                    }
                }
                Ok(json!({"type": "MultiLineString", "coordinates": lines}))
            }
            6 => {
                let n = self.read_u32(le)? as usize;
                let mut polys = Vec::with_capacity(n);
                for _ in 0..n {
                    let sub = self.parse_geom()?;
                    if let Some(c) = sub.get("coordinates") {
                        polys.push(c.clone());
                    }
                }
                Ok(json!({"type": "MultiPolygon", "coordinates": polys}))
            }
            7 => {
                let n = self.read_u32(le)? as usize;
                let mut geoms = Vec::with_capacity(n);
                for _ in 0..n {
                    geoms.push(self.parse_geom()?);
                }
                Ok(json!({"type": "GeometryCollection", "geometries": geoms}))
            }
            other => Err(format!(
                "unsupported WKB geometry type code {other} (raw=0x{raw_type:x})"
            )),
        }
    }
}

/// Decode a single OGC/ISO/EWKB binary geometry into a GeoJSON geometry [`serde_json::Value`].
pub fn parse_wkb_to_geojson_value(bytes: &[u8]) -> Result<Value, String> {
    let mut cur = WkbCursor::new(bytes);
    cur.parse_geom()
}

/// Decode a single WKB binary geometry directly into exterior polygon rings `(lon, lat)`.
pub fn parse_wkb_rings(bytes: &[u8]) -> Result<Vec<Vec<(f64, f64)>>, String> {
    let geom = parse_wkb_to_geojson_value(bytes)?;
    let fc = json!({
        "type": "Feature",
        "properties": {},
        "geometry": geom
    });
    let feats = crate::geojson::parse_geojson_features(&fc.to_string())?;
    Ok(feats.into_iter().flat_map(|f| f.rings).collect())
}

/// Batch-decode a slice of WKB binary geometries into a GeoJSON `FeatureCollection` [`Value`].
pub fn parse_wkb_batch_to_geojson_collection(
    geoms: &[&[u8]],
    properties: Option<&[Map<String, Value>]>,
) -> Result<Value, String> {
    if let Some(props) = properties
        && props.len() != geoms.len()
    {
        return Err(format!(
            "WKB geometry count ({}) != properties count ({})",
            geoms.len(),
            props.len()
        ));
    }
    let mut features = Vec::with_capacity(geoms.len());
    for (idx, wkb) in geoms.iter().enumerate() {
        let geom = parse_wkb_to_geojson_value(wkb)?;
        let props = properties
            .and_then(|p| p.get(idx))
            .cloned()
            .unwrap_or_default();
        features.push(json!({
            "type": "Feature",
            "geometry": geom,
            "properties": props
        }));
    }
    Ok(json!({
        "type": "FeatureCollection",
        "features": features
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_wkb_point_le(x: f64, y: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(21);
        out.push(1); // little-endian
        out.extend_from_slice(&1u32.to_le_bytes()); // Point
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        out
    }

    fn encode_wkb_polygon_le(ring: &[(f64, f64)]) -> Vec<u8> {
        let mut out = Vec::new();
        out.push(1);
        out.extend_from_slice(&3u32.to_le_bytes()); // Polygon
        out.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
        out.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for &(x, y) in ring {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_point_polygon_ewkb_srid_and_batch() {
        let pt_wkb = encode_wkb_point_le(4.9, 52.37);
        let pt_json = parse_wkb_to_geojson_value(&pt_wkb).unwrap();
        assert_eq!(pt_json["type"], "Point");
        assert_eq!(pt_json["coordinates"], json!([4.9, 52.37]));

        // EWKB Polygon with SRID=4326 and Z dimension
        let mut ewkb = Vec::new();
        ewkb.push(1);
        let gtype: u32 = 3 | 0x8000_0000 | 0x2000_0000;
        ewkb.extend_from_slice(&gtype.to_le_bytes());
        ewkb.extend_from_slice(&4326u32.to_le_bytes());
        ewkb.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
        let ring: [(f64, f64); 4] = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 0.0)];
        ewkb.extend_from_slice(&(ring.len() as u32).to_le_bytes());
        for &(x, y) in &ring {
            ewkb.extend_from_slice(&x.to_le_bytes());
            ewkb.extend_from_slice(&y.to_le_bytes());
            ewkb.extend_from_slice(&100.0f64.to_le_bytes()); // Z
        }
        let rings = parse_wkb_rings(&ewkb).unwrap();
        assert_eq!(rings.len(), 1);
        assert_eq!(rings[0], vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]);

        let poly_wkb = encode_wkb_polygon_le(&ring);
        let fc = parse_wkb_batch_to_geojson_collection(&[&pt_wkb, &poly_wkb], None).unwrap();
        assert_eq!(fc["features"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn rejects_truncated_wkb() {
        assert!(parse_wkb_to_geojson_value(&[1, 1, 0, 0]).is_err());
        assert!(parse_wkb_to_geojson_value(&[9, 1, 0, 0, 0]).is_err());
    }
}
