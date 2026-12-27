//! Pure-Rust ESRI Shapefile (`.shp` + `.dbf` + `.prj`) reader.
//!
//! Decodes binary ESRI Shapefile geometries (`Null`, `Point`, `PolyLine`, `Polygon`,
//! `MultiPoint`, and their `Z`/`M` variants), parses dBase III/IV `.dbf` attribute tables
//! (skipping deleted `*` records), classifies clockwise outer rings vs counter-clockwise
//! holes into GeoJSON `Polygon`/`MultiPolygon` objects, and automatically inverse-projects
//! coordinates to WGS84 `(lon, lat)` degrees when a `.prj` WKT string represents a supported
//! projected [`InputCrs`].

use crate::crs::{InputCrs, inverse_project_geojson_geometry};
use crate::geojson::{GeoJsonFeature, parse_geojson_features};
use serde_json::{Map, Value, json};
use std::path::Path;

#[inline]
fn read_array<const N: usize>(buf: &[u8], off: usize, what: &str) -> Result<[u8; N], String> {
    let end = off
        .checked_add(N)
        .ok_or_else(|| format!("Shapefile offset overflow reading {what}"))?;
    buf.get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("truncated {what}"))
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, String> {
    Ok(u16::from_le_bytes(read_array::<2>(
        buf,
        off,
        "Shapefile little-endian u16",
    )?))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    Ok(u32::from_le_bytes(read_array::<4>(
        buf,
        off,
        "Shapefile little-endian u32",
    )?))
}

#[inline]
fn read_i32_be(buf: &[u8], off: usize) -> Result<i32, String> {
    Ok(i32::from_be_bytes(read_array::<4>(
        buf,
        off,
        "Shapefile big-endian i32",
    )?))
}

#[inline]
fn read_i32_le(buf: &[u8], off: usize) -> Result<i32, String> {
    Ok(i32::from_le_bytes(read_array::<4>(
        buf,
        off,
        "Shapefile little-endian i32",
    )?))
}

#[inline]
fn read_f64_le(buf: &[u8], off: usize) -> Result<f64, String> {
    let val = f64::from_le_bytes(read_array::<8>(buf, off, "Shapefile little-endian f64")?);
    if !val.is_finite() {
        return Err("Shapefile coordinate must be finite".to_string());
    }
    Ok(val)
}

/// Twice the signed planar shoelace area of a ring.
/// Positive = counter-clockwise (CCW), negative = clockwise (CW).
fn ring_signed_area2(ring: &[(f64, f64)]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..ring.len() {
        let (x0, y0) = ring[i];
        let (x1, y1) = ring[(i + 1) % ring.len()];
        sum += x0 * y1 - x1 * y0;
    }
    sum
}

/// Standard 2D ray-casting point-in-polygon test.
fn point_in_ring_2d(pt: (f64, f64), ring: &[(f64, f64)]) -> bool {
    let (px, py) = pt;
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        let intersects = ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn ensure_closed_ring(mut pts: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    if let (Some(&first), Some(&last)) = (pts.first(), pts.last())
        && ((first.0 - last.0).abs() > 1e-12 || (first.1 - last.1).abs() > 1e-12)
    {
        pts.push(first);
    }
    pts
}

fn ring_to_json(ring: &[(f64, f64)]) -> Value {
    Value::Array(ring.iter().map(|&(x, y)| json!([x, y])).collect())
}

fn read_parts_and_points(content: &[u8]) -> Result<Vec<Vec<(f64, f64)>>, String> {
    // 4-byte shape_type + 32-byte bbox + 4-byte num_parts + 4-byte num_points = 44 bytes
    if content.len() < 44 {
        return Err("truncated Shapefile PolyLine/Polygon record".to_string());
    }
    let num_parts_i32 = read_i32_le(content, 36)?;
    let num_points_i32 = read_i32_le(content, 40)?;
    if num_parts_i32 < 0 || num_points_i32 < 0 {
        return Err("negative part or point count in Shapefile record".to_string());
    }
    let num_parts = num_parts_i32 as usize;
    let num_points = num_points_i32 as usize;

    let parts_off = 44usize;
    let points_off = parts_off
        .checked_add(
            num_parts
                .checked_mul(4)
                .ok_or_else(|| "Shapefile parts array overflow".to_string())?,
        )
        .ok_or_else(|| "Shapefile points offset overflow".to_string())?;
    let points_end = points_off
        .checked_add(
            num_points
                .checked_mul(16)
                .ok_or_else(|| "Shapefile points array overflow".to_string())?,
        )
        .ok_or_else(|| "Shapefile points end overflow".to_string())?;
    if points_end > content.len() {
        return Err(format!(
            "truncated Shapefile PolyLine/Polygon coordinates: need {points_end} bytes, record has {}",
            content.len()
        ));
    }

    let mut part_starts = Vec::with_capacity(num_parts);
    for i in 0..num_parts {
        let start = read_i32_le(content, parts_off + i * 4)?;
        if start < 0 || (start as usize) > num_points {
            return Err(format!("invalid Shapefile part index {start}"));
        }
        part_starts.push(start as usize);
    }

    let mut all_pts = Vec::with_capacity(num_points);
    for i in 0..num_points {
        let x = read_f64_le(content, points_off + i * 16)?;
        let y = read_f64_le(content, points_off + i * 16 + 8)?;
        all_pts.push((x, y));
    }

    let mut parts = Vec::with_capacity(num_parts);
    for idx in 0..num_parts {
        let start = part_starts[idx];
        let end = if idx + 1 < num_parts {
            part_starts[idx + 1]
        } else {
            num_points
        };
        if end < start {
            return Err("non-monotonic Shapefile part indices".to_string());
        }
        parts.push(all_pts[start..end].to_vec());
    }
    Ok(parts)
}

struct OuterWithHoles {
    outer: Vec<(f64, f64)>,
    abs_area: f64,
    holes: Vec<Vec<(f64, f64)>>,
}

fn build_polygon_geojson(parts: Vec<Vec<(f64, f64)>>) -> Value {
    let rings: Vec<Vec<(f64, f64)>> = parts
        .into_iter()
        .filter(|r| r.len() >= 3)
        .map(ensure_closed_ring)
        .collect();
    if rings.is_empty() {
        return Value::Null;
    }

    // In ESRI Shapefile spec: outer rings are clockwise (signed area < 0), holes are CCW (> 0).
    let areas: Vec<f64> = rings.iter().map(|r| ring_signed_area2(r)).collect();
    let has_cw = areas.iter().any(|&a| a < 0.0);

    let mut outers: Vec<OuterWithHoles> = Vec::new();
    let mut holes: Vec<Vec<(f64, f64)>> = Vec::new();

    for (ring, area) in rings.into_iter().zip(areas) {
        if !has_cw || area <= 0.0 {
            outers.push(OuterWithHoles {
                outer: ring,
                abs_area: area.abs(),
                holes: Vec::new(),
            });
        } else {
            holes.push(ring);
        }
    }

    // Assign each hole to the smallest-area outer ring that contains it.
    let mut orphan_holes: Vec<OuterWithHoles> = Vec::new();
    for hole in holes {
        let test_pt = hole[0];
        let mut best_idx: Option<usize> = None;
        let mut best_area = f64::INFINITY;
        for (idx, item) in outers.iter().enumerate() {
            if item.abs_area < best_area && point_in_ring_2d(test_pt, &item.outer) {
                best_area = item.abs_area;
                best_idx = Some(idx);
            }
        }
        if let Some(idx) = best_idx {
            outers[idx].holes.push(hole);
        } else {
            let abs_area = ring_signed_area2(&hole).abs();
            orphan_holes.push(OuterWithHoles {
                outer: hole,
                abs_area,
                holes: Vec::new(),
            });
        }
    }
    outers.extend(orphan_holes);

    // Orient rings per RFC 7946 GeoJSON (exterior CCW, holes CW).
    let mut polygons: Vec<Value> = Vec::with_capacity(outers.len());
    for OuterWithHoles {
        mut outer,
        holes: ring_holes,
        ..
    } in outers
    {
        if ring_signed_area2(&outer) < 0.0 {
            outer.reverse();
        }
        let mut poly_rings = Vec::with_capacity(1 + ring_holes.len());
        poly_rings.push(ring_to_json(&outer));
        for mut hole in ring_holes {
            if ring_signed_area2(&hole) > 0.0 {
                hole.reverse();
            }
            poly_rings.push(ring_to_json(&hole));
        }
        polygons.push(Value::Array(poly_rings));
    }

    if polygons.len() == 1
        && let Some(coords) = polygons.pop()
    {
        json!({
            "type": "Polygon",
            "coordinates": coords
        })
    } else {
        json!({
            "type": "MultiPolygon",
            "coordinates": polygons
        })
    }
}

fn decode_shp_record(content: &[u8]) -> Result<Value, String> {
    if content.len() < 4 {
        return Err("truncated Shapefile record content".to_string());
    }
    let shape_type = read_i32_le(content, 0)?;
    match shape_type {
        // Null shape
        0 => Ok(Value::Null),
        // Point / PointZ / PointM
        1 | 11 | 21 => {
            if content.len() < 20 {
                return Err("truncated Shapefile Point record".to_string());
            }
            let x = read_f64_le(content, 4)?;
            let y = read_f64_le(content, 12)?;
            Ok(json!({"type": "Point", "coordinates": [x, y]}))
        }
        // MultiPoint / MultiPointZ / MultiPointM
        8 | 18 | 28 => {
            if content.len() < 40 {
                return Err("truncated Shapefile MultiPoint record".to_string());
            }
            let n_i32 = read_i32_le(content, 36)?;
            if n_i32 < 0 {
                return Err("negative point count in Shapefile MultiPoint".to_string());
            }
            let n = n_i32 as usize;
            let end = 40usize
                .checked_add(
                    n.checked_mul(16)
                        .ok_or_else(|| "Shapefile MultiPoint size overflow".to_string())?,
                )
                .ok_or_else(|| "Shapefile MultiPoint end overflow".to_string())?;
            if end > content.len() {
                return Err("truncated Shapefile MultiPoint coordinates".to_string());
            }
            let mut coords = Vec::with_capacity(n);
            for i in 0..n {
                let x = read_f64_le(content, 40 + i * 16)?;
                let y = read_f64_le(content, 40 + i * 16 + 8)?;
                coords.push(json!([x, y]));
            }
            Ok(json!({"type": "MultiPoint", "coordinates": coords}))
        }
        // PolyLine / PolyLineZ / PolyLineM
        3 | 13 | 23 => {
            let parts = read_parts_and_points(content)?;
            if parts.len() == 1 {
                let coords: Vec<Value> = parts[0].iter().map(|&(x, y)| json!([x, y])).collect();
                Ok(json!({"type": "LineString", "coordinates": coords}))
            } else {
                let lines: Vec<Value> = parts
                    .iter()
                    .map(|p| Value::Array(p.iter().map(|&(x, y)| json!([x, y])).collect()))
                    .collect();
                Ok(json!({"type": "MultiLineString", "coordinates": lines}))
            }
        }
        // Polygon / PolygonZ / PolygonM
        5 | 15 | 25 => {
            let parts = read_parts_and_points(content)?;
            Ok(build_polygon_geojson(parts))
        }
        other => Err(format!("unsupported ESRI Shapefile shape type {other}")),
    }
}

struct DbfField {
    name: String,
    field_type: u8,
    length: usize,
    decimals: u8,
}

/// Parse a dBase III/IV `.dbf` file.
/// Returns one entry per record: `Some(properties)` for active records, `None` for deleted (`*`) records.
fn parse_dbf_records(dbf: &[u8]) -> Result<Vec<Option<Map<String, Value>>>, String> {
    if dbf.len() < 32 {
        return Err("truncated dBase (.dbf) header".to_string());
    }
    let num_records = read_u32_le(dbf, 4)? as usize;
    let header_len = read_u16_le(dbf, 8)? as usize;
    let record_len = read_u16_le(dbf, 10)? as usize;
    if header_len < 32 || header_len > dbf.len() {
        return Err(format!(
            "invalid dBase (.dbf) header length {header_len} (file len {})",
            dbf.len()
        ));
    }
    if record_len == 0 {
        return Err("invalid dBase (.dbf) record length 0".to_string());
    }

    let mut fields = Vec::new();
    let mut pos = 32usize;
    while pos < header_len && dbf[pos] != 0x0D {
        if pos + 32 > header_len {
            break;
        }
        let raw_name = &dbf[pos..pos + 11];
        let name_end = raw_name.iter().position(|&b| b == 0).unwrap_or(11);
        let name = String::from_utf8_lossy(&raw_name[..name_end])
            .trim()
            .to_string();
        let field_type = dbf[pos + 11];
        let length = dbf[pos + 16] as usize;
        let decimals = dbf[pos + 17];
        fields.push(DbfField {
            name,
            field_type,
            length,
            decimals,
        });
        pos += 32;
    }

    let mut records = Vec::with_capacity(num_records);
    let mut rec_pos = header_len;
    for _ in 0..num_records {
        if rec_pos >= dbf.len() || dbf[rec_pos] == 0x1A {
            break;
        }
        if rec_pos + record_len > dbf.len() {
            return Err("truncated dBase (.dbf) record payload".to_string());
        }
        let rec = &dbf[rec_pos..rec_pos + record_len];
        rec_pos += record_len;

        // Byte 0: deletion flag ('*' means deleted)
        if rec[0] == b'*' {
            records.push(None);
            continue;
        }

        let mut map = Map::with_capacity(fields.len());
        let mut f_off = 1usize;
        for f in &fields {
            if f_off + f.length > rec.len() {
                break;
            }
            let raw = &rec[f_off..f_off + f.length];
            f_off += f.length;

            let val = match f.field_type {
                b'C' => {
                    let trimmed_bytes = match raw.iter().position(|&b| b == 0) {
                        Some(idx) => &raw[..idx],
                        None => raw,
                    };
                    Value::String(String::from_utf8_lossy(trimmed_bytes).trim().to_string())
                }
                b'N' | b'F' => {
                    let s = String::from_utf8_lossy(raw);
                    let t = s.trim_matches([' ', '\0']);
                    if t.is_empty() || t.chars().all(|c| c == '*') {
                        Value::Null
                    } else if f.decimals == 0 && !t.contains('.') && !t.contains(['e', 'E']) {
                        if let Ok(iv) = t.parse::<i64>() {
                            json!(iv)
                        } else if let Ok(fv) = t.parse::<f64>()
                            && fv.is_finite()
                        {
                            json!(fv)
                        } else {
                            Value::Null
                        }
                    } else if let Ok(fv) = t.parse::<f64>()
                        && fv.is_finite()
                    {
                        json!(fv)
                    } else {
                        Value::Null
                    }
                }
                b'L' => {
                    let s = String::from_utf8_lossy(raw);
                    match s.trim_matches([' ', '\0']) {
                        "T" | "t" | "Y" | "y" => Value::Bool(true),
                        "F" | "f" | "N" | "n" => Value::Bool(false),
                        _ => Value::Null,
                    }
                }
                b'D' => {
                    let s = String::from_utf8_lossy(raw);
                    let t = s.trim_matches([' ', '\0']);
                    if t.len() == 8 && t.bytes().all(|b| b.is_ascii_digit()) {
                        Value::String(format!("{}-{}-{}", &t[0..4], &t[4..6], &t[6..8]))
                    } else if t.is_empty() {
                        Value::Null
                    } else {
                        Value::String(t.to_string())
                    }
                }
                b'I' => match <[u8; 4]>::try_from(raw) {
                    Ok(arr) => json!(i32::from_le_bytes(arr)),
                    Err(_) => Value::Null,
                },
                b'O' | b'B' => match <[u8; 8]>::try_from(raw) {
                    Ok(arr) => {
                        let fv = f64::from_le_bytes(arr);
                        if fv.is_finite() {
                            json!(fv)
                        } else {
                            Value::Null
                        }
                    }
                    Err(_) => Value::Null,
                },
                _ => Value::String(
                    String::from_utf8_lossy(raw)
                        .trim_matches([' ', '\0'])
                        .to_string(),
                ),
            };
            map.insert(f.name.clone(), val);
        }
        records.push(Some(map));
    }

    Ok(records)
}

/// Read an ESRI Shapefile from raw `.shp`, optional `.dbf`, and optional `.prj` WKT bytes,
/// returning a GeoJSON `FeatureCollection` [`serde_json::Value`].
///
/// When `prj` is provided and parses to a supported projected [`InputCrs`], all coordinates
/// are automatically inverse-projected into WGS84 `(lon, lat)` degrees.
pub fn read_shapefile_bytes(
    shp: &[u8],
    dbf: Option<&[u8]>,
    prj: Option<&str>,
) -> Result<Value, String> {
    if shp.len() < 100 {
        return Err("file too short to be a valid ESRI Shapefile (.shp)".to_string());
    }
    let file_code = read_i32_be(shp, 0)?;
    if file_code != 9994 {
        return Err(format!(
            "invalid ESRI Shapefile magic code {file_code} (expected 9994)"
        ));
    }
    let file_len_words = read_i32_be(shp, 24)?;
    if file_len_words < 50 {
        return Err(format!(
            "invalid ESRI Shapefile header file length {file_len_words} words"
        ));
    }
    let version = read_i32_le(shp, 28)?;
    if version != 1000 {
        return Err(format!(
            "unsupported ESRI Shapefile version {version} (expected 1000)"
        ));
    }
    let expected_bytes = (file_len_words as usize).saturating_mul(2);
    if expected_bytes > shp.len() {
        return Err(format!(
            "truncated Shapefile: header declares {expected_bytes} bytes, got {}",
            shp.len()
        ));
    }
    let end_offset = expected_bytes;

    let dbf_rows = match dbf {
        Some(bytes) => Some(parse_dbf_records(bytes)?),
        None => None,
    };

    let source_crs = prj.and_then(InputCrs::from_wkt);

    let mut features = Vec::new();
    let mut pos = 100usize;
    let mut rec_idx = 0usize;
    while pos + 8 <= end_offset {
        let rec_num = read_i32_be(shp, pos)?;
        let content_words = read_i32_be(shp, pos + 4)?;
        if content_words < 2 {
            return Err(format!(
                "invalid Shapefile record {rec_num} length {content_words} words"
            ));
        }
        let content_len = (content_words as usize)
            .checked_mul(2)
            .ok_or_else(|| "Shapefile record length overflow".to_string())?;
        let content_start = pos + 8;
        let content_end = content_start
            .checked_add(content_len)
            .ok_or_else(|| "Shapefile record end overflow".to_string())?;
        if content_end > end_offset {
            return Err(format!(
                "truncated Shapefile record {rec_num}: need {content_end} bytes, file len {end_offset}"
            ));
        }

        let props_opt = if let Some(rows) = &dbf_rows {
            match rows.get(rec_idx) {
                Some(Some(map)) => Some(map.clone()),
                Some(None) => None, // Deleted DBF record ('*') -> skip cleanly!
                None => Some(Map::new()),
            }
        } else {
            Some(Map::new())
        };

        if let Some(props) = props_opt {
            let mut geom = decode_shp_record(&shp[content_start..content_end])?;
            if let Some(crs) = source_crs
                && !crs.is_geographic()
            {
                inverse_project_geojson_geometry(&crs, &mut geom)?;
            }
            features.push(json!({
                "type": "Feature",
                "id": rec_num,
                "geometry": geom,
                "properties": props
            }));
        }

        pos = content_end;
        rec_idx += 1;
    }

    Ok(json!({
        "type": "FeatureCollection",
        "features": features
    }))
}

/// Read an ESRI Shapefile from disk, automatically discovering sibling `.dbf` and `.prj` files.
pub fn read_shapefile_file(path: &Path) -> Result<Value, String> {
    let shp = std::fs::read(path)
        .map_err(|e| format!("failed to read Shapefile '{}': {e}", path.display()))?;

    let dbf_path = path.with_extension("dbf");
    let dbf_upper = path.with_extension("DBF");
    let dbf = if dbf_path.exists() {
        Some(
            std::fs::read(&dbf_path)
                .map_err(|e| format!("failed to read DBF '{}': {e}", dbf_path.display()))?,
        )
    } else if dbf_upper.exists() {
        Some(
            std::fs::read(&dbf_upper)
                .map_err(|e| format!("failed to read DBF '{}': {e}", dbf_upper.display()))?,
        )
    } else {
        None
    };

    let prj_path = path.with_extension("prj");
    let prj_upper = path.with_extension("PRJ");
    let prj = if prj_path.exists() {
        Some(
            std::fs::read_to_string(&prj_path)
                .map_err(|e| format!("failed to read PRJ '{}': {e}", prj_path.display()))?,
        )
    } else if prj_upper.exists() {
        Some(
            std::fs::read_to_string(&prj_upper)
                .map_err(|e| format!("failed to read PRJ '{}': {e}", prj_upper.display()))?,
        )
    } else {
        None
    };

    read_shapefile_bytes(&shp, dbf.as_deref(), prj.as_deref())
}

/// Parse an ESRI Shapefile directly into [`GeoJsonFeature`] items (extracting exterior polygon rings,
/// ids, and properties, with automatic `.prj` reprojection to WGS84).
pub fn parse_shapefile_features(
    shp: &[u8],
    dbf: Option<&[u8]>,
    prj: Option<&str>,
) -> Result<Vec<GeoJsonFeature>, String> {
    let fc = read_shapefile_bytes(shp, dbf, prj)?;
    parse_geojson_features(&fc.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_shp(shape_type: i32, records: &[Vec<u8>]) -> Vec<u8> {
        let mut body = Vec::new();
        for (idx, content) in records.iter().enumerate() {
            body.extend_from_slice(&((idx + 1) as i32).to_be_bytes());
            body.extend_from_slice(&((content.len() / 2) as i32).to_be_bytes());
            body.extend_from_slice(content);
        }
        let total_words = ((100 + body.len()) / 2) as i32;
        let mut hdr = vec![0u8; 100];
        hdr[0..4].copy_from_slice(&9994i32.to_be_bytes());
        hdr[24..28].copy_from_slice(&total_words.to_be_bytes());
        hdr[28..32].copy_from_slice(&1000i32.to_le_bytes());
        hdr[32..36].copy_from_slice(&shape_type.to_le_bytes());
        hdr.extend_from_slice(&body);
        hdr
    }

    fn rec_point(x: f64, y: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(20);
        out.extend_from_slice(&1i32.to_le_bytes());
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        out
    }

    fn rec_point_z(x: f64, y: f64, z: f64, m: f64) -> Vec<u8> {
        let mut out = Vec::with_capacity(36);
        out.extend_from_slice(&11i32.to_le_bytes());
        out.extend_from_slice(&x.to_le_bytes());
        out.extend_from_slice(&y.to_le_bytes());
        out.extend_from_slice(&z.to_le_bytes());
        out.extend_from_slice(&m.to_le_bytes());
        out
    }

    fn rec_poly_or_line(shape_type: i32, parts: &[&[(f64, f64)]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&shape_type.to_le_bytes());
        out.extend_from_slice(&[0u8; 32]); // bbox
        out.extend_from_slice(&(parts.len() as i32).to_le_bytes());
        let total_pts: usize = parts.iter().map(|p| p.len()).sum();
        out.extend_from_slice(&(total_pts as i32).to_le_bytes());
        let mut offset = 0i32;
        for p in parts {
            out.extend_from_slice(&offset.to_le_bytes());
            offset += p.len() as i32;
        }
        for p in parts {
            for &(x, y) in *p {
                out.extend_from_slice(&x.to_le_bytes());
                out.extend_from_slice(&y.to_le_bytes());
            }
        }
        out
    }

    fn build_dbf(fields: &[(&str, u8, u8, u8)], rows: &[(bool, &[&str])]) -> Vec<u8> {
        let header_len = 32 + fields.len() * 32 + 1;
        let record_len: usize = 1 + fields.iter().map(|f| f.2 as usize).sum::<usize>();
        let mut out = vec![0u8; 32];
        out[0] = 0x03; // dBase III
        out[4..8].copy_from_slice(&(rows.len() as u32).to_le_bytes());
        out[8..10].copy_from_slice(&(header_len as u16).to_le_bytes());
        out[10..12].copy_from_slice(&(record_len as u16).to_le_bytes());
        for &(name, ftype, flen, fdec) in fields {
            let mut fdesc = [0u8; 32];
            let nb = name.as_bytes();
            let copy_n = nb.len().min(10);
            fdesc[..copy_n].copy_from_slice(&nb[..copy_n]);
            fdesc[11] = ftype;
            fdesc[16] = flen;
            fdesc[17] = fdec;
            out.extend_from_slice(&fdesc);
        }
        out.push(0x0D);
        for &(deleted, vals) in rows {
            out.push(if deleted { b'*' } else { b' ' });
            for (field, &val) in fields.iter().zip(vals.iter()) {
                let mut cell = vec![b' '; field.2 as usize];
                let vb = val.as_bytes();
                let copy_n = vb.len().min(cell.len());
                cell[..copy_n].copy_from_slice(&vb[..copy_n]);
                out.extend_from_slice(&cell);
            }
        }
        out.push(0x1A);
        out
    }

    #[test]
    fn reads_points_polylines_dbf_attributes_and_skips_deleted_records() {
        let shp = build_shp(
            1,
            &[
                rec_point(4.9, 52.37),
                rec_point(0.0, 0.0), // deleted in DBF
                rec_point_z(2.35, 48.86, 35.0, 1.0),
            ],
        );
        let dbf = build_dbf(
            &[
                ("NAME", b'C', 12, 0),
                ("POP", b'N', 8, 0),
                ("TEMP", b'F', 8, 2),
                ("CAPITAL", b'L', 1, 0),
                ("DATE", b'D', 8, 0),
            ],
            &[
                (false, &["Amsterdam", "872680", "10.50", "T", "20260401"]),
                (true, &["Deleted", "0", "0.00", "F", "20260101"]),
                (false, &["Paris", "2161000", "12.25", "Y", "20260515"]),
            ],
        );

        let fc = read_shapefile_bytes(&shp, Some(&dbf), None).unwrap();
        let feats = fc["features"].as_array().unwrap();
        assert_eq!(feats.len(), 2);
        assert_eq!(feats[0]["properties"]["NAME"], "Amsterdam");
        assert_eq!(feats[0]["properties"]["POP"], 872680);
        assert_eq!(feats[0]["properties"]["TEMP"], 10.5);
        assert_eq!(feats[0]["properties"]["CAPITAL"], true);
        assert_eq!(feats[0]["properties"]["DATE"], "2026-04-01");
        assert_eq!(feats[0]["geometry"]["coordinates"], json!([4.9, 52.37]));

        assert_eq!(feats[1]["properties"]["NAME"], "Paris");
        assert_eq!(feats[1]["geometry"]["coordinates"], json!([2.35, 48.86]));

        // PolyLine test
        let line_shp = build_shp(
            3,
            &[rec_poly_or_line(
                3,
                &[&[(0.0, 0.0), (5.0, 5.0)], &[(10.0, 0.0), (15.0, 5.0)]],
            )],
        );
        let line_fc = read_shapefile_bytes(&line_shp, None, None).unwrap();
        assert_eq!(
            line_fc["features"][0]["geometry"]["type"],
            "MultiLineString"
        );
    }

    #[test]
    fn classifies_shapefile_cw_outer_rings_and_ccw_holes() {
        // Shapefile convention: CW outer ring, CCW hole ring inside it, plus a 2nd CW outer island.
        let outer1: &[(f64, f64)] = &[
            (0.0, 0.0),
            (0.0, 10.0),
            (10.0, 10.0),
            (10.0, 0.0),
            (0.0, 0.0),
        ]; // CW (signed area < 0)
        let hole1: &[(f64, f64)] = &[(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0), (2.0, 2.0)]; // CCW (signed area > 0)
        let outer2: &[(f64, f64)] = &[
            (20.0, 0.0),
            (20.0, 4.0),
            (24.0, 4.0),
            (24.0, 0.0),
            (20.0, 0.0),
        ]; // CW island

        // Single polygon with hole
        let shp1 = build_shp(5, &[rec_poly_or_line(5, &[outer1, hole1])]);
        let fc1 = read_shapefile_bytes(&shp1, None, None).unwrap();
        let g1 = &fc1["features"][0]["geometry"];
        assert_eq!(g1["type"], "Polygon");
        assert_eq!(g1["coordinates"].as_array().unwrap().len(), 2);

        // MultiPolygon (outer1 with hole1 + outer2 without holes)
        let shp2 = build_shp(5, &[rec_poly_or_line(5, &[outer1, hole1, outer2])]);
        let fc2 = read_shapefile_bytes(&shp2, None, None).unwrap();
        let g2 = &fc2["features"][0]["geometry"];
        assert_eq!(g2["type"], "MultiPolygon");
        let polys = g2["coordinates"].as_array().unwrap();
        assert_eq!(polys.len(), 2);
        assert_eq!(polys[0].as_array().unwrap().len(), 2); // outer1 + hole1
        assert_eq!(polys[1].as_array().unwrap().len(), 1); // outer2 only

        // parse_shapefile_features extracts the 2 exterior rings
        let parsed = parse_shapefile_features(&shp2, None, None).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].rings.len(), 2);
    }

    #[test]
    fn auto_reprojects_projected_utm_and_epsg3035_prj() {
        // Brussels in EPSG:3035 LAEA Europe -> inverse projects to ~(4.3517, 50.8503)
        let (bx, by) = InputCrs::EPSG_3035.forward(4.3517, 50.8503).unwrap();
        let shp_3035 = build_shp(1, &[rec_point(bx, by)]);
        let prj_3035 = r#"PROJCS["ETRS89_LAEA_Europe",GEOGCS["GCS_ETRS_1989",DATUM["D_ETRS_1989",SPHEROID["GRS_1980",6378137,298.257222101]],PRIMEM["Greenwich",0],UNIT["Degree",0.017453292519943295]],PROJECTION["Lambert_Azimuthal_Equal_Area"],PARAMETER["latitude_of_center",52],PARAMETER["longitude_of_center",10],PARAMETER["false_easting",4321000],PARAMETER["false_northing",3210000],UNIT["Meter",1]]"#;
        let fc = read_shapefile_bytes(&shp_3035, None, Some(prj_3035)).unwrap();
        let coords = fc["features"][0]["geometry"]["coordinates"]
            .as_array()
            .unwrap();
        let lon = coords[0].as_f64().unwrap();
        let lat = coords[1].as_f64().unwrap();
        assert!((lon - 4.3517).abs() < 1e-6, "got lon={lon}");
        assert!((lat - 50.8503).abs() < 1e-6, "got lat={lat}");

        // Eiffel Tower in UTM 31N -> inverse projects to ~(2.294481, 48.858370)
        let utm31 = InputCrs::from_epsg(32631).unwrap();
        let (ex, ey) = utm31.forward(2.294481, 48.858370).unwrap();
        let shp_utm = build_shp(1, &[rec_point(ex, ey)]);
        let prj_utm = r#"PROJCS["WGS 84 / UTM zone 31N",GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.017453292519943295]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",3],PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],PARAMETER["false_northing",0],UNIT["metre",1]]"#;
        let fc_utm = read_shapefile_bytes(&shp_utm, None, Some(prj_utm)).unwrap();
        let ucoords = fc_utm["features"][0]["geometry"]["coordinates"]
            .as_array()
            .unwrap();
        assert!((ucoords[0].as_f64().unwrap() - 2.294481).abs() < 1e-6);
        assert!((ucoords[1].as_f64().unwrap() - 48.858370).abs() < 1e-6);
    }

    #[test]
    fn rejects_truncated_or_corrupt_shapefile_and_dbf_without_panic() {
        let valid_shp = build_shp(1, &[rec_point(10.0, 20.0)]);
        for cut in [0, 4, 24, 99, 104, 112, valid_shp.len() - 1] {
            assert!(
                read_shapefile_bytes(&valid_shp[..cut], None, None).is_err(),
                "expected Err on Shapefile truncated to {cut} bytes"
            );
        }
        // Truncated .dbf paired with valid .shp must return Err cleanly.
        assert!(read_shapefile_bytes(&valid_shp, Some(&[0u8; 10]), None).is_err());
        let mut bad_dbf = vec![0u8; 36];
        bad_dbf[4..8].copy_from_slice(&1_u32.to_le_bytes());
        bad_dbf[8..10].copy_from_slice(&32_u16.to_le_bytes());
        bad_dbf[10..12].copy_from_slice(&16_u16.to_le_bytes());
        assert!(read_shapefile_bytes(&valid_shp, Some(&bad_dbf), None).is_err());
    }
}
