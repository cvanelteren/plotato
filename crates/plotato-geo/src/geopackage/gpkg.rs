use super::sqlite::{SqliteReader, SqliteValue};
use crate::bytes::{read_i32_be, read_i32_le};
use crate::crs::{InputCrs, inverse_project_geojson_geometry};
use crate::wkb::parse_wkb_to_geojson_value;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
struct ColumnDef {
    name: String,
    is_rowid_alias: bool,
}

/// Extract ordered column definitions (including `INTEGER PRIMARY KEY` rowid aliases)
/// from a SQLite `CREATE TABLE (...)` SQL statement.
fn parse_create_table_columns(sql: &str) -> Vec<ColumnDef> {
    let bytes = sql.as_bytes();
    let mut open_idx = None;
    let mut close_idx = None;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_backtick = false;
    let mut in_bracket = false;
    let mut depth = 0usize;

    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if !in_single && !in_double && !in_backtick && !in_bracket {
            if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
                continue;
            }
        }
        match b {
            b'\'' if !in_double && !in_backtick && !in_bracket => in_single = !in_single,
            b'"' if !in_single && !in_backtick && !in_bracket => in_double = !in_double,
            b'`' if !in_single && !in_double && !in_bracket => in_backtick = !in_backtick,
            b'[' if !in_single && !in_double && !in_backtick => in_bracket = true,
            b']' if in_bracket => in_bracket = false,
            b'(' if !in_single && !in_double && !in_backtick && !in_bracket => {
                if depth == 0 && open_idx.is_none() {
                    open_idx = Some(i);
                }
                depth += 1;
            }
            b')' if !in_single && !in_double && !in_backtick && !in_bracket => {
                depth = depth.saturating_sub(1);
                if depth == 0 && open_idx.is_some() {
                    close_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
        i += 1;
    }

    let (Some(start), Some(end)) = (open_idx, close_idx) else {
        return Vec::new();
    };
    let body = &sql[start + 1..end];

    // Split top-level comma-separated clauses inside CREATE TABLE (...)
    let mut clauses = Vec::new();
    let mut c_start = 0usize;
    let mut depth = 0usize;
    let mut in_s = false;
    let mut in_d = false;
    let mut in_bt = false;
    let mut in_br = false;
    for (idx, &b) in body.as_bytes().iter().enumerate() {
        match b {
            b'\'' if !in_d && !in_bt && !in_br => in_s = !in_s,
            b'"' if !in_s && !in_bt && !in_br => in_d = !in_d,
            b'`' if !in_s && !in_d && !in_br => in_bt = !in_bt,
            b'[' if !in_s && !in_d && !in_bt => in_br = true,
            b']' if in_br => in_br = false,
            b'(' if !in_s && !in_d && !in_bt && !in_br => depth += 1,
            b')' if !in_s && !in_d && !in_bt && !in_br => depth = depth.saturating_sub(1),
            b',' if depth == 0 && !in_s && !in_d && !in_bt && !in_br => {
                clauses.push(body[c_start..idx].trim());
                c_start = idx + 1;
            }
            _ => {}
        }
    }
    if c_start <= body.len() {
        let tail = body[c_start..].trim();
        if !tail.is_empty() {
            clauses.push(tail);
        }
    }

    let mut cols = Vec::new();
    for clause in clauses {
        let trimmed = clause.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (col_name, rest) = extract_sql_identifier(trimmed);
        if col_name.is_empty() {
            continue;
        }
        // Skip table-level constraints (unquoted keyword)
        let first_char = trimmed.as_bytes()[0];
        let is_quoted = matches!(first_char, b'"' | b'`' | b'[');
        if !is_quoted {
            let low = col_name.to_ascii_lowercase();
            if matches!(
                low.as_str(),
                "primary" | "foreign" | "unique" | "check" | "constraint"
            ) {
                continue;
            }
        }
        let tokens: Vec<String> = rest
            .split_whitespace()
            .map(|t| t.trim_matches(['(', ')', ',']).to_ascii_lowercase())
            .collect();
        let is_integer_type = tokens.first().is_some_and(|t| t == "integer");
        let has_primary_key = tokens
            .windows(2)
            .any(|w| w[0] == "primary" && w[1] == "key");
        let has_desc = tokens.iter().any(|t| t == "desc");
        cols.push(ColumnDef {
            name: col_name,
            is_rowid_alias: is_integer_type && has_primary_key && !has_desc,
        });
    }
    cols
}

fn extract_sql_identifier(s: &str) -> (String, &str) {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return (String::new(), "");
    }
    match bytes[0] {
        b'"' => {
            if let Some(end) = s[1..].find('"') {
                return (s[1..1 + end].to_string(), &s[2 + end..]);
            }
        }
        b'`' => {
            if let Some(end) = s[1..].find('`') {
                return (s[1..1 + end].to_string(), &s[2 + end..]);
            }
        }
        b'[' => {
            if let Some(end) = s[1..].find(']') {
                return (s[1..1 + end].to_string(), &s[2 + end..]);
            }
        }
        _ => {}
    }
    let end = s
        .find(|c: char| c.is_whitespace() || c == '(' || c == ',')
        .unwrap_or(s.len());
    (s[..end].to_string(), &s[end..])
}

struct TableEntry {
    name: String,
    root_page: u32,
    sql: String,
}

fn read_sqlite_master(db: &SqliteReader<'_>) -> Result<HashMap<String, TableEntry>, String> {
    let rows = db.scan_table(1)?;
    let mut tables = HashMap::new();
    for (_, cols) in rows {
        if cols.len() < 5 {
            continue;
        }
        let Some(kind) = cols[0].as_str() else {
            continue;
        };
        if !kind.eq_ignore_ascii_case("table") {
            continue;
        }
        let Some(name) = cols[2].as_str().or_else(|| cols[1].as_str()) else {
            continue;
        };
        let Some(root_i64) = cols[3].as_i64() else {
            continue;
        };
        if root_i64 <= 0 {
            continue;
        }
        let sql = cols[4].as_str().unwrap_or_default().to_string();
        tables.insert(
            name.to_ascii_lowercase(),
            TableEntry {
                name: name.to_string(),
                root_page: root_i64 as u32,
                sql,
            },
        );
    }
    Ok(tables)
}

fn col_index(cols: &[ColumnDef], name: &str, fallback: usize) -> usize {
    cols.iter()
        .position(|c| c.name.eq_ignore_ascii_case(name))
        .unwrap_or(fallback)
}

/// Strip an OGC GeoPackage Binary (`GP`) header + optional envelope and decode the embedded WKB.
/// Returns `(srid, GeoJSON geometry Value)`.
fn decode_gpkg_geometry(blob: &[u8]) -> Result<(i32, Value), String> {
    if blob.len() < 8 {
        return Err("truncated GeoPackage Binary geometry header".to_string());
    }
    if &blob[0..2] != b"GP" {
        // Fallback: allow raw WKB if a non-standard writer omitted the GP header
        let geom = parse_wkb_to_geojson_value(blob)?;
        return Ok((0, geom));
    }
    let flags = blob[3];
    let little_endian = (flags & 0x01) != 0;
    let envelope_code = (flags >> 1) & 0x07;
    let is_empty = (flags & 0x10) != 0;

    let srid = if little_endian {
        read_i32_le(blob, 4, "GeoPackage Binary SRID")?
    } else {
        read_i32_be(blob, 4, "GeoPackage Binary SRID")?
    };

    let env_bytes = match envelope_code {
        0 => 0usize,
        1 => 32usize, // [minx, maxx, miny, maxy]
        2 => 48usize, // + [minz, maxz]
        3 => 48usize, // + [minm, maxm]
        4 => 64usize, // + [minz, maxz, minm, maxm]
        other => {
            return Err(format!(
                "invalid GeoPackage Binary envelope indicator {other}"
            ));
        }
    };

    if is_empty {
        return Ok((srid, Value::Null));
    }

    let wkb_start = 8 + env_bytes;
    if wkb_start >= blob.len() {
        return Err("truncated GeoPackage Binary geometry payload".to_string());
    }
    let geom = parse_wkb_to_geojson_value(&blob[wkb_start..])?;
    Ok((srid, geom))
}

fn resolve_srs_map(
    db: &SqliteReader<'_>,
    tables: &HashMap<String, TableEntry>,
) -> Result<HashMap<i32, Option<InputCrs>>, String> {
    let mut map = HashMap::new();
    let Some(entry) = tables.get("gpkg_spatial_ref_sys") else {
        return Ok(map);
    };
    let cols = parse_create_table_columns(&entry.sql);
    let idx_srs_id = col_index(&cols, "srs_id", 1);
    let idx_org = col_index(&cols, "organization", 2);
    let idx_org_id = col_index(&cols, "organization_coordsys_id", 3);
    let idx_def = col_index(&cols, "definition", 4);
    let idx_def2 = cols
        .iter()
        .position(|c| c.name.eq_ignore_ascii_case("definition_12_063"));

    let rows = db.scan_table(entry.root_page)?;
    for (rowid, vals) in rows {
        let srs_id_i64 = match vals.get(idx_srs_id) {
            Some(SqliteValue::Int(v)) => *v,
            Some(SqliteValue::Null) if cols.get(idx_srs_id).is_some_and(|c| c.is_rowid_alias) => {
                rowid
            }
            _ => continue,
        };
        let Ok(srs_id) = i32::try_from(srs_id_i64) else {
            continue;
        };

        let mut parsed: Option<InputCrs> = None;
        if let (Some(org), Some(org_code)) = (
            vals.get(idx_org).and_then(SqliteValue::as_str),
            vals.get(idx_org_id).and_then(SqliteValue::as_i64),
        ) && org.eq_ignore_ascii_case("EPSG")
            && org_code > 0
        {
            parsed = InputCrs::from_epsg(org_code as u32);
        }
        if parsed.is_none()
            && let Some(def) = vals.get(idx_def).and_then(SqliteValue::as_str)
            && !def.eq_ignore_ascii_case("undefined")
        {
            parsed = InputCrs::from_wkt(def);
        }
        if parsed.is_none()
            && let Some(i2) = idx_def2
            && let Some(def2) = vals.get(i2).and_then(SqliteValue::as_str)
            && !def2.eq_ignore_ascii_case("undefined")
        {
            parsed = InputCrs::from_wkt(def2);
        }
        if parsed.is_none() && srs_id > 0 {
            parsed = InputCrs::from_epsg(srs_id as u32);
        }
        map.insert(srs_id, parsed);
    }
    Ok(map)
}

/// List all vector feature layer names declared in a GeoPackage (`.gpkg`) byte buffer.
pub fn list_geopackage_layers(bytes: &[u8]) -> Result<Vec<String>, String> {
    let db = SqliteReader::open(bytes)?;
    let tables = read_sqlite_master(&db)?;

    if let Some(contents) = tables.get("gpkg_contents") {
        let cols = parse_create_table_columns(&contents.sql);
        let idx_table = col_index(&cols, "table_name", 0);
        let idx_type = col_index(&cols, "data_type", 1);
        let rows = db.scan_table(contents.root_page)?;
        let mut layers = Vec::new();
        for (_, vals) in rows {
            let Some(tname) = vals.get(idx_table).and_then(SqliteValue::as_str) else {
                continue;
            };
            let dtype = vals
                .get(idx_type)
                .and_then(SqliteValue::as_str)
                .unwrap_or("");
            if dtype.eq_ignore_ascii_case("features") {
                layers.push(tname.to_string());
            }
        }
        return Ok(layers);
    }

    if let Some(gcols) = tables.get("gpkg_geometry_columns") {
        let cols = parse_create_table_columns(&gcols.sql);
        let idx_table = col_index(&cols, "table_name", 0);
        let rows = db.scan_table(gcols.root_page)?;
        let mut layers = Vec::new();
        for (_, vals) in rows {
            if let Some(tname) = vals.get(idx_table).and_then(SqliteValue::as_str) {
                layers.push(tname.to_string());
            }
        }
        return Ok(layers);
    }

    Err("GeoPackage missing gpkg_contents and gpkg_geometry_columns metadata tables".to_string())
}

/// Read a vector feature layer from a GeoPackage (`.gpkg`) byte buffer into a GeoJSON
/// `FeatureCollection` [`serde_json::Value`].
///
/// When `layer` is `None`, reads the first feature layer listed in `gpkg_contents`.
/// Projected layers with a supported `srs_id` / WKT definition are automatically
/// inverse-projected to WGS84 `(lon, lat)` degrees.
pub fn read_geopackage_bytes(bytes: &[u8], layer: Option<&str>) -> Result<Value, String> {
    let db = SqliteReader::open(bytes)?;
    let tables = read_sqlite_master(&db)?;

    let layers = list_geopackage_layers(bytes)?;
    let target_layer = match layer {
        Some(name) => name.to_string(),
        None => layers
            .into_iter()
            .next()
            .ok_or_else(|| "GeoPackage contains no vector feature layers".to_string())?,
    };

    // Look up geometry column name and layer srs_id from gpkg_geometry_columns
    let mut geom_col_name: Option<String> = None;
    let mut layer_srs_id: Option<i32> = None;

    if let Some(gcols) = tables.get("gpkg_geometry_columns") {
        let cols = parse_create_table_columns(&gcols.sql);
        let idx_table = col_index(&cols, "table_name", 0);
        let idx_col = col_index(&cols, "column_name", 1);
        let idx_srs = col_index(&cols, "srs_id", 3);
        let rows = db.scan_table(gcols.root_page)?;
        for (_, vals) in rows {
            if let Some(tname) = vals.get(idx_table).and_then(SqliteValue::as_str)
                && tname.eq_ignore_ascii_case(&target_layer)
            {
                geom_col_name = vals
                    .get(idx_col)
                    .and_then(SqliteValue::as_str)
                    .map(ToString::to_string);
                layer_srs_id = vals
                    .get(idx_srs)
                    .and_then(SqliteValue::as_i64)
                    .and_then(|v| i32::try_from(v).ok());
                break;
            }
        }
    }

    if layer_srs_id.is_none()
        && let Some(contents) = tables.get("gpkg_contents")
    {
        let cols = parse_create_table_columns(&contents.sql);
        let idx_table = col_index(&cols, "table_name", 0);
        let idx_srs = col_index(&cols, "srs_id", 9);
        let rows = db.scan_table(contents.root_page)?;
        for (_, vals) in rows {
            if let Some(tname) = vals.get(idx_table).and_then(SqliteValue::as_str)
                && tname.eq_ignore_ascii_case(&target_layer)
            {
                layer_srs_id = vals
                    .get(idx_srs)
                    .and_then(SqliteValue::as_i64)
                    .and_then(|v| i32::try_from(v).ok());
                break;
            }
        }
    }

    let table_entry = tables
        .get(&target_layer.to_ascii_lowercase())
        .ok_or_else(|| format!("GeoPackage layer table '{target_layer}' not found"))?;
    let col_defs = parse_create_table_columns(&table_entry.sql);

    let geom_col_idx = geom_col_name
        .as_deref()
        .and_then(|gc| {
            col_defs
                .iter()
                .position(|c| c.name.eq_ignore_ascii_case(gc))
        })
        .or_else(|| {
            col_defs.iter().position(|c| {
                c.name.eq_ignore_ascii_case("geom") || c.name.eq_ignore_ascii_case("geometry")
            })
        });

    let srs_map = resolve_srs_map(&db, &tables)?;
    let resolve_crs = |srid: i32| -> Option<InputCrs> {
        if let Some(opt) = srs_map.get(&srid) {
            *opt
        } else if srid > 0 {
            InputCrs::from_epsg(srid as u32)
        } else {
            None
        }
    };
    let default_crs = layer_srs_id.and_then(resolve_crs);

    let rows = db.scan_table(table_entry.root_page)?;
    let mut features = Vec::with_capacity(rows.len());

    for (rowid, vals) in rows {
        let mut geom = Value::Null;
        let mut props = Map::new();

        for (idx, val) in vals.iter().enumerate() {
            if Some(idx) == geom_col_idx {
                if let Some(blob) = val.as_blob() {
                    let (geom_srid, mut decoded) = decode_gpkg_geometry(blob)?;
                    let effective_crs = if geom_srid > 0 {
                        resolve_crs(geom_srid).or(default_crs)
                    } else {
                        default_crs
                    };
                    if let Some(crs) = effective_crs
                        && !crs.is_geographic()
                    {
                        inverse_project_geojson_geometry(&crs, &mut decoded)?;
                    }
                    geom = decoded;
                }
                continue;
            }

            let col_name = col_defs
                .get(idx)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| format!("col_{idx}"));
            let is_rowid = col_defs.get(idx).is_some_and(|c| c.is_rowid_alias);
            let json_val = match val {
                SqliteValue::Null if is_rowid => json!(rowid),
                other => other.to_json_value(),
            };
            props.insert(col_name, json_val);
        }

        features.push(json!({
            "type": "Feature",
            "id": rowid,
            "geometry": geom,
            "properties": props
        }));
    }

    Ok(json!({
        "type": "FeatureCollection",
        "name": table_entry.name,
        "features": features
    }))
}

/// Read a vector feature layer from a GeoPackage (`.gpkg`) file on disk.
pub fn read_geopackage_file(path: &Path, layer: Option<&str>) -> Result<Value, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read GeoPackage '{}': {e}", path.display()))?;
    read_geopackage_bytes(&bytes, layer)
}
