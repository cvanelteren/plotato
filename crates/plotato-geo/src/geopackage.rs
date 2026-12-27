//! Pure-Rust read-only OGC GeoPackage (`.gpkg`) reader with zero C dependencies.
//!
//! Embeds a compact, bounds-checked pure-Rust SQLite3 B-tree page reader (supporting
//! interior & leaf table B-tree pages, overflow page chains, varint decoding, serial types
//! 0..=13+ including blobs/UTF-8/UTF-16/integers/IEEE-754 floats, and `INTEGER PRIMARY KEY`
//! rowid aliases) that reads `sqlite_master` -> `gpkg_contents` -> `gpkg_geometry_columns`
//! -> `gpkg_spatial_ref_sys` -> feature tables, strips OGC GeoPackage Binary (`GP`) headers
//! and optional envelopes, decodes WKB via [`crate::wkb::parse_wkb_to_geojson_value`], and
//! automatically inverse-projects supported projected SRS layers to WGS84 `(lon, lat)`.

use crate::crs::{InputCrs, inverse_project_geojson_geometry};
use crate::wkb::parse_wkb_to_geojson_value;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Maximum payload size permitted for a single SQLite record (64 MiB).
const MAX_RECORD_PAYLOAD: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
enum SqliteValue {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl SqliteValue {
    fn as_str(&self) -> Option<&str> {
        match self {
            SqliteValue::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_i64(&self) -> Option<i64> {
        match self {
            SqliteValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    fn as_blob(&self) -> Option<&[u8]> {
        match self {
            SqliteValue::Blob(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    fn to_json_value(&self) -> Value {
        match self {
            SqliteValue::Null => Value::Null,
            SqliteValue::Int(i) => json!(i),
            SqliteValue::Float(f) => {
                if f.is_finite() {
                    json!(f)
                } else {
                    Value::Null
                }
            }
            SqliteValue::Text(s) => Value::String(s.clone()),
            SqliteValue::Blob(b) => {
                let mut hex = String::with_capacity(b.len() * 2);
                for byte in b {
                    use std::fmt::Write;
                    let _ = write!(&mut hex, "{byte:02x}");
                }
                Value::String(hex)
            }
        }
    }
}

struct SqliteReader<'a> {
    data: &'a [u8],
    page_size: usize,
    usable_size: usize,
    page_count: usize,
    text_encoding: u32,
}

impl<'a> SqliteReader<'a> {
    fn open(data: &'a [u8]) -> Result<Self, String> {
        if data.len() < 100 {
            return Err("file too short to be a valid SQLite3 / GeoPackage database".to_string());
        }
        if &data[0..16] != b"SQLite format 3\0" {
            return Err("invalid SQLite3 header magic (expected 'SQLite format 3')".to_string());
        }
        let raw_ps = u16::from_be_bytes([data[16], data[17]]);
        let page_size = if raw_ps == 1 {
            65_536usize
        } else {
            raw_ps as usize
        };
        if page_size < 512 || !page_size.is_power_of_two() || data.len() < page_size {
            return Err(format!(
                "invalid SQLite3 page size {page_size} for database length {}",
                data.len()
            ));
        }
        let reserved = data[20] as usize;
        if reserved + 40 >= page_size {
            return Err(format!(
                "invalid SQLite3 reserved space {reserved} for page size {page_size}"
            ));
        }
        let usable_size = page_size - reserved;
        let text_encoding = u32::from_be_bytes([data[56], data[57], data[58], data[59]]);
        let page_count = data.len() / page_size;
        Ok(Self {
            data,
            page_size,
            usable_size,
            page_count,
            text_encoding,
        })
    }

    fn page(&self, page_no: u32) -> Result<&'a [u8], String> {
        if page_no == 0 || (page_no as usize) > self.page_count {
            return Err(format!(
                "SQLite3 page number {page_no} out of range 1..={}",
                self.page_count
            ));
        }
        let start = (page_no as usize - 1) * self.page_size;
        Ok(&self.data[start..start + self.page_size])
    }

    /// Scan all rows `(rowid, columns)` of a SQLite table B-tree rooted at `root_page`.
    fn scan_table(&self, root_page: u32) -> Result<Vec<(i64, Vec<SqliteValue>)>, String> {
        let mut rows = Vec::new();
        let mut visited = HashSet::new();
        self.scan_table_page(root_page, &mut visited, &mut rows)?;
        Ok(rows)
    }

    fn scan_table_page(
        &self,
        page_no: u32,
        visited: &mut HashSet<u32>,
        out: &mut Vec<(i64, Vec<SqliteValue>)>,
    ) -> Result<(), String> {
        if !visited.insert(page_no) {
            return Err(format!(
                "cycle detected in SQLite3 B-tree at page {page_no}"
            ));
        }
        let page = self.page(page_no)?;
        let hdr_off = if page_no == 1 { 100usize } else { 0usize };
        if hdr_off + 8 > self.usable_size {
            return Err(format!("truncated SQLite3 B-tree header on page {page_no}"));
        }
        let page_type = page[hdr_off];
        let cell_count = u16::from_be_bytes([page[hdr_off + 3], page[hdr_off + 4]]) as usize;

        match page_type {
            // Interior table B-tree page
            0x05 => {
                if hdr_off + 12 > self.usable_size {
                    return Err(format!(
                        "truncated SQLite3 interior page header on page {page_no}"
                    ));
                }
                let right_child =
                    u32::from_be_bytes(page[hdr_off + 8..hdr_off + 12].try_into().unwrap());
                let ptr_base = hdr_off + 12;
                let ptr_end = ptr_base
                    .checked_add(cell_count.checked_mul(2).ok_or("cell pointer overflow")?)
                    .ok_or("cell pointer end overflow")?;
                if ptr_end > self.usable_size {
                    return Err(format!(
                        "truncated SQLite3 interior cell pointers on page {page_no}"
                    ));
                }
                for i in 0..cell_count {
                    let cell_off =
                        u16::from_be_bytes([page[ptr_base + i * 2], page[ptr_base + i * 2 + 1]])
                            as usize;
                    if cell_off + 4 > self.usable_size {
                        return Err(format!(
                            "invalid SQLite3 interior cell offset {cell_off} on page {page_no}"
                        ));
                    }
                    let left_child =
                        u32::from_be_bytes(page[cell_off..cell_off + 4].try_into().unwrap());
                    self.scan_table_page(left_child, visited, out)?;
                }
                self.scan_table_page(right_child, visited, out)?;
                Ok(())
            }
            // Leaf table B-tree page
            0x0D => {
                let ptr_base = hdr_off + 8;
                let ptr_end = ptr_base
                    .checked_add(cell_count.checked_mul(2).ok_or("cell pointer overflow")?)
                    .ok_or("cell pointer end overflow")?;
                if ptr_end > self.usable_size {
                    return Err(format!(
                        "truncated SQLite3 leaf cell pointers on page {page_no}"
                    ));
                }
                let u = self.usable_size;
                let x = u - 35;
                let m = ((u - 12) * 32 / 255).saturating_sub(23);

                for i in 0..cell_count {
                    let cell_off =
                        u16::from_be_bytes([page[ptr_base + i * 2], page[ptr_base + i * 2 + 1]])
                            as usize;
                    if cell_off >= self.usable_size {
                        return Err(format!(
                            "invalid SQLite3 leaf cell offset {cell_off} on page {page_no}"
                        ));
                    }
                    let (payload_u64, pos1) = read_varint(page, cell_off)?;
                    let (rowid_u64, pos2) = read_varint(page, pos1)?;
                    let rowid = rowid_u64 as i64;
                    let p_len = usize::try_from(payload_u64)
                        .map_err(|_| "SQLite3 record payload size overflow".to_string())?;
                    if p_len > MAX_RECORD_PAYLOAD {
                        return Err(format!(
                            "SQLite3 record payload {p_len} exceeds safe limit {MAX_RECORD_PAYLOAD}"
                        ));
                    }

                    let vals = if p_len <= x {
                        if pos2.checked_add(p_len).is_none_or(|end| end > u) {
                            return Err(format!(
                                "truncated local SQLite3 cell payload on page {page_no}"
                            ));
                        }
                        decode_record(&page[pos2..pos2 + p_len], self.text_encoding)?
                    } else {
                        let k = m + ((p_len - m) % (u - 4));
                        let local_len = if k <= x { k } else { m };
                        if pos2.checked_add(local_len + 4).is_none_or(|end| end > u) {
                            return Err(format!(
                                "truncated overflowed SQLite3 cell on page {page_no}"
                            ));
                        }
                        let mut full = Vec::with_capacity(p_len);
                        full.extend_from_slice(&page[pos2..pos2 + local_len]);
                        let mut ov_page = u32::from_be_bytes(
                            page[pos2 + local_len..pos2 + local_len + 4]
                                .try_into()
                                .unwrap(),
                        );
                        let mut steps = 0usize;
                        while full.len() < p_len {
                            if ov_page == 0 {
                                return Err("premature end of SQLite3 overflow chain".to_string());
                            }
                            steps += 1;
                            if steps > self.page_count {
                                return Err("cycle detected in SQLite3 overflow chain".to_string());
                            }
                            let ov = self.page(ov_page)?;
                            let next_ov = u32::from_be_bytes(ov[0..4].try_into().unwrap());
                            let take = (p_len - full.len()).min(u - 4);
                            full.extend_from_slice(&ov[4..4 + take]);
                            ov_page = next_ov;
                        }
                        decode_record(&full, self.text_encoding)?
                    };

                    out.push((rowid, vals));
                }
                Ok(())
            }
            other => Err(format!(
                "unexpected SQLite3 table B-tree page type 0x{other:02x} on page {page_no}"
            )),
        }
    }
}

/// Decode a SQLite3 big-endian 1..=9-byte Huffman varint, returning `(value, next_pos)`.
fn read_varint(buf: &[u8], start: usize) -> Result<(u64, usize), String> {
    let mut val: u64 = 0;
    for i in 0..9usize {
        let idx = start + i;
        if idx >= buf.len() {
            return Err("truncated SQLite3 varint".to_string());
        }
        let b = buf[idx];
        if i == 8 {
            val = (val << 8) | u64::from(b);
            return Ok((val, idx + 1));
        }
        val = (val << 7) | u64::from(b & 0x7F);
        if (b & 0x80) == 0 {
            return Ok((val, idx + 1));
        }
    }
    unreachable!()
}

fn decode_text(bytes: &[u8], text_encoding: u32) -> String {
    match text_encoding {
        2 => {
            let units: Vec<u16> = (0..bytes.len() / 2)
                .map(|i| u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        3 => {
            let units: Vec<u16> = (0..bytes.len() / 2)
                .map(|i| u16::from_be_bytes([bytes[i * 2], bytes[i * 2 + 1]]))
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(bytes).into_owned(),
    }
}

fn decode_record(payload: &[u8], text_encoding: u32) -> Result<Vec<SqliteValue>, String> {
    let (hdr_len_u64, mut hdr_pos) = read_varint(payload, 0)?;
    let hdr_len = usize::try_from(hdr_len_u64)
        .map_err(|_| "SQLite3 record header size overflow".to_string())?;
    if hdr_len < hdr_pos || hdr_len > payload.len() {
        return Err(format!(
            "invalid SQLite3 record header length {hdr_len} (payload len {})",
            payload.len()
        ));
    }

    let mut serial_types = Vec::new();
    while hdr_pos < hdr_len {
        let (st, next) = read_varint(payload, hdr_pos)?;
        serial_types.push(st);
        hdr_pos = next;
    }

    let mut values = Vec::with_capacity(serial_types.len());
    let mut pos = hdr_len;
    for st in serial_types {
        let val = match st {
            0 => SqliteValue::Null,
            1 => {
                if pos + 1 > payload.len() {
                    return Err("truncated SQLite3 i8 value".to_string());
                }
                let v = (payload[pos] as i8) as i64;
                pos += 1;
                SqliteValue::Int(v)
            }
            2 => {
                if pos + 2 > payload.len() {
                    return Err("truncated SQLite3 i16 value".to_string());
                }
                let v = i16::from_be_bytes([payload[pos], payload[pos + 1]]) as i64;
                pos += 2;
                SqliteValue::Int(v)
            }
            3 => {
                if pos + 3 > payload.len() {
                    return Err("truncated SQLite3 i24 value".to_string());
                }
                let raw = ((payload[pos] as i32) << 24)
                    | ((payload[pos + 1] as i32) << 16)
                    | ((payload[pos + 2] as i32) << 8);
                pos += 3;
                SqliteValue::Int((raw >> 8) as i64)
            }
            4 => {
                if pos + 4 > payload.len() {
                    return Err("truncated SQLite3 i32 value".to_string());
                }
                let v = i32::from_be_bytes(payload[pos..pos + 4].try_into().unwrap()) as i64;
                pos += 4;
                SqliteValue::Int(v)
            }
            5 => {
                if pos + 6 > payload.len() {
                    return Err("truncated SQLite3 i48 value".to_string());
                }
                let mut arr = [0u8; 8];
                arr[2..8].copy_from_slice(&payload[pos..pos + 6]);
                let v = (i64::from_be_bytes(arr) << 16) >> 16;
                pos += 6;
                SqliteValue::Int(v)
            }
            6 => {
                if pos + 8 > payload.len() {
                    return Err("truncated SQLite3 i64 value".to_string());
                }
                let v = i64::from_be_bytes(payload[pos..pos + 8].try_into().unwrap());
                pos += 8;
                SqliteValue::Int(v)
            }
            7 => {
                if pos + 8 > payload.len() {
                    return Err("truncated SQLite3 f64 value".to_string());
                }
                let v = f64::from_be_bytes(payload[pos..pos + 8].try_into().unwrap());
                pos += 8;
                SqliteValue::Float(v)
            }
            8 => SqliteValue::Int(0),
            9 => SqliteValue::Int(1),
            10 | 11 => return Err(format!("unsupported reserved SQLite3 serial type {st}")),
            n if n >= 12 && n % 2 == 0 => {
                let len = usize::try_from((n - 12) / 2)
                    .map_err(|_| "SQLite3 blob length overflow".to_string())?;
                if pos.checked_add(len).is_none_or(|end| end > payload.len()) {
                    return Err("truncated SQLite3 blob value".to_string());
                }
                let b = payload[pos..pos + len].to_vec();
                pos += len;
                SqliteValue::Blob(b)
            }
            n => {
                let len = usize::try_from((n - 13) / 2)
                    .map_err(|_| "SQLite3 text length overflow".to_string())?;
                if pos.checked_add(len).is_none_or(|end| end > payload.len()) {
                    return Err("truncated SQLite3 text value".to_string());
                }
                let s = decode_text(&payload[pos..pos + len], text_encoding);
                pos += len;
                SqliteValue::Text(s)
            }
        };
        values.push(val);
    }

    Ok(values)
}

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
        i32::from_le_bytes(blob[4..8].try_into().unwrap())
    } else {
        i32::from_be_bytes(blob[4..8].try_into().unwrap())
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

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use std::io::Read;

    /// Real SQLite3-generated `.gpkg` database (zlib-compressed, 22 x 512-byte pages = 11,264 bytes)
    /// containing interior & leaf B-tree pages, an overflow page, and 2 layers:
    /// - `regions_wgs84` (EPSG:4326, 25 polygon rows with envelopes, attributes, and overflow text)
    /// - `cities_merc` (EPSG:3857, NYC & Amsterdam points auto-reprojected to WGS84)
    const SAMPLE_GPKG_ZLIB: &[u8] = &[
        0x78, 0xda, 0xed, 0x58, 0x4d, 0x6c, 0x1b, 0x45, 0x14, 0x9e, 0xd9, 0x4d, 0x62, 0x27, 0x69,
        0x6a, 0x3b, 0x4d, 0xe2, 0x46, 0x95, 0x9b, 0xad, 0x53, 0xea, 0x84, 0x26, 0xe0, 0xdf, 0x24,
        0x46, 0xad, 0xba, 0x4e, 0xeb, 0x86, 0xa4, 0x49, 0x6c, 0x1c, 0x87, 0x90, 0x46, 0x65, 0xd9,
        0xc6, 0xeb, 0xb0, 0x34, 0xf6, 0xa6, 0xbb, 0x9b, 0x36, 0x29, 0xa0, 0xd4, 0xa1, 0xaa, 0x90,
        0x40, 0x42, 0xaa, 0x04, 0x42, 0x48, 0x20, 0x38, 0x42, 0x11, 0xa7, 0x5e, 0xa9, 0xc2, 0x09,
        0x2e, 0x50, 0xc4, 0x6f, 0x0f, 0xa0, 0x4a, 0x48, 0x84, 0x4b, 0x11, 0x70, 0x00, 0x21, 0x38,
        0xc0, 0xcc, 0xfe, 0xc4, 0xeb, 0x8d, 0x93, 0xa2, 0xa6, 0xb8, 0x6e, 0xe5, 0xe7, 0xf5, 0xac,
        0xdf, 0xbc, 0x99, 0xb7, 0x6f, 0xde, 0xfb, 0xde, 0x9b, 0x1d, 0x8f, 0x3d, 0x36, 0xcc, 0xcb,
        0x1c, 0x95, 0x16, 0xc4, 0x0c, 0x2b, 0x53, 0x01, 0x40, 0x00, 0x08, 0x01, 0x4d, 0x51, 0x00,
        0x80, 0x2a, 0xf4, 0x6d, 0x01, 0x79, 0xaa, 0xd6, 0xfa, 0x74, 0x82, 0xe0, 0xd6, 0x54, 0x05,
        0x1e, 0x7a, 0xf3, 0x75, 0x3c, 0x91, 0x84, 0xbf, 0x61, 0xbe, 0x0e, 0xfe, 0x0d, 0xff, 0x50,
        0x7f, 0x56, 0xe8, 0x6e, 0x91, 0x15, 0x47, 0xb1, 0x86, 0xc4, 0x21, 0x85, 0x0d, 0xa8, 0x25,
        0xe0, 0x10, 0x80, 0x43, 0xf0, 0x83, 0x8a, 0x67, 0xb6, 0x42, 0xec, 0x5b, 0x0e, 0xeb, 0x41,
        0xd0, 0x4c, 0xe4, 0x48, 0x30, 0x31, 0x30, 0x46, 0xf5, 0x05, 0xa9, 0x87, 0xa9, 0xb8, 0xc4,
        0xcd, 0xa7, 0x84, 0xee, 0x11, 0x4e, 0x9c, 0x66, 0x65, 0x41, 0x8c, 0xc6, 0xc7, 0x06, 0x6c,
        0x8e, 0x78, 0x22, 0x36, 0x74, 0x78, 0x6c, 0xca, 0xbd, 0xd1, 0x28, 0x77, 0x57, 0x64, 0x3c,
        0xf9, 0x68, 0x2c, 0x31, 0x98, 0x9c, 0x9c, 0x72, 0xe3, 0x29, 0xee, 0x2e, 0x77, 0xa0, 0x2f,
        0xd4, 0xeb, 0x3e, 0x71, 0x22, 0xf6, 0x4e, 0xda, 0xda, 0x6a, 0x7c, 0x06, 0x16, 0xdb, 0x57,
        0x07, 0xa2, 0xb1, 0x81, 0xbc, 0x46, 0x77, 0xd7, 0x91, 0x48, 0x72, 0x7c, 0x44, 0x61, 0x19,
        0x5f, 0x18, 0x75, 0x9c, 0x28, 0xa2, 0x31, 0x18, 0xf0, 0xf7, 0x20, 0x8d, 0x6a, 0xfc, 0x87,
        0x01, 0x7c, 0x1f, 0x35, 0x15, 0xda, 0x12, 0x3d, 0x49, 0xd4, 0xb7, 0xbb, 0xda, 0x7d, 0xa1,
        0x2a, 0x92, 0x24, 0x89, 0x69, 0x5e, 0xe6, 0x39, 0x89, 0xc9, 0xa0, 0xa0, 0xa6, 0x39, 0x56,
        0x9e, 0x17, 0x39, 0xc9, 0xd0, 0x35, 0xc1, 0x9d, 0xd4, 0xc3, 0x4d, 0xa9, 0xdd, 0x7e, 0xaf,
        0xbf, 0xa7, 0xdb, 0xeb, 0x43, 0x57, 0xd2, 0xeb, 0x7d, 0x44, 0xb9, 0x8e, 0xff, 0x73, 0xe6,
        0xf2, 0xca, 0xc1, 0x5a, 0x60, 0xeb, 0xa7, 0x9f, 0xb9, 0xb6, 0x62, 0x73, 0x24, 0x60, 0xbd,
        0xc7, 0xe5, 0xf1, 0x84, 0xac, 0x56, 0x08, 0x09, 0x91, 0x9b, 0xe1, 0x85, 0xac, 0xc4, 0x9c,
        0x9d, 0x91, 0xfa, 0x82, 0xfa, 0x13, 0x0a, 0x3a, 0x51, 0xf8, 0x11, 0xbc, 0xb4, 0xae, 0x62,
        0xea, 0x9b, 0x9a, 0xec, 0xab, 0x75, 0x4a, 0xfc, 0x6f, 0x00, 0x78, 0x03, 0xfe, 0x52, 0x89,
        0xe0, 0x7d, 0x47, 0x36, 0xb2, 0x1d, 0x1a, 0x60, 0x47, 0xd8, 0x49, 0x4f, 0x6d, 0x01, 0x48,
        0x1a, 0x94, 0x8d, 0x7c, 0x05, 0xa0, 0xeb, 0x79, 0xf4, 0xc9, 0x53, 0x98, 0xac, 0x71, 0x8e,
        0x78, 0x20, 0xe0, 0xb3, 0x29, 0x6e, 0x41, 0x3a, 0x3d, 0x8b, 0xde, 0x12, 0x18, 0x76, 0x5e,
        0x16, 0x14, 0x9e, 0x99, 0x99, 0x3b, 0x35, 0xc3, 0x4c, 0x0b, 0x59, 0x99, 0xcb, 0xca, 0x12,
        0xe3, 0x2b, 0x60, 0xf1, 0xee, 0x62, 0xc5, 0x2a, 0x96, 0x0f, 0x42, 0x8b, 0x33, 0x14, 0x82,
        0x17, 0x5c, 0x32, 0x7b, 0x72, 0x96, 0x53, 0x06, 0xdd, 0xe9, 0x05, 0x16, 0x7b, 0x86, 0x34,
        0xc7, 0xca, 0x3c, 0x3b, 0xcb, 0x88, 0x5c, 0x9a, 0x91, 0x16, 0xa5, 0x62, 0x7d, 0xc4, 0xe1,
        0x44, 0x34, 0x92, 0x8c, 0x52, 0xc9, 0x48, 0xff, 0x70, 0x94, 0x2a, 0x36, 0x82, 0xea, 0xa8,
        0xa3, 0x34, 0x92, 0x44, 0x89, 0xc9, 0xb2, 0x19, 0x8e, 0x4a, 0x46, 0x9f, 0x48, 0x52, 0xa3,
        0x31, 0xf4, 0x1d, 0x1f, 0x1e, 0xee, 0x2a, 0x90, 0xf3, 0x29, 0x6a, 0x70, 0x34, 0x19, 0x1d,
        0x88, 0x26, 0xd6, 0x06, 0x50, 0xf1, 0xc4, 0xe0, 0x48, 0x24, 0x31, 0x49, 0x1d, 0x8b, 0x4e,
        0xe6, 0x07, 0x0b, 0xe2, 0x0c, 0x9b, 0xe5, 0xcf, 0xa1, 0x67, 0x09, 0xd9, 0x8d, 0x14, 0x1a,
        0xc7, 0x20, 0xb7, 0x0a, 0x62, 0x0a, 0x19, 0x54, 0xec, 0x11, 0xf9, 0x29, 0x29, 0x2e, 0xcd,
        0x67, 0xf9, 0xcd, 0x94, 0xa6, 0x50, 0x01, 0x12, 0xf9, 0xb9, 0xb5, 0x21, 0x8a, 0xa0, 0x53,
        0xa9, 0xff, 0x60, 0x19, 0x80, 0x0f, 0x51, 0x73, 0xee, 0x6e, 0x40, 0x74, 0x0b, 0x40, 0x5b,
        0xa6, 0x09, 0x8b, 0xd3, 0xe3, 0x81, 0x17, 0x0e, 0xe5, 0x83, 0xaf, 0x0b, 0x0b, 0x18, 0x72,
        0x7d, 0xb8, 0x75, 0x91, 0x21, 0xce, 0x8a, 0x92, 0x22, 0x91, 0x2e, 0x1e, 0xc8, 0x14, 0x2b,
        0xb3, 0x8c, 0xbc, 0x38, 0xb7, 0x21, 0x2c, 0xf8, 0x14, 0xd2, 0xcf, 0xa7, 0x79, 0x4e, 0x54,
        0x46, 0x6c, 0x1c, 0x89, 0xbc, 0x64, 0x96, 0x95, 0x64, 0x66, 0xfa, 0x69, 0x36, 0x3b, 0xc3,
        0x51, 0x68, 0x13, 0x8f, 0x26, 0x07, 0x47, 0xa2, 0x79, 0x69, 0x86, 0xcf, 0x32, 0x0b, 0xd4,
        0x91, 0xd8, 0x38, 0x5a, 0x44, 0x97, 0xc2, 0x2d, 0xe6, 0x39, 0x76, 0xc1, 0x28, 0x43, 0xdc,
        0x9a, 0x6c, 0x03, 0x9c, 0x1a, 0xe2, 0x0f, 0xaf, 0x02, 0xf8, 0x3d, 0x6a, 0x2a, 0x74, 0x8f,
        0x91, 0x8b, 0xb0, 0xb4, 0x37, 0x3b, 0x09, 0xab, 0xd5, 0x50, 0xe3, 0x67, 0x38, 0x21, 0x13,
        0x8f, 0xa1, 0x20, 0xdb, 0x1c, 0x7b, 0xa0, 0xc5, 0xd3, 0xbc, 0x0b, 0x89, 0x0b, 0x4a, 0xbe,
        0x3a, 0x60, 0x78, 0x72, 0x20, 0x36, 0x6a, 0x5f, 0x55, 0xeb, 0xff, 0xd7, 0x00, 0x5d, 0x9f,
        0xde, 0x37, 0x6e, 0x59, 0xee, 0xa8, 0xb2, 0x38, 0x7b, 0x7b, 0xe1, 0x0b, 0x42, 0xbe, 0x2e,
        0xe0, 0x55, 0x73, 0xb2, 0xb8, 0x88, 0x12, 0x7f, 0x76, 0x3e, 0x93, 0x95, 0x8a, 0x76, 0x5a,
        0xd6, 0xd7, 0x09, 0xf3, 0x90, 0xff, 0x50, 0x2f, 0xf2, 0x19, 0xa7, 0xce, 0xd9, 0x74, 0xc8,
        0x9a, 0x7e, 0x5c, 0x4a, 0x6e, 0x67, 0x9b, 0xc9, 0x0f, 0x38, 0x47, 0x25, 0x07, 0x47, 0x27,
        0x91, 0xbc, 0x88, 0x2c, 0xb3, 0x4e, 0xa6, 0xe6, 0x3f, 0x3e, 0x9b, 0x5b, 0xe1, 0x75, 0xec,
        0xb5, 0x66, 0xf5, 0x6c, 0x0e, 0x6f, 0xc2, 0x9f, 0xe0, 0x0f, 0xa8, 0x1e, 0x5c, 0xaf, 0xe4,
        0xd7, 0x3d, 0x4d, 0x4d, 0x4e, 0xd4, 0xec, 0x68, 0x42, 0x4d, 0xa3, 0x03, 0x35, 0x8e, 0xed,
        0xa8, 0xb1, 0xd7, 0xe3, 0x97, 0x42, 0xfc, 0x76, 0xb6, 0x1d, 0x47, 0xbe, 0x81, 0xc0, 0xf9,
        0x4f, 0x82, 0x28, 0x80, 0x6e, 0xf0, 0x39, 0xba, 0xdd, 0x1e, 0xe5, 0xac, 0x16, 0x8b, 0xb3,
        0xbd, 0x1d, 0xe6, 0x26, 0x94, 0x94, 0x30, 0x14, 0x23, 0xc3, 0xcf, 0x96, 0x82, 0xdc, 0x32,
        0x08, 0x0c, 0x19, 0x65, 0x80, 0x77, 0xd1, 0x3d, 0x17, 0xcd, 0x5a, 0x34, 0x6d, 0x99, 0x38,
        0x7f, 0xa8, 0xfe, 0xe1, 0x58, 0xbf, 0x8a, 0xe7, 0x78, 0x4d, 0x8d, 0x73, 0xff, 0x7e, 0x38,
        0xa9, 0x18, 0xa2, 0xbd, 0x4d, 0x48, 0xdc, 0xe9, 0x79, 0x2e, 0x3b, 0x6d, 0x66, 0xeb, 0x0b,
        0x0c, 0x32, 0x09, 0x3b, 0x70, 0x26, 0x76, 0x21, 0xae, 0x33, 0x37, 0x55, 0xad, 0xbc, 0x64,
        0x2c, 0xcf, 0x2b, 0x3a, 0x0b, 0x4a, 0x69, 0x01, 0x53, 0x5b, 0xa0, 0xaf, 0x40, 0x64, 0x58,
        0x62, 0xba, 0xf8, 0x1a, 0x29, 0x74, 0x42, 0x47, 0x45, 0x1b, 0xa9, 0x18, 0x89, 0x8e, 0x1a,
        0x96, 0xb7, 0x56, 0x10, 0x0c, 0x75, 0x60, 0x5a, 0x10, 0x39, 0x0a, 0x3d, 0xcb, 0x90, 0xde,
        0x22, 0x9b, 0x3d, 0xa5, 0xab, 0x35, 0x4c, 0x16, 0x64, 0x4e, 0xda, 0xdc, 0x5f, 0x4a, 0xfd,
        0x87, 0x3f, 0x03, 0x74, 0x55, 0xe8, 0x7e, 0x27, 0x07, 0x24, 0x3d, 0xb0, 0x00, 0x98, 0xad,
        0xb8, 0x5b, 0x4c, 0xcf, 0x0a, 0x67, 0xbb, 0x31, 0x58, 0xba, 0x85, 0x33, 0x5c, 0x85, 0x2b,
        0x11, 0x37, 0x10, 0x07, 0xe4, 0xaa, 0xdd, 0x1c, 0xa3, 0xbd, 0xb4, 0x99, 0x87, 0xa4, 0xf6,
        0x67, 0x7b, 0xf5, 0x86, 0x81, 0x5d, 0x3f, 0x69, 0xf3, 0xfe, 0x3c, 0xa9, 0xe7, 0x3f, 0x04,
        0x83, 0x37, 0x40, 0x6b, 0x81, 0x60, 0x89, 0xb0, 0x02, 0x17, 0x84, 0xae, 0xdc, 0xe3, 0x09,
        0x05, 0x30, 0x8c, 0x9f, 0x6c, 0x52, 0xa1, 0xd3, 0xed, 0x47, 0x96, 0x43, 0x6c, 0xf9, 0xff,
        0x6a, 0xd9, 0xc5, 0x29, 0x58, 0x0b, 0x5c, 0x16, 0xf8, 0x52, 0xf5, 0x72, 0x8b, 0x66, 0x82,
        0xef, 0xd0, 0x9f, 0xaa, 0xac, 0xae, 0x82, 0xa2, 0x3b, 0xc0, 0x21, 0x47, 0x6e, 0x53, 0xf7,
        0xff, 0x6e, 0x00, 0x27, 0xc0, 0x37, 0xe8, 0x76, 0x8b, 0x7d, 0x7e, 0x5f, 0xb5, 0x15, 0x87,
        0xc4, 0xb5, 0x16, 0x91, 0x10, 0xbd, 0x5b, 0x15, 0xf9, 0x35, 0x6c, 0x84, 0xca, 0x02, 0xd5,
        0x4b, 0x55, 0x26, 0xf0, 0x06, 0x6b, 0x3a, 0x34, 0x03, 0x83, 0x25, 0x01, 0x6f, 0x6e, 0x1f,
        0x69, 0xf2, 0x54, 0x80, 0x6e, 0x54, 0x45, 0xbb, 0x35, 0x43, 0x02, 0x65, 0x93, 0xff, 0x24,
        0x18, 0x07, 0x70, 0x09, 0xc5, 0x7f, 0xfc, 0x0e, 0xed, 0x33, 0x4b, 0x56, 0x93, 0xfb, 0xfb,
        0xb6, 0xc5, 0xb5, 0x55, 0xf7, 0x95, 0xc8, 0xfd, 0x16, 0x93, 0xfb, 0x7b, 0xe9, 0x07, 0x54,
        0xd1, 0x51, 0xcd, 0x90, 0xde, 0xf2, 0x00, 0x6a, 0x8d, 0xc9, 0x53, 0x3d, 0xb5, 0x07, 0x34,
        0x03, 0x7b, 0x4a, 0xe2, 0x29, 0x35, 0xfe, 0x1d, 0x38, 0xff, 0xbf, 0x44, 0xb7, 0x8d, 0x53,
        0xbf, 0xa3, 0xde, 0x0a, 0xda, 0x2c, 0xb0, 0x2d, 0x5f, 0x8c, 0x7d, 0xb4, 0xf7, 0xbc, 0x22,
        0xcb, 0x6a, 0x16, 0xfb, 0x7c, 0x65, 0xe1, 0xd3, 0x1c, 0xac, 0x43, 0xa6, 0x42, 0xd8, 0xb6,
        0xe6, 0x54, 0x9f, 0xd7, 0x96, 0xd2, 0x6d, 0xf4, 0x96, 0x08, 0x80, 0xb5, 0x26, 0x00, 0x86,
        0xe9, 0xfd, 0xaa, 0xe8, 0xb8, 0x66, 0x49, 0xb8, 0x8c, 0xf2, 0xff, 0x18, 0x80, 0xcf, 0xa1,
        0xf3, 0xdf, 0xb1, 0x2d, 0x65, 0x7d, 0x8e, 0xd8, 0x8e, 0xfd, 0x4e, 0x18, 0xfc, 0x1e, 0x6c,
        0x06, 0x2f, 0xeb, 0x8e, 0x2f, 0x51, 0xe1, 0xed, 0x6c, 0xc0, 0x38, 0x25, 0x0c, 0x38, 0x0d,
        0xd0, 0x81, 0xf3, 0xda, 0xff, 0x42, 0xba, 0x2d, 0x81, 0x32, 0x01, 0xea, 0x36, 0x33, 0x50,
        0xfd, 0x8d, 0x0b, 0xba, 0x8d, 0xfe, 0x12, 0xe6, 0x7f, 0x3b, 0x80, 0x49, 0x70, 0x0d, 0xdd,
        0x8a, 0xc6, 0xb5, 0xd3, 0x61, 0x76, 0x69, 0x2f, 0x1d, 0xd6, 0x5c, 0xfa, 0x9e, 0x6e, 0x6e,
        0x79, 0xd4, 0xd3, 0x1c, 0x61, 0x37, 0x63, 0xb0, 0x67, 0x27, 0x78, 0x5b, 0x37, 0xb2, 0xa7,
        0x44, 0x18, 0xb4, 0x99, 0x1d, 0x16, 0xa2, 0x7b, 0x34, 0x87, 0xbd, 0xa6, 0xdb, 0x12, 0x2a,
        0xa3, 0xfc, 0x1f, 0x02, 0xf0, 0x59, 0x14, 0xff, 0xa1, 0xad, 0xa5, 0x7f, 0x93, 0xc9, 0xf5,
        0x7e, 0xef, 0x6e, 0xf0, 0x89, 0x7e, 0x66, 0x28, 0x51, 0xdd, 0xed, 0xdc, 0x61, 0x76, 0x7d,
        0x98, 0x3e, 0xa0, 0xb9, 0xfe, 0xaa, 0xee, 0xfa, 0x70, 0x99, 0x60, 0xb5, 0xd1, 0x8c, 0xd5,
        0xbe, 0x5d, 0xe0, 0x8a, 0x6e, 0x64, 0x5f, 0xf9, 0xe4, 0xbf, 0xd3, 0xe4, 0x53, 0x7f, 0x80,
        0x8e, 0x68, 0x9a, 0x56, 0xf5, 0xf8, 0x96, 0x49, 0x49, 0x25, 0x5a, 0xcc, 0x20, 0xf4, 0xef,
        0x01, 0xdf, 0xe9, 0x46, 0xfa, 0x4b, 0x04, 0xc2, 0x66, 0xb3, 0xc3, 0x7c, 0xf4, 0x21, 0x0d,
        0x84, 0x5f, 0xe8, 0xb6, 0xf8, 0xca, 0xe8, 0xfc, 0x7f, 0x4d, 0xcd, 0xff, 0x7b, 0x9f, 0x72,
        0x9d, 0xad, 0x66, 0xd7, 0x87, 0xe8, 0xfe, 0x15, 0x55, 0xf8, 0x97, 0xee, 0xfa, 0x50, 0x99,
        0x60, 0x75, 0xa7, 0x19, 0xab, 0xc1, 0xbd, 0xe0, 0x57, 0xdd, 0xc8, 0x60, 0xc9, 0xf2, 0x9f,
        0x80, 0x2f, 0x02, 0x78, 0x05, 0x35, 0x15, 0xba, 0x6b, 0xf4, 0x20, 0x51, 0x05, 0xda, 0x8e,
        0x46, 0x32, 0x92, 0xcc, 0x89, 0x29, 0x36, 0x83, 0x63, 0xef, 0xb0, 0xe1, 0xbf, 0xe6, 0x91,
        0xec, 0xf2, 0xa5, 0xa7, 0xbe, 0x22, 0xdf, 0xa5, 0x22, 0x13, 0x97, 0x3e, 0xfb, 0xf8, 0xa6,
        0xef, 0x78, 0x64, 0x08, 0x56, 0x03, 0x57, 0xae, 0x66, 0x94, 0x3b, 0x4b, 0x4d, 0x0a, 0xe2,
        0x29, 0x0c, 0x66, 0x3c, 0xb6, 0xeb, 0xdb, 0xa6, 0x57, 0xc2, 0x19, 0xe6, 0x23, 0xfd, 0x9e,
        0xbe, 0x6c, 0xff, 0xf1, 0xd5, 0xdf, 0x13, 0x11, 0xfd, 0xae, 0xe8, 0x32, 0x0b, 0xff, 0x05,
        0xba, 0x3b, 0xef, 0x63,
    ];

    fn sample_gpkg_bytes() -> Vec<u8> {
        let mut out = Vec::new();
        ZlibDecoder::new(SAMPLE_GPKG_ZLIB)
            .read_to_end(&mut out)
            .unwrap();
        out
    }

    #[test]
    fn lists_and_reads_real_sqlite3_geopackage_multipage_overflow_and_projected_layers() {
        let gpkg = sample_gpkg_bytes();
        let layers = list_geopackage_layers(&gpkg).unwrap();
        assert_eq!(layers, vec!["regions_wgs84", "cities_merc"]);

        // Layer 1 (default): EPSG:4326 multi-page B-tree with 25 rows + overflow page text
        let fc1 = read_geopackage_bytes(&gpkg, None).unwrap();
        let feats1 = fc1["features"].as_array().unwrap();
        assert_eq!(feats1.len(), 25);
        assert_eq!(feats1[0]["properties"]["fid"], 1);
        assert_eq!(feats1[0]["properties"]["name"], "Region_1");
        assert_eq!(feats1[0]["properties"]["score"], 1.5);
        assert_eq!(feats1[0]["properties"]["rank"], 10);
        let overflow_note = feats1[0]["properties"]["notes"].as_str().unwrap();
        assert_eq!(overflow_note, "overflow-note-".repeat(50));
        assert_eq!(feats1[0]["geometry"]["type"], "Polygon");

        assert_eq!(feats1[24]["properties"]["fid"], 25);
        assert_eq!(feats1[24]["properties"]["name"], "Region_25");
        assert_eq!(feats1[24]["properties"]["notes"], "region-25");

        // Layer 2: EPSG:3857 Web Mercator auto-reprojected to WGS84 (lon, lat)
        let fc2 = read_geopackage_bytes(&gpkg, Some("cities_merc")).unwrap();
        let feats2 = fc2["features"].as_array().unwrap();
        assert_eq!(feats2.len(), 2);
        assert_eq!(feats2[0]["properties"]["city"], "New York");
        let nyc = feats2[0]["geometry"]["coordinates"].as_array().unwrap();
        assert!((nyc[0].as_f64().unwrap() - (-74.0060)).abs() < 1e-6);
        assert!((nyc[1].as_f64().unwrap() - 40.7128).abs() < 1e-6);

        assert_eq!(feats2[1]["properties"]["city"], "Amsterdam");
        let ams = feats2[1]["geometry"]["coordinates"].as_array().unwrap();
        assert!((ams[0].as_f64().unwrap() - 4.9041).abs() < 1e-6);
        assert!((ams[1].as_f64().unwrap() - 52.3676).abs() < 1e-6);
    }

    #[test]
    fn rejects_corrupt_or_missing_layer_geopackage() {
        assert!(list_geopackage_layers(b"not sqlite").is_err());
        let gpkg = sample_gpkg_bytes();
        assert!(read_geopackage_bytes(&gpkg, Some("nonexistent_layer")).is_err());
    }
}
