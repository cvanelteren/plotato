use serde_json::{Value, json};
use std::collections::HashSet;

/// Maximum payload size permitted for a single SQLite record (64 MiB).
const MAX_RECORD_PAYLOAD: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone)]
pub(super) enum SqliteValue {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl SqliteValue {
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            SqliteValue::Text(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub(super) fn as_i64(&self) -> Option<i64> {
        match self {
            SqliteValue::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub(super) fn as_blob(&self) -> Option<&[u8]> {
        match self {
            SqliteValue::Blob(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    pub(super) fn to_json_value(&self) -> Value {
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

pub(super) struct SqliteReader<'a> {
    data: &'a [u8],
    page_size: usize,
    usable_size: usize,
    page_count: usize,
    text_encoding: u32,
}

use crate::bytes::{read_f64_be, read_i32_be, read_i64_be, read_u32_be};

impl<'a> SqliteReader<'a> {
    pub(super) fn open(data: &'a [u8]) -> Result<Self, String> {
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

    pub(super) fn page(&self, page_no: u32) -> Result<&'a [u8], String> {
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
    pub(super) fn scan_table(
        &self,
        root_page: u32,
    ) -> Result<Vec<(i64, Vec<SqliteValue>)>, String> {
        let mut rows = Vec::new();
        let mut visited = HashSet::new();
        self.scan_table_page(root_page, &mut visited, &mut rows)?;
        Ok(rows)
    }

    pub(super) fn scan_table_page(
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
                let right_child = read_u32_be(page, hdr_off + 8, "SQLite3 interior right child")?;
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
                    let left_child = read_u32_be(page, cell_off, "SQLite3 interior left child")?;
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
                        let mut ov_page =
                            read_u32_be(page, pos2 + local_len, "SQLite3 overflow page number")?;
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
                            let next_ov = read_u32_be(ov, 0, "SQLite3 next overflow page")?;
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
                let v = read_i32_be(payload, pos, "SQLite3 i32 value")? as i64;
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
                let v = read_i64_be(payload, pos, "SQLite3 i64 value")?;
                pos += 8;
                SqliteValue::Int(v)
            }
            7 => {
                let v = read_f64_be(payload, pos, "SQLite3 f64 value")?;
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
