//! Lightweight OpenType `head` + `hhea` + `hmtx` + `cmap` parser for exact advance widths.

use std::collections::HashMap;

pub(super) struct OpenTypeAdvance {
    units_per_em: f64,
    advances: Vec<u16>,
    ascii_has_char: [bool; 128],
    ascii_advances: [u16; 128],
    pub(super) cmap: HashMap<u32, u16>,
}

impl OpenTypeAdvance {
    pub(super) fn parse(data: &[u8], face_index: u32) -> Option<Self> {
        let sfnt_offset = if data.get(0..4) == Some(b"ttcf") {
            let num_fonts = read_u32(data, 8)?;
            if face_index >= num_fonts {
                return None;
            }
            read_u32(data, 12 + (face_index as usize) * 4)? as usize
        } else {
            0
        };

        let num_tables = read_u16(data, sfnt_offset + 4)? as usize;
        let mut head_off = None;
        let mut hhea_off = None;
        let mut hmtx_off = None;
        let mut cmap_off = None;

        for i in 0..num_tables {
            let rec = sfnt_offset + 12 + i * 16;
            let tag = data.get(rec..rec + 4)?;
            let off = read_u32(data, rec + 8)? as usize;
            match tag {
                b"head" => head_off = Some(off),
                b"hhea" => hhea_off = Some(off),
                b"hmtx" => hmtx_off = Some(off),
                b"cmap" => cmap_off = Some(off),
                _ => {}
            }
        }

        let units_per_em = read_u16(data, head_off? + 18)? as f64;
        if units_per_em <= 0.0 {
            return None;
        }
        let num_hmetrics = read_u16(data, hhea_off? + 34)? as usize;
        if num_hmetrics == 0 {
            return None;
        }
        let hmtx = hmtx_off?;
        let mut advances = Vec::with_capacity(num_hmetrics);
        for i in 0..num_hmetrics {
            advances.push(read_u16(data, hmtx + i * 4)?);
        }

        let cmap = parse_cmap(data, cmap_off?)?;
        let last_adv = *advances.last().unwrap_or(&0);
        let mut ascii_has_char = [false; 128];
        let mut ascii_advances = [0_u16; 128];
        for code in 0..128_u32 {
            let gid = if let Some(&g) = cmap.get(&code) {
                ascii_has_char[code as usize] = true;
                g as usize
            } else {
                0
            };
            ascii_advances[code as usize] = advances.get(gid).copied().unwrap_or(last_adv);
        }
        Some(Self {
            units_per_em,
            advances,
            ascii_has_char,
            ascii_advances,
            cmap,
        })
    }

    #[inline]
    pub(super) fn has_char(&self, ch: char) -> bool {
        let code = ch as u32;
        if code < 128 {
            self.ascii_has_char[code as usize]
        } else {
            self.cmap.contains_key(&code)
        }
    }

    pub(super) fn measure_width(&self, text: &str, font_size: f64) -> f64 {
        if text.is_ascii() {
            let mut total_units = 0_u64;
            for &b in text.as_bytes() {
                total_units += self.ascii_advances[b as usize] as u64;
            }
            return (total_units as f64 / self.units_per_em) * font_size;
        }
        let last_adv = *self.advances.last().unwrap_or(&0);
        let mut total_units = 0_u64;
        for ch in text.chars() {
            let code = ch as u32;
            let adv = if code < 128 {
                self.ascii_advances[code as usize]
            } else {
                let gid = self.cmap.get(&code).copied().unwrap_or(0) as usize;
                self.advances.get(gid).copied().unwrap_or(last_adv)
            };
            total_units += adv as u64;
        }
        (total_units as f64 / self.units_per_em) * font_size
    }
}

fn parse_cmap(data: &[u8], cmap_off: usize) -> Option<HashMap<u32, u16>> {
    let num_subtables = read_u16(data, cmap_off + 2)? as usize;
    let mut best_f12: Option<usize> = None;
    let mut best_f4: Option<usize> = None;

    for i in 0..num_subtables {
        let rec = cmap_off + 4 + i * 8;
        let platform = read_u16(data, rec)?;
        let encoding = read_u16(data, rec + 2)?;
        let sub_off = cmap_off + read_u32(data, rec + 4)? as usize;
        let format = read_u16(data, sub_off)?;
        let is_unicode = platform == 0 || (platform == 3 && (encoding == 1 || encoding == 10));
        if !is_unicode {
            continue;
        }
        if format == 12 && best_f12.is_none() {
            best_f12 = Some(sub_off);
        } else if format == 4 && best_f4.is_none() {
            best_f4 = Some(sub_off);
        }
    }

    if let Some(sub) = best_f12 {
        return parse_cmap_format12(data, sub);
    }
    if let Some(sub) = best_f4 {
        return parse_cmap_format4(data, sub);
    }
    None
}

fn parse_cmap_format12(data: &[u8], sub: usize) -> Option<HashMap<u32, u16>> {
    let num_groups = read_u32(data, sub + 12)? as usize;
    let mut map = HashMap::new();
    for g in 0..num_groups {
        let off = sub + 16 + g * 12;
        let start = read_u32(data, off)?;
        let end = read_u32(data, off + 4)?;
        let start_gid = read_u32(data, off + 8)?;
        if end < start {
            continue;
        }
        // Guard against malformed huge ranges.
        let count = end - start;
        if count > 65536 {
            continue;
        }
        for k in 0..=count {
            map.insert(start + k, (start_gid + k) as u16);
        }
    }
    Some(map)
}

fn parse_cmap_format4(data: &[u8], sub: usize) -> Option<HashMap<u32, u16>> {
    let seg_count_x2 = read_u16(data, sub + 6)? as usize;
    let seg_count = seg_count_x2 / 2;
    let end_codes_off = sub + 14;
    let start_codes_off = end_codes_off + seg_count_x2 + 2;
    let id_delta_off = start_codes_off + seg_count_x2;
    let id_range_off = id_delta_off + seg_count_x2;

    let mut map = HashMap::new();
    for i in 0..seg_count {
        let end_code = read_u16(data, end_codes_off + i * 2)?;
        let start_code = read_u16(data, start_codes_off + i * 2)?;
        if start_code == 0xFFFF && end_code == 0xFFFF {
            break;
        }
        let id_delta = read_u16(data, id_delta_off + i * 2)? as i16;
        let range_offset_pos = id_range_off + i * 2;
        let range_offset = read_u16(data, range_offset_pos)?;

        for code in start_code..=end_code {
            let gid = if range_offset == 0 {
                (code as i32 + id_delta as i32) as u16
            } else {
                let glyph_idx_off =
                    range_offset_pos + range_offset as usize + (code - start_code) as usize * 2;
                let g = read_u16(data, glyph_idx_off)?;
                if g == 0 {
                    0
                } else {
                    (g as i32 + id_delta as i32) as u16
                }
            };
            if gid != 0 {
                map.insert(code as u32, gid);
            }
        }
    }
    Some(map)
}

#[inline]
fn read_u16(data: &[u8], offset: usize) -> Option<u16> {
    let bytes = data.get(offset..offset + 2)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

#[inline]
fn read_u32(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset + 4)?;
    Some(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}
