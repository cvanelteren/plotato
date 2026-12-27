//! Pure-Rust GeoTIFF reader (uncompressed, Deflate, LZW, PackBits; classic TIFF & BigTIFF; stripped & tiled).
//!
//! Parses classic TIFF (`42`) and BigTIFF (`43`) IFD tags (little-endian `II` and big-endian `MM`),
//! decompresses Uncompressed (`1`), MSB-first LZW (`5`), Adobe/legacy Deflate (`8` / `32946`),
//! and PackBits RLE (`32773`) strips and tiles, supports horizontal differencing (`Predictor=2`)
//! and IEEE-754 floating-point byte-plane predictor (`Predictor=3`, TIFF Technical Note 3), and
//! extracts GeoTIFF georeferencing metadata (`ModelPixelScaleTag` 33550, `ModelTiepointTag` 33922,
//! `ModelTransformationTag` 34264, `GeoKeyDirectoryTag` 34735, `GeoDoubleParamsTag` 34736,
//! `GeoAsciiParamsTag` 34737, and `GDAL_NODATA` 42113).

use crate::crs::InputCrs;
use crate::raster::GeoRasterExtent;
use flate2::read::{DeflateDecoder, ZlibDecoder};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

/// Decoded pixel payload of a [`GeoTiffRaster`].
#[derive(Debug, Clone, PartialEq)]
pub enum GeoTiffData {
    /// Single-band scalar raster values (`height * width`, row-major, north-up unless rotated).
    Scalar(Vec<f64>),
    /// Straight 8-bit RGBA raster (`height * width * 4`, row-major, north-up unless rotated).
    Rgba(Vec<u8>),
}

/// Decoded GeoTIFF raster and georeferencing metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct GeoTiffRaster {
    pub width: usize,
    pub height: usize,
    pub bands: usize,
    pub data: GeoTiffData,
    pub extent: GeoRasterExtent,
    /// Optional 6-element GDAL/GeoTIFF affine `[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`.
    pub affine: Option<[f64; 6]>,
    pub is_rotated: bool,
    pub crs: Option<String>,
    pub source_crs: Option<InputCrs>,
    pub is_geographic: bool,
    pub nodata: Option<f64>,
    pub compression: u16,
}

/// Decoded multi-band GeoTIFF raster (band-sequential `f64` planes plus georeferencing metadata).
///
/// Suitable for remote-sensing workflows (Sentinel-2, Landsat, MODIS, GOES ABI) with arbitrary
/// band counts (`N >= 1`), supporting `uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`,
/// `float32`, and `float64` samples in both chunky (`PlanarConfiguration=1`) and planar
/// (`PlanarConfiguration=2`) layouts across classic TIFF and BigTIFF.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiBandGeoTiff {
    pub width: usize,
    pub height: usize,
    pub band_count: usize,
    /// Per-band scalar pixel values (`bands.len() == band_count`), each `height * width` row-major
    /// (north-up unless `is_rotated` is `true`).
    pub bands: Vec<Vec<f64>>,
    pub extent: GeoRasterExtent,
    /// Optional 6-element GDAL/GeoTIFF affine `[origin_x, px_x, rot_x, origin_y, rot_y, px_y]`.
    pub affine: Option<[f64; 6]>,
    pub is_rotated: bool,
    pub crs: Option<String>,
    pub source_crs: Option<InputCrs>,
    pub is_geographic: bool,
    pub nodata: Option<f64>,
    pub compression: u16,
    /// Bits per sample of the underlying TIFF raster (e.g. `8`, `16`, `32`, `64`).
    pub bits_per_sample: usize,
    /// TIFF `SampleFormat` (`1` = unsigned int, `2` = signed int, `3` = IEEE float).
    pub sample_format: u16,
}

impl MultiBandGeoTiff {
    /// Return the 0-based band slice, or `None` if `index >= band_count`.
    #[inline]
    pub fn band(&self, index: usize) -> Option<&[f64]> {
        self.bands.get(index).map(Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
enum TagValue {
    Uints(Vec<u64>),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Ascii(String),
}

impl TagValue {
    fn as_usize_list(&self) -> Vec<usize> {
        match self {
            TagValue::Uints(v) => v.iter().map(|&x| x as usize).collect(),
            TagValue::Ints(v) => v.iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect(),
            TagValue::Floats(v) => v.iter().map(|&x| x as usize).collect(),
            TagValue::Ascii(_) => Vec::new(),
        }
    }

    fn first_usize(&self) -> Option<usize> {
        self.as_usize_list().into_iter().next()
    }

    fn as_f64_list(&self) -> Vec<f64> {
        match self {
            TagValue::Floats(v) => v.clone(),
            TagValue::Uints(v) => v.iter().map(|&x| x as f64).collect(),
            TagValue::Ints(v) => v.iter().map(|&x| x as f64).collect(),
            TagValue::Ascii(_) => Vec::new(),
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            TagValue::Ascii(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[inline]
fn read_u16(raw: &[u8], off: usize, le: bool) -> Result<u16, String> {
    if off + 2 > raw.len() {
        return Err("truncated TIFF u16".to_string());
    }
    let b = [raw[off], raw[off + 1]];
    Ok(if le {
        u16::from_le_bytes(b)
    } else {
        u16::from_be_bytes(b)
    })
}

#[inline]
fn read_u32(raw: &[u8], off: usize, le: bool) -> Result<u32, String> {
    if off + 4 > raw.len() {
        return Err("truncated TIFF u32".to_string());
    }
    let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
    Ok(if le {
        u32::from_le_bytes(b)
    } else {
        u32::from_be_bytes(b)
    })
}

#[inline]
fn read_i16(raw: &[u8], off: usize, le: bool) -> i16 {
    let b = [raw[off], raw[off + 1]];
    if le {
        i16::from_le_bytes(b)
    } else {
        i16::from_be_bytes(b)
    }
}

#[inline]
fn read_i32(raw: &[u8], off: usize, le: bool) -> i32 {
    let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
    if le {
        i32::from_le_bytes(b)
    } else {
        i32::from_be_bytes(b)
    }
}

#[inline]
fn read_f32(raw: &[u8], off: usize, le: bool) -> f32 {
    let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
    if le {
        f32::from_le_bytes(b)
    } else {
        f32::from_be_bytes(b)
    }
}

/// Maximum decoded raster allocation permitted by the pure-Rust reader (512 MiB).
const MAX_DECODED_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of IFD entries permitted in a single TIFF/BigTIFF directory.
const MAX_IFD_ENTRIES: usize = 65_536;

#[inline]
fn read_array<const N: usize>(raw: &[u8], off: usize, what: &str) -> Result<[u8; N], String> {
    let end = off
        .checked_add(N)
        .ok_or_else(|| format!("TIFF offset overflow reading {what}"))?;
    raw.get(off..end)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| format!("truncated {what}"))
}

#[inline]
fn read_u64(raw: &[u8], off: usize, le: bool) -> Result<u64, String> {
    let b = read_array::<8>(raw, off, "TIFF u64")?;
    Ok(if le {
        u64::from_le_bytes(b)
    } else {
        u64::from_be_bytes(b)
    })
}

#[inline]
fn read_i64_checked(raw: &[u8], off: usize, le: bool) -> Result<i64, String> {
    let b = read_array::<8>(raw, off, "TIFF i64")?;
    Ok(if le {
        i64::from_le_bytes(b)
    } else {
        i64::from_be_bytes(b)
    })
}

#[inline]
fn read_f64_checked(raw: &[u8], off: usize, le: bool) -> Result<f64, String> {
    let b = read_array::<8>(raw, off, "TIFF f64")?;
    Ok(if le {
        f64::from_le_bytes(b)
    } else {
        f64::from_be_bytes(b)
    })
}

fn decode_tag_payload(ttype: u16, count: usize, payload: &[u8], le: bool) -> Option<TagValue> {
    let val = match ttype {
        1 | 7 => TagValue::Uints(payload.iter().map(|&b| b as u64).collect()),
        2 => {
            let trimmed = payload
                .iter()
                .copied()
                .take_while(|&b| b != 0)
                .collect::<Vec<_>>();
            TagValue::Ascii(String::from_utf8_lossy(&trimmed).into_owned())
        }
        3 => TagValue::Uints(
            (0..count)
                .map(|i| read_u16(payload, i * 2, le).unwrap_or(0) as u64)
                .collect(),
        ),
        4 => TagValue::Uints(
            (0..count)
                .map(|i| read_u32(payload, i * 4, le).unwrap_or(0) as u64)
                .collect(),
        ),
        5 => TagValue::Floats(
            (0..count)
                .map(|i| {
                    let num = read_u32(payload, i * 8, le).unwrap_or(0) as f64;
                    let den = read_u32(payload, i * 8 + 4, le).unwrap_or(1) as f64;
                    if den != 0.0 { num / den } else { 0.0 }
                })
                .collect(),
        ),
        6 => TagValue::Ints(payload.iter().map(|&b| (b as i8) as i64).collect()),
        8 => TagValue::Ints(
            (0..count)
                .map(|i| read_i16(payload, i * 2, le) as i64)
                .collect(),
        ),
        9 => TagValue::Ints(
            (0..count)
                .map(|i| read_i32(payload, i * 4, le) as i64)
                .collect(),
        ),
        10 => TagValue::Floats(
            (0..count)
                .map(|i| {
                    let num = read_i32(payload, i * 8, le) as f64;
                    let den = read_i32(payload, i * 8 + 4, le) as f64;
                    if den != 0.0 { num / den } else { 0.0 }
                })
                .collect(),
        ),
        11 => TagValue::Floats(
            (0..count)
                .map(|i| read_f32(payload, i * 4, le) as f64)
                .collect(),
        ),
        12 => TagValue::Floats(
            (0..count)
                .map(|i| read_f64_checked(payload, i * 8, le).unwrap_or(0.0))
                .collect(),
        ),
        16 | 18 => TagValue::Uints(
            (0..count)
                .map(|i| read_u64(payload, i * 8, le).unwrap_or(0))
                .collect(),
        ),
        17 => TagValue::Ints(
            (0..count)
                .map(|i| read_i64_checked(payload, i * 8, le).unwrap_or(0))
                .collect(),
        ),
        _ => return None,
    };
    Some(val)
}

fn parse_ifd(raw: &[u8]) -> Result<(bool, HashMap<u16, TagValue>), String> {
    if raw.len() < 8 {
        return Err("file too short to be a valid TIFF/GeoTIFF".to_string());
    }
    let le = match &raw[0..2] {
        b"II" => true,
        b"MM" => false,
        other => return Err(format!("unrecognized TIFF byte-order mark: {other:?}")),
    };
    let version = read_u16(raw, 2, le)?;
    if version == 43 {
        return parse_bigtiff_ifd(raw, le);
    }
    if version != 42 {
        return Err(format!(
            "invalid TIFF magic version {version} (expected 42 or 43)"
        ));
    }
    let ifd_offset = read_u32(raw, 4, le)? as usize;
    if ifd_offset.checked_add(2).is_none_or(|end| end > raw.len()) {
        return Err("TIFF IFD offset points past end of file".to_string());
    }
    let n_entries = read_u16(raw, ifd_offset, le)? as usize;
    let table_end = ifd_offset
        .checked_add(2)
        .and_then(|o| o.checked_add(n_entries.checked_mul(12)?))
        .ok_or_else(|| "TIFF IFD table size overflow".to_string())?;
    if table_end > raw.len() {
        return Err(format!(
            "truncated TIFF IFD table: {n_entries} entries exceed file length {}",
            raw.len()
        ));
    }

    let mut tags = HashMap::with_capacity(n_entries);
    let mut pos = ifd_offset + 2;
    for _ in 0..n_entries {
        let tag = read_u16(raw, pos, le)?;
        let ttype = read_u16(raw, pos + 2, le)?;
        let count = read_u32(raw, pos + 4, le)? as usize;
        let val_bytes = &raw[pos + 8..pos + 12];
        pos += 12;

        let unit_size = match ttype {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2usize,
            4 | 9 | 11 => 4usize,
            5 | 10 | 12 => 8usize,
            _ => continue,
        };
        let total_bytes = count
            .checked_mul(unit_size)
            .ok_or_else(|| format!("TIFF tag {tag} size overflow"))?;
        let payload = if total_bytes <= 4 {
            &val_bytes[..total_bytes]
        } else {
            let data_off = read_u32(val_bytes, 0, le)? as usize;
            let data_end = data_off
                .checked_add(total_bytes)
                .ok_or_else(|| format!("TIFF tag {tag} offset overflow"))?;
            if data_end > raw.len() {
                return Err(format!(
                    "truncated TIFF tag {tag} payload (offset={data_off}, bytes={total_bytes}, len={})",
                    raw.len()
                ));
            }
            &raw[data_off..data_end]
        };

        if let Some(val) = decode_tag_payload(ttype, count, payload, le) {
            tags.insert(tag, val);
        }
    }

    Ok((le, tags))
}

fn parse_bigtiff_ifd(raw: &[u8], le: bool) -> Result<(bool, HashMap<u16, TagValue>), String> {
    if raw.len() < 16 {
        return Err("file too short to be a valid BigTIFF".to_string());
    }
    let offset_size = read_u16(raw, 4, le)?;
    let reserved = read_u16(raw, 6, le)?;
    if offset_size != 8 || reserved != 0 {
        return Err(format!(
            "invalid BigTIFF header fields (offset_size={offset_size}, reserved={reserved})"
        ));
    }
    let ifd_offset_u64 = read_u64(raw, 8, le)?;
    let ifd_offset = usize::try_from(ifd_offset_u64)
        .map_err(|_| "BigTIFF IFD offset exceeds platform address space".to_string())?;
    if ifd_offset.checked_add(8).is_none_or(|end| end > raw.len()) {
        return Err("BigTIFF IFD offset points past end of file".to_string());
    }
    let n_entries_u64 = read_u64(raw, ifd_offset, le)?;
    let n_entries = usize::try_from(n_entries_u64)
        .map_err(|_| "BigTIFF IFD entry count exceeds platform limits".to_string())?;
    if n_entries > MAX_IFD_ENTRIES {
        return Err(format!(
            "BigTIFF IFD entry count {n_entries} exceeds safe limit {MAX_IFD_ENTRIES}"
        ));
    }
    let table_end = ifd_offset
        .checked_add(8)
        .and_then(|o| o.checked_add(n_entries.checked_mul(20)?))
        .ok_or_else(|| "BigTIFF IFD table size overflow".to_string())?;
    if table_end > raw.len() {
        return Err(format!(
            "truncated BigTIFF IFD table: {n_entries} entries exceed file length {}",
            raw.len()
        ));
    }

    let mut tags = HashMap::with_capacity(n_entries);
    let mut pos = ifd_offset + 8;
    for _ in 0..n_entries {
        let tag = read_u16(raw, pos, le)?;
        let ttype = read_u16(raw, pos + 2, le)?;
        let count_u64 = read_u64(raw, pos + 4, le)?;
        let count = usize::try_from(count_u64)
            .map_err(|_| format!("BigTIFF tag {tag} count exceeds platform limits"))?;
        let val_bytes = &raw[pos + 12..pos + 20];
        pos += 20;

        let unit_size = match ttype {
            1 | 2 | 6 | 7 => 1usize,
            3 | 8 => 2usize,
            4 | 9 | 11 => 4usize,
            5 | 10 | 12 | 16 | 17 | 18 => 8usize,
            _ => continue,
        };
        let total_bytes = count
            .checked_mul(unit_size)
            .ok_or_else(|| format!("BigTIFF tag {tag} size overflow"))?;
        let payload = if total_bytes <= 8 {
            &val_bytes[..total_bytes]
        } else {
            let data_off_u64 = read_u64(val_bytes, 0, le)?;
            let data_off = usize::try_from(data_off_u64)
                .map_err(|_| format!("BigTIFF tag {tag} offset exceeds platform limits"))?;
            let data_end = data_off
                .checked_add(total_bytes)
                .ok_or_else(|| format!("BigTIFF tag {tag} offset overflow"))?;
            if data_end > raw.len() {
                return Err(format!(
                    "truncated BigTIFF tag {tag} payload (offset={data_off}, bytes={total_bytes}, len={})",
                    raw.len()
                ));
            }
            &raw[data_off..data_end]
        };

        if let Some(val) = decode_tag_payload(ttype, count, payload, le) {
            tags.insert(tag, val);
        }
    }

    Ok((le, tags))
}

/// Pure-Rust TIFF 6.0 MSB-first LZW (`Compression = 5`) decoder.
///
/// Supports `CLEAR_CODE` (256), `EOI_CODE` (257), 9..=12-bit early-change transitions,
/// and repeated clear-table resets.
fn lzw_decode_tiff(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    const CLEAR_CODE: u16 = 256;
    const EOI_CODE: u16 = 257;
    const NONE_PREFIX: u16 = 0xFFFF;

    let mut prefix = [NONE_PREFIX; 4096];
    let mut suffix = [0u8; 4096];
    let mut first_byte = [0u8; 4096];
    for c in 0..256usize {
        suffix[c] = c as u8;
        first_byte[c] = c as u8;
    }

    let mut out = Vec::with_capacity(data.len().min(max_output));
    let mut rev_stack = Vec::with_capacity(64);
    let mut byte_pos = 0usize;
    let mut bit_buf: u64 = 0;
    let mut bit_count: u8 = 0;

    let mut next_code: u16 = 258;
    let mut code_bits: u8 = 9;
    let mut prev_code: Option<u16> = None;

    let read_code =
        |bits: u8, byte_pos: &mut usize, bit_buf: &mut u64, bit_count: &mut u8| -> Option<u16> {
            while *bit_count < bits {
                if *byte_pos >= data.len() {
                    return None;
                }
                *bit_buf = (*bit_buf << 8) | u64::from(data[*byte_pos]);
                *byte_pos += 1;
                *bit_count += 8;
            }
            *bit_count -= bits;
            let mask = (1u64 << bits) - 1;
            Some(((*bit_buf >> *bit_count) & mask) as u16)
        };

    while let Some(code) = read_code(code_bits, &mut byte_pos, &mut bit_buf, &mut bit_count) {
        if code == EOI_CODE {
            break;
        }
        if code == CLEAR_CODE {
            next_code = 258;
            code_bits = 9;
            prev_code = None;
            continue;
        }

        let Some(old) = prev_code else {
            if code >= 256 {
                return Err(format!("invalid initial TIFF LZW code {code}"));
            }
            if out.len() >= max_output {
                return Err("TIFF LZW decompressed chunk exceeds expected size limit".to_string());
            }
            out.push(code as u8);
            prev_code = Some(code);
            continue;
        };

        let emit_code = if code < next_code {
            let fc = first_byte[code as usize];
            if (next_code as usize) < 4096 {
                let idx = next_code as usize;
                prefix[idx] = old;
                suffix[idx] = fc;
                first_byte[idx] = first_byte[old as usize];
                next_code += 1;
            }
            code
        } else if code == next_code {
            if (next_code as usize) >= 4096 {
                return Err("TIFF LZW dictionary overflow".to_string());
            }
            let fc = first_byte[old as usize];
            let idx = next_code as usize;
            prefix[idx] = old;
            suffix[idx] = fc;
            first_byte[idx] = fc;
            next_code += 1;
            code
        } else {
            return Err(format!(
                "corrupt TIFF LZW stream: code {code} exceeds table size {next_code}"
            ));
        };

        rev_stack.clear();
        let mut cur = emit_code;
        let mut steps = 0usize;
        while cur != NONE_PREFIX {
            rev_stack.push(suffix[cur as usize]);
            cur = prefix[cur as usize];
            steps += 1;
            if steps > 4096 {
                return Err("corrupt TIFF LZW dictionary cycle".to_string());
            }
        }
        if out.len() + rev_stack.len() > max_output {
            return Err("TIFF LZW decompressed chunk exceeds expected size limit".to_string());
        }
        out.extend(rev_stack.iter().rev().copied());

        // TIFF 6.0 early-change bit-width transitions
        if next_code == 511 && code_bits == 9 {
            code_bits = 10;
        } else if next_code == 1023 && code_bits == 10 {
            code_bits = 11;
        } else if next_code == 2047 && code_bits == 11 {
            code_bits = 12;
        }

        prev_code = Some(code);
    }

    Ok(out)
}

/// Pure-Rust TIFF PackBits (`Compression = 32773`) RLE decoder.
fn packbits_decode(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len().min(max_output));
    let mut i = 0usize;
    while i < data.len() {
        let n = data[i] as i8;
        i += 1;
        if n >= 0 {
            let count = (n as usize) + 1;
            if i + count > data.len() {
                return Err("truncated PackBits literal run".to_string());
            }
            if out.len() + count > max_output {
                return Err("PackBits decompressed chunk exceeds expected size limit".to_string());
            }
            out.extend_from_slice(&data[i..i + count]);
            i += count;
        } else if n >= -127 {
            let count = ((-n) as usize) + 1;
            if i >= data.len() {
                return Err("truncated PackBits repeat run".to_string());
            }
            if out.len() + count > max_output {
                return Err("PackBits decompressed chunk exceeds expected size limit".to_string());
            }
            let val = data[i];
            i += 1;
            out.resize(out.len() + count, val);
        }
        // n == -128 is a PackBits no-op
    }
    Ok(out)
}

fn decompress_chunk(
    data: &[u8],
    compression: u16,
    expected_bytes: usize,
) -> Result<Vec<u8>, String> {
    let max_output = expected_bytes.saturating_add(65_536).min(MAX_DECODED_BYTES);
    match compression {
        1 => Ok(data.to_vec()),
        5 => lzw_decode_tiff(data, max_output),
        8 | 32946 => {
            let mut out = Vec::new();
            let mut z = ZlibDecoder::new(data).take((max_output as u64) + 1);
            if z.read_to_end(&mut out).is_ok() && out.len() <= max_output {
                return Ok(out);
            }
            out.clear();
            let mut raw_d = DeflateDecoder::new(data).take((max_output as u64) + 1);
            raw_d
                .read_to_end(&mut out)
                .map_err(|e| format!("failed to deflate-decompress TIFF chunk: {e}"))?;
            if out.len() > max_output {
                return Err(
                    "TIFF Deflate decompressed chunk exceeds expected size limit".to_string(),
                );
            }
            Ok(out)
        }
        32773 => packbits_decode(data, max_output),
        other => Err(format!(
            "unsupported TIFF compression {other} (supported: 1=Uncompressed, 5=LZW, 8/32946=Deflate, 32773=PackBits)"
        )),
    }
}

/// Undo TIFF Technical Note 3 floating-point predictor (`Predictor = 3`) for `f32` or `f64` rows.
///
/// Reverses horizontal byte-wise differencing (stride = `samples`) and unshuffles the
/// big-endian byte planes back into TIFF-endian (`le` or big-endian) IEEE-754 float values.
fn undo_floating_point_predictor(
    buf: &mut [u8],
    row_pixels: usize,
    nrows: usize,
    samples: usize,
    bps: usize,
    le: bool,
) -> Result<(), String> {
    if !matches!(bps, 32 | 64) {
        return Err(format!(
            "TIFF Predictor=3 requires 32-bit or 64-bit floating-point samples, got BitsPerSample={bps}"
        ));
    }
    let bytes_per_sample = bps / 8;
    let n_vals = row_pixels
        .checked_mul(samples)
        .ok_or_else(|| "TIFF Predictor=3 row size overflow".to_string())?;
    let row_bytes = n_vals
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| "TIFF Predictor=3 row byte size overflow".to_string())?;
    let mut scratch = vec![0u8; row_bytes];

    for r in 0..nrows {
        let base = r * row_bytes;
        if base + row_bytes > buf.len() {
            break;
        }
        let row = &mut buf[base..base + row_bytes];
        for i in samples..row_bytes {
            row[i] = row[i].wrapping_add(row[i - samples]);
        }
        scratch.copy_from_slice(row);
        for i in 0..n_vals {
            let dst_base = i * bytes_per_sample;
            for b in 0..bytes_per_sample {
                let src_val = scratch[b * n_vals + i];
                let dst_b = if le { bytes_per_sample - 1 - b } else { b };
                row[dst_base + dst_b] = src_val;
            }
        }
    }
    Ok(())
}

fn undo_horizontal_predictor(
    buf: &mut [u8],
    row_pixels: usize,
    nrows: usize,
    samples: usize,
    bps: usize,
    le: bool,
) {
    let bytes_per_sample = bps / 8;
    let row_bytes = row_pixels * samples * bytes_per_sample;
    for r in 0..nrows {
        let base = r * row_bytes;
        if base + row_bytes > buf.len() {
            break;
        }
        let row = &mut buf[base..base + row_bytes];
        match bytes_per_sample {
            1 => {
                for i in samples..row.len() {
                    row[i] = row[i].wrapping_add(row[i - samples]);
                }
            }
            2 => {
                for px in 1..row_pixels {
                    for s in 0..samples {
                        let cur = (px * samples + s) * 2;
                        let prev = ((px - 1) * samples + s) * 2;
                        let a = if le {
                            u16::from_le_bytes([row[prev], row[prev + 1]])
                        } else {
                            u16::from_be_bytes([row[prev], row[prev + 1]])
                        };
                        let b = if le {
                            u16::from_le_bytes([row[cur], row[cur + 1]])
                        } else {
                            u16::from_be_bytes([row[cur], row[cur + 1]])
                        };
                        let sum = a.wrapping_add(b);
                        let bytes = if le {
                            sum.to_le_bytes()
                        } else {
                            sum.to_be_bytes()
                        };
                        row[cur] = bytes[0];
                        row[cur + 1] = bytes[1];
                    }
                }
            }
            4 => {
                for px in 1..row_pixels {
                    for s in 0..samples {
                        let cur = (px * samples + s) * 4;
                        let prev = ((px - 1) * samples + s) * 4;
                        let (Ok(a), Ok(b)) = (read_u32(row, prev, le), read_u32(row, cur, le))
                        else {
                            break;
                        };
                        let sum = a.wrapping_add(b);
                        let bytes = if le {
                            sum.to_le_bytes()
                        } else {
                            sum.to_be_bytes()
                        };
                        row[cur..cur + 4].copy_from_slice(&bytes);
                    }
                }
            }
            8 => {
                for px in 1..row_pixels {
                    for s in 0..samples {
                        let cur = (px * samples + s) * 8;
                        let prev = ((px - 1) * samples + s) * 8;
                        let (Ok(a), Ok(b)) = (read_u64(row, prev, le), read_u64(row, cur, le))
                        else {
                            break;
                        };
                        let sum = a.wrapping_add(b);
                        let bytes = if le {
                            sum.to_le_bytes()
                        } else {
                            sum.to_be_bytes()
                        };
                        row[cur..cur + 8].copy_from_slice(&bytes);
                    }
                }
            }
            _ => {}
        }
    }
}

fn decode_sample_f64(
    bytes: &[u8],
    sample_format: u16,
    bps: usize,
    le: bool,
) -> Result<f64, String> {
    match (sample_format, bps) {
        (1, 8) => Ok(bytes[0] as f64),
        (1, 16) => Ok(if le {
            u16::from_le_bytes([bytes[0], bytes[1]]) as f64
        } else {
            u16::from_be_bytes([bytes[0], bytes[1]]) as f64
        }),
        (1, 32) => Ok(read_u32(bytes, 0, le)? as f64),
        (2, 8) => Ok((bytes[0] as i8) as f64),
        (2, 16) => Ok(read_i16(bytes, 0, le) as f64),
        (2, 32) => Ok(read_i32(bytes, 0, le) as f64),
        (3, 32) => Ok(read_f32(bytes, 0, le) as f64),
        (3, 64) => read_f64_checked(bytes, 0, le),
        _ => Err(format!(
            "unsupported TIFF pixel format (SampleFormat={sample_format}, BitsPerSample={bps})"
        )),
    }
}

struct GeoMeta {
    extent: GeoRasterExtent,
    affine: Option<[f64; 6]>,
    is_rotated: bool,
    crs: Option<String>,
    source_crs: Option<InputCrs>,
    is_geographic: bool,
    nodata: Option<f64>,
    flip_x: bool,
    flip_y: bool,
}

fn extract_geo_meta(
    tags: &HashMap<u16, TagValue>,
    width: usize,
    height: usize,
) -> Result<GeoMeta, String> {
    let mut geog_crs: Option<String> = None;
    let mut proj_crs: Option<String> = None;
    let mut model_type: Option<usize> = None;
    let mut pixel_is_point = false;

    if let Some(gk_val) = tags.get(&34735) {
        let gk = gk_val.as_usize_list();
        if gk.len() < 4 {
            return Err("truncated GeoKeyDirectoryTag header".to_string());
        }
        let n_keys = gk[3];
        if 4 + 4 * n_keys > gk.len() {
            return Err("truncated GeoKeyDirectoryTag entries".to_string());
        }
        let ascii_params = tags.get(&34737).and_then(TagValue::as_str).unwrap_or("");
        for k in 0..n_keys {
            let base = 4 + 4 * k;
            let key_id = gk[base];
            let loc = gk[base + 1];
            let count = gk[base + 2];
            let val_off = gk[base + 3];
            match (key_id, loc) {
                (1024, 0) => model_type = Some(val_off),
                (1025, 0) => pixel_is_point = val_off == 2,
                (3072, 0) if val_off > 0 && val_off != 32767 => {
                    proj_crs = Some(format!("EPSG:{val_off}"));
                }
                (2048, 0) if val_off > 0 && val_off != 32767 => {
                    geog_crs = Some(format!("EPSG:{val_off}"));
                }
                (3073, 34737) if proj_crs.is_none() && val_off + count <= ascii_params.len() => {
                    let s = ascii_params[val_off..val_off + count].trim_matches(['|', ' ', '\0']);
                    if !s.is_empty() && !s.eq_ignore_ascii_case("unknown") {
                        proj_crs = Some(s.to_string());
                    }
                }
                (2049, 34737) if geog_crs.is_none() && val_off + count <= ascii_params.len() => {
                    let s = ascii_params[val_off..val_off + count].trim_matches(['|', ' ', '\0']);
                    if !s.is_empty() && !s.eq_ignore_ascii_case("unknown") {
                        geog_crs = Some(s.to_string());
                    }
                }
                _ => {}
            }
        }
    }

    let (crs, is_geographic) = if let Some(pc) = proj_crs {
        (Some(pc), false)
    } else if matches!(model_type, Some(1) | Some(3)) {
        (
            Some(format!("GeoTIFF ModelType={}", model_type.unwrap_or(1))),
            false,
        )
    } else {
        let parsed_geo = geog_crs
            .as_deref()
            .and_then(InputCrs::parse)
            .is_none_or(|c| c.is_geographic());
        (geog_crs, parsed_geo)
    };

    let source_crs = match crs.as_deref() {
        Some(c) => {
            let p = InputCrs::parse(c);
            if !is_geographic && p == Some(InputCrs::Geographic) {
                None
            } else {
                p
            }
        }
        None => Some(InputCrs::Geographic),
    };

    let mut extent = GeoRasterExtent::global();
    let mut affine: Option<[f64; 6]> = None;
    let mut is_rotated = false;
    let mut flip_x = false;
    let mut flip_y = false;

    let scale = tags
        .get(&33550)
        .map(TagValue::as_f64_list)
        .unwrap_or_default();
    let tie = tags
        .get(&33922)
        .map(TagValue::as_f64_list)
        .unwrap_or_default();
    let xform = tags
        .get(&34264)
        .map(TagValue::as_f64_list)
        .unwrap_or_default();

    if scale.len() >= 2 && tie.len() >= 6 && scale[0] != 0.0 && scale[1] != 0.0 {
        let sx = scale[0];
        let sy = scale[1];
        let (ti, tj, tx, ty) = (tie[0], tie[1], tie[3], tie[4]);
        let mut x0 = tx - ti * sx;
        let mut y0 = ty + tj * sy;
        if pixel_is_point {
            x0 -= 0.5 * sx;
            y0 += 0.5 * sy;
        }
        let x1 = x0 + (width as f64) * sx;
        let y1 = y0 - (height as f64) * sy;
        flip_x = sx < 0.0;
        flip_y = sy < 0.0;
        extent = GeoRasterExtent::new(x0.min(x1), x0.max(x1), y0.min(y1), y0.max(y1));
        affine = Some([
            extent.lon_min,
            sx.abs(),
            0.0,
            extent.lat_max,
            0.0,
            -sy.abs(),
        ]);
    } else if xform.len() >= 16 {
        let (a, b, c_z, tx) = (xform[0], xform[1], xform[2], xform[3]);
        let (d, e, f_z, ty) = (xform[4], xform[5], xform[6], xform[7]);
        if c_z.abs() > 1e-12 || f_z.abs() > 1e-12 {
            return Err("3D skewed GeoTIFF ModelTransformationTag is not supported".to_string());
        }
        let det = a * e - b * d;
        if !det.is_finite() || det.abs() <= 1e-24 {
            return Err("degenerate GeoTIFF ModelTransformationTag affine".to_string());
        }
        let ox = tx - if pixel_is_point { 0.5 * (a + b) } else { 0.0 };
        let oy = ty - if pixel_is_point { 0.5 * (d + e) } else { 0.0 };
        if b.abs() > 1e-12 || d.abs() > 1e-12 {
            is_rotated = true;
            affine = Some([ox, a, b, oy, d, e]);
            let w = width as f64;
            let h = height as f64;
            let xs = [ox, ox + w * a, ox + h * b, ox + w * a + h * b];
            let ys = [oy, oy + w * d, oy + h * e, oy + w * d + h * e];
            let xmin = xs.into_iter().fold(f64::INFINITY, f64::min);
            let xmax = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
            let ymin = ys.into_iter().fold(f64::INFINITY, f64::min);
            let ymax = ys.into_iter().fold(f64::NEG_INFINITY, f64::max);
            extent = GeoRasterExtent::new(xmin, xmax, ymin, ymax);
        } else {
            let x1 = ox + a * (width as f64);
            let y1 = oy + e * (height as f64);
            flip_x = a < 0.0;
            flip_y = e > 0.0;
            extent = GeoRasterExtent::new(ox.min(x1), ox.max(x1), oy.min(y1), oy.max(y1));
            affine = Some([extent.lon_min, a.abs(), 0.0, extent.lat_max, 0.0, -e.abs()]);
        }
    }

    let nodata = tags
        .get(&42113)
        .and_then(TagValue::as_str)
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite());

    Ok(GeoMeta {
        extent,
        affine,
        is_rotated,
        crs,
        source_crs,
        is_geographic,
        nodata,
        flip_x,
        flip_y,
    })
}

enum DecodedPixelLayout {
    /// Interleaved chunky pixel buffer (`height * width * samples_per_pixel * bytes_per_sample`).
    Chunky(Vec<u8>),
    /// Separate per-band pixel planes (`samples_per_pixel` buffers of `height * width * bytes_per_sample`).
    Planar(Vec<Vec<u8>>),
}

struct DecodedRawGeoTiff {
    le: bool,
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bps: usize,
    sample_format: u16,
    compression: u16,
    geo: GeoMeta,
    layout: DecodedPixelLayout,
}

fn decode_raw_geotiff(raw: &[u8]) -> Result<DecodedRawGeoTiff, String> {
    let (le, tags) = parse_ifd(raw)?;
    let width = tags
        .get(&256)
        .and_then(TagValue::first_usize)
        .ok_or_else(|| "GeoTIFF missing ImageWidth tag (256)".to_string())?;
    let height = tags
        .get(&257)
        .and_then(TagValue::first_usize)
        .ok_or_else(|| "GeoTIFF missing ImageLength tag (257)".to_string())?;
    if width == 0 || height == 0 {
        return Err(format!("invalid GeoTIFF dimensions {width}x{height}"));
    }

    let compression = tags.get(&259).and_then(TagValue::first_usize).unwrap_or(1) as u16;
    let samples_per_pixel = tags.get(&277).and_then(TagValue::first_usize).unwrap_or(1);
    if samples_per_pixel == 0 {
        return Err("invalid GeoTIFF SamplesPerPixel=0".to_string());
    }
    let planar_config = tags.get(&284).and_then(TagValue::first_usize).unwrap_or(1);
    let predictor = tags.get(&317).and_then(TagValue::first_usize).unwrap_or(1);

    let bps_list = tags
        .get(&258)
        .map(TagValue::as_usize_list)
        .unwrap_or_default();
    let bps = bps_list.first().copied().unwrap_or(8);
    if bps_list.iter().any(|&v| v != bps) {
        return Err(format!(
            "heterogeneous per-band BitsPerSample {bps_list:?} is not supported"
        ));
    }
    if !matches!(bps, 8 | 16 | 32 | 64) {
        return Err(format!("unsupported TIFF BitsPerSample={bps}"));
    }

    let sf_list = tags
        .get(&339)
        .map(TagValue::as_usize_list)
        .unwrap_or_default();
    let sample_format = sf_list.first().copied().unwrap_or(1) as u16;
    if sf_list.iter().any(|&v| v as u16 != sample_format) {
        return Err(format!(
            "heterogeneous per-band SampleFormat {sf_list:?} is not supported"
        ));
    }

    if !matches!(planar_config, 1 | 2) {
        return Err(format!(
            "unsupported TIFF PlanarConfiguration={planar_config} (supported: 1=chunky, 2=planar)"
        ));
    }
    if !matches!(predictor, 1..=3) {
        return Err(format!(
            "unsupported TIFF Predictor={predictor} (supported: 1=none, 2=horizontal, 3=floating-point)"
        ));
    }

    let bytes_per_sample = bps / 8;
    let pixel_stride = samples_per_pixel
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| "GeoTIFF pixel stride overflow".to_string())?;
    let total_bytes = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(pixel_stride))
        .ok_or_else(|| "GeoTIFF image byte size overflow".to_string())?;
    if total_bytes > MAX_DECODED_BYTES {
        return Err(format!(
            "GeoTIFF decoded buffer size ({total_bytes} bytes) exceeds safe limit ({MAX_DECODED_BYTES} bytes)"
        ));
    }

    let geo = extract_geo_meta(&tags, width, height)?;
    let is_tiled = tags.contains_key(&324) && tags.contains_key(&322) && tags.contains_key(&323);

    let layout = if planar_config == 1 {
        let mut pixel_buf = vec![0u8; total_bytes];
        if is_tiled {
            let tile_w = tags
                .get(&322)
                .and_then(TagValue::first_usize)
                .ok_or_else(|| "missing TileWidth (322)".to_string())?;
            let tile_h = tags
                .get(&323)
                .and_then(TagValue::first_usize)
                .ok_or_else(|| "missing TileLength (323)".to_string())?;
            let offsets = tags
                .get(&324)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            let counts = tags
                .get(&325)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            if tile_w == 0 || tile_h == 0 || offsets.len() != counts.len() {
                return Err("malformed GeoTIFF tile layout".to_string());
            }
            let tiles_across = width.div_ceil(tile_w);
            let tiles_down = height.div_ceil(tile_h);
            let total_tiles = tiles_across
                .checked_mul(tiles_down)
                .ok_or_else(|| "GeoTIFF tile grid overflow".to_string())?;
            if offsets.len() < total_tiles {
                return Err("truncated GeoTIFF tile offset table".to_string());
            }
            let tile_bytes = tile_w
                .checked_mul(tile_h)
                .and_then(|n| n.checked_mul(pixel_stride))
                .ok_or_else(|| "GeoTIFF tile byte size overflow".to_string())?;
            for ty in 0..tiles_down {
                for tx in 0..tiles_across {
                    let tidx = ty * tiles_across + tx;
                    let off = offsets[tidx];
                    let cnt = counts[tidx];
                    if off.checked_add(cnt).is_none_or(|end| end > raw.len()) {
                        return Err(format!("truncated TIFF tile {tidx}"));
                    }
                    let mut chunk =
                        decompress_chunk(&raw[off..off + cnt], compression, tile_bytes)?;
                    if predictor == 2 {
                        undo_horizontal_predictor(
                            &mut chunk,
                            tile_w,
                            tile_h,
                            samples_per_pixel,
                            bps,
                            le,
                        );
                    } else if predictor == 3 {
                        undo_floating_point_predictor(
                            &mut chunk,
                            tile_w,
                            tile_h,
                            samples_per_pixel,
                            bps,
                            le,
                        )?;
                    }
                    let copy_h = tile_h.min(height.saturating_sub(ty * tile_h));
                    let copy_w = tile_w.min(width.saturating_sub(tx * tile_w));
                    for r in 0..copy_h {
                        let src_start = r * tile_w * pixel_stride;
                        let src_end = src_start + copy_w * pixel_stride;
                        if src_end > chunk.len() {
                            return Err(format!("truncated decompressed TIFF tile {tidx}"));
                        }
                        let dst_row = ty * tile_h + r;
                        let dst_start = (dst_row * width + tx * tile_w) * pixel_stride;
                        pixel_buf[dst_start..dst_start + copy_w * pixel_stride]
                            .copy_from_slice(&chunk[src_start..src_end]);
                    }
                }
            }
        } else {
            let offsets = tags
                .get(&273)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            let counts = tags
                .get(&279)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            if offsets.is_empty() || offsets.len() != counts.len() {
                return Err("missing or malformed TIFF StripOffsets/StripByteCounts".to_string());
            }
            let rows_per_strip = tags
                .get(&278)
                .and_then(TagValue::first_usize)
                .unwrap_or(height)
                .max(1);
            let row_bytes = width * pixel_stride;
            let mut cur_row = 0usize;
            for (sidx, (&off, &cnt)) in offsets.iter().zip(counts.iter()).enumerate() {
                if cur_row >= height {
                    break;
                }
                if off.checked_add(cnt).is_none_or(|end| end > raw.len()) {
                    return Err(format!("truncated TIFF strip {sidx}"));
                }
                let strip_rows = rows_per_strip.min(height - cur_row);
                let need_bytes = strip_rows * row_bytes;
                let mut chunk = decompress_chunk(&raw[off..off + cnt], compression, need_bytes)?;
                if chunk.len() < need_bytes {
                    return Err(format!(
                        "truncated TIFF strip {sidx} data: got {} bytes, expected {need_bytes}",
                        chunk.len()
                    ));
                }
                if predictor == 2 {
                    undo_horizontal_predictor(
                        &mut chunk,
                        width,
                        strip_rows,
                        samples_per_pixel,
                        bps,
                        le,
                    );
                } else if predictor == 3 {
                    undo_floating_point_predictor(
                        &mut chunk,
                        width,
                        strip_rows,
                        samples_per_pixel,
                        bps,
                        le,
                    )?;
                }
                let dst_start = cur_row * row_bytes;
                pixel_buf[dst_start..dst_start + need_bytes].copy_from_slice(&chunk[..need_bytes]);
                cur_row += strip_rows;
            }
        }
        DecodedPixelLayout::Chunky(pixel_buf)
    } else {
        // PlanarConfiguration = 2: each band is stored in its own sequence of strips or tiles.
        let band_bytes = height
            .checked_mul(width)
            .and_then(|n| n.checked_mul(bytes_per_sample))
            .ok_or_else(|| "GeoTIFF planar band byte size overflow".to_string())?;
        let mut planes = Vec::with_capacity(samples_per_pixel);
        if is_tiled {
            let tile_w = tags
                .get(&322)
                .and_then(TagValue::first_usize)
                .ok_or_else(|| "missing TileWidth (322)".to_string())?;
            let tile_h = tags
                .get(&323)
                .and_then(TagValue::first_usize)
                .ok_or_else(|| "missing TileLength (323)".to_string())?;
            let offsets = tags
                .get(&324)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            let counts = tags
                .get(&325)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            if tile_w == 0 || tile_h == 0 || offsets.len() != counts.len() {
                return Err("malformed GeoTIFF planar tile layout".to_string());
            }
            let tiles_across = width.div_ceil(tile_w);
            let tiles_down = height.div_ceil(tile_h);
            let tiles_per_band = tiles_across
                .checked_mul(tiles_down)
                .ok_or_else(|| "GeoTIFF planar tile grid overflow".to_string())?;
            let total_tiles = tiles_per_band
                .checked_mul(samples_per_pixel)
                .ok_or_else(|| "GeoTIFF total planar tiles overflow".to_string())?;
            if offsets.len() < total_tiles {
                return Err("truncated GeoTIFF planar tile offset table".to_string());
            }
            let tile_bytes = tile_w
                .checked_mul(tile_h)
                .and_then(|n| n.checked_mul(bytes_per_sample))
                .ok_or_else(|| "GeoTIFF planar tile byte size overflow".to_string())?;
            for band_idx in 0..samples_per_pixel {
                let mut plane_buf = vec![0u8; band_bytes];
                for ty in 0..tiles_down {
                    for tx in 0..tiles_across {
                        let tidx = band_idx * tiles_per_band + ty * tiles_across + tx;
                        let off = offsets[tidx];
                        let cnt = counts[tidx];
                        if off.checked_add(cnt).is_none_or(|end| end > raw.len()) {
                            return Err(format!("truncated TIFF planar tile {tidx}"));
                        }
                        let mut chunk =
                            decompress_chunk(&raw[off..off + cnt], compression, tile_bytes)?;
                        if predictor == 2 {
                            undo_horizontal_predictor(&mut chunk, tile_w, tile_h, 1, bps, le);
                        } else if predictor == 3 {
                            undo_floating_point_predictor(&mut chunk, tile_w, tile_h, 1, bps, le)?;
                        }
                        let copy_h = tile_h.min(height.saturating_sub(ty * tile_h));
                        let copy_w = tile_w.min(width.saturating_sub(tx * tile_w));
                        for r in 0..copy_h {
                            let src_start = r * tile_w * bytes_per_sample;
                            let src_end = src_start + copy_w * bytes_per_sample;
                            if src_end > chunk.len() {
                                return Err(format!(
                                    "truncated decompressed TIFF planar tile {tidx}"
                                ));
                            }
                            let dst_row = ty * tile_h + r;
                            let dst_start = (dst_row * width + tx * tile_w) * bytes_per_sample;
                            plane_buf[dst_start..dst_start + copy_w * bytes_per_sample]
                                .copy_from_slice(&chunk[src_start..src_end]);
                        }
                    }
                }
                planes.push(plane_buf);
            }
        } else {
            let offsets = tags
                .get(&273)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            let counts = tags
                .get(&279)
                .map(TagValue::as_usize_list)
                .unwrap_or_default();
            if offsets.is_empty() || offsets.len() != counts.len() {
                return Err("missing or malformed TIFF StripOffsets/StripByteCounts".to_string());
            }
            let rows_per_strip = tags
                .get(&278)
                .and_then(TagValue::first_usize)
                .unwrap_or(height)
                .max(1);
            let strips_per_band = height.div_ceil(rows_per_strip);
            let total_strips = strips_per_band
                .checked_mul(samples_per_pixel)
                .ok_or_else(|| "GeoTIFF planar strip count overflow".to_string())?;
            if offsets.len() < total_strips {
                return Err(format!(
                    "truncated planar TIFF StripOffsets: got {}, expected at least {total_strips}",
                    offsets.len()
                ));
            }
            let row_bytes = width * bytes_per_sample;
            for band_idx in 0..samples_per_pixel {
                let mut plane_buf = vec![0u8; band_bytes];
                let mut cur_row = 0usize;
                for s in 0..strips_per_band {
                    let sidx = band_idx * strips_per_band + s;
                    let off = offsets[sidx];
                    let cnt = counts[sidx];
                    if off.checked_add(cnt).is_none_or(|end| end > raw.len()) {
                        return Err(format!("truncated TIFF planar strip {sidx}"));
                    }
                    let strip_rows = rows_per_strip.min(height - cur_row);
                    let need_bytes = strip_rows * row_bytes;
                    let mut chunk =
                        decompress_chunk(&raw[off..off + cnt], compression, need_bytes)?;
                    if chunk.len() < need_bytes {
                        return Err(format!(
                            "truncated TIFF planar strip {sidx} data: got {} bytes, expected {need_bytes}",
                            chunk.len()
                        ));
                    }
                    if predictor == 2 {
                        undo_horizontal_predictor(&mut chunk, width, strip_rows, 1, bps, le);
                    } else if predictor == 3 {
                        undo_floating_point_predictor(&mut chunk, width, strip_rows, 1, bps, le)?;
                    }
                    let dst_start = cur_row * row_bytes;
                    plane_buf[dst_start..dst_start + need_bytes]
                        .copy_from_slice(&chunk[..need_bytes]);
                    cur_row += strip_rows;
                }
                planes.push(plane_buf);
            }
        }
        DecodedPixelLayout::Planar(planes)
    };

    Ok(DecodedRawGeoTiff {
        le,
        width,
        height,
        samples_per_pixel,
        bps,
        sample_format,
        compression,
        geo,
        layout,
    })
}

/// Read a classic TIFF / BigTIFF / GeoTIFF byte slice into a single-band scalar or 8-bit RGBA [`GeoTiffRaster`].
///
/// Supports uncompressed (`1`), LZW (`5`), Deflate (`8` / `32946`), and PackBits (`32773`) strips
/// and tiles, horizontal (`2`) and floating-point (`3`) predictors, chunky (`1`) and planar (`2`)
/// layouts, integer and IEEE-754 float scalar bands, and 8-bit RGB/RGBA.
/// `band` is 1-based when selecting a single band from a multi-band raster.
pub fn read_geotiff_bytes(raw: &[u8], band: Option<usize>) -> Result<GeoTiffRaster, String> {
    let dec = decode_raw_geotiff(raw)?;
    let bytes_per_sample = dec.bps / 8;
    let pixel_stride = dec.samples_per_pixel * bytes_per_sample;
    let is_rgba = band.is_none()
        && matches!(dec.samples_per_pixel, 3 | 4)
        && dec.sample_format == 1
        && dec.bps == 8;

    let data = if is_rgba {
        let mut rgba = vec![255u8; dec.width * dec.height * 4];
        match &dec.layout {
            DecodedPixelLayout::Chunky(pixel_buf) => {
                for r in 0..dec.height {
                    let dst_r = if dec.geo.flip_y {
                        dec.height - 1 - r
                    } else {
                        r
                    };
                    for c in 0..dec.width {
                        let dst_c = if dec.geo.flip_x { dec.width - 1 - c } else { c };
                        let s_off = (r * dec.width + c) * dec.samples_per_pixel;
                        let d_off = (dst_r * dec.width + dst_c) * 4;
                        rgba[d_off] = pixel_buf[s_off];
                        rgba[d_off + 1] = pixel_buf[s_off + 1];
                        rgba[d_off + 2] = pixel_buf[s_off + 2];
                        rgba[d_off + 3] = if dec.samples_per_pixel == 4 {
                            pixel_buf[s_off + 3]
                        } else {
                            255
                        };
                    }
                }
            }
            DecodedPixelLayout::Planar(planes) => {
                for r in 0..dec.height {
                    let dst_r = if dec.geo.flip_y {
                        dec.height - 1 - r
                    } else {
                        r
                    };
                    for c in 0..dec.width {
                        let dst_c = if dec.geo.flip_x { dec.width - 1 - c } else { c };
                        let s_idx = r * dec.width + c;
                        let d_off = (dst_r * dec.width + dst_c) * 4;
                        rgba[d_off] = planes[0][s_idx];
                        rgba[d_off + 1] = planes[1][s_idx];
                        rgba[d_off + 2] = planes[2][s_idx];
                        rgba[d_off + 3] = if dec.samples_per_pixel == 4 {
                            planes[3][s_idx]
                        } else {
                            255
                        };
                    }
                }
            }
        }
        GeoTiffData::Rgba(rgba)
    } else {
        let sel_band = band.unwrap_or(1);
        if sel_band == 0 || sel_band > dec.samples_per_pixel {
            return Err(format!(
                "requested band {sel_band} out of range 1..={}",
                dec.samples_per_pixel
            ));
        }
        let b_idx = sel_band - 1;
        let mut vals = vec![0.0_f64; dec.width * dec.height];
        match &dec.layout {
            DecodedPixelLayout::Chunky(pixel_buf) => {
                for r in 0..dec.height {
                    let dst_r = if dec.geo.flip_y {
                        dec.height - 1 - r
                    } else {
                        r
                    };
                    for c in 0..dec.width {
                        let dst_c = if dec.geo.flip_x { dec.width - 1 - c } else { c };
                        let s_off = (r * dec.width + c) * pixel_stride + b_idx * bytes_per_sample;
                        vals[dst_r * dec.width + dst_c] = decode_sample_f64(
                            &pixel_buf[s_off..s_off + bytes_per_sample],
                            dec.sample_format,
                            dec.bps,
                            dec.le,
                        )?;
                    }
                }
            }
            DecodedPixelLayout::Planar(planes) => {
                let plane = &planes[b_idx];
                for r in 0..dec.height {
                    let dst_r = if dec.geo.flip_y {
                        dec.height - 1 - r
                    } else {
                        r
                    };
                    for c in 0..dec.width {
                        let dst_c = if dec.geo.flip_x { dec.width - 1 - c } else { c };
                        let s_off = (r * dec.width + c) * bytes_per_sample;
                        vals[dst_r * dec.width + dst_c] = decode_sample_f64(
                            &plane[s_off..s_off + bytes_per_sample],
                            dec.sample_format,
                            dec.bps,
                            dec.le,
                        )?;
                    }
                }
            }
        }
        GeoTiffData::Scalar(vals)
    };

    Ok(GeoTiffRaster {
        width: dec.width,
        height: dec.height,
        bands: dec.samples_per_pixel,
        data,
        extent: dec.geo.extent,
        affine: dec.geo.affine,
        is_rotated: dec.geo.is_rotated,
        crs: dec.geo.crs,
        source_crs: dec.geo.source_crs,
        is_geographic: dec.geo.is_geographic,
        nodata: dec.geo.nodata,
        compression: dec.compression,
    })
}

/// Read an arbitrary `N`-band GeoTIFF byte slice into a [`MultiBandGeoTiff`].
///
/// Supports `uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`, `float32`, and `float64`
/// samples; chunky (`PlanarConfiguration=1`) and planar (`PlanarConfiguration=2`) layouts;
/// stripped and tiled rasters; Uncompressed, LZW, Deflate, and PackBits compression;
/// Predictors `1`, `2`, and `3`; little- and big-endian classic TIFF and BigTIFF.
pub fn read_geotiff_multiband_bytes(bytes: &[u8]) -> Result<MultiBandGeoTiff, String> {
    let dec = decode_raw_geotiff(bytes)?;
    let n_pixels = dec
        .width
        .checked_mul(dec.height)
        .ok_or_else(|| "GeoTIFF pixel count overflow".to_string())?;
    let f64_bytes = n_pixels
        .checked_mul(dec.samples_per_pixel)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| "GeoTIFF multiband f64 allocation overflow".to_string())?;
    if f64_bytes > MAX_DECODED_BYTES {
        return Err(format!(
            "GeoTIFF multiband f64 buffer ({f64_bytes} bytes) exceeds safe limit ({MAX_DECODED_BYTES} bytes)"
        ));
    }

    let bytes_per_sample = dec.bps / 8;
    let pixel_stride = dec.samples_per_pixel * bytes_per_sample;
    let mut bands = Vec::with_capacity(dec.samples_per_pixel);

    match &dec.layout {
        DecodedPixelLayout::Chunky(pixel_buf) => {
            for b_idx in 0..dec.samples_per_pixel {
                let mut vals = vec![0.0_f64; n_pixels];
                for r in 0..dec.height {
                    let dst_r = if dec.geo.flip_y {
                        dec.height - 1 - r
                    } else {
                        r
                    };
                    for c in 0..dec.width {
                        let dst_c = if dec.geo.flip_x { dec.width - 1 - c } else { c };
                        let s_off = (r * dec.width + c) * pixel_stride + b_idx * bytes_per_sample;
                        vals[dst_r * dec.width + dst_c] = decode_sample_f64(
                            &pixel_buf[s_off..s_off + bytes_per_sample],
                            dec.sample_format,
                            dec.bps,
                            dec.le,
                        )?;
                    }
                }
                bands.push(vals);
            }
        }
        DecodedPixelLayout::Planar(planes) => {
            for plane in planes {
                let mut vals = vec![0.0_f64; n_pixels];
                for r in 0..dec.height {
                    let dst_r = if dec.geo.flip_y {
                        dec.height - 1 - r
                    } else {
                        r
                    };
                    for c in 0..dec.width {
                        let dst_c = if dec.geo.flip_x { dec.width - 1 - c } else { c };
                        let s_off = (r * dec.width + c) * bytes_per_sample;
                        vals[dst_r * dec.width + dst_c] = decode_sample_f64(
                            &plane[s_off..s_off + bytes_per_sample],
                            dec.sample_format,
                            dec.bps,
                            dec.le,
                        )?;
                    }
                }
                bands.push(vals);
            }
        }
    }

    Ok(MultiBandGeoTiff {
        width: dec.width,
        height: dec.height,
        band_count: dec.samples_per_pixel,
        bands,
        extent: dec.geo.extent,
        affine: dec.geo.affine,
        is_rotated: dec.geo.is_rotated,
        crs: dec.geo.crs,
        source_crs: dec.geo.source_crs,
        is_geographic: dec.geo.is_geographic,
        nodata: dec.geo.nodata,
        compression: dec.compression,
        bits_per_sample: dec.bps,
        sample_format: dec.sample_format,
    })
}

/// Read an arbitrary `N`-band GeoTIFF file from disk using [`read_geotiff_multiband_bytes`].
pub fn read_geotiff_multiband_file(path: &Path) -> Result<MultiBandGeoTiff, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read GeoTIFF '{}': {e}", path.display()))?;
    read_geotiff_multiband_bytes(&bytes)
}

/// Read a GeoTIFF file from disk using [`read_geotiff_bytes`].
pub fn read_geotiff_file(path: &Path, band: Option<usize>) -> Result<GeoTiffRaster, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read GeoTIFF '{}': {e}", path.display()))?;
    read_geotiff_bytes(&bytes, band)
}

/// Write a synthetic single-band `f32` GeoTIFF into bytes (uncompressed or Deflate-compressed).
///
/// Useful for offline unit tests and synthetic geospatial raster workflows.
pub fn encode_geotiff_f32_bytes(
    data: &[f32],
    width: usize,
    height: usize,
    extent: GeoRasterExtent,
    epsg: u16,
    nodata: Option<f64>,
    deflate: bool,
) -> Result<Vec<u8>, String> {
    use flate2::{Compression, write::ZlibEncoder};
    use std::io::Write;

    if data.len() != width * height || width == 0 || height == 0 {
        return Err("invalid GeoTIFF dimensions or data length".to_string());
    }
    let mut raw_pixels = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw_pixels.extend_from_slice(&v.to_le_bytes());
    }
    let strip_bytes = if deflate {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&raw_pixels)
            .map_err(|e| format!("deflate encode failed: {e}"))?;
        enc.finish()
            .map_err(|e| format!("deflate finish failed: {e}"))?
    } else {
        raw_pixels
    };

    let sx = (extent.lon_max - extent.lon_min) / (width as f64);
    let sy = (extent.lat_max - extent.lat_min) / (height as f64);
    let scale_payload: Vec<u8> = [sx, sy, 0.0_f64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let tie_payload: Vec<u8> = [0.0_f64, 0.0, 0.0, extent.lon_min, extent.lat_max, 0.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();

    let is_geo_epsg = epsg == 4326 || epsg == 4269 || epsg == 4258;
    let geokeys: Vec<u16> = if is_geo_epsg {
        vec![
            1, 1, 0, 3, // header: version=1, rev=1.0, 3 keys
            1024, 0, 1, 2, // GTModelTypeGeoKey = Geographic
            1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
            2048, 0, 1, epsg, // GeographicTypeGeoKey
        ]
    } else {
        vec![
            1, 1, 0, 3, // header
            1024, 0, 1, 1, // GTModelTypeGeoKey = Projected
            1025, 0, 1, 1, // GTRasterTypeGeoKey = PixelIsArea
            3072, 0, 1, epsg, // ProjectedCSTypeGeoKey
        ]
    };
    let geokey_payload: Vec<u8> = geokeys.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nodata_payload: Option<Vec<u8>> = nodata.map(|nd| {
        let mut s = format!("{nd}").into_bytes();
        s.push(0);
        s
    });

    // Build TIFF layout: 8-byte header + IFD + extra tag payloads + strip data
    let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (256, 4, 1, (width as u32).to_le_bytes().to_vec()),
        (257, 4, 1, (height as u32).to_le_bytes().to_vec()),
        (258, 3, 1, 32u16.to_le_bytes().to_vec()),
        (
            259,
            3,
            1,
            (if deflate { 8u16 } else { 1u16 }).to_le_bytes().to_vec(),
        ),
        (273, 4, 1, vec![0, 0, 0, 0]), // placeholder for StripOffsets
        (277, 3, 1, 1u16.to_le_bytes().to_vec()),
        (278, 4, 1, (height as u32).to_le_bytes().to_vec()),
        (279, 4, 1, (strip_bytes.len() as u32).to_le_bytes().to_vec()),
        (284, 3, 1, 1u16.to_le_bytes().to_vec()),
        (339, 3, 1, 3u16.to_le_bytes().to_vec()), // IEEE float
        (33550, 12, 3, scale_payload),
        (33922, 12, 6, tie_payload),
        (34735, 3, geokeys.len() as u32, geokey_payload),
    ];
    if let Some(nd_bytes) = nodata_payload {
        entries.push((42113, 2, nd_bytes.len() as u32, nd_bytes));
    }
    entries.sort_by_key(|e| e.0);

    let ifd_offset = 8u32;
    let ifd_size = 2 + entries.len() * 12 + 4;
    let mut extra_buf = Vec::new();
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&ifd_offset.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());

    let extra_base = (ifd_offset as usize) + ifd_size;
    let mut strip_entry_pos = 0usize;
    for (tag, ttype, count, payload) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ttype.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        if tag == 273 {
            strip_entry_pos = out.len();
            out.extend_from_slice(&[0u8; 4]);
        } else if payload.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(&payload);
            out.extend_from_slice(&inline);
        } else {
            let off = (extra_base + extra_buf.len()) as u32;
            out.extend_from_slice(&off.to_le_bytes());
            extra_buf.extend_from_slice(&payload);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    out.extend_from_slice(&extra_buf);

    let strip_offset = out.len() as u32;
    out[strip_entry_pos..strip_entry_pos + 4].copy_from_slice(&strip_offset.to_le_bytes());
    out.extend_from_slice(&strip_bytes);
    Ok(out)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn roundtrips_uncompressed_and_deflate_geotiff() {
        let w = 8usize;
        let h = 6usize;
        let pixels: Vec<f32> = (0..w * h).map(|i| (i as f32) * 1.5 - 10.0).collect();
        let ext = GeoRasterExtent::new(-10.0, 30.0, 35.0, 65.0);

        for deflate in [false, true] {
            let bytes =
                encode_geotiff_f32_bytes(&pixels, w, h, ext, 4326, Some(-9999.0), deflate).unwrap();
            let raster = read_geotiff_bytes(&bytes, None).unwrap();
            assert_eq!(raster.width, w);
            assert_eq!(raster.height, h);
            assert_eq!(raster.compression, if deflate { 8 } else { 1 });
            assert_eq!(raster.crs.as_deref(), Some("EPSG:4326"));
            assert_eq!(raster.source_crs, Some(InputCrs::Geographic));
            assert!(raster.is_geographic);
            assert_eq!(raster.nodata, Some(-9999.0));
            assert!((raster.extent.lon_min - (-10.0)).abs() < 1e-9);
            assert!((raster.extent.lon_max - 30.0).abs() < 1e-9);
            assert!((raster.extent.lat_min - 35.0).abs() < 1e-9);
            assert!((raster.extent.lat_max - 65.0).abs() < 1e-9);
            match raster.data {
                GeoTiffData::Scalar(vals) => {
                    assert_eq!(vals.len(), w * h);
                    for (a, b) in vals.iter().zip(pixels.iter()) {
                        assert!((*a - (*b as f64)).abs() < 1e-5);
                    }
                }
                _ => panic!("expected Scalar raster"),
            }
        }
    }

    #[test]
    fn reads_projected_utm_deflate_geotiff() {
        let pixels: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0];
        let ext = GeoRasterExtent::new(500_000.0, 520_000.0, 5_700_000.0, 5_720_000.0);
        let bytes = encode_geotiff_f32_bytes(&pixels, 2, 2, ext, 32631, None, true).unwrap();
        let raster = read_geotiff_bytes(&bytes, None).unwrap();
        assert_eq!(raster.crs.as_deref(), Some("EPSG:32631"));
        assert!(!raster.is_geographic);
        assert_eq!(
            raster.source_crs,
            Some(InputCrs::Utm {
                zone: 31,
                south: false
            })
        );
    }

    pub(crate) fn apply_fp_predictor_encode(
        raw_be_or_le: &[u8],
        row_pixels: usize,
        nrows: usize,
        samples: usize,
        bps: usize,
        le: bool,
    ) -> Vec<u8> {
        let bytes_per_sample = bps / 8;
        let n_vals = row_pixels * samples;
        let row_bytes = n_vals * bytes_per_sample;
        let mut out = vec![0u8; nrows * row_bytes];
        for r in 0..nrows {
            let src = &raw_be_or_le[r * row_bytes..(r + 1) * row_bytes];
            let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
            for i in 0..n_vals {
                for b in 0..bytes_per_sample {
                    let src_b = if le { bytes_per_sample - 1 - b } else { b };
                    dst[b * n_vals + i] = src[i * bytes_per_sample + src_b];
                }
            }
            for i in (samples..row_bytes).rev() {
                dst[i] = dst[i].wrapping_sub(dst[i - samples]);
            }
        }
        out
    }

    fn packbits_encode(input: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < input.len() {
            let mut run = 1usize;
            while i + run < input.len() && run < 128 && input[i + run] == input[i] {
                run += 1;
            }
            if run >= 3 {
                out.push((-(run as i8 - 1)) as u8);
                out.push(input[i]);
                i += run;
            } else {
                let start = i;
                while i < input.len() && (i - start) < 128 {
                    if i + 2 < input.len() && input[i] == input[i + 1] && input[i] == input[i + 2] {
                        break;
                    }
                    i += 1;
                }
                let lit = i - start;
                out.push((lit - 1) as u8);
                out.extend_from_slice(&input[start..i]);
            }
        }
        out
    }

    pub(crate) fn apply_horiz_predictor_encode(
        raw: &[u8],
        row_pixels: usize,
        nrows: usize,
        samples: usize,
        bps: usize,
        le: bool,
    ) -> Vec<u8> {
        let bytes_per_sample = bps / 8;
        let row_bytes = row_pixels * samples * bytes_per_sample;
        let mut out = raw.to_vec();
        for r in 0..nrows {
            let row = &mut out[r * row_bytes..(r + 1) * row_bytes];
            match bytes_per_sample {
                1 => {
                    for i in (samples..row.len()).rev() {
                        row[i] = row[i].wrapping_sub(row[i - samples]);
                    }
                }
                2 => {
                    for px in (1..row_pixels).rev() {
                        for s in 0..samples {
                            let cur = (px * samples + s) * 2;
                            let prev = ((px - 1) * samples + s) * 2;
                            let a = if le {
                                u16::from_le_bytes([row[prev], row[prev + 1]])
                            } else {
                                u16::from_be_bytes([row[prev], row[prev + 1]])
                            };
                            let b = if le {
                                u16::from_le_bytes([row[cur], row[cur + 1]])
                            } else {
                                u16::from_be_bytes([row[cur], row[cur + 1]])
                            };
                            let diff = b.wrapping_sub(a);
                            let bytes = if le {
                                diff.to_le_bytes()
                            } else {
                                diff.to_be_bytes()
                            };
                            row[cur] = bytes[0];
                            row[cur + 1] = bytes[1];
                        }
                    }
                }
                _ => {}
            }
        }
        out
    }

    pub(crate) fn build_classic_tiff(
        le: bool,
        mut entries: Vec<(u16, u16, u32, Vec<u8>)>,
        chunks: &[Vec<u8>],
        offset_tag: u16,
    ) -> Vec<u8> {
        entries.sort_by_key(|e| e.0);
        let ifd_offset = 8usize;
        let ifd_size = 2 + entries.len() * 12 + 4;
        let extra_base = ifd_offset + ifd_size;
        let mut extra_buf = Vec::new();
        let mut out = Vec::new();
        out.extend_from_slice(if le { b"II" } else { b"MM" });
        out.extend_from_slice(&if le {
            42u16.to_le_bytes()
        } else {
            42u16.to_be_bytes()
        });
        out.extend_from_slice(&if le {
            (ifd_offset as u32).to_le_bytes()
        } else {
            (ifd_offset as u32).to_be_bytes()
        });
        out.extend_from_slice(&if le {
            (entries.len() as u16).to_le_bytes()
        } else {
            (entries.len() as u16).to_be_bytes()
        });

        let mut offset_pos = 0usize;
        for (tag, ttype, count, payload) in entries {
            out.extend_from_slice(&if le {
                tag.to_le_bytes()
            } else {
                tag.to_be_bytes()
            });
            out.extend_from_slice(&if le {
                ttype.to_le_bytes()
            } else {
                ttype.to_be_bytes()
            });
            out.extend_from_slice(&if le {
                count.to_le_bytes()
            } else {
                count.to_be_bytes()
            });
            if payload.len() <= 4 {
                if tag == offset_tag {
                    offset_pos = out.len();
                }
                let mut inline = [0u8; 4];
                inline[..payload.len()].copy_from_slice(&payload);
                out.extend_from_slice(&inline);
            } else {
                let off = extra_base + extra_buf.len();
                if tag == offset_tag {
                    offset_pos = off;
                }
                out.extend_from_slice(&if le {
                    (off as u32).to_le_bytes()
                } else {
                    (off as u32).to_be_bytes()
                });
                extra_buf.extend_from_slice(&payload);
            }
        }
        out.extend_from_slice(&[0u8; 4]);
        out.extend_from_slice(&extra_buf);

        for (i, chunk) in chunks.iter().enumerate() {
            let off = out.len() as u32;
            let bytes = if le {
                off.to_le_bytes()
            } else {
                off.to_be_bytes()
            };
            out[offset_pos + i * 4..offset_pos + (i + 1) * 4].copy_from_slice(&bytes);
            out.extend_from_slice(chunk);
        }
        out
    }

    pub(crate) fn build_bigtiff(
        le: bool,
        mut entries: Vec<(u16, u16, u64, Vec<u8>)>,
        chunks: &[Vec<u8>],
        offset_tag: u16,
    ) -> Vec<u8> {
        entries.sort_by_key(|e| e.0);
        let ifd_offset = 16usize;
        let ifd_size = 8 + entries.len() * 20 + 8;
        let extra_base = ifd_offset + ifd_size;
        let mut extra_buf = Vec::new();
        let mut out = Vec::new();
        out.extend_from_slice(if le { b"II" } else { b"MM" });
        out.extend_from_slice(&if le {
            43u16.to_le_bytes()
        } else {
            43u16.to_be_bytes()
        });
        out.extend_from_slice(&if le {
            8u16.to_le_bytes()
        } else {
            8u16.to_be_bytes()
        });
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&if le {
            (ifd_offset as u64).to_le_bytes()
        } else {
            (ifd_offset as u64).to_be_bytes()
        });
        out.extend_from_slice(&if le {
            (entries.len() as u64).to_le_bytes()
        } else {
            (entries.len() as u64).to_be_bytes()
        });

        let mut offset_pos = 0usize;
        for (tag, ttype, count, payload) in entries {
            out.extend_from_slice(&if le {
                tag.to_le_bytes()
            } else {
                tag.to_be_bytes()
            });
            out.extend_from_slice(&if le {
                ttype.to_le_bytes()
            } else {
                ttype.to_be_bytes()
            });
            out.extend_from_slice(&if le {
                count.to_le_bytes()
            } else {
                count.to_be_bytes()
            });
            if payload.len() <= 8 {
                if tag == offset_tag {
                    offset_pos = out.len();
                }
                let mut inline = [0u8; 8];
                inline[..payload.len()].copy_from_slice(&payload);
                out.extend_from_slice(&inline);
            } else {
                let off = extra_base + extra_buf.len();
                if tag == offset_tag {
                    offset_pos = off;
                }
                out.extend_from_slice(&if le {
                    (off as u64).to_le_bytes()
                } else {
                    (off as u64).to_be_bytes()
                });
                extra_buf.extend_from_slice(&payload);
            }
        }
        out.extend_from_slice(&[0u8; 8]); // next IFD = 0
        out.extend_from_slice(&extra_buf);

        for (i, chunk) in chunks.iter().enumerate() {
            let off = out.len() as u64;
            let bytes = if le {
                off.to_le_bytes()
            } else {
                off.to_be_bytes()
            };
            out[offset_pos + i * 8..offset_pos + (i + 1) * 8].copy_from_slice(&bytes);
            out.extend_from_slice(chunk);
        }
        out
    }

    fn u16_b(v: u16, le: bool) -> Vec<u8> {
        if le {
            v.to_le_bytes().to_vec()
        } else {
            v.to_be_bytes().to_vec()
        }
    }
    fn u32_b(v: u32, le: bool) -> Vec<u8> {
        if le {
            v.to_le_bytes().to_vec()
        } else {
            v.to_be_bytes().to_vec()
        }
    }

    #[test]
    fn roundtrips_lzw_scalar_and_packbits_geotiff() {
        let w = 12usize;
        let h = 10usize;
        // Repeated values exercise PackBits runs and LZW dictionary entries.
        let vals: Vec<f32> = (0..w * h).map(|i| ((i / 3) as f32) * 2.25 - 15.5).collect();
        let raw_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        // 1. LZW scalar GeoTIFF
        let lzw_chunk = crate::tiff_encode::lzw_encode_tiff(&raw_bytes);
        let lzw_entries = vec![
            (256, 4, 1, u32_b(w as u32, true)),
            (257, 4, 1, u32_b(h as u32, true)),
            (258, 3, 1, u16_b(32, true)),
            (259, 3, 1, u16_b(5, true)), // LZW
            (273, 4, 1, vec![0; 4]),
            (277, 3, 1, u16_b(1, true)),
            (278, 4, 1, u32_b(h as u32, true)),
            (279, 4, 1, u32_b(lzw_chunk.len() as u32, true)),
            (284, 3, 1, u16_b(1, true)),
            (339, 3, 1, u16_b(3, true)),
        ];
        let lzw_tiff = build_classic_tiff(true, lzw_entries, &[lzw_chunk], 273);
        let dec_lzw = read_geotiff_bytes(&lzw_tiff, None).unwrap();
        assert_eq!(dec_lzw.compression, 5);
        match dec_lzw.data {
            GeoTiffData::Scalar(v) => {
                assert_eq!(v.len(), vals.len());
                for (a, b) in v.iter().zip(vals.iter()) {
                    assert!((*a - (*b as f64)).abs() < 1e-6);
                }
            }
            _ => panic!("expected scalar"),
        }

        // 2. PackBits scalar GeoTIFF (uint16)
        let u16_vals: Vec<u16> = (0..w * h)
            .map(|i| if i % 4 < 3 { 420 } else { i as u16 })
            .collect();
        let u16_raw: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pb_chunk = packbits_encode(&u16_raw);
        let pb_entries = vec![
            (256, 4, 1, u32_b(w as u32, true)),
            (257, 4, 1, u32_b(h as u32, true)),
            (258, 3, 1, u16_b(16, true)),
            (259, 3, 1, u16_b(32773, true)), // PackBits
            (273, 4, 1, vec![0; 4]),
            (277, 3, 1, u16_b(1, true)),
            (278, 4, 1, u32_b(h as u32, true)),
            (279, 4, 1, u32_b(pb_chunk.len() as u32, true)),
            (284, 3, 1, u16_b(1, true)),
            (339, 3, 1, u16_b(1, true)),
        ];
        let pb_tiff = build_classic_tiff(true, pb_entries, &[pb_chunk], 273);
        let dec_pb = read_geotiff_bytes(&pb_tiff, None).unwrap();
        assert_eq!(dec_pb.compression, 32773);
        match dec_pb.data {
            GeoTiffData::Scalar(v) => {
                assert_eq!(v.len(), u16_vals.len());
                for (a, b) in v.iter().zip(u16_vals.iter()) {
                    assert_eq!(*a, *b as f64);
                }
            }
            _ => panic!("expected scalar"),
        }
    }

    #[test]
    fn roundtrips_predictor3_f32_and_f64_deflate_lzw_endian_and_tiled() {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let w = 8usize;
        let h = 6usize;

        for le in [true, false] {
            for compression in [8u16, 5u16] {
                // f32 stripped Predictor=3
                let f32_vals: Vec<f32> = (0..w * h)
                    .map(|i| ((i as f32) * 0.375 - 5.125).sin() * 1000.0)
                    .collect();
                let raw32: Vec<u8> = f32_vals
                    .iter()
                    .flat_map(|v| if le { v.to_le_bytes() } else { v.to_be_bytes() })
                    .collect();
                let pred32 = apply_fp_predictor_encode(&raw32, w, h, 1, 32, le);
                let chunk32 = if compression == 8 {
                    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
                    enc.write_all(&pred32).unwrap();
                    enc.finish().unwrap()
                } else {
                    crate::tiff_encode::lzw_encode_tiff(&pred32)
                };
                let entries32 = vec![
                    (256, 4, 1, u32_b(w as u32, le)),
                    (257, 4, 1, u32_b(h as u32, le)),
                    (258, 3, 1, u16_b(32, le)),
                    (259, 3, 1, u16_b(compression, le)),
                    (273, 4, 1, vec![0; 4]),
                    (277, 3, 1, u16_b(1, le)),
                    (278, 4, 1, u32_b(h as u32, le)),
                    (279, 4, 1, u32_b(chunk32.len() as u32, le)),
                    (284, 3, 1, u16_b(1, le)),
                    (317, 3, 1, u16_b(3, le)), // Predictor=3
                    (339, 3, 1, u16_b(3, le)),
                ];
                let tiff32 = build_classic_tiff(le, entries32, &[chunk32], 273);
                let dec32 = read_geotiff_bytes(&tiff32, None).unwrap();
                match dec32.data {
                    GeoTiffData::Scalar(v) => {
                        for (a, b) in v.iter().zip(f32_vals.iter()) {
                            assert!(
                                (*a - (*b as f64)).abs() < 1e-6,
                                "f32 predictor=3 mismatch (le={le}, comp={compression})"
                            );
                        }
                    }
                    _ => panic!("expected scalar"),
                }

                // f64 tiled (4x4 tiles) Predictor=3
                let f64_vals: Vec<f64> = (0..w * h)
                    .map(|i| (i as f64) * 123.456_789_012 - 987.654_321)
                    .collect();
                let tile_w = 4usize;
                let tile_h = 4usize;
                let mut tiles = Vec::new();
                for ty in 0..h.div_ceil(tile_h) {
                    for tx in 0..w.div_ceil(tile_w) {
                        let mut tile_raw = vec![0u8; tile_w * tile_h * 8];
                        for r in 0..tile_h {
                            for c in 0..tile_w {
                                let gx = tx * tile_w + c;
                                let gy = ty * tile_h + r;
                                let val = if gx < w && gy < h {
                                    f64_vals[gy * w + gx]
                                } else {
                                    0.0
                                };
                                let b = if le {
                                    val.to_le_bytes()
                                } else {
                                    val.to_be_bytes()
                                };
                                let off = (r * tile_w + c) * 8;
                                tile_raw[off..off + 8].copy_from_slice(&b);
                            }
                        }
                        let pred = apply_fp_predictor_encode(&tile_raw, tile_w, tile_h, 1, 64, le);
                        let enc_tile = if compression == 8 {
                            let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
                            enc.write_all(&pred).unwrap();
                            enc.finish().unwrap()
                        } else {
                            crate::tiff_encode::lzw_encode_tiff(&pred)
                        };
                        tiles.push(enc_tile);
                    }
                }
                let counts_payload: Vec<u8> = tiles
                    .iter()
                    .flat_map(|t| u32_b(t.len() as u32, le))
                    .collect();
                let entries64 = vec![
                    (256, 4, 1, u32_b(w as u32, le)),
                    (257, 4, 1, u32_b(h as u32, le)),
                    (258, 3, 1, u16_b(64, le)),
                    (259, 3, 1, u16_b(compression, le)),
                    (277, 3, 1, u16_b(1, le)),
                    (284, 3, 1, u16_b(1, le)),
                    (317, 3, 1, u16_b(3, le)),
                    (322, 4, 1, u32_b(tile_w as u32, le)),
                    (323, 4, 1, u32_b(tile_h as u32, le)),
                    (324, 4, tiles.len() as u32, vec![0; tiles.len() * 4]),
                    (325, 4, tiles.len() as u32, counts_payload),
                    (339, 3, 1, u16_b(3, le)),
                ];
                let tiff64 = build_classic_tiff(le, entries64, &tiles, 324);
                let dec64 = read_geotiff_bytes(&tiff64, None).unwrap();
                match dec64.data {
                    GeoTiffData::Scalar(v) => {
                        for (a, b) in v.iter().zip(f64_vals.iter()) {
                            assert!(
                                (*a - *b).abs() < 1e-12,
                                "f64 tiled predictor=3 mismatch (le={le}, comp={compression})"
                            );
                        }
                    }
                    _ => panic!("expected scalar"),
                }
            }
        }
    }

    #[test]
    fn roundtrips_bigtiff_scalar_and_tiled_geotiff() {
        let w = 6usize;
        let h = 4usize;
        let vals: Vec<f32> = (0..w * h).map(|i| (i as f32) * 3.5 + 1.0).collect();
        let raw_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let lzw_chunk = crate::tiff_encode::lzw_encode_tiff(&raw_bytes);

        // 1. BigTIFF stripped scalar with LONG8 StripOffsets/StripByteCounts + EPSG:3035 GeoKey
        let geokeys: Vec<u16> = vec![1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3035];
        let geokey_payload: Vec<u8> = geokeys.iter().flat_map(|v| v.to_le_bytes()).collect();
        let entries = vec![
            (256, 4, 1, (w as u32).to_le_bytes().to_vec()),
            (257, 4, 1, (h as u32).to_le_bytes().to_vec()),
            (258, 3, 1, 32u16.to_le_bytes().to_vec()),
            (259, 3, 1, 5u16.to_le_bytes().to_vec()),
            (273, 16, 1, vec![0; 8]), // LONG8 StripOffsets
            (277, 3, 1, 1u16.to_le_bytes().to_vec()),
            (278, 4, 1, (h as u32).to_le_bytes().to_vec()),
            (279, 16, 1, (lzw_chunk.len() as u64).to_le_bytes().to_vec()), // LONG8 StripByteCounts
            (284, 3, 1, 1u16.to_le_bytes().to_vec()),
            (339, 3, 1, 3u16.to_le_bytes().to_vec()),
            (34735, 3, geokeys.len() as u64, geokey_payload),
        ];
        let bigtiff = build_bigtiff(true, entries, &[lzw_chunk], 273);
        let dec = read_geotiff_bytes(&bigtiff, None).unwrap();
        assert_eq!(dec.width, w);
        assert_eq!(dec.height, h);
        assert_eq!(dec.source_crs, Some(InputCrs::EPSG_3035));
        match dec.data {
            GeoTiffData::Scalar(v) => {
                for (a, b) in v.iter().zip(vals.iter()) {
                    assert!((*a - (*b as f64)).abs() < 1e-6);
                }
            }
            _ => panic!("expected scalar"),
        }

        // 2. BigTIFF tiled (4x2 tiles) with 64-bit TileOffsets/TileByteCounts
        let tile_w = 4usize;
        let tile_h = 2usize;
        let mut tiles = Vec::new();
        for ty in 0..h.div_ceil(tile_h) {
            for tx in 0..w.div_ceil(tile_w) {
                let mut tbuf = vec![0u8; tile_w * tile_h * 4];
                for r in 0..tile_h {
                    for c in 0..tile_w {
                        let gx = tx * tile_w + c;
                        let gy = ty * tile_h + r;
                        let v = if gx < w && gy < h {
                            vals[gy * w + gx]
                        } else {
                            0.0
                        };
                        let off = (r * tile_w + c) * 4;
                        tbuf[off..off + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
                tiles.push(tbuf);
            }
        }
        let tile_counts: Vec<u8> = tiles
            .iter()
            .flat_map(|t| (t.len() as u64).to_le_bytes())
            .collect();
        let tiled_entries = vec![
            (256, 4, 1, (w as u32).to_le_bytes().to_vec()),
            (257, 4, 1, (h as u32).to_le_bytes().to_vec()),
            (258, 3, 1, 32u16.to_le_bytes().to_vec()),
            (259, 3, 1, 1u16.to_le_bytes().to_vec()),
            (277, 3, 1, 1u16.to_le_bytes().to_vec()),
            (284, 3, 1, 1u16.to_le_bytes().to_vec()),
            (322, 4, 1, (tile_w as u32).to_le_bytes().to_vec()),
            (323, 4, 1, (tile_h as u32).to_le_bytes().to_vec()),
            (324, 16, tiles.len() as u64, vec![0; tiles.len() * 8]),
            (325, 16, tiles.len() as u64, tile_counts),
            (339, 3, 1, 3u16.to_le_bytes().to_vec()),
        ];
        let bigtiff_tiled = build_bigtiff(true, tiled_entries, &tiles, 324);
        let dec_tiled = read_geotiff_bytes(&bigtiff_tiled, None).unwrap();
        match dec_tiled.data {
            GeoTiffData::Scalar(v) => {
                for (a, b) in v.iter().zip(vals.iter()) {
                    assert!((*a - (*b as f64)).abs() < 1e-6);
                }
            }
            _ => panic!("expected scalar"),
        }

        // 3. Reject corrupt BigTIFF with invalid offset_size or truncated IFD
        let mut bad = bigtiff.clone();
        bad[4] = 4; // invalid offset_size != 8
        assert!(read_geotiff_bytes(&bad, None).is_err());
        assert!(read_geotiff_bytes(&bigtiff[..12], None).is_err());
    }

    /// Encode a synthetic N-band GeoTIFF for testing (supports u8/u16/i16/f32/f64, chunky/planar,
    /// stripped/tiled, Uncompressed/LZW/Deflate/PackBits, Predictor 1/2/3, classic/BigTIFF).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_multiband_test_geotiff(
        width: usize,
        height: usize,
        bands_raw: &[Vec<u8>],
        bps: u16,
        sample_format: u16,
        planar_config: u16,
        compression: u16,
        predictor: u16,
        tiled: Option<(usize, usize)>,
        bigtiff: bool,
        extent: GeoRasterExtent,
        epsg: u16,
        nodata: Option<f64>,
    ) -> Vec<u8> {
        use flate2::{Compression, write::ZlibEncoder};
        use std::io::Write;

        let n_bands = bands_raw.len();
        let bytes_per_sample = (bps as usize) / 8;

        let compress_block = |mut raw_block: Vec<u8>, row_px: usize, nrows: usize, spp: usize| {
            if predictor == 2 {
                raw_block = apply_horiz_predictor_encode(
                    &raw_block,
                    row_px,
                    nrows,
                    spp,
                    bps as usize,
                    true,
                );
            } else if predictor == 3 {
                raw_block =
                    apply_fp_predictor_encode(&raw_block, row_px, nrows, spp, bps as usize, true);
            }
            match compression {
                1 => raw_block,
                5 => crate::tiff_encode::lzw_encode_tiff(&raw_block),
                8 => {
                    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
                    enc.write_all(&raw_block).unwrap();
                    enc.finish().unwrap()
                }
                32773 => packbits_encode(&raw_block),
                other => panic!("unsupported test compression {other}"),
            }
        };

        let mut chunks: Vec<Vec<u8>> = Vec::new();
        if let Some((tile_w, tile_h)) = tiled {
            let tiles_x = width.div_ceil(tile_w);
            let tiles_y = height.div_ceil(tile_h);
            if planar_config == 1 {
                let stride = n_bands * bytes_per_sample;
                for ty in 0..tiles_y {
                    for tx in 0..tiles_x {
                        let mut tile = vec![0u8; tile_w * tile_h * stride];
                        for r in 0..tile_h {
                            for c in 0..tile_w {
                                let gx = tx * tile_w + c;
                                let gy = ty * tile_h + r;
                                if gx < width && gy < height {
                                    let src_idx = (gy * width + gx) * bytes_per_sample;
                                    let dst_base = (r * tile_w + c) * stride;
                                    for (b, band) in bands_raw.iter().enumerate() {
                                        let dst = dst_base + b * bytes_per_sample;
                                        tile[dst..dst + bytes_per_sample].copy_from_slice(
                                            &band[src_idx..src_idx + bytes_per_sample],
                                        );
                                    }
                                }
                            }
                        }
                        chunks.push(compress_block(tile, tile_w, tile_h, n_bands));
                    }
                }
            } else {
                for band in bands_raw {
                    for ty in 0..tiles_y {
                        for tx in 0..tiles_x {
                            let mut tile = vec![0u8; tile_w * tile_h * bytes_per_sample];
                            for r in 0..tile_h {
                                for c in 0..tile_w {
                                    let gx = tx * tile_w + c;
                                    let gy = ty * tile_h + r;
                                    if gx < width && gy < height {
                                        let src_idx = (gy * width + gx) * bytes_per_sample;
                                        let dst = (r * tile_w + c) * bytes_per_sample;
                                        tile[dst..dst + bytes_per_sample].copy_from_slice(
                                            &band[src_idx..src_idx + bytes_per_sample],
                                        );
                                    }
                                }
                            }
                            chunks.push(compress_block(tile, tile_w, tile_h, 1));
                        }
                    }
                }
            }
        } else {
            let rows_per_strip = (height / 2).max(1);
            if planar_config == 1 {
                let stride = n_bands * bytes_per_sample;
                let mut r0 = 0usize;
                while r0 < height {
                    let sr = rows_per_strip.min(height - r0);
                    let mut strip = vec![0u8; sr * width * stride];
                    for r in 0..sr {
                        for c in 0..width {
                            let src_idx = ((r0 + r) * width + c) * bytes_per_sample;
                            let dst_base = (r * width + c) * stride;
                            for (b, band) in bands_raw.iter().enumerate() {
                                let dst = dst_base + b * bytes_per_sample;
                                strip[dst..dst + bytes_per_sample]
                                    .copy_from_slice(&band[src_idx..src_idx + bytes_per_sample]);
                            }
                        }
                    }
                    chunks.push(compress_block(strip, width, sr, n_bands));
                    r0 += sr;
                }
            } else {
                for band in bands_raw {
                    let mut r0 = 0usize;
                    while r0 < height {
                        let sr = rows_per_strip.min(height - r0);
                        let start = r0 * width * bytes_per_sample;
                        let end = (r0 + sr) * width * bytes_per_sample;
                        let strip = band[start..end].to_vec();
                        chunks.push(compress_block(strip, width, sr, 1));
                        r0 += sr;
                    }
                }
            }
        }

        let sx = (extent.lon_max - extent.lon_min) / (width as f64);
        let sy = (extent.lat_max - extent.lat_min) / (height as f64);
        let scale_payload: Vec<u8> = [sx, sy, 0.0_f64]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tie_payload: Vec<u8> = [0.0_f64, 0.0, 0.0, extent.lon_min, extent.lat_max, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let is_geo = epsg == 4326 || epsg == 4269 || epsg == 4258;
        let geokeys: Vec<u16> = if is_geo {
            vec![1, 1, 0, 3, 1024, 0, 1, 2, 1025, 0, 1, 1, 2048, 0, 1, epsg]
        } else {
            vec![1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
        };
        let geokey_payload: Vec<u8> = geokeys.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bps_payload: Vec<u8> = (0..n_bands).flat_map(|_| bps.to_le_bytes()).collect();
        let sf_payload: Vec<u8> = (0..n_bands)
            .flat_map(|_| sample_format.to_le_bytes())
            .collect();
        let offset_tag = if tiled.is_some() { 324 } else { 273 };

        if bigtiff {
            let counts_payload: Vec<u8> = chunks
                .iter()
                .flat_map(|c| (c.len() as u64).to_le_bytes())
                .collect();
            let mut entries: Vec<(u16, u16, u64, Vec<u8>)> = vec![
                (256, 4, 1, (width as u32).to_le_bytes().to_vec()),
                (257, 4, 1, (height as u32).to_le_bytes().to_vec()),
                (258, 3, n_bands as u64, bps_payload),
                (259, 3, 1, compression.to_le_bytes().to_vec()),
                (277, 3, 1, (n_bands as u16).to_le_bytes().to_vec()),
                (284, 3, 1, planar_config.to_le_bytes().to_vec()),
                (317, 3, 1, predictor.to_le_bytes().to_vec()),
                (339, 3, n_bands as u64, sf_payload),
                (33550, 12, 3, scale_payload),
                (33922, 12, 6, tie_payload),
                (34735, 3, geokeys.len() as u64, geokey_payload),
            ];
            if let Some((tw, th)) = tiled {
                entries.push((322, 4, 1, (tw as u32).to_le_bytes().to_vec()));
                entries.push((323, 4, 1, (th as u32).to_le_bytes().to_vec()));
                entries.push((324, 16, chunks.len() as u64, vec![0; chunks.len() * 8]));
                entries.push((325, 16, chunks.len() as u64, counts_payload));
            } else {
                let rps = (height / 2).max(1) as u32;
                entries.push((273, 16, chunks.len() as u64, vec![0; chunks.len() * 8]));
                entries.push((278, 4, 1, rps.to_le_bytes().to_vec()));
                entries.push((279, 16, chunks.len() as u64, counts_payload));
            }
            if let Some(nd) = nodata {
                let mut s = format!("{nd}").into_bytes();
                s.push(0);
                entries.push((42113, 2, s.len() as u64, s));
            }
            build_bigtiff(true, entries, &chunks, offset_tag)
        } else {
            let counts_payload: Vec<u8> = chunks
                .iter()
                .flat_map(|c| (c.len() as u32).to_le_bytes())
                .collect();
            let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
                (256, 4, 1, (width as u32).to_le_bytes().to_vec()),
                (257, 4, 1, (height as u32).to_le_bytes().to_vec()),
                (258, 3, n_bands as u32, bps_payload),
                (259, 3, 1, compression.to_le_bytes().to_vec()),
                (277, 3, 1, (n_bands as u16).to_le_bytes().to_vec()),
                (284, 3, 1, planar_config.to_le_bytes().to_vec()),
                (317, 3, 1, predictor.to_le_bytes().to_vec()),
                (339, 3, n_bands as u32, sf_payload),
                (33550, 12, 3, scale_payload),
                (33922, 12, 6, tie_payload),
                (34735, 3, geokeys.len() as u32, geokey_payload),
            ];
            if let Some((tw, th)) = tiled {
                entries.push((322, 4, 1, (tw as u32).to_le_bytes().to_vec()));
                entries.push((323, 4, 1, (th as u32).to_le_bytes().to_vec()));
                entries.push((324, 4, chunks.len() as u32, vec![0; chunks.len() * 4]));
                entries.push((325, 4, chunks.len() as u32, counts_payload));
            } else {
                let rps = (height / 2).max(1) as u32;
                entries.push((273, 4, chunks.len() as u32, vec![0; chunks.len() * 4]));
                entries.push((278, 4, 1, rps.to_le_bytes().to_vec()));
                entries.push((279, 4, chunks.len() as u32, counts_payload));
            }
            if let Some(nd) = nodata {
                let mut s = format!("{nd}").into_bytes();
                s.push(0);
                entries.push((42113, 2, s.len() as u32, s));
            }
            build_classic_tiff(true, entries, &chunks, offset_tag)
        }
    }

    #[test]
    fn reads_multiband_chunky_and_planar_all_dtypes_compressions_predictors_and_bigtiff() {
        let w = 7usize;
        let h = 5usize;
        let n = w * h;
        let ext = GeoRasterExtent::new(400_000.0, 470_000.0, 5_600_000.0, 5_650_000.0);

        // 1. 4-band uint16 (Sentinel-2 reflectance style): chunky & planar, stripped & tiled,
        //    Uncompressed / LZW / Deflate / PackBits + Predictor=2
        let u16_bands: Vec<Vec<u16>> = (0..4)
            .map(|b| {
                (0..n)
                    .map(|i| ((b as u16) * 1500 + (i as u16) * 97 + 120) % 10_000)
                    .collect()
            })
            .collect();
        let u16_raw: Vec<Vec<u8>> = u16_bands
            .iter()
            .map(|band| band.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();

        for planar in [1u16, 2u16] {
            for (comp, pred, tiled, bigtiff) in [
                (1u16, 1u16, None, false),
                (5, 2, None, false),
                (8, 2, Some((4, 4)), false),
                (32773, 1, None, false),
                (8, 2, Some((4, 4)), true),
            ] {
                let bytes = build_multiband_test_geotiff(
                    w,
                    h,
                    &u16_raw,
                    16,
                    1,
                    planar,
                    comp,
                    pred,
                    tiled,
                    bigtiff,
                    ext,
                    32631,
                    Some(0.0),
                );
                let mb = read_geotiff_multiband_bytes(&bytes).unwrap_or_else(|e| {
                    panic!(
                        "uint16 failed (planar={planar}, comp={comp}, pred={pred}, tiled={tiled:?}, big={bigtiff}): {e}"
                    )
                });
                assert_eq!(mb.width, w);
                assert_eq!(mb.height, h);
                assert_eq!(mb.band_count, 4);
                assert_eq!(mb.bits_per_sample, 16);
                assert_eq!(mb.sample_format, 1);
                assert_eq!(mb.nodata, Some(0.0));
                assert_eq!(
                    mb.source_crs,
                    Some(InputCrs::Utm {
                        zone: 31,
                        south: false
                    })
                );
                for b in 0..4 {
                    for i in 0..n {
                        assert_eq!(
                            mb.bands[b][i], u16_bands[b][i] as f64,
                            "uint16 mismatch band={b} px={i} planar={planar} comp={comp}"
                        );
                    }
                }
            }
        }

        // 2. 4-band int16 (signed elevation / thermal anomalies) planar LZW + Predictor=2
        let i16_bands: Vec<Vec<i16>> = (0..4)
            .map(|b| {
                (0..n)
                    .map(|i| {
                        if i == 0 {
                            -9999i16
                        } else {
                            (b as i16) * 500 - 1000 + (i as i16) * 37
                        }
                    })
                    .collect()
            })
            .collect();
        let i16_raw: Vec<Vec<u8>> = i16_bands
            .iter()
            .map(|band| band.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();
        let i16_bytes = build_multiband_test_geotiff(
            w,
            h,
            &i16_raw,
            16,
            2,
            2,
            5,
            2,
            None,
            false,
            ext,
            6931,
            Some(-9999.0),
        );
        let mb_i16 = read_geotiff_multiband_bytes(&i16_bytes).unwrap();
        assert_eq!(mb_i16.source_crs, Some(InputCrs::EaseGrid2North));
        assert_eq!(mb_i16.nodata, Some(-9999.0));
        for b in 0..4 {
            for i in 0..n {
                assert_eq!(mb_i16.bands[b][i], i16_bands[b][i] as f64);
            }
        }

        // 3. 3-band uint8 planar -> works in both read_geotiff_multiband_bytes AND read_geotiff_bytes (Rgba)
        let u8_bands: Vec<Vec<u8>> = (0..3)
            .map(|b| (0..n).map(|i| ((b * 70 + i * 5) % 256) as u8).collect())
            .collect();
        let u8_bytes = build_multiband_test_geotiff(
            w,
            h,
            &u8_bands,
            8,
            1,
            2,
            8,
            2,
            None,
            false,
            GeoRasterExtent::new(-10.0, 20.0, 35.0, 60.0),
            4326,
            None,
        );
        let mb_u8 = read_geotiff_multiband_bytes(&u8_bytes).unwrap();
        assert_eq!(mb_u8.band_count, 3);
        let rgba_raster = read_geotiff_bytes(&u8_bytes, None).unwrap();
        match rgba_raster.data {
            GeoTiffData::Rgba(rgba) => {
                for i in 0..n {
                    assert_eq!(rgba[i * 4], u8_bands[0][i]);
                    assert_eq!(rgba[i * 4 + 1], u8_bands[1][i]);
                    assert_eq!(rgba[i * 4 + 2], u8_bands[2][i]);
                    assert_eq!(rgba[i * 4 + 3], 255);
                }
            }
            _ => panic!("expected Rgba from 3-band uint8 planar GeoTIFF"),
        }

        // 4. 4-band float32 Predictor=3 (chunky & planar) + 3-band float64 BigTIFF Predictor=3
        let f32_bands: Vec<Vec<f32>> = (0..4)
            .map(|b| {
                (0..n)
                    .map(|i| ((b as f32) * 0.25 + (i as f32) * 0.013).sin() * 0.8 + 0.1)
                    .collect()
            })
            .collect();
        let f32_raw: Vec<Vec<u8>> = f32_bands
            .iter()
            .map(|band| band.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();
        for planar in [1u16, 2u16] {
            let f32_bytes = build_multiband_test_geotiff(
                w,
                h,
                &f32_raw,
                32,
                3,
                planar,
                8,
                3,
                Some((4, 4)),
                false,
                ext,
                6933,
                None,
            );
            let mb_f32 = read_geotiff_multiband_bytes(&f32_bytes).unwrap();
            assert_eq!(mb_f32.source_crs, Some(InputCrs::EaseGrid2Global));
            for b in 0..4 {
                for i in 0..n {
                    assert!(
                        (mb_f32.bands[b][i] - f32_bands[b][i] as f64).abs() < 1e-6,
                        "f32 predictor=3 mismatch planar={planar}"
                    );
                }
            }
        }

        let f64_bands: Vec<Vec<f64>> = (0..3)
            .map(|b| {
                (0..n)
                    .map(|i| (b as f64) * 100.123_456_789 + (i as f64) * 0.987_654_321)
                    .collect()
            })
            .collect();
        let f64_raw: Vec<Vec<u8>> = f64_bands
            .iter()
            .map(|band| band.iter().flat_map(|v| v.to_le_bytes()).collect())
            .collect();
        let f64_bytes = build_multiband_test_geotiff(
            w,
            h,
            &f64_raw,
            64,
            3,
            2,
            5,
            3,
            Some((4, 4)),
            true,
            ext,
            6932,
            None,
        );
        let mb_f64 = read_geotiff_multiband_bytes(&f64_bytes).unwrap();
        assert_eq!(mb_f64.source_crs, Some(InputCrs::EaseGrid2South));
        assert_eq!(mb_f64.bits_per_sample, 64);
        for b in 0..3 {
            for i in 0..n {
                assert!((mb_f64.bands[b][i] - f64_bands[b][i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn rejects_truncated_or_corrupt_geotiff_without_panic() {
        let valid = encode_geotiff_f32_bytes(
            &[1.0_f32, 2.0, 3.0, 4.0],
            2,
            2,
            GeoRasterExtent::new(-10.0, 10.0, -5.0, 5.0),
            4326,
            None,
            false,
        )
        .unwrap();
        for cut in [0, 2, 4, 7, 8, 12, 24, valid.len() / 2, valid.len() - 1] {
            assert!(
                read_geotiff_bytes(&valid[..cut], None).is_err(),
                "expected Err on GeoTIFF truncated to {cut} bytes"
            );
        }
        assert!(read_geotiff_bytes(b"II\x2a\x00\xFF\xFF\xFF\xFF", None).is_err());
        assert!(read_geotiff_bytes(b"MM\x00\x2b\x00\x08\x00\x00\xFF\xFF", None).is_err());
    }
}
