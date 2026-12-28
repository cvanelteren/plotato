use crate::crs::InputCrs;
use crate::raster::GeoRasterExtent;
use std::collections::HashMap;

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
pub(super) enum TagValue {
    Uints(Vec<u64>),
    Ints(Vec<i64>),
    Floats(Vec<f64>),
    Ascii(String),
}

impl TagValue {
    pub(super) fn as_usize_list(&self) -> Vec<usize> {
        match self {
            TagValue::Uints(v) => v.iter().map(|&x| x as usize).collect(),
            TagValue::Ints(v) => v.iter().filter(|&&x| x >= 0).map(|&x| x as usize).collect(),
            TagValue::Floats(v) => v.iter().map(|&x| x as usize).collect(),
            TagValue::Ascii(_) => Vec::new(),
        }
    }

    pub(super) fn first_usize(&self) -> Option<usize> {
        self.as_usize_list().into_iter().next()
    }

    pub(super) fn as_f64_list(&self) -> Vec<f64> {
        match self {
            TagValue::Floats(v) => v.clone(),
            TagValue::Uints(v) => v.iter().map(|&x| x as f64).collect(),
            TagValue::Ints(v) => v.iter().map(|&x| x as f64).collect(),
            TagValue::Ascii(_) => Vec::new(),
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            TagValue::Ascii(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[inline]
pub(super) fn read_u16(raw: &[u8], off: usize, le: bool) -> Result<u16, String> {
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
pub(super) fn read_u32(raw: &[u8], off: usize, le: bool) -> Result<u32, String> {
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
pub(super) fn read_i16(raw: &[u8], off: usize, le: bool) -> i16 {
    let b = [raw[off], raw[off + 1]];
    if le {
        i16::from_le_bytes(b)
    } else {
        i16::from_be_bytes(b)
    }
}

#[inline]
pub(super) fn read_i32(raw: &[u8], off: usize, le: bool) -> i32 {
    let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
    if le {
        i32::from_le_bytes(b)
    } else {
        i32::from_be_bytes(b)
    }
}

#[inline]
pub(super) fn read_f32(raw: &[u8], off: usize, le: bool) -> f32 {
    let b = [raw[off], raw[off + 1], raw[off + 2], raw[off + 3]];
    if le {
        f32::from_le_bytes(b)
    } else {
        f32::from_be_bytes(b)
    }
}

/// Maximum decoded raster allocation permitted by the pure-Rust reader (512 MiB).
pub(super) const MAX_DECODED_BYTES: usize = 512 * 1024 * 1024;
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
pub(super) fn read_u64(raw: &[u8], off: usize, le: bool) -> Result<u64, String> {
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
pub(super) fn read_f64_checked(raw: &[u8], off: usize, le: bool) -> Result<f64, String> {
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

pub(super) fn parse_ifd(raw: &[u8]) -> Result<(bool, HashMap<u16, TagValue>), String> {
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
