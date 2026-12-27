//! Pure-Rust lightweight GeoTIFF reader (uncompressed & Deflate/zlib, stripped & tiled).
//!
//! Parses standard classic TIFF (little-endian `II` and big-endian `MM`) IFD tags,
//! decompresses Adobe Deflate (`8`) / legacy Deflate (`32946`) strips and tiles via
//! `flate2`, supports horizontal differencing predictor (`Predictor=2`), and extracts
//! GeoTIFF georeferencing metadata (`ModelPixelScaleTag` 33550, `ModelTiepointTag` 33922,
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

#[inline]
fn read_f64(raw: &[u8], off: usize, le: bool) -> f64 {
    let b: [u8; 8] = raw[off..off + 8].try_into().unwrap();
    if le {
        f64::from_le_bytes(b)
    } else {
        f64::from_be_bytes(b)
    }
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
        return Err("BigTIFF (version 43) is not supported by the lightweight reader".to_string());
    }
    if version != 42 {
        return Err(format!(
            "invalid TIFF magic version {version} (expected 42)"
        ));
    }
    let ifd_offset = read_u32(raw, 4, le)? as usize;
    if ifd_offset + 2 > raw.len() {
        return Err("TIFF IFD offset points past end of file".to_string());
    }
    let n_entries = read_u16(raw, ifd_offset, le)? as usize;
    if ifd_offset + 2 + n_entries * 12 > raw.len() {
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
            if data_off + total_bytes > raw.len() {
                return Err(format!(
                    "truncated TIFF tag {tag} payload (offset={data_off}, bytes={total_bytes}, len={})",
                    raw.len()
                ));
            }
            &raw[data_off..data_off + total_bytes]
        };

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
            12 => TagValue::Floats((0..count).map(|i| read_f64(payload, i * 8, le)).collect()),
            _ => continue,
        };
        tags.insert(tag, val);
    }

    Ok((le, tags))
}

fn decompress_chunk(data: &[u8], compression: u16) -> Result<Vec<u8>, String> {
    match compression {
        1 => Ok(data.to_vec()),
        8 | 32946 => {
            let mut out = Vec::new();
            let mut z = ZlibDecoder::new(data);
            if z.read_to_end(&mut out).is_ok() {
                return Ok(out);
            }
            out.clear();
            let mut raw_d = DeflateDecoder::new(data);
            raw_d
                .read_to_end(&mut out)
                .map_err(|e| format!("failed to deflate-decompress TIFF chunk: {e}"))?;
            Ok(out)
        }
        other => Err(format!(
            "unsupported TIFF compression {other} (supported: 1=Uncompressed, 8/32946=Deflate)"
        )),
    }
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
                        let a = if le {
                            u32::from_le_bytes(row[prev..prev + 4].try_into().unwrap())
                        } else {
                            u32::from_be_bytes(row[prev..prev + 4].try_into().unwrap())
                        };
                        let b = if le {
                            u32::from_le_bytes(row[cur..cur + 4].try_into().unwrap())
                        } else {
                            u32::from_be_bytes(row[cur..cur + 4].try_into().unwrap())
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
        (1, 32) => Ok(if le {
            u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as f64
        } else {
            u32::from_be_bytes(bytes[0..4].try_into().unwrap()) as f64
        }),
        (2, 8) => Ok((bytes[0] as i8) as f64),
        (2, 16) => Ok(read_i16(bytes, 0, le) as f64),
        (2, 32) => Ok(read_i32(bytes, 0, le) as f64),
        (3, 32) => Ok(read_f32(bytes, 0, le) as f64),
        (3, 64) => Ok(read_f64(bytes, 0, le)),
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

/// Read a classic TIFF / GeoTIFF byte slice in pure Rust.
///
/// Supports uncompressed (`1`) and Deflate (`8` / `32946`) strips and tiles, horizontal
/// differencing predictor (`2`), integer and IEEE-754 float scalar bands, and 8-bit RGB/RGBA.
/// `band` is 1-based when selecting a single band from a multi-band raster.
pub fn read_geotiff_bytes(raw: &[u8], band: Option<usize>) -> Result<GeoTiffRaster, String> {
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
    let planar_config = tags.get(&284).and_then(TagValue::first_usize).unwrap_or(1);
    let predictor = tags.get(&317).and_then(TagValue::first_usize).unwrap_or(1);
    let bps = tags.get(&258).and_then(TagValue::first_usize).unwrap_or(8);
    let sample_format = tags.get(&339).and_then(TagValue::first_usize).unwrap_or(1) as u16;

    if !matches!(bps, 8 | 16 | 32 | 64) {
        return Err(format!("unsupported TIFF BitsPerSample={bps}"));
    }
    if planar_config != 1 {
        return Err(format!(
            "unsupported TIFF PlanarConfiguration={planar_config} (only chunky=1 supported)"
        ));
    }
    if !matches!(predictor, 1 | 2) {
        return Err(format!(
            "unsupported TIFF Predictor={predictor} (supported: 1=none, 2=horizontal)"
        ));
    }
    let bytes_per_sample = bps / 8;
    let pixel_stride = samples_per_pixel * bytes_per_sample;
    let geo = extract_geo_meta(&tags, width, height)?;

    // Decode into a single flat chunky pixel buffer `height * width * pixel_stride`.
    let total_bytes = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(pixel_stride))
        .ok_or_else(|| "GeoTIFF image byte size overflow".to_string())?;
    let mut pixel_buf = vec![0u8; total_bytes];

    let is_tiled = tags.contains_key(&324) && tags.contains_key(&322) && tags.contains_key(&323);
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
        if offsets.len() < tiles_across * tiles_down {
            return Err("truncated GeoTIFF tile offset table".to_string());
        }
        for ty in 0..tiles_down {
            for tx in 0..tiles_across {
                let tidx = ty * tiles_across + tx;
                let off = offsets[tidx];
                let cnt = counts[tidx];
                if off + cnt > raw.len() {
                    return Err(format!("truncated TIFF tile {tidx}"));
                }
                let mut chunk = decompress_chunk(&raw[off..off + cnt], compression)?;
                if predictor == 2 {
                    undo_horizontal_predictor(
                        &mut chunk,
                        tile_w,
                        tile_h,
                        samples_per_pixel,
                        bps,
                        le,
                    );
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
            if off + cnt > raw.len() {
                return Err(format!("truncated TIFF strip {sidx}"));
            }
            let strip_rows = rows_per_strip.min(height - cur_row);
            let mut chunk = decompress_chunk(&raw[off..off + cnt], compression)?;
            let need_bytes = strip_rows * row_bytes;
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
            }
            let dst_start = cur_row * row_bytes;
            pixel_buf[dst_start..dst_start + need_bytes].copy_from_slice(&chunk[..need_bytes]);
            cur_row += strip_rows;
        }
    }

    let is_rgba =
        band.is_none() && matches!(samples_per_pixel, 3 | 4) && sample_format == 1 && bps == 8;

    let data = if is_rgba {
        let mut rgba = vec![255u8; width * height * 4];
        for r in 0..height {
            let dst_r = if geo.flip_y { height - 1 - r } else { r };
            for c in 0..width {
                let dst_c = if geo.flip_x { width - 1 - c } else { c };
                let s_off = (r * width + c) * samples_per_pixel;
                let d_off = (dst_r * width + dst_c) * 4;
                rgba[d_off] = pixel_buf[s_off];
                rgba[d_off + 1] = pixel_buf[s_off + 1];
                rgba[d_off + 2] = pixel_buf[s_off + 2];
                rgba[d_off + 3] = if samples_per_pixel == 4 {
                    pixel_buf[s_off + 3]
                } else {
                    255
                };
            }
        }
        GeoTiffData::Rgba(rgba)
    } else {
        let sel_band = band.unwrap_or(1);
        if sel_band == 0 || sel_band > samples_per_pixel {
            return Err(format!(
                "requested band {sel_band} out of range 1..={samples_per_pixel}"
            ));
        }
        let b_idx = sel_band - 1;
        let mut vals = vec![0.0_f64; width * height];
        for r in 0..height {
            let dst_r = if geo.flip_y { height - 1 - r } else { r };
            for c in 0..width {
                let dst_c = if geo.flip_x { width - 1 - c } else { c };
                let s_off = (r * width + c) * pixel_stride + b_idx * bytes_per_sample;
                vals[dst_r * width + dst_c] = decode_sample_f64(
                    &pixel_buf[s_off..s_off + bytes_per_sample],
                    sample_format,
                    bps,
                    le,
                )?;
            }
        }
        GeoTiffData::Scalar(vals)
    };

    Ok(GeoTiffRaster {
        width,
        height,
        bands: samples_per_pixel,
        data,
        extent: geo.extent,
        affine: geo.affine,
        is_rotated: geo.is_rotated,
        crs: geo.crs,
        source_crs: geo.source_crs,
        is_geographic: geo.is_geographic,
        nodata: geo.nodata,
        compression,
    })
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
mod tests {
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
}
