use super::ifd::{
    MAX_DECODED_BYTES, TagValue, read_f32, read_f64_checked, read_i16, read_i32, read_u32, read_u64,
};
use crate::crs::InputCrs;
use crate::raster::GeoRasterExtent;
use flate2::read::{DeflateDecoder, ZlibDecoder};
use std::collections::HashMap;
use std::io::Read;

/// Pure-Rust TIFF 6.0 MSB-first LZW (`Compression = 5`) decoder.
///
/// Supports `CLEAR_CODE` (256), `EOI_CODE` (257), 9..=12-bit early-change transitions,
/// and repeated clear-table resets.
pub(super) fn lzw_decode_tiff(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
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
pub(super) fn packbits_decode(data: &[u8], max_output: usize) -> Result<Vec<u8>, String> {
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

pub(super) fn decompress_chunk(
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
pub(super) fn undo_floating_point_predictor(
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

pub(super) fn undo_horizontal_predictor(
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

pub(super) fn decode_sample_f64(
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

pub(super) struct GeoMeta {
    pub(super) extent: GeoRasterExtent,
    pub(super) affine: Option<[f64; 6]>,
    pub(super) is_rotated: bool,
    pub(super) crs: Option<String>,
    pub(super) source_crs: Option<InputCrs>,
    pub(super) is_geographic: bool,
    pub(super) nodata: Option<f64>,
    pub(super) flip_x: bool,
    pub(super) flip_y: bool,
}

pub(super) fn extract_geo_meta(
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
