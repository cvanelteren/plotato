//! Pure-Rust publication-grade lossless TIFF encoder for scientific figures.
//!
//! Writes classic little-endian TIFF (`II`, version 42) with exact journal-submission
//! metadata tags (`XResolution`, `YResolution`, `ResolutionUnit=2` inches, `Software="Plotato"`,
//! `ExtraSamples=2` for RGBA, `Predictor=2` horizontal differencing for compressed strips) and
//! supports uncompressed (`None`), zlib Adobe Deflate (`8`), and pure-Rust MSB-first LZW (`5`).

use flate2::{Compression, write::ZlibEncoder};
use std::io::Write;

/// Lossless compression scheme for publication TIFF export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TiffCompression {
    /// Uncompressed TIFF (`Compression = 1`).
    None,
    /// Adobe Deflate / zlib (`Compression = 8`) with horizontal differencing (`Predictor = 2`).
    #[default]
    Deflate,
    /// TIFF 6.0 MSB-first LZW (`Compression = 5`) with horizontal differencing (`Predictor = 2`).
    Lzw,
}

/// Options controlling publication TIFF encoding.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TiffEncodeOptions {
    /// Output resolution in dots per inch (written as exact `RATIONAL` X/Y resolution tags).
    pub dpi: f64,
    /// Lossless compression method.
    pub compression: TiffCompression,
    /// When `true` in [`encode_rgba_tiff_bytes`], preserve the 4th alpha channel with
    /// `ExtraSamples = 2` (unassociated alpha); when `false`, strip alpha to 3-channel RGB.
    pub include_alpha: bool,
}

impl Default for TiffEncodeOptions {
    fn default() -> Self {
        Self {
            dpi: 300.0,
            compression: TiffCompression::Deflate,
            include_alpha: true,
        }
    }
}

/// Convert a positive finite DPI value into an exact TIFF `RATIONAL` `(numerator, denominator)`.
fn dpi_to_rational(dpi: f64) -> Result<(u32, u32), String> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(format!("TIFF DPI must be finite and positive, got {dpi}"));
    }
    let rounded = dpi.round();
    if (dpi - rounded).abs() < 1e-9 && rounded >= 1.0 && rounded <= (u32::MAX as f64) {
        return Ok((rounded as u32, 1));
    }
    const SCALE: f64 = 10_000.0;
    let scaled = (dpi * SCALE).round();
    if scaled >= 1.0 && scaled <= (u32::MAX as f64) {
        let mut a = scaled as u32;
        let mut b = SCALE as u32;
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        return Ok(((scaled as u32) / a, (SCALE as u32) / a));
    }
    if rounded >= 1.0 && rounded <= (u32::MAX as f64) {
        Ok((rounded as u32, 1))
    } else {
        Err(format!("TIFF DPI out of RATIONAL u32 range: {dpi}"))
    }
}

/// Apply TIFF `Predictor = 2` horizontal differencing in-place for 8-bit chunky rows.
fn apply_horizontal_predictor_u8(buf: &mut [u8], width: usize, nrows: usize, samples: usize) {
    let row_bytes = width * samples;
    for r in 0..nrows {
        let base = r * row_bytes;
        let row = &mut buf[base..base + row_bytes];
        for i in (samples..row_bytes).rev() {
            row[i] = row[i].wrapping_sub(row[i - samples]);
        }
    }
}

/// Pure-Rust TIFF 6.0 MSB-first LZW encoder (clear code 256, EOI 257, 9..=12-bit early change).
pub(crate) fn lzw_encode_tiff(input: &[u8]) -> Vec<u8> {
    const CLEAR_CODE: u16 = 256;
    const EOI_CODE: u16 = 257;
    const TABLE_SIZE: usize = 8192;
    const TABLE_MASK: usize = TABLE_SIZE - 1;
    const MAX_CODE: u16 = 4094;

    let mut out = Vec::with_capacity(input.len() / 2 + 16);
    let mut bit_buf: u32 = 0;
    let mut bit_count: u8 = 0;

    let emit = |code: u16, bits: u8, bit_buf: &mut u32, bit_count: &mut u8, out: &mut Vec<u8>| {
        *bit_buf = (*bit_buf << bits) | u32::from(code);
        *bit_count += bits;
        while *bit_count >= 8 {
            *bit_count -= 8;
            out.push(((*bit_buf >> *bit_count) & 0xFF) as u8);
        }
    };

    if input.is_empty() {
        emit(CLEAR_CODE, 9, &mut bit_buf, &mut bit_count, &mut out);
        emit(EOI_CODE, 9, &mut bit_buf, &mut bit_count, &mut out);
        if bit_count > 0 {
            out.push(((bit_buf << (8 - bit_count)) & 0xFF) as u8);
        }
        return out;
    }

    // Generation-stamped open-addressing hash table for O(1) dictionary clears.
    let mut keys = vec![0u32; TABLE_SIZE];
    let mut codes = vec![0u16; TABLE_SIZE];
    let mut gens = vec![0u32; TABLE_SIZE];
    let mut cur_gen: u32 = 1;

    let mut next_code: u16 = 258;
    let mut code_bits: u8 = 9;

    emit(
        CLEAR_CODE,
        code_bits,
        &mut bit_buf,
        &mut bit_count,
        &mut out,
    );

    let mut prefix = u16::from(input[0]);
    for &byte in &input[1..] {
        let key = (u32::from(prefix) << 8) | u32::from(byte);
        let mut slot =
            (((prefix as usize) << 5) ^ (byte as usize) ^ ((prefix as usize) >> 3)) & TABLE_MASK;
        let mut found: Option<u16> = None;
        loop {
            if gens[slot] != cur_gen {
                break;
            }
            if keys[slot] == key {
                found = Some(codes[slot]);
                break;
            }
            slot = (slot + 1) & TABLE_MASK;
        }

        if let Some(hit) = found {
            prefix = hit;
        } else {
            emit(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);

            keys[slot] = key;
            codes[slot] = next_code;
            gens[slot] = cur_gen;
            next_code += 1;

            if next_code == 512 {
                code_bits = 10;
            } else if next_code == 1024 {
                code_bits = 11;
            } else if next_code == 2048 {
                code_bits = 12;
            } else if next_code == MAX_CODE {
                emit(
                    CLEAR_CODE,
                    code_bits,
                    &mut bit_buf,
                    &mut bit_count,
                    &mut out,
                );
                cur_gen = cur_gen.wrapping_add(1);
                if cur_gen == 0 {
                    gens.fill(0);
                    cur_gen = 1;
                }
                next_code = 258;
                code_bits = 9;
            }

            prefix = u16::from(byte);
        }
    }

    emit(prefix, code_bits, &mut bit_buf, &mut bit_count, &mut out);
    emit(EOI_CODE, code_bits, &mut bit_buf, &mut bit_count, &mut out);
    if bit_count > 0 {
        out.push(((bit_buf << (8 - bit_count)) & 0xFF) as u8);
    }
    out
}

fn encode_chunky_u8_tiff(
    pixels: &[u8],
    width: usize,
    height: usize,
    samples: usize,
    dpi: f64,
    compression: TiffCompression,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err(format!("invalid TIFF dimensions {width}x{height}"));
    }
    if !matches!(samples, 3 | 4) {
        return Err(format!("unsupported TIFF SamplesPerPixel={samples}"));
    }
    let expected_len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(samples))
        .ok_or_else(|| "TIFF pixel buffer size overflow".to_string())?;
    if pixels.len() != expected_len {
        return Err(format!(
            "TIFF pixel buffer length mismatch: got {}, expected {} ({width}x{height}x{samples})",
            pixels.len(),
            expected_len
        ));
    }
    let width_u32 = u32::try_from(width).map_err(|_| "TIFF width exceeds u32::MAX".to_string())?;
    let height_u32 =
        u32::try_from(height).map_err(|_| "TIFF height exceeds u32::MAX".to_string())?;
    let (dpi_num, dpi_den) = dpi_to_rational(dpi)?;

    let row_bytes = width * samples;
    let rows_per_strip = ((65_536 / row_bytes.max(1)).max(1)).min(height);
    let n_strips = height.div_ceil(rows_per_strip);

    let use_predictor = matches!(compression, TiffCompression::Deflate | TiffCompression::Lzw);
    let mut compressed_strips: Vec<Vec<u8>> = Vec::with_capacity(n_strips);

    for strip_idx in 0..n_strips {
        let start_row = strip_idx * rows_per_strip;
        let strip_rows = rows_per_strip.min(height - start_row);
        let raw_start = start_row * row_bytes;
        let raw_end = raw_start + strip_rows * row_bytes;
        let mut strip_buf = pixels[raw_start..raw_end].to_vec();
        if use_predictor {
            apply_horizontal_predictor_u8(&mut strip_buf, width, strip_rows, samples);
        }
        let encoded = match compression {
            TiffCompression::None => strip_buf,
            TiffCompression::Deflate => {
                let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
                enc.write_all(&strip_buf)
                    .map_err(|e| format!("TIFF deflate write failed: {e}"))?;
                enc.finish()
                    .map_err(|e| format!("TIFF deflate finish failed: {e}"))?
            }
            TiffCompression::Lzw => lzw_encode_tiff(&strip_buf),
        };
        compressed_strips.push(encoded);
    }

    let compression_tag: u16 = match compression {
        TiffCompression::None => 1,
        TiffCompression::Lzw => 5,
        TiffCompression::Deflate => 8,
    };

    let bps_payload: Vec<u8> = (0..samples).flat_map(|_| 8u16.to_le_bytes()).collect();
    let strip_offsets_placeholder = vec![0u8; n_strips * 4];
    let strip_counts_payload: Vec<u8> = compressed_strips
        .iter()
        .map(|s| {
            u32::try_from(s.len())
                .map(|n| n.to_le_bytes())
                .map_err(|_| "TIFF strip exceeds classic 4 GiB offset limit".to_string())
        })
        .collect::<Result<Vec<[u8; 4]>, _>>()?
        .into_iter()
        .flatten()
        .collect();
    let res_payload: Vec<u8> = [dpi_num.to_le_bytes(), dpi_den.to_le_bytes()]
        .into_iter()
        .flatten()
        .collect();
    let software_payload = b"Plotato\0".to_vec();

    // Classic TIFF IFD entries (must be sorted in ascending tag order per TIFF 6.0 spec).
    let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
        (256, 4, 1, width_u32.to_le_bytes().to_vec()), // ImageWidth
        (257, 4, 1, height_u32.to_le_bytes().to_vec()), // ImageLength
        (258, 3, samples as u32, bps_payload),         // BitsPerSample
        (259, 3, 1, compression_tag.to_le_bytes().to_vec()), // Compression
        (262, 3, 1, 2u16.to_le_bytes().to_vec()),      // PhotometricInterpretation = RGB
        (273, 4, n_strips as u32, strip_offsets_placeholder), // StripOffsets (patched below)
        (277, 3, 1, (samples as u16).to_le_bytes().to_vec()), // SamplesPerPixel
        (278, 4, 1, (rows_per_strip as u32).to_le_bytes().to_vec()), // RowsPerStrip
        (279, 4, n_strips as u32, strip_counts_payload), // StripByteCounts
        (282, 5, 1, res_payload.clone()),              // XResolution (RATIONAL)
        (283, 5, 1, res_payload),                      // YResolution (RATIONAL)
        (284, 3, 1, 1u16.to_le_bytes().to_vec()),      // PlanarConfiguration = Chunky
        (296, 3, 1, 2u16.to_le_bytes().to_vec()),      // ResolutionUnit = Inch
        (305, 2, software_payload.len() as u32, software_payload), // Software = "Plotato"
    ];
    if use_predictor {
        entries.push((317, 3, 1, 2u16.to_le_bytes().to_vec())); // Predictor = 2 (Horizontal)
    }
    if samples == 4 {
        entries.push((338, 3, 1, 2u16.to_le_bytes().to_vec())); // ExtraSamples = 2 (Unassociated alpha)
    }
    entries.sort_by_key(|e| e.0);

    let ifd_offset = 8usize;
    let ifd_size = 2 + entries.len() * 12 + 4;
    let extra_base = ifd_offset + ifd_size;

    let mut extra_buf = Vec::new();
    let mut out = Vec::new();
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&(ifd_offset as u32).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());

    let mut strip_offsets_file_pos = 0usize;
    for (tag, ttype, count, payload) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ttype.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        if payload.len() <= 4 {
            if tag == 273 {
                strip_offsets_file_pos = out.len();
            }
            let mut inline = [0u8; 4];
            inline[..payload.len()].copy_from_slice(&payload);
            out.extend_from_slice(&inline);
        } else {
            // Word-align out-of-line tag payloads per TIFF 6.0 recommendation
            if !extra_buf.len().is_multiple_of(2) {
                extra_buf.push(0);
            }
            let file_off = extra_base + extra_buf.len();
            let file_off_u32 = u32::try_from(file_off)
                .map_err(|_| "TIFF metadata offset exceeds classic 4 GiB limit".to_string())?;
            if tag == 273 {
                strip_offsets_file_pos = file_off;
            }
            out.extend_from_slice(&file_off_u32.to_le_bytes());
            extra_buf.extend_from_slice(&payload);
        }
    }
    out.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    out.extend_from_slice(&extra_buf);

    for (idx, strip) in compressed_strips.iter().enumerate() {
        let off_u32 = u32::try_from(out.len())
            .map_err(|_| "TIFF file exceeds classic 4 GiB limit".to_string())?;
        let patch_pos = strip_offsets_file_pos + idx * 4;
        out[patch_pos..patch_pos + 4].copy_from_slice(&off_u32.to_le_bytes());
        out.extend_from_slice(strip);
    }

    Ok(out)
}

/// Encode straight 8-bit RGBA pixels (`width * height * 4` bytes) into a publication TIFF.
///
/// When `opts.include_alpha` is `false`, the alpha channel is dropped and a 3-channel RGB
/// TIFF is emitted (without `ExtraSamples`).
pub fn encode_rgba_tiff_bytes(
    rgba: &[u8],
    width: usize,
    height: usize,
    opts: TiffEncodeOptions,
) -> Result<Vec<u8>, String> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| "RGBA TIFF pixel buffer size overflow".to_string())?;
    if rgba.len() != expected {
        return Err(format!(
            "RGBA pixel buffer length mismatch: got {}, expected {} ({width}x{height}x4)",
            rgba.len(),
            expected
        ));
    }
    if opts.include_alpha {
        encode_chunky_u8_tiff(rgba, width, height, 4, opts.dpi, opts.compression)
    } else {
        let mut rgb = Vec::with_capacity(width * height * 3);
        for i in 0..(width * height) {
            let off = i * 4;
            rgb.extend_from_slice(&rgba[off..off + 3]);
        }
        encode_chunky_u8_tiff(&rgb, width, height, 3, opts.dpi, opts.compression)
    }
}

/// Encode 8-bit RGB pixels (`width * height * 3` bytes) into a publication TIFF.
pub fn encode_rgb_tiff_bytes(
    rgb: &[u8],
    width: usize,
    height: usize,
    opts: TiffEncodeOptions,
) -> Result<Vec<u8>, String> {
    encode_chunky_u8_tiff(rgb, width, height, 3, opts.dpi, opts.compression)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geotiff::{GeoTiffData, read_geotiff_bytes};

    fn synthetic_rgba(w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 7 + y * 3) & 0xFF) as u8;
                let g = (((x * 5) ^ (y * 11)) & 0xFF) as u8;
                let b = ((x.wrapping_mul(13).wrapping_add(y * 17)) & 0xFF) as u8;
                let a = if (x + y) % 5 == 0 { 180 } else { 255 };
                out.extend_from_slice(&[r, g, b, a]);
            }
        }
        out
    }

    #[test]
    fn roundtrips_publication_tiff_none_deflate_lzw_rgb_and_rgba() {
        // Choose dimensions large enough to exercise multi-strip AND LZW bit-width transitions (9->12 bits + clear reset).
        let w = 137usize;
        let h = 191usize;
        let rgba = synthetic_rgba(w, h);
        let mut rgb = Vec::with_capacity(w * h * 3);
        for i in 0..(w * h) {
            rgb.extend_from_slice(&rgba[i * 4..i * 4 + 3]);
        }

        for compression in [
            TiffCompression::None,
            TiffCompression::Deflate,
            TiffCompression::Lzw,
        ] {
            for dpi in [300.0, 600.0] {
                let opts_rgba = TiffEncodeOptions {
                    dpi,
                    compression,
                    include_alpha: true,
                };
                let tiff_rgba = encode_rgba_tiff_bytes(&rgba, w, h, opts_rgba).unwrap();
                let decoded = read_geotiff_bytes(&tiff_rgba, None).unwrap();
                assert_eq!(decoded.width, w);
                assert_eq!(decoded.height, h);
                assert_eq!(decoded.bands, 4);
                match decoded.data {
                    GeoTiffData::Rgba(px) => assert_eq!(px, rgba),
                    _ => panic!("expected RGBA data"),
                }

                let opts_rgb = TiffEncodeOptions {
                    dpi,
                    compression,
                    include_alpha: false,
                };
                let tiff_rgb_from_rgba = encode_rgba_tiff_bytes(&rgba, w, h, opts_rgb).unwrap();
                let tiff_rgb = encode_rgb_tiff_bytes(&rgb, w, h, opts_rgb).unwrap();
                assert_eq!(tiff_rgb_from_rgba, tiff_rgb);
                let decoded_rgb = read_geotiff_bytes(&tiff_rgb, None).unwrap();
                assert_eq!(decoded_rgb.width, w);
                assert_eq!(decoded_rgb.height, h);
                assert_eq!(decoded_rgb.bands, 3);
                match decoded_rgb.data {
                    GeoTiffData::Rgba(px) => {
                        for i in 0..(w * h) {
                            let off4 = i * 4;
                            let off3 = i * 3;
                            assert_eq!(&px[off4..off4 + 3], &rgb[off3..off3 + 3]);
                            assert_eq!(px[off4 + 3], 255);
                        }
                    }
                    _ => panic!("expected RGB/RGBA data"),
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_dimensions_and_dpi() {
        let opts = TiffEncodeOptions::default();
        assert!(encode_rgb_tiff_bytes(&[], 0, 10, opts).is_err());
        assert!(encode_rgba_tiff_bytes(&[0; 8], 2, 2, opts).is_err());
        assert!(
            encode_rgb_tiff_bytes(
                &[0; 12],
                2,
                2,
                TiffEncodeOptions {
                    dpi: -300.0,
                    ..opts
                }
            )
            .is_err()
        );
        assert!(
            encode_rgb_tiff_bytes(
                &[0; 12],
                2,
                2,
                TiffEncodeOptions {
                    dpi: f64::NAN,
                    ..opts
                }
            )
            .is_err()
        );
    }
}
