#[allow(unused_imports)]
use super::decompress::*;
#[allow(unused_imports)]
use super::ifd::*;
use super::*;
use crate::crs::InputCrs;
use crate::raster::GeoRasterExtent;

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
            raw_block =
                apply_horiz_predictor_encode(&raw_block, row_px, nrows, spp, bps as usize, true);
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
