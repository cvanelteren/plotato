use super::decompress::{
    GeoMeta, decode_sample_f64, decompress_chunk, extract_geo_meta, undo_floating_point_predictor,
    undo_horizontal_predictor,
};
use super::ifd::{
    GeoTiffData, GeoTiffRaster, MAX_DECODED_BYTES, MultiBandGeoTiff, TagValue, parse_ifd,
};
use std::path::Path;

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
