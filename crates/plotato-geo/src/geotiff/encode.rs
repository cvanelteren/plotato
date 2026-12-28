use crate::raster::GeoRasterExtent;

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
