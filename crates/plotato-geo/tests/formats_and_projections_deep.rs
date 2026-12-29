use std::io::Write;

use plotato_geo::{
    GeoProjection, GeoTiffData, geo_tick_labels_with_options, graticule_lines_with_explicit,
    list_geopackage_layers, minor_graticule_lines_with_explicit, orthographic_clip_polygon,
    orthographic_clip_polyline, parse_shapefile_features, parse_wkb_batch_to_geojson_collection,
    parse_wkb_rings, parse_wkb_to_geojson_value, project_lonlat, read_geopackage_bytes,
    read_geotiff_bytes, read_shapefile_bytes,
};

fn build_shp(shape_type: i32, records: &[Vec<u8>]) -> Vec<u8> {
    let body_len: usize = records.iter().map(|r| 8 + r.len()).sum();
    let total_bytes = 100 + body_len;
    let mut out = vec![0u8; 100];
    // File code 9994 (BE)
    out[0..4].copy_from_slice(&9994i32.to_be_bytes());
    // File length in 16-bit words (BE)
    out[24..28].copy_from_slice(&((total_bytes / 2) as i32).to_be_bytes());
    // Version 1000 (LE)
    out[28..32].copy_from_slice(&1000i32.to_le_bytes());
    // Shape type (LE)
    out[32..36].copy_from_slice(&shape_type.to_le_bytes());
    // Bounding box (LE)
    out[36..44].copy_from_slice(&(-10.0f64).to_le_bytes());
    out[44..52].copy_from_slice(&(-10.0f64).to_le_bytes());
    out[52..60].copy_from_slice(&(10.0f64).to_le_bytes());
    out[60..68].copy_from_slice(&(10.0f64).to_le_bytes());

    for (i, rec) in records.iter().enumerate() {
        out.extend_from_slice(&((i as i32) + 1).to_be_bytes());
        out.extend_from_slice(&((rec.len() / 2) as i32).to_be_bytes());
        out.extend_from_slice(rec);
    }
    out
}

fn build_dbf(rows: &[(&str, &str, bool)]) -> Vec<u8> {
    // 3 fields: NAME (C, 8), VAL (N, 6), FLAG (L, 1) -> record len = 1 + 8 + 6 + 1 = 16
    let header_len: u16 = 32 + 3 * 32 + 1;
    let rec_len: u16 = 16;
    let mut dbf = vec![0u8; 32];
    dbf[0] = 3; // dBASE III
    dbf[4..8].copy_from_slice(&(rows.len() as u32).to_le_bytes());
    dbf[8..10].copy_from_slice(&header_len.to_le_bytes());
    dbf[10..12].copy_from_slice(&rec_len.to_le_bytes());

    for (name, ftype, flen, dec) in [
        (b"NAME\0\0\0\0\0\0\0", b'C', 8u8, 0u8),
        (b"VAL\0\0\0\0\0\0\0\0", b'N', 6u8, 1u8),
        (b"FLAG\0\0\0\0\0\0\0", b'L', 1u8, 0u8),
    ] {
        let mut fd = [0u8; 32];
        fd[0..11].copy_from_slice(name);
        fd[11] = ftype;
        fd[16] = flen;
        fd[17] = dec;
        dbf.extend_from_slice(&fd);
    }
    dbf.push(0x0D); // header terminator

    for &(name, val, flag) in rows {
        dbf.push(b' '); // active record
        let mut nbuf = [b' '; 8];
        let nb = name.as_bytes();
        nbuf[..nb.len().min(8)].copy_from_slice(&nb[..nb.len().min(8)]);
        dbf.extend_from_slice(&nbuf);
        let mut vbuf = [b' '; 6];
        let vb = val.as_bytes();
        vbuf[..vb.len().min(6)].copy_from_slice(&vb[..vb.len().min(6)]);
        dbf.extend_from_slice(&vbuf);
        dbf.push(if flag { b'T' } else { b'F' });
    }
    dbf.push(0x1A); // EOF
    dbf
}

#[test]
fn shapefile_reader_covers_point_polyline_polygon_multipoint_dbf_and_errors() {
    // 1. Point shapefile (shape type 1) with DBF + WGS84 PRJ
    let mut pt_rec = Vec::new();
    pt_rec.extend_from_slice(&1i32.to_le_bytes());
    pt_rec.extend_from_slice(&12.5f64.to_le_bytes());
    pt_rec.extend_from_slice(&45.25f64.to_le_bytes());
    let mut null_rec = Vec::new();
    null_rec.extend_from_slice(&0i32.to_le_bytes());
    let shp_pt = build_shp(1, &[pt_rec, null_rec]);
    let dbf = build_dbf(&[("Alpha", "12.5", true), ("Beta", "0.0", false)]);
    let prj = r#"GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]"#;

    let gj = read_shapefile_bytes(&shp_pt, Some(&dbf), Some(prj)).unwrap();
    assert_eq!(gj["type"], "FeatureCollection");
    assert_eq!(gj["features"].as_array().unwrap().len(), 2);
    assert_eq!(gj["features"][0]["geometry"]["type"], "Point");
    assert!(gj["features"][1]["geometry"].is_null());
    assert_eq!(gj["features"][0]["properties"]["NAME"], "Alpha");
    assert_eq!(gj["features"][0]["properties"]["FLAG"], true);

    // 2. PolyLine shapefile (shape type 3)
    let mut pl_rec = Vec::new();
    pl_rec.extend_from_slice(&3i32.to_le_bytes());
    for v in [0.0f64, 0.0, 2.0, 2.0] {
        pl_rec.extend_from_slice(&v.to_le_bytes());
    }
    pl_rec.extend_from_slice(&1i32.to_le_bytes()); // num_parts
    pl_rec.extend_from_slice(&2i32.to_le_bytes()); // num_points
    pl_rec.extend_from_slice(&0i32.to_le_bytes()); // part 0 start
    for (x, y) in [(0.0f64, 0.0f64), (2.0, 2.0)] {
        pl_rec.extend_from_slice(&x.to_le_bytes());
        pl_rec.extend_from_slice(&y.to_le_bytes());
    }
    let shp_pl = build_shp(3, &[pl_rec]);
    let gj_pl = read_shapefile_bytes(&shp_pl, None, None).unwrap();
    assert_eq!(gj_pl["features"][0]["geometry"]["type"], "LineString");

    // 3. Polygon shapefile (shape type 5) with CW exterior + CCW hole
    let mut pg_rec = Vec::new();
    pg_rec.extend_from_slice(&5i32.to_le_bytes());
    for v in [0.0f64, 0.0, 10.0, 10.0] {
        pg_rec.extend_from_slice(&v.to_le_bytes());
    }
    pg_rec.extend_from_slice(&2i32.to_le_bytes()); // 2 parts
    pg_rec.extend_from_slice(&10i32.to_le_bytes()); // 10 points
    pg_rec.extend_from_slice(&0i32.to_le_bytes());
    pg_rec.extend_from_slice(&5i32.to_le_bytes());
    // Outer ring (CW in shapefile convention)
    for (x, y) in [
        (0.0f64, 0.0f64),
        (0.0, 10.0),
        (10.0, 10.0),
        (10.0, 0.0),
        (0.0, 0.0),
    ] {
        pg_rec.extend_from_slice(&x.to_le_bytes());
        pg_rec.extend_from_slice(&y.to_le_bytes());
    }
    // Hole (CCW in shapefile convention)
    for (x, y) in [
        (2.0f64, 2.0f64),
        (8.0, 2.0),
        (8.0, 8.0),
        (2.0, 8.0),
        (2.0, 2.0),
    ] {
        pg_rec.extend_from_slice(&x.to_le_bytes());
        pg_rec.extend_from_slice(&y.to_le_bytes());
    }
    let shp_pg = build_shp(5, &[pg_rec]);
    let feats = parse_shapefile_features(&shp_pg, None, None).unwrap();
    assert_eq!(feats.len(), 1);

    // 4. MultiPoint shapefile (shape type 8)
    let mut mp_rec = Vec::new();
    mp_rec.extend_from_slice(&8i32.to_le_bytes());
    for v in [0.0f64, 0.0, 5.0, 5.0] {
        mp_rec.extend_from_slice(&v.to_le_bytes());
    }
    mp_rec.extend_from_slice(&2i32.to_le_bytes());
    for (x, y) in [(1.0f64, 2.0f64), (3.0, 4.0)] {
        mp_rec.extend_from_slice(&x.to_le_bytes());
        mp_rec.extend_from_slice(&y.to_le_bytes());
    }
    let shp_mp = build_shp(8, &[mp_rec]);
    let gj_mp = read_shapefile_bytes(&shp_mp, None, None).unwrap();
    assert_eq!(gj_mp["features"][0]["geometry"]["type"], "MultiPoint");

    // 5. Error paths: truncated header, bad magic
    assert!(read_shapefile_bytes(&[0u8; 20], None, None).is_err());
    let mut bad = shp_pt.clone();
    bad[0] = 0xFF;
    assert!(read_shapefile_bytes(&bad, None, None).is_err());
}

fn wkb_point_le(x: f64, y: f64) -> Vec<u8> {
    let mut b = vec![1u8]; // NDR
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&x.to_le_bytes());
    b.extend_from_slice(&y.to_le_bytes());
    b
}

fn wkb_linestring_be(pts: &[(f64, f64)]) -> Vec<u8> {
    let mut b = vec![0u8]; // XDR (big endian)
    b.extend_from_slice(&2u32.to_be_bytes());
    b.extend_from_slice(&(pts.len() as u32).to_be_bytes());
    for &(x, y) in pts {
        b.extend_from_slice(&x.to_be_bytes());
        b.extend_from_slice(&y.to_be_bytes());
    }
    b
}

fn wkb_polygon_ewkb_srid(ring: &[(f64, f64)]) -> Vec<u8> {
    let mut b = vec![1u8];
    // Polygon (3) | EWKB SRID flag (0x2000_0000) | Z flag (0x8000_0000)
    let wtype: u32 = 3 | 0x2000_0000 | 0x8000_0000;
    b.extend_from_slice(&wtype.to_le_bytes());
    b.extend_from_slice(&4326u32.to_le_bytes()); // SRID
    b.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
    b.extend_from_slice(&(ring.len() as u32).to_le_bytes());
    for &(x, y) in ring {
        b.extend_from_slice(&x.to_le_bytes());
        b.extend_from_slice(&y.to_le_bytes());
        b.extend_from_slice(&0.0f64.to_le_bytes()); // Z
    }
    b
}

#[test]
fn wkb_geotiff_decompression_and_geopackage_error_paths() {
    // WKB: Point LE, LineString BE, Polygon EWKB+SRID+Z, MultiPolygon, GeometryCollection, batch
    let pt = wkb_point_le(10.0, 20.0);
    let ls = wkb_linestring_be(&[(0.0, 0.0), (5.0, 5.0)]);
    let pg = wkb_polygon_ewkb_srid(&[(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0), (0.0, 0.0)]);

    let v_pt = parse_wkb_to_geojson_value(&pt).unwrap();
    assert_eq!(v_pt["type"], "Point");
    let v_ls = parse_wkb_to_geojson_value(&ls).unwrap();
    assert_eq!(v_ls["type"], "LineString");
    let v_pg = parse_wkb_to_geojson_value(&pg).unwrap();
    assert_eq!(v_pg["type"], "Polygon");

    let rings = parse_wkb_rings(&pg).unwrap();
    assert_eq!(rings.len(), 1);
    assert_eq!(rings[0].len(), 4);

    // GeometryCollection wrapping pt + ls
    let mut gc = vec![1u8];
    gc.extend_from_slice(&7u32.to_le_bytes());
    gc.extend_from_slice(&2u32.to_le_bytes());
    gc.extend_from_slice(&pt);
    gc.extend_from_slice(&ls);
    let v_gc = parse_wkb_to_geojson_value(&gc).unwrap();
    assert_eq!(v_gc["type"], "GeometryCollection");

    let batch = parse_wkb_batch_to_geojson_collection(&[&pt, &ls, &pg], None).unwrap();
    assert_eq!(batch["features"].as_array().unwrap().len(), 3);

    // WKB errors
    assert!(parse_wkb_to_geojson_value(&[]).is_err());
    assert!(parse_wkb_to_geojson_value(&[2, 1, 0, 0, 0]).is_err());

    // Synthetic PackBits-compressed TIFF (2x2 uint8 grayscale, Compression=32773, Predictor=2)
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD at offset 8
    // 10 IFD entries (10*12 + 6 = 126 bytes -> data at offset 134)
    let data_off: u32 = 8 + 2 + 10 * 12 + 4;
    // Row 0: [10, 20] -> diff [10, 10] -> PackBits repeat (-1 = 0xFF, 10)
    // Row 1: [30, 50] -> diff [30, 20] -> PackBits literal (1, 30, 20)
    let packbits_data: [u8; 5] = [0xFF, 10, 1, 30, 20];
    let entries: [(u16, u16, u32, u32); 10] = [
        (256, 4, 1, 2),                          // ImageWidth = 2
        (257, 4, 1, 2),                          // ImageLength = 2
        (258, 3, 1, 8),                          // BitsPerSample = 8
        (259, 3, 1, 32773),                      // Compression = PackBits
        (262, 3, 1, 1),                          // Photometric = MinIsBlack
        (273, 4, 1, data_off),                   // StripOffsets
        (277, 3, 1, 1),                          // SamplesPerPixel = 1
        (278, 4, 1, 2),                          // RowsPerStrip = 2
        (279, 4, 1, packbits_data.len() as u32), // StripByteCounts
        (317, 3, 1, 2),                          // Predictor = Horizontal differencing
    ];
    tiff.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, typ, cnt, val) in entries {
        tiff.extend_from_slice(&tag.to_le_bytes());
        tiff.extend_from_slice(&typ.to_le_bytes());
        tiff.extend_from_slice(&cnt.to_le_bytes());
        tiff.extend_from_slice(&val.to_le_bytes());
    }
    tiff.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
    tiff.extend_from_slice(&packbits_data);
    let gt = read_geotiff_bytes(&tiff, None).unwrap();
    assert_eq!((gt.height, gt.width), (2, 2));
    match &gt.data {
        GeoTiffData::Scalar(v) => assert_eq!(v.as_slice(), &[10.0, 20.0, 30.0, 50.0]),
        GeoTiffData::Rgba(_) => panic!("expected scalar PackBits+Predictor=2 GeoTiffData"),
    }

    // Deflate-compressed Big-Endian ("MM") TIFF with 16-bit samples
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    enc.write_all(&[0, 10, 0, 20, 0, 30, 0, 40]).unwrap();
    let deflated = enc.finish().unwrap();
    let mut tiff_be = Vec::new();
    tiff_be.extend_from_slice(b"MM");
    tiff_be.extend_from_slice(&42u16.to_be_bytes());
    tiff_be.extend_from_slice(&8u32.to_be_bytes());
    let data_off_be: u32 = 8 + 2 + 9 * 12 + 4;
    let be_entries: [(u16, u16, u32, u32); 9] = [
        (256, 4, 1, 2),
        (257, 4, 1, 2),
        (258, 3, 1, 16 << 16), // SHORT inline in BE occupies upper 16 bits
        (259, 3, 1, 8 << 16),  // Deflate
        (262, 3, 1, 1 << 16),
        (273, 4, 1, data_off_be),
        (277, 3, 1, 1 << 16),
        (278, 4, 1, 2),
        (279, 4, 1, deflated.len() as u32),
    ];
    tiff_be.extend_from_slice(&(be_entries.len() as u16).to_be_bytes());
    for (tag, typ, cnt, val) in be_entries {
        tiff_be.extend_from_slice(&tag.to_be_bytes());
        tiff_be.extend_from_slice(&typ.to_be_bytes());
        tiff_be.extend_from_slice(&cnt.to_be_bytes());
        tiff_be.extend_from_slice(&val.to_be_bytes());
    }
    tiff_be.extend_from_slice(&0u32.to_be_bytes());
    tiff_be.extend_from_slice(&deflated);
    let gt_be = read_geotiff_bytes(&tiff_be, None).unwrap();
    assert_eq!((gt_be.height, gt_be.width), (2, 2));
    match &gt_be.data {
        GeoTiffData::Scalar(v) => assert_eq!(v.as_slice(), &[10.0, 20.0, 30.0, 40.0]),
        GeoTiffData::Rgba(_) => panic!("expected scalar Big-Endian Deflate GeoTiffData"),
    }

    // GeoTIFF & GeoPackage error paths
    assert!(read_geotiff_bytes(b"not a tiff", None).is_err());
    assert!(list_geopackage_layers(b"not sqlite").is_err());
    assert!(read_geopackage_bytes(b"SQLite format 3\0short", None).is_err());
}

#[test]
fn extra_projections_graticule_tick_labels_and_orthographic_clipping() {
    let projs = [
        GeoProjection::Mollweide,
        GeoProjection::Sinusoidal,
        GeoProjection::EckertIV,
        GeoProjection::AzimuthalEquidistant {
            center_lon: 10.0,
            center_lat: 45.0,
        },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 0.0,
            center_lat: 20.0,
        },
        GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 37.5,
            std_parallels: (29.5, 45.5),
        },
        GeoProjection::Geostationary {
            center_lon: 0.0,
            satellite_height: 35_785_831.0,
        },
        GeoProjection::NearsidePerspective {
            center_lon: -20.0,
            center_lat: 30.0,
            satellite_height: 15_000_000.0,
        },
        GeoProjection::RotatedPole {
            pole_lon: -162.0,
            pole_lat: 39.25,
            central_rotated_lon: 0.0,
        },
    ];

    for p in projs {
        assert!(project_lonlat(0.0, 20.0, p).is_some() || project_lonlat(0.0, -70.0, p).is_some());
        let labels = geo_tick_labels_with_options(
            p,
            0.0,
            60.0,
            30.0,
            Some(&[-60.0, 0.0, 60.0]),
            Some(&[-30.0, 0.0, 30.0]),
            None,
            None,
            None,
            false,
            true,
        );
        let _ = labels;
        let grat = graticule_lines_with_explicit(
            p,
            0.0,
            60.0,
            30.0,
            Some(&[-60.0, 0.0, 60.0]),
            Some(&[-30.0, 0.0, 30.0]),
            None,
            None,
            None,
        );
        assert!(!grat.is_empty());
        let minor =
            minor_graticule_lines_with_explicit(p, 0.0, 30.0, 15.0, None, None, None, None, None);
        assert!(!minor.is_empty());
    }

    // Orthographic polygon & polyline clipping across visible limb
    let poly = vec![
        (-60.0, -30.0),
        (60.0, -30.0),
        (120.0, 30.0),
        (-120.0, 30.0),
        (-60.0, -30.0),
    ];
    let clipped_poly = orthographic_clip_polygon(&poly, 0.0, 0.0);
    assert!(!clipped_poly.fills.is_empty());
    let line = vec![(-120.0, 0.0), (-30.0, 0.0), (30.0, 0.0), (120.0, 0.0)];
    let clipped_line = orthographic_clip_polyline(&line, 0.0, 0.0);
    assert!(!clipped_line.is_empty());
}
