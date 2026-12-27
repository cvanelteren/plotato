#[allow(unused_imports)]
use super::reproject::*;
#[allow(unused_imports)]
use super::sample::*;
use crate::crs::{InputCrs, WGS84_A};
use crate::projections::{GeoProjection, inverse_project_lonlat_shifted};

fn synthetic_global_field(rows: usize, cols: usize, lon_0_360: bool) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    let lon0 = if lon_0_360 { 0.0 } else { -180.0 };
    for r in 0..rows {
        let lat = 90.0 - ((r as f64 + 0.5) / rows as f64) * 180.0;
        for c in 0..cols {
            let lon = lon0 + ((c as f64 + 0.5) / cols as f64) * 360.0;
            out[r * cols + c] = lat.to_radians().cos() * lon.to_radians().cos() + 0.01 * lat;
        }
    }
    out
}

#[test]
fn reproject_all_51_projections_succeed_with_valid_pixels() {
    let rows = 36;
    let cols = 72;
    let src = synthetic_global_field(rows, cols, false);
    let ext = GeoRasterExtent::global();

    for &name in GeoProjection::builtin_names() {
        let proj = GeoProjection::from_name(name, None, None)
            .unwrap_or_else(|| panic!("unknown builtin projection {name}"));
        let res = reproject_scalar_raster(
            &src,
            rows,
            cols,
            ext,
            &proj,
            48,
            24,
            None,
            None,
            RasterInterp::Bilinear,
            None,
        );
        assert_eq!(res.width, 48);
        assert_eq!(res.height, 24);
        assert_eq!(res.values.len(), 48 * 24);
        assert_eq!(res.valid_mask.len(), 48 * 24);
        let valid_count = res.valid_mask.iter().filter(|&&v| v).count();
        assert!(
            valid_count > 100,
            "projection `{name}` produced too few valid pixels: {valid_count}"
        );
        for (v, &m) in res.values.iter().zip(res.valid_mask.iter()) {
            assert_eq!(
                v.is_finite(),
                m,
                "mask/NaN mismatch for projection `{name}`"
            );
        }
    }
}

#[test]
fn outside_limb_and_boundary_corners_are_masked_transparent() {
    let rows = 36;
    let cols = 72;
    let src = vec![42.0; rows * cols];
    let ext = GeoRasterExtent::global();

    for proj in [
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 0.0,
        },
        GeoProjection::Mollweide,
        GeoProjection::Robinson,
        GeoProjection::EqualEarth,
        GeoProjection::NaturalEarth { center_lon: 0.0 },
        GeoProjection::Healpix { center_lon: 0.0 },
    ] {
        let res = reproject_scalar_raster(
            &src,
            rows,
            cols,
            ext,
            &proj,
            64,
            32,
            None,
            None,
            RasterInterp::Bilinear,
            None,
        );
        // Top-left corner (0, 0) lies strictly outside the map limb/boundary.
        assert!(
            !res.valid_mask[0] && res.values[0].is_nan(),
            "corner (0, 0) must be invalid/NaN for {proj:?}"
        );
        // Bottom-right corner also lies outside the map boundary.
        let last = res.values.len() - 1;
        assert!(
            !res.valid_mask[last] && res.values[last].is_nan(),
            "corner (w-1, h-1) must be invalid/NaN for {proj:?}"
        );
        // Center pixel must be valid and equal to 42.0.
        let mid = (res.height / 2) * res.width + (res.width / 2);
        assert!(
            res.valid_mask[mid] && (res.values[mid] - 42.0).abs() < 1e-9,
            "center pixel should be valid for {proj:?}"
        );
    }

    // Spilhaus covers the ocean-centered square cleanly without NaNs at interior points.
    let spil = reproject_scalar_raster(
        &src,
        rows,
        cols,
        ext,
        &GeoProjection::Spilhaus,
        48,
        48,
        None,
        None,
        RasterInterp::Bilinear,
        None,
    );
    let valid_spil = spil.valid_mask.iter().filter(|&&v| v).count();
    assert!(valid_spil > 48 * 48 / 2);
}

#[test]
fn bilinear_outperforms_nearest_on_smooth_field() {
    let rows = 18;
    let cols = 36;
    let src = synthetic_global_field(rows, cols, false);
    let ext = GeoRasterExtent::global();
    let proj = GeoProjection::Robinson;

    let out_w = 120;
    let out_h = 60;
    let near = reproject_scalar_raster(
        &src,
        rows,
        cols,
        ext,
        &proj,
        out_w,
        out_h,
        None,
        None,
        RasterInterp::Nearest,
        None,
    );
    let bilin = reproject_scalar_raster(
        &src,
        rows,
        cols,
        ext,
        &proj,
        out_w,
        out_h,
        None,
        None,
        RasterInterp::Bilinear,
        None,
    );

    let (x_min, x_max) = bilin.x_bounds;
    let (y_min, y_max) = bilin.y_bounds;
    let dx = (x_max - x_min) / out_w as f64;
    let dy = (y_max - y_min) / out_h as f64;

    let mut err_near = 0.0;
    let mut err_bilin = 0.0;
    let mut count = 0usize;
    for py in 4..(out_h - 4) {
        let y = y_max - (py as f64 + 0.5) * dy;
        for px in 4..(out_w - 4) {
            let idx = py * out_w + px;
            if !near.valid_mask[idx] || !bilin.valid_mask[idx] {
                continue;
            }
            let x = x_min + (px as f64 + 0.5) * dx;
            let (lon, lat) = inverse_project_lonlat_shifted(x, y, proj, 0.0).unwrap();
            let truth = lat.to_radians().cos() * lon.to_radians().cos() + 0.01 * lat;
            err_near += (near.values[idx] - truth).abs();
            err_bilin += (bilin.values[idx] - truth).abs();
            count += 1;
        }
    }
    assert!(count > 1000);
    let mae_near = err_near / count as f64;
    let mae_bilin = err_bilin / count as f64;
    assert!(
        mae_bilin < mae_near * 0.5,
        "expected bilinear MAE ({mae_bilin:.5}) < 0.5 * nearest MAE ({mae_near:.5})"
    );
}

#[test]
fn longitude_0_360_matches_minus_180_180_and_wraps_antimeridian() {
    let rows = 36;
    let cols = 72;
    let src_180 = synthetic_global_field(rows, cols, false);
    let src_360 = synthetic_global_field(rows, cols, true);
    let ext_180 = GeoRasterExtent::new(-180.0, 180.0, -90.0, 90.0);
    let ext_360 = GeoRasterExtent::new(0.0, 360.0, -90.0, 90.0);

    for proj in [
        GeoProjection::PlateCarree,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: 180.0,
            center_lat: 0.0,
        },
    ] {
        let r180 = reproject_scalar_raster(
            &src_180,
            rows,
            cols,
            ext_180,
            &proj,
            64,
            32,
            None,
            None,
            RasterInterp::Bilinear,
            None,
        );
        let r360 = reproject_scalar_raster(
            &src_360,
            rows,
            cols,
            ext_360,
            &proj,
            64,
            32,
            None,
            None,
            RasterInterp::Bilinear,
            None,
        );
        let mut compared = 0usize;
        for i in 0..r180.values.len() {
            assert_eq!(r180.valid_mask[i], r360.valid_mask[i]);
            if r180.valid_mask[i] {
                assert!(
                    (r180.values[i] - r360.values[i]).abs() < 1e-6,
                    "mismatch at idx {i} for {proj:?}: {} vs {}",
                    r180.values[i],
                    r360.values[i]
                );
                compared += 1;
            }
        }
        assert!(compared > 500);
    }
}

#[test]
fn descending_lat_rows_and_nan_nodata_masking_work_cleanly() {
    let rows = 10;
    let cols = 20;
    // Row 0 = South (-90), Row 9 = North (+90) when passed with lat_min=90, lat_max=-90
    let mut src_bottom_up = vec![0.0; rows * cols];
    for r in 0..rows {
        let lat = -90.0 + ((r as f64 + 0.5) / rows as f64) * 180.0;
        for c in 0..cols {
            src_bottom_up[r * cols + c] = lat;
        }
    }
    // Inject explicit nodata sentinel and NaN
    src_bottom_up[5 * cols + 10] = -9999.0;
    src_bottom_up[2 * cols + 4] = f64::NAN;

    let ext = GeoRasterExtent::new(-180.0, 180.0, 90.0, -90.0);
    let res = reproject_scalar_raster(
        &src_bottom_up,
        rows,
        cols,
        ext,
        &GeoProjection::PlateCarree,
        20,
        10,
        None,
        None,
        RasterInterp::Bilinear,
        Some(-9999.0),
    );

    // Output row 0 is North (+90 -> ~+81), output row 9 is South (-90 -> ~-81).
    assert!(
        res.values[0] > 70.0,
        "top row should be northern hemisphere: {}",
        res.values[0]
    );
    assert!(
        res.values[9 * 20] < -70.0,
        "bottom row should be southern hemisphere: {}",
        res.values[9 * 20]
    );
    // The nodata cell at src row 5 (out row 4, col 10) and NaN at src row 2 (out row 7, col 4) must be NaN.
    assert!(!res.valid_mask[4 * 20 + 10] && res.values[4 * 20 + 10].is_nan());
    assert!(!res.valid_mask[7 * 20 + 4] && res.values[7 * 20 + 4].is_nan());
    // Adjacent finite cells must not be contaminated by -9999.0.
    for &v in &res.values {
        if v.is_finite() {
            assert!(
                v > -100.0 && v < 100.0,
                "nodata leaked into valid value: {v}"
            );
        }
    }
}

#[test]
fn reproject_rgba_raster_masks_outside_limb_transparent() {
    let rows = 18;
    let cols = 36;
    let mut src_rgba = vec![0u8; rows * cols * 4];
    for i in 0..(rows * cols) {
        src_rgba[i * 4] = 200;
        src_rgba[i * 4 + 1] = 100;
        src_rgba[i * 4 + 2] = 50;
        src_rgba[i * 4 + 3] = 255;
    }
    let proj = GeoProjection::Orthographic {
        center_lon: 0.0,
        center_lat: 0.0,
    };
    let res = reproject_rgba_raster(
        &src_rgba,
        rows,
        cols,
        GeoRasterExtent::global(),
        &proj,
        40,
        40,
        None,
        None,
        RasterInterp::Bilinear,
    );
    // Corner (0, 0) outside orthographic disc must be transparent [0, 0, 0, 0]
    assert!(!res.valid_mask[0]);
    assert_eq!(&res.rgba[0..4], &[0, 0, 0, 0]);
    // Center pixel must match [200, 100, 50, 255]
    let mid = 20 * 40 + 20;
    assert!(res.valid_mask[mid]);
    assert_eq!(&res.rgba[mid * 4..mid * 4 + 4], &[200, 100, 50, 255]);
}

#[test]
fn npstere_boundinglat_masks_all_pixels_south_of_60n() {
    let rows = 36;
    let cols = 72;
    let src = vec![1.0; rows * cols];
    let proj = GeoProjection::NorthPolarStereo { center_lon: 0.0 };
    let res = reproject_scalar_raster_shifted(
        &src,
        rows,
        cols,
        GeoRasterExtent::global(),
        &proj,
        96,
        96,
        None,
        None,
        0.0,
        Some(60.0),
        RasterInterp::Bilinear,
        None,
    );
    let (x_min, x_max) = res.x_bounds;
    let (y_min, y_max) = res.y_bounds;
    let dx = (x_max - x_min) / res.width as f64;
    let dy = (y_max - y_min) / res.height as f64;
    let mut south_valid = 0usize;
    let mut north_valid = 0usize;
    for py in 0..res.height {
        let y = y_max - (py as f64 + 0.5) * dy;
        for px in 0..res.width {
            let x = x_min + (px as f64 + 0.5) * dx;
            let idx = py * res.width + px;
            if let Some((_lon, lat)) = inverse_project_lonlat_shifted(x, y, proj, 0.0) {
                if lat < 60.0 - 1e-4 {
                    if res.valid_mask[idx] || res.values[idx].is_finite() {
                        south_valid += 1;
                    }
                } else if res.valid_mask[idx] {
                    north_valid += 1;
                }
            }
        }
    }
    assert_eq!(south_valid, 0, "no pixels south of 60N may be valid");
    assert!(north_valid > 4000, "interior polar cap must be valid");
}

#[test]
fn utm31n_projected_raster_reprojects_accurately_onto_multiple_projections() {
    // Build a synthetic 64x64 UTM 31N raster over Western Europe (600 km x 600 km)
    // Easting [200_000, 800_000], Northing [5_100_000, 5_700_000]
    // Value = lat_deg + 0.1 * lon_deg at every pixel center so we can verify exact spatial alignment!
    let crs = InputCrs::from_epsg(32631).unwrap();
    let rows = 64usize;
    let cols = 64usize;
    let x0 = 200_000.0;
    let x1 = 800_000.0;
    let y0 = 5_100_000.0;
    let y1 = 5_700_000.0;
    let ext = GeoRasterExtent::new(x0, x1, y0, y1);
    let mut src = vec![0.0; rows * cols];
    for r in 0..rows {
        let ny = y1 - ((r as f64 + 0.5) / rows as f64) * (y1 - y0);
        for c in 0..cols {
            let ex = x0 + ((c as f64 + 0.5) / cols as f64) * (x1 - x0);
            let (lon, lat) = crs.inverse(ex, ny).unwrap();
            src[r * cols + c] = lat + 0.1 * lon;
        }
    }

    for proj in [
        GeoProjection::PlateCarree,
        GeoProjection::Robinson,
        GeoProjection::Orthographic {
            center_lon: 3.0,
            center_lat: 48.8,
        },
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
    ] {
        let (lonlim, latlim, out_w, out_h) = match proj {
            GeoProjection::PlateCarree => (Some((-4.0, 10.0)), Some((44.0, 54.0)), 160, 100),
            GeoProjection::Robinson => (None, None, 320, 160),
            _ => (None, None, 160, 160),
        };
        let res = reproject_scalar_raster_crs(
            &src,
            rows,
            cols,
            ext,
            crs,
            None,
            &proj,
            out_w,
            out_h,
            lonlim,
            latlim,
            0.0,
            None,
            RasterInterp::Bilinear,
            None,
        );
        let valid_count = res.valid_mask.iter().filter(|&&m| m).count();
        assert!(
            valid_count > 10,
            "UTM 31N raster must produce valid pixels on {proj:?}, got {valid_count}"
        );
        // Outside footprint (top-left corner far outside Europe) must be transparent/NaN
        assert!(!res.valid_mask[0] && res.values[0].is_nan());

        // Verify every valid interior pixel matches true `lat + 0.1 * lon`
        let (xb0, xb1) = res.x_bounds;
        let (yb0, yb1) = res.y_bounds;
        let dx = (xb1 - xb0) / res.width as f64;
        let dy = (yb1 - yb0) / res.height as f64;
        let mut max_err = 0.0_f64;
        for py in 1..(res.height - 1) {
            let y = yb1 - (py as f64 + 0.5) * dy;
            for px in 1..(res.width - 1) {
                let idx = py * res.width + px;
                if !res.valid_mask[idx] {
                    continue;
                }
                // Check strictly interior pixels (all 4 cardinal neighbors valid)
                if !(res.valid_mask[idx - 1]
                    && res.valid_mask[idx + 1]
                    && res.valid_mask[idx - res.width]
                    && res.valid_mask[idx + res.width])
                {
                    continue;
                }
                let x = xb0 + (px as f64 + 0.5) * dx;
                let (lon, lat) = inverse_project_lonlat_shifted(x, y, proj, 0.0).unwrap();
                let expected = lat + 0.1 * lon;
                max_err = max_err.max((res.values[idx] - expected).abs());
            }
        }
        assert!(
            max_err < 0.01,
            "UTM 31N interior alignment error too large on {proj:?}: max_err={max_err:.5}"
        );
    }
}

#[test]
fn webmercator_and_polar_stereographic_rasters_align_exactly() {
    // 1. Web Mercator EPSG:3857 tile over New York
    let crs_3857 = InputCrs::WebMercator;
    let (x_min, y_min) = crs_3857.forward(-78.0, 38.0).unwrap();
    let (x_max, y_max) = crs_3857.forward(-70.0, 44.0).unwrap();
    let rows = 32;
    let cols = 32;
    let mut src = vec![0.0; rows * cols];
    for r in 0..rows {
        let y = y_max - ((r as f64 + 0.5) / rows as f64) * (y_max - y_min);
        for c in 0..cols {
            let x = x_min + ((c as f64 + 0.5) / cols as f64) * (x_max - x_min);
            let (lon, lat) = crs_3857.inverse(x, y).unwrap();
            src[r * cols + c] = 2.0 * lat - lon;
        }
    }
    let res = reproject_scalar_raster_crs(
        &src,
        rows,
        cols,
        GeoRasterExtent::new(x_min, x_max, y_min, y_max),
        crs_3857,
        None,
        &GeoProjection::PlateCarree,
        80,
        60,
        Some((-80.0, -68.0)),
        Some((36.0, 46.0)),
        0.0,
        None,
        RasterInterp::Bilinear,
        None,
    );
    let mid_idx = 30 * 80 + 40; // ~(-74, 41)
    assert!(res.valid_mask[mid_idx]);
    assert!((res.values[mid_idx] - (2.0 * 41.0 - (-74.0))).abs() < 0.3);
    assert!(!res.valid_mask[0]); // (-80, 46) outside tile

    // 2. EPSG:3413 North Polar Stereographic over Greenland -> NorthPolarStereo
    let crs_3413 = InputCrs::EPSG_3413;
    let ext_3413 = GeoRasterExtent::new(-500_000.0, 500_000.0, -2_500_000.0, -1_500_000.0);
    let mut src_gl = vec![0.0; rows * cols];
    for r in 0..rows {
        let y = ext_3413.lat_max - ((r as f64 + 0.5) / rows as f64) * 1_000_000.0;
        for c in 0..cols {
            let x = ext_3413.lon_min + ((c as f64 + 0.5) / cols as f64) * 1_000_000.0;
            let (_lon, lat) = crs_3413.inverse(x, y).unwrap();
            src_gl[r * cols + c] = lat;
        }
    }
    let res_gl = reproject_scalar_raster_crs(
        &src_gl,
        rows,
        cols,
        ext_3413,
        crs_3413,
        None,
        &GeoProjection::NorthPolarStereo { center_lon: -45.0 },
        128,
        128,
        None,
        None,
        -45.0,
        Some(60.0),
        RasterInterp::Bilinear,
        None,
    );
    let valid_gl = res_gl.valid_mask.iter().filter(|&&m| m).count();
    assert!(
        valid_gl > 200,
        "expected >200 Greenland pixels, got {valid_gl}"
    );
    assert!(!res_gl.valid_mask[0]);
    let (xb0, xb1) = res_gl.x_bounds;
    let (yb0, yb1) = res_gl.y_bounds;
    let dx_gl = (xb1 - xb0) / 128.0;
    let dy_gl = (yb1 - yb0) / 128.0;
    let mut gl_max_err = 0.0_f64;
    for py in 1..127 {
        let y = yb1 - (py as f64 + 0.5) * dy_gl;
        for px in 1..127 {
            let idx = py * 128 + px;
            if res_gl.valid_mask[idx]
                && res_gl.valid_mask[idx - 1]
                && res_gl.valid_mask[idx + 1]
                && res_gl.valid_mask[idx - 128]
                && res_gl.valid_mask[idx + 128]
            {
                let x = xb0 + (px as f64 + 0.5) * dx_gl;
                let (_lon, lat) = inverse_project_lonlat_shifted(
                    x,
                    y,
                    GeoProjection::NorthPolarStereo { center_lon: -45.0 },
                    -45.0,
                )
                .unwrap();
                gl_max_err = gl_max_err.max((res_gl.values[idx] - lat).abs());
            }
        }
    }
    assert!(
        gl_max_err < 0.05,
        "EPSG:3413 Greenland lat alignment error {gl_max_err}"
    );

    // 3. EPSG:3031 Antarctic Polar Stereographic -> SouthPolarStereo
    let crs_3031 = InputCrs::EPSG_3031;
    let ext_3031 = GeoRasterExtent::new(-1_000_000.0, 1_000_000.0, -1_000_000.0, 1_000_000.0);
    let src_ant = vec![-85.0; rows * cols];
    let res_ant = reproject_scalar_raster_crs(
        &src_ant,
        rows,
        cols,
        ext_3031,
        crs_3031,
        None,
        &GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        64,
        64,
        None,
        None,
        0.0,
        Some(-60.0),
        RasterInterp::Bilinear,
        None,
    );
    // Center pixel is the South Pole (inside [-1e6, 1e6]^2)
    let mid_ant = 32 * 64 + 32;
    assert!(res_ant.valid_mask[mid_ant]);
    assert!((res_ant.values[mid_ant] - (-85.0)).abs() < 1e-9);
    assert!(!res_ant.valid_mask[0]);
}

#[test]
fn rotated_affine_geotiff_warps_exact_rotated_footprint() {
    // 30-degree rotated geographic raster centered around (lon=10, lat=45)
    let rows = 40usize;
    let cols = 40usize;
    let theta = 30.0_f64.to_radians();
    let px = 0.2;
    let cos_t = theta.cos();
    let sin_t = theta.sin();
    // GDAL affine: x = ox + col*(px*cos) + row*(px*sin), y = oy + col*(px*sin) - row*(px*cos)
    let affine = [
        10.0 - 20.0 * (px * cos_t + px * sin_t),
        px * cos_t,
        px * sin_t,
        45.0 - 20.0 * (px * sin_t - px * cos_t),
        px * sin_t,
        -px * cos_t,
    ];
    let mut src = vec![0.0; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let col = c as f64 + 0.5;
            let row = r as f64 + 0.5;
            let lon = affine[0] + col * affine[1] + row * affine[2];
            let lat = affine[3] + col * affine[4] + row * affine[5];
            src[r * cols + c] = lon + 2.0 * lat;
        }
    }

    let res = reproject_scalar_raster_crs(
        &src,
        rows,
        cols,
        GeoRasterExtent::global(),
        InputCrs::Geographic,
        Some(affine),
        &GeoProjection::PlateCarree,
        100,
        100,
        Some((0.0, 20.0)),
        Some((35.0, 55.0)),
        0.0,
        None,
        RasterInterp::Bilinear,
        None,
    );

    let valid_count = res.valid_mask.iter().filter(|&&m| m).count();
    // Footprint is an 8x8 deg rotated square inside a 20x20 deg box (~16% of 10000 = ~1600 pixels)
    assert!(
        (1300..=1900).contains(&valid_count),
        "expected ~1600 valid pixels inside rotated footprint, got {valid_count}"
    );
    // All 4 corners of the 20x20 deg box are strictly outside the rotated square
    assert!(!res.valid_mask[0]);
    assert!(!res.valid_mask[99]);
    assert!(!res.valid_mask[99 * 100]);
    assert!(!res.valid_mask[99 * 100 + 99]);

    // Verify strictly interior pixels match linear field `lon + 2 * lat` to machine precision!
    let (xb0, xb1) = res.x_bounds;
    let (yb0, yb1) = res.y_bounds;
    let dx = (xb1 - xb0) / 100.0;
    let dy = (yb1 - yb0) / 100.0;
    let mut interior_max_err = 0.0_f64;
    let mut interior_count = 0usize;
    for py in 1..99 {
        let lat = yb1 - (py as f64 + 0.5) * dy;
        for px_i in 1..99 {
            let idx = py * 100 + px_i;
            if res.valid_mask[idx]
                && res.valid_mask[idx - 1]
                && res.valid_mask[idx + 1]
                && res.valid_mask[idx - 100]
                && res.valid_mask[idx + 100]
            {
                let lon = xb0 + (px_i as f64 + 0.5) * dx;
                interior_max_err =
                    interior_max_err.max((res.values[idx] - (lon + 2.0 * lat)).abs());
                interior_count += 1;
            }
        }
    }
    assert!(interior_count > 1000);
    assert!(
        interior_max_err < 1e-9,
        "rotated affine interior bilinear alignment error too large: {interior_max_err:.3e}"
    );
}

#[test]
fn webmercator_dateline_raster_fills_both_sides_of_antimeridian() {
    // Exact Astra Blocker #5 repro: 20x20 EPSG:3857 over (170K, 190K, -10K, 10K)
    // projected to global PlateCarree 360x720 nearest at center_lon=0 and center_lon=180.
    let k = WGS84_A * std::f64::consts::PI / 180.0;
    let extent = GeoRasterExtent::new(170.0 * k, 190.0 * k, -10.0 * k, 10.0 * k);
    let src_scalar = vec![7.5_f64; 20 * 20];
    let mut src_rgba = vec![0u8; 20 * 20 * 4];
    for px in src_rgba.as_chunks_mut::<4>().0 {
        *px = [10, 200, 30, 255];
    }

    for center_lon in [0.0_f64, 180.0_f64] {
        let res_s = reproject_scalar_raster_crs(
            &src_scalar,
            20,
            20,
            extent,
            InputCrs::WebMercator,
            None,
            &GeoProjection::PlateCarree,
            720,
            360,
            None,
            None,
            center_lon,
            None,
            RasterInterp::Nearest,
            None,
        );
        let valid_s = res_s.valid_mask.iter().filter(|&&m| m).count();
        assert_eq!(
            valid_s, 1600,
            "WebMercator dateline scalar at center_lon={center_lon} must fill all 1600 pixels, got {valid_s}"
        );

        let res_r = reproject_rgba_raster_crs(
            &src_rgba,
            20,
            20,
            extent,
            InputCrs::WebMercator,
            None,
            &GeoProjection::PlateCarree,
            720,
            360,
            None,
            None,
            center_lon,
            None,
            RasterInterp::Nearest,
        );
        let valid_r = res_r.valid_mask.iter().filter(|&&m| m).count();
        assert_eq!(
            valid_r, 1600,
            "WebMercator dateline RGBA at center_lon={center_lon} must fill all 1600 pixels, got {valid_r}"
        );
    }
}

#[test]
fn pole_containing_epsg3413_affine_bounds_include_full_polar_cap() {
    // Exact Astra Blocker #6 repro: 20x20 EPSG:3413 with GDAL affine covering North Pole at (col 4.246, row 6.686)
    let affine = [
        -2_300_000.0,
        400_000.0,
        90_000.0,
        1_800_000.0,
        80_000.0,
        -320_000.0,
    ];
    let bounds = source_raster_wgs84_bounds(
        20,
        20,
        GeoRasterExtent::global(),
        InputCrs::EPSG_3413,
        Some(affine),
    )
    .expect("EPSG:3413 bounds");
    assert_eq!(
        bounds.lat_max, 90.0,
        "North Pole must be included in lat_max"
    );
    assert_eq!(
        bounds.lon_min, -180.0,
        "Pole-containing raster must span full longitude"
    );
    assert_eq!(
        bounds.lon_max, 180.0,
        "Pole-containing raster must span full longitude"
    );
}
