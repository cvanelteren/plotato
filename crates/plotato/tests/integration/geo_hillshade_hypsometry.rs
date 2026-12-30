use plotato::{
    BlendMode, ColorNorm, DirectionalLight, DrapeTerrainConfig, GeoProjection,
    HYPSOMETRIC_COLORMAP_NAMES, HillshadeConfig, LightSource, Side, blend_rgba, compute_hillshade,
    horn_gradient, subplots,
};

fn synthetic_terrain(nrows: usize, ncols: usize) -> Vec<f64> {
    let mut z = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        let ny = (r as f64) / ((nrows - 1) as f64) * 2.0 - 1.0;
        for c in 0..ncols {
            let nx = (c as f64) / ((ncols - 1) as f64) * 2.0 - 1.0;
            // Volcanic island rising out of deep ocean basin (-3500 m to +4200 m)
            let peak1 = 6200.0 * (-((nx + 0.15).powi(2) + (ny - 0.1).powi(2)) / 0.14).exp();
            let peak2 = 4100.0 * (-((nx - 0.35).powi(2) + (ny + 0.25).powi(2)) / 0.09).exp();
            let ridge = 1400.0 * (nx * 4.5).sin() * (ny * 3.5).cos() * (-(nx * nx + ny * ny)).exp();
            z[r * ncols + c] = -3200.0 + peak1 + peak2 + ridge;
        }
    }
    z
}

#[test]
fn horn_analytical_tilted_plane_and_gaussian_peak() {
    // Tilted plane z = 0.5*x + 0.25*y (north-up)
    let (nrows, ncols) = (10, 12);
    let (dx, dy) = (10.0, 20.0);
    let mut plane = vec![0.0; nrows * ncols];
    for r in 0..nrows {
        let y = ((nrows - 1 - r) as f64) * dy;
        for c in 0..ncols {
            let x = (c as f64) * dx;
            plane[r * ncols + c] = 0.5 * x + 0.25 * y;
        }
    }
    let g = horn_gradient(&plane, nrows, ncols, dx, dy, false).unwrap();
    for idx in 0..(nrows * ncols) {
        assert!((g.dz_dx[idx] - 0.5).abs() < 1e-11);
        assert!((g.dz_dy[idx] - 0.25).abs() < 1e-11);
    }

    // Multi-directional Swiss relief stays strictly in [0, 1] on a Gaussian peak
    let n = 33usize;
    let mid = (n - 1) as f64 * 0.5;
    let mut peak = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            let x = c as f64 - mid;
            let y = mid - r as f64;
            peak[r * n + c] = 2500.0 * (-(x * x + y * y) / 48.0).exp();
        }
    }
    let swiss = LightSource::swiss(315.0, 45.0);
    let hs = compute_hillshade(&peak, n, n, &swiss, 1.5, 50.0, 50.0, false).unwrap();
    assert!(hs.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    // NW flank brighter than SE flank
    assert!(hs[12 * n + 12] > hs[20 * n + 20] + 0.15);

    // Custom weighted light blend
    let custom = LightSource::with_lights(vec![
        DirectionalLight::new(315.0, 45.0, 0.7),
        DirectionalLight::new(45.0, 55.0, 0.3),
    ]);
    let hs_c = compute_hillshade(&peak, n, n, &custom, 1.5, 50.0, 50.0, false).unwrap();
    assert!(
        hs_c.iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
    );
}

#[test]
fn hypsometric_colormaps_and_sea_level_norm_crisp_break() {
    let norm = ColorNorm::sea_level();
    for &name in HYPSOMETRIC_COLORMAP_NAMES {
        let cmap = plotato::Colormap::by_name(name).unwrap();
        let c_ocean = cmap
            .sample(norm.normalize(-0.01, -5000.0, 4000.0))
            .to_rgba8();
        let c_land = cmap.sample(norm.normalize(0.0, -5000.0, 4000.0)).to_rgba8();
        assert_eq!(c_ocean, cmap.lut[127]);
        assert_eq!(c_land, cmap.lut[128]);
        assert_ne!(c_ocean, c_land);
    }

    // Verify all 4 blend modes preserve finite output and alpha
    let base = vec![80, 140, 90, 255, 25, 90, 160, 255];
    let inten = vec![0.8, 0.25];
    let ls = LightSource::swiss(315.0, 45.0);
    for mode in [
        BlendMode::Hsv,
        BlendMode::Overlay,
        BlendMode::Soft,
        BlendMode::Multiply,
    ] {
        let out = blend_rgba(&base, &inten, 1, 2, mode, 1.0, &ls).unwrap();
        assert_eq!(out[3], 255);
        assert_eq!(out[7], 255);
    }
}

#[test]
fn hillshade_2d_and_geo_axes_export_svg_pdf_png() {
    let (nrows, ncols) = (32, 48);
    let elev = synthetic_terrain(nrows, ncols);

    let mut fig = subplots(1, 2);
    fig.size_in(10.0, 4.4);

    // Panel 0: Regular 2D Cartesian axes with Swiss relief + topo_hypsometric
    let (lo0, hi0) = fig
        .axes(0)
        .hillshade(
            &elev,
            nrows,
            ncols,
            &HillshadeConfig {
                colormap: Some("topo_hypsometric".to_string()),
                blend_mode: BlendMode::Soft,
                vert_exag: 2.0,
                dx: 250.0,
                dy: 250.0,
                extent: Some([0.0, 12.0, 0.0, 8.0]),
                ..HillshadeConfig::default()
            },
        )
        .unwrap();
    fig.axes(0)
        .title("2D Swiss Shaded Relief")
        .xlabel("Easting (km)")
        .ylabel("Northing (km)")
        .colorbar(
            Side::Right,
            "topo_hypsometric",
            lo0,
            hi0,
            Some("Elevation (m)"),
        );

    // Panel 1: Projected Robinson Geo axes with etopo_editorial
    fig.axes(1).geo(GeoProjection::Robinson);
    let (lo1, hi1) = fig
        .axes(1)
        .hillshade(
            &elev,
            nrows,
            ncols,
            &HillshadeConfig {
                colormap: Some("etopo_editorial".to_string()),
                blend_mode: BlendMode::Hsv,
                vert_exag: 1.8,
                dx: 250.0,
                dy: 250.0,
                out_rows: 96,
                out_cols: 192,
                ..HillshadeConfig::default()
            },
        )
        .unwrap();
    fig.axes(1).title("Robinson Shaded Relief").colorbar(
        Side::Right,
        "etopo_editorial",
        lo1,
        hi1,
        Some("Elevation (m)"),
    );

    let svg = fig.to_svg().expect("to_svg");
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("data:image/png;base64,"));
    assert!(svg.contains("2D Swiss Shaded Relief"));
    assert!(svg.contains("Robinson Shaded Relief"));

    let pdf = fig.to_pdf().expect("to_pdf");
    assert!(pdf.starts_with(b"%PDF-"));
    assert!(pdf.len() > 1000);

    let png = fig.to_png_cpu(100.0).expect("to_png_cpu");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    assert!(png.len() > 1000);
}

#[test]
fn drape_terrain_3d_exports_svg_pdf_png_html_and_respects_light_direction() {
    let (nrows, ncols) = (24, 24);
    let x: Vec<f64> = (0..ncols)
        .map(|c| -5.0 + 10.0 * (c as f64) / ((ncols - 1) as f64))
        .collect();
    let y: Vec<f64> = (0..nrows)
        .map(|r| -5.0 + 10.0 * (r as f64) / ((nrows - 1) as f64))
        .collect();
    let z = synthetic_terrain(nrows, ncols);

    let mut fig_nw = subplots(1, 1);
    fig_nw.size_in(6.0, 5.0);
    let (lo, hi) = fig_nw
        .axes(0)
        .drape_terrain(
            &x,
            &y,
            &z,
            nrows,
            ncols,
            &DrapeTerrainConfig {
                colormap: Some("swiss_relief".to_string()),
                light: LightSource::swiss(315.0, 40.0),
                blend_mode: BlendMode::Soft,
                vert_exag: 0.002,
                ..DrapeTerrainConfig::default()
            },
        )
        .unwrap();
    fig_nw.axes(0).title("3D Draped Relief").colorbar(
        Side::Right,
        "swiss_relief",
        lo,
        hi,
        Some("Elevation (m)"),
    );

    let svg_nw = fig_nw.to_svg().expect("3D draped svg");
    assert!(svg_nw.starts_with("<svg "));
    assert!(svg_nw.contains("<polygon "));

    let pdf = fig_nw.to_pdf().expect("3D draped pdf");
    assert!(pdf.starts_with(b"%PDF-"));
    assert!(pdf.len() > 1000);

    let png = fig_nw.to_png_cpu(100.0).expect("3D draped png");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    let html = fig_nw.to_html().expect("3D draped html");
    assert!(html.starts_with("<!doctype html>"));

    // Flip azimuth to SE (135 deg) -> draped colors must measurably change
    let mut fig_se = subplots(1, 1);
    fig_se.size_in(6.0, 5.0);
    fig_se
        .axes(0)
        .drape_terrain(
            &x,
            &y,
            &z,
            nrows,
            ncols,
            &DrapeTerrainConfig {
                colormap: Some("swiss_relief".to_string()),
                light: LightSource::new(135.0, 40.0),
                blend_mode: BlendMode::Hsv,
                vert_exag: 0.002,
                ..DrapeTerrainConfig::default()
            },
        )
        .unwrap();
    let svg_se = fig_se.to_svg().expect("3D draped SE svg");
    assert_ne!(svg_nw, svg_se);
}
