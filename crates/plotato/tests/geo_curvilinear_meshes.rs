use plotato::{
    GeoMeshConfig, GeoProjection, GeoRasterConfig, GeoRasterExtent, HealpixConfig, HealpixOrder,
    RasterInterp, Side, h3_hex_ring, nside_to_npix, pix2ang_ring, ring2nest, subplots,
};

fn build_rotated_pole_grid(nrows: usize, ncols: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Rotated-pole CORDEX-like grid over Europe & North Atlantic (pole at lon=-162, lat=39.25)
    let pole_lon = -162.0_f64.to_radians();
    let pole_lat = 39.25_f64.to_radians();
    let (sin_p, cos_p) = pole_lat.sin_cos();

    let nr1 = nrows + 1;
    let nc1 = ncols + 1;
    let mut lon2d = Vec::with_capacity(nr1 * nc1);
    let mut lat2d = Vec::with_capacity(nr1 * nc1);

    for r in 0..nr1 {
        let rlat = (-22.0 + 44.0 * (r as f64) / (nrows as f64)).to_radians();
        let (s_rlat, c_rlat) = rlat.sin_cos();
        for c in 0..nc1 {
            let rlon = (-28.0 + 56.0 * (c as f64) / (ncols as f64)).to_radians();
            let (s_rlon, c_rlon) = rlon.sin_cos();
            let xr = c_rlat * c_rlon;
            let yr = c_rlat * s_rlon;
            let zr = s_rlat;
            let xg = sin_p * xr + cos_p * zr;
            let yg = yr;
            let zg = -cos_p * xr + sin_p * zr;
            let lat = zg.atan2(xg.hypot(yg)).to_degrees();
            let lon = (yg.atan2(xg) + pole_lon).to_degrees();
            let lon_norm = (lon + 180.0).rem_euclid(360.0) - 180.0;
            lon2d.push(lon_norm);
            lat2d.push(lat);
        }
    }

    let mut values = Vec::with_capacity(nrows * ncols);
    for r in 0..nrows {
        for c in 0..ncols {
            let u = (c as f64) / (ncols as f64);
            let v = (r as f64) / (nrows as f64);
            let val = (u * std::f64::consts::TAU).sin() * (v * std::f64::consts::PI).cos();
            values.push(val);
        }
    }
    (lon2d, lat2d, values)
}

#[test]
fn curvilinear_rotated_pole_and_tripolar_grids_render_svg_pdf_png() {
    let (lon2d, lat2d, vals) = build_rotated_pole_grid(18, 24);
    let mut fig = subplots(1, 2);
    fig.size_in(9.0, 4.0);

    let cfg = GeoMeshConfig {
        colormap: "RdBu_r".to_string(),
        vmin: Some(-1.0),
        vmax: Some(1.0),
        ..GeoMeshConfig::default()
    };

    fig.axes(0)
        .geo(GeoProjection::LambertConformal {
            center_lon: 10.0,
            center_lat: 50.0,
            std_parallels: (35.0, 65.0),
        })
        .title("Rotated-Pole CORDEX (LCC)")
        .curvilinear_quadmesh(&lon2d, &lat2d, &vals, 18, 24, &cfg)
        .unwrap();

    // Synthetic tripolar-like grid crossing the antimeridian + Arctic fold
    let nr = 16usize;
    let nc = 32usize;
    let mut t_lon = Vec::with_capacity(nr * nc);
    let mut t_lat = Vec::with_capacity(nr * nc);
    let mut t_val = Vec::with_capacity(nr * nc);
    for r in 0..nr {
        let j = (r as f64 + 0.5) / (nr as f64);
        let base_lat = -60.0 + 145.0 * j;
        for c in 0..nc {
            let i = (c as f64 + 0.5) / (nc as f64);
            let lon = -180.0 + 360.0 * i + 12.0 * (j * std::f64::consts::PI).sin();
            let arctic_warp = if base_lat > 60.0 {
                6.0 * ((base_lat - 60.0) / 30.0) * (2.0 * i * std::f64::consts::TAU).cos()
            } else {
                0.0
            };
            let lat = (base_lat + arctic_warp).clamp(-89.0, 89.0);
            t_lon.push(lon);
            t_lat.push(lat);
            t_val.push(lat.to_radians().cos() * (2.0 * lon.to_radians()).sin());
        }
    }
    let cfg_ocean = GeoMeshConfig {
        colormap: "Viridis".to_string(),
        ..GeoMeshConfig::default()
    };
    fig.axes(1)
        .geo(GeoProjection::Robinson)
        .title("Tripolar Ocean (Cell Centers)")
        .curvilinear_quadmesh(&t_lon, &t_lat, &t_val, nr, nc, &cfg_ocean)
        .unwrap();

    let svg = fig.to_svg().expect("svg");
    assert!(!svg.contains("NaN"));
    assert!(svg.contains("<polygon "));

    let pdf = fig.to_pdf().expect("pdf");
    assert!(pdf.starts_with(b"%PDF"));

    let png = fig.to_png_cpu(96.0).expect("cpu png");
    assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));

    // Verify JSON round-trip preserves curvilinear 2D QuadMesh cleanly
    let json = fig.to_json().expect("to_json");
    let restored = plotato::Figure::from_json(&json).expect("from_json");
    let svg2 = restored.to_svg().expect("restored svg");
    assert!(svg2.contains("<polygon "));
}

#[test]
fn healpix_ring_nested_and_unstructured_meshes_render_cleanly() {
    let nside = 8u32;
    let npix = nside_to_npix(nside) as usize;
    let mut ring_vals = vec![0.0; npix];
    let mut nest_vals = vec![0.0; npix];
    for p in 0..(npix as u64) {
        let (lon, lat) = pix2ang_ring(nside, p).unwrap();
        let v = lat.to_radians().sin() * 0.7 + lon.to_radians().cos() * 0.3;
        ring_vals[p as usize] = v;
        let pn = ring2nest(nside, p).unwrap();
        nest_vals[pn as usize] = v;
    }

    let mut fig = subplots(2, 2);
    fig.size_in(10.0, 7.0);

    // 0: HEALPix RING direct rasterization on Mollweide
    let hpx_ring_cfg = HealpixConfig {
        order: HealpixOrder::Ring,
        colormap: "Plasma".to_string(),
        rasterize: true,
        out_rows: 96,
        out_cols: 192,
        ..HealpixConfig::default()
    };
    let (lo_r, hi_r) = fig
        .axes(0)
        .geo(GeoProjection::Mollweide)
        .title("HEALPix RING (Rasterized)")
        .healpix(&ring_vals, &hpx_ring_cfg)
        .unwrap();
    fig.axes(0)
        .colorbar(Side::Bottom, "Plasma", lo_r, hi_r, Some("Signal"));

    // 1: HEALPix NESTED vector diamonds on Equal Earth
    let nside_vec = 4u32;
    let npix_vec = nside_to_npix(nside_vec) as usize;
    let nest_vec: Vec<f64> = (0..(npix_vec as u64))
        .map(|p| {
            let (lon, lat) = plotato::pix2ang_nest(nside_vec, p).unwrap();
            lat.to_radians().sin() + 0.4 * lon.to_radians().sin()
        })
        .collect();
    let hpx_nest_cfg = HealpixConfig {
        order: HealpixOrder::Nested,
        colormap: "Viridis".to_string(),
        rasterize: false,
        boundary_step: 2,
        edgecolor: Some(plotato::Color::from_rgba8(255, 255, 255, 160)),
        linewidth: Some(0.3),
        ..HealpixConfig::default()
    };
    fig.axes(1)
        .geo(GeoProjection::EqualEarth)
        .title("HEALPix NESTED (Vector Diamonds)")
        .healpix(&nest_vec, &hpx_nest_cfg)
        .unwrap();

    // 2: ICON-style spherical triangle mesh (per-face values)
    let mut tri_lons = Vec::new();
    let mut tri_lats = Vec::new();
    let n_lat = 7usize;
    let n_lon = 12usize;
    for r in 0..n_lat {
        let lat = -75.0 + 150.0 * (r as f64) / ((n_lat - 1) as f64);
        for c in 0..n_lon {
            let lon = -165.0 + 330.0 * (c as f64) / ((n_lon - 1) as f64);
            tri_lons.push(lon);
            tri_lats.push(lat);
        }
    }
    let mut triangles = Vec::new();
    let mut face_vals = Vec::new();
    for r in 0..(n_lat - 1) {
        for c in 0..(n_lon - 1) {
            let i00 = (r * n_lon + c) as u32;
            let i10 = (r * n_lon + c + 1) as u32;
            let i01 = ((r + 1) * n_lon + c) as u32;
            let i11 = ((r + 1) * n_lon + c + 1) as u32;
            triangles.push([i00, i10, i11]);
            face_vals.push((r + c) as f64);
            triangles.push([i00, i11, i01]);
            face_vals.push((r + c) as f64 + 0.5);
        }
    }
    let tri_cfg = GeoMeshConfig {
        colormap: "Inferno".to_string(),
        edgecolor: Some(plotato::Color::from_rgba8(30, 30, 30, 140)),
        linewidth: Some(0.25),
        ..GeoMeshConfig::default()
    };
    fig.axes(2)
        .geo(GeoProjection::Robinson)
        .title("Triangular Spherical Mesh (ICON)")
        .geo_trimesh(&tri_lons, &tri_lats, &triangles, &face_vals, &tri_cfg)
        .unwrap();

    // 3: H3-style spherical hexagonal cells on Orthographic globe (including horizon-clipping cells)
    let mut hex_cells = Vec::new();
    let mut hex_vals = Vec::new();
    for lat_i in (-60..=60).step_by(20) {
        for lon_i in (-160..=180).step_by(25) {
            let ring = h3_hex_ring(lon_i as f64, lat_i as f64, 700.0, 0.0);
            hex_cells.push(ring);
            hex_vals.push((lat_i as f64).to_radians().cos() * (lon_i as f64).to_radians().cos());
        }
    }
    let hex_cfg = GeoMeshConfig {
        colormap: "Cividis".to_string(),
        edgecolor: Some(plotato::Color::WHITE),
        linewidth: Some(0.35),
        ..GeoMeshConfig::default()
    };
    fig.axes(3)
        .geo(GeoProjection::Orthographic {
            center_lon: 10.0,
            center_lat: 20.0,
        })
        .title("Spherical Hex Mesh (H3/Voronoi)")
        .geo_mesh_rings(&hex_cells, &hex_vals, &hex_cfg)
        .unwrap();

    let svg = fig.to_svg().expect("svg");
    assert!(!svg.contains("NaN"));
    assert!(svg.contains("<image "));
    assert!(svg.contains("<polygon "));

    let pdf = fig.to_pdf().expect("pdf");
    assert!(pdf.starts_with(b"%PDF"));

    let png = fig.to_png_cpu(96.0).expect("cpu png");
    assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
}

#[test]
fn geo_imshow_warps_across_core_scientific_projections() {
    let rows = 36usize;
    let cols = 72usize;
    let mut field = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let lat = 90.0 - (r as f64 + 0.5) * (180.0 / rows as f64);
        for c in 0..cols {
            let lon = -180.0 + (c as f64 + 0.5) * (360.0 / cols as f64);
            field.push(lat.to_radians().cos() * (2.0 * lon.to_radians()).sin());
        }
    }

    let core_projs = [
        GeoProjection::EqualEarth,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::LambertConformal {
            center_lon: 0.0,
            center_lat: 45.0,
            std_parallels: (33.0, 45.0),
        },
        GeoProjection::LambertAzimuthalEqualArea {
            center_lon: 0.0,
            center_lat: 30.0,
        },
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        GeoProjection::SouthPolarStereo { center_lon: 0.0 },
        GeoProjection::AlbersEqualArea {
            center_lon: -96.0,
            center_lat: 37.5,
            std_parallels: (29.5, 45.5),
        },
        GeoProjection::Mercator,
        GeoProjection::PlateCarree,
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
    ];

    for proj in core_projs {
        for interp in [RasterInterp::Bilinear, RasterInterp::Nearest] {
            let mut fig = subplots(1, 1);
            let cfg = GeoRasterConfig {
                colormap: "RdBu_r".to_string(),
                interp,
                out_rows: 48,
                out_cols: 96,
                ..GeoRasterConfig::default()
            };
            let (lo, hi) = fig
                .axes(0)
                .geo(proj)
                .geo_imshow(&field, rows, cols, GeoRasterExtent::global(), &cfg)
                .unwrap();
            assert!(lo.is_finite() && hi.is_finite() && hi >= lo);
            let svg = fig.to_svg().unwrap();
            assert!(!svg.contains("NaN"));
            assert!(svg.contains("data:image/png;base64,"));
        }
    }
}
