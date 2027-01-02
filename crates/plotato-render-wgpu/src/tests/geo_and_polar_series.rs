use super::*;

#[test]
fn contourf_extend_modes_cartesian_and_geo_wgpu() {
    use plotato_core::{AxesProjection, ColorbarExtend, GeoProjection, SeriesSpec};

    let has_color = |scene: &SceneCache, target: plotato_style::Color| -> bool {
        scene.vertices_2d.iter().any(|v| {
            (v.color[0] - target.r).abs() < 0.015
                && (v.color[1] - target.g).abs() < 0.015
                && (v.color[2] - target.b).abs() < 0.015
                && v.color[3] > 0.9
        })
    };

    let mixed_z: Vec<f64> = (0..16).map(|i| -1.0 + i as f64 * (3.0 / 15.0)).collect();
    let levels = vec![0.25, 0.5, 0.75];

    for geo in [false, true] {
        let tag = if geo { "geo" } else { "cartesian" };
        for extend in [
            ColorbarExtend::Neither,
            ColorbarExtend::Min,
            ColorbarExtend::Max,
            ColorbarExtend::Both,
        ] {
            let mut fig = FigureSpec::subplots(1, 1);
            let (x, y) = if geo {
                fig.axes[0].projection = AxesProjection::Geo {
                    projection: GeoProjection::PlateCarree,
                    show_coastlines: false,
                    show_graticules: false,
                    ocean_color: None,
                    land_color: None,
                    show_borders: false,
                    show_rivers: false,
                    center_lon: 0.0,
                    lonlim: None,
                    latlim: None,
                    boundinglat: None,
                    lon_step: None,
                    lat_step: None,
                    show_labels: false,
                    show_lon_labels: None,
                    show_lat_labels: None,
                    dms: false,
                    show_lakes: false,
                    round_boundary: false,
                    show_minor_graticules: Some(false),
                    coast_color: None,
                    border_color: None,
                    river_color: None,
                    lake_color: None,
                    show_innerborders: false,
                    innerborders_color: None,
                    lon_label_sides: None,
                    lat_label_sides: None,
                    rotate_labels: false,
                    lon_lines: None,
                    lat_lines: None,
                };
                (
                    vec![-90.0, -30.0, 30.0, 90.0],
                    vec![-45.0, -15.0, 15.0, 45.0],
                )
            } else {
                (vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0])
            };
            fig.axes[0].add_series(SeriesSpec::Contour {
                x,
                y,
                z: mixed_z.clone(),
                nrows: 4,
                ncols: 4,
                levels: levels.clone(),
                filled: true,
                extend,
                colormap: "Viridis".into(),
                vmin: Some(0.25),
                vmax: Some(0.75),
                linewidth: 0.8,
                linewidths: None,
                linestyles: None,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            let cmap = fig.resolve_colormap("Viridis").unwrap();
            let layout = solve_layout(&fig).unwrap();
            let scene = SceneCache::build(&fig, &layout).unwrap();

            assert!(
                has_color(&scene, cmap.sample(0.25)) && has_color(&scene, cmap.sample(0.75)),
                "{tag} ({extend:?}): inner contour bands must be tessellated"
            );
            let expect_under = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
            let expect_over = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
            assert_eq!(
                has_color(&scene, cmap.sample(0.0)),
                expect_under,
                "{tag} ({extend:?}): under-range band mismatch"
            );
            assert_eq!(
                has_color(&scene, cmap.sample(1.0)),
                expect_over,
                "{tag} ({extend:?}): over-range band mismatch"
            );
        }
    }
}

#[test]
fn geo_series_parity_barbs_streamplot_fillbetween_tricontour_tricolor_hexbin_wgpu() {
    use plotato_core::{AxesProjection, ColorNorm, GeoProjection, SeriesSpec};

    let make_geo_fig = |projection: GeoProjection, show_coastlines: bool| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection,
            show_coastlines,
            show_graticules: false,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: false,
            show_minor_graticules: Some(false),
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        fig
    };

    let base_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    let base_scene = SceneCache::build(&base_fig, &solve_layout(&base_fig).unwrap()).unwrap();
    let base_idx_count = base_scene.indices_2d.len();

    // 1. Barbs (calm, standard, 50-kt pennant, extreme capped <= 200 guard, NaN)
    let mut barbs_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    barbs_fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![-120.0, -60.0, 0.0, 60.0, 120.0, 150.0],
        y: vec![-30.0, 0.0, 25.0, 45.0, -15.0, 10.0],
        u: vec![0.0, 15.0, 55.0, 1e9, f64::NAN, -25.0],
        v: vec![0.0, 10.0, 35.0, 1e9, 10.0, 40.0],
        color: Color::from_hex("#1d4ed8").unwrap(),
        length_pt: 16.0,
        linewidth: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 2,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    let barbs_scene = SceneCache::build(&barbs_fig, &solve_layout(&barbs_fig).unwrap()).unwrap();
    assert!(
        barbs_scene.indices_2d.len() > base_idx_count,
        "Geo Barbs must emit non-empty geometry"
    );
    let barbs_img = render_rgba(&barbs_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&barbs_img, [255, 255, 255, 255]) > 100);

    // 2. StreamPlot (solid color on PlateCarree + colormap on Orthographic)
    let sx: Vec<f64> = vec![-120.0, -60.0, 0.0, 60.0, 120.0];
    let sy: Vec<f64> = vec![-60.0, -30.0, 0.0, 30.0, 60.0];
    let mut su = Vec::with_capacity(25);
    let mut sv = Vec::with_capacity(25);
    for &lat in &sy {
        for &lon in &sx {
            su.push(10.0 + 0.05 * lat);
            sv.push(-5.0 * (lon.to_radians()).sin());
        }
    }
    let mut stream_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    stream_fig.axes[0].add_series(SeriesSpec::StreamPlot {
        x: sx.clone(),
        y: sy.clone(),
        u: su.clone(),
        v: sv.clone(),
        nrows: 5,
        ncols: 5,
        density: 1.0,
        color: None,
        colormap: Some("Viridis".into()),
        linewidth: 1.1,
        arrow_size: 5.0,
        alpha: 0.9,
        label: None,
        zorder: 2,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });
    let stream_scene = SceneCache::build(&stream_fig, &solve_layout(&stream_fig).unwrap()).unwrap();
    assert!(
        stream_scene.indices_2d.len() > base_idx_count,
        "Geo StreamPlot (colormap) must emit non-empty geometry"
    );
    let mut stream_ortho = make_geo_fig(
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
        false,
    );
    stream_ortho.axes[0].add_series(SeriesSpec::StreamPlot {
        x: sx,
        y: sy,
        u: su,
        v: sv,
        nrows: 5,
        ncols: 5,
        density: 1.0,
        color: Some(Color::from_hex("#0f766e").unwrap()),
        colormap: None,
        linewidth: 1.0,
        arrow_size: 4.5,
        alpha: 1.0,
        label: None,
        zorder: 2,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });
    let stream_ortho_img = render_rgba(&stream_ortho, 72.0).unwrap();
    assert!(count_non_bg_pixels(&stream_ortho_img, [255, 255, 255, 255]) > 100);

    // 3. FillBetween (with dateline jump + alpha + edge)
    let mut fb_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    fb_fig.axes[0].add_series(SeriesSpec::FillBetween {
        x: vec![-120.0, -60.0, 0.0, 170.0, -170.0, -150.0],
        y1: vec![-15.0, -10.0, -12.0, -10.0, -10.0, -12.0],
        y2: vec![15.0, 20.0, 18.0, 15.0, 15.0, 18.0],
        color: Color::from_hex("#2563eb").unwrap(),
        alpha: 0.4,
        edgecolor: Some(Color::from_hex("#1e3a8a").unwrap()),
        edgewidth: 0.8,
        label: None,
        hatch: HatchPattern::None,
        zorder: 1,
    });
    let fb_scene = SceneCache::build(&fb_fig, &solve_layout(&fb_fig).unwrap()).unwrap();
    assert!(
        fb_scene.indices_2d.len() > base_idx_count,
        "Geo FillBetween must emit non-empty geometry"
    );

    // 4. TriContour (filled + unfilled, Delaunay fallback + dateline-wrap skip)
    let tri_lon = vec![-100.0, -40.0, 20.0, 80.0, -70.0, -10.0, 50.0, -40.0, 20.0];
    let tri_lat = vec![-40.0, -40.0, -40.0, -40.0, 10.0, 10.0, 10.0, 50.0, 50.0];
    let tri_z = vec![0.1, 0.3, 0.5, 0.2, 0.6, 0.9, 0.7, 0.4, 0.8];

    let mut tc_fill_fig = make_geo_fig(GeoProjection::PlateCarree, true);
    tc_fill_fig.axes[0].add_series(SeriesSpec::TriContour {
        x: tri_lon.clone(),
        y: tri_lat.clone(),
        z: tri_z.clone(),
        triangles: None,
        levels: vec![0.2, 0.4, 0.6, 0.8],
        filled: true,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        linewidth: 0.8,
        alpha: 0.9,
        label: None,
        zorder: 1,
    });
    let tc_fill_scene =
        SceneCache::build(&tc_fill_fig, &solve_layout(&tc_fill_fig).unwrap()).unwrap();
    let viridis_mid = tc_fill_fig.resolve_colormap("Viridis").unwrap().sample(0.5);
    let first_tc_v = tc_fill_scene
        .vertices_2d
        .iter()
        .position(|v| {
            (v.color[0] - viridis_mid.r).abs() < 0.05
                && (v.color[1] - viridis_mid.g).abs() < 0.05
                && (v.color[2] - viridis_mid.b).abs() < 0.05
        })
        .expect("filled Geo TriContour vertices must exist");
    let last_land_v = tc_fill_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        last_land_v > first_tc_v,
        "filled Geo TriContour must draw beneath land polygons"
    );

    let mut tc_line_fig = make_geo_fig(GeoProjection::PlateCarree, false);
    tc_line_fig.axes[0].add_series(SeriesSpec::TriContour {
        x: tri_lon.clone(),
        y: tri_lat.clone(),
        z: tri_z.clone(),
        triangles: None,
        levels: vec![0.3, 0.5, 0.7],
        filled: false,
        colormap: "Plasma".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        linewidth: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let tc_line_scene =
        SceneCache::build(&tc_line_fig, &solve_layout(&tc_line_fig).unwrap()).unwrap();
    assert!(
        tc_line_scene.indices_2d.len() > base_idx_count,
        "unfilled Geo TriContour must emit non-empty geometry"
    );

    // 5. TriColor (drawn beneath land polygons + dateline-wrap skip)
    let mut tricolor_fig = make_geo_fig(GeoProjection::PlateCarree, true);
    tricolor_fig.axes[0].add_series(SeriesSpec::TriColor {
        x: tri_lon,
        y: tri_lat,
        z: tri_z,
        triangles: None,
        colormap: "Fire".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        edgecolor: Some(Color::WHITE),
        edgewidth: 0.4,
        alpha: 0.95,
        label: None,
        zorder: 1,
    });
    let tricolor_scene =
        SceneCache::build(&tricolor_fig, &solve_layout(&tricolor_fig).unwrap()).unwrap();
    let tricolor_first_non_bw = tricolor_scene
        .vertices_2d
        .iter()
        .position(|v| (v.color[0] - v.color[2]).abs() > 0.15)
        .expect("Geo TriColor colored vertices must exist");
    let tricolor_last_land = tricolor_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        tricolor_last_land > tricolor_first_non_bw,
        "Geo TriColor must draw beneath land polygons"
    );

    // 6. HexBin (drawn beneath land polygons)
    let mut hb_lon = Vec::new();
    let mut hb_lat = Vec::new();
    for i in 0..80 {
        let a = i as f64;
        hb_lon.push(-110.0 + ((a * 37.0) % 220.0));
        hb_lat.push(-50.0 + ((a * 19.0) % 100.0));
    }
    let mut hexbin_fig = make_geo_fig(GeoProjection::PlateCarree, true);
    hexbin_fig.axes[0].add_series(SeriesSpec::HexBin {
        x: hb_lon,
        y: hb_lat,
        gridsize: 10,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        norm: ColorNorm::Linear,
        alpha: 0.95,
        label: None,
        zorder: 1,
    });
    let hexbin_scene = SceneCache::build(&hexbin_fig, &solve_layout(&hexbin_fig).unwrap()).unwrap();
    let hb_first_colored = hexbin_scene
        .vertices_2d
        .iter()
        .position(|v| {
            (v.color[0] - v.color[1]).abs() > 0.1 || (v.color[1] - v.color[2]).abs() > 0.1
        })
        .expect("Geo HexBin colored vertices must exist");
    let hb_last_land = hexbin_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        hb_last_land > hb_first_colored,
        "Geo HexBin must draw beneath land polygons"
    );
    let hexbin_img = render_rgba(&hexbin_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&hexbin_img, [255, 255, 255, 255]) > 500);
}

#[test]
fn polar_series_parity_errorbar_stem_contour_quiver_wgpu() {
    use plotato_core::{AxesProjection, ColorbarExtend, SeriesSpec};
    use std::f64::consts::TAU;

    let make_polar_fig = || {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Polar;
        fig.axes[0].set_ylim(0.0, 2.0);
        fig
    };

    let base_fig = make_polar_fig();
    let base_scene = SceneCache::build(&base_fig, &solve_layout(&base_fig).unwrap()).unwrap();
    let base_idx = base_scene.indices_2d.len();

    // 1. Polar ErrorBar (radial yerr + angular xerr + caps + markers)
    let mut eb_fig = make_polar_fig();
    eb_fig.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.0, 1.0, 2.0, 3.0, 4.5],
        y: vec![0.8, 1.2, 1.5, 1.0, 1.4],
        xerr: Some(vec![0.15, 0.2, 0.12, 0.18, 0.15]),
        yerr: Some(vec![0.2, 0.25, 0.15, 0.2, 0.25]),
        color: Color::from_hex("#dc2626").unwrap(),
        linewidth: 1.2,
        capsize: 3.5,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.5,
        alpha: 1.0,
        label: Some("PolarErr".into()),
        zorder: 2,
    });
    let eb_scene = SceneCache::build(&eb_fig, &solve_layout(&eb_fig).unwrap()).unwrap();
    assert!(
        eb_scene.indices_2d.len() > base_idx,
        "Polar ErrorBar must emit whisker/arc/cap geometry"
    );
    let eb_img = render_rgba(&eb_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&eb_img, [255, 255, 255, 255]) > 200);

    // 2. Polar Stem (non-zero baseline circle + radial stems + markers)
    let mut stem_fig = make_polar_fig();
    stem_fig.axes[0].add_series(SeriesSpec::Stem {
        x: vec![0.3, 1.1, 2.2, 3.5, 5.0],
        y: vec![1.0, 1.6, 1.3, 1.8, 1.1],
        baseline: 0.4,
        line_color: Color::from_hex("#2563eb").unwrap(),
        marker_color: Color::from_hex("#f59e0b").unwrap(),
        linewidth: 1.3,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("PolarStem".into()),
        zorder: 2,
    });
    let stem_scene = SceneCache::build(&stem_fig, &solve_layout(&stem_fig).unwrap()).unwrap();
    assert!(
        stem_scene.indices_2d.len() > base_idx,
        "Polar Stem must emit baseline & stem geometry"
    );
    let stem_img = render_rgba(&stem_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&stem_img, [255, 255, 255, 255]) > 200);

    // 3. Polar Contour (filled with all 4 ColorbarExtend modes + unfilled isolines)
    let nt = 13usize;
    let nr = 5usize;
    let thetas: Vec<f64> = (0..nt)
        .map(|i| TAU * (i as f64) / (nt - 1) as f64)
        .collect();
    let rs: Vec<f64> = (0..nr)
        .map(|j| 0.2 + 1.6 * (j as f64) / (nr - 1) as f64)
        .collect();
    let mut zs = Vec::with_capacity(nr * nt);
    for &rv in &rs {
        for &th in &thetas {
            zs.push(rv * th.cos());
        }
    }
    let has_color = |scene: &SceneCache, target: plotato_style::Color| -> bool {
        scene.vertices_2d.iter().any(|v| {
            (v.color[0] - target.r).abs() < 0.015
                && (v.color[1] - target.g).abs() < 0.015
                && (v.color[2] - target.b).abs() < 0.015
                && v.color[3] > 0.9
        })
    };
    for extend in [
        ColorbarExtend::Neither,
        ColorbarExtend::Min,
        ColorbarExtend::Max,
        ColorbarExtend::Both,
    ] {
        let mut cf_fig = make_polar_fig();
        cf_fig.axes[0].add_series(SeriesSpec::Contour {
            x: thetas.clone(),
            y: rs.clone(),
            z: zs.clone(),
            nrows: nr,
            ncols: nt,
            levels: vec![-0.5, 0.0, 0.5],
            filled: true,
            extend,
            colormap: "Viridis".into(),
            vmin: Some(-0.5),
            vmax: Some(0.5),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        let cmap = cf_fig.resolve_colormap("Viridis").unwrap();
        let scene = SceneCache::build(&cf_fig, &solve_layout(&cf_fig).unwrap()).unwrap();
        assert!(
            has_color(&scene, cmap.sample(0.25)) && has_color(&scene, cmap.sample(0.75)),
            "Polar Contourf ({extend:?}): inner bands must be tessellated"
        );
        assert_eq!(
            has_color(&scene, cmap.sample(0.0)),
            matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both),
            "Polar Contourf ({extend:?}): under-range band mismatch"
        );
        assert_eq!(
            has_color(&scene, cmap.sample(1.0)),
            matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both),
            "Polar Contourf ({extend:?}): over-range band mismatch"
        );
    }

    let mut cl_fig = make_polar_fig();
    cl_fig.axes[0].add_series(SeriesSpec::Contour {
        x: thetas,
        y: rs,
        z: zs,
        nrows: nr,
        ncols: nt,
        levels: vec![-0.6, 0.0, 0.6],
        filled: false,
        extend: ColorbarExtend::Neither,
        colormap: "Plasma".into(),
        vmin: Some(-1.0),
        vmax: Some(1.0),
        linewidth: 1.1,
        linewidths: None,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let cl_scene = SceneCache::build(&cl_fig, &solve_layout(&cl_fig).unwrap()).unwrap();
    assert!(
        cl_scene.indices_2d.len() > base_idx,
        "unfilled Polar Contour must emit isoline geometry"
    );
    let cl_img = render_rgba(&cl_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&cl_img, [255, 255, 255, 255]) > 200);

    // 4. Polar Quiver (tangent basis (e_theta, e_r), auto + explicit scale)
    let mut q_fig = make_polar_fig();
    q_fig.axes[0].add_series(SeriesSpec::Quiver {
        x: vec![0.0, 1.0, 2.0, std::f64::consts::PI, 4.5, 5.5],
        y: vec![0.8, 1.1, 1.4, 1.0, 1.3, 0.9],
        u: vec![0.4, -0.3, 0.5, 0.2, -0.4, 0.3],
        v: vec![0.3, 0.4, -0.2, 0.5, 0.2, -0.3],
        color: Color::from_hex("#059669").unwrap(),
        scale: None,
        linewidth: 1.1,
        head_length: 4.5,
        head_width: 3.2,
        alpha: 1.0,
        label: Some("PolarQuiver".into()),
        zorder: 2,
    });
    let q_scene = SceneCache::build(&q_fig, &solve_layout(&q_fig).unwrap()).unwrap();
    assert!(
        q_scene.indices_2d.len() > base_idx,
        "Polar Quiver must emit shaft + arrowhead geometry"
    );
    let q_img = render_rgba(&q_fig, 72.0).unwrap();
    assert!(count_non_bg_pixels(&q_img, [255, 255, 255, 255]) > 200);
}
