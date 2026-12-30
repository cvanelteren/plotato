use super::*;

#[test]
fn cpu_direct_parity_and_speed_across_standard_2d_plots() {
    let dpi = 150.0;

    // 1. 1k line
    let mut fig_1k = FigureSpec::subplots(1, 1);
    let xs1k: Vec<f64> = (0..1_000).map(|i| i as f64 * 0.01).collect();
    let ys1k: Vec<f64> = xs1k.iter().map(|&x| (x * 2.0).sin()).collect();
    fig_1k.add_line(0, xs1k, ys1k, Some("Signal")).unwrap();
    fig_1k
        .axes_mut(0)
        .unwrap()
        .set_title("1k Line")
        .set_xlabel("Time (s)")
        .set_ylabel("Amplitude");
    assert_direct_matches_svg_fallback("1k_line", &fig_1k, dpi, 0.90);

    // 2. 100k line
    let mut fig_100k = FigureSpec::subplots(1, 1);
    let xs100k: Vec<f64> = (0..100_000).map(|i| i as f64 * 0.0001).collect();
    let ys100k: Vec<f64> = xs100k
        .iter()
        .map(|&x| (x * 4.0).sin() + 0.25 * (x * 23.0).cos())
        .collect();
    fig_100k.add_line(0, xs100k, ys100k, None).unwrap();
    fig_100k.axes_mut(0).unwrap().set_title("100k Line");
    assert_direct_matches_svg_fallback("100k_line", &fig_100k, dpi, 0.90);

    // 3. 2x2 grid (line, scatter, bar, heatmap + legend + colorbar)
    let fig_2x2 = make_2x2_benchmark_figure();
    assert_direct_matches_svg_fallback("2x2_grid", &fig_2x2, dpi, 0.90);

    // 4. 1k scatter (uniform marker stamp fast path)
    let mut fig_scatter = FigureSpec::subplots(1, 1);
    let sx: Vec<f64> = (0..1_000)
        .map(|i| ((i * 73) % 1000) as f64 / 100.0)
        .collect();
    let sy: Vec<f64> = (0..1_000)
        .map(|i| ((i * 197 + 13) % 1000) as f64 / 100.0)
        .collect();
    fig_scatter.add_scatter(0, sx, sy, Some("Points")).unwrap();
    fig_scatter.axes_mut(0).unwrap().set_title("1k Scatter");
    assert_direct_matches_svg_fallback("1k_scatter", &fig_scatter, dpi, 0.90);

    // 5. Bar chart
    let mut fig_bar = FigureSpec::subplots(1, 1);
    fig_bar
        .add_bar(
            0,
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![3.2, 5.1, 2.4, 4.7, 3.8],
            0.65,
            Some("Sales"),
        )
        .unwrap();
    fig_bar
        .axes_mut(0)
        .unwrap()
        .set_title("Bar Chart")
        .set_xlabel("Category")
        .set_ylabel("Value");
    assert_direct_matches_svg_fallback("bar_chart", &fig_bar, dpi, 0.90);

    // 6. FillBetween
    let mut fig_fill = FigureSpec::subplots(1, 1);
    let theme = fig_fill.theme.clone();
    let fx: Vec<f64> = (0..80).map(|i| i as f64 * 0.1).collect();
    let fy1: Vec<f64> = fx.iter().map(|&x| x.sin() + 0.5).collect();
    let fy2: Vec<f64> = fx.iter().map(|&x| x.sin() - 0.5).collect();
    fig_fill
        .axes_mut(0)
        .unwrap()
        .add_fill_between(fx.clone(), fy1, fy2, Some("Band"), &theme)
        .add_line(
            fx.clone(),
            fx.iter().map(|&x| x.sin()).collect(),
            Some("Mean"),
            &theme,
        )
        .set_title("Fill Between");
    assert_direct_matches_svg_fallback("fill_between", &fig_fill, dpi, 0.90);

    // 7. Dark theme + log scale
    let mut fig_dark_log = FigureSpec::subplots(1, 1);
    fig_dark_log.theme = Theme::dark();
    let lx: Vec<f64> = (0..50).map(|i| 10_f64.powf(i as f64 * 0.08)).collect();
    let ly: Vec<f64> = lx.iter().map(|&x| x.powf(1.3)).collect();
    fig_dark_log.add_line(0, lx, ly, Some("Power Law")).unwrap();
    {
        let ax = fig_dark_log.axes_mut(0).unwrap();
        ax.config.xscale = plotato_core::ScaleKind::Log { base: 10.0 };
        ax.config.yscale = plotato_core::ScaleKind::Log { base: 10.0 };
        ax.config.grid_x = Some(true);
        ax.config.grid_y = Some(true);
        ax.set_title("Dark Log Scale");
    }
    assert_direct_matches_svg_fallback("dark_log_scale", &fig_dark_log, dpi, 0.90);

    // 8. Histogram
    let mut fig_hist = FigureSpec::subplots(1, 1);
    let h_theme = fig_hist.theme.clone();
    let samples: Vec<f64> = (0..300)
        .map(|i| {
            let u = ((i * 37 + 11) % 300) as f64 / 300.0;
            let v = ((i * 97 + 29) % 300) as f64 / 300.0;
            (u + v) * 5.0
        })
        .collect();
    fig_hist
        .axes_mut(0)
        .unwrap()
        .add_histogram(samples, 16, Some("Dist"), &h_theme)
        .set_title("Histogram");
    assert_direct_matches_svg_fallback("histogram", &fig_hist, dpi, 0.90);

    // 9. NaN gaps + ErrorBar
    let mut fig_nan = FigureSpec::subplots(1, 1);
    fig_nan
        .add_line(
            0,
            vec![0.0, 1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0],
            vec![1.0, 2.5, 1.8, f64::NAN, 2.2, 3.4, 2.9],
            Some("Gapped"),
        )
        .unwrap();
    fig_nan
        .axes_mut(0)
        .unwrap()
        .add_series(SeriesSpec::ErrorBar {
            x: vec![0.5, 2.0, 4.5, 5.5],
            y: vec![1.5, 1.8, 2.5, 3.1],
            xerr: Some(vec![0.15, 0.2, 0.15, 0.2]),
            yerr: Some(vec![0.3, 0.4, 0.35, 0.25]),
            color: Color::from_hex("#c85a32").unwrap(),
            linewidth: 1.1,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: plotato_style::MarkerShape::Diamond,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 3,
        });
    assert_direct_matches_svg_fallback("nan_gaps_and_errorbar", &fig_nan, dpi, 0.90);
}

#[test]
fn cpu_direct_eligibility_gate_rejects_unsupported_features_and_falls_back_cleanly() {
    // 1. 3D, Polar, Geo, hatched bars, and hatched patches are NOW eligible for cpu_direct!
    let mut fig3d = FigureSpec::subplots(1, 1);
    fig3d.axes_mut(0).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());
    let l3d = solve_layout(&fig3d).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig3d, &l3d));
    assert!(render_rgba_cpu_with_layout(&fig3d, &l3d, 100.0).is_ok());

    let mut fig_polar = FigureSpec::subplots(1, 1);
    fig_polar.axes_mut(0).unwrap().projection = AxesProjection::Polar;
    let lp = solve_layout(&fig_polar).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig_polar, &lp));
    assert!(render_rgba_cpu_with_layout(&fig_polar, &lp, 100.0).is_ok());

    // 2. Inset axes -> still ineligible (falls back cleanly to SVG+resvg)
    let mut fig_inset = FigureSpec::subplots(1, 1);
    fig_inset
        .add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5], None)
        .unwrap();
    let inset_ax = plotato_core::AxesSpec::new(
        1,
        plotato_core::GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    fig_inset
        .axes_mut(0)
        .unwrap()
        .insets
        .push(plotato_core::InsetSpec {
            bounds_frac: [0.5, 0.5, 0.4, 0.4],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: false,
            indicator_color: Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
    let li = solve_layout(&fig_inset).unwrap();
    assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_inset, &li));
    assert!(render_rgba_cpu_with_layout(&fig_inset, &li, 100.0).is_ok());

    // 3. Taylor projection -> ineligible (falls back cleanly)
    let mut fig_taylor = FigureSpec::subplots(1, 1);
    fig_taylor.axes_mut(0).unwrap().projection = AxesProjection::Taylor {
        quadrant: 1,
        std_max: Some(1.5),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: Vec::new(),
        theta_unit: None,
        corr_label: None,
    };
    let lt = solve_layout(&fig_taylor).unwrap();
    assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_taylor, &lt));
    assert!(render_rgba_cpu_with_layout(&fig_taylor, &lt, 100.0).is_ok());

    // 4. Hatched bar series -> eligible and matches SVG fallback
    let mut fig_hatch = FigureSpec::subplots(1, 1);
    fig_hatch.axes_mut(0).unwrap().add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0],
        heights: vec![1.0, 2.0],
        bottoms: None,
        width: 0.5,
        horizontal: false,
        color: Color::from_hex("#4c72b0").unwrap(),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.8,
        alpha: 1.0,
        label: Some("Hatched".to_string()),
        category_labels: None,
        hatch: plotato_style::HatchPattern::Slash,
        zorder: 1,
    });
    assert_direct_matches_svg_fallback("hatched_bar", &fig_hatch, 100.0, 0.88);

    // 5. Hatched reference patch -> eligible and matches SVG fallback
    let mut fig_hatched_patch = FigureSpec::subplots(1, 1);
    fig_hatched_patch
        .add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5], None)
        .unwrap();
    fig_hatched_patch
        .axes_mut(0)
        .unwrap()
        .add_patch(plotato_core::PatchSpec::VSpan {
            xmin: 0.5,
            xmax: 1.5,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#cccccc").unwrap(),
            alpha: 0.4,
            edgecolor: None,
            label: None,
            hatch: plotato_style::HatchPattern::Slash,
            linewidth: None,
            zorder: None,
        });
    assert_direct_matches_svg_fallback("hatched_patch", &fig_hatched_patch, 100.0, 0.88);

    // 6. Mathtext ($...$), \ce{...}, and rotated ticks are NOW eligible for cpu_direct!
    let mut fig_math = FigureSpec::subplots(1, 1);
    fig_math
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_math.axes_mut(0).unwrap().set_xlabel("Time ($t$)");
    assert_direct_matches_svg_fallback("simple_mathtext", &fig_math, 120.0, 0.95);

    let mut fig_chem = FigureSpec::subplots(1, 1);
    fig_chem
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_chem.axes_mut(0).unwrap().set_title(r"\ce{H2O + CO2}");
    assert_direct_matches_svg_fallback("chem_mathtext", &fig_chem, 120.0, 0.95);

    let mut fig_rot = FigureSpec::subplots(1, 1);
    fig_rot
        .add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5], None)
        .unwrap();
    fig_rot.axes_mut(0).unwrap().config.tick_rotation_x = 45.0;
    assert_direct_matches_svg_fallback("rotated_x_ticks", &fig_rot, 120.0, 0.95);
}

#[test]
fn cpu_direct_feature6_parity_contours_violins_polar_geo_and_3d_depth() {
    let dpi = 100.0;

    // 1. Contours & Contourf
    let mut fig_c = FigureSpec::subplots(1, 1);
    let nx = 16usize;
    let ny = 16usize;
    let xs: Vec<f64> = (0..nx)
        .map(|i| -2.0 + 4.0 * i as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|j| -2.0 + 4.0 * j as f64 / (ny - 1) as f64)
        .collect();
    let mut zs = Vec::with_capacity(nx * ny);
    for &y in &ys {
        for &x in &xs {
            zs.push((-0.5 * (x * x + y * y)).exp() - 0.4 * (x - 0.5).sin());
        }
    }
    fig_c.axes_mut(0).unwrap().add_series(SeriesSpec::Contour {
        x: xs.clone(),
        y: ys.clone(),
        z: zs.clone(),
        nrows: ny,
        ncols: nx,
        levels: vec![-0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8],
        colormap: "wada_sunset".to_string(),
        filled: true,
        linewidth: 0.0,
        alpha: 1.0,
        vmin: None,
        vmax: None,
        linewidths: None,
        linestyles: None,
        extend: plotato_core::ColorbarExtend::Both,
        label: None,
        zorder: 1,
    });
    fig_c.axes_mut(0).unwrap().add_series(SeriesSpec::Contour {
        x: xs,
        y: ys,
        z: zs,
        nrows: ny,
        ncols: nx,
        levels: vec![-0.2, 0.0, 0.2, 0.4, 0.6],
        colormap: "wada_kyoto".to_string(),
        filled: false,
        linewidth: 1.0,
        alpha: 0.9,
        vmin: None,
        vmax: None,
        linewidths: None,
        linestyles: None,
        extend: plotato_core::ColorbarExtend::Neither,
        label: None,
        zorder: 2,
    });
    assert_direct_matches_svg_fallback("contour_and_contourf", &fig_c, dpi, 0.88);

    // 2. Half/Split ViolinPlot + BoxPlot
    let mut fig_v = FigureSpec::subplots(1, 1);
    let data_a: Vec<f64> = (0..60)
        .map(|i| 2.0 + ((i as f64) * 0.19).sin() + ((i % 7) as f64 - 3.0) * 0.25)
        .collect();
    let data_b: Vec<f64> = (0..60)
        .map(|i| 2.8 + ((i as f64) * 0.23).cos() + ((i % 5) as f64 - 2.0) * 0.3)
        .collect();
    fig_v
        .axes_mut(0)
        .unwrap()
        .add_series(SeriesSpec::ViolinPlot {
            groups: vec![plotato_core::ViolinGroupData {
                values: data_a.clone(),
                label: Some("Split".to_string()),
            }],
            positions: vec![1.0],
            width: 0.7,
            horizontal: false,
            color: Color::from_hex("#225588").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.7,
            show_box: true,
            show_median: true,
            side: plotato_core::ViolinSide::Low,
            label: None,
            zorder: 2,
        });
    fig_v
        .axes_mut(0)
        .unwrap()
        .add_series(SeriesSpec::ViolinPlot {
            groups: vec![plotato_core::ViolinGroupData {
                values: data_b.clone(),
                label: None,
            }],
            positions: vec![1.0],
            width: 0.7,
            horizontal: false,
            color: Color::from_hex("#c85a32").unwrap(),
            edgecolor: Color::BLACK,
            alpha: 0.7,
            show_box: false,
            show_median: true,
            side: plotato_core::ViolinSide::High,
            label: None,
            zorder: 2,
        });
    fig_v.axes_mut(0).unwrap().add_series(SeriesSpec::BoxPlot {
        groups: vec![plotato_core::BoxGroupData {
            values: data_a,
            label: Some("Box".to_string()),
        }],
        positions: vec![2.0],
        width: 0.45,
        horizontal: false,
        color: Color::from_hex("#4b8b6f").unwrap(),
        edgecolor: Color::BLACK,
        alpha: 0.85,
        show_fliers: true,
        show_means: false,
        label: None,
        hatch: plotato_style::HatchPattern::None,
        zorder: 2,
    });
    assert_direct_matches_svg_fallback("split_violin_and_boxplot", &fig_v, dpi, 0.88);

    // 3. Polar projection
    let mut fig_p = FigureSpec::subplots(1, 1);
    fig_p.axes_mut(0).unwrap().projection = AxesProjection::Polar;
    let theta: Vec<f64> = (0..64)
        .map(|i| i as f64 * std::f64::consts::TAU / 63.0)
        .collect();
    let r: Vec<f64> = theta.iter().map(|&t| 1.2 + 0.6 * (3.0 * t).cos()).collect();
    fig_p.add_line(0, theta, r, Some("Rose")).unwrap();
    assert_direct_matches_svg_fallback("polar_line", &fig_p, dpi, 0.85);

    // 4. Geo projection (Robinson + coastlines + scatter)
    let mut fig_g = FigureSpec::subplots(1, 1);
    fig_g.axes_mut(0).unwrap().projection = AxesProjection::Geo {
        projection: plotato_geo::GeoProjection::Robinson,
        show_coastlines: true,
        show_graticules: true,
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
        show_labels: true,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
        show_minor_graticules: None,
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
    fig_g
        .add_scatter(
            0,
            vec![-74.0, 2.35, 139.69, 151.21],
            vec![40.71, 48.86, 35.68, -33.87],
            Some("Cities"),
        )
        .unwrap();
    assert_direct_matches_svg_fallback("geo_robinson_scatter", &fig_g, dpi, 0.82);

    // 5. 3D depth occlusion: opaque plane at z = 0 with a red scatter point BEHIND (z = -0.8)
    //    vs IN FRONT (z = +0.8) viewed from elev=82 (almost top-down).
    let make_3d_occlusion_fig = |pt_z: f64| -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes_mut(0).unwrap().projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 82.0,
            azim_deg: -45.0,
            distance: 3.0,
            fov_deg: 35.0,
            orthographic: false,
        });
        fig.axes_mut(0).unwrap().config.xlim = Some((-1.0, 1.0));
        fig.axes_mut(0).unwrap().config.ylim = Some((-1.0, 1.0));
        fig.axes_mut(0).unwrap().config.zlim = Some((-1.0, 1.0));
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::Surface3D {
            x: vec![-1.0, 1.0],
            y: vec![-1.0, 1.0],
            z: vec![0.0, 0.0, 0.0, 0.0],
            nrows: 2,
            ncols: 2,
            colormap: "Blues".to_string(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
        fig.axes_mut(0).unwrap().add_series(SeriesSpec::Scatter3D {
            x: vec![0.0],
            y: vec![0.0],
            z: vec![pt_z],
            sizes: vec![260.0],
            color: Color::from_hex("#ff1111").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
        });
        fig
    };
    let fig_behind = make_3d_occlusion_fig(-0.8);
    let fig_front = make_3d_occlusion_fig(0.8);
    let img_behind = render_rgba_cpu(&fig_behind, 120.0).unwrap();
    let img_front = render_rgba_cpu(&fig_front, 120.0).unwrap();
    let count_red = |img: &RgbaImage| -> usize {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 180 && px[1] < 80 && px[2] < 80)
            .count()
    };
    let red_behind = count_red(&img_behind);
    let red_front = count_red(&img_front);
    assert!(
        red_front >= 40,
        "front scatter point should be clearly visible on cpu_direct 3D Z-buffer (red_front={red_front})"
    );
    assert_eq!(
        red_behind, 0,
        "occluded scatter point behind opaque plane must be hidden by 3D Z-buffer (red_behind={red_behind})"
    );
}
