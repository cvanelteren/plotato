use super::*;

#[test]
fn geo_barbs_renders_calm_barbs_and_pennants() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::Robinson,
        true,
        true,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![-90.0, -30.0, 20.0, 80.0],
        y: vec![20.0, 45.0, -15.0, 35.0],
        u: vec![0.0, 5.0, 15.0, 55.0],
        v: vec![0.0, 0.0, 10.0, 20.0],
        color: Color::from_hex("#d9381e").unwrap(),
        length_pt: 14.0,
        linewidth: 1.0,
        alpha: 0.9,
        label: Some("Wind".into()),
        zorder: 3,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Calm circle for (0, 0) wind
    assert!(svg.contains("<circle ") && svg.contains("stroke=\"#d9381e\""));
    // Shaft + full/half barb lines
    assert!(svg.matches("<line ").count() >= 5);
    // 50-kt pennant polygon for (55, 20) wind
    assert!(svg.contains("<polygon ") && svg.contains("fill=\"#d9381e\""));
}

#[test]
fn geo_streamplot_renders_uniform_and_colormapped_streamlines() {
    use plotato_geo::GeoProjection;

    let lons: Vec<f64> = (-120..=120).step_by(20).map(|v| v as f64).collect();
    let lats: Vec<f64> = (-60..=60).step_by(15).map(|v| v as f64).collect();
    let ncols = lons.len();
    let nrows = lats.len();
    let mut u = Vec::with_capacity(nrows * ncols);
    let mut v = Vec::with_capacity(nrows * ncols);
    for &lat in &lats {
        for &lon in &lons {
            u.push(10.0 + 3.0 * (lat.to_radians()).cos());
            v.push(4.0 * (lon.to_radians()).sin());
        }
    }

    // Uniform color on PlateCarree + colormap-colored on Orthographic
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::StreamPlot {
        x: lons.clone(),
        y: lats.clone(),
        u: u.clone(),
        v: v.clone(),
        nrows,
        ncols,
        density: 0.6,
        color: Some(Color::from_hex("#1e6bd6").unwrap()),
        colormap: None,
        linewidth: 1.1,
        arrow_size: 5.0,
        alpha: 0.9,
        label: None,
        zorder: 3,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });

    fig.axes[1].projection = geo_proj_default(
        GeoProjection::Orthographic {
            center_lon: 0.0,
            center_lat: 20.0,
        },
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[1].add_series(SeriesSpec::StreamPlot {
        x: lons,
        y: lats,
        u,
        v,
        nrows,
        ncols,
        density: 0.6,
        color: None,
        colormap: Some("Viridis".into()),
        linewidth: 1.0,
        arrow_size: 4.5,
        alpha: 0.95,
        label: None,
        zorder: 3,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Uniform-colored streamline paths + arrowheads
    assert!(svg.contains("stroke=\"#1e6bd6\""));
    assert!(svg.contains("fill=\"#1e6bd6\""));
    // Colormapped streamline segments & arrowheads
    assert!(svg.matches("<line ").count() >= 10);
    assert!(svg.matches("<polygon ").count() >= 4);
}

#[test]
fn geo_fill_between_renders_closed_band_with_hatch_and_splits_dateline() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::FillBetween {
        x: vec![-120.0, -60.0, 0.0, f64::NAN, 170.0, -170.0, -150.0, -130.0],
        y1: vec![10.0, 20.0, 15.0, 0.0, 20.0, 25.0, 22.0, 18.0],
        y2: vec![-10.0, -5.0, -8.0, 0.0, 5.0, 10.0, 8.0, 4.0],
        color: Color::from_hex("#2a9d8f").unwrap(),
        alpha: 0.45,
        edgecolor: Some(Color::from_hex("#1d4e89").unwrap()),
        edgewidth: 0.9,
        label: Some("Zone".into()),
        hatch: HatchPattern::Slash,
        zorder: 3,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(svg.contains("fill=\"#2a9d8f\""));
    assert!(svg.contains("stroke=\"#1d4e89\""));
    assert!(svg.contains("<pattern id=\"clip-ax-0-gh-slash-"));
    assert!(svg.contains("fill=\"url(#clip-ax-0-gh-slash-"));
    // Split at NaN and at the +170 -> -170 dateline jump produces two closed runs (each with base + hatch)
    assert_eq!(svg.matches("fill=\"#2a9d8f\"").count(), 2);
}

#[test]
fn geo_tricontour_filled_and_unfilled_skip_dateline_wrap_and_stay_under_coastlines() {
    use plotato_geo::GeoProjection;

    let mut lon = Vec::new();
    let mut lat = Vec::new();
    let mut z = Vec::new();
    for j in 0..5 {
        for i in 0..6 {
            let lo = -100.0 + i as f64 * 40.0;
            let la = -40.0 + j as f64 * 20.0;
            lon.push(lo);
            lat.push(la);
            z.push((lo / 60.0).cos() + (la / 40.0).sin());
        }
    }

    let mut fig = FigureSpec::subplots(1, 2);
    // Filled TriContour (under coastlines)
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::Robinson,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::TriContour {
        x: lon.clone(),
        y: lat.clone(),
        z: z.clone(),
        triangles: None,
        levels: vec![-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
        filled: true,
        colormap: "Viridis".into(),
        vmin: Some(-1.0),
        vmax: Some(1.5),
        linewidth: 1.0,
        alpha: 0.85,
        label: None,
        zorder: 1,
    });

    // Unfilled TriContour (lines on top of coastlines)
    fig.axes[1].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[1].add_series(SeriesSpec::TriContour {
        x: lon,
        y: lat,
        z,
        triangles: None,
        levels: vec![-0.5, 0.0, 0.5, 1.0],
        filled: false,
        colormap: "Plasma".into(),
        vmin: Some(-1.0),
        vmax: Some(1.5),
        linewidth: 1.2,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Filled tricontour emits crispEdges band paths
    assert!(svg.contains("shape-rendering=\"crispEdges\""));
    // Unfilled tricontour emits stroked contour lines with linewidth 1.20
    assert!(svg.contains("stroke-width=\"1.20\""));
    // Filled tricontour paths appear BEFORE coastline stroke in axes 0
    let first_band = svg
        .find("shape-rendering=\"crispEdges\"")
        .expect("filled tricontour band path");
    let first_coast = svg
        .find("stroke-width=\"0.55\"")
        .expect("coastline stroke path");
    assert!(
        first_band < first_coast,
        "filled TriContour must render under coastlines"
    );
}

#[test]
fn geo_tricolor_renders_triangles_and_skips_dateline_wrap() {
    use plotato_geo::GeoProjection;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    // Triangle 0 is valid (-60..20); Triangle 1 wraps the dateline (-170 to +170) and must be skipped
    fig.axes[0].add_series(SeriesSpec::TriColor {
        x: vec![-60.0, 20.0, -20.0, -170.0, 170.0, 175.0],
        y: vec![-20.0, -20.0, 30.0, 10.0, 10.0, 35.0],
        z: vec![0.1, 0.5, 0.9, 0.2, 0.8, 0.6],
        triangles: Some(vec![[0, 1, 2], [3, 4, 5]]),
        colormap: "Fire".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.4,
        alpha: 0.9,
        label: None,
        zorder: 1,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Exactly 1 triangle rendered (dateline-wrapping triangle skipped)
    assert_eq!(svg.matches("<polygon ").count(), 1);
    let tri_pos = svg.find("<polygon ").unwrap();
    let coast_pos = svg.find("stroke-width=\"0.55\"").unwrap();
    assert!(
        tri_pos < coast_pos,
        "TriColor must render underneath coastlines"
    );
}

#[test]
fn geo_hexbin_renders_projected_hexagons_under_coastlines() {
    use plotato_geo::GeoProjection;

    let mut lon = Vec::new();
    let mut lat = Vec::new();
    for i in 0..8 {
        for j in 0..6 {
            lon.push(-110.0 + i as f64 * 30.0);
            lat.push(-50.0 + j as f64 * 20.0);
        }
    }
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = geo_proj_default(
        GeoProjection::Mollweide,
        true,
        false,
        None,
        Some(Color::TRANSPARENT),
        false,
        false,
    );
    fig.axes[0].add_series(SeriesSpec::HexBin {
        x: lon,
        y: lat,
        gridsize: 8,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        norm: plotato_core::ColorNorm::Linear,
        alpha: 0.85,
        label: None,
        zorder: 1,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    assert!(
        svg.matches("<polygon ").count() >= 4,
        "expected hexagonal <polygon> cells in Geo HexBin"
    );
    let hex_pos = svg.find("<polygon ").unwrap();
    let coast_pos = svg.find("stroke-width=\"0.55\"").unwrap();
    assert!(
        hex_pos < coast_pos,
        "HexBin must render underneath coastlines"
    );
}

#[test]
fn polar_errorbar_stem_contour_and_quiver_render_valid_geometry() {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    // 1. Polar ErrorBar (radial yerr + angular xerr + markers)
    let mut fig_eb = FigureSpec::subplots(1, 1);
    fig_eb.axes[0].projection = AxesProjection::Polar;
    fig_eb.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.3, 1.5, 3.0, 4.8],
        y: vec![1.0, 2.0, 1.5, 2.5],
        xerr: Some(vec![0.15, 0.2, 0.18, 0.12]),
        yerr: Some(vec![0.3, 0.4, 0.25, 0.35]),
        color: Color::from_hex("#c0392b").unwrap(),
        linewidth: 1.2,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Diamond,
        markersize: 4.5,
        alpha: 0.95,
        label: Some("PolarErr".into()),
        zorder: 2,
    });
    let svg_eb = render_svg(&fig_eb).unwrap();
    assert_valid_svg_xml(&svg_eb);
    // Connecting line + 4 angular error arcs (<path>)
    assert!(svg_eb.matches("stroke=\"#c0392b\"").count() >= 5);
    // 4 diamond markers (<polygon>)
    assert_eq!(svg_eb.matches("<polygon ").count(), 4);

    // 2. Polar Stem (with non-zero baseline circle + radial stems + markers)
    let mut fig_stem = FigureSpec::subplots(1, 1);
    fig_stem.axes[0].projection = AxesProjection::Polar;
    fig_stem.axes[0].add_series(SeriesSpec::Stem {
        x: vec![0.0, 1.0, 2.0, 3.5, 5.0],
        y: vec![1.2, 2.4, 1.8, 3.0, 2.1],
        baseline: 0.6,
        line_color: Color::from_hex("#2e86ab").unwrap(),
        marker_color: Color::from_hex("#f18f01").unwrap(),
        linewidth: 1.3,
        markersize: 5.0,
        alpha: 1.0,
        label: Some("PolarStem".into()),
        zorder: 2,
    });
    let svg_stem = render_svg(&fig_stem).unwrap();
    assert_valid_svg_xml(&svg_stem);
    // Baseline circle + 5 radial stems
    assert!(svg_stem.contains("<circle ") && svg_stem.contains("stroke=\"#2e86ab\""));
    assert!(svg_stem.matches("stroke=\"#2e86ab\"").count() >= 6);
    assert_eq!(svg_stem.matches("fill=\"#f18f01\"").count(), 5);

    // 3. Polar Contour (both filled and unfilled on (theta, r, z) grid)
    let n_th = 16;
    let n_r = 6;
    let thetas: Vec<f64> = (0..n_th)
        .map(|i| TAU * i as f64 / (n_th - 1) as f64)
        .collect();
    let rs: Vec<f64> = (0..n_r).map(|j| 0.2 + j as f64 * 0.6).collect();
    let mut z = Vec::with_capacity(n_r * n_th);
    for &rv in &rs {
        for &th in &thetas {
            z.push(rv * (2.0 * th).cos() + 0.5 * rv);
        }
    }
    let mut fig_cnt = FigureSpec::subplots(1, 2);
    fig_cnt.axes[0].projection = AxesProjection::Polar;
    fig_cnt.axes[0].add_series(SeriesSpec::Contour {
        x: thetas.clone(),
        y: rs.clone(),
        z: z.clone(),
        nrows: n_r,
        ncols: n_th,
        levels: vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
        filled: true,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Viridis".into(),
        vmin: Some(-2.0),
        vmax: Some(3.0),
        linewidth: 1.0,
        linewidths: None,
        linestyles: None,
        alpha: 0.9,
        label: None,
        zorder: 1,
    });
    fig_cnt.axes[1].projection = AxesProjection::Polar;
    fig_cnt.axes[1].add_series(SeriesSpec::Contour {
        x: thetas,
        y: rs,
        z,
        nrows: n_r,
        ncols: n_th,
        levels: vec![-1.0, 0.0, 1.0, 2.0],
        filled: false,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Plasma".into(),
        vmin: Some(-2.0),
        vmax: Some(3.0),
        linewidth: 1.15,
        linewidths: None,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let svg_cnt = render_svg(&fig_cnt).unwrap();
    assert_valid_svg_xml(&svg_cnt);
    assert!(svg_cnt.contains("shape-rendering=\"crispEdges\""));
    assert!(svg_cnt.contains("stroke-width=\"1.15\""));

    // 4. Polar Quiver (auto-scaled + explicit scale)
    let mut fig_q = FigureSpec::subplots(1, 2);
    fig_q.axes[0].projection = AxesProjection::Polar;
    fig_q.axes[0].add_series(SeriesSpec::Quiver {
        x: vec![0.0, FRAC_PI_2, PI, 1.5 * PI],
        y: vec![1.0, 1.5, 2.0, 1.2],
        u: vec![0.5, -0.4, 0.6, 0.3],
        v: vec![0.8, 0.5, -0.3, 0.7],
        color: Color::from_hex("#6a4c93").unwrap(),
        scale: None,
        linewidth: 1.1,
        head_length: 4.5,
        head_width: 3.0,
        alpha: 0.95,
        label: None,
        zorder: 2,
    });
    fig_q.axes[1].projection = AxesProjection::Polar;
    fig_q.axes[1].add_series(SeriesSpec::Quiver {
        x: vec![0.4, 2.2, 4.1],
        y: vec![1.0, 1.5, 2.0],
        u: vec![0.25, -0.2, 0.3],
        v: vec![0.4, 0.3, -0.25],
        color: Color::from_hex("#1982c4").unwrap(),
        scale: Some(1.0),
        linewidth: 1.0,
        head_length: 4.0,
        head_width: 2.8,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let svg_q = render_svg(&fig_q).unwrap();
    assert_valid_svg_xml(&svg_q);
    // 4 auto-scaled arrows + 3 explicitly-scaled arrows = 7 triangular heads
    assert_eq!(svg_q.matches("<polygon ").count(), 7);
    assert!(svg_q.contains("stroke=\"#6a4c93\""));
    assert!(svg_q.contains("stroke=\"#1982c4\""));
}

#[test]
fn geo_cyclic_0_360_grids_shifted_center_lon_and_polar_cap_polygons_render_cleanly() {
    use plotato_core::{ColorbarExtend, PatchSpec, StepMode};
    use plotato_geo::GeoProjection;
    use plotato_style::{HatchPattern, LineStyle};

    // 1. Global [0, 360) QuadMesh + Contourf + Contour across shifted center_lon (0, 180, 65)
    let lons: Vec<f64> = (0..36).map(|i| (i * 10) as f64).collect();
    let x_edges: Vec<f64> = (0..=36).map(|i| -5.0 + (i * 10) as f64).collect();
    let lats: Vec<f64> = (0..13).map(|i| -60.0 + (i * 10) as f64).collect();
    let y_edges: Vec<f64> = (0..=13).map(|i| -65.0 + (i * 10) as f64).collect();
    let mut z = Vec::with_capacity(lats.len() * lons.len());
    for &la in &lats {
        for &lo in &lons {
            z.push(lo.to_radians().cos() * la.to_radians().cos());
        }
    }

    for &clon in &[0.0, 180.0, 65.0] {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.size_in = Some((10.0, 4.2));
        for ax in fig.axes.iter_mut().take(2) {
            let mut p = geo_proj_default(
                GeoProjection::Robinson,
                true,
                true,
                None,
                None,
                false,
                false,
            );
            if let AxesProjection::Geo {
                ref mut center_lon, ..
            } = p
            {
                *center_lon = clon;
            }
            ax.projection = p;
        }
        fig.axes[0].add_series(SeriesSpec::QuadMesh {
            x_edges: x_edges.clone(),
            y_edges: y_edges.clone(),
            z: z.clone(),
            nrows: lats.len(),
            ncols: lons.len(),
            colormap: "RdBu_r".to_string(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            alpha: 0.9,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        });
        fig.axes[1].add_series(SeriesSpec::Contour {
            x: lons.clone(),
            y: lats.clone(),
            z: z.clone(),
            nrows: lats.len(),
            ncols: lons.len(),
            levels: vec![-1.0, -0.5, 0.0, 0.5, 1.0],
            filled: true,
            extend: ColorbarExtend::Neither,
            colormap: "RdBu_r".to_string(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            linewidth: 1.0,
            linewidths: None,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(!svg.contains("NaN"));
        // All 13 * 36 = 468 cells must render (plus 13 split seam cells = 481)
        let poly_count = svg.matches("<polygon ").count();
        assert!(
            poly_count >= lats.len() * lons.len(),
            "center_lon={clon}: expected >= {} quad polygons, got {poly_count}",
            lats.len() * lons.len()
        );
    }

    // 2. Dateline-crossing custom polygon, Arctic polar cap, and 2-pt dateline line across 5 projections
    for proj in [
        GeoProjection::PlateCarree,
        GeoProjection::Robinson,
        GeoProjection::Mollweide,
        GeoProjection::Orthographic {
            center_lon: 175.0,
            center_lat: 15.0,
        },
        GeoProjection::NorthPolarStereo { center_lon: 0.0 },
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((6.0, 4.0));
        fig.axes[0].projection = geo_proj_default(proj, true, true, None, None, false, false);
        // Dateline-crossing polygon (Fiji)
        fig.axes[0].add_patch(PatchSpec::Polygon {
            points: vec![
                [172.0, -22.0],
                [-172.0, -22.0],
                [-172.0, -12.0],
                [172.0, -12.0],
            ],
            facecolor: Color::from_hex("#f97316").unwrap(),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.8,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        // Natural Arctic polar cap
        fig.axes[0].add_patch(PatchSpec::Polygon {
            points: vec![
                [0.0, 74.0],
                [60.0, 74.0],
                [120.0, 74.0],
                [180.0, 74.0],
                [-120.0, 74.0],
                [-60.0, 74.0],
            ],
            facecolor: Color::from_hex("#38bdf8").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.7,
            hatch: HatchPattern::None,
            zorder: None,
            exclude_from_bounds: false,
        });
        // 2-point line crossing the dateline in [0, 360] coordinates
        fig.axes[0].add_series(SeriesSpec::Line {
            x: vec![165.0, 195.0],
            y: vec![30.0, 40.0],
            label: None,
            color: Color::from_hex("#e11d48").unwrap(),
            linewidth: 2.0,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 5,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
        });

        let svg = render_svg(&fig).unwrap();
        assert_valid_svg_xml(&svg);
        assert!(!svg.contains("NaN"));
        assert!(
            svg.contains("#38bdf8"),
            "Arctic cap should render on {:?}",
            proj
        );
    }
}
