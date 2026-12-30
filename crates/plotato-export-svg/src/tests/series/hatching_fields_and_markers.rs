use super::*;

#[test]
fn hatch_patterns_all_seven_variants_on_series_and_patches() {
    use plotato_core::PatchSpec;

    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Bar with Slash + BackSlash
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![2.0, 3.0],
            bottoms: None,
            width: 0.4,
            horizontal: false,
            color: Color::rgb(0.2, 0.5, 0.8),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.8,
            label: Some("SlashBar".into()),
            category_labels: None,
            hatch: HatchPattern::Slash,
            zorder: 1,
        });
        ax0.add_series(SeriesSpec::Bar {
            positions: vec![0.45, 1.45],
            heights: vec![2.5, 1.5],
            bottoms: None,
            width: 0.4,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 1.0,
            label: Some("BackSlashBar".into()),
            category_labels: None,
            hatch: HatchPattern::BackSlash,
            zorder: 1,
        });
    }

    // 1: Histogram with Cross
    fig.axes_mut(1).unwrap().add_series(SeriesSpec::Histogram {
        values: vec![1.0, 1.5, 2.0, 2.1, 2.8, 3.2, 3.8],
        bins: 3,
        range: Some((1.0, 4.0)),
        density: false,
        cumulative: false,
        horizontal: false,
        color: Color::rgb(0.8, 0.4, 0.2),
        edgecolor: Some(Color::BLACK),
        alpha: 0.85,
        label: Some("CrossHist".into()),
        hatch: HatchPattern::Cross,
        zorder: 1,
    });

    // 2: BoxPlot with Plus + FillBetween with Horizontal
    {
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.add_series(SeriesSpec::BoxPlot {
            groups: vec![BoxGroupData {
                label: Some("G1".into()),
                values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            }],
            positions: vec![1.0],
            width: 0.5,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            color: Color::rgb(0.2, 0.7, 0.5),
            edgecolor: Color::BLACK,
            alpha: 0.7,
            label: Some("PlusBox".into()),
            hatch: HatchPattern::Plus,
            zorder: 2,
        });
        ax2.add_series(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0],
            y1: vec![1.5, 2.0, 1.8],
            y2: vec![0.5, 0.8, 0.6],
            color: Color::rgb(0.5, 0.5, 0.8),
            alpha: 0.3,
            edgecolor: Some(Color::rgb(0.1, 0.2, 0.6)),
            edgewidth: 0.6,
            label: Some("HorizFill".into()),
            hatch: HatchPattern::Horizontal,
            zorder: 1,
        });
    }

    // 3: Patches Rect (Vertical), Circle (Dots), Polygon (Slash), HSpan (Cross), VSpan (Plus)
    {
        let ax3 = fig.axes_mut(3).unwrap();
        ax3.add_patch(PatchSpec::HSpan {
            ymin: 1.0,
            ymax: 2.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::rgb(0.9, 0.7, 0.3),
            alpha: 0.25,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::Cross,
            linewidth: None,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::VSpan {
            xmin: 1.0,
            xmax: 2.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::rgb(0.3, 0.7, 0.9),
            alpha: 0.25,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::Plus,
            linewidth: None,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::Rect {
            x: 0.5,
            y: 0.5,
            width: 1.5,
            height: 1.0,
            facecolor: Color::rgb(0.4, 0.8, 0.5),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.8,
            hatch: HatchPattern::Vertical,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::Circle {
            cx: 3.0,
            cy: 2.5,
            radius: 0.6,
            facecolor: Color::rgb(0.8, 0.3, 0.5),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.8,
            hatch: HatchPattern::Dots,
            zorder: None,
        });
        ax3.add_patch(PatchSpec::Polygon {
            points: vec![[2.5, 0.5], [3.5, 0.5], [3.0, 1.5]],
            facecolor: Color::rgb(0.6, 0.4, 0.8),
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.7,
            alpha: 0.8,
            hatch: HatchPattern::Slash,
            zorder: None,
            exclude_from_bounds: false,
        });
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    for slug in [
        "hatch-slash-",
        "hatch-backslash-",
        "hatch-cross-",
        "hatch-plus-",
        "hatch-horiz-",
        "hatch-vert-",
        "hatch-dots-",
    ] {
        assert!(
            svg.contains(&format!("<pattern id=\"{slug}")),
            "missing {slug} pattern"
        );
        assert!(
            svg.contains(&format!("fill=\"url(#{slug}")),
            "missing {slug} usage"
        );
    }
}

#[test]
fn barbs_tricolor_and_tricontour_series() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = plotato_core::ShareMode::None;
    fig.grid.share_y = plotato_core::ShareMode::None;

    // 0: Barbs covering calm (0kt), half (5kt), full (10kt), pennant (50kt), combo (65kt)
    fig.axes_mut(0).unwrap().add_series(SeriesSpec::Barbs {
        x: vec![0.0, 1.0, 2.0, 3.0, 4.0],
        y: vec![0.0, 1.0, 2.0, 3.0, 4.0],
        u: vec![0.0, 5.0, 0.0, 50.0, 65.0],
        v: vec![0.0, 0.0, 10.0, 0.0, 0.0],
        color: Color::rgb(0.1, 0.2, 0.4),
        length_pt: 14.0,
        linewidth: 0.9,
        alpha: 0.95,
        label: Some("Wind".into()),
        zorder: 1,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });

    // 1: TriColor with Delaunay auto-triangulation + edgecolor
    fig.axes_mut(1).unwrap().add_series(SeriesSpec::TriColor {
        x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
        y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
        z: vec![0.0, 1.0, 1.5, 2.0, 3.0],
        triangles: None,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.4,
        alpha: 0.9,
        label: Some("TriDelaunay".into()),
        zorder: 1,
    });

    // 2: TriContour filled = true
    fig.axes_mut(2).unwrap().add_series(SeriesSpec::TriContour {
        x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
        y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
        z: vec![0.0, 1.0, 1.0, 2.0, 1.5],
        triangles: Some(vec![[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]]),
        levels: vec![0.0, 0.5, 1.0, 1.5, 2.0],
        filled: true,
        colormap: "Fire".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.0,
        alpha: 0.9,
        label: Some("TriFilled".into()),
        zorder: 1,
    });

    // 3: TriContour filled = false (lines)
    fig.axes_mut(3).unwrap().add_series(SeriesSpec::TriContour {
        x: vec![0.0, 1.0, 0.0, 1.0, 0.5],
        y: vec![0.0, 0.0, 1.0, 1.0, 0.5],
        z: vec![0.0, 1.0, 1.0, 2.0, 1.5],
        triangles: None,
        levels: vec![0.5, 1.0, 1.5],
        filled: false,
        colormap: "Plasma".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.2,
        alpha: 1.0,
        label: Some("TriLines".into()),
        zorder: 1,
    });

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Calm circle + pennant polygons + crispEdges bands + contour polylines
    assert!(svg.contains("<circle "));
    assert!(svg.contains("<polygon points="));
    assert!(svg.contains("shape-rendering=\"crispEdges\""));
    assert!(svg.contains("stroke-width=\"1.20\""));
}

#[test]
fn contourf_extend_modes_cartesian_geo_and_polar_svg() {
    use plotato_core::ColorbarExtend;
    use plotato_geo::GeoProjection;
    use std::f64::consts::TAU;

    let make_z = |nr: usize, nc: usize| -> Vec<f64> {
        let mut z = Vec::with_capacity(nr * nc);
        let denom = (nr * nc - 1) as f64;
        for r in 0..nr {
            for c in 0..nc {
                z.push(-1.0 + (r * nc + c) as f64 * (3.0 / denom));
            }
        }
        z
    };
    let levels = vec![0.25, 0.5, 0.75];

    let check_extend =
        |svg: &str, cmap: &plotato_style::Colormap, extend: ColorbarExtend, tag: &str| {
            let under_hex = format!("fill=\"{}\"", cmap.sample(0.0).to_svg_rgb());
            let over_hex = format!("fill=\"{}\"", cmap.sample(1.0).to_svg_rgb());
            let inner_lo_hex = format!("fill=\"{}\"", cmap.sample(0.25).to_svg_rgb());
            let inner_hi_hex = format!("fill=\"{}\"", cmap.sample(0.75).to_svg_rgb());
            assert!(
                svg.contains(&inner_lo_hex) && svg.contains(&inner_hi_hex),
                "{tag} ({extend:?}): expected inner contour bands"
            );
            let expect_under = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
            let expect_over = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
            assert_eq!(
                svg.contains(&under_hex),
                expect_under,
                "{tag} ({extend:?}): under-range band mismatch"
            );
            assert_eq!(
                svg.contains(&over_hex),
                expect_over,
                "{tag} ({extend:?}): over-range band mismatch"
            );
        };

    for extend in [
        ColorbarExtend::Neither,
        ColorbarExtend::Min,
        ColorbarExtend::Max,
        ColorbarExtend::Both,
    ] {
        // 1. Cartesian
        let mut fig_cart = FigureSpec::subplots(1, 1);
        fig_cart.axes[0].add_series(SeriesSpec::Contour {
            x: vec![0.0, 1.0, 2.0, 3.0],
            y: vec![0.0, 1.0, 2.0, 3.0],
            z: make_z(4, 4),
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
        let cmap = fig_cart.resolve_colormap("Viridis").unwrap();
        let svg_cart = render_svg(&fig_cart).unwrap();
        assert_valid_svg_xml(&svg_cart);
        check_extend(&svg_cart, &cmap, extend, "cartesian");

        // 2. Geo
        let mut fig_geo = FigureSpec::subplots(1, 1);
        fig_geo.axes[0].projection = AxesProjection::Geo {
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
        fig_geo.axes[0].add_series(SeriesSpec::Contour {
            x: vec![-90.0, -30.0, 30.0, 90.0],
            y: vec![-45.0, -15.0, 15.0, 45.0],
            z: make_z(4, 4),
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
        let svg_geo = render_svg(&fig_geo).unwrap();
        assert_valid_svg_xml(&svg_geo);
        check_extend(&svg_geo, &cmap, extend, "geo");

        // 3. Polar
        let n_th = 8usize;
        let n_r = 4usize;
        let thetas: Vec<f64> = (0..n_th)
            .map(|i| TAU * i as f64 / (n_th - 1) as f64)
            .collect();
        let rs: Vec<f64> = (0..n_r).map(|j| 0.5 + j as f64 * 0.5).collect();
        let mut fig_polar = FigureSpec::subplots(1, 1);
        fig_polar.axes[0].projection = AxesProjection::Polar;
        fig_polar.axes[0].add_series(SeriesSpec::Contour {
            x: thetas,
            y: rs,
            z: make_z(n_r, n_th),
            nrows: n_r,
            ncols: n_th,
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
        let svg_polar = render_svg(&fig_polar).unwrap();
        assert_valid_svg_xml(&svg_polar);
        check_extend(&svg_polar, &cmap, extend, "polar");
    }
}

#[test]
fn new_matplotlib_markers_and_filled_x_white_fill_black_edge_render_in_svg() {
    let mut fig = FigureSpec::subplots(1, 1);
    let shapes = [
        MarkerShape::XFilled,
        MarkerShape::PlusFilled,
        MarkerShape::TriangleRight,
        MarkerShape::TriangleLeft,
        MarkerShape::Pentagon,
        MarkerShape::Point,
        MarkerShape::Pixel,
        MarkerShape::TriDown,
        MarkerShape::TriUp,
        MarkerShape::TriLeft,
        MarkerShape::TriRight,
        MarkerShape::Octagon,
    ];
    for (i, shape) in shapes.iter().enumerate() {
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![1.0],
            sizes: vec![64.0],
            color: Color::WHITE,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: *shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.0,
            alpha: 1.0,
            label: None,
            zorder: 0,
            source_len: None,
            source_indices: None,
        });
    }
    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // XFilled with white fill + black edge must render a polygon with both white fill and black stroke
    assert!(
        svg.contains("fill=\"#ffffff\" stroke=\"#000000\" stroke-width=\"1.00\""),
        "expected filled marker with white fill and black edge stroke in SVG"
    );
}

#[test]
fn errorbar_nan_one_sided_arm_draws_only_finite_arm_and_cap() {
    let make_fig = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlim = Some((0.0, 2.0));
        fig.axes[0].config.ylim = Some((4.0, 6.0));
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![1.0],
            y: vec![5.0],
            xerr: None,
            yerr,
            xerr_low: None,
            yerr_low,
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#cc3300").unwrap()),
            linewidth: 0.0,
            elinewidth: Some(1.0),
            capsize: 4.0,
            capthick: Some(1.0),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig
    };
    let count_red_lines = |svg: &str| -> usize {
        svg.lines()
            .filter(|l| l.contains("<line ") && l.contains("stroke=\"#cc3300\""))
            .count()
    };

    // Symmetric (yerr_low=None): 1 stem + 2 caps = 3 lines
    let svg_sym = render_svg(&make_fig(Some(vec![0.4]), None)).unwrap();
    assert_eq!(count_red_lines(&svg_sym), 3);

    // Upper-only (yerr=[0.4], yerr_low=[NaN]): 1 upper stem + 1 upper cap = 2 lines
    let svg_up = render_svg(&make_fig(Some(vec![0.4]), Some(vec![f64::NAN]))).unwrap();
    assert_eq!(
        count_red_lines(&svg_up),
        2,
        "upper-only NaN errorbar must draw only 1 stem + 1 upper cap"
    );

    // Lower-only (yerr=[NaN], yerr_low=[0.2]): 1 lower stem + 1 lower cap = 2 lines
    let svg_dn = render_svg(&make_fig(Some(vec![f64::NAN]), Some(vec![0.2]))).unwrap();
    assert_eq!(
        count_red_lines(&svg_dn),
        2,
        "lower-only NaN errorbar must draw only 1 stem + 1 lower cap"
    );
}
