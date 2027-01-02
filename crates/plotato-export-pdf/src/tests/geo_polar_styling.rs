use super::*;

#[test]
fn geo_barbs_renders_valid_pdf() {
    use plotato_geo::GeoProjection;
    let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
    let mut fig = make_geo_fig(GeoProjection::Robinson, true);
    fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![-120.0, -60.0, 0.0, 60.0, 120.0, 30.0],
        y: vec![40.0, 20.0, 0.0, -25.0, 50.0, -10.0],
        // Calm, 5 kt half, 10 kt full, 65 kt pennant+full+half, extreme capped (units <= 200), NaN
        u: vec![0.0, 5.0, 0.0, 50.0, 1.0e9, f64::NAN],
        v: vec![0.0, 0.0, 10.0, 40.0, 0.0, 15.0],
        color: Color::from_hex("#1e293b").unwrap(),
        length_pt: 14.0,
        linewidth: 0.9,
        alpha: 0.95,
        label: Some("Wind Barbs".into()),
        zorder: 2,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    let pdf = render_pdf(&fig).expect("geo Barbs PDF should render");
    assert_valid_pdf_17(&pdf);
    assert_ne!(pdf, base, "geo Barbs must emit visible PDF content");
}

#[test]
fn geo_streamplot_renders_valid_pdf() {
    use plotato_geo::GeoProjection;
    let nx = 10usize;
    let ny = 6usize;
    let xs: Vec<f64> = (0..nx)
        .map(|c| -150.0 + 300.0 * c as f64 / (nx - 1) as f64)
        .collect();
    let ys: Vec<f64> = (0..ny)
        .map(|r| -60.0 + 120.0 * r as f64 / (ny - 1) as f64)
        .collect();
    let mut u = Vec::with_capacity(nx * ny);
    let mut v = Vec::with_capacity(nx * ny);
    for &lat in &ys {
        for &lon in &xs {
            u.push(10.0 + 5.0 * (lat.to_radians()).cos());
            v.push(4.0 * (lon.to_radians()).sin());
        }
    }

    // Uniform color on Robinson
    let base_rob = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
    let mut fig_u = make_geo_fig(GeoProjection::Robinson, true);
    fig_u.axes[0].add_series(SeriesSpec::StreamPlot {
        x: xs.clone(),
        y: ys.clone(),
        u: u.clone(),
        v: v.clone(),
        nrows: ny,
        ncols: nx,
        density: 1.0,
        color: Some(Color::from_hex("#1d4ed8").unwrap()),
        colormap: None,
        linewidth: 1.0,
        arrow_size: 4.5,
        alpha: 0.9,
        label: Some("Uniform Flow".into()),
        zorder: 2,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });
    let pdf_u = render_pdf(&fig_u).expect("geo uniform StreamPlot PDF should render");
    assert_valid_pdf_17(&pdf_u);
    assert_ne!(pdf_u, base_rob);

    // Speed-colormapped on Orthographic
    let ortho = GeoProjection::Orthographic {
        center_lon: -20.0,
        center_lat: 25.0,
    };
    let base_ortho = render_pdf(&make_geo_fig(ortho, true)).unwrap();
    let mut fig_c = make_geo_fig(ortho, true);
    fig_c.axes[0].add_series(SeriesSpec::StreamPlot {
        x: xs,
        y: ys,
        u,
        v,
        nrows: ny,
        ncols: nx,
        density: 1.0,
        color: None,
        colormap: Some("Viridis".into()),
        linewidth: 1.1,
        arrow_size: 4.5,
        alpha: 0.9,
        label: Some("Colormapped Flow".into()),
        zorder: 2,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        density_y: None,
        linewidth_field: None,
    });
    let pdf_c = render_pdf(&fig_c).expect("geo colormapped StreamPlot PDF should render");
    assert_valid_pdf_17(&pdf_c);
    assert_ne!(pdf_c, base_ortho);
}

#[test]
fn geo_fill_between_renders_valid_pdf() {
    use plotato_geo::GeoProjection;
    let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
    let mut fig = make_geo_fig(GeoProjection::Robinson, true);
    // Band spanning across the dateline jump (+170 -> -170) to test dateline splitting
    fig.axes[0].add_series(SeriesSpec::FillBetween {
        x: vec![-120.0, -60.0, 0.0, 60.0, 120.0, 170.0, -170.0, -140.0],
        y1: vec![15.0, 20.0, 18.0, 22.0, 16.0, 14.0, 14.0, 15.0],
        y2: vec![-15.0, -10.0, -12.0, -8.0, -14.0, -16.0, -16.0, -15.0],
        color: Color::from_hex("#2563eb").unwrap(),
        alpha: 0.4,
        edgecolor: Some(Color::from_hex("#1e3a8a").unwrap()),
        edgewidth: 0.8,
        label: Some("ITCZ Band".into()),
        hatch: HatchPattern::Slash,
        zorder: 2,
    });
    let pdf = render_pdf(&fig).expect("geo FillBetween PDF should render");
    assert_valid_pdf_17(&pdf);
    assert_ne!(pdf, base, "geo FillBetween must emit visible PDF content");
}

#[test]
fn geo_tricontour_filled_and_unfilled_render_valid_pdf() {
    use plotato_geo::GeoProjection;
    let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
    // Scattered lon/lat points plus a pair near dateline
    let lon: Vec<f64> = vec![
        -165.0, -110.0, -50.0, 10.0, 70.0, 130.0, 165.0, -140.0, -80.0, -20.0, 40.0, 100.0, 150.0,
        -100.0, 0.0, 100.0,
    ];
    let lat: Vec<f64> = vec![
        -40.0, -35.0, -45.0, -30.0, -40.0, -35.0, -42.0, 10.0, 15.0, 5.0, 12.0, 8.0, 18.0, 55.0,
        60.0, 50.0,
    ];
    let z: Vec<f64> = lon
        .iter()
        .zip(&lat)
        .map(|(&lo, &la)| (lo.to_radians()).cos() * (la.to_radians()).cos())
        .collect();

    // Filled TriContour (auto-Delaunay fallback, drawn beneath land)
    let mut fig_f = make_geo_fig(GeoProjection::Robinson, true);
    fig_f.axes[0].add_series(SeriesSpec::TriContour {
        x: lon.clone(),
        y: lat.clone(),
        z: z.clone(),
        triangles: None,
        levels: vec![-0.6, -0.2, 0.2, 0.6],
        filled: true,
        colormap: "Viridis".into(),
        vmin: Some(-1.0),
        vmax: Some(1.0),
        linewidth: 0.8,
        alpha: 0.85,
        label: Some("TriContour Filled".into()),
        zorder: 1,
    });
    let pdf_f = render_pdf(&fig_f).expect("geo filled TriContour PDF should render");
    assert_valid_pdf_17(&pdf_f);
    assert_ne!(pdf_f, base);

    // Unfilled TriContour lines with explicit dateline-spanning triangle skipped
    let mut fig_l = make_geo_fig(GeoProjection::Robinson, true);
    fig_l.axes[0].add_series(SeriesSpec::TriContour {
        x: lon,
        y: lat,
        z,
        triangles: None,
        levels: vec![-0.5, 0.0, 0.5],
        filled: false,
        colormap: "Fire".into(),
        vmin: Some(-1.0),
        vmax: Some(1.0),
        linewidth: 1.0,
        alpha: 1.0,
        label: Some("TriContour Lines".into()),
        zorder: 2,
    });
    let pdf_l = render_pdf(&fig_l).expect("geo unfilled TriContour PDF should render");
    assert_valid_pdf_17(&pdf_l);
    assert_ne!(pdf_l, base);
    assert_ne!(pdf_f, pdf_l);
}

#[test]
fn geo_tricolor_renders_valid_pdf() {
    use plotato_geo::GeoProjection;
    let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
    let lon = vec![-170.0, -90.0, -10.0, 70.0, 170.0, -130.0, 0.0, 130.0];
    let lat = vec![-30.0, -25.0, -35.0, -20.0, -30.0, 35.0, 45.0, 30.0];
    let z = vec![0.1, 0.3, 0.5, 0.8, 0.2, 0.6, 0.9, 0.4];

    let mut fig = make_geo_fig(GeoProjection::Robinson, true);
    fig.axes[0].add_series(SeriesSpec::TriColor {
        x: lon,
        y: lat,
        z,
        triangles: None,
        colormap: "Plasma".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        edgecolor: Some(Color::from_hex("#334155").unwrap()),
        edgewidth: 0.4,
        alpha: 0.9,
        label: Some("TriColor".into()),
        zorder: 1,
    });
    let pdf = render_pdf(&fig).expect("geo TriColor PDF should render");
    assert_valid_pdf_17(&pdf);
    assert_ne!(pdf, base, "geo TriColor must emit visible PDF content");
}

#[test]
fn geo_hexbin_renders_valid_pdf() {
    use plotato_geo::GeoProjection;
    let base = render_pdf(&make_geo_fig(GeoProjection::Robinson, true)).unwrap();
    let mut lon = Vec::with_capacity(120);
    let mut lat = Vec::with_capacity(120);
    for i in 0..120usize {
        let t = i as f64;
        lon.push(-140.0 + ((t * 37.0) % 280.0));
        lat.push(-55.0 + ((t * 23.0) % 110.0));
    }

    let mut fig = make_geo_fig(GeoProjection::Robinson, true);
    fig.axes[0].add_series(SeriesSpec::HexBin {
        x: lon,
        y: lat,
        gridsize: 12,
        colormap: "Inferno".into(),
        vmin: None,
        vmax: None,
        norm: plotato_core::ColorNorm::Linear,
        alpha: 0.85,
        label: Some("Geo HexBin".into()),
        zorder: 1,
    });
    let pdf = render_pdf(&fig).expect("geo HexBin PDF should render");
    assert_valid_pdf_17(&pdf);
    assert_ne!(pdf, base, "geo HexBin must emit visible PDF content");
}

#[test]
fn polar_errorbar_renders_valid_pdf() {
    use std::f64::consts::{PI, TAU};
    let base = render_pdf(&make_polar_fig()).unwrap();
    let mut fig = make_polar_fig();
    fig.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.0, 0.25 * TAU, 0.5 * TAU, 0.75 * TAU],
        y: vec![1.2, 1.8, 1.5, 2.1],
        xerr: Some(vec![0.18, 0.25, PI, 0.12]),
        yerr: Some(vec![0.25, 0.35, 0.20, 0.30]),
        color: Color::from_hex("#b91c1c").unwrap(),
        linewidth: 1.2,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.5,
        alpha: 0.95,
        label: Some("Polar ErrorBar".into()),
        zorder: 2,
    });
    let pdf = render_pdf(&fig).expect("polar ErrorBar PDF should render");
    assert_valid_pdf_17(&pdf);
    assert_ne!(pdf, base, "polar ErrorBar must emit visible PDF content");
}

#[test]
fn polar_stem_renders_valid_pdf() {
    use plotato_core::PolarConfig;
    use std::f64::consts::TAU;
    let base = render_pdf(&make_polar_fig()).unwrap();
    let mut fig = make_polar_fig();
    fig.axes[0].add_series(SeriesSpec::Stem {
        x: (0..8).map(|i| TAU * i as f64 / 8.0).collect(),
        y: vec![0.9, 1.4, 1.1, 1.9, 0.7, 1.6, 1.3, 1.8],
        baseline: 0.4,
        line_color: Color::from_hex("#1d4ed8").unwrap(),
        marker_color: Color::from_hex("#dc2626").unwrap(),
        linewidth: 1.2,
        markersize: 4.5,
        alpha: 0.95,
        label: Some("Polar Stem".into()),
        zorder: 2,
    });
    let pdf_full = render_pdf(&fig).expect("polar full-circle Stem PDF should render");
    assert_valid_pdf_17(&pdf_full);
    assert_ne!(pdf_full, base);

    // Partial sector stem baseline arc
    let mut fig_sec = make_polar_fig();
    fig_sec.axes[0].config.polar = PolarConfig {
        thetalim: Some((0.0, 180.0)),
        ..PolarConfig::default()
    };
    fig_sec.axes[0].add_series(SeriesSpec::Stem {
        x: vec![0.2, 0.8, 1.5, 2.2, 2.9],
        y: vec![1.0, 1.5, 1.2, 1.8, 1.1],
        baseline: 0.35,
        line_color: Color::from_hex("#0f766e").unwrap(),
        marker_color: Color::from_hex("#0f766e").unwrap(),
        linewidth: 1.0,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let pdf_sec = render_pdf(&fig_sec).expect("polar sector Stem PDF should render");
    assert_valid_pdf_17(&pdf_sec);
}

#[test]
fn polar_contour_extend_and_lines_render_valid_pdf() {
    use plotato_core::ColorbarExtend;
    use std::f64::consts::TAU;

    let n_th = 16usize;
    let n_r = 6usize;
    let thetas: Vec<f64> = (0..n_th)
        .map(|c| TAU * c as f64 / (n_th - 1) as f64)
        .collect();
    let rs: Vec<f64> = (0..n_r)
        .map(|r| 0.2 + 1.8 * r as f64 / (n_r - 1) as f64)
        .collect();
    let mut z = Vec::with_capacity(n_th * n_r);
    for &rv in &rs {
        for &th in &thetas {
            z.push(rv * (2.0 * th).cos());
        }
    }

    let make_polar_contour = |filled: bool, extend: ColorbarExtend| -> FigureSpec {
        let mut fig = make_polar_fig();
        fig.axes[0].add_series(SeriesSpec::Contour {
            x: thetas.clone(),
            y: rs.clone(),
            z: z.clone(),
            nrows: n_r,
            ncols: n_th,
            levels: vec![-1.0, -0.4, 0.0, 0.4, 1.0],
            filled,
            extend,
            colormap: "Viridis".into(),
            vmin: Some(-1.0),
            vmax: Some(1.0),
            linewidth: 0.9,
            linewidths: None,
            linestyles: None,
            alpha: 0.9,
            label: None,
            zorder: 1,
        });
        fig
    };

    let p_neither = render_pdf(&make_polar_contour(true, ColorbarExtend::Neither)).unwrap();
    let p_min = render_pdf(&make_polar_contour(true, ColorbarExtend::Min)).unwrap();
    let p_max = render_pdf(&make_polar_contour(true, ColorbarExtend::Max)).unwrap();
    let p_both = render_pdf(&make_polar_contour(true, ColorbarExtend::Both)).unwrap();
    for p in [&p_neither, &p_min, &p_max, &p_both] {
        assert_valid_pdf_17(p);
    }
    assert_ne!(
        p_neither, p_min,
        "polar contourf Min must differ from Neither"
    );
    assert_ne!(
        p_neither, p_max,
        "polar contourf Max must differ from Neither"
    );
    assert_ne!(p_min, p_both, "polar contourf Both must differ from Min");
    assert_ne!(p_max, p_both, "polar contourf Both must differ from Max");

    let p_lines = render_pdf(&make_polar_contour(false, ColorbarExtend::Neither)).unwrap();
    assert_valid_pdf_17(&p_lines);
    assert_ne!(p_lines, p_neither);
}

#[test]
fn polar_quiver_renders_valid_pdf() {
    use plotato_core::PolarConfig;
    use std::f64::consts::TAU;
    let base = render_pdf(&make_polar_fig()).unwrap();

    // Auto-scaled polar tangent basis (e_theta, e_r)
    let mut fig = make_polar_fig();
    let thetas: Vec<f64> = (0..8).map(|i| TAU * i as f64 / 8.0).collect();
    fig.axes[0].add_series(SeriesSpec::Quiver {
        x: thetas.clone(),
        y: vec![1.0; 8],
        u: vec![0.5, 0.4, 0.6, 0.3, 0.5, 0.4, 0.6, 0.3],
        v: vec![0.2, -0.1, 0.3, 0.1, -0.2, 0.2, 0.1, -0.1],
        color: Color::from_hex("#0f172a").unwrap(),
        scale: None,
        linewidth: 1.0,
        head_length: 4.5,
        head_width: 3.0,
        alpha: 0.95,
        label: Some("Polar Quiver".into()),
        zorder: 2,
    });
    let pdf_auto = render_pdf(&fig).expect("polar auto-scaled Quiver PDF should render");
    assert_valid_pdf_17(&pdf_auto);
    assert_ne!(pdf_auto, base);

    // Explicit scale + clockwise theta_dir
    let mut fig_cw = make_polar_fig();
    fig_cw.axes[0].config.polar = PolarConfig {
        theta0_deg: 90.0,
        theta_dir: -1.0,
        ..PolarConfig::default()
    };
    fig_cw.axes[0].add_series(SeriesSpec::Quiver {
        x: thetas,
        y: vec![1.2; 8],
        u: vec![0.4; 8],
        v: vec![0.3; 8],
        color: Color::from_hex("#2563eb").unwrap(),
        scale: Some(0.2),
        linewidth: 0.9,
        head_length: 4.0,
        head_width: 2.8,
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let pdf_cw = render_pdf(&fig_cw).expect("polar CW scaled Quiver PDF should render");
    assert_valid_pdf_17(&pdf_cw);
}

#[test]
fn tufte_spine_bounds_clip_pdf_spines_and_ticks_preserving_limits() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 5.0, 10.0], vec![0.0, 50.0, 100.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.config.xlim = Some((0.0, 10.0));
    ax.config.ylim = Some((0.0, 100.0));
    ax.config.xticks = Some(vec![0.0, 2.0, 5.0, 8.0, 10.0]);
    ax.config.yticks = Some(vec![0.0, 20.0, 50.0, 80.0, 100.0]);

    let pdf_full = render_pdf(&fig).expect("unclipped PDF should render");
    assert_valid_pdf_17(&pdf_full);

    let ax = fig.axes_mut(0).unwrap();
    ax.config.x_bounds = Some((2.0, 8.0));
    ax.config.y_bounds = Some((20.0, 80.0));

    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let al = &layout.axes[0];
    assert_eq!(al.x_bounds, (0.0, 10.0));
    assert_eq!(al.y_bounds, (0.0, 100.0));
    assert_eq!(al.spine_x_bounds, Some((2.0, 8.0)));
    assert_eq!(al.spine_y_bounds, Some((20.0, 80.0)));
    assert_eq!(al.x_ticks.major.len(), 3);
    assert_eq!(al.y_ticks.major.len(), 3);

    let pdf_clipped = render_pdf(&fig).expect("Tufte spine-clipped PDF should render");
    assert_valid_pdf_17(&pdf_clipped);
    assert_ne!(
        pdf_clipped, pdf_full,
        "spine-clipped PDF must differ from unclipped PDF"
    );
}

#[test]
fn custom_dash_capstyle_contour_linestyles_and_rounded_bbox_render_valid_pdf() {
    use plotato_core::ColorbarExtend;
    use plotato_style::{FontWeight, LineCap, LineStyle};

    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 0.5],
        label: None,
        color: Color::from_hex("#1d4e89").unwrap(),
        linewidth: 2.0,
        linestyle: LineStyle::Solid,
        dash_pattern: Some(vec![5.0, 2.5]),
        dash_offset: Some(1.5),
        capstyle: Some(LineCap::Square),
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 1,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    fig.axes[0].config.grid_linestyle = Some(LineStyle::Dotted);
    fig.axes[0].config.spine_linewidth = Some(1.4);
    fig.axes[0].add_annotation(AnnotationSpec {
        text: "Rounded PDF".into(),
        x: 1.0,
        y: 0.5,
        color: Some(Color::BLACK),
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: plotato_style::TextVAlign::Center,
        font_weight: FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::from_hex("#fff4d6").unwrap()),
        bbox_edgecolor: Some(Color::BLACK),
        bbox_pad: 3.0,
        bbox_radius_pt: Some(4.0),
        bbox_linewidth: Some(1.2),
        italic: false,
        clip_on: None,
        font_family: None,
    });
    fig.axes[1].series.push(SeriesSpec::Contour {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 1.5, 1.0, 1.5, 2.0],
        nrows: 3,
        ncols: 3,
        levels: vec![0.5, 1.0],
        filled: false,
        extend: ColorbarExtend::Neither,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.0,
        linewidths: None,
        linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed]),
        alpha: 1.0,
        label: None,
        zorder: 1,
    });

    let pdf_rounded = render_pdf(&fig).expect("custom dash + rounded bbox PDF should render");
    assert_valid_pdf_17(&pdf_rounded);

    // Removing bbox_radius_pt must change PDF output (proving rounded curve path was emitted)
    fig.axes[0].annotations[0].bbox_radius_pt = None;
    let pdf_sharp = render_pdf(&fig).expect("sharp bbox PDF should render");
    assert_valid_pdf_17(&pdf_sharp);
    assert_ne!(pdf_rounded, pdf_sharp);
}

#[test]
fn asymmetric_errorbar_distinct_capthick_odd_dash_and_per_spine_pdf() {
    use plotato_style::LineStyle;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![1.0, 2.0],
        y: vec![5.0, 6.0],
        xerr: None,
        yerr: Some(vec![0.8, 1.2]),
        xerr_low: None,
        yerr_low: Some(vec![3.0, 2.5]),
        color: Color::BLACK,
        ecolor: Some(Color::from_hex("#cc3300").unwrap()),
        linewidth: 1.5,
        elinewidth: Some(0.2),
        capsize: 4.0,
        capthick: Some(3.0),
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    fig.axes[0].config.spine_lw_left = Some(2.5);
    fig.axes[0].config.grid_linestyle_x = Some(LineStyle::Dashed);
    fig.axes[0].config.grid_linestyle_y = Some(LineStyle::Solid);

    let pdf_asym = render_pdf(&fig).expect("asymmetric errorbar PDF should render");
    assert_valid_pdf_17(&pdf_asym);

    if let SeriesSpec::ErrorBar {
        yerr_low, capthick, ..
    } = &mut fig.axes[0].series[0]
    {
        *yerr_low = None;
        *capthick = Some(0.2);
    }
    let pdf_sym = render_pdf(&fig).expect("symmetric errorbar PDF should render");
    assert_valid_pdf_17(&pdf_sym);
    assert_ne!(pdf_asym, pdf_sym);
}

#[test]
fn errorbar_pdf_connector_line_and_nan_one_sided_arm() {
    // 1. Connecting polyline between (0.3, 0.5) and (0.7, 0.5) when linewidth > 0
    let make_conn_fig = |lw: f64| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlim = Some((0.0, 1.0));
        fig.axes[0].config.ylim = Some((0.0, 1.0));
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![0.3, 0.7],
            y: vec![0.5, 0.5],
            xerr: None,
            yerr: Some(vec![0.1, 0.1]),
            xerr_low: None,
            yerr_low: None,
            color: Color::from_hex("#1d4e89").unwrap(),
            ecolor: Some(Color::from_hex("#cc3300").unwrap()),
            linewidth: lw,
            elinewidth: Some(1.0),
            capsize: 3.0,
            capthick: Some(1.0),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig
    };
    let pdf_with_line = render_pdf(&make_conn_fig(2.0)).unwrap();
    let pdf_no_line = render_pdf(&make_conn_fig(0.0)).unwrap();
    assert_valid_pdf_17(&pdf_with_line);
    assert_valid_pdf_17(&pdf_no_line);
    assert_ne!(
        pdf_with_line, pdf_no_line,
        "PDF ErrorBar with linewidth > 0 must emit connecting polyline"
    );

    // NaN-splitting connector line
    let mut fig_nan_conn = FigureSpec::subplots(1, 1);
    fig_nan_conn.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![0.1, 0.3, f64::NAN, 0.7, 0.9],
        y: vec![0.5, 0.5, f64::NAN, 0.5, 0.5],
        xerr: None,
        yerr: Some(vec![0.1, 0.1, f64::NAN, 0.1, 0.1]),
        xerr_low: None,
        yerr_low: None,
        color: Color::BLACK,
        ecolor: None,
        linewidth: 1.5,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 3.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    assert_valid_pdf_17(&render_pdf(&fig_nan_conn).unwrap());

    // 2. One-sided NaN yerr_low=[NaN] vs symmetric yerr_low=None vs lower-only yerr=[NaN]
    let make_one_sided = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.xlim = Some((0.0, 1.0));
        fig.axes[0].config.ylim = Some((0.0, 1.0));
        fig.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![0.5],
            y: vec![0.5],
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
    let pdf_sym = render_pdf(&make_one_sided(Some(vec![0.4]), None)).unwrap();
    let pdf_up = render_pdf(&make_one_sided(Some(vec![0.4]), Some(vec![f64::NAN]))).unwrap();
    let pdf_dn = render_pdf(&make_one_sided(Some(vec![f64::NAN]), Some(vec![0.2]))).unwrap();
    assert_valid_pdf_17(&pdf_sym);
    assert_valid_pdf_17(&pdf_up);
    assert_valid_pdf_17(&pdf_dn);
    assert_ne!(
        pdf_up, pdf_sym,
        "yerr_low=Some([NaN]) must not mirror yerr in PDF"
    );
    assert_ne!(pdf_dn, pdf_sym);
    assert_ne!(pdf_dn, pdf_up);
}

#[test]
fn text_mode_plain_renders_dollars_literally_in_pdf() {
    let mut fig_plain = FigureSpec::subplots(1, 1)
        .with_text_mode(plotato_core::TextMode::Plain)
        .with_suptitle("Cost: $5 to $10");
    fig_plain
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_plain
        .axes_mut(0)
        .unwrap()
        .set_xlabel(r"Literal $\frac{a}{b}$");

    let mut fig_math = fig_plain.clone();
    fig_math.text_mode = plotato_core::TextMode::MathText;

    let pdf_plain = render_pdf(&fig_plain).unwrap();
    let pdf_math = render_pdf(&fig_math).unwrap();
    assert_valid_pdf_17(&pdf_plain);
    assert_valid_pdf_17(&pdf_math);
    assert_ne!(
        pdf_plain, pdf_math,
        "Plain mode PDF should differ from MathText PDF for strings containing `$...$`"
    );
}
