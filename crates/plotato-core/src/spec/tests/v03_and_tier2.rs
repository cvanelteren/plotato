use super::*;

#[test]
fn v03_insets_secondary_axes_abc_hatch_and_series_round_trip() {
    let mut fig = FigureSpec::subplots(2, 1).with_abc(AbcConfig {
        style: "(a)".to_string(),
        loc: AbcLocation::OuterLeft,
    });
    fig.grid.align_row_titles = true;
    let theme = fig.theme.clone();

    // Inset on axes 0
    let mut inset_ax = AxesSpec::new(200, fig.axes[0].cell);
    inset_ax.add_line(vec![0.1, 0.2], vec![1.0, 4.0], Some("Zoom"), &theme);
    fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.35, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });

    // Secondary axis + hatch on axes 0
    fig.axes[0].config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Top,
        tick_values: vec![0.0, 1.0, 2.0],
        tick_labels: vec!["0 K".into(), "100 K".into(), "200 K".into()],
        label: Some("Temperature".into()),
    });
    fig.axes[0].config.hatch = HatchPattern::Slash;

    // Hatched Bar & Patch
    fig.axes[0].add_series(SeriesSpec::Bar {
        positions: vec![0.0, 1.0],
        heights: vec![2.0, 3.0],
        bottoms: None,
        width: 0.6,
        horizontal: false,
        color: Color::BLACK,
        edgecolor: None,
        edgewidth: 0.6,
        alpha: 1.0,
        label: Some("Bars".into()),
        category_labels: None,
        hatch: HatchPattern::Cross,
        zorder: 0,
    });
    fig.axes[0].add_patch(PatchSpec::Rect {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
        facecolor: Color::WHITE,
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.6,
        alpha: 0.5,
        hatch: HatchPattern::Dots,
        zorder: None,
    });

    // Barbs, TriColor, TriContour
    fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![0.0, 1.0],
        y: vec![0.0, 1.0],
        u: vec![10.0, -5.0],
        v: vec![5.0, 10.0],
        color: Color::BLACK,
        length_pt: 12.0,
        linewidth: 0.8,
        alpha: 1.0,
        label: Some("Wind".into()),
        zorder: 1,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    fig.axes[1].add_series(SeriesSpec::TriColor {
        x: vec![0.0, 1.0, 0.0, 1.0],
        y: vec![0.0, 0.0, 1.0, 1.0],
        z: vec![0.0, 1.0, 1.0, 2.0],
        triangles: Some(vec![[0, 1, 2], [1, 3, 2]]),
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("TriField".into()),
        zorder: 0,
    });
    fig.axes[1].add_series(SeriesSpec::TriContour {
        x: vec![0.0, 1.0, 0.0, 1.0],
        y: vec![0.0, 0.0, 1.0, 1.0],
        z: vec![0.0, 1.0, 1.0, 2.0],
        triangles: None,
        levels: vec![0.5, 1.0, 1.5],
        filled: true,
        colormap: "Fire".into(),
        vmin: None,
        vmax: None,
        linewidth: 1.0,
        alpha: 0.9,
        label: Some("TriContours".into()),
        zorder: 1,
    });

    // Geo borders & rivers
    fig.axes[1].projection = AxesProjection::Geo {
        projection: GeoProjection::EqualEarth,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: true,
        show_rivers: true,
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

    fig.add_legend(
        GuideTarget::Axes(200),
        LegendLocation::UpperRight,
        None,
        None,
    );

    assert!(fig.validate().is_ok());
    assert!(fig.axes_ref_any(200).is_some());
    // Inset entry + Bars + Wind = 3
    assert_eq!(fig.axes[0].auto_legend_entries().len(), 3);
    assert_eq!(fig.axes[1].series[0].label(), Some("TriField"));
    assert_eq!(fig.axes[1].series[1].label(), Some("TriContours"));
    assert!(fig.axes[1].series[0].legend_entry().is_none());
    assert!(fig.axes[1].series[1].legend_entry().is_none());

    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(fig, decoded);
}

#[test]
fn v03_validation_errors_and_backward_compat_json() {
    // Validation errors for Barbs, TriColor, TriContour, InsetSpec, SecondaryAxisSpec
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].add_series(SeriesSpec::Barbs {
        x: vec![0.0, 1.0],
        y: vec![0.0, 1.0],
        u: vec![1.0],
        v: vec![1.0, 2.0],
        color: Color::BLACK,
        length_pt: 10.0,
        linewidth: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
        increments: None,
        flip_barb: None,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
    });
    assert!(matches!(
        fig.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    fig.axes[0].series.clear();
    fig.axes[0].add_series(SeriesSpec::TriColor {
        x: vec![0.0, 1.0, 0.0],
        y: vec![0.0, 0.0, 1.0],
        z: vec![0.0, 1.0, 2.0],
        triangles: Some(vec![[0, 1, 99]]),
        colormap: "Fire".into(),
        vmin: None,
        vmax: None,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

    fig.axes[0].series.clear();
    let cell0 = fig.axes[0].cell;
    fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.5, 0.5, 0.0, 0.2],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(AxesSpec::new(50, cell0)),
    });
    assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

    fig.axes[0].insets.clear();
    fig.axes[0].config.secondary_axes.push(SecondaryAxisSpec {
        side: Side::Right,
        tick_values: vec![1.0, 2.0],
        tick_labels: vec!["only_one".into()],
        label: None,
    });
    assert!(matches!(
        fig.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // Backward-compatible JSON deserialization when v0.3.0 fields are absent
    let mut fig_compat = FigureSpec::subplots(1, 1);
    fig_compat.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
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
        show_labels: false,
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
    fig_compat
        .add_bar(0, vec![0.0, 1.0], vec![1.0, 2.0], 0.5, Some("B"))
        .unwrap();
    fig_compat.axes[0].add_patch(PatchSpec::Rect {
        x: 0.0,
        y: 0.0,
        width: 1.0,
        height: 1.0,
        facecolor: Color::WHITE,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: None,
    });

    let mut val = serde_json::to_value(&fig_compat).unwrap();
    val["grid"]
        .as_object_mut()
        .unwrap()
        .remove("align_row_titles");
    let ax0 = val["axes"][0].as_object_mut().unwrap();
    ax0.remove("insets");
    ax0["config"]
        .as_object_mut()
        .unwrap()
        .remove("secondary_axes");
    ax0["config"].as_object_mut().unwrap().remove("hatch");
    ax0["projection"]["Geo"]
        .as_object_mut()
        .unwrap()
        .remove("show_borders");
    ax0["projection"]["Geo"]
        .as_object_mut()
        .unwrap()
        .remove("show_rivers");
    ax0["series"][0]["Bar"]
        .as_object_mut()
        .unwrap()
        .remove("hatch");
    ax0["patches"][0]["Rect"]
        .as_object_mut()
        .unwrap()
        .remove("hatch");

    let legacy_json = serde_json::to_string(&val).unwrap();
    let decoded = FigureSpec::from_json(&legacy_json).unwrap();
    assert_eq!(decoded, fig_compat);
}

#[test]
fn theme_override_and_custom_colormap_resolution_and_validation() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.theme_override = Some(ThemeOverride {
        font_size: Some(11.0),
        title_size: Some(13.0),
        spines_top: Some(false),
        spines_right: Some(false),
        axes_grid: Some(false),
        axes_grid_minor: Some(true),
        grid_minor_alpha: Some(0.22),
        colorbar_width_pt: Some(18.0),
        font_family: Some("Inter".to_string()),
        cycle: Some("ggplot".to_string()),
        ..Default::default()
    });
    let eff = fig.effective_theme();
    assert!((eff.font_size - 11.0).abs() < 1e-12);
    assert!((eff.title_size - 13.0).abs() < 1e-12);
    assert!(!eff.axes_spines.top);
    assert!(!eff.axes_spines.right);
    assert!(eff.axes_spines.left);
    assert!(!eff.axes_grid);
    assert!(eff.axes_grid_minor);
    assert!((eff.grid_minor_alpha - 0.22).abs() < 1e-6);
    assert!((eff.colorbar_width_in - 0.25).abs() < 1e-12);
    assert_eq!(eff.font_families[0], "Inter");
    assert_eq!(eff.cycle.name, "ggplot");

    // Custom colormap with _r reversal
    fig.custom_colormaps.insert(
        "MyCustom".to_string(),
        vec![[10, 20, 30, 255], [200, 210, 220, 255]],
    );
    let cm = fig.resolve_colormap("MyCustom").unwrap();
    assert_eq!(cm.lut[0], [10, 20, 30, 255]);
    assert_eq!(cm.lut[1], [200, 210, 220, 255]);
    let cm_r = fig.resolve_colormap("MyCustom_r").unwrap();
    assert_eq!(cm_r.lut[0], [200, 210, 220, 255]);
    assert_eq!(cm_r.lut[1], [10, 20, 30, 255]);

    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Right,
        "MyCustom_r",
        0.0,
        1.0,
        None,
    );
    assert!(fig.validate().is_ok());

    fig.add_colorbar(
        GuideTarget::Axes(0),
        Side::Bottom,
        "DoesNotExistCmap",
        0.0,
        1.0,
        None,
    );
    assert!(matches!(fig.validate(), Err(CoreError::Style(_))));
}

#[test]
fn tier2_geo_polar_taylor_and_specs_round_trip_and_compat() {
    let mut fig = FigureSpec::subplots(1, 3);

    // 1. Regional Geo with labels, lakes, and custom feature colors
    fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::LambertConformal {
            center_lon: -95.0,
            center_lat: 39.0,
            std_parallels: (33.0, 45.0),
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_rgba8(210, 230, 245, 255)),
        land_color: Some(Color::from_rgba8(240, 236, 224, 255)),
        show_borders: true,
        show_rivers: true,
        center_lon: -95.0,
        lonlim: Some((-130.0, -60.0)),
        latlim: Some((20.0, 55.0)),
        boundinglat: None,
        lon_step: Some(15.0),
        lat_step: Some(10.0),
        show_labels: true,
        show_lon_labels: Some(true),
        show_lat_labels: Some(true),
        dms: false,
        show_lakes: true,
        round_boundary: false,
        show_minor_graticules: Some(true),
        coast_color: Some(Color::BLACK),
        border_color: Some(Color::from_rgba8(120, 120, 120, 255)),
        river_color: Some(Color::from_rgba8(40, 110, 180, 255)),
        lake_color: Some(Color::from_rgba8(160, 200, 235, 255)),
        show_innerborders: true,
        innerborders_color: Some(Color::from_rgba8(128, 128, 128, 255)),
        lon_label_sides: Some(GeoLabelSides::BOTTOM_TOP),
        lat_label_sides: Some(GeoLabelSides::LEFT_RIGHT),
        rotate_labels: true,
        lon_lines: None,
        lat_lines: None,
    };

    // 2. Polar with PolarConfig + declarative locators/formatters
    fig.axes[1].projection = AxesProjection::Polar;
    fig.axes[1].config.polar = PolarConfig {
        theta0_deg: 90.0,
        theta_dir: -1.0,
        thetalim: Some((0.0, 180.0)),
        r0: Some(-10.0),
        r_label_pos_deg: 45.0,
        show_r_border: false,
        r_scale_log: false,
        theta_step_deg: Some(30.0),
        theta_label: Some("Azimuth".into()),
        r_label: Some("Gain (dB)".into()),
    };
    fig.axes[1].config.x_locator = Some(LocatorSpec::Multiple {
        base: 30.0,
        offset: 0.0,
    });
    fig.axes[1].config.x_formatter = Some(FormatterSpec::Degree {
        dms: false,
        is_lon: None,
    });

    // 3. Taylor Q1..=Q4 validation + new fields
    for q in 1..=4 {
        fig.axes[2].projection = AxesProjection::Taylor {
            quadrant: q,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![0.0, 0.5, 0.8, 0.9, 0.95, 0.99],
            theta_unit: Some("corr".into()),
            corr_label: Some("Correlation".into()),
        };
        assert!(
            fig.validate().is_ok(),
            "Taylor quadrant {q} should be valid"
        );
    }

    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(decoded, fig);

    // Invalid Taylor quadrants (0 and 5) fail validation
    for bad_q in [0_u8, 5_u8] {
        fig.axes[2].projection = AxesProjection::Taylor {
            quadrant: bad_q,
            std_max: None,
            ref_std: None,
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));
    }

    // Backward-compat JSON: strip all Tier 2 fields and verify defaults
    let mut compat = FigureSpec::subplots(1, 1);
    compat.axes[0].projection = AxesProjection::Taylor {
        quadrant: 2,
        std_max: Some(1.5),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: Vec::new(),
        theta_unit: None,
        corr_label: None,
    };
    compat.add_colorbar(GuideTarget::Axes(0), Side::Right, "Fire", 0.0, 1.0, None);
    let mut val = serde_json::to_value(&compat).unwrap();
    let cfg = val["axes"][0]["config"].as_object_mut().unwrap();
    cfg.remove("polar");
    cfg.remove("x_locator");
    cfg.remove("y_locator");
    cfg.remove("x_formatter");
    cfg.remove("y_formatter");
    let taylor = val["axes"][0]["projection"]["Taylor"]
        .as_object_mut()
        .unwrap();
    taylor.remove("corr_ticks");
    taylor.remove("theta_unit");
    taylor.remove("corr_label");
    let cb = val["guides"][0]["Colorbar"].as_object_mut().unwrap();
    cb.remove("locator");
    cb.remove("formatter");

    let legacy_json = serde_json::to_string(&val).unwrap();
    let decoded_compat = FigureSpec::from_json(&legacy_json).unwrap();
    assert_eq!(decoded_compat, compat);
    assert_eq!(decoded_compat.axes[0].config.polar, PolarConfig::default());
    assert!((decoded_compat.axes[0].config.polar.theta_dir - 1.0).abs() < 1e-12);
    assert!((decoded_compat.axes[0].config.polar.r_label_pos_deg - 22.5).abs() < 1e-12);
    assert!(decoded_compat.axes[0].config.polar.show_r_border);
}
