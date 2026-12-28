use super::*;

#[test]
fn validate_enforces_global_ids_grid_geometry_span_bounds_and_overflow() {
    // 1. Nested duplicate IDs (twin_x, twin_y, extra_twins, panels, insets) are rejected
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].twin_x = Some(Box::new(AxesSpec::new(
        1, // collides with top-level axes[1].id
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    )));
    assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

    fig.axes[0].twin_x = None;
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 28.0,
        pad_pt: 4.0,
        axes: Box::new(AxesSpec::new(
            0, // collides with host axes[0].id
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )),
        share: true,
    });
    assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

    fig.axes[0].panels.clear();
    fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.5, 0.5, 0.4, 0.4],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(AxesSpec::new(
            10,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        )),
    });
    fig.axes[1].extra_twins.push(AxesSpec::new(
        10, // collides with axes[0].insets[0].axes.id
        GridCell {
            row: 0,
            col: 1,
            rowspan: 1,
            colspan: 1,
        },
    ));
    assert!(matches!(fig.validate(), Err(CoreError::InvalidSpec(_))));

    // Unique nested IDs validate cleanly
    fig.axes[1].extra_twins[0].id = 11;
    assert!(fig.validate().is_ok());

    // 2. Finite positive grid ref_width_in, ref_aspect, width_ratios, height_ratios
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut f = FigureSpec::subplots(1, 2);
        f.grid.ref_width_in = bad;
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

        let mut f = FigureSpec::subplots(1, 2);
        f.grid.ref_aspect = bad;
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

        let mut f = FigureSpec::subplots(1, 2);
        f.grid.width_ratios[1] = bad;
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

        let mut f = FigureSpec::subplots(2, 1);
        f.grid.height_ratios[0] = bad;
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));
    }

    // 3. GuideTarget::GridSpan bounds validation
    for bad_target in [
        GuideTarget::GridSpan {
            row_start: 1,
            row_end: 0, // inverted
            col_start: 0,
            col_end: 0,
        },
        GuideTarget::GridSpan {
            row_start: 0,
            row_end: 2, // >= nrows (2)
            col_start: 0,
            col_end: 1,
        },
        GuideTarget::GridSpan {
            row_start: 0,
            row_end: 1,
            col_start: 1,
            col_end: 0, // inverted
        },
        GuideTarget::GridSpan {
            row_start: 0,
            row_end: 0,
            col_start: 0,
            col_end: 2, // >= ncols (2)
        },
    ] {
        let mut f = FigureSpec::subplots(2, 2);
        f.add_legend(bad_target, LegendLocation::UpperRight, None, None);
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));
    }
    let mut ok_span = FigureSpec::subplots(2, 2);
    ok_span.add_legend(
        GuideTarget::GridSpan {
            row_start: 0,
            row_end: 1,
            col_start: 0,
            col_end: 1,
        },
        LegendLocation::UpperRight,
        None,
        None,
    );
    assert!(ok_span.validate().is_ok());

    // 4. Overflow-safe cell spans and nrows*ncols checks
    let mut cell_overflow = FigureSpec::subplots(1, 1);
    cell_overflow.axes[0].cell.row = usize::MAX;
    cell_overflow.axes[0].cell.rowspan = 1;
    assert!(matches!(
        cell_overflow.validate(),
        Err(CoreError::InvalidSpec(_))
    ));

    let mut img_overflow = FigureSpec::subplots(1, 1);
    img_overflow.axes[0].add_series(SeriesSpec::Image {
        data: Vec::new(),
        nrows: usize::MAX,
        ncols: 2,
        extent: None,
        colormap: "Viridis".to_string(),
        vmin: None,
        vmax: None,
        origin_lower: false,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    assert!(matches!(
        img_overflow.validate(),
        Err(CoreError::InvalidSpec(_))
    ));
}

#[test]
fn figure_spec_add_series_honors_effective_theme_and_zero_clone_cow() {
    let fig_plain = FigureSpec::subplots(1, 1);
    assert!(matches!(fig_plain.effective_theme_cow(), Cow::Borrowed(_)));

    let mut fig = FigureSpec::subplots(1, 1);
    fig.theme_override = Some(ThemeOverride {
        line_width: Some(3.25),
        cycle: Some("ggplot".to_string()),
        ..Default::default()
    });
    assert!(matches!(fig.effective_theme_cow(), Cow::Owned(_)));
    let expected_c0 = ColorCycle::by_name("ggplot").unwrap().color_at(0);
    let expected_c1 = ColorCycle::by_name("ggplot").unwrap().color_at(1);
    let expected_c2 = ColorCycle::by_name("ggplot").unwrap().color_at(2);

    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("L"))
        .unwrap();
    fig.add_scatter(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
        .unwrap();
    fig.add_bar(0, vec![0.0, 1.0], vec![1.0, 2.0], 0.8, Some("B"))
        .unwrap();

    match &fig.axes[0].series[0] {
        SeriesSpec::Line {
            color, linewidth, ..
        } => {
            assert_eq!(*color, expected_c0);
            assert!((*linewidth - 3.25).abs() < 1e-12);
        }
        other => panic!("expected Line, got {other:?}"),
    }
    match &fig.axes[0].series[1] {
        SeriesSpec::Scatter { color, .. } => assert_eq!(*color, expected_c1),
        other => panic!("expected Scatter, got {other:?}"),
    }
    match &fig.axes[0].series[2] {
        SeriesSpec::Bar { color, .. } => assert_eq!(*color, expected_c2),
        other => panic!("expected Bar, got {other:?}"),
    }
}

#[test]
fn spine_bounds_and_inbounds_serde_and_validation() {
    let mut fig = FigureSpec::subplots(1, 1);
    assert_eq!(fig.axes[0].config.x_bounds, None);
    assert_eq!(fig.axes[0].config.y_bounds, None);
    assert!(!fig.axes[0].config.inbounds);

    fig.axes[0].config.x_bounds = Some((1.0, 5.0));
    fig.axes[0].config.y_bounds = Some((-2.5, 4.5));
    fig.axes[0].config.inbounds = true;
    assert!(fig.validate().is_ok());

    // Serde round-trip preserves all three fields
    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(decoded.axes[0].config.x_bounds, Some((1.0, 5.0)));
    assert_eq!(decoded.axes[0].config.y_bounds, Some((-2.5, 4.5)));
    assert!(decoded.axes[0].config.inbounds);

    // Backward-compatible deserialization when the 3 fields are absent
    let mut val = serde_json::to_value(&fig).unwrap();
    let cfg = val["axes"][0]["config"].as_object_mut().unwrap();
    cfg.remove("x_bounds");
    cfg.remove("y_bounds");
    cfg.remove("inbounds");
    let legacy = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
    assert_eq!(legacy.axes[0].config.x_bounds, None);
    assert_eq!(legacy.axes[0].config.y_bounds, None);
    assert!(!legacy.axes[0].config.inbounds);

    // Serde alias: legacy "x_spine_bounds" / "y_spine_bounds" JSON still deserializes into x_bounds / y_bounds
    let mut alias_val = serde_json::to_value(&fig).unwrap();
    let alias_cfg = alias_val["axes"][0]["config"].as_object_mut().unwrap();
    let xb = alias_cfg.remove("x_bounds").unwrap();
    let yb = alias_cfg.remove("y_bounds").unwrap();
    alias_cfg.insert("x_spine_bounds".to_string(), xb);
    alias_cfg.insert("y_spine_bounds".to_string(), yb);
    let from_alias = FigureSpec::from_json(&serde_json::to_string(&alias_val).unwrap()).unwrap();
    assert_eq!(from_alias.axes[0].config.x_bounds, Some((1.0, 5.0)));
    assert_eq!(from_alias.axes[0].config.y_bounds, Some((-2.5, 4.5)));

    // Non-finite x_bounds / y_bounds fail validation
    for bad in [
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::NEG_INFINITY, 1.0),
        (0.0, f64::INFINITY),
    ] {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.x_bounds = Some(bad);
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));

        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.y_bounds = Some(bad);
        assert!(matches!(f.validate(), Err(CoreError::InvalidSpec(_))));
    }

    // Cyclic _s and _r_s colormaps validate cleanly on FigureSpec
    let mut cmap_fig = FigureSpec::subplots(1, 1);
    assert!(cmap_fig.validate_colormap("twilight_s").is_ok());
    assert!(cmap_fig.validate_colormap("hsv_r_s").is_ok());
    cmap_fig.custom_colormaps.insert(
        "MyCyclic".to_string(),
        vec![
            [10, 20, 30, 255],
            [100, 120, 140, 255],
            [200, 210, 220, 255],
        ],
    );
    assert!(cmap_fig.validate_colormap("MyCyclic_s").is_ok());
    assert!(cmap_fig.validate_colormap("MyCyclic_r_s").is_ok());
}

#[test]
fn basemap_preset_from_name_and_apply_basemap() {
    // Canonical names and aliases
    assert_eq!(
        BasemapPreset::from_name("physical").unwrap(),
        BasemapPreset::Physical
    );
    assert_eq!(
        BasemapPreset::from_name("Atlas").unwrap(),
        BasemapPreset::Physical
    );
    assert_eq!(
        BasemapPreset::from_name("dark_matter").unwrap(),
        BasemapPreset::Dark
    );
    assert_eq!(
        BasemapPreset::from_name("positron").unwrap(),
        BasemapPreset::Minimal
    );
    assert_eq!(
        BasemapPreset::from_name("VOYAGER").unwrap(),
        BasemapPreset::Voyager
    );
    assert_eq!(
        BasemapPreset::from_name("marine").unwrap(),
        BasemapPreset::Ocean
    );
    assert_eq!(
        BasemapPreset::from_name("cyanotype").unwrap(),
        BasemapPreset::Blueprint
    );
    assert!(BasemapPreset::from_name("unknown_basemap").is_err());

    for &preset in BasemapPreset::all() {
        assert_eq!(
            BasemapPreset::from_name(preset.canonical_name()).unwrap(),
            preset
        );
        let style = preset.style();
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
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
        fig.axes[0].apply_basemap(preset);
        assert!(fig.validate().is_ok());
        assert_eq!(fig.axes[0].config.facecolor, Some(style.ocean_color));
        assert_eq!(fig.axes[0].config.grid_color, Some(style.gridlines_color));
        assert_eq!(fig.axes[0].config.x_color, Some(style.frame_color));
        match &fig.axes[0].projection {
            AxesProjection::Geo {
                show_coastlines,
                show_graticules,
                ocean_color,
                land_color,
                show_borders,
                show_rivers,
                show_lakes,
                coast_color,
                border_color,
                river_color,
                lake_color,
                ..
            } => {
                assert_eq!(*show_coastlines, style.coastlines);
                assert_eq!(*show_graticules, style.gridlines);
                assert_eq!(*ocean_color, Some(style.ocean_color));
                assert_eq!(*land_color, Some(style.land_color));
                assert_eq!(*show_borders, style.borders);
                assert_eq!(*show_rivers, style.rivers);
                assert_eq!(*show_lakes, style.lakes);
                assert_eq!(*coast_color, Some(style.coastlines_color));
                assert_eq!(*border_color, Some(style.borders_color));
                assert_eq!(*river_color, Some(style.rivers_color));
                assert_eq!(*lake_color, Some(style.lakes_color));
            }
            other => panic!("expected Geo projection, got {other:?}"),
        }
    }
}
