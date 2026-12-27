use super::*;

#[test]
fn builder_helpers_and_json_round_trip() {
    let mut fig = FigureSpec::subplots(1, 2)
        .with_theme(Theme::ultraplot())
        .with_size_in(8.0, 3.5)
        .with_dpi(200.0)
        .with_suptitle("Experiment Summary");

    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0],
        vec![1.0, 2.0, 3.0],
        Some("Signal A"),
    )
    .unwrap();
    fig.add_scatter(0, vec![0.5, 1.5], vec![1.5, 2.5], Some("Points"))
        .unwrap();
    fig.add_bar(1, vec![0.0, 1.0], vec![3.0, 5.0], 0.6, Some("Bars"))
        .unwrap();

    if let Some(ax0) = fig.axes_mut(0) {
        ax0.set_title("Left")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude")
            .set_xlim(0.0, 2.0);
    }

    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        None,
        Some("Legend"),
    );
    fig.add_colorbar(
        GuideTarget::Axes(1),
        Side::Right,
        "Fire",
        0.0,
        10.0,
        Some("Intensity"),
    );

    assert!(fig.validate().is_ok());
    assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(0)).len(), 2);
    assert_eq!(fig.auto_legend_entries(&GuideTarget::Figure).len(), 3);

    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(fig, decoded);
}

#[test]
fn validation_catches_bad_lengths_and_grid_bounds() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0], None).unwrap();
    assert!(matches!(
        fig.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    let mut fig2 = FigureSpec::subplots(1, 1);
    fig2.axes[0].cell.col = 1;
    assert!(matches!(fig2.validate(), Err(CoreError::InvalidSpec(_))));

    let mut fig3 = FigureSpec::subplots(1, 1);
    fig3.add_colorbar(GuideTarget::Axes(99), Side::Right, "Fire", 0.0, 1.0, None);
    assert!(matches!(fig3.validate(), Err(CoreError::InvalidSpec(_))));
}

#[test]
fn v02_projections_patches_twins_and_series_round_trip() {
    let mut fig = FigureSpec::subplots(2, 2);

    // Polar axes with patches & Stem
    fig.axes[0].projection = AxesProjection::Polar;
    fig.axes[0].add_patch(PatchSpec::HLine {
        y: 1.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::BLACK,
        linewidth: 1.0,
        linestyle: LineStyle::Dashed,
        alpha: 0.8,
        label: Some("Threshold".to_string()),
        zorder: None,
    });
    fig.axes[0].add_patch(PatchSpec::VLine {
        x: 0.5,
        ymin_frac: 0.0,
        ymax_frac: 1.0,
        color: Color::BLACK,
        linewidth: 1.0,
        linestyle: LineStyle::Dotted,
        alpha: 0.8,
        label: None,
        zorder: None,
    });
    fig.axes[0].add_patch(PatchSpec::HSpan {
        ymin: 0.2,
        ymax: 0.8,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::from_rgba8(43, 91, 132, 64),
        alpha: 0.3,
        edgecolor: None,
        label: Some("Band".to_string()),
        hatch: HatchPattern::None,
        linewidth: None,
        zorder: None,
    });
    fig.axes[0].add_patch(PatchSpec::VSpan {
        xmin: 1.0,
        xmax: 2.0,
        ymin_frac: 0.0,
        ymax_frac: 1.0,
        color: Color::from_rgba8(200, 90, 50, 64),
        alpha: 0.3,
        edgecolor: Some(Color::BLACK),
        label: None,
        hatch: HatchPattern::None,
        linewidth: None,
        zorder: None,
    });
    fig.axes[0].add_patch(PatchSpec::Rect {
        x: 0.1,
        y: 0.2,
        width: 0.3,
        height: 0.4,
        facecolor: Color::WHITE,
        edgecolor: Some(Color::BLACK),
        edgewidth: 0.6,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: None,
    });
    fig.axes[0].add_patch(PatchSpec::Circle {
        cx: 0.5,
        cy: 0.5,
        radius: 0.25,
        facecolor: Color::WHITE,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 0.5,
        hatch: HatchPattern::None,
        zorder: None,
    });
    fig.axes[0].add_patch(PatchSpec::Polygon {
        points: vec![[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]],
        facecolor: Color::BLACK,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 0.5,
        hatch: HatchPattern::None,
        zorder: None,
        exclude_from_bounds: false,
    });
    fig.axes[0].add_patch(PatchSpec::Arrow {
        x: 1.0,
        y: 2.0,
        xytext: [0.5, 1.5],
        text: Some("Peak".to_string()),
        color: Color::BLACK,
        linewidth: 1.0,
        head_length: 6.0,
        head_width: 4.0,
        font_size: Some(8.0),
        clip_text: None,
        clip_ha: None,
        clip_va: None,
        clip_pad_pt: None,
        zorder: None,
        clip_rotation_deg: None,
        clip_bold: false,
        clip_italic: false,
        clip_linespacing: None,
    });
    fig.axes[0].add_series(SeriesSpec::Stem {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 3.0, 2.0],
        baseline: 0.0,
        line_color: Color::BLACK,
        marker_color: Color::BLACK,
        linewidth: 1.2,
        markersize: 4.0,
        alpha: 1.0,
        label: Some("Stems".to_string()),
        zorder: 0,
    });

    // Geo axes with HexBin & twin_x
    fig.axes[1].projection = AxesProjection::Geo {
        projection: GeoProjection::Orthographic {
            center_lon: -20.0,
            center_lat: 35.0,
        },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_rgba8(220, 235, 248, 255)),
        land_color: Some(Color::from_rgba8(235, 230, 220, 255)),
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
    fig.axes[1].config.color_norm = ColorNorm::TwoSlope { vcenter: 5.0 };
    fig.axes[1].add_series(SeriesSpec::HexBin {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        gridsize: 15,
        colormap: "Fire".to_string(),
        vmin: None,
        vmax: None,
        norm: ColorNorm::Log,
        alpha: 0.9,
        label: Some("Density".to_string()),
        zorder: 1,
    });
    let mut twin = AxesSpec::new(100, fig.axes[1].cell);
    twin.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Twin"), &fig.theme);
    fig.axes[1].twin_x = Some(Box::new(twin));

    // Globe3D axes with StreamPlot
    fig.axes[2].projection = AxesProjection::Globe3D {
        camera: Camera3D::default(),
        show_coastlines: true,
        show_graticules: false,
        ocean_color: Color::from_rgba8(30, 60, 120, 255),
        land_color: Color::from_rgba8(90, 130, 80, 255),
        show_borders: false,
        show_rivers: false,
    };
    fig.axes[2].add_series(SeriesSpec::StreamPlot {
        x: vec![0.0, 1.0],
        y: vec![0.0, 1.0],
        u: vec![1.0; 4],
        v: vec![0.0; 4],
        nrows: 2,
        ncols: 2,
        density: 1.0,
        color: None,
        colormap: Some("Viridis".to_string()),
        linewidth: 1.0,
        arrow_size: 1.0,
        alpha: 1.0,
        label: Some("Flow".to_string()),
        zorder: 0,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });

    // Pie chart
    fig.axes[3].add_series(SeriesSpec::Pie {
        values: vec![30.0, 50.0, 20.0],
        labels: vec!["A".into(), "B".into(), "C".into()],
        colors: vec![],
        explode: vec![0.0, 0.1, 0.0],
        start_angle_deg: 90.0,
        show_pct: true,
        alpha: 1.0,
        zorder: 0,
    });

    assert!(fig.validate().is_ok());
    assert_eq!(fig.axes[0].auto_legend_entries().len(), 3);
    assert_eq!(fig.axes[1].auto_legend_entries().len(), 1);
    assert_eq!(fig.axes[2].auto_legend_entries().len(), 1);
    assert_eq!(
        fig.colorbar_norm(&GuideTarget::Axes(1)),
        ColorNorm::TwoSlope { vcenter: 5.0 }
    );

    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(fig, decoded);
}

#[test]
fn v02_series_validation_errors() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].add_series(SeriesSpec::HexBin {
        x: vec![0.0, 1.0],
        y: vec![0.0],
        gridsize: 10,
        colormap: "Fire".into(),
        vmin: None,
        vmax: None,
        norm: ColorNorm::Linear,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    assert!(matches!(
        fig.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    fig.axes[0].series.clear();
    fig.axes[0].add_series(SeriesSpec::Pie {
        values: vec![1.0, 2.0],
        labels: vec!["only_one".into()],
        colors: vec![],
        explode: vec![],
        start_angle_deg: 0.0,
        show_pct: false,
        alpha: 1.0,
        zorder: 0,
    });
    assert!(matches!(
        fig.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    fig.axes[0].series.clear();
    fig.axes[0].add_series(SeriesSpec::StreamPlot {
        x: vec![0.0, 1.0],
        y: vec![0.0, 1.0],
        u: vec![1.0, 2.0],
        v: vec![1.0, 2.0],
        nrows: 2,
        ncols: 2,
        density: 1.0,
        color: None,
        colormap: None,
        linewidth: 1.0,
        arrow_size: 1.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
        vmin: None,
        vmax: None,
        linewidth_range: None,
        linewidth_field: None,
    });
    assert!(matches!(
        fig.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));
}

#[test]
fn v01_json_backward_compat_deserializes_with_defaults() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
        .unwrap();
    let mut val = serde_json::to_value(&fig).unwrap();
    // Strip v0.2.0 fields to simulate a v0.1.0 JSON payload
    let ax_obj = val["axes"][0].as_object_mut().unwrap();
    ax_obj.remove("twin_x");
    ax_obj.remove("twin_y");
    ax_obj.remove("patches");
    ax_obj["config"]
        .as_object_mut()
        .unwrap()
        .remove("color_norm");

    let v01_json = serde_json::to_string(&val).unwrap();
    let decoded = FigureSpec::from_json(&v01_json).unwrap();
    assert_eq!(decoded, fig);
}

#[test]
fn guides_targeting_twin_and_panel_axes_validate_and_resolve() {
    let mut fig = FigureSpec::subplots(1, 1);
    let theme = fig.theme.clone();
    let mut tx = AxesSpec::new(10, fig.axes[0].cell);
    tx.config.color_norm = ColorNorm::Log;
    tx.add_line(vec![0.0, 1.0], vec![10.0, 20.0], Some("Right"), &theme);
    let mut panel_ax = AxesSpec::new(11, fig.axes[0].cell);
    panel_ax.add_line(vec![0.0, 1.0], vec![1.0, 2.0], Some("Panel"), &theme);

    fig.axes[0].twin_x = Some(Box::new(tx));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 36.0,
        pad_pt: 4.0,
        axes: Box::new(panel_ax),
        share: true,
    });

    fig.add_legend(
        GuideTarget::Axes(10),
        LegendLocation::UpperRight,
        None,
        None,
    );
    fig.add_colorbar(GuideTarget::Axes(10), Side::Right, "Fire", 1.0, 100.0, None);
    fig.add_legend(GuideTarget::Axes(11), LegendLocation::UpperLeft, None, None);

    assert!(fig.validate().is_ok());
    assert_eq!(fig.colorbar_norm(&GuideTarget::Axes(10)), ColorNorm::Log);
    assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(10)).len(), 1);
    assert_eq!(fig.auto_legend_entries(&GuideTarget::Axes(11)).len(), 1);

    // Unknown axes id must still fail validation
    fig.add_legend(
        GuideTarget::Axes(999),
        LegendLocation::UpperLeft,
        None,
        None,
    );
    assert!(fig.validate().is_err());
}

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

fn assert_f64_slice_eq_with_nan(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "index {idx}: expected NaN, got {a}");
        } else {
            assert!((a - e).abs() < 1e-12, "index {idx}: expected {e}, got {a}");
        }
    }
}

#[test]
fn nan_data_series_json_round_trip() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, f64::NAN, 2.0, 3.0],
        vec![1.0, 2.0, f64::NAN, 0.5, 1.5],
        Some("Segmented"),
    )
    .unwrap();
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![0.0, f64::NAN, 2.0],
        y: vec![1.0, 2.0, f64::NAN],
        sizes: vec![16.0, f64::NAN, 25.0],
        color: Color::BLACK,
        c_values: Some(vec![0.1, f64::NAN, 0.9]),
        colormap: Some("Viridis".into()),
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("Pts".into()),
        zorder: 1,
        source_len: None,
        source_indices: None,
    });
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![0.0, 1.0],
        y: vec![1.0, 2.0],
        sizes: vec![16.0],
        color: Color::BLACK,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: None,
        zorder: 2,
        source_len: None,
        source_indices: None,
    });
    let theme = fig.theme.clone();
    fig.axes[0].add_fill_between(
        vec![0.0, 1.0, f64::NAN, 2.0],
        vec![0.0, 0.5, f64::NAN, 1.0],
        vec![1.0, 1.5, f64::NAN, 2.0],
        Some("Band"),
        &theme,
    );
    fig.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.0, f64::NAN, 2.0],
        y: vec![1.0, 2.0, f64::NAN],
        xerr: Some(vec![0.1, f64::NAN, 0.2]),
        yerr: Some(vec![f64::NAN, 0.3, 0.4]),
        color: Color::BLACK,
        linewidth: 1.0,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: Some("Err".into()),
        zorder: 4,
    });
    fig.axes[0].add_series(SeriesSpec::Image {
        data: vec![1.0, f64::NAN, 3.0, f64::INFINITY],
        nrows: 2,
        ncols: 2,
        extent: None,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        origin_lower: false,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 5,
    });
    fig.axes[0].add_series(SeriesSpec::BoxPlot {
        groups: vec![BoxGroupData {
            label: Some("G1".into()),
            values: vec![1.0, f64::NAN, 3.0],
        }],
        positions: vec![0.0],
        width: 0.5,
        horizontal: false,
        show_fliers: true,
        show_means: false,
        color: Color::BLACK,
        edgecolor: Color::BLACK,
        alpha: 1.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 6,
    });
    fig.axes[0].add_series(SeriesSpec::ViolinPlot {
        groups: vec![ViolinGroupData {
            label: Some("V1".into()),
            values: vec![2.0, f64::NAN, 4.0],
        }],
        positions: vec![0.0],
        width: 0.5,
        horizontal: false,
        side: ViolinSide::Both,
        show_box: true,
        show_median: true,
        color: Color::BLACK,
        edgecolor: Color::BLACK,
        alpha: 1.0,
        label: None,
        zorder: 7,
    });
    fig.axes[0].add_series(SeriesSpec::Mesh3D {
        vertices: vec![[0.0, 0.0, 0.0], [1.0, f64::NAN, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![[0, 1, 2]],
        vertex_colors: None,
        face_color: Color::BLACK,
        alpha: 1.0,
        label: None,
    });

    let json = fig.to_json().unwrap();
    assert!(json.contains("null"));
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert!(decoded.validate().is_ok());

    // Re-serializing produces identical JSON (NaN and +INF both serialize to null -> NaN -> null)
    assert_eq!(decoded.to_json().unwrap(), json);

    match &decoded.axes[0].series[0] {
        SeriesSpec::Line { x, y, .. } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, 1.0, f64::NAN, 2.0, 3.0]);
            assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN, 0.5, 1.5]);
        }
        other => panic!("expected Line, got {other:?}"),
    }
    match &decoded.axes[0].series[1] {
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            c_values,
            ..
        } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, f64::NAN, 2.0]);
            assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN]);
            assert_f64_slice_eq_with_nan(sizes, &[16.0, f64::NAN, 25.0]);
            assert_f64_slice_eq_with_nan(c_values.as_deref().unwrap(), &[0.1, f64::NAN, 0.9]);
        }
        other => panic!("expected Scatter, got {other:?}"),
    }
    match &decoded.axes[0].series[2] {
        SeriesSpec::Scatter { c_values, .. } => assert!(c_values.is_none()),
        other => panic!("expected Scatter, got {other:?}"),
    }
    match &decoded.axes[0].series[3] {
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, 1.0, f64::NAN, 2.0]);
            assert_f64_slice_eq_with_nan(y1, &[0.0, 0.5, f64::NAN, 1.0]);
            assert_f64_slice_eq_with_nan(y2, &[1.0, 1.5, f64::NAN, 2.0]);
        }
        other => panic!("expected FillBetween, got {other:?}"),
    }
    match &decoded.axes[0].series[4] {
        SeriesSpec::ErrorBar {
            x, y, xerr, yerr, ..
        } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, f64::NAN, 2.0]);
            assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN]);
            assert_f64_slice_eq_with_nan(xerr.as_deref().unwrap(), &[0.1, f64::NAN, 0.2]);
            assert_f64_slice_eq_with_nan(yerr.as_deref().unwrap(), &[f64::NAN, 0.3, 0.4]);
        }
        other => panic!("expected ErrorBar, got {other:?}"),
    }
    match &decoded.axes[0].series[5] {
        SeriesSpec::Image { data, .. } => {
            // Serialized f64::INFINITY also collapses to f64::NAN via JSON null
            assert_f64_slice_eq_with_nan(data, &[1.0, f64::NAN, 3.0, f64::NAN]);
        }
        other => panic!("expected Image, got {other:?}"),
    }
    match &decoded.axes[0].series[6] {
        SeriesSpec::BoxPlot { groups, .. } => {
            assert_f64_slice_eq_with_nan(&groups[0].values, &[1.0, f64::NAN, 3.0]);
        }
        other => panic!("expected BoxPlot, got {other:?}"),
    }
    match &decoded.axes[0].series[7] {
        SeriesSpec::ViolinPlot { groups, .. } => {
            assert_f64_slice_eq_with_nan(&groups[0].values, &[2.0, f64::NAN, 4.0]);
        }
        other => panic!("expected ViolinPlot, got {other:?}"),
    }
    match &decoded.axes[0].series[8] {
        SeriesSpec::Mesh3D { vertices, .. } => {
            assert_f64_slice_eq_with_nan(&vertices[1], &[1.0, f64::NAN, 0.0]);
        }
        other => panic!("expected Mesh3D, got {other:?}"),
    }

    // Missing optional data field (`#[serde(default)]`) deserializes to `None`
    let mut val = serde_json::to_value(&fig).unwrap();
    val["axes"][0]["series"][2]["Scatter"]
        .as_object_mut()
        .unwrap()
        .remove("c_values");
    let missing_opt = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
    match &missing_opt.axes[0].series[2] {
        SeriesSpec::Scatter { c_values, .. } => assert!(c_values.is_none()),
        other => panic!("expected Scatter, got {other:?}"),
    }
}

#[test]
fn scalar_null_in_non_data_fields_is_rejected() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("L"))
        .unwrap();
    fig.add_scatter(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
        .unwrap();
    fig.axes[0].set_xlim(0.0, 10.0);

    let base = serde_json::to_value(&fig).unwrap();

    // Scalar non-data fields must still reject JSON null
    let mut bad_dpi = base.clone();
    bad_dpi["dpi"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_dpi).unwrap()).is_err());

    let mut bad_lw = base.clone();
    bad_lw["axes"][0]["series"][0]["Line"]["linewidth"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_lw).unwrap()).is_err());

    let mut bad_ms = base.clone();
    bad_ms["axes"][0]["series"][0]["Line"]["markersize"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ms).unwrap()).is_err());

    let mut bad_rot = base.clone();
    bad_rot["axes"][0]["config"]["tick_rotation_x"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_rot).unwrap()).is_err());

    let mut bad_xlim = base.clone();
    bad_xlim["axes"][0]["config"]["xlim"] = serde_json::json!([0.0, null]);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_xlim).unwrap()).is_err());

    let mut bad_ref_w = base.clone();
    bad_ref_w["grid"]["ref_width_in"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ref_w).unwrap()).is_err());

    let mut bad_ratio = base.clone();
    bad_ratio["grid"]["width_ratios"] = serde_json::json!([null]);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ratio).unwrap()).is_err());

    // Wrong element type inside data vectors and wrong type for optional data vectors still fail
    let mut bad_elem = base.clone();
    bad_elem["axes"][0]["series"][0]["Line"]["x"] = serde_json::json!([0.0, "not-a-number"]);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_elem).unwrap()).is_err());

    let mut bad_opt_vec = base;
    bad_opt_vec["axes"][0]["series"][1]["Scatter"]["c_values"] = serde_json::json!(42);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_opt_vec).unwrap()).is_err());
}

#[test]
fn figure_spec_schema_version_roundtrip_legacy_and_validation() {
    let fig = FigureSpec::subplots(1, 1);
    assert_eq!(fig.schema_version, FIGURE_SPEC_SCHEMA_VERSION);
    let json_str = fig.to_json().unwrap();
    let mut doc: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert_eq!(
        doc["schema_version"],
        serde_json::json!(FIGURE_SPEC_SCHEMA_VERSION)
    );

    // Legacy JSON payload omitting `schema_version` defaults to current schema version
    doc.as_object_mut().unwrap().remove("schema_version");
    let legacy_fig = FigureSpec::from_json(&serde_json::to_string(&doc).unwrap()).unwrap();
    assert_eq!(legacy_fig.schema_version, FIGURE_SPEC_SCHEMA_VERSION);
    assert!(legacy_fig.validate().is_ok());

    // Unsupported / malformed schema versions are rejected cleanly
    for bad in [
        serde_json::json!(0),
        serde_json::json!(FIGURE_SPEC_SCHEMA_VERSION + 1),
        serde_json::json!(999),
        serde_json::json!(-1),
        serde_json::json!(1.5),
        serde_json::json!("1"),
        serde_json::Value::Null,
        serde_json::json!(true),
    ] {
        let mut bad_doc = doc.clone();
        bad_doc["schema_version"] = bad;
        assert!(
            FigureSpec::from_json(&serde_json::to_string(&bad_doc).unwrap()).is_err(),
            "expected invalid schema_version to fail deserialization"
        );
    }

    // Direct in-memory mutation is rejected by both validate() and to_json()/Serde serialization
    let mut mutated = fig;
    for bad_v in [0, FIGURE_SPEC_SCHEMA_VERSION + 1, 999] {
        mutated.schema_version = bad_v;
        assert!(mutated.validate().is_err());
        assert!(mutated.to_json().is_err());
        assert!(serde_json::to_string(&mutated).is_err());
    }
}

#[test]
fn theme_override_label_color_applies_and_round_trips() {
    let base = Theme::ultraplot();
    let pink = Color::from_hex("#ff00aa").unwrap();
    let ov = ThemeOverride {
        label_color: Some(pink),
        ..ThemeOverride::default()
    };
    let applied = ov.apply_to(&base);
    assert_eq!(applied.label_color, pink);
    assert_eq!(applied.title_color, base.title_color);
    assert_eq!(ThemeOverride::default().apply_to(&base), base);

    let json = serde_json::to_string(&ov).unwrap();
    let back: ThemeOverride = serde_json::from_str(&json).unwrap();
    assert_eq!(back, ov);
    // Legacy payloads without the key deserialize with `None`.
    let legacy: ThemeOverride = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy.label_color, None);
}

#[test]
fn legend_text_colors_json_round_trip_and_legacy_defaults() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("A"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("B"))
        .unwrap();
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    // No overrides: no new keys are serialized (existing JSON stays byte-identical).
    let plain = serde_json::to_string(&fig).unwrap();
    assert!(!plain.contains("text_color"));
    let guides_json = serde_json::to_string(&fig.guides).unwrap();
    assert!(!guides_json.contains("label_color") && !guides_json.contains("title_color"));

    let pink = Color::from_hex("#ff00aa").unwrap();
    let teal = Color::from_hex("#00aabb").unwrap();
    let gold = Color::from_hex("#ddaa00").unwrap();
    if let Some(GuideSpec::Legend {
        entries,
        label_color,
        title_color,
        ..
    }) = fig.guides.last_mut()
    {
        *label_color = Some(pink);
        *title_color = Some(gold);
        entries[1].text_color = Some(teal);
    }
    let json = serde_json::to_string(&fig).unwrap();
    let back: FigureSpec = serde_json::from_str(&json).unwrap();
    assert_eq!(back, fig);
    match back.guides.last().unwrap() {
        GuideSpec::Legend {
            entries,
            label_color,
            title_color,
            ..
        } => {
            assert_eq!(*label_color, Some(pink));
            assert_eq!(*title_color, Some(gold));
            assert_eq!(entries[0].text_color, None);
            assert_eq!(entries[1].text_color, Some(teal));
        }
        _ => panic!("expected legend"),
    }

    // Legacy legend payloads (no color keys) still deserialize.
    let legacy: FigureSpec = serde_json::from_str(&plain).unwrap();
    match legacy.guides.last().unwrap() {
        GuideSpec::Legend {
            entries,
            label_color,
            title_color,
            ..
        } => {
            assert!(label_color.is_none() && title_color.is_none());
            assert!(entries.iter().all(|e| e.text_color.is_none()));
        }
        _ => panic!("expected legend"),
    }
}

#[test]
fn legend_display_order_matches_alphabetize_and_reverse() {
    let mk = |label: &str| LegendEntry {
        label: label.to_string(),
        color: Color::BLACK,
        kind: LegendSwatchKind::Patch,
        markersize: None,
        edgecolor: None,
        markerfacecolor: None,
        markeredgewidth: None,
        hatch: None,
        text_color: None,
        entry_id: None,
        source: None,
    };
    let entries = vec![mk("zebra"), mk("apple"), mk("Mango"), mk("apple")];
    assert_eq!(legend_display_order(&entries, false, false), [0, 1, 2, 3]);
    assert_eq!(legend_display_order(&entries, false, true), [3, 2, 1, 0]);
    // Stable, case-insensitive sort.
    assert_eq!(legend_display_order(&entries, true, false), [1, 3, 2, 0]);
    assert_eq!(legend_display_order(&entries, true, true), [0, 2, 3, 1]);
    assert!(legend_display_order(&[], true, true).is_empty());
}

#[test]
fn add_legend_assigns_unique_monotonic_ids_preserved_by_json() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![]),
        None,
    );
    fig.add_legend(
        GuideTarget::Axes(1),
        LegendLocation::LowerRight,
        Some(vec![]),
        None,
    );
    let ids: Vec<Option<u64>> = fig
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Legend { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(ids, [Some(1), Some(2)]);
    assert_eq!(max_legend_id(&fig.guides), 2);
    // Removing the first legend never lets a later legend reuse a live id.
    fig.guides.remove(0);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![]),
        None,
    );
    assert!(matches!(
        fig.guides.last(),
        Some(GuideSpec::Legend { id: Some(3), .. })
    ));
    let back: FigureSpec = serde_json::from_str(&serde_json::to_string(&fig).unwrap()).unwrap();
    assert_eq!(back.guides, fig.guides);
    // Legacy payloads without an id deserialize to `None`.
    let mut legacy = serde_json::to_value(&fig).unwrap();
    for g in legacy["guides"].as_array_mut().unwrap() {
        g["Legend"].as_object_mut().unwrap().remove("id");
    }
    let legacy: FigureSpec = serde_json::from_value(legacy).unwrap();
    assert!(
        legacy
            .guides
            .iter()
            .all(|g| matches!(g, GuideSpec::Legend { id: None, .. }))
    );
}

#[test]
fn validate_rejects_duplicate_legend_ids_and_add_legend_never_saturates() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![]),
        None,
    );
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::LowerRight,
        Some(vec![]),
        None,
    );
    fig.validate().unwrap();
    if let GuideSpec::Legend { id, .. } = &mut fig.guides[1] {
        *id = Some(1);
    }
    assert!(
        fig.validate().is_err(),
        "duplicate legend ids must be rejected"
    );
    // At the top of the id space the builder emits an id-less legend, never a duplicate.
    if let GuideSpec::Legend { id, .. } = &mut fig.guides[1] {
        *id = Some(u64::MAX);
    }
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        Some(vec![]),
        None,
    );
    assert!(matches!(
        fig.guides.last(),
        Some(GuideSpec::Legend { id: None, .. })
    ));
    fig.validate().unwrap();
}

#[test]
fn auto_legend_entries_carry_series_provenance() {
    let mut fig = FigureSpec::subplots(1, 1);
    for (i, label) in ["A", "", "A"].iter().enumerate() {
        fig.axes[0].add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0, i as f64],
            label: (!label.is_empty()).then(|| label.to_string()),
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: plotato_style::MarkerShape::None,
            markersize: 6.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }
    let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));
    let sources: Vec<_> = entries.iter().map(|e| e.source.as_deref()).collect();
    assert_eq!(sources, [Some("s:0:0"), Some("s:0:2")]);
    assert!(entries.iter().all(|e| e.entry_id.is_none()));
}

#[test]
fn validate_rejects_duplicate_entry_ids_within_a_legend() {
    let mk = |label: &str, eid: u64| LegendEntry {
        label: label.to_string(),
        color: Color::BLACK,
        kind: LegendSwatchKind::Patch,
        markersize: None,
        edgecolor: None,
        markerfacecolor: None,
        markeredgewidth: None,
        hatch: None,
        text_color: None,
        entry_id: Some(eid),
        source: None,
    };
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![mk("a", 1), mk("b", 2)]),
        None,
    );
    // The same entry id in a *different* legend is fine (ids are per legend).
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::LowerRight,
        Some(vec![mk("c", 1)]),
        None,
    );
    fig.validate().unwrap();
    if let GuideSpec::Legend { entries, .. } = &mut fig.guides[0] {
        entries[1].entry_id = Some(1);
    }
    assert!(fig.validate().is_err());
    // A copy patch gives the copied entry a fresh id (so it validates), while a patch that
    // explicitly duplicates an id is refused atomically.
    if let GuideSpec::Legend { entries, .. } = &mut fig.guides[0] {
        entries[1].entry_id = Some(2);
    }
    let copy = r#"[{"op":"copy","from":"/guides/0/Legend/entries/0","path":"/guides/0/Legend/entries/-"}]"#;
    let cand = fig.patched_candidate(copy).unwrap();
    cand.validate().unwrap();
    let dup = r#"[{"op":"replace","path":"/guides/0/Legend/entries/1/entry_id","value":1}]"#;
    let before = fig.clone();
    assert!(fig.apply_patch(dup).is_err());
    assert_eq!(fig, before);
    fig.apply_patch(copy).unwrap();
    if let GuideSpec::Legend { entries, .. } = &fig.guides[0] {
        assert_eq!(entries[2].entry_id, Some(3));
    }
}

#[test]
fn theme_override_font_size_cascades_and_respects_explicit_overrides() {
    let base = Theme::ultraplot();
    let ov_cascade = ThemeOverride {
        font_size: Some(13.5),
        ..Default::default()
    };
    let eff = ov_cascade.apply_to(&base);
    let scale = 13.5 / base.font_size;
    assert!((eff.font_size - 13.5).abs() < 1e-9);
    assert!((eff.label_size - base.label_size * scale).abs() < 1e-9);
    assert!((eff.tick_label_size - base.tick_label_size * scale).abs() < 1e-9);
    assert!((eff.title_size - base.title_size * scale).abs() < 1e-9);
    assert!((eff.suptitle_size - base.suptitle_size * scale).abs() < 1e-9);

    // Explicit individual overrides win over the font_size cascade
    let ov_explicit = ThemeOverride {
        font_size: Some(13.5),
        label_size: Some(15.0),
        tick_label_size: Some(7.5),
        title_size: Some(16.0),
        suptitle_size: Some(18.0),
        ..Default::default()
    };
    let eff_ex = ov_explicit.apply_to(&base);
    assert!((eff_ex.font_size - 13.5).abs() < 1e-9);
    assert!((eff_ex.label_size - 15.0).abs() < 1e-9);
    assert!((eff_ex.tick_label_size - 7.5).abs() < 1e-9);
    assert!((eff_ex.title_size - 16.0).abs() < 1e-9);
    assert!((eff_ex.suptitle_size - 18.0).abs() < 1e-9);
}

#[test]
fn suptitle_style_fields_json_roundtrip_and_legacy_compat() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Styled Title");
    fig.suptitle_color = Some(Color::from_hex("#2255aa").unwrap());
    fig.suptitle_x = Some(0.12);
    fig.suptitle_y = Some(0.95);
    fig.suptitle_ha = Some(TextAlign::Left);
    fig.suptitle_va = Some(plotato_style::TextVAlign::Center);

    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(decoded, fig);

    // Legacy JSON omitting new suptitle_* fields still deserializes cleanly
    let mut val: serde_json::Value = serde_json::from_str(&json).unwrap();
    let obj = val.as_object_mut().unwrap();
    for k in [
        "suptitle_color",
        "suptitle_x",
        "suptitle_y",
        "suptitle_ha",
        "suptitle_va",
    ] {
        obj.remove(k);
    }
    let legacy = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
    assert_eq!(legacy.suptitle.as_deref(), Some("Styled Title"));
    assert!(legacy.suptitle_color.is_none());
    assert!(legacy.suptitle_x.is_none());
    assert!(legacy.suptitle_y.is_none());
    assert!(legacy.suptitle_ha.is_none());
    assert!(legacy.suptitle_va.is_none());
}

#[test]
fn figure_spec_1_0_schema_export_and_roundtrip_validation() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 3.0));
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.5, 1.5], Some("Signal"))
        .unwrap();
    assert_eq!(fig.spec_version, FIGURE_SPEC_VERSION);
    assert_eq!(fig.spec_version, "1.0");

    let spec_json = fig.to_spec_json().unwrap();
    let parsed_val: serde_json::Value = serde_json::from_str(&spec_json).unwrap();
    assert_eq!(parsed_val["spec_version"], "1.0");
    assert_eq!(parsed_val["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);

    let rt = FigureSpec::from_spec_json(&spec_json).unwrap();
    assert_eq!(rt, fig);

    // Formal JSON Schema 2020-12 export
    let schema = FigureSpec::json_schema();
    assert_eq!(
        schema["$schema"],
        "https://json-schema.org/draft/2020-12/schema"
    );
    assert_eq!(schema["properties"]["spec_version"]["const"], "1.0");
    assert_eq!(schema["properties"]["schema_version"]["const"], 1);
    assert!(schema["$defs"]["AxesSpec"].is_object());
    assert!(schema["$defs"]["Color"].is_object());

    // Round-trip validation helper passes valid spec
    let ok_rep = FigureSpec::validate_json(&spec_json);
    assert!(ok_rep.valid, "errors: {:?}", ok_rep.errors);
    assert_eq!(ok_rep.spec_version.as_deref(), Some("1.0"));
    assert_eq!(ok_rep.schema_version, Some(1));
    assert_eq!(ok_rep.axes_count, 1);
    assert_eq!(ok_rep.series_count, 1);
    assert_eq!(ok_rep.guide_count, 0);

    // Legacy payload without spec_version defaults cleanly to "1.0"
    let mut legacy_val = parsed_val.clone();
    legacy_val.as_object_mut().unwrap().remove("spec_version");
    let legacy_json = serde_json::to_string(&legacy_val).unwrap();
    let legacy_rep = validate_figure_spec_json(&legacy_json);
    assert!(legacy_rep.valid, "errors: {:?}", legacy_rep.errors);
    assert_eq!(legacy_rep.spec_version.as_deref(), Some("1.0"));

    // Invalid spec_version rejected
    for bad in [
        serde_json::json!("2.0"),
        serde_json::json!("0.9"),
        serde_json::json!(""),
        serde_json::json!(1.0),
        serde_json::Value::Null,
    ] {
        let mut bad_val = parsed_val.clone();
        bad_val["spec_version"] = bad;
        let bad_json = serde_json::to_string(&bad_val).unwrap();
        assert!(FigureSpec::from_spec_json(&bad_json).is_err());
        let bad_rep = validate_figure_spec_json(&bad_json);
        assert!(!bad_rep.valid);
        assert!(bad_rep.errors.iter().any(|e| e.path == "/spec_version"));
    }

    // Syntax error and non-object JSON rejected cleanly
    assert!(!validate_figure_spec_json("{not valid json").valid);
    assert!(!validate_figure_spec_json("[1, 2, 3]").valid);

    // Structural data mismatch rejected cleanly
    let mut mismatch = parsed_val.clone();
    mismatch["axes"][0]["series"][0]["Line"]["y"] = serde_json::json!([1.0]);
    let mismatch_rep = validate_figure_spec_json(&serde_json::to_string(&mismatch).unwrap());
    assert!(!mismatch_rep.valid);
    assert!(!mismatch_rep.errors.is_empty());
}

#[test]
fn core_enum_from_name_and_from_str_parsers() {
    // Side
    assert_eq!(Side::from_name("right"), Some(Side::Right));
    assert_eq!(Side::from_name(" R "), Some(Side::Right));
    assert_eq!(Side::from_name("left"), Some(Side::Left));
    assert_eq!(Side::from_name("l"), Some(Side::Left));
    assert_eq!(Side::from_name("top"), Some(Side::Top));
    assert_eq!(Side::from_name("T"), Some(Side::Top));
    assert_eq!(Side::from_name("bottom"), Some(Side::Bottom));
    assert_eq!(Side::from_name("b"), Some(Side::Bottom));
    assert_eq!(Side::from_name("diagonal"), None);
    assert_eq!("left".parse::<Side>().unwrap(), Side::Left);
    assert!("diagonal".parse::<Side>().is_err());

    // LegendLocation
    assert_eq!(
        LegendLocation::from_name("best"),
        Some(LegendLocation::UpperRight)
    );
    assert_eq!(
        LegendLocation::from_name("upper-right"),
        Some(LegendLocation::UpperRight)
    );
    assert_eq!(
        LegendLocation::from_name("UL"),
        Some(LegendLocation::UpperLeft)
    );
    assert_eq!(
        LegendLocation::from_name("lower_left"),
        Some(LegendLocation::LowerLeft)
    );
    assert_eq!(
        LegendLocation::from_name("lower right"),
        Some(LegendLocation::LowerRight)
    );
    assert_eq!(
        LegendLocation::from_name("uc"),
        Some(LegendLocation::UpperCenter)
    );
    assert_eq!(
        LegendLocation::from_name("lc"),
        Some(LegendLocation::LowerCenter)
    );
    assert_eq!(
        LegendLocation::from_name("cl"),
        Some(LegendLocation::CenterLeft)
    );
    assert_eq!(
        LegendLocation::from_name("cr"),
        Some(LegendLocation::CenterRight)
    );
    assert_eq!(LegendLocation::from_name("c"), Some(LegendLocation::Center));
    assert_eq!(
        LegendLocation::from_name("outer-top"),
        Some(LegendLocation::OuterTop)
    );
    assert_eq!(
        LegendLocation::from_name("b"),
        Some(LegendLocation::OuterBottom)
    );
    assert_eq!(
        LegendLocation::from_name("outer left"),
        Some(LegendLocation::OuterLeft)
    );
    assert_eq!(
        LegendLocation::from_name("r"),
        Some(LegendLocation::OuterRight)
    );
    assert_eq!(LegendLocation::from_name("nowhere"), None);
    assert_eq!(
        "outer_top".parse::<LegendLocation>().unwrap(),
        LegendLocation::OuterTop
    );
    assert!("nowhere".parse::<LegendLocation>().is_err());

    // StepMode
    for raw in ["", "none", "FALSE", "default"] {
        assert_eq!(StepMode::from_name(raw), Some(StepMode::None));
    }
    assert_eq!(StepMode::from_name("pre"), Some(StepMode::Pre));
    assert_eq!(StepMode::from_name("steps-pre"), Some(StepMode::Pre));
    assert_eq!(StepMode::from_name("mid"), Some(StepMode::Mid));
    assert_eq!(StepMode::from_name("steps-mid"), Some(StepMode::Mid));
    assert_eq!(StepMode::from_name("post"), Some(StepMode::Post));
    assert_eq!(StepMode::from_name("steps"), Some(StepMode::Post));
    assert_eq!(StepMode::from_name("steps-post"), Some(StepMode::Post));
    assert_eq!(StepMode::from_name("bogus"), None);
    assert_eq!("steps-post".parse::<StepMode>().unwrap(), StepMode::Post);
    assert!("bogus".parse::<StepMode>().is_err());

    // Interpolation
    assert_eq!(
        Interpolation::from_name("nearest"),
        Some(Interpolation::Nearest)
    );
    assert_eq!(
        Interpolation::from_name("NONE"),
        Some(Interpolation::Nearest)
    );
    assert_eq!(
        Interpolation::from_name("bilinear"),
        Some(Interpolation::Bilinear)
    );
    assert_eq!(
        Interpolation::from_name("linear"),
        Some(Interpolation::Bilinear)
    );
    assert_eq!(Interpolation::from_name("bicubic"), None);
    assert_eq!(
        "bilinear".parse::<Interpolation>().unwrap(),
        Interpolation::Bilinear
    );
    assert!("bicubic".parse::<Interpolation>().is_err());

    // ScaleKind (union of PyO3 and FFI aliases)
    assert_eq!(ScaleKind::from_name("linear"), Some(ScaleKind::Linear));
    assert_eq!(
        ScaleKind::from_name("log"),
        Some(ScaleKind::Log { base: 10.0 })
    );
    assert_eq!(
        ScaleKind::from_name("log10"),
        Some(ScaleKind::Log { base: 10.0 })
    );
    assert_eq!(
        ScaleKind::from_name("LOG2"),
        Some(ScaleKind::Log { base: 2.0 })
    );
    assert_eq!(
        ScaleKind::from_name("ln"),
        Some(ScaleKind::Log {
            base: std::f64::consts::E
        })
    );
    assert_eq!(
        ScaleKind::from_name("loge"),
        Some(ScaleKind::Log {
            base: std::f64::consts::E
        })
    );
    assert_eq!(ScaleKind::from_name("date"), Some(ScaleKind::DateTime));
    assert_eq!(ScaleKind::from_name("logit"), Some(ScaleKind::Logit));
    assert_eq!(ScaleKind::from_name("inverse"), Some(ScaleKind::Inverse));
    assert_eq!(ScaleKind::from_name("sin"), Some(ScaleKind::SineLat));
    assert_eq!(
        ScaleKind::from_name("merc"),
        Some(ScaleKind::MercatorLat { thresh: 85.0 })
    );
    assert_eq!(
        ScaleKind::from_name("asinh"),
        Some(ScaleKind::Asinh { linear_width: 1.0 })
    );
    assert_eq!(
        ScaleKind::from_name("biexp"),
        Some(ScaleKind::logicle_default())
    );
    assert_eq!(ScaleKind::from_name("unknown_scale"), None);
    assert_eq!(
        "log2".parse::<ScaleKind>().unwrap(),
        ScaleKind::Log { base: 2.0 }
    );
    assert!("unknown_scale".parse::<ScaleKind>().is_err());
}

#[test]
fn figure_spec_v1_omits_scene3d_key_when_none() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].add_series(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 2.0, 0.5],
        label: Some("sig".into()),
        color: Color::BLACK,
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 0,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    let json1 = fig.to_json().unwrap();
    assert!(
        !json1.contains("\"scene3d\""),
        "scene3d key leaked into default spec"
    );
    let rt = FigureSpec::from_json(&json1).unwrap();
    let json2 = rt.to_json().unwrap();
    assert_eq!(json1, json2, "FigureSpec 1.0 must round-trip byte-for-byte");
}

#[test]
fn layer_serde_roundtrip_with_nan_base64_and_json_null_arrays() {
    use std::sync::Arc;

    // 1. Base64 round-trip preserving NaN in Mesh, Points, Volume, Isosurface, Cube.
    let grid = ScalarGrid3::from_vec(
        vec![0.0, f32::NAN, 1.5, -2.25, 4.0, 5.0, f32::NAN, 7.0],
        [2, 2, 2],
        [0.0, 2.0, 0.0, 2.0, 0.0, 2.0],
    );
    let orig_key = grid.content_key;

    let layers = vec![
        LayerSpec::Mesh(MeshLayer {
            positions: Arc::from([[0.0, 0.0, 0.0], [1.0, f32::NAN, 0.0], [0.0, 1.0, 1.0]]),
            indices: Arc::from([[0, 1, 2]]),
            normals: Some(Arc::from([[0.0, 0.0, 1.0]; 3])),
            color: LayerColor::Mapped {
                values: Arc::from([0.0_f32, f32::NAN, 1.0]),
                map: ScalarMap::default(),
            },
            shading: Shading::Smooth,
            wireframe: Some(WireStyle {
                color: Color::BLACK,
                width_pt: 0.5,
                alpha: 0.8,
            }),
            common: LayerCommon {
                label: Some("mesh".into()),
                alpha: 0.9,
                zorder: 0,
            },
        }),
        LayerSpec::Points(PointsLayer {
            positions: Arc::from([[0.0, 1.0, f32::NAN], [2.0, 3.0, 4.0]]),
            color: LayerColor::PerVertex {
                colors: Arc::from([Color::BLACK, Color::WHITE]),
            },
            radius_pt: 3.5,
            radii_pt: Some(Arc::from([2.0_f32, 4.5])),
            common: LayerCommon {
                label: Some("pts".into()),
                alpha: 1.0,
                zorder: 0,
            },
        }),
        LayerSpec::Volume(VolumeLayer {
            data: grid.clone(),
            map: ScalarMap::default(),
            opacity: vec![[0.0, 0.0], [0.5, 0.3], [1.0, 1.0]],
            mode: VolumeMode::Shaded,
            quality: 2.0,
            common: LayerCommon {
                label: Some("vol".into()),
                alpha: 0.95,
                zorder: 0,
            },
        }),
        LayerSpec::Isosurface(IsosurfaceLayer {
            data: grid,
            levels: vec![0.5, 2.0],
            color: LayerColor::Mapped {
                values: Arc::from(Vec::<f32>::new()),
                map: ScalarMap::default(),
            },
            shading: Shading::Flat,
            common: LayerCommon {
                label: Some("iso".into()),
                alpha: 1.0,
                zorder: 0,
            },
        }),
        LayerSpec::Cube(ImageCubeLayer {
            data: Arc::from(vec![1.0_f32, f32::NAN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
            dims: [1, 2, 2, 2],
            extent: [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            view: SliceView {
                axis: SliceAxis::Z,
                index: 1,
                time: 0,
            },
            map: ScalarMap::default(),
            interpolation: Interpolation::Nearest,
            common: LayerCommon {
                label: Some("cube".into()),
                alpha: 1.0,
                zorder: 2,
            },
        }),
    ];

    for layer in &layers {
        layer.validate().unwrap();
        let json = serde_json::to_string(layer).unwrap();
        let rt: LayerSpec = serde_json::from_str(&json).unwrap();
        rt.validate().unwrap();
        assert_eq!(rt.kind_name(), layer.kind_name());
        assert_eq!(rt.label(), layer.label());
        assert!(rt.legend_entry().is_some());
        if let LayerSpec::Volume(v) = &rt {
            assert_eq!(v.data.content_key, orig_key);
            assert!(v.data.values[1].is_nan());
            assert!(v.data.values[6].is_nan());
            assert_eq!(v.data.values[2], 1.5);
        }
        if let LayerSpec::Mesh(m) = &rt {
            assert!(m.positions[1][1].is_nan());
            if let LayerColor::Mapped { values, .. } = &m.color {
                assert!(values[1].is_nan());
            } else {
                panic!("expected Mapped color");
            }
        }
    }

    // 2. Plain JSON arrays with `null` decode as NaN.
    let json_vol = r#"{
        "kind": "volume",
        "data": {
            "values": [0.0, null, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "dims": [2, 2, 2],
            "extent": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]
        },
        "opacity": [[0.0, 0.0], [1.0, 1.0]]
    }"#;
    let parsed: LayerSpec = serde_json::from_str(json_vol).unwrap();
    parsed.validate().unwrap();
    if let LayerSpec::Volume(v) = parsed {
        assert!(v.data.values[1].is_nan());
        assert_eq!(v.data.values[2], 2.0);
        assert_ne!(v.data.content_key, 0);
    } else {
        panic!("expected Volume");
    }

    let json_mesh = r#"{
        "kind": "mesh",
        "positions": [[0.0, 0.0, 0.0], [1.0, null, 0.0], [0.0, 1.0, 0.0]],
        "indices": [[0, 1, 2]],
        "color": {"mode": "solid", "color": {"r": 1.0, "g": 0.0, "b": 0.0, "a": 1.0}}
    }"#;
    let parsed_mesh: LayerSpec = serde_json::from_str(json_mesh).unwrap();
    parsed_mesh.validate().unwrap();
    if let LayerSpec::Mesh(m) = parsed_mesh {
        assert!(m.positions[1][1].is_nan());
    } else {
        panic!("expected Mesh");
    }
}

#[test]
fn layer_validation_rejects_malformed_inputs_without_panicking() {
    use std::sync::Arc;

    // Out-of-range triangle index
    let bad_idx = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        indices: Arc::from([[0, 1, 2]]),
        normals: None,
        color: LayerColor::Solid {
            color: Color::BLACK,
        },
        shading: Shading::Smooth,
        wireframe: None,
        common: LayerCommon::default(),
    });
    assert!(bad_idx.validate().is_err());

    // Normals length mismatch
    let bad_norm = LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([[0.0, 0.0, 0.0]; 3]),
        indices: Arc::from([[0, 1, 2]]),
        normals: Some(Arc::from([[0.0, 0.0, 1.0]; 2])),
        color: LayerColor::Solid {
            color: Color::BLACK,
        },
        shading: Shading::Smooth,
        wireframe: None,
        common: LayerCommon::default(),
    });
    assert!(matches!(
        bad_norm.validate(),
        Err(CoreError::DataLengthMismatch(_))
    ));

    // Zero dims
    let zero_dim = LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(vec![], [0, 4, 4], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    assert!(zero_dim.validate().is_err());

    // Dimension product overflow
    let overflow_dim = LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(
            vec![0.0],
            [u32::MAX, u32::MAX, 2],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    assert!(overflow_dim.validate().is_err());

    // Non-monotone opacity
    let bad_opacity = LayerSpec::Volume(VolumeLayer {
        data: ScalarGrid3::from_vec(vec![0.0; 8], [2, 2, 2], [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]),
        map: ScalarMap::default(),
        opacity: vec![[0.0, 0.0], [0.7, 0.5], [0.3, 0.8], [1.0, 1.0]],
        mode: VolumeMode::Alpha,
        quality: 2.0,
        common: LayerCommon::default(),
    });
    assert!(bad_opacity.validate().is_err());

    // RasterPolicy::Never rejected on axes with a volume layer
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].config.scene3d = Some(Scene3DOptions {
        rasterize: RasterPolicy::Never,
        ..Scene3DOptions::default()
    });
    fig.axes[0]
        .series
        .push(SeriesSpec::Layer(Box::new(LayerSpec::Volume(
            VolumeLayer {
                data: ScalarGrid3::from_vec(
                    vec![0.0; 8],
                    [2, 2, 2],
                    [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                ),
                map: ScalarMap::default(),
                opacity: vec![[0.0, 0.0], [1.0, 1.0]],
                mode: VolumeMode::Alpha,
                quality: 2.0,
                common: LayerCommon::default(),
            },
        ))));
    assert!(fig.validate().is_err());

    // Invalid base64 returns serde error, does not panic
    let bad_b64 = r#"{"kind":"points","positions":"!!!not-b64","color":{"mode":"solid","color":{"r":0.0,"g":0.0,"b":0.0,"a":1.0}}}"#;
    assert!(serde_json::from_str::<LayerSpec>(bad_b64).is_err());

    // Truncated binary buffer returns typed CoreError
    assert!(
        LayerSpec::from_meta_and_buffers(
            r#"{"kind":"volume","dims":[2,2,2],"extent":[0,1,0,1,0,1]}"#,
            &[("values", &[1, 2, 3])]
        )
        .is_err()
    );
}

#[test]
fn cloning_figure_with_256_cubed_volume_shares_arc_zero_copy() {
    use std::sync::Arc;

    let n = 256usize * 256 * 256;
    let raw: Arc<[f32]> = Arc::from(vec![0.25_f32; n]);
    let grid = ScalarGrid3::new(
        Arc::clone(&raw),
        [256, 256, 256],
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
    );
    let orig_key = grid.content_key;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(SeriesSpec::Layer(Box::new(LayerSpec::Volume(
            VolumeLayer {
                data: grid,
                map: ScalarMap::default(),
                opacity: vec![[0.0, 0.0], [1.0, 1.0]],
                mode: VolumeMode::Alpha,
                quality: 2.0,
                common: LayerCommon::default(),
            },
        ))));

    let cloned = fig.clone();
    match (&fig.axes[0].series[0], &cloned.axes[0].series[0]) {
        (SeriesSpec::Layer(l1), SeriesSpec::Layer(l2)) => match (l1.as_ref(), l2.as_ref()) {
            (LayerSpec::Volume(v1), LayerSpec::Volume(v2)) => {
                assert!(Arc::ptr_eq(&v1.data.values, &v2.data.values));
                assert!(Arc::ptr_eq(&v1.data.values, &raw));
                assert_eq!(v1.data.content_key, orig_key);
                assert_eq!(v2.data.content_key, orig_key);
            }
            _ => panic!("expected Volume layers"),
        },
        _ => panic!("expected Layer series"),
    }
}
