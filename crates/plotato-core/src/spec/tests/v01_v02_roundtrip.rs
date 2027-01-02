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
        dash_pattern: None,
        dash_offset: None,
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
        dash_pattern: None,
        dash_offset: None,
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
        density_y: None,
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
        density_y: None,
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
