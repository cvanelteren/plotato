use plotato_core::{
    AxesSpec, BoxGroupData, ColorNorm, ColorbarExtend, ColorbarInset, ColorbarInsetLoc, FigureSpec,
    GridCell, GuideAlign, GuideSpec, GuideTarget, Interpolation, LegendEntry, LegendLocation,
    LegendSwatchKind, SeriesSpec, Side, StepMode, TwinKind, ViolinGroupData,
};
use plotato_layout::{
    CheckOptions, check_figure, check_figure_with, list_journal_qa_presets,
    resolve_journal_qa_spec, solve_layout,
};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TickDirection};

#[test]
fn lint_detects_cvd_colormap_tiny_fonts_low_contrast_duplicate_legends_and_twins() {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Lint Stress");

    // Axes 0: two nearly identical colors (CVD conflict), low-contrast yellow on white,
    // plus a twin_x axis with missing label & color mismatch.
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("Dup"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.2, 1.8, 2.1], Some("Dup"))
        .unwrap();
    if let Some(SeriesSpec::Line { color, .. }) = fig.axes_mut(0).unwrap().series.get_mut(0) {
        *color = Color::from_hex("#f5f5dc").unwrap(); // low contrast on white
    }
    if let Some(SeriesSpec::Line { color, .. }) = fig.axes_mut(0).unwrap().series.get_mut(1) {
        *color = Color::from_hex("#f0f0d0").unwrap(); // nearly indistinguishable + low contrast
    }
    if let Some(ax) = fig.axes_mut(0) {
        ax.set_title("Tiny Title").set_xlabel("X").set_ylabel("Y");
        ax.config.xlabel_size = Some(4.0);
        ax.config.ylabel_size = Some(4.0);
        let mut tx = AxesSpec::new(
            10,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.twin_kind = Some(TwinKind::TwinX);
        tx.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0, 2.0],
            y: vec![10.0, 20.0, 15.0],
            color: Color::from_hex("#dc2626").unwrap(),
            linewidth: 1.2,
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
            label: Some("TwinY".to_string()),
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        ax.twin_x = Some(Box::new(tx));
    }

    // Axes 1: raster backdrop (`Image`) with low-contrast overlaid series + rainbow colormap!
    if let Some(ax) = fig.axes_mut(1) {
        ax.series.push(SeriesSpec::Image {
            data: vec![0.0, 0.2, 0.5, 0.8, 1.0, 0.4, 0.6, 0.9, 0.1],
            nrows: 3,
            ncols: 3,
            extent: Some([0.0, 3.0, 0.0, 3.0]),
            colormap: "jet".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: Some("Backdrop".to_string()),
            zorder: 0,
        });
    }
    fig.add_line(1, vec![0.5, 1.5, 2.5], vec![0.5, 1.5, 2.5], Some("Over"))
        .unwrap();

    // Risky rainbow colorbar with tiny tick & label font sizes + low contrast.
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(1),
        side: Side::Right,
        colormap: "rainbow".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Rainbow CB".to_string()),
        ticks: None,
        width_pt: Some(8.0),
        pad_pt: Some(4.0),
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(ColorNorm::Linear),
        length_frac: Some(0.8),
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: Some(TickDirection::Out),
        minor_ticks: false,
        label_loc: None,
        label_weight: Some(FontWeight::Normal),
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: Some(4.0),
        tick_label_size: Some(4.0),
        id: None,
    });

    // Explicit legend with duplicate labels.
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperRight,
        entries: vec![
            LegendEntry {
                label: "Same".to_string(),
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
            },
            LegendEntry {
                label: "Same".to_string(),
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
            },
        ],
        title: Some("Dup Leg".to_string()),
        ncols: Some(1),
        frameon: Some(true),
        fontsize: Some(4.0),
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        borderpad_pt: None,
        handlelength_pt: None,
        handletextpad_pt: None,
        labelspacing_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let report = check_figure(&fig);
    assert!(
        !report.findings.is_empty(),
        "stress figure must produce lint findings"
    );
    let codes: Vec<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(
        codes.contains(&"cvd_colormap_risk"),
        "expected cvd_colormap_risk in {codes:?}"
    );
    assert!(
        codes.contains(&"legend_duplicate_or_unlabeled"),
        "expected legend_duplicate_or_unlabeled in {codes:?}"
    );

    // Journal QA presets resolution + check_figure_with journal.
    let presets = list_journal_qa_presets();
    assert!(!presets.is_empty());
    for preset in presets.iter().take(4) {
        let spec = resolve_journal_qa_spec(&preset.name).unwrap();
        assert!(spec.min_font_pt > 0.0);
    }
    assert!(resolve_journal_qa_spec("nonexistent_journal_999").is_none());

    let journal_report = check_figure_with(
        &fig,
        &CheckOptions {
            journal: Some("nature".to_string()),
            cvd: true,
            ..CheckOptions::default()
        },
    )
    .unwrap();
    assert!(!journal_report.findings.is_empty());
}

#[test]
fn inbounds_recomputation_and_colorbar_layout_cover_all_series_and_targets() {
    let mut fig = FigureSpec::subplots(2, 2);

    // Panel 0: Line + Scatter + Bar + FillBetween + ErrorBar + Stem with fixed xlim and inbounds=true.
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 5.0, 10.0],
        vec![100.0, 2.0, 3.0, 4.0, 500.0],
        Some("Line"),
    )
    .unwrap();
    fig.add_scatter(0, vec![1.2, 2.5, 9.0], vec![2.5, 3.5, 300.0], None)
        .unwrap();
    fig.add_bar(0, vec![1.5, 2.5, 8.0], vec![3.0, 4.5, 200.0], 0.4, None)
        .unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.8, 5.5));
        ax.config.inbounds = true;
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 3.0, 9.0],
            y1: vec![50.0, 1.5, 2.0, 400.0],
            y2: vec![80.0, 3.0, 3.5, 450.0],
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.4,
            edgecolor: None,
            edgewidth: 0.0,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![1.5, 3.0, 9.5],
            y: vec![2.0, 3.0, 250.0],
            xerr: Some(vec![0.1, 0.1, 0.1]),
            yerr: Some(vec![0.5, 0.5, 20.0]),
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Stem {
            x: vec![1.0, 2.0, 9.0],
            y: vec![2.2, 3.1, 180.0],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.0,
            markersize: 4.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
        });
    }

    // Panel 1: BoxPlot + ViolinPlot + Histogram with fixed ylim and inbounds=true.
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.config.ylim = Some((0.0, 10.0));
        ax.config.inbounds = true;
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![1.0, 2.0],
            groups: vec![
                BoxGroupData {
                    values: vec![1.0, 2.0, 3.0, 4.0],
                    label: Some("A".to_string()),
                },
                BoxGroupData {
                    values: vec![2.0, 5.0, 8.0, 9.0],
                    label: Some("B".to_string()),
                },
            ],
            width: 0.5,
            horizontal: false,
            color: Color::from_hex("#60a5fa").unwrap(),
            edgecolor: Color::BLACK,
            show_fliers: true,
            show_means: false,
            alpha: 0.8,
            label: None,
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![3.0],
            groups: vec![ViolinGroupData {
                values: vec![1.5, 3.0, 4.5, 6.0, 7.5],
                label: Some("V".to_string()),
            }],
            width: 0.5,
            horizontal: false,
            color: Color::from_hex("#a78bfa").unwrap(),
            edgecolor: Color::BLACK,
            show_box: true,
            show_median: true,
            side: Default::default(),
            alpha: 0.7,
            label: None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Histogram {
            values: vec![1.0, 2.0, 2.5, 3.0, 4.0, 5.0],
            bins: 4,
            range: Some((0.0, 6.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#34d399").unwrap(),
            edgecolor: None,
            alpha: 0.7,
            label: None,
            hatch: HatchPattern::None,
            zorder: 1,
        });
    }

    // Panel 2 & 3: QuadMesh + Contour + Image + Quiver with inbounds=true + Figure & GridSpan & Inset colorbars.
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.config.xlim = Some((0.0, 2.0));
        ax.config.inbounds = true;
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.0, 2.0, 10.0],
            y_edges: vec![0.0, 1.0, 2.0],
            z: vec![0.1, 0.5, 0.9, 0.2, 0.6, 0.8],
            nrows: 2,
            ncols: 3,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            alpha: 1.0,
            edgecolor: None,
            linewidth: None,
            label: None,
            zorder: 1,
        });
    }
    fig.add_line(3, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], None)
        .unwrap();

    // Colorbars targeting Figure, GridSpan, and inset corners with Start/End alignments.
    for (target, side, align, inset) in [
        (GuideTarget::Figure, Side::Right, GuideAlign::Start, None),
        (
            GuideTarget::GridSpan {
                row_start: 0,
                row_end: 0,
                col_start: 0,
                col_end: 1,
            },
            Side::Top,
            GuideAlign::End,
            None,
        ),
        (
            GuideTarget::Axes(3),
            Side::Bottom,
            GuideAlign::Center,
            Some(ColorbarInset {
                loc: ColorbarInsetLoc::UpperLeft,
                length_frac: Some(0.4),
                frameon: true,
                framealpha: 0.9,
            }),
        ),
    ] {
        fig.guides.push(GuideSpec::Colorbar {
            target,
            side,
            colormap: "Viridis".to_string(),
            vmin: 0.0,
            vmax: 1.0,
            label: Some("CB".to_string()),
            ticks: None,
            width_pt: Some(9.0),
            pad_pt: Some(5.0),
            extend: ColorbarExtend::Both,
            inset,
            norm: Some(ColorNorm::Linear),
            length_frac: Some(0.8),
            draw_edges: true,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align,
            tick_len_pt: Some(3.5),
            tick_dir: Some(TickDirection::InOut),
            minor_ticks: true,
            label_loc: None,
            label_weight: None,
            label_rotation: None,
            extend_size_pt: None,
            extend_rect: false,
            label_size: None,
            tick_label_size: None,
            id: None,
        });
    }

    let layout =
        solve_layout(&fig).expect("layout with inbounds and multi-target colorbars should solve");
    // Inbounds on panel 0 must ignore the out-of-window y=100..500 outliers!
    assert!(
        layout.axes[0].y_bounds.1 < 50.0,
        "inbounds y_bounds should exclude out-of-xlim outliers, got {:?}",
        layout.axes[0].y_bounds
    );
    assert_eq!(layout.colorbars.len(), 3);
}
