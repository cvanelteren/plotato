use super::*;
use plotato_core::{AnnotationSpec, FigureSpec, Interpolation, SeriesSpec, StepMode};
use plotato_style::{Color, JournalPreset, LineStyle, MarkerShape, TextAlign};

fn make_line(color: Color, label: Option<&str>, ls: LineStyle) -> SeriesSpec {
    SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0, 3.0],
        y: vec![0.0, 1.0, 0.5, 2.0],
        label: label.map(ToString::to_string),
        color,
        linewidth: 1.5,
        linestyle: ls,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 4.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 1,
        bounds_override: None,
        exclude_from_bounds: false,
    }
}

#[test]
fn clean_okabe_ito_nature_figure_scores_100() {
    let mut fig = FigureSpec::subplots(1, 1);
    let nature = JournalPreset::nature();
    fig.theme = nature.to_theme();
    fig.size_in = Some((nature.width_in(1.0), nature.height_in(1.0, None)));
    fig.dpi = nature.dpi;

    let ax = &mut fig.axes[0];
    ax.series.push(make_line(
        Color::from_srgb_u8(0, 114, 178),
        Some("Control"),
        LineStyle::Solid,
    ));
    ax.series.push(make_line(
        Color::from_srgb_u8(230, 159, 0),
        Some("Treatment"),
        LineStyle::Solid,
    ));
    ax.config.title = Some("Response".to_string());
    ax.config.xlabel = Some("Time (s)".to_string());
    ax.config.ylabel = Some("Signal (mV)".to_string());
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

    let opts = CheckOptions {
        journal: Some("nature".to_string()),
        ..CheckOptions::default()
    };
    let report = check_figure_with(&fig, &opts).expect("check should succeed");
    assert!(report.ok, "expected ok, findings: {:?}", report.findings);
    assert_eq!(report.error_count, 0);
    assert_eq!(report.warning_count, 0);
    assert_eq!(report.score, 100, "findings: {:?}", report.findings);
}

#[test]
fn flags_cvd_red_green_and_skips_distinct_linestyle() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].config.xlabel = Some("X".to_string());
    fig.axes[0].config.ylabel = Some("Y".to_string());
    fig.axes[0].series.push(make_line(
        Color::from_srgb_u8(220, 30, 30),
        Some("Red"),
        LineStyle::Solid,
    ));
    fig.axes[0].series.push(make_line(
        Color::from_srgb_u8(30, 160, 40),
        Some("Green"),
        LineStyle::Solid,
    ));
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

    let report = check_figure(&fig);
    assert!(
        report
            .findings
            .iter()
            .any(|f| f.code == "cvd_palette_conflict"),
        "expected cvd_palette_conflict, got {:?}",
        report.findings
    );

    // Changing second series linestyle differentiates redundantly -> clears CVD conflict
    if let SeriesSpec::Line { linestyle, .. } = &mut fig.axes[0].series[1] {
        *linestyle = LineStyle::Dashed;
    }
    let report_dashed = check_figure(&fig);
    assert!(
        !report_dashed
            .findings
            .iter()
            .any(|f| f.code == "cvd_palette_conflict"),
        "distinct linestyle should clear cvd_palette_conflict, got {:?}",
        report_dashed.findings
    );
}

#[test]
fn flags_rainbow_colormap_low_contrast_small_font_and_journal_width() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((12.0, 4.0)); // ~304.8 mm >> Nature 183 mm
    fig.theme.font_size = 3.5;
    fig.theme.title_size = 3.5;
    fig.theme.title_color = Color::from_srgb_u8(230, 230, 230); // very low contrast on white
    fig.axes[0].config.title = Some("Tiny Pale Title".to_string());
    fig.axes[0].series.push(SeriesSpec::Image {
        data: vec![0.0, 1.0, 2.0, 3.0],
        nrows: 2,
        ncols: 2,
        extent: Some([0.0, 1.0, 0.0, 1.0]),
        colormap: "jet".to_string(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    fig.axes[0].annotations.push(AnnotationSpec {
        text: "Tiny".to_string(),
        x: 0.5,
        y: 0.5,
        color: Some(Color::from_srgb_u8(240, 240, 240)),
        font_size: Some(3.0),
        align: TextAlign::Center,
        valign: plotato_style::TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: None,
    });

    let opts = CheckOptions {
        journal: Some("nature".to_string()),
        ..CheckOptions::default()
    };
    let report = check_figure_with(&fig, &opts).unwrap();
    let codes: HashSet<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains("cvd_colormap_risk"), "codes={codes:?}");
    assert!(codes.contains("low_text_contrast"), "codes={codes:?}");
    assert!(codes.contains("font_too_small"), "codes={codes:?}");
    assert!(codes.contains("journal_width_mismatch"), "codes={codes:?}");
    assert!(codes.contains("missing_axis_labels"), "codes={codes:?}");
    assert!(!report.ok);
}

#[test]
fn rejects_invalid_options() {
    let fig = FigureSpec::subplots(1, 1);
    assert!(
        check_figure_with(
            &fig,
            &CheckOptions {
                journal: Some("not_a_journal".to_string()),
                ..CheckOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        check_figure_with(
            &fig,
            &CheckOptions {
                cvd_severity: 1.5,
                ..CheckOptions::default()
            }
        )
        .is_err()
    );
    assert!(
        check_figure_with(
            &fig,
            &CheckOptions {
                cvd_severity: f64::NAN,
                ..CheckOptions::default()
            }
        )
        .is_err()
    );
}

#[test]
fn heatmap_annotations_resolve_actual_cell_backdrop() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].config.xlabel = Some("Col".to_string());
    fig.axes[0].config.ylabel = Some("Row".to_string());
    fig.axes[0].series.push(SeriesSpec::Image {
        data: vec![0.0, 1.0, 1.0, 0.0],
        nrows: 2,
        ncols: 2,
        extent: Some([-0.5, 1.5, -0.5, 1.5]),
        colormap: "gray".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    // White text on black cell (0,0), black text on white cell (1,0) -> high contrast!
    for &(x, y, txt, col) in &[
        (0.0, 0.0, "0", Color::WHITE),
        (1.0, 0.0, "1", Color::BLACK),
        (0.0, 1.0, "1", Color::BLACK),
        (1.0, 1.0, "0", Color::WHITE),
    ] {
        fig.axes[0].annotations.push(AnnotationSpec {
            text: txt.to_string(),
            x,
            y,
            color: Some(col),
            font_size: Some(8.0),
            align: TextAlign::Center,
            valign: plotato_style::TextVAlign::Center,
            font_weight: FontWeight::Normal,
            italic: false,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            clip_on: None,
        });
    }
    let report = check_figure(&fig);
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "low_text_contrast"),
        "heatmap white-on-black cell text should not trigger low_text_contrast: {:?}",
        report.findings
    );
}

#[test]
fn nested_twin_panel_inset_rotated_y_pie_and_marker_differentiation() {
    use plotato_core::{GridCell, InsetSpec, PanelSpec, Side};

    // 1. Nested twin_x, panel, and inset are linted recursively
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].config.xlabel = Some("X".to_string());
    fig.axes[0].config.ylabel = Some("Y".to_string());
    fig.axes[0].series.push(make_line(
        Color::from_srgb_u8(0, 114, 178),
        Some("Main"),
        LineStyle::Solid,
    ));

    let make_bad_child = |id: usize| {
        let mut child = AxesSpec::new(
            id,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        child.series.push(make_line(
            Color::from_srgb_u8(220, 30, 30),
            Some("R"),
            LineStyle::Solid,
        ));
        child.series.push(make_line(
            Color::from_srgb_u8(30, 160, 40),
            Some("G"),
            LineStyle::Solid,
        ));
        child.annotations.push(AnnotationSpec {
            text: "Tiny".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::WHITE),
            font_size: Some(2.0),
            align: TextAlign::Center,
            valign: plotato_style::TextVAlign::Center,
            font_weight: FontWeight::Normal,
            italic: false,
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            clip_on: None,
        });
        child
    };

    fig.axes[0].twin_x = Some(Box::new(make_bad_child(10)));
    fig.axes[0].panels.push(PanelSpec {
        side: Side::Right,
        width_pt: 72.0,
        pad_pt: 8.0,
        share: false,
        axes: Box::new(make_bad_child(11)),
    });
    fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.1, 0.1, 0.3, 0.3],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(make_bad_child(12)),
    });

    let report = check_figure(&fig);
    let codes: HashSet<&str> = report.findings.iter().map(|f| f.code.as_str()).collect();
    assert!(codes.contains("cvd_palette_conflict"));
    assert!(codes.contains("font_too_small"));
    assert!(codes.contains("low_text_contrast"));
    assert_eq!(report.summary["series_count"], 7);

    // 2. Rotated 90-degree y-tick labels trigger tick_label_overlap
    let mut fig_y = FigureSpec::subplots(1, 1);
    fig_y.size_in = Some((4.0, 2.5));
    fig_y.axes[0].config.xlabel = Some("X".to_string());
    fig_y.axes[0].config.ylabel = Some("Y".to_string());
    fig_y.axes[0].config.tick_rotation_y = 90.0;
    let ys: Vec<f64> = (0..10).map(|i| i as f64).collect();
    fig_y.axes[0].config.yticks = Some(ys.clone());
    fig_y.axes[0].config.yticklabels = Some((0..10).map(|i| format!("Long label {i}")).collect());
    fig_y.axes[0].series.push(SeriesSpec::Line {
        x: ys.clone(),
        y: ys,
        label: None,
        color: Color::from_srgb_u8(0, 114, 178),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 4.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 1,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    assert!(
        check_figure(&fig_y)
            .findings
            .iter()
            .any(|f| f.code == "tick_label_overlap")
    );

    // 3. Directly labeled pie does NOT trigger legend_duplicate_or_unlabeled
    let mut fig_pie = FigureSpec::subplots(1, 1);
    fig_pie.axes[0].series.push(SeriesSpec::Pie {
        values: vec![1.0, 2.0, 3.0],
        labels: vec!["Apple".into(), "Berry".into(), "Cherry".into()],
        colors: vec![
            Color::from_srgb_u8(0, 114, 178),
            Color::from_srgb_u8(230, 159, 0),
            Color::from_srgb_u8(0, 158, 115),
        ],
        explode: vec![],
        start_angle_deg: 0.0,
        show_pct: false,
        alpha: 1.0,
        zorder: 1,
    });
    assert!(
        !check_figure(&fig_pie)
            .findings
            .iter()
            .any(|f| f.code == "legend_duplicate_or_unlabeled")
    );

    // 4. Marked line vs unmarked line clears cvd_palette_conflict
    let mut fig_mk = FigureSpec::subplots(1, 1);
    fig_mk.axes[0].config.xlabel = Some("X".to_string());
    fig_mk.axes[0].config.ylabel = Some("Y".to_string());
    let mut marked = make_line(
        Color::from_srgb_u8(220, 30, 30),
        Some("A"),
        LineStyle::Solid,
    );
    if let SeriesSpec::Line { marker, .. } = &mut marked {
        *marker = MarkerShape::Circle;
    }
    fig_mk.axes[0].series.push(marked);
    fig_mk.axes[0].series.push(make_line(
        Color::from_srgb_u8(30, 160, 40),
        Some("B"),
        LineStyle::Solid,
    ));
    fig_mk.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);
    assert!(
        !check_figure(&fig_mk)
            .findings
            .iter()
            .any(|f| f.code == "cvd_palette_conflict")
    );
}

fn legend_contrast_fig() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(make_line(
        Color::from_hex("#0072b2").unwrap(),
        Some("Alpha"),
        LineStyle::Solid,
    ));
    fig.axes[0].series.push(make_line(
        Color::from_hex("#d55e00").unwrap(),
        Some("Beta"),
        LineStyle::Dashed,
    ));
    fig.add_legend(
        plotato_core::GuideTarget::Axes(0),
        plotato_core::LegendLocation::UpperRight,
        None,
        None,
    );
    fig
}

fn legend_contrast_findings(fig: &FigureSpec) -> Vec<String> {
    check_figure(fig)
        .findings
        .iter()
        .filter(|f| f.code == "low_text_contrast")
        .filter(|f| f.message.starts_with("legend[0] "))
        .map(|f| f.message.clone())
        .collect()
}

#[test]
fn legend_contrast_uses_effective_item_text_color() {
    let mut fig = legend_contrast_fig();
    assert!(legend_contrast_findings(&fig).is_empty());

    // A near-white per-entry label on the default white legend frame is flagged.
    if let Some(plotato_core::GuideSpec::Legend { entries, .. }) = fig.guides.last_mut() {
        entries[1].text_color = Some(Color::from_hex("#f4f4f4").unwrap());
    }
    let findings = legend_contrast_findings(&fig);
    assert_eq!(findings.len(), 1, "{findings:?}");
    assert!(findings[0].contains("#f4f4f4"), "{findings:?}");

    // A legend-wide light label color flags the remaining (non-overridden) entry too.
    if let Some(plotato_core::GuideSpec::Legend { label_color, .. }) = fig.guides.last_mut() {
        *label_color = Some(Color::from_hex("#eeeeee").unwrap());
    }
    let findings = legend_contrast_findings(&fig);
    assert_eq!(findings.len(), 2, "{findings:?}");

    // Light label text on a dark legend frame passes.
    if let Some(plotato_core::GuideSpec::Legend {
        entries, facecolor, ..
    }) = fig.guides.last_mut()
    {
        entries[1].text_color = None;
        *facecolor = Some(Color::from_hex("#111111").unwrap());
    }
    assert!(legend_contrast_findings(&fig).is_empty());
}

#[test]
fn annotation_contrast_resolves_bar_and_patch_backdrops_in_zorder() {
    use plotato_core::PatchSpec;
    use plotato_style::{HatchPattern, TextVAlign};

    let mk_ann = |text: &str, x: f64, y: f64, color: Color| AnnotationSpec {
        text: text.to_string(),
        x,
        y,
        color: Some(color),
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: None,
    };

    let ann_contrast_findings = |fig: &FigureSpec| -> Vec<String> {
        check_figure(fig)
            .findings
            .into_iter()
            .filter(|f| f.code == "low_text_contrast" && f.message.contains("annotation"))
            .map(|f| f.message)
            .collect()
    };

    // 1. White text inside a dark vertical bar passes; dark text inside the bar warns;
    //    white text outside the bar warns.
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(SeriesSpec::Bar {
        positions: vec![1.0, 2.0],
        heights: vec![10.0, 8.0],
        bottoms: Some(vec![0.0, 2.0]),
        width: 0.8,
        horizontal: false,
        color: Color::from_hex("#102030").unwrap(),
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    fig.axes[0]
        .annotations
        .push(mk_ann("OK", 1.0, 5.0, Color::WHITE));
    fig.axes[0]
        .annotations
        .push(mk_ann("OK2", 2.0, 6.0, Color::WHITE));
    assert!(
        ann_contrast_findings(&fig).is_empty(),
        "white annotations inside dark vertical bars must pass contrast: {:?}",
        ann_contrast_findings(&fig)
    );

    // Dark text inside dark bar still warns
    fig.axes[0]
        .annotations
        .push(mk_ann("Low", 1.0, 4.0, Color::from_hex("#182838").unwrap()));
    // White text outside bar (below stacked bottom y=2.0 at x=2.0) warns against white ax_bg
    fig.axes[0]
        .annotations
        .push(mk_ann("Outside", 2.0, 0.5, Color::WHITE));
    let warns = ann_contrast_findings(&fig);
    assert_eq!(
        warns.len(),
        2,
        "expected 2 contrast warnings, got {warns:?}"
    );

    // 2. Horizontal bar with nonzero baseline
    let mut fig_h = FigureSpec::subplots(1, 1);
    fig_h.axes[0].series.push(SeriesSpec::Bar {
        positions: vec![1.0],
        heights: vec![6.0],
        bottoms: Some(vec![2.0]),
        width: 0.8,
        horizontal: true,
        color: Color::from_hex("#112233").unwrap(),
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        label: None,
        category_labels: None,
        hatch: HatchPattern::None,
        zorder: 2,
    });
    fig_h.axes[0]
        .annotations
        .push(mk_ann("InsideH", 5.0, 1.0, Color::WHITE));
    assert!(ann_contrast_findings(&fig_h).is_empty());

    // 3. Filled PatchSpec variants (Rect, Circle, Polygon, HSpan, VSpan)
    let mut fig_p = FigureSpec::subplots(1, 1);
    let dark = Color::from_hex("#141a24").unwrap();
    fig_p.axes[0].patches.push(PatchSpec::Rect {
        x: 0.0,
        y: 0.0,
        width: 2.0,
        height: 2.0,
        facecolor: dark,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(2),
    });
    fig_p.axes[0].patches.push(PatchSpec::Circle {
        cx: 5.0,
        cy: 1.0,
        radius: 1.0,
        facecolor: dark,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(2),
    });
    fig_p.axes[0].patches.push(PatchSpec::Polygon {
        points: vec![[8.0, 0.0], [10.0, 0.0], [9.0, 2.0]],
        facecolor: dark,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(2),
        exclude_from_bounds: false,
    });
    fig_p.axes[0].patches.push(PatchSpec::HSpan {
        ymin: 4.0,
        ymax: 6.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: dark,
        alpha: 1.0,
        edgecolor: None,
        label: None,
        hatch: HatchPattern::None,
        linewidth: None,
        zorder: None,
    });
    fig_p.axes[0].patches.push(PatchSpec::VSpan {
        xmin: 12.0,
        xmax: 14.0,
        ymin_frac: 0.0,
        ymax_frac: 1.0,
        color: dark,
        alpha: 1.0,
        edgecolor: None,
        label: None,
        hatch: HatchPattern::None,
        linewidth: None,
        zorder: None,
    });
    fig_p.axes[0]
        .annotations
        .push(mk_ann("RectOK", 1.0, 1.0, Color::WHITE));
    fig_p.axes[0]
        .annotations
        .push(mk_ann("CircleOK", 5.0, 1.0, Color::WHITE));
    fig_p.axes[0]
        .annotations
        .push(mk_ann("PolyOK", 9.0, 0.8, Color::WHITE));
    fig_p.axes[0]
        .annotations
        .push(mk_ann("HSpanOK", 3.0, 5.0, Color::WHITE));
    fig_p.axes[0]
        .annotations
        .push(mk_ann("VSpanOK", 13.0, 1.0, Color::WHITE));
    assert!(
        ann_contrast_findings(&fig_p).is_empty(),
        "white annotations inside dark patches must pass contrast: {:?}",
        ann_contrast_findings(&fig_p)
    );

    // 4. Z-order: a white Rect above a dark bar overrides the backdrop to white -> white text warns
    fig_p.axes[0].patches.push(PatchSpec::Rect {
        x: 0.5,
        y: 0.5,
        width: 1.0,
        height: 1.0,
        facecolor: Color::WHITE,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(5),
    });
    let z_warns = ann_contrast_findings(&fig_p);
    assert_eq!(
        z_warns.len(),
        1,
        "white Rect at higher zorder must expose low contrast for white text: {z_warns:?}"
    );
}
