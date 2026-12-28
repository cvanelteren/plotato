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
        font_family: None,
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
            font_family: None,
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
            font_family: None,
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
        font_family: None,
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

#[test]
fn qa_detects_overlapping_annotations_and_annotation_legend_overlap() {
    use plotato_style::TextVAlign;

    let mk_ann = |text: &str, x: f64, y: f64| AnnotationSpec {
        text: text.to_string(),
        x,
        y,
        color: Some(Color::BLACK),
        font_size: Some(10.0),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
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
        font_family: None,
    };

    // 1. Two annotations placed at nearly the same location collide -> text_overlap
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 3.0));
    fig.axes[0].config.xlabel = Some("Time ($t$)".to_string());
    fig.axes[0].config.ylabel = Some("Signal ($y$)".to_string());
    fig.axes[0].series.push(make_line(
        Color::from_srgb_u8(0, 114, 178),
        Some("Series A"),
        LineStyle::Solid,
    ));
    fig.axes[0]
        .annotations
        .push(mk_ann("Peak Alpha", 0.50, 0.50));
    fig.axes[0]
        .annotations
        .push(mk_ann("Peak Beta", 0.51, 0.50));

    let rep = check_figure(&fig);
    let overlaps: Vec<&CheckFinding> = rep
        .issues()
        .iter()
        .filter(|f| f.code == "text_overlap")
        .collect();
    assert!(
        !overlaps.is_empty(),
        "expected text_overlap, got: {:?}",
        rep.findings
    );
    assert!(overlaps[0].element.is_some());
    assert!(overlaps[0].metric.is_some());
    assert!(overlaps[0].fix_hint().is_some());

    // 2. Annotation colliding with an upper-right legend triggers text_overlap
    let mut fig_leg = FigureSpec::subplots(1, 1);
    fig_leg.size_in = Some((4.0, 3.0));
    fig_leg.axes[0].config.xlabel = Some("Time ($t$)".to_string());
    fig_leg.axes[0].config.ylabel = Some("Signal ($y$)".to_string());
    fig_leg.axes[0].series.push(make_line(
        Color::from_srgb_u8(0, 114, 178),
        Some("Control"),
        LineStyle::Solid,
    ));
    fig_leg.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    fig_leg.axes[0]
        .annotations
        .push(mk_ann("Legend Collision Label", 0.85, 0.90));

    let rep_leg = check_figure(&fig_leg);
    assert!(
        rep_leg
            .findings
            .iter()
            .any(|f| f.code == "text_overlap" && f.message.contains("legend[0]")),
        "expected annotation vs legend overlap, got: {:?}",
        rep_leg.findings
    );
}

#[test]
fn qa_detects_clipped_annotation_and_low_series_contrast() {
    use plotato_style::{HatchPattern, TextVAlign};

    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.5, 2.5));
    fig.axes[0].config.xlabel = Some("Time ($t$)".to_string());
    fig.axes[0].config.ylabel = Some("Signal ($y$)".to_string());
    // Pale near-white line on white background -> low_series_contrast
    fig.axes[0].series.push(make_line(
        Color::from_srgb_u8(248, 248, 248),
        Some("Faint"),
        LineStyle::Solid,
    ));
    // Translucent confidence band should NOT trigger low_series_contrast
    fig.axes[0].series.push(SeriesSpec::FillBetween {
        x: vec![0.0, 1.0, 2.0, 3.0],
        y1: vec![0.0, 0.5, 0.2, 1.0],
        y2: vec![0.5, 1.2, 0.8, 1.8],
        color: Color::from_srgb_u8(200, 210, 220),
        alpha: 0.2,
        edgecolor: None,
        edgewidth: 0.0,
        label: Some("Band".to_string()),
        hatch: HatchPattern::None,
        zorder: 0,
    });
    // Axes annotation clipped against plot_box (clip_on=Some(true)) -> canvas_clipping
    fig.axes[0].annotations.push(AnnotationSpec {
        text: "Clipped Off-Canvas Annotation".to_string(),
        x: 1.45,
        y: 0.5,
        color: Some(Color::BLACK),
        font_size: Some(9.0),
        align: TextAlign::Left,
        valign: TextVAlign::Center,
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
        clip_on: Some(true),
        font_family: None,
    });

    let rep = check_figure(&fig);
    let series_contrast: Vec<&CheckFinding> = rep
        .findings
        .iter()
        .filter(|f| f.code == "low_series_contrast")
        .collect();
    assert_eq!(series_contrast.len(), 1, "{:?}", rep.findings);
    assert!(series_contrast[0].message.contains("Faint"));

    assert!(
        rep.findings
            .iter()
            .any(|f| f.code == "canvas_clipping" && f.message.contains("annotation[0]")),
        "expected clipped annotation finding, got: {:?}",
        rep.findings
    );
}

#[test]
fn qa_presets_a4_single_double_col_custom_spec_height_and_strict_mode() {
    // Verify built-in QA preset catalog includes all expected presets
    let presets = list_journal_qa_presets();
    let names: HashSet<&str> = presets.iter().map(|p| p.name.as_str()).collect();
    for expected in [
        "nature",
        "science",
        "pnas",
        "a4",
        "single_col",
        "double_col",
    ] {
        assert!(names.contains(expected), "missing preset {expected}");
    }
    assert!(resolve_journal_qa_spec("1col").is_some());
    assert!(resolve_journal_qa_spec("double-column").is_some());

    // Clean single_col figure (89 mm = 3.504 in) passes even in strict mode
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((89.0 / MM_PER_INCH, 65.0 / MM_PER_INCH));
    fig.axes[0].config.xlabel = Some("Time ($t$)".to_string());
    fig.axes[0].config.ylabel = Some("Signal ($y$)".to_string());
    fig.axes[0].series.push(make_line(
        Color::from_srgb_u8(0, 114, 178),
        Some("Signal"),
        LineStyle::Solid,
    ));

    let strict_ok = check_figure_with(
        &fig,
        &CheckOptions {
            journal: Some("single_col".to_string()),
            strict: true,
            ..CheckOptions::default()
        },
    )
    .unwrap();
    assert!(strict_ok.ok, "findings: {:?}", strict_ok.findings);
    assert!(strict_ok.strict);
    assert_eq!(strict_ok.score, 100);
    assert!(strict_ok.summary_text().contains("PASS"));

    // Warning-only width mismatch passes with strict=false, fails with strict=true
    let mut wide_fig = fig.clone();
    wide_fig.size_in = Some((180.0 / MM_PER_INCH, 320.0 / MM_PER_INCH)); // > A4 height 297mm, != single_col width

    let non_strict = check_figure_with(
        &wide_fig,
        &CheckOptions {
            journal: Some("a4".to_string()),
            strict: false,
            ..CheckOptions::default()
        },
    )
    .unwrap();
    assert!(non_strict.ok);
    assert!(
        non_strict
            .findings
            .iter()
            .any(|f| f.code == "journal_height_exceeded"),
        "expected journal_height_exceeded, got {:?}",
        non_strict.findings
    );

    let strict_fail = check_figure_with(
        &wide_fig,
        &CheckOptions {
            journal: Some("a4".to_string()),
            strict: true,
            ..CheckOptions::default()
        },
    )
    .unwrap();
    assert!(!strict_fail.ok);
    assert!(strict_fail.warning_count >= 1);

    // Custom JournalQaSpec
    let custom = JournalQaSpec {
        name: "my_journal".to_string(),
        display_name: Some("My Journal".to_string()),
        col1_mm: 80.0,
        col15_mm: None,
        col2_mm: 165.0,
        max_height_mm: Some(200.0),
        min_font_pt: 7.0,
        min_dpi: 300.0,
        font_family: "sans-serif".to_string(),
    };
    let custom_rep = check_figure_with(
        &fig,
        &CheckOptions {
            journal_spec: Some(custom),
            strict: true,
            ..CheckOptions::default()
        },
    )
    .unwrap();
    assert_eq!(custom_rep.journal.as_deref(), Some("my_journal"));
    assert!(!custom_rep.ok);
    assert!(
        custom_rep
            .findings
            .iter()
            .any(|f| f.code == "journal_width_mismatch")
    );
}
