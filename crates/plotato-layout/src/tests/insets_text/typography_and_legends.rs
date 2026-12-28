use super::*;

#[test]
fn theme_override_and_axes_config_typography_and_grid_overrides() {
    use plotato_core::{AbcConfig, AbcLocation, ThemeOverride};
    use plotato_style::{FontWeight, LineStyle};

    let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Main Suptitle");
    fig.grid.span_x = false;
    fig.grid.span_y = false;
    fig.abc = Some(AbcConfig {
        style: "(a)".into(),
        loc: AbcLocation::UpperLeftOuter,
    });
    fig.theme_override = Some(ThemeOverride {
        grid_linestyle: Some(LineStyle::Dashed),
        title_weight: Some(FontWeight::Bold),
        title_color: Some(Color::from_hex("#112233").unwrap()),
        label_pad: Some(9.0),
        suptitle_size: Some(15.0),
        suptitle_weight: Some(FontWeight::Normal),
        suptitle_pad: Some(11.0),
        abc_size: Some(13.0),
        abc_weight: Some(FontWeight::Medium),
        abc_color: Some(Color::from_hex("#445566").unwrap()),
        ..ThemeOverride::default()
    });
    for ax in &mut fig.axes {
        ax.config.title = Some("Panel".into());
        ax.config.xlabel = Some("X".into());
        ax.config.ylabel = Some("Y".into());
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    }
    // Per-axes overrides on axes 1
    fig.axes[1].config.title_weight = Some(FontWeight::Normal);
    fig.axes[1].config.title_color = Some(Color::from_hex("#aa0000").unwrap());
    fig.axes[1].config.abc_size = Some(16.0);
    fig.axes[1].config.abc_color = Some(Color::from_hex("#00aa00").unwrap());
    fig.axes[1].config.label_pad_x = Some(14.0);
    fig.axes[1].config.label_pad_y = Some(16.0);
    fig.axes[1].config.grid_linestyle = Some(LineStyle::Dotted);
    fig.axes[1].config.grid_linewidth = Some(1.2);
    fig.axes[1].config.grid_alpha = Some(0.4);
    fig.axes[1].config.spine_linewidth = Some(1.5);

    let layout = solve_layout(&fig).unwrap();
    let sup = layout.suptitle.as_ref().unwrap();
    assert!((sup.font_size - 15.0).abs() < 1e-9);
    assert_eq!(sup.weight, FontWeight::Normal);

    // Axes 0 inherits ThemeOverride
    let a0 = &layout.axes[0];
    assert_eq!(layout.theme.grid_linestyle, LineStyle::Dashed);
    assert_eq!(a0.title.as_ref().unwrap().weight, FontWeight::Bold);
    assert_eq!(a0.title.as_ref().unwrap().color.to_hex(), "#112233");
    assert!((a0.abc_label.as_ref().unwrap().font_size - 13.0).abs() < 1e-9);
    assert_eq!(a0.abc_label.as_ref().unwrap().weight, FontWeight::Medium);
    assert_eq!(a0.abc_label.as_ref().unwrap().color.to_hex(), "#445566");

    // Axes 1 uses per-axes overrides
    let a1 = &layout.axes[1];
    assert_eq!(a1.title.as_ref().unwrap().weight, FontWeight::Normal);
    assert_eq!(a1.title.as_ref().unwrap().color.to_hex(), "#aa0000");
    assert!((a1.abc_label.as_ref().unwrap().font_size - 16.0).abs() < 1e-9);
    assert_eq!(a1.abc_label.as_ref().unwrap().color.to_hex(), "#00aa00");
    assert_eq!(a1.grid_linestyle, Some(LineStyle::Dotted));
    assert_eq!(a1.grid_linewidth, Some(1.2));
    assert_eq!(a1.grid_alpha, Some(0.4));
    assert_eq!(a1.spine_linewidth, Some(1.5));
    assert!(a1.xlabel.as_ref().unwrap().y > a0.xlabel.as_ref().unwrap().y + 4.0);
}

#[test]
fn legend_columnspacing_pad_and_bbox_to_anchor() {
    use plotato_core::GuideAlign;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
        .unwrap();
    let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));

    // 1. Larger columnspacing widens 2-column legend box
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperLeft,
        entries: entries.clone(),
        title: None,
        ncols: Some(2),
        frameon: Some(true),
        fontsize: None,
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
        columnspacing_pt: Some(4.0),
        pad_pt: Some(3.0),
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperLeft,
        entries: entries.clone(),
        title: None,
        ncols: Some(2),
        frameon: Some(true),
        fontsize: None,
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
        columnspacing_pt: Some(24.0),
        pad_pt: Some(10.0),
        bbox_to_anchor: Some([0.5, 0.25]),
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let l_tight = &layout.legends[0];
    let l_wide = &layout.legends[1];
    let pb = layout.axes[0].plot_box;

    // Width increases by (24 - 4) + 2*(10 - 3) = 34pt
    assert!(
        ((l_wide.box_rect.width - l_tight.box_rect.width) - 34.0).abs() < 1e-6,
        "expected +34pt width delta, got {}",
        l_wide.box_rect.width - l_tight.box_rect.width
    );
    // UpperLeft with bbox_to_anchor=[0.5, 0.25] places top-left at (pb.x + 0.5*w, pb.bottom - 0.25*h)
    assert!((l_wide.box_rect.x - (pb.x + 0.5 * pb.width)).abs() < 1e-6);
    assert!((l_wide.box_rect.y - (pb.bottom() - 0.25 * pb.height)).abs() < 1e-6);
    assert_eq!(l_wide.columnspacing_pt, Some(24.0));
    assert_eq!(l_wide.pad_pt, Some(10.0));
    assert_eq!(l_wide.bbox_to_anchor, Some([0.5, 0.25]));
}

#[test]
fn explicit_wspace_hspace_set_exact_inter_panel_gap() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;
    for ax in &mut fig.axes {
        ax.config.xlabel = Some("Time".into());
        ax.config.ylabel = Some("Signal".into());
        ax.series
            .push(line_series(vec![0.0, 100.0], vec![0.0, 100.0], None));
    }
    fig.grid.wspace_pt = Some(14.0);
    fig.grid.hspace_pt = Some(20.0);

    let layout = solve_layout(&fig).unwrap();
    let gap_x = layout.axes[1].plot_box.x - layout.axes[0].plot_box.right();
    let gap_y = layout.axes[2].plot_box.y - layout.axes[0].plot_box.bottom();
    assert!(
        (gap_x - 14.0).abs() < 1e-6,
        "expected exact wspace gap 14pt, got {gap_x}"
    );
    assert!(
        (gap_y - 20.0).abs() < 1e-6,
        "expected exact hspace gap 20pt, got {gap_y}"
    );
}

#[test]
fn dejavu_sans_theme_override_widens_legend_layout_over_default() {
    let label = "Wide Legend iiiii Label";
    let mut fig_def = FigureSpec::subplots(1, 1);
    fig_def
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some(label))
        .unwrap();
    fig_def.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    // Monospace is installed on Linux, macOS, and Windows and always measures wider
    // than proportional sans-serif on narrow-glyph strings like "iiiii".
    let mut fig_mono = fig_def.clone();
    fig_mono.theme_override = Some(plotato_core::ThemeOverride {
        font_family: Some("monospace".into()),
        ..plotato_core::ThemeOverride::default()
    });

    let lay_def = solve_layout(&fig_def).unwrap();
    let lay_mono = solve_layout(&fig_mono).unwrap();
    assert!(
        lay_mono.legends[0].box_rect.width > lay_def.legends[0].box_rect.width + 4.0,
        "monospace legend should reserve wider box ({} vs {})",
        lay_mono.legends[0].box_rect.width,
        lay_def.legends[0].box_rect.width
    );

    // When host sans-serif is narrower than DejaVu Sans (e.g., TeX Gyre Heros / Helvetica
    // alongside DejaVu Sans), the DejaVu Sans override must also widen the legend box.
    let w_def = plotato_style::measure_text_size_for_family(label, 9.0, false, "sans-serif").0;
    let w_dj = plotato_style::measure_text_size_for_family(label, 9.0, false, "DejaVu Sans").0;
    if w_dj > w_def + 1.0 {
        let mut fig_dj = fig_def.clone();
        fig_dj.theme_override = Some(plotato_core::ThemeOverride {
            font_family: Some("DejaVu Sans".into()),
            ..plotato_core::ThemeOverride::default()
        });
        let lay_dj = solve_layout(&fig_dj).unwrap();
        assert!(
            lay_dj.legends[0].box_rect.width > lay_def.legends[0].box_rect.width + 1.0,
            "DejaVu Sans legend should reserve wider box ({} vs {})",
            lay_dj.legends[0].box_rect.width,
            lay_def.legends[0].box_rect.width
        );
    }
}

#[test]
fn anchored_legend_reserves_overhang_and_honors_4_tuple_size() {
    use plotato_core::GuideAlign;

    // 1. Overhanging anchor (1.02, 1.0) with UpperLeft must fit strictly inside figure canvas
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Series A"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Series B"))
        .unwrap();
    let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperLeft,
        entries: entries.clone(),
        title: None,
        ncols: Some(1),
        frameon: Some(true),
        fontsize: None,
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
        bbox_to_anchor: Some([1.02, 1.0]),
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });
    let layout = solve_layout(&fig).unwrap();
    let leg = &layout.legends[0];
    let pb = layout.axes[0].plot_box;
    assert!(
        leg.box_rect.x >= pb.right(),
        "anchored legend at x=1.02 should sit to the right of plot_box"
    );
    assert!(
        leg.box_rect.right() <= layout.figure_width_pt + 1e-6,
        "anchored legend right ({}) must fit inside figure width ({})",
        leg.box_rect.right(),
        layout.figure_width_pt
    );

    // 2. 4-tuple (0.1, 0.2, 0.6, 0.5) with LowerRight aligns bottom-right to (x+w, y)
    let mut fig4 = FigureSpec::subplots(1, 1);
    fig4.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("S1"))
        .unwrap();
    fig4.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::LowerRight,
        entries,
        title: None,
        ncols: Some(1),
        frameon: Some(true),
        fontsize: None,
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
        bbox_to_anchor: Some([0.1, 0.2]),
        bbox_to_anchor_size: Some([0.6, 0.5]),
        label_color: None,
        title_color: None,
        id: None,
    });
    let lay4 = solve_layout(&fig4).unwrap();
    let pb4 = lay4.axes[0].plot_box;
    let leg4 = &lay4.legends[0];
    assert!((leg4.box_rect.right() - (pb4.x + 0.7 * pb4.width)).abs() < 1e-6);
    assert!((leg4.box_rect.bottom() - (pb4.bottom() - 0.2 * pb4.height)).abs() < 1e-6);
    assert_eq!(leg4.bbox_to_anchor_size, Some([0.6, 0.5]));
}

#[test]
fn unshared_2x2_span_suppresses_all_duplicate_axis_labels() {
    let mut fig = FigureSpec::subplots(2, 2);
    fig.grid.share_x = ShareMode::None;
    fig.grid.share_y = ShareMode::None;
    fig.grid.span_x = true;
    fig.grid.span_y = true;
    for ax in &mut fig.axes {
        ax.config.xlabel = Some("X".into());
        ax.config.ylabel = Some("Y".into());
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    }
    let layout = solve_layout(&fig).unwrap();
    for ax in &layout.axes {
        assert!(
            ax.xlabel.is_none(),
            "axes {} should not duplicate spanned xlabel",
            ax.axes_id
        );
        assert!(
            ax.ylabel.is_none(),
            "axes {} should not duplicate spanned ylabel",
            ax.axes_id
        );
    }
    let x_spans: Vec<_> = layout
        .span_labels
        .iter()
        .filter(|s| s.text == "X")
        .collect();
    let y_spans: Vec<_> = layout
        .span_labels
        .iter()
        .filter(|s| s.text == "Y")
        .collect();
    assert_eq!(x_spans.len(), 1);
    assert_eq!(y_spans.len(), 1);
}

#[test]
fn asymmetric_errorbar_bounds_honor_xerr_low_and_yerr_low() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![10.0],
        y: vec![10.0],
        xerr: Some(vec![1.0]),
        yerr: Some(vec![1.0]),
        xerr_low: Some(vec![6.0]),
        yerr_low: Some(vec![7.0]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 1.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let layout = solve_layout(&fig).unwrap();
    assert!(layout.axes[0].x_bounds.0 <= 4.0);
    assert!(layout.axes[0].x_bounds.1 >= 11.0);
    assert!(layout.axes[0].y_bounds.0 <= 3.0);
    assert!(layout.axes[0].y_bounds.1 >= 11.0);
}

#[test]
fn asymmetric_errorbar_nan_arm_does_not_mirror_other_side() {
    // Upper-only: yerr=[0.4], yerr_low=[NaN] must NOT expand lower y_bounds below ~5.0
    let mut fig_up = FigureSpec::subplots(1, 1);
    fig_up.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![5.0],
        y: vec![5.0],
        xerr: Some(vec![0.4]),
        yerr: Some(vec![0.4]),
        xerr_low: Some(vec![f64::NAN]),
        yerr_low: Some(vec![f64::NAN]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 0.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let lay_up = solve_layout(&fig_up).unwrap();
    assert!(
        lay_up.axes[0].x_bounds.0 >= 4.95,
        "xerr_low=NaN must not mirror xerr downward: {:?}",
        lay_up.axes[0].x_bounds
    );
    assert!(lay_up.axes[0].x_bounds.1 >= 5.4);
    assert!(
        lay_up.axes[0].y_bounds.0 >= 4.95,
        "yerr_low=NaN must not mirror yerr downward: {:?}",
        lay_up.axes[0].y_bounds
    );
    assert!(lay_up.axes[0].y_bounds.1 >= 5.4);

    // Lower-only: yerr=[NaN], yerr_low=[0.2] must NOT expand upper y_bounds above ~5.0
    let mut fig_dn = FigureSpec::subplots(1, 1);
    fig_dn.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![5.0],
        y: vec![5.0],
        xerr: None,
        yerr: Some(vec![f64::NAN]),
        xerr_low: None,
        yerr_low: Some(vec![0.2]),
        color: Color::BLACK,
        ecolor: None,
        linewidth: 0.0,
        elinewidth: None,
        capsize: 3.0,
        capthick: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let lay_dn = solve_layout(&fig_dn).unwrap();
    assert!(lay_dn.axes[0].y_bounds.0 <= 4.8);
    assert!(
        lay_dn.axes[0].y_bounds.1 <= 5.05,
        "yerr=NaN must not mirror yerr_low upward: {:?}",
        lay_dn.axes[0].y_bounds
    );
}
