use super::*;

#[test]
fn real_glyph_metrics_and_rich_mathtext_size_layout_accurately() {
    // Wide vs narrow legend labels reflect real glyph widths
    let mut fig_wide = FigureSpec::subplots(1, 1);
    fig_wide
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("WWWWWWWWWW"))
        .unwrap();
    fig_wide.add_legend(
        plotato_core::GuideTarget::Axes(0),
        plotato_core::LegendLocation::UpperRight,
        None,
        None,
    );
    let mut fig_narrow = FigureSpec::subplots(1, 1);
    fig_narrow
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("iiiiiiiiii"))
        .unwrap();
    fig_narrow.add_legend(
        plotato_core::GuideTarget::Axes(0),
        plotato_core::LegendLocation::UpperRight,
        None,
        None,
    );

    let lw = solve_layout(&fig_wide).unwrap();
    let ln = solve_layout(&fig_narrow).unwrap();
    assert!(
        lw.legends[0].box_rect.width > ln.legends[0].box_rect.width * 1.8,
        "WWWWWWWWWW legend ({}) should be much wider than iiiiiiiiii legend ({})",
        lw.legends[0].box_rect.width,
        ln.legends[0].box_rect.width
    );

    // Tall matrix title reserves taller top margin than plain title
    let mut fig_plain = FigureSpec::subplots(1, 1);
    fig_plain
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_plain.axes[0].config.title = Some("Plain Title".into());

    let mut fig_mat = FigureSpec::subplots(1, 1);
    fig_mat
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_mat.axes[0].config.title =
        Some(r"$\mathbb{E}[\sqrt{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix}$".into());

    let lp = solve_layout(&fig_plain).unwrap();
    let lm = solve_layout(&fig_mat).unwrap();
    assert!(
        lm.axes[0].plot_box.y > lp.axes[0].plot_box.y + 4.0,
        "matrix title should reserve extra top margin (mat y={} vs plain y={})",
        lm.axes[0].plot_box.y,
        lp.axes[0].plot_box.y
    );
}

#[test]
fn text_mode_typst_and_plain_metrics_control_layout() {
    let styled = "#text(fill: red)[$x$]";
    let (w_typst, _) = measure_text_for_mode(styled, 9.0, false, "TeX Gyre Heros", TextMode::Typst);
    let (w_x, _) = measure_text_for_mode("x", 9.0, false, "TeX Gyre Heros", TextMode::Plain);
    let (w_plain_raw, _) =
        measure_text_for_mode(styled, 9.0, false, "TeX Gyre Heros", TextMode::Plain);
    assert!(
        (w_typst - w_x).abs() < 1.0,
        "Typst mode should measure `{styled}` (~{w_x:.2}pt), got {w_typst:.2}pt"
    );
    assert!(
        w_plain_raw > w_typst * 5.0,
        "Plain mode should measure raw markup length ({w_plain_raw:.2}pt vs {w_typst:.2}pt)"
    );

    // Plain mode keeps literal `$` signs when measuring `"$5 to $10"`
    let (w_plain_price, _) = measure_text_for_mode(
        "Cost: $5 to $10",
        9.0,
        false,
        "TeX Gyre Heros",
        TextMode::Plain,
    );
    let (w_math_price, _) = measure_text_for_mode(
        "Cost: $5 to $10",
        9.0,
        false,
        "TeX Gyre Heros",
        TextMode::MathText,
    );
    assert!(
        w_plain_price > w_math_price + 3.0,
        "Plain mode keeps both literal `$` glyphs ({w_plain_price:.2}pt > {w_math_price:.2}pt)"
    );

    // Legend box width in Typst mode matches stripped visible text rather than markup syntax
    let mut fig_typst = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Typst);
    fig_typst.axes[0].series.push(line_series(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        Some("#text(fill: red, weight: \"bold\")[$x$]"),
    ));
    fig_typst.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    let mut fig_plain = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Plain);
    fig_plain.axes[0].series.push(line_series(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        Some("#text(fill: red, weight: \"bold\")[$x$]"),
    ));
    fig_plain.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    let lt = solve_layout(&fig_typst).unwrap();
    let lp = solve_layout(&fig_plain).unwrap();
    assert!(
        lp.legends[0].box_rect.width > lt.legends[0].box_rect.width * 2.0,
        "Typst legend ({:.1}pt) should be much narrower than raw Plain legend ({:.1}pt)",
        lt.legends[0].box_rect.width,
        lp.legends[0].box_rect.width
    );
}

#[test]
fn rotated_ylabel_and_xlabel_reserve_rotated_extents_and_stay_in_bounds() {
    let mut fig_vert = FigureSpec::subplots(1, 1);
    fig_vert.size_in = Some((4.8, 3.0));
    fig_vert.axes[0].config.ylabel = Some("HorizontalState".to_string());
    fig_vert.axes[0].config.xlabel = Some("BottomAxisLabel".to_string());
    fig_vert.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 100.0], None));

    let mut fig_rot = fig_vert.clone();
    fig_rot.axes[0].config.ylabel_rotation = Some(0.0);
    fig_rot.axes[0].config.xlabel_rotation = Some(-45.0);

    let lv = solve_layout(&fig_vert).unwrap();
    let lr = solve_layout(&fig_rot).unwrap();

    let ylv = lv.axes[0].ylabel.as_ref().unwrap();
    let ylr = lr.axes[0].ylabel.as_ref().unwrap();
    assert!((ylv.rotation_deg - (-90.0)).abs() < 1e-6);
    assert!(ylr.rotation_deg.abs() < 1e-6);

    // Horizontal ylabel must reserve much wider left gutter than vertical ylabel
    assert!(
        lr.axes[0].plot_box.x > lv.axes[0].plot_box.x + 25.0,
        "horizontal ylabel should push plot_box.x right: vert={:.1}, horiz={:.1}",
        lv.axes[0].plot_box.x,
        lr.axes[0].plot_box.x
    );
    // Horizontal ylabel center must keep its left edge inside canvas (>= 0)
    let (lw, _) = measure_text_for_mode(
        &ylr.text,
        ylr.font_size,
        false,
        lr.theme.font_family_stack().as_ref(),
        fig_rot.text_mode,
    );
    assert!(
        ylr.x - 0.5 * lw >= 0.0,
        "horizontal ylabel left edge clipped: x={:.1}, lw={:.1}",
        ylr.x,
        lw
    );

    // Rotated xlabel must reserve taller bottom gutter than horizontal xlabel
    let xlr = lr.axes[0].xlabel.as_ref().unwrap();
    assert!((xlr.rotation_deg - (-45.0)).abs() < 1e-6);
    assert!(
        lr.axes[0].plot_box.bottom() < lv.axes[0].plot_box.bottom() - 10.0,
        "rotated xlabel should raise plot_box.bottom(): vert={:.1}, rot={:.1}",
        lv.axes[0].plot_box.bottom(),
        lr.axes[0].plot_box.bottom()
    );
}

#[test]
fn explicit_colorbar_ticks_flag_set_when_custom_ticks_provided() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 4.0], vec![0.0, 1.0], None));
    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Figure,
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: -0.5,
        vmax: 4.5,
        label: None,
        ticks: Some(vec![0.0, 1.0, 2.0, 3.0, 4.0]),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: Some(plotato_core::ColorNorm::Boundary(vec![
            -0.5, 0.5, 1.5, 2.5, 3.5, 4.5,
        ])),
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: plotato_core::GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: None,
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: Some(1),
    });
    let layout = solve_layout(&fig).unwrap();
    assert!(layout.colorbars[0].explicit_ticks);
    assert_eq!(layout.colorbars[0].ticks.major.len(), 5);
}

#[test]
fn span_labels_preserve_uniform_rotations_and_keep_mismatched_rotations_separate() {
    // Uniform rotated labels on a 2x2 grid collapse cleanly with preserved rotation and gutter
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((6.0, 4.5));
    for ax in &mut fig.axes {
        ax.config.xlabel = Some("SharedXLabel".to_string());
        ax.config.xlabel_rotation = Some(-30.0);
        ax.config.ylabel = Some("SharedYLabel".to_string());
        ax.config.ylabel_rotation = Some(0.0);
        ax.series
            .push(line_series(vec![0.0, 1.0], vec![0.0, 10.0], None));
    }

    let mut fig_default_rot = fig.clone();
    for ax in &mut fig_default_rot.axes {
        ax.config.xlabel_rotation = None;
        ax.config.ylabel_rotation = None;
    }

    let l_rot = solve_layout(&fig).unwrap();
    let l_def = solve_layout(&fig_default_rot).unwrap();

    let sx = l_rot
        .span_labels
        .iter()
        .find(|l| l.text == "SharedXLabel")
        .expect("expected collapsed spanning xlabel");
    let sy = l_rot
        .span_labels
        .iter()
        .find(|l| l.text == "SharedYLabel")
        .expect("expected collapsed spanning ylabel");
    assert!((sx.rotation_deg - (-30.0)).abs() < 1e-6);
    assert!(sy.rotation_deg.abs() < 1e-6);
    // Horizontal spanning ylabel must reserve wider left gutter than vertical spanning ylabel
    assert!(
        l_rot.axes[0].plot_box.x > l_def.axes[0].plot_box.x + 20.0,
        "horizontal spanning ylabel should widen left gutter: rot={:.1}, def={:.1}",
        l_rot.axes[0].plot_box.x,
        l_def.axes[0].plot_box.x
    );
    // Tilted spanning xlabel must reserve taller bottom gutter
    assert!(
        l_rot.axes[2].plot_box.bottom() < l_def.axes[2].plot_box.bottom() - 8.0,
        "tilted spanning xlabel should raise bottom edge: rot={:.1}, def={:.1}",
        l_rot.axes[2].plot_box.bottom(),
        l_def.axes[2].plot_box.bottom()
    );

    // Mismatched per-axis rotations must NOT collapse into a single span label
    let mut fig_mismatch = fig.clone();
    fig_mismatch.axes[2].config.xlabel_rotation = Some(0.0);
    fig_mismatch.axes[3].config.xlabel_rotation = Some(-30.0);
    fig_mismatch.axes[0].config.ylabel_rotation = Some(0.0);
    fig_mismatch.axes[2].config.ylabel_rotation = Some(-90.0);
    let l_mis = solve_layout(&fig_mismatch).unwrap();
    assert!(
        !l_mis.span_labels.iter().any(|l| l.text == "SharedXLabel"),
        "mismatched xlabel rotations must not collapse"
    );
    assert!(
        !l_mis.span_labels.iter().any(|l| l.text == "SharedYLabel"),
        "mismatched ylabel rotations must not collapse"
    );
    assert!(l_mis.axes[2].xlabel.as_ref().unwrap().rotation_deg.abs() < 1e-6);
    assert!((l_mis.axes[3].xlabel.as_ref().unwrap().rotation_deg - (-30.0)).abs() < 1e-6);
    assert!(l_mis.axes[0].ylabel.as_ref().unwrap().rotation_deg.abs() < 1e-6);
    assert!((l_mis.axes[2].ylabel.as_ref().unwrap().rotation_deg - (-90.0)).abs() < 1e-6);
}

#[test]
fn share_group_preserves_exact_shared_bounds_with_twins_and_bars_in_unshared_plate() {
    let mut shared = FigureSpec::subplots(2, 1);
    shared.grid.share_x = ShareMode::Auto;
    shared.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));
    let mut twin = AxesSpec::new(2, shared.axes[0].cell);
    twin.series
        .push(line_series(vec![100.0, 200.0], vec![1.0, 2.0], None));
    shared.axes[0].twin_x = Some(Box::new(twin));
    shared.axes[1]
        .series
        .push(line_series(vec![4.0, 5.0], vec![0.0, 1.0], None));

    let mut other = FigureSpec::subplots(1, 1);
    other.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));

    let src_layout = solve_layout(&shared).unwrap();
    let composed = plotato_core::compose_h(
        &[&shared, &other],
        None,
        &plotato_core::ComposeOptions::default(),
    )
    .unwrap();
    let comp_layout = solve_layout(&composed).unwrap();

    assert_eq!(comp_layout.axes[0].x_bounds, src_layout.axes[0].x_bounds);
    assert_eq!(comp_layout.axes[1].x_bounds, src_layout.axes[1].x_bounds);
    assert_eq!(comp_layout.axes[0].x_bounds, (-10.0, 210.0));
    // Unrelated sibling keeps independent bounds
    assert_ne!(comp_layout.axes[2].x_bounds, (-10.0, 210.0));
}

#[test]
fn inset_title_align_and_extra_titles_use_exact_box_anchors() {
    let mut fig = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.0);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], None));

    let cell = fig.axes[0].cell;
    let make_inset = |id: usize, bounds: [f64; 4], align: TextAlign, title: &str| {
        let mut ax = AxesSpec::new(id, cell);
        ax.config.title = Some(title.to_string());
        ax.config.title_align = align;
        ax.config.ltitle = Some("L".to_string());
        ax.config.rtitle = Some("R".to_string());
        ax.config.ultitle = Some("UL".to_string());
        InsetSpec {
            bounds_frac: bounds,
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: false,
            indicator_color: plotato_style::Color::BLACK,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(ax),
        }
    };

    fig.axes[0].insets.push(make_inset(
        10,
        [0.05, 0.55, 0.4, 0.35],
        TextAlign::Left,
        "Left Inset",
    ));
    fig.axes[0].insets.push(make_inset(
        11,
        [0.55, 0.55, 0.4, 0.35],
        TextAlign::Center,
        "Center Inset",
    ));
    fig.axes[0].insets.push(make_inset(
        12,
        [0.55, 0.08, 0.4, 0.35],
        TextAlign::Right,
        "Right Inset",
    ));

    let layout = solve_layout(&fig).unwrap();
    let ins_left = &layout.axes[0].insets[0].axes;
    let ins_center = &layout.axes[0].insets[1].axes;
    let ins_right = &layout.axes[0].insets[2].axes;

    let tl = ins_left.title.as_ref().unwrap();
    assert_eq!(tl.align, TextAlign::Left);
    assert!(
        (tl.x - ins_left.plot_box.x).abs() < 1e-6,
        "left-aligned inset title x={} must equal plot_box.x={}",
        tl.x,
        ins_left.plot_box.x
    );

    let tc = ins_center.title.as_ref().unwrap();
    assert_eq!(tc.align, TextAlign::Center);
    assert!((tc.x - ins_center.plot_box.center_x()).abs() < 1e-6);

    let tr = ins_right.title.as_ref().unwrap();
    assert_eq!(tr.align, TextAlign::Right);
    assert!((tr.x - ins_right.plot_box.right()).abs() < 1e-6);

    assert_eq!(ins_left.extra_titles.len(), 3);
    assert_eq!(ins_left.extra_titles[0].text, "L");
    assert!((ins_left.extra_titles[0].x - ins_left.plot_box.x).abs() < 1e-6);
    assert_eq!(ins_left.extra_titles[0].align, TextAlign::Left);
    assert_eq!(ins_left.extra_titles[1].text, "R");
    assert!((ins_left.extra_titles[1].x - ins_left.plot_box.right()).abs() < 1e-6);
    assert_eq!(ins_left.extra_titles[1].align, TextAlign::Right);
    assert_eq!(ins_left.extra_titles[2].text, "UL");
}

#[test]
fn unclipped_outside_annotation_reserves_layout_margin_and_clipped_does_not() {
    use plotato_core::AnnotationSpec;

    let make_ann =
        |x: f64, y: f64, align: TextAlign, in_axes_fraction: bool, clip_on: Option<bool>| {
            AnnotationSpec {
                text: "OUTSIDE_TEXT_MARKER".to_string(),
                x,
                y,
                color: Some(Color::BLACK),
                font_size: Some(9.0),
                align,
                valign: Default::default(),
                font_weight: Default::default(),
                italic: false,
                linespacing: None,
                in_axes_fraction,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                clip_on,
                font_family: None,
            }
        };

    let mut base = FigureSpec::subplots(1, 1);
    base.size_in = Some((4.0, 2.5));
    base.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], None));
    let base_lay = solve_layout(&base).unwrap();

    // Right outside (axes fraction, clip_on=False)
    let mut right_fig = base.clone();
    right_fig.axes[0]
        .annotations
        .push(make_ann(1.05, 0.5, TextAlign::Left, true, Some(false)));
    let right_lay = solve_layout(&right_fig).unwrap();
    let rpb = right_lay.axes[0].plot_box;
    let (tw, _) = plotato_style::estimate_text_size("OUTSIDE_TEXT_MARKER", 9.0, false);
    assert!(
        rpb.x + 1.05 * rpb.width + tw <= right_lay.figure_width_pt,
        "right outside text must fit inside figure width"
    );

    // Left outside (axes fraction, clip_on=False)
    let mut left_fig = base.clone();
    left_fig.axes[0]
        .annotations
        .push(make_ann(-0.08, 0.5, TextAlign::Right, true, Some(false)));
    let left_lay = solve_layout(&left_fig).unwrap();
    let lpb = left_lay.axes[0].plot_box;
    assert!(
        lpb.x - 0.08 * lpb.width - tw >= 0.0,
        "left outside text must fit inside figure left bound"
    );

    // Top outside (axes fraction, clip_on=False)
    let mut top_fig = base.clone();
    top_fig.axes[0]
        .annotations
        .push(make_ann(0.5, 1.18, TextAlign::Center, true, Some(false)));
    let top_lay = solve_layout(&top_fig).unwrap();
    assert!(
        top_lay.axes[0].plot_box.y > base_lay.axes[0].plot_box.y + 8.0,
        "top outside text must expand top margin"
    );

    // Bottom outside (axes fraction, clip_on=False)
    let mut bot_fig = base.clone();
    bot_fig.axes[0]
        .annotations
        .push(make_ann(0.5, -0.25, TextAlign::Center, true, Some(false)));
    let bot_lay = solve_layout(&bot_fig).unwrap();
    assert!(
        bot_lay.axes[0].plot_box.bottom() < base_lay.axes[0].plot_box.bottom() - 8.0,
        "bottom outside text must expand bottom margin"
    );

    // Data coordinates outside xlim with clip_on=False
    let mut data_fig = base.clone();
    data_fig.axes[0].config.xlim = Some((0.0, 2.0));
    data_fig.axes[0]
        .annotations
        .push(make_ann(2.2, 2.0, TextAlign::Left, false, Some(false)));
    let data_lay = solve_layout(&data_fig).unwrap();
    assert!(
        data_lay.axes[0].plot_box.width < base_lay.axes[0].plot_box.width - 20.0,
        "data-coordinate clip_on=False annotation outside xlim must reserve margin"
    );

    // clip_on=True must NOT alter layout margins
    let mut clipped_fig = base.clone();
    clipped_fig.axes[0]
        .annotations
        .push(make_ann(1.05, 0.5, TextAlign::Left, true, Some(true)));
    let clipped_lay = solve_layout(&clipped_fig).unwrap();
    assert!(
        (clipped_lay.axes[0].plot_box.width - base_lay.axes[0].plot_box.width).abs() < 1e-6,
        "clip_on=True annotation must not change plot_box width"
    );
}
