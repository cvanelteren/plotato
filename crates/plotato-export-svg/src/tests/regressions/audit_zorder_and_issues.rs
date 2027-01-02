use super::*;

#[test]
fn audit_fixes_asymmetric_errorbar_odd_dash_zorder_cap_per_spine_grid_and_unshared_span() {
    use plotato_core::{PatchSpec, ShareMode};
    use plotato_style::LineStyle;

    // 1. Asymmetric ErrorBar with distinct elinewidth=0.2, capthick=3.0, ecolor + odd dash [4,2,1]
    let mut fig = FigureSpec::subplots(1, 2);
    fig.axes[0].series.push(SeriesSpec::ErrorBar {
        x: vec![1.0, 2.0],
        y: vec![5.0, 6.0],
        xerr: None,
        yerr: Some(vec![1.0, 1.5]),
        xerr_low: None,
        yerr_low: Some(vec![3.5, 2.5]),
        color: Color::from_hex("#112233").unwrap(),
        ecolor: Some(Color::from_hex("#cc3300").unwrap()),
        linewidth: 1.5,
        elinewidth: Some(0.2),
        capsize: 4.0,
        capthick: Some(3.0),
        marker: MarkerShape::Circle,
        markersize: 5.0,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    fig.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 3.0],
        y: vec![4.0, 4.0],
        label: None,
        color: Color::from_hex("#0055aa").unwrap(),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        dash_pattern: Some(vec![4.0, 2.0, 1.0]),
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 2,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    // Per-spine lw & per-axis grid styles (must NOT leak to other sides/axis)
    fig.axes[0].config.spine_lw_left = Some(2.75);
    fig.axes[0].config.grid_linestyle_x = Some(LineStyle::Dashed);
    fig.axes[0].config.grid_color_x = Some(Color::from_hex("#aa0000").unwrap());
    fig.axes[0].config.grid_linestyle_y = Some(LineStyle::Solid);
    fig.axes[0].config.grid_color_y = Some(Color::from_hex("#0000aa").unwrap());

    // Axes 1: explicit QuadMesh zorder=3 must draw AFTER default HLine (zorder: None)
    fig.axes[1].series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.1, 0.4, 0.7, 1.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 3,
    });
    fig.axes[1].patches.push(PatchSpec::HLine {
        y: 1.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::from_hex("#ff00aa").unwrap(),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        alpha: 1.0,
        label: None,
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });

    let svg = render_svg(&fig).unwrap();
    // Distinct errorbar elinewidth=0.20 and capthick=3.00 in ecolor #cc3300
    assert!(svg.contains("stroke=\"#cc3300\" stroke-width=\"0.20\""));
    assert!(svg.contains("stroke=\"#cc3300\" stroke-width=\"3.00\""));
    // Odd dash duplicated [4,2,1] -> [4,2,1,4,2,1]
    assert!(svg.contains("stroke-dasharray=\"4.00,2.00,1.00,4.00,2.00,1.00\""));
    // Per-spine left lw=2.75 does not leak to default 0.60 bottom spine
    let spine_275: Vec<_> = svg
        .lines()
        .filter(|l| l.contains("stroke-width=\"2.75\"") && l.contains("stroke-linecap=\"square\""))
        .collect();
    assert_eq!(spine_275.len(), 1, "only left spine should have lw=2.75");
    // Per-axis grid: X lines (#aa0000) dashed, Y lines (#0000aa) solid (no dasharray)
    let x_grid_lines: Vec<_> = svg
        .lines()
        .filter(|l| l.contains("stroke=\"#aa0000\""))
        .collect();
    let y_grid_lines: Vec<_> = svg
        .lines()
        .filter(|l| l.contains("stroke=\"#0000aa\""))
        .collect();
    assert!(!x_grid_lines.is_empty());
    assert!(!y_grid_lines.is_empty());
    assert!(x_grid_lines.iter().all(|l| l.contains("stroke-dasharray=")));
    assert!(
        y_grid_lines
            .iter()
            .all(|l| !l.contains("stroke-dasharray="))
    );

    // Default HLine (#ff00aa) must appear BEFORE explicit zorder=3 QuadMesh
    let pos_mesh = svg
        .find("shape-rendering=\"crispEdges\"")
        .expect("expected QuadMesh");
    let pos_hline = svg.find("stroke=\"#ff00aa\"").expect("expected HLine");
    assert!(
        pos_hline < pos_mesh,
        "default HLine must render BEFORE explicit zorder=3 QuadMesh"
    );

    // 2. Unshared 2x2 span=True emits "X" and "Y" exactly once each
    let mut fig_span = FigureSpec::subplots(2, 2);
    fig_span.grid.share_x = ShareMode::None;
    fig_span.grid.share_y = ShareMode::None;
    fig_span.grid.span_x = true;
    fig_span.grid.span_y = true;
    for ax in &mut fig_span.axes {
        ax.config.xlabel = Some("SharedX".into());
        ax.config.ylabel = Some("SharedY".into());
        ax.series.push(SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            label: None,
            color: Color::BLACK,
            linewidth: 1.0,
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
    }
    let svg_span = render_svg(&fig_span).unwrap();
    assert_eq!(svg_span.matches(">SharedX</text>").count(), 1);
    assert_eq!(svg_span.matches(">SharedY</text>").count(), 1);
}

#[test]
fn tipping_parity_patch_zorder_interleaving_inline_math_italics_and_annotation_italic() {
    use plotato_core::{AnnotationSpec, PatchSpec, SeriesSpec, StepMode};
    use plotato_style::{LineStyle, MarkerShape};

    let mut fig = FigureSpec::subplots(1, 1);
    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlabel("Driving force ($x$)")
        .set_ylabel("System state ($y$)");

    // Patch at zorder=1 must draw BEFORE line at zorder=4
    ax.add_patch(PatchSpec::Polygon {
        points: vec![[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        facecolor: Color::from_hex("#ffffff").unwrap(),
        edgecolor: Some(Color::BLACK),
        edgewidth: 1.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(1),
        exclude_from_bounds: false,
    });
    ax.add_series(SeriesSpec::Line {
        x: vec![0.2, 0.8],
        y: vec![0.5, 0.5],
        color: Color::from_hex("#ee1111").unwrap(),
        linewidth: 3.0,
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
        label: None,
        zorder: 4,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    // Patch at zorder=6 must draw AFTER line at zorder=4
    ax.add_patch(PatchSpec::Rect {
        x: 0.3,
        y: 0.3,
        width: 0.4,
        height: 0.4,
        facecolor: Color::from_hex("#11aa22").unwrap(),
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(6),
    });
    // Italic annotation
    ax.add_annotation(AnnotationSpec {
        text: "Italic note".into(),
        x: 0.5,
        y: 0.8,
        color: Some(Color::BLACK),
        font_size: Some(10.0),
        align: TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        italic: true,
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: -90.0,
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

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);

    // 1. Patch/series zorder interleaving: white polygon (z=1) < red line (z=4) < green rect (z=6)
    let poly_pos = svg.find("<polygon points=\"").expect("white polygon");
    let line_pos = svg.find("stroke=\"#ee1111\"").expect("red line");
    let rect_pos = svg.find("fill=\"#11aa22\"").expect("green rect");
    assert!(
        poly_pos < line_pos,
        "zorder=1 polygon must precede zorder=4 line"
    );
    assert!(
        line_pos < rect_pos,
        "zorder=4 line must precede zorder=6 rect"
    );

    // 2. Inline math italics in xlabel/ylabel
    assert!(svg.contains("Driving force (<tspan font-style=\"italic\">x</tspan>)"));
    assert!(svg.contains("System state (<tspan font-style=\"italic\">y</tspan>)"));

    // 3. Annotation italic + CCW-90 SVG transform
    assert!(svg.contains("font-style=\"italic\""));
    assert!(svg.contains("transform=\"rotate(-90.00,"));
    assert!(svg.contains(">Italic note</text>"));
}

#[test]
fn independent_spine_tick_ticklabel_xlabel_colors_and_default_patch_scatter_zorder() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    // Panel 0: Independent spine, tick, tick-label, and xlabel colors + new mathtext symbols
    {
        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.spine_color_bottom = Some(Color::from_hex("#ff0000").unwrap());
        ax0.config.tick_color_x = Some(Color::from_hex("#0000ff").unwrap());
        ax0.config.tick_label_color_x = Some(Color::from_hex("#ff8800").unwrap());
        ax0.config.xlabel = Some(r"$A \longrightarrow B \diamond \Diamond$".into());
        ax0.config.xlabel_color = Some(Color::from_hex("#008800").unwrap());
    }
    // Panel 1: Matplotlib-default zorder=1 white Rectangle behind zorder=5 red Scatter
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.config.xlim = Some((0.0, 1.0));
        ax1.config.ylim = Some((0.0, 1.0));
        ax1.add_patch(plotato_core::PatchSpec::Rect {
            x: 0.1,
            y: 0.1,
            width: 0.8,
            height: 0.8,
            facecolor: Color::from_hex("#fefefe").unwrap(),
            edgecolor: Some(Color::from_hex("#111111").unwrap()),
            edgewidth: 1.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
        });
        ax1.add_series(SeriesSpec::Scatter {
            x: vec![0.5],
            y: vec![0.5],
            sizes: vec![400.0],
            color: Color::from_hex("#ee1111").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 1.0,
            label: None,
            zorder: 5,
            source_len: None,
            source_indices: None,
        });
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);
    // Bug 1: Unicode arrows & diamond rendered cleanly
    assert!(svg.contains('⟶'));
    assert!(svg.contains('⋄'));
    assert!(svg.contains('◇'));
    assert!(!svg.contains(r"\longrightarrow"));
    assert!(!svg.contains(r"\diamond"));
    // Bug 2: All 4 colors present independently
    assert!(svg.contains("stroke=\"#ff0000\""), "red bottom spine");
    assert!(svg.contains("stroke=\"#0000ff\""), "blue x ticks");
    assert!(svg.contains("fill=\"#ff8800\""), "orange x tick labels");
    assert!(svg.contains("fill=\"#008800\""), "green xlabel");
    // Bug 3: Default-zorder white rect precedes zorder=5 red diamond scatter
    let rect_pos = svg.find("fill=\"#fefefe\"").expect("white rect");
    let scatter_pos = svg.find("fill=\"#ee1111\"").expect("red scatter");
    assert!(
        rect_pos < scatter_pos,
        "default-zorder Rect must draw BEFORE zorder=5 Scatter"
    );
}

#[test]
fn issues_94_95_96_log_superscripts_ccw_tick_rotation_and_clip_on_svg() {
    use plotato_core::{AnnotationSpec, ScaleKind};

    // Issue #94: default log-scale ticks emit Unicode superscripts, never bare ASCII carets
    let mut log_fig = FigureSpec::subplots(1, 1);
    log_fig.size_in = Some((4.0, 3.0));
    log_fig
        .add_line(0, vec![1e2, 1e4, 1e6], vec![1e-1, 1e-2, 1e-4], None)
        .unwrap();
    {
        let ax = log_fig.axes_mut(0).unwrap();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.config.xlim = Some((1e2, 1e6));
        ax.config.ylim = Some((1e-4, 1.0));
    }
    let log_svg = render_svg(&log_fig).unwrap();
    assert_valid_svg_xml(&log_svg);
    assert!(log_svg.contains("10⁴"), "expected 10⁴ in log SVG");
    assert!(log_svg.contains("10⁻³"), "expected 10⁻³ in log SVG");
    assert!(log_svg.contains("10⁻⁴"), "expected 10⁻⁴ in log SVG");
    assert!(!log_svg.contains("10^"), "bare ASCII caret must not appear");

    // Issue #95: positive xrotation / yrotation rotate counterclockwise (negative SVG rotate angle)
    let mut rot_fig = FigureSpec::subplots(1, 1);
    rot_fig.size_in = Some((4.0, 2.5));
    rot_fig
        .add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    {
        let ax = rot_fig.axes_mut(0).unwrap();
        ax.config.xticks = Some(vec![0.0, 1.0, 2.0]);
        ax.config.xticklabels = Some(vec!["Alpha".into(), "Beta".into(), "Gamma".into()]);
        ax.config.tick_rotation_x = 90.0;
    }
    let rot_svg = render_svg(&rot_fig).unwrap();
    assert_valid_svg_xml(&rot_svg);
    let alpha_line = rot_svg
        .lines()
        .find(|l| l.contains(">Alpha</text>"))
        .expect("Alpha tick text");
    assert!(
        alpha_line.contains("transform=\"rotate(-90.00,"),
        "xrotation=90 must emit rotate(-90.00, ...) in SVG: {alpha_line}"
    );
    assert!(
        alpha_line.contains("text-anchor=\"end\""),
        "xrotation=90 bottom tick must anchor at end so text hangs below spine: {alpha_line}"
    );

    rot_fig.axes_mut(0).unwrap().config.tick_rotation_x = -45.0;
    let rot_neg_svg = render_svg(&rot_fig).unwrap();
    let alpha_neg = rot_neg_svg
        .lines()
        .find(|l| l.contains(">Alpha</text>"))
        .expect("Alpha tick text at -45");
    assert!(
        alpha_neg.contains("transform=\"rotate(45.00,")
            && alpha_neg.contains("text-anchor=\"start\""),
        "xrotation=-45 must emit rotate(45.00, ...) with start anchor: {alpha_neg}"
    );

    // Issue #96: clip_on=False annotation stays outside clip-path and inside canvas; clip_on=True clips
    let mut clip_fig = FigureSpec::subplots(1, 1);
    clip_fig.size_in = Some((4.0, 2.5));
    clip_fig
        .add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    clip_fig
        .axes_mut(0)
        .unwrap()
        .add_annotation(AnnotationSpec {
            text: "OUTSIDE_TEXT_MARKER".to_string(),
            x: 1.05,
            y: 0.5,
            color: Some(Color::BLACK),
            font_size: Some(9.0),
            align: TextAlign::Left,
            valign: Default::default(),
            font_weight: Default::default(),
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
            clip_on: Some(false),
            font_family: None,
        });
    clip_fig
        .axes_mut(0)
        .unwrap()
        .add_annotation(AnnotationSpec {
            text: "CLIPPED_INNER_MARKER".to_string(),
            x: 0.5,
            y: 0.5,
            color: Some(Color::BLACK),
            font_size: Some(9.0),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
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
    let clip_svg = render_svg(&clip_fig).unwrap();
    assert_valid_svg_xml(&clip_svg);
    let outside_pos = clip_svg
        .find("OUTSIDE_TEXT_MARKER")
        .expect("outside marker must exist in SVG");
    let before_outside = &clip_svg[..outside_pos];
    let last_clip_open = before_outside.rfind("clip-path=\"url(#clip-ax-0)\"");
    let last_g_close = before_outside.rfind("</g>");
    assert!(
        last_clip_open.is_none() || last_g_close > last_clip_open,
        "clip_on=False annotation must not be inside axes clip-path group"
    );
    assert!(
        clip_svg.contains("<g clip-path=\"url(#clip-ax-0)\">\n<text")
            && clip_svg.contains("CLIPPED_INNER_MARKER"),
        "clip_on=True annotation must be wrapped in axes clip-path group"
    );
}
