use super::*;

#[test]
fn arrow_tail_clipping_moves_line_start_out_of_text_bbox() {
    let mut unclipped = FigureSpec::subplots(1, 1);
    unclipped
        .add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    unclipped.axes[0].add_patch(plotato_core::PatchSpec::Arrow {
        x: 8.0,
        y: 5.0,
        xytext: [2.0, 5.0],
        text: None,
        color: Color::from_hex("#cc2222").unwrap(),
        linewidth: 1.5,
        head_length: 6.0,
        head_width: 4.0,
        font_size: Some(10.0),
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

    let mut clipped = unclipped.clone();
    if let plotato_core::PatchSpec::Arrow {
        clip_text,
        clip_ha,
        clip_va,
        clip_pad_pt,
        ..
    } = &mut clipped.axes[0].patches[0]
    {
        *clip_text = Some("Annotation Label".to_string());
        *clip_ha = Some(TextAlign::Center);
        *clip_va = Some(plotato_style::TextVAlign::Center);
        *clip_pad_pt = Some(3.0);
    }

    let extract_red_line_x1 = |svg: &str| -> f64 {
        let line = svg
            .lines()
            .find(|l| l.contains("<line ") && l.contains("stroke=\"#cc2222\""))
            .expect("expected red arrow shaft line");
        let x1_part = line.split("x1=\"").nth(1).unwrap();
        x1_part.split('"').next().unwrap().parse::<f64>().unwrap()
    };

    let x1_raw = extract_red_line_x1(&render_svg(&unclipped).unwrap());
    let x1_clipped = extract_red_line_x1(&render_svg(&clipped).unwrap());
    assert!(
        x1_clipped > x1_raw + 20.0,
        "expected clipped arrow tail x1 ({x1_clipped}) to advance past raw xytext ({x1_raw})"
    );
}

#[test]
fn annotation_with_bbox_and_default_left_align_arrow_starts_strictly_outside_bbox() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((6.0, 4.0));
    fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    fig.axes[0].config.xlim = Some((0.0, 10.0));
    fig.axes[0].config.ylim = Some((0.0, 10.0));
    let label = "Annotated Box Label";
    fig.axes[0].annotations.push(plotato_core::AnnotationSpec {
        text: label.to_string(),
        x: 2.0,
        y: 5.0,
        color: Some(Color::BLACK),
        font_size: Some(10.0),
        align: TextAlign::Left,
        valign: plotato_style::TextVAlign::Center,
        font_weight: plotato_style::FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::from_hex("#ffeecc").unwrap()),
        bbox_edgecolor: Some(Color::BLACK),
        bbox_pad: 3.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    });
    fig.axes[0].add_patch(plotato_core::PatchSpec::Arrow {
        x: 9.0,
        y: 5.0,
        xytext: [2.0, 5.0],
        text: None,
        color: Color::from_hex("#cc2222").unwrap(),
        linewidth: 1.5,
        head_length: 6.0,
        head_width: 4.0,
        font_size: Some(10.0),
        clip_text: Some(label.to_string()),
        clip_ha: None, // defaults to Left matching AnnotationSpec
        clip_va: None,
        clip_pad_pt: Some(3.0),
        zorder: None,
        clip_rotation_deg: None,
        clip_bold: false,
        clip_italic: false,
        clip_linespacing: None,
    });

    let svg = render_svg(&fig).unwrap();
    let rect_line = svg
        .lines()
        .find(|l| l.contains("<rect ") && l.contains("fill=\"#ffeecc\""))
        .expect("expected annotation bbox rect");
    let attr = |line: &str, key: &str| -> f64 {
        line.split(&format!("{key}=\""))
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };
    let bbox_right = attr(rect_line, "x") + attr(rect_line, "width");
    let arrow_line = svg
        .lines()
        .find(|l| l.contains("<line ") && l.contains("stroke=\"#cc2222\""))
        .expect("expected red arrow shaft");
    let arrow_x1 = attr(arrow_line, "x1");
    assert!(
        arrow_x1 > bbox_right,
        "arrow shaft x1 ({arrow_x1:.2}) must start strictly past rendered bbox right edge ({bbox_right:.2})"
    );
}

#[test]
fn tri_markers_with_white_fill_and_black_edge_stroke_in_black_and_tick_loc_neither_hides_all_ticks()
{
    let mut fig = FigureSpec::subplots(1, 1);
    for (i, shape) in [
        MarkerShape::TriDown,
        MarkerShape::TriUp,
        MarkerShape::TriLeft,
        MarkerShape::TriRight,
    ]
    .iter()
    .enumerate()
    {
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![i as f64],
            y: vec![1.0],
            sizes: vec![64.0],
            color: Color::WHITE,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: *shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.2,
            alpha: 1.0,
            label: None,
            zorder: 0,
            source_len: None,
            source_indices: None,
        });
    }
    let svg = render_svg(&fig).unwrap();
    assert!(
        svg.matches("stroke=\"#000000\"").count() >= 4,
        "expected all 4 Tri markers to stroke in black edgecolor rather than white fill"
    );

    // TickLoc::Neither must suppress ALL major & minor ticks even when xtick_len_pt = Some(5.0)
    // and xtick_label_loc = Neither must hide labels while keeping custom xticklabels intact
    let mut tfig = FigureSpec::subplots(1, 1);
    tfig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0], None)
        .unwrap();
    tfig.axes[0].config.grid_x = Some(false);
    tfig.axes[0].config.grid_y = Some(false);
    tfig.axes[0].config.xticks = Some(vec![0.0, 1.0, 2.0]);
    tfig.axes[0].config.xticklabels = Some(vec!["A".into(), "B".into(), "C".into()]);
    tfig.axes[0].config.xtick_len_pt = Some(5.0);
    tfig.axes[0].config.minor_ticks_x = Some(true);
    tfig.axes[0].config.xtick_loc = Some(plotato_core::TickLoc::Neither);
    tfig.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);

    let svg_hidden = render_svg(&tfig).unwrap();
    assert!(!svg_hidden.contains(">A</text>"));
    assert!(!svg_hidden.contains(">B</text>"));

    let mut tfig_shown = tfig.clone();
    tfig_shown.axes[0].config.xtick_loc = Some(plotato_core::TickLoc::Bottom);
    tfig_shown.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Bottom);
    let svg_shown = render_svg(&tfig_shown).unwrap();
    assert!(svg_shown.contains(">A</text>"));
    assert!(svg_shown.contains(">B</text>"));
    assert!(
        svg_hidden.matches("<line ").count() < svg_shown.matches("<line ").count(),
        "TickLoc::Neither must omit major and minor tick <line> elements even when xtick_len_pt=5.0"
    );
}

#[test]
fn tick_label_sides_both_opposite_and_bold_weight_render_correctly_in_svg() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((5.0, 4.0));
    fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 10.0, 20.0], None)
        .unwrap();
    fig.axes[0].config.xticks = Some(vec![0.0, 1.0, 2.0]);
    fig.axes[0].config.xticklabels = Some(vec!["X0".into(), "X1".into(), "X2".into()]);
    fig.axes[0].config.yticks = Some(vec![0.0, 10.0, 20.0]);
    fig.axes[0].config.yticklabels = Some(vec!["Y0".into(), "Y1".into(), "Y2".into()]);
    fig.axes[0].config.xtick_loc = Some(plotato_core::TickLoc::Bottom);
    fig.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Top);
    fig.axes[0].config.ytick_loc = Some(plotato_core::TickLoc::Left);
    fig.axes[0].config.ytick_label_loc = Some(plotato_core::TickLoc::Right);
    fig.axes[0].config.tick_label_weight_x = Some(plotato_style::FontWeight::Bold);
    fig.axes[0].config.tick_label_weight_y = Some(plotato_style::FontWeight::Bold);

    let layout = plotato_layout::solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;
    let svg_opp = render_svg_with_layout(&fig, &layout).unwrap();
    assert_valid_svg_xml(&svg_opp);

    let extract_attr = |line: &str, key: &str| -> f64 {
        line.split(&format!("{key}=\""))
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .parse::<f64>()
            .unwrap()
    };

    // X1 label must be ABOVE plot_box.y (top side) AND bold, despite xtick_loc=Bottom!
    let x1_lines: Vec<&str> = svg_opp
        .lines()
        .filter(|l| l.contains(">X1</text>"))
        .collect();
    assert_eq!(x1_lines.len(), 1, "expected 1 top X1 label");
    assert!(
        extract_attr(x1_lines[0], "y") < pb.y,
        "expected X1 label above pb.y ({:.2}), got line: {}",
        pb.y,
        x1_lines[0]
    );
    assert!(
        x1_lines[0].contains("font-weight=\"bold\""),
        "expected bold X tick label, got: {}",
        x1_lines[0]
    );

    // Y1 label must be RIGHT of plot_box.right() AND bold, despite ytick_loc=Left!
    let y1_lines: Vec<&str> = svg_opp
        .lines()
        .filter(|l| l.contains(">Y1</text>"))
        .collect();
    assert_eq!(y1_lines.len(), 1, "expected 1 right Y1 label");
    assert!(
        extract_attr(y1_lines[0], "x") > pb.right(),
        "expected Y1 label right of pb.right() ({:.2}), got line: {}",
        pb.right(),
        y1_lines[0]
    );
    assert!(
        y1_lines[0].contains("font-weight=\"bold\""),
        "expected bold Y tick label, got: {}",
        y1_lines[0]
    );

    // Now test Both for both X and Y labels -> 2 copies each (bottom+top, left+right)!
    fig.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Both);
    fig.axes[0].config.ytick_label_loc = Some(plotato_core::TickLoc::Both);
    let layout_both = plotato_layout::solve_layout(&fig).unwrap();
    let pb_both = layout_both.axes[0].plot_box;
    let svg_both = render_svg_with_layout(&fig, &layout_both).unwrap();
    let x1_both: Vec<f64> = svg_both
        .lines()
        .filter(|l| l.contains(">X1</text>"))
        .map(|l| extract_attr(l, "y"))
        .collect();
    assert_eq!(x1_both.len(), 2, "expected X1 on both top and bottom");
    assert!(x1_both.iter().any(|&y| y < pb_both.y));
    assert!(x1_both.iter().any(|&y| y > pb_both.bottom()));

    let y1_both: Vec<f64> = svg_both
        .lines()
        .filter(|l| l.contains(">Y1</text>"))
        .map(|l| extract_attr(l, "x"))
        .collect();
    assert_eq!(y1_both.len(), 2, "expected Y1 on both left and right");
    assert!(y1_both.iter().any(|&x| x < pb_both.x));
    assert!(y1_both.iter().any(|&x| x > pb_both.right()));
}

#[test]
fn custom_line_dash_capstyle_contour_linestyles_rounded_bbox_and_hline_over_quadmesh() {
    use plotato_core::{AnnotationSpec, ColorbarExtend, PatchSpec};
    use plotato_style::{FontWeight, LineCap, LineStyle};

    let mut fig = FigureSpec::subplots(1, 2);
    // Axes 0: Line with custom dash_pattern, dash_offset, capstyle + rounded annotation bbox + grid/spine overrides
    fig.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 0.5],
        label: None,
        color: Color::from_hex("#1d4e89").unwrap(),
        linewidth: 2.0,
        linestyle: LineStyle::Solid,
        dash_pattern: Some(vec![6.0, 2.0, 1.5, 2.0]),
        dash_offset: Some(3.0),
        capstyle: Some(LineCap::Square),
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
    fig.axes[0].config.grid_linestyle = Some(LineStyle::Dashed);
    fig.axes[0].config.grid_linewidth = Some(1.1);
    fig.axes[0].config.grid_alpha = Some(0.35);
    fig.axes[0].config.spine_linewidth = Some(1.75);
    fig.axes[0].annotations.push(AnnotationSpec {
        text: "Rounded Note".into(),
        x: 1.0,
        y: 0.5,
        color: Some(Color::BLACK),
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: plotato_style::TextVAlign::Center,
        font_weight: FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::from_hex("#fff4d6").unwrap()),
        bbox_edgecolor: Some(Color::from_hex("#aa5500").unwrap()),
        bbox_pad: 3.0,
        bbox_radius_pt: Some(4.5),
        bbox_linewidth: Some(1.25),
        italic: false,
        clip_on: None,
        font_family: None,
    });

    // Axes 1: QuadMesh + default-zorder HLine (must draw AFTER QuadMesh!) + Contour with per-level linestyles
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
        zorder: 0,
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
    fig.axes[1].series.push(SeriesSpec::Contour {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 1.5, 1.0, 1.5, 2.0],
        nrows: 3,
        ncols: 3,
        levels: vec![0.5, 1.0],
        filled: false,
        extend: ColorbarExtend::Neither,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.0,
        linewidths: None,
        linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed]),
        alpha: 1.0,
        label: None,
        zorder: 2,
    });

    let svg = render_svg(&fig).unwrap();
    assert!(svg.contains("stroke-dasharray=\"6.00,2.00,1.50,2.00\""));
    assert!(svg.contains("stroke-dashoffset=\"3.00\""));
    assert!(svg.contains("stroke-linecap=\"square\""));
    assert!(svg.contains("stroke-width=\"1.75\""));
    assert!(
        svg.contains("fill=\"#fff4d6\"")
            && svg.contains("rx=\"4.50\" ry=\"4.50\"")
            && svg.contains("stroke=\"#aa5500\" stroke-width=\"1.25\"")
    );
    // Contour level 1 (Dashed at lw=1.0 -> 4.00,2.20)
    assert!(svg.contains("stroke-dasharray=\"4.00,2.20\""));

    // Default-zorder HLine (#ff00aa) must appear AFTER QuadMesh (<g shape-rendering="crispEdges">)
    let pos_mesh = svg
        .find("shape-rendering=\"crispEdges\"")
        .expect("expected QuadMesh group");
    let pos_hline = svg
        .find("stroke=\"#ff00aa\"")
        .expect("expected HLine stroke");
    assert!(
        pos_hline > pos_mesh,
        "default HLine must render AFTER QuadMesh (pos_hline={pos_hline}, pos_mesh={pos_mesh})"
    );
}

#[test]
fn contour_per_level_linewidths_cycle_and_render_distinct_svg_strokes() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].series.push(SeriesSpec::Contour {
        x: vec![0.0, 1.0, 2.0, 3.0],
        y: vec![0.0, 1.0, 2.0, 3.0],
        z: vec![
            0.0, 0.3, 0.6, 1.0, 0.2, 0.5, 0.8, 1.2, 0.4, 0.7, 1.0, 1.4, 0.6, 0.9, 1.2, 1.6,
        ],
        nrows: 4,
        ncols: 4,
        levels: vec![0.3, 0.6, 0.9, 1.2],
        filled: false,
        extend: plotato_core::ColorbarExtend::Neither,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.6),
        linewidth: 1.0,
        linewidths: Some(vec![0.75, 2.5]),
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let svg = render_svg(&fig).unwrap();
    assert!(
        svg.contains("stroke-width=\"0.75\""),
        "expected first cycled contour linewidth 0.75 in SVG"
    );
    assert!(
        svg.contains("stroke-width=\"2.50\""),
        "expected second cycled contour linewidth 2.50 in SVG"
    );
}
