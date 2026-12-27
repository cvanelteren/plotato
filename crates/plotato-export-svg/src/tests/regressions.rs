use super::{assert_valid_svg_xml, geo_proj_default};
use crate::{render_svg, render_svg_with_layout};
use plotato_core::{FigureSpec, Interpolation, SeriesSpec, StepMode};
use plotato_layout::solve_layout;
use plotato_style::{Color, HatchPattern, MarkerShape, TextAlign, Theme};

#[test]
fn visual_parity_five_fixes_svg() {
    use plotato_core::{
        AbcConfig, AbcLocation, AxesProjection, AxesSpec, GridCell, InsetSpec, PolarConfig,
        SeriesSpec,
    };
    use plotato_geo::GeoProjection;

    let theme = Theme::ultraplot();
    let mut fig = FigureSpec::subplots(2, 2);
    fig.size_in = Some((7.0, 5.0));
    fig.abc = Some(AbcConfig {
        style: "a.".into(),
        loc: AbcLocation::UpperLeftInner,
    });

    let accent = Color::from_hex("#1234aa").unwrap();
    let ind_fc = Color::from_rgba8(0xee, 0xdd, 0x33, 100);
    let geo_col = Color::from_hex("#aa2255").unwrap();
    let polar_col = Color::from_hex("#227744").unwrap();

    // 0: Cartesian 4-spine color= + inner abc white halo + styled inset (solid, facecolor, custom lw)
    {
        let cell = GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        };
        let mut inset_ax = AxesSpec::new(201, cell);
        inset_ax.add_line(vec![1.0, 2.0], vec![1.0, 2.0], None, &theme);

        let ax0 = fig.axes_mut(0).unwrap();
        ax0.config.x_color = Some(accent);
        ax0.config.y_color = Some(accent);
        ax0.add_line(vec![0.0, 3.0], vec![0.0, 3.0], None, &theme);
        ax0.insets.push(InsetSpec {
            bounds_frac: [0.55, 0.55, 0.35, 0.35],
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: true,
            indicator_color: Color::from_hex("#cc4411").unwrap(),
            indicator_linewidth: Some(1.6),
            indicator_facecolor: Some(ind_fc),
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
    }

    // 1: Geo border & tick labels honoring x_color/y_color
    {
        let ax1 = fig.axes_mut(1).unwrap();
        ax1.projection = AxesProjection::Geo {
            projection: GeoProjection::PlateCarree,
            center_lon: 0.0,
            show_coastlines: true,
            ocean_color: None,
            land_color: None,
            show_graticules: true,
            show_borders: false,
            show_rivers: false,
            show_labels: true,
            lon_step: Some(60.0),
            lat_step: Some(30.0),
            lonlim: None,
            latlim: None,
            boundinglat: None,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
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
        ax1.config.x_color = Some(geo_col);
        ax1.config.y_color = Some(geo_col);
    }

    // 2: Polar annular hole (r0 < r_min) + x_color/y_color + small-radius label thinning
    {
        let ax2 = fig.axes_mut(2).unwrap();
        ax2.projection = AxesProjection::Polar;
        ax2.config.ylim = Some((0.0, 20.0));
        ax2.config.x_color = Some(polar_col);
        ax2.config.y_color = Some(polar_col);
        ax2.config.polar = PolarConfig {
            r0: Some(-10.0),
            r_label: Some("R".into()),
            ..PolarConfig::default()
        };
        ax2.add_line(
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            vec![0.0, 5.0, 10.0, 15.0, 18.0, 20.0],
            None,
            &theme,
        );
    }

    // 3: contourf out-of-range band fill clamping
    {
        let ax3 = fig.axes_mut(3).unwrap();
        let x = vec![0.0, 1.0, 2.0, 3.0];
        let y = vec![0.0, 1.0, 2.0, 3.0];
        let mut z = Vec::with_capacity(16);
        for r in 0..4 {
            for c in 0..4 {
                z.push(-1.0 + (r * 4 + c) as f64 * (3.0 / 15.0));
            }
        }
        ax3.add_series(SeriesSpec::Contour {
            x,
            y,
            z,
            nrows: 4,
            ncols: 4,
            levels: vec![0.25, 0.5, 0.75],
            filled: true,
            extend: plotato_core::ColorbarExtend::Both,
            colormap: "Viridis".into(),
            vmin: Some(0.25),
            vmax: Some(0.75),
            linewidth: 0.8,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
    }

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);

    // 1. Inset zoom box fill, custom linewidth 1.60, and solid connectors (no dasharray on #cc4411)
    assert!(svg.contains(&format!("fill=\"{}\"", ind_fc.to_svg_rgb())));
    assert!(svg.contains("stroke=\"#cc4411\" stroke-width=\"1.60\""));
    assert!(!svg.contains("stroke=\"#cc4411\" stroke-width=\"1.60\" stroke-dasharray"));

    // 2. Cartesian 4-spine accent color + inner abc white halo
    let spine_accent_count = svg
        .matches(&format!(
            "stroke=\"{}\" stroke-width=\"{:.2}\" stroke-linecap=\"square\"",
            accent.to_svg_rgb(),
            theme.axes_linewidth
        ))
        .count();
    assert_eq!(
        spine_accent_count, 4,
        "all 4 Cartesian spines should use accent color"
    );
    assert!(svg.contains("paint-order=\"stroke\" stroke=\"#ffffff\" stroke-width=\"2.5\""));

    // 3. Geo border & tick labels honoring x_color/y_color
    assert!(svg.contains(&format!("stroke=\"{}\"", geo_col.to_svg_rgb())));
    assert!(svg.contains(&format!("fill=\"{}\"", geo_col.to_svg_rgb())));

    // 4. Polar annular hole (evenodd clip/bg) + accent color
    assert!(svg.contains("fill-rule=\"evenodd\""));
    assert!(svg.contains(&format!("stroke=\"{}\"", polar_col.to_svg_rgb())));
    assert!(svg.contains(&format!("fill=\"{}\"", polar_col.to_svg_rgb())));

    // 5. contourf out-of-range clamped fills (cmap.sample(0.0) and cmap.sample(1.0))
    let cmap = fig.resolve_colormap("Viridis").unwrap();
    assert!(
        svg.contains(&format!("fill=\"{}\"", cmap.sample(0.0).to_svg_rgb())),
        "missing under-range contourf clamped fill"
    );
    assert!(
        svg.contains(&format!("fill=\"{}\"", cmap.sample(1.0).to_svg_rgb())),
        "missing over-range contourf clamped fill"
    );
}

#[test]
fn alignment_wave1_renderer_fixes_svg() {
    use plotato_core::{
        AnnotationSpec, ColorNorm, ColorbarExtend, GuideAlign, GuideSpec, GuideTarget, Side,
    };
    use plotato_geo::GeoProjection;

    // 1 & 2. Uneven discrete colorbar with extend='both', draw_edges=false vs true, reversed levels, and right-side label clipping guard
    let mut cb_fig = FigureSpec::subplots(1, 2);
    let uneven = vec![0.0, 1.0, 2.0, 5.0, 10.0, 50.0];
    cb_fig.axes[0].config.color_norm = ColorNorm::Boundary(uneven.clone());
    cb_fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Viridis".into(),
        vmin: 0.0,
        vmax: 50.0,
        label: Some("Uneven".into()),
        ticks: Some(uneven.clone()),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(ColorNorm::Boundary(uneven.clone())),
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: GuideAlign::Center,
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
        id: None,
    });
    // Reversed descending levels + bottom colorbar with right-side label
    cb_fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Figure,
        side: Side::Bottom,
        colormap: "Plasma".into(),
        vmin: 50.0,
        vmax: 0.0,
        label: Some("My Label".into()),
        ticks: Some(vec![50.0, 10.0, 5.0, 2.0, 1.0, 0.0]),
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Both,
        inset: None,
        norm: Some(ColorNorm::Boundary(vec![50.0, 10.0, 5.0, 2.0, 1.0, 0.0])),
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: Some(Side::Right),
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });
    let cb_layout = solve_layout(&cb_fig).unwrap();
    let cb_svg = render_svg(&cb_fig).unwrap();
    assert_valid_svg_xml(&cb_svg);
    // Equal-width discrete stops for 5 bins: 20%, 40%, 60%, 80%
    assert!(cb_svg.contains("offset=\"20.00%\""));
    assert!(cb_svg.contains("offset=\"40.00%\""));
    assert!(cb_svg.contains("offset=\"60.00%\""));
    assert!(cb_svg.contains("offset=\"80.00%\""));
    // Pointed extend triangles rendered as <polygon ...>
    assert!(cb_svg.matches("<polygon ").count() >= 4);
    // Right-side colorbar label ("My Label") must stay inside canvas width
    let ml_idx = cb_svg.find("My Label").expect("My Label must be rendered");
    let tag_start = cb_svg[..ml_idx].rfind("<text ").unwrap();
    let tag_slice = &cb_svg[tag_start..ml_idx];
    let x_attr = tag_slice
        .split("x=\"")
        .nth(1)
        .unwrap()
        .split('"')
        .next()
        .unwrap();
    let x_val: f64 = x_attr.parse().unwrap();
    assert!(
        x_val < cb_layout.figure_width_pt - 2.0,
        "My Label x={x_val} must fit inside figure width {}",
        cb_layout.figure_width_pt
    );

    // Compare draw_edges=false vs draw_edges=true divider line count
    let mut de_false = FigureSpec::subplots(1, 1);
    let mut de_true = FigureSpec::subplots(1, 1);
    for (f, de) in [(&mut de_false, false), (&mut de_true, true)] {
        f.guides.push(GuideSpec::Colorbar {
            target: GuideTarget::Axes(0),
            side: Side::Right,
            colormap: "Viridis".into(),
            vmin: 0.0,
            vmax: 10.0,
            label: None,
            ticks: None,
            width_pt: None,
            pad_pt: None,
            extend: ColorbarExtend::Neither,
            inset: None,
            norm: Some(ColorNorm::Boundary(vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0])),
            length_frac: None,
            draw_edges: de,
            reverse: false,
            tick_loc: None,
            locator: None,
            formatter: None,
            align: GuideAlign::Center,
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
            id: None,
        });
    }
    let svg_no_edges = render_svg(&de_false).unwrap();
    let svg_with_edges = render_svg(&de_true).unwrap();
    assert_eq!(
        svg_with_edges.matches("<line ").count(),
        svg_no_edges.matches("<line ").count() + 4,
        "draw_edges=true should add exactly 4 internal dividers for 5 bins, draw_edges=false adds 0"
    );

    // 3. Inner title z-order (drawn AFTER annotations, with white halo/bbox)
    let mut title_fig = FigureSpec::subplots(1, 1);
    title_fig.axes[0].config.uctitle = Some("INNER_TOP".into());
    title_fig.axes[0].config.title_bbox = true;
    title_fig.axes[0].annotations.push(AnnotationSpec {
        text: "UNDER_TEXT".into(),
        x: 0.5,
        y: 0.9,
        in_axes_fraction: true,
        color: Some(Color::from_hex("#0000ff").unwrap()),
        font_size: Some(12.0),
        align: plotato_style::TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
    });
    let title_svg = render_svg(&title_fig).unwrap();
    let ann_pos = title_svg.find("UNDER_TEXT").expect("annotation rendered");
    let title_pos = title_svg.find("INNER_TOP").expect("inner title rendered");
    assert!(
        title_pos > ann_pos,
        "inner title must appear after annotations in SVG DOM for top z-order"
    );

    // 4. GeoAxes default black land, white ocean, and land ABOVE Image series
    let mut geo_fig = FigureSpec::subplots(1, 1);
    geo_fig.axes[0].projection = geo_proj_default(
        GeoProjection::PlateCarree,
        true,
        true,
        None,
        None,
        false,
        false,
    );
    geo_fig.axes[0].add_series(SeriesSpec::Image {
        data: vec![0.2, 0.8, 0.5, 0.9],
        nrows: 2,
        ncols: 2,
        extent: Some([-120.0, 120.0, -45.0, 45.0]),
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        origin_lower: true,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let geo_svg = render_svg(&geo_fig).unwrap();
    assert_valid_svg_xml(&geo_svg);
    // Default ocean = white (#ffffff), default land = black (#000000), and black land path appears AFTER gridded image cells
    let viridis_mid = geo_fig
        .resolve_colormap("Viridis")
        .unwrap()
        .sample(0.5)
        .to_svg_rgb();
    let img_pos = geo_svg
        .find(&format!("fill=\"{viridis_mid}\""))
        .expect("geo image cell should be rendered");
    let land_pos = geo_svg
        .rfind("fill=\"#000000\" stroke=\"none\"")
        .expect("default geo land fill should be solid black (#000000)");
    assert!(
        land_pos > img_pos,
        "geo land polygons must be drawn AFTER/ABOVE gridded Image series"
    );

    // 5. Extreme tickwidth clamped cleanly & zero tickwidth disables ticks
    let mut tw_fig = FigureSpec::subplots(1, 2);
    tw_fig.axes[0].config.xtick_width_pt = Some(0.0);
    tw_fig.axes[0].config.ytick_width_pt = Some(0.0);
    tw_fig.axes[1].config.xtick_width_pt = Some(45.0);
    tw_fig.axes[1].config.ytick_width_pt = Some(45.0);
    let tw_svg = render_svg(&tw_fig).unwrap();
    assert_valid_svg_xml(&tw_svg);
    assert!(
        !tw_svg.contains("stroke-width=\"45.00\""),
        "pathological 45pt tickwidth must be clamped so ticks never form giant black bars"
    );
}

#[test]
fn tufte_spine_bounds_clip_svg_spines_and_ticks_preserving_limits() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 5.0, 10.0], vec![0.0, 50.0, 100.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.config.xlim = Some((0.0, 10.0));
    ax.config.ylim = Some((0.0, 100.0));
    ax.config.xticks = Some(vec![0.0, 2.0, 5.0, 8.0, 10.0]);
    ax.config.yticks = Some(vec![0.0, 20.0, 50.0, 80.0, 100.0]);
    ax.config.x_bounds = Some((2.0, 8.0));
    ax.config.y_bounds = Some((20.0, 80.0));

    let layout = solve_layout(&fig).unwrap();
    let al = &layout.axes[0];
    assert_eq!(al.x_bounds, (0.0, 10.0));
    assert_eq!(al.y_bounds, (0.0, 100.0));

    let svg = render_svg(&fig).unwrap();
    assert_valid_svg_xml(&svg);

    let pb = al.plot_box;
    let expected_sx0 = pb.x + 0.2 * pb.width;
    let expected_sx1 = pb.x + 0.8 * pb.width;
    let expected_sy0 = pb.y + 0.2 * pb.height;
    let expected_sy1 = pb.y + 0.8 * pb.height;

    let clipped_bottom = format!(
        "<line x1=\"{expected_sx0:.2}\" y1=\"{:.2}\" x2=\"{expected_sx1:.2}\" y2=\"{:.2}\"",
        pb.bottom(),
        pb.bottom()
    );
    let clipped_left = format!(
        "<line x1=\"{:.2}\" y1=\"{expected_sy0:.2}\" x2=\"{:.2}\" y2=\"{expected_sy1:.2}\"",
        pb.x, pb.x
    );
    assert!(
        svg.contains(&clipped_bottom),
        "expected clipped bottom spine `{clipped_bottom}` in SVG"
    );
    assert!(
        svg.contains(&clipped_left),
        "expected clipped left spine `{clipped_left}` in SVG"
    );

    // Full unclipped spines must NOT appear
    let full_bottom = format!(
        "<line x1=\"{:.2}\" y1=\"{:.2}\" x2=\"{:.2}\" y2=\"{:.2}\"",
        pb.x,
        pb.bottom(),
        pb.right(),
        pb.bottom()
    );
    assert!(!svg.contains(&full_bottom));

    // Ticks outside spine bounds are omitted while interior ticks remain
    assert!(svg.contains(">2</text>"));
    assert!(svg.contains(">5</text>"));
    assert!(svg.contains(">8</text>"));
    assert!(svg.contains(">20</text>"));
    assert!(svg.contains(">80</text>"));
    assert!(!svg.contains(">0</text>"));
    assert!(!svg.contains(">10</text>"));
    assert!(!svg.contains(">100</text>"));
}

#[test]
fn xtick_minor_len_zero_omits_minor_ticks_without_affecting_major_ticks() {
    let mut base = FigureSpec::subplots(1, 1);
    base.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    base.axes[0].config.minor_ticks_x = Some(true);
    base.axes[0].config.minor_ticks_y = Some(false);
    base.axes[0].config.grid_x = Some(false);
    base.axes[0].config.grid_y = Some(false);

    let mut no_minor_len = base.clone();
    no_minor_len.axes[0].config.xtick_minor_len_pt = Some(0.0);

    let svg_with_minor = render_svg(&base).unwrap();
    let svg_no_minor = render_svg(&no_minor_len).unwrap();

    let count_lines = |s: &str| s.matches("<line ").count();
    assert!(
        count_lines(&svg_no_minor) < count_lines(&svg_with_minor),
        "xtick_minor_len_pt=Some(0.0) should omit minor tick <line> elements"
    );
    // Major tick labels remain untouched
    assert!(svg_no_minor.contains(">0</text>"));
    assert!(svg_no_minor.contains(">10</text>"));
}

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
    assert_eq!(
        svg.matches("stroke=\"#000000\"").count() >= 4,
        true,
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
