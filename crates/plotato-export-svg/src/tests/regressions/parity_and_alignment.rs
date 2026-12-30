use super::*;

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
            linewidths: None,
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
        font_family: None,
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
