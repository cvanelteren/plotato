use super::*;

#[test]
fn visual_parity_fixes_inset_spines_abc_geo_polar_contourf() {
    use plotato_core::{AxesSpec, GeoProjection, GridCell, PolarConfig};

    // 1. Inset zoom indicator facecolor, linewidth, solid vs dashed connectors
    let mut inset_fig = FigureSpec::subplots(1, 1);
    inset_fig
        .add_line(0, vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 4.0, 9.0], None)
        .unwrap();
    let mut sub_ax = AxesSpec::new(
        100,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    sub_ax.config.xlim = Some((0.5, 1.5));
    sub_ax.config.ylim = Some((0.5, 2.5));
    sub_ax.add_line(
        vec![0.5, 1.0, 1.5],
        vec![0.25, 1.0, 2.25],
        None,
        &Theme::ultraplot(),
    );
    inset_fig.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.35, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: true,
        indicator_color: Color::from_hex("#dc2626").unwrap(),
        indicator_linewidth: Some(1.6),
        indicator_facecolor: Some(Color::rgba(0.95, 0.80, 0.80, 0.35)),
        indicator_dashed: false,
        axes: Box::new(sub_ax),
    });
    let inset_layout = solve_layout(&inset_fig).unwrap();
    let inset_scene = SceneCache::build(&inset_fig, &inset_layout).unwrap();
    assert!(
        inset_scene
            .vertices_2d
            .iter()
            .any(|v| { (v.color[0] - 0.95).abs() < 0.02 && (v.color[3] - 0.35).abs() < 0.02 })
    );

    // 2. Cartesian uniform 4-spine color= + inner abc white halo
    let mut cart_fig = FigureSpec::subplots(1, 1).with_abc(AbcConfig {
        style: "a".to_string(),
        loc: AbcLocation::UpperLeftInner,
    });
    cart_fig
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    let red = Color::from_hex("#dc2626").unwrap();
    cart_fig.axes[0].config.x_color = Some(red);
    cart_fig.axes[0].config.y_color = Some(red);
    let cart_layout = solve_layout(&cart_fig).unwrap();
    let cart_scene = SceneCache::build(&cart_fig, &cart_layout).unwrap();
    let abc_lbl = cart_scene
        .labels
        .iter()
        .find(|l| l.text == "a")
        .expect("inner abc label must exist");
    assert_eq!(abc_lbl.border_color, Some(Color::WHITE));
    assert!((abc_lbl.border_width_pt - 2.0).abs() < 1e-6);
    // Top and right spines should carry the red accent color too
    let pb = cart_layout.axes[0].plot_box;
    let has_red_top_spine = cart_scene.vertices_2d.iter().any(|v| {
        (v.color[0] - red.r).abs() < 0.02
            && (v.color[1] - red.g).abs() < 0.02
            && (v.color[2] - red.b).abs() < 0.02
            && (v.pos[1] as f64 - pb.y).abs() < 1.5
    });
    assert!(
        has_red_top_spine,
        "uniform x_color==y_color must color top spine"
    );

    // 3. Geo border & degree tick labels honor x_color / y_color
    let mut geo_fig = FigureSpec::subplots(1, 1);
    let blue = Color::from_hex("#1d4ed8").unwrap();
    let green = Color::from_hex("#15803d").unwrap();
    geo_fig.axes[0].config.x_color = Some(blue);
    geo_fig.axes[0].config.y_color = Some(green);
    geo_fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
        show_coastlines: false,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: Some((-20.0, 40.0)),
        latlim: Some((20.0, 60.0)),
        boundinglat: None,
        lon_step: Some(20.0),
        lat_step: Some(20.0),
        show_labels: true,
        show_lon_labels: Some(true),
        show_lat_labels: Some(true),
        dms: false,
        show_lakes: false,
        round_boundary: false,
        show_minor_graticules: Some(false),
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
    let geo_layout = solve_layout(&geo_fig).unwrap();
    let geo_scene = SceneCache::build(&geo_fig, &geo_layout).unwrap();
    let lon_lbl = geo_scene
        .labels
        .iter()
        .find(|l| l.text.contains('E') || l.text.contains('W'))
        .expect("geo lon tick label");
    let lat_lbl = geo_scene
        .labels
        .iter()
        .find(|l| l.text.contains('N') || l.text.contains('S'))
        .expect("geo lat tick label");
    assert_eq!(lon_lbl.color, blue);
    assert_eq!(lat_lbl.color, green);

    // 4. Polar annular hole (r0 < r_min), accent color, and small-radius label thinning
    let mut polar_fig = FigureSpec::subplots(1, 1).with_size_in(1.8, 1.8);
    polar_fig.axes[0].projection = AxesProjection::Polar;
    polar_fig.axes[0].config.x_color = Some(red);
    polar_fig.axes[0].config.y_color = Some(red);
    polar_fig.axes[0].config.ylim = Some((0.5, 1.0));
    polar_fig.axes[0].config.yticks = Some(vec![0.5, 0.6, 0.7, 0.8, 0.9, 1.0]);
    polar_fig.axes[0].config.polar = PolarConfig {
        theta0_deg: 0.0,
        theta_dir: 1.0,
        thetalim: Some((0.0, 180.0)),
        r0: Some(0.0),
        r_label_pos_deg: 22.5,
        show_r_border: true,
        r_scale_log: false,
        theta_step_deg: Some(45.0),
        theta_label: None,
        r_label: None,
    };
    let polar_layout = solve_layout(&polar_fig).unwrap();
    let pm = crate::tessellate_v2::PolarMapper::from_axes(
        polar_layout.axes[0].plot_box,
        polar_layout.axes[0].y_bounds,
        &polar_fig.axes[0],
    );
    assert!(
        pm.outer_r < 55.0,
        "expected small polar radius, got {}",
        pm.outer_r
    );
    assert!(
        (pm.inner_r - 0.5 * pm.outer_r).abs() < 1e-6,
        "expected inner_r == 0.5 * outer_r for r0=0, rlim=(0.5, 1.0)"
    );
    let polar_scene = SceneCache::build(&polar_fig, &polar_layout).unwrap();
    assert!(polar_scene.labels.iter().all(|l| l.color == red));
    let radial_labels: Vec<&crate::text::TextLabel> = polar_scene
        .labels
        .iter()
        .filter(|l| !l.text.ends_with('°'))
        .collect();
    assert!(
        radial_labels.iter().any(|l| l.text == "0.5"),
        "annular radial labels must start at r_min: {:?}",
        radial_labels.iter().map(|l| &l.text).collect::<Vec<_>>()
    );
    assert!(
        radial_labels.len() < 6,
        "small-radius polar subplot must thin colliding radial labels, got {}",
        radial_labels.len()
    );

    // 5. contourf out-of-range band fill clamping (no white holes outside levels)
    let mut cf_fig = FigureSpec::subplots(1, 1);
    let xs = vec![0.0, 1.0, 2.0];
    let ys = vec![0.0, 1.0, 2.0];
    // All z values are either strictly below levels[0]=0.0 or strictly above levels[last]=3.0
    let zs = vec![-2.0, -1.5, 5.0, -1.0, 4.5, 6.0, 4.0, 5.5, 7.0];
    cf_fig.axes[0].add_series(SeriesSpec::Contour {
        x: xs,
        y: ys,
        z: zs,
        nrows: 3,
        ncols: 3,
        levels: vec![0.0, 1.0, 2.0, 3.0],
        filled: true,
        extend: plotato_core::ColorbarExtend::Both,
        colormap: "viridis".into(),
        vmin: Some(0.0),
        vmax: Some(3.0),
        linewidth: 0.8,
        linewidths: None,
        linestyles: None,
        alpha: 1.0,
        label: None,
        zorder: 1,
    });
    let cf_layout = solve_layout(&cf_fig).unwrap();
    let cf_scene = SceneCache::build(&cf_fig, &cf_layout).unwrap();
    assert!(
        cf_scene
            .vertices_2d
            .iter()
            .all(|v| v.pos[0].is_finite() && v.pos[1].is_finite()),
        "contourf out-of-range bands must never emit NaN/Inf vertices"
    );
    let cf_img = render_rgba_with_layout(&cf_fig, &cf_layout, 72.0).unwrap();
    // Check a pixel inside the plot area is non-white (filled by under/over bands)
    assert!(count_non_bg_pixels(&cf_img, [255, 255, 255, 255]) > 500);
}

#[test]
fn alignment_wave1_renderer_fixes_wgpu() {
    use plotato_core::{
        AnnotationSpec, AxesProjection, ColorNorm, ColorbarExtend, GeoProjection, GuideAlign,
        GuideSpec, GuideTarget, Interpolation, SeriesSpec, Side,
    };
    use plotato_style::{Color, TextAlign};

    // 1 & 2. Uneven discrete colorbar (equal visual bands + ticks at exact bin boundaries),
    // reversed levels (vmin > vmax), draw_edges=false vs true, extend='both', and right-side label clipping guard
    let mut cb_fig = FigureSpec::subplots(1, 2);
    let uneven = vec![0.0, 1.0, 2.0, 5.0, 10.0, 50.0];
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
    let cb_scene = SceneCache::build(&cb_fig, &cb_layout).unwrap();

    // Check vertical uneven colorbar tick labels ("0", "1", "2", "5", "10", "50") are equally spaced in y!
    let tick_y = |txt: &str| -> f64 {
        cb_scene
            .labels
            .iter()
            .find(|l| l.text == txt && l.align == TextAlign::Left)
            .unwrap_or_else(|| panic!("missing right-side colorbar tick {txt:?}"))
            .y_pt
    };
    let ys = [
        tick_y("0"),
        tick_y("1"),
        tick_y("2"),
        tick_y("5"),
        tick_y("10"),
        tick_y("50"),
    ];
    let step0 = (ys[0] - ys[1]).abs();
    for w in ys.windows(2) {
        let d = (w[0] - w[1]).abs();
        assert!(
            (d - step0).abs() < 0.5,
            "discrete uneven colorbar ticks must be equally spaced at bin boundaries: {ys:?}"
        );
    }

    // Reversed bottom colorbar ticks ("0", "50") must be ascending left-to-right!
    let x0 = cb_scene
        .labels
        .iter()
        .find(|l| {
            l.text == "0"
                && l.align == TextAlign::Center
                && l.y_pt > cb_layout.colorbars[1].bar_rect.y
        })
        .expect("reversed cb tick 0")
        .x_pt;
    let x50 = cb_scene
        .labels
        .iter()
        .find(|l| {
            l.text == "50"
                && l.align == TextAlign::Center
                && l.y_pt > cb_layout.colorbars[1].bar_rect.y
        })
        .expect("reversed cb tick 50")
        .x_pt;
    assert!(
        x0 < x50,
        "reversed levels colorbar ticks must be ascending left-to-right (x0={x0}, x50={x50})"
    );

    // Right-side label ("My Label") must stay cleanly inside canvas width
    let my_lbl = cb_scene
        .labels
        .iter()
        .find(|l| l.text == "My Label")
        .expect("My Label must exist");
    assert!(
        my_lbl.x_pt < cb_layout.figure_width_pt - 2.0,
        "My Label x={} must stay inside canvas width {}",
        my_lbl.x_pt,
        cb_layout.figure_width_pt
    );

    // draw_edges=false emits fewer vertices than draw_edges=true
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
    let s_no_edges = SceneCache::build(&de_false, &solve_layout(&de_false).unwrap()).unwrap();
    let s_with_edges = SceneCache::build(&de_true, &solve_layout(&de_true).unwrap()).unwrap();
    assert!(
        s_with_edges.indices_2d.len() > s_no_edges.indices_2d.len(),
        "draw_edges=true must add divider geometry while draw_edges=false omits it"
    );

    // 3. Inner title z-order & crisp white halo/bbox rendered AFTER annotations
    let mut title_fig = FigureSpec::subplots(1, 1);
    title_fig.axes[0].config.uctitle = Some("INNER_TITLE".into());
    title_fig.axes[0].config.title_bbox = true;
    title_fig.axes[0].annotations.push(AnnotationSpec {
        text: "UNDER_ANN".into(),
        x: 0.5,
        y: 0.9,
        in_axes_fraction: true,
        color: Some(Color::from_hex("#0000ff").unwrap()),
        font_size: Some(12.0),
        align: TextAlign::Center,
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
    let title_layout = solve_layout(&title_fig).unwrap();
    let title_scene = SceneCache::build(&title_fig, &title_layout).unwrap();
    let ann_idx = title_scene
        .labels
        .iter()
        .position(|l| l.text == "UNDER_ANN")
        .expect("annotation label");
    let title_idx = title_scene
        .labels
        .iter()
        .position(|l| l.text == "INNER_TITLE")
        .expect("inner title label");
    assert!(
        title_idx > ann_idx,
        "inner title must be rasterized AFTER annotations"
    );
    assert!(
        title_scene.labels[title_idx].bbox.is_some(),
        "inner title with title_bbox=true must carry TextBbox for top-layer rasterization"
    );
    // Rasterize to verify TextBbox rasterization runs cleanly without error
    let title_img = render_rgba_with_layout(&title_fig, &title_layout, 72.0).unwrap();
    assert!(count_non_bg_pixels(&title_img, [255, 255, 255, 255]) > 100);

    // 4. GeoAxes default black land, white ocean, and land ABOVE Image series
    let mut geo_fig = FigureSpec::subplots(1, 1);
    geo_fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::PlateCarree,
        show_coastlines: true,
        show_graticules: false,
        ocean_color: None,
        land_color: None,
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
        round_boundary: false,
        show_minor_graticules: Some(false),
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
    geo_fig.axes[0].add_series(SeriesSpec::Image {
        data: vec![0.5, 0.5, 0.5, 0.5],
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
    let geo_layout = solve_layout(&geo_fig).unwrap();
    let geo_scene = SceneCache::build(&geo_fig, &geo_layout).unwrap();
    let viridis_mid = geo_fig.resolve_colormap("Viridis").unwrap().sample(0.5);
    let first_img_v = geo_scene
        .vertices_2d
        .iter()
        .position(|v| {
            (v.color[0] - viridis_mid.r).abs() < 0.03
                && (v.color[1] - viridis_mid.g).abs() < 0.03
                && (v.color[2] - viridis_mid.b).abs() < 0.03
        })
        .expect("geo image vertices must exist");
    let last_black_land_v = geo_scene
        .vertices_2d
        .iter()
        .rposition(|v| {
            v.color[0] < 0.01 && v.color[1] < 0.01 && v.color[2] < 0.01 && v.color[3] > 0.99
        })
        .expect("default black geo land vertices must exist");
    assert!(
        last_black_land_v > first_img_v,
        "black geo land polygons must be tessellated AFTER/ABOVE gridded Image series"
    );

    // 5. Tick width=0 disables ticks & huge tickwidth=45pt is clamped cleanly
    let mut tw_fig = FigureSpec::subplots(1, 2);
    tw_fig.axes[0].config.xtick_width_pt = Some(0.0);
    tw_fig.axes[0].config.ytick_width_pt = Some(0.0);
    tw_fig.axes[1].config.xtick_width_pt = Some(45.0);
    tw_fig.axes[1].config.ytick_width_pt = Some(45.0);
    let tw_layout = solve_layout(&tw_fig).unwrap();
    let tw_img = render_rgba_with_layout(&tw_fig, &tw_layout, 72.0).unwrap();
    // Ensure subplot 1 is NOT covered by a giant black slab (non-white pixels remain a modest fraction)
    let total_px = (tw_img.width * tw_img.height) as usize;
    let dark_px = tw_img
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[0] < 30 && px[1] < 30 && px[2] < 30)
        .count();
    assert!(
        dark_px < total_px / 6,
        "clamped tickwidth must not cover subplot with giant black bars (dark_px={dark_px}, total={total_px})"
    );
}
