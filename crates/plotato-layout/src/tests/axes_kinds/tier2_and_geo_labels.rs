use super::*;

#[test]
fn tier2_regional_geo_bounds_and_label_gutter() {
    let mut fig = FigureSpec::subplots(1, 2);
    // Regional PlateCarree Europe without labels vs with labels
    fig.axes[0].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::PlateCarree,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: true,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: Some((-15.0, 45.0)),
        latlim: Some((35.0, 70.0)),
        boundinglat: None,
        lon_step: Some(15.0),
        lat_step: Some(10.0),
        show_labels: true,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: true,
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
    // Polar NorthPolarStereo with boundinglat = 60.0
    fig.axes[1].projection = AxesProjection::Geo {
        projection: plotato_core::GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        show_coastlines: true,
        show_graticules: true,
        ocean_color: None,
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: Some(60.0),
        lon_step: None,
        lat_step: None,
        show_labels: false,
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

    let layout = solve_layout(&fig).unwrap();
    let ax0 = &layout.axes[0];
    let ax1 = &layout.axes[1];

    // Regional extent bounds strictly tighter than full global [-180, 180] x [-90, 90]
    assert!((ax0.x_bounds.1 - ax0.x_bounds.0) < 100.0);
    assert!((ax0.y_bounds.1 - ax0.y_bounds.0) < 60.0);
    // Polar boundinglat=60 produces a symmetric square projected extent smaller than full hemisphere
    assert!((ax1.x_bounds.0 + ax1.x_bounds.1).abs() < 1e-6);
    assert!((ax1.y_bounds.0 + ax1.y_bounds.1).abs() < 1e-6);
    assert!(ax1.x_bounds.1 < 1.0);

    // Geo label gutter reserved: outer_box extends at least 22 pt left/right and 14 pt top/bottom
    assert!(ax0.plot_box.x - ax0.outer_box.x >= 21.9);
    assert!(ax0.outer_box.right() - ax0.plot_box.right() >= 21.9);
    assert!(ax0.plot_box.y - ax0.outer_box.y >= 13.9);
    assert!(ax0.outer_box.bottom() - ax0.plot_box.bottom() >= 13.9);
    assert!(!rects_overlap(ax0.outer_box, ax1.outer_box));
}

#[test]
fn tier2_declarative_locators_formatters_on_axes_and_colorbar() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 100.0], None));
    fig.axes[0].config.xlim = Some((0.0, 1.0));
    fig.axes[0].config.ylim = Some((0.0, 100.0));
    fig.axes[0].config.x_locator = Some(plotato_core::LocatorSpec::Multiple {
        base: 0.25,
        offset: 0.0,
    });
    fig.axes[0].config.x_formatter = Some(plotato_core::FormatterSpec::Percent {
        xmax: 1.0,
        decimals: Some(0),
        symbol: "%".into(),
    });
    // Explicit yticks with y_formatter (and no yticklabels) must still apply y_formatter
    fig.axes[0].config.yticks = Some(vec![0.0, 50.0, 100.0]);
    fig.axes[0].config.y_formatter = Some(plotato_core::FormatterSpec::Simple {
        precision: Some(1),
        zerotrim: false,
        prefix: "".into(),
        suffix: " K".into(),
    });

    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side: Side::Right,
        colormap: "Fire".into(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some("Ratio".into()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: Some(plotato_core::LocatorSpec::Linear { numticks: 3 }),
        formatter: Some(plotato_core::FormatterSpec::Percent {
            xmax: 1.0,
            decimals: Some(0),
            symbol: "%".into(),
        }),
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
        id: None,
    });

    let layout = solve_layout(&fig).unwrap();
    let ax0 = &layout.axes[0];
    assert_eq!(
        ax0.x_ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["0%", "25%", "50%", "75%", "100%"]
    );
    assert_eq!(
        ax0.y_ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["0.0 K", "50.0 K", "100.0 K"]
    );

    let cb = &layout.colorbars[0];
    assert_eq!(
        cb.ticks
            .major
            .iter()
            .map(|t| t.label.as_str())
            .collect::<Vec<_>>(),
        vec!["0%", "50%", "100%"]
    );
}

#[test]
fn tier2_polar_config_and_taylor_q1_to_q4_layout() {
    let mut fig = FigureSpec::subplots(1, 3);
    fig.axes[0].projection = AxesProjection::Polar;
    fig.axes[0].config.polar.r0 = Some(2.0);
    fig.axes[0].config.polar.thetalim = Some((0.0, 180.0));
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.5], vec![3.0, 10.0], None));

    fig.axes[1].projection = AxesProjection::Taylor {
        quadrant: 4,
        std_max: Some(2.0),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: vec![0.0, 0.5, 0.9],
        theta_unit: Some("corr".into()),
        corr_label: Some("Correlation".into()),
    };

    fig.axes[2].projection = AxesProjection::Taylor {
        quadrant: 2,
        std_max: Some(2.0),
        ref_std: Some(1.0),
        show_rmsd: true,
        corr_ticks: Vec::new(),
        theta_unit: None,
        corr_label: None,
    };

    let layout = solve_layout(&fig).unwrap();
    // Polar honors r0 and thetalim
    assert!((layout.axes[0].y_bounds.0 - 2.0).abs() < 1e-9);
    assert!((layout.axes[0].x_bounds.1 - std::f64::consts::PI).abs() < 1e-9);

    // Taylor Q4 has full symmetric [-2, 2] x [-2, 2] bounds and extra corr_label breathing room
    assert_eq!(layout.axes[1].x_bounds, (-2.0, 2.0));
    assert_eq!(layout.axes[1].y_bounds, (-2.0, 2.0));
    assert!(layout.axes[1].outer_box.right() - layout.axes[1].plot_box.right() >= 15.9);
    assert!(layout.axes[1].plot_box.y - layout.axes[1].outer_box.y >= 11.9);

    // Taylor Q2 has [-2, 2] x [0, 2] bounds and 2:1 aspect
    assert_eq!(layout.axes[2].x_bounds, (-2.0, 2.0));
    assert_eq!(layout.axes[2].y_bounds, (0.0, 2.0));
    let q2_aspect = layout.axes[2].plot_box.width / layout.axes[2].plot_box.height;
    assert!((q2_aspect - 2.0).abs() < 1e-6);
}

#[test]
fn outer_guide_alignment_colorbar_and_legend() {
    use plotato_core::GuideAlign;

    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![0.0, 1.0], Some("A")));
    fig.axes[0]
        .series
        .push(line_series(vec![0.0, 1.0], vec![1.0, 0.0], Some("B")));

    let entries = fig.axes[0].auto_legend_entries();

    let make_cb = |side: Side, align: GuideAlign| GuideSpec::Colorbar {
        target: GuideTarget::Axes(0),
        side,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: None,
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: ColorbarExtend::Neither,
        inset: None,
        norm: None,
        length_frac: Some(0.5),
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align,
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
    };

    // Right-side colorbars aligned top (Start) and bottom (End)
    fig.guides.push(make_cb(Side::Right, GuideAlign::Start));
    fig.guides.push(make_cb(Side::Right, GuideAlign::End));
    // Top-side colorbars aligned left (Start) and right (End)
    fig.guides.push(make_cb(Side::Top, GuideAlign::Start));
    fig.guides.push(make_cb(Side::Top, GuideAlign::End));

    // Outer legends aligned right (bottom side) and bottom (left side)
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::OuterBottom,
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
        align: GuideAlign::End,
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
    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::OuterLeft,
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
        align: GuideAlign::End,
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

    let layout = solve_layout(&fig).unwrap();
    let pb = layout.axes[0].plot_box;

    // Vertical right-side colorbars: Start -> top flush, End -> bottom flush
    let cb_right_top = &layout.colorbars[0].bar_rect;
    let cb_right_bot = &layout.colorbars[1].bar_rect;
    assert!((cb_right_top.y - pb.y).abs() < 1e-6);
    assert!((cb_right_top.height - 0.5 * pb.height).abs() < 1e-6);
    assert!((cb_right_bot.bottom() - pb.bottom()).abs() < 1e-6);
    assert!((cb_right_bot.height - 0.5 * pb.height).abs() < 1e-6);

    // Horizontal top-side colorbars: Start -> left flush, End -> right flush
    let cb_top_left = &layout.colorbars[2].bar_rect;
    let cb_top_right = &layout.colorbars[3].bar_rect;
    assert!((cb_top_left.x - pb.x).abs() < 1e-6);
    assert!((cb_top_left.width - 0.5 * pb.width).abs() < 1e-6);
    assert!((cb_top_right.right() - pb.right()).abs() < 1e-6);
    assert!((cb_top_right.width - 0.5 * pb.width).abs() < 1e-6);

    // Outer legends: bottom-right flush and left-bottom flush
    let leg_bot_right = &layout.legends[0].box_rect;
    let leg_left_bot = &layout.legends[1].box_rect;
    assert!((leg_bot_right.right() - pb.right()).abs() < 1e-6);
    assert!((leg_left_bot.bottom() - pb.bottom()).abs() < 1e-6);
}

#[test]
fn curved_geo_edge_labels_zero_overlap_and_cardinal_priority() {
    use plotato_core::GeoLabelSides;
    use plotato_geo::GeoProjection;

    type GeoLabelCase<'a> = (
        &'a str,
        GeoProjection,
        Option<(f64, f64)>,
        Option<(f64, f64)>,
        Option<f64>,
        bool,
        f64,
        f64,
        GeoLabelSides,
        GeoLabelSides,
    );
    let cases: &[GeoLabelCase<'_>] = &[
        (
            "robinson_global_dense",
            GeoProjection::Robinson,
            None,
            None,
            None,
            true,
            15.0,
            15.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "mollweide_global_dense",
            GeoProjection::Mollweide,
            None,
            None,
            None,
            true,
            20.0,
            15.0,
            GeoLabelSides::BOTTOM,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "equal_earth_global",
            GeoProjection::EqualEarth,
            None,
            None,
            None,
            true,
            20.0,
            15.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "lcc_wedge_us",
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            Some((-125.0, -65.0)),
            Some((24.0, 50.0)),
            None,
            true,
            10.0,
            5.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "lcc_tight_zoom",
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (33.0, 45.0),
            },
            Some((-100.0, -92.0)),
            Some((36.0, 42.0)),
            None,
            true,
            1.0,
            1.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "npstere_circle_dense",
            GeoProjection::NorthPolarStereo { center_lon: 0.0 },
            None,
            None,
            Some(60.0),
            true,
            15.0,
            15.0,
            GeoLabelSides::ALL,
            GeoLabelSides::NONE,
        ),
        (
            "spstere_wedge",
            GeoProjection::SouthPolarStereo { center_lon: 0.0 },
            Some((-60.0, 60.0)),
            Some((-80.0, -50.0)),
            None,
            true,
            15.0,
            10.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "ortho_tilted",
            GeoProjection::Orthographic {
                center_lon: -30.0,
                center_lat: 35.0,
            },
            None,
            None,
            None,
            true,
            15.0,
            15.0,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
        (
            "plate_carree_tight_dms",
            GeoProjection::PlateCarree,
            Some((-5.0, 5.0)),
            Some((45.0, 55.0)),
            None,
            true,
            1.5,
            1.5,
            GeoLabelSides::BOTTOM_TOP,
            GeoLabelSides::LEFT_RIGHT,
        ),
    ];

    for &(name, proj, lonlim, latlim, blat, round_b, lon_s, lat_s, lon_sides, lat_sides) in cases {
        for &rotate_labels in &[false, true] {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((4.8, 3.2));
            let mut p = AxesProjection::geo(proj);
            if let AxesProjection::Geo {
                lonlim: ref mut ll,
                latlim: ref mut la,
                boundinglat: ref mut bl,
                lon_step: ref mut ls,
                lat_step: ref mut lats,
                show_labels: ref mut sl,
                lon_label_sides: ref mut lls,
                lat_label_sides: ref mut lats_s,
                dms: ref mut dms_f,
                round_boundary: ref mut rb,
                rotate_labels: ref mut rl,
                ..
            } = p
            {
                *ll = lonlim;
                *la = latlim;
                *bl = blat;
                *ls = Some(lon_s);
                *lats = Some(lat_s);
                *sl = true;
                *lls = Some(lon_sides);
                *lats_s = Some(lat_sides);
                *dms_f = name.contains("dms");
                *rb = round_b;
                *rl = rotate_labels;
            }
            fig.axes[0].projection = p;

            let layout = solve_layout(&fig).unwrap();
            let labels = &layout.axes[0].geo_labels;
            assert!(
                !labels.is_empty(),
                "expected geo labels for case={name}, rotate={rotate_labels}"
            );
            assert!(
                crate::geo_labels_have_zero_overlap(labels),
                "bounding-box overlap detected in case={name}, rotate={rotate_labels}: {labels:?}"
            );
            for lbl in labels {
                assert!(lbl.x.is_finite() && lbl.y.is_finite());
                assert!(lbl.rotation_deg > -90.0 - 1e-6 && lbl.rotation_deg <= 90.0 + 1e-6);
                let allowed = if lbl.is_lon { lon_sides } else { lat_sides };
                assert!(
                    allowed.contains_side(lbl.side),
                    "label {} placed on disallowed side {} in case={name}",
                    lbl.text,
                    lbl.side
                );
            }
            // Verify rotated LCC wedge actually produces non-zero tangent angles
            if name == "lcc_wedge_us" && rotate_labels {
                assert!(
                    labels.iter().any(|l| l.rotation_deg.abs() > 3.0),
                    "expected tangent-aligned rotation on LCC curved wedge"
                );
            }
            // Verify cardinal labels 0° / 90° / 180° survive dense thinning on global Robinson
            if name == "robinson_global_dense" && !rotate_labels {
                assert!(
                    labels.iter().any(|l| l.is_lon && l.text == "0°"),
                    "cardinal 0° must survive dense thinning"
                );
                assert!(
                    labels.iter().any(|l| !l.is_lon && l.text == "0°"),
                    "equator 0° must survive dense thinning"
                );
            }
            // Verify cardinal labels 0°, 90°E, 90°W, 180° survive dense polar rim thinning
            if name == "npstere_circle_dense" && !rotate_labels {
                for expected in ["0°", "90°E", "90°W", "180°"] {
                    assert!(
                        labels.iter().any(|l| l.text == expected),
                        "polar cardinal {expected} should survive thinning"
                    );
                }
            }
        }
    }
}
