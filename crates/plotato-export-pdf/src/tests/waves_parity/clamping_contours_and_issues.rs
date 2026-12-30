use super::*;

#[test]
fn pdf_zoomed_huge_hatched_patch_is_clamped_and_fast() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
    // Huge zoomed patches spanning 2e7 in data coords while zoomed into [0, 10]
    ax.add_patch(plotato_core::PatchSpec::Rect {
        x: -1.0e7,
        y: -1.0e7,
        width: 2.0e7,
        height: 2.0e7,
        facecolor: Color::from_hex("#DBEAFE").unwrap(),
        edgecolor: Some(Color::from_hex("#1D4ED8").unwrap()),
        edgewidth: 0.8,
        alpha: 0.6,
        hatch: HatchPattern::Slash,
        zorder: None,
    });
    ax.add_patch(plotato_core::PatchSpec::Rect {
        x: -5.0e6,
        y: -5.0e6,
        width: 1.0e7,
        height: 1.0e7,
        facecolor: Color::from_hex("#DCFCE7").unwrap(),
        edgecolor: Some(Color::from_hex("#15803D").unwrap()),
        edgewidth: 0.8,
        alpha: 0.5,
        hatch: HatchPattern::Dots,
        zorder: None,
    });
    ax.add_patch(plotato_core::PatchSpec::Polygon {
        points: vec![
            [-1.0e7, -1.0e7],
            [1.0e7, -1.0e7],
            [1.0e7, 1.0e7],
            [-1.0e7, 1.0e7],
        ],
        facecolor: Color::from_hex("#FEF3C7").unwrap(),
        edgecolor: Some(Color::from_hex("#B45309").unwrap()),
        edgewidth: 0.8,
        alpha: 0.4,
        hatch: HatchPattern::Cross,
        zorder: None,
        exclude_from_bounds: false,
    });

    let t0 = std::time::Instant::now();
    let pdf = render_pdf(&fig).expect("zoomed huge hatched patch PDF should render");
    let elapsed = t0.elapsed();
    assert_valid_pdf(&pdf);
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "zoomed huge hatched patch took too long: {elapsed:?}"
    );
    assert!(
        pdf.len() < 500_000,
        "zoomed huge hatched patch PDF unexpectedly bloated: {} bytes",
        pdf.len()
    );
}

#[test]
fn pdf_rotated_annotation_matches_svg_and_wgpu_orientation() {
    let tf = font::annotation_rotation_transform(30.0, 120.0, 80.0)
        .expect("30 deg rotation should produce transform");
    let expected = krilla::geom::Transform::from_rotate_at(30.0, 120.0, 80.0);
    assert_eq!(tf, expected);
    // Verify it is NOT the negated (-30 deg) rotation transform
    let negated = krilla::geom::Transform::from_rotate_at(-30.0, 120.0, 80.0);
    assert_ne!(tf, negated);

    // Also verify end-to-end PDF generation with a rotated annotation renders cleanly
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
        text: "Rotated 30".to_string(),
        x: 0.5,
        y: 0.5,
        color: Some(Color::BLACK),
        font_size: Some(10.0),
        align: TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: 30.0,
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
    let pdf = render_pdf(&fig).expect("rotated annotation PDF should render");
    assert_valid_pdf(&pdf);
}

#[test]
fn contourf_extend_modes_cartesian_and_geo_pdf() {
    use plotato_core::ColorbarExtend;
    use plotato_geo::GeoProjection;

    let make_fig = |geo: bool, z: Vec<f64>, extend: ColorbarExtend| -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1);
        let (x, y) = if geo {
            fig.axes[0].projection = AxesProjection::Geo {
                projection: GeoProjection::PlateCarree,
                show_coastlines: false,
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
            (
                vec![-90.0, -30.0, 30.0, 90.0],
                vec![-45.0, -15.0, 15.0, 45.0],
            )
        } else {
            (vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0, 2.0, 3.0])
        };
        fig.axes[0].add_series(SeriesSpec::Contour {
            x,
            y,
            z,
            nrows: 4,
            ncols: 4,
            levels: vec![0.25, 0.5, 0.75],
            filled: true,
            extend,
            colormap: "Viridis".into(),
            vmin: Some(0.25),
            vmax: Some(0.75),
            linewidth: 0.8,
            linewidths: None,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        fig
    };

    let mixed_z: Vec<f64> = (0..16).map(|i| -1.0 + i as f64 * (3.0 / 15.0)).collect();
    let all_under_z = vec![-2.0; 16];
    let all_over_z = vec![2.0; 16];

    for geo in [false, true] {
        let tag = if geo { "geo" } else { "cartesian" };

        // Mixed data spanning below, inside, and above levels: all 4 modes render distinct PDFs
        let p_neither =
            render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Neither)).unwrap();
        let p_min = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Min)).unwrap();
        let p_max = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Max)).unwrap();
        let p_both = render_pdf(&make_fig(geo, mixed_z.clone(), ColorbarExtend::Both)).unwrap();
        for p in [&p_neither, &p_min, &p_max, &p_both] {
            assert_valid_pdf(p);
        }
        assert_ne!(p_neither, p_min, "{tag}: Min must differ from Neither");
        assert_ne!(p_neither, p_max, "{tag}: Max must differ from Neither");
        assert_ne!(p_min, p_both, "{tag}: Both must differ from Min");
        assert_ne!(p_max, p_both, "{tag}: Both must differ from Max");

        // All values strictly under levels[0]: Neither == Max (unfilled), Min == Both (filled)
        let u_neither =
            render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Neither)).unwrap();
        let u_min = render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Min)).unwrap();
        let u_max = render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Max)).unwrap();
        let u_both = render_pdf(&make_fig(geo, all_under_z.clone(), ColorbarExtend::Both)).unwrap();
        assert_eq!(
            u_neither, u_max,
            "{tag}: under-only Neither and Max must both leave region unfilled"
        );
        assert_eq!(u_min, u_both, "{tag}: under-only Min and Both must match");
        assert_ne!(
            u_neither, u_min,
            "{tag}: under-only Min must paint under-range region"
        );

        // All values strictly over levels[last]: Neither == Min (unfilled), Max == Both (filled)
        let o_neither =
            render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Neither)).unwrap();
        let o_min = render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Min)).unwrap();
        let o_max = render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Max)).unwrap();
        let o_both = render_pdf(&make_fig(geo, all_over_z.clone(), ColorbarExtend::Both)).unwrap();
        assert_eq!(
            o_neither, o_min,
            "{tag}: over-only Neither and Min must both leave region unfilled"
        );
        assert_eq!(o_max, o_both, "{tag}: over-only Max and Both must match");
        assert_ne!(
            o_neither, o_max,
            "{tag}: over-only Max must paint over-range region"
        );
    }
}

#[test]
fn issues_94_95_96_log_ticks_ccw_rotation_and_unclipped_outside_annotation_pdf() {
    // Issue #94: default log-scale ticks emit superscripts in PDF layout/export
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
    let log_layout = plotato_layout::solve_layout(&log_fig).unwrap();
    let x_labels: Vec<&str> = log_layout.axes[0]
        .x_ticks
        .major
        .iter()
        .map(|t| t.label.as_str())
        .collect();
    let y_labels: Vec<&str> = log_layout.axes[0]
        .y_ticks
        .major
        .iter()
        .map(|t| t.label.as_str())
        .collect();
    assert!(x_labels.contains(&"10⁴"), "x_labels={x_labels:?}");
    assert!(x_labels.contains(&"10⁶"), "x_labels={x_labels:?}");
    assert!(y_labels.contains(&"10⁻³"), "y_labels={y_labels:?}");
    assert!(y_labels.contains(&"10⁻⁴"), "y_labels={y_labels:?}");
    assert!(
        x_labels
            .iter()
            .chain(y_labels.iter())
            .all(|l| !l.contains('^')),
        "no bare caret allowed: x={x_labels:?} y={y_labels:?}"
    );
    let log_pdf = render_pdf(&log_fig).unwrap();
    assert_valid_pdf(&log_pdf);

    // Issue #96: clip_on=False annotation placed outside axes fits on page and is not clipped
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 2.5));
    fig.add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    let base_layout = plotato_layout::solve_layout(&fig).unwrap();

    fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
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
    let with_ann_layout = plotato_layout::solve_layout(&fig).unwrap();
    let pb = with_ann_layout.axes[0].plot_box;
    assert!(
        pb.width < base_layout.axes[0].plot_box.width - 20.0,
        "right-side clip_on=False annotation must reserve margin inside fixed-width figure"
    );
    let ann_x = pb.x + 1.05 * pb.width;
    let (tw, _) = plotato_style::estimate_text_size("OUTSIDE_TEXT_MARKER", 9.0, false);
    assert!(
        ann_x + tw <= with_ann_layout.figure_width_pt,
        "annotation end ({}) must fit inside figure width ({})",
        ann_x + tw,
        with_ann_layout.figure_width_pt
    );
    let pdf = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf);
    let base_pdf = {
        let mut f0 = fig.clone();
        f0.axes_mut(0).unwrap().annotations.clear();
        render_pdf(&f0).unwrap()
    };
    assert_ne!(
        pdf, base_pdf,
        "unclipped outside annotation must contribute visible content to PDF"
    );
}
