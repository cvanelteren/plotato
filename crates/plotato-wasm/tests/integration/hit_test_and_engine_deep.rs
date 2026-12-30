use plotato_core::{
    AxesProjection, BoxGroupData, Camera3D, ColorNorm, ColorbarExtend, FigureSpec, GeoProjection,
    Interpolation, ScaleKind, SeriesSpec, ViolinGroupData,
};
use plotato_style::{Color, HatchPattern, MarkerShape};
use plotato_wasm::{PlotatoEngine, hit_test, series_kind_name};

#[test]
fn hit_test_and_engine_cover_all_series_types_projections_brushing_and_transitions() {
    let mut fig = FigureSpec::subplots(2, 3);

    // Axes 0: Line + Scatter + Bar (vertical & horizontal) + FillBetween + ErrorBar + Stem.
    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![0.5, 2.0, 1.0, 3.0],
        Some("L"),
    )
    .unwrap();
    fig.add_scatter(0, vec![0.5, 1.5, 2.5], vec![1.0, 2.5, 1.5], Some("S"))
        .unwrap();
    fig.add_bar(0, vec![0.2, 1.2, 2.2], vec![1.0, 2.2, 1.6], 0.4, Some("Bv"))
        .unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.series.push(SeriesSpec::Bar {
            positions: vec![0.5, 1.5],
            heights: vec![1.2, 2.0],
            bottoms: Some(vec![0.0, 0.2]),
            width: 0.3,
            horizontal: true,
            color: Color::from_hex("#f59e0b").unwrap(),
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 0.7,
            label: Some("Bh".to_string()),
            hatch: HatchPattern::None,
            category_labels: None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::FillBetween {
            x: vec![0.0, 1.0, 2.0],
            y1: vec![0.2, 0.4, 0.3],
            y2: vec![1.0, 1.4, 1.2],
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.4,
            edgecolor: None,
            edgewidth: 0.0,
            label: Some("FB".to_string()),
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::ErrorBar {
            x: vec![0.8, 1.8],
            y: vec![1.2, 2.1],
            xerr: Some(vec![0.1, 0.1]),
            yerr: Some(vec![0.2, 0.2]),
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            color: Color::BLACK,
            linewidth: 1.0,
            capsize: 3.0,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("EB".to_string()),
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Stem {
            x: vec![0.4, 1.4, 2.4],
            y: vec![0.8, 1.7, 1.3],
            baseline: 0.0,
            line_color: Color::BLACK,
            marker_color: Color::BLACK,
            linewidth: 1.0,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("St".to_string()),
            zorder: 2,
        });
    }

    // Axes 1: Distribution series (Histogram, BoxPlot, ViolinPlot, Pie).
    {
        let ax = fig.axes_mut(1).unwrap();
        ax.series.push(SeriesSpec::Histogram {
            values: vec![0.2, 0.6, 1.1, 1.5, 2.0, 2.4, 2.8],
            bins: 4,
            range: Some((0.0, 3.0)),
            density: false,
            cumulative: false,
            horizontal: false,
            color: Color::from_hex("#10b981").unwrap(),
            edgecolor: None,
            alpha: 0.6,
            label: Some("H".to_string()),
            hatch: HatchPattern::None,
            zorder: 1,
        });
        ax.series.push(SeriesSpec::BoxPlot {
            positions: vec![1.0, 2.0],
            groups: vec![
                BoxGroupData {
                    values: vec![0.5, 1.0, 1.5, 2.0, 2.5],
                    label: Some("A".to_string()),
                },
                BoxGroupData {
                    values: vec![1.0, 1.8, 2.2, 2.8, 3.5],
                    label: Some("B".to_string()),
                },
            ],
            width: 0.5,
            horizontal: false,
            color: Color::from_hex("#60a5fa").unwrap(),
            edgecolor: Color::BLACK,
            show_fliers: true,
            show_means: true,
            alpha: 0.8,
            label: Some("Box".to_string()),
            hatch: HatchPattern::None,
            zorder: 2,
        });
        ax.series.push(SeriesSpec::ViolinPlot {
            positions: vec![3.0],
            groups: vec![ViolinGroupData {
                values: vec![0.4, 1.0, 1.5, 2.0, 2.6],
                label: Some("V".to_string()),
            }],
            width: 0.5,
            horizontal: false,
            color: Color::from_hex("#a78bfa").unwrap(),
            edgecolor: Color::BLACK,
            show_box: true,
            show_median: true,
            side: Default::default(),
            alpha: 0.7,
            label: Some("Vio".to_string()),
            zorder: 2,
        });
    }

    // Axes 2: 2D fields (Image, QuadMesh, Contour, Quiver, HexBin, Barbs, StreamPlot).
    {
        let ax = fig.axes_mut(2).unwrap();
        ax.series.push(SeriesSpec::Image {
            data: vec![0.1, 0.4, 0.8, 0.2, 0.6, 0.9, 0.3, 0.7, 0.5],
            nrows: 3,
            ncols: 3,
            extent: Some([0.0, 3.0, 0.0, 3.0]),
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: true,
            interpolation: Interpolation::Nearest,
            alpha: 0.8,
            label: Some("Img".to_string()),
            zorder: 0,
        });
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: vec![0.0, 1.5, 3.0],
            y_edges: vec![0.0, 1.5, 3.0],
            z: vec![0.2, 0.7, 0.5, 0.9],
            nrows: 2,
            ncols: 2,
            colormap: "Plasma".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            alpha: 0.5,
            edgecolor: None,
            linewidth: None,
            label: Some("QM".to_string()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Contour {
            x: vec![0.0, 1.5, 3.0],
            y: vec![0.0, 1.5, 3.0],
            z: vec![0.0, 0.5, 0.2, 0.4, 1.0, 0.6, 0.1, 0.7, 0.3],
            nrows: 3,
            ncols: 3,
            levels: vec![0.3, 0.6],
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            linewidth: 0.9,
            linewidths: None,
            linestyles: None,
            alpha: 0.9,
            label: Some("C".to_string()),
            zorder: 2,
        });
        ax.series.push(SeriesSpec::Quiver {
            x: vec![0.5, 1.5, 2.5],
            y: vec![0.5, 1.5, 2.5],
            u: vec![0.5, -0.4, 0.6],
            v: vec![0.3, 0.5, -0.2],
            color: Color::BLACK,
            scale: None,
            linewidth: 1.0,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: Some("Q".to_string()),
            zorder: 3,
        });
        ax.series.push(SeriesSpec::HexBin {
            x: vec![0.5, 1.0, 1.5, 2.0, 2.5],
            y: vec![0.5, 1.2, 1.8, 2.2, 2.6],
            gridsize: 4,
            colormap: "Inferno".to_string(),
            vmin: None,
            vmax: None,
            norm: ColorNorm::Linear,
            alpha: 0.6,
            label: Some("HB".to_string()),
            zorder: 1,
        });
        ax.series.push(SeriesSpec::Barbs {
            x: vec![1.0, 2.0],
            y: vec![1.0, 2.0],
            u: vec![10.0, 25.0],
            v: vec![5.0, -10.0],
            color: Color::BLACK,
            length_pt: 6.0,
            linewidth: 0.9,
            alpha: 0.9,
            label: Some("Bb".to_string()),
            zorder: 3,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
        });
    }

    // Axes 3: Log/Symlog Cartesian + Scatter for brushing.
    fig.add_scatter(
        3,
        vec![1.0, 10.0, 100.0],
        vec![-5.0, 0.0, 5.0],
        Some("LogS"),
    )
    .unwrap();
    {
        let ax = fig.axes_mut(3).unwrap();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        };
    }

    // Axes 4: Taylor diagram + readout.
    {
        let ax = fig.axes_mut(4).unwrap();
        ax.projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![],
            theta_unit: None,
            corr_label: None,
        };
    }
    fig.add_scatter(4, vec![0.8, 0.95], vec![1.1, 0.9], Some("Models"))
        .unwrap();

    // Axes 5: 3D axes for orbit_3d & hit_test.
    {
        let ax = fig.axes_mut(5).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.series.push(SeriesSpec::Scatter3D {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            z: vec![0.5, 1.0],
            sizes: vec![20.0],
            color: Color::BLACK,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: Some("S3".to_string()),
        });
    }

    // Check series_kind_name across all variants present.
    for ax in &fig.axes {
        for s in &ax.series {
            assert!(!series_kind_name(s).is_empty());
        }
    }

    let mut engine = PlotatoEngine::from_spec(fig).unwrap();

    // Sweep hit_test and hit_test_mark across EVERY panel's plot box and verify concrete hits.
    let boxes: Vec<_> = engine.layout().axes.iter().map(|a| a.plot_box).collect();
    let mut axes_hit_set = std::collections::BTreeSet::new();
    let mut mark_kinds = std::collections::BTreeSet::new();
    for (idx, pb) in boxes.iter().enumerate() {
        for &(fx, fy) in &[(0.25, 0.25), (0.5, 0.5), (0.75, 0.75)] {
            let px = pb.x + fx * pb.width;
            let py = pb.y + fy * pb.height;
            if let Some(ht) = engine.hit_test(px, py, Some(40.0)) {
                assert_eq!(ht.axes_id, idx);
                axes_hit_set.insert(idx);
            }
            let m1 = engine.hit_test_mark(px, py, Some(40.0));
            let m2 = hit_test(engine.spec(), engine.layout(), px, py, 40.0);
            assert_eq!(
                m1.as_ref()
                    .map(|m| (m.axes_id, m.series_index, m.point_index)),
                m2.as_ref()
                    .map(|m| (m.axes_id, m.series_index, m.point_index)),
                "engine.hit_test_mark must agree with free hit_test"
            );
            if let Some(m) = m2 {
                assert_eq!(m.axes_id, idx);
                mark_kinds.insert(m.series_kind);
            }
        }
        if idx == 4 {
            let tr = engine.taylor_readout(4, pb.center_x(), pb.center_y());
            assert!(tr.is_ok());
        }
    }
    for expected_ax in [0usize, 1, 2, 3, 4] {
        assert!(
            axes_hit_set.contains(&expected_ax),
            "expected engine.hit_test to hit panel {expected_ax}, got {axes_hit_set:?}"
        );
    }
    assert!(
        mark_kinds.len() >= 3,
        "expected hit_test_mark to resolve at least 3 distinct series kinds, got {mark_kinds:?}"
    );
    // Exact data-point hit on Log/Symlog panel 3:
    let (lsx, lsy) = engine.data_to_screen(3, 10.0, 0.0).unwrap();
    let log_mark = engine
        .hit_test_mark(lsx, lsy, Some(15.0))
        .expect("Log/Symlog scatter point (10, 0) must resolve a concrete MarkHit");
    assert_eq!(log_mark.axes_id, 3);
    assert_eq!(log_mark.series_kind, "scatter");
    assert_eq!(log_mark.point_index, 1);

    // Brush selection (screen box + data box + clear_selection).
    let pb0 = boxes[0];
    let sel = engine.select_box(pb0.x, pb0.y, pb0.right(), pb0.bottom());
    assert!(!sel.points.is_empty());
    assert!(engine.selection().is_some());
    let sel_data = engine.select_box_data(0, 0.0, 2.0, 0.0, 3.0).unwrap();
    assert!(!sel_data.points.is_empty());
    let cleared = engine.clear_selection();
    assert!(cleared.points.is_empty());

    // Zoom, pan, reset viewport on Cartesian & Log axes.
    let z0 = engine
        .zoom_viewport(0, pb0.center_x(), pb0.center_y(), 0.5)
        .unwrap();
    assert!(z0.svg.starts_with("<svg"));
    let p0 = engine.pan_viewport(0, 10.0, -5.0).unwrap();
    assert!(p0.svg.starts_with("<svg"));
    let r0 = engine.reset_viewport(Some(0)).unwrap();
    assert!(!r0.is_empty());

    // Orbit 3D on axes 5.
    let orb = engine.orbit_3d(5, 40.0, -30.0, None).unwrap();
    assert!(orb.svg.starts_with("<svg"));

    // Engine JSON patch + keyframe transition lifecycle (begin, step, cancel).
    let pu = engine
        .apply_patch(r#"[{"op":"replace","path":"/suptitle","value":"Engine Patched"}]"#)
        .unwrap();
    assert!(pu.svg.starts_with("<svg") && pu.svg.contains("Engine Patched"));

    engine
        .begin_transition_patch(
            r#"[{"op":"replace","path":"/axes/0/config/xlim","value":[0.0,5.0]}]"#,
            200.0,
            "quad_out",
        )
        .unwrap();
    assert!(engine.is_transitioning());
    let f_mid = engine.step_transition(100.0).unwrap();
    assert!(!f_mid.done && f_mid.svg.starts_with("<svg"));
    let f_end = engine.step_transition(250.0).unwrap();
    assert!(f_end.done);
    assert!(!engine.is_transitioning());
    engine.cancel_transition();

    // Geo unproject_geo query.
    let mut gfig = FigureSpec::subplots(1, 1);
    gfig.axes_mut(0).unwrap().projection = AxesProjection::geo(GeoProjection::Robinson);
    let g_eng = PlotatoEngine::from_spec(gfig).unwrap();
    let gpb = g_eng.layout().axes[0].plot_box;
    let gc = g_eng
        .unproject_geo(0, gpb.center_x(), gpb.center_y())
        .unwrap();
    assert!(gc.is_some());
}
