use super::*;

#[test]
fn pyo3_v03_insets_hatch_barbs_tri_secondary_borders_abc() {
    use plotato_core::{AbcLocation, PatchSpec, SeriesSpec};
    use plotato_style::HatchPattern;

    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::subplots(
            2,
            2,
            None,
            None,
            None,
            None,
            None,
            None,
            true,
            true,
            None,
            120.0,
            None,
            Some(true),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(h.spec.grid.align_row_titles);

        // outer_left & ur abc locations
        h.set_abc(Some("(a)".into()), Some("outer_left")).unwrap();
        assert_eq!(h.spec.abc.as_ref().unwrap().loc, AbcLocation::OuterLeft);
        h.set_abc(Some("A".into()), Some("ur")).unwrap();
        assert_eq!(
            h.spec.abc.as_ref().unwrap().loc,
            AbcLocation::UpperRightInner
        );

        // Inset creation + recursive lookup
        let inset_id = h
            .create_inset(
                0,
                [0.55, 0.55, 0.4, 0.4],
                true,
                Some("#c85a32"),
                None,
                None,
                false,
                false,
                false,
                false,
            )
            .unwrap();
        assert!(inset_id >= 4);
        let x = PyList::new(py, [0.0_f64, 1.0, 2.0, 0.5])
            .unwrap()
            .into_any();
        let y = PyList::new(py, [0.0_f64, 0.0, 1.5, 2.0])
            .unwrap()
            .into_any();
        let z = PyList::new(py, [1.0_f64, 2.0, 3.0, 4.0])
            .unwrap()
            .into_any();
        h.add_line(
            inset_id,
            &x,
            &y,
            Some("Zoom".into()),
            Some("C1"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            None,
            None,
            None,
            None,
            None,
            None,
            false,
        )
        .unwrap();
        h.format_axes(
            inset_id,
            Some("Inset".into()),
            None,
            None,
            None,
            None,
            Some((0.0, 2.0)),
            Some((0.0, 2.0)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("/"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(h.spec.axes[0].insets.len(), 1);
        assert_eq!(h.spec.axes[0].insets[0].axes.series.len(), 1);
        assert_eq!(
            h.spec.axes[0].insets[0].axes.config.hatch,
            HatchPattern::Slash
        );

        // Secondary axis
        h.add_secondary_axis(
            0,
            "top",
            vec![0.0, 1.0, 2.0],
            vec!["273 K".into(), "274 K".into(), "275 K".into()],
            Some("Temperature (K)".into()),
        )
        .unwrap();
        assert_eq!(h.spec.axes[0].config.secondary_axes.len(), 1);
        assert!(
            h.add_secondary_axis(0, "top", vec![0.0, 1.0], vec!["only_one".into()], None)
                .is_err()
        );

        // Hatching across series and patches
        h.add_bar(
            1,
            &x,
            &y,
            0.5,
            None,
            false,
            None,
            None,
            None,
            1.0,
            Some("HatchedBar".into()),
            None,
            None,
            Some("//"),
        )
        .unwrap();
        h.add_histogram(
            1,
            &z,
            Some(2),
            None,
            false,
            false,
            false,
            None,
            None,
            0.8,
            None,
            None,
            Some("x"),
        )
        .unwrap();
        let g0 = PyList::new(py, [1.0_f64, 2.0, 3.0]).unwrap();
        let grp = PyList::new(py, [&g0]).unwrap().into_any();
        h.add_boxplot(
            1,
            &grp,
            None,
            0.5,
            false,
            true,
            false,
            None,
            None,
            0.8,
            None,
            None,
            None,
            Some("+"),
        )
        .unwrap();
        h.add_fill_between(
            1,
            &x,
            &y,
            None,
            None,
            0.4,
            None,
            None,
            None,
            None,
            Some("."),
        )
        .unwrap();
        h.add_hspan(
            1,
            0.2,
            0.8,
            0.0,
            1.0,
            None,
            0.3,
            None,
            None,
            None,
            Some("-"),
            None,
        )
        .unwrap();
        h.add_vspan(
            1,
            0.2,
            0.8,
            0.0,
            1.0,
            None,
            0.3,
            None,
            None,
            None,
            Some("|"),
            None,
        )
        .unwrap();
        h.add_rect(
            1,
            0.0,
            0.0,
            1.0,
            1.0,
            None,
            None,
            None,
            0.5,
            Some("\\"),
            None,
        )
        .unwrap();
        h.add_circle(1, 0.5, 0.5, 0.3, None, None, None, 0.5, Some("o"), None)
            .unwrap();
        let p0 = PyList::new(py, [0.0_f64, 0.0]).unwrap();
        let p1 = PyList::new(py, [1.0_f64, 0.0]).unwrap();
        let p2 = PyList::new(py, [0.5_f64, 1.0]).unwrap();
        let pts = PyList::new(py, [&p0, &p1, &p2]).unwrap().into_any();
        h.add_polygon(1, &pts, None, None, None, 0.5, Some("X"), None, false)
            .unwrap();

        assert!(matches!(
            h.spec.axes[1].series[0],
            SeriesSpec::Bar {
                hatch: HatchPattern::Custom { slash: 2, .. },
                ..
            }
        ));
        assert!(matches!(
            h.spec.axes[1].series[1],
            SeriesSpec::Histogram {
                hatch: HatchPattern::Cross,
                ..
            }
        ));
        assert!(matches!(
            h.spec.axes[1].series[2],
            SeriesSpec::BoxPlot {
                hatch: HatchPattern::Plus,
                ..
            }
        ));
        assert!(matches!(
            h.spec.axes[1].series[3],
            SeriesSpec::FillBetween {
                hatch: HatchPattern::Dots,
                ..
            }
        ));
        assert!(matches!(
            h.spec.axes[1].patches[0],
            PatchSpec::HSpan {
                hatch: HatchPattern::Horizontal,
                ..
            }
        ));
        assert!(matches!(
            h.spec.axes[1].patches[4],
            PatchSpec::Polygon {
                hatch: HatchPattern::Cross,
                ..
            }
        ));

        // Barbs, TriColor, TriContour
        let u = PyList::new(py, [5.0_f64, -5.0, 10.0, 0.0])
            .unwrap()
            .into_any();
        let v = PyList::new(py, [10.0_f64, 5.0, -5.0, 15.0])
            .unwrap()
            .into_any();
        h.add_barbs(
            2,
            &x,
            &y,
            &u,
            &v,
            Some("k"),
            12.0,
            Some(0.8),
            1.0,
            Some("Wind".into()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let t0 = PyList::new(py, [0_u32, 1, 3]).unwrap();
        let t1 = PyList::new(py, [1_u32, 2, 3]).unwrap();
        let tris = PyList::new(py, [&t0, &t1]).unwrap().into_any();
        h.add_tripcolor(
            2,
            &x,
            &y,
            &z,
            Some(&tris),
            Some("Viridis".into()),
            Some(1.0),
            Some(4.0),
            Some("k"),
            Some(0.4),
            0.9,
            Some("TriC".into()),
            None,
        )
        .unwrap();
        let lvls = 4_usize.into_pyobject(py).unwrap().into_any();
        h.add_tricontour(
            2,
            &x,
            &y,
            &z,
            None,
            Some(&lvls),
            true,
            Some("Fire".into()),
            None,
            None,
            1.0,
            0.8,
            Some("TriCF".into()),
            None,
        )
        .unwrap();

        assert!(matches!(h.spec.axes[2].series[0], SeriesSpec::Barbs { .. }));
        assert!(matches!(
            h.spec.axes[2].series[1],
            SeriesSpec::TriColor { .. }
        ));
        assert!(matches!(
            h.spec.axes[2].series[2],
            SeriesSpec::TriContour { filled: true, .. }
        ));

        // Geo borders & rivers
        h.set_axes_projection_geo(
            3,
            "robinson",
            None,
            None,
            Some(true),
            Some(true),
            None,
            None,
            Some(true),
            Some(true),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        assert!(h.spec.validate().is_ok());
        let layout = h.layout_json(py).unwrap();
        assert!(layout.contains("secondary_axes"));
        assert!(layout.contains("insets"));
    });
}
