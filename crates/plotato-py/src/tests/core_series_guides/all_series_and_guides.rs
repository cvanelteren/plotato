use super::*;

#[test]
fn pyo3_all_series_format_axes_and_guides() {
    Python::initialize();
    Python::attach(|py| {
        let sx = "all".into_pyobject(py).unwrap().into_any();
        let sy = true.into_pyobject(py).unwrap().to_owned().into_any();
        let mut h = FigureHandle::subplots(
            2,
            2,
            Some(vec![1.0, 1.5]),
            Some(vec![1.0, 1.0]),
            Some(3.0),
            Some(1.5),
            Some(&sx),
            Some(&sy),
            true,
            true,
            Some((8.0, 5.0)),
            150.0,
            Some("ultraplot"),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(h.axes_count(), 4);

        // Format axes with all AxesConfig fields
        let xscale = "log".into_pyobject(py).unwrap().into_any();
        let yscale_dict = PyDict::new(py);
        yscale_dict.set_item("kind", "symlog").unwrap();
        yscale_dict.set_item("linthresh", 0.5).unwrap();
        yscale_dict.set_item("base", 10.0).unwrap();
        let yscale = yscale_dict.into_any();
        let zscale = "linear".into_pyobject(py).unwrap().into_any();
        let aspect = "equal".into_pyobject(py).unwrap().into_any();
        let spines_dict = PyDict::new(py);
        spines_dict.set_item("top", true).unwrap();
        spines_dict.set_item("right", false).unwrap();
        let spines = spines_dict.into_any();
        let xticks = PyList::new(py, [1.0_f64, 2.0, 3.0]).unwrap().into_any();
        let yticks = PyList::new(py, [-1.0_f64, 0.0, 1.0]).unwrap().into_any();
        let cycle = "colorblind10".into_pyobject(py).unwrap().into_any();

        h.format_axes(
            0,
            Some("Title".to_string()),
            Some("left"),
            Some("X".to_string()),
            Some("Y".to_string()),
            Some("Z".to_string()),
            Some((1.0, 10.0)),
            Some((-2.0, 2.0)),
            Some((0.0, 5.0)),
            Some(&xscale),
            Some(&yscale),
            Some(&zscale),
            Some(true),
            Some(false),
            Some(&aspect),
            Some(true),
            Some(false),
            Some(true),
            Some(true),
            Some(&spines),
            Some(&xticks),
            Some(&yticks),
            Some(vec!["a".into(), "b".into(), "c".into()]),
            Some(vec!["lo".into(), "mid".into(), "hi".into()]),
            Some(45.0),
            Some("#f8f9fa"),
            Some(0.08),
            Some(0.06),
            Some(&cycle),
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
            None,
            None,
        )
        .unwrap();

        let cfg = &h.spec.axes[0].config;
        assert_eq!(cfg.title.as_deref(), Some("Title"));
        assert_eq!(cfg.xscale, ScaleKind::Log { base: 10.0 });
        assert_eq!(
            cfg.yscale,
            ScaleKind::Symlog {
                linthresh: 0.5,
                linscale: 1.0,
                base: 10.0
            }
        );
        assert!(cfg.invert_x);
        assert!(!cfg.invert_y);
        assert_eq!(cfg.aspect, Some(1.0));
        assert!(cfg.spines.unwrap().top);
        assert!(!cfg.spines.unwrap().right);
        assert!((cfg.tick_rotation_x - 45.0).abs() < 1e-9);

        // Spines as tuple of names
        let sp_tup = PyTuple::new(py, ["left", "bottom"]).unwrap().into_any();
        h.format_axes(
            1,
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
            Some(&sp_tup),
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
        assert!(h.spec.axes[1].config.spines.unwrap().left);
        assert!(!h.spec.axes[1].config.spines.unwrap().top);

        // 1. Line
        let x1 = PyList::new(py, [1.0_f64, 2.0, 3.0]).unwrap().into_any();
        let y1 = PyList::new(py, [1.0_f64, 4.0, 9.0]).unwrap().into_any();
        h.add_line(
            0,
            &x1,
            &y1,
            Some("L".into()),
            Some("C0"),
            Some(2.0),
            Some("--"),
            Some("o"),
            Some(5.0),
            None,
            None,
            None,
            0.9,
            Some("mid"),
            Some(1),
            None,
            None,
            None,
            None,
            false,
        )
        .unwrap();

        // 2. Scatter (scalar size + c_values)
        let s_scalar = 25.0_f64.into_pyobject(py).unwrap().into_any();
        let cvals = PyList::new(py, [0.1_f64, 0.5, 0.9]).unwrap().into_any();
        h.add_scatter(
            0,
            &x1,
            &y1,
            Some(&s_scalar),
            None,
            Some(&cvals),
            Some("Viridis".into()),
            Some(0.0),
            Some(1.0),
            Some("^"),
            Some("k"),
            Some(0.5),
            0.8,
            Some("S".into()),
            None,
            None,
            None,
        )
        .unwrap();

        // 3. Bar
        let bots = 0.0_f64.into_pyobject(py).unwrap().into_any();
        h.add_bar(
            0,
            &x1,
            &y1,
            0.6,
            Some(&bots),
            false,
            None,
            None,
            None,
            1.0,
            Some("B".into()),
            Some(vec!["A".into(), "B".into(), "C".into()]),
            None,
            None,
        )
        .unwrap();

        // 4. Histogram
        h.add_histogram(
            0,
            &y1,
            Some(3),
            Some((0.0, 10.0)),
            true,
            false,
            false,
            None,
            None,
            0.7,
            Some("H".into()),
            None,
            None,
        )
        .unwrap();

        // 5. BoxPlot & 6. ViolinPlot
        let g1 = PyList::new(py, [1.0_f64, 2.0, 3.0]).unwrap();
        let g2 = PyList::new(py, [2.0_f64, 4.0, 6.0]).unwrap();
        let groups = PyList::new(py, [&g1, &g2]).unwrap().into_any();
        h.add_boxplot(
            1,
            &groups,
            None,
            0.5,
            false,
            true,
            true,
            None,
            None,
            0.8,
            Some("Box".into()),
            Some(vec![Some("G1".into()), Some("G2".into())]),
            None,
            None,
        )
        .unwrap();
        h.add_violinplot(
            1,
            &groups,
            None,
            0.7,
            false,
            true,
            true,
            None,
            None,
            0.75,
            Some("Vio".into()),
            None,
            None,
            None,
        )
        .unwrap();

        // 7. FillBetween & 8. ErrorBar
        let y2 = 0.5_f64.into_pyobject(py).unwrap().into_any();
        h.add_fill_between(
            1,
            &x1,
            &y1,
            Some(&y2),
            Some("#2b5b84"),
            0.3,
            None,
            None,
            Some("Fill".into()),
            None,
            None,
        )
        .unwrap();
        h.add_errorbar(
            1,
            &x1,
            &y1,
            Some(&y2),
            Some(&y2),
            None,
            None,
            3.0,
            Some("s"),
            None,
            1.0,
            Some("Err".into()),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // 9. Image, 10. QuadMesh, 11. Contour, 12. Quiver
        let r0 = PyList::new(py, [0.0_f64, 1.0]).unwrap();
        let r1 = PyList::new(py, [2.0_f64, 3.0]).unwrap();
        let mat = PyList::new(py, [&r0, &r1]).unwrap().into_any();
        h.add_image(
            2,
            &mat,
            Some([0.0, 2.0, 0.0, 2.0]),
            Some("Fire".into()),
            Some(0.0),
            Some(3.0),
            true,
            Some("bilinear"),
            1.0,
            None,
            None,
        )
        .unwrap();

        let edges = PyList::new(py, [0.0_f64, 1.0, 2.0]).unwrap().into_any();
        h.add_quadmesh(
            2,
            &edges,
            &edges,
            &mat,
            Some("Ice".into()),
            None,
            None,
            1.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        let c_xy = PyList::new(py, [0.0_f64, 1.0]).unwrap().into_any();
        let n_levels = 5_usize.into_pyobject(py).unwrap().into_any();
        h.add_contour(
            2,
            &c_xy,
            &c_xy,
            &mat,
            Some(&n_levels),
            true,
            Some("BuRd".into()),
            None,
            None,
            1.0,
            0.9,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        h.add_quiver(
            2,
            &x1,
            &y1,
            &x1,
            &y1,
            Some("k"),
            None,
            None,
            4.0,
            3.0,
            1.0,
            Some("Q".into()),
            None,
        )
        .unwrap();

        // 13. Surface3D, 14. Scatter3D, 15. Line3D, 16. Mesh3D
        h.add_surface3d(
            3,
            &c_xy,
            &c_xy,
            &mat,
            Some("Plasma".into()),
            None,
            None,
            false,
            1.0,
            None,
            None,
        )
        .unwrap();
        h.add_scatter3d(
            3,
            &x1,
            &y1,
            &x1,
            None,
            None,
            Some(&cvals),
            Some("Viridis".into()),
            None,
            None,
            1.0,
            Some("S3D".into()),
        )
        .unwrap();
        h.add_line3d(
            3,
            &x1,
            &y1,
            &x1,
            Some("r"),
            Some(1.5),
            1.0,
            Some("L3D".into()),
            None,
            None,
            None,
        )
        .unwrap();

        let v0 = PyList::new(py, [0.0_f64, 0.0, 0.0]).unwrap();
        let v1 = PyList::new(py, [1.0_f64, 0.0, 0.0]).unwrap();
        let v2 = PyList::new(py, [0.0_f64, 1.0, 1.0]).unwrap();
        let verts = PyList::new(py, [&v0, &v1, &v2]).unwrap().into_any();
        let tri = PyList::new(py, [0_u32, 1, 2]).unwrap();
        let tris = PyList::new(py, [&tri]).unwrap().into_any();
        h.add_mesh3d(
            3,
            &verts,
            &tris,
            None,
            Some("teal"),
            0.9,
            Some("M3D".into()),
        )
        .unwrap();

        // Annotation
        h.add_annotation(
            0,
            "Peak".into(),
            0.5,
            0.8,
            Some("k"),
            Some(9.0),
            Some("center"),
            None,
            None,
            None,
            true,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            None,
            None,
        )
        .unwrap();

        // Guides
        let cb_ticks = PyList::new(py, [0.0_f64, 0.5, 1.0]).unwrap().into_any();
        h.add_colorbar(
            "span",
            None,
            Some(0),
            Some(1),
            Some(1),
            Some(1),
            "right",
            Some("Fire".into()),
            0.0,
            1.0,
            Some("Scale".into()),
            Some(&cb_ticks),
            Some(14.0),
            Some(5.0),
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
        h.add_legend(
            "figure",
            None,
            None,
            None,
            None,
            None,
            "b",
            Some("Legend".into()),
            Some(3),
            Some(true),
            Some(8.0),
            Some(vec![0, 1]),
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

        assert_eq!(h.spec.axes[0].series.len(), 4);
        assert_eq!(h.spec.axes[1].series.len(), 4);
        assert_eq!(h.spec.axes[2].series.len(), 4);
        assert_eq!(h.spec.axes[3].series.len(), 4);
        assert!(h.spec.validate().is_ok());

        let _pdf = h.to_pdf(py, true).unwrap();
        let _pdf_fast = h.to_pdf(py, false).unwrap();
        assert!(_pdf_fast.as_bytes().starts_with(b"%PDF-"));
        let _png = h.to_png(py, Some(100.0)).unwrap();
        let _svg = h.to_svg(py).unwrap();
        let _html = h.to_html(py).unwrap();
        let _layout = h.layout_json(py).unwrap();
    });
}
