use super::*;
use plotato_core::{AxesProjection, GuideTarget, LegendLocation, ScaleKind, ShareMode, Side};
use pyo3::types::{PyDict, PyList, PyTuple};

#[test]
fn module_helpers_return_expected_lists() {
    assert_eq!(version(), env!("CARGO_PKG_VERSION"));
    assert!(available_colormaps().contains(&"Fire".to_string()));
    assert!(available_colormaps().contains(&"Viridis".to_string()));
    assert!(available_cycles().contains(&"nature_minimal".to_string()));
    assert_eq!(
        available_themes(),
        vec!["ultraplot", "dark", "publication", "nature"]
    );
    #[cfg(feature = "wgpu")]
    assert_eq!(
        available_backends(),
        vec![
            "auto",
            "wgpu-fast",
            "wgpu-quality",
            "cpu",
            "svg",
            "pdf",
            "html",
            "typst"
        ]
    );
    #[cfg(not(feature = "wgpu"))]
    assert_eq!(
        available_backends(),
        vec!["auto", "cpu", "svg", "pdf", "html", "typst"]
    );
    let mut expected_projs: Vec<String> = plotato_geo::GeoProjection::builtin_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    expected_projs.push("globe".to_string());
    for preset in plotato_geo::extra_proj::historic_and_presets::PRESET_PROJECTION_NAMES {
        if !expected_projs.iter().any(|n| n == preset) {
            expected_projs.push((*preset).to_string());
        }
    }
    assert_eq!(expected_projs.len(), 58);
    assert_eq!(available_geo_projections(), expected_projs);
}

#[test]
fn figure_handle_rust_spec_and_json_roundtrip() {
    let mut handle = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(2, 2));
    assert_eq!(handle.axes_count(), 4);
    assert_eq!(handle.axes_ids(), vec![0, 1, 2, 3]);
    assert_eq!(handle.next_cycle_color(0).unwrap(), "#0072b2");
    handle.set_theme("nature_minimal").unwrap();
    assert_eq!(handle.next_cycle_color(0).unwrap(), "#2b5b84");

    handle.set_size_in(8.0, 6.0).unwrap();
    handle.set_dpi(200.0).unwrap();
    handle.set_theme("dark").unwrap();
    handle.set_suptitle(Some("Test Figure".to_string()));
    handle.set_abc(Some("(a)".to_string()), Some("ul")).unwrap();
    handle
        .set_axes_projection_3d(
            1,
            Some(30.0),
            Some(-45.0),
            Some(3.0),
            Some(40.0),
            Some(true),
        )
        .unwrap();
    assert!(matches!(
        handle.spec.axes[1].projection,
        AxesProjection::ThreeD(_)
    ));
    handle
        .set_camera3d(1, Some(20.0), None, None, None, Some(false))
        .unwrap();
    if let AxesProjection::ThreeD(cam) = &handle.spec.axes[1].projection {
        assert!((cam.elev_deg - 20.0).abs() < 1e-9);
        assert!((cam.azim_deg - (-45.0)).abs() < 1e-9);
        assert!(!cam.orthographic);
    } else {
        panic!("expected 3D projection");
    }

    handle.spec.grid.share_x = ShareMode::Auto;
    handle
        .spec
        .add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0], Some("Signal"))
        .unwrap();
    handle
        .spec
        .add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    handle.spec.add_colorbar(
        GuideTarget::Figure,
        Side::Right,
        "Fire",
        0.0,
        1.0,
        Some("Intensity"),
    );

    Python::initialize();
    Python::attach(|py| {
        let json = handle.to_json(py).unwrap();
        let decoded = FigureHandle::from_json(py, &json).unwrap();
        assert_eq!(handle.spec, decoded.spec);

        let layout = handle.layout_json(py).unwrap();
        assert!(layout.contains("figure_width_pt"));
        let svg = handle.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        let html = handle.to_html(py).unwrap();
        assert!(html.contains("<html") || html.contains("<!doctype html>"));
    });
}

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

#[test]
fn pyo3_v02_projections_twins_panels_norms_series_patches_and_rgba() {
    use numpy::PyUntypedArrayMethods;
    use plotato_core::{ColorNorm, GeoProjection, PatchSpec, SeriesSpec};

    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::subplots(
            2, 2, None, None, None, None, None, None, true, true, None, 100.0, None, None, None,
            None, None, None,
        )
        .unwrap();

        // Projections: Polar, Geo, Globe3D
        h.set_axes_projection_polar(0).unwrap();
        assert!(matches!(h.spec.axes[0].projection, AxesProjection::Polar));

        h.set_axes_projection_geo(
            1,
            "orthographic",
            Some(-20.0),
            Some(35.0),
            Some(true),
            Some(true),
            Some("#d8eaf6"),
            Some("#d5dec8"),
            Some(true),
            Some(false),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert!(matches!(
            h.spec.axes[1].projection,
            AxesProjection::Geo {
                projection: GeoProjection::Orthographic { .. },
                show_borders: true,
                show_rivers: false,
                ..
            }
        ));

        h.set_axes_projection_globe(
            2,
            Some(25.0),
            Some(-40.0),
            Some(2.8),
            Some(true),
            Some(false),
            None,
            None,
            Some(false),
            Some(true),
        )
        .unwrap();
        assert!(matches!(
            h.spec.axes[2].projection,
            AxesProjection::Globe3D {
                show_borders: false,
                show_rivers: true,
                ..
            }
        ));
        // set_camera3d preserves Globe3D
        h.set_camera3d(2, Some(15.0), None, None, None, None)
            .unwrap();
        if let AxesProjection::Globe3D { camera, .. } = &h.spec.axes[2].projection {
            assert!((camera.elev_deg - 15.0).abs() < 1e-9);
        } else {
            panic!("expected Globe3D to be preserved");
        }

        // Twin X, Twin Y, Marginal Panel & recursive axes mutation
        let tx_id = h.create_twin_x(3, None).unwrap();
        let ty_id = h.create_twin_y(3, None).unwrap();
        let panel_id = h.create_panel(3, "r", Some(0.5), Some(4.4), None).unwrap();
        assert_ne!(tx_id, 3);
        assert_ne!(ty_id, 3);
        assert_ne!(panel_id, 3);
        assert_ne!(tx_id, ty_id);
        assert_ne!(tx_id, panel_id);

        let x = PyList::new(py, [0.0_f64, 1.0, 2.0]).unwrap().into_any();
        let y = PyList::new(py, [10.0_f64, 20.0, 15.0]).unwrap().into_any();
        h.add_line(
            tx_id,
            &x,
            &y,
            Some("TwinX".into()),
            None,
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
        h.add_line(
            ty_id,
            &x,
            &y,
            Some("TwinY".into()),
            None,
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
        h.add_line(
            panel_id,
            &x,
            &y,
            Some("Panel".into()),
            None,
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
            tx_id,
            None,
            None,
            None,
            Some("Right Y".into()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("C3"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(h.spec.axes[3].twin_x.as_ref().unwrap().series.len(), 1);
        assert_eq!(
            h.spec.axes[3]
                .twin_x
                .as_ref()
                .unwrap()
                .config
                .ylabel
                .as_deref(),
            Some("Right Y")
        );
        assert!(
            h.spec.axes[3]
                .twin_x
                .as_ref()
                .unwrap()
                .config
                .y_color
                .is_some()
        );
        assert_eq!(h.spec.axes[3].twin_y.as_ref().unwrap().series.len(), 1);
        assert_eq!(h.spec.axes[3].panels[0].axes.series.len(), 1);

        // ColorNorm parsing (string, tuple, dict)
        let log_norm = "log".into_pyobject(py).unwrap().into_any();
        h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&log_norm),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(h.spec.axes[0].config.color_norm, ColorNorm::Log);

        let ts_norm = PyTuple::new(
            py,
            [
                "twoslope".into_pyobject(py).unwrap().into_any(),
                2.5_f64.into_pyobject(py).unwrap().into_any(),
            ],
        )
        .unwrap()
        .into_any();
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
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&ts_norm),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(
            h.spec.axes[1].config.color_norm,
            ColorNorm::TwoSlope { vcenter: 2.5 }
        );

        let b_dict = PyDict::new(py);
        b_dict.set_item("kind", "boundary").unwrap();
        b_dict.set_item("boundaries", [0.0_f64, 1.0, 5.0]).unwrap();
        let b_norm = b_dict.into_any();
        h.format_axes(
            2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&b_norm),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(
            h.spec.axes[2].config.color_norm,
            ColorNorm::Boundary(vec![0.0, 1.0, 5.0])
        );

        // New Series: HexBin, Stem, Pie, StreamPlot
        let (hvmin, hvmax) = h
            .add_hexbin(
                3,
                &x,
                &y,
                8,
                Some("Fire".into()),
                None,
                None,
                Some(&log_norm),
                0.9,
                Some("Hex".into()),
                None,
            )
            .unwrap();
        assert!(hvmin <= hvmax);
        assert!(matches!(
            h.spec.axes[3].series.last().unwrap(),
            SeriesSpec::HexBin {
                norm: ColorNorm::Log,
                gridsize: 8,
                ..
            }
        ));

        h.add_stem(
            3,
            &x,
            &y,
            0.0,
            Some("#2b5b84"),
            None,
            Some(1.2),
            Some(4.0),
            1.0,
            Some("Stem".into()),
            None,
        )
        .unwrap();

        let pie_vals = PyList::new(py, [30.0_f64, 50.0, 20.0]).unwrap().into_any();
        h.add_pie(
            0,
            &pie_vals,
            Some(vec!["A".into(), "B".into(), "C".into()]),
            None,
            None,
            90.0,
            true,
            1.0,
            None,
        )
        .unwrap();

        let s_xy = PyList::new(py, [-1.0_f64, 1.0]).unwrap().into_any();
        let r0 = PyList::new(py, [1.0_f64, 0.5]).unwrap();
        let r1 = PyList::new(py, [0.5_f64, 1.0]).unwrap();
        let mat = PyList::new(py, [&r0, &r1]).unwrap().into_any();
        h.add_streamplot(
            3,
            &s_xy,
            &s_xy,
            &mat,
            &mat,
            1.0,
            None,
            Some("Viridis".into()),
            Some(1.0),
            4.0,
            1.0,
            Some("Flow".into()),
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();

        // All 8 PatchSpec variants
        h.add_hline(
            3,
            5.0,
            0.0,
            1.0,
            Some("k"),
            Some(1.0),
            Some("--"),
            0.8,
            Some("HL".into()),
            None,
        )
        .unwrap();
        h.add_vline(
            3,
            1.0,
            0.0,
            1.0,
            Some("k"),
            Some(1.0),
            Some(":"),
            0.8,
            None,
            None,
        )
        .unwrap();
        h.add_hspan(
            3,
            2.0,
            4.0,
            0.0,
            1.0,
            Some("#2b5b84"),
            0.2,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        h.add_vspan(
            3,
            0.5,
            1.5,
            0.0,
            1.0,
            Some("#c85a32"),
            0.2,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        h.add_rect(
            3,
            0.1,
            0.2,
            0.5,
            0.6,
            Some("#ffffff"),
            Some("k"),
            Some(0.6),
            0.8,
            None,
            None,
        )
        .unwrap();
        h.add_circle(
            3,
            1.0,
            1.0,
            0.4,
            Some("#2a7b76"),
            None,
            None,
            0.7,
            None,
            None,
        )
        .unwrap();
        let p0 = PyList::new(py, [0.0_f64, 0.0]).unwrap();
        let p1 = PyList::new(py, [1.0_f64, 0.0]).unwrap();
        let p2 = PyList::new(py, [0.5_f64, 1.0]).unwrap();
        let poly_pts = PyList::new(py, [&p0, &p1, &p2]).unwrap().into_any();
        h.add_polygon(
            3,
            &poly_pts,
            Some("#d4a03c"),
            None,
            None,
            0.6,
            None,
            None,
            false,
        )
        .unwrap();
        h.add_arrow(
            3,
            1.0,
            2.0,
            [0.5, 1.5],
            Some("Peak".into()),
            Some("k"),
            Some(1.0),
            6.0,
            4.0,
            Some(8.0),
            None,
            None,
            None,
            None,
            None,
            None,
            false,
            false,
            None,
        )
        .unwrap();
        assert_eq!(h.spec.axes[3].patches.len(), 8);
        assert!(matches!(h.spec.axes[3].patches[7], PatchSpec::Arrow { .. }));

        // Swappable backend PNG + zero-copy RGBA
        #[cfg(feature = "wgpu")]
        {
            let png_fast = h
                .to_png_with_backend(py, Some(80.0), Some("wgpu-fast"))
                .unwrap();
            assert!(!png_fast.as_bytes(py).is_empty());
            let png_qual = h
                .to_png_with_backend(py, Some(80.0), Some("wgpu-quality"))
                .unwrap();
            assert!(!png_qual.as_bytes(py).is_empty());
        }
        #[cfg(not(feature = "wgpu"))]
        {
            assert!(
                h.to_png_with_backend(py, Some(80.0), Some("wgpu-fast"))
                    .is_err()
            );
            assert!(
                h.to_png_with_backend(py, Some(80.0), Some("wgpu-quality"))
                    .is_err()
            );
        }
        for alias in ["cpu", "cpu-raster", "tiny-skia", "skia"] {
            let png_cpu = h.to_png_with_backend(py, Some(80.0), Some(alias)).unwrap();
            assert_eq!(&png_cpu.as_bytes(py)[..8], b"\x89PNG\r\n\x1a\n");
        }
        let rgba = h.to_rgba(py, Some(80.0), Some(true), None).unwrap();
        let shape = rgba.shape();
        assert_eq!(shape.len(), 3);
        assert!(shape[0] > 0 && shape[1] > 0 && shape[2] == 4);
        let rgba_cpu = h.to_rgba(py, Some(80.0), None, Some("cpu")).unwrap();
        assert_eq!(rgba_cpu.shape(), shape);
    });
}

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
                hatch: HatchPattern::Slash,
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

#[test]
fn pyo3_v04_mosaic_extra_titles_taylor_colorbar_extend_and_wcs_parity() {
    use numpy::{PyArray1, PyArrayMethods};
    use plotato_core::{ColorbarExtend, GridCell, GuideSpec, WcsTickFormat};

    Python::initialize();
    Python::attach(|py| {
        // 1. Mosaic layout: [[1, 1, 2], [3, 4, 2]]
        let mut h = FigureHandle::from_mosaic(
            2,
            3,
            vec![(0, 0, 1, 2), (0, 2, 2, 1), (1, 0, 1, 1), (1, 1, 1, 1)],
            Some(vec![1.0, 1.0, 1.2]),
            Some(vec![1.0, 1.0]),
            Some(2.5),
            Some(1.0),
            None,
            None,
            true,
            true,
            None,
            120.0,
            Some("ultraplot"),
            Some(false),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(h.axes_count(), 4);
        assert_eq!(
            h.spec.axes[0].cell,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 2
            }
        );
        assert_eq!(
            h.spec.axes[1].cell,
            GridCell {
                row: 0,
                col: 2,
                rowspan: 2,
                colspan: 1
            }
        );
        assert!(
            FigureHandle::from_mosaic(
                2,
                2,
                vec![],
                None,
                None,
                None,
                None,
                None,
                None,
                true,
                true,
                None,
                100.0,
                None,
                None,
                None,
                None,
                None,
                None
            )
            .is_err()
        );
        assert!(
            FigureHandle::from_mosaic(
                2,
                2,
                vec![(0, 0, 0, 1)],
                None,
                None,
                None,
                None,
                None,
                None,
                true,
                true,
                None,
                100.0,
                None,
                None,
                None,
                None,
                None,
                None
            )
            .is_err()
        );
        assert!(
            FigureHandle::from_mosaic(
                2,
                2,
                vec![(1, 1, 2, 1)],
                None,
                None,
                None,
                None,
                None,
                None,
                true,
                true,
                None,
                100.0,
                None,
                None,
                None,
                None,
                None,
                None
            )
            .is_err()
        );

        // 2. Extra titles
        h.set_axes_extra_titles(
            0,
            Some("Left".into()),
            Some("Right".into()),
            Some("UL".into()),
            Some("UC".into()),
            Some("UR".into()),
            Some("LL".into()),
            Some("LC".into()),
            Some("LR".into()),
        )
        .unwrap();
        // Partial update preserves existing extra titles
        h.set_axes_extra_titles(
            0,
            Some("Left2".into()),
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
        assert_eq!(cfg.ltitle.as_deref(), Some("Left2"));
        assert_eq!(cfg.rtitle.as_deref(), Some("Right"));
        assert_eq!(cfg.ultitle.as_deref(), Some("UL"));
        assert_eq!(cfg.uctitle.as_deref(), Some("UC"));
        assert_eq!(cfg.urtitle.as_deref(), Some("UR"));
        assert_eq!(cfg.lltitle.as_deref(), Some("LL"));
        assert_eq!(cfg.lctitle.as_deref(), Some("LC"));
        assert_eq!(cfg.lrtitle.as_deref(), Some("LR"));

        // 3. Taylor diagram projection
        h.set_axes_projection_taylor(1, 2, Some(2.0), Some(1.0), false, None, None, None)
            .unwrap();
        assert_eq!(
            h.spec.axes[1].projection,
            AxesProjection::Taylor {
                quadrant: 2,
                std_max: Some(2.0),
                ref_std: Some(1.0),
                show_rmsd: false,
                corr_ticks: Vec::new(),
                theta_unit: None,
                corr_label: None,
            }
        );
        assert!(
            h.set_axes_projection_taylor(1, 5, None, None, true, None, None, None)
                .is_err()
        );
        assert!(
            h.set_axes_projection_taylor(1, 1, Some(-1.0), None, true, None, None, None)
                .is_err()
        );

        // 4. Colorbar extend
        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "right",
            Some("Fire".into()),
            0.0,
            1.0,
            None,
            None,
            None,
            None,
            Some("both"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Colorbar {
                extend: ColorbarExtend::Both,
                inset: None,
                ..
            }
        ));
        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "ur",
            Some("Viridis".into()),
            0.0,
            1.0,
            Some("Inset".into()),
            None,
            None,
            None,
            Some("max"),
            Some(0.45),
            Some(true),
            Some(0.85),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Colorbar {
                inset: Some(plotato_core::ColorbarInset {
                    loc: plotato_core::ColorbarInsetLoc::UpperRight,
                    ..
                }),
                ..
            }
        ));

        // 5. Full WCS parity (SIP, configure_wcs, overlays, beam, scalebar, batch transforms)
        h.set_wcs_projection(
            2,
            "TAN",
            (100.0, 100.0),
            (180.0, 30.0),
            ((-0.01, 0.0), (0.0, 0.01)),
            "ICRS",
            true,
            Some("white"),
            0.7,
            Some(vec![vec![0.0, 0.0], vec![0.0, 1e-5]]),
            Some(vec![vec![0.0, 0.0], vec![1e-5, 0.0]]),
            None,
            None,
            Some(":"),
            Some(0.8),
            Some(0.5),
            Some(0.5),
            Some("hh:mm:ss"),
            Some("dd:mm:ss"),
        )
        .unwrap();
        h.configure_wcs(
            2,
            Some(true),
            Some("#00ffff"),
            Some(0.55),
            Some("--"),
            Some(0.9),
            Some(0.25),
            None,
            Some("d.dd"),
            None,
            Some(false),
            Some(true),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let ov_idx = h
            .add_wcs_overlay(
                2,
                "GALACTIC",
                true,
                Some("gold"),
                0.8,
                ":",
                0.7,
                Some(1.0),
                Some(1.0),
                Some("deg"),
                Some("deg"),
                true,
                false,
                Some("l".into()),
                Some("b".into()),
            )
            .unwrap();
        assert_eq!(ov_idx, 0);
        h.configure_wcs_overlay(
            2,
            ov_idx,
            None,
            Some(false),
            None,
            Some(0.5),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(false),
            Some(true),
            None,
            None,
        )
        .unwrap();
        h.set_wcs_beam(
            2,
            0.05,
            0.03,
            30.0,
            "bottom left",
            Some("yellow"),
            Some("black"),
            true,
            0.06,
        )
        .unwrap();
        h.set_wcs_scalebar(
            2,
            0.2,
            Some("12'".into()),
            "bottom right",
            Some("white"),
            2.0,
            true,
            0.04,
        )
        .unwrap();

        if let AxesProjection::Wcs(wcs) = &h.spec.axes[2].projection {
            assert!(wcs.sip.is_some());
            assert_eq!(wcs.grid_color_hex.as_deref(), Some("#00ffff"));
            assert_eq!(wcs.grid_linestyle, "--");
            assert_eq!(wcs.formatter_lon, WcsTickFormat::DecimalDeg);
            assert_eq!(wcs.formatter_lat, WcsTickFormat::Dms);
            assert!(!wcs.ticklabel_visible_lon);
            assert!(wcs.ticklabel_visible_lat);
            assert_eq!(wcs.overlays.len(), 1);
            assert!(!wcs.overlays[0].show_grid);
            assert_eq!(wcs.overlays[0].label_lon.as_deref(), Some("l"));
            assert!(wcs.beam.is_some());
            assert!(wcs.scalebar.is_some());
        } else {
            panic!("expected WCS projection");
        }

        // Batch transforms: roundtrip + out-of-domain NaN + cross-frame
        let lon_in = PyArray1::from_vec(py, vec![180.0, 180.1, f64::NAN]);
        let lat_in = PyArray1::from_vec(py, vec![30.0, 30.1, 0.0]);
        let (px_arr, py_arr) = h
            .wcs_world_to_pixel_batch(py, 2, lon_in.readonly(), lat_in.readonly(), None)
            .unwrap();
        let px_slice = px_arr.bind(py).readonly();
        let py_slice = py_arr.bind(py).readonly();
        let px_vals = px_slice.as_slice().unwrap();
        let py_vals = py_slice.as_slice().unwrap();
        assert!((px_vals[0] - 99.0).abs() < 1e-6);
        assert!((py_vals[0] - 99.0).abs() < 1e-6);
        assert!(px_vals[2].is_nan() && py_vals[2].is_nan());

        let (lon_back, lat_back) = h
            .wcs_pixel_to_world_batch(
                py,
                2,
                px_arr.bind(py).readonly(),
                py_arr.bind(py).readonly(),
                None,
            )
            .unwrap();
        let lon_b = lon_back.bind(py).readonly();
        let lat_b = lat_back.bind(py).readonly();
        assert!((lon_b.as_slice().unwrap()[1] - 180.1).abs() < 1e-5);
        assert!((lat_b.as_slice().unwrap()[1] - 30.1).abs() < 1e-5);
        assert!(lon_b.as_slice().unwrap()[2].is_nan());

        // Cross-frame Galactic -> Pixel -> Galactic roundtrip
        let (glon, glat) = h
            .wcs_pixel_to_world_batch(
                py,
                2,
                px_arr.bind(py).readonly(),
                py_arr.bind(py).readonly(),
                Some("GALACTIC"),
            )
            .unwrap();
        let (px_gal, py_gal) = h
            .wcs_world_to_pixel_batch(
                py,
                2,
                glon.bind(py).readonly(),
                glat.bind(py).readonly(),
                Some("GALACTIC"),
            )
            .unwrap();
        assert!((px_gal.bind(py).readonly().as_slice().unwrap()[0] - 99.0).abs() < 1e-5);
        assert!((py_gal.bind(py).readonly().as_slice().unwrap()[0] - 99.0).abs() < 1e-5);

        // Layout + SVG smoke test for mosaic + Taylor + WCS
        assert!(h.spec.validate().is_ok());
        let layout = h.layout_json(py).unwrap();
        assert!(layout.contains("figure_width_pt"));
        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
    });
}

#[test]
fn parse_scale_kind_supports_five_new_native_scales() {
    use crate::parse::parse_scale_kind;

    Python::initialize();
    Python::attach(|py| {
        // 1. String specs (including aliases)
        assert_eq!(
            parse_scale_kind(&"logit".into_pyobject(py).unwrap().into_any()).unwrap(),
            ScaleKind::Logit
        );
        assert_eq!(
            parse_scale_kind(&"power".into_pyobject(py).unwrap().into_any()).unwrap(),
            ScaleKind::Power {
                gamma: 1.0,
                inverse: false
            }
        );
        assert_eq!(
            parse_scale_kind(&"inverse".into_pyobject(py).unwrap().into_any()).unwrap(),
            ScaleKind::Inverse
        );
        for alias in ["sine", "sinelat", "sine_lat", "sin"] {
            assert_eq!(
                parse_scale_kind(&alias.into_pyobject(py).unwrap().into_any()).unwrap(),
                ScaleKind::SineLat
            );
        }
        for alias in ["mercator", "merclat", "mercator_lat", "merc"] {
            assert_eq!(
                parse_scale_kind(&alias.into_pyobject(py).unwrap().into_any()).unwrap(),
                ScaleKind::MercatorLat { thresh: 85.0 }
            );
        }

        // 2. Dict specs matching python/plotato/scales.py .to_plotato_spec()
        let d_logit = PyDict::new(py);
        d_logit.set_item("kind", "logit").unwrap();
        assert_eq!(
            parse_scale_kind(&d_logit.into_any()).unwrap(),
            ScaleKind::Logit
        );

        let d_pow_gamma = PyDict::new(py);
        d_pow_gamma.set_item("kind", "power").unwrap();
        d_pow_gamma.set_item("gamma", 0.5).unwrap();
        assert_eq!(
            parse_scale_kind(&d_pow_gamma.into_any()).unwrap(),
            ScaleKind::Power {
                gamma: 0.5,
                inverse: false
            }
        );

        let d_pow_alias = PyDict::new(py);
        d_pow_alias.set_item("kind", "power").unwrap();
        d_pow_alias.set_item("power", 2.5).unwrap();
        assert_eq!(
            parse_scale_kind(&d_pow_alias.into_any()).unwrap(),
            ScaleKind::Power {
                gamma: 2.5,
                inverse: false
            }
        );

        let d_pow_default = PyDict::new(py);
        d_pow_default.set_item("kind", "power").unwrap();
        assert_eq!(
            parse_scale_kind(&d_pow_default.into_any()).unwrap(),
            ScaleKind::Power {
                gamma: 1.0,
                inverse: false
            }
        );

        let d_inv = PyDict::new(py);
        d_inv.set_item("kind", "inverse").unwrap();
        assert_eq!(
            parse_scale_kind(&d_inv.into_any()).unwrap(),
            ScaleKind::Inverse
        );

        let d_sine = PyDict::new(py);
        d_sine.set_item("kind", "sine").unwrap();
        assert_eq!(
            parse_scale_kind(&d_sine.into_any()).unwrap(),
            ScaleKind::SineLat
        );

        let d_merc = PyDict::new(py);
        d_merc.set_item("kind", "mercator").unwrap();
        d_merc.set_item("thresh", 85.0).unwrap();
        assert_eq!(
            parse_scale_kind(&d_merc.into_any()).unwrap(),
            ScaleKind::MercatorLat { thresh: 85.0 }
        );

        // 3. Tuple specs
        let t_pow = PyTuple::new(
            py,
            [
                "power".into_pyobject(py).unwrap().into_any(),
                0.25_f64.into_pyobject(py).unwrap().into_any(),
            ],
        )
        .unwrap();
        assert_eq!(
            parse_scale_kind(&t_pow.into_any()).unwrap(),
            ScaleKind::Power {
                gamma: 0.25,
                inverse: false
            }
        );

        // 4. Validation errors for invalid power gamma
        for bad_gamma in [0.0_f64, -1.5, f64::NAN, f64::INFINITY] {
            let d_bad = PyDict::new(py);
            d_bad.set_item("kind", "power").unwrap();
            d_bad.set_item("gamma", bad_gamma).unwrap();
            assert!(parse_scale_kind(&d_bad.into_any()).is_err());
        }
        assert!(parse_scale_kind(&"not_a_scale".into_pyobject(py).unwrap().into_any()).is_err());
    });
}

#[test]
fn parse_geo_projection_supports_all_eight_new_projections() {
    use crate::parse::parse_geo_projection;
    use plotato_core::GeoProjection;

    assert_eq!(
        parse_geo_projection("kav7", Some(15.0), None, None, None).unwrap(),
        GeoProjection::KavrayskiyVII { center_lon: 15.0 }
    );
    assert_eq!(
        parse_geo_projection("wintri", Some(-30.0), None, None, None).unwrap(),
        GeoProjection::WinkelTripel { center_lon: -30.0 }
    );
    assert_eq!(
        parse_geo_projection("npaeqd", Some(45.0), None, None, None).unwrap(),
        GeoProjection::NorthPolarAeqd { center_lon: 45.0 }
    );
    assert_eq!(
        parse_geo_projection("spaeqd", Some(-90.0), None, None, None).unwrap(),
        GeoProjection::SouthPolarAeqd { center_lon: -90.0 }
    );
    assert_eq!(
        parse_geo_projection("nplaea", None, None, None, None).unwrap(),
        GeoProjection::NorthPolarLaea { center_lon: 0.0 }
    );
    assert_eq!(
        parse_geo_projection("splaea", Some(120.0), None, None, None).unwrap(),
        GeoProjection::SouthPolarLaea { center_lon: 120.0 }
    );
    assert_eq!(
        parse_geo_projection("npgnom", Some(10.0), None, None, None).unwrap(),
        GeoProjection::NorthPolarGnomonic { center_lon: 10.0 }
    );
    assert_eq!(
        parse_geo_projection("spgnom", Some(-10.0), None, None, None).unwrap(),
        GeoProjection::SouthPolarGnomonic { center_lon: -10.0 }
    );
    assert!(parse_geo_projection("unknown_proj", None, None, None, None).is_err());

    let mut h = FigureHandle::subplots(
        1, 1, None, None, None, None, None, None, true, true, None, 100.0, None, None, None, None,
        None, None,
    )
    .unwrap();
    h.set_axes_projection_geo(
        0,
        "wintri",
        Some(20.0),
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
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        h.spec.axes[0].projection,
        AxesProjection::Geo {
            projection: GeoProjection::WinkelTripel { center_lon },
            ..
        } if (center_lon - 20.0).abs() < 1e-12
    ));
}

#[test]
fn add_legend_custom_entries_parses_schema_and_bypasses_auto() {
    use plotato_core::{GuideSpec, LegendSwatchKind};
    use plotato_style::{LineStyle, MarkerShape};

    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::subplots(
            1, 1, None, None, None, None, None, None, true, true, None, 100.0, None, None, None,
            None, None, None,
        )
        .unwrap();

        // Add a labeled line series that would normally populate auto_legend_entries.
        let x = PyList::new(py, [0.0_f64, 1.0]).unwrap().into_any();
        let y = PyList::new(py, [0.0_f64, 1.0]).unwrap().into_any();
        h.add_line(
            0,
            &x,
            &y,
            Some("AutoLine".into()),
            None,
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

        // Build entries matching python/plotato/legends.py::_serialize_entry schema
        let e_line = PyDict::new(py);
        e_line.set_item("label", "Custom Line").unwrap();
        e_line.set_item("color", "#ff0000").unwrap();
        e_line.set_item("kind", "line").unwrap();
        e_line.set_item("linestyle", "--").unwrap();
        e_line.set_item("linewidth", 2.5).unwrap();
        e_line.set_item("marker", "^").unwrap();
        e_line.set_item("markersize", 6.0).unwrap();
        e_line.set_item("alpha", 1.0).unwrap();
        e_line.set_item("edgecolor", py.None()).unwrap();
        e_line.set_item("hatch", py.None()).unwrap();

        let e_marker = PyDict::new(py);
        e_marker.set_item("label", "Scatter Entry").unwrap();
        e_marker.set_item("color", "#00ff0080").unwrap();
        e_marker.set_item("kind", "scatter").unwrap();
        e_marker.set_item("linestyle", py.None()).unwrap();
        e_marker.set_item("linewidth", py.None()).unwrap();
        e_marker.set_item("marker", "s").unwrap();
        e_marker.set_item("markersize", 5.0).unwrap();
        e_marker.set_item("alpha", 0.5).unwrap();
        e_marker.set_item("edgecolor", "#000000").unwrap();
        e_marker.set_item("hatch", py.None()).unwrap();

        let e_patch = PyDict::new(py);
        e_patch.set_item("label", "Patch Entry").unwrap();
        e_patch.set_item("color", "C0").unwrap();
        e_patch.set_item("kind", "patch").unwrap();
        e_patch.set_item("alpha", 0.4).unwrap();
        e_patch.set_item("edgecolor", "#22252A").unwrap();
        e_patch.set_item("hatch", "/").unwrap();

        let e_bar = PyDict::new(py);
        e_bar.set_item("label", "Bar Entry").unwrap();
        e_bar.set_item("kind", "bar").unwrap();

        let entries = PyList::new(py, [&e_line, &e_marker, &e_patch, &e_bar])
            .unwrap()
            .into_any();

        h.add_legend(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "ur",
            Some("Custom".into()),
            None,
            None,
            None,
            None,
            Some(&entries),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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

        // Verify auto_legend_entries was bypassed and all 4 custom entries were parsed accurately
        assert_eq!(h.spec.guides.len(), 1);
        let GuideSpec::Legend {
            entries: parsed, ..
        } = &h.spec.guides[0]
        else {
            panic!("expected Legend guide");
        };
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].label, "Custom Line");
        assert_eq!(parsed[0].color.to_rgba8(), [255, 0, 0, 255]);
        assert_eq!(
            parsed[0].kind,
            LegendSwatchKind::Line {
                linewidth: 2.5,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::TriangleUp,
            }
        );
        assert_eq!(parsed[0].markersize, Some(6.0));
        assert_eq!(parsed[0].edgecolor, None);
        assert_eq!(parsed[0].hatch, None);

        assert_eq!(parsed[1].label, "Scatter Entry");
        assert!((parsed[1].color.a - 0.5).abs() < 1e-6);
        assert_eq!(
            parsed[1].kind,
            LegendSwatchKind::Marker {
                marker: MarkerShape::Square
            }
        );
        assert_eq!(parsed[1].markersize, Some(5.0));
        assert_eq!(parsed[1].edgecolor.unwrap().to_rgba8(), [0, 0, 0, 255]);

        assert_eq!(parsed[2].label, "Patch Entry");
        assert!((parsed[2].color.a - 0.4).abs() < 1e-6);
        assert_eq!(parsed[2].kind, LegendSwatchKind::Patch);
        assert_eq!(parsed[2].hatch, Some(plotato_style::HatchPattern::Slash));

        assert_eq!(parsed[3].label, "Bar Entry");
        assert_eq!(parsed[3].kind, LegendSwatchKind::Patch);

        // When entries=None, existing auto_legend_entries behavior is preserved
        h.add_legend(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "ul",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        let GuideSpec::Legend {
            entries: auto_parsed,
            ..
        } = &h.spec.guides[1]
        else {
            panic!("expected Legend guide");
        };
        assert_eq!(auto_parsed.len(), 1);
        assert_eq!(auto_parsed[0].label, "AutoLine");

        // Invalid entry validation
        let bad_kind = PyDict::new(py);
        bad_kind.set_item("label", "Bad").unwrap();
        bad_kind.set_item("kind", "bogus").unwrap();
        let bad_list = PyList::new(py, [&bad_kind]).unwrap().into_any();
        assert!(
            h.add_legend(
                "axes",
                Some(0),
                None,
                None,
                None,
                None,
                "ur",
                None,
                None,
                None,
                None,
                None,
                Some(&bad_list),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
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
            .is_err()
        );

        let missing_label = PyDict::new(py);
        missing_label.set_item("kind", "line").unwrap();
        let missing_list = PyList::new(py, [&missing_label]).unwrap().into_any();
        assert!(
            h.add_legend(
                "axes",
                Some(0),
                None,
                None,
                None,
                None,
                "ur",
                None,
                None,
                None,
                None,
                None,
                Some(&missing_list),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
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
            .is_err()
        );

        // Layout + SVG smoke test with custom legend
        assert!(h.spec.validate().is_ok());
        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("Custom Line"));
        assert!(svg.contains("Scatter Entry"));
        assert!(svg.contains("Patch Entry"));
    });
}

#[test]
fn pyo3_v05_custom_cmap_theme_override_scales_norms_abc_grid_and_kwargs() {
    use crate::parse::{parse_abc_location, parse_color_norm, parse_scale_kind};
    use plotato_core::{AbcLocation, ColorNorm, GuideSpec};
    use plotato_style::TickDirection;

    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::subplots(
            2, 2, None, None, None, None, None, None, true, true, None, 120.0, None, None, None,
            None, None, None,
        )
        .unwrap();

        // 1. register_colormap + validation with custom colormap & _r suffix
        let lut = vec![[0, 0, 255, 255], [255, 255, 255, 255], [255, 0, 0, 255]];
        h.register_colormap("MyCustomMap".to_string(), lut.clone())
            .unwrap();
        assert_eq!(h.spec.custom_colormaps.get("MyCustomMap"), Some(&lut));
        assert!(h.register_colormap("Empty".to_string(), vec![]).is_err());
        assert!(h.register_colormap("   ".to_string(), lut).is_err());

        // Custom colormap passes validation in add_colorbar (including _r)
        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "right",
            Some("MyCustomMap_r".to_string()),
            0.0,
            1.0,
            Some("Custom".to_string()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(0.8),
            Some(true),
            Some(true),
            Some("left"),
            None,
            None,
            None,
            None,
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
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Colorbar {
                length_frac: Some(lf),
                draw_edges: true,
                reverse: true,
                tick_loc: Some(Side::Left),
                ..
            } if (*lf - 0.8).abs() < 1e-12
        ));

        // 2. set_theme_override (initial + merge + unknown key error)
        let ov1 = PyDict::new(py);
        ov1.set_item("font_size", 11.0).unwrap();
        ov1.set_item("axes_edgecolor", "#333333").unwrap();
        ov1.set_item("tick_direction", "in").unwrap();
        ov1.set_item("spines_top", true).unwrap();
        ov1.set_item("grid_minor_alpha", 0.25_f32).unwrap();
        ov1.set_item("axes_grid_minor", true).unwrap();
        h.set_theme_override(&ov1.into_any()).unwrap();

        let ov2 = PyDict::new(py);
        ov2.set_item("title_size", 14.0).unwrap();
        ov2.set_item("font_family", "Helvetica").unwrap();
        ov2.set_item("cmap_sequential", "MyCustomMap").unwrap();
        h.set_theme_override(&ov2.into_any()).unwrap();

        let ov = h.spec.theme_override.as_ref().unwrap();
        assert_eq!(ov.font_size, Some(11.0));
        assert_eq!(ov.title_size, Some(14.0));
        assert_eq!(ov.tick_direction, Some(TickDirection::In));
        assert_eq!(ov.spines_top, Some(true));
        assert_eq!(ov.grid_minor_alpha, Some(0.25));
        assert_eq!(ov.axes_grid_minor, Some(true));
        assert_eq!(ov.font_family.as_deref(), Some("Helvetica"));
        assert_eq!(ov.cmap_sequential.as_deref(), Some("MyCustomMap"));

        let bad_ov = PyDict::new(py);
        bad_ov.set_item("nonexistent_key", 1.0).unwrap();
        assert!(h.set_theme_override(&bad_ov.into_any()).is_err());

        // 3. parse_scale_kind: exp, cutoff, asinh, symlog linscale, power inverse, mercator thresh
        let d_exp = PyDict::new(py);
        d_exp.set_item("kind", "exp").unwrap();
        d_exp.set_item("a", 2.0).unwrap();
        d_exp.set_item("b", 0.5).unwrap();
        d_exp.set_item("c", 1.5).unwrap();
        d_exp.set_item("inverse", true).unwrap();
        assert_eq!(
            parse_scale_kind(&d_exp.into_any()).unwrap(),
            ScaleKind::Exp {
                a: 2.0,
                b: 0.5,
                c: 1.5,
                inverse: true
            }
        );

        let d_cutoff = PyDict::new(py);
        d_cutoff.set_item("kind", "cutoff").unwrap();
        d_cutoff
            .set_item("thresholds", [0.0_f64, 10.0, 20.0])
            .unwrap();
        d_cutoff.set_item("scales", [1.0_f64, 0.25, 1.0]).unwrap();
        assert_eq!(
            parse_scale_kind(&d_cutoff.into_any()).unwrap(),
            ScaleKind::Cutoff {
                thresholds: vec![0.0, 10.0, 20.0],
                scales: vec![1.0, 0.25, 1.0]
            }
        );

        let d_asinh = PyDict::new(py);
        d_asinh.set_item("kind", "asinh").unwrap();
        d_asinh.set_item("linear_width", 2.5).unwrap();
        assert_eq!(
            parse_scale_kind(&d_asinh.into_any()).unwrap(),
            ScaleKind::Asinh { linear_width: 2.5 }
        );

        let d_symlog = PyDict::new(py);
        d_symlog.set_item("kind", "symlog").unwrap();
        d_symlog.set_item("linthresh", 0.2).unwrap();
        d_symlog.set_item("linscale", 2.0).unwrap();
        d_symlog.set_item("base", 2.0).unwrap();
        assert_eq!(
            parse_scale_kind(&d_symlog.into_any()).unwrap(),
            ScaleKind::Symlog {
                linthresh: 0.2,
                linscale: 2.0,
                base: 2.0
            }
        );

        let d_pow_inv = PyDict::new(py);
        d_pow_inv.set_item("kind", "power").unwrap();
        d_pow_inv.set_item("gamma", 2.0).unwrap();
        d_pow_inv.set_item("inverse", true).unwrap();
        assert_eq!(
            parse_scale_kind(&d_pow_inv.into_any()).unwrap(),
            ScaleKind::Power {
                gamma: 2.0,
                inverse: true
            }
        );

        let d_merc = PyDict::new(py);
        d_merc.set_item("kind", "mercator").unwrap();
        d_merc.set_item("thresh", 80.0).unwrap();
        assert_eq!(
            parse_scale_kind(&d_merc.into_any()).unwrap(),
            ScaleKind::MercatorLat { thresh: 80.0 }
        );

        // 4. parse_color_norm: segmented, diverging, centered, power, symlog, discrete (recursive)
        let d_seg = PyDict::new(py);
        d_seg.set_item("kind", "segmented").unwrap();
        d_seg.set_item("levels", [0.0_f64, 1.0, 5.0, 20.0]).unwrap();
        assert_eq!(
            parse_color_norm(&d_seg.into_any()).unwrap(),
            ColorNorm::Segmented(vec![0.0, 1.0, 5.0, 20.0])
        );

        let d_div = PyDict::new(py);
        d_div.set_item("kind", "diverging").unwrap();
        d_div.set_item("vcenter", 1.5).unwrap();
        d_div.set_item("fair", false).unwrap();
        assert_eq!(
            parse_color_norm(&d_div.into_any()).unwrap(),
            ColorNorm::Diverging {
                vcenter: 1.5,
                fair: false
            }
        );

        let d_cen = PyDict::new(py);
        d_cen.set_item("kind", "centered").unwrap();
        d_cen.set_item("vcenter", -0.5).unwrap();
        assert_eq!(
            parse_color_norm(&d_cen.into_any()).unwrap(),
            ColorNorm::Diverging {
                vcenter: -0.5,
                fair: true
            }
        );

        let d_pnorm = PyDict::new(py);
        d_pnorm.set_item("kind", "power").unwrap();
        d_pnorm.set_item("gamma", 0.5).unwrap();
        assert_eq!(
            parse_color_norm(&d_pnorm.into_any()).unwrap(),
            ColorNorm::Power { gamma: 0.5 }
        );

        let d_slnorm = PyDict::new(py);
        d_slnorm.set_item("kind", "symlog").unwrap();
        d_slnorm.set_item("linthresh", 0.1).unwrap();
        d_slnorm.set_item("linscale", 1.5).unwrap();
        d_slnorm.set_item("base", 10.0).unwrap();
        assert_eq!(
            parse_color_norm(&d_slnorm.into_any()).unwrap(),
            ColorNorm::SymLog {
                linthresh: 0.1,
                linscale: 1.5,
                base: 10.0
            }
        );

        let d_inner = PyDict::new(py);
        d_inner.set_item("kind", "power").unwrap();
        d_inner.set_item("gamma", 2.0).unwrap();
        let d_disc = PyDict::new(py);
        d_disc.set_item("kind", "discrete").unwrap();
        d_disc
            .set_item("boundaries", [0.0_f64, 2.0, 4.0, 6.0])
            .unwrap();
        d_disc.set_item("inner", d_inner).unwrap();
        assert_eq!(
            parse_color_norm(&d_disc.into_any()).unwrap(),
            ColorNorm::Discrete {
                boundaries: vec![0.0, 2.0, 4.0, 6.0],
                inner: Box::new(ColorNorm::Power { gamma: 2.0 })
            }
        );

        // 5. All 11 AbcLocation variants
        let abc_cases = [
            ("l", AbcLocation::UpperLeftOuter),
            ("ul_outer", AbcLocation::UpperLeftOuter),
            ("c", AbcLocation::CenterOuter),
            ("uc_outer", AbcLocation::CenterOuter),
            ("r", AbcLocation::UpperRightOuter),
            ("ur_outer", AbcLocation::UpperRightOuter),
            ("ol", AbcLocation::OuterLeft),
            ("outer_left", AbcLocation::OuterLeft),
            ("outer left", AbcLocation::OuterLeft),
            ("or", AbcLocation::OuterRight),
            ("outer_right", AbcLocation::OuterRight),
            ("outer right", AbcLocation::OuterRight),
            ("ul", AbcLocation::UpperLeftInner),
            ("upper left", AbcLocation::UpperLeftInner),
            ("uc", AbcLocation::UpperCenterInner),
            ("upper center", AbcLocation::UpperCenterInner),
            ("ur", AbcLocation::UpperRightInner),
            ("upper right", AbcLocation::UpperRightInner),
            ("ll", AbcLocation::LowerLeftInner),
            ("lower left", AbcLocation::LowerLeftInner),
            ("lc", AbcLocation::LowerCenterInner),
            ("lower center", AbcLocation::LowerCenterInner),
            ("lr", AbcLocation::LowerRightInner),
            ("lower right", AbcLocation::LowerRightInner),
        ];
        for (input, expected) in abc_cases {
            assert_eq!(parse_abc_location(input).unwrap(), expected, "abc={input}");
        }

        // 6. set_grid_spacing, set_grid_super_labels, set_share_levels
        h.set_grid_spacing(
            Some(12.0),
            Some(14.0),
            Some(20.0),
            Some(10.0),
            Some(18.0),
            Some(16.0),
            None,
            None,
            None,
            None,
            false,
            false,
        )
        .unwrap();
        assert_eq!(h.spec.grid.wspace_pt, Some(12.0));
        assert_eq!(h.spec.grid.hspace_pt, Some(14.0));
        assert_eq!(h.spec.grid.left_pad_pt, Some(20.0));
        assert_eq!(h.spec.grid.right_pad_pt, Some(10.0));
        assert_eq!(h.spec.grid.top_pad_pt, Some(18.0));
        assert_eq!(h.spec.grid.bottom_pad_pt, Some(16.0));
        assert!(
            h.set_grid_spacing(
                Some(-1.0),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                false,
                false,
            )
            .is_err()
        );

        h.set_grid_super_labels(
            Some(vec!["Row 1".into(), "Row 2".into()]),
            Some(vec!["R1".into(), "R2".into()]),
            Some(vec!["Col 1".into(), "Col 2".into()]),
            Some(vec!["B1".into(), "B2".into()]),
        );
        assert_eq!(h.spec.grid.left_labels, vec!["Row 1", "Row 2"]);
        assert_eq!(h.spec.grid.right_labels, vec!["R1", "R2"]);
        assert_eq!(h.spec.grid.top_labels, vec!["Col 1", "Col 2"]);
        assert_eq!(h.spec.grid.bottom_labels, vec!["B1", "B2"]);

        h.set_share_levels(Some(3), Some(2));
        assert_eq!(h.spec.grid.share_x_level, Some(3));
        assert_eq!(h.spec.grid.share_y_level, Some(2));

        // 7. New format_axes kwargs
        h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(true),
            Some(false),
            Some(30.0),
            Some("top"),
            Some("right"),
            Some("in"),
            Some("inout"),
            Some((0.0, 5.0)),
            Some((-1.0, 1.0)),
            Some("zero".into()),
            Some("center".into()),
            Some(10.5),
            Some(11.5),
            Some("#112233"),
            Some("#445566"),
            None,
            None,
            Some(8.5),
            Some(9.5),
            Some("A.".into()),
            Some("lr"),
            None,
            None,
            None,
            None,
            Some("#aa1122"),
            Some("#2233bb"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(cfg.x_color.unwrap().to_hex(), "#aa1122");
        assert_eq!(cfg.y_color.unwrap().to_hex(), "#2233bb");
        assert_eq!(cfg.grid_minor_x, Some(true));
        assert_eq!(cfg.grid_minor_y, Some(false));
        assert!((cfg.tick_rotation_y - 30.0).abs() < 1e-12);
        assert_eq!(cfg.x_tick_loc, Some(Side::Top));
        assert_eq!(cfg.y_tick_loc, Some(Side::Right));
        assert_eq!(cfg.tick_dir_x, Some(TickDirection::In));
        assert_eq!(cfg.tick_dir_y, Some(TickDirection::InOut));
        assert_eq!(cfg.x_bounds, Some((0.0, 5.0)));
        assert_eq!(cfg.y_bounds, Some((-1.0, 1.0)));
        assert_eq!(cfg.x_spine_loc.as_deref(), Some("zero"));
        assert_eq!(cfg.y_spine_loc.as_deref(), Some("center"));
        assert_eq!(cfg.xlabel_size, Some(10.5));
        assert_eq!(cfg.ylabel_size, Some(11.5));
        assert_eq!(cfg.xlabel_color.unwrap().to_hex(), "#112233");
        assert_eq!(cfg.ylabel_color.unwrap().to_hex(), "#445566");
        assert_eq!(cfg.tick_label_size_x, Some(8.5));
        assert_eq!(cfg.tick_label_size_y, Some(9.5));
        assert_eq!(cfg.abc_override.as_deref(), Some("A."));
        assert_eq!(cfg.abc_loc_override, Some(AbcLocation::LowerRightInner));

        // 8. New add_legend kwargs
        h.add_legend(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "ur",
            Some("Styled".into()),
            Some(2),
            Some(true),
            Some(8.5),
            None,
            None,
            Some("F".into()),
            Some(true),
            Some(true),
            Some(true),
            Some("#f0f0f0"),
            Some("#222222"),
            Some(0.75),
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
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Legend {
                order: Some(ord),
                center: true,
                alphabetize: true,
                reverse: true,
                facecolor: Some(_),
                edgecolor: Some(_),
                frame_alpha: Some(fa),
                ..
            } if ord == "F" && (*fa - 0.75).abs() < 1e-6
        ));

        // 9. New add_annotation kwargs
        h.add_annotation(
            0,
            "Boxed".into(),
            0.2,
            0.7,
            Some("#ffffff"),
            Some(10.0),
            Some("center"),
            None,
            None,
            None,
            true,
            Some(45.0),
            Some("#000000"),
            Some(1.5),
            Some("#2b5b84"),
            Some("#111111"),
            Some(3.0),
            None,
            None,
            false,
            None,
        )
        .unwrap();
        let ann = h.spec.axes[0].annotations.last().unwrap();
        assert!((ann.rotation_deg - 45.0).abs() < 1e-12);
        assert_eq!(ann.border_color.unwrap().to_hex(), "#000000");
        assert!((ann.border_width - 1.5).abs() < 1e-12);
        assert_eq!(ann.bbox_facecolor.unwrap().to_hex(), "#2b5b84");
        assert_eq!(ann.bbox_edgecolor.unwrap().to_hex(), "#111111");
        assert!((ann.bbox_pad - 3.0).abs() < 1e-12);
    });
}

#[test]
fn parse_geo_projection_supports_all_ten_new_regional_and_satellite_projections() {
    use crate::parse::parse_geo_projection;
    use plotato_core::GeoProjection;

    // 1. Lambert Conformal Conic
    for alias in ["lcc", "lambertconformal", "lambert_conformal"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-96.0), Some(39.0), Some((30.0, 60.0)), None).unwrap(),
            GeoProjection::LambertConformal {
                center_lon: -96.0,
                center_lat: 39.0,
                std_parallels: (30.0, 60.0),
            }
        );
    }
    // 2. Albers Equal Area
    for alias in ["aea", "albers", "albersequalarea", "albers_equal_area"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-95.0), Some(40.0), Some((29.5, 45.5)), None).unwrap(),
            GeoProjection::AlbersEqualArea {
                center_lon: -95.0,
                center_lat: 40.0,
                std_parallels: (29.5, 45.5),
            }
        );
    }
    // 3. Lambert Azimuthal Equal Area
    for alias in [
        "laea",
        "lambertazimuthalequalarea",
        "lambert_azimuthal_equal_area",
    ] {
        assert_eq!(
            parse_geo_projection(alias, Some(10.0), Some(52.0), None, None).unwrap(),
            GeoProjection::LambertAzimuthalEqualArea {
                center_lon: 10.0,
                center_lat: 52.0,
            }
        );
    }
    // 4. Azimuthal Equidistant
    for alias in ["aeqd", "azimuthalequidistant", "azimuthal_equidistant"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-74.0), Some(40.7), None, None).unwrap(),
            GeoProjection::AzimuthalEquidistant {
                center_lon: -74.0,
                center_lat: 40.7,
            }
        );
    }
    // 5. Stereographic
    for alias in ["stere", "stereographic"] {
        assert_eq!(
            parse_geo_projection(alias, Some(0.0), Some(60.0), None, None).unwrap(),
            GeoProjection::Stereographic {
                center_lon: 0.0,
                center_lat: 60.0,
            }
        );
    }
    // 6. Gnomonic
    for alias in ["gnom", "gnomonic"] {
        assert_eq!(
            parse_geo_projection(alias, Some(15.0), Some(-30.0), None, None).unwrap(),
            GeoProjection::Gnomonic {
                center_lon: 15.0,
                center_lat: -30.0,
            }
        );
    }
    // 7. Transverse Mercator
    for alias in ["tmerc", "transversemercator", "transverse_mercator"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-3.0), Some(55.0), None, None).unwrap(),
            GeoProjection::TransverseMercator {
                center_lon: -3.0,
                center_lat: 55.0,
            }
        );
    }
    // 8. Miller
    for alias in ["mill", "miller"] {
        assert_eq!(
            parse_geo_projection(alias, Some(180.0), None, None, None).unwrap(),
            GeoProjection::Miller { center_lon: 180.0 }
        );
    }
    // 9. Equidistant Conic
    for alias in ["eqdc", "equidistantconic", "equidistant_conic"] {
        assert_eq!(
            parse_geo_projection(alias, Some(20.0), Some(45.0), Some((35.0, 55.0)), None).unwrap(),
            GeoProjection::EquidistantConic {
                center_lon: 20.0,
                center_lat: 45.0,
                std_parallels: (35.0, 55.0),
            }
        );
    }
    // 10. Geostationary
    for alias in ["geos", "geostationary"] {
        assert_eq!(
            parse_geo_projection(alias, Some(-75.0), None, None, Some(35_786_000.0)).unwrap(),
            GeoProjection::Geostationary {
                center_lon: -75.0,
                satellite_height: 35_786_000.0,
            }
        );
    }

    // Validation errors
    assert!(parse_geo_projection("geos", None, None, None, Some(-100.0)).is_err());
    assert!(parse_geo_projection("lcc", None, None, Some((f64::NAN, 45.0)), None).is_err());
}

#[test]
fn configure_geo_polar_and_taylor_bindings() {
    use plotato_core::GeoProjection;

    let mut h = FigureHandle::subplots(
        1, 3, None, None, None, None, None, None, true, true, None, 120.0, None, None, None, None,
        None, None,
    )
    .unwrap();

    // 1. Geo: set_axes_projection_geo with all new kwargs + configure_geo post-creation
    h.set_axes_projection_geo(
        0,
        "lcc",
        Some(-96.0),
        Some(39.0),
        Some(true),
        Some(true),
        Some("#cce5ff"),
        Some("#e6e2d3"),
        Some(true),
        Some(true),
        Some((33.0, 45.0)),
        None,
        Some((-130.0, -60.0)),
        Some((20.0, 55.0)),
        None,
        Some(15.0),
        Some(10.0),
        Some(true),
        Some(true),
        Some(false),
        Some(true),
        Some(true),
        Some(false),
        Some(true),
        Some("#111111"),
        Some("#222222"),
        Some("#336699"),
        Some("#99ccff"),
        Some(true),
        Some("#777777"),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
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

    match &h.spec.axes[0].projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            lon_step,
            lat_step,
            show_labels,
            show_lon_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
            ..
        } => {
            assert_eq!(
                *projection,
                GeoProjection::LambertConformal {
                    center_lon: -96.0,
                    center_lat: 39.0,
                    std_parallels: (33.0, 45.0),
                }
            );
            assert!((*center_lon - (-96.0)).abs() < 1e-12);
            assert_eq!(*lonlim, Some((-130.0, -60.0)));
            assert_eq!(*latlim, Some((20.0, 55.0)));
            assert_eq!(*lon_step, Some(15.0));
            assert_eq!(*lat_step, Some(10.0));
            assert!(*show_labels);
            assert_eq!(*show_lon_labels, Some(true));
            assert_eq!(*show_lat_labels, Some(false));
            assert!(*dms);
            assert!(*show_lakes);
            assert!(!*round_boundary);
            assert_eq!(*show_minor_graticules, Some(true));
            assert_eq!(coast_color.unwrap().to_hex(), "#111111");
            assert_eq!(border_color.unwrap().to_hex(), "#222222");
            assert_eq!(river_color.unwrap().to_hex(), "#336699");
            assert_eq!(lake_color.unwrap().to_hex(), "#99ccff");
            assert!(*show_innerborders);
            assert_eq!(innerborders_color.unwrap().to_hex(), "#777777");
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }

    // Mutate via configure_geo without resetting projection
    h.configure_geo(
        0,
        Some(-100.0),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(50.0),
        Some(20.0),
        None,
        Some(false),
        None,
        Some(true),
        Some(false),
        Some(false),
        Some(true),
        Some(false),
        Some("#444444"),
        None,
        None,
        None,
        Some(false),
        None,
        Some("#555555"),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    match &h.spec.axes[0].projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            boundinglat,
            lon_step,
            show_labels,
            show_lat_labels,
            dms,
            show_lakes,
            round_boundary,
            show_minor_graticules,
            coast_color,
            show_innerborders,
            innerborders_color,
            ..
        } => {
            assert_eq!(
                *projection,
                GeoProjection::LambertConformal {
                    center_lon: -100.0,
                    center_lat: 39.0,
                    std_parallels: (33.0, 45.0),
                }
            );
            assert!((*center_lon - (-100.0)).abs() < 1e-12);
            assert_eq!(*boundinglat, Some(50.0));
            assert_eq!(*lon_step, Some(20.0));
            assert!(!*show_labels);
            assert_eq!(*show_lat_labels, Some(true));
            assert!(!*dms);
            assert!(!*show_lakes);
            assert!(*round_boundary);
            assert_eq!(*show_minor_graticules, Some(false));
            assert_eq!(coast_color.unwrap().to_hex(), "#444444");
            assert!(!*show_innerborders);
            assert_eq!(innerborders_color.unwrap().to_hex(), "#555555");
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }
    // configure_geo on non-geo axes fails
    assert!(
        h.configure_geo(
            1, None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None,
        )
        .is_err()
    );

    // 2. Polar: configure_polar
    h.set_axes_projection_polar(1).unwrap();
    h.configure_polar(
        1,
        Some(90.0),
        Some(-1.0),
        Some((0.0, 180.0)),
        Some(-5.0),
        Some(45.0),
        Some(false),
        Some(true),
        Some(30.0),
        Some("Azimuth".into()),
        Some("Radius".into()),
    )
    .unwrap();
    let p = &h.spec.axes[1].config.polar;
    assert!((p.theta0_deg - 90.0).abs() < 1e-12);
    assert!((p.theta_dir - (-1.0)).abs() < 1e-12);
    assert_eq!(p.thetalim, Some((0.0, 180.0)));
    assert_eq!(p.r0, Some(-5.0));
    assert!((p.r_label_pos_deg - 45.0).abs() < 1e-12);
    assert!(!p.show_r_border);
    assert!(p.r_scale_log);
    assert_eq!(p.theta_step_deg, Some(30.0));
    assert_eq!(p.theta_label.as_deref(), Some("Azimuth"));
    assert_eq!(p.r_label.as_deref(), Some("Radius"));
    assert!(
        h.configure_polar(
            1,
            None,
            Some(0.0),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )
        .is_err()
    );

    // 3. Taylor: Q1..Q4 + corr_ticks/theta_unit/corr_label + configure_taylor
    h.set_axes_projection_taylor(
        2,
        4,
        Some(2.5),
        Some(1.0),
        true,
        Some(vec![-0.5, 0.0, 0.5, 0.9, 0.99]),
        Some("deg".into()),
        Some("Pearson r".into()),
    )
    .unwrap();
    assert_eq!(
        h.spec.axes[2].projection,
        AxesProjection::Taylor {
            quadrant: 4,
            std_max: Some(2.5),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: vec![-0.5, 0.0, 0.5, 0.9, 0.99],
            theta_unit: Some("deg".into()),
            corr_label: Some("Pearson r".into()),
        }
    );
    h.configure_taylor(
        2,
        Some(3),
        Some(1.2),
        Some(false),
        Some(3.0),
        Some(vec![0.0, 0.7, 0.95]),
        Some("rad".into()),
        Some("Corr".into()),
    )
    .unwrap();
    assert_eq!(
        h.spec.axes[2].projection,
        AxesProjection::Taylor {
            quadrant: 3,
            std_max: Some(3.0),
            ref_std: Some(1.2),
            show_rmsd: false,
            corr_ticks: vec![0.0, 0.7, 0.95],
            theta_unit: Some("rad".into()),
            corr_label: Some("Corr".into()),
        }
    );
    assert!(
        h.configure_taylor(2, Some(0), None, None, None, None, None, None)
            .is_err()
    );
    assert!(
        h.configure_taylor(1, Some(1), None, None, None, None, None, None)
            .is_err()
    );
}

#[test]
fn parse_locator_and_formatter_specs_and_wire_into_axes_and_colorbar() {
    use crate::parse::{parse_formatter_spec, parse_locator_spec};
    use plotato_core::{FormatterSpec, GuideSpec, LocatorSpec};

    Python::initialize();
    Python::attach(|py| {
        // Locator strings
        assert_eq!(
            parse_locator_spec(&"auto".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Auto
        );
        assert_eq!(
            parse_locator_spec(&"null".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Null
        );
        assert_eq!(
            parse_locator_spec(&"none".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Null
        );
        assert_eq!(
            parse_locator_spec(&"log".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Log { base: 10.0 }
        );

        // Locator dicts
        let d_maxn = PyDict::new(py);
        d_maxn.set_item("kind", "maxn").unwrap();
        d_maxn.set_item("nbins", 7_usize).unwrap();
        assert_eq!(
            parse_locator_spec(&d_maxn.into_any()).unwrap(),
            LocatorSpec::MaxN { nbins: 7 }
        );

        let d_mult = PyDict::new(py);
        d_mult.set_item("kind", "multiple").unwrap();
        d_mult.set_item("base", 2.5_f64).unwrap();
        d_mult.set_item("offset", 0.5_f64).unwrap();
        assert_eq!(
            parse_locator_spec(&d_mult.into_any()).unwrap(),
            LocatorSpec::Multiple {
                base: 2.5,
                offset: 0.5
            }
        );

        let d_lin = PyDict::new(py);
        d_lin.set_item("kind", "linear").unwrap();
        d_lin.set_item("numticks", 5_usize).unwrap();
        assert_eq!(
            parse_locator_spec(&d_lin.into_any()).unwrap(),
            LocatorSpec::Linear { numticks: 5 }
        );

        let d_fix = PyDict::new(py);
        d_fix.set_item("kind", "fixed").unwrap();
        d_fix.set_item("values", [0.0_f64, 1.5, 3.0]).unwrap();
        assert_eq!(
            parse_locator_spec(&d_fix.into_any()).unwrap(),
            LocatorSpec::Fixed(vec![0.0, 1.5, 3.0])
        );

        let d_disc = PyDict::new(py);
        d_disc.set_item("kind", "discrete").unwrap();
        d_disc.set_item("values", [1.0_f64, 2.0, 4.0, 8.0]).unwrap();
        d_disc.set_item("nbins", 3_usize).unwrap();
        assert_eq!(
            parse_locator_spec(&d_disc.into_any()).unwrap(),
            LocatorSpec::Discrete {
                values: vec![1.0, 2.0, 4.0, 8.0],
                nbins: Some(3)
            }
        );

        let d_log = PyDict::new(py);
        d_log.set_item("kind", "log").unwrap();
        d_log.set_item("base", 2.0_f64).unwrap();
        assert_eq!(
            parse_locator_spec(&d_log.into_any()).unwrap(),
            LocatorSpec::Log { base: 2.0 }
        );

        // Formatter strings
        assert_eq!(
            parse_formatter_spec(&"auto".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Auto {
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new()
            }
        );
        assert_eq!(
            parse_formatter_spec(&"null".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Null
        );
        assert_eq!(
            parse_formatter_spec(&"none".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Null
        );
        assert_eq!(
            parse_formatter_spec(&"simple".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Simple {
                precision: None,
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new()
            }
        );
        assert_eq!(
            parse_formatter_spec(&"sci".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Sci { precision: 1 }
        );
        assert_eq!(
            parse_formatter_spec(&"sigfig".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::SigFig {
                sigfig: 3,
                base: 1.0,
                zerotrim: true
            }
        );
        assert_eq!(
            parse_formatter_spec(&"percent".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Percent {
                xmax: 100.0,
                decimals: None,
                symbol: "%".into()
            }
        );
        assert_eq!(
            parse_formatter_spec(&"deg".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: false,
                is_lon: None
            }
        );
        assert_eq!(
            parse_formatter_spec(&"lon".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: false,
                is_lon: Some(true)
            }
        );
        assert_eq!(
            parse_formatter_spec(&"lat".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: false,
                is_lon: Some(false)
            }
        );
        assert_eq!(
            parse_formatter_spec(&"dms".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: true,
                is_lon: None
            }
        );
        assert_eq!(
            parse_formatter_spec(&"dmslon".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: true,
                is_lon: Some(true)
            }
        );
        assert_eq!(
            parse_formatter_spec(&"dmslat".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: true,
                is_lon: Some(false)
            }
        );

        // Formatter dicts
        let d_pct = PyDict::new(py);
        d_pct.set_item("kind", "percent").unwrap();
        d_pct.set_item("xmax", 1.0_f64).unwrap();
        d_pct.set_item("decimals", 1_usize).unwrap();
        d_pct.set_item("symbol", "%").unwrap();
        assert_eq!(
            parse_formatter_spec(&d_pct.into_any()).unwrap(),
            FormatterSpec::Percent {
                xmax: 1.0,
                decimals: Some(1),
                symbol: "%".into()
            }
        );

        let d_frac = PyDict::new(py);
        d_frac.set_item("kind", "frac").unwrap();
        d_frac.set_item("symbol", "pi").unwrap();
        d_frac.set_item("number", std::f64::consts::PI).unwrap();
        assert_eq!(
            parse_formatter_spec(&d_frac.into_any()).unwrap(),
            FormatterSpec::Frac {
                symbol: "pi".into(),
                number: std::f64::consts::PI
            }
        );

        let d_fixed_fmt = PyDict::new(py);
        d_fixed_fmt.set_item("kind", "fixed").unwrap();
        d_fixed_fmt.set_item("labels", ["lo", "mid", "hi"]).unwrap();
        assert_eq!(
            parse_formatter_spec(&d_fixed_fmt.into_any()).unwrap(),
            FormatterSpec::Fixed(vec!["lo".into(), "mid".into(), "hi".into()])
        );

        // Objects with .to_plotato_spec()
        let ns = PyDict::new(py);
        py.run(
            c"
class CustomLoc:
    def to_plotato_spec(self):
        return {'kind': 'multiple', 'base': 5.0, 'offset': 1.0}

class CustomFmt:
    def to_plotato_spec(self):
        return {'kind': 'sci', 'precision': 2}

loc_obj = CustomLoc()
fmt_obj = CustomFmt()
",
            None,
            Some(&ns),
        )
        .unwrap();
        let loc_obj = ns.get_item("loc_obj").unwrap().unwrap();
        let fmt_obj = ns.get_item("fmt_obj").unwrap().unwrap();
        assert_eq!(
            parse_locator_spec(&loc_obj).unwrap(),
            LocatorSpec::Multiple {
                base: 5.0,
                offset: 1.0
            }
        );
        assert_eq!(
            parse_formatter_spec(&fmt_obj).unwrap(),
            FormatterSpec::Sci { precision: 2 }
        );

        // Wire through format_axes and add_colorbar
        let mut h = FigureHandle::subplots(
            1, 1, None, None, None, None, None, None, true, true, None, 120.0, None, None, None,
            None, None, None,
        )
        .unwrap();
        let yloc = "log".into_pyobject(py).unwrap().into_any();
        let yfmt = "dmslat".into_pyobject(py).unwrap().into_any();
        h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&loc_obj),
            Some(&yloc),
            Some(&fmt_obj),
            Some(&yfmt),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(
            h.spec.axes[0].config.x_locator,
            Some(LocatorSpec::Multiple {
                base: 5.0,
                offset: 1.0
            })
        );
        assert_eq!(
            h.spec.axes[0].config.y_locator,
            Some(LocatorSpec::Log { base: 10.0 })
        );
        assert_eq!(
            h.spec.axes[0].config.x_formatter,
            Some(FormatterSpec::Sci { precision: 2 })
        );
        assert_eq!(
            h.spec.axes[0].config.y_formatter,
            Some(FormatterSpec::Degree {
                dms: true,
                is_lon: Some(false)
            })
        );

        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "right",
            Some("Viridis".into()),
            0.0,
            100.0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(&loc_obj),
            Some(&fmt_obj),
            Some("top"),
            None,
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
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Colorbar {
                locator: Some(LocatorSpec::Multiple { base, offset }),
                formatter: Some(FormatterSpec::Sci { precision: 2 }),
                align: plotato_core::GuideAlign::Start,
                ..
            } if (*base - 5.0).abs() < 1e-12 && (*offset - 1.0).abs() < 1e-12
        ));
    });
}

#[test]
fn pyo3_wave_a_guides_format_gridspec_and_panel_parity() {
    use plotato_core::{GuideSpec, LegendSwatchKind, Side};
    use plotato_style::{FontWeight, TickDirection};
    use pyo3::types::{PyDict, PyList};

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
            false,
            false,
            None,
            100.0,
            None,
            None,
            Some(true), // align_labels
            Some(12.0), // outer_pad_pt
            Some(10.0), // inner_pad_pt
            Some(5.5),  // panel_pad_pt
        )
        .unwrap();
        assert!(h.spec.grid.align_labels);
        assert!((h.spec.grid.outer_pad_pt - 12.0).abs() < 1e-9);
        assert!((h.spec.grid.inner_pad_pt - 10.0).abs() < 1e-9);
        assert_eq!(h.spec.grid.panel_pad_pt, Some(5.5));

        // Panel with share=False and inherited panel_pad_pt
        let pid = h
            .create_panel(0, "r", Some(0.4), None, Some(false))
            .unwrap();
        assert!(pid >= 4);
        assert!(!h.spec.axes[0].panels[0].share);
        assert!((h.spec.axes[0].panels[0].pad_pt - 5.5).abs() < 1e-9);

        // Axes fine tick/title/abc styling
        h.format_axes(
            0,
            Some("Styled Axes".to_string()),
            None,
            Some("X".to_string()),
            Some("Y".to_string()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("(a)".to_string()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(6.5),  // xtick_len_pt
            Some(0.0),  // ytick_len_pt
            Some(1.4),  // xtick_width_pt
            Some(0.9),  // ytick_width_pt
            Some(11.0), // title_pad_pt
            None,       // title_above
            Some(true), // title_border
            Some(true), // title_bbox
            Some(true), // abc_border
            Some(true), // abc_bbox
            None,       // x_spine_bounds
            None,       // y_spine_bounds
            None,       // inbounds
            None,       // xtick_minor_len_pt
            None,       // ytick_minor_len_pt
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(cfg.xtick_len_pt, Some(6.5));
        assert_eq!(cfg.ytick_len_pt, Some(0.0));
        assert_eq!(cfg.xtick_width_pt, Some(1.4));
        assert_eq!(cfg.ytick_width_pt, Some(0.9));
        assert_eq!(cfg.title_pad_pt, Some(11.0));
        assert!(cfg.title_border);
        assert!(cfg.title_bbox);
        assert!(cfg.abc_border);
        assert!(cfg.abc_bbox);

        // Colorbar fine styling
        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "top",
            Some("Viridis".to_string()),
            0.0,
            10.0,
            Some("Flux".to_string()),
            None,
            None,
            None,
            Some("both"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("bottom"),
            None,
            None,
            None,
            Some(0.0),    // tick_len_pt
            Some("in"),   // tick_dir
            Some(true),   // minor_ticks
            Some("top"),  // label_loc
            Some("bold"), // label_weight
            Some(0.0),    // label_rotation
            Some(8.0),    // extend_size_pt
            Some(true),   // extend_rect
            None,         // label_size
            None,         // tick_label_size
        )
        .unwrap();
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Colorbar {
                tick_len_pt: Some(v),
                tick_dir: Some(TickDirection::In),
                minor_ticks: true,
                label_loc: Some(Side::Top),
                label_weight: Some(FontWeight::Bold),
                label_rotation: Some(r),
                extend_size_pt: Some(es),
                extend_rect: true,
                ..
            } if (*v - 0.0).abs() < 1e-12 && (*r - 0.0).abs() < 1e-12 && (*es - 8.0).abs() < 1e-12
        ));

        // Legend with HandlerTuple swatches, fancybox, and shadow
        let sw1 = PyDict::new(py);
        sw1.set_item("kind", "patch").unwrap();
        sw1.set_item("color", "#4c72b0").unwrap();
        sw1.set_item("alpha", 0.4).unwrap();
        let sw2 = PyDict::new(py);
        sw2.set_item("kind", "line").unwrap();
        sw2.set_item("color", "#4c72b0").unwrap();
        sw2.set_item("linewidth", 1.8).unwrap();
        let swatches = PyList::new(py, [sw1, sw2]).unwrap();

        let tuple_entry = PyDict::new(py);
        tuple_entry.set_item("label", "CI + Mean").unwrap();
        tuple_entry.set_item("kind", "tuple").unwrap();
        tuple_entry.set_item("swatches", swatches).unwrap();
        let entries = PyList::new(py, [tuple_entry]).unwrap();

        h.add_legend(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "ur",
            Some("Legend".to_string()),
            None,
            Some(true),
            None,
            None,
            Some(entries.as_any()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(true), // fancybox
            Some(true), // shadow
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        match h.spec.guides.last().unwrap() {
            GuideSpec::Legend {
                entries,
                fancybox: Some(true),
                shadow: true,
                ..
            } => {
                assert_eq!(entries.len(), 1);
                assert_eq!(entries[0].label, "CI + Mean");
                match &entries[0].kind {
                    LegendSwatchKind::Tuple(subs) => assert_eq!(subs.len(), 2),
                    other => panic!("expected Tuple swatch, got {other:?}"),
                }
            }
            other => panic!("unexpected guide: {other:?}"),
        }

        // Render across SVG, PDF, Typst, and WGPU PNG to verify end-to-end zero-panic output
        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg") && svg.contains("rx=\"3.50\""));
        let pdf = h.to_pdf(py, true).unwrap();
        assert!(pdf.as_bytes().starts_with(b"%PDF-"));
        let typ = h.to_typst(py, true, false).unwrap();
        assert!(typ.contains("CI + Mean"));
        let png = h.to_png(py, None).unwrap();
        assert!(png.as_bytes().starts_with(b"\x89PNG"));
    });
}

#[test]
fn parse_geo_projection_supports_all_12_new_variants_and_innerborders() {
    use crate::parse::{GeoProjectionExtra, parse_geo_projection_with_extra};
    use plotato_core::GeoProjection;

    assert_eq!(
        parse_geo_projection_with_extra(
            "rotpole",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                pole_lon: Some(15.0),
                pole_lat: Some(42.0),
                central_rotated_lon: Some(5.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::RotatedPole {
            pole_lon: 15.0,
            pole_lat: 42.0,
            central_rotated_lon: 5.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "utm",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                zone: Some(33),
                southern: Some(true),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::UTM {
            zone: 33,
            southern: true,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "nsper",
            Some(-75.0),
            Some(40.0),
            None,
            Some(2_000_000.0),
            GeoProjectionExtra::default(),
        )
        .unwrap(),
        GeoProjection::NearsidePerspective {
            center_lon: -75.0,
            center_lat: 40.0,
            satellite_height: 2_000_000.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "cea",
            Some(10.0),
            None,
            None,
            None,
            GeoProjectionExtra {
                std_parallel: Some(30.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::CylindricalEqualArea {
            center_lon: 10.0,
            std_parallel: 30.0,
        }
    );
    assert_eq!(
        parse_geo_projection_with_extra(
            "behrmann",
            None,
            None,
            None,
            None,
            GeoProjectionExtra::default(),
        )
        .unwrap(),
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 30.0,
        }
    );
    assert_eq!(
        parse_geo_projection_with_extra(
            "peters",
            None,
            None,
            None,
            None,
            GeoProjectionExtra::default(),
        )
        .unwrap(),
        GeoProjection::CylindricalEqualArea {
            center_lon: 0.0,
            std_parallel: 45.0,
        }
    );

    // Validation errors
    assert!(
        parse_geo_projection_with_extra(
            "utm",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                zone: Some(61),
                ..Default::default()
            },
        )
        .is_err()
    );
    assert!(
        parse_geo_projection_with_extra(
            "cea",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                std_parallel: Some(90.0),
                ..Default::default()
            },
        )
        .is_err()
    );

    // Every built-in projection name parses cleanly
    for name in plotato_geo::GeoProjection::builtin_names() {
        assert!(
            parse_geo_projection_with_extra(
                name,
                None,
                None,
                None,
                None,
                GeoProjectionExtra::default(),
            )
            .is_ok(),
            "failed to parse built-in projection {name}"
        );
    }
}

#[test]
fn pyo3_multi_twin_spine_offsets_and_title_above() {
    use plotato_core::{Side, TwinKind};
    use pyo3::types::PyList;

    Python::attach(|py| {
        let mut h = FigureHandle::subplots(
            1, 1, None, None, None, None, None, None, false, false, None, 100.0, None, None, None,
            None, None, None,
        )
        .unwrap();

        // Default create_twin_x is idempotent; allow_multiple=Some(true) appends into extra_twins
        let t1 = h.create_twin_x(0, None).unwrap();
        let t1_again = h.create_twin_x(0, None).unwrap();
        assert_eq!(t1, t1_again);
        let t2 = h.create_twin_x(0, Some(true)).unwrap();
        let t3 = h.create_twin_x(0, Some(true)).unwrap();
        assert_ne!(t1, t2);
        assert_ne!(t2, t3);
        assert_eq!(h.spec.axes[0].extra_twins.len(), 2);
        assert_eq!(
            h.spec.axes[0].extra_twins[0].twin_kind,
            Some(TwinKind::TwinX)
        );

        // Same for create_twin_y
        let ty1 = h.create_twin_y(0, None).unwrap();
        assert_eq!(ty1, h.create_twin_y(0, Some(false)).unwrap());
        let ty2 = h.create_twin_y(0, Some(true)).unwrap();
        assert_ne!(ty1, ty2);
        assert_eq!(h.spec.axes[0].extra_twins.len(), 3);
        assert_eq!(
            h.spec.axes[0].extra_twins[2].twin_kind,
            Some(TwinKind::TwinY)
        );

        // Plot data & offset spines on extra twins
        let x = PyList::new(py, [0.0_f64, 1.0, 2.0]).unwrap().into_any();
        let y1 = PyList::new(py, [0.0_f64, 5.0, 10.0]).unwrap().into_any();
        let y2 = PyList::new(py, [0.0_f64, 100.0, 200.0]).unwrap().into_any();
        h.add_line(
            t1,
            &x,
            &y1,
            None,
            Some("green"),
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
        h.add_line(
            t2,
            &x,
            &y2,
            None,
            Some("red"),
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
        h.set_spine_offset(t2, "left", Some(-0.2), None).unwrap();
        h.set_spine_offset(t3, "right", Some(1.2), None).unwrap();
        h.set_spine_offset(0, "bottom", None, Some(10.0)).unwrap();

        assert_eq!(h.spec.axes_ref(t2).unwrap().config.spine_offsets.len(), 1);
        assert_eq!(
            h.spec.axes_ref(t2).unwrap().config.spine_offsets[0].side,
            Side::Left
        );
        assert_eq!(
            h.spec.axes_ref(t2).unwrap().config.spine_offsets[0].axes_frac,
            Some(-0.2)
        );
        assert_eq!(
            h.spec.axes[0].config.spine_offsets[0].outward_pt,
            Some(10.0)
        );

        // title_above via format_axes
        h.format_axes(
            0,
            Some("Deflected".to_string()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(false), // title_above
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert!(!h.spec.axes[0].config.title_above);

        // Render SVG & PNG cleanly
        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
    });
}

#[test]
fn ternary_and_card_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 2));
        h.set_axes_projection_ternary(
            0,
            100.0,
            5,
            true,
            true,
            None,
            0.32,
            None,
            Some("Clay".to_string()),
            Some("Silt".to_string()),
            Some("Sand".to_string()),
            None,
        )
        .unwrap();

        let t_obj = PyList::new(py, [100.0_f64, 0.0, 0.0]).unwrap().into_any();
        let l_obj = PyList::new(py, [0.0_f64, 100.0, 0.0]).unwrap().into_any();
        let r_obj = PyList::new(py, [0.0_f64, 0.0, 100.0]).unwrap().into_any();
        let (x_py, y_py) =
            FigureHandle::barycentric_to_cartesian(py, &t_obj, &l_obj, &r_obj, Some(100.0))
                .unwrap();
        let (rt, rl, rr) =
            FigureHandle::cartesian_to_barycentric(py, x_py.bind(py), y_py.bind(py), 100.0)
                .unwrap();
        let rt_vec: Vec<f64> = rt
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        let rl_vec: Vec<f64> = rl
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        let rr_vec: Vec<f64> = rr
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((rt_vec[0] - 100.0).abs() < 1e-12);
        assert!((rl_vec[1] - 100.0).abs() < 1e-12);
        assert!((rr_vec[2] - 100.0).abs() < 1e-12);

        h.add_card(
            1,
            0.1,
            0.2,
            0.8,
            0.5,
            Some("PyO3 Card".to_string()),
            Some("Native rounded card rendered in Rust.".to_string()),
            Some("v0.3".to_string()),
            Some("footer".to_string()),
            0.04,
            None,
            None,
            Some("#2b5b84"),
            true,
            true,
            true,
            0.96,
            10.5,
            8.5,
        )
        .unwrap();
        h.add_rounded_rect(
            1,
            0.05,
            0.05,
            0.2,
            0.1,
            0.02,
            Some("#e8a355"),
            None,
            None,
            0.9,
            8,
        )
        .unwrap();
        h.add_curved_arrow(
            1,
            [0.25, 0.1],
            [0.4, 0.2],
            0.2,
            Some("#2b5b84"),
            None,
            0.0,
            0.0,
            0.9,
            16,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("Clay"));
        assert!(svg.contains("PyO3 Card"));
    });
}

#[test]
fn flow_and_vector_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let vals = PyList::new(py, [60.0_f64, 30.0, 10.0]).unwrap().into_any();
        let rects = squarify_treemap(&vals, 0.0, 0.0, 1.0, 1.0).unwrap();
        assert_eq!(rects.len(), 3);
        let total_area: f64 = rects.iter().map(|r| r.3 * r.4).sum();
        assert!((total_area - 1.0).abs() < 1e-12);

        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 3));
        h.add_treemap(
            0,
            vec!["A".into(), "B".into(), "C".into()],
            &vals,
            0.015,
            0.9,
            Some("#ffffff"),
            1.2,
            8.0,
            true,
            None,
        )
        .unwrap();

        let flow_vals = PyList::new(py, [5.0_f64, 3.0]).unwrap().into_any();
        h.add_sankey(
            1,
            vec!["Src".into(), "Src".into()],
            vec!["Dst1".into(), "Dst2".into()],
            &flow_vals,
            0.035,
            0.04,
            0.06,
            "center",
            0.72,
            0.5,
            24,
            true,
            true,
            true,
            8.0,
        )
        .unwrap();

        let n = 6usize;
        let xg_vec: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64) / 5.0).collect();
        let u_rows: Vec<Vec<f64>> = xg_vec.iter().map(|&y| vec![-y; n]).collect();
        let v_rows: Vec<Vec<f64>> = (0..n).map(|_| xg_vec.clone()).collect();
        let xg_py = PyList::new(py, &xg_vec).unwrap().into_any();
        let yg_py = PyList::new(py, &xg_vec).unwrap().into_any();
        let u_py = PyList::new(py, &u_rows).unwrap().into_any();
        let v_py = PyList::new(py, &v_rows).unwrap().into_any();

        h.add_curved_quiver(
            2,
            &xg_py,
            &yg_py,
            &u_py,
            &v_py,
            1.0,
            Some((4, 4)),
            1.0,
            false,
            12,
            "rk4",
            true,
            6.5,
            1.6,
            1.0,
            None,
            Some("Viridis".to_string()),
            None,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Src"));
    });
}

#[test]
fn parse_rejects_cyclic_color_norm_and_legend_entry() {
    use crate::parse::{parse_color_norm, parse_legend_entries};
    use plotato_style::ColorCycle;
    use pyo3::types::PyDict;

    Python::initialize();
    Python::attach(|py| {
        // Cyclic discrete color_norm dict
        let norm_dict = PyDict::new(py);
        norm_dict.set_item("kind", "discrete").unwrap();
        norm_dict
            .set_item("boundaries", vec![0.0_f64, 1.0])
            .unwrap();
        norm_dict.set_item("inner", &norm_dict).unwrap();
        let err = parse_color_norm(norm_dict.as_any()).unwrap_err();
        assert!(
            err.to_string().contains("maximum depth"),
            "unexpected error: {err}"
        );

        // Cyclic tuple legend entry dict
        let entry_dict = PyDict::new(py);
        entry_dict.set_item("label", "Cycle").unwrap();
        entry_dict.set_item("kind", "tuple").unwrap();
        let swatches = PyList::new(py, [&entry_dict]).unwrap();
        entry_dict.set_item("swatches", swatches).unwrap();
        let entries = PyList::new(py, [&entry_dict]).unwrap();
        let cycle = ColorCycle::by_name("default").unwrap();
        let err = parse_legend_entries(entries.as_any(), &cycle, 1.5).unwrap_err();
        assert!(
            err.to_string().contains("maximum depth"),
            "unexpected error: {err}"
        );
    });
}

#[test]
fn categorical_beeswarm_and_grouped_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let vals = PyList::new(py, [1.0_f64, 1.0, 1.0, 1.0, 5.0])
            .unwrap()
            .into_any();
        let offs_py = compute_beeswarm_offsets(py, &vals, 0.8, 0.04).unwrap();
        let offs: Vec<f64> = offs_py
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(offs.len(), 5);
        assert!(offs.iter().all(|o| o.abs() <= 0.4 + 1e-12));
        assert_eq!(offs[4], 0.0);

        let (dodged, w) = compute_dodged_offsets(2, 0.8);
        assert_eq!(dodged.len(), 2);
        assert!((dodged[0] + 0.2).abs() < 1e-12);
        assert!((dodged[1] - 0.2).abs() < 1e-12);
        assert!((w - 0.36).abs() < 1e-12);

        let pos = compute_dodged_positions(3, 2, 0.8);
        assert_eq!(pos.len(), 2);
        assert_eq!(pos[0].len(), 3);

        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 3));
        let g0 = PyList::new(py, [1.0_f64, 1.05, 1.1, 1.4]).unwrap();
        let g1 = PyList::new(py, [2.0_f64, 2.04, 2.1, 2.5]).unwrap();
        let swarm_groups = PyList::new(py, [&g0, &g1]).unwrap().into_any();
        h.add_beeswarm(
            0,
            &swarm_groups,
            Some(vec!["Ctrl".to_string(), "Drug".to_string()]),
            None,
            0.72,
            22.0,
            0.85,
            false,
            0,
            None,
            None,
            0.0,
            None,
        )
        .unwrap();

        let h0 = PyList::new(py, [&g0, &g1]).unwrap();
        let h1 = PyList::new(py, [&g1, &g0]).unwrap();
        let hue_groups = PyList::new(py, [&h0, &h1]).unwrap().into_any();
        h.add_grouped_boxplot(
            1,
            vec!["Cat A".to_string(), "Cat B".to_string()],
            vec!["Hue 1".to_string(), "Hue 2".to_string()],
            &hue_groups,
            0.78,
            false,
            true,
            false,
            0.8,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        h.add_grouped_violin(
            2,
            vec!["Cat A".to_string(), "Cat B".to_string()],
            vec!["Hue 1".to_string(), "Hue 2".to_string()],
            &hue_groups,
            0.80,
            true,
            true,
            true,
            0.75,
            None,
            None,
            None,
            None,
            None,
            false,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("Ctrl"));
        assert!(svg.contains("Cat A"));
    });
}

#[test]
fn pyo3_stat_publication_plots_roundtrip() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(2, 2));
        h.spec.grid.share_x = ShareMode::None;
        h.spec.grid.share_y = ShareMode::None;
        let fc = PyList::new(py, [-2.5_f64, -1.4, 0.1, 1.8, 3.0])
            .unwrap()
            .into_any();
        let pv = PyList::new(py, [1e-6_f64, 0.01, 0.5, 0.005, 1e-8])
            .unwrap()
            .into_any();
        h.add_volcano(
            0,
            &fc,
            &pv,
            Some(vec![
                "TP53".into(),
                "BRCA1".into(),
                "ACTB".into(),
                "EGFR".into(),
                "HER2".into(),
            ]),
            1.0,
            0.05,
            3,
            None,
            None,
            None,
            22.0,
            14.0,
            0.88,
            0.50,
            true,
            7.5,
            "Up",
            "Down",
            "NS",
        )
        .unwrap();

        let ests = PyList::new(py, [1.42_f64, 1.18, 1.65]).unwrap().into_any();
        let lows = PyList::new(py, [1.10_f64, 0.92, 1.20]).unwrap().into_any();
        let highs = PyList::new(py, [1.74_f64, 1.51, 2.25]).unwrap().into_any();
        let wts = PyList::new(py, [12.0_f64, 28.0, 8.0]).unwrap().into_any();
        h.add_forest(
            1,
            vec!["Alpha".into(), "Beta".into(), "Gamma".into()],
            &ests,
            &lows,
            &highs,
            Some(&wts),
            None,
            1.0,
            true,
            true,
            2,
            true,
            "Overall",
            None,
            None,
            None,
            24.0,
            120.0,
            1.3,
            3.0,
            8.0,
            None,
        )
        .unwrap();

        let samples = PyList::new(py, [-1.9_f64, -1.2, -0.7, -0.2, 0.1, 0.5, 0.9, 1.4, 2.0])
            .unwrap()
            .into_any();
        h.add_qqplot(
            2, &samples, true, true, 0.95, None, None, None, 20.0, 1.4, 0.82, 0.18,
        )
        .unwrap();

        let m1 = PyList::new(py, [10.0_f64, 12.2, 14.5, 16.8, 19.0, 21.4])
            .unwrap()
            .into_any();
        let m2 = PyList::new(py, [9.7_f64, 11.9, 14.2, 16.2, 18.6, 20.9])
            .unwrap()
            .into_any();
        h.add_bland_altman(
            3, &m1, &m2, 1.96, true, true, 2, None, None, None, None, 24.0, 0.80, 0.10, 7.8,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("HER2"));
        assert!(svg.contains("Alpha"));
        assert!(svg.contains("Theoretical Quantiles"));
        assert!(svg.contains("Mean:"));
    });
}

#[test]
fn circular_chord_parallel_and_radar_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 3));

        // 0: Chord
        let r0 = PyList::new(py, [0.0_f64, 5.0, 2.0]).unwrap();
        let r1 = PyList::new(py, [3.0_f64, 0.0, 4.0]).unwrap();
        let r2 = PyList::new(py, [1.0_f64, 6.0, 0.0]).unwrap();
        let cmat = PyList::new(py, [&r0, &r1, &r2]).unwrap().into_any();
        h.add_chord(
            0,
            &cmat,
            Some(vec!["North".into(), "East".into(), "West".into()]),
            None,
            1.5,
            0.52,
            1.0,
            0.92,
            8.2,
            true,
            false,
            90.0,
        )
        .unwrap();

        // 1: Parallel coordinates
        let p0 = PyList::new(py, [5.1_f64, 3.5, 1.4, 0.2]).unwrap();
        let p1 = PyList::new(py, [7.0_f64, 3.2, 4.7, 1.4]).unwrap();
        let p2 = PyList::new(py, [6.3_f64, 3.3, 6.0, 2.5]).unwrap();
        let pmat = PyList::new(py, [&p0, &p1, &p2]).unwrap().into_any();
        h.add_parallel_coords(
            1,
            vec!["SL".into(), "SW".into(), "PL".into(), "PW".into()],
            &pmat,
            Some(vec![0, 1, 2]),
            Some(vec![
                "Setosa".into(),
                "Versicolor".into(),
                "Virginica".into(),
            ]),
            true,
            true,
            12,
            1.25,
            0.65,
            true,
            None,
        )
        .unwrap();

        // 2: Radar
        let s0 = PyList::new(py, [0.9_f64, 0.7, 0.85, 0.65, 0.8]).unwrap();
        let s1 = PyList::new(py, [0.6_f64, 0.95, 0.7, 0.9, 0.72]).unwrap();
        let smat = PyList::new(py, [&s0, &s1]).unwrap().into_any();
        h.add_radar(
            2,
            vec![
                "Acc".into(),
                "Speed".into(),
                "Mem".into(),
                "Robust".into(),
                "Scale".into(),
            ],
            &smat,
            Some(vec!["Model A".into(), "Model B".into()]),
            4,
            false,
            Some((0.0, 1.0)),
            true,
            0.24,
            1.8,
            "o",
            3.8,
            90.0,
            true,
            true,
            8.2,
            None,
            None,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("North"));
        assert!(svg.contains("SL"));
        assert!(svg.contains("Speed"));
    });
}

#[test]
fn pyo3_wave5_spine_bounds_inbounds_and_font_registry() {
    Python::initialize();
    Python::attach(|_py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 1));
        h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some((1.0, 3.0)),
            Some((0.2, 0.8)),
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
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let cfg = &h.spec.axes[0].config;
        assert_eq!(cfg.xlim, None);
        assert_eq!(cfg.ylim, None);
        assert_eq!(cfg.x_bounds, Some((1.0, 3.0)));
        assert_eq!(cfg.y_bounds, Some((0.2, 0.8)));
        assert!(cfg.inbounds);

        // Non-finite x_spine_bounds rejected
        let err = h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some((f64::NAN, 1.0)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert!(err.is_err());

        // Font registry wrappers
        clear_registered_fonts();
        assert!(registered_font_paths().is_empty());
        assert!(register_font_file("/nonexistent/path/to/missing.ttf").is_err());
        assert!(register_font_dir("/nonexistent/path/to/missing_dir").is_err());
    });
}

#[test]
fn pyo3_dynamical_systems_fixed_points_bifurcation_trajectory() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(
            plotato_core::FigureSpec::subplots(1, 3)
                .with_size_in(11.0, 3.8)
                .with_dpi(110.0),
        );

        // 0: Fixed points (mix of str, bool, int codes)
        let fx = PyList::new(py, [-1.0_f64, 0.0, 1.0, 2.0]).unwrap();
        let fy = PyList::new(py, [0.0_f64, 0.0, 0.0, 0.5]).unwrap();
        let stab_items: Vec<Py<PyAny>> = vec![
            true.into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            false
                .into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            "saddle".into_pyobject(py).unwrap().into_any().unbind(),
            2_i32.into_pyobject(py).unwrap().into_any().unbind(),
        ];
        let stab_list = PyList::new(py, stab_items).unwrap();
        h.add_fixed_points(
            0,
            fx.as_any(),
            fy.as_any(),
            stab_list.as_any(),
            Some(vec![
                Some("Sink".into()),
                Some("Source".into()),
                Some("Saddle".into()),
                Some("Fold".into()),
            ]),
            None,
            None,
            48.0,
            1.6,
            8.5,
            true,
            "Stable",
            "Unstable",
            "Saddle / half-stable",
            "Bifurcation",
            None,
        )
        .unwrap();
        assert_eq!(h.spec.axes[0].series.len(), 5);
        assert_eq!(h.spec.axes[0].annotations.len(), 4);

        // 1: Bifurcation branch
        let bx = PyList::new(py, [-2.0_f64, -1.0, 0.0, 1.0, 2.0]).unwrap();
        let by = PyList::new(py, [0.0_f64, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let bstab = PyList::new(py, [true, true, false, false, false]).unwrap();
        h.add_bifurcation(
            1,
            bx.as_any(),
            by.as_any(),
            bstab.as_any(),
            Some("#1e293b"),
            None,
            2.0,
            "--",
            true,
            None,
            48.0,
            Some("Stable".into()),
            Some("Unstable".into()),
            1.0,
            None,
        )
        .unwrap();
        // 2 line runs + 1 bifurcation marker scatter
        assert_eq!(h.spec.axes[1].series.len(), 3);

        // 2: Trajectory with arrows & endpoints
        let tx = PyList::new(py, [0.0_f64, 0.5, 1.0, 1.5, 2.0]).unwrap();
        let ty = PyList::new(py, [0.0_f64, 0.8, 1.0, 0.6, 0.1]).unwrap();
        let pos = PyList::new(py, [0.25_f64, 0.75]).unwrap();
        h.add_trajectory(
            2,
            tx.as_any(),
            ty.as_any(),
            Some("#2b5b84"),
            1.6,
            "-",
            0.9,
            3,
            Some(pos.as_any()),
            7.0,
            true,
            true,
            Some("Orbit".into()),
            None,
        )
        .unwrap();
        assert_eq!(h.spec.axes[2].patches.len(), 2);
        assert_eq!(h.spec.axes[2].series.len(), 3);

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Sink"));
        assert!(svg.contains("Saddle"));
        assert!(svg.contains("Fold"));

        let pdf = h.to_pdf(py, true).unwrap();
        assert!(pdf.as_bytes().starts_with(b"%PDF-"));
    });
}

#[test]
fn pyo3_geo_wave7_basemaps_choropleths_carto_and_helpers() {
    // 1. Module-level Geo utility helpers
    assert_eq!(
        available_basemaps(),
        vec![
            "physical",
            "dark",
            "minimal",
            "voyager",
            "ocean",
            "blueprint"
        ]
    );
    assert!((haversine_km(0.0, 0.0, 0.0, 0.0)).abs() < 1e-12);
    let lon_nyc_km = haversine_km(-0.1276, 51.5072, -74.0060, 40.7128);
    assert!(
        (5540.0..=5600.0).contains(&lon_nyc_km),
        "expected ~5570 km London->NYC, got {lon_nyc_km}"
    );
    let countries = builtin_countries();
    assert!(
        countries.len() >= 177,
        "expected >= 177 bundled countries, got {}",
        countries.len()
    );
    assert!(
        countries
            .iter()
            .any(|(a3, a2, _)| a3 == "USA" && a2 == "US")
    );
    assert!(
        countries
            .iter()
            .any(|(a3, a2, _)| a3 == "FRA" && a2 == "FR")
    );
    assert!(
        countries
            .iter()
            .any(|(a3, a2, _)| a3 == "NOR" && a2 == "NO")
    );

    // 2. BasemapPreset parsing via set_basemap and configure_geo(..., basemap=...)
    let mut h = FigureHandle::from_spec(
        plotato_core::FigureSpec::subplots(2, 2)
            .with_size_in(11.0, 6.5)
            .with_dpi(100.0),
    );
    for id in 0..3 {
        h.set_axes_projection_geo(
            id, "robinson", None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            None, None, None, None,
        )
        .unwrap();
    }
    h.set_axes_projection_globe(3, None, None, None, None, None, None, None, None, None)
        .unwrap();

    for alias in [
        "physical",
        "atlas",
        "dark",
        "dark_matter",
        "minimal",
        "positron",
        "voyager",
        "editorial",
        "ocean",
        "marine",
        "blueprint",
        "cyanotype",
    ] {
        h.set_basemap(0, alias).unwrap();
    }
    assert!(h.set_basemap(0, "not_a_real_basemap").is_err());

    h.set_basemap(0, "voyager").unwrap();
    let voyager_style = plotato_core::BasemapPreset::Voyager.style();
    assert_eq!(
        h.spec.axes[0].config.facecolor,
        Some(voyager_style.ocean_color)
    );
    match &h.spec.axes[0].projection {
        AxesProjection::Geo {
            land_color,
            ocean_color,
            show_coastlines,
            show_borders,
            show_lakes,
            show_rivers,
            ..
        } => {
            assert_eq!(*land_color, Some(voyager_style.land_color));
            assert_eq!(*ocean_color, Some(voyager_style.ocean_color));
            assert!(*show_coastlines);
            assert!(*show_borders);
            assert!(*show_lakes);
            assert!(*show_rivers);
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }

    // Globe3D basemap support
    h.set_basemap(3, "blueprint").unwrap();
    let bp_style = plotato_core::BasemapPreset::Blueprint.style();
    match &h.spec.axes[3].projection {
        AxesProjection::Globe3D {
            land_color,
            ocean_color,
            show_borders,
            show_rivers,
            ..
        } => {
            assert_eq!(*land_color, bp_style.land_color);
            assert_eq!(*ocean_color, bp_style.ocean_color);
            assert!(*show_borders);
            assert!(*show_rivers);
        }
        other => panic!("expected Globe3D projection, got {other:?}"),
    }

    // configure_geo with basemap + explicit override precedence
    h.configure_geo(
        1,
        None,
        None,
        None,
        Some("#010203"),
        None,
        Some(false),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some("dark"),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let dark_style = plotato_core::BasemapPreset::Dark.style();
    match &h.spec.axes[1].projection {
        AxesProjection::Geo {
            land_color,
            ocean_color,
            show_borders,
            show_coastlines,
            ..
        } => {
            assert_eq!(*land_color, Some(dark_style.land_color));
            assert_eq!(ocean_color.unwrap().to_hex(), "#010203");
            assert!(!*show_borders);
            assert!(*show_coastlines);
        }
        other => panic!("expected Geo projection, got {other:?}"),
    }
    assert!(
        h.configure_geo(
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
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some("unknown_preset"),
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // 3. Country choropleth
    let (vmin, vmax) = h
        .add_country_choropleth(
            0,
            vec![
                "USA".into(),
                "FR".into(),
                "UK".into(),
                "Holland".into(),
                "NOR".into(),
            ],
            vec![10.0, 25.0, 40.0, 30.0, 50.0],
            Some("YlGnBu"),
            None,
            None,
            Some("#ffffff"),
            Some(0.4),
            Some(0.92),
            Some("#e0dcd4"),
            Some(0.85),
            Some(2),
        )
        .unwrap();
    assert_eq!((vmin, vmax), (10.0, 50.0));
    assert!(h.spec.axes[0].patches.len() >= 177);
    // Validation errors
    assert!(
        h.add_country_choropleth(
            0,
            vec!["USA".into()],
            vec![1.0, 2.0],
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
        .is_err()
    );
    assert!(
        h.add_country_choropleth(
            0,
            vec!["USA".into()],
            vec![1.0],
            Some("NoSuchColormap"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
    assert!(
        h.add_country_choropleth(
            0,
            vec!["USA".into()],
            vec![1.0],
            None,
            None,
            None,
            None,
            Some(-1.0),
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // 4. GeoJSON choropleth
    let geojson = r#"{
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"temp": 12.5},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-10, 40], [0, 40], [0, 50], [-10, 50], [-10, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"temp": 27.5},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[0, 40], [10, 40], [10, 50], [0, 50], [0, 40]]]
                    }
                },
                {
                    "type": "Feature",
                    "properties": {"temp": null},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[10, 40], [20, 40], [20, 50], [10, 50], [10, 40]]]
                    }
                }
            ]
        }"#;
    let (gmin, gmax) = h
        .add_geojson_choropleth(
            1,
            geojson,
            "temp",
            Some("Plasma"),
            None,
            None,
            Some("#222222"),
            Some(0.6),
            Some(0.9),
            Some("#333842"),
            Some(1.0),
            Some(3),
        )
        .unwrap();
    assert_eq!((gmin, gmax), (12.5, 27.5));
    assert_eq!(h.spec.axes[1].patches.len(), 3);
    assert!(
        h.add_geojson_choropleth(
            1,
            "{bad json",
            "temp",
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
        .is_err()
    );

    // 5. Great-circle route (trans-Pacific antimeridian crossing)
    let dist = h
        .add_great_circle(
            2,
            139.69,
            35.69,
            -122.42,
            37.77,
            Some("#e11d48"),
            Some(2.0),
            Some("--"),
            Some(0.95),
            Some(96),
            Some(2),
            Some(8.0),
            Some(true),
            Some(32.0),
            Some("TYO -> SFO".into()),
            Some(10),
        )
        .unwrap();
    assert!((dist - haversine_km(139.69, 35.69, -122.42, 37.77)).abs() < 1e-9);
    assert!(dist > 8000.0 && dist < 8500.0);
    // Split across antimeridian => >= 2 line segments + 1 endpoint scatter, plus 2 arrowheads
    assert!(h.spec.axes[2].series.len() >= 3);
    assert_eq!(h.spec.axes[2].patches.len(), 2);
    assert!(
        h.add_great_circle(
            2, 0.0, 95.0, 10.0, 10.0, None, None, None, None, None, None, None, None, None, None,
            None,
        )
        .is_err()
    );

    // 6. Tissot indicatrices
    let patches_before = h.spec.axes[2].patches.len();
    let emitted = h
        .add_tissot(
            2,
            vec![-120.0, 0.0, 120.0],
            vec![-30.0, 0.0, 45.0],
            600.0,
            Some("#f59e0b"),
            Some("#78350f"),
            Some(0.8),
            Some(0.4),
            Some(48),
            Some(4),
        )
        .unwrap();
    assert_eq!(emitted, 3);
    assert_eq!(h.spec.axes[2].patches.len(), patches_before + 3);
    assert!(
        h.add_tissot(
            2,
            vec![0.0, 10.0],
            vec![0.0],
            500.0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );
    assert!(
        h.add_tissot(
            2,
            vec![0.0],
            vec![0.0],
            -10.0,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .is_err()
    );

    // 7. North arrow
    h.add_north_arrow(
        2,
        Some(0.92),
        Some(0.85),
        Some(0.11),
        Some("N".into()),
        Some("#0f172a"),
        Some("#f8fafc"),
    )
    .unwrap();
    assert_eq!(h.spec.axes[2].insets.len(), 1);
    assert_eq!(h.spec.axes[2].insets[0].axes.patches.len(), 2);
    assert_eq!(h.spec.axes[2].insets[0].axes.annotations.len(), 1);
    assert!(
        h.add_north_arrow(2, None, None, Some(0.0), None, None, None)
            .is_err()
    );

    // 8. Geodesic scalebar (auto km + explicit miles)
    let auto_km = h
        .add_geo_scalebar(
            2,
            Some(0.06),
            Some(0.06),
            None,
            Some("km"),
            Some("#0f172a"),
            Some("#ffffff"),
            Some(4),
        )
        .unwrap();
    assert!(auto_km > 0.0 && auto_km.is_finite());
    assert_eq!(h.spec.axes[2].insets.len(), 2);

    let explicit_mi = h
        .add_geo_scalebar(0, None, None, Some(500.0), Some("mi"), None, None, Some(2))
        .unwrap();
    assert!((explicit_mi - 500.0).abs() < 1e-12);
    assert!(
        h.spec.axes[0].insets[0]
            .axes
            .annotations
            .iter()
            .any(|a| a.text.contains("500 mi"))
    );
    assert!(
        h.add_geo_scalebar(0, None, None, None, Some("furlongs"), None, None, None)
            .is_err()
    );
    assert!(
        h.add_geo_scalebar(0, None, None, Some(-50.0), None, None, None, None)
            .is_err()
    );

    // 9. End-to-end SVG + PDF export verification
    Python::initialize();
    Python::attach(|py| {
        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("500 mi"));
        let pdf = h.to_pdf(py, true).unwrap();
        assert!(pdf.as_bytes().starts_with(b"%PDF-"));
    });
}

#[test]
fn parse_logicle_scale_and_new_geo_projections() {
    use crate::parse::{GeoProjectionExtra, parse_geo_projection_with_extra, parse_scale_kind};
    use plotato_core::GeoProjection;

    Python::initialize();
    Python::attach(|py| {
        // 1. Logicle / biexponential scale parsing
        let s1 = "logicle".into_pyobject(py).unwrap().into_any();
        assert_eq!(parse_scale_kind(&s1).unwrap(), ScaleKind::logicle_default());
        let s2 = "biexponential".into_pyobject(py).unwrap().into_any();
        assert_eq!(parse_scale_kind(&s2).unwrap(), ScaleKind::logicle_default());

        let d = PyDict::new(py);
        d.set_item("kind", "logicle").unwrap();
        d.set_item("t", 100_000.0).unwrap();
        d.set_item("w", 0.6).unwrap();
        d.set_item("m", 5.0).unwrap();
        d.set_item("a", 0.2).unwrap();
        assert_eq!(
            parse_scale_kind(d.as_any()).unwrap(),
            ScaleKind::Logicle {
                t: 100_000.0,
                w: 0.6,
                m: 5.0,
                a: 0.2,
            }
        );

        let tup = ("biexponential", 50_000.0, 0.4, 4.0, 0.0)
            .into_pyobject(py)
            .unwrap()
            .into_any();
        assert_eq!(
            parse_scale_kind(&tup).unwrap(),
            ScaleKind::Logicle {
                t: 50_000.0,
                w: 0.4,
                m: 4.0,
                a: 0.0,
            }
        );

        // Invalid logicle parameter rejection
        let bad = PyDict::new(py);
        bad.set_item("kind", "logicle").unwrap();
        bad.set_item("t", -10.0).unwrap();
        assert!(parse_scale_kind(bad.as_any()).is_err());
    });

    // 2. All 15 new geo projections & presets with optional parameters
    let avail = available_geo_projections();
    for expected in [
        "healpix",
        "spilhaus",
        "oblique_mercator",
        "natural_earth",
        "natural_earth2",
        "wagner4",
        "wagner7",
        "bonne",
        "two_point_equidistant",
        "gall_peters",
        "behrmann",
        "lambert_cylindrical",
        "hobo_dyer",
        "europp",
        "osgb",
    ] {
        assert!(
            avail.contains(&expected.to_string()),
            "missing '{expected}' in available_geo_projections()"
        );
    }

    assert_eq!(
        parse_geo_projection_with_extra(
            "omerc",
            Some(12.0),
            Some(46.0),
            None,
            None,
            GeoProjectionExtra {
                azimuth_deg: Some(30.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::ObliqueMercator {
            center_lon: 12.0,
            center_lat: 46.0,
            azimuth_deg: 30.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "bonne",
            Some(10.0),
            None,
            None,
            None,
            GeoProjectionExtra {
                std_parallel: Some(50.0),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::Bonne {
            center_lon: 10.0,
            std_parallel: 50.0,
        }
    );

    assert_eq!(
        parse_geo_projection_with_extra(
            "tpeqd",
            None,
            None,
            None,
            None,
            GeoProjectionExtra {
                lon1: Some(-74.0),
                lat1: Some(40.7),
                lon2: Some(139.7),
                lat2: Some(35.7),
                ..Default::default()
            },
        )
        .unwrap(),
        GeoProjection::TwoPointEquidistant {
            lon1: -74.0,
            lat1: 40.7,
            lon2: 139.7,
            lat2: 35.7,
        }
    );

    for alias in [
        "healpix",
        "spilhaus",
        "oblique_mercator",
        "omerc",
        "natural_earth",
        "ne1",
        "natural_earth2",
        "ne2",
        "wagner4",
        "wagner7",
        "bonne",
        "tpeqd",
        "gall_peters",
        "behrmann",
        "lambert_cylindrical",
        "hobo_dyer",
        "europp",
        "osgb",
    ] {
        assert!(
            parse_geo_projection_with_extra(
                alias,
                None,
                None,
                None,
                None,
                GeoProjectionExtra::default(),
            )
            .is_ok(),
            "failed to parse geo projection alias '{alias}'"
        );
    }
}

#[test]
fn pyo3_fortran_transpose_extract_2d_f64_preserves_row_major_order() {
    Python::initialize();
    Python::attach(|py| {
        let np = py.import("numpy").expect("numpy available");
        for dtype in ["float64", "float32", "int64", "int32"] {
            // C-order [[1, 2, 3], [4, 5, 6]] transposed -> F-order [[1, 4], [2, 5], [3, 6]]
            let base = np
                .call_method1("array", (vec![vec![1, 2, 3], vec![4, 5, 6]], dtype))
                .unwrap();
            let transposed = base.getattr("T").unwrap();
            let (data, nrows, ncols) =
                crate::numpy_extract::extract_2d_f64(&transposed).expect("extract .T");
            assert_eq!((nrows, ncols), (3, 2), "dtype={dtype}");
            assert_eq!(
                data,
                vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
                "F-contiguous .T array scrambled for dtype={dtype}"
            );
        }
    });
}

#[test]
fn pyo3_colorbar_update_theme_minor_tick_and_embed_html_options() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 1));
        assert_eq!(h.colorbar_count(), 0);
        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "right",
            Some("Viridis".to_string()),
            0.0,
            10.0,
            Some("Initial".to_string()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(11.0),
            Some(8.5),
        )
        .unwrap();
        assert_eq!(h.colorbar_count(), 1);

        let ticks_list = PyList::new(py, [0.0_f64, 5.0, 10.0]).unwrap();
        h.update_colorbar(
            0,
            Some("Updated".to_string()),
            Some(ticks_list.as_any()),
            Some(vec![
                "low".to_string(),
                "mid".to_string(),
                "high".to_string(),
            ]),
            Some(12.5),
            Some(9.5),
            Some(true),
        )
        .unwrap();
        assert!(
            h.update_colorbar(1, None, None, None, None, None, None)
                .is_err()
        );
        assert!(matches!(
            &h.spec.guides[0],
            plotato_core::GuideSpec::Colorbar {
                label: Some(lbl),
                label_size: Some(ls),
                tick_label_size: Some(ts),
                minor_ticks: true,
                ..
            } if lbl == "Updated" && (*ls - 12.5).abs() < 1e-12 && (*ts - 9.5).abs() < 1e-12
        ));

        let ov_dict = PyDict::new(py);
        ov_dict.set_item("tick_minor_size", 0.0_f64).unwrap();
        let ov = crate::parse::parse_theme_override(ov_dict.as_any()).unwrap();
        assert_eq!(ov.tick_minor_size, Some(0.0));

        let full = h.to_embed_html(py, true, None, false).unwrap();
        let slim = h.to_embed_html(py, false, Some("none"), false).unwrap();
        assert!(full.len() > slim.len() + 40_000);
        assert!(slim.contains("background: transparent;"));
        assert!(!slim.contains("background: #000000;"));
        let custom = h.to_embed_html(py, false, Some("#20242a"), true).unwrap();
        assert!(custom.contains("background: #20242a;"));
        assert!(custom.contains("\"linked_brush\":true"));
        assert!(crate::embed_html_runtime_js().contains("window.__plotatoInitEmbed"));
    });
}

#[test]
fn pyo3_stable_colorbar_id_after_clear_axes_theme_minor_merge_and_axes_inversion() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 2));
        for ax_id in [0usize, 1usize] {
            h.add_colorbar(
                "axes",
                Some(ax_id),
                None,
                None,
                None,
                None,
                "right",
                Some("Viridis".to_string()),
                0.0,
                1.0,
                Some(format!("Bar {ax_id}")),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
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
        }
        let id1 = h.last_colorbar_id().expect("second colorbar id");
        assert!(id1 >= 2);
        let id0 = id1 - 1;

        // Clear axes 0 -> removes colorbar 0, shifting spec.guides indices
        h.clear_axes(0, None, false).unwrap();
        assert_eq!(h.colorbar_count(), 1);

        // Stale id0 must safely no-op (Ok(false)) and NEVER mutate bar 1
        assert!(
            !h.update_colorbar_by_id(
                id0,
                Some("Hijacked".into()),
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
            .unwrap()
        );
        // Surviving id1 still updates bar 1 cleanly
        assert!(
            h.update_colorbar_by_id(
                id1,
                Some("Bar 1 Updated".into()),
                None,
                None,
                Some(13.0),
                Some(9.0),
                Some(true),
                None,
                None,
                None,
                None,
            )
            .unwrap()
        );
        assert!(matches!(
            &h.spec.guides[0],
            plotato_core::GuideSpec::Colorbar {
                id: Some(cid),
                label: Some(lbl),
                label_size: Some(ls),
                tick_label_size: Some(ts),
                ..
            } if *cid == id1 && lbl == "Bar 1 Updated" && (*ls - 13.0).abs() < 1e-12 && (*ts - 9.0).abs() < 1e-12
        ));

        // set_theme_override merge preserves tick_minor_size
        let ov1 = PyDict::new(py);
        ov1.set_item("tick_major_size", 5.0_f64).unwrap();
        h.set_theme_override(ov1.as_any()).unwrap();
        let ov2 = PyDict::new(py);
        ov2.set_item("tick_minor_size", 0.0_f64).unwrap();
        h.set_theme_override(ov2.as_any()).unwrap();
        let merged = h.spec.theme_override.as_ref().unwrap();
        assert_eq!(merged.tick_major_size, Some(5.0));
        assert_eq!(merged.tick_minor_size, Some(0.0));

        // axes_inversion survives from_json roundtrip, and next_colorbar_id stays monotonic
        h.spec.axes[1].config.invert_x = true;
        h.spec.axes[1].config.invert_y = false;
        let json = h.to_json(py).unwrap();
        let mut reloaded = FigureHandle::from_json(py, &json).unwrap();
        assert_eq!(reloaded.axes_inversion(0).unwrap(), (false, false));
        assert_eq!(reloaded.axes_inversion(1).unwrap(), (true, false));
        reloaded
            .add_colorbar(
                "axes",
                Some(0),
                None,
                None,
                None,
                None,
                "right",
                None,
                0.0,
                1.0,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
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
        let id2 = reloaded.last_colorbar_id().unwrap();
        assert!(
            id2 > id1,
            "reloaded next_colorbar_id ({id2}) must exceed {id1}"
        );

        // next_colorbar_id never shrinks on restore_from_json or set_next_colorbar_id
        let high_next = reloaded.next_colorbar_id();
        let empty_json = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 2))
            .to_json(py)
            .unwrap();
        reloaded.restore_from_json(py, &empty_json).unwrap();
        assert_eq!(reloaded.next_colorbar_id(), high_next);
        reloaded.set_next_colorbar_id(1); // must NOT shrink
        assert_eq!(reloaded.next_colorbar_id(), high_next);
        reloaded.set_next_colorbar_id(high_next + 10);
        assert_eq!(reloaded.next_colorbar_id(), high_next + 10);

        // clear_axes resets data-bound AxesConfig (xlim, ylim, invert, xticklabels, tick_label_weight)
        // while preserving structural projection
        let mut h_cla = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 1));
        h_cla.spec.axes[0].config.xlim = Some((10.0, 20.0));
        h_cla.spec.axes[0].config.ylim = Some((5.0, 15.0));
        h_cla.spec.axes[0].config.invert_x = true;
        h_cla.spec.axes[0].config.invert_y = true;
        h_cla.spec.axes[0].config.xticklabels = Some(vec![]);
        h_cla.spec.axes[0].config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);
        h_cla.spec.axes[0].config.tick_label_weight_x = Some(FontWeight::Bold);
        h_cla.clear_axes(0, None, false).unwrap();
        let cfg = &h_cla.spec.axes[0].config;
        assert_eq!(cfg.xlim, None);
        assert_eq!(cfg.ylim, None);
        assert!(!cfg.invert_x);
        assert!(!cfg.invert_y);
        assert_eq!(cfg.xticklabels, None);
        assert_eq!(cfg.xtick_label_loc, None);
        assert_eq!(cfg.tick_label_weight_x, None);
    });
}

#[test]
fn pyo3_perturb_parity_quirks_kwargs_and_theme_overrides() {
    use plotato_core::{GuideSpec, SeriesSpec};
    use plotato_style::{FontWeight, LineCap, LineStyle};

    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 2));

        // 1. ThemeOverride parsing + merging of all 10 new keys
        let ov1 = PyDict::new(py);
        ov1.set_item("grid_linestyle", "--").unwrap();
        ov1.set_item("title_weight", "bold").unwrap();
        ov1.set_item("title_color", "#112233").unwrap();
        ov1.set_item("label_pad", 7.5).unwrap();
        ov1.set_item("suptitle_size", 14.0).unwrap();
        h.set_theme_override(ov1.as_any()).unwrap();

        let ov2 = PyDict::new(py);
        ov2.set_item("suptitle_weight", "normal").unwrap();
        ov2.set_item("suptitle_pad", 9.0).unwrap();
        ov2.set_item("abc_size", 12.0).unwrap();
        ov2.set_item("abc_weight", "medium").unwrap();
        ov2.set_item("abc_color", "#445566").unwrap();
        h.set_theme_override(ov2.as_any()).unwrap();

        let eff = h.spec.effective_theme();
        assert_eq!(eff.grid_linestyle, LineStyle::Dashed);
        assert_eq!(eff.title_weight, FontWeight::Bold);
        assert_eq!(eff.title_color.to_hex(), "#112233");
        assert!((eff.label_pad - 7.5).abs() < 1e-9);
        assert!((eff.suptitle_size - 14.0).abs() < 1e-9);
        assert_eq!(eff.suptitle_weight, FontWeight::Normal);
        assert!((eff.suptitle_pad - 9.0).abs() < 1e-9);
        assert!((eff.abc_size - 12.0).abs() < 1e-9);
        assert_eq!(eff.abc_weight, FontWeight::Medium);
        assert_eq!(eff.abc_color.unwrap().to_hex(), "#445566");

        // 2. add_line with dash_pattern, dash_offset, capstyle
        let xs = PyList::new(py, [0.0, 1.0, 2.0]).unwrap();
        let ys = PyList::new(py, [0.0, 1.0, 0.5]).unwrap();
        h.add_line(
            0,
            xs.as_any(),
            ys.as_any(),
            Some("Dashed".into()),
            Some("#1d4e89"),
            Some(2.0),
            Some("-"),
            None,
            None,
            None,
            None,
            None,
            1.0,
            None,
            None,
            Some(vec![6.0, 2.0]),
            Some(1.5),
            Some("square"),
            None,
            false,
        )
        .unwrap();
        match &h.spec.axes[0].series[0] {
            SeriesSpec::Line {
                dash_pattern,
                dash_offset,
                capstyle,
                ..
            } => {
                assert_eq!(dash_pattern.as_deref(), Some(&[6.0, 2.0][..]));
                assert_eq!(*dash_offset, Some(1.5));
                assert_eq!(*capstyle, Some(LineCap::Square));
            }
            other => panic!("expected Line, got {other:?}"),
        }

        // 3. add_contour with linestyles
        let cx = PyList::new(py, [0.0, 1.0, 2.0]).unwrap();
        let cy = PyList::new(py, [0.0, 1.0, 2.0]).unwrap();
        let cz = PyList::new(
            py,
            [
                PyList::new(py, [0.0, 0.5, 1.0]).unwrap(),
                PyList::new(py, [0.5, 1.0, 1.5]).unwrap(),
                PyList::new(py, [1.0, 1.5, 2.0]).unwrap(),
            ],
        )
        .unwrap();
        h.add_contour(
            1,
            cx.as_any(),
            cy.as_any(),
            cz.as_any(),
            None,
            false,
            Some("Viridis".into()),
            None,
            None,
            1.0,
            1.0,
            None,
            None,
            None,
            Some(vec!["-".into(), "--".into()]),
        )
        .unwrap();
        match &h.spec.axes[1].series[0] {
            SeriesSpec::Contour { linestyles, .. } => {
                assert_eq!(
                    linestyles.as_deref(),
                    Some(&[LineStyle::Solid, LineStyle::Dashed][..])
                );
            }
            other => panic!("expected Contour, got {other:?}"),
        }

        // 4. format_axes with all 10 new kwargs
        h.format_axes(
            0,
            Some("Title".into()),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(":"),
            Some(1.1),
            Some(0.35),
            Some("normal"),
            Some("#aa0000"),
            Some(8.0),
            Some(9.0),
            Some(11.5),
            Some("#00aa00"),
            Some(1.4),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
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
        assert_eq!(cfg.grid_linestyle, Some(LineStyle::Dotted));
        assert_eq!(cfg.grid_linewidth, Some(1.1));
        assert_eq!(cfg.grid_alpha, Some(0.35));
        assert_eq!(cfg.title_weight, Some(FontWeight::Normal));
        assert_eq!(cfg.title_color.unwrap().to_hex(), "#aa0000");
        assert_eq!(cfg.label_pad_x, Some(8.0));
        assert_eq!(cfg.label_pad_y, Some(9.0));
        assert_eq!(cfg.abc_size, Some(11.5));
        assert_eq!(cfg.abc_color.unwrap().to_hex(), "#00aa00");
        assert_eq!(cfg.spine_linewidth, Some(1.4));

        // 5. add_legend with columnspacing, pad, bbox_to_anchor
        h.add_legend(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "ul",
            None,
            Some(2),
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
            Some(16.0),
            Some(6.0),
            Some((0.5, 0.75)),
            None,
            None,
            None,
        )
        .unwrap();
        match h.spec.guides.last().unwrap() {
            GuideSpec::Legend {
                columnspacing_pt,
                pad_pt,
                bbox_to_anchor,
                ..
            } => {
                assert_eq!(*columnspacing_pt, Some(16.0));
                assert_eq!(*pad_pt, Some(6.0));
                assert_eq!(*bbox_to_anchor, Some([0.5, 0.75]));
            }
            other => panic!("expected Legend, got {other:?}"),
        }

        // 6. add_annotation with bbox_radius_pt and bbox_linewidth
        h.add_annotation(
            0,
            "Boxed".into(),
            0.5,
            0.5,
            None,
            None,
            None,
            None,
            None,
            None,
            true,
            None,
            None,
            None,
            Some("#ffffff"),
            Some("#000000"),
            Some(3.0),
            Some(4.0),
            Some(1.25),
            false,
            None,
        )
        .unwrap();
        let ann = h.spec.axes[0].annotations.last().unwrap();
        assert_eq!(ann.bbox_radius_pt, Some(4.0));
        assert_eq!(ann.bbox_linewidth, Some(1.25));

        // 7. add_errorbar with yerr_low, xerr_low, ecolor, elinewidth, capthick
        let ex = PyList::new(py, [1.0, 2.0]).unwrap();
        let ey = PyList::new(py, [5.0, 6.0]).unwrap();
        let ey_hi = PyList::new(py, [0.5, 1.0]).unwrap();
        let ey_lo = PyList::new(py, [2.0, 2.5]).unwrap();
        h.add_errorbar(
            0,
            ex.as_any(),
            ey.as_any(),
            None,
            Some(ey_hi.as_any()),
            Some("#112233"),
            Some(1.5),
            4.0,
            Some("o"),
            Some(5.0),
            1.0,
            None,
            None,
            Some(ey_lo.as_any()),
            None,
            Some("#cc3300"),
            Some(0.2),
            Some(3.0),
        )
        .unwrap();
        match h.spec.axes[0].series.last().unwrap() {
            SeriesSpec::ErrorBar {
                yerr,
                yerr_low,
                ecolor,
                elinewidth,
                capthick,
                ..
            } => {
                assert_eq!(yerr.as_deref(), Some(&[0.5, 1.0][..]));
                assert_eq!(yerr_low.as_deref(), Some(&[2.0, 2.5][..]));
                assert_eq!(ecolor.unwrap().to_hex(), "#cc3300");
                assert_eq!(*elinewidth, Some(0.2));
                assert_eq!(*capthick, Some(3.0));
            }
            other => panic!("expected ErrorBar, got {other:?}"),
        }

        // 8. add_quadmesh & add_image default zorder == 0 even after prior series
        let xe = PyList::new(py, [0.0, 1.0, 2.0]).unwrap();
        let ye = PyList::new(py, [0.0, 1.0, 2.0]).unwrap();
        let qz = PyList::new(
            py,
            [
                PyList::new(py, [0.0, 1.0]).unwrap(),
                PyList::new(py, [1.0, 2.0]).unwrap(),
            ],
        )
        .unwrap();
        h.add_quadmesh(
            0,
            xe.as_any(),
            ye.as_any(),
            qz.as_any(),
            None,
            None,
            None,
            1.0,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        match h.spec.axes[0].series.last().unwrap() {
            SeriesSpec::QuadMesh { zorder, .. } => assert_eq!(*zorder, 0),
            other => panic!("expected QuadMesh, got {other:?}"),
        }

        // 9. add_legend 4-tuple bbox_to_anchor_size
        h.add_legend(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "lr",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some((0.1, 0.2)),
            Some((0.5, 0.4)),
            None,
            None,
        )
        .unwrap();
        match h.spec.guides.last().unwrap() {
            GuideSpec::Legend {
                bbox_to_anchor,
                bbox_to_anchor_size,
                ..
            } => {
                assert_eq!(*bbox_to_anchor, Some([0.1, 0.2]));
                assert_eq!(*bbox_to_anchor_size, Some([0.5, 0.4]));
            }
            other => panic!("expected Legend, got {other:?}"),
        }

        // 10. format_axes per-spine linewidths & per-axis grid styles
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
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(1.1),
            Some(1.2),
            Some(2.5),
            Some(1.4),
            Some("--"),
            Some(":"),
            Some(0.9),
            Some(1.3),
            Some(0.25),
            Some(0.45),
            Some("#aa0000"),
            Some("#0000aa"),
            None,
            None,
            None,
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
        let c1 = &h.spec.axes[1].config;
        assert_eq!(c1.spine_lw_bottom, Some(1.1));
        assert_eq!(c1.spine_lw_top, Some(1.2));
        assert_eq!(c1.spine_lw_left, Some(2.5));
        assert_eq!(c1.spine_lw_right, Some(1.4));
        assert_eq!(c1.grid_linestyle_x, Some(LineStyle::Dashed));
        assert_eq!(c1.grid_linestyle_y, Some(LineStyle::Dotted));
        assert_eq!(c1.grid_linewidth_x, Some(0.9));
        assert_eq!(c1.grid_linewidth_y, Some(1.3));
        assert_eq!(c1.grid_alpha_x, Some(0.25));
        assert_eq!(c1.grid_alpha_y, Some(0.45));
        assert_eq!(c1.grid_color_x.unwrap().to_hex(), "#aa0000");
        assert_eq!(c1.grid_color_y.unwrap().to_hex(), "#0000aa");
    });
}
