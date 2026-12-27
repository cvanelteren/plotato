use super::super::*;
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
