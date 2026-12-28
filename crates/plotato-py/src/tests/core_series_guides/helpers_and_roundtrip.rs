use super::*;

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
