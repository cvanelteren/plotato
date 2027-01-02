use super::*;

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
