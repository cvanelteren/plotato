use super::*;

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
