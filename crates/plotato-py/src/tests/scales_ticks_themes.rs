use super::super::*;
use plotato_core::{LegendLocation, ScaleKind, Side};
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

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
fn parse_unified_core_enum_aliases_in_pyo3() {
    Python::initialize();
    Python::attach(|py| {
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "log10").as_any()).unwrap(),
            ScaleKind::Log { base: 10.0 }
        );
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "log2").as_any()).unwrap(),
            ScaleKind::Log { base: 2.0 }
        );
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "ln").as_any()).unwrap(),
            ScaleKind::Log {
                base: std::f64::consts::E
            }
        );
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "loge").as_any()).unwrap(),
            ScaleKind::Log {
                base: std::f64::consts::E
            }
        );
        assert_eq!(parse::parse_side("r").unwrap(), Side::Right);
        assert_eq!(
            parse::parse_legend_location("best").unwrap(),
            LegendLocation::UpperRight
        );
        assert_eq!(
            parse::parse_step_mode("default").unwrap(),
            plotato_core::StepMode::None
        );
        assert_eq!(
            parse::parse_interpolation("linear").unwrap(),
            plotato_core::Interpolation::Bilinear
        );
    });
}
