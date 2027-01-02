use super::*;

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
                inner: Box::new(ColorNorm::Power { gamma: 2.0 }),
                inner_vmin: None,
                inner_vmax: None,
                descending: false,
            }
        );

        let d_disc_desc = PyDict::new(py);
        d_disc_desc.set_item("kind", "discrete").unwrap();
        d_disc_desc
            .set_item("boundaries", [0.0_f64, 2.0, 4.0, 6.0])
            .unwrap();
        d_disc_desc.set_item("descending", true).unwrap();
        assert_eq!(
            parse_color_norm(&d_disc_desc.into_any()).unwrap(),
            ColorNorm::Discrete {
                boundaries: vec![0.0, 2.0, 4.0, 6.0],
                inner: Box::new(ColorNorm::Linear),
                inner_vmin: None,
                inner_vmax: None,
                descending: true,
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
            None,
            None,
            None,
            None,
            None,
            None,
            Some("top"),
            Some("right"),
            Some(true),
        )
        .unwrap();
        let cfg = &h.spec.axes[0].config;
        assert_eq!(cfg.xlabel_loc, Some(Side::Top));
        assert_eq!(cfg.ylabel_loc, Some(Side::Right));
        assert!(cfg.abc_literal);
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
            Some("Georgia"),
        )
        .unwrap();
        let ann = h.spec.axes[0].annotations.last().unwrap();
        assert!((ann.rotation_deg - 45.0).abs() < 1e-12);
        assert_eq!(ann.border_color.unwrap().to_hex(), "#000000");
        assert_eq!(ann.font_family.as_deref(), Some("Georgia"));
        assert!((ann.border_width - 1.5).abs() < 1e-12);
        assert_eq!(ann.bbox_facecolor.unwrap().to_hex(), "#2b5b84");
        assert_eq!(ann.bbox_edgecolor.unwrap().to_hex(), "#111111");
        assert!((ann.bbox_pad - 3.0).abs() < 1e-12);
    });
}
