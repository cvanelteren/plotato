use super::*;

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
