use super::super::*;
use plotato_core::AxesProjection;
use pyo3::types::PyList;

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
