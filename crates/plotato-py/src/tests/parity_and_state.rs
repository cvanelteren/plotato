use super::super::*;
use pyo3::types::{PyDict, PyList};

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
