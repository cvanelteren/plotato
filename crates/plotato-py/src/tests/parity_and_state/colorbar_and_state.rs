use super::*;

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
        let cb_id = h.last_colorbar_id().expect("colorbar id");

        let ticks_list = PyList::new(py, [0.0_f64, 5.0, 10.0]).unwrap();
        assert!(
            h.update_colorbar_by_id(
                cb_id,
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
                None,
                None,
                None,
                None,
            )
            .unwrap()
        );
        assert!(
            !h.update_colorbar_by_id(
                cb_id + 999,
                None,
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
