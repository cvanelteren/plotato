use super::*;
use pyo3::types::{PyDict, PyList, PyString};

#[test]
fn wave4b_inplace_mutators_and_specs() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(FigureSpec::subplots(2, 2));

        // Add 1D Line and Scatter on axes 0
        let xs = PyList::new(py, [0.0f64, 1.0, 2.0, 3.0]).unwrap();
        let ys = PyList::new(py, [1.0f64, 2.0, 3.0, 4.0]).unwrap();
        h.add_line(
            0,
            xs.as_any(),
            ys.as_any(),
            Some("L1".to_string()),
            Some("#112233"),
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
        h.add_scatter(
            0,
            xs.as_any(),
            ys.as_any(),
            None,
            Some("#445566"),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            1.0,
            Some("_hidden".to_string()),
            None,
            None,
            None,
        )
        .unwrap();

        // 1. axes_1d_series_colors_labels
        let extracted = h.axes_1d_series_colors_labels(0).unwrap();
        assert_eq!(extracted.len(), 2);
        assert_eq!(
            extracted[0],
            ("#112233".to_string(), Some("L1".to_string()))
        );
        assert_eq!(extracted[1], ("#445566".to_string(), None));

        // 2. set_series_color
        assert!(h.set_series_color(0, vec![0], 1.0, 0.0, 0.0, 1.0).unwrap());
        let extracted2 = h.axes_1d_series_colors_labels(0).unwrap();
        assert_eq!(extracted2[0].0, "#ff0000");

        // 3. set_scatter_facecolors splitting into 2 groups
        let split = h
            .set_scatter_facecolors(
                0,
                1,
                vec![
                    (1.0, 0.0, 0.0, 1.0),
                    (0.0, 0.0, 1.0, 1.0),
                    (1.0, 0.0, 0.0, 1.0),
                    (0.0, 0.0, 1.0, 1.0),
                ],
            )
            .unwrap()
            .unwrap();
        assert_eq!(split.0, vec![1, 2]);
        let masks = split.1.unwrap();
        assert_eq!(masks, vec![vec![0, 2], vec![1, 3]]);
        assert_eq!(h.spec.axes[0].series.len(), 3);

        // 4. set_scatter_sizes with split_masks
        let sizes_obj = PyList::new(py, [10.0f64, 20.0, 30.0, 40.0]).unwrap();
        assert!(
            h.set_scatter_sizes(0, vec![1, 2], sizes_obj.as_any(), Some(masks.clone()))
                .unwrap()
        );
        if let SeriesSpec::Scatter { sizes, .. } = &h.spec.axes[0].series[1] {
            assert_eq!(sizes, &vec![10.0, 30.0]);
        } else {
            panic!("expected Scatter at index 1");
        }
        if let SeriesSpec::Scatter { sizes, .. } = &h.spec.axes[0].series[2] {
            assert_eq!(sizes, &vec![20.0, 40.0]);
        } else {
            panic!("expected Scatter at index 2");
        }

        // 5. set_scatter_offsets with split_masks
        let offsets_obj = PyList::new(
            py,
            [
                vec![10.0f64, 100.0],
                vec![20.0, 200.0],
                vec![30.0, 300.0],
                vec![40.0, 400.0],
            ],
        )
        .unwrap();
        assert!(
            h.set_scatter_offsets(0, vec![1, 2], offsets_obj.as_any(), Some(masks))
                .unwrap()
        );
        if let SeriesSpec::Scatter { x, y, .. } = &h.spec.axes[0].series[1] {
            assert_eq!(x, &vec![10.0, 30.0]);
            assert_eq!(y, &vec![100.0, 300.0]);
        } else {
            panic!("expected Scatter at index 1");
        }

        // 6. set_inset_bounds
        let ins_id = h
            .create_inset(
                0,
                [0.1, 0.1, 0.3, 0.3],
                false,
                None,
                None,
                None,
                false,
                false,
                false,
                false,
            )
            .unwrap();
        assert!(h.set_inset_bounds(0, ins_id, [0.2, 0.3, 0.4, 0.5]).unwrap());
        assert_eq!(h.spec.axes[0].insets[0].bounds_frac, [0.2, 0.3, 0.4, 0.5]);

        // 7. inherit_geo_projection
        h.spec.axes[1].projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: true,
            show_lon_labels: Some(true),
            show_lat_labels: Some(true),
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: Some(true),
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        let geo_ins_id = h
            .create_inset(
                1,
                [0.1, 0.1, 0.3, 0.3],
                false,
                None,
                None,
                None,
                false,
                false,
                false,
                false,
            )
            .unwrap();
        assert!(h.inherit_geo_projection(1, geo_ins_id).unwrap());
        assert!(matches!(
            h.axes_ref(geo_ins_id).unwrap().projection,
            AxesProjection::Geo {
                show_labels: false,
                show_lon_labels: Some(false),
                show_lat_labels: Some(false),
                show_minor_graticules: Some(false),
                ..
            }
        ));

        // 8. set_share_modes
        h.set_share_modes(
            Some(PyString::new(py, "row").as_any()),
            Some(PyString::new(py, "all").as_any()),
        )
        .unwrap();
        assert_eq!(h.spec.grid.share_x, ShareMode::Row);
        assert_eq!(h.spec.grid.share_y, ShareMode::All);

        // 9. add_contour with extend
        let cx = PyList::new(py, [0.0f64, 1.0, 2.0]).unwrap();
        let cy = PyList::new(py, [0.0f64, 1.0, 2.0]).unwrap();
        let cz = PyList::new(
            py,
            [
                vec![0.0f64, 1.0, 2.0],
                vec![1.0, 2.0, 3.0],
                vec![2.0, 3.0, 4.0],
            ],
        )
        .unwrap();
        h.add_contour(
            2,
            cx.as_any(),
            cy.as_any(),
            cz.as_any(),
            None,
            true,
            None,
            None,
            None,
            1.0,
            1.0,
            None,
            None,
            Some("both"),
            None,
        )
        .unwrap();
        if let SeriesSpec::Contour { extend, .. } = &h.spec.axes[2].series[0] {
            assert_eq!(*extend, ColorbarExtend::Both);
        } else {
            panic!("expected Contour series");
        }

        // 10. configure_wcs with explicit tick values & ticklabel positions
        h.spec.axes[3].projection = AxesProjection::Wcs(WcsSpec::default());
        h.configure_wcs(
            3,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(vec![179.5, 180.0, 180.5]),
            Some(vec![29.5, 30.0, 30.5]),
            Some("t".to_string()),
            Some("r".to_string()),
        )
        .unwrap();
        let wcs = h.wcs_ref(3).unwrap();
        assert_eq!(wcs.tick_values_lon_deg, Some(vec![179.5, 180.0, 180.5]));
        assert_eq!(wcs.tick_values_lat_deg, Some(vec![29.5, 30.0, 30.5]));
        assert_eq!(wcs.ticklabel_position_lon.as_deref(), Some("t"));
        assert_eq!(wcs.ticklabel_position_lat.as_deref(), Some("r"));

        // 11. set_axes_cell + remove_axes (nested inset and top-level + guides)
        assert!(h.remove_axes(ins_id));
        assert!(h.spec.axes[0].insets.is_empty());
        assert!(h.remove_axes(3));
        assert!(!h.remove_axes(999));
        assert!(h.set_axes_cell(2, 1, 0, 1, 2).unwrap());
        assert_eq!(h.axes_ref(2).unwrap().cell.colspan, 2);

        // 12. format_axes with DateTime locator & formatter
        let dt_loc = PyDict::new(py);
        dt_loc.set_item("kind", "datetime").unwrap();
        dt_loc.set_item("interval", "month").unwrap();
        let dt_fmt = PyDict::new(py);
        dt_fmt.set_item("kind", "datetime").unwrap();
        dt_fmt.set_item("format", "%b %Y").unwrap();
        dt_fmt.set_item("tz_offset_secs", 3600i32).unwrap();
        h.axes_mut(0).unwrap().config.xticklabels = Some(vec!["stale".to_string()]);
        h.axes_mut(0).unwrap().config.x_locator =
            Some(parse_locator_spec(dt_loc.as_any()).unwrap());
        h.axes_mut(0).unwrap().config.x_formatter =
            Some(parse_formatter_spec(dt_fmt.as_any()).unwrap());
        assert_eq!(
            h.axes_ref(0).unwrap().config.x_formatter,
            Some(plotato_core::FormatterSpec::DateTime {
                format: Some("%b %Y".to_string()),
                tz_offset_secs: 3600,
            })
        );
    });
}

#[test]
fn legend_ids_are_strict_and_never_fall_back() {
    use plotato_core::spec::{GuideSpec, GuideTarget, LegendLocation};
    Python::initialize();
    Python::attach(|py| {
        let mut spec = FigureSpec::subplots(1, 2);
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![]),
            None,
        );
        spec.add_legend(
            GuideTarget::Figure,
            LegendLocation::OuterBottom,
            Some(vec![]),
            None,
        );
        spec.add_legend(
            GuideTarget::Axes(1),
            LegendLocation::LowerRight,
            Some(vec![]),
            None,
        );
        // Legacy payload: strip every id; `from_spec` must assign fresh unique ids.
        for g in &mut spec.guides {
            if let GuideSpec::Legend { id, .. } = g {
                *id = None;
            }
        }
        let mut h = FigureHandle::from_spec(spec);
        let ids: Vec<u64> = h
            .spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Legend { id, .. } => *id,
                _ => None,
            })
            .collect();
        assert_eq!(ids.len(), 3);
        let mut uniq = ids.clone();
        uniq.dedup();
        assert_eq!(uniq.len(), 3);
        assert_eq!(h.last_legend_id(), ids.iter().copied().max());

        let lookup = |h: &FigureHandle, id: u64| {
            h.legend_text_info(py, None, None, None, None, None, None, None, None, Some(id))
                .unwrap()
                .is_some()
        };
        assert!(lookup(&h, ids[0]));
        assert!(h.remove_legend(ids[0]));
        // A removed id never resolves to another legend, and removing again is a no-op.
        assert!(!lookup(&h, ids[0]));
        assert!(!h.remove_legend(ids[0]));
        assert!(
            !h.set_legend_text_color(
                "#ff00aa",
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
                Some(ids[0]),
                None
            )
            .unwrap()
        );
        // Removing figure legends keeps the axes legend.
        assert_eq!(h.remove_figure_legends(), 1);
        assert!(lookup(&h, ids[2]));
        assert!(!lookup(&h, ids[1]));
        // New legends never reuse a removed id.
        let next = h.alloc_legend_id().unwrap();
        assert!(next > *ids.iter().max().unwrap());
    });
}

#[test]
fn legend_ids_reject_reuse_and_entries_get_stable_ids() {
    use plotato_core::spec::{GuideSpec, GuideTarget, LegendLocation};
    Python::initialize();
    Python::attach(|py| {
        let mut spec = FigureSpec::subplots(1, 1);
        let entry = |label: &str| plotato_core::LegendEntry {
            label: label.to_string(),
            color: plotato_style::Color::BLACK,
            kind: plotato_core::LegendSwatchKind::Patch,
            markersize: None,
            edgecolor: None,
            markerfacecolor: None,
            markeredgewidth: None,
            hatch: None,
            text_color: None,
            entry_id: None,
            source: None,
        };
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![entry("Z"), entry("M")]),
            None,
        );
        let mut h = FigureHandle::from_spec(spec);
        // Loading never invents entry ids (round-trips stay identical); new legends get them.
        assert!(matches!(&h.spec.guides[0],
            GuideSpec::Legend { entries, .. } if entries.iter().all(|e| e.entry_id.is_none())));
        h.assign_entry_ids(0).unwrap();
        let (lid, eids) = match &h.spec.guides[0] {
            GuideSpec::Legend { id, entries, .. } => (
                id.unwrap(),
                entries
                    .iter()
                    .map(|e| e.entry_id.unwrap())
                    .collect::<Vec<_>>(),
            ),
            _ => unreachable!(),
        };
        assert_eq!(eids.len(), 2);
        assert_ne!(eids[0], eids[1]);
        // A copied entry (duplicate entry id) is renumbered so ids stay unique per legend.
        h.apply_patch(
            r#"[{"op":"copy","from":"/guides/0/Legend/entries/1","path":"/guides/0/Legend/entries/-"}]"#,
        )
        .unwrap();
        if let GuideSpec::Legend { entries, .. } = &h.spec.guides[0] {
            let ids: std::collections::HashSet<_> = entries.iter().map(|e| e.entry_id).collect();
            assert_eq!(ids.len(), 3);
        }
        // Coloring by entry id addresses exactly that entry; unknown ids are a no-op.
        let set = |h: &mut FigureHandle, eid: u64| {
            h.set_legend_text_color(
                "#ff0000",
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
                Some(lid),
                Some(eid),
            )
            .unwrap()
        };
        assert!(set(&mut h, eids[0]));
        assert!(!set(&mut h, 9_999));
        // Duplicate legend ids are refused atomically.
        let before = h.spec.clone();
        assert!(
            h.apply_patch(r#"[{"op":"copy","from":"/guides/0","path":"/guides/-"}]"#)
                .is_err()
        );
        assert_eq!(h.spec, before);
        // A removed legend's id can never be reassigned.
        let json = h.spec.to_json().unwrap();
        assert!(h.remove_legend(lid));
        assert!(h.restore_from_json(py, &json).is_err());
        let fresh = h.alloc_legend_id().unwrap();
        assert!(fresh > lid);
    });
}

#[test]
fn entry_copies_retired_ids_capacity_and_handle_restore() {
    use plotato_core::spec::{GuideSpec, GuideTarget, LegendLocation};
    Python::initialize();
    Python::attach(|py| {
        let entry = |label: &str| plotato_core::LegendEntry {
            label: label.to_string(),
            color: plotato_style::Color::BLACK,
            kind: plotato_core::LegendSwatchKind::Patch,
            markersize: None,
            edgecolor: None,
            markerfacecolor: None,
            markeredgewidth: None,
            hatch: None,
            text_color: None,
            entry_id: None,
            source: Some("q:1".into()),
        };
        let mut spec = FigureSpec::subplots(1, 1);
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![entry("Original"), entry("Other")]),
            None,
        );
        let mut h = FigureHandle::from_spec(spec);
        h.assign_entry_ids(0).unwrap();
        let entries = |h: &FigureHandle| match &h.spec.guides[0] {
            GuideSpec::Legend { entries, .. } => entries.clone(),
            _ => unreachable!(),
        };
        let orig_id = entries(&h)[0].entry_id.unwrap();
        // Copy inserted BEFORE its source: the unchanged original keeps its id; the clone
        // gets a fresh id and loses its provenance key.
        h.apply_patch(
            r#"[{"op":"copy","from":"/guides/0/Legend/entries/0","path":"/guides/0/Legend/entries/0"},
                {"op":"replace","path":"/guides/0/Legend/entries/0/label","value":"Clone"}]"#,
        )
        .unwrap();
        let e = entries(&h);
        assert_eq!(
            (e[1].label.as_str(), e[1].entry_id),
            ("Original", Some(orig_id))
        );
        assert_ne!(e[0].entry_id, Some(orig_id));
        assert!(e[0].source.is_none());
        // Retired entry ids are refused atomically (patch and restore).
        let snapshot = h.clone_handle();
        h.apply_patch(r#"[{"op":"remove","path":"/guides/0/Legend/entries/1"}]"#)
            .unwrap();
        let before = h.spec.clone();
        let reuse = format!(
            r#"[{{"op":"replace","path":"/guides/0/Legend/entries/0/entry_id","value":{orig_id}}}]"#
        );
        assert!(h.apply_patch(&reuse).is_err());
        assert_eq!(h.spec, before);
        let mut d = before.clone();
        if let GuideSpec::Legend { entries, .. } = &mut d.guides[0] {
            entries[0].entry_id = Some(orig_id);
        }
        assert!(h.restore_from_json(py, &d.to_json().unwrap()).is_err());
        // Entry-id exhaustion is reported, never saturated into an alias.
        h.next_legend_entry_id = Some(u64::MAX);
        assert!(h.check_legend_capacity(1).is_ok());
        assert!(h.check_legend_capacity(2).is_err());
        // restore_from_handle rewinds the spec AND every counter / seen set.
        let snap = Py::new(py, snapshot).unwrap();
        h.restore_from_handle(snap.borrow(py));
        assert_eq!(h.next_legend_entry_id, snap.borrow(py).next_legend_entry_id);
        assert_eq!(entries(&h)[1].entry_id, Some(orig_id));
        assert_eq!(
            h.axes_legend_ids_at(0, "ul"),
            vec![h.last_legend_id().unwrap()]
        );
    });
}

#[test]
fn stepwise_entry_copies_and_per_legend_retired_entry_ids() {
    use plotato_core::spec::{GuideSpec, GuideTarget, LegendLocation};
    Python::initialize();
    Python::attach(|py| {
        let entry = |label: &str, eid: u64| plotato_core::LegendEntry {
            label: label.to_string(),
            color: plotato_style::Color::BLACK,
            kind: plotato_core::LegendSwatchKind::Patch,
            markersize: None,
            edgecolor: None,
            markerfacecolor: None,
            markeredgewidth: None,
            hatch: None,
            text_color: None,
            entry_id: Some(eid),
            source: None,
        };
        // Two legends whose entry ids overlap numerically (e.g. restored legacy JSON).
        let mut spec = FigureSpec::subplots(1, 1);
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![entry("Remove", 1), entry("Keep", 2)]),
            None,
        );
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::LowerRight,
            Some(vec![entry("Other", 1)]),
            None,
        );
        let mut h = FigureHandle::from_spec(spec);
        let ids = |h: &FigureHandle, gi: usize| match &h.spec.guides[gi] {
            GuideSpec::Legend { entries, .. } => entries
                .iter()
                .map(|e| (e.label.clone(), e.entry_id))
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        // Retire id 1 in the first legend: it stays live in the second legend, but the first
        // legend may never get it back (patch and restore are both refused atomically).
        h.apply_patch(r#"[{"op":"remove","path":"/guides/0/Legend/entries/0"}]"#)
            .unwrap();
        let before = h.spec.clone();
        assert!(
            h.apply_patch(
                r#"[{"op":"replace","path":"/guides/0/Legend/entries/0/entry_id","value":1}]"#
            )
            .is_err()
        );
        assert_eq!(h.spec, before);
        let mut d = before.clone();
        if let GuideSpec::Legend { entries, .. } = &mut d.guides[0] {
            entries[0].entry_id = Some(1);
        }
        assert!(h.restore_from_json(py, &d.to_json().unwrap()).is_err());
        assert_eq!(h.spec, before);
        // Copy + rename-source in one patch: the source keeps its id, the copy is fresh.
        h.apply_patch(
            r#"[{"op":"copy","from":"/guides/0/Legend/entries/0","path":"/guides/0/Legend/entries/0"},
                {"op":"replace","path":"/guides/0/Legend/entries/1/label","value":"Renamed"},
                {"op":"copy","from":"/guides/0/Legend/entries/1","path":"/guides/0/Legend/entries/-"}]"#,
        )
        .unwrap();
        let got = ids(&h, 0);
        assert_eq!(got[1], ("Renamed".to_string(), Some(2)));
        let fresh: Vec<_> = [got[0].1.unwrap(), got[2].1.unwrap()].to_vec();
        assert!(
            fresh.iter().all(|&i| i > 2) && fresh[0] != fresh[1],
            "{got:?}"
        );
        assert_eq!(ids(&h, 1), vec![("Other".to_string(), Some(1))]);
    });
}

#[test]
fn entry_moved_into_legend_that_retired_its_id_gets_fresh_id() {
    use plotato_core::spec::{GuideSpec, GuideTarget, LegendLocation};
    Python::initialize();
    Python::attach(|_py| {
        let entry = |label: &str, eid: u64| plotato_core::LegendEntry {
            label: label.to_string(),
            color: plotato_style::Color::BLACK,
            kind: plotato_core::LegendSwatchKind::Patch,
            markersize: None,
            edgecolor: None,
            markerfacecolor: None,
            markeredgewidth: None,
            hatch: None,
            text_color: None,
            entry_id: Some(eid),
            source: Some(format!("s:0:{eid}")),
        };
        let mut spec = FigureSpec::subplots(1, 1);
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperLeft,
            Some(vec![entry("Remove", 1), entry("Keep", 2)]),
            None,
        );
        spec.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::LowerRight,
            Some(vec![entry("Right", 1)]),
            None,
        );
        let mut h = FigureHandle::from_spec(spec);
        let ids = |h: &FigureHandle, gi: usize| match &h.spec.guides[gi] {
            GuideSpec::Legend { entries, .. } => entries
                .iter()
                .map(|e| (e.label.clone(), e.entry_id, e.source.is_some()))
                .collect::<Vec<_>>(),
            _ => unreachable!(),
        };
        // Retire id 1 from the first legend in one patch, then move the right legend's id-1
        // entry in with a later patch: the handle's per-legend history forces a fresh id.
        h.apply_patch(r#"[{"op":"remove","path":"/guides/0/Legend/entries/0"}]"#)
            .unwrap();
        h.apply_patch(
            r#"[{"op":"move","from":"/guides/1/Legend/entries/0","path":"/guides/0/Legend/entries/0"}]"#,
        )
        .unwrap();
        let got = ids(&h, 0);
        assert_eq!(got[1], ("Keep".to_string(), Some(2), true));
        assert_eq!(got[0].0, "Right");
        assert!(got[0].1.unwrap() > 2 && !got[0].2, "{got:?}");
        // Whole-array copy: every copied entry is a fresh, provenance-free entry.
        h.apply_patch(
            r#"[{"op":"copy","from":"/guides/0/Legend/entries","path":"/guides/1/Legend/entries"}]"#,
        )
        .unwrap();
        let (left, right) = (ids(&h, 0), ids(&h, 1));
        assert_eq!(right.len(), 2);
        for (l, r) in left.iter().zip(&right) {
            assert_eq!(l.0, r.0);
            assert_ne!(l.1, r.1);
            assert!(!r.2);
        }
    });
}
