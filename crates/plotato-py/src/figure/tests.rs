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
