use super::super::*;
use plotato_core::ShareMode;
use pyo3::types::PyList;

#[test]
fn ternary_and_card_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 2));
        h.set_axes_projection_ternary(
            0,
            100.0,
            5,
            true,
            true,
            None,
            0.32,
            None,
            Some("Clay".to_string()),
            Some("Silt".to_string()),
            Some("Sand".to_string()),
            None,
        )
        .unwrap();

        let t_obj = PyList::new(py, [100.0_f64, 0.0, 0.0]).unwrap().into_any();
        let l_obj = PyList::new(py, [0.0_f64, 100.0, 0.0]).unwrap().into_any();
        let r_obj = PyList::new(py, [0.0_f64, 0.0, 100.0]).unwrap().into_any();
        let (x_py, y_py) =
            FigureHandle::barycentric_to_cartesian(py, &t_obj, &l_obj, &r_obj, Some(100.0))
                .unwrap();
        let (rt, rl, rr) =
            FigureHandle::cartesian_to_barycentric(py, x_py.bind(py), y_py.bind(py), 100.0)
                .unwrap();
        let rt_vec: Vec<f64> = rt
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        let rl_vec: Vec<f64> = rl
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        let rr_vec: Vec<f64> = rr
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert!((rt_vec[0] - 100.0).abs() < 1e-12);
        assert!((rl_vec[1] - 100.0).abs() < 1e-12);
        assert!((rr_vec[2] - 100.0).abs() < 1e-12);

        h.add_card(
            1,
            0.1,
            0.2,
            0.8,
            0.5,
            Some("PyO3 Card".to_string()),
            Some("Native rounded card rendered in Rust.".to_string()),
            Some("v0.3".to_string()),
            Some("footer".to_string()),
            0.04,
            None,
            None,
            Some("#2b5b84"),
            true,
            true,
            true,
            0.96,
            10.5,
            8.5,
        )
        .unwrap();
        h.add_rounded_rect(
            1,
            0.05,
            0.05,
            0.2,
            0.1,
            0.02,
            Some("#e8a355"),
            None,
            None,
            0.9,
            8,
        )
        .unwrap();
        h.add_curved_arrow(
            1,
            [0.25, 0.1],
            [0.4, 0.2],
            0.2,
            Some("#2b5b84"),
            None,
            0.0,
            0.0,
            0.9,
            16,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("Clay"));
        assert!(svg.contains("PyO3 Card"));
    });
}

#[test]
fn flow_and_vector_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let vals = PyList::new(py, [60.0_f64, 30.0, 10.0]).unwrap().into_any();
        let rects = squarify_treemap(&vals, 0.0, 0.0, 1.0, 1.0).unwrap();
        assert_eq!(rects.len(), 3);
        let total_area: f64 = rects.iter().map(|r| r.3 * r.4).sum();
        assert!((total_area - 1.0).abs() < 1e-12);

        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 3));
        h.add_treemap(
            0,
            vec!["A".into(), "B".into(), "C".into()],
            &vals,
            0.015,
            0.9,
            Some("#ffffff"),
            1.2,
            8.0,
            true,
            None,
        )
        .unwrap();

        let flow_vals = PyList::new(py, [5.0_f64, 3.0]).unwrap().into_any();
        h.add_sankey(
            1,
            vec!["Src".into(), "Src".into()],
            vec!["Dst1".into(), "Dst2".into()],
            &flow_vals,
            0.035,
            0.04,
            0.06,
            "center",
            0.72,
            0.5,
            24,
            true,
            true,
            true,
            8.0,
        )
        .unwrap();

        let n = 6usize;
        let xg_vec: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64) / 5.0).collect();
        let u_rows: Vec<Vec<f64>> = xg_vec.iter().map(|&y| vec![-y; n]).collect();
        let v_rows: Vec<Vec<f64>> = (0..n).map(|_| xg_vec.clone()).collect();
        let xg_py = PyList::new(py, &xg_vec).unwrap().into_any();
        let yg_py = PyList::new(py, &xg_vec).unwrap().into_any();
        let u_py = PyList::new(py, &u_rows).unwrap().into_any();
        let v_py = PyList::new(py, &v_rows).unwrap().into_any();

        h.add_curved_quiver(
            2,
            &xg_py,
            &yg_py,
            &u_py,
            &v_py,
            1.0,
            Some((4, 4)),
            1.0,
            false,
            12,
            "rk4",
            true,
            6.5,
            1.6,
            1.0,
            None,
            Some("Viridis".to_string()),
            None,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Src"));
    });
}

#[test]
fn categorical_beeswarm_and_grouped_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let vals = PyList::new(py, [1.0_f64, 1.0, 1.0, 1.0, 5.0])
            .unwrap()
            .into_any();
        let offs_py = compute_beeswarm_offsets(py, &vals, 0.8, 0.04).unwrap();
        let offs: Vec<f64> = offs_py
            .bind(py)
            .call_method0("tolist")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(offs.len(), 5);
        assert!(offs.iter().all(|o| o.abs() <= 0.4 + 1e-12));
        assert_eq!(offs[4], 0.0);

        let (dodged, w) = compute_dodged_offsets(2, 0.8);
        assert_eq!(dodged.len(), 2);
        assert!((dodged[0] + 0.2).abs() < 1e-12);
        assert!((dodged[1] - 0.2).abs() < 1e-12);
        assert!((w - 0.36).abs() < 1e-12);

        let pos = compute_dodged_positions(3, 2, 0.8);
        assert_eq!(pos.len(), 2);
        assert_eq!(pos[0].len(), 3);

        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 3));
        let g0 = PyList::new(py, [1.0_f64, 1.05, 1.1, 1.4]).unwrap();
        let g1 = PyList::new(py, [2.0_f64, 2.04, 2.1, 2.5]).unwrap();
        let swarm_groups = PyList::new(py, [&g0, &g1]).unwrap().into_any();
        h.add_beeswarm(
            0,
            &swarm_groups,
            Some(vec!["Ctrl".to_string(), "Drug".to_string()]),
            None,
            0.72,
            22.0,
            0.85,
            false,
            0,
            None,
            None,
            0.0,
            None,
        )
        .unwrap();

        let h0 = PyList::new(py, [&g0, &g1]).unwrap();
        let h1 = PyList::new(py, [&g1, &g0]).unwrap();
        let hue_groups = PyList::new(py, [&h0, &h1]).unwrap().into_any();
        h.add_grouped_boxplot(
            1,
            vec!["Cat A".to_string(), "Cat B".to_string()],
            vec!["Hue 1".to_string(), "Hue 2".to_string()],
            &hue_groups,
            0.78,
            false,
            true,
            false,
            0.8,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        h.add_grouped_violin(
            2,
            vec!["Cat A".to_string(), "Cat B".to_string()],
            vec!["Hue 1".to_string(), "Hue 2".to_string()],
            &hue_groups,
            0.80,
            true,
            true,
            true,
            0.75,
            None,
            None,
            None,
            None,
            None,
            false,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("Ctrl"));
        assert!(svg.contains("Cat A"));
    });
}

#[test]
fn pyo3_stat_publication_plots_roundtrip() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(2, 2));
        h.spec.grid.share_x = ShareMode::None;
        h.spec.grid.share_y = ShareMode::None;
        let fc = PyList::new(py, [-2.5_f64, -1.4, 0.1, 1.8, 3.0])
            .unwrap()
            .into_any();
        let pv = PyList::new(py, [1e-6_f64, 0.01, 0.5, 0.005, 1e-8])
            .unwrap()
            .into_any();
        h.add_volcano(
            0,
            &fc,
            &pv,
            Some(vec![
                "TP53".into(),
                "BRCA1".into(),
                "ACTB".into(),
                "EGFR".into(),
                "HER2".into(),
            ]),
            1.0,
            0.05,
            3,
            None,
            None,
            None,
            22.0,
            14.0,
            0.88,
            0.50,
            true,
            7.5,
            "Up",
            "Down",
            "NS",
        )
        .unwrap();

        let ests = PyList::new(py, [1.42_f64, 1.18, 1.65]).unwrap().into_any();
        let lows = PyList::new(py, [1.10_f64, 0.92, 1.20]).unwrap().into_any();
        let highs = PyList::new(py, [1.74_f64, 1.51, 2.25]).unwrap().into_any();
        let wts = PyList::new(py, [12.0_f64, 28.0, 8.0]).unwrap().into_any();
        h.add_forest(
            1,
            vec!["Alpha".into(), "Beta".into(), "Gamma".into()],
            &ests,
            &lows,
            &highs,
            Some(&wts),
            None,
            1.0,
            true,
            true,
            2,
            true,
            "Overall",
            None,
            None,
            None,
            24.0,
            120.0,
            1.3,
            3.0,
            8.0,
            None,
        )
        .unwrap();

        let samples = PyList::new(py, [-1.9_f64, -1.2, -0.7, -0.2, 0.1, 0.5, 0.9, 1.4, 2.0])
            .unwrap()
            .into_any();
        h.add_qqplot(
            2, &samples, true, true, 0.95, None, None, None, 20.0, 1.4, 0.82, 0.18,
        )
        .unwrap();

        let m1 = PyList::new(py, [10.0_f64, 12.2, 14.5, 16.8, 19.0, 21.4])
            .unwrap()
            .into_any();
        let m2 = PyList::new(py, [9.7_f64, 11.9, 14.2, 16.2, 18.6, 20.9])
            .unwrap()
            .into_any();
        h.add_bland_altman(
            3, &m1, &m2, 1.96, true, true, 2, None, None, None, None, 24.0, 0.80, 0.10, 7.8,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("HER2"));
        assert!(svg.contains("Alpha"));
        assert!(svg.contains("Theoretical Quantiles"));
        assert!(svg.contains("Mean:"));
    });
}

#[test]
fn circular_chord_parallel_and_radar_py_bindings() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 3));

        // 0: Chord
        let r0 = PyList::new(py, [0.0_f64, 5.0, 2.0]).unwrap();
        let r1 = PyList::new(py, [3.0_f64, 0.0, 4.0]).unwrap();
        let r2 = PyList::new(py, [1.0_f64, 6.0, 0.0]).unwrap();
        let cmat = PyList::new(py, [&r0, &r1, &r2]).unwrap().into_any();
        h.add_chord(
            0,
            &cmat,
            Some(vec!["North".into(), "East".into(), "West".into()]),
            None,
            1.5,
            0.52,
            1.0,
            0.92,
            8.2,
            true,
            false,
            90.0,
        )
        .unwrap();

        // 1: Parallel coordinates
        let p0 = PyList::new(py, [5.1_f64, 3.5, 1.4, 0.2]).unwrap();
        let p1 = PyList::new(py, [7.0_f64, 3.2, 4.7, 1.4]).unwrap();
        let p2 = PyList::new(py, [6.3_f64, 3.3, 6.0, 2.5]).unwrap();
        let pmat = PyList::new(py, [&p0, &p1, &p2]).unwrap().into_any();
        h.add_parallel_coords(
            1,
            vec!["SL".into(), "SW".into(), "PL".into(), "PW".into()],
            &pmat,
            Some(vec![0, 1, 2]),
            Some(vec![
                "Setosa".into(),
                "Versicolor".into(),
                "Virginica".into(),
            ]),
            true,
            true,
            12,
            1.25,
            0.65,
            true,
            None,
        )
        .unwrap();

        // 2: Radar
        let s0 = PyList::new(py, [0.9_f64, 0.7, 0.85, 0.65, 0.8]).unwrap();
        let s1 = PyList::new(py, [0.6_f64, 0.95, 0.7, 0.9, 0.72]).unwrap();
        let smat = PyList::new(py, [&s0, &s1]).unwrap().into_any();
        h.add_radar(
            2,
            vec![
                "Acc".into(),
                "Speed".into(),
                "Mem".into(),
                "Robust".into(),
                "Scale".into(),
            ],
            &smat,
            Some(vec!["Model A".into(), "Model B".into()]),
            4,
            false,
            Some((0.0, 1.0)),
            true,
            0.24,
            1.8,
            "o",
            3.8,
            90.0,
            true,
            true,
            8.2,
            None,
            None,
        )
        .unwrap();

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("North"));
        assert!(svg.contains("SL"));
        assert!(svg.contains("Speed"));
    });
}

#[test]
fn pyo3_dynamical_systems_fixed_points_bifurcation_trajectory() {
    Python::initialize();
    Python::attach(|py| {
        let mut h = FigureHandle::from_spec(
            plotato_core::FigureSpec::subplots(1, 3)
                .with_size_in(11.0, 3.8)
                .with_dpi(110.0),
        );

        // 0: Fixed points (mix of str, bool, int codes)
        let fx = PyList::new(py, [-1.0_f64, 0.0, 1.0, 2.0]).unwrap();
        let fy = PyList::new(py, [0.0_f64, 0.0, 0.0, 0.5]).unwrap();
        let stab_items: Vec<Py<PyAny>> = vec![
            true.into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            false
                .into_pyobject(py)
                .unwrap()
                .to_owned()
                .into_any()
                .unbind(),
            "saddle".into_pyobject(py).unwrap().into_any().unbind(),
            2_i32.into_pyobject(py).unwrap().into_any().unbind(),
        ];
        let stab_list = PyList::new(py, stab_items).unwrap();
        h.add_fixed_points(
            0,
            fx.as_any(),
            fy.as_any(),
            stab_list.as_any(),
            Some(vec![
                Some("Sink".into()),
                Some("Source".into()),
                Some("Saddle".into()),
                Some("Fold".into()),
            ]),
            None,
            None,
            48.0,
            1.6,
            8.5,
            true,
            "Stable",
            "Unstable",
            "Saddle / half-stable",
            "Bifurcation",
            None,
        )
        .unwrap();
        assert_eq!(h.spec.axes[0].series.len(), 5);
        assert_eq!(h.spec.axes[0].annotations.len(), 4);

        // 1: Bifurcation branch
        let bx = PyList::new(py, [-2.0_f64, -1.0, 0.0, 1.0, 2.0]).unwrap();
        let by = PyList::new(py, [0.0_f64, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let bstab = PyList::new(py, [true, true, false, false, false]).unwrap();
        h.add_bifurcation(
            1,
            bx.as_any(),
            by.as_any(),
            bstab.as_any(),
            Some("#1e293b"),
            None,
            2.0,
            "--",
            true,
            None,
            48.0,
            Some("Stable".into()),
            Some("Unstable".into()),
            1.0,
            None,
        )
        .unwrap();
        // 2 line runs + 1 bifurcation marker scatter
        assert_eq!(h.spec.axes[1].series.len(), 3);

        // 2: Trajectory with arrows & endpoints
        let tx = PyList::new(py, [0.0_f64, 0.5, 1.0, 1.5, 2.0]).unwrap();
        let ty = PyList::new(py, [0.0_f64, 0.8, 1.0, 0.6, 0.1]).unwrap();
        let pos = PyList::new(py, [0.25_f64, 0.75]).unwrap();
        h.add_trajectory(
            2,
            tx.as_any(),
            ty.as_any(),
            Some("#2b5b84"),
            1.6,
            "-",
            0.9,
            3,
            Some(pos.as_any()),
            7.0,
            true,
            true,
            Some("Orbit".into()),
            None,
        )
        .unwrap();
        assert_eq!(h.spec.axes[2].patches.len(), 2);
        assert_eq!(h.spec.axes[2].series.len(), 3);

        let svg = h.to_svg(py).unwrap();
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Sink"));
        assert!(svg.contains("Saddle"));
        assert!(svg.contains("Fold"));

        let pdf = h.to_pdf(py, true).unwrap();
        assert!(pdf.as_bytes().starts_with(b"%PDF-"));
    });
}

#[test]
fn pyo3_fortran_transpose_extract_2d_f64_preserves_row_major_order() {
    Python::initialize();
    Python::attach(|py| {
        let np = py.import("numpy").expect("numpy available");
        for dtype in ["float64", "float32", "int64", "int32"] {
            // C-order [[1, 2, 3], [4, 5, 6]] transposed -> F-order [[1, 4], [2, 5], [3, 6]]
            let base = np
                .call_method1("array", (vec![vec![1, 2, 3], vec![4, 5, 6]], dtype))
                .unwrap();
            let transposed = base.getattr("T").unwrap();
            let (data, nrows, ncols) =
                crate::numpy_extract::extract_2d_f64(&transposed).expect("extract .T");
            assert_eq!((nrows, ncols), (3, 2), "dtype={dtype}");
            assert_eq!(
                data,
                vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0],
                "F-contiguous .T array scrambled for dtype={dtype}"
            );
        }
    });
}
