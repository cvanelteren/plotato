use std::ffi::CString;
use std::ptr;

use plotato_ffi::{
    PlotatoBuffer, plotato_add_bar, plotato_add_beeswarm, plotato_add_bode_magnitude,
    plotato_add_bode_phase, plotato_add_card, plotato_add_colorbar, plotato_add_contour,
    plotato_add_dendrogram, plotato_add_dose_response, plotato_add_energy_diagram,
    plotato_add_errorbar, plotato_add_fill_between, plotato_add_grouped_boxplot,
    plotato_add_grouped_violin, plotato_add_heatmap, plotato_add_hist, plotato_add_ipf_triangle,
    plotato_add_kaplan_meier, plotato_add_legend, plotato_add_line, plotato_add_manhattan,
    plotato_add_ms_mirror, plotato_add_phylo_tree, plotato_add_poincare_geodesics,
    plotato_add_poincare_grid, plotato_add_poincare_nodes, plotato_add_quaternary_line,
    plotato_add_raincloud, plotato_add_ridgeline, plotato_add_risk_table, plotato_add_scatter,
    plotato_add_seqlogo, plotato_add_skewt_grid, plotato_add_skewt_sounding,
    plotato_add_smith_grid, plotato_add_smith_impedance, plotato_add_stat_bracket,
    plotato_add_stereonet_grid, plotato_add_stereonet_planes, plotato_add_stereonet_poles,
    plotato_add_stereonet_small_circle, plotato_add_ternary_scatter, plotato_figure_free,
    plotato_figure_new, plotato_figure_to_json, plotato_format_axes, plotato_format_chem_formula,
    plotato_free_buffer, plotato_geo_projection_names, plotato_hierarchical_cluster_order,
    plotato_mann_whitney_u_pvalue, plotato_render_svg, plotato_set_axes_geo, plotato_set_ternary,
    plotato_welch_ttest_pvalue,
};

struct BufGuard(Option<PlotatoBuffer>);

impl BufGuard {
    fn new(buf: PlotatoBuffer) -> Self {
        Self(Some(buf))
    }

    fn as_str(&self) -> &str {
        let b = self.0.as_ref().expect("buffer active");
        assert!(!b.ptr.is_null() && b.len > 0);
        let bytes = unsafe { std::slice::from_raw_parts(b.ptr, b.len) };
        std::str::from_utf8(bytes).expect("FFI text buffer must be valid UTF-8")
    }
}

impl Drop for BufGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.0.take()
            && !buf.ptr.is_null()
        {
            unsafe { plotato_free_buffer(buf) };
        }
    }
}

fn assert_svg_geometry(buf: PlotatoBuffer, expected_needle: &str) {
    let g = BufGuard::new(buf);
    let s = g.as_str();
    assert!(s.starts_with("<svg") && s.trim_end().ends_with("</svg>"));
    assert!(s.contains("<path") || s.contains("<circle") || s.contains("<rect"));
    assert!(
        s.contains(expected_needle),
        "SVG missing {expected_needle:?}"
    );
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

#[test]
fn ffi_sci_chem_projections_and_extra_functions() {
    unsafe {
        let fig = plotato_figure_new(3, 4, 14.0, 10.0, 96.0);
        assert!(!fig.is_null());

        let blue = cstr("#2563eb");
        let red = cstr("#dc2626");
        let lbl = cstr("Series");

        {
            let chem = BufGuard::new(plotato_format_chem_formula(
                cstr("Fe^3+ + 3OH- -> Fe(OH)3").as_ptr(),
            ));
            let s = chem.as_str();
            assert!(
                s.contains("Fe") && s.contains("OH"),
                "unexpected formatted chem formula: {s:?}"
            );
        }
        {
            let projs = BufGuard::new(plotato_geo_projection_names());
            let s = projs.as_str();
            assert!(
                s.contains("robinson") && s.contains("mercator"),
                "expected geo projection names list, got: {s:?}"
            );
        }

        // Panel 0: Geo projection setter + error
        assert_eq!(
            plotato_set_axes_geo(fig, 0, cstr("robinson").as_ptr(), 0.0, 0.0),
            0
        );
        assert_eq!(
            plotato_set_axes_geo(fig, 0, cstr("invalid_proj_xyz").as_ptr(), 0.0, 0.0),
            -1
        );

        // Panel 1: Stereonet grid, planes, poles, small circle
        let wulff = cstr("wulff");
        assert_eq!(
            plotato_add_stereonet_grid(fig, 1, wulff.as_ptr(), 15.0, 1),
            0
        );
        let strikes = [30.0, 145.0];
        let dips = [45.0, 60.0];
        assert_eq!(
            plotato_add_stereonet_planes(
                fig,
                1,
                strikes.as_ptr(),
                dips.as_ptr(),
                2,
                wulff.as_ptr(),
                blue.as_ptr(),
                1.2,
            ),
            0
        );
        assert_eq!(
            plotato_add_stereonet_poles(
                fig,
                1,
                strikes.as_ptr(),
                dips.as_ptr(),
                2,
                wulff.as_ptr(),
                red.as_ptr(),
                24.0,
            ),
            0
        );
        assert_eq!(
            plotato_add_stereonet_small_circle(
                fig,
                1,
                45.0,
                30.0,
                20.0,
                wulff.as_ptr(),
                blue.as_ptr(),
                1.0,
            ),
            0
        );

        // Panel 2: Smith chart grid & impedance
        assert_eq!(plotato_add_smith_grid(fig, 2, 1, 1), 0);
        let r_ohms = [25.0, 50.0, 100.0];
        let x_ohms = [-25.0, 0.0, 50.0];
        assert_eq!(
            plotato_add_smith_impedance(
                fig,
                2,
                r_ohms.as_ptr(),
                x_ohms.as_ptr(),
                3,
                50.0,
                blue.as_ptr(),
                1.2,
                lbl.as_ptr(),
            ),
            0
        );

        // Panel 3: Skew-T grid & sounding
        assert_eq!(
            plotato_add_skewt_grid(fig, 3, 100.0, 1050.0, -40.0, 40.0),
            0
        );
        let pres = [1000.0, 850.0, 700.0, 500.0, 300.0];
        let temp = [25.0, 15.0, 5.0, -15.0, -40.0];
        let dewp = [18.0, 10.0, -2.0, -25.0, -50.0];
        assert_eq!(
            plotato_add_skewt_sounding(
                fig,
                3,
                pres.as_ptr(),
                temp.as_ptr(),
                dewp.as_ptr(),
                5,
                1,
                1,
            ),
            0
        );

        // Panel 4: Poincare disk grid, geodesics, nodes
        assert_eq!(plotato_add_poincare_grid(fig, 4, 1, 3, 7), 0);
        let edges_xy = [0.2, 0.1, 0.6, -0.2, -0.3, 0.4, 0.4, 0.2];
        assert_eq!(
            plotato_add_poincare_geodesics(
                fig,
                4,
                edges_xy.as_ptr(),
                2,
                blue.as_ptr(),
                1.0,
                0.8,
                lbl.as_ptr(),
            ),
            0
        );
        let nx = [0.2, -0.3];
        let ny = [0.1, 0.4];
        let n1 = cstr("N1");
        let n2 = cstr("N2");
        let nlbls = [n1.as_ptr(), n2.as_ptr()];
        assert_eq!(
            plotato_add_poincare_nodes(
                fig,
                4,
                nx.as_ptr(),
                ny.as_ptr(),
                2,
                nlbls.as_ptr(),
                red.as_ptr(),
                28.0,
                1,
                lbl.as_ptr(),
            ),
            0
        );

        // Panel 5: IPF triangle
        let dirs_xyz = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];
        let ipf_lbls = [cstr("A"), cstr("B"), cstr("C")];
        let ipf_ptrs = [
            ipf_lbls[0].as_ptr(),
            ipf_lbls[1].as_ptr(),
            ipf_lbls[2].as_ptr(),
        ];
        assert_eq!(
            plotato_add_ipf_triangle(
                fig,
                5,
                dirs_xyz.as_ptr(),
                3,
                cstr("wulff").as_ptr(),
                1,
                1,
                ptr::null(),
                24.0,
                ipf_ptrs.as_ptr(),
            ),
            0
        );

        // Panel 6: Quaternary line
        let qa = [0.5, 0.3, 0.1];
        let qb = [0.2, 0.3, 0.4];
        let qc = [0.2, 0.2, 0.3];
        let qd = [0.1, 0.2, 0.2];
        assert_eq!(
            plotato_add_quaternary_line(
                fig,
                6,
                qa.as_ptr(),
                qb.as_ptr(),
                qc.as_ptr(),
                qd.as_ptr(),
                3,
                f64::NAN,
                f64::NAN,
                blue.as_ptr(),
                1.3,
                lbl.as_ptr(),
            ),
            0
        );

        // Panel 7: Energy diagram (JSON) + invalid JSON error path
        let energy_json = cstr(
            r#"{
                "pathways": [{
                    "label": "Catalyzed",
                    "states": [
                        {"label": "R", "energy": 0.0},
                        {"label": "TS", "energy": 18.5, "is_ts": true},
                        {"label": "P", "energy": -6.2}
                    ]
                }],
                "units": "kcal/mol",
                "show_barriers": true
            }"#,
        );
        assert_eq!(plotato_add_energy_diagram(fig, 7, energy_json.as_ptr()), 0);
        assert_eq!(plotato_add_energy_diagram(fig, 7, ptr::null()), -1);

        // Panel 8: MS mirror
        let mz_t = [50.0, 100.0, 150.0];
        let in_t = [40.0, 100.0, 65.0];
        let mz_b = [50.0, 100.0, 180.0];
        let in_b = [35.0, 95.0, 50.0];
        assert_eq!(
            plotato_add_ms_mirror(
                fig,
                8,
                mz_t.as_ptr(),
                in_t.as_ptr(),
                3,
                mz_b.as_ptr(),
                in_b.as_ptr(),
                3,
                0.5,
                1,
                1,
                cstr("Exp").as_ptr(),
                cstr("Ref").as_ptr(),
            ),
            0
        );

        // Panels 9 & 10: Bode magnitude & phase (frequencies, z_real, z_imag)
        let freq = [1.0, 10.0, 100.0, 1000.0];
        let zr = [100.0, 70.0, 20.0, 5.0];
        let zi = [-10.0, -50.0, -40.0, -15.0];
        assert_eq!(
            plotato_add_bode_magnitude(
                fig,
                9,
                freq.as_ptr(),
                zr.as_ptr(),
                zi.as_ptr(),
                4,
                blue.as_ptr(),
                1.2,
                lbl.as_ptr(),
            ),
            0
        );
        assert_eq!(
            plotato_add_bode_phase(
                fig,
                10,
                freq.as_ptr(),
                zr.as_ptr(),
                zi.as_ptr(),
                4,
                1,
                1,
                red.as_ptr(),
                1.2,
                lbl.as_ptr(),
            ),
            0
        );

        assert_svg_geometry(plotato_render_svg(fig), "kcal/mol");
        plotato_figure_free(fig);
    }
}

#[test]
fn ffi_bio_survival_genomics_and_series_extra() {
    unsafe {
        let a = [1.0, 1.2, 1.4, 1.1, 1.3];
        let b = [4.0, 4.3, 4.1, 4.5, 4.2];
        let pw = plotato_welch_ttest_pvalue(a.as_ptr(), 5, b.as_ptr(), 5);
        assert!(pw.is_finite() && pw < 0.01);
        let pmw = plotato_mann_whitney_u_pvalue(a.as_ptr(), 5, b.as_ptr(), 5);
        assert!(pmw.is_finite() && pmw < 0.05);
        assert!(plotato_welch_ttest_pvalue(ptr::null(), 5, b.as_ptr(), 5).is_nan());

        let mat = [0.0, 0.1, 5.0, 5.2, 0.2, 0.0, 5.1, 5.3, 5.0, 5.1, 0.0, 0.1];
        let mut order = [0usize; 3];
        assert_eq!(
            plotato_hierarchical_cluster_order(
                mat.as_ptr(),
                3,
                4,
                cstr("euclidean").as_ptr(),
                cstr("average").as_ptr(),
                order.as_mut_ptr(),
            ),
            0
        );

        let fig = plotato_figure_new(4, 4, 16.0, 12.0, 96.0);
        assert!(!fig.is_null());

        let g1 = cstr("Control");
        let g2 = cstr("Treated");
        let glbls = [g1.as_ptr(), g2.as_ptr()];

        // Panel 0: Kaplan-Meier
        let km_t = [1.0, 2.0, 4.0, 6.0, 2.0, 5.0, 8.0, 10.0];
        let km_e = [1i32, 0, 1, 1, 1, 0, 1, 0];
        let km_lens = [4usize, 4usize];
        assert_eq!(
            plotato_add_kaplan_meier(
                fig,
                0,
                km_t.as_ptr(),
                km_e.as_ptr(),
                km_lens.as_ptr(),
                glbls.as_ptr(),
                2,
                1,
                1,
                1,
                1,
            ),
            0
        );

        // Panel 1: Risk table
        let rt_times = [0.0, 3.0, 6.0, 9.0];
        let rt_counts = [10usize, 8, 5, 2, 10, 9, 7, 4];
        let c_b = cstr("#2563eb");
        let c_r = cstr("#dc2626");
        let rt_cols = [c_b.as_ptr(), c_r.as_ptr()];
        assert_eq!(
            plotato_add_risk_table(
                fig,
                1,
                glbls.as_ptr(),
                2,
                rt_times.as_ptr(),
                4,
                rt_counts.as_ptr(),
                rt_cols.as_ptr(),
            ),
            0
        );

        // Panel 2: Dose-response
        let doses = [0.01, 0.1, 1.0, 10.0, 100.0, 0.01, 0.1, 1.0, 10.0, 100.0];
        let resps = [98.0, 90.0, 55.0, 15.0, 5.0, 95.0, 80.0, 40.0, 10.0, 3.0];
        let dr_lens = [5usize, 5usize];
        assert_eq!(
            plotato_add_dose_response(
                fig,
                2,
                doses.as_ptr(),
                resps.as_ptr(),
                dr_lens.as_ptr(),
                glbls.as_ptr(),
                2,
                1,
                1,
            ),
            0
        );

        // Panel 3: Manhattan
        let ch1 = cstr("1");
        let ch2 = cstr("2");
        let m_ch = [ch1.as_ptr(), ch1.as_ptr(), ch2.as_ptr(), ch2.as_ptr()];
        let m_pos = [1e6, 2e6, 1e6, 3e6];
        let m_pv = [1e-2, 1e-9, 1e-4, 2e-6];
        assert_eq!(
            plotato_add_manhattan(
                fig,
                3,
                m_ch.as_ptr(),
                m_pos.as_ptr(),
                m_pv.as_ptr(),
                4,
                5e-8,
                1e-5
            ),
            0
        );

        // Panel 4: Phylo tree
        assert_eq!(
            plotato_add_phylo_tree(
                fig,
                4,
                cstr("((A:0.2,B:0.3)95:0.4,(C:0.5,D:0.1)88:0.3);").as_ptr(),
                cstr("rectangular").as_ptr(),
                1,
                1,
            ),
            0
        );

        // Panel 5: Sequence logo (PWM: 4 columns for DNA x 3 positions)
        let pwm = [
            0.7, 0.1, 0.1, 0.1, // pos 0
            0.1, 0.7, 0.1, 0.1, // pos 1
            0.1, 0.1, 0.7, 0.1, // pos 2
        ];
        assert_eq!(
            plotato_add_seqlogo(fig, 5, pwm.as_ptr(), 3, cstr("dna").as_ptr(), 50),
            0
        );

        // Panel 6: Dendrogram
        let mut dend_order = [0usize; 3];
        assert_eq!(
            plotato_add_dendrogram(
                fig,
                6,
                mat.as_ptr(),
                3,
                4,
                cstr("euclidean").as_ptr(),
                cstr("average").as_ptr(),
                cstr("top").as_ptr(),
                cstr("#334155").as_ptr(),
                1.0,
                dend_order.as_mut_ptr(),
            ),
            0
        );

        // Panel 7: Bar + Stat bracket + FillBetween + ErrorBar
        let x3 = [0.0, 1.0, 2.0];
        let y3 = [2.0, 5.0, 3.0];
        let ylo = [1.5, 4.2, 2.4];
        let yerr = [0.3, 0.4, 0.25];
        assert_eq!(
            plotato_add_bar(
                fig,
                7,
                x3.as_ptr(),
                y3.as_ptr(),
                3,
                0.6,
                g1.as_ptr(),
                ptr::null()
            ),
            0
        );
        assert_eq!(
            plotato_add_stat_bracket(fig, 7, 0.0, 1.0, 5.6, ptr::null(), 0.002),
            0
        );
        assert_eq!(
            plotato_add_fill_between(
                fig,
                7,
                x3.as_ptr(),
                ylo.as_ptr(),
                y3.as_ptr(),
                3,
                ptr::null(),
                cstr("#93c5fd").as_ptr(),
                0.3,
            ),
            0
        );
        assert_eq!(
            plotato_add_errorbar(
                fig,
                7,
                x3.as_ptr(),
                y3.as_ptr(),
                yerr.as_ptr(),
                3,
                g2.as_ptr(),
                ptr::null(),
                1.2,
            ),
            0
        );

        // Panel 8: Hist + Heatmap + Contour + Colorbar
        let vals = [1.0, 1.5, 2.0, 2.2, 2.8, 3.5, 4.0, 4.2];
        assert_eq!(
            plotato_add_hist(
                fig,
                8,
                vals.as_ptr(),
                vals.len(),
                5,
                0,
                g1.as_ptr(),
                ptr::null()
            ),
            0
        );
        let z4 = [0.0, 0.5, 0.3, 1.0];
        assert_eq!(
            plotato_add_heatmap(fig, 9, z4.as_ptr(), 2, 2, cstr("Viridis").as_ptr()),
            0
        );
        let cx = [0.0, 1.0];
        let c_lvls = [0.2, 0.5, 0.8];
        assert_eq!(
            plotato_add_contour(
                fig,
                9,
                cx.as_ptr(),
                cx.as_ptr(),
                z4.as_ptr(),
                2,
                2,
                c_lvls.as_ptr(),
                c_lvls.len(),
                1,
                cstr("both").as_ptr(),
                cstr("Plasma").as_ptr(),
                0.7,
            ),
            0
        );
        assert_eq!(
            plotato_add_colorbar(
                fig,
                9,
                cstr("right").as_ptr(),
                cstr("Viridis").as_ptr(),
                0.0,
                1.0,
                cstr("Val").as_ptr(),
            ),
            0
        );

        // Panels 10..15: ffi_series/extra.rs (ternary, card, beeswarm, grouped_boxplot, grouped_violin, raincloud, ridgeline)
        assert_eq!(
            plotato_set_ternary(
                fig,
                10,
                100.0,
                5,
                cstr("Top").as_ptr(),
                cstr("Left").as_ptr(),
                cstr("Right").as_ptr(),
            ),
            0
        );
        let tt = [60.0, 20.0, 30.0];
        let tl = [20.0, 50.0, 30.0];
        let tr = [20.0, 30.0, 40.0];
        assert_eq!(
            plotato_add_ternary_scatter(
                fig,
                10,
                tt.as_ptr(),
                tl.as_ptr(),
                tr.as_ptr(),
                3,
                c_b.as_ptr(),
                24.0
            ),
            0
        );
        assert_eq!(
            plotato_add_card(
                fig,
                11,
                0.1,
                0.1,
                0.8,
                0.8,
                cstr("KPI").as_ptr(),
                cstr("98.5% accuracy").as_ptr(),
                c_b.as_ptr(),
            ),
            0
        );
        let g_lens = [4usize, 4usize];
        assert_eq!(
            plotato_add_beeswarm(
                fig,
                12,
                vals.as_ptr(),
                g_lens.as_ptr(),
                glbls.as_ptr(),
                2,
                0.4,
                18.0,
                0
            ),
            0
        );
        let cell_vals = [1.0, 2.0, 3.0, 2.0, 3.0, 4.0, 1.5, 2.5, 3.5, 2.5, 3.5, 4.5];
        let cell_lens = [3usize, 3, 3, 3];
        assert_eq!(
            plotato_add_grouped_boxplot(
                fig,
                13,
                glbls.as_ptr(),
                2,
                glbls.as_ptr(),
                2,
                cell_vals.as_ptr(),
                cell_lens.as_ptr(),
                0.7,
                0,
            ),
            0
        );
        assert_eq!(
            plotato_add_grouped_violin(
                fig,
                13,
                glbls.as_ptr(),
                2,
                glbls.as_ptr(),
                2,
                cell_vals.as_ptr(),
                cell_lens.as_ptr(),
                0.7,
                0,
            ),
            0
        );
        assert_eq!(
            plotato_add_raincloud(
                fig,
                14,
                vals.as_ptr(),
                g_lens.as_ptr(),
                glbls.as_ptr(),
                2,
                1,
                0.6,
                1,
                1,
                1
            ),
            0
        );
        assert_eq!(
            plotato_add_ridgeline(
                fig,
                15,
                vals.as_ptr(),
                g_lens.as_ptr(),
                glbls.as_ptr(),
                2,
                0.5,
                0.0,
                1,
                cstr("Viridis").as_ptr(),
            ),
            0
        );
        assert_eq!(
            plotato_add_line(
                fig,
                11,
                x3.as_ptr(),
                y3.as_ptr(),
                3,
                g1.as_ptr(),
                ptr::null(),
                1.2
            ),
            0
        );
        assert_eq!(
            plotato_add_scatter(
                fig,
                11,
                x3.as_ptr(),
                y3.as_ptr(),
                3,
                24.0,
                g2.as_ptr(),
                ptr::null()
            ),
            0
        );
        assert_eq!(
            plotato_format_axes(
                fig,
                11,
                cstr("Panel 11").as_ptr(),
                cstr("X").as_ptr(),
                cstr("Y").as_ptr()
            ),
            0
        );
        assert_eq!(plotato_add_legend(fig, 11, cstr("upper right").as_ptr()), 0);

        {
            let js = BufGuard::new(plotato_figure_to_json(fig));
            let parsed: serde_json::Value =
                serde_json::from_str(js.as_str()).expect("figure JSON must parse cleanly");
            let axes = parsed["axes"].as_array().expect("figure JSON axes array");
            assert_eq!(axes.len(), 16);
            assert_eq!(axes[11]["config"]["title"].as_str(), Some("Panel 11"));
            assert!(!axes[7]["series"].as_array().unwrap().is_empty());
        }

        assert_svg_geometry(plotato_render_svg(fig), "Panel 11");
        plotato_figure_free(fig);
    }
}
