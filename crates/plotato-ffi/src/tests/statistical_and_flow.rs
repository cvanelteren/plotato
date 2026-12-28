use super::*;

#[test]
fn categorical_beeswarm_and_grouped_box_violin_c_abi_roundtrip() {
    let fig = plotato_figure_new(1, 3, 10.5, 3.6, 120.0);
    assert!(!fig.is_null());

    // Subplot 0: Beeswarm
    let swarm_vals = [1.0, 1.05, 1.1, 1.5, 2.0, 2.02, 2.1, 2.6];
    let swarm_lens = [4usize, 4usize];
    let g0 = cstr("Ctrl");
    let g1 = cstr("Treated");
    let g_ptrs = [g0.as_ptr(), g1.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_beeswarm(
                fig,
                0,
                swarm_vals.as_ptr(),
                swarm_lens.as_ptr(),
                g_ptrs.as_ptr(),
                2,
                0.72,
                24.0,
                0,
            )
        },
        0
    );

    // Subplot 1 & 2: Grouped boxplot & grouped violin (2 categories x 2 hues)
    let c0 = cstr("Baseline");
    let c1 = cstr("Followup");
    let cat_ptrs = [c0.as_ptr(), c1.as_ptr()];
    let h0 = cstr("Cohort A");
    let h1 = cstr("Cohort B");
    let hue_ptrs = [h0.as_ptr(), h1.as_ptr()];
    let cell_vals = [
        1.0, 1.5, 2.0, 2.5, // h0, c0
        2.0, 2.4, 2.9, 3.3, // h0, c1
        1.3, 1.8, 2.3, 2.8, // h1, c0
        2.3, 2.8, 3.4, 3.9, // h1, c1
    ];
    let cell_lens = [4usize, 4, 4, 4];

    assert_eq!(
        unsafe {
            plotato_add_grouped_boxplot(
                fig,
                1,
                cat_ptrs.as_ptr(),
                2,
                hue_ptrs.as_ptr(),
                2,
                cell_vals.as_ptr(),
                cell_lens.as_ptr(),
                0.78,
                0,
            )
        },
        0
    );
    let loc = cstr("upper left");
    assert_eq!(unsafe { plotato_add_legend(fig, 1, loc.as_ptr()) }, 0);

    assert_eq!(
        unsafe {
            plotato_add_grouped_violin(
                fig,
                2,
                cat_ptrs.as_ptr(),
                2,
                hue_ptrs.as_ptr(),
                2,
                cell_vals.as_ptr(),
                cell_lens.as_ptr(),
                0.80,
                1,
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("Ctrl"));
    assert!(svg.contains("Treated"));
    assert!(svg.contains("Baseline"));
    assert!(svg.contains("Cohort A"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn treemap_sankey_and_curved_quiver_c_abi_roundtrip() {
    let fig = plotato_figure_new(1, 3, 12.0, 4.0, 120.0);
    assert!(!fig.is_null());

    // 0: Treemap
    let l0 = cstr("Compute");
    let l1 = cstr("Storage");
    let l2 = cstr("Network");
    let lbl_ptrs = [l0.as_ptr(), l1.as_ptr(), l2.as_ptr()];
    let vals = [55.0, 30.0, 15.0];
    assert_eq!(
        unsafe {
            plotato_add_treemap(
                fig,
                0,
                lbl_ptrs.as_ptr(),
                vals.as_ptr(),
                vals.len(),
                0.015,
                1,
            )
        },
        0
    );

    // 1: Sankey
    let s0 = cstr("Budget");
    let s1 = cstr("Budget");
    let s2 = cstr("R&D");
    let t0 = cstr("R&D");
    let t1 = cstr("Ops");
    let t2 = cstr("Launch");
    let src_ptrs = [s0.as_ptr(), s1.as_ptr(), s2.as_ptr()];
    let dst_ptrs = [t0.as_ptr(), t1.as_ptr(), t2.as_ptr()];
    let flow_vals = [6.0, 4.0, 6.0];
    assert_eq!(
        unsafe {
            plotato_add_sankey(
                fig,
                1,
                src_ptrs.as_ptr(),
                dst_ptrs.as_ptr(),
                flow_vals.as_ptr(),
                flow_vals.len(),
                0.0,
                -1.0,
                0.0,
                1,
            )
        },
        0
    );

    // 2: Curved quiver
    let n = 8usize;
    let xg: Vec<f64> = (0..n)
        .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
        .collect();
    let yg = xg.clone();
    let mut u = vec![0.0; n * n];
    let mut v = vec![0.0; n * n];
    for r in 0..n {
        for c in 0..n {
            u[r * n + c] = -yg[r];
            v[r * n + c] = xg[c];
        }
    }
    let cmap = cstr("Viridis");
    assert_eq!(
        unsafe {
            plotato_add_curved_quiver(
                fig,
                2,
                xg.as_ptr(),
                n,
                yg.as_ptr(),
                n,
                u.as_ptr(),
                v.as_ptr(),
                1.0,
                cmap.as_ptr(),
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Compute"));
    assert!(svg.contains("Budget"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    // Cycle rejection sets last error cleanly
    let ca = cstr("A");
    let cb = cstr("B");
    let cyc_src = [ca.as_ptr(), cb.as_ptr()];
    let cyc_dst = [cb.as_ptr(), ca.as_ptr()];
    let cyc_val = [1.0, 1.0];
    assert_ne!(
        unsafe {
            plotato_add_sankey(
                fig,
                1,
                cyc_src.as_ptr(),
                cyc_dst.as_ptr(),
                cyc_val.as_ptr(),
                2,
                0.0,
                -1.0,
                0.0,
                0,
            )
        },
        0
    );
    assert!(
        last_error_string()
            .unwrap()
            .contains("directed acyclic graph")
    );

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn raincloud_and_ridgeline_c_abi_roundtrip_and_error_guards() {
    let fig = plotato_figure_new(1, 2, 10.0, 4.2, 120.0);
    assert!(!fig.is_null());

    let vals = [
        -1.0, -0.5, 0.0, 0.2, 0.6, 1.1, // Group 0
        0.5, 1.0, 1.3, 1.8, 2.2, 2.5, 2.9, // Group 1
        1.8, 2.1, 2.6, 3.0, 3.4, // Group 2
    ];
    let lens = [6usize, 7usize, 5usize];
    let l0 = cstr("Alpha");
    let l1 = cstr("Beta");
    let l2 = cstr("Gamma");
    let lbl_ptrs = [l0.as_ptr(), l1.as_ptr(), l2.as_ptr()];

    // 0: Raincloud
    assert_eq!(
        unsafe {
            plotato_add_raincloud(
                fig,
                0,
                vals.as_ptr(),
                lens.as_ptr(),
                lbl_ptrs.as_ptr(),
                lens.len(),
                1,
                0.38,
                1,
                1,
                1,
            )
        },
        0
    );

    // 1: Ridgeline
    let cmap = cstr("Viridis");
    assert_eq!(
        unsafe {
            plotato_add_ridgeline(
                fig,
                1,
                vals.as_ptr(),
                lens.as_ptr(),
                lbl_ptrs.as_ptr(),
                lens.len(),
                1.5,
                0.0,
                1,
                cmap.as_ptr(),
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Alpha"));
    assert!(svg.contains("Gamma"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 100.0) });
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Error guards: null pointers, NaN width/overlap, invalid colormap, length overflow
    assert_ne!(
        unsafe {
            plotato_add_raincloud(
                ptr::null_mut(),
                0,
                vals.as_ptr(),
                lens.as_ptr(),
                ptr::null(),
                lens.len(),
                1,
                0.38,
                1,
                0,
                1,
            )
        },
        0
    );
    assert!(last_error_string().unwrap().contains("null"));

    assert_ne!(
        unsafe {
            plotato_add_raincloud(
                fig,
                0,
                vals.as_ptr(),
                lens.as_ptr(),
                ptr::null(),
                lens.len(),
                1,
                f64::NAN,
                1,
                0,
                1,
            )
        },
        0
    );

    let bad_cmap = cstr("NoSuchColormapXYZ");
    assert_ne!(
        unsafe {
            plotato_add_ridgeline(
                fig,
                1,
                vals.as_ptr(),
                lens.as_ptr(),
                ptr::null(),
                lens.len(),
                1.5,
                0.0,
                0,
                bad_cmap.as_ptr(),
            )
        },
        0
    );
    assert!(last_error_string().is_some());

    let overflow_lens = [usize::MAX, 1usize];
    assert_ne!(
        unsafe {
            plotato_add_ridgeline(
                fig,
                1,
                vals.as_ptr(),
                overflow_lens.as_ptr(),
                ptr::null(),
                overflow_lens.len(),
                1.5,
                0.0,
                0,
                ptr::null(),
            )
        },
        0
    );
    assert!(last_error_string().unwrap().contains("overflow"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn stat_pub_plots_c_abi_roundtrip() {
    let fig = plotato_figure_new(2, 2, 10.0, 8.0, 120.0);
    assert!(!fig.is_null());

    // 0: Volcano
    let fc = [-2.4, -1.3, 0.2, 1.5, 2.9];
    let pvals = [1e-5, 0.01, 0.4, 0.02, 1e-7];
    let g0 = cstr("GENE_A");
    let g1 = cstr("GENE_B");
    let g2 = cstr("GENE_C");
    let g3 = cstr("GENE_D");
    let g4 = cstr("GENE_E");
    let gene_ptrs = [
        g0.as_ptr(),
        g1.as_ptr(),
        g2.as_ptr(),
        g3.as_ptr(),
        g4.as_ptr(),
    ];
    assert_eq!(
        unsafe {
            plotato_add_volcano(
                fig,
                0,
                fc.as_ptr(),
                pvals.as_ptr(),
                gene_ptrs.as_ptr(),
                fc.len(),
                1.0,
                0.05,
                3,
            )
        },
        0
    );
    let loc = cstr("upper left");
    assert_eq!(unsafe { plotato_add_legend(fig, 0, loc.as_ptr()) }, 0);

    // 1: Bland-Altman (top-right)
    let m1 = [10.0, 12.2, 14.5, 16.8, 19.0, 21.4];
    let m2 = [9.7, 11.9, 14.2, 16.2, 18.6, 20.9];
    assert_eq!(
        unsafe { plotato_add_bland_altman(fig, 1, m1.as_ptr(), m2.as_ptr(), m1.len(), 1.96, 1) },
        0
    );

    // 2: Forest (bottom-left so study yticklabels sit on the outer left edge)
    let s0 = cstr("Trial 1");
    let s1 = cstr("Trial 2");
    let s2 = cstr("Trial 3");
    let study_ptrs = [s0.as_ptr(), s1.as_ptr(), s2.as_ptr()];
    let ests = [1.42, 1.15, 1.60];
    let lows = [1.10, 0.90, 1.22];
    let highs = [1.74, 1.45, 2.08];
    let wts = [15.0, 25.0, 10.0];
    assert_eq!(
        unsafe {
            plotato_add_forest(
                fig,
                2,
                study_ptrs.as_ptr(),
                ests.as_ptr(),
                lows.as_ptr(),
                highs.as_ptr(),
                wts.as_ptr(),
                ests.len(),
                1.0,
                1,
            )
        },
        0
    );

    // 3: Q-Q Plot (bottom-right)
    let samples = [-1.9, -1.2, -0.7, -0.3, 0.0, 0.4, 0.8, 1.3, 1.8, 2.2];
    assert_eq!(
        unsafe { plotato_add_qqplot(fig, 3, samples.as_ptr(), samples.len(), 1, 0.95) },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("GENE_E"));
    assert!(svg.contains("Trial 1"));
    assert!(svg.contains("Theoretical Quantiles"));
    assert!(svg.contains("Mean:"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    // Error case: qqplot with < 2 samples sets last error cleanly
    let one = [1.0];
    assert_ne!(
        unsafe { plotato_add_qqplot(fig, 2, one.as_ptr(), 1, 1, 0.95) },
        0
    );
    assert!(last_error_string().unwrap().contains("at least 2"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn chord_parallel_coords_and_radar_c_abi_roundtrip() {
    let fig = plotato_figure_new(1, 3, 12.0, 4.0, 120.0);
    assert!(!fig.is_null());

    // 0: Chord diagram
    let c_mat = [
        0.0, 5.0, 2.0, //
        3.0, 0.0, 4.0, //
        1.0, 6.0, 0.0, //
    ];
    let n0 = cstr("Alpha");
    let n1 = cstr("Beta");
    let n2 = cstr("Gamma");
    let node_ptrs = [n0.as_ptr(), n1.as_ptr(), n2.as_ptr()];
    assert_eq!(
        unsafe { plotato_add_chord(fig, 0, c_mat.as_ptr(), 3, node_ptrs.as_ptr(), 1.5, 0.5) },
        0
    );

    // 1: Parallel coordinates
    let col0 = cstr("F1");
    let col1 = cstr("F2");
    let col2 = cstr("F3");
    let col_ptrs = [col0.as_ptr(), col1.as_ptr(), col2.as_ptr()];
    let rows_flat = [
        1.0, 10.0, 0.2, //
        2.0, 15.0, 0.4, //
        5.0, 30.0, 0.9, //
    ];
    let gids = [0usize, 0, 1];
    let g0 = cstr("Class A");
    let g1 = cstr("Class B");
    let glbl_ptrs = [g0.as_ptr(), g1.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_parallel_coords(
                fig,
                1,
                col_ptrs.as_ptr(),
                3,
                rows_flat.as_ptr(),
                3,
                gids.as_ptr(),
                glbl_ptrs.as_ptr(),
                2,
                1,
                1,
            )
        },
        0
    );
    let loc = cstr("upper right");
    assert_eq!(unsafe { plotato_add_legend(fig, 1, loc.as_ptr()) }, 0);

    // 2: Radar chart
    let a0 = cstr("Speed");
    let a1 = cstr("Power");
    let a2 = cstr("Range");
    let a3 = cstr("Cost");
    let ax_ptrs = [a0.as_ptr(), a1.as_ptr(), a2.as_ptr(), a3.as_ptr()];
    let s0 = cstr("Run 1");
    let s1 = cstr("Run 2");
    let ser_ptrs = [s0.as_ptr(), s1.as_ptr()];
    let radar_flat = [
        0.8, 0.6, 0.9, 0.7, //
        0.5, 0.9, 0.6, 0.85, //
    ];
    assert_eq!(
        unsafe {
            plotato_add_radar(
                fig,
                2,
                ax_ptrs.as_ptr(),
                4,
                ser_ptrs.as_ptr(),
                radar_flat.as_ptr(),
                2,
                4,
                0,
                0.25,
            )
        },
        0
    );
    assert_eq!(unsafe { plotato_add_legend(fig, 2, loc.as_ptr()) }, 0);

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Alpha"));
    assert!(svg.contains("F1"));
    assert!(svg.contains("Class A"));
    assert!(svg.contains("Speed"));
    assert!(svg.contains("Run 1"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    // Validation error check: radar with < 3 axes returns -1 and populates last error
    assert_ne!(
        unsafe {
            plotato_add_radar(
                fig,
                2,
                ax_ptrs.as_ptr(),
                2,
                ser_ptrs.as_ptr(),
                radar_flat.as_ptr(),
                1,
                4,
                0,
                0.25,
            )
        },
        0
    );
    assert!(last_error_string().unwrap().contains("at least 3 axes"));

    unsafe { plotato_figure_free(fig) };
}
