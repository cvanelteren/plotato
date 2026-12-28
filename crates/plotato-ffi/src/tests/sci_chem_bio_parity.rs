use super::*;

#[test]
fn ffi_full_sci_proj_chem_and_bio_parity_roundtrip() {
    // Figure 1: Scientific projections (5) + Chemistry (4)
    let fig1 = plotato_figure_new(3, 3, 14.0, 11.0, 96.0);
    assert!(!fig1.is_null());

    // 0: Stereonet grid + small circle
    let schmidt = cstr("schmidt");
    assert_eq!(
        unsafe { plotato_add_stereonet_grid(fig1, 0, schmidt.as_ptr(), 15.0, 1) },
        0
    );
    assert_eq!(
        unsafe {
            plotato_add_stereonet_small_circle(
                fig1,
                0,
                120.0,
                40.0,
                20.0,
                schmidt.as_ptr(),
                ptr::null(),
                1.5,
            )
        },
        0
    );

    // 1: IPF triangle
    let dirs = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0];
    let il0 = cstr("G1");
    let il1 = cstr("G2");
    let il2 = cstr("G3");
    let il3 = cstr("G4");
    let il_ptrs = [il0.as_ptr(), il1.as_ptr(), il2.as_ptr(), il3.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_ipf_triangle(
                fig1,
                1,
                dirs.as_ptr(),
                4,
                ptr::null(),
                1,
                1,
                ptr::null(),
                36.0,
                il_ptrs.as_ptr(),
            )
        },
        0
    );

    // 2: Poincare grid + geodesics + nodes
    assert_eq!(unsafe { plotato_add_poincare_grid(fig1, 2, 1, 0, 0) }, 0);
    let p_edges = [-0.4, 0.0, 0.4, 0.3, 0.4, 0.3, -0.2, -0.5];
    assert_eq!(
        unsafe {
            plotato_add_poincare_geodesics(
                fig1,
                2,
                p_edges.as_ptr(),
                2,
                ptr::null(),
                1.3,
                0.85,
                ptr::null(),
            )
        },
        0
    );
    let pnx = [-0.4, 0.4, -0.2];
    let pny = [0.0, 0.3, -0.5];
    let pn0 = cstr("Root");
    let pn1 = cstr("LeafA");
    let pn2 = cstr("LeafB");
    let pn_ptrs = [pn0.as_ptr(), pn1.as_ptr(), pn2.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_poincare_nodes(
                fig1,
                2,
                pnx.as_ptr(),
                pny.as_ptr(),
                3,
                pn_ptrs.as_ptr(),
                ptr::null(),
                40.0,
                1,
                ptr::null(),
            )
        },
        0
    );

    // 3: Quaternary frame + line
    assert_eq!(
        unsafe {
            plotato_add_quaternary_frame(
                fig1,
                3,
                -45.0,
                20.0,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
            )
        },
        0
    );
    let qa = [0.7, 0.4, 0.1];
    let qb = [0.1, 0.3, 0.5];
    let qc = [0.1, 0.2, 0.2];
    let qd = [0.1, 0.1, 0.2];
    assert_eq!(
        unsafe {
            plotato_add_quaternary_line(
                fig1,
                3,
                qa.as_ptr(),
                qb.as_ptr(),
                qc.as_ptr(),
                qd.as_ptr(),
                3,
                f64::NAN,
                f64::NAN,
                ptr::null(),
                1.8,
                ptr::null(),
            )
        },
        0
    );

    // 4: Energy diagram (JSON)
    let energy_json = cstr(
        r##"{
          "pathways": [
            {
              "name": "Uncatalyzed",
              "color": "#2b5b84",
              "states": [
                {"label": "R", "energy": 0.0},
                {"label": "TS1", "energy": 22.0, "is_transition_state": true},
                {"label": "P", "energy": -6.0}
              ]
            }
          ],
          "brackets": [{"from_state": 0, "to_state": 1, "pathway": 0}],
          "connector_style": "smooth",
          "show_zero_line": true
        }"##,
    );
    assert_eq!(
        unsafe { plotato_add_energy_diagram(fig1, 4, energy_json.as_ptr()) },
        0
    );
    let loc_ur = cstr("upper right");
    assert_eq!(unsafe { plotato_add_legend(fig1, 4, loc_ur.as_ptr()) }, 0);

    // 5: MS Mirror
    let qmz = [55.05, 91.05, 119.08, 150.10];
    let qi = [30.0, 100.0, 45.0, 20.0];
    let rmz = [55.05, 91.06, 105.07, 150.10];
    let ri = [28.0, 95.0, 50.0, 18.0];
    assert_eq!(
        unsafe {
            plotato_add_ms_mirror(
                fig1,
                5,
                qmz.as_ptr(),
                qi.as_ptr(),
                4,
                rmz.as_ptr(),
                ri.as_ptr(),
                4,
                0.02,
                1,
                1,
                ptr::null(),
                ptr::null(),
            )
        },
        0
    );

    // 6 & 7: Bode magnitude & phase
    let freqs = [0.1, 1.0, 10.0, 100.0, 1000.0];
    let bzr = [100.0, 95.0, 60.0, 20.0, 10.0];
    let bzi = [-5.0, -25.0, -45.0, -20.0, -2.0];
    assert_eq!(
        unsafe {
            plotato_add_bode_magnitude(
                fig1,
                6,
                freqs.as_ptr(),
                bzr.as_ptr(),
                bzi.as_ptr(),
                5,
                ptr::null(),
                1.6,
                ptr::null(),
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            plotato_add_bode_phase(
                fig1,
                7,
                freqs.as_ptr(),
                bzr.as_ptr(),
                bzi.as_ptr(),
                5,
                1,
                1,
                ptr::null(),
                1.6,
                ptr::null(),
            )
        },
        0
    );

    // 8: Dendrogram + cluster order
    let cl_data = [
        0.0, 0.1, 0.2, //
        0.1, 0.0, 0.1, //
        5.0, 5.1, 4.9, //
        5.2, 4.9, 5.1, //
    ];
    let mut leaf_order = [0usize; 4];
    assert_eq!(
        unsafe {
            plotato_hierarchical_cluster_order(
                cl_data.as_ptr(),
                4,
                3,
                ptr::null(),
                ptr::null(),
                leaf_order.as_mut_ptr(),
            )
        },
        0
    );
    let mut leaf_order2 = [0usize; 4];
    assert_eq!(
        unsafe {
            plotato_add_dendrogram(
                fig1,
                8,
                cl_data.as_ptr(),
                4,
                3,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                1.2,
                leaf_order2.as_mut_ptr(),
            )
        },
        0
    );
    assert_eq!(leaf_order, leaf_order2);

    let svg1 = take_buffer_string(unsafe { plotato_render_svg(fig1) });
    assert!(svg1.contains("<svg"));
    assert!(svg1.contains("Root"));
    assert!(svg1.contains("Uncatalyzed"));

    // Figure 2: Biosciences & Clinical (remaining 11 functions)
    let fig2 = plotato_figure_new(4, 3, 15.0, 15.0, 96.0);
    assert!(!fig2.is_null());

    // 0: Risk table
    let rg0 = cstr("Control");
    let rg1 = cstr("Treated");
    let rg_ptrs = [rg0.as_ptr(), rg1.as_ptr()];
    let rtimes = [0.0, 6.0, 12.0];
    let rcounts = [50usize, 32, 18, 50, 44, 35];
    assert_eq!(
        unsafe {
            plotato_add_risk_table(
                fig2,
                0,
                rg_ptrs.as_ptr(),
                2,
                rtimes.as_ptr(),
                3,
                rcounts.as_ptr(),
                ptr::null(),
            )
        },
        0
    );

    // 1: Miami plot
    let mc1 = cstr("1");
    let mc2 = cstr("2");
    let mchrs = [mc1.as_ptr(), mc1.as_ptr(), mc2.as_ptr()];
    let mpos = [100.0, 400.0, 200.0];
    let mpt = [1e-9, 1e-3, 1e-6];
    let mpb = [1e-2, 1e-8, 1e-4];
    let tl = cstr("Trait A");
    let bl = cstr("Trait B");
    assert_eq!(
        unsafe {
            plotato_add_miami(
                fig2,
                1,
                mchrs.as_ptr(),
                mpos.as_ptr(),
                mpt.as_ptr(),
                ptr::null(),
                3,
                mchrs.as_ptr(),
                mpos.as_ptr(),
                mpb.as_ptr(),
                ptr::null(),
                3,
                f64::NAN,
                f64::NAN,
                tl.as_ptr(),
                bl.as_ptr(),
            )
        },
        0
    );

    // 2: scRNA dotplot
    let sg0 = cstr("T cells");
    let sg1 = cstr("B cells");
    let sg_ptrs = [sg0.as_ptr(), sg1.as_ptr()];
    let ge0 = cstr("CD3D");
    let ge1 = cstr("MS4A1");
    let ge_ptrs = [ge0.as_ptr(), ge1.as_ptr()];
    let pct = [85.0, 5.0, 8.0, 92.0];
    let expr = [2.4, 0.2, 0.3, 3.1];
    assert_eq!(
        unsafe {
            plotato_add_scrna_dotplot(
                fig2,
                2,
                sg_ptrs.as_ptr(),
                2,
                ge_ptrs.as_ptr(),
                2,
                pct.as_ptr(),
                expr.as_ptr(),
                ptr::null(),
                f64::NAN,
                f64::NAN,
                f64::NAN,
                f64::NAN,
                1,
                45.0,
            )
        },
        0
    );

    // 3, 4, 5: UpSet (all 3 panels)
    let us0 = cstr("Set A");
    let us1 = cstr("Set B");
    let us2 = cstr("Set C");
    let us_ptrs = [us0.as_ptr(), us1.as_ptr(), us2.as_ptr()];
    let masks = [1u64, 1, 2, 3, 3, 3, 5, 7, 7];
    assert_eq!(
        unsafe {
            plotato_add_upset(
                fig2,
                3,
                4,
                5,
                us_ptrs.as_ptr(),
                3,
                masks.as_ptr(),
                masks.len(),
                ptr::null(),
                1,
                0,
                1,
            )
        },
        0
    );

    // 6: Gene track (JSON)
    let gene_json = cstr(
        r#"{
          "name": "TP53",
          "strand": "+",
          "exons": [
            {"start": 100.0, "end": 220.0, "kind": "utr"},
            {"start": 220.0, "end": 420.0, "kind": "cds"},
            {"start": 650.0, "end": 880.0, "kind": "cds"}
          ],
          "coverage": {"positions": [100.0, 300.0, 500.0, 750.0], "depth": [4.0, 28.0, 2.0, 35.0]},
          "junctions": [{"start": 420.0, "end": 650.0, "count": 48}]
        }"#,
    );
    assert_eq!(
        unsafe { plotato_add_gene_track(fig2, 6, gene_json.as_ptr()) },
        0
    );

    // 7: Waterfall
    let wp0 = cstr("P1");
    let wp1 = cstr("P2");
    let wp2 = cstr("P3");
    let wp3 = cstr("P4");
    let wp_ptrs = [wp0.as_ptr(), wp1.as_ptr(), wp2.as_ptr(), wp3.as_ptr()];
    let wp_chg = [35.0, 5.0, -45.0, -100.0];
    assert_eq!(
        unsafe {
            plotato_add_waterfall(
                fig2,
                7,
                wp_ptrs.as_ptr(),
                wp_chg.as_ptr(),
                ptr::null(),
                4,
                1,
                20.0,
                -30.0,
                1,
                1,
            )
        },
        0
    );

    // 8: Swimmer (JSON)
    let swim_json = cstr(
        r#"{
          "patients": [
            {"patient_id": "P01", "duration": 14.0, "cohort": "Arm A", "ongoing": true, "events": [{"time": 3.0, "kind": "PR"}, {"time": 8.0, "kind": "CR"}]},
            {"patient_id": "P02", "duration": 9.5, "cohort": "Arm B", "ongoing": false, "events": [{"time": 7.0, "kind": "PD"}]}
          ]
        }"#,
    );
    assert_eq!(
        unsafe { plotato_add_swimmer(fig2, 8, swim_json.as_ptr()) },
        0
    );

    // 9: OncoPrint (JSON)
    let onco_json = cstr(
        r#"{
          "gene_names": ["TP53", "KRAS"],
          "sample_names": ["S1", "S2", "S3"],
          "alterations": [
            [["missense"], ["truncating", "amp"], []],
            [[], ["missense"], ["del"]]
          ]
        }"#,
    );
    assert_eq!(
        unsafe { plotato_add_oncoprint(fig2, 9, onco_json.as_ptr()) },
        0
    );

    // 10: Ramachandran
    let phi = [-60.0, -120.0, 55.0, 90.0];
    let psi = [-45.0, 130.0, 45.0, -140.0];
    let rl0 = cstr("ALA12");
    let rl1 = cstr("GLY34");
    let rl2 = cstr("VAL56");
    let rl3 = cstr("PRO78");
    let rl_ptrs = [rl0.as_ptr(), rl1.as_ptr(), rl2.as_ptr(), rl3.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_ramachandran(
                fig2,
                10,
                phi.as_ptr(),
                psi.as_ptr(),
                rl_ptrs.as_ptr(),
                4,
                1,
                1,
                1,
                1,
            )
        },
        0
    );

    // 11: Circos ideogram (JSON)
    let circos_json = cstr(
        r#"{
          "chromosomes": [
            {"name": "chr1", "length": 100.0},
            {"name": "chr2", "length": 80.0}
          ],
          "tracks": [
            {"kind": "scatter", "r_inner": 0.72, "r_outer": 0.85, "points": [{"chrom_idx": 0, "pos": 25.0, "value": 0.8}, {"chrom_idx": 1, "pos": 40.0, "value": 0.4}]}
          ],
          "ribbons": [
            {"src_chrom": "chr1", "src_start": 10.0, "src_end": 30.0, "dst_chrom": "chr2", "dst_start": 20.0, "dst_end": 45.0}
          ]
        }"#,
    );
    assert_eq!(
        unsafe { plotato_add_circos_ideogram(fig2, 11, circos_json.as_ptr()) },
        0
    );

    let svg2 = take_buffer_string(unsafe { plotato_render_svg(fig2) });
    assert!(svg2.contains("<svg"));
    assert!(svg2.contains("TP53"));
    assert!(svg2.contains("chr1"));

    // Figure 3: Cytometry gate + null-pointer safety checks
    let fig3 = plotato_figure_new(1, 1, 5.0, 4.0, 96.0);
    assert!(!fig3.is_null());
    let cx = [1.0, 2.0, 3.0, 4.0, 5.0, 8.0];
    let cy = [1.0, 2.5, 3.0, 3.5, 2.0, 8.0];
    let gx = [1.5, 5.5, 5.5, 1.5];
    let gy = [1.5, 1.5, 4.5, 4.5];
    let gname = cstr("CD4+ T");
    assert_eq!(
        unsafe {
            plotato_add_cytometry_gate(
                fig3,
                0,
                cx.as_ptr(),
                cy.as_ptr(),
                cx.len(),
                gx.as_ptr(),
                gy.as_ptr(),
                gx.len(),
                gname.as_ptr(),
                ptr::null(),
                0,
                0,
                0,
                1,
                1,
                ptr::null(),
            )
        },
        0
    );
    let svg3 = take_buffer_string(unsafe { plotato_render_svg(fig3) });
    assert!(svg3.contains("<svg"));
    assert!(svg3.contains("CD4+ T"));

    // Null-pointer & invalid JSON guards (must return -1 without panicking)
    assert_eq!(
        unsafe { plotato_add_energy_diagram(fig3, 0, ptr::null()) },
        -1
    );
    let bad_json = cstr("{bad json");
    assert_eq!(
        unsafe { plotato_add_swimmer(fig3, 0, bad_json.as_ptr()) },
        -1
    );
    assert_eq!(
        unsafe { plotato_add_gene_track(ptr::null_mut(), 0, gene_json.as_ptr()) },
        -1
    );
    assert_eq!(unsafe { plotato_add_oncoprint(fig3, 0, ptr::null()) }, -1);
    assert_eq!(
        unsafe { plotato_add_circos_ideogram(fig3, 0, bad_json.as_ptr()) },
        -1
    );
    assert_eq!(
        unsafe {
            plotato_add_stereonet_small_circle(
                ptr::null_mut(),
                0,
                0.0,
                0.0,
                10.0,
                ptr::null(),
                ptr::null(),
                1.0,
            )
        },
        -1
    );
    assert!(last_error_string().unwrap().contains("null"));

    unsafe {
        plotato_figure_free(fig1);
        plotato_figure_free(fig2);
        plotato_figure_free(fig3);
    }
}
