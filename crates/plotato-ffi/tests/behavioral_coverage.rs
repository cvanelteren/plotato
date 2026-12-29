use std::ffi::{CStr, CString};
use std::ptr;

use plotato_ffi::{
    PlotatoBuffer, plotato_add_adjusted_labels, plotato_add_arrhenius, plotato_add_circos_ideogram,
    plotato_add_cyclic_voltammetry, plotato_add_cytometry_gate, plotato_add_gene_track,
    plotato_add_ir_spectrum, plotato_add_line, plotato_add_miami, plotato_add_molecule2d_preset,
    plotato_add_nmr_spectrum, plotato_add_nyquist, plotato_add_oncoprint,
    plotato_add_quaternary_frame, plotato_add_quaternary_scatter, plotato_add_ramachandran,
    plotato_add_scrna_dotplot, plotato_add_swimmer, plotato_add_tie_line, plotato_add_upset,
    plotato_add_upset_bars, plotato_add_upset_matrix, plotato_add_upset_set_sizes,
    plotato_add_waterfall, plotato_apply_journal_preset, plotato_configure_broken_axes,
    plotato_figure_free, plotato_figure_new, plotato_free_buffer, plotato_last_error,
    plotato_render_embed_html, plotato_render_html, plotato_render_pdf, plotato_render_png_cpu,
    plotato_render_svg, plotato_render_tiff_cpu,
};

struct BufGuard(Option<PlotatoBuffer>);

impl BufGuard {
    fn new(buf: PlotatoBuffer) -> Self {
        Self(Some(buf))
    }

    fn as_bytes(&self) -> &[u8] {
        let b = self.0.as_ref().expect("buffer active");
        assert!(!b.ptr.is_null() && b.len > 0);
        unsafe { std::slice::from_raw_parts(b.ptr, b.len) }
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

fn assert_svg_buf(buf: PlotatoBuffer, expected_text: &str) {
    let g = BufGuard::new(buf);
    let s = std::str::from_utf8(g.as_bytes()).expect("SVG buffer must be UTF-8");
    assert!(
        s.starts_with("<svg") && s.trim_end().ends_with("</svg>"),
        "expected valid <svg>...</svg> document"
    );
    assert!(
        s.contains("<path")
            || s.contains("<circle")
            || s.contains("<rect")
            || s.contains("<polygon"),
        "SVG must contain real rendered geometry elements"
    );
    assert!(
        s.contains(expected_text),
        "expected SVG to contain {expected_text:?}"
    );
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

unsafe fn last_err_string() -> Option<String> {
    let p = plotato_last_error();
    if p.is_null() {
        None
    } else {
        Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
    }
}

#[test]
fn ffi_bio_cohort_miami_scrna_upset_and_gene_track_happy_and_error_paths() {
    unsafe {
        let fig = plotato_figure_new(2, 4, 12.0, 6.0, 96.0);
        assert!(!fig.is_null());

        // 1. Miami plot
        let c1 = cstr("1");
        let c2 = cstr("2");
        let l1 = cstr("GENE1");
        let l2 = cstr("GENE2");
        let chroms = [c1.as_ptr(), c1.as_ptr(), c2.as_ptr(), c2.as_ptr()];
        let labels = [l1.as_ptr(), l2.as_ptr(), l1.as_ptr(), l2.as_ptr()];
        let pos = [1e6, 2e6, 1.5e6, 3e6];
        let pvals_t = [1e-2, 1e-9, 5e-4, 2e-6];
        let pvals_b = [2e-3, 3e-7, 1e-8, 5e-2];
        let top_lbl = cstr("Trait A");
        let bot_lbl = cstr("Trait B");
        assert_eq!(
            plotato_add_miami(
                fig,
                0,
                chroms.as_ptr(),
                pos.as_ptr(),
                pvals_t.as_ptr(),
                labels.as_ptr(),
                4,
                chroms.as_ptr(),
                pos.as_ptr(),
                pvals_b.as_ptr(),
                labels.as_ptr(),
                4,
                5e-8,
                1e-5,
                top_lbl.as_ptr(),
                bot_lbl.as_ptr(),
            ),
            0
        );
        // Error boundary: infinite threshold and null pointer
        assert_eq!(
            plotato_add_miami(
                fig,
                0,
                ptr::null(),
                pos.as_ptr(),
                pvals_t.as_ptr(),
                ptr::null(),
                4,
                chroms.as_ptr(),
                pos.as_ptr(),
                pvals_b.as_ptr(),
                ptr::null(),
                4,
                f64::INFINITY,
                1e-5,
                ptr::null(),
                ptr::null(),
            ),
            -1
        );
        assert!(last_err_string().is_some());

        // 2. scRNA dotplot
        let g1 = cstr("T-cell");
        let g2 = cstr("B-cell");
        let gn1 = cstr("CD3D");
        let gn2 = cstr("MS4A1");
        let groups = [g1.as_ptr(), g2.as_ptr()];
        let genes = [gn1.as_ptr(), gn2.as_ptr()];
        let pct = [85.0, 5.0, 10.0, 90.0];
        let expr = [2.4, 0.2, 0.3, 3.1];
        let cmap = cstr("Viridis");
        assert_eq!(
            plotato_add_scrna_dotplot(
                fig,
                1,
                groups.as_ptr(),
                2,
                genes.as_ptr(),
                2,
                pct.as_ptr(),
                expr.as_ptr(),
                cmap.as_ptr(),
                0.0,
                3.5,
                10.0,
                80.0,
                1,
                45.0,
            ),
            0
        );
        assert_eq!(
            plotato_add_scrna_dotplot(
                fig,
                1,
                ptr::null(),
                2,
                genes.as_ptr(),
                2,
                pct.as_ptr(),
                expr.as_ptr(),
                cmap.as_ptr(),
                0.0,
                3.5,
                10.0,
                80.0,
                1,
                45.0,
            ),
            -1
        );

        // 3. UpSet (3-panel combo + individual panels + sort modes)
        let s1 = cstr("SetA");
        let s2 = cstr("SetB");
        let s3 = cstr("SetC");
        let set_names = [s1.as_ptr(), s2.as_ptr(), s3.as_ptr()];
        let masks: [u64; 8] = [0b001, 0b011, 0b111, 0b010, 0b101, 0b011, 0b001, 0b110];
        let sort_freq = cstr("frequency");
        let sort_deg = cstr("degree");
        assert_eq!(
            plotato_add_upset(
                fig,
                2,
                3,
                4,
                set_names.as_ptr(),
                3,
                masks.as_ptr(),
                masks.len(),
                sort_freq.as_ptr(),
                1,
                6,
                1,
            ),
            0
        );
        assert_eq!(
            plotato_add_upset_bars(
                fig,
                5,
                set_names.as_ptr(),
                3,
                masks.as_ptr(),
                masks.len(),
                sort_deg.as_ptr(),
                1,
                6,
                1,
            ),
            0
        );
        assert_eq!(
            plotato_add_upset_matrix(
                fig,
                6,
                set_names.as_ptr(),
                3,
                masks.as_ptr(),
                masks.len(),
                sort_freq.as_ptr(),
                1,
                6,
                0,
            ),
            0
        );
        assert_eq!(
            plotato_add_upset_set_sizes(
                fig,
                7,
                set_names.as_ptr(),
                3,
                masks.as_ptr(),
                masks.len(),
                sort_freq.as_ptr(),
                1,
                6,
                1,
            ),
            0
        );

        // 4. Gene track with exons, coverage, and splice junctions (plus invalid JSON check)
        let gene_json = cstr(
            r#"{
                "name": "TP53",
                "strand": "+",
                "exons": [
                    {"start": 100, "end": 220, "kind": "utr"},
                    {"start": 220, "end": 420, "kind": "cds"},
                    {"start": 600, "end": 850, "kind": "cds"}
                ],
                "coverage": {"positions": [100, 300, 500, 700, 850], "depth": [5, 42, 4, 38, 12]},
                "junctions": [{"start": 420, "end": 600, "count": 24}]
            }"#,
        );
        assert_eq!(plotato_add_gene_track(fig, 0, gene_json.as_ptr()), 0);
        let bad_gene = cstr(r#"{"name": "MissingExons"}"#);
        assert_eq!(plotato_add_gene_track(fig, 0, bad_gene.as_ptr()), -1);

        assert_svg_buf(plotato_render_svg(fig), "TP53");
        plotato_figure_free(fig);
    }
}

#[test]
fn ffi_bio_extra_waterfall_swimmer_oncoprint_ramachandran_circos_and_cytometry() {
    unsafe {
        let fig = plotato_figure_new(2, 3, 12.0, 8.0, 96.0);
        assert!(!fig.is_null());

        // 1. Waterfall
        let p1 = cstr("P1");
        let p2 = cstr("P2");
        let p3 = cstr("P3");
        let r1 = cstr("PR");
        let r2 = cstr("SD");
        let r3 = cstr("PD");
        let pids = [p1.as_ptr(), p2.as_ptr(), p3.as_ptr()];
        let resps = [r1.as_ptr(), r2.as_ptr(), r3.as_ptr()];
        let pcts = [-45.0, 5.0, 32.0];
        assert_eq!(
            plotato_add_waterfall(
                fig,
                0,
                pids.as_ptr(),
                pcts.as_ptr(),
                resps.as_ptr(),
                3,
                1,
                20.0,
                -30.0,
                1,
                1,
            ),
            0
        );
        assert_eq!(
            plotato_add_waterfall(
                fig,
                0,
                ptr::null(),
                pcts.as_ptr(),
                ptr::null(),
                3,
                1,
                20.0,
                -30.0,
                1,
                1,
            ),
            -1
        );

        // 2. Swimmer
        let swim_json = cstr(
            r#"{
                "sort_by_duration": true,
                "bar_height": 0.65,
                "show_patient_labels": true,
                "show_legend": true,
                "time_unit": "months",
                "patients": [
                    {"patient_id": "PT-01", "start_time": 0, "duration": 14.5, "cohort": "Arm A", "ongoing": true, "events": [{"time": 3.0, "kind": "PR", "label": "Response"}]},
                    {"patient_id": "PT-02", "start_time": 0, "duration": 8.0, "cohort": "Arm B", "ongoing": false, "events": [{"time": 6.5, "kind": "PD"}]}
                ]
            }"#,
        );
        assert_eq!(plotato_add_swimmer(fig, 1, swim_json.as_ptr()), 0);
        assert_eq!(plotato_add_swimmer(fig, 1, ptr::null()), -1);

        // 3. OncoPrint
        let onco_json = cstr(
            r#"{
                "gene_names": ["TP53", "KRAS"],
                "sample_names": ["S1", "S2", "S3"],
                "alterations": [
                    [["missense"], ["truncating"], []],
                    [[], ["amplification", "missense"], ["deletion"]]
                ],
                "sort_genes": true,
                "sort_samples": true,
                "show_pct": true,
                "show_legend": true
            }"#,
        );
        assert_eq!(plotato_add_oncoprint(fig, 2, onco_json.as_ptr()), 0);
        let bad_onco = cstr(r#"{"gene_names": []}"#);
        assert_eq!(plotato_add_oncoprint(fig, 2, bad_onco.as_ptr()), -1);

        // 4. Ramachandran
        let phi = [-62.0, -125.0, 58.0, 120.0];
        let psi = [-42.0, 132.0, 40.0, -120.0];
        let r_a = cstr("ALA1");
        let r_b = cstr("VAL2");
        let r_c = cstr("GLY3");
        let r_d = cstr("PRO4");
        let rlbls = [r_a.as_ptr(), r_b.as_ptr(), r_c.as_ptr(), r_d.as_ptr()];
        assert_eq!(
            plotato_add_ramachandran(
                fig,
                3,
                phi.as_ptr(),
                psi.as_ptr(),
                rlbls.as_ptr(),
                4,
                1,
                1,
                1,
                1
            ),
            0
        );

        // 5. Circos ideogram with bands, line/bar/scatter tracks, and synteny ribbons
        let circos_json = cstr(
            r##"{
                "chromosomes": [
                    {"name": "chr1", "length": 100, "color": "#3b82f6", "bands": [{"start": 0, "end": 40, "name": "p1", "color": "#93c5fd"}]},
                    {"name": "chr2", "length": 80, "color": "#10b981"}
                ],
                "tracks": [
                    {
                        "kind": "line",
                        "r_inner": 0.65,
                        "r_outer": 0.80,
                        "color": "#1d4ed8",
                        "points": [
                            {"chrom": "chr1", "pos": 10, "value": 0.2},
                            {"chrom": "chr1", "pos": 50, "value": 0.8},
                            {"chrom": "chr1", "pos": 90, "value": 0.4}
                        ]
                    },
                    {
                        "kind": "bar",
                        "r_inner": 0.48,
                        "r_outer": 0.62,
                        "color": "#059669",
                        "points": [
                            {"chrom_idx": 1, "pos": 15, "value": 0.5},
                            {"chrom_idx": 1, "pos": 45, "value": 0.9},
                            {"chrom_idx": 1, "pos": 70, "value": 0.3}
                        ]
                    }
                ],
                "ribbons": [
                    {"src_chrom": "chr1", "src_start": 10, "src_end": 30, "dst_chrom": "chr2", "dst_start": 20, "dst_end": 45, "color": "#f59e0b", "alpha": 0.5}
                ]
            }"##,
        );
        assert_eq!(plotato_add_circos_ideogram(fig, 4, circos_json.as_ptr()), 0);

        // 6. Cytometry gate (polygon gate with points)
        let gx = [1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 3.5];
        let gy = [1.2, 2.5, 3.1, 2.8, 4.5, 2.7, 3.2];
        let poly_x = [1.5, 4.2, 4.2, 1.5];
        let poly_y = [1.8, 1.8, 3.8, 3.8];
        let gate_lbl = cstr("CD4+");
        let gate_col = cstr("#dc2626");
        let mode_scatter = cstr("scatter");
        assert_eq!(
            plotato_add_cytometry_gate(
                fig,
                5,
                gx.as_ptr(),
                gy.as_ptr(),
                gx.len(),
                poly_x.as_ptr(),
                poly_y.as_ptr(),
                poly_x.len(),
                gate_lbl.as_ptr(),
                mode_scatter.as_ptr(),
                1,
                1,
                1,
                0,
                0,
                gate_col.as_ptr(),
            ),
            0
        );

        assert_svg_buf(plotato_render_svg(fig), "CD4+");
        plotato_figure_free(fig);
    }
}

#[test]
fn ffi_chem_spectro_broken_axes_journal_export_and_adjusted_labels() {
    unsafe {
        let fig = plotato_figure_new(2, 4, 12.0, 6.0, 96.0);
        assert!(!fig.is_null());

        let blue = cstr("#2563eb");
        let lbl = cstr("Spec");
        let benz = cstr("benzene");
        let a_lbl = cstr("alpha");
        let b_lbl = cstr("beta");

        // Quaternary frame + scatter
        assert_eq!(
            plotato_add_quaternary_frame(
                fig,
                0,
                f64::NAN,
                f64::NAN,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
            ),
            0
        );
        let qa = [0.4, 0.2];
        let qb = [0.3, 0.3];
        let qc = [0.2, 0.3];
        let qd = [0.1, 0.2];
        assert_eq!(
            plotato_add_quaternary_scatter(
                fig,
                0,
                qa.as_ptr(),
                qb.as_ptr(),
                qc.as_ptr(),
                qd.as_ptr(),
                2,
                f64::NAN,
                f64::NAN,
                blue.as_ptr(),
                28.0,
                lbl.as_ptr(),
            ),
            0
        );

        // NMR, IR, CV, Nyquist, Arrhenius, Tie-line, Molecule2D
        let ppm = [1.0, 2.5, 4.0, 7.2, 9.0];
        let inten = [0.1, 0.9, 0.2, 1.0, 0.15];
        assert_eq!(
            plotato_add_nmr_spectrum(
                fig,
                1,
                ppm.as_ptr(),
                inten.as_ptr(),
                5,
                1,
                1,
                blue.as_ptr(),
                1.2,
                lbl.as_ptr(),
            ),
            0
        );
        let wn = [4000.0, 3300.0, 1710.0, 1200.0, 600.0];
        let tr = [95.0, 35.0, 20.0, 80.0, 90.0];
        assert_eq!(
            plotato_add_ir_spectrum(
                fig,
                2,
                wn.as_ptr(),
                tr.as_ptr(),
                5,
                1,
                1,
                blue.as_ptr(),
                1.2,
                lbl.as_ptr(),
            ),
            0
        );
        let pot = [-0.4, -0.1, 0.2, 0.5, 0.2, -0.1, -0.4];
        let cur = [-0.2, 0.1, 0.8, 0.3, -0.1, -0.7, -0.2];
        assert_eq!(
            plotato_add_cyclic_voltammetry(
                fig,
                3,
                pot.as_ptr(),
                cur.as_ptr(),
                7,
                1,
                1,
                blue.as_ptr(),
                1.2,
                lbl.as_ptr(),
            ),
            0
        );
        let zr = [10.0, 20.0, 40.0, 70.0, 100.0];
        let zi = [-2.0, -25.0, -45.0, -28.0, -5.0];
        assert_eq!(
            plotato_add_nyquist(
                fig,
                4,
                zr.as_ptr(),
                zi.as_ptr(),
                5,
                1,
                blue.as_ptr(),
                24.0,
                lbl.as_ptr(),
            ),
            0
        );
        let tk = [280.0, 300.0, 320.0, 340.0];
        let kk = [0.01, 0.04, 0.14, 0.45];
        assert_eq!(
            plotato_add_arrhenius(
                fig,
                5,
                tk.as_ptr(),
                kk.as_ptr(),
                4,
                0,
                1,
                1,
                blue.as_ptr(),
                lbl.as_ptr(),
            ),
            0
        );
        assert_eq!(
            plotato_add_tie_line(
                fig,
                6,
                0.2,
                0.8,
                450.0,
                0.45,
                a_lbl.as_ptr(),
                b_lbl.as_ptr(),
                1
            ),
            0
        );
        assert_eq!(
            plotato_add_molecule2d_preset(fig, 7, benz.as_ptr(), 0.2, 0.2, 0.6, 0.6),
            0
        );

        // Broken axes + journal preset + adjusted labels + all render exports
        let broken_fig = plotato_figure_new(1, 2, 6.0, 3.0, 96.0);
        let x0 = [0.0, 1.0, 2.0];
        let y0 = [1.0, 2.0, 1.5];
        assert_eq!(
            plotato_add_line(
                broken_fig,
                0,
                x0.as_ptr(),
                y0.as_ptr(),
                3,
                lbl.as_ptr(),
                blue.as_ptr(),
                1.2
            ),
            0
        );
        assert_eq!(
            plotato_add_line(
                broken_fig,
                1,
                x0.as_ptr(),
                y0.as_ptr(),
                3,
                lbl.as_ptr(),
                blue.as_ptr(),
                1.2
            ),
            0
        );
        let ax_ids = [0u32, 1u32];
        let seg_lo = [0.0, 10.0];
        let seg_hi = [2.0, 15.0];
        assert_eq!(
            plotato_configure_broken_axes(
                broken_fig,
                ax_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                6.0,
                1,
            ),
            0
        );
        let nat = cstr("nature");
        assert_eq!(
            plotato_apply_journal_preset(broken_fig, nat.as_ptr(), 1.0, 0.0),
            0
        );
        let bad_j = cstr("unknown_journal");
        assert_eq!(
            plotato_apply_journal_preset(broken_fig, bad_j.as_ptr(), 1.0, 0.0),
            -1
        );

        let lx = [0.5, 1.0, 1.5];
        let ly = [1.2, 1.8, 1.6];
        let l_a = cstr("PtA");
        let l_b = cstr("PtB");
        let l_c = cstr("PtC");
        let lptrs = [l_a.as_ptr(), l_b.as_ptr(), l_c.as_ptr()];
        assert_eq!(
            plotato_add_adjusted_labels(
                broken_fig,
                0,
                lx.as_ptr(),
                ly.as_ptr(),
                lptrs.as_ptr(),
                3,
                ptr::null(),
                ptr::null(),
                0,
                2.0,
                3.0,
                40,
                1,
                blue.as_ptr(),
                0.8,
                4.0,
                8.0,
                ptr::null(),
                0,
                1,
            ),
            0
        );

        // Render and validate binary/text structure across SVG, PDF, PNG CPU, TIFF CPU, HTML, Embed HTML.
        assert_svg_buf(plotato_render_svg(broken_fig), "PtA");
        {
            let pdf = BufGuard::new(plotato_render_pdf(broken_fig));
            let b = pdf.as_bytes();
            assert!(
                b.starts_with(b"%PDF-1.")
                    && b.windows(5).any(|w| w == b"/Page")
                    && b.windows(9).any(|w| w == b"/Contents")
                    && b.windows(5).any(|w| w == b"%%EOF"),
                "PDF FFI buffer must contain valid PDF header, /Page, /Contents, and %%EOF"
            );
        }
        {
            let png = BufGuard::new(plotato_render_png_cpu(broken_fig, 72.0));
            let b = png.as_bytes();
            assert!(b.len() > 64 && b.starts_with(b"\x89PNG\r\n\x1a\n") && &b[12..16] == b"IHDR");
            let w = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
            let h = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
            assert!(w >= 100 && h >= 50 && b.windows(4).any(|x| x == b"IDAT"));
        }
        {
            let tiff = BufGuard::new(plotato_render_tiff_cpu(
                broken_fig,
                72.0,
                ptr::null(),
                false,
            ));
            let b = tiff.as_bytes();
            assert!(b.len() > 500 && (b.starts_with(b"II*\0") || b.starts_with(b"MM\0*")));
        }
        {
            let html = BufGuard::new(plotato_render_html(broken_fig));
            let s = std::str::from_utf8(html.as_bytes()).expect("HTML UTF-8");
            assert!(
                s.contains("<svg")
                    && s.contains("<path")
                    && s.contains("application/json")
                    && s.contains("__plotatoInitEmbed")
            );
        }
        {
            let emb = BufGuard::new(plotato_render_embed_html(broken_fig));
            let s = std::str::from_utf8(emb.as_bytes()).expect("embed HTML UTF-8");
            assert!(
                s.contains("plotato-embed")
                    && s.contains("<svg")
                    && s.contains("application/json")
                    && s.contains("__plotatoInitEmbed")
            );
        }

        // Null figure pointer checks return empty buffer and set last_error.
        let null_svg = plotato_render_svg(ptr::null());
        assert!(null_svg.ptr.is_null());
        assert!(last_err_string().is_some());

        plotato_figure_free(broken_fig);
        plotato_figure_free(fig);
    }
}
