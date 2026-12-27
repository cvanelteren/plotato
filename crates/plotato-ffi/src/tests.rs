use super::*;

fn cstr(s: &str) -> CString {
    CString::new(s).expect("valid CString")
}

fn take_buffer_bytes(buf: PlotatoBuffer) -> Vec<u8> {
    assert!(!buf.ptr.is_null(), "expected non-null buffer");
    assert!(buf.len > 0, "expected non-empty buffer");
    let bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec();
    unsafe { plotato_free_buffer(buf) };
    bytes
}

fn take_buffer_string(buf: PlotatoBuffer) -> String {
    assert!(!buf.ptr.is_null(), "expected non-null buffer");
    assert!(buf.len > 0, "expected non-empty buffer");
    // Verify trailing NUL convenience byte for text buffers
    assert_eq!(unsafe { *buf.ptr.add(buf.len) }, 0);
    let s = String::from_utf8(unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec())
        .expect("valid UTF-8");
    unsafe { plotato_free_buffer(buf) };
    s
}

fn last_error_string() -> Option<String> {
    let p = plotato_last_error();
    if p.is_null() {
        None
    } else {
        Some(
            unsafe { CStr::from_ptr(p) }
                .to_str()
                .expect("UTF-8 error")
                .to_string(),
        )
    }
}

#[test]
fn full_c_abi_lifecycle_and_all_exporters() {
    let fig = plotato_figure_new(2, 2, 7.0, 5.0, 120.0);
    assert!(!fig.is_null());
    assert!(last_error_string().is_none());

    // Subplot 0: Line + Scatter + Legend
    let x_line = [0.0, 1.0, 2.0, 3.0, 4.0];
    let y_line = [0.5, 1.8, 1.2, 2.7, 2.4];
    let lbl_line = cstr("Signal");
    let col_line = cstr("#2b5b84");
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                x_line.as_ptr(),
                y_line.as_ptr(),
                x_line.len(),
                lbl_line.as_ptr(),
                col_line.as_ptr(),
                1.6,
            )
        },
        0
    );

    let x_sc = [0.5, 1.5, 2.5, 3.5];
    let y_sc = [1.0, 1.6, 2.0, 2.6];
    let lbl_sc = cstr("Samples");
    let col_sc = cstr("crimson");
    assert_eq!(
        unsafe {
            plotato_add_scatter(
                fig,
                0,
                x_sc.as_ptr(),
                y_sc.as_ptr(),
                x_sc.len(),
                28.0,
                lbl_sc.as_ptr(),
                col_sc.as_ptr(),
            )
        },
        0
    );
    let t0 = cstr("Line & Scatter");
    let xl0 = cstr("Time (s)");
    let yl0 = cstr("Amplitude");
    assert_eq!(
        unsafe { plotato_format_axes(fig, 0, t0.as_ptr(), xl0.as_ptr(), yl0.as_ptr()) },
        0
    );
    let loc0 = cstr("upper left");
    assert_eq!(unsafe { plotato_add_legend(fig, 0, loc0.as_ptr()) }, 0);

    // Subplot 1: Bar
    let x_bar = [0.0, 1.0, 2.0, 3.0];
    let h_bar = [2.4, 4.1, 3.3, 5.0];
    let lbl_bar = cstr("Counts");
    assert_eq!(
        unsafe {
            plotato_add_bar(
                fig,
                1,
                x_bar.as_ptr(),
                h_bar.as_ptr(),
                x_bar.len(),
                0.6,
                lbl_bar.as_ptr(),
                ptr::null(),
            )
        },
        0
    );
    let t1 = cstr("Bar Chart");
    assert_eq!(
        unsafe { plotato_format_axes(fig, 1, t1.as_ptr(), ptr::null(), ptr::null()) },
        0
    );

    // Subplot 2: Heatmap + Colorbar
    let z_grid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let cmap = cstr("Viridis");
    assert_eq!(
        unsafe { plotato_add_heatmap(fig, 2, z_grid.as_ptr(), 3, 3, cmap.as_ptr()) },
        0
    );
    let side = cstr("right");
    let cb_lbl = cstr("Intensity");
    assert_eq!(
        unsafe {
            plotato_add_colorbar(
                fig,
                2,
                side.as_ptr(),
                cmap.as_ptr(),
                0.0,
                8.0,
                cb_lbl.as_ptr(),
            )
        },
        0
    );

    // Subplot 3: Default color + default linewidth line
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                3,
                x_line.as_ptr(),
                y_line.as_ptr(),
                x_line.len(),
                ptr::null(),
                ptr::null(),
                0.0,
            )
        },
        0
    );

    // JSON round-trip
    let json = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
    assert!(json.contains("Line & Scatter"));
    let json_c = cstr(&json);
    let cloned = unsafe { plotato_figure_from_json(json_c.as_ptr()) };
    assert!(!cloned.is_null());
    assert!(last_error_string().is_none());

    // Export SVG
    let svg = take_buffer_string(unsafe { plotato_render_svg(cloned) });
    assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("Line &amp; Scatter"));

    // Export PNG
    let png = take_buffer_bytes(unsafe { plotato_render_png(cloned, 100.0) });
    assert!(png.len() > 200);
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    // Export PDF
    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(cloned) });
    assert!(pdf.len() > 200);
    assert!(pdf.starts_with(b"%PDF-"));

    // Export HTML
    let html = take_buffer_string(unsafe { plotato_render_html(cloned) });
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.contains("<svg "));

    // Export portable embed HTML fragment
    let embed = take_buffer_string(unsafe { plotato_render_embed_html(cloned) });
    assert!(
        embed
            .trim_start()
            .starts_with("<div class=\"plotato-embed\"")
    );
    assert!(!embed.to_ascii_lowercase().contains("<!doctype"));
    assert!(embed.contains("<svg "));
    assert!(embed.contains("data-mp-action=\"download-png\""));

    let null_embed = unsafe { plotato_render_embed_html(ptr::null()) };
    assert!(null_embed.ptr.is_null());
    assert_eq!(null_embed.len, 0);
    assert!(last_error_string().unwrap().contains("null"));
    unsafe { plotato_free_buffer(null_embed) };

    unsafe {
        plotato_figure_free(cloned);
        plotato_figure_free(fig);
    }
}

#[test]
fn null_pointer_and_invalid_argument_error_handling() {
    // Invalid grid dimensions
    assert!(plotato_figure_new(0, 1, 0.0, 0.0, 0.0).is_null());
    assert!(last_error_string().unwrap().contains("nrows"));

    // Invalid half-specified figure size
    assert!(plotato_figure_new(1, 1, 5.0, 0.0, 150.0).is_null());
    assert!(last_error_string().unwrap().contains("width_in"));

    // Null JSON input
    assert!(unsafe { plotato_figure_from_json(ptr::null()) }.is_null());
    assert!(last_error_string().unwrap().contains("null"));

    // Malformed JSON input
    let bad_json = cstr("{invalid");
    assert!(unsafe { plotato_figure_from_json(bad_json.as_ptr()) }.is_null());
    assert!(last_error_string().unwrap().contains("JSON"));

    // Null figure handle on mutators & renderers
    let x = [0.0, 1.0];
    let y = [1.0, 2.0];
    assert_ne!(
        unsafe {
            plotato_add_line(
                ptr::null_mut(),
                0,
                x.as_ptr(),
                y.as_ptr(),
                2,
                ptr::null(),
                ptr::null(),
                1.0,
            )
        },
        0
    );
    assert!(last_error_string().unwrap().contains("null"));

    let empty_svg = unsafe { plotato_render_svg(ptr::null()) };
    assert!(empty_svg.ptr.is_null());
    assert_eq!(empty_svg.len, 0);
    assert!(last_error_string().unwrap().contains("null"));
    // Freeing empty/null buffer and null figure are safe no-ops
    unsafe {
        plotato_free_buffer(empty_svg);
        plotato_figure_free(ptr::null_mut());
    }

    // Valid figure with invalid axes index, null data pointer, bad colormap, bad location
    let fig = plotato_figure_new(1, 1, 0.0, 0.0, 0.0);
    assert!(!fig.is_null());

    assert_ne!(
        unsafe {
            plotato_add_line(
                fig,
                99,
                x.as_ptr(),
                y.as_ptr(),
                2,
                ptr::null(),
                ptr::null(),
                1.0,
            )
        },
        0
    );
    assert!(last_error_string().unwrap().contains("unknown axes"));

    assert_ne!(
        unsafe {
            plotato_add_scatter(
                fig,
                0,
                ptr::null(),
                y.as_ptr(),
                2,
                16.0,
                ptr::null(),
                ptr::null(),
            )
        },
        0
    );
    assert!(last_error_string().unwrap().contains("null pointer"));

    let bad_cmap = cstr("NotARealCmap");
    assert_ne!(
        unsafe { plotato_add_heatmap(fig, 0, x.as_ptr(), 1, 2, bad_cmap.as_ptr()) },
        0
    );
    assert!(last_error_string().is_some());

    let bad_loc = cstr("somewhere_nowhere");
    assert_ne!(unsafe { plotato_add_legend(fig, 0, bad_loc.as_ptr()) }, 0);
    assert!(
        last_error_string()
            .unwrap()
            .contains("unknown legend location")
    );

    let bad_side = cstr("diagonal");
    assert_ne!(
        unsafe {
            plotato_add_colorbar(
                fig,
                0,
                bad_side.as_ptr(),
                ptr::null(),
                0.0,
                1.0,
                ptr::null(),
            )
        },
        0
    );
    assert!(
        last_error_string()
            .unwrap()
            .contains("unknown colorbar side")
    );

    let bad_png = unsafe { plotato_render_png(fig, -10.0) };
    assert!(bad_png.ptr.is_null());
    assert!(last_error_string().unwrap().contains("invalid dpi"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ternary_and_card_c_abi_roundtrip() {
    let fig = plotato_figure_new(1, 2, 8.0, 4.0, 120.0);
    assert!(!fig.is_null());

    let tl = cstr("Clay (%)");
    let ll = cstr("Silt (%)");
    let rl = cstr("Sand (%)");
    assert_eq!(
        unsafe { plotato_set_ternary(fig, 0, 100.0, 5, tl.as_ptr(), ll.as_ptr(), rl.as_ptr()) },
        0
    );

    let t = [70.0, 30.0, 20.0];
    let l = [20.0, 50.0, 20.0];
    let r = [10.0, 20.0, 60.0];
    let col = cstr("#e8a355");
    assert_eq!(
        unsafe {
            plotato_add_ternary_scatter(
                fig,
                0,
                t.as_ptr(),
                l.as_ptr(),
                r.as_ptr(),
                t.len(),
                col.as_ptr(),
                28.0,
            )
        },
        0
    );

    let card_title = cstr("Simplex Note");
    let card_body = cstr("Rendered natively from C ABI.");
    let card_accent = cstr("#2b5b84");
    assert_eq!(
        unsafe {
            plotato_add_card(
                fig,
                1,
                0.1,
                0.2,
                0.8,
                0.5,
                card_title.as_ptr(),
                card_body.as_ptr(),
                card_accent.as_ptr(),
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Clay (%)"));
    assert!(svg.contains("Simplex Note"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn figure_new_rejects_huge_and_overflowing_grids() {
    // u32 multiplication overflow
    assert!(plotato_figure_new(u32::MAX, 2, 0.0, 0.0, 0.0).is_null());
    let err = last_error_string().expect("overflow error");
    assert!(err.contains("overflow"), "unexpected error: {err}");

    // Exceeds MAX_SUBPLOTS without overflowing u32
    assert!(plotato_figure_new(200, 200, 0.0, 0.0, 0.0).is_null());
    let err = last_error_string().expect("cap error");
    assert!(err.contains("exceeds maximum"), "unexpected error: {err}");
}

#[test]
fn copy_f64_slice_handles_zero_len_null_huge_and_unaligned() {
    // Zero-length slice with null pointer is valid and returns empty Vec
    let empty = unsafe { copy_f64_slice(ptr::null(), 0, "empty") }.unwrap();
    assert!(empty.is_empty());

    // Non-zero length with null pointer is rejected
    let null_err = unsafe { copy_f64_slice(ptr::null(), 4, "null_data") }.unwrap_err();
    assert!(null_err.contains("null pointer"));

    // Length above MAX_F64_SLICE_LEN is rejected before dereferencing
    let dummy = 1.0_f64;
    let huge_err =
        unsafe { copy_f64_slice(&dummy as *const f64, MAX_F64_SLICE_LEN + 1, "huge") }.unwrap_err();
    assert!(huge_err.contains("exceeds maximum"));

    // Unaligned pointer is safely copied via ptr::read_unaligned
    let expected = [1.25_f64, -2.5_f64, 3.75_f64, std::f64::consts::PI];
    let mut raw = vec![0u8; 1 + expected.len() * std::mem::size_of::<f64>()];
    for (i, &v) in expected.iter().enumerate() {
        let offset = 1 + i * std::mem::size_of::<f64>();
        raw[offset..offset + 8].copy_from_slice(&v.to_ne_bytes());
    }
    let unaligned_ptr = unsafe { raw.as_ptr().add(1) } as *const f64;
    assert!(
        !unaligned_ptr.is_aligned(),
        "test setup must use an unaligned f64 pointer"
    );
    let copied = unsafe { copy_f64_slice(unaligned_ptr, expected.len(), "unaligned") }.unwrap();
    assert_eq!(copied, expected);
}

#[test]
fn zero_length_series_and_buffer_free_guards() {
    // Zero-length slices with NULL data pointers succeed via C ABI
    let fig = plotato_figure_new(1, 1, 0.0, 0.0, 0.0);
    assert!(!fig.is_null());
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                ptr::null(),
                ptr::null(),
                0,
                ptr::null(),
                ptr::null(),
                0.0,
            )
        },
        0
    );
    unsafe { plotato_figure_free(fig) };

    // plotato_free_buffer ignores null ptr or zero capacity safely
    unsafe {
        plotato_free_buffer(PlotatoBuffer::empty());
        plotato_free_buffer(PlotatoBuffer {
            ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
            len: 0,
            cap: 0,
        });
    }

    // plotato_free_buffer safely frees a real allocation using len = 0 even if buf.len differs
    let mut buf = PlotatoBuffer::from_vec(vec![1u8, 2, 3, 4]);
    buf.len = usize::MAX;
    unsafe { plotato_free_buffer(buf) };
}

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

#[test]
fn figure_and_axes_config_c_abi() {
    let fig = plotato_figure_new(2, 2, 8.0, 6.0, 120.0);
    assert!(!fig.is_null());

    // Themes: light, dark, paper, presentation + error on unknown
    for name in ["light", "paper", "presentation", "dark"] {
        let t = cstr(name);
        assert_eq!(unsafe { plotato_set_theme(fig, t.as_ptr()) }, 0);
    }
    assert_eq!(unsafe { (*fig).spec().theme.name.as_str() }, "dark");
    let bad_theme = cstr("cyberpunk_unknown");
    assert_ne!(unsafe { plotato_set_theme(fig, bad_theme.as_ptr()) }, 0);
    assert!(last_error_string().unwrap().contains("unknown theme"));

    // Suptitle set & clear
    let st = cstr("Wave 4B Overview");
    assert_eq!(unsafe { plotato_figure_set_suptitle(fig, st.as_ptr()) }, 0);
    assert_eq!(
        unsafe { (*fig).spec().suptitle.as_deref() },
        Some("Wave 4B Overview")
    );
    assert_eq!(unsafe { plotato_figure_set_suptitle(fig, ptr::null()) }, 0);
    assert!(unsafe { (*fig).spec().suptitle.is_none() });
    assert_eq!(unsafe { plotato_figure_set_suptitle(fig, st.as_ptr()) }, 0);

    // Spacing: positive sets, negative/NaN leaves unchanged, inf errors
    assert_eq!(unsafe { plotato_figure_set_spacing(fig, 12.0, 18.0) }, 0);
    assert_eq!(unsafe { (*fig).spec().grid.wspace_pt }, Some(12.0));
    assert_eq!(unsafe { (*fig).spec().grid.hspace_pt }, Some(18.0));
    assert_eq!(
        unsafe { plotato_figure_set_spacing(fig, -1.0, f64::NAN) },
        0
    );
    assert_eq!(unsafe { (*fig).spec().grid.wspace_pt }, Some(12.0));
    assert_eq!(unsafe { (*fig).spec().grid.hspace_pt }, Some(18.0));
    assert_ne!(
        unsafe { plotato_figure_set_spacing(fig, f64::INFINITY, 10.0) },
        0
    );

    // Limits: full set, NaN unchanged, partial single-bound override
    assert_eq!(
        unsafe { plotato_set_axes_limits(fig, 0, 0.0, 10.0, -5.0, 5.0) },
        0
    );
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.xlim },
        Some((0.0, 10.0))
    );
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.ylim },
        Some((-5.0, 5.0))
    );
    assert_eq!(
        unsafe { plotato_set_axes_limits(fig, 0, 2.0, f64::NAN, f64::NAN, 8.0) },
        0
    );
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.xlim },
        Some((2.0, 10.0))
    );
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.ylim },
        Some((-5.0, 8.0))
    );
    assert_ne!(
        unsafe { plotato_set_axes_limits(fig, 0, f64::INFINITY, 10.0, f64::NAN, f64::NAN) },
        0
    );

    // Scale: xscale, yscale, NULL/empty unchanged, bad scale error
    let s_log = cstr("log");
    let s_symlog = cstr("symlog");
    let s_dt = cstr("datetime");
    assert_eq!(
        unsafe { plotato_set_axes_scale(fig, 0, s_log.as_ptr(), s_symlog.as_ptr()) },
        0
    );
    assert_eq!(
        unsafe { &(*fig).spec().axes_ref(0).unwrap().config.xscale },
        &ScaleKind::Log { base: 10.0 }
    );
    assert!(matches!(
        unsafe { &(*fig).spec().axes_ref(0).unwrap().config.yscale },
        ScaleKind::Symlog { .. }
    ));
    assert_eq!(
        unsafe { plotato_set_axes_scale(fig, 1, s_dt.as_ptr(), ptr::null()) },
        0
    );
    assert_eq!(
        unsafe { &(*fig).spec().axes_ref(1).unwrap().config.xscale },
        &ScaleKind::DateTime
    );
    assert_eq!(
        unsafe { &(*fig).spec().axes_ref(1).unwrap().config.yscale },
        &ScaleKind::Linear
    );
    let s_logicle = cstr("logicle");
    assert_eq!(
        unsafe { plotato_set_axes_scale(fig, 1, ptr::null(), s_logicle.as_ptr()) },
        0
    );
    assert_eq!(
        unsafe { &(*fig).spec().axes_ref(1).unwrap().config.yscale },
        &ScaleKind::logicle_default()
    );
    let bad_scale = cstr("warp_drive");
    assert_ne!(
        unsafe { plotato_set_axes_scale(fig, 1, bad_scale.as_ptr(), ptr::null()) },
        0
    );

    // Grid toggle
    assert_eq!(unsafe { plotato_set_axes_grid(fig, 0, 0) }, 0);
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.grid_x },
        Some(false)
    );
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.grid_y },
        Some(false)
    );
    assert_eq!(unsafe { plotato_set_axes_grid(fig, 0, 1) }, 0);
    assert_eq!(
        unsafe { (*fig).spec().axes_ref(0).unwrap().config.grid_x },
        Some(true)
    );

    // Date format (x=0, y=1, custom format + tz_offset, adaptive NULL format, bad axis)
    let dfmt = cstr("%Y-%m-%d");
    assert_eq!(
        unsafe { plotato_set_axes_date_format(fig, 1, 0, dfmt.as_ptr(), 3600) },
        0
    );
    assert_eq!(
        unsafe { &(*fig).spec().axes_ref(1).unwrap().config.x_formatter },
        &Some(FormatterSpec::DateTime {
            format: Some("%Y-%m-%d".to_string()),
            tz_offset_secs: 3600,
        })
    );
    assert_eq!(
        unsafe { plotato_set_axes_date_format(fig, 1, 1, ptr::null(), -18000) },
        0
    );
    assert_eq!(
        unsafe { &(*fig).spec().axes_ref(1).unwrap().config.y_formatter },
        &Some(FormatterSpec::DateTime {
            format: None,
            tz_offset_secs: -18000,
        })
    );
    assert_ne!(
        unsafe { plotato_set_axes_date_format(fig, 1, 2, dfmt.as_ptr(), 0) },
        0
    );
    assert!(last_error_string().unwrap().contains("axis must be 0"));

    // Render datetime subplot to verify SVG output
    let t_x = [1_704_067_200.0, 1_704_153_600.0, 1_704_240_000.0];
    let t_y = [10.0, 14.0, 12.0];
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                1,
                t_x.as_ptr(),
                t_y.as_ptr(),
                t_x.len(),
                ptr::null(),
                ptr::null(),
                1.5,
            )
        },
        0
    );
    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("Wave 4B Overview"));
    assert!(svg.contains("2024-01-"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn core_series_annotations_styled_opts_and_series_colorbar_c_abi() {
    let fig = plotato_figure_new(2, 3, 12.0, 7.5, 110.0);
    assert!(!fig.is_null());

    // Subplot 0: hist + annotation
    let hvals = [-1.2, -0.4, 0.0, 0.2, 0.5, 0.8, 1.1, 1.5, 2.0, 0.3];
    let hlbl = cstr("Samples");
    let hcol = cstr("#3b82f6");
    assert_eq!(
        unsafe {
            plotato_add_hist(
                fig,
                0,
                hvals.as_ptr(),
                hvals.len(),
                0,
                1,
                hlbl.as_ptr(),
                hcol.as_ptr(),
            )
        },
        0
    );
    let note = cstr("Peak Density");
    assert_eq!(
        unsafe { plotato_add_annotation(fig, 0, note.as_ptr(), 0.4, 0.35, 9.5, hcol.as_ptr()) },
        0
    );
    // Null text rejected
    assert_ne!(
        unsafe { plotato_add_annotation(fig, 0, ptr::null(), 0.0, 0.0, 0.0, ptr::null()) },
        0
    );

    // Subplot 1: errorbar + fill_between + styled line
    let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    let y = [1.0, 2.2, 1.8, 3.1, 2.7];
    let yerr = [0.2, 0.3, 0.25, 0.35, 0.2];
    let ylo = [0.7, 1.8, 1.5, 2.7, 2.3];
    let yhi = [1.3, 2.6, 2.1, 3.5, 3.1];
    let fb_lbl = cstr("CI Band");
    let eb_lbl = cstr("Obs");
    assert_eq!(
        unsafe {
            plotato_add_fill_between(
                fig,
                1,
                x.as_ptr(),
                ylo.as_ptr(),
                yhi.as_ptr(),
                x.len(),
                fb_lbl.as_ptr(),
                ptr::null(),
                0.3,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            plotato_add_errorbar(
                fig,
                1,
                x.as_ptr(),
                y.as_ptr(),
                yerr.as_ptr(),
                x.len(),
                eb_lbl.as_ptr(),
                ptr::null(),
                1.4,
            )
        },
        0
    );
    let ls = cstr("--");
    let mk = cstr("^");
    let step = cstr("post");
    let line_opts = PlotatoLineOpts {
        linestyle: ls.as_ptr(),
        marker: mk.as_ptr(),
        alpha: 0.85,
        step: step.as_ptr(),
    };
    let sl_lbl = cstr("Step Fit");
    assert_eq!(
        unsafe {
            plotato_add_line_styled(
                fig,
                1,
                x.as_ptr(),
                y.as_ptr(),
                x.len(),
                sl_lbl.as_ptr(),
                ptr::null(),
                1.5,
                &line_opts,
            )
        },
        0
    );

    // Subplot 2: styled scatter with c_values + series_colorbar (series_idx = -1)
    let sc_c = [10.0, 25.0, 40.0, 60.0, 80.0];
    let sc_mk = cstr("D");
    let sc_cmap = cstr("Viridis");
    let sc_opts = PlotatoScatterOpts {
        marker: sc_mk.as_ptr(),
        alpha: 0.9,
        c_values: sc_c.as_ptr(),
        cmap: sc_cmap.as_ptr(),
    };
    assert_eq!(
        unsafe {
            plotato_add_scatter_styled(
                fig,
                2,
                x.as_ptr(),
                y.as_ptr(),
                x.len(),
                36.0,
                ptr::null(),
                ptr::null(),
                &sc_opts,
            )
        },
        0
    );
    let cb_lbl_sc = cstr("Score");
    assert_eq!(
        unsafe { plotato_add_series_colorbar(fig, 2, -1, ptr::null(), cb_lbl_sc.as_ptr()) },
        0
    );

    // Subplot 3: styled horizontal stacked bar with hatch + category labels
    let bx = [0.0, 1.0, 2.0];
    let bh = [3.0, 5.0, 4.0];
    let bbot = [0.5, 1.0, 0.2];
    let hatch = cstr("/");
    let cat0 = cstr("East");
    let cat1 = cstr("West");
    let cat2 = cstr("North");
    let cat_ptrs = [cat0.as_ptr(), cat1.as_ptr(), cat2.as_ptr()];
    let bar_opts = PlotatoBarOpts {
        horizontal: 1,
        bottoms: bbot.as_ptr(),
        hatch: hatch.as_ptr(),
        category_labels: cat_ptrs.as_ptr(),
    };
    assert_eq!(
        unsafe {
            plotato_add_bar_styled(
                fig,
                3,
                bx.as_ptr(),
                bh.as_ptr(),
                bx.len(),
                0.6,
                ptr::null(),
                ptr::null(),
                &bar_opts,
            )
        },
        0
    );

    // Subplot 4: styled heatmap with explicit vmin/vmax, extent, origin_lower, bilinear + series_colorbar
    let hm_z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let interp = cstr("bilinear");
    let hm_opts = PlotatoHeatmapOpts {
        vmin: -1.0,
        vmax: 9.0,
        has_extent: 1,
        extent: [0.0, 10.0, 0.0, 20.0],
        origin_lower: 1,
        interpolation: interp.as_ptr(),
    };
    let cmap_pl = cstr("Plasma");
    assert_eq!(
        unsafe {
            plotato_add_heatmap_styled(fig, 4, hm_z.as_ptr(), 3, 3, cmap_pl.as_ptr(), &hm_opts)
        },
        0
    );
    let hm_cb_lbl = cstr("Heat");
    assert_eq!(
        unsafe { plotato_add_series_colorbar(fig, 4, 0, ptr::null(), hm_cb_lbl.as_ptr()) },
        0
    );

    // Subplot 5: filled contour with extend="both" + series_colorbar
    let cx = [0.0, 1.0, 2.0, 3.0];
    let cy = [0.0, 1.0, 2.0];
    let cz = [
        0.0, 1.0, 2.0, 1.0, //
        1.0, 3.0, 4.0, 2.0, //
        0.5, 2.0, 3.0, 1.5, //
    ];
    let c_levels = [0.5, 1.5, 2.5, 3.5];
    let ext_both = cstr("both");
    assert_eq!(
        unsafe {
            plotato_add_contour(
                fig,
                5,
                cx.as_ptr(),
                cy.as_ptr(),
                cz.as_ptr(),
                cy.len(),
                cx.len(),
                c_levels.as_ptr(),
                c_levels.len(),
                1,
                ext_both.as_ptr(),
                sc_cmap.as_ptr(),
                0.9,
            )
        },
        0
    );
    let c_cb_lbl = cstr("Elevation");
    assert_eq!(
        unsafe { plotato_add_series_colorbar(fig, 5, -1, ptr::null(), c_cb_lbl.as_ptr()) },
        0
    );

    // Verify series_colorbar derived exact ranges and contour extend
    let guides = unsafe { &(*fig).spec().guides };
    assert_eq!(guides.len(), 3);
    match &guides[0] {
        GuideSpec::Colorbar {
            colormap,
            vmin,
            vmax,
            ..
        } => {
            assert_eq!(colormap, "Viridis");
            assert_eq!(*vmin, 10.0);
            assert_eq!(*vmax, 80.0);
        }
        other => panic!("expected scatter colorbar, got {other:?}"),
    }
    match &guides[1] {
        GuideSpec::Colorbar {
            colormap,
            vmin,
            vmax,
            ..
        } => {
            assert_eq!(colormap, "Plasma");
            assert_eq!(*vmin, -1.0);
            assert_eq!(*vmax, 9.0);
        }
        other => panic!("expected heatmap colorbar, got {other:?}"),
    }
    match &guides[2] {
        GuideSpec::Colorbar {
            colormap,
            vmin,
            vmax,
            extend,
            ..
        } => {
            assert_eq!(colormap, "Viridis");
            assert_eq!(*vmin, 0.5);
            assert_eq!(*vmax, 3.5);
            assert_eq!(*extend, ColorbarExtend::Both);
        }
        other => panic!("expected contour colorbar, got {other:?}"),
    }

    // Error cases for series_colorbar & options
    assert_ne!(
        unsafe { plotato_add_series_colorbar(fig, 0, -1, ptr::null(), ptr::null()) },
        0
    );
    assert!(
        last_error_string()
            .unwrap()
            .contains("no colormapped series")
    );
    assert_ne!(
        unsafe { plotato_add_series_colorbar(fig, 0, 0, ptr::null(), ptr::null()) },
        0
    );
    assert!(last_error_string().unwrap().contains("not colormapped"));
    assert_ne!(
        unsafe { plotato_add_series_colorbar(fig, 0, 99, ptr::null(), ptr::null()) },
        0
    );
    assert!(last_error_string().unwrap().contains("out of bounds"));

    let bad_ext = cstr("invalid_extend");
    assert_ne!(
        unsafe {
            plotato_add_contour(
                fig,
                5,
                cx.as_ptr(),
                cy.as_ptr(),
                cz.as_ptr(),
                cy.len(),
                cx.len(),
                ptr::null(),
                0,
                1,
                bad_ext.as_ptr(),
                ptr::null(),
                1.0,
            )
        },
        0
    );
    assert!(
        last_error_string()
            .unwrap()
            .contains("unknown contour extend")
    );

    // Render full 2x3 figure to SVG, PDF, and CPU PNG
    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Peak Density"));
    assert!(svg.contains("Score"));
    assert!(svg.contains("Heat"));
    assert!(svg.contains("Elevation"));
    assert!(svg.contains("East"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_spine_bounds_inbounds_and_font_registration() {
    let fig = plotato_figure_new(1, 2, 8.0, 3.6, 120.0);
    assert!(!fig.is_null());

    // Subplot 0: Tufte spine bounds + partial NaN update
    let x = [0.0, 5.0, 10.0];
    let y = [0.0, 50.0, 100.0];
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                x.as_ptr(),
                y.as_ptr(),
                x.len(),
                ptr::null(),
                ptr::null(),
                0.0,
            )
        },
        0
    );
    assert_eq!(
        unsafe { plotato_set_axes_limits(fig, 0, 0.0, 10.0, 0.0, 100.0) },
        0
    );
    assert_eq!(
        unsafe { plotato_set_axes_spine_bounds(fig, 0, 2.0, 8.0, f64::NAN, f64::NAN) },
        0
    );
    assert_eq!(
        unsafe { plotato_set_axes_spine_bounds(fig, 0, f64::NAN, f64::NAN, 20.0, 80.0) },
        0
    );
    assert_eq!(
        unsafe { plotato_set_axes_spine_bounds(fig, 0, 1.0, f64::NAN, f64::NAN, 90.0) },
        0
    );
    let ax0 = unsafe { &(*fig).spec().axes[0] };
    assert_eq!(ax0.config.x_bounds, Some((1.0, 8.0)));
    assert_eq!(ax0.config.y_bounds, Some((20.0, 90.0)));
    assert_eq!(ax0.config.xlim, Some((0.0, 10.0)));
    assert_eq!(ax0.config.ylim, Some((0.0, 100.0)));

    // Non-finite spine bounds rejected
    assert_eq!(
        unsafe { plotato_set_axes_spine_bounds(fig, 0, f64::INFINITY, 8.0, f64::NAN, f64::NAN) },
        -1
    );
    assert!(last_error_string().unwrap().contains("finite"));

    // Subplot 1: 1D inbounds toggle
    let xs = [0.0, 2.0, 3.0, 4.0, 10.0];
    let ys = [-500.0, 10.0, 15.0, 20.0, 500.0];
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                1,
                xs.as_ptr(),
                ys.as_ptr(),
                xs.len(),
                ptr::null(),
                ptr::null(),
                0.0,
            )
        },
        0
    );
    assert_eq!(
        unsafe { plotato_set_axes_limits(fig, 1, 2.0, 4.0, f64::NAN, f64::NAN) },
        0
    );
    assert_eq!(unsafe { plotato_set_axes_inbounds(fig, 1, 1) }, 0);
    assert!(unsafe { (*fig).spec().axes[1].config.inbounds });

    let svg_inbounds = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg_inbounds.contains("<svg"));
    assert!(!svg_inbounds.contains(">500</text>"));
    assert!(!svg_inbounds.contains(">-500</text>"));

    assert_eq!(unsafe { plotato_set_axes_inbounds(fig, 1, 0) }, 0);
    assert!(!unsafe { (*fig).spec().axes[1].config.inbounds });

    // Font registration FFI: null/empty/missing fail with -1, empty dir returns 0
    assert_eq!(unsafe { plotato_register_font_file(ptr::null()) }, -1);
    assert_eq!(unsafe { plotato_register_font_dir(ptr::null()) }, -1);
    let missing = cstr("/nonexistent/plotato_ffi_missing.ttf");
    assert_eq!(unsafe { plotato_register_font_file(missing.as_ptr()) }, -1);
    assert!(last_error_string().is_some());

    let empty_dir =
        std::env::temp_dir().join(format!("plotato_ffi_empty_fonts_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&empty_dir);
    let empty_dir_c = cstr(empty_dir.to_str().unwrap());
    assert_eq!(
        unsafe { plotato_register_font_dir(empty_dir_c.as_ptr()) },
        0
    );
    let _ = std::fs::remove_dir_all(&empty_dir);

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_dynamical_systems_fixed_points_bifurcation_trajectory() {
    let fig = plotato_figure_new(1, 3, 11.0, 3.8, 120.0);
    assert!(!fig.is_null());

    // Subplot 0: fixed points across all 4 codes
    let fx = [-1.0, 0.0, 1.0, 2.0];
    let fy = [0.0, 0.0, 0.0, 0.5];
    let codes = [1_i32, -1, 0, 2];
    let l0 = cstr("Sink");
    let l1 = cstr("Source");
    let l2 = cstr("Saddle");
    let l3 = cstr("SN");
    let lbl_ptrs = [l0.as_ptr(), l1.as_ptr(), l2.as_ptr(), l3.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_fixed_points(
                fig,
                0,
                fx.as_ptr(),
                fy.as_ptr(),
                codes.as_ptr(),
                lbl_ptrs.as_ptr(),
                fx.len(),
                ptr::null(),
                52.0,
            )
        },
        0
    );
    // Invalid stability code returns -1
    let bad_code = [9_i32];
    assert_eq!(
        unsafe {
            plotato_add_fixed_points(
                fig,
                0,
                fx.as_ptr(),
                fy.as_ptr(),
                bad_code.as_ptr(),
                ptr::null(),
                1,
                ptr::null(),
                0.0,
            )
        },
        -1
    );
    assert!(
        last_error_string()
            .unwrap()
            .contains("invalid stability code")
    );

    // Subplot 1: bifurcation branch
    let bx = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let by = [0.0, 0.0, 0.0, 0.0, 0.0];
    let bstab = [1_i32, 1, 0, 0, 0];
    let bcol = cstr("#1e293b");
    assert_eq!(
        unsafe {
            plotato_add_bifurcation(
                fig,
                1,
                bx.as_ptr(),
                by.as_ptr(),
                bstab.as_ptr(),
                bx.len(),
                bcol.as_ptr(),
                2.2,
                1,
            )
        },
        0
    );

    // Subplot 2: trajectory with directional arrows
    let tx = [0.0, 0.8, 1.4, 1.8, 2.0];
    let ty = [0.0, 0.9, 1.2, 0.8, 0.1];
    let tlbl = cstr("Orbit");
    let tcol = cstr("#2b5b84");
    assert_eq!(
        unsafe {
            plotato_add_trajectory(
                fig,
                2,
                tx.as_ptr(),
                ty.as_ptr(),
                tx.len(),
                tcol.as_ptr(),
                1.8,
                3,
                tlbl.as_ptr(),
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Sink"));
    assert!(svg.contains("Saddle"));
    assert!(svg.contains("SN"));

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_geo_basemap_choropleth_geodesic_tissot_north_arrow_scalebar() {
    let fig = plotato_figure_new(1, 2, 12.0, 4.8, 110.0);
    assert!(!fig.is_null());

    // Subplot 0: basemap + country choropleth + great circle + north arrow + auto scalebar
    let preset_phys = cstr("physical");
    assert_eq!(
        unsafe { plotato_set_basemap(fig, 0, preset_phys.as_ptr()) },
        0
    );
    let bad_preset = cstr("no_such_basemap");
    assert_eq!(
        unsafe { plotato_set_basemap(fig, 0, bad_preset.as_ptr()) },
        -1
    );
    assert!(last_error_string().unwrap().contains("invalid basemap"));

    let c_usa = cstr("USA");
    let c_fra = cstr("FRA");
    let c_jpn = cstr("JPN");
    let code_ptrs = [c_usa.as_ptr(), c_fra.as_ptr(), c_jpn.as_ptr()];
    let vals = [12.5, 45.0, 88.0];
    let cmap_v = cstr("Viridis");
    let miss_col = cstr("#d8d4cc");
    assert_eq!(
        unsafe {
            plotato_add_country_choropleth(
                fig,
                0,
                code_ptrs.as_ptr(),
                vals.as_ptr(),
                vals.len(),
                cmap_v.as_ptr(),
                f64::NAN,
                f64::NAN,
                miss_col.as_ptr(),
            )
        },
        0
    );

    let route_col = cstr("#e11d48");
    let route_lbl = cstr("NYC -> Tokyo");
    assert_eq!(
        unsafe {
            plotato_add_great_circle(
                fig,
                0,
                -74.006,
                40.7128,
                139.6917,
                35.6895,
                route_col.as_ptr(),
                2.0,
                2,
                route_lbl.as_ptr(),
            )
        },
        0
    );
    let na_lbl = cstr("N");
    assert_eq!(
        unsafe { plotato_add_north_arrow(fig, 0, 0.92, 0.86, 0.10, na_lbl.as_ptr()) },
        0
    );
    let km_u = cstr("km");
    assert_eq!(
        unsafe { plotato_add_geo_scalebar(fig, 0, 0.08, 0.08, 0.0, km_u.as_ptr()) },
        0
    );

    // Subplot 1: voyager basemap + geojson choropleth + tissot + explicit miles scalebar
    let preset_voy = cstr("voyager");
    assert_eq!(
        unsafe { plotato_set_basemap(fig, 1, preset_voy.as_ptr()) },
        0
    );
    let gj = cstr(
        r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"val":25.0},"geometry":{"type":"Polygon","coordinates":[[[-15,35],[15,35],[15,55],[-15,55],[-15,35]]]}},{"type":"Feature","properties":{"val":75.0},"geometry":{"type":"Polygon","coordinates":[[[15,35],[45,35],[45,55],[15,55],[15,35]]]}}]}"#,
    );
    let prop = cstr("val");
    let cmap_p = cstr("Plasma");
    assert_eq!(
        unsafe {
            plotato_add_geojson_choropleth(
                fig,
                1,
                gj.as_ptr(),
                prop.as_ptr(),
                cmap_p.as_ptr(),
                0.0,
                100.0,
                ptr::null(),
            )
        },
        0
    );

    let tlons = [-60.0, 0.0, 60.0];
    let tlats = [-20.0, 0.0, 40.0];
    let tcol = cstr("#2563eb");
    assert_eq!(
        unsafe {
            plotato_add_tissot(
                fig,
                1,
                tlons.as_ptr(),
                tlats.as_ptr(),
                tlons.len(),
                500.0,
                tcol.as_ptr(),
                0.35,
            )
        },
        0
    );

    let mi_u = cstr("mi");
    assert_eq!(
        unsafe { plotato_add_geo_scalebar(fig, 1, 0.08, 0.08, 1000.0, mi_u.as_ptr()) },
        0
    );

    // Error checks: infinite vmin, bad units, bad radius_km
    assert_eq!(
        unsafe {
            plotato_add_country_choropleth(
                fig,
                0,
                code_ptrs.as_ptr(),
                vals.as_ptr(),
                vals.len(),
                ptr::null(),
                f64::INFINITY,
                f64::NAN,
                ptr::null(),
            )
        },
        -1
    );
    let bad_unit = cstr("furlongs");
    assert_eq!(
        unsafe { plotato_add_geo_scalebar(fig, 1, 0.08, 0.08, 0.0, bad_unit.as_ptr()) },
        -1
    );
    assert_eq!(
        unsafe {
            plotato_add_tissot(
                fig,
                1,
                tlons.as_ptr(),
                tlats.as_ptr(),
                tlons.len(),
                -10.0,
                ptr::null(),
                0.35,
            )
        },
        -1
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("km"));
    assert!(svg.contains("mi"));

    // GeoRaster via C99 FFI on Robinson + Orthographic
    let fig_r = plotato_figure_new(1, 1, 6.0, 3.6, 96.0);
    let proj_robin = cstr("robinson");
    assert_eq!(
        unsafe { plotato_set_axes_geo(fig_r, 0, proj_robin.as_ptr(), f64::NAN, f64::NAN) },
        0
    );
    let rdata: Vec<f64> = (0..(18 * 36)).map(|i| (i as f64) * 0.01).collect();
    let interp_b = cstr("bilinear");
    assert_eq!(
        unsafe {
            plotato_add_geo_raster(
                fig_r,
                0,
                rdata.as_ptr(),
                18,
                36,
                -180.0,
                180.0,
                -90.0,
                90.0,
                cmap_v.as_ptr(),
                f64::NAN,
                f64::NAN,
                interp_b.as_ptr(),
                -9999.0,
                48,
                96,
                1.0,
            )
        },
        0
    );
    // Invalid interp returns error
    let bad_interp = cstr("cubic_invalid");
    assert_eq!(
        unsafe {
            plotato_add_geo_raster(
                fig_r,
                0,
                rdata.as_ptr(),
                18,
                36,
                -180.0,
                180.0,
                -90.0,
                90.0,
                cmap_v.as_ptr(),
                f64::NAN,
                f64::NAN,
                bad_interp.as_ptr(),
                f64::NAN,
                48,
                96,
                1.0,
            )
        },
        -1
    );
    let svg_r = take_buffer_string(unsafe { plotato_render_svg(fig_r) });
    assert!(svg_r.contains("<image href=\"data:image/png;base64,"));
    let pdf_r = take_buffer_bytes(unsafe { plotato_render_pdf(fig_r) });
    assert!(pdf_r.starts_with(b"%PDF-"));
    unsafe { plotato_figure_free(fig_r) };

    let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
    assert!(pdf.starts_with(b"%PDF-"));

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_chem_formula_geo_projections_and_sci_helpers() {
    // 1. Chemical formula formatter (and null guard)
    let f_expr = cstr("H2SO4 + 2 NaOH -> Na2SO4 + 2 H2O");
    let f_out = take_buffer_string(unsafe { plotato_format_chem_formula(f_expr.as_ptr()) });
    assert!(f_out.contains("H₂SO₄"));
    assert!(f_out.contains("→"));

    let null_chem = unsafe { plotato_format_chem_formula(ptr::null()) };
    assert!(null_chem.ptr.is_null());
    assert!(last_error_string().unwrap().contains("null"));

    // 2. Geo projection names & setting geo projections (including new projections)
    let names = take_buffer_string(plotato_geo_projection_names());
    let name_list: Vec<&str> = names.lines().collect();
    assert!(name_list.len() >= 51);
    assert!(name_list.contains(&"spilhaus"));
    assert!(name_list.contains(&"healpix"));

    let fig = plotato_figure_new(2, 3, 12.0, 8.0, 100.0);
    assert!(!fig.is_null());

    let spil = cstr("spilhaus");
    assert_eq!(
        unsafe { plotato_set_axes_geo(fig, 0, spil.as_ptr(), f64::NAN, f64::NAN) },
        0
    );
    let bad_proj = cstr("not_a_projection");
    assert_eq!(
        unsafe { plotato_set_axes_geo(fig, 0, bad_proj.as_ptr(), 0.0, 0.0) },
        -1
    );

    // 3. Stereonet + Smith + NMR
    let schmidt = cstr("schmidt");
    assert_eq!(
        unsafe { plotato_add_stereonet_grid(fig, 1, schmidt.as_ptr(), 10.0, 1) },
        0
    );
    let strikes = [30.0, 140.0];
    let dips = [45.0, 60.0];
    assert_eq!(
        unsafe {
            plotato_add_stereonet_planes(
                fig,
                1,
                strikes.as_ptr(),
                dips.as_ptr(),
                2,
                schmidt.as_ptr(),
                ptr::null(),
                1.4,
            )
        },
        0
    );

    assert_eq!(unsafe { plotato_add_smith_grid(fig, 2, 1, 1) }, 0);
    let zr = [25.0, 50.0, 75.0];
    let zi = [-25.0, 0.0, 30.0];
    assert_eq!(
        unsafe {
            plotato_add_smith_impedance(
                fig,
                2,
                zr.as_ptr(),
                zi.as_ptr(),
                3,
                50.0,
                ptr::null(),
                1.6,
                ptr::null(),
            )
        },
        0
    );

    let ppm: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
    let inten: Vec<f64> = ppm
        .iter()
        .map(|&p| (-(p - 7.2).powi(2) / 0.04).exp())
        .collect();
    assert_eq!(
        unsafe {
            plotato_add_nmr_spectrum(
                fig,
                3,
                ppm.as_ptr(),
                inten.as_ptr(),
                ppm.len(),
                1,
                1,
                ptr::null(),
                1.2,
                ptr::null(),
            )
        },
        0
    );

    // 4. Kaplan-Meier + stat helpers + phylo tree
    let g1 = [1.0, 2.0, 3.0, 4.0];
    let g2 = [5.0, 6.0, 7.0, 8.0];
    let p_t = unsafe { plotato_welch_ttest_pvalue(g1.as_ptr(), 4, g2.as_ptr(), 4) };
    let p_u = unsafe { plotato_mann_whitney_u_pvalue(g1.as_ptr(), 4, g2.as_ptr(), 4) };
    assert!(p_t.is_finite() && p_t < 0.01);
    assert!(p_u.is_finite() && p_u < 0.05);

    let km_t = [2.0, 4.0, 6.0, 8.0, 3.0, 6.0, 9.0, 12.0];
    let km_e = [1_i32, 0, 1, 1, 1, 0, 0, 1];
    let km_lens = [4usize, 4usize];
    let c0 = cstr("Ctrl");
    let c1 = cstr("Drug");
    let km_lbls = [c0.as_ptr(), c1.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_kaplan_meier(
                fig,
                4,
                km_t.as_ptr(),
                km_e.as_ptr(),
                km_lens.as_ptr(),
                km_lbls.as_ptr(),
                2,
                1,
                1,
                1,
                1,
            )
        },
        0
    );

    let nwk = cstr("((Human:0.2,Chimp:0.2)98:0.3,Mouse:0.5);");
    let rect = cstr("rectangular");
    assert_eq!(
        unsafe { plotato_add_phylo_tree(fig, 5, nwk.as_ptr(), rect.as_ptr(), 1, 1) },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("Human"));

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 72.0) });
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_remaining_sci_chem_bio_helpers_roundtrip() {
    let fig = plotato_figure_new(2, 4, 16.0, 8.0, 96.0);
    assert!(!fig.is_null());

    // 0: Skew-T
    assert_eq!(
        unsafe { plotato_add_skewt_grid(fig, 0, 100.0, 1050.0, -40.0, 50.0) },
        0
    );
    let p = [1000.0, 850.0, 700.0, 500.0, 300.0];
    let t = [25.0, 15.0, 4.0, -14.0, -38.0];
    let td = [18.0, 10.0, -2.0, -22.0, -48.0];
    assert_eq!(
        unsafe {
            plotato_add_skewt_sounding(fig, 0, p.as_ptr(), t.as_ptr(), td.as_ptr(), p.len(), 1, 1)
        },
        0
    );

    // 1: Poincare + Stereonet poles
    assert_eq!(unsafe { plotato_add_poincare_grid(fig, 1, 1, 7, 3) }, 0);
    let trends = [45.0, 210.0];
    let plunges = [30.0, 55.0];
    assert_eq!(
        unsafe {
            plotato_add_stereonet_poles(
                fig,
                1,
                trends.as_ptr(),
                plunges.as_ptr(),
                2,
                ptr::null(),
                ptr::null(),
                32.0,
            )
        },
        0
    );

    // 2: Quaternary frame + scatter
    let la = cstr("A");
    let lb = cstr("B");
    let lc = cstr("C");
    let ld = cstr("D");
    assert_eq!(
        unsafe {
            plotato_add_quaternary_frame(
                fig,
                2,
                -45.0,
                20.0,
                la.as_ptr(),
                lb.as_ptr(),
                lc.as_ptr(),
                ld.as_ptr(),
            )
        },
        0
    );
    let qa = [0.4, 0.2];
    let qb = [0.3, 0.4];
    let qc = [0.2, 0.2];
    let qd = [0.1, 0.2];
    assert_eq!(
        unsafe {
            plotato_add_quaternary_scatter(
                fig,
                2,
                qa.as_ptr(),
                qb.as_ptr(),
                qc.as_ptr(),
                qd.as_ptr(),
                2,
                f64::NAN,
                f64::NAN,
                ptr::null(),
                30.0,
                ptr::null(),
            )
        },
        0
    );

    // 3: IR + CV
    let wn = [4000.0, 3400.0, 2900.0, 1715.0, 1000.0, 400.0];
    let resp = [98.0, 45.0, 62.0, 22.0, 75.0, 96.0];
    assert_eq!(
        unsafe {
            plotato_add_ir_spectrum(
                fig,
                3,
                wn.as_ptr(),
                resp.as_ptr(),
                wn.len(),
                1,
                1,
                ptr::null(),
                1.2,
                ptr::null(),
            )
        },
        0
    );

    // 4: Nyquist + Tie-line + Molecule2D
    let zr = [10.0, 20.0, 45.0, 70.0, 80.0];
    let zi = [-2.0, -28.0, -35.0, -25.0, -3.0];
    assert_eq!(
        unsafe {
            plotato_add_nyquist(
                fig,
                4,
                zr.as_ptr(),
                zi.as_ptr(),
                zr.len(),
                1,
                ptr::null(),
                4.5,
                ptr::null(),
            )
        },
        0
    );

    // 5: Arrhenius + Tie-line
    let tk = [290.0, 300.0, 310.0, 320.0, 330.0];
    let rk = [0.012, 0.028, 0.061, 0.130, 0.270];
    assert_eq!(
        unsafe {
            plotato_add_arrhenius(
                fig,
                5,
                tk.as_ptr(),
                rk.as_ptr(),
                tk.len(),
                0,
                1,
                1,
                ptr::null(),
                ptr::null(),
            )
        },
        0
    );

    // 6: Molecule2D preset + stat bracket + tie line
    let caf = cstr("caffeine");
    assert_eq!(
        unsafe {
            plotato_add_molecule2d_preset(fig, 6, caf.as_ptr(), f64::NAN, f64::NAN, 0.0, 0.0)
        },
        0
    );
    assert_eq!(
        unsafe { plotato_add_tie_line(fig, 6, 0.2, 0.8, 0.5, 0.4, ptr::null(), ptr::null(), 1) },
        0
    );
    assert_eq!(
        unsafe { plotato_add_stat_bracket(fig, 6, 0.1, 0.9, f64::NAN, ptr::null(), 0.002) },
        0
    );

    // 7: Dose-response + Manhattan + SeqLogo + Broken axes
    let d_vals = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0];
    let r_vals = [98.0, 92.0, 68.0, 32.0, 8.0, 3.0];
    let dr_lens = [6usize];
    let dr_lbl = cstr("Drug X");
    let dr_lbls = [dr_lbl.as_ptr()];
    assert_eq!(
        unsafe {
            plotato_add_dose_response(
                fig,
                7,
                d_vals.as_ptr(),
                r_vals.as_ptr(),
                dr_lens.as_ptr(),
                dr_lbls.as_ptr(),
                1,
                1,
                1,
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));

    // Broken axes + Manhattan + SeqLogo on separate figure
    let fig2 = plotato_figure_new(1, 4, 14.0, 3.5, 96.0);
    assert!(!fig2.is_null());
    let b_ids = [0_u32, 1_u32];
    let b_lo = [0.0, 90.0];
    let b_hi = [10.0, 100.0];
    assert_eq!(
        unsafe {
            plotato_configure_broken_axes(
                fig2,
                b_ids.as_ptr(),
                b_lo.as_ptr(),
                b_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        },
        0
    );
    let c1 = cstr("1");
    let c2 = cstr("2");
    let chrs = [c1.as_ptr(), c1.as_ptr(), c2.as_ptr()];
    let mpos = [100.0, 500.0, 250.0];
    let mpv = [1e-9, 1e-3, 1e-6];
    assert_eq!(
        unsafe {
            plotato_add_manhattan(
                fig2,
                2,
                chrs.as_ptr(),
                mpos.as_ptr(),
                mpv.as_ptr(),
                3,
                f64::NAN,
                f64::NAN,
            )
        },
        0
    );
    let pwm = [0.85, 0.05, 0.05, 0.05, 0.05, 0.85, 0.05, 0.05];
    let dna = cstr("dna");
    assert_eq!(
        unsafe { plotato_add_seqlogo(fig2, 3, pwm.as_ptr(), 2, dna.as_ptr(), 0) },
        0
    );
    let svg2 = take_buffer_string(unsafe { plotato_render_svg(fig2) });
    assert!(svg2.contains("<svg"));

    unsafe {
        plotato_figure_free(fig);
        plotato_figure_free(fig2);
    }
}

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

#[test]
fn journal_preset_and_adjusted_labels_c_abi() {
    let fig = plotato_figure_new(1, 1, 0.0, 0.0, 0.0);
    assert!(!fig.is_null());

    let jname = cstr("nature");
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 2.0, 1.8) },
        0
    );
    // Invalid journal, non-positive columns, overflow columns/aspect must return -1
    // without mutating the figure's size_in
    let saved_json = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
    let bad_j = cstr("nonexistent_journal");
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, bad_j.as_ptr(), 1.0, 0.0) },
        -1
    );
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 0.0, 0.0) },
        -1
    );
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), -1.0, 0.0) },
        -1
    );
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), f64::NAN, 0.0) },
        -1
    );
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 1e308, 0.0) },
        -1
    );
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 1.0, 1e308) },
        -1
    );
    assert_eq!(
        unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 1.0, -1.0) },
        -1
    );
    let after_err_json = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
    assert_eq!(
        saved_json, after_err_json,
        "failed plotato_apply_journal_preset must leave FigureSpec unchanged"
    );

    let xs = [0.45, 0.48, 0.50, 0.52, 0.54, 0.56];
    let ys = [0.48, 0.50, 0.51, 0.52, 0.49, 0.53];
    assert_eq!(
        unsafe {
            plotato_add_scatter(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                xs.len(),
                20.0,
                ptr::null(),
                ptr::null(),
            )
        },
        0
    );

    let lbls: Vec<CString> = (0..xs.len()).map(|i| cstr(&format!("G{i}"))).collect();
    let lbl_ptrs: Vec<*const c_char> = lbls.iter().map(|s| s.as_ptr()).collect();
    assert_eq!(
        unsafe {
            plotato_add_adjusted_labels(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                lbl_ptrs.as_ptr(),
                xs.len(),
                ptr::null(),
                ptr::null(),
                0,
                2.5,
                4.0,
                150,
                1,
                ptr::null(),
                0.7,
                6.0,
                7.0,
                ptr::null(),
                0,
                1,
            )
        },
        0
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("G0"));
    assert!(svg.contains("G5"));

    unsafe {
        plotato_figure_free(fig);
    }
}

#[test]
fn patchwork_compose_c_abi_h_v_grid_and_errors() {
    let f1 = plotato_figure_new(1, 1, 0.0, 0.0, 120.0);
    let f2 = plotato_figure_new(1, 1, 0.0, 0.0, 120.0);
    let f3 = plotato_figure_new(1, 1, 0.0, 0.0, 120.0);
    assert!(!f1.is_null() && !f2.is_null() && !f3.is_null());

    let x = [0.0, 1.0, 2.0];
    let y1 = [1.0, 2.0, 1.5];
    let y2 = [2.0, 1.0, 2.5];
    let lbl_model = cstr("Model");
    let lbl_ctrl = cstr("Control");
    let loc_ur = cstr("upper right");
    assert_eq!(
        unsafe {
            plotato_add_line(
                f1,
                0,
                x.as_ptr(),
                y1.as_ptr(),
                x.len(),
                lbl_model.as_ptr(),
                cstr("#1f77b4").as_ptr(),
                1.5,
            )
        },
        0
    );
    assert_eq!(unsafe { plotato_add_legend(f1, 0, loc_ur.as_ptr()) }, 0);
    assert_eq!(
        unsafe {
            plotato_add_line(
                f2,
                0,
                x.as_ptr(),
                y2.as_ptr(),
                x.len(),
                lbl_model.as_ptr(),
                cstr("#1f77b4").as_ptr(),
                1.5,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            plotato_add_line(
                f2,
                0,
                x.as_ptr(),
                y1.as_ptr(),
                x.len(),
                lbl_ctrl.as_ptr(),
                cstr("#d62728").as_ptr(),
                1.5,
            )
        },
        0
    );
    assert_eq!(unsafe { plotato_add_legend(f2, 0, loc_ur.as_ptr()) }, 0);
    assert_eq!(
        unsafe {
            plotato_add_bar(
                f3,
                0,
                x.as_ptr(),
                y1.as_ptr(),
                x.len(),
                0.6,
                ptr::null(),
                ptr::null(),
            )
        },
        0
    );

    let f1_before = take_buffer_string(unsafe { plotato_figure_to_json(f1) });

    // compose_h with spacer NULL and ratios
    let row_ptrs = [
        f1 as *const PlotatoFigure,
        ptr::null(),
        f2 as *const PlotatoFigure,
    ];
    let wr = [2.0, 0.5, 1.0];
    let h_fig = unsafe { plotato_compose_h(row_ptrs.as_ptr(), 3, wr.as_ptr()) };
    assert!(!h_fig.is_null());
    // Verify plotato_figure_axes_at_cell resolves real axes and rejects empty spacer
    assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 0, 0) }, 0);
    assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 0, 1) }, -1);
    assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 0, 2) }, 1);
    assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 1, 0) }, -1);

    // compose_v stacking h_fig over f3
    let col_ptrs = [h_fig as *const PlotatoFigure, f3 as *const PlotatoFigure];
    let v_fig = unsafe { plotato_compose_v(col_ptrs.as_ptr(), 2, ptr::null()) };
    assert!(!v_fig.is_null());

    // Non-destructive check
    let f1_after = take_buffer_string(unsafe { plotato_figure_to_json(f1) });
    assert_eq!(f1_before, f1_after);

    // compose_grid with abc, suptitle, collect_legends
    let grid_ptrs = [
        f1 as *const PlotatoFigure,
        f2 as *const PlotatoFigure,
        f3 as *const PlotatoFigure,
        ptr::null(),
    ];
    let g_wr = [1.0, 1.5];
    let g_hr = [1.0, 1.0];
    let abc = cstr("(a)");
    let suptitle = cstr("C99 Composed Plate");
    let side = cstr("bottom");
    let g_fig = unsafe {
        plotato_compose_grid(
            grid_ptrs.as_ptr(),
            2,
            2,
            g_wr.as_ptr(),
            g_hr.as_ptr(),
            abc.as_ptr(),
            suptitle.as_ptr(),
            side.as_ptr(),
        )
    };
    assert!(!g_fig.is_null());
    let svg = take_buffer_string(unsafe { plotato_render_svg(g_fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("C99 Composed Plate"));
    assert!(svg.contains("(a)"));

    // Error cases return NULL and populate plotato_last_error
    assert!(unsafe { plotato_compose_h(ptr::null(), 2, ptr::null()) }.is_null());
    assert!(last_error_string().unwrap().contains("null"));
    assert!(unsafe { plotato_compose_h(row_ptrs.as_ptr(), 0, ptr::null()) }.is_null());
    let bad_wr = [1.0, -2.0, 1.0];
    assert!(unsafe { plotato_compose_h(row_ptrs.as_ptr(), 3, bad_wr.as_ptr()) }.is_null());
    let all_null = [ptr::null::<PlotatoFigure>(), ptr::null::<PlotatoFigure>()];
    assert!(unsafe { plotato_compose_v(all_null.as_ptr(), 2, ptr::null()) }.is_null());
    assert!(
        unsafe {
            plotato_compose_grid(
                grid_ptrs.as_ptr(),
                2,
                2,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                cstr("invalid_side").as_ptr(),
            )
        }
        .is_null()
    );

    unsafe {
        plotato_figure_free(g_fig);
        plotato_figure_free(v_fig);
        plotato_figure_free(h_fig);
        plotato_figure_free(f1);
        plotato_figure_free(f2);
        plotato_figure_free(f3);
    }
}

#[test]
fn ffi_cvd_simulation_and_publication_linter_roundtrip_and_safety() {
    let fig = plotato_figure_new(1, 1, 5.0, 3.5, 120.0);
    assert!(!fig.is_null());
    let x = [0.0, 1.0, 2.0, 3.0];
    let y1 = [0.0, 1.0, 0.5, 2.0];
    let y2 = [0.5, 1.5, 1.0, 2.5];
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                x.as_ptr(),
                y1.as_ptr(),
                x.len(),
                cstr("Red").as_ptr(),
                cstr("#dc1e1e").as_ptr(),
                1.5,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                x.as_ptr(),
                y2.as_ptr(),
                x.len(),
                cstr("Green").as_ptr(),
                cstr("#1ea028").as_ptr(),
                1.5,
            )
        },
        0
    );

    // 1. plotato_figure_check_json flags cvd_palette_conflict
    let report_ptr = unsafe { plotato_figure_check_json(fig, ptr::null(), true, 0.0) };
    assert!(!report_ptr.is_null());
    let report_str = unsafe { CStr::from_ptr(report_ptr) }
        .to_str()
        .unwrap()
        .to_string();
    unsafe { plotato_string_free(report_ptr) };
    assert!(
        report_str.contains("cvd_palette_conflict"),
        "report={report_str}"
    );

    // Invalid journal returns NULL
    assert!(
        unsafe { plotato_figure_check_json(fig, cstr("unknown_journal").as_ptr(), true, 0.0) }
            .is_null()
    );
    // Null fig returns NULL
    assert!(unsafe { plotato_figure_check_json(ptr::null(), ptr::null(), true, 0.0) }.is_null());
    // Negative min_font_pt returns NULL
    assert!(unsafe { plotato_figure_check_json(fig, ptr::null(), true, -2.0) }.is_null());
    // Null free is safe no-op
    unsafe { plotato_string_free(ptr::null_mut()) };

    // 2. plotato_figure_to_cvd_png produces valid PNG bytes
    let mut out_len: usize = 0;
    let png_ptr = unsafe { plotato_figure_to_cvd_png(fig, 1, 1.0, 96.0, &mut out_len) };
    assert!(!png_ptr.is_null());
    assert!(out_len > 200);
    let png_slice = unsafe { slice::from_raw_parts(png_ptr, out_len) };
    assert_eq!(&png_slice[..8], b"\x89PNG\r\n\x1a\n");
    unsafe { plotato_bytes_free(png_ptr, out_len) };

    // Error guards on plotato_figure_to_cvd_png
    assert!(
        unsafe { plotato_figure_to_cvd_png(ptr::null(), 1, 1.0, 96.0, &mut out_len) }.is_null()
    );
    assert_eq!(out_len, 0);
    assert!(unsafe { plotato_figure_to_cvd_png(fig, 99, 1.0, 96.0, &mut out_len) }.is_null());
    assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, 1.5, 96.0, &mut out_len) }.is_null());
    assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, f64::NAN, 96.0, &mut out_len) }.is_null());
    assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, 1.0, -5.0, &mut out_len) }.is_null());
    assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, 1.0, 96.0, ptr::null_mut()) }.is_null());
    unsafe { plotato_bytes_free(ptr::null_mut(), 0) };

    // 3. plotato_simulate_cvd_rgb
    let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
    assert_eq!(
        unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, 0.0, &mut r, &mut g, &mut b) },
        0
    );
    assert_eq!((r, g, b), (220, 30, 30));
    assert_eq!(
        unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, 1.0, &mut r, &mut g, &mut b) },
        0
    );
    assert_ne!((r, g, b), (220, 30, 30));
    // Exact Machado (2009) 50% severity samples for pure red (255, 0, 0)
    for (code, expected) in [(0, (180, 86, 0)), (1, (195, 118, 0)), (2, (255, 0, 19))] {
        assert_eq!(
            unsafe { plotato_simulate_cvd_rgb(255, 0, 0, code, 0.5, &mut r, &mut g, &mut b) },
            0
        );
        assert_eq!((r, g, b), expected);
    }
    assert_eq!(
        unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 9, 1.0, &mut r, &mut g, &mut b) },
        -1
    );
    assert_eq!(
        unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, -0.1, &mut r, &mut g, &mut b) },
        -1
    );
    assert_eq!(
        unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, 1.0, ptr::null_mut(), &mut g, &mut b) },
        -1
    );

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn datashade_points_and_lines_ffi_roundtrip() {
    let fig = plotato_figure_new(1, 2, 7.0, 3.5, 100.0);
    assert!(!fig.is_null());

    let xs: Vec<f64> = (0..500).map(|i| (i as f64) * 0.02).collect();
    let ys: Vec<f64> = xs.iter().map(|&v| v.sin()).collect();
    let vals: Vec<f64> = xs.iter().map(|&v| v.cos()).collect();
    let agg_count = cstr("count");
    let agg_mean = cstr("mean");
    let how_eq = cstr("eq_hist");
    let cmap_fire = cstr("fire");

    assert_eq!(
        unsafe {
            plotato_add_datashade_points(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                ptr::null(),
                xs.len(),
                120,
                80,
                agg_count.as_ptr(),
                how_eq.as_ptr(),
                cmap_fire.as_ptr(),
                1,
                false,
                1.0,
            )
        },
        0
    );
    assert_eq!(
        unsafe {
            plotato_add_datashade_lines(
                fig,
                1,
                xs.as_ptr(),
                ys.as_ptr(),
                vals.as_ptr(),
                xs.len(),
                120,
                80,
                agg_mean.as_ptr(),
                ptr::null(),
                ptr::null(),
                0,
                true,
                0.9,
            )
        },
        0
    );

    // Missing values for `mean` returns error cleanly.
    assert_eq!(
        unsafe {
            plotato_add_datashade_points(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                ptr::null(),
                xs.len(),
                64,
                64,
                agg_mean.as_ptr(),
                ptr::null(),
                ptr::null(),
                0,
                false,
                1.0,
            )
        },
        -1
    );

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.contains("<svg"));
    assert!(svg.contains("data:image/png;base64,"));

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    unsafe {
        plotato_figure_free(fig);
    }
}

#[test]
fn datashade_categorical_ffi_roundtrip_and_validation() {
    let fig = plotato_figure_new(1, 1, 4.0, 4.0, 100.0);
    assert!(!fig.is_null());

    let xs = [0.0, 1.0, 0.2, 0.8];
    let ys = [1.0, 0.0, 0.8, 0.2];
    let cats = [0u32, 1u32, 0u32, 1u32];
    let c0 = cstr("#ff0000");
    let c1 = cstr("#0000ff");
    let pal = [c0.as_ptr(), c1.as_ptr()];
    let how_lin = cstr("linear");

    assert_eq!(
        unsafe {
            plotato_add_datashade_categorical(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                cats.as_ptr(),
                xs.len(),
                pal.as_ptr(),
                pal.len(),
                32,
                32,
                how_lin.as_ptr(),
                1,
                false,
                1.0,
            )
        },
        0
    );

    // Out-of-range category ID fails cleanly without panicking.
    let bad_cats = [0u32, 5u32, 0u32, 1u32];
    assert_eq!(
        unsafe {
            plotato_add_datashade_categorical(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                bad_cats.as_ptr(),
                xs.len(),
                pal.as_ptr(),
                pal.len(),
                32,
                32,
                ptr::null(),
                0,
                false,
                1.0,
            )
        },
        -1
    );

    // Null categories with n > 0 fails cleanly.
    assert_eq!(
        unsafe {
            plotato_add_datashade_categorical(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                ptr::null(),
                xs.len(),
                pal.as_ptr(),
                pal.len(),
                32,
                32,
                ptr::null(),
                0,
                false,
                1.0,
            )
        },
        -1
    );

    let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    unsafe {
        plotato_figure_free(fig);
    }
}

#[test]
fn ffi_apply_patch_atomic_success_rollback_and_null_safety() {
    let fig = plotato_figure_new(1, 1, 5.0, 3.5, 120.0);
    assert!(!fig.is_null());
    let x = [0.0, 1.0, 2.0];
    let y = [1.0, 2.0, 1.5];
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                x.as_ptr(),
                y.as_ptr(),
                x.len(),
                cstr("Wave").as_ptr(),
                ptr::null(),
                1.5,
            )
        },
        0
    );

    let ok_patch = cstr(
        r#"[
            {"op": "test", "path": "/schema_version", "value": 1},
            {"op": "replace", "path": "/suptitle", "value": "Patched C99"},
            {"op": "replace", "path": "/axes/0/config/title", "value": "Axis Patched"},
            {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
            {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 2.5}
        ]"#,
    );
    assert_eq!(
        unsafe { plotato_figure_apply_patch(fig, ok_patch.as_ptr()) },
        0
    );
    let after_ok = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
    assert!(after_ok.contains("Patched C99"));
    assert!(after_ok.contains("Axis Patched"));

    // Invalid patch (mid-patch test failure) must leave figure 100% untouched
    let bad_test = cstr(
        r#"[
            {"op": "replace", "path": "/suptitle", "value": "Should Not Commit"},
            {"op": "test", "path": "/axes/0/config/title", "value": "Nope"}
        ]"#,
    );
    assert_eq!(
        unsafe { plotato_figure_apply_patch(fig, bad_test.as_ptr()) },
        -1
    );
    assert!(last_error_string().unwrap().contains("test"));
    assert_eq!(
        take_buffer_string(unsafe { plotato_figure_to_json(fig) }),
        after_ok
    );

    // Invalid schema_version must roll back atomically
    let bad_schema = cstr(
        r#"[
            {"op": "replace", "path": "/suptitle", "value": "Should Not Commit"},
            {"op": "replace", "path": "/schema_version", "value": 99}
        ]"#,
    );
    assert_eq!(
        unsafe { plotato_figure_apply_patch(fig, bad_schema.as_ptr()) },
        -1
    );
    assert_eq!(
        take_buffer_string(unsafe { plotato_figure_to_json(fig) }),
        after_ok
    );

    // Null pointer and invalid UTF-8 guards
    assert_eq!(
        unsafe { plotato_figure_apply_patch(ptr::null_mut(), ok_patch.as_ptr()) },
        -1
    );
    assert_eq!(unsafe { plotato_figure_apply_patch(fig, ptr::null()) }, -1);
    let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
    assert_eq!(
        unsafe { plotato_figure_apply_patch(fig, bad_utf8.as_ptr().cast()) },
        -1
    );

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_streaming_telemetry_push_sync_and_delta_json() {
    let fig = plotato_figure_new(1, 1, 6.0, 3.5, 96.0);
    assert!(!fig.is_null());

    let lbl = cstr("Live Signal");
    let col = cstr("#2b5b84");
    let ds = cstr("minmax");
    let sid = unsafe {
        plotato_add_stream_line(
            fig,
            0,
            512,
            10.0,
            lbl.as_ptr(),
            col.as_ptr(),
            1.5,
            ds.as_ptr(),
            256,
        )
    };
    assert!(sid > 0, "expected valid stream id");

    assert_eq!(unsafe { plotato_stream_push(fig, sid, 0.0, 1.0) }, 0);
    let xs: Vec<f64> = (1..20).map(|i| i as f64 * 0.25).collect();
    let ys: Vec<f64> = xs.iter().map(|&x| (x * 2.0).sin()).collect();
    assert_eq!(
        unsafe { plotato_stream_push_batch(fig, sid, xs.as_ptr(), ys.as_ptr(), xs.len()) },
        0
    );

    let delta_buf = unsafe { plotato_stream_frame_delta_json(fig, 0) };
    let delta_str = take_buffer_string(delta_buf);
    assert!(delta_str.contains("\"protocol_version\":1"), "{delta_str}");
    assert!(delta_str.contains("\"Live Signal\""), "{delta_str}");
    assert!(delta_str.contains("\"len\":20"), "{delta_str}");

    // Syncing again with no new data reports 0 (no layout change)
    assert_eq!(unsafe { plotato_stream_sync(fig, 0) }, 0);

    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.starts_with("<svg"));

    assert_eq!(unsafe { plotato_stream_clear(fig, sid) }, 0);
    assert!(unsafe { plotato_stream_sync(fig, 0) } >= 0);

    // Null-safety guards
    assert_eq!(
        unsafe { plotato_stream_push(ptr::null_mut(), sid, 0.0, 0.0) },
        -1
    );
    assert_eq!(
        unsafe { plotato_stream_push_batch(fig, sid, ptr::null(), ys.as_ptr(), 2) },
        -1
    );
    assert_eq!(unsafe { plotato_stream_clear(fig, 9999) }, -1);

    unsafe { plotato_figure_free(fig) };
}

#[test]
fn ffi_grammar_build_figure_and_render_spec() {
    let spec_json = cstr(
        r#"{
            "aes": {"x": "x", "y": "y", "color": "grp"},
            "layers": [
                {"geom": "point", "size": 32.0},
                {"geom": "smooth", "method": {"kind": "ols"}, "se": true}
            ],
            "facet": {"kind": "grid", "rows": "row", "cols": "col", "share_x": true, "share_y": true},
            "labels": {"title": "FFI Grammar Grid", "xlabel": "X", "ylabel": "Y"}
        }"#,
    );

    let name_x = cstr("x");
    let name_y = cstr("y");
    let name_grp = cstr("grp");
    let name_row = cstr("row");
    let name_col = cstr("col");

    let x_vals: [f64; 8] = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
    let y_vals: [f64; 8] = [1.2, 2.1, 3.3, 4.4, 2.0, 3.1, 4.0, 5.2];
    let s_a = cstr("A");
    let s_b = cstr("B");
    let s_r1 = cstr("R1");
    let s_r2 = cstr("R2");
    let s_c1 = cstr("C1");
    let s_c2 = cstr("C2");
    let grp_ptrs = [
        s_a.as_ptr(),
        s_a.as_ptr(),
        s_b.as_ptr(),
        s_b.as_ptr(),
        s_a.as_ptr(),
        s_a.as_ptr(),
        s_b.as_ptr(),
        s_b.as_ptr(),
    ];
    let row_ptrs = [
        s_r1.as_ptr(),
        s_r1.as_ptr(),
        s_r1.as_ptr(),
        s_r1.as_ptr(),
        s_r2.as_ptr(),
        s_r2.as_ptr(),
        s_r2.as_ptr(),
        s_r2.as_ptr(),
    ];
    let col_ptrs = [
        s_c1.as_ptr(),
        s_c1.as_ptr(),
        s_c2.as_ptr(),
        s_c2.as_ptr(),
        s_c1.as_ptr(),
        s_c1.as_ptr(),
        s_c2.as_ptr(),
        s_c2.as_ptr(),
    ];

    let cols = [
        PlotatoGrammarColumn {
            name: name_x.as_ptr(),
            kind: 0,
            len: 8,
            f64_data: x_vals.as_ptr(),
            i64_data: ptr::null(),
            str_data: ptr::null(),
            bool_data: ptr::null(),
            valid_mask: ptr::null(),
        },
        PlotatoGrammarColumn {
            name: name_y.as_ptr(),
            kind: 0,
            len: 8,
            f64_data: y_vals.as_ptr(),
            i64_data: ptr::null(),
            str_data: ptr::null(),
            bool_data: ptr::null(),
            valid_mask: ptr::null(),
        },
        PlotatoGrammarColumn {
            name: name_grp.as_ptr(),
            kind: 2,
            len: 8,
            f64_data: ptr::null(),
            i64_data: ptr::null(),
            str_data: grp_ptrs.as_ptr(),
            bool_data: ptr::null(),
            valid_mask: ptr::null(),
        },
        PlotatoGrammarColumn {
            name: name_row.as_ptr(),
            kind: 2,
            len: 8,
            f64_data: ptr::null(),
            i64_data: ptr::null(),
            str_data: row_ptrs.as_ptr(),
            bool_data: ptr::null(),
            valid_mask: ptr::null(),
        },
        PlotatoGrammarColumn {
            name: name_col.as_ptr(),
            kind: 2,
            len: 8,
            f64_data: ptr::null(),
            i64_data: ptr::null(),
            str_data: col_ptrs.as_ptr(),
            bool_data: ptr::null(),
            valid_mask: ptr::null(),
        },
    ];

    let fig =
        unsafe { plotato_grammar_build_figure(spec_json.as_ptr(), cols.as_ptr(), cols.len()) };
    assert!(!fig.is_null());
    let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("FFI Grammar Grid"));
    unsafe { plotato_figure_free(fig) };

    let fmt_pdf = cstr("pdf");
    let pdf_buf = unsafe {
        plotato_render_grammar_spec(
            spec_json.as_ptr(),
            cols.as_ptr(),
            cols.len(),
            fmt_pdf.as_ptr(),
            120.0,
        )
    };
    assert!(!pdf_buf.ptr.is_null() && pdf_buf.len > 100);
    let head = unsafe { std::slice::from_raw_parts(pdf_buf.ptr, 4) };
    assert_eq!(head, b"%PDF");
    unsafe { plotato_free_buffer(pdf_buf) };
}

#[test]
fn ffi_render_tiff_and_tiff_cpu_lossless_and_validation() {
    let fig = plotato_figure_new(1, 1, 2.0, 1.5, 100.0);
    assert!(!fig.is_null());
    let xs = [0.0, 1.0, 2.0];
    let ys = [0.5, 1.5, 1.0];
    assert_eq!(
        unsafe {
            plotato_add_line(
                fig,
                0,
                xs.as_ptr(),
                ys.as_ptr(),
                3,
                ptr::null(),
                ptr::null(),
                1.5,
            )
        },
        0
    );

    // Default compression (NULL -> LZW), RGB8 (include_alpha = false), explicit DPI 150
    let tiff_lzw =
        take_buffer_bytes(unsafe { plotato_render_tiff_cpu(fig, 150.0, ptr::null(), false) });
    assert!(tiff_lzw.len() > 200);
    assert_eq!(&tiff_lzw[..4], b"II*\0");

    // Deflate + RGBA8 (include_alpha = true), dpi=0.0 uses figure DPI (100.0)
    let deflate = cstr("deflate");
    let tiff_def =
        take_buffer_bytes(unsafe { plotato_render_tiff(fig, 0.0, deflate.as_ptr(), true) });
    assert!(tiff_def.len() > 200);
    assert_eq!(&tiff_def[..4], b"II*\0");

    // Uncompressed ("none")
    let none = cstr("none");
    let tiff_none =
        take_buffer_bytes(unsafe { plotato_render_tiff_cpu(fig, 72.0, none.as_ptr(), false) });
    assert!(tiff_none.len() > 200);
    assert_eq!(&tiff_none[..4], b"II*\0");

    // Error handling: invalid DPI, unsupported compression, null figure
    let bad_dpi = unsafe { plotato_render_tiff_cpu(fig, -50.0, ptr::null(), false) };
    assert!(bad_dpi.ptr.is_null());
    assert!(
        last_error_string()
            .unwrap_or_default()
            .contains("invalid dpi")
    );

    let bad_comp = cstr("jpeg");
    let bad_comp_buf = unsafe { plotato_render_tiff_cpu(fig, 100.0, bad_comp.as_ptr(), false) };
    assert!(bad_comp_buf.ptr.is_null());
    assert!(
        last_error_string()
            .unwrap_or_default()
            .contains("unsupported TIFF compression")
    );

    let null_buf = unsafe { plotato_render_tiff(ptr::null(), 100.0, ptr::null(), false) };
    assert!(null_buf.ptr.is_null());

    unsafe { plotato_figure_free(fig) };
}
