use super::*;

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
