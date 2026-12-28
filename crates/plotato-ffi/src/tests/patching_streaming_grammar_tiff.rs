use super::*;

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
