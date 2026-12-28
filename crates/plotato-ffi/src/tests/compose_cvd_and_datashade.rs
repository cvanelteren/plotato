use super::*;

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
