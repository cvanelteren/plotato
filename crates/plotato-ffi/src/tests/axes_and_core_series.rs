use super::*;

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
