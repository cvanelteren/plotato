use super::*;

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
