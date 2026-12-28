use super::*;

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
