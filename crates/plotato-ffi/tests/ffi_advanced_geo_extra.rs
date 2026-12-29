use std::ffi::CString;
use std::ptr;

use plotato_ffi::{
    PlotatoBuffer, plotato_add_bifurcation, plotato_add_bland_altman, plotato_add_chord,
    plotato_add_country_choropleth, plotato_add_curved_quiver, plotato_add_fixed_points,
    plotato_add_forest, plotato_add_geo_raster, plotato_add_geo_scalebar,
    plotato_add_geojson_choropleth, plotato_add_great_circle, plotato_add_north_arrow,
    plotato_add_radar, plotato_add_sankey, plotato_add_tissot, plotato_add_trajectory,
    plotato_add_volcano, plotato_figure_free, plotato_figure_new, plotato_free_buffer,
    plotato_render_svg, plotato_set_axes_geo, plotato_set_basemap,
};

struct BufGuard(Option<PlotatoBuffer>);

impl Drop for BufGuard {
    fn drop(&mut self) {
        if let Some(buf) = self.0.take()
            && !buf.ptr.is_null()
        {
            unsafe { plotato_free_buffer(buf) };
        }
    }
}

fn cstr(s: &str) -> CString {
    CString::new(s).unwrap()
}

#[test]
fn ffi_advanced_geo_dynamical_and_statistical_panels() {
    unsafe {
        let fig = plotato_figure_new(3, 3, 15.0, 11.0, 96.0);
        assert!(!fig.is_null());

        let blue = cstr("#2563eb");
        let red = cstr("#dc2626");

        // Panel 0: Radar chart
        let al1 = cstr("Speed");
        let al2 = cstr("Accuracy");
        let al3 = cstr("Memory");
        let al4 = cstr("Latency");
        let ax_lbls = [al1.as_ptr(), al2.as_ptr(), al3.as_ptr(), al4.as_ptr()];
        let sl1 = cstr("Model A");
        let sl2 = cstr("Model B");
        let s_lbls = [sl1.as_ptr(), sl2.as_ptr()];
        let s_flat = [0.8, 0.9, 0.7, 0.85, 0.6, 0.95, 0.8, 0.7];
        assert_eq!(
            plotato_add_radar(
                fig,
                0,
                ax_lbls.as_ptr(),
                4,
                s_lbls.as_ptr(),
                s_flat.as_ptr(),
                2,
                4,
                1,
                0.25,
            ),
            0
        );

        // Panel 1: Dynamical systems (fixed points, bifurcation, trajectory)
        let fpx = [0.0, 1.0, 2.0];
        let fpy = [0.0, 0.5, 0.0];
        let fp_stab = [0i32, 1, 2];
        let fl1 = cstr("S");
        let fl2 = cstr("U");
        let fl3 = cstr("H");
        let f_lbls = [fl1.as_ptr(), fl2.as_ptr(), fl3.as_ptr()];
        assert_eq!(
            plotato_add_fixed_points(
                fig,
                1,
                fpx.as_ptr(),
                fpy.as_ptr(),
                fp_stab.as_ptr(),
                f_lbls.as_ptr(),
                3,
                blue.as_ptr(),
                28.0,
            ),
            0
        );
        let bx = [0.0, 0.5, 1.0, 1.5, 2.0];
        let by = [0.0, 0.2, 0.6, 0.9, 1.1];
        let bstab = [1i32, 1, 0, 0, 1];
        assert_eq!(
            plotato_add_bifurcation(
                fig,
                1,
                bx.as_ptr(),
                by.as_ptr(),
                bstab.as_ptr(),
                5,
                red.as_ptr(),
                1.4,
                1
            ),
            0
        );
        assert_eq!(
            plotato_add_trajectory(
                fig,
                1,
                bx.as_ptr(),
                by.as_ptr(),
                5,
                blue.as_ptr(),
                1.2,
                2,
                cstr("Orbit").as_ptr()
            ),
            0
        );

        // Panel 2: Geo basemap + country choropleth + great circle + tissot + north arrow + scalebar
        assert_eq!(
            plotato_set_axes_geo(fig, 2, cstr("robinson").as_ptr(), 0.0, 0.0),
            0
        );
        assert_eq!(plotato_set_basemap(fig, 2, cstr("light").as_ptr()), 0);
        let c_us = cstr("USA");
        let c_de = cstr("DEU");
        let codes = [c_us.as_ptr(), c_de.as_ptr()];
        let cvals = [42.0, 78.0];
        assert_eq!(
            plotato_add_country_choropleth(
                fig,
                2,
                codes.as_ptr(),
                cvals.as_ptr(),
                2,
                cstr("Viridis").as_ptr(),
                0.0,
                100.0,
                cstr("#e2e8f0").as_ptr(),
            ),
            0
        );
        assert_eq!(
            plotato_add_great_circle(
                fig,
                2,
                -74.0,
                40.7,
                2.35,
                48.85,
                red.as_ptr(),
                1.4,
                2,
                cstr("NYC-PAR").as_ptr()
            ),
            0
        );
        let tlons = [-60.0, 0.0, 60.0];
        let tlats = [-30.0, 0.0, 45.0];
        assert_eq!(
            plotato_add_tissot(
                fig,
                2,
                tlons.as_ptr(),
                tlats.as_ptr(),
                3,
                500.0,
                blue.as_ptr(),
                0.35
            ),
            0
        );
        assert_eq!(
            plotato_add_north_arrow(fig, 2, 0.92, 0.88, 0.08, cstr("N").as_ptr()),
            0
        );
        assert_eq!(
            plotato_add_geo_scalebar(fig, 2, 0.1, 0.1, 1000.0, cstr("km").as_ptr()),
            0
        );

        // Panel 3: GeoJSON choropleth + Geo raster
        assert_eq!(
            plotato_set_axes_geo(fig, 3, cstr("plate_carree").as_ptr(), 0.0, 0.0),
            0
        );
        let gj = cstr(
            r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"val":12.5},"geometry":{"type":"Polygon","coordinates":[[[-20,-10],[20,-10],[20,10],[-20,10],[-20,-10]]]}}]}"#,
        );
        assert_eq!(
            plotato_add_geojson_choropleth(
                fig,
                3,
                gj.as_ptr(),
                cstr("val").as_ptr(),
                cstr("Plasma").as_ptr(),
                0.0,
                25.0,
                cstr("#cbd5e1").as_ptr(),
            ),
            0
        );
        let gr = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            plotato_add_geo_raster(
                fig,
                3,
                gr.as_ptr(),
                2,
                3,
                -40.0,
                40.0,
                -20.0,
                20.0,
                cstr("Viridis").as_ptr(),
                0.0,
                6.0,
                cstr("bilinear").as_ptr(),
                f64::NAN,
                8,
                12,
                0.7,
            ),
            0
        );

        // Panel 4: Sankey
        let s_src = [cstr("A"), cstr("A"), cstr("B")];
        let s_dst = [cstr("C"), cstr("D"), cstr("D")];
        let s_src_p = [s_src[0].as_ptr(), s_src[1].as_ptr(), s_src[2].as_ptr()];
        let s_dst_p = [s_dst[0].as_ptr(), s_dst[1].as_ptr(), s_dst[2].as_ptr()];
        let s_vals = [10.0, 15.0, 8.0];
        assert_eq!(
            plotato_add_sankey(
                fig,
                4,
                s_src_p.as_ptr(),
                s_dst_p.as_ptr(),
                s_vals.as_ptr(),
                3,
                0.08,
                0.05,
                0.45,
                1
            ),
            0
        );

        // Panel 5: Chord
        let c_mat = [0.0, 5.0, 3.0, 4.0, 0.0, 6.0, 2.0, 7.0, 0.0];
        let c_lbls = [cstr("X"), cstr("Y"), cstr("Z")];
        let c_ptrs = [c_lbls[0].as_ptr(), c_lbls[1].as_ptr(), c_lbls[2].as_ptr()];
        assert_eq!(
            plotato_add_chord(fig, 5, c_mat.as_ptr(), 3, c_ptrs.as_ptr(), 4.0, 0.65),
            0
        );

        // Panel 6: Volcano + Curved Quiver (on panel 7) + Forest + Bland-Altman (panel 8)
        let lfc = [-2.5, -0.4, 0.2, 2.8];
        let pvs = [1e-6, 0.4, 0.8, 1e-8];
        let v_lbls = [cstr("G1"), cstr("G2"), cstr("G3"), cstr("G4")];
        let v_ptrs = [
            v_lbls[0].as_ptr(),
            v_lbls[1].as_ptr(),
            v_lbls[2].as_ptr(),
            v_lbls[3].as_ptr(),
        ];
        assert_eq!(
            plotato_add_volcano(
                fig,
                6,
                lfc.as_ptr(),
                pvs.as_ptr(),
                v_ptrs.as_ptr(),
                4,
                1.0,
                0.05,
                2
            ),
            0
        );

        let qx = [0.0, 1.0, 2.0];
        let qy = [0.0, 1.0, 2.0];
        let qu = [1.0, 0.5, 0.0, 0.5, 0.0, -0.5, 0.0, -0.5, -1.0];
        let qv = [0.0, 0.5, 1.0, -0.5, 0.0, 0.5, -1.0, -0.5, 0.0];
        assert_eq!(
            plotato_add_curved_quiver(
                fig,
                7,
                qx.as_ptr(),
                3,
                qy.as_ptr(),
                3,
                qu.as_ptr(),
                qv.as_ptr(),
                0.8,
                cstr("Viridis").as_ptr()
            ),
            0
        );

        let f_est = [0.8, 1.2, 1.5];
        let f_lo = [0.5, 0.9, 1.1];
        let f_hi = [1.1, 1.5, 1.9];
        let f_w = [10.0, 25.0, 15.0];
        let f_st = [cstr("S1"), cstr("S2"), cstr("S3")];
        let f_stp = [f_st[0].as_ptr(), f_st[1].as_ptr(), f_st[2].as_ptr()];
        assert_eq!(
            plotato_add_forest(
                fig,
                8,
                f_stp.as_ptr(),
                f_est.as_ptr(),
                f_lo.as_ptr(),
                f_hi.as_ptr(),
                f_w.as_ptr(),
                3,
                1.0,
                1
            ),
            0
        );
        let m1 = [1.0, 2.0, 3.0, 4.0, 5.0];
        let m2 = [1.1, 1.9, 3.2, 3.8, 5.1];
        assert_eq!(
            plotato_add_bland_altman(fig, 8, m1.as_ptr(), m2.as_ptr(), 5, 1.96, 1),
            0
        );

        // Error checks for invalid inputs
        assert_eq!(
            plotato_set_basemap(fig, 2, cstr("no_such_basemap").as_ptr()),
            -1
        );
        assert_eq!(
            plotato_add_north_arrow(ptr::null_mut(), 2, 0.5, 0.5, 0.1, ptr::null()),
            -1
        );

        let svg = BufGuard(Some(plotato_render_svg(fig)));
        let raw = svg.0.as_ref().unwrap();
        assert!(!raw.ptr.is_null() && raw.len > 200);
        let svg_str = std::str::from_utf8(std::slice::from_raw_parts(raw.ptr, raw.len))
            .expect("SVG must be valid UTF-8");
        assert!(
            svg_str.starts_with("<svg")
                && svg_str.trim_end().ends_with("</svg>")
                && svg_str.contains("<path")
                && svg_str.contains("Speed"),
            "rendered FFI SVG must contain real SVG geometry and Radar label"
        );
        drop(svg);
        plotato_figure_free(fig);
    }
}
