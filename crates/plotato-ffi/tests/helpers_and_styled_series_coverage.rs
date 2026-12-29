use std::ffi::CString;
use std::ptr;

use plotato_ffi::{
    PlotatoBarOpts, PlotatoBuffer, PlotatoHeatmapOpts, PlotatoLineOpts, PlotatoScatterOpts,
    plotato_add_bar_styled, plotato_add_heatmap_styled, plotato_add_line_styled,
    plotato_add_scatter_styled, plotato_add_series_colorbar, plotato_figure_free,
    plotato_figure_new, plotato_free_buffer, plotato_render_svg, plotato_set_axes_limits,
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
fn ffi_styled_series_half_nan_limits_and_series_colorbar_cover_helpers() {
    unsafe {
        let fig = plotato_figure_new(2, 2, 10.0, 8.0, 96.0);
        assert!(!fig.is_null());

        let x = [0.0, 1.0, 2.0, 3.0];
        let y = [1.0, 3.0, 2.0, 4.0];

        // Panel 0: styled line (all step modes + linestyles + markers + error paths)
        for (ls, mk, st) in [
            ("dashed", "circle", "pre"),
            ("dotted", "square", "post"),
            ("dashdot", "triangle_up", "mid"),
            ("solid", "diamond", "none"),
        ] {
            let ls_c = cstr(ls);
            let mk_c = cstr(mk);
            let st_c = cstr(st);
            let opts = PlotatoLineOpts {
                linestyle: ls_c.as_ptr(),
                marker: mk_c.as_ptr(),
                alpha: 0.85,
                step: st_c.as_ptr(),
            };
            assert_eq!(
                plotato_add_line_styled(
                    fig,
                    0,
                    x.as_ptr(),
                    y.as_ptr(),
                    4,
                    cstr("L").as_ptr(),
                    cstr("#2563eb").as_ptr(),
                    1.3,
                    &opts,
                ),
                0
            );
        }
        // Invalid step mode / linestyle errors
        let bad_step = cstr("invalid_step");
        let bad_opts = PlotatoLineOpts {
            linestyle: ptr::null(),
            marker: ptr::null(),
            alpha: 1.0,
            step: bad_step.as_ptr(),
        };
        assert_eq!(
            plotato_add_line_styled(
                fig,
                0,
                x.as_ptr(),
                y.as_ptr(),
                4,
                ptr::null(),
                ptr::null(),
                1.0,
                &bad_opts
            ),
            -1
        );

        // Single-bound NaN limits -> exercises axes_data_bounds in helpers.rs!
        assert_eq!(
            plotato_set_axes_limits(fig, 0, 0.0, f64::NAN, f64::NAN, 5.0),
            0
        );
        // Single-bound on empty axes 3 without data -> must fail cleanly
        assert_eq!(
            plotato_set_axes_limits(fig, 3, 0.0, f64::NAN, f64::NAN, f64::NAN),
            -1
        );

        // Panel 1: styled scatter with c_values + colormap + series colorbar
        let cvals = [10.0, 20.0, 30.0, 40.0];
        let mk_s = cstr("star");
        let cm_s = cstr("Plasma");
        let sc_opts = PlotatoScatterOpts {
            marker: mk_s.as_ptr(),
            alpha: 0.9,
            c_values: cvals.as_ptr(),
            cmap: cm_s.as_ptr(),
        };
        assert_eq!(
            plotato_add_scatter_styled(
                fig,
                1,
                x.as_ptr(),
                y.as_ptr(),
                4,
                32.0,
                cstr("Sc").as_ptr(),
                ptr::null(),
                &sc_opts,
            ),
            0
        );
        assert_eq!(
            plotato_add_series_colorbar(fig, 1, 0, cstr("right").as_ptr(), cstr("CVal").as_ptr()),
            0
        );
        // Auto-select latest mappable (-1)
        assert_eq!(
            plotato_add_series_colorbar(fig, 1, -1, cstr("top").as_ptr(), ptr::null()),
            0
        );

        // Panel 2: styled bar (horizontal, bottoms, hatch, category_labels)
        let bottoms = [0.5, 0.5, 0.5, 0.5];
        let hatch = cstr("/");
        let c0 = cstr("A");
        let c1 = cstr("B");
        let c2 = cstr("C");
        let c3 = cstr("D");
        let cats = [c0.as_ptr(), c1.as_ptr(), c2.as_ptr(), c3.as_ptr()];
        let bar_opts = PlotatoBarOpts {
            horizontal: 1,
            bottoms: bottoms.as_ptr(),
            hatch: hatch.as_ptr(),
            category_labels: cats.as_ptr(),
        };
        assert_eq!(
            plotato_add_bar_styled(
                fig,
                2,
                x.as_ptr(),
                y.as_ptr(),
                4,
                0.6,
                cstr("Bars").as_ptr(),
                cstr("#16a34a").as_ptr(),
                &bar_opts,
            ),
            0
        );

        // Panel 3: styled heatmap (interpolation modes + extent + origin_lower + series colorbar)
        let z = [0.0, 1.0, 2.0, 3.0];
        for interp in ["nearest", "bilinear"] {
            let ic = cstr(interp);
            let hm_opts = PlotatoHeatmapOpts {
                vmin: 0.0,
                vmax: 4.0,
                has_extent: 1,
                extent: [0.0, 4.0, 0.0, 4.0],
                origin_lower: 1,
                interpolation: ic.as_ptr(),
            };
            assert_eq!(
                plotato_add_heatmap_styled(
                    fig,
                    3,
                    z.as_ptr(),
                    2,
                    2,
                    cstr("Viridis").as_ptr(),
                    &hm_opts,
                ),
                0
            );
        }
        let bad_interp = cstr("bad_interp");
        let bad_hm = PlotatoHeatmapOpts {
            vmin: f64::NAN,
            vmax: f64::NAN,
            has_extent: 0,
            extent: [0.0; 4],
            origin_lower: 0,
            interpolation: bad_interp.as_ptr(),
        };
        assert_eq!(
            plotato_add_heatmap_styled(fig, 3, z.as_ptr(), 2, 2, ptr::null(), &bad_hm),
            -1
        );
        assert_eq!(
            plotato_add_series_colorbar(fig, 3, 0, cstr("bottom").as_ptr(), cstr("Z").as_ptr()),
            0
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
                && svg_str.contains("<rect")
                && svg_str.contains("CVal"),
            "rendered styled-series SVG must contain real SVG paths, rects, and colorbar label"
        );
        drop(svg);
        plotato_figure_free(fig);
    }
}
