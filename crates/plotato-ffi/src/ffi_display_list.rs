//! C99 FFI entrypoint for backend-agnostic 2D [`plotato_core::DisplayList`] layers.

use plotato_core::display_list::DisplayList;

use crate::prelude::*;
use crate::*;

/// Parse a UTF-8 JSON object into a validated [`DisplayList`] directly via `serde_json`.
fn parse_display_list_json(raw_json: &str) -> Result<DisplayList, String> {
    let trimmed = raw_json.trim();
    if !trimmed.starts_with('{') {
        serde_json::from_str::<serde_json::Value>(trimmed)
            .map_err(|e| format!("plotato_add_display_list_json: invalid JSON: {e}"))?;
        return Err(
            "plotato_add_display_list_json: display_list_json must be a JSON object".to_string(),
        );
    }

    let display_list: DisplayList = serde_json::from_str(trimmed)
        .map_err(|e| format!("plotato_add_display_list_json: invalid DisplayList schema: {e}"))?;
    display_list
        .validate()
        .map_err(|e| format!("plotato_add_display_list_json: {e}"))?;
    Ok(display_list)
}

/// Attach a backend-agnostic 2D [`DisplayList`] decoded from UTF-8 JSON onto `axes_id`.
///
/// Validates the decoded display list (balanced `PushClip`/`PopClip`, finite coordinates,
/// positive text sizes, and matching raster byte lengths) before attaching it to the axes.
/// Pass `i32::MIN` for `zorder` to use the default insertion-order z-order.
///
/// Returns `0` on success, `-1` on error (retrievable via [`plotato_last_error`]).
///
/// # Safety
/// - `fig` must be a valid mutable handle returned by [`plotato_figure_new`] (or null,
///   in which case `-1` is returned and the error message is recorded).
/// - `display_list_json` must be a valid NUL-terminated UTF-8 C string (non-null).
/// - `label` and `legend_color` may be null; when non-null, each must point to a valid
///   NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_display_list_json(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    display_list_json: *const c_char,
    label: *const c_char,
    legend_color: *const c_char,
    zorder: i32,
) -> i32 {
    run_status(|| {
        let fig_ref = unsafe { with_fig_mut(fig)? };
        let raw_json = unsafe { cstr_nonempty_ref(display_list_json, "display_list_json") }?
            .ok_or_else(|| {
                "plotato_add_display_list_json: display_list_json must be non-null and non-empty"
                    .to_string()
            })?;
        let display_list = parse_display_list_json(raw_json)?;

        let parsed_label = unsafe { cstr_nonempty(label, "label") }?;
        let parsed_color = match unsafe { cstr_nonempty_ref(legend_color, "legend_color") }? {
            Some(c) => {
                let parsed = parse_color_with_cycle(c, &fig_ref.spec.theme.cycle)
                    .map_err(|e| format!("plotato_add_display_list_json: invalid color: {e}"))?;
                Some(parsed)
            }
            None => None,
        };

        let ax = fig_ref
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("plotato_add_display_list_json: unknown axes_id {axes_id}"))?;
        let eff_zorder = if zorder == i32::MIN {
            ax.series.len() as i32
        } else {
            zorder
        };
        ax.series.push(SeriesSpec::DisplayList {
            display_list,
            label: parsed_label,
            legend_color: parsed_color,
            zorder: eff_zorder,
        });
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn ffi_add_display_list_json_roundtrips_and_validates() {
        let fig = plotato_figure_new(1, 1, 5.5, 4.0, 100.0);
        assert!(!fig.is_null());

        let valid_json = r#"{
            "commands": [
                {
                    "Rect": {
                        "rect": {"x": 1.0, "y": 1.0, "width": 3.0, "height": 2.0},
                        "fill": {"color": {"r": 0.15, "g": 0.39, "b": 0.92, "a": 1.0}, "alpha": 0.85},
                        "stroke": {"color": {"r": 0.1, "g": 0.1, "b": 0.1, "a": 1.0}, "width_pt": 1.0}
                    }
                },
                {
                    "Text": {
                        "x": 2.5,
                        "y": 2.0,
                        "text": "FFI Box",
                        "style": {"font_size_pt": 9.0, "color": {"r": 0.1, "g": 0.1, "b": 0.1, "a": 1.0}}
                    }
                }
            ],
            "bounds_override": [[0.0, 5.0], [0.0, 4.0]]
        }"#;
        let c_json = CString::new(valid_json).expect("cstring");
        let c_label = CString::new("FFI Recipe").expect("cstring");
        let c_color = CString::new("#2563eb").expect("cstring");

        let rc = unsafe {
            plotato_add_display_list_json(
                fig,
                0,
                c_json.as_ptr(),
                c_label.as_ptr(),
                c_color.as_ptr(),
                i32::MIN,
            )
        };
        assert_eq!(rc, 0, "expected success adding valid DisplayList JSON");

        // Render SVG via FFI and confirm output contains recipe text.
        let svg_buf = unsafe { plotato_render_svg(fig) };
        assert!(!svg_buf.ptr.is_null() && svg_buf.len > 100);
        let svg_str = unsafe {
            std::str::from_utf8(std::slice::from_raw_parts(svg_buf.ptr, svg_buf.len))
                .expect("utf8 svg")
                .to_string()
        };
        unsafe { plotato_free_buffer(svg_buf) };
        assert!(svg_str.starts_with("<svg"));
        assert!(svg_str.contains("FFI Box"));

        // Invalid DisplayList (unbalanced PopClip) returns -1 with error message.
        let bad_json = CString::new(r#"{"commands":["PopClip"]}"#).expect("cstring");
        let bad_rc = unsafe {
            plotato_add_display_list_json(fig, 0, bad_json.as_ptr(), ptr::null(), ptr::null(), 0)
        };
        assert_eq!(bad_rc, -1, "unbalanced PopClip must return -1");
        let err_ptr = plotato_last_error();
        assert!(!err_ptr.is_null());
        let err_msg = unsafe { CStr::from_ptr(err_ptr) }.to_str().unwrap_or("");
        assert!(
            err_msg.contains("PopClip"),
            "unexpected error message: {err_msg}"
        );

        // Non-object JSON and bad pointers return -1 cleanly.
        let arr_json = CString::new("[1, 2, 3]").expect("cstring");
        assert_eq!(
            unsafe {
                plotato_add_display_list_json(
                    fig,
                    0,
                    arr_json.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                plotato_add_display_list_json(
                    ptr::null_mut(),
                    0,
                    c_json.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    0,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                plotato_add_display_list_json(fig, 99, c_json.as_ptr(), ptr::null(), ptr::null(), 0)
            },
            -1
        );

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ffi_layout_cache_populates_across_exports_and_invalidates_on_mutation() {
        let fig = plotato_figure_new(1, 1, 5.0, 3.5, 96.0);
        assert!(!fig.is_null());
        unsafe {
            assert!(!(*fig).has_cached_layout());
            let xs = [0.0_f64, 1.0, 2.0];
            let ys = [0.5_f64, 1.5, 1.0];
            assert_eq!(
                plotato_add_line(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    xs.len(),
                    ptr::null(),
                    ptr::null(),
                    1.5
                ),
                0
            );
            assert!(!(*fig).has_cached_layout());

            let svg = plotato_render_svg(fig);
            assert!(!svg.ptr.is_null() && svg.len > 50);
            plotato_free_buffer(svg);
            assert!((*fig).has_cached_layout());

            let pdf = plotato_render_pdf(fig);
            assert!(!pdf.ptr.is_null() && pdf.len > 50);
            plotato_free_buffer(pdf);
            assert!((*fig).has_cached_layout());

            // Any mutating FFI call invalidates the layout cache immediately.
            let title = CString::new("Mutated Title").expect("cstr");
            assert_eq!(plotato_figure_set_suptitle(fig, title.as_ptr()), 0);
            assert!(!(*fig).has_cached_layout());

            let svg2 = plotato_render_svg(fig);
            let svg2_str = std::str::from_utf8(std::slice::from_raw_parts(svg2.ptr, svg2.len))
                .expect("utf8")
                .to_string();
            plotato_free_buffer(svg2);
            assert!(svg2_str.contains("Mutated Title"));
            assert!((*fig).has_cached_layout());

            plotato_figure_free(fig);
        }
    }
}
