//! Generic binary-buffer C99 FFI entrypoint for [`plotato_core::LayerSpec`].
//!
//! Large numeric arrays cross the C ABI as raw little-endian byte buffers and never pass
//! through JSON.

use plotato_core::LayerSpec;

use crate::prelude::*;
use crate::*;

/// Attach a 3D or multidimensional [`LayerSpec`] decoded from UTF-8 `meta_json` and
/// `n_buffers` named little-endian binary buffers (`buffer_names[i]`, `buffer_ptrs[i]`,
/// `buffer_lens[i]`) onto `axes_id`.
///
/// Returns `0` on success, `-1` on error (retrievable via [`plotato_last_error`]).
///
/// # Safety
/// - `fig` must be a valid handle returned by `plotato_figure_new` (or null, returning `-1`).
/// - `meta_json` must be a valid NUL-terminated UTF-8 C string.
/// - When `n_buffers > 0`, `buffer_names`, `buffer_ptrs`, and `buffer_lens` must point to
///   arrays of at least `n_buffers` entries; each `buffer_names[i]` must be a valid UTF-8 C
///   string, and each `buffer_ptrs[i]` with `buffer_lens[i] > 0` must point to at least
///   `buffer_lens[i]` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_layer(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    meta_json: *const c_char,
    buffer_names: *const *const c_char,
    buffer_ptrs: *const *const u8,
    buffer_lens: *const usize,
    n_buffers: usize,
) -> i32 {
    clear_last_error();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Some(fig_ref) = (unsafe { fig.as_mut() }) else {
            return Err("plotato_add_layer: null figure handle".to_string());
        };
        if meta_json.is_null() {
            return Err("plotato_add_layer: null meta_json".to_string());
        }
        let meta = unsafe { CStr::from_ptr(meta_json) }
            .to_str()
            .map_err(|e| format!("plotato_add_layer: invalid UTF-8 in meta_json: {e}"))?;

        if n_buffers > 1024 {
            return Err(format!(
                "plotato_add_layer: n_buffers ({n_buffers}) exceeds maximum (1024)"
            ));
        }

        let mut bufs: Vec<(&str, &[u8])> = Vec::with_capacity(n_buffers);
        if n_buffers > 0 {
            if buffer_names.is_null() || buffer_ptrs.is_null() || buffer_lens.is_null() {
                return Err(
                    "plotato_add_layer: null buffer array pointer with n_buffers > 0".to_string(),
                );
            }
            for i in 0..n_buffers {
                let name_ptr = unsafe { *buffer_names.add(i) };
                if name_ptr.is_null() {
                    return Err(format!("plotato_add_layer: buffer_names[{i}] is null"));
                }
                let name = unsafe { CStr::from_ptr(name_ptr) }.to_str().map_err(|e| {
                    format!("plotato_add_layer: invalid UTF-8 in buffer_names[{i}]: {e}")
                })?;
                let len = unsafe { *buffer_lens.add(i) };
                let data_ptr = unsafe { *buffer_ptrs.add(i) };
                let bytes = if len == 0 {
                    &[][..]
                } else {
                    if data_ptr.is_null() {
                        return Err(format!(
                            "plotato_add_layer: buffer_ptrs[{i}] ('{name}') is null with len {len}"
                        ));
                    }
                    unsafe { slice::from_raw_parts(data_ptr, len) }
                };
                bufs.push((name, bytes));
            }
        }

        let layer = LayerSpec::from_meta_and_buffers(meta, &bufs).map_err(|e| e.to_string())?;
        let ax = fig_ref
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("plotato_add_layer: unknown axes_id {axes_id}"))?;
        ax.series.push(SeriesSpec::Layer(Box::new(layer)));
        Ok(())
    }));

    match res {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            set_last_error(msg);
            -1
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            -1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn ffi_add_layer_mesh_volume_and_error_cases() {
        let fig = plotato_figure_new(1, 1, 6.0, 4.0, 100.0);
        assert!(!fig.is_null());

        let mut pos_bytes = Vec::new();
        for [x, y, z] in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]] {
            pos_bytes.extend_from_slice(&x.to_le_bytes());
            pos_bytes.extend_from_slice(&y.to_le_bytes());
            pos_bytes.extend_from_slice(&z.to_le_bytes());
        }
        let mut idx_bytes = Vec::new();
        for v in [0_u32, 1, 2] {
            idx_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let meta = CString::new(r#"{"kind":"mesh","common":{"label":"ffi-mesh"}}"#).unwrap();
        let n0 = CString::new("positions").unwrap();
        let n1 = CString::new("indices").unwrap();
        let names = [n0.as_ptr(), n1.as_ptr()];
        let ptrs = [pos_bytes.as_ptr(), idx_bytes.as_ptr()];
        let lens = [pos_bytes.len(), idx_bytes.len()];

        let rc = unsafe {
            plotato_add_layer(
                fig,
                0,
                meta.as_ptr(),
                names.as_ptr(),
                ptrs.as_ptr(),
                lens.as_ptr(),
                2,
            )
        };
        assert_eq!(rc, 0);

        // Volume via binary float buffer
        let mut vol_bytes = Vec::new();
        for v in [0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
            vol_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let vmeta =
            CString::new(r#"{"kind":"volume","dims":[2,2,2],"extent":[0,1,0,1,0,1],"mode":"mip"}"#)
                .unwrap();
        let vn0 = CString::new("values").unwrap();
        let vnames = [vn0.as_ptr()];
        let vptrs = [vol_bytes.as_ptr()];
        let vlens = [vol_bytes.len()];
        let vrc = unsafe {
            plotato_add_layer(
                fig,
                0,
                vmeta.as_ptr(),
                vnames.as_ptr(),
                vptrs.as_ptr(),
                vlens.as_ptr(),
                1,
            )
        };
        assert_eq!(vrc, 0);

        // Error cases: null fig, unknown axes_id, misaligned buffer
        assert_eq!(
            unsafe {
                plotato_add_layer(
                    ptr::null_mut(),
                    0,
                    meta.as_ptr(),
                    names.as_ptr(),
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    2,
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                plotato_add_layer(
                    fig,
                    99,
                    meta.as_ptr(),
                    names.as_ptr(),
                    ptrs.as_ptr(),
                    lens.as_ptr(),
                    2,
                )
            },
            -1
        );
        let bad_lens = [3usize];
        assert_eq!(
            unsafe {
                plotato_add_layer(
                    fig,
                    0,
                    vmeta.as_ptr(),
                    vnames.as_ptr(),
                    vptrs.as_ptr(),
                    bad_lens.as_ptr(),
                    1,
                )
            },
            -1
        );

        unsafe { plotato_figure_free(fig) };
    }
}
