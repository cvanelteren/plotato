//! C99 FFI entry points for the Rust-native declarative grammar and `FacetGrid` engine.

use crate::prelude::*;
use crate::*;
use plotato_grammar::{Column, Table, compile_grammar_json};

/// Columnar data descriptor passed across the C99 ABI to declarative grammar entry points.
///
/// `kind` selects the active typed pointer:
/// - `0`: `f64_data` (`const double *`)
/// - `1`: `i64_data` (`const int64_t *`)
/// - `2`: `str_data` (`const char *const *`, NULL entries represent missing values)
/// - `3`: `bool_data` (`const uint8_t *`, 0 = false, nonzero = true)
///
/// When `valid_mask` is non-NULL, byte `valid_mask[i] == 0` marks row `i` as missing/null.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlotatoGrammarColumn {
    pub name: *const c_char,
    pub kind: i32,
    pub len: usize,
    pub f64_data: *const f64,
    pub i64_data: *const i64,
    pub str_data: *const *const c_char,
    pub bool_data: *const u8,
    pub valid_mask: *const u8,
}

const MAX_I64_SLICE_LEN: usize = (isize::MAX as usize) / std::mem::size_of::<i64>();
const MAX_U8_SLICE_LEN: usize = isize::MAX as usize;
const MAX_PTR_SLICE_LEN: usize = (isize::MAX as usize) / std::mem::size_of::<*const c_char>();
const MAX_GRAMMAR_COLUMNS: usize =
    (isize::MAX as usize) / std::mem::size_of::<PlotatoGrammarColumn>();

/// Copy `n` `i64` values from a foreign pointer into an owned `Vec<i64>` with null,
/// length, capacity, and alignment checks.
///
/// # Safety
/// When `n > 0`, `ptr` must be valid for reads of `n * std::mem::size_of::<i64>()` bytes
/// for the duration of this call.
unsafe fn copy_i64_slice(ptr: *const i64, n: usize, name: &str) -> Result<Vec<i64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > MAX_I64_SLICE_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum addressable i64 slice length ({MAX_I64_SLICE_LEN})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} i64 values for `{name}`"))?;
    if ptr.is_aligned() {
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    } else {
        for i in 0..n {
            out.push(unsafe { ptr.add(i).read_unaligned() });
        }
    }
    Ok(out)
}

/// Copy `n` `u8` values from a foreign pointer into an owned `Vec<u8>` with null,
/// length, and capacity checks.
///
/// # Safety
/// When `n > 0`, `ptr` must be valid for reads of `n` bytes for the duration of this call.
unsafe fn copy_u8_slice(ptr: *const u8, n: usize, name: &str) -> Result<Vec<u8>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > MAX_U8_SLICE_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum addressable u8 slice length ({MAX_U8_SLICE_LEN})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} bytes for `{name}`"))?;
    out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    Ok(out)
}

unsafe fn table_from_ffi_columns(
    columns: *const PlotatoGrammarColumn,
    n_columns: usize,
) -> Result<Option<Table>, String> {
    if n_columns == 0 {
        return Ok(None);
    }
    if columns.is_null() {
        return Err(format!(
            "columns pointer is null with n_columns = {n_columns}"
        ));
    }
    if n_columns > MAX_GRAMMAR_COLUMNS {
        return Err(format!(
            "n_columns ({n_columns}) exceeds maximum addressable column descriptor count ({MAX_GRAMMAR_COLUMNS})"
        ));
    }
    let mut table = Table::new();
    for c in 0..n_columns {
        let desc = unsafe { columns.add(c).read_unaligned() };
        let name = unsafe { cstr_nonempty(desc.name, "column.name") }?
            .ok_or_else(|| format!("column[{c}].name must be non-empty"))?;
        let n = desc.len;
        let valid_opt = if !desc.valid_mask.is_null() && n > 0 {
            let mask_name = format!("{name}.valid_mask");
            Some(unsafe { copy_u8_slice(desc.valid_mask, n, &mask_name)? })
        } else {
            None
        };

        let col = match desc.kind {
            0 => {
                // Float64
                let mut vals = unsafe { copy_f64_slice(desc.f64_data, n, &name)? };
                if let Some(ref mask) = valid_opt {
                    for (v, &m) in vals.iter_mut().zip(mask.iter()) {
                        if m == 0 {
                            *v = f64::NAN;
                        }
                    }
                }
                Column::from_f64(vals)
            }
            1 => {
                // Int64
                let vals = unsafe { copy_i64_slice(desc.i64_data, n, &name)? };
                if let Some(ref mask) = valid_opt {
                    let opt_vals = vals
                        .into_iter()
                        .zip(mask.iter())
                        .map(|(v, &m)| if m == 0 { None } else { Some(v) });
                    Column::from_opt_i64(opt_vals)
                } else {
                    Column::from_i64(vals)
                }
            }
            2 => {
                // Utf8
                if n > 0 && desc.str_data.is_null() {
                    return Err(format!("column {name:?} has null str_data with len={n}"));
                }
                if n > MAX_PTR_SLICE_LEN {
                    return Err(format!(
                        "length {n} for `{name}` exceeds maximum addressable pointer slice length ({MAX_PTR_SLICE_LEN})"
                    ));
                }
                let mut out: Vec<Option<String>> = Vec::new();
                out.try_reserve_exact(n)
                    .map_err(|_| format!("failed to allocate {n} string entries for `{name}`"))?;
                for i in 0..n {
                    if let Some(ref mask) = valid_opt
                        && mask[i] == 0
                    {
                        out.push(None);
                        continue;
                    }
                    let elem = unsafe { desc.str_data.add(i).read_unaligned() };
                    let s = unsafe { cstr_optional(elem, &name)? };
                    out.push(s);
                }
                Column::Utf8(out.into())
            }
            3 => {
                // Bool
                let raw = unsafe { copy_u8_slice(desc.bool_data, n, &name)? };
                let out: Vec<Option<bool>> = raw
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        if let Some(ref mask) = valid_opt
                            && mask[i] == 0
                        {
                            None
                        } else {
                            Some(b != 0)
                        }
                    })
                    .collect();
                Column::Bool(out.into())
            }
            other => {
                return Err(format!(
                    "column {name:?} has invalid kind {other} (expected 0=f64, 1=i64, 2=utf8, 3=bool)"
                ));
            }
        };
        table.add_column(name, col).map_err(|e| e.to_string())?;
    }
    Ok(Some(table))
}

/// Compile a declarative grammar JSON specification and optional zero-copy columnar buffers
/// into an owned [`PlotatoFigure`].
///
/// Pass `columns = NULL, n_columns = 0` when the JSON spec embeds an inline `"data"` object.
/// Release the returned handle with [`plotato_figure_free`]. Returns `NULL` on error.
///
/// # Safety
/// - Any non-null C string pointer (`spec_json`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`columns`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_grammar_build_figure(
    spec_json: *const c_char,
    columns: *const PlotatoGrammarColumn,
    n_columns: usize,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        let json_str = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-empty".to_string())?;
        let table = unsafe { table_from_ffi_columns(columns, n_columns)? };
        let spec = compile_grammar_json(&json_str, table.as_ref()).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure::from_spec(spec))))
    })
}

/// Compile and render a declarative grammar JSON specification + optional columnar buffers
/// directly to the requested output format (`"svg"`, `"pdf"`, `"png"`, `"png_cpu"`, `"html"`,
/// `"embed_html"`, or `"json"`).
///
/// Pass `format = NULL` to default to `"svg"`, and `dpi == 0.0` to use the figure's DPI.
/// Release the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - Any non-null C string pointer (`spec_json`, `format`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`columns`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_grammar_spec(
    spec_json: *const c_char,
    columns: *const PlotatoGrammarColumn,
    n_columns: usize,
    format: *const c_char,
    dpi: f64,
) -> PlotatoBuffer {
    run_buffer(|| {
        let json_str = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-empty".to_string())?;
        let fmt_str = unsafe { cstr_nonempty(format, "format") }?
            .unwrap_or_else(|| "svg".to_string())
            .trim()
            .to_ascii_lowercase();
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let table = unsafe { table_from_ffi_columns(columns, n_columns)? };
        let spec = compile_grammar_json(&json_str, table.as_ref()).map_err(|e| e.to_string())?;
        let eff_dpi = if dpi > 0.0 { dpi } else { spec.dpi };

        match fmt_str.as_str() {
            "svg" => {
                let svg = plotato_export_svg::render_svg(&spec).map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_utf8_string(svg))
            }
            "pdf" => {
                let pdf = plotato_export_pdf::render_pdf(&spec).map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_vec(pdf))
            }
            "png" => {
                let opts = plotato_core::RenderOptions {
                    dpi: eff_dpi,
                    ..plotato_core::RenderOptions::default()
                };
                let png = plotato_render_wgpu::render_png_auto_with_options(&spec, &opts)
                    .map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_vec(png))
            }
            "png_cpu" | "png-cpu" => {
                let png = plotato_render_wgpu::render_png_cpu(&spec, eff_dpi)
                    .map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_vec(png))
            }
            "html" => {
                let html =
                    plotato_wasm::render_interactive_html(&spec).map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_utf8_string(html))
            }
            "embed_html" | "embed-html" => {
                let html = plotato_wasm::render_embed_html(&spec).map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_utf8_string(html))
            }
            "json" => {
                let j = spec.to_json().map_err(|e| e.to_string())?;
                Ok(PlotatoBuffer::from_utf8_string(j))
            }
            other => Err(format!(
                "unsupported format {other:?}; expected 'svg', 'pdf', 'png', 'png_cpu', 'html', 'embed_html', or 'json'"
            )),
        }
    })
}

#[cfg(test)]
mod ffi_grammar_tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn copy_i64_and_u8_slice_guards_handle_zero_null_huge_and_unaligned() {
        assert!(
            unsafe { copy_i64_slice(std::ptr::null(), 0, "empty") }
                .unwrap()
                .is_empty()
        );
        assert!(
            unsafe { copy_u8_slice(std::ptr::null(), 0, "empty") }
                .unwrap()
                .is_empty()
        );

        let err_i64_null = unsafe { copy_i64_slice(std::ptr::null(), 2, "x") }.unwrap_err();
        assert!(err_i64_null.contains("null pointer"), "{err_i64_null}");

        let err_u8_null = unsafe { copy_u8_slice(std::ptr::null(), 2, "m") }.unwrap_err();
        assert!(err_u8_null.contains("null pointer"), "{err_u8_null}");

        let dummy_i64 = 42_i64;
        let err_i64_huge =
            unsafe { copy_i64_slice(&dummy_i64 as *const i64, MAX_I64_SLICE_LEN + 1, "huge") }
                .unwrap_err();
        assert!(err_i64_huge.contains("exceeds maximum"), "{err_i64_huge}");

        let dummy_u8 = 1_u8;
        let err_u8_huge =
            unsafe { copy_u8_slice(&dummy_u8 as *const u8, MAX_U8_SLICE_LEN + 1, "huge") }
                .unwrap_err();
        assert!(err_u8_huge.contains("exceeds maximum"), "{err_u8_huge}");

        // Unaligned i64 read
        let mut raw = [0_u8; 32];
        let v0 = (-1234567890123_i64).to_ne_bytes();
        let v1 = 9876543210987_i64.to_ne_bytes();
        raw[1..9].copy_from_slice(&v0);
        raw[9..17].copy_from_slice(&v1);
        let unaligned_ptr = unsafe { raw.as_ptr().add(1) as *const i64 };
        let copied = unsafe { copy_i64_slice(unaligned_ptr, 2, "unaligned") }.unwrap();
        assert_eq!(copied, vec![-1234567890123_i64, 9876543210987_i64]);
    }

    #[test]
    fn table_from_ffi_columns_rejects_huge_lengths_for_mask_bool_i64_and_str() {
        let col_name = CString::new("c").unwrap();
        let dummy_u8 = 1_u8;
        let dummy_i64 = 7_i64;
        let dummy_str = col_name.as_ptr();

        // Huge valid_mask length
        let desc_mask = PlotatoGrammarColumn {
            name: col_name.as_ptr(),
            kind: 0,
            len: MAX_F64_SLICE_LEN + 1,
            f64_data: std::ptr::null(),
            i64_data: std::ptr::null(),
            str_data: std::ptr::null(),
            bool_data: std::ptr::null(),
            valid_mask: &dummy_u8 as *const u8,
        };
        assert!(unsafe { table_from_ffi_columns(&desc_mask, 1) }.is_err());

        // Huge i64 length
        let desc_i64 = PlotatoGrammarColumn {
            name: col_name.as_ptr(),
            kind: 1,
            len: MAX_I64_SLICE_LEN + 1,
            f64_data: std::ptr::null(),
            i64_data: &dummy_i64 as *const i64,
            str_data: std::ptr::null(),
            bool_data: std::ptr::null(),
            valid_mask: std::ptr::null(),
        };
        assert!(unsafe { table_from_ffi_columns(&desc_i64, 1) }.is_err());

        // Huge str_data length
        let desc_str = PlotatoGrammarColumn {
            name: col_name.as_ptr(),
            kind: 2,
            len: MAX_PTR_SLICE_LEN + 1,
            f64_data: std::ptr::null(),
            i64_data: std::ptr::null(),
            str_data: &dummy_str as *const *const c_char,
            bool_data: std::ptr::null(),
            valid_mask: std::ptr::null(),
        };
        assert!(unsafe { table_from_ffi_columns(&desc_str, 1) }.is_err());

        // Huge bool_data length
        let desc_bool = PlotatoGrammarColumn {
            name: col_name.as_ptr(),
            kind: 3,
            len: MAX_U8_SLICE_LEN + 1,
            f64_data: std::ptr::null(),
            i64_data: std::ptr::null(),
            str_data: std::ptr::null(),
            bool_data: &dummy_u8 as *const u8,
            valid_mask: std::ptr::null(),
        };
        assert!(unsafe { table_from_ffi_columns(&desc_bool, 1) }.is_err());

        // Huge n_columns
        assert!(unsafe { table_from_ffi_columns(&desc_i64, MAX_GRAMMAR_COLUMNS + 1) }.is_err());
    }

    #[test]
    fn render_grammar_spec_png_uses_shared_auto_renderer() {
        let spec_json = CString::new(
            r#"{"aes":{"x":"x","y":"y"},"layers":[{"geom":"line"}],"data":{"x":[0.0,1.0,2.0],"y":[1.0,2.0,1.5]}}"#,
        )
        .unwrap();
        let fmt = CString::new("png").unwrap();
        let buf = unsafe {
            plotato_render_grammar_spec(spec_json.as_ptr(), std::ptr::null(), 0, fmt.as_ptr(), 72.0)
        };
        assert!(!buf.ptr.is_null());
        assert!(buf.len > 8);
        let bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec();
        unsafe { plotato_free_buffer(buf) };
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    }
}
