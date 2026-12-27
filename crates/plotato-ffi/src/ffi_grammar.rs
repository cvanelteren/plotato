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
    let mut table = Table::new();
    for c in 0..n_columns {
        let desc = unsafe { columns.add(c).read_unaligned() };
        let name = unsafe { cstr_nonempty(desc.name, "column.name") }?
            .ok_or_else(|| format!("column[{c}].name must be non-empty"))?;
        let n = desc.len;
        let valid_opt = if !desc.valid_mask.is_null() && n > 0 {
            Some(unsafe { slice::from_raw_parts(desc.valid_mask, n) })
        } else {
            None
        };

        let col = match desc.kind {
            0 => {
                // Float64
                let mut vals = unsafe { copy_f64_slice(desc.f64_data, n, &name)? };
                if let Some(mask) = valid_opt {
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
                if n > 0 && desc.i64_data.is_null() {
                    return Err(format!("column {name:?} has null i64_data with len={n}"));
                }
                let mut vals = Vec::with_capacity(n);
                for i in 0..n {
                    vals.push(unsafe { desc.i64_data.add(i).read_unaligned() });
                }
                if let Some(mask) = valid_opt {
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
                let mut out: Vec<Option<String>> = Vec::with_capacity(n);
                for i in 0..n {
                    if let Some(mask) = valid_opt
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
                if n > 0 && desc.bool_data.is_null() {
                    return Err(format!("column {name:?} has null bool_data with len={n}"));
                }
                let raw = if n > 0 {
                    unsafe { slice::from_raw_parts(desc.bool_data, n) }
                } else {
                    &[]
                };
                let out: Vec<Option<bool>> = raw
                    .iter()
                    .enumerate()
                    .map(|(i, &b)| {
                        if let Some(mask) = valid_opt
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
                #[cfg(feature = "wgpu")]
                let png = match plotato_render_wgpu::render_png(&spec, eff_dpi) {
                    Ok(bytes) => bytes,
                    Err(
                        plotato_render_wgpu::WgpuError::NoAdapter
                        | plotato_render_wgpu::WgpuError::Device(_),
                    ) => plotato_render_wgpu::render_png_cpu(&spec, eff_dpi)
                        .map_err(|e| e.to_string())?,
                    Err(e) => return Err(e.to_string()),
                };
                #[cfg(not(feature = "wgpu"))]
                let png = plotato_render_wgpu::render_png_cpu(&spec, eff_dpi)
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
