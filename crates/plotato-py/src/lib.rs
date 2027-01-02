//! PyO3 native extension module `plotato._plotato`.

// PyO3 bindings mirror Python keyword-argument signatures and explicit tuple return
// types required by `scripts/generate_pyi_stub.py`, so signatures must remain flat.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

mod animation_bindings;
mod color_text;
mod cvd;
pub(crate) mod errors;
pub mod figure;
mod geo_io;
pub mod grammar_bindings;
mod mcp_bridge;
pub mod numpy_extract;
pub mod parse;
mod raster_crs;
pub mod sci_bindings;
mod terrain;

pub use animation_bindings::embed_html_runtime_js;
pub use figure::FigureHandle;

pub(crate) use animation_bindings::*;
pub(crate) use color_text::*;
pub(crate) use cvd::*;
pub(crate) use geo_io::*;
pub(crate) use raster_crs::*;
pub(crate) use terrain::*;

use plotato_style::{ColorCycle, Colormap, FontWeight, JournalPreset};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Decode PNG bytes into `(height, width, rgba_bytes)` straight RGBA8 pixels in pure Rust.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw PNG-encoded byte buffer.
///
/// Returns
/// -------
/// tuple of (int, int, bytes)
///     Image ``(height, width, rgba_bytes)`` with ``height * width * 4`` bytes.
#[pyfunction]
fn decode_png_rgba<'py>(
    py: Python<'py>,
    data: &[u8],
) -> PyResult<(u32, u32, Bound<'py, pyo3::types::PyBytes>)> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder
        .read_info()
        .map_err(|e| errors::data_err(py, format!("PNG header decode failed: {e}")))?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| errors::data_err(py, "PNG output buffer size overflow"))?;
    let mut raw = vec![0u8; buf_size];
    let info = reader
        .next_frame(&mut raw)
        .map_err(|e| errors::data_err(py, format!("PNG frame decode failed: {e}")))?;
    let w = info.width;
    let h = info.height;
    if w == 0 || h == 0 {
        return Err(errors::data_err(
            py,
            "PNG image dimensions must be positive",
        ));
    }
    let npix = (w as usize)
        .checked_mul(h as usize)
        .ok_or_else(|| errors::data_err(py, "PNG pixel count overflow"))?;
    let pixels = &raw[..info.buffer_size()];
    let mut rgba = vec![0u8; npix * 4];
    match info.color_type {
        png::ColorType::Rgba => rgba.copy_from_slice(&pixels[..npix * 4]),
        png::ColorType::Rgb => {
            for i in 0..npix {
                rgba[i * 4] = pixels[i * 3];
                rgba[i * 4 + 1] = pixels[i * 3 + 1];
                rgba[i * 4 + 2] = pixels[i * 3 + 2];
                rgba[i * 4 + 3] = 255;
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for i in 0..npix {
                let g = pixels[i * 2];
                rgba[i * 4] = g;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = g;
                rgba[i * 4 + 3] = pixels[i * 2 + 1];
            }
        }
        png::ColorType::Grayscale => {
            for i in 0..npix {
                let g = pixels[i];
                rgba[i * 4] = g;
                rgba[i * 4 + 1] = g;
                rgba[i * 4 + 2] = g;
                rgba[i * 4 + 3] = 255;
            }
        }
        other => {
            return Err(errors::data_err(
                py,
                format!("unsupported PNG color type: {other:?}"),
            ));
        }
    }
    Ok((h, w, pyo3::types::PyBytes::new(py, &rgba)))
}

/// Return the installed Plotato package version string (e.g. ``"0.7.0"``).
///
/// Returns
/// -------
/// str
///     Semantic version string of the compiled native extension.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Return the integer JSON schema version supported by ``FigureSpec``.
///
/// Returns
/// -------
/// int
///     Positive integer schema revision number.
#[pyfunction]
fn figure_spec_schema_version() -> u32 {
    plotato_core::FIGURE_SPEC_SCHEMA_VERSION
}

/// Export the Draft 2020-12 JSON Schema for ``FigureSpec`` as pretty-printed JSON.
///
/// Returns
/// -------
/// str
///     Pretty-formatted JSON Schema string.
#[pyfunction]
fn figure_spec_json_schema() -> PyResult<String> {
    serde_json::to_string_pretty(&plotato_core::figure_spec_json_schema())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Validate a serialized ``FigureSpec`` JSON string and return a JSON validation report.
///
/// Parameters
/// ----------
/// spec_json : str
///     Serialized ``FigureSpec`` JSON document to validate.
///
/// Returns
/// -------
/// str
///     JSON-encoded ``SpecValidationReport`` listing any schema or structural issues.
#[pyfunction]
fn validate_figure_spec_json(spec_json: &str) -> PyResult<String> {
    let report = plotato_core::validate_figure_spec_json(spec_json);
    serde_json::to_string(&report).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Return all built-in journal QA preset definitions serialized as JSON.
///
/// Returns
/// -------
/// str
///     JSON array of ``JournalQaSpec`` records.
#[pyfunction]
fn list_journal_qa_presets_json() -> PyResult<String> {
    let presets = plotato_layout::list_journal_qa_presets();
    serde_json::to_string(&presets).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// List all built-in and curated colormap names available in Plotato.
///
/// Includes perceptually uniform, sequential, diverging (with mirrored aliases),
/// cyclic, hypsometric, and curated editorial/Wada palettes. Append ``"_r"`` to
/// reverse any colormap or ``"_s"`` to apply a 180-degree cyclic shift.
///
/// Returns
/// -------
/// list of str
///     Available colormap names.
#[pyfunction]
fn available_colormaps() -> Vec<String> {
    let mut names: Vec<String> = Colormap::builtin_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for pal in plotato_style::all_palettes() {
        if !names.iter().any(|n| n.eq_ignore_ascii_case(pal.name)) {
            names.push(pal.name.to_string());
        }
    }
    for mirror in [
        "BuRd", "PosNeg", "WetDry", "WarmCool", "HotCold", "BuYlRd", "GnYlRd", "GBBr", "OrPu",
        "GYPi", "GnRP", "GyRd",
    ] {
        if !names.iter().any(|n| n.eq_ignore_ascii_case(mirror)) {
            names.push(mirror.to_string());
        }
    }
    names
}

/// List all built-in discrete color cycle names available in Plotato.
///
/// Returns
/// -------
/// list of str
///     Available color cycle and curated categorical palette names.
#[pyfunction]
fn available_cycles() -> Vec<String> {
    let mut names: Vec<String> = ColorCycle::builtin_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    for pal in plotato_style::all_palettes() {
        if !names.iter().any(|n| n.eq_ignore_ascii_case(pal.name)) {
            names.push(pal.name.to_string());
        }
    }
    names
}

fn palette_def_to_pydict(py: Python<'_>, pal: &plotato_style::PaletteDef) -> PyResult<Py<PyAny>> {
    let m = pal.metrics();
    let d = PyDict::new(py);
    d.set_item("name", pal.name)?;
    d.set_item("display_name", pal.display_name)?;
    d.set_item("collection", pal.collection)?;
    d.set_item("kind", pal.kind.as_str())?;
    d.set_item("source", pal.source)?;
    d.set_item("description", pal.description)?;
    d.set_item("colors", pal.hex_colors())?;
    d.set_item("colorblind_safe", m.colorblind_safe)?;
    d.set_item("min_delta_e_normal", m.min_delta_e_normal)?;
    d.set_item("min_delta_e_protanopia", m.min_delta_e_protanopia)?;
    d.set_item("min_delta_e_deuteranopia", m.min_delta_e_deuteranopia)?;
    d.set_item("min_delta_e_tritanopia", m.min_delta_e_tritanopia)?;
    d.set_item("min_contrast_white", m.min_contrast_white)?;
    d.set_item("max_contrast_white", m.max_contrast_white)?;
    d.set_item("min_contrast_dark", m.min_contrast_dark)?;
    d.set_item("max_contrast_dark", m.max_contrast_dark)?;
    Ok(d.into_any().unbind())
}

/// List all curated editorial and Sanzo Wada palette names bundled with Plotato.
///
/// Returns
/// -------
/// list of str
///     Canonical names of curated palettes.
#[pyfunction]
fn available_palettes() -> Vec<String> {
    plotato_style::all_palettes()
        .iter()
        .map(|p| p.name.to_string())
        .collect()
}

/// Return metadata dictionaries for every curated palette including CVD delta-E and WCAG contrast metrics.
///
/// Returns
/// -------
/// list of dict
///     Per-palette metadata dictionaries containing ``name``, ``colors``, ``collection``,
///     ``kind``, ``colorblind_safe``, and perceptual separation metrics.
#[pyfunction]
fn curated_palettes_metadata(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let list = PyList::empty(py);
    for pal in plotato_style::all_palettes() {
        list.append(palette_def_to_pydict(py, pal)?)?;
    }
    Ok(list.into_any().unbind())
}

/// Look up full metadata and accessibility metrics for a curated palette by name.
///
/// Parameters
/// ----------
/// name : str
///     Case-insensitive curated palette name.
///
/// Returns
/// -------
/// dict
///     Palette metadata dictionary with hex colors, CVD metrics, and contrast ratios.
#[pyfunction]
fn palette_info(py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
    let pal = plotato_style::lookup_palette(name).ok_or_else(|| {
        errors::spec_err(
            py,
            format!(
                "unknown curated palette {name:?}; available: {}",
                plotato_style::curated_palette_names().join(", ")
            ),
        )
    })?;
    palette_def_to_pydict(py, pal)
}

/// List the built-in figure theme preset names (``"ultraplot"``, ``"dark"``, ``"publication"``, ``"nature"``).
///
/// Returns
/// -------
/// list of str
///     Supported theme names.
#[pyfunction]
fn available_themes() -> Vec<String> {
    vec![
        "ultraplot".to_string(),
        "dark".to_string(),
        "publication".to_string(),
        "nature".to_string(),
    ]
}

/// List all built-in scientific journal layout preset names (e.g. ``"nature"``, ``"science"``, ``"pnas"``).
///
/// Returns
/// -------
/// list of str
///     Canonical journal preset names.
#[pyfunction]
fn available_journals() -> Vec<String> {
    JournalPreset::available_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Return resolved physical dimensions, typography, and stroke specs for a journal preset.
///
/// Parameters
/// ----------
/// name : str
///     Journal preset name (see ``available_journals()``).
/// columns : float, default 1.0
///     Target column span (e.g. ``1.0``, ``1.5``, or ``2.0``).
/// aspect : float or None, optional
///     Optional ``width / height`` aspect ratio overriding the journal default.
///
/// Returns
/// -------
/// dict
///     Resolved preset specifications including ``width_mm``, ``width_in``, ``height_in``, ``dpi``, and font sizes.
#[pyfunction]
#[pyo3(signature = (name, columns = 1.0, aspect = None))]
fn journal_preset_info(
    py: Python<'_>,
    name: &str,
    columns: f64,
    aspect: Option<f64>,
) -> PyResult<Py<PyAny>> {
    let preset = JournalPreset::from_name(name).ok_or_else(|| {
        errors::spec_err(
            py,
            format!(
                "unknown journal preset {name:?}; available: {}",
                JournalPreset::available_names().join(", ")
            ),
        )
    })?;
    let (width_mm, width_in, height_in) = preset
        .validate_dimensions(columns, aspect, 1.0)
        .map_err(|e| errors::spec_err(py, e))?;
    let eff_aspect = aspect.unwrap_or(preset.default_aspect);
    let d = PyDict::new(py);
    d.set_item("name", preset.name)?;
    d.set_item("display_name", preset.display_name)?;
    d.set_item("columns", columns)?;
    d.set_item("width_mm", width_mm)?;
    d.set_item("width_in", width_in)?;
    d.set_item("height_in", height_in)?;
    d.set_item("aspect", eff_aspect)?;
    d.set_item("dpi", preset.dpi)?;
    d.set_item("font_family", preset.font_family)?;
    d.set_item("font_families", preset.font_families)?;
    d.set_item("font_size", preset.font_size)?;
    d.set_item("label_size", preset.label_size)?;
    d.set_item("title_size", preset.title_size)?;
    d.set_item("suptitle_size", preset.suptitle_size)?;
    d.set_item("tick_label_size", preset.tick_label_size)?;
    d.set_item("legend_fontsize", preset.legend_fontsize)?;
    d.set_item("abc_size", preset.abc_size)?;
    d.set_item("abc_bold", matches!(preset.abc_weight, FontWeight::Bold))?;
    d.set_item("linewidth", preset.line_width)?;
    d.set_item("axes_linewidth", preset.axes_linewidth)?;
    d.set_item("tick_major_size", preset.tick_major_size)?;
    d.set_item("tick_minor_size", preset.tick_minor_size)?;
    d.set_item("marker_size", preset.marker_size)?;
    Ok(d.into_any().unbind())
}

/// List the rendering and export backends compiled into this Plotato build.
///
/// Returns
/// -------
/// list of str
///     Available backend identifiers (e.g. ``"auto"``, ``"cpu"``, ``"svg"``, ``"pdf"``, ``"html"``, ``"typst"``).
#[pyfunction]
fn available_backends() -> Vec<String> {
    #[cfg(feature = "wgpu")]
    {
        vec![
            "auto".to_string(),
            "wgpu-fast".to_string(),
            "wgpu-quality".to_string(),
            "cpu".to_string(),
            "svg".to_string(),
            "pdf".to_string(),
            "html".to_string(),
            "typst".to_string(),
        ]
    }
    #[cfg(not(feature = "wgpu"))]
    {
        vec![
            "auto".to_string(),
            "cpu".to_string(),
            "svg".to_string(),
            "pdf".to_string(),
            "html".to_string(),
            "typst".to_string(),
        ]
    }
}

#[pymodule]
fn _plotato(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FigureHandle>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(figure_spec_schema_version, m)?)?;
    m.add_function(wrap_pyfunction!(figure_spec_json_schema, m)?)?;
    m.add_function(wrap_pyfunction!(validate_figure_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(list_journal_qa_presets_json, m)?)?;
    m.add_function(wrap_pyfunction!(embed_html_runtime_js, m)?)?;
    m.add_function(wrap_pyfunction!(encode_animation_apng, m)?)?;
    m.add_function(wrap_pyfunction!(encode_animation_gif, m)?)?;
    m.add_function(wrap_pyfunction!(save_animation_native, m)?)?;
    m.add_function(wrap_pyfunction!(encode_rgba_apng, m)?)?;
    m.add_function(wrap_pyfunction!(encode_rgba_gif, m)?)?;
    m.add_function(wrap_pyfunction!(available_colormaps, m)?)?;
    m.add_function(wrap_pyfunction!(available_cycles, m)?)?;
    m.add_function(wrap_pyfunction!(available_palettes, m)?)?;
    m.add_function(wrap_pyfunction!(curated_palettes_metadata, m)?)?;
    m.add_function(wrap_pyfunction!(palette_info, m)?)?;
    m.add_function(wrap_pyfunction!(available_themes, m)?)?;
    m.add_function(wrap_pyfunction!(available_journals, m)?)?;
    m.add_function(wrap_pyfunction!(journal_preset_info, m)?)?;
    m.add_function(wrap_pyfunction!(available_backends, m)?)?;
    m.add_function(wrap_pyfunction!(available_geo_projections, m)?)?;
    m.add_function(wrap_pyfunction!(available_basemaps, m)?)?;
    m.add_function(wrap_pyfunction!(hypsometric_colormaps, m)?)?;
    m.add_function(wrap_pyfunction!(compute_hillshade_py, m)?)?;
    m.add_function(wrap_pyfunction!(horn_gradient_py, m)?)?;
    m.add_function(wrap_pyfunction!(blend_hillshade_rgba_py, m)?)?;
    m.add_function(wrap_pyfunction!(shade_elevation_rgba_py, m)?)?;
    m.add_function(wrap_pyfunction!(haversine_km, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_lon_180, m)?)?;
    m.add_function(wrap_pyfunction!(add_cyclic_2d_rs, m)?)?;
    m.add_function(wrap_pyfunction!(split_antimeridian_polygon_rs, m)?)?;
    m.add_function(wrap_pyfunction!(split_antimeridian_polyline_rs, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_ang2pix, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_pix2ang, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_ring2nest, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_nest2ring, m)?)?;
    m.add_function(wrap_pyfunction!(healpix_boundaries, m)?)?;
    m.add_function(wrap_pyfunction!(h3_hex_ring, m)?)?;
    m.add_function(wrap_pyfunction!(parse_input_crs, m)?)?;
    m.add_function(wrap_pyfunction!(reproject_coords_to_wgs84, m)?)?;
    m.add_function(wrap_pyfunction!(reproject_coords_from_wgs84, m)?)?;
    m.add_function(wrap_pyfunction!(builtin_countries, m)?)?;
    m.add_function(wrap_pyfunction!(topojson_to_geojson, m)?)?;
    m.add_function(wrap_pyfunction!(topojson_object_names, m)?)?;
    m.add_function(wrap_pyfunction!(parse_wkb_batch_geojson, m)?)?;
    m.add_function(wrap_pyfunction!(read_shapefile, m)?)?;
    m.add_function(wrap_pyfunction!(read_shapefile_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(read_geopackage, m)?)?;
    m.add_function(wrap_pyfunction!(list_geopackage_layers, m)?)?;
    m.add_function(wrap_pyfunction!(list_geopackage_layers_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(read_geotiff_rust, m)?)?;
    m.add_function(wrap_pyfunction!(encode_geotiff_f32_rust, m)?)?;
    m.add_function(wrap_pyfunction!(encode_rgba_tiff_rust, m)?)?;
    m.add_function(wrap_pyfunction!(default_natural_earth_cache_dir, m)?)?;
    m.add_function(wrap_pyfunction!(store_natural_earth_cache, m)?)?;
    m.add_function(wrap_pyfunction!(load_natural_earth_countries_info, m)?)?;
    m.add_function(wrap_pyfunction!(load_natural_earth_lines_info, m)?)?;
    m.add_function(wrap_pyfunction!(colormap_lut, m)?)?;
    m.add_function(wrap_pyfunction!(cycle_colors, m)?)?;
    m.add_function(wrap_pyfunction!(named_color_rgba8, m)?)?;
    m.add_function(wrap_pyfunction!(register_font_file, m)?)?;
    m.add_function(wrap_pyfunction!(register_font_dir, m)?)?;
    m.add_function(wrap_pyfunction!(registered_font_paths, m)?)?;
    m.add_function(wrap_pyfunction!(clear_registered_fonts, m)?)?;
    m.add_function(wrap_pyfunction!(measure_text_size_pt, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_text_size_heuristic_pt, m)?)?;
    m.add_function(wrap_pyfunction!(barycentric_to_cartesian, m)?)?;
    m.add_function(wrap_pyfunction!(cartesian_to_barycentric, m)?)?;
    m.add_function(wrap_pyfunction!(compute_beeswarm_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(compute_beeswarm_offsets_elliptical, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dodged_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(squarify_treemap, m)?)?;
    m.add_function(wrap_pyfunction!(compute_sankey_layout, m)?)?;
    m.add_function(wrap_pyfunction!(compute_curved_quiver, m)?)?;
    m.add_function(wrap_pyfunction!(transform_vectors, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cvd_rgb_py, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cvd_rgb_f64_py, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cvd_hex_py, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cvd_array_py, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_cvd_float_array_py, m)?)?;
    m.add_function(wrap_pyfunction!(canonical_cvd_name_py, m)?)?;
    m.add_function(wrap_pyfunction!(wcag_contrast_ratio_rgba_py, m)?)?;
    m.add_function(wrap_pyfunction!(perceptual_delta_e_py, m)?)?;
    m.add_function(wrap_pyfunction!(check_palette_cvd_py, m)?)?;
    m.add_function(wrap_pyfunction!(decode_png_rgba, m)?)?;
    sci_bindings::register_sci_functions(m)?;
    grammar_bindings::register_grammar_functions(m)?;
    mcp_bridge::register_mcp_functions(m)?;
    Ok(())
}

#[cfg(test)]
mod tests;
