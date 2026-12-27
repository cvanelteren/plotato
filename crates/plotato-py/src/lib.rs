//! PyO3 native extension module `plotato._plotato`.

pub mod figure;
pub mod grammar_bindings;
pub mod numpy_extract;
pub mod parse;
pub mod sci_bindings;

pub use figure::FigureHandle;

use numpy::{PyArray2, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods};
use plotato_style::{
    ColorCycle, Colormap, CvdType, FontWeight, HYPSOMETRIC_COLORMAP_NAMES, JournalPreset,
    check_palette_cvd, perceptual_delta_e, simulate_cvd_hex, simulate_cvd_rgb,
    simulate_cvd_rgb_f64, simulate_cvd_rgba_buffer, wcag_contrast_ratio,
    wcag_contrast_ratio_rgba_f64,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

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

/// Return the semantic ``FigureSpec`` specification version string (e.g. ``"1.0"``).
///
/// Returns
/// -------
/// str
///     Canonical ``FigureSpec`` version identifier.
#[pyfunction]
fn figure_spec_version() -> &'static str {
    plotato_core::FIGURE_SPEC_VERSION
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
        PyValueError::new_err(format!(
            "unknown curated palette {name:?}; available: {}",
            plotato_style::curated_palette_names().join(", ")
        ))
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
        pyo3::exceptions::PyValueError::new_err(format!(
            "unknown journal preset {name:?}; available: {}",
            JournalPreset::available_names().join(", ")
        ))
    })?;
    let (width_mm, width_in, height_in) = preset
        .validate_dimensions(columns, aspect, 1.0)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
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

/// List all built-in pure-Rust geographic map projection and preset names.
///
/// Returns
/// -------
/// list of str
///     Canonical projection identifiers accepted by ``subplots(proj=...)``.
#[pyfunction]
fn available_geo_projections() -> Vec<String> {
    let mut names: Vec<String> = plotato_geo::GeoProjection::builtin_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    names.push("globe".to_string());
    for preset in plotato_geo::extra_proj::historic_and_presets::PRESET_PROJECTION_NAMES {
        if !names.iter().any(|n| n == preset) {
            names.push((*preset).to_string());
        }
    }
    names
}

/// List all built-in cartographic basemap preset names (e.g. ``"physical"``, ``"dark"``, ``"voyager"``).
///
/// Returns
/// -------
/// list of str
///     Canonical basemap preset names accepted by ``ax.basemap(...)``.
#[pyfunction]
fn available_basemaps() -> Vec<String> {
    plotato_core::BasemapPreset::all()
        .iter()
        .map(|p| p.canonical_name().to_string())
        .collect()
}

/// List built-in elevation/bathymetry hypsometric colormap names.
///
/// Returns
/// -------
/// list of str
///     Hypsometric colormap names suited for terrain and sea-level shading.
#[pyfunction]
fn hypsometric_colormaps() -> Vec<String> {
    HYPSOMETRIC_COLORMAP_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

/// Compute a 2D terrain hillshade illumination intensity grid in ``[0, 1]`` from an elevation DEM.
///
/// Parameters
/// ----------
/// elevation : array-like of shape (nrows, ncols)
///     2D elevation matrix.
/// azdeg : float, default 315.0
///     Primary illumination azimuth in degrees clockwise from North.
/// altdeg : float, default 45.0
///     Primary illumination altitude above the horizon in degrees.
/// multidirectional : bool, default False
///     If True, use Swiss multi-directional illumination.
/// lights : list of tuple, optional
///     Explicit ``(azdeg, altdeg, weight)`` directional light sources.
/// vert_exag : float, default 1.0
///     Vertical exaggeration multiplier applied to surface slopes.
/// dx : float, default 1.0
///     Horizontal grid spacing along columns.
/// dy : float, default 1.0
///     Vertical grid spacing along rows.
/// origin_lower : bool, default False
///     If True, row 0 represents the southern edge.
///
/// Returns
/// -------
/// numpy.ndarray
///     2D float64 array of illumination intensities matching ``elevation.shape``.
#[pyfunction]
#[pyo3(signature = (
    elevation,
    azdeg = 315.0,
    altdeg = 45.0,
    multidirectional = false,
    lights = None,
    vert_exag = 1.0,
    dx = 1.0,
    dy = 1.0,
    origin_lower = false
))]
#[allow(clippy::too_many_arguments)]
fn compute_hillshade_py<'py>(
    py: Python<'py>,
    elevation: &Bound<'_, PyAny>,
    azdeg: f64,
    altdeg: f64,
    multidirectional: bool,
    lights: Option<Vec<(f64, f64, f64)>>,
    vert_exag: f64,
    dx: f64,
    dy: f64,
    origin_lower: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let (elev, nrows, ncols) = numpy_extract::extract_2d_f64(elevation)?;
    let ls = if let Some(list) = lights {
        let dls = list
            .into_iter()
            .map(|(az, alt, w)| plotato_geo::DirectionalLight::new(az, alt, w))
            .collect();
        plotato_geo::LightSource::with_lights(dls)
    } else if multidirectional {
        plotato_geo::LightSource::swiss(azdeg, altdeg)
    } else {
        plotato_geo::LightSource::new(azdeg, altdeg)
    };
    let out = py
        .detach(|| {
            plotato_geo::compute_hillshade(
                &elev,
                nrows,
                ncols,
                &ls,
                vert_exag,
                dx,
                dy,
                origin_lower,
            )
        })
        .map_err(PyValueError::new_err)?;
    let nd = numpy::ndarray::Array2::from_shape_vec((nrows, ncols), out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, nd))
}

/// Compute Horn (1981) 3x3 terrain partial derivatives, slope, and aspect grids.
///
/// Parameters
/// ----------
/// elevation : array-like of shape (nrows, ncols)
///     2D elevation matrix.
/// dx : float, default 1.0
///     Horizontal grid spacing along columns.
/// dy : float, default 1.0
///     Vertical grid spacing along rows.
/// origin_lower : bool, default False
///     If True, row 0 represents the southern edge.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(dz_dx, dz_dy, slope_rad, aspect_rad)`` 2D float64 arrays.
#[pyfunction]
#[pyo3(signature = (elevation, dx = 1.0, dy = 1.0, origin_lower = false))]
fn horn_gradient_py<'py>(
    py: Python<'py>,
    elevation: &Bound<'_, PyAny>,
    dx: f64,
    dy: f64,
    origin_lower: bool,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
    Bound<'py, PyArray2<f64>>,
)> {
    let (elev, nrows, ncols) = numpy_extract::extract_2d_f64(elevation)?;
    let grad = py
        .detach(|| plotato_geo::horn_gradient(&elev, nrows, ncols, dx, dy, origin_lower))
        .map_err(PyValueError::new_err)?;
    let to_arr = |v: Vec<f64>| -> PyResult<Bound<'py, PyArray2<f64>>> {
        let nd = numpy::ndarray::Array2::from_shape_vec((nrows, ncols), v)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyArray2::from_owned_array(py, nd))
    };
    Ok((
        to_arr(grad.dz_dx)?,
        to_arr(grad.dz_dy)?,
        to_arr(grad.slope_rad)?,
        to_arr(grad.aspect_rad)?,
    ))
}

/// Blend an RGB/RGBA image with a hillshade intensity grid using HSV, overlay, soft, or multiply blending.
///
/// Parameters
/// ----------
/// base_rgba : numpy.ndarray of shape (H, W, 3) or (H, W, 4)
///     Base uint8 color image.
/// intensity : array-like of shape (H, W)
///     Hillshade illumination grid in ``[0, 1]``.
/// blend_mode : {'hsv', 'overlay', 'soft', 'multiply'}, default 'hsv'
///     Compositing blend mode.
/// fraction : float, default 1.0
///     Blending strength multiplier.
/// hsv_min_val : float, default 0.0
///     Minimum HSV value floor.
/// hsv_max_val : float, default 1.0
///     Maximum HSV value ceiling.
/// hsv_min_sat : float, default 1.0
///     Minimum HSV saturation multiplier.
/// hsv_max_sat : float, default 0.0
///     Maximum HSV saturation multiplier.
///
/// Returns
/// -------
/// numpy.ndarray
///     Blended uint8 RGBA array of shape ``(H, W, 4)``.
#[pyfunction]
#[pyo3(signature = (
    base_rgba,
    intensity,
    blend_mode = "hsv",
    fraction = 1.0,
    hsv_min_val = 0.0,
    hsv_max_val = 1.0,
    hsv_min_sat = 1.0,
    hsv_max_sat = 0.0
))]
#[allow(clippy::too_many_arguments)]
fn blend_hillshade_rgba_py<'py>(
    py: Python<'py>,
    base_rgba: PyReadonlyArray3<'_, u8>,
    intensity: &Bound<'_, PyAny>,
    blend_mode: &str,
    fraction: f64,
    hsv_min_val: f64,
    hsv_max_val: f64,
    hsv_min_sat: f64,
    hsv_max_sat: f64,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let shape = base_rgba.shape();
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    if c != 3 && c != 4 {
        return Err(PyValueError::new_err(format!(
            "base_rgba must have shape (H, W, 3) or (H, W, 4), got ({h}, {w}, {c})"
        )));
    }
    let (inten, in_r, in_c) = numpy_extract::extract_2d_f64(intensity)?;
    if (in_r, in_c) != (h, w) {
        return Err(PyValueError::new_err(format!(
            "intensity shape ({in_r}, {in_c}) != base_rgba spatial shape ({h}, {w})"
        )));
    }
    let mode = plotato_geo::BlendMode::from_name(blend_mode).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
        ))
    })?;
    let arr = base_rgba.as_array();
    let mut flat = Vec::with_capacity(h * w * 4);
    if c == 4
        && let Some(slice) = arr.as_slice()
    {
        flat.extend_from_slice(slice);
    } else {
        for r in 0..h {
            for col in 0..w {
                flat.push(arr[[r, col, 0]]);
                flat.push(arr[[r, col, 1]]);
                flat.push(arr[[r, col, 2]]);
                flat.push(if c == 4 { arr[[r, col, 3]] } else { 255 });
            }
        }
    }
    let mut ls = plotato_geo::LightSource::default();
    ls.hsv_min_val = hsv_min_val;
    ls.hsv_max_val = hsv_max_val;
    ls.hsv_min_sat = hsv_min_sat;
    ls.hsv_max_sat = hsv_max_sat;
    let out = py
        .detach(|| plotato_geo::blend_rgba(&flat, &inten, h, w, mode, fraction, &ls))
        .map_err(PyValueError::new_err)?;
    let nd = numpy::ndarray::Array3::from_shape_vec((h, w, 4), out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray3::from_owned_array(py, nd))
}

/// Shade a 2D elevation grid into a uint8 RGBA hillshaded hypsometric image in pure Rust.
///
/// Parameters
/// ----------
/// elevation : array-like of shape (nrows, ncols)
///     2D elevation matrix.
/// colormap : str or None, default 'topo_hypsometric'
///     Colormap name for hypsometric tinting.
/// vmin, vmax : float, optional
///     Explicit scalar normalization bounds.
/// norm : object, optional
///     Optional Plotato color normalization specification.
/// azdeg, altdeg : float, default 315.0, 45.0
///     Illumination azimuth and altitude in degrees.
/// multidirectional : bool, default False
///     If True, enable Swiss multi-directional illumination.
/// lights : list of tuple, optional
///     Explicit ``(azdeg, altdeg, weight)`` light sources.
/// blend_mode : str, default 'hsv'
///     Shading blend mode (``'hsv'``, ``'overlay'``, ``'soft'``, or ``'multiply'``).
/// vert_exag, dx, dy, fraction : float, default 1.0
///     Vertical exaggeration, grid spacing, and blend strength.
/// nodata : float, optional
///     Sentinel elevation value rendered transparent.
/// origin_lower : bool, default False
///     If True, row 0 is the southern edge.
/// hsv_min_val, hsv_max_val, hsv_min_sat, hsv_max_sat : float
///     HSV shading range parameters.
/// custom_lut : list of [int, int, int, int], optional
///     Optional 256-entry custom RGBA8 colormap LUT.
///
/// Returns
/// -------
/// numpy.ndarray
///     Shaded uint8 RGBA array of shape ``(nrows, ncols, 4)``.
#[pyfunction]
#[pyo3(signature = (
    elevation,
    colormap = Some("topo_hypsometric".to_string()),
    vmin = None,
    vmax = None,
    norm = None,
    azdeg = 315.0,
    altdeg = 45.0,
    multidirectional = false,
    lights = None,
    blend_mode = "hsv",
    vert_exag = 1.0,
    dx = 1.0,
    dy = 1.0,
    fraction = 1.0,
    nodata = None,
    origin_lower = false,
    hsv_min_val = 0.0,
    hsv_max_val = 1.0,
    hsv_min_sat = 1.0,
    hsv_max_sat = 0.0,
    custom_lut = None
))]
#[allow(clippy::too_many_arguments)]
fn shade_elevation_rgba_py<'py>(
    py: Python<'py>,
    elevation: &Bound<'_, PyAny>,
    colormap: Option<String>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    norm: Option<&Bound<'_, PyAny>>,
    azdeg: f64,
    altdeg: f64,
    multidirectional: bool,
    lights: Option<Vec<(f64, f64, f64)>>,
    blend_mode: &str,
    vert_exag: f64,
    dx: f64,
    dy: f64,
    fraction: f64,
    nodata: Option<f64>,
    origin_lower: bool,
    hsv_min_val: f64,
    hsv_max_val: f64,
    hsv_min_sat: f64,
    hsv_max_sat: f64,
    custom_lut: Option<Vec<[u8; 4]>>,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let (elev, nrows, ncols) = numpy_extract::extract_2d_f64(elevation)?;
    let mode = plotato_geo::BlendMode::from_name(blend_mode).ok_or_else(|| {
        PyValueError::new_err(format!(
            "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
        ))
    })?;
    let parsed_norm = match norm {
        Some(n) if !n.is_none() => Some(parse::parse_color_norm(n)?),
        _ => None,
    };
    let cmap_opt = if let Some(lut) = custom_lut {
        let name = colormap.unwrap_or_else(|| "custom".to_string());
        Some(Colormap::from_rgba_lut(name, lut))
    } else if let Some(ref cm_name) = colormap
        && !cm_name.trim().is_empty()
    {
        Some(Colormap::by_name(cm_name).map_err(|e| PyValueError::new_err(e.to_string()))?)
    } else {
        None
    };
    let mut ls = if let Some(list) = lights {
        let dls = list
            .into_iter()
            .map(|(az, alt, w)| plotato_geo::DirectionalLight::new(az, alt, w))
            .collect();
        plotato_geo::LightSource::with_lights(dls)
    } else if multidirectional {
        plotato_geo::LightSource::swiss(azdeg, altdeg)
    } else {
        plotato_geo::LightSource::new(azdeg, altdeg)
    };
    ls.hsv_min_val = hsv_min_val;
    ls.hsv_max_val = hsv_max_val;
    ls.hsv_min_sat = hsv_min_sat;
    ls.hsv_max_sat = hsv_max_sat;

    let (rgba, _, _, _) = py
        .detach(|| {
            plotato_core::shade_elevation_rgba(
                &elev,
                nrows,
                ncols,
                cmap_opt.as_ref(),
                vmin,
                vmax,
                parsed_norm.as_ref(),
                &ls,
                mode,
                vert_exag,
                dx,
                dy,
                fraction,
                nodata,
                origin_lower,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let nd = numpy::ndarray::Array3::from_shape_vec((nrows, ncols, 4), rgba)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray3::from_owned_array(py, nd))
}

/// Compute spherical great-circle Haversine distance in kilometers between two WGS84 points.
///
/// Parameters
/// ----------
/// lon0, lat0 : float
///     Starting longitude and latitude in degrees.
/// lon1, lat1 : float
///     Ending longitude and latitude in degrees.
///
/// Returns
/// -------
/// float
///     Geodesic distance in kilometers.
#[pyfunction]
fn haversine_km(lon0: f64, lat0: f64, lon1: f64, lat1: f64) -> f64 {
    plotato_geo::haversine_km(lon0, lat0, lon1, lat1)
}

/// Wrap a longitude angle in degrees into the canonical ``[-180, 180]`` range.
///
/// Parameters
/// ----------
/// lon_deg : float
///     Input longitude in degrees.
///
/// Returns
/// -------
/// float
///     Normalized longitude in ``[-180, 180]``.
#[pyfunction]
fn normalize_lon_180(lon_deg: f64) -> f64 {
    plotato_geo::normalize_lon_180(lon_deg)
}

/// Append a cyclic wrap-around longitude column to a 2D global grid to eliminate the 360-degree seam.
///
/// Parameters
/// ----------
/// z : array-like of shape (nrows, ncols)
///     2D global data grid.
/// lons : array-like of shape (ncols,)
///     1D longitude coordinates in degrees.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(z_cyclic, lons_cyclic)`` with one extra wrapped column when needed.
#[pyfunction]
fn add_cyclic_2d_rs(
    py: Python<'_>,
    z: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (z_flat, nrows, ncols) = numpy_extract::extract_2d_f64(z)?;
    let lon_vec = numpy_extract::extract_1d_f64(lons)?;
    let (z_out, lon_out, new_ncols) = plotato_geo::add_cyclic_2d(&z_flat, nrows, ncols, &lon_vec)
        .map_err(PyValueError::new_err)?;
    let arr_z = numpy::ndarray::Array2::from_shape_vec((nrows, new_ncols), z_out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let py_z = numpy::PyArray2::from_owned_array(py, arr_z)
        .into_any()
        .unbind();
    let py_lon = numpy::PyArray1::from_vec(py, lon_out).into_any().unbind();
    Ok((py_z, py_lon))
}

/// Split a geographic polygon ring across the antimeridian relative to ``center_lon``.
///
/// Parameters
/// ----------
/// ring : list of (float, float)
///     Polygon vertex sequence in ``(lon_deg, lat_deg)`` coordinates.
/// center_lon : float, default 0.0
///     Central meridian of the target projection in degrees.
/// geodesic : bool, default False
///     If True, interpolate crossings along spherical geodesics.
///
/// Returns
/// -------
/// list of list of (float, float)
///     One or more antimeridian-clean polygon rings.
#[pyfunction]
#[pyo3(signature = (ring, center_lon = 0.0, geodesic = false))]
fn split_antimeridian_polygon_rs(
    ring: Vec<(f64, f64)>,
    center_lon: f64,
    geodesic: bool,
) -> Vec<Vec<(f64, f64)>> {
    if geodesic {
        plotato_geo::split_polygon_geodesic(&ring, center_lon)
    } else {
        plotato_geo::split_polygon_antimeridian(&ring, center_lon)
    }
}

/// Split a geographic polyline across the antimeridian relative to ``center_lon``.
///
/// Parameters
/// ----------
/// pts : list of (float, float)
///     Polyline vertex sequence in ``(lon_deg, lat_deg)`` coordinates.
/// center_lon : float, default 0.0
///     Central meridian of the target projection in degrees.
/// geodesic : bool, default False
///     If True, split along spherical great-circle arcs.
///
/// Returns
/// -------
/// list of list of (float, float)
///     Continuous polyline segments free of dateline wrap jumps.
#[pyfunction]
#[pyo3(signature = (pts, center_lon = 0.0, geodesic = false))]
fn split_antimeridian_polyline_rs(
    pts: Vec<(f64, f64)>,
    center_lon: f64,
    geodesic: bool,
) -> Vec<Vec<(f64, f64)>> {
    if geodesic {
        plotato_geo::split_polyline_geodesic(&pts, center_lon)
    } else {
        plotato_geo::split_polyline_antimeridian(&pts, center_lon)
    }
}

/// Convert geographic ``(lon_deg, lat_deg)`` coordinates to a HEALPix pixel index.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// lon_deg, lat_deg : float
///     Spherical longitude and latitude in degrees.
/// nest : bool, default False
///     Use NESTED indexing when True, RING indexing when False.
///
/// Returns
/// -------
/// int
///     Zero-based HEALPix pixel index.
#[pyfunction]
#[pyo3(signature = (nside, lon_deg, lat_deg, nest = false))]
fn healpix_ang2pix(nside: u32, lon_deg: f64, lat_deg: f64, nest: bool) -> PyResult<u64> {
    let order = if nest {
        plotato_geo::HealpixOrder::Nested
    } else {
        plotato_geo::HealpixOrder::Ring
    };
    plotato_geo::ang2pix(nside, lon_deg, lat_deg, order).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix parameters: nside={nside}, lon={lon_deg}, lat={lat_deg}"
        ))
    })
}

/// Convert a HEALPix pixel index to its center ``(lon_deg, lat_deg)`` coordinates.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     Zero-based HEALPix pixel index.
/// nest : bool, default False
///     Interpret ``ipix`` as NESTED when True, RING when False.
///
/// Returns
/// -------
/// tuple of (float, float)
///     Pixel center ``(lon_deg, lat_deg)`` in degrees.
#[pyfunction]
#[pyo3(signature = (nside, ipix, nest = false))]
fn healpix_pix2ang(nside: u32, ipix: u64, nest: bool) -> PyResult<(f64, f64)> {
    let order = if nest {
        plotato_geo::HealpixOrder::Nested
    } else {
        plotato_geo::HealpixOrder::Ring
    };
    plotato_geo::pix2ang(nside, ipix, order).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix pixel: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Convert a HEALPix pixel index from RING ordering to NESTED ordering.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     RING-ordered pixel index.
///
/// Returns
/// -------
/// int
///     Equivalent NESTED-ordered pixel index.
#[pyfunction]
fn healpix_ring2nest(nside: u32, ipix: u64) -> PyResult<u64> {
    plotato_geo::ring2nest(nside, ipix).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix ring pixel: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Convert a HEALPix pixel index from NESTED ordering to RING ordering.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     NESTED-ordered pixel index.
///
/// Returns
/// -------
/// int
///     Equivalent RING-ordered pixel index.
#[pyfunction]
fn healpix_nest2ring(nside: u32, ipix: u64) -> PyResult<u64> {
    plotato_geo::nest2ring(nside, ipix).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix nested pixel: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Compute the spherical diamond boundary vertices of a HEALPix pixel.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     Zero-based pixel index.
/// nest : bool, default False
///     Interpret ``ipix`` as NESTED when True, RING when False.
/// step : int, default 1
///     Subdivision samples per pixel edge.
///
/// Returns
/// -------
/// list of (float, float)
///     Ordered boundary vertices in ``(lon_deg, lat_deg)`` degrees.
#[pyfunction]
#[pyo3(signature = (nside, ipix, nest = false, step = 1))]
fn healpix_boundaries(nside: u32, ipix: u64, nest: bool, step: usize) -> PyResult<Vec<(f64, f64)>> {
    let order = if nest {
        plotato_geo::HealpixOrder::Nested
    } else {
        plotato_geo::HealpixOrder::Ring
    };
    plotato_geo::pix_boundaries(nside, ipix, order, step).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix boundary request: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Generate a spherical hexagonal ring around ``(center_lon, center_lat)`` with geodesic radius ``radius_km``.
///
/// Parameters
/// ----------
/// center_lon, center_lat : float
///     Hexagon center coordinates in degrees.
/// radius_km : float
///     Center-to-vertex geodesic radius in kilometers.
/// rotation_deg : float, default 0.0
///     Azimuthal orientation offset in degrees.
///
/// Returns
/// -------
/// list of (float, float)
///     Six polygon vertices in ``(lon_deg, lat_deg)`` coordinates.
#[pyfunction]
#[pyo3(signature = (center_lon, center_lat, radius_km, rotation_deg = 0.0))]
fn h3_hex_ring(
    center_lon: f64,
    center_lat: f64,
    radius_km: f64,
    rotation_deg: f64,
) -> Vec<(f64, f64)> {
    plotato_geo::h3_hex_ring(center_lon, center_lat, radius_km, rotation_deg)
}

/// Parse an EPSG, PROJ, or WKT CRS string into a canonical built-in CRS identifier if supported.
///
/// Parameters
/// ----------
/// crs_str : str
///     Input CRS specifier (e.g. ``"EPSG:3857"``, ``"EPSG:32632"``).
///
/// Returns
/// -------
/// str or None
///     Canonical CRS name if recognized by the pure-Rust CRS engine, else ``None``.
#[pyfunction]
fn parse_input_crs(crs_str: &str) -> Option<String> {
    plotato_geo::InputCrs::parse(crs_str).map(|c| c.canonical_name())
}

/// Reproject 1D projected ``(xs, ys)`` coordinate arrays from ``crs_str`` to WGS84 ``(lon, lat)`` degrees.
///
/// Parameters
/// ----------
/// crs_str : str
///     Source CRS specifier supported by ``parse_input_crs``.
/// xs, ys : array-like
///     1D projected coordinates of equal length.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(lons, lats)`` float64 arrays in WGS84 degrees.
#[pyfunction]
fn reproject_coords_to_wgs84(
    py: Python<'_>,
    crs_str: &str,
    xs: &Bound<'_, PyAny>,
    ys: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let crs = plotato_geo::InputCrs::parse(crs_str).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported built-in CRS {crs_str:?}; install `pyproj` for exotic projected CRSs"
        ))
    })?;
    let xv = numpy_extract::extract_1d_f64(xs)?;
    let yv = numpy_extract::extract_1d_f64(ys)?;
    if xv.len() != yv.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "xs and ys must have identical lengths, got {} and {}",
            xv.len(),
            yv.len()
        )));
    }
    let (lons, lats) = crs.transform_points_to_wgs84(&xv, &yv);
    let lon_arr = numpy::PyArray1::from_vec(py, lons).into_any().unbind();
    let lat_arr = numpy::PyArray1::from_vec(py, lats).into_any().unbind();
    Ok((lon_arr, lat_arr))
}

/// Reproject 1D WGS84 ``(lons, lats)`` degree arrays into the projected CRS ``crs_str``.
///
/// Parameters
/// ----------
/// crs_str : str
///     Target CRS specifier supported by ``parse_input_crs``.
/// lons, lats : array-like
///     1D WGS84 longitude and latitude arrays of equal length.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(xs, ys)`` float64 arrays in the target CRS units.
#[pyfunction]
fn reproject_coords_from_wgs84(
    py: Python<'_>,
    crs_str: &str,
    lons: &Bound<'_, PyAny>,
    lats: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let crs = plotato_geo::InputCrs::parse(crs_str).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported built-in CRS {crs_str:?}; install `pyproj` for exotic projected CRSs"
        ))
    })?;
    let lonv = numpy_extract::extract_1d_f64(lons)?;
    let latv = numpy_extract::extract_1d_f64(lats)?;
    if lonv.len() != latv.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "lons and lats must have identical lengths, got {} and {}",
            lonv.len(),
            latv.len()
        )));
    }
    let (xs, ys) = crs.transform_points_from_wgs84(&lonv, &latv);
    let x_arr = numpy::PyArray1::from_vec(py, xs).into_any().unbind();
    let y_arr = numpy::PyArray1::from_vec(py, ys).into_any().unbind();
    Ok((x_arr, y_arr))
}

/// Return ``(iso_a3, iso_a2, name)`` tuples for all bundled Natural Earth 110m countries.
///
/// Returns
/// -------
/// list of (str, str, str)
///     Country ISO-A3, ISO-A2, and display name triples.
#[pyfunction]
fn builtin_countries() -> Vec<(String, String, String)> {
    plotato_geo::world_countries()
        .iter()
        .map(|c| (c.iso_a3.clone(), c.iso_a2.clone(), c.name.clone()))
        .collect()
}

/// Convert a TopoJSON document string into a GeoJSON ``FeatureCollection`` JSON string.
///
/// Parameters
/// ----------
/// topojson : str
///     UTF-8 TopoJSON payload.
/// object_name : str, optional
///     Specific named object inside ``objects`` to convert (defaults to first object).
///
/// Returns
/// -------
/// str
///     Converted GeoJSON string.
#[pyfunction]
#[pyo3(signature = (topojson, object_name = None))]
fn topojson_to_geojson(topojson: &str, object_name: Option<&str>) -> PyResult<String> {
    plotato_geo::topojson_to_geojson(topojson, object_name).map_err(PyValueError::new_err)
}

/// List the named geometry object keys present in a TopoJSON document.
///
/// Parameters
/// ----------
/// topojson : str
///     UTF-8 TopoJSON payload.
///
/// Returns
/// -------
/// list of str
///     Object names found under ``objects``.
#[pyfunction]
fn topojson_object_names(topojson: &str) -> PyResult<Vec<String>> {
    plotato_geo::topojson_object_names(topojson).map_err(PyValueError::new_err)
}

/// Decode a single Well-Known Binary (WKB/EWKB) geometry byte buffer into GeoJSON.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw WKB or EWKB geometry bytes.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON geometry object.
#[pyfunction]
fn parse_wkb_geojson(data: &[u8]) -> PyResult<String> {
    let val = plotato_geo::parse_wkb_to_geojson_value(data).map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Decode a sequence of WKB/EWKB geometry buffers into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// items : list of bytes
///     Sequence of raw WKB/EWKB buffers.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
fn parse_wkb_batch_geojson(items: Vec<Vec<u8>>) -> PyResult<String> {
    let slices: Vec<&[u8]> = items.iter().map(Vec::as_slice).collect();
    let val = plotato_geo::parse_wkb_batch_to_geojson_collection(&slices, None)
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Read an ESRI Shapefile (``.shp`` plus sibling ``.dbf``/``.prj``) into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// path : str
///     Filesystem path to the ``.shp`` file.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string reprojected to WGS84 when ``.prj`` is recognized.
#[pyfunction]
fn read_shapefile(py: Python<'_>, path: &str) -> PyResult<String> {
    let path_owned = path.to_string();
    let val = py
        .detach(|| plotato_geo::read_shapefile_file(std::path::Path::new(&path_owned)))
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Parse an in-memory ESRI Shapefile from raw ``.shp`` (and optional ``.dbf``/``.prj``) buffers.
///
/// Parameters
/// ----------
/// shp : bytes
///     Raw ``.shp`` geometry bytes.
/// dbf : bytes, optional
///     Optional ``.dbf`` attribute table bytes.
/// prj : str, optional
///     Optional WKT projection definition from ``.prj``.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
#[pyo3(signature = (shp, dbf = None, prj = None))]
fn read_shapefile_bytes(
    py: Python<'_>,
    shp: &[u8],
    dbf: Option<&[u8]>,
    prj: Option<&str>,
) -> PyResult<String> {
    let shp_owned = shp.to_vec();
    let dbf_owned = dbf.map(|b| b.to_vec());
    let prj_owned = prj.map(ToString::to_string);
    let val = py
        .detach(|| {
            plotato_geo::read_shapefile_bytes(
                &shp_owned,
                dbf_owned.as_deref(),
                prj_owned.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Read a vector layer from an OGC GeoPackage (``.gpkg``) file into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// path : str
///     Path to the ``.gpkg`` SQLite file.
/// layer : str, optional
///     Specific feature table name (defaults to the first vector layer).
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
#[pyo3(signature = (path, layer = None))]
fn read_geopackage(py: Python<'_>, path: &str, layer: Option<&str>) -> PyResult<String> {
    let path_owned = path.to_string();
    let layer_owned = layer.map(ToString::to_string);
    let val = py
        .detach(|| {
            plotato_geo::read_geopackage_file(
                std::path::Path::new(&path_owned),
                layer_owned.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Parse a vector layer from in-memory OGC GeoPackage bytes into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw ``.gpkg`` file bytes.
/// layer : str, optional
///     Specific feature table name (defaults to the first vector layer).
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
#[pyo3(signature = (data, layer = None))]
fn read_geopackage_bytes(py: Python<'_>, data: &[u8], layer: Option<&str>) -> PyResult<String> {
    let data_owned = data.to_vec();
    let layer_owned = layer.map(ToString::to_string);
    let val = py
        .detach(|| plotato_geo::read_geopackage_bytes(&data_owned, layer_owned.as_deref()))
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// List all vector feature layer names contained in a GeoPackage (``.gpkg``) file.
///
/// Parameters
/// ----------
/// path : str
///     Path to the ``.gpkg`` file.
///
/// Returns
/// -------
/// list of str
///     Layer table names registered in ``gpkg_contents``.
#[pyfunction]
fn list_geopackage_layers(py: Python<'_>, path: &str) -> PyResult<Vec<String>> {
    let path_owned = path.to_string();
    py.detach(|| {
        let bytes = std::fs::read(std::path::Path::new(&path_owned))
            .map_err(|e| format!("failed to read GeoPackage '{path_owned}': {e}"))?;
        plotato_geo::list_geopackage_layers(&bytes)
    })
    .map_err(PyValueError::new_err)
}

/// List all vector feature layer names contained in an in-memory GeoPackage buffer.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw ``.gpkg`` file bytes.
///
/// Returns
/// -------
/// list of str
///     Layer table names registered in ``gpkg_contents``.
#[pyfunction]
fn list_geopackage_layers_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Vec<String>> {
    let data_owned = data.to_vec();
    py.detach(|| plotato_geo::list_geopackage_layers(&data_owned))
        .map_err(PyValueError::new_err)
}

/// Read a GeoTIFF raster file in pure Rust and return pixel data plus georeferencing metadata.
///
/// Parameters
/// ----------
/// path : str
///     Path to the GeoTIFF (``.tif`` / ``.tiff``) file.
/// band : int, optional
///     Optional 1-based band index for multi-band scalar GeoTIFFs.
///
/// Returns
/// -------
/// dict
///     Dictionary containing ``data``, ``width``, ``height``, ``bands``, ``extent``,
///     ``affine``, ``crs``, ``nodata``, and ``is_rgba``.
#[pyfunction]
#[pyo3(signature = (path, band = None))]
fn read_geotiff_rust(py: Python<'_>, path: &str, band: Option<usize>) -> PyResult<Py<PyAny>> {
    let raster = plotato_geo::read_geotiff_file(std::path::Path::new(path), band)
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("width", raster.width)?;
    d.set_item("height", raster.height)?;
    d.set_item("bands", raster.bands)?;
    d.set_item(
        "extent",
        (
            raster.extent.lon_min,
            raster.extent.lon_max,
            raster.extent.lat_min,
            raster.extent.lat_max,
        ),
    )?;
    d.set_item("affine", raster.affine.map(|a| a.to_vec()))?;
    d.set_item("is_rotated", raster.is_rotated)?;
    d.set_item("crs", raster.crs)?;
    d.set_item("source_crs", raster.source_crs.map(|c| c.canonical_name()))?;
    d.set_item("is_geographic", raster.is_geographic)?;
    d.set_item("nodata", raster.nodata)?;
    d.set_item("compression", raster.compression)?;
    match raster.data {
        plotato_geo::GeoTiffData::Scalar(vals) => {
            let nd = numpy::ndarray::Array2::from_shape_vec((raster.height, raster.width), vals)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            d.set_item("is_rgba", false)?;
            d.set_item("data", numpy::PyArray2::from_owned_array(py, nd))?;
        }
        plotato_geo::GeoTiffData::Rgba(bytes) => {
            let nd =
                numpy::ndarray::Array3::from_shape_vec((raster.height, raster.width, 4), bytes)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            d.set_item("is_rgba", true)?;
            d.set_item("data", PyArray3::from_owned_array(py, nd))?;
        }
    }
    Ok(d.into_any().unbind())
}

/// Encode a 2D float scalar array into single-band float32 GeoTIFF bytes.
///
/// Parameters
/// ----------
/// data : array-like of shape (nrows, ncols)
///     2D raster values.
/// extent : tuple of (float, float, float, float)
///     Geographic bounds ``(lon_min, lon_max, lat_min, lat_max)``.
/// epsg : int, default 4326
///     EPSG code written to GeoKeyDirectoryTag.
/// nodata : float, optional
///     Optional GDAL NoData sentinel value.
/// deflate : bool, default True
///     Enable lossless Deflate compression when True.
///
/// Returns
/// -------
/// bytes
///     Encoded GeoTIFF file bytes.
#[pyfunction]
#[pyo3(signature = (data, extent, epsg = 4326, nodata = None, deflate = true))]
fn encode_geotiff_f32_rust<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyAny>,
    extent: (f64, f64, f64, f64),
    epsg: u16,
    nodata: Option<f64>,
    deflate: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let (vals, nrows, ncols) = numpy_extract::extract_2d_f64(data)?;
    let f32_vals: Vec<f32> = vals.into_iter().map(|v| v as f32).collect();
    let ext = plotato_geo::GeoRasterExtent::new(extent.0, extent.1, extent.2, extent.3);
    let bytes =
        plotato_geo::encode_geotiff_f32_bytes(&f32_vals, ncols, nrows, ext, epsg, nodata, deflate)
            .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Encode an RGBA8 uint8 image array into lossless publication TIFF bytes with DPI tags.
///
/// Parameters
/// ----------
/// rgba : numpy.ndarray of shape (H, W, 4)
///     Straight RGBA8 pixel buffer.
/// dpi : float, default 300.0
///     Output print resolution written to XResolution/YResolution tags.
/// compression : {'lzw', 'deflate', 'none'}, optional
///     TIFF compression algorithm (defaults to lossless LZW).
/// include_alpha : bool, default False
///     Preserve the alpha channel when True, or write opaque RGB when False.
///
/// Returns
/// -------
/// bytes
///     Encoded TIFF image bytes.
#[pyfunction]
#[pyo3(signature = (rgba, dpi = 300.0, compression = None, include_alpha = false))]
fn encode_rgba_tiff_rust<'py>(
    py: Python<'py>,
    rgba: PyReadonlyArray3<'py, u8>,
    dpi: f64,
    compression: Option<&str>,
    include_alpha: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(PyValueError::new_err("dpi must be positive and finite"));
    }
    let comp = figure::export_compose::parse_tiff_compression(compression)?;
    let view = rgba.as_array();
    let shape = view.shape();
    if shape.len() != 3 || shape[2] != 4 {
        return Err(PyValueError::new_err(format!(
            "expected RGBA array of shape (height, width, 4), got {shape:?}"
        )));
    }
    let height = shape[0];
    let width = shape[1];
    let owned = view.as_standard_layout().into_owned();
    let pixels = owned.into_raw_vec_and_offset().0;
    let opts = plotato_geo::TiffEncodeOptions {
        dpi,
        compression: comp,
        include_alpha,
    };
    let bytes = py
        .detach(|| plotato_geo::encode_rgba_tiff_bytes(&pixels, width, height, opts))
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the default local cache directory path for downloaded Natural Earth layers.
///
/// Returns
/// -------
/// str
///     Filesystem path to the default Natural Earth cache directory.
#[pyfunction]
fn default_natural_earth_cache_dir() -> String {
    plotato_geo::default_natural_earth_cache_dir()
        .to_string_lossy()
        .into_owned()
}

/// Persist a Natural Earth GeoJSON/TopoJSON layer payload into the local cache directory.
///
/// Parameters
/// ----------
/// resolution : {'110m', '50m', '10m'}
///     Natural Earth scale resolution.
/// layer : str
///     Layer name (e.g. ``"countries"``, ``"coastlines"``, ``"borders"``).
/// payload : str
///     UTF-8 layer JSON content to store.
/// cache_dir : str, optional
///     Custom cache root directory (defaults to ``default_natural_earth_cache_dir()``).
///
/// Returns
/// -------
/// str
///     Path to the written cache file.
#[pyfunction]
#[pyo3(signature = (resolution, layer, payload, cache_dir = None))]
fn store_natural_earth_cache(
    resolution: &str,
    layer: &str,
    payload: &str,
    cache_dir: Option<&str>,
) -> PyResult<String> {
    let res = plotato_geo::NaturalEarthResolution::from_name(resolution)
        .map_err(PyValueError::new_err)?;
    let lyr = plotato_geo::NaturalEarthLayer::from_name(layer).map_err(PyValueError::new_err)?;
    let path = plotato_geo::store_natural_earth_cache(
        res,
        lyr,
        payload,
        cache_dir.map(std::path::Path::new),
    )
    .map_err(PyValueError::new_err)?;
    Ok(path.to_string_lossy().into_owned())
}

/// Load Natural Earth country polygons at the requested resolution and return summary metadata.
///
/// Parameters
/// ----------
/// resolution : {'110m', '50m', '10m'}, default '110m'
///     Requested Natural Earth resolution.
/// cache_dir : str, optional
///     Optional local cache directory to inspect before falling back to bundled 110m data.
///
/// Returns
/// -------
/// dict
///     Dictionary containing ``requested``, ``resolved``, ``from_cache``, ``used_fallback``,
///     ``cache_path``, and ``countries``.
#[pyfunction]
#[pyo3(signature = (resolution = "110m", cache_dir = None))]
fn load_natural_earth_countries_info(
    py: Python<'_>,
    resolution: &str,
    cache_dir: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let res = plotato_geo::NaturalEarthResolution::from_name(resolution)
        .map_err(PyValueError::new_err)?;
    let loaded =
        plotato_geo::load_natural_earth_countries(res, cache_dir.map(std::path::Path::new))
            .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("requested", loaded.requested.as_str())?;
    d.set_item("resolved", loaded.resolved.as_str())?;
    d.set_item("from_cache", loaded.from_cache)?;
    d.set_item("used_fallback", loaded.used_fallback)?;
    d.set_item(
        "cache_path",
        loaded.cache_path.map(|p| p.to_string_lossy().into_owned()),
    )?;
    let rows: Vec<(String, String, String, usize)> = loaded
        .countries
        .iter()
        .map(|c| {
            (
                c.iso_a3.clone(),
                c.iso_a2.clone(),
                c.name.clone(),
                c.rings.len(),
            )
        })
        .collect();
    d.set_item("countries", rows)?;
    Ok(d.into_any().unbind())
}

/// Load Natural Earth polyline features (coastlines, borders, rivers) and return metadata plus polylines.
///
/// Parameters
/// ----------
/// resolution : {'110m', '50m', '10m'}, default '110m'
///     Requested Natural Earth scale resolution.
/// layer : str, default 'coastlines'
///     Line layer name (``"coastlines"``, ``"borders"``, ``"rivers"``).
/// cache_dir : str, optional
///     Optional local cache directory.
///
/// Returns
/// -------
/// dict
///     Dictionary containing ``requested``, ``resolved``, ``from_cache``, ``used_fallback``, and ``lines``.
#[pyfunction]
#[pyo3(signature = (resolution = "110m", layer = "coastlines", cache_dir = None))]
fn load_natural_earth_lines_info(
    py: Python<'_>,
    resolution: &str,
    layer: &str,
    cache_dir: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let res = plotato_geo::NaturalEarthResolution::from_name(resolution)
        .map_err(PyValueError::new_err)?;
    let lyr = plotato_geo::NaturalEarthLayer::from_name(layer).map_err(PyValueError::new_err)?;
    let loaded =
        plotato_geo::load_natural_earth_lines(res, lyr, cache_dir.map(std::path::Path::new))
            .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("requested", loaded.requested.as_str())?;
    d.set_item("resolved", loaded.resolved.as_str())?;
    d.set_item("from_cache", loaded.from_cache)?;
    d.set_item("used_fallback", loaded.used_fallback)?;
    d.set_item(
        "cache_path",
        loaded.cache_path.map(|p| p.to_string_lossy().into_owned()),
    )?;
    d.set_item("lines", loaded.lines)?;
    Ok(d.into_any().unbind())
}

/// Return the 256-entry RGBA8 lookup table for a named built-in colormap.
///
/// Parameters
/// ----------
/// name : str
///     Colormap name (supports ``_r`` reversal and ``_s`` cyclic shift suffixes).
///
/// Returns
/// -------
/// list of [int, int, int, int]
///     256 RGBA8 entries in ``0..=255``.
#[pyfunction]
fn colormap_lut(name: &str) -> PyResult<Vec<[u8; 4]>> {
    Colormap::by_name(name)
        .map(|cm| cm.lut)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Return the hex color strings belonging to a named discrete color cycle.
///
/// Parameters
/// ----------
/// name : str
///     Built-in color cycle or curated palette name.
///
/// Returns
/// -------
/// list of str
///     Hex color strings (e.g. ``"#1f77b4"``).
#[pyfunction]
fn cycle_colors(name: &str) -> PyResult<Vec<String>> {
    ColorCycle::by_name(name)
        .map(|cyc| cyc.colors.iter().map(|c| c.to_hex()).collect())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Parse a CSS/Matplotlib/XKCD color name or hex string into ``[r, g, b, a]`` bytes.
///
/// Parameters
/// ----------
/// name : str
///     Color specifier string (e.g. ``"#3b82f6"``, ``"steelblue"``, ``"C0"``).
///
/// Returns
/// -------
/// list of int
///     Four-element ``[r, g, b, a]`` list in ``0..=255``.
#[pyfunction]
fn named_color_rgba8(name: &str) -> PyResult<[u8; 4]> {
    plotato_style::parse_color(name)
        .map(|c| c.to_rgba8())
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Register a TrueType/OpenType font file with Plotato's text layout and PDF/SVG engines.
///
/// Parameters
/// ----------
/// path : str
///     Filesystem path to a ``.ttf``, ``.otf``, or ``.ttc`` font file.
///
/// Returns
/// -------
/// int
///     Number of font faces loaded from ``path``.
#[pyfunction]
fn register_font_file(path: &str) -> PyResult<usize> {
    plotato_style::register_font_file(path)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Recursively register all TrueType/OpenType font files inside a directory.
///
/// Parameters
/// ----------
/// dir : str
///     Filesystem path to a directory containing font files.
///
/// Returns
/// -------
/// int
///     Total number of font faces registered.
#[pyfunction]
fn register_font_dir(dir: &str) -> PyResult<usize> {
    plotato_style::register_font_dir(dir)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
}

/// Return the list of user-registered custom font file paths currently loaded.
///
/// Returns
/// -------
/// list of str
///     Registered font file paths.
#[pyfunction]
fn registered_font_paths() -> Vec<String> {
    plotato_style::registered_font_paths()
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

/// Clear all user-registered custom fonts, reverting to bundled and system fallback fonts.
#[pyfunction]
fn clear_registered_fonts() {
    plotato_style::clear_registered_fonts();
}

/// Measure the rendered ``(width_pt, height_pt)`` bounding box of a text string in typographic points.
///
/// Parameters
/// ----------
/// text : str
///     Text or mathtext string to measure.
/// font_size_pt : float
///     Font size in typographic points.
/// bold : bool, default False
///     Measure using bold weight when True.
/// linespacing : float, optional
///     Line-spacing multiplier for multi-line strings.
/// font_family : str, default ""
///     Preferred font family name.
/// italic : bool, default False
///     Measure using italic style when True.
/// text_mode : {'mathtext', 'typst', 'plain'}, optional
///     Text markup parser mode (defaults to ``'mathtext'``).
///
/// Returns
/// -------
/// tuple of (float, float)
///     Measured ``(width_pt, height_pt)`` in typographic points.
#[pyfunction]
#[pyo3(signature = (text, font_size_pt, bold = false, linespacing = None, font_family = "", italic = false, text_mode = None))]
fn measure_text_size_pt(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    linespacing: Option<f64>,
    font_family: &str,
    italic: bool,
    text_mode: Option<&str>,
) -> PyResult<(f64, f64)> {
    let ls = linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(plotato_style::DEFAULT_LINESPACING);
    let mode: plotato_core::TextMode = match text_mode {
        Some(m) if !m.trim().is_empty() => m
            .parse()
            .map_err(|e: plotato_core::CoreError| PyValueError::new_err(e.to_string()))?,
        _ => plotato_core::TextMode::MathText,
    };
    Ok(plotato_style::measure_text_size_for_mode_styled(
        text,
        font_size_pt,
        bold,
        italic,
        ls,
        font_family,
        mode.into(),
    ))
}

/// Estimate ``(width_pt, height_pt)`` of a text string using Plotato's fast glyph-width heuristic.
///
/// Parameters
/// ----------
/// text : str
///     Text string to estimate.
/// font_size_pt : float
///     Font size in typographic points.
/// bold : bool, default False
///     Whether to apply bold advance scaling.
/// font_family : str, default ""
///     Preferred font family hint.
///
/// Returns
/// -------
/// tuple of (float, float)
///     Estimated ``(width_pt, height_pt)`` in typographic points.
#[pyfunction]
#[pyo3(signature = (text, font_size_pt, bold = false, font_family = ""))]
fn estimate_text_size_heuristic_pt(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
) -> (f64, f64) {
    plotato_style::estimate_text_size_heuristic_for_family(text, font_size_pt, bold, font_family)
}

/// Project barycentric ternary ``(t, l, r)`` coordinates onto 2D equilateral Cartesian ``(x, y)``.
///
/// Parameters
/// ----------
/// t, l, r : array-like
///     Top, left, and right simplex component values.
/// scale : float, optional
///     Optional simplex normalization sum (defaults to per-point sum).
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     Projected Cartesian ``(x, y)`` arrays.
#[pyfunction]
#[pyo3(signature = (t, l, r, scale = None))]
fn barycentric_to_cartesian(
    py: Python<'_>,
    t: &Bound<'_, PyAny>,
    l: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
    scale: Option<f64>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    figure::py_barycentric_to_cartesian(py, t, l, r, scale)
}

/// Convert 2D equilateral ternary Cartesian ``(x, y)`` coordinates back to barycentric ``(t, l, r)``.
///
/// Parameters
/// ----------
/// x, y : array-like
///     Cartesian simplex coordinates.
/// scale : float, default 1.0
///     Target simplex sum for ``t + l + r``.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     Barycentric ``(t, l, r)`` arrays.
#[pyfunction]
#[pyo3(signature = (x, y, scale = 1.0))]
fn cartesian_to_barycentric(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    scale: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    figure::py_cartesian_to_barycentric(py, x, y, scale)
}

/// Compute deterministic non-overlapping horizontal beeswarm offsets for a 1D sample array.
///
/// Parameters
/// ----------
/// values : array-like
///     1D numeric observations.
/// max_width : float, default 0.72
///     Maximum full swarm width in category units.
/// point_radius : float, default 0.04
///     Collision radius per sample dot.
///
/// Returns
/// -------
/// numpy.ndarray
///     1D float64 lateral offset array aligned with ``values``.
#[pyfunction]
#[pyo3(signature = (values, max_width = 0.72, point_radius = 0.04))]
fn compute_beeswarm_offsets(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    max_width: f64,
    point_radius: f64,
) -> PyResult<Py<PyAny>> {
    figure::py_compute_beeswarm_offsets(py, values, max_width, point_radius)
}

/// Compute collision-free beeswarm offsets using aspect-aware elliptical radii ``(rx, ry)``.
///
/// Parameters
/// ----------
/// values : array-like
///     1D numeric observations.
/// half_width : float
///     Maximum allowed lateral displacement from category center.
/// rx, ry : float
///     Horizontal and vertical semi-axes of each marker in data units.
/// seed : int, default 0
///     Deterministic tie-breaking seed.
///
/// Returns
/// -------
/// numpy.ndarray
///     1D float64 lateral offset array aligned with ``values``.
#[pyfunction]
#[pyo3(signature = (values, half_width, rx, ry, seed = 0))]
fn compute_beeswarm_offsets_elliptical(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    half_width: f64,
    rx: f64,
    ry: f64,
    seed: u64,
) -> PyResult<Py<PyAny>> {
    figure::py_compute_beeswarm_offsets_elliptical(py, values, half_width, rx, ry, seed)
}

/// Compute centered dodged bar/box offsets and individual element width for ``n_groups``.
///
/// Parameters
/// ----------
/// n_groups : int
///     Number of dodged hue groups per category.
/// total_width : float, default 0.8
///     Total cluster width occupied by all groups combined.
///
/// Returns
/// -------
/// tuple of (list of float, float)
///     ``(offsets, item_width)`` for positioning dodged elements.
#[pyfunction]
#[pyo3(signature = (n_groups, total_width = 0.8))]
fn compute_dodged_offsets(n_groups: usize, total_width: f64) -> (Vec<f64>, f64) {
    figure::py_compute_dodged_offsets(n_groups, total_width)
}

/// Compute 2D dodged center positions for ``n_categories`` across ``n_hues`` groups.
///
/// Parameters
/// ----------
/// n_categories : int
///     Number of primary categories along the axis.
/// n_hues : int
///     Number of hue subgroups per category.
/// group_width : float, default 0.8
///     Total width spanned by each category cluster.
///
/// Returns
/// -------
/// list of list of float
///     Per-hue position vectors of length ``n_categories``.
#[pyfunction]
#[pyo3(signature = (n_categories, n_hues, group_width = 0.8))]
fn compute_dodged_positions(n_categories: usize, n_hues: usize, group_width: f64) -> Vec<Vec<f64>> {
    figure::py_compute_dodged_positions(n_categories, n_hues, group_width)
}

/// Compute a squarified treemap rectangle partition for positive area ``values``.
///
/// Parameters
/// ----------
/// values : array-like
///     Positive numeric tile weights.
/// x, y, w, h : float, default 0.0, 0.0, 1.0, 1.0
///     Bounding rectangle origin and dimensions.
///
/// Returns
/// -------
/// list of (int, float, float, float, float)
///     Tuples ``(orig_index, rx, ry, rw, rh)`` for each non-zero tile.
#[pyfunction]
#[pyo3(signature = (values, x = 0.0, y = 0.0, w = 1.0, h = 1.0))]
fn squarify_treemap(
    values: &Bound<'_, PyAny>,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) -> PyResult<Vec<(usize, f64, f64, f64, f64)>> {
    figure::py_squarify_treemap(values, x, y, w, h)
}

/// Compute a layered Sankey node and Bezier ribbon layout in pure Rust.
///
/// Parameters
/// ----------
/// sources, targets : list of str
///     Source and destination node names for each directed flow edge.
/// values : array-like
///     Positive flow magnitudes matching ``sources``.
/// node_width, node_pad, margin : float
///     Normalized node thickness, vertical gap, and canvas margin.
/// align : {'left', 'right', 'center', 'justify'}, default 'center'
///     Horizontal layer alignment mode.
/// flow_curvature : float, default 0.5
///     Cubic Bezier tension factor for flow ribbons.
/// smooth_steps : int, default 32
///     Polygon tessellation segments per ribbon edge.
/// explicit_nodes : list of str, optional
///     Optional fixed node ordering.
/// explicit_layers : dict of {str: int}, optional
///     Optional explicit column layer assignments per node name.
///
/// Returns
/// -------
/// dict
///     Computed node rectangles and ribbon polygon coordinates.
#[pyfunction]
#[pyo3(signature = (
    sources,
    targets,
    values,
    node_width = 0.035,
    node_pad = 0.04,
    margin = 0.06,
    align = "center",
    flow_curvature = 0.5,
    smooth_steps = 32,
    explicit_nodes = None,
    explicit_layers = None
))]
#[allow(clippy::too_many_arguments)]
fn compute_sankey_layout(
    py: Python<'_>,
    sources: Vec<String>,
    targets: Vec<String>,
    values: &Bound<'_, PyAny>,
    node_width: f64,
    node_pad: f64,
    margin: f64,
    align: &str,
    flow_curvature: f64,
    smooth_steps: usize,
    explicit_nodes: Option<Vec<String>>,
    explicit_layers: Option<std::collections::HashMap<String, usize>>,
) -> PyResult<Py<PyAny>> {
    figure::py_compute_sankey_layout(
        py,
        sources,
        targets,
        values,
        node_width,
        node_pad,
        margin,
        align,
        flow_curvature,
        smooth_steps,
        explicit_nodes,
        explicit_layers,
    )
}

/// Integrate curved streamline quiver trajectories over a 2D vector field in pure Rust.
///
/// Parameters
/// ----------
/// xg, yg : array-like
///     1D grid coordinates along x and y.
/// u, v : array-like of shape (len(yg), len(xg))
///     2D velocity field components.
/// density : float, default 1.2
///     Seed density multiplier when ``grains`` and ``start_points`` are omitted.
/// grains : tuple of (int, int), optional
///     Explicit ``(nx, ny)`` seed grid dimensions.
/// start_points : array-like of shape (N, 2), optional
///     Explicit seed positions.
/// scale : float, default 1.0
///     Arc-length scaling factor.
/// uniform_length : bool, default False
///     Normalize all curved arrows to equal physical arc length when True.
/// n_steps : int, default 16
///     Integration steps per curved arrow.
/// integrator : {'rk4', 'euler', 'rk2'}, default 'rk4'
///     ODE integration method.
/// arrow_size : float, default 6.5
///     Arrowhead size in typographic points.
///
/// Returns
/// -------
/// dict
///     Integrated trajectory polylines, endpoint tangents, and mean speeds.
#[pyfunction]
#[pyo3(signature = (
    xg,
    yg,
    u,
    v,
    density = 1.2,
    grains = None,
    start_points = None,
    scale = 1.0,
    uniform_length = false,
    n_steps = 16,
    integrator = "rk4",
    arrow_size = 6.5
))]
#[allow(clippy::too_many_arguments)]
fn compute_curved_quiver(
    py: Python<'_>,
    xg: &Bound<'_, PyAny>,
    yg: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    density: f64,
    grains: Option<(usize, usize)>,
    start_points: Option<&Bound<'_, PyAny>>,
    scale: f64,
    uniform_length: bool,
    n_steps: usize,
    integrator: &str,
    arrow_size: f64,
) -> PyResult<Py<PyAny>> {
    figure::py_compute_curved_quiver(
        py,
        xg,
        yg,
        u,
        v,
        density,
        grains,
        start_points,
        scale,
        uniform_length,
        n_steps,
        integrator,
        arrow_size,
    )
}

/// Rotate geographic zonal/meridional ``(u, v)`` vectors into a target map projection's tangent frame.
///
/// Parameters
/// ----------
/// projection : str
///     Target geographic projection name (see ``available_geo_projections()``).
/// lon, lat : array-like
///     Point longitudes and latitudes in degrees.
/// u, v : array-like
///     Eastward zonal and northward meridional vector components.
/// center_lon, center_lat : float, optional
///     Optional projection center overrides in degrees.
///
/// Returns
/// -------
/// tuple of (list of float, list of float)
///     Transformed ``(u_proj, v_proj)`` components aligned with projected axes.
#[pyfunction]
#[pyo3(signature = (projection, lon, lat, u, v, center_lon = None, center_lat = None))]
fn transform_vectors(
    projection: &str,
    lon: &Bound<'_, PyAny>,
    lat: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    center_lon: Option<f64>,
    center_lat: Option<f64>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let proj = plotato_geo::GeoProjection::from_name(projection, center_lon, center_lat)
        .ok_or_else(|| PyValueError::new_err(format!("unknown geo projection `{projection}`")))?;
    let clon = if proj.has_own_center_lon() {
        0.0
    } else {
        center_lon.unwrap_or(0.0)
    };
    let lon_v = numpy_extract::extract_1d_or_2d_flat_f64(lon)?;
    let lat_v = numpy_extract::extract_1d_or_2d_flat_f64(lat)?;
    let u_v = numpy_extract::extract_1d_or_2d_flat_f64(u)?;
    let v_v = numpy_extract::extract_1d_or_2d_flat_f64(v)?;
    if lon_v.len() != lat_v.len() || lon_v.len() != u_v.len() || lon_v.len() != v_v.len() {
        return Err(PyValueError::new_err(format!(
            "transform_vectors: lon ({}), lat ({}), u ({}), v ({}) must have equal lengths",
            lon_v.len(),
            lat_v.len(),
            u_v.len(),
            v_v.len()
        )));
    }
    Ok(plotato_geo::transform_vectors(
        &lon_v, &lat_v, &u_v, &v_v, proj, clon,
    ))
}

/// Return the shared zero-dependency JavaScript runtime defining ``window.__plotatoInitEmbed``.
///
/// Returns
/// -------
/// str
///     JavaScript snippet to emit once on pages embedding multiple figures with ``include_js=False``.
#[pyfunction]
pub fn embed_html_runtime_js() -> &'static str {
    plotato_wasm::embed_runtime_js()
}

fn extract_rgba_images(
    frames: Vec<PyReadonlyArray3<'_, u8>>,
) -> PyResult<Vec<plotato_render_wgpu::RgbaImage>> {
    if frames.is_empty() {
        return Err(PyValueError::new_err(
            "cannot encode animation with 0 frames",
        ));
    }
    let mut out = Vec::with_capacity(frames.len());
    for (idx, arr) in frames.into_iter().enumerate() {
        let shape = arr.shape();
        if shape.len() != 3 || (shape[2] != 4 && shape[2] != 3) {
            return Err(PyValueError::new_err(format!(
                "frame {idx} must have shape (H, W, 4) or (H, W, 3), got {:?}",
                shape
            )));
        }
        let h = shape[0] as u32;
        let w = shape[1] as u32;
        let channels = shape[2];
        let view = arr.as_array();
        let pixels = if channels == 4 {
            if let Some(slice) = view.as_slice() {
                slice.to_vec()
            } else {
                view.iter().copied().collect()
            }
        } else {
            let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for y in 0..shape[0] {
                for x in 0..shape[1] {
                    rgba.push(view[[y, x, 0]]);
                    rgba.push(view[[y, x, 1]]);
                    rgba.push(view[[y, x, 2]]);
                    rgba.push(255);
                }
            }
            rgba
        };
        out.push(plotato_render_wgpu::RgbaImage {
            width: w,
            height: h,
            pixels,
        });
    }
    Ok(out)
}

fn map_anim_err(err: plotato::PlotatoError) -> PyErr {
    match err {
        plotato::PlotatoError::UnsupportedFormat(msg) => PyValueError::new_err(msg),
        plotato::PlotatoError::Animation(msg) => {
            if msg.contains("fps must be")
                || msg.contains("representable range")
                || msg.contains("dpi must be")
                || msg.contains("0 frames")
                || msg.contains("0 figure")
                || msg.contains("do not match")
                || msg.contains("unknown animation backend")
            {
                PyValueError::new_err(msg)
            } else {
                PyRuntimeError::new_err(msg)
            }
        }
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Render a sequence of ``FigureHandle`` frames and encode them as animated PNG (APNG) bytes.
///
/// Parameters
/// ----------
/// handles : list of FigureHandle
///     Ordered figure frames to render.
/// dpi : float, default 144.0
///     Rasterization resolution in dots per inch.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
/// backend : str, default 'cpu'
///     Raster backend (``'cpu'``, ``'wgpu-fast'``, or ``'wgpu-quality'``).
///
/// Returns
/// -------
/// bytes
///     Encoded APNG bytes.
#[pyfunction]
#[pyo3(signature = (handles, dpi = 144.0, fps = 30.0, loops = 0, backend = "cpu"))]
fn encode_animation_apng<'py>(
    py: Python<'py>,
    handles: Vec<PyRef<'_, FigureHandle>>,
    dpi: f64,
    fps: f64,
    loops: u32,
    backend: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let specs: Vec<plotato_core::FigureSpec> = handles.iter().map(|h| h.spec.clone()).collect();
    let backend_owned = backend.to_string();
    let bytes = py
        .detach(move || {
            let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
            plotato::encode_apng(&frames, fps, loops)
        })
        .map_err(map_anim_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Render a sequence of ``FigureHandle`` frames and encode them as animated GIF89a bytes.
///
/// Parameters
/// ----------
/// handles : list of FigureHandle
///     Ordered figure frames to render.
/// dpi : float, default 144.0
///     Rasterization resolution in dots per inch.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
/// backend : str, default 'cpu'
///     Raster backend (``'cpu'``, ``'wgpu-fast'``, or ``'wgpu-quality'``).
///
/// Returns
/// -------
/// bytes
///     Encoded GIF89a bytes.
#[pyfunction]
#[pyo3(signature = (handles, dpi = 144.0, fps = 30.0, loops = 0, backend = "cpu"))]
fn encode_animation_gif<'py>(
    py: Python<'py>,
    handles: Vec<PyRef<'_, FigureHandle>>,
    dpi: f64,
    fps: f64,
    loops: u32,
    backend: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let specs: Vec<plotato_core::FigureSpec> = handles.iter().map(|h| h.spec.clone()).collect();
    let backend_owned = backend.to_string();
    let bytes = py
        .detach(move || {
            let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
            plotato::encode_gif(&frames, fps, loops)
        })
        .map_err(map_anim_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Render ``FigureHandle`` frames natively in Rust and save directly to APNG, GIF, MP4, or WebM.
///
/// Parameters
/// ----------
/// handles : list of FigureHandle
///     Ordered figure frames to render.
/// path : str
///     Output file path whose extension selects the format.
/// dpi : float, default 144.0
///     Rasterization resolution in dots per inch.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count for APNG/GIF (``0`` = infinite loop).
/// backend : str, default 'cpu'
///     Raster backend (``'cpu'``, ``'wgpu-fast'``, or ``'wgpu-quality'``).
/// ffmpeg_bin : str, optional
///     Custom ``ffmpeg`` executable path for video output.
/// codec, bitrate : str, optional
///     Optional video codec and bitrate flags forwarded to ``ffmpeg``.
/// extra_args : list of str, optional
///     Additional CLI flags passed to ``ffmpeg``.
#[pyfunction]
#[pyo3(signature = (
    handles,
    path,
    dpi = 144.0,
    fps = 30.0,
    loops = 0,
    backend = "cpu",
    ffmpeg_bin = None,
    codec = None,
    bitrate = None,
    extra_args = None
))]
#[allow(clippy::too_many_arguments)]
fn save_animation_native(
    py: Python<'_>,
    handles: Vec<PyRef<'_, FigureHandle>>,
    path: &str,
    dpi: f64,
    fps: f64,
    loops: u32,
    backend: &str,
    ffmpeg_bin: Option<String>,
    codec: Option<String>,
    bitrate: Option<String>,
    extra_args: Option<Vec<String>>,
) -> PyResult<()> {
    let specs: Vec<plotato_core::FigureSpec> = handles.iter().map(|h| h.spec.clone()).collect();
    let path_owned = std::path::PathBuf::from(path);
    let backend_owned = backend.to_string();
    let extra = extra_args.unwrap_or_default();
    py.detach(move || {
        let format = plotato::AnimationFormat::from_path(&path_owned)?;
        if let Some(parent) = path_owned.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        match format {
            plotato::AnimationFormat::Apng if ffmpeg_bin.is_none() && codec.is_none() => {
                let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
                let bytes = plotato::encode_apng(&frames, fps, loops)?;
                std::fs::write(&path_owned, bytes)?;
                Ok(())
            }
            plotato::AnimationFormat::Gif if ffmpeg_bin.is_none() && codec.is_none() => {
                let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
                let bytes = plotato::encode_gif(&frames, fps, loops)?;
                std::fs::write(&path_owned, bytes)?;
                Ok(())
            }
            _ => {
                let bin = ffmpeg_bin.as_deref().unwrap_or("ffmpeg");
                plotato::export_animation_ffmpeg_with_bin(
                    &specs,
                    &path_owned,
                    format,
                    fps,
                    dpi,
                    &backend_owned,
                    bin,
                    codec.as_deref(),
                    bitrate.as_deref(),
                    &extra,
                )
            }
        }
    })
    .map_err(map_anim_err)
}

/// Encode pre-rendered uint8 RGB/RGBA NumPy arrays directly into animated PNG (APNG) bytes.
///
/// Parameters
/// ----------
/// frames : list of numpy.ndarray
///     Identically sized uint8 arrays of shape ``(H, W, 3)`` or ``(H, W, 4)``.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
///
/// Returns
/// -------
/// bytes
///     Encoded APNG bytes.
#[pyfunction]
#[pyo3(signature = (frames, fps = 30.0, loops = 0))]
fn encode_rgba_apng<'py>(
    py: Python<'py>,
    frames: Vec<PyReadonlyArray3<'_, u8>>,
    fps: f64,
    loops: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let imgs = extract_rgba_images(frames)?;
    let bytes = py
        .detach(move || plotato::encode_apng(&imgs, fps, loops))
        .map_err(map_anim_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Encode pre-rendered uint8 RGB/RGBA NumPy arrays directly into animated GIF89a bytes.
///
/// Parameters
/// ----------
/// frames : list of numpy.ndarray
///     Identically sized uint8 arrays of shape ``(H, W, 3)`` or ``(H, W, 4)``.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
///
/// Returns
/// -------
/// bytes
///     Encoded GIF89a bytes.
#[pyfunction]
#[pyo3(signature = (frames, fps = 30.0, loops = 0))]
fn encode_rgba_gif<'py>(
    py: Python<'py>,
    frames: Vec<PyReadonlyArray3<'_, u8>>,
    fps: f64,
    loops: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let imgs = extract_rgba_images(frames)?;
    let bytes = py
        .detach(move || plotato::encode_gif(&imgs, fps, loops))
        .map_err(map_anim_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Stream pre-rendered uint8 RGB/RGBA NumPy arrays directly into ``ffmpeg`` (zero temporary files).
///
/// Parameters
/// ----------
/// frames : list of numpy.ndarray
///     Identically sized uint8 arrays of shape ``(H, W, 3)`` or ``(H, W, 4)``.
/// path : str
///     Output video file path (e.g. ``.mp4`` or ``.webm``).
/// fps : float, default 30.0
///     Target video frame rate.
/// ffmpeg_bin : str, optional
///     Custom ``ffmpeg`` binary path.
/// codec, bitrate : str, optional
///     Optional video codec and bitrate flags.
/// extra_args : list of str, optional
///     Additional CLI arguments passed to ``ffmpeg``.
#[pyfunction]
#[pyo3(signature = (
    frames,
    path,
    fps = 30.0,
    ffmpeg_bin = None,
    codec = None,
    bitrate = None,
    extra_args = None
))]
#[allow(clippy::too_many_arguments)]
fn save_rgba_ffmpeg(
    py: Python<'_>,
    frames: Vec<PyReadonlyArray3<'_, u8>>,
    path: &str,
    fps: f64,
    ffmpeg_bin: Option<String>,
    codec: Option<String>,
    bitrate: Option<String>,
    extra_args: Option<Vec<String>>,
) -> PyResult<()> {
    let imgs = extract_rgba_images(frames)?;
    let path_owned = std::path::PathBuf::from(path);
    let extra = extra_args.unwrap_or_default();
    py.detach(move || {
        let format = plotato::AnimationFormat::from_path(&path_owned)
            .unwrap_or(plotato::AnimationFormat::Mp4);
        let bin = ffmpeg_bin.as_deref().unwrap_or("ffmpeg");
        plotato::export_rgba_frames_ffmpeg_with_bin(
            &imgs,
            &path_owned,
            format,
            fps,
            bin,
            codec.as_deref(),
            bitrate.as_deref(),
            &extra,
        )
    })
    .map_err(map_anim_err)
}

#[pymodule]
fn _plotato(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FigureHandle>()?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(figure_spec_schema_version, m)?)?;
    m.add_function(wrap_pyfunction!(figure_spec_version, m)?)?;
    m.add_function(wrap_pyfunction!(figure_spec_json_schema, m)?)?;
    m.add_function(wrap_pyfunction!(validate_figure_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(list_journal_qa_presets_json, m)?)?;
    m.add_function(wrap_pyfunction!(embed_html_runtime_js, m)?)?;
    m.add_function(wrap_pyfunction!(encode_animation_apng, m)?)?;
    m.add_function(wrap_pyfunction!(encode_animation_gif, m)?)?;
    m.add_function(wrap_pyfunction!(save_animation_native, m)?)?;
    m.add_function(wrap_pyfunction!(encode_rgba_apng, m)?)?;
    m.add_function(wrap_pyfunction!(encode_rgba_gif, m)?)?;
    m.add_function(wrap_pyfunction!(save_rgba_ffmpeg, m)?)?;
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
    m.add_function(wrap_pyfunction!(parse_wkb_geojson, m)?)?;
    m.add_function(wrap_pyfunction!(parse_wkb_batch_geojson, m)?)?;
    m.add_function(wrap_pyfunction!(read_shapefile, m)?)?;
    m.add_function(wrap_pyfunction!(read_shapefile_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(read_geopackage, m)?)?;
    m.add_function(wrap_pyfunction!(read_geopackage_bytes, m)?)?;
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
    m.add_function(wrap_pyfunction!(compute_dodged_positions, m)?)?;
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
    m.add_function(wrap_pyfunction!(wcag_contrast_ratio_py, m)?)?;
    m.add_function(wrap_pyfunction!(wcag_contrast_ratio_rgba_py, m)?)?;
    m.add_function(wrap_pyfunction!(perceptual_delta_e_py, m)?)?;
    m.add_function(wrap_pyfunction!(check_palette_cvd_py, m)?)?;
    sci_bindings::register_sci_functions(m)?;
    grammar_bindings::register_grammar_functions(m)?;
    Ok(())
}

fn parse_cvd_and_severity(kind: &str, severity: f64) -> PyResult<(CvdType, f64)> {
    let cvd = kind
        .parse::<CvdType>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
        return Err(PyValueError::new_err(format!(
            "severity must be finite and in [0.0, 1.0], got {severity}"
        )));
    }
    Ok((cvd, severity))
}

/// Normalize a Color Vision Deficiency (CVD) alias to its canonical lowercase name.
///
/// Parameters
/// ----------
/// kind : str
///     CVD type or alias (e.g. ``"deuteranopia"``, ``"protan"``, ``"tritanopia"``, ``"achromatopsia"``).
///
/// Returns
/// -------
/// str
///     Canonical CVD name.
#[pyfunction]
fn canonical_cvd_name_py(kind: &str) -> PyResult<&'static str> {
    let cvd = kind
        .parse::<CvdType>()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(cvd.as_str())
}

/// Simulate Color Vision Deficiency on a single 8-bit sRGB color triple.
///
/// Parameters
/// ----------
/// r, g, b : int
///     Input sRGB channels in ``0..=255``.
/// kind : str, default 'deuteranopia'
///     CVD type (``'deuteranopia'``, ``'protanopia'``, ``'tritanopia'``, ``'achromatopsia'``).
/// severity : float, default 1.0
///     Deficiency severity in ``[0.0, 1.0]``.
///
/// Returns
/// -------
/// tuple of (int, int, int)
///     Simulated 8-bit sRGB ``(r, g, b)`` triple.
#[pyfunction]
#[pyo3(signature = (r, g, b, kind = "deuteranopia", severity = 1.0))]
fn simulate_cvd_rgb_py(r: u8, g: u8, b: u8, kind: &str, severity: f64) -> PyResult<(u8, u8, u8)> {
    let (cvd, sev) = parse_cvd_and_severity(kind, severity)?;
    let [sr, sg, sb] = simulate_cvd_rgb([r, g, b], cvd, sev);
    Ok((sr, sg, sb))
}

/// Simulate Color Vision Deficiency on a single normalized floating-point sRGB triple in ``[0, 1]``.
///
/// Parameters
/// ----------
/// r, g, b : float
///     Input sRGB channels in ``[0.0, 1.0]``.
/// kind : str, default 'deuteranopia'
///     CVD type name.
/// severity : float, default 1.0
///     Deficiency severity in ``[0.0, 1.0]``.
///
/// Returns
/// -------
/// tuple of (float, float, float)
///     Simulated normalized sRGB ``(r, g, b)`` triple.
#[pyfunction]
#[pyo3(signature = (r, g, b, kind = "deuteranopia", severity = 1.0))]
fn simulate_cvd_rgb_f64_py(
    r: f64,
    g: f64,
    b: f64,
    kind: &str,
    severity: f64,
) -> PyResult<(f64, f64, f64)> {
    let (cvd, sev) = parse_cvd_and_severity(kind, severity)?;
    for &c in &[r, g, b] {
        if !c.is_finite() || !(0.0..=1.0).contains(&c) {
            return Err(PyValueError::new_err(format!(
                "float RGB channels must be finite and in [0.0, 1.0], got ({r}, {g}, {b})"
            )));
        }
    }
    let [sr, sg, sb] = simulate_cvd_rgb_f64([r, g, b], cvd, sev);
    Ok((sr, sg, sb))
}

/// Simulate Color Vision Deficiency on a hex or named color string and return a hex string.
///
/// Parameters
/// ----------
/// color : str
///     Input color specification (e.g. ``"#e11d48"`` or ``"crimson"``).
/// kind : str, default 'deuteranopia'
///     CVD type name.
/// severity : float, default 1.0
///     Deficiency severity in ``[0.0, 1.0]``.
///
/// Returns
/// -------
/// str
///     Simulated hex color string (``"#rrggbb"``).
#[pyfunction]
#[pyo3(signature = (color, kind = "deuteranopia", severity = 1.0))]
fn simulate_cvd_hex_py(color: &str, kind: &str, severity: f64) -> PyResult<String> {
    let (cvd, sev) = parse_cvd_and_severity(kind, severity)?;
    simulate_cvd_hex(color, cvd, sev)
        .ok_or_else(|| PyValueError::new_err(format!("invalid color specification: {color:?}")))
}

/// Simulate Color Vision Deficiency across a uint8 RGB/RGBA image array in pure Rust.
///
/// Parameters
/// ----------
/// image : numpy.ndarray of shape (H, W, 3) or (H, W, 4)
///     Input uint8 image array.
/// kind : str, default 'deuteranopia'
///     CVD type name.
/// severity : float, default 1.0
///     Deficiency severity in ``[0.0, 1.0]``.
///
/// Returns
/// -------
/// numpy.ndarray
///     Simulated uint8 image array with identical shape.
#[pyfunction]
#[pyo3(signature = (image, kind = "deuteranopia", severity = 1.0))]
fn simulate_cvd_array_py<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'_, u8>,
    kind: &str,
    severity: f64,
) -> PyResult<Bound<'py, PyArray3<u8>>> {
    let (cvd, sev) = parse_cvd_and_severity(kind, severity)?;
    let shape = image.shape();
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    if c != 3 && c != 4 {
        return Err(PyValueError::new_err(format!(
            "image array must have shape (H, W, 3) or (H, W, 4), got ({h}, {w}, {c})"
        )));
    }
    let arr = image.as_array();
    let mut flat = Vec::with_capacity(h * w * c);
    if let Some(slice) = arr.as_slice() {
        flat.extend_from_slice(slice);
    } else {
        for r in 0..h {
            for col in 0..w {
                for ch in 0..c {
                    flat.push(arr[[r, col, ch]]);
                }
            }
        }
    }

    py.detach(|| {
        if c == 4 {
            simulate_cvd_rgba_buffer(&mut flat, cvd, sev);
        } else if sev > 0.0 {
            for px in flat.chunks_exact_mut(3) {
                let out = simulate_cvd_rgb([px[0], px[1], px[2]], cvd, sev);
                px[0] = out[0];
                px[1] = out[1];
                px[2] = out[2];
            }
        }
    });

    let nd = numpy::ndarray::Array3::from_shape_vec((h, w, c), flat)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray3::from_owned_array(py, nd))
}

/// Simulate Color Vision Deficiency across a float64 RGB/RGBA image array in ``[0, 1]``.
///
/// Parameters
/// ----------
/// image : numpy.ndarray of shape (H, W, 3) or (H, W, 4)
///     Input float64 image array with values in ``[0.0, 1.0]``.
/// kind : str, default 'deuteranopia'
///     CVD type name.
/// severity : float, default 1.0
///     Deficiency severity in ``[0.0, 1.0]``.
///
/// Returns
/// -------
/// numpy.ndarray
///     Simulated float64 image array with identical shape.
#[pyfunction]
#[pyo3(signature = (image, kind = "deuteranopia", severity = 1.0))]
fn simulate_cvd_float_array_py<'py>(
    py: Python<'py>,
    image: PyReadonlyArray3<'_, f64>,
    kind: &str,
    severity: f64,
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let (cvd, sev) = parse_cvd_and_severity(kind, severity)?;
    let shape = image.shape();
    let (h, w, c) = (shape[0], shape[1], shape[2]);
    if c != 3 && c != 4 {
        return Err(PyValueError::new_err(format!(
            "image array must have shape (H, W, 3) or (H, W, 4), got ({h}, {w}, {c})"
        )));
    }
    let arr = image.as_array();
    let mut flat = Vec::with_capacity(h * w * c);
    if let Some(slice) = arr.as_slice() {
        flat.extend_from_slice(slice);
    } else {
        for r in 0..h {
            for col in 0..w {
                for ch in 0..c {
                    flat.push(arr[[r, col, ch]]);
                }
            }
        }
    }
    if flat
        .iter()
        .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err(PyValueError::new_err(
            "float image array values must be finite and in [0.0, 1.0]",
        ));
    }

    py.detach(|| {
        if sev > 0.0 {
            for px in flat.chunks_exact_mut(c) {
                if c == 4 && px[3] == 0.0 {
                    continue;
                }
                let out = simulate_cvd_rgb_f64([px[0], px[1], px[2]], cvd, sev);
                px[0] = out[0];
                px[1] = out[1];
                px[2] = out[2];
            }
        }
    });

    let nd = numpy::ndarray::Array3::from_shape_vec((h, w, c), flat)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyArray3::from_owned_array(py, nd))
}

/// Compute the WCAG 2.1 luminance contrast ratio in ``[1.0, 21.0]`` between two 8-bit RGB colors.
///
/// Parameters
/// ----------
/// fg, bg : tuple of (int, int, int)
///     Foreground and background sRGB triples in ``0..=255``.
///
/// Returns
/// -------
/// float
///     WCAG contrast ratio (``>= 4.5`` meets AA for normal text).
#[pyfunction]
fn wcag_contrast_ratio_py(fg: (u8, u8, u8), bg: (u8, u8, u8)) -> f64 {
    wcag_contrast_ratio([fg.0, fg.1, fg.2], [bg.0, bg.1, bg.2])
}

/// Compute the WCAG 2.1 contrast ratio between two normalized RGBA colors after alpha compositing.
///
/// Parameters
/// ----------
/// fg, bg : tuple of (float, float, float, float)
///     Foreground and background RGBA tuples with channels in ``[0.0, 1.0]``.
///
/// Returns
/// -------
/// float
///     WCAG contrast ratio in ``[1.0, 21.0]``.
#[pyfunction]
fn wcag_contrast_ratio_rgba_py(
    fg: (f64, f64, f64, f64),
    bg: (f64, f64, f64, f64),
) -> PyResult<f64> {
    for &(name, vals) in &[
        ("fg", [fg.0, fg.1, fg.2, fg.3]),
        ("bg", [bg.0, bg.1, bg.2, bg.3]),
    ] {
        if vals
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(PyValueError::new_err(format!(
                "{name} RGBA channels must be finite and in [0.0, 1.0], got {vals:?}"
            )));
        }
    }
    Ok(wcag_contrast_ratio_rgba_f64(
        [fg.0, fg.1, fg.2, fg.3],
        [bg.0, bg.1, bg.2, bg.3],
    ))
}

/// Compute the CIEDE2000 perceptual color difference (``Delta E``) between two 8-bit sRGB colors.
///
/// Parameters
/// ----------
/// a, b : tuple of (int, int, int)
///     Input sRGB triples in ``0..=255``.
///
/// Returns
/// -------
/// float
///     Perceptual CIEDE2000 distance ``Delta E``.
#[pyfunction]
fn perceptual_delta_e_py(a: (u8, u8, u8), b: (u8, u8, u8)) -> f64 {
    perceptual_delta_e([a.0, a.1, a.2], [b.0, b.1, b.2])
}

/// Check a discrete RGB palette for indistinguishable color pairs under Color Vision Deficiency.
///
/// Parameters
/// ----------
/// colors : list of (int, int, int)
///     Palette colors as 8-bit sRGB triples.
/// kind : str, default 'deuteranopia'
///     CVD type to simulate.
/// severity : float, default 1.0
///     Deficiency severity in ``[0.0, 1.0]``.
/// min_delta_e : float, default 12.0
///     Minimum acceptable CIEDE2000 separation under simulated vision.
///
/// Returns
/// -------
/// list of dict
///     Conflicting pairs with keys ``i``, ``j``, ``normal_delta_e``, and ``simulated_delta_e``.
#[pyfunction]
#[pyo3(signature = (colors, kind = "deuteranopia", severity = 1.0, min_delta_e = 12.0))]
fn check_palette_cvd_py<'py>(
    py: Python<'py>,
    colors: Vec<(u8, u8, u8)>,
    kind: &str,
    severity: f64,
    min_delta_e: f64,
) -> PyResult<Bound<'py, PyList>> {
    let (cvd, sev) = parse_cvd_and_severity(kind, severity)?;
    if !min_delta_e.is_finite() || min_delta_e <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "min_delta_e must be finite and > 0.0, got {min_delta_e}"
        )));
    }
    let rgbs: Vec<[u8; 3]> = colors.into_iter().map(|(r, g, b)| [r, g, b]).collect();
    let conflicts = check_palette_cvd(&rgbs, cvd, sev, min_delta_e);
    let out = PyList::empty(py);
    for c in conflicts {
        let d = PyDict::new(py);
        d.set_item("i", c.i)?;
        d.set_item("j", c.j)?;
        d.set_item("normal_delta_e", (c.normal_delta_e * 100.0).round() / 100.0)?;
        d.set_item(
            "simulated_delta_e",
            (c.simulated_delta_e * 100.0).round() / 100.0,
        )?;
        out.append(d)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
