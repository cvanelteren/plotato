#[allow(unused_imports)]
use crate::{errors, figure, numpy_extract, parse};
#[allow(unused_imports)]
use numpy::{PyArray2, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods};
#[allow(unused_imports)]
use plotato_style::{
    ColorCycle, Colormap, CvdType, FontWeight, HYPSOMETRIC_COLORMAP_NAMES, JournalPreset,
    check_palette_cvd, perceptual_delta_e, simulate_cvd_hex, simulate_cvd_rgb,
    simulate_cvd_rgb_f64, simulate_cvd_rgba_buffer, wcag_contrast_ratio,
    wcag_contrast_ratio_rgba_f64,
};
#[allow(unused_imports)]
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[allow(unused_imports)]
use pyo3::types::{PyBytes, PyDict, PyList};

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
pub(crate) fn colormap_lut(name: &str) -> PyResult<Vec<[u8; 4]>> {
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
pub(crate) fn cycle_colors(name: &str) -> PyResult<Vec<String>> {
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
pub(crate) fn named_color_rgba8(name: &str) -> PyResult<[u8; 4]> {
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
pub(crate) fn register_font_file(path: &str) -> PyResult<usize> {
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
pub(crate) fn register_font_dir(dir: &str) -> PyResult<usize> {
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
pub(crate) fn registered_font_paths() -> Vec<String> {
    plotato_style::registered_font_paths()
        .into_iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect()
}

/// Clear all user-registered custom fonts, reverting to bundled and system fallback fonts.
#[pyfunction]
pub(crate) fn clear_registered_fonts() {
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
pub(crate) fn measure_text_size_pt(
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
pub(crate) fn estimate_text_size_heuristic_pt(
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
pub(crate) fn barycentric_to_cartesian(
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
pub(crate) fn cartesian_to_barycentric(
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
pub(crate) fn compute_beeswarm_offsets(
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
pub(crate) fn compute_beeswarm_offsets_elliptical(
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
pub(crate) fn compute_dodged_offsets(n_groups: usize, total_width: f64) -> (Vec<f64>, f64) {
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
pub(crate) fn compute_dodged_positions(
    n_categories: usize,
    n_hues: usize,
    group_width: f64,
) -> Vec<Vec<f64>> {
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
#[allow(clippy::type_complexity)]
pub(crate) fn squarify_treemap(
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
pub(crate) fn compute_sankey_layout(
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
pub(crate) fn compute_curved_quiver(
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
pub(crate) fn transform_vectors(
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
