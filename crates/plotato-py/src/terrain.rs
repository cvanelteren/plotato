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

/// List all built-in pure-Rust geographic map projection and preset names.
///
/// Returns
/// -------
/// list of str
///     Canonical projection identifiers accepted by ``subplots(proj=...)``.
#[pyfunction]
pub(crate) fn available_geo_projections() -> Vec<String> {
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
pub(crate) fn available_basemaps() -> Vec<String> {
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
pub(crate) fn hypsometric_colormaps() -> Vec<String> {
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
pub(crate) fn compute_hillshade_py<'py>(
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
#[allow(clippy::type_complexity)]
pub(crate) fn horn_gradient_py<'py>(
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
pub(crate) fn blend_hillshade_rgba_py<'py>(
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
        return Err(errors::data_err(
            py,
            format!("base_rgba must have shape (H, W, 3) or (H, W, 4), got ({h}, {w}, {c})"),
        ));
    }
    let (inten, in_r, in_c) = numpy_extract::extract_2d_f64(intensity)?;
    if (in_r, in_c) != (h, w) {
        return Err(errors::data_err(
            py,
            format!("intensity shape ({in_r}, {in_c}) != base_rgba spatial shape ({h}, {w})"),
        ));
    }
    let mode = plotato_geo::BlendMode::from_name(blend_mode).ok_or_else(|| {
        errors::spec_err(
            py,
            format!(
                "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
            ),
        )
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
    let ls = plotato_geo::LightSource {
        hsv_min_val,
        hsv_max_val,
        hsv_min_sat,
        hsv_max_sat,
        ..plotato_geo::LightSource::default()
    };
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
pub(crate) fn shade_elevation_rgba_py<'py>(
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
        errors::spec_err(
            py,
            format!(
                "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
            ),
        )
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
        Some(Colormap::by_name(cm_name).map_err(|e| errors::spec_err(py, e.to_string()))?)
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
