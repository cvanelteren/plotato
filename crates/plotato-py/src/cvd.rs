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

pub(crate) fn parse_cvd_and_severity(kind: &str, severity: f64) -> PyResult<(CvdType, f64)> {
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
pub(crate) fn canonical_cvd_name_py(kind: &str) -> PyResult<&'static str> {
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
pub(crate) fn simulate_cvd_rgb_py(
    r: u8,
    g: u8,
    b: u8,
    kind: &str,
    severity: f64,
) -> PyResult<(u8, u8, u8)> {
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
pub(crate) fn simulate_cvd_rgb_f64_py(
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
pub(crate) fn simulate_cvd_hex_py(color: &str, kind: &str, severity: f64) -> PyResult<String> {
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
pub(crate) fn simulate_cvd_array_py<'py>(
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
            for px in flat.as_chunks_mut::<3>().0 {
                let out = simulate_cvd_rgb(*px, cvd, sev);
                *px = out;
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
pub(crate) fn simulate_cvd_float_array_py<'py>(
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
pub(crate) fn wcag_contrast_ratio_py(fg: (u8, u8, u8), bg: (u8, u8, u8)) -> f64 {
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
pub(crate) fn wcag_contrast_ratio_rgba_py(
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
pub(crate) fn perceptual_delta_e_py(a: (u8, u8, u8), b: (u8, u8, u8)) -> f64 {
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
pub(crate) fn check_palette_cvd_py<'py>(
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
