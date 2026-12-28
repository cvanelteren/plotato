//! Color normalization (`ColorNorm`) parser.

use super::MAX_DEPTH;
use crate::numpy_extract::extract_1d_f64;
use plotato_core::ColorNorm;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

pub fn parse_color_norm(obj: &Bound<'_, PyAny>) -> PyResult<ColorNorm> {
    parse_color_norm_inner(obj, 0)
}

fn parse_color_norm_inner(obj: &Bound<'_, PyAny>, depth: usize) -> PyResult<ColorNorm> {
    if depth > MAX_DEPTH {
        return Err(PyValueError::new_err(format!(
            "color_norm nesting exceeds maximum depth of {MAX_DEPTH}"
        )));
    }
    if obj.is_none() {
        return Ok(ColorNorm::Linear);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ColorNorm::Linear),
            "log" => Ok(ColorNorm::Log),
            "twoslope" | "two_slope" | "two-slope" => Ok(ColorNorm::TwoSlope { vcenter: 0.0 }),
            "sealevel" | "sea_level" | "sea-level" => Ok(ColorNorm::SeaLevel { sea_level: 0.0 }),
            "diverging" | "centered" => Ok(ColorNorm::Diverging {
                vcenter: 0.0,
                fair: true,
            }),
            "power" => Ok(ColorNorm::Power { gamma: 1.0 }),
            "symlog" => Ok(ColorNorm::SymLog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            }),
            _ => Err(PyValueError::new_err(format!("unknown color norm: {s}"))),
        };
    }
    if let Ok(tup) = obj.cast::<PyTuple>()
        && tup.len() >= 1
    {
        let kind: String = tup.get_item(0)?.extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ColorNorm::Linear),
            "log" => Ok(ColorNorm::Log),
            "twoslope" | "two_slope" | "two-slope" => {
                let vcenter = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    0.0
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("twoslope vcenter must be finite"));
                }
                Ok(ColorNorm::TwoSlope { vcenter })
            }
            "sealevel" | "sea_level" | "sea-level" => {
                let sea_level = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    0.0
                };
                if !sea_level.is_finite() {
                    return Err(PyValueError::new_err("sealevel must be finite"));
                }
                Ok(ColorNorm::SeaLevel { sea_level })
            }
            "boundary" => {
                let boundaries = if tup.len() >= 2 {
                    extract_1d_f64(&tup.get_item(1)?)?
                } else {
                    return Err(PyValueError::new_err(
                        "boundary norm tuple requires boundaries sequence",
                    ));
                };
                if boundaries.len() < 2 {
                    return Err(PyValueError::new_err(
                        "boundary norm requires at least 2 boundary values",
                    ));
                }
                Ok(ColorNorm::Boundary(boundaries))
            }
            "segmented" => {
                let levels = if tup.len() >= 2 {
                    extract_1d_f64(&tup.get_item(1)?)?
                } else {
                    return Err(PyValueError::new_err(
                        "segmented norm tuple requires levels sequence",
                    ));
                };
                if levels.len() < 2 {
                    return Err(PyValueError::new_err(
                        "segmented norm requires at least 2 levels",
                    ));
                }
                Ok(ColorNorm::Segmented(levels))
            }
            "diverging" => {
                let vcenter = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    0.0
                };
                let fair = if tup.len() >= 3 {
                    tup.get_item(2)?.extract::<bool>()?
                } else {
                    true
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("diverging vcenter must be finite"));
                }
                Ok(ColorNorm::Diverging { vcenter, fair })
            }
            "centered" => {
                let vcenter = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    0.0
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("centered vcenter must be finite"));
                }
                Ok(ColorNorm::Diverging {
                    vcenter,
                    fair: true,
                })
            }
            "power" => {
                let gamma = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    1.0
                };
                if !gamma.is_finite() || gamma <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "power norm gamma must be finite and > 0, got {gamma}"
                    )));
                }
                Ok(ColorNorm::Power { gamma })
            }
            "symlog" => {
                let linthresh = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    1.0
                };
                let linscale = if tup.len() >= 3 {
                    tup.get_item(2)?.extract::<f64>()?
                } else {
                    1.0
                };
                let base = if tup.len() >= 4 {
                    tup.get_item(3)?.extract::<f64>()?
                } else {
                    10.0
                };
                if !linthresh.is_finite() || linthresh <= 0.0 {
                    return Err(PyValueError::new_err(
                        "symlog linthresh must be finite and > 0",
                    ));
                }
                if !linscale.is_finite() || linscale <= 0.0 {
                    return Err(PyValueError::new_err(
                        "symlog linscale must be finite and > 0",
                    ));
                }
                if !base.is_finite() || base <= 0.0 || (base - 1.0).abs() < 1e-12 {
                    return Err(PyValueError::new_err(
                        "symlog base must be finite, > 0, and != 1",
                    ));
                }
                Ok(ColorNorm::SymLog {
                    linthresh,
                    linscale,
                    base,
                })
            }
            "discrete" => {
                let boundaries = if tup.len() >= 2 {
                    extract_1d_f64(&tup.get_item(1)?)?
                } else {
                    return Err(PyValueError::new_err(
                        "discrete norm tuple requires boundaries sequence",
                    ));
                };
                if boundaries.len() < 2 {
                    return Err(PyValueError::new_err(
                        "discrete norm requires at least 2 boundary values",
                    ));
                }
                let inner = if tup.len() >= 3 {
                    parse_color_norm_inner(&tup.get_item(2)?, depth + 1)?
                } else {
                    ColorNorm::Linear
                };
                Ok(ColorNorm::Discrete {
                    boundaries,
                    inner: Box::new(inner),
                })
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown color norm tuple kind: {kind}"
            ))),
        };
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind: String = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("color_norm dict must contain 'kind'"))?
            .extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ColorNorm::Linear),
            "log" => Ok(ColorNorm::Log),
            "twoslope" | "two_slope" | "two-slope" => {
                let vcenter = dict
                    .get_item("vcenter")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(0.0);
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("twoslope vcenter must be finite"));
                }
                Ok(ColorNorm::TwoSlope { vcenter })
            }
            "sealevel" | "sea_level" | "sea-level" => {
                let sea_level = match dict.get_item("sea_level")? {
                    Some(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => dict
                        .get_item("vcenter")?
                        .map(|v| v.extract::<Option<f64>>())
                        .transpose()?
                        .flatten()
                        .unwrap_or(0.0),
                };
                if !sea_level.is_finite() {
                    return Err(PyValueError::new_err("sealevel must be finite"));
                }
                Ok(ColorNorm::SeaLevel { sea_level })
            }
            "boundary" => {
                let b_obj = dict.get_item("boundaries")?.ok_or_else(|| {
                    PyValueError::new_err("boundary norm dict must contain 'boundaries'")
                })?;
                let boundaries = extract_1d_f64(&b_obj)?;
                if boundaries.len() < 2 {
                    return Err(PyValueError::new_err(
                        "boundary norm requires at least 2 boundary values",
                    ));
                }
                Ok(ColorNorm::Boundary(boundaries))
            }
            "segmented" => {
                let l_obj = match dict.get_item("levels")? {
                    Some(v) if !v.is_none() => v,
                    _ => dict
                        .get_item("boundaries")?
                        .filter(|v| !v.is_none())
                        .ok_or_else(|| {
                            PyValueError::new_err(
                                "segmented norm dict must contain 'levels' or 'boundaries'",
                            )
                        })?,
                };
                let levels = extract_1d_f64(&l_obj)?;
                if levels.len() < 2 {
                    return Err(PyValueError::new_err(
                        "segmented norm requires at least 2 levels",
                    ));
                }
                Ok(ColorNorm::Segmented(levels))
            }
            "diverging" => {
                let vcenter = dict
                    .get_item("vcenter")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(0.0);
                let fair = dict
                    .get_item("fair")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("diverging vcenter must be finite"));
                }
                Ok(ColorNorm::Diverging { vcenter, fair })
            }
            "centered" => {
                let vcenter = dict
                    .get_item("vcenter")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(0.0);
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("centered vcenter must be finite"));
                }
                Ok(ColorNorm::Diverging {
                    vcenter,
                    fair: true,
                })
            }
            "power" => {
                let gamma = dict
                    .get_item("gamma")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                if !gamma.is_finite() || gamma <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "power norm gamma must be finite and > 0, got {gamma}"
                    )));
                }
                Ok(ColorNorm::Power { gamma })
            }
            "symlog" => {
                let linthresh = dict
                    .get_item("linthresh")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                let linscale = dict
                    .get_item("linscale")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(10.0);
                if !linthresh.is_finite() || linthresh <= 0.0 {
                    return Err(PyValueError::new_err(
                        "symlog linthresh must be finite and > 0",
                    ));
                }
                if !linscale.is_finite() || linscale <= 0.0 {
                    return Err(PyValueError::new_err(
                        "symlog linscale must be finite and > 0",
                    ));
                }
                if !base.is_finite() || base <= 0.0 || (base - 1.0).abs() < 1e-12 {
                    return Err(PyValueError::new_err(
                        "symlog base must be finite, > 0, and != 1",
                    ));
                }
                Ok(ColorNorm::SymLog {
                    linthresh,
                    linscale,
                    base,
                })
            }
            "discrete" => {
                let b_obj = match dict.get_item("boundaries")? {
                    Some(v) if !v.is_none() => v,
                    _ => dict
                        .get_item("levels")?
                        .filter(|v| !v.is_none())
                        .ok_or_else(|| {
                            PyValueError::new_err(
                                "discrete norm dict must contain 'boundaries' or 'levels'",
                            )
                        })?,
                };
                let boundaries = extract_1d_f64(&b_obj)?;
                if boundaries.len() < 2 {
                    return Err(PyValueError::new_err(
                        "discrete norm requires at least 2 boundary values",
                    ));
                }
                let inner = match dict.get_item("inner")? {
                    Some(v) if !v.is_none() => parse_color_norm_inner(&v, depth + 1)?,
                    _ => ColorNorm::Linear,
                };
                Ok(ColorNorm::Discrete {
                    boundaries,
                    inner: Box::new(inner),
                })
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown color norm kind: {kind}"
            ))),
        };
    }
    if let Ok(kind_attr) = obj.getattr("kind") {
        let kind: String = kind_attr.extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ColorNorm::Linear),
            "log" => Ok(ColorNorm::Log),
            "twoslope" | "two_slope" | "two-slope" => {
                let vcenter = match obj.getattr("vcenter") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 0.0,
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("twoslope vcenter must be finite"));
                }
                Ok(ColorNorm::TwoSlope { vcenter })
            }
            "sealevel" | "sea_level" | "sea-level" => {
                let sea_level = match obj.getattr("sea_level") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => match obj.getattr("vcenter") {
                        Ok(v) if !v.is_none() => v.extract::<f64>()?,
                        _ => 0.0,
                    },
                };
                if !sea_level.is_finite() {
                    return Err(PyValueError::new_err("sealevel must be finite"));
                }
                Ok(ColorNorm::SeaLevel { sea_level })
            }
            "boundary" => {
                let b_obj = obj.getattr("boundaries").map_err(|_| {
                    PyValueError::new_err("boundary norm object must have 'boundaries' attribute")
                })?;
                let boundaries = extract_1d_f64(&b_obj)?;
                if boundaries.len() < 2 {
                    return Err(PyValueError::new_err(
                        "boundary norm requires at least 2 boundary values",
                    ));
                }
                Ok(ColorNorm::Boundary(boundaries))
            }
            "segmented" => {
                let l_obj = obj
                    .getattr("levels")
                    .or_else(|_| obj.getattr("boundaries"))
                    .map_err(|_| {
                        PyValueError::new_err(
                            "segmented norm object must have 'levels' or 'boundaries' attribute",
                        )
                    })?;
                let levels = extract_1d_f64(&l_obj)?;
                if levels.len() < 2 {
                    return Err(PyValueError::new_err(
                        "segmented norm requires at least 2 levels",
                    ));
                }
                Ok(ColorNorm::Segmented(levels))
            }
            "diverging" => {
                let vcenter = match obj.getattr("vcenter") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 0.0,
                };
                let fair = match obj.getattr("fair") {
                    Ok(v) if !v.is_none() => v.extract::<bool>()?,
                    _ => true,
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("diverging vcenter must be finite"));
                }
                Ok(ColorNorm::Diverging { vcenter, fair })
            }
            "centered" => {
                let vcenter = match obj.getattr("vcenter") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 0.0,
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("centered vcenter must be finite"));
                }
                Ok(ColorNorm::Diverging {
                    vcenter,
                    fair: true,
                })
            }
            "power" => {
                let gamma = match obj.getattr("gamma") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 1.0,
                };
                if !gamma.is_finite() || gamma <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "power norm gamma must be finite and > 0, got {gamma}"
                    )));
                }
                Ok(ColorNorm::Power { gamma })
            }
            "symlog" => {
                let linthresh = match obj.getattr("linthresh") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 1.0,
                };
                let linscale = match obj.getattr("linscale") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 1.0,
                };
                let base = match obj.getattr("base") {
                    Ok(v) if !v.is_none() => v.extract::<f64>()?,
                    _ => 10.0,
                };
                if !linthresh.is_finite() || linthresh <= 0.0 {
                    return Err(PyValueError::new_err(
                        "symlog linthresh must be finite and > 0",
                    ));
                }
                if !linscale.is_finite() || linscale <= 0.0 {
                    return Err(PyValueError::new_err(
                        "symlog linscale must be finite and > 0",
                    ));
                }
                if !base.is_finite() || base <= 0.0 || (base - 1.0).abs() < 1e-12 {
                    return Err(PyValueError::new_err(
                        "symlog base must be finite, > 0, and != 1",
                    ));
                }
                Ok(ColorNorm::SymLog {
                    linthresh,
                    linscale,
                    base,
                })
            }
            "discrete" => {
                let b_obj = obj
                    .getattr("boundaries")
                    .or_else(|_| obj.getattr("levels"))
                    .map_err(|_| {
                        PyValueError::new_err(
                            "discrete norm object must have 'boundaries' or 'levels' attribute",
                        )
                    })?;
                let boundaries = extract_1d_f64(&b_obj)?;
                if boundaries.len() < 2 {
                    return Err(PyValueError::new_err(
                        "discrete norm requires at least 2 boundary values",
                    ));
                }
                let inner = match obj.getattr("inner") {
                    Ok(v) if !v.is_none() => parse_color_norm_inner(&v, depth + 1)?,
                    _ => ColorNorm::Linear,
                };
                Ok(ColorNorm::Discrete {
                    boundaries,
                    inner: Box::new(inner),
                })
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown color norm kind: {kind}"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "color_norm must be 'linear', 'log', 'twoslope', 'boundary', 'segmented', 'diverging', 'centered', 'power', 'symlog', 'discrete', tuple, dict, or Norm object",
    ))
}
