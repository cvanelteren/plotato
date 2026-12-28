//! Primitive color, share-mode, scale-kind, and style enum parsers.

use crate::numpy_extract::extract_1d_f64;
use plotato_core::{
    AbcLocation, Interpolation, LegendLocation, ScaleKind, ShareMode, Side, StepMode,
};
use plotato_style::{
    Color, ColorCycle, LineCap, LineStyle, MarkerShape, TextAlign, TickDirection, parse_color,
    parse_color_with_cycle,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyTuple};

pub fn parse_color_spec(spec: &str, cycle: Option<&ColorCycle>) -> PyResult<Color> {
    let res = match cycle {
        Some(c) => parse_color_with_cycle(spec, c),
        None => parse_color(spec),
    };
    res.map_err(|e| PyValueError::new_err(e.to_string()))
}

pub fn parse_share_mode(obj: &Bound<'_, PyAny>) -> PyResult<ShareMode> {
    if obj.is_instance_of::<PyBool>() {
        let b = obj.extract::<bool>()?;
        return Ok(if b { ShareMode::Auto } else { ShareMode::None });
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "none" | "false" | "0" => Ok(ShareMode::None),
            "auto" | "true" | "1" => Ok(ShareMode::Auto),
            "all" => Ok(ShareMode::All),
            "row" | "rows" => Ok(ShareMode::Row),
            "col" | "cols" => Ok(ShareMode::Col),
            _ => Err(PyValueError::new_err(format!("unknown share mode: {s}"))),
        };
    }
    if let Ok(i) = obj.extract::<i64>() {
        return Ok(if i != 0 {
            ShareMode::Auto
        } else {
            ShareMode::None
        });
    }
    Err(PyValueError::new_err(
        "share mode must be a bool or one of 'auto', 'all', 'row', 'col', 'none'",
    ))
}

fn parse_power_scale(gamma: f64, inverse: bool) -> PyResult<ScaleKind> {
    if !gamma.is_finite() || gamma <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "power scale gamma must be finite and > 0, got {gamma}"
        )));
    }
    Ok(ScaleKind::Power { gamma, inverse })
}

fn parse_mercator_scale(thresh: f64) -> PyResult<ScaleKind> {
    if !thresh.is_finite() || thresh <= 0.0 || thresh >= 90.0 {
        return Err(PyValueError::new_err(format!(
            "mercator scale thresh must be finite and in (0, 90), got {thresh}"
        )));
    }
    Ok(ScaleKind::MercatorLat { thresh })
}

fn parse_asinh_scale(linear_width: f64) -> PyResult<ScaleKind> {
    if !linear_width.is_finite() || linear_width <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "asinh scale linear_width must be finite and > 0, got {linear_width}"
        )));
    }
    Ok(ScaleKind::Asinh { linear_width })
}

fn parse_logicle_scale(t: f64, w: f64, m: f64, a: f64) -> PyResult<ScaleKind> {
    if !t.is_finite() || t <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "logicle scale t must be finite and > 0, got {t}"
        )));
    }
    if !m.is_finite() || m <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "logicle scale m must be finite and > 0, got {m}"
        )));
    }
    if !w.is_finite() || w < 0.0 {
        return Err(PyValueError::new_err(format!(
            "logicle scale w must be finite and >= 0, got {w}"
        )));
    }
    if !a.is_finite() {
        return Err(PyValueError::new_err(format!(
            "logicle scale a must be finite, got {a}"
        )));
    }
    let m_plus_a = m + a;
    if m_plus_a <= 0.0 || a < -w || w >= m || (2.0 * w) >= m_plus_a {
        return Err(PyValueError::new_err(format!(
            "invalid logicle scale parameters (t={t}, w={w}, m={m}, a={a}): require m+a > 0, a >= -w, w < m, and 2*w < m+a"
        )));
    }
    Ok(ScaleKind::Logicle { t, w, m, a })
}

pub fn parse_scale_kind(obj: &Bound<'_, PyAny>) -> PyResult<ScaleKind> {
    if let Ok(s) = obj.extract::<String>() {
        return ScaleKind::from_name(&s)
            .ok_or_else(|| PyValueError::new_err(format!("unknown scale kind: {s}")));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind: String = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("scale dict must contain 'kind'"))?
            .extract()?;
        let norm = kind.trim().to_ascii_lowercase();
        return match norm.as_str() {
            "linear" => Ok(ScaleKind::Linear),
            "log" => {
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(10.0);
                Ok(ScaleKind::Log { base })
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
                Ok(ScaleKind::Symlog {
                    linthresh,
                    linscale,
                    base,
                })
            }
            "power" => {
                let gamma = match dict
                    .get_item("gamma")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                {
                    Some(g) => g,
                    None => dict
                        .get_item("power")?
                        .map(|v| v.extract::<Option<f64>>())
                        .transpose()?
                        .flatten()
                        .unwrap_or(1.0),
                };
                let inverse = dict
                    .get_item("inverse")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(false);
                parse_power_scale(gamma, inverse)
            }
            "mercator" | "merclat" | "mercator_lat" | "merc" => {
                let thresh = dict
                    .get_item("thresh")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(85.0);
                parse_mercator_scale(thresh)
            }
            "exp" => {
                let a = dict
                    .get_item("a")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(std::f64::consts::E);
                let b = dict
                    .get_item("b")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                let c = dict
                    .get_item("c")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                let inverse = dict
                    .get_item("inverse")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(false);
                Ok(ScaleKind::Exp { a, b, c, inverse })
            }
            "cutoff" => {
                let thresholds = match dict.get_item("thresholds")? {
                    Some(v) if !v.is_none() => extract_1d_f64(&v)?,
                    _ => {
                        return Err(PyValueError::new_err(
                            "cutoff scale dict must contain 'thresholds'",
                        ));
                    }
                };
                if thresholds.is_empty() {
                    return Err(PyValueError::new_err(
                        "cutoff scale 'thresholds' must not be empty",
                    ));
                }
                let scales = match dict.get_item("scales")? {
                    Some(v) if !v.is_none() => extract_1d_f64(&v)?,
                    _ => Vec::new(),
                };
                Ok(ScaleKind::Cutoff { thresholds, scales })
            }
            "asinh" => {
                let linear_width = dict
                    .get_item("linear_width")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                parse_asinh_scale(linear_width)
            }
            "logicle" | "biexponential" | "biexp" => {
                let get_opt = |lo: &str, hi: &str| -> PyResult<Option<f64>> {
                    if let Some(v) = dict.get_item(lo)?
                        && !v.is_none()
                    {
                        return Ok(Some(v.extract::<f64>()?));
                    }
                    if let Some(v) = dict.get_item(hi)?
                        && !v.is_none()
                    {
                        return Ok(Some(v.extract::<f64>()?));
                    }
                    Ok(None)
                };
                let t = get_opt("t", "T")?.unwrap_or(262_144.0);
                let w = get_opt("w", "W")?.unwrap_or(0.5);
                let m = get_opt("m", "M")?.unwrap_or(4.5);
                let a = get_opt("a", "A")?.unwrap_or(0.0);
                parse_logicle_scale(t, w, m, a)
            }
            "categorical" => {
                let cats = dict
                    .get_item("categories")?
                    .map(|v| v.extract::<Option<Vec<String>>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_default();
                Ok(ScaleKind::Categorical(cats))
            }
            _ => ScaleKind::from_name(&norm)
                .ok_or_else(|| PyValueError::new_err(format!("unknown scale kind: {kind}"))),
        };
    }
    if let Ok(tup) = obj.cast::<PyTuple>()
        && tup.len() >= 1
    {
        let kind: String = tup.get_item(0)?.extract()?;
        let norm = kind.trim().to_ascii_lowercase();
        return match norm.as_str() {
            "log" => {
                let base = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    10.0
                };
                Ok(ScaleKind::Log { base })
            }
            "symlog" => {
                let linthresh = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    1.0
                };
                let base = if tup.len() >= 3 {
                    tup.get_item(2)?.extract::<f64>()?
                } else {
                    10.0
                };
                let linscale = if tup.len() >= 4 {
                    tup.get_item(3)?.extract::<f64>()?
                } else {
                    1.0
                };
                Ok(ScaleKind::Symlog {
                    linthresh,
                    linscale,
                    base,
                })
            }
            "power" => {
                let gamma = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    1.0
                };
                let inverse = if tup.len() >= 3 {
                    tup.get_item(2)?.extract::<bool>()?
                } else {
                    false
                };
                parse_power_scale(gamma, inverse)
            }
            "mercator" | "merclat" | "mercator_lat" | "merc" => {
                let thresh = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    85.0
                };
                parse_mercator_scale(thresh)
            }
            "exp" => {
                let a = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    std::f64::consts::E
                };
                let b = if tup.len() >= 3 {
                    tup.get_item(2)?.extract::<f64>()?
                } else {
                    1.0
                };
                let c = if tup.len() >= 4 {
                    tup.get_item(3)?.extract::<f64>()?
                } else {
                    1.0
                };
                let inverse = if tup.len() >= 5 {
                    tup.get_item(4)?.extract::<bool>()?
                } else {
                    false
                };
                Ok(ScaleKind::Exp { a, b, c, inverse })
            }
            "cutoff" => {
                let thresholds = if tup.len() >= 2 {
                    extract_1d_f64(&tup.get_item(1)?)?
                } else {
                    return Err(PyValueError::new_err(
                        "cutoff scale tuple requires thresholds sequence",
                    ));
                };
                if thresholds.is_empty() {
                    return Err(PyValueError::new_err(
                        "cutoff scale 'thresholds' must not be empty",
                    ));
                }
                let scales = if tup.len() >= 3 {
                    extract_1d_f64(&tup.get_item(2)?)?
                } else {
                    Vec::new()
                };
                Ok(ScaleKind::Cutoff { thresholds, scales })
            }
            "asinh" => {
                let linear_width = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    1.0
                };
                parse_asinh_scale(linear_width)
            }
            "logicle" | "biexponential" | "biexp" => {
                let t = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<f64>()?
                } else {
                    262_144.0
                };
                let w = if tup.len() >= 3 {
                    tup.get_item(2)?.extract::<f64>()?
                } else {
                    0.5
                };
                let m = if tup.len() >= 4 {
                    tup.get_item(3)?.extract::<f64>()?
                } else {
                    4.5
                };
                let a = if tup.len() >= 5 {
                    tup.get_item(4)?.extract::<f64>()?
                } else {
                    0.0
                };
                parse_logicle_scale(t, w, m, a)
            }
            "categorical" => {
                let cats = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<Vec<String>>()?
                } else {
                    Vec::new()
                };
                Ok(ScaleKind::Categorical(cats))
            }
            _ => ScaleKind::from_name(&norm)
                .ok_or_else(|| PyValueError::new_err(format!("unknown scale tuple kind: {kind}"))),
        };
    }
    Err(PyValueError::new_err(
        "scale must be a string ('linear', 'log', 'symlog', 'logit', 'power', 'inverse', 'sine', 'mercator', 'exp', 'cutoff', 'asinh', 'logicle', 'biexponential', 'datetime'), tuple, or dict",
    ))
}

pub fn parse_text_align(s: &str) -> PyResult<TextAlign> {
    match s.trim().to_ascii_lowercase().as_str() {
        "left" | "l" => Ok(TextAlign::Left),
        "center" | "c" => Ok(TextAlign::Center),
        "right" | "r" => Ok(TextAlign::Right),
        _ => Err(PyValueError::new_err(format!("unknown text align: {s}"))),
    }
}

pub fn parse_linestyle(s: &str) -> PyResult<LineStyle> {
    LineStyle::from_str_spec(s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown linestyle: {s}")))
}

pub fn parse_marker(s: &str) -> PyResult<MarkerShape> {
    MarkerShape::from_str_spec(s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown marker: {s}")))
}

pub fn parse_step_mode(s: &str) -> PyResult<StepMode> {
    StepMode::from_name(s).ok_or_else(|| PyValueError::new_err(format!("unknown step mode: {s}")))
}

pub fn parse_interpolation(s: &str) -> PyResult<Interpolation> {
    Interpolation::from_name(s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown interpolation: {s}")))
}

pub fn parse_side(s: &str) -> PyResult<Side> {
    Side::from_name(s).ok_or_else(|| PyValueError::new_err(format!("unknown side: {s}")))
}

pub fn parse_legend_location(s: &str) -> PyResult<LegendLocation> {
    LegendLocation::from_name(s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown legend location: {s}")))
}

pub fn parse_text_valign(s: &str) -> PyResult<plotato_style::TextVAlign> {
    plotato_style::TextVAlign::from_str_spec(s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown vertical alignment: {s}")))
}

pub fn parse_abc_location(s: &str) -> PyResult<AbcLocation> {
    match s.trim().to_ascii_lowercase().as_str() {
        "l" | "left" | "outer" | "ul_outer" | "upper_left_outer" | "upper left outer" => {
            Ok(AbcLocation::UpperLeftOuter)
        }
        "c" | "center" | "uc_outer" | "center_outer" | "center outer" | "upper_center_outer"
        | "upper center outer" => Ok(AbcLocation::CenterOuter),
        "r" | "right" | "ur_outer" | "upper_right_outer" | "upper right outer" => {
            Ok(AbcLocation::UpperRightOuter)
        }
        "ol" | "outer_left" | "outer left" | "outer-left" | "outerleft" => {
            Ok(AbcLocation::OuterLeft)
        }
        "or" | "outer_right" | "outer right" | "outer-right" | "outerright" => {
            Ok(AbcLocation::OuterRight)
        }
        "ul" | "upper left" | "upper_left" | "upper-left" | "ul_inner" | "inner"
        | "upper_left_inner" | "upper left inner" => Ok(AbcLocation::UpperLeftInner),
        "uc" | "upper center" | "upper_center" | "upper-center" | "uc_inner"
        | "upper_center_inner" | "upper center inner" => Ok(AbcLocation::UpperCenterInner),
        "ur" | "upper right" | "upper_right" | "upper-right" | "ur_inner" | "upper_right_inner"
        | "upper right inner" => Ok(AbcLocation::UpperRightInner),
        "ll" | "lower left" | "lower_left" | "lower-left" | "ll_inner" | "lower_left_inner"
        | "lower left inner" => Ok(AbcLocation::LowerLeftInner),
        "lc" | "lower center" | "lower_center" | "lower-center" | "lc_inner"
        | "lower_center_inner" | "lower center inner" => Ok(AbcLocation::LowerCenterInner),
        "lr" | "lower right" | "lower_right" | "lower-right" | "lr_inner" | "lower_right_inner"
        | "lower right inner" => Ok(AbcLocation::LowerRightInner),
        _ => Err(PyValueError::new_err(format!("unknown abc location: {s}"))),
    }
}

pub fn parse_tick_direction(s: &str) -> PyResult<TickDirection> {
    match s.trim().to_ascii_lowercase().as_str() {
        "out" => Ok(TickDirection::Out),
        "in" => Ok(TickDirection::In),
        "inout" | "in_out" | "in-out" => Ok(TickDirection::InOut),
        _ => Err(PyValueError::new_err(format!(
            "unknown tick direction: {s} (expected 'out', 'in', or 'inout')"
        ))),
    }
}

pub fn parse_line_cap(s: &str) -> PyResult<LineCap> {
    LineCap::from_str_spec(s).ok_or_else(|| PyValueError::new_err(format!("unknown capstyle: {s}")))
}
