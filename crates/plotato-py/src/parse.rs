//! Parsing helpers converting Python primitives/strings into `plotato-style` and `plotato-core` types.

use crate::numpy_extract::extract_1d_f64;
use plotato_core::{
    AbcLocation, BackendKind, ColorNorm, FormatterSpec, GeoProjection, GuideTarget, Interpolation,
    LegendEntry, LegendLocation, LegendSwatchKind, LocatorSpec, ScaleKind, ShareMode, Side,
    StepMode, ThemeOverride,
};
use plotato_style::{
    Color, ColorCycle, FontWeight, HatchPattern, LineCap, LineStyle, MarkerShape, SpineVisibility,
    TextAlign, TickDirection, parse_color, parse_color_with_cycle,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PySequence, PyString, PyTuple};

/// Maximum recursion depth for nested Python color norms and legend entries.
const MAX_DEPTH: usize = 16;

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

fn parse_simple_scale_name(name: &str) -> Option<ScaleKind> {
    match name.trim().to_ascii_lowercase().as_str() {
        "linear" => Some(ScaleKind::Linear),
        "log" => Some(ScaleKind::Log { base: 10.0 }),
        "symlog" => Some(ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        }),
        "datetime" | "date" => Some(ScaleKind::DateTime),
        "logit" => Some(ScaleKind::Logit),
        "power" => Some(ScaleKind::Power {
            gamma: 1.0,
            inverse: false,
        }),
        "inverse" => Some(ScaleKind::Inverse),
        "sine" | "sinelat" | "sine_lat" | "sin" => Some(ScaleKind::SineLat),
        "mercator" | "merclat" | "mercator_lat" | "merc" => {
            Some(ScaleKind::MercatorLat { thresh: 85.0 })
        }
        "exp" => Some(ScaleKind::Exp {
            a: std::f64::consts::E,
            b: 1.0,
            c: 1.0,
            inverse: false,
        }),
        "asinh" => Some(ScaleKind::Asinh { linear_width: 1.0 }),
        "logicle" | "biexponential" | "biexp" => Some(ScaleKind::logicle_default()),
        _ => None,
    }
}

pub fn parse_scale_kind(obj: &Bound<'_, PyAny>) -> PyResult<ScaleKind> {
    if let Ok(s) = obj.extract::<String>() {
        return parse_simple_scale_name(&s)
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
            _ => parse_simple_scale_name(&norm)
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
            _ => parse_simple_scale_name(&norm)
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
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "false" | "default" => Ok(StepMode::None),
        "pre" | "steps-pre" => Ok(StepMode::Pre),
        "mid" | "steps-mid" => Ok(StepMode::Mid),
        "post" | "steps" | "steps-post" => Ok(StepMode::Post),
        _ => Err(PyValueError::new_err(format!("unknown step mode: {s}"))),
    }
}

pub fn parse_interpolation(s: &str) -> PyResult<Interpolation> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nearest" | "none" => Ok(Interpolation::Nearest),
        "bilinear" | "linear" => Ok(Interpolation::Bilinear),
        _ => Err(PyValueError::new_err(format!("unknown interpolation: {s}"))),
    }
}

pub fn parse_side(s: &str) -> PyResult<Side> {
    match s.trim().to_ascii_lowercase().as_str() {
        "right" | "r" => Ok(Side::Right),
        "left" | "l" => Ok(Side::Left),
        "top" | "t" => Ok(Side::Top),
        "bottom" | "b" => Ok(Side::Bottom),
        _ => Err(PyValueError::new_err(format!("unknown side: {s}"))),
    }
}

pub fn parse_legend_location(s: &str) -> PyResult<LegendLocation> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ur" | "upper right" | "upper_right" | "upper-right" | "best" => {
            Ok(LegendLocation::UpperRight)
        }
        "ul" | "upper left" | "upper_left" | "upper-left" => Ok(LegendLocation::UpperLeft),
        "ll" | "lower left" | "lower_left" | "lower-left" => Ok(LegendLocation::LowerLeft),
        "lr" | "lower right" | "lower_right" | "lower-right" => Ok(LegendLocation::LowerRight),
        "uc" | "upper center" | "upper_center" | "upper-center" => Ok(LegendLocation::UpperCenter),
        "lc" | "lower center" | "lower_center" | "lower-center" => Ok(LegendLocation::LowerCenter),
        "cl" | "center left" | "center_left" | "center-left" => Ok(LegendLocation::CenterLeft),
        "cr" | "center right" | "center_right" | "center-right" => Ok(LegendLocation::CenterRight),
        "c" | "center" => Ok(LegendLocation::Center),
        "t" | "top" | "outer top" | "outer_top" | "outer-top" => Ok(LegendLocation::OuterTop),
        "b" | "bottom" | "outer bottom" | "outer_bottom" | "outer-bottom" => {
            Ok(LegendLocation::OuterBottom)
        }
        "l" | "left" | "outer left" | "outer_left" | "outer-left" => Ok(LegendLocation::OuterLeft),
        "r" | "right" | "outer right" | "outer_right" | "outer-right" => {
            Ok(LegendLocation::OuterRight)
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown legend location: {s}"
        ))),
    }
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

pub fn parse_theme_override(obj: &Bound<'_, PyAny>) -> PyResult<ThemeOverride> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("theme overrides must be a dict"))?;
    let mut ov = ThemeOverride::default();
    for (k, v) in dict.iter() {
        if v.is_none() {
            continue;
        }
        let key: String = k.extract()?;
        match key.trim() {
            "font_size" => ov.font_size = Some(v.extract::<f64>()?),
            "title_size" => ov.title_size = Some(v.extract::<f64>()?),
            "label_size" => ov.label_size = Some(v.extract::<f64>()?),
            "tick_label_size" => ov.tick_label_size = Some(v.extract::<f64>()?),
            "axes_linewidth" => ov.axes_linewidth = Some(v.extract::<f64>()?),
            "axes_edgecolor" => {
                let s: String = v.extract()?;
                ov.axes_edgecolor = Some(parse_color_spec(&s, None)?);
            }
            "axes_facecolor" => {
                let s: String = v.extract()?;
                let low = s.trim().to_ascii_lowercase();
                ov.axes_facecolor = Some(if low == "none" || low == "transparent" {
                    Color::TRANSPARENT
                } else {
                    parse_color_spec(&s, None)?
                });
            }
            "figure_facecolor" => {
                let s: String = v.extract()?;
                let low = s.trim().to_ascii_lowercase();
                ov.figure_facecolor = Some(if low == "none" || low == "transparent" {
                    Color::TRANSPARENT
                } else {
                    parse_color_spec(&s, None)?
                });
            }
            "grid_color" => {
                let s: String = v.extract()?;
                ov.grid_color = Some(parse_color_spec(&s, None)?);
            }
            "grid_alpha" => ov.grid_alpha = Some(v.extract::<f32>()?),
            "grid_linewidth" => ov.grid_linewidth = Some(v.extract::<f64>()?),
            "grid_minor_alpha" => ov.grid_minor_alpha = Some(v.extract::<f32>()?),
            "grid_linestyle" => {
                let s: String = v.extract()?;
                ov.grid_linestyle = Some(parse_linestyle(&s)?);
            }
            "title_weight" => {
                let s: String = v.extract()?;
                ov.title_weight = Some(parse_font_weight(&s)?);
            }
            "title_color" => {
                let s: String = v.extract()?;
                ov.title_color = Some(parse_color_spec(&s, None)?);
            }
            "label_color" => {
                let s: String = v.extract()?;
                ov.label_color = Some(parse_color_spec(&s, None)?);
            }
            "label_pad" => ov.label_pad = Some(v.extract::<f64>()?),
            "suptitle_size" => ov.suptitle_size = Some(v.extract::<f64>()?),
            "suptitle_weight" => {
                let s: String = v.extract()?;
                ov.suptitle_weight = Some(parse_font_weight(&s)?);
            }
            "suptitle_pad" => ov.suptitle_pad = Some(v.extract::<f64>()?),
            "suptitle_color" => {
                let s: String = v.extract()?;
                ov.suptitle_color = Some(parse_color_spec(&s, None)?);
            }
            "abc_size" => ov.abc_size = Some(v.extract::<f64>()?),
            "abc_weight" => {
                let s: String = v.extract()?;
                ov.abc_weight = Some(parse_font_weight(&s)?);
            }
            "abc_color" => {
                let s: String = v.extract()?;
                ov.abc_color = Some(parse_color_spec(&s, None)?);
            }
            "line_width" => ov.line_width = Some(v.extract::<f64>()?),
            "tick_major_size" => ov.tick_major_size = Some(v.extract::<f64>()?),
            "tick_minor_size" => ov.tick_minor_size = Some(v.extract::<f64>()?),
            "tick_minor_visible" => ov.tick_minor_visible = Some(v.extract::<bool>()?),
            "tick_direction" => {
                let s: String = v.extract()?;
                ov.tick_direction = Some(parse_tick_direction(&s)?);
            }
            "legend_frameon" => ov.legend_frameon = Some(v.extract::<bool>()?),
            "legend_font_size" => ov.legend_font_size = Some(v.extract::<f64>()?),
            "colorbar_width_pt" => ov.colorbar_width_pt = Some(v.extract::<f64>()?),
            "colorbar_pad_em" => ov.colorbar_pad_em = Some(v.extract::<f64>()?),
            "font_family" => ov.font_family = Some(v.extract::<String>()?),
            "spines_top" => ov.spines_top = Some(v.extract::<bool>()?),
            "spines_right" => ov.spines_right = Some(v.extract::<bool>()?),
            "spines_bottom" => ov.spines_bottom = Some(v.extract::<bool>()?),
            "spines_left" => ov.spines_left = Some(v.extract::<bool>()?),
            "axes_grid" => ov.axes_grid = Some(v.extract::<bool>()?),
            "axes_grid_minor" => ov.axes_grid_minor = Some(v.extract::<bool>()?),
            "cycle" => {
                if let Ok(s) = v.extract::<String>() {
                    ov.cycle = Some(s);
                } else if let Ok(list) = v.extract::<Vec<String>>() {
                    let mut hexes = Vec::with_capacity(list.len());
                    for item in &list {
                        let col = parse_color_spec(item, None)?;
                        let r = (col.r.clamp(0.0, 1.0) * 255.0).round() as u8;
                        let g = (col.g.clamp(0.0, 1.0) * 255.0).round() as u8;
                        let b = (col.b.clamp(0.0, 1.0) * 255.0).round() as u8;
                        hexes.push(format!("#{r:02x}{g:02x}{b:02x}"));
                    }
                    ov.cycle = Some(hexes.join(","));
                } else {
                    return Err(PyValueError::new_err(
                        "theme override 'cycle' must be a cycle name or sequence of color strings",
                    ));
                }
            }
            "cmap_sequential" => ov.cmap_sequential = Some(v.extract::<String>()?),
            "cmap_diverging" => ov.cmap_diverging = Some(v.extract::<String>()?),
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown theme override key: {other}"
                )));
            }
        }
    }
    Ok(ov)
}

pub fn parse_hatch(s: &str) -> PyResult<HatchPattern> {
    HatchPattern::from_str_spec(s)
        .ok_or_else(|| PyValueError::new_err(format!("unknown hatch pattern: {s}")))
}

pub fn parse_guide_target(
    target_kind: &str,
    axes_id: Option<usize>,
    row_start: Option<usize>,
    row_end: Option<usize>,
    col_start: Option<usize>,
    col_end: Option<usize>,
) -> PyResult<GuideTarget> {
    match target_kind.trim().to_ascii_lowercase().as_str() {
        "axes" | "ax" => {
            let id = axes_id.ok_or_else(|| {
                PyValueError::new_err("axes_id is required when target_kind == 'axes'")
            })?;
            Ok(GuideTarget::Axes(id))
        }
        "figure" | "fig" => Ok(GuideTarget::Figure),
        "span" | "grid_span" | "gridspan" => Ok(GuideTarget::GridSpan {
            row_start: row_start.ok_or_else(|| {
                PyValueError::new_err("row_start is required when target_kind == 'span'")
            })?,
            row_end: row_end.ok_or_else(|| {
                PyValueError::new_err("row_end is required when target_kind == 'span'")
            })?,
            col_start: col_start.ok_or_else(|| {
                PyValueError::new_err("col_start is required when target_kind == 'span'")
            })?,
            col_end: col_end.ok_or_else(|| {
                PyValueError::new_err("col_end is required when target_kind == 'span'")
            })?,
        }),
        _ => Err(PyValueError::new_err(format!(
            "unknown guide target_kind: {target_kind}"
        ))),
    }
}

pub fn parse_spines(obj: &Bound<'_, PyAny>, current: SpineVisibility) -> PyResult<SpineVisibility> {
    if obj.is_instance_of::<PyBool>() {
        let b = obj.extract::<bool>()?;
        return Ok(SpineVisibility {
            left: b,
            right: b,
            top: b,
            bottom: b,
        });
    }
    if let Ok(s) = obj.extract::<String>() {
        let low = s.trim().to_ascii_lowercase();
        return match low.as_str() {
            "all" | "box" | "on" => Ok(SpineVisibility {
                left: true,
                right: true,
                top: true,
                bottom: true,
            }),
            "none" | "off" | "neither" => Ok(SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            }),
            "default" | "ultraplot" => Ok(SpineVisibility::default()),
            "left" | "l" => Ok(SpineVisibility {
                left: true,
                right: false,
                top: false,
                bottom: false,
            }),
            "right" | "r" => Ok(SpineVisibility {
                left: false,
                right: true,
                top: false,
                bottom: false,
            }),
            "top" | "t" => Ok(SpineVisibility {
                left: false,
                right: false,
                top: true,
                bottom: false,
            }),
            "bottom" | "b" => Ok(SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: true,
            }),
            _ => {
                // Support shorthand combinations like "lb", "bl", "tb", "lr", "lrtb"
                // and comma/whitespace-separated names like "bottom, left".
                let mut vis = SpineVisibility {
                    left: false,
                    right: false,
                    top: false,
                    bottom: false,
                };
                if !low.is_empty() && low.chars().all(|c| matches!(c, 'l' | 'r' | 't' | 'b')) {
                    for c in low.chars() {
                        match c {
                            'l' => vis.left = true,
                            'r' => vis.right = true,
                            't' => vis.top = true,
                            'b' => vis.bottom = true,
                            _ => {}
                        }
                    }
                    return Ok(vis);
                }
                let tokens: Vec<&str> = low
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|t| !t.is_empty())
                    .collect();
                if !tokens.is_empty() {
                    let mut ok = true;
                    for tok in tokens {
                        match tok {
                            "left" | "l" => vis.left = true,
                            "right" | "r" => vis.right = true,
                            "top" | "t" => vis.top = true,
                            "bottom" | "b" => vis.bottom = true,
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        return Ok(vis);
                    }
                }
                Err(PyValueError::new_err(format!("unknown spines spec: {s}")))
            }
        };
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut vis = current;
        for (k, v) in dict.iter() {
            let key: String = k.extract()?;
            let val: bool = v.extract()?;
            match key.trim().to_ascii_lowercase().as_str() {
                "left" | "l" => vis.left = val,
                "right" | "r" => vis.right = val,
                "top" | "t" => vis.top = val,
                "bottom" | "b" => vis.bottom = val,
                _ => {
                    return Err(PyValueError::new_err(format!("unknown spine name: {key}")));
                }
            }
        }
        return Ok(vis);
    }
    if let Ok(bools) = obj.extract::<[bool; 4]>() {
        return Ok(SpineVisibility {
            left: bools[0],
            right: bools[1],
            top: bools[2],
            bottom: bools[3],
        });
    }
    if let Ok(seq) = obj.cast::<PySequence>() {
        let len = seq.len()?;
        let mut vis = SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        };
        for i in 0..len {
            let name: String = seq.get_item(i)?.extract()?;
            match name.trim().to_ascii_lowercase().as_str() {
                "left" | "l" => vis.left = true,
                "right" | "r" => vis.right = true,
                "top" | "t" => vis.top = true,
                "bottom" | "b" => vis.bottom = true,
                _ => {
                    return Err(PyValueError::new_err(format!("unknown spine name: {name}")));
                }
            }
        }
        return Ok(vis);
    }
    Err(PyValueError::new_err(
        "spines must be a dict, 4-tuple of bools, sequence of spine names, bool, or str",
    ))
}

pub fn parse_aspect(obj: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if obj.is_none() {
        return Ok(None);
    }
    if let Ok(val) = obj.extract::<f64>() {
        if !val.is_finite() || val <= 0.0 {
            return Err(PyValueError::new_err(
                "aspect ratio must be positive and finite",
            ));
        }
        return Ok(Some(val));
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "equal" => Ok(Some(1.0)),
            "auto" | "none" => Ok(None),
            _ => Err(PyValueError::new_err(format!("unknown aspect spec: {s}"))),
        };
    }
    Err(PyValueError::new_err(
        "aspect must be a positive float, 'equal', 'auto', or None",
    ))
}

pub fn parse_cycle(obj: &Bound<'_, PyAny>) -> PyResult<ColorCycle> {
    if let Ok(name) = obj.extract::<String>() {
        return ColorCycle::by_name(&name).map_err(|e| PyValueError::new_err(e.to_string()));
    }
    if let Ok(color_strs) = obj.extract::<Vec<String>>() {
        let mut colors = Vec::with_capacity(color_strs.len());
        for s in &color_strs {
            colors.push(parse_color(s).map_err(|e| PyValueError::new_err(e.to_string()))?);
        }
        if colors.is_empty() {
            return Err(PyValueError::new_err("color cycle cannot be empty"));
        }
        return Ok(ColorCycle::new("custom", colors));
    }
    Err(PyValueError::new_err(
        "cycle must be a named cycle string or list of color strings",
    ))
}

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

#[derive(Debug, Clone, Copy, Default)]
pub struct GeoProjectionExtra {
    pub pole_lon: Option<f64>,
    pub pole_lat: Option<f64>,
    pub central_rotated_lon: Option<f64>,
    pub zone: Option<u8>,
    pub southern: Option<bool>,
    pub std_parallel: Option<f64>,
    pub azimuth_deg: Option<f64>,
    pub lon1: Option<f64>,
    pub lat1: Option<f64>,
    pub lon2: Option<f64>,
    pub lat2: Option<f64>,
}

pub fn parse_geo_projection(
    name: &str,
    center_lon: Option<f64>,
    center_lat: Option<f64>,
    std_parallels: Option<(f64, f64)>,
    satellite_height: Option<f64>,
) -> PyResult<GeoProjection> {
    parse_geo_projection_with_extra(
        name,
        center_lon,
        center_lat,
        std_parallels,
        satellite_height,
        GeoProjectionExtra::default(),
    )
}

pub fn parse_geo_projection_with_extra(
    name: &str,
    center_lon: Option<f64>,
    center_lat: Option<f64>,
    std_parallels: Option<(f64, f64)>,
    satellite_height: Option<f64>,
    extra: GeoProjectionExtra,
) -> PyResult<GeoProjection> {
    if let Some(clon) = center_lon
        && !clon.is_finite()
    {
        return Err(PyValueError::new_err("center_lon must be finite"));
    }
    if let Some(clat) = center_lat
        && !clat.is_finite()
    {
        return Err(PyValueError::new_err("center_lat must be finite"));
    }
    if let Some((p1, p2)) = std_parallels
        && (!p1.is_finite() || !p2.is_finite())
    {
        return Err(PyValueError::new_err("std_parallels must be finite"));
    }
    if let Some(h) = satellite_height
        && (!h.is_finite() || h <= 0.0)
    {
        return Err(PyValueError::new_err(
            "satellite_height must be positive and finite",
        ));
    }
    if let Some(plon) = extra.pole_lon
        && !plon.is_finite()
    {
        return Err(PyValueError::new_err("pole_lon must be finite"));
    }
    if let Some(plat) = extra.pole_lat
        && (!plat.is_finite() || !(-90.0..=90.0).contains(&plat))
    {
        return Err(PyValueError::new_err(
            "pole_lat must be finite in [-90, 90]",
        ));
    }
    if let Some(crlon) = extra.central_rotated_lon
        && !crlon.is_finite()
    {
        return Err(PyValueError::new_err("central_rotated_lon must be finite"));
    }
    if let Some(zone) = extra.zone
        && !(1..=60).contains(&zone)
    {
        return Err(PyValueError::new_err("UTM zone must be in 1..=60"));
    }
    if let Some(sp) = extra.std_parallel
        && (!sp.is_finite() || !(-90.0..=90.0).contains(&sp))
    {
        return Err(PyValueError::new_err(
            "std_parallel must be finite in [-90, 90]",
        ));
    }
    if let Some(az) = extra.azimuth_deg
        && !az.is_finite()
    {
        return Err(PyValueError::new_err("azimuth_deg must be finite"));
    }
    if let Some(v) = extra.lon1
        && !v.is_finite()
    {
        return Err(PyValueError::new_err("lon1 must be finite"));
    }
    if let Some(v) = extra.lon2
        && !v.is_finite()
    {
        return Err(PyValueError::new_err("lon2 must be finite"));
    }
    if let Some(v) = extra.lat1
        && (!v.is_finite() || !(-90.0..=90.0).contains(&v))
    {
        return Err(PyValueError::new_err("lat1 must be finite in [-90, 90]"));
    }
    if let Some(v) = extra.lat2
        && (!v.is_finite() || !(-90.0..=90.0).contains(&v))
    {
        return Err(PyValueError::new_err("lat2 must be finite in [-90, 90]"));
    }

    let mut proj = GeoProjection::from_name(name, center_lon, center_lat)
        .ok_or_else(|| PyValueError::new_err(format!("unknown geo projection: {name}")))?;

    match &mut proj {
        GeoProjection::LambertConformal {
            std_parallels: sp, ..
        }
        | GeoProjection::AlbersEqualArea {
            std_parallels: sp, ..
        }
        | GeoProjection::EquidistantConic {
            std_parallels: sp, ..
        } => {
            if let Some(p) = std_parallels {
                *sp = p;
            }
        }
        GeoProjection::Geostationary {
            satellite_height: sh,
            ..
        }
        | GeoProjection::NearsidePerspective {
            satellite_height: sh,
            ..
        } => {
            if let Some(h) = satellite_height {
                *sh = h;
            }
        }
        GeoProjection::RotatedPole {
            pole_lon,
            pole_lat,
            central_rotated_lon,
        } => {
            if let Some(v) = extra.pole_lon {
                *pole_lon = v;
            }
            if let Some(v) = extra.pole_lat {
                *pole_lat = v;
            }
            if let Some(v) = extra.central_rotated_lon {
                *central_rotated_lon = v;
            }
        }
        GeoProjection::UTM { zone, southern } => {
            if let Some(v) = extra.zone {
                *zone = v;
            }
            if let Some(v) = extra.southern {
                *southern = v;
            }
        }
        GeoProjection::CylindricalEqualArea { std_parallel, .. } => {
            if let Some(v) = extra.std_parallel {
                if v <= -90.0 || v >= 90.0 {
                    return Err(PyValueError::new_err(
                        "std_parallel for cylindrical_equal_area must be in (-90, 90)",
                    ));
                }
                *std_parallel = v;
            }
        }
        GeoProjection::ObliqueMercator { azimuth_deg, .. } => {
            if let Some(v) = extra.azimuth_deg {
                *azimuth_deg = v;
            }
        }
        GeoProjection::Bonne { std_parallel, .. } => {
            if let Some(v) = extra.std_parallel {
                *std_parallel = v;
            }
        }
        GeoProjection::TwoPointEquidistant {
            lon1,
            lat1,
            lon2,
            lat2,
        } => {
            if let Some(v) = extra.lon1 {
                *lon1 = v;
            }
            if let Some(v) = extra.lat1 {
                *lat1 = v;
            }
            if let Some(v) = extra.lon2 {
                *lon2 = v;
            }
            if let Some(v) = extra.lat2 {
                *lat2 = v;
            }
        }
        _ => {}
    }

    Ok(proj)
}

fn parse_locator_spec_inner(obj: &Bound<'_, PyAny>, allow_method: bool) -> PyResult<LocatorSpec> {
    if allow_method
        && !obj.is_instance_of::<PyDict>()
        && !obj.is_instance_of::<PyString>()
        && obj.hasattr("to_plotato_spec")?
    {
        let spec_obj = obj.call_method0("to_plotato_spec")?;
        return parse_locator_spec_inner(&spec_obj, false);
    }

    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(LocatorSpec::Auto),
            "null" | "none" => Ok(LocatorSpec::Null),
            "log" => Ok(LocatorSpec::Log { base: 10.0 }),
            "datetime" | "date" => Ok(LocatorSpec::DateTime {
                interval: None,
                count: None,
            }),
            _ => Err(PyValueError::new_err(format!(
                "unknown locator spec string: {s}"
            ))),
        };
    }

    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind: String = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("locator dict must contain 'kind'"))?
            .extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(LocatorSpec::Auto),
            "null" | "none" => Ok(LocatorSpec::Null),
            "maxn" | "max_n" => {
                let nbins = match dict
                    .get_item("nbins")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten()
                {
                    Some(n) => n,
                    None => dict
                        .get_item("n")?
                        .map(|v| v.extract::<Option<usize>>())
                        .transpose()?
                        .flatten()
                        .unwrap_or(6),
                };
                if nbins == 0 {
                    return Err(PyValueError::new_err("maxn locator nbins must be >= 1"));
                }
                Ok(LocatorSpec::MaxN { nbins })
            }
            "multiple" => {
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                if !base.is_finite() || base <= 0.0 {
                    return Err(PyValueError::new_err(
                        "multiple locator base must be positive and finite",
                    ));
                }
                let offset = dict
                    .get_item("offset")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(0.0);
                if !offset.is_finite() {
                    return Err(PyValueError::new_err(
                        "multiple locator offset must be finite",
                    ));
                }
                Ok(LocatorSpec::Multiple { base, offset })
            }
            "linear" => {
                let numticks = match dict
                    .get_item("numticks")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten()
                {
                    Some(n) => n,
                    None => dict
                        .get_item("n")?
                        .map(|v| v.extract::<Option<usize>>())
                        .transpose()?
                        .flatten()
                        .unwrap_or(6),
                };
                if numticks == 0 {
                    return Err(PyValueError::new_err(
                        "linear locator numticks must be >= 1",
                    ));
                }
                Ok(LocatorSpec::Linear { numticks })
            }
            "fixed" => {
                let vals_obj = match dict.get_item("values")? {
                    Some(v) if !v.is_none() => v,
                    _ => match dict.get_item("locs")? {
                        Some(v) if !v.is_none() => v,
                        _ => dict
                            .get_item("ticks")?
                            .filter(|v| !v.is_none())
                            .ok_or_else(|| {
                                PyValueError::new_err(
                                    "fixed locator dict must contain 'values', 'locs', or 'ticks'",
                                )
                            })?,
                    },
                };
                let values = extract_1d_f64(&vals_obj)?;
                Ok(LocatorSpec::Fixed(values))
            }
            "discrete" => {
                let vals_obj = match dict.get_item("values")? {
                    Some(v) if !v.is_none() => v,
                    _ => match dict.get_item("locs")? {
                        Some(v) if !v.is_none() => v,
                        _ => dict
                            .get_item("ticks")?
                            .filter(|v| !v.is_none())
                            .ok_or_else(|| {
                                PyValueError::new_err(
                                    "discrete locator dict must contain 'values', 'locs', or 'ticks'",
                                )
                            })?,
                    },
                };
                let values = extract_1d_f64(&vals_obj)?;
                let nbins = dict
                    .get_item("nbins")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten();
                if let Some(n) = nbins
                    && n == 0
                {
                    return Err(PyValueError::new_err("discrete locator nbins must be >= 1"));
                }
                Ok(LocatorSpec::Discrete { values, nbins })
            }
            "log" => {
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(10.0);
                if !base.is_finite() || base <= 0.0 || (base - 1.0).abs() < 1e-12 {
                    return Err(PyValueError::new_err(
                        "log locator base must be finite, > 0, and != 1",
                    ));
                }
                Ok(LocatorSpec::Log { base })
            }
            "datetime" | "date" => {
                let interval = dict
                    .get_item("interval")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                let count = dict
                    .get_item("count")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten();
                if let Some(n) = count
                    && n == 0
                {
                    return Err(PyValueError::new_err("datetime locator count must be >= 1"));
                }
                Ok(LocatorSpec::DateTime { interval, count })
            }
            other => Err(PyValueError::new_err(format!(
                "unknown locator kind: {other}"
            ))),
        };
    }

    Err(PyValueError::new_err(
        "locator must be a string ('auto', 'null', 'none', 'log', 'datetime'), dict, or object with .to_plotato_spec()",
    ))
}

pub fn parse_locator_spec(obj: &Bound<'_, PyAny>) -> PyResult<LocatorSpec> {
    parse_locator_spec_inner(obj, true)
}

fn parse_formatter_spec_inner(
    obj: &Bound<'_, PyAny>,
    allow_method: bool,
) -> PyResult<FormatterSpec> {
    if allow_method
        && !obj.is_instance_of::<PyDict>()
        && !obj.is_instance_of::<PyString>()
        && obj.hasattr("to_plotato_spec")?
    {
        let spec_obj = obj.call_method0("to_plotato_spec")?;
        return parse_formatter_spec_inner(&spec_obj, false);
    }

    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(FormatterSpec::Auto {
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new(),
            }),
            "null" | "none" => Ok(FormatterSpec::Null),
            "simple" => Ok(FormatterSpec::Simple {
                precision: None,
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new(),
            }),
            "sci" | "scientific" => Ok(FormatterSpec::Sci { precision: 1 }),
            "sigfig" => Ok(FormatterSpec::SigFig {
                sigfig: 3,
                base: 1.0,
                zerotrim: true,
            }),
            "percent" | "pct" => Ok(FormatterSpec::Percent {
                xmax: 100.0,
                decimals: None,
                symbol: "%".to_string(),
            }),
            "deg" | "degree" => Ok(FormatterSpec::Degree {
                dms: false,
                is_lon: None,
            }),
            "lon" | "deglon" => Ok(FormatterSpec::Degree {
                dms: false,
                is_lon: Some(true),
            }),
            "lat" | "deglat" => Ok(FormatterSpec::Degree {
                dms: false,
                is_lon: Some(false),
            }),
            "dms" => Ok(FormatterSpec::Degree {
                dms: true,
                is_lon: None,
            }),
            "dmslon" => Ok(FormatterSpec::Degree {
                dms: true,
                is_lon: Some(true),
            }),
            "dmslat" => Ok(FormatterSpec::Degree {
                dms: true,
                is_lon: Some(false),
            }),
            "datetime" | "date" => Ok(FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: 0,
            }),
            _ => Err(PyValueError::new_err(format!(
                "unknown formatter spec string: {s}"
            ))),
        };
    }

    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind: String = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("formatter dict must contain 'kind'"))?
            .extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
            "auto" => {
                let zerotrim = dict
                    .get_item("zerotrim")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                let prefix = dict
                    .get_item("prefix")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_default();
                let suffix = dict
                    .get_item("suffix")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_default();
                Ok(FormatterSpec::Auto {
                    zerotrim,
                    prefix,
                    suffix,
                })
            }
            "null" | "none" => Ok(FormatterSpec::Null),
            "simple" => {
                let precision = dict
                    .get_item("precision")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten();
                let zerotrim = dict
                    .get_item("zerotrim")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                let prefix = dict
                    .get_item("prefix")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_default();
                let suffix = dict
                    .get_item("suffix")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_default();
                Ok(FormatterSpec::Simple {
                    precision,
                    zerotrim,
                    prefix,
                    suffix,
                })
            }
            "sci" | "scientific" => {
                let precision = dict
                    .get_item("precision")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1);
                Ok(FormatterSpec::Sci { precision })
            }
            "sigfig" => {
                let sigfig = dict
                    .get_item("sigfig")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(3);
                if sigfig == 0 {
                    return Err(PyValueError::new_err(
                        "sigfig formatter sigfig must be >= 1",
                    ));
                }
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                if !base.is_finite() || base <= 0.0 {
                    return Err(PyValueError::new_err(
                        "sigfig formatter base must be positive and finite",
                    ));
                }
                let zerotrim = dict
                    .get_item("zerotrim")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                Ok(FormatterSpec::SigFig {
                    sigfig,
                    base,
                    zerotrim,
                })
            }
            "percent" | "pct" => {
                let xmax = dict
                    .get_item("xmax")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(100.0);
                if !xmax.is_finite() || xmax == 0.0 {
                    return Err(PyValueError::new_err(
                        "percent formatter xmax must be finite and non-zero",
                    ));
                }
                let decimals = dict
                    .get_item("decimals")?
                    .map(|v| v.extract::<Option<usize>>())
                    .transpose()?
                    .flatten();
                let symbol = dict
                    .get_item("symbol")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_else(|| "%".to_string());
                Ok(FormatterSpec::Percent {
                    xmax,
                    decimals,
                    symbol,
                })
            }
            "frac" => {
                let symbol = dict
                    .get_item("symbol")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or_default();
                let number = dict
                    .get_item("number")?
                    .map(|v| v.extract::<Option<f64>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(1.0);
                if !number.is_finite() || number == 0.0 {
                    return Err(PyValueError::new_err(
                        "frac formatter number must be finite and non-zero",
                    ));
                }
                Ok(FormatterSpec::Frac { symbol, number })
            }
            "deg" | "degree" => {
                let dms = dict
                    .get_item("dms")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(false);
                let is_lon = dict
                    .get_item("is_lon")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten();
                Ok(FormatterSpec::Degree { dms, is_lon })
            }
            "lon" | "deglon" => {
                let dms = dict
                    .get_item("dms")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(false);
                let is_lon = dict
                    .get_item("is_lon")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .or(Some(true));
                Ok(FormatterSpec::Degree { dms, is_lon })
            }
            "lat" | "deglat" => {
                let dms = dict
                    .get_item("dms")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(false);
                let is_lon = dict
                    .get_item("is_lon")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .or(Some(false));
                Ok(FormatterSpec::Degree { dms, is_lon })
            }
            "dms" => {
                let dms = dict
                    .get_item("dms")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                let is_lon = dict
                    .get_item("is_lon")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten();
                Ok(FormatterSpec::Degree { dms, is_lon })
            }
            "dmslon" => {
                let dms = dict
                    .get_item("dms")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                let is_lon = dict
                    .get_item("is_lon")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .or(Some(true));
                Ok(FormatterSpec::Degree { dms, is_lon })
            }
            "dmslat" => {
                let dms = dict
                    .get_item("dms")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(true);
                let is_lon = dict
                    .get_item("is_lon")?
                    .map(|v| v.extract::<Option<bool>>())
                    .transpose()?
                    .flatten()
                    .or(Some(false));
                Ok(FormatterSpec::Degree { dms, is_lon })
            }
            "fixed" => {
                let labels_obj = match dict.get_item("labels")? {
                    Some(v) if !v.is_none() => v,
                    _ => dict
                        .get_item("values")?
                        .filter(|v| !v.is_none())
                        .ok_or_else(|| {
                            PyValueError::new_err(
                                "fixed formatter dict must contain 'labels' or 'values'",
                            )
                        })?,
                };
                let labels: Vec<String> = labels_obj.extract()?;
                Ok(FormatterSpec::Fixed(labels))
            }
            "datetime" | "date" => {
                let format = match dict
                    .get_item("format")?
                    .map(|v| v.extract::<Option<String>>())
                    .transpose()?
                    .flatten()
                {
                    Some(s) => Some(s),
                    None => dict
                        .get_item("fmt")?
                        .map(|v| v.extract::<Option<String>>())
                        .transpose()?
                        .flatten(),
                }
                .filter(|s| !s.is_empty());
                let tz_offset_secs = dict
                    .get_item("tz_offset_secs")?
                    .map(|v| v.extract::<Option<i32>>())
                    .transpose()?
                    .flatten()
                    .unwrap_or(0);
                Ok(FormatterSpec::DateTime {
                    format,
                    tz_offset_secs,
                })
            }
            other => Err(PyValueError::new_err(format!(
                "unknown formatter kind: {other}"
            ))),
        };
    }

    Err(PyValueError::new_err(
        "formatter must be a string ('auto', 'null', 'none', 'simple', 'sci', 'sigfig', 'percent', 'deg', 'lon', 'lat', 'dms', 'dmslon', 'dmslat', 'datetime'), dict, or object with .to_plotato_spec()",
    ))
}

pub fn parse_formatter_spec(obj: &Bound<'_, PyAny>) -> PyResult<FormatterSpec> {
    parse_formatter_spec_inner(obj, true)
}

pub fn parse_backend_kind(name: &str) -> PyResult<BackendKind> {
    match name.trim().to_ascii_lowercase().as_str() {
        "gpu-fast" | "gpu_fast" => Ok(BackendKind::WgpuFast),
        other => BackendKind::from_str_spec(other)
            .ok_or_else(|| PyValueError::new_err(format!("unknown backend: {name}"))),
    }
}

pub fn parse_font_weight(s: &str) -> PyResult<FontWeight> {
    match s.trim().to_ascii_lowercase().as_str() {
        "normal" | "regular" | "400" => Ok(FontWeight::Normal),
        "medium" | "500" => Ok(FontWeight::Medium),
        "bold" | "semibold" | "demibold" | "heavy" | "black" | "600" | "700" | "800" | "900" => {
            Ok(FontWeight::Bold)
        }
        other => Err(PyValueError::new_err(format!(
            "unknown font weight: {other} (expected 'normal', 'medium', or 'bold')"
        ))),
    }
}

fn parse_single_legend_entry(
    dict: &Bound<'_, PyDict>,
    idx: usize,
    require_label: bool,
    cycle: &ColorCycle,
    default_linewidth: f64,
    depth: usize,
) -> PyResult<LegendEntry> {
    if depth > MAX_DEPTH {
        return Err(PyValueError::new_err(format!(
            "legend entry nesting exceeds maximum depth of {MAX_DEPTH}"
        )));
    }
    let label: String = match dict.get_item("label")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ if !require_label => String::new(),
        _ => {
            return Err(PyValueError::new_err(
                "legend entry dict must contain 'label'",
            ));
        }
    };

    let mut color = match dict.get_item("color")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            parse_color_spec(&s, Some(cycle))?
        }
        _ => cycle.color_at(idx),
    };

    if let Some(alpha_obj) = dict.get_item("alpha")?
        && !alpha_obj.is_none()
    {
        let alpha: f32 = alpha_obj.extract()?;
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(PyValueError::new_err(format!(
                "legend entry alpha must be in [0.0, 1.0], got {alpha}"
            )));
        }
        if alpha < 1.0 {
            color = color.with_alpha(alpha);
        }
    }

    let swatches_obj = dict.get_item("swatches")?.filter(|v| !v.is_none());
    let kind_str: String = dict
        .get_item("kind")?
        .map(|v| v.extract::<Option<String>>())
        .transpose()?
        .flatten()
        .unwrap_or_else(|| {
            if swatches_obj.is_some() {
                "tuple".to_string()
            } else {
                "line".to_string()
            }
        });

    let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
        "tuple" => {
            let sw = swatches_obj.ok_or_else(|| {
                PyValueError::new_err("legend entry with kind='tuple' must contain 'swatches' list")
            })?;
            if sw.is_instance_of::<PyString>() || sw.is_instance_of::<PyBytes>() {
                return Err(PyValueError::new_err(
                    "legend entry 'swatches' must be a sequence of swatch dicts",
                ));
            }
            let sw_iter = sw.try_iter().map_err(|_| {
                PyValueError::new_err("legend entry 'swatches' must be an iterable of swatch dicts")
            })?;
            let mut sub_entries = Vec::new();
            for (sub_idx, sub_res) in sw_iter.enumerate() {
                let sub_item = sub_res?;
                let sub_dict = sub_item
                    .cast::<PyDict>()
                    .map_err(|_| PyValueError::new_err("each item in 'swatches' must be a dict"))?;
                sub_entries.push(parse_single_legend_entry(
                    sub_dict,
                    sub_idx,
                    false,
                    cycle,
                    default_linewidth,
                    depth + 1,
                )?);
            }
            LegendSwatchKind::Tuple(sub_entries)
        }
        "line" => {
            let linewidth = dict
                .get_item("linewidth")?
                .map(|v| v.extract::<Option<f64>>())
                .transpose()?
                .flatten()
                .unwrap_or(default_linewidth);
            if !linewidth.is_finite() || linewidth < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "legend entry linewidth must be finite and >= 0, got {linewidth}"
                )));
            }
            let linestyle = dict
                .get_item("linestyle")?
                .map(|v| v.extract::<Option<String>>())
                .transpose()?
                .flatten()
                .as_deref()
                .map(parse_linestyle)
                .transpose()?
                .unwrap_or(LineStyle::Solid);
            let marker = dict
                .get_item("marker")?
                .map(|v| v.extract::<Option<String>>())
                .transpose()?
                .flatten()
                .as_deref()
                .map(parse_marker)
                .transpose()?
                .unwrap_or(MarkerShape::None);
            LegendSwatchKind::Line {
                linewidth,
                linestyle,
                marker,
            }
        }
        "marker" | "scatter" => {
            let marker = dict
                .get_item("marker")?
                .map(|v| v.extract::<Option<String>>())
                .transpose()?
                .flatten()
                .as_deref()
                .map(parse_marker)
                .transpose()?
                .unwrap_or(MarkerShape::Circle);
            LegendSwatchKind::Marker { marker }
        }
        "patch" | "bar" => LegendSwatchKind::Patch,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown legend entry kind: {kind_str}"
            )));
        }
    };

    let markersize = match dict.get_item("markersize")? {
        Some(v) if !v.is_none() => {
            let ms: f64 = v.extract()?;
            if !ms.is_finite() || ms < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "legend entry markersize must be finite and >= 0, got {ms}"
                )));
            }
            Some(ms)
        }
        _ => None,
    };
    let edgecolor = match dict.get_item("edgecolor")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            let low = s.trim().to_ascii_lowercase();
            if low == "none" || low == "transparent" {
                Some(Color::TRANSPARENT)
            } else {
                Some(parse_color_spec(&s, Some(cycle))?)
            }
        }
        _ => None,
    };
    let markerfacecolor = match dict.get_item("markerfacecolor")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            let low = s.trim().to_ascii_lowercase();
            if low == "none" || low == "transparent" {
                Some(Color::TRANSPARENT)
            } else {
                Some(parse_color_spec(&s, Some(cycle))?)
            }
        }
        _ => None,
    };
    let markeredgewidth = match dict.get_item("markeredgewidth")? {
        Some(v) if !v.is_none() => {
            let w: f64 = v.extract()?;
            if !w.is_finite() || w < 0.0 {
                return Err(PyValueError::new_err(format!(
                    "legend entry markeredgewidth must be finite and >= 0, got {w}"
                )));
            }
            Some(w)
        }
        _ => None,
    };
    let hatch = match dict.get_item("hatch")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            let h = parse_hatch(&s)?;
            if h.is_none() { None } else { Some(h) }
        }
        _ => None,
    };

    let text_color = match dict.get_item("text_color")? {
        Some(v) if !v.is_none() => {
            let s: String = v.extract()?;
            Some(parse_color_spec(&s, Some(cycle))?)
        }
        _ => None,
    };

    let source = match dict.get_item("source")? {
        Some(v) if !v.is_none() => Some(v.extract::<String>()?),
        _ => None,
    };

    Ok(LegendEntry {
        label,
        color,
        kind,
        markersize,
        edgecolor,
        markerfacecolor,
        markeredgewidth,
        hatch,
        text_color,
        entry_id: None,
        source,
    })
}

pub fn parse_legend_entries(
    obj: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
    default_linewidth: f64,
) -> PyResult<Vec<LegendEntry>> {
    if obj.is_instance_of::<PyString>() || obj.is_instance_of::<PyBytes>() {
        return Err(PyValueError::new_err(
            "legend entries must be a sequence of entry dicts",
        ));
    }
    let iter = obj
        .try_iter()
        .map_err(|_| PyValueError::new_err("legend entries must be an iterable of entry dicts"))?;
    let mut out = Vec::new();
    for (idx, item_res) in iter.enumerate() {
        let item = item_res?;
        let dict = item
            .cast::<PyDict>()
            .map_err(|_| PyValueError::new_err("each legend entry must be a dict"))?;
        out.push(parse_single_legend_entry(
            dict,
            idx,
            true,
            cycle,
            default_linewidth,
            0,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_datetime_locator_and_formatter_specs() {
        Python::initialize();
        Python::attach(|py| {
            // String forms
            let loc_s = parse_locator_spec(PyString::new(py, "datetime").as_any()).unwrap();
            assert_eq!(
                loc_s,
                LocatorSpec::DateTime {
                    interval: None,
                    count: None
                }
            );
            let loc_d = parse_locator_spec(PyString::new(py, "date").as_any()).unwrap();
            assert_eq!(
                loc_d,
                LocatorSpec::DateTime {
                    interval: None,
                    count: None
                }
            );

            // Dict form matching DateLocator.to_plotato_spec()
            let d_loc = PyDict::new(py);
            d_loc.set_item("kind", "datetime").unwrap();
            d_loc.set_item("interval", "month").unwrap();
            d_loc.set_item("count", 6usize).unwrap();
            let parsed_loc = parse_locator_spec(d_loc.as_any()).unwrap();
            assert_eq!(
                parsed_loc,
                LocatorSpec::DateTime {
                    interval: Some("month".to_string()),
                    count: Some(6),
                }
            );

            // Invalid count = 0 rejected
            let bad_loc = PyDict::new(py);
            bad_loc.set_item("kind", "datetime").unwrap();
            bad_loc.set_item("count", 0usize).unwrap();
            assert!(parse_locator_spec(bad_loc.as_any()).is_err());

            // Formatter string forms
            let fmt_s = parse_formatter_spec(PyString::new(py, "datetime").as_any()).unwrap();
            assert_eq!(
                fmt_s,
                FormatterSpec::DateTime {
                    format: None,
                    tz_offset_secs: 0,
                }
            );
            let fmt_d = parse_formatter_spec(PyString::new(py, "date").as_any()).unwrap();
            assert_eq!(
                fmt_d,
                FormatterSpec::DateTime {
                    format: None,
                    tz_offset_secs: 0,
                }
            );

            // Dict form matching DateFormatter.to_plotato_spec()
            let d_fmt = PyDict::new(py);
            d_fmt.set_item("kind", "datetime").unwrap();
            d_fmt.set_item("format", "%b %Y").unwrap();
            d_fmt.set_item("tz_offset_secs", 3600i32).unwrap();
            let parsed_fmt = parse_formatter_spec(d_fmt.as_any()).unwrap();
            assert_eq!(
                parsed_fmt,
                FormatterSpec::DateTime {
                    format: Some("%b %Y".to_string()),
                    tz_offset_secs: 3600,
                }
            );

            // Dict form matching ConciseDateFormatter.to_plotato_spec() (format=None)
            let d_concise = PyDict::new(py);
            d_concise.set_item("kind", "datetime").unwrap();
            d_concise.set_item("format", py.None()).unwrap();
            d_concise.set_item("tz_offset_secs", -18000i32).unwrap();
            let parsed_concise = parse_formatter_spec(d_concise.as_any()).unwrap();
            assert_eq!(
                parsed_concise,
                FormatterSpec::DateTime {
                    format: None,
                    tz_offset_secs: -18000,
                }
            );
        });
    }
}
