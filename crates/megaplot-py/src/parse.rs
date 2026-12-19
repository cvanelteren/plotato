//! Parsing helpers converting Python primitives/strings into `megaplot-style` and `megaplot-core` types.

use crate::numpy_extract::extract_1d_f64;
use megaplot_core::{
    AbcLocation, BackendKind, ColorNorm, GeoProjection, GuideTarget, Interpolation,
    LegendLocation, ScaleKind, ShareMode, Side, StepMode,
};
use megaplot_style::{
    Color, ColorCycle, LineStyle, MarkerShape, SpineVisibility, TextAlign, parse_color,
    parse_color_with_cycle,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PySequence, PyTuple};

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

pub fn parse_scale_kind(obj: &Bound<'_, PyAny>) -> PyResult<ScaleKind> {
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ScaleKind::Linear),
            "log" => Ok(ScaleKind::Log { base: 10.0 }),
            "symlog" => Ok(ScaleKind::Symlog {
                linthresh: 1.0,
                base: 10.0,
            }),
            "datetime" | "date" => Ok(ScaleKind::DateTime),
            _ => Err(PyValueError::new_err(format!("unknown scale kind: {s}"))),
        };
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind: String = dict
            .get_item("kind")?
            .ok_or_else(|| PyValueError::new_err("scale dict must contain 'kind'"))?
            .extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ScaleKind::Linear),
            "log" => {
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(10.0);
                Ok(ScaleKind::Log { base })
            }
            "symlog" => {
                let linthresh = dict
                    .get_item("linthresh")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(1.0);
                let base = dict
                    .get_item("base")?
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(10.0);
                Ok(ScaleKind::Symlog { linthresh, base })
            }
            "categorical" => {
                let cats = dict
                    .get_item("categories")?
                    .map(|v| v.extract::<Vec<String>>())
                    .transpose()?
                    .unwrap_or_default();
                Ok(ScaleKind::Categorical(cats))
            }
            "datetime" | "date" => Ok(ScaleKind::DateTime),
            _ => Err(PyValueError::new_err(format!(
                "unknown scale kind: {kind}"
            ))),
        };
    }
    if let Ok(tup) = obj.cast::<PyTuple>()
        && tup.len() >= 1
    {
        let kind: String = tup.get_item(0)?.extract()?;
        return match kind.trim().to_ascii_lowercase().as_str() {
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
                Ok(ScaleKind::Symlog { linthresh, base })
            }
            "categorical" => {
                let cats = if tup.len() >= 2 {
                    tup.get_item(1)?.extract::<Vec<String>>()?
                } else {
                    Vec::new()
                };
                Ok(ScaleKind::Categorical(cats))
            }
            _ => Err(PyValueError::new_err(format!(
                "unknown scale tuple kind: {kind}"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "scale must be a string ('linear', 'log', 'symlog', 'datetime'), tuple, or dict",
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
        "" | "none" | "false" => Ok(StepMode::None),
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
        _ => Err(PyValueError::new_err(format!(
            "unknown interpolation: {s}"
        ))),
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
        "ur" | "upper right" | "upper_right" | "best" => Ok(LegendLocation::UpperRight),
        "ul" | "upper left" | "upper_left" => Ok(LegendLocation::UpperLeft),
        "ll" | "lower left" | "lower_left" => Ok(LegendLocation::LowerLeft),
        "lr" | "lower right" | "lower_right" => Ok(LegendLocation::LowerRight),
        "uc" | "upper center" | "upper_center" => Ok(LegendLocation::UpperCenter),
        "lc" | "lower center" | "lower_center" => Ok(LegendLocation::LowerCenter),
        "t" | "top" | "outer top" | "outer_top" => Ok(LegendLocation::OuterTop),
        "b" | "bottom" | "outer bottom" | "outer_bottom" => Ok(LegendLocation::OuterBottom),
        "l" | "left" | "outer left" | "outer_left" => Ok(LegendLocation::OuterLeft),
        "r" | "right" | "outer right" | "outer_right" => Ok(LegendLocation::OuterRight),
        _ => Err(PyValueError::new_err(format!(
            "unknown legend location: {s}"
        ))),
    }
}

pub fn parse_abc_location(s: &str) -> PyResult<AbcLocation> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ul" | "l" | "left" | "outer" | "upper left" | "upper_left" | "upper_left_outer" => {
            Ok(AbcLocation::UpperLeftOuter)
        }
        "ul_inner" | "inner" | "upper_left_inner" | "upper left inner" => {
            Ok(AbcLocation::UpperLeftInner)
        }
        "ur_inner" | "upper_right_inner" | "upper right inner" => {
            Ok(AbcLocation::UpperRightInner)
        }
        _ => Err(PyValueError::new_err(format!("unknown abc location: {s}"))),
    }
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

pub fn parse_spines(
    obj: &Bound<'_, PyAny>,
    current: SpineVisibility,
) -> PyResult<SpineVisibility> {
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
        return match s.trim().to_ascii_lowercase().as_str() {
            "all" | "box" | "on" => Ok(SpineVisibility {
                left: true,
                right: true,
                top: true,
                bottom: true,
            }),
            "none" | "off" => Ok(SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            }),
            "default" | "ultraplot" => Ok(SpineVisibility::default()),
            _ => Err(PyValueError::new_err(format!("unknown spines spec: {s}"))),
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
            return Err(PyValueError::new_err("aspect ratio must be positive and finite"));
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
        return ColorCycle::by_name(&name)
            .map_err(|e| PyValueError::new_err(e.to_string()));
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
    if obj.is_none() {
        return Ok(ColorNorm::Linear);
    }
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "linear" => Ok(ColorNorm::Linear),
            "log" => Ok(ColorNorm::Log),
            "twoslope" | "two_slope" | "two-slope" => Ok(ColorNorm::TwoSlope { vcenter: 0.0 }),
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
                    .map(|v| v.extract::<f64>())
                    .transpose()?
                    .unwrap_or(0.0);
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("twoslope vcenter must be finite"));
                }
                Ok(ColorNorm::TwoSlope { vcenter })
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
                    Ok(v) => v.extract::<f64>()?,
                    Err(_) => 0.0,
                };
                if !vcenter.is_finite() {
                    return Err(PyValueError::new_err("twoslope vcenter must be finite"));
                }
                Ok(ColorNorm::TwoSlope { vcenter })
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
            _ => Err(PyValueError::new_err(format!(
                "unknown color norm kind: {kind}"
            ))),
        };
    }
    Err(PyValueError::new_err(
        "color_norm must be 'linear', 'log', ('twoslope', vcenter), ('boundary', boundaries), dict, or Norm object",
    ))
}

pub fn parse_geo_projection(
    name: &str,
    center_lon: Option<f64>,
    center_lat: Option<f64>,
) -> PyResult<GeoProjection> {
    GeoProjection::from_name(name, center_lon, center_lat)
        .ok_or_else(|| PyValueError::new_err(format!("unknown geo projection: {name}")))
}

pub fn parse_backend_kind(name: &str) -> PyResult<BackendKind> {
    match name.trim().to_ascii_lowercase().as_str() {
        "gpu-fast" | "gpu_fast" => Ok(BackendKind::WgpuFast),
        other => BackendKind::from_str_spec(other)
            .ok_or_else(|| PyValueError::new_err(format!("unknown backend: {name}"))),
    }
}
