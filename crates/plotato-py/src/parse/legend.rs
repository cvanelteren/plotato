//! Legend entry and nested legend-entry list parsers.

use super::MAX_DEPTH;
use super::enums::{parse_color_spec, parse_linestyle, parse_marker};
use super::theme::parse_hatch;
use plotato_core::{LegendEntry, LegendSwatchKind};
use plotato_style::{Color, ColorCycle, LineStyle, MarkerShape};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};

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
