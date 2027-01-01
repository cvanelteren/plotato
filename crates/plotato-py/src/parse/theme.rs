//! Theme override, hatch, guide target, spine visibility, aspect, and color-cycle parsers.

use super::enums::{parse_color_spec, parse_linestyle, parse_tick_direction};
use super::formatter::parse_font_weight;
use plotato_core::{GuideTarget, ThemeOverride};
use plotato_style::{Color, ColorCycle, HatchPattern, SpineVisibility, parse_color};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PySequence};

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
            "legend_borderpad_em" => ov.legend_borderpad_em = Some(v.extract::<f64>()?),
            "legend_handlelength_em" => ov.legend_handlelength_em = Some(v.extract::<f64>()?),
            "legend_handletextpad_em" => ov.legend_handletextpad_em = Some(v.extract::<f64>()?),
            "legend_labelspacing_em" => ov.legend_labelspacing_em = Some(v.extract::<f64>()?),
            "legend_columnspacing_em" => ov.legend_columnspacing_em = Some(v.extract::<f64>()?),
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
