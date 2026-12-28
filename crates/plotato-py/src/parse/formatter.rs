//! Tick formatter, rendering backend, and font-weight parsers.

use plotato_core::{BackendKind, FormatterSpec};
use plotato_style::FontWeight;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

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
