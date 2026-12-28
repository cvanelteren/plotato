//! Geographic projection and tick locator parsers.

use crate::numpy_extract::extract_1d_f64;
use plotato_core::{GeoProjection, LocatorSpec};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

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
