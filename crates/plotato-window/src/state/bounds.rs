use plotato_core::{
    AxesProjection, FigureSpec, GeoProjection, ScaleKind, scale_forward, scale_inverse,
};
use plotato_geo::inverse_project_lonlat;

use super::{AxesViewSnapshot, ViewSnapshot};

pub(super) fn capture_spec_snapshot(spec: &FigureSpec) -> ViewSnapshot {
    let axes = spec
        .axes
        .iter()
        .map(|ax| {
            let camera = match &ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    Some(cam.clone())
                }
                _ => None,
            };
            AxesViewSnapshot {
                axes_id: ax.id,
                xlim: ax.config.xlim,
                ylim: ax.config.ylim,
                camera,
            }
        })
        .collect();
    ViewSnapshot { axes }
}

pub(super) fn transformed_domain_bounds(scale: &ScaleKind) -> Option<(Option<f64>, Option<f64>)> {
    match scale {
        ScaleKind::Logit => Some((
            Some(scale_forward(1e-6, scale)),
            Some(scale_forward(1.0 - 1e-6, scale)),
        )),
        ScaleKind::SineLat => Some((
            Some(scale_forward(-90.0, scale)),
            Some(scale_forward(90.0, scale)),
        )),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            Some((
                Some(scale_forward(-bound, scale)),
                Some(scale_forward(bound, scale)),
            ))
        }
        ScaleKind::Inverse => Some((None, Some(-1e-12))),
        ScaleKind::Exp { inverse: false, .. } => Some((Some(1e-12), None)),
        ScaleKind::Linear
        | ScaleKind::Log { .. }
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: true, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => None,
    }
}

pub(super) fn finalize_scaled_bounds(v0: f64, v1: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    if !v0.is_finite() || !v1.is_finite() {
        return None;
    }
    let (v0, v1) = match scale {
        ScaleKind::Logit => (v0.clamp(1e-6, 1.0 - 1e-6), v1.clamp(1e-6, 1.0 - 1e-6)),
        ScaleKind::SineLat => (v0.clamp(-90.0, 90.0), v1.clamp(-90.0, 90.0)),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (v0.clamp(-bound, bound), v1.clamp(-bound, bound))
        }
        ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. } => {
            if v0 <= 0.0 || v1 <= 0.0 {
                return None;
            }
            (v0, v1)
        }
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: false, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => (v0, v1),
    };
    if !v0.is_finite() || !v1.is_finite() || v1 <= v0 {
        None
    } else {
        Some((v0, v1))
    }
}

pub(super) fn zoom_bounds_scaled(
    bounds: (f64, f64),
    anchor_t: f64,
    factor: f64,
    scale: &ScaleKind,
) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let fc = f0 + anchor_t * (f1 - f0);
    let mut nf0 = fc - (fc - f0) * factor;
    let mut nf1 = fc + (f1 - fc) * factor;
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        if let Some(lo) = fmin {
            nf0 = nf0.max(lo);
        }
        if let Some(hi) = fmax {
            let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                (f1 * 0.05).min(hi)
            } else {
                hi
            };
            nf1 = nf1.min(eff_hi);
        }
    }
    let v0 = scale_inverse(nf0, scale);
    let v1 = scale_inverse(nf1, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

pub(super) fn pan_bounds_scaled(
    bounds: (f64, f64),
    delta_t: f64,
    scale: &ScaleKind,
) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let mut shift = delta_t * (f1 - f0);
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        let lo_shift = fmin
            .map(|lo| (lo - f0).min(0.0))
            .unwrap_or(f64::NEG_INFINITY);
        let hi_shift = fmax
            .map(|hi| {
                let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                    (f1 * 0.05).min(hi)
                } else {
                    hi
                };
                (eff_hi - f1).max(0.0)
            })
            .unwrap_or(f64::INFINITY);
        shift = shift.clamp(lo_shift, hi_shift);
    }
    let v0 = scale_inverse(f0 + shift, scale);
    let v1 = scale_inverse(f1 + shift, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

use std::fmt::Write as _;

pub(super) fn write_coord(out: &mut String, v: f64) {
    let v = if v.abs() < 1e-12 { 0.0 } else { v };
    let abs = v.abs();
    if abs != 0.0 && !(1e-3..1e5).contains(&abs) {
        let _ = write!(out, "{v:.3e}");
    } else if abs >= 100.0 {
        let _ = write!(out, "{v:.2}");
    } else {
        let _ = write!(out, "{v:.4}");
    }
}

pub(super) fn format_coord(v: f64) -> String {
    let mut out = String::with_capacity(16);
    write_coord(&mut out, v);
    out
}

pub(super) fn wrap_lon_180(lon_deg: f64) -> f64 {
    let mut lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if lon == -180.0 && lon_deg > 0.0 {
        lon = 180.0;
    }
    lon
}

/// Invert projected map coordinates `(mx, my)` back to `(lon_deg, lat_deg)` for any [`GeoProjection`].
pub(crate) fn inverse_project_geo(
    mx: f64,
    my: f64,
    proj: GeoProjection,
    center_lon: f64,
    _lonlim: Option<(f64, f64)>,
    _latlim: Option<(f64, f64)>,
    _boundinglat: Option<f64>,
) -> Option<(f64, f64)> {
    if !mx.is_finite() || !my.is_finite() || !center_lon.is_finite() {
        return None;
    }

    let (lon, lat) = inverse_project_lonlat(mx, my, proj)?;
    if !lon.is_finite() || !lat.is_finite() {
        return None;
    }
    let out_lon = if proj.has_own_center_lon() || center_lon == 0.0 {
        wrap_lon_180(lon)
    } else {
        wrap_lon_180(lon + center_lon)
    };
    Some((out_lon, lat.clamp(-90.0, 90.0)))
}
