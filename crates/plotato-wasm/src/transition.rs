//! Pure-Rust deterministic `FigureSpec` keyframe / state tweening engine.
//!
//! Provides D3-style smooth transitions between any two [`FigureSpec`] states
//! (including enter/exit alpha fades, element-wise numeric array interpolation
//! preserving `NaN` gaps, linear-RGB color blending, axis limit and 3D camera
//! tweening, and easing curves).

use plotato_core::{
    AxesProjection, AxesSpec, BoxGroupData, Camera3D, FigureSpec, GridSpec, ScaleKind, SeriesSpec,
    ViolinGroupData,
};
use plotato_style::Color;
use serde::{Deserialize, Serialize};
use std::mem::discriminant;
use std::str::FromStr;

/// Easing curves for smooth keyframe transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Easing {
    Linear,
    #[serde(alias = "quad_out", alias = "quad-out")]
    QuadOut,
    #[default]
    #[serde(alias = "cubic_in_out", alias = "cubic-in-out")]
    CubicInOut,
    #[serde(alias = "exp_out", alias = "exp-out")]
    ExpOut,
    Spring,
}

impl Easing {
    /// Parse an easing name case-insensitively (`"linear"`, `"quadOut"`, `"cubicInOut"`,
    /// `"expOut"`, `"spring"`, plus snake_case / kebab-case variants).
    pub fn from_name(name: &str) -> Option<Self> {
        let normalized: String = name
            .trim()
            .chars()
            .filter(|c| !matches!(c, '_' | '-' | ' '))
            .map(|c| c.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "linear" => Some(Self::Linear),
            "quadout" => Some(Self::QuadOut),
            "cubicinout" => Some(Self::CubicInOut),
            "expout" => Some(Self::ExpOut),
            "spring" => Some(Self::Spring),
            _ => None,
        }
    }

    /// Canonical camelCase name used across Rust and JS APIs.
    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::QuadOut => "quadOut",
            Self::CubicInOut => "cubicInOut",
            Self::ExpOut => "expOut",
            Self::Spring => "spring",
        }
    }

    /// Evaluate the easing curve at normalized `progress` in `[0.0, 1.0]`.
    ///
    /// Always clamps cleanly to exact `0.0` at `progress <= 0.0` (or non-finite) and exact
    /// `1.0` at `progress >= 1.0`. `Spring` may smoothly overshoot `1.0` for intermediate
    /// `progress` before settling to `1.0`.
    pub fn eval(self, progress: f64) -> f64 {
        if !progress.is_finite() || progress <= 0.0 {
            return 0.0;
        }
        if progress >= 1.0 {
            return 1.0;
        }
        let t = progress;
        match self {
            Self::Linear => t,
            Self::QuadOut => 1.0 - (1.0 - t) * (1.0 - t),
            Self::CubicInOut => {
                if t < 0.5 {
                    4.0 * t * t * t
                } else {
                    1.0 - (-2.0 * t + 2.0).powi(3) * 0.5
                }
            }
            Self::ExpOut => {
                let denom = 1.0 - 2.0_f64.powf(-10.0);
                ((1.0 - 2.0_f64.powf(-10.0 * t)) / denom).clamp(0.0, 1.0)
            }
            Self::Spring => {
                // Damped harmonic spring normalized so eval(0.0) == 0.0 and eval(1.0) == 1.0.
                let raw = |u: f64| 1.0 - (-6.0 * u).exp() * (10.0 * u).cos();
                let end = raw(1.0);
                if end.abs() < 1e-12 { t } else { raw(t) / end }
            }
        }
    }
}

impl FromStr for Easing {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s).ok_or_else(|| {
            format!(
                "unknown easing {s:?}; expected 'linear', 'quadOut', 'cubicInOut', 'expOut', or 'spring'"
            )
        })
    }
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Smoothly interpolate two colors in linear RGB space (with linear alpha blending).
#[inline]
pub fn lerp_color_linear_rgb(from: Color, to: Color, t: f64) -> Color {
    if !t.is_finite() || t <= 0.0 {
        return from;
    }
    if t >= 1.0 {
        return to;
    }
    let u = t.clamp(0.0, 1.0) as f32;
    let r = linear_to_srgb(
        srgb_to_linear(from.r) + (srgb_to_linear(to.r) - srgb_to_linear(from.r)) * u,
    );
    let g = linear_to_srgb(
        srgb_to_linear(from.g) + (srgb_to_linear(to.g) - srgb_to_linear(from.g)) * u,
    );
    let b = linear_to_srgb(
        srgb_to_linear(from.b) + (srgb_to_linear(to.b) - srgb_to_linear(from.b)) * u,
    );
    let a = (from.a + (to.a - from.a) * u).clamp(0.0, 1.0);
    Color::rgba(r, g, b, a)
}

#[inline]
fn lerp_opt_color(from: Option<Color>, to: Option<Color>, t: f64) -> Option<Color> {
    match (from, to) {
        (Some(a), Some(b)) => Some(lerp_color_linear_rgb(a, b, t)),
        (Some(a), None) => {
            Some(a.with_alpha((a.a * (1.0 - t.clamp(0.0, 1.0) as f32)).clamp(0.0, 1.0)))
        }
        (None, Some(b)) => Some(b.with_alpha((b.a * (t.clamp(0.0, 1.0) as f32)).clamp(0.0, 1.0))),
        (None, None) => None,
    }
}

#[inline]
fn lerp_f64_preserve_nan(a: f64, b: f64, raw_t: f64, eased: f64) -> f64 {
    match (a.is_finite(), b.is_finite()) {
        (true, true) => {
            let v = a + (b - a) * eased;
            if v.is_finite() {
                v
            } else {
                a + (b - a) * raw_t
            }
        }
        (false, false) => f64::NAN,
        (true, false) => {
            if raw_t < 0.5 {
                a
            } else {
                f64::NAN
            }
        }
        (false, true) => {
            if raw_t < 0.5 {
                f64::NAN
            } else {
                b
            }
        }
    }
}

#[inline]
fn lerp_f64_clamped(a: f64, b: f64, unit_t: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a + (b - a) * unit_t
    } else if unit_t < 0.5 {
        a
    } else {
        b
    }
}

#[inline]
fn lerp_pos_f64(a: f64, b: f64, unit_t: f64, min_val: f64) -> f64 {
    let v = lerp_f64_clamped(a, b, unit_t);
    if v.is_finite() {
        v.max(min_val)
    } else if unit_t < 0.5 {
        a
    } else {
        b
    }
}

#[inline]
fn lerp_alpha(a: f32, b: f32, unit_t: f64) -> f32 {
    let u = unit_t.clamp(0.0, 1.0) as f32;
    (a + (b - a) * u).clamp(0.0, 1.0)
}

#[inline]
fn lerp_opt_f64(from: Option<f64>, to: Option<f64>, raw_t: f64, eased: f64) -> Option<f64> {
    match (from, to) {
        (Some(a), Some(b)) => Some(lerp_f64_preserve_nan(a, b, raw_t, eased)),
        (Some(a), None) => {
            if raw_t < 0.5 {
                Some(a)
            } else {
                None
            }
        }
        (None, Some(b)) => {
            if raw_t < 0.5 {
                None
            } else {
                Some(b)
            }
        }
        (None, None) => None,
    }
}

#[inline]
fn lerp_opt_pos_f64(from: Option<f64>, to: Option<f64>, unit_t: f64, min_val: f64) -> Option<f64> {
    match (from, to) {
        (Some(a), Some(b)) => Some(lerp_pos_f64(a, b, unit_t, min_val)),
        (Some(a), None) => {
            if unit_t < 0.5 {
                Some(a)
            } else {
                None
            }
        }
        (None, Some(b)) => {
            if unit_t < 0.5 {
                None
            } else {
                Some(b)
            }
        }
        (None, None) => None,
    }
}

fn pad_sample(slice: &[f64], idx: usize) -> f64 {
    if let Some(&v) = slice.get(idx) {
        return v;
    }
    slice
        .iter()
        .rev()
        .copied()
        .find(|v| v.is_finite())
        .unwrap_or(0.0)
}

fn lerp_vec_f64(from: &[f64], to: &[f64], raw_t: f64, eased: f64) -> Vec<f64> {
    let len = from.len().max(to.len());
    if len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let a = pad_sample(from, i);
        let b = pad_sample(to, i);
        out.push(lerp_f64_preserve_nan(a, b, raw_t, eased));
    }
    out
}

fn lerp_vec_f64_len(
    from: &[f64],
    to: &[f64],
    target_len: usize,
    raw_t: f64,
    eased: f64,
) -> Vec<f64> {
    if target_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(target_len);
    for i in 0..target_len {
        let a = pad_sample(from, i);
        let b = pad_sample(to, i);
        out.push(lerp_f64_preserve_nan(a, b, raw_t, eased));
    }
    out
}

fn lerp_vec_pos_f64_len(
    from: &[f64],
    to: &[f64],
    target_len: usize,
    unit_t: f64,
    min_val: f64,
) -> Vec<f64> {
    if target_len == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(target_len);
    for i in 0..target_len {
        let a = pad_sample(from, i);
        let b = pad_sample(to, i);
        out.push(lerp_pos_f64(a, b, unit_t, min_val));
    }
    out
}

fn lerp_opt_vec_f64_len(
    from: Option<&[f64]>,
    to: Option<&[f64]>,
    target_len: usize,
    raw_t: f64,
    eased: f64,
    missing_default: f64,
) -> Option<Vec<f64>> {
    match (from, to) {
        (None, None) => None,
        (Some(a), Some(b)) => Some(lerp_vec_f64_len(a, b, target_len, raw_t, eased)),
        (Some(a), None) => {
            let mut out = Vec::with_capacity(target_len);
            for i in 0..target_len {
                let va = pad_sample(a, i);
                out.push(lerp_f64_preserve_nan(va, missing_default, raw_t, eased));
            }
            Some(out)
        }
        (None, Some(b)) => {
            let mut out = Vec::with_capacity(target_len);
            for i in 0..target_len {
                let vb = pad_sample(b, i);
                out.push(lerp_f64_preserve_nan(missing_default, vb, raw_t, eased));
            }
            Some(out)
        }
    }
}

fn lerp_opt_vec_nonneg_len(
    from: Option<&[f64]>,
    to: Option<&[f64]>,
    target_len: usize,
    unit_t: f64,
) -> Option<Vec<f64>> {
    match (from, to) {
        (None, None) => None,
        (Some(a), Some(b)) => Some(lerp_vec_pos_f64_len(a, b, target_len, unit_t, 0.0)),
        (Some(a), None) => {
            let mut out = Vec::with_capacity(target_len);
            for i in 0..target_len {
                out.push(lerp_pos_f64(pad_sample(a, i), 0.0, unit_t, 0.0));
            }
            Some(out)
        }
        (None, Some(b)) => {
            let mut out = Vec::with_capacity(target_len);
            for i in 0..target_len {
                out.push(lerp_pos_f64(0.0, pad_sample(b, i), unit_t, 0.0));
            }
            Some(out)
        }
    }
}

fn lerp_limits(
    from: Option<(f64, f64)>,
    to: Option<(f64, f64)>,
    scale: &ScaleKind,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Option<(f64, f64)> {
    match (from, to) {
        (Some((a0, a1)), Some((b0, b1))) => {
            if matches!(scale, ScaleKind::Log { .. })
                && a0 > 0.0
                && a1 > 0.0
                && b0 > 0.0
                && b1 > 0.0
            {
                // Interpolate in log space so intermediate limits remain strictly positive and visually smooth.
                let lo = (a0.ln() + (b0.ln() - a0.ln()) * unit_t).exp().max(1e-300);
                let hi = (a1.ln() + (b1.ln() - a1.ln()) * unit_t).exp().max(1e-300);
                Some((lo, hi))
            } else {
                let lo = lerp_f64_preserve_nan(a0, b0, raw_t, eased);
                let hi = lerp_f64_preserve_nan(a1, b1, raw_t, eased);
                if matches!(scale, ScaleKind::Log { .. }) {
                    Some((lo.max(1e-300), hi.max(1e-300)))
                } else {
                    Some((lo, hi))
                }
            }
        }
        (Some(a), None) => {
            if raw_t < 0.5 {
                Some(a)
            } else {
                None
            }
        }
        (None, Some(b)) => {
            if raw_t < 0.5 {
                None
            } else {
                Some(b)
            }
        }
        (None, None) => None,
    }
}

fn lerp_camera(from: &Camera3D, to: &Camera3D, raw_t: f64, eased: f64, unit_t: f64) -> Camera3D {
    Camera3D {
        elev_deg: lerp_f64_preserve_nan(from.elev_deg, to.elev_deg, raw_t, eased)
            .clamp(-90.0, 90.0),
        azim_deg: lerp_f64_preserve_nan(from.azim_deg, to.azim_deg, raw_t, eased),
        distance: lerp_pos_f64(from.distance, to.distance, unit_t, 0.2),
        fov_deg: lerp_pos_f64(from.fov_deg, to.fov_deg, unit_t, 5.0).clamp(5.0, 160.0),
        orthographic: if raw_t < 0.5 {
            from.orthographic
        } else {
            to.orthographic
        },
    }
}

fn scale_series_alpha(series: &mut SeriesSpec, factor: f32) {
    let f = factor.clamp(0.0, 1.0);
    match series {
        SeriesSpec::Line { alpha, .. }
        | SeriesSpec::Scatter { alpha, .. }
        | SeriesSpec::Bar { alpha, .. }
        | SeriesSpec::Histogram { alpha, .. }
        | SeriesSpec::BoxPlot { alpha, .. }
        | SeriesSpec::ViolinPlot { alpha, .. }
        | SeriesSpec::FillBetween { alpha, .. }
        | SeriesSpec::ErrorBar { alpha, .. }
        | SeriesSpec::Image { alpha, .. }
        | SeriesSpec::GeoRaster { alpha, .. }
        | SeriesSpec::QuadMesh { alpha, .. }
        | SeriesSpec::GeoMesh { alpha, .. }
        | SeriesSpec::Contour { alpha, .. }
        | SeriesSpec::Quiver { alpha, .. }
        | SeriesSpec::Surface3D { alpha, .. }
        | SeriesSpec::Scatter3D { alpha, .. }
        | SeriesSpec::Line3D { alpha, .. }
        | SeriesSpec::Mesh3D { alpha, .. }
        | SeriesSpec::HexBin { alpha, .. }
        | SeriesSpec::Stem { alpha, .. }
        | SeriesSpec::Pie { alpha, .. }
        | SeriesSpec::StreamPlot { alpha, .. }
        | SeriesSpec::Barbs { alpha, .. }
        | SeriesSpec::TriColor { alpha, .. }
        | SeriesSpec::TriContour { alpha, .. } => {
            *alpha = (*alpha * f).clamp(0.0, 1.0);
        }
        SeriesSpec::DisplayList { .. } => {}
        SeriesSpec::Layer(l) => {
            let a = l.alpha();
            l.set_alpha(a * f);
        }
    }
}

fn interpolate_series(
    from: &SeriesSpec,
    to: &SeriesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> SeriesSpec {
    match (from, to) {
        (
            SeriesSpec::Line {
                x: x0,
                y: y0,
                label: lbl0,
                color: col0,
                linewidth: lw0,
                linestyle: ls0,
                dash_pattern: dp0,
                dash_offset: do0,
                capstyle: cap0,
                marker: mk0,
                markersize: ms0,
                markerfacecolor: mfc0,
                markeredgecolor: mec0,
                markeredgewidth: mew0,
                alpha: a0,
                step: st0,
                zorder: z0,
                bounds_override: bo0,
                exclude_from_bounds: ex0,
            },
            SeriesSpec::Line {
                x: x1,
                y: y1,
                label: lbl1,
                color: col1,
                linewidth: lw1,
                linestyle: ls1,
                dash_pattern: dp1,
                dash_offset: do1,
                capstyle: cap1,
                marker: mk1,
                markersize: ms1,
                markerfacecolor: mfc1,
                markeredgecolor: mec1,
                markeredgewidth: mew1,
                alpha: a1,
                step: st1,
                zorder: z1,
                bounds_override: bo1,
                exclude_from_bounds: ex1,
            },
        ) => {
            let n = x0.len().min(y0.len()).max(x1.len().min(y1.len()));
            let bounds_override = match (bo0, bo1) {
                (Some((bx0, by0)), Some((bx1, by1))) => Some((
                    [
                        lerp_f64_preserve_nan(bx0[0], bx1[0], raw_t, eased),
                        lerp_f64_preserve_nan(bx0[1], bx1[1], raw_t, eased),
                    ],
                    [
                        lerp_f64_preserve_nan(by0[0], by1[0], raw_t, eased),
                        lerp_f64_preserve_nan(by0[1], by1[1], raw_t, eased),
                    ],
                )),
                _ => {
                    if raw_t < 0.5 {
                        *bo0
                    } else {
                        *bo1
                    }
                }
            };
            SeriesSpec::Line {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                linestyle: if raw_t < 0.5 { *ls0 } else { *ls1 },
                dash_pattern: if raw_t < 0.5 {
                    dp0.clone()
                } else {
                    dp1.clone()
                },
                dash_offset: lerp_opt_f64(*do0, *do1, raw_t, eased),
                capstyle: if raw_t < 0.5 { *cap0 } else { *cap1 },
                marker: if raw_t < 0.5 { *mk0 } else { *mk1 },
                markersize: lerp_pos_f64(*ms0, *ms1, unit_t, 0.0),
                markerfacecolor: lerp_opt_color(*mfc0, *mfc1, unit_t),
                markeredgecolor: lerp_opt_color(*mec0, *mec1, unit_t),
                markeredgewidth: lerp_opt_pos_f64(*mew0, *mew1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                step: if raw_t < 0.5 { *st0 } else { *st1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
                bounds_override,
                exclude_from_bounds: if raw_t < 0.5 { *ex0 } else { *ex1 },
            }
        }
        (
            SeriesSpec::Scatter {
                x: x0,
                y: y0,
                sizes: s0,
                color: col0,
                c_values: cv0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                marker: mk0,
                edgecolor: ec0,
                edgewidth: ew0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
                source_len: sl0,
                source_indices: si0,
            },
            SeriesSpec::Scatter {
                x: x1,
                y: y1,
                sizes: s1,
                color: col1,
                c_values: cv1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                marker: mk1,
                edgecolor: ec1,
                edgewidth: ew1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
                source_len: sl1,
                source_indices: si1,
            },
        ) => {
            let n0 = x0.len().min(y0.len());
            let n1 = x1.len().min(y1.len());
            let n = n0.max(n1);
            let sizes = if s0.is_empty() && s1.is_empty() {
                Vec::new()
            } else if s0.len() <= 1 && s1.len() <= 1 && n0 == n1 {
                let v0 = s0.first().copied().unwrap_or(16.0);
                let v1 = s1.first().copied().unwrap_or(16.0);
                vec![lerp_pos_f64(v0, v1, unit_t, 0.0)]
            } else {
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let v0 = if i < n0 {
                        if s0.len() == 1 {
                            s0[0]
                        } else {
                            pad_sample(s0, i)
                        }
                    } else {
                        0.0
                    };
                    let v1 = if i < n1 {
                        if s1.len() == 1 {
                            s1[0]
                        } else {
                            pad_sample(s1, i)
                        }
                    } else {
                        0.0
                    };
                    out.push(lerp_pos_f64(v0, v1, unit_t, 0.0));
                }
                out
            };
            let c_values = match (cv0.as_deref(), cv1.as_deref()) {
                (Some(a), Some(b)) => Some(lerp_vec_f64_len(a, b, n, raw_t, eased)),
                _ => {
                    if raw_t < 0.5 {
                        cv0.as_deref()
                            .map(|a| lerp_vec_f64_len(a, a, n, raw_t, eased))
                    } else {
                        cv1.as_deref()
                            .map(|b| lerp_vec_f64_len(b, b, n, raw_t, eased))
                    }
                }
            };
            let same_len = n0 == n1;
            SeriesSpec::Scatter {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                sizes,
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                c_values,
                colormap: if raw_t < 0.5 {
                    cm0.clone()
                } else {
                    cm1.clone()
                },
                vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
                vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
                marker: if raw_t < 0.5 { *mk0 } else { *mk1 },
                edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                edgewidth: lerp_pos_f64(*ew0, *ew1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
                source_len: if same_len {
                    if raw_t < 0.5 { *sl0 } else { *sl1 }
                } else {
                    None
                },
                source_indices: if same_len {
                    if raw_t < 0.5 {
                        si0.clone()
                    } else {
                        si1.clone()
                    }
                } else {
                    None
                },
            }
        }
        (
            SeriesSpec::Bar {
                positions: p0,
                heights: h0,
                bottoms: b0,
                width: w0,
                horizontal: hor0,
                color: col0,
                edgecolor: ec0,
                edgewidth: ew0,
                alpha: a0,
                label: lbl0,
                category_labels: cl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::Bar {
                positions: p1,
                heights: h1,
                bottoms: b1,
                width: w1,
                horizontal: hor1,
                color: col1,
                edgecolor: ec1,
                edgewidth: ew1,
                alpha: a1,
                label: lbl1,
                category_labels: cl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => {
            let n0 = p0.len().min(h0.len());
            let n1 = p1.len().min(h1.len());
            let n = n0.max(n1);
            let mut positions = Vec::with_capacity(n);
            let mut heights = Vec::with_capacity(n);
            for i in 0..n {
                let pa = pad_sample(p0, i);
                let pb = pad_sample(p1, i);
                let ha = if i < n0 { h0[i] } else { 0.0 };
                let hb = if i < n1 { h1[i] } else { 0.0 };
                positions.push(lerp_f64_preserve_nan(pa, pb, raw_t, eased));
                heights.push(lerp_f64_preserve_nan(ha, hb, raw_t, eased));
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms: lerp_opt_vec_f64_len(b0.as_deref(), b1.as_deref(), n, raw_t, eased, 0.0),
                width: lerp_pos_f64(*w0, *w1, unit_t, 1e-6),
                horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                edgewidth: lerp_pos_f64(*ew0, *ew1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                category_labels: if raw_t < 0.5 {
                    cl0.clone()
                } else {
                    cl1.clone()
                },
                hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::FillBetween {
                x: x0,
                y1: y10,
                y2: y20,
                color: col0,
                alpha: a0,
                edgecolor: ec0,
                edgewidth: ew0,
                label: lbl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::FillBetween {
                x: x1,
                y1: y11,
                y2: y21,
                color: col1,
                alpha: a1,
                edgecolor: ec1,
                edgewidth: ew1,
                label: lbl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => {
            let n0 = x0.len().min(y10.len()).min(y20.len());
            let n1 = x1.len().min(y11.len()).min(y21.len());
            let n = n0.max(n1);
            SeriesSpec::FillBetween {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y1: lerp_vec_f64_len(y10, y11, n, raw_t, eased),
                y2: lerp_vec_f64_len(y20, y21, n, raw_t, eased),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                edgewidth: lerp_pos_f64(*ew0, *ew1, unit_t, 0.0),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::ErrorBar {
                x: x0,
                y: y0,
                xerr: xe0,
                yerr: ye0,
                xerr_low: xel0,
                yerr_low: yel0,
                color: col0,
                ecolor: ec0,
                linewidth: lw0,
                elinewidth: elw0,
                capsize: cs0,
                capthick: ct0,
                marker: mk0,
                markersize: ms0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::ErrorBar {
                x: x1,
                y: y1,
                xerr: xe1,
                yerr: ye1,
                xerr_low: xel1,
                yerr_low: yel1,
                color: col1,
                ecolor: ec1,
                linewidth: lw1,
                elinewidth: elw1,
                capsize: cs1,
                capthick: ct1,
                marker: mk1,
                markersize: ms1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => {
            let n = x0.len().min(y0.len()).max(x1.len().min(y1.len()));
            SeriesSpec::ErrorBar {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                xerr: lerp_opt_vec_nonneg_len(xe0.as_deref(), xe1.as_deref(), n, unit_t),
                yerr: lerp_opt_vec_nonneg_len(ye0.as_deref(), ye1.as_deref(), n, unit_t),
                xerr_low: lerp_opt_vec_nonneg_len(xel0.as_deref(), xel1.as_deref(), n, unit_t),
                yerr_low: lerp_opt_vec_nonneg_len(yel0.as_deref(), yel1.as_deref(), n, unit_t),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                ecolor: lerp_opt_color(*ec0, *ec1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                elinewidth: lerp_opt_pos_f64(*elw0, *elw1, unit_t, 0.0),
                capsize: lerp_pos_f64(*cs0, *cs1, unit_t, 0.0),
                capthick: lerp_opt_pos_f64(*ct0, *ct1, unit_t, 0.0),
                marker: if raw_t < 0.5 { *mk0 } else { *mk1 },
                markersize: lerp_pos_f64(*ms0, *ms1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::Stem {
                x: x0,
                y: y0,
                baseline: bl0,
                line_color: lc0,
                marker_color: mc0,
                linewidth: lw0,
                markersize: ms0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::Stem {
                x: x1,
                y: y1,
                baseline: bl1,
                line_color: lc1,
                marker_color: mc1,
                linewidth: lw1,
                markersize: ms1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => {
            let n = x0.len().min(y0.len()).max(x1.len().min(y1.len()));
            SeriesSpec::Stem {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                baseline: lerp_f64_preserve_nan(*bl0, *bl1, raw_t, eased),
                line_color: lerp_color_linear_rgb(*lc0, *lc1, unit_t),
                marker_color: lerp_color_linear_rgb(*mc0, *mc1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                markersize: lerp_pos_f64(*ms0, *ms1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::Histogram {
                values: v0,
                bins: b0,
                range: r0,
                density: d0,
                cumulative: c0,
                horizontal: hor0,
                color: col0,
                edgecolor: ec0,
                alpha: a0,
                label: lbl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::Histogram {
                values: v1,
                bins: b1,
                range: r1,
                density: d1,
                cumulative: c1,
                horizontal: hor1,
                color: col1,
                edgecolor: ec1,
                alpha: a1,
                label: lbl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => SeriesSpec::Histogram {
            values: lerp_vec_f64(v0, v1, raw_t, eased),
            bins: if raw_t < 0.5 { *b0 } else { *b1 },
            range: lerp_limits(*r0, *r1, &ScaleKind::Linear, raw_t, eased, unit_t),
            density: if raw_t < 0.5 { *d0 } else { *d1 },
            cumulative: if raw_t < 0.5 { *c0 } else { *c1 },
            horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
            color: lerp_color_linear_rgb(*col0, *col1, unit_t),
            edgecolor: lerp_opt_color(*ec0, *ec1, unit_t),
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
            zorder: if raw_t < 0.5 { *z0 } else { *z1 },
        },
        (
            SeriesSpec::Pie {
                values: v0,
                labels: l0,
                colors: c0,
                explode: e0,
                start_angle_deg: sa0,
                show_pct: sp0,
                alpha: a0,
                zorder: z0,
            },
            SeriesSpec::Pie {
                values: v1,
                labels: l1,
                colors: c1,
                explode: e1,
                start_angle_deg: sa1,
                show_pct: sp1,
                alpha: a1,
                zorder: z1,
            },
        ) => {
            let n = v0.len().max(v1.len());
            let mut values = Vec::with_capacity(n);
            for i in 0..n {
                let va = v0.get(i).copied().unwrap_or(0.0);
                let vb = v1.get(i).copied().unwrap_or(0.0);
                values.push(lerp_pos_f64(va, vb, unit_t, 0.0));
            }
            let explode_len = e0.len().max(e1.len());
            let explode = if explode_len == 0 {
                Vec::new()
            } else {
                (0..explode_len)
                    .map(|i| {
                        let ea = e0.get(i).copied().unwrap_or(0.0);
                        let eb = e1.get(i).copied().unwrap_or(0.0);
                        lerp_pos_f64(ea, eb, unit_t, 0.0)
                    })
                    .collect()
            };
            let colors = if !c0.is_empty() && !c1.is_empty() {
                let cn = c0.len().max(c1.len());
                (0..cn)
                    .map(|i| {
                        let ca = c0
                            .get(i)
                            .or_else(|| c0.last())
                            .copied()
                            .unwrap_or(Color::BLACK);
                        let cb = c1
                            .get(i)
                            .or_else(|| c1.last())
                            .copied()
                            .unwrap_or(Color::BLACK);
                        lerp_color_linear_rgb(ca, cb, unit_t)
                    })
                    .collect()
            } else if raw_t < 0.5 {
                c0.clone()
            } else {
                c1.clone()
            };
            SeriesSpec::Pie {
                values,
                labels: if raw_t < 0.5 { l0.clone() } else { l1.clone() },
                colors,
                explode,
                start_angle_deg: lerp_f64_preserve_nan(*sa0, *sa1, raw_t, eased),
                show_pct: if raw_t < 0.5 { *sp0 } else { *sp1 },
                alpha: lerp_alpha(*a0, *a1, unit_t),
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::BoxPlot {
                groups: g0,
                positions: p0,
                width: w0,
                horizontal: hor0,
                show_fliers: sf0,
                show_means: sm0,
                color: col0,
                edgecolor: ec0,
                alpha: a0,
                label: lbl0,
                hatch: ha0,
                zorder: z0,
            },
            SeriesSpec::BoxPlot {
                groups: g1,
                positions: p1,
                width: w1,
                horizontal: hor1,
                show_fliers: sf1,
                show_means: sm1,
                color: col1,
                edgecolor: ec1,
                alpha: a1,
                label: lbl1,
                hatch: ha1,
                zorder: z1,
            },
        ) => {
            let gn = g0.len().max(g1.len());
            let mut groups = Vec::with_capacity(gn);
            for i in 0..gn {
                match (g0.get(i), g1.get(i)) {
                    (Some(a), Some(b)) => groups.push(BoxGroupData {
                        label: if raw_t < 0.5 {
                            a.label.clone()
                        } else {
                            b.label.clone()
                        },
                        values: lerp_vec_f64(&a.values, &b.values, raw_t, eased),
                    }),
                    (Some(a), None) => groups.push(a.clone()),
                    (None, Some(b)) => groups.push(b.clone()),
                    (None, None) => {}
                }
            }
            SeriesSpec::BoxPlot {
                groups,
                positions: lerp_vec_f64_len(p0, p1, gn, raw_t, eased),
                width: lerp_pos_f64(*w0, *w1, unit_t, 1e-6),
                horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
                show_fliers: if raw_t < 0.5 { *sf0 } else { *sf1 },
                show_means: if raw_t < 0.5 { *sm0 } else { *sm1 },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                edgecolor: lerp_color_linear_rgb(*ec0, *ec1, unit_t),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                hatch: if raw_t < 0.5 { *ha0 } else { *ha1 },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::ViolinPlot {
                groups: g0,
                positions: p0,
                width: w0,
                horizontal: hor0,
                side: sd0,
                show_box: sb0,
                show_median: sm0,
                color: col0,
                edgecolor: ec0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::ViolinPlot {
                groups: g1,
                positions: p1,
                width: w1,
                horizontal: hor1,
                side: sd1,
                show_box: sb1,
                show_median: sm1,
                color: col1,
                edgecolor: ec1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => {
            let gn = g0.len().max(g1.len());
            let mut groups = Vec::with_capacity(gn);
            for i in 0..gn {
                match (g0.get(i), g1.get(i)) {
                    (Some(a), Some(b)) => groups.push(ViolinGroupData {
                        label: if raw_t < 0.5 {
                            a.label.clone()
                        } else {
                            b.label.clone()
                        },
                        values: lerp_vec_f64(&a.values, &b.values, raw_t, eased),
                    }),
                    (Some(a), None) => groups.push(a.clone()),
                    (None, Some(b)) => groups.push(b.clone()),
                    (None, None) => {}
                }
            }
            SeriesSpec::ViolinPlot {
                groups,
                positions: lerp_vec_f64_len(p0, p1, gn, raw_t, eased),
                width: lerp_pos_f64(*w0, *w1, unit_t, 1e-6),
                horizontal: if raw_t < 0.5 { *hor0 } else { *hor1 },
                side: if raw_t < 0.5 { *sd0 } else { *sd1 },
                show_box: if raw_t < 0.5 { *sb0 } else { *sb1 },
                show_median: if raw_t < 0.5 { *sm0 } else { *sm1 },
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                edgecolor: lerp_color_linear_rgb(*ec0, *ec1, unit_t),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::Scatter3D {
                x: x0,
                y: y0,
                z: z0,
                sizes: s0,
                color: col0,
                c_values: cv0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                alpha: a0,
                label: lbl0,
            },
            SeriesSpec::Scatter3D {
                x: x1,
                y: y1,
                z: z1,
                sizes: s1,
                color: col1,
                c_values: cv1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                alpha: a1,
                label: lbl1,
            },
        ) => {
            let n0 = x0.len().min(y0.len()).min(z0.len());
            let n1 = x1.len().min(y1.len()).min(z1.len());
            let n = n0.max(n1);
            let sizes = if s0.len() <= 1 && s1.len() <= 1 {
                let v0 = s0.first().copied().unwrap_or(16.0);
                let v1 = s1.first().copied().unwrap_or(16.0);
                vec![lerp_pos_f64(v0, v1, unit_t, 0.0)]
            } else {
                lerp_vec_pos_f64_len(s0, s1, n, unit_t, 0.0)
            };
            SeriesSpec::Scatter3D {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                z: lerp_vec_f64_len(z0, z1, n, raw_t, eased),
                sizes,
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                c_values: match (cv0.as_deref(), cv1.as_deref()) {
                    (Some(a), Some(b)) => Some(lerp_vec_f64_len(a, b, n, raw_t, eased)),
                    _ => None,
                },
                colormap: if raw_t < 0.5 {
                    cm0.clone()
                } else {
                    cm1.clone()
                },
                vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
                vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
            }
        }
        (
            SeriesSpec::Line3D {
                x: x0,
                y: y0,
                z: z0,
                color: col0,
                linewidth: lw0,
                alpha: a0,
                label: lbl0,
            },
            SeriesSpec::Line3D {
                x: x1,
                y: y1,
                z: z1,
                color: col1,
                linewidth: lw1,
                alpha: a1,
                label: lbl1,
            },
        ) => {
            let n = x0
                .len()
                .min(y0.len())
                .min(z0.len())
                .max(x1.len().min(y1.len()).min(z1.len()));
            SeriesSpec::Line3D {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                z: lerp_vec_f64_len(z0, z1, n, raw_t, eased),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
            }
        }
        (
            SeriesSpec::Surface3D {
                x: x0,
                y: y0,
                z: z0,
                nrows: nr0,
                ncols: nc0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                wireframe: wf0,
                alpha: a0,
                label: lbl0,
                vertex_colors: vc0,
            },
            SeriesSpec::Surface3D {
                x: x1,
                y: y1,
                z: z1,
                nrows: nr1,
                ncols: nc1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                wireframe: wf1,
                alpha: a1,
                label: lbl1,
                vertex_colors: vc1,
            },
        ) if nr0 == nr1 && nc0 == nc1 => SeriesSpec::Surface3D {
            x: lerp_vec_f64_len(x0, x1, x0.len(), raw_t, eased),
            y: lerp_vec_f64_len(y0, y1, y0.len(), raw_t, eased),
            z: lerp_vec_f64_len(z0, z1, z0.len(), raw_t, eased),
            nrows: *nr0,
            ncols: *nc0,
            colormap: if raw_t < 0.5 {
                cm0.clone()
            } else {
                cm1.clone()
            },
            vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
            vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
            wireframe: if raw_t < 0.5 { *wf0 } else { *wf1 },
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            vertex_colors: match (vc0, vc1) {
                (Some(a), Some(b)) if a.len() == b.len() => Some(
                    a.iter()
                        .zip(b.iter())
                        .map(|(&ca, &cb)| lerp_color_linear_rgb(ca, cb, unit_t))
                        .collect(),
                ),
                _ => {
                    if raw_t < 0.5 {
                        vc0.clone()
                    } else {
                        vc1.clone()
                    }
                }
            },
        },
        (
            SeriesSpec::Quiver {
                x: x0,
                y: y0,
                u: u0,
                v: v0,
                color: col0,
                scale: sc0,
                linewidth: lw0,
                head_length: hl0,
                head_width: hw0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::Quiver {
                x: x1,
                y: y1,
                u: u1,
                v: v1,
                color: col1,
                scale: sc1,
                linewidth: lw1,
                head_length: hl1,
                head_width: hw1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) => {
            let n = x0
                .len()
                .min(y0.len())
                .min(u0.len())
                .min(v0.len())
                .max(x1.len().min(y1.len()).min(u1.len()).min(v1.len()));
            SeriesSpec::Quiver {
                x: lerp_vec_f64_len(x0, x1, n, raw_t, eased),
                y: lerp_vec_f64_len(y0, y1, n, raw_t, eased),
                u: lerp_vec_f64_len(u0, u1, n, raw_t, eased),
                v: lerp_vec_f64_len(v0, v1, n, raw_t, eased),
                color: lerp_color_linear_rgb(*col0, *col1, unit_t),
                scale: lerp_opt_pos_f64(*sc0, *sc1, unit_t, 1e-9),
                linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
                head_length: lerp_pos_f64(*hl0, *hl1, unit_t, 0.0),
                head_width: lerp_pos_f64(*hw0, *hw1, unit_t, 0.0),
                alpha: lerp_alpha(*a0, *a1, unit_t),
                label: if raw_t < 0.5 {
                    lbl0.clone()
                } else {
                    lbl1.clone()
                },
                zorder: if raw_t < 0.5 { *z0 } else { *z1 },
            }
        }
        (
            SeriesSpec::Image {
                data: d0,
                nrows: nr0,
                ncols: nc0,
                extent: ex0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                origin_lower: ol0,
                interpolation: int0,
                alpha: a0,
                label: lbl0,
                zorder: z0,
            },
            SeriesSpec::Image {
                data: d1,
                nrows: nr1,
                ncols: nc1,
                extent: ex1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                origin_lower: ol1,
                interpolation: int1,
                alpha: a1,
                label: lbl1,
                zorder: z1,
            },
        ) if nr0 == nr1 && nc0 == nc1 => SeriesSpec::Image {
            data: lerp_vec_f64_len(d0, d1, d0.len(), raw_t, eased),
            nrows: *nr0,
            ncols: *nc0,
            extent: match (ex0, ex1) {
                (Some(a), Some(b)) => Some([
                    lerp_f64_preserve_nan(a[0], b[0], raw_t, eased),
                    lerp_f64_preserve_nan(a[1], b[1], raw_t, eased),
                    lerp_f64_preserve_nan(a[2], b[2], raw_t, eased),
                    lerp_f64_preserve_nan(a[3], b[3], raw_t, eased),
                ]),
                _ => {
                    if raw_t < 0.5 {
                        *ex0
                    } else {
                        *ex1
                    }
                }
            },
            colormap: if raw_t < 0.5 {
                cm0.clone()
            } else {
                cm1.clone()
            },
            vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
            vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
            origin_lower: if raw_t < 0.5 { *ol0 } else { *ol1 },
            interpolation: if raw_t < 0.5 { *int0 } else { *int1 },
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            zorder: if raw_t < 0.5 { *z0 } else { *z1 },
        },
        (
            SeriesSpec::Contour {
                x: x0,
                y: y0,
                z: z0,
                nrows: nr0,
                ncols: nc0,
                levels: lv0,
                filled: fl0,
                extend: ex0,
                colormap: cm0,
                vmin: vmin0,
                vmax: vmax0,
                linewidth: lw0,
                linestyles: ls0,
                alpha: a0,
                label: lbl0,
                zorder: zo0,
            },
            SeriesSpec::Contour {
                x: x1,
                y: y1,
                z: z1,
                nrows: nr1,
                ncols: nc1,
                levels: lv1,
                filled: fl1,
                extend: ex1,
                colormap: cm1,
                vmin: vmin1,
                vmax: vmax1,
                linewidth: lw1,
                linestyles: ls1,
                alpha: a1,
                label: lbl1,
                zorder: zo1,
            },
        ) if nr0 == nr1 && nc0 == nc1 => SeriesSpec::Contour {
            x: lerp_vec_f64_len(x0, x1, x0.len(), raw_t, eased),
            y: lerp_vec_f64_len(y0, y1, y0.len(), raw_t, eased),
            z: lerp_vec_f64_len(z0, z1, z0.len(), raw_t, eased),
            nrows: *nr0,
            ncols: *nc0,
            levels: if lv0.len() == lv1.len() {
                lerp_vec_f64(lv0, lv1, raw_t, eased)
            } else if raw_t < 0.5 {
                lv0.clone()
            } else {
                lv1.clone()
            },
            filled: if raw_t < 0.5 { *fl0 } else { *fl1 },
            extend: if raw_t < 0.5 { *ex0 } else { *ex1 },
            colormap: if raw_t < 0.5 {
                cm0.clone()
            } else {
                cm1.clone()
            },
            vmin: lerp_opt_f64(*vmin0, *vmin1, raw_t, eased),
            vmax: lerp_opt_f64(*vmax0, *vmax1, raw_t, eased),
            linewidth: lerp_pos_f64(*lw0, *lw1, unit_t, 0.0),
            linestyles: if raw_t < 0.5 {
                ls0.clone()
            } else {
                ls1.clone()
            },
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
            zorder: if raw_t < 0.5 { *zo0 } else { *zo1 },
        },
        (
            SeriesSpec::Mesh3D {
                vertices: v0,
                indices: i0,
                vertex_colors: vc0,
                face_color: fc0,
                alpha: a0,
                label: lbl0,
            },
            SeriesSpec::Mesh3D {
                vertices: v1,
                indices: i1,
                vertex_colors: vc1,
                face_color: fc1,
                alpha: a1,
                label: lbl1,
            },
        ) if v0.len() == v1.len() && i0 == i1 => SeriesSpec::Mesh3D {
            vertices: v0
                .iter()
                .zip(v1.iter())
                .map(|(a, b)| {
                    [
                        lerp_f64_preserve_nan(a[0], b[0], raw_t, eased),
                        lerp_f64_preserve_nan(a[1], b[1], raw_t, eased),
                        lerp_f64_preserve_nan(a[2], b[2], raw_t, eased),
                    ]
                })
                .collect(),
            indices: i0.clone(),
            vertex_colors: match (vc0, vc1) {
                (Some(a), Some(b)) if a.len() == b.len() => Some(
                    a.iter()
                        .zip(b.iter())
                        .map(|(&ca, &cb)| lerp_color_linear_rgb(ca, cb, unit_t))
                        .collect(),
                ),
                _ => {
                    if raw_t < 0.5 {
                        vc0.clone()
                    } else {
                        vc1.clone()
                    }
                }
            },
            face_color: lerp_color_linear_rgb(*fc0, *fc1, unit_t),
            alpha: lerp_alpha(*a0, *a1, unit_t),
            label: if raw_t < 0.5 {
                lbl0.clone()
            } else {
                lbl1.clone()
            },
        },
        _ => {
            if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            }
        }
    }
}

fn interpolate_series_list(
    from_list: &[SeriesSpec],
    to_list: &[SeriesSpec],
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Vec<SeriesSpec> {
    let mut matched_to = vec![false; to_list.len()];
    let mut from_to_pair: Vec<Option<usize>> = vec![None; from_list.len()];

    // Pass 1: match by non-empty label + same series variant.
    for (fi, fs) in from_list.iter().enumerate() {
        let Some(flbl) = fs.label().filter(|s| !s.is_empty()) else {
            continue;
        };
        let fdisc = discriminant(fs);
        if let Some(ti) = to_list.iter().enumerate().position(|(ti, ts)| {
            !matched_to[ti]
                && discriminant(ts) == fdisc
                && ts.label().filter(|s| !s.is_empty()) == Some(flbl)
        }) {
            matched_to[ti] = true;
            from_to_pair[fi] = Some(ti);
        }
    }

    // Pass 2: match remaining series by same variant order.
    for (fi, fs) in from_list.iter().enumerate() {
        if from_to_pair[fi].is_some() {
            continue;
        }
        let fdisc = discriminant(fs);
        if let Some(ti) = to_list
            .iter()
            .enumerate()
            .position(|(ti, ts)| !matched_to[ti] && discriminant(ts) == fdisc)
        {
            matched_to[ti] = true;
            from_to_pair[fi] = Some(ti);
        }
    }

    let mut out = Vec::with_capacity(from_list.len().max(to_list.len()));

    // Emit matched (updated) and exiting source series.
    let exit_fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
    for (fi, fs) in from_list.iter().enumerate() {
        if let Some(ti) = from_to_pair[fi] {
            out.push(interpolate_series(fs, &to_list[ti], raw_t, eased, unit_t));
        } else if exit_fade > 0.0 {
            let mut exiting = fs.clone();
            scale_series_alpha(&mut exiting, exit_fade);
            out.push(exiting);
        }
    }

    // Emit entering target series (alpha 0 -> target_alpha).
    let enter_fade = unit_t.clamp(0.0, 1.0) as f32;
    for (ti, ts) in to_list.iter().enumerate() {
        if !matched_to[ti] {
            let mut entering = ts.clone();
            scale_series_alpha(&mut entering, enter_fade);
            out.push(entering);
        }
    }

    out
}

fn interpolate_projection(
    from: &AxesProjection,
    to: &AxesProjection,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> AxesProjection {
    match (from, to) {
        (AxesProjection::ThreeD(c0), AxesProjection::ThreeD(c1)) => {
            AxesProjection::ThreeD(lerp_camera(c0, c1, raw_t, eased, unit_t))
        }
        (
            AxesProjection::Globe3D {
                camera: c0,
                ocean_color: oc0,
                land_color: lc0,
                ..
            },
            AxesProjection::Globe3D {
                camera: c1,
                ocean_color: oc1,
                land_color: lc1,
                ..
            },
        ) => {
            let mut base = if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            };
            if let AxesProjection::Globe3D {
                camera,
                ocean_color,
                land_color,
                ..
            } = &mut base
            {
                *camera = lerp_camera(c0, c1, raw_t, eased, unit_t);
                *ocean_color = lerp_color_linear_rgb(*oc0, *oc1, unit_t);
                *land_color = lerp_color_linear_rgb(*lc0, *lc1, unit_t);
            }
            base
        }
        (
            AxesProjection::Geo {
                projection: p0,
                center_lon: cl0,
                lonlim: ll0,
                latlim: la0,
                ocean_color: oc0,
                land_color: lc0,
                ..
            },
            AxesProjection::Geo {
                projection: p1,
                center_lon: cl1,
                lonlim: ll1,
                latlim: la1,
                ocean_color: oc1,
                land_color: lc1,
                ..
            },
        ) if p0 == p1 => {
            let mut base = if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            };
            if let AxesProjection::Geo {
                center_lon,
                lonlim,
                latlim,
                ocean_color,
                land_color,
                ..
            } = &mut base
            {
                *center_lon = lerp_f64_preserve_nan(*cl0, *cl1, raw_t, eased);
                *lonlim = lerp_limits(*ll0, *ll1, &ScaleKind::Linear, raw_t, eased, unit_t);
                *latlim = lerp_limits(*la0, *la1, &ScaleKind::Linear, raw_t, eased, unit_t);
                *ocean_color = lerp_opt_color(*oc0, *oc1, unit_t);
                *land_color = lerp_opt_color(*lc0, *lc1, unit_t);
            }
            base
        }
        _ => {
            if raw_t < 0.5 {
                from.clone()
            } else {
                to.clone()
            }
        }
    }
}

fn interpolate_axes(
    from: &AxesSpec,
    to: &AxesSpec,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> AxesSpec {
    let mut out = if raw_t < 0.5 {
        from.clone()
    } else {
        to.clone()
    };

    out.projection = interpolate_projection(&from.projection, &to.projection, raw_t, eased, unit_t);

    let xscale = out.config.xscale.clone();
    let yscale = out.config.yscale.clone();
    let zscale = out.config.zscale.clone();

    out.config.xlim = lerp_limits(
        from.config.xlim,
        to.config.xlim,
        &xscale,
        raw_t,
        eased,
        unit_t,
    );
    out.config.ylim = lerp_limits(
        from.config.ylim,
        to.config.ylim,
        &yscale,
        raw_t,
        eased,
        unit_t,
    );
    out.config.zlim = lerp_limits(
        from.config.zlim,
        to.config.zlim,
        &zscale,
        raw_t,
        eased,
        unit_t,
    );
    out.config.margin_x = lerp_opt_pos_f64(from.config.margin_x, to.config.margin_x, unit_t, 0.0);
    out.config.margin_y = lerp_opt_pos_f64(from.config.margin_y, to.config.margin_y, unit_t, 0.0);
    out.config.tick_rotation_x = lerp_f64_preserve_nan(
        from.config.tick_rotation_x,
        to.config.tick_rotation_x,
        raw_t,
        eased,
    );
    out.config.tick_rotation_y = lerp_f64_preserve_nan(
        from.config.tick_rotation_y,
        to.config.tick_rotation_y,
        raw_t,
        eased,
    );
    out.config.facecolor = lerp_opt_color(from.config.facecolor, to.config.facecolor, unit_t);
    out.config.title_color = lerp_opt_color(from.config.title_color, to.config.title_color, unit_t);
    out.config.xlabel_color =
        lerp_opt_color(from.config.xlabel_color, to.config.xlabel_color, unit_t);
    out.config.ylabel_color =
        lerp_opt_color(from.config.ylabel_color, to.config.ylabel_color, unit_t);
    out.config.x_color = lerp_opt_color(from.config.x_color, to.config.x_color, unit_t);
    out.config.y_color = lerp_opt_color(from.config.y_color, to.config.y_color, unit_t);
    out.config.grid_color = lerp_opt_color(from.config.grid_color, to.config.grid_color, unit_t);
    out.config.grid_alpha =
        lerp_opt_pos_f64(from.config.grid_alpha, to.config.grid_alpha, unit_t, 0.0)
            .map(|v| v.clamp(0.0, 1.0));
    out.config.grid_linewidth = lerp_opt_pos_f64(
        from.config.grid_linewidth,
        to.config.grid_linewidth,
        unit_t,
        0.0,
    );
    out.config.spine_linewidth = lerp_opt_pos_f64(
        from.config.spine_linewidth,
        to.config.spine_linewidth,
        unit_t,
        0.0,
    );

    out.series = interpolate_series_list(&from.series, &to.series, raw_t, eased, unit_t);

    out.twin_x = match (from.twin_x.as_deref(), to.twin_x.as_deref()) {
        (Some(a), Some(b)) => Some(Box::new(interpolate_axes(a, b, raw_t, eased, unit_t))),
        (Some(a), None) => {
            let mut ex = a.clone();
            let fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
            for s in &mut ex.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(ex))
        }
        (None, Some(b)) => {
            let mut en = b.clone();
            let fade = unit_t.clamp(0.0, 1.0) as f32;
            for s in &mut en.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(en))
        }
        (None, None) => None,
    };

    out.twin_y = match (from.twin_y.as_deref(), to.twin_y.as_deref()) {
        (Some(a), Some(b)) => Some(Box::new(interpolate_axes(a, b, raw_t, eased, unit_t))),
        (Some(a), None) => {
            let mut ex = a.clone();
            let fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
            for s in &mut ex.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(ex))
        }
        (None, Some(b)) => {
            let mut en = b.clone();
            let fade = unit_t.clamp(0.0, 1.0) as f32;
            for s in &mut en.series {
                scale_series_alpha(s, fade);
            }
            Some(Box::new(en))
        }
        (None, None) => None,
    };

    out
}

fn interpolate_grid(from: &GridSpec, to: &GridSpec, raw_t: f64, unit_t: f64) -> GridSpec {
    let mut g = if raw_t < 0.5 {
        from.clone()
    } else {
        to.clone()
    };
    g.ref_width_in = lerp_pos_f64(from.ref_width_in, to.ref_width_in, unit_t, 0.5);
    g.ref_aspect = lerp_pos_f64(from.ref_aspect, to.ref_aspect, unit_t, 0.05);
    g.inner_pad_pt = lerp_pos_f64(from.inner_pad_pt, to.inner_pad_pt, unit_t, 0.0);
    g.outer_pad_pt = lerp_pos_f64(from.outer_pad_pt, to.outer_pad_pt, unit_t, 0.0);
    g.wspace_pt = lerp_opt_pos_f64(from.wspace_pt, to.wspace_pt, unit_t, 0.0);
    g.hspace_pt = lerp_opt_pos_f64(from.hspace_pt, to.hspace_pt, unit_t, 0.0);
    g.left_pad_pt = lerp_opt_pos_f64(from.left_pad_pt, to.left_pad_pt, unit_t, 0.0);
    g.right_pad_pt = lerp_opt_pos_f64(from.right_pad_pt, to.right_pad_pt, unit_t, 0.0);
    g.top_pad_pt = lerp_opt_pos_f64(from.top_pad_pt, to.top_pad_pt, unit_t, 0.0);
    g.bottom_pad_pt = lerp_opt_pos_f64(from.bottom_pad_pt, to.bottom_pad_pt, unit_t, 0.0);
    g.panel_pad_pt = lerp_opt_pos_f64(from.panel_pad_pt, to.panel_pad_pt, unit_t, 0.0);
    if from.width_ratios.len() == to.width_ratios.len() && !from.width_ratios.is_empty() {
        g.width_ratios = lerp_vec_pos_f64_len(
            &from.width_ratios,
            &to.width_ratios,
            from.width_ratios.len(),
            unit_t,
            1e-3,
        );
    }
    if from.height_ratios.len() == to.height_ratios.len() && !from.height_ratios.is_empty() {
        g.height_ratios = lerp_vec_pos_f64_len(
            &from.height_ratios,
            &to.height_ratios,
            from.height_ratios.len(),
            unit_t,
            1e-3,
        );
    }
    g
}

/// Deterministically interpolate two [`FigureSpec`] states at `progress` in `[0.0, 1.0]`
/// using the specified [`Easing`] curve.
///
/// - At `progress <= 0.0` (or non-finite), returns `from.clone()`.
/// - At `progress >= 1.0`, returns `to.clone()` cleanly (dropping any exiting series).
/// - For intermediate frames, smoothly interpolates figure size/padding, matching axes
///   limits/projections, matching series data/colors/styles, and applies D3-style alpha
///   enter/exit fades for newly added or removed series.
pub fn interpolate_specs(
    from: &FigureSpec,
    to: &FigureSpec,
    progress: f64,
    easing: Easing,
) -> FigureSpec {
    if !progress.is_finite() || progress <= 0.0 {
        return from.clone();
    }
    if progress >= 1.0 {
        return to.clone();
    }

    let raw_t = progress.clamp(0.0, 1.0);
    let eased = easing.eval(raw_t);
    let unit_t = eased.clamp(0.0, 1.0);

    let mut out = if raw_t < 0.5 {
        from.clone()
    } else {
        to.clone()
    };

    out.size_in = match (from.size_in, to.size_in) {
        (Some((w0, h0)), Some((w1, h1))) => Some((
            lerp_pos_f64(w0, w1, unit_t, 0.5),
            lerp_pos_f64(h0, h1, unit_t, 0.5),
        )),
        (Some(s), None) => {
            if raw_t < 0.5 {
                Some(s)
            } else {
                None
            }
        }
        (None, Some(s)) => {
            if raw_t < 0.5 {
                None
            } else {
                Some(s)
            }
        }
        (None, None) => None,
    };
    out.dpi = lerp_pos_f64(from.dpi, to.dpi, unit_t, 36.0);
    out.grid = interpolate_grid(&from.grid, &to.grid, raw_t, unit_t);
    out.suptitle_color = lerp_opt_color(from.suptitle_color, to.suptitle_color, unit_t);
    out.suptitle_x = lerp_opt_f64(from.suptitle_x, to.suptitle_x, raw_t, eased);
    out.suptitle_y = lerp_opt_f64(from.suptitle_y, to.suptitle_y, raw_t, eased);

    // Match top-level axes by id, falling back to positional index when IDs do not match.
    let mut matched_to = vec![false; to.axes.len()];
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut unmatched_from: Vec<usize> = Vec::new();

    for (fi, fax) in from.axes.iter().enumerate() {
        if let Some(ti) = to
            .axes
            .iter()
            .enumerate()
            .position(|(ti, tax)| !matched_to[ti] && tax.id == fax.id)
        {
            matched_to[ti] = true;
            pairs.push((fi, ti));
        } else {
            unmatched_from.push(fi);
        }
    }

    let mut remaining_from = Vec::new();
    for fi in unmatched_from {
        if let Some(ti) = (0..to.axes.len()).find(|&ti| !matched_to[ti]) {
            matched_to[ti] = true;
            pairs.push((fi, ti));
        } else {
            remaining_from.push(fi);
        }
    }

    let mut axes_out = Vec::with_capacity(from.axes.len().max(to.axes.len()));
    for (fi, ti) in pairs {
        axes_out.push(interpolate_axes(
            &from.axes[fi],
            &to.axes[ti],
            raw_t,
            eased,
            unit_t,
        ));
    }

    // Only emit unmatched extra axes when grid dimensions match; otherwise midpoint-switch grid.
    if from.grid.nrows == to.grid.nrows && from.grid.ncols == to.grid.ncols {
        let exit_fade = (1.0 - unit_t).clamp(0.0, 1.0) as f32;
        for fi in remaining_from {
            let mut ex = from.axes[fi].clone();
            for s in &mut ex.series {
                scale_series_alpha(s, exit_fade);
            }
            axes_out.push(ex);
        }
        let enter_fade = unit_t.clamp(0.0, 1.0) as f32;
        for (ti, tax) in to.axes.iter().enumerate() {
            if !matched_to[ti] {
                let mut en = tax.clone();
                for s in &mut en.series {
                    scale_series_alpha(s, enter_fade);
                }
                axes_out.push(en);
            }
        }
    }

    out.axes = axes_out;

    if out.validate().is_err() {
        return if raw_t < 0.5 {
            from.clone()
        } else {
            to.clone()
        };
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::FigureSpec;

    #[test]
    fn easing_curves_hit_exact_endpoints_and_expected_shapes() {
        for easing in [
            Easing::Linear,
            Easing::QuadOut,
            Easing::CubicInOut,
            Easing::ExpOut,
            Easing::Spring,
        ] {
            assert_eq!(easing.eval(-0.5), 0.0);
            assert_eq!(easing.eval(0.0), 0.0);
            assert_eq!(easing.eval(f64::NAN), 0.0);
            assert_eq!(easing.eval(1.0), 1.0);
            assert_eq!(easing.eval(1.5), 1.0);
            assert_eq!(Easing::from_name(easing.canonical_name()), Some(easing));
        }
        assert!((Easing::Linear.eval(0.5) - 0.5).abs() < 1e-12);
        assert!((Easing::QuadOut.eval(0.5) - 0.75).abs() < 1e-12);
        assert!((Easing::CubicInOut.eval(0.5) - 0.5).abs() < 1e-12);
        assert!(Easing::CubicInOut.eval(0.25) < 0.25);
        assert!(Easing::CubicInOut.eval(0.75) > 0.75);
        assert!(Easing::ExpOut.eval(0.5) > 0.95);
        // Spring exhibits controlled overshoot near t = pi/10 (~0.314)
        assert!(Easing::Spring.eval(0.314) > 1.05);
    }

    #[test]
    fn linear_rgb_color_interpolation_is_gamma_correct() {
        let mid = lerp_color_linear_rgb(Color::BLACK, Color::WHITE, 0.5);
        // Linear midpoint 0.5 corresponds to ~0.735 in sRGB, not 0.5.
        assert!(mid.r > 0.72 && mid.r < 0.75, "got {}", mid.r);
        assert_eq!(
            lerp_color_linear_rgb(Color::BLACK, Color::WHITE, 0.0),
            Color::BLACK
        );
        assert_eq!(
            lerp_color_linear_rgb(Color::BLACK, Color::WHITE, 1.0),
            Color::WHITE
        );
    }

    #[test]
    fn interpolate_specs_tweens_limits_series_nan_gaps_and_enter_exit() {
        let mut from = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.0);
        from.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        from.add_line(
            0,
            vec![0.0, 1.0, 2.0],
            vec![1.0, f64::NAN, 5.0],
            Some("Shared"),
        )
        .unwrap();
        from.add_scatter(0, vec![1.0, 2.0], vec![2.0, 4.0], Some("Exiting"))
            .unwrap();

        let mut to = FigureSpec::subplots(1, 1).with_size_in(8.0, 6.0);
        to.axes[0].set_xlim(2.0, 20.0).set_ylim(-10.0, 30.0);
        to.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![3.0, f64::NAN, 9.0, 11.0],
            Some("Shared"),
        )
        .unwrap();
        to.add_bar(0, vec![0.0, 1.0], vec![4.0, 8.0], 0.8, Some("Entering"))
            .unwrap();

        // Exact boundaries (compare via JSON because NaN != NaN under PartialEq)
        assert_eq!(
            interpolate_specs(&from, &to, 0.0, Easing::Linear)
                .to_json()
                .unwrap(),
            from.to_json().unwrap()
        );
        assert_eq!(
            interpolate_specs(&from, &to, 1.0, Easing::Linear)
                .to_json()
                .unwrap(),
            to.to_json().unwrap()
        );

        let mid = interpolate_specs(&from, &to, 0.5, Easing::Linear);
        mid.validate().unwrap();
        assert_eq!(mid.size_in, Some((7.0, 5.0)));
        assert_eq!(mid.axes[0].config.xlim, Some((1.0, 15.0)));
        assert_eq!(mid.axes[0].config.ylim, Some((-5.0, 20.0)));

        // 3 series at midpoint: Shared (interpolated), Exiting (alpha 0.5), Entering (alpha 0.5)
        assert_eq!(mid.axes[0].series.len(), 3);
        match &mid.axes[0].series[0] {
            SeriesSpec::Line { x, y, .. } => {
                assert_eq!(x.len(), 4);
                assert!((y[0] - 2.0).abs() < 1e-9);
                assert!(y[1].is_nan());
                assert!((y[2] - 7.0).abs() < 1e-9);
                assert!((y[3] - 8.0).abs() < 1e-9); // padded from last finite (5.0 -> 11.0)
            }
            other => panic!("expected Line, got {other:?}"),
        }
        match &mid.axes[0].series[1] {
            SeriesSpec::Scatter { alpha, label, .. } => {
                assert_eq!(label.as_deref(), Some("Exiting"));
                assert!((*alpha - 0.5).abs() < 1e-6);
            }
            other => panic!("expected exiting Scatter, got {other:?}"),
        }
        match &mid.axes[0].series[2] {
            SeriesSpec::Bar { alpha, label, .. } => {
                assert_eq!(label.as_deref(), Some("Entering"));
                assert!((*alpha - 0.5).abs() < 1e-6);
            }
            other => panic!("expected entering Bar, got {other:?}"),
        }
    }

    #[test]
    fn spring_log_scale_limits_and_bar_color_interpolation_stay_valid() {
        let mut from = FigureSpec::subplots(1, 1);
        from.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
        from.axes[0].set_xlim(0.0, 4.0).set_ylim(1.0, 100.0);
        from.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![1.0, 2.0],
            heights: vec![10.0, 20.0],
            bottoms: None,
            width: 0.4,
            horizontal: false,
            color: Color::rgb(0.0, 0.0, 1.0),
            edgecolor: None,
            edgewidth: 0.5,
            alpha: 1.0,
            label: Some("Metrics".into()),
            category_labels: None,
            hatch: plotato_style::HatchPattern::None,
            zorder: 1,
        });

        let mut to = FigureSpec::subplots(1, 1);
        to.axes[0].config.yscale = ScaleKind::Log { base: 10.0 };
        to.axes[0].set_xlim(0.0, 8.0).set_ylim(10.0, 10000.0);
        to.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![1.0, 2.0, 3.0],
            heights: vec![50.0, 80.0, 120.0],
            bottoms: None,
            width: 0.8,
            horizontal: false,
            color: Color::rgb(1.0, 0.0, 0.0),
            edgecolor: None,
            edgewidth: 1.5,
            alpha: 0.6,
            label: Some("Metrics".into()),
            category_labels: None,
            hatch: plotato_style::HatchPattern::None,
            zorder: 1,
        });

        for step in 0..=10 {
            let t = step as f64 / 10.0;
            let frame = interpolate_specs(&from, &to, t, Easing::Spring);
            frame.validate().unwrap();
            let (ylo, yhi) = frame.axes[0].config.ylim.unwrap();
            assert!(ylo > 0.0 && yhi > 0.0, "log ylim must stay > 0 at t={t}");
        }

        let mid_lin = interpolate_specs(&from, &to, 0.5, Easing::Linear);
        let (ylo, yhi) = mid_lin.axes[0].config.ylim.unwrap();
        // Geometric midpoints: sqrt(1*10) ~ 3.162, sqrt(100*10000) = 1000
        assert!((ylo - 10.0_f64.sqrt()).abs() < 1e-6);
        assert!((yhi - 1000.0).abs() < 1e-6);
        match &mid_lin.axes[0].series[0] {
            SeriesSpec::Bar {
                heights,
                width,
                alpha,
                color,
                ..
            } => {
                assert_eq!(heights.len(), 3);
                assert!((heights[0] - 30.0).abs() < 1e-6);
                assert!((heights[1] - 50.0).abs() < 1e-6);
                assert!((heights[2] - 60.0).abs() < 1e-6);
                assert!((*width - 0.6).abs() < 1e-6);
                assert!((*alpha - 0.8).abs() < 1e-6);
                assert!(color.r > 0.7 && color.b > 0.7);
            }
            other => panic!("expected Bar, got {other:?}"),
        }
    }
}
