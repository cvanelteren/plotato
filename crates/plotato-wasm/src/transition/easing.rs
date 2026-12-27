use plotato_core::{Camera3D, ScaleKind, SeriesSpec};
use plotato_style::Color;
use serde::{Deserialize, Serialize};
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
pub(super) fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub(super) fn linear_to_srgb(c: f32) -> f32 {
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
pub(super) fn lerp_opt_color(from: Option<Color>, to: Option<Color>, t: f64) -> Option<Color> {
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
pub(super) fn lerp_f64_preserve_nan(a: f64, b: f64, raw_t: f64, eased: f64) -> f64 {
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
pub(super) fn lerp_f64_clamped(a: f64, b: f64, unit_t: f64) -> f64 {
    if a.is_finite() && b.is_finite() {
        a + (b - a) * unit_t
    } else if unit_t < 0.5 {
        a
    } else {
        b
    }
}

#[inline]
pub(super) fn lerp_pos_f64(a: f64, b: f64, unit_t: f64, min_val: f64) -> f64 {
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
pub(super) fn lerp_alpha(a: f32, b: f32, unit_t: f64) -> f32 {
    let u = unit_t.clamp(0.0, 1.0) as f32;
    (a + (b - a) * u).clamp(0.0, 1.0)
}

#[inline]
pub(super) fn lerp_opt_f64(
    from: Option<f64>,
    to: Option<f64>,
    raw_t: f64,
    eased: f64,
) -> Option<f64> {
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
pub(super) fn lerp_opt_pos_f64(
    from: Option<f64>,
    to: Option<f64>,
    unit_t: f64,
    min_val: f64,
) -> Option<f64> {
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

pub(super) fn pad_sample(slice: &[f64], idx: usize) -> f64 {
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

pub(super) fn lerp_vec_f64(from: &[f64], to: &[f64], raw_t: f64, eased: f64) -> Vec<f64> {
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

pub(super) fn lerp_vec_f64_len(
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

pub(super) fn lerp_vec_pos_f64_len(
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

pub(super) fn lerp_opt_vec_f64_len(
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

pub(super) fn lerp_opt_vec_nonneg_len(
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

pub(super) fn lerp_limits(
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

pub(super) fn lerp_camera(
    from: &Camera3D,
    to: &Camera3D,
    raw_t: f64,
    eased: f64,
    unit_t: f64,
) -> Camera3D {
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

pub(super) fn scale_series_alpha(series: &mut SeriesSpec, factor: f32) {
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
