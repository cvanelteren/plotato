//! Shared polar grid, spoke, radial tick resolution, and degree formatting helpers.

use std::borrow::Cow;

use crate::{
    AxesSpec, FormatterSpec, LocatorSpec, ScaleKind, Tick, compute_ticks, format_tick_with_spec,
};
use plotato_style::{Color, Theme};

use super::frame::{PolarFrame, PolarFrameMode};

/// Resolved accent colors for polar spines, ticks, and axis labels.
#[derive(Clone, Copy, Debug)]
pub struct PolarAccentColors {
    pub has_accent: bool,
    pub edge: Color,
    pub theta_tick: Color,
    pub r_tick: Color,
    pub r_label: Color,
    pub theta_label: Color,
}

impl PolarAccentColors {
    /// Resolve polar border/tick/label colors from `ax.config.{x_color,y_color}` and `theme`.
    pub fn resolve(ax: &AxesSpec, theme: &Theme) -> Self {
        let polar_accent = ax.config.x_color.or(ax.config.y_color);
        let r_accent = ax.config.y_color.or(ax.config.x_color);
        Self {
            has_accent: polar_accent.is_some(),
            edge: polar_accent.unwrap_or(theme.axes_edgecolor),
            theta_tick: polar_accent.unwrap_or(theme.tick_color),
            r_tick: r_accent.unwrap_or(theme.tick_color),
            r_label: r_accent.unwrap_or(theme.label_color),
            theta_label: polar_accent.unwrap_or(theme.label_color),
        }
    }
}

/// Resolve major radial ticks for SVG, CPU-direct, and WGPU polar axes.
pub fn resolve_polar_radial_ticks<'a>(
    frame: &PolarFrame,
    ax: &AxesSpec,
    supplied_major: &'a [Tick],
) -> Cow<'a, [Tick]> {
    match frame.mode {
        PolarFrameMode::SvgCpu => {
            if frame.r_scale_log
                && !matches!(ax.config.yscale, ScaleKind::Log { .. })
                && ax.config.y_locator.is_none()
                && ax.config.yticks.is_none()
            {
                Cow::Owned(
                    compute_ticks(
                        frame.log_lo(),
                        frame.r_max,
                        &ScaleKind::Log { base: 10.0 },
                        5,
                    )
                    .major,
                )
            } else {
                Cow::Borrowed(supplied_major)
            }
        }
        PolarFrameMode::Wgpu => {
            if frame.r_scale_log
                && ax.config.yticks.is_none()
                && !matches!(ax.config.yscale, ScaleKind::Log { .. })
            {
                Cow::Owned(
                    compute_ticks(frame.r_min, frame.r_max, &ScaleKind::Log { base: 10.0 }, 5)
                        .major,
                )
            } else {
                Cow::Borrowed(supplied_major)
            }
        }
        PolarFrameMode::Pdf => Cow::Borrowed(supplied_major),
    }
}

/// Resolve `(value, label)` ring entries matching PDF's polar radial ring/label logic.
pub fn resolve_pdf_ring_vals(
    frame: &PolarFrame,
    ax: &AxesSpec,
    supplied_major: &[Tick],
) -> Vec<(f64, String)> {
    let (r_origin, r_max, r_bound_min) = (frame.r_origin, frame.r_max, frame.r_min);
    if frame.r_scale_log
        && matches!(ax.config.yscale, ScaleKind::Linear)
        && ax.config.yticks.is_none()
        && ax.config.y_locator.is_none()
    {
        compute_ticks(r_origin, r_max, &ScaleKind::Log { base: 10.0 }, 5)
            .major
            .into_iter()
            .filter(|t| t.value > r_origin * (1.0 + 1e-9) && t.value <= r_max * (1.0 + 1e-9))
            .map(|t| (t.value, t.label))
            .collect()
    } else if !supplied_major.is_empty() {
        let lo = if frame.r_inner_frac > 1e-6 {
            r_bound_min
        } else {
            r_origin
        };
        supplied_major
            .iter()
            .filter(|t| t.value > lo + 1e-12 && t.value <= r_max + 1e-9)
            .map(|t| (t.value, t.label.clone()))
            .collect()
    } else {
        (1..=4)
            .map(|k| {
                let f = k as f64 / 4.0;
                let v = if frame.r_scale_log {
                    (r_origin.ln() + f * (r_max.ln() - r_origin.ln())).exp()
                } else {
                    r_origin + f * (r_max - r_origin)
                };
                (v, format!("{v:.2}"))
            })
            .collect()
    }
}

/// Compute angular spoke step (in degrees) and spoke angles (in degrees) for `frame`.
pub fn compute_polar_spokes(frame: &PolarFrame, ax: &AxesSpec) -> (f64, Vec<f64>) {
    let polar = &ax.config.polar;
    let step_deg = match frame.mode {
        PolarFrameMode::SvgCpu => polar
            .theta_step_deg
            .filter(|v| v.is_finite() && *v > 0.0)
            .or_else(|| match ax.config.x_locator.as_ref() {
                Some(LocatorSpec::Multiple { base, .. }) if base.is_finite() && *base > 0.0 => {
                    Some(*base)
                }
                _ => None,
            })
            .unwrap_or_else(|| match frame.sector_deg {
                Some((t0, t1)) if (t1 - t0).abs() <= 60.0 => 15.0,
                Some((t0, t1)) if (t1 - t0).abs() <= 135.0 => 30.0,
                _ => 45.0,
            }),
        PolarFrameMode::Pdf | PolarFrameMode::Wgpu => polar
            .theta_step_deg
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(45.0),
    };

    let mut spoke_degs = Vec::new();
    match frame.mode {
        PolarFrameMode::SvgCpu | PolarFrameMode::Pdf => {
            if let Some((t0, t1)) = frame.sector_deg {
                let k_min = (t0 / step_deg).ceil() as i32;
                let k_max = (t1 / step_deg).floor() as i32;
                for k in k_min..=k_max {
                    spoke_degs.push((k as f64) * step_deg);
                }
            } else {
                let mut i = 0i32;
                while i <= 360 {
                    let deg = (i as f64) * step_deg;
                    if deg >= 360.0 - 1e-6 {
                        break;
                    }
                    spoke_degs.push(deg);
                    i += 1;
                }
            }
        }
        PolarFrameMode::Wgpu => {
            let k_min = (frame.th_lo_deg / step_deg).ceil() as i32;
            let k_max = (frame.th_hi_deg / step_deg).floor() as i32;
            for k in k_min..=k_max {
                let deg = (k as f64) * step_deg;
                if frame.is_full_circle && (deg - frame.th_hi_deg).abs() < 1e-6 {
                    continue;
                }
                spoke_degs.push(deg);
            }
        }
    }
    (step_deg, spoke_degs)
}

/// Format an angular degree label for PDF polar axes.
pub fn format_polar_deg_label(deg: f64, formatter: Option<&FormatterSpec>) -> String {
    let norm_deg = deg.rem_euclid(360.0);
    if let Some(fmt) = formatter {
        match fmt {
            FormatterSpec::Degree { dms, is_lon } => {
                return format_tick_with_spec(
                    norm_deg,
                    &ScaleKind::Linear,
                    45.0,
                    &FormatterSpec::Degree {
                        dms: *dms,
                        is_lon: *is_lon,
                    },
                    0,
                );
            }
            FormatterSpec::Null => return String::new(),
            _ => {}
        }
    }
    if (norm_deg - norm_deg.round()).abs() < 1e-4 {
        format!("{}°", (norm_deg.round() as i64).rem_euclid(360))
    } else {
        let s = format!("{norm_deg:.1}");
        format!("{}°", s.trim_end_matches('0').trim_end_matches('.'))
    }
}
