//! Shared polar coordinate frame and radius/angle mapping across all backends.

use std::f64::consts::TAU;

use crate::{AxesSpec, PolarConfig, ScaleKind, SeriesSpec, polar_log_lo, polar_r_to_radius};
use plotato_style::Theme;

/// Per-backend polar frame layout and radial scaling mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarFrameMode {
    SvgCpu,
    Pdf,
    Wgpu,
}

/// Normalized polar axes geometry and `(theta_rad, r) -> (px, py)` coordinate mapper.
#[derive(Clone, Copy, Debug)]
pub struct PolarFrame {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub inner_r: f64,
    pub r_min: f64,
    pub r_max: f64,
    pub r_origin: f64,
    pub r_span: f64,
    pub r_inner_frac: f64,
    pub r_scale_log: bool,
    pub theta0_rad: f64,
    pub theta_dir: f64,
    /// Partial sector angular range in degrees `(lo, hi)` when not a full 360-degree circle.
    pub sector_deg: Option<(f64, f64)>,
    /// Ordered screen-space angle range `(sa, sb)` with `sa <= sb` for partial sectors.
    pub sector_screen: Option<(f64, f64)>,
    /// Raw angular limits in degrees (`(0.0, 360.0)` for full circle).
    pub th_lo_deg: f64,
    pub th_hi_deg: f64,
    pub is_full_circle: bool,
    /// Directed screen angles `screen_angle(th_lo_rad)` and `screen_angle(th_hi_rad)`.
    pub ang_lo: f64,
    pub ang_hi: f64,
    /// Available inner box `[x, y, width, height]` (used by PDF layout).
    pub avail_rect: [f64; 4],
    pub mode: PolarFrameMode,
}

struct PolarAngleSetup {
    theta0_rad: f64,
    theta_dir: f64,
    sector_deg: Option<(f64, f64)>,
    sector_screen: Option<(f64, f64)>,
    th_lo_deg: f64,
    th_hi_deg: f64,
    is_full_circle: bool,
    ang_lo: f64,
    ang_hi: f64,
}

fn resolve_angles(polar: &PolarConfig, full_eps: f64, check_finite: bool) -> PolarAngleSetup {
    let theta0_rad = if !check_finite || polar.theta0_deg.is_finite() {
        polar.theta0_deg.to_radians()
    } else {
        0.0
    };
    let theta_dir = if (!check_finite || polar.theta_dir.is_finite()) && polar.theta_dir < 0.0 {
        -1.0
    } else {
        1.0
    };
    let (th_lo_deg, th_hi_deg, is_full_circle) = match polar.thetalim {
        Some((a, b)) if a.is_finite() && b.is_finite() && (b - a).abs() > 1e-6 => {
            let (lo, hi) = (a.min(b), a.max(b));
            (lo, hi, (hi - lo) >= 360.0 - full_eps)
        }
        _ => (0.0, 360.0, true),
    };
    let sector_deg = (!is_full_circle).then_some((th_lo_deg, th_hi_deg));
    let ang_lo = theta0_rad + theta_dir * th_lo_deg.to_radians();
    let ang_hi = theta0_rad + theta_dir * th_hi_deg.to_radians();
    let sector_screen = sector_deg.map(|_| (ang_lo.min(ang_hi), ang_lo.max(ang_hi)));
    PolarAngleSetup {
        theta0_rad,
        theta_dir,
        sector_deg,
        sector_screen,
        th_lo_deg,
        th_hi_deg,
        is_full_circle,
        ang_lo,
        ang_hi,
    }
}

impl PolarFrame {
    fn assemble(
        center: (f64, f64),
        radii: (f64, f64, f64),
        r_vals: (f64, f64, f64, f64, bool),
        ang: PolarAngleSetup,
        avail_rect: [f64; 4],
        mode: PolarFrameMode,
    ) -> Self {
        Self {
            cx: center.0,
            cy: center.1,
            radius: radii.0,
            inner_r: radii.1,
            r_inner_frac: radii.2,
            r_min: r_vals.0,
            r_max: r_vals.1,
            r_origin: r_vals.2,
            r_span: r_vals.3,
            r_scale_log: r_vals.4,
            theta0_rad: ang.theta0_rad,
            theta_dir: ang.theta_dir,
            sector_deg: ang.sector_deg,
            sector_screen: ang.sector_screen,
            th_lo_deg: ang.th_lo_deg,
            th_hi_deg: ang.th_hi_deg,
            is_full_circle: ang.is_full_circle,
            ang_lo: ang.ang_lo,
            ang_hi: ang.ang_hi,
            avail_rect,
            mode,
        }
    }

    /// Construct the shared SVG / CPU-direct polar frame from `plot_box = [x, y, w, h]`.
    pub fn from_axes_svg(plot_box: [f64; 4], y_bounds: (f64, f64), ax: &AxesSpec) -> Self {
        let [px, py, pw, ph] = plot_box;
        let min_dim = pw.min(ph);
        let radius = (0.5 * min_dim - (min_dim * 0.14).clamp(12.0, 20.0)).max(8.0);
        let (r_min, r_max) = y_bounds;
        let polar = &ax.config.polar;
        let r_origin = polar
            .r0
            .filter(|v| v.is_finite())
            .map(|r0| r0.min(r_min))
            .unwrap_or(r_min);
        let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
        let inner_r = if r_origin < r_min {
            polar_r_to_radius(r_min, r_origin, r_min, r_max, r_scale_log, radius)
                .unwrap_or(0.0)
                .clamp(0.0, (radius - 1.0).max(0.0))
        } else {
            0.0
        };
        let r_span = (r_max - r_origin).abs().max(1e-12);
        let r_inner_frac = if radius > 0.0 { inner_r / radius } else { 0.0 };
        Self::assemble(
            (px + 0.5 * pw, py + 0.5 * ph),
            (radius, inner_r, r_inner_frac),
            (r_min, r_max, r_origin, r_span, r_scale_log),
            resolve_angles(polar, 1e-6, true),
            plot_box,
            PolarFrameMode::SvgCpu,
        )
    }

    /// Construct the WGPU polar frame from `plot_box = [x, y, w, h]`.
    pub fn from_axes_wgpu(plot_box: [f64; 4], y_bounds: (f64, f64), ax: &AxesSpec) -> Self {
        let [px, py, pw, ph] = plot_box;
        let polar = &ax.config.polar;
        let min_dim = pw.min(ph);
        let outer_r = (0.5 * min_dim - (min_dim * 0.14).clamp(12.0, 20.0)).max(8.0);
        let (mut r_min, r_max) = y_bounds;
        let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
        if r_scale_log && r_min <= 0.0 {
            let min_pos = scan_min_positive_polar_r(&ax.series);
            let fallback = if min_pos.is_finite() {
                min_pos
            } else {
                (r_max.abs() * 1e-2).max(1e-6)
            };
            r_min = fallback.min(r_max * 0.5).max(1e-12);
        }
        let r_origin = match polar.r0.filter(|v| v.is_finite()) {
            Some(r0) if r0 < r_min && (!r_scale_log || r0 > 0.0) => r0,
            _ => r_min,
        };
        let r_span = if r_scale_log {
            (r_max.max(r_origin * (1.0 + 1e-9)).ln() - r_origin.ln()).max(1e-12)
        } else {
            (r_max - r_origin).max(1e-12)
        };
        let inner_r = if r_origin < r_min {
            let frac = if r_scale_log {
                (r_min.ln() - r_origin.ln()) / r_span
            } else {
                (r_min - r_origin) / r_span
            };
            frac.clamp(0.0, 0.92) * outer_r
        } else {
            0.0
        };
        let r_inner_frac = if outer_r > 0.0 {
            inner_r / outer_r
        } else {
            0.0
        };
        Self::assemble(
            (px + 0.5 * pw, py + 0.5 * ph),
            (outer_r, inner_r, r_inner_frac),
            (r_min, r_max, r_origin, r_span, r_scale_log),
            resolve_angles(polar, 1e-5, true),
            plot_box,
            PolarFrameMode::Wgpu,
        )
    }

    /// Construct the PDF polar frame from `plot_box = [x, y, w, h]`.
    pub fn from_axes_pdf(
        plot_box: [f64; 4],
        y_bounds: (f64, f64),
        ax: &AxesSpec,
        theme: &Theme,
    ) -> Self {
        let [px, py, pw, ph] = plot_box;
        let polar = &ax.config.polar;
        let ang = resolve_angles(polar, 1e-6, false);
        let to_canvas = |th: f64| ang.theta0_rad + ang.theta_dir * th;

        let r_bound_min = y_bounds.0;
        let mut r_max = y_bounds.1;
        let r_origin = if polar.r_scale_log {
            let cand = polar
                .r0
                .filter(|v| v.is_finite() && *v > 0.0 && *v <= r_bound_min.max(1e-12))
                .unwrap_or(r_bound_min);
            if cand > 0.0 && cand.is_finite() {
                cand
            } else {
                (r_max.abs() * 1e-3).max(1e-6)
            }
        } else {
            polar
                .r0
                .filter(|v| v.is_finite() && *v <= r_bound_min)
                .unwrap_or(r_bound_min)
        };
        if polar.r_scale_log && (!r_max.is_finite() || r_max <= r_origin) {
            r_max = r_origin * 10.0;
        }
        let r_inner_frac = if r_origin < r_bound_min {
            pdf_r_frac(r_bound_min, r_origin, r_max, polar.r_scale_log)
                .unwrap_or(0.0)
                .clamp(0.0, 0.92)
        } else {
            0.0
        };

        let inset = (theme.tick_label_size * 2.5).min(0.18 * pw.min(ph));
        let has_theta_label = polar
            .theta_label
            .as_deref()
            .map(str::trim)
            .is_some_and(|s| !s.is_empty());
        let bot_extra = if has_theta_label {
            (theme.label_size + theme.label_pad * 0.6).min(0.12 * ph)
        } else {
            0.0
        };
        let avail = [
            px + inset,
            py + inset,
            (pw - 2.0 * inset).max(8.0),
            (ph - 2.0 * inset - bot_extra).max(8.0),
        ];
        let (avail_cx, avail_cy) = (avail[0] + 0.5 * avail[2], avail[1] + 0.5 * avail[3]);

        let (cx, cy, r_outer) = if ang.is_full_circle {
            (avail_cx, avail_cy, 0.5 * avail[2].min(avail[3]).max(16.0))
        } else {
            let init = if r_inner_frac <= 1e-6 {
                0.0
            } else {
                f64::INFINITY
            };
            let (mut ux_min, mut ux_max) = (
                init,
                if r_inner_frac <= 1e-6 {
                    0.0
                } else {
                    f64::NEG_INFINITY
                },
            );
            let (mut vy_min, mut vy_max) = (ux_min, ux_max);
            for k in 0..=72usize {
                let deg = ang.th_lo_deg + (ang.th_hi_deg - ang.th_lo_deg) * (k as f64 / 72.0);
                let (sa, ca) = to_canvas(deg.to_radians()).sin_cos();
                ux_min = ux_min.min(ca);
                ux_max = ux_max.max(ca);
                vy_min = vy_min.min(-sa);
                vy_max = vy_max.max(-sa);
                if r_inner_frac > 1e-6 {
                    ux_min = ux_min.min(r_inner_frac * ca);
                    ux_max = ux_max.max(r_inner_frac * ca);
                    vy_min = vy_min.min(-r_inner_frac * sa);
                    vy_max = vy_max.max(-r_inner_frac * sa);
                }
            }
            let r = (avail[2] / (ux_max - ux_min).max(0.15))
                .min(avail[3] / (vy_max - vy_min).max(0.15))
                .max(8.0);
            (
                avail_cx - 0.5 * (ux_min + ux_max) * r,
                avail_cy - 0.5 * (vy_min + vy_max) * r,
                r,
            )
        };
        let r_span = (r_max - r_origin).abs().max(1e-12);
        Self::assemble(
            (cx, cy),
            (r_outer, r_inner_frac * r_outer, r_inner_frac),
            (r_bound_min, r_max, r_origin, r_span, polar.r_scale_log),
            ang,
            avail,
            PolarFrameMode::Pdf,
        )
    }

    /// Convert a data angle `theta_rad` to screen-space angle (counter-clockwise from +x).
    #[inline]
    pub fn screen_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    /// Lower radial bound for logarithmic polar plots (SVG / CPU-direct formula).
    #[inline]
    pub fn log_lo(&self) -> f64 {
        polar_log_lo(self.r_origin, self.r_min, self.r_max)
    }

    /// Normalized radial fraction in `[0, ...)` matching PDF's exact formula.
    #[inline]
    pub fn r_frac(&self, r: f64) -> Option<f64> {
        match self.mode {
            PolarFrameMode::Pdf => pdf_r_frac(r, self.r_origin, self.r_max, self.r_scale_log),
            _ => Some(self.r_to_px(r)? / self.radius.max(1e-12)),
        }
    }

    /// Convert data radius `r` into screen points/pixels in `[0, radius]`.
    #[inline]
    pub fn r_to_px(&self, r: f64) -> Option<f64> {
        match self.mode {
            PolarFrameMode::SvgCpu => polar_r_to_radius(
                r,
                self.r_origin,
                self.r_min,
                self.r_max,
                self.r_scale_log,
                self.radius,
            ),
            PolarFrameMode::Pdf => Some(self.r_frac(r)? * self.radius),
            PolarFrameMode::Wgpu => {
                if !r.is_finite() || self.radius <= 0.0 || (self.r_scale_log && r <= 0.0) {
                    return None;
                }
                let num = if self.r_scale_log {
                    r.ln() - self.r_origin.ln()
                } else {
                    r - self.r_origin
                };
                let rad_pt = (num / self.r_span) * self.radius;
                rad_pt.is_finite().then_some(rad_pt)
            }
        }
    }

    /// Map polar data coordinates `(theta_rad, r)` into screen points `(px, py)`.
    #[inline]
    pub fn map_point(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() {
            return None;
        }
        match self.mode {
            PolarFrameMode::Wgpu => {
                let rad_pt = self.r_to_px(r)?;
                if rad_pt < self.inner_r - 1e-6 {
                    return None;
                }
                let rad_pt = rad_pt.max(0.0);
                let (sin_t, cos_t) = self.screen_angle(theta_rad).sin_cos();
                Some((self.cx + rad_pt * cos_t, self.cy - rad_pt * sin_t))
            }
            PolarFrameMode::SvgCpu | PolarFrameMode::Pdf => {
                let pr = self.r_to_px(r)?;
                let ang = self.screen_angle(theta_rad);
                let (px, py) = (self.cx + pr * ang.cos(), self.cy - pr * ang.sin());
                (px.is_finite() && py.is_finite()).then_some((px, py))
            }
        }
    }

    /// Whether `theta_rad` falls within the active angular sector (enforced on WGPU).
    #[inline]
    pub fn theta_in_sector(&self, theta_rad: f64) -> bool {
        if self.mode != PolarFrameMode::Wgpu || self.is_full_circle {
            return true;
        }
        theta_in_sector_rad(
            theta_rad,
            self.th_lo_deg.to_radians(),
            self.th_hi_deg.to_radians(),
        )
    }

    /// Sample `steps + 1` screen-space `(px, py)` points along a constant-radius arc spanning
    /// `[th_lo_deg, th_hi_deg]`.
    pub fn sample_arc_pts(&self, r_px: f64, steps: usize) -> Vec<(f64, f64)> {
        let n = steps.max(8);
        let mut pts = Vec::with_capacity(n + 1);
        let a0 = self.th_lo_deg.to_radians();
        let a1 = self.th_hi_deg.to_radians();
        for k in 0..=n {
            let ang = self.screen_angle(a0 + (a1 - a0) * (k as f64 / n as f64));
            pts.push((self.cx + r_px * ang.cos(), self.cy - r_px * ang.sin()));
        }
        pts
    }

    /// Fallback baseline radius when a whisker or stem baseline falls outside the radial domain.
    #[inline]
    pub fn r_fallback(&self) -> f64 {
        match self.mode {
            PolarFrameMode::SvgCpu if self.r_scale_log => self.log_lo(),
            PolarFrameMode::SvgCpu | PolarFrameMode::Pdf => self.r_origin,
            PolarFrameMode::Wgpu => self.r_min,
        }
    }
}

#[inline]
fn pdf_r_frac(r: f64, r_origin: f64, r_max: f64, r_scale_log: bool) -> Option<f64> {
    if !r.is_finite() {
        return None;
    }
    if r_scale_log {
        if r <= 0.0 {
            return None;
        }
        let span = (r_max.ln() - r_origin.ln()).max(1e-12);
        Some(((r.ln() - r_origin.ln()) / span).max(0.0))
    } else {
        let span = (r_max - r_origin).abs().max(1e-12);
        Some(((r - r_origin) / span).max(0.0))
    }
}

/// Check if `theta_rad` lies inside `[th_lo_rad, th_hi_rad]` modulo `2*pi`.
#[inline]
pub fn theta_in_sector_rad(theta_rad: f64, th_lo_rad: f64, th_hi_rad: f64) -> bool {
    if !theta_rad.is_finite() {
        return false;
    }
    if th_hi_rad - th_lo_rad >= TAU - 1e-5 {
        return true;
    }
    let eps = 1e-6;
    if theta_rad >= th_lo_rad - eps && theta_rad <= th_hi_rad + eps {
        return true;
    }
    let wrapped = theta_rad + ((th_lo_rad - theta_rad) / TAU).ceil() * TAU;
    wrapped >= th_lo_rad - eps && wrapped <= th_hi_rad + eps
}

fn scan_min_positive_polar_r(series: &[SeriesSpec]) -> f64 {
    let mut min_pos = f64::INFINITY;
    let scan = |vals: &[f64], acc: &mut f64| {
        for &v in vals {
            if v.is_finite() && v > 0.0 {
                *acc = acc.min(v);
            }
        }
    };
    for s in series {
        match s {
            SeriesSpec::Line { y, .. }
            | SeriesSpec::Scatter { y, .. }
            | SeriesSpec::ErrorBar { y, .. }
            | SeriesSpec::Stem { y, .. }
            | SeriesSpec::Contour { y, .. }
            | SeriesSpec::Quiver { y, .. } => scan(y, &mut min_pos),
            SeriesSpec::FillBetween { y1, y2, .. } => {
                scan(y1, &mut min_pos);
                scan(y2, &mut min_pos);
            }
            SeriesSpec::Bar {
                heights, bottoms, ..
            } => {
                for (i, &h) in heights.iter().enumerate() {
                    let b = bottoms
                        .as_deref()
                        .and_then(|bs| bs.get(i).copied())
                        .unwrap_or(0.0);
                    if b.is_finite() && b > 0.0 {
                        min_pos = min_pos.min(b);
                    }
                    let top = b + h;
                    if top.is_finite() && top > 0.0 {
                        min_pos = min_pos.min(top);
                    }
                }
            }
            _ => {}
        }
    }
    min_pos
}
