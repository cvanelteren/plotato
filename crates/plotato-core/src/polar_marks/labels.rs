//! Shared polar radial tick, angular tick, and axis title label placement helpers.

use crate::{AxesSpec, FormatterSpec, ScaleKind, Tick, format_tick_with_spec};
use plotato_style::{Color, TextAlign, Theme, estimate_text_size};

use super::frame::{PolarFrame, PolarFrameMode};
use super::grid::{PolarAccentColors, format_polar_deg_label};

/// Positioned polar text label produced by shared layout helpers.
#[derive(Clone, Debug)]
pub struct PolarTextItem {
    pub text: String,
    pub x: f64,
    pub y: f64,
    pub font_size: f64,
    pub color: Color,
    pub align: TextAlign,
    pub rotation_deg: f64,
}

impl PolarTextItem {
    #[inline]
    fn new(
        text: String,
        x: f64,
        y: f64,
        font_size: f64,
        color: Color,
        align: TextAlign,
        rot: f64,
    ) -> Self {
        Self {
            text,
            x,
            y,
            font_size,
            color,
            align,
            rotation_deg: rot,
        }
    }
}

#[inline]
fn horiz_align(cos_a: f64, thresh: f64) -> TextAlign {
    if cos_a > thresh {
        TextAlign::Left
    } else if cos_a < -thresh {
        TextAlign::Right
    } else {
        TextAlign::Center
    }
}

fn partial_radial_offset(
    is_partial: bool,
    dir_sign: f64,
    angle: f64,
) -> (f64, f64, TextAlign, f64) {
    if is_partial {
        let (nx, ny) = (dir_sign * angle.sin(), dir_sign * angle.cos());
        (nx, ny, horiz_align(nx, 0.3), 5.5)
    } else {
        (0.0, 0.0, TextAlign::Center, 0.0)
    }
}

#[derive(Default)]
struct RadialThinState {
    last_r: Option<f64>,
    boxes: Vec<(f64, f64, f64, f64)>,
}

impl RadialThinState {
    fn collides(
        &mut self,
        pr: f64,
        min_r_sep: f64,
        label: &str,
        fs: f64,
        lx: f64,
        ly: f64,
    ) -> bool {
        if self
            .last_r
            .is_some_and(|prev| (pr - prev).abs() < min_r_sep)
        {
            return true;
        }
        let (tw, th) = estimate_text_size(label, fs, false);
        let (x0, y0, x1, y1) = (lx - 0.5 * tw, ly - 0.5 * th, lx + 0.5 * tw, ly + 0.5 * th);
        if self.boxes.iter().any(|&(ox0, oy0, ox1, oy1)| {
            x0 < ox1 + 2.0 && x1 + 2.0 > ox0 && y0 < oy1 + 1.5 && y1 + 1.5 > oy0
        }) {
            return true;
        }
        self.boxes.push((x0, y0, x1, y1));
        self.last_r = Some(pr);
        false
    }
}

fn collect_thinned_radial_labels<'a>(
    frame: &PolarFrame,
    label_angle: f64,
    dir_sign: f64,
    r_fs: f64,
    y_shift: f64,
    r_tick_col: Color,
    entries: impl Iterator<Item = (f64, &'a str)>,
) -> Vec<PolarTextItem> {
    let is_partial = !frame.is_full_circle;
    let (ext_nx, ext_ny, r_align, ext_pad) =
        partial_radial_offset(is_partial, dir_sign, label_angle);
    let thin_radial = frame.radius < 55.0;
    let min_r_sep = (r_fs * 1.45).max(11.5);
    let mut thin_state = RadialThinState::default();
    let mut out = Vec::new();
    for (pr, lbl) in entries {
        let lx = frame.cx + pr * label_angle.cos() + ext_nx * ext_pad;
        let ly = frame.cy - pr * label_angle.sin() + ext_ny * ext_pad + y_shift;
        if thin_radial && thin_state.collides(pr, min_r_sep, lbl, r_fs, lx, ly) {
            continue;
        }
        out.push(PolarTextItem::new(
            lbl.to_string(),
            lx,
            ly,
            r_fs,
            r_tick_col,
            r_align,
            0.0,
        ));
    }
    out
}

/// Compute radial tick label positions and collision-thinned entries for SVG, CPU-direct, and WGPU.
pub fn compute_polar_radial_labels(
    frame: &PolarFrame,
    ax: &AxesSpec,
    theme: &Theme,
    r_ticks: &[Tick],
    step_deg: f64,
    r_tick_col: Color,
) -> Vec<PolarTextItem> {
    let polar = &ax.config.polar;
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let is_partial = !frame.is_full_circle;

    match frame.mode {
        PolarFrameMode::SvgCpu => {
            let r_pos_deg = frame.sector_deg.map_or(polar.r_label_pos_deg, |(t0, _)| t0);
            let label_angle = frame.screen_angle(r_pos_deg.to_radians());
            let r_fs = (theme.tick_label_size * 0.92).max(6.0);
            let min_pr = if is_partial && frame.inner_r > 0.5 {
                frame.inner_r - 0.5
            } else {
                frame.inner_r + 2.0
            };
            let entries = r_ticks.iter().filter_map(|t| {
                if t.label.is_empty() {
                    return None;
                }
                let pr = frame.r_to_px(t.value)?;
                (pr >= min_pr && pr <= frame.radius + 0.5).then_some((pr, t.label.as_str()))
            });
            collect_thinned_radial_labels(
                frame,
                label_angle,
                dir_sign,
                r_fs,
                0.0,
                r_tick_col,
                entries,
            )
        }
        PolarFrameMode::Wgpu => {
            let r_label_pos = if is_partial {
                frame.th_lo_deg
            } else if polar.r_label_pos_deg.is_finite() {
                polar.r_label_pos_deg
            } else {
                22.5
            };
            let r_label_ang = frame.screen_angle(r_label_pos.to_radians());
            let (rsa, rca) = r_label_ang.sin_cos();
            let (ext_nx, ext_ny, r_align, ext_pad) =
                partial_radial_offset(is_partial, dir_sign, r_label_ang);
            let r_fs = (theme.tick_label_size * 0.92).max(6.5);
            let min_dr_px = if frame.radius < 55.0 { r_fs * 1.4 } else { 0.0 };
            let near_spoke = frame.is_full_circle
                && ((r_label_pos / step_deg).round() * step_deg - r_label_pos).abs() < 10.0;
            let min_rr = if frame.inner_r > 0.5 {
                frame.inner_r - 0.5
            } else {
                4.0
            };
            let max_rr = if near_spoke {
                frame.radius - 2.0
            } else {
                frame.radius + 0.5
            };
            let mut last_r_px: Option<f64> = None;
            let mut out = Vec::new();
            for t in r_ticks {
                if t.label.is_empty()
                    || t.value < frame.r_min - 1e-9
                    || t.value > frame.r_max + 1e-9
                {
                    continue;
                }
                let Some(rr) = frame.r_to_px(t.value) else {
                    continue;
                };
                if rr < min_rr || rr > max_rr {
                    continue;
                }
                if last_r_px.is_some_and(|prev| min_dr_px > 0.0 && (rr - prev).abs() < min_dr_px) {
                    continue;
                }
                last_r_px = Some(rr);
                out.push(PolarTextItem::new(
                    t.label.clone(),
                    frame.cx + rr * rca + ext_nx * ext_pad,
                    frame.cy - rr * rsa + ext_ny * ext_pad,
                    r_fs,
                    r_tick_col,
                    r_align,
                    0.0,
                ));
            }
            out
        }
        PolarFrameMode::Pdf => Vec::new(),
    }
}

/// Compute radial tick label positions and collision-thinned entries for PDF polar axes.
pub fn compute_polar_radial_labels_pdf(
    frame: &PolarFrame,
    ax: &AxesSpec,
    theme: &Theme,
    ring_vals: &[(f64, String)],
    r_tick_col: Color,
) -> Vec<PolarTextItem> {
    let polar = &ax.config.polar;
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let is_partial = !frame.is_full_circle;
    let r_lbl_ang = frame.screen_angle(
        if is_partial {
            frame.th_lo_deg
        } else {
            polar.r_label_pos_deg
        }
        .to_radians(),
    );
    let min_frac = if is_partial && frame.r_inner_frac > 0.01 {
        frame.r_inner_frac - 0.01
    } else {
        frame.r_inner_frac + 0.05
    };
    let entries = ring_vals.iter().filter_map(|(val, lbl)| {
        if lbl.is_empty() {
            return None;
        }
        let frac = frame.r_frac(*val)?;
        (frac >= min_frac && frac <= 1.0 + 1e-6).then_some((frac * frame.radius, lbl.as_str()))
    });
    collect_thinned_radial_labels(
        frame,
        r_lbl_ang,
        dir_sign,
        theme.tick_label_size * 0.9,
        if frame.is_full_circle { -2.0 } else { 0.0 },
        r_tick_col,
        entries,
    )
}

/// Compute outer angular (theta) tick labels for any polar backend mode.
pub fn compute_polar_theta_labels(
    frame: &PolarFrame,
    ax: &AxesSpec,
    theme: &Theme,
    step_deg: f64,
    spoke_degs: &[f64],
    theta_tick_col: Color,
) -> Vec<PolarTextItem> {
    let mut out = Vec::with_capacity(spoke_degs.len());
    for (idx, &deg) in spoke_degs.iter().enumerate() {
        let lbl = match frame.mode {
            PolarFrameMode::SvgCpu => match ax.config.x_formatter.as_ref() {
                Some(FormatterSpec::Null) => continue,
                Some(fmt) => format_tick_with_spec(deg, &ScaleKind::Linear, step_deg, fmt, idx),
                None if (deg - deg.round()).abs() < 1e-6 => format!("{}°", deg.round() as i64),
                None => format!("{deg:.1}°"),
            },
            PolarFrameMode::Wgpu => {
                if (deg - deg.round()).abs() < 1e-6 {
                    format!("{}°", deg.round() as i64)
                } else {
                    format!("{deg:.1}°")
                }
            }
            PolarFrameMode::Pdf => format_polar_deg_label(deg, ax.config.x_formatter.as_ref()),
        };
        if lbl.is_empty() {
            continue;
        }
        let rad = frame.screen_angle(deg.to_radians());
        let (sin_a, cos_a) = match frame.mode {
            PolarFrameMode::Wgpu => rad.sin_cos(),
            _ => (rad.sin(), rad.cos()),
        };
        let (r_lbl, ly_shift, thresh) = match frame.mode {
            PolarFrameMode::SvgCpu => {
                let (_, th) = estimate_text_size(&lbl, theme.tick_label_size, false);
                let shift = if sin_a.abs() > 0.7 {
                    -sin_a.signum() * 0.35 * th
                } else {
                    0.0
                };
                (frame.radius + 4.0, shift, 0.25)
            }
            PolarFrameMode::Wgpu => (frame.radius + theme.tick_major_pad + 3.5, 0.0, 0.3),
            PolarFrameMode::Pdf => (
                frame.radius + theme.tick_major_pad + 3.0,
                -0.32 * theme.tick_label_size * sin_a,
                0.35,
            ),
        };
        out.push(PolarTextItem::new(
            lbl,
            frame.cx + r_lbl * cos_a,
            frame.cy - r_lbl * sin_a + ly_shift,
            theme.tick_label_size,
            theta_tick_col,
            horiz_align(cos_a, thresh),
            0.0,
        ));
    }
    out
}

/// Compute optional `(r_label, theta_label)` positions for a polar axes frame.
pub fn compute_polar_axis_titles(
    frame: &PolarFrame,
    ax: &AxesSpec,
    theme: &Theme,
    plot_box: [f64; 4],
    outer_box: [f64; 4],
    colors: &PolarAccentColors,
) -> (Option<PolarTextItem>, Option<PolarTextItem>) {
    let polar = &ax.config.polar;
    let r_text = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let t_text = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    match frame.mode {
        PolarFrameMode::SvgCpu => {
            let ang = frame.screen_angle(
                frame
                    .sector_deg
                    .map_or(polar.r_label_pos_deg, |(t0, _)| t0)
                    .to_radians(),
            );
            let r_item = r_text.map(|rlbl| {
                let r_mid = (0.55 * (frame.inner_r + frame.radius))
                    .clamp(frame.inner_r + 4.0, frame.radius - 4.0);
                let perp = (theme.tick_label_size + 4.0).min(14.0);
                PolarTextItem::new(
                    rlbl.to_string(),
                    frame.cx + r_mid * ang.cos() - perp * ang.sin(),
                    frame.cy - r_mid * ang.sin() - perp * ang.cos(),
                    theme.label_size,
                    colors.r_label,
                    TextAlign::Center,
                    0.0,
                )
            });
            let t_item = t_text.map(|tlbl| {
                let (lx, ly) = if let Some((sa, sb)) = frame.sector_screen {
                    let mid = 0.5 * (sa + sb);
                    let r_pos = frame.radius + theme.tick_label_size + 12.0;
                    (frame.cx + r_pos * mid.cos(), frame.cy - r_pos * mid.sin())
                } else {
                    (
                        frame.cx,
                        (frame.cy + frame.radius + theme.tick_label_size + 12.0)
                            .min(outer_box[1] + outer_box[3] - 4.0),
                    )
                };
                PolarTextItem::new(
                    tlbl.to_string(),
                    lx,
                    ly,
                    theme.label_size,
                    colors.theta_label,
                    TextAlign::Center,
                    0.0,
                )
            });
            (r_item, t_item)
        }
        PolarFrameMode::Wgpu => {
            let r_pos = if !frame.is_full_circle {
                frame.th_lo_deg
            } else if polar.r_label_pos_deg.is_finite() {
                polar.r_label_pos_deg
            } else {
                22.5
            };
            let ang = frame.screen_angle(r_pos.to_radians());
            let (rsa, rca) = ang.sin_cos();
            let r_item = r_text.map(|rl| {
                let r_mid = 0.5 * (frame.inner_r + frame.radius);
                let perp = (theme.tick_label_size * 0.8 + 5.0).max(10.0);
                let rot = if rca >= 0.0 {
                    -ang.to_degrees()
                } else {
                    180.0 - ang.to_degrees()
                };
                PolarTextItem::new(
                    rl.to_string(),
                    frame.cx + r_mid * rca - perp * rsa,
                    frame.cy - r_mid * rsa - perp * rca,
                    theme.label_size,
                    colors.r_label,
                    TextAlign::Center,
                    rot,
                )
            });
            let t_item = t_text.map(|tl| {
                PolarTextItem::new(
                    tl.to_string(),
                    frame.cx,
                    (frame.cy - frame.radius - theme.tick_major_pad - theme.tick_label_size - 7.0)
                        .max(plot_box[1] + 4.0),
                    theme.label_size,
                    colors.theta_label,
                    TextAlign::Center,
                    0.0,
                )
            });
            (r_item, t_item)
        }
        PolarFrameMode::Pdf => {
            let ang = frame.screen_angle(
                if !frame.is_full_circle {
                    frame.th_lo_deg
                } else {
                    polar.r_label_pos_deg
                }
                .to_radians(),
            );
            let r_item = r_text.map(|rlbl| {
                let mid_r = 0.5 * (frame.inner_r + frame.radius);
                let (ux, uy) = (ang.cos(), -ang.sin());
                let perp = theme.tick_label_size * 1.15;
                let mut rot = ((-ang.to_degrees() + 180.0).rem_euclid(360.0)) - 180.0;
                if rot > 90.0 {
                    rot -= 180.0;
                } else if rot <= -90.0 {
                    rot += 180.0;
                }
                PolarTextItem::new(
                    rlbl.to_string(),
                    frame.cx + mid_r * ux + perp * (-uy),
                    frame.cy + mid_r * uy + perp * ux,
                    theme.label_size,
                    colors.r_label,
                    TextAlign::Center,
                    rot,
                )
            });
            let t_item = t_text.map(|tlbl| {
                let ty = (plot_box[1] + plot_box[3] - 0.45 * theme.label_size).max(
                    frame.avail_rect[1]
                        + frame.avail_rect[3]
                        + theme.tick_major_pad
                        + 3.0
                        + theme.tick_label_size,
                );
                PolarTextItem::new(
                    tlbl.to_string(),
                    plot_box[0] + 0.5 * plot_box[2],
                    ty,
                    theme.label_size,
                    colors.theta_label,
                    TextAlign::Center,
                    0.0,
                )
            });
            (r_item, t_item)
        }
    }
}
