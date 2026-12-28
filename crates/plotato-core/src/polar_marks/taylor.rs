//! Shared Taylor diagram geometry, clipping, correlation-spoke generation, and tick formatting.

use std::f64::consts::TAU;

/// Angular tick unit mode for Taylor diagrams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaylorThetaUnit {
    Corr,
    Deg,
    Rad,
}

impl TaylorThetaUnit {
    /// Parse an optional unit label (`"deg"`, `"rad"`, or correlation default).
    pub fn from_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("deg" | "degree" | "degrees") => Self::Deg,
            Some("rad" | "radian" | "radians") => Self::Rad,
            _ => Self::Corr,
        }
    }
}

/// Format a correlation value in `[-1, 1]` with configurable rounding tolerance.
pub fn format_taylor_corr_val(r: f64, tol: f64) -> String {
    if r.abs() < 1e-9 {
        "0.0".to_string()
    } else if (r * 10.0 - (r * 10.0).round()).abs() < tol {
        format!("{r:.1}")
    } else if (r * 100.0 - (r * 100.0).round()).abs() < tol {
        format!("{r:.2}")
    } else {
        let s = format!("{r:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Format a Taylor outer-arc tick label matching SVG's exact formatting.
pub fn format_taylor_theta_tick_svg(
    theta_rad: f64,
    corr_val: f64,
    theta_unit: Option<&str>,
) -> String {
    match TaylorThetaUnit::from_opt(theta_unit) {
        TaylorThetaUnit::Deg => {
            let deg = theta_rad.to_degrees();
            if (deg - deg.round()).abs() < 0.05 {
                format!("{}°", deg.round() as i64)
            } else {
                format!("{deg:.1}°")
            }
        }
        TaylorThetaUnit::Rad => {
            if theta_rad.abs() < 1e-6 {
                "0".to_string()
            } else {
                format!("{theta_rad:.2}")
            }
        }
        TaylorThetaUnit::Corr => format_taylor_corr_val(corr_val, 1e-6),
    }
}

/// Format a Taylor outer-arc tick label matching PDF's exact formatting.
pub fn format_taylor_angle_tick_pdf(theta: f64, unit: TaylorThetaUnit) -> String {
    match unit {
        TaylorThetaUnit::Corr => format_taylor_corr_val(theta.cos(), 1e-5),
        TaylorThetaUnit::Deg => {
            let deg = theta.to_degrees();
            if (deg - deg.round()).abs() < 0.05 {
                format!("{}°", deg.round() as i64)
            } else {
                format!("{deg:.1}°")
            }
        }
        TaylorThetaUnit::Rad => {
            if theta.abs() < 1e-6 {
                "0.0".to_string()
            } else {
                format!("{theta:.2}")
            }
        }
    }
}

/// Format a Taylor outer-arc tick label matching WGPU's exact formatting.
pub fn format_taylor_tick_wgpu(theta: f64, c: f64, unit_kind: Option<&str>) -> String {
    match unit_kind {
        Some("deg") => format!("{:.0}°", theta.to_degrees()),
        Some("rad") => format!("{theta:.2}"),
        _ => {
            if c.abs() < 1e-9 {
                "0.0".to_string()
            } else if (c * 100.0 - (c * 100.0).round()).abs() < 1e-6
                && (c * 10.0 - (c * 10.0).round()).abs() > 1e-6
            {
                format!("{c:.2}")
            } else {
                format!("{c:.1}")
            }
        }
    }
}

/// Compute SVG Taylor diagram inner rect `[x, y, w, h]`, origin `(ox, oy)`, and `radius`.
pub fn taylor_diagram_geometry(pb: [f64; 4], quadrant: u8) -> ([f64; 4], f64, f64, f64) {
    let [pb_x, pb_y, pb_w, pb_h] = pb;
    let (pb_bottom, pb_cx, pb_cy) = (pb_y + pb_h, pb_x + 0.5 * pb_w, pb_y + 0.5 * pb_h);
    if quadrant == 2 {
        let pad_x = (pb_w * 0.05).clamp(10.0, 18.0);
        let pad_bottom = (pb_h * 0.07).clamp(10.0, 16.0);
        let pad_top = (pb_h * 0.07).clamp(10.0, 18.0);
        let radius = ((pb_w - 2.0 * pad_x) * 0.5)
            .min(pb_h - pad_top - pad_bottom)
            .max(12.0);
        let avail_h = pb_h - pad_top - pad_bottom;
        let oy = pb_bottom - pad_bottom - 0.5 * (avail_h - radius).max(0.0);
        (
            [pb_cx - radius, oy - radius, 2.0 * radius, radius],
            pb_cx,
            oy,
            radius,
        )
    } else if quadrant >= 3 {
        let pad_x = (pb_w * 0.095).clamp(16.0, 26.0);
        let pad_y = (pb_h * 0.095).clamp(16.0, 26.0);
        let radius = (0.5 * (pb_w - 2.0 * pad_x).min(pb_h - 2.0 * pad_y)).max(12.0);
        (
            [pb_cx - radius, pb_cy - radius, 2.0 * radius, 2.0 * radius],
            pb_cx,
            pb_cy,
            radius,
        )
    } else {
        let pad_left = (pb_w * 0.095).clamp(18.0, 26.0);
        let pad_bottom = (pb_h * 0.065).clamp(12.0, 18.0);
        let pad_top = (pb_h * 0.055).clamp(10.0, 15.0);
        let pad_right = (pb_w * 0.095).clamp(18.0, 28.0);
        let avail_w = pb_w - pad_left - pad_right;
        let avail_h = pb_h - pad_top - pad_bottom;
        let radius = avail_w.min(avail_h).max(12.0);
        let ox = pb_x + pad_left + 0.5 * (avail_w - radius).max(0.0);
        let oy = pb_bottom - pad_bottom - 0.5 * (avail_h - radius).max(0.0);
        ([ox, oy - radius, radius, radius], ox, oy, radius)
    }
}

/// Compute WGPU Taylor diagram origin `(cx, cy)` and `outer_r` inside `plot_box = [x, y, w, h]`.
pub fn taylor_circle_geometry(pb: [f64; 4], quadrant: u8) -> (f64, f64, f64) {
    let [pb_x, pb_y, pb_w, pb_h] = pb;
    let (pb_bottom, pb_cx, pb_cy) = (pb_y + pb_h, pb_x + 0.5 * pb_w, pb_y + 0.5 * pb_h);
    if quadrant == 2 {
        let pad_x = (0.05 * pb_w).clamp(10.0, 18.0);
        let pad_top = (0.07 * pb_h).clamp(10.0, 18.0);
        let pad_bot = (0.07 * pb_h).clamp(10.0, 16.0);
        let avail_w = (pb_w - 2.0 * pad_x).max(10.0);
        let avail_h = (pb_h - pad_top - pad_bot).max(10.0);
        let outer_r = (0.5 * avail_w).min(avail_h);
        (
            pb_cx,
            pb_y + pad_top + outer_r + 0.5 * (avail_h - outer_r),
            outer_r,
        )
    } else if quadrant >= 3 {
        let pad_x = (0.07 * pb_w).clamp(12.0, 22.0);
        let pad_y = (0.07 * pb_h).clamp(12.0, 22.0);
        let outer_r = 0.5
            * (pb_w - 2.0 * pad_x)
                .max(10.0)
                .min((pb_h - 2.0 * pad_y).max(10.0));
        (pb_cx, pb_cy, outer_r)
    } else {
        let pad_left = (0.095 * pb_w).clamp(18.0, 26.0);
        let pad_right = (0.095 * pb_w).clamp(18.0, 28.0);
        let pad_top = (0.055 * pb_h).clamp(10.0, 15.0);
        let pad_bot = (0.065 * pb_h).clamp(12.0, 18.0);
        let avail_w = (pb_w - pad_left - pad_right).max(10.0);
        let avail_h = (pb_h - pad_top - pad_bot).max(10.0);
        let outer_r = avail_w.min(avail_h);
        let cx = pb_x + pad_left + 0.5 * (avail_w - outer_r);
        let cy = pb_bottom - pad_bot - 0.5 * (avail_h - outer_r);
        (cx, cy, outer_r)
    }
}

/// PDF Taylor diagram layout geometry.
#[derive(Clone, Copy, Debug)]
pub struct TaylorPdfGeom {
    pub ox: f64,
    pub oy: f64,
    pub r_outer: f64,
    pub taylor_box: [f64; 4],
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
}

/// Compute PDF Taylor diagram geometry for `quadrant` and `smax`.
pub fn taylor_pdf_geometry(
    pb: [f64; 4],
    quadrant: u8,
    smax: f64,
    tick_label_size: f64,
) -> TaylorPdfGeom {
    let [pb_x, pb_y, pb_w, pb_h] = pb;
    let (pb_bottom, pb_cx, pb_cy) = (pb_y + pb_h, pb_x + 0.5 * pb_w, pb_y + 0.5 * pb_h);
    let top_pad = (tick_label_size * 2.2).min(0.14 * pb_h);
    let right_pad = (tick_label_size * 2.8).min(0.16 * pb_w);
    let bot_pad = (tick_label_size * 1.6).min(0.12 * pb_h);
    match quadrant {
        1 => {
            let left_pad = (tick_label_size * 2.8).min(0.18 * pb_w);
            let r = (pb_w - left_pad - right_pad)
                .min(pb_h - top_pad - bot_pad)
                .max(8.0);
            let (ox, oy) = (pb_x + left_pad, pb_bottom - bot_pad);
            TaylorPdfGeom {
                ox,
                oy,
                r_outer: r,
                taylor_box: [ox, oy - r, r, r],
                x_bounds: (0.0, smax),
                y_bounds: (0.0, smax),
            }
        }
        2 => {
            let r = (0.5 * (pb_w - 2.0 * right_pad))
                .min(pb_h - top_pad - bot_pad)
                .max(8.0);
            let (ox, oy) = (pb_cx, pb_bottom - bot_pad);
            TaylorPdfGeom {
                ox,
                oy,
                r_outer: r,
                taylor_box: [ox - r, oy - r, 2.0 * r, r],
                x_bounds: (-smax, smax),
                y_bounds: (0.0, smax),
            }
        }
        _ => {
            let h_pad = (tick_label_size * 2.8).min(0.16 * pb_w);
            let v_pad = (tick_label_size * 2.2).min(0.16 * pb_h);
            let r = (0.5 * (pb_w - 2.0 * h_pad))
                .min(0.5 * (pb_h - 2.0 * v_pad))
                .max(8.0);
            TaylorPdfGeom {
                ox: pb_cx,
                oy: pb_cy,
                r_outer: r,
                taylor_box: [pb_cx - r, pb_cy - r, 2.0 * r, 2.0 * r],
                x_bounds: (-smax, smax),
                y_bounds: (-smax, smax),
            }
        }
    }
}

/// Build `(theta_rad, corr_val)` samples for SVG Taylor outer correlation spokes & ticks.
pub fn taylor_corr_samples_svg(
    q: u8,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
) -> Vec<(f64, f64)> {
    const CORR_Q1: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    const CORR_Q2: &[f64] = &[
        -0.99, -0.95, -0.9, -0.8, -0.7, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95,
        0.99,
    ];
    let is_deg_or_rad = matches!(
        TaylorThetaUnit::from_opt(theta_unit),
        TaylorThetaUnit::Deg | TaylorThetaUnit::Rad
    );
    let mut corr_samples = Vec::new();
    if !corr_ticks.is_empty() {
        for &r in corr_ticks {
            if !r.is_finite() || !(-1.0..=1.0).contains(&r) || (q == 1 && r < -1e-9) {
                continue;
            }
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if (q == 3 && (-1.0 + 1e-6..=1e-6).contains(&r)) || (q == 4 && r.abs() < 1.0 - 1e-6) {
                corr_samples.push((TAU - theta, r));
            }
        }
    } else if is_deg_or_rad {
        let degs: &[f64] = match q {
            1 => &[0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0],
            2 => &[0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
            3 => &[
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0,
            ],
            _ => &[
                0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 330.0,
            ],
        };
        for &deg in degs {
            let th = deg.to_radians();
            corr_samples.push((th, th.cos()));
        }
    } else {
        for &r in if q == 1 { CORR_Q1 } else { CORR_Q2 } {
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if (q == 3 && r <= 1e-6) || q == 4 {
                corr_samples.push((TAU - theta, r));
            }
        }
    }
    corr_samples
}

/// Build sorted outer-arc tick angles (radians) for PDF Taylor diagrams.
pub fn taylor_arc_thetas_pdf(
    q: u8,
    corr_ticks: &[f64],
    unit: TaylorThetaUnit,
    max_ang: f64,
) -> Vec<f64> {
    let push_corrs = |corrs: &[f64]| {
        let mut thetas = Vec::new();
        for &c in corrs {
            if !c.is_finite() {
                continue;
            }
            let th = c.clamp(-1.0, 1.0).acos();
            if th <= max_ang + 1e-6 {
                thetas.push(th);
            }
            if q >= 3 && c > -1.0 + 1e-6 && c < 1.0 - 1e-6 {
                let th2 = TAU - th;
                if th2 <= max_ang + 1e-6 {
                    thetas.push(th2);
                }
            }
        }
        thetas.sort_by(|a, b| a.total_cmp(b));
        thetas.dedup_by(|a, b| (*a - *b).abs() < 1e-5);
        thetas
    };
    if !corr_ticks.is_empty() {
        push_corrs(corr_ticks)
    } else if unit == TaylorThetaUnit::Deg {
        let step_deg = if q == 1 { 15.0 } else { 30.0 };
        let max_deg = max_ang.to_degrees();
        let mut thetas = Vec::new();
        let mut deg = 0.0;
        while deg <= max_deg + 1e-6 {
            if q == 4 && (deg - 360.0).abs() < 1e-6 {
                break;
            }
            thetas.push(deg.to_radians());
            deg += step_deg;
        }
        thetas
    } else {
        let base_corrs: &[f64] = match q {
            1 => &[0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0],
            _ => &[
                -1.0, -0.99, -0.95, -0.9, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9,
                0.95, 0.99, 1.0,
            ],
        };
        push_corrs(base_corrs)
    }
}

/// Build `(theta_rad, corr_val, draw_label)` entries for WGPU Taylor diagrams.
pub fn taylor_spoke_entries_wgpu(quadrant: u8, corr_ticks: &[f64]) -> Vec<(f64, f64, bool)> {
    const POS_CORRS: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    let mut spoke_entries = Vec::new();
    if !corr_ticks.is_empty() {
        for &raw_c in corr_ticks {
            if !raw_c.is_finite()
                || !(-1.0..=1.0).contains(&raw_c)
                || (quadrant == 1 && raw_c < -1e-9)
            {
                continue;
            }
            spoke_entries.push((raw_c.clamp(-1.0, 1.0).acos(), raw_c, true));
        }
    } else {
        for &c in POS_CORRS {
            spoke_entries.push((c.acos(), c, c > 0.0 || quadrant >= 2));
        }
        if quadrant >= 2 {
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push(((-c).acos(), -c, true));
            }
        }
        if quadrant == 3 {
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push((TAU - (-c).acos(), -c, true));
            }
        } else if quadrant == 4 {
            for &c in POS_CORRS.iter().skip(1) {
                spoke_entries.push((TAU - (-c).acos(), -c, true));
                spoke_entries.push((TAU - c.acos(), c, true));
            }
            spoke_entries.push((1.5 * std::f64::consts::PI, 0.0, true));
        }
    }
    spoke_entries
}

/// Taylor coordinate mapper `(x, y)` in standard-deviation space -> canvas `(px, py)`.
#[derive(Clone, Copy, Debug)]
pub struct TaylorMapper {
    pub cx: f64,
    pub cy: f64,
    pub outer_r: f64,
    pub smax: f64,
    pub quadrant: u8,
}

impl TaylorMapper {
    /// Construct a `TaylorMapper` from `plot_box = [x, y, w, h]`, `y_bounds`, and `quadrant`.
    pub fn new(plot_box: [f64; 4], y_bounds: (f64, f64), quadrant: u8) -> Self {
        let (cx, cy, outer_r) = taylor_circle_geometry(plot_box, quadrant);
        let smax = y_bounds.1.abs().max(1e-12);
        Self {
            cx,
            cy,
            outer_r,
            smax,
            quadrant,
        }
    }

    /// Map data-space `(x, y)` to canvas `(px, py)`.
    #[inline]
    pub fn map_xy(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if !x.is_finite() || !y.is_finite() || self.outer_r <= 0.0 {
            return None;
        }
        Some((
            self.cx + (x / self.smax) * self.outer_r,
            self.cy - (y / self.smax) * self.outer_r,
        ))
    }

    /// Whether data-space `(x, y)` lies inside the Taylor arc domain for `self.quadrant`.
    #[inline]
    pub fn contains_data(&self, x: f64, y: f64) -> bool {
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let eps = self.smax * 1e-6;
        match self.quadrant {
            1 if x < -eps || y < -eps => return false,
            2 if y < -eps => return false,
            3 if x > eps && y < -eps => return false,
            _ => {}
        }
        x * x + y * y <= (self.smax + eps) * (self.smax + eps)
    }
}

/// A clipped segment in Taylor data space.
pub type TaylorSegment = ((f64, f64), (f64, f64));

fn clip_segment_to_convex_taylor(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    bounds: [Option<f64>; 4],
) -> Option<TaylorSegment> {
    if !p0.0.is_finite() || !p0.1.is_finite() || !p1.0.is_finite() || !p1.1.is_finite() {
        return None;
    }
    let (dx, dy) = (p1.0 - p0.0, p1.1 - p0.1);
    let (mut t_lo, mut t_hi) = (0.0_f64, 1.0_f64);
    let eps = smax * 1e-9;

    let clip_bound =
        |v0: f64, dv: f64, bound: f64, keep_ge: bool, t_lo: &mut f64, t_hi: &mut f64| -> bool {
            if dv.abs() < 1e-18 {
                return if keep_ge { v0 >= bound } else { v0 <= bound };
            }
            let t_hit = (bound - v0) / dv;
            if (dv > 0.0) == keep_ge {
                *t_lo = t_lo.max(t_hit);
            } else {
                *t_hi = t_hi.min(t_hit);
            }
            *t_lo <= *t_hi
        };

    let [min_x, max_x, min_y, max_y] = bounds;
    if let Some(v) = min_x
        && !clip_bound(p0.0, dx, v, true, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = max_x
        && !clip_bound(p0.0, dx, v, false, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = min_y
        && !clip_bound(p0.1, dy, v, true, &mut t_lo, &mut t_hi)
    {
        return None;
    }
    if let Some(v) = max_y
        && !clip_bound(p0.1, dy, v, false, &mut t_lo, &mut t_hi)
    {
        return None;
    }

    let r_lim = smax + eps;
    let a = dx * dx + dy * dy;
    let b = 2.0 * (p0.0 * dx + p0.1 * dy);
    let c = p0.0 * p0.0 + p0.1 * p0.1 - r_lim * r_lim;
    if a < 1e-18 {
        if c > 0.0 {
            return None;
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 {
            return None;
        }
        let sq = disc.sqrt();
        let inv2a = 0.5 / a;
        let (r0, r1) = ((-b - sq) * inv2a, (-b + sq) * inv2a);
        t_lo = t_lo.max(r0.min(r1));
        t_hi = t_hi.min(r0.max(r1));
        if t_lo > t_hi {
            return None;
        }
    }

    Some((
        (p0.0 + t_lo * dx, p0.1 + t_lo * dy),
        (p0.0 + t_hi * dx, p0.1 + t_hi * dy),
    ))
}

/// Clip a data-space segment `(p0, p1)` strictly to the Taylor domain for `quadrant` 1..=4.
pub fn clip_segment_to_taylor_multi(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    quadrant: u8,
) -> ([Option<TaylorSegment>; 2], usize) {
    let eps = smax * 1e-9;
    match quadrant {
        1 => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, [Some(-eps), None, Some(-eps), None]),
                None,
            ],
            1,
        ),
        2 => (
            [
                clip_segment_to_convex_taylor(p0, p1, smax, [None, None, Some(-eps), None]),
                None,
            ],
            1,
        ),
        3 => {
            let top = clip_segment_to_convex_taylor(p0, p1, smax, [None, None, Some(-eps), None]);
            let q3 =
                clip_segment_to_convex_taylor(p0, p1, smax, [None, Some(eps), None, Some(eps)]);
            match (top, q3) {
                (Some(a), Some(b)) => {
                    if (a.1.0 - b.0.0).hypot(a.1.1 - b.0.1) < smax * 1e-6 {
                        ([Some((a.0, b.1)), None], 1)
                    } else if (b.1.0 - a.0.0).hypot(b.1.1 - a.0.1) < smax * 1e-6 {
                        ([Some((b.0, a.1)), None], 1)
                    } else {
                        ([Some(a), Some(b)], 2)
                    }
                }
                (Some(a), None) => ([Some(a), None], 1),
                (None, Some(b)) => ([Some(b), None], 1),
                (None, None) => ([None, None], 0),
            }
        }
        _ => (
            [clip_segment_to_convex_taylor(p0, p1, smax, [None; 4]), None],
            1,
        ),
    }
}

/// Clip a data-space segment `(p0, p1)` to the Taylor domain, returning the first clipped piece.
pub fn clip_segment_to_taylor(
    p0: (f64, f64),
    p1: (f64, f64),
    smax: f64,
    quadrant: u8,
) -> Option<TaylorSegment> {
    clip_segment_to_taylor_multi(p0, p1, smax, quadrant).0[0]
}
