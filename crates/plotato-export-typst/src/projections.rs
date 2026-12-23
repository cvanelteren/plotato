use super::helpers::{Mapper2D, TypstLabel, has_user_x_ticklabels, has_user_y_ticklabels};
use glam::Vec3;
use plotato_core::{
    AxesSpec, FormatterSpec, LocatorSpec, ScaleKind, compute_ticks, format_tick_with_spec,
    scale_normalize,
};
use plotato_geo::{GeoProjection, geo_tick_labels, projection_extent_bounds};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{Color, FontWeight, TextAlign, Theme, estimate_text_size};
use std::borrow::Cow;

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_axes_geo_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    lon_step_opt: Option<f64>,
    lat_step_opt: Option<f64>,
    show_labels: bool,
    show_lon_labels: Option<bool>,
    show_lat_labels: Option<bool>,
    dms: bool,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let emit_lon = show_lon_labels.unwrap_or(show_labels);
    let emit_lat = show_lat_labels.unwrap_or(show_labels);
    if !emit_lon && !emit_lat {
        return;
    }
    let default_step = if matches!(projection, GeoProjection::Orthographic { .. }) {
        20.0
    } else {
        30.0
    };
    let resolve_step = |explicit: Option<f64>, span: Option<f64>| -> f64 {
        if let Some(s) = explicit
            && s.is_finite()
            && s > 0.0
        {
            return s;
        }
        if let Some(sp) = span
            && sp.is_finite()
            && sp > 0.0
        {
            if sp <= 6.0 {
                return 1.0;
            }
            if sp <= 14.0 {
                return 2.0;
            }
            if sp <= 30.0 {
                return 5.0;
            }
            if sp <= 60.0 {
                return 10.0;
            }
            if sp <= 100.0 {
                return 15.0;
            }
            if sp <= 160.0 {
                return 20.0;
            }
        }
        default_step
    };
    let lon_span = lonlim.map(|(a, b)| (b - a).abs());
    let lat_span = latlim.map(|(a, b)| (b - a).abs()).or_else(|| {
        boundinglat
            .filter(|b| b.is_finite())
            .map(|b| (90.0 - b.abs()).clamp(1.0, 90.0))
    });
    let lon_step = resolve_step(lon_step_opt, lon_span);
    let lat_step = resolve_step(lat_step_opt, lat_span);

    let ext_bounds = projection_extent_bounds(projection, center_lon, lonlim, latlim, boundinglat);
    let mapper = Mapper2D {
        plot_box: al.plot_box,
        x_bounds: al.x_bounds,
        y_bounds: al.y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: ax.config.invert_x,
        invert_y: ax.config.invert_y,
    };
    let (map_cx, map_cy) = mapper
        .map_point(
            0.5 * (ext_bounds.0 + ext_bounds.1),
            0.5 * (ext_bounds.2 + ext_bounds.3),
        )
        .unwrap_or_else(|| (al.plot_box.center_x(), al.plot_box.center_y()));

    let ticks = geo_tick_labels(
        projection,
        center_lon,
        lon_step,
        lat_step,
        lonlim,
        latlim,
        boundinglat,
        dms,
    );
    let fs = (theme.tick_label_size * 0.92).max(6.5);
    let pad = theme.tick_major_pad.max(3.0) + 1.5;
    let is_polar_rim = projection.is_polar() && lonlim.is_none() && latlim.is_none();
    let collapses_poles = matches!(
        projection,
        GeoProjection::Mollweide
            | GeoProjection::Hammer
            | GeoProjection::Aitoff
            | GeoProjection::Sinusoidal
            | GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Polyconic { .. }
            | GeoProjection::Bonne { .. }
    ) && lonlim.is_none()
        && latlim.is_none();

    for tick in ticks {
        if (tick.is_lon && !emit_lon) || (!tick.is_lon && !emit_lat) {
            continue;
        }
        let Some((sx, sy)) = mapper.map_point(tick.x, tick.y) else {
            continue;
        };
        let (_, th) = estimate_text_size(&tick.label, fs, false);
        let (lx, ly, align) = if is_polar_rim {
            let dx = sx - map_cx;
            let dy = sy - map_cy;
            let dist = dx.hypot(dy).max(1e-6);
            let ux = dx / dist;
            let uy = dy / dist;
            let mut py = sy + uy * pad;
            if uy.abs() > 0.7 {
                py += uy.signum() * 0.35 * th;
            }
            let align = if ux > 0.25 {
                TextAlign::Left
            } else if ux < -0.25 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            (sx + ux * pad, py, align)
        } else if collapses_poles && tick.is_lon {
            (sx, sy + 0.5 * th + 2.0, TextAlign::Center)
        } else {
            match tick.side {
                0 => (sx, sy + pad + 0.5 * th, TextAlign::Center),
                1 => (sx, sy - pad - 0.5 * th, TextAlign::Center),
                2 => (sx - pad, sy, TextAlign::Right),
                _ => (sx + pad, sy, TextAlign::Left),
            }
        };
        out.push(TypstLabel {
            text: Cow::Owned(tick.label),
            x: lx,
            y: ly,
            font_size: fs,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: true,
        });
    }
}

pub(super) fn collect_axes_polar_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let min_dim = pb.width.min(pb.height);
    let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
    let radius = (0.5 * min_dim - label_margin).max(8.0);
    let (r_min, r_max) = al.y_bounds;
    let cx = pb.center_x();
    let cy = pb.center_y();
    let polar = &ax.config.polar;
    let r_origin = polar
        .r0
        .filter(|v| v.is_finite())
        .map(|r0| if r0 < r_min { r0 } else { r_min })
        .unwrap_or(r_min);
    let r_scale_log = polar.r_scale_log || matches!(ax.config.yscale, ScaleKind::Log { .. });
    let theta0_rad = if polar.theta0_deg.is_finite() {
        polar.theta0_deg.to_radians()
    } else {
        0.0
    };
    let theta_dir = if polar.theta_dir.is_finite() && polar.theta_dir < 0.0 {
        -1.0
    } else {
        1.0
    };
    let screen_angle = |theta_rad: f64| theta0_rad + theta_dir * theta_rad;

    let log_lo = if r_origin > 0.0 {
        r_origin
    } else if r_min > 0.0 {
        r_min
    } else {
        (r_max * 1e-3).min(1.0).max(1e-12)
    };
    let r_to_px = |r: f64| -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if r_scale_log {
            if r <= 0.0 || r_max <= log_lo {
                return None;
            }
            let ls = r_max.log10() - log_lo.log10();
            if ls.abs() < 1e-30 {
                return None;
            }
            Some(((r.log10() - log_lo.log10()) / ls).max(0.0) * radius)
        } else {
            let span = r_max - r_origin;
            if !span.is_finite() || span.abs() < 1e-30 {
                return None;
            }
            Some(((r - r_origin) / span).max(0.0) * radius)
        }
    };
    let r_inner = if r_origin < r_min {
        r_to_px(r_min)
            .unwrap_or(0.0)
            .clamp(0.0, (radius - 1.0).max(0.0))
    } else {
        0.0
    };

    let sector_deg = polar.thetalim.and_then(|(a, b)| {
        let span = (b - a).abs();
        if a.is_finite() && b.is_finite() && span > 1e-6 && span < 360.0 - 1e-6 {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });

    let r_ticks_owned;
    let r_ticks = if r_scale_log
        && !matches!(ax.config.yscale, ScaleKind::Log { .. })
        && ax.config.y_locator.is_none()
        && ax.config.yticks.is_none()
    {
        r_ticks_owned = compute_ticks(log_lo, r_max, &ScaleKind::Log { base: 10.0 }, 5);
        &r_ticks_owned
    } else {
        &al.y_ticks
    };

    let r_pos_deg = if let Some((t0, t1)) = sector_deg {
        polar.r_label_pos_deg.clamp(t0, t1)
    } else {
        polar.r_label_pos_deg
    };
    let label_angle = screen_angle(r_pos_deg.to_radians());
    for t in &r_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if let Some(pr) = r_to_px(t.value)
            && pr > r_inner + 2.0
            && pr <= radius + 0.5
        {
            out.push(TypstLabel {
                text: Cow::Owned(t.label.clone()),
                x: cx + pr * label_angle.cos(),
                y: cy - pr * label_angle.sin(),
                font_size: (theme.tick_label_size * 0.9).max(6.0),
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: !has_user_y_ticklabels(ax),
            });
        }
    }

    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .or_else(|| match ax.config.x_locator.as_ref() {
            Some(LocatorSpec::Multiple { base, .. }) if base.is_finite() && *base > 0.0 => {
                Some(*base)
            }
            _ => None,
        })
        .unwrap_or_else(|| {
            if let Some((t0, t1)) = sector_deg {
                let span = (t1 - t0).abs();
                if span <= 60.0 {
                    15.0
                } else if span <= 135.0 {
                    30.0
                } else {
                    45.0
                }
            } else {
                45.0
            }
        });
    let mut spoke_degs = Vec::new();
    if let Some((t0, t1)) = sector_deg {
        let k_min = (t0 / step_deg).ceil() as i32;
        let k_max = (t1 / step_deg).floor() as i32;
        for k in k_min..=k_max {
            spoke_degs.push((k as f64) * step_deg);
        }
    } else {
        let mut i = 0i32;
        loop {
            let deg = (i as f64) * step_deg;
            if deg >= 360.0 - 1e-6 || i > 360 {
                break;
            }
            spoke_degs.push(deg);
            i += 1;
        }
    }

    let label_pad = 4.0;
    for (idx, &deg) in spoke_degs.iter().enumerate() {
        let lbl = match ax.config.x_formatter.as_ref() {
            Some(FormatterSpec::Null) => continue,
            Some(fmt) => format_tick_with_spec(deg, &ScaleKind::Linear, step_deg, fmt, idx),
            None => {
                if (deg - deg.round()).abs() < 1e-6 {
                    format!("{}°", deg.round() as i64)
                } else {
                    format!("{deg:.1}°")
                }
            }
        };
        if lbl.is_empty() {
            continue;
        }
        let rad = screen_angle(deg.to_radians());
        let cos_a = rad.cos();
        let sin_a = rad.sin();
        let (_, th) = estimate_text_size(&lbl, theme.tick_label_size, false);
        let r_lbl = radius + label_pad;
        let lx = cx + r_lbl * cos_a;
        let mut ly = cy - r_lbl * sin_a;
        if sin_a.abs() > 0.7 {
            ly -= sin_a.signum() * 0.35 * th;
        }
        let align = if cos_a > 0.25 {
            TextAlign::Left
        } else if cos_a < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        out.push(TypstLabel {
            text: Cow::Owned(lbl),
            x: lx,
            y: ly,
            font_size: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: !has_user_x_ticklabels(ax),
        });
    }

    if let Some(rlbl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let r_mid = (0.55 * (r_inner + radius)).clamp(r_inner + 4.0, radius - 4.0);
        let perp_off = (theme.tick_label_size + 4.0).min(14.0);
        out.push(TypstLabel {
            text: Cow::Borrowed(rlbl),
            x: cx + r_mid * label_angle.cos() - perp_off * label_angle.sin(),
            y: cy - r_mid * label_angle.sin() - perp_off * label_angle.cos(),
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: false,
        });
    }

    if let Some(tlbl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (lx, ly) = if let Some((t0, t1)) = sector_deg {
            let s0 = screen_angle(t0.to_radians());
            let s1 = screen_angle(t1.to_radians());
            let mid = 0.5 * (s0 + s1);
            let r_pos = radius + theme.tick_label_size + 12.0;
            (cx + r_pos * mid.cos(), cy - r_pos * mid.sin())
        } else {
            (
                cx,
                (cy + radius + theme.tick_label_size + 12.0).min(al.outer_box.bottom() - 4.0),
            )
        };
        out.push(TypstLabel {
            text: Cow::Borrowed(tlbl),
            x: lx,
            y: ly,
            font_size: theme.label_size,
            weight: FontWeight::Normal,
            color: theme.label_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: false,
        });
    }
}

pub(super) struct TaylorGeom {
    pub(super) ox: f64,
    pub(super) oy: f64,
    pub(super) r_outer: f64,
    pub(super) smax: f64,
    pub(super) q: u8,
    pub(super) taylor_box: Rect,
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
}

pub(super) fn taylor_geometry(
    pb: Rect,
    y_max_bound: f64,
    quadrant: u8,
    std_max: Option<f64>,
    theme: &Theme,
) -> TaylorGeom {
    let q = quadrant.clamp(1, 4);
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(y_max_bound)
        .max(1e-12);
    let (ox, oy, r_outer, taylor_box) = if q == 2 {
        let pad_x = (pb.width * 0.05).clamp(10.0, 18.0);
        let pad_bottom = (pb.height * 0.07).clamp(10.0, 16.0);
        let pad_top = (pb.height * 0.07).clamp(10.0, 18.0);
        let r = ((pb.width - 2.0 * pad_x) * 0.5)
            .min(pb.height - pad_top - pad_bottom)
            .max(12.0);
        let ox = pb.center_x();
        let avail_h = pb.height - pad_top - pad_bottom;
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - r).max(0.0);
        (ox, oy, r, Rect::new(ox - r, oy - r, 2.0 * r, r))
    } else if q >= 3 {
        let pad_x = (pb.width * 0.095).clamp(16.0, 26.0);
        let pad_y = (pb.height * 0.095).clamp(16.0, 26.0);
        let r = (0.5 * (pb.width - 2.0 * pad_x).min(pb.height - 2.0 * pad_y)).max(12.0);
        let ox = pb.center_x();
        let oy = pb.center_y();
        (ox, oy, r, Rect::new(ox - r, oy - r, 2.0 * r, 2.0 * r))
    } else {
        let _ = theme;
        let pad_left = (pb.width * 0.095).clamp(18.0, 26.0);
        let pad_bottom = (pb.height * 0.065).clamp(12.0, 18.0);
        let pad_top = (pb.height * 0.055).clamp(10.0, 15.0);
        let pad_right = (pb.width * 0.095).clamp(18.0, 28.0);
        let avail_w = pb.width - pad_left - pad_right;
        let avail_h = pb.height - pad_top - pad_bottom;
        let r = avail_w.min(avail_h).max(12.0);
        let ox = pb.x + pad_left + 0.5 * (avail_w - r).max(0.0);
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - r).max(0.0);
        (ox, oy, r, Rect::new(ox, oy - r, r, r))
    };
    let x_bounds = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let y_bounds = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    TaylorGeom {
        ox,
        oy,
        r_outer,
        smax,
        q,
        taylor_box,
        x_bounds,
        y_bounds,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn collect_axes_taylor_labels<'a>(
    al: &'a AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&'a str>,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let g = taylor_geometry(pb, al.y_bounds.1, quadrant, std_max, theme);
    let q = g.q;
    let tick_len = theme.tick_major_size;
    let ty_bot = g.oy + tick_len + theme.tick_major_pad + 0.5 * theme.tick_label_size;

    for t in &al.x_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if q == 1 && (t.value < -1e-12 || t.value > g.smax + 1e-9) {
            continue;
        }
        if q == 3 && t.value < -1e-12 {
            continue;
        }
        let d = (t.value / g.smax) * g.r_outer;
        if d.abs() > g.r_outer + 0.5 {
            continue;
        }
        out.push(TypstLabel {
            text: Cow::Owned(t.label.clone()),
            x: g.ox + d,
            y: ty_bot,
            font_size: theme.tick_label_size,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: true,
        });
    }
    if q == 1 || q == 3 {
        for t in &al.y_ticks.major {
            if t.label.is_empty() {
                continue;
            }
            if q == 1 && (t.value <= 1e-9 || t.value > g.smax + 1e-9) {
                continue;
            }
            if q == 3 && (t.value >= -1e-9 || t.value < -g.smax - 1e-9) {
                continue;
            }
            let d = (t.value / g.smax) * g.r_outer;
            out.push(TypstLabel {
                text: Cow::Owned(t.label.clone()),
                x: g.ox - tick_len - theme.tick_major_pad,
                y: g.oy - d,
                font_size: theme.tick_label_size,
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align: TextAlign::Right,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: true,
            });
        }
    }

    if show_rmsd && let Some(rs) = ref_std.filter(|v| v.is_finite() && *v > 0.0) {
        let rx = g.ox + (rs / g.smax) * g.r_outer;
        let max_rmsd = if q >= 2 {
            g.smax + rs
        } else {
            g.smax.hypot(rs)
        };
        let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
        let rmsd_col = Color::from_rgba8(0x2A, 0x7B, 0x76, 175);
        for t in &rmsd_ticks.major {
            if t.value <= 1e-12 || !t.value.is_finite() || t.label.is_empty() {
                continue;
            }
            let rad = (t.value / g.smax) * g.r_outer;
            for &deg in &[135.0_f64, 115.0, 90.0, 60.0, 45.0] {
                let a = deg.to_radians();
                let lx = rx + rad * a.cos();
                let ly = g.oy - rad * a.sin();
                let dist_o = (lx - g.ox).hypot(ly - g.oy);
                if dist_o < g.r_outer - 8.0
                    && (q >= 3 || ly < g.oy - 6.0)
                    && (q >= 2 || lx > g.ox + 6.0)
                {
                    out.push(TypstLabel {
                        text: Cow::Owned(t.label.clone()),
                        x: lx,
                        y: ly,
                        font_size: (theme.tick_label_size * 0.82).max(5.5),
                        weight: FontWeight::Normal,
                        color: rmsd_col,
                        align: TextAlign::Center,
                        rotation_deg: 0.0,
                        italic: false,
                        is_auto_tick: true,
                    });
                    break;
                }
            }
        }
    }

    const CORR_Q1: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    const CORR_Q2: &[f64] = &[
        -0.99, -0.95, -0.9, -0.8, -0.7, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95,
        0.99,
    ];
    let is_deg_or_rad = matches!(
        theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("deg" | "degree" | "degrees" | "rad" | "radian" | "radians")
    );
    let tau = std::f64::consts::TAU;
    let mut corr_samples: Vec<(f64, f64)> = Vec::new();
    if !corr_ticks.is_empty() {
        for &r in corr_ticks {
            if !r.is_finite() || !(-1.0..=1.0).contains(&r) {
                continue;
            }
            if q == 1 && r < -1e-9 {
                continue;
            }
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && (-1.0 + 1e-6..=1e-6).contains(&r) {
                corr_samples.push((tau - theta, r));
            } else if q == 4 && r.abs() < 1.0 - 1e-6 {
                corr_samples.push((tau - theta, r));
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
        let base = if q == 1 { CORR_Q1 } else { CORR_Q2 };
        for &r in base {
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && r <= 1e-6 {
                corr_samples.push((tau - theta, r));
            } else if q == 4 {
                corr_samples.push((tau - theta, r));
            }
        }
    }

    let corr_lbl_r = g.r_outer + theme.tick_major_size + theme.tick_major_pad + 1.5;
    let tick_fs = (theme.tick_label_size * 0.92).max(6.0);
    for &(theta, r) in &corr_samples {
        let (sa, ca) = theta.sin_cos();
        let lbl = match theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("deg" | "degree" | "degrees") => {
                let deg = theta.to_degrees();
                if (deg - deg.round()).abs() < 0.05 {
                    format!("{}°", deg.round() as i64)
                } else {
                    format!("{deg:.1}°")
                }
            }
            Some("rad" | "radian" | "radians") => {
                if theta.abs() < 1e-6 {
                    "0".to_string()
                } else {
                    format!("{theta:.2}")
                }
            }
            _ => {
                if r.abs() < 1e-9 {
                    "0.0".to_string()
                } else if (r * 10.0 - (r * 10.0).round()).abs() < 1e-6 {
                    format!("{r:.1}")
                } else if (r * 100.0 - (r * 100.0).round()).abs() < 1e-6 {
                    format!("{r:.2}")
                } else {
                    let s = format!("{r:.3}");
                    s.trim_end_matches('0').trim_end_matches('.').to_string()
                }
            }
        };
        let lx = g.ox + corr_lbl_r * ca;
        let ly = g.oy - corr_lbl_r * sa - 0.35 * tick_fs * sa;
        let align = if ca > 0.25 {
            TextAlign::Left
        } else if ca < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        out.push(TypstLabel {
            text: Cow::Owned(lbl),
            x: lx,
            y: ly,
            font_size: tick_fs,
            weight: FontWeight::Normal,
            color: theme.tick_color,
            align,
            rotation_deg: 0.0,
            italic: false,
            is_auto_tick: true,
        });
    }

    let eff_corr_label = match corr_label {
        Some(s) => s.trim(),
        None => "Correlation",
    };
    if !eff_corr_label.is_empty() {
        if q == 1 {
            let a45 = std::f64::consts::FRAC_PI_4;
            let r_title = g.r_outer + theme.tick_major_size + theme.tick_major_pad + tick_fs * 1.9;
            out.push(TypstLabel {
                text: Cow::Borrowed(eff_corr_label),
                x: g.ox + r_title * a45.cos(),
                y: g.oy - r_title * a45.sin(),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 45.0,
                italic: false,
                is_auto_tick: false,
            });
        } else {
            out.push(TypstLabel {
                text: Cow::Borrowed(eff_corr_label),
                x: g.ox,
                y: (g.oy
                    - g.r_outer
                    - theme.tick_major_size
                    - theme.tick_major_pad
                    - tick_fs * 1.45)
                    .max(al.outer_box.y + 4.0),
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}

pub(super) fn collect_axes_3d_labels<'a>(
    ax: &'a AxesSpec,
    al: &'a AxesLayout,
    cam: &plotato_core::Camera3D,
    theme: &Theme,
    out: &mut Vec<TypstLabel<'a>>,
) {
    let pb = al.plot_box;
    let z_bounds = al.z_bounds.unwrap_or((0.0, 1.0));
    let eye = cam.eye_position();
    let bx: f32 = if eye.x >= 0.0 { -0.5 } else { 0.5 };
    let by: f32 = if eye.y >= 0.0 { -0.5 } else { 0.5 };
    let bz: f32 = if eye.z >= 0.0 { -0.5 } else { 0.5 };
    let fx: f32 = -bx;
    let fy: f32 = -by;

    let project = |p: Vec3| cam.project_normalized(p, pb.x, pb.y, pb.width, pb.height);
    let unit_dir_2d = |from: [f64; 3], to: [f64; 3]| -> (f64, f64) {
        let dx = to[0] - from[0];
        let dy = to[1] - from[1];
        let len = dx.hypot(dy);
        if len < 1e-6 {
            (0.0, 1.0)
        } else {
            (dx / len, dy / len)
        }
    };
    let align_from_dir = |ox: f64| -> TextAlign {
        if ox > 0.25 {
            TextAlign::Left
        } else if ox < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        }
    };

    let tick_len = theme.tick_major_size;
    let tick_col = theme.tick_color;

    if al.show_x_ticklabels {
        let p_in = project(Vec3::new(0.0, by, bz));
        let p_out = project(Vec3::new(0.0, fy, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        let align = align_from_dir(ox);
        for t in &al.x_ticks.major {
            let mut nx = scale_normalize(t.value, al.x_bounds.0, al.x_bounds.1, &ax.config.xscale);
            if !nx.is_finite() {
                continue;
            }
            if ax.config.invert_x {
                nx = 1.0 - nx;
            }
            let nxf = (nx - 0.5) as f32;
            if (-0.501..=0.501).contains(&nxf) {
                let p = project(Vec3::new(nxf, fy, bz));
                out.push(TypstLabel {
                    text: Cow::Borrowed(&t.label),
                    x: p[0] + ox * dist,
                    y: p[1] + oy * dist,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: tick_col,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: !has_user_x_ticklabels(ax),
                });
            }
        }
    }

    if al.show_y_ticklabels {
        let p_in = project(Vec3::new(bx, 0.0, bz));
        let p_out = project(Vec3::new(fx, 0.0, bz));
        let (ox, oy) = unit_dir_2d(p_in, p_out);
        let dist = tick_len + theme.tick_major_pad + 3.0;
        let align = align_from_dir(ox);
        for t in &al.y_ticks.major {
            let mut ny = scale_normalize(t.value, al.y_bounds.0, al.y_bounds.1, &ax.config.yscale);
            if !ny.is_finite() {
                continue;
            }
            if ax.config.invert_y {
                ny = 1.0 - ny;
            }
            let nyf = (ny - 0.5) as f32;
            if (-0.501..=0.501).contains(&nyf) {
                let p = project(Vec3::new(fx, nyf, bz));
                out.push(TypstLabel {
                    text: Cow::Borrowed(&t.label),
                    x: p[0] + ox * dist,
                    y: p[1] + oy * dist,
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: tick_col,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: !has_user_y_ticklabels(ax),
                });
            }
        }
    }

    if let Some(zt) = &al.z_ticks {
        let cand_a = project(Vec3::new(fx, by, 0.0));
        let cand_b = project(Vec3::new(bx, fy, 0.0));
        let center = project(Vec3::ZERO);
        let (zx, zy) = if (cand_a[0] - center[0]).abs() >= (cand_b[0] - center[0]).abs() {
            (fx, by)
        } else {
            (bx, fy)
        };
        let edge_pt = project(Vec3::new(zx, zy, 0.0));
        let ox = if edge_pt[0] >= center[0] { 1.0 } else { -1.0 };
        let align = if ox > 0.0 {
            TextAlign::Left
        } else {
            TextAlign::Right
        };
        let dist = tick_len + theme.tick_major_pad + 1.0;
        for t in &zt.major {
            let nz = scale_normalize(t.value, z_bounds.0, z_bounds.1, &ax.config.zscale);
            if !nz.is_finite() {
                continue;
            }
            let nzf = (nz - 0.5) as f32;
            if (-0.501..=0.501).contains(&nzf) {
                let p = project(Vec3::new(zx, zy, nzf));
                out.push(TypstLabel {
                    text: Cow::Borrowed(&t.label),
                    x: p[0] + ox * dist,
                    y: p[1],
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: tick_col,
                    align,
                    rotation_deg: 0.0,
                    italic: false,
                    is_auto_tick: true,
                });
            }
        }
        if let Some(zlabel) = ax
            .config
            .zlabel
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let p_mid = project(Vec3::new(zx, zy, 0.0));
            let label_offset = tick_len + theme.tick_major_pad + 26.0;
            out.push(TypstLabel {
                text: Cow::Borrowed(zlabel),
                x: p_mid[0] + ox * label_offset,
                y: p_mid[1],
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: -90.0,
                italic: false,
                is_auto_tick: false,
            });
        }
    }
}
