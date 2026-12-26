//! Taylor diagram and polar projection rendering.

use super::axes_2d::*;
use super::patches::render_interleaved_series_and_patches_2d;
use super::prelude::*;
use super::primitives::*;
use super::series_2d::*;

// ---------------------------------------------------------------------------
// Taylor Diagram Projection Rendering
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TaylorThetaUnit {
    Corr,
    Deg,
    Rad,
}

impl TaylorThetaUnit {
    fn from_opt(s: Option<&str>) -> Self {
        match s.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
            Some("deg" | "degree" | "degrees") => Self::Deg,
            Some("rad" | "radian" | "radians") => Self::Rad,
            _ => Self::Corr,
        }
    }
}

pub(super) fn format_taylor_corr_val(c: f64) -> String {
    if c.abs() < 1e-9 {
        "0.0".to_string()
    } else if (c * 10.0 - (c * 10.0).round()).abs() < 1e-5 {
        format!("{c:.1}")
    } else if (c * 100.0 - (c * 100.0).round()).abs() < 1e-5 {
        format!("{c:.2}")
    } else {
        let s = format!("{c:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

pub(super) fn format_taylor_angle_tick(theta: f64, unit: TaylorThetaUnit) -> String {
    match unit {
        TaylorThetaUnit::Corr => format_taylor_corr_val(theta.cos()),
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

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_taylor(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&str>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let q = quadrant.clamp(1, 4);
    let unit = TaylorThetaUnit::from_opt(theta_unit);
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| ax_layout.y_bounds.1.abs().max(ax_layout.x_bounds.1.abs()))
        .max(1e-12);

    let top_pad = (theme.tick_label_size * 2.2).min(0.14 * pb.height);
    let right_pad = (theme.tick_label_size * 2.8).min(0.16 * pb.width);
    let bot_pad = (theme.tick_label_size * 1.6).min(0.12 * pb.height);
    let (ox, oy, r_outer, taylor_box, x_bounds, y_bounds) = match q {
        1 => {
            let left_pad = (theme.tick_label_size * 2.8).min(0.18 * pb.width);
            let max_r_w = pb.width - left_pad - right_pad;
            let max_r_h = pb.height - top_pad - bot_pad;
            let r = max_r_w.min(max_r_h).max(8.0);
            let ox = pb.x + left_pad;
            let oy = pb.bottom() - bot_pad;
            (
                ox,
                oy,
                r,
                Rect::new(ox, oy - r, r, r),
                (0.0, smax),
                (0.0, smax),
            )
        }
        2 => {
            let left_pad = right_pad;
            let max_r_w = 0.5 * (pb.width - left_pad - right_pad);
            let max_r_h = pb.height - top_pad - bot_pad;
            let r = max_r_w.min(max_r_h).max(8.0);
            let ox = pb.center_x();
            let oy = pb.bottom() - bot_pad;
            (
                ox,
                oy,
                r,
                Rect::new(ox - r, oy - r, 2.0 * r, r),
                (-smax, smax),
                (0.0, smax),
            )
        }
        _ => {
            let h_pad = (theme.tick_label_size * 2.8).min(0.16 * pb.width);
            let v_pad = (theme.tick_label_size * 2.2).min(0.16 * pb.height);
            let max_r_w = 0.5 * (pb.width - 2.0 * h_pad);
            let max_r_h = 0.5 * (pb.height - 2.0 * v_pad);
            let r = max_r_w.min(max_r_h).max(8.0);
            let ox = pb.center_x();
            let oy = pb.center_y();
            (
                ox,
                oy,
                r,
                Rect::new(ox - r, oy - r, 2.0 * r, 2.0 * r),
                (-smax, smax),
                (-smax, smax),
            )
        }
    };

    let max_ang = (q as f64) * std::f64::consts::FRAC_PI_2;
    let arc_steps = (q as usize) * 80;
    let mut sector_pts = Vec::with_capacity(arc_steps + 2);
    if q == 1 || q == 3 {
        sector_pts.push([ox, oy]);
    }
    for k in 0..=arc_steps {
        let theta = max_ang * (k as f64 / arc_steps as f64);
        sector_pts.push([ox + r_outer * theta.cos(), oy - r_outer * theta.sin()]);
    }
    let sector_path = build_polygon_path(&sector_pts);

    // Build outer arc tick angles according to `corr_ticks`, `theta_unit`, and `quadrant`
    let arc_thetas: Vec<f64> = if !corr_ticks.is_empty() {
        let mut thetas = Vec::new();
        for &c in corr_ticks {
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
        let mut thetas = Vec::new();
        for &c in base_corrs {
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

    // 1. Sector background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        fill_stroke_polygon(surface, &sector_pts, Some(bg), None);
    }

    let std_ticks = compute_ticks_with_spec(
        0.0,
        smax,
        &ScaleKind::Linear,
        5,
        ax.config.x_locator.as_ref(),
        ax.config.x_formatter.as_ref(),
    );
    let grid_col = theme
        .grid_color
        .with_alpha((theme.grid_color.a * theme.grid_alpha).max(0.12));

    // 2. Clipped concentric std arcs, correlation spokes, and RMSD arcs
    with_path_clip(surface, sector_path.as_ref(), |surface| {
        for t in &std_ticks.major {
            if t.value <= 1e-12 || t.value >= smax - 1e-9 {
                continue;
            }
            let rad = (t.value / smax) * r_outer;
            let mut arc = Vec::with_capacity(arc_steps + 1);
            for k in 0..=arc_steps {
                let theta = max_ang * (k as f64 / arc_steps as f64);
                arc.push([ox + rad * theta.cos(), oy - rad * theta.sin()]);
            }
            stroke_polyline(surface, &arc, grid_col, theme.grid_linewidth, &[], false);
        }

        // Radial correlation spokes
        if !corr_ticks.is_empty() {
            for &theta in &arc_thetas {
                if theta <= 1e-6 || (theta - max_ang).abs() <= 1e-6 {
                    continue;
                }
                stroke_line(
                    surface,
                    ox,
                    oy,
                    ox + r_outer * theta.cos(),
                    oy - r_outer * theta.sin(),
                    grid_col,
                    theme.grid_linewidth,
                    &[],
                    LineCap::Butt,
                );
            }
        } else {
            let spoke_corrs: &[f64] = if q == 1 {
                &[0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]
            } else {
                &[
                    -0.99, -0.95, -0.9, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95,
                    0.99,
                ]
            };
            for &c in spoke_corrs {
                let th = c.clamp(-1.0, 1.0).acos();
                if th > 1e-6 && th < max_ang - 1e-6 {
                    stroke_line(
                        surface,
                        ox,
                        oy,
                        ox + r_outer * th.cos(),
                        oy - r_outer * th.sin(),
                        grid_col,
                        theme.grid_linewidth,
                        &[],
                        LineCap::Butt,
                    );
                }
                if q >= 3 && c > -1.0 + 1e-6 && c < 1.0 - 1e-6 {
                    let th2 = TAU - th;
                    if th2 < max_ang - 1e-6 {
                        stroke_line(
                            surface,
                            ox,
                            oy,
                            ox + r_outer * th2.cos(),
                            oy - r_outer * th2.sin(),
                            grid_col,
                            theme.grid_linewidth,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
        }

        // Cardinal crosshairs inside multi-quadrant diagrams
        if q >= 3 {
            for &card in &[
                0.0_f64,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::PI,
                1.5 * std::f64::consts::PI,
            ] {
                if card <= max_ang + 1e-6 {
                    stroke_line(
                        surface,
                        ox,
                        oy,
                        ox + r_outer * card.cos(),
                        oy - r_outer * card.sin(),
                        grid_col,
                        theme.grid_linewidth,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }

        if show_rmsd && let Some(rs) = ref_std.filter(|v| v.is_finite() && *v > 0.0) {
            let rx = ox + (rs / smax) * r_outer;
            let max_rmsd = if q >= 2 { smax + rs } else { smax.hypot(rs) };
            let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
            let rmsd_col = Color::from_rgba8(0x2A, 0x7B, 0x76, 175);
            let rmsd_lw = theme.grid_linewidth.max(0.65);
            let rmsd_dash = LineStyle::Dashed.dash_array(rmsd_lw);
            let rmsd_sweep = if q >= 3 { TAU } else { std::f64::consts::PI };
            let rmsd_steps = if q >= 3 { 160usize } else { 96usize };

            for t in &rmsd_ticks.major {
                if t.value <= 1e-12 || !t.value.is_finite() {
                    continue;
                }
                let rad = (t.value / smax) * r_outer;
                let mut arc = Vec::with_capacity(rmsd_steps + 1);
                for k in 0..=rmsd_steps {
                    let theta = rmsd_sweep * (k as f64 / rmsd_steps as f64);
                    arc.push([rx + rad * theta.cos(), oy - rad * theta.sin()]);
                }
                stroke_polyline(surface, &arc, rmsd_col, rmsd_lw, &rmsd_dash, false);

                if !t.label.is_empty() {
                    for &deg in &[135.0_f64, 115.0, 90.0, 60.0, 45.0] {
                        let a = deg.to_radians();
                        let lx = rx + rad * a.cos();
                        let ly = oy - rad * a.sin();
                        let dist_o = (lx - ox).hypot(ly - oy);
                        let rel_ang = (oy - ly).atan2(lx - ox).rem_euclid(TAU);
                        if dist_o < r_outer - 8.0
                            && rel_ang <= max_ang - 0.05
                            && (q >= 2 || lx > ox + 6.0)
                        {
                            draw_text_anchored(
                                surface,
                                fonts,
                                &t.label,
                                lx,
                                ly,
                                (theme.tick_label_size * 0.82).max(5.5),
                                FontWeight::Normal,
                                rmsd_col,
                                TextAlign::Center,
                                0.0,
                            );
                            break;
                        }
                    }
                }
            }
        }

        Ok(())
    })?;

    // 3. Series, patches, and annotations plotted in Cartesian (x, y) space
    let taylor_mapper = DataMapper2D {
        plot_box: taylor_box,
        x_bounds,
        y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
    };
    with_rect_clip(surface, pb, |surface| {
        render_interleaved_series_and_patches_2d(surface, spec, ax, &taylor_mapper, theme, fonts)?;
        render_annotations_2d_filtered(
            surface,
            &ax.annotations,
            &taylor_mapper,
            pb,
            theme,
            fonts,
            true,
        );
        Ok(())
    })?;
    render_annotations_2d_filtered(
        surface,
        &ax.annotations,
        &taylor_mapper,
        pb,
        theme,
        fonts,
        false,
    );

    // 4. Sector border
    stroke_polyline(
        surface,
        &sector_pts,
        theme.axes_edgecolor,
        theme.axes_linewidth,
        &[],
        true,
    );

    // 5. Std ticks & labels along primary axes
    let tick_len = theme.tick_major_size;
    let ty_bot = oy + tick_len + theme.tick_major_pad + 0.5 * theme.tick_label_size;
    for t in &std_ticks.major {
        if t.value < -1e-12 || t.value > smax + 1e-9 {
            continue;
        }
        let d = (t.value / smax) * r_outer;
        let tx = ox + d;
        stroke_line(
            surface,
            tx,
            oy,
            tx,
            oy + tick_len,
            theme.tick_color,
            theme.tick_major_width,
            &[],
            LineCap::Butt,
        );
        if !t.label.is_empty() {
            draw_text_anchored(
                surface,
                fonts,
                &t.label,
                tx,
                ty_bot,
                theme.tick_label_size,
                FontWeight::Normal,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        }

        if (q == 2 || q == 3 || q == 4) && t.value > 1e-9 {
            let tx_neg = ox - d;
            stroke_line(
                surface,
                tx_neg,
                oy,
                tx_neg,
                oy + tick_len,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !t.label.is_empty() {
                draw_text_anchored(
                    surface,
                    fonts,
                    &t.label,
                    tx_neg,
                    ty_bot,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            }
        }

        if q == 1 && t.value > 1e-9 {
            let ly = oy - d;
            stroke_line(
                surface,
                ox - tick_len,
                ly,
                ox,
                ly,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !t.label.is_empty() {
                draw_text_anchored(
                    surface,
                    fonts,
                    &t.label,
                    ox - tick_len - theme.tick_major_pad,
                    ly,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Right,
                    0.0,
                );
            }
        }

        if q == 3 && t.value > 1e-9 {
            let ly = oy + d;
            stroke_line(
                surface,
                ox,
                ly,
                ox + tick_len,
                ly,
                theme.tick_color,
                theme.tick_major_width,
                &[],
                LineCap::Butt,
            );
            if !t.label.is_empty() {
                draw_text_anchored(
                    surface,
                    fonts,
                    &t.label,
                    ox + tick_len + theme.tick_major_pad,
                    ly,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Left,
                    0.0,
                );
            }
        }
    }

    // 6. Correlation ticks & labels along outer arc
    if corr_ticks.is_empty() && unit != TaylorThetaUnit::Deg {
        let minor_corrs: &[f64] = if q == 1 {
            &[0.1, 0.3, 0.5, 0.7]
        } else {
            &[-0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7]
        };
        for &c in minor_corrs {
            let th = c.acos();
            if th <= max_ang + 1e-6 {
                let (sa, ca) = th.sin_cos();
                stroke_line(
                    surface,
                    ox + (r_outer - theme.tick_minor_size) * ca,
                    oy - (r_outer - theme.tick_minor_size) * sa,
                    ox + r_outer * ca,
                    oy - r_outer * sa,
                    theme.tick_color,
                    theme.tick_minor_width,
                    &[],
                    LineCap::Butt,
                );
            }
            if q >= 3 {
                let th2 = TAU - th;
                if th2 <= max_ang + 1e-6 {
                    let (sa, ca) = th2.sin_cos();
                    stroke_line(
                        surface,
                        ox + (r_outer - theme.tick_minor_size) * ca,
                        oy - (r_outer - theme.tick_minor_size) * sa,
                        ox + r_outer * ca,
                        oy - r_outer * sa,
                        theme.tick_color,
                        theme.tick_minor_width,
                        &[],
                        LineCap::Butt,
                    );
                }
            }
        }
    }

    let corr_lbl_r = r_outer + theme.tick_major_pad + 3.0;
    for &theta in &arc_thetas {
        let (sa, ca) = theta.sin_cos();
        stroke_line(
            surface,
            ox + (r_outer - tick_len) * ca,
            oy - (r_outer - tick_len) * sa,
            ox + r_outer * ca,
            oy - r_outer * sa,
            theme.tick_color,
            theme.tick_major_width,
            &[],
            LineCap::Butt,
        );
        let lbl = format_taylor_angle_tick(theta, unit);
        let lx = ox + corr_lbl_r * ca;
        let ly = oy - corr_lbl_r * sa - 0.32 * theme.tick_label_size * sa;
        let align = if ca > 0.35 {
            TextAlign::Left
        } else if ca < -0.35 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        draw_text_anchored(
            surface,
            fonts,
            &lbl,
            lx,
            ly,
            (theme.tick_label_size * 0.92).max(6.0),
            FontWeight::Normal,
            theme.tick_color,
            align,
            0.0,
        );
    }

    // Correlation axis label along outer arc
    let default_corr_title = match unit {
        TaylorThetaUnit::Corr => "Correlation",
        TaylorThetaUnit::Deg => "Angle (deg)",
        TaylorThetaUnit::Rad => "Angle (rad)",
    };
    let corr_title = match corr_label {
        Some(s) => s.trim(),
        None => default_corr_title,
    };
    if !corr_title.is_empty() {
        if q == 1 {
            let a45 = std::f64::consts::FRAC_PI_4;
            let r_title = r_outer + theme.tick_label_size * 2.1;
            draw_text_anchored(
                surface,
                fonts,
                corr_title,
                ox + r_title * a45.cos(),
                oy - r_title * a45.sin(),
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                45.0,
            );
        } else {
            draw_text_anchored(
                surface,
                fonts,
                corr_title,
                ox,
                (oy - r_outer - theme.tick_label_size * 1.85).max(pb.y + 4.0),
                theme.label_size,
                FontWeight::Normal,
                theme.label_color,
                TextAlign::Center,
                0.0,
            );
        }
    }

    // 7. Titles / labels
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

// ---------------------------------------------------------------------------
// Polar Projection Rendering
// ---------------------------------------------------------------------------

pub(super) fn push_circle_ccw_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    const K: f32 = 0.552_284_8;
    let kr = K * r;
    pb.move_to(cx + r, cy);
    pb.cubic_to(cx + r, cy - kr, cx + kr, cy - r, cx, cy - r);
    pb.cubic_to(cx - kr, cy - r, cx - r, cy - kr, cx - r, cy);
    pb.cubic_to(cx - r, cy + kr, cx - kr, cy + r, cx, cy + r);
    pb.cubic_to(cx + kr, cy + r, cx + r, cy + kr, cx + r, cy);
    pb.close();
}

pub(super) fn format_polar_deg_label(deg: f64, formatter: Option<&FormatterSpec>) -> String {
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
        let d = (norm_deg.round() as i64).rem_euclid(360);
        format!("{d}°")
    } else {
        let s = format!("{norm_deg:.1}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}°")
    }
}

pub(super) fn render_axes_polar(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let polar = &ax.config.polar;
    let theta0_rad = polar.theta0_deg.to_radians();
    let theta_dir = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let to_canvas_rad = |theta_rad: f64| -> f64 { theta0_rad + theta_dir * theta_rad };

    let (a0_deg, a1_deg, is_full_circle) = match polar.thetalim {
        Some((t0, t1)) if t0.is_finite() && t1.is_finite() && (t1 - t0).abs() > 1e-6 => {
            let lo = t0.min(t1);
            let hi = t0.max(t1);
            (lo, hi, (hi - lo) >= 360.0 - 1e-6)
        }
        _ => (0.0, 360.0, true),
    };

    let r_bound_min = ax_layout.y_bounds.0;
    let mut r_max = ax_layout.y_bounds.1;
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

    let r_frac = |r: f64| -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if polar.r_scale_log {
            if r <= 0.0 {
                return None;
            }
            let ln_lo = r_origin.ln();
            let ln_hi = r_max.ln();
            let span = (ln_hi - ln_lo).max(1e-12);
            Some(((r.ln() - ln_lo) / span).max(0.0))
        } else {
            let span = (r_max - r_origin).abs().max(1e-12);
            Some(((r - r_origin) / span).max(0.0))
        }
    };
    let r_inner_frac = if r_origin < r_bound_min {
        r_frac(r_bound_min).unwrap_or(0.0).clamp(0.0, 0.92)
    } else {
        0.0
    };

    let min_dim = pb.width.min(pb.height);
    let inset = (theme.tick_label_size * 2.5).min(0.18 * min_dim);
    let has_theta_label = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let bot_extra = if has_theta_label {
        (theme.label_size + theme.label_pad * 0.6).min(0.12 * pb.height)
    } else {
        0.0
    };
    let avail = Rect::new(
        pb.x + inset,
        pb.y + inset,
        (pb.width - 2.0 * inset).max(8.0),
        (pb.height - 2.0 * inset - bot_extra).max(8.0),
    );

    let (cx, cy, r_outer) = if is_full_circle {
        let r = 0.5 * avail.width.min(avail.height).max(16.0);
        (avail.center_x(), avail.center_y(), r)
    } else {
        let mut ux_min = f64::INFINITY;
        let mut ux_max = f64::NEG_INFINITY;
        let mut vy_min = f64::INFINITY;
        let mut vy_max = f64::NEG_INFINITY;
        if r_inner_frac <= 1e-6 {
            ux_min = 0.0;
            ux_max = 0.0;
            vy_min = 0.0;
            vy_max = 0.0;
        }
        let n_sample = 72usize;
        for k in 0..=n_sample {
            let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_sample as f64);
            let ang = to_canvas_rad(deg.to_radians());
            let (sa, ca) = ang.sin_cos();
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
        let ux_span = (ux_max - ux_min).max(0.15);
        let vy_span = (vy_max - vy_min).max(0.15);
        let r = (avail.width / ux_span).min(avail.height / vy_span).max(8.0);
        let cx = avail.center_x() - 0.5 * (ux_min + ux_max) * r;
        let cy = avail.center_y() - 0.5 * (vy_min + vy_max) * r;
        (cx, cy, r)
    };
    let r_inner_rad = r_inner_frac * r_outer;

    let map_polar = |theta: f64, r: f64| -> Option<[f64; 2]> {
        if !theta.is_finite() {
            return None;
        }
        let frac = r_frac(r)?;
        let rad = frac * r_outer;
        let ang = to_canvas_rad(theta);
        Some([cx + rad * ang.cos(), cy - rad * ang.sin()])
    };

    // Build sector / annulus boundary & clip path
    let n_arc = (((a1_deg - a0_deg).abs() / 2.5).ceil() as usize).clamp(24, 180);
    let sector_pts: Option<Vec<[f64; 2]>> = if is_full_circle {
        None
    } else {
        let mut pts = Vec::with_capacity(if r_inner_rad > 1e-6 {
            2 * n_arc + 2
        } else {
            n_arc + 2
        });
        if r_inner_rad <= 1e-6 {
            pts.push([cx, cy]);
        }
        for k in 0..=n_arc {
            let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_arc as f64);
            let ang = to_canvas_rad(deg.to_radians());
            pts.push([cx + r_outer * ang.cos(), cy - r_outer * ang.sin()]);
        }
        if r_inner_rad > 1e-6 {
            for k in (0..=n_arc).rev() {
                let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_arc as f64);
                let ang = to_canvas_rad(deg.to_radians());
                pts.push([cx + r_inner_rad * ang.cos(), cy - r_inner_rad * ang.sin()]);
            }
        }
        Some(pts)
    };
    let clip_path: Option<Path> = if let Some(ref pts) = sector_pts {
        build_polygon_path(pts)
    } else if r_inner_rad > 1e-6 {
        let mut path_b = PathBuilder::new();
        push_circle_path(&mut path_b, cx as f32, cy as f32, r_outer as f32);
        push_circle_ccw_path(&mut path_b, cx as f32, cy as f32, r_inner_rad as f32);
        path_b.finish()
    } else {
        build_circle_path(cx, cy, r_outer)
    };

    // 1. Background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if bg.a > 0.0 {
        if let Some(ref pts) = sector_pts {
            fill_stroke_polygon(surface, pts, Some(bg), None);
        } else if r_inner_rad > 1e-6 {
            if let Some(ref p) = clip_path {
                surface.set_fill(Some(make_fill(bg)));
                surface.set_stroke(None);
                surface.draw_path(p);
            }
        } else {
            fill_stroke_ellipse(surface, cx, cy, r_outer, r_outer, Some(bg), None);
        }
    }

    // 2. Concentric rings & radial spokes
    let grid_col = theme
        .grid_color
        .with_alpha((theme.grid_color.a * theme.grid_alpha).max(0.12));
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);

    let ring_vals: Vec<(f64, String)> = if polar.r_scale_log
        && matches!(ax.config.yscale, ScaleKind::Linear)
        && ax.config.yticks.is_none()
        && ax.config.y_locator.is_none()
    {
        let log_ticks = compute_ticks(r_origin, r_max, &ScaleKind::Log { base: 10.0 }, 5);
        log_ticks
            .major
            .into_iter()
            .filter(|t| t.value > r_origin * (1.0 + 1e-9) && t.value <= r_max * (1.0 + 1e-9))
            .map(|t| (t.value, t.label))
            .collect()
    } else if !ax_layout.y_ticks.major.is_empty() {
        ax_layout
            .y_ticks
            .major
            .iter()
            .filter(|t| {
                let lo = if r_inner_frac > 1e-6 {
                    r_bound_min
                } else {
                    r_origin
                };
                t.value > lo + 1e-12 && t.value <= r_max + 1e-9
            })
            .map(|t| (t.value, t.label.clone()))
            .collect()
    } else {
        (1..=4)
            .map(|k| {
                let f = k as f64 / 4.0;
                let v = if polar.r_scale_log {
                    (r_origin.ln() + f * (r_max.ln() - r_origin.ln())).exp()
                } else {
                    r_origin + f * (r_max - r_origin)
                };
                (v, format!("{v:.2}"))
            })
            .collect()
    };

    if show_rings {
        for (val, _) in &ring_vals {
            let Some(frac) = r_frac(*val) else {
                continue;
            };
            if frac > r_inner_frac + 0.01 && frac < 0.995 {
                let rad = frac * r_outer;
                if is_full_circle {
                    fill_stroke_ellipse(
                        surface,
                        cx,
                        cy,
                        rad,
                        rad,
                        None,
                        Some((grid_col, theme.grid_linewidth)),
                    );
                } else {
                    let arc_pts: Vec<[f64; 2]> = (0..=n_arc)
                        .map(|k| {
                            let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_arc as f64);
                            let ang = to_canvas_rad(deg.to_radians());
                            [cx + rad * ang.cos(), cy - rad * ang.sin()]
                        })
                        .collect();
                    stroke_polyline(
                        surface,
                        &arc_pts,
                        grid_col,
                        theme.grid_linewidth,
                        &[],
                        false,
                    );
                }
            }
        }
    }

    // Radial spokes + degree labels outside circle/sector
    let step_deg = polar
        .theta_step_deg
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(45.0);
    let spoke_degs: Vec<f64> = if is_full_circle {
        let mut degs = Vec::new();
        let mut k = 0i32;
        loop {
            let d = (k as f64) * step_deg;
            if d >= 360.0 - 1e-6 {
                break;
            }
            degs.push(d);
            k += 1;
            if k > 360 {
                break;
            }
        }
        degs
    } else {
        let k_min = (a0_deg / step_deg).ceil() as i32;
        let k_max = (a1_deg / step_deg).floor() as i32;
        (k_min..=k_max).map(|k| (k as f64) * step_deg).collect()
    };

    let polar_accent = ax.config.x_color.or(ax.config.y_color);
    let polar_edge_col = polar_accent.unwrap_or(theme.axes_edgecolor);
    let polar_theta_tick_col = polar_accent.unwrap_or(theme.tick_color);
    let polar_r_tick_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let polar_r_lbl_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.label_color);
    let polar_theta_lbl_col = polar_accent.unwrap_or(theme.label_color);

    let deg_pad = theme.tick_major_pad + 3.0;
    for deg in spoke_degs {
        let ang = to_canvas_rad(deg.to_radians());
        let cos_a = ang.cos();
        let sin_a = ang.sin();
        if show_spokes {
            stroke_line(
                surface,
                cx + r_inner_rad * cos_a,
                cy - r_inner_rad * sin_a,
                cx + r_outer * cos_a,
                cy - r_outer * sin_a,
                grid_col,
                theme.grid_linewidth,
                &[],
                LineCap::Butt,
            );
        }

        let r_lbl = r_outer + deg_pad;
        let lx = cx + r_lbl * cos_a;
        let ly = cy - r_lbl * sin_a - 0.32 * theme.tick_label_size * sin_a;
        let align = if cos_a > 0.35 {
            TextAlign::Left
        } else if cos_a < -0.35 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        let label = format_polar_deg_label(deg, ax.config.x_formatter.as_ref());
        if !label.is_empty() {
            draw_text_anchored(
                surface,
                fonts,
                &label,
                lx,
                ly,
                theme.tick_label_size,
                FontWeight::Normal,
                polar_theta_tick_col,
                align,
                0.0,
            );
        }
    }

    // Radial tick labels: for partial sectors, place outside start spoke into open cutout
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let r_lbl_data_deg = if !is_full_circle {
        a0_deg
    } else {
        polar.r_label_pos_deg
    };
    let r_lbl_ang = to_canvas_rad(r_lbl_data_deg.to_radians());
    let (ext_nx, ext_ny, r_align) = if !is_full_circle {
        let nx = dir_sign * r_lbl_ang.sin();
        let ny = dir_sign * r_lbl_ang.cos();
        let al = if nx < -0.3 {
            TextAlign::Right
        } else if nx > 0.3 {
            TextAlign::Left
        } else {
            TextAlign::Center
        };
        (nx, ny, al)
    } else {
        (0.0, 0.0, TextAlign::Center)
    };
    let ext_pad = if !is_full_circle { 5.5 } else { 0.0 };
    let r_lbl_fs = theme.tick_label_size * 0.9;
    let thin_radial = r_outer < 55.0;
    let min_r_sep = (r_lbl_fs * 1.45).max(11.5);
    let mut last_r_px: Option<f64> = None;
    let mut placed_r_boxes: Vec<(f64, f64, f64, f64)> = Vec::new();
    let min_frac = if !is_full_circle && r_inner_frac > 0.01 {
        r_inner_frac - 0.01
    } else {
        r_inner_frac + 0.05
    };
    for (val, lbl) in &ring_vals {
        let Some(frac) = r_frac(*val) else {
            continue;
        };
        if frac >= min_frac && frac <= 1.0 + 1e-6 && !lbl.is_empty() {
            let rad = frac * r_outer;
            let lx = cx + rad * r_lbl_ang.cos() + ext_nx * ext_pad;
            let ly = cy - rad * r_lbl_ang.sin() + ext_ny * ext_pad
                - if is_full_circle { 2.0 } else { 0.0 };
            if thin_radial {
                if let Some(prev_r) = last_r_px
                    && (rad - prev_r).abs() < min_r_sep
                {
                    continue;
                }
                let (tw, th) = estimate_text_size(lbl, r_lbl_fs, false);
                let (x0, y0, x1, y1) = (lx - 0.5 * tw, ly - 0.5 * th, lx + 0.5 * tw, ly + 0.5 * th);
                if placed_r_boxes.iter().any(|&(ox0, oy0, ox1, oy1)| {
                    x0 < ox1 + 2.0 && x1 + 2.0 > ox0 && y0 < oy1 + 1.5 && y1 + 1.5 > oy0
                }) {
                    continue;
                }
                placed_r_boxes.push((x0, y0, x1, y1));
                last_r_px = Some(rad);
            }
            draw_text_anchored(
                surface,
                fonts,
                lbl,
                lx,
                ly,
                r_lbl_fs,
                FontWeight::Normal,
                polar_r_tick_col,
                r_align,
                0.0,
            );
        }
    }

    let polar_mapper = PolarMapperPdf {
        cx,
        cy,
        r_outer,
        r_origin,
        r_max,
        r_scale_log: polar.r_scale_log,
        theta0_rad,
        theta_dir,
        a0_deg,
        a1_deg,
        is_full_circle,
    };

    // 3. Polar data series, patches & annotations clipped to outer circle/sector
    with_path_clip(surface, clip_path.as_ref(), |surface| {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        for idx in order {
            render_polar_series(
                surface,
                spec,
                &ax.series[idx],
                &polar_mapper,
                &ax.config.color_norm,
                theme,
            );
        }

        // Patches mapped to polar coordinates
        for patch in &ax.patches {
            match patch {
                PatchSpec::HLine {
                    y,
                    color,
                    linewidth,
                    linestyle,
                    alpha,
                    ..
                } => {
                    if let Some(frac) = r_frac(*y)
                        && frac > 0.0
                        && *linestyle != LineStyle::None
                        && *linewidth > 0.0
                    {
                        let rad = frac * r_outer;
                        let n_seg = 96usize;
                        let pts: Vec<[f64; 2]> = (0..=n_seg)
                            .map(|k| {
                                let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_seg as f64);
                                let a = to_canvas_rad(deg.to_radians());
                                [cx + rad * a.cos(), cy - rad * a.sin()]
                            })
                            .collect();
                        let dash = linestyle.dash_array(*linewidth);
                        stroke_polyline(
                            surface,
                            &pts,
                            color.with_alpha(color.a * *alpha),
                            *linewidth,
                            &dash,
                            is_full_circle,
                        );
                    }
                }
                PatchSpec::VLine {
                    x,
                    ymin_frac,
                    ymax_frac,
                    color,
                    linewidth,
                    linestyle,
                    alpha,
                    ..
                } => {
                    let r_start = r_inner_rad + ymin_frac * (r_outer - r_inner_rad);
                    let r_end = r_inner_rad + ymax_frac * (r_outer - r_inner_rad);
                    let a = to_canvas_rad(*x);
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_line(
                        surface,
                        cx + r_start * a.cos(),
                        cy - r_start * a.sin(),
                        cx + r_end * a.cos(),
                        cy - r_end * a.sin(),
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        LineCap::Butt,
                    );
                }
                PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    ..
                } => {
                    let pts: Vec<[f64; 2]> = points
                        .iter()
                        .filter_map(|p| map_polar(p[0], p[1]))
                        .collect();
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_polygon(surface, &pts, fill, stroke);
                }
                PatchSpec::Arrow {
                    x,
                    y,
                    xytext,
                    text,
                    color,
                    linewidth,
                    head_length,
                    head_width,
                    font_size,
                    ..
                } => {
                    if let (Some(p_tail), Some(p_tip)) =
                        (map_polar(xytext[0], xytext[1]), map_polar(*x, *y))
                    {
                        if *linewidth > 0.0 {
                            if let Some(base) = draw_arrowhead(
                                surface,
                                p_tail,
                                p_tip,
                                *color,
                                head_length.max(1.5),
                                head_width.max(1.5),
                                0.65,
                            ) {
                                stroke_line(
                                    surface,
                                    p_tail[0],
                                    p_tail[1],
                                    base[0],
                                    base[1],
                                    *color,
                                    linewidth.max(0.5),
                                    &[],
                                    LineCap::Butt,
                                );
                            }
                        } else {
                            draw_arrowhead(
                                surface,
                                p_tail,
                                p_tip,
                                *color,
                                head_length.max(1.5),
                                head_width.max(1.5),
                                f64::INFINITY,
                            );
                        }
                        if let Some(txt) = text.as_deref().filter(|s| !s.is_empty()) {
                            draw_text_anchored(
                                surface,
                                fonts,
                                txt,
                                p_tail[0],
                                p_tail[1],
                                font_size.unwrap_or(theme.font_size),
                                FontWeight::Normal,
                                *color,
                                TextAlign::Center,
                                0.0,
                            );
                        }
                    }
                }
                PatchSpec::HSpan {
                    ymin,
                    ymax,
                    color,
                    alpha,
                    edgecolor,
                    ..
                } => {
                    let r_a = r_frac(*ymin).unwrap_or(0.0) * r_outer;
                    let r_b = r_frac(*ymax).unwrap_or(0.0) * r_outer;
                    let (ri, ro) = (r_a.min(r_b), r_a.max(r_b));
                    let n_seg = 96usize;
                    let mut poly = Vec::with_capacity((n_seg + 1) * 2);
                    for k in 0..=n_seg {
                        let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_seg as f64);
                        let a = to_canvas_rad(deg.to_radians());
                        poly.push([cx + ro * a.cos(), cy - ro * a.sin()]);
                    }
                    for k in (0..=n_seg).rev() {
                        let deg = a0_deg + (a1_deg - a0_deg) * (k as f64 / n_seg as f64);
                        let a = to_canvas_rad(deg.to_radians());
                        poly.push([cx + ri * a.cos(), cy - ri * a.sin()]);
                    }
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && theme.patch_linewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), theme.patch_linewidth));
                    fill_stroke_polygon(surface, &poly, fill, stroke);
                }
                PatchSpec::VSpan {
                    xmin,
                    xmax,
                    ymin_frac,
                    ymax_frac,
                    color,
                    alpha,
                    edgecolor,
                    ..
                } => {
                    let r_start = r_inner_rad + ymin_frac * (r_outer - r_inner_rad);
                    let r_end = r_inner_rad + ymax_frac * (r_outer - r_inner_rad);
                    let n_arc_span = 24usize;
                    let mut poly = Vec::with_capacity((n_arc_span + 1) * 2);
                    for k in 0..=n_arc_span {
                        let a = to_canvas_rad(xmin + (xmax - xmin) * k as f64 / n_arc_span as f64);
                        poly.push([cx + r_end * a.cos(), cy - r_end * a.sin()]);
                    }
                    for k in (0..=n_arc_span).rev() {
                        let a = to_canvas_rad(xmin + (xmax - xmin) * k as f64 / n_arc_span as f64);
                        poly.push([cx + r_start * a.cos(), cy - r_start * a.sin()]);
                    }
                    let fill = Some(color.with_alpha(color.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && theme.patch_linewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), theme.patch_linewidth));
                    fill_stroke_polygon(surface, &poly, fill, stroke);
                }
                PatchSpec::Rect {
                    x,
                    y,
                    width,
                    height,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    ..
                } => {
                    let corners = [
                        [*x, *y],
                        [*x + *width, *y],
                        [*x + *width, *y + *height],
                        [*x, *y + *height],
                    ];
                    let pts: Vec<[f64; 2]> = corners
                        .iter()
                        .filter_map(|p| map_polar(p[0], p[1]))
                        .collect();
                    let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                    let stroke = edgecolor
                        .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                        .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                    fill_stroke_polygon(surface, &pts, fill, stroke);
                }
                PatchSpec::Circle {
                    cx: pcx,
                    cy: pcy,
                    radius,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    ..
                } => {
                    if let Some(center) = map_polar(*pcx, *pcy) {
                        let span = (r_max - r_origin).abs().max(1e-12);
                        let rad = (radius / span) * r_outer;
                        let fill = Some(facecolor.with_alpha(facecolor.a * *alpha));
                        let stroke = edgecolor
                            .filter(|c| c.a > 0.0 && *edgewidth > 0.0)
                            .map(|c| (c.with_alpha(c.a * *alpha), *edgewidth));
                        fill_stroke_ellipse(surface, center[0], center[1], rad, rad, fill, stroke);
                    }
                }
            }
        }

        // Clipped annotations
        for ann in &ax.annotations {
            if !ann.effective_clip_on() {
                continue;
            }
            let pos = if ann.in_axes_fraction {
                Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
            } else {
                map_polar(ann.x, ann.y)
            };
            if let Some([ax_x, ax_y]) = pos {
                draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
            }
        }

        Ok(())
    })?;

    // Unclipped annotations (outside polar clip)
    for ann in &ax.annotations {
        if ann.effective_clip_on() {
            continue;
        }
        let pos = if ann.in_axes_fraction {
            Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
        } else {
            map_polar(ann.x, ann.y)
        };
        if let Some([ax_x, ax_y]) = pos {
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }

    // 4. Outer circle / sector border (controlled by `show_r_border`)
    if polar.show_r_border {
        if let Some(ref pts) = sector_pts {
            stroke_polyline(
                surface,
                pts,
                polar_edge_col,
                theme.axes_linewidth,
                &[],
                true,
            );
        } else {
            fill_stroke_ellipse(
                surface,
                cx,
                cy,
                r_outer,
                r_outer,
                None,
                Some((polar_edge_col, theme.axes_linewidth)),
            );
            if r_inner_rad > 1e-6 {
                fill_stroke_ellipse(
                    surface,
                    cx,
                    cy,
                    r_inner_rad,
                    r_inner_rad,
                    None,
                    Some((polar_edge_col, theme.axes_linewidth)),
                );
            }
        }
    }

    // 4b. Radial and angular labels from PolarConfig
    if let Some(rlbl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let mid_r = 0.5 * (r_inner_rad + r_outer);
        let ux = r_lbl_ang.cos();
        let uy = -r_lbl_ang.sin();
        // Perpendicular offset away from the radial tick numbers
        let px_off = -uy;
        let py_off = ux;
        let perp = theme.tick_label_size * 1.15;
        let lx = cx + mid_r * ux + perp * px_off;
        let ly = cy + mid_r * uy + perp * py_off;
        let mut rot_deg = -r_lbl_ang.to_degrees();
        rot_deg = ((rot_deg + 180.0).rem_euclid(360.0)) - 180.0;
        if rot_deg > 90.0 {
            rot_deg -= 180.0;
        } else if rot_deg <= -90.0 {
            rot_deg += 180.0;
        }
        draw_text_anchored(
            surface,
            fonts,
            rlbl,
            lx,
            ly,
            theme.label_size,
            FontWeight::Normal,
            polar_r_lbl_col,
            TextAlign::Center,
            rot_deg,
        );
    }

    if let Some(tlbl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let ty = (pb.bottom() - 0.45 * theme.label_size)
            .max(avail.bottom() + deg_pad + theme.tick_label_size * 1.0);
        draw_text_anchored(
            surface,
            fonts,
            tlbl,
            pb.center_x(),
            ty,
            theme.label_size,
            FontWeight::Normal,
            polar_theta_lbl_col,
            TextAlign::Center,
            0.0,
        );
    }

    // 5. Titles / labels
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

pub(super) struct PolarMapperPdf {
    cx: f64,
    cy: f64,
    r_outer: f64,
    r_origin: f64,
    r_max: f64,
    r_scale_log: bool,
    theta0_rad: f64,
    theta_dir: f64,
    a0_deg: f64,
    a1_deg: f64,
    is_full_circle: bool,
}

impl PolarMapperPdf {
    #[inline]
    fn screen_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    #[inline]
    fn r_frac(&self, r: f64) -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if self.r_scale_log {
            if r <= 0.0 {
                return None;
            }
            let ln_lo = self.r_origin.ln();
            let ln_hi = self.r_max.ln();
            let span = (ln_hi - ln_lo).max(1e-12);
            Some(((r.ln() - ln_lo) / span).max(0.0))
        } else {
            let span = (self.r_max - self.r_origin).abs().max(1e-12);
            Some(((r - self.r_origin) / span).max(0.0))
        }
    }

    #[inline]
    fn r_to_px(&self, r: f64) -> Option<f64> {
        Some(self.r_frac(r)? * self.r_outer)
    }

    #[inline]
    fn map_point(&self, theta_rad: f64, r: f64) -> Option<[f64; 2]> {
        if !theta_rad.is_finite() {
            return None;
        }
        let rad = self.r_to_px(r)?;
        let ang = self.screen_angle(theta_rad);
        let px = self.cx + rad * ang.cos();
        let py = self.cy - rad * ang.sin();
        if px.is_finite() && py.is_finite() {
            Some([px, py])
        } else {
            None
        }
    }
}

pub(super) fn append_polar_subdivided_edge(
    pts_out: &mut Vec<[f64; 2]>,
    a: [f64; 2],
    b: [f64; 2],
    mapper: &PolarMapperPdf,
) -> bool {
    let dtheta = (b[0] - a[0]).abs();
    let steps = ((dtheta / 0.15).ceil() as usize).clamp(1, 16);
    for s in 1..=steps {
        let t = s as f64 / steps as f64;
        let th = a[0] + t * (b[0] - a[0]);
        let rv = a[1] + t * (b[1] - a[1]);
        if let Some(mp) = mapper.map_point(th, rv) {
            pts_out.push(mp);
        } else {
            return false;
        }
    }
    true
}

pub(super) fn render_polar_series(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    series: &SeriesSpec,
    polar_mapper: &PolarMapperPdf,
    color_norm: &ColorNorm,
    theme: &Theme,
) {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            markerfacecolor,
            markeredgecolor,
            markeredgewidth,
            alpha,
            ..
        } => {
            let c = color.with_alpha(color.a * *alpha);
            let n = x.len().min(y.len());
            let mut mapped_pts = Vec::new();
            let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
            let mut cur: Vec<[f64; 2]> = Vec::new();

            for i in 0..n {
                if let Some(pt) = polar_mapper.map_point(x[i], y[i]) {
                    mapped_pts.push(pt);
                    cur.push(pt);
                } else if !cur.is_empty() {
                    segments.push(std::mem::take(&mut cur));
                }
            }
            if !cur.is_empty() {
                segments.push(cur);
            }

            if *linestyle != LineStyle::None && *linewidth > 0.0 {
                let dash = linestyle.dash_array(*linewidth);
                for seg in segments {
                    stroke_polyline(surface, &seg, c, *linewidth, &dash, false);
                }
            }
            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r = 0.5 * *markersize;
                let mfc_base = markerfacecolor.unwrap_or(*color);
                let mfc = mfc_base.with_alpha(mfc_base.a * *alpha);
                let mew = markeredgewidth
                    .filter(|w| w.is_finite() && *w >= 0.0)
                    .unwrap_or(if markeredgecolor.is_some() { 0.8 } else { 0.0 });
                let medge = markeredgecolor
                    .filter(|ec| ec.a > 0.0 && (mew > 0.0 || marker.is_stroke_only()))
                    .map(|ec| (ec.with_alpha(ec.a * *alpha), mew));
                for pt in mapped_pts {
                    draw_marker(surface, pt[0], pt[1], r, *marker, mfc, medge);
                }
            }
        }

        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            let cmap = c_values.as_ref().map(|_| {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                resolve_colormap(spec, name, &theme.cmap_sequential)
            });
            let (cmin, cmax) = if let Some(cv) = c_values {
                let (dmin, dmax) = finite_minmax(cv);
                (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
            } else {
                (0.0, 1.0)
            };
            let default_area = theme.marker_size * theme.marker_size;
            let edge = edgecolor
                .filter(|ec| ec.a > 0.0 && (*edgewidth > 0.0 || marker.is_stroke_only()))
                .map(|ec| (ec.with_alpha(ec.a * *alpha), (*edgewidth).max(0.0)));

            if *marker != MarkerShape::None {
                if marker.is_stroke_only() {
                    let is_hv_line = matches!(marker, MarkerShape::HLine | MarkerShape::VLine);
                    let mut batcher =
                        StrokePathBatcher::with_capacity(if c_values.is_some() { 256 } else { 4 });
                    let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
                    for i in 0..n {
                        let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let r = 0.5 * area.sqrt();
                        let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                            let val = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !val.is_finite() {
                                continue;
                            }
                            let base = cm.sample(color_norm.normalize(val, cmin, cmax));
                            base.with_alpha(base.a * *alpha)
                        } else {
                            color.with_alpha(color.a * *alpha)
                        };
                        let bucket_col =
                            edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
                        let sw = if is_hv_line {
                            (r * 0.45).max(edge_w).max(0.8)
                        } else {
                            edge.filter(|(_, w)| *w > 0.0)
                                .map(|(_, w)| w)
                                .unwrap_or(1.1)
                                .max(0.8)
                        };
                        push_marker_to_builder(
                            batcher.bucket_mut(bucket_col, sw),
                            px as f32,
                            py as f32,
                            r as f32,
                            *marker,
                        );
                    }
                    let cap = if is_hv_line {
                        LineCap::Butt
                    } else {
                        LineCap::Round
                    };
                    batcher.flush_stroke_cap(surface, cap);
                } else {
                    let mut batcher =
                        ColorPathBatcher::with_capacity(if c_values.is_some() { 256 } else { 1 });
                    for i in 0..n {
                        let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) else {
                            continue;
                        };
                        let area = if sizes.is_empty() {
                            default_area
                        } else if sizes.len() == 1 {
                            sizes[0]
                        } else {
                            sizes.get(i).copied().unwrap_or(default_area)
                        };
                        if !area.is_finite() || area <= 0.0 {
                            continue;
                        }
                        let r = 0.5 * area.sqrt();
                        let fill = if let (Some(cv), Some(cm)) = (c_values, &cmap) {
                            let val = cv.get(i).copied().unwrap_or(f64::NAN);
                            if !val.is_finite() {
                                continue;
                            }
                            let base = cm.sample(color_norm.normalize(val, cmin, cmax));
                            base.with_alpha(base.a * *alpha)
                        } else {
                            color.with_alpha(color.a * *alpha)
                        };
                        push_marker_to_builder(
                            batcher.bucket_mut(fill),
                            px as f32,
                            py as f32,
                            r as f32,
                            *marker,
                        );
                    }
                    batcher.flush_fill_stroke(surface, edge, None);
                }
            }
        }

        SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width,
            color,
            edgecolor,
            edgewidth,
            alpha,
            ..
        } => {
            let n = positions.len().min(heights.len());
            let half_w = 0.5 * width.abs();
            let fill = color.with_alpha(color.a * *alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * *alpha), *edgewidth));

            for i in 0..n {
                let th = positions[i];
                let h = heights[i];
                let b = bottoms
                    .as_ref()
                    .and_then(|bs| bs.get(i).copied())
                    .unwrap_or(0.0);
                if !th.is_finite() || !h.is_finite() || !b.is_finite() {
                    continue;
                }
                let r0 = b.min(b + h);
                let r1 = b.max(b + h);
                let th0 = th - half_w;
                let th1 = th + half_w;
                let n_arc = ((width.abs().to_degrees() / 4.0).ceil() as usize).clamp(3, 32);
                let mut poly = Vec::with_capacity((n_arc + 1) * 2);
                for k in 0..=n_arc {
                    let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
                    if let Some(p) = polar_mapper.map_point(a, r1) {
                        poly.push(p);
                    }
                }
                if r0.abs() > 1e-12 {
                    for k in (0..=n_arc).rev() {
                        let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
                        if let Some(p) = polar_mapper.map_point(a, r0) {
                            poly.push(p);
                        }
                    }
                } else if let Some(origin) = polar_mapper
                    .map_point(th, 0.0)
                    .or_else(|| polar_mapper.map_point(th, polar_mapper.r_origin))
                {
                    poly.push(origin);
                }
                fill_stroke_polygon(surface, &poly, Some(fill), stroke);
            }
        }

        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            ..
        } => {
            let n = x.len().min(y1.len()).min(y2.len());
            let fill = color.with_alpha(color.a * *alpha);
            let stroke = edgecolor
                .filter(|ec| ec.a > 0.0 && *edgewidth > 0.0)
                .map(|ec| (ec.with_alpha(ec.a * *alpha), *edgewidth));

            let mut top: Vec<[f64; 2]> = Vec::new();
            let mut bot: Vec<[f64; 2]> = Vec::new();

            let flush =
                |surface: &mut Surface<'_>, top: &mut Vec<[f64; 2]>, bot: &mut Vec<[f64; 2]>| {
                    if top.len() >= 2 {
                        let mut poly = std::mem::take(top);
                        poly.extend(bot.drain(..).rev());
                        fill_stroke_polygon(surface, &poly, Some(fill), stroke);
                    } else {
                        top.clear();
                        bot.clear();
                    }
                };

            for i in 0..n {
                if let (Some(p1), Some(p2)) = (
                    polar_mapper.map_point(x[i], y1[i]),
                    polar_mapper.map_point(x[i], y2[i]),
                ) {
                    top.push(p1);
                    bot.push(p2);
                } else {
                    flush(surface, &mut top, &mut bot);
                }
            }
            flush(surface, &mut top, &mut bot);
        }

        SeriesSpec::ErrorBar {
            x,
            y,
            xerr,
            yerr,
            color,
            linewidth,
            capsize,
            marker,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return;
            }
            let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
            let c = color.with_alpha(eff_alpha);
            let lw = linewidth.max(0.8);

            // Optional connecting data line
            if *linewidth > 0.0 && eff_alpha > 0.0 {
                let mut segments: Vec<Vec<[f64; 2]>> = Vec::new();
                let mut cur: Vec<[f64; 2]> = Vec::new();
                for i in 0..n {
                    if let Some(pt) = polar_mapper.map_point(x[i], y[i]) {
                        cur.push(pt);
                    } else if !cur.is_empty() {
                        segments.push(std::mem::take(&mut cur));
                    }
                }
                if !cur.is_empty() {
                    segments.push(cur);
                }
                for seg in segments {
                    stroke_polyline(surface, &seg, c, *linewidth, &[], false);
                }
            }

            for i in 0..n {
                if !x[i].is_finite() || !y[i].is_finite() {
                    continue;
                }
                if polar_mapper.map_point(x[i], y[i]).is_none() {
                    continue;
                }
                let ang = polar_mapper.screen_angle(x[i]);
                let et_x = polar_mapper.theta_dir * -ang.sin();
                let et_y = polar_mapper.theta_dir * -ang.cos();

                // Radial error whiskers (yerr) along constant theta with perpendicular caps
                if let Some(ye) = yerr.as_deref()
                    && let Some(&err) = ye.get(i)
                    && err.is_finite()
                    && err >= 0.0
                {
                    let p_lo = polar_mapper
                        .map_point(x[i], y[i] - err)
                        .or_else(|| polar_mapper.map_point(x[i], polar_mapper.r_origin));
                    let p_hi = polar_mapper.map_point(x[i], y[i] + err);
                    if let (Some([x0, y0]), Some([x1, y1])) = (p_lo, p_hi) {
                        stroke_line(surface, x0, y0, x1, y1, c, lw, &[], LineCap::Round);
                        if *capsize > 0.0 {
                            stroke_line(
                                surface,
                                x0 - capsize * et_x,
                                y0 - capsize * et_y,
                                x0 + capsize * et_x,
                                y0 + capsize * et_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                            stroke_line(
                                surface,
                                x1 - capsize * et_x,
                                y1 - capsize * et_y,
                                x1 + capsize * et_x,
                                y1 + capsize * et_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                        }
                    }
                }

                // Angular error arcs (xerr) at constant r with radial caps
                if let Some(xe) = xerr.as_deref()
                    && let Some(&err) = xe.get(i)
                    && err.is_finite()
                    && err > 0.0
                    && let Some(pr) = polar_mapper.r_to_px(y[i])
                    && pr > 0.25
                {
                    let sa0 = polar_mapper.screen_angle(x[i] - err);
                    let sa1 = polar_mapper.screen_angle(x[i] + err);
                    let (ta, tb) = if sa0 <= sa1 { (sa0, sa1) } else { (sa1, sa0) };
                    let sweep = (tb - ta).abs();
                    if sweep >= TAU - 2e-4 {
                        fill_stroke_ellipse(
                            surface,
                            polar_mapper.cx,
                            polar_mapper.cy,
                            pr,
                            pr,
                            None,
                            Some((c, lw)),
                        );
                    } else {
                        let steps = ((sweep / 0.08).ceil() as usize).clamp(4, 96);
                        let mut arc_pts = Vec::with_capacity(steps + 1);
                        for s in 0..=steps {
                            let a = ta + (tb - ta) * (s as f64 / steps as f64);
                            arc_pts.push([
                                polar_mapper.cx + pr * a.cos(),
                                polar_mapper.cy - pr * a.sin(),
                            ]);
                        }
                        stroke_polyline(surface, &arc_pts, c, lw, &[], false);
                        if *capsize > 0.0 {
                            let [x0, y0] = arc_pts[0];
                            let [x1, y1] = *arc_pts.last().unwrap();
                            let (er0_x, er0_y) = (ta.cos(), -ta.sin());
                            let (er1_x, er1_y) = (tb.cos(), -tb.sin());
                            stroke_line(
                                surface,
                                x0 - capsize * er0_x,
                                y0 - capsize * er0_y,
                                x0 + capsize * er0_x,
                                y0 + capsize * er0_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                            stroke_line(
                                surface,
                                x1 - capsize * er1_x,
                                y1 - capsize * er1_y,
                                x1 + capsize * er1_x,
                                y1 + capsize * er1_y,
                                c,
                                lw,
                                &[],
                                LineCap::Round,
                            );
                        }
                    }
                }
            }

            if *marker != MarkerShape::None && *markersize > 0.0 {
                let r_m = 0.5 * *markersize;
                for i in 0..n {
                    if let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) {
                        draw_marker(surface, px, py, r_m, *marker, c, None);
                    }
                }
            }
        }

        SeriesSpec::Stem {
            x,
            y,
            baseline,
            line_color,
            marker_color,
            linewidth,
            markersize,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len());
            if n == 0 {
                return;
            }
            let lw = linewidth.max(0.5);
            let lc = line_color.with_alpha((line_color.a * *alpha).clamp(0.0, 1.0));
            let mc = marker_color.with_alpha((marker_color.a * *alpha).clamp(0.0, 1.0));
            let base_r = if baseline.is_finite() && polar_mapper.r_to_px(*baseline).is_some() {
                *baseline
            } else {
                polar_mapper.r_origin
            };

            // Optional baseline circle or sector arc when baseline lies outside the pole
            if let Some(pr_base) = polar_mapper.r_to_px(base_r)
                && pr_base > 0.5
            {
                let base_col = lc.with_alpha((lc.a * 0.75).clamp(0.0, 1.0));
                let base_lw = (lw * 0.85).max(0.5);
                if base_col.a > 0.0 {
                    if polar_mapper.is_full_circle {
                        fill_stroke_ellipse(
                            surface,
                            polar_mapper.cx,
                            polar_mapper.cy,
                            pr_base,
                            pr_base,
                            None,
                            Some((base_col, base_lw)),
                        );
                    } else {
                        let span_deg = (polar_mapper.a1_deg - polar_mapper.a0_deg).abs();
                        let n_seg = ((span_deg / 2.5).ceil() as usize).clamp(16, 180);
                        let arc_pts: Vec<[f64; 2]> = (0..=n_seg)
                            .map(|k| {
                                let deg = polar_mapper.a0_deg
                                    + (polar_mapper.a1_deg - polar_mapper.a0_deg)
                                        * (k as f64 / n_seg as f64);
                                let a = polar_mapper.screen_angle(deg.to_radians());
                                [
                                    polar_mapper.cx + pr_base * a.cos(),
                                    polar_mapper.cy - pr_base * a.sin(),
                                ]
                            })
                            .collect();
                        stroke_polyline(surface, &arc_pts, base_col, base_lw, &[], false);
                    }
                }
            }

            for i in 0..n {
                if let (Some(p0), Some(p1)) = (
                    polar_mapper.map_point(x[i], base_r),
                    polar_mapper.map_point(x[i], y[i]),
                ) {
                    stroke_line(
                        surface,
                        p0[0],
                        p0[1],
                        p1[0],
                        p1[1],
                        lc,
                        lw,
                        &[],
                        LineCap::Round,
                    );
                    if *markersize > 0.0 {
                        draw_marker(
                            surface,
                            p1[0],
                            p1[1],
                            0.5 * *markersize,
                            MarkerShape::Circle,
                            mc,
                            None,
                        );
                    }
                }
            }
        }

        SeriesSpec::Contour {
            x,
            y,
            z,
            nrows,
            ncols,
            levels,
            filled,
            extend,
            colormap,
            vmin,
            vmax,
            linewidth,
            alpha,
            ..
        } => {
            if *nrows < 2 || *ncols < 2 || z.len() != *nrows * *ncols {
                return;
            }
            let is_1d = x.len() == *ncols && y.len() == *nrows;
            let is_2d = x.len() == *nrows * *ncols && y.len() == *nrows * *ncols;
            if !is_1d && !is_2d {
                return;
            }
            let cmap = resolve_colormap(spec, colormap, &theme.cmap_sequential);
            let (zmin, zmax) = finite_minmax(z);

            let mut resolved_levels: Vec<f64> =
                levels.iter().copied().filter(|v| v.is_finite()).collect();
            resolved_levels.sort_by(|a, b| a.total_cmp(b));
            resolved_levels.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
            if resolved_levels.is_empty() || (*filled && resolved_levels.len() < 2) {
                let nice: Vec<f64> = compute_ticks(zmin, zmax, &ScaleKind::Linear, 9)
                    .major
                    .into_iter()
                    .map(|t| t.value)
                    .filter(|v| v.is_finite())
                    .collect();
                if nice.len() >= 2 {
                    resolved_levels = nice;
                } else {
                    let n_auto = 8usize;
                    let span = if (zmax - zmin).abs() < 1e-15 {
                        1.0
                    } else {
                        zmax - zmin
                    };
                    resolved_levels = (0..=n_auto)
                        .map(|i| zmin + span * (i as f64 / n_auto as f64))
                        .collect();
                }
            }
            if resolved_levels.is_empty() {
                return;
            }

            let default_vmin = resolved_levels.first().copied().unwrap_or(zmin);
            let default_vmax = resolved_levels.last().copied().unwrap_or(zmax);
            let lo = vmin.filter(|v| v.is_finite()).unwrap_or(default_vmin);
            let hi = vmax.filter(|v| v.is_finite()).unwrap_or(default_vmax);

            if *filled {
                let n_inner = resolved_levels.len().saturating_sub(1);
                if n_inner == 0 {
                    return;
                }
                let extend_min = matches!(extend, ColorbarExtend::Min | ColorbarExtend::Both);
                let extend_max = matches!(extend, ColorbarExtend::Max | ColorbarExtend::Both);
                let first = resolved_levels[0];
                let last = resolved_levels[n_inner];
                let lo_sentinel = zmin.min(first) - 1e6;
                let hi_sentinel = zmax.max(last) + 1e6;

                let mut bands: Vec<(f64, f64, Color)> =
                    Vec::with_capacity(n_inner + usize::from(extend_min) + usize::from(extend_max));
                if extend_min {
                    bands.push((lo_sentinel, first, cmap.sample(0.0)));
                }
                for b in 0..n_inner {
                    let blo = resolved_levels[b];
                    let bhi = resolved_levels[b + 1];
                    let mid = 0.5 * (blo + bhi);
                    bands.push((blo, bhi, cmap.sample(color_norm.normalize(mid, lo, hi))));
                }
                if extend_max {
                    bands.push((last, hi_sentinel, cmap.sample(1.0)));
                }

                let mut band_builders: Vec<PathBuilder> =
                    (0..bands.len()).map(|_| PathBuilder::new()).collect();
                let last_band_idx = bands.len() - 1;

                let get_pt = |row: usize, col: usize| -> ([f64; 2], f64) {
                    let v = z[row * *ncols + col];
                    if is_1d {
                        ([x[col], y[row]], v)
                    } else {
                        let idx = row * *ncols + col;
                        ([x[idx], y[idx]], v)
                    }
                };

                for row in 0..(*nrows - 1) {
                    for col in 0..(*ncols - 1) {
                        let (p0, v0) = get_pt(row, col);
                        let (p1, v1) = get_pt(row, col + 1);
                        let (p2, v2) = get_pt(row + 1, col + 1);
                        let (p3, v3) = get_pt(row + 1, col);
                        if !v0.is_finite()
                            || !v1.is_finite()
                            || !v2.is_finite()
                            || !v3.is_finite()
                            || !p0[0].is_finite()
                            || !p0[1].is_finite()
                            || !p1[0].is_finite()
                            || !p1[1].is_finite()
                            || !p2[0].is_finite()
                            || !p2[1].is_finite()
                            || !p3[0].is_finite()
                            || !p3[1].is_finite()
                        {
                            continue;
                        }

                        let tris = [
                            [(p0, v0), (p1, v1), (p2, v2)],
                            [(p0, v0), (p2, v2), (p3, v3)],
                        ];
                        for tri in &tris {
                            let tmin = tri[0].1.min(tri[1].1).min(tri[2].1);
                            let tmax = tri[0].1.max(tri[1].1).max(tri[2].1);
                            for (b, &(blo, bhi, _)) in bands.iter().enumerate() {
                                if extend_min && b == 0 {
                                    if tmin >= first {
                                        continue;
                                    }
                                } else if extend_max && b == last_band_idx {
                                    if tmax <= last {
                                        continue;
                                    }
                                } else if tmax < blo || tmin > bhi {
                                    continue;
                                }
                                let poly = clip_tri_scalar_band(tri, blo, bhi);
                                if poly.len() < 3 {
                                    continue;
                                }
                                let Some(first_pt) = polar_mapper.map_point(poly[0][0], poly[0][1])
                                else {
                                    continue;
                                };
                                let mut mapped = Vec::with_capacity(poly.len() * 2);
                                mapped.push(first_pt);
                                let mut all_ok = true;
                                for k in 0..poly.len() {
                                    let a = poly[k];
                                    let b_pt = poly[(k + 1) % poly.len()];
                                    if !append_polar_subdivided_edge(
                                        &mut mapped,
                                        a,
                                        b_pt,
                                        polar_mapper,
                                    ) {
                                        all_ok = false;
                                        break;
                                    }
                                }
                                if all_ok && mapped.len() >= 3 {
                                    push_polygon_to_builder(&mut band_builders[b], &mapped);
                                }
                            }
                        }
                    }
                }

                for ((_, _, col), pb) in bands.into_iter().zip(band_builders) {
                    let fill_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if fill_col.a <= 0.0 {
                        continue;
                    }
                    if let Some(path) = pb.finish() {
                        surface.set_fill(Some(make_fill(fill_col)));
                        surface.set_stroke(None);
                        surface.draw_path(&path);
                    }
                }
            } else {
                let contour_levels = compute_contours(x, y, z, *nrows, *ncols, &resolved_levels);
                let lw = linewidth.max(0.5);
                let neg_dashed = colormap.starts_with("__mono_dash_");
                for cl in contour_levels {
                    let col = cmap.sample(color_norm.normalize(cl.level, lo, hi));
                    let stroke_col = col.with_alpha((col.a * *alpha).clamp(0.0, 1.0));
                    if stroke_col.a <= 0.0 {
                        continue;
                    }
                    let dash: &[f64] = if neg_dashed && cl.level < 0.0 {
                        &[4.5, 3.0]
                    } else {
                        &[]
                    };
                    for poly in &cl.polylines {
                        if poly.len() < 2 {
                            continue;
                        }
                        let mut cur: Vec<[f64; 2]> = Vec::new();
                        let mut prev_raw: Option<[f64; 2]> = None;
                        for &[th, rv] in poly {
                            if let Some(mp) = polar_mapper.map_point(th, rv) {
                                if let Some([pth, prv]) = prev_raw {
                                    let steps =
                                        (((th - pth).abs() / 0.15).ceil() as usize).clamp(1, 16);
                                    for s in 1..=steps {
                                        let t = s as f64 / steps as f64;
                                        if let Some(sp) = polar_mapper
                                            .map_point(pth + t * (th - pth), prv + t * (rv - prv))
                                        {
                                            cur.push(sp);
                                        }
                                    }
                                } else {
                                    cur.push(mp);
                                }
                                prev_raw = Some([th, rv]);
                            } else {
                                if cur.len() >= 2 {
                                    stroke_polyline(surface, &cur, stroke_col, lw, dash, false);
                                }
                                cur.clear();
                                prev_raw = None;
                            }
                        }
                        if cur.len() >= 2 {
                            stroke_polyline(surface, &cur, stroke_col, lw, dash, false);
                        }
                    }
                }
            }
        }

        SeriesSpec::Quiver {
            x,
            y,
            u,
            v,
            color,
            scale,
            linewidth,
            head_length,
            head_width,
            alpha,
            ..
        } => {
            let n = x.len().min(y.len()).min(u.len()).min(v.len());
            if n == 0 {
                return;
            }
            let eff_alpha = (color.a * *alpha).clamp(0.0, 1.0);
            if eff_alpha <= 0.0 {
                return;
            }
            let c = color.with_alpha(eff_alpha);

            let mut max_mag = 0.0_f64;
            for i in 0..n {
                if u[i].is_finite() && v[i].is_finite() {
                    max_mag = max_mag.max(u[i].hypot(v[i]));
                }
            }
            if max_mag <= 0.0 {
                return;
            }

            let target_max_pt = ((2.0 * polar_mapper.r_outer) / ((n as f64).sqrt().max(2.0) * 1.4))
                .clamp(10.0, 26.0);
            let lw = linewidth.max(0.6);
            let r_span = (polar_mapper.r_max - polar_mapper.r_origin)
                .abs()
                .max(1e-12);
            let r_px_per_unit = polar_mapper.r_outer / r_span;
            let hl = head_length.max(1.5);
            let hw = head_width.max(1.0);

            for i in 0..n {
                if !u[i].is_finite() || !v[i].is_finite() {
                    continue;
                }
                let Some([px, py]) = polar_mapper.map_point(x[i], y[i]) else {
                    continue;
                };

                let ang = polar_mapper.screen_angle(x[i]);
                let er = [ang.cos(), -ang.sin()];
                let et = [
                    polar_mapper.theta_dir * -ang.sin(),
                    polar_mapper.theta_dir * -ang.cos(),
                ];

                let [tx, ty] = if let Some(s) = scale.filter(|s| s.is_finite() && *s > 0.0) {
                    if let Some([ex, ey]) = polar_mapper.map_point(x[i] + u[i] * s, y[i] + v[i] * s)
                        && (ex - px).hypot(ey - py) > 1e-3
                    {
                        [ex, ey]
                    } else {
                        let factor = s * r_px_per_unit;
                        [
                            px + (u[i] * et[0] + v[i] * er[0]) * factor,
                            py + (u[i] * et[1] + v[i] * er[1]) * factor,
                        ]
                    }
                } else {
                    let factor = target_max_pt / max_mag;
                    [
                        px + (u[i] * et[0] + v[i] * er[0]) * factor,
                        py + (u[i] * et[1] + v[i] * er[1]) * factor,
                    ]
                };

                if let Some(base) = draw_arrowhead(surface, [px, py], [tx, ty], c, hl, hw, 0.65) {
                    stroke_line(
                        surface,
                        px,
                        py,
                        base[0],
                        base[1],
                        c,
                        lw,
                        &[],
                        LineCap::Round,
                    );
                }
            }
        }

        _ => {}
    }
}
