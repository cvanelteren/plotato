//! Taylor diagram and polar projection rendering.

use super::axes_2d::*;
use super::patches::render_interleaved_series_and_patches_2d;
use super::prelude::*;
use super::primitives::*;
use plotato_core::polar_marks::{
    POLAR_PROFILE_PDF, PolarAccentColors, PolarArcStyle, PolarFrame, PolarLineStyle, PolarProfile,
    PolarQuiverArrow, PolarSink, PolarWedge, PolarWedgeStyle, TaylorThetaUnit,
    compute_polar_axis_titles, compute_polar_radial_labels_pdf, compute_polar_spokes,
    format_polar_deg_label, format_taylor_angle_tick_pdf, resolve_pdf_ring_vals,
    taylor_arc_thetas_pdf, taylor_pdf_geometry, try_lower_polar_series,
};
use plotato_core::{CoreError, Tick};
use plotato_style::Colormap;

// ---------------------------------------------------------------------------
// Taylor Diagram Projection Rendering
// ---------------------------------------------------------------------------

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
    let geom = taylor_pdf_geometry(
        [pb.x, pb.y, pb.width, pb.height],
        q,
        smax,
        theme.tick_label_size,
    );
    let (ox, oy, r_outer) = (geom.ox, geom.oy, geom.r_outer);
    let [tbx, tby, tbw, tbh] = geom.taylor_box;
    let taylor_box = Rect::new(tbx, tby, tbw, tbh);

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
    let arc_thetas = taylor_arc_thetas_pdf(q, corr_ticks, unit, max_ang);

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

    with_path_clip(surface, sector_path.as_ref(), |surface| {
        for t in &std_ticks.major {
            if t.value <= 1e-12 || t.value >= smax - 1e-9 {
                continue;
            }
            let rad = (t.value / smax) * r_outer;
            let arc: Vec<[f64; 2]> = (0..=arc_steps)
                .map(|k| {
                    let th = max_ang * (k as f64 / arc_steps as f64);
                    [ox + rad * th.cos(), oy - rad * th.sin()]
                })
                .collect();
            stroke_polyline(surface, &arc, grid_col, theme.grid_linewidth, &[], false);
        }

        let draw_spoke = |surface: &mut Surface<'_>, th: f64| {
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
        };
        if !corr_ticks.is_empty() {
            for &theta in &arc_thetas {
                if theta > 1e-6 && (theta - max_ang).abs() > 1e-6 {
                    draw_spoke(surface, theta);
                }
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
                    draw_spoke(surface, th);
                }
                if q >= 3 && c > -1.0 + 1e-6 && c < 1.0 - 1e-6 && TAU - th < max_ang - 1e-6 {
                    draw_spoke(surface, TAU - th);
                }
            }
        }
        if q >= 3 {
            for &card in &[
                0.0_f64,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::PI,
                1.5 * std::f64::consts::PI,
            ] {
                if card <= max_ang + 1e-6 {
                    draw_spoke(surface, card);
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
                let arc: Vec<[f64; 2]> = (0..=rmsd_steps)
                    .map(|k| {
                        let th = rmsd_sweep * (k as f64 / rmsd_steps as f64);
                        [rx + rad * th.cos(), oy - rad * th.sin()]
                    })
                    .collect();
                stroke_polyline(surface, &arc, rmsd_col, rmsd_lw, &rmsd_dash, false);
                if !t.label.is_empty() {
                    for &deg in &[135.0_f64, 115.0, 90.0, 60.0, 45.0] {
                        let a = deg.to_radians();
                        let (lx, ly) = (rx + rad * a.cos(), oy - rad * a.sin());
                        let rel_ang = (oy - ly).atan2(lx - ox).rem_euclid(TAU);
                        if (lx - ox).hypot(ly - oy) < r_outer - 8.0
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

    let taylor_mapper = DataMapper2D {
        plot_box: taylor_box,
        x_bounds: geom.x_bounds,
        y_bounds: geom.y_bounds,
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

    stroke_polyline(
        surface,
        &sector_pts,
        theme.axes_edgecolor,
        theme.axes_linewidth,
        &[],
        true,
    );
    render_taylor_std_ticks(
        surface,
        fonts,
        theme,
        q,
        (ox, oy, r_outer, smax),
        &std_ticks.major,
    );
    render_taylor_corr_ticks(
        surface,
        fonts,
        theme,
        pb,
        q,
        (ox, oy, r_outer, max_ang),
        unit,
        corr_ticks,
        &arc_thetas,
        corr_label,
    );
    draw_axes_texts(surface, ax_layout, fonts);
    Ok(())
}

fn render_taylor_std_ticks(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    theme: &Theme,
    q: u8,
    geom: (f64, f64, f64, f64),
    ticks: &[Tick],
) {
    let (ox, oy, r_outer, smax) = geom;
    let tick_len = theme.tick_major_size;
    let ty_bot = oy + tick_len + theme.tick_major_pad + 0.5 * theme.tick_label_size;
    for t in ticks {
        if t.value < -1e-12 || t.value > smax + 1e-9 {
            continue;
        }
        let d = (t.value / smax) * r_outer;
        let mut emit = |a: (f64, f64), b: (f64, f64), lbl: (f64, f64), align: TextAlign| {
            stroke_line(
                surface,
                a.0,
                a.1,
                b.0,
                b.1,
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
                    lbl.0,
                    lbl.1,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    align,
                    0.0,
                );
            }
        };
        emit(
            (ox + d, oy),
            (ox + d, oy + tick_len),
            (ox + d, ty_bot),
            TextAlign::Center,
        );
        if q >= 2 && t.value > 1e-9 {
            emit(
                (ox - d, oy),
                (ox - d, oy + tick_len),
                (ox - d, ty_bot),
                TextAlign::Center,
            );
        }
        if q == 1 && t.value > 1e-9 {
            emit(
                (ox - tick_len, oy - d),
                (ox, oy - d),
                (ox - tick_len - theme.tick_major_pad, oy - d),
                TextAlign::Right,
            );
        }
        if q == 3 && t.value > 1e-9 {
            emit(
                (ox, oy + d),
                (ox + tick_len, oy + d),
                (ox + tick_len + theme.tick_major_pad, oy + d),
                TextAlign::Left,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_taylor_corr_ticks(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    theme: &Theme,
    pb: Rect,
    q: u8,
    geom: (f64, f64, f64, f64),
    unit: TaylorThetaUnit,
    corr_ticks: &[f64],
    arc_thetas: &[f64],
    corr_label: Option<&str>,
) {
    let (ox, oy, r_outer, max_ang) = geom;
    let tick_len = theme.tick_major_size;
    let radial_tick = |surface: &mut Surface<'_>, th: f64, len: f64, w: f64| {
        let (sa, ca) = th.sin_cos();
        stroke_line(
            surface,
            ox + (r_outer - len) * ca,
            oy - (r_outer - len) * sa,
            ox + r_outer * ca,
            oy - r_outer * sa,
            theme.tick_color,
            w,
            &[],
            LineCap::Butt,
        );
    };
    if corr_ticks.is_empty() && unit != TaylorThetaUnit::Deg {
        let minor: &[f64] = if q == 1 {
            &[0.1, 0.3, 0.5, 0.7]
        } else {
            &[-0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7]
        };
        for &c in minor {
            let th = c.acos();
            if th <= max_ang + 1e-6 {
                radial_tick(surface, th, theme.tick_minor_size, theme.tick_minor_width);
            }
            if q >= 3 && TAU - th <= max_ang + 1e-6 {
                radial_tick(
                    surface,
                    TAU - th,
                    theme.tick_minor_size,
                    theme.tick_minor_width,
                );
            }
        }
    }

    let corr_lbl_r = r_outer + theme.tick_major_pad + 3.0;
    for &theta in arc_thetas {
        radial_tick(surface, theta, tick_len, theme.tick_major_width);
        let (sa, ca) = theta.sin_cos();
        let lbl = format_taylor_angle_tick_pdf(theta, unit);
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
            ox + corr_lbl_r * ca,
            oy - corr_lbl_r * sa - 0.32 * theme.tick_label_size * sa,
            (theme.tick_label_size * 0.92).max(6.0),
            FontWeight::Normal,
            theme.tick_color,
            align,
            0.0,
        );
    }

    let default_title = match unit {
        TaylorThetaUnit::Corr => "Correlation",
        TaylorThetaUnit::Deg => "Angle (deg)",
        TaylorThetaUnit::Rad => "Angle (rad)",
    };
    let corr_title = corr_label.map(str::trim).unwrap_or(default_title);
    if !corr_title.is_empty() {
        let (lx, ly, rot) = if q == 1 {
            let a45 = std::f64::consts::FRAC_PI_4;
            let r_title = r_outer + theme.tick_label_size * 2.1;
            (ox + r_title * a45.cos(), oy - r_title * a45.sin(), 45.0)
        } else {
            (
                ox,
                (oy - r_outer - theme.tick_label_size * 1.85).max(pb.y + 4.0),
                0.0,
            )
        };
        draw_text_anchored(
            surface,
            fonts,
            corr_title,
            lx,
            ly,
            theme.label_size,
            FontWeight::Normal,
            theme.label_color,
            TextAlign::Center,
            rot,
        );
    }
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

fn sample_polar_arc_deg(
    frame: &PolarFrame,
    a0: f64,
    a1: f64,
    rad: f64,
    steps: usize,
) -> Vec<[f64; 2]> {
    (0..=steps)
        .map(|k| {
            let a = frame.screen_angle((a0 + (a1 - a0) * (k as f64 / steps as f64)).to_radians());
            [frame.cx + rad * a.cos(), frame.cy - rad * a.sin()]
        })
        .collect()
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
    let frame = PolarFrame::from_axes_pdf(
        [pb.x, pb.y, pb.width, pb.height],
        ax_layout.y_bounds,
        ax,
        theme,
    );
    let (cx, cy, r_outer, r_inner_rad) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    let (a0_deg, a1_deg, is_full_circle) = (frame.th_lo_deg, frame.th_hi_deg, frame.is_full_circle);

    let n_arc = (((a1_deg - a0_deg).abs() / 2.5).ceil() as usize).clamp(24, 180);
    let sector_pts: Option<Vec<[f64; 2]>> = (!is_full_circle).then(|| {
        let mut pts = Vec::with_capacity(if r_inner_rad > 1e-6 {
            2 * n_arc + 2
        } else {
            n_arc + 2
        });
        if r_inner_rad <= 1e-6 {
            pts.push([cx, cy]);
        }
        pts.extend(sample_polar_arc_deg(&frame, a0_deg, a1_deg, r_outer, n_arc));
        if r_inner_rad > 1e-6 {
            pts.extend(
                sample_polar_arc_deg(&frame, a0_deg, a1_deg, r_inner_rad, n_arc)
                    .into_iter()
                    .rev(),
            );
        }
        pts
    });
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

    let grid_col = theme
        .grid_color
        .with_alpha((theme.grid_color.a * theme.grid_alpha).max(0.12));
    let ring_vals = resolve_pdf_ring_vals(&frame, ax, &ax_layout.y_ticks.major);
    if ax.config.grid_y.unwrap_or(true) {
        for (val, _) in &ring_vals {
            if let Some(frac) = frame.r_frac(*val)
                && frac > frame.r_inner_frac + 0.01
                && frac < 0.995
            {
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
                    let arc_pts = sample_polar_arc_deg(&frame, a0_deg, a1_deg, rad, n_arc);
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

    let (_, spoke_degs) = compute_polar_spokes(&frame, ax);
    let colors = PolarAccentColors::resolve(ax, theme);
    let show_spokes = ax.config.grid_x.unwrap_or(true);
    let deg_pad = theme.tick_major_pad + 3.0;
    for deg in spoke_degs {
        let ang = frame.screen_angle(deg.to_radians());
        let (cos_a, sin_a) = (ang.cos(), ang.sin());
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
        let label = format_polar_deg_label(deg, ax.config.x_formatter.as_ref());
        if !label.is_empty() {
            let r_lbl = r_outer + deg_pad;
            let align = if cos_a > 0.35 {
                TextAlign::Left
            } else if cos_a < -0.35 {
                TextAlign::Right
            } else {
                TextAlign::Center
            };
            draw_text_anchored(
                surface,
                fonts,
                &label,
                cx + r_lbl * cos_a,
                cy - r_lbl * sin_a - 0.32 * theme.tick_label_size * sin_a,
                theme.tick_label_size,
                FontWeight::Normal,
                colors.theta_tick,
                align,
                0.0,
            );
        }
    }

    for item in compute_polar_radial_labels_pdf(&frame, ax, theme, &ring_vals, colors.r_tick) {
        draw_text_anchored(
            surface,
            fonts,
            &item.text,
            item.x,
            item.y,
            item.font_size,
            FontWeight::Normal,
            item.color,
            item.align,
            item.rotation_deg,
        );
    }

    with_path_clip(surface, clip_path.as_ref(), |surface| {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        {
            let mut sink = PdfPolarSink {
                surface,
                frame: &frame,
                ax,
                theme,
                band_builders: Vec::new(),
            };
            for idx in order {
                let _ = try_lower_polar_series(spec, &ax.series[idx], &mut sink);
            }
        }
        render_polar_patches_pdf(surface, &ax.patches, &frame, theme, fonts);
        render_polar_annotations_pdf(surface, &ax.annotations, &frame, pb, theme, fonts, true);
        Ok(())
    })?;
    render_polar_annotations_pdf(surface, &ax.annotations, &frame, pb, theme, fonts, false);

    if polar.show_r_border {
        if let Some(ref pts) = sector_pts {
            stroke_polyline(surface, pts, colors.edge, theme.axes_linewidth, &[], true);
        } else {
            fill_stroke_ellipse(
                surface,
                cx,
                cy,
                r_outer,
                r_outer,
                None,
                Some((colors.edge, theme.axes_linewidth)),
            );
            if r_inner_rad > 1e-6 {
                fill_stroke_ellipse(
                    surface,
                    cx,
                    cy,
                    r_inner_rad,
                    r_inner_rad,
                    None,
                    Some((colors.edge, theme.axes_linewidth)),
                );
            }
        }
    }

    let ob = ax_layout.outer_box;
    let (r_lbl, t_lbl) = compute_polar_axis_titles(
        &frame,
        ax,
        theme,
        [pb.x, pb.y, pb.width, pb.height],
        [ob.x, ob.y, ob.width, ob.height],
        &colors,
    );
    for item in r_lbl.into_iter().chain(t_lbl) {
        draw_text_anchored(
            surface,
            fonts,
            &item.text,
            item.x,
            item.y,
            item.font_size,
            FontWeight::Normal,
            item.color,
            item.align,
            item.rotation_deg,
        );
    }
    draw_axes_texts(surface, ax_layout, fonts);
    Ok(())
}

fn render_polar_annotations_pdf(
    surface: &mut Surface<'_>,
    annotations: &[AnnotationSpec],
    frame: &PolarFrame,
    pb: Rect,
    theme: &Theme,
    fonts: &FontPack,
    clipped: bool,
) {
    for ann in annotations {
        if ann.effective_clip_on() != clipped {
            continue;
        }
        let pos = if ann.in_axes_fraction {
            Some((pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height))
        } else {
            frame.map_point(ann.x, ann.y)
        };
        if let Some((ax_x, ax_y)) = pos {
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }
}

fn patch_fill_stroke(
    fill: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
) -> (Option<Color>, Option<(Color, f64)>) {
    let f = Some(fill.with_alpha(fill.a * alpha));
    let s = edgecolor
        .filter(|c| c.a > 0.0 && edgewidth > 0.0)
        .map(|c| (c.with_alpha(c.a * alpha), edgewidth));
    (f, s)
}

fn render_polar_patches_pdf(
    surface: &mut Surface<'_>,
    patches: &[PatchSpec],
    frame: &PolarFrame,
    theme: &Theme,
    fonts: &FontPack,
) {
    let (cx, cy, r_outer, r_inner_rad) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    let (a0_deg, a1_deg) = (frame.th_lo_deg, frame.th_hi_deg);
    let map_arr = |th: f64, r: f64| frame.map_point(th, r).map(|(x, y)| [x, y]);
    for patch in patches {
        match patch {
            PatchSpec::HLine {
                y,
                color,
                linewidth,
                linestyle,
                alpha,
                ..
            } => {
                if let Some(frac) = frame.r_frac(*y)
                    && frac > 0.0
                    && *linestyle != LineStyle::None
                    && *linewidth > 0.0
                {
                    let pts = sample_polar_arc_deg(frame, a0_deg, a1_deg, frac * r_outer, 96);
                    let dash = linestyle.dash_array(*linewidth);
                    stroke_polyline(
                        surface,
                        &pts,
                        color.with_alpha(color.a * *alpha),
                        *linewidth,
                        &dash,
                        frame.is_full_circle,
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
                let a = frame.screen_angle(*x);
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
                let pts: Vec<[f64; 2]> =
                    points.iter().filter_map(|p| map_arr(p[0], p[1])).collect();
                let (fill, stroke) = patch_fill_stroke(*facecolor, *edgecolor, *edgewidth, *alpha);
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
                    (map_arr(xytext[0], xytext[1]), map_arr(*x, *y))
                {
                    let max_frac = if *linewidth > 0.0 {
                        0.65
                    } else {
                        f64::INFINITY
                    };
                    let base = draw_arrowhead(
                        surface,
                        p_tail,
                        p_tip,
                        *color,
                        head_length.max(1.5),
                        head_width.max(1.5),
                        max_frac,
                    );
                    if *linewidth > 0.0
                        && let Some(base) = base
                    {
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
                let (r_a, r_b) = (
                    frame.r_frac(*ymin).unwrap_or(0.0) * r_outer,
                    frame.r_frac(*ymax).unwrap_or(0.0) * r_outer,
                );
                let mut poly = sample_polar_arc_deg(frame, a0_deg, a1_deg, r_a.max(r_b), 96);
                poly.extend(
                    sample_polar_arc_deg(frame, a0_deg, a1_deg, r_a.min(r_b), 96)
                        .into_iter()
                        .rev(),
                );
                let (fill, stroke) =
                    patch_fill_stroke(*color, *edgecolor, theme.patch_linewidth, *alpha);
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
                let mut poly = Vec::with_capacity(50);
                for k in 0..=24 {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * k as f64 / 24.0);
                    poly.push([cx + r_end * a.cos(), cy - r_end * a.sin()]);
                }
                for k in (0..=24).rev() {
                    let a = frame.screen_angle(xmin + (xmax - xmin) * k as f64 / 24.0);
                    poly.push([cx + r_start * a.cos(), cy - r_start * a.sin()]);
                }
                let (fill, stroke) =
                    patch_fill_stroke(*color, *edgecolor, theme.patch_linewidth, *alpha);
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
                let pts: Vec<[f64; 2]> =
                    corners.iter().filter_map(|p| map_arr(p[0], p[1])).collect();
                let (fill, stroke) = patch_fill_stroke(*facecolor, *edgecolor, *edgewidth, *alpha);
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
                if let Some(center) = map_arr(*pcx, *pcy) {
                    let rad = (radius / (frame.r_max - frame.r_origin).abs().max(1e-12)) * r_outer;
                    let (fill, stroke) =
                        patch_fill_stroke(*facecolor, *edgecolor, *edgewidth, *alpha);
                    fill_stroke_ellipse(surface, center[0], center[1], rad, rad, fill, stroke);
                }
            }
        }
    }
}

struct PdfPolarSink<'a, 'b> {
    surface: &'a mut Surface<'b>,
    frame: &'a PolarFrame,
    ax: &'a AxesSpec,
    theme: &'a Theme,
    band_builders: Vec<PathBuilder>,
}

impl PolarSink for PdfPolarSink<'_, '_> {
    const PROFILE: PolarProfile = POLAR_PROFILE_PDF;

    fn frame(&self) -> &PolarFrame {
        self.frame
    }

    fn axes(&self) -> &AxesSpec {
        self.ax
    }

    fn theme(&self) -> &Theme {
        self.theme
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_colormap(spec, name, &self.theme.cmap_sequential))
    }

    fn stroke_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], style: PolarLineStyle<'_>) {
        let c = style.color.with_alpha(style.color.a * style.alpha);
        let dash = style.linestyle.dash_array(style.linewidth);
        for run in runs {
            if run.len() >= 2 {
                let pts: Vec<[f64; 2]> = run.iter().map(|&(x, y)| [x, y]).collect();
                stroke_polyline(self.surface, &pts, c, style.linewidth, &dash, false);
            }
        }
    }

    fn stroke_segment(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        color: Color,
        width: f64,
        alpha: f32,
    ) {
        let c = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        stroke_line(
            self.surface,
            a.0,
            a.1,
            b.0,
            b.1,
            c,
            width,
            &[],
            LineCap::Round,
        );
    }

    fn stroke_arc(&mut self, arc: PolarArcStyle) {
        let c = arc
            .color
            .with_alpha((arc.color.a * arc.alpha).clamp(0.0, 1.0));
        if c.a <= 0.0 {
            return;
        }
        let (cx, cy, pr) = (self.frame.cx, self.frame.cy, arc.radius_px);
        if arc.is_full_circle {
            fill_stroke_ellipse(self.surface, cx, cy, pr, pr, None, Some((c, arc.width)));
        } else if arc.is_stem_baseline {
            let (a0, a1) = (self.frame.th_lo_deg, self.frame.th_hi_deg);
            let n_seg = (((a1 - a0).abs() / 2.5).ceil() as usize).clamp(16, 180);
            let arc_pts = sample_polar_arc_deg(self.frame, a0, a1, pr, n_seg);
            stroke_polyline(self.surface, &arc_pts, c, arc.width, &[], false);
        } else {
            let steps = (((arc.sb - arc.sa).abs() / 0.08).ceil() as usize).clamp(4, 96);
            let arc_pts: Vec<[f64; 2]> = (0..=steps)
                .map(|s| {
                    let a = arc.sa + (arc.sb - arc.sa) * (s as f64 / steps as f64);
                    [cx + pr * a.cos(), cy - pr * a.sin()]
                })
                .collect();
            stroke_polyline(self.surface, &arc_pts, c, arc.width, &[], false);
        }
    }

    fn markers(
        &mut self,
        marker: MarkerShape,
        pts: &[(f64, f64, f64, Color)],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        is_scatter: bool,
    ) {
        let edge = edgecolor
            .filter(|ec| ec.a > 0.0 && (edgewidth > 0.0 || marker.is_stroke_only()))
            .map(|ec| (ec.with_alpha(ec.a * alpha), edgewidth.max(0.0)));
        if !is_scatter {
            for &(px, py, diam, col) in pts {
                draw_marker(
                    self.surface,
                    px,
                    py,
                    0.5 * diam,
                    marker,
                    col.with_alpha(col.a * alpha),
                    edge,
                );
            }
            return;
        }
        if marker.is_stroke_only() {
            let is_hv_line = matches!(marker, MarkerShape::HLine | MarkerShape::VLine);
            let mut batcher =
                StrokePathBatcher::with_capacity(if pts.len() > 16 { 256 } else { 4 });
            let edge_w = edge.map(|(_, w)| w).unwrap_or(0.0);
            for &(px, py, diam, col) in pts {
                let r = 0.5 * diam;
                let fill = col.with_alpha(col.a * alpha);
                let bucket_col = edge.map(|(ec, _)| ec).filter(|c| c.a > 0.0).unwrap_or(fill);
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
                    marker,
                );
            }
            batcher.flush_stroke_cap(
                self.surface,
                if is_hv_line {
                    LineCap::Butt
                } else {
                    LineCap::Round
                },
            );
        } else {
            let mut batcher = ColorPathBatcher::with_capacity(if pts.len() > 16 { 256 } else { 1 });
            for &(px, py, diam, col) in pts {
                let fill = col.with_alpha(col.a * alpha);
                push_marker_to_builder(
                    batcher.bucket_mut(fill),
                    px as f32,
                    py as f32,
                    (0.5 * diam) as f32,
                    marker,
                );
            }
            batcher.flush_fill_stroke(self.surface, edge, None);
        }
    }

    fn bar_wedge(&mut self, w: PolarWedge, style: PolarWedgeStyle) {
        let (fill, stroke) =
            patch_fill_stroke(style.fill, style.edgecolor, style.edgewidth, style.alpha);
        let (th0, th1) = (w.th - w.half_w, w.th + w.half_w);
        let n_arc = (((2.0 * w.half_w).to_degrees() / 4.0).ceil() as usize).clamp(3, 32);
        let mut poly = Vec::with_capacity((n_arc + 1) * 2);
        for k in 0..=n_arc {
            let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
            if let Some((px, py)) = self.frame.map_point(a, w.r1_data) {
                poly.push([px, py]);
            }
        }
        if w.r0_data.abs() > 1e-12 {
            for k in (0..=n_arc).rev() {
                let a = th0 + (th1 - th0) * k as f64 / n_arc as f64;
                if let Some((px, py)) = self.frame.map_point(a, w.r0_data) {
                    poly.push([px, py]);
                }
            }
        } else if let Some((px, py)) = self
            .frame
            .map_point(w.th, 0.0)
            .or_else(|| self.frame.map_point(w.th, self.frame.r_origin))
        {
            poly.push([px, py]);
        }
        fill_stroke_polygon(self.surface, &poly, fill, stroke);
    }

    fn fill_between_band(
        &mut self,
        top: &[(f64, f64)],
        bot: &[(f64, f64)],
        style: PolarWedgeStyle,
    ) {
        let (fill, stroke) =
            patch_fill_stroke(style.fill, style.edgecolor, style.edgewidth, style.alpha);
        let mut poly = Vec::with_capacity(top.len() + bot.len());
        poly.extend(top.iter().map(|&(x, y)| [x, y]));
        poly.extend(bot.iter().rev().map(|&(x, y)| [x, y]));
        fill_stroke_polygon(self.surface, &poly, fill, stroke);
    }

    fn begin_contour_bands(&mut self, bands: &[(f64, f64, Color)], _alpha: f32) {
        self.band_builders = (0..bands.len()).map(|_| PathBuilder::new()).collect();
    }

    fn push_contour_band_poly(&mut self, band_idx: usize, pts: &[(f64, f64)]) {
        let arr: Vec<[f64; 2]> = pts.iter().map(|&(x, y)| [x, y]).collect();
        push_polygon_to_builder(&mut self.band_builders[band_idx], &arr);
    }

    fn finish_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32) {
        let builders = std::mem::take(&mut self.band_builders);
        for (&(_, _, col), pb) in bands.iter().zip(builders) {
            let fill_col = col.with_alpha((col.a * alpha).clamp(0.0, 1.0));
            if fill_col.a > 0.0
                && let Some(path) = pb.finish()
            {
                self.surface.set_fill(Some(make_fill(fill_col)));
                self.surface.set_stroke(None);
                self.surface.draw_path(&path);
            }
        }
    }

    fn contour_level_polylines(
        &mut self,
        runs: &[Vec<(f64, f64)>],
        color: Color,
        linewidth: f64,
        _linestyle: LineStyle,
        neg_dashed: bool,
        alpha: f32,
    ) {
        let stroke_col = color.with_alpha((color.a * alpha).clamp(0.0, 1.0));
        if stroke_col.a <= 0.0 {
            return;
        }
        let dash: &[f64] = if neg_dashed { &[4.5, 3.0] } else { &[] };
        for run in runs {
            if run.len() >= 2 {
                let pts: Vec<[f64; 2]> = run.iter().map(|&(x, y)| [x, y]).collect();
                stroke_polyline(self.surface, &pts, stroke_col, linewidth, dash, false);
            }
        }
    }

    fn quiver_arrow(&mut self, arrow: PolarQuiverArrow) {
        let c = arrow
            .color
            .with_alpha((arrow.color.a * arrow.alpha).clamp(0.0, 1.0));
        let (hl, hw) = (arrow.head_length.max(1.5), arrow.head_width.max(1.0));
        if let Some(base) = draw_arrowhead(
            self.surface,
            [arrow.tail.0, arrow.tail.1],
            [arrow.tip.0, arrow.tip.1],
            c,
            hl,
            hw,
            0.65,
        ) {
            stroke_line(
                self.surface,
                arrow.tail.0,
                arrow.tail.1,
                base[0],
                base[1],
                c,
                arrow.linewidth,
                &[],
                LineCap::Round,
            );
        }
    }
}
