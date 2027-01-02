//! Taylor diagram projection rendering for PDF output.

use plotato_core::Tick;
use plotato_core::polar_marks::{
    TaylorThetaUnit, format_taylor_angle_tick_pdf, taylor_arc_thetas_pdf, taylor_pdf_geometry,
};

use super::super::axes_2d::{DataMapper2D, draw_axes_texts, render_annotations_2d_filtered};
use super::super::patches::render_interleaved_series_and_patches_2d;
use super::super::prelude::*;
use super::super::primitives::{
    build_polygon_path, fill_stroke_polygon, push_polyline_to_builder, stroke_builder, stroke_line,
    stroke_polyline, with_path_clip, with_rect_clip,
};

pub(in super::super) struct TaylorConfig<'a> {
    pub(in super::super) quadrant: u8,
    pub(in super::super) std_max: Option<f64>,
    pub(in super::super) ref_std: Option<f64>,
    pub(in super::super) show_rmsd: bool,
    pub(in super::super) corr_ticks: &'a [f64],
    pub(in super::super) theta_unit: Option<&'a str>,
    pub(in super::super) corr_label: Option<&'a str>,
}

struct TaylorArcSpec<'a> {
    pb: Rect,
    q: u8,
    ox: f64,
    oy: f64,
    r_outer: f64,
    max_ang: f64,
    unit: TaylorThetaUnit,
    corr_ticks: &'a [f64],
    arc_thetas: &'a [f64],
    corr_label: Option<&'a str>,
}

pub(in super::super) fn render_axes_taylor(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    cfg: &TaylorConfig<'_>,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let q = cfg.quadrant.clamp(1, 4);
    let unit = TaylorThetaUnit::from_opt(cfg.theta_unit);
    let smax = cfg
        .std_max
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
    let arc_thetas = taylor_arc_thetas_pdf(q, cfg.corr_ticks, unit, max_ang);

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
        let mut arc_pb = PathBuilder::new();
        let mut arc_pts = Vec::with_capacity(arc_steps + 1);
        for t in &std_ticks.major {
            if t.value <= 1e-12 || t.value >= smax - 1e-9 {
                continue;
            }
            let rad = (t.value / smax) * r_outer;
            arc_pts.clear();
            for k in 0..=arc_steps {
                let th = max_ang * (k as f64 / arc_steps as f64);
                arc_pts.push([ox + rad * th.cos(), oy - rad * th.sin()]);
            }
            push_polyline_to_builder(&mut arc_pb, &arc_pts, false);
        }
        stroke_builder(
            surface,
            arc_pb,
            grid_col,
            theme.grid_linewidth,
            &[],
            LineCap::Round,
            LineJoin::Round,
        );

        let draw_spoke = |surface: &mut Surface<'_>, th: f64| {
            stroke_line(
                surface,
                [ox, oy],
                [ox + r_outer * th.cos(), oy - r_outer * th.sin()],
                grid_col,
                theme.grid_linewidth,
                &[],
                LineCap::Butt,
            );
        };
        if !cfg.corr_ticks.is_empty() {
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

        if cfg.show_rmsd
            && let Some(rs) = cfg.ref_std.filter(|v| v.is_finite() && *v > 0.0)
        {
            let rx = ox + (rs / smax) * r_outer;
            let max_rmsd = if q >= 2 { smax + rs } else { smax.hypot(rs) };
            let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
            let rmsd_col = Color::from_rgba8(0x2A, 0x7B, 0x76, 175);
            let rmsd_lw = theme.grid_linewidth.max(0.65);
            let rmsd_dash = LineStyle::Dashed.dash_array(rmsd_lw);
            let rmsd_sweep = if q >= 3 { TAU } else { std::f64::consts::PI };
            let rmsd_steps = if q >= 3 { 160usize } else { 96usize };
            let mut rmsd_arc = Vec::with_capacity(rmsd_steps + 1);
            for t in &rmsd_ticks.major {
                if t.value <= 1e-12 || !t.value.is_finite() {
                    continue;
                }
                let rad = (t.value / smax) * r_outer;
                rmsd_arc.clear();
                for k in 0..=rmsd_steps {
                    let th = rmsd_sweep * (k as f64 / rmsd_steps as f64);
                    rmsd_arc.push([rx + rad * th.cos(), oy - rad * th.sin()]);
                }
                stroke_polyline(surface, &rmsd_arc, rmsd_col, rmsd_lw, &rmsd_dash, false);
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
                                [lx, ly],
                                AnchoredTextStyle {
                                    font_size: (theme.tick_label_size * 0.82).max(5.5),
                                    weight: FontWeight::Normal,
                                    color: rmsd_col,
                                    align: TextAlign::Center,
                                    rotation_deg: 0.0,
                                },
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
        figure_size_pt: ax_layout.figure_size_pt,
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
        &TaylorArcSpec {
            pb,
            q,
            ox,
            oy,
            r_outer,
            max_ang,
            unit,
            corr_ticks: cfg.corr_ticks,
            arc_thetas: &arc_thetas,
            corr_label: cfg.corr_label,
        },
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
        let mut emit = |a: [f64; 2], b: [f64; 2], lbl: [f64; 2], align: TextAlign| {
            stroke_line(
                surface,
                a,
                b,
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
                    lbl,
                    AnchoredTextStyle {
                        font_size: theme.tick_label_size,
                        weight: FontWeight::Normal,
                        color: theme.tick_color,
                        align,
                        rotation_deg: 0.0,
                    },
                );
            }
        };
        emit(
            [ox + d, oy],
            [ox + d, oy + tick_len],
            [ox + d, ty_bot],
            TextAlign::Center,
        );
        if q >= 2 && t.value > 1e-9 {
            emit(
                [ox - d, oy],
                [ox - d, oy + tick_len],
                [ox - d, ty_bot],
                TextAlign::Center,
            );
        }
        if q == 1 && t.value > 1e-9 {
            emit(
                [ox - tick_len, oy - d],
                [ox, oy - d],
                [ox - tick_len - theme.tick_major_pad, oy - d],
                TextAlign::Right,
            );
        }
        if q == 3 && t.value > 1e-9 {
            emit(
                [ox, oy + d],
                [ox + tick_len, oy + d],
                [ox + tick_len + theme.tick_major_pad, oy + d],
                TextAlign::Left,
            );
        }
    }
}

fn render_taylor_corr_ticks(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    theme: &Theme,
    arc: &TaylorArcSpec<'_>,
) {
    let (ox, oy, r_outer, max_ang) = (arc.ox, arc.oy, arc.r_outer, arc.max_ang);
    let tick_len = theme.tick_major_size;
    let radial_tick = |surface: &mut Surface<'_>, th: f64, len: f64, w: f64| {
        let (sa, ca) = th.sin_cos();
        stroke_line(
            surface,
            [ox + (r_outer - len) * ca, oy - (r_outer - len) * sa],
            [ox + r_outer * ca, oy - r_outer * sa],
            theme.tick_color,
            w,
            &[],
            LineCap::Butt,
        );
    };
    if arc.corr_ticks.is_empty() && arc.unit != TaylorThetaUnit::Deg {
        let minor: &[f64] = if arc.q == 1 {
            &[0.1, 0.3, 0.5, 0.7]
        } else {
            &[-0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7]
        };
        for &c in minor {
            let th = c.acos();
            if th <= max_ang + 1e-6 {
                radial_tick(surface, th, theme.tick_minor_size, theme.tick_minor_width);
            }
            if arc.q >= 3 && TAU - th <= max_ang + 1e-6 {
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
    for &theta in arc.arc_thetas {
        radial_tick(surface, theta, tick_len, theme.tick_major_width);
        let (sa, ca) = theta.sin_cos();
        let lbl = format_taylor_angle_tick_pdf(theta, arc.unit);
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
            [
                ox + corr_lbl_r * ca,
                oy - corr_lbl_r * sa - 0.32 * theme.tick_label_size * sa,
            ],
            AnchoredTextStyle {
                font_size: (theme.tick_label_size * 0.92).max(6.0),
                weight: FontWeight::Normal,
                color: theme.tick_color,
                align,
                rotation_deg: 0.0,
            },
        );
    }

    let default_title = match arc.unit {
        TaylorThetaUnit::Corr => "Correlation",
        TaylorThetaUnit::Deg => "Angle (deg)",
        TaylorThetaUnit::Rad => "Angle (rad)",
    };
    let corr_title = arc.corr_label.map(str::trim).unwrap_or(default_title);
    if !corr_title.is_empty() {
        let (lx, ly, rot) = if arc.q == 1 {
            let a45 = std::f64::consts::FRAC_PI_4;
            let r_title = r_outer + theme.tick_label_size * 2.1;
            (ox + r_title * a45.cos(), oy - r_title * a45.sin(), 45.0)
        } else {
            (
                ox,
                (oy - r_outer - theme.tick_label_size * 1.85).max(arc.pb.y + 4.0),
                0.0,
            )
        };
        draw_text_anchored(
            surface,
            fonts,
            corr_title,
            [lx, ly],
            AnchoredTextStyle {
                font_size: theme.label_size,
                weight: FontWeight::Normal,
                color: theme.label_color,
                align: TextAlign::Center,
                rotation_deg: rot,
            },
        );
    }
}
