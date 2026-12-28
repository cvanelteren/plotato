//! Polar projection frame, grid, labels, and series/patch/annotation dispatch.

use plotato_core::polar_marks::{
    PolarAccentColors, PolarFrame, compute_polar_axis_titles, compute_polar_radial_labels_pdf,
    compute_polar_spokes, format_polar_deg_label, resolve_pdf_ring_vals, try_lower_polar_series,
};

use super::super::axes_2d::{draw_axes_texts, series_zorder};
use super::super::prelude::*;
use super::super::primitives::{
    build_circle_path, build_polygon_path, draw_annotation, fill_stroke_ellipse,
    fill_stroke_polygon, make_fill, push_circle_path, stroke_line, stroke_polyline, with_path_clip,
};
use super::polar_patches::render_polar_patches_pdf;
use super::polar_sink::PdfPolarSink;

fn push_circle_ccw_path(pb: &mut PathBuilder, cx: f32, cy: f32, r: f32) {
    const K: f32 = 0.552_284_8;
    let kr = K * r;
    pb.move_to(cx + r, cy);
    pb.cubic_to(cx + r, cy - kr, cx + kr, cy - r, cx, cy - r);
    pb.cubic_to(cx - kr, cy - r, cx - r, cy - kr, cx - r, cy);
    pb.cubic_to(cx - r, cy + kr, cx - kr, cy + r, cx, cy + r);
    pb.cubic_to(cx + kr, cy + r, cx + r, cy + kr, cx + r, cy);
    pb.close();
}

pub(super) fn sample_polar_arc_deg(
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

pub(super) fn patch_fill_stroke(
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

pub(in super::super) fn render_axes_polar(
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
                [cx + r_inner_rad * cos_a, cy - r_inner_rad * sin_a],
                [cx + r_outer * cos_a, cy - r_outer * sin_a],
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
                [
                    cx + r_lbl * cos_a,
                    cy - r_lbl * sin_a - 0.32 * theme.tick_label_size * sin_a,
                ],
                AnchoredTextStyle {
                    font_size: theme.tick_label_size,
                    weight: FontWeight::Normal,
                    color: colors.theta_tick,
                    align,
                    rotation_deg: 0.0,
                },
            );
        }
    }

    for item in compute_polar_radial_labels_pdf(&frame, ax, theme, &ring_vals, colors.r_tick) {
        draw_text_anchored(
            surface,
            fonts,
            &item.text,
            [item.x, item.y],
            AnchoredTextStyle {
                font_size: item.font_size,
                weight: FontWeight::Normal,
                color: item.color,
                align: item.align,
                rotation_deg: item.rotation_deg,
            },
        );
    }

    with_path_clip(surface, clip_path.as_ref(), |surface| {
        let mut order: Vec<usize> = (0..ax.series.len()).collect();
        order.sort_by_key(|&i| series_zorder(&ax.series[i]));
        {
            let mut sink = PdfPolarSink::new(surface, &frame, ax, theme);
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
            [item.x, item.y],
            AnchoredTextStyle {
                font_size: item.font_size,
                weight: FontWeight::Normal,
                color: item.color,
                align: item.align,
                rotation_deg: item.rotation_deg,
            },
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
