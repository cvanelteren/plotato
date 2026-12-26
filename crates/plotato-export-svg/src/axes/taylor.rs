use super::patches::render_interleaved_series_and_patches;
use super::{push_spine_line, push_tick_line, tick_endpoints};
use crate::SvgError;
use crate::hatch::HatchRegistry;
use crate::util::{
    ChromeKind, DataMapper2D, adaptive_chrome_ctx, emit_chrome, push_dash_attr, push_opacity_attr,
    push_text,
};
use plotato_core::{AxesSpec, FigureSpec, ScaleKind, compute_ticks};
use plotato_layout::{AxesLayout, Rect};
use plotato_style::{
    Color, FontWeight, LineStyle, TextAlign, Theme, TickDirection, estimate_text_size,
};
use std::f64::consts::{FRAC_PI_4, TAU};
use std::fmt::Write as _;

/// Compute the inner Cartesian `diagram_rect`, origin `(ox, oy)`, and `radius` in points
/// for a Taylor diagram inside `plot_box`, leaving room for std & outer correlation labels.
pub fn taylor_diagram_geometry(pb: Rect, quadrant: u8) -> (Rect, f64, f64, f64) {
    if quadrant == 2 {
        let pad_x = (pb.width * 0.05).clamp(10.0, 18.0);
        let pad_bottom = (pb.height * 0.07).clamp(10.0, 16.0);
        let pad_top = (pb.height * 0.07).clamp(10.0, 18.0);
        let radius = ((pb.width - 2.0 * pad_x) * 0.5)
            .min(pb.height - pad_top - pad_bottom)
            .max(12.0);
        let ox = pb.center_x();
        let avail_h = pb.height - pad_top - pad_bottom;
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - radius).max(0.0);
        let rect = Rect::new(ox - radius, oy - radius, 2.0 * radius, radius);
        (rect, ox, oy, radius)
    } else if quadrant >= 3 {
        let pad_x = (pb.width * 0.095).clamp(16.0, 26.0);
        let pad_y = (pb.height * 0.095).clamp(16.0, 26.0);
        let avail_w = pb.width - 2.0 * pad_x;
        let avail_h = pb.height - 2.0 * pad_y;
        let radius = (0.5 * avail_w.min(avail_h)).max(12.0);
        let ox = pb.center_x();
        let oy = pb.center_y();
        let rect = Rect::new(ox - radius, oy - radius, 2.0 * radius, 2.0 * radius);
        (rect, ox, oy, radius)
    } else {
        let pad_left = (pb.width * 0.095).clamp(18.0, 26.0);
        let pad_bottom = (pb.height * 0.065).clamp(12.0, 18.0);
        let pad_top = (pb.height * 0.055).clamp(10.0, 15.0);
        let pad_right = (pb.width * 0.095).clamp(18.0, 28.0);
        let avail_w = pb.width - pad_left - pad_right;
        let avail_h = pb.height - pad_top - pad_bottom;
        let radius = avail_w.min(avail_h).max(12.0);
        let ox = pb.x + pad_left + 0.5 * (avail_w - radius).max(0.0);
        let oy = pb.bottom() - pad_bottom - 0.5 * (avail_h - radius).max(0.0);
        let rect = Rect::new(ox, oy - radius, radius, radius);
        (rect, ox, oy, radius)
    }
}

/// Inner Cartesian `plot_box` used by Taylor diagram series and interactive tooltips.
pub fn taylor_diagram_rect(pb: Rect, quadrant: u8) -> Rect {
    taylor_diagram_geometry(pb, quadrant).0
}

fn format_corr_label(r: f64) -> String {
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

fn format_taylor_theta_tick(theta_rad: f64, corr_val: f64, theta_unit: Option<&str>) -> String {
    match theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("deg" | "degree" | "degrees") => {
            let deg = theta_rad.to_degrees();
            if (deg - deg.round()).abs() < 0.05 {
                format!("{}°", deg.round() as i64)
            } else {
                format!("{deg:.1}°")
            }
        }
        Some("rad" | "radian" | "radians") => {
            if theta_rad.abs() < 1e-6 {
                "0".to_string()
            } else {
                format!("{theta_rad:.2}")
            }
        }
        _ => format_corr_label(corr_val),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_axes_taylor(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    quadrant: u8,
    std_max: Option<f64>,
    ref_std: Option<f64>,
    show_rmsd: bool,
    corr_ticks: &[f64],
    theta_unit: Option<&str>,
    corr_label: Option<&str>,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let q = quadrant.clamp(1, 4);
    let (diagram_rect, ox, oy, radius) = taylor_diagram_geometry(al.plot_box, q);
    let smax = std_max
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| al.y_bounds.1.abs().max(al.x_bounds.1.abs()).max(1e-9));
    let x_bounds = if q == 1 { (0.0, smax) } else { (-smax, smax) };
    let y_bounds = if q >= 3 { (-smax, smax) } else { (0.0, smax) };
    let mapper = DataMapper2D {
        plot_box: diagram_rect,
        x_bounds,
        y_bounds,
        xscale: &ScaleKind::Linear,
        yscale: &ScaleKind::Linear,
        invert_x: false,
        invert_y: false,
        color_norm: &ax.config.color_norm,
    };

    let taylor_clip_id = format!("{clip_id}-taylor");
    let ox_r = ox + radius;
    let ox_l = ox - radius;
    let oy_t = oy - radius;
    let oy_b = oy + radius;

    let arc_closed_d = match q {
        2 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2} Z"
        ),
        3 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_b:.2} L {ox:.2} {oy:.2} Z"
        ),
        4 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_r:.2} {oy:.2} Z"
        ),
        _ => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} L {ox:.2} {oy:.2} Z"
        ),
    };
    let arc_stroke_d = match q {
        2 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2}"
        ),
        3 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2} A {radius:.2} {radius:.2} 0 0 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_b:.2}"
        ),
        4 => format!(
            "M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_l:.2} {oy:.2} A {radius:.2} {radius:.2} 0 1 0 {ox_r:.2} {oy:.2} Z"
        ),
        _ => format!("M {ox_r:.2} {oy:.2} A {radius:.2} {radius:.2} 0 0 0 {ox:.2} {oy_t:.2}"),
    };

    let _ = writeln!(
        out,
        "<defs><clipPath id=\"{taylor_clip_id}\"><path d=\"{arc_closed_d}\"/></clipPath></defs>"
    );

    // 1. Arc background fill
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let _ = write!(
        out,
        "<path d=\"{arc_closed_d}\" fill=\"{}\"",
        bg.to_svg_rgb()
    );
    push_opacity_attr(out, "fill-opacity", bg.a);
    out.push_str("/>\n");

    // 2. Concentric std grid arcs, radial correlation spokes, and dashed RMSD arcs clipped to arc
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);
    let has_rmsd = show_rmsd && ref_std.is_some_and(|v| v.is_finite() && v > 0.0);
    const CORR_Q1: &[f64] = &[0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99];
    const CORR_Q2: &[f64] = &[
        -0.99, -0.95, -0.9, -0.8, -0.7, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95,
        0.99,
    ];
    let is_deg_or_rad = matches!(
        theta_unit.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("deg" | "degree" | "degrees" | "rad" | "radian" | "radians")
    );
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
                corr_samples.push((TAU - theta, r));
            } else if q == 4 && r.abs() < 1.0 - 1e-6 {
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
        let base = if q == 1 { CORR_Q1 } else { CORR_Q2 };
        for &r in base {
            let theta = r.clamp(-1.0, 1.0).acos();
            corr_samples.push((theta, r));
            if q == 3 && r <= 1e-6 {
                corr_samples.push((TAU - theta, r));
            } else if q == 4 {
                corr_samples.push((TAU - theta, r));
            }
        }
    }

    let grid_visible = theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0;
    if (grid_visible && (show_rings || show_spokes)) || has_rmsd {
        let _ = writeln!(
            out,
            "<g class=\"taylor-grid\" clip-path=\"url(#{taylor_clip_id})\">"
        );
        if grid_visible {
            let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
            let grid_col = theme.grid_color.to_svg_rgb();
            let grid_lw = theme.grid_linewidth;

            if show_rings {
                for t in &al.y_ticks.major {
                    if !t.value.is_finite() || t.value <= 1e-9 || t.value >= smax - 1e-9 {
                        continue;
                    }
                    let r_px = (t.value / smax) * radius;
                    if r_px <= 1.0 {
                        continue;
                    }
                    let ring_d = match q {
                        2 => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2} A {r_px:.2} {r_px:.2} 0 0 0 {:.2} {oy:.2}",
                            ox + r_px,
                            oy - r_px,
                            ox - r_px
                        ),
                        3 => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2} A {r_px:.2} {r_px:.2} 0 0 0 {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2}",
                            ox + r_px,
                            oy - r_px,
                            ox - r_px,
                            oy + r_px
                        ),
                        4 => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 1 0 {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 1 0 {:.2} {oy:.2}",
                            ox + r_px,
                            ox - r_px,
                            ox + r_px
                        ),
                        _ => format!(
                            "M {:.2} {oy:.2} A {r_px:.2} {r_px:.2} 0 0 0 {ox:.2} {:.2}",
                            ox + r_px,
                            oy - r_px
                        ),
                    };
                    let _ = write!(
                        out,
                        "<path d=\"{ring_d}\" fill=\"none\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }

            if show_spokes {
                for &(theta, _) in &corr_samples {
                    if q == 1 && (theta.cos().abs() < 1e-9 || theta.sin().abs() < 1e-9) {
                        continue;
                    }
                    let ex = ox + radius * theta.cos();
                    let ey = oy - radius * theta.sin();
                    let _ = write!(
                        out,
                        "<line x1=\"{ox:.2}\" y1=\"{oy:.2}\" x2=\"{ex:.2}\" y2=\"{ey:.2}\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }
        }

        if let Some(r_ref) = ref_std.filter(|v| show_rmsd && v.is_finite() && *v > 0.0) {
            let ref_px = ox + (r_ref / smax) * radius;
            let max_rmsd = if q >= 2 {
                smax + r_ref
            } else {
                smax.hypot(r_ref)
            };
            let rmsd_ticks = compute_ticks(0.0, max_rmsd, &ScaleKind::Linear, 5);
            let rmsd_col = Color::from_hex("#2a7b76")
                .unwrap_or(theme.axes_edgecolor)
                .to_svg_rgb();
            let rmsd_lw = theme.grid_linewidth.max(0.70);
            for t in &rmsd_ticks.major {
                if !t.value.is_finite() || t.value <= 1e-9 {
                    continue;
                }
                let r_px = (t.value / smax) * radius;
                if r_px <= 1.0 {
                    continue;
                }
                let _ = write!(
                    out,
                    "<circle cx=\"{ref_px:.2}\" cy=\"{oy:.2}\" r=\"{r_px:.2}\" fill=\"none\" stroke=\"{rmsd_col}\" stroke-width=\"{rmsd_lw:.2}\" stroke-opacity=\"0.55\""
                );
                push_dash_attr(out, LineStyle::Dashed, rmsd_lw);
                out.push_str("/>\n");
            }
        }
        out.push_str("</g>\n");
    }

    // 3. Series & patches in Cartesian (x, y) space clipped to the arc
    if !ax.series.is_empty() || !ax.patches.is_empty() {
        let _ = writeln!(out, "<g clip-path=\"url(#{taylor_clip_id})\">");
        render_interleaved_series_and_patches(
            out,
            spec,
            ax,
            series_order,
            &mapper,
            theme,
            hatches,
        )?;
        out.push_str("</g>\n");
    }

    // 4. Outer arc border & straight spines
    let chrome_ctx = adaptive_chrome_ctx();
    let edge_chrome_ok =
        chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let tick_text_chrome_ok = chrome_ctx.is_some() && crate::chrome::tick_ink_adaptive(theme);
    let tick_stroke_chrome_ok = tick_text_chrome_ok && theme.tick_direction == TickDirection::Out;
    let label_chrome_ok =
        chrome_ctx.is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme));

    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        emit_chrome(out, ChromeKind::Stroke, edge_chrome_ok, |out| {
            let _ = write!(
                out,
                "<path d=\"{arc_stroke_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
                edge_col.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", edge_col.a);
            out.push_str("/>\n");
            match q {
                1 => {
                    push_spine_line(out, ox, oy, ox, oy_t, edge_col, edge_lw);
                    push_spine_line(out, ox, oy, ox_r, oy, edge_col, edge_lw);
                }
                2 => {
                    push_spine_line(out, ox_l, oy, ox_r, oy, edge_col, edge_lw);
                }
                3 => {
                    push_spine_line(out, ox, oy, ox_r, oy, edge_col, edge_lw);
                    push_spine_line(out, ox, oy, ox, oy_b, edge_col, edge_lw);
                }
                _ => {
                    push_spine_line(out, ox_l, oy, ox_r, oy, edge_col, edge_lw);
                    push_spine_line(out, ox, oy_t, ox, oy_b, edge_col, edge_lw);
                }
            }
        });
    }

    // 5. Outer correlation ticks & labels
    let tick_fs = (theme.tick_label_size * 0.92).max(6.0);
    for &(theta, r) in &corr_samples {
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let tx1 = ox + radius * cos_t;
        let ty1 = oy - radius * sin_t;
        let tx2 = ox + (radius + theme.tick_major_size) * cos_t;
        let ty2 = oy - (radius + theme.tick_major_size) * sin_t;
        emit_chrome(out, ChromeKind::Stroke, tick_text_chrome_ok, |out| {
            push_tick_line(
                out,
                tx1,
                ty1,
                tx2,
                ty2,
                theme.tick_color,
                theme.tick_major_width,
            );
        });

        let lbl = format_taylor_theta_tick(theta, r, theta_unit);
        let (_, th) = estimate_text_size(&lbl, tick_fs, false);
        let r_lbl = radius + theme.tick_major_size + theme.tick_major_pad + 1.5;
        let lx = ox + r_lbl * cos_t;
        let ly = oy - r_lbl * sin_t - sin_t * 0.35 * th;
        let align = if cos_t > 0.25 {
            TextAlign::Left
        } else if cos_t < -0.25 {
            TextAlign::Right
        } else {
            TextAlign::Center
        };
        emit_chrome(out, ChromeKind::Text, tick_text_chrome_ok, |out| {
            push_text(
                out,
                &lbl,
                lx,
                ly,
                tick_fs,
                FontWeight::Normal,
                theme.tick_color,
                align,
                0.0,
            );
        });
    }

    // 5b. Correlation arc title (corr_label) along the outer correlation arc
    if let Some(clbl) = corr_label.map(str::trim).filter(|s| !s.is_empty()) {
        if q == 1 {
            let r_title = radius + theme.tick_major_size + theme.tick_major_pad + tick_fs * 1.9;
            let lx = ox + r_title * FRAC_PI_4.cos();
            let ly = oy - r_title * FRAC_PI_4.sin();
            emit_chrome(out, ChromeKind::Text, label_chrome_ok, |out| {
                push_text(
                    out,
                    clbl,
                    lx,
                    ly,
                    theme.label_size,
                    FontWeight::Normal,
                    theme.label_color,
                    TextAlign::Center,
                    45.0,
                );
            });
        } else {
            let ly = (oy - radius - theme.tick_major_size - theme.tick_major_pad - tick_fs * 1.45)
                .max(al.outer_box.y + 4.0);
            emit_chrome(out, ChromeKind::Text, label_chrome_ok, |out| {
                push_text(
                    out,
                    clbl,
                    ox,
                    ly,
                    theme.label_size,
                    FontWeight::Normal,
                    theme.label_color,
                    TextAlign::Center,
                    0.0,
                );
            });
        }
    }

    // 6. Bottom & left std ticks and labels
    let left_x_bound = if q >= 2 { ox_l } else { ox };
    for t in &al.x_ticks.major {
        let px = mapper.map_x(t.value);
        if !px.is_finite() || px < left_x_bound - 0.5 || px > ox_r + 0.5 {
            continue;
        }
        if q == 3 && px < ox - 0.5 {
            continue;
        }
        let (y1, y2) = tick_endpoints(oy, theme.tick_major_size, theme.tick_direction, true);
        emit_chrome(out, ChromeKind::Stroke, tick_stroke_chrome_ok, |out| {
            push_tick_line(
                out,
                px,
                y1,
                px,
                y2,
                theme.tick_color,
                theme.tick_major_width,
            );
        });
        if !t.label.is_empty() {
            let (_, th) = estimate_text_size(&t.label, theme.tick_label_size, false);
            let tick_out = match theme.tick_direction {
                TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
                TickDirection::In => 0.0,
            };
            emit_chrome(out, ChromeKind::Text, tick_text_chrome_ok, |out| {
                push_text(
                    out,
                    &t.label,
                    px,
                    oy + tick_out + theme.tick_major_pad + 0.5 * th,
                    theme.tick_label_size,
                    FontWeight::Normal,
                    theme.tick_color,
                    TextAlign::Center,
                    0.0,
                );
            });
        }
    }

    if q == 1 || q == 3 {
        let top_y_bound = if q == 3 { oy } else { oy_t };
        let bot_y_bound = if q == 3 { oy_b } else { oy };
        for t in &al.y_ticks.major {
            let py = mapper.map_y(t.value);
            if !py.is_finite() || py < top_y_bound - 0.5 || py > bot_y_bound + 0.5 {
                continue;
            }
            if q == 3 && (py - oy).abs() < 0.5 {
                continue;
            }
            let (x1, x2) = tick_endpoints(ox, theme.tick_major_size, theme.tick_direction, false);
            emit_chrome(out, ChromeKind::Stroke, tick_stroke_chrome_ok, |out| {
                push_tick_line(
                    out,
                    x1,
                    py,
                    x2,
                    py,
                    theme.tick_color,
                    theme.tick_major_width,
                );
            });
            if !t.label.is_empty() {
                let tick_out = match theme.tick_direction {
                    TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
                    TickDirection::In => 0.0,
                };
                emit_chrome(out, ChromeKind::Text, tick_text_chrome_ok, |out| {
                    push_text(
                        out,
                        &t.label,
                        ox - tick_out - theme.tick_major_pad,
                        py,
                        theme.tick_label_size,
                        FontWeight::Normal,
                        theme.tick_color,
                        TextAlign::Right,
                        0.0,
                    );
                });
            }
        }
    }

    Ok(())
}
