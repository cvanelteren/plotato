use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch, resolve_hatch_color};
use crate::markers::push_marker;
use crate::util::{push_dash_attr, push_opacity_attr, push_text, resolve_vmin_vmax};
use plotato_core::{
    AxesSpec, FigureSpec, FormatterSpec, LocatorSpec, ScaleKind, SeriesSpec, StepMode,
    compute_ticks, format_tick_with_spec,
};
use plotato_layout::AxesLayout;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, estimate_text_size,
};
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

pub struct PolarMapper {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub r_min: f64,
    pub r_max: f64,
    pub r_origin: f64,
    pub r_scale_log: bool,
    pub theta0_rad: f64,
    pub theta_dir: f64,
}

impl PolarMapper {
    pub fn from_axes(ax: &AxesSpec, al: &AxesLayout) -> Self {
        let pb = al.plot_box;
        let min_dim = pb.width.min(pb.height);
        let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
        let radius = (0.5 * min_dim - label_margin).max(8.0);
        let (r_min, r_max) = al.y_bounds;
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
        Self {
            cx: pb.center_x(),
            cy: pb.center_y(),
            radius,
            r_min,
            r_max,
            r_origin,
            r_scale_log,
            theta0_rad,
            theta_dir,
        }
    }

    #[inline]
    pub fn screen_angle(&self, theta_rad: f64) -> f64 {
        self.theta0_rad + self.theta_dir * theta_rad
    }

    #[inline]
    fn log_lo(&self) -> f64 {
        if self.r_origin > 0.0 {
            self.r_origin
        } else if self.r_min > 0.0 {
            self.r_min
        } else {
            (self.r_max * 1e-3).min(1.0).max(1e-12)
        }
    }

    #[inline]
    pub fn r_to_px(&self, r: f64) -> Option<f64> {
        if !r.is_finite() {
            return None;
        }
        if self.r_scale_log {
            if r <= 0.0 || !self.r_max.is_finite() || self.r_max <= 0.0 {
                return None;
            }
            let lo = self.log_lo();
            if self.r_max <= lo {
                return None;
            }
            let log_span = self.r_max.log10() - lo.log10();
            if !log_span.is_finite() || log_span.abs() < 1e-30 {
                return None;
            }
            let frac = ((r.log10() - lo.log10()) / log_span).max(0.0);
            Some(frac * self.radius)
        } else {
            let span = self.r_max - self.r_origin;
            if !span.is_finite() || span.abs() < 1e-30 {
                return None;
            }
            let frac = ((r - self.r_origin) / span).max(0.0);
            Some(frac * self.radius)
        }
    }

    #[inline]
    pub fn map_point(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() {
            return None;
        }
        let pr = self.r_to_px(r)?;
        let ang = self.screen_angle(theta_rad);
        let px = self.cx + pr * ang.cos();
        let py = self.cy - pr * ang.sin();
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }
}

fn polar_region_path(
    cx: f64,
    cy: f64,
    r_in: f64,
    r_out: f64,
    sector_screen: Option<(f64, f64)>,
) -> String {
    if let Some((sa, sb)) = sector_screen {
        let sweep = sb - sa;
        let large_arc = if sweep > PI { 1 } else { 0 };
        let ox0 = cx + r_out * sa.cos();
        let oy0 = cy - r_out * sa.sin();
        let ox1 = cx + r_out * sb.cos();
        let oy1 = cy - r_out * sb.sin();
        if r_in <= 0.5 {
            format!(
                "M {cx:.2} {cy:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} Z"
            )
        } else {
            let ix0 = cx + r_in * sa.cos();
            let iy0 = cy - r_in * sa.sin();
            let ix1 = cx + r_in * sb.cos();
            let iy1 = cy - r_in * sb.sin();
            format!(
                "M {ix0:.2} {iy0:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} L {ix1:.2} {iy1:.2} A {r_in:.2} {r_in:.2} 0 {large_arc} 1 {ix0:.2} {iy0:.2} Z"
            )
        }
    } else if r_in <= 0.5 {
        format!(
            "M {:.2} {cy:.2} A {r_out:.2} {r_out:.2} 0 1 0 {:.2} {cy:.2} A {r_out:.2} {r_out:.2} 0 1 0 {:.2} {cy:.2} Z",
            cx + r_out,
            cx - r_out,
            cx + r_out
        )
    } else {
        format!(
            "M {:.2} {cy:.2} A {r_out:.2} {r_out:.2} 0 1 0 {:.2} {cy:.2} A {r_out:.2} {r_out:.2} 0 1 0 {:.2} {cy:.2} Z M {:.2} {cy:.2} A {r_in:.2} {r_in:.2} 0 1 1 {:.2} {cy:.2} A {r_in:.2} {r_in:.2} 0 1 1 {:.2} {cy:.2} Z",
            cx + r_out,
            cx - r_out,
            cx + r_out,
            cx + r_in,
            cx - r_in,
            cx + r_in
        )
    }
}

pub fn render_axes_polar(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let mapper = PolarMapper::from_axes(ax, al);
    let polar = &ax.config.polar;
    let cx = mapper.cx;
    let cy = mapper.cy;
    let radius = mapper.radius;
    let polar_clip_id = format!("{clip_id}-polar");

    let sector_deg = polar.thetalim.and_then(|(a, b)| {
        let span = (b - a).abs();
        if a.is_finite() && b.is_finite() && span > 1e-6 && span < 360.0 - 1e-6 {
            Some((a.min(b), a.max(b)))
        } else {
            None
        }
    });
    let sector_screen = sector_deg.map(|(t0, t1)| {
        let s0 = mapper.screen_angle(t0.to_radians());
        let s1 = mapper.screen_angle(t1.to_radians());
        if s0 <= s1 { (s0, s1) } else { (s1, s0) }
    });
    let r_inner = if mapper.r_origin < mapper.r_min {
        mapper
            .r_to_px(mapper.r_min)
            .unwrap_or(0.0)
            .clamp(0.0, (radius - 1.0).max(0.0))
    } else {
        0.0
    };
    let is_annular = r_inner > 0.5 && sector_screen.is_none();
    let region_path = polar_region_path(cx, cy, r_inner, radius, sector_screen);
    let fill_rule_attr = if is_annular {
        " fill-rule=\"evenodd\""
    } else {
        ""
    };

    if sector_screen.is_none() && r_inner <= 0.5 {
        let _ = writeln!(
            out,
            "<defs><clipPath id=\"{polar_clip_id}\"><circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\"/></clipPath></defs>"
        );
    } else {
        let _ = writeln!(
            out,
            "<defs><clipPath id=\"{polar_clip_id}\"><path d=\"{region_path}\"{fill_rule_attr}/></clipPath></defs>"
        );
    }

    // 1. Polar axes background
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if sector_screen.is_none() && r_inner <= 0.5 {
        let _ = write!(
            out,
            "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\" fill=\"{}\"",
            bg.to_svg_rgb()
        );
    } else {
        let _ = write!(
            out,
            "<path d=\"{region_path}\"{fill_rule_attr} fill=\"{}\"",
            bg.to_svg_rgb()
        );
    }
    push_opacity_attr(out, "fill-opacity", bg.a);
    out.push_str("/>\n");

    let r_ticks_owned;
    let r_ticks = if mapper.r_scale_log
        && !matches!(ax.config.yscale, ScaleKind::Log { .. })
        && ax.config.y_locator.is_none()
        && ax.config.yticks.is_none()
    {
        r_ticks_owned = compute_ticks(
            mapper.log_lo(),
            mapper.r_max,
            &ScaleKind::Log { base: 10.0 },
            5,
        );
        &r_ticks_owned
    } else {
        &al.y_ticks
    };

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

    // 2. Polar grid rings & radial spokes
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);
    if theme.grid_linestyle != LineStyle::None
        && theme.grid_alpha > 0.0
        && theme.grid_linewidth > 0.0
    {
        let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
        let grid_col = theme.grid_color.to_svg_rgb();
        let grid_lw = theme.grid_linewidth;

        if show_rings {
            for t in &r_ticks.major {
                if let Some(pr) = mapper.r_to_px(t.value)
                    && pr > r_inner + 0.5
                    && pr < radius - 0.5
                {
                    if let Some((sa, sb)) = sector_screen {
                        let sweep = sb - sa;
                        let large_arc = if sweep > PI { 1 } else { 0 };
                        let x0 = cx + pr * sa.cos();
                        let y0 = cy - pr * sa.sin();
                        let x1 = cx + pr * sb.cos();
                        let y1 = cy - pr * sb.sin();
                        let _ = write!(
                            out,
                            "<path d=\"M {x0:.2} {y0:.2} A {pr:.2} {pr:.2} 0 {large_arc} 0 {x1:.2} {y1:.2}\" fill=\"none\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                        );
                    } else {
                        let _ = write!(
                            out,
                            "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{pr:.2}\" fill=\"none\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                        );
                    }
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }
        }

        if show_spokes {
            for &deg in &spoke_degs {
                let rad = mapper.screen_angle(deg.to_radians());
                let (ca, sa) = (rad.cos(), rad.sin());
                let sx = cx + r_inner * ca;
                let sy = cy - r_inner * sa;
                let ex = cx + radius * ca;
                let ey = cy - radius * sa;
                let _ = write!(
                    out,
                    "<line x1=\"{sx:.2}\" y1=\"{sy:.2}\" x2=\"{ex:.2}\" y2=\"{ey:.2}\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                );
                push_opacity_attr(out, "stroke-opacity", grid_alpha);
                push_dash_attr(out, theme.grid_linestyle, grid_lw);
                out.push_str("/>\n");
            }
        }
    }

    // 3. Polar-transformed series inside clip path
    if !ax.series.is_empty() {
        let _ = writeln!(out, "<g clip-path=\"url(#{polar_clip_id})\">");
        for &idx in series_order {
            render_polar_series(out, spec, &ax.series[idx], &mapper, ax, theme, hatches)?;
        }
        out.push_str("</g>\n");
    }

    // 4. Outer border spine (honoring show_r_border & x_color/y_color)
    let polar_accent = ax.config.x_color.or(ax.config.y_color);
    let edge_col = polar_accent.unwrap_or(theme.axes_edgecolor);
    let theta_tick_col = polar_accent.unwrap_or(theme.tick_color);
    let r_tick_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.tick_color);
    let r_lbl_col = ax
        .config
        .y_color
        .or(ax.config.x_color)
        .unwrap_or(theme.label_color);
    let theta_lbl_col = polar_accent.unwrap_or(theme.label_color);
    let edge_lw = theme.axes_linewidth;
    if polar.show_r_border && edge_lw > 0.0 && edge_col.a > 0.0 {
        if sector_screen.is_none() && r_inner <= 0.5 {
            let _ = write!(
                out,
                "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
                edge_col.to_svg_rgb()
            );
        } else {
            let _ = write!(
                out,
                "<path d=\"{region_path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\" stroke-linejoin=\"round\"",
                edge_col.to_svg_rgb()
            );
        }
        push_opacity_attr(out, "stroke-opacity", edge_col.a);
        out.push_str("/>\n");
    }

    // 5. Radial tick labels: for partial sectors, place outside start spoke into open cutout
    let dir_sign = if polar.theta_dir < 0.0 { -1.0 } else { 1.0 };
    let is_partial = sector_deg.is_some();
    let r_pos_deg = if let Some((t0, _t1)) = sector_deg {
        t0
    } else {
        polar.r_label_pos_deg
    };
    let label_angle = mapper.screen_angle(r_pos_deg.to_radians());
    let (ext_nx, ext_ny, r_align) = if is_partial {
        let nx = dir_sign * label_angle.sin();
        let ny = dir_sign * label_angle.cos();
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
    let ext_pad = if is_partial { 5.5 } else { 0.0 };
    let r_fs = (theme.tick_label_size * 0.92).max(6.0);
    let thin_radial = radius < 55.0;
    let min_r_sep = (r_fs * 1.45).max(11.5);
    let mut last_r_px: Option<f64> = None;
    let mut placed_r_boxes: Vec<(f64, f64, f64, f64)> = Vec::new();
    let min_pr = if is_partial && r_inner > 0.5 {
        r_inner - 0.5
    } else {
        r_inner + 2.0
    };
    for t in &r_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if let Some(pr) = mapper.r_to_px(t.value)
            && pr >= min_pr
            && pr <= radius + 0.5
        {
            let lx = cx + pr * label_angle.cos() + ext_nx * ext_pad;
            let ly = cy - pr * label_angle.sin() + ext_ny * ext_pad;
            if thin_radial {
                if let Some(prev_pr) = last_r_px
                    && (pr - prev_pr).abs() < min_r_sep
                {
                    continue;
                }
                let (tw, th) = estimate_text_size(&t.label, r_fs, false);
                let (x0, y0, x1, y1) = (lx - 0.5 * tw, ly - 0.5 * th, lx + 0.5 * tw, ly + 0.5 * th);
                if placed_r_boxes.iter().any(|&(ox0, oy0, ox1, oy1)| {
                    x0 < ox1 + 2.0 && x1 + 2.0 > ox0 && y0 < oy1 + 1.5 && y1 + 1.5 > oy0
                }) {
                    continue;
                }
                placed_r_boxes.push((x0, y0, x1, y1));
                last_r_px = Some(pr);
            }
            push_text(
                out,
                &t.label,
                lx,
                ly,
                r_fs,
                FontWeight::Normal,
                r_tick_col,
                r_align,
                0.0,
            );
        }
    }

    // 6. Outer theta degree labels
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
        let rad = mapper.screen_angle(deg.to_radians());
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
        push_text(
            out,
            &lbl,
            lx,
            ly,
            theme.tick_label_size,
            FontWeight::Normal,
            theta_tick_col,
            align,
            0.0,
        );
    }

    // 7. Optional r_label and theta_label
    if let Some(rlbl) = polar
        .r_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let r_mid = (0.55 * (r_inner + radius)).clamp(r_inner + 4.0, radius - 4.0);
        let perp_off = (theme.tick_label_size + 4.0).min(14.0);
        let lx = cx + r_mid * label_angle.cos() - perp_off * label_angle.sin();
        let ly = cy - r_mid * label_angle.sin() - perp_off * label_angle.cos();
        push_text(
            out,
            rlbl,
            lx,
            ly,
            theme.label_size,
            FontWeight::Normal,
            r_lbl_col,
            TextAlign::Center,
            0.0,
        );
    }

    if let Some(tlbl) = polar
        .theta_label
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let (lx, ly) = if let Some((sa, sb)) = sector_screen {
            let mid = 0.5 * (sa + sb);
            let r_pos = radius + theme.tick_label_size + 12.0;
            (cx + r_pos * mid.cos(), cy - r_pos * mid.sin())
        } else {
            (
                cx,
                (cy + radius + theme.tick_label_size + 12.0).min(al.outer_box.bottom() - 4.0),
            )
        };
        push_text(
            out,
            tlbl,
            lx,
            ly,
            theme.label_size,
            FontWeight::Normal,
            theta_lbl_col,
            TextAlign::Center,
            0.0,
        );
    }

    Ok(())
}

fn render_polar_series(
    out: &mut String,
    spec: &FigureSpec,
    series: &SeriesSpec,
    mapper: &PolarMapper,
    ax: &AxesSpec,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    match series {
        SeriesSpec::Line {
            x,
            y,
            color,
            linewidth,
            linestyle,
            marker,
            markersize,
            alpha,
            step,
            ..
        } => {
            render_polar_line(
                out,
                x,
                y,
                *color,
                *linewidth,
                *linestyle,
                *marker,
                *markersize,
                *alpha,
                *step,
                mapper,
            );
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
            render_polar_scatter(
                out,
                spec,
                x,
                y,
                sizes,
                *color,
                c_values.as_deref(),
                colormap.as_deref(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                mapper,
                ax,
                theme,
            )?;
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
            hatch,
            ..
        } => {
            render_polar_bar(
                out,
                positions,
                heights,
                bottoms.as_deref(),
                *width,
                *color,
                *edgecolor,
                *edgewidth,
                *alpha,
                resolve_hatch(*hatch, ax.config.hatch),
                mapper,
                theme,
                hatches,
            );
        }
        SeriesSpec::FillBetween {
            x,
            y1,
            y2,
            color,
            alpha,
            edgecolor,
            edgewidth,
            hatch,
            ..
        } => {
            render_polar_fill_between(
                out,
                x,
                y1,
                y2,
                *color,
                *alpha,
                *edgecolor,
                *edgewidth,
                resolve_hatch(*hatch, ax.config.hatch),
                mapper,
                theme,
                hatches,
            );
        }
        _ => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_polar_line(
    out: &mut String,
    theta: &[f64],
    r: &[f64],
    color: Color,
    linewidth: f64,
    linestyle: LineStyle,
    marker: MarkerShape,
    markersize: f64,
    alpha: f32,
    step: StepMode,
    mapper: &PolarMapper,
) {
    let n = theta.len().min(r.len());
    if n == 0 {
        return;
    }
    let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);

    if linestyle != LineStyle::None && linewidth > 0.0 && eff_alpha > 0.0 {
        let mut path_d = String::new();
        let mut prev: Option<(f64, f64, f64, f64)> = None;
        let mut seg_len = 0usize;
        let mut seg_start: Option<(f64, f64)> = None;

        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(theta[i], r[i]) {
                if let Some((ax_p, ay_p, prev_t, prev_r)) = prev {
                    if seg_len == 1
                        && let Some((sx, sy)) = seg_start
                    {
                        let _ = write!(path_d, "M {sx:.2} {sy:.2}");
                    }
                    match step {
                        StepMode::None => {
                            let _ = write!(path_d, " L {px:.2} {py:.2}");
                        }
                        StepMode::Pre => {
                            if let Some((mx, my)) = mapper.map_point(prev_t, r[i]) {
                                let _ = write!(path_d, " L {mx:.2} {my:.2}");
                            }
                            let _ = write!(path_d, " L {px:.2} {py:.2}");
                        }
                        StepMode::Post => {
                            if let Some((mx, my)) = mapper.map_point(theta[i], prev_r) {
                                let _ = write!(path_d, " L {mx:.2} {my:.2}");
                            }
                            let _ = write!(path_d, " L {px:.2} {py:.2}");
                        }
                        StepMode::Mid => {
                            let mt = 0.5 * (prev_t + theta[i]);
                            if let Some((m1x, m1y)) = mapper.map_point(mt, prev_r) {
                                let _ = write!(path_d, " L {m1x:.2} {m1y:.2}");
                            }
                            if let Some((m2x, m2y)) = mapper.map_point(mt, r[i]) {
                                let _ = write!(path_d, " L {m2x:.2} {m2y:.2}");
                            }
                            let _ = write!(path_d, " L {px:.2} {py:.2}");
                        }
                    }
                    let _ = (ax_p, ay_p);
                    seg_len += 1;
                } else {
                    if !path_d.is_empty() {
                        path_d.push(' ');
                    }
                    seg_start = Some((px, py));
                    seg_len = 1;
                }
                prev = Some((px, py, theta[i], r[i]));
            } else {
                prev = None;
                seg_start = None;
                seg_len = 0;
            }
        }

        if !path_d.is_empty() {
            let _ = write!(
                out,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                color.to_svg_rgb()
            );
            push_opacity_attr(out, "stroke-opacity", eff_alpha);
            push_dash_attr(out, linestyle, linewidth);
            out.push_str("/>\n");
        }
    }

    if marker != MarkerShape::None && markersize > 0.0 {
        for i in 0..n {
            if let Some((px, py)) = mapper.map_point(theta[i], r[i]) {
                push_marker(out, marker, px, py, markersize, color, None, 0.0, alpha);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_polar_scatter(
    out: &mut String,
    spec: &FigureSpec,
    theta: &[f64],
    r: &[f64],
    sizes: &[f64],
    color: Color,
    c_values: Option<&[f64]>,
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    marker: MarkerShape,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    mapper: &PolarMapper,
    ax: &AxesSpec,
    theme: &Theme,
) -> Result<(), SvgError> {
    if marker == MarkerShape::None {
        return Ok(());
    }
    let n = theta.len().min(r.len());
    if n == 0 {
        return Ok(());
    }

    let cmap_ctx = if let Some(cv) = c_values {
        let cmap = spec.resolve_colormap(colormap.unwrap_or(&theme.cmap_sequential))?;
        let (lo, hi) = resolve_vmin_vmax(cv, vmin, vmax);
        Some((cv, cmap, lo, hi))
    } else {
        None
    };

    let default_area = theme.marker_size * theme.marker_size;
    for i in 0..n {
        let Some((px, py)) = mapper.map_point(theta[i], r[i]) else {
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
        let diam = area.sqrt();
        let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            cmap.sample(ax.config.color_norm.normalize(v, lo, hi))
        } else {
            color
        };
        push_marker(
            out, marker, px, py, diam, pt_col, edgecolor, edgewidth, alpha,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_polar_bar(
    out: &mut String,
    positions: &[f64],
    heights: &[f64],
    bottoms: Option<&[f64]>,
    width: f64,
    color: Color,
    edgecolor: Option<Color>,
    edgewidth: f64,
    alpha: f32,
    hatch: HatchPattern,
    mapper: &PolarMapper,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);
    let cx = mapper.cx;
    let cy = mapper.cy;

    for i in 0..n {
        let pos = positions[i];
        let h = heights[i];
        let b = bottoms.and_then(|bs| bs.get(i).copied()).unwrap_or(0.0);
        if !pos.is_finite() || !h.is_finite() || !b.is_finite() {
            continue;
        }
        let Some(pr0) = mapper.r_to_px(b) else {
            continue;
        };
        let Some(pr1) = mapper.r_to_px(b + h) else {
            continue;
        };
        let r_in = pr0.min(pr1);
        let r_out = pr0.max(pr1);
        if r_out <= 0.05 {
            continue;
        }

        let s0 = mapper.screen_angle(pos - half_w);
        let s1 = mapper.screen_angle(pos + half_w);
        let (t0, t1) = if s0 <= s1 { (s0, s1) } else { (s1, s0) };
        let sweep = (t1 - t0).abs();
        if sweep < 1e-6 {
            continue;
        }

        let path_d = if sweep >= TAU - 1e-4 {
            let mut d = format!(
                "M {:.2} {cy:.2} A {r_out:.2} {r_out:.2} 0 1 0 {:.2} {cy:.2} A {r_out:.2} {r_out:.2} 0 1 0 {:.2} {cy:.2} Z",
                cx + r_out,
                cx - r_out,
                cx + r_out
            );
            if r_in > 0.05 {
                let _ = write!(
                    d,
                    " M {:.2} {cy:.2} A {r_in:.2} {r_in:.2} 0 1 1 {:.2} {cy:.2} A {r_in:.2} {r_in:.2} 0 1 1 {:.2} {cy:.2} Z",
                    cx + r_in,
                    cx - r_in,
                    cx + r_in
                );
            }
            d
        } else {
            let (ta, tb) = if t1 >= t0 { (t0, t1) } else { (t1, t0) };
            let large_arc = if sweep > PI { 1 } else { 0 };
            let ox0 = cx + r_out * ta.cos();
            let oy0 = cy - r_out * ta.sin();
            let ox1 = cx + r_out * tb.cos();
            let oy1 = cy - r_out * tb.sin();
            if r_in <= 0.05 {
                format!(
                    "M {cx:.2} {cy:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} Z"
                )
            } else {
                let ix0 = cx + r_in * ta.cos();
                let iy0 = cy - r_in * ta.sin();
                let ix1 = cx + r_in * tb.cos();
                let iy1 = cy - r_in * tb.sin();
                format!(
                    "M {ix0:.2} {iy0:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} L {ix1:.2} {iy1:.2} A {r_in:.2} {r_in:.2} 0 {large_arc} 1 {ix0:.2} {iy0:.2} Z"
                )
            }
        };

        if let Some(pat_id) = hatch_id.as_deref() {
            if fill_alpha > 0.0 {
                let _ = write!(out, "<path d=\"{path_d}\"");
                if sweep >= TAU - 1e-4 && r_in > 0.05 {
                    out.push_str(" fill-rule=\"evenodd\"");
                }
                let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
                out.push_str(" stroke=\"none\"/>\n");
            }
            let _ = write!(out, "<path d=\"{path_d}\"");
            if sweep >= TAU - 1e-4 && r_in > 0.05 {
                out.push_str(" fill-rule=\"evenodd\"");
            }
            let _ = write!(out, " fill=\"url(#{pat_id})\"");
            if let Some(ec) = edgecolor
                && edgewidth > 0.0
            {
                let sa = (ec.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                }
            }
            out.push_str("/>\n");
        } else {
            let _ = write!(out, "<path d=\"{path_d}\"");
            if sweep >= TAU - 1e-4 && r_in > 0.05 {
                out.push_str(" fill-rule=\"evenodd\"");
            }
            if fill_alpha > 0.0 {
                let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                push_opacity_attr(out, "fill-opacity", fill_alpha);
            } else {
                out.push_str(" fill=\"none\"");
            }
            if let Some(ec) = edgecolor
                && edgewidth > 0.0
            {
                let sa = (ec.a * alpha).clamp(0.0, 1.0);
                if sa > 0.0 {
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\" stroke-linejoin=\"round\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                }
            }
            out.push_str("/>\n");
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_polar_fill_between(
    out: &mut String,
    theta: &[f64],
    r1: &[f64],
    r2: &[f64],
    color: Color,
    alpha: f32,
    edgecolor: Option<Color>,
    edgewidth: f64,
    hatch: HatchPattern,
    mapper: &PolarMapper,
    theme: &Theme,
    hatches: &mut HatchRegistry,
) {
    let n = theta.len().min(r1.len()).min(r2.len());
    if n < 2 {
        return;
    }

    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
    let hatch_col = resolve_hatch_color(color, fill_alpha, edgecolor, theme);
    let hatch_id = hatches.register(hatch, hatch_col, alpha);

    let mut run_top: Vec<(f64, f64)> = Vec::new();
    let mut run_bot: Vec<(f64, f64)> = Vec::new();

    let flush = |out: &mut String, top: &mut Vec<(f64, f64)>, bot: &mut Vec<(f64, f64)>| {
        if top.len() >= 2 {
            let mut path_d = String::new();
            let _ = write!(path_d, "M {:.2} {:.2}", top[0].0, top[0].1);
            for &(px, py) in &top[1..] {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            for &(px, py) in bot.iter().rev() {
                let _ = write!(path_d, " L {px:.2} {py:.2}");
            }
            path_d.push_str(" Z");
            if let Some(pat_id) = hatch_id.as_deref() {
                if fill_alpha > 0.0 {
                    let _ = write!(out, "<path d=\"{path_d}\" fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                    out.push_str(" stroke=\"none\"/>\n");
                }
                let _ = write!(out, "<path d=\"{path_d}\" fill=\"url(#{pat_id})\"");
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let sa = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            } else {
                let _ = write!(out, "<path d=\"{path_d}\"");
                if fill_alpha > 0.0 {
                    let _ = write!(out, " fill=\"{}\"", color.to_svg_rgb());
                    push_opacity_attr(out, "fill-opacity", fill_alpha);
                } else {
                    out.push_str(" fill=\"none\"");
                }
                if let Some(ec) = edgecolor
                    && edgewidth > 0.0
                {
                    let sa = (ec.a * alpha).clamp(0.0, 1.0);
                    let _ = write!(
                        out,
                        " stroke=\"{}\" stroke-width=\"{edgewidth:.2}\"",
                        ec.to_svg_rgb()
                    );
                    push_opacity_attr(out, "stroke-opacity", sa);
                } else {
                    out.push_str(" stroke=\"none\"");
                }
                out.push_str("/>\n");
            }
        }
        top.clear();
        bot.clear();
    };

    for i in 0..n {
        if let (Some(p1), Some(p2)) = (
            mapper.map_point(theta[i], r1[i]),
            mapper.map_point(theta[i], r2[i]),
        ) {
            run_top.push(p1);
            run_bot.push(p2);
        } else {
            flush(out, &mut run_top, &mut run_bot);
        }
    }
    flush(out, &mut run_top, &mut run_bot);
}
