use crate::SvgError;
use crate::markers::push_marker;
use crate::util::{push_dash_attr, push_opacity_attr, push_text, resolve_vmin_vmax};
use megaplot_core::{AxesSpec, SeriesSpec, StepMode};
use megaplot_layout::AxesLayout;
use megaplot_style::{Color, Colormap, FontWeight, LineStyle, MarkerShape, TextAlign, Theme, estimate_text_size};
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

pub struct PolarMapper {
    pub cx: f64,
    pub cy: f64,
    pub radius: f64,
    pub r_min: f64,
    pub r_max: f64,
}

impl PolarMapper {
    pub fn from_layout(al: &AxesLayout) -> Self {
        let pb = al.plot_box;
        let min_dim = pb.width.min(pb.height);
        let label_margin = (min_dim * 0.14).clamp(12.0, 20.0);
        let radius = (0.5 * min_dim - label_margin).max(8.0);
        let (r_min, r_max) = al.y_bounds;
        Self {
            cx: pb.center_x(),
            cy: pb.center_y(),
            radius,
            r_min,
            r_max,
        }
    }

    #[inline]
    pub fn r_to_px(&self, r: f64) -> Option<f64> {
        let span = self.r_max - self.r_min;
        if !r.is_finite() || !span.is_finite() || span.abs() < 1e-30 {
            return None;
        }
        let frac = ((r - self.r_min) / span).max(0.0);
        Some(frac * self.radius)
    }

    #[inline]
    pub fn map_point(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        if !theta_rad.is_finite() {
            return None;
        }
        let pr = self.r_to_px(r)?;
        let px = self.cx + pr * theta_rad.cos();
        let py = self.cy - pr * theta_rad.sin();
        if px.is_finite() && py.is_finite() {
            Some((px, py))
        } else {
            None
        }
    }
}

pub fn render_axes_polar(
    out: &mut String,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_id: &str,
    series_order: &[usize],
) -> Result<(), SvgError> {
    let mapper = PolarMapper::from_layout(al);
    let cx = mapper.cx;
    let cy = mapper.cy;
    let radius = mapper.radius;
    let polar_clip_id = format!("{clip_id}-polar");

    let _ = writeln!(
        out,
        "<defs><clipPath id=\"{polar_clip_id}\"><circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\"/></clipPath></defs>"
    );

    // 1. Circular axes background
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let _ = write!(
        out,
        "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\" fill=\"{}\"",
        bg.to_svg_rgb()
    );
    push_opacity_attr(out, "fill-opacity", bg.a);
    out.push_str("/>\n");

    // 2. Polar grid rings & 45-degree radial spokes
    let show_rings = ax.config.grid_y.unwrap_or(true);
    let show_spokes = ax.config.grid_x.unwrap_or(true);
    if theme.grid_linestyle != LineStyle::None && theme.grid_alpha > 0.0 && theme.grid_linewidth > 0.0
    {
        let grid_alpha = (theme.grid_color.a * theme.grid_alpha).clamp(0.0, 1.0);
        let grid_col = theme.grid_color.to_svg_rgb();
        let grid_lw = theme.grid_linewidth;

        if show_rings {
            for t in &al.y_ticks.major {
                if let Some(pr) = mapper.r_to_px(t.value)
                    && pr > 0.5
                    && pr < radius - 0.5
                {
                    let _ = write!(
                        out,
                        "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{pr:.2}\" fill=\"none\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                    );
                    push_opacity_attr(out, "stroke-opacity", grid_alpha);
                    push_dash_attr(out, theme.grid_linestyle, grid_lw);
                    out.push_str("/>\n");
                }
            }
        }

        if show_spokes {
            for deg in (0..360).step_by(45) {
                let rad = (deg as f64).to_radians();
                let ex = cx + radius * rad.cos();
                let ey = cy - radius * rad.sin();
                let _ = write!(
                    out,
                    "<line x1=\"{cx:.2}\" y1=\"{cy:.2}\" x2=\"{ex:.2}\" y2=\"{ey:.2}\" stroke=\"{grid_col}\" stroke-width=\"{grid_lw:.2}\""
                );
                push_opacity_attr(out, "stroke-opacity", grid_alpha);
                push_dash_attr(out, theme.grid_linestyle, grid_lw);
                out.push_str("/>\n");
            }
        }
    }

    // 3. Polar-transformed series inside circular clip path
    if !ax.series.is_empty() {
        let _ = writeln!(out, "<g clip-path=\"url(#{polar_clip_id})\">");
        for &idx in series_order {
            render_polar_series(out, &ax.series[idx], &mapper, ax, theme)?;
        }
        out.push_str("</g>\n");
    }

    // 4. Circular outer border spine
    let edge_col = theme.axes_edgecolor;
    let edge_lw = theme.axes_linewidth;
    if edge_lw > 0.0 && edge_col.a > 0.0 {
        let _ = write!(
            out,
            "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
            edge_col.to_svg_rgb()
        );
        push_opacity_attr(out, "stroke-opacity", edge_col.a);
        out.push_str("/>\n");
    }

    // 5. Radial tick labels along 22.5 deg (between 0 and 45 deg spokes)
    let label_angle = 22.5_f64.to_radians();
    for t in &al.y_ticks.major {
        if t.label.is_empty() {
            continue;
        }
        if let Some(pr) = mapper.r_to_px(t.value)
            && pr > 2.0
            && pr <= radius + 0.5
        {
            let lx = cx + pr * label_angle.cos();
            let ly = cy - pr * label_angle.sin();
            push_text(
                out,
                &t.label,
                lx,
                ly,
                (theme.tick_label_size * 0.9).max(6.0),
                FontWeight::Normal,
                theme.tick_color,
                TextAlign::Center,
                0.0,
            );
        }
    }

    // 6. Outer degree labels (0°, 45°, ..., 315°)
    let label_pad = 4.0;
    for deg in (0..360).step_by(45) {
        let rad = (deg as f64).to_radians();
        let cos_a = rad.cos();
        let sin_a = rad.sin();
        let lbl = format!("{deg}°");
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
            theme.tick_color,
            align,
            0.0,
        );
    }

    Ok(())
}

fn render_polar_series(
    out: &mut String,
    series: &SeriesSpec,
    mapper: &PolarMapper,
    ax: &AxesSpec,
    theme: &Theme,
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
                mapper,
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
                mapper,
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
        let cmap = Colormap::by_name(colormap.unwrap_or(&theme.cmap_sequential))?;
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
    mapper: &PolarMapper,
) {
    let n = positions.len().min(heights.len());
    let half_w = 0.5 * width.abs();
    let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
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

        let t0 = pos - half_w;
        let t1 = pos + half_w;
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
    mapper: &PolarMapper,
) {
    let n = theta.len().min(r1.len()).min(r2.len());
    if n < 2 {
        return;
    }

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
            let fill_alpha = (color.a * alpha).clamp(0.0, 1.0);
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
