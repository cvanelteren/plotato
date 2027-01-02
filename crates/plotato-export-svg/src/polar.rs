use crate::SvgError;
use crate::hatch::{HatchRegistry, resolve_hatch_color};
use crate::markers::{MarkerStyle, push_marker};
use crate::util::{SvgTextStyle, push_dash_attr, push_opacity_attr, push_svg_cmd_xy, push_text};
use plotato_core::polar_marks::{
    POLAR_PROFILE_SVG, PolarAccentColors, PolarArcStyle, PolarFrame, PolarLineStyle, PolarProfile,
    PolarQuiverArrow, PolarSink, PolarWedge, PolarWedgeStyle, compute_polar_axis_titles,
    compute_polar_radial_labels, compute_polar_spokes, compute_polar_theta_labels,
    resolve_polar_radial_ticks, try_lower_polar_series,
};
use plotato_core::{AxesSpec, FigureSpec};
use plotato_layout::AxesLayout;
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use plotato_style::{Color, FontWeight, HatchPattern, LineStyle, MarkerShape, Theme};
use std::f64::consts::{PI, TAU};
use std::fmt::Write as _;

/// Thin SVG wrapper around [`PolarFrame`] preserving `from_axes` and `map_point` for overlays.
pub(crate) struct PolarMapper(PolarFrame);

impl PolarMapper {
    pub(crate) fn from_axes(ax: &AxesSpec, al: &AxesLayout) -> Self {
        let pb = al.plot_box;
        Self(PolarFrame::from_axes_svg(
            [pb.x, pb.y, pb.width, pb.height],
            al.y_bounds,
            ax,
        ))
    }

    #[inline]
    pub(crate) fn map_point(&self, theta_rad: f64, r: f64) -> Option<(f64, f64)> {
        self.0.map_point(theta_rad, r)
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
        let large_arc = usize::from(sweep > PI);
        let (ox0, oy0) = (cx + r_out * sa.cos(), cy - r_out * sa.sin());
        let (ox1, oy1) = (cx + r_out * sb.cos(), cy - r_out * sb.sin());
        if r_in <= 0.5 {
            format!(
                "M {cx:.2} {cy:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} Z"
            )
        } else {
            let (ix0, iy0) = (cx + r_in * sa.cos(), cy - r_in * sa.sin());
            let (ix1, iy1) = (cx + r_in * sb.cos(), cy - r_in * sb.sin());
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

pub(crate) fn push_polar_simple_line(
    out: &mut String,
    a: (f64, f64),
    b: (f64, f64),
    color: Color,
    width: f64,
    alpha: f32,
) {
    let (x1, y1) = a;
    let (x2, y2) = b;
    if alpha > 0.0 && x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite() {
        out.push_str("<line x1=\"");
        push_fixed2(out, x1);
        out.push_str("\" y1=\"");
        push_fixed2(out, y1);
        out.push_str("\" x2=\"");
        push_fixed2(out, x2);
        out.push_str("\" y2=\"");
        push_fixed2(out, y2);
        out.push_str("\" stroke=\"");
        push_svg_rgb(out, color);
        out.push_str("\" stroke-width=\"");
        push_fixed2(out, width);
        out.push_str("\" stroke-linecap=\"round\"");
        push_opacity_attr(out, "stroke-opacity", alpha);
        out.push_str("/>\n");
    }
}

fn emit_polar_text(out: &mut String, item: &plotato_core::polar_marks::PolarTextItem) {
    push_text(
        out,
        &item.text,
        (item.x, item.y),
        SvgTextStyle::plain(
            item.font_size,
            FontWeight::Normal,
            item.color,
            item.align,
            item.rotation_deg,
        ),
    );
}

pub(crate) fn render_axes_polar(
    out: &mut String,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    theme: &Theme,
    clip_order: (&str, &[usize]),
    hatches: &mut HatchRegistry,
) -> Result<(), SvgError> {
    let (clip_id, series_order) = clip_order;
    let pb = al.plot_box;
    let frame = PolarFrame::from_axes_svg([pb.x, pb.y, pb.width, pb.height], al.y_bounds, ax);
    let polar = &ax.config.polar;
    let (cx, cy, radius, r_inner) = (frame.cx, frame.cy, frame.radius, frame.inner_r);
    let polar_clip_id = format!("{clip_id}-polar");

    let is_annular = r_inner > 0.5 && frame.sector_screen.is_none();
    let region_path = polar_region_path(cx, cy, r_inner, radius, frame.sector_screen);
    let fill_rule_attr = if is_annular {
        " fill-rule=\"evenodd\""
    } else {
        ""
    };

    if frame.sector_screen.is_none() && r_inner <= 0.5 {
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
    if frame.sector_screen.is_none() && r_inner <= 0.5 {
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

    let r_ticks = resolve_polar_radial_ticks(&frame, ax, &al.y_ticks.major);
    let (step_deg, spoke_degs) = compute_polar_spokes(&frame, ax);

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
            for t in r_ticks.iter() {
                if let Some(pr) = frame.r_to_px(t.value)
                    && pr > r_inner + 0.5
                    && pr < radius - 0.5
                {
                    if let Some((sa, sb)) = frame.sector_screen {
                        let large_arc = usize::from((sb - sa) > PI);
                        let (x0, y0) = (cx + pr * sa.cos(), cy - pr * sa.sin());
                        let (x1, y1) = (cx + pr * sb.cos(), cy - pr * sb.sin());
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
                let rad = frame.screen_angle(deg.to_radians());
                let (ca, sa) = (rad.cos(), rad.sin());
                let (sx, sy) = (cx + r_inner * ca, cy - r_inner * sa);
                let (ex, ey) = (cx + radius * ca, cy - radius * sa);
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

    // 3. Polar-transformed series and patches inside clip path
    if !ax.series.is_empty() || !ax.patches.is_empty() {
        let _ = writeln!(out, "<g clip-path=\"url(#{polar_clip_id})\">");
        if !ax.series.is_empty() {
            let mut sink = SvgPolarSink {
                out,
                frame: &frame,
                ax,
                theme,
                hatches,
                active_hatch: None,
                band_paths: Vec::new(),
            };
            for &idx in series_order {
                try_lower_polar_series(spec, &ax.series[idx], &mut sink)?;
            }
        }
        if !ax.patches.is_empty() {
            crate::polar_patches::render_polar_patches_svg(
                out,
                &ax.patches,
                &frame,
                theme,
                ax.config.hatch,
                hatches,
            );
        }
        out.push_str("</g>\n");
    }

    // 4. Outer border spine (honoring show_r_border & x_color/y_color)
    let colors = PolarAccentColors::resolve(ax, theme);
    let chrome_ctx = crate::util::adaptive_chrome_ctx();
    let border_chrome_ok = !colors.has_accent
        && chrome_ctx.is_some_and(|ctx| crate::chrome::edge_ink_adaptive(&ctx, theme));
    let theta_label_chrome_ok = !colors.has_accent
        && chrome_ctx.is_some_and(|ctx| crate::chrome::label_ink_adaptive(&ctx, theme))
        && crate::chrome::tick_ink_adaptive(theme);
    let border_chrome_mark = crate::util::chrome_mark(out, border_chrome_ok);
    let edge_lw = theme.axes_linewidth;
    if polar.show_r_border && edge_lw > 0.0 && colors.edge.a > 0.0 {
        if frame.sector_screen.is_none() && r_inner <= 0.5 {
            let _ = write!(
                out,
                "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{radius:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\"",
                colors.edge.to_svg_rgb()
            );
        } else {
            let _ = write!(
                out,
                "<path d=\"{region_path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{edge_lw:.2}\" stroke-linejoin=\"round\"",
                colors.edge.to_svg_rgb()
            );
        }
        push_opacity_attr(out, "stroke-opacity", colors.edge.a);
        out.push_str("/>\n");
    }
    crate::util::chrome_tag_since(out, border_chrome_mark, crate::util::ChromeKind::Stroke);

    // 5. Radial tick labels
    for item in compute_polar_radial_labels(&frame, ax, theme, &r_ticks, step_deg, colors.r_tick) {
        emit_polar_text(out, &item);
    }

    // 6. Outer theta degree labels (adaptive embed chrome)
    let label_chrome_mark = crate::util::chrome_mark(out, theta_label_chrome_ok);
    for item in
        compute_polar_theta_labels(&frame, ax, theme, step_deg, &spoke_degs, colors.theta_tick)
    {
        emit_polar_text(out, &item);
    }
    crate::util::chrome_tag_since(out, label_chrome_mark, crate::util::ChromeKind::Text);

    // 7. Optional r_label (inside face) and outer theta_label
    let ob = al.outer_box;
    let (r_lbl, t_lbl) = compute_polar_axis_titles(
        &frame,
        ax,
        theme,
        [pb.x, pb.y, pb.width, pb.height],
        [ob.x, ob.y, ob.width, ob.height],
        &colors,
    );
    if let Some(item) = r_lbl {
        emit_polar_text(out, &item);
    }
    if let Some(item) = t_lbl {
        let theta_label_mark = crate::util::chrome_mark(out, theta_label_chrome_ok);
        emit_polar_text(out, &item);
        crate::util::chrome_tag_since(out, theta_label_mark, crate::util::ChromeKind::Text);
    }

    Ok(())
}

struct SvgPolarSink<'a> {
    out: &'a mut String,
    frame: &'a PolarFrame,
    ax: &'a AxesSpec,
    theme: &'a Theme,
    hatches: &'a mut HatchRegistry,
    active_hatch: Option<String>,
    band_paths: Vec<String>,
}

fn emit_svg_filled_path(
    out: &mut String,
    path_d: &str,
    evenodd: bool,
    style: PolarWedgeStyle,
    hatch_id: Option<&str>,
    round_join: bool,
) {
    let fill_alpha = (style.fill.a * style.alpha).clamp(0.0, 1.0);
    let rule = if evenodd {
        " fill-rule=\"evenodd\""
    } else {
        ""
    };
    let join = if round_join {
        " stroke-linejoin=\"round\""
    } else {
        ""
    };
    let write_edge = |out: &mut String| {
        if let Some(ec) = style.edgecolor
            && style.edgewidth > 0.0
        {
            let sa = (ec.a * style.alpha).clamp(0.0, 1.0);
            if !round_join || sa > 0.0 {
                let _ = write!(
                    out,
                    " stroke=\"{}\" stroke-width=\"{:.2}\"{join}",
                    ec.to_svg_rgb(),
                    style.edgewidth
                );
                push_opacity_attr(out, "stroke-opacity", sa);
            }
        } else if !round_join {
            out.push_str(" stroke=\"none\"");
        }
    };

    if let Some(pat_id) = hatch_id {
        if fill_alpha > 0.0 {
            let _ = write!(
                out,
                "<path d=\"{path_d}\"{rule} fill=\"{}\"",
                style.fill.to_svg_rgb()
            );
            push_opacity_attr(out, "fill-opacity", fill_alpha);
            out.push_str(" stroke=\"none\"/>\n");
        }
        let _ = write!(out, "<path d=\"{path_d}\"{rule} fill=\"url(#{pat_id})\"");
        write_edge(out);
        out.push_str("/>\n");
    } else {
        let _ = write!(out, "<path d=\"{path_d}\"{rule}");
        if fill_alpha > 0.0 {
            let _ = write!(out, " fill=\"{}\"", style.fill.to_svg_rgb());
            push_opacity_attr(out, "fill-opacity", fill_alpha);
        } else {
            out.push_str(" fill=\"none\"");
        }
        write_edge(out);
        out.push_str("/>\n");
    }
}

impl PolarSink for SvgPolarSink<'_> {
    const PROFILE: PolarProfile = POLAR_PROFILE_SVG;

    fn frame(&self) -> &PolarFrame {
        self.frame
    }

    fn axes(&self) -> &AxesSpec {
        self.ax
    }

    fn theme(&self) -> &Theme {
        self.theme
    }

    fn stroke_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], style: PolarLineStyle<'_>) {
        let eff_alpha = (style.color.a * style.alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            return;
        }
        let est: usize = runs.iter().map(Vec::len).sum::<usize>().saturating_mul(16);
        let mut path_d = String::with_capacity(est);
        for run in runs {
            if run.len() < 2 {
                continue;
            }
            if !path_d.is_empty() {
                path_d.push(' ');
            }
            push_svg_cmd_xy(&mut path_d, "M ", run[0].0, run[0].1);
            for &(px, py) in &run[1..] {
                push_svg_cmd_xy(&mut path_d, " L ", px, py);
            }
        }
        if !path_d.is_empty() {
            self.out.push_str("<path d=\"");
            self.out.push_str(&path_d);
            self.out.push_str("\" fill=\"none\" stroke=\"");
            push_svg_rgb(self.out, style.color);
            self.out.push_str("\" stroke-width=\"");
            push_fixed2(self.out, style.linewidth);
            self.out
                .push_str("\" stroke-linecap=\"round\" stroke-linejoin=\"round\"");
            push_opacity_attr(self.out, "stroke-opacity", eff_alpha);
            push_dash_attr(self.out, style.linestyle, style.linewidth);
            self.out.push_str("/>\n");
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
        let eff_alpha = (color.a * alpha).clamp(0.0, 1.0);
        push_polar_simple_line(self.out, a, b, color, width, eff_alpha);
    }

    fn stroke_arc(&mut self, arc: PolarArcStyle) {
        let eff_alpha = (arc.color.a * arc.alpha).clamp(0.0, 1.0);
        if eff_alpha <= 0.0 {
            return;
        }
        let (cx, cy, pr) = (self.frame.cx, self.frame.cy, arc.radius_px);
        if arc.is_full_circle {
            let _ = write!(
                self.out,
                "<circle cx=\"{cx:.2}\" cy=\"{cy:.2}\" r=\"{pr:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\"",
                arc.color.to_svg_rgb(),
                arc.width
            );
        } else {
            let large_arc = usize::from((arc.sb - arc.sa).abs() > PI);
            let (x0, y0) = (cx + pr * arc.sa.cos(), cy - pr * arc.sa.sin());
            let (x1, y1) = (cx + pr * arc.sb.cos(), cy - pr * arc.sb.sin());
            let cap = if arc.is_stem_baseline {
                ""
            } else {
                " stroke-linecap=\"round\""
            };
            let _ = write!(
                self.out,
                "<path d=\"M {x0:.2} {y0:.2} A {pr:.2} {pr:.2} 0 {large_arc} 0 {x1:.2} {y1:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{:.2}\"{cap}",
                arc.color.to_svg_rgb(),
                arc.width
            );
        }
        push_opacity_attr(self.out, "stroke-opacity", eff_alpha);
        self.out.push_str("/>\n");
    }

    fn markers(
        &mut self,
        marker: MarkerShape,
        pts: &[(f64, f64, f64, Color)],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        _is_scatter: bool,
    ) {
        for &(px, py, diam, col) in pts {
            push_marker(
                self.out,
                marker,
                (px, py),
                MarkerStyle {
                    size_pt: diam,
                    fill: col,
                    edgecolor,
                    edgewidth,
                    alpha,
                },
            );
        }
    }

    fn begin_hatch(
        &mut self,
        fill: Color,
        edgecolor: Option<Color>,
        alpha: f32,
        hatch: HatchPattern,
    ) {
        let fill_alpha = (fill.a * alpha).clamp(0.0, 1.0);
        let hatch_col = resolve_hatch_color(fill, fill_alpha, edgecolor, self.theme);
        self.active_hatch = self.hatches.register(hatch, hatch_col, alpha);
    }

    fn bar_wedge(&mut self, w: PolarWedge, style: PolarWedgeStyle) {
        let (cx, cy) = (self.frame.cx, self.frame.cy);
        let (r_in, r_out) = (w.r_in_px, w.r_out_px);
        let sweep = (w.sb - w.sa).abs();
        let full = sweep >= TAU - 1e-4;
        let path_d = if full {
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
            let large_arc = usize::from(sweep > PI);
            let (ox0, oy0) = (cx + r_out * w.sa.cos(), cy - r_out * w.sa.sin());
            let (ox1, oy1) = (cx + r_out * w.sb.cos(), cy - r_out * w.sb.sin());
            if r_in <= 0.05 {
                format!(
                    "M {cx:.2} {cy:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} Z"
                )
            } else {
                let (ix0, iy0) = (cx + r_in * w.sa.cos(), cy - r_in * w.sa.sin());
                let (ix1, iy1) = (cx + r_in * w.sb.cos(), cy - r_in * w.sb.sin());
                format!(
                    "M {ix0:.2} {iy0:.2} L {ox0:.2} {oy0:.2} A {r_out:.2} {r_out:.2} 0 {large_arc} 0 {ox1:.2} {oy1:.2} L {ix1:.2} {iy1:.2} A {r_in:.2} {r_in:.2} 0 {large_arc} 1 {ix0:.2} {iy0:.2} Z"
                )
            }
        };
        emit_svg_filled_path(
            self.out,
            &path_d,
            full && r_in > 0.05,
            style,
            self.active_hatch.as_deref(),
            true,
        );
    }

    fn fill_between_band(
        &mut self,
        top: &[(f64, f64)],
        bot: &[(f64, f64)],
        style: PolarWedgeStyle,
    ) {
        let mut path_d = String::with_capacity((top.len() + bot.len()) * 16);
        push_svg_cmd_xy(&mut path_d, "M ", top[0].0, top[0].1);
        for &(px, py) in &top[1..] {
            push_svg_cmd_xy(&mut path_d, " L ", px, py);
        }
        for &(px, py) in bot.iter().rev() {
            push_svg_cmd_xy(&mut path_d, " L ", px, py);
        }
        path_d.push_str(" Z");
        emit_svg_filled_path(
            self.out,
            &path_d,
            false,
            style,
            self.active_hatch.as_deref(),
            false,
        );
    }

    fn begin_contour_bands(&mut self, bands: &[(f64, f64, Color)], _alpha: f32) {
        self.band_paths = vec![String::new(); bands.len()];
    }

    fn push_contour_band_poly(&mut self, band_idx: usize, pts: &[(f64, f64)]) {
        let path = &mut self.band_paths[band_idx];
        if !path.is_empty() {
            path.push(' ');
        }
        push_svg_cmd_xy(path, "M ", pts[0].0, pts[0].1);
        for &(mx, my) in &pts[1..] {
            push_svg_cmd_xy(path, " L ", mx, my);
        }
        path.push_str(" Z");
    }

    fn finish_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32) {
        let paths = std::mem::take(&mut self.band_paths);
        for (&(_, _, col), path_d) in bands.iter().zip(paths) {
            if path_d.is_empty() {
                continue;
            }
            let fill_alpha = (col.a * alpha).clamp(0.0, 1.0);
            if fill_alpha <= 0.0 {
                continue;
            }
            let _ = write!(
                self.out,
                "<path d=\"{path_d}\" fill=\"{}\" stroke=\"none\" shape-rendering=\"crispEdges\"",
                col.to_svg_rgb()
            );
            push_opacity_attr(self.out, "fill-opacity", fill_alpha);
            self.out.push_str("/>\n");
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
        let stroke_alpha = (color.a * alpha).clamp(0.0, 1.0);
        if stroke_alpha <= 0.0 {
            return;
        }
        let mut path_d = String::new();
        for run in runs {
            if run.len() < 2 {
                continue;
            }
            if !path_d.is_empty() {
                path_d.push(' ');
            }
            let _ = write!(path_d, "M {:.2} {:.2}", run[0].0, run[0].1);
            for &(mx, my) in &run[1..] {
                let _ = write!(path_d, " L {mx:.2} {my:.2}");
            }
        }
        if !path_d.is_empty() {
            let _ = write!(
                self.out,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{linewidth:.2}\" stroke-linecap=\"round\" stroke-linejoin=\"round\"",
                color.to_svg_rgb()
            );
            if neg_dashed {
                self.out.push_str(" stroke-dasharray=\"4.5,3\"");
            }
            push_opacity_attr(self.out, "stroke-opacity", stroke_alpha);
            self.out.push_str("/>\n");
        }
    }

    fn quiver_arrow(&mut self, arrow: PolarQuiverArrow) {
        let eff_alpha = (arrow.color.a * arrow.alpha).clamp(0.0, 1.0);
        let ((px, py), (tx, ty)) = (arrow.tail, arrow.tip);
        let (dx, dy) = (tx - px, ty - py);
        let len = dx.hypot(dy);
        if len < 1e-3 || !len.is_finite() {
            return;
        }
        let (ux, uy) = (dx / len, dy / len);
        let (perp_x, perp_y) = (-uy, ux);
        let hl = arrow.head_length.max(1.5).min(len * 0.65);
        let hw = 0.5 * arrow.head_width.max(1.0);
        let (shaft_x, shaft_y) = (tx - ux * hl, ty - uy * hl);

        push_polar_simple_line(
            self.out,
            (px, py),
            (shaft_x, shaft_y),
            arrow.color,
            arrow.linewidth,
            eff_alpha,
        );

        let (bx1, by1) = (shaft_x + perp_x * hw, shaft_y + perp_y * hw);
        let (bx2, by2) = (shaft_x - perp_x * hw, shaft_y - perp_y * hw);
        let _ = write!(
            self.out,
            "<polygon points=\"{tx:.2},{ty:.2} {bx1:.2},{by1:.2} {bx2:.2},{by2:.2}\" fill=\"{}\"",
            arrow.color.to_svg_rgb()
        );
        push_opacity_attr(self.out, "fill-opacity", eff_alpha);
        self.out.push_str("/>\n");
    }
}
