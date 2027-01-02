//! Major and minor Cartesian grid rendering for SVG axes.

use crate::util::{DataMapper2D, push_custom_dash_attr, push_dash_attr, push_opacity_attr};
use plotato_core::{AxesProjection, AxesSpec};
use plotato_layout::AxesLayout;
use plotato_style::fmt_fast::{push_fixed2, push_svg_rgb};
use plotato_style::{Color, LineStyle, Theme};
use std::fmt::Write as _;

pub(super) struct CartesianGrid {
    show_grid_x: bool,
    show_grid_y: bool,
    show_minor_grid_x: bool,
    show_minor_grid_y: bool,
    grid_ls_x: LineStyle,
    grid_dash_x: Option<Vec<f64>>,
    grid_dash_off_x: Option<f64>,
    grid_lw_x: f64,
    grid_alpha_x_val: f32,
    grid_color_x: Color,
    grid_ls_y: LineStyle,
    grid_dash_y: Option<Vec<f64>>,
    grid_dash_off_y: Option<f64>,
    grid_lw_y: f64,
    grid_alpha_y_val: f32,
    grid_color_y: Color,
    draw_any_x_grid: bool,
    draw_any_y_grid: bool,
}

impl CartesianGrid {
    pub(super) fn new(ax: &AxesSpec, al: &AxesLayout, theme: &Theme) -> Self {
        let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
        let show_grid_x =
            ax.config.axis_on && !is_wcs && ax.config.grid_x.unwrap_or(theme.axes_grid);
        let show_grid_y =
            ax.config.axis_on && !is_wcs && ax.config.grid_y.unwrap_or(theme.axes_grid);
        let show_minor_grid_x = ax.config.axis_on && !is_wcs && al.grid_minor_x;
        let show_minor_grid_y = ax.config.axis_on && !is_wcs && al.grid_minor_y;
        let eff_grid_ls_base = al
            .grid_linestyle
            .or(ax.config.grid_linestyle)
            .unwrap_or(theme.grid_linestyle);
        let eff_grid_lw_base = al
            .grid_linewidth
            .or(ax.config.grid_linewidth)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.grid_linewidth);
        let eff_grid_alpha_base = al
            .grid_alpha
            .or(ax.config.grid_alpha)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(theme.grid_alpha);
        let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

        let grid_ls_x = al
            .grid_linestyle_x
            .or(ax.config.grid_linestyle_x)
            .unwrap_or(eff_grid_ls_base);
        let grid_lw_x = al
            .grid_linewidth_x
            .or(ax.config.grid_linewidth_x)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(eff_grid_lw_base);
        let grid_alpha_x_val = al
            .grid_alpha_x
            .or(ax.config.grid_alpha_x)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(eff_grid_alpha_base);
        let grid_color_x = al
            .grid_color_x
            .or(ax.config.grid_color_x)
            .unwrap_or(eff_grid_color_base);

        let grid_ls_y = al
            .grid_linestyle_y
            .or(ax.config.grid_linestyle_y)
            .unwrap_or(eff_grid_ls_base);
        let grid_lw_y = al
            .grid_linewidth_y
            .or(ax.config.grid_linewidth_y)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(eff_grid_lw_base);
        let grid_alpha_y_val = al
            .grid_alpha_y
            .or(ax.config.grid_alpha_y)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(eff_grid_alpha_base);
        let grid_color_y = al
            .grid_color_y
            .or(ax.config.grid_color_y)
            .unwrap_or(eff_grid_color_base);

        let grid_dash_x = ax
            .config
            .grid_dash_pattern_x
            .clone()
            .or_else(|| ax.config.grid_dash_pattern.clone());
        let grid_dash_off_x = ax.config.grid_dash_offset_x.or(ax.config.grid_dash_offset);
        let grid_dash_y = ax
            .config
            .grid_dash_pattern_y
            .clone()
            .or_else(|| ax.config.grid_dash_pattern.clone());
        let grid_dash_off_y = ax.config.grid_dash_offset_y.or(ax.config.grid_dash_offset);

        let draw_any_x_grid = (show_grid_x || show_minor_grid_x)
            && (grid_ls_x != LineStyle::None || grid_dash_x.is_some())
            && grid_alpha_x_val > 0.0
            && grid_lw_x > 0.0;
        let draw_any_y_grid = (show_grid_y || show_minor_grid_y)
            && (grid_ls_y != LineStyle::None || grid_dash_y.is_some())
            && grid_alpha_y_val > 0.0
            && grid_lw_y > 0.0;

        Self {
            show_grid_x,
            show_grid_y,
            show_minor_grid_x,
            show_minor_grid_y,
            grid_ls_x,
            grid_dash_x,
            grid_dash_off_x,
            grid_lw_x,
            grid_alpha_x_val,
            grid_color_x,
            grid_ls_y,
            grid_dash_y,
            grid_dash_off_y,
            grid_lw_y,
            grid_alpha_y_val,
            grid_color_y,
            draw_any_x_grid,
            draw_any_y_grid,
        }
    }

    pub(super) fn has_any(&self) -> bool {
        self.draw_any_x_grid || self.draw_any_y_grid
    }

    pub(super) fn emit(
        &self,
        out: &mut String,
        al: &AxesLayout,
        mapper: &DataMapper2D<'_>,
        clip_id: &str,
        wrap_clip: bool,
    ) {
        if !(self.draw_any_x_grid || self.draw_any_y_grid) {
            return;
        }
        let pb = al.plot_box;
        let grid_alpha_x = (self.grid_color_x.a * self.grid_alpha_x_val).clamp(0.0, 1.0);
        let minor_alpha_x = (grid_alpha_x * 0.45).clamp(0.0, 1.0);
        let minor_lw_x = (self.grid_lw_x * 0.75).max(0.25);

        let grid_alpha_y = (self.grid_color_y.a * self.grid_alpha_y_val).clamp(0.0, 1.0);
        let minor_alpha_y = (grid_alpha_y * 0.45).clamp(0.0, 1.0);
        let minor_lw_y = (self.grid_lw_y * 0.75).max(0.25);

        if wrap_clip {
            let _ = writeln!(out, "<g clip-path=\"url(#{clip_id})\">");
        }
        if self.draw_any_x_grid && self.show_minor_grid_x && minor_alpha_x > 0.0 {
            for &mv in &al.x_ticks.minor {
                let px = mapper.map_x(mv);
                if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                    out.push_str("<line x1=\"");
                    push_fixed2(out, px);
                    out.push_str("\" y1=\"");
                    push_fixed2(out, pb.y);
                    out.push_str("\" x2=\"");
                    push_fixed2(out, px);
                    out.push_str("\" y2=\"");
                    push_fixed2(out, pb.bottom());
                    out.push_str("\" stroke=\"");
                    push_svg_rgb(out, self.grid_color_x);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, minor_lw_x);
                    out.push('"');
                    push_opacity_attr(out, "stroke-opacity", minor_alpha_x);
                    if self.grid_dash_x.is_some() || self.grid_dash_off_x.is_some() {
                        push_custom_dash_attr(
                            out,
                            self.grid_ls_x,
                            minor_lw_x,
                            self.grid_dash_x.as_deref(),
                            self.grid_dash_off_x,
                        );
                    } else {
                        push_dash_attr(out, self.grid_ls_x, minor_lw_x);
                    }
                    out.push_str("/>\n");
                }
            }
        }
        if self.draw_any_y_grid && self.show_minor_grid_y && minor_alpha_y > 0.0 {
            for &mv in &al.y_ticks.minor {
                let py = mapper.map_y(mv);
                if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                    out.push_str("<line x1=\"");
                    push_fixed2(out, pb.x);
                    out.push_str("\" y1=\"");
                    push_fixed2(out, py);
                    out.push_str("\" x2=\"");
                    push_fixed2(out, pb.right());
                    out.push_str("\" y2=\"");
                    push_fixed2(out, py);
                    out.push_str("\" stroke=\"");
                    push_svg_rgb(out, self.grid_color_y);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, minor_lw_y);
                    out.push('"');
                    push_opacity_attr(out, "stroke-opacity", minor_alpha_y);
                    if self.grid_dash_y.is_some() || self.grid_dash_off_y.is_some() {
                        push_custom_dash_attr(
                            out,
                            self.grid_ls_y,
                            minor_lw_y,
                            self.grid_dash_y.as_deref(),
                            self.grid_dash_off_y,
                        );
                    } else {
                        push_dash_attr(out, self.grid_ls_y, minor_lw_y);
                    }
                    out.push_str("/>\n");
                }
            }
        }
        if self.draw_any_x_grid && self.show_grid_x {
            for t in &al.x_ticks.major {
                let px = mapper.map_x(t.value);
                if px.is_finite() && px >= pb.x - 0.5 && px <= pb.right() + 0.5 {
                    out.push_str("<line x1=\"");
                    push_fixed2(out, px);
                    out.push_str("\" y1=\"");
                    push_fixed2(out, pb.y);
                    out.push_str("\" x2=\"");
                    push_fixed2(out, px);
                    out.push_str("\" y2=\"");
                    push_fixed2(out, pb.bottom());
                    out.push_str("\" stroke=\"");
                    push_svg_rgb(out, self.grid_color_x);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, self.grid_lw_x);
                    out.push('"');
                    push_opacity_attr(out, "stroke-opacity", grid_alpha_x);
                    if self.grid_dash_x.is_some() || self.grid_dash_off_x.is_some() {
                        push_custom_dash_attr(
                            out,
                            self.grid_ls_x,
                            self.grid_lw_x,
                            self.grid_dash_x.as_deref(),
                            self.grid_dash_off_x,
                        );
                    } else {
                        push_dash_attr(out, self.grid_ls_x, self.grid_lw_x);
                    }
                    out.push_str("/>\n");
                }
            }
        }
        if self.draw_any_y_grid && self.show_grid_y {
            for t in &al.y_ticks.major {
                let py = mapper.map_y(t.value);
                if py.is_finite() && py >= pb.y - 0.5 && py <= pb.bottom() + 0.5 {
                    out.push_str("<line x1=\"");
                    push_fixed2(out, pb.x);
                    out.push_str("\" y1=\"");
                    push_fixed2(out, py);
                    out.push_str("\" x2=\"");
                    push_fixed2(out, pb.right());
                    out.push_str("\" y2=\"");
                    push_fixed2(out, py);
                    out.push_str("\" stroke=\"");
                    push_svg_rgb(out, self.grid_color_y);
                    out.push_str("\" stroke-width=\"");
                    push_fixed2(out, self.grid_lw_y);
                    out.push('"');
                    push_opacity_attr(out, "stroke-opacity", grid_alpha_y);
                    if self.grid_dash_y.is_some() || self.grid_dash_off_y.is_some() {
                        push_custom_dash_attr(
                            out,
                            self.grid_ls_y,
                            self.grid_lw_y,
                            self.grid_dash_y.as_deref(),
                            self.grid_dash_off_y,
                        );
                    } else {
                        push_dash_attr(out, self.grid_ls_y, self.grid_lw_y);
                    }
                    out.push_str("/>\n");
                }
            }
        }
        if wrap_clip {
            out.push_str("</g>\n");
        }
    }
}
