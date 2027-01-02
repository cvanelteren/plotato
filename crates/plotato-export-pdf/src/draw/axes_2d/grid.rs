//! 2D axes grid resolution and drawing.

use super::super::prelude::*;
use super::super::primitives::{push_line_to_builder, stroke_builder_with_offset};
use super::DataMapper2D;

pub(super) struct GridStyle {
    grid_x: bool,
    grid_y: bool,
    grid_minor_x: bool,
    grid_minor_y: bool,
    grid_ls_x: LineStyle,
    grid_dash_x: Option<Vec<f64>>,
    grid_dash_off_x: Option<f64>,
    grid_lw_x: f64,
    grid_alpha_x: f32,
    grid_color_x: Color,
    grid_ls_y: LineStyle,
    grid_dash_y: Option<Vec<f64>>,
    grid_dash_off_y: Option<f64>,
    grid_lw_y: f64,
    grid_alpha_y: f32,
    grid_color_y: Color,
}

impl GridStyle {
    pub(super) fn resolve(
        ax: &AxesSpec,
        ax_layout: &AxesLayout,
        theme: &Theme,
        pie_only: bool,
        is_wcs: bool,
    ) -> Self {
        let default_grid = if pie_only || is_wcs {
            false
        } else {
            theme.axes_grid
        };
        let grid_x = ax.config.axis_on && !is_wcs && ax.config.grid_x.unwrap_or(default_grid);
        let grid_y = ax.config.axis_on && !is_wcs && ax.config.grid_y.unwrap_or(default_grid);
        let grid_minor_x = ax.config.axis_on && !is_wcs && !pie_only && ax_layout.grid_minor_x;
        let grid_minor_y = ax.config.axis_on && !is_wcs && !pie_only && ax_layout.grid_minor_y;
        let eff_grid_ls_base = ax_layout
            .grid_linestyle
            .or(ax.config.grid_linestyle)
            .unwrap_or(theme.grid_linestyle);
        let eff_grid_lw_base = ax_layout
            .grid_linewidth
            .or(ax.config.grid_linewidth)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.grid_linewidth);
        let eff_grid_alpha_base = ax_layout
            .grid_alpha
            .or(ax.config.grid_alpha)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(theme.grid_alpha);
        let eff_grid_color_base = ax.config.grid_color.unwrap_or(theme.grid_color);

        let grid_ls_x = ax_layout
            .grid_linestyle_x
            .or(ax.config.grid_linestyle_x)
            .unwrap_or(eff_grid_ls_base);
        let grid_lw_x = ax_layout
            .grid_linewidth_x
            .or(ax.config.grid_linewidth_x)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(eff_grid_lw_base);
        let grid_alpha_x = ax_layout
            .grid_alpha_x
            .or(ax.config.grid_alpha_x)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(eff_grid_alpha_base);
        let grid_color_x = ax_layout
            .grid_color_x
            .or(ax.config.grid_color_x)
            .unwrap_or(eff_grid_color_base);

        let grid_ls_y = ax_layout
            .grid_linestyle_y
            .or(ax.config.grid_linestyle_y)
            .unwrap_or(eff_grid_ls_base);
        let grid_lw_y = ax_layout
            .grid_linewidth_y
            .or(ax.config.grid_linewidth_y)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(eff_grid_lw_base);
        let grid_alpha_y = ax_layout
            .grid_alpha_y
            .or(ax.config.grid_alpha_y)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(eff_grid_alpha_base);
        let grid_color_y = ax_layout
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

        Self {
            grid_x,
            grid_y,
            grid_minor_x,
            grid_minor_y,
            grid_ls_x,
            grid_dash_x,
            grid_dash_off_x,
            grid_lw_x,
            grid_alpha_x,
            grid_color_x,
            grid_ls_y,
            grid_dash_y,
            grid_dash_off_y,
            grid_lw_y,
            grid_alpha_y,
            grid_color_y,
        }
    }

    pub(super) fn any_enabled(&self) -> bool {
        self.grid_x || self.grid_y || self.grid_minor_x || self.grid_minor_y
    }

    pub(super) fn draw(
        &self,
        surface: &mut Surface<'_>,
        ax_layout: &AxesLayout,
        mapper: &DataMapper2D<'_>,
    ) {
        let pb = ax_layout.plot_box;
        if self.grid_minor_x
            && (self.grid_ls_x != LineStyle::None || self.grid_dash_x.is_some())
            && self.grid_lw_x > 0.0
        {
            let gm_color = self
                .grid_color_x
                .with_alpha(self.grid_color_x.a * self.grid_alpha_x * 0.5);
            let gm_lw = (self.grid_lw_x * 0.65).max(0.25);
            let (gm_dash, _) = plotato_core::render_math::resolve_dashes_pt(
                self.grid_ls_x,
                gm_lw,
                self.grid_dash_x.as_deref(),
            );
            let gm_off = self
                .grid_dash_off_x
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let mut p = PathBuilder::new();
            for &v in &ax_layout.x_ticks.minor {
                if let Some(cx) = mapper.map_x(v)
                    && cx >= pb.x - 0.5
                    && cx <= pb.right() + 0.5
                {
                    push_line_to_builder(&mut p, [cx, pb.y], [cx, pb.bottom()]);
                }
            }
            stroke_builder_with_offset(
                surface,
                p,
                gm_color,
                gm_lw,
                (&gm_dash, gm_off),
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
        if self.grid_minor_y
            && (self.grid_ls_y != LineStyle::None || self.grid_dash_y.is_some())
            && self.grid_lw_y > 0.0
        {
            let gm_color = self
                .grid_color_y
                .with_alpha(self.grid_color_y.a * self.grid_alpha_y * 0.5);
            let gm_lw = (self.grid_lw_y * 0.65).max(0.25);
            let (gm_dash, _) = plotato_core::render_math::resolve_dashes_pt(
                self.grid_ls_y,
                gm_lw,
                self.grid_dash_y.as_deref(),
            );
            let gm_off = self
                .grid_dash_off_y
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let mut p = PathBuilder::new();
            for &v in &ax_layout.y_ticks.minor {
                if let Some(cy) = mapper.map_y(v)
                    && cy >= pb.y - 0.5
                    && cy <= pb.bottom() + 0.5
                {
                    push_line_to_builder(&mut p, [pb.x, cy], [pb.right(), cy]);
                }
            }
            stroke_builder_with_offset(
                surface,
                p,
                gm_color,
                gm_lw,
                (&gm_dash, gm_off),
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
        if self.grid_x
            && (self.grid_ls_x != LineStyle::None || self.grid_dash_x.is_some())
            && self.grid_lw_x > 0.0
        {
            let gcolor = self
                .grid_color_x
                .with_alpha(self.grid_color_x.a * self.grid_alpha_x);
            let (gdash, _) = plotato_core::render_math::resolve_dashes_pt(
                self.grid_ls_x,
                self.grid_lw_x,
                self.grid_dash_x.as_deref(),
            );
            let goff = self
                .grid_dash_off_x
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let mut p = PathBuilder::new();
            for t in &ax_layout.x_ticks.major {
                if let Some(cx) = mapper.map_x(t.value)
                    && cx >= pb.x - 0.5
                    && cx <= pb.right() + 0.5
                {
                    push_line_to_builder(&mut p, [cx, pb.y], [cx, pb.bottom()]);
                }
            }
            stroke_builder_with_offset(
                surface,
                p,
                gcolor,
                self.grid_lw_x,
                (&gdash, goff),
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
        if self.grid_y
            && (self.grid_ls_y != LineStyle::None || self.grid_dash_y.is_some())
            && self.grid_lw_y > 0.0
        {
            let gcolor = self
                .grid_color_y
                .with_alpha(self.grid_color_y.a * self.grid_alpha_y);
            let (gdash, _) = plotato_core::render_math::resolve_dashes_pt(
                self.grid_ls_y,
                self.grid_lw_y,
                self.grid_dash_y.as_deref(),
            );
            let goff = self
                .grid_dash_off_y
                .filter(|v| v.is_finite())
                .unwrap_or(0.0);
            let mut p = PathBuilder::new();
            for t in &ax_layout.y_ticks.major {
                if let Some(cy) = mapper.map_y(t.value)
                    && cy >= pb.y - 0.5
                    && cy <= pb.bottom() + 0.5
                {
                    push_line_to_builder(&mut p, [pb.x, cy], [pb.right(), cy]);
                }
            }
            stroke_builder_with_offset(
                surface,
                p,
                gcolor,
                self.grid_lw_y,
                (&gdash, goff),
                LineCap::Butt,
                LineJoin::Miter,
            );
        }
    }
}
