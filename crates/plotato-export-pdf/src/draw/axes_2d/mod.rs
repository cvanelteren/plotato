//! 2D axes coordinate mapping, frame/tick/grid rendering, secondary axes, and text overlays.

mod grid;
mod secondary;
mod spines;
mod text;
mod ticks;
mod twins;

pub(super) use plotato_core::render_math::series_zorder;
pub(super) use text::{
    draw_axes_texts, draw_styled_positioned_text, render_annotations_2d_filtered,
    rounded_rect_points,
};

use super::patches::{
    render_interleaved_series_and_patches_2d, render_interleaved_series_and_patches_2d_with_grid,
    render_wcs_overlays,
};
use super::prelude::*;
use super::primitives::{fill_rect, with_rect_clip};
use grid::GridStyle;
use secondary::render_secondary_axes;
use ticks::render_frame_and_ticks;
use twins::{extra_twin_mapper, twin_x_mapper, twin_y_mapper};

// ---------------------------------------------------------------------------
// 2D Coordinate Mapping & Context
// ---------------------------------------------------------------------------

pub(super) struct DataMapper2D<'a> {
    pub(super) plot_box: Rect,
    pub(super) figure_size_pt: (f64, f64),
    pub(super) x_bounds: (f64, f64),
    pub(super) y_bounds: (f64, f64),
    pub(super) xscale: &'a ScaleKind,
    pub(super) yscale: &'a ScaleKind,
    pub(super) invert_x: bool,
    pub(super) invert_y: bool,
}

impl<'a> DataMapper2D<'a> {
    pub(super) fn from_axes(ax: &'a AxesSpec, layout: &AxesLayout) -> Self {
        Self {
            plot_box: layout.plot_box,
            figure_size_pt: layout.figure_size_pt,
            x_bounds: layout.x_bounds,
            y_bounds: layout.y_bounds,
            xscale: &ax.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: ax.config.invert_y,
        }
    }

    #[inline]
    pub(super) fn map_x(&self, x: f64) -> Option<f64> {
        let t = scale_normalize(x, self.x_bounds.0, self.x_bounds.1, self.xscale);
        if !t.is_finite() {
            return None;
        }
        let tx = if self.invert_x { 1.0 - t } else { t };
        Some(self.plot_box.x + tx * self.plot_box.width)
    }

    #[inline]
    pub(super) fn map_y(&self, y: f64) -> Option<f64> {
        let t = scale_normalize(y, self.y_bounds.0, self.y_bounds.1, self.yscale);
        if !t.is_finite() {
            return None;
        }
        let ty = if self.invert_y { 1.0 - t } else { t };
        Some(self.plot_box.y + (1.0 - ty) * self.plot_box.height)
    }

    #[inline]
    pub(super) fn map_point(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        Some([self.map_x(x)?, self.map_y(y)?])
    }

    /// Precomputed affine transform for linear Cartesian axes (`O(1)` 2-FMA point mapping).
    #[inline]
    pub(super) fn try_linear(&self) -> Option<LinearMap2D> {
        if !matches!(self.xscale, ScaleKind::Linear) || !matches!(self.yscale, ScaleKind::Linear) {
            return None;
        }
        let x_span = self.x_bounds.1 - self.x_bounds.0;
        let y_span = self.y_bounds.1 - self.y_bounds.0;
        if !x_span.is_finite()
            || !y_span.is_finite()
            || x_span.abs() < 1e-30
            || y_span.abs() < 1e-30
        {
            return None;
        }
        let (x_origin, x_mul) = if self.invert_x {
            (
                self.plot_box.x + self.plot_box.width,
                -self.plot_box.width / x_span,
            )
        } else {
            (self.plot_box.x, self.plot_box.width / x_span)
        };
        let (y_origin, y_mul) = if self.invert_y {
            (self.plot_box.y, self.plot_box.height / y_span)
        } else {
            (
                self.plot_box.y + self.plot_box.height,
                -self.plot_box.height / y_span,
            )
        };
        Some(LinearMap2D {
            x_lo: self.x_bounds.0,
            x_origin,
            x_mul,
            y_lo: self.y_bounds.0,
            y_origin,
            y_mul,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) struct LinearMap2D {
    x_lo: f64,
    x_origin: f64,
    x_mul: f64,
    y_lo: f64,
    y_origin: f64,
    y_mul: f64,
}

impl LinearMap2D {
    #[inline(always)]
    pub(super) fn map_point(&self, x: f64, y: f64) -> Option<[f64; 2]> {
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        let px = self.x_origin + (x - self.x_lo) * self.x_mul;
        let py = self.y_origin + (y - self.y_lo) * self.y_mul;
        if px.is_finite() && py.is_finite() {
            Some([px, py])
        } else {
            None
        }
    }
}

pub(super) struct Axes2dCtx<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) ax: &'a AxesSpec,
    pub(super) ax_layout: &'a AxesLayout,
    pub(super) mapper: DataMapper2D<'a>,
    pub(super) theme: &'a Theme,
    pub(super) fonts: &'a FontPack,
}

pub(super) fn render_axes_2d(
    surface: &mut Surface<'_>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    ax_layout: &AxesLayout,
    theme: &Theme,
    fonts: &FontPack,
) -> Result<(), PdfError> {
    let pb = ax_layout.plot_box;
    let ctx = Axes2dCtx {
        spec,
        ax,
        ax_layout,
        mapper: DataMapper2D::from_axes(ax, ax_layout),
        theme,
        fonts,
    };
    let pie_only = ax.is_pie_only();

    // 1. Axes facecolor
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if ax.config.axis_on && ax.config.frame_on {
        fill_rect(surface, pb, bg);
    }

    // 2. Grid lines (inside plot_box, ordered by `axisbelow`; skipped when `!axis_on` or WCS)
    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
    let grid = GridStyle::resolve(ax, ax_layout, theme, pie_only, is_wcs);
    let draw_pdf_grid = |surface: &mut Surface<'_>| {
        grid.draw(surface, ax_layout, &ctx.mapper);
    };

    if ax.config.axisbelow == plotato_core::AxisBelow::Below {
        draw_pdf_grid(surface);
    }

    // 3. Series, patches, annotations & twin series (per-artist clip_on handled inside)
    let need_mid_grid = ax.config.axisbelow == plotato_core::AxisBelow::Line && grid.any_enabled();
    if need_mid_grid {
        render_interleaved_series_and_patches_2d_with_grid(
            surface,
            spec,
            ax,
            &ctx.mapper,
            theme,
            fonts,
            Some(&draw_pdf_grid),
        )?;
    } else {
        render_interleaved_series_and_patches_2d(surface, spec, ax, &ctx.mapper, theme, fonts)?;
    }
    if !ax.annotations.is_empty() || matches!(ax.projection, AxesProjection::Wcs(_)) {
        with_rect_clip(surface, pb, |surface| {
            render_annotations_2d_filtered(
                surface,
                &ax.annotations,
                &ctx.mapper,
                pb,
                theme,
                fonts,
                true,
            );
            if let AxesProjection::Wcs(wcs) = &ax.projection {
                render_wcs_overlays(surface, ax, ax_layout, wcs, &ctx.mapper, theme, fonts);
            }
            Ok(())
        })?;
    }
    render_clipped_twins(surface, &ctx)?;

    if ax.config.axisbelow == plotato_core::AxisBelow::Above {
        draw_pdf_grid(surface);
    }

    // 4. Spines, ticks & tick labels
    if !pie_only || ax.config.spines.is_some() {
        render_frame_and_ticks(surface, &ctx);
    }

    // 4b. Secondary axes (outward ticks, tick labels, and positioned label)
    if !ax_layout.secondary_axes.is_empty() {
        render_secondary_axes(surface, ax_layout, &ctx.mapper, theme, fonts);
    }

    // 4c. Unclipped annotations
    render_unclipped_annotations(surface, &ctx);

    // 5. Labels & titles
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

fn render_clipped_twins(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>) -> Result<(), PdfError> {
    let pb = ctx.ax_layout.plot_box;

    // Twin X (right Y-axis) series & patches
    if let (Some(tx), Some(tx_layout)) = (ctx.ax.twin_x.as_deref(), ctx.ax_layout.twin_x.as_deref())
    {
        let twin_mapper = twin_x_mapper(ctx.ax, ctx.ax_layout, tx, tx_layout);
        render_interleaved_series_and_patches_2d(
            surface,
            ctx.spec,
            tx,
            &twin_mapper,
            ctx.theme,
            ctx.fonts,
        )?;
        if !tx.annotations.is_empty() {
            with_rect_clip(surface, pb, |surface| {
                render_annotations_2d_filtered(
                    surface,
                    &tx.annotations,
                    &twin_mapper,
                    pb,
                    ctx.theme,
                    ctx.fonts,
                    true,
                );
                Ok(())
            })?;
        }
    }

    // Twin Y (top X-axis) series & patches
    if let (Some(ty), Some(ty_layout)) = (ctx.ax.twin_y.as_deref(), ctx.ax_layout.twin_y.as_deref())
    {
        let twin_mapper = twin_y_mapper(ctx.ax, ctx.ax_layout, ty, ty_layout);
        render_interleaved_series_and_patches_2d(
            surface,
            ctx.spec,
            ty,
            &twin_mapper,
            ctx.theme,
            ctx.fonts,
        )?;
        if !ty.annotations.is_empty() {
            with_rect_clip(surface, pb, |surface| {
                render_annotations_2d_filtered(
                    surface,
                    &ty.annotations,
                    &twin_mapper,
                    pb,
                    ctx.theme,
                    ctx.fonts,
                    true,
                );
                Ok(())
            })?;
        }
    }

    // Extra twins series & patches
    for (twin, tl) in ctx
        .ax
        .extra_twins
        .iter()
        .zip(ctx.ax_layout.extra_twins.iter())
    {
        let twin_mapper = extra_twin_mapper(ctx.ax, ctx.ax_layout, twin, tl);
        render_interleaved_series_and_patches_2d(
            surface,
            ctx.spec,
            twin,
            &twin_mapper,
            ctx.theme,
            ctx.fonts,
        )?;
        if !twin.annotations.is_empty() {
            with_rect_clip(surface, pb, |surface| {
                render_annotations_2d_filtered(
                    surface,
                    &twin.annotations,
                    &twin_mapper,
                    pb,
                    ctx.theme,
                    ctx.fonts,
                    true,
                );
                Ok(())
            })?;
        }
    }

    Ok(())
}

fn render_unclipped_annotations(surface: &mut Surface<'_>, ctx: &Axes2dCtx<'_>) {
    let pb = ctx.ax_layout.plot_box;
    render_annotations_2d_filtered(
        surface,
        &ctx.ax.annotations,
        &ctx.mapper,
        pb,
        ctx.theme,
        ctx.fonts,
        false,
    );
    if let (Some(tx), Some(tx_layout)) = (ctx.ax.twin_x.as_deref(), ctx.ax_layout.twin_x.as_deref())
    {
        let twin_mapper = twin_x_mapper(ctx.ax, ctx.ax_layout, tx, tx_layout);
        render_annotations_2d_filtered(
            surface,
            &tx.annotations,
            &twin_mapper,
            pb,
            ctx.theme,
            ctx.fonts,
            false,
        );
    }
    if let (Some(ty), Some(ty_layout)) = (ctx.ax.twin_y.as_deref(), ctx.ax_layout.twin_y.as_deref())
    {
        let twin_mapper = twin_y_mapper(ctx.ax, ctx.ax_layout, ty, ty_layout);
        render_annotations_2d_filtered(
            surface,
            &ty.annotations,
            &twin_mapper,
            pb,
            ctx.theme,
            ctx.fonts,
            false,
        );
    }
    for (twin, tl) in ctx
        .ax
        .extra_twins
        .iter()
        .zip(ctx.ax_layout.extra_twins.iter())
    {
        let twin_mapper = extra_twin_mapper(ctx.ax, ctx.ax_layout, twin, tl);
        render_annotations_2d_filtered(
            surface,
            &twin.annotations,
            &twin_mapper,
            pb,
            ctx.theme,
            ctx.fonts,
            false,
        );
    }
}
