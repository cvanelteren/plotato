//! 2D axes coordinate mapping, frame/tick/grid rendering, secondary axes, and text overlays.

use super::patches::*;
use super::prelude::*;
use super::primitives::*;

// ---------------------------------------------------------------------------
// 2D Coordinate Mapping & Rendering
// ---------------------------------------------------------------------------

pub(super) struct DataMapper2D<'a> {
    pub(super) plot_box: Rect,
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
}

pub(super) fn series_zorder(s: &SeriesSpec) -> i32 {
    match s {
        SeriesSpec::Line { zorder, .. }
        | SeriesSpec::Scatter { zorder, .. }
        | SeriesSpec::Bar { zorder, .. }
        | SeriesSpec::Histogram { zorder, .. }
        | SeriesSpec::BoxPlot { zorder, .. }
        | SeriesSpec::ViolinPlot { zorder, .. }
        | SeriesSpec::FillBetween { zorder, .. }
        | SeriesSpec::ErrorBar { zorder, .. }
        | SeriesSpec::Image { zorder, .. }
        | SeriesSpec::GeoRaster { zorder, .. }
        | SeriesSpec::QuadMesh { zorder, .. }
        | SeriesSpec::GeoMesh { zorder, .. }
        | SeriesSpec::Contour { zorder, .. }
        | SeriesSpec::Quiver { zorder, .. }
        | SeriesSpec::HexBin { zorder, .. }
        | SeriesSpec::Stem { zorder, .. }
        | SeriesSpec::Pie { zorder, .. }
        | SeriesSpec::StreamPlot { zorder, .. }
        | SeriesSpec::Barbs { zorder, .. }
        | SeriesSpec::TriColor { zorder, .. }
        | SeriesSpec::TriContour { zorder, .. } => *zorder,
        SeriesSpec::Surface3D { .. }
        | SeriesSpec::Scatter3D { .. }
        | SeriesSpec::Line3D { .. }
        | SeriesSpec::Mesh3D { .. } => 0,
    }
}

pub(super) fn is_pie_only(ax: &AxesSpec) -> bool {
    !ax.series.is_empty()
        && ax
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }))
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
    let mapper = DataMapper2D::from_axes(ax, ax_layout);
    let pie_only = is_pie_only(ax);

    // 1. Axes facecolor
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    if ax.config.axis_on && ax.config.frame_on {
        fill_rect(surface, pb, bg);
    }

    // 2. Grid lines (inside plot_box, ordered by `axisbelow`; skipped when `!axis_on` or WCS)
    let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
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

    let draw_pdf_grid = |surface: &mut Surface<'_>| {
        if grid_minor_x && grid_ls_x != LineStyle::None && grid_lw_x > 0.0 {
            let gm_color = grid_color_x.with_alpha(grid_color_x.a * grid_alpha_x * 0.5);
            let gm_lw = (grid_lw_x * 0.65).max(0.25);
            let gm_dash = grid_ls_x.dash_array(gm_lw);
            for &v in &ax_layout.x_ticks.minor {
                if let Some(cx) = mapper.map_x(v)
                    && cx >= pb.x - 0.5
                    && cx <= pb.right() + 0.5
                {
                    stroke_line(
                        surface,
                        cx,
                        pb.y,
                        cx,
                        pb.bottom(),
                        gm_color,
                        gm_lw,
                        &gm_dash,
                        LineCap::Butt,
                    );
                }
            }
        }
        if grid_minor_y && grid_ls_y != LineStyle::None && grid_lw_y > 0.0 {
            let gm_color = grid_color_y.with_alpha(grid_color_y.a * grid_alpha_y * 0.5);
            let gm_lw = (grid_lw_y * 0.65).max(0.25);
            let gm_dash = grid_ls_y.dash_array(gm_lw);
            for &v in &ax_layout.y_ticks.minor {
                if let Some(cy) = mapper.map_y(v)
                    && cy >= pb.y - 0.5
                    && cy <= pb.bottom() + 0.5
                {
                    stroke_line(
                        surface,
                        pb.x,
                        cy,
                        pb.right(),
                        cy,
                        gm_color,
                        gm_lw,
                        &gm_dash,
                        LineCap::Butt,
                    );
                }
            }
        }
        if grid_x && grid_ls_x != LineStyle::None && grid_lw_x > 0.0 {
            let gcolor = grid_color_x.with_alpha(grid_color_x.a * grid_alpha_x);
            let gdash = grid_ls_x.dash_array(grid_lw_x);
            for t in &ax_layout.x_ticks.major {
                if let Some(cx) = mapper.map_x(t.value)
                    && cx >= pb.x - 0.5
                    && cx <= pb.right() + 0.5
                {
                    stroke_line(
                        surface,
                        cx,
                        pb.y,
                        cx,
                        pb.bottom(),
                        gcolor,
                        grid_lw_x,
                        &gdash,
                        LineCap::Butt,
                    );
                }
            }
        }
        if grid_y && grid_ls_y != LineStyle::None && grid_lw_y > 0.0 {
            let gcolor = grid_color_y.with_alpha(grid_color_y.a * grid_alpha_y);
            let gdash = grid_ls_y.dash_array(grid_lw_y);
            for t in &ax_layout.y_ticks.major {
                if let Some(cy) = mapper.map_y(t.value)
                    && cy >= pb.y - 0.5
                    && cy <= pb.bottom() + 0.5
                {
                    stroke_line(
                        surface,
                        pb.x,
                        cy,
                        pb.right(),
                        cy,
                        gcolor,
                        grid_lw_y,
                        &gdash,
                        LineCap::Butt,
                    );
                }
            }
        }
    };

    if ax.config.axisbelow == plotato_core::AxisBelow::Below {
        draw_pdf_grid(surface);
    }

    // 3. Series, patches, annotations & twin series clipped to plot_box
    let need_mid_grid = ax.config.axisbelow == plotato_core::AxisBelow::Line
        && (grid_x || grid_y || grid_minor_x || grid_minor_y);
    with_rect_clip(surface, pb, |surface| {
        // Host series + patches interleaved by zorder
        if need_mid_grid {
            render_interleaved_series_and_patches_2d_with_grid(
                surface,
                spec,
                ax,
                &mapper,
                theme,
                fonts,
                Some(&draw_pdf_grid),
            )?;
        } else {
            render_interleaved_series_and_patches_2d(surface, spec, ax, &mapper, theme, fonts)?;
        }
        render_annotations_2d_filtered(surface, &ax.annotations, &mapper, pb, theme, fonts, true);
        if let AxesProjection::Wcs(wcs) = &ax.projection {
            render_wcs_overlays(surface, ax, ax_layout, wcs, &mapper, theme, fonts);
        }

        // Twin X (right Y-axis) series & patches
        if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), ax_layout.twin_x.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ax_layout.x_bounds,
                y_bounds: tx_layout.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
            };
            render_interleaved_series_and_patches_2d(
                surface,
                spec,
                tx,
                &twin_mapper,
                theme,
                fonts,
            )?;
            render_annotations_2d_filtered(
                surface,
                &tx.annotations,
                &twin_mapper,
                pb,
                theme,
                fonts,
                true,
            );
        }

        // Twin Y (top X-axis) series & patches
        if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), ax_layout.twin_y.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ty_layout.bounds,
                y_bounds: ax_layout.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
            };
            render_interleaved_series_and_patches_2d(
                surface,
                spec,
                ty,
                &twin_mapper,
                theme,
                fonts,
            )?;
            render_annotations_2d_filtered(
                surface,
                &ty.annotations,
                &twin_mapper,
                pb,
                theme,
                fonts,
                true,
            );
        }

        // Extra twins series & patches
        for (twin, tl) in ax.extra_twins.iter().zip(ax_layout.extra_twins.iter()) {
            let kind = tl
                .kind
                .or(twin.twin_kind)
                .unwrap_or(plotato_core::TwinKind::TwinX);
            let twin_mapper = match kind {
                plotato_core::TwinKind::TwinX => DataMapper2D {
                    plot_box: pb,
                    x_bounds: ax_layout.x_bounds,
                    y_bounds: tl.bounds,
                    xscale: &ax.config.xscale,
                    yscale: &twin.config.yscale,
                    invert_x: ax.config.invert_x,
                    invert_y: twin.config.invert_y,
                },
                plotato_core::TwinKind::TwinY => DataMapper2D {
                    plot_box: pb,
                    x_bounds: tl.bounds,
                    y_bounds: ax_layout.y_bounds,
                    xscale: &twin.config.xscale,
                    yscale: &ax.config.yscale,
                    invert_x: twin.config.invert_x,
                    invert_y: ax.config.invert_y,
                },
            };
            render_interleaved_series_and_patches_2d(
                surface,
                spec,
                twin,
                &twin_mapper,
                theme,
                fonts,
            )?;
            render_annotations_2d_filtered(
                surface,
                &twin.annotations,
                &twin_mapper,
                pb,
                theme,
                fonts,
                true,
            );
        }

        Ok(())
    })?;

    if ax.config.axisbelow == plotato_core::AxisBelow::Above {
        draw_pdf_grid(surface);
    }

    // 4. Spines, ticks & tick labels
    if !pie_only || ax.config.spines.is_some() {
        let mut spines = if ax.config.axis_on && ax.config.frame_on {
            ax.config.spines.unwrap_or(theme.axes_spines)
        } else {
            plotato_style::SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            }
        };
        if ax.config.axis_on
            && ax.config.frame_on
            && ax.twin_x.is_some()
            && ax.config.spines.is_none()
        {
            spines.right = true;
        }
        if ax.config.axis_on
            && ax.config.frame_on
            && ax.twin_y.is_some()
            && ax.config.spines.is_none()
        {
            spines.top = true;
        }
        let lw = ax_layout
            .spine_linewidth
            .or(ax.config.spine_linewidth)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(theme.axes_linewidth);
        let lw_left = ax_layout
            .spine_lw_left
            .or(ax.config.spine_lw_left)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let lw_right = ax_layout
            .spine_lw_right
            .or(ax.config.spine_lw_right)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let lw_bottom = ax_layout
            .spine_lw_bottom
            .or(ax.config.spine_lw_bottom)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let lw_top = ax_layout
            .spine_lw_top
            .or(ax.config.spine_lw_top)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(lw);
        let ec = theme.axes_edgecolor;

        // Spine clipping bounds in canvas points
        let x_sb = ax_layout.spine_x_bounds.or(ax.config.x_bounds);
        let y_sb = ax_layout.spine_y_bounds.or(ax.config.y_bounds);
        let (sx0, sx1, x_clipped) = if let Some((lo, hi)) = x_sb
            && let (Some(p0), Some(p1)) = (mapper.map_x(lo), mapper.map_x(hi))
        {
            (
                p0.min(p1).clamp(pb.x, pb.right()),
                p0.max(p1).clamp(pb.x, pb.right()),
                true,
            )
        } else {
            (pb.x, pb.right(), false)
        };
        let (sy0, sy1, y_clipped) = if let Some((lo, hi)) = y_sb
            && let (Some(p0), Some(p1)) = (mapper.map_y(lo), mapper.map_y(hi))
        {
            (
                p0.min(p1).clamp(pb.y, pb.bottom()),
                p0.max(p1).clamp(pb.y, pb.bottom()),
                true,
            )
        } else {
            (pb.y, pb.bottom(), false)
        };

        let x_loc = ax_layout
            .x_spine_loc
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());
        let y_loc = ax_layout
            .y_spine_loc
            .as_deref()
            .map(|s| s.trim().to_ascii_lowercase());

        let (draw_x_bottom, draw_x_top, y_xspine) = match x_loc.as_deref() {
            Some("zero") => {
                let yz = mapper
                    .map_y(0.0)
                    .map(|y| y.clamp(pb.y, pb.bottom()))
                    .unwrap_or(pb.bottom());
                (true, ax.twin_y.is_some(), yz)
            }
            Some("center") => (true, ax.twin_y.is_some(), pb.center_y()),
            Some("top") => (false, true, pb.y),
            Some("neither" | "none") => (false, ax.twin_y.is_some(), pb.bottom()),
            _ => (spines.bottom, spines.top, pb.bottom()),
        };

        let (draw_y_left, draw_y_right, x_yspine) = match y_loc.as_deref() {
            Some("zero") => {
                let xz = mapper
                    .map_x(0.0)
                    .map(|x| x.clamp(pb.x, pb.right()))
                    .unwrap_or(pb.x);
                (true, ax.twin_x.is_some(), xz)
            }
            Some("center") => (true, ax.twin_x.is_some(), pb.center_x()),
            Some("right") => (false, true, pb.right()),
            Some("neither" | "none") => (false, ax.twin_x.is_some(), pb.x),
            _ => (spines.left, spines.right, pb.x),
        };

        let all_spines_col =
            if ax.config.x_color.is_some() && ax.config.x_color == ax.config.y_color {
                ax.config.x_color
            } else {
                None
            };
        let x_ec = ax.config.x_color.unwrap_or(ec);
        let y_ec = ax.config.y_color.unwrap_or(ec);
        let x_tick_col = ax
            .config
            .tick_color_x
            .or(ax.config.x_color)
            .unwrap_or(theme.tick_color);
        let y_tick_col = ax
            .config
            .tick_color_y
            .or(ax.config.y_color)
            .unwrap_or(theme.tick_color);
        let x_minor_tick_col = ax.config.tick_minor_color_x.unwrap_or(x_tick_col);
        let y_minor_tick_col = ax.config.tick_minor_color_y.unwrap_or(y_tick_col);
        let x_tick_label_col = ax
            .config
            .tick_label_color_x
            .or(ax.config.x_color)
            .unwrap_or(theme.tick_color);
        let y_tick_label_col = ax
            .config
            .tick_label_color_y
            .or(ax.config.y_color)
            .unwrap_or(theme.tick_color);
        let x_tick_on_top = match ax_layout.x_tick_loc {
            Some(Side::Top) => true,
            Some(Side::Bottom) => false,
            _ => matches!(x_loc.as_deref(), Some("top")),
        };
        let y_tick_on_right = match ax_layout.y_tick_loc {
            Some(Side::Right) => true,
            Some(Side::Left) => false,
            _ => matches!(y_loc.as_deref(), Some("right")),
        };

        let x_cap = if x_clipped {
            LineCap::Butt
        } else {
            LineCap::Square
        };
        let y_cap = if y_clipped {
            LineCap::Butt
        } else {
            LineCap::Square
        };

        if draw_y_left && sy1 > sy0 && lw_left > 0.0 {
            let lc = ax.config.spine_color_left.unwrap_or_else(|| {
                all_spines_col.unwrap_or(if y_tick_on_right { ec } else { y_ec })
            });
            stroke_line(
                surface,
                x_yspine,
                sy0,
                x_yspine,
                sy1,
                lc,
                lw_left,
                &[],
                y_cap,
            );
        }
        if draw_y_right && sy1 > sy0 && lw_right > 0.0 {
            let rc = ax.config.spine_color_right.unwrap_or_else(|| {
                all_spines_col.unwrap_or(if y_tick_on_right { y_ec } else { ec })
            });
            stroke_line(
                surface,
                pb.right(),
                sy0,
                pb.right(),
                sy1,
                rc,
                lw_right,
                &[],
                y_cap,
            );
        }
        if draw_x_bottom && sx1 > sx0 && lw_bottom > 0.0 {
            let bc = ax
                .config
                .spine_color_bottom
                .unwrap_or_else(|| all_spines_col.unwrap_or(if x_tick_on_top { ec } else { x_ec }));
            stroke_line(
                surface,
                sx0,
                y_xspine,
                sx1,
                y_xspine,
                bc,
                lw_bottom,
                &[],
                x_cap,
            );
        }
        if draw_x_top && sx1 > sx0 && lw_top > 0.0 {
            let tc = ax
                .config
                .spine_color_top
                .unwrap_or_else(|| all_spines_col.unwrap_or(if x_tick_on_top { x_ec } else { ec }));
            stroke_line(surface, sx0, pb.y, sx1, pb.y, tc, lw_top, &[], x_cap);
        }

        let dir_x = ax_layout.tick_dir_x.unwrap_or(theme.tick_direction);
        let dir_y = ax_layout.tick_dir_y.unwrap_or(theme.tick_direction);
        let hide_x_ticks = ax_layout.xtick_loc == Some(TickLoc::Neither);
        let hide_y_ticks = ax_layout.ytick_loc == Some(TickLoc::Neither);
        let major_len_x = if hide_x_ticks {
            0.0
        } else {
            ax_layout
                .xtick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size)
        };
        let major_len_y = if hide_y_ticks {
            0.0
        } else {
            ax_layout
                .ytick_len_pt
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(theme.tick_major_size)
        };
        let major_w_x = ax_layout
            .xtick_width_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.tick_major_width);
        let major_w_y = ax_layout
            .ytick_width_pt
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.tick_major_width);
        let minor_len_x = if hide_x_ticks {
            0.0
        } else if let Some(v) = ax_layout.xtick_minor_len_pt.filter(|v| v.is_finite()) {
            v.max(0.0)
        } else if ax_layout.xtick_len_pt.is_some() {
            major_len_x * 0.6
        } else {
            theme.tick_minor_size
        };
        let minor_len_y = if hide_y_ticks {
            0.0
        } else if let Some(v) = ax_layout.ytick_minor_len_pt.filter(|v| v.is_finite()) {
            v.max(0.0)
        } else if ax_layout.ytick_len_pt.is_some() {
            major_len_y * 0.6
        } else {
            theme.tick_minor_size
        };
        let minor_w_x = if ax_layout.xtick_width_pt.is_some() {
            (major_w_x * 0.75).max(0.25)
        } else {
            theme.tick_minor_width
        };
        let minor_w_y = if ax_layout.ytick_width_pt.is_some() {
            (major_w_y * 0.75).max(0.25)
        } else {
            theme.tick_minor_width
        };
        let tick_in_out = |size: f64, dir: TickDirection| -> (f64, f64) {
            match dir {
                TickDirection::Out => (0.0, size),
                TickDirection::In => (size, 0.0),
                TickDirection::InOut => (0.5 * size, 0.5 * size),
            }
        };
        let out_reserve_dir = |size: f64, dir: TickDirection| -> f64 {
            match dir {
                TickDirection::Out | TickDirection::InOut => size,
                TickDirection::In => 0.0,
            }
        };
        let (tick_in_x, tick_out_x) = tick_in_out(major_len_x, dir_x);
        let (minor_in_x, minor_out_x) = tick_in_out(minor_len_x, dir_x);
        let out_reserve_x = out_reserve_dir(major_len_x, dir_x);
        let (tick_in_y, tick_out_y) = tick_in_out(major_len_y, dir_y);
        let (minor_in_y, minor_out_y) = tick_in_out(minor_len_y, dir_y);
        let out_reserve_y = out_reserve_dir(major_len_y, dir_y);

        let tick_fs_x = ax_layout
            .tick_label_size_x
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.tick_label_size);
        let tick_fs_y = ax_layout
            .tick_label_size_y
            .filter(|s| s.is_finite() && *s > 0.0)
            .unwrap_or(theme.tick_label_size);
        let tick_w_x_font = ax_layout.tick_label_weight_x.unwrap_or(FontWeight::Normal);
        let tick_w_y_font = ax_layout.tick_label_weight_y.unwrap_or(FontWeight::Normal);

        let (x_ticks_bot, x_ticks_top) =
            resolve_x_tick_sides(ax_layout.x_tick_loc, ax_layout.xtick_loc);
        let (x_lbls_bot, x_lbls_top) = resolve_x_tick_label_sides(
            ax_layout.show_x_ticklabels,
            ax_layout.x_tick_loc,
            ax_layout.xtick_loc,
            ax_layout.xtick_label_loc,
        );
        let draw_x_ticks_bot = x_ticks_bot
            && (draw_x_bottom
                || ax_layout.x_tick_loc == Some(Side::Bottom)
                || matches!(ax_layout.xtick_loc, Some(TickLoc::Bottom | TickLoc::Both)));
        let draw_x_ticks_top = x_ticks_top
            && (draw_x_top
                || ax_layout.x_tick_loc == Some(Side::Top)
                || matches!(ax_layout.xtick_loc, Some(TickLoc::Top | TickLoc::Both)));

        // Host X ticks
        for (draw_side, x_tick_y, is_top) in [
            (draw_x_ticks_bot, y_xspine, false),
            (draw_x_ticks_top, pb.y, true),
        ] {
            if !draw_side {
                continue;
            }
            let (ty0, ty1) = if is_top {
                (x_tick_y - tick_out_x, x_tick_y + tick_in_x)
            } else {
                (x_tick_y - tick_in_x, x_tick_y + tick_out_x)
            };
            let (my0, my1) = if is_top {
                (x_tick_y - minor_out_x, x_tick_y + minor_in_x)
            } else {
                (x_tick_y - minor_in_x, x_tick_y + minor_out_x)
            };
            if major_len_x > 0.0 {
                for tick in &ax_layout.x_ticks.major {
                    if let Some(cx) = mapper.map_x(tick.value)
                        && cx >= sx0 - 0.5
                        && cx <= sx1 + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            ty0,
                            cx,
                            ty1,
                            x_tick_col,
                            major_w_x,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if ax.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) && minor_len_x > 0.0 {
                for &v in &ax_layout.x_ticks.minor {
                    if let Some(cx) = mapper.map_x(v)
                        && cx >= sx0 - 0.5
                        && cx <= sx1 + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            my0,
                            cx,
                            my1,
                            x_minor_tick_col,
                            minor_w_x,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
        }
        if x_lbls_bot || x_lbls_top {
            let rot = if ax_layout.tick_rotation_x.is_finite() {
                -ax_layout.tick_rotation_x
            } else {
                0.0
            };
            let cos_t = rot.to_radians().cos().abs();
            for tick in &ax_layout.x_ticks.major {
                if tick.label.is_empty() {
                    continue;
                }
                if let Some(cx) = mapper.map_x(tick.value)
                    && cx >= sx0 - 1.0
                    && cx <= sx1 + 1.0
                {
                    let th = tick_fs_x * 1.22;
                    if x_lbls_bot {
                        let out_off = if draw_x_ticks_bot { out_reserve_x } else { 0.0 };
                        let ty = y_xspine + out_off + theme.tick_major_pad + 0.5 * th * cos_t;
                        let aln = if rot > 1e-6 {
                            TextAlign::Left
                        } else if rot < -1e-6 {
                            TextAlign::Right
                        } else {
                            TextAlign::Center
                        };
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            cx,
                            ty,
                            tick_fs_x,
                            tick_w_x_font,
                            x_tick_label_col,
                            aln,
                            rot,
                        );
                    }
                    if x_lbls_top {
                        let out_off = if draw_x_ticks_top { out_reserve_x } else { 0.0 };
                        let ty = pb.y - out_off - theme.tick_major_pad - 0.5 * th * cos_t;
                        let aln = if rot > 1e-6 {
                            TextAlign::Right
                        } else if rot < -1e-6 {
                            TextAlign::Left
                        } else {
                            TextAlign::Center
                        };
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            cx,
                            ty,
                            tick_fs_x,
                            tick_w_x_font,
                            x_tick_label_col,
                            aln,
                            rot,
                        );
                    }
                }
            }
        }

        // Host Y ticks
        let (y_ticks_left, y_ticks_right) =
            resolve_y_tick_sides(ax_layout.y_tick_loc, ax_layout.ytick_loc);
        let (y_lbls_left, y_lbls_right) = resolve_y_tick_label_sides(
            ax_layout.show_y_ticklabels,
            ax_layout.y_tick_loc,
            ax_layout.ytick_loc,
            ax_layout.ytick_label_loc,
        );
        let draw_y_ticks_left = y_ticks_left
            && (draw_y_left
                || ax_layout.y_tick_loc == Some(Side::Left)
                || matches!(ax_layout.ytick_loc, Some(TickLoc::Left | TickLoc::Both)));
        let draw_y_ticks_right = y_ticks_right
            && (draw_y_right
                || ax_layout.y_tick_loc == Some(Side::Right)
                || matches!(ax_layout.ytick_loc, Some(TickLoc::Right | TickLoc::Both)));
        for (draw_side, y_tick_x, is_right) in [
            (draw_y_ticks_left, x_yspine, false),
            (draw_y_ticks_right, pb.right(), true),
        ] {
            if !draw_side {
                continue;
            }
            let (tx0, tx1) = if is_right {
                (y_tick_x - tick_in_y, y_tick_x + tick_out_y)
            } else {
                (y_tick_x - tick_out_y, y_tick_x + tick_in_y)
            };
            let (mx0, mx1) = if is_right {
                (y_tick_x - minor_in_y, y_tick_x + minor_out_y)
            } else {
                (y_tick_x - minor_out_y, y_tick_x + minor_in_y)
            };
            if major_len_y > 0.0 {
                for tick in &ax_layout.y_ticks.major {
                    if let Some(cy) = mapper.map_y(tick.value)
                        && cy >= sy0 - 0.5
                        && cy <= sy1 + 0.5
                    {
                        stroke_line(
                            surface,
                            tx0,
                            cy,
                            tx1,
                            cy,
                            y_tick_col,
                            major_w_y,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if ax.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) && minor_len_y > 0.0 {
                for &v in &ax_layout.y_ticks.minor {
                    if let Some(cy) = mapper.map_y(v)
                        && cy >= sy0 - 0.5
                        && cy <= sy1 + 0.5
                    {
                        stroke_line(
                            surface,
                            mx0,
                            cy,
                            mx1,
                            cy,
                            y_minor_tick_col,
                            minor_w_y,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
        }
        if y_lbls_left || y_lbls_right {
            let rot_y = ax_layout.tick_rotation_y;
            let rotated_y = rot_y.is_finite() && rot_y.abs() > 1e-4;
            let theta_y = rot_y.to_radians().abs();
            let cos_y = theta_y.cos();
            let sin_y = theta_y.sin();
            for tick in &ax_layout.y_ticks.major {
                if tick.label.is_empty() {
                    continue;
                }
                if let Some(cy) = mapper.map_y(tick.value)
                    && cy >= sy0 - 1.0
                    && cy <= sy1 + 1.0
                {
                    for (show_side, y_tick_x, is_right) in [
                        (y_lbls_left, x_yspine, false),
                        (y_lbls_right, pb.right(), true),
                    ] {
                        if !show_side {
                            continue;
                        }
                        if rotated_y {
                            let tw =
                                fonts.measure_line_width(&tick.label, tick_fs_y, tick_w_y_font);
                            let th = tick_fs_y * 1.22;
                            let proj_w = tw * cos_y + th * sin_y;
                            let cx_lbl = if is_right {
                                y_tick_x + out_reserve_y + theme.tick_major_pad + 0.5 * proj_w
                            } else {
                                y_tick_x - out_reserve_y - theme.tick_major_pad - 0.5 * proj_w
                            };
                            draw_text_anchored(
                                surface,
                                fonts,
                                &tick.label,
                                cx_lbl,
                                cy,
                                tick_fs_y,
                                tick_w_y_font,
                                y_tick_label_col,
                                TextAlign::Center,
                                -rot_y,
                            );
                        } else {
                            let (label_x, align) = if is_right {
                                (
                                    y_tick_x + out_reserve_y + theme.tick_major_pad,
                                    TextAlign::Left,
                                )
                            } else {
                                (
                                    y_tick_x - out_reserve_y - theme.tick_major_pad,
                                    TextAlign::Right,
                                )
                            };
                            draw_text_anchored(
                                surface,
                                fonts,
                                &tick.label,
                                label_x,
                                cy,
                                tick_fs_y,
                                tick_w_y_font,
                                y_tick_label_col,
                                align,
                                0.0,
                            );
                        }
                    }
                }
            }
        }

        // Twin X ticks, tick labels & right ylabel
        if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), ax_layout.twin_x.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ax_layout.x_bounds,
                y_bounds: tx_layout.bounds,
                xscale: &ax.config.xscale,
                yscale: &tx.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: tx.config.invert_y,
            };
            let tx_accent = tx.config.y_color;
            if let Some(sc) = tx.config.spine_color_right.or(tx_accent)
                && theme.axes_linewidth > 0.0
                && sc.a > 0.0
            {
                stroke_line(
                    surface,
                    pb.right(),
                    pb.y,
                    pb.right(),
                    pb.bottom(),
                    sc,
                    theme.axes_linewidth,
                    &[],
                    LineCap::Square,
                );
            }
            let tx_tick_col = tx
                .config
                .tick_color_y
                .or(tx_accent)
                .unwrap_or(theme.tick_color);
            let tx_minor_tick_col = tx.config.tick_minor_color_y.unwrap_or(tx_tick_col);
            let tx_tick_label_col = tx
                .config
                .tick_label_color_y
                .or(tx_accent)
                .unwrap_or(theme.tick_color);
            let tx_tick_fs = tx
                .config
                .tick_label_size_y
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let (tw_tick_in, tw_tick_out) =
                tick_in_out(theme.tick_major_size, theme.tick_direction);
            let (tw_min_in, tw_min_out) = tick_in_out(theme.tick_minor_size, theme.tick_direction);
            let tw_out_reserve = out_reserve_dir(theme.tick_major_size, theme.tick_direction);
            let label_x = pb.right() + tw_out_reserve + theme.tick_major_pad;
            for tick in &tx_layout.ticks.major {
                if let Some(cy) = twin_mapper.map_y(tick.value)
                    && cy >= pb.y - 0.5
                    && cy <= pb.bottom() + 0.5
                {
                    stroke_line(
                        surface,
                        pb.right() - tw_tick_in,
                        cy,
                        pb.right() + tw_tick_out,
                        cy,
                        tx_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                    if !tick.label.is_empty() {
                        let tx_rot = if tx.config.tick_rotation_y.is_finite() {
                            -tx.config.tick_rotation_y
                        } else {
                            0.0
                        };
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            label_x,
                            cy,
                            tx_tick_fs,
                            FontWeight::Normal,
                            tx_tick_label_col,
                            TextAlign::Left,
                            tx_rot,
                        );
                    }
                }
            }
            if tx.config.minor_ticks_y.unwrap_or(theme.tick_minor_visible) {
                for &v in &tx_layout.ticks.minor {
                    if let Some(cy) = twin_mapper.map_y(v)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            pb.right() - tw_min_in,
                            cy,
                            pb.right() + tw_min_out,
                            cy,
                            tx_minor_tick_col,
                            theme.tick_minor_width,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if let Some(ref lbl) = tx_layout.label {
                draw_positioned_text(surface, fonts, lbl);
            }
        }

        // Twin Y ticks, tick labels & top xlabel
        if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), ax_layout.twin_y.as_deref()) {
            let twin_mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: ty_layout.bounds,
                y_bounds: ax_layout.y_bounds,
                xscale: &ty.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: ty.config.invert_x,
                invert_y: ax.config.invert_y,
            };
            let ty_accent = ty.config.x_color;
            if let Some(sc) = ty.config.spine_color_top.or(ty_accent)
                && theme.axes_linewidth > 0.0
                && sc.a > 0.0
            {
                stroke_line(
                    surface,
                    pb.x,
                    pb.y,
                    pb.right(),
                    pb.y,
                    sc,
                    theme.axes_linewidth,
                    &[],
                    LineCap::Square,
                );
            }
            let ty_tick_col = ty
                .config
                .tick_color_x
                .or(ty_accent)
                .unwrap_or(theme.tick_color);
            let ty_minor_tick_col = ty.config.tick_minor_color_x.unwrap_or(ty_tick_col);
            let ty_tick_label_col = ty
                .config
                .tick_label_color_x
                .or(ty_accent)
                .unwrap_or(theme.tick_color);
            let ty_tick_fs = ty
                .config
                .tick_label_size_x
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(theme.tick_label_size);
            let (tw_tick_in, tw_tick_out) =
                tick_in_out(theme.tick_major_size, theme.tick_direction);
            let (tw_min_in, tw_min_out) = tick_in_out(theme.tick_minor_size, theme.tick_direction);
            let tw_out_reserve = out_reserve_dir(theme.tick_major_size, theme.tick_direction);
            let th = ty_tick_fs * 1.22;
            for tick in &ty_layout.ticks.major {
                if let Some(cx) = twin_mapper.map_x(tick.value)
                    && cx >= pb.x - 0.5
                    && cx <= pb.right() + 0.5
                {
                    stroke_line(
                        surface,
                        cx,
                        pb.y - tw_tick_out,
                        cx,
                        pb.y + tw_tick_in,
                        ty_tick_col,
                        theme.tick_major_width,
                        &[],
                        LineCap::Butt,
                    );
                    if !tick.label.is_empty() {
                        let ty_rot = if ty.config.tick_rotation_x.is_finite() {
                            -ty.config.tick_rotation_x
                        } else {
                            0.0
                        };
                        let cos_t = ty_rot.to_radians().cos().abs();
                        let aln = if ty_rot > 1e-6 {
                            TextAlign::Right
                        } else if ty_rot < -1e-6 {
                            TextAlign::Left
                        } else {
                            TextAlign::Center
                        };
                        let ty_label_y =
                            pb.y - tw_out_reserve - theme.tick_major_pad - 0.5 * th * cos_t;
                        draw_text_anchored(
                            surface,
                            fonts,
                            &tick.label,
                            cx,
                            ty_label_y,
                            ty_tick_fs,
                            FontWeight::Normal,
                            ty_tick_label_col,
                            aln,
                            ty_rot,
                        );
                    }
                }
            }
            if ty.config.minor_ticks_x.unwrap_or(theme.tick_minor_visible) {
                for &v in &ty_layout.ticks.minor {
                    if let Some(cx) = twin_mapper.map_x(v)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            pb.y - tw_min_out,
                            cx,
                            pb.y + tw_min_in,
                            ty_minor_tick_col,
                            theme.tick_minor_width,
                            &[],
                            LineCap::Butt,
                        );
                    }
                }
            }
            if let Some(ref lbl) = ty_layout.label {
                draw_positioned_text(surface, fonts, lbl);
            }
        }
    }

    // 4b. Secondary axes (outward ticks, tick labels, and positioned label)
    if !ax_layout.secondary_axes.is_empty() {
        render_secondary_axes(surface, ax_layout, &mapper, theme, fonts);
    }

    // 4c. Unclipped annotations (host + twins, rendered outside plot_box clip)
    render_annotations_2d_filtered(surface, &ax.annotations, &mapper, pb, theme, fonts, false);
    if let (Some(tx), Some(tx_layout)) = (ax.twin_x.as_deref(), ax_layout.twin_x.as_deref()) {
        let twin_mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: ax_layout.x_bounds,
            y_bounds: tx_layout.bounds,
            xscale: &ax.config.xscale,
            yscale: &tx.config.yscale,
            invert_x: ax.config.invert_x,
            invert_y: tx.config.invert_y,
        };
        render_annotations_2d_filtered(
            surface,
            &tx.annotations,
            &twin_mapper,
            pb,
            theme,
            fonts,
            false,
        );
    }
    if let (Some(ty), Some(ty_layout)) = (ax.twin_y.as_deref(), ax_layout.twin_y.as_deref()) {
        let twin_mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: ty_layout.bounds,
            y_bounds: ax_layout.y_bounds,
            xscale: &ty.config.xscale,
            yscale: &ax.config.yscale,
            invert_x: ty.config.invert_x,
            invert_y: ax.config.invert_y,
        };
        render_annotations_2d_filtered(
            surface,
            &ty.annotations,
            &twin_mapper,
            pb,
            theme,
            fonts,
            false,
        );
    }
    for (twin, tl) in ax.extra_twins.iter().zip(ax_layout.extra_twins.iter()) {
        let kind = tl
            .kind
            .or(twin.twin_kind)
            .unwrap_or(plotato_core::TwinKind::TwinX);
        let twin_mapper = match kind {
            plotato_core::TwinKind::TwinX => DataMapper2D {
                plot_box: pb,
                x_bounds: ax_layout.x_bounds,
                y_bounds: tl.bounds,
                xscale: &ax.config.xscale,
                yscale: &twin.config.yscale,
                invert_x: ax.config.invert_x,
                invert_y: twin.config.invert_y,
            },
            plotato_core::TwinKind::TwinY => DataMapper2D {
                plot_box: pb,
                x_bounds: tl.bounds,
                y_bounds: ax_layout.y_bounds,
                xscale: &twin.config.xscale,
                yscale: &ax.config.yscale,
                invert_x: twin.config.invert_x,
                invert_y: ax.config.invert_y,
            },
        };
        render_annotations_2d_filtered(
            surface,
            &twin.annotations,
            &twin_mapper,
            pb,
            theme,
            fonts,
            false,
        );
    }

    // 5. Labels & titles
    draw_axes_texts(surface, ax_layout, fonts);

    Ok(())
}

pub(super) fn render_secondary_axes(
    surface: &mut Surface<'_>,
    ax_layout: &AxesLayout,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
    fonts: &FontPack,
) {
    let pb = ax_layout.plot_box;
    let tick_mark = match theme.tick_direction {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_mark_x = match ax_layout.tick_dir_x.unwrap_or(theme.tick_direction) {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_mark_y = match ax_layout.tick_dir_y.unwrap_or(theme.tick_direction) {
        TickDirection::Out | TickDirection::InOut => theme.tick_major_size,
        TickDirection::In => 0.0,
    };
    let tick_fs_x = ax_layout
        .tick_label_size_x
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax_layout
        .tick_label_size_y
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(theme.tick_label_size);
    let x_ticks_on_top = ax_layout.x_tick_loc == Some(Side::Top);
    let y_ticks_on_right = ax_layout.y_tick_loc == Some(Side::Right);

    let host_x_tick_space = if ax_layout.show_x_ticklabels && !ax_layout.x_ticks.major.is_empty() {
        let theta = ax_layout.tick_rotation_x.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_h = ax_layout
            .x_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, tick_fs_x, false);
                tw * sin_t + th * cos_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark_x + theme.tick_major_pad + max_h
    } else if !ax_layout.x_ticks.major.is_empty() {
        tick_mark_x
    } else {
        0.0
    };
    let host_y_tick_space = if ax_layout.show_y_ticklabels && !ax_layout.y_ticks.major.is_empty() {
        let theta = ax_layout.tick_rotation_y.to_radians().abs();
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        let max_w = ax_layout
            .y_ticks
            .major
            .iter()
            .map(|t| {
                let (tw, th) = estimate_text_size(&t.label, tick_fs_y, false);
                tw * cos_t + th * sin_t
            })
            .fold(0.0_f64, f64::max);
        tick_mark_y + theme.tick_major_pad + max_w
    } else if !ax_layout.y_ticks.major.is_empty() {
        tick_mark_y
    } else {
        0.0
    };

    let mut top_off = if x_ticks_on_top {
        host_x_tick_space
    } else {
        0.0
    } + if let Some(ref ty) = ax_layout.twin_y {
        let ts = if ty.ticks.major.is_empty() {
            0.0
        } else {
            let max_h = ty
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        };
        let ls = ty
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut right_off = if y_ticks_on_right {
        host_y_tick_space
    } else {
        0.0
    } + if let Some(ref tx) = ax_layout.twin_x {
        let ts = if tx.ticks.major.is_empty() {
            0.0
        } else {
            let max_w = tx
                .ticks
                .major
                .iter()
                .map(|t| estimate_text_size(&t.label, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };
        let ls = tx
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    } else {
        0.0
    };

    let mut bottom_off = {
        let ts = if x_ticks_on_top {
            0.0
        } else {
            host_x_tick_space
        };
        let ls = ax_layout
            .xlabel
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, l.font_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    };

    let mut left_off = {
        let ts = if y_ticks_on_right {
            0.0
        } else {
            host_y_tick_space
        };
        let ls = ax_layout
            .ylabel
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, l.font_size, false).1)
            .unwrap_or(0.0);
        ts + ls
    };

    let out_tick = theme.tick_major_size;
    let lw = theme.axes_linewidth;
    let ec = theme.axes_edgecolor;

    for sec in &ax_layout.secondary_axes {
        let horizontal = matches!(sec.side, Side::Top | Side::Bottom);
        let tick_space = if sec.ticks.is_empty() {
            0.0
        } else if horizontal {
            let max_h = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).1)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_h
        } else {
            let max_w = sec
                .ticks
                .iter()
                .map(|(_, lbl)| estimate_text_size(lbl, theme.tick_label_size, false).0)
                .fold(0.0_f64, f64::max);
            tick_mark + theme.tick_major_pad + max_w
        };
        let label_space = sec
            .label
            .as_ref()
            .map(|l| theme.label_pad + estimate_text_size(&l.text, theme.label_size, false).1)
            .unwrap_or(0.0);

        match sec.side {
            Side::Top => {
                let y_spine = pb.y - top_off;
                stroke_line(
                    surface,
                    pb.x,
                    y_spine,
                    pb.right(),
                    y_spine,
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cx) = mapper.map_x(*host_val)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            y_spine - out_tick,
                            cx,
                            y_spine,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                            let ty = y_spine - out_tick - theme.tick_major_pad - 0.5 * th;
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                cx,
                                ty,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Center,
                                0.0,
                            );
                        }
                    }
                }
                top_off += tick_space + label_space;
            }
            Side::Bottom => {
                let y_spine = pb.bottom() + bottom_off;
                stroke_line(
                    surface,
                    pb.x,
                    y_spine,
                    pb.right(),
                    y_spine,
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cx) = mapper.map_x(*host_val)
                        && cx >= pb.x - 0.5
                        && cx <= pb.right() + 0.5
                    {
                        stroke_line(
                            surface,
                            cx,
                            y_spine,
                            cx,
                            y_spine + out_tick,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            let (_, th) = estimate_text_size(lbl, theme.tick_label_size, false);
                            let ty = y_spine + out_tick + theme.tick_major_pad + 0.5 * th;
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                cx,
                                ty,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Center,
                                0.0,
                            );
                        }
                    }
                }
                bottom_off += tick_space + label_space;
            }
            Side::Right => {
                let x_spine = pb.right() + right_off;
                stroke_line(
                    surface,
                    x_spine,
                    pb.y,
                    x_spine,
                    pb.bottom(),
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                let lx = x_spine + out_tick + theme.tick_major_pad;
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cy) = mapper.map_y(*host_val)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            x_spine,
                            cy,
                            x_spine + out_tick,
                            cy,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                lx,
                                cy,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Left,
                                0.0,
                            );
                        }
                    }
                }
                right_off += tick_space + label_space;
            }
            Side::Left => {
                let x_spine = pb.x - left_off;
                stroke_line(
                    surface,
                    x_spine,
                    pb.y,
                    x_spine,
                    pb.bottom(),
                    ec,
                    lw,
                    &[],
                    LineCap::Square,
                );
                let lx = x_spine - out_tick - theme.tick_major_pad;
                for (host_val, lbl) in &sec.ticks {
                    if let Some(cy) = mapper.map_y(*host_val)
                        && cy >= pb.y - 0.5
                        && cy <= pb.bottom() + 0.5
                    {
                        stroke_line(
                            surface,
                            x_spine - out_tick,
                            cy,
                            x_spine,
                            cy,
                            theme.tick_color,
                            theme.tick_major_width,
                            &[],
                            LineCap::Butt,
                        );
                        if !lbl.is_empty() {
                            draw_text_anchored(
                                surface,
                                fonts,
                                lbl,
                                lx,
                                cy,
                                theme.tick_label_size,
                                FontWeight::Normal,
                                theme.tick_color,
                                TextAlign::Right,
                                0.0,
                            );
                        }
                    }
                }
                left_off += tick_space + label_space;
            }
        }

        if let Some(ref lbl) = sec.label {
            draw_positioned_text(surface, fonts, lbl);
        }
    }
}

pub(super) fn draw_styled_positioned_text(
    surface: &mut Surface<'_>,
    fonts: &FontPack,
    t: &plotato_layout::PositionedText,
    border: bool,
    bbox: bool,
) {
    if bbox {
        let (tw, th) = plotato_style::measure_text_size_for_mode_styled(
            &t.text,
            t.font_size,
            t.weight == FontWeight::Bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            &fonts.family_spec,
            crate::font::active_pdf_text_mode().into(),
        );
        let pad_x = 2.5;
        let pad_y = 1.5;
        let bx = match t.align {
            TextAlign::Left => t.x - pad_x,
            TextAlign::Center => t.x - 0.5 * tw - pad_x,
            TextAlign::Right => t.x - tw - pad_x,
        };
        let by = t.y - 0.5 * th - pad_y;
        let r = Rect::new(bx, by, tw + 2.0 * pad_x, th + 2.0 * pad_y);
        let pts = rounded_rect_points(r, 1.5);
        fill_stroke_polygon(
            surface,
            &pts,
            Some(Color::WHITE.with_alpha(0.82)),
            Some((Color::BLACK.with_alpha(0.65), 0.5)),
        );
    }
    if border {
        draw_positioned_text_with_halo(surface, fonts, t, Color::WHITE, 2.5);
    } else {
        draw_positioned_text(surface, fonts, t);
    }
}

pub(super) fn rounded_rect_points(r: Rect, radius: f64) -> Vec<[f64; 2]> {
    let rx = radius.clamp(0.0, 0.5 * r.width.min(r.height));
    if rx <= 1e-4 {
        return vec![
            [r.x, r.y],
            [r.right(), r.y],
            [r.right(), r.bottom()],
            [r.x, r.bottom()],
        ];
    }
    let segs = 6usize;
    let mut pts = Vec::with_capacity(4 * (segs + 1));
    let corners = [
        (r.right() - rx, r.y + rx, -std::f64::consts::FRAC_PI_2, 0.0),
        (
            r.right() - rx,
            r.bottom() - rx,
            0.0,
            std::f64::consts::FRAC_PI_2,
        ),
        (
            r.x + rx,
            r.bottom() - rx,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ),
        (
            r.x + rx,
            r.y + rx,
            std::f64::consts::PI,
            1.5 * std::f64::consts::PI,
        ),
    ];
    for (cx, cy, a0, a1) in corners {
        for k in 0..=segs {
            let a = a0 + (a1 - a0) * (k as f64) / (segs as f64);
            pts.push([cx + rx * a.cos(), cy + rx * a.sin()]);
        }
    }
    pts
}

pub(super) fn draw_axes_texts(surface: &mut Surface<'_>, ax_layout: &AxesLayout, fonts: &FontPack) {
    if let Some(ref t) = ax_layout.title {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    for t in &ax_layout.extra_titles {
        draw_styled_positioned_text(
            surface,
            fonts,
            t,
            ax_layout.title_border,
            ax_layout.title_bbox,
        );
    }
    if let Some(ref abc) = ax_layout.abc_label {
        let pb = ax_layout.plot_box;
        let inside_plot =
            abc.x >= pb.x && abc.x <= pb.right() && abc.y >= pb.y && abc.y <= pb.bottom();
        draw_styled_positioned_text(
            surface,
            fonts,
            abc,
            ax_layout.abc_border || inside_plot,
            ax_layout.abc_bbox,
        );
    }
    if let Some(ref xl) = ax_layout.xlabel {
        draw_positioned_text(surface, fonts, xl);
    }
    if let Some(ref yl) = ax_layout.ylabel {
        draw_positioned_text(surface, fonts, yl);
    }
}

#[allow(dead_code)]
pub(super) fn render_annotations_2d(
    surface: &mut Surface<'_>,
    annotations: &[plotato_core::AnnotationSpec],
    mapper: &DataMapper2D<'_>,
    pb: Rect,
    theme: &Theme,
    fonts: &FontPack,
) {
    for ann in annotations {
        let pos = if ann.in_axes_fraction {
            Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
        } else {
            mapper.map_point(ann.x, ann.y)
        };
        if let Some([ax_x, ax_y]) = pos {
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }
}

pub(super) fn render_annotations_2d_filtered(
    surface: &mut Surface<'_>,
    annotations: &[plotato_core::AnnotationSpec],
    mapper: &DataMapper2D<'_>,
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
            Some([pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height])
        } else {
            mapper.map_point(ann.x, ann.y)
        };
        if let Some([ax_x, ax_y]) = pos {
            draw_annotation(surface, fonts, ann, ax_x, ax_y, theme);
        }
    }
}
