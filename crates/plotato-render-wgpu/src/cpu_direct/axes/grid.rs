//! Direct CPU rasterization of major and minor Cartesian gridlines.

use plotato_core::AxesSpec;
use plotato_layout::AxesLayout;
use plotato_style::{Color, LineStyle, Theme};
use resvg::tiny_skia::{LineCap, LineJoin, Mask, PathBuilder, Pixmap, Transform};

use crate::cpu_direct::RenderCtx;
use crate::cpu_direct::primitives::{DashSpec, DirectMapper, make_stroke_custom, solid_paint};

pub(super) struct GridSpec {
    pub(super) show_x: bool,
    pub(super) show_y: bool,
    pub(super) show_minor_x: bool,
    pub(super) show_minor_y: bool,
    ls_x: LineStyle,
    dash_x: Option<Vec<f64>>,
    dash_off_x: Option<f64>,
    lw_x: f64,
    alpha_x: f32,
    color_x: Color,
    ls_y: LineStyle,
    dash_y: Option<Vec<f64>>,
    dash_off_y: Option<f64>,
    lw_y: f64,
    alpha_y: f32,
    color_y: Color,
}

impl GridSpec {
    #[inline]
    pub(super) fn any_visible(&self) -> bool {
        self.show_x || self.show_y || self.show_minor_x || self.show_minor_y
    }
}

pub(super) fn resolve_grid_spec(ax: &AxesSpec, al: &AxesLayout, theme: &Theme) -> GridSpec {
    let eff_ls = al
        .grid_linestyle
        .or(ax.config.grid_linestyle)
        .unwrap_or(theme.grid_linestyle);
    let eff_lw = al
        .grid_linewidth
        .or(ax.config.grid_linewidth)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(theme.grid_linewidth);
    let eff_alpha = al
        .grid_alpha
        .or(ax.config.grid_alpha)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v as f32)
        .unwrap_or(theme.grid_alpha);
    let eff_color = ax.config.grid_color.unwrap_or(theme.grid_color);

    GridSpec {
        show_x: ax.config.axis_on && ax.config.grid_x.unwrap_or(theme.axes_grid),
        show_y: ax.config.axis_on && ax.config.grid_y.unwrap_or(theme.axes_grid),
        show_minor_x: ax.config.axis_on && al.grid_minor_x,
        show_minor_y: ax.config.axis_on && al.grid_minor_y,
        ls_x: al
            .grid_linestyle_x
            .or(ax.config.grid_linestyle_x)
            .unwrap_or(eff_ls),
        dash_x: ax
            .config
            .grid_dash_pattern_x
            .clone()
            .or_else(|| ax.config.grid_dash_pattern.clone()),
        dash_off_x: ax.config.grid_dash_offset_x.or(ax.config.grid_dash_offset),
        lw_x: al
            .grid_linewidth_x
            .or(ax.config.grid_linewidth_x)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(eff_lw),
        alpha_x: al
            .grid_alpha_x
            .or(ax.config.grid_alpha_x)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(eff_alpha),
        color_x: al
            .grid_color_x
            .or(ax.config.grid_color_x)
            .unwrap_or(eff_color),
        ls_y: al
            .grid_linestyle_y
            .or(ax.config.grid_linestyle_y)
            .unwrap_or(eff_ls),
        dash_y: ax
            .config
            .grid_dash_pattern_y
            .clone()
            .or_else(|| ax.config.grid_dash_pattern.clone()),
        dash_off_y: ax.config.grid_dash_offset_y.or(ax.config.grid_dash_offset),
        lw_y: al
            .grid_linewidth_y
            .or(ax.config.grid_linewidth_y)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(eff_lw),
        alpha_y: al
            .grid_alpha_y
            .or(ax.config.grid_alpha_y)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as f32)
            .unwrap_or(eff_alpha),
        color_y: al
            .grid_color_y
            .or(ax.config.grid_color_y)
            .unwrap_or(eff_color),
    }
}

#[derive(Clone, Copy)]
struct GridLineStyle<'a> {
    color: Color,
    alpha: f32,
    lw_pt: f64,
    ls: LineStyle,
    dash_pattern: Option<&'a [f64]>,
    dash_offset: Option<f64>,
}

fn stroke_grid_lines(
    pixmap: &mut Pixmap,
    pb: PathBuilder,
    style: GridLineStyle<'_>,
    scale: f32,
    clip_mask: &Mask,
) {
    if let Some(path) = pb.finish() {
        let mut gc = style.color;
        gc.a = style.alpha;
        let paint = solid_paint(gc, 1.0, true);
        let stroke = make_stroke_custom(
            (style.lw_pt as f32) * scale,
            LineCap::Butt,
            LineJoin::Miter,
            DashSpec {
                linestyle: style.ls,
                linewidth_pt: style.lw_pt,
                pattern: style.dash_pattern,
                offset: style.dash_offset,
            },
            scale,
        );
        pixmap.stroke_path(
            &path,
            &paint,
            &stroke,
            Transform::identity(),
            Some(clip_mask),
        );
    }
}

pub(super) fn draw_axes_grid(
    pixmap: &mut Pixmap,
    al: &AxesLayout,
    mapper: &DirectMapper<'_>,
    grid: &GridSpec,
    ctx: &RenderCtx<'_>,
    clip_mask: &Mask,
) {
    let pb = al.plot_box;
    let pb_x_px = (pb.x * ctx.sx) as f32;
    let pb_y_px = (pb.y * ctx.sy) as f32;
    let pb_w_px = (pb.width * ctx.sx) as f32;
    let pb_h_px = (pb.height * ctx.sy) as f32;

    if grid.show_minor_x
        && (grid.ls_x != LineStyle::None || grid.dash_x.is_some())
        && grid.alpha_x > 0.0
        && grid.lw_x > 0.0
    {
        let grid_alpha = (grid.color_x.a * grid.alpha_x).clamp(0.0, 1.0);
        let minor_alpha = (grid_alpha * 0.45).clamp(0.0, 1.0);
        let minor_lw = (grid.lw_x * 0.75).max(0.25);
        if minor_alpha > 0.0 {
            let mut mpb = PathBuilder::new();
            let mut has_minor = false;
            for &mv in &al.x_ticks.minor {
                let x_pt = mapper.map_x_pt(mv);
                if x_pt.is_finite() && x_pt >= pb.x - 0.5 && x_pt <= pb.right() + 0.5 {
                    let px = (x_pt * ctx.sx) as f32;
                    mpb.move_to(px, pb_y_px);
                    mpb.line_to(px, pb_y_px + pb_h_px);
                    has_minor = true;
                }
            }
            if has_minor {
                stroke_grid_lines(
                    pixmap,
                    mpb,
                    GridLineStyle {
                        color: grid.color_x,
                        alpha: minor_alpha,
                        lw_pt: minor_lw,
                        ls: grid.ls_x,
                        dash_pattern: grid.dash_x.as_deref(),
                        dash_offset: grid.dash_off_x,
                    },
                    ctx.scale,
                    clip_mask,
                );
            }
        }
    }

    if grid.show_minor_y
        && (grid.ls_y != LineStyle::None || grid.dash_y.is_some())
        && grid.alpha_y > 0.0
        && grid.lw_y > 0.0
    {
        let grid_alpha = (grid.color_y.a * grid.alpha_y).clamp(0.0, 1.0);
        let minor_alpha = (grid_alpha * 0.45).clamp(0.0, 1.0);
        let minor_lw = (grid.lw_y * 0.75).max(0.25);
        if minor_alpha > 0.0 {
            let mut mpb = PathBuilder::new();
            let mut has_minor = false;
            for &mv in &al.y_ticks.minor {
                let y_pt = mapper.map_y_pt(mv);
                if y_pt.is_finite() && y_pt >= pb.y - 0.5 && y_pt <= pb.bottom() + 0.5 {
                    let py = (y_pt * ctx.sy) as f32;
                    mpb.move_to(pb_x_px, py);
                    mpb.line_to(pb_x_px + pb_w_px, py);
                    has_minor = true;
                }
            }
            if has_minor {
                stroke_grid_lines(
                    pixmap,
                    mpb,
                    GridLineStyle {
                        color: grid.color_y,
                        alpha: minor_alpha,
                        lw_pt: minor_lw,
                        ls: grid.ls_y,
                        dash_pattern: grid.dash_y.as_deref(),
                        dash_offset: grid.dash_off_y,
                    },
                    ctx.scale,
                    clip_mask,
                );
            }
        }
    }

    if grid.show_x
        && (grid.ls_x != LineStyle::None || grid.dash_x.is_some())
        && grid.alpha_x > 0.0
        && grid.lw_x > 0.0
    {
        let grid_alpha = (grid.color_x.a * grid.alpha_x).clamp(0.0, 1.0);
        if grid_alpha > 0.0 {
            let mut gpb = PathBuilder::new();
            let mut has_major = false;
            for t in &al.x_ticks.major {
                let x_pt = mapper.map_x_pt(t.value);
                if x_pt.is_finite() && x_pt >= pb.x - 0.5 && x_pt <= pb.right() + 0.5 {
                    let px = (x_pt * ctx.sx) as f32;
                    gpb.move_to(px, pb_y_px);
                    gpb.line_to(px, pb_y_px + pb_h_px);
                    has_major = true;
                }
            }
            if has_major {
                stroke_grid_lines(
                    pixmap,
                    gpb,
                    GridLineStyle {
                        color: grid.color_x,
                        alpha: grid_alpha,
                        lw_pt: grid.lw_x,
                        ls: grid.ls_x,
                        dash_pattern: grid.dash_x.as_deref(),
                        dash_offset: grid.dash_off_x,
                    },
                    ctx.scale,
                    clip_mask,
                );
            }
        }
    }

    if grid.show_y
        && (grid.ls_y != LineStyle::None || grid.dash_y.is_some())
        && grid.alpha_y > 0.0
        && grid.lw_y > 0.0
    {
        let grid_alpha = (grid.color_y.a * grid.alpha_y).clamp(0.0, 1.0);
        if grid_alpha > 0.0 {
            let mut gpb = PathBuilder::new();
            let mut has_major = false;
            for t in &al.y_ticks.major {
                let y_pt = mapper.map_y_pt(t.value);
                if y_pt.is_finite() && y_pt >= pb.y - 0.5 && y_pt <= pb.bottom() + 0.5 {
                    let py = (y_pt * ctx.sy) as f32;
                    gpb.move_to(pb_x_px, py);
                    gpb.line_to(pb_x_px + pb_w_px, py);
                    has_major = true;
                }
            }
            if has_major {
                stroke_grid_lines(
                    pixmap,
                    gpb,
                    GridLineStyle {
                        color: grid.color_y,
                        alpha: grid_alpha,
                        lw_pt: grid.lw_y,
                        ls: grid.ls_y,
                        dash_pattern: grid.dash_y.as_deref(),
                        dash_offset: grid.dash_off_y,
                    },
                    ctx.scale,
                    clip_mask,
                );
            }
        }
    }
}
