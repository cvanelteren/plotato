//! Direct CPU rasterization of 2D Cartesian axes chrome, spines, ticks, grids, and twin axes.

mod grid;
#[cfg(not(target_arch = "wasm32"))]
pub(super) mod parallel;
mod spines;
mod ticks;
mod twins;

use plotato_core::{AxesSpec, FigureSpec};
use plotato_layout::{AxesLayout, PositionedText};
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, TextAlign, measure_text_size_for_mode_styled,
};
use resvg::tiny_skia::{FillRule, Mask, PathBuilder, Pixmap, Rect as SkiaRect, Stroke, Transform};

use crate::WgpuError;
use crate::text::TextLabel;

use super::patches::{
    render_axes_annotations_direct, render_axes_series_and_patches_direct,
    render_axes_series_and_patches_direct_with_grid,
};
use super::primitives::{
    DirectMapper, build_rounded_rect_path, flush_labels_to_pixmap, push_positioned_label,
    solid_paint,
};
use super::{ClipCtx, RenderCtx, is_inside_rect};

pub(super) use plotato_layout::render_geometry::tick_endpoints;

#[derive(Clone, Copy)]
struct LabelBoxStyle {
    bg: Color,
    border: bool,
    bbox: bool,
}

fn push_styled_positioned_label_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    t: &PositionedText,
    style: LabelBoxStyle,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    if t.text.is_empty() {
        return Ok(());
    }
    let theme = ctx.theme;
    if style.bbox {
        flush_labels_to_pixmap(pixmap, labels, ctx.dpi, ctx.font_stack)?;
        let theme_font_stack = theme.font_family_stack();
        let (tw, th) = measure_text_size_for_mode_styled(
            &t.text,
            t.font_size,
            t.weight == FontWeight::Bold,
            false,
            DEFAULT_LINESPACING,
            theme_font_stack.as_ref(),
            crate::text::active_wgpu_text_mode().into(),
        );
        let pad_x = 3.0;
        let pad_y = 1.8;
        let bx = match t.align {
            TextAlign::Left => t.x - pad_x,
            TextAlign::Center => t.x - 0.5 * tw - pad_x,
            TextAlign::Right => t.x - tw - pad_x,
        };
        let by = t.y - 0.5 * th - pad_y;
        let bw = tw + 2.0 * pad_x;
        let bh = th + 2.0 * pad_y;
        if let Some(path) = build_rounded_rect_path(
            (bx * ctx.sx) as f32,
            (by * ctx.sy) as f32,
            (bw * ctx.sx) as f32,
            (bh * ctx.sy) as f32,
            1.5 * ctx.scale,
        ) {
            let paint = solid_paint(style.bg, 0.92, true);
            pixmap.fill_path(
                &path,
                &paint,
                FillRule::Winding,
                Transform::identity(),
                None,
            );
            if theme.axes_edgecolor.a > 0.0 {
                let stroke_paint = solid_paint(theme.axes_edgecolor, 1.0, true);
                let stroke = Stroke {
                    width: 0.5 * ctx.scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &stroke_paint, &stroke, Transform::identity(), None);
            }
        }
    }
    labels.push(TextLabel {
        text: t.text.clone(),
        x_pt: t.x,
        y_pt: t.y,
        font_size_pt: t.font_size,
        weight: t.weight,
        color: t.color,
        align: t.align,
        rotation_deg: t.rotation_deg,
        border_color: if style.border { Some(style.bg) } else { None },
        border_width_pt: if style.border { 2.5 } else { 0.0 },
        bbox: None,
        linespacing: None,
        italic: false,
    });
    Ok(())
}

fn render_axes_titles_and_labels(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    al: &AxesLayout,
    bg: Color,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    if let Some(xlabel) = &al.xlabel {
        push_positioned_label(labels, xlabel);
    }
    if let Some(ylabel) = &al.ylabel {
        push_positioned_label(labels, ylabel);
    }
    let outer_title_style = LabelBoxStyle {
        bg,
        border: al.title_border,
        bbox: al.title_bbox,
    };
    if let Some(title) = &al.title
        && !is_inside_rect(title, pb)
    {
        push_styled_positioned_label_direct(pixmap, labels, title, outer_title_style, ctx)?;
    }
    for t in &al.extra_titles {
        if !is_inside_rect(t, pb) {
            push_styled_positioned_label_direct(pixmap, labels, t, outer_title_style, ctx)?;
        }
    }
    if let Some(abc) = &al.abc_label
        && !is_inside_rect(abc, pb)
    {
        let style = LabelBoxStyle {
            bg,
            border: al.abc_border,
            bbox: al.abc_bbox,
        };
        push_styled_positioned_label_direct(pixmap, labels, abc, style, ctx)?;
    }
    let inner_title_style = LabelBoxStyle {
        bg,
        border: al.title_border || !al.title_bbox,
        bbox: al.title_bbox,
    };
    if let Some(title) = &al.title
        && is_inside_rect(title, pb)
    {
        push_styled_positioned_label_direct(pixmap, labels, title, inner_title_style, ctx)?;
    }
    for t in &al.extra_titles {
        if is_inside_rect(t, pb) {
            push_styled_positioned_label_direct(pixmap, labels, t, inner_title_style, ctx)?;
        }
    }
    if let Some(abc) = &al.abc_label
        && is_inside_rect(abc, pb)
    {
        let style = LabelBoxStyle {
            bg,
            border: true,
            bbox: al.abc_bbox,
        };
        push_styled_positioned_label_direct(pixmap, labels, abc, style, ctx)?;
    }
    Ok(())
}

pub(super) fn render_axes_direct(
    pixmap: &mut Pixmap,
    clip_mask: &mut Mask,
    labels: &mut Vec<TextLabel>,
    spec: &FigureSpec,
    ax: &AxesSpec,
    al: &AxesLayout,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let pb = al.plot_box;
    let pb_x_px = (pb.x * ctx.sx) as f32;
    let pb_y_px = (pb.y * ctx.sy) as f32;
    let pb_w_px = (pb.width * ctx.sx) as f32;
    let pb_h_px = (pb.height * ctx.sy) as f32;
    let clip_box_px = (pb_x_px, pb_y_px, pb_x_px + pb_w_px, pb_y_px + pb_h_px);

    let mapper = DirectMapper::new(
        pb,
        (al.x_bounds, al.y_bounds),
        (&ax.config.xscale, &ax.config.yscale),
        (ax.config.invert_x, ax.config.invert_y),
        &ax.config.color_norm,
        (ctx.sx, ctx.sy),
    );

    // 1. Axes background rect
    let bg = ax.config.facecolor.unwrap_or(ctx.theme.axes_facecolor);
    if ax.config.axis_on
        && ax.config.frame_on
        && bg.a > 0.0
        && let Some(rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px)
    {
        let paint = solid_paint(bg, 1.0, false);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }

    // Build single rectangular clip mask for this axes plot_box (mask enters all-zero;
    // only the touched rectangle is cleared after series/grid drawing completes).
    let mask_w = clip_mask.width() as usize;
    let mask_h = clip_mask.height() as usize;
    let dirty_x0 = (pb_x_px.floor() as isize - 1).clamp(0, mask_w as isize) as usize;
    let dirty_x1 = ((pb_x_px + pb_w_px).ceil() as isize + 1)
        .clamp(dirty_x0 as isize, mask_w as isize) as usize;
    let dirty_y0 = (pb_y_px.floor() as isize - 1).clamp(0, mask_h as isize) as usize;
    let dirty_y1 = ((pb_y_px + pb_h_px).ceil() as isize + 1)
        .clamp(dirty_y0 as isize, mask_h as isize) as usize;
    if let Some(clip_rect) = SkiaRect::from_xywh(pb_x_px, pb_y_px, pb_w_px, pb_h_px) {
        let clip_path = PathBuilder::from_rect(clip_rect);
        clip_mask.fill_path(&clip_path, FillRule::Winding, true, Transform::identity());
    }
    let clip = ClipCtx {
        box_px: clip_box_px,
        mask: clip_mask,
    };

    // 2. Gridlines (minor + major) inside clip_mask
    let grid_spec = grid::resolve_grid_spec(ax, al, ctx.theme);
    let draw_cpu_grid = |pm: &mut Pixmap| {
        grid::draw_axes_grid(pm, al, &mapper, &grid_spec, ctx, clip.mask);
    };

    if ax.config.axisbelow == plotato_core::AxisBelow::Below {
        draw_cpu_grid(pixmap);
    }

    // 3. Host series + patches + twin_x/twin_y/extra_twins series & patches inside clip_mask
    let need_mid_grid =
        ax.config.axisbelow == plotato_core::AxisBelow::Line && grid_spec.any_visible();
    if need_mid_grid {
        render_axes_series_and_patches_direct_with_grid(
            pixmap,
            spec,
            ax,
            &mapper,
            ctx,
            clip,
            Some(&draw_cpu_grid),
        )?;
    } else {
        render_axes_series_and_patches_direct(pixmap, spec, ax, &mapper, ctx, clip)?;
    }
    twins::render_twin_series_and_patches(pixmap, spec, ax, al, ctx, clip)?;

    if ax.config.axisbelow == plotato_core::AxisBelow::Above {
        draw_cpu_grid(pixmap);
    }

    // Restore clip_mask to all-zero by clearing only the columns/rows touched by this axes plot_box.
    let mask_data = clip_mask.data_mut();
    for y in dirty_y0..dirty_y1 {
        let row_off = y * mask_w;
        mask_data[row_off + dirty_x0..row_off + dirty_x1].fill(0);
    }

    // 4. Spines (exact parity with plotato-export-svg, including twin_x/twin_y defaults)
    let spine_geom = spines::resolve_spine_geometry(ax, al, &mapper, ctx.theme);
    spines::render_host_spines(pixmap, ax, al, &spine_geom, ctx);

    // 5. Major & minor ticks + tick labels
    ticks::render_host_ticks_and_labels(pixmap, labels, ax, al, &mapper, &spine_geom, ctx);

    // 6. Twin-X, Twin-Y, and extra_twins spines, ticks, tick labels & axis labels
    let host_spines = twins::HostSpines {
        left: spine_geom.spines.left,
        right: spine_geom.draw_right,
        top: spine_geom.draw_top,
        bottom: spine_geom.spines.bottom,
    };
    twins::render_all_twin_chrome(pixmap, labels, ax, al, host_spines, ctx);

    // 7. Unclipped DisplayList layers (`clip_on == false`) and annotations
    let mut unclipped_dls: Vec<(i32, usize, &plotato_core::DisplayList)> = ax
        .series
        .iter()
        .enumerate()
        .filter_map(|(idx, s)| s.as_unclipped_display_list().map(|(dl, z)| (z, idx, dl)))
        .collect();
    unclipped_dls.sort_by_key(|&(z, idx, _)| (z, idx));
    for (_, _, display_list) in unclipped_dls {
        super::display_list::paint_display_list_unclipped(
            pixmap,
            display_list,
            ax.config.hatch,
            &mapper,
            ctx,
        )?;
    }
    render_axes_annotations_direct(pixmap, labels, ax, al, &mapper, ctx)?;
    twins::render_all_twin_annotations(pixmap, labels, ax, al, ctx)?;

    // 8. Axes labels, outer titles/abc, and inner titles/abc (drawn last on top)
    render_axes_titles_and_labels(pixmap, labels, al, bg, ctx)?;

    Ok(())
}
