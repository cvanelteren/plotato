//! Direct CPU rasterization of reference lines/spans, shape patches, and annotations.

use plotato_core::marks::try_lower_patch;
use plotato_core::{AnnotationSpec, AxesSpec, FigureSpec, PatchSpec};
use plotato_layout::AxesLayout;
use plotato_style::{
    DEFAULT_LINESPACING, FontWeight, HatchPattern, TextAlign, measure_text_size_for_mode_styled,
    valign_center_y_with_linespacing,
};
use resvg::tiny_skia::{FillRule, Mask, Pixmap, Stroke, Transform};

use crate::WgpuError;
use crate::text::TextLabel;

use super::primitives::{
    DirectMapper, build_rounded_rect_path, flush_labels_to_pixmap, series_zorder, solid_paint,
};
use super::series_1d::{is_bg_raster_series, render_single_series_direct};
use super::sink::CpuSink;
use super::{ClipCtx, RenderCtx};

fn render_single_ref_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip_mask: &Mask,
) {
    let ref_ctx = RenderCtx {
        dpi: 96.0,
        font_stack: "",
        decimate_lines: false,
        ..*ctx
    };
    let clip = ClipCtx {
        box_px: (0.0, 0.0, 0.0, 0.0),
        mask: clip_mask,
    };
    let mut sink = CpuSink::new(pixmap, mapper, &ref_ctx, clip);
    try_lower_patch(patch, HatchPattern::None, ctx.theme, &mut sink);
}

fn render_single_shape_patch_direct(
    pixmap: &mut Pixmap,
    patch: &PatchSpec,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    let shape_ctx = RenderCtx {
        decimate_lines: false,
        ..*ctx
    };
    let clip = ClipCtx {
        box_px: (0.0, 0.0, 0.0, 0.0),
        mask: clip_mask,
    };
    let mut sink = CpuSink::new(pixmap, mapper, &shape_ctx, clip);
    try_lower_patch(patch, HatchPattern::None, ctx.theme, &mut sink);
    sink.take_error()
}

fn render_shape_patches_direct(
    pixmap: &mut Pixmap,
    patches: &[PatchSpec],
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip_mask: &Mask,
) -> Result<(), WgpuError> {
    for patch in patches {
        if patch.zorder().is_some() || patch.is_reference() {
            continue;
        }
        render_single_shape_patch_direct(pixmap, patch, mapper, ctx, clip_mask)?;
    }
    Ok(())
}

pub(super) fn render_axes_series_and_patches_direct_with_grid<F>(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip: ClipCtx<'_>,
    mut mid_grid: Option<F>,
) -> Result<(), WgpuError>
where
    F: FnMut(&mut Pixmap),
{
    let max_bg_raster_z = ax
        .series
        .iter()
        .filter(|s| is_bg_raster_series(s) && series_zorder(s) <= 1)
        .map(series_zorder)
        .max();

    // 1. Default-zorder reference patches drawn behind series (unless bg raster promotes HLine/VLine)
    for patch in &ax.patches {
        if patch.zorder().is_some() {
            continue;
        }
        let draw_underlay = if max_bg_raster_z.is_some() {
            matches!(patch, PatchSpec::HSpan { .. } | PatchSpec::VSpan { .. })
        } else {
            patch.is_reference()
        };
        if draw_underlay {
            render_single_ref_patch_direct(pixmap, patch, mapper, ctx, clip.mask);
        }
    }

    // 2. Interleaved series + explicit-zorder ref/shape patches (+ bg-raster default HLine/VLine)
    let mut items: Vec<(i32, u8, usize)> =
        Vec::with_capacity(ax.series.len() + ax.patches.len() + 1);
    for (i, s) in ax.series.iter().enumerate() {
        items.push((series_zorder(s), 1, i));
    }
    for (j, patch) in ax.patches.iter().enumerate() {
        if let Some(z) = patch.zorder() {
            let kind = if patch.is_reference() { 0 } else { 3 };
            items.push((z, kind, j));
        } else if let Some(bg_z) = max_bg_raster_z
            && matches!(patch, PatchSpec::HLine { .. } | PatchSpec::VLine { .. })
        {
            items.push((bg_z, 2, j));
        }
    }
    if mid_grid.is_some() {
        items.push((1, 4, 0));
    }
    items.sort_by_key(|&(z, kind, _)| (z, kind));

    for (_, kind, idx) in items {
        match kind {
            1 => {
                if let Some((display_list, _)) = ax.series[idx].as_unclipped_display_list() {
                    super::display_list::paint_display_list_unclipped(
                        pixmap,
                        display_list,
                        ax.config.hatch,
                        mapper,
                        ctx,
                    )?;
                } else {
                    render_single_series_direct(
                        pixmap,
                        spec,
                        &ax.series[idx],
                        ax.config.hatch,
                        mapper,
                        ctx,
                        clip,
                    )?;
                }
            }
            4 => {
                if let Some(ref mut f) = mid_grid {
                    f(pixmap);
                }
            }
            3 => {
                render_single_shape_patch_direct(pixmap, &ax.patches[idx], mapper, ctx, clip.mask)?;
            }
            _ => {
                render_single_ref_patch_direct(pixmap, &ax.patches[idx], mapper, ctx, clip.mask);
            }
        }
    }

    // 3. Default-zorder shape patches drawn on top of series
    render_shape_patches_direct(pixmap, &ax.patches, mapper, ctx, clip.mask)?;
    Ok(())
}

pub(super) fn render_axes_series_and_patches_direct(
    pixmap: &mut Pixmap,
    spec: &FigureSpec,
    ax: &AxesSpec,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
    clip: ClipCtx<'_>,
) -> Result<(), WgpuError> {
    render_axes_series_and_patches_direct_with_grid(
        pixmap,
        spec,
        ax,
        mapper,
        ctx,
        clip,
        None::<fn(&mut Pixmap)>,
    )
}

pub(super) fn render_single_annotation_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ann: &AnnotationSpec,
    pos: (f64, f64),
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    let (px, py) = pos;
    if ann.text.is_empty() || !px.is_finite() || !py.is_finite() {
        return Ok(());
    }
    let theme = ctx.theme;
    let fs = ann.font_size.unwrap_or(theme.font_size);
    let col = ann.color.unwrap_or(theme.label_color);
    let rot = if ann.rotation_deg.abs() > 1e-6 && ann.rotation_deg.is_finite() {
        ann.rotation_deg
    } else {
        0.0
    };
    let n_lines = ann.text.split('\n').count().max(1);
    let ls = ann
        .linespacing
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(DEFAULT_LINESPACING);
    let cy = valign_center_y_with_linespacing(py, ann.valign, fs, n_lines, ls);
    let theme_font_stack = theme.font_family_stack();

    if ann.bbox_facecolor.is_some() || ann.bbox_edgecolor.is_some() {
        // Flush earlier labels onto pixmap so opaque/semi-transparent annotation boxes
        // strictly occlude previously painted text in painter's order.
        flush_labels_to_pixmap(pixmap, labels, ctx.dpi, ctx.font_stack)?;

        let eff_family = ann
            .font_family
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(theme_font_stack.as_ref());
        let (tw, th) = measure_text_size_for_mode_styled(
            &ann.text,
            fs,
            matches!(ann.font_weight, FontWeight::Bold),
            ann.italic,
            ls,
            eff_family,
            crate::text::active_wgpu_text_mode().into(),
        );
        let pad = if ann.bbox_pad.is_finite() && ann.bbox_pad >= 0.0 {
            ann.bbox_pad
        } else {
            0.0
        };
        let rx = match ann.align {
            TextAlign::Left => px - pad,
            TextAlign::Center => px - 0.5 * tw - pad,
            TextAlign::Right => px - tw - pad,
        };
        let ry = cy - 0.5 * th - pad;
        let rw = tw + 2.0 * pad;
        let rh = th + 2.0 * pad;
        let corner_r_pt = match ann.bbox_radius_pt.filter(|v| v.is_finite() && *v >= 0.0) {
            None => 1.5_f64.min(0.5 * rw.min(rh)),
            Some(r) => r.min(0.5 * rw.min(rh)),
        };
        if let Some(path) = build_rounded_rect_path(
            (rx * ctx.sx) as f32,
            (ry * ctx.sy) as f32,
            (rw * ctx.sx) as f32,
            (rh * ctx.sy) as f32,
            (corner_r_pt as f32) * ctx.scale,
        ) {
            let ts = if rot != 0.0 {
                Transform::from_rotate_at(rot as f32, (px * ctx.sx) as f32, (py * ctx.sy) as f32)
            } else {
                Transform::identity()
            };
            if let Some(fc) = ann.bbox_facecolor
                && fc.a > 0.0
            {
                let paint = solid_paint(fc, 1.0, true);
                pixmap.fill_path(&path, &paint, FillRule::Winding, ts, None);
            }
            let bbox_lw = ann
                .bbox_linewidth
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or_else(|| theme.axes_linewidth.max(0.6));
            if let Some(ec) = ann.bbox_edgecolor
                && ec.a > 0.0
                && bbox_lw > 0.0
            {
                let paint = solid_paint(ec, 1.0, true);
                let stroke = Stroke {
                    width: (bbox_lw as f32) * ctx.scale,
                    ..Stroke::default()
                };
                pixmap.stroke_path(&path, &paint, &stroke, ts, None);
            }
        }
    }

    // Rotate both plain text and rich mathtext around the exact same anchor pivot (px, py)
    // as the bbox so rotated non-center-valign labels stay strictly inside their box.
    let (label_x, label_y) = if rot != 0.0 && (cy - py).abs() > 1e-6 {
        let (sin_t, cos_t) = rot.to_radians().sin_cos();
        let dy = cy - py;
        (px - dy * sin_t, py + dy * cos_t)
    } else {
        (px, cy)
    };

    labels.push(TextLabel {
        text: ann.text.clone(),
        x_pt: label_x,
        y_pt: label_y,
        font_size_pt: fs,
        weight: ann.font_weight,
        color: col,
        align: ann.align,
        rotation_deg: rot,
        border_color: ann.border_color,
        border_width_pt: if ann.border_width.is_finite() && ann.border_width > 0.0 {
            ann.border_width
        } else {
            0.0
        },
        bbox: None,
        linespacing: ann.linespacing,
        italic: ann.italic,
        font_family: ann.font_family.clone(),
    });
    Ok(())
}

pub(super) fn render_axes_annotations_direct(
    pixmap: &mut Pixmap,
    labels: &mut Vec<TextLabel>,
    ax: &AxesSpec,
    al: &AxesLayout,
    mapper: &DirectMapper<'_>,
    ctx: &RenderCtx<'_>,
) -> Result<(), WgpuError> {
    if ax.annotations.is_empty() {
        return Ok(());
    }
    for ann in &ax.annotations {
        let pos = if ann.in_axes_fraction {
            Some((
                al.plot_box.x + ann.x * al.plot_box.width,
                al.plot_box.y + (1.0 - ann.y) * al.plot_box.height,
            ))
        } else {
            mapper.map_point_pt(ann.x, ann.y)
        };
        if let Some(pt) = pos {
            render_single_annotation_direct(pixmap, labels, ann, pt, ctx)?;
        }
    }
    Ok(())
}
