use super::super::metadata::is_pie_only_axes;
use super::super::write_escaped_attr;
use super::groups::{
    SvgEdit, annotate_cartesian_static_ticks, compute_axes_limit, find_clip_open_in,
    find_matching_g_end, push_edit, render_per_series_groups,
};
use crate::WasmError;
use crate::hit_test::series_kind_name;
use plotato_core::{AxesProjection, AxesSpec, FigureSpec};
use plotato_layout::{AxesLayout, LayoutResult};
use plotato_style::LineStyle;
use std::fmt::Write as _;

pub(super) struct SvgAnnotateCtx<'a> {
    pub(super) raw_svg: &'a str,
    pub(super) cursor: &'a mut usize,
    pub(super) edits: &'a mut Vec<SvgEdit>,
    pub(super) spec: &'a FigureSpec,
    pub(super) layout: &'a LayoutResult,
}

pub(super) fn annotate_single_axes_svg(
    ctx: &mut SvgAnnotateCtx<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    clip_id: &str,
    next_al: Option<&AxesLayout>,
) -> Result<(), WasmError> {
    let raw_svg = ctx.raw_svg;
    let cursor = &mut *ctx.cursor;
    let edits = &mut *ctx.edits;
    let spec = ctx.spec;
    let layout = ctx.layout;
    let pb = al.plot_box;
    let bg_prefix = format!(
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
        pb.x, pb.y, pb.width, pb.height
    );
    let (ax_start, limit_from) = match raw_svg[*cursor..].find(&bg_prefix) {
        Some(rel_bg) => {
            let pos = *cursor + rel_bg;
            *cursor = pos;
            (pos, pos + bg_prefix.len())
        }
        None => {
            if matches!(
                ax.projection,
                AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. }
            ) {
                (*cursor, *cursor)
            } else {
                return Ok(());
            }
        }
    };

    match &ax.projection {
        AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
            if is_pie_only_axes(ax) {
                return Ok(());
            }

            let limit = compute_axes_limit(
                raw_svg,
                limit_from,
                al,
                next_al,
                !layout.colorbars.is_empty(),
            );
            let bg_end = raw_svg[ax_start..limit]
                .find("/>\n")
                .map(|r| ax_start + r + "/>\n".len())
                .unwrap_or(limit_from);

            let is_wcs = matches!(ax.projection, AxesProjection::Wcs(_));
            let show_grid_x = !is_wcs && ax.config.grid_x.unwrap_or(layout.theme.axes_grid);
            let show_grid_y = !is_wcs && ax.config.grid_y.unwrap_or(layout.theme.axes_grid);
            let has_grid =
                (show_grid_x || show_grid_y || (!is_wcs && (al.grid_minor_x || al.grid_minor_y)))
                    && layout.theme.grid_linestyle != LineStyle::None
                    && layout.theme.grid_alpha > 0.0
                    && layout.theme.grid_linewidth > 0.0;

            if has_grid
                && let Some((g_open_start, g_body)) =
                    find_clip_open_in(raw_svg, *cursor, limit, clip_id, ax.id)
                && let Some(g_end) = find_matching_g_end(raw_svg, g_body)
                && g_end <= limit
            {
                let g_close_end = g_end + "</g>\n".len();
                if !is_wcs {
                    let open_tag = &raw_svg[g_open_start..g_body];
                    let attrs = open_tag.strip_prefix("<g").unwrap_or(">\n");
                    let dyn_open = attrs.strip_suffix(">\n").unwrap_or(attrs);
                    push_edit(
                        edits,
                        g_open_start,
                        g_body,
                        format!("<g data-mp-static-grid=\"{}\"{attrs}", ax.id),
                    );
                    push_edit(
                        edits,
                        g_close_end,
                        g_close_end,
                        format!(
                            "<g class=\"mp-dyn-grid\" data-mp-dyn-grid=\"{}\"{dyn_open}></g>\n",
                            ax.id
                        ),
                    );
                }
                *cursor = g_close_end;
            }

            let has_twin_x = ax.twin_x.is_some() && al.twin_x.is_some();
            let has_twin_y = ax.twin_y.is_some() && al.twin_y.is_some();
            let has_extra_twins = !ax.extra_twins.is_empty() && !al.extra_twins.is_empty();
            let has_content = !ax.series.is_empty()
                || !ax.patches.is_empty()
                || has_twin_x
                || has_twin_y
                || has_extra_twins;
            if has_content
                && let Some((_, s_body_start)) =
                    find_clip_open_in(raw_svg, *cursor, limit, clip_id, ax.id)
                && let Some(s_body_end) = find_matching_g_end(raw_svg, s_body_start)
                && s_body_end <= limit
            {
                let simple_single = ax.series.len() == 1
                    && ax.patches.is_empty()
                    && !has_twin_x
                    && !has_twin_y
                    && !has_extra_twins;
                if simple_single {
                    let kind = series_kind_name(&ax.series[0]);
                    let mut open = String::with_capacity(144);
                    let _ = write!(
                        open,
                        "<g data-mp-zoom-layer=\"{}\">\n<g data-mp-series-ax=\"{}\" data-mp-series-idx=\"0\" data-plotato-axes=\"{}\" data-plotato-series=\"0\" data-plotato-kind=\"{kind}\"",
                        ax.id, ax.id, ax.id
                    );
                    if let Some(lbl) = ax.series[0].label() {
                        open.push_str(" data-mp-label=\"");
                        write_escaped_attr(&mut open, lbl);
                        open.push('"');
                    }
                    open.push_str(">\n");
                    push_edit(edits, s_body_start, s_body_start, open);
                    push_edit(edits, s_body_end, s_body_end, "</g>\n</g>\n".to_string());
                } else if has_extra_twins {
                    push_edit(
                        edits,
                        s_body_start,
                        s_body_start,
                        format!("<g data-mp-zoom-layer=\"{}\">\n", ax.id),
                    );
                    push_edit(edits, s_body_end, s_body_end, "</g>\n".to_string());
                } else {
                    let replacement = render_per_series_groups(spec, layout, ax, al)?;
                    push_edit(edits, s_body_start, s_body_end, replacement);
                }
                *cursor = s_body_end + "</g>\n".len();
            }

            if !is_wcs {
                if *cursor < bg_end {
                    *cursor = bg_end;
                }
                annotate_cartesian_static_ticks(raw_svg, cursor, limit, edits, layout, ax, al);
            }
        }
        AxesProjection::Polar | AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => {
            let limit = compute_axes_limit(
                raw_svg,
                limit_from,
                al,
                next_al,
                !layout.colorbars.is_empty(),
            );
            let suffix = match &ax.projection {
                AxesProjection::Polar => "polar",
                AxesProjection::Taylor { .. } => "taylor",
                _ => "geo",
            };
            let clip_open = format!("<g clip-path=\"url(#{clip_id}-{suffix})\">\n");
            if let Some(rel) = raw_svg[*cursor..limit].find(&clip_open) {
                let body_start = *cursor + rel + clip_open.len();
                if let Some(body_end) = find_matching_g_end(raw_svg, body_start)
                    && body_end <= limit
                {
                    push_edit(
                        edits,
                        body_start,
                        body_start,
                        format!("<g data-mp-zoom-layer=\"{}\">\n", ax.id),
                    );
                    push_edit(edits, body_end, body_end, "</g>\n".to_string());
                    *cursor = body_end + "</g>\n".len();
                }
            }
        }
        AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => {
            let limit = compute_axes_limit(
                raw_svg,
                limit_from,
                al,
                next_al,
                !layout.colorbars.is_empty(),
            );
            let clip_open = format!("<g clip-path=\"url(#{clip_id})\">\n");
            let mut scan_from = ax_start;
            if let Some(rel_c) = raw_svg[ax_start..limit].find(&clip_open) {
                let c_body = ax_start + rel_c + clip_open.len();
                if let Some(c_end) = find_matching_g_end(raw_svg, c_body)
                    && c_end <= limit
                {
                    scan_from = c_end + "</g>\n".len();
                }
            }

            let eff_theme = spec.effective_theme();
            let mut end_candidates: Vec<usize> = Vec::new();
            for ann in &ax.annotations {
                let (px, py) = if ann.in_axes_fraction {
                    (pb.x + ann.x * pb.width, pb.y + (1.0 - ann.y) * pb.height)
                } else {
                    continue;
                };
                let fs = ann.font_size.unwrap_or(eff_theme.font_size);
                let pat = format!("<text x=\"{px:.2}\" y=\"{:.2}\"", py + 0.34 * fs);
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            let extra_labels = [
                al.twin_x.as_ref().and_then(|t| t.label.as_ref()),
                al.twin_y.as_ref().and_then(|t| t.label.as_ref()),
            ];
            for pt in [
                al.title.as_ref(),
                al.abc_label.as_ref(),
                al.xlabel.as_ref(),
                al.ylabel.as_ref(),
            ]
            .into_iter()
            .chain(al.extra_titles.iter().map(Some))
            .chain(extra_labels)
            .chain(al.secondary_axes.iter().map(|s| s.label.as_ref()))
            .flatten()
            {
                if !pt.text.is_empty() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        pt.x,
                        pt.y + 0.34 * pt.font_size
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                }
            }
            if let Some(first_panel) = al.panels.first() {
                let np = first_panel.axes.plot_box;
                let pat = format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    np.x, np.y, np.width, np.height
                );
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            if let Some(first_inset) = al.insets.first() {
                let np = first_inset.axes.plot_box;
                let pat = format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    np.x, np.y, np.width, np.height
                );
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            if let Some(nxt) = next_al {
                let np = nxt.plot_box;
                let pat = format!(
                    "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                    np.x, np.y, np.width, np.height
                );
                if let Some(r) = raw_svg[scan_from..].find(&pat) {
                    end_candidates.push(scan_from + r);
                }
            }
            if let Some(r) = raw_svg[scan_from..].find("fill=\"url(#cb-grad-")
                && let Some(rect_start) = raw_svg[scan_from..scan_from + r].rfind("<rect ")
            {
                end_candidates.push(scan_from + rect_start);
            }
            if let Some(leg0) = layout.legends.first() {
                if leg0.frameon {
                    let pat = format!(
                        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
                        leg0.box_rect.x, leg0.box_rect.y, leg0.box_rect.width, leg0.box_rect.height
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                } else if let Some(lt) = &leg0.title {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        lt.x,
                        lt.y + 0.34 * lt.font_size
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                } else if let Some(item0) = leg0.items.first() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        item0.label_x,
                        item0.label_y + 0.34 * leg0.fontsize
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        let swatch_start = raw_svg[scan_from..scan_from + r]
                            .rfind("</text>\n")
                            .map(|p| scan_from + p + "</text>\n".len())
                            .unwrap_or(scan_from + r);
                        end_candidates.push(swatch_start);
                    }
                }
            }
            for pt in layout.span_labels.iter().chain(layout.suptitle.iter()) {
                if !pt.text.is_empty() {
                    let pat = format!(
                        "<text x=\"{:.2}\" y=\"{:.2}\"",
                        pt.x,
                        pt.y + 0.34 * pt.font_size
                    );
                    if let Some(r) = raw_svg[scan_from..].find(&pat) {
                        end_candidates.push(scan_from + r);
                    }
                }
            }
            if let Some(r) = raw_svg[scan_from..].rfind("</g>\n</svg>") {
                end_candidates.push(scan_from + r);
            }

            if let Some(&ax_3d_end) = end_candidates.iter().min()
                && ax_3d_end > ax_start
            {
                push_edit(
                    edits,
                    ax_start,
                    ax_start,
                    format!("<g data-mp-3d-svg=\"{}\">\n", ax.id),
                );
                push_edit(edits, ax_3d_end, ax_3d_end, "</g>\n".to_string());
                *cursor = ax_3d_end;
            }
        }
    }
    Ok(())
}

pub(super) fn annotate_axes_tree_svg(
    ctx: &mut SvgAnnotateCtx<'_>,
    ax: &AxesSpec,
    al: &AxesLayout,
    clip_id: &str,
    next_al: Option<&AxesLayout>,
) -> Result<(), WasmError> {
    let host_start = *ctx.cursor;
    annotate_single_axes_svg(ctx, ax, al, clip_id, next_al)?;

    for (p_idx, (p_spec, p_layout)) in ax.panels.iter().zip(al.panels.iter()).enumerate() {
        let panel_clip_id = format!("{clip_id}-p{p_idx}");
        let panel_next = al
            .panels
            .get(p_idx + 1)
            .map(|p| p.axes.as_ref())
            .or_else(|| al.insets.first().map(|i| i.axes.as_ref()))
            .or(next_al);
        annotate_axes_tree_svg(
            ctx,
            &p_spec.axes,
            &p_layout.axes,
            &panel_clip_id,
            panel_next,
        )?;
    }

    for (i_idx, (i_spec, i_layout)) in ax.insets.iter().zip(al.insets.iter()).enumerate() {
        let inset_clip_id = format!("{clip_id}-i{i_idx}");
        let pb = i_layout.axes.plot_box;
        let bg_prefix = format!(
            "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\"",
            pb.x, pb.y, pb.width, pb.height
        );
        if ctx.raw_svg[*ctx.cursor..].find(&bg_prefix).is_none()
            && let Some(rel) = ctx.raw_svg[host_start..].find(&bg_prefix)
        {
            *ctx.cursor = host_start + rel;
        }
        let inset_next = al
            .insets
            .get(i_idx + 1)
            .map(|i| i.axes.as_ref())
            .or(next_al);
        annotate_axes_tree_svg(
            ctx,
            &i_spec.axes,
            &i_layout.axes,
            &inset_clip_id,
            inset_next,
        )?;
    }

    Ok(())
}
