use super::super::series::resolve_annotation_backdrop;
use super::super::*;
use super::AxesLintCtx;

pub(super) fn lint_axes_chrome_and_annotations(
    ctx: &AxesLintCtx<'_>,
    qa_boxes: &mut Vec<QaPositionedBox>,
    findings: &mut Vec<CheckFinding>,
) -> (bool, bool, f64, f64) {
    let AxesLintCtx {
        spec,
        ax_spec,
        ax_l,
        ax_idx,
        prefix,
        fig_bg,
        ax_bg,
        fig_w,
        fig_h,
        min_font_pt,
        font_stack,
        opts,
        theme,
        ..
    } = *ctx;
    let mode = spec.text_mode;
    // Rule 8: plot_box canvas clipping
    check_clip(
        findings,
        fig_w,
        fig_h,
        ax_l.plot_box,
        format!("{prefix}.plot_box"),
        Some(ax_idx),
        true,
    );

    // Rule 3, 4, 8 on title / extra_titles / abc / xlabel / ylabel
    if let Some(ref title) = ax_l.title {
        let el = format!("{prefix}.title");
        check_font(
            findings,
            min_font_pt,
            title.font_size,
            el.clone(),
            Some(ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            title.color,
            fig_bg,
            el.clone(),
            Some(ax_idx),
        );
        let bbox = positioned_text_bbox(title, font_stack, mode);
        check_clip(
            findings,
            fig_w,
            fig_h,
            bbox,
            el.clone(),
            Some(ax_idx),
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: el,
            rect: bbox,
            axes_index: Some(ax_idx),
            axes_id: Some(ax_spec.id),
            kind: QaBoxKind::Title,
        });
    }
    for (ti, extra) in ax_l.extra_titles.iter().enumerate() {
        let el = format!("{prefix}.extra_title[{ti}]");
        check_font(
            findings,
            min_font_pt,
            extra.font_size,
            el.clone(),
            Some(ax_idx),
        );
        let bg = if extra.y >= ax_l.plot_box.y && extra.y <= ax_l.plot_box.bottom() {
            ax_bg
        } else {
            fig_bg
        };
        check_contrast(
            findings,
            opts.min_contrast,
            extra.color,
            bg,
            el.clone(),
            Some(ax_idx),
        );
        let bbox = positioned_text_bbox(extra, font_stack, mode);
        check_clip(
            findings,
            fig_w,
            fig_h,
            bbox,
            el.clone(),
            Some(ax_idx),
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: el,
            rect: bbox,
            axes_index: Some(ax_idx),
            axes_id: Some(ax_spec.id),
            kind: QaBoxKind::ExtraTitle,
        });
    }
    if let Some(ref abc) = ax_l.abc_label {
        let el = format!("{prefix}.abc");
        check_font(
            findings,
            min_font_pt,
            abc.font_size,
            el.clone(),
            Some(ax_idx),
        );
        let bg = if abc.y >= ax_l.plot_box.y && abc.y <= ax_l.plot_box.bottom() {
            ax_bg
        } else {
            fig_bg
        };
        check_contrast(
            findings,
            opts.min_contrast,
            abc.color,
            bg,
            el.clone(),
            Some(ax_idx),
        );
        let bbox = positioned_text_bbox(abc, font_stack, mode);
        check_clip(
            findings,
            fig_w,
            fig_h,
            bbox,
            el.clone(),
            Some(ax_idx),
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: el,
            rect: bbox,
            axes_index: Some(ax_idx),
            axes_id: Some(ax_spec.id),
            kind: QaBoxKind::AbcLabel,
        });
    }
    if let Some(ref xl) = ax_l.xlabel {
        let el = format!("{prefix}.xlabel");
        check_font(
            findings,
            min_font_pt,
            xl.font_size,
            el.clone(),
            Some(ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            xl.color,
            fig_bg,
            el.clone(),
            Some(ax_idx),
        );
        let bbox = positioned_text_bbox(xl, font_stack, mode);
        check_clip(
            findings,
            fig_w,
            fig_h,
            bbox,
            el.clone(),
            Some(ax_idx),
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: el,
            rect: bbox,
            axes_index: Some(ax_idx),
            axes_id: Some(ax_spec.id),
            kind: QaBoxKind::AxisLabel,
        });
    }
    if let Some(ref yl) = ax_l.ylabel {
        let el = format!("{prefix}.ylabel");
        check_font(
            findings,
            min_font_pt,
            yl.font_size,
            el.clone(),
            Some(ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            yl.color,
            fig_bg,
            el.clone(),
            Some(ax_idx),
        );
        let bbox = positioned_text_bbox(yl, font_stack, mode);
        check_clip(
            findings,
            fig_w,
            fig_h,
            bbox,
            el.clone(),
            Some(ax_idx),
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: el,
            rect: bbox,
            axes_index: Some(ax_idx),
            axes_id: Some(ax_spec.id),
            kind: QaBoxKind::AxisLabel,
        });
    }

    // Tick label font sizes & contrast (only when ticks are shown and non-empty)
    let tick_fs_x = ax_l.tick_label_size_x.unwrap_or(theme.tick_label_size);
    let tick_fs_y = ax_l.tick_label_size_y.unwrap_or(theme.tick_label_size);
    let x_ticks_visible = ax_l.show_x_ticklabels
        && ax_l.xtick_label_loc != Some(TickLoc::Neither)
        && !ax_l.x_ticks.major.is_empty();
    let y_ticks_visible = ax_l.show_y_ticklabels
        && ax_l.ytick_label_loc != Some(TickLoc::Neither)
        && !ax_l.y_ticks.major.is_empty();

    if x_ticks_visible {
        check_font(
            findings,
            min_font_pt,
            tick_fs_x,
            format!("{prefix}.xtick_labels"),
            Some(ax_idx),
        );
        let fg = ax_spec
            .config
            .tick_label_color_x
            .or(ax_spec.config.x_color)
            .unwrap_or(theme.tick_color);
        check_contrast(
            findings,
            opts.min_contrast,
            fg,
            fig_bg,
            format!("{prefix}.xtick_labels"),
            Some(ax_idx),
        );
    }
    if y_ticks_visible {
        check_font(
            findings,
            min_font_pt,
            tick_fs_y,
            format!("{prefix}.ytick_labels"),
            Some(ax_idx),
        );
        let fg = ax_spec
            .config
            .tick_label_color_y
            .or(ax_spec.config.y_color)
            .unwrap_or(theme.tick_color);
        check_contrast(
            findings,
            opts.min_contrast,
            fg,
            fig_bg,
            format!("{prefix}.ytick_labels"),
            Some(ax_idx),
        );
    }

    // Annotations font size, contrast, clipping & bounding-box overlap tracking
    for (ai, ann) in ax_spec.annotations.iter().enumerate() {
        if ann.text.trim().is_empty() {
            continue;
        }
        let el = format!("{prefix}.annotation[{ai}]");
        let fs = ann.font_size.unwrap_or(theme.font_size);
        check_font(findings, min_font_pt, fs, el.clone(), Some(ax_idx));
        let fg = ann.color.unwrap_or(theme.label_color);
        let bg = resolve_annotation_backdrop(
            spec,
            ax_spec,
            ann,
            ax_bg,
            Some((ax_l.x_bounds, ax_l.y_bounds)),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            fg,
            bg,
            el.clone(),
            Some(ax_idx),
        );
        if let Some((px, py)) = map_axes_annotation_point(ann, ax_spec, ax_l) {
            let bbox = annotation_bbox(ann, px, py, theme, font_stack, mode);
            check_clip(
                findings,
                fig_w,
                fig_h,
                bbox,
                el.clone(),
                Some(ax_idx),
                false,
            );
            if ann.clip_on == Some(true) {
                let pb = ax_l.plot_box;
                let pb_escape = (pb.x - bbox.x)
                    .max(pb.y - bbox.y)
                    .max(bbox.right() - pb.right())
                    .max(bbox.bottom() - pb.bottom())
                    .max(0.0);
                if pb_escape > 2.5 && rect_canvas_escape(bbox, fig_w, fig_h) <= 2.5 {
                    let severity = if pb_escape > 8.0 {
                        CheckSeverity::Error
                    } else {
                        CheckSeverity::Warning
                    };
                    let rounded_escape = (pb_escape * 10.0).round() / 10.0;
                    findings.push(CheckFinding {
                        code: "canvas_clipping".to_string(),
                        severity,
                        category: "layout".to_string(),
                        message: format!(
                            "{el} with clip_on=true extends {pb_escape:.1} pt outside the axes plot area."
                        ),
                        axes_index: Some(ax_idx),
                        element: Some(el.clone()),
                        metric: Some(json!({
                            "escape_pt": rounded_escape,
                            "clipped_by": "axes_plot_box",
                        })),
                        suggestion: Some(
                            "Move the annotation inside the axes bounds or set `clip_on=False`."
                                .to_string(),
                        ),
                        details: json!({
                            "element": el,
                            "escape_pt": rounded_escape,
                            "clipped_by": "axes_plot_box",
                        }),
                    });
                }
            }
            qa_boxes.push(QaPositionedBox {
                label: el,
                rect: bbox,
                axes_index: Some(ax_idx),
                axes_id: Some(ax_spec.id),
                kind: QaBoxKind::Annotation,
            });
        }
    }

    (x_ticks_visible, y_ticks_visible, tick_fs_x, tick_fs_y)
}
