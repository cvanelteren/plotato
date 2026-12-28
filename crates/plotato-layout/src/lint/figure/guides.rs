use super::super::*;
use super::FigureLintCtx;

pub(super) fn check_colorbar_guides(
    ctx: &FigureLintCtx<'_>,
    axes_by_id: &HashMap<usize, (usize, &AxesSpec)>,
    flagged_cmaps: &mut HashSet<(Option<usize>, String)>,
    findings: &mut Vec<CheckFinding>,
) -> Vec<bool> {
    let mode = ctx.spec.text_mode;
    let mut cb_is_inset: Vec<bool> = Vec::new();
    for g in &ctx.spec.guides {
        if let GuideSpec::Colorbar {
            target,
            colormap,
            inset,
            ..
        } = g
        {
            cb_is_inset.push(inset.is_some());
            if ctx.opts.cvd && is_risky_rainbow_colormap(colormap) {
                let ax_idx = match target {
                    GuideTarget::Axes(id) => axes_by_id.get(id).map(|&(idx, _)| idx),
                    _ => None,
                };
                let key = (ax_idx, colormap.to_ascii_lowercase());
                if flagged_cmaps.insert(key) {
                    findings.push(CheckFinding {
                        code: "cvd_colormap_risk".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "Colorbar uses non-colorblind-safe rainbow/red-green colormap {colormap:?}."
                        ),
                        axes_index: ax_idx,
                        element: Some("colorbar.colormap".to_string()),
                        metric: Some(json!({ "colormap": colormap })),
                        suggestion: Some(
                            "Replace with a perceptually uniform, CVD-safe colormap such as 'Viridis', 'Cividis', 'Batlow', or 'Plasma'."
                                .to_string(),
                        ),
                        details: json!({ "colormap": colormap }),
                    });
                }
            }
        }
    }

    for (idx, cb) in ctx.layout.colorbars.iter().enumerate() {
        let cb_rect = cb.frame_rect.unwrap_or(cb.bar_rect);
        check_clip(
            findings,
            ctx.fig_w,
            ctx.fig_h,
            cb_rect,
            format!("colorbar[{idx}]"),
            None,
            false,
        );
        let tick_fs = cb.tick_label_size.unwrap_or(ctx.theme.tick_label_size);
        if !cb.ticks.major.is_empty() {
            check_font(
                findings,
                ctx.min_font_pt,
                tick_fs,
                format!("colorbar[{idx}].tick_labels"),
                None,
            );
            check_contrast(
                findings,
                ctx.opts.min_contrast,
                ctx.theme.tick_color,
                ctx.fig_bg,
                format!("colorbar[{idx}].tick_labels"),
                None,
            );
        }
        if let Some(ref lbl) = cb.label {
            let el = format!("colorbar[{idx}].label");
            check_font(findings, ctx.min_font_pt, lbl.font_size, el.clone(), None);
            check_contrast(
                findings,
                ctx.opts.min_contrast,
                lbl.color,
                ctx.fig_bg,
                el.clone(),
                None,
            );
            check_clip(
                findings,
                ctx.fig_w,
                ctx.fig_h,
                positioned_text_bbox(lbl, ctx.font_stack, mode),
                el,
                None,
                false,
            );
        }
    }
    cb_is_inset
}

pub(super) fn check_legend_guides(
    ctx: &FigureLintCtx<'_>,
    axes_by_id: &HashMap<usize, (usize, &AxesSpec)>,
    qa_boxes: &mut Vec<QaPositionedBox>,
    findings: &mut Vec<CheckFinding>,
) -> Vec<bool> {
    let mode = ctx.spec.text_mode;
    let mut legend_is_outer: Vec<bool> = Vec::new();
    let mut legend_host_bg: Vec<[u8; 3]> = Vec::new();
    let mut legend_target_axes: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    for (g_idx, g) in ctx.spec.guides.iter().enumerate() {
        if let GuideSpec::Legend {
            target,
            loc,
            entries,
            ..
        } = g
        {
            let is_outer = matches!(
                loc,
                LegendLocation::OuterTop
                    | LegendLocation::OuterBottom
                    | LegendLocation::OuterLeft
                    | LegendLocation::OuterRight
            );
            legend_is_outer.push(is_outer);
            let target_ids = match target {
                GuideTarget::Axes(id) => (axes_by_id.get(id).map(|&(idx, _)| idx), Some(*id)),
                _ => (None, None),
            };
            legend_target_axes.push(target_ids);
            let host_bg = match target {
                GuideTarget::Axes(id) if !is_outer => axes_by_id
                    .get(id)
                    .map(|&(_, ax)| {
                        composite_over(
                            ax.config.facecolor.unwrap_or(ctx.theme.axes_facecolor),
                            ctx.fig_bg,
                        )
                    })
                    .unwrap_or(ctx.fig_bg),
                _ => ctx.fig_bg,
            };
            legend_host_bg.push(host_bg);

            let mut seen = HashSet::new();
            let mut dupes = Vec::new();
            for entry in entries {
                if !entry.label.trim().is_empty() && !seen.insert(entry.label.as_str()) {
                    dupes.push(entry.label.clone());
                }
            }
            if !dupes.is_empty() {
                findings.push(CheckFinding {
                    code: "legend_duplicate_or_unlabeled".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Legend[{g_idx}] contains duplicate label(s): {}.",
                        dupes.join(", ")
                    ),
                    axes_index: target_ids.0,
                    element: Some(format!("legend[{g_idx}]")),
                    metric: Some(json!({ "duplicate_count": dupes.len() })),
                    suggestion: Some(
                        "Deduplicate legend labels or prefix auxiliary series labels with '_'."
                            .to_string(),
                    ),
                    details: json!({
                        "reason": "duplicate_labels",
                        "duplicates": dupes,
                    }),
                });
            }
        }
    }

    for (idx, leg) in ctx.layout.legends.iter().enumerate() {
        let el_name = format!("legend[{idx}]");
        check_clip(
            findings,
            ctx.fig_w,
            ctx.fig_h,
            leg.box_rect,
            el_name.clone(),
            None,
            false,
        );
        let (leg_ax_idx, leg_ax_id) = legend_target_axes.get(idx).copied().unwrap_or((None, None));
        qa_boxes.push(QaPositionedBox {
            label: el_name,
            rect: leg.box_rect,
            axes_index: leg_ax_idx,
            axes_id: leg_ax_id,
            kind: QaBoxKind::Legend,
        });
        let host_bg = legend_host_bg.get(idx).copied().unwrap_or(ctx.fig_bg);
        let leg_bg = if leg.frameon {
            let fc = Color::rgba(
                leg.facecolor.r,
                leg.facecolor.g,
                leg.facecolor.b,
                leg.facecolor.a * leg.framealpha,
            );
            composite_over(fc, host_bg)
        } else {
            host_bg
        };
        if !leg.items.is_empty() {
            check_font(
                findings,
                ctx.min_font_pt,
                leg.fontsize,
                format!("legend[{idx}]"),
                None,
            );
            let mut seen_colors: Vec<Color> = Vec::new();
            for item in &leg.items {
                let c = item
                    .text_color
                    .or(item.entry.text_color)
                    .or(leg.label_color)
                    .unwrap_or(ctx.theme.label_color);
                if !seen_colors.contains(&c) {
                    seen_colors.push(c);
                }
            }
            for c in seen_colors {
                check_contrast(
                    findings,
                    ctx.opts.min_contrast,
                    c,
                    leg_bg,
                    format!("legend[{idx}]"),
                    None,
                );
            }
            for item in &leg.items {
                if !item.entry.label.is_empty() {
                    let (lw, lh) = measure_text_for_mode(
                        &item.entry.label,
                        leg.fontsize,
                        false,
                        ctx.font_stack,
                        mode,
                    );
                    let item_rect = Rect::new(item.label_x, item.label_y - 0.5 * lh, lw, lh);
                    if rect_canvas_escape(item_rect, ctx.fig_w, ctx.fig_h) > 2.5 {
                        check_clip(
                            findings,
                            ctx.fig_w,
                            ctx.fig_h,
                            item_rect,
                            format!("legend[{idx}].item"),
                            None,
                            false,
                        );
                        break;
                    }
                }
            }
        }
        if let Some(ref lt) = leg.title {
            let el = format!("legend[{idx}].title");
            check_font(findings, ctx.min_font_pt, lt.font_size, el.clone(), None);
            check_contrast(
                findings,
                ctx.opts.min_contrast,
                lt.color,
                leg_bg,
                el.clone(),
                None,
            );
            check_clip(
                findings,
                ctx.fig_w,
                ctx.fig_h,
                positioned_text_bbox(lt, ctx.font_stack, mode),
                el,
                None,
                false,
            );
        }
    }
    legend_is_outer
}

pub(super) fn check_panel_and_guide_overlaps(
    layout: &LayoutResult,
    cb_is_inset: &[bool],
    legend_is_outer: &[bool],
    findings: &mut Vec<CheckFinding>,
) {
    for i in 0..layout.axes.len() {
        for j in (i + 1)..layout.axes.len() {
            let area = rect_intersection_area(layout.axes[i].plot_box, layout.axes[j].plot_box);
            if area > 4.0 {
                let rounded_area = (area * 10.0).round() / 10.0;
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "Subplot axes[{i}] and axes[{j}] plot areas overlap by {area:.1} pt^2."
                    ),
                    axes_index: Some(i),
                    element: Some(format!("axes[{i}] / axes[{j}]")),
                    metric: Some(json!({ "overlap_area_pt2": rounded_area })),
                    suggestion: Some(
                        "Increase subplot spacing (`wspace`/`hspace`) or figure size.".to_string(),
                    ),
                    details: json!({
                        "axes_indices": [i, j],
                        "overlap_area_pt2": rounded_area,
                    }),
                });
            }
        }
    }

    for (ci, cb) in layout.colorbars.iter().enumerate() {
        if cb_is_inset.get(ci).copied().unwrap_or(false) {
            continue;
        }
        for (ai, ax_l) in layout.axes.iter().enumerate() {
            let area = rect_intersection_area(cb.bar_rect, ax_l.plot_box);
            if area > 4.0 {
                let rounded_area = (area * 10.0).round() / 10.0;
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "Colorbar[{ci}] overlaps axes[{ai}] plot area by {area:.1} pt^2."
                    ),
                    axes_index: Some(ai),
                    element: Some(format!("colorbar[{ci}] / axes[{ai}]")),
                    metric: Some(json!({ "overlap_area_pt2": rounded_area })),
                    suggestion: Some(
                        "Increase figure width/height or colorbar padding.".to_string(),
                    ),
                    details: json!({
                        "elements": [format!("colorbar[{ci}]"), format!("axes[{ai}]")],
                        "overlap_area_pt2": rounded_area,
                    }),
                });
            }
        }
    }

    for (li, leg) in layout.legends.iter().enumerate() {
        if !legend_is_outer.get(li).copied().unwrap_or(false) {
            continue;
        }
        for (ai, ax_l) in layout.axes.iter().enumerate() {
            let area = rect_intersection_area(leg.box_rect, ax_l.plot_box);
            if area > 4.0 {
                let rounded_area = (area * 10.0).round() / 10.0;
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "Outer legend[{li}] overlaps axes[{ai}] plot area by {area:.1} pt^2."
                    ),
                    axes_index: Some(ai),
                    element: Some(format!("legend[{li}] / axes[{ai}]")),
                    metric: Some(json!({ "overlap_area_pt2": rounded_area })),
                    suggestion: Some(
                        "Increase figure margins or reduce legend columns.".to_string(),
                    ),
                    details: json!({
                        "elements": [format!("legend[{li}]"), format!("axes[{ai}]")],
                        "overlap_area_pt2": rounded_area,
                    }),
                });
            }
        }
    }

    let mut guide_rects: Vec<(String, Rect)> = Vec::new();
    for (li, leg) in layout.legends.iter().enumerate() {
        guide_rects.push((format!("legend[{li}]"), leg.box_rect));
    }
    for (ci, cb) in layout.colorbars.iter().enumerate() {
        guide_rects.push((
            format!("colorbar[{ci}]"),
            cb.frame_rect.unwrap_or(cb.bar_rect),
        ));
    }
    for i in 0..guide_rects.len() {
        for j in (i + 1)..guide_rects.len() {
            let area = rect_intersection_area(guide_rects[i].1, guide_rects[j].1);
            if area > 4.0 {
                let rounded_area = (area * 10.0).round() / 10.0;
                findings.push(CheckFinding {
                    code: "panel_overlap".to_string(),
                    severity: CheckSeverity::Error,
                    category: "layout".to_string(),
                    message: format!(
                        "{} and {} overlap by {area:.1} pt^2.",
                        guide_rects[i].0, guide_rects[j].0
                    ),
                    axes_index: None,
                    element: Some(format!("{} / {}", guide_rects[i].0, guide_rects[j].0)),
                    metric: Some(json!({ "overlap_area_pt2": rounded_area })),
                    suggestion: Some(
                        "Place legend and colorbar on different sides or adjust figure size."
                            .to_string(),
                    ),
                    details: json!({
                        "elements": [guide_rects[i].0, guide_rects[j].0],
                        "overlap_area_pt2": rounded_area,
                    }),
                });
            }
        }
    }
}
