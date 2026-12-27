use super::axes::lint_axes_node;
use super::*;

fn should_check_text_pair(a: &QaPositionedBox, b: &QaPositionedBox) -> bool {
    use QaBoxKind::*;
    match (a.kind, b.kind) {
        // Two annotations colliding on the same axes, or two figure-level annotations colliding
        (Annotation, Annotation) => a.axes_id == b.axes_id,
        (FigureAnnotation, FigureAnnotation) => true,
        // Annotation overlapping a legend (either axes-local or figure legend)
        (Annotation, Legend) | (Legend, Annotation) => {
            let (ann, leg) = if a.kind == Annotation { (a, b) } else { (b, a) };
            leg.axes_id.is_none() || leg.axes_id == ann.axes_id
        }
        (FigureAnnotation, Legend) | (Legend, FigureAnnotation) => true,
        // Suptitle overlapping titles, extra titles, span labels, legends, or figure annotations
        (Suptitle, Title | ExtraTitle | SpanLabel | Legend | FigureAnnotation)
        | (Title | ExtraTitle | SpanLabel | Legend | FigureAnnotation, Suptitle) => true,
        // Subplot title / extra titles / abc label collisions on the same axes
        (Title, ExtraTitle | AbcLabel)
        | (ExtraTitle | AbcLabel, Title)
        | (ExtraTitle, ExtraTitle | AbcLabel)
        | (AbcLabel, ExtraTitle) => a.axes_id == b.axes_id,
        // Title or extra title colliding with a legend
        (Title | ExtraTitle, Legend) | (Legend, Title | ExtraTitle) => true,
        // Cross-subplot title / axis-label collisions
        (Title | AxisLabel, Title | AxisLabel) => {
            a.axes_id.is_some() && b.axes_id.is_some() && a.axes_id != b.axes_id
        }
        _ => false,
    }
}

pub(super) fn check_figure_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    opts: &CheckOptions,
    journal_spec: Option<&JournalQaSpec>,
) -> CheckReport {
    let mut findings: Vec<CheckFinding> = Vec::new();
    let mut qa_boxes: Vec<QaPositionedBox> = Vec::new();
    let theme = &layout.theme;
    let font_stack = theme.font_families.join(", ");
    let mode = spec.text_mode;
    let fig_w = layout.figure_width_pt;
    let fig_h = layout.figure_height_pt;

    let min_font_pt = opts
        .min_font_pt
        .unwrap_or_else(|| journal_spec.map_or(DEFAULT_MIN_FONT_PT, |j| j.min_font_pt));

    let fig_bg = if theme.figure_facecolor.a < 0.05 {
        [255, 255, 255]
    } else {
        color_rgb8(theme.figure_facecolor)
    };

    let axes_by_id: HashMap<usize, (usize, &AxesSpec)> = spec
        .axes
        .iter()
        .enumerate()
        .map(|(idx, ax)| (ax.id, (idx, ax)))
        .collect();

    // --- Rule 5: Journal width & height compliance ---
    let fig_width_mm = fig_w / 72.0 * MM_PER_INCH;
    let fig_height_mm = fig_h / 72.0 * MM_PER_INCH;
    if let Some(j) = journal_spec {
        let tol_mm = 3.0;
        let allowed = j.allowed_widths_mm();
        let display = j.display_label();
        let matches_col = allowed.iter().any(|&w| (fig_width_mm - w).abs() <= tol_mm);
        let rounded_w = (fig_width_mm * 10.0).round() / 10.0;
        let rounded_h = (fig_height_mm * 10.0).round() / 10.0;
        if fig_width_mm > j.col2_mm + tol_mm {
            findings.push(CheckFinding {
                code: "journal_width_mismatch".to_string(),
                severity: CheckSeverity::Warning,
                category: "journal".to_string(),
                message: format!(
                    "Figure width ({fig_width_mm:.1} mm) exceeds {} maximum width ({:.1} mm).",
                    display, j.col2_mm
                ),
                axes_index: None,
                element: Some("figure".to_string()),
                metric: Some(json!({
                    "width_mm": rounded_w,
                    "max_width_mm": j.col2_mm,
                })),
                suggestion: Some(format!(
                    "Apply the journal preset (e.g. `fig.apply_journal({:?}, columns=2)`) or reduce figure width to <= {:.1} mm.",
                    j.name, j.col2_mm
                )),
                details: json!({
                    "journal": j.name,
                    "width_mm": rounded_w,
                    "allowed_widths_mm": allowed,
                    "max_width_mm": j.col2_mm,
                }),
            });
        } else if !matches_col {
            findings.push(CheckFinding {
                code: "journal_width_mismatch".to_string(),
                severity: CheckSeverity::Warning,
                category: "journal".to_string(),
                message: format!(
                    "Figure width ({fig_width_mm:.1} mm) does not match standard {} column widths ({:?} mm).",
                    display, allowed
                ),
                axes_index: None,
                element: Some("figure".to_string()),
                metric: Some(json!({
                    "width_mm": rounded_w,
                    "allowed_widths_mm": allowed,
                })),
                suggestion: Some(format!(
                    "Use `fig.apply_journal({:?}, columns=1)` ({:.1} mm) or `columns=2` ({:.1} mm).",
                    j.name, j.col1_mm, j.col2_mm
                )),
                details: json!({
                    "journal": j.name,
                    "width_mm": rounded_w,
                    "allowed_widths_mm": allowed,
                }),
            });
        }
        if let Some(max_h) = j.max_height_mm
            && fig_height_mm > max_h + tol_mm
        {
            findings.push(CheckFinding {
                code: "journal_height_exceeded".to_string(),
                severity: CheckSeverity::Warning,
                category: "journal".to_string(),
                message: format!(
                    "Figure height ({fig_height_mm:.1} mm) exceeds {} maximum page height ({max_h:.1} mm).",
                    display
                ),
                axes_index: None,
                element: Some("figure".to_string()),
                metric: Some(json!({
                    "height_mm": rounded_h,
                    "max_height_mm": max_h,
                })),
                suggestion: Some(format!(
                    "Reduce figure height or increase subplot aspect ratio so height stays <= {max_h:.1} mm."
                )),
                details: json!({
                    "journal": j.name,
                    "height_mm": rounded_h,
                    "max_height_mm": max_h,
                }),
            });
        }
    }

    // --- Figure-level text: suptitle, span labels & figure annotations ---
    if let Some(ref sup) = layout.suptitle {
        check_font(
            &mut findings,
            min_font_pt,
            sup.font_size,
            "suptitle".to_string(),
            None,
        );
        check_contrast(
            &mut findings,
            opts.min_contrast,
            sup.color,
            fig_bg,
            "suptitle".to_string(),
            None,
        );
        let bbox = positioned_text_bbox(sup, &font_stack, mode);
        check_clip(
            &mut findings,
            fig_w,
            fig_h,
            bbox,
            "suptitle".to_string(),
            None,
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: "suptitle".to_string(),
            rect: bbox,
            axes_index: None,
            axes_id: None,
            kind: QaBoxKind::Suptitle,
        });
    }
    let has_span_x = layout
        .span_labels
        .iter()
        .any(|s| s.rotation_deg.abs() < 45.0 && !s.text.trim().is_empty());
    let has_span_y = layout
        .span_labels
        .iter()
        .any(|s| s.rotation_deg.abs() >= 45.0 && !s.text.trim().is_empty());
    for (idx, span) in layout.span_labels.iter().enumerate() {
        let name = format!("span_label[{idx}]");
        check_font(
            &mut findings,
            min_font_pt,
            span.font_size,
            name.clone(),
            None,
        );
        check_contrast(
            &mut findings,
            opts.min_contrast,
            span.color,
            fig_bg,
            name.clone(),
            None,
        );
        let bbox = positioned_text_bbox(span, &font_stack, mode);
        check_clip(&mut findings, fig_w, fig_h, bbox, name.clone(), None, false);
        qa_boxes.push(QaPositionedBox {
            label: name,
            rect: bbox,
            axes_index: None,
            axes_id: None,
            kind: QaBoxKind::SpanLabel,
        });
    }
    for (idx, ann) in spec.annotations.iter().enumerate() {
        if ann.text.trim().is_empty() || !ann.x.is_finite() || !ann.y.is_finite() {
            continue;
        }
        let name = format!("figure.annotation[{idx}]");
        let fs = ann.font_size.unwrap_or(theme.font_size);
        check_font(&mut findings, min_font_pt, fs, name.clone(), None);
        let fg = ann.color.unwrap_or(theme.label_color);
        let bg = ann
            .bbox_facecolor
            .map(|c| composite_over(c, fig_bg))
            .unwrap_or(fig_bg);
        check_contrast(&mut findings, opts.min_contrast, fg, bg, name.clone(), None);
        let px = ann.x * fig_w;
        let py = (1.0 - ann.y) * fig_h;
        let bbox = annotation_bbox(ann, px, py, theme, &font_stack, mode);
        check_clip(&mut findings, fig_w, fig_h, bbox, name.clone(), None, false);
        qa_boxes.push(QaPositionedBox {
            label: name,
            rect: bbox,
            axes_index: None,
            axes_id: None,
            kind: QaBoxKind::FigureAnnotation,
        });
    }

    // Track per-column/per-row explicit labels for shared grids
    let mut cols_with_xlabel: HashSet<usize> = HashSet::new();
    let mut rows_with_ylabel: HashSet<usize> = HashSet::new();
    for ax in &spec.axes {
        if ax
            .config
            .xlabel
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            for c in ax.cell.col..(ax.cell.col + ax.cell.colspan) {
                cols_with_xlabel.insert(c);
            }
        }
        if ax
            .config
            .ylabel
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            for r in ax.cell.row..(ax.cell.row + ax.cell.rowspan) {
                rows_with_ylabel.insert(r);
            }
        }
    }

    let mut flagged_cmaps: HashSet<(Option<usize>, String)> = HashSet::new();
    let mut total_series = 0usize;

    // --- Per-axes checks (recursive across twins, panels, and insets) ---
    for ax_l in &layout.axes {
        let Some(&(ax_idx, ax_spec)) = axes_by_id.get(&ax_l.axes_id) else {
            continue;
        };
        lint_axes_node(
            spec,
            ax_spec,
            ax_l,
            ax_idx,
            &format!("axes[{ax_idx}]"),
            true,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            &font_stack,
            opts,
            theme,
            has_span_x,
            has_span_y,
            &cols_with_xlabel,
            &rows_with_ylabel,
            &mut flagged_cmaps,
            &mut total_series,
            &mut qa_boxes,
            &mut findings,
        );
    }

    // --- Colorbar guides (colormap risk, font size, contrast, canvas clipping) ---
    let mut cb_is_inset: Vec<bool> = Vec::new();
    for g in &spec.guides {
        if let GuideSpec::Colorbar {
            target,
            colormap,
            inset,
            ..
        } = g
        {
            cb_is_inset.push(inset.is_some());
            if opts.cvd && is_risky_rainbow_colormap(colormap) {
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

    for (idx, cb) in layout.colorbars.iter().enumerate() {
        let cb_rect = cb.frame_rect.unwrap_or(cb.bar_rect);
        check_clip(
            &mut findings,
            fig_w,
            fig_h,
            cb_rect,
            format!("colorbar[{idx}]"),
            None,
            false,
        );
        let tick_fs = cb.tick_label_size.unwrap_or(theme.tick_label_size);
        if !cb.ticks.major.is_empty() {
            check_font(
                &mut findings,
                min_font_pt,
                tick_fs,
                format!("colorbar[{idx}].tick_labels"),
                None,
            );
            check_contrast(
                &mut findings,
                opts.min_contrast,
                theme.tick_color,
                fig_bg,
                format!("colorbar[{idx}].tick_labels"),
                None,
            );
        }
        if let Some(ref lbl) = cb.label {
            let el = format!("colorbar[{idx}].label");
            check_font(&mut findings, min_font_pt, lbl.font_size, el.clone(), None);
            check_contrast(
                &mut findings,
                opts.min_contrast,
                lbl.color,
                fig_bg,
                el.clone(),
                None,
            );
            check_clip(
                &mut findings,
                fig_w,
                fig_h,
                positioned_text_bbox(lbl, &font_stack, mode),
                el,
                None,
                false,
            );
        }
    }

    // --- Legend guides (font size, contrast, canvas clipping, duplicate entries) ---
    let mut legend_is_outer: Vec<bool> = Vec::new();
    let mut legend_host_bg: Vec<[u8; 3]> = Vec::new();
    let mut legend_target_axes: Vec<(Option<usize>, Option<usize>)> = Vec::new();
    for (g_idx, g) in spec.guides.iter().enumerate() {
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
                        composite_over(ax.config.facecolor.unwrap_or(theme.axes_facecolor), fig_bg)
                    })
                    .unwrap_or(fig_bg),
                _ => fig_bg,
            };
            legend_host_bg.push(host_bg);

            // Rule 10 (part B): duplicate legend entry labels
            let mut seen = HashSet::new();
            let mut dupes = Vec::new();
            for entry in entries {
                if !entry.label.trim().is_empty() && !seen.insert(entry.label.as_str()) {
                    dupes.push(entry.label.clone());
                }
            }
            if !dupes.is_empty() {
                let ax_idx = target_ids.0;
                findings.push(CheckFinding {
                    code: "legend_duplicate_or_unlabeled".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Legend[{g_idx}] contains duplicate label(s): {}.",
                        dupes.join(", ")
                    ),
                    axes_index: ax_idx,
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

    for (idx, leg) in layout.legends.iter().enumerate() {
        let el_name = format!("legend[{idx}]");
        check_clip(
            &mut findings,
            fig_w,
            fig_h,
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
        let host_bg = legend_host_bg.get(idx).copied().unwrap_or(fig_bg);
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
                &mut findings,
                min_font_pt,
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
                    .unwrap_or(theme.label_color);
                if !seen_colors.contains(&c) {
                    seen_colors.push(c);
                }
            }
            for c in seen_colors {
                check_contrast(
                    &mut findings,
                    opts.min_contrast,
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
                        &font_stack,
                        mode,
                    );
                    let item_rect = Rect::new(item.label_x, item.label_y - 0.5 * lh, lw, lh);
                    if rect_canvas_escape(item_rect, fig_w, fig_h) > 2.5 {
                        check_clip(
                            &mut findings,
                            fig_w,
                            fig_h,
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
            check_font(&mut findings, min_font_pt, lt.font_size, el.clone(), None);
            check_contrast(
                &mut findings,
                opts.min_contrast,
                lt.color,
                leg_bg,
                el.clone(),
                None,
            );
            check_clip(
                &mut findings,
                fig_w,
                fig_h,
                positioned_text_bbox(lt, &font_stack, mode),
                el,
                None,
                false,
            );
        }
    }

    // --- Rule 11: Overlapping text / annotation / title / legend bounding boxes ---
    for i in 0..qa_boxes.len() {
        for j in (i + 1)..qa_boxes.len() {
            if should_check_text_pair(&qa_boxes[i], &qa_boxes[j]) {
                check_box_overlap(&mut findings, &qa_boxes[i], &qa_boxes[j]);
            }
        }
    }

    // --- Rule 9: Panel & guide overlaps ---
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

    // Outer colorbars overlapping plot boxes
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

    // Outer legends overlapping plot boxes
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

    // Pairwise guide overlaps (legends & colorbars)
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

    // --- Tally severity counts & score ---
    let mut error_count = 0usize;
    let mut warning_count = 0usize;
    let mut info_count = 0usize;
    for f in &findings {
        match f.severity {
            CheckSeverity::Error => error_count += 1,
            CheckSeverity::Warning => warning_count += 1,
            CheckSeverity::Info => info_count += 1,
        }
    }
    let penalty = (error_count as i32) * 20 + (warning_count as i32) * 10 + (info_count as i32) * 3;
    let score = (100 - penalty).clamp(0, 100) as u8;
    let ok = if opts.strict {
        error_count == 0 && warning_count == 0
    } else {
        error_count == 0
    };
    let status = if error_count > 0 {
        "errors"
    } else if warning_count > 0 {
        "warnings"
    } else {
        "ok"
    };

    let summary = json!({
        "status": status,
        "strict": opts.strict,
        "figure_width_pt": (layout.figure_width_pt * 100.0).round() / 100.0,
        "figure_height_pt": (layout.figure_height_pt * 100.0).round() / 100.0,
        "figure_width_mm": (fig_width_mm * 10.0).round() / 10.0,
        "figure_height_mm": (fig_height_mm * 10.0).round() / 10.0,
        "axes_count": layout.axes.len(),
        "series_count": total_series,
        "cvd_checked": opts.cvd,
        "cvd_severity": opts.cvd_severity,
        "min_font_pt_threshold": min_font_pt,
        "min_contrast_threshold": opts.min_contrast,
        "min_series_contrast_threshold": opts.min_series_contrast,
        "min_cvd_delta_e_threshold": opts.min_cvd_delta_e,
    });

    CheckReport {
        ok,
        strict: opts.strict,
        score,
        error_count,
        warning_count,
        info_count,
        journal: journal_spec.map(|j| j.name.clone()),
        findings,
        summary,
    }
}
