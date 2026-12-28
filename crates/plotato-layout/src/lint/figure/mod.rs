mod guides;

use super::axes::{LintRunEnv, LintRunState, lint_axes_node};
use super::*;

use guides::{check_colorbar_guides, check_legend_guides, check_panel_and_guide_overlaps};

pub(super) struct FigureLintCtx<'a> {
    pub spec: &'a FigureSpec,
    pub layout: &'a LayoutResult,
    pub opts: &'a CheckOptions,
    pub theme: &'a plotato_style::Theme,
    pub font_stack: &'a str,
    pub fig_bg: [u8; 3],
    pub fig_w: f64,
    pub fig_h: f64,
    pub min_font_pt: f64,
}

fn should_check_text_pair(a: &QaPositionedBox, b: &QaPositionedBox) -> bool {
    use QaBoxKind::*;
    match (a.kind, b.kind) {
        (Annotation, Annotation) => a.axes_id == b.axes_id,
        (FigureAnnotation, FigureAnnotation) => true,
        (Annotation, Legend) | (Legend, Annotation) => {
            let (ann, leg) = if a.kind == Annotation { (a, b) } else { (b, a) };
            leg.axes_id.is_none() || leg.axes_id == ann.axes_id
        }
        (FigureAnnotation, Legend) | (Legend, FigureAnnotation) => true,
        (Suptitle, Title | ExtraTitle | SpanLabel | Legend | FigureAnnotation)
        | (Title | ExtraTitle | SpanLabel | Legend | FigureAnnotation, Suptitle) => true,
        (Title, ExtraTitle | AbcLabel)
        | (ExtraTitle | AbcLabel, Title)
        | (ExtraTitle, ExtraTitle | AbcLabel)
        | (AbcLabel, ExtraTitle) => a.axes_id == b.axes_id,
        (Title | ExtraTitle, Legend) | (Legend, Title | ExtraTitle) => true,
        (Title | AxisLabel, Title | AxisLabel) => {
            a.axes_id.is_some() && b.axes_id.is_some() && a.axes_id != b.axes_id
        }
        _ => false,
    }
}

fn check_journal_dimensions(
    findings: &mut Vec<CheckFinding>,
    fig_width_mm: f64,
    fig_height_mm: f64,
    j: &JournalQaSpec,
) {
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

fn check_figure_level_text(
    ctx: &FigureLintCtx<'_>,
    findings: &mut Vec<CheckFinding>,
    qa_boxes: &mut Vec<QaPositionedBox>,
) -> (bool, bool) {
    let mode = ctx.spec.text_mode;
    if let Some(ref sup) = ctx.layout.suptitle {
        check_font(
            findings,
            ctx.min_font_pt,
            sup.font_size,
            "suptitle".to_string(),
            None,
        );
        check_contrast(
            findings,
            ctx.opts.min_contrast,
            sup.color,
            ctx.fig_bg,
            "suptitle".to_string(),
            None,
        );
        let bbox = positioned_text_bbox(sup, ctx.font_stack, mode);
        check_clip(
            findings,
            ctx.fig_w,
            ctx.fig_h,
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
    let has_span_x = ctx
        .layout
        .span_labels
        .iter()
        .any(|s| s.rotation_deg.abs() < 45.0 && !s.text.trim().is_empty());
    let has_span_y = ctx
        .layout
        .span_labels
        .iter()
        .any(|s| s.rotation_deg.abs() >= 45.0 && !s.text.trim().is_empty());
    for (idx, span) in ctx.layout.span_labels.iter().enumerate() {
        let name = format!("span_label[{idx}]");
        check_font(
            findings,
            ctx.min_font_pt,
            span.font_size,
            name.clone(),
            None,
        );
        check_contrast(
            findings,
            ctx.opts.min_contrast,
            span.color,
            ctx.fig_bg,
            name.clone(),
            None,
        );
        let bbox = positioned_text_bbox(span, ctx.font_stack, mode);
        check_clip(
            findings,
            ctx.fig_w,
            ctx.fig_h,
            bbox,
            name.clone(),
            None,
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: name,
            rect: bbox,
            axes_index: None,
            axes_id: None,
            kind: QaBoxKind::SpanLabel,
        });
    }
    for (idx, ann) in ctx.spec.annotations.iter().enumerate() {
        if ann.text.trim().is_empty() || !ann.x.is_finite() || !ann.y.is_finite() {
            continue;
        }
        let name = format!("figure.annotation[{idx}]");
        let fs = ann.font_size.unwrap_or(ctx.theme.font_size);
        check_font(findings, ctx.min_font_pt, fs, name.clone(), None);
        let fg = ann.color.unwrap_or(ctx.theme.label_color);
        let bg = ann
            .bbox_facecolor
            .map(|c| composite_over(c, ctx.fig_bg))
            .unwrap_or(ctx.fig_bg);
        check_contrast(findings, ctx.opts.min_contrast, fg, bg, name.clone(), None);
        let px = ann.x * ctx.fig_w;
        let py = (1.0 - ann.y) * ctx.fig_h;
        let bbox = annotation_bbox(ann, px, py, ctx.theme, ctx.font_stack, mode);
        check_clip(
            findings,
            ctx.fig_w,
            ctx.fig_h,
            bbox,
            name.clone(),
            None,
            false,
        );
        qa_boxes.push(QaPositionedBox {
            label: name,
            rect: bbox,
            axes_index: None,
            axes_id: None,
            kind: QaBoxKind::FigureAnnotation,
        });
    }
    (has_span_x, has_span_y)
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
    let ctx = FigureLintCtx {
        spec,
        layout,
        opts,
        theme,
        font_stack: &font_stack,
        fig_bg,
        fig_w,
        fig_h,
        min_font_pt,
    };

    let axes_by_id: HashMap<usize, (usize, &AxesSpec)> = spec
        .axes
        .iter()
        .enumerate()
        .map(|(idx, ax)| (ax.id, (idx, ax)))
        .collect();

    let fig_width_mm = fig_w / 72.0 * MM_PER_INCH;
    let fig_height_mm = fig_h / 72.0 * MM_PER_INCH;
    if let Some(j) = journal_spec {
        check_journal_dimensions(&mut findings, fig_width_mm, fig_height_mm, j);
    }

    let (has_span_x, has_span_y) = check_figure_level_text(&ctx, &mut findings, &mut qa_boxes);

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

    let lint_env = LintRunEnv {
        spec,
        fig_bg,
        fig_w,
        fig_h,
        min_font_pt,
        font_stack: &font_stack,
        opts,
        theme,
        has_span_x,
        has_span_y,
        cols_with_xlabel: &cols_with_xlabel,
        rows_with_ylabel: &rows_with_ylabel,
    };
    let mut lint_state = LintRunState {
        flagged_cmaps: &mut flagged_cmaps,
        total_series: &mut total_series,
        qa_boxes: &mut qa_boxes,
        findings: &mut findings,
    };
    for ax_l in &layout.axes {
        let Some(&(ax_idx, ax_spec)) = axes_by_id.get(&ax_l.axes_id) else {
            continue;
        };
        lint_axes_node(
            &lint_env,
            ax_spec,
            ax_l,
            ax_idx,
            &format!("axes[{ax_idx}]"),
            true,
            &mut lint_state,
        );
    }

    let cb_is_inset = check_colorbar_guides(&ctx, &axes_by_id, &mut flagged_cmaps, &mut findings);
    let legend_is_outer = check_legend_guides(&ctx, &axes_by_id, &mut qa_boxes, &mut findings);

    for i in 0..qa_boxes.len() {
        for j in (i + 1)..qa_boxes.len() {
            if should_check_text_pair(&qa_boxes[i], &qa_boxes[j]) {
                check_box_overlap(&mut findings, &qa_boxes[i], &qa_boxes[j]);
            }
        }
    }

    check_panel_and_guide_overlaps(layout, &cb_is_inset, &legend_is_outer, &mut findings);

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
