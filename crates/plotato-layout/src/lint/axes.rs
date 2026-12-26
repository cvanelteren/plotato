use super::series::{
    axes_has_legend_or_colorbar, extract_axes_series_colors, extract_series_colormaps,
    has_redundant_encoding, resolve_annotation_backdrop,
};
use super::*;

#[allow(clippy::too_many_arguments)]
fn lint_twin_axes(
    spec: &FigureSpec,
    twin_spec: &AxesSpec,
    twin_layout: Option<&TwinAxisLayout>,
    host_ax_idx: usize,
    host_bg: [u8; 3],
    fig_bg: [u8; 3],
    fig_w: f64,
    fig_h: f64,
    min_font_pt: f64,
    font_stack: &str,
    opts: &CheckOptions,
    theme: &plotato_style::Theme,
    prefix: &str,
    flagged_cmaps: &mut HashSet<(Option<usize>, String)>,
    total_series: &mut usize,
    findings: &mut Vec<CheckFinding>,
) {
    *total_series += twin_spec.series.len();
    let mode = spec.text_mode;
    let ax_bg = twin_spec
        .config
        .facecolor
        .map(|c| composite_over(c, host_bg))
        .unwrap_or(host_bg);

    if let Some(tl) = twin_layout
        && let Some(ref lbl) = tl.label
    {
        let el = format!("{prefix}.label");
        check_font(
            findings,
            min_font_pt,
            lbl.font_size,
            el.clone(),
            Some(host_ax_idx),
        );
        check_contrast(
            findings,
            opts.min_contrast,
            lbl.color,
            fig_bg,
            el.clone(),
            Some(host_ax_idx),
        );
        check_clip(
            findings,
            fig_w,
            fig_h,
            positioned_text_bbox(lbl, font_stack, mode),
            el,
            Some(host_ax_idx),
            false,
        );
    }

    for (ai, ann) in twin_spec.annotations.iter().enumerate() {
        if ann.text.trim().is_empty() {
            continue;
        }
        let el = format!("{prefix}.annotation[{ai}]");
        let fs = ann.font_size.unwrap_or(theme.font_size);
        check_font(findings, min_font_pt, fs, el.clone(), Some(host_ax_idx));
        let fg = ann.color.unwrap_or(theme.label_color);
        let bg = resolve_annotation_backdrop(spec, twin_spec, ann, ax_bg, None);
        check_contrast(findings, opts.min_contrast, fg, bg, el, Some(host_ax_idx));
    }

    let items = extract_axes_series_colors(twin_spec, ax_bg, theme);
    for item in &items {
        check_series_contrast(
            findings,
            opts.min_series_contrast,
            item,
            ax_bg,
            prefix,
            Some(host_ax_idx),
        );
    }

    if opts.cvd {
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                if has_redundant_encoding(&items[i], &items[j]) {
                    continue;
                }
                let normal_de = perceptual_delta_e(items[i].rgb, items[j].rgb);
                if normal_de < opts.min_cvd_delta_e {
                    continue;
                }
                let mut failing_cvds: Vec<&'static str> = Vec::new();
                let mut per_cvd = serde_json::Map::new();
                let mut min_sim_de = f64::INFINITY;
                for &cvd in CvdType::dichromatic() {
                    let sa = simulate_cvd_rgb(items[i].rgb, cvd, opts.cvd_severity);
                    let sb = simulate_cvd_rgb(items[j].rgb, cvd, opts.cvd_severity);
                    let sim_de = perceptual_delta_e(sa, sb);
                    per_cvd.insert(
                        cvd.as_str().to_string(),
                        json!((sim_de * 100.0).round() / 100.0),
                    );
                    if sim_de < opts.min_cvd_delta_e {
                        failing_cvds.push(cvd.as_str());
                        min_sim_de = min_sim_de.min(sim_de);
                    }
                }
                if !failing_cvds.is_empty() {
                    findings.push(CheckFinding {
                        code: "cvd_palette_conflict".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix}: {:?} ({}) and {:?} ({}) are distinguishable in normal vision (ΔE*00={normal_de:.1}) but collapse under {} (min ΔE*00={min_sim_de:.1} < {:.1}).",
                            items[i].name,
                            rgb_hex(items[i].rgb),
                            items[j].name,
                            rgb_hex(items[j].rgb),
                            failing_cvds.join(", "),
                            opts.min_cvd_delta_e
                        ),
                        axes_index: Some(host_ax_idx),
                        element: Some(format!(
                            "{prefix}.series[{}, {}]",
                            items[i].name, items[j].name
                        )),
                        metric: Some(json!({
                            "min_simulated_delta_e": (min_sim_de * 100.0).round() / 100.0,
                            "min_cvd_delta_e": opts.min_cvd_delta_e,
                        })),
                        suggestion: Some(
                            "Use a colorblind-safe palette (e.g., Okabe-Ito or Plotato's default 'colorblind' cycle) or add distinct linestyles/markers."
                                .to_string(),
                        ),
                        details: json!({
                            "axes_scope": prefix,
                            "series_a": items[i].name,
                            "series_b": items[j].name,
                            "color_a": rgb_hex(items[i].rgb),
                            "color_b": rgb_hex(items[j].rgb),
                            "cvd_types": failing_cvds,
                            "normal_delta_e": (normal_de * 100.0).round() / 100.0,
                            "min_simulated_delta_e": (min_sim_de * 100.0).round() / 100.0,
                            "per_cvd_delta_e": per_cvd,
                        }),
                    });
                }
            }
        }
        for cmap in extract_series_colormaps(twin_spec) {
            if is_risky_rainbow_colormap(&cmap) {
                let key = (
                    Some(host_ax_idx),
                    format!("{prefix}:{}", cmap.to_ascii_lowercase()),
                );
                if flagged_cmaps.insert(key) {
                    findings.push(CheckFinding {
                        code: "cvd_colormap_risk".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix} uses non-colorblind-safe rainbow/red-green colormap {cmap:?}."
                        ),
                        axes_index: Some(host_ax_idx),
                        element: Some(format!("{prefix}.colormap")),
                        metric: Some(json!({ "colormap": cmap })),
                        suggestion: Some(
                            "Replace with a perceptually uniform, CVD-safe colormap such as 'Viridis', 'Cividis', 'Batlow', or 'Plasma'."
                                .to_string(),
                        ),
                        details: json!({ "axes_scope": prefix, "colormap": cmap }),
                    });
                }
            }
        }
    }

    // Recurse if a twin hosts nested twins, panels, or insets
    if let Some(ref tx) = twin_spec.twin_x {
        lint_twin_axes(
            spec,
            tx,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_x"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    if let Some(ref ty) = twin_spec.twin_y {
        lint_twin_axes(
            spec,
            ty,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_y"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (ti, et) in twin_spec.extra_twins.iter().enumerate() {
        lint_twin_axes(
            spec,
            et,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.extra_twin[{ti}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (pi, panel) in twin_spec.panels.iter().enumerate() {
        lint_twin_axes(
            spec,
            &panel.axes,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.panel[{pi}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (ii, inset) in twin_spec.insets.iter().enumerate() {
        lint_twin_axes(
            spec,
            &inset.axes,
            None,
            host_ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.inset[{ii}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lint_axes_node(
    spec: &FigureSpec,
    ax_spec: &AxesSpec,
    ax_l: &AxesLayout,
    ax_idx: usize,
    prefix: &str,
    is_top_level: bool,
    fig_bg: [u8; 3],
    fig_w: f64,
    fig_h: f64,
    min_font_pt: f64,
    font_stack: &str,
    opts: &CheckOptions,
    theme: &plotato_style::Theme,
    has_span_x: bool,
    has_span_y: bool,
    cols_with_xlabel: &HashSet<usize>,
    rows_with_ylabel: &HashSet<usize>,
    flagged_cmaps: &mut HashSet<(Option<usize>, String)>,
    total_series: &mut usize,
    qa_boxes: &mut Vec<QaPositionedBox>,
    findings: &mut Vec<CheckFinding>,
) {
    let mode = spec.text_mode;
    *total_series += ax_spec.series.len();

    let ax_bg = composite_over(
        ax_spec.config.facecolor.unwrap_or(theme.axes_facecolor),
        fig_bg,
    );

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

    // --- Series vs background WCAG contrast + CVD palette conflicts ---
    let items = extract_axes_series_colors(ax_spec, ax_bg, theme);
    for item in &items {
        check_series_contrast(
            findings,
            opts.min_series_contrast,
            item,
            ax_bg,
            prefix,
            Some(ax_idx),
        );
    }

    // --- Rule 1: CVD palette conflicts ---
    if opts.cvd {
        for i in 0..items.len() {
            for j in (i + 1)..items.len() {
                if has_redundant_encoding(&items[i], &items[j]) {
                    continue;
                }
                let normal_de = perceptual_delta_e(items[i].rgb, items[j].rgb);
                if normal_de < opts.min_cvd_delta_e {
                    continue;
                }
                let mut failing_cvds: Vec<&'static str> = Vec::new();
                let mut per_cvd = serde_json::Map::new();
                let mut min_sim_de = f64::INFINITY;
                for &cvd in CvdType::dichromatic() {
                    let sa = simulate_cvd_rgb(items[i].rgb, cvd, opts.cvd_severity);
                    let sb = simulate_cvd_rgb(items[j].rgb, cvd, opts.cvd_severity);
                    let sim_de = perceptual_delta_e(sa, sb);
                    per_cvd.insert(
                        cvd.as_str().to_string(),
                        json!((sim_de * 100.0).round() / 100.0),
                    );
                    if sim_de < opts.min_cvd_delta_e {
                        failing_cvds.push(cvd.as_str());
                        min_sim_de = min_sim_de.min(sim_de);
                    }
                }
                if !failing_cvds.is_empty() {
                    findings.push(CheckFinding {
                        code: "cvd_palette_conflict".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix}: {:?} ({}) and {:?} ({}) are distinguishable in normal vision (ΔE*00={normal_de:.1}) but collapse under {} (min ΔE*00={min_sim_de:.1} < {:.1}).",
                            items[i].name,
                            rgb_hex(items[i].rgb),
                            items[j].name,
                            rgb_hex(items[j].rgb),
                            failing_cvds.join(", "),
                            opts.min_cvd_delta_e
                        ),
                        axes_index: Some(ax_idx),
                        element: Some(format!(
                            "{prefix}.series[{}, {}]",
                            items[i].name, items[j].name
                        )),
                        metric: Some(json!({
                            "min_simulated_delta_e": (min_sim_de * 100.0).round() / 100.0,
                            "min_cvd_delta_e": opts.min_cvd_delta_e,
                        })),
                        suggestion: Some(
                            "Use a colorblind-safe palette (e.g., Okabe-Ito or Plotato's default 'colorblind' cycle) or add distinct linestyles/markers."
                                .to_string(),
                        ),
                        details: json!({
                            "axes_scope": prefix,
                            "series_a": items[i].name,
                            "series_b": items[j].name,
                            "color_a": rgb_hex(items[i].rgb),
                            "color_b": rgb_hex(items[j].rgb),
                            "cvd_types": failing_cvds,
                            "normal_delta_e": (normal_de * 100.0).round() / 100.0,
                            "min_simulated_delta_e": (min_sim_de * 100.0).round() / 100.0,
                            "per_cvd_delta_e": per_cvd,
                        }),
                    });
                }
            }
        }

        // --- Rule 2: CVD colormap risk ---
        for cmap in extract_series_colormaps(ax_spec) {
            if is_risky_rainbow_colormap(&cmap) {
                let key = (
                    Some(ax_idx),
                    format!("{prefix}:{}", cmap.to_ascii_lowercase()),
                );
                if flagged_cmaps.insert(key) {
                    findings.push(CheckFinding {
                        code: "cvd_colormap_risk".to_string(),
                        severity: CheckSeverity::Warning,
                        category: "accessibility".to_string(),
                        message: format!(
                            "{prefix} uses non-colorblind-safe rainbow/red-green colormap {cmap:?}."
                        ),
                        axes_index: Some(ax_idx),
                        element: Some(format!("{prefix}.colormap")),
                        metric: Some(json!({ "colormap": cmap })),
                        suggestion: Some(
                            "Replace with a perceptually uniform, CVD-safe colormap such as 'Viridis', 'Cividis', 'Batlow', or 'Plasma'."
                                .to_string(),
                        ),
                        details: json!({ "axes_scope": prefix, "colormap": cmap }),
                    });
                }
            }
        }
    }

    // --- Rule 6: Missing axis labels (top-level Cartesian data axes only) ---
    if is_top_level
        && matches!(ax_spec.projection, AxesProjection::Cartesian2D)
        && !ax_spec.series.is_empty()
    {
        let all_pie = ax_spec
            .series
            .iter()
            .all(|s| matches!(s, SeriesSpec::Pie { .. }));
        let spines = ax_spec.config.spines.unwrap_or(theme.axes_spines);
        let axis_off = (!spines.left && !spines.right && !spines.top && !spines.bottom)
            || (ax_spec.config.xtick_loc == Some(TickLoc::Neither)
                && ax_spec.config.ytick_loc == Some(TickLoc::Neither));

        if !all_pie && !axis_off {
            let has_x = ax_spec
                .config
                .xlabel
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || ax_l.xlabel.is_some()
                || has_span_x
                || (spec.grid.share_x != ShareMode::None
                    && cols_with_xlabel.contains(&ax_spec.cell.col));
            let has_y = ax_spec
                .config
                .ylabel
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || ax_l.ylabel.is_some()
                || has_span_y
                || (spec.grid.share_y != ShareMode::None
                    && rows_with_ylabel.contains(&ax_spec.cell.row));
            let mut missing = Vec::new();
            if !has_x {
                missing.push("xlabel");
            }
            if !has_y {
                missing.push("ylabel");
            }
            if !missing.is_empty() {
                findings.push(CheckFinding {
                    code: "missing_axis_labels".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Axes {ax_idx} has data series but is missing {}.",
                        missing.join(" and ")
                    ),
                    axes_index: Some(ax_idx),
                    element: Some(prefix.to_string()),
                    metric: Some(json!({ "missing_count": missing.len() })),
                    suggestion: Some(
                        "Add descriptive axis labels with units (e.g. `ax.set_xlabel('Time (s)')`, `ax.set_ylabel('Signal (mV)')`)."
                            .to_string(),
                    ),
                    details: json!({ "missing": missing }),
                });
            }
        }
    }

    // --- Rule 7: Tick label overlap (rotation-aware for both X and Y) ---
    if x_ticks_visible && ax_l.x_ticks.major.len() >= 2 && ax_l.plot_box.width > 1.0 {
        let bold_x = matches!(ax_l.tick_label_weight_x, Some(FontWeight::Bold));
        let rot_rad = ax_l.tick_rotation_x.to_radians();
        let (sin_r, cos_r) = (rot_rad.sin().abs(), rot_rad.cos().abs());
        let mut positioned: Vec<(f64, f64, &str)> = Vec::new();
        for tick in &ax_l.x_ticks.major {
            if tick.label.trim().is_empty() {
                continue;
            }
            let mut frac = scale_normalize(
                tick.value,
                ax_l.x_bounds.0,
                ax_l.x_bounds.1,
                &ax_spec.config.xscale,
            );
            if !frac.is_finite() {
                continue;
            }
            if ax_spec.config.invert_x {
                frac = 1.0 - frac;
            }
            let px = ax_l.plot_box.x + frac * ax_l.plot_box.width;
            let (w_pt, h_pt) =
                measure_text_for_mode(&tick.label, tick_fs_x, bold_x, font_stack, mode);
            let eff_w = if ax_l.tick_rotation_x.abs() > 35.0 {
                (h_pt / sin_r.max(0.5)).min(w_pt * cos_r + h_pt * sin_r)
            } else {
                w_pt * cos_r + h_pt * sin_r
            };
            positioned.push((px, eff_w, &tick.label));
        }
        positioned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colliding_x = 0usize;
        for pair in positioned.windows(2) {
            let (px_a, w_a, _) = pair[0];
            let (px_b, w_b, _) = pair[1];
            if (px_a + 0.5 * w_a) > (px_b - 0.5 * w_b) - 0.5 {
                colliding_x += 1;
            }
        }
        if colliding_x > 0 {
            findings.push(CheckFinding {
                code: "tick_label_overlap".to_string(),
                severity: CheckSeverity::Warning,
                category: "layout".to_string(),
                message: format!(
                    "{prefix} has {colliding_x} overlapping adjacent x-tick label pair(s)."
                ),
                axes_index: Some(ax_idx),
                element: Some(format!("{prefix}.xtick_labels")),
                metric: Some(json!({
                    "colliding_pairs": colliding_x,
                    "tick_count": positioned.len(),
                })),
                suggestion: Some(
                    "Reduce x-tick count, shorten tick formatting, rotate tick labels (`xrotation=45`), or widen the figure."
                        .to_string(),
                ),
                details: json!({
                    "axes_scope": prefix,
                    "axis": "x",
                    "colliding_pairs": colliding_x,
                    "tick_count": positioned.len(),
                }),
            });
        }
        // Check x-tick labels for horizontal canvas clipping
        let xtick_y = if ax_l.xtick_label_loc == Some(TickLoc::Top) {
            ax_l.plot_box.y - theme.tick_major_size - 2.0 - 0.5 * tick_fs_x
        } else {
            ax_l.plot_box.bottom() + theme.tick_major_size + 2.0 + 0.5 * tick_fs_x
        };
        for &(px, eff_w, _) in &positioned {
            let tick_rect = Rect::new(
                px - 0.5 * eff_w,
                xtick_y - 0.5 * tick_fs_x,
                eff_w,
                tick_fs_x,
            );
            if rect_canvas_escape(tick_rect, fig_w, fig_h) > 2.5 {
                check_clip(
                    findings,
                    fig_w,
                    fig_h,
                    tick_rect,
                    format!("{prefix}.xtick_labels"),
                    Some(ax_idx),
                    false,
                );
                break;
            }
        }
    }

    if y_ticks_visible && ax_l.y_ticks.major.len() >= 2 && ax_l.plot_box.height > 1.0 {
        let bold_y = matches!(ax_l.tick_label_weight_y, Some(FontWeight::Bold));
        let rot_rad = ax_l.tick_rotation_y.to_radians();
        let (sin_r, cos_r) = (rot_rad.sin().abs(), rot_rad.cos().abs());
        let mut positioned: Vec<(f64, f64, &str)> = Vec::new();
        for tick in &ax_l.y_ticks.major {
            if tick.label.trim().is_empty() {
                continue;
            }
            let mut frac = scale_normalize(
                tick.value,
                ax_l.y_bounds.0,
                ax_l.y_bounds.1,
                &ax_spec.config.yscale,
            );
            if !frac.is_finite() {
                continue;
            }
            if ax_spec.config.invert_y {
                frac = 1.0 - frac;
            }
            let py = ax_l.plot_box.bottom() - frac * ax_l.plot_box.height;
            let (w_pt, h_pt) =
                measure_text_for_mode(&tick.label, tick_fs_y, bold_y, font_stack, mode);
            let eff_h = w_pt * sin_r + h_pt * cos_r;
            positioned.push((py, eff_h, &tick.label));
        }
        positioned.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut colliding_y = 0usize;
        for pair in positioned.windows(2) {
            let (py_a, h_a, _) = pair[0];
            let (py_b, h_b, _) = pair[1];
            if (py_a + 0.5 * h_a) > (py_b - 0.5 * h_b) - 0.5 {
                colliding_y += 1;
            }
        }
        if colliding_y > 0 {
            findings.push(CheckFinding {
                code: "tick_label_overlap".to_string(),
                severity: CheckSeverity::Warning,
                category: "layout".to_string(),
                message: format!(
                    "{prefix} has {colliding_y} overlapping adjacent y-tick label pair(s)."
                ),
                axes_index: Some(ax_idx),
                element: Some(format!("{prefix}.ytick_labels")),
                metric: Some(json!({
                    "colliding_pairs": colliding_y,
                    "tick_count": positioned.len(),
                })),
                suggestion: Some(
                    "Reduce y-tick count, adjust y-tick rotation, or increase figure height."
                        .to_string(),
                ),
                details: json!({
                    "axes_scope": prefix,
                    "axis": "y",
                    "colliding_pairs": colliding_y,
                    "tick_count": positioned.len(),
                }),
            });
        }
    }

    // --- Rule 10 (part A): Missing legend when multiple labeled distinct-color series exist ---
    if is_top_level {
        let (has_legend, has_colorbar) = axes_has_legend_or_colorbar(spec, ax_spec);
        if !has_legend && !has_colorbar {
            let mut distinct_labeled_colors: Vec<[u8; 3]> = Vec::new();
            let mut labeled_count = 0usize;
            for item in extract_axes_series_colors(ax_spec, ax_bg, theme) {
                if item.is_pie_slice {
                    continue;
                }
                if !item.name.starts_with("series[")
                    && !item.name.starts_with("slice[")
                    && !item.name.starts_with('_')
                {
                    labeled_count += 1;
                    if !distinct_labeled_colors.contains(&item.rgb) {
                        distinct_labeled_colors.push(item.rgb);
                    }
                }
            }
            if labeled_count >= 2 && distinct_labeled_colors.len() >= 2 {
                findings.push(CheckFinding {
                    code: "legend_duplicate_or_unlabeled".to_string(),
                    severity: CheckSeverity::Info,
                    category: "completeness".to_string(),
                    message: format!(
                        "Axes {ax_idx} plots {labeled_count} labeled series with {} distinct colors but has no legend.",
                        distinct_labeled_colors.len()
                    ),
                    axes_index: Some(ax_idx),
                    element: Some(prefix.to_string()),
                    metric: Some(json!({
                        "labeled_series_count": labeled_count,
                        "distinct_color_count": distinct_labeled_colors.len(),
                    })),
                    suggestion: Some(
                        "Call `ax.legend()` or `fig.legend()` to identify each series.".to_string(),
                    ),
                    details: json!({
                        "reason": "missing_legend",
                        "labeled_series_count": labeled_count,
                        "distinct_color_count": distinct_labeled_colors.len(),
                    }),
                });
            }
        }
    }

    // --- Recursively lint nested twins, panels, and insets ---
    if let Some(ref tx) = ax_spec.twin_x {
        lint_twin_axes(
            spec,
            tx,
            ax_l.twin_x.as_deref(),
            ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_x"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    if let Some(ref ty) = ax_spec.twin_y {
        lint_twin_axes(
            spec,
            ty,
            ax_l.twin_y.as_deref(),
            ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.twin_y"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (ti, twin) in ax_spec.extra_twins.iter().enumerate() {
        let tl = ax_l.extra_twins.iter().find(|t| t.axes_id == twin.id);
        lint_twin_axes(
            spec,
            twin,
            tl,
            ax_idx,
            ax_bg,
            fig_bg,
            fig_w,
            fig_h,
            min_font_pt,
            font_stack,
            opts,
            theme,
            &format!("{prefix}.extra_twin[{ti}]"),
            flagged_cmaps,
            total_series,
            findings,
        );
    }
    for (pi, panel) in ax_spec.panels.iter().enumerate() {
        if let Some(pl) = ax_l.panels.iter().find(|p| p.axes.axes_id == panel.axes.id) {
            lint_axes_node(
                spec,
                &panel.axes,
                &pl.axes,
                ax_idx,
                &format!("{prefix}.panel[{pi}]"),
                false,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                has_span_x,
                has_span_y,
                cols_with_xlabel,
                rows_with_ylabel,
                flagged_cmaps,
                total_series,
                qa_boxes,
                findings,
            );
        } else {
            lint_twin_axes(
                spec,
                &panel.axes,
                None,
                ax_idx,
                ax_bg,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                &format!("{prefix}.panel[{pi}]"),
                flagged_cmaps,
                total_series,
                findings,
            );
        }
    }
    for (ii, inset) in ax_spec.insets.iter().enumerate() {
        if let Some(il) = ax_l.insets.iter().find(|i| i.axes.axes_id == inset.axes.id) {
            lint_axes_node(
                spec,
                &inset.axes,
                &il.axes,
                ax_idx,
                &format!("{prefix}.inset[{ii}]"),
                false,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                has_span_x,
                has_span_y,
                cols_with_xlabel,
                rows_with_ylabel,
                flagged_cmaps,
                total_series,
                qa_boxes,
                findings,
            );
        } else {
            lint_twin_axes(
                spec,
                &inset.axes,
                None,
                ax_idx,
                ax_bg,
                fig_bg,
                fig_w,
                fig_h,
                min_font_pt,
                font_stack,
                opts,
                theme,
                &format!("{prefix}.inset[{ii}]"),
                flagged_cmaps,
                total_series,
                findings,
            );
        }
    }
}
