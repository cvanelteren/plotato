use super::super::series::{
    extract_axes_series_colors, extract_series_colormaps, has_redundant_encoding,
    resolve_annotation_backdrop,
};
use super::super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn lint_twin_axes(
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
