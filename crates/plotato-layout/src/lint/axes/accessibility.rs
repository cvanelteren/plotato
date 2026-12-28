use super::super::series::{
    axes_has_legend_or_colorbar, extract_axes_series_colors, extract_series_colormaps,
    has_redundant_encoding,
};
use super::super::*;
use super::AxesLintCtx;

#[allow(clippy::too_many_arguments)]
pub(super) fn lint_axes_series_and_labels(
    ctx: &AxesLintCtx<'_>,
    has_span_x: bool,
    has_span_y: bool,
    cols_with_xlabel: &HashSet<usize>,
    rows_with_ylabel: &HashSet<usize>,
    flagged_cmaps: &mut HashSet<(Option<usize>, String)>,
    findings: &mut Vec<CheckFinding>,
) {
    let AxesLintCtx {
        spec,
        ax_spec,
        ax_l,
        ax_idx,
        prefix,
        is_top_level,
        ax_bg,
        opts,
        theme,
        ..
    } = *ctx;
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
}

pub(super) fn lint_axes_missing_legend(ctx: &AxesLintCtx<'_>, findings: &mut Vec<CheckFinding>) {
    let AxesLintCtx {
        spec,
        ax_spec,
        ax_idx,
        prefix,
        is_top_level,
        ax_bg,
        theme,
        ..
    } = *ctx;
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
}
