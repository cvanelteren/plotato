mod accessibility;
mod chrome;
mod ticks;
mod twin;

use super::*;
use accessibility::{lint_axes_missing_legend, lint_axes_series_and_labels};
use chrome::lint_axes_chrome_and_annotations;
use ticks::lint_axes_tick_overlaps;
use twin::lint_twin_axes;

pub(super) struct AxesLintCtx<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) ax_spec: &'a AxesSpec,
    pub(super) ax_l: &'a AxesLayout,
    pub(super) ax_idx: usize,
    pub(super) prefix: &'a str,
    pub(super) is_top_level: bool,
    pub(super) fig_bg: [u8; 3],
    pub(super) ax_bg: [u8; 3],
    pub(super) fig_w: f64,
    pub(super) fig_h: f64,
    pub(super) min_font_pt: f64,
    pub(super) font_stack: &'a str,
    pub(super) opts: &'a CheckOptions,
    pub(super) theme: &'a plotato_style::Theme,
}

pub(super) struct LintRunEnv<'a> {
    pub(super) spec: &'a FigureSpec,
    pub(super) fig_bg: [u8; 3],
    pub(super) fig_w: f64,
    pub(super) fig_h: f64,
    pub(super) min_font_pt: f64,
    pub(super) font_stack: &'a str,
    pub(super) opts: &'a CheckOptions,
    pub(super) theme: &'a plotato_style::Theme,
    pub(super) has_span_x: bool,
    pub(super) has_span_y: bool,
    pub(super) cols_with_xlabel: &'a HashSet<usize>,
    pub(super) rows_with_ylabel: &'a HashSet<usize>,
}

pub(super) struct LintRunState<'a> {
    pub(super) flagged_cmaps: &'a mut HashSet<(Option<usize>, String)>,
    pub(super) total_series: &'a mut usize,
    pub(super) qa_boxes: &'a mut Vec<QaPositionedBox>,
    pub(super) findings: &'a mut Vec<CheckFinding>,
}

pub(super) fn lint_axes_node(
    env: &LintRunEnv<'_>,
    ax_spec: &AxesSpec,
    ax_l: &AxesLayout,
    ax_idx: usize,
    prefix: &str,
    is_top_level: bool,
    state: &mut LintRunState<'_>,
) {
    let LintRunEnv {
        spec,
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
    } = *env;
    let flagged_cmaps = &mut *state.flagged_cmaps;
    let total_series = &mut *state.total_series;
    let qa_boxes = &mut *state.qa_boxes;
    let findings = &mut *state.findings;
    *total_series += ax_spec.series.len();

    let ax_bg = composite_over(
        ax_spec.config.facecolor.unwrap_or(theme.axes_facecolor),
        fig_bg,
    );

    let ctx = AxesLintCtx {
        spec,
        ax_spec,
        ax_l,
        ax_idx,
        prefix,
        is_top_level,
        fig_bg,
        ax_bg,
        fig_w,
        fig_h,
        min_font_pt,
        font_stack,
        opts,
        theme,
    };
    let (x_ticks_visible, y_ticks_visible, tick_fs_x, tick_fs_y) =
        lint_axes_chrome_and_annotations(&ctx, qa_boxes, findings);
    lint_axes_series_and_labels(
        &ctx,
        has_span_x,
        has_span_y,
        cols_with_xlabel,
        rows_with_ylabel,
        flagged_cmaps,
        findings,
    );
    lint_axes_tick_overlaps(
        &ctx,
        x_ticks_visible,
        y_ticks_visible,
        tick_fs_x,
        tick_fs_y,
        findings,
    );
    lint_axes_missing_legend(&ctx, findings);

    // --- Recursively lint nested twins, panels, and insets ---
    if let Some(ref tx) = ax_spec.twin_x {
        lint_twin_axes(
            env,
            tx,
            ax_l.twin_x.as_deref(),
            ax_idx,
            ax_bg,
            &format!("{prefix}.twin_x"),
            state,
        );
    }
    if let Some(ref ty) = ax_spec.twin_y {
        lint_twin_axes(
            env,
            ty,
            ax_l.twin_y.as_deref(),
            ax_idx,
            ax_bg,
            &format!("{prefix}.twin_y"),
            state,
        );
    }
    for (ti, twin) in ax_spec.extra_twins.iter().enumerate() {
        let tl = ax_l.extra_twins.iter().find(|t| t.axes_id == twin.id);
        lint_twin_axes(
            env,
            twin,
            tl,
            ax_idx,
            ax_bg,
            &format!("{prefix}.extra_twin[{ti}]"),
            state,
        );
    }
    for (pi, panel) in ax_spec.panels.iter().enumerate() {
        if let Some(pl) = ax_l.panels.iter().find(|p| p.axes.axes_id == panel.axes.id) {
            lint_axes_node(
                env,
                &panel.axes,
                &pl.axes,
                ax_idx,
                &format!("{prefix}.panel[{pi}]"),
                false,
                state,
            );
        } else {
            lint_twin_axes(
                env,
                &panel.axes,
                None,
                ax_idx,
                ax_bg,
                &format!("{prefix}.panel[{pi}]"),
                state,
            );
        }
    }
    for (ii, inset) in ax_spec.insets.iter().enumerate() {
        if let Some(il) = ax_l.insets.iter().find(|i| i.axes.axes_id == inset.axes.id) {
            lint_axes_node(
                env,
                &inset.axes,
                &il.axes,
                ax_idx,
                &format!("{prefix}.inset[{ii}]"),
                false,
                state,
            );
        } else {
            lint_twin_axes(
                env,
                &inset.axes,
                None,
                ax_idx,
                ax_bg,
                &format!("{prefix}.inset[{ii}]"),
                state,
            );
        }
    }
}
