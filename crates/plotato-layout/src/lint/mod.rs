//! Pure-Rust publication quality & accessibility linter for Plotato figures.
//!
//! Operates directly on [`FigureSpec`] + solved [`LayoutResult`] so Rust, Python,
//! C99 FFI, Julia, and WASM share a single deterministic implementation with zero
//! divergence.

use std::collections::{HashMap, HashSet};

use plotato_core::{
    AnnotationSpec, AxesProjection, AxesSpec, FigureSpec, GuideSpec, GuideTarget, LegendLocation,
    SeriesSpec, ShareMode, TickLoc, scale_normalize,
};
use plotato_style::{
    Color, CvdType, FontWeight, HatchPattern, LineStyle, MM_PER_INCH, MarkerShape, TextAlign,
    TextVAlign, perceptual_delta_e, simulate_cvd_rgb, wcag_contrast_ratio,
};
use serde_json::json;

use crate::{
    AxesLayout, LayoutResult, PositionedText, Rect, TwinAxisLayout, measure_text_for_mode,
    solve_layout,
};

mod axes;
mod contrast;
mod figure;
mod journal;
mod series;

use contrast::*;
use figure::check_figure_with_layout;
pub use journal::*;
use series::is_risky_rainbow_colormap;

/// Lint a [`FigureSpec`] with default [`CheckOptions`].
pub fn check_figure(spec: &FigureSpec) -> CheckReport {
    check_figure_or_error(spec, &CheckOptions::default())
}

/// Lint a [`FigureSpec`] with explicit [`CheckOptions`], converting any validation or layout
/// error into an error finding on the returned [`CheckReport`].
pub fn check_figure_or_error(spec: &FigureSpec, opts: &CheckOptions) -> CheckReport {
    check_figure_with(spec, opts).unwrap_or_else(|err| {
        let finding = CheckFinding {
            code: "check_error".to_string(),
            severity: CheckSeverity::Error,
            category: "layout".to_string(),
            message: err.to_string(),
            axes_index: None,
            element: Some("figure".to_string()),
            metric: None,
            suggestion: Some(
                "Verify check options, figure grid dimensions, and data ranges.".to_string(),
            ),
            details: json!({ "error": err.to_string() }),
        };
        CheckReport {
            ok: false,
            strict: opts.strict,
            score: 0,
            error_count: 1,
            warning_count: 0,
            info_count: 0,
            journal: opts
                .journal_spec
                .as_ref()
                .map(|j| j.name.clone())
                .or_else(|| opts.journal.clone()),
            findings: vec![finding],
            summary: json!({ "status": "errors", "strict": opts.strict }),
        }
    })
}

/// Lint a [`FigureSpec`] with explicit [`CheckOptions`], validating options and solving layout.
pub fn check_figure_with(spec: &FigureSpec, opts: &CheckOptions) -> Result<CheckReport, LintError> {
    let journal_spec = validate_options(opts)?;
    let layout = solve_layout(spec)?;
    Ok(check_figure_with_layout(
        spec,
        &layout,
        opts,
        journal_spec.as_ref(),
    ))
}

#[cfg(test)]
mod tests;
