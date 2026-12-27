//! Deterministic, renderer-independent figure layout engine for Plotato.

pub mod bounds;
pub mod geo_labels;
pub mod guides;
pub mod lint;
#[doc(hidden)]
pub mod render_geometry;
pub mod solver;
pub mod types;

pub use geo_labels::{geo_labels_have_zero_overlap, solve_geo_edge_labels};

pub use lint::{
    CheckFinding, CheckOptions, CheckReport, CheckSeverity, DEFAULT_MIN_CONTRAST,
    DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_FONT_PT, DEFAULT_MIN_SERIES_CONTRAST, JournalQaSpec,
    LintError, QaIssue, QaOptions, QaReport, QaSeverity, check_figure, check_figure_with,
    list_journal_qa_presets, resolve_journal_qa_spec,
};
pub use types::*;

use plotato_core::{FigureSpec, TextMode};
use std::cell::Cell;
use thiserror::Error;

thread_local! {
    static ACTIVE_LAYOUT_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
}

pub(crate) struct ActiveLayoutTextModeGuard {
    prev: TextMode,
}

impl ActiveLayoutTextModeGuard {
    pub(crate) fn set(mode: TextMode) -> Self {
        let prev = ACTIVE_LAYOUT_TEXT_MODE.with(|cell| cell.replace(mode));
        Self { prev }
    }
}

impl Drop for ActiveLayoutTextModeGuard {
    fn drop(&mut self) {
        ACTIVE_LAYOUT_TEXT_MODE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_layout_text_mode() -> TextMode {
    ACTIVE_LAYOUT_TEXT_MODE.with(Cell::get)
}

/// Measure text `(width_pt, height_pt)` respecting the active [`TextMode`].
#[inline]
pub fn measure_text_for_mode(
    text: &str,
    font_size_pt: f64,
    bold: bool,
    font_family: &str,
    mode: TextMode,
) -> (f64, f64) {
    match mode {
        TextMode::MathText => {
            plotato_style::estimate_text_size_for_family(text, font_size_pt, bold, font_family)
        }
        TextMode::Typst => plotato_style::measure_typst_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            font_family,
        ),
        TextMode::Plain => plotato_style::measure_plain_text_size_for_family_styled(
            text,
            font_size_pt,
            bold,
            false,
            plotato_style::DEFAULT_LINESPACING,
            font_family,
        ),
    }
}

#[derive(Debug, Error)]
pub enum LayoutError {
    #[error("invalid grid configuration: {0}")]
    InvalidGrid(String),
    #[error("axes cell out of bounds: {0}")]
    CellOutOfBounds(String),
}

/// Deterministically solve figure geometry, data bounds, shared ticks, outer colorbars & legends.
pub fn solve_layout(spec: &FigureSpec) -> Result<LayoutResult, LayoutError> {
    solve_layout_with_text_mode(spec, spec.text_mode)
}

/// Deterministically solve figure layout using an explicit [`TextMode`] override for text metrics.
pub fn solve_layout_with_text_mode(
    spec: &FigureSpec,
    mode: TextMode,
) -> Result<LayoutResult, LayoutError> {
    let _mode_guard = ActiveLayoutTextModeGuard::set(mode);
    solver::solve(spec)
}

#[cfg(test)]
mod tests;
