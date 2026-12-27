use plotato_core::CoreError;
use plotato_export_pdf::PdfError;
use plotato_export_svg::SvgError;
use plotato_export_typst::TypstError;
use plotato_grammar::GrammarError;
use plotato_layout::{LayoutError, LintError};
use plotato_render_wgpu::WgpuError;
use plotato_style::StyleError;
use plotato_wasm::WasmError;
use thiserror::Error;

/// Unified error type returned by the [`plotato`](crate) facade.
///
/// Wraps errors from core specification validation, layout solving, publication
/// linting, grammar compilation, export backends, and I/O into a single enum.
///
/// # Examples
/// ```
/// use plotato::{PlotatoError, subplots};
///
/// let mut fig = subplots(1, 1);
/// let err = fig.try_axes(4).err().unwrap();
/// assert!(matches!(err, PlotatoError::InvalidAxes(4)));
/// assert!(err.to_string().contains("unknown axes index 4"));
/// ```
#[derive(Debug, Error)]
pub enum PlotatoError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),
    #[error("grammar error: {0}")]
    Grammar(#[from] GrammarError),
    #[error("style error: {0}")]
    Style(#[from] StyleError),
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("lint error: {0}")]
    Lint(#[from] LintError),
    #[error("svg export error: {0}")]
    Svg(#[from] SvgError),
    #[error("pdf export error: {0}")]
    Pdf(#[from] PdfError),
    #[error("typst export error: {0}")]
    Typst(#[from] TypstError),
    #[error("gpu render error: {0}")]
    Wgpu(#[from] WgpuError),
    #[error("html export error: {0}")]
    Html(#[from] WasmError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("unknown axes index {0}")]
    InvalidAxes(usize),
    #[error("unknown axes cell ({row}, {col})")]
    InvalidAxesCell { row: usize, col: usize },
    #[error("unsupported output format: {0}")]
    UnsupportedFormat(String),
    #[error("animation error: {0}")]
    Animation(String),
    #[cfg(feature = "polars")]
    #[error("polars error: {0}")]
    Polars(#[from] polars_core::error::PolarsError),
    #[cfg(feature = "polars")]
    #[error("unsupported polars dtype for column `{column}`: {dtype}")]
    UnsupportedPolarsDtype { column: String, dtype: String },
}
