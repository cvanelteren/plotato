use super::super::*;

/// Axis limit and tick-label sharing policy across subplot grid rows and columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShareMode {
    None,
    /// Hide interior ticks/labels on aligned columns (x) / rows (y) and synchronize limits.
    Auto,
    All,
    Row,
    Col,
}

/// Subplot grid geometry, sizing ratios, padding, outer row/column labels, and axis sharing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GridSpec {
    /// Number of subplot rows in the grid (must be `>= 1`).
    pub nrows: usize,
    /// Number of subplot columns in the grid (must be `>= 1`).
    pub ncols: usize,
    /// Relative column width weights (length must equal `ncols`).
    pub width_ratios: Vec<f64>,
    /// Relative row height weights (length must equal `nrows`).
    pub height_ratios: Vec<f64>,
    /// Physical width in inches of a single reference subplot cell.
    pub ref_width_in: f64,
    /// `width / height` aspect ratio for a single reference cell (default `1.0`, matching UltraPlot).
    pub ref_aspect: f64,
    /// Horizontal (x-axis) sharing policy across subplot columns.
    pub share_x: ShareMode,
    /// Vertical (y-axis) sharing policy across subplot rows.
    pub share_y: ShareMode,
    /// Whether identical x-axis labels across a row collapse into a single spanning label.
    pub span_x: bool,
    /// Whether identical y-axis labels across a column collapse into a single spanning label.
    pub span_y: bool,
    /// Default spacing in points between adjacent subplot cells.
    pub inner_pad_pt: f64,
    /// Default outer margin in points around the subplot grid perimeter.
    pub outer_pad_pt: f64,
    /// Whether to align panel titles horizontally across subplots in the same row.
    #[serde(default)]
    pub align_row_titles: bool,
    /// Optional explicit horizontal spacing override in points between columns.
    #[serde(default)]
    pub wspace_pt: Option<f64>,
    /// Optional explicit vertical spacing override in points between rows.
    #[serde(default)]
    pub hspace_pt: Option<f64>,
    /// Optional explicit left figure margin in points.
    #[serde(default)]
    pub left_pad_pt: Option<f64>,
    /// Optional explicit right figure margin in points.
    #[serde(default)]
    pub right_pad_pt: Option<f64>,
    /// Optional explicit top figure margin in points.
    #[serde(default)]
    pub top_pad_pt: Option<f64>,
    /// Optional explicit bottom figure margin in points.
    #[serde(default)]
    pub bottom_pad_pt: Option<f64>,
    /// Optional per-row outer labels placed along the left side of the grid.
    #[serde(default)]
    pub left_labels: Vec<String>,
    /// Optional per-row outer labels placed along the right side of the grid.
    #[serde(default)]
    pub right_labels: Vec<String>,
    /// Optional per-column outer labels placed along the top of the grid.
    #[serde(default)]
    pub top_labels: Vec<String>,
    /// Optional per-column outer labels placed along the bottom of the grid.
    #[serde(default)]
    pub bottom_labels: Vec<String>,
    /// Optional UltraPlot numeric sharing level (`0..=4`) controlling x-axis limit/tick/label sharing.
    #[serde(default)]
    pub share_x_level: Option<u8>,
    /// Optional UltraPlot numeric sharing level (`0..=4`) controlling y-axis limit/tick/label sharing.
    #[serde(default)]
    pub share_y_level: Option<u8>,
    /// Whether to align axis labels across rows and columns to a shared baseline.
    #[serde(default)]
    pub align_labels: bool,
    /// Optional default gap in points between a host axes and its docked marginal panels.
    #[serde(default)]
    pub panel_pad_pt: Option<f64>,
}

impl GridSpec {
    /// Construct a uniform `nrows x ncols` [`GridSpec`] sized from `theme` defaults.
    pub fn new(nrows: usize, ncols: usize, theme: &Theme) -> Self {
        Self {
            nrows,
            ncols,
            width_ratios: vec![1.0; ncols],
            height_ratios: vec![1.0; nrows],
            ref_width_in: theme.ref_width_in,
            ref_aspect: 1.0,
            share_x: ShareMode::Auto,
            share_y: ShareMode::Auto,
            span_x: true,
            span_y: true,
            inner_pad_pt: theme.inner_pad_em * theme.font_size,
            outer_pad_pt: theme.outer_pad_em * theme.font_size,
            align_row_titles: false,
            wspace_pt: None,
            hspace_pt: None,
            left_pad_pt: None,
            right_pad_pt: None,
            top_pad_pt: None,
            bottom_pad_pt: None,
            left_labels: Vec::new(),
            right_labels: Vec::new(),
            top_labels: Vec::new(),
            bottom_labels: Vec::new(),
            share_x_level: None,
            share_y_level: None,
            align_labels: false,
            panel_pad_pt: None,
        }
    }
}

/// Zero-based row/column slot and span occupied by an axes in a [`GridSpec`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridCell {
    /// Zero-based starting row index (top = `0`).
    pub row: usize,
    /// Zero-based starting column index (left = `0`).
    pub col: usize,
    /// Number of consecutive grid rows spanned by this axes (`>= 1`).
    pub rowspan: usize,
    /// Number of consecutive grid columns spanned by this axes (`>= 1`).
    pub colspan: usize,
}

/// Configuration for automatic sequential subplot labels (e.g. `a`, `A`, `(a)`, `a.`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbcConfig {
    /// Format template controlling label case and punctuation (e.g. `"a"`, `"A"`, `"(a)"`, `"a."`).
    pub style: String, // e.g. "a", "A", "(a)", "a."
    /// Placement location of the panel label relative to each axes frame.
    pub loc: AbcLocation,
}

impl Default for AbcConfig {
    fn default() -> Self {
        Self {
            style: "a".to_string(),
            loc: AbcLocation::UpperLeftOuter,
        }
    }
}

/// Placement anchor for automatic subplot `abc` panel labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbcLocation {
    UpperLeftOuter,
    CenterOuter,
    UpperRightOuter,
    OuterLeft,
    OuterRight,
    UpperLeftInner,
    UpperCenterInner,
    UpperRightInner,
    LowerLeftInner,
    LowerCenterInner,
    LowerRightInner,
}
