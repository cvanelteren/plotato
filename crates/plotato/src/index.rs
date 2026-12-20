use plotato_core::FigureSpec;

use crate::error::PlotatoError;

/// Subplot selector accepted by [`Figure::axes`](crate::Figure::axes) and
/// [`Figure::try_axes`](crate::Figure::try_axes).
///
/// Supports both 0-based flat row-major indexing (`usize`) and 0-based 2D
/// `(row, col)` indexing (`(usize, usize)`), including spanning mosaic cells,
/// mirroring Plotato's Python `axs[i]` / `axs[row, col]` interface.
pub trait AxesIndex: Copy + std::fmt::Debug {
    /// Resolve this selector to a concrete axes id within `spec`.
    fn resolve(self, spec: &FigureSpec) -> Result<usize, PlotatoError>;
}

impl AxesIndex for usize {
    fn resolve(self, spec: &FigureSpec) -> Result<usize, PlotatoError> {
        spec.axes
            .get(self)
            .map(|ax| ax.id)
            .ok_or(PlotatoError::InvalidAxes(self))
    }
}

impl AxesIndex for (usize, usize) {
    fn resolve(self, spec: &FigureSpec) -> Result<usize, PlotatoError> {
        let (row, col) = self;
        if row >= spec.grid.nrows || col >= spec.grid.ncols {
            return Err(PlotatoError::InvalidAxesCell { row, col });
        }
        if let Some(ax) = spec.axes.iter().find(|ax| {
            row >= ax.cell.row
                && row < ax.cell.row.saturating_add(ax.cell.rowspan)
                && col >= ax.cell.col
                && col < ax.cell.col.saturating_add(ax.cell.colspan)
        }) {
            return Ok(ax.id);
        }
        Err(PlotatoError::InvalidAxesCell { row, col })
    }
}
