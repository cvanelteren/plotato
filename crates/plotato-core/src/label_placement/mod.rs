//! Pure-Rust deterministic smart label placement (`adjust_text` / `ggrepel`-style
//! bounding-box collision avoidance with optional leader/callout connectors).
//!
//! Operates strictly in plot-box typographic point coordinates (respecting all
//! [`ScaleKind`] transforms including `Linear`, `Log`, `Symlog`, `Logicle`, etc.)
//! with zero randomness: repeated invocations on identical inputs produce
//! bit-identical output.

mod adjust_text;
mod boxes;
mod solver;
#[cfg(test)]
mod tests;

pub use adjust_text::{apply_adjust_text, apply_adjust_text_with_bounds, collect_axes_obstacles};
pub use boxes::{LabelPlacementConfig, LabelPlacementInput, PlacedLabel};
pub use solver::place_labels_2d;
