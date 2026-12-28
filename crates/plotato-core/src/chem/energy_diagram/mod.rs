//! Publication-ready reaction coordinate and potential energy surface (PES) diagrams in pure Rust.
//!
//! Emits standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`] primitives into
//! [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF, Typst, and interactive HTML render identically:
//! - Crisp thick horizontal level bars for reactants, intermediates, transition states, and products.
//! - Dashed, solid, or smooth zero-slope Hermite cubic spline connectors (textbook Gaussian / DFT
//!   PES look) with $C^1$ continuity at horizontal level endpoints.
//! - Auto-formatted numeric energy values and state labels with automatic deduplication for shared
//!   endpoints and 2D collision-avoidant vertical offsets when multiple pathways overlap.
//! - Optional double-headed vertical activation-barrier ($\Delta G^\ddagger$) and reaction-energy
//!   ($\Delta H$ / $\Delta G$) brackets with dashed witness lines.
//! - Clean left/bottom spines with hidden reaction-coordinate x-ticks and Plotato-standard math
//!   axis labels.

mod emit;
mod label_avoidance;
mod model;

pub use emit::apply_energy_diagram;
pub use model::{
    ConnectorStyle, EnergyBracket, EnergyDiagramConfig, EnergyPathway, EnergyState,
    hermite_connector,
};

#[cfg(test)]
mod tests;
