//! Native categorical plot geometry and layout in pure Rust.
//!
//! Provides deterministic Clarke-Eklund collision-avoiding **beeswarm** placement
//! and dodged **grouped boxplot** / **grouped violin** layout that emit native
//! [`SeriesSpec::Scatter`], [`SeriesSpec::BoxPlot`], and [`SeriesSpec::ViolinPlot`]
//! primitives into [`AxesSpec`], so every Plotato backend (`wgpu`, SVG, PDF,
//! Typst, HTML) renders them identically.

mod beeswarm;
mod grouped;
#[cfg(test)]
mod tests;

#[cfg(test)]
use beeswarm::splitmix64_next;
pub use beeswarm::*;
pub use grouped::*;
