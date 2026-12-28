//! Publication-grade pure-Rust distribution plots: **Raincloud** and **Ridgeline (Joy)** plots.
//!
//! All statistical transforms reuse [`compute_kde`], [`compute_box_stats`], and
//! [`compute_beeswarm_offsets`] / [`compute_beeswarm_offsets_elliptical`] from
//! `stats.rs` and `categorical.rs` with zero duplicated math. Emitted geometry uses
//! native [`PatchSpec`] and [`SeriesSpec`] primitives so every Plotato backend
//! (`wgpu`, CPU raster, SVG, PDF, Typst, HTML) renders identically.

#[allow(unused_imports)]
use crate::categorical::{compute_beeswarm_offsets, compute_beeswarm_offsets_elliptical};
#[allow(unused_imports)]
use crate::spec::{PatchSpec, SeriesSpec};
#[allow(unused_imports)]
use crate::stats::{compute_box_stats, compute_kde};
mod raincloud;
mod ridgeline;
#[cfg(test)]
mod tests;

pub use raincloud::*;
pub use ridgeline::*;
