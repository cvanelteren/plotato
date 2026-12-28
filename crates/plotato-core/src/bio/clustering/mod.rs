//! Fast pure-Rust hierarchical agglomerative clustering and dendrogram layout.
//!
//! Implements NaN/Inf-safe pairwise dissimilarity computation, $O(n^2)$
//! Nearest-Neighbor Chain Lance-Williams agglomerative clustering, deterministic
//! leaf ordering (canonical subtree-size orientation refined by optimal
//! adjacent-pair subtree flipping), and standard [`AxesSpec`] dendrogram emission
//! aligned pixel-for-pixel with Plotato heatmap cells `0..n_leaves`.
//!
//! All plotting primitives emit standard [`crate::spec::SeriesSpec::Line`] nodes into
//! [`AxesSpec`] so SVG, PDF, WGPU, CPU PNG, Typst, and interactive HTML render
//! identically.

#[allow(unused_imports)]
use crate::spec::AxesSpec;
mod linkage;
mod metric;
#[cfg(test)]
mod tests;

#[cfg(test)]
use linkage::lance_williams;
pub use linkage::*;
#[cfg(test)]
use metric::row_distance;
pub use metric::*;
