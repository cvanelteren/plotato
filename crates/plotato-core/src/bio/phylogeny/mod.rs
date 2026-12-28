//! Pure-Rust Newick parser and phylogenetic tree visualization primitives.
//!
//! All rendering emits standard [`SeriesSpec`], [`PatchSpec`], and [`AnnotationSpec`]
//! nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU raster, Typst, and interactive HTML
//! backends produce identical geometry:
//! - [`parse_newick`] parses standard Newick strings including quoted labels, escaped
//!   quotes, branch lengths (including scientific notation), internal node bootstrap or
//!   posterior support values (such as `)95:0.12` or `)0.98:0.04`), polytomies, comments,
//!   arbitrary whitespace, and trailing semicolons.
//! - [`apply_phylo_tree`] computes tidy (optionally ladderized) leaf ordering and node
//!   coordinates for [`PhyloLayoutKind::Rectangular`], [`PhyloLayoutKind::Cladogram`],
//!   and [`PhyloLayoutKind::Circular`] trees, renders orthogonal branches or radial arcs
//!   plus spokes, internal support badges, clade highlight boxes or wedges, and crisp
//!   tip labels, and returns `(tip_name, x, y)` coordinates so callers can align tip
//!   heatmaps or bar charts directly beside the tree.

mod layout_emit;
mod newick;
mod topology;

pub use layout_emit::apply_phylo_tree;
pub use newick::{
    CladeHighlight, PhyloConfig, PhyloLayoutKind, PhyloNode, PhyloTree, parse_newick,
};

#[cfg(test)]
mod tests;
