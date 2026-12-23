//! Binary and ternary phase-diagram tie-lines with exact lever-rule fractions,
//! plus a pure-Rust 2D skeletal chemical structure renderer.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], [`AnnotationSpec`],
//! and optional 1:1 [`InsetSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, CPU,
//! Typst, and interactive HTML render identically:
//! - [`apply_tie_line`] and [`apply_ternary_tie_line`] — binary isothermal and
//!   barycentric ternary tie-lines with overall composition markers, exact lever-rule
//!   phase fractions (`f_alpha + f_beta = 1`), and optional lever-arm caliper brackets
//!   with percentage labels.
//! - [`Molecule2D`], [`Atom2D`], [`Bond2D`], [`BondOrder`], and [`apply_molecule2d`] —
//!   pure-Rust 2D skeletal structure primitive supporting single, double, triple,
//!   aromatic, filled-wedge, and hashed-dash bonds, CPK heteroatom coloring,
//!   implicit skeletal carbons, white-halo element labels, direct or inset placement,
//!   and built-in presets (`benzene`, `caffeine`, `aspirin`, `water`).

use super::{
    configure_blank_axes, halo_color_for_axes, make_annotation, make_fill_between,
    make_line_series, make_scatter_series, sanitize_alpha, sanitize_positive, srgb_hex,
    trimmed_non_empty, validate_finite, validate_non_negative_finite, validate_positive_finite,
    with_halo,
};
use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, InsetSpec, PatchSpec, SeriesSpec};
use crate::ternary::{SQRT3_OVER_2, barycentric_to_cartesian};
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

mod molecule;
mod phase;
mod structure;

pub use molecule::{
    Atom2D, Bond2D, BondOrder, Molecule2D, Molecule2DConfig, MoleculePlacement, cpk_color,
};
pub use phase::{
    LeverRuleResult, TieLineConfig, apply_ternary_tie_line, apply_tie_line, compute_lever_rule,
    compute_ternary_lever_rule,
};
pub use structure::apply_molecule2d;

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests;
