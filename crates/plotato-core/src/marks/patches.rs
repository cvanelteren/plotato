//! Shared 2D Cartesian patch lowering helpers and entry point (populated in PR-DL-2).

use super::{MarkSink, Scalar};
use crate::PatchSpec;
use plotato_style::{HatchPattern, Theme};

/// Resolve a series/patch hatch pattern against the enclosing axes default hatch.
#[inline]
pub const fn effective_hatch(primary: HatchPattern, fallback: HatchPattern) -> HatchPattern {
    if matches!(primary, HatchPattern::None) {
        fallback
    } else {
        primary
    }
}

/// Normalize two opposite corner points into `[x, y, width, height]`.
#[inline]
pub fn rect_from_corners<S: Scalar>(a: (S, S), b: (S, S)) -> [S; 4] {
    [
        a.0.min_of(b.0),
        a.1.min_of(b.1),
        (b.0 - a.0).abs_of(),
        (b.1 - a.1).abs_of(),
    ]
}

/// Lower a Cartesian patch that has a shared mark implementation; returns `false` when it has none
/// yet. PR-DL-2 populates Tier-1 Cartesian patches (`HLine`, `VLine`, `HSpan`, `VSpan`, `Rect`,
/// `Circle`, `Polygon`).
pub fn lower_patch<K: MarkSink>(
    _patch: &PatchSpec,
    _axes_hatch: HatchPattern,
    _theme: &Theme,
    _k: &mut K,
) -> bool {
    false
}
