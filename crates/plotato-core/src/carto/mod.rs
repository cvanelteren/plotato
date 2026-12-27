//! Pure-Rust cartographic primitives: great-circle geodesic routes, Tissot's indicatrices,
//! crisp two-tone cartographic North arrows, and latitude-aware geodesic map scalebars.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], [`AnnotationSpec`], and
//! transparent borderless [`InsetSpec`] nodes into [`AxesSpec`] so SVG, PDF, WGPU, Typst,
//! and interactive HTML render identically.

mod map_furniture;
mod scalebar;
#[cfg(test)]
mod tests;

pub use map_furniture::{
    GreatCircleConfig, NorthArrowConfig, TissotConfig, apply_great_circle, apply_north_arrow,
    apply_tissot,
};
pub use scalebar::{GeoScalebarConfig, ScalebarUnit, apply_geo_scalebar};

use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec};
use plotato_style::{Color, SpineVisibility, Theme};
use std::collections::HashSet;

// ---------------------------------------------------------------------------
// Shared Helpers
// ---------------------------------------------------------------------------

#[inline]
fn normalize_lon(lon: f64) -> f64 {
    if (lon - 180.0).abs() <= 1e-12 {
        return 180.0;
    }
    if (lon + 180.0).abs() <= 1e-12 {
        return -180.0;
    }
    let wrapped = (lon + 180.0).rem_euclid(360.0) - 180.0;
    if (wrapped + 180.0).abs() <= 1e-12 && lon > 0.0 {
        180.0
    } else {
        wrapped
    }
}

fn validate_lonlat(lon: f64, lat: f64, context: &str) -> Result<(), CoreError> {
    if !lon.is_finite() || !lat.is_finite() {
        return Err(CoreError::InvalidSpec(format!(
            "{context} coordinate must be finite, got ({lon}, {lat})"
        )));
    }
    if !(-90.0..=90.0).contains(&lat) {
        return Err(CoreError::InvalidSpec(format!(
            "{context} latitude must be in [-90, 90], got {lat}"
        )));
    }
    Ok(())
}

fn contrast_pair_for_axes(ax: &AxesSpec, theme: &Theme) -> (Color, Color) {
    let bg = match &ax.projection {
        AxesProjection::Geo {
            ocean_color: Some(c),
            ..
        } => *c,
        AxesProjection::Globe3D { ocean_color, .. } => *ocean_color,
        _ => ax.config.facecolor.unwrap_or(theme.axes_facecolor),
    };
    let lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if lum < 0.45 {
        // Dark or blueprint map -> crisp ice-white primary, deep slate secondary
        (
            Color::from_rgba8(241, 245, 249, 255),
            Color::from_rgba8(15, 23, 42, 255),
        )
    } else {
        // Light map -> deep ink primary, pure white secondary
        (
            Color::from_rgba8(30, 41, 59, 255),
            Color::from_rgba8(255, 255, 255, 255),
        )
    }
}

fn collect_used_ids(ax: &AxesSpec, used: &mut HashSet<usize>) {
    used.insert(ax.id);
    if let Some(tx) = &ax.twin_x {
        collect_used_ids(tx, used);
    }
    if let Some(ty) = &ax.twin_y {
        collect_used_ids(ty, used);
    }
    for twin in &ax.extra_twins {
        collect_used_ids(twin, used);
    }
    for panel in &ax.panels {
        collect_used_ids(&panel.axes, used);
    }
    for inset in &ax.insets {
        collect_used_ids(&inset.axes, used);
    }
}

fn next_overlay_axes_id(ax: &AxesSpec) -> usize {
    let mut used = HashSet::new();
    collect_used_ids(ax, &mut used);
    let mut candidate = 1_000_000usize
        .saturating_add(ax.id.saturating_mul(1024))
        .saturating_add(ax.insets.len());
    while used.contains(&candidate) {
        candidate = candidate.saturating_add(1);
    }
    candidate
}

fn make_transparent_overlay_axes(host: &AxesSpec, square_aspect: bool) -> AxesSpec {
    let mut overlay = AxesSpec::new(next_overlay_axes_id(host), host.cell);
    overlay.projection = AxesProjection::Cartesian2D;
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.aspect = square_aspect.then_some(1.0);
    overlay.config.facecolor = Some(Color::TRANSPARENT);
    overlay.config.spines = Some(SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    overlay.config.xticks = Some(Vec::new());
    overlay.config.yticks = Some(Vec::new());
    overlay.config.grid_x = Some(false);
    overlay.config.grid_y = Some(false);
    overlay.config.minor_ticks_x = Some(false);
    overlay.config.minor_ticks_y = Some(false);
    overlay.config.margin_x = Some(0.0);
    overlay.config.margin_y = Some(0.0);
    overlay
}
