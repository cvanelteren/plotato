//! Per-backend geographic lowering profiles, colormap/bounds resolution, and support predicates.

use crate::CoreError;
use crate::spec::{FigureSpec, SeriesSpec};
use plotato_style::{Color, Colormap, Theme};

/// Per-backend styling and algorithmic policy flags so all 4 backends stay byte-identical.
#[derive(Debug, Clone, Copy)]
pub struct GeoProfile {
    pub strict_colormap: bool,
    pub expand_constant_bounds: bool,
    pub jump_min_span: f64,
    pub fill_between_split_jumps: bool,
    pub quadmesh_1d_only: bool,
    pub quadmesh_max_dim: Option<usize>,
    pub quadmesh_default_lw: f64,
    pub quadmesh_edge_jump_check: bool,
    pub contour_auto_nice_ticks: bool,
    pub contour_pdf_bounds_first: bool,
    pub contour_clip_in_lonlat: bool,
    pub contour_line_lw_floor: f64,
    pub contour_use_linestyles: bool,
    pub contour_wgpu_lod: bool,
    pub barb_lw_fallback: f64,
    pub stream_lw_fallback: f64,
    pub circle_patch_screen_space: bool,
    pub circle_patch_non_meridian_seam: bool,
    pub support_rect_arrow_patch: bool,
    pub hline_vline_skip_none: bool,
    pub line_marker_use_theme_patch_lw: bool,
    pub supports_full_geo_series: bool,
    pub line_supports_custom_dash: bool,
}

impl GeoProfile {
    pub const SVG: Self = Self {
        strict_colormap: true,
        expand_constant_bounds: false,
        jump_min_span: 1e-9,
        fill_between_split_jumps: true,
        quadmesh_1d_only: false,
        quadmesh_max_dim: None,
        quadmesh_default_lw: 0.45,
        quadmesh_edge_jump_check: false,
        contour_auto_nice_ticks: false,
        contour_pdf_bounds_first: false,
        contour_clip_in_lonlat: true,
        contour_line_lw_floor: 0.5,
        contour_use_linestyles: false,
        contour_wgpu_lod: false,
        barb_lw_fallback: 0.0,
        stream_lw_fallback: 0.0,
        circle_patch_screen_space: false,
        circle_patch_non_meridian_seam: true,
        support_rect_arrow_patch: false,
        hline_vline_skip_none: true,
        line_marker_use_theme_patch_lw: false,
        supports_full_geo_series: true,
        line_supports_custom_dash: true,
    };

    pub const PDF: Self = Self {
        strict_colormap: false,
        expand_constant_bounds: true,
        jump_min_span: 1e-6,
        fill_between_split_jumps: true,
        quadmesh_1d_only: false,
        quadmesh_max_dim: None,
        quadmesh_default_lw: 0.45,
        quadmesh_edge_jump_check: false,
        contour_auto_nice_ticks: true,
        contour_pdf_bounds_first: true,
        contour_clip_in_lonlat: false,
        contour_line_lw_floor: 0.4,
        contour_use_linestyles: true,
        contour_wgpu_lod: false,
        barb_lw_fallback: 0.0,
        stream_lw_fallback: 0.0,
        circle_patch_screen_space: false,
        circle_patch_non_meridian_seam: false,
        support_rect_arrow_patch: true,
        hline_vline_skip_none: false,
        line_marker_use_theme_patch_lw: false,
        supports_full_geo_series: true,
        line_supports_custom_dash: false,
    };

    pub const CPU: Self = Self {
        strict_colormap: true,
        expand_constant_bounds: false,
        jump_min_span: 1e-9,
        fill_between_split_jumps: false,
        quadmesh_1d_only: true,
        quadmesh_max_dim: None,
        quadmesh_default_lw: 0.0,
        quadmesh_edge_jump_check: false,
        contour_auto_nice_ticks: true,
        contour_pdf_bounds_first: false,
        contour_clip_in_lonlat: false,
        contour_line_lw_floor: 0.0,
        contour_use_linestyles: true,
        contour_wgpu_lod: false,
        barb_lw_fallback: 0.0,
        stream_lw_fallback: 0.0,
        circle_patch_screen_space: true,
        circle_patch_non_meridian_seam: true,
        support_rect_arrow_patch: false,
        hline_vline_skip_none: true,
        line_marker_use_theme_patch_lw: false,
        supports_full_geo_series: false,
        line_supports_custom_dash: true,
    };

    pub const WGPU: Self = Self {
        strict_colormap: false,
        expand_constant_bounds: false,
        jump_min_span: 1e-9,
        fill_between_split_jumps: true,
        quadmesh_1d_only: false,
        quadmesh_max_dim: Some(360),
        quadmesh_default_lw: 0.45,
        quadmesh_edge_jump_check: true,
        contour_auto_nice_ticks: false,
        contour_pdf_bounds_first: false,
        contour_clip_in_lonlat: false,
        contour_line_lw_floor: 0.5,
        contour_use_linestyles: false,
        contour_wgpu_lod: true,
        barb_lw_fallback: 0.8,
        stream_lw_fallback: 1.0,
        circle_patch_screen_space: false,
        circle_patch_non_meridian_seam: true,
        support_rect_arrow_patch: false,
        hline_vline_skip_none: true,
        line_marker_use_theme_patch_lw: true,
        supports_full_geo_series: true,
        line_supports_custom_dash: false,
    };
}

/// Compute `(sx_scale, sy_scale, sx_sign, sy_sign)` screen vector-scaling factors for a 2D map box.
#[inline]
pub fn geo_screen_scale(
    plot_w: f64,
    plot_h: f64,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
) -> (f64, f64, f64, f64) {
    let sx_scale = plot_w / (x_bounds.1 - x_bounds.0).abs().max(1e-12);
    let sy_scale = plot_h / (y_bounds.1 - y_bounds.0).abs().max(1e-12);
    let sx_sign = if invert_x { -1.0 } else { 1.0 };
    let sy_sign = if invert_y { 1.0 } else { -1.0 };
    (sx_scale, sy_scale, sx_sign, sy_sign)
}

pub(crate) fn fallback_geo_cmap() -> Colormap {
    Colormap::by_name("viridis")
        .unwrap_or_else(|_| Colormap::from_stops("fallback", &[Color::BLACK, Color::WHITE]))
}

pub(crate) fn resolve_geo_cmap(
    spec: &FigureSpec,
    name: &str,
    fallback_name: &str,
    profile: GeoProfile,
) -> Result<Colormap, CoreError> {
    if profile.strict_colormap {
        spec.resolve_colormap(name)
    } else {
        Ok(spec
            .resolve_colormap(name)
            .or_else(|_| spec.resolve_colormap(fallback_name))
            .unwrap_or_else(|_| fallback_geo_cmap()))
    }
}

pub(crate) fn resolve_geo_bounds(
    values: &[f64],
    vmin: Option<f64>,
    vmax: Option<f64>,
    expand_constant: bool,
) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    let (dmin, dmax) = if !lo.is_finite() || !hi.is_finite() {
        (0.0, 1.0)
    } else if expand_constant && (hi - lo).abs() < 1e-15 {
        (lo - 0.5, hi + 0.5)
    } else {
        (lo, hi)
    };
    if expand_constant {
        (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
    } else {
        (
            vmin.filter(|v| v.is_finite()).unwrap_or(dmin),
            vmax.filter(|v| v.is_finite()).unwrap_or(dmax),
        )
    }
}

/// Return `true` when `series` is a filled 2D gridded geographic overlay drawn underneath land polygons.
pub fn is_filled_geo_grid(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoMesh { .. }
            | SeriesSpec::Image { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
            | SeriesSpec::TriColor { .. }
            | SeriesSpec::TriContour { filled: true, .. }
            | SeriesSpec::HexBin { .. }
    )
}

/// Return `true` when `series` is a filled 2D gridded overlay supported by `cpu_direct`.
pub fn is_cpu_direct_geo_grid(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::QuadMesh { .. }
            | SeriesSpec::Image { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

/// Return `true` when `series` is supported by the `cpu_direct` geographic fast path.
pub fn is_cpu_direct_geo_series_supported(
    spec: &FigureSpec,
    theme: &Theme,
    series: &SeriesSpec,
) -> bool {
    match series {
        SeriesSpec::Line { .. } | SeriesSpec::FillBetween { .. } => true,
        SeriesSpec::Scatter {
            c_values, colormap, ..
        } => {
            if c_values.is_some() {
                let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                spec.resolve_colormap(name).is_ok()
            } else {
                true
            }
        }
        SeriesSpec::Contour { colormap, .. } | SeriesSpec::Image { colormap, .. } => {
            spec.resolve_colormap(colormap).is_ok()
        }
        SeriesSpec::QuadMesh {
            x_edges,
            y_edges,
            nrows,
            ncols,
            colormap,
            ..
        } => {
            x_edges.len() == ncols + 1
                && y_edges.len() == nrows + 1
                && spec.resolve_colormap(colormap).is_ok()
        }
        SeriesSpec::GeoRaster {
            rgba: Some(_),
            source_crs: None,
            affine: None,
            ..
        } => true,
        _ => false,
    }
}
