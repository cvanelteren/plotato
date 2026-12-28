//! Shared Polar and Taylor diagram coordinate mapping, grid/label geometry, and series lowering.
//!
//! Backends (SVG, PDF, CPU-direct, WGPU) implement [`PolarSink`] (and [`taylor_series::TaylorSink`]
//! for clipped Taylor series) with a constants-only [`PolarProfile`] so existing per-backend
//! output remains byte-identical while eliminating duplicated geometry and `SeriesSpec` dispatch.

pub mod bands_stems;
pub mod contour_quiver;
pub mod frame;
pub mod grid;
pub mod labels;
pub mod series;
pub mod taylor;
pub mod taylor_series;

use crate::{AxesSpec, CoreError, FigureSpec, SeriesSpec};
use plotato_style::{Color, Colormap, HatchPattern, LineCap, LineStyle, MarkerShape, Theme};

pub use bands_stems::{lower_polar_errorbar, lower_polar_fill_between, lower_polar_stem};
pub use contour_quiver::{
    append_polar_subdivided_edge, lower_polar_contour, lower_polar_quiver, polar_resolve_vmin_vmax,
};
pub use frame::{PolarFrame, PolarFrameMode};
pub use grid::{
    PolarAccentColors, compute_polar_spokes, format_polar_deg_label, resolve_pdf_ring_vals,
    resolve_polar_radial_ticks,
};
pub use labels::{
    PolarTextItem, compute_polar_axis_titles, compute_polar_radial_labels,
    compute_polar_radial_labels_pdf, compute_polar_theta_labels,
};
pub use series::{
    lower_polar_bar, lower_polar_histogram, lower_polar_line, lower_polar_quadmesh,
    lower_polar_scatter,
};
pub use taylor::{
    TaylorMapper, TaylorPdfGeom, TaylorSegment, TaylorThetaUnit, clip_segment_to_taylor,
    clip_segment_to_taylor_multi, format_taylor_angle_tick_pdf, format_taylor_corr_val,
    format_taylor_theta_tick_svg, format_taylor_tick_wgpu, taylor_arc_thetas_pdf,
    taylor_circle_geometry, taylor_corr_samples_svg, taylor_diagram_geometry, taylor_pdf_geometry,
    taylor_spoke_entries_wgpu,
};
pub use taylor_series::{TaylorMarker, TaylorSink, try_lower_taylor_series};

/// Bar wedge construction variant matching each backend's exact historical behavior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolarBarMode {
    Svg,
    Cpu,
    Pdf,
    Wgpu,
}

/// Per-backend constants and feature flags for polar series lowering.
#[derive(Clone, Copy, Debug)]
pub struct PolarProfile {
    pub line_step_pre_post: bool,
    pub line_step_mid: bool,
    pub line_use_custom_dash: bool,
    pub line_edgewidth_use_theme: bool,
    pub scatter_use_finite_minmax: bool,
    pub bar_mode: PolarBarMode,
    pub supports_histogram: bool,
    pub supports_quadmesh: bool,
    pub supports_stem: bool,
    pub supports_quiver: bool,
    pub fill_between_split_gaps: bool,
    pub errorbar_cpu_simple: bool,
    pub errorbar_check_inner_r: bool,
    pub stem_interleave_markers: bool,
    pub contour_filled_clip_screen_space: bool,
    pub contour_clip_pdf_order: bool,
    pub contour_use_span_pad: bool,
    pub contour_line_subdivide: bool,
    pub contour_line_use_linestyles: bool,
}

/// Default profile matching SVG polar rendering.
pub const POLAR_PROFILE_SVG: PolarProfile = PolarProfile {
    line_step_pre_post: true,
    line_step_mid: true,
    line_use_custom_dash: false,
    line_edgewidth_use_theme: false,
    scatter_use_finite_minmax: false,
    bar_mode: PolarBarMode::Svg,
    supports_histogram: false,
    supports_quadmesh: false,
    supports_stem: true,
    supports_quiver: true,
    fill_between_split_gaps: true,
    errorbar_cpu_simple: false,
    errorbar_check_inner_r: false,
    stem_interleave_markers: true,
    contour_filled_clip_screen_space: false,
    contour_clip_pdf_order: false,
    contour_use_span_pad: false,
    contour_line_subdivide: true,
    contour_line_use_linestyles: false,
};

/// Profile matching direct `tiny-skia` CPU polar rendering.
pub const POLAR_PROFILE_CPU: PolarProfile = PolarProfile {
    line_step_mid: false,
    line_use_custom_dash: true,
    bar_mode: PolarBarMode::Cpu,
    supports_histogram: true,
    supports_quadmesh: true,
    supports_stem: false,
    supports_quiver: false,
    fill_between_split_gaps: false,
    errorbar_cpu_simple: true,
    contour_filled_clip_screen_space: true,
    contour_line_subdivide: false,
    contour_line_use_linestyles: true,
    ..POLAR_PROFILE_SVG
};

/// Profile matching PDF polar rendering.
pub const POLAR_PROFILE_PDF: PolarProfile = PolarProfile {
    line_step_pre_post: false,
    line_step_mid: false,
    scatter_use_finite_minmax: true,
    bar_mode: PolarBarMode::Pdf,
    contour_clip_pdf_order: true,
    ..POLAR_PROFILE_SVG
};

/// Profile matching WGPU polar tessellation.
pub const POLAR_PROFILE_WGPU: PolarProfile = PolarProfile {
    line_step_pre_post: false,
    line_step_mid: false,
    line_edgewidth_use_theme: true,
    bar_mode: PolarBarMode::Wgpu,
    fill_between_split_gaps: false,
    errorbar_check_inner_r: true,
    stem_interleave_markers: false,
    contour_use_span_pad: true,
    ..POLAR_PROFILE_SVG
};

/// Stroke styling for lowered polar polylines.
#[derive(Clone, Copy, Debug)]
pub struct PolarLineStyle<'a> {
    pub color: Color,
    pub linewidth: f64,
    pub linestyle: LineStyle,
    pub dash_pattern: Option<&'a [f64]>,
    pub dash_offset: Option<f64>,
    pub capstyle: Option<LineCap>,
    pub alpha: f32,
}

/// Geometry of a single polar bar, histogram, or quadmesh wedge.
#[derive(Clone, Copy, Debug)]
pub struct PolarWedge {
    pub r_in_px: f64,
    pub r_out_px: f64,
    pub sa: f64,
    pub sb: f64,
    pub th: f64,
    pub half_w: f64,
    pub r0_data: f64,
    pub r1_data: f64,
}

/// Fill, edge, and hatch styling for polar wedges and fill-between bands.
#[derive(Clone, Copy, Debug)]
pub struct PolarWedgeStyle {
    pub fill: Color,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub alpha: f32,
    pub hatch: HatchPattern,
    pub is_quadmesh: bool,
}

/// Arguments for stroking a circular arc or full circle centered at the polar origin.
#[derive(Clone, Copy, Debug)]
pub struct PolarArcStyle {
    pub radius_px: f64,
    pub sa: f64,
    pub sb: f64,
    pub is_full_circle: bool,
    pub color: Color,
    pub width: f64,
    pub alpha: f32,
    pub is_stem_baseline: bool,
}

/// Arguments for drawing a single polar quiver arrow.
#[derive(Clone, Copy, Debug)]
pub struct PolarQuiverArrow {
    pub tail: (f64, f64),
    pub tip: (f64, f64),
    pub color: Color,
    pub linewidth: f64,
    pub head_length: f64,
    pub head_width: f64,
    pub alpha: f32,
}

/// Backend drawing sink for shared polar series lowering.
pub trait PolarSink {
    /// Backend-specific constants and feature flags.
    const PROFILE: PolarProfile = POLAR_PROFILE_SVG;

    /// Active polar coordinate frame.
    fn frame(&self) -> &PolarFrame;

    /// Active axes specification.
    fn axes(&self) -> &AxesSpec;

    /// Active theme.
    fn theme(&self) -> &Theme;

    /// Resolve a colormap by name according to the backend's error/fallback policy.
    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        spec.resolve_colormap(name)
    }

    /// Optional `(sx, sy)` pixel scale applied before screen-space contour clipping (`cpu_direct`).
    #[inline]
    fn screen_pixel_scale(&self) -> Option<(f64, f64)> {
        None
    }

    /// Stroke one or more contiguous polyline runs (each with at least 2 points).
    fn stroke_polyline_runs(&mut self, runs: &[Vec<(f64, f64)>], style: PolarLineStyle<'_>);

    /// Stroke a single straight segment with round caps (error whiskers, caps, stems).
    fn stroke_segment(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        color: Color,
        width: f64,
        alpha: f32,
    );

    /// Stroke a circular arc or full circle centered at the polar origin.
    fn stroke_arc(&mut self, arc: PolarArcStyle);

    /// Draw a batch of markers `(px, py, diameter_pt, fill_color)`.
    fn markers(
        &mut self,
        marker: MarkerShape,
        pts: &[(f64, f64, f64, Color)],
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        is_scatter: bool,
    );

    /// Optional hook to pre-register a hatch pattern once for a multi-element bar/band series.
    fn begin_hatch(
        &mut self,
        _fill: Color,
        _edgecolor: Option<Color>,
        _alpha: f32,
        _hatch: HatchPattern,
    ) {
    }

    /// Draw a single polar bar, histogram, or quadmesh wedge.
    fn bar_wedge(&mut self, wedge: PolarWedge, style: PolarWedgeStyle);

    /// Draw a filled band between paired `top` and `bot` point runs (`FillBetween`).
    fn fill_between_band(&mut self, top: &[(f64, f64)], bot: &[(f64, f64)], style: PolarWedgeStyle);

    /// Prepare storage for `bands.len()` filled contour bands.
    fn begin_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32);

    /// Append one mapped polygon (`pts.len() >= 3`) to filled contour band `band_idx`.
    fn push_contour_band_poly(&mut self, band_idx: usize, pts: &[(f64, f64)]);

    /// Flush all accumulated filled contour bands.
    fn finish_contour_bands(&mut self, bands: &[(f64, f64, Color)], alpha: f32);

    /// Emit all polyline runs for a single contour line level.
    fn contour_level_polylines(
        &mut self,
        runs: &[Vec<(f64, f64)>],
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        neg_dashed: bool,
        alpha: f32,
    );

    /// Draw a single polar quiver arrow from `arrow.tail` to `arrow.tip`.
    fn quiver_arrow(&mut self, arrow: PolarQuiverArrow);
}

/// Lower any supported polar `SeriesSpec` onto `sink`.
///
/// Returns `Ok(true)` if the series variant was handled by `polar_marks`, or `Ok(false)` if
/// unsupported on this backend profile.
pub fn try_lower_polar_series(
    spec: &FigureSpec,
    series: &SeriesSpec,
    sink: &mut impl PolarSink,
) -> Result<bool, CoreError> {
    match series {
        SeriesSpec::Line { .. } => {
            lower_polar_line(series, sink);
            Ok(true)
        }
        SeriesSpec::Scatter { .. } => {
            lower_polar_scatter(spec, series, sink)?;
            Ok(true)
        }
        SeriesSpec::Bar { .. } => {
            lower_polar_bar(series, sink);
            Ok(true)
        }
        SeriesSpec::Histogram { .. } => Ok(lower_polar_histogram(series, sink)),
        SeriesSpec::FillBetween { .. } => {
            lower_polar_fill_between(series, sink);
            Ok(true)
        }
        SeriesSpec::ErrorBar { .. } => {
            lower_polar_errorbar(series, sink);
            Ok(true)
        }
        SeriesSpec::Stem { .. } => Ok(lower_polar_stem(series, sink)),
        SeriesSpec::Contour { .. } => {
            lower_polar_contour(spec, series, sink)?;
            Ok(true)
        }
        SeriesSpec::Quiver { .. } => Ok(lower_polar_quiver(series, sink)),
        SeriesSpec::QuadMesh { .. } => lower_polar_quadmesh(spec, series, sink),
        _ => Ok(false),
    }
}

/// Returns `true` when `series` can be directly rasterized in polar coordinates by `cpu_direct`.
pub fn cpu_polar_series_supported(spec: &FigureSpec, theme: &Theme, series: &SeriesSpec) -> bool {
    match series {
        SeriesSpec::Line { .. }
        | SeriesSpec::Bar { .. }
        | SeriesSpec::FillBetween { .. }
        | SeriesSpec::ErrorBar { .. }
        | SeriesSpec::Histogram { .. } => true,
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
        SeriesSpec::Contour { colormap, .. } => spec.resolve_colormap(colormap).is_ok(),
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
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FigureSpec;
    use plotato_style::Theme;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn polar_frame_maps_angles_and_radii_across_modes() {
        let ax = FigureSpec::subplots(1, 1).axes.remove(0);
        let pb = [0.0, 0.0, 200.0, 200.0];
        let theme = Theme::default();

        let svg = PolarFrame::from_axes_svg(pb, (0.0, 10.0), &ax);
        let wgpu = PolarFrame::from_axes_wgpu(pb, (0.0, 10.0), &ax);
        let pdf = PolarFrame::from_axes_pdf(pb, (0.0, 10.0), &ax, &theme);

        for frame in [svg, wgpu, pdf] {
            let (x0, y0) = frame.map_point(0.0, 10.0).unwrap();
            assert!((x0 - (frame.cx + frame.radius)).abs() < 1e-9);
            assert!((y0 - frame.cy).abs() < 1e-9);

            let (x90, y90) = frame.map_point(FRAC_PI_2, 10.0).unwrap();
            assert!((x90 - frame.cx).abs() < 1e-9);
            assert!((y90 - (frame.cy - frame.radius)).abs() < 1e-9);
        }
    }

    #[test]
    fn polar_spokes_and_taylor_clipping_handle_sectors_and_quadrants() {
        let mut ax = FigureSpec::subplots(1, 1).axes.remove(0);
        ax.config.polar.thetalim = Some((0.0, 90.0));
        let frame = PolarFrame::from_axes_svg([0.0, 0.0, 200.0, 200.0], (0.0, 1.0), &ax);
        let (step, spokes) = compute_polar_spokes(&frame, &ax);
        assert_eq!(step, 30.0);
        assert_eq!(spokes, vec![0.0, 30.0, 60.0, 90.0]);

        let tm = TaylorMapper::new([0.0, 0.0, 200.0, 200.0], (0.0, 2.0), 1);
        assert!(tm.contains_data(1.0, 1.0));
        assert!(!tm.contains_data(-0.5, 1.0));
        assert!(!tm.contains_data(2.0, 2.0));
        let clipped = clip_segment_to_taylor((-1.0, 0.5), (3.0, 0.5), 2.0, 1).unwrap();
        assert!(clipped.0.0 >= -1e-6);
        assert!(clipped.1.0.hypot(clipped.1.1) <= 2.0 + 1e-6);

        assert_eq!(format_taylor_corr_val(0.95, 1e-6), "0.95");
        assert_eq!(format_taylor_corr_val(0.0, 1e-6), "0.0");
    }
}
