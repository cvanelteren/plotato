//! Shared geographic series and patch lowering (`GeoSink`, `try_lower_geo_series`,
//! `try_lower_geo_patch`) unifying SVG, PDF, CPU-direct, and WGPU geographic backends.

mod basic;
mod contours;
mod fields;
mod profile;
mod tricontour;
mod vectors;

use crate::CoreError;
use crate::norm::ColorNorm;
use crate::spec::{FigureSpec, Interpolation, SeriesSpec};
use plotato_geo::GeoProjection;
use plotato_geo::crs::InputCrs;
use plotato_geo::geo_marks::GeoExtentClip;
use plotato_style::{Color, HatchPattern, LineCap, LineStyle, MarkerShape, Theme};

pub use basic::{
    lower_geo_fill_between, lower_geo_hexbin, lower_geo_line, lower_geo_scatter,
    try_lower_geo_patch,
};
pub use contours::lower_geo_contour;
pub use fields::{lower_geo_image, lower_geo_mesh, lower_geo_quadmesh, lower_geo_tricolor};
pub use profile::{
    GeoProfile, geo_screen_scale, is_cpu_direct_geo_grid, is_cpu_direct_geo_series_supported,
    is_filled_geo_grid,
};
pub(crate) use profile::{resolve_geo_bounds, resolve_geo_cmap};
pub use tricontour::lower_geo_tricontour;
pub use vectors::{lower_geo_barbs, lower_geo_quiver, lower_geo_streamplot};

/// Geographic projection and extent context for lowering series/patches.
#[derive(Debug, Clone, Copy)]
pub struct GeoCtx {
    pub projection: GeoProjection,
    pub center_lon: f64,
    pub lonlim: Option<(f64, f64)>,
    pub latlim: Option<(f64, f64)>,
    pub boundinglat: Option<f64>,
    pub round_boundary: bool,
    pub extent_clip: bool,
}

impl GeoCtx {
    /// Return optional [`GeoExtentClip`] when `self.extent_clip` is enabled.
    #[inline]
    pub fn clip(&self) -> Option<GeoExtentClip> {
        self.extent_clip.then_some(GeoExtentClip {
            lonlim: self.lonlim,
            latlim: self.latlim,
            boundinglat: self.boundinglat,
            round_boundary: self.round_boundary,
        })
    }
}

/// Stroke style passed to [`GeoSink::stroke_geo_polylines`].
#[derive(Debug, Clone, Copy)]
pub struct GeoLineStyle<'a> {
    pub color: Color,
    pub linewidth: f64,
    pub linestyle: LineStyle,
    pub dash_pattern: Option<&'a [f64]>,
    pub dash_offset: Option<f64>,
    pub capstyle: Option<LineCap>,
    pub alpha: f32,
    pub round_caps: bool,
}

/// Fill/edge/hatch styling passed to [`GeoSink::fill_between_begin`] and [`GeoSink::fill_between_run`].
#[derive(Debug, Clone, Copy)]
pub struct GeoFillStyle {
    pub color: Color,
    pub alpha: f32,
    pub edgecolor: Option<Color>,
    pub edgewidth: f64,
    pub hatch: HatchPattern,
}

/// Arrow geometry & styling passed to [`GeoSink::quiver_arrow`].
#[derive(Debug, Clone, Copy)]
pub struct GeoArrowStyle {
    pub color: Color,
    pub linewidth: f64,
    pub head_length: f64,
    pub head_width: f64,
    pub alpha: f32,
}

/// Styling passed to [`GeoSink::patch_arrow`].
#[derive(Debug, Clone, Copy)]
pub struct GeoPatchArrowStyle<'a> {
    pub text: Option<&'a str>,
    pub color: Color,
    pub linewidth: f64,
    pub head_length: f64,
    pub head_width: f64,
    pub font_size: f64,
}

/// Borrowed fields of a `SeriesSpec::GeoRaster` forwarded to [`GeoSink::geo_raster`].
#[derive(Debug, Clone, Copy)]
pub struct GeoRasterRef<'a> {
    pub values: &'a [f64],
    pub rgba: Option<&'a [u8]>,
    pub nrows: usize,
    pub ncols: usize,
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub colormap: &'a str,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub interpolation: Interpolation,
    pub alpha: f32,
    pub source_crs: Option<InputCrs>,
    pub affine: Option<[f64; 6]>,
}

/// Projected axis bounds and inversion flags used by [`GeoSink::screen_scale`].
#[derive(Debug, Clone, Copy)]
pub struct GeoAxisBounds {
    pub x_bounds: (f64, f64),
    pub y_bounds: (f64, f64),
    pub invert_x: bool,
    pub invert_y: bool,
}

impl GeoAxisBounds {
    /// Construct projected axis bounds from `(x_bounds, y_bounds)` and `(invert_x, invert_y)`.
    #[inline]
    pub const fn new(
        x_bounds: (f64, f64),
        y_bounds: (f64, f64),
        invert_x: bool,
        invert_y: bool,
    ) -> Self {
        Self {
            x_bounds,
            y_bounds,
            invert_x,
            invert_y,
        }
    }
}

/// Backend drawing sink for shared geographic series and patch lowering.
pub trait GeoSink {
    const PROFILE: GeoProfile;

    fn map_proj(&self, px: f64, py: f64) -> Option<[f64; 2]>;

    /// Projected axis bounds used by the default [`GeoSink::screen_scale`] implementation.
    fn geo_axis_bounds(&self) -> Option<GeoAxisBounds> {
        None
    }

    fn screen_scale(&self) -> (f64, f64, f64, f64) {
        if let Some(b) = self.geo_axis_bounds() {
            let (w, h) = self.plot_size_pt();
            geo_screen_scale(w, h, b.x_bounds, b.y_bounds, b.invert_x, b.invert_y)
        } else {
            (1.0, 1.0, 1.0, -1.0)
        }
    }

    fn plot_size_pt(&self) -> (f64, f64) {
        (100.0, 100.0)
    }

    fn fast_lod(&self) -> bool {
        false
    }

    fn max_jump_px(&self) -> Option<f32> {
        None
    }

    fn resolve_hatch(&self, series_hatch: HatchPattern, axes_hatch: HatchPattern) -> HatchPattern {
        if series_hatch.is_none() {
            axes_hatch
        } else {
            series_hatch
        }
    }

    /// Stroke projected (pre-mapped) polylines.
    fn stroke_geo_polylines(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>);

    /// Stroke projected (pre-mapped) `HLine`/`VLine` patch polylines.
    fn patch_line(&mut self, segs: &[Vec<[f64; 2]>], style: &GeoLineStyle<'_>) {
        self.stroke_geo_polylines(segs, style);
    }

    fn emit_marker(
        &mut self,
        pos: [f64; 2],
        shape: MarkerShape,
        diam_pt: f64,
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    );

    fn emit_scatter(
        &mut self,
        points: &[([f64; 2], f64, Color)],
        marker: MarkerShape,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        has_c_values: bool,
    );

    fn fill_between_begin(&mut self, _style: &GeoFillStyle) {}

    fn fill_between_run(
        &mut self,
        top: &[[f64; 2]],
        bot: &[[f64; 2]],
        style: &GeoFillStyle,
    ) -> Result<(), CoreError>;

    fn hexbin_begin(&mut self) {}
    fn hexbin_cell(&mut self, _pts: &[[f64; 2]; 6], _color: Color, _alpha: f32) {}
    fn hexbin_end(&mut self) {}

    fn quadmesh_begin(
        &mut self,
        _edgecolor: Option<Color>,
        _linewidth: f64,
        _alpha: f32,
        _is_image: bool,
    ) {
    }
    fn quadmesh_quad(&mut self, pts: &[[f64; 2]; 4], color: Color, alpha: f32);
    fn quadmesh_end(&mut self) {}

    fn geomesh_begin(&mut self, _edgecolor: Option<Color>, _linewidth: f64, _alpha: f32) {}
    fn geomesh_ring(&mut self, _pts: &[[f64; 2]], _color: Color, _alpha: f32) {}
    fn geomesh_end(&mut self) {}

    fn try_fast_plate_carree_image(&mut self, _series: &SeriesSpec) -> Result<bool, CoreError> {
        Ok(false)
    }

    fn geo_raster(&mut self, raster: GeoRasterRef<'_>) -> Result<(), CoreError>;

    fn filled_contour_begin(&mut self, _n_bands: usize) {}
    fn filled_contour_poly(&mut self, band_idx: usize, pts: &[[f64; 2]], color: Color, alpha: f32);
    fn filled_contour_end(&mut self, _band_colors: &[Color], _alpha: f32) {}

    fn line_contour_begin(&mut self, _n_levels: usize) {}
    fn line_contour_level(
        &mut self,
        level_idx: usize,
        segs: &[Vec<[f64; 2]>],
        style: &GeoLineStyle<'_>,
    ) {
        let _ = level_idx;
        self.stroke_geo_polylines(segs, style);
    }
    fn line_contour_end(&mut self, _levels: &[(Color, LineStyle)], _linewidth: f64, _alpha: f32) {}
    fn line_contour_end_with_widths(
        &mut self,
        levels: &[(Color, LineStyle, f64)],
        default_linewidth: f64,
        alpha: f32,
    ) {
        let compat: Vec<(Color, LineStyle)> = levels.iter().map(|&(c, ls, _)| (c, ls)).collect();
        self.line_contour_end(&compat, default_linewidth, alpha);
    }

    fn tricolor_begin(&mut self, _edgecolor: Option<Color>, _edgewidth: f64, _alpha: f32) {}
    fn tricolor_tri(
        &mut self,
        _indices: [u32; 3],
        _pts: &[[f64; 2]; 3],
        _color: Color,
        _alpha: f32,
    ) {
    }
    fn tricolor_end(&mut self) {}

    fn quiver_arrow(&mut self, _tail: [f64; 2], _tip: [f64; 2], _style: &GeoArrowStyle) {}

    fn barb_calm(
        &mut self,
        _center: [f64; 2],
        _radius: f64,
        _color: Color,
        _linewidth: f64,
        _alpha: f32,
    ) {
    }
    fn barb_segment(
        &mut self,
        _a: [f64; 2],
        _b: [f64; 2],
        _color: Color,
        _linewidth: f64,
        _alpha: f32,
    ) {
    }
    fn barb_flag(&mut self, _tri: &[[f64; 2]; 3], _color: Color, _alpha: f32) {}

    fn stream_segment(
        &mut self,
        _a: [f64; 2],
        _b: [f64; 2],
        _color: Color,
        _linewidth: f64,
        _alpha: f32,
    ) {
    }
    fn stream_polyline(&mut self, _pts: &[[f64; 2]], _color: Color, _linewidth: f64, _alpha: f32) {}
    fn stream_arrow(&mut self, _tri: &[[f64; 2]; 3], _color: Color, _alpha: f32) {}

    /// Fill/stroke projected (pre-mapped) polygon rings.
    fn patch_polygon(
        &mut self,
        rings: &[Vec<[f64; 2]>],
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        hatch: HatchPattern,
    );

    fn patch_screen_circle(
        &mut self,
        _center: [f64; 2],
        _radius_pt: f64,
        _facecolor: Color,
        _edgecolor: Option<Color>,
        _edgewidth: f64,
        _alpha: f32,
    ) {
    }

    fn patch_arrow(&mut self, _tail: [f64; 2], _tip: [f64; 2], _style: &GeoPatchArrowStyle<'_>) {}
}

/// Single dispatch entrypoint for all 14 geographic series families.
/// Returns `Ok(true)` if `series` was lowered via `sink`.
pub fn try_lower_geo_series<S: GeoSink>(
    spec: &FigureSpec,
    series: &SeriesSpec,
    geo: GeoCtx,
    color_norm: &ColorNorm,
    axes_hatch: HatchPattern,
    theme: &Theme,
    sink: &mut S,
) -> Result<bool, CoreError> {
    match series {
        SeriesSpec::Line { .. } => {
            lower_geo_line(series, geo, theme, sink);
            Ok(true)
        }
        SeriesSpec::Scatter { .. } => {
            lower_geo_scatter(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::FillBetween { .. } => {
            lower_geo_fill_between(series, geo, axes_hatch, sink)?;
            Ok(true)
        }
        SeriesSpec::QuadMesh { .. } => {
            lower_geo_quadmesh(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::Image { .. } => {
            lower_geo_image(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::GeoRaster {
            values,
            rgba,
            nrows,
            ncols,
            x_bounds,
            y_bounds,
            colormap,
            vmin,
            vmax,
            interpolation,
            alpha,
            source_crs,
            affine,
            ..
        } => {
            sink.geo_raster(GeoRasterRef {
                values,
                rgba: rgba.as_deref(),
                nrows: *nrows,
                ncols: *ncols,
                x_bounds: *x_bounds,
                y_bounds: *y_bounds,
                colormap,
                vmin: *vmin,
                vmax: *vmax,
                interpolation: *interpolation,
                alpha: *alpha,
                source_crs: *source_crs,
                affine: *affine,
            })?;
            Ok(true)
        }
        SeriesSpec::Contour { .. } => {
            lower_geo_contour(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::GeoMesh { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_mesh(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::HexBin { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_hexbin(spec, series, geo, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::Quiver { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_quiver(series, geo, sink);
            Ok(true)
        }
        SeriesSpec::Barbs { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_barbs(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::StreamPlot { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_streamplot(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::TriColor { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_tricolor(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        SeriesSpec::TriContour { .. } if S::PROFILE.supports_full_geo_series => {
            lower_geo_tricontour(spec, series, geo, color_norm, theme, sink)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}
