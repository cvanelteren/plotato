//! Shared 2D mark lowering: series and patch geometry is computed once and emitted to a
//! backend [`MarkSink`].
//!
//! Geometry is generic over the sink's native [`Scalar`] so CPU `f32` pixel math and vector
//! `f64` point math preserve their exact rounding.

pub mod arrow;
pub mod bars;
pub mod contour_filled;
mod contour_merged;
pub mod contours;
pub mod dispatch;
pub mod distributions;
pub mod errorbar;
pub mod lines_scatter;
pub mod meshes;
pub mod patches;
pub mod pie_stem;
pub mod quiver_stream;
pub mod raster;
pub mod series;
pub mod types;
pub mod vectors_hex;

use crate::{ColorNorm, CoreError, DisplayList, FigureSpec, SeriesSpec};
use plotato_style::{
    Color, Colormap, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextMetricsMode,
};

pub use arrow::{ArrowMark, lower_arrow};
pub use bars::{
    BarMark, FillBetweenMark, HistogramMark, lower_bar, lower_fill_between, lower_histogram,
};
pub use contours::{ContourMark, lower_contour};
pub use dispatch::try_lower_cartesian_series;
pub use distributions::{BoxPlotMark, ViolinPlotMark, lower_boxplot, lower_violinplot};
pub use errorbar::{ErrorBarMark, lower_errorbar};
pub use lines_scatter::{
    LineMark, ScatterMark, ScatterResolved, expand_step, lower_line, lower_scatter,
};
pub use meshes::{
    GeoMeshMark, TriColorMark, TriContourMark, lower_geomesh, lower_tricolor, lower_tricontour,
    resolve_contour_levels_and_bounds, resolve_vmin_vmax,
};
pub use patches::{effective_hatch, lower_patch, rect_from_corners, try_lower_patch};
pub use pie_stem::{PieMark, StemMark, lower_pie, lower_stem};
pub use quiver_stream::{QuiverMark, StreamPlotMark, lower_quiver, lower_streamplot};
pub use raster::{
    GeoRasterMark, ImageMark, QuadMeshMark, rasterize_rgba_grid, rasterize_scalar_grid_rgba,
};
pub use series::{lower_series, lower_series_with_context};
pub use types::*;
pub use vectors_hex::{BarbsMark, HexBinMark, lower_barbs, lower_hexbin};

/// Resolve a bar/histogram baseline coordinate on linear or log axes, falling back to the
/// plot-box origin edge when `v == 0.0` does not map onto a logarithmic axis.
#[inline]
pub fn resolve_baseline_coord(
    mapped: Option<f64>,
    v: f64,
    origin_edge: f64,
    opposite_edge: f64,
    invert: bool,
) -> Option<f64> {
    mapped.or_else(|| (v == 0.0).then_some(if invert { opposite_edge } else { origin_edge }))
}

/// Return `true` when `series` is a background raster/field layer that promotes default
/// reference lines (`HLine` / `VLine`) above itself.
#[inline]
pub fn is_bg_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoMesh { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

/// Return `true` when `series` is a CPU-direct background raster layer.
#[inline]
pub fn is_cpu_bg_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::Contour { filled: true, .. }
    )
}

/// Return `true` when `series` is an image/mesh raster layer for WCS overlay contrast selection.
#[inline]
pub fn is_wcs_raster_series(series: &SeriesSpec) -> bool {
    matches!(
        series,
        SeriesSpec::Image { .. }
            | SeriesSpec::GeoRaster { .. }
            | SeriesSpec::QuadMesh { .. }
            | SeriesSpec::GeoMesh { .. }
    )
}

/// Backend drawing sink for shared 2D series and patch lowering.
pub trait MarkSink {
    /// Native coordinate scalar (`f64` points for vector/GPU, `f32` pixels for CPU direct).
    type S: Scalar;

    /// Backend name used in diagnostics (e.g., unsupported 3D layer in 2D axes).
    const BACKEND_NAME: &'static str = "cartesian";

    /// Whether this sink supports all lowered Cartesian series (`false` for `cpu_direct` subset).
    const FULL_CARTESIAN: bool = true;

    /// Backend-specific styling constants.
    const PROFILE: Profile = PROFILE_DEFAULT;

    /// Map a data-space point `(x, y)` into backend coordinates.
    fn map(&self, x: f64, y: f64) -> Option<(Self::S, Self::S)>;

    /// Map a data-space point `(x, y)` into `f64` typographic points (used by arrows & labels).
    fn map_pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.map(x, y).map(|(px, py)| (px.to_f64(), py.to_f64()))
    }

    /// Map a data-space `x` coordinate into backend coordinates.
    fn map_x(&self, x: f64) -> Option<Self::S>;

    /// Map a data-space `y` coordinate into backend coordinates.
    fn map_y(&self, y: f64) -> Option<Self::S>;

    /// Map an axes-fraction `x` in `[0, 1]` (left to right) into backend coordinates.
    fn axis_x(&self, frac: f64) -> Self::S;

    /// Map an axes-fraction `y` in `[0, 1]` (bottom to top) into backend coordinates.
    fn axis_y(&self, frac: f64) -> Self::S;

    /// Plot box `[x, y, width, height]` in `f64` points.
    fn plot_box_pt(&self) -> [f64; 4] {
        let x0 = self.axis_x(0.0).to_f64();
        let x1 = self.axis_x(1.0).to_f64();
        let y0 = self.axis_y(1.0).to_f64();
        let y1 = self.axis_y(0.0).to_f64();
        [x0, y0, x1 - x0, y1 - y0]
    }

    /// Return `(invert_x, invert_y)` axis inversion flags.
    fn axis_invert(&self) -> (bool, bool) {
        (false, false)
    }

    /// Return `((x_min, x_max), (y_min, y_max))` data bounds (used by PDF quiver auto-scaling).
    fn data_bounds(&self) -> ((f64, f64), (f64, f64)) {
        ((0.0, 1.0), (0.0, 1.0))
    }

    /// Text measurement mode used when clipping arrow tails to text bounding boxes.
    fn text_metrics_mode(&self) -> TextMetricsMode {
        TextMetricsMode::default()
    }

    /// Resolve a colormap by name according to the backend's error/fallback policy.
    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        spec.resolve_colormap(name)
    }

    /// Map a bar/histogram baseline `x` value, falling back to the plot-box origin edge when
    /// `0.0` is non-representable on a logarithmic axis.
    fn map_baseline_x(&self, v: f64) -> Option<Self::S> {
        self.map_x(v)
    }

    /// Map a bar/histogram baseline `y` value, falling back to the plot-box origin edge when
    /// `0.0` is non-representable on a logarithmic axis.
    fn map_baseline_y(&self, v: f64) -> Option<Self::S> {
        self.map_y(v)
    }

    /// Convert a length in typographic points into native backend units.
    fn len(&self, pt: f64) -> Self::S;

    /// Draw a solid data-space connecting polyline (splitting on non-finite points).
    fn data_line(&mut self, x: &[f64], y: &[f64], ink: Ink);

    /// Draw a single straight segment between mapped points.
    fn segment(&mut self, role: Role, a: (Self::S, Self::S), b: (Self::S, Self::S), ink: Ink);

    /// Flush any batched segment geometry emitted via [`MarkSink::segment`].
    fn flush(&mut self) {}

    /// Draw a single marker centered at `c` with diameter `size_pt` (in points).
    fn marker(
        &mut self,
        s: MarkerShape,
        c: (Self::S, Self::S),
        size_pt: f64,
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    );

    /// Optional hook to pre-register a hatch pattern once for a multi-element series.
    fn begin_hatch(
        &mut self,
        _fill: Color,
        _edge: Option<Color>,
        _alpha: f32,
        _hatch: HatchPattern,
    ) {
    }

    /// Draw a filled, optionally hatched and stroked axis-aligned rectangle `[x, y, w, h]`.
    fn hatched_rect(&mut self, r: [Self::S; 4], style: ShapeStyle);

    /// Draw a filled band between paired `top` and `bot` point runs (`FillBetween`).
    fn band(&mut self, top: &[(Self::S, Self::S)], bot: &[(Self::S, Self::S)], style: ShapeStyle);

    /// Draw a filled, optionally hatched and stroked closed polygon (`pts.len() >= 3`).
    fn polygon(&mut self, pts: &[(Self::S, Self::S)], style: ShapeStyle, join: StrokeJoin);

    /// Draw an unhatched convex polygon (`HexBin` cells, wind-barb pennants, triangles).
    fn convex_polygon(&mut self, pts: &[(Self::S, Self::S)], style: ShapeStyle) {
        self.polygon(pts, style, StrokeJoin::Default);
    }

    /// Draw a violin density body from paired `(low_side, high_side)` sample points.
    fn violin_body(&mut self, pairs: &[ViolinPair<Self::S>], style: ShapeStyle) {
        let mut pts = Vec::with_capacity(pairs.len() * 2);
        if Self::PROFILE.violin_low_first {
            for &(lo, _) in pairs {
                if let Some(p) = lo {
                    pts.push(p);
                }
            }
            for &(_, hi) in pairs.iter().rev() {
                if let Some(p) = hi {
                    pts.push(p);
                }
            }
        } else {
            for &(_, hi) in pairs {
                if let Some(p) = hi {
                    pts.push(p);
                }
            }
            for &(lo, _) in pairs.iter().rev() {
                if let Some(p) = lo {
                    pts.push(p);
                }
            }
        }
        self.polygon(&pts, style, Self::PROFILE.violin_join);
    }

    /// Draw an axis-aligned ellipse centered at `center` with radii `(rx, ry)`.
    fn ellipse(&mut self, center: (Self::S, Self::S), rx: Self::S, ry: Self::S, style: ShapeStyle);

    /// Draw a hollow calm-wind indicator circle centered at `center` with `radius`.
    fn calm_circle(&mut self, center: (Self::S, Self::S), radius: Self::S, ink: Ink) {
        self.ellipse(
            center,
            radius,
            radius,
            ShapeStyle::new(
                Color::TRANSPARENT,
                Some((ink.color, ink.width_pt)),
                ink.alpha,
                HatchPattern::None,
            ),
        );
    }

    /// Draw a styled reference line segment (`HLine` / `VLine`) with dash pattern support.
    fn ref_line(
        &mut self,
        a: (Self::S, Self::S),
        b: (Self::S, Self::S),
        ink: Ink,
        style: LineStyle,
    );

    /// Draw a styled reference line segment with optional custom dash pattern and phase offset.
    fn ref_line_custom(
        &mut self,
        a: (Self::S, Self::S),
        b: (Self::S, Self::S),
        ink: Ink,
        style: LineStyle,
        _dash_pattern: Option<&[f64]>,
        _dash_offset: Option<f64>,
    ) {
        self.ref_line(a, b, ink, style);
    }

    /// Open (`true`) or close (`false`) a crisp-edge rendering group (used by SVG).
    fn crisp_group(&mut self, _open: bool) {}

    /// Emit an anchored text label in `f64` typographic points (used by arrows and pies).
    #[allow(clippy::too_many_arguments)]
    fn label(
        &mut self,
        _text: &str,
        _x_pt: f64,
        _y_pt: f64,
        _font_size: f64,
        _weight: FontWeight,
        _color: Color,
        _align: TextAlign,
    ) {
    }

    /// Emit an arrow shaft segment in `f64` typographic points.
    fn arrow_shaft(&mut self, a: (f64, f64), b: (f64, f64), ink: Ink, round_cap: bool) {
        let role = if round_cap { Role::Round } else { Role::Plain };
        self.segment(
            role,
            (Self::S::from_f64(a.0), Self::S::from_f64(a.1)),
            (Self::S::from_f64(b.0), Self::S::from_f64(b.1)),
            ink,
        );
    }

    /// Emit a filled triangular arrowhead in `f64` typographic points.
    fn arrow_head(&mut self, tip: (f64, f64), b1: (f64, f64), b2: (f64, f64), color: Color) {
        let pts = [
            (Self::S::from_f64(tip.0), Self::S::from_f64(tip.1)),
            (Self::S::from_f64(b1.0), Self::S::from_f64(b1.1)),
            (Self::S::from_f64(b2.0), Self::S::from_f64(b2.1)),
        ];
        self.convex_polygon(&pts, ShapeStyle::new(color, None, 1.0, HatchPattern::None));
    }

    /// Emit a single pie wedge (or full circle when `full` is `true`) in `f64` points.
    #[allow(clippy::too_many_arguments)]
    fn pie_wedge(
        &mut self,
        _center: (f64, f64),
        _radius: f64,
        _a0: f64,
        _a1: f64,
        _full: bool,
        _fill: Color,
        _alpha: f32,
        _multi_slice: bool,
    ) {
    }

    /// Optional backend fast path for stroking a `Line` series (e.g., decimation, dense fixed4).
    fn try_line_stroke_fast(&mut self, _m: &LineMark<'_>) -> bool {
        false
    }

    /// Emit styled polyline runs for a `Line` series (already split on NaN and step-expanded).
    fn styled_polyline_runs(&mut self, _runs: &[Vec<(Self::S, Self::S)>], _m: &LineMark<'_>) {}

    /// Optional backend fast path for drawing `Line` series markers (e.g., stamp blit, instanced GPU).
    fn try_line_markers_fast(
        &mut self,
        _m: &LineMark<'_>,
        _mfc: Color,
        _mec: Option<Color>,
        _mew: f64,
    ) -> bool {
        false
    }

    /// Optional backend fast path for `Scatter` (e.g., stamp blit, GPU instancing, PDF batch/raster).
    fn try_scatter_fast(
        &mut self,
        _m: &ScatterMark<'_>,
        _resolved: &ScatterResolved,
        _color_norm: &crate::ColorNorm,
    ) -> bool {
        false
    }

    /// Optional fast path for uniform circle markers in `Stem` (WGPU instanced markers).
    fn try_stem_markers_fast(
        &mut self,
        _x: &[f64],
        _y: &[f64],
        _size_pt: f64,
        _color: Color,
        _alpha: f32,
    ) -> bool {
        false
    }

    /// Begin a Cartesian `GeoMesh` cell batch.
    fn geomesh_begin(&mut self, _edge: Option<(Color, f64)>, _alpha: f32) {}

    /// Emit a single Cartesian `GeoMesh` polygon cell.
    fn geomesh_cell(
        &mut self,
        pts: &[(Self::S, Self::S)],
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
    ) {
        self.polygon(
            pts,
            ShapeStyle::new(fill, edge, alpha, HatchPattern::None),
            StrokeJoin::Round,
        );
    }

    /// End a Cartesian `GeoMesh` cell batch.
    fn geomesh_end(&mut self, _edge: Option<(Color, f64)>, _alpha: f32) {}

    /// Emit vertex-colored triangles for Gouraud-shaded `TriColor` (WGPU).
    fn vertex_colored_tris(
        &mut self,
        _verts: &[Option<ColoredVert<Self::S>>],
        _tris: &[[u32; 3]],
        _edgecolor: Option<Color>,
        _edgewidth: f64,
        _alpha: f32,
    ) {
    }

    /// Optional maximum grid dimension for contour LOD striding (WGPU).
    fn contour_max_grid_dim(&self) -> Option<usize> {
        None
    }

    /// Begin accumulating filled polygons/rects for a single contour band.
    fn contour_band_begin(&mut self, _col: Color, _alpha: f32) {}

    /// Push a clipped filled polygon into the active contour band.
    fn contour_band_poly(&mut self, _pts: &[(Self::S, Self::S)]) {}

    /// Push a merged axis-aligned rectangle `[x, y, w, h]` into the active contour band (PDF).
    fn contour_band_rect(&mut self, _r: [Self::S; 4]) {}

    /// Finish and emit the active contour band.
    fn contour_band_end(&mut self, _col: Color, _alpha: f32) {}

    /// Emit stroked contour polyline runs for a single contour level.
    fn contour_polylines(
        &mut self,
        _runs: &[Vec<(Self::S, Self::S)>],
        _ink: Ink,
        _style: ContourLineStyle,
    ) {
    }

    /// Emit a single solid round-capped polyline in backend coordinates (used by `StreamPlot`).
    fn solid_polyline(&mut self, pts: &[(Self::S, Self::S)], ink: Ink) {
        for seg in pts.windows(2) {
            self.segment(Role::Round, seg[0], seg[1], ink);
        }
    }

    /// Optional backend adapter hook for `StreamPlot` (used by WGPU `tessellate_streamplot`).
    fn try_streamplot_fast(
        &mut self,
        _m: &StreamPlotMark<'_>,
        _spec: &FigureSpec,
        _color_norm: &ColorNorm,
        _theme: &plotato_style::Theme,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Backend hook for painting a `SeriesSpec::DisplayList`.
    fn draw_display_list(
        &mut self,
        _dl: &DisplayList,
        _axes_hatch: HatchPattern,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Backend hook for painting a `SeriesSpec::Image`.
    fn draw_image(
        &mut self,
        _m: &ImageMark<'_>,
        _spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Backend hook for painting a `SeriesSpec::GeoRaster`.
    fn draw_geo_raster(
        &mut self,
        _m: &GeoRasterMark<'_>,
        _spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }

    /// Backend hook for painting a `SeriesSpec::QuadMesh`.
    fn draw_quadmesh(
        &mut self,
        _m: &QuadMeshMark<'_>,
        _spec: &FigureSpec,
        _color_norm: &ColorNorm,
    ) -> Result<bool, CoreError> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_style_preserves_edge_color() {
        let with_edge = ShapeStyle::new(
            Color::WHITE,
            Some((Color::BLACK, 1.0)),
            0.8,
            HatchPattern::Slash,
        );
        assert_eq!(with_edge.edge_color(), Some(Color::BLACK));
        let no_edge = ShapeStyle::new(Color::WHITE, None, 1.0, HatchPattern::None);
        assert_eq!(no_edge.edge_color(), None);
    }

    #[test]
    fn rect_from_corners_normalizes_inverted_bounds() {
        let r = rect_from_corners((10.0_f64, 25.0), (4.0, 5.0));
        assert_eq!(r, [4.0, 5.0, 6.0, 20.0]);
    }
}
