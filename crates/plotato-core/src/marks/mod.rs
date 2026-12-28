//! Shared 2D mark lowering: series and patch geometry is computed once and emitted to a
//! backend [`MarkSink`].
//!
//! Geometry is generic over the sink's native [`Scalar`] so CPU `f32` pixel math and vector
//! `f64` point math preserve their exact rounding.

pub mod bars;
pub mod distributions;
pub mod patches;
pub mod series;
pub mod vectors_hex;

use crate::{CoreError, FigureSpec};
use plotato_style::{Color, Colormap, HatchPattern, LineStyle, MarkerShape};

pub use bars::{
    BarMark, FillBetweenMark, HistogramMark, lower_bar, lower_fill_between, lower_histogram,
};
pub use distributions::{BoxPlotMark, ViolinPlotMark, lower_boxplot, lower_violinplot};
pub use patches::{effective_hatch, lower_patch, rect_from_corners};
pub use series::{ErrorBarMark, lower_errorbar, lower_series, lower_series_with_context};
pub use vectors_hex::{BarbsMark, HexBinMark, lower_barbs, lower_hexbin};

/// Paired `(low_side, high_side)` mapped violin contour points at a single density sample.
pub type ViolinPair<S> = (Option<(S, S)>, Option<(S, S)>);

/// Native coordinate scalar of a backend (`f64` points or `f32` pixels).
pub trait Scalar:
    Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self>
{
    /// Componentwise minimum.
    fn min_of(self, o: Self) -> Self;
    /// Componentwise maximum.
    fn max_of(self, o: Self) -> Self;
    /// Absolute value.
    fn abs_of(self) -> Self;
    /// Half of this scalar (`0.5 * self`).
    fn half(self) -> Self;
    /// Convert to `f64`.
    fn to_f64(self) -> f64;
    /// Convert from `f64`.
    fn from_f64(v: f64) -> Self;
    /// Whether this scalar is finite (neither NaN nor infinite).
    fn is_finite_scalar(self) -> bool;
}

impl Scalar for f64 {
    #[inline]
    fn min_of(self, o: Self) -> Self {
        self.min(o)
    }

    #[inline]
    fn max_of(self, o: Self) -> Self {
        self.max(o)
    }

    #[inline]
    fn abs_of(self) -> Self {
        self.abs()
    }

    #[inline]
    fn half(self) -> Self {
        0.5 * self
    }

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }

    #[inline]
    fn is_finite_scalar(self) -> bool {
        self.is_finite()
    }
}

impl Scalar for f32 {
    #[inline]
    fn min_of(self, o: Self) -> Self {
        self.min(o)
    }

    #[inline]
    fn max_of(self, o: Self) -> Self {
        self.max(o)
    }

    #[inline]
    fn abs_of(self) -> Self {
        self.abs()
    }

    #[inline]
    fn half(self) -> Self {
        0.5 * self
    }

    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }

    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }

    #[inline]
    fn is_finite_scalar(self) -> bool {
        self.is_finite()
    }
}

/// Solid ink: straight color, separate alpha multiplier, and stroke width in points.
#[derive(Clone, Copy, Debug)]
pub struct Ink {
    pub color: Color,
    pub alpha: f32,
    pub width_pt: f64,
}

/// Fill, optional outline stroke `(color, width_pt)`, alpha multiplier, and hatch pattern.
#[derive(Clone, Copy, Debug)]
pub struct ShapeStyle {
    pub fill: Color,
    pub edge: Option<(Color, f64)>,
    pub alpha: f32,
    pub hatch: HatchPattern,
}

impl ShapeStyle {
    /// Construct a `ShapeStyle` with explicit fields.
    #[inline]
    pub const fn new(
        fill: Color,
        edge: Option<(Color, f64)>,
        alpha: f32,
        hatch: HatchPattern,
    ) -> Self {
        Self {
            fill,
            edge,
            alpha,
            hatch,
        }
    }

    /// Return the outline color if an edge is configured.
    #[inline]
    pub const fn edge_color(&self) -> Option<Color> {
        match self.edge {
            Some((c, _)) => Some(c),
            None => None,
        }
    }
}

/// Polygon stroke corner join style.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeJoin {
    /// Backend default join style.
    Default,
    /// Rounded stroke corners (used by polygon patches in SVG and violin outlines in CPU).
    Round,
}

/// Semantic segment role, allowing sinks to batch and cap segments exactly as their legacy code did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Stem,
    Cap,
    Plain,
    Round,
}

/// Per-backend styling constants preserved verbatim so migration cannot drift.
///
/// Contains constants only; families with algorithmic divergences remain Tier 3.
#[derive(Clone, Copy, Debug)]
pub struct Profile {
    pub box_lw_floor: f64,
    pub box_min_size_pt: f64,
    pub median: (f64, f64),
    pub mean_size: (f64, f64),
    pub flier_size: (f64, f64),
    pub interleave_markers: bool,
    pub skip_nonfinite_pos: bool,
    pub skip_zero_hist_bins: bool,
    pub violin_low_first: bool,
    pub violin_inner_hw_ratio: f64,
    pub violin_iqr_min_pt: f64,
    pub violin_iqr_center_narrow: bool,
    pub violin_median_size: (f64, f64),
    pub violin_join: StrokeJoin,
    pub violin_apply_axes_hatch: bool,
    pub hexbin_edge_width: f64,
    pub barb_lw_floor: f64,
    pub barb_lw_fallback: f64,
}

/// Default styling constants matching SVG (and the base for CPU-direct and WGPU backends).
pub const PROFILE_DEFAULT: Profile = Profile {
    box_lw_floor: 0.8,
    box_min_size_pt: 0.0,
    median: (1.8, 1.3),
    mean_size: (1.15, 4.5),
    flier_size: (0.0, 3.5),
    interleave_markers: false,
    skip_nonfinite_pos: true,
    skip_zero_hist_bins: false,
    violin_low_first: false,
    violin_inner_hw_ratio: 0.14,
    violin_iqr_min_pt: 2.6,
    violin_iqr_center_narrow: true,
    violin_median_size: (0.0, 3.6),
    violin_join: StrokeJoin::Default,
    violin_apply_axes_hatch: false,
    hexbin_edge_width: 0.35,
    barb_lw_floor: 0.5,
    barb_lw_fallback: 0.0,
};

/// Backend drawing sink for shared 2D series and patch lowering.
pub trait MarkSink {
    /// Native coordinate scalar (`f64` points for vector/GPU, `f32` pixels for CPU direct).
    type S: Scalar;

    /// Backend-specific styling constants.
    const PROFILE: Profile = PROFILE_DEFAULT;

    /// Map a data-space point `(x, y)` into backend coordinates.
    fn map(&self, x: f64, y: f64) -> Option<(Self::S, Self::S)>;

    /// Map a data-space `x` coordinate into backend coordinates.
    fn map_x(&self, x: f64) -> Option<Self::S>;

    /// Map a data-space `y` coordinate into backend coordinates.
    fn map_y(&self, y: f64) -> Option<Self::S>;

    /// Map an axes-fraction `x` in `[0, 1]` (left to right) into backend coordinates.
    fn axis_x(&self, frac: f64) -> Self::S;

    /// Map an axes-fraction `y` in `[0, 1]` (bottom to top) into backend coordinates.
    fn axis_y(&self, frac: f64) -> Self::S;

    /// Return `(invert_x, invert_y)` axis inversion flags.
    fn axis_invert(&self) -> (bool, bool) {
        (false, false)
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

    /// Draw an unhatched convex polygon (`HexBin` cells, wind-barb pennants).
    ///
    /// Backends may emit single-pass fill+stroke or fan triangulation while keeping
    /// default delegation to [`MarkSink::polygon`].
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

    /// Open (`true`) or close (`false`) a crisp-edge rendering group (used by SVG HexBin).
    fn crisp_group(&mut self, _open: bool) {}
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
