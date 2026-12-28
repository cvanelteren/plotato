//! Style types, enums, and per-backend [`Profile`] constants for shared 2D mark lowering.

use plotato_style::{Color, HatchPattern, LineStyle};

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

/// Paired `(low_side, high_side)` mapped violin contour points at a single density sample.
pub type ViolinPair<S> = (Option<(S, S)>, Option<(S, S)>);

/// Mapped vertex `(x, y, color)` for vertex-shaded triangle meshes.
pub type ColoredVert<S> = (S, S, Color);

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

/// Contour line dash mode emitted by `lower_contour` / `lower_tricontour`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContourLineStyle {
    /// Solid line with no explicit linestyle override.
    DefaultSolid,
    /// Explicit linestyle (from user `linestyles` array or auto-dashed negative level).
    Explicit(LineStyle),
    /// Monochrome negative-level dash (`[4.5, 3.0]` in SVG/PDF, `Dashed` in WGPU).
    MonoNegDash,
}

/// Filled contour emission strategy preserving each backend's exact coordinate space & batching.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContourFillMode {
    /// Clip triangles in data space, map clipped vertices, batch per band (SVG).
    DataSpaceBands,
    /// Pre-map grid to native scalar, clip in mapped space, batch per band (CPU).
    MappedSpaceBands,
    /// Pre-map grid to points, merge 1D inside cells into horizontal rects, batch per band (PDF).
    MappedSpaceMergedRects,
    /// Stride grid, pre-map, viewport-cull cells, emit convex polygons in cell order (WGPU).
    MappedSpacePerCell,
}

/// Pie chart geometry/styling dialect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieDialect {
    /// Plot-box centered, `0.34 / 0.42` radius, `0.5` explode damping, contrasting pct color (SVG).
    Svg,
    /// Plot-box centered, `0.31 / 0.42` radius, `1.0` explode damping, `0.299/0.587/0.114` luma (PDF).
    Pdf,
    /// Data-space `(0, 0)` center and unit radius, `0.2126/0.7152/0.0722` luma (WGPU).
    Wgpu,
}

/// Stem plot dialect preserving baseline color, span, NaN handling, and draw order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StemDialect {
    /// Baseline first (line color, 0.75 alpha, x-span over finite `(x, y)`), then stems+markers (SVG).
    Svg,
    /// Baseline first (`axes_edgecolor`, 0.65 alpha, x-span over finite `x`), non-finite baseline -> 0.0 (PDF).
    Pdf,
    /// Stems first, then baseline (line color, 0.75 alpha), then batched markers (WGPU).
    Wgpu,
}

/// Arrow patch dialect preserving exact head sizing, draw order, tail clipping, and label offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrowDialect {
    /// Shaft then head, round cap, `lw >= 0.6`, `hl >= 2.0`, `hw >= 1.5`, `-2.5*dir` label (SVG & CPU).
    SvgCpu,
    /// Head then shaft, butt cap, `lw >= 0.5`, `hl >= 1.5`, `0.65` cap, `ux` threshold, `-3.0*dir` label (PDF).
    Pdf,
    /// Shaft then head, unclamped `lw`, `hl >= 1.5`, `hw >= 1.0`, `sx-tx` label placement (WGPU).
    Wgpu,
}

/// Quiver vector field dialect preserving auto-scale and head-size conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuiverDialect {
    /// Pixel/point auto-scale `(10..=26)` pt, shaft then head (SVG).
    Svg,
    /// Data-space auto-scale `0.08 * min(span_x, span_y) / max_mag`, head then butt shaft (PDF).
    Pdf,
    /// Pixel/point auto-scale `(14..=34)` pt with scaled lw/head (WGPU).
    Wgpu,
}

/// StreamPlot dialect preserving linewidth clamp, colormap fallback, and midpoint arrow rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamDialect {
    /// Vertex-index midpoint arrow `arrow_size.max(3.5)` (SVG).
    Svg,
    /// Segment-midpoint arrow `(5.0 * arrow_size.max(0.4)).clamp(2.5, 14.0)` + default cmap (PDF).
    Pdf,
    /// Arc-length midpoint arrow when `total_len >= 12.0` (WGPU).
    Wgpu,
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
    pub circle_map_perimeter: bool,
    pub arrow_dialect: ArrowDialect,
    pub quiver_dialect: QuiverDialect,
    pub stream_dialect: StreamDialect,
    pub pie_dialect: PieDialect,
    pub stem_dialect: StemDialect,
    pub line_marker_ew_uses_patch_lw: bool,
    pub line_marker_edge_filter_alpha: bool,
    pub contour_fill_mode: ContourFillMode,
    pub contour_levels_use_vmin_vmax: bool,
    pub contour_lw_floor: f64,
    pub contour_auto_dash_neg: bool,
    pub contour_skip_nonpositive_lw: bool,
    pub contour_skip_zero_alpha: bool,
    pub tricontour_lw_fallback: f64,
    pub tricontour_per_tri: bool,
    pub tricolor_vertex_shaded: bool,
    pub tricolor_use_convex_poly: bool,
    pub geomesh_check_fill_alpha: bool,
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
    circle_map_perimeter: false,
    arrow_dialect: ArrowDialect::SvgCpu,
    quiver_dialect: QuiverDialect::Svg,
    stream_dialect: StreamDialect::Svg,
    pie_dialect: PieDialect::Svg,
    stem_dialect: StemDialect::Svg,
    line_marker_ew_uses_patch_lw: false,
    line_marker_edge_filter_alpha: false,
    contour_fill_mode: ContourFillMode::DataSpaceBands,
    contour_levels_use_vmin_vmax: false,
    contour_lw_floor: 0.5,
    contour_auto_dash_neg: false,
    contour_skip_nonpositive_lw: false,
    contour_skip_zero_alpha: false,
    tricontour_lw_fallback: 0.0,
    tricontour_per_tri: false,
    tricolor_vertex_shaded: false,
    tricolor_use_convex_poly: false,
    geomesh_check_fill_alpha: true,
};
