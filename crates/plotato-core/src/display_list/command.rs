//! Command, style, and coordinate-space definitions for [`super::DisplayList`].

use crate::spec::{Interpolation, deserialize_vec_f64_null_as_nan};
use plotato_style::{Color, FontWeight, HatchPattern, LineCap, TextAlign, TextVAlign};
use serde::{Deserialize, Serialize};

fn default_alpha() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn default_text_align() -> TextAlign {
    TextAlign::Center
}

fn default_interpolation() -> Interpolation {
    Interpolation::Bilinear
}

/// Deserialize a `Vec<[f64; 2]>` where JSON `null` coordinates map to `f64::NAN`
/// (preserving pen-up polyline breaks across JSON round-trips).
fn deserialize_vec_point2_null_as_nan<'de, D>(deserializer: D) -> Result<Vec<[f64; 2]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Vec<[f64; 2]>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of [x, y] coordinate pairs of numbers or nulls")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(4096));
            while let Some([x, y]) = seq.next_element::<[Option<f64>; 2]>()? {
                out.push([x.unwrap_or(f64::NAN), y.unwrap_or(f64::NAN)]);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(Visitor)
}

/// Deserialize nested polygon hole rings with JSON `null` mapped to `f64::NAN`.
fn deserialize_vec_rings_null_as_nan<'de, D>(
    deserializer: D,
) -> Result<Vec<Vec<[f64; 2]>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct Visitor;

    impl<'de> serde::de::Visitor<'de> for Visitor {
        type Value = Vec<Vec<[f64; 2]>>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of polygon rings")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0).min(64));
            while let Some(raw_ring) = seq.next_element::<Vec<[Option<f64>; 2]>>()? {
                out.push(
                    raw_ring
                        .into_iter()
                        .map(|[x, y]| [x.unwrap_or(f64::NAN), y.unwrap_or(f64::NAN)])
                        .collect(),
                );
            }
            Ok(out)
        }
    }

    deserializer.deserialize_seq(Visitor)
}

/// Coordinate space used to resolve geometry in a [`PaintCmd`].
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum CoordSpace {
    /// Axes data coordinates mapped through the axes' x/y scales and solved bounds.
    #[default]
    Data,
    /// Normalized axes fraction `[0.0, 1.0]` (`x=0` left, `x=1` right, `y=0` bottom, `y=1` top).
    AxesFraction,
    /// Typographic point offsets `(dx, dy)` (with `+x` right, `+y` up) relative to data anchor `(x, y)`.
    PointsOffsetFromData { x: f64, y: f64 },
    /// Typographic point offsets `(dx, dy)` (with `+x` right, `+y` up) relative to axes-fraction anchor `(x, y)`.
    PointsOffsetFromAxesFraction { x: f64, y: f64 },
}

/// Winding fill rule for [`PaintCmd::Path`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PathFillRule {
    #[default]
    NonZero,
    EvenOdd,
}

impl PathFillRule {
    /// SVG `fill-rule` attribute string.
    pub fn as_svg_str(self) -> &'static str {
        match self {
            Self::NonZero => "nonzero",
            Self::EvenOdd => "evenodd",
        }
    }
}

/// Atomic vector path segment inside [`PaintCmd::Path`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PathSeg {
    MoveTo([f64; 2]),
    LineTo([f64; 2]),
    QuadTo([f64; 2], [f64; 2]),
    CubicTo([f64; 2], [f64; 2], [f64; 2]),
    Close,
}

/// Stroke corner join style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LineJoin {
    #[default]
    Miter,
    Round,
    Bevel,
}

impl LineJoin {
    pub fn as_svg_str(self) -> &'static str {
        match self {
            Self::Miter => "miter",
            Self::Round => "round",
            Self::Bevel => "bevel",
        }
    }
}

/// Stroke appearance for open and closed vector primitives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StrokeStyle {
    pub color: Color,
    pub width_pt: f64,
    #[serde(default, deserialize_with = "deserialize_vec_f64_null_as_nan")]
    pub dashes_pt: Vec<f64>,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default)]
    pub cap: LineCap,
    #[serde(default)]
    pub join: LineJoin,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self {
            color: Color::BLACK,
            width_pt: 1.0,
            dashes_pt: Vec::new(),
            alpha: 1.0,
            cap: LineCap::Butt,
            join: LineJoin::Miter,
        }
    }
}

impl StrokeStyle {
    pub fn solid(color: Color, width_pt: f64) -> Self {
        Self {
            color,
            width_pt,
            ..Self::default()
        }
    }

    pub fn with_dashes(mut self, dashes_pt: Vec<f64>) -> Self {
        self.dashes_pt = dashes_pt;
        self
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_cap(mut self, cap: LineCap) -> Self {
        self.cap = cap;
        self
    }

    pub fn with_join(mut self, join: LineJoin) -> Self {
        self.join = join;
        self
    }

    /// Effective stroke opacity combining `color.a` and `alpha`, clamped to `[0, 1]`.
    #[inline]
    pub fn effective_alpha(&self) -> f32 {
        crate::render_math::effective_alpha(f64::from(self.color.a), f64::from(self.alpha)) as f32
    }

    /// Effective color with `alpha` multiplied into `color.a`.
    #[inline]
    pub fn effective_color(&self) -> Color {
        self.color.with_alpha(self.effective_alpha())
    }

    /// Normalized dash array (filtering non-positive/non-finite entries and duplicating odd lengths).
    pub fn normalized_dashes(&self) -> Vec<f64> {
        plotato_style::normalize_dash_pattern(&self.dashes_pt).unwrap_or_default()
    }

    /// Returns `true` when this stroke produces visible ink.
    #[inline]
    pub fn is_visible(&self) -> bool {
        self.width_pt.is_finite() && self.width_pt > 0.0 && self.effective_alpha() > 0.0
    }
}

/// Fill appearance for closed primitives.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FillStyle {
    pub color: Color,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    #[serde(default)]
    pub hatch: Option<HatchPattern>,
}

impl Default for FillStyle {
    fn default() -> Self {
        Self {
            color: Color::BLACK,
            alpha: 1.0,
            hatch: None,
        }
    }
}

impl FillStyle {
    pub fn solid(color: Color) -> Self {
        Self {
            color,
            alpha: 1.0,
            hatch: None,
        }
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_hatch(mut self, hatch: HatchPattern) -> Self {
        self.hatch = if hatch.is_none() { None } else { Some(hatch) };
        self
    }

    /// Effective fill opacity combining `color.a` and `alpha`, clamped to `[0, 1]`.
    #[inline]
    pub fn effective_alpha(&self) -> f32 {
        crate::render_math::effective_alpha(f64::from(self.color.a), f64::from(self.alpha)) as f32
    }

    /// Effective color with `alpha` multiplied into `color.a`.
    #[inline]
    pub fn effective_color(&self) -> Color {
        self.color.with_alpha(self.effective_alpha())
    }

    /// Effective hatch pattern (`HatchPattern::None` if unset).
    #[inline]
    pub fn effective_hatch(&self) -> HatchPattern {
        self.hatch.unwrap_or(HatchPattern::None)
    }
}

/// Text styling for [`PaintCmd::Text`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TextStyle {
    pub font_size_pt: f64,
    pub color: Color,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
    #[serde(default = "default_text_align")]
    pub ha: TextAlign,
    #[serde(default)]
    pub va: TextVAlign,
    #[serde(default)]
    pub rotation_deg: f64,
    #[serde(default = "default_alpha")]
    pub alpha: f32,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            font_size_pt: 8.0,
            color: Color::BLACK,
            bold: false,
            italic: false,
            ha: TextAlign::Center,
            va: TextVAlign::Center,
            rotation_deg: 0.0,
            alpha: 1.0,
        }
    }
}

impl TextStyle {
    pub fn new(font_size_pt: f64, color: Color) -> Self {
        Self {
            font_size_pt,
            color,
            ..Self::default()
        }
    }

    pub fn with_bold(mut self, bold: bool) -> Self {
        self.bold = bold;
        self
    }

    pub fn with_italic(mut self, italic: bool) -> Self {
        self.italic = italic;
        self
    }

    pub fn with_align(mut self, ha: TextAlign, va: TextVAlign) -> Self {
        self.ha = ha;
        self.va = va;
        self
    }

    pub fn with_rotation(mut self, rotation_deg: f64) -> Self {
        self.rotation_deg = rotation_deg;
        self
    }

    pub fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    #[inline]
    pub fn font_weight(&self) -> FontWeight {
        if self.bold {
            FontWeight::Bold
        } else {
            FontWeight::Normal
        }
    }

    #[inline]
    pub fn effective_alpha(&self) -> f32 {
        crate::render_math::effective_alpha(f64::from(self.color.a), f64::from(self.alpha)) as f32
    }

    #[inline]
    pub fn effective_color(&self) -> Color {
        self.color.with_alpha(self.effective_alpha())
    }
}

/// Serializable axis-aligned rectangle in a [`CoordSpace`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DisplayRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl DisplayRect {
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Full normalized axes box `[0, 1] x [0, 1]` for [`CoordSpace::AxesFraction`].
    pub const fn unit() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
    }

    /// Right edge `x + width`.
    #[inline]
    pub fn right(self) -> f64 {
        self.x + self.width
    }

    /// Bottom edge `y + height`.
    #[inline]
    pub fn bottom(self) -> f64 {
        self.y + self.height
    }

    /// Opposite corners `(x0, y0)` and `(x1, y1)` in the rectangle's coordinate space.
    #[inline]
    pub fn corners(self) -> ([f64; 2], [f64; 2]) {
        (
            [self.x, self.y],
            [self.x + self.width, self.y + self.height],
        )
    }
}

/// Rotation pivot specification for [`PaintCmd::Group`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GroupPivot {
    /// Rotate in display points around a single mapped point in `space`.
    Point([f64; 2], CoordSpace),
    /// Rotate in display points around the mapped display-space center of `rect` in `space`.
    RectCenter(DisplayRect, CoordSpace),
}

/// Atomic paint instruction in a [`super::DisplayList`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PaintCmd {
    /// Open or closed stroked polyline. Non-finite points act as pen-up `MoveTo` breaks
    /// separating independent subpaths.
    Polyline {
        #[serde(deserialize_with = "deserialize_vec_point2_null_as_nan")]
        points: Vec<[f64; 2]>,
        stroke: StrokeStyle,
        #[serde(default)]
        closed: bool,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Filled and/or stroked polygon with optional interior holes and hatching.
    Polygon {
        #[serde(deserialize_with = "deserialize_vec_point2_null_as_nan")]
        exterior: Vec<[f64; 2]>,
        #[serde(default, deserialize_with = "deserialize_vec_rings_null_as_nan")]
        holes: Vec<Vec<[f64; 2]>>,
        #[serde(default)]
        fill: Option<FillStyle>,
        #[serde(default)]
        stroke: Option<StrokeStyle>,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Circle or filled disc centered at `(cx, cy)` with radius `radius`.
    Circle {
        cx: f64,
        cy: f64,
        radius: f64,
        #[serde(default)]
        fill: Option<FillStyle>,
        #[serde(default)]
        stroke: Option<StrokeStyle>,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Open circular/elliptical arc swept from `start_deg` to `end_deg` (CCW from `+x` in degrees).
    Arc {
        cx: f64,
        cy: f64,
        radius: f64,
        start_deg: f64,
        end_deg: f64,
        stroke: StrokeStyle,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Filled and/or stroked circular or annular wedge (`inner_radius == 0.0` for a solid sector).
    Wedge {
        cx: f64,
        cy: f64,
        radius: f64,
        #[serde(default)]
        inner_radius: f64,
        start_deg: f64,
        end_deg: f64,
        #[serde(default)]
        fill: Option<FillStyle>,
        #[serde(default)]
        stroke: Option<StrokeStyle>,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Filled and/or stroked axis-aligned rectangle.
    Rect {
        rect: DisplayRect,
        #[serde(default)]
        fill: Option<FillStyle>,
        #[serde(default)]
        stroke: Option<StrokeStyle>,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Positioned text or mathtext label.
    Text {
        x: f64,
        y: f64,
        text: String,
        #[serde(default)]
        style: TextStyle,
        #[serde(default)]
        space: CoordSpace,
    },
    /// General vector path supporting lines, quadratic/cubic Beziers, subpaths, and fill rules.
    Path {
        segments: Vec<PathSeg>,
        #[serde(default)]
        fill: Option<FillStyle>,
        #[serde(default)]
        fill_rule: PathFillRule,
        #[serde(default)]
        stroke: Option<StrokeStyle>,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Inline straight-alpha RGBA8 raster mapped to `rect` in `space` (supports `Data`,
    /// `AxesFraction`, `PointsOffsetFromData`, and `PointsOffsetFromAxesFraction`).
    /// Row 0 is the top edge (`y + height`). `rotation_deg` rotates CCW around the rect center.
    Raster {
        rect: DisplayRect,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        #[serde(default = "default_alpha")]
        alpha: f32,
        #[serde(default = "default_interpolation")]
        interpolation: Interpolation,
        #[serde(default)]
        rotation_deg: f64,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Push a rectangular clip region intersected with the active clip state.
    PushClip {
        rect: DisplayRect,
        #[serde(default)]
        space: CoordSpace,
    },
    /// Pop the most recent clip region pushed by [`PaintCmd::PushClip`].
    PopClip,
    /// Logical command group with optional identifier, z-order override, clip flag,
    /// isolated group opacity (`< 1.0` composites children together before blending),
    /// and display-point CCW rotation about `pivot`.
    Group {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        zorder: Option<i32>,
        #[serde(default = "default_true")]
        clip_on: bool,
        #[serde(default = "default_alpha")]
        opacity: f32,
        #[serde(default)]
        rotation_deg: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pivot: Option<GroupPivot>,
        #[serde(default)]
        commands: Vec<PaintCmd>,
    },
}
