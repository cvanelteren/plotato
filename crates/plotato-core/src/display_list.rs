//! Backend-agnostic 2D paint intermediate representation (`DisplayList`).
//!
//! Custom plot recipes and high-level scientific plots can emit a [`DisplayList`]
//! once and render identically across SVG, PDF, Typst, direct CPU rasterization,
//! and WGPU without coupling plot geometry to any specific rendering backend.

use crate::CoreError;
use crate::spec::{Interpolation, deserialize_vec_f64_null_as_nan};
use plotato_style::{Color, FontWeight, HatchPattern, LineCap, TextAlign, TextVAlign};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

fn default_alpha() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn is_false(v: &bool) -> bool {
    !*v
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

fn default_text_align() -> TextAlign {
    TextAlign::Center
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

    /// Opposite corners `(x0, y0)` and `(x1, y1)` in the rectangle's coordinate space.
    #[inline]
    pub fn corners(self) -> ([f64; 2], [f64; 2]) {
        (
            [self.x, self.y],
            [self.x + self.width, self.y + self.height],
        )
    }
}

/// Atomic paint instruction in a [`DisplayList`].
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
    /// Inline straight-alpha RGBA8 raster mapped to `rect` in `space` (supports `Data`,
    /// `AxesFraction`, and `PointsOffsetFromData`). Row 0 is the top edge (`y + height`).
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
    /// Logical command group with optional identifier, z-order override, and clip flag.
    Group {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        zorder: Option<i32>,
        #[serde(default = "default_true")]
        clip_on: bool,
        #[serde(default)]
        commands: Vec<PaintCmd>,
    },
}

fn default_interpolation() -> Interpolation {
    Interpolation::Bilinear
}

/// Complete backend-agnostic 2D paint display list.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DisplayList {
    #[serde(default)]
    pub commands: Vec<PaintCmd>,
    /// Optional explicit data-space bounds `([xmin, xmax], [ymin, ymax])`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds_override: Option<([f64; 2], [f64; 2])>,
    /// When `true`, this display list does not expand axes autoscale bounds.
    #[serde(default, skip_serializing_if = "is_false")]
    pub exclude_from_bounds: bool,
}

impl DisplayList {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn builder() -> DisplayListBuilder {
        DisplayListBuilder::new()
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    /// Compute the data-space bounding box `([xmin, xmax], [ymin, ymax])` covered by
    /// this display list, honoring `bounds_override` when present and finite.
    pub fn data_bounds(&self) -> Option<([f64; 2], [f64; 2])> {
        if let Some((xb, yb)) = self.bounds_override {
            let x0 = xb[0].min(xb[1]);
            let x1 = xb[0].max(xb[1]);
            let y0 = yb[0].min(yb[1]);
            let y1 = yb[0].max(yb[1]);
            if x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite() {
                return Some(([x0, x1], [y0, y1]));
            }
        }
        let mut acc = BoundsAcc::default();
        collect_cmd_bounds(&self.commands, &mut acc);
        acc.finish()
    }

    /// Validate structural invariants (balanced clips, raster buffer sizes, non-negative sizes).
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_cmd_slice(&self.commands)
    }
}

#[derive(Default)]
struct BoundsAcc {
    xmin: Option<f64>,
    xmax: Option<f64>,
    ymin: Option<f64>,
    ymax: Option<f64>,
}

impl BoundsAcc {
    fn push(&mut self, x: f64, y: f64) {
        if x.is_finite() {
            self.xmin = Some(self.xmin.map_or(x, |v| v.min(x)));
            self.xmax = Some(self.xmax.map_or(x, |v| v.max(x)));
        }
        if y.is_finite() {
            self.ymin = Some(self.ymin.map_or(y, |v| v.min(y)));
            self.ymax = Some(self.ymax.map_or(y, |v| v.max(y)));
        }
    }

    fn finish(self) -> Option<([f64; 2], [f64; 2])> {
        Some(([self.xmin?, self.xmax?], [self.ymin?, self.ymax?]))
    }
}

fn collect_cmd_bounds(commands: &[PaintCmd], acc: &mut BoundsAcc) {
    for cmd in commands {
        match cmd {
            PaintCmd::Polyline { points, space, .. } => match *space {
                CoordSpace::Data => {
                    for &[x, y] in points {
                        acc.push(x, y);
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction => {}
            },
            PaintCmd::Polygon {
                exterior,
                holes,
                space,
                ..
            } => match *space {
                CoordSpace::Data => {
                    for &[x, y] in exterior {
                        acc.push(x, y);
                    }
                    for hole in holes {
                        for &[x, y] in hole {
                            acc.push(x, y);
                        }
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction => {}
            },
            PaintCmd::Circle {
                cx,
                cy,
                radius,
                space,
                ..
            }
            | PaintCmd::Arc {
                cx,
                cy,
                radius,
                space,
                ..
            }
            | PaintCmd::Wedge {
                cx,
                cy,
                radius,
                space,
                ..
            } => match *space {
                CoordSpace::Data => {
                    if cx.is_finite() && cy.is_finite() && radius.is_finite() {
                        let r = radius.abs();
                        acc.push(*cx - r, *cy - r);
                        acc.push(*cx + r, *cy + r);
                    }
                }
                CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                CoordSpace::AxesFraction => {}
            },
            PaintCmd::Rect { rect, space, .. } | PaintCmd::Raster { rect, space, .. } => {
                match *space {
                    CoordSpace::Data => {
                        if rect.is_finite() {
                            let ([x0, y0], [x1, y1]) = rect.corners();
                            acc.push(x0, y0);
                            acc.push(x1, y1);
                        }
                    }
                    CoordSpace::PointsOffsetFromData { x, y } => acc.push(x, y),
                    CoordSpace::AxesFraction => {}
                }
            }
            PaintCmd::Text { x, y, space, .. } => match *space {
                CoordSpace::Data => acc.push(*x, *y),
                CoordSpace::PointsOffsetFromData { x: ax, y: ay } => acc.push(ax, ay),
                CoordSpace::AxesFraction => {}
            },
            PaintCmd::PushClip { .. } | PaintCmd::PopClip => {}
            PaintCmd::Group { commands, .. } => collect_cmd_bounds(commands, acc),
        }
    }
}

fn validate_stroke(stroke: &StrokeStyle) -> Result<(), CoreError> {
    if !stroke.width_pt.is_finite() || stroke.width_pt < 0.0 {
        return Err(CoreError::InvalidSpec(format!(
            "DisplayList: stroke width_pt must be finite and non-negative, got {}",
            stroke.width_pt
        )));
    }
    Ok(())
}

fn validate_cmd_slice(commands: &[PaintCmd]) -> Result<(), CoreError> {
    let mut clip_depth: usize = 0;
    for cmd in commands {
        match cmd {
            PaintCmd::Polyline { stroke, .. } => validate_stroke(stroke)?,
            PaintCmd::Polygon { stroke, .. } => {
                if let Some(s) = stroke {
                    validate_stroke(s)?;
                }
            }
            PaintCmd::Circle { radius, stroke, .. } => {
                if !radius.is_finite() || *radius < 0.0 {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: circle radius must be finite and non-negative, got {radius}"
                    )));
                }
                if let Some(s) = stroke {
                    validate_stroke(s)?;
                }
            }
            PaintCmd::Arc { radius, stroke, .. } => {
                if !radius.is_finite() || *radius < 0.0 {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: arc radius must be finite and non-negative, got {radius}"
                    )));
                }
                validate_stroke(stroke)?;
            }
            PaintCmd::Wedge {
                radius,
                inner_radius,
                stroke,
                ..
            } => {
                if !radius.is_finite() || *radius < 0.0 {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: wedge radius must be finite and non-negative, got {radius}"
                    )));
                }
                if !inner_radius.is_finite() || *inner_radius < 0.0 {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: wedge inner_radius must be finite and non-negative, got {inner_radius}"
                    )));
                }
                if let Some(s) = stroke {
                    validate_stroke(s)?;
                }
            }
            PaintCmd::Rect { rect, stroke, .. } => {
                if !rect.is_finite() {
                    return Err(CoreError::InvalidSpec(
                        "DisplayList: rect coordinates must be finite".to_string(),
                    ));
                }
                if let Some(s) = stroke {
                    validate_stroke(s)?;
                }
            }
            PaintCmd::Text { style, .. } => {
                if !style.font_size_pt.is_finite() || style.font_size_pt <= 0.0 {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: text font_size_pt must be finite and positive, got {}",
                        style.font_size_pt
                    )));
                }
            }
            PaintCmd::Raster {
                rect,
                width,
                height,
                rgba,
                ..
            } => {
                if !rect.is_finite() {
                    return Err(CoreError::InvalidSpec(
                        "DisplayList: raster rect coordinates must be finite".to_string(),
                    ));
                }
                let expected = (*width as usize)
                    .checked_mul(*height as usize)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| {
                        CoreError::InvalidSpec(format!(
                            "DisplayList: raster dimensions ({width}x{height}x4) overflow"
                        ))
                    })?;
                if rgba.len() != expected {
                    return Err(CoreError::DataLengthMismatch(format!(
                        "DisplayList: raster rgba.len() ({}) != width*height*4 ({expected})",
                        rgba.len()
                    )));
                }
            }
            PaintCmd::PushClip { rect, .. } => {
                if !rect.is_finite() {
                    return Err(CoreError::InvalidSpec(
                        "DisplayList: PushClip rect coordinates must be finite".to_string(),
                    ));
                }
                clip_depth += 1;
            }
            PaintCmd::PopClip => {
                if clip_depth == 0 {
                    return Err(CoreError::InvalidSpec(
                        "DisplayList: PopClip without matching PushClip".to_string(),
                    ));
                }
                clip_depth -= 1;
            }
            PaintCmd::Group { commands, .. } => validate_cmd_slice(commands)?,
        }
    }
    if clip_depth != 0 {
        return Err(CoreError::InvalidSpec(format!(
            "DisplayList: {clip_depth} unclosed PushClip command(s)"
        )));
    }
    Ok(())
}

/// Fluent builder for constructing a [`DisplayList`].
#[derive(Debug, Clone, Default)]
pub struct DisplayListBuilder {
    commands: Vec<PaintCmd>,
    bounds_override: Option<([f64; 2], [f64; 2])>,
    exclude_from_bounds: bool,
}

impl DisplayListBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, cmd: PaintCmd) -> &mut Self {
        self.commands.push(cmd);
        self
    }

    pub fn polyline(&mut self, points: Vec<[f64; 2]>, stroke: StrokeStyle) -> &mut Self {
        self.polyline_in(CoordSpace::Data, points, stroke, false)
    }

    pub fn closed_polyline(&mut self, points: Vec<[f64; 2]>, stroke: StrokeStyle) -> &mut Self {
        self.polyline_in(CoordSpace::Data, points, stroke, true)
    }

    pub fn polyline_in(
        &mut self,
        space: CoordSpace,
        points: Vec<[f64; 2]>,
        stroke: StrokeStyle,
        closed: bool,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Polyline {
            points,
            stroke,
            closed,
            space,
        });
        self
    }

    pub fn polygon(
        &mut self,
        exterior: Vec<[f64; 2]>,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.polygon_in(CoordSpace::Data, exterior, Vec::new(), fill, stroke)
    }

    pub fn polygon_with_holes(
        &mut self,
        exterior: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.polygon_in(CoordSpace::Data, exterior, holes, fill, stroke)
    }

    pub fn polygon_in(
        &mut self,
        space: CoordSpace,
        exterior: Vec<[f64; 2]>,
        holes: Vec<Vec<[f64; 2]>>,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Polygon {
            exterior,
            holes,
            fill,
            stroke,
            space,
        });
        self
    }

    pub fn circle(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.circle_in(CoordSpace::Data, cx, cy, radius, fill, stroke)
    }

    pub fn disc(&mut self, cx: f64, cy: f64, radius: f64, fill: FillStyle) -> &mut Self {
        self.circle_in(CoordSpace::Data, cx, cy, radius, Some(fill), None)
    }

    pub fn circle_in(
        &mut self,
        space: CoordSpace,
        cx: f64,
        cy: f64,
        radius: f64,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Circle {
            cx,
            cy,
            radius,
            fill,
            stroke,
            space,
        });
        self
    }

    pub fn arc(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        start_deg: f64,
        end_deg: f64,
        stroke: StrokeStyle,
    ) -> &mut Self {
        self.arc_in(CoordSpace::Data, cx, cy, radius, start_deg, end_deg, stroke)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn arc_in(
        &mut self,
        space: CoordSpace,
        cx: f64,
        cy: f64,
        radius: f64,
        start_deg: f64,
        end_deg: f64,
        stroke: StrokeStyle,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Arc {
            cx,
            cy,
            radius,
            start_deg,
            end_deg,
            stroke,
            space,
        });
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wedge(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        start_deg: f64,
        end_deg: f64,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.wedge_in(
            CoordSpace::Data,
            cx,
            cy,
            radius,
            0.0,
            start_deg,
            end_deg,
            fill,
            stroke,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn annular_wedge(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        inner_radius: f64,
        start_deg: f64,
        end_deg: f64,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.wedge_in(
            CoordSpace::Data,
            cx,
            cy,
            radius,
            inner_radius,
            start_deg,
            end_deg,
            fill,
            stroke,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wedge_in(
        &mut self,
        space: CoordSpace,
        cx: f64,
        cy: f64,
        radius: f64,
        inner_radius: f64,
        start_deg: f64,
        end_deg: f64,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Wedge {
            cx,
            cy,
            radius,
            inner_radius,
            start_deg,
            end_deg,
            fill,
            stroke,
            space,
        });
        self
    }

    pub fn rect(
        &mut self,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.rect_in(
            CoordSpace::Data,
            DisplayRect::new(x, y, width, height),
            fill,
            stroke,
        )
    }

    pub fn rect_in(
        &mut self,
        space: CoordSpace,
        rect: DisplayRect,
        fill: Option<FillStyle>,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Rect {
            rect,
            fill,
            stroke,
            space,
        });
        self
    }

    pub fn text(&mut self, x: f64, y: f64, text: impl Into<String>, style: TextStyle) -> &mut Self {
        self.text_in(CoordSpace::Data, x, y, text, style)
    }

    pub fn text_in(
        &mut self,
        space: CoordSpace,
        x: f64,
        y: f64,
        text: impl Into<String>,
        style: TextStyle,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Text {
            x,
            y,
            text: text.into(),
            style,
            space,
        });
        self
    }

    pub fn raster(
        &mut self,
        rect: DisplayRect,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) -> &mut Self {
        self.raster_in(
            CoordSpace::Data,
            rect,
            width,
            height,
            rgba,
            1.0,
            Interpolation::Bilinear,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn raster_in(
        &mut self,
        space: CoordSpace,
        rect: DisplayRect,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
        alpha: f32,
        interpolation: Interpolation,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Raster {
            rect,
            width,
            height,
            rgba,
            alpha,
            interpolation,
            space,
        });
        self
    }

    pub fn push_clip(&mut self, rect: DisplayRect) -> &mut Self {
        self.push_clip_in(CoordSpace::Data, rect)
    }

    pub fn push_clip_in(&mut self, space: CoordSpace, rect: DisplayRect) -> &mut Self {
        self.commands.push(PaintCmd::PushClip { rect, space });
        self
    }

    pub fn pop_clip(&mut self) -> &mut Self {
        self.commands.push(PaintCmd::PopClip);
        self
    }

    pub fn group(
        &mut self,
        id: Option<impl Into<String>>,
        zorder: Option<i32>,
        clip_on: bool,
        build: impl FnOnce(&mut DisplayListBuilder),
    ) -> &mut Self {
        let mut child = DisplayListBuilder::new();
        build(&mut child);
        self.commands.push(PaintCmd::Group {
            id: id.map(Into::into),
            zorder,
            clip_on,
            commands: child.commands,
        });
        self
    }

    pub fn bounds_override(&mut self, x_bounds: [f64; 2], y_bounds: [f64; 2]) -> &mut Self {
        self.bounds_override = Some((x_bounds, y_bounds));
        self
    }

    pub fn exclude_from_bounds(&mut self, exclude: bool) -> &mut Self {
        self.exclude_from_bounds = exclude;
        self
    }

    pub fn build(self) -> DisplayList {
        DisplayList {
            commands: self.commands,
            bounds_override: self.bounds_override,
            exclude_from_bounds: self.exclude_from_bounds,
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Pure Geometry & Ordering Helpers (used across all 5 render backends)
// ---------------------------------------------------------------------------

/// Return sibling command indices in stable draw order.
///
/// Only when no `PushClip`/`PopClip` commands are present at the current level and at least
/// one `Group` specifies an explicit `zorder` are siblings stably sorted by `zorder`
/// (with non-group / `zorder: None` commands treated as `0`). When clip commands are present
/// at this level, exact command order is preserved so clip push/pop scopes remain intact.
pub fn ordered_command_indices(commands: &[PaintCmd]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..commands.len()).collect();
    let has_clips = commands
        .iter()
        .any(|c| matches!(c, PaintCmd::PushClip { .. } | PaintCmd::PopClip));
    let has_zorder = commands.iter().any(|c| {
        matches!(
            c,
            PaintCmd::Group {
                zorder: Some(_),
                ..
            }
        )
    });
    if !has_clips && has_zorder {
        order.sort_by_key(|&i| match &commands[i] {
            PaintCmd::Group { zorder, .. } => zorder.unwrap_or(0),
            _ => 0,
        });
    }
    order
}

/// Sample an open arc in y-down screen coordinates (`0 deg` = `+x` right, `90 deg` = `-y` up).
pub fn sample_arc_points(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    start_deg: f64,
    end_deg: f64,
) -> Vec<[f64; 2]> {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || !start_deg.is_finite()
        || !end_deg.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return Vec::new();
    }
    let sweep = end_deg - start_deg;
    let abs_sweep = sweep.abs().min(360.0);
    if abs_sweep <= 1e-9 {
        let a = start_deg.to_radians();
        return vec![[cx + rx * a.cos(), cy - ry * a.sin()]];
    }
    let steps = ((abs_sweep / 4.0).ceil() as usize).clamp(8, 180);
    let signed_sweep = sweep.signum() * abs_sweep;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let a = (start_deg + signed_sweep * t).to_radians();
        pts.push([cx + rx * a.cos(), cy - ry * a.sin()]);
    }
    pts
}

/// Sample a closed solid or annular wedge polygon in y-down screen coordinates.
#[allow(clippy::too_many_arguments)]
pub fn sample_wedge_polygon(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    irx: f64,
    iry: f64,
    start_deg: f64,
    end_deg: f64,
) -> Vec<[f64; 2]> {
    let outer = sample_arc_points(cx, cy, rx, ry, start_deg, end_deg);
    if outer.len() < 2 {
        return Vec::new();
    }
    let abs_sweep = (end_deg - start_deg).abs();
    let has_inner = irx.is_finite() && iry.is_finite() && irx > 1e-6 && iry > 1e-6;
    if abs_sweep >= 360.0 - 1e-6 && !has_inner {
        return sample_ellipse_points(cx, cy, rx, ry, 72);
    }
    if has_inner {
        let mut pts = outer;
        let inner = sample_arc_points(cx, cy, irx, iry, end_deg, start_deg);
        pts.extend(inner);
        pts
    } else {
        let mut pts = Vec::with_capacity(outer.len() + 1);
        pts.push([cx, cy]);
        pts.extend(outer);
        pts
    }
}

/// Sample a closed ellipse polygon in y-down screen coordinates.
pub fn sample_ellipse_points(cx: f64, cy: f64, rx: f64, ry: f64, segments: usize) -> Vec<[f64; 2]> {
    if !cx.is_finite()
        || !cy.is_finite()
        || !rx.is_finite()
        || !ry.is_finite()
        || rx <= 0.0
        || ry <= 0.0
    {
        return Vec::new();
    }
    let n = segments.clamp(12, 256);
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let a = 2.0 * PI * (i as f64) / (n as f64);
        pts.push([cx + rx * a.cos(), cy - ry * a.sin()]);
    }
    pts
}

/// Split a polyline containing non-finite pen-up markers into contiguous finite subpaths.
pub fn split_finite_subpaths(points: &[[f64; 2]]) -> Vec<Vec<[f64; 2]>> {
    let mut subpaths = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    for &[x, y] in points {
        if x.is_finite() && y.is_finite() {
            cur.push([x, y]);
        } else if !cur.is_empty() {
            subpaths.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        subpaths.push(cur);
    }
    subpaths
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_list_builder_and_bounds() {
        let mut b = DisplayList::builder();
        b.polyline(
            vec![[0.0, 1.0], [2.0, 3.0], [f64::NAN, f64::NAN], [4.0, -1.0]],
            StrokeStyle::solid(Color::BLACK, 1.5).with_dashes(vec![4.0, 2.0]),
        )
        .circle(
            5.0,
            2.0,
            1.0,
            Some(FillStyle::solid(Color::from_rgba8(200, 40, 40, 255))),
            Some(StrokeStyle::solid(Color::BLACK, 1.0)),
        )
        .text_in(
            CoordSpace::AxesFraction,
            0.5,
            0.95,
            "Header",
            TextStyle::new(10.0, Color::BLACK).with_bold(true),
        )
        .circle_in(
            CoordSpace::PointsOffsetFromData { x: -2.0, y: 5.0 },
            0.0,
            0.0,
            8.0,
            Some(FillStyle::solid(Color::WHITE)),
            None,
        );
        let dl = b.build();
        dl.validate().expect("display list should be valid");
        let (xb, yb) = dl.data_bounds().expect("should compute data bounds");
        assert_eq!(xb, [-2.0, 6.0]);
        assert_eq!(yb, [-1.0, 5.0]);
    }

    #[test]
    fn display_list_json_roundtrip_preserves_nan_breaks() {
        let mut b = DisplayList::builder();
        b.polyline(
            vec![[0.0, 0.0], [f64::NAN, f64::NAN], [1.0, 1.0]],
            StrokeStyle::solid(Color::BLACK, 1.0),
        )
        .polygon_with_holes(
            vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]],
            vec![vec![[1.0, 1.0], [3.0, 1.0], [3.0, 3.0], [1.0, 3.0]]],
            Some(
                FillStyle::solid(Color::from_rgba8(30, 120, 200, 255))
                    .with_hatch(HatchPattern::Slash),
            ),
            Some(StrokeStyle::solid(Color::BLACK, 0.8)),
        )
        .wedge(
            2.0,
            2.0,
            1.0,
            0.0,
            180.0,
            Some(FillStyle::solid(Color::BLACK)),
            None,
        )
        .raster_in(
            CoordSpace::AxesFraction,
            DisplayRect::unit(),
            2,
            2,
            vec![255; 16],
            0.9,
            Interpolation::Nearest,
        )
        .push_clip(DisplayRect::new(0.0, 0.0, 4.0, 4.0))
        .rect(
            0.5,
            0.5,
            1.0,
            1.0,
            Some(FillStyle::solid(Color::WHITE)),
            None,
        )
        .pop_clip()
        .group(Some("overlay"), Some(5), true, |g| {
            g.text(2.0, 2.0, "$\\alpha$", TextStyle::new(9.0, Color::BLACK));
        });

        let dl = b.build();
        dl.validate().expect("valid display list");
        let json = serde_json::to_string(&dl).expect("serialize");
        let rt: DisplayList = serde_json::from_str(&json).expect("deserialize");
        rt.validate().expect("round-tripped display list valid");
        assert_eq!(rt.commands.len(), dl.commands.len());
        match &rt.commands[0] {
            PaintCmd::Polyline { points, .. } => {
                assert!(points[1][0].is_nan() && points[1][1].is_nan());
                assert_eq!(points[2], [1.0, 1.0]);
            }
            other => panic!("expected Polyline, got {other:?}"),
        }
    }

    #[test]
    fn validation_catches_unbalanced_clips_and_bad_raster() {
        let unclosed = DisplayList {
            commands: vec![PaintCmd::PushClip {
                rect: DisplayRect::unit(),
                space: CoordSpace::AxesFraction,
            }],
            ..DisplayList::default()
        };
        assert!(unclosed.validate().is_err());

        let extra_pop = DisplayList {
            commands: vec![PaintCmd::PopClip],
            ..DisplayList::default()
        };
        assert!(extra_pop.validate().is_err());

        let bad_raster = DisplayList {
            commands: vec![PaintCmd::Raster {
                rect: DisplayRect::unit(),
                width: 2,
                height: 2,
                rgba: vec![0; 12],
                alpha: 1.0,
                interpolation: Interpolation::Nearest,
                space: CoordSpace::AxesFraction,
            }],
            ..DisplayList::default()
        };
        assert!(bad_raster.validate().is_err());
    }

    #[test]
    fn ordered_command_indices_sorts_groups_stably() {
        let mut b = DisplayList::builder();
        b.group(Some("top"), Some(10), true, |g| {
            g.disc(0.0, 0.0, 1.0, FillStyle::solid(Color::BLACK));
        })
        .disc(0.0, 0.0, 1.0, FillStyle::solid(Color::WHITE))
        .group(Some("bottom"), Some(-5), true, |g| {
            g.disc(0.0, 0.0, 1.0, FillStyle::solid(Color::BLACK));
        });
        let dl = b.build();
        assert_eq!(ordered_command_indices(&dl.commands), vec![2, 1, 0]);
    }
}
