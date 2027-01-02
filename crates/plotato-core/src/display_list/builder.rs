//! [`DisplayList`] container, bounds collection, structural validation, and [`DisplayListBuilder`].

use super::command::{
    CoordSpace, DisplayRect, FillStyle, PaintCmd, PathFillRule, PathSeg, StrokeStyle, TextStyle,
};
use super::ordering::collect_display_list_bounds;
use crate::CoreError;
use crate::spec::Interpolation;
use serde::{Deserialize, Serialize};

fn is_false(v: &bool) -> bool {
    !*v
}

fn default_true() -> bool {
    true
}

fn is_true(v: &bool) -> bool {
    *v
}

/// Complete backend-agnostic 2D paint display list.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayList {
    #[serde(default)]
    pub commands: Vec<PaintCmd>,
    /// Optional explicit data-space bounds `([xmin, xmax], [ymin, ymax])`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds_override: Option<([f64; 2], [f64; 2])>,
    /// When `true`, this display list does not expand axes autoscale bounds.
    #[serde(default, skip_serializing_if = "is_false")]
    pub exclude_from_bounds: bool,
    /// When `true` (default), clip this display list to the parent axes plot box.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub clip_on: bool,
    /// When `true`, autoscale axes limits tightly (0% margin, matching `imshow`).
    #[serde(default, skip_serializing_if = "is_false")]
    pub tight_bounds: bool,
}

impl Default for DisplayList {
    fn default() -> Self {
        Self {
            commands: Vec::new(),
            bounds_override: None,
            exclude_from_bounds: false,
            clip_on: true,
            tight_bounds: false,
        }
    }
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
        collect_display_list_bounds(&self.commands)
    }

    /// Validate structural invariants (balanced clips, raster buffer sizes, non-negative sizes).
    pub fn validate(&self) -> Result<(), CoreError> {
        validate_cmd_slice(&self.commands)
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
            PaintCmd::Path { stroke, .. } => {
                if let Some(s) = stroke {
                    validate_stroke(s)?;
                }
            }
            PaintCmd::Raster {
                rect,
                width,
                height,
                rgba,
                rotation_deg,
                ..
            } => {
                if !rect.is_finite() {
                    return Err(CoreError::InvalidSpec(
                        "DisplayList: raster rect coordinates must be finite".to_string(),
                    ));
                }
                if !rotation_deg.is_finite() {
                    return Err(CoreError::InvalidSpec(
                        "DisplayList: raster rotation_deg must be finite".to_string(),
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
            PaintCmd::Group {
                opacity,
                rotation_deg,
                pivot,
                commands,
                ..
            } => {
                if !opacity.is_finite() || !(0.0..=1.0).contains(opacity) {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: group opacity must be finite and in [0, 1], got {opacity}"
                    )));
                }
                if !rotation_deg.is_finite() {
                    return Err(CoreError::InvalidSpec(format!(
                        "DisplayList: group rotation_deg must be finite, got {rotation_deg}"
                    )));
                }
                if let Some(p) = pivot {
                    let ok = match *p {
                        super::command::GroupPivot::Point(pt, _) => {
                            pt[0].is_finite() && pt[1].is_finite()
                        }
                        super::command::GroupPivot::RectCenter(rect, _) => rect.is_finite(),
                    };
                    if !ok {
                        return Err(CoreError::InvalidSpec(
                            "DisplayList: group rotation pivot coordinates must be finite"
                                .to_string(),
                        ));
                    }
                }
                validate_cmd_slice(commands)?;
            }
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
#[derive(Debug, Clone)]
pub struct DisplayListBuilder {
    commands: Vec<PaintCmd>,
    bounds_override: Option<([f64; 2], [f64; 2])>,
    exclude_from_bounds: bool,
    clip_on: bool,
    tight_bounds: bool,
}

impl Default for DisplayListBuilder {
    fn default() -> Self {
        Self {
            commands: Vec::new(),
            bounds_override: None,
            exclude_from_bounds: false,
            clip_on: true,
            tight_bounds: false,
        }
    }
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

    pub fn path_in(
        &mut self,
        space: CoordSpace,
        segments: Vec<PathSeg>,
        fill: Option<FillStyle>,
        fill_rule: PathFillRule,
        stroke: Option<StrokeStyle>,
    ) -> &mut Self {
        self.commands.push(PaintCmd::Path {
            segments,
            fill,
            fill_rule,
            stroke,
            space,
        });
        self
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
            rotation_deg: 0.0,
            space,
        });
        self
    }

    pub fn clip_on(&mut self, clip: bool) -> &mut Self {
        self.clip_on = clip;
        self
    }

    pub fn tight_bounds(&mut self, tight: bool) -> &mut Self {
        self.tight_bounds = tight;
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
            opacity: 1.0,
            rotation_deg: 0.0,
            pivot: None,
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
            clip_on: self.clip_on,
            tight_bounds: self.tight_bounds,
        }
    }
}
