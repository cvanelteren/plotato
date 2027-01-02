use super::*;

/// Geometric patch, reference line/span, or arrow annotation attached to an axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PatchSpec {
    HLine {
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        zorder: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dash_pattern: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dash_offset: Option<f64>,
    },
    VLine {
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Color,
        linewidth: f64,
        linestyle: LineStyle,
        alpha: f32,
        label: Option<String>,
        #[serde(default)]
        zorder: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dash_pattern: Option<Vec<f64>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dash_offset: Option<f64>,
    },
    HSpan {
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        linewidth: Option<f64>,
        #[serde(default)]
        zorder: Option<i32>,
    },
    VSpan {
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Color,
        alpha: f32,
        edgecolor: Option<Color>,
        label: Option<String>,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        linewidth: Option<f64>,
        #[serde(default)]
        zorder: Option<i32>,
    },
    Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        zorder: Option<i32>,
    },
    Circle {
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        zorder: Option<i32>,
    },
    Polygon {
        points: Vec<[f64; 2]>,
        facecolor: Color,
        edgecolor: Option<Color>,
        edgewidth: f64,
        alpha: f32,
        #[serde(default)]
        hatch: HatchPattern,
        #[serde(default)]
        zorder: Option<i32>,
        #[serde(default, skip_serializing_if = "is_false")]
        exclude_from_bounds: bool,
    },
    Arrow {
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Color,
        linewidth: f64,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
        #[serde(default)]
        clip_text: Option<String>,
        #[serde(default)]
        clip_ha: Option<TextAlign>,
        #[serde(default)]
        clip_va: Option<TextVAlign>,
        #[serde(default)]
        clip_pad_pt: Option<f64>,
        #[serde(default)]
        clip_rotation_deg: Option<f64>,
        #[serde(default)]
        clip_bold: bool,
        #[serde(default)]
        clip_italic: bool,
        #[serde(default)]
        clip_linespacing: Option<f64>,
        #[serde(default)]
        zorder: Option<i32>,
    },
}

impl PatchSpec {
    /// Return the explicit `zorder` of this patch, if specified.
    #[inline]
    pub fn zorder(&self) -> Option<i32> {
        match self {
            Self::HLine { zorder, .. }
            | Self::VLine { zorder, .. }
            | Self::HSpan { zorder, .. }
            | Self::VSpan { zorder, .. }
            | Self::Rect { zorder, .. }
            | Self::Circle { zorder, .. }
            | Self::Polygon { zorder, .. }
            | Self::Arrow { zorder, .. } => *zorder,
        }
    }

    /// Return `true` for reference-line/span patches (`HLine`, `VLine`, `HSpan`, `VSpan`).
    #[inline]
    pub fn is_reference(&self) -> bool {
        matches!(
            self,
            Self::HLine { .. } | Self::VLine { .. } | Self::HSpan { .. } | Self::VSpan { .. }
        )
    }

    /// Build an automatic [`LegendEntry`] if this patch carries a legend label.
    pub fn legend_entry(&self) -> Option<LegendEntry> {
        match self {
            Self::HLine {
                color,
                linewidth,
                linestyle,
                label: Some(label),
                ..
            }
            | Self::VLine {
                color,
                linewidth,
                linestyle,
                label: Some(label),
                ..
            } => Some(LegendEntry {
                label: label.clone(),
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: MarkerShape::None,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::HSpan {
                color,
                edgecolor,
                hatch,
                label: Some(label),
                ..
            }
            | Self::VSpan {
                color,
                edgecolor,
                hatch,
                label: Some(label),
                ..
            } => Some(LegendEntry {
                label: label.clone(),
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: *edgecolor,
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            _ => None,
        }
    }
}

/// Cardinal side of an axes box or figure frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Side {
    Top,
    Bottom,
    Left,
    Right,
}

impl Side {
    /// Parse a side name (`"right"|"r"`, `"left"|"l"`, `"top"|"t"`, `"bottom"|"b"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "right" | "r" => Some(Self::Right),
            "left" | "l" => Some(Self::Left),
            "top" | "t" => Some(Self::Top),
            "bottom" | "b" => Some(Self::Bottom),
            _ => None,
        }
    }
}

impl std::str::FromStr for Side {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s).ok_or_else(|| CoreError::InvalidSpec(format!("unknown side: {s}")))
    }
}

/// Marginal panel axes docked alongside one side of a parent axes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanelSpec {
    /// Side of the parent axes where this marginal panel is attached.
    pub side: Side,
    /// Panel thickness perpendicular to the attachment edge, in typographic points.
    pub width_pt: f64,
    /// Gap between the parent axes and this panel, in typographic points.
    pub pad_pt: f64,
    /// Embedded axes specification rendered inside the marginal panel.
    pub axes: Box<AxesSpec>,
    /// Whether the panel shares its parallel axis limits with the parent axes.
    #[serde(default = "default_true_flag")]
    pub share: bool,
}

/// Text annotation placed in data coordinates or normalized axes/figure coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotationSpec {
    /// Annotation text string (interpreted according to figure `text_mode`).
    pub text: String,
    /// Horizontal anchor coordinate (data units, or `[0, 1]` fraction when `in_axes_fraction` is true).
    pub x: f64,
    /// Vertical anchor coordinate (data units, or `[0, 1]` fraction when `in_axes_fraction` is true).
    pub y: f64,
    /// Optional explicit text color overriding the theme foreground ink.
    pub color: Option<Color>,
    /// Optional explicit font size in typographic points.
    pub font_size: Option<f64>,
    /// Horizontal text alignment relative to `(x, y)`.
    pub align: TextAlign,
    /// Vertical text alignment relative to `(x, y)`.
    #[serde(default)]
    pub valign: plotato_style::TextVAlign,
    /// Font weight used for the annotation text.
    #[serde(default)]
    pub font_weight: FontWeight,
    /// Whether to render the annotation text in italics.
    #[serde(default)]
    pub italic: bool,
    /// Optional line-spacing multiplier for multi-line annotations.
    #[serde(default)]
    pub linespacing: Option<f64>,
    /// When `true`, `(x, y)` are normalized axes/figure fractions in `[0, 1]` instead of data units.
    pub in_axes_fraction: bool,
    /// Counter-clockwise text rotation angle in degrees.
    #[serde(default)]
    pub rotation_deg: f64,
    /// Optional text halo/stroke outline color drawn behind glyphs for legibility.
    #[serde(default)]
    pub border_color: Option<Color>,
    /// Text halo/stroke width in points when `border_color` is set.
    #[serde(default)]
    pub border_width: f64,
    /// Optional background box fill color behind the annotation text.
    #[serde(default)]
    pub bbox_facecolor: Option<Color>,
    /// Optional background box border color.
    #[serde(default)]
    pub bbox_edgecolor: Option<Color>,
    /// Padding between the text bounds and the background box edge, in points.
    #[serde(default)]
    pub bbox_pad: f64,
    /// Optional corner radius in points for rounded annotation boxes.
    #[serde(default)]
    pub bbox_radius_pt: Option<f64>,
    /// Optional background box outline stroke width in points.
    #[serde(default)]
    pub bbox_linewidth: Option<f64>,
    /// Explicit override for clipping the annotation to the parent axes plot box.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_on: Option<bool>,
    /// Optional explicit font family (or CSS font stack) overriding the theme font family.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_family: Option<String>,
}

impl AnnotationSpec {
    /// Whether this annotation should be clipped to its parent axes plot box.
    /// Defaults to `false` (matching Matplotlib's `Axes.text` default `clip_on=False`).
    #[inline]
    pub fn effective_clip_on(&self) -> bool {
        self.clip_on.unwrap_or(false)
    }
}
