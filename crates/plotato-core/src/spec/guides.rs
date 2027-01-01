use super::*;

/// Anchor target specifying where a colorbar or legend guide attaches.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuideTarget {
    Axes(usize),
    Figure,
    GridSpan {
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
    },
}

/// Placement location for a figure or axes legend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LegendLocation {
    UpperRight,
    UpperLeft,
    LowerLeft,
    LowerRight,
    UpperCenter,
    LowerCenter,
    CenterLeft,
    CenterRight,
    Center,
    OuterTop,
    OuterBottom,
    OuterLeft,
    OuterRight,
}

impl LegendLocation {
    /// Parse a legend location name (e.g. `"ur"`, `"upper right"`, `"best"`, `"outer top"`, `"r"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ur" | "upper right" | "upper_right" | "upper-right" | "best" => Some(Self::UpperRight),
            "ul" | "upper left" | "upper_left" | "upper-left" => Some(Self::UpperLeft),
            "ll" | "lower left" | "lower_left" | "lower-left" => Some(Self::LowerLeft),
            "lr" | "lower right" | "lower_right" | "lower-right" => Some(Self::LowerRight),
            "uc" | "upper center" | "upper_center" | "upper-center" => Some(Self::UpperCenter),
            "lc" | "lower center" | "lower_center" | "lower-center" => Some(Self::LowerCenter),
            "cl" | "center left" | "center_left" | "center-left" => Some(Self::CenterLeft),
            "cr" | "center right" | "center_right" | "center-right" => Some(Self::CenterRight),
            "c" | "center" => Some(Self::Center),
            "t" | "top" | "outer top" | "outer_top" | "outer-top" => Some(Self::OuterTop),
            "b" | "bottom" | "outer bottom" | "outer_bottom" | "outer-bottom" => {
                Some(Self::OuterBottom)
            }
            "l" | "left" | "outer left" | "outer_left" | "outer-left" => Some(Self::OuterLeft),
            "r" | "right" | "outer right" | "outer_right" | "outer-right" => Some(Self::OuterRight),
            _ => None,
        }
    }
}

impl std::str::FromStr for LegendLocation {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_name(s)
            .ok_or_else(|| CoreError::InvalidSpec(format!("unknown legend location: {s}")))
    }
}

/// Visual handle glyph rendered next to a [`LegendEntry`] label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LegendSwatchKind {
    Line {
        linewidth: f64,
        linestyle: LineStyle,
        marker: MarkerShape,
    },
    Marker {
        marker: MarkerShape,
    },
    Patch,
    Tuple(Vec<LegendEntry>),
}

/// Single item rendered inside a legend guide.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegendEntry {
    /// Text label displayed next to the swatch.
    pub label: String,
    /// Primary stroke or fill color for the legend swatch.
    pub color: Color,
    /// Swatch geometry (line, marker, patch, or composite tuple).
    pub kind: LegendSwatchKind,
    /// Optional marker size in points overriding the theme default.
    #[serde(default)]
    pub markersize: Option<f64>,
    /// Optional swatch outline color for patches and markers.
    #[serde(default)]
    pub edgecolor: Option<Color>,
    /// Optional marker face fill color when distinct from `color`.
    #[serde(default)]
    pub markerfacecolor: Option<Color>,
    /// Optional marker outline stroke width in points.
    #[serde(default)]
    pub markeredgewidth: Option<f64>,
    /// Optional hatch pattern drawn across patch swatches.
    #[serde(default)]
    pub hatch: Option<HatchPattern>,
    /// Per-entry label text color (Matplotlib `leg.get_texts()[i].set_color(...)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_color: Option<Color>,
    /// Stable per-entry identity within its legend (assigned by the Python handle; never
    /// reused after the entry is removed). Lets saved text handles keep addressing the same
    /// entry across insertions, reordering and JSON patches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entry_id: Option<u64>,
    /// Provenance key of an auto-collected entry (`"s:<axes_id>:<series_index>"` or
    /// `"p:<axes_id>:<patch_index>"`) or of a queued explicit entry (`"q:<n>"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// Largest legend `id` currently present in `guides` (`0` when none).
pub fn max_legend_id(guides: &[GuideSpec]) -> u64 {
    guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Legend { id, .. } => *id,
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// Display order of legend `entries` (indices into `entries`) after the optional
/// case-insensitive stable `alphabetize` sort and `reverse`. This is the exact permutation
/// used by the layout engine when measuring a legend, so display index `i` maps to
/// `entries[legend_display_order(..)[i]]`.
pub fn legend_display_order(
    entries: &[LegendEntry],
    alphabetize: bool,
    reverse: bool,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..entries.len()).collect();
    if alphabetize {
        order.sort_by(|&a, &b| {
            entries[a]
                .label
                .to_ascii_lowercase()
                .cmp(&entries[b].label.to_ascii_lowercase())
        });
    }
    if reverse {
        order.reverse();
    }
    order
}

/// Triangular extension caps on colorbars (UltraPlot / Matplotlib `extend=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ColorbarExtend {
    #[default]
    Neither,
    Min,
    Max,
    Both,
}

impl ColorbarExtend {
    /// Parse a colorbar extension name (`"min"`, `"max"`, `"both"`, or `"neither"`).
    pub fn from_name(name: &str) -> Self {
        match name.trim().to_ascii_lowercase().as_str() {
            "min" => Self::Min,
            "max" => Self::Max,
            "both" => Self::Both,
            _ => Self::Neither,
        }
    }
}

/// Corner location for an inset colorbar inside an axes plot box (`loc="ul"|"ur"|"ll"|"lr"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColorbarInsetLoc {
    UpperLeft,
    UpperRight,
    LowerLeft,
    LowerRight,
}

impl ColorbarInsetLoc {
    /// Parse an inset colorbar corner name (e.g. `"ul"`, `"upper right"`, `"ll"`, `"br"`).
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ul" | "upper left" | "upper_left" | "upper-left" | "top left" | "tl" => {
                Some(Self::UpperLeft)
            }
            "ur" | "upper right" | "upper_right" | "upper-right" | "top right" | "tr" => {
                Some(Self::UpperRight)
            }
            "ll" | "lower left" | "lower_left" | "lower-left" | "bottom left" | "bl" => {
                Some(Self::LowerLeft)
            }
            "lr" | "lower right" | "lower_right" | "lower-right" | "bottom right" | "br" => {
                Some(Self::LowerRight)
            }
            _ => None,
        }
    }
}

pub(super) fn default_inset_frameon() -> bool {
    true
}

pub(super) fn default_inset_cb_alpha() -> f32 {
    0.85
}

/// Configuration for an UltraPlot-style inset colorbar rendered inside a target axes corner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorbarInset {
    /// Target corner inside the axes plot box where the inset colorbar is anchored.
    pub loc: ColorbarInsetLoc,
    /// Fraction of the target axes width for the bar length (defaults to ~0.38).
    #[serde(default)]
    pub length_frac: Option<f64>,
    /// Whether to draw a translucent backing frame behind the inset colorbar (default true).
    #[serde(default = "default_inset_frameon")]
    pub frameon: bool,
    /// Opacity of the backing frame fill (default 0.85).
    #[serde(default = "default_inset_cb_alpha")]
    pub framealpha: f32,
}

/// Parallel alignment of an outer colorbar or legend along its anchor edge.
///
/// - On horizontal sides (`Top` / `Bottom`): `Start` = left, `Center` = centered, `End` = right.
/// - On vertical sides (`Left` / `Right`): `Start` = top, `Center` = centered, `End` = bottom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum GuideAlign {
    #[default]
    Center,
    Start,
    End,
}

impl GuideAlign {
    /// Parse an UltraPlot-style alignment string (`"center"`, `"top"`/`"t"`, `"bottom"`/`"b"`,
    /// `"left"`/`"l"`, `"right"`/`"r"`, `"start"`, `"end"`) given whether the guide lies along a
    /// horizontal side (`Top`/`Bottom`) or vertical side (`Left`/`Right`).
    pub fn from_name(name: &str, horizontal: bool) -> Result<Self, String> {
        let key = name.trim().to_ascii_lowercase();
        match key.as_str() {
            "center" | "c" | "middle" | "m" => Ok(Self::Center),
            "start" => Ok(Self::Start),
            "end" => Ok(Self::End),
            "left" | "l" => {
                if horizontal {
                    Ok(Self::Start)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for horizontal ('top'/'bottom') guides; use 'top', 'center', or 'bottom'"
                    ))
                }
            }
            "right" | "r" => {
                if horizontal {
                    Ok(Self::End)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for horizontal ('top'/'bottom') guides; use 'top', 'center', or 'bottom'"
                    ))
                }
            }
            "top" | "t" | "upper" | "u" => {
                if !horizontal {
                    Ok(Self::Start)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for vertical ('left'/'right') guides; use 'left', 'center', or 'right'"
                    ))
                }
            }
            "bottom" | "b" | "lower" => {
                if !horizontal {
                    Ok(Self::End)
                } else {
                    Err(format!(
                        "align={name:?} is only valid for vertical ('left'/'right') guides; use 'left', 'center', or 'right'"
                    ))
                }
            }
            _ => Err(format!(
                "unknown guide align={name:?}; expected 'center', 'left'/'right' (horizontal), or 'top'/'bottom' (vertical)"
            )),
        }
    }
}

/// Declarative figure-level or axes-level guide (colorbar or legend).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GuideSpec {
    Colorbar {
        target: GuideTarget,
        side: Side,
        colormap: String,
        vmin: f64,
        vmax: f64,
        label: Option<String>,
        ticks: Option<Vec<f64>>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
        #[serde(default)]
        extend: ColorbarExtend,
        #[serde(default)]
        inset: Option<ColorbarInset>,
        #[serde(default)]
        norm: Option<ColorNorm>,
        #[serde(default)]
        length_frac: Option<f64>,
        #[serde(default)]
        draw_edges: bool,
        #[serde(default)]
        reverse: bool,
        #[serde(default)]
        tick_loc: Option<Side>,
        #[serde(default)]
        locator: Option<LocatorSpec>,
        #[serde(default)]
        formatter: Option<FormatterSpec>,
        #[serde(default)]
        align: GuideAlign,
        #[serde(default)]
        tick_len_pt: Option<f64>,
        #[serde(default)]
        tick_dir: Option<TickDirection>,
        #[serde(default)]
        minor_ticks: bool,
        #[serde(default)]
        label_loc: Option<Side>,
        #[serde(default)]
        label_weight: Option<FontWeight>,
        #[serde(default)]
        label_rotation: Option<f64>,
        #[serde(default)]
        extend_size_pt: Option<f64>,
        #[serde(default)]
        extend_rect: bool,
        #[serde(default)]
        label_size: Option<f64>,
        #[serde(default)]
        tick_label_size: Option<f64>,
        #[serde(default)]
        id: Option<u64>,
    },
    Legend {
        target: GuideTarget,
        loc: LegendLocation,
        entries: Vec<LegendEntry>,
        title: Option<String>,
        ncols: Option<usize>,
        frameon: Option<bool>,
        fontsize: Option<f64>,
        #[serde(default)]
        order: Option<String>,
        #[serde(default)]
        center: bool,
        #[serde(default)]
        alphabetize: bool,
        #[serde(default)]
        reverse: bool,
        #[serde(default)]
        facecolor: Option<Color>,
        #[serde(default)]
        edgecolor: Option<Color>,
        #[serde(default)]
        frame_alpha: Option<f32>,
        #[serde(default)]
        align: GuideAlign,
        #[serde(default)]
        fancybox: Option<bool>,
        #[serde(default)]
        shadow: bool,
        #[serde(default)]
        columnspacing_pt: Option<f64>,
        #[serde(default)]
        pad_pt: Option<f64>,
        /// Inner padding between legend contents and frame border in points.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        borderpad_pt: Option<f64>,
        /// Legend handle swatch width in points.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        handlelength_pt: Option<f64>,
        /// Gap between legend handle swatch and entry label in points.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        handletextpad_pt: Option<f64>,
        /// Vertical gap between legend entry rows in points.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        labelspacing_pt: Option<f64>,
        #[serde(default)]
        bbox_to_anchor: Option<[f64; 2]>,
        #[serde(default)]
        bbox_to_anchor_size: Option<[f64; 2]>,
        /// Legend-wide label text color (Matplotlib `labelcolor=`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label_color: Option<Color>,
        /// Legend title text color (falls back to `label_color`, then theme).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        title_color: Option<Color>,
        /// Stable legend identity (monotonic per figure; survives JSON round-trips and
        /// guide insertions/removals so live Python proxies never retarget another legend).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<u64>,
    },
}
