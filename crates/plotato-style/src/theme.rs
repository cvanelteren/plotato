use crate::color::Color;
use crate::cycle::ColorCycle;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LineCap {
    #[default]
    Butt,
    Round,
    Square,
}

impl LineCap {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "butt" => Some(Self::Butt),
            "round" => Some(Self::Round),
            "projecting" | "square" => Some(Self::Square),
            _ => None,
        }
    }

    pub fn as_svg_str(self) -> &'static str {
        match self {
            Self::Butt => "butt",
            Self::Round => "round",
            Self::Square => "square",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineStyle {
    #[default]
    Solid,
    Dashed,
    Dotted,
    DashDot,
    None,
}

impl LineStyle {
    pub fn dash_array(self, linewidth: f64) -> Vec<f64> {
        let lw = linewidth.max(0.5);
        match self {
            Self::Solid | Self::None => Vec::new(),
            Self::Dashed => vec![4.0 * lw, 2.2 * lw],
            Self::Dotted => vec![1.1 * lw, 1.8 * lw],
            Self::DashDot => vec![4.0 * lw, 1.8 * lw, 1.1 * lw, 1.8 * lw],
        }
    }

    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "-" | "solid" => Some(Self::Solid),
            "--" | "dashed" => Some(Self::Dashed),
            ":" | "dotted" => Some(Self::Dotted),
            "-." | "dashdot" | "dash-dot" => Some(Self::DashDot),
            "" | "none" | " " => Some(Self::None),
            _ => None,
        }
    }
}

/// Normalize a custom dash pattern (in points) per SVG/PDF/Canvas rules:
/// filters to finite positive entries, returns `None` when empty, and duplicates
/// odd-length patterns (`[a, b, c]` -> `[a, b, c, a, b, c]`) so every backend
/// (including `tiny_skia::StrokeDash`, which requires even-length arrays) renders
/// the exact same alternating on/off dash cycle.
pub fn normalize_dash_pattern(pat: &[f64]) -> Option<Vec<f64>> {
    let mut valid: Vec<f64> = pat
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if valid.is_empty() {
        return None;
    }
    if valid.len() % 2 == 1 {
        let copy = valid.clone();
        valid.extend(copy);
    }
    Some(valid)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MarkerShape {
    None,
    Circle,
    Square,
    TriangleUp,
    TriangleDown,
    Diamond,
    Plus,
    Cross,
    Star,
    Hexagon,
    HalfCircleLeft,
    HLine,
    VLine,
    XFilled,
    PlusFilled,
    TriangleRight,
    TriangleLeft,
    Pentagon,
    Point,
    Pixel,
    TriDown,
    TriUp,
    TriLeft,
    TriRight,
    Octagon,
}

impl MarkerShape {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim() {
            "" | "none" | "None" => Some(Self::None),
            "o" | "circle" => Some(Self::Circle),
            "s" | "square" => Some(Self::Square),
            "^" | "triangle_up" => Some(Self::TriangleUp),
            "v" | "triangle_down" => Some(Self::TriangleDown),
            ">" | "triangle_right" | "triangle-right" => Some(Self::TriangleRight),
            "<" | "triangle_left" | "triangle-left" => Some(Self::TriangleLeft),
            "D" | "d" | "diamond" => Some(Self::Diamond),
            "+" | "plus" => Some(Self::Plus),
            "P" | "plus_filled" | "plus-filled" => Some(Self::PlusFilled),
            "x" | "cross" => Some(Self::Cross),
            "X" | "x_filled" | "x-filled" => Some(Self::XFilled),
            "*" | "star" => Some(Self::Star),
            "p" | "pentagon" => Some(Self::Pentagon),
            "h" | "H" | "hexagon" => Some(Self::Hexagon),
            "8" | "octagon" => Some(Self::Octagon),
            "." | "point" => Some(Self::Point),
            "," | "pixel" => Some(Self::Pixel),
            "1" | "tri_down" | "tri-down" => Some(Self::TriDown),
            "2" | "tri_up" | "tri-up" => Some(Self::TriUp),
            "3" | "tri_left" | "tri-left" => Some(Self::TriLeft),
            "4" | "tri_right" | "tri-right" => Some(Self::TriRight),
            "half" | "half_circle" | "half_circle_left" | "half-circle" | "half-circle-left" => {
                Some(Self::HalfCircleLeft)
            }
            "_" | "hline" | "h_line" | "h-line" | "HLine" => Some(Self::HLine),
            "|" | "vline" | "v_line" | "v-line" | "VLine" => Some(Self::VLine),
            _ => None,
        }
    }

    /// Returns `true` for stroke-only markers (no interior fill region).
    #[inline]
    pub fn is_stroke_only(self) -> bool {
        matches!(
            self,
            Self::Plus
                | Self::Cross
                | Self::HLine
                | Self::VLine
                | Self::TriDown
                | Self::TriUp
                | Self::TriLeft
                | Self::TriRight
        )
    }
}

pub use crate::hatch::{HatchCounts, HatchPattern};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FontWeight {
    #[default]
    Normal,
    Medium,
    Bold,
}

impl FontWeight {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        let tok = s.trim().to_ascii_lowercase();
        match tok.as_str() {
            "normal" | "regular" | "book" | "light" | "ultralight" | "100" | "200" | "300"
            | "400" => Some(Self::Normal),
            "medium" | "roman" | "500" => Some(Self::Medium),
            "bold" | "semibold" | "demibold" | "demi" | "heavy" | "black" | "extra bold"
            | "extrabold" | "ultrabold" | "600" | "700" | "800" | "900" => Some(Self::Bold),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum TextVAlign {
    #[default]
    Center,
    Top,
    Bottom,
    Baseline,
}

impl TextVAlign {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "center" | "centre" | "c" | "middle" | "center_baseline" => Some(Self::Center),
            "top" | "t" => Some(Self::Top),
            "bottom" | "b" => Some(Self::Bottom),
            "baseline" => Some(Self::Baseline),
            _ => None,
        }
    }
}

/// Default multi-line text line-height multiplier (relative to font size).
pub const DEFAULT_LINESPACING: f64 = 1.22;

/// Shift an anchor `y` (top-down points) to the vertical center of an `n_lines` text block.
#[inline]
pub fn valign_center_y(y: f64, valign: TextVAlign, font_size: f64, n_lines: usize) -> f64 {
    valign_center_y_with_linespacing(y, valign, font_size, n_lines, DEFAULT_LINESPACING)
}

/// Shift an anchor `y` (top-down points) to the vertical center of an `n_lines` text block
/// using an explicit `linespacing` multiplier.
#[inline]
pub fn valign_center_y_with_linespacing(
    y: f64,
    valign: TextVAlign,
    font_size: f64,
    n_lines: usize,
    linespacing: f64,
) -> f64 {
    let n = n_lines.max(1);
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let line_height = font_size * ls;
    let total_h = (n as f64) * line_height;
    match valign {
        TextVAlign::Center => y,
        TextVAlign::Top => y + 0.5 * total_h,
        TextVAlign::Bottom => y - 0.5 * total_h,
        TextVAlign::Baseline => {
            y - 0.34 * font_size - 0.5 * (n.saturating_sub(1) as f64) * line_height
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TickDirection {
    Out,
    In,
    InOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpineVisibility {
    pub left: bool,
    pub right: bool,
    pub top: bool,
    pub bottom: bool,
}

impl Default for SpineVisibility {
    fn default() -> Self {
        // UltraPlot 2.7 default: clean left & bottom spines only
        Self {
            left: true,
            right: false,
            top: false,
            bottom: true,
        }
    }
}

/// Complete visual theme. `Theme::ultraplot()` matches UltraPlot 2.7 defaults exactly.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Theme {
    pub name: String,
    pub figure_facecolor: Color,
    pub axes_facecolor: Color,
    pub axes_edgecolor: Color,
    pub axes_linewidth: f64,
    pub axes_spines: SpineVisibility,
    pub axes_grid: bool,
    #[serde(default)]
    pub axes_grid_minor: bool,
    pub axes_xmargin: f64,
    pub axes_ymargin: f64,

    pub font_families: Vec<String>,
    pub font_size: f64,
    pub title_size: f64,
    pub title_weight: FontWeight,
    pub title_pad: f64,
    pub title_color: Color,
    pub label_size: f64,
    pub label_pad: f64,
    pub label_color: Color,
    pub suptitle_size: f64,
    pub suptitle_weight: FontWeight,
    pub suptitle_pad: f64,
    pub abc_size: f64,
    pub abc_weight: FontWeight,
    #[serde(default)]
    pub abc_color: Option<Color>,

    pub tick_label_size: f64,
    pub tick_color: Color,
    pub tick_major_size: f64,
    pub tick_minor_size: f64,
    pub tick_major_width: f64,
    pub tick_minor_width: f64,
    pub tick_major_pad: f64,
    pub tick_direction: TickDirection,
    pub tick_minor_visible: bool,

    pub grid_color: Color,
    pub grid_alpha: f32,
    #[serde(default = "default_grid_minor_alpha")]
    pub grid_minor_alpha: f32,
    pub grid_linewidth: f64,
    pub grid_linestyle: LineStyle,

    pub line_width: f64,
    pub marker_size: f64,
    pub patch_linewidth: f64,
    pub patch_edgecolor: Color,

    pub legend_fontsize: f64,
    pub legend_frameon: bool,
    pub legend_framealpha: f32,
    pub legend_edgecolor: Color,
    pub legend_facecolor: Color,
    #[serde(default = "default_legend_borderpad_em")]
    pub legend_borderpad_em: f64,
    #[serde(default = "default_legend_handlelength_em")]
    pub legend_handlelength_em: f64,
    #[serde(default = "default_legend_handletextpad_em")]
    pub legend_handletextpad_em: f64,
    #[serde(default = "default_legend_labelspacing_em")]
    pub legend_labelspacing_em: f64,
    #[serde(default = "default_legend_columnspacing_em")]
    pub legend_columnspacing_em: f64,

    pub ref_width_in: f64,
    pub inner_pad_em: f64,
    pub outer_pad_em: f64,
    pub panel_pad_em: f64,
    #[serde(default = "default_colorbar_pad_em")]
    pub colorbar_pad_em: f64,
    pub panel_width_in: f64,
    pub colorbar_width_in: f64,
    pub colorbar_frameon: bool,

    pub cycle: ColorCycle,
    pub cmap_sequential: String,
    pub cmap_diverging: String,
    pub cmap_cyclic: String,
}

fn default_colorbar_pad_em() -> f64 {
    1.22
}

fn default_grid_minor_alpha() -> f32 {
    0.055
}

fn default_legend_borderpad_em() -> f64 {
    0.4
}

fn default_legend_handlelength_em() -> f64 {
    1.6
}

fn default_legend_handletextpad_em() -> f64 {
    0.5
}

fn default_legend_labelspacing_em() -> f64 {
    0.5
}

fn default_legend_columnspacing_em() -> f64 {
    1.5
}

impl Default for Theme {
    fn default() -> Self {
        Self::ultraplot()
    }
}

impl Theme {
    /// UltraPlot 2.7 shipped stock theme (`colorblind` Okabe-Ito cycle, 4 spines, subtle grid, minor ticks, `TeX Gyre Heros`).
    pub fn ultraplot() -> Self {
        let edge = Color::BLACK;
        Self {
            name: "ultraplot".to_string(),
            figure_facecolor: Color::WHITE,
            axes_facecolor: Color::WHITE,
            axes_edgecolor: edge,
            axes_linewidth: 0.6,
            axes_spines: SpineVisibility {
                left: true,
                bottom: true,
                top: true,
                right: true,
            },
            axes_grid: true,
            axes_grid_minor: false,
            axes_xmargin: 0.05,
            axes_ymargin: 0.05,

            font_families: vec![
                "TeX Gyre Heros".to_string(),
                "DejaVu Sans".to_string(),
                "Helvetica".to_string(),
                "Arial".to_string(),
                "sans-serif".to_string(),
            ],
            font_size: 9.0,
            title_size: 10.0,
            title_weight: FontWeight::Normal,
            title_pad: 5.0,
            title_color: Color::BLACK,
            label_size: 9.0,
            label_pad: 4.0,
            label_color: edge,
            suptitle_size: 10.8,
            suptitle_weight: FontWeight::Bold,
            suptitle_pad: 5.0,
            abc_size: 10.0,
            abc_weight: FontWeight::Bold,
            abc_color: None,

            tick_label_size: 8.6,
            tick_color: edge,
            tick_major_size: 4.0,
            tick_minor_size: 2.0,
            tick_major_width: 0.6,
            tick_minor_width: 0.48,
            tick_major_pad: 2.0,
            tick_direction: TickDirection::Out,
            tick_minor_visible: true,

            grid_color: Color::BLACK,
            grid_alpha: 0.10,
            grid_minor_alpha: default_grid_minor_alpha(),
            grid_linewidth: 0.6,
            grid_linestyle: LineStyle::Solid,

            line_width: 1.5,
            marker_size: 6.0,
            patch_linewidth: 0.6,
            patch_edgecolor: edge,

            legend_fontsize: 8.6,
            legend_frameon: true,
            legend_framealpha: 0.8,
            legend_edgecolor: edge,
            legend_facecolor: Color::WHITE,
            legend_borderpad_em: default_legend_borderpad_em(),
            legend_handlelength_em: default_legend_handlelength_em(),
            legend_handletextpad_em: default_legend_handletextpad_em(),
            legend_labelspacing_em: default_legend_labelspacing_em(),
            legend_columnspacing_em: default_legend_columnspacing_em(),

            ref_width_in: 2.7,
            inner_pad_em: 1.0,
            outer_pad_em: 0.5,
            panel_pad_em: 0.5,
            colorbar_pad_em: 1.22,
            panel_width_in: 0.5,
            colorbar_width_in: 0.2,
            colorbar_frameon: true,

            cycle: ColorCycle::colorblind(),
            cmap_sequential: "Fire".to_string(),
            cmap_diverging: "BuRd".to_string(),
            cmap_cyclic: "twilight".to_string(),
        }
    }

    /// Clean minimalist 2-spine scientific theme (`nature_minimal` muted palette, no top/right spines, no grid).
    pub fn nature_minimal() -> Self {
        let edge = Color::from_rgba8(0x22, 0x25, 0x2A, 0xFF);
        let mut t = Self::ultraplot();
        t.name = "nature_minimal".to_string();
        t.axes_edgecolor = edge;
        t.axes_linewidth = 0.7;
        t.axes_spines = SpineVisibility::default();
        t.axes_grid = false;
        t.font_size = 8.8;
        t.title_size = 9.2;
        t.label_size = 9.2;
        t.label_color = edge;
        t.suptitle_size = 10.56;
        t.tick_label_size = 8.0;
        t.tick_color = edge;
        t.tick_major_size = 3.0;
        t.tick_minor_size = 1.5;
        t.tick_major_width = 0.7;
        t.tick_minor_width = 0.56;
        t.tick_minor_visible = false;
        t.grid_linewidth = 0.7;
        t.line_width = 1.45;
        t.marker_size = 4.0;
        t.patch_edgecolor = edge;
        t.legend_fontsize = 7.8;
        t.legend_frameon = false;
        t.legend_edgecolor = edge;
        t.cycle = ColorCycle::nature_minimal();
        t
    }

    pub fn dark() -> Self {
        let mut t = Self::ultraplot();
        t.name = "dark".to_string();
        t.figure_facecolor = Color::from_rgba8(0x12, 0x14, 0x18, 0xFF);
        t.axes_facecolor = Color::from_rgba8(0x18, 0x1B, 0x20, 0xFF);
        t.axes_edgecolor = Color::from_rgba8(0xD0, 0xD5, 0xDD, 0xFF);
        t.title_color = Color::from_rgba8(0xF2, 0xF4, 0xF7, 0xFF);
        t.label_color = Color::from_rgba8(0xD0, 0xD5, 0xDD, 0xFF);
        t.tick_color = Color::from_rgba8(0xD0, 0xD5, 0xDD, 0xFF);
        t.grid_color = Color::WHITE;
        t.grid_alpha = 0.12;
        t.grid_minor_alpha = 0.066;
        t.legend_facecolor = Color::from_rgba8(0x18, 0x1B, 0x20, 0xFF);
        t.legend_edgecolor = Color::from_rgba8(0x47, 0x54, 0x67, 0xFF);
        t
    }

    pub fn publication() -> Self {
        let mut t = Self::ultraplot();
        t.name = "publication".to_string();
        t.axes_linewidth = 0.65;
        t.line_width = 1.25;
        t.font_size = 8.0;
        t.title_size = 8.5;
        t.label_size = 8.5;
        t.tick_label_size = 7.5;
        t.legend_fontsize = 7.2;
        t
    }

    pub fn nature() -> Self {
        let mut t = Self::publication();
        t.name = "nature".to_string();
        t.axes_linewidth = 0.6;
        t.line_width = 1.2;
        t.cycle = ColorCycle::nature_minimal();
        t
    }

    /// Primary requested font family (first entry of `font_families`, or `""` if empty).
    #[inline]
    pub fn primary_font_family(&self) -> &str {
        self.font_families.first().map(String::as_str).unwrap_or("")
    }

    /// Full comma-separated CSS/rc font family fallback stack (`"A, B, sans-serif"`),
    /// borrowing without allocation when zero or one family is configured.
    #[inline]
    pub fn font_family_stack(&self) -> std::borrow::Cow<'_, str> {
        match self.font_families.as_slice() {
            [] => std::borrow::Cow::Borrowed(""),
            [only] => std::borrow::Cow::Borrowed(only.as_str()),
            many => std::borrow::Cow::Owned(many.join(", ")),
        }
    }

    pub fn by_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ultraplot" | "default" => Some(Self::ultraplot()),
            "nature_minimal" | "minimal" => Some(Self::nature_minimal()),
            "dark" | "dark_background" => Some(Self::dark()),
            "publication" => Some(Self::publication()),
            "nature" => Some(Self::nature()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ultraplot_theme_matches_architecture_defaults() {
        let t = Theme::ultraplot();
        assert_eq!(Theme::default(), t);
        assert_eq!(t.figure_facecolor, Color::WHITE);
        assert_eq!(t.axes_facecolor, Color::WHITE);
        assert_eq!(t.axes_edgecolor, Color::BLACK);
        assert!((t.axes_linewidth - 0.6).abs() < 1e-9);
        assert!(t.axes_spines.left);
        assert!(t.axes_spines.bottom);
        assert!(t.axes_spines.top);
        assert!(t.axes_spines.right);
        assert!(t.axes_grid);
        assert!((t.axes_xmargin - 0.05).abs() < 1e-9);
        assert!((t.axes_ymargin - 0.05).abs() < 1e-9);
        assert!((t.font_size - 9.0).abs() < 1e-9);
        assert!((t.title_size - 10.0).abs() < 1e-9);
        assert_eq!(t.title_weight, FontWeight::Normal);
        assert!((t.title_pad - 5.0).abs() < 1e-9);
        assert_eq!(t.title_color, Color::BLACK);
        assert!((t.label_size - 9.0).abs() < 1e-9);
        assert!((t.label_pad - 4.0).abs() < 1e-9);
        assert!((t.tick_label_size - 8.6).abs() < 1e-9);
        assert!((t.tick_major_size - 4.0).abs() < 1e-9);
        assert!((t.tick_major_width - 0.6).abs() < 1e-9);
        assert!((t.tick_major_pad - 2.0).abs() < 1e-9);
        assert_eq!(t.tick_direction, TickDirection::Out);
        assert!(t.tick_minor_visible);
        assert!((t.marker_size - 6.0).abs() < 1e-9);
        assert!((t.legend_fontsize - 8.6).abs() < 1e-9);
        assert!(t.legend_frameon);
        assert!((t.colorbar_pad_em - 1.22).abs() < 1e-9);
        assert!((t.ref_width_in - 2.7).abs() < 1e-9);
        assert!((t.colorbar_width_in - 0.2).abs() < 1e-9);
        assert!(t.colorbar_frameon);
        assert_eq!(t.cmap_sequential, "Fire");
        assert_eq!(t.cmap_diverging, "BuRd");
        assert_eq!(t.cmap_cyclic, "twilight");
        assert_eq!(t.cycle.name, "colorblind");

        let nm = Theme::nature_minimal();
        assert_eq!(nm.axes_edgecolor.to_hex(), "#22252a");
        assert!(!nm.axes_spines.top);
        assert!(!nm.axes_spines.right);
        assert!(!nm.axes_grid);
        assert!(!nm.legend_frameon);
        assert_eq!(nm.cycle.name, "nature_minimal");
    }

    #[test]
    fn theme_by_name_variants() {
        assert_eq!(Theme::by_name("ultraplot").unwrap(), Theme::ultraplot());
        assert_eq!(Theme::by_name("DEFAULT").unwrap(), Theme::ultraplot());
        assert_eq!(
            Theme::by_name("nature_minimal").unwrap(),
            Theme::nature_minimal()
        );
        assert_eq!(Theme::by_name("minimal").unwrap(), Theme::nature_minimal());
        assert_eq!(Theme::by_name("dark").unwrap(), Theme::dark());
        assert_eq!(Theme::by_name("publication").unwrap(), Theme::publication());
        assert_eq!(Theme::by_name("nature").unwrap(), Theme::nature());
        assert!(Theme::by_name("nonexistent").is_none());
    }

    #[test]
    fn linestyle_and_marker_parsing() {
        assert_eq!(LineStyle::from_str_spec("--"), Some(LineStyle::Dashed));
        assert_eq!(LineStyle::from_str_spec("-."), Some(LineStyle::DashDot));
        assert_eq!(LineStyle::from_str_spec(":"), Some(LineStyle::Dotted));
        assert_eq!(LineStyle::from_str_spec("none"), Some(LineStyle::None));
        assert!(LineStyle::Solid.dash_array(1.5).is_empty());
        assert_eq!(LineStyle::DashDot.dash_array(1.0).len(), 4);

        assert_eq!(MarkerShape::from_str_spec("o"), Some(MarkerShape::Circle));
        assert_eq!(
            MarkerShape::from_str_spec("^"),
            Some(MarkerShape::TriangleUp)
        );
        assert_eq!(MarkerShape::from_str_spec("D"), Some(MarkerShape::Diamond));
        assert_eq!(
            MarkerShape::from_str_spec("half"),
            Some(MarkerShape::HalfCircleLeft)
        );
        assert_eq!(
            MarkerShape::from_str_spec("half_circle_left"),
            Some(MarkerShape::HalfCircleLeft)
        );
        assert_eq!(MarkerShape::from_str_spec("x"), Some(MarkerShape::Cross));
        assert_eq!(MarkerShape::from_str_spec("X"), Some(MarkerShape::XFilled));
        assert_eq!(
            MarkerShape::from_str_spec("x_filled"),
            Some(MarkerShape::XFilled)
        );
        assert_eq!(MarkerShape::from_str_spec("+"), Some(MarkerShape::Plus));
        assert_eq!(
            MarkerShape::from_str_spec("P"),
            Some(MarkerShape::PlusFilled)
        );
        assert_eq!(
            MarkerShape::from_str_spec(">"),
            Some(MarkerShape::TriangleRight)
        );
        assert_eq!(
            MarkerShape::from_str_spec("<"),
            Some(MarkerShape::TriangleLeft)
        );
        assert_eq!(MarkerShape::from_str_spec("p"), Some(MarkerShape::Pentagon));
        assert_eq!(MarkerShape::from_str_spec("."), Some(MarkerShape::Point));
        assert_eq!(MarkerShape::from_str_spec(","), Some(MarkerShape::Pixel));
        assert_eq!(MarkerShape::from_str_spec("1"), Some(MarkerShape::TriDown));
        assert_eq!(MarkerShape::from_str_spec("2"), Some(MarkerShape::TriUp));
        assert_eq!(MarkerShape::from_str_spec("3"), Some(MarkerShape::TriLeft));
        assert_eq!(MarkerShape::from_str_spec("4"), Some(MarkerShape::TriRight));
        assert_eq!(MarkerShape::from_str_spec("8"), Some(MarkerShape::Octagon));
        assert!(MarkerShape::Cross.is_stroke_only());
        assert!(MarkerShape::TriDown.is_stroke_only());
        assert!(MarkerShape::HLine.is_stroke_only());
        assert!(MarkerShape::VLine.is_stroke_only());
        assert_eq!(MarkerShape::from_str_spec("_"), Some(MarkerShape::HLine));
        assert_eq!(
            MarkerShape::from_str_spec("hline"),
            Some(MarkerShape::HLine)
        );
        assert_eq!(
            MarkerShape::from_str_spec("HLine"),
            Some(MarkerShape::HLine)
        );
        assert_eq!(MarkerShape::from_str_spec("|"), Some(MarkerShape::VLine));
        assert_eq!(
            MarkerShape::from_str_spec("vline"),
            Some(MarkerShape::VLine)
        );
        assert_eq!(
            MarkerShape::from_str_spec("VLine"),
            Some(MarkerShape::VLine)
        );
        assert!(!MarkerShape::XFilled.is_stroke_only());
        assert!(!MarkerShape::PlusFilled.is_stroke_only());
        assert_eq!(MarkerShape::from_str_spec("unknown"), None);
    }

    #[test]
    fn hatch_pattern_default_and_is_none() {
        let default_hatch = HatchPattern::default();
        assert_eq!(default_hatch, HatchPattern::None);
        assert!(default_hatch.is_none());
        assert!(!HatchPattern::Slash.is_none());
        assert!(!HatchPattern::BackSlash.is_none());
        assert!(!HatchPattern::Cross.is_none());
        assert!(!HatchPattern::Plus.is_none());
        assert!(!HatchPattern::Horizontal.is_none());
        assert!(!HatchPattern::Vertical.is_none());
        assert!(!HatchPattern::Dots.is_none());
    }

    #[test]
    fn hatch_pattern_from_str_spec() {
        assert_eq!(HatchPattern::from_str_spec(""), Some(HatchPattern::None));
        assert_eq!(
            HatchPattern::from_str_spec("none"),
            Some(HatchPattern::None)
        );
        assert_eq!(
            HatchPattern::from_str_spec("None"),
            Some(HatchPattern::None)
        );
        assert_eq!(HatchPattern::from_str_spec("/"), Some(HatchPattern::Slash));
        assert_eq!(
            HatchPattern::from_str_spec("//"),
            Some(HatchPattern::Custom {
                slash: 2,
                backslash: 0,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            })
        );
        assert_eq!(
            HatchPattern::from_str_spec("////"),
            Some(HatchPattern::Custom {
                slash: 4,
                backslash: 0,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            })
        );
        assert_eq!(
            HatchPattern::from_str_spec("\\"),
            Some(HatchPattern::BackSlash)
        );
        assert_eq!(
            HatchPattern::from_str_spec("\\\\"),
            Some(HatchPattern::Custom {
                slash: 0,
                backslash: 2,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            })
        );
        assert_eq!(HatchPattern::from_str_spec("x"), Some(HatchPattern::Cross));
        assert_eq!(HatchPattern::from_str_spec("X"), Some(HatchPattern::Cross));
        assert_eq!(
            HatchPattern::from_str_spec("xx"),
            Some(HatchPattern::Custom {
                slash: 2,
                backslash: 2,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            })
        );
        assert_eq!(
            HatchPattern::from_str_spec("//xx"),
            Some(HatchPattern::Custom {
                slash: 4,
                backslash: 2,
                horizontal: 0,
                vertical: 0,
                dots: 0,
            })
        );
        assert_eq!(HatchPattern::from_str_spec("+"), Some(HatchPattern::Plus));
        assert_eq!(
            HatchPattern::from_str_spec("++"),
            Some(HatchPattern::Custom {
                slash: 0,
                backslash: 0,
                horizontal: 2,
                vertical: 2,
                dots: 0,
            })
        );
        assert_eq!(
            HatchPattern::from_str_spec("-"),
            Some(HatchPattern::Horizontal)
        );
        assert_eq!(
            HatchPattern::from_str_spec("--"),
            Some(HatchPattern::Custom {
                slash: 0,
                backslash: 0,
                horizontal: 2,
                vertical: 0,
                dots: 0,
            })
        );
        assert_eq!(
            HatchPattern::from_str_spec("|"),
            Some(HatchPattern::Vertical)
        );
        assert_eq!(
            HatchPattern::from_str_spec("||"),
            Some(HatchPattern::Custom {
                slash: 0,
                backslash: 0,
                horizontal: 0,
                vertical: 2,
                dots: 0,
            })
        );
        assert_eq!(HatchPattern::from_str_spec("."), Some(HatchPattern::Dots));
        assert_eq!(
            HatchPattern::from_str_spec(".."),
            Some(HatchPattern::Custom {
                slash: 0,
                backslash: 0,
                horizontal: 0,
                vertical: 0,
                dots: 2,
            })
        );
        assert_eq!(HatchPattern::from_str_spec("o"), Some(HatchPattern::Dots));
        assert_eq!(HatchPattern::from_str_spec("O"), Some(HatchPattern::Dots));
        assert_eq!(
            HatchPattern::from_str_spec("  /  "),
            Some(HatchPattern::Slash)
        );
        assert_eq!(HatchPattern::from_str_spec("unknown"), None);
        assert_eq!(HatchPattern::from_str_spec("*"), None);
    }

    #[test]
    fn hatch_pattern_serde_roundtrip() {
        let variants = [
            HatchPattern::None,
            HatchPattern::Slash,
            HatchPattern::BackSlash,
            HatchPattern::Cross,
            HatchPattern::Plus,
            HatchPattern::Horizontal,
            HatchPattern::Vertical,
            HatchPattern::Dots,
        ];
        for variant in variants {
            let json = serde_json::to_string(&variant).unwrap();
            let decoded: HatchPattern = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, variant);
        }
    }

    #[test]
    fn theme_minor_grid_fields_serde_backward_compat() {
        let t = Theme::ultraplot();
        assert!(!t.axes_grid_minor);
        assert!((t.grid_minor_alpha - 0.055).abs() < 1e-6);

        let mut val = serde_json::to_value(&t).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("axes_grid_minor");
        obj.remove("grid_minor_alpha");
        let decoded: Theme = serde_json::from_value(val).unwrap();
        assert_eq!(decoded, t);
    }

    #[test]
    fn normalize_dash_pattern_duplicates_odd_length_and_filters_invalid() {
        assert_eq!(
            normalize_dash_pattern(&[4.0, 2.0, 1.0]),
            Some(vec![4.0, 2.0, 1.0, 4.0, 2.0, 1.0])
        );
        assert_eq!(normalize_dash_pattern(&[6.0, 2.0]), Some(vec![6.0, 2.0]));
        assert_eq!(normalize_dash_pattern(&[0.0, -1.0, f64::NAN]), None);
        assert_eq!(normalize_dash_pattern(&[]), None);
    }
}
