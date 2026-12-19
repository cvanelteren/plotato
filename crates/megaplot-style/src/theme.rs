use crate::color::Color;
use crate::cycle::ColorCycle;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LineStyle {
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
}

impl MarkerShape {
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim() {
            "" | "none" | "None" => Some(Self::None),
            "o" | "circle" => Some(Self::Circle),
            "s" | "square" => Some(Self::Square),
            "^" | "triangle_up" => Some(Self::TriangleUp),
            "v" | "triangle_down" => Some(Self::TriangleDown),
            "D" | "d" | "diamond" => Some(Self::Diamond),
            "+" | "plus" => Some(Self::Plus),
            "x" | "X" | "cross" => Some(Self::Cross),
            "*" | "star" => Some(Self::Star),
            "h" | "H" | "hexagon" => Some(Self::Hexagon),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FontWeight {
    Normal,
    Medium,
    Bold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextAlign {
    Left,
    Center,
    Right,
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

    pub ref_width_in: f64,
    pub inner_pad_em: f64,
    pub outer_pad_em: f64,
    pub panel_pad_em: f64,
    pub panel_width_in: f64,
    pub colorbar_width_in: f64,
    pub colorbar_frameon: bool,

    pub cycle: ColorCycle,
    pub cmap_sequential: String,
    pub cmap_diverging: String,
    pub cmap_cyclic: String,
}

impl Default for Theme {
    fn default() -> Self {
        Self::ultraplot()
    }
}

impl Theme {
    pub fn ultraplot() -> Self {
        let edge = Color::from_hex("#22252A").unwrap();
        Self {
            name: "ultraplot".to_string(),
            figure_facecolor: Color::WHITE,
            axes_facecolor: Color::WHITE,
            axes_edgecolor: edge,
            axes_linewidth: 0.7,
            axes_spines: SpineVisibility::default(),
            axes_grid: false,
            axes_xmargin: 0.05,
            axes_ymargin: 0.05,

            font_families: vec![
                "Helvetica".to_string(),
                "Arial".to_string(),
                "DejaVu Sans".to_string(),
                "sans-serif".to_string(),
            ],
            font_size: 8.8,
            title_size: 9.2,
            title_weight: FontWeight::Normal,
            title_pad: 5.0,
            title_color: Color::BLACK,
            label_size: 9.2,
            label_pad: 4.0,
            label_color: edge,
            suptitle_size: 10.56,
            suptitle_weight: FontWeight::Bold,
            suptitle_pad: 5.0,
            abc_size: 10.0,
            abc_weight: FontWeight::Bold,

            tick_label_size: 8.0,
            tick_color: edge,
            tick_major_size: 3.0,
            tick_minor_size: 1.5,
            tick_major_width: 0.7,
            tick_minor_width: 0.56,
            tick_major_pad: 2.0,
            tick_direction: TickDirection::Out,
            tick_minor_visible: false,

            grid_color: Color::BLACK,
            grid_alpha: 0.10,
            grid_linewidth: 0.7,
            grid_linestyle: LineStyle::Solid,

            line_width: 1.45,
            marker_size: 4.0,
            patch_linewidth: 0.6,
            patch_edgecolor: edge,

            legend_fontsize: 7.8,
            legend_frameon: false,
            legend_framealpha: 0.8,
            legend_edgecolor: edge,
            legend_facecolor: Color::WHITE,

            ref_width_in: 2.7,
            inner_pad_em: 1.0,
            outer_pad_em: 0.5,
            panel_pad_em: 0.5,
            panel_width_in: 0.5,
            colorbar_width_in: 0.2,
            colorbar_frameon: true,

            cycle: ColorCycle::nature_minimal(),
            cmap_sequential: "Fire".to_string(),
            cmap_diverging: "BuRd".to_string(),
            cmap_cyclic: "twilight".to_string(),
        }
    }

    pub fn dark() -> Self {
        let mut t = Self::ultraplot();
        t.name = "dark".to_string();
        t.figure_facecolor = Color::from_hex("#121418").unwrap();
        t.axes_facecolor = Color::from_hex("#181b20").unwrap();
        t.axes_edgecolor = Color::from_hex("#d0d5dd").unwrap();
        t.title_color = Color::from_hex("#f2f4f7").unwrap();
        t.label_color = Color::from_hex("#d0d5dd").unwrap();
        t.tick_color = Color::from_hex("#d0d5dd").unwrap();
        t.grid_color = Color::WHITE;
        t.grid_alpha = 0.12;
        t.legend_facecolor = Color::from_hex("#181b20").unwrap();
        t.legend_edgecolor = Color::from_hex("#475467").unwrap();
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

    pub fn by_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ultraplot" | "default" => Some(Self::ultraplot()),
            "dark" => Some(Self::dark()),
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
        assert_eq!(t.axes_edgecolor.to_hex(), "#22252a");
        assert!((t.axes_linewidth - 0.7).abs() < 1e-9);
        assert!(t.axes_spines.left);
        assert!(t.axes_spines.bottom);
        assert!(!t.axes_spines.top);
        assert!(!t.axes_spines.right);
        assert!(!t.axes_grid);
        assert!((t.axes_xmargin - 0.05).abs() < 1e-9);
        assert!((t.axes_ymargin - 0.05).abs() < 1e-9);
        assert!((t.font_size - 8.8).abs() < 1e-9);
        assert!((t.title_size - 9.2).abs() < 1e-9);
        assert_eq!(t.title_weight, FontWeight::Normal);
        assert!((t.title_pad - 5.0).abs() < 1e-9);
        assert_eq!(t.title_color, Color::BLACK);
        assert!((t.label_size - 9.2).abs() < 1e-9);
        assert!((t.label_pad - 4.0).abs() < 1e-9);
        assert!((t.tick_label_size - 8.0).abs() < 1e-9);
        assert!((t.tick_major_size - 3.0).abs() < 1e-9);
        assert!((t.tick_major_width - 0.7).abs() < 1e-9);
        assert!((t.tick_major_pad - 2.0).abs() < 1e-9);
        assert_eq!(t.tick_direction, TickDirection::Out);
        assert!(!t.tick_minor_visible);
        assert!((t.legend_fontsize - 7.8).abs() < 1e-9);
        assert!(!t.legend_frameon);
        assert!((t.suptitle_size - 10.56).abs() < 1e-9);
        assert_eq!(t.suptitle_weight, FontWeight::Bold);
        assert!((t.abc_size - 10.0).abs() < 1e-9);
        assert_eq!(t.abc_weight, FontWeight::Bold);
        assert!((t.line_width - 1.45).abs() < 1e-9);
        assert!((t.marker_size - 4.0).abs() < 1e-9);
        assert!((t.patch_linewidth - 0.6).abs() < 1e-9);
        assert!((t.ref_width_in - 2.7).abs() < 1e-9);
        assert!((t.colorbar_width_in - 0.2).abs() < 1e-9);
        assert!(t.colorbar_frameon);
        assert_eq!(t.cmap_sequential, "Fire");
        assert_eq!(t.cmap_diverging, "BuRd");
        assert_eq!(t.cmap_cyclic, "twilight");
        assert_eq!(t.cycle.name, "nature_minimal");
    }

    #[test]
    fn theme_by_name_variants() {
        assert_eq!(Theme::by_name("ultraplot").unwrap(), Theme::ultraplot());
        assert_eq!(Theme::by_name("DEFAULT").unwrap(), Theme::ultraplot());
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
        assert_eq!(MarkerShape::from_str_spec("^"), Some(MarkerShape::TriangleUp));
        assert_eq!(MarkerShape::from_str_spec("D"), Some(MarkerShape::Diamond));
        assert_eq!(MarkerShape::from_str_spec("unknown"), None);
    }
}
