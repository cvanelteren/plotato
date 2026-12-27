//! Curated publication journal layout presets with exact physical column widths,
//! typography, stroke weights, and print DPI.

use crate::cycle::ColorCycle;
use crate::theme::{FontWeight, SpineVisibility, Theme, TickDirection};
use serde::{Deserialize, Serialize};

/// Exact millimeters per inch (`1 in = 25.4 mm`).
pub const MM_PER_INCH: f64 = 25.4;

/// Minimum valid figure dimension in inches (`0.1 in = 2.54 mm`).
pub const MIN_FIGURE_DIM_IN: f64 = 0.1;

/// Maximum valid figure dimension in inches (`1000 in = 25.4 m`), preventing
/// overflow to `inf` / JSON `null` for pathological `columns` or `aspect` inputs.
pub const MAX_FIGURE_DIM_IN: f64 = 1000.0;

/// Canonical names of all built-in publication journal presets.
pub const JOURNAL_PRESET_NAMES: &[&str] = &[
    "nature", "science", "pnas", "ieee", "aps", "cell", "lancet", "nejm",
];

/// Curated publication layout preset encapsulating exact journal column widths (in mm),
/// typography, stroke weights, and print resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JournalPreset {
    /// Canonical lowercase identifier (e.g. `"nature"`, `"ieee"`).
    pub name: String,
    /// Human-readable journal name (e.g. `"Nature"`, `"IEEE Transactions"`).
    pub display_name: String,
    /// Single-column width in millimeters.
    pub col1_mm: f64,
    /// Optional 1.5-column width in millimeters (linearly interpolated when `None`).
    pub col15_mm: Option<f64>,
    /// Double-column / full-page width in millimeters.
    pub col2_mm: f64,
    /// Default width-to-height aspect ratio (`width / height`) when no aspect is supplied.
    pub default_aspect: f64,
    /// Primary font family classification (`"sans-serif"` or `"serif"`).
    pub font_family: String,
    /// Ordered font fallback stack applied to the generated [`Theme`].
    pub font_families: Vec<String>,
    /// Base body font size in points.
    pub font_size: f64,
    /// Axis label font size in points.
    pub label_size: f64,
    /// Subplot title font size in points.
    pub title_size: f64,
    /// Figure suptitle font size in points.
    pub suptitle_size: f64,
    /// Tick label font size in points.
    pub tick_label_size: f64,
    /// Legend text font size in points.
    pub legend_fontsize: f64,
    /// Panel label (`a`, `b`, `c`) font size in points.
    pub abc_size: f64,
    /// Panel label (`a`, `b`, `c`) font weight.
    pub abc_weight: FontWeight,
    /// Default data line width in points.
    pub line_width: f64,
    /// Axis spine linewidth in points.
    pub axes_linewidth: f64,
    /// Major tick length in points.
    pub tick_major_size: f64,
    /// Minor tick length in points.
    pub tick_minor_size: f64,
    /// Major tick stroke width in points.
    pub tick_major_width: f64,
    /// Minor tick stroke width in points.
    pub tick_minor_width: f64,
    /// Default marker size in points.
    pub marker_size: f64,
    /// Target publication rasterization resolution (DPI).
    pub dpi: f64,
}

fn sans_serif_stack() -> Vec<String> {
    vec![
        "Helvetica".to_string(),
        "Arial".to_string(),
        "TeX Gyre Heros".to_string(),
        "DejaVu Sans".to_string(),
        "sans-serif".to_string(),
    ]
}

fn serif_stack() -> Vec<String> {
    vec![
        "Times New Roman".to_string(),
        "Liberation Serif".to_string(),
        "TeX Gyre Termes".to_string(),
        "DejaVu Serif".to_string(),
        "serif".to_string(),
    ]
}

impl JournalPreset {
    /// Return all 8 canonical publication journal preset names.
    pub fn available_names() -> &'static [&'static str] {
        JOURNAL_PRESET_NAMES
    }

    /// Look up a curated journal preset by canonical name or common alias (case-insensitive).
    pub fn from_name(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match key.as_str() {
            "nature" => Some(Self::nature()),
            "science" | "aaas" => Some(Self::science()),
            "pnas" => Some(Self::pnas()),
            "ieee" => Some(Self::ieee()),
            "aps" | "prl" | "pra" | "prb" | "prc" | "prd" | "pre" | "revtex" => Some(Self::aps()),
            "cell" => Some(Self::cell()),
            "lancet" | "the_lancet" => Some(Self::lancet()),
            "nejm" | "new_england_journal_of_medicine" => Some(Self::nejm()),
            _ => None,
        }
    }

    /// Nature Publishing Group preset (1-col `89 mm`, 1.5-col `120 mm`, 2-col `183 mm`).
    pub fn nature() -> Self {
        Self {
            name: "nature".to_string(),
            display_name: "Nature".to_string(),
            col1_mm: 89.0,
            col15_mm: Some(120.0),
            col2_mm: 183.0,
            default_aspect: 1.35,
            font_family: "sans-serif".to_string(),
            font_families: sans_serif_stack(),
            font_size: 7.0,
            label_size: 7.0,
            title_size: 7.5,
            suptitle_size: 8.0,
            tick_label_size: 6.0,
            legend_fontsize: 6.5,
            abc_size: 8.0,
            abc_weight: FontWeight::Bold,
            line_width: 0.75,
            axes_linewidth: 0.5,
            tick_major_size: 2.8,
            tick_minor_size: 1.5,
            tick_major_width: 0.5,
            tick_minor_width: 0.4,
            marker_size: 3.5,
            dpi: 300.0,
        }
    }

    /// Science / AAAS preset (1-col `55 mm`, 1.5-col `120 mm`, 2-col `183 mm`).
    pub fn science() -> Self {
        Self {
            name: "science".to_string(),
            display_name: "Science".to_string(),
            col1_mm: 55.0,
            col15_mm: Some(120.0),
            col2_mm: 183.0,
            default_aspect: 1.35,
            font_family: "sans-serif".to_string(),
            font_families: sans_serif_stack(),
            font_size: 7.0,
            label_size: 7.0,
            title_size: 7.5,
            suptitle_size: 8.0,
            tick_label_size: 6.0,
            legend_fontsize: 6.5,
            abc_size: 8.0,
            abc_weight: FontWeight::Bold,
            line_width: 0.75,
            axes_linewidth: 0.5,
            tick_major_size: 2.8,
            tick_minor_size: 1.5,
            tick_major_width: 0.5,
            tick_minor_width: 0.4,
            marker_size: 3.5,
            dpi: 300.0,
        }
    }

    /// PNAS preset (1-col `87 mm`, 1.5-col `114 mm`, 2-col `178 mm`).
    pub fn pnas() -> Self {
        Self {
            name: "pnas".to_string(),
            display_name: "PNAS".to_string(),
            col1_mm: 87.0,
            col15_mm: Some(114.0),
            col2_mm: 178.0,
            default_aspect: 1.35,
            font_family: "sans-serif".to_string(),
            font_families: sans_serif_stack(),
            font_size: 7.5,
            label_size: 7.5,
            title_size: 8.0,
            suptitle_size: 8.5,
            tick_label_size: 6.5,
            legend_fontsize: 7.0,
            abc_size: 8.5,
            abc_weight: FontWeight::Bold,
            line_width: 0.8,
            axes_linewidth: 0.55,
            tick_major_size: 3.0,
            tick_minor_size: 1.5,
            tick_major_width: 0.55,
            tick_minor_width: 0.45,
            marker_size: 3.6,
            dpi: 300.0,
        }
    }

    /// IEEE Transactions preset (1-col `88.9 mm`, 2-col `181.9 mm`, serif).
    pub fn ieee() -> Self {
        Self {
            name: "ieee".to_string(),
            display_name: "IEEE".to_string(),
            col1_mm: 88.9,
            col15_mm: None,
            col2_mm: 181.9,
            default_aspect: 1.35,
            font_family: "serif".to_string(),
            font_families: serif_stack(),
            font_size: 8.0,
            label_size: 8.0,
            title_size: 8.5,
            suptitle_size: 9.0,
            tick_label_size: 7.0,
            legend_fontsize: 7.0,
            abc_size: 9.0,
            abc_weight: FontWeight::Bold,
            line_width: 0.8,
            axes_linewidth: 0.6,
            tick_major_size: 3.0,
            tick_minor_size: 1.5,
            tick_major_width: 0.6,
            tick_minor_width: 0.45,
            marker_size: 3.8,
            dpi: 300.0,
        }
    }

    /// American Physical Society (PRL / PRA / PRE) preset (1-col `86 mm`, 2-col `178 mm`, serif).
    pub fn aps() -> Self {
        Self {
            name: "aps".to_string(),
            display_name: "APS (PRL/PRA/PRE)".to_string(),
            col1_mm: 86.0,
            col15_mm: None,
            col2_mm: 178.0,
            default_aspect: 1.35,
            font_family: "serif".to_string(),
            font_families: serif_stack(),
            font_size: 8.0,
            label_size: 8.0,
            title_size: 8.5,
            suptitle_size: 9.0,
            tick_label_size: 7.0,
            legend_fontsize: 7.0,
            abc_size: 9.0,
            abc_weight: FontWeight::Bold,
            line_width: 0.8,
            axes_linewidth: 0.6,
            tick_major_size: 3.0,
            tick_minor_size: 1.5,
            tick_major_width: 0.6,
            tick_minor_width: 0.45,
            marker_size: 3.8,
            dpi: 300.0,
        }
    }

    /// Cell Press preset (1-col `85 mm`, 1.5-col `114 mm`, 2-col `174 mm`).
    pub fn cell() -> Self {
        Self {
            name: "cell".to_string(),
            display_name: "Cell".to_string(),
            col1_mm: 85.0,
            col15_mm: Some(114.0),
            col2_mm: 174.0,
            default_aspect: 1.35,
            font_family: "sans-serif".to_string(),
            font_families: sans_serif_stack(),
            font_size: 7.0,
            label_size: 7.0,
            title_size: 7.5,
            suptitle_size: 8.0,
            tick_label_size: 6.0,
            legend_fontsize: 6.5,
            abc_size: 8.0,
            abc_weight: FontWeight::Bold,
            line_width: 0.75,
            axes_linewidth: 0.5,
            tick_major_size: 2.8,
            tick_minor_size: 1.5,
            tick_major_width: 0.5,
            tick_minor_width: 0.4,
            marker_size: 3.5,
            dpi: 300.0,
        }
    }

    /// The Lancet preset (1-col `85 mm`, 2-col `175 mm`).
    pub fn lancet() -> Self {
        Self {
            name: "lancet".to_string(),
            display_name: "The Lancet".to_string(),
            col1_mm: 85.0,
            col15_mm: None,
            col2_mm: 175.0,
            default_aspect: 1.35,
            font_family: "sans-serif".to_string(),
            font_families: sans_serif_stack(),
            font_size: 7.5,
            label_size: 7.5,
            title_size: 8.0,
            suptitle_size: 8.5,
            tick_label_size: 6.5,
            legend_fontsize: 7.0,
            abc_size: 8.5,
            abc_weight: FontWeight::Bold,
            line_width: 0.75,
            axes_linewidth: 0.55,
            tick_major_size: 3.0,
            tick_minor_size: 1.5,
            tick_major_width: 0.55,
            tick_minor_width: 0.45,
            marker_size: 3.6,
            dpi: 300.0,
        }
    }

    /// New England Journal of Medicine preset (1-col `85 mm`, 2-col `175 mm`).
    pub fn nejm() -> Self {
        Self {
            name: "nejm".to_string(),
            display_name: "NEJM".to_string(),
            col1_mm: 85.0,
            col15_mm: None,
            col2_mm: 175.0,
            default_aspect: 1.35,
            font_family: "sans-serif".to_string(),
            font_families: sans_serif_stack(),
            font_size: 7.5,
            label_size: 7.5,
            title_size: 8.0,
            suptitle_size: 8.5,
            tick_label_size: 6.5,
            legend_fontsize: 7.0,
            abc_size: 8.5,
            abc_weight: FontWeight::Bold,
            line_width: 0.75,
            axes_linewidth: 0.55,
            tick_major_size: 3.0,
            tick_minor_size: 1.5,
            tick_major_width: 0.55,
            tick_minor_width: 0.45,
            marker_size: 3.6,
            dpi: 300.0,
        }
    }

    /// Compute the exact figure width in millimeters for a requested column span
    /// (typically `1.0`, `1.5`, or `2.0`).
    pub fn width_mm(&self, columns: f64) -> f64 {
        let cols = if columns.is_finite() && columns > 0.0 {
            columns
        } else {
            1.0
        };
        let col15 = self.col15_mm.unwrap_or(0.5 * (self.col1_mm + self.col2_mm));

        if (cols - 1.0).abs() <= 1e-6 {
            self.col1_mm
        } else if (cols - 1.5).abs() <= 1e-6 {
            col15
        } else if (cols - 2.0).abs() <= 1e-6 {
            self.col2_mm
        } else if cols < 1.0 {
            self.col1_mm * cols
        } else if cols < 1.5 {
            let t = (cols - 1.0) / 0.5;
            self.col1_mm + t * (col15 - self.col1_mm)
        } else if cols < 2.0 {
            let t = (cols - 1.5) / 0.5;
            col15 + t * (self.col2_mm - col15)
        } else {
            // Linear extrapolation beyond 2 columns
            self.col2_mm + (cols - 2.0) * (self.col2_mm - self.col1_mm)
        }
    }

    /// Compute the exact figure width in inches (`width_mm / 25.4`).
    pub fn width_in(&self, columns: f64) -> f64 {
        self.width_mm(columns) / MM_PER_INCH
    }

    /// Compute the figure height in inches from `columns` and an optional width/height `aspect`
    /// (defaults to [`Self::default_aspect`]).
    pub fn height_in(&self, columns: f64, aspect: Option<f64>) -> f64 {
        let a = aspect
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(self.default_aspect);
        self.width_in(columns) / a
    }

    /// Validate `columns`, optional `aspect`, and optional grid `height_ratio / width_ratio`
    /// scaling, returning `(width_mm, width_in, height_in)` only when all resulting physical
    /// dimensions are strictly finite and within `[MIN_FIGURE_DIM_IN, MAX_FIGURE_DIM_IN]`.
    pub fn validate_dimensions(
        &self,
        columns: f64,
        aspect: Option<f64>,
        grid_hw_ratio: f64,
    ) -> Result<(f64, f64, f64), String> {
        if !columns.is_finite() || columns <= 0.0 {
            return Err(format!(
                "journal preset columns must be finite and > 0, got {columns}"
            ));
        }
        if let Some(a) = aspect
            && (!a.is_finite() || a <= 0.0)
        {
            return Err(format!(
                "journal preset aspect must be finite and > 0, got {a}"
            ));
        }

        let width_mm = self.width_mm(columns);
        let width_in = width_mm / MM_PER_INCH;
        if !width_mm.is_finite()
            || !width_in.is_finite()
            || !(MIN_FIGURE_DIM_IN..=MAX_FIGURE_DIM_IN).contains(&width_in)
            || !(width_in * 72.0).is_finite()
        {
            return Err(format!(
                "journal preset `{}` with columns={columns} produces out-of-range width {width_in} in (expected [{MIN_FIGURE_DIM_IN}, {MAX_FIGURE_DIM_IN}] in)",
                self.name
            ));
        }

        let height_in = if let Some(a) = aspect {
            width_in / a
        } else {
            let ratio = if grid_hw_ratio.is_finite() && grid_hw_ratio > 0.0 {
                grid_hw_ratio
            } else {
                1.0
            };
            (width_in * ratio / self.default_aspect).max(0.5)
        };

        if !height_in.is_finite()
            || !(MIN_FIGURE_DIM_IN..=MAX_FIGURE_DIM_IN).contains(&height_in)
            || !(height_in * 72.0).is_finite()
        {
            return Err(format!(
                "journal preset `{}` produces out-of-range height {height_in} in (expected [{MIN_FIGURE_DIM_IN}, {MAX_FIGURE_DIM_IN}] in)",
                self.name
            ));
        }

        Ok((width_mm, width_in, height_in))
    }

    /// Materialize a complete [`Theme`] configured with this journal's typography,
    /// stroke widths, tick dimensions, and clean publication defaults.
    pub fn to_theme(&self) -> Theme {
        let mut t = Theme::publication();
        t.name = format!("journal_{}", self.name);
        t.axes_spines = SpineVisibility {
            left: true,
            bottom: true,
            top: false,
            right: false,
        };
        t.axes_grid = false;
        t.axes_grid_minor = false;
        t.axes_linewidth = self.axes_linewidth;
        t.font_families = self.font_families.clone();
        t.font_size = self.font_size;
        t.title_size = self.title_size;
        t.label_size = self.label_size;
        t.suptitle_size = self.suptitle_size;
        t.abc_size = self.abc_size;
        t.abc_weight = self.abc_weight;
        t.tick_label_size = self.tick_label_size;
        t.tick_major_size = self.tick_major_size;
        t.tick_minor_size = self.tick_minor_size;
        t.tick_major_width = self.tick_major_width;
        t.tick_minor_width = self.tick_minor_width;
        t.tick_direction = TickDirection::Out;
        t.tick_minor_visible = false;
        t.line_width = self.line_width;
        t.marker_size = self.marker_size;
        t.patch_linewidth = self.axes_linewidth;
        t.legend_fontsize = self.legend_fontsize;
        t.legend_frameon = false;
        t.cycle = ColorCycle::colorblind();
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_eight_journals_exact_mm_to_inch_dimensions() {
        type JournalCase<'a> = (&'a str, f64, Option<f64>, f64, &'a str, f64, f64, f64);
        let cases: &[JournalCase<'_>] = &[
            (
                "nature",
                89.0,
                Some(120.0),
                183.0,
                "sans-serif",
                7.0,
                6.0,
                8.0,
            ),
            (
                "science",
                55.0,
                Some(120.0),
                183.0,
                "sans-serif",
                7.0,
                6.0,
                8.0,
            ),
            (
                "pnas",
                87.0,
                Some(114.0),
                178.0,
                "sans-serif",
                7.5,
                6.5,
                8.5,
            ),
            ("ieee", 88.9, None, 181.9, "serif", 8.0, 7.0, 9.0),
            ("aps", 86.0, None, 178.0, "serif", 8.0, 7.0, 9.0),
            (
                "cell",
                85.0,
                Some(114.0),
                174.0,
                "sans-serif",
                7.0,
                6.0,
                8.0,
            ),
            ("lancet", 85.0, None, 175.0, "sans-serif", 7.5, 6.5, 8.5),
            ("nejm", 85.0, None, 175.0, "sans-serif", 7.5, 6.5, 8.5),
        ];

        assert_eq!(JournalPreset::available_names().len(), 8);
        for &(name, c1, c15, c2, fam, lbl_pt, tick_pt, abc_pt) in cases {
            let p = JournalPreset::from_name(name)
                .unwrap_or_else(|| panic!("preset {name} should exist"));
            assert_eq!(p.name, name);
            assert!((p.width_in(1.0) - c1 / 25.4).abs() < 1e-12, "{name} 1-col");
            let expected_c15 = c15.unwrap_or(0.5 * (c1 + c2));
            assert!(
                (p.width_in(1.5) - expected_c15 / 25.4).abs() < 1e-12,
                "{name} 1.5-col"
            );
            assert!((p.width_in(2.0) - c2 / 25.4).abs() < 1e-12, "{name} 2-col");
            assert_eq!(p.font_family, fam, "{name} font_family");
            assert!((p.dpi - 300.0).abs() < 1e-12, "{name} dpi");

            let theme = p.to_theme();
            assert!(
                (theme.label_size - lbl_pt).abs() < 1e-12,
                "{name} label_size"
            );
            assert!(
                (theme.tick_label_size - tick_pt).abs() < 1e-12,
                "{name} tick_label_size"
            );
            assert!((theme.abc_size - abc_pt).abs() < 1e-12, "{name} abc_size");
            assert_eq!(theme.abc_weight, FontWeight::Bold);
            assert!(
                theme
                    .font_families
                    .iter()
                    .any(|f| f.eq_ignore_ascii_case(fam)),
                "{name} theme font_families should contain {fam}"
            );
        }
    }

    #[test]
    fn aliases_case_insensitivity_and_invalid_names() {
        assert_eq!(
            JournalPreset::from_name("NATURE").unwrap(),
            JournalPreset::nature()
        );
        assert_eq!(
            JournalPreset::from_name("PRL").unwrap(),
            JournalPreset::aps()
        );
        assert_eq!(
            JournalPreset::from_name("pra").unwrap(),
            JournalPreset::aps()
        );
        assert_eq!(
            JournalPreset::from_name("pre").unwrap(),
            JournalPreset::aps()
        );
        assert_eq!(
            JournalPreset::from_name("The Lancet").unwrap(),
            JournalPreset::lancet()
        );
        assert!(JournalPreset::from_name("unknown_journal").is_none());
    }

    #[test]
    fn height_and_aspect_computation() {
        let nat = JournalPreset::nature();
        let w2 = nat.width_in(2.0);
        let h_custom = nat.height_in(2.0, Some(2.0));
        assert!((h_custom - w2 / 2.0).abs() < 1e-12);
        let h_default = nat.height_in(1.0, None);
        assert!((h_default - nat.width_in(1.0) / nat.default_aspect).abs() < 1e-12);

        // Overflow / non-finite / out-of-range guards
        assert!(nat.validate_dimensions(1e308, None, 1.0).is_err());
        assert!(nat.validate_dimensions(f64::INFINITY, None, 1.0).is_err());
        assert!(nat.validate_dimensions(f64::NAN, None, 1.0).is_err());
        assert!(nat.validate_dimensions(0.0, None, 1.0).is_err());
        assert!(nat.validate_dimensions(-1.0, None, 1.0).is_err());
        assert!(nat.validate_dimensions(1.0, Some(1e308), 1.0).is_err());
        assert!(nat.validate_dimensions(1.0, Some(1e-308), 1.0).is_err());
        assert!(nat.validate_dimensions(1.0, Some(-2.0), 1.0).is_err());
        assert!(nat.validate_dimensions(1.0, Some(f64::NAN), 1.0).is_err());
        let (wmm, win, hin) = nat.validate_dimensions(2.0, Some(1.6), 1.0).unwrap();
        assert!((wmm - 183.0).abs() < 1e-12);
        assert!((win - 183.0 / 25.4).abs() < 1e-12);
        assert!((hin - win / 1.6).abs() < 1e-12);
    }
}
