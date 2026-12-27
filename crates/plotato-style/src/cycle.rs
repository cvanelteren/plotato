use crate::catalog;
use crate::color::{Color, StyleError};
use serde::{Deserialize, Serialize};

/// Ordered list of colors for series cycling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorCycle {
    pub name: String,
    pub colors: Vec<Color>,
}

impl Default for ColorCycle {
    fn default() -> Self {
        Self::colorblind()
    }
}

impl ColorCycle {
    pub fn new(name: impl Into<String>, colors: Vec<Color>) -> Self {
        Self {
            name: name.into(),
            colors,
        }
    }

    pub fn color_at(&self, index: usize) -> Color {
        if self.colors.is_empty() {
            return Color::BLACK;
        }
        self.colors[index % self.colors.len()]
    }

    pub fn len(&self) -> usize {
        self.colors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.colors.is_empty()
    }

    pub fn nature_minimal() -> Self {
        Self::by_name("nature_minimal")
            .unwrap_or_else(|_| Self::new("nature_minimal", vec![Color::BLACK]))
    }

    pub fn colorblind() -> Self {
        Self::by_name("colorblind").unwrap_or_else(|_| Self::new("colorblind", vec![Color::BLACK]))
    }

    pub fn by_name(name: &str) -> Result<Self, StyleError> {
        let trimmed = name.trim();
        let lower = trimmed.to_ascii_lowercase();
        let lookup = match lower.as_str() {
            "ultraplot" => "colorblind",
            "minimal" => "nature_minimal",
            "fivethirtyeight" => "538",
            "okabe-ito" => "okabe_ito",
            other => other,
        };
        let entries = if let Some(entries) = catalog::lookup_cycle(lookup) {
            entries
        } else if let Some(pal) = crate::palettes::lookup_palette(lookup) {
            pal.colors
        } else {
            return Err(StyleError::UnknownCycle(name.to_string()));
        };
        let colors = entries
            .iter()
            .map(|&[r, g, b]| Color::from_srgb_u8(r, g, b))
            .collect();
        Ok(Self::new(trimmed, colors))
    }

    pub fn builtin_names() -> &'static [&'static str] {
        catalog::CYCLE_NAMES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtin_cycles_load_and_wrap() {
        let names = ColorCycle::builtin_names();
        assert!(
            names.len() >= 25,
            "expected >= 25 cycles, got {}",
            names.len()
        );
        for name in names {
            let cycle = ColorCycle::by_name(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(!cycle.is_empty());
            let n = cycle.len();
            assert_eq!(cycle.color_at(0), cycle.color_at(n));
            assert_eq!(cycle.color_at(1), cycle.color_at(n + 1));
            assert_eq!(
                cycle.colors,
                ColorCycle::by_name(&name.to_ascii_lowercase())
                    .unwrap()
                    .colors
            );
        }
        let cb = ColorCycle::colorblind();
        assert_eq!(cb.len(), 6);
        assert_eq!(cb.color_at(0).to_hex(), "#0072b2");
        assert_eq!(cb.color_at(1).to_hex(), "#d55e00");
        assert_eq!(cb.color_at(5).to_hex(), "#56b4e9");

        // Verify aliases and all UltraPlot shipped cycles
        assert_eq!(ColorCycle::by_name("ultraplot").unwrap().colors, cb.colors);
        assert_eq!(
            ColorCycle::by_name("minimal").unwrap().colors,
            ColorCycle::nature_minimal().colors
        );
        assert_eq!(
            ColorCycle::by_name("fivethirtyeight").unwrap().colors,
            ColorCycle::by_name("538").unwrap().colors
        );
        assert_eq!(
            ColorCycle::by_name("okabe-ito").unwrap().colors,
            ColorCycle::by_name("okabe_ito").unwrap().colors
        );
        assert_eq!(ColorCycle::by_name("FlatUI").unwrap().len(), 6);
        assert_eq!(ColorCycle::by_name("Qual1").unwrap().len(), 6);
        assert_eq!(ColorCycle::by_name("Qual2").unwrap().len(), 12);
        assert_eq!(ColorCycle::by_name("tab20").unwrap().len(), 20);
        assert_eq!(ColorCycle::by_name("tab20b").unwrap().len(), 20);
        assert_eq!(ColorCycle::by_name("tab20c").unwrap().len(), 20);
    }

    #[test]
    fn nature_minimal_exact_hexes() {
        let c = ColorCycle::nature_minimal();
        assert_eq!(c.len(), 6);
        assert_eq!(c.color_at(0).to_hex(), "#2b5b84");
        assert_eq!(c.color_at(5).to_hex(), "#7a8288");
        assert_eq!(c.color_at(6).to_hex(), "#2b5b84");
    }

    #[test]
    fn empty_cycle_and_unknown_cycle() {
        let empty = ColorCycle::new("empty", vec![]);
        assert!(empty.is_empty());
        assert_eq!(empty.color_at(0), Color::BLACK);
        assert!(matches!(
            ColorCycle::by_name("unknown_cycle"),
            Err(StyleError::UnknownCycle(_))
        ));
    }
}
