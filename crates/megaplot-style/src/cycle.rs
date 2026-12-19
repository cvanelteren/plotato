use crate::color::{Color, StyleError};
use serde::{Deserialize, Serialize};

/// Ordered list of colors for series cycling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorCycle {
    pub name: String,
    pub colors: Vec<Color>,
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
        Self::by_name("nature_minimal").expect("builtin cycle")
    }

    pub fn by_name(name: &str) -> Result<Self, StyleError> {
        let hexes: &[&str] = match name.trim().to_ascii_lowercase().as_str() {
            "nature_minimal" | "ultraplot" => &[
                "#2b5b84", "#c85a32", "#2a7b76", "#d4a03c", "#7e5a82", "#7a8288",
            ],
            "colorblind10" => &[
                "#0173b2", "#de8f05", "#029e73", "#d55e00", "#cc78bc", "#ca9161", "#fbafe4",
                "#949494", "#ece133", "#56b4e9",
            ],
            "default" | "tab10" => &[
                "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
                "#7f7f7f", "#bcbd22", "#17becf",
            ],
            "538" | "fivethirtyeight" => &[
                "#008fd5", "#fc4f30", "#e5ae38", "#6d904f", "#8b8b8b", "#810f7c",
            ],
            "ggplot" => &[
                "#e24a33", "#348abd", "#988ed5", "#777777", "#fbc15e", "#8eba42", "#ffb5b8",
            ],
            "bmh" => &[
                "#348abd", "#a60628", "#7a68a6", "#467821", "#d55e00", "#cc79a7", "#56b4e9",
                "#009e73", "#f0e442", "#0072b2",
            ],
            "set2" => &[
                "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494",
                "#b3b3b3",
            ],
            "dark2" => &[
                "#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d",
                "#666666",
            ],
            "okabe_ito" | "okabe-ito" => &[
                "#000000", "#e69f00", "#56b4e9", "#009e73", "#f0e442", "#0072b2", "#d55e00",
                "#cc79a7",
            ],
            _ => return Err(StyleError::UnknownCycle(name.to_string())),
        };
        let colors = hexes
            .iter()
            .map(|h| Color::from_hex(h).expect("valid builtin hex"))
            .collect();
        Ok(Self::new(name.trim(), colors))
    }

    pub fn builtin_names() -> &'static [&'static str] {
        &[
            "nature_minimal",
            "colorblind10",
            "default",
            "538",
            "ggplot",
            "bmh",
            "Set2",
            "Dark2",
            "okabe_ito",
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_9_builtin_cycles_load_and_wrap() {
        let names = ColorCycle::builtin_names();
        assert_eq!(names.len(), 9);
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
