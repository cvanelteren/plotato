use crate::cycle::ColorCycle;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StyleError {
    #[error("invalid color specification: {0}")]
    InvalidColor(String),
    #[error("unknown colormap: {0}")]
    UnknownColormap(String),
    #[error("unknown color cycle: {0}")]
    UnknownCycle(String),
}

/// RGBA color in sRGB `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const BLACK: Self = Self::rgb(0.0, 0.0, 0.0);
    pub const WHITE: Self = Self::rgb(1.0, 1.0, 1.0);
    pub const TRANSPARENT: Self = Self::rgba(0.0, 0.0, 0.0, 0.0);

    #[inline]
    pub const fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b, a: 1.0 }
    }

    #[inline]
    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub fn from_rgba8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self {
            r: r as f32 / 255.0,
            g: g as f32 / 255.0,
            b: b as f32 / 255.0,
            a: a as f32 / 255.0,
        }
    }

    #[inline]
    pub fn from_srgb_u8(r: u8, g: u8, b: u8) -> Self {
        Self::from_rgba8(r, g, b, 255)
    }

    pub fn from_hex(hex: &str) -> Result<Self, StyleError> {
        let trimmed = hex.trim();
        let s = trimmed.strip_prefix('#').unwrap_or(trimmed);
        if !s.is_ascii() || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(StyleError::InvalidColor(hex.to_string()));
        }
        match s.len() {
            3 => {
                let r = u8::from_str_radix(&s[0..1], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let g = u8::from_str_radix(&s[1..2], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let b = u8::from_str_radix(&s[2..3], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                Ok(Self::from_rgba8(r * 17, g * 17, b * 17, 255))
            }
            6 => {
                let r = u8::from_str_radix(&s[0..2], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let g = u8::from_str_radix(&s[2..4], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let b = u8::from_str_radix(&s[4..6], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                Ok(Self::from_rgba8(r, g, b, 255))
            }
            8 => {
                let r = u8::from_str_radix(&s[0..2], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let g = u8::from_str_radix(&s[2..4], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let b = u8::from_str_radix(&s[4..6], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                let a = u8::from_str_radix(&s[6..8], 16)
                    .map_err(|_| StyleError::InvalidColor(hex.to_string()))?;
                Ok(Self::from_rgba8(r, g, b, a))
            }
            _ => Err(StyleError::InvalidColor(hex.to_string())),
        }
    }

    #[inline]
    pub fn with_alpha(self, a: f32) -> Self {
        Self {
            a: a.clamp(0.0, 1.0),
            ..self
        }
    }

    #[inline]
    pub fn to_rgba8(self) -> [u8; 4] {
        [
            (self.r.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.g.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.b.clamp(0.0, 1.0) * 255.0).round() as u8,
            (self.a.clamp(0.0, 1.0) * 255.0).round() as u8,
        ]
    }

    pub fn to_hex(self) -> String {
        let [r, g, b, a] = self.to_rgba8();
        if a == 255 {
            format!("#{r:02x}{g:02x}{b:02x}")
        } else {
            format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
        }
    }

    pub fn to_svg_rgb(self) -> String {
        let [r, g, b, _] = self.to_rgba8();
        format!("#{r:02x}{g:02x}{b:02x}")
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let t = t.clamp(0.0, 1.0);
        Self {
            r: self.r + (other.r - self.r) * t,
            g: self.g + (other.g - self.g) * t,
            b: self.b + (other.b - self.b) * t,
            a: self.a + (other.a - self.a) * t,
        }
    }

    /// WCAG 2.1 relative luminance in `[0.0, 1.0]` computed from sRGB components.
    #[inline]
    pub fn relative_luminance(self) -> f32 {
        #[inline]
        fn linearize(c: f32) -> f32 {
            let c = c.clamp(0.0, 1.0);
            if c <= 0.04045 {
                c / 12.92
            } else {
                ((c + 0.055) / 1.055).powf(2.4)
            }
        }
        0.2126 * linearize(self.r) + 0.7152 * linearize(self.g) + 0.0722 * linearize(self.b)
    }

    /// Return `Color::BLACK` or `Color::WHITE` depending on which yields higher WCAG contrast.
    #[inline]
    pub fn contrasting_text_color(self) -> Self {
        if self.relative_luminance() > 0.179 {
            Self::BLACK
        } else {
            Self::WHITE
        }
    }
}

#[inline]
fn parse_cycle_index(trimmed: &str) -> Option<usize> {
    let rest = trimmed
        .strip_prefix('C')
        .or_else(|| trimmed.strip_prefix('c'))?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse::<usize>().ok()
}

fn parse_named_or_hex(trimmed: &str, raw_spec: &str) -> Result<Color, StyleError> {
    if trimmed.starts_with('#') {
        return Color::from_hex(trimmed);
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "none" | "transparent" => Ok(Color::TRANSPARENT),
        // Matplotlib single-letter shorthands & primary names
        "k" | "black" => Ok(Color::BLACK),
        "w" | "white" => Ok(Color::WHITE),
        "r" | "red" => Color::from_hex("#d62728"),
        "g" | "green" => Color::from_hex("#2ca02c"),
        "b" | "blue" => Color::from_hex("#1f77b4"),
        "c" | "cyan" => Color::from_hex("#17becf"),
        "m" | "magenta" => Color::from_hex("#e377c2"),
        "y" | "yellow" => Color::from_hex("#bcbd22"),
        "orange" => Color::from_hex("#ff7f0e"),
        "purple" => Color::from_hex("#9467bd"),
        "gray" | "grey" => Color::from_hex("#7f7f7f"),
        // Tableau 10 (`tab:*`)
        "tab:blue" => Color::from_hex("#1f77b4"),
        "tab:orange" => Color::from_hex("#ff7f0e"),
        "tab:green" => Color::from_hex("#2ca02c"),
        "tab:red" => Color::from_hex("#d62728"),
        "tab:purple" => Color::from_hex("#9467bd"),
        "tab:brown" => Color::from_hex("#8c564b"),
        "tab:pink" => Color::from_hex("#e377c2"),
        "tab:gray" | "tab:grey" => Color::from_hex("#7f7f7f"),
        "tab:olive" => Color::from_hex("#bcbd22"),
        "tab:cyan" => Color::from_hex("#17becf"),
        // Common CSS / X11 scientific named colors
        "navy" => Color::from_hex("#000080"),
        "teal" => Color::from_hex("#008080"),
        "coral" => Color::from_hex("#ff7f50"),
        "crimson" => Color::from_hex("#dc143c"),
        "steelblue" => Color::from_hex("#4682b4"),
        "slategray" | "slategrey" => Color::from_hex("#708090"),
        "gold" => Color::from_hex("#ffd700"),
        "indigo" => Color::from_hex("#4b0082"),
        "olive" => Color::from_hex("#808000"),
        "tomato" => Color::from_hex("#ff6347"),
        "royalblue" => Color::from_hex("#4169e1"),
        "forestgreen" => Color::from_hex("#228b22"),
        "darkorange" => Color::from_hex("#ff8c00"),
        "lightgray" | "lightgrey" => Color::from_hex("#d3d3d3"),
        "darkgray" | "darkgrey" => Color::from_hex("#a9a9a9"),
        "dimgray" | "dimgrey" => Color::from_hex("#696969"),
        "silver" => Color::from_hex("#c0c0c0"),
        "whitesmoke" => Color::from_hex("#f5f5f5"),
        "ivory" => Color::from_hex("#fffff0"),
        "beige" => Color::from_hex("#f5f5dc"),
        "wheat" => Color::from_hex("#f5deb3"),
        "tan" => Color::from_hex("#d2b48c"),
        "khaki" => Color::from_hex("#f0e68c"),
        "salmon" => Color::from_hex("#fa8072"),
        "darksalmon" => Color::from_hex("#e9967a"),
        "lightcoral" => Color::from_hex("#f08080"),
        "indianred" => Color::from_hex("#cd5c5c"),
        "firebrick" => Color::from_hex("#b22222"),
        "darkred" => Color::from_hex("#8b0000"),
        "maroon" => Color::from_hex("#800000"),
        "brown" => Color::from_hex("#a52a2a"),
        "sienna" => Color::from_hex("#a0522d"),
        "chocolate" => Color::from_hex("#d2691e"),
        "peru" => Color::from_hex("#cd853f"),
        "sandybrown" => Color::from_hex("#f4a460"),
        "orangered" => Color::from_hex("#ff4500"),
        "pink" => Color::from_hex("#ffc0cb"),
        "hotpink" => Color::from_hex("#ff69b4"),
        "deeppink" => Color::from_hex("#ff1493"),
        "plum" => Color::from_hex("#dda0dd"),
        "violet" => Color::from_hex("#ee82ee"),
        "orchid" => Color::from_hex("#da70d6"),
        "mediumpurple" => Color::from_hex("#9370db"),
        "rebeccapurple" => Color::from_hex("#663399"),
        "darkviolet" => Color::from_hex("#9400d3"),
        "darkmagenta" => Color::from_hex("#8b008b"),
        "fuchsia" => Color::from_hex("#ff00ff"),
        "lavender" => Color::from_hex("#e6e6fa"),
        "midnightblue" => Color::from_hex("#191970"),
        "darkblue" => Color::from_hex("#00008b"),
        "mediumblue" => Color::from_hex("#0000cd"),
        "dodgerblue" => Color::from_hex("#1e90ff"),
        "cornflowerblue" => Color::from_hex("#6495ed"),
        "deepskyblue" => Color::from_hex("#00bfff"),
        "skyblue" => Color::from_hex("#87ceeb"),
        "lightskyblue" => Color::from_hex("#87cefa"),
        "lightblue" => Color::from_hex("#add8e6"),
        "powderblue" => Color::from_hex("#b0e0e6"),
        "cadetblue" => Color::from_hex("#5f9ea0"),
        "lightsteelblue" => Color::from_hex("#b0c4de"),
        "lightslategray" | "lightslategrey" => Color::from_hex("#778899"),
        "darkslategray" | "darkslategrey" => Color::from_hex("#2f4f4f"),
        "aqua" => Color::from_hex("#00ffff"),
        "turquoise" => Color::from_hex("#40e0d0"),
        "mediumturquoise" => Color::from_hex("#48d1cc"),
        "darkturquoise" => Color::from_hex("#00ced1"),
        "darkcyan" => Color::from_hex("#008b8b"),
        "aquamarine" => Color::from_hex("#7fffd4"),
        "mediumaquamarine" => Color::from_hex("#66cdaa"),
        "seagreen" => Color::from_hex("#2e8b57"),
        "mediumseagreen" => Color::from_hex("#3cb371"),
        "springgreen" => Color::from_hex("#00ff7f"),
        "limegreen" => Color::from_hex("#32cd32"),
        "lime" => Color::from_hex("#00ff00"),
        "darkgreen" => Color::from_hex("#006400"),
        "darkolivegreen" => Color::from_hex("#556b2f"),
        "olivedrab" => Color::from_hex("#6b8e23"),
        "yellowgreen" => Color::from_hex("#9acd32"),
        "chartreuse" => Color::from_hex("#7fff00"),
        "lightgreen" => Color::from_hex("#90ee90"),
        "palegreen" => Color::from_hex("#98fb98"),
        "goldenrod" => Color::from_hex("#daa520"),
        "darkgoldenrod" => Color::from_hex("#b8860b"),
        _ => Err(StyleError::InvalidColor(raw_spec.to_string())),
    }
}

/// Parse a hex color, CSS/Matplotlib named color, or `C0`..`C9` cycle shorthand
/// (resolving cycle shorthand against the default `nature_minimal` cycle).
pub fn parse_color(spec: &str) -> Result<Color, StyleError> {
    let trimmed = spec.trim();
    if let Some(idx) = parse_cycle_index(trimmed) {
        return Ok(ColorCycle::nature_minimal().color_at(idx));
    }
    parse_named_or_hex(trimmed, spec)
}

/// Parse a hex color, CSS/Matplotlib named color, or `C0`..`C9` cycle shorthand
/// using the supplied `ColorCycle`.
pub fn parse_color_with_cycle(spec: &str, cycle: &ColorCycle) -> Result<Color, StyleError> {
    let trimmed = spec.trim();
    if let Some(idx) = parse_cycle_index(trimmed) {
        return Ok(cycle.color_at(idx));
    }
    parse_named_or_hex(trimmed, spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_parsing_formats_and_errors() {
        assert_eq!(
            Color::from_hex("#abc").unwrap().to_rgba8(),
            [0xaa, 0xbb, 0xcc, 0xff]
        );
        assert_eq!(
            Color::from_hex(" #1a2b3c ").unwrap().to_rgba8(),
            [0x1a, 0x2b, 0x3c, 0xff]
        );
        assert_eq!(
            Color::from_hex("#1a2b3c80").unwrap().to_rgba8(),
            [0x1a, 0x2b, 0x3c, 0x80]
        );
        assert!(Color::from_hex("#12").is_err());
        assert!(Color::from_hex("#12345").is_err());
        assert!(Color::from_hex("#zzzzzz").is_err());
        assert!(Color::from_hex("#+12").is_err());
        assert!(Color::from_hex("#é0").is_err());
    }

    #[test]
    fn hex_and_svg_roundtrip() {
        let c = Color::from_srgb_u8(43, 91, 132);
        assert_eq!(c.to_hex(), "#2b5b84");
        assert_eq!(c.to_svg_rgb(), "#2b5b84");
        assert_eq!(c.with_alpha(0.5).to_hex(), "#2b5b8480");
        assert_eq!(c.with_alpha(0.5).to_svg_rgb(), "#2b5b84");
    }

    #[test]
    fn shorthand_and_named_colors() {
        assert_eq!(parse_color("k").unwrap(), Color::BLACK);
        assert_eq!(parse_color("W").unwrap(), Color::WHITE);
        assert_eq!(parse_color("none").unwrap(), Color::TRANSPARENT);
        assert_eq!(parse_color("transparent").unwrap(), Color::TRANSPARENT);
        for short in ["r", "g", "b", "c", "m", "y"] {
            assert!(parse_color(short).is_ok(), "shorthand {short} failed");
        }
        let scientific = [
            "navy",
            "teal",
            "coral",
            "crimson",
            "steelblue",
            "slategray",
            "slategrey",
            "gold",
            "indigo",
            "olive",
            "tomato",
            "royalblue",
            "forestgreen",
            "darkorange",
            "lightgray",
            "darkgray",
            "tab:blue",
            "tab:orange",
            "tab:green",
            "tab:red",
            "tab:purple",
            "tab:brown",
            "tab:pink",
            "tab:gray",
            "tab:olive",
            "tab:cyan",
            "rebeccapurple",
            "dodgerblue",
            "aquamarine",
            "firebrick",
            "midnightblue",
            "orangered",
            "seagreen",
            "turquoise",
            "plum",
            "orchid",
            "goldenrod",
            "sienna",
            "chocolate",
            "khaki",
            "salmon",
            "lavender",
            "cadetblue",
            "limegreen",
        ];
        for name in scientific {
            assert!(
                parse_color(&name.to_ascii_uppercase()).is_ok(),
                "named color {name} failed"
            );
        }
        assert!(parse_color("not_a_real_color").is_err());
    }

    #[test]
    fn cycle_indexing_parsing() {
        let default_cycle = ColorCycle::nature_minimal();
        assert_eq!(parse_color("C0").unwrap(), default_cycle.color_at(0));
        assert_eq!(parse_color("c3").unwrap(), default_cycle.color_at(3));
        assert_eq!(parse_color("C7").unwrap(), default_cycle.color_at(7));

        let custom = ColorCycle::by_name("okabe_ito").unwrap();
        assert_eq!(
            parse_color_with_cycle("C0", &custom).unwrap(),
            custom.color_at(0)
        );
        assert_eq!(
            parse_color_with_cycle("C2", &custom).unwrap(),
            custom.color_at(2)
        );
        assert_eq!(
            parse_color_with_cycle("C9", &custom).unwrap(),
            custom.color_at(9)
        );
        assert!(parse_color_with_cycle("C-1", &custom).is_err());
        assert!(parse_color_with_cycle("Cx", &custom).is_err());
    }

    #[test]
    fn luminance_and_contrast() {
        assert!((Color::BLACK.relative_luminance() - 0.0).abs() < 1e-6);
        assert!((Color::WHITE.relative_luminance() - 1.0).abs() < 1e-6);
        assert_eq!(Color::BLACK.contrasting_text_color(), Color::WHITE);
        assert_eq!(Color::WHITE.contrasting_text_color(), Color::BLACK);
        assert_eq!(
            parse_color("navy").unwrap().contrasting_text_color(),
            Color::WHITE
        );
        assert_eq!(
            parse_color("gold").unwrap().contrasting_text_color(),
            Color::BLACK
        );
    }

    #[test]
    fn lerp_clamps_t() {
        let a = Color::BLACK;
        let b = Color::WHITE;
        assert_eq!(a.lerp(b, -1.0), Color::BLACK);
        assert_eq!(a.lerp(b, 2.0), Color::WHITE);
        let mid = a.lerp(b, 0.5);
        assert!((mid.r - 0.5).abs() < 1e-6);
    }
}
