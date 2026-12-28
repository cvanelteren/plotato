use crate::catalog;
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
    #[error("unknown CVD type: {0}")]
    UnknownCvdType(String),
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

    #[inline]
    pub fn svg_rgb_bytes(self) -> [u8; 7] {
        let [r, g, b, _] = self.to_rgba8();
        crate::fmt_fast::rgb_hex_bytes(r, g, b)
    }

    #[inline]
    pub fn write_svg_rgb(self, out: &mut String) {
        crate::fmt_fast::push_svg_rgb(out, self);
    }

    pub fn to_svg_rgb(self) -> String {
        let bytes = self.svg_rgb_bytes();
        String::from_utf8_lossy(&bytes).into_owned()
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
    let mut lower = trimmed.to_ascii_lowercase();
    match lower.as_str() {
        "none" | "transparent" => return Ok(Color::TRANSPARENT),
        // Matplotlib single-letter base color shorthands (must precede grey->gray normalization)
        "k" => return Ok(Color::BLACK),
        "w" => return Ok(Color::WHITE),
        "r" => return Ok(Color::from_srgb_u8(255, 0, 0)),
        "g" => return Ok(Color::from_srgb_u8(0, 128, 0)),
        "b" => return Ok(Color::from_srgb_u8(0, 0, 255)),
        "c" => return Ok(Color::from_srgb_u8(0, 191, 191)),
        "m" => return Ok(Color::from_srgb_u8(191, 0, 191)),
        "y" => return Ok(Color::from_srgb_u8(191, 191, 0)),
        _ => {}
    }

    // UltraPlot British -> American and spelling normalization
    if lower.contains("grey") {
        lower = lower.replace("grey", "gray");
    }
    if lower.contains("ochre") {
        lower = lower.replace("ochre", "ocher");
    }
    if lower.contains("kelley") {
        lower = lower.replace("kelley", "kelly");
    }

    if let Some([r, g, b]) = catalog::lookup_named_color(&lower) {
        return Ok(Color::from_srgb_u8(r, g, b));
    }
    if let Some(stripped) = lower.strip_prefix("xkcd:")
        && let Some([r, g, b]) = catalog::lookup_named_color(stripped)
    {
        return Ok(Color::from_srgb_u8(r, g, b));
    }

    Err(StyleError::InvalidColor(raw_spec.to_string()))
}

/// Parse a hex color, CSS/Matplotlib named color, or `C0`..`C9` cycle shorthand
/// (resolving cycle shorthand against the default `colorblind` cycle matching `Theme::default()`).
pub fn parse_color(spec: &str) -> Result<Color, StyleError> {
    let trimmed = spec.trim();
    if let Some(idx) = parse_cycle_index(trimmed) {
        return Ok(ColorCycle::default().color_at(idx));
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
    fn open_color_css4_xkcd_and_grey_normalization() {
        // Open Color (all 13 families x 10 shades = 130)
        let families = [
            "gray", "red", "pink", "grape", "violet", "indigo", "blue", "cyan", "teal", "green",
            "lime", "yellow", "orange",
        ];
        for fam in families {
            for shade in 0..10 {
                let name = format!("{fam}{shade}");
                assert!(parse_color(&name).is_ok(), "Open Color {name} failed");
            }
        }
        assert_eq!(parse_color("gray5").unwrap().to_hex(), "#adb5bd");
        assert_eq!(parse_color("grey5").unwrap(), parse_color("gray5").unwrap());

        // CSS4 extras
        for css4 in [
            "papayawhip",
            "mintcream",
            "aliceblue",
            "blanchedalmond",
            "rebeccapurple",
            "mistyrose",
        ] {
            assert!(parse_color(css4).is_ok(), "CSS4 {css4} failed");
        }

        // UltraPlot filtered XKCD + xkcd: prefix + grey/gray normalization
        assert_eq!(parse_color("charcoal").unwrap().to_hex(), "#343837");
        assert_eq!(
            parse_color("xkcd:charcoal").unwrap(),
            parse_color("charcoal").unwrap()
        );
        assert!(parse_color("xkcd:acid green").is_ok());
        assert!(parse_color("blurple").is_ok());
        assert_eq!(
            parse_color("slate grey").unwrap(),
            parse_color("slate gray").unwrap()
        );
        assert_eq!(
            parse_color("tab:grey").unwrap(),
            parse_color("tab:gray").unwrap()
        );
        assert_eq!(
            parse_color("lightslategrey").unwrap(),
            parse_color("lightslategray").unwrap()
        );
        assert_eq!(
            parse_color("xkcd:dark grey").unwrap(),
            parse_color("xkcd:dark gray").unwrap()
        );
    }

    #[test]
    fn cycle_indexing_parsing() {
        let default_cycle = ColorCycle::default();
        assert_eq!(default_cycle, crate::Theme::default().cycle);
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
