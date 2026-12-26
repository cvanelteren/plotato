//! Curated Sanzo Wada (*A Dictionary of Color Combinations*) and perceptually
//! balanced editorial palettes for Plotato.
//!
//! Every palette is discoverable through:
//! - Rust: [`all_palettes`], [`lookup_palette`], [`Colormap::by_name`], and [`ColorCycle::by_name`]
//! - Python: `plotato.palettes`, `cmap="wada_..."`, `cycle="wada_..."`, `cmap="editorial_..."`,
//!   and `cycle="editorial_..."`
//!
//! Contrast ratios (WCAG 2.1) and color-vision-deficiency (CVD) safety metrics are computed
//! directly from [`crate::cvd`] (Machado et al. 2009 + CIE D65 CIEDE2000).

use crate::color::Color;
use crate::colormap::Colormap;
use crate::cvd::{
    CvdType, check_palette_cvd, ciede2000, rgb_to_lab, simulate_cvd_rgb, wcag_contrast_ratio,
};
use crate::cycle::ColorCycle;
use serde::{Deserialize, Serialize};

/// Semantic palette category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PaletteKind {
    /// Categorical / qualitative palette for discrete series and groups.
    Discrete,
    /// Monotonic sequential ramp for ordered scalar fields.
    Sequential,
    /// Symmetric diverging ramp around a neutral midpoint.
    Diverging,
}

impl PaletteKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Discrete => "discrete",
            Self::Sequential => "sequential",
            Self::Diverging => "diverging",
        }
    }
}

/// Static definition of a curated palette in the native Plotato registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaletteDef {
    pub name: &'static str,
    pub display_name: &'static str,
    pub collection: &'static str,
    pub kind: PaletteKind,
    pub source: &'static str,
    pub description: &'static str,
    pub colors: &'static [[u8; 3]],
}

/// Evaluated perceptual and accessibility metadata for a palette.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PaletteMetrics {
    /// Whether the palette avoids color-vision-deficiency collapse across protanopia,
    /// deuteranopia, and tritanopia under Machado (2009) + CIEDE2000 evaluation.
    pub colorblind_safe: bool,
    /// Minimum pairwise CIEDE2000 distance in normal vision (for discrete palettes) or
    /// minimum adjacent-stop / endpoint perceptual contrast (for continuous ramps).
    pub min_delta_e_normal: f64,
    /// Minimum pairwise CIEDE2000 distance under full protanopia.
    pub min_delta_e_protanopia: f64,
    /// Minimum pairwise CIEDE2000 distance under full deuteranopia.
    pub min_delta_e_deuteranopia: f64,
    /// Minimum pairwise CIEDE2000 distance under full tritanopia.
    pub min_delta_e_tritanopia: f64,
    /// Minimum WCAG 2.1 contrast ratio of palette colors against pure white (`#ffffff`).
    pub min_contrast_white: f64,
    /// Maximum WCAG 2.1 contrast ratio of palette colors against pure white (`#ffffff`).
    pub max_contrast_white: f64,
    /// Minimum WCAG 2.1 contrast ratio of palette colors against dark canvas (`#181a1f`).
    pub min_contrast_dark: f64,
    /// Maximum WCAG 2.1 contrast ratio of palette colors against dark canvas (`#181a1f`).
    pub max_contrast_dark: f64,
}

const WHITE_BG: [u8; 3] = [255, 255, 255];
const DARK_BG: [u8; 3] = [24, 26, 31];

const DISCRETE_CVD_MIN_DE: f64 = 10.0;
const CONTINUOUS_CVD_MIN_ENDPOINT_DE: f64 = 18.0;

fn min_pair_delta_e(colors: &[[u8; 3]], cvd: Option<CvdType>) -> f64 {
    if colors.len() < 2 {
        return 0.0;
    }
    let labs: Vec<[f64; 3]> = colors
        .iter()
        .map(|&rgb| {
            let eff = match cvd {
                Some(kind) => simulate_cvd_rgb(rgb, kind, 1.0),
                None => rgb,
            };
            rgb_to_lab(eff)
        })
        .collect();
    let mut best = f64::INFINITY;
    for i in 0..labs.len() {
        for j in (i + 1)..labs.len() {
            let de = ciede2000(labs[i], labs[j]);
            if de < best {
                best = de;
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

fn continuous_ramp_delta_e(colors: &[[u8; 3]], kind: PaletteKind, cvd: Option<CvdType>) -> f64 {
    if colors.len() < 2 {
        return 0.0;
    }
    let sim = |rgb: [u8; 3]| -> [f64; 3] {
        let eff = match cvd {
            Some(c) => simulate_cvd_rgb(rgb, c, 1.0),
            None => rgb,
        };
        rgb_to_lab(eff)
    };
    let first = sim(colors[0]);
    let last = sim(colors[colors.len() - 1]);
    match kind {
        PaletteKind::Sequential => ciede2000(first, last),
        PaletteKind::Diverging => {
            let mid = sim(colors[colors.len() / 2]);
            let d_lo = ciede2000(first, mid);
            let d_hi = ciede2000(mid, last);
            let d_ends = ciede2000(first, last);
            d_lo.min(d_hi).min(d_ends)
        }
        PaletteKind::Discrete => min_pair_delta_e(colors, cvd),
    }
}

impl PaletteDef {
    /// Return palette colors as `#rrggbb` hex strings.
    pub fn hex_colors(&self) -> Vec<String> {
        self.colors
            .iter()
            .map(|&[r, g, b]| Color::from_srgb_u8(r, g, b).to_hex())
            .collect()
    }

    /// Build a [`ColorCycle`] from this palette.
    pub fn to_cycle(&self) -> ColorCycle {
        let cols = self
            .colors
            .iter()
            .map(|&[r, g, b]| Color::from_srgb_u8(r, g, b))
            .collect();
        ColorCycle::new(self.name, cols)
    }

    /// Build a 256-entry [`Colormap`] from this palette's color stops.
    pub fn to_colormap(&self) -> Colormap {
        let stops: Vec<Color> = self
            .colors
            .iter()
            .map(|&[r, g, b]| Color::from_srgb_u8(r, g, b))
            .collect();
        Colormap::from_stops(self.name, &stops)
    }

    /// Compute WCAG 2.1 contrast and Machado (2009) + CIEDE2000 CVD safety metrics.
    pub fn metrics(&self) -> PaletteMetrics {
        let mut min_cw = f64::INFINITY;
        let mut max_cw = 0.0_f64;
        let mut min_cd = f64::INFINITY;
        let mut max_cd = 0.0_f64;
        for &rgb in self.colors {
            let cw = wcag_contrast_ratio(rgb, WHITE_BG);
            let cd = wcag_contrast_ratio(rgb, DARK_BG);
            min_cw = min_cw.min(cw);
            max_cw = max_cw.max(cw);
            min_cd = min_cd.min(cd);
            max_cd = max_cd.max(cd);
        }
        if !min_cw.is_finite() {
            min_cw = 1.0;
        }
        if !min_cd.is_finite() {
            min_cd = 1.0;
        }

        let (min_de_n, min_de_p, min_de_d, min_de_t, colorblind_safe) = match self.kind {
            PaletteKind::Discrete => {
                let dn = min_pair_delta_e(self.colors, None);
                let dp = min_pair_delta_e(self.colors, Some(CvdType::Protanopia));
                let dd = min_pair_delta_e(self.colors, Some(CvdType::Deuteranopia));
                let dt = min_pair_delta_e(self.colors, Some(CvdType::Tritanopia));
                let safe = CvdType::dichromatic().iter().all(|&cvd| {
                    check_palette_cvd(self.colors, cvd, 1.0, DISCRETE_CVD_MIN_DE).is_empty()
                }) && dp >= DISCRETE_CVD_MIN_DE
                    && dd >= DISCRETE_CVD_MIN_DE
                    && dt >= DISCRETE_CVD_MIN_DE;
                (dn, dp, dd, dt, safe)
            }
            PaletteKind::Sequential | PaletteKind::Diverging => {
                let dn = continuous_ramp_delta_e(self.colors, self.kind, None);
                let dp = continuous_ramp_delta_e(self.colors, self.kind, Some(CvdType::Protanopia));
                let dd =
                    continuous_ramp_delta_e(self.colors, self.kind, Some(CvdType::Deuteranopia));
                let dt = continuous_ramp_delta_e(self.colors, self.kind, Some(CvdType::Tritanopia));
                let safe = dp >= CONTINUOUS_CVD_MIN_ENDPOINT_DE
                    && dd >= CONTINUOUS_CVD_MIN_ENDPOINT_DE
                    && dt >= CONTINUOUS_CVD_MIN_ENDPOINT_DE;
                (dn, dp, dd, dt, safe)
            }
        };

        PaletteMetrics {
            colorblind_safe,
            min_delta_e_normal: min_de_n,
            min_delta_e_protanopia: min_de_p,
            min_delta_e_deuteranopia: min_de_d,
            min_delta_e_tritanopia: min_de_t,
            min_contrast_white: min_cw,
            max_contrast_white: max_cw,
            min_contrast_dark: min_cd,
            max_contrast_dark: max_cd,
        }
    }
}

const SANZO_WADA_SOURCE: &str = "Sanzo Wada, A Dictionary of Color Combinations";
const EDITORIAL_SOURCE: &str = "Plotato Editorial Perceptual Palettes";

/// Curated Sanzo Wada and perceptually balanced editorial palette registry.
pub const CURATED_PALETTES: &[PaletteDef] = &[
    // --- Sanzo Wada Discrete Combinations ---
    PaletteDef {
        name: "wada_kyoto",
        display_name: "Sanzo Wada Kyoto",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Deep indigo, vermilion, golden ochre, and soft celadon balanced for crisp categorical contrast.",
        colors: &[
            [30, 56, 108],   // #1e386c Deep Indigo
            [217, 66, 46],   // #d9422e Vermilion
            [222, 174, 58],  // #deae3a Ochre Gold
            [110, 158, 134], // #6e9e86 Celadon
        ],
    },
    PaletteDef {
        name: "wada_persimmon",
        display_name: "Sanzo Wada Persimmon",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Warm persimmon and Prussian blue paired with pale cream-sand and deep ink slate.",
        colors: &[
            [28, 66, 110],   // #1c426e Prussian Blue
            [216, 92, 46],   // #d85c2e Persimmon
            [230, 198, 126], // #e6c67e Warm Sand
            [68, 56, 54],    // #443836 Ink Umber
        ],
    },
    PaletteDef {
        name: "wada_moss",
        display_name: "Sanzo Wada Moss",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Forest moss, warm ochre, burnt rust, slate navy, and limestone grey.",
        colors: &[
            [42, 74, 104],   // #2a4a68 Slate Navy
            [218, 166, 58],  // #daa63a Mustard Ochre
            [180, 68, 54],   // #b44436 Burnt Rust
            [88, 132, 82],   // #588452 Moss Green
            [168, 162, 150], // #a8a296 Limestone
        ],
    },
    PaletteDef {
        name: "wada_carmine",
        display_name: "Sanzo Wada Carmine",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Editorial carmine red, deep sea teal, honey yellow, and dark charcoal.",
        colors: &[
            [168, 42, 62],  // #a82a3e Carmine
            [36, 114, 132], // #247284 Sea Teal
            [228, 178, 64], // #e4b240 Honey Ochre
            [44, 48, 56],   // #2c3038 Charcoal Ink
        ],
    },
    PaletteDef {
        name: "wada_indigo",
        display_name: "Sanzo Wada Indigo",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Traditional aizome indigo with coral vermilion, pale gold, and sage mist.",
        colors: &[
            [26, 50, 92],   // #1a325c Aizome Indigo
            [220, 104, 78], // #dc684e Coral
            [232, 196, 98], // #e8c462 Pale Gold
            [92, 146, 128], // #5c9280 Sage Mist
        ],
    },
    PaletteDef {
        name: "wada_matcha",
        display_name: "Sanzo Wada Matcha",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Matcha tea green, cobalt blue, terracotta red, amber yellow, and deep plum.",
        colors: &[
            [36, 84, 134],  // #245486 Cobalt
            [198, 86, 56],  // #c65638 Terracotta
            [102, 142, 78], // #668e4e Matcha
            [226, 176, 66], // #e2b042 Amber
            [92, 54, 90],   // #5c365a Aubergine
        ],
    },
    PaletteDef {
        name: "wada_sakura",
        display_name: "Sanzo Wada Sakura",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Deep mulberry plum, sakura rose, sea pine, and warm wheat gold.",
        colors: &[
            [74, 38, 68],    // #4a2644 Mulberry
            [212, 126, 138], // #d47e8a Sakura Rose
            [46, 108, 96],   // #2e6c60 Sea Pine
            [224, 174, 78],  // #e0ae4e Wheat Gold
        ],
    },
    PaletteDef {
        name: "wada_ocean",
        display_name: "Sanzo Wada Ocean",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Deep ocean blue, turquoise surf, warm coral, and sunlit sand gold.",
        colors: &[
            [24, 54, 90],    // #18365a Deep Ocean
            [56, 146, 148],  // #389294 Turquoise
            [218, 96, 62],   // #da603e Warm Coral
            [232, 194, 104], // #e8c268 Sand Gold
        ],
    },
    PaletteDef {
        name: "wada_autumn",
        display_name: "Sanzo Wada Autumn",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Kyoto autumn maple, gingko gold, cedar pine, twilight indigo, and silver mist.",
        colors: &[
            [34, 66, 110],   // #22426e Twilight Indigo
            [190, 56, 42],   // #be382a Maple Red
            [224, 176, 56],  // #e0b038 Gingko Gold
            [48, 104, 86],   // #306856 Cedar Pine
            [156, 162, 170], // #9ca2aa Silver Mist
        ],
    },
    PaletteDef {
        name: "wada_porcelain",
        display_name: "Sanzo Wada Porcelain",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Porcelain cobalt, celadon glaze, cinnabar accent, and warm honey.",
        colors: &[
            [28, 68, 122],   // #1c447a Porcelain Cobalt
            [204, 72, 54],   // #cc4836 Cinnabar
            [106, 156, 140], // #6a9c8c Celadon Glaze
            [228, 182, 82],  // #e4b652 Honey
        ],
    },
    PaletteDef {
        name: "wada_mineral",
        display_name: "Sanzo Wada Mineral",
        collection: "sanzo_wada",
        kind: PaletteKind::Discrete,
        source: SANZO_WADA_SOURCE,
        description: "Mineral pigments: azurite blue, malachite green, cinnabar red, orpiment gold, and graphite.",
        colors: &[
            [32, 76, 124],  // #204c7c Azurite
            [206, 74, 56],  // #ce4a38 Cinnabar
            [46, 130, 102], // #2e8266 Malachite
            [228, 178, 62], // #e4b23e Orpiment
            [86, 92, 102],  // #565c66 Graphite
        ],
    },
    // --- Sanzo Wada Continuous Sequential & Diverging Ramps ---
    PaletteDef {
        name: "wada_sunset",
        display_name: "Sanzo Wada Sunset",
        collection: "sanzo_wada",
        kind: PaletteKind::Sequential,
        source: SANZO_WADA_SOURCE,
        description: "Perceptually ordered sequential ramp from midnight indigo through plum and terracotta to warm ivory.",
        colors: &[
            [26, 36, 68],    // #1a2444 Midnight Indigo
            [92, 50, 88],    // #5c3258 Deep Plum
            [178, 72, 62],   // #b2483e Terracotta
            [226, 136, 76],  // #e2884c Persimmon Glow
            [246, 222, 174], // #f6deae Warm Ivory
        ],
    },
    PaletteDef {
        name: "wada_fjord",
        display_name: "Sanzo Wada Fjord",
        collection: "sanzo_wada",
        kind: PaletteKind::Sequential,
        source: SANZO_WADA_SOURCE,
        description: "Monotonic cool sequential ramp from deep pine slate through sea teal and celadon to pale mist.",
        colors: &[
            [18, 42, 54],    // #122a36 Deep Pine
            [34, 86, 98],    // #225662 Sea Teal
            [74, 140, 134],  // #4a8c86 Celadon Teal
            [144, 188, 172], // #90bcac Soft Sage
            [224, 236, 224], // #e0ece0 Pale Mist
        ],
    },
    PaletteDef {
        name: "wada_terra",
        display_name: "Sanzo Wada Terra",
        collection: "sanzo_wada",
        kind: PaletteKind::Diverging,
        source: SANZO_WADA_SOURCE,
        description: "Colorblind-safe diverging ramp from deep indigo through warm paper cream to burnt sienna.",
        colors: &[
            [24, 52, 92],    // #18345c Deep Indigo
            [86, 128, 166],  // #5680a6 Slate Blue
            [244, 239, 230], // #f4efe6 Warm Paper
            [210, 114, 72],  // #d27248 Terracotta
            [138, 42, 34],   // #8a2a22 Burnt Sienna
        ],
    },
    PaletteDef {
        name: "wada_bamboo",
        display_name: "Sanzo Wada Bamboo",
        collection: "sanzo_wada",
        kind: PaletteKind::Diverging,
        source: SANZO_WADA_SOURCE,
        description: "Editorial diverging ramp from mulberry plum through warm rice paper to deep bamboo moss.",
        colors: &[
            [88, 42, 82],    // #582a52 Mulberry Plum
            [156, 114, 148], // #9c7294 Soft Mauve
            [245, 242, 234], // #f5f2ea Rice Paper
            [110, 154, 118], // #6e9a76 Bamboo Sage
            [34, 82, 54],    // #225236 Deep Bamboo
        ],
    },
    // --- Perceptually Balanced Editorial Palettes ---
    PaletteDef {
        name: "editorial_classic",
        display_name: "Editorial Classic",
        collection: "editorial",
        kind: PaletteKind::Discrete,
        source: EDITORIAL_SOURCE,
        description: "Six-color print-ready scientific editorial cycle tuned for crisp lightness separation and CVD safety.",
        colors: &[
            [22, 74, 134],   // #164a86 Editorial Navy
            [214, 84, 34],   // #d65422 Vermilion Orange
            [92, 178, 224],  // #5cb2e0 Cerulean Sky
            [238, 206, 62],  // #eece3e Warm Ochre
            [204, 120, 166], // #cc78a6 Editorial Rose
            [36, 40, 48],    // #242830 Charcoal Ink
        ],
    },
    PaletteDef {
        name: "editorial_muted",
        display_name: "Editorial Muted",
        collection: "editorial",
        kind: PaletteKind::Discrete,
        source: EDITORIAL_SOURCE,
        description: "Low-glare matte editorial palette designed for dense multi-panel figures and shaded regions.",
        colors: &[
            [36, 78, 126],   // #244e7e Steel Navy
            [204, 96, 56],   // #cc6038 Muted Terracotta
            [128, 186, 206], // #80bace Mist Cerulean
            [232, 200, 92],  // #e8c85c Warm Sand
            [62, 48, 66],    // #3e3042 Deep Mulberry
        ],
    },
    PaletteDef {
        name: "editorial_vivid",
        display_name: "Editorial Vivid",
        collection: "editorial",
        kind: PaletteKind::Discrete,
        source: EDITORIAL_SOURCE,
        description: "High-contrast presentation palette retaining strong luminance and chromatic separation under CVD.",
        colors: &[
            [10, 88, 168],   // #0a58a8 Cobalt
            [224, 72, 28],   // #e0481c Signal Vermilion
            [88, 188, 238],  // #58bcee Bright Sky
            [244, 214, 48],  // #f4d630 Marigold
            [214, 118, 174], // #d676ae Vivid Orchid
            [30, 34, 42],    // #1e222a Ink Charcoal
        ],
    },
    PaletteDef {
        name: "editorial_earth",
        display_name: "Editorial Earth",
        collection: "editorial",
        kind: PaletteKind::Sequential,
        source: EDITORIAL_SOURCE,
        description: "Monotonic warm earth sequential ramp from deep espresso to pale parchment.",
        colors: &[
            [36, 24, 22],    // #241816 Deep Espresso
            [102, 54, 42],   // #66362a Umber
            [174, 98, 58],   // #ae623a Sienna
            [222, 162, 102], // #dea266 Warm Ochre
            [248, 234, 206], // #f8eace Parchment
        ],
    },
    PaletteDef {
        name: "editorial_slate",
        display_name: "Editorial Slate",
        collection: "editorial",
        kind: PaletteKind::Sequential,
        source: EDITORIAL_SOURCE,
        description: "Monotonic cool slate-blue sequential ramp from midnight ink to crisp ice.",
        colors: &[
            [18, 30, 48],    // #121e30 Midnight Ink
            [42, 74, 112],   // #2a4a70 Deep Slate
            [82, 128, 168],  // #5280a8 Steel Blue
            [154, 190, 214], // #9abed6 Mist Blue
            [232, 242, 248], // #e8f2f8 Crisp Ice
        ],
    },
    PaletteDef {
        name: "editorial_diverging",
        display_name: "Editorial Diverging",
        collection: "editorial",
        kind: PaletteKind::Diverging,
        source: EDITORIAL_SOURCE,
        description: "Perceptually balanced Prussian-to-vermilion diverging ramp with a neutral paper midpoint.",
        colors: &[
            [22, 66, 108],   // #16426c Deep Prussian
            [84, 142, 182],  // #548eb6 Mid Cerulean
            [247, 245, 240], // #f7f5f0 Neutral Paper
            [224, 118, 72],  // #e07648 Warm Coral
            [164, 44, 34],   // #a42c22 Deep Vermilion
        ],
    },
];

/// Return all curated Sanzo Wada and editorial palette definitions.
#[inline]
pub const fn all_palettes() -> &'static [PaletteDef] {
    CURATED_PALETTES
}

/// Look up a curated palette by case-insensitive name (accepting both `_` and `-` separators).
pub fn lookup_palette(name: &str) -> Option<&'static PaletteDef> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized: String = trimmed
        .chars()
        .map(|c| {
            if c == '-' || c == ' ' {
                '_'
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();
    CURATED_PALETTES.iter().find(|p| p.name == normalized)
}

/// Return the canonical names of all curated palettes.
pub fn curated_palette_names() -> Vec<&'static str> {
    CURATED_PALETTES.iter().map(|p| p.name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_curated_palettes_resolve_as_colormaps_and_cycles() {
        assert!(CURATED_PALETTES.len() >= 18);
        for pal in CURATED_PALETTES {
            assert_eq!(lookup_palette(pal.name), Some(pal));
            let dashed = pal.name.replace('_', "-");
            assert_eq!(lookup_palette(&dashed), Some(pal));
            assert_eq!(lookup_palette(&pal.name.to_ascii_uppercase()), Some(pal));

            let cm = Colormap::by_name(pal.name)
                .unwrap_or_else(|e| panic!("colormap {} failed: {e}", pal.name));
            assert_eq!(cm.lut.len(), 256);

            let rev = Colormap::by_name(&format!("{}_r", pal.name))
                .unwrap_or_else(|e| panic!("reversed colormap {}_r failed: {e}", pal.name));
            assert_eq!(rev.lut[0], cm.lut[255]);
            assert_eq!(rev.lut[255], cm.lut[0]);

            let cyc = ColorCycle::by_name(pal.name)
                .unwrap_or_else(|e| panic!("cycle {} failed: {e}", pal.name));
            assert_eq!(cyc.len(), pal.colors.len());

            let metrics = pal.metrics();
            assert!(metrics.min_contrast_white >= 1.0);
            assert!(metrics.min_contrast_dark >= 1.0);
            assert!(metrics.min_delta_e_normal > 0.0);
        }
    }

    #[test]
    fn flagship_sanzo_wada_and_editorial_palettes_are_colorblind_safe() {
        for name in [
            "wada_kyoto",
            "wada_persimmon",
            "wada_carmine",
            "wada_indigo",
            "wada_ocean",
            "wada_porcelain",
            "wada_sunset",
            "wada_fjord",
            "wada_terra",
            "editorial_classic",
            "editorial_muted",
            "editorial_vivid",
            "editorial_earth",
            "editorial_slate",
            "editorial_diverging",
        ] {
            let pal = lookup_palette(name).unwrap_or_else(|| panic!("missing palette {name}"));
            let m = pal.metrics();
            assert!(
                m.colorblind_safe,
                "expected palette `{name}` to be colorblind-safe, got metrics: {m:?}"
            );
        }
    }
}
