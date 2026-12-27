//! Curated split land/ocean hypsometric and bathymetric colormaps anchored at sea level (0 m).
//!
//! Each colormap constructs a 256-entry RGBA lookup table with an explicit shoreline break
//! between LUT index `127` (shallow coastal water) and LUT index `128` (coastal lowland):
//!
//! - Indices `0..=127` cover bathymetry (`< 0 m`, deepest trench to shallow shelf).
//! - Indices `128..=255` cover hypsometry (`>= 0 m`, coastal lowland to alpine summit).
//!
//! Paired with `ColorNorm::SeaLevel { sea_level: 0.0 }` (Python `plotato.SeaLevelNorm`),
//! ocean pixels sample strictly from `0..=127` and land pixels sample strictly from `128..=255`,
//! producing a crisp sea-level discontinuity with zero shoreline bleed.

use crate::color::Color;

/// Canonical names of the built-in split land/ocean hypsometric colormaps.
pub const HYPSOMETRIC_COLORMAP_NAMES: &[&str] = &[
    "etopo_editorial",
    "ocean_bathy",
    "swiss_relief",
    "topo_hypsometric",
];

/// Classic physical atlas hypsometric tint: deep oceanic blues transitioning sharply at 0 m
/// into coastal sage-green lowlands, warm piedmont ochres, alpine stone, and glacial white.
const TOPO_HYPSOMETRIC_OCEAN: &[[u8; 3]] = &[
    [8, 36, 72],     // abyssal navy (#082448)
    [15, 59, 110],   // deep basin (#0f3b6e)
    [30, 96, 145],   // mid-ocean blue (#1e6091)
    [58, 140, 184],  // outer shelf (#3a8cb8)
    [118, 189, 217], // continental shelf cerulean (#76bdd9)
    [184, 226, 236], // shallow turquoise coast (#b8e2ec)
];

const TOPO_HYPSOMETRIC_LAND: &[[u8; 3]] = &[
    [79, 125, 70],   // coastal lowland sage (#4f7d46)
    [122, 163, 86],  // fertile valley green (#7aa356)
    [183, 192, 114], // warm piedmont olive-ochre (#b7c072)
    [212, 180, 124], // foothill tan (#d4b47c)
    [179, 130, 86],  // mountain umber (#b38256)
    [154, 139, 132], // alpine granite grey-brown (#9a8b84)
    [203, 196, 190], // high ridge pale stone (#cbc4be)
    [247, 248, 250], // glacial summit snow (#f7f8fa)
];

/// Eduard Imhof / Swiss National Map pastel-natural relief palette calibrated to remain
/// luminous and legible under multi-directional hillshading.
const SWISS_RELIEF_OCEAN: &[[u8; 3]] = &[
    [26, 61, 92],    // deep slate-indigo (#1a3d5c)
    [52, 99, 135],   // steel ocean blue (#346387)
    [95, 146, 179],  // muted alpine lake blue (#5f92b3)
    [147, 191, 214], // glacial turquoise (#93bfd6)
    [204, 227, 238], // pale coastal aqua (#cce3ee)
];

const SWISS_RELIEF_LAND: &[[u8; 3]] = &[
    [124, 163, 114], // Imhof soft valley celadon (#7ca372)
    [169, 196, 135], // sunlit meadow green (#a9c487)
    [217, 215, 163], // warm subalpine yellow-buff (#d9d7a3)
    [217, 183, 137], // rocky ochre-apricot (#d9b789)
    [191, 160, 147], // alpine rose-taupe (#bfa093)
    [217, 210, 204], // high limestone mist (#d9d2cc)
    [250, 251, 252], // crisp snow peak (#fafbfc)
];

/// High-dynamic-range bathymetric palette emphasizing abyssal trenches, seamounts, and
/// continental shelves alongside restrained neutral coastal topography.
const OCEAN_BATHY_OCEAN: &[[u8; 3]] = &[
    [4, 12, 36],     // hadal midnight indigo (#040c24)
    [9, 32, 77],     // abyssal deep blue (#09204d)
    [16, 65, 122],   // bathyal royal blue (#10417a)
    [25, 108, 161],  // mesopelagic azure (#196ca1)
    [47, 160, 188],  // epipelagic teal (#2fa0bc)
    [115, 205, 214], // shelf cyan (#73cdd6)
    [204, 241, 238], // coastal shoal aquamarine (#ccf1ee)
];

const OCEAN_BATHY_LAND: &[[u8; 3]] = &[
    [200, 194, 168], // muted coastal sand (#c8c2a8)
    [165, 166, 132], // dry scrub olive (#a5a684)
    [153, 139, 108], // warm highland khaki (#998b6c)
    [138, 124, 114], // ridge slate-brown (#8a7c72)
    [176, 171, 166], // mountain grey (#b0aba6)
    [235, 234, 232], // summit white (#ebeae8)
];

/// Editorial ETOPO-inspired publication cartography palette with balanced luminance ramps
/// across deep ocean basins, continental margins, plains, and mountain ranges.
const ETOPO_EDITORIAL_OCEAN: &[[u8; 3]] = &[
    [12, 44, 82],    // deep ocean (#0c2c52)
    [22, 72, 120],   // trench blue (#164878)
    [41, 112, 163],  // pelagic blue (#2970a3)
    [76, 153, 196],  // continental slope (#4c99c4)
    [135, 196, 223], // shelf sky (#87c4df)
    [197, 229, 242], // littoral pale blue (#c5e5f2)
];

const ETOPO_EDITORIAL_LAND: &[[u8; 3]] = &[
    [59, 122, 74],   // coastal forest (#3b7a4a)
    [108, 161, 87],  // lowland green (#6ca157)
    [184, 204, 116], // steppe yellow-green (#b8cc74)
    [226, 209, 147], // plateau buff (#e2d193)
    [201, 140, 83],  // highland sienna (#c98c53)
    [158, 107, 75],  // alpine brown (#9e6b4b)
    [184, 176, 170], // scree grey (#b8b0aa)
    [245, 247, 249], // snow cap (#f5f7f9)
];

fn sample_rgb_ramp(stops: &[[u8; 3]], t: f64) -> [u8; 4] {
    if stops.is_empty() {
        return [0, 0, 0, 255];
    }
    if stops.len() == 1 {
        let [r, g, b] = stops[0];
        return [r, g, b, 255];
    }
    let scaled = t.clamp(0.0, 1.0) * (stops.len() - 1) as f64;
    let lo = (scaled.floor() as usize).min(stops.len() - 2);
    let frac = (scaled - lo as f64) as f32;
    let c0 = Color::from_srgb_u8(stops[lo][0], stops[lo][1], stops[lo][2]);
    let c1 = Color::from_srgb_u8(stops[lo + 1][0], stops[lo + 1][1], stops[lo + 1][2]);
    c0.lerp(c1, frac).to_rgba8()
}

/// Build a 256-entry split land/ocean LUT where `0..=127` spans `ocean_stops` and
/// `128..=255` spans `land_stops` with a sharp discontinuity between indices `127` and `128`.
fn build_split_lut(ocean_stops: &[[u8; 3]], land_stops: &[[u8; 3]]) -> Vec<[u8; 4]> {
    let mut lut = Vec::with_capacity(256);
    for i in 0..128 {
        let u = i as f64 / 127.0;
        lut.push(sample_rgb_ramp(ocean_stops, u));
    }
    for i in 0..128 {
        let u = i as f64 / 127.0;
        lut.push(sample_rgb_ramp(land_stops, u));
    }
    lut
}

/// Look up one of the curated split land/ocean hypsometric colormaps by ASCII-lowercase base name.
pub fn lookup_hypsometric_lut(lower_name: &str) -> Option<Vec<[u8; 4]>> {
    match lower_name {
        "topo_hypsometric" => Some(build_split_lut(
            TOPO_HYPSOMETRIC_OCEAN,
            TOPO_HYPSOMETRIC_LAND,
        )),
        "swiss_relief" => Some(build_split_lut(SWISS_RELIEF_OCEAN, SWISS_RELIEF_LAND)),
        "ocean_bathy" => Some(build_split_lut(OCEAN_BATHY_OCEAN, OCEAN_BATHY_LAND)),
        "etopo_editorial" => Some(build_split_lut(ETOPO_EDITORIAL_OCEAN, ETOPO_EDITORIAL_LAND)),
        _ => None,
    }
}

/// Returns `true` when `name` refers to one of the curated split land/ocean hypsometric colormaps
/// (ignoring case and optional `_r` / `_s` suffixes).
pub fn is_hypsometric_colormap(name: &str) -> bool {
    let mut base = name.trim();
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            base = b;
        } else {
            break;
        }
    }
    matches!(
        base.to_ascii_lowercase().as_str(),
        "topo_hypsometric" | "swiss_relief" | "ocean_bathy" | "etopo_editorial"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Colormap;

    #[test]
    fn curated_hypsometric_colormaps_have_crisp_sea_level_break() {
        for &name in HYPSOMETRIC_COLORMAP_NAMES {
            assert!(is_hypsometric_colormap(name));
            assert!(is_hypsometric_colormap(&format!("{name}_r")));
            let cm = Colormap::by_name(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(cm.lut.len(), 256);

            // Index 127 is shallow coastal ocean (blue-dominant); index 128 is coastal land.
            let ocean_edge = cm.lut[127];
            let land_edge = cm.lut[128];
            assert!(
                ocean_edge[2] > ocean_edge[0],
                "{name}: shallow ocean index 127 should be blue-tinted, got {ocean_edge:?}"
            );
            let jump = (ocean_edge[0] as i32 - land_edge[0] as i32).abs()
                + (ocean_edge[1] as i32 - land_edge[1] as i32).abs()
                + (ocean_edge[2] as i32 - land_edge[2] as i32).abs();
            assert!(
                jump >= 80,
                "{name}: expected crisp shoreline jump between lut[127]={ocean_edge:?} and lut[128]={land_edge:?}, got L1={jump}"
            );

            // Deepest bathymetry (index 0) is darker than shallow shelf (index 127).
            let deep_luma = 0.2126 * cm.lut[0][0] as f64
                + 0.7152 * cm.lut[0][1] as f64
                + 0.0722 * cm.lut[0][2] as f64;
            let shelf_luma = 0.2126 * ocean_edge[0] as f64
                + 0.7152 * ocean_edge[1] as f64
                + 0.0722 * ocean_edge[2] as f64;
            assert!(
                shelf_luma > deep_luma + 80.0,
                "{name}: shelf ({shelf_luma:.1}) should be markedly brighter than abyss ({deep_luma:.1})"
            );

            // Highest mountain peak (index 255) is bright snow/stone.
            let peak = cm.lut[255];
            let peak_luma =
                0.2126 * peak[0] as f64 + 0.7152 * peak[1] as f64 + 0.0722 * peak[2] as f64;
            assert!(
                peak_luma > 220.0,
                "{name}: summit peak should be bright snow, got {peak:?} (luma={peak_luma:.1})"
            );
        }
        assert!(!is_hypsometric_colormap("Viridis"));
    }
}
