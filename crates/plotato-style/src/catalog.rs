//! Packed UltraPlot 2.7 colormap, color cycle, and named color catalog.
//!
//! Raw RGB stop tables live in `cmaps.bin` (190 colormaps, 23,776 RGB stops)
//! and `colors.bin` (26 color cycles and 1,598 sorted named colors), embedded
//! via `include_bytes!` for zero-allocation lookup without parsing 26k lines
//! of literal Rust arrays.

use std::cmp::Ordering;

static CMAPS_BIN: &[u8] = include_bytes!("cmaps.bin");
static COLORS_BIN: &[u8] = include_bytes!("colors.bin");

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> usize {
    let chunk: [u8; 4] = bytes
        .get(offset..offset.saturating_add(4))
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; 4]);
    u32::from_le_bytes(chunk) as usize
}

#[inline]
fn cmp_ascii_lower(name: &str, query: &str) -> Ordering {
    name.bytes()
        .map(|b| b.to_ascii_lowercase())
        .cmp(query.bytes().map(|b| b.to_ascii_lowercase()))
}

/// Look up the raw RGB stops for a builtin colormap by case-insensitive name.
pub(crate) fn lookup_colormap(name: &str) -> Option<&'static [[u8; 3]]> {
    let idx = COLORMAP_NAMES
        .binary_search_by(|entry| cmp_ascii_lower(entry, name))
        .ok()?;
    let count = read_u32_le(CMAPS_BIN, 0);
    debug_assert_eq!(count, COLORMAP_NAMES.len());
    let payload_start = 4 + count * 8;
    let entry = 4 + idx * 8;
    let byte_off = read_u32_le(CMAPS_BIN, entry);
    let stop_count = read_u32_le(CMAPS_BIN, entry + 4);
    let start = payload_start + byte_off;
    let end = start + stop_count * 3;
    let (chunks, remainder) = CMAPS_BIN[start..end].as_chunks::<3>();
    debug_assert!(remainder.is_empty());
    Some(chunks)
}

/// Look up the RGB entries for a builtin color cycle by case-insensitive name.
pub(crate) fn lookup_cycle(name: &str) -> Option<&'static [[u8; 3]]> {
    let idx = CYCLE_NAMES
        .binary_search_by(|entry| cmp_ascii_lower(entry, name))
        .ok()?;
    let cycle_count = read_u32_le(COLORS_BIN, 0);
    debug_assert_eq!(cycle_count, CYCLE_NAMES.len());
    let entry = 12 + idx * 8;
    let start = read_u32_le(COLORS_BIN, entry);
    let color_count = read_u32_le(COLORS_BIN, entry + 4);
    let end = start + color_count * 3;
    let (chunks, remainder) = COLORS_BIN[start..end].as_chunks::<3>();
    debug_assert!(remainder.is_empty());
    Some(chunks)
}

/// Look up a named color RGB triplet by ASCII-lowercase name.
pub(crate) fn lookup_named_color(lower: &str) -> Option<[u8; 3]> {
    let named_count = read_u32_le(COLORS_BIN, 4);
    let index_offset = read_u32_le(COLORS_BIN, 8);
    let target = lower.as_bytes();
    let mut lo = 0usize;
    let mut hi = named_count;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = index_offset + mid * 8;
        let name_off = read_u32_le(COLORS_BIN, entry);
        let name_len = COLORS_BIN[entry + 4] as usize;
        let name = &COLORS_BIN[name_off..name_off + name_len];
        match name.cmp(target) {
            Ordering::Less => lo = mid + 1,
            Ordering::Greater => hi = mid,
            Ordering::Equal => {
                return Some([
                    COLORS_BIN[entry + 5],
                    COLORS_BIN[entry + 6],
                    COLORS_BIN[entry + 7],
                ]);
            }
        }
    }
    None
}

pub(crate) const COLORMAP_NAMES: &[&str] = &[
    "acton",
    "afmhot",
    "algae",
    "amp",
    "autumn",
    "balance",
    "bam",
    "bamako",
    "bamo",
    "batlow",
    "batlowk",
    "batloww",
    "berlin",
    "bilbao",
    "binary",
    "Blues",
    "blues1",
    "blues2",
    "blues3",
    "blues4",
    "blues5",
    "blues6",
    "blues7",
    "blues8",
    "blues9",
    "bone",
    "boreal",
    "br",
    "brbg",
    "brg",
    "broc",
    "broco",
    "browns1",
    "browns2",
    "browns3",
    "browns4",
    "browns5",
    "browns6",
    "browns7",
    "browns8",
    "browns9",
    "buda",
    "bugn",
    "bukavu",
    "bupu",
    "bwr",
    "Cividis",
    "cmrmap",
    "coldhot",
    "cool",
    "CoolWarm",
    "copper",
    "cork",
    "corko",
    "crest",
    "cubehelix",
    "curl",
    "davos",
    "deep",
    "delta",
    "dense",
    "devon",
    "div",
    "drywet",
    "Dusk",
    "fes",
    "Fire",
    "flag",
    "flare",
    "gist_earth",
    "gist_gray",
    "gist_grey",
    "gist_heat",
    "gist_ncar",
    "gist_rainbow",
    "gist_stern",
    "gist_yarg",
    "gist_yerg",
    "Glacial",
    "gnbu",
    "gnuplot",
    "gnuplot2",
    "gray",
    "grays",
    "greens",
    "greens1",
    "greens2",
    "greens3",
    "greens4",
    "greens5",
    "greens6",
    "greens7",
    "greens8",
    "grey",
    "Greys",
    "haline",
    "hawaii",
    "hot",
    "hsv",
    "Ice",
    "IceFire",
    "imola",
    "Inferno",
    "jet",
    "lajolla",
    "lapaz",
    "lisbon",
    "Magma",
    "mako",
    "managua",
    "marine",
    "matter",
    "mono",
    "monocycle",
    "negpos",
    "nipy_spectral",
    "nuuk",
    "ocean",
    "oleron",
    "oranges",
    "oranges1",
    "oranges2",
    "oranges3",
    "oranges4",
    "orrd",
    "oslo",
    "oxy",
    "phase",
    "pink",
    "piyg",
    "Plasma",
    "prgn",
    "prism",
    "pubu",
    "pubugn",
    "puor",
    "purd",
    "purples",
    "purples1",
    "purples2",
    "purples3",
    "rainbow",
    "RdBu",
    "rdgy",
    "rdpu",
    "rdylbu",
    "rdylgn",
    "Reds",
    "reds1",
    "reds2",
    "reds3",
    "reds4",
    "reds5",
    "rocket",
    "roma",
    "romao",
    "seismic",
    "solar",
    "spectral",
    "speed",
    "spring",
    "stellar",
    "summer",
    "sunrise",
    "sunset",
    "tempo",
    "terrain",
    "thermal",
    "tofino",
    "tokyo",
    "turbid",
    "turbo",
    "turku",
    "twilight",
    "vanimo",
    "vik",
    "viko",
    "Viridis",
    "vivid",
    "vlag",
    "winter",
    "wistia",
    "yellows1",
    "yellows2",
    "yellows3",
    "yellows4",
    "ylgn",
    "ylgnbu",
    "ylorbr",
    "ylorrd",
];

pub(crate) const CMAPS_DIVERGING_PAIRS: &[(&str, &str)] = &[
    ("br", "rb"),
    ("brbg", "gbbr"),
    ("burd", "rdbu"),
    ("buylrd", "rdylbu"),
    ("coldhot", "hotcold"),
    ("coolwarm", "warmcool"),
    ("drywet", "wetdry"),
    ("gbbr", "brbg"),
    ("gnrp", "prgn"),
    ("gnylrd", "rdylgn"),
    ("gypi", "piyg"),
    ("gyrd", "rdgy"),
    ("hotcold", "coldhot"),
    ("negpos", "posneg"),
    ("orpu", "puor"),
    ("piyg", "gypi"),
    ("posneg", "negpos"),
    ("prgn", "gnrp"),
    ("puor", "orpu"),
    ("rb", "br"),
    ("rdbu", "burd"),
    ("rdgy", "gyrd"),
    ("rdylbu", "buylrd"),
    ("rdylgn", "gnylrd"),
    ("warmcool", "coolwarm"),
    ("wetdry", "drywet"),
];

pub(crate) const CYCLE_NAMES: &[&str] = &[
    "538",
    "Accent",
    "bmh",
    "classic",
    "colorblind",
    "colorblind10",
    "Dark2",
    "default",
    "FlatUI",
    "ggplot",
    "nature_minimal",
    "okabe_ito",
    "Paired",
    "Pastel1",
    "Pastel2",
    "Qual1",
    "Qual2",
    "seaborn",
    "Set1",
    "Set2",
    "Set3",
    "tab10",
    "tab20",
    "tab20b",
    "tab20c",
    "tableau",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a_update(mut h: u64, data: &[u8]) -> u64 {
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001B3);
        }
        h
    }

    #[test]
    fn packed_colormaps_match_original_catalog_exactly() {
        assert_eq!(COLORMAP_NAMES.len(), 190);
        let mut h = 0xCBF29CE484222325_u64;
        let mut total_stops = 0usize;
        for &name in COLORMAP_NAMES {
            let lower = name.to_ascii_lowercase();
            let stops = lookup_colormap(&lower)
                .unwrap_or_else(|| panic!("missing colormap {name} ({lower})"));
            assert!(
                stops.len() == 32 || stops.len() == 256,
                "unexpected stop count {} for {name}",
                stops.len()
            );
            assert_eq!(lookup_colormap(name), Some(stops));
            h = fnv1a_update(h, lower.as_bytes());
            h = fnv1a_update(h, &(stops.len() as u32).to_le_bytes());
            for rgb in stops {
                h = fnv1a_update(h, rgb);
            }
            total_stops += stops.len();
        }
        assert_eq!(total_stops, 23_776);
        assert_eq!(h, 0xa893d44dcef739b0);

        let acton = lookup_colormap("acton").unwrap();
        assert_eq!(acton.len(), 32);
        assert_eq!(acton[0], [46, 33, 77]);
        assert_eq!(acton[31], [230, 230, 240]);

        let viridis = lookup_colormap("viridis").unwrap();
        assert_eq!(viridis.len(), 32);
        assert_eq!(viridis[0], [68, 1, 84]);
        assert_eq!(viridis[31], [253, 231, 37]);

        let fire = lookup_colormap("fire").unwrap();
        assert_eq!(fire.len(), 256);
        assert_eq!(fire[0], [255, 255, 255]);
        assert_eq!(fire[255], [64, 23, 49]);

        let rdbu = lookup_colormap("rdbu").unwrap();
        assert_eq!(rdbu.len(), 256);
        assert_eq!(rdbu[0], [103, 0, 31]);
        assert_eq!(rdbu[255], [5, 48, 97]);

        let ylorrd = lookup_colormap("ylorrd").unwrap();
        assert_eq!(ylorrd.len(), 32);
        assert_eq!(ylorrd[0], [255, 255, 204]);
        assert_eq!(ylorrd[31], [128, 0, 38]);

        assert_eq!(lookup_colormap("nonexistent"), None);
    }

    #[test]
    fn packed_cycles_and_named_colors_match_original_catalog_exactly() {
        assert_eq!(CYCLE_NAMES.len(), 26);
        let mut cy_hash = 0xCBF29CE484222325_u64;
        for &name in CYCLE_NAMES {
            let lower = name.to_ascii_lowercase();
            let colors =
                lookup_cycle(&lower).unwrap_or_else(|| panic!("missing cycle {name} ({lower})"));
            assert!(!colors.is_empty());
            assert_eq!(lookup_cycle(name), Some(colors));
            cy_hash = fnv1a_update(cy_hash, lower.as_bytes());
            cy_hash = fnv1a_update(cy_hash, &(colors.len() as u32).to_le_bytes());
            for rgb in colors {
                cy_hash = fnv1a_update(cy_hash, rgb);
            }
        }
        assert_eq!(cy_hash, 0x697d055d19cff0b5);
        assert_eq!(lookup_cycle("nonexistent"), None);

        let named_count = read_u32_le(COLORS_BIN, 4);
        let index_offset = read_u32_le(COLORS_BIN, 8);
        assert_eq!(named_count, 1598);
        let mut named_hash = 0xCBF29CE484222325_u64;
        for i in 0..named_count {
            let entry = index_offset + i * 8;
            let name_off = read_u32_le(COLORS_BIN, entry);
            let name_len = COLORS_BIN[entry + 4] as usize;
            let name = std::str::from_utf8(&COLORS_BIN[name_off..name_off + name_len]).unwrap();
            let rgb = [
                COLORS_BIN[entry + 5],
                COLORS_BIN[entry + 6],
                COLORS_BIN[entry + 7],
            ];
            assert_eq!(lookup_named_color(name), Some(rgb));
            named_hash = fnv1a_update(named_hash, name.as_bytes());
            named_hash = fnv1a_update(named_hash, &[0, rgb[0], rgb[1], rgb[2]]);
        }
        assert_eq!(named_hash, 0x63c17e5c5a3809c1);
        assert_eq!(lookup_named_color("adobe"), Some([189, 108, 72]));
        assert_eq!(lookup_named_color("yellowgreen"), Some([154, 205, 50]));
        assert_eq!(lookup_named_color("not_a_real_color"), None);
    }
}
