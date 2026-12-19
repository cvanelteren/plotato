use crate::color::{Color, StyleError};
use serde::{Deserialize, Serialize};

/// Perceptual colormap backed by a 256-entry lookup table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Colormap {
    pub name: String,
    pub lut: Vec<[u8; 4]>,
}

impl Colormap {
    pub fn from_stops(name: impl Into<String>, stops: &[Color]) -> Self {
        let mut lut = Vec::with_capacity(256);
        if stops.is_empty() {
            lut.resize(256, [0, 0, 0, 255]);
        } else if stops.len() == 1 {
            lut.resize(256, stops[0].to_rgba8());
        } else {
            let max_idx = (stops.len() - 1) as f64;
            for i in 0..256 {
                let t = (i as f64 / 255.0) * max_idx;
                let lo = (t.floor() as usize).min(stops.len() - 2);
                let frac = (t - lo as f64) as f32;
                lut.push(stops[lo].lerp(stops[lo + 1], frac).to_rgba8());
            }
        }
        Self {
            name: name.into(),
            lut,
        }
    }

    pub fn sample(&self, t: f64) -> Color {
        if self.lut.is_empty() {
            return Color::BLACK;
        }
        let clamped = if t.is_nan() { 0.0 } else { t.clamp(0.0, 1.0) };
        let scaled = clamped * (self.lut.len() - 1) as f64;
        let lo = scaled.floor() as usize;
        let hi = (lo + 1).min(self.lut.len() - 1);
        let frac = (scaled - lo as f64) as f32;
        let c0 = self.lut[lo];
        let c1 = self.lut[hi];
        Color::from_rgba8(c0[0], c0[1], c0[2], c0[3])
            .lerp(Color::from_rgba8(c1[0], c1[1], c1[2], c1[3]), frac)
    }

    pub fn reversed(&self) -> Self {
        let mut lut = self.lut.clone();
        lut.reverse();
        let name = if let Some(base) = self.name.strip_suffix("_r") {
            base.to_string()
        } else {
            format!("{}_r", self.name)
        };
        Self { name, lut }
    }

    pub fn by_name(name: &str) -> Result<Self, StyleError> {
        let trimmed = name.trim();
        let (base, rev) = if let Some(b) = trimmed
            .strip_suffix("_r")
            .or_else(|| trimmed.strip_suffix("_R"))
        {
            (b, true)
        } else {
            (trimmed, false)
        };
        let stops: &[&str] = match base.to_ascii_lowercase().as_str() {
            // Sequential
            "fire" => &[
                "#ffffff", "#fbdcac", "#f6b66f", "#eb8f4d", "#da6845", "#c73b47", "#933151",
                "#662444", "#401731",
            ],
            "ice" => &[
                "#040613", "#212041", "#383975", "#3f57a3", "#427bb7", "#589dc3", "#7bbfd0",
                "#b1dee2", "#eafdfd",
            ],
            "dusk" => &[
                "#ffffff", "#cbe1f9", "#97c3fa", "#85a1d8", "#7481b2", "#62648d", "#4c4869",
                "#362f47", "#201828",
            ],
            "glacial" => &[
                "#ffffff", "#d1e9ed", "#a2cde8", "#99a8d7", "#9683b1", "#866186", "#6a455a",
                "#482d33", "#271814",
            ],
            "viridis" => &[
                "#440154", "#472d7b", "#3b528b", "#2c728e", "#21918c", "#28ae80", "#5ec962",
                "#addc30", "#fde725",
            ],
            "plasma" => &[
                "#0d0887", "#4c02a1", "#7e03a8", "#aa2395", "#cc4778", "#e66c5c", "#f89540",
                "#fdc527", "#f0f921",
            ],
            "inferno" => &[
                "#000004", "#210c4a", "#57106e", "#8a226a", "#bc3754", "#e45a31", "#f98e09",
                "#f9cb35", "#fcffa4",
            ],
            "magma" => &[
                "#000004", "#1d1147", "#51127c", "#832681", "#b73779", "#e75263", "#fc8961",
                "#fec488", "#fcfdbf",
            ],
            "cividis" => &[
                "#00224e", "#1a386f", "#434e6c", "#61656f", "#7d7c78", "#9b9476", "#bcae6c",
                "#dec958", "#fee838",
            ],
            "blues" => &[
                "#f7fbff", "#deebf7", "#c6dbef", "#9dcae1", "#6aaed6", "#4191c6", "#2070b4",
                "#08509b", "#08306b",
            ],
            "reds" => &[
                "#fff5f0", "#fee0d2", "#fcbba1", "#fc9272", "#fb694a", "#ee3a2c", "#ca181d",
                "#a30f15", "#67000d",
            ],
            "greys" | "grays" => &[
                "#ffffff", "#f0f0f0", "#d9d9d9", "#bdbdbd", "#959595", "#727272", "#515151",
                "#242424", "#000000",
            ],
            // Diverging
            "burd" => &[
                "#053061", "#2a71b2", "#6bacd1", "#c2ddec", "#f7f6f6", "#fbccb4", "#e48066",
                "#ba2832", "#67001f",
            ],
            "icefire" => &[
                "#bde7db", "#60abcd", "#4167c7", "#37355c", "#1f1e1e", "#5c2935", "#b93540",
                "#ed7e40", "#ffd4ac",
            ],
            "rdbu" => &[
                "#67001f", "#ba2832", "#e48066", "#fbccb4", "#f7f6f6", "#c2ddec", "#6bacd1",
                "#2a71b2", "#053061",
            ],
            "coolwarm" => &[
                "#3b4cc0", "#6788ee", "#9abbff", "#c9d7f0", "#ededed", "#f7c2a9", "#ef8a62",
                "#d65244", "#b40426",
            ],
            // Cyclic
            "twilight" => &[
                "#e2d9e2", "#94b4c6", "#6275ba", "#592a8e", "#301436", "#751e4f", "#b35852",
                "#cca58b", "#e2d9e2",
            ],
            _ => return Err(StyleError::UnknownColormap(name.to_string())),
        };
        let colors: Vec<Color> = stops
            .iter()
            .map(|h| Color::from_hex(h).expect("valid hex"))
            .collect();
        let cm = Self::from_stops(base, &colors);
        Ok(if rev { cm.reversed() } else { cm })
    }

    pub fn builtin_names() -> &'static [&'static str] {
        &[
            "Fire",
            "Ice",
            "Dusk",
            "Glacial",
            "Viridis",
            "Plasma",
            "Inferno",
            "Magma",
            "Cividis",
            "Blues",
            "Reds",
            "Greys",
            "BuRd",
            "IceFire",
            "RdBu",
            "CoolWarm",
            "twilight",
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_17_builtins_load_with_256_entries() {
        let names = Colormap::builtin_names();
        assert_eq!(names.len(), 17);
        for name in names {
            let cm = Colormap::by_name(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(cm.lut.len(), 256);
            let lower = Colormap::by_name(&name.to_ascii_lowercase()).unwrap();
            assert_eq!(cm.lut, lower.lut);
            let rev = Colormap::by_name(&format!("{name}_r")).unwrap();
            let rev_upper = Colormap::by_name(&format!("{name}_R")).unwrap();
            assert_eq!(rev.lut, rev_upper.lut);
            assert_eq!(rev.lut[0], cm.lut[255]);
            assert_eq!(rev.lut[255], cm.lut[0]);
        }
    }

    #[test]
    fn endpoints_and_rdbu_vs_burd() {
        let fire = Colormap::by_name("Fire").unwrap();
        assert_eq!(fire.sample(0.0).to_hex(), "#ffffff");
        assert_eq!(fire.sample(1.0).to_hex(), "#401731");

        let viridis = Colormap::by_name("Viridis").unwrap();
        assert_eq!(viridis.sample(0.0).to_hex(), "#440154");
        assert_eq!(viridis.sample(1.0).to_hex(), "#fde725");

        let burd = Colormap::by_name("BuRd").unwrap();
        let rdbu = Colormap::by_name("RdBu").unwrap();
        assert_eq!(burd.reversed().lut, rdbu.lut);
        assert_eq!(rdbu.sample(0.0).to_hex(), "#67001f");
        assert_eq!(rdbu.sample(1.0).to_hex(), "#053061");

        let twilight = Colormap::by_name("twilight").unwrap();
        assert_eq!(twilight.sample(0.0).to_rgba8(), twilight.sample(1.0).to_rgba8());
    }

    #[test]
    fn reversal_roundtrip_and_clamping() {
        let cm = Colormap::by_name("Plasma").unwrap();
        let rev = cm.reversed();
        assert_eq!(rev.name, "Plasma_r");
        let double_rev = rev.reversed();
        assert_eq!(double_rev.name, "Plasma");
        assert_eq!(double_rev.lut, cm.lut);

        assert_eq!(cm.sample(f64::NAN).to_rgba8(), cm.lut[0]);
        assert_eq!(cm.sample(-10.0).to_rgba8(), cm.lut[0]);
        assert_eq!(cm.sample(f64::NEG_INFINITY).to_rgba8(), cm.lut[0]);
        assert_eq!(cm.sample(2.5).to_rgba8(), cm.lut[255]);
        assert_eq!(cm.sample(f64::INFINITY).to_rgba8(), cm.lut[255]);
    }

    #[test]
    fn unknown_colormap_errors() {
        assert!(matches!(
            Colormap::by_name("does_not_exist"),
            Err(StyleError::UnknownColormap(_))
        ));
    }
}
