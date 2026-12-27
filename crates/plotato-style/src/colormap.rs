use crate::catalog;
use crate::color::{Color, StyleError};
use crate::hypsometric;
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

static ALL_COLORMAP_NAMES: LazyLock<Vec<&'static str>> = LazyLock::new(|| {
    let mut names = Vec::with_capacity(
        catalog::COLORMAP_NAMES.len() + hypsometric::HYPSOMETRIC_COLORMAP_NAMES.len(),
    );
    names.extend_from_slice(catalog::COLORMAP_NAMES);
    names.extend_from_slice(hypsometric::HYPSOMETRIC_COLORMAP_NAMES);
    names.sort_by(|a, b| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()));
    names
});

/// Perceptual colormap backed by a 256-entry lookup table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Colormap {
    pub name: String,
    pub lut: Vec<[u8; 4]>,
}

impl Colormap {
    /// Construct a colormap from a precomputed RGBA lookup table.
    pub fn from_rgba_lut(name: impl Into<String>, lut: Vec<[u8; 4]>) -> Self {
        Self {
            name: name.into(),
            lut,
        }
    }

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

    fn from_rgb_stops(name: impl Into<String>, stops: &[[u8; 3]]) -> Self {
        if stops.len() == 256 {
            let lut = stops.iter().map(|&[r, g, b]| [r, g, b, 255]).collect();
            Self::from_rgba_lut(name, lut)
        } else {
            let colors: Vec<Color> = stops
                .iter()
                .map(|&[r, g, b]| Color::from_srgb_u8(r, g, b))
                .collect();
            Self::from_stops(name, &colors)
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

    fn is_discrete_datashade_cat(&self) -> bool {
        self.name
            .trim()
            .get(..16)
            .is_some_and(|p| p.eq_ignore_ascii_case("__datashade_cat_"))
    }

    /// Sample the color for discrete bin `bin_idx` out of `n_bins`.
    ///
    /// For discrete categorical datashade palettes whose lookup table length matches
    /// `n_bins`, indexes `self.lut` directly so adjacent categories are never blended.
    /// Otherwise samples the continuous lookup table at the bin midpoint.
    pub fn sample_discrete_bin(&self, bin_idx: usize, n_bins: usize, reverse: bool) -> Color {
        if self.lut.is_empty() || n_bins == 0 {
            return Color::BLACK;
        }
        let i = bin_idx.min(n_bins - 1);
        if self.is_discrete_datashade_cat() && self.lut.len() == n_bins {
            let idx = if reverse { n_bins - 1 - i } else { i };
            let [r, g, b, a] = self.lut[idx];
            return Color::from_rgba8(r, g, b, a);
        }
        let raw_t = (i as f64 + 0.5) / n_bins as f64;
        let u = if reverse { 1.0 - raw_t } else { raw_t };
        self.sample(u)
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

    /// Return a cyclically shifted version of the colormap by `shift` degrees (out of 360).
    pub fn shifted(&self, shift: f64) -> Self {
        if self.lut.is_empty() || shift.is_nan() {
            return self.clone();
        }
        let frac = shift.rem_euclid(360.0) / 360.0;
        if frac == 0.0 {
            return self.clone();
        }
        let n = self.lut.len();
        let lut = if self.is_discrete_datashade_cat() {
            let mut rotated = self.lut.clone();
            let rot = ((frac * n as f64).round() as usize) % n;
            rotated.rotate_left(rot);
            rotated
        } else if n == 1 {
            vec![self.lut[0]]
        } else {
            let mut res = Vec::with_capacity(n);
            let denom = (n - 1) as f64;
            for i in 0..n {
                let t = (i as f64 / denom + frac).rem_euclid(1.0);
                res.push(self.sample(t).to_rgba8());
            }
            res
        };
        let name = if let Some(base) = self.name.strip_suffix("_s") {
            base.to_string()
        } else {
            format!("{}_s", self.name)
        };
        Self { name, lut }
    }

    pub fn by_name(name: &str) -> Result<Self, StyleError> {
        let trimmed = name.trim();
        let mut base = trimmed;
        let mut rev = false;
        let mut shift = false;
        loop {
            if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
                rev = !rev;
                base = b;
            } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
                shift = !shift;
                base = b;
            } else {
                break;
            }
        }

        let lower = base.to_ascii_lowercase();
        let mut cm = if let Some(stops) = catalog::lookup_colormap(&lower) {
            Self::from_rgb_stops(base, stops)
        } else if let Some(lut) = hypsometric::lookup_hypsometric_lut(&lower) {
            Self::from_rgba_lut(base, lut)
        } else if let Some(pal) = crate::palettes::lookup_palette(&lower) {
            Self::from_rgb_stops(base, pal.colors)
        } else if let Some(mirrored) = catalog::CMAPS_DIVERGING_PAIRS
            .binary_search_by_key(&lower.as_str(), |(k, _)| *k)
            .ok()
            .and_then(|i| {
                let target = catalog::CMAPS_DIVERGING_PAIRS[i].1;
                catalog::lookup_colormap(target)
            })
        {
            let mut m = Self::from_rgb_stops(base, mirrored);
            m.lut.reverse();
            m
        } else if lower.is_ascii()
            && lower.len() >= 4
            && lower.len() % 2 == 0
            && let Some(mirrored) = {
                let (a, b) = lower.split_at(lower.len() / 2);
                let swapped = format!("{b}{a}");
                catalog::lookup_colormap(&swapped)
            }
        {
            let mut m = Self::from_rgb_stops(base, mirrored);
            m.lut.reverse();
            m
        } else {
            return Err(StyleError::UnknownColormap(name.to_string()));
        };
        if rev {
            cm = cm.reversed();
        }
        if shift {
            cm = cm.shifted(180.0);
        }
        Ok(cm)
    }

    pub fn builtin_names() -> &'static [&'static str] {
        ALL_COLORMAP_NAMES.as_slice()
    }
}

/// Look up a built-in colormap by name, supporting `_r` (reversal), `_s` (180° cyclic shift),
/// and arbitrary combinations thereof (e.g. `"twilight_s"`, `"phase_s"`, `"hsv_r_s"`,
/// `"twilight_s_r"`, `"BuRd_s"`).
pub fn get_colormap(name: &str) -> Result<Colormap, StyleError> {
    Colormap::by_name(name)
}

/// Validate that `name` resolves to a known built-in colormap (including `_r` / `_s` suffixes).
pub fn validate_colormap(name: &str) -> Result<(), StyleError> {
    Colormap::by_name(name).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_builtins_load_with_256_entries() {
        let names = Colormap::builtin_names();
        assert!(
            names.len() >= 180,
            "expected >= 180 colormaps, got {}",
            names.len()
        );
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
            let shifted = Colormap::by_name(&format!("{name}_s")).unwrap();
            let shifted_upper = Colormap::by_name(&format!("{name}_S")).unwrap();
            assert_eq!(shifted.lut.len(), 256);
            assert_eq!(shifted.lut, shifted_upper.lut);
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

        let inferno = Colormap::by_name("Inferno").unwrap();
        assert_eq!(inferno.sample(0.0).to_hex(), "#000004");
        assert_eq!(inferno.sample(1.0).to_hex(), "#fcffa4");

        let plasma = Colormap::by_name("Plasma").unwrap();
        assert_eq!(plasma.sample(0.0).to_hex(), "#0d0887");
        assert_eq!(plasma.sample(1.0).to_hex(), "#f0f921");

        let magma = Colormap::by_name("Magma").unwrap();
        assert_eq!(magma.sample(0.0).to_hex(), "#000004");
        assert_eq!(magma.sample(1.0).to_hex(), "#fcfdbf");

        let burd = Colormap::by_name("BuRd").unwrap();
        let rdbu = Colormap::by_name("RdBu").unwrap();
        assert_eq!(burd.reversed().lut, rdbu.lut);
        assert_eq!(Colormap::by_name("RdBu_r").unwrap().lut, burd.lut);
        assert_eq!(rdbu.sample(0.0).to_hex(), "#67001f");
        assert_eq!(rdbu.sample(1.0).to_hex(), "#053061");

        let twilight = Colormap::by_name("twilight").unwrap();
        assert_eq!(
            twilight.sample(0.0).to_rgba8(),
            twilight.sample(1.0).to_rgba8()
        );
    }

    #[test]
    fn diverging_mirrors_and_ultraplot_families() {
        let pairs = [
            ("BuRd", "RdBu"),
            ("PosNeg", "NegPos"),
            ("WetDry", "DryWet"),
            ("WarmCool", "CoolWarm"),
            ("HotCold", "ColdHot"),
            ("RB", "BR"),
            ("BuYlRd", "RdYlBu"),
            ("GnYlRd", "RdYlGn"),
            ("GBBr", "BrBG"),
            ("OrPu", "PuOr"),
            ("GYPi", "PiYG"),
            ("GnRP", "PRGn"),
            ("GyRd", "RdGy"),
        ];
        for (mirror, orig) in pairs {
            let m = Colormap::by_name(mirror).unwrap();
            let o = Colormap::by_name(orig).unwrap();
            assert_eq!(m.name, mirror);
            assert_eq!(
                m.lut,
                o.reversed().lut,
                "mirror mismatch for {mirror} <-> {orig}"
            );
            assert_eq!(
                Colormap::by_name(&format!("{mirror}_r")).unwrap().lut,
                o.lut
            );
        }

        for name in [
            "batlow",
            "roma",
            "vik",
            "bam",
            "oleron",
            "haline",
            "thermal",
            "rocket",
            "flare",
            "mako",
            "crest",
            "vlag",
            "Stellar",
            "Glacial",
            "Dusk",
            "Marine",
            "Boreal",
            "Sunrise",
            "Sunset",
            "Div",
            "Blues1",
            "Reds1",
            "turbo",
            "cubehelix",
        ] {
            let cm = Colormap::by_name(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(cm.lut.len(), 256);
        }
    }

    #[test]
    fn shifted_and_from_rgba_lut() {
        let tw = Colormap::by_name("twilight").unwrap();
        let tw_s = tw.shifted(180.0);
        assert_eq!(tw_s.name, "twilight_s");
        assert_eq!(tw_s.sample(0.0).to_rgba8(), tw.sample(0.5).to_rgba8());
        assert_eq!(tw_s.sample(1.0).to_rgba8(), tw.sample(0.5).to_rgba8());
        assert_eq!(tw_s.lut, Colormap::by_name("twilight_s").unwrap().lut);
        assert_eq!(tw.shifted(0.0).lut, tw.lut);
        assert_eq!(tw.shifted(360.0).lut, tw.lut);

        let custom = Colormap::from_rgba_lut("custom", vec![[10, 20, 30, 255]; 256]);
        assert_eq!(custom.name, "custom");
        assert_eq!(custom.sample(0.5).to_rgba8(), [10, 20, 30, 255]);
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

    #[test]
    fn cyclic_shift_suffix_and_combinations() {
        for valid in [
            "twilight_s",
            "twilight_S",
            "phase_s",
            "hsv_r_s",
            "hsv_s_r",
            "twilight_s_r",
            "twilight_r_s",
            "BuRd_s",
            "twilight_s_s",
            "hsv_r_r",
        ] {
            assert!(
                validate_colormap(valid).is_ok(),
                "expected valid colormap {valid}"
            );
        }

        // 180-degree cyclic shift: sample(0.0) of twilight_s matches sample(0.5) of twilight
        let tw = get_colormap("twilight").unwrap();
        let tw_s = get_colormap("twilight_s").unwrap();
        assert_eq!(tw_s.sample(0.0).to_rgba8(), tw.sample(0.5).to_rgba8());
        assert_eq!(tw_s.sample(1.0).to_rgba8(), tw.sample(0.5).to_rgba8());
        let c0 = tw_s.sample(0.0);
        let c_mid = tw.sample(0.5);
        let half_lsb = 0.5 / 255.0 + 1e-6;
        assert!((c0.r - c_mid.r).abs() <= half_lsb);
        assert!((c0.g - c_mid.g).abs() <= half_lsb);
        assert!((c0.b - c_mid.b).abs() <= half_lsb);
        assert!((c0.a - c_mid.a).abs() <= half_lsb);
        assert_eq!(tw_s.sample(0.5).to_rgba8(), tw.sample(0.0).to_rgba8());

        // phase_s and BuRd_s
        let phase = get_colormap("phase").unwrap();
        let phase_s = get_colormap("phase_s").unwrap();
        assert_eq!(phase_s.sample(0.0).to_rgba8(), phase.sample(0.5).to_rgba8());
        let burd = get_colormap("BuRd").unwrap();
        let burd_s = get_colormap("BuRd_s").unwrap();
        assert_eq!(burd_s.sample(0.0).to_rgba8(), burd.sample(0.5).to_rgba8());
        assert_eq!(burd_s.lut, get_colormap("RdBu_r_s").unwrap().lut);

        // _r_s and _s_r combinations commute for 180-degree shift
        let hsv_rs = get_colormap("hsv_r_s").unwrap();
        let hsv_sr = get_colormap("hsv_s_r").unwrap();
        assert_eq!(hsv_rs.lut, hsv_sr.lut);
        let tw_rs = get_colormap("twilight_r_s").unwrap();
        let tw_sr = get_colormap("twilight_s_r").unwrap();
        assert_eq!(tw_rs.lut, tw_sr.lut);
        assert_eq!(tw_rs.sample(0.0).to_rgba8(), tw.sample(0.5).to_rgba8());

        // Double shift or double reversal cancels back to the base colormap
        assert_eq!(get_colormap("twilight_s_s").unwrap().lut, tw.lut);
        assert_eq!(
            get_colormap("hsv_r_r").unwrap().lut,
            get_colormap("hsv").unwrap().lut
        );

        // Invalid names with or without suffixes must error
        for invalid in [
            "",
            "_s",
            "_r",
            "_r_s",
            "_s_r",
            "does_not_exist_s",
            "does_not_exist_r_s",
            "twilight_x",
        ] {
            assert!(
                matches!(
                    validate_colormap(invalid),
                    Err(StyleError::UnknownColormap(_))
                ),
                "expected UnknownColormap for {invalid:?}"
            );
            assert!(
                matches!(get_colormap(invalid), Err(StyleError::UnknownColormap(_))),
                "expected UnknownColormap for {invalid:?}"
            );
        }
    }

    #[test]
    fn discrete_datashade_cat_preserves_exact_colors_across_case_reverse_and_shift() {
        let pal = vec![[255, 0, 0, 255], [0, 0, 255, 255]];
        let upper = Colormap::from_rgba_lut("__DATASHADE_CAT_0_0", pal.clone());
        assert_eq!(upper.sample_discrete_bin(0, 2, false).to_rgba8(), pal[0]);
        assert_eq!(upper.sample_discrete_bin(1, 2, false).to_rgba8(), pal[1]);
        assert_eq!(upper.sample_discrete_bin(0, 2, true).to_rgba8(), pal[1]);
        assert_eq!(upper.sample_discrete_bin(1, 2, true).to_rgba8(), pal[0]);

        let shifted = upper.shifted(180.0);
        assert_eq!(shifted.sample_discrete_bin(0, 2, false).to_rgba8(), pal[1]);
        assert_eq!(shifted.sample_discrete_bin(1, 2, false).to_rgba8(), pal[0]);

        let rev_shifted = upper.reversed().shifted(180.0);
        assert_eq!(
            rev_shifted.sample_discrete_bin(0, 2, false).to_rgba8(),
            pal[0]
        );
        assert_eq!(
            rev_shifted.sample_discrete_bin(1, 2, false).to_rgba8(),
            pal[1]
        );
    }
}
