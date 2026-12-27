//! Physiologically accurate Color Vision Deficiency (CVD) simulation,
//! WCAG 2.1 contrast ratio, and CIEDE2000 perceptual color difference.
//!
//! # Scientific Model
//! - **sRGB transfer**: Exact IEC 61966-2-1 piecewise transfer function between
//!   nonlinear sRGB `[0, 1]` and linear-light RGB `[0, 1]`.
//! - **Dichromacy & anomalous trichromacy**: Published 11-point (`0.0, 0.1, ..., 1.0`)
//!   3×3 linear-RGB matrices from Machado, Oliveira & Fernandes (2009),
//!   *"A Physiologically-based Model for Simulation of Color Vision Deficiency"*,
//!   IEEE Trans. Vis. Comput. Graph. 15(6):1291–1298, with piecewise-linear
//!   interpolation between adjacent `0.1` severity samples.
//! - **Achromatopsia**: ITU-R BT.709 linear-light luminance
//!   (`Y = 0.2126 R + 0.7152 G + 0.0722 B`).
//! - **Perceptual distance**: Exact CIE D65 `L*a*b*` **CIEDE2000** ($\Delta E^*_{00}$,
//!   Sharma, Wu & Dalal 2005, $k_L = k_C = k_H = 1$). A threshold of
//!   $\Delta E^*_{00} \approx 12.0$ cleanly separates Plotato's default colorblind
//!   palette while flagging red–green dichromatic collapse.

use crate::color::{Color, StyleError, parse_color};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Color Vision Deficiency (CVD) simulation mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CvdType {
    /// L-cone (red) deficiency / protanomaly & protanopia.
    Protanopia,
    /// M-cone (green) deficiency / deuteranomaly & deuteranopia.
    Deuteranopia,
    /// S-cone (blue-yellow) deficiency / tritanomaly & tritanopia.
    Tritanopia,
    /// Complete rod monochromacy / BT.709 luminance grayscale.
    Achromatopsia,
}

impl CvdType {
    /// Canonical lowercase identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Protanopia => "protanopia",
            Self::Deuteranopia => "deuteranopia",
            Self::Tritanopia => "tritanopia",
            Self::Achromatopsia => "achromatopsia",
        }
    }

    /// Human-readable display label.
    #[inline]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::Protanopia => "Protanopia",
            Self::Deuteranopia => "Deuteranopia",
            Self::Tritanopia => "Tritanopia",
            Self::Achromatopsia => "Achromatopsia",
        }
    }

    /// All four supported CVD simulation modes.
    #[inline]
    pub const fn all() -> &'static [Self] {
        &[
            Self::Protanopia,
            Self::Deuteranopia,
            Self::Tritanopia,
            Self::Achromatopsia,
        ]
    }

    /// The three cone-deficiency dichromatic modes tested in categorical palette linting.
    #[inline]
    pub const fn dichromatic() -> &'static [Self] {
        &[Self::Protanopia, Self::Deuteranopia, Self::Tritanopia]
    }

    /// Convert from C99 FFI integer discriminator (`0=protanopia`, `1=deuteranopia`,
    /// `2=tritanopia`, `3=achromatopsia`).
    #[inline]
    pub const fn from_c_int(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Protanopia),
            1 => Some(Self::Deuteranopia),
            2 => Some(Self::Tritanopia),
            3 => Some(Self::Achromatopsia),
            _ => None,
        }
    }

    /// Convert to C99 FFI integer discriminator.
    #[inline]
    pub const fn to_c_int(self) -> i32 {
        match self {
            Self::Protanopia => 0,
            Self::Deuteranopia => 1,
            Self::Tritanopia => 2,
            Self::Achromatopsia => 3,
        }
    }
}

impl fmt::Display for CvdType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for CvdType {
    type Err = StyleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "protanopia" | "protan" | "protanomaly" => Ok(Self::Protanopia),
            "deuteranopia" | "deutan" | "deuteranomaly" => Ok(Self::Deuteranopia),
            "tritanopia" | "tritan" | "tritanomaly" => Ok(Self::Tritanopia),
            "achromatopsia" | "achromat" | "grayscale" | "greyscale" | "monochromacy" => {
                Ok(Self::Achromatopsia)
            }
            other => Err(StyleError::UnknownCvdType(format!(
                "{other:?}; expected 'protanopia', 'deuteranopia', 'tritanopia', or 'achromatopsia'"
            ))),
        }
    }
}

/// Pair of palette colors that are distinct in normal vision but collapse under CVD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CvdPairConflict {
    pub i: usize,
    pub j: usize,
    pub normal_delta_e: f64,
    pub simulated_delta_e: f64,
}

/// Exact IEC 61966-2-1 sRGB `[0, 1]` to linear-light RGB `[0, 1]`.
#[inline]
pub fn srgb_to_linear(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 linear-light RGB `[0, 1]` to sRGB `[0, 1]`.
#[inline]
pub fn linear_to_srgb(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

// Published 11-entry (severity 0.0..=1.0 in steps of 0.1) Machado, Oliveira & Fernandes (2009)
// linear-RGB simulation matrices for protanomaly, deuteranomaly, and tritanomaly.
const MACHADO_PROTAN: [[[f64; 3]; 3]; 11] = [
    [
        [1.000_000, 0.000_000, 0.000_000],
        [0.000_000, 1.000_000, 0.000_000],
        [0.000_000, 0.000_000, 1.000_000],
    ],
    [
        [0.856_167, 0.182_038, -0.038_205],
        [0.029_342, 0.955_115, 0.015_544],
        [-0.002_880, -0.001_563, 1.004_443],
    ],
    [
        [0.734_766, 0.334_872, -0.069_637],
        [0.051_840, 0.919_198, 0.028_963],
        [-0.004_928, -0.004_209, 1.009_137],
    ],
    [
        [0.630_323, 0.465_641, -0.095_964],
        [0.069_181, 0.890_046, 0.040_773],
        [-0.006_308, -0.007_724, 1.014_032],
    ],
    [
        [0.539_009, 0.579_343, -0.118_352],
        [0.082_546, 0.866_121, 0.051_332],
        [-0.007_136, -0.011_959, 1.019_095],
    ],
    [
        [0.458_064, 0.679_578, -0.137_642],
        [0.092_785, 0.846_313, 0.060_902],
        [-0.007_494, -0.016_807, 1.024_301],
    ],
    [
        [0.385_450, 0.769_005, -0.154_455],
        [0.100_526, 0.829_802, 0.069_673],
        [-0.007_442, -0.022_190, 1.029_632],
    ],
    [
        [0.319_627, 0.849_633, -0.169_261],
        [0.106_241, 0.815_969, 0.077_790],
        [-0.007_025, -0.028_051, 1.035_076],
    ],
    [
        [0.259_411, 0.923_008, -0.182_420],
        [0.110_296, 0.804_340, 0.085_364],
        [-0.006_276, -0.034_346, 1.040_622],
    ],
    [
        [0.203_876, 0.990_338, -0.194_214],
        [0.112_975, 0.794_542, 0.092_483],
        [-0.005_222, -0.041_043, 1.046_265],
    ],
    [
        [0.152_286, 1.052_583, -0.204_868],
        [0.114_503, 0.786_281, 0.099_216],
        [-0.003_882, -0.048_116, 1.051_998],
    ],
];

const MACHADO_DEUTAN: [[[f64; 3]; 3]; 11] = [
    [
        [1.000_000, 0.000_000, 0.000_000],
        [0.000_000, 1.000_000, 0.000_000],
        [0.000_000, 0.000_000, 1.000_000],
    ],
    [
        [0.866_435, 0.177_704, -0.044_139],
        [0.049_567, 0.939_063, 0.011_370],
        [-0.003_453, 0.007_233, 0.996_220],
    ],
    [
        [0.760_729, 0.319_078, -0.079_807],
        [0.090_568, 0.889_315, 0.020_117],
        [-0.006_027, 0.013_325, 0.992_702],
    ],
    [
        [0.675_425, 0.433_850, -0.109_275],
        [0.125_303, 0.847_755, 0.026_942],
        [-0.007_950, 0.018_572, 0.989_378],
    ],
    [
        [0.605_511, 0.528_560, -0.134_071],
        [0.155_318, 0.812_366, 0.032_316],
        [-0.009_376, 0.023_176, 0.986_200],
    ],
    [
        [0.547_494, 0.607_765, -0.155_259],
        [0.181_692, 0.781_742, 0.036_566],
        [-0.010_410, 0.027_275, 0.983_136],
    ],
    [
        [0.498_864, 0.674_741, -0.173_604],
        [0.205_199, 0.754_872, 0.039_929],
        [-0.011_131, 0.030_969, 0.980_162],
    ],
    [
        [0.457_771, 0.731_899, -0.189_670],
        [0.226_409, 0.731_012, 0.042_579],
        [-0.011_595, 0.034_333, 0.977_261],
    ],
    [
        [0.422_823, 0.781_057, -0.203_881],
        [0.245_752, 0.709_602, 0.044_646],
        [-0.011_843, 0.037_423, 0.974_421],
    ],
    [
        [0.392_952, 0.823_610, -0.216_562],
        [0.263_559, 0.690_210, 0.046_232],
        [-0.011_910, 0.040_281, 0.971_630],
    ],
    [
        [0.367_322, 0.860_646, -0.227_968],
        [0.280_085, 0.672_501, 0.047_413],
        [-0.011_820, 0.042_940, 0.968_881],
    ],
];

const MACHADO_TRITAN: [[[f64; 3]; 3]; 11] = [
    [
        [1.000_000, 0.000_000, 0.000_000],
        [0.000_000, 1.000_000, 0.000_000],
        [0.000_000, 0.000_000, 1.000_000],
    ],
    [
        [0.926_670, 0.092_514, -0.019_184],
        [0.021_191, 0.964_503, 0.014_306],
        [0.008_437, 0.054_813, 0.936_750],
    ],
    [
        [0.895_720, 0.133_330, -0.029_050],
        [0.029_997, 0.945_400, 0.024_603],
        [0.013_027, 0.104_707, 0.882_266],
    ],
    [
        [0.905_871, 0.127_791, -0.033_662],
        [0.026_856, 0.941_251, 0.031_893],
        [0.013_410, 0.148_296, 0.838_294],
    ],
    [
        [0.948_035, 0.089_490, -0.037_526],
        [0.014_364, 0.946_792, 0.038_844],
        [0.010_853, 0.193_991, 0.795_156],
    ],
    [
        [1.017_277, 0.027_029, -0.044_306],
        [-0.006_113, 0.958_479, 0.047_634],
        [0.006_379, 0.248_708, 0.744_913],
    ],
    [
        [1.104_996, -0.046_633, -0.058_363],
        [-0.032_137, 0.971_635, 0.060_503],
        [0.001_336, 0.317_922, 0.680_742],
    ],
    [
        [1.193_214, -0.109_812, -0.083_402],
        [-0.058_496, 0.979_410, 0.079_086],
        [-0.002_346, 0.403_492, 0.598_854],
    ],
    [
        [1.257_728, -0.139_648, -0.118_081],
        [-0.078_003, 0.975_409, 0.102_594],
        [-0.003_316, 0.501_214, 0.502_102],
    ],
    [
        [1.278_864, -0.125_333, -0.153_531],
        [-0.084_748, 0.957_674, 0.127_074],
        [-0.000_989, 0.601_151, 0.399_838],
    ],
    [
        [1.255_528, -0.076_749, -0.178_779],
        [-0.078_411, 0.930_809, 0.147_602],
        [0.004_733, 0.691_367, 0.303_900],
    ],
];

#[inline]
fn interpolate_table(table: &[[[f64; 3]; 3]; 11], s: f64) -> [[f64; 3]; 3] {
    if s <= 0.0 {
        return table[0];
    }
    if s >= 1.0 {
        return table[10];
    }
    let scaled = s * 10.0;
    let lo = (scaled.floor() as usize).min(9);
    let frac = (scaled - lo as f64).clamp(0.0, 1.0);
    if frac == 0.0 {
        return table[lo];
    }
    let a = table[lo];
    let b = table[lo + 1];
    let inv = 1.0 - frac;
    let mut out = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = inv * a[r][c] + frac * b[r][c];
        }
    }
    out
}

#[inline]
fn validate_severity(severity: f64) -> Result<f64, String> {
    if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
        return Err(format!(
            "CVD severity must be finite and in [0.0, 1.0], got {severity}"
        ));
    }
    Ok(severity)
}

/// Return the severity-parameterized 3×3 linear-RGB CVD simulation matrix for `cvd`
/// at `severity` in `[0.0, 1.0]`.
///
/// Uses the published 11-entry (`0.0, 0.1, ..., 1.0`) Machado, Oliveira & Fernandes (2009)
/// matrices with piecewise-linear interpolation between adjacent 0.1 samples for
/// `Protanopia`, `Deuteranopia`, and `Tritanopia`, and ITU-R BT.709 luminance blending
/// for `Achromatopsia`.
#[inline]
pub fn cvd_linear_matrix(cvd: CvdType, severity: f64) -> [[f64; 3]; 3] {
    let s = if severity.is_finite() {
        severity.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if s <= 0.0 {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }

    match cvd {
        CvdType::Protanopia => interpolate_table(&MACHADO_PROTAN, s),
        CvdType::Deuteranopia => interpolate_table(&MACHADO_DEUTAN, s),
        CvdType::Tritanopia => interpolate_table(&MACHADO_TRITAN, s),
        CvdType::Achromatopsia => {
            let full = [
                [0.2126, 0.7152, 0.0722],
                [0.2126, 0.7152, 0.0722],
                [0.2126, 0.7152, 0.0722],
            ];
            if s >= 1.0 {
                full
            } else {
                let inv = 1.0 - s;
                [
                    [inv + s * full[0][0], s * full[0][1], s * full[0][2]],
                    [s * full[1][0], inv + s * full[1][1], s * full[1][2]],
                    [s * full[2][0], s * full[2][1], inv + s * full[2][2]],
                ]
            }
        }
    }
}

#[inline]
fn srgb_u8_lut() -> [f64; 256] {
    let mut lut = [0.0_f64; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = srgb_to_linear(i as f64 / 255.0);
        i += 1;
    }
    lut
}

#[inline]
fn apply_matrix_u8(rgb: [u8; 3], m: &[[f64; 3]; 3], lut: &[f64; 256]) -> [u8; 3] {
    let lr = lut[rgb[0] as usize];
    let lg = lut[rgb[1] as usize];
    let lb = lut[rgb[2] as usize];

    let sr = (m[0][0] * lr + m[0][1] * lg + m[0][2] * lb).clamp(0.0, 1.0);
    let sg = (m[1][0] * lr + m[1][1] * lg + m[1][2] * lb).clamp(0.0, 1.0);
    let sb = (m[2][0] * lr + m[2][1] * lg + m[2][2] * lb).clamp(0.0, 1.0);

    [
        (linear_to_srgb(sr) * 255.0).round() as u8,
        (linear_to_srgb(sg) * 255.0).round() as u8,
        (linear_to_srgb(sb) * 255.0).round() as u8,
    ]
}

/// Simulate how an sRGB `[r, g, b]` color (`0..=255`) appears under `cvd` at `severity` in `[0.0, 1.0]`.
///
/// For strict validation of `severity`, prefer [`try_simulate_cvd_rgb`].
pub fn simulate_cvd_rgb(rgb: [u8; 3], cvd: CvdType, severity: f64) -> [u8; 3] {
    if !severity.is_finite() || severity <= 0.0 {
        return rgb;
    }
    let m = cvd_linear_matrix(cvd, severity);
    let lr = srgb_to_linear(rgb[0] as f64 / 255.0);
    let lg = srgb_to_linear(rgb[1] as f64 / 255.0);
    let lb = srgb_to_linear(rgb[2] as f64 / 255.0);

    let sr = (m[0][0] * lr + m[0][1] * lg + m[0][2] * lb).clamp(0.0, 1.0);
    let sg = (m[1][0] * lr + m[1][1] * lg + m[1][2] * lb).clamp(0.0, 1.0);
    let sb = (m[2][0] * lr + m[2][1] * lg + m[2][2] * lb).clamp(0.0, 1.0);

    [
        (linear_to_srgb(sr) * 255.0).round() as u8,
        (linear_to_srgb(sg) * 255.0).round() as u8,
        (linear_to_srgb(sb) * 255.0).round() as u8,
    ]
}

/// Checked variant of [`simulate_cvd_rgb`] that rejects non-finite or out-of-range `severity`.
pub fn try_simulate_cvd_rgb(rgb: [u8; 3], cvd: CvdType, severity: f64) -> Result<[u8; 3], String> {
    let s = validate_severity(severity)?;
    Ok(simulate_cvd_rgb(rgb, cvd, s))
}

/// Simulate how a continuous sRGB `[r, g, b]` color in `[0.0, 1.0]` appears under `cvd` at
/// `severity` in `[0.0, 1.0]`, preserving exact floating-point identity at `severity == 0.0`.
pub fn simulate_cvd_rgb_f64(rgb: [f64; 3], cvd: CvdType, severity: f64) -> [f64; 3] {
    if !severity.is_finite() || severity <= 0.0 {
        return rgb;
    }
    let m = cvd_linear_matrix(cvd, severity);
    let lr = srgb_to_linear(rgb[0]);
    let lg = srgb_to_linear(rgb[1]);
    let lb = srgb_to_linear(rgb[2]);

    let sr = (m[0][0] * lr + m[0][1] * lg + m[0][2] * lb).clamp(0.0, 1.0);
    let sg = (m[1][0] * lr + m[1][1] * lg + m[1][2] * lb).clamp(0.0, 1.0);
    let sb = (m[2][0] * lr + m[2][1] * lg + m[2][2] * lb).clamp(0.0, 1.0);

    [linear_to_srgb(sr), linear_to_srgb(sg), linear_to_srgb(sb)]
}

/// Checked variant of [`simulate_cvd_rgb_f64`] rejecting non-finite/out-of-range channels or `severity`.
pub fn try_simulate_cvd_rgb_f64(
    rgb: [f64; 3],
    cvd: CvdType,
    severity: f64,
) -> Result<[f64; 3], String> {
    let s = validate_severity(severity)?;
    if rgb
        .iter()
        .any(|c| !c.is_finite() || !(0.0..=1.0).contains(c))
    {
        return Err(format!(
            "RGB float channels must be finite and in [0.0, 1.0], got {rgb:?}"
        ));
    }
    Ok(simulate_cvd_rgb_f64(rgb, cvd, s))
}

/// Simulate `cvd` in-place over a straight-alpha RGBA8 pixel buffer (`[r, g, b, a, ...]`).
///
/// Preserves the alpha channel verbatim on every pixel, skips transformation when
/// `severity <= 0.0`, and leaves malformed buffers whose length is not a multiple of 4
/// completely untouched. For strict error reporting, prefer [`try_simulate_cvd_rgba_buffer`].
pub fn simulate_cvd_rgba_buffer(rgba: &mut [u8], cvd: CvdType, severity: f64) {
    if !severity.is_finite() || severity <= 0.0 || !rgba.len().is_multiple_of(4) {
        return;
    }
    let m = cvd_linear_matrix(cvd, severity);
    let lut = srgb_u8_lut();
    for px in rgba.as_chunks_mut::<4>().0 {
        if px[3] == 0 {
            continue;
        }
        let out = apply_matrix_u8([px[0], px[1], px[2]], &m, &lut);
        px[0] = out[0];
        px[1] = out[1];
        px[2] = out[2];
    }
}

/// Checked variant of [`simulate_cvd_rgba_buffer`] that validates `severity` and requires
/// `rgba.len() % 4 == 0` before modifying any byte.
pub fn try_simulate_cvd_rgba_buffer(
    rgba: &mut [u8],
    cvd: CvdType,
    severity: f64,
) -> Result<(), String> {
    let s = validate_severity(severity)?;
    if !rgba.len().is_multiple_of(4) {
        return Err(format!(
            "RGBA buffer length ({}) must be a multiple of 4",
            rgba.len()
        ));
    }
    simulate_cvd_rgba_buffer(rgba, cvd, s);
    Ok(())
}

/// Simulate `cvd` on any Plotato color string (hex, CSS4/XKCD named color, or `C0`..`C9`)
/// and return the simulated hex string (`#rrggbb` or `#rrggbbaa` when translucent).
///
/// Returns `None` if `color` cannot be parsed. For strict severity validation, prefer
/// [`try_simulate_cvd_hex`].
pub fn simulate_cvd_hex(color: &str, cvd: CvdType, severity: f64) -> Option<String> {
    let parsed = parse_color(color).ok()?;
    let [r, g, b, a] = parsed.to_rgba8();
    let [sr, sg, sb] = simulate_cvd_rgb([r, g, b], cvd, severity);
    Some(Color::from_rgba8(sr, sg, sb, a).to_hex())
}

/// Checked variant of [`simulate_cvd_hex`] that rejects invalid colors and invalid `severity`.
pub fn try_simulate_cvd_hex(color: &str, cvd: CvdType, severity: f64) -> Result<String, String> {
    let s = validate_severity(severity)?;
    let parsed = parse_color(color).map_err(|e| e.to_string())?;
    let [r, g, b, a] = parsed.to_rgba8();
    let [sr, sg, sb] = simulate_cvd_rgb([r, g, b], cvd, s);
    Ok(Color::from_rgba8(sr, sg, sb, a).to_hex())
}

/// Exact WCAG 2.1 contrast ratio `(L1 + 0.05) / (L2 + 0.05)` in `[1.0, 21.0]` for continuous
/// sRGB `[0.0, 1.0]` triplets.
#[inline]
pub fn wcag_contrast_ratio_f64(fg: [f64; 3], bg: [f64; 3]) -> f64 {
    #[inline]
    fn rel_lum(rgb: [f64; 3]) -> f64 {
        0.2126 * srgb_to_linear(rgb[0])
            + 0.7152 * srgb_to_linear(rgb[1])
            + 0.0722 * srgb_to_linear(rgb[2])
    }
    let l1 = rel_lum(fg);
    let l2 = rel_lum(bg);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (hi + 0.05) / (lo + 0.05)
}

/// Exact WCAG 2.1 contrast ratio `(L1 + 0.05) / (L2 + 0.05)` in `[1.0, 21.0]` for opaque
/// sRGB `[r, g, b]` (`0..=255`) colors.
pub fn wcag_contrast_ratio(fg: [u8; 3], bg: [u8; 3]) -> f64 {
    wcag_contrast_ratio_f64(
        [
            fg[0] as f64 / 255.0,
            fg[1] as f64 / 255.0,
            fg[2] as f64 / 255.0,
        ],
        [
            bg[0] as f64 / 255.0,
            bg[1] as f64 / 255.0,
            bg[2] as f64 / 255.0,
        ],
    )
}

/// Exact WCAG 2.1 contrast ratio for a possibly semi-transparent foreground `fg` (`[r, g, b, a]`
/// in `[0.0, 1.0]`) composited over `bg` (`[r, g, b, a]` in `[0.0, 1.0]`; if `bg` is translucent,
/// it is first composited over white paper `[1.0, 1.0, 1.0]`).
pub fn wcag_contrast_ratio_rgba_f64(fg: [f64; 4], bg: [f64; 4]) -> f64 {
    let ba = bg[3].clamp(0.0, 1.0);
    let bg_eff = [
        bg[0].clamp(0.0, 1.0) * ba + (1.0 - ba),
        bg[1].clamp(0.0, 1.0) * ba + (1.0 - ba),
        bg[2].clamp(0.0, 1.0) * ba + (1.0 - ba),
    ];
    let fa = fg[3].clamp(0.0, 1.0);
    let fg_eff = [
        fg[0].clamp(0.0, 1.0) * fa + bg_eff[0] * (1.0 - fa),
        fg[1].clamp(0.0, 1.0) * fa + bg_eff[1] * (1.0 - fa),
        fg[2].clamp(0.0, 1.0) * fa + bg_eff[2] * (1.0 - fa),
    ];
    wcag_contrast_ratio_f64(fg_eff, bg_eff)
}

/// Convert sRGB `[r, g, b]` to CIE D65 `L*a*b*`.
pub fn rgb_to_lab(rgb: [u8; 3]) -> [f64; 3] {
    let r = srgb_to_linear(rgb[0] as f64 / 255.0);
    let g = srgb_to_linear(rgb[1] as f64 / 255.0);
    let b = srgb_to_linear(rgb[2] as f64 / 255.0);

    // sRGB -> CIE XYZ (D65, 2-degree standard observer)
    let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = 0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b;

    // D65 reference white
    const XN: f64 = 0.950_47;
    const YN: f64 = 1.000_00;
    const ZN: f64 = 1.088_83;
    const EPSILON: f64 = 216.0 / 24_389.0;
    const KAPPA: f64 = 24_389.0 / 27.0;

    #[inline]
    fn f(t: f64) -> f64 {
        if t > EPSILON {
            t.cbrt()
        } else {
            (KAPPA * t + 16.0) / 116.0
        }
    }

    let fx = f(x / XN);
    let fy = f(y / YN);
    let fz = f(z / ZN);

    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Exact CIEDE2000 perceptual color difference ($\Delta E^*_{00}$) between two CIE `L*a*b*`
/// triplets with standard parametric weights $k_L = k_C = k_H = 1$ (Sharma, Wu & Dalal 2005).
pub fn ciede2000(lab1: [f64; 3], lab2: [f64; 3]) -> f64 {
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);

    let c1 = a1.hypot(b1);
    let c2 = a2.hypot(b2);
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = c_bar.powi(7);
    const POW25_7: f64 = 6_103_515_625.0; // 25^7
    let g = 0.5 * (1.0 - (c_bar7 / (c_bar7 + POW25_7)).sqrt());

    let a1_p = (1.0 + g) * a1;
    let a2_p = (1.0 + g) * a2;
    let c1_p = a1_p.hypot(b1);
    let c2_p = a2_p.hypot(b2);

    #[inline]
    fn hp_deg(a_p: f64, b: f64) -> f64 {
        if a_p == 0.0 && b == 0.0 {
            0.0
        } else {
            let deg = b.atan2(a_p).to_degrees();
            if deg < 0.0 { deg + 360.0 } else { deg }
        }
    }

    let h1_p = hp_deg(a1_p, b1);
    let h2_p = hp_deg(a2_p, b2);

    let dl_p = l2 - l1;
    let dc_p = c2_p - c1_p;

    let dh_p = if c1_p * c2_p == 0.0 {
        0.0
    } else {
        let diff = h2_p - h1_p;
        if diff.abs() <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        }
    };

    let d_big_h_p = 2.0 * (c1_p * c2_p).sqrt() * (0.5 * dh_p).to_radians().sin();

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1_p + c2_p);

    let h_bar_p = if c1_p * c2_p == 0.0 {
        h1_p + h2_p
    } else if (h1_p - h2_p).abs() <= 180.0 {
        0.5 * (h1_p + h2_p)
    } else if h1_p + h2_p < 360.0 {
        0.5 * (h1_p + h2_p + 360.0)
    } else {
        0.5 * (h1_p + h2_p - 360.0)
    };

    let t = 1.0 - 0.17 * (h_bar_p - 30.0).to_radians().cos()
        + 0.24 * (2.0 * h_bar_p).to_radians().cos()
        + 0.32 * (3.0 * h_bar_p + 6.0).to_radians().cos()
        - 0.20 * (4.0 * h_bar_p - 63.0).to_radians().cos();

    let d_theta = 30.0 * (-(((h_bar_p - 275.0) / 25.0).powi(2))).exp();
    let c_bar_p7 = c_bar_p.powi(7);
    let r_c = 2.0 * (c_bar_p7 / (c_bar_p7 + POW25_7)).sqrt();

    let l_diff = l_bar_p - 50.0;
    let l_diff2 = l_diff * l_diff;
    let s_l = 1.0 + (0.015 * l_diff2) / (20.0 + l_diff2).sqrt();
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -(2.0 * d_theta).to_radians().sin() * r_c;

    let dl_term = dl_p / s_l;
    let dc_term = dc_p / s_c;
    let dh_term = d_big_h_p / s_h;

    (dl_term * dl_term + dc_term * dc_term + dh_term * dh_term + r_t * dc_term * dh_term)
        .max(0.0)
        .sqrt()
}

/// Perceptual color difference between two sRGB colors using exact **CIEDE2000** ($\Delta E^*_{00}$).
///
/// Interpretation of $\Delta E^*_{00}$ units:
/// - `< 1.0`: imperceptible difference (below 1 JND)
/// - `2.0 – 5.0`: closely similar colors, easily confused in plots
/// - `>= 10.0 – 12.0`: clearly distinguishable categorical series colors
pub fn perceptual_delta_e(a: [u8; 3], b: [u8; 3]) -> f64 {
    if a == b {
        return 0.0;
    }
    ciede2000(rgb_to_lab(a), rgb_to_lab(b))
}

/// Check all unordered pairs `(i, j)` in `colors` for perceptual collapse under `cvd`
/// at `severity`.
///
/// Only reports pairs that are distinguishable in normal vision (`normal_delta_e >= min_delta_e`)
/// yet fall below `min_delta_e` under CVD simulation (`simulated_delta_e < min_delta_e`).
pub fn check_palette_cvd(
    colors: &[[u8; 3]],
    cvd: CvdType,
    severity: f64,
    min_delta_e: f64,
) -> Vec<CvdPairConflict> {
    if colors.len() < 2 || !min_delta_e.is_finite() || min_delta_e <= 0.0 {
        return Vec::new();
    }
    let normal_labs: Vec<[f64; 3]> = colors.iter().map(|&c| rgb_to_lab(c)).collect();
    let sim_labs: Vec<[f64; 3]> = colors
        .iter()
        .map(|&c| rgb_to_lab(simulate_cvd_rgb(c, cvd, severity)))
        .collect();

    let mut conflicts = Vec::new();
    for i in 0..colors.len() {
        for j in (i + 1)..colors.len() {
            let normal_de = ciede2000(normal_labs[i], normal_labs[j]);
            if normal_de < min_delta_e {
                continue;
            }
            let sim_de = ciede2000(sim_labs[i], sim_labs[j]);
            if sim_de < min_delta_e {
                conflicts.push(CvdPairConflict {
                    i,
                    j,
                    normal_delta_e: normal_de,
                    simulated_delta_e: sim_de,
                });
            }
        }
    }
    conflicts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ColorCycle;

    #[test]
    fn cvd_type_parsing_and_c_int_roundtrip() {
        assert_eq!(
            "protanopia".parse::<CvdType>().unwrap(),
            CvdType::Protanopia
        );
        assert_eq!("protan".parse::<CvdType>().unwrap(), CvdType::Protanopia);
        assert_eq!(
            "DEUTERANOPIA".parse::<CvdType>().unwrap(),
            CvdType::Deuteranopia
        );
        assert_eq!("deutan".parse::<CvdType>().unwrap(), CvdType::Deuteranopia);
        assert_eq!(
            "tritanopia".parse::<CvdType>().unwrap(),
            CvdType::Tritanopia
        );
        assert_eq!("tritan".parse::<CvdType>().unwrap(), CvdType::Tritanopia);
        assert_eq!(
            "achromatopsia".parse::<CvdType>().unwrap(),
            CvdType::Achromatopsia
        );
        assert_eq!(
            "grayscale".parse::<CvdType>().unwrap(),
            CvdType::Achromatopsia
        );
        assert_eq!(
            "greyscale".parse::<CvdType>().unwrap(),
            CvdType::Achromatopsia
        );
        assert!("unknown_cvd".parse::<CvdType>().is_err());

        for &cvd in CvdType::all() {
            assert_eq!(CvdType::from_c_int(cvd.to_c_int()), Some(cvd));
        }
        assert_eq!(CvdType::from_c_int(-1), None);
        assert_eq!(CvdType::from_c_int(4), None);
    }

    #[test]
    fn machado_2009_intermediate_50_percent_and_interpolation_match_published_tables() {
        assert_eq!(
            simulate_cvd_rgb([255, 0, 0], CvdType::Protanopia, 0.5),
            [180, 86, 0]
        );
        assert_eq!(
            simulate_cvd_rgb([255, 0, 0], CvdType::Deuteranopia, 0.5),
            [195, 118, 0]
        );
        assert_eq!(
            simulate_cvd_rgb([255, 0, 0], CvdType::Tritanopia, 0.5),
            [255, 0, 19]
        );

        // Linear interpolation between 0.5 and 0.6 deuteranomaly at 0.531
        let m531 = cvd_linear_matrix(CvdType::Deuteranopia, 0.531);
        let expected_00 = 0.69 * MACHADO_DEUTAN[5][0][0] + 0.31 * MACHADO_DEUTAN[6][0][0];
        assert!((m531[0][0] - expected_00).abs() < 1e-12);
    }

    #[test]
    fn severity_zero_is_exact_identity_for_all_cvd_types() {
        let samples = [
            [0, 0, 0],
            [255, 255, 255],
            [220, 30, 30],
            [30, 160, 40],
            [0, 114, 178],
            [230, 159, 0],
            [204, 121, 167],
            [12, 128, 243],
        ];
        for &cvd in CvdType::all() {
            for &rgb in &samples {
                assert_eq!(
                    simulate_cvd_rgb(rgb, cvd, 0.0),
                    rgb,
                    "severity 0.0 should be exact identity for {cvd:?} on {rgb:?}"
                );
            }
            let f = [0.123, 0.456, 0.789];
            assert_eq!(simulate_cvd_rgb_f64(f, cvd, 0.0), f);
        }
    }

    #[test]
    fn black_white_and_all_256_neutral_grays_are_invariant() {
        for &cvd in CvdType::all() {
            for step in 0..=10 {
                let sev = step as f64 / 10.0;
                for g in 0u8..=255 {
                    let sim = simulate_cvd_rgb([g, g, g], cvd, sev);
                    assert_eq!(
                        sim,
                        [g, g, g],
                        "neutral gray [{g},{g},{g}] drifted to {sim:?} under {cvd:?}@{sev}"
                    );
                }
            }
        }
    }

    #[test]
    fn red_green_collapses_while_okabe_ito_stays_separable() {
        let red = [220, 30, 30];
        let green = [30, 160, 40];
        let normal_de = perceptual_delta_e(red, green);
        assert!(
            normal_de > 40.0,
            "red vs green normal ΔE*00 should be large, got {normal_de:.2}"
        );

        let sim_r_p = simulate_cvd_rgb(red, CvdType::Protanopia, 1.0);
        let sim_g_p = simulate_cvd_rgb(green, CvdType::Protanopia, 1.0);
        let sim_de_p = perceptual_delta_e(sim_r_p, sim_g_p);
        assert!(
            sim_de_p < normal_de * 0.4,
            "red vs green should collapse strongly under Protanopia: normal={normal_de:.2}, protan={sim_de_p:.2}"
        );

        let sim_r_d = simulate_cvd_rgb(red, CvdType::Deuteranopia, 1.0);
        let sim_g_d = simulate_cvd_rgb(green, CvdType::Deuteranopia, 1.0);
        let sim_de_d = perceptual_delta_e(sim_r_d, sim_g_d);
        assert!(
            sim_de_d < 10.0,
            "red vs green should collapse under Deuteranopia, got sim ΔE*00 = {sim_de_d:.2}"
        );
        assert_eq!(
            check_palette_cvd(&[red, green], CvdType::Deuteranopia, 1.0, 12.0).len(),
            1
        );

        let iso_red = [210, 50, 50];
        let iso_green = [105, 115, 40];
        assert!(perceptual_delta_e(iso_red, iso_green) > 40.0);
        for cvd in [CvdType::Protanopia, CvdType::Deuteranopia] {
            let conflicts = check_palette_cvd(&[iso_red, iso_green], cvd, 1.0, 12.0);
            assert_eq!(
                conflicts.len(),
                1,
                "matched-luminance red/green should conflict under {cvd:?}"
            );
        }

        let cb_cycle = ColorCycle::colorblind();
        let cb_rgbs: Vec<[u8; 3]> = cb_cycle
            .colors
            .iter()
            .map(|c| {
                let [r, g, b, _] = c.to_rgba8();
                [r, g, b]
            })
            .collect();
        for &cvd in CvdType::dichromatic() {
            let conflicts = check_palette_cvd(&cb_rgbs, cvd, 1.0, 12.0);
            assert!(
                conflicts.is_empty(),
                "Plotato colorblind cycle should pass {cvd:?} at min_delta_e=12.0, got {conflicts:?}"
            );
        }

        let oi_7 = [
            [0, 114, 178],
            [230, 159, 0],
            [0, 158, 115],
            [204, 121, 167],
            [86, 180, 233],
            [213, 94, 0],
            [240, 228, 66],
        ];
        for &cvd in CvdType::dichromatic() {
            let conflicts = check_palette_cvd(&oi_7, cvd, 1.0, 11.0);
            assert!(
                conflicts.is_empty(),
                "Okabe-Ito 7-color palette should pass {cvd:?} at min_delta_e=11.0, got {conflicts:?}"
            );
        }
    }

    #[test]
    fn wcag_contrast_bounds_symmetry_and_alpha_compositing() {
        let bw = wcag_contrast_ratio([0, 0, 0], [255, 255, 255]);
        assert!((bw - 21.0).abs() < 1e-12);
        let wb = wcag_contrast_ratio([255, 255, 255], [0, 0, 0]);
        assert!((wb - 21.0).abs() < 1e-12);
        assert!((wcag_contrast_ratio([123, 45, 67], [123, 45, 67]) - 1.0).abs() < 1e-12);

        let a = [43, 91, 132];
        let b = [245, 245, 245];
        assert!((wcag_contrast_ratio(a, b) - wcag_contrast_ratio(b, a)).abs() < 1e-12);

        // Alpha compositing: transparent black on white -> 1.0; alpha 128/255 black on white -> #7f7f7f (~4.0041)
        let trans = wcag_contrast_ratio_rgba_f64([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]);
        assert!((trans - 1.0).abs() < 1e-12);
        let semi =
            wcag_contrast_ratio_rgba_f64([0.0, 0.0, 0.0, 128.0 / 255.0], [1.0, 1.0, 1.0, 1.0]);
        let expected_semi = wcag_contrast_ratio([127, 127, 127], [255, 255, 255]);
        assert!((semi - expected_semi).abs() < 1e-12);
    }

    #[test]
    fn ciede2000_matches_sharma_2005_reference_pairs() {
        let de1 = ciede2000([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485]);
        assert!((de1 - 2.0425).abs() < 1e-4, "expected 2.0425, got {de1}");

        let de7 = ciede2000([50.0, 2.5, 0.0], [73.0, 25.0, -18.0]);
        assert!((de7 - 27.1492).abs() < 1e-4, "expected 27.1492, got {de7}");

        let de17 = ciede2000([50.0, 0.0, 0.0], [50.0, -1.0, 2.0]);
        assert!((de17 - 2.3669).abs() < 1e-4, "expected 2.3669, got {de17}");
    }

    #[test]
    fn rgba_buffer_hex_and_checked_helpers_validate_inputs() {
        let mut buf = vec![
            220, 30, 30, 255, // opaque red
            30, 160, 40, 128, // semi-transparent green
            10, 20, 30, 0, // fully transparent
        ];
        try_simulate_cvd_rgba_buffer(&mut buf, CvdType::Deuteranopia, 1.0).unwrap();
        let sim_r = simulate_cvd_rgb([220, 30, 30], CvdType::Deuteranopia, 1.0);
        let sim_g = simulate_cvd_rgb([30, 160, 40], CvdType::Deuteranopia, 1.0);
        assert_eq!(&buf[0..4], &[sim_r[0], sim_r[1], sim_r[2], 255]);
        assert_eq!(&buf[4..8], &[sim_g[0], sim_g[1], sim_g[2], 128]);
        assert_eq!(&buf[8..12], &[10, 20, 30, 0]);

        // Malformed non-multiple-of-4 buffer is rejected without partial mutation
        let orig_odd = vec![255, 0, 0, 255, 255, 0, 0];
        let mut odd = orig_odd.clone();
        assert!(try_simulate_cvd_rgba_buffer(&mut odd, CvdType::Protanopia, 1.0).is_err());
        assert_eq!(odd, orig_odd);
        simulate_cvd_rgba_buffer(&mut odd, CvdType::Protanopia, 1.0);
        assert_eq!(odd, orig_odd);

        // Checked helpers reject invalid severity
        for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(try_simulate_cvd_rgb([255, 0, 0], CvdType::Protanopia, bad).is_err());
            assert!(try_simulate_cvd_rgb_f64([1.0, 0.0, 0.0], CvdType::Protanopia, bad).is_err());
            assert!(try_simulate_cvd_hex("#ff0000", CvdType::Protanopia, bad).is_err());
        }
        assert!(try_simulate_cvd_hex("not_a_color", CvdType::Protanopia, 1.0).is_err());
        assert!(try_simulate_cvd_rgb_f64([1.2, 0.0, 0.0], CvdType::Protanopia, 0.5).is_err());

        let hex_sim = simulate_cvd_hex("#dc1e1e", CvdType::Protanopia, 1.0).unwrap();
        assert!(hex_sim.starts_with('#') && hex_sim.len() == 7);
        let hex_alpha = simulate_cvd_hex("#dc1e1e80", CvdType::Protanopia, 1.0).unwrap();
        assert!(hex_alpha.ends_with("80") && hex_alpha.len() == 9);
        assert!(simulate_cvd_hex("not_a_color", CvdType::Protanopia, 1.0).is_none());
    }
}
