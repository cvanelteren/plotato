//! Pure-Rust electrochemistry and chemical kinetics plotting primitives.
//!
//! All primitives emit standard [`SeriesSpec`], [`PatchSpec`], [`AnnotationSpec`],
//! and [`SecondaryAxisSpec`] nodes into [`AxesSpec`] so SVG, CPU PNG, WGPU, PDF,
//! Typst, and interactive HTML render identically:
//! - [`apply_cyclic_voltammetry`] — Cyclic voltammetry ($I$ vs $E$) hysteresis loop
//!   with normalized arc-length directional scan arrows along forward and reverse
//!   sweeps, automatic anodic/cathodic peak detection ($E_{\mathrm{pa}}, I_{\mathrm{pa}}$
//!   and $E_{\mathrm{pc}}, I_{\mathrm{pc}}$), $\Delta E_{\mathrm{p}}$ and $E_{1/2}$
//!   annotations, and **IUPAC** vs **US** convention support.
//! - [`apply_nyquist`] — Electrochemical impedance spectroscopy (EIS) Nyquist plot
//!   ($-Z''$ vs $Z'$) with forced equal aspect ratio (`aspect = 1.0`), crisp curve +
//!   markers, decade-spaced frequency callout labels, and optional Randles semicircle
//!   fit overlay ($R_{\mathrm{s}}, R_{\mathrm{ct}}, C_{\mathrm{dl}}$).
//! - [`apply_bode_magnitude`] and [`apply_bode_phase`] — EIS Bode magnitude
//!   ($|Z|$ vs $f$, log-log) and phase angle ($-\phi$ vs $f$, semi-log) helpers.
//! - [`apply_arrhenius`] — Arrhenius ($\ln k$ or $\log_{10} k$ vs $1000/T$) and
//!   Eyring ($\ln(k/T)$ vs $1000/T$) kinetics plots with exact OLS regression,
//!   activation energy $E_{\mathrm{a}}$ (kJ/mol) and pre-exponential factor $A$
//!   (or $\Delta H^{\ddagger}, \Delta S^{\ddagger}$), Student-$t$ confidence band,
//!   $R^2$ summary badge, and top-axis temperature ($^{\circ}$C) tick positions.

use super::{
    format_trimmed, interp_polyline, make_annotation, make_arrow, make_badge_annotation,
    make_fill_between, make_hline, make_line_series, make_marker_line_series, make_scatter_series,
    median_in_place, ols_linear_fit, sanitize_positive, set_unit_label, srgb_hex,
    trimmed_non_empty, validate_non_negative_finite, validate_positive_finite, validate_same_len,
};
use crate::CoreError;
use crate::scale::{ScaleKind, scale_forward, scale_inverse};
use crate::spec::{AxesSpec, PatchSpec, SecondaryAxisSpec, Side};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, FontWeight, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme};
use serde::{Deserialize, Serialize};
use std::f64::consts::{LN_10, PI};

mod arrhenius;
mod impedance;
mod voltammetry;

pub use arrhenius::*;
pub use impedance::*;
pub use voltammetry::*;

// ===========================================================================
// Physical Constants (Exact 2019 SI / CODATA)
// ===========================================================================

/// Ideal gas constant $R$ in J/(mol K) (exact 2019 SI definition).
pub const GAS_CONSTANT_R: f64 = 8.314_462_618_153_24;

/// Boltzmann constant $k_{\mathrm{B}}$ in J/K (exact 2019 SI definition).
pub const BOLTZMANN_KB: f64 = 1.380_649e-23;

/// Planck constant $h$ in J s (exact 2019 SI definition).
pub const PLANCK_H: f64 = 6.626_070_15e-34;

/// Zero Celsius in Kelvin ($0\,^{\circ}\mathrm{C} = 273.15\,\mathrm{K}$).
pub const KELVIN_OFFSET: f64 = 273.15;

// Accent palette matching Plotato's restrained scientific aesthetic.
const ANODIC_ACCENT_LIGHT: Color = srgb_hex(0xc4, 0x3e, 0x2b);

const ANODIC_ACCENT_DARK: Color = srgb_hex(0xeb, 0x6f, 0x5c);

const CATHODIC_ACCENT_LIGHT: Color = srgb_hex(0x1f, 0x6f, 0xa8);

const CATHODIC_ACCENT_DARK: Color = srgb_hex(0x56, 0xab, 0xe2);

const FIT_ACCENT_LIGHT: Color = srgb_hex(0xd9, 0x5f, 0x2b);

const FIT_ACCENT_DARK: Color = srgb_hex(0xf0, 0x8a, 0x4b);

// ===========================================================================
// Electrochemistry-Specific Formatting and Statistical Helpers
// ===========================================================================

/// Format a positive physical frequency in Hz with SI prefix (`MHz`, `kHz`, `Hz`, `mHz`, `uHz`).
pub fn format_frequency_hz(freq_hz: f64) -> String {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return String::new();
    }
    let (scaled, unit) = if freq_hz >= 1e6 - 1e-6 {
        (freq_hz / 1e6, "MHz")
    } else if freq_hz >= 1e3 - 1e-9 {
        (freq_hz / 1e3, "kHz")
    } else if freq_hz >= 0.0999 {
        (freq_hz, "Hz")
    } else if freq_hz >= 1e-3 - 1e-12 {
        (freq_hz * 1e3, "mHz")
    } else {
        (freq_hz * 1e6, "$\\mu$Hz")
    };
    let decimals = if scaled >= 100.0 {
        0
    } else if scaled >= 10.0 {
        1
    } else {
        2
    };
    format!("{} {}", format_trimmed(scaled, decimals), unit)
}

/// Format a positive magnitude from its base-10 logarithm in scientific mathtext notation
/// (e.g. `log10_abs = 9.0969...` -> `1.25 \times 10^{9}`), avoiding `f64` overflow/underflow
/// when exponentiating very large or very small intercepts.
fn format_sci_from_log10(log10_abs: f64, negative: bool) -> String {
    if log10_abs.is_nan() {
        return "\\mathrm{NaN}".to_string();
    }
    if log10_abs.is_infinite() {
        return if log10_abs.is_sign_positive() {
            if negative {
                "-\\infty".to_string()
            } else {
                "\\infty".to_string()
            }
        } else {
            "0".to_string()
        };
    }
    let sign = if negative { "-" } else { "" };
    let mut exp = log10_abs.floor();
    let frac = log10_abs - exp;
    let mut mant = 10.0_f64.powf(frac);
    // Guard against mantissa >= 9.995 rounding to 10.00 under {:.2}.
    if (mant * 100.0).round() >= 1000.0 {
        mant /= 10.0;
        exp += 1.0;
    }
    if (-2.0..=3.0).contains(&exp) {
        let abs = 10.0_f64.powf(log10_abs);
        format!("{sign}{}", format_trimmed(abs, 3))
    } else {
        format!("{sign}{mant:.2} \\times 10^{{{exp:.0}}}")
    }
}

/// Format a real number in scientific mathtext notation (e.g. `1.25 \times 10^{9}`).
fn format_sci_mathtext(val: f64) -> String {
    if val.is_nan() {
        return "\\mathrm{NaN}".to_string();
    }
    if val.is_infinite() {
        return if val.is_sign_positive() {
            "\\infty".to_string()
        } else {
            "-\\infty".to_string()
        };
    }
    if val == 0.0 {
        return "0".to_string();
    }
    format_sci_from_log10(val.abs().log10(), val < 0.0)
}

/// Lanczos approximation for $\ln \Gamma(z)$ ($z > 0$), accurate to ~15 significant digits.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        return PI.ln() - (PI * z).sin().ln() - ln_gamma(1.0 - z);
    }
    let zm1 = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (zm1 + i as f64);
    }
    let t = zm1 + 7.5;
    0.5 * (2.0 * PI).ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

/// Continued fraction evaluation for regularized incomplete beta function $I_x(a, b)$.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 3e-14;
    const FPMIN: f64 = 1e-300;

    let (qab, qap, qam) = (a + b, a + 1.0, a - 1.0);
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    let mut lentz_step = |aa: f64| -> f64 {
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        del
    };

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        lentz_step(mf * (b - mf) * x / ((qam + m2) * (a + m2)));
        let del = lentz_step(-(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2)));
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularized incomplete beta function $I_x(a, b)$ for $0 \le x \le 1$, $a > 0, b > 0$.
fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Exact two-sided Student-$t$ critical value $t_{1-\alpha/2, \nu}$ for confidence level
/// `confidence` in `(0, 1)` and degrees of freedom `df >= 1`.
pub fn student_t_critical(confidence: f64, df: usize) -> f64 {
    if df == 0 || !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return 1.959_963_984_540_054;
    }
    let alpha = 1.0 - confidence;
    let a = 0.5 * df as f64;
    let b = 0.5;
    // Solve I_x(df/2, 1/2) = alpha for x = df / (df + t^2) in (0, 1).
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let val = regularized_incomplete_beta(mid, a, b);
        if val < alpha {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= 1e-14 {
            break;
        }
    }
    let x = 0.5 * (lo + hi);
    if x <= 0.0 {
        return f64::INFINITY;
    }
    ((df as f64) * (1.0 - x) / x).sqrt()
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests;
