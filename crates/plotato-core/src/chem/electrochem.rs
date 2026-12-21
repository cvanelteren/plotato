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
// 1. Cyclic Voltammetry (CV)
// ===========================================================================

/// Plotting convention for cyclic voltammetry ([`apply_cyclic_voltammetry`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CvConvention {
    /// **IUPAC convention** (default): positive potential to the right (`invert_x = false`),
    /// oxidative / anodic current plotted positive upward (`invert_y = false`; input current
    /// values are negated on display when `cathodic_positive = true`).
    #[default]
    Iupac,
    /// **US (polarographic) convention**: negative potential to the right (`invert_x = true`),
    /// reductive / cathodic current plotted positive upward (`invert_y = false`; IUPAC-signed
    /// input current values are negated on display so cathodic current is positive upward and
    /// anodic current is negative downward).
    Us,
}

impl CvConvention {
    /// Parse a CV convention from a user-friendly string (`"iupac"` or `"us"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "iupac" | "european" | "eu" => Ok(Self::Iupac),
            "us" | "usa" | "polarographic" | "american" => Ok(Self::Us),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid CV convention {other:?}; expected 'iupac' or 'us'"
            ))),
        }
    }
}

/// Detected electrochemical peak on a cyclic voltammogram.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CvPeak {
    /// Peak potential ($E_{\mathrm{pa}}$ or $E_{\mathrm{pc}}$).
    pub potential: f64,
    /// Peak current ($I_{\mathrm{pa}}$ or $I_{\mathrm{pc}}$) in the input `current` array's
    /// sign convention (before any display sign negation applied for `CvConvention::Us` or
    /// `cathodic_positive`).
    pub current: f64,
    /// Index of the peak sample in the input arrays.
    pub index: usize,
}

/// Configuration for [`apply_cyclic_voltammetry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CyclicVoltammetryConfig {
    /// Axes convention (`Iupac` or `Us`, default [`CvConvention::Iupac`]).
    pub convention: CvConvention,
    /// Set to `true` only if the input `current` array already uses positive values for
    /// cathodic (reductive) current; default `false` assumes IUPAC-signed data
    /// (anodic/oxidative positive, cathodic/reductive negative).
    pub cathodic_positive: bool,
    /// Trace line and arrow color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.8`).
    pub linewidth: f64,
    /// Line opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the voltammogram trace.
    pub label: Option<String>,
    /// Number of evenly spaced directional scan arrows placed on each sweep
    /// (forward and reverse; default `2`).
    pub n_arrows_per_sweep: usize,
    /// Optional explicit normalized arc-length fractions in `(0.0, 1.0)` per sweep,
    /// overriding `n_arrows_per_sweep`.
    pub arrow_positions: Option<Vec<f64>>,
    /// Directional arrowhead size in pt (default `7.0`).
    pub arrow_size: f64,
    /// Detect and annotate anodic/cathodic peaks ($E_{\mathrm{pa}}, I_{\mathrm{pa}}$ and
    /// $E_{\mathrm{pc}}, I_{\mathrm{pc}}$) plus $\Delta E_{\mathrm{p}}$ and $E_{1/2}$
    /// (default `true`).
    pub annotate_peaks: bool,
    /// Draw a subtle dashed vertical line at $E_{1/2}$ when both peaks are detected
    /// (default `true`).
    pub show_e_half: bool,
    /// Draw a subtle horizontal zero-current baseline at $I = 0$ (default `true`).
    pub show_zero_line: bool,
    /// Show the summary badge with $\Delta E_{\mathrm{p}}$ and $E_{1/2}$ (default `true`).
    pub show_summary_badge: bool,
    /// Potential unit used in default axis label and annotations (default `"V"`).
    pub potential_unit: String,
    /// Current unit used in default axis label (default `"mA"`).
    pub current_unit: String,
    /// Optional reference electrode string appended to the default potential label
    /// (e.g. `Some("vs. Ag/AgCl")` -> `"Potential ($E$, V vs. Ag/AgCl)"`).
    pub reference_electrode: Option<String>,
    /// Font size in pt for peak callout labels and summary badge (default `8.0`).
    pub label_fontsize: f64,
    /// Optional base z-order.
    pub zorder: Option<i32>,
}

impl Default for CyclicVoltammetryConfig {
    fn default() -> Self {
        Self {
            convention: CvConvention::Iupac,
            cathodic_positive: false,
            color: None,
            linewidth: 1.8,
            alpha: 0.95,
            label: None,
            n_arrows_per_sweep: 2,
            arrow_positions: None,
            arrow_size: 7.0,
            annotate_peaks: true,
            show_e_half: true,
            show_zero_line: true,
            show_summary_badge: true,
            potential_unit: "V".to_string(),
            current_unit: "mA".to_string(),
            reference_electrode: None,
            label_fontsize: 8.0,
            zorder: None,
        }
    }
}

/// Summary metrics returned by [`apply_cyclic_voltammetry`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CyclicVoltammetryResult {
    /// Detected anodic (oxidative) peak $(E_{\mathrm{pa}}, I_{\mathrm{pa}})$.
    pub anodic_peak: Option<CvPeak>,
    /// Detected cathodic (reductive) peak $(E_{\mathrm{pc}}, I_{\mathrm{pc}})$.
    pub cathodic_peak: Option<CvPeak>,
    /// Peak-to-peak separation $\Delta E_{\mathrm{p}} = |E_{\mathrm{pa}} - E_{\mathrm{pc}}|$.
    pub delta_ep: Option<f64>,
    /// Half-wave (formal) potential $E_{1/2} = \frac{1}{2}(E_{\mathrm{pa}} + E_{\mathrm{pc}})$.
    pub e_half: Option<f64>,
    /// Peak current magnitude ratio $|I_{\mathrm{pa}} / I_{\mathrm{pc}}|$ (when $I_{\mathrm{pc}} \ne 0$).
    pub peak_current_ratio: Option<f64>,
    /// Number of directional scan arrowheads emitted.
    pub arrows_emitted: usize,
    /// Convention applied to the axes.
    pub convention: CvConvention,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SweepDir {
    /// Potential increasing ($\mathrm{d}E > 0$, oxidative scan).
    Oxidative,
    /// Potential decreasing ($\mathrm{d}E < 0$, reductive scan).
    Reductive,
}

struct CvSweep {
    dir: SweepDir,
    indices: Vec<usize>,
}

/// Split a contiguous slice of finite sample indices into forward/reverse sweeps
/// using hysteresis-protected potential reversal detection so tiny measurement noise
/// does not fragment the sweeps.
fn split_cv_sweeps(potential: &[f64], finite_run: &[usize], reversal_tol: f64) -> Vec<CvSweep> {
    if finite_run.len() < 2 {
        return Vec::new();
    }

    let mut sweeps: Vec<CvSweep> = Vec::new();
    let mut start_pos = 0usize;

    while start_pos + 1 < finite_run.len() {
        // Determine initial direction from the first meaningful displacement.
        let e0 = potential[finite_run[start_pos]];
        let mut dir: Option<SweepDir> = None;
        let mut pos = start_pos + 1;
        while pos < finite_run.len() {
            let de = potential[finite_run[pos]] - e0;
            if de.abs() > reversal_tol {
                dir = Some(if de > 0.0 {
                    SweepDir::Oxidative
                } else {
                    SweepDir::Reductive
                });
                break;
            }
            pos += 1;
        }
        let Some(cur_dir) = dir else {
            // Remaining segment has no change beyond reversal_tol; take net direction.
            let last_e = potential[finite_run[finite_run.len() - 1]];
            let fallback_dir = if last_e >= e0 {
                SweepDir::Oxidative
            } else {
                SweepDir::Reductive
            };
            sweeps.push(CvSweep {
                dir: fallback_dir,
                indices: finite_run[start_pos..].to_vec(),
            });
            break;
        };

        let dir_sign = match cur_dir {
            SweepDir::Oxidative => 1.0,
            SweepDir::Reductive => -1.0,
        };
        let mut ext_pos = start_pos;
        let mut ext_val = dir_sign * e0;
        let mut split_at: Option<usize> = None;

        for p in (start_pos + 1)..finite_run.len() {
            let v = dir_sign * potential[finite_run[p]];
            if v >= ext_val {
                ext_val = v;
                ext_pos = p;
            } else if (ext_val - v) > reversal_tol {
                split_at = Some(ext_pos);
                break;
            }
        }

        if let Some(turn_pos) = split_at {
            if turn_pos > start_pos {
                sweeps.push(CvSweep {
                    dir: cur_dir,
                    indices: finite_run[start_pos..=turn_pos].to_vec(),
                });
                start_pos = turn_pos;
            } else {
                // Degenerate reversal right at start; advance safely to avoid infinite loop.
                start_pos += 1;
            }
        } else {
            sweeps.push(CvSweep {
                dir: cur_dir,
                indices: finite_run[start_pos..].to_vec(),
            });
            break;
        }
    }

    sweeps
}

fn empty_cv_result(convention: CvConvention) -> CyclicVoltammetryResult {
    CyclicVoltammetryResult {
        anodic_peak: None,
        cathodic_peak: None,
        delta_ep: None,
        e_half: None,
        peak_current_ratio: None,
        arrows_emitted: 0,
        convention,
    }
}

/// Emit a cyclic voltammogram ($I$ vs $E$) into `ax`.
///
/// Plots the hysteresis loop, sets IUPAC or US axis orientation, places normalized
/// arc-length directional scan arrows along forward and reverse sweeps, detects and
/// annotates anodic ($E_{\mathrm{pa}}, I_{\mathrm{pa}}$) and cathodic
/// ($E_{\mathrm{pc}}, I_{\mathrm{pc}}$) peaks, and annotates $\Delta E_{\mathrm{p}}$
/// and $E_{1/2}$.
pub fn apply_cyclic_voltammetry(
    ax: &mut AxesSpec,
    potential: &[f64],
    current: &[f64],
    cfg: &CyclicVoltammetryConfig,
    theme: &Theme,
) -> Result<CyclicVoltammetryResult, CoreError> {
    validate_same_len(
        "cyclic voltammetry",
        "potential",
        potential.len(),
        "current",
        current.len(),
    )?;
    validate_positive_finite("cyclic voltammetry linewidth", cfg.linewidth)?;
    validate_non_negative_finite("cyclic voltammetry arrow_size", cfg.arrow_size)?;

    // Apply IUPAC vs US axis convention immediately so even empty plots reflect it.
    ax.config.invert_x = matches!(cfg.convention, CvConvention::Us);
    ax.config.invert_y = false;
    let flip_y = match cfg.convention {
        CvConvention::Iupac => cfg.cathodic_positive,
        CvConvention::Us => !cfg.cathodic_positive,
    };
    let plot_y_sign = if flip_y { -1.0 } else { 1.0 };

    // Default axis labels using math symbols in parentheses.
    if ax.config.xlabel.is_none() {
        let unit = cfg.potential_unit.trim();
        let ref_el = trimmed_non_empty(cfg.reference_electrode.as_deref());
        let lbl = match (unit.is_empty(), ref_el) {
            (false, Some(r)) => format!("Potential ($E$, {unit} {r})"),
            (false, None) => format!("Potential ($E$, {unit})"),
            (true, Some(r)) => format!("Potential ($E$, {r})"),
            (true, None) => "Potential ($E$)".to_string(),
        };
        ax.config.xlabel = Some(lbl);
    }
    set_unit_label(&mut ax.config.ylabel, "Current", "$I$", &cfg.current_unit);

    if potential.is_empty() {
        return Ok(empty_cv_result(cfg.convention));
    }

    let xscale = ax.config.xscale.clone();
    let yscale = ax.config.yscale.clone();

    // Partition into contiguous finite runs.
    let mut runs: Vec<Vec<usize>> = Vec::new();
    let mut cur_run: Vec<usize> = Vec::new();
    let (mut emin, mut emax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut imin, mut imax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut txmin, mut txmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut tymin, mut tymax) = (f64::INFINITY, f64::NEG_INFINITY);

    for i in 0..potential.len() {
        let e = potential[i];
        let curr = plot_y_sign * current[i];
        let tx = scale_forward(e, &xscale);
        let ty = scale_forward(curr, &yscale);
        if e.is_finite() && curr.is_finite() && tx.is_finite() && ty.is_finite() {
            emin = emin.min(e);
            emax = emax.max(e);
            imin = imin.min(curr);
            imax = imax.max(curr);
            txmin = txmin.min(tx);
            txmax = txmax.max(tx);
            tymin = tymin.min(ty);
            tymax = tymax.max(ty);
            cur_run.push(i);
        } else if !cur_run.is_empty() {
            runs.push(std::mem::take(&mut cur_run));
        }
    }
    if !cur_run.is_empty() {
        runs.push(cur_run);
    }

    if !emin.is_finite() || !imin.is_finite() {
        return Ok(empty_cv_result(cfg.convention));
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let dark = is_dark_theme(theme);
    let anodic_col = if dark {
        ANODIC_ACCENT_DARK
    } else {
        ANODIC_ACCENT_LIGHT
    };
    let cathodic_col = if dark {
        CATHODIC_ACCENT_DARK
    } else {
        CATHODIC_ACCENT_LIGHT
    };
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);
    let font_size = sanitize_positive(cfg.label_fontsize, 8.0);

    // Subtle zero-current baseline.
    if cfg.show_zero_line && imin <= 0.0 && imax >= 0.0 {
        ax.patches.push(make_hline(
            0.0,
            theme.axes_edgecolor,
            0.7,
            LineStyle::Dotted,
            0.45,
            base_z - 1,
        ));
    }

    // Emit hysteresis line segments.
    let mut trace_label = cfg.label.clone();
    for run in &runs {
        if run.len() < 2 {
            continue;
        }
        let sx: Vec<f64> = run.iter().map(|&i| potential[i]).collect();
        let sy: Vec<f64> = run.iter().map(|&i| plot_y_sign * current[i]).collect();
        ax.series.push(make_line_series(
            sx,
            sy,
            col,
            cfg.linewidth,
            LineStyle::Solid,
            alpha,
            trace_label.take(),
            base_z,
        ));
    }

    // Split runs into forward / reverse sweeps.
    let e_span = (emax - emin).max(1e-12);
    let i_span = (imax - imin).max(1e-12);
    let reversal_tol = 0.01 * e_span;
    let sweeps: Vec<CvSweep> = runs
        .iter()
        .flat_map(|run| split_cv_sweeps(potential, run, reversal_tol))
        .collect();

    // Place normalized arc-length directional scan arrows along each sweep.
    let fractions: Vec<f64> = if let Some(ref custom) = cfg.arrow_positions {
        custom
            .iter()
            .copied()
            .filter(|f| f.is_finite() && *f > 0.0 && *f < 1.0)
            .collect()
    } else if cfg.n_arrows_per_sweep > 0 {
        (1..=cfg.n_arrows_per_sweep)
            .map(|k| k as f64 / (cfg.n_arrows_per_sweep + 1) as f64)
            .collect()
    } else {
        Vec::new()
    };

    let tx_span = if (txmax - txmin) > 1e-12 {
        txmax - txmin
    } else {
        1.0
    };
    let ty_span = if (tymax - tymin) > 1e-12 {
        tymax - tymin
    } else {
        1.0
    };

    let mut arrows_emitted = 0usize;
    if !fractions.is_empty() && cfg.arrow_size > 0.0 {
        let arrow_color = col.with_alpha((col.a * alpha).clamp(0.0, 1.0));
        let head_len = cfg.arrow_size;
        let head_width = cfg.arrow_size * 0.72;

        for sweep in &sweeps {
            if sweep.indices.len() < 2 {
                continue;
            }
            let stx: Vec<f64> = sweep
                .indices
                .iter()
                .map(|&i| scale_forward(potential[i], &xscale))
                .collect();
            let sty: Vec<f64> = sweep
                .indices
                .iter()
                .map(|&i| scale_forward(plot_y_sign * current[i], &yscale))
                .collect();
            let mut cum = Vec::with_capacity(stx.len());
            cum.push(0.0);
            let mut seg_len = 0.0;
            for k in 1..stx.len() {
                seg_len += ((stx[k] - stx[k - 1]) / tx_span).hypot((sty[k] - sty[k - 1]) / ty_span);
                cum.push(seg_len);
            }
            if seg_len <= 1e-12 {
                continue;
            }

            for &frac in &fractions {
                let s_local = (frac * seg_len).clamp(0.0, seg_len);
                let ds = (0.005 * seg_len).max(1e-9);
                let s_minus = (s_local - ds).max(0.0);
                let s_plus = (s_local + ds).min(seg_len);
                if s_plus <= s_minus + 1e-15 {
                    continue;
                }
                let t_tail = interp_polyline(&stx, &sty, &cum, s_minus);
                let t_tip = interp_polyline(&stx, &sty, &cum, s_plus);
                let tail = (
                    scale_inverse(t_tail.0, &xscale),
                    scale_inverse(t_tail.1, &yscale),
                );
                let tip = (
                    scale_inverse(t_tip.0, &xscale),
                    scale_inverse(t_tip.1, &yscale),
                );
                if !tail.0.is_finite()
                    || !tail.1.is_finite()
                    || !tip.0.is_finite()
                    || !tip.1.is_finite()
                    || (tip.0 - tail.0).hypot(tip.1 - tail.1) <= 1e-15
                {
                    continue;
                }
                ax.patches.push(make_arrow(
                    tip,
                    tail,
                    arrow_color,
                    0.0,
                    head_len,
                    head_width,
                ));
                arrows_emitted += 1;
            }
        }
    }

    // Detect anodic and cathodic peaks.
    let anodic_sign = if cfg.cathodic_positive { -1.0 } else { 1.0 };
    let mut anodic_peak: Option<CvPeak> = None;
    let mut cathodic_peak: Option<CvPeak> = None;
    let update_peak = |slot: &mut Option<CvPeak>, best: &mut f64, score: f64, idx: usize| {
        if score > *best {
            *best = score;
            *slot = Some(CvPeak {
                potential: potential[idx],
                current: current[idx],
                index: idx,
            });
        }
    };

    if sweeps.is_empty() {
        // Degenerate fallback: require opposing current polarity so unipolar scans never invent peaks.
        let (mut best_a, mut best_c) = (0.0_f64, 0.0_f64);
        for run in &runs {
            for &idx in run {
                update_peak(
                    &mut anodic_peak,
                    &mut best_a,
                    anodic_sign * current[idx],
                    idx,
                );
                update_peak(
                    &mut cathodic_peak,
                    &mut best_c,
                    -anodic_sign * current[idx],
                    idx,
                );
            }
        }
    } else {
        let (mut best_a, mut best_c) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for sweep in &sweeps {
            for &idx in &sweep.indices {
                match sweep.dir {
                    SweepDir::Oxidative => {
                        update_peak(
                            &mut anodic_peak,
                            &mut best_a,
                            anodic_sign * current[idx],
                            idx,
                        );
                    }
                    SweepDir::Reductive => {
                        update_peak(
                            &mut cathodic_peak,
                            &mut best_c,
                            -anodic_sign * current[idx],
                            idx,
                        );
                    }
                }
            }
        }
    }

    let (delta_ep, e_half, peak_current_ratio) = match (anodic_peak, cathodic_peak) {
        (Some(a), Some(c)) => (
            Some((a.potential - c.potential).abs()),
            Some(0.5 * (a.potential + c.potential)),
            (c.current.abs() > 1e-15).then(|| (a.current / c.current).abs()),
        ),
        _ => (None, None, None),
    };

    // Emit peak markers, E_1/2 guide line, and annotations.
    if cfg.annotate_peaks {
        let anodic_visual_up = matches!(cfg.convention, CvConvention::Iupac);
        let dy_off = 0.055 * i_span;
        let pot_unit = cfg.potential_unit.trim();
        let unit_suffix = if pot_unit.is_empty() {
            String::new()
        } else {
            format!(" {pot_unit}")
        };

        for (peak_opt, pcol, visual_up, sub) in [
            (anodic_peak, anodic_col, anodic_visual_up, "pa"),
            (cathodic_peak, cathodic_col, !anodic_visual_up, "pc"),
        ] {
            if let Some(pk) = peak_opt {
                let plotted_y = plot_y_sign * pk.current;
                ax.series.push(make_scatter_series(
                    vec![pk.potential],
                    vec![plotted_y],
                    vec![38.0],
                    pcol,
                    MarkerShape::Circle,
                    Some(bg),
                    1.2,
                    1.0,
                    None,
                    base_z + 3,
                ));
                let (dy, valign) = if visual_up {
                    (dy_off, TextVAlign::Bottom)
                } else {
                    (-dy_off, TextVAlign::Top)
                };
                let lbl = format!(
                    "$E_{{\\mathrm{{{sub}}}}} = {}${unit_suffix}",
                    format_trimmed(pk.potential, 3)
                );
                ax.annotations.push(make_annotation(
                    lbl,
                    (pk.potential, plotted_y + dy),
                    pcol,
                    font_size,
                    TextAlign::Center,
                    valign,
                    FontWeight::Normal,
                    false,
                ));
            }
        }

        if cfg.show_e_half
            && let Some(eh) = e_half
        {
            ax.patches.push(PatchSpec::VLine {
                x: eh,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: theme.axes_edgecolor,
                linewidth: 0.9,
                linestyle: LineStyle::Dashed,
                alpha: 0.55,
                label: None,
                zorder: Some(base_z - 1),
            });
        }

        if cfg.show_summary_badge
            && let (Some(dep), Some(eh)) = (delta_ep, e_half)
        {
            let conv_tag = match cfg.convention {
                CvConvention::Iupac => "IUPAC",
                CvConvention::Us => "US",
            };
            let dep_str = if pot_unit.eq_ignore_ascii_case("v") && dep < 1.0 {
                format!("{} mV", format_trimmed(dep * 1000.0, 1))
            } else {
                format!("{}{unit_suffix}", format_trimmed(dep, 3))
            };
            let badge = format!(
                "$\\Delta E_{{\\mathrm{{p}}}} = ${dep_str}\n$E_{{1/2}} = {}${unit_suffix}\n({conv_tag})",
                format_trimmed(eh, 3)
            );
            ax.annotations.push(make_badge_annotation(
                badge,
                0.04,
                0.95,
                TextAlign::Left,
                TextVAlign::Top,
                font_size,
                theme,
            ));
        }
    }

    Ok(CyclicVoltammetryResult {
        anodic_peak,
        cathodic_peak,
        delta_ep,
        e_half,
        peak_current_ratio,
        arrows_emitted,
        convention: cfg.convention,
    })
}

// ===========================================================================
// 2. EIS Nyquist Plot & Randles Semicircle Fit
// ===========================================================================

/// Configuration for [`apply_nyquist`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NyquistConfig {
    /// If `true` (default), negate input `z_imag` ($Z''$) to plot $-Z''$ on the y-axis.
    /// Set to `false` if the caller already passes $-Z''$.
    pub negate_imag: bool,
    /// Primary curve and marker color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.6`).
    pub linewidth: f64,
    /// Marker diameter in pt for `SeriesSpec::Line` markers (default `4.5`).
    pub markersize: f64,
    /// Marker shape on the Nyquist curve (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label for the impedance curve.
    pub label: Option<String>,
    /// Annotate decade-spaced frequency points when `frequencies` are supplied (default `true`).
    pub annotate_frequencies: bool,
    /// Maximum number of decade frequency callout labels to place (default `7`).
    pub max_frequency_labels: usize,
    /// Maximum log10-decade mismatch allowed when snapping a data point to an integer decade
    /// (default `0.30`).
    pub frequency_decade_tolerance: f64,
    /// Overlay an algebraic Randles semicircle fit ($R_{\mathrm{s}} + (R_{\mathrm{ct}} \parallel C_{\mathrm{dl}})$)
    /// (default `false`).
    pub fit_randles: bool,
    /// Optional upper $Z'$ cutoff for the Randles semicircle fit (useful when a low-frequency
    /// Warburg diffusion tail is present; when `None`, an automatic post-summit minimum detector
    /// excludes rising diffusion tails).
    pub randles_fit_max_z_real: Option<f64>,
    /// Optional color override for the Randles fit curve (defaults to warm copper accent).
    pub fit_color: Option<Color>,
    /// Show fit parameter summary badge when `fit_randles` succeeds (default `true`).
    pub show_fit_badge: bool,
    /// Impedance unit used in default axis labels and fit badge (default `"$\\Omega$"`).
    pub unit: String,
    /// Font size in pt for frequency callouts and fit badge (default `8.0`).
    pub label_fontsize: f64,
    /// Optional base z-order.
    pub zorder: Option<i32>,
}

impl Default for NyquistConfig {
    fn default() -> Self {
        Self {
            negate_imag: true,
            color: None,
            linewidth: 1.6,
            markersize: 4.5,
            marker: MarkerShape::Circle,
            alpha: 0.95,
            label: None,
            annotate_frequencies: true,
            max_frequency_labels: 7,
            frequency_decade_tolerance: 0.30,
            fit_randles: false,
            randles_fit_max_z_real: None,
            fit_color: None,
            show_fit_badge: true,
            unit: "$\\Omega$".to_string(),
            label_fontsize: 8.0,
            zorder: None,
        }
    }
}

/// A decade-spaced frequency callout placed on a Nyquist plot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrequencyCallout {
    /// Sample index in the input slices.
    pub index: usize,
    /// Frequency in Hz.
    pub frequency_hz: f64,
    /// Real impedance $Z'$.
    pub z_real: f64,
    /// Plotted vertical coordinate ($-Z''$ when `negate_imag == true`).
    pub neg_z_imag: f64,
    /// Formatted label string (e.g. `"100 kHz"`, `"1 kHz"`, `"10 Hz"`, `"0.1 Hz"`).
    pub label: String,
}

/// Fitted simplified Randles circuit parameters ($R_{\mathrm{s}} + (R_{\mathrm{ct}} \parallel C_{\mathrm{dl}})$).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RandlesFit {
    /// Solution / series resistance $R_{\mathrm{s}} = x_c - r$.
    pub r_s: f64,
    /// Charge-transfer resistance $R_{\mathrm{ct}} = 2 r$.
    pub r_ct: f64,
    /// Estimated double-layer capacitance $C_{\mathrm{dl}}$ in Farads (when frequencies are given).
    pub c_dl: Option<f64>,
    /// Semicircle center real coordinate $x_c = R_{\mathrm{s}} + R_{\mathrm{ct}} / 2$.
    pub center_x: f64,
    /// Semicircle radius $r = R_{\mathrm{ct}} / 2$.
    pub radius: f64,
    /// Coefficient of determination $R^2$ of $-Z''$ predictions across the fitted semicircle points.
    pub r_squared: f64,
}

/// Summary output returned by [`apply_nyquist`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NyquistResult {
    /// Frequency callout labels placed along the curve.
    pub frequency_callouts: Vec<FrequencyCallout>,
    /// Optional fitted Randles semicircle parameters.
    pub randles_fit: Option<RandlesFit>,
}

/// Exact algebraic least-squares fit of an ideal Randles semicircle
/// $(x - x_c)^2 + y^2 = r^2$ on `(z_real, neg_z_imag)` points.
pub fn fit_randles_semicircle(
    z_real: &[f64],
    neg_z_imag: &[f64],
    frequencies: Option<&[f64]>,
    max_z_real: Option<f64>,
) -> Option<RandlesFit> {
    let n = z_real.len().min(neg_z_imag.len());
    if n < 3 {
        return None;
    }

    // Collect finite points with optional frequency, sorted by ascending z_real.
    let mut pts: Vec<(f64, f64, Option<f64>)> = Vec::with_capacity(n);
    for i in 0..n {
        let x = z_real[i];
        let y = neg_z_imag[i];
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        if let Some(lim) = max_z_real
            && x > lim
        {
            continue;
        }
        let f = frequencies
            .and_then(|fs| fs.get(i).copied())
            .filter(|v| v.is_finite() && *v > 0.0);
        pts.push((x, y, f));
    }
    if pts.len() < 3 {
        return None;
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));

    // When no explicit max_z_real cutoff is given, detect and trim a rising low-frequency
    // Warburg diffusion tail after the first semicircle summit + trough.
    if max_z_real.is_none() && pts.len() >= 6 {
        let mut peak_y = pts[0].1;
        let mut peak_idx = 0usize;
        let mut passed_summit = false;
        let mut trough_y = f64::INFINITY;
        let mut trough_idx = 0usize;

        for (idx, &(_, y, _)) in pts.iter().enumerate().skip(1) {
            if !passed_summit {
                if y >= peak_y {
                    peak_y = y;
                    peak_idx = idx;
                } else if peak_idx > 0 && peak_y > 0.0 && (peak_y - y) > 0.05 * peak_y {
                    passed_summit = true;
                    trough_y = y;
                    trough_idx = idx;
                }
            } else if y <= trough_y {
                trough_y = y;
                trough_idx = idx;
            } else if (y - trough_y) > 0.05 * peak_y {
                pts.truncate(trough_idx + 1);
                break;
            }
        }
    }

    if pts.len() < 3 {
        return None;
    }

    // Centered and scale-normalized linear regression to prevent catastrophic cancellation
    // when R_s >> R_ct and to remain accurate across arbitrary impedance scales (e.g. micro-ohm).
    // With u_i = (x_i - mean_x) / scale, v_i = y_i / scale, d = (x_c - mean_x) / scale, r' = r / scale:
    //   (u_i - d)^2 + v_i^2 = r'^2  =>  w'_i = u_i^2 + v_i^2 = (2 * d) * u_i + (r'^2 - d^2).
    let nf = pts.len() as f64;
    let mean_x = pts.iter().map(|p| p.0).sum::<f64>() / nf;
    let scale = pts
        .iter()
        .map(|&(x, y, _)| (x - mean_x).abs().max(y.abs()))
        .fold(0.0_f64, f64::max);
    if !scale.is_finite() || scale <= f64::MIN_POSITIVE {
        return None;
    }

    let us: Vec<f64> = pts.iter().map(|&(x, _, _)| (x - mean_x) / scale).collect();
    let ws: Vec<f64> = pts
        .iter()
        .zip(us.iter())
        .map(|(&(_, y, _), &u)| {
            let v = y / scale;
            u * u + v * v
        })
        .collect();
    let ols = ols_linear_fit(&us, &ws)?;
    let d_norm = 0.5 * ols.slope;
    let r_sq_norm = ols.intercept + d_norm * d_norm;
    if !r_sq_norm.is_finite() || r_sq_norm <= 0.0 {
        return None;
    }
    let radius = r_sq_norm.sqrt() * scale;
    let center_x = mean_x + d_norm * scale;
    let r_s = center_x - radius;
    let r_ct = 2.0 * radius;
    if !center_x.is_finite() || !radius.is_finite() || radius <= 0.0 || !r_s.is_finite() {
        return None;
    }

    // Evaluate R^2 against semicircle y predictions in normalized coordinates (scale-invariant).
    let mean_v = pts.iter().map(|p| p.1 / scale).sum::<f64>() / nf;
    let mut sse_norm = 0.0;
    let mut svv_norm = 0.0;
    for (&(_, y, _), &u) in pts.iter().zip(us.iter()) {
        let v = y / scale;
        let v_hat = (r_sq_norm - (u - d_norm).powi(2)).max(0.0).sqrt();
        sse_norm += (v - v_hat).powi(2);
        svv_norm += (v - mean_v).powi(2);
    }
    let r_squared = if svv_norm <= 1e-30 {
        if sse_norm <= 1e-30 { 1.0 } else { 0.0 }
    } else {
        (1.0 - sse_norm / svv_norm).clamp(0.0, 1.0)
    };

    // Estimate C_dl from the exact Randles identity:
    // (-Z'') / (Z' - R_s) = omega * R_ct * C_dl  =>  C_dl = ((-Z'') / (Z' - R_s)) / (2*pi*f * R_ct).
    let mut c_estimates: Vec<f64> = pts
        .iter()
        .filter_map(|&(x, y, f_opt)| {
            let f = f_opt?;
            let dx = x - r_s;
            if y > 0.05 * radius && dx > 0.05 * radius && r_ct > 1e-12 * scale {
                let c_est = (y / dx) / (2.0 * PI * f * r_ct);
                (c_est.is_finite() && c_est > 0.0).then_some(c_est)
            } else {
                None
            }
        })
        .collect();
    let c_dl = median_in_place(&mut c_estimates);

    Some(RandlesFit {
        r_s,
        r_ct,
        c_dl,
        center_x,
        radius,
        r_squared,
    })
}

/// Emit an EIS Nyquist plot ($-Z''$ vs $Z'$) into `ax` with forced equal aspect ratio
/// (`aspect = 1.0`), decade-spaced frequency callout labels, and optional Randles semicircle
/// fit overlay.
pub fn apply_nyquist(
    ax: &mut AxesSpec,
    z_real: &[f64],
    z_imag: &[f64],
    frequencies: Option<&[f64]>,
    cfg: &NyquistConfig,
    theme: &Theme,
) -> Result<NyquistResult, CoreError> {
    validate_same_len("nyquist", "z_real", z_real.len(), "z_imag", z_imag.len())?;
    if let Some(freqs) = frequencies {
        validate_same_len(
            "nyquist frequency",
            "frequencies",
            freqs.len(),
            "z_real",
            z_real.len(),
        )?;
    }
    validate_positive_finite("nyquist linewidth", cfg.linewidth)?;
    validate_non_negative_finite("nyquist markersize", cfg.markersize)?;

    // Force linear scales and equal aspect ratio (1:1 physical impedance units) so
    // semicircles remain circular even when reusing axes previously set to log scales.
    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Linear;
    ax.config.aspect = Some(1.0);

    let unit = cfg.unit.trim();
    set_unit_label(&mut ax.config.xlabel, "Real impedance", "$Z'$", unit);
    set_unit_label(
        &mut ax.config.ylabel,
        "Negative imaginary impedance",
        "$-Z''$",
        unit,
    );

    if z_real.is_empty() {
        return Ok(NyquistResult {
            frequency_callouts: Vec::new(),
            randles_fit: None,
        });
    }

    let sign = if cfg.negate_imag { -1.0 } else { 1.0 };
    let mut xs = Vec::with_capacity(z_real.len());
    let mut ys = Vec::with_capacity(z_real.len());
    let mut finite_indices = Vec::with_capacity(z_real.len());
    let (mut xmin, mut xmax) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut ymin, mut ymax) = (f64::INFINITY, f64::NEG_INFINITY);

    let mut runs: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let (mut cur_x, mut cur_y) = (Vec::new(), Vec::new());

    for i in 0..z_real.len() {
        let xr = z_real[i];
        let yi = sign * z_imag[i];
        if xr.is_finite() && yi.is_finite() {
            xmin = xmin.min(xr);
            xmax = xmax.max(xr);
            ymin = ymin.min(yi);
            ymax = ymax.max(yi);
            xs.push(xr);
            ys.push(yi);
            finite_indices.push(i);
            cur_x.push(xr);
            cur_y.push(yi);
        } else if !cur_x.is_empty() {
            runs.push((std::mem::take(&mut cur_x), std::mem::take(&mut cur_y)));
        }
    }
    if !cur_x.is_empty() {
        runs.push((cur_x, cur_y));
    }

    if xs.is_empty() {
        return Ok(NyquistResult {
            frequency_callouts: Vec::new(),
            randles_fit: None,
        });
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);
    let font_size = sanitize_positive(cfg.label_fontsize, 8.0);

    // Emit crisp Nyquist curve + markers.
    let mut curve_label = cfg.label.clone();
    for (rx, ry) in runs {
        ax.series.push(make_marker_line_series(
            rx,
            ry,
            col,
            cfg.linewidth,
            LineStyle::Solid,
            cfg.marker,
            cfg.markersize,
            bg,
            0.75,
            alpha,
            curve_label.take(),
            base_z,
        ));
    }

    // Optional Randles semicircle fit overlay.
    let randles_fit = if cfg.fit_randles {
        let freq_subset: Option<Vec<f64>> =
            frequencies.map(|fs| finite_indices.iter().map(|&idx| fs[idx]).collect());
        let fit =
            fit_randles_semicircle(&xs, &ys, freq_subset.as_deref(), cfg.randles_fit_max_z_real);
        if let Some(rf) = fit {
            let fit_col = cfg.fit_color.unwrap_or_else(|| {
                if is_dark_theme(theme) {
                    FIT_ACCENT_DARK
                } else {
                    FIT_ACCENT_LIGHT
                }
            });
            const N_ARC: usize = 128;
            let mut fx = Vec::with_capacity(N_ARC + 1);
            let mut fy = Vec::with_capacity(N_ARC + 1);
            for k in 0..=N_ARC {
                let theta = PI * (1.0 - (k as f64) / (N_ARC as f64));
                fx.push(rf.center_x + rf.radius * theta.cos());
                fy.push(rf.radius * theta.sin());
            }
            ax.series.push(make_line_series(
                fx,
                fy,
                fit_col,
                (cfg.linewidth * 0.95).max(1.2),
                LineStyle::Dashed,
                0.90,
                Some("Randles fit".to_string()),
                base_z + 1,
            ));
            if cfg.show_fit_badge {
                let unit_str = if unit.is_empty() {
                    String::new()
                } else {
                    format!(" {unit}")
                };
                let mut badge = format!(
                    "$R_{{\\mathrm{{s}}}} = ${}{unit_str}\n$R_{{\\mathrm{{ct}}}} = ${}{unit_str}",
                    format_trimmed(rf.r_s, 2),
                    format_trimmed(rf.r_ct, 2)
                );
                if let Some(c) = rf.c_dl {
                    let (c_val, c_unit) = if c >= 1e-3 {
                        (c * 1e3, "mF")
                    } else if c >= 1e-6 {
                        (c * 1e6, "$\\mu$F")
                    } else if c >= 1e-9 {
                        (c * 1e9, "nF")
                    } else {
                        (c * 1e12, "pF")
                    };
                    badge.push_str(&format!(
                        "\n$C_{{\\mathrm{{dl}}}} = ${} {c_unit}",
                        format_trimmed(c_val, 2)
                    ));
                }
                badge.push_str(&format!("\n$R^2 = {:.4}$", rf.r_squared));
                ax.annotations.push(make_badge_annotation(
                    badge,
                    0.04,
                    0.95,
                    TextAlign::Left,
                    TextVAlign::Top,
                    font_size,
                    theme,
                ));
            }
        }
        fit
    } else {
        None
    };

    // Decade-spaced frequency callout labels.
    let mut frequency_callouts: Vec<FrequencyCallout> = Vec::new();
    if cfg.annotate_frequencies
        && cfg.max_frequency_labels > 0
        && let Some(freqs) = frequencies
    {
        let valid_f: Vec<(usize, f64, f64, f64)> = finite_indices
            .iter()
            .filter_map(|&idx| {
                let f = freqs[idx];
                (f.is_finite() && f > 0.0).then_some((idx, f, z_real[idx], sign * z_imag[idx]))
            })
            .collect();

        if !valid_f.is_empty() {
            let (mut min_log, mut max_log) = (f64::INFINITY, f64::NEG_INFINITY);
            for &(_, f, _, _) in &valid_f {
                let lf = f.log10();
                min_log = min_log.min(lf);
                max_log = max_log.max(lf);
            }
            let (d_min, d_max) = (min_log.floor() as i32, max_log.ceil() as i32);
            let step = ((d_max - d_min + 1).max(1) as usize)
                .div_ceil(cfg.max_frequency_labels)
                .max(1) as i32;
            let tol = cfg.frequency_decade_tolerance.max(0.05);

            let x_span = (xmax - xmin).max(1e-12);
            let raw_y_span = ymax - ymin;
            let y_span = if raw_y_span > 1e-12 * x_span {
                raw_y_span
            } else {
                x_span
            };
            let off = 0.045 * y_span.min(x_span);
            let cx_ref = randles_fit.map_or(0.5 * (xmin + xmax), |rf| rf.center_x);
            let cy_ref = ymin.min(0.0);

            let mut used_indices: Vec<usize> = Vec::new();
            let (mut highlight_x, mut highlight_y) = (Vec::new(), Vec::new());
            let mut max_callout_y = ymax;

            let mut d = d_max;
            while d >= d_min {
                let target = d as f64;
                let mut best: Option<(usize, f64, f64, f64, f64)> = None;
                for &(idx, f, xr, yi) in &valid_f {
                    let dist = (f.log10() - target).abs();
                    if dist <= tol
                        && !used_indices.contains(&idx)
                        && best.is_none_or(|b| dist < b.4)
                    {
                        best = Some((idx, f, xr, yi, dist));
                    }
                }
                if let Some((idx, f, xr, yi, _)) = best {
                    used_indices.push(idx);
                    let lbl = format_frequency_hz(f);
                    highlight_x.push(xr);
                    highlight_y.push(yi);

                    let vx = xr - cx_ref;
                    let vy = (yi - cy_ref).max(0.15 * y_span);
                    let norm = vx.hypot(vy).max(1e-12);
                    let ox = xr + off * (vx / norm);
                    let oy = yi + off * (vy / norm);
                    max_callout_y = max_callout_y.max(oy);
                    let align = if vx < -0.15 * x_span {
                        TextAlign::Right
                    } else if vx > 0.15 * x_span {
                        TextAlign::Left
                    } else {
                        TextAlign::Center
                    };

                    ax.annotations.push(make_annotation(
                        lbl.clone(),
                        (ox, oy),
                        theme.label_color,
                        font_size,
                        align,
                        TextVAlign::Bottom,
                        FontWeight::Normal,
                        false,
                    ));
                    frequency_callouts.push(FrequencyCallout {
                        index: idx,
                        frequency_hz: f,
                        z_real: xr,
                        neg_z_imag: yi,
                        label: lbl,
                    });
                }
                d -= step;
            }

            if !frequency_callouts.is_empty() && ax.config.ylim.is_none() && raw_y_span > 1e-12 {
                let needed_above = (max_callout_y - ymax).max(0.0) + 0.12 * raw_y_span;
                let needed_margin = (needed_above / raw_y_span).clamp(0.05, 0.35);
                if needed_margin > ax.config.margin_y.unwrap_or(0.0) {
                    ax.config.margin_y = Some(needed_margin);
                }
            }

            if !highlight_x.is_empty() {
                let nh = highlight_x.len();
                let ms_area = ((cfg.markersize + 2.0).max(5.5)).powi(2);
                ax.series.push(make_scatter_series(
                    highlight_x,
                    highlight_y,
                    vec![ms_area; nh],
                    bg,
                    MarkerShape::Circle,
                    Some(col),
                    1.5,
                    1.0,
                    None,
                    base_z + 2,
                ));
            }
        }
    }

    Ok(NyquistResult {
        frequency_callouts,
        randles_fit,
    })
}

// ===========================================================================
// 3. EIS Bode Magnitude & Phase Helpers
// ===========================================================================

/// Configuration for [`apply_bode_magnitude`] and [`apply_bode_phase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodeConfig {
    /// Line and marker color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Line width in pt (default `1.6`).
    pub linewidth: f64,
    /// Marker shape (default [`MarkerShape::Circle`]).
    pub marker: MarkerShape,
    /// Marker diameter in pt (default `3.5`).
    pub markersize: f64,
    /// Line style (default [`LineStyle::Solid`]).
    pub linestyle: LineStyle,
    /// Opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Optional legend label.
    pub label: Option<String>,
    /// For [`apply_bode_phase`]: negate phase angle so capacitive phase is positive
    /// ($-\phi \in [0^{\circ}, 90^{\circ}]$, default `true`).
    pub negate_phase: bool,
    /// For [`apply_bode_phase`]: draw a subtle dashed reference line at $45^{\circ}$
    /// (default `false`).
    pub show_45deg_line: bool,
    /// Enable major gridlines when not explicitly set on `ax` (default `true`).
    pub show_grid: bool,
    /// Impedance unit used in default magnitude axis label (default `"$\\Omega$"`).
    pub impedance_unit: String,
    /// Optional z-order.
    pub zorder: Option<i32>,
}

impl Default for BodeConfig {
    fn default() -> Self {
        Self {
            color: None,
            linewidth: 1.6,
            marker: MarkerShape::Circle,
            markersize: 3.5,
            linestyle: LineStyle::Solid,
            alpha: 0.95,
            label: None,
            negate_phase: true,
            show_45deg_line: false,
            show_grid: true,
            impedance_unit: "$\\Omega$".to_string(),
            zorder: None,
        }
    }
}

/// Pure computed Bode data (filtered to finite positive frequencies).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodeData {
    /// Positive finite frequencies in Hz.
    pub frequencies: Vec<f64>,
    /// Impedance magnitudes $|Z| = \sqrt{(Z')^2 + (Z'')^2}$.
    pub magnitudes: Vec<f64>,
    /// Phase angles in degrees ($-\phi$ when `negate_phase` is `true`, otherwise $\phi$).
    pub phase_deg: Vec<f64>,
}

/// Summary output returned by [`apply_bode_magnitude`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodeMagnitudeResult {
    pub frequencies: Vec<f64>,
    pub magnitudes: Vec<f64>,
    pub min_magnitude: Option<f64>,
    pub max_magnitude: Option<f64>,
}

/// Summary output returned by [`apply_bode_phase`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodePhaseResult {
    pub frequencies: Vec<f64>,
    pub phase_deg: Vec<f64>,
    pub peak_phase_deg: Option<f64>,
    pub peak_frequency_hz: Option<f64>,
}

/// Convert complex impedance `(frequencies, z_real, z_imag)` into Bode `(f, |Z|, phase_deg)`.
pub fn compute_bode_data(
    frequencies: &[f64],
    z_real: &[f64],
    z_imag: &[f64],
    negate_phase: bool,
) -> Result<BodeData, CoreError> {
    if frequencies.len() != z_real.len() || z_real.len() != z_imag.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bode length mismatch: frequencies={}, z_real={}, z_imag={}",
            frequencies.len(),
            z_real.len(),
            z_imag.len()
        )));
    }
    let sign = if negate_phase { -1.0 } else { 1.0 };
    let mut out_f = Vec::with_capacity(frequencies.len());
    let mut out_m = Vec::with_capacity(frequencies.len());
    let mut out_p = Vec::with_capacity(frequencies.len());

    for i in 0..frequencies.len() {
        let f = frequencies[i];
        let zr = z_real[i];
        let zi = z_imag[i];
        if f.is_finite() && f > 0.0 && zr.is_finite() && zi.is_finite() {
            let mag = zr.hypot(zi);
            let phi = sign * zi.atan2(zr).to_degrees();
            if mag.is_finite() && phi.is_finite() {
                out_f.push(f);
                out_m.push(mag);
                out_p.push(phi);
            }
        }
    }

    Ok(BodeData {
        frequencies: out_f,
        magnitudes: out_m,
        phase_deg: out_p,
    })
}

fn prepare_bode_axes(ax: &mut AxesSpec, yscale: ScaleKind, cfg: &BodeConfig) {
    ax.config.xscale = ScaleKind::Log { base: 10.0 };
    ax.config.yscale = yscale;
    if cfg.show_grid {
        ax.config.grid_x.get_or_insert(true);
        ax.config.grid_y.get_or_insert(true);
    }
    ax.config
        .xlabel
        .get_or_insert_with(|| "Frequency ($f$, Hz)".to_string());
}

fn push_bode_series(
    ax: &mut AxesSpec,
    x: Vec<f64>,
    y: Vec<f64>,
    cfg: &BodeConfig,
    theme: &Theme,
    zorder: i32,
) {
    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    ax.series.push(make_marker_line_series(
        x,
        y,
        col,
        cfg.linewidth,
        cfg.linestyle,
        cfg.marker,
        cfg.markersize,
        bg,
        0.65,
        cfg.alpha,
        cfg.label.clone(),
        zorder,
    ));
}

/// Emit an EIS Bode magnitude curve ($|Z|$ vs $f$ on log-log axes) into `ax`.
pub fn apply_bode_magnitude(
    ax: &mut AxesSpec,
    frequencies: &[f64],
    z_real: &[f64],
    z_imag: &[f64],
    cfg: &BodeConfig,
    theme: &Theme,
) -> Result<BodeMagnitudeResult, CoreError> {
    validate_positive_finite("bode linewidth", cfg.linewidth)?;
    validate_non_negative_finite("bode markersize", cfg.markersize)?;
    let data = compute_bode_data(frequencies, z_real, z_imag, cfg.negate_phase)?;
    prepare_bode_axes(ax, ScaleKind::Log { base: 10.0 }, cfg);
    set_unit_label(
        &mut ax.config.ylabel,
        "Impedance magnitude",
        "$|Z|$",
        &cfg.impedance_unit,
    );

    // Filter strictly positive magnitudes for log y-scale.
    let mut xs = Vec::with_capacity(data.frequencies.len());
    let mut ys = Vec::with_capacity(data.magnitudes.len());
    let (mut min_mag, mut max_mag) = (f64::INFINITY, f64::NEG_INFINITY);
    for (&f, &m) in data.frequencies.iter().zip(data.magnitudes.iter()) {
        if m > 0.0 {
            xs.push(f);
            ys.push(m);
            min_mag = min_mag.min(m);
            max_mag = max_mag.max(m);
        }
    }

    if xs.is_empty() {
        return Ok(BodeMagnitudeResult {
            frequencies: Vec::new(),
            magnitudes: Vec::new(),
            min_magnitude: None,
            max_magnitude: None,
        });
    }

    let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);
    push_bode_series(ax, xs.clone(), ys.clone(), cfg, theme, zorder);

    Ok(BodeMagnitudeResult {
        frequencies: xs,
        magnitudes: ys,
        min_magnitude: Some(min_mag),
        max_magnitude: Some(max_mag),
    })
}

/// Emit an EIS Bode phase curve ($-\phi$ or $\phi$ in degrees vs $\log_{10} f$) into `ax`.
pub fn apply_bode_phase(
    ax: &mut AxesSpec,
    frequencies: &[f64],
    z_real: &[f64],
    z_imag: &[f64],
    cfg: &BodeConfig,
    theme: &Theme,
) -> Result<BodePhaseResult, CoreError> {
    validate_positive_finite("bode linewidth", cfg.linewidth)?;
    validate_non_negative_finite("bode markersize", cfg.markersize)?;
    let data = compute_bode_data(frequencies, z_real, z_imag, cfg.negate_phase)?;
    prepare_bode_axes(ax, ScaleKind::Linear, cfg);
    if ax.config.ylabel.is_none() {
        ax.config.ylabel = Some(if cfg.negate_phase {
            "Phase angle ($-\\phi$, deg)".to_string()
        } else {
            "Phase angle ($\\phi$, deg)".to_string()
        });
    }

    if data.frequencies.is_empty() {
        return Ok(BodePhaseResult {
            frequencies: Vec::new(),
            phase_deg: Vec::new(),
            peak_phase_deg: None,
            peak_frequency_hz: None,
        });
    }

    let zorder = cfg.zorder.unwrap_or(ax.series.len() as i32);
    if cfg.show_45deg_line {
        let ref_y = if cfg.negate_phase { 45.0 } else { -45.0 };
        ax.patches.push(make_hline(
            ref_y,
            theme.axes_edgecolor,
            0.8,
            LineStyle::Dashed,
            0.45,
            zorder - 1,
        ));
    }

    let (mut peak_phase, mut peak_freq, mut best_abs) = (None, None, f64::NEG_INFINITY);
    for (&f, &p) in data.frequencies.iter().zip(data.phase_deg.iter()) {
        if p.abs() > best_abs {
            best_abs = p.abs();
            peak_phase = Some(p);
            peak_freq = Some(f);
        }
    }

    push_bode_series(
        ax,
        data.frequencies.clone(),
        data.phase_deg.clone(),
        cfg,
        theme,
        zorder,
    );

    Ok(BodePhaseResult {
        frequencies: data.frequencies,
        phase_deg: data.phase_deg,
        peak_phase_deg: peak_phase,
        peak_frequency_hz: peak_freq,
    })
}

// ===========================================================================
// 4. Arrhenius & Eyring Kinetics Plots
// ===========================================================================

/// Kinetics linearization mode for [`apply_arrhenius`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArrheniusMode {
    /// Natural-log Arrhenius plot: $\ln(k)$ vs $1000/T$ (default).
    #[default]
    ArrheniusLn,
    /// Base-10 log Arrhenius plot: $\log_{10}(k)$ vs $1000/T$.
    ArrheniusLog10,
    /// Eyring-Polanyi transition-state plot: $\ln(k/T)$ vs $1000/T$.
    Eyring,
}

impl ArrheniusMode {
    /// Parse a kinetics plot mode from a string (`"ln"`, `"log10"`, `"eyring"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "ln" | "arrhenius" | "arrhenius_ln" | "natural" => Ok(Self::ArrheniusLn),
            "log10" | "arrhenius_log10" | "log" => Ok(Self::ArrheniusLog10),
            "eyring" | "eyring_polanyi" | "eyring-polanyi" => Ok(Self::Eyring),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid Arrhenius mode {other:?}; expected 'ln', 'log10', or 'eyring'"
            ))),
        }
    }
}

/// A single top-axis temperature tick mapped onto the bottom $1000/T$ coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TopAxisTick {
    /// Position in bottom x-axis data coordinates ($1000 / T_{\mathrm{K}}$ in $\mathrm{K}^{-1}$).
    pub x_position: f64,
    /// Corresponding temperature in degrees Celsius.
    pub temp_c: f64,
    /// Formatted tick label (e.g. `"25"`, `"50"`, `"100"`).
    pub label: String,
}

/// Configuration for [`apply_arrhenius`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrheniusConfig {
    /// Plot linearization mode (`ArrheniusLn`, `ArrheniusLog10`, or `Eyring`).
    pub mode: ArrheniusMode,
    /// Data marker color (defaults to next cycle color from `theme`).
    pub color: Option<Color>,
    /// Optional separate color for the fitted line and confidence band (defaults to `color`).
    pub fit_color: Option<Color>,
    /// Scatter marker area in `pt^2` (default `38.0`).
    pub marker_size: f64,
    /// Fitted regression line width in pt (default `1.8`).
    pub linewidth: f64,
    /// Draw pointwise Student-$t$ confidence band around the regression line when $n \ge 3$
    /// (default `true`).
    pub show_confidence_band: bool,
    /// Two-sided confidence level in `(0, 1)` for the confidence band (default `0.95`).
    pub confidence_level: f64,
    /// Confidence band fill opacity in `[0.0, 1.0]` (default `0.20`).
    pub band_alpha: f32,
    /// Emit a kinetics summary badge with $E_{\mathrm{a}}$, $A$ (or $\Delta H^{\ddagger},
    /// \Delta S^{\ddagger}$), and $R^2$ (default `true`).
    pub show_badge: bool,
    /// Attach a `Side::Top` [`SecondaryAxisSpec`] displaying temperature in $^{\circ}$C
    /// (default `true`).
    pub show_top_celsius_axis: bool,
    /// Optional explicit Celsius tick temperatures for the top axis (auto-selected when `None`).
    pub top_celsius_ticks: Option<Vec<f64>>,
    /// Optional legend label for data points.
    pub data_label: Option<String>,
    /// Optional legend label for the regression line.
    pub fit_label: Option<String>,
    /// Font size in pt for the summary badge (default `8.0`).
    pub badge_fontsize: f64,
    /// Optional base z-order.
    pub zorder: Option<i32>,
}

impl Default for ArrheniusConfig {
    fn default() -> Self {
        Self {
            mode: ArrheniusMode::ArrheniusLn,
            color: None,
            fit_color: None,
            marker_size: 38.0,
            linewidth: 1.8,
            show_confidence_band: true,
            confidence_level: 0.95,
            band_alpha: 0.20,
            show_badge: true,
            show_top_celsius_axis: true,
            top_celsius_ticks: None,
            data_label: None,
            fit_label: None,
            badge_fontsize: 8.0,
            zorder: None,
        }
    }
}

/// Exact linear regression and kinetics summary returned by [`apply_arrhenius`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrheniusResult {
    /// Linearization mode used.
    pub mode: ArrheniusMode,
    /// Number of valid finite `(T_K > 0, k > 0)` observations used in the regression.
    pub n_points: usize,
    /// OLS slope $m$ of $y$ vs $1000/T$.
    pub slope: f64,
    /// OLS intercept $b$ at $1000/T = 0$.
    pub intercept: f64,
    /// Activation energy $E_{\mathrm{a}}$ in kJ/mol (equals $\Delta H^{\ddagger}$ in Eyring mode).
    pub ea_kj_mol: f64,
    /// Standard error of $E_{\mathrm{a}}$ in kJ/mol (present when $n \ge 3$).
    pub ea_se_kj_mol: Option<f64>,
    /// Pre-exponential factor $A$ (in Eyring mode, $(k_{\mathrm{B}}/h)\exp(\Delta S^{\ddagger}/R)$).
    pub pre_exponential: f64,
    /// Eyring activation enthalpy $\Delta H^{\ddagger}$ in kJ/mol (`Some` in Eyring mode).
    pub delta_h_kj_mol: Option<f64>,
    /// Eyring activation entropy $\Delta S^{\ddagger}$ in J/(mol K) (`Some` in Eyring mode).
    pub delta_s_j_mol_k: Option<f64>,
    /// Coefficient of determination $R^2 \in [0, 1]$.
    pub r_squared: f64,
    /// Top-axis temperature ($^{\circ}$C) tick positions sorted by ascending `x_position` ($1000/T$).
    pub top_celsius_ticks: Vec<TopAxisTick>,
}

/// Compute nice top-axis Celsius ticks spanning `[t_k_min, t_k_max]`, returned in
/// ascending `x_position = 1000 / (T_C + 273.15)` order (descending Celsius).
pub fn compute_arrhenius_celsius_ticks(
    t_k_min: f64,
    t_k_max: f64,
    custom_c: Option<&[f64]>,
) -> Vec<TopAxisTick> {
    if !t_k_min.is_finite() || !t_k_max.is_finite() || t_k_min <= 0.0 || t_k_max <= 0.0 {
        return Vec::new();
    }
    let (lo_k, hi_k) = if t_k_min <= t_k_max {
        (t_k_min, t_k_max)
    } else {
        (t_k_max, t_k_min)
    };

    let span_k = (hi_k - lo_k).abs();
    let (mut celsius_vals, decimals): (Vec<f64>, usize) = if let Some(custom) = custom_c {
        (
            custom
                .iter()
                .copied()
                .filter(|tc| tc.is_finite() && (*tc + KELVIN_OFFSET) > 0.0)
                .collect(),
            2,
        )
    } else {
        let lo_c = lo_k - KELVIN_OFFSET;
        if span_k <= 1e-9 {
            (vec![lo_c], 2)
        } else {
            const NICE_STEPS: [f64; 21] = [
                0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0,
                100.0, 200.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0,
            ];
            let target_step = span_k / 5.0;
            let step = NICE_STEPS
                .iter()
                .copied()
                .find(|&s| s >= target_step)
                .unwrap_or_else(|| {
                    let pow10 = 10.0_f64.powf(target_step.log10().floor());
                    let norm = target_step / pow10;
                    if norm <= 1.0 {
                        pow10
                    } else if norm <= 2.0 {
                        2.0 * pow10
                    } else if norm <= 5.0 {
                        5.0 * pow10
                    } else {
                        10.0 * pow10
                    }
                });

            let mut k = (lo_c / step).ceil();
            let mut vals = Vec::new();
            let mut guard = 0usize;
            while guard < 32 {
                let tc = k * step;
                let tk = tc + KELVIN_OFFSET;
                if tk > hi_k {
                    break;
                }
                if tk >= lo_k && tk > 0.0 {
                    vals.push(tc);
                }
                k += 1.0;
                guard += 1;
            }
            if vals.len() < 2 {
                // Guarantee interior ticks strictly within [lo_k, hi_k] so secondary-axis
                // clipping never drops all ticks on sub-1 K or narrow spans.
                vals.clear();
                for frac in [0.15_f64, 0.5, 0.85] {
                    let tc = lo_c + frac * span_k;
                    let tk = tc + KELVIN_OFFSET;
                    if tk >= lo_k && tk <= hi_k && tk > 0.0 {
                        vals.push(tc);
                    }
                }
            }
            let dec = if span_k >= 0.05 {
                2
            } else {
                ((-span_k.log10()).ceil() as usize + 1).clamp(2, 6)
            };
            (vals, dec)
        }
    };

    // Convert to TopAxisTick and sort by ascending x = 1000 / T_K.
    celsius_vals.retain(|tc| tc.is_finite() && (*tc + KELVIN_OFFSET) > 0.0);
    let mut ticks: Vec<TopAxisTick> = celsius_vals
        .into_iter()
        .map(|tc| {
            let tk = tc + KELVIN_OFFSET;
            let x_pos = 1000.0 / tk;
            let label = format_trimmed(tc, decimals);
            TopAxisTick {
                x_position: x_pos,
                temp_c: tc,
                label,
            }
        })
        .collect();
    ticks.sort_by(|a, b| a.x_position.total_cmp(&b.x_position));
    ticks.dedup_by(|a, b| (a.x_position - b.x_position).abs() <= 1e-12);
    ticks
}

/// Emit an Arrhenius or Eyring chemical kinetics plot into `ax`.
///
/// Transforms `(temperatures_k, rate_constants)` into `(1000/T, y)` where `y` is
/// $\ln(k)$, $\log_{10}(k)$, or $\ln(k/T)$, fits exact ordinary least squares,
/// computes $E_{\mathrm{a}}$ (kJ/mol) and pre-exponential factor $A$ (plus
/// $\Delta H^{\ddagger}$ and $\Delta S^{\ddagger}$ in Eyring mode), draws the data
/// markers, regression line, Student-$t$ confidence band, $R^2$ summary badge, and
/// optional top-axis temperature ($^{\circ}$C) secondary axis, and returns the fitted
/// parameters together with the top-axis tick positions.
pub fn apply_arrhenius(
    ax: &mut AxesSpec,
    temperatures_k: &[f64],
    rate_constants: &[f64],
    cfg: &ArrheniusConfig,
    theme: &Theme,
) -> Result<ArrheniusResult, CoreError> {
    validate_same_len(
        "arrhenius",
        "temperatures_k",
        temperatures_k.len(),
        "rate_constants",
        rate_constants.len(),
    )?;
    validate_positive_finite("arrhenius marker_size", cfg.marker_size)?;
    validate_positive_finite("arrhenius linewidth", cfg.linewidth)?;
    if !cfg.confidence_level.is_finite()
        || cfg.confidence_level <= 0.0
        || cfg.confidence_level >= 1.0
    {
        return Err(CoreError::InvalidSpec(format!(
            "arrhenius confidence_level must be in (0, 1), got {}",
            cfg.confidence_level
        )));
    }

    // Filter strictly valid positive finite (T_K, k) observations.
    let mut xs = Vec::with_capacity(temperatures_k.len());
    let mut ys = Vec::with_capacity(temperatures_k.len());
    let (mut t_k_min, mut t_k_max) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut x_min, mut x_max) = (f64::INFINITY, f64::NEG_INFINITY);

    for (&tk, &k) in temperatures_k.iter().zip(rate_constants.iter()) {
        if tk.is_finite() && tk > 0.0 && k.is_finite() && k > 0.0 {
            let x = 1000.0 / tk;
            let y = match cfg.mode {
                ArrheniusMode::ArrheniusLn => k.ln(),
                ArrheniusMode::ArrheniusLog10 => k.log10(),
                ArrheniusMode::Eyring => (k / tk).ln(),
            };
            if x.is_finite() && y.is_finite() {
                t_k_min = t_k_min.min(tk);
                t_k_max = t_k_max.max(tk);
                x_min = x_min.min(x);
                x_max = x_max.max(x);
                xs.push(x);
                ys.push(y);
            }
        }
    }

    let n = xs.len();
    if n < 2 {
        return Err(CoreError::InvalidSpec(format!(
            "arrhenius requires at least 2 finite points with T_K > 0 and k > 0, got {n}"
        )));
    }

    let ols = ols_linear_fit(&xs, &ys).ok_or_else(|| {
        CoreError::InvalidSpec(
            "arrhenius temperatures have zero variance; cannot fit linear regression".to_string(),
        )
    })?;
    let (slope, intercept, r_squared) = (ols.slope, ols.intercept, ols.r_squared);
    let nf = n as f64;
    let se_resid = (n >= 3).then(|| (ols.sse / (n - 2) as f64).sqrt());
    let se_slope = se_resid.map(|s| s / ols.sxx.sqrt());

    // Recover physical activation parameters.
    let (ea_kj_mol, ea_se_kj_mol, pre_exponential, delta_h_kj_mol, delta_s_j_mol_k) = match cfg.mode
    {
        ArrheniusMode::ArrheniusLn => (
            -slope * GAS_CONSTANT_R,
            se_slope.map(|sm| sm * GAS_CONSTANT_R),
            intercept.exp(),
            None,
            None,
        ),
        ArrheniusMode::ArrheniusLog10 => (
            -slope * GAS_CONSTANT_R * LN_10,
            se_slope.map(|sm| sm * GAS_CONSTANT_R * LN_10),
            10.0_f64.powf(intercept),
            None,
            None,
        ),
        ArrheniusMode::Eyring => {
            let dh = -slope * GAS_CONSTANT_R;
            let ds = GAS_CONSTANT_R * (intercept - (BOLTZMANN_KB / PLANCK_H).ln());
            (
                dh,
                se_slope.map(|sm| sm * GAS_CONSTANT_R),
                intercept.exp(),
                Some(dh),
                Some(ds),
            )
        }
    };

    ax.config.xscale = ScaleKind::Linear;
    ax.config.yscale = ScaleKind::Linear;
    ax.config
        .xlabel
        .get_or_insert_with(|| "Inverse temperature ($1000/T$, K$^{-1}$)".to_string());
    if ax.config.ylabel.is_none() {
        let ylbl = match cfg.mode {
            ArrheniusMode::ArrheniusLn => "Natural log rate constant ($\\ln k$)",
            ArrheniusMode::ArrheniusLog10 => "Log rate constant ($\\log_{10} k$)",
            ArrheniusMode::Eyring => "Eyring ordinate ($\\ln(k/T)$)",
        };
        ax.config.ylabel = Some(ylbl.to_string());
    }

    let col = cfg.color.unwrap_or_else(|| ax.next_cycle_color(theme));
    let fit_col = cfg.fit_color.unwrap_or(col);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let base_z = cfg.zorder.unwrap_or(ax.series.len() as i32);

    // Emit pointwise Student-t confidence band when n >= 3.
    if cfg.show_confidence_band
        && let Some(s_e) = se_resid
    {
        let t_crit = student_t_critical(cfg.confidence_level, n - 2);
        const N_GRID: usize = 64;
        let (mut gx, mut y_lo, mut y_hi) = (
            Vec::with_capacity(N_GRID + 1),
            Vec::with_capacity(N_GRID + 1),
            Vec::with_capacity(N_GRID + 1),
        );
        for k in 0..=N_GRID {
            let x0 = x_min + (k as f64) / (N_GRID as f64) * (x_max - x_min);
            let y_hat = slope * x0 + intercept;
            let half = t_crit * s_e * (1.0 / nf + (x0 - ols.mean_x).powi(2) / ols.sxx).sqrt();
            gx.push(x0);
            y_lo.push(y_hat - half);
            y_hi.push(y_hat + half);
        }
        ax.series.push(make_fill_between(
            gx,
            y_lo,
            y_hi,
            fit_col,
            cfg.band_alpha,
            base_z,
        ));
    }

    // Emit exact OLS regression line and experimental data scatter points.
    ax.series.push(make_line_series(
        vec![x_min, x_max],
        vec![slope * x_min + intercept, slope * x_max + intercept],
        fit_col,
        cfg.linewidth,
        LineStyle::Solid,
        0.95,
        cfg.fit_label.clone(),
        base_z + 1,
    ));
    ax.series.push(make_scatter_series(
        xs,
        ys,
        vec![cfg.marker_size; n],
        col,
        MarkerShape::Circle,
        Some(bg),
        1.0,
        0.95,
        cfg.data_label.clone(),
        base_z + 2,
    ));

    // Compute top-axis Celsius ticks and attach SecondaryAxisSpec.
    let top_celsius_ticks =
        compute_arrhenius_celsius_ticks(t_k_min, t_k_max, cfg.top_celsius_ticks.as_deref());
    if cfg.show_top_celsius_axis && !top_celsius_ticks.is_empty() {
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: Side::Top,
            tick_values: top_celsius_ticks.iter().map(|t| t.x_position).collect(),
            tick_labels: top_celsius_ticks.iter().map(|t| t.label.clone()).collect(),
            label: Some("Temperature ($T$, $^{\\circ}$C)".to_string()),
        });
    }

    // Emit R^2 and kinetics parameters badge.
    if cfg.show_badge {
        let badge_fs = sanitize_positive(cfg.badge_fontsize, 8.0);
        let fmt_energy = |sym: &str, val: f64| match ea_se_kj_mol {
            Some(se) if se.is_finite() && se > 1e-6 => {
                format!("${sym} = {val:.2} \\pm {se:.2}$ kJ/mol")
            }
            _ => format!("${sym} = {val:.2}$ kJ/mol"),
        };
        let badge_text = match cfg.mode {
            ArrheniusMode::ArrheniusLn | ArrheniusMode::ArrheniusLog10 => {
                let ea_line = fmt_energy("E_{\\mathrm{a}}", ea_kj_mol);
                let a_str = if pre_exponential.is_finite() && pre_exponential > 0.0 {
                    format_sci_mathtext(pre_exponential)
                } else {
                    let log10_a = match cfg.mode {
                        ArrheniusMode::ArrheniusLn | ArrheniusMode::Eyring => intercept / LN_10,
                        ArrheniusMode::ArrheniusLog10 => intercept,
                    };
                    format_sci_from_log10(log10_a, false)
                };
                format!("{ea_line}\n$A = {a_str}$\n$R^2 = {r_squared:.4}$")
            }
            ArrheniusMode::Eyring => {
                let dh_line =
                    fmt_energy("\\Delta H^{\\ddagger}", delta_h_kj_mol.unwrap_or(ea_kj_mol));
                let ds = delta_s_j_mol_k.unwrap_or(0.0);
                format!(
                    "{dh_line}\n$\\Delta S^{{\\ddagger}} = {ds:.2}$ J/(mol K)\n$R^2 = {r_squared:.4}$"
                )
            }
        };
        let (bx, align) = if slope <= 0.0 {
            (0.96, TextAlign::Right)
        } else {
            (0.04, TextAlign::Left)
        };
        ax.annotations.push(make_badge_annotation(
            badge_text,
            bx,
            0.95,
            align,
            TextVAlign::Top,
            badge_fs,
            theme,
        ));
    }

    Ok(ArrheniusResult {
        mode: cfg.mode,
        n_points: n,
        slope,
        intercept,
        ea_kj_mol,
        ea_se_kj_mol,
        pre_exponential,
        delta_h_kj_mol,
        delta_s_j_mol_k,
        r_squared,
        top_celsius_ticks,
    })
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::test_axes;
    use crate::spec::SeriesSpec;

    /// Synthesize ideal Randles circuit EIS spectra `(freqs, z_real, z_imag)`.
    fn synthetic_randles(
        r_s: f64,
        r_ct: f64,
        c_dl: f64,
        n: usize,
        log_f_start: f64,
        log_f_span: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let (mut freqs, mut zr, mut zi) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        for k in 0..n {
            let f = 10.0_f64.powf(log_f_start - log_f_span * (k as f64) / ((n - 1) as f64));
            let w = 2.0 * PI * f;
            let denom = 1.0 + (w * r_ct * c_dl).powi(2);
            freqs.push(f);
            zr.push(r_s + r_ct / denom);
            zi.push(-(w * r_ct * r_ct * c_dl) / denom);
        }
        (freqs, zr, zi)
    }

    /// Synthesize a realistic single-cycle reversible CV loop with known peak potentials.
    fn synthetic_cv(e_pa: f64, e_pc: f64) -> (Vec<f64>, Vec<f64>) {
        let mut e = Vec::new();
        let mut i = Vec::new();
        let n_half = 200usize;
        // Forward oxidative sweep: -0.2 V -> +0.8 V
        for k in 0..=n_half {
            let ek = -0.2 + 1.0 * (k as f64) / (n_half as f64);
            let peak = 2.5 * (-((ek - e_pa) / 0.08).powi(2)).exp();
            let diff = 0.4 / (1.0 + (-12.0 * (ek - e_pa)).exp());
            e.push(ek);
            i.push(peak + diff);
        }
        // Reverse reductive sweep: +0.8 V -> -0.2 V
        for k in 1..=n_half {
            let ek = 0.8 - 1.0 * (k as f64) / (n_half as f64);
            let peak = -2.4 * (-((ek - e_pc) / 0.08).powi(2)).exp();
            let diff = -0.35 / (1.0 + (12.0 * (ek - e_pc)).exp());
            e.push(ek);
            i.push(peak + diff);
        }
        (e, i)
    }

    #[test]
    fn arrhenius_recovers_ea_and_pre_exponential_to_sub_1e6() {
        let true_ea_kj_mol = 64.75_f64;
        let true_a = 3.25e11_f64;
        let temps_k = [280.0, 298.15, 315.0, 333.15, 353.15, 373.15];
        let rates: Vec<f64> = temps_k
            .iter()
            .map(|&t| true_a * (-(true_ea_kj_mol * 1000.0) / (GAS_CONSTANT_R * t)).exp())
            .collect();

        // Natural-log mode
        let mut ax_ln = test_axes();
        let theme = Theme::ultraplot();
        let res_ln = apply_arrhenius(
            &mut ax_ln,
            &temps_k,
            &rates,
            &ArrheniusConfig::default(),
            &theme,
        )
        .expect("apply_arrhenius ln");

        assert!(
            (res_ln.ea_kj_mol - true_ea_kj_mol).abs() < 1e-6,
            "Ea recovery error too large: got {}, expected {}",
            res_ln.ea_kj_mol,
            true_ea_kj_mol
        );
        let rel_a_err = (res_ln.pre_exponential - true_a).abs() / true_a;
        assert!(
            rel_a_err < 1e-6,
            "pre-exponential relative error too large: {rel_a_err}"
        );
        assert!((res_ln.r_squared - 1.0).abs() < 1e-12);
        assert_eq!(res_ln.n_points, temps_k.len());

        // Top-axis Celsius secondary axis emitted & ticks strictly ascending in 1000/T
        assert_eq!(ax_ln.config.secondary_axes.len(), 1);
        assert_eq!(ax_ln.config.secondary_axes[0].side, Side::Top);
        assert!(!res_ln.top_celsius_ticks.is_empty());
        for w in res_ln.top_celsius_ticks.windows(2) {
            assert!(w[0].x_position < w[1].x_position);
            assert!(w[0].temp_c > w[1].temp_c);
        }
        // Verify exact conversion x_position = 1000 / (temp_c + 273.15)
        for t in &res_ln.top_celsius_ticks {
            assert!((t.x_position - 1000.0 / (t.temp_c + KELVIN_OFFSET)).abs() < 1e-12);
        }

        // Confidence band + fit line + scatter emitted
        assert_eq!(ax_ln.series.len(), 3);
        assert!(matches!(ax_ln.series[0], SeriesSpec::FillBetween { .. }));
        assert!(matches!(ax_ln.series[1], SeriesSpec::Line { .. }));
        assert!(matches!(ax_ln.series[2], SeriesSpec::Scatter { .. }));
        assert_eq!(ax_ln.annotations.len(), 1);

        // Log10 mode also recovers Ea < 1e-6
        let mut ax_log10 = test_axes();
        let res_log10 = apply_arrhenius(
            &mut ax_log10,
            &temps_k,
            &rates,
            &ArrheniusConfig {
                mode: ArrheniusMode::ArrheniusLog10,
                ..ArrheniusConfig::default()
            },
            &theme,
        )
        .expect("apply_arrhenius log10");
        assert!((res_log10.ea_kj_mol - true_ea_kj_mol).abs() < 1e-6);
        assert!((res_log10.pre_exponential - true_a).abs() / true_a < 1e-6);

        // Eyring mode recovers exact dH‡ and dS‡
        let true_dh_kj = 52.4_f64;
        let true_ds_j = -48.5_f64;
        let eyring_rates: Vec<f64> = temps_k
            .iter()
            .map(|&t| {
                (BOLTZMANN_KB * t / PLANCK_H)
                    * (-(true_dh_kj * 1000.0) / (GAS_CONSTANT_R * t) + true_ds_j / GAS_CONSTANT_R)
                        .exp()
            })
            .collect();
        let mut ax_eyring = test_axes();
        let res_ey = apply_arrhenius(
            &mut ax_eyring,
            &temps_k,
            &eyring_rates,
            &ArrheniusConfig {
                mode: ArrheniusMode::Eyring,
                ..ArrheniusConfig::default()
            },
            &theme,
        )
        .expect("apply_arrhenius eyring");
        assert!((res_ey.delta_h_kj_mol.unwrap() - true_dh_kj).abs() < 1e-6);
        assert!((res_ey.delta_s_j_mol_k.unwrap() - true_ds_j).abs() < 1e-6);
    }

    #[test]
    fn cv_detects_peaks_arrows_and_respects_iupac_vs_us_conventions() {
        let (e, i) = synthetic_cv(0.35, 0.25);
        let theme = Theme::ultraplot();

        // IUPAC convention
        let mut ax_iupac = test_axes();
        let res_iupac = apply_cyclic_voltammetry(
            &mut ax_iupac,
            &e,
            &i,
            &CyclicVoltammetryConfig::default(),
            &theme,
        )
        .expect("apply_cyclic_voltammetry iupac");

        assert!(!ax_iupac.config.invert_x);
        assert!(!ax_iupac.config.invert_y);
        assert_eq!(res_iupac.arrows_emitted, 4); // 2 forward + 2 reverse

        let pa = res_iupac.anodic_peak.expect("anodic peak");
        let pc = res_iupac.cathodic_peak.expect("cathodic peak");
        assert!((pa.potential - 0.35).abs() < 0.02, "E_pa={}", pa.potential);
        assert!((pc.potential - 0.25).abs() < 0.02, "E_pc={}", pc.potential);
        assert!(pa.current > 2.0);
        assert!(pc.current < -2.0);

        let dep = res_iupac.delta_ep.expect("delta_ep");
        let e_half = res_iupac.e_half.expect("e_half");
        assert!((dep - (pa.potential - pc.potential).abs()).abs() < 1e-12);
        assert!((e_half - 0.5 * (pa.potential + pc.potential)).abs() < 1e-12);

        // Verify directional arrows are shaftless PatchSpec::Arrow
        let arrow_count = ax_iupac
            .patches
            .iter()
            .filter(|p| matches!(p, PatchSpec::Arrow { linewidth, .. } if *linewidth == 0.0))
            .count();
        assert_eq!(arrow_count, 4);

        // US convention: negative potential right, cathodic current up
        let mut ax_us = test_axes();
        let res_us = apply_cyclic_voltammetry(
            &mut ax_us,
            &e,
            &i,
            &CyclicVoltammetryConfig {
                convention: CvConvention::Us,
                ..CyclicVoltammetryConfig::default()
            },
            &theme,
        )
        .expect("apply_cyclic_voltammetry us");

        assert!(ax_us.config.invert_x);
        assert!(!ax_us.config.invert_y);
        assert_eq!(res_us.convention, CvConvention::Us);
        assert_eq!(res_us.anodic_peak, res_iupac.anodic_peak);
        assert_eq!(res_us.cathodic_peak, res_iupac.cathodic_peak);

        // Verify plotted US trace & peak markers negate IUPAC-signed current so cathodic > 0 upward
        let us_line_y = ax_us.series.iter().find_map(|s| match s {
            SeriesSpec::Line { y, .. } => Some(y),
            _ => None,
        });
        let iupac_line_y = ax_iupac.series.iter().find_map(|s| match s {
            SeriesSpec::Line { y, .. } => Some(y),
            _ => None,
        });
        let (us_y, iupac_y) = (
            us_line_y.expect("us line"),
            iupac_line_y.expect("iupac line"),
        );
        assert_eq!(us_y.len(), iupac_y.len());
        for (&yu, &yi) in us_y.iter().zip(iupac_y.iter()) {
            assert!((yu + yi).abs() < 1e-12);
        }
        let us_peak_ys: Vec<f64> = ax_us
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Scatter { y, .. } => y.first().copied(),
                _ => None,
            })
            .collect();
        assert_eq!(us_peak_ys.len(), 2);
        assert!(
            (us_peak_ys[0] + pa.current).abs() < 1e-12,
            "anodic marker should be negated in US mode"
        );
        assert!(
            (us_peak_ys[1] + pc.current).abs() < 1e-12,
            "cathodic marker should be positive in US mode"
        );
        assert!(us_peak_ys[0] < -2.0 && us_peak_ys[1] > 2.0);
    }

    #[test]
    fn nyquist_forces_equal_aspect_annotates_decades_and_fits_randles() {
        let r_s = 12.5_f64;
        let r_ct = 85.0_f64;
        let c_dl = 25e-6_f64; // 25 uF

        // Log-spaced frequencies from 100 kHz down to 0.1 Hz (6 decades, 10 pts/decade)
        let (freqs, zr, zi) = synthetic_randles(r_s, r_ct, c_dl, 61, 5.0, 6.0);

        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let cfg = NyquistConfig {
            fit_randles: true,
            ..NyquistConfig::default()
        };
        let res =
            apply_nyquist(&mut ax, &zr, &zi, Some(&freqs), &cfg, &theme).expect("apply_nyquist");

        // Forced equal aspect ratio
        assert_eq!(ax.config.aspect, Some(1.0));

        // Decade frequency callouts placed
        assert!(
            res.frequency_callouts.len() >= 4,
            "expected >= 4 decade callouts, got {}",
            res.frequency_callouts.len()
        );
        let labels: Vec<&str> = res
            .frequency_callouts
            .iter()
            .map(|c| c.label.as_str())
            .collect();
        assert!(labels.contains(&"100 kHz"), "labels={labels:?}");
        assert!(labels.contains(&"1 kHz"), "labels={labels:?}");
        assert!(labels.contains(&"10 Hz"), "labels={labels:?}");
        assert!(labels.contains(&"0.1 Hz"), "labels={labels:?}");

        // Exact Randles semicircle recovery
        let fit = res.randles_fit.expect("randles fit");
        assert!((fit.r_s - r_s).abs() < 1e-6, "r_s={}", fit.r_s);
        assert!((fit.r_ct - r_ct).abs() < 1e-6, "r_ct={}", fit.r_ct);
        assert!(
            (fit.c_dl.unwrap() - c_dl).abs() / c_dl < 1e-6,
            "c_dl={:?}",
            fit.c_dl
        );
        assert!((fit.r_squared - 1.0).abs() < 1e-9);
    }

    #[test]
    fn bode_helpers_configure_scales_and_compute_exact_magnitude_and_phase() {
        let freqs = [1.0, 10.0, 100.0, 1000.0];
        let zr = [100.0, 100.0, 100.0, 100.0];
        let zi = [-100.0, -100.0, -100.0, -100.0]; // -45 deg phase, |Z| = 100 * sqrt(2)
        let theme = Theme::ultraplot();

        let mut ax_mag = test_axes();
        let mag = apply_bode_magnitude(
            &mut ax_mag,
            &freqs,
            &zr,
            &zi,
            &BodeConfig::default(),
            &theme,
        )
        .expect("bode mag");
        assert_eq!(ax_mag.config.xscale, ScaleKind::Log { base: 10.0 });
        assert_eq!(ax_mag.config.yscale, ScaleKind::Log { base: 10.0 });
        assert_eq!(mag.magnitudes.len(), 4);
        assert!((mag.magnitudes[0] - 100.0 * 2.0_f64.sqrt()).abs() < 1e-9);

        let mut ax_phase = test_axes();
        let ph = apply_bode_phase(
            &mut ax_phase,
            &freqs,
            &zr,
            &zi,
            &BodeConfig {
                show_45deg_line: true,
                ..BodeConfig::default()
            },
            &theme,
        )
        .expect("bode phase");
        assert_eq!(ax_phase.config.xscale, ScaleKind::Log { base: 10.0 });
        assert_eq!(ax_phase.config.yscale, ScaleKind::Linear);
        assert!((ph.phase_deg[0] - 45.0).abs() < 1e-9);
        assert_eq!(ax_phase.patches.len(), 1);
    }

    #[test]
    fn student_t_critical_matches_standard_table() {
        // Two-sided 95% CI critical values
        assert!((student_t_critical(0.95, 1) - 12.706_204_7).abs() < 1e-5);
        assert!((student_t_critical(0.95, 5) - 2.570_581_8).abs() < 1e-5);
        assert!((student_t_critical(0.95, 10) - 2.228_138_9).abs() < 1e-5);
        assert!((student_t_critical(0.95, 30) - 2.042_272_5).abs() < 1e-5);
    }

    #[test]
    fn nyquist_randles_fit_handles_warburg_tail() {
        let r_s = 10.0_f64;
        let r_ct = 50.0_f64;
        let c_dl = 20e-6_f64;
        let mut zr = Vec::new();
        let mut zi = Vec::new();
        // Semicircle from high to moderate frequency
        for k in 0..=40 {
            let theta = PI * (1.0 - (k as f64) / 40.0);
            let x = r_s + 0.5 * r_ct + 0.5 * r_ct * theta.cos();
            let y = 0.5 * r_ct * theta.sin();
            zr.push(x);
            zi.push(-y);
        }
        // Add a 45-degree Warburg diffusion tail beyond R_s + R_ct
        for k in 1..=12 {
            let w = (k as f64) * 3.0;
            zr.push(r_s + r_ct + w);
            zi.push(-w);
        }
        let mut ax = test_axes();
        let theme = Theme::ultraplot();
        let res = apply_nyquist(
            &mut ax,
            &zr,
            &zi,
            None,
            &NyquistConfig {
                fit_randles: true,
                ..NyquistConfig::default()
            },
            &theme,
        )
        .expect("nyquist with warburg");
        let fit = res.randles_fit.expect("randles fit");
        assert!((fit.r_s - r_s).abs() < 1e-3, "r_s={}", fit.r_s);
        assert!((fit.r_ct - r_ct).abs() < 1e-3, "r_ct={}", fit.r_ct);
        let _ = c_dl;
    }

    #[test]
    fn handles_nan_inf_empty_and_mismatched_inputs_without_panicking() {
        let theme = Theme::ultraplot();

        // Empty inputs
        let mut ax = test_axes();
        let cv = apply_cyclic_voltammetry(
            &mut ax,
            &[],
            &[],
            &CyclicVoltammetryConfig::default(),
            &theme,
        )
        .expect("empty cv");
        assert!(cv.anodic_peak.is_none());
        let nyq = apply_nyquist(&mut ax, &[], &[], None, &NyquistConfig::default(), &theme)
            .expect("empty nyquist");
        assert!(nyq.randles_fit.is_none());
        assert_eq!(ax.config.aspect, Some(1.0));

        // NaN / Inf inputs
        let mut ax2 = test_axes();
        let nan_arr = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        apply_cyclic_voltammetry(
            &mut ax2,
            &nan_arr,
            &nan_arr,
            &CyclicVoltammetryConfig::default(),
            &theme,
        )
        .expect("nan cv");
        apply_nyquist(
            &mut ax2,
            &nan_arr,
            &nan_arr,
            Some(&nan_arr),
            &NyquistConfig::default(),
            &theme,
        )
        .expect("nan nyquist");
        apply_bode_magnitude(
            &mut ax2,
            &nan_arr,
            &nan_arr,
            &nan_arr,
            &BodeConfig::default(),
            &theme,
        )
        .expect("nan bode mag");
        apply_bode_phase(
            &mut ax2,
            &nan_arr,
            &nan_arr,
            &nan_arr,
            &BodeConfig::default(),
            &theme,
        )
        .expect("nan bode phase");
        assert!(
            apply_arrhenius(
                &mut ax2,
                &nan_arr,
                &nan_arr,
                &ArrheniusConfig::default(),
                &theme
            )
            .is_err()
        );

        // Length mismatches
        assert!(
            apply_cyclic_voltammetry(
                &mut ax2,
                &[0.0, 1.0],
                &[0.0],
                &CyclicVoltammetryConfig::default(),
                &theme
            )
            .is_err()
        );
        assert!(
            apply_nyquist(
                &mut ax2,
                &[1.0, 2.0],
                &[1.0],
                None,
                &NyquistConfig::default(),
                &theme
            )
            .is_err()
        );
        assert!(
            apply_bode_magnitude(
                &mut ax2,
                &[1.0],
                &[1.0, 2.0],
                &[1.0],
                &BodeConfig::default(),
                &theme
            )
            .is_err()
        );
        assert!(
            apply_arrhenius(
                &mut ax2,
                &[300.0, 310.0],
                &[1.0],
                &ArrheniusConfig::default(),
                &theme
            )
            .is_err()
        );
    }

    #[test]
    fn randles_fit_handles_large_series_resistance_without_cancellation() {
        // R_s = 1e8 Ohm >> R_ct = 10 Ohm previously suffered catastrophic cancellation.
        let (r_s, r_ct, c_dl) = (1.0e8_f64, 10.0_f64, 10e-6_f64);
        let (freqs, zr, zi) = synthetic_randles(r_s, r_ct, c_dl, 41, 5.0, 5.0);
        let neg_zi: Vec<f64> = zi.iter().map(|&v| -v).collect();

        let fit = fit_randles_semicircle(&zr, &neg_zi, Some(&freqs), None)
            .expect("high-Rs Randles fit must succeed");
        assert!(
            (fit.r_s - r_s).abs() < 1e-4,
            "r_s={}, expected={r_s}",
            fit.r_s
        );
        assert!(
            (fit.r_ct - r_ct).abs() < 1e-4,
            "r_ct={}, expected={r_ct}",
            fit.r_ct
        );
        assert!(
            (fit.c_dl.expect("c_dl") - c_dl).abs() / c_dl < 1e-4,
            "c_dl={:?}, expected={c_dl}",
            fit.c_dl
        );
        assert!(fit.r_squared > 0.9999, "r_squared={}", fit.r_squared);
    }

    #[test]
    fn randles_fit_handles_micro_ohm_small_impedance_spectra() {
        // Small-impedance spectrum (R_ct = 1e-8 Ohm) previously failed unscaled cutoffs.
        let (r_s, r_ct, c_dl) = (2.0e-9_f64, 1.0e-8_f64, 5.0e3_f64);
        let (freqs, zr, zi) = synthetic_randles(r_s, r_ct, c_dl, 41, 6.0, 5.0);
        let neg_zi: Vec<f64> = zi.iter().map(|&v| -v).collect();

        let fit = fit_randles_semicircle(&zr, &neg_zi, Some(&freqs), None)
            .expect("micro-ohm Randles fit must succeed");
        assert!(
            (fit.r_s - r_s).abs() / r_ct < 1e-6,
            "r_s={}, expected={r_s}",
            fit.r_s
        );
        assert!(
            (fit.r_ct - r_ct).abs() / r_ct < 1e-6,
            "r_ct={}, expected={r_ct}",
            fit.r_ct
        );
        assert!(
            (fit.c_dl.expect("c_dl") - c_dl).abs() / c_dl < 1e-6,
            "c_dl={:?}, expected={c_dl}",
            fit.c_dl
        );
        assert!((fit.r_squared - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cv_cathodic_positive_keeps_invert_y_false_and_aligns_arrows_and_annotations() {
        let (e, i_iupac) = synthetic_cv(0.35, 0.25);
        let i_cath_pos: Vec<f64> = i_iupac.iter().map(|&v| -v).collect();
        let theme = Theme::ultraplot();

        // IUPAC with cathodic_positive = true: negate plotted y so anodic is positive upward
        let mut ax_iupac = test_axes();
        let res_iupac = apply_cyclic_voltammetry(
            &mut ax_iupac,
            &e,
            &i_cath_pos,
            &CyclicVoltammetryConfig {
                convention: CvConvention::Iupac,
                cathodic_positive: true,
                ..CyclicVoltammetryConfig::default()
            },
            &theme,
        )
        .expect("iupac cathodic_positive");
        assert!(!ax_iupac.config.invert_x);
        assert!(!ax_iupac.config.invert_y);
        let pa = res_iupac.anodic_peak.expect("anodic peak");
        let pc = res_iupac.cathodic_peak.expect("cathodic peak");
        // Raw input sign preserved in CvPeak; plotted markers flipped to IUPAC (+anodic up)
        assert!(pa.current < -2.0);
        assert!(pc.current > 2.0);
        let plotted_scatters: Vec<f64> = ax_iupac
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Scatter { y, .. } => y.first().copied(),
                _ => None,
            })
            .collect();
        assert_eq!(plotted_scatters.len(), 2);
        assert!(plotted_scatters[0] > 2.0 && plotted_scatters[1] < -2.0);

        // US with cathodic_positive = true: already cathodic-positive upward, no negation
        let mut ax_us = test_axes();
        let _res_us = apply_cyclic_voltammetry(
            &mut ax_us,
            &e,
            &i_cath_pos,
            &CyclicVoltammetryConfig {
                convention: CvConvention::Us,
                cathodic_positive: true,
                ..CyclicVoltammetryConfig::default()
            },
            &theme,
        )
        .expect("us cathodic_positive");
        assert!(ax_us.config.invert_x);
        assert!(!ax_us.config.invert_y);
        let us_scatters: Vec<f64> = ax_us
            .series
            .iter()
            .filter_map(|s| match s {
                SeriesSpec::Scatter { y, .. } => y.first().copied(),
                _ => None,
            })
            .collect();
        assert_eq!(us_scatters.len(), 2);
        assert!(us_scatters[0] < -2.0 && us_scatters[1] > 2.0);
    }

    #[test]
    fn cv_single_sweep_lsv_does_not_emit_spurious_opposite_peak_or_e_half() {
        // Pure oxidative linear sweep starting at I = 0
        let n = 100usize;
        let e_ox: Vec<f64> = (0..=n)
            .map(|k| -0.2 + 1.0 * (k as f64) / (n as f64))
            .collect();
        let i_ox: Vec<f64> = e_ox
            .iter()
            .map(|&ek| {
                if ek <= -0.15 {
                    0.0
                } else {
                    2.5 * (-((ek - 0.35) / 0.08).powi(2)).exp()
                }
            })
            .collect();

        let mut ax_ox = test_axes();
        let theme = Theme::ultraplot();
        let res_ox = apply_cyclic_voltammetry(
            &mut ax_ox,
            &e_ox,
            &i_ox,
            &CyclicVoltammetryConfig::default(),
            &theme,
        )
        .expect("oxidative LSV");

        assert!(res_ox.anodic_peak.is_some());
        assert!(
            res_ox.cathodic_peak.is_none(),
            "oxidative LSV must not invent a cathodic peak"
        );
        assert!(res_ox.delta_ep.is_none());
        assert!(res_ox.e_half.is_none());
        assert!(res_ox.peak_current_ratio.is_none());
        assert!(
            !ax_ox
                .patches
                .iter()
                .any(|p| matches!(p, PatchSpec::VLine { .. })),
            "oxidative LSV must not emit an E_1/2 guide line"
        );
        assert!(
            !ax_ox
                .annotations
                .iter()
                .any(|a| a.text.contains("E_{\\mathrm{pc}}")),
            "oxidative LSV must not annotate E_pc"
        );

        // Pure reductive linear sweep starting at I = 0
        let e_red: Vec<f64> = e_ox.iter().copied().rev().collect();
        let i_red: Vec<f64> = i_ox.iter().copied().rev().map(|v| -v).collect();
        let mut ax_red = test_axes();
        let res_red = apply_cyclic_voltammetry(
            &mut ax_red,
            &e_red,
            &i_red,
            &CyclicVoltammetryConfig::default(),
            &theme,
        )
        .expect("reductive LSV");
        assert!(res_red.anodic_peak.is_none());
        assert!(res_red.cathodic_peak.is_some());
        assert!(res_red.delta_ep.is_none());
        assert!(res_red.e_half.is_none());
    }

    #[test]
    fn nyquist_resets_log_scales_keeps_summit_headroom_and_places_badge_top_left() {
        let (r_s, r_ct, c_dl) = (10.0_f64, 80.0_f64, 20e-6_f64);
        let (mut freqs, mut zr, mut zi) = synthetic_randles(r_s, r_ct, c_dl, 61, 5.0, 6.0);
        // Append a 45-degree Warburg tail in upper right
        for k in 1..=10 {
            let w = (k as f64) * 3.5;
            freqs.push(0.1 / (1.0 + k as f64));
            zr.push(r_s + r_ct + w);
            zi.push(-w);
        }

        let mut ax = test_axes();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        let theme = Theme::ultraplot();
        let _res = apply_nyquist(
            &mut ax,
            &zr,
            &zi,
            Some(&freqs),
            &NyquistConfig {
                fit_randles: true,
                show_fit_badge: true,
                ..NyquistConfig::default()
            },
            &theme,
        )
        .expect("nyquist on reused log axes");

        // Log scales reset to Linear
        assert_eq!(ax.config.xscale, ScaleKind::Linear);
        assert_eq!(ax.config.yscale, ScaleKind::Linear);
        assert_eq!(ax.config.aspect, Some(1.0));

        // Fit badge placed at top-left (clear of upper-right Warburg tail)
        let badge = ax
            .annotations
            .iter()
            .find(|a| a.in_axes_fraction && a.text.contains("R_{\\mathrm{ct}}"))
            .expect("fit badge");
        assert!((badge.x - 0.04).abs() < 1e-12);
        assert!((badge.y - 0.95).abs() < 1e-12);
        assert_eq!(badge.align, TextAlign::Left);

        // Summit frequency callout sits well inside auto top margin
        let y_max = zi.iter().map(|&v| -v).fold(0.0_f64, f64::max);
        let y_min = zi.iter().map(|&v| -v).fold(f64::INFINITY, f64::min);
        let y_span = y_max - y_min;
        let auto_top = y_max + ax.config.margin_y.unwrap_or(0.05) * y_span;
        let max_callout_y = ax
            .annotations
            .iter()
            .filter(|a| !a.in_axes_fraction)
            .map(|a| a.y)
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            max_callout_y + 0.10 * y_span <= auto_top + 1e-9,
            "callout y={max_callout_y} should have headroom below auto_top={auto_top}"
        );
    }

    #[test]
    fn arrhenius_resets_log_scales_formats_overflow_a_and_sub_1k_celsius_ticks() {
        // 1. Non-finite format_sci_mathtext never silently returns "0"
        assert_eq!(format_sci_mathtext(f64::NAN), "\\mathrm{NaN}");
        assert_eq!(format_sci_mathtext(f64::INFINITY), "\\infty");
        assert_eq!(format_sci_mathtext(f64::NEG_INFINITY), "-\\infty");
        assert_eq!(
            format_sci_from_log10(800.0 / LN_10, false),
            "2.73 \\times 10^{347}"
        );

        // 2. Arrhenius with intercept = 800.0 (exp(800) overflows f64) on previously-log axes
        let temps_k = [298.35, 298.50, 298.65, 298.80]; // sub-1 K span (25.20 C .. 25.65 C)
        let slope = -230.0_f64;
        let intercept = 800.0_f64;
        let rates: Vec<f64> = temps_k
            .iter()
            .map(|&t| (intercept + slope * (1000.0 / t)).exp())
            .collect();

        let mut ax = test_axes();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        let theme = Theme::ultraplot();
        let res = apply_arrhenius(
            &mut ax,
            &temps_k,
            &rates,
            &ArrheniusConfig::default(),
            &theme,
        )
        .expect("arrhenius overflow A + sub-1K");

        // Log scales reset to Linear
        assert_eq!(ax.config.xscale, ScaleKind::Linear);
        assert_eq!(ax.config.yscale, ScaleKind::Linear);

        // Overflowing pre-exponential badge prints exact 2.73 \times 10^{347}, never "$A = 0$"
        let badge = ax.annotations.first().expect("arrhenius badge");
        assert!(
            !badge.text.contains("$A = 0$"),
            "badge must not print $A = 0$: {}",
            badge.text
        );
        assert!(
            badge.text.contains("$A = 2.73 \\times 10^{347}$"),
            "unexpected badge text: {}",
            badge.text
        );

        // Sub-1 K top Celsius ticks: >= 2 ticks strictly inside [t_k_min, t_k_max]
        let t_min = 298.35_f64;
        let t_max = 298.80_f64;
        assert!(
            res.top_celsius_ticks.len() >= 2,
            "expected >= 2 sub-1 K ticks, got {:?}",
            res.top_celsius_ticks
        );
        for tick in &res.top_celsius_ticks {
            let tk = tick.temp_c + KELVIN_OFFSET;
            assert!(
                tk >= t_min && tk <= t_max,
                "tick {} C ({tk} K) outside [{t_min}, {t_max}]",
                tick.temp_c
            );
            assert!(
                tick.label.contains('.'),
                "expected decimal Celsius label on sub-1 K span, got {:?}",
                tick.label
            );
        }

        // Ultra-narrow sub-0.01 K fallback also stays strictly inside [t_k_min, t_k_max]
        let narrow = compute_arrhenius_celsius_ticks(298.30, 298.305, None);
        assert!(narrow.len() >= 2, "narrow ticks={narrow:?}");
        for tick in &narrow {
            let tk = tick.temp_c + KELVIN_OFFSET;
            assert!(
                tk >= 298.30 && tk <= 298.305,
                "narrow tick {tk} K outside [298.30, 298.305]"
            );
        }
    }
}
