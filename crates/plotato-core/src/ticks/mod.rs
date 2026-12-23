use crate::scale::{ScaleKind, scale_normalize};
use chrono::{DateTime, Datelike, FixedOffset, NaiveDate, Timelike};
use serde::{Deserialize, Serialize};

mod formatters;
mod locators;
mod scale_locators;

pub use formatters::*;
use locators::*;
pub use scale_locators::*;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tick {
    pub value: f64,
    pub label: String,
    pub is_major: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TickResult {
    pub major: Vec<Tick>,
    pub minor: Vec<f64>,
    pub step: f64,
}

fn default_ten() -> f64 {
    10.0
}

fn default_true() -> bool {
    true
}

fn default_one_usize() -> usize {
    1
}

fn default_three_usize() -> usize {
    3
}

fn default_one() -> f64 {
    1.0
}

fn default_hundred() -> f64 {
    100.0
}

fn default_pct() -> String {
    "%".to_string()
}

/// Declarative, serializable tick locator specification (live Rust equivalent of
/// UltraPlot/Matplotlib locators).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LocatorSpec {
    Auto,
    Null,
    MaxN {
        nbins: usize,
    },
    Multiple {
        base: f64,
        #[serde(default)]
        offset: f64,
    },
    Linear {
        numticks: usize,
    },
    Fixed(Vec<f64>),
    Discrete {
        values: Vec<f64>,
        nbins: Option<usize>,
    },
    Log {
        #[serde(default = "default_ten")]
        base: f64,
    },
    /// Calendar-aware date/time locator (Unix seconds).
    DateTime {
        /// Optional fixed interval name: "year", "month", "day", "hour", "minute", "second", or None for auto.
        #[serde(default)]
        interval: Option<String>,
        /// Optional target tick count (defaults to caller target_count).
        #[serde(default)]
        count: Option<usize>,
    },
}

/// Declarative, serializable tick formatter specification (live Rust equivalent of
/// UltraPlot/Matplotlib formatters).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FormatterSpec {
    Auto {
        #[serde(default = "default_true")]
        zerotrim: bool,
        #[serde(default)]
        prefix: String,
        #[serde(default)]
        suffix: String,
    },
    Null,
    Simple {
        precision: Option<usize>,
        #[serde(default = "default_true")]
        zerotrim: bool,
        #[serde(default)]
        prefix: String,
        #[serde(default)]
        suffix: String,
    },
    Sci {
        #[serde(default = "default_one_usize")]
        precision: usize,
    },
    SigFig {
        #[serde(default = "default_three_usize")]
        sigfig: usize,
        #[serde(default = "default_one")]
        base: f64,
        #[serde(default = "default_true")]
        zerotrim: bool,
    },
    Percent {
        #[serde(default = "default_hundred")]
        xmax: f64,
        decimals: Option<usize>,
        #[serde(default = "default_pct")]
        symbol: String,
    },
    Frac {
        #[serde(default)]
        symbol: String,
        #[serde(default = "default_one")]
        number: f64,
    },
    Degree {
        #[serde(default)]
        dms: bool,
        #[serde(default)]
        is_lon: Option<bool>,
    },
    Fixed(Vec<String>),
    /// Calendar date/time formatter using chrono `strftime` syntax and optional UTC offset.
    DateTime {
        /// Optional strftime format string (e.g. `"%Y-%m-%d"`, `"%b %Y"`, `"%H:%M"`). None = adaptive concise format.
        #[serde(default)]
        format: Option<String>,
        /// Optional UTC timezone offset in seconds (e.g. `3600` for UTC+1, `-18000` for UTC-5). Defaults to 0 (UTC).
        #[serde(default)]
        tz_offset_secs: i32,
    },
}

/// Compute human-friendly major/minor ticks for any `ScaleKind`.
pub fn compute_ticks(min: f64, max: f64, scale: &ScaleKind, target_count: usize) -> TickResult {
    let n = target_count.max(2);

    match scale {
        ScaleKind::Categorical(labels) => compute_categorical_ticks(min, max, labels),
        ScaleKind::Log { base } => compute_log_ticks(min, max, *base, n),
        ScaleKind::Symlog {
            linthresh,
            linscale,
            base,
        } => compute_symlog_ticks(min, max, *linthresh, *linscale, *base, n),
        ScaleKind::DateTime => compute_datetime_ticks(min, max, n),
        ScaleKind::Linear | ScaleKind::Power { .. } => compute_linear_ticks(min, max, n, scale),
        ScaleKind::Logit => compute_logit_ticks(min, max, n),
        ScaleKind::Inverse => compute_inverse_ticks(min, max, n),
        ScaleKind::SineLat | ScaleKind::MercatorLat { .. } => compute_lat_ticks(min, max, n, scale),
        ScaleKind::Exp { a, inverse, .. } => compute_exp_ticks(min, max, *a, *inverse, n, scale),
        ScaleKind::Cutoff { thresholds, scales } => {
            compute_cutoff_ticks(min, max, thresholds, scales, n, scale)
        }
        ScaleKind::Asinh { linear_width } => compute_asinh_ticks(min, max, *linear_width, n),
        ScaleKind::Logicle { t, w, m, a } => compute_logicle_ticks(min, max, *t, *w, *m, *a, n),
    }
}

fn normalize_range(min: f64, max: f64) -> Option<(f64, f64)> {
    if !min.is_finite() || !max.is_finite() {
        return None;
    }
    let (lo, hi) = if min <= max { (min, max) } else { (max, min) };
    Some((lo, hi))
}

fn clean_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

fn pow10_scaled(k: i64, mult_int: i64, exp10: i32) -> f64 {
    let num = match k.checked_mul(mult_int) {
        Some(p) => p as f64,
        None => (k as f64) * (mult_int as f64),
    };
    let v = if exp10 >= 0 {
        num * 10_f64.powi(exp10)
    } else if exp10 >= -308 {
        num / 10_f64.powi(-exp10)
    } else {
        num * 10_f64.powi(exp10)
    };
    clean_zero(v)
}

fn nice_linear_step(lo: f64, hi: f64, target_count: usize) -> (f64, i64, i32, usize) {
    let nbins = target_count.saturating_sub(1).max(1) as f64;
    let span = hi - lo;
    let raw_step = if span.is_finite() {
        span / nbins
    } else {
        (hi / nbins) - (lo / nbins)
    };
    let base_exp = raw_step.log10().floor() as i32;

    // Candidate nice multipliers and their minor subdivision counts (4 or 5),
    // matching Matplotlib/UltraPlot AutoLocator (`steps=[1, 2, 2.5, 5, 10]`).
    const CANDIDATES: &[(f64, i64, i32, usize)] = &[
        (1.0, 1, 0, 5),
        (2.0, 2, 0, 4),
        (2.5, 25, -1, 5),
        (5.0, 5, 0, 5),
    ];

    let mut table: Vec<(f64, i64, i32, usize)> = Vec::with_capacity(20);
    for exp_offset in -2..=2 {
        let exp = base_exp.saturating_add(exp_offset);
        for &(mult, mult_int, mult_exp_shift, sub_divs) in CANDIDATES {
            let step = mult * 10_f64.powi(exp);
            if step.is_finite() && step > 0.0 {
                table.push((step, mult_int, exp + mult_exp_shift, sub_divs));
            }
        }
    }
    if table.is_empty() {
        return (10_f64.powi(base_exp), 1_i64, base_exp, 5_usize);
    }

    // Pick the smallest nice step >= raw_step (matching Matplotlib MaxNLocator),
    // then walk downward if needed so at least 2 ticks fall inside [lo, hi].
    let thresh = raw_step * (1.0 - 1e-9);
    let start_idx = table
        .iter()
        .position(|&(step, _, _, _)| step >= thresh)
        .unwrap_or(table.len() - 1);

    let eps = 1e-9;
    for &(step, mult_int, exp10, sub_divs) in table[..=start_idx].iter().rev() {
        let k_start_f = (lo / step - eps).ceil();
        let k_end_f = (hi / step + eps).floor();
        if k_start_f.is_finite() && k_end_f.is_finite() && k_end_f >= k_start_f + 1.0 {
            return (step, mult_int, exp10, sub_divs);
        }
    }

    table[start_idx]
}

/// Compute major/minor ticks using optional declarative [`LocatorSpec`] and [`FormatterSpec`].
pub fn compute_ticks_with_spec(
    min: f64,
    max: f64,
    scale: &ScaleKind,
    target_count: usize,
    locator: Option<&LocatorSpec>,
    formatter: Option<&FormatterSpec>,
) -> TickResult {
    let mut res = match locator {
        None | Some(LocatorSpec::Auto) => compute_ticks(min, max, scale, target_count),
        Some(LocatorSpec::Null) => TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        },
        Some(LocatorSpec::MaxN { nbins }) => compute_ticks(min, max, scale, (*nbins).max(1) + 1),
        Some(LocatorSpec::Multiple { base, offset }) => {
            if !base.is_finite() || *base <= 0.0 {
                compute_ticks(min, max, scale, target_count)
            } else if let Some((lo, hi)) = normalize_range(min, max) {
                const MAX_MULTIPLE_TICKS: u128 = 1000;
                const SAFE_I128_BOUND: f64 = 1e30;
                let off = if offset.is_finite() { *offset } else { 0.0 };
                let step = *base;
                let tol = step * 1e-9;
                let raw_start = (lo - off - tol) / step;
                let raw_end = (hi - off + tol) / step;
                let mut major = Vec::new();
                let eff_step = if raw_start.is_finite()
                    && raw_end.is_finite()
                    && raw_start.abs() <= SAFE_I128_BOUND
                    && raw_end.abs() <= SAFE_I128_BOUND
                {
                    let k_start = raw_start.ceil() as i128;
                    let k_end = raw_end.floor() as i128;
                    if k_end >= k_start {
                        let span_k = (k_end - k_start) as u128 + 1;
                        let stride = if span_k > MAX_MULTIPLE_TICKS {
                            (span_k / MAX_MULTIPLE_TICKS).max(1) as i128
                        } else {
                            1
                        };
                        let eff = step * (stride as f64);
                        let mut k = k_start;
                        while k <= k_end {
                            let v = clean_zero(off + (k as f64) * step);
                            if v.is_finite() && v >= lo - tol && v <= hi + tol {
                                major.push(Tick {
                                    value: v,
                                    label: format_tick(v, scale, eff),
                                    is_major: true,
                                });
                            }
                            k += stride;
                        }
                        eff
                    } else {
                        step
                    }
                } else {
                    // Span or step exceeds safe integer indexing; clamp cleanly in f64.
                    let eff = ((hi / MAX_MULTIPLE_TICKS as f64) - (lo / MAX_MULTIPLE_TICKS as f64))
                        .max(step);
                    if eff.is_finite() && eff > 0.0 {
                        let eff_tol = eff * 1e-9;
                        let k0 = (lo / eff - 1e-9).ceil();
                        let k1 = (hi / eff + 1e-9).floor();
                        if k0.is_finite() && k1.is_finite() && k1 >= k0 {
                            let n = ((k1 - k0).min(MAX_MULTIPLE_TICKS as f64)) as usize;
                            for i in 0..=n {
                                let v = clean_zero((k0 + i as f64) * eff);
                                if v.is_finite() && v >= lo - eff_tol && v <= hi + eff_tol {
                                    major.push(Tick {
                                        value: v,
                                        label: format_tick(v, scale, eff),
                                        is_major: true,
                                    });
                                }
                            }
                        }
                        eff
                    } else {
                        step
                    }
                };
                TickResult {
                    major,
                    minor: Vec::new(),
                    step: eff_step,
                }
            } else {
                TickResult {
                    major: Vec::new(),
                    minor: Vec::new(),
                    step: *base,
                }
            }
        }
        Some(LocatorSpec::Linear { numticks }) => {
            if *numticks == 0 {
                TickResult {
                    major: Vec::new(),
                    minor: Vec::new(),
                    step: 1.0,
                }
            } else if let Some((lo, hi)) = normalize_range(min, max) {
                if *numticks == 1 {
                    let v = clean_zero(0.5 * (lo + hi));
                    TickResult {
                        major: vec![Tick {
                            value: v,
                            label: format_tick(v, scale, 1.0),
                            is_major: true,
                        }],
                        minor: Vec::new(),
                        step: 1.0,
                    }
                } else {
                    let n = *numticks;
                    let step = ((hi - lo) / (n - 1) as f64).max(1e-12);
                    let major = (0..n)
                        .map(|i| {
                            let frac = i as f64 / (n - 1) as f64;
                            let v = clean_zero(lo + frac * (hi - lo));
                            Tick {
                                value: v,
                                label: format_tick(v, scale, step),
                                is_major: true,
                            }
                        })
                        .collect();
                    TickResult {
                        major,
                        minor: Vec::new(),
                        step,
                    }
                }
            } else {
                TickResult {
                    major: Vec::new(),
                    minor: Vec::new(),
                    step: 1.0,
                }
            }
        }
        Some(LocatorSpec::Fixed(vals)) => {
            let finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
            let step = if finite.len() >= 2 {
                let min_diff = finite
                    .windows(2)
                    .map(|w| (w[1] - w[0]).abs())
                    .filter(|d| *d > 1e-12)
                    .fold(f64::INFINITY, f64::min);
                if min_diff.is_finite() { min_diff } else { 1.0 }
            } else {
                1.0
            };
            let major = finite
                .into_iter()
                .map(|v| {
                    let cv = clean_zero(v);
                    Tick {
                        value: cv,
                        label: format_tick(cv, scale, step),
                        is_major: true,
                    }
                })
                .collect();
            TickResult {
                major,
                minor: Vec::new(),
                step,
            }
        }
        Some(LocatorSpec::Discrete { values, nbins }) => {
            compute_discrete_ticks(values, nbins.unwrap_or(target_count).max(2), scale)
        }
        Some(LocatorSpec::Log { base }) => compute_log_ticks(min, max, *base, target_count.max(2)),
        Some(LocatorSpec::DateTime { interval, count }) => {
            let fixed = interval
                .as_deref()
                .and_then(|name| parse_date_interval(name, count.unwrap_or(1)));
            let n = if fixed.is_some() {
                target_count.max(2)
            } else {
                count.unwrap_or(target_count).max(2)
            };
            compute_datetime_ticks_with_interval(min, max, n, fixed)
        }
    };

    if let Some(fmt) = formatter {
        let step = res.step;
        for (idx, t) in res.major.iter_mut().enumerate() {
            t.label = format_tick_with_spec(t.value, scale, step, fmt, idx);
        }
    }

    res
}

#[cfg(test)]
mod tests;
