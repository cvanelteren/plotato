use crate::scale::{ScaleKind, scale_normalize};
use chrono::{DateTime, Datelike, FixedOffset, NaiveDate, Timelike};
use serde::{Deserialize, Serialize};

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

fn compute_linear_ticks(min: f64, max: f64, target_count: usize, scale: &ScaleKind) -> TickResult {
    let Some((lo, hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };

    let span = hi - lo;
    let scale_mag = lo.abs().max(hi.abs()).max(1.0);
    if span.is_finite() && span <= 1e-14 * scale_mag {
        let v = clean_zero(lo);
        return TickResult {
            major: vec![Tick {
                value: v,
                label: format_tick(v, scale, 1.0),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let (step, mult_int, exp10, sub_divs) = nice_linear_step(lo, hi, target_count);
    let tol = step * 1e-9;
    let k_start_f = if (lo - tol).is_finite() {
        ((lo - tol) / step).ceil()
    } else {
        (lo / step - 1e-9).ceil()
    };
    let k_end_f = if (hi + tol).is_finite() {
        ((hi + tol) / step).floor()
    } else {
        (hi / step + 1e-9).floor()
    };

    let mut major = Vec::new();
    if k_start_f.is_finite()
        && k_end_f.is_finite()
        && k_end_f >= k_start_f
        && k_start_f.abs() <= (i64::MAX / 2) as f64
        && k_end_f.abs() <= (i64::MAX / 2) as f64
    {
        let k_start = k_start_f as i64;
        let k_end = k_end_f as i64;
        let max_ticks = target_count.saturating_mul(16).max(256) as i128;
        if (k_end as i128 - k_start as i128) <= max_ticks {
            for k in k_start..=k_end {
                let v = pow10_scaled(k, mult_int, exp10);
                if v.is_finite() && v >= lo - tol && v <= hi + tol {
                    let v_clamped = clean_zero(if v < lo {
                        lo
                    } else if v > hi {
                        hi
                    } else {
                        v
                    });
                    major.push(Tick {
                        value: v_clamped,
                        label: format_tick(v_clamped, scale, step),
                        is_major: true,
                    });
                }
            }
        }
    }

    // Fallback if floating edge conditions yielded < 2 ticks.
    if major.is_empty() {
        let v = clean_zero(lo);
        major.push(Tick {
            value: v,
            label: format_tick(v, scale, step),
            is_major: true,
        });
    }

    let minor_step = step / sub_divs as f64;
    let mut minor = Vec::new();
    if minor_step.is_finite() && minor_step > 0.0 {
        let mk_start = ((lo - tol) / minor_step).ceil() as i64;
        let mk_end = ((hi + tol) / minor_step).floor() as i64;
        for mk in mk_start..=mk_end {
            if mk.rem_euclid(sub_divs as i64) == 0 {
                continue;
            }
            let mv = clean_zero((mk as f64) * minor_step);
            if mv >= lo - tol && mv <= hi + tol {
                // Ensure it doesn't duplicate a major tick.
                let is_dup = major.iter().any(|t| (t.value - mv).abs() <= tol);
                if !is_dup {
                    minor.push(mv);
                }
            }
        }
    }

    TickResult { major, minor, step }
}

fn log_base(v: f64, base: f64) -> f64 {
    if (base - 10.0).abs() < 1e-9 {
        v.log10()
    } else if (base - 2.0).abs() < 1e-9 {
        v.log2()
    } else {
        v.log(base)
    }
}

fn compute_log_ticks(min: f64, max: f64, raw_base: f64, target_count: usize) -> TickResult {
    let base = if raw_base.is_finite() && raw_base > 1.0 + 1e-9 {
        raw_base
    } else {
        10.0
    };
    let scale = ScaleKind::Log { base };

    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };

    if raw_hi <= 0.0 {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let lo = if raw_lo > 0.0 {
        raw_lo
    } else {
        raw_hi * base.powi(-6)
    };
    let hi = raw_hi;

    if (hi - lo).abs() <= 1e-14 * hi {
        return TickResult {
            major: vec![Tick {
                value: lo,
                label: format_tick(lo, &scale, lo),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let exp_lo = (log_base(lo, base) + 1e-9).floor() as i32;
    let exp_hi = (log_base(hi, base) - 1e-9).ceil() as i32;
    let n_decades = (exp_hi - exp_lo + 1).max(1) as usize;

    // Choose decade stride to keep major tick count near target_count.
    let stride = if n_decades > target_count + 2 {
        let raw_stride = (n_decades as f64 / target_count as f64).ceil() as i32;
        raw_stride.max(1)
    } else {
        1
    };

    let lo_tol = lo * (1.0 - 1e-9);
    let hi_tol = hi * (1.0 + 1e-9);

    let mut major = Vec::new();
    let mut k = if stride > 1 {
        ((exp_lo as f64 / stride as f64).ceil() as i32) * stride
    } else {
        exp_lo
    };
    while k <= exp_hi {
        let v = base.powi(k);
        if v >= lo_tol && v <= hi_tol && v.is_finite() {
            major.push(Tick {
                value: v,
                label: format_tick(v, &scale, v),
                is_major: true,
            });
        }
        k += stride;
    }

    // Sub-decade range: add clean multiples when fewer than 2 decade ticks appear.
    if major.len() < 2 {
        major.clear();
        if (base - 10.0).abs() < 1e-9 {
            for exp in exp_lo..=exp_hi {
                let dec = 10_f64.powi(exp);
                for &m in &[1.0, 2.0, 3.0, 5.0] {
                    let v = m * dec;
                    if v >= lo_tol && v <= hi_tol {
                        major.push(Tick {
                            value: v,
                            label: format_tick(v, &scale, dec),
                            is_major: true,
                        });
                    }
                }
            }
        }
        if major.len() < 2 {
            return compute_linear_ticks(lo, hi, target_count, &scale);
        }
    }

    // Minor ticks: 2..9 within each decade when base == 10 and stride == 1.
    let mut minor = Vec::new();
    if (base - 10.0).abs() < 1e-9 && stride == 1 {
        for exp in (exp_lo - 1)..=exp_hi {
            let dec = 10_f64.powi(exp);
            for m in 2..=9 {
                let mv = (m as f64) * dec;
                if mv >= lo_tol && mv <= hi_tol {
                    let is_major = major.iter().any(|t| (t.value - mv).abs() <= mv * 1e-9);
                    if !is_major {
                        minor.push(mv);
                    }
                }
            }
        }
    } else if stride > 1 {
        for exp in exp_lo..=exp_hi {
            let mv = base.powi(exp);
            if mv >= lo_tol && mv <= hi_tol {
                let is_major = major.iter().any(|t| (t.value - mv).abs() <= mv * 1e-9);
                if !is_major {
                    minor.push(mv);
                }
            }
        }
    } else if base >= 3.0 {
        let max_m = base.floor() as i32;
        for exp in (exp_lo - 1)..=exp_hi {
            let dec = base.powi(exp);
            for m in 2..max_m {
                let mv = (m as f64) * dec;
                if mv >= lo_tol && mv <= hi_tol {
                    let is_major = major.iter().any(|t| (t.value - mv).abs() <= mv * 1e-9);
                    if !is_major {
                        minor.push(mv);
                    }
                }
            }
        }
    }

    TickResult {
        major,
        minor,
        step: base.powi(stride),
    }
}

fn compute_symlog_ticks(
    min: f64,
    max: f64,
    linthresh: f64,
    linscale: f64,
    raw_base: f64,
    target_count: usize,
) -> TickResult {
    let lt = linthresh.abs().max(1e-12);
    let ls = if linscale.is_finite() && linscale > 0.0 {
        linscale
    } else {
        1.0
    };
    let base = if raw_base.is_finite() && raw_base > 1.0 + 1e-9 {
        raw_base
    } else {
        10.0
    };
    let scale = ScaleKind::Symlog {
        linthresh: lt,
        linscale: ls,
        base,
    };

    let Some((lo, hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };

    // Entirely inside the linear threshold region: delegate to linear ticks.
    if lo >= -lt && hi <= lt {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let pos_max_k = if hi > lt {
        (log_base(hi / lt, base) + 1e-9).floor().max(0.0) as i32
    } else {
        -1
    };
    let neg_max_k = if lo < -lt {
        (log_base((-lo) / lt, base) + 1e-9).floor().max(0.0) as i32
    } else {
        -1
    };

    let est_decades = ((pos_max_k + 1).max(0) + (neg_max_k + 1).max(0) + 1) as usize;
    let stride = if est_decades > target_count + 1 {
        ((est_decades as f64 / target_count as f64).ceil() as i32).max(1)
    } else {
        1
    };

    let mut values = Vec::new();
    let tol = lt * 1e-9;

    // Negative log tail
    if neg_max_k >= 0 {
        let mut k = 0;
        while k <= neg_max_k {
            let v = -lt * base.powi(k);
            if v >= lo - tol && v <= hi + tol {
                values.push(v);
            }
            k += stride;
        }
    }

    // Zero inside range
    if lo <= tol && hi >= -tol {
        values.push(0.0);
    }

    // Positive log tail
    if pos_max_k >= 0 {
        let mut k = 0;
        while k <= pos_max_k {
            let v = lt * base.powi(k);
            if v >= lo - tol && v <= hi + tol {
                values.push(v);
            }
            k += stride;
        }
    }

    values.sort_by(|a, b| a.total_cmp(b));
    values.dedup_by(|a, b| (*a - *b).abs() <= lt * 1e-9);

    if values.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let major: Vec<Tick> = values
        .iter()
        .map(|&v| {
            let step_hint = if v.abs() <= lt { lt } else { v.abs() };
            Tick {
                value: clean_zero(v),
                label: format_tick(clean_zero(v), &scale, step_hint),
                is_major: true,
            }
        })
        .collect();

    // Minor ticks in log tails (2..9 for base 10) and halfway in linear zone.
    let mut minor = Vec::new();
    if (base - 10.0).abs() < 1e-9 && stride == 1 {
        if neg_max_k >= 0 {
            for k in 0..=neg_max_k {
                let dec = lt * 10_f64.powi(k);
                for m in 2..=9 {
                    let mv = -(m as f64) * dec;
                    if mv >= lo - tol && mv <= hi + tol {
                        minor.push(mv);
                    }
                }
            }
        }
        if pos_max_k >= 0 {
            for k in 0..=pos_max_k {
                let dec = lt * 10_f64.powi(k);
                for m in 2..=9 {
                    let mv = (m as f64) * dec;
                    if mv >= lo - tol && mv <= hi + tol {
                        minor.push(mv);
                    }
                }
            }
        }
    }
    if lo < 0.0 && hi > -lt && -0.5 * lt >= lo - tol && -0.5 * lt <= hi + tol {
        minor.push(-0.5 * lt);
    }
    if hi > 0.0 && lo < lt && 0.5 * lt >= lo - tol && 0.5 * lt <= hi + tol {
        minor.push(0.5 * lt);
    }
    minor.sort_by(|a, b| a.total_cmp(b));

    TickResult {
        major,
        minor,
        step: lt,
    }
}

fn compute_categorical_ticks(min: f64, max: f64, labels: &[String]) -> TickResult {
    let scale = ScaleKind::Categorical(labels.to_vec());
    if labels.is_empty() {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let (lo, hi) = normalize_range(min, max).unwrap_or((-0.5, labels.len() as f64 - 0.5));
    let mut major = Vec::new();
    for (i, label) in labels.iter().enumerate() {
        let v = i as f64;
        if v >= lo - 1e-9 && v <= hi + 1e-9 {
            major.push(Tick {
                value: v,
                label: label.clone(),
                is_major: true,
            });
        }
    }
    // If the supplied bounds excluded all categories (e.g., default (0, 0) on a multi-cat axis
    // or caller wants all categories), return all categories when bounds are degenerate.
    if major.is_empty() && (hi - lo).abs() < 1e-12 {
        major = labels
            .iter()
            .enumerate()
            .map(|(i, label)| Tick {
                value: i as f64,
                label: label.clone(),
                is_major: true,
            })
            .collect();
    }
    let _ = scale;
    TickResult {
        major,
        minor: Vec::new(),
        step: 1.0,
    }
}

#[derive(Clone, Copy)]
enum DateInterval {
    Seconds(f64),
    Months(u32),
    Years(i32),
}

impl DateInterval {
    fn approx_secs(self) -> f64 {
        match self {
            Self::Seconds(s) => s,
            Self::Months(m) => (m as f64) * 30.4375 * 86400.0,
            Self::Years(y) => (y as f64) * 365.25 * 86400.0,
        }
    }
}

fn parse_date_interval(name: &str, step: usize) -> Option<DateInterval> {
    let mult = step.max(1).min(1000);
    match name.trim().to_ascii_lowercase().as_str() {
        "year" | "years" => Some(DateInterval::Years(mult as i32)),
        "month" | "months" => Some(DateInterval::Months(mult as u32)),
        "day" | "days" => Some(DateInterval::Seconds(86400.0 * mult as f64)),
        "hour" | "hours" => Some(DateInterval::Seconds(3600.0 * mult as f64)),
        "minute" | "minutes" => Some(DateInterval::Seconds(60.0 * mult as f64)),
        "second" | "seconds" => Some(DateInterval::Seconds(mult as f64)),
        _ => None,
    }
}

fn compute_datetime_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
    compute_datetime_ticks_with_interval(min, max, target_count, None)
}

fn compute_datetime_ticks_with_interval(
    min: f64,
    max: f64,
    target_count: usize,
    fixed_interval: Option<DateInterval>,
) -> TickResult {
    const MAX_DT_TICKS: usize = 512;
    let scale = ScaleKind::DateTime;
    let Some((lo, hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };

    let span = hi - lo;
    if span < 1e-9 {
        return TickResult {
            major: vec![Tick {
                value: lo,
                label: format_tick(lo, &scale, 1.0),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    const CANDIDATES: &[DateInterval] = &[
        DateInterval::Seconds(0.01),
        DateInterval::Seconds(0.1),
        DateInterval::Seconds(0.5),
        DateInterval::Seconds(1.0),
        DateInterval::Seconds(2.0),
        DateInterval::Seconds(5.0),
        DateInterval::Seconds(10.0),
        DateInterval::Seconds(15.0),
        DateInterval::Seconds(30.0),
        DateInterval::Seconds(60.0),
        DateInterval::Seconds(120.0),
        DateInterval::Seconds(300.0),
        DateInterval::Seconds(600.0),
        DateInterval::Seconds(900.0),
        DateInterval::Seconds(1800.0),
        DateInterval::Seconds(3600.0),
        DateInterval::Seconds(7200.0),
        DateInterval::Seconds(10800.0),
        DateInterval::Seconds(21600.0),
        DateInterval::Seconds(43200.0),
        DateInterval::Seconds(86400.0),
        DateInterval::Seconds(2.0 * 86400.0),
        DateInterval::Seconds(3.0 * 86400.0),
        DateInterval::Seconds(7.0 * 86400.0),
        DateInterval::Seconds(14.0 * 86400.0),
        DateInterval::Months(1),
        DateInterval::Months(2),
        DateInterval::Months(3),
        DateInterval::Months(6),
        DateInterval::Years(1),
        DateInterval::Years(2),
        DateInterval::Years(5),
        DateInterval::Years(10),
        DateInterval::Years(20),
        DateInterval::Years(50),
        DateInterval::Years(100),
    ];

    let chosen = fixed_interval.unwrap_or_else(|| {
        let target_step = span / (target_count.saturating_sub(1).max(1) as f64);
        CANDIDATES
            .iter()
            .copied()
            .min_by(|a, b| {
                let ea = (a.approx_secs() - target_step).abs();
                let eb = (b.approx_secs() - target_step).abs();
                ea.total_cmp(&eb)
            })
            .unwrap_or(DateInterval::Seconds(86400.0))
    });

    let mut step_secs = chosen.approx_secs();
    let mut values = Vec::new();

    match chosen {
        DateInterval::Seconds(s) => {
            let tol = s * 1e-6;
            let raw_start = (lo - tol) / s;
            let raw_end = (hi + tol) / s;
            if raw_start.is_finite()
                && raw_end.is_finite()
                && raw_start.abs() <= (i64::MAX / 2) as f64
                && raw_end.abs() <= (i64::MAX / 2) as f64
            {
                let k_start = raw_start.ceil() as i64;
                let k_end = raw_end.floor() as i64;
                if k_end >= k_start {
                    let span_k = (k_end as i128 - k_start as i128 + 1) as u128;
                    let stride = if span_k > MAX_DT_TICKS as u128 {
                        span_k.div_ceil(MAX_DT_TICKS as u128).max(1) as i64
                    } else {
                        1
                    };
                    step_secs = s * (stride as f64);
                    let mut k = k_start;
                    while k <= k_end {
                        let ts = (k as f64) * s;
                        if ts >= lo - tol && ts <= hi + tol {
                            values.push(ts);
                        }
                        match k.checked_add(stride) {
                            Some(next) => k = next,
                            None => break,
                        }
                    }
                }
            }
        }
        DateInterval::Months(mut m_step) => {
            if let (Some(dt_lo), Some(dt_hi)) = (
                DateTime::from_timestamp(lo.floor() as i64, 0),
                DateTime::from_timestamp(hi.ceil() as i64, 0),
            ) {
                let total_months = ((dt_hi.year() - dt_lo.year()) as i64 * 12
                    + (dt_hi.month0() as i64 - dt_lo.month0() as i64)
                    + 1)
                .max(1);
                let est_ticks = (total_months as u64).div_ceil(m_step.max(1) as u64);
                if est_ticks > MAX_DT_TICKS as u64 {
                    let mult = est_ticks.div_ceil(MAX_DT_TICKS as u64) as u32;
                    m_step = m_step.saturating_mul(mult).max(1);
                    step_secs = DateInterval::Months(m_step).approx_secs();
                }
                let mut y = dt_lo.year();
                let mut m0 = (dt_lo.month0() / m_step) * m_step; // 0-indexed month
                for _ in 0..=MAX_DT_TICKS + 4 {
                    if let Some(d) = NaiveDate::from_ymd_opt(y, m0 + 1, 1)
                        && let Some(dt) = d.and_hms_opt(0, 0, 0)
                    {
                        let ts = dt.and_utc().timestamp() as f64;
                        if ts > hi + 1e-6 {
                            break;
                        }
                        if ts >= lo - 1e-6 {
                            values.push(ts);
                        }
                    }
                    m0 += m_step;
                    y += (m0 / 12) as i32;
                    m0 %= 12;
                    if y > dt_hi.year() + 1 {
                        break;
                    }
                }
            }
        }
        DateInterval::Years(mut y_step) => {
            if let (Some(dt_lo), Some(dt_hi)) = (
                DateTime::from_timestamp(lo.floor() as i64, 0),
                DateTime::from_timestamp(hi.ceil() as i64, 0),
            ) {
                let total_years = ((dt_hi.year() - dt_lo.year()) as i64 + 1).max(1);
                let est_ticks = (total_years as u64).div_ceil(y_step.max(1) as u64);
                if est_ticks > MAX_DT_TICKS as u64 {
                    let mult = est_ticks.div_ceil(MAX_DT_TICKS as u64) as i32;
                    y_step = y_step.saturating_mul(mult).max(1);
                    step_secs = DateInterval::Years(y_step).approx_secs();
                }
                let mut y = dt_lo.year() - dt_lo.year().rem_euclid(y_step);
                for _ in 0..=MAX_DT_TICKS + 4 {
                    if let Some(d) = NaiveDate::from_ymd_opt(y, 1, 1)
                        && let Some(dt) = d.and_hms_opt(0, 0, 0)
                    {
                        let ts = dt.and_utc().timestamp() as f64;
                        if ts > hi + 1e-6 {
                            break;
                        }
                        if ts >= lo - 1e-6 {
                            values.push(ts);
                        }
                    }
                    y += y_step;
                    if y > dt_hi.year() + y_step {
                        break;
                    }
                }
            }
        }
    }

    // Fallback to uniform linear timestamps if date range exceeded chrono bounds
    if values.is_empty() {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let major = values
        .into_iter()
        .map(|v| Tick {
            value: v,
            label: format_tick(v, &scale, step_secs),
            is_major: true,
        })
        .collect();

    TickResult {
        major,
        minor: Vec::new(),
        step: step_secs,
    }
}

fn compute_logit_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
    let scale = ScaleKind::Logit;
    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 0.1,
        };
    };

    let lo = raw_lo.clamp(1e-7, 1.0 - 1e-7);
    let hi = raw_hi.clamp(1e-7, 1.0 - 1e-7);
    if (hi - lo).abs() < 1e-12 {
        return TickResult {
            major: vec![Tick {
                value: lo,
                label: format_tick(lo, &scale, 0.01),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 0.01,
        };
    }

    const CORE: &[f64] = &[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99];
    const EXTENDED: &[f64] = &[
        1e-6, 1e-5, 1e-4, 1e-3, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995,
        0.999, 0.9999, 0.99999, 0.999999,
    ];
    const COARSE: &[f64] = &[
        1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.999999,
    ];

    let tol = 1e-12;
    let in_range = |list: &[f64]| -> Vec<f64> {
        list.iter()
            .copied()
            .filter(|&v| v >= lo - tol && v <= hi + tol)
            .collect()
    };

    let chosen = if lo >= 0.005 - 1e-9 && hi <= 0.995 + 1e-9 {
        in_range(CORE)
    } else {
        let ext = in_range(EXTENDED);
        if ext.len() > target_count + 5 {
            in_range(COARSE)
        } else {
            ext
        }
    };

    if chosen.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let min_diff = chosen
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(f64::INFINITY, f64::min)
        .min(0.01);
    let step = if min_diff.is_finite() && min_diff > 0.0 {
        min_diff
    } else {
        0.01
    };

    let major = chosen
        .into_iter()
        .map(|v| Tick {
            value: v,
            label: format_tick(v, &scale, step),
            is_major: true,
        })
        .collect();

    TickResult {
        major,
        minor: Vec::new(),
        step,
    }
}

fn compute_inverse_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
    let scale = ScaleKind::Inverse;
    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };

    if raw_hi <= 0.0 {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let lo = if raw_lo > 0.0 { raw_lo } else { raw_hi * 1e-3 };
    let hi = raw_hi;

    if (hi - lo).abs() <= 1e-14 * hi {
        return TickResult {
            major: vec![Tick {
                value: lo,
                label: format_tick(lo, &scale, lo),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    let exp_lo = lo.log10().floor() as i32 - 1;
    let exp_hi = (hi.log10().ceil() as i32).min(exp_lo + 100);
    const MULTS: &[f64] = &[1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0];

    let lo_tol = lo * (1.0 - 1e-9);
    let hi_tol = hi * (1.0 + 1e-9);

    let mut candidates = Vec::new();
    for exp in exp_lo..=exp_hi {
        let dec = 10_f64.powi(exp);
        for &m in MULTS {
            let v = m * dec;
            if v >= lo_tol && v <= hi_tol && v.is_finite() {
                candidates.push(v);
            }
        }
    }

    let min_sep = 0.7 / (target_count.max(2) as f64);
    let mut selected: Vec<f64> = Vec::new();
    let mut last_t = -1.0_f64;

    for &v in &candidates {
        let t = scale_normalize(v, lo, hi, &scale);
        if selected.is_empty() || (t - last_t) >= min_sep {
            selected.push(v);
            last_t = t;
        }
    }

    if let Some(&last_cand) = candidates.last()
        && let Some(&last_sel) = selected.last()
        && (last_cand - last_sel).abs() > last_cand * 1e-9
    {
        let t_cand = scale_normalize(last_cand, lo, hi, &scale);
        if t_cand - last_t >= 0.5 * min_sep {
            selected.push(last_cand);
        }
    }

    if selected.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, &scale);
    }

    let major = selected
        .iter()
        .enumerate()
        .map(|(idx, &v)| {
            let local_step = if idx + 1 < selected.len() {
                (selected[idx + 1] - v).abs()
            } else if idx > 0 {
                (v - selected[idx - 1]).abs()
            } else {
                v
            };
            Tick {
                value: v,
                label: format_tick(v, &scale, local_step),
                is_major: true,
            }
        })
        .collect();

    let step = selected
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(f64::INFINITY, f64::min);

    TickResult {
        major,
        minor: Vec::new(),
        step: if step.is_finite() { step } else { 1.0 },
    }
}

fn compute_lat_ticks(min: f64, max: f64, target_count: usize, scale: &ScaleKind) -> TickResult {
    let Some((raw_lo, raw_hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 30.0,
        };
    };

    let bound = match scale {
        ScaleKind::MercatorLat { thresh } => {
            if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            }
        }
        _ => 90.0,
    };
    let lo = raw_lo.clamp(-bound, bound);
    let hi = raw_hi.clamp(-bound, bound);

    if (hi - lo).abs() < 1e-9 {
        let v = clean_zero(lo);
        return TickResult {
            major: vec![Tick {
                value: v,
                label: format_tick(v, scale, 1.0),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    const LAT_STEPS: &[f64] = &[30.0, 20.0, 15.0, 10.0, 5.0, 2.0, 1.0];
    let tol = 1e-9;

    let mut best_step: Option<f64> = None;
    let mut best_score = f64::INFINITY;
    let mut best_vals: Vec<f64> = Vec::new();

    for &step in LAT_STEPS {
        let k_start = ((lo - tol) / step).ceil() as i64;
        let k_end = ((hi + tol) / step).floor() as i64;
        let mut vals = Vec::new();
        for k in k_start..=k_end {
            let v = clean_zero((k as f64) * step);
            if v >= lo - tol && v <= hi + tol {
                vals.push(v);
            }
        }
        if vals.len() < 2 {
            continue;
        }
        let err = (vals.len() as f64 - target_count as f64).abs();
        // Slight preference for canonical 30° / 15° steps on wide ranges
        let penalty = if (step - 20.0).abs() < 1e-9 {
            0.25
        } else {
            0.0
        };
        let score = err + penalty;
        if score < best_score {
            best_score = score;
            best_step = Some(step);
            best_vals = vals;
        }
    }

    let Some(step) = best_step else {
        return compute_linear_ticks(lo, hi, target_count, scale);
    };

    let major = best_vals
        .into_iter()
        .map(|v| Tick {
            value: v,
            label: format_tick(v, scale, step),
            is_major: true,
        })
        .collect();

    TickResult {
        major,
        minor: Vec::new(),
        step,
    }
}

fn compute_exp_ticks(
    min: f64,
    max: f64,
    a: f64,
    inverse: bool,
    target_count: usize,
    scale: &ScaleKind,
) -> TickResult {
    if inverse && a.is_finite() && a > 1.0 + 1e-9 {
        let Some((lo, hi)) = normalize_range(min, max) else {
            return TickResult {
                major: Vec::new(),
                minor: Vec::new(),
                step: 1.0,
            };
        };
        if hi > 0.0 && lo > 0.0 {
            return compute_log_ticks(lo, hi, a, target_count);
        }
    }
    compute_linear_ticks(min, max, target_count, scale)
}

fn compute_cutoff_ticks(
    min: f64,
    max: f64,
    thresholds: &[f64],
    scales: &[f64],
    target_count: usize,
    scale: &ScaleKind,
) -> TickResult {
    let Some((lo, hi)) = normalize_range(min, max) else {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    };
    let mut ts: Vec<f64> = thresholds
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if ts.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }
    if !ts.windows(2).all(|w| w[0] <= w[1]) {
        ts.sort_by(|a, b| a.total_cmp(b));
    }

    // Build visible intervals (skipping f64::INFINITY jump segments)
    let m = ts.len();
    let has_outer_slopes = scales.len() == m + 1;
    let mut segments: Vec<(f64, f64, f64)> = Vec::new();
    if lo < ts[0] {
        let s = if has_outer_slopes { scales[0] } else { 1.0 };
        if s.is_finite() && s > 0.0 {
            segments.push((lo, hi.min(ts[0]), s));
        }
    }
    for i in 0..m - 1 {
        let s = if has_outer_slopes {
            scales[i + 1]
        } else {
            scales.get(i).copied().unwrap_or(1.0)
        };
        if !s.is_finite() || s <= 0.0 {
            continue;
        }
        let seg_lo = lo.max(ts[i]);
        let seg_hi = hi.min(ts[i + 1]);
        if seg_hi > seg_lo + 1e-12 {
            segments.push((seg_lo, seg_hi, s));
        }
    }
    if hi > ts[m - 1] {
        let s = if has_outer_slopes {
            scales[m]
        } else {
            scales.get(m - 1).copied().unwrap_or(1.0)
        };
        if s.is_finite() && s > 0.0 {
            segments.push((lo.max(ts[m - 1]), hi, s));
        }
    }

    if segments.is_empty() {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }

    let total_transformed: f64 = segments.iter().map(|&(a, b, s)| (b - a) * s).sum();
    if !total_transformed.is_finite() || total_transformed <= 1e-15 {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }

    let mut all_major: Vec<Tick> = Vec::new();
    let mut all_minor: Vec<f64> = Vec::new();
    let mut min_step = f64::INFINITY;
    for &(seg_lo, seg_hi, s) in &segments {
        let frac = ((seg_hi - seg_lo) * s) / total_transformed;
        let seg_target = ((target_count as f64 * frac).round() as usize).max(2);
        let sub = compute_linear_ticks(seg_lo, seg_hi, seg_target, scale);
        min_step = min_step.min(sub.step);
        all_major.extend(sub.major);
        all_minor.extend(sub.minor);
    }

    all_major.sort_by(|a, b| a.value.total_cmp(&b.value));
    let dedup_tol = (hi - lo) * 1e-9;
    all_major.dedup_by(|a, b| (a.value - b.value).abs() <= dedup_tol);
    all_minor.sort_by(|a, b| a.total_cmp(b));
    all_minor.dedup_by(|a, b| (*a - *b).abs() <= dedup_tol);

    if all_major.len() < 2 {
        return compute_linear_ticks(lo, hi, target_count, scale);
    }

    TickResult {
        major: all_major,
        minor: all_minor,
        step: if min_step.is_finite() { min_step } else { 1.0 },
    }
}

fn compute_asinh_ticks(min: f64, max: f64, linear_width: f64, target_count: usize) -> TickResult {
    let w = if linear_width.is_finite() && linear_width > 0.0 {
        linear_width
    } else {
        1.0
    };
    let mut res = compute_symlog_ticks(min, max, w, 1.0, 10.0, target_count);
    let scale = ScaleKind::Asinh { linear_width: w };
    for t in &mut res.major {
        let step_hint = if t.value.abs() <= w { w } else { t.value.abs() };
        t.label = format_tick(t.value, &scale, step_hint);
    }
    res
}

fn compute_logicle_ticks(
    min: f64,
    max: f64,
    t: f64,
    w: f64,
    m: f64,
    a: f64,
    target_count: usize,
) -> TickResult {
    let t_val = if t.is_finite() && t > 0.0 {
        t
    } else {
        262_144.0
    };
    let w_val = if w.is_finite() && w >= 0.0 { w } else { 0.5 };
    let m_val = if m.is_finite() && m > 0.0 { m } else { 4.5 };
    let a_val = if a.is_finite() { a } else { 0.0 };
    let scale = ScaleKind::Logicle {
        t: t_val,
        w: w_val,
        m: m_val,
        a: a_val,
    };

    // Approximate linear-to-log transition value, snapped to a clean power of 10
    // so symlog-style decade ticks land on clean powers of 10 (e.g. -100, 0, 100, 1e3, 1e4, 1e5).
    let raw_lt = {
        let m_plus_a = m_val + a_val;
        let y_edge = if m_plus_a > 0.0 {
            (2.0 * w_val + a_val) / m_plus_a
        } else {
            f64::NAN
        };
        let inv = if y_edge.is_finite() {
            crate::scale::scale_inverse(y_edge, &scale).abs()
        } else {
            f64::NAN
        };
        if inv.is_finite() && inv > 0.0 {
            inv
        } else {
            let exp = -(m_val - 2.0 * w_val).clamp(-12.0, 12.0);
            (t_val * 10_f64.powf(exp)).abs()
        }
    };
    let lt = if raw_lt.is_finite() && raw_lt > 0.0 {
        10_f64.powi(raw_lt.log10().round().clamp(-12.0, 12.0) as i32)
    } else {
        100.0
    };

    let mut res = compute_symlog_ticks(min, max, lt, 1.0, 10.0, target_count);
    for tick in &mut res.major {
        let step_hint = if tick.value.abs() <= lt {
            lt
        } else {
            tick.value.abs()
        };
        tick.label = format_tick(tick.value, &scale, step_hint);
    }
    res
}

/// Format a tick value cleanly according to its scale and step size.
pub fn format_tick(val: f64, scale: &ScaleKind, step: f64) -> String {
    if !val.is_finite() {
        return if val.is_nan() {
            "NaN".to_string()
        } else if val.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }

    match scale {
        ScaleKind::DateTime => format_datetime_tick(val, step),
        ScaleKind::Categorical(labels) => {
            let rounded = val.round();
            if (val - rounded).abs() < 1e-6 && rounded >= 0.0 {
                let idx = rounded as usize;
                if let Some(lbl) = labels.get(idx) {
                    return lbl.clone();
                }
            }
            format_numeric_tick(val, step)
        }
        ScaleKind::Log { base } => format_log_tick(val, *base, step),
        ScaleKind::SineLat | ScaleKind::MercatorLat { .. } => {
            format!("{}°", format_numeric_tick(val, step))
        }
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Logit
        | ScaleKind::Power { .. }
        | ScaleKind::Inverse
        | ScaleKind::Exp { .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => format_numeric_tick(val, step),
    }
}

fn timestamp_to_fixed_offset_dt(val: f64, tz_offset_secs: i32) -> Option<DateTime<FixedOffset>> {
    let whole = val.floor();
    let frac = val - whole;
    if !whole.is_finite() || whole < (i64::MIN as f64) || whole > (i64::MAX as f64) {
        return None;
    }
    let mut secs = whole as i64;
    let mut nanos = (frac * 1e9).round() as u32;
    if nanos >= 1_000_000_000 {
        secs = secs.checked_add(1)?;
        nanos -= 1_000_000_000;
    }
    let dt_utc = DateTime::from_timestamp(secs, nanos)?;
    let offset = FixedOffset::east_opt(tz_offset_secs)
        .unwrap_or_else(|| FixedOffset::east_opt(0).expect("UTC offset 0 is valid"));
    dt_utc.naive_utc().checked_add_offset(offset)?;
    Some(dt_utc.with_timezone(&offset))
}

fn format_datetime_dt_adaptive(dt: &DateTime<FixedOffset>, step: f64) -> String {
    let s = step.abs();
    if s >= 360.0 * 86400.0
        && dt.month() == 1
        && dt.day() == 1
        && dt.hour() == 0
        && dt.minute() == 0
    {
        dt.format("%Y").to_string()
    } else if s >= 27.0 * 86400.0 && dt.day() == 1 && dt.hour() == 0 && dt.minute() == 0 {
        dt.format("%Y-%m").to_string()
    } else if s >= 86400.0 {
        dt.format("%Y-%m-%d").to_string()
    } else if s >= 60.0 {
        dt.format("%H:%M").to_string()
    } else if s >= 1.0 {
        dt.format("%H:%M:%S").to_string()
    } else {
        let ms = dt.nanosecond() / 1_000_000;
        format!("{}.{:03}", dt.format("%H:%M:%S"), ms)
    }
}

fn format_datetime_tick_offset(val: f64, step: f64, tz_offset_secs: i32) -> String {
    let Some(dt) = timestamp_to_fixed_offset_dt(val, tz_offset_secs) else {
        return format_numeric_tick(val, step);
    };
    format_datetime_dt_adaptive(&dt, step)
}

fn format_datetime_tick(val: f64, step: f64) -> String {
    format_datetime_tick_offset(val, step, 0)
}

fn format_log_tick(val: f64, base: f64, step: f64) -> String {
    if val <= 0.0 || !base.is_finite() || base <= 1.0 {
        return format_numeric_tick(val, step);
    }

    let exp = log_base(val, base);
    let exp_round = exp.round();
    if (exp - exp_round).abs() < 1e-6 {
        let e = exp_round as i64;
        if (base - 10.0).abs() < 1e-9 {
            if (-2..=3).contains(&e) {
                return format_numeric_tick(10_f64.powi(e as i32), 10_f64.powi(e as i32));
            }
            return format!("10^{e}");
        }
        let b_str = format_numeric_tick(base, 1.0);
        return format!("{b_str}^{e}");
    }

    format_numeric_tick(val, step)
}

fn trim_decimal_zeros(mut s: String) -> String {
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" { "0".to_string() } else { s }
}

fn format_numeric_tick(val: f64, step: f64) -> String {
    let step_abs = if step.is_finite() && step > 0.0 {
        step.abs()
    } else {
        0.0
    };
    if val == 0.0
        || (step_abs > 0.0 && val.abs() < step_abs * 1e-9)
        || (step_abs == 0.0 && val.abs() < 1e-15)
    {
        return "0".to_string();
    }

    let abs_v = val.abs();
    if !(1e-3..1e5).contains(&abs_v) {
        let mut exp = abs_v.log10().floor() as i32;
        let mut mantissa = val / 10_f64.powi(exp);
        if mantissa.abs() >= 10.0 - 1e-9 {
            exp += 1;
            mantissa /= 10.0;
        } else if mantissa.abs() < 1.0 - 1e-9 {
            exp -= 1;
            mantissa *= 10.0;
        }
        // Round mantissa cleanly to avoid float artifacts (e.g. 2.5000000000000004).
        let prec = if step_abs > 0.0 {
            let scaled_step = step_abs / 10_f64.powi(exp);
            if scaled_step > 0.0 {
                ((-scaled_step.log10().floor() as i32) + 3).clamp(3, 8) as usize
            } else {
                6
            }
        } else {
            6
        };
        let factor = 10_f64.powi(prec as i32);
        let mut rounded = (mantissa * factor).round() / factor;
        if rounded.abs() >= 10.0 {
            exp += 1;
            rounded /= 10.0;
        }
        let m_str = trim_decimal_zeros(format!("{rounded:.prec$}"));
        if m_str == "0" {
            return "0".to_string();
        }
        return format!("{m_str}e{exp}");
    }

    let prec = if step_abs > 0.0 {
        let step_dec = (-step_abs.log10().floor() as i32).max(0);
        (step_dec + 1).clamp(2, 6) as usize
    } else {
        6
    };
    let mut s = trim_decimal_zeros(format!("{val:.prec$}"));
    // UltraPlot AutoFormatter._fix_small_number: never format a finite non-zero value as "0".
    if s == "0" && abs_v > 0.0 {
        let small_prec = ((-abs_v.log10().floor() as i32).max(0) as usize).clamp(prec, 9);
        s = trim_decimal_zeros(format!("{val:.small_prec$}"));
    }
    s
}

/// UltraPlot `SigFigFormatter` rounding algorithm: round `val` to `sigfig` significant
/// figures in increments of `base` (e.g., `round_sigfig(87.0, 2, 5.0) == 85.0`).
pub fn round_sigfig(val: f64, sigfig: usize, base: f64) -> f64 {
    if !val.is_finite() || val == 0.0 {
        return clean_zero(val);
    }
    let sf = sigfig.max(1) as i32;
    let b = if base.is_finite() && base > 0.0 {
        base
    } else {
        1.0
    };
    let dec_place = -(val.abs().log10().floor() as i32);
    let digits = dec_place + sf - 1;
    let scale = b * 10_f64.powi(-digits);
    if !scale.is_finite() || scale <= 0.0 {
        return val;
    }
    clean_zero(scale * (val / scale).round())
}

/// UltraPlot `DiscreteLocator` tick selection for discrete/stepped colorbars and axes:
/// selects a zero-aligned subset of `locs` using nice integer index strides
/// `[1, 2, 3, 4, 5, 6, 8, 10] * 10^k`, plus matching minor ticks on intermediate boundaries.
pub fn compute_discrete_ticks(locs: &[f64], target_bins: usize, scale: &ScaleKind) -> TickResult {
    let clean: Vec<f64> = locs.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return TickResult {
            major: Vec::new(),
            minor: Vec::new(),
            step: 1.0,
        };
    }
    if clean.len() == 1 {
        let v = clean_zero(clean[0]);
        return TickResult {
            major: vec![Tick {
                value: v,
                label: format_tick(v, scale, 1.0),
                is_major: true,
            }],
            minor: Vec::new(),
            step: 1.0,
        };
    }

    const NICE_STEPS: &[usize] = &[1, 2, 3, 4, 5, 6, 8, 10];
    let nbins = target_bins.max(2);
    let raw_stride = ((clean.len() as f64) / (nbins as f64)).ceil().max(1.0) as usize;
    let dec_exp = if raw_stride >= 10 {
        (raw_stride as f64).log10().floor() as u32
    } else {
        0
    };
    let fact = 10_usize.pow(dec_exp);
    let scaled = (raw_stride as f64) / (fact as f64);
    let nice_base = NICE_STEPS
        .iter()
        .copied()
        .find(|&s| (s as f64) >= scaled - 1e-9)
        .unwrap_or(10);
    let stride = (nice_base * fact).max(1);

    let step_val = if stride < clean.len() {
        (clean[stride] - clean[0]).abs()
    } else {
        (clean[clean.len() - 1] - clean[0]).abs()
    }
    .max(1e-12);

    // Zero-aligned offset: prefer indices that are exact multiples of `step_val` (always
    // hits 0.0 when present in `clean`), otherwise fall back to the element closest to 0.
    let offset = clean
        .iter()
        .position(|&v| {
            let q = v / step_val;
            (q - q.round()).abs() < 1e-6
        })
        .unwrap_or_else(|| {
            clean
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .map(|(i, _)| i)
                .unwrap_or(0)
        });

    let start = offset % stride;
    let mut major_indices: Vec<usize> = (start..clean.len()).step_by(stride).collect();
    if major_indices.len() < 2 {
        major_indices.clear();
        major_indices.push(0);
        major_indices.push(clean.len() - 1);
    }

    let major: Vec<Tick> = major_indices
        .iter()
        .map(|&idx| {
            let v = clean_zero(clean[idx]);
            Tick {
                value: v,
                label: format_tick(v, scale, step_val),
                is_major: true,
            }
        })
        .collect();

    // Minor ticks: pick largest clean divisor of `stride` for intermediate boundaries.
    let minor = if stride > 1 {
        let mut minor_stride = 1usize;
        for div in [4usize, 3, 2] {
            if stride.is_multiple_of(div) && stride / div < stride {
                minor_stride = stride / div;
                break;
            }
        }
        let m_start = offset % minor_stride;
        (m_start..clean.len())
            .step_by(minor_stride)
            .filter(|idx| !major_indices.contains(idx))
            .map(|idx| clean_zero(clean[idx]))
            .collect()
    } else {
        Vec::new()
    };

    TickResult {
        major,
        minor,
        step: step_val,
    }
}

fn step_precision(step: f64) -> usize {
    let s = step.abs();
    if !s.is_finite() || s <= 0.0 {
        return 2;
    }
    for p in 0..=6_usize {
        let scaled = s * 10_f64.powi(p as i32);
        if (scaled - scaled.round()).abs() < 1e-6 * scaled.abs().max(1.0) {
            return p;
        }
    }
    ((-s.log10().floor() as i32).max(0) as usize).clamp(1, 6)
}

fn format_numeric_untrimmed(val: f64, step: f64) -> String {
    let prec = step_precision(step);
    let tol = 0.5 * 10_f64.powi(-(prec as i32 + 1));
    let v = if val.abs() < tol {
        0.0
    } else {
        clean_zero(val)
    };
    format!("{v:.prec$}")
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn format_plain_dms(val: f64) -> String {
    let neg = val < 0.0;
    let total_secs = (val.abs() * 3600.0).round() as u64;
    let deg = total_secs / 3600;
    let min = (total_secs % 3600) / 60;
    let sec = total_secs % 60;
    let sign = if neg && total_secs > 0 { "-" } else { "" };
    if sec > 0 {
        format!("{sign}{deg}°{min}′{sec}″")
    } else if min > 0 {
        format!("{sign}{deg}°{min}′")
    } else {
        format!("{sign}{deg}°")
    }
}

/// Format a single tick value using a declarative [`FormatterSpec`].
pub fn format_tick_with_spec(
    val: f64,
    scale: &ScaleKind,
    step: f64,
    spec: &FormatterSpec,
    idx: usize,
) -> String {
    match spec {
        FormatterSpec::Null => return String::new(),
        FormatterSpec::Fixed(labels) => return labels.get(idx).cloned().unwrap_or_default(),
        _ => {}
    }

    if !val.is_finite() {
        return if val.is_nan() {
            "NaN".to_string()
        } else if val.is_sign_positive() {
            "inf".to_string()
        } else {
            "-inf".to_string()
        };
    }

    match spec {
        FormatterSpec::Auto {
            zerotrim,
            prefix,
            suffix,
        } => {
            let base =
                if *zerotrim || matches!(scale, ScaleKind::DateTime | ScaleKind::Categorical(_)) {
                    format_tick(val, scale, step)
                } else {
                    format_numeric_untrimmed(val, step)
                };
            format!("{prefix}{base}{suffix}")
        }
        FormatterSpec::Simple {
            precision,
            zerotrim,
            prefix,
            suffix,
        } => {
            let base = if let Some(prec) = *precision {
                let p = prec.min(12);
                let tol = 0.5 * 10_f64.powi(-(p as i32 + 1));
                let v = if val.abs() < tol {
                    0.0
                } else {
                    clean_zero(val)
                };
                let s = format!("{v:.p$}");
                if *zerotrim { trim_decimal_zeros(s) } else { s }
            } else if *zerotrim {
                format_numeric_tick(val, step)
            } else {
                format_numeric_untrimmed(val, step)
            };
            format!("{prefix}{base}{suffix}")
        }
        FormatterSpec::Sci { precision } => {
            let step_abs = if step.is_finite() && step > 0.0 {
                step.abs()
            } else {
                0.0
            };
            if val == 0.0
                || (step_abs > 0.0 && val.abs() < step_abs * 1e-9)
                || (step_abs == 0.0 && val.abs() < 1e-15)
            {
                return "0".to_string();
            }
            let p = (*precision).min(12);
            let abs_v = val.abs();
            let mut exp = abs_v.log10().floor() as i32;
            let mut mantissa = val / 10_f64.powi(exp);
            let factor = 10_f64.powi(p as i32);
            let mut rounded = (mantissa * factor).round() / factor;
            if rounded.abs() >= 10.0 - 1e-12 {
                exp += 1;
                mantissa /= 10.0;
                rounded = (mantissa * factor).round() / factor;
            }
            let r = clean_zero(rounded);
            format!("{r:.p$}e{exp}")
        }
        FormatterSpec::SigFig {
            sigfig,
            base,
            zerotrim,
        } => {
            let sf = (*sigfig).max(1);
            let r = round_sigfig(val, sf, *base);
            if r == 0.0 {
                if *zerotrim || sf <= 1 {
                    return "0".to_string();
                }
                let dec = sf - 1;
                return format!("{:.dec$}", 0.0);
            }
            let dec_place = -(r.abs().log10().floor() as i32);
            let digits = (dec_place + sf as i32 - 1).clamp(0, 12) as usize;
            let s = format!("{r:.digits$}");
            if *zerotrim { trim_decimal_zeros(s) } else { s }
        }
        FormatterSpec::Percent {
            xmax,
            decimals,
            symbol,
        } => {
            let denom = if xmax.is_finite() && xmax.abs() > 1e-15 {
                *xmax
            } else {
                100.0
            };
            let pct = clean_zero(val / denom * 100.0);
            let step_pct = (step / denom.abs()) * 100.0;
            let num_str = if let Some(d) = *decimals {
                let p = d.min(12);
                let tol = 0.5 * 10_f64.powi(-(p as i32 + 1));
                let v = if pct.abs() < tol { 0.0 } else { pct };
                format!("{v:.p$}")
            } else {
                format_numeric_tick(pct, step_pct)
            };
            format!("{num_str}{symbol}")
        }
        FormatterSpec::Frac { symbol, number } => {
            let unit = if number.is_finite() && number.abs() > 1e-15 {
                *number
            } else {
                1.0
            };
            let ratio = val / unit;
            if ratio.abs() < 1e-9 {
                return "0".to_string();
            }
            let mut best: Option<(i64, u64)> = None;
            for q in 1..=24_u64 {
                let p_f = ratio * (q as f64);
                if !p_f.is_finite() || p_f.abs() >= (i64::MAX / 2) as f64 {
                    break;
                }
                let p = p_f.round() as i64;
                if (ratio - (p as f64) / (q as f64)).abs() < 1e-6 {
                    let g = gcd_u64(p.unsigned_abs(), q);
                    best = Some((p / g as i64, q / g));
                    break;
                }
            }
            if let Some((p, q)) = best {
                if p == 0 {
                    return "0".to_string();
                }
                let sign = if p < 0 { "-" } else { "" };
                let ap = p.unsigned_abs();
                if q == 1 {
                    if symbol.is_empty() {
                        format!("{sign}{ap}")
                    } else if ap == 1 {
                        format!("{sign}{symbol}")
                    } else {
                        format!("{sign}{ap}{symbol}")
                    }
                } else if symbol.is_empty() {
                    format!("{sign}{ap}/{q}")
                } else if ap == 1 {
                    format!("{sign}{symbol}/{q}")
                } else {
                    format!("{sign}{ap}{symbol}/{q}")
                }
            } else {
                let num = format_numeric_tick(ratio, step / unit.abs());
                if num == "0" || num == "-0" {
                    "0".to_string()
                } else {
                    format!("{num}{symbol}")
                }
            }
        }
        FormatterSpec::Degree { dms, is_lon } => {
            if let Some(lon) = *is_lon {
                plotato_geo::format_geo_tick_label(val, lon, *dms)
            } else if *dms {
                format_plain_dms(val)
            } else {
                format!("{}°", format_numeric_tick(val, step))
            }
        }
        FormatterSpec::DateTime {
            format,
            tz_offset_secs,
        } => {
            if let Some(fmt) = format.as_deref().filter(|s| !s.is_empty())
                && let Some(dt) = timestamp_to_fixed_offset_dt(val, *tz_offset_secs)
            {
                use std::fmt::Write as _;
                let mut out = String::new();
                if write!(&mut out, "{}", dt.format(fmt)).is_ok() {
                    return out;
                }
            }
            format_datetime_tick_offset(val, step, *tz_offset_secs)
        }
        FormatterSpec::Null | FormatterSpec::Fixed(_) => unreachable!(),
    }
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
mod tests {
    use super::*;

    #[test]
    fn linear_ticks_nice_steps_and_minors() {
        let res = compute_ticks(0.0, 1.0, &ScaleKind::Linear, 6);
        let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
        assert_eq!(vals, vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.0]);
        let labels: Vec<&str> = res.major.iter().map(|t| t.label.as_str()).collect();
        assert_eq!(labels, vec!["0", "0.2", "0.4", "0.6", "0.8", "1"]);
        // 4 subdivisions per 0.2 step => 3 minor ticks between each pair => 15 minors total
        assert_eq!(res.minor.len(), 15);
        assert!((res.minor[0] - 0.05).abs() < 1e-12);
    }

    #[test]
    fn linear_ticks_2_5_step_and_negative_range() {
        let res = compute_ticks(-0.3, 0.7, &ScaleKind::Linear, 5);
        assert!(!res.major.is_empty());
        for t in &res.major {
            assert!(t.value >= -0.3 - 1e-12 && t.value <= 0.7 + 1e-12);
            assert!(!t.label.starts_with("-0") || t.label.starts_with("-0."));
        }
        assert!(res.major.iter().any(|t| t.value == 0.0 && t.label == "0"));
    }

    #[test]
    fn linear_ticks_edge_cases() {
        let empty = compute_ticks(f64::NAN, 1.0, &ScaleKind::Linear, 5);
        assert!(empty.major.is_empty());

        let constant = compute_ticks(42.0, 42.0, &ScaleKind::Linear, 5);
        assert_eq!(constant.major.len(), 1);
        assert_eq!(constant.major[0].label, "42");

        let reversed = compute_ticks(10.0, 0.0, &ScaleKind::Linear, 6);
        assert_eq!(reversed.major.first().unwrap().value, 0.0);
        assert_eq!(reversed.major.last().unwrap().value, 10.0);
    }

    #[test]
    fn log_ticks_decades_and_minors() {
        let res = compute_ticks(0.01, 10_000.0, &ScaleKind::Log { base: 10.0 }, 7);
        let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
        assert_eq!(vals.len(), 7);
        assert_eq!(res.major[0].label, "0.01");
        assert_eq!(res.major[2].label, "1");
        assert_eq!(res.major[4].label, "100");
        assert_eq!(res.major[6].label, "10^4");
        // 6 decades * 8 minors (2..=9) = 48 minor ticks
        assert_eq!(res.minor.len(), 48);
    }

    #[test]
    fn log_ticks_extreme_decades_and_subdecade() {
        let huge = compute_ticks(1e-5, 1e6, &ScaleKind::Log { base: 10.0 }, 6);
        assert!(huge.major.len() <= 8);
        assert_eq!(huge.major[0].label, "10^-4");
        assert!(huge.major.iter().any(|t| t.label == "1"));

        let sub = compute_ticks(2.0, 8.0, &ScaleKind::Log { base: 10.0 }, 5);
        assert!(sub.major.len() >= 2);
        assert!(sub.major.iter().all(|t| t.value >= 2.0 && t.value <= 8.0));
    }

    #[test]
    fn symlog_ticks_span_negative_zero_positive() {
        let res = compute_ticks(
            -1000.0,
            1000.0,
            &ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            },
            9,
        );
        let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
        assert_eq!(
            vals,
            vec![-1000.0, -100.0, -10.0, -1.0, 0.0, 1.0, 10.0, 100.0, 1000.0]
        );
        assert!(!res.minor.is_empty());
    }

    #[test]
    fn categorical_ticks_return_labels() {
        let cats = vec!["Alpha".into(), "Beta".into(), "Gamma".into()];
        let res = compute_ticks(-0.5, 2.5, &ScaleKind::Categorical(cats.clone()), 5);
        assert_eq!(res.major.len(), 3);
        assert_eq!(res.major[0].value, 0.0);
        assert_eq!(res.major[0].label, "Alpha");
        assert_eq!(res.major[2].value, 2.0);
        assert_eq!(res.major[2].label, "Gamma");
        assert_eq!(format_tick(1.0, &ScaleKind::Categorical(cats), 1.0), "Beta");
    }

    #[test]
    fn datetime_ticks_days_months_hours() {
        // Days: 2024-01-01 to 2024-01-10
        let t0 = NaiveDate::from_ymd_opt(2024, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp() as f64;
        let t1 = NaiveDate::from_ymd_opt(2024, 1, 10)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp() as f64;
        let day_ticks = compute_ticks(t0, t1, &ScaleKind::DateTime, 5);
        assert!(day_ticks.major.len() >= 3);
        assert!(day_ticks.major[0].label.starts_with("2024-01-"));

        // Hours: 6 hours
        let h_ticks = compute_ticks(t0, t0 + 6.0 * 3600.0, &ScaleKind::DateTime, 4);
        assert!(h_ticks.major.len() >= 3);
        assert!(h_ticks.major[0].label.contains(':'));

        // Months: full year
        let t_yr = NaiveDate::from_ymd_opt(2025, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp() as f64;
        let m_ticks = compute_ticks(t0, t_yr, &ScaleKind::DateTime, 6);
        assert!(m_ticks.major.len() >= 4);
        assert_eq!(m_ticks.major[0].label, "2024-01");
    }

    #[test]
    fn format_tick_avoids_artifacts_and_uses_scientific() {
        assert_eq!(format_tick(-0.0, &ScaleKind::Linear, 0.1), "0");
        assert_eq!(format_tick(-1e-16, &ScaleKind::Linear, 0.1), "0");
        assert_eq!(format_tick(0.1 + 0.2, &ScaleKind::Linear, 0.1), "0.3");
        assert_eq!(format_tick(100_000.0, &ScaleKind::Linear, 25_000.0), "1e5");
        assert_eq!(
            format_tick(250_000.0, &ScaleKind::Linear, 50_000.0),
            "2.5e5"
        );
        assert_eq!(format_tick(0.0005, &ScaleKind::Linear, 0.0001), "5e-4");
        assert_eq!(
            format_tick(-0.00025, &ScaleKind::Linear, 0.00005),
            "-2.5e-4"
        );
        assert_eq!(
            format_tick(0.001, &ScaleKind::Log { base: 10.0 }, 1.0),
            "10^-3"
        );
        assert_eq!(
            format_tick(10_000.0, &ScaleKind::Log { base: 10.0 }, 1.0),
            "10^4"
        );
    }

    #[test]
    fn regression_symlog_subdecade_log_nonpositive_and_extreme_linear_spans() {
        // Symlog sub-decade outside [-linthresh, linthresh] must fall back to >= 2 linear ticks
        let sym_sub = compute_ticks(
            2.0,
            8.0,
            &ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            },
            5,
        );
        assert!(sym_sub.major.len() >= 2, "got {:?}", sym_sub.major);
        assert!(
            sym_sub
                .major
                .iter()
                .all(|t| t.value >= 2.0 && t.value <= 8.0)
        );

        // Log scale with min <= 0
        let log_neg_pos = compute_ticks(-5.0, 100.0, &ScaleKind::Log { base: 10.0 }, 5);
        assert!(log_neg_pos.major.len() >= 2);
        assert!(log_neg_pos.major.iter().all(|t| t.value > 0.0));

        let log_all_neg = compute_ticks(-10.0, -1.0, &ScaleKind::Log { base: 10.0 }, 5);
        assert!(log_all_neg.major.is_empty());

        // Tiny and huge linear spans
        let tiny = compute_ticks(1e-12, 2e-12, &ScaleKind::Linear, 5);
        assert!(tiny.major.len() >= 2);
        assert!(tiny.major.iter().all(|t| t.value.is_finite()));

        let huge = compute_ticks(1e9, 2e9, &ScaleKind::Linear, 5);
        assert!(huge.major.len() >= 2);
        assert!(huge.major.iter().all(|t| t.value.is_finite()));
    }

    #[test]
    fn logit_power_inverse_and_latitude_ticks() {
        // Logit full core range
        let logit_res = compute_ticks(0.01, 0.99, &ScaleKind::Logit, 6);
        let logit_vals: Vec<f64> = logit_res.major.iter().map(|t| t.value).collect();
        assert_eq!(
            logit_vals,
            vec![0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        );
        assert_eq!(logit_res.major[4].label, "0.5");

        // Logit narrow center fallback
        let logit_narrow = compute_ticks(0.4, 0.48, &ScaleKind::Logit, 5);
        assert!(logit_narrow.major.len() >= 2);

        // Power linear-style nice ticks
        let pow_res = compute_ticks(
            0.0,
            100.0,
            &ScaleKind::Power {
                gamma: 0.5,
                inverse: false,
            },
            6,
        );
        assert_eq!(
            pow_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
            vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
        );

        // Inverse positive ticks well-spaced in transformed space
        let inv_res = compute_ticks(1.0, 10.0, &ScaleKind::Inverse, 6);
        assert!(inv_res.major.len() >= 4);
        assert!(inv_res.major.iter().all(|t| t.value > 0.0));
        let inv_neg = compute_ticks(-10.0, -1.0, &ScaleKind::Inverse, 5);
        assert!(inv_neg.major.is_empty());

        // SineLat canonical latitude ticks
        let sine_res = compute_ticks(-90.0, 90.0, &ScaleKind::SineLat, 7);
        assert_eq!(
            sine_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
            vec![-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0]
        );
        assert_eq!(sine_res.major[4].label, "30°");
        assert_eq!(sine_res.major[3].label, "0°");

        // MercatorLat latitude ticks
        let merc_res = compute_ticks(-85.0, 85.0, &ScaleKind::MercatorLat { thresh: 85.0 }, 6);
        assert_eq!(
            merc_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
            vec![-60.0, -30.0, 0.0, 30.0, 60.0]
        );
        assert_eq!(merc_res.major[0].label, "-60°");
    }

    #[test]
    fn discrete_ticks_zero_aligned_and_sigfig_rounding() {
        // Symmetric contour levels: stride=2 must zero-align so 0 is always included!
        let sym: Vec<f64> = (-5..=5).map(|i| (i as f64) * 0.15).collect();
        let res = compute_discrete_ticks(&sym, 6, &ScaleKind::Linear);
        let vals: Vec<f64> = res.major.iter().map(|t| t.value).collect();
        assert!(
            vals.iter().any(|&v| v.abs() < 1e-12),
            "zero missing: {vals:?}"
        );
        assert_eq!(
            res.major
                .iter()
                .map(|t| t.label.as_str())
                .collect::<Vec<_>>(),
            vec!["-0.6", "-0.3", "0", "0.3", "0.6"]
        );
        assert!(!res.minor.is_empty());

        // SigFigFormatter rounding with base=5 (UltraPlot docstring example)
        assert!((round_sigfig(87.0, 2, 5.0) - 85.0).abs() < 1e-9);
        assert!((round_sigfig(8.7, 2, 5.0) - 8.5).abs() < 1e-9);
        assert!((round_sigfig(-0.0, 3, 1.0)).abs() < 1e-12);

        // Clean step-relative tick formatting without noisy float tails
        assert_eq!(format_tick(0.7175132, &ScaleKind::Linear, 0.28), "0.72");
        assert_eq!(format_tick(0.002, &ScaleKind::Linear, 0.1), "0.002");
    }

    #[test]
    fn exp_cutoff_and_asinh_ticks() {
        let exp_ticks = compute_ticks(
            0.0,
            4.0,
            &ScaleKind::Exp {
                a: 10.0,
                b: 1.0,
                c: 1.0,
                inverse: false,
            },
            5,
        );
        assert!(exp_ticks.major.len() >= 3);

        let exp_inv_ticks = compute_ticks(
            1.0,
            1000.0,
            &ScaleKind::Exp {
                a: 10.0,
                b: 1.0,
                c: 1.0,
                inverse: true,
            },
            5,
        );
        assert!(exp_inv_ticks.major.len() >= 3);

        let cut_ticks = compute_ticks(
            0.0,
            30.0,
            &ScaleKind::Cutoff {
                thresholds: vec![0.0, 10.0, 20.0, 30.0],
                scales: vec![1.0, f64::INFINITY, 1.0],
            },
            6,
        );
        assert!(cut_ticks.major.len() >= 4);
        // No major ticks strictly inside the infinity jump (10, 20)
        assert!(
            cut_ticks
                .major
                .iter()
                .all(|t| t.value <= 10.0 + 1e-9 || t.value >= 20.0 - 1e-9)
        );

        let asinh_ticks = compute_ticks(-100.0, 100.0, &ScaleKind::Asinh { linear_width: 1.0 }, 7);
        assert!(asinh_ticks.major.len() >= 5);
        assert!(asinh_ticks.major.iter().any(|t| t.value == 0.0));

        let logicle_ticks = compute_ticks(-500.0, 262_144.0, &ScaleKind::logicle_default(), 7);
        assert!(logicle_ticks.major.len() >= 4);
        assert!(logicle_ticks.major.iter().any(|t| t.value == 0.0));
        assert!(logicle_ticks.major.iter().any(|t| t.value < 0.0));
        assert!(logicle_ticks.major.iter().any(|t| t.value >= 10_000.0));
    }

    #[test]
    fn locator_and_formatter_specs_live_evaluation_and_serde() {
        let lin = ScaleKind::Linear;

        // Null locator
        let null_res = compute_ticks_with_spec(0.0, 10.0, &lin, 5, Some(&LocatorSpec::Null), None);
        assert!(null_res.major.is_empty());

        // Multiple locator with offset
        let mult_res = compute_ticks_with_spec(
            0.0,
            10.0,
            &lin,
            5,
            Some(&LocatorSpec::Multiple {
                base: 2.5,
                offset: 0.5,
            }),
            None,
        );
        let mult_vals: Vec<f64> = mult_res.major.iter().map(|t| t.value).collect();
        assert_eq!(mult_vals, vec![0.5, 3.0, 5.5, 8.0]);

        // Linear locator (exact numticks)
        let lin_res = compute_ticks_with_spec(
            0.0,
            10.0,
            &lin,
            5,
            Some(&LocatorSpec::Linear { numticks: 5 }),
            None,
        );
        let lin_vals: Vec<f64> = lin_res.major.iter().map(|t| t.value).collect();
        assert_eq!(lin_vals, vec![0.0, 2.5, 5.0, 7.5, 10.0]);

        // Fixed locator + Fixed formatter
        let fixed_res = compute_ticks_with_spec(
            0.0,
            10.0,
            &lin,
            5,
            Some(&LocatorSpec::Fixed(vec![1.0, 4.0, 9.0])),
            Some(&FormatterSpec::Fixed(vec![
                "Low".into(),
                "Mid".into(),
                "High".into(),
            ])),
        );
        assert_eq!(
            fixed_res
                .major
                .iter()
                .map(|t| t.label.as_str())
                .collect::<Vec<_>>(),
            vec!["Low", "Mid", "High"]
        );

        // Discrete locator
        let disc_res = compute_ticks_with_spec(
            0.0,
            10.0,
            &lin,
            5,
            Some(&LocatorSpec::Discrete {
                values: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                nbins: Some(4),
            }),
            None,
        );
        assert!(disc_res.major.len() >= 2);

        // Log locator
        let log_res = compute_ticks_with_spec(
            1.0,
            1000.0,
            &ScaleKind::Log { base: 10.0 },
            5,
            Some(&LocatorSpec::Log { base: 10.0 }),
            None,
        );
        assert_eq!(
            log_res.major.iter().map(|t| t.value).collect::<Vec<_>>(),
            vec![1.0, 10.0, 100.0, 1000.0]
        );

        // Formatters: Auto (untrimmed + prefix/suffix), Null, Simple, Sci, SigFig, Percent, Frac, Degree
        assert_eq!(
            format_tick_with_spec(
                1.0,
                &lin,
                0.5,
                &FormatterSpec::Auto {
                    zerotrim: false,
                    prefix: "$".into(),
                    suffix: "k".into(),
                },
                0
            ),
            "$1.0k"
        );
        assert_eq!(
            format_tick_with_spec(5.0, &lin, 1.0, &FormatterSpec::Null, 0),
            ""
        );
        assert_eq!(
            format_tick_with_spec(
                3.14159,
                &lin,
                0.5,
                &FormatterSpec::Simple {
                    precision: Some(2),
                    zerotrim: false,
                    prefix: "".into(),
                    suffix: " m".into(),
                },
                0
            ),
            "3.14 m"
        );
        assert_eq!(
            format_tick_with_spec(1234.0, &lin, 100.0, &FormatterSpec::Sci { precision: 1 }, 0),
            "1.2e3"
        );
        assert_eq!(
            format_tick_with_spec(
                87.0,
                &lin,
                10.0,
                &FormatterSpec::SigFig {
                    sigfig: 2,
                    base: 5.0,
                    zerotrim: true,
                },
                0
            ),
            "85"
        );
        assert_eq!(
            format_tick_with_spec(
                0.25,
                &lin,
                0.25,
                &FormatterSpec::Percent {
                    xmax: 1.0,
                    decimals: Some(0),
                    symbol: "%".into(),
                },
                0
            ),
            "25%"
        );
        assert_eq!(
            format_tick_with_spec(
                std::f64::consts::FRAC_PI_2,
                &lin,
                std::f64::consts::FRAC_PI_2,
                &FormatterSpec::Frac {
                    symbol: "π".into(),
                    number: std::f64::consts::PI,
                },
                0
            ),
            "π/2"
        );
        assert_eq!(
            format_tick_with_spec(
                -45.0,
                &lin,
                15.0,
                &FormatterSpec::Degree {
                    dms: false,
                    is_lon: Some(true),
                },
                0
            ),
            "45°W"
        );
        assert_eq!(
            format_tick_with_spec(
                30.5,
                &lin,
                15.0,
                &FormatterSpec::Degree {
                    dms: true,
                    is_lon: None,
                },
                0
            ),
            "30°30′"
        );

        // Serde defaults round-trip
        let loc_json = r#"{"Log":{}}"#;
        let loc: LocatorSpec = serde_json::from_str(loc_json).unwrap();
        assert_eq!(loc, LocatorSpec::Log { base: 10.0 });

        let fmt_json = r#"{"Percent":{"decimals":null}}"#;
        let fmt: FormatterSpec = serde_json::from_str(fmt_json).unwrap();
        assert_eq!(
            fmt,
            FormatterSpec::Percent {
                xmax: 100.0,
                decimals: None,
                symbol: "%".into(),
            }
        );
    }

    #[test]
    fn maxn_auto_tick_density_matches_ultraplot_steps() {
        // Standard [0, 1] with 6..10 target ticks picks 0.2 step (6 ticks)
        let r01 = compute_ticks(0.0, 1.0, &ScaleKind::Linear, 8);
        assert!((r01.step - 0.2).abs() < 1e-12);
        assert_eq!(r01.major.len(), 6);

        // [0, 2] and [-1, 1] on standard Y-axis density (nbins=9 -> target=10) pick 0.25 step
        let r02 = compute_ticks(0.0, 2.0, &ScaleKind::Linear, 10);
        assert!((r02.step - 0.25).abs() < 1e-12);
        assert_eq!(r02.major.len(), 9);

        let r_sym = compute_ticks(-1.0, 1.0, &ScaleKind::Linear, 10);
        assert!((r_sym.step - 0.25).abs() < 1e-12);
        assert_eq!(r_sym.major.len(), 9);

        // [0, 4] on standard Y-axis density picks 0.5 step
        let r04 = compute_ticks(0.0, 4.0, &ScaleKind::Linear, 10);
        assert!((r04.step - 0.5).abs() < 1e-12);
        assert_eq!(r04.major.len(), 9);

        // Narrow panel (nbins=2 -> target=3) on [0, 1] picks [0, 0.5, 1]
        let r_narrow = compute_ticks(0.0, 1.0, &ScaleKind::Linear, 3);
        assert!((r_narrow.step - 0.5).abs() < 1e-12);
        assert_eq!(
            r_narrow.major.iter().map(|t| t.value).collect::<Vec<_>>(),
            vec![0.0, 0.5, 1.0]
        );

        // Explicit MaxN { nbins: 4 } on [0, 1] picks 0.25 step (5 ticks)
        let r_maxn = compute_ticks_with_spec(
            0.0,
            1.0,
            &ScaleKind::Linear,
            6,
            Some(&LocatorSpec::MaxN { nbins: 4 }),
            None,
        );
        assert!((r_maxn.step - 0.25).abs() < 1e-12);
        assert_eq!(r_maxn.major.len(), 5);
    }

    #[test]
    fn multiple_locator_handles_huge_spans_and_tiny_steps_without_overflow() {
        let cases = [
            (-1e25, 1e25, 1.0, 0.0),
            (-1e308, 1e308, 1.0, 0.0),
            (0.0, 1e10, 1e-12, 0.0),
            (0.0, 1.0, 1e-30, 0.0),
            (1e20, 1e20 + 1e15, 1.0, 0.0),
        ];
        for (lo, hi, base, offset) in cases {
            let res = compute_ticks_with_spec(
                lo,
                hi,
                &ScaleKind::Linear,
                6,
                Some(&LocatorSpec::Multiple { base, offset }),
                None,
            );
            assert!(res.step.is_finite() && res.step > 0.0);
            assert!(res.major.len() <= 1002, "too many ticks for ({lo}, {hi})");
            assert!(res.major.iter().all(|t| t.value.is_finite()));
        }
    }

    #[test]
    fn frac_formatter_zero_and_tiny_values_do_not_emit_zero_symbol() {
        let lin = ScaleKind::Linear;
        let pi_fmt = FormatterSpec::Frac {
            symbol: "π".into(),
            number: std::f64::consts::PI,
        };
        for &v in &[
            0.0,
            -0.0,
            1e-12,
            1e-7 * std::f64::consts::PI,
            -1e-7 * std::f64::consts::PI,
        ] {
            assert_eq!(
                format_tick_with_spec(v, &lin, 1.0, &pi_fmt, 0),
                "0",
                "v={v}"
            );
        }
        assert_eq!(
            format_tick_with_spec(std::f64::consts::PI, &lin, 1.0, &pi_fmt, 0),
            "π"
        );
        assert_eq!(
            format_tick_with_spec(-1.5 * std::f64::consts::PI, &lin, 1.0, &pi_fmt, 0),
            "-3π/2"
        );
    }

    #[test]
    fn datetime_locator_and_formatter_specs_intervals_offsets_and_serde() {
        let t0 = NaiveDate::from_ymd_opt(2024, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp() as f64;
        let t_year = NaiveDate::from_ymd_opt(2025, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp() as f64;
        let t_3yrs = NaiveDate::from_ymd_opt(2027, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc()
            .timestamp() as f64;

        // Auto DateTime locator with custom count
        let auto_res = compute_ticks_with_spec(
            t0,
            t_year,
            &ScaleKind::DateTime,
            5,
            Some(&LocatorSpec::DateTime {
                interval: None,
                count: Some(6),
            }),
            None,
        );
        assert!(auto_res.major.len() >= 4);
        assert_eq!(auto_res.major[0].label, "2024-01");

        // Explicit fixed intervals: year, month, day, hour, minute, second
        let yr_res = compute_ticks_with_spec(
            t0,
            t_3yrs,
            &ScaleKind::DateTime,
            5,
            Some(&LocatorSpec::DateTime {
                interval: Some("year".into()),
                count: None,
            }),
            None,
        );
        assert_eq!(
            yr_res
                .major
                .iter()
                .map(|t| t.label.as_str())
                .collect::<Vec<_>>(),
            vec!["2024", "2025", "2026", "2027"]
        );

        let mo_res = compute_ticks_with_spec(
            t0,
            t_year,
            &ScaleKind::DateTime,
            4,
            Some(&LocatorSpec::DateTime {
                interval: Some("month".into()),
                count: None,
            }),
            Some(&FormatterSpec::DateTime {
                format: Some("%b %Y".into()),
                tz_offset_secs: 0,
            }),
        );
        assert_eq!(mo_res.major.len(), 13);
        assert_eq!(mo_res.major[0].label, "Jan 2024");
        assert_eq!(mo_res.major[6].label, "Jul 2024");
        assert_eq!(mo_res.major[12].label, "Jan 2025");

        let day_res = compute_ticks_with_spec(
            t0,
            t0 + 4.0 * 86400.0,
            &ScaleKind::Linear,
            3,
            Some(&LocatorSpec::DateTime {
                interval: Some("day".into()),
                count: None,
            }),
            None,
        );
        assert_eq!(day_res.major.len(), 5);
        assert_eq!(day_res.major[0].label, "2024-01-01");
        assert_eq!(day_res.major[4].label, "2024-01-05");

        let hr_res = compute_ticks_with_spec(
            t0,
            t0 + 3.0 * 3600.0,
            &ScaleKind::DateTime,
            2,
            Some(&LocatorSpec::DateTime {
                interval: Some("hour".into()),
                count: None,
            }),
            None,
        );
        assert_eq!(
            hr_res
                .major
                .iter()
                .map(|t| t.label.as_str())
                .collect::<Vec<_>>(),
            vec!["00:00", "01:00", "02:00", "03:00"]
        );

        let min_res = compute_ticks_with_spec(
            t0,
            t0 + 3.0 * 60.0,
            &ScaleKind::DateTime,
            2,
            Some(&LocatorSpec::DateTime {
                interval: Some("minute".into()),
                count: None,
            }),
            None,
        );
        assert_eq!(
            min_res
                .major
                .iter()
                .map(|t| t.label.as_str())
                .collect::<Vec<_>>(),
            vec!["00:00", "00:01", "00:02", "00:03"]
        );

        let sec_res = compute_ticks_with_spec(
            t0,
            t0 + 3.0,
            &ScaleKind::DateTime,
            2,
            Some(&LocatorSpec::DateTime {
                interval: Some("second".into()),
                count: None,
            }),
            None,
        );
        assert_eq!(
            sec_res
                .major
                .iter()
                .map(|t| t.label.as_str())
                .collect::<Vec<_>>(),
            vec!["00:00:00", "00:00:01", "00:00:02", "00:00:03"]
        );

        // FormatterSpec::DateTime with UTC+2, UTC-5, adaptive fallback, and out-of-range offset safety
        assert_eq!(
            format_tick_with_spec(
                t0,
                &ScaleKind::DateTime,
                3600.0,
                &FormatterSpec::DateTime {
                    format: Some("%Y-%m-%d %H:%M".into()),
                    tz_offset_secs: 7200, // UTC+2
                },
                0
            ),
            "2024-01-01 02:00"
        );
        assert_eq!(
            format_tick_with_spec(
                t0,
                &ScaleKind::DateTime,
                3600.0,
                &FormatterSpec::DateTime {
                    format: Some("%Y-%m-%d %H:%M".into()),
                    tz_offset_secs: -18000, // UTC-5
                },
                0
            ),
            "2023-12-31 19:00"
        );
        // Adaptive concise fallback with UTC+2
        assert_eq!(
            format_tick_with_spec(
                t0,
                &ScaleKind::DateTime,
                3600.0,
                &FormatterSpec::DateTime {
                    format: None,
                    tz_offset_secs: 7200,
                },
                0
            ),
            "02:00"
        );
        // Out-of-range timezone offset must fall back cleanly to UTC without panicking
        assert_eq!(
            format_tick_with_spec(
                t0,
                &ScaleKind::DateTime,
                86400.0,
                &FormatterSpec::DateTime {
                    format: Some("%Y-%m-%d %H:%M".into()),
                    tz_offset_secs: 999_999,
                },
                0
            ),
            "2024-01-01 00:00"
        );

        // Serde defaults roundtrip for LocatorSpec::DateTime and FormatterSpec::DateTime
        let loc_default: LocatorSpec = serde_json::from_str(r#"{"DateTime":{}}"#).unwrap();
        assert_eq!(
            loc_default,
            LocatorSpec::DateTime {
                interval: None,
                count: None,
            }
        );
        let loc_round = LocatorSpec::DateTime {
            interval: Some("month".into()),
            count: Some(8),
        };
        assert_eq!(
            serde_json::from_str::<LocatorSpec>(&serde_json::to_string(&loc_round).unwrap())
                .unwrap(),
            loc_round
        );

        let fmt_default: FormatterSpec = serde_json::from_str(r#"{"DateTime":{}}"#).unwrap();
        assert_eq!(
            fmt_default,
            FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: 0,
            }
        );
        let fmt_round = FormatterSpec::DateTime {
            format: Some("%b %d".into()),
            tz_offset_secs: -18000,
        };
        assert_eq!(
            serde_json::from_str::<FormatterSpec>(&serde_json::to_string(&fmt_round).unwrap())
                .unwrap(),
            fmt_round
        );
    }
}
