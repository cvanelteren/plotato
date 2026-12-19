use crate::scale::ScaleKind;
use chrono::{DateTime, Datelike, NaiveDate, Timelike};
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

/// Compute human-friendly major/minor ticks for any `ScaleKind`.
pub fn compute_ticks(min: f64, max: f64, scale: &ScaleKind, target_count: usize) -> TickResult {
    let n = target_count.max(2);

    match scale {
        ScaleKind::Categorical(labels) => compute_categorical_ticks(min, max, labels),
        ScaleKind::Log { base } => compute_log_ticks(min, max, *base, n),
        ScaleKind::Symlog { linthresh, base } => compute_symlog_ticks(min, max, *linthresh, *base, n),
        ScaleKind::DateTime => compute_datetime_ticks(min, max, n),
        ScaleKind::Linear => compute_linear_ticks(min, max, n, scale),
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
    let span = hi - lo;
    let raw_step = span / (target_count.saturating_sub(1).max(1) as f64);
    let base_exp = raw_step.log10().floor() as i32;

    // Candidate nice multipliers and their minor subdivision counts (4 or 5).
    const CANDIDATES: &[(f64, i64, i32, usize)] = &[
        (1.0, 1, 0, 5),
        (2.0, 2, 0, 4),
        (2.5, 25, -1, 5),
        (5.0, 5, 0, 5),
    ];

    let mut best_score = f64::INFINITY;
    let mut best = (10_f64.powi(base_exp), 1_i64, base_exp, 5_usize);

    for exp_offset in -1..=1 {
        let exp = base_exp + exp_offset;
        for &(mult, mult_int, mult_exp_shift, sub_divs) in CANDIDATES {
            let step = mult * 10_f64.powi(exp);
            if !step.is_finite() || step <= 0.0 {
                continue;
            }
            let eps = 1e-9;
            let k_start = (lo / step - eps).ceil() as i64;
            let k_end = (hi / step + eps).floor() as i64;
            let count = (k_end - k_start + 1).max(0) as usize;
            if count < 2 {
                continue;
            }

            let count_err = (count as f64 - target_count as f64).abs();
            // Small preference for 1, 2, 5 over 2.5 when tick counts tie.
            let mult_penalty = if (mult - 2.5).abs() < 1e-9 { 0.15 } else { 0.0 };
            let score = count_err + mult_penalty;
            if score < best_score {
                best_score = score;
                best = (step, mult_int, exp + mult_exp_shift, sub_divs);
            }
        }
    }

    best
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
    if span <= 1e-14 * scale_mag {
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
    let k_start = ((lo - tol) / step).ceil() as i64;
    let k_end = ((hi + tol) / step).floor() as i64;

    let mut major = Vec::new();
    for k in k_start..=k_end {
        let v = pow10_scaled(k, mult_int, exp10);
        if v >= lo - tol && v <= hi + tol {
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
    raw_base: f64,
    target_count: usize,
) -> TickResult {
    let lt = linthresh.abs().max(1e-12);
    let base = if raw_base.is_finite() && raw_base > 1.0 + 1e-9 {
        raw_base
    } else {
        10.0
    };
    let scale = ScaleKind::Symlog {
        linthresh: lt,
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

fn compute_datetime_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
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

    let target_step = span / (target_count.saturating_sub(1).max(1) as f64);
    let chosen = CANDIDATES
        .iter()
        .copied()
        .min_by(|a, b| {
            let ea = (a.approx_secs() - target_step).abs();
            let eb = (b.approx_secs() - target_step).abs();
            ea.total_cmp(&eb)
        })
        .unwrap_or(DateInterval::Seconds(86400.0));

    let step_secs = chosen.approx_secs();
    let mut values = Vec::new();

    match chosen {
        DateInterval::Seconds(s) => {
            let tol = s * 1e-6;
            let k_start = ((lo - tol) / s).ceil() as i64;
            let k_end = ((hi + tol) / s).floor() as i64;
            for k in k_start..=k_end {
                let ts = (k as f64) * s;
                if ts >= lo - tol && ts <= hi + tol {
                    values.push(ts);
                }
            }
        }
        DateInterval::Months(m_step) => {
            if let (Some(dt_lo), Some(dt_hi)) = (
                DateTime::from_timestamp(lo.floor() as i64, 0),
                DateTime::from_timestamp(hi.ceil() as i64, 0),
            ) {
                let mut y = dt_lo.year();
                let mut m0 = (dt_lo.month0() / m_step) * m_step; // 0-indexed month
                for _ in 0..512 {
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
        DateInterval::Years(y_step) => {
            if let (Some(dt_lo), Some(dt_hi)) = (
                DateTime::from_timestamp(lo.floor() as i64, 0),
                DateTime::from_timestamp(hi.ceil() as i64, 0),
            ) {
                let mut y = dt_lo.year() - dt_lo.year().rem_euclid(y_step);
                for _ in 0..512 {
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
        ScaleKind::Linear | ScaleKind::Symlog { .. } => format_numeric_tick(val, step),
    }
}

fn format_datetime_tick(val: f64, step: f64) -> String {
    let whole = val.floor();
    let frac = val - whole;
    let mut secs = whole as i64;
    let mut nanos = (frac * 1e9).round() as u32;
    if nanos >= 1_000_000_000 {
        secs += 1;
        nanos -= 1_000_000_000;
    }

    let Some(dt) = DateTime::from_timestamp(secs, nanos) else {
        return format_numeric_tick(val, step);
    };

    let s = step.abs();
    if s >= 360.0 * 86400.0 && dt.month() == 1 && dt.day() == 1 && dt.hour() == 0 && dt.minute() == 0 {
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
    if s == "-0" {
        "0".to_string()
    } else {
        s
    }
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
        ((-step_abs.log10().floor() as i32) + 4).clamp(4, 9) as usize
    } else {
        8
    };
    trim_decimal_zeros(format!("{val:.prec$}"))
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
        assert_eq!(
            format_tick(1.0, &ScaleKind::Categorical(cats), 1.0),
            "Beta"
        );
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
        assert_eq!(
            format_tick(0.1 + 0.2, &ScaleKind::Linear, 0.1),
            "0.3"
        );
        assert_eq!(format_tick(100_000.0, &ScaleKind::Linear, 25_000.0), "1e5");
        assert_eq!(format_tick(250_000.0, &ScaleKind::Linear, 50_000.0), "2.5e5");
        assert_eq!(format_tick(0.0005, &ScaleKind::Linear, 0.0001), "5e-4");
        assert_eq!(format_tick(-0.00025, &ScaleKind::Linear, 0.00005), "-2.5e-4");
        assert_eq!(format_tick(0.001, &ScaleKind::Log { base: 10.0 }, 1.0), "10^-3");
        assert_eq!(format_tick(10_000.0, &ScaleKind::Log { base: 10.0 }, 1.0), "10^4");
    }

    #[test]
    fn regression_symlog_subdecade_log_nonpositive_and_extreme_linear_spans() {
        // Symlog sub-decade outside [-linthresh, linthresh] must fall back to >= 2 linear ticks
        let sym_sub = compute_ticks(
            2.0,
            8.0,
            &ScaleKind::Symlog {
                linthresh: 1.0,
                base: 10.0,
            },
            5,
        );
        assert!(sym_sub.major.len() >= 2, "got {:?}", sym_sub.major);
        assert!(sym_sub.major.iter().all(|t| t.value >= 2.0 && t.value <= 8.0));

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
}
