//! Linear, log, symlog, categorical, and datetime tick locators.

use super::*;

pub(super) fn compute_linear_ticks(
    min: f64,
    max: f64,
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

pub(super) fn log_base(v: f64, base: f64) -> f64 {
    if (base - 10.0).abs() < 1e-9 {
        v.log10()
    } else if (base - 2.0).abs() < 1e-9 {
        v.log2()
    } else {
        v.log(base)
    }
}

pub(super) fn compute_log_ticks(
    min: f64,
    max: f64,
    raw_base: f64,
    target_count: usize,
) -> TickResult {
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

pub(super) fn compute_symlog_ticks(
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

pub(super) fn compute_categorical_ticks(min: f64, max: f64, labels: &[String]) -> TickResult {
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
pub(super) enum DateInterval {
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

pub(super) fn parse_date_interval(name: &str, step: usize) -> Option<DateInterval> {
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

pub(super) fn compute_datetime_ticks(min: f64, max: f64, target_count: usize) -> TickResult {
    compute_datetime_ticks_with_interval(min, max, target_count, None)
}

pub(super) fn compute_datetime_ticks_with_interval(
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
