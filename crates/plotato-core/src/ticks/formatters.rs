//! Tick label formatting for numeric, log, datetime, and spec-driven formatters.

use super::*;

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

fn to_superscript_int(n: i64) -> String {
    n.to_string()
        .chars()
        .map(|ch| match ch {
            '-' => '⁻',
            '0' => '⁰',
            '1' => '¹',
            '2' => '²',
            '3' => '³',
            '4' => '⁴',
            '5' => '⁵',
            '6' => '⁶',
            '7' => '⁷',
            '8' => '⁸',
            '9' => '⁹',
            other => other,
        })
        .collect()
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
            return format!("10{}", to_superscript_int(e));
        }
        let b_str = format_numeric_tick(base, 1.0);
        return format!("{b_str}{}", to_superscript_int(e));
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
