use crate::CoreError;
use crate::sci_proj::{
    ScatterStyle, StrokeSpec, fmt_compact_num, positive_or, push_scatter, sanitize_alpha,
    theme_color,
};
use crate::spec::{AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{
    Color, FontWeight, HatchPattern, LineStyle, MarkerShape, TextAlign, TextVAlign, Theme,
};

use super::config::{interp_logp, sanitize_skew_params};
use super::grid::{emit_skew_profile, push_inline_label};
use super::thermo::{mixing_ratio_from_e, virtual_temp_c};
use super::{
    KELVIN_OFFSET, RD, SkewTSoundingConfig, SkewTSoundingSummary, lcl, parcel_profile,
    saturation_vapor_pressure_hpa, skew_x,
};

/// Internal sample point along a sounding paired with its lifted parcel temperature
/// and virtual temperatures (equal to dry temperatures when moisture data is absent).
#[derive(Debug, Clone, Copy)]
pub(super) struct BuoyancySample {
    pub(super) p: f64,
    pub(super) t_env: f64,
    pub(super) t_parcel: f64,
    pub(super) tv_env: f64,
    pub(super) tv_parcel: f64,
}

impl BuoyancySample {
    #[inline]
    fn buoyancy(&self) -> f64 {
        self.tv_parcel - self.tv_env
    }

    #[inline]
    fn lerp_lnp(a: Self, b: Self, f: f64) -> Self {
        let f = f.clamp(0.0, 1.0);
        let p = (a.p.ln() + f * (b.p.ln() - a.p.ln())).exp();
        Self {
            p,
            t_env: a.t_env + f * (b.t_env - a.t_env),
            t_parcel: a.t_parcel + f * (b.t_parcel - a.t_parcel),
            tv_env: a.tv_env + f * (b.tv_env - a.tv_env),
            tv_parcel: a.tv_parcel + f * (b.tv_parcel - a.tv_parcel),
        }
    }
}

/// Split environmental and parcel profiles into exact virtual-buoyancy zero-crossing bands,
/// emit CAPE/CIN `PatchSpec::Polygon` fills, and integrate CAPE and CIN (`J kg^-1`).
///
/// - LFC is identified at or above `p_lcl` (when supplied), preventing shallow dry
///   superadiabatic surface layers from being misclassified as LFC/CAPE.
/// - CAPE is integrated and shaded strictly between LFC and EL.
/// - CIN is integrated and shaded strictly from the surface to LFC (`0.0` with no
///   CIN shading when no LFC exists).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_and_shade_cape_cin(
    ax: &mut AxesSpec,
    samples: &[BuoyancySample],
    p_lcl: Option<f64>,
    p_ref: f64,
    skew_deg: f64,
    shade_cape: bool,
    shade_cin: bool,
    cape_color: Color,
    cin_color: Color,
    cape_alpha: f32,
    cin_alpha: f32,
) -> (f64, f64, Option<f64>, Option<f64>) {
    if samples.len() < 2 {
        return (0.0, 0.0, None, None);
    }

    // Step 1: Ensure `p_lcl` appears explicitly as a vertex if it falls strictly inside a segment.
    let mut with_lcl: Vec<BuoyancySample> = Vec::with_capacity(samples.len() + 1);
    with_lcl.push(samples[0]);
    for win in samples.windows(2) {
        let a = win[0];
        let b = win[1];
        if let Some(pl) = p_lcl
            && a.p > pl + 1e-6
            && b.p < pl - 1e-6
        {
            let ua = a.p.ln();
            let ub = b.p.ln();
            if (ub - ua).abs() > 1e-12 {
                let f = (pl.ln() - ua) / (ub - ua);
                let mut mid = BuoyancySample::lerp_lnp(a, b, f);
                mid.p = pl;
                with_lcl.push(mid);
            }
        }
        with_lcl.push(b);
    }

    // Step 2: Build an augmented sample list with exact ln(p)-interpolated virtual-buoyancy zero crossings.
    let mut dense: Vec<BuoyancySample> = Vec::with_capacity(with_lcl.len() * 2);
    dense.push(with_lcl[0]);
    for win in with_lcl.windows(2) {
        let a = win[0];
        let b = win[1];
        let da = a.buoyancy();
        let db = b.buoyancy();
        if (da > 0.0 && db < 0.0) || (da < 0.0 && db > 0.0) {
            let f = (da / (da - db)).clamp(0.0, 1.0);
            let mut cross = BuoyancySample::lerp_lnp(a, b, f);
            let tv_mid = 0.5 * (cross.tv_env + cross.tv_parcel);
            cross.tv_env = tv_mid;
            cross.tv_parcel = tv_mid;
            dense.push(cross);
        }
        dense.push(b);
    }

    // Determine LFC (first positive buoyancy at or above LCL) and EL (last/lowest pressure
    // with positive buoyancy at or above LCL).
    let lcl_bound = p_lcl.unwrap_or(f64::INFINITY);
    let mut lfc_p: Option<f64> = None;
    let mut el_p: Option<f64> = None;
    for win in dense.windows(2) {
        if win[0].p > lcl_bound + 1e-6 {
            continue;
        }
        let mid_diff = 0.5 * (win[0].buoyancy() + win[1].buoyancy());
        if mid_diff > 1e-9 {
            if lfc_p.is_none() {
                lfc_p = Some(win[0].p);
            }
            el_p = Some(win[1].p);
        }
    }

    // If no LFC exists (stable sounding), both CAPE and CIN are 0.0 and no buoyancy bands are shaded.
    let (Some(lfc), Some(el)) = (lfc_p, el_p) else {
        return (0.0, 0.0, None, None);
    };

    // Integrate CAPE (strictly between LFC and EL) & CIN (strictly between surface and LFC)
    // and collect contiguous positive/negative shading bands.
    let mut cape = 0.0_f64;
    let mut cin = 0.0_f64;

    let safe_cape_alpha = sanitize_alpha(cape_alpha, 0.24);
    let safe_cin_alpha = sanitize_alpha(cin_alpha, 0.22);

    let emit_band = |ax: &mut AxesSpec, band: &[BuoyancySample], is_positive: bool| {
        if band.len() < 2 || !(is_positive && shade_cape || !is_positive && shade_cin) {
            return;
        }
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(band.len() * 2);
        for s in band {
            let x_env = skew_x(s.t_env, s.p, p_ref, skew_deg);
            if x_env.is_finite() {
                pts.push([x_env, s.p]);
            }
        }
        for s in band.iter().rev() {
            let x_par = skew_x(s.t_parcel, s.p, p_ref, skew_deg);
            if x_par.is_finite() {
                pts.push([x_par, s.p]);
            }
        }
        if pts.len() >= 3 {
            let (facecolor, alpha) = if is_positive {
                (cape_color, safe_cape_alpha)
            } else {
                (cin_color, safe_cin_alpha)
            };
            ax.patches.push(PatchSpec::Polygon {
                points: pts,
                facecolor,
                edgecolor: None,
                edgewidth: 0.0,
                alpha,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });
        }
    };

    let mut cur_band: Vec<BuoyancySample> = Vec::new();
    let mut cur_sign: Option<bool> = None; // Some(true) = CAPE, Some(false) = CIN

    for win in dense.windows(2) {
        let (a, b) = (win[0], win[1]);
        if a.p <= 0.0 || b.p <= 0.0 || b.p >= a.p {
            continue;
        }
        let d_lnp = (a.p / b.p).ln(); // > 0 on ascent
        let mean_diff = 0.5 * (a.buoyancy() + b.buoyancy());
        let energy = RD * mean_diff * d_lnp;

        let in_cape_layer = a.p <= lfc + 1e-6 && b.p >= el - 1e-6;
        let in_cin_layer = b.p >= lfc - 1e-6;

        let seg_sign = if mean_diff > 1e-9 && in_cape_layer {
            cape += energy;
            Some(true)
        } else if mean_diff < -1e-9 && in_cin_layer {
            cin += energy;
            Some(false)
        } else {
            None
        };

        if seg_sign != cur_sign {
            if let Some(pos) = cur_sign {
                emit_band(ax, &cur_band, pos);
            }
            cur_band.clear();
            cur_sign = seg_sign;
            if seg_sign.is_some() {
                cur_band.push(a);
                cur_band.push(b);
            }
        } else if seg_sign.is_some() {
            cur_band.push(b);
        }
    }

    if let Some(pos) = cur_sign {
        emit_band(ax, &cur_band, pos);
    }

    (cape.max(0.0), cin.min(0.0), lfc_p, el_p)
}

/// Plot an atmospheric radiosonde sounding (`pressure_hpa`, `temp_c`, optional
/// `dewpoint_c`) onto a Skew-T log-P [`AxesSpec`], with optional lifted parcel
/// profile, LCL marker, and CAPE/CIN buoyancy shading.
///
/// - Environmental temperature `T` is plotted in red.
/// - Dewpoint `Td` (when provided) is plotted in green/teal.
/// - Non-finite or non-positive pressure levels are skipped gracefully.
/// - Input levels are sorted internally from highest pressure (surface) to lowest
///   pressure (aloft) so curves and polygons never self-intersect.
pub fn apply_skewt_sounding(
    ax: &mut AxesSpec,
    pressure_hpa: &[f64],
    temp_c: &[f64],
    dewpoint_c: Option<&[f64]>,
    cfg: &SkewTSoundingConfig,
    theme: &Theme,
) -> Result<SkewTSoundingSummary, CoreError> {
    if pressure_hpa.len() != temp_c.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "skewt sounding: pressure_hpa.len() ({}) != temp_c.len() ({})",
            pressure_hpa.len(),
            temp_c.len()
        )));
    }
    if let Some(td) = dewpoint_c
        && td.len() != pressure_hpa.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "skewt sounding: dewpoint_c.len() ({}) != pressure_hpa.len() ({})",
            td.len(),
            pressure_hpa.len()
        )));
    }

    let (p_ref, skew_deg) = sanitize_skew_params(cfg.p_ref, cfg.skew_deg);
    let lw = positive_or(cfg.linewidth, 2.0);
    let parcel_lw = positive_or(cfg.parcel_linewidth, 1.4);

    let dark = is_dark_theme(theme);
    let bg = ax.config.facecolor.unwrap_or(theme.axes_facecolor);
    let temp_col = theme_color(
        cfg.temp_color,
        dark,
        (0xf8, 0x71, 0x71),
        Color::from_srgb_u8(0xdc, 0x26, 0x26),
    );
    let td_col = theme_color(
        cfg.dewpoint_color,
        dark,
        (0x34, 0xd3, 0x99),
        Color::from_srgb_u8(0x05, 0x96, 0x69),
    );
    let parcel_col = theme_color(
        cfg.parcel_color,
        dark,
        (0xe5, 0xe7, 0xeb),
        Color::from_srgb_u8(0x1f, 0x29, 0x37),
    );
    let cape_col = theme_color(
        cfg.cape_color,
        dark,
        (0xf8, 0x71, 0x71),
        Color::from_srgb_u8(0xef, 0x44, 0x44),
    );
    let cin_col = theme_color(
        cfg.cin_color,
        dark,
        (0x60, 0xa5, 0xfa),
        Color::from_srgb_u8(0x3b, 0x82, 0xf6),
    );

    // Collect valid temperature levels sorted descending in pressure (surface -> top).
    let mut temp_levels: Vec<(f64, f64, Option<f64>)> = Vec::with_capacity(pressure_hpa.len());
    for i in 0..pressure_hpa.len() {
        let p = pressure_hpa[i];
        let t = temp_c[i];
        if !p.is_finite() || p <= 0.0 || !t.is_finite() || t <= -KELVIN_OFFSET {
            continue;
        }
        let td = dewpoint_c
            .and_then(|s| s.get(i).copied())
            .filter(|v| v.is_finite() && *v > -KELVIN_OFFSET);
        temp_levels.push((p, t, td));
    }

    if temp_levels.is_empty() {
        return Ok(SkewTSoundingSummary::default());
    }

    temp_levels.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    // Also collect all valid dewpoint levels (even at levels where T might be NaN).
    let mut td_levels: Vec<(f64, f64)> = Vec::new();
    if let Some(td_slice) = dewpoint_c {
        for (&p, &td) in pressure_hpa.iter().zip(td_slice.iter()) {
            if p.is_finite() && p > 0.0 && td.is_finite() && td > -KELVIN_OFFSET {
                td_levels.push((p, td));
            }
        }
        td_levels.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    }

    let mut summary = SkewTSoundingSummary {
        n_valid_levels: temp_levels.len(),
        ..SkewTSoundingSummary::default()
    };

    // Optional parcel profile, LCL diagnostics, and CAPE/CIN shading.
    let need_parcel = cfg.show_parcel || cfg.shade_cape || cfg.shade_cin || cfg.show_lcl_marker;
    if need_parcel {
        let (p0, t0, td0) = temp_levels[0];
        let lcl_pair = td0.and_then(|td| lcl(p0, t0, td));
        if let Some((p_lcl, t_lcl)) = lcl_pair {
            summary.lcl_pressure_hpa = Some(p_lcl);
            summary.lcl_temp_c = Some(t_lcl);
        }

        // Build a smooth pressure grid merging sounding levels with dense log-P samples
        // and the exact LCL level so parcel curves and CAPE/CIN polygons stay smooth.
        let p_surface = temp_levels[0].0;
        let p_top_snd = temp_levels[temp_levels.len() - 1].0;
        let mut grid_p: Vec<f64> = temp_levels.iter().map(|&(p, _, _)| p).collect();
        if let Some((p_lcl, _)) = lcl_pair
            && p_lcl < p_surface
            && p_lcl > p_top_snd
        {
            grid_p.push(p_lcl);
        }
        if p_surface > p_top_snd * (1.0 + 1e-6) {
            let n_extra = 48usize;
            let u0 = p_surface.ln();
            let u1 = p_top_snd.ln();
            for i in 1..n_extra {
                let frac = (i as f64) / (n_extra as f64);
                grid_p.push((u0 + frac * (u1 - u0)).exp());
            }
        }
        grid_p.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        grid_p.dedup_by(|a, b| (*a - *b).abs() < 1e-5);

        let parcel_t = parcel_profile(&grid_p, t0, td0);

        // Interpolate environmental temperature (and dewpoint when supplied) in ln(p)
        // onto grid_p, computing virtual temperatures for accurate buoyancy integration.
        let use_virtual = !td_levels.is_empty() && td0.is_some();
        let parcel_r0 = td0
            .map(|td| mixing_ratio_from_e(saturation_vapor_pressure_hpa(td.min(t0)), p0))
            .unwrap_or(0.0);
        let p_lcl_opt = lcl_pair.map(|(p_lcl, _)| p_lcl);

        let mut buoyancy_samples = Vec::with_capacity(grid_p.len());
        let mut env_idx = 0usize;
        let mut td_idx = 0usize;
        for (&p, &tp) in grid_p.iter().zip(parcel_t.iter()) {
            if !tp.is_finite() {
                continue;
            }
            let te = interp_logp(&temp_levels, &mut env_idx, p, |&(lp, lt, _)| (lp, lt));

            let (tv_env, tv_parcel) = if use_virtual {
                let env_r = if td_levels.len() >= 2
                    && p <= td_levels[0].0 + 1e-6
                    && p >= td_levels[td_levels.len() - 1].0 - 1e-6
                {
                    let tde = interp_logp(&td_levels, &mut td_idx, p, |&pair| pair);
                    mixing_ratio_from_e(saturation_vapor_pressure_hpa(tde.min(te)), p)
                } else if td_levels.len() == 1 && (td_levels[0].0 - p).abs() < 1e-6 {
                    mixing_ratio_from_e(saturation_vapor_pressure_hpa(td_levels[0].1.min(te)), p)
                } else {
                    0.0
                };

                let parcel_rs = mixing_ratio_from_e(saturation_vapor_pressure_hpa(tp), p);
                let parcel_r = match p_lcl_opt {
                    Some(p_lcl) if p < p_lcl => parcel_rs,
                    _ => parcel_r0.min(parcel_rs),
                };

                (virtual_temp_c(te, env_r), virtual_temp_c(tp, parcel_r))
            } else {
                (te, tp)
            };

            buoyancy_samples.push(BuoyancySample {
                p,
                t_env: te,
                t_parcel: tp,
                tv_env,
                tv_parcel,
            });
        }

        let (cape, cin, lfc_p, el_p) = compute_and_shade_cape_cin(
            ax,
            &buoyancy_samples,
            p_lcl_opt,
            p_ref,
            skew_deg,
            cfg.shade_cape,
            cfg.shade_cin,
            cape_col,
            cin_col,
            cfg.cape_alpha,
            cfg.cin_alpha,
        );
        summary.cape_j_kg = cape;
        summary.cin_j_kg = cin;
        summary.lfc_pressure_hpa = lfc_p;
        summary.el_pressure_hpa = el_p;

        if cfg.show_parcel && buoyancy_samples.len() >= 2 {
            emit_skew_profile(
                ax,
                buoyancy_samples.iter().map(|s| (s.p, s.t_parcel)),
                p_ref,
                skew_deg,
                cfg.show_legend.then(|| cfg.parcel_label.clone()),
                StrokeSpec::new(parcel_col, parcel_lw, LineStyle::Dashed, 0.9, cfg.zorder),
            );
        }

        if cfg.show_lcl_marker
            && let Some((p_lcl, t_lcl)) = lcl_pair
        {
            let lx = skew_x(t_lcl, p_lcl, p_ref, skew_deg);
            if lx.is_finite() {
                push_scatter(
                    ax,
                    vec![lx],
                    vec![p_lcl],
                    vec![34.0],
                    None,
                    ScatterStyle {
                        color: parcel_col,
                        marker: MarkerShape::Diamond,
                        edgecolor: Some(bg),
                        edgewidth: 1.0,
                        alpha: 1.0,
                        zorder: cfg.zorder + 4,
                    },
                );
                push_inline_label(
                    ax,
                    format!("LCL ({} hPa)", fmt_compact_num(p_lcl, 2)),
                    [lx + 2.2, p_lcl],
                    parcel_col,
                    bg,
                    7.5,
                    (TextAlign::Left, TextVAlign::Center, FontWeight::Bold),
                );
            }
        }
    }

    // Plot dewpoint (Td, green/teal) and environmental temperature (T, red) profiles.
    emit_skew_profile(
        ax,
        td_levels.iter().copied(),
        p_ref,
        skew_deg,
        cfg.show_legend.then(|| cfg.dewpoint_label.clone()),
        StrokeSpec::solid(td_col, lw, 1.0, cfg.zorder + 1),
    );
    emit_skew_profile(
        ax,
        temp_levels.iter().map(|&(p, t, _)| (p, t)),
        p_ref,
        skew_deg,
        cfg.show_legend.then(|| cfg.temp_label.clone()),
        StrokeSpec::solid(temp_col, lw, 1.0, cfg.zorder + 2),
    );

    Ok(summary)
}
