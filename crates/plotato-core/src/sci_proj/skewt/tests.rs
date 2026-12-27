use super::sounding::{BuoyancySample, compute_and_shade_cape_cin};
use super::thermo::moist_lapse_dt_dlnp;
use super::*;
use crate::CoreError;
use crate::scale::ScaleKind;
use crate::sci_proj::test_axes as make_axes;
use crate::spec::{AxesSpec, PatchSpec, SeriesSpec};
use plotato_style::{Color, Theme};

#[test]
fn bolton_saturation_vapor_pressure_and_inverse() {
    // Exact anchor at 0 °C: 6.112 hPa.
    assert!((saturation_vapor_pressure_hpa(0.0) - 6.112).abs() < 1e-12);
    // Standard meteorological checkpoints from Bolton (1980) Eq. (10).
    let es20 = saturation_vapor_pressure_hpa(20.0);
    assert!((es20 - 23.369_47).abs() < 1e-4, "got {es20}");
    let es_m40 = saturation_vapor_pressure_hpa(-40.0);
    assert!((es_m40 - 0.189_576).abs() < 1e-4, "got {es_m40}");

    // Strict monotonicity and round-trip inversion.
    let mut prev = 0.0;
    for t in (-60..=45).step_by(5) {
        let tc = t as f64;
        let es = saturation_vapor_pressure_hpa(tc);
        assert!(es > prev, "e_s must increase with T at {tc} °C");
        prev = es;
        let td = dewpoint_from_vapor_pressure_c(es);
        assert!((td - tc).abs() < 1e-9, "round-trip failed at {tc}: {td}");
    }

    // Non-finite and unphysical inputs produce NaN without panicking.
    assert!(saturation_vapor_pressure_hpa(f64::NAN).is_nan());
    assert!(saturation_vapor_pressure_hpa(-250.0).is_nan());
    assert!(dewpoint_from_vapor_pressure_c(0.0).is_nan());
    assert!(dewpoint_from_vapor_pressure_c(-5.0).is_nan());
}

#[test]
fn mixing_ratio_temp_round_trips_bolton() {
    for &w in &[0.4, 2.0, 10.0, 24.0] {
        for &p in &[1000.0, 850.0, 500.0] {
            let tc = mixing_ratio_temp_c(w, p);
            assert!(tc.is_finite());
            let es = saturation_vapor_pressure_hpa(tc);
            let w_back = 1e3 * EPSILON * es / (p - es);
            assert!(
                (w_back - w).abs() < 1e-8,
                "mixing ratio mismatch for w={w}, p={p}: got {w_back}"
            );
        }
        // Lower pressure at fixed mixing ratio yields colder temperature.
        assert!(mixing_ratio_temp_c(w, 500.0) < mixing_ratio_temp_c(w, 1000.0));
    }

    assert!(mixing_ratio_temp_c(0.0, 1000.0).is_nan());
    assert!(mixing_ratio_temp_c(10.0, 0.0).is_nan());
    assert!(mixing_ratio_temp_c(f64::NAN, 1000.0).is_nan());
}

#[test]
fn skew_x_geometry_and_inverse() {
    // Identity at p == p_ref and when skew_deg == 0.
    assert!((skew_x(15.0, 1000.0, 1000.0, 45.0) - 15.0).abs() < 1e-12);
    assert!((skew_x(15.0, 500.0, 1000.0, 0.0) - 15.0).abs() < 1e-12);

    // Ascending (lower pressure) shifts x to the right for positive skew_deg.
    let x500 = skew_x(0.0, 500.0, 1000.0, 45.0);
    let x200 = skew_x(0.0, 200.0, 1000.0, 45.0);
    assert!(x500 > 0.0);
    assert!(x200 > x500);

    // Exact inverse.
    let t_back = inv_skew_x(x200, 200.0, 1000.0, 45.0);
    assert!(t_back.abs() < 1e-12);

    // Invalid inputs return NaN safely.
    assert!(skew_x(10.0, 0.0, 1000.0, 45.0).is_nan());
    assert!(skew_x(10.0, 500.0, -1.0, 45.0).is_nan());
    assert!(skew_x(f64::NAN, 500.0, 1000.0, 45.0).is_nan());
}

#[test]
fn dry_adiabat_poisson_and_monotonicity() {
    assert!((dry_adiabat_temp_c(20.0, 1000.0) - 20.0).abs() < 1e-12);

    let expected_500 = (20.0 + KELVIN_OFFSET) * 0.5_f64.powf(0.2854) - KELVIN_OFFSET;
    assert!((dry_adiabat_temp_c(20.0, 500.0) - expected_500).abs() < 1e-12);

    // Strict decrease with decreasing pressure.
    let pressures = [1050.0, 1000.0, 850.0, 700.0, 500.0, 300.0, 100.0];
    for win in pressures.windows(2) {
        let t_lo = dry_adiabat_temp_c(25.0, win[0]);
        let t_hi = dry_adiabat_temp_c(25.0, win[1]);
        assert!(t_hi < t_lo, "dry adiabat must cool on ascent");
        assert!((potential_temp_c(t_hi, win[1]) - 25.0).abs() < 1e-10);
    }

    assert!(dry_adiabat_temp_c(20.0, 0.0).is_nan());
    assert!(dry_adiabat_temp_c(-300.0, 500.0).is_nan());
}

#[test]
fn moist_adiabat_rk4_monotonicity_and_accuracy() {
    let prof = moist_adiabat_profile(20.0, 1000.0, 100.0, 80);
    assert_eq!(prof.len(), 81);
    assert!((prof[0].0 - 1000.0).abs() < 1e-12);
    assert!((prof[0].1 - 20.0).abs() < 1e-12);
    assert!((prof[80].0 - 100.0).abs() < 1e-12);

    // Strict monotonicity: pressure and temperature both strictly decrease on ascent.
    for win in prof.windows(2) {
        assert!(win[1].0 < win[0].0, "pressure must decrease on ascent");
        assert!(
            win[1].1 < win[0].1,
            "moist adiabat temperature must decrease on ascent"
        );
    }

    // Moist adiabat stays strictly warmer than the dry adiabat from the same anchor
    // because of latent heat release.
    for &(p, t_moist) in prof.iter().skip(1) {
        let t_dry = dry_adiabat_temp_c(20.0, p);
        assert!(
            t_moist > t_dry,
            "moist adiabat ({t_moist:.2} °C) must be warmer than dry ({t_dry:.2} °C) at {p:.1} hPa"
        );
    }

    // RK4 convergence check: 40 steps vs 400 steps agrees to < 1e-4 °C at 100 hPa.
    let coarse = moist_adiabat_profile(20.0, 1000.0, 100.0, 40);
    let fine = moist_adiabat_profile(20.0, 1000.0, 100.0, 400);
    let diff = (coarse.last().unwrap().1 - fine.last().unwrap().1).abs();
    assert!(diff < 1e-4, "RK4 convergence diff too large: {diff}");

    // Downward integration warms monotonically.
    let down = moist_adiabat_profile(20.0, 1000.0, 1050.0, 10);
    assert_eq!(down.len(), 11);
    assert!(down.last().unwrap().1 > 20.0);

    // Graceful handling of edge cases.
    assert!(moist_adiabat_profile(f64::NAN, 1000.0, 100.0, 20).is_empty());
    assert!(moist_adiabat_profile(20.0, -10.0, 100.0, 20).is_empty());
    assert_eq!(moist_adiabat_profile(20.0, 1000.0, 100.0, 0).len(), 1);
}

#[test]
fn lcl_and_parcel_profile_physics() {
    // Saturated parcel has LCL at the starting level.
    let (p_sat, t_sat) = lcl(1000.0, 20.0, 20.0).unwrap();
    assert!((p_sat - 1000.0).abs() < 1e-9);
    assert!((t_sat - 20.0).abs() < 1e-9);

    // Unsaturated parcel (T=25 °C, Td=15 °C at 1000 hPa) lifts to ~863 hPa, ~12.7 °C.
    let (p_lcl, t_lcl) = lcl(1000.0, 25.0, 15.0).unwrap();
    assert!(p_lcl > 855.0 && p_lcl < 872.0, "got p_lcl={p_lcl}");
    assert!(t_lcl > 12.0 && t_lcl < 13.5, "got t_lcl={t_lcl}");

    // Parcel profile follows dry adiabat below LCL and stays warmer than dry adiabat above LCL.
    let p = [1000.0, 925.0, 850.0, 700.0, 500.0, 300.0, 200.0];
    let prof = parcel_profile(&p, 25.0, Some(15.0));
    assert_eq!(prof.len(), p.len());
    assert!((prof[0] - 25.0).abs() < 1e-9);
    let dry_925 = dry_adiabat_temp_c(25.0, 925.0);
    assert!((prof[1] - dry_925).abs() < 1e-9);
    let dry_500 = dry_adiabat_temp_c(25.0, 500.0);
    assert!(prof[4] > dry_500 + 10.0);
}

#[test]
fn apply_skewt_grid_emits_inverted_log_p_and_reference_curves() {
    let mut ax = make_axes();
    let cfg = SkewTConfig::default();
    let theme = Theme::ultraplot();

    apply_skewt_grid(&mut ax, &cfg, &theme);

    assert_eq!(ax.config.yscale, ScaleKind::Log { base: 10.0 });
    assert_eq!(ax.config.ylim, Some((100.0, 1050.0)));
    assert!(ax.config.invert_y);
    assert_eq!(ax.config.xlim, Some((-40.0, 50.0)));
    assert_eq!(ax.config.xlabel.as_deref(), Some("Temperature ($T$, °C)"));
    assert_eq!(ax.config.ylabel.as_deref(), Some("Pressure ($p$, hPa)"));

    // Emitted isobars, isotherms, dry adiabats, moist adiabats, and mixing ratio lines.
    assert!(ax.series.len() > 40, "got {} series", ax.series.len());
    assert!(!ax.annotations.is_empty());

    // Verify no circular/middle dots anywhere in labels or annotations.
    for ann in &ax.annotations {
        assert!(!ann.text.contains('·') && !ann.text.contains('•') && !ann.text.contains('●'));
    }
    assert!(ax.validate().is_ok());
}

#[test]
fn apply_skewt_sounding_emits_profiles_and_cape_cin_shading() {
    let mut ax = make_axes();
    let grid_cfg = SkewTConfig::default();
    let theme = Theme::ultraplot();
    apply_skewt_grid(&mut ax, &grid_cfg, &theme);

    let n_grid_series = ax.series.len();

    // Classic unstable convective sounding with boundary-layer cap (CIN) and deep CAPE.
    let p = [
        1000.0, 950.0, 900.0, 850.0, 700.0, 500.0, 400.0, 300.0, 250.0, 200.0, 150.0, 100.0,
    ];
    let t = [
        30.0, 26.5, 25.0, 21.0, 8.0, -12.0, -24.0, -40.0, -50.0, -58.0, -60.0, -58.0,
    ];
    let td = [
        22.0, 20.0, 17.0, 12.0, 0.0, -22.0, -34.0, -50.0, -60.0, -68.0, -72.0, -74.0,
    ];

    let mut scfg = SkewTSoundingConfig::from_grid(&grid_cfg);
    scfg.show_parcel = true;
    scfg.shade_cape = true;
    scfg.shade_cin = true;
    scfg.show_lcl_marker = true;

    let summary = apply_skewt_sounding(&mut ax, &p, &t, Some(&td), &scfg, &theme).unwrap();

    assert_eq!(summary.n_valid_levels, p.len());
    assert!(
        summary.cape_j_kg > 500.0,
        "expected strong CAPE, got {}",
        summary.cape_j_kg
    );
    assert!(
        summary.cin_j_kg <= 0.0,
        "CIN must be <= 0, got {}",
        summary.cin_j_kg
    );
    assert!(summary.lcl_pressure_hpa.is_some());
    assert!(summary.lfc_pressure_hpa.is_some());
    assert!(summary.el_pressure_hpa.is_some());

    // Sounding added parcel, Td, T, and LCL marker series.
    assert_eq!(ax.series.len(), n_grid_series + 4);
    // At least one CAPE/CIN polygon patch emitted.
    assert!(
        ax.patches
            .iter()
            .any(|patch| matches!(patch, PatchSpec::Polygon { .. })),
        "expected CAPE/CIN Polygon patches"
    );
    assert!(ax.validate().is_ok());
}

#[test]
fn apply_skewt_sounding_handles_errors_and_invalid_values() {
    let mut ax = make_axes();
    let cfg = SkewTSoundingConfig::default();
    let theme = Theme::ultraplot();

    // Mismatched lengths return DataLengthMismatch.
    let err = apply_skewt_sounding(&mut ax, &[1000.0, 850.0], &[20.0], None, &cfg, &theme);
    assert!(matches!(err, Err(CoreError::DataLengthMismatch(_))));

    let err_td = apply_skewt_sounding(
        &mut ax,
        &[1000.0, 850.0],
        &[20.0, 10.0],
        Some(&[15.0]),
        &cfg,
        &theme,
    );
    assert!(matches!(err_td, Err(CoreError::DataLengthMismatch(_))));

    // Empty and NaN/Inf inputs succeed without panicking.
    let empty = apply_skewt_sounding(&mut ax, &[], &[], None, &cfg, &theme).unwrap();
    assert_eq!(empty.n_valid_levels, 0);

    let dirty = apply_skewt_sounding(
        &mut ax,
        &[f64::NAN, -10.0, 1000.0, f64::INFINITY, 500.0],
        &[10.0, 10.0, 20.0, 0.0, -15.0],
        Some(&[f64::NAN, 5.0, 12.0, 0.0, -25.0]),
        &cfg,
        &theme,
    )
    .unwrap();
    assert_eq!(dirty.n_valid_levels, 2);
    assert!(ax.validate().is_ok());
}

#[test]
fn dewpoint_rejects_unphysical_vapor_pressure() {
    assert!(dewpoint_from_vapor_pressure_c(3.0e8).is_nan());
    assert!(dewpoint_from_vapor_pressure_c(1.0e10).is_nan());
}

#[test]
fn moist_adiabat_bolton_ode_and_physical_bounds() {
    // Bolton Lv(T) + (1 + rs/eps) + cp_v*rs avoids the +0.83 C / +1.49 C warm bias.
    let prof30 = moist_adiabat_profile(30.0, 1000.0, 200.0, 80);
    let t200_30 = prof30.last().unwrap().1;
    assert!(
        (t200_30 - (-32.59)).abs() < 0.15,
        "expected ~-32.59 C at 200 hPa for 30 C adiabat, got {t200_30}"
    );
    let prof40 = moist_adiabat_profile(40.0, 1000.0, 200.0, 80);
    let t200_40 = prof40.last().unwrap().1;
    assert!(
        (t200_40 - (-6.25)).abs() < 0.25,
        "expected ~-6.25 C at 200 hPa for 40 C adiabat, got {t200_40}"
    );

    // Single-step extreme ascent must sub-step and never march below absolute zero.
    let extreme = moist_adiabat_profile(-200.0, 1000.0, 1e-2, 1);
    assert!(!extreme.is_empty());
    for &(_, tc) in &extreme {
        assert!(
            tc > -KELVIN_OFFSET,
            "moist_adiabat_profile went below 0 K: {tc} C"
        );
    }

    // NaN must propagate instead of being clamped to 1 K.
    assert!(moist_lapse_dt_dlnp(f64::NAN, 500.0).is_nan());
    assert!(moist_lapse_dt_dlnp(-280.0, 500.0).is_nan());
}

#[test]
fn moist_adiabat_anchor_consistent_when_1000_outside_domain() {
    let theme = Theme::ultraplot();

    let make_single_moist = |p_bottom: f64, p_top: f64| {
        let mut ax = make_axes();
        let cfg = SkewTConfig {
            p_bottom,
            p_top,
            show_isobars: false,
            show_isotherms: false,
            show_dry_adiabats: false,
            show_moist_adiabats: true,
            show_mixing_ratios: false,
            show_labels: false,
            moist_adiabats: vec![20.0],
            tlim: (-80.0, 80.0),
            ..SkewTConfig::default()
        };
        apply_skewt_grid(&mut ax, &cfg, &theme);
        ax
    };

    let ax_full = make_single_moist(1050.0, 100.0);
    let ax_upper = make_single_moist(700.0, 100.0);

    let sample_t_at = |ax: &AxesSpec, p_target: f64| -> f64 {
        let SeriesSpec::Line { x, y, .. } = &ax.series[0] else {
            panic!("expected moist adiabat line");
        };
        for i in 0..y.len() - 1 {
            if (y[i] >= p_target && y[i + 1] <= p_target)
                || (y[i] <= p_target && y[i + 1] >= p_target)
            {
                let f = (p_target.ln() - y[i].ln()) / (y[i + 1].ln() - y[i].ln());
                let x_interp = x[i] + f * (x[i + 1] - x[i]);
                return inv_skew_x(x_interp, p_target, P0_HPA, 45.0);
            }
        }
        panic!("pressure {p_target} not found in curve");
    };

    let t_full_500 = sample_t_at(&ax_full, 500.0);
    let t_upper_500 = sample_t_at(&ax_upper, 500.0);
    assert!(
        (t_full_500 - t_upper_500).abs() < 0.05,
        "high-elevation moist adiabat shifted: full={t_full_500}, upper={t_upper_500}"
    );
}

#[test]
fn cape_cin_bounds_stable_superadiabatic_and_virtual_temp() {
    let theme = Theme::ultraplot();

    // 1. Completely stable isothermal sounding: CAPE == 0, CIN == 0, no CIN shading polygon!
    let mut ax_stable = make_axes();
    let p_st = [1000.0, 850.0, 700.0, 500.0, 300.0, 200.0];
    let t_st = [10.0, 10.0, 10.0, 10.0, 10.0, 10.0];
    let td_st = [0.0, -5.0, -10.0, -15.0, -25.0, -35.0];
    let scfg = SkewTSoundingConfig {
        show_parcel: true,
        shade_cape: true,
        shade_cin: true,
        show_lcl_marker: true,
        ..SkewTSoundingConfig::default()
    };
    let sum_st =
        apply_skewt_sounding(&mut ax_stable, &p_st, &t_st, Some(&td_st), &scfg, &theme).unwrap();
    assert_eq!(sum_st.cape_j_kg, 0.0);
    assert_eq!(sum_st.cin_j_kg, 0.0);
    assert_eq!(sum_st.lfc_pressure_hpa, None);
    assert_eq!(sum_st.el_pressure_hpa, None);
    assert!(
        ax_stable.patches.is_empty(),
        "stable sounding must not emit spurious CIN shading"
    );

    // 2. Daytime sounding with shallow superadiabatic surface layer below LCL + cap + deep CAPE.
    // Surface T=32, Td=18 -> LCL ~ 825 hPa; env cools faster than dry adiabat 1000->960 (shallow
    // positive buoyancy below LCL), then strong cap at 900-820 hPa, then cold aloft.
    let mut ax_sup = make_axes();
    let p_sup = [1000.0, 960.0, 900.0, 840.0, 750.0, 500.0, 300.0, 200.0];
    let t_sup = [32.0, 26.0, 25.0, 21.0, 12.0, -14.0, -40.0, -58.0];
    let td_sup = [18.0, 15.0, 12.0, 10.0, 2.0, -24.0, -50.0, -68.0];
    let sum_sup =
        apply_skewt_sounding(&mut ax_sup, &p_sup, &t_sup, Some(&td_sup), &scfg, &theme).unwrap();
    let p_lcl = sum_sup.lcl_pressure_hpa.expect("LCL present");
    let p_lfc = sum_sup.lfc_pressure_hpa.expect("LFC present");
    assert!(
        p_lfc <= p_lcl + 1e-6,
        "LFC ({p_lfc} hPa) must be at or above LCL ({p_lcl} hPa), not in sub-LCL superadiabatic layer"
    );
    assert!(
        sum_sup.cin_j_kg < 0.0,
        "cap below LFC must produce negative CIN"
    );
    assert!(
        sum_sup.cape_j_kg > 500.0,
        "expected substantial CAPE above LFC"
    );

    // 3. Virtual temperature correction increases CAPE in a humid boundary layer compared to
    //    integrating dry temperature differences alone.
    let p_hum = [1000.0, 900.0, 800.0, 700.0, 500.0, 300.0, 200.0];
    let t_hum = [30.0, 23.0, 16.0, 9.0, -10.0, -38.0, -56.0];
    let td_hum = [24.0, 14.0, 6.0, -2.0, -24.0, -52.0, -70.0];
    let mut ax_hum = make_axes();
    let sum_hum =
        apply_skewt_sounding(&mut ax_hum, &p_hum, &t_hum, Some(&td_hum), &scfg, &theme).unwrap();
    // Compare against manual dry-only CAPE on the same sounding levels/parcel.
    let parcel_dry = parcel_profile(&p_hum, t_hum[0], Some(td_hum[0]));
    let mut dry_samples = Vec::new();
    for i in 0..p_hum.len() {
        dry_samples.push(BuoyancySample {
            p: p_hum[i],
            t_env: t_hum[i],
            t_parcel: parcel_dry[i],
            tv_env: t_hum[i],
            tv_parcel: parcel_dry[i],
        });
    }
    let mut ax_dry = make_axes();
    let (dry_cape, _, _, _) = compute_and_shade_cape_cin(
        &mut ax_dry,
        &dry_samples,
        sum_hum.lcl_pressure_hpa,
        P0_HPA,
        45.0,
        false,
        false,
        Color::BLACK,
        Color::BLACK,
        0.2,
        0.2,
    );
    assert!(
        sum_hum.cape_j_kg > dry_cape + 100.0,
        "virtual temperature correction should raise humid CAPE: tv_cape={}, dry_cape={dry_cape}",
        sum_hum.cape_j_kg
    );
}
