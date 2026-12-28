use super::*;

#[test]
fn linear_and_log_round_trip() {
    let lin = ScaleKind::Linear;
    assert_eq!(scale_forward(5.0, &lin), 5.0);
    assert_eq!(scale_inverse(5.0, &lin), 5.0);
    assert!((scale_normalize(5.0, 0.0, 10.0, &lin) - 0.5).abs() < 1e-12);

    let log10 = ScaleKind::Log { base: 10.0 };
    assert!((scale_forward(100.0, &log10) - 2.0).abs() < 1e-12);
    assert!((scale_inverse(2.0, &log10) - 100.0).abs() < 1e-12);
    assert!((scale_normalize(10.0, 1.0, 100.0, &log10) - 0.5).abs() < 1e-12);
    assert!(scale_forward(0.0, &log10).is_nan());
    assert!(scale_forward(-5.0, &log10).is_nan());
    assert!(scale_forward(f64::NAN, &log10).is_nan());
}

#[test]
fn symlog_round_trip_and_normalize() {
    let sym = ScaleKind::Symlog {
        linthresh: 1.0,
        linscale: 2.0,
        base: 10.0,
    };
    for &v in &[-1000.0, -10.0, -1.0, -0.5, 0.0, 0.5, 1.0, 10.0, 1000.0] {
        let f = scale_forward(v, &sym);
        let inv = scale_inverse(f, &sym);
        assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
    }
    assert!((scale_forward(1.0, &sym) - 2.0).abs() < 1e-12);
    assert!((scale_forward(10.0, &sym) - 3.0).abs() < 1e-12);
    assert!((scale_normalize(0.0, -100.0, 100.0, &sym) - 0.5).abs() < 1e-12);
}

#[test]
fn normalize_degenerate_bounds() {
    assert_eq!(scale_normalize(5.0, 5.0, 5.0, &ScaleKind::Linear), 0.5);
    assert_eq!(
        scale_normalize(1.0, f64::NAN, 10.0, &ScaleKind::Linear),
        0.5
    );
}

#[test]
fn logit_round_trip_clamping_and_normalize() {
    let logit = ScaleKind::Logit;
    assert!(scale_forward(0.5, &logit).abs() < 1e-12);
    assert!((scale_inverse(0.0, &logit) - 0.5).abs() < 1e-12);
    // Clamped cleanly near boundaries -> never NaN
    assert!(scale_forward(0.0, &logit).is_finite());
    assert!(scale_forward(1.0, &logit).is_finite());
    assert!(scale_forward(-0.5, &logit).is_finite());
    assert!(scale_forward(1.5, &logit).is_finite());

    for &p in &[0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999] {
        let f = scale_forward(p, &logit);
        let inv = scale_inverse(f, &logit);
        assert!((inv - p).abs() < 1e-12, "p={p}, inv={inv}");
    }
    assert!((scale_normalize(0.5, 0.01, 0.99, &logit) - 0.5).abs() < 1e-12);
}

#[test]
fn power_signed_round_trip_and_normalize() {
    let pow_sqrt = ScaleKind::Power {
        gamma: 0.5,
        inverse: false,
    };
    for &v in &[-100.0, -9.0, -1.0, 0.0, 1.0, 4.0, 25.0] {
        let f = scale_forward(v, &pow_sqrt);
        let inv = scale_inverse(f, &pow_sqrt);
        assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
    }
    assert!((scale_forward(-9.0, &pow_sqrt) + 3.0).abs() < 1e-12);
    assert!((scale_normalize(0.0, -4.0, 4.0, &pow_sqrt) - 0.5).abs() < 1e-12);

    let pow_inv = ScaleKind::Power {
        gamma: 2.0,
        inverse: true,
    };
    assert!((scale_forward(9.0, &pow_inv) - 3.0).abs() < 1e-12);
    assert!((scale_inverse(3.0, &pow_inv) - 9.0).abs() < 1e-12);
}

#[test]
fn inverse_scale_round_trip_and_monotone() {
    let inv_scale = ScaleKind::Inverse;
    assert!(scale_forward(0.0, &inv_scale).is_nan());
    assert!(scale_forward(-2.0, &inv_scale).is_nan());
    assert!(scale_inverse(0.0, &inv_scale).is_nan());
    assert!(scale_inverse(1.0, &inv_scale).is_nan());

    // Monotone increasing for x > 0
    assert!(scale_forward(1.0, &inv_scale) < scale_forward(2.0, &inv_scale));
    assert!(scale_forward(2.0, &inv_scale) < scale_forward(10.0, &inv_scale));
    for &v in &[0.01, 0.25, 1.0, 2.5, 100.0] {
        let f = scale_forward(v, &inv_scale);
        let inv = scale_inverse(f, &inv_scale);
        assert!((inv - v).abs() < 1e-12);
    }
    assert!((scale_normalize(2.0, 1.0, 3.0, &inv_scale) - 0.75).abs() < 1e-12);
}

#[test]
fn sine_lat_and_mercator_lat_round_trip() {
    let sine = ScaleKind::SineLat;
    assert!((scale_forward(30.0, &sine) - 0.5).abs() < 1e-12);
    assert!((scale_inverse(0.5, &sine) - 30.0).abs() < 1e-12);
    assert!((scale_normalize(0.0, -90.0, 90.0, &sine) - 0.5).abs() < 1e-12);
    for &lat in &[-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0] {
        let f = scale_forward(lat, &sine);
        let inv = scale_inverse(f, &sine);
        assert!((inv - lat).abs() < 1e-10);
    }

    let merc = ScaleKind::MercatorLat { thresh: 80.0 };
    assert!(scale_forward(0.0, &merc).abs() < 1e-12);
    assert!(scale_inverse(0.0, &merc).abs() < 1e-12);
    assert!((scale_normalize(0.0, -60.0, 60.0, &merc) - 0.5).abs() < 1e-12);
    for &lat in &[-80.0, -60.0, -30.0, 0.0, 30.0, 60.0, 80.0] {
        let f = scale_forward(lat, &merc);
        let inv = scale_inverse(f, &merc);
        assert!((inv - lat).abs() < 1e-10);
    }
    // Clamped cleanly at thresh
    assert!((scale_forward(90.0, &merc) - scale_forward(80.0, &merc)).abs() < 1e-12);
    assert!((scale_forward(-90.0, &merc) - scale_forward(-80.0, &merc)).abs() < 1e-12);
}

#[test]
fn exp_cutoff_and_asinh_round_trips() {
    let exp_s = ScaleKind::Exp {
        a: 10.0,
        b: 1.0,
        c: 1.0,
        inverse: false,
    };
    assert!((scale_forward(2.0, &exp_s) - 100.0).abs() < 1e-10);
    assert!((scale_inverse(100.0, &exp_s) - 2.0).abs() < 1e-10);
    let exp_inv = ScaleKind::Exp {
        a: 10.0,
        b: 1.0,
        c: 1.0,
        inverse: true,
    };
    assert!((scale_forward(100.0, &exp_inv) - 2.0).abs() < 1e-10);
    assert!((scale_inverse(2.0, &exp_inv) - 100.0).abs() < 1e-10);

    let cut = ScaleKind::Cutoff {
        thresholds: vec![0.0, 10.0, 20.0, 30.0],
        scales: vec![1.0, 0.5, 2.0],
    };
    for &v in &[-5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0] {
        let f = scale_forward(v, &cut);
        let inv = scale_inverse(f, &cut);
        assert!((inv - v).abs() < 1e-10, "v={v}, f={f}, inv={inv}");
    }
    assert!((scale_forward(15.0, &cut) - 12.5).abs() < 1e-12);

    // Cutoff with infinity jump
    let jump = ScaleKind::Cutoff {
        thresholds: vec![0.0, 10.0, 20.0, 30.0],
        scales: vec![1.0, f64::INFINITY, 1.0],
    };
    assert!((scale_forward(5.0, &jump) - 5.0).abs() < 1e-12);
    assert!((scale_forward(15.0, &jump) - 10.0).abs() < 1e-12);
    assert!((scale_forward(25.0, &jump) - 15.0).abs() < 1e-12);
    assert!((scale_inverse(15.0, &jump) - 25.0).abs() < 1e-12);

    let asinh_s = ScaleKind::Asinh { linear_width: 2.0 };
    for &v in &[-100.0, -2.0, 0.0, 2.0, 100.0] {
        let f = scale_forward(v, &asinh_s);
        let inv = scale_inverse(f, &asinh_s);
        assert!((inv - v).abs() < 1e-10);
    }
}

#[test]
fn scale_kind_serde_round_trip() {
    let kinds = [
        ScaleKind::Linear,
        ScaleKind::Log { base: 10.0 },
        ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        },
        ScaleKind::Categorical(vec!["a".into(), "b".into()]),
        ScaleKind::DateTime,
        ScaleKind::Logit,
        ScaleKind::Power {
            gamma: 0.5,
            inverse: false,
        },
        ScaleKind::Inverse,
        ScaleKind::SineLat,
        ScaleKind::MercatorLat { thresh: 85.0 },
        ScaleKind::Exp {
            a: 10.0,
            b: 1.0,
            c: 1.0,
            inverse: false,
        },
        ScaleKind::Cutoff {
            thresholds: vec![0.0, 10.0, 20.0],
            scales: vec![1.0, 0.5],
        },
        ScaleKind::Asinh { linear_width: 1.0 },
        ScaleKind::logicle_default(),
    ];
    for k in &kinds {
        let json = serde_json::to_string(k).unwrap();
        let decoded: ScaleKind = serde_json::from_str(&json).unwrap();
        assert_eq!(&decoded, k);
    }

    // Backward-compat defaults on Symlog.linscale, Power.inverse, MercatorLat.thresh, Asinh.linear_width, Logicle.*
    let old_sym: ScaleKind =
        serde_json::from_str(r#"{"Symlog":{"linthresh":1.0,"base":10.0}}"#).unwrap();
    assert_eq!(
        old_sym,
        ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0
        }
    );
    let old_pow: ScaleKind = serde_json::from_str(r#"{"Power":{"gamma":0.5}}"#).unwrap();
    assert_eq!(
        old_pow,
        ScaleKind::Power {
            gamma: 0.5,
            inverse: false
        }
    );
    let old_merc: ScaleKind = serde_json::from_str(r#"{"MercatorLat":{}}"#).unwrap();
    assert_eq!(old_merc, ScaleKind::MercatorLat { thresh: 85.0 });
    let default_logicle: ScaleKind = serde_json::from_str(r#"{"Logicle":{}}"#).unwrap();
    assert_eq!(
        default_logicle,
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        }
    );
}

#[test]
fn logicle_round_trip_monotonicity_and_anchors() {
    let configs = [
        ScaleKind::logicle_default(),
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: 0.5,
        },
        ScaleKind::Logicle {
            t: 10_000.0,
            w: 0.75,
            m: 4.0,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: 1_000_000.0,
            w: 0.0,
            m: 5.0,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: 65_536.0,
            w: 1.0,
            m: 4.5,
            a: 0.25,
        },
    ];

    for scale in &configs {
        let ScaleKind::Logicle { t, w, m, a } = *scale else {
            unreachable!();
        };
        // Exact anchor points: B(x1) = 0 and B(1) = T
        let expected_x1 = (w + a) / (m + a);
        let y0 = scale_forward(0.0, scale);
        assert!(
            (y0 - expected_x1).abs() < 1e-14,
            "y0={y0}, x1={expected_x1}"
        );
        assert!(scale_inverse(y0, scale).abs() < 1e-12);

        let y_top = scale_forward(t, scale);
        assert!((y_top - 1.0).abs() < 1e-12, "y_top={y_top}");
        assert!((scale_inverse(1.0, scale) - t).abs() < 1e-7);

        // Strict monotonicity & high-precision round-trip across negative, linear, and log regimes
        let mut samples = vec![
            -5_000.0,
            -500.0,
            -50.0,
            -1.0,
            -1e-4,
            0.0,
            1e-4,
            1.0,
            10.0,
            100.0,
            1_000.0,
            10_000.0,
            100_000.0,
            t,
            10.0 * t,
        ];
        samples.sort_by(|lhs, rhs| lhs.total_cmp(rhs));
        samples.dedup();
        let mut prev = f64::NEG_INFINITY;
        for &x in &samples {
            let y = scale_forward(x, scale);
            assert!(y.is_finite(), "x={x}, y={y}");
            assert!(y > prev, "non-monotone at x={x}: {y} <= {prev}");
            prev = y;

            let x_back = scale_inverse(y, scale);
            let tol = 1e-9 * (1.0 + x.abs());
            assert!(
                (x_back - x).abs() <= tol,
                "round-trip failed for x={x}: y={y}, x_back={x_back}"
            );
        }
    }

    // Non-finite inputs and invalid parameter combinations return NaN safely without panicking
    let def = ScaleKind::logicle_default();
    assert!(scale_forward(f64::NAN, &def).is_nan());
    assert!(scale_forward(f64::INFINITY, &def).is_nan());
    assert!(scale_forward(f64::NEG_INFINITY, &def).is_nan());
    assert!(scale_inverse(f64::NAN, &def).is_nan());
    assert!(scale_inverse(f64::INFINITY, &def).is_nan());
    assert!(scale_inverse(f64::NEG_INFINITY, &def).is_nan());

    // Normalized mapping over [0, T]
    let norm_zero = scale_normalize(0.0, 0.0, 262_144.0, &def);
    let norm_top = scale_normalize(262_144.0, 0.0, 262_144.0, &def);
    assert!(norm_zero.abs() < 1e-12);
    assert!((norm_top - 1.0).abs() < 1e-12);

    // Invalid parameter combination (w >= m) returns NaN safely
    let bad = ScaleKind::Logicle {
        t: 262_144.0,
        w: 5.0,
        m: 4.5,
        a: 0.0,
    };
    assert!(scale_forward(100.0, &bad).is_nan());
    assert!(scale_inverse(0.5, &bad).is_nan());
}

#[test]
fn logicle_small_t_near_zero_monotonicity_and_accuracy() {
    // Near-zero strict non-decreasing monotonicity on default params (regression for unscaled 1e-13 floor).
    let def = ScaleKind::logicle_default();
    let near_zero = [
        -1e-12, -5e-14, -4e-14, -1e-14, 0.0, 1e-14, 4e-14, 5e-14, 1e-13, 1e-12,
    ];
    let mut prev = f64::NEG_INFINITY;
    for &x in &near_zero {
        let y = scale_forward(x, &def);
        assert!(y.is_finite(), "x={x}, y={y}");
        assert!(y >= prev, "non-monotone near zero at x={x}: {y} < {prev}");
        prev = y;
    }
    assert!(scale_forward(4e-14, &def) <= scale_forward(5e-14, &def));
    assert!(scale_forward(-5e-14, &def) <= scale_forward(-4e-14, &def));

    // Small T scales must maintain purely relative accuracy (no 1e-13 absolute floor).
    let small_cases = [
        (1e-6, -1e-9),
        (1e-6, 1e-9),
        (1e-12, 1e-15),
        (1e-12, -1e-15),
        (1e-24, 1e-27),
    ];
    for &(t, x) in &small_cases {
        let s = ScaleKind::Logicle {
            t,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        };
        let y = scale_forward(x, &s);
        let x_back = scale_inverse(y, &s);
        let rel_err = (x_back - x).abs() / x.abs();
        assert!(
            rel_err < 1e-11,
            "small T={t}, x={x}: y={y}, x_back={x_back}, rel_err={rel_err}"
        );
    }
}

#[test]
fn logicle_log_space_d_solver_and_overflow_guards() {
    // Large w_norm * b where linear-space bisection previously stalled with lo == 0.
    let coeffs = LogicleCoeffs::try_new(262_144.0, 39.0, 80.0, 0.0)
        .expect("M=80, W=39, A=0 must solve cleanly in log-space");
    let w_norm = 39.0 / 80.0;
    let residual = 2.0 * (coeffs.d.ln() - coeffs.b.ln()) + w_norm * (coeffs.b + coeffs.d);
    assert!(
        residual.abs() < 1e-12,
        "transcendental residual too large: {residual}"
    );
    // Verify B''(x1) = a0 * b^2 - c0 * d^2 == 0 to machine precision.
    let b2_pos = coeffs.a0 * coeffs.b * coeffs.b;
    let b2_neg = coeffs.c0 * coeffs.d * coeffs.d;
    let b2_rel = (b2_pos - b2_neg).abs() / b2_pos;
    assert!(b2_rel < 1e-13, "B''(x1) broken: rel_err={b2_rel}");

    // Round-trip on M=80, W=39, A=0.
    for &x in &[-1e3, -1.0, 0.0, 1.0, 1e3, 262_144.0] {
        let y = coeffs.forward(x);
        let x_back = coeffs.inverse(y);
        let tol = 1e-10 * (1.0 + x.abs());
        assert!(
            (x_back - x).abs() <= tol,
            "M=80 round-trip failed for x={x}: y={y}, x_back={x_back}"
        );
    }

    // Underflow in d (z < -745) is rejected gracefully instead of producing d = 0.
    assert!(LogicleCoeffs::try_new(262_144.0, 999.0, 2000.0, 0.0).is_err());

    // Multiplier-aware overflow guards in eval_u: bu in (704.2, 709.0] must never produce NaN.
    let def = LogicleCoeffs::try_new(262_144.0, 0.5, 4.5, 0.0).unwrap();
    for &bu in &[700.0, 704.0, 705.0, 707.0, 709.0, 800.0] {
        let u = bu / def.b;
        let (val, deriv) = def.eval_u(u);
        assert!(!val.is_nan() && !deriv.is_nan(), "NaN at bu={bu}");
        if bu <= def.max_bu_deriv {
            assert!(val.is_finite() && deriv.is_finite(), "overflow at bu={bu}");
        }
        if bu <= def.max_bu_val {
            assert!(val.is_finite(), "val overflow at bu={bu}");
        }
    }

    // Extreme |x| round-trips and stays finite in forward().
    for &x in &[-1e300, -1e100, 1e100, 1e300, f64::MAX, -f64::MAX] {
        let y = def.forward(x);
        assert!(y.is_finite(), "forward({x}) not finite: {y}");
        if x.abs() <= 1e300 {
            let x_back = def.inverse(y);
            let rel = (x_back - x).abs() / x.abs();
            assert!(rel < 1e-12, "extreme roundtrip x={x}: x_back={x_back}");
        }
    }
}

#[test]
fn logicle_domain_validation_rejects_invalid_params_without_silent_defaults() {
    let invalid_cases = [
        ScaleKind::Logicle {
            t: -10.0,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: 0.0,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: f64::NAN,
            w: 0.5,
            m: 4.5,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: 262_144.0,
            w: -0.1,
            m: 4.5,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 0.0,
            a: 0.0,
        },
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: f64::NAN,
        },
        // 2*w >= m must be rejected even when 2*w < m + a!
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 2.5,
            m: 4.5,
            a: 1.0,
        },
        // w + a >= m must be rejected.
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: 4.0,
        },
        // a < -w must be rejected.
        ScaleKind::Logicle {
            t: 262_144.0,
            w: 0.5,
            m: 4.5,
            a: -0.6,
        },
    ];
    for s in &invalid_cases {
        assert!(
            scale_forward(100.0, s).is_nan(),
            "expected NaN forward for invalid {s:?}"
        );
        assert!(
            scale_inverse(0.5, s).is_nan(),
            "expected NaN inverse for invalid {s:?}"
        );
    }

    // Valid negative a with -w <= a and 2*w < m works cleanly.
    let neg_a = ScaleKind::Logicle {
        t: 262_144.0,
        w: 0.5,
        m: 4.5,
        a: -0.5,
    };
    assert!(scale_forward(0.0, &neg_a).abs() < 1e-14);
    assert!((scale_forward(262_144.0, &neg_a) - 1.0).abs() < 1e-12);
}

#[test]
fn cutoff_fast_and_unsorted_paths_agree() {
    let sorted = ScaleKind::Cutoff {
        thresholds: vec![0.0, 10.0, 30.0],
        scales: vec![0.5, 2.0, 0.25, 1.5],
    };
    let unsorted = ScaleKind::Cutoff {
        thresholds: vec![30.0, f64::NAN, 0.0, 10.0],
        scales: vec![0.5, 2.0, 0.25, 1.5],
    };
    for &v in &[-5.0, 0.0, 5.0, 10.0, 20.0, 30.0, 50.0] {
        let f_s = scale_forward(v, &sorted);
        let f_u = scale_forward(v, &unsorted);
        assert!((f_s - f_u).abs() < 1e-12, "v={v}, f_s={f_s}, f_u={f_u}");
        let inv_s = scale_inverse(f_s, &sorted);
        let inv_u = scale_inverse(f_u, &unsorted);
        assert!((inv_s - v).abs() < 1e-12, "v={v}, inv_s={inv_s}");
        assert!((inv_u - v).abs() < 1e-12, "v={v}, inv_u={inv_u}");
    }
}
