use super::kernels::{
    LinearGridParams, bin_linear_count_or_any, bin_linear_minmax, bin_linear_std,
    bin_linear_sum_or_mean,
};

#[test]
fn parallel_chunk_binning_matches_single_threaded_reference() {
    let n = 120_000usize;
    let mut s = 0x1234_5678_9abc_def0_u64;
    let mut next = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        x.push(next() * 10.0);
        y.push(next() * 10.0);
        v.push(next() * 20.0 - 10.0);
    }
    let p = LinearGridParams {
        nx: 64,
        n_cells: 64 * 48,
        nx_max: 63,
        ny_max: 47,
        tx0: 0.0,
        tx1: 10.0,
        ty0: 0.0,
        ty1: 10.0,
        inv_dx: 64.0 / 10.0,
        inv_dy: 48.0 / 10.0,
    };

    let mut ref_counts = vec![0u64; p.n_cells];
    let mut ref_sums = vec![0.0_f64; p.n_cells];
    let mut ref_mean = vec![0.0_f64; p.n_cells];
    let mut ref_m2 = vec![0.0_f64; p.n_cells];
    let mut ref_min = vec![f64::INFINITY; p.n_cells];
    let mut ref_max = vec![f64::NEG_INFINITY; p.n_cells];
    let mut ref_total = 0u64;
    for i in 0..n {
        if let Some(idx) = p.map(x[i], y[i]) {
            let c = ref_counts[idx] + 1;
            ref_counts[idx] = c;
            ref_sums[idx] += v[i];
            if v[i] < ref_min[idx] {
                ref_min[idx] = v[i];
            }
            if v[i] > ref_max[idx] {
                ref_max[idx] = v[i];
            }
            let d = v[i] - ref_mean[idx];
            let nm = ref_mean[idx] + d / (c as f64);
            ref_mean[idx] = nm;
            ref_m2[idx] += d * (v[i] - nm);
            ref_total += 1;
        }
    }

    let (c_vals, c_cnt, c_tot) = bin_linear_count_or_any(&x, &y, p, false);
    assert_eq!(c_tot, ref_total);
    assert_eq!(c_cnt, ref_counts);
    for i in 0..p.n_cells {
        let exp = if ref_counts[i] > 0 {
            ref_counts[i] as f64
        } else {
            f64::NAN
        };
        assert_eq!(c_vals[i].to_bits(), exp.to_bits());
    }

    let (min_vals, min_cnt, min_tot) = bin_linear_minmax(&x, &y, &v, p, false);
    assert_eq!((min_tot, min_cnt), (ref_total, ref_counts.clone()));
    for i in 0..p.n_cells {
        let exp = if ref_counts[i] > 0 {
            ref_min[i]
        } else {
            f64::NAN
        };
        assert_eq!(min_vals[i].to_bits(), exp.to_bits());
    }

    let (s_vals, s_cnt, s_tot) = bin_linear_sum_or_mean(&x, &y, &v, p, false);
    assert_eq!((s_tot, s_cnt), (ref_total, ref_counts.clone()));
    for i in 0..p.n_cells {
        if ref_counts[i] > 0 {
            assert!((s_vals[i] - ref_sums[i]).abs() < 1e-11);
        } else {
            assert!(s_vals[i].is_nan());
        }
    }

    let (std_vals, std_cnt, std_tot) = bin_linear_std(&x, &y, &v, p);
    assert_eq!((std_tot, std_cnt), (ref_total, ref_counts.clone()));
    for i in 0..p.n_cells {
        if ref_counts[i] > 0 {
            let exp = (ref_m2[i] / (ref_counts[i] as f64)).max(0.0).sqrt();
            assert!((std_vals[i] - exp).abs() < 1e-11);
        } else {
            assert!(std_vals[i].is_nan());
        }
    }
}
