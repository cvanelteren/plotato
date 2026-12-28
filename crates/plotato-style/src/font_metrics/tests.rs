use super::*;

#[test]
fn cjk_wide_character_detection_and_measurement() {
    assert!(crate::contains_cjk("温度分布 (℃)"));
    assert!(crate::contains_cjk("東京データ"));
    assert!(crate::contains_cjk("서울 그래프"));
    assert!(!crate::contains_cjk("Temperature (K)"));

    let fs = 10.0;
    let (w_cjk, h_cjk) = crate::estimate_text_size("温度分布", fs, false);
    assert!(
        w_cjk >= 3.5 * fs && w_cjk <= 4.5 * fs,
        "expected 4 CJK ideographs to measure ~4.0 em wide, got {w_cjk:.2}pt"
    );
    assert!(h_cjk >= fs);

    let w_real = measure_plain_run_width_real("温度分布", fs, false, false, "")
        .expect("real CJK width measurement");
    assert!(
        w_real >= 3.0 * fs && w_real <= 5.0 * fs,
        "expected real CJK width for 4 ideographs in [30, 50]pt, got {w_real:.2}pt"
    );

    let w_mixed = measure_plain_run_width_real("Time 時間 ($t$)", fs, false, false, "").unwrap();
    let w_ascii = measure_plain_run_width_real("Time  ($t$)", fs, false, false, "").unwrap();
    assert!(
        w_mixed > w_ascii + 1.4 * fs,
        "mixed CJK+Latin width ({w_mixed:.2}) should exceed ASCII-only ({w_ascii:.2}) by ~2 em"
    );
}
