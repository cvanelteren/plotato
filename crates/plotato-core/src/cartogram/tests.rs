use super::*;
use crate::spec::GridCell;
use plotato_style::Theme;

fn square_ring(x0: f64, y0: f64, size: f64) -> Vec<(f64, f64)> {
    vec![
        (x0, y0),
        (x0 + size, y0),
        (x0 + size, y0 + size),
        (x0, y0 + size),
    ]
}

#[test]
fn dorling_cartogram_has_zero_overlap_and_proportional_areas() {
    let mut ax = AxesSpec::new(
        0,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 1,
            colspan: 1,
        },
    );
    // 6 closely packed squares with wildly varying weights
    let rings = vec![
        vec![square_ring(0.0, 0.0, 2.0)],
        vec![square_ring(2.0, 0.0, 2.0)],
        vec![square_ring(4.0, 0.0, 2.0)],
        vec![square_ring(0.0, 2.0, 2.0)],
        vec![square_ring(2.0, 2.0, 2.0)],
        vec![square_ring(4.0, 2.0, 2.0)],
    ];
    let vals = [100.0, 25.0, 400.0, 9.0, 64.0, 144.0];
    let cfg = CartogramConfig {
        kind: CartogramKind::Dorling,
        padding: 0.05,
        ..CartogramConfig::default()
    };
    let res = apply_cartogram(&mut ax, &rings, &vals, None, None, &cfg, &Theme::default()).unwrap();
    assert_eq!(res.circles.len(), 6);
    assert!(
        res.max_overlap <= 1e-6,
        "Dorling circles must not overlap; max_overlap={}",
        res.max_overlap
    );
    // Verify circle areas are strictly proportional to values: r_2^2 / r_0^2 == 400 / 100 == 4
    let ratio = (res.circles[2].radius.powi(2)) / (res.circles[0].radius.powi(2));
    assert!(
        (ratio - 4.0).abs() < 1e-6,
        "area ratio expected 4.0, got {ratio}"
    );
}

#[test]
fn contiguous_gastner_newman_reduces_area_error() {
    // 2x2 contiguous grid of equal-area squares with 4:1 value contrast
    let rings = vec![
        vec![vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]],
        vec![vec![[10.0, 0.0], [20.0, 0.0], [20.0, 10.0], [10.0, 10.0]]],
        vec![vec![[0.0, 10.0], [10.0, 10.0], [10.0, 20.0], [0.0, 20.0]]],
        vec![vec![[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]],
    ];
    let vals = [40.0, 10.0, 10.0, 40.0];
    let (_, init_err, final_err, final_areas, _) = solve_contiguous_cartogram(&rings, &vals, 40, 3);
    assert!(
        final_err < init_err * 0.45,
        "contiguous cartogram should strongly reduce area error: init={init_err}, final={final_err}"
    );
    // High-value cells (0 and 3) must expand noticeably relative to low-value cells (1 and 2)
    assert!(final_areas[0] > final_areas[1] * 2.0);
    assert!(final_areas[3] > final_areas[2] * 2.0);
}
