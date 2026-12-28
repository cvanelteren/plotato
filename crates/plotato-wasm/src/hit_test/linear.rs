use super::resolve::{dist_point_to_segment_sq, linear_data_window};
use super::series::LocalHit;

pub(super) struct LinearQuery {
    pub(super) ox: f64,
    pub(super) kx: f64,
    pub(super) oy: f64,
    pub(super) ky: f64,
    pub(super) px: f64,
    pub(super) py: f64,
    pub(super) best_r: f64,
    pub(super) best_d2: f64,
    pub(super) strict: bool,
}

pub(super) fn hit_test_scatter_linear(
    q: &mut LinearQuery,
    x: &[f64],
    y: &[f64],
    c_values: Option<&[f64]>,
    source_indices: Option<&[usize]>,
) -> Option<LocalHit> {
    let n = x.len().min(y.len());
    let (mut x_lo, mut x_hi) = linear_data_window(q.ox, q.kx, q.px, q.best_r);
    let (mut y_lo, mut y_hi) = linear_data_window(q.oy, q.ky, q.py, q.best_r);
    let mut local = None;

    for i in 0..n {
        let xi = x[i];
        if !(xi >= x_lo && xi <= x_hi) {
            continue;
        }
        let yi = y[i];
        if !(yi >= y_lo && yi <= y_hi) {
            continue;
        }
        let sx = q.ox + xi * q.kx;
        let sy = q.oy + yi * q.ky;
        let dx = sx - q.px;
        let dy = sy - q.py;
        let d2 = dx * dx + dy * dy;
        if d2.is_finite()
            && (if q.strict {
                d2 < q.best_d2
            } else {
                d2 <= q.best_d2
            })
        {
            q.best_d2 = d2;
            q.best_r = d2.sqrt();
            q.strict = true;
            (x_lo, x_hi) = linear_data_window(q.ox, q.kx, q.px, q.best_r);
            (y_lo, y_hi) = linear_data_window(q.oy, q.ky, q.py, q.best_r);
            let pt_idx = source_indices.and_then(|v| v.get(i).copied()).unwrap_or(i);
            let val = c_values
                .and_then(|cv| cv.get(i).copied())
                .filter(|v| v.is_finite())
                .or(Some(yi));
            local = Some(LocalHit {
                point_index: pt_idx,
                data_x: xi,
                data_y: yi,
                screen_x: sx,
                screen_y: sy,
                dist_sq: d2,
                value: val,
            });
        }
    }
    local
}

pub(super) fn hit_test_line_linear(q: &mut LinearQuery, x: &[f64], y: &[f64]) -> Option<LocalHit> {
    let n = x.len().min(y.len());
    let (mut x_lo, mut x_hi) = linear_data_window(q.ox, q.kx, q.px, q.best_r);
    let (mut y_lo, mut y_hi) = linear_data_window(q.oy, q.ky, q.py, q.best_r);
    let mut local = None;
    let mut prev_valid = false;
    let mut prev_i = 0usize;
    let mut prev_x = 0.0f64;
    let mut prev_y = 0.0f64;

    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        if !xi.is_finite() || !yi.is_finite() {
            prev_valid = false;
            continue;
        }
        let in_x = xi >= x_lo && xi <= x_hi;
        let seg_x_may_hit =
            prev_valid && !((xi < x_lo && prev_x < x_lo) || (xi > x_hi && prev_x > x_hi));
        if !in_x && !seg_x_may_hit {
            prev_valid = true;
            prev_i = i;
            prev_x = xi;
            prev_y = yi;
            continue;
        }
        let sx = q.ox + xi * q.kx;
        let sy = q.oy + yi * q.ky;
        if in_x && yi >= y_lo && yi <= y_hi {
            let dx = sx - q.px;
            let dy = sy - q.py;
            let vd2 = dx * dx + dy * dy;
            if vd2.is_finite()
                && (if q.strict {
                    vd2 < q.best_d2
                } else {
                    vd2 <= q.best_d2
                })
            {
                q.best_d2 = vd2;
                q.best_r = vd2.sqrt();
                q.strict = true;
                (x_lo, x_hi) = linear_data_window(q.ox, q.kx, q.px, q.best_r);
                (y_lo, y_hi) = linear_data_window(q.oy, q.ky, q.py, q.best_r);
                local = Some(LocalHit {
                    point_index: i,
                    data_x: xi,
                    data_y: yi,
                    screen_x: sx,
                    screen_y: sy,
                    dist_sq: vd2,
                    value: Some(yi),
                });
            }
        }
        if seg_x_may_hit && !((yi < y_lo && prev_y < y_lo) || (yi > y_hi && prev_y > y_hi)) {
            let psx = q.ox + prev_x * q.kx;
            let psy = q.oy + prev_y * q.ky;
            let (seg_d2, seg_t) = dist_point_to_segment_sq(q.px, q.py, psx, psy, sx, sy);
            if seg_d2.is_finite()
                && (if q.strict {
                    seg_d2 < q.best_d2
                } else {
                    seg_d2 <= q.best_d2
                })
            {
                q.best_d2 = seg_d2;
                q.best_r = seg_d2.sqrt();
                q.strict = true;
                (x_lo, x_hi) = linear_data_window(q.ox, q.kx, q.px, q.best_r);
                (y_lo, y_hi) = linear_data_window(q.oy, q.ky, q.py, q.best_r);
                let (use_idx, use_dx, use_dy, use_sx, use_sy) = if seg_t < 0.5 {
                    (prev_i, prev_x, prev_y, psx, psy)
                } else {
                    (i, xi, yi, sx, sy)
                };
                local = Some(LocalHit {
                    point_index: use_idx,
                    data_x: use_dx,
                    data_y: use_dy,
                    screen_x: use_sx,
                    screen_y: use_sy,
                    dist_sq: seg_d2,
                    value: Some(use_dy),
                });
            }
        }
        prev_valid = true;
        prev_i = i;
        prev_x = xi;
        prev_y = yi;
    }
    local
}
