use std::f64::consts::PI;

use super::format::{WcsGridOverlay, WcsSpineTick, choose_astro_step_deg, format_wcs_axis_tick};
use super::project::{celestial_to_native, wrap_pi};
use super::spec::{
    CelestialFrame, WcsOverlaySpec, WcsProjection, WcsSpec, WcsTickFormat,
    transform_celestial_frame,
};

/// Compute curved celestial gridlines and spine-intersected ticks for the primary WCS frame.
pub fn compute_wcs_grid(
    wcs: &WcsSpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    target_lines: usize,
) -> WcsGridOverlay {
    compute_wcs_grid_for_frame(
        wcs,
        &WcsGridFrameParams {
            target_frame: wcs.celestial_frame(),
            x_bounds,
            y_bounds,
            invert_x,
            invert_y,
            target_lines,
            spacing_lon_deg: wcs.spacing_lon_deg,
            spacing_lat_deg: wcs.spacing_lat_deg,
            tick_values_lon_deg: wcs.tick_values_lon_deg.as_deref(),
            tick_values_lat_deg: wcs.tick_values_lat_deg.as_deref(),
            formatter_lon: wcs.formatter_lon,
            formatter_lat: wcs.formatter_lat,
        },
    )
}

/// Compute curved celestial gridlines and spine ticks for a secondary overlay frame (`get_coords_overlay`).
pub fn compute_wcs_overlay_grid(
    wcs: &WcsSpec,
    overlay: &WcsOverlaySpec,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    target_lines: usize,
) -> WcsGridOverlay {
    compute_wcs_grid_for_frame(
        wcs,
        &WcsGridFrameParams {
            target_frame: CelestialFrame::parse(&overlay.frame),
            x_bounds,
            y_bounds,
            invert_x,
            invert_y,
            target_lines,
            spacing_lon_deg: overlay.spacing_lon_deg,
            spacing_lat_deg: overlay.spacing_lat_deg,
            tick_values_lon_deg: None,
            tick_values_lat_deg: None,
            formatter_lon: overlay.formatter_lon,
            formatter_lat: overlay.formatter_lat,
        },
    )
}

fn explicit_min_step(vals: &[f64]) -> Option<f64> {
    if vals.len() < 2 {
        return None;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    let min_diff = sorted
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .filter(|&d| d > 1e-6)
        .fold(f64::INFINITY, f64::min);
    (min_diff.is_finite() && min_diff > 1e-6).then_some(min_diff)
}

struct WcsGridFrameParams<'a> {
    target_frame: CelestialFrame,
    x_bounds: (f64, f64),
    y_bounds: (f64, f64),
    invert_x: bool,
    invert_y: bool,
    target_lines: usize,
    spacing_lon_deg: Option<f64>,
    spacing_lat_deg: Option<f64>,
    tick_values_lon_deg: Option<&'a [f64]>,
    tick_values_lat_deg: Option<&'a [f64]>,
    formatter_lon: WcsTickFormat,
    formatter_lat: WcsTickFormat,
}

fn compute_wcs_grid_for_frame(wcs: &WcsSpec, params: &WcsGridFrameParams<'_>) -> WcsGridOverlay {
    let WcsGridFrameParams {
        target_frame,
        x_bounds,
        y_bounds,
        invert_x,
        invert_y,
        target_lines,
        spacing_lon_deg,
        spacing_lat_deg,
        tick_values_lon_deg,
        tick_values_lat_deg,
        formatter_lon,
        formatter_lat,
    } = *params;
    let x0 = x_bounds.0.min(x_bounds.1);
    let x1 = x_bounds.0.max(x_bounds.1);
    let y0 = y_bounds.0.min(y_bounds.1);
    let y1 = y_bounds.0.max(y_bounds.1);
    if !x0.is_finite()
        || !x1.is_finite()
        || !y0.is_finite()
        || !y1.is_finite()
        || x1 <= x0
        || y1 <= y0
    {
        return WcsGridOverlay::default();
    }

    let mut lons = Vec::with_capacity(81);
    let mut lats = Vec::with_capacity(81);
    for iy in 0..=8 {
        let py = y0 + (y1 - y0) * (iy as f64 / 8.0);
        for ix in 0..=8 {
            let px = x0 + (x1 - x0) * (ix as f64 / 8.0);
            if let Some((lon, lat)) = wcs.pixel_to_world_in_frame(px, py, target_frame) {
                lons.push(lon);
                lats.push(lat);
            }
        }
    }
    if lons.is_empty() || lats.is_empty() {
        return WcsGridOverlay::default();
    }

    let ref_lon = wcs
        .pixel_to_world_in_frame(0.5 * (x0 + x1), 0.5 * (y0 + y1), target_frame)
        .map(|(l, _)| l)
        .unwrap_or(lons[0]);
    let mut lon_min = f64::INFINITY;
    let mut lon_max = f64::NEG_INFINITY;
    for &l in &lons {
        let mut d = (l - ref_lon).rem_euclid(360.0);
        if d > 180.0 {
            d -= 360.0;
        }
        let u = ref_lon + d;
        lon_min = lon_min.min(u);
        lon_max = lon_max.max(u);
    }
    let mut lat_min = f64::INFINITY;
    let mut lat_max = f64::NEG_INFINITY;
    for &b in &lats {
        lat_min = lat_min.min(b);
        lat_max = lat_max.max(b);
    }

    let lon_span = (lon_max - lon_min).clamp(1e-4, 360.0);
    let lat_span = (lat_max - lat_min).clamp(1e-4, 180.0);
    let is_eq = target_frame.is_equatorial();
    let use_ra_steps = matches!(formatter_lon, WcsTickFormat::Hms)
        || (matches!(formatter_lon, WcsTickFormat::Auto) && is_eq);
    let explicit_lons: Vec<f64> = tick_values_lon_deg
        .map(|vals| vals.iter().copied().filter(|v| v.is_finite()).collect())
        .unwrap_or_default();
    let explicit_lats: Vec<f64> = tick_values_lat_deg
        .map(|vals| {
            vals.iter()
                .copied()
                .filter(|v| v.is_finite() && v.abs() < 89.99)
                .collect()
        })
        .unwrap_or_default();
    let has_explicit_lon = !explicit_lons.is_empty();
    let has_explicit_lat = !explicit_lats.is_empty();

    let lon_step = if has_explicit_lon {
        explicit_min_step(&explicit_lons).unwrap_or_else(|| {
            spacing_lon_deg
                .filter(|s| s.is_finite() && *s > 1e-6)
                .unwrap_or_else(|| choose_astro_step_deg(lon_span, use_ra_steps, target_lines))
        })
    } else {
        spacing_lon_deg
            .filter(|s| s.is_finite() && *s > 1e-6)
            .unwrap_or_else(|| choose_astro_step_deg(lon_span, use_ra_steps, target_lines))
    };
    let lat_step = if has_explicit_lat {
        explicit_min_step(&explicit_lats).unwrap_or_else(|| {
            spacing_lat_deg
                .filter(|s| s.is_finite() && *s > 1e-6)
                .unwrap_or_else(|| choose_astro_step_deg(lat_span, false, target_lines))
        })
    } else {
        spacing_lat_deg
            .filter(|s| s.is_finite() && *s > 1e-6)
            .unwrap_or_else(|| choose_astro_step_deg(lat_span, false, target_lines))
    };

    let pad_lon = lon_step * 0.5;
    let pad_lat = lat_step * 0.5;
    let lon_values: Vec<f64> = if has_explicit_lon {
        explicit_lons
    } else {
        let lon_start = ((lon_min - pad_lon) / lon_step).floor() as i64;
        let lon_end = ((lon_max + pad_lon) / lon_step).ceil() as i64;
        (lon_start..=lon_end.min(lon_start + 32))
            .map(|k| (k as f64) * lon_step)
            .collect()
    };
    let lat_values: Vec<f64> = if has_explicit_lat {
        explicit_lats
    } else {
        let lat_start = (((lat_min - pad_lat).max(-89.99)) / lat_step).floor() as i64;
        let lat_end = (((lat_max + pad_lat).min(89.99)) / lat_step).ceil() as i64;
        (lat_start..=lat_end.min(lat_start + 32))
            .map(|k| (k as f64) * lat_step)
            .filter(|v| v.abs() < 89.99)
            .collect()
    };

    let bottom_y = if invert_y { y1 } else { y0 };
    let top_y = if invert_y { y0 } else { y1 };
    let left_x = if invert_x { x1 } else { x0 };
    let right_x = if invert_x { x0 } else { x1 };
    let span_x = x1 - x0;
    let span_y = y1 - y0;
    let margin_x = span_x * 0.05;
    let margin_y = span_y * 0.05;
    let jump_x = span_x * 0.35;
    let jump_y = span_y * 0.35;
    let is_seam_proj = matches!(
        wcs.projection,
        WcsProjection::Car
            | WcsProjection::Mer
            | WcsProjection::Cea
            | WcsProjection::Sfl
            | WcsProjection::Par
            | WcsProjection::Cyp
            | WcsProjection::Ait
            | WcsProjection::Mol
    );
    let native_phi = |lon_deg: f64, lat_deg: f64| -> f64 {
        let (nlon, nlat) =
            transform_celestial_frame(lon_deg, lat_deg, target_frame, wcs.celestial_frame());
        let (phi, _) = celestial_to_native(wcs.projection, nlon, nlat, wcs.crval);
        wrap_pi(phi)
    };

    let mut out = WcsGridOverlay::default();
    let mut lon_bottom = Vec::new();
    let mut lon_top = Vec::new();
    let mut lon_left = Vec::new();
    let mut lon_right = Vec::new();
    let mut lat_bottom = Vec::new();
    let mut lat_top = Vec::new();
    let mut lat_left = Vec::new();
    let mut lat_right = Vec::new();
    let n_samples = 48usize;

    // 1. Constant-lon meridians -> check crossings on all 4 spines (handles arbitrary PA rotations)
    let lat_trace_lo = (lat_min - lat_span * 0.15).max(-89.95);
    let lat_trace_hi = (lat_max + lat_span * 0.15).min(89.95);
    for lon_val in lon_values {
        let label = format_wcs_axis_tick(lon_val, lon_step, formatter_lon, true, is_eq);
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_samples + 1);
        let mut prev_phi: Option<f64> = None;
        for s in 0..=n_samples {
            let lat = lat_trace_lo + (lat_trace_hi - lat_trace_lo) * (s as f64 / n_samples as f64);
            if let Some((px, py)) = wcs.world_to_pixel_in_frame(lon_val, lat, target_frame)
                && px >= x0 - margin_x
                && px <= x1 + margin_x
                && py >= y0 - margin_y
                && py <= y1 + margin_y
            {
                let curr_phi = if is_seam_proj {
                    Some(native_phi(lon_val, lat))
                } else {
                    None
                };
                let jumped = if let Some(&(prev_x, prev_y)) = pts.last() {
                    let dx = (px - prev_x).abs();
                    let dy = (py - prev_y).abs();
                    let big_px_jump = dx > jump_x || dy > jump_y;
                    let phi_wrap = match (prev_phi, curr_phi) {
                        (Some(p0), Some(p1)) => {
                            (p1 - p0).abs() > PI && (dx > span_x * 0.05 || dy > span_y * 0.05)
                        }
                        _ => false,
                    };
                    big_px_jump || phi_wrap
                } else {
                    false
                };
                if jumped {
                    if pts.len() >= 2 {
                        find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lon_bottom, &label);
                        find_horizontal_crossing(&pts, top_y, x0, x1, &mut lon_top, &label);
                        find_vertical_crossing(&pts, left_x, y0, y1, &mut lon_left, &label);
                        find_vertical_crossing(&pts, right_x, y0, y1, &mut lon_right, &label);
                        out.grid_polylines.push(std::mem::take(&mut pts));
                    } else {
                        pts.clear();
                    }
                }
                pts.push((px, py));
                prev_phi = curr_phi;
            } else {
                if pts.len() >= 2 {
                    find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lon_bottom, &label);
                    find_horizontal_crossing(&pts, top_y, x0, x1, &mut lon_top, &label);
                    find_vertical_crossing(&pts, left_x, y0, y1, &mut lon_left, &label);
                    find_vertical_crossing(&pts, right_x, y0, y1, &mut lon_right, &label);
                    out.grid_polylines.push(std::mem::take(&mut pts));
                } else {
                    pts.clear();
                }
                prev_phi = None;
            }
        }
        if pts.len() >= 2 {
            find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lon_bottom, &label);
            find_horizontal_crossing(&pts, top_y, x0, x1, &mut lon_top, &label);
            find_vertical_crossing(&pts, left_x, y0, y1, &mut lon_left, &label);
            find_vertical_crossing(&pts, right_x, y0, y1, &mut lon_right, &label);
            out.grid_polylines.push(pts);
        }
    }

    // 2. Constant-lat parallels -> check crossings on all 4 spines
    let lon_trace_lo = lon_min - lon_span * 0.15;
    let lon_trace_hi = lon_max + lon_span * 0.15;
    for lat_val in lat_values {
        let label = format_wcs_axis_tick(lat_val, lat_step, formatter_lat, false, is_eq);
        let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_samples + 1);
        let mut prev_phi: Option<f64> = None;
        for s in 0..=n_samples {
            let lon = lon_trace_lo + (lon_trace_hi - lon_trace_lo) * (s as f64 / n_samples as f64);
            if let Some((px, py)) = wcs.world_to_pixel_in_frame(lon, lat_val, target_frame)
                && px >= x0 - margin_x
                && px <= x1 + margin_x
                && py >= y0 - margin_y
                && py <= y1 + margin_y
            {
                let curr_phi = if is_seam_proj {
                    Some(native_phi(lon, lat_val))
                } else {
                    None
                };
                let jumped = if let Some(&(prev_x, prev_y)) = pts.last() {
                    let dx = (px - prev_x).abs();
                    let dy = (py - prev_y).abs();
                    let big_px_jump = dx > jump_x || dy > jump_y;
                    let phi_wrap = match (prev_phi, curr_phi) {
                        (Some(p0), Some(p1)) => {
                            (p1 - p0).abs() > PI && (dx > span_x * 0.05 || dy > span_y * 0.05)
                        }
                        _ => false,
                    };
                    big_px_jump || phi_wrap
                } else {
                    false
                };
                if jumped {
                    if pts.len() >= 2 {
                        find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lat_bottom, &label);
                        find_horizontal_crossing(&pts, top_y, x0, x1, &mut lat_top, &label);
                        find_vertical_crossing(&pts, left_x, y0, y1, &mut lat_left, &label);
                        find_vertical_crossing(&pts, right_x, y0, y1, &mut lat_right, &label);
                        out.grid_polylines.push(std::mem::take(&mut pts));
                    } else {
                        pts.clear();
                    }
                }
                pts.push((px, py));
                prev_phi = curr_phi;
            } else {
                if pts.len() >= 2 {
                    find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lat_bottom, &label);
                    find_horizontal_crossing(&pts, top_y, x0, x1, &mut lat_top, &label);
                    find_vertical_crossing(&pts, left_x, y0, y1, &mut lat_left, &label);
                    find_vertical_crossing(&pts, right_x, y0, y1, &mut lat_right, &label);
                    out.grid_polylines.push(std::mem::take(&mut pts));
                } else {
                    pts.clear();
                }
                prev_phi = None;
            }
        }
        if pts.len() >= 2 {
            find_horizontal_crossing(&pts, bottom_y, x0, x1, &mut lat_bottom, &label);
            find_horizontal_crossing(&pts, top_y, x0, x1, &mut lat_top, &label);
            find_vertical_crossing(&pts, left_x, y0, y1, &mut lat_left, &label);
            find_vertical_crossing(&pts, right_x, y0, y1, &mut lat_right, &label);
            out.grid_polylines.push(pts);
        }
    }

    let bottom_is_lon = lon_bottom.len() + lat_left.len() >= lat_bottom.len() + lon_left.len();
    if bottom_is_lon {
        out.bottom_ticks = lon_bottom;
        out.left_ticks = lat_left;
    } else {
        out.bottom_ticks = lat_bottom;
        out.left_ticks = lon_left;
    }
    let top_is_lon = lon_top.len() + lat_right.len() >= lat_top.len() + lon_right.len();
    if top_is_lon {
        out.top_ticks = lon_top;
        out.right_ticks = lat_right;
        out.swapped_top_right = false;
    } else {
        out.top_ticks = lat_top;
        out.right_ticks = lon_right;
        out.swapped_top_right = true;
    }

    out.bottom_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    out.top_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    out.left_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    out.right_ticks
        .sort_by(|a, b| a.pixel_pos.total_cmp(&b.pixel_pos));
    let bottom_gap = if (bottom_is_lon && has_explicit_lon) || (!bottom_is_lon && has_explicit_lat)
    {
        (x1 - x0) * 1e-3
    } else {
        (x1 - x0) * 0.11
    };
    let top_gap = if (top_is_lon && has_explicit_lon) || (!top_is_lon && has_explicit_lat) {
        (x1 - x0) * 1e-3
    } else {
        (x1 - x0) * 0.11
    };
    let left_gap = if (!bottom_is_lon && has_explicit_lon) || (bottom_is_lon && has_explicit_lat) {
        (y1 - y0) * 1e-3
    } else {
        (y1 - y0) * 0.09
    };
    let right_gap = if (!top_is_lon && has_explicit_lon) || (top_is_lon && has_explicit_lat) {
        (y1 - y0) * 1e-3
    } else {
        (y1 - y0) * 0.09
    };
    dedup_ticks(&mut out.bottom_ticks, bottom_gap);
    dedup_ticks(&mut out.top_ticks, top_gap);
    dedup_ticks(&mut out.left_ticks, left_gap);
    dedup_ticks(&mut out.right_ticks, right_gap);

    out
}

fn find_horizontal_crossing(
    pts: &[(f64, f64)],
    target_y: f64,
    x0: f64,
    x1: f64,
    ticks: &mut Vec<WcsSpineTick>,
    label: &str,
) {
    for w in pts.windows(2) {
        let (ax, ay) = w[0];
        let (bx, by) = w[1];
        let da = ay - target_y;
        let db = by - target_y;
        if (da <= 0.0 && db >= 0.0) || (da >= 0.0 && db <= 0.0) {
            let denom = by - ay;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((target_y - ay) / denom).clamp(0.0, 1.0)
            };
            let cx = ax + t * (bx - ax);
            if cx >= x0 && cx <= x1 {
                ticks.push(WcsSpineTick {
                    pixel_pos: cx,
                    label: label.to_string(),
                });
                return;
            }
        }
    }
}

fn find_vertical_crossing(
    pts: &[(f64, f64)],
    target_x: f64,
    y0: f64,
    y1: f64,
    ticks: &mut Vec<WcsSpineTick>,
    label: &str,
) {
    for w in pts.windows(2) {
        let (ax, ay) = w[0];
        let (bx, by) = w[1];
        let da = ax - target_x;
        let db = bx - target_x;
        if (da <= 0.0 && db >= 0.0) || (da >= 0.0 && db <= 0.0) {
            let denom = bx - ax;
            let t = if denom.abs() < 1e-12 {
                0.5
            } else {
                ((target_x - ax) / denom).clamp(0.0, 1.0)
            };
            let cy = ay + t * (by - ay);
            if cy >= y0 && cy <= y1 {
                ticks.push(WcsSpineTick {
                    pixel_pos: cy,
                    label: label.to_string(),
                });
                return;
            }
        }
    }
}

fn dedup_ticks(ticks: &mut Vec<WcsSpineTick>, min_gap: f64) {
    let mut kept: Vec<WcsSpineTick> = Vec::with_capacity(ticks.len());
    for t in ticks.drain(..) {
        if let Some(last) = kept.last()
            && (t.pixel_pos - last.pixel_pos).abs() < min_gap
        {
            continue;
        }
        kept.push(t);
    }
    *ticks = kept;
}
