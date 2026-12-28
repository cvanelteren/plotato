use super::super::*;
use super::insets::{map_data_to_canvas_x, map_data_to_canvas_y};

pub(super) fn compute_geo_zoom_connectors(
    host_ax: &AxesSpec,
    host_box: Rect,
    host_rb: &ResolvedAxesBounds,
    inset_box: Rect,
    host_geo: (plotato_geo::GeoProjection, f64),
    limits: ((f64, f64), (f64, f64)),
) -> Vec<([f64; 2], [f64; 2])> {
    let (host_proj, host_clon) = host_geo;
    let (lonlim, latlim) = limits;
    let (lon0, lon1) = (lonlim.0.min(lonlim.1), lonlim.0.max(lonlim.1));
    let (lat0, lat1) = (
        latlim.0.min(latlim.1).clamp(-89.9, 89.9),
        latlim.0.max(latlim.1).clamp(-89.9, 89.9),
    );
    let to_canvas = |lon: f64, lat: f64| -> Option<[f64; 2]> {
        let [px, py] = plotato_geo::project_lonlat_shifted(lon, lat, host_proj, host_clon)?;
        let sx = map_data_to_canvas_x(
            px,
            host_rb.x_bounds,
            &ScaleKind::Linear,
            host_ax.config.invert_x,
            host_box,
        );
        let sy = map_data_to_canvas_y(
            py,
            host_rb.y_bounds,
            &ScaleKind::Linear,
            host_ax.config.invert_y,
            host_box,
        );
        if sx.is_finite() && sy.is_finite() {
            Some([sx, sy])
        } else {
            None
        }
    };

    // Geographic ROI corners: 0=TL (lon0,lat1), 1=TR (lon1,lat1), 2=BR (lon1,lat0), 3=BL (lon0,lat0)
    let corner_geo = [(lon0, lat1), (lon1, lat1), (lon1, lat0), (lon0, lat0)];
    let mut corner_pt = [None; 4];
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for (i, &(lo, la)) in corner_geo.iter().enumerate() {
        if let Some(p) = to_canvas(lo, la) {
            corner_pt[i] = Some(p);
            min_x = min_x.min(p[0]);
            max_x = max_x.max(p[0]);
            min_y = min_y.min(p[1]);
            max_y = max_y.max(p[1]);
        }
    }
    if !min_x.is_finite() || !max_x.is_finite() {
        return Vec::new();
    }
    let ind = Rect::new(
        min_x,
        min_y,
        (max_x - min_x).max(0.0),
        (max_y - min_y).max(0.0),
    );
    let roi_tl = corner_pt[0].unwrap_or([ind.x, ind.y]);
    let roi_tr = corner_pt[1].unwrap_or([ind.right(), ind.y]);
    let roi_br = corner_pt[2].unwrap_or([ind.right(), ind.bottom()]);
    let roi_bl = corner_pt[3].unwrap_or([ind.x, ind.bottom()]);
    let roi_pts = [roi_tl, roi_tr, roi_br, roi_bl];

    let ins_tl = [inset_box.x, inset_box.y];
    let ins_tr = [inset_box.right(), inset_box.y];
    let ins_br = [inset_box.right(), inset_box.bottom()];
    let ins_bl = [inset_box.x, inset_box.bottom()];

    // Choose 2 non-crossing corner pairs `(roi_corner_idx, inset_corner_pt)`
    let pairs: [(usize, [f64; 2]); 2] = if inset_box.x >= ind.right() {
        if inset_box.bottom() <= ind.y {
            [(0, ins_tl), (2, ins_br)]
        } else if inset_box.y >= ind.bottom() {
            [(1, ins_tr), (3, ins_bl)]
        } else {
            [(1, ins_tl), (2, ins_bl)]
        }
    } else if inset_box.right() <= ind.x {
        if inset_box.bottom() <= ind.y {
            [(1, ins_tr), (3, ins_bl)]
        } else if inset_box.y >= ind.bottom() {
            [(0, ins_tl), (2, ins_br)]
        } else {
            [(0, ins_tr), (3, ins_br)]
        }
    } else if inset_box.bottom() <= ind.y {
        [(0, ins_bl), (1, ins_br)]
    } else if inset_box.y >= ind.bottom() {
        [(3, ins_tl), (2, ins_tr)]
    } else {
        let dx = inset_box.center_x() - ind.center_x();
        let dy = inset_box.center_y() - ind.center_y();
        if (dx >= 0.0) == (dy <= 0.0) {
            [(0, ins_tl), (2, ins_br)]
        } else {
            [(1, ins_tr), (3, ins_bl)]
        }
    };

    let unproject_canvas = |pt: [f64; 2]| -> Option<(f64, f64)> {
        if host_box.width <= 1e-9 || host_box.height <= 1e-9 {
            return None;
        }
        let mut tx = (pt[0] - host_box.x) / host_box.width;
        let mut ty = 1.0 - (pt[1] - host_box.y) / host_box.height;
        if host_ax.config.invert_x {
            tx = 1.0 - tx;
        }
        if host_ax.config.invert_y {
            ty = 1.0 - ty;
        }
        let px = host_rb.x_bounds.0 + tx * (host_rb.x_bounds.1 - host_rb.x_bounds.0);
        let py = host_rb.y_bounds.0 + ty * (host_rb.y_bounds.1 - host_rb.y_bounds.0);
        plotato_geo::inverse_project_lonlat_shifted(px, py, host_proj, host_clon)
    };

    let mut out = Vec::new();
    for (roi_idx, ins_pt) in pairs {
        let start_pt = roi_pts[roi_idx];
        let (rlon, rlat) = corner_geo[roi_idx];
        // Use geodesic leader curve when the inset corner also lies cleanly inside the projection
        let mut used_geodesic = false;
        if let Some((ilon, ilat)) = unproject_canvas(ins_pt) {
            let arcs = plotato_geo::geodesic_arc(rlon, rlat, ilon, ilat, 18);
            if arcs.len() == 1 && arcs[0].len() >= 2 {
                let mut poly: Vec<[f64; 2]> = Vec::with_capacity(arcs[0].len());
                let mut ok = true;
                for (k, &(lo, la)) in arcs[0].iter().enumerate() {
                    if k == 0 {
                        poly.push(start_pt);
                    } else if k + 1 == arcs[0].len() {
                        poly.push(ins_pt);
                    } else if let Some(cp) = to_canvas(lo, la) {
                        poly.push(cp);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && poly.len() >= 2 {
                    // Reject wild over-the-pole great circles when chord deviation is excessive
                    let chord_dx = ins_pt[0] - start_pt[0];
                    let chord_dy = ins_pt[1] - start_pt[1];
                    let chord_len = chord_dx.hypot(chord_dy).max(1e-6);
                    let mut max_dev = 0.0_f64;
                    for pt in &poly {
                        let cross = ((pt[0] - start_pt[0]) * chord_dy
                            - (pt[1] - start_pt[1]) * chord_dx)
                            .abs();
                        max_dev = max_dev.max(cross / chord_len);
                    }
                    if max_dev <= 0.18 * chord_len {
                        for w in poly.windows(2) {
                            out.push((w[0], w[1]));
                        }
                        used_geodesic = true;
                    }
                }
            }
        }
        if !used_geodesic {
            out.push((start_pt, ins_pt));
        }
    }
    out
}
