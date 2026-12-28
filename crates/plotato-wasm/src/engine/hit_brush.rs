use super::geometry::{
    FastSvgMapper, collect_all_axes, compute_taylor_readout, data_to_svg, find_layout_axes,
    for_each_series_point, geo_bounds_from_rect, projection_label, series_orig_len, svg_to_data,
};
use super::{
    BrushSelection, CameraState3D, DEFAULT_HIT_RADIUS_PT, DataBounds, GeoBounds, GeoCoord,
    HitTestResult, PlotatoEngine, PolarReadout, SelectedPoint,
};
use crate::WasmError;
use crate::hit_test::{
    MarkHit, data_to_screen as hit_data_to_screen, hit_test as hit_test_marks,
    screen_to_data as hit_screen_to_data,
};
use plotato_core::AxesProjection;
use plotato_geo::{inverse_project_lonlat_shifted, project_lonlat_shifted};
use std::collections::BTreeSet;

impl PlotatoEngine {
    /// Map SVG screen coordinates `(px, py)` on `axes_id` back into data space `(x, y)`.
    pub fn screen_to_data(&self, axes_id: usize, px: f64, py: f64) -> Option<(f64, f64)> {
        hit_screen_to_data(&self.spec, &self.layout, axes_id, px, py)
    }

    /// Map data coordinates `(x, y)` on `axes_id` into SVG screen coordinates `(px, py)`.
    pub fn data_to_screen(&self, axes_id: usize, x: f64, y: f64) -> Option<(f64, f64)> {
        hit_data_to_screen(&self.spec, &self.layout, axes_id, x, y)
    }

    /// Perform nearest-mark geometric hit-testing at SVG coordinates `(px, py)` within `radius_px`.
    pub fn hit_test_mark(&self, px: f64, py: f64, radius_px: Option<f64>) -> Option<MarkHit> {
        let radius = radius_px
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_HIT_RADIUS_PT);
        hit_test_marks(&self.spec, &self.layout, px, py, radius)
    }

    /// Hit-test a point `(x_pt, y_pt)` in figure SVG coordinates against all axes and series.
    pub fn hit_test(
        &self,
        x_pt: f64,
        y_pt: f64,
        max_dist_pt: Option<f64>,
    ) -> Option<HitTestResult> {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return None;
        }
        let (ax, al) = self.find_axes_at(x_pt, y_pt)?;
        let radius = max_dist_pt
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_HIT_RADIUS_PT);

        match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let pb = al.plot_box;
                let nx = if pb.width > 0.0 {
                    (x_pt - pb.x) / pb.width
                } else {
                    0.5
                };
                let ny = if pb.height > 0.0 {
                    1.0 - (y_pt - pb.y) / pb.height
                } else {
                    0.5
                };
                return Some(HitTestResult {
                    axes_id: ax.id,
                    projection: projection_label(&ax.projection).to_string(),
                    svg_x: x_pt,
                    svg_y: y_pt,
                    data_x: nx,
                    data_y: ny,
                    snapped: false,
                    series_idx: None,
                    point_idx: None,
                    label: None,
                    distance_pt: None,
                    geo: None,
                    taylor: None,
                    polar: None,
                    camera_3d: Some(CameraState3D::from(cam)),
                });
            }
            _ => {}
        }

        type HitCandidate = (f64, usize, usize, f64, f64, Option<GeoCoord>);
        let (cursor_x, cursor_y) = svg_to_data(ax, al, x_pt, y_pt);
        let mapper = FastSvgMapper::new(ax, al);
        let is_geo = matches!(ax.projection, AxesProjection::Geo { .. });
        let mut best_r = radius;
        let mut best_d2 = radius * radius;
        let mut strict = false;
        let mut best: Option<HitCandidate> = None;

        if !is_geo
            && let Some((ox, kx, oy, ky)) = mapper.linear_coeffs()
            && kx != 0.0
            && ky != 0.0
        {
            let data_win = |off: f64, slope: f64, c: f64, r: f64| {
                let pad = r * 1e-12 + 1e-12;
                let a = (c - r - pad - off) / slope;
                let b = (c + r + pad - off) / slope;
                if a <= b { (a, b) } else { (b, a) }
            };
            let (mut x_lo, mut x_hi) = data_win(ox, kx, x_pt, best_r);
            let (mut y_lo, mut y_hi) = data_win(oy, ky, y_pt, best_r);
            for (series_idx, series) in ax.series.iter().enumerate() {
                for_each_series_point(series, |pt_idx, raw_x, raw_y| {
                    if !(raw_x >= x_lo && raw_x <= x_hi) || !(raw_y >= y_lo && raw_y <= y_hi) {
                        return;
                    }
                    let sx = ox + raw_x * kx;
                    let sy = oy + raw_y * ky;
                    let dx = sx - x_pt;
                    let dy = sy - y_pt;
                    let d2 = dx * dx + dy * dy;
                    if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                        best_d2 = d2;
                        best_r = d2.sqrt();
                        strict = true;
                        (x_lo, x_hi) = data_win(ox, kx, x_pt, best_r);
                        (y_lo, y_hi) = data_win(oy, ky, y_pt, best_r);
                        best = Some((d2, series_idx, pt_idx, raw_x, raw_y, None));
                    }
                });
            }
        } else {
            for (series_idx, series) in ax.series.iter().enumerate() {
                for_each_series_point(series, |pt_idx, raw_x, raw_y| {
                    let (data_x, data_y, geo_pt) = match &ax.projection {
                        AxesProjection::Geo {
                            projection,
                            center_lon,
                            ..
                        } => {
                            let Some([px, py]) =
                                project_lonlat_shifted(raw_x, raw_y, *projection, *center_lon)
                            else {
                                return;
                            };
                            (
                                px,
                                py,
                                Some(GeoCoord {
                                    lon: raw_x,
                                    lat: raw_y,
                                }),
                            )
                        }
                        _ => (raw_x, raw_y, None),
                    };
                    let Some((sx, sy)) = mapper.map_xy(data_x, data_y) else {
                        return;
                    };
                    let dx = sx - x_pt;
                    let dy = sy - y_pt;
                    let d2 = dx * dx + dy * dy;
                    if d2.is_finite() && (if strict { d2 < best_d2 } else { d2 <= best_d2 }) {
                        best_d2 = d2;
                        strict = true;
                        best = Some((d2, series_idx, pt_idx, data_x, data_y, geo_pt));
                    }
                });
            }
        }

        let (snapped, series_idx, point_idx, label, distance_pt, out_x, out_y, snapped_geo) =
            if let Some((d2, s_idx, p_idx, px, py, g)) = best {
                let lbl = ax.series[s_idx].label().map(str::to_string);
                (
                    true,
                    Some(s_idx),
                    Some(p_idx),
                    lbl,
                    Some(d2.sqrt()),
                    px,
                    py,
                    g,
                )
            } else {
                (false, None, None, None, None, cursor_x, cursor_y, None)
            };

        let geo = match &ax.projection {
            AxesProjection::Geo {
                projection,
                center_lon,
                ..
            } => snapped_geo.or_else(|| {
                inverse_project_lonlat_shifted(cursor_x, cursor_y, *projection, *center_lon)
                    .map(|(lon, lat)| GeoCoord { lon, lat })
            }),
            _ => None,
        };

        let taylor = match &ax.projection {
            AxesProjection::Taylor { ref_std, .. } => {
                compute_taylor_readout(out_x, out_y, *ref_std)
            }
            _ => None,
        };

        let polar = match &ax.projection {
            AxesProjection::Polar => Some(PolarReadout {
                theta_rad: out_x,
                theta_deg: out_x.to_degrees(),
                r: out_y,
            }),
            _ => None,
        };

        Some(HitTestResult {
            axes_id: ax.id,
            projection: projection_label(&ax.projection).to_string(),
            svg_x: x_pt,
            svg_y: y_pt,
            data_x: out_x,
            data_y: out_y,
            snapped,
            series_idx,
            point_idx,
            label,
            distance_pt,
            geo,
            taylor,
            polar,
            camera_3d: None,
        })
    }

    /// Perform rectangular brush selection in SVG point coordinates `[x0, x1] x [y0, y1]`.
    pub fn select_box(&mut self, x0_pt: f64, y0_pt: f64, x1_pt: f64, y1_pt: f64) -> BrushSelection {
        if !x0_pt.is_finite() || !y0_pt.is_finite() || !x1_pt.is_finite() || !y1_pt.is_finite() {
            return self.clear_selection();
        }
        let xmin_svg = x0_pt.min(x1_pt);
        let xmax_svg = x0_pt.max(x1_pt);
        let ymin_svg = y0_pt.min(y1_pt);
        let ymax_svg = y0_pt.max(y1_pt);
        let cx = 0.5 * (xmin_svg + xmax_svg);
        let cy = 0.5 * (ymin_svg + ymax_svg);

        let target = self
            .find_axes_at(cx, cy)
            .or_else(|| self.find_axes_at(xmin_svg, ymin_svg))
            .or_else(|| self.find_axes_at(xmax_svg, ymax_svg));

        let Some((ax, al)) = target else {
            return self.clear_selection();
        };

        let ax_id = ax.id;
        let p_bl = svg_to_data(ax, al, xmin_svg, ymax_svg);
        let p_tr = svg_to_data(ax, al, xmax_svg, ymin_svg);
        let data_bounds =
            if p_bl.0.is_finite() && p_bl.1.is_finite() && p_tr.0.is_finite() && p_tr.1.is_finite()
            {
                Some(DataBounds {
                    xmin: p_bl.0.min(p_tr.0),
                    xmax: p_bl.0.max(p_tr.0),
                    ymin: p_bl.1.min(p_tr.1),
                    ymax: p_bl.1.max(p_tr.1),
                })
            } else {
                None
            };

        let mut points = Vec::new();
        let mut idx_vec = Vec::new();
        let mut matched_orig_lens = BTreeSet::new();
        let mut lon_min = f64::INFINITY;
        let mut lon_max = f64::NEG_INFINITY;
        let mut lat_min = f64::INFINITY;
        let mut lat_max = f64::NEG_INFINITY;

        let mapper = FastSvgMapper::new(ax, al);
        let is_geo = matches!(ax.projection, AxesProjection::Geo { .. });
        let fast_linear = mapper.linear_coeffs().is_some() && !is_geo;

        for (series_idx, series) in ax.series.iter().enumerate() {
            let orig_len = series_orig_len(series);
            let label = series.label();
            let mut series_matched = false;
            for_each_series_point(series, |pt_idx, raw_x, raw_y| {
                let (dx, dy, geo_pt, sx, sy) = if fast_linear {
                    let Some(sx) = mapper.map_x_linear(raw_x) else {
                        return;
                    };
                    if sx < xmin_svg || sx > xmax_svg {
                        return;
                    }
                    let Some(sy) = mapper.map_y_linear(raw_y) else {
                        return;
                    };
                    (raw_x, raw_y, None, sx, sy)
                } else {
                    let (dx, dy, geo_pt) = match &ax.projection {
                        AxesProjection::Geo {
                            projection,
                            center_lon,
                            ..
                        } => {
                            let Some([px, py]) =
                                project_lonlat_shifted(raw_x, raw_y, *projection, *center_lon)
                            else {
                                return;
                            };
                            (
                                px,
                                py,
                                Some(GeoCoord {
                                    lon: raw_x,
                                    lat: raw_y,
                                }),
                            )
                        }
                        _ => (raw_x, raw_y, None),
                    };
                    let Some((sx, sy)) = mapper.map_xy(dx, dy) else {
                        return;
                    };
                    (dx, dy, geo_pt, sx, sy)
                };
                if sx >= xmin_svg && sx <= xmax_svg && sy >= ymin_svg && sy <= ymax_svg {
                    series_matched = true;
                    idx_vec.push(pt_idx);
                    if let Some(g) = geo_pt {
                        lon_min = lon_min.min(g.lon);
                        lon_max = lon_max.max(g.lon);
                        lat_min = lat_min.min(g.lat);
                        lat_max = lat_max.max(g.lat);
                    }
                    points.push(SelectedPoint {
                        axes_id: ax_id,
                        series_idx,
                        point_idx: pt_idx,
                        label: label.map(str::to_string),
                        x: dx,
                        y: dy,
                        geo: geo_pt,
                    });
                }
            });
            if series_matched && orig_len > 0 {
                matched_orig_lens.insert(orig_len);
            }
        }
        idx_vec.sort_unstable();
        idx_vec.dedup();

        let geo_bounds = if lon_min.is_finite() && lat_min.is_finite() {
            Some(GeoBounds {
                lon_min,
                lon_max,
                lat_min,
                lat_max,
            })
        } else if let AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } = &ax.projection
        {
            geo_bounds_from_rect(*projection, *center_lon, p_bl, p_tr)
        } else {
            None
        };

        let mut linked_axes = Vec::new();
        if !idx_vec.is_empty() {
            linked_axes.push(ax_id);
            if self.linked_brush {
                let mut all_axes = Vec::new();
                collect_all_axes(&self.spec, &mut all_axes);
                for other in all_axes {
                    if other.id == ax_id {
                        continue;
                    }
                    let has_matching = other.series.iter().any(|s| {
                        let n = series_orig_len(s);
                        n > 0 && matched_orig_lens.contains(&n)
                    });
                    if has_matching {
                        linked_axes.push(other.id);
                    }
                }
            }
        }

        let sel = BrushSelection {
            axes_id: Some(ax_id),
            mode: "box".to_string(),
            indices: idx_vec,
            points,
            data_bounds,
            geo_bounds,
            linked_axes,
        };
        self.selection = if sel.indices.is_empty() {
            None
        } else {
            Some(sel.clone())
        };
        sel
    }

    /// Perform rectangular brush selection directly in data coordinates on `axes_id`.
    pub fn select_box_data(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin: f64,
        ymax: f64,
    ) -> Result<BrushSelection, WasmError> {
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let lo_x = xmin.min(xmax);
        let hi_x = xmin.max(xmax);
        let lo_y = ymin.min(ymax);
        let hi_y = ymin.max(ymax);
        let (sx0, sy0) = data_to_svg(ax, al, lo_x, lo_y)
            .ok_or_else(|| WasmError::InvalidViewport("non-finite brush lower corner".into()))?;
        let (sx1, sy1) = data_to_svg(ax, al, hi_x, hi_y)
            .ok_or_else(|| WasmError::InvalidViewport("non-finite brush upper corner".into()))?;
        Ok(self.select_box(sx0, sy0, sx1, sy1))
    }

    /// Clear the active brush selection.
    pub fn clear_selection(&mut self) -> BrushSelection {
        let prev = self.selection.take().and_then(|s| s.axes_id);
        BrushSelection {
            axes_id: prev,
            mode: "clear".to_string(),
            indices: Vec::new(),
            points: Vec::new(),
            data_bounds: None,
            geo_bounds: None,
            linked_axes: Vec::new(),
        }
    }
}
