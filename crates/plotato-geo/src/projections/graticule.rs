use super::*;

/// Generates projected meridian and parallel graticule polylines sampled at <= 3 degrees.
pub fn graticule_lines(
    proj: GeoProjection,
    lon_step_deg: f64,
    lat_step_deg: f64,
) -> Vec<Vec<[f64; 2]>> {
    graticule_lines_shifted(proj, 0.0, lon_step_deg, lat_step_deg, None, None, None)
}

/// Generates projected meridian and parallel graticule polylines with optional `center_lon`
/// shifting and regional `lonlim`/`latlim`/`boundinglat` clipping.
#[allow(clippy::too_many_arguments)]
pub fn graticule_lines_shifted(
    proj: GeoProjection,
    center_lon: f64,
    lon_step_deg: f64,
    lat_step_deg: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let mut lines = Vec::new();
    let (def_lat_min, def_lat_max) = default_lat_range(proj);
    let (mut lat_min, mut lat_max) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (
            a.min(b).clamp(def_lat_min, def_lat_max),
            a.max(b).clamp(def_lat_min, def_lat_max),
        ),
        _ => (def_lat_min, def_lat_max),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat_min = lat_min.max(blat.clamp(def_lat_min, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat_max = lat_max.min(blat.clamp(-89.9, def_lat_max));
            }
            _ => {}
        }
    }
    if lat_min >= lat_max {
        return lines;
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let (lon_min, lon_max) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };

    if lon_step_deg.is_finite() && lon_step_deg > 0.0 {
        let k_min = (lon_min / lon_step_deg).ceil() as i32;
        let k_max = (lon_max / lon_step_deg).floor() as i32;
        let n_samples = ((lat_max - lat_min) / 3.0).ceil().max(1.0) as usize;
        let mut pts = Vec::with_capacity(n_samples + 1);
        for k in k_min..=k_max {
            let lon = ((k as f64) * lon_step_deg).clamp(lon_min, lon_max);
            pts.clear();
            for i in 0..=n_samples {
                let lat = lat_min + (lat_max - lat_min) * (i as f64) / (n_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat_shifted(&pts, proj, center_lon));
        }
    }

    if lat_step_deg.is_finite() && lat_step_deg > 0.0 {
        let k_min = (lat_min / lat_step_deg).ceil() as i32;
        let k_max = (lat_max / lat_step_deg).floor() as i32;
        let lon_span = (lon_max - lon_min).max(1e-6);
        let lon_samples = (lon_span / 3.0).ceil().clamp(2.0, 120.0) as usize;
        let mut pts = Vec::with_capacity(lon_samples + 1);
        for k in k_min..=k_max {
            let lat = (k as f64) * lat_step_deg;
            if lat.abs() >= 90.0 - 1e-9 {
                continue;
            }
            if lat < lat_min - 1e-9 || lat > lat_max + 1e-9 {
                continue;
            }
            if matches!(proj, GeoProjection::Mercator) && lat.abs() >= 85.0 - 1e-9 {
                continue;
            }
            pts.clear();
            for i in 0..=lon_samples {
                let lon = lon_min + lon_span * (i as f64) / (lon_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat_shifted(&pts, proj, center_lon));
        }
    }

    lines
}

/// A meridian or parallel tick label positioned along a map boundary edge.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoTickLabel {
    pub x: f64,
    pub y: f64,
    pub label: String,
    /// `true` for longitude (meridian) labels, `false` for latitude (parallel) labels.
    pub is_lon: bool,
    /// Boundary side: `0 = bottom`, `1 = top`, `2 = left`, `3 = right`.
    pub side: u8,
}

/// Formats a geographic meridian or parallel coordinate as degrees (e.g. `"60°W"`, `"0°"`,
/// `"30°E"`, `"30°N"`, `"60°S"`) or degrees-minutes-seconds (`"45°30'N"`) when `dms == true`.
pub fn format_geo_tick_label(value_deg: f64, is_lon: bool, dms: bool) -> String {
    let val = if is_lon {
        normalize_lon_keep_180(value_deg)
    } else {
        value_deg.clamp(-90.0, 90.0)
    };
    let abs_val = val.abs();
    let hemi = if is_lon {
        if val < -1e-9 {
            "W"
        } else if val > 1e-9 {
            "E"
        } else {
            ""
        }
    } else if val < -1e-9 {
        "S"
    } else if val > 1e-9 {
        "N"
    } else {
        ""
    };

    if dms {
        let total_arcsec = (abs_val * 3600.0).round() as i64;
        let deg = total_arcsec / 3600;
        let rem = total_arcsec % 3600;
        let min = rem / 60;
        let sec = rem % 60;
        let suffix = if deg == 0 && min == 0 && sec == 0 {
            ""
        } else if is_lon && deg == 180 && min == 0 && sec == 0 {
            ""
        } else {
            hemi
        };
        if sec > 0 {
            format!("{deg}°{min}'{sec}\"{suffix}")
        } else if min > 0 {
            format!("{deg}°{min}'{suffix}")
        } else {
            format!("{deg}°{suffix}")
        }
    } else if (abs_val - abs_val.round()).abs() < 1e-6 {
        let deg = abs_val.round() as i64;
        if deg == 0 || (is_lon && deg == 180) {
            format!("{deg}°")
        } else {
            format!("{deg}°{hemi}")
        }
    } else {
        let s = format!("{abs_val:.2}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        format!("{trimmed}°{hemi}")
    }
}

/// Computes meridian (bottom/top edges) and parallel (left/right edges) boundary tick labels
/// for any of the 51 native projections, supporting `center_lon`, regional `lonlim`/`latlim`,
/// polar `boundinglat`, and degree or DMS formatting.
#[allow(clippy::too_many_arguments)]
pub fn geo_tick_labels(
    proj: GeoProjection,
    center_lon: f64,
    lon_step: f64,
    lat_step: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    dms: bool,
) -> Vec<GeoTickLabel> {
    let mut ticks = Vec::new();
    let eff_clon = proj.effective_center_lon(center_lon);
    let (def_lat_min, def_lat_max) = default_lat_range(proj);
    let (mut lat_min, mut lat_max) = match latlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => {
            (a.min(b).clamp(-90.0, 90.0), a.max(b).clamp(-90.0, 90.0))
        }
        _ => (def_lat_min, def_lat_max),
    };
    if let Some(blat) = boundinglat
        && blat.is_finite()
    {
        match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => {
                lat_min = lat_min.max(blat.clamp(def_lat_min, 89.9));
            }
            GeoProjection::SouthPolarStereo { .. }
            | GeoProjection::SouthPolarAeqd { .. }
            | GeoProjection::SouthPolarLaea { .. }
            | GeoProjection::SouthPolarGnomonic { .. } => {
                lat_max = lat_max.min(blat.clamp(-89.9, def_lat_max));
            }
            _ => {}
        }
    }

    // Polar projections without regional lonlim/latlim: place meridian labels around the outer rim.
    if proj.is_polar() && lonlim.is_none() && latlim.is_none() {
        let rim_lat = match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => lat_min,
            _ => lat_max,
        };
        if lon_step.is_finite() && lon_step > 0.0 {
            let k_min = (-180.0 / lon_step).ceil() as i32;
            let k_max = (180.0 / lon_step).floor() as i32;
            for k in k_min..=k_max {
                let lon = (k as f64) * lon_step;
                if (lon + 180.0).abs() < 1e-6 {
                    // Avoid duplicate -180 and +180 on the closed polar circle.
                    continue;
                }
                if let Some([x, y]) = project_lonlat_shifted(lon, rim_lat, proj, center_lon) {
                    let side = if y.abs() >= x.abs() {
                        if y >= 0.0 { 1 } else { 0 }
                    } else if x >= 0.0 {
                        3
                    } else {
                        2
                    };
                    ticks.push(GeoTickLabel {
                        x,
                        y,
                        label: format_geo_tick_label(lon, true, dms),
                        is_lon: true,
                        side,
                    });
                }
            }
        }
        return ticks;
    }

    let (lon_min, lon_max) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };
    let (xmin, xmax, ymin, ymax) =
        projection_extent_bounds(proj, center_lon, lonlim, latlim, boundinglat);
    let eps_x = 1e-6 * (xmax - xmin).max(1.0);
    let eps_y = 1e-6 * (ymax - ymin).max(1.0);
    let in_bounds = |p: [f64; 2]| {
        p[0] >= xmin - eps_x && p[0] <= xmax + eps_x && p[1] >= ymin - eps_y && p[1] <= ymax + eps_y
    };

    let collapses_poles = matches!(
        proj,
        GeoProjection::Mollweide
            | GeoProjection::Hammer
            | GeoProjection::Aitoff
            | GeoProjection::Sinusoidal
            | GeoProjection::InterruptedGoodeHomolosine { .. }
            | GeoProjection::Polyconic { .. }
            | GeoProjection::Bonne { .. }
    );
    let limb_culled = matches!(
        proj,
        GeoProjection::Orthographic { .. }
            | GeoProjection::Geostationary { .. }
            | GeoProjection::NearsidePerspective { .. }
            | GeoProjection::Gnomonic { .. }
            | GeoProjection::Stereographic { .. }
            | GeoProjection::TransverseMercator { .. }
            | GeoProjection::ObliqueMercator { .. }
            | GeoProjection::UTM { .. }
    );

    // Meridian ticks (bottom = 0, top = 1)
    if lon_step.is_finite() && lon_step > 0.0 {
        let k_min = (lon_min / lon_step).ceil() as i32;
        let k_max = (lon_max / lon_step).floor() as i32;
        for k in k_min..=k_max {
            let lon = (k as f64) * lon_step;
            let label = format_geo_tick_label(lon, true, dms);
            if collapses_poles && lonlim.is_none() && latlim.is_none() {
                // Poles collapse to a single point; place meridian ticks cleanly along equator.
                if let Some(p) = project_lonlat_shifted(lon, 0.0, proj, center_lon)
                    && in_bounds(p)
                {
                    ticks.push(GeoTickLabel {
                        x: p[0],
                        y: p[1],
                        label,
                        is_lon: true,
                        side: 0,
                    });
                }
                continue;
            }

            let bottom_pt = project_lonlat_shifted(lon, lat_min, proj, center_lon).or_else(|| {
                if limb_culled {
                    // Scan northward from lat_min to find first visible point on meridian
                    (0..=90)
                        .map(|i| lat_min + (lat_max - lat_min) * (i as f64) / 90.0)
                        .find_map(|lat| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = bottom_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label: label.clone(),
                    is_lon: true,
                    side: 0,
                });
            }

            let top_pt = project_lonlat_shifted(lon, lat_max, proj, center_lon).or_else(|| {
                if limb_culled {
                    (0..=90)
                        .map(|i| lat_max - (lat_max - lat_min) * (i as f64) / 90.0)
                        .find_map(|lat| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = top_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label,
                    is_lon: true,
                    side: 1,
                });
            }
        }
    }

    // Parallel ticks (left = 2, right = 3)
    if lat_step.is_finite() && lat_step > 0.0 {
        let k_min = (lat_min / lat_step).ceil() as i32;
        let k_max = (lat_max / lat_step).floor() as i32;
        for k in k_min..=k_max {
            let lat = (k as f64) * lat_step;
            if lat.abs() >= 90.0 - 1e-6 {
                continue;
            }
            if matches!(proj, GeoProjection::Mercator) && lat.abs() > 85.0 + 1e-6 {
                continue;
            }
            let label = format_geo_tick_label(lat, false, dms);

            let left_pt = project_lonlat_shifted(lon_min, lat, proj, center_lon).or_else(|| {
                if limb_culled {
                    (0..=180)
                        .map(|i| lon_min + (lon_max - lon_min) * (i as f64) / 180.0)
                        .find_map(|lon| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = left_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label: label.clone(),
                    is_lon: false,
                    side: 2,
                });
            }

            let right_pt = project_lonlat_shifted(lon_max, lat, proj, center_lon).or_else(|| {
                if limb_culled {
                    (0..=180)
                        .map(|i| lon_max - (lon_max - lon_min) * (i as f64) / 180.0)
                        .find_map(|lon| project_lonlat_shifted(lon, lat, proj, center_lon))
                } else {
                    None
                }
            });
            if let Some(p) = right_pt
                && in_bounds(p)
            {
                ticks.push(GeoTickLabel {
                    x: p[0],
                    y: p[1],
                    label,
                    is_lon: false,
                    side: 3,
                });
            }
        }
    }

    ticks
}
