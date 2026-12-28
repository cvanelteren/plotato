use super::*;

/// Boundary edge side where a meridian or parallel intersects the map frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum GeoLabelSide {
    Bottom = 0,
    Top = 1,
    Left = 2,
    Right = 3,
}

/// Per-side visibility flags controlling which curved/rectangular map frame edges receive
/// meridian or parallel labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct GeoLabelSides {
    pub bottom: bool,
    pub top: bool,
    pub left: bool,
    pub right: bool,
}

impl GeoLabelSides {
    pub const NONE: Self = Self {
        bottom: false,
        top: false,
        left: false,
        right: false,
    };
    pub const BOTTOM: Self = Self {
        bottom: true,
        top: false,
        left: false,
        right: false,
    };
    pub const TOP: Self = Self {
        bottom: false,
        top: true,
        left: false,
        right: false,
    };
    pub const LEFT: Self = Self {
        bottom: false,
        top: false,
        left: true,
        right: false,
    };
    pub const RIGHT: Self = Self {
        bottom: false,
        top: false,
        left: false,
        right: true,
    };
    pub const BOTTOM_TOP: Self = Self {
        bottom: true,
        top: true,
        left: false,
        right: false,
    };
    pub const LEFT_RIGHT: Self = Self {
        bottom: false,
        top: false,
        left: true,
        right: true,
    };
    pub const ALL: Self = Self {
        bottom: true,
        top: true,
        left: true,
        right: true,
    };

    #[inline]
    pub const fn is_empty(self) -> bool {
        !self.bottom && !self.top && !self.left && !self.right
    }

    #[inline]
    pub const fn contains_side(self, side: u8) -> bool {
        match side {
            0 => self.bottom,
            1 => self.top,
            2 => self.left,
            3 => self.right,
            _ => false,
        }
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self {
            bottom: self.bottom || other.bottom,
            top: self.top || other.top,
            left: self.left || other.left,
            right: self.right || other.right,
        }
    }

    /// Parses UltraPlot-style side flags (`"b"`, `"t"`, `"l"`, `"r"`, `"bt"`, `"lr"`, `"lrtb"`,
    /// `"both"`, `"all"`, `"bottom"`, `"top"`, `"left"`, `"right"`, `"none"`, `"off"`, etc.).
    ///
    /// When `is_lon_default` is `true`, `"both"` resolves to bottom+top and `"true"`/`"on"` to bottom.
    /// When `false`, `"both"` resolves to left+right and `"true"`/`"on"` to left.
    pub fn from_side_str(raw: &str, is_lon_default: bool) -> Option<Self> {
        let tok = raw.trim().to_ascii_lowercase();
        match tok.as_str() {
            "" | "none" | "false" | "off" | "neither" => Some(Self::NONE),
            "true" | "on" => Some(if is_lon_default {
                Self::BOTTOM
            } else {
                Self::LEFT
            }),
            "both" => Some(if is_lon_default {
                Self::BOTTOM_TOP
            } else {
                Self::LEFT_RIGHT
            }),
            "all" => Some(Self::ALL),
            "bottom" => Some(Self::BOTTOM),
            "top" => Some(Self::TOP),
            "left" => Some(Self::LEFT),
            "right" => Some(Self::RIGHT),
            "bottomtop" | "topbottom" | "bottom_top" | "top_bottom" => Some(Self::BOTTOM_TOP),
            "leftright" | "rightleft" | "left_right" | "right_left" => Some(Self::LEFT_RIGHT),
            _ => {
                let mut sides = Self::NONE;
                let mut recognized = false;
                for ch in tok.chars() {
                    match ch {
                        'b' => {
                            sides.bottom = true;
                            recognized = true;
                        }
                        't' => {
                            sides.top = true;
                            recognized = true;
                        }
                        'l' => {
                            sides.left = true;
                            recognized = true;
                        }
                        'r' => {
                            sides.right = true;
                            recognized = true;
                        }
                        ' ' | ',' | '_' | '-' | '+' | '|' => {}
                        _ => return None,
                    }
                }
                recognized.then_some(sides)
            }
        }
    }
}

/// Resolves the effective active boundary sides for meridian (longitude) labels.
pub fn resolve_effective_lon_sides(
    proj: GeoProjection,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    round_boundary: bool,
    show_labels: bool,
    show_lon_labels: Option<bool>,
    lon_label_sides: Option<GeoLabelSides>,
) -> GeoLabelSides {
    if let Some(sides) = lon_label_sides {
        if show_lon_labels == Some(false) {
            return GeoLabelSides::NONE;
        }
        return sides;
    }
    if show_lon_labels.unwrap_or(show_labels) {
        if proj.is_polar() && lonlim.is_none() && latlim.is_none() && round_boundary {
            GeoLabelSides::ALL
        } else {
            GeoLabelSides::BOTTOM
        }
    } else {
        GeoLabelSides::NONE
    }
}

/// Resolves the effective active boundary sides for parallel (latitude) labels.
pub fn resolve_effective_lat_sides(
    show_labels: bool,
    show_lat_labels: Option<bool>,
    lat_label_sides: Option<GeoLabelSides>,
) -> GeoLabelSides {
    if let Some(sides) = lat_label_sides {
        if show_lat_labels == Some(false) {
            return GeoLabelSides::NONE;
        }
        return sides;
    }
    if show_lat_labels.unwrap_or(show_labels) {
        GeoLabelSides::LEFT
    } else {
        GeoLabelSides::NONE
    }
}

/// Resolves the adaptive graticule step (degrees) from an optional explicit step, optional
/// regional span, and projection default (`20 deg` for Orthographic, `30 deg` otherwise).
pub fn resolve_geo_graticule_step(
    explicit: Option<f64>,
    span_deg: Option<f64>,
    proj: GeoProjection,
) -> f64 {
    if let Some(s) = explicit
        && s.is_finite()
        && s > 0.0
    {
        return s;
    }
    if let Some(span) = span_deg
        && span.is_finite()
        && span > 0.0
    {
        if span <= 6.0 {
            return 1.0;
        }
        if span <= 14.0 {
            return 2.0;
        }
        if span <= 30.0 {
            return 5.0;
        }
        if span <= 60.0 {
            return 10.0;
        }
        if span <= 100.0 {
            return 15.0;
        }
        if span <= 160.0 {
            return 20.0;
        }
    }
    if matches!(proj, GeoProjection::Orthographic { .. }) {
        20.0
    } else {
        30.0
    }
}

pub(super) fn effective_geo_ranges(
    proj: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> ((f64, f64), (f64, f64)) {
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
    let eff_clon = proj.effective_center_lon(center_lon);
    let (lon_min, lon_max) = match lonlim {
        Some((a, b)) if a.is_finite() && b.is_finite() => (a.min(b), a.max(b)),
        _ => (eff_clon - 180.0, eff_clon + 180.0),
    };
    ((lon_min, lon_max), (lat_min, lat_max))
}

pub(super) fn resolve_grid_values(
    explicit: Option<&[f64]>,
    step: f64,
    min_v: f64,
    max_v: f64,
) -> Vec<f64> {
    if let Some(vals) = explicit {
        let mut out: Vec<f64> = vals
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= min_v - 1e-6 && *v <= max_v + 1e-6)
            .collect();
        out.sort_by(|a, b| a.total_cmp(b));
        out.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
        return out;
    }
    let mut out = Vec::new();
    if step.is_finite() && step > 0.0 && min_v <= max_v {
        let k_min = (min_v / step).ceil() as i32;
        let k_max = (max_v / step).floor() as i32;
        for k in k_min..=k_max {
            let v = ((k as f64) * step).clamp(min_v, max_v);
            out.push(v);
        }
    }
    out
}

fn minor_grid_values(
    explicit_major: Option<&[f64]>,
    major_step: f64,
    min_v: f64,
    max_v: f64,
) -> Vec<f64> {
    if let Some(vals) = explicit_major {
        let major = resolve_grid_values(Some(vals), major_step, min_v, max_v);
        if major.len() < 2 {
            return Vec::new();
        }
        return major.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    }
    resolve_grid_values(None, major_step * 0.5, min_v, max_v)
}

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
pub fn graticule_lines_shifted(
    proj: GeoProjection,
    center_lon: f64,
    lon_step_deg: f64,
    lat_step_deg: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    graticule_lines_with_explicit(
        proj,
        center_lon,
        lon_step_deg,
        lat_step_deg,
        None,
        None,
        lonlim,
        latlim,
        boundinglat,
    )
}

/// Generates projected meridian and parallel graticule polylines supporting either explicit
/// coordinate lists (`lon_lines`, `lat_lines`) or uniform steps (`lon_step_deg`, `lat_step_deg`).
#[allow(clippy::too_many_arguments)]
pub fn graticule_lines_with_explicit(
    proj: GeoProjection,
    center_lon: f64,
    lon_step_deg: f64,
    lat_step_deg: f64,
    lon_lines: Option<&[f64]>,
    lat_lines: Option<&[f64]>,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let ((lon_min, lon_max), (lat_min, lat_max)) =
        effective_geo_ranges(proj, center_lon, lonlim, latlim, boundinglat);
    if lat_min >= lat_max {
        return Vec::new();
    }
    let lons = resolve_grid_values(lon_lines, lon_step_deg, lon_min, lon_max);
    let lats = resolve_grid_values(lat_lines, lat_step_deg, lat_min, lat_max);
    build_graticule_polylines(
        proj,
        center_lon,
        &lons,
        &lats,
        (lon_min, lon_max),
        (lat_min, lat_max),
    )
}

/// Generates projected minor graticule polylines positioned strictly between major meridians
/// and parallels (avoiding double-stroking major lines).
#[allow(clippy::too_many_arguments)]
pub fn minor_graticule_lines_with_explicit(
    proj: GeoProjection,
    center_lon: f64,
    lon_step_deg: f64,
    lat_step_deg: f64,
    lon_lines: Option<&[f64]>,
    lat_lines: Option<&[f64]>,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
) -> Vec<Vec<[f64; 2]>> {
    let ((lon_min, lon_max), (lat_min, lat_max)) =
        effective_geo_ranges(proj, center_lon, lonlim, latlim, boundinglat);
    if lat_min >= lat_max {
        return Vec::new();
    }
    let lons = minor_grid_values(lon_lines, lon_step_deg, lon_min, lon_max);
    let lats = minor_grid_values(lat_lines, lat_step_deg, lat_min, lat_max);
    build_graticule_polylines(
        proj,
        center_lon,
        &lons,
        &lats,
        (lon_min, lon_max),
        (lat_min, lat_max),
    )
}

fn build_graticule_polylines(
    proj: GeoProjection,
    center_lon: f64,
    lons: &[f64],
    lats: &[f64],
    lon_range: (f64, f64),
    lat_range: (f64, f64),
) -> Vec<Vec<[f64; 2]>> {
    let (lon_min, lon_max) = lon_range;
    let (lat_min, lat_max) = lat_range;
    let prep = PreparedProjection::new(proj, center_lon);
    let bounds = projection_bounds(proj);
    let mut lines = Vec::with_capacity(lons.len() + lats.len());
    if !lons.is_empty() {
        let n_samples = ((lat_max - lat_min) / 3.0).ceil().max(1.0) as usize;
        let mut pts = Vec::with_capacity(n_samples + 1);
        for &lon in lons {
            pts.clear();
            for i in 0..=n_samples {
                let lat = lat_min + (lat_max - lat_min) * (i as f64) / (n_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_prepared(&pts, &prep, center_lon, bounds));
        }
    }

    if !lats.is_empty() {
        let lon_span = (lon_max - lon_min).max(1e-6);
        let lon_samples = (lon_span / 3.0).ceil().clamp(2.0, 120.0) as usize;
        let mut pts = Vec::with_capacity(lon_samples + 1);
        for &lat in lats {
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
            lines.extend(project_polyline_prepared(&pts, &prep, center_lon, bounds));
        }
    }

    lines
}
