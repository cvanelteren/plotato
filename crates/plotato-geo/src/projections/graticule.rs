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

fn effective_geo_ranges(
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

fn resolve_grid_values(explicit: Option<&[f64]>, step: f64, min_v: f64, max_v: f64) -> Vec<f64> {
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
        proj, center_lon, &lons, &lats, lon_min, lon_max, lat_min, lat_max,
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
        proj, center_lon, &lons, &lats, lon_min, lon_max, lat_min, lat_max,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_graticule_polylines(
    proj: GeoProjection,
    center_lon: f64,
    lons: &[f64],
    lats: &[f64],
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
) -> Vec<Vec<[f64; 2]>> {
    let mut lines = Vec::new();
    if !lons.is_empty() {
        let n_samples = ((lat_max - lat_min) / 3.0).ceil().max(1.0) as usize;
        let mut pts = Vec::with_capacity(n_samples + 1);
        for &lon in lons {
            pts.clear();
            for i in 0..=n_samples {
                let lat = lat_min + (lat_max - lat_min) * (i as f64) / (n_samples as f64);
                pts.push((lon, lat));
            }
            lines.extend(project_polyline_lonlat_shifted(&pts, proj, center_lon));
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
            lines.extend(project_polyline_lonlat_shifted(&pts, proj, center_lon));
        }
    }

    lines
}

fn default_outward_normal() -> [f64; 2] {
    [0.0, -1.0]
}

fn default_tangent() -> [f64; 2] {
    [1.0, 0.0]
}

/// A meridian or parallel tick label positioned at an exact intersection with the map boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoTickLabel {
    pub x: f64,
    pub y: f64,
    pub label: String,
    /// `true` for longitude (meridian) labels, `false` for latitude (parallel) labels.
    pub is_lon: bool,
    /// Boundary side: `0 = bottom`, `1 = top`, `2 = left`, `3 = right`.
    pub side: u8,
    /// Underlying geographic coordinate value in degrees.
    #[serde(default)]
    pub value_deg: f64,
    /// Outward unit normal vector `[nx, ny]` in projected map coordinates (`+y` up).
    #[serde(default = "default_outward_normal")]
    pub normal: [f64; 2],
    /// Unit boundary tangent vector `[tx, ty]` in projected map coordinates (`+y` up).
    #[serde(default = "default_tangent")]
    pub tangent: [f64; 2],
    /// Boundary tangent angle in degrees in projected map coordinates (`(-90, 90]`).
    #[serde(default)]
    pub tangent_deg: f64,
    /// Priority score for collision avoidance (`3` = cardinal `0°`/`±90°`/`180°`, `2` = 30°/45°,
    /// `1` = 10°/15°, `0` = finer).
    #[serde(default)]
    pub priority: u8,
    /// `true` when placed along the equator because global poles collapse to a single point.
    #[serde(default)]
    pub is_inline_equator: bool,
}

/// Computes cardinal priority for collision avoidance (`0°`, `±90°`, `180°` highest).
pub fn geo_tick_priority(value_deg: f64, is_lon: bool) -> u8 {
    let val = if is_lon {
        normalize_lon_keep_180(value_deg)
    } else {
        value_deg.clamp(-90.0, 90.0)
    };
    let a = val.abs();
    if a < 1e-5 || (a - 90.0).abs() < 1e-5 || (is_lon && (a - 180.0).abs() < 1e-5) {
        3
    } else if (a / 30.0 - (a / 30.0).round()).abs() < 1e-4
        || (a / 45.0 - (a / 45.0).round()).abs() < 1e-4
    {
        2
    } else if (a / 10.0 - (a / 10.0).round()).abs() < 1e-4
        || (a / 15.0 - (a / 15.0).round()).abs() < 1e-4
    {
        1
    } else {
        0
    }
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
        let suffix = if (deg == 0 || (is_lon && deg == 180)) && min == 0 && sec == 0 {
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

#[inline]
fn normalize_vec2(v: [f64; 2], fallback: [f64; 2]) -> [f64; 2] {
    let len = v[0].hypot(v[1]);
    if len.is_finite() && len > 1e-12 {
        [v[0] / len, v[1] / len]
    } else {
        fallback
    }
}

#[inline]
fn orient_tangent_upright(t: [f64; 2]) -> ([f64; 2], f64) {
    let mut tx = t[0];
    let mut ty = t[1];
    let len = tx.hypot(ty);
    if !len.is_finite() || len <= 1e-12 {
        return ([1.0, 0.0], 0.0);
    }
    tx /= len;
    ty /= len;
    if tx < -1e-9 || (tx.abs() <= 1e-9 && ty < 0.0) {
        tx = -tx;
        ty = -ty;
    }
    let mut deg = ty.atan2(tx).to_degrees();
    if deg > 90.0 {
        deg -= 180.0;
    } else if deg <= -90.0 {
        deg += 180.0;
    }
    ([tx, ty], deg)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn make_tick_label(
    p: [f64; 2],
    value_deg: f64,
    is_lon: bool,
    side: u8,
    dms: bool,
    normal: [f64; 2],
    tangent_raw: [f64; 2],
    is_inline_equator: bool,
) -> GeoTickLabel {
    let fallback_n = match side {
        0 => [0.0, -1.0],
        1 => [0.0, 1.0],
        2 => [-1.0, 0.0],
        _ => [1.0, 0.0],
    };
    let n = normalize_vec2(normal, fallback_n);
    let t_seed = if tangent_raw[0].hypot(tangent_raw[1]) > 1e-12 {
        tangent_raw
    } else {
        [-n[1], n[0]]
    };
    let (tangent, tangent_deg) = orient_tangent_upright(t_seed);
    GeoTickLabel {
        x: p[0],
        y: p[1],
        label: format_geo_tick_label(value_deg, is_lon, dms),
        is_lon,
        side,
        value_deg,
        normal: n,
        tangent,
        tangent_deg,
        priority: geo_tick_priority(value_deg, is_lon),
        is_inline_equator,
    }
}

fn is_inherently_rectangular(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::PlateCarree
            | GeoProjection::Mercator
            | GeoProjection::Miller { .. }
            | GeoProjection::TransverseMercator { .. }
            | GeoProjection::RotatedPole { .. }
            | GeoProjection::UTM { .. }
            | GeoProjection::Cassini { .. }
            | GeoProjection::CylindricalEqualArea { .. }
    )
}

fn is_strictly_rectilinear(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::PlateCarree
            | GeoProjection::Mercator
            | GeoProjection::Miller { .. }
            | GeoProjection::CylindricalEqualArea { .. }
    )
}

fn is_circular_limb_projection(proj: GeoProjection) -> bool {
    matches!(
        proj,
        GeoProjection::Orthographic { .. }
            | GeoProjection::Geostationary { .. }
            | GeoProjection::NearsidePerspective { .. }
            | GeoProjection::Gnomonic { .. }
            | GeoProjection::Stereographic { .. }
            | GeoProjection::AzimuthalEquidistant { .. }
            | GeoProjection::LambertAzimuthalEqualArea { .. }
    )
}

/// Computes outward unit normal and boundary tangent from two boundary points `p_a -> p_b`
/// and a known interior sample `p_in` (so `dot(normal, p - p_in) >= 0`).
fn edge_normal_and_tangent(
    p: [f64; 2],
    p_a: Option<[f64; 2]>,
    p_b: Option<[f64; 2]>,
    p_in: Option<[f64; 2]>,
    fallback_normal: [f64; 2],
) -> ([f64; 2], [f64; 2]) {
    let tangent = match (p_a, p_b) {
        (Some(a), Some(b)) => {
            let d = [b[0] - a[0], b[1] - a[1]];
            if d[0].hypot(d[1]) > 1e-10 {
                normalize_vec2(d, [-fallback_normal[1], fallback_normal[0]])
            } else {
                [-fallback_normal[1], fallback_normal[0]]
            }
        }
        _ => [-fallback_normal[1], fallback_normal[0]],
    };
    let mut normal = [-tangent[1], tangent[0]];
    if let Some(pin) = p_in {
        let out_vec = [p[0] - pin[0], p[1] - pin[1]];
        if out_vec[0].hypot(out_vec[1]) > 1e-12 {
            let dot = normal[0] * out_vec[0] + normal[1] * out_vec[1];
            if dot < 0.0 {
                normal = [-normal[0], -normal[1]];
            }
        } else if normal[0] * fallback_normal[0] + normal[1] * fallback_normal[1] < 0.0 {
            normal = [-normal[0], -normal[1]];
        }
    } else if normal[0] * fallback_normal[0] + normal[1] * fallback_normal[1] < 0.0 {
        normal = [-normal[0], -normal[1]];
    }
    (normal, tangent)
}

/// Bisects a parametric curve `eval(u) -> Option<[f64; 2]>` across a circular limb of radius `radius`
/// between an inside parameter `u_in` and an outside/culled parameter `u_out`.
fn bisect_circular_limb<F>(eval: &F, mut u_in: f64, mut u_out: f64, radius: f64) -> Option<[f64; 2]>
where
    F: Fn(f64) -> Option<[f64; 2]>,
{
    let mut best = eval(u_in)?;
    for _ in 0..42 {
        let mid = 0.5 * (u_in + u_out);
        match eval(mid) {
            Some(p) if p[0].hypot(p[1]) <= radius + 1e-9 => {
                u_in = mid;
                best = p;
            }
            _ => {
                u_out = mid;
            }
        }
    }
    let r = best[0].hypot(best[1]);
    if r.is_finite() && r > 1e-9 && radius.is_finite() && radius > 0.0 {
        Some([best[0] * (radius / r), best[1] * (radius / r)])
    } else {
        Some(best)
    }
}

/// Finds all exact intersections of a smooth parametric curve `eval(u)` (`u in [u0, u1]`) with a
/// circular boundary of radius `radius`.
fn find_circular_limb_intersections<F>(
    eval: F,
    u0: f64,
    u1: f64,
    radius: f64,
    steps: usize,
) -> Vec<[f64; 2]>
where
    F: Fn(f64) -> Option<[f64; 2]>,
{
    let mut hits: Vec<[f64; 2]> = Vec::new();
    let mut push_dedup = |p: [f64; 2]| {
        if !p[0].is_finite() || !p[1].is_finite() {
            return;
        }
        let tol = (radius * 1e-3).max(1e-5);
        if hits.iter().all(|h| (h[0] - p[0]).hypot(h[1] - p[1]) > tol) {
            hits.push(p);
        }
    };

    let inside =
        |opt: Option<[f64; 2]>| -> bool { opt.is_some_and(|p| p[0].hypot(p[1]) <= radius + 1e-9) };

    let n = steps.max(32);
    let mut prev_u = u0;
    let mut prev_p = eval(prev_u);
    let mut prev_in = inside(prev_p);

    if prev_in
        && let Some(p) = prev_p
        && (p[0].hypot(p[1]) - radius).abs() <= radius * 2e-3
    {
        let r = p[0].hypot(p[1]).max(1e-12);
        push_dedup([p[0] * (radius / r), p[1] * (radius / r)]);
    }

    for i in 1..=n {
        let cur_u = u0 + (u1 - u0) * (i as f64) / (n as f64);
        let cur_p = eval(cur_u);
        let cur_in = inside(cur_p);
        if prev_in && !cur_in {
            if let Some(p) = bisect_circular_limb(&eval, prev_u, cur_u, radius) {
                push_dedup(p);
            }
        } else if !prev_in
            && cur_in
            && let Some(p) = bisect_circular_limb(&eval, cur_u, prev_u, radius)
        {
            push_dedup(p);
        }
        prev_u = cur_u;
        prev_p = cur_p;
        prev_in = cur_in;
    }

    if prev_in
        && let Some(p) = prev_p
        && (p[0].hypot(p[1]) - radius).abs() <= radius * 2e-3
    {
        let r = p[0].hypot(p[1]).max(1e-12);
        push_dedup([p[0] * (radius / r), p[1] * (radius / r)]);
    }

    hits
}

/// Finds all exact intersections of a smooth parametric curve `eval(u)` (`u in [u0, u1]`) with
/// the four edges of an axis-aligned rectangle `[xmin, xmax] x [ymin, ymax]`.
/// Returns `(point, side)` where `side` is `0=bottom, 1=top, 2=left, 3=right`.
fn find_rect_boundary_intersections<F>(
    eval: F,
    u0: f64,
    u1: f64,
    bounds: (f64, f64, f64, f64),
    steps: usize,
) -> Vec<([f64; 2], u8)>
where
    F: Fn(f64) -> Option<[f64; 2]>,
{
    let (xmin, xmax, ymin, ymax) = bounds;
    let dx = (xmax - xmin).abs().max(1e-9);
    let dy = (ymax - ymin).abs().max(1e-9);
    let diag = dx.hypot(dy);
    let eps_x = dx * 1e-6;
    let eps_y = dy * 1e-6;
    let jump_x = dx * 0.65;
    let jump_y = dy * 0.65;

    let in_rect = |p: [f64; 2]| -> bool {
        p[0] >= xmin - eps_x && p[0] <= xmax + eps_x && p[1] >= ymin - eps_y && p[1] <= ymax + eps_y
    };

    let classify_edge = |p: [f64; 2]| -> Option<([f64; 2], u8)> {
        let d_bot = (p[1] - ymin).abs() / dy;
        let d_top = (p[1] - ymax).abs() / dy;
        let d_left = (p[0] - xmin).abs() / dx;
        let d_right = (p[0] - xmax).abs() / dx;
        let mut best_d = d_bot;
        let mut side = 0u8;
        if d_top < best_d {
            best_d = d_top;
            side = 1;
        }
        if d_left < best_d {
            best_d = d_left;
            side = 2;
        }
        if d_right < best_d {
            best_d = d_right;
            side = 3;
        }
        if best_d > 5e-3 {
            return None;
        }
        let snapped = match side {
            0 => [p[0].clamp(xmin, xmax), ymin],
            1 => [p[0].clamp(xmin, xmax), ymax],
            2 => [xmin, p[1].clamp(ymin, ymax)],
            _ => [xmax, p[1].clamp(ymin, ymax)],
        };
        Some((snapped, side))
    };

    let mut hits: Vec<([f64; 2], u8)> = Vec::new();
    let mut push_dedup = |p: [f64; 2], side: u8| {
        let tol = diag * 2e-3;
        if hits
            .iter()
            .all(|&(hp, hs)| hs != side || (hp[0] - p[0]).hypot(hp[1] - p[1]) > tol)
        {
            hits.push((p, side));
        }
    };

    let bisect_rect = |mut u_in: f64, mut u_out: f64| -> Option<([f64; 2], u8)> {
        let mut best_in = eval(u_in)?;
        for _ in 0..40 {
            let mid = 0.5 * (u_in + u_out);
            match eval(mid) {
                Some(p)
                    if in_rect(p)
                        && (p[0] - best_in[0]).abs() <= jump_x
                        && (p[1] - best_in[1]).abs() <= jump_y =>
                {
                    u_in = mid;
                    best_in = p;
                }
                _ => {
                    u_out = mid;
                }
            }
        }
        classify_edge(best_in)
    };

    let n = steps.max(48);
    let mut prev_u = u0;
    let mut prev_p = eval(prev_u);
    let mut prev_in = prev_p.is_some_and(in_rect);

    if prev_in
        && let Some(p) = prev_p
        && let Some((snapped, side)) = classify_edge(p)
    {
        push_dedup(snapped, side);
    }

    for i in 1..=n {
        let cur_u = u0 + (u1 - u0) * (i as f64) / (n as f64);
        let cur_p = eval(cur_u);
        let cur_in = cur_p.is_some_and(in_rect);

        let seam_jump = match (prev_p, cur_p) {
            (Some(a), Some(b)) => (a[0] - b[0]).abs() > jump_x || (a[1] - b[1]).abs() > jump_y,
            _ => false,
        };

        if !seam_jump {
            if prev_in && !cur_in {
                if let Some((p, side)) = bisect_rect(prev_u, cur_u) {
                    push_dedup(p, side);
                }
            } else if !prev_in
                && cur_in
                && let Some((p, side)) = bisect_rect(cur_u, prev_u)
            {
                push_dedup(p, side);
            }
        }

        prev_u = cur_u;
        prev_p = cur_p;
        prev_in = cur_in;
    }

    if prev_in
        && let Some(p) = prev_p
        && let Some((snapped, side)) = classify_edge(p)
    {
        push_dedup(snapped, side);
    }

    hits
}

fn rect_side_normal_and_tangent(side: u8) -> ([f64; 2], [f64; 2]) {
    match side {
        0 => ([0.0, -1.0], [1.0, 0.0]),
        1 => ([0.0, 1.0], [1.0, 0.0]),
        2 => ([-1.0, 0.0], [0.0, 1.0]),
        _ => ([1.0, 0.0], [0.0, 1.0]),
    }
}

/// Computes exact meridian and parallel boundary-intersection tick labels with outward unit
/// normals, tangent angles, and cardinal priorities for any of the 51 native projections.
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
    geo_tick_labels_with_options(
        proj,
        center_lon,
        lon_step,
        lat_step,
        None,
        None,
        lonlim,
        latlim,
        boundinglat,
        true,
        dms,
    )
}

/// Full-featured boundary-intersection graticule label computation supporting explicit meridian /
/// parallel lists (`lon_lines`, `lat_lines`), rectangular vs curved frames (`round_boundary`),
/// regional extents (`lonlim`, `latlim`, `boundinglat`), and DMS formatting.
#[allow(clippy::too_many_arguments)]
pub fn geo_tick_labels_with_options(
    proj: GeoProjection,
    center_lon: f64,
    lon_step: f64,
    lat_step: f64,
    lon_lines: Option<&[f64]>,
    lat_lines: Option<&[f64]>,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    round_boundary: bool,
    dms: bool,
) -> Vec<GeoTickLabel> {
    let mut ticks = Vec::new();
    let ((lon_min, lon_max), (lat_min, lat_max)) =
        effective_geo_ranges(proj, center_lon, lonlim, latlim, boundinglat);
    if lat_min > lat_max {
        return ticks;
    }

    let eff_clon = proj.effective_center_lon(center_lon);
    let bounds = projection_extent_bounds(proj, center_lon, lonlim, latlim, boundinglat);
    let (xmin, xmax, ymin, ymax) = bounds;
    let diag = (xmax - xmin).abs().hypot((ymax - ymin).abs()).max(1e-6);
    let eps_x = 1e-4 * (xmax - xmin).abs().max(1.0);
    let eps_y = 1e-4 * (ymax - ymin).abs().max(1.0);
    let in_bounds = |p: [f64; 2]| {
        p[0].is_finite()
            && p[1].is_finite()
            && p[0] >= xmin - eps_x
            && p[0] <= xmax + eps_x
            && p[1] >= ymin - eps_y
            && p[1] <= ymax + eps_y
    };

    let lon_values = resolve_grid_values(lon_lines, lon_step, lon_min, lon_max);
    let lat_values = resolve_grid_values(lat_lines, lat_step, lat_min, lat_max);

    // Mode 1: Full Polar Circular Rim (round_boundary == true, no regional lonlim/latlim)
    if proj.is_polar() && lonlim.is_none() && latlim.is_none() && round_boundary {
        let rim_lat = match proj {
            GeoProjection::NorthPolarStereo { .. }
            | GeoProjection::NorthPolarAeqd { .. }
            | GeoProjection::NorthPolarLaea { .. }
            | GeoProjection::NorthPolarGnomonic { .. } => lat_min,
            _ => lat_max,
        };
        let r_rim = polar_radius_at_lat(proj, rim_lat).unwrap_or(xmax.abs().max(1e-6));
        let has_pos_180 = lon_values
            .iter()
            .any(|&v| (normalize_lon_keep_180(v) - 180.0).abs() < 1e-6);
        for &lon in &lon_values {
            if has_pos_180 && (normalize_lon_keep_180(lon) + 180.0).abs() < 1e-6 {
                // Avoid duplicate -180 and +180 on the closed polar circle.
                continue;
            }
            if let Some(p) = project_lonlat_shifted(lon, rim_lat, proj, center_lon) {
                let r = p[0].hypot(p[1]).max(1e-12);
                let exact_p = [p[0] * (r_rim / r), p[1] * (r_rim / r)];
                let normal = [exact_p[0] / r_rim, exact_p[1] / r_rim];
                let tangent = [-normal[1], normal[0]];
                let side = if normal[1].abs() >= normal[0].abs() {
                    if normal[1] >= 0.0 { 1 } else { 0 }
                } else if normal[0] >= 0.0 {
                    3
                } else {
                    2
                };
                ticks.push(make_tick_label(
                    exact_p, lon, true, side, dms, normal, tangent, false,
                ));
            }
        }
        return ticks;
    }

    // Mode 2: Rectangular Frame (!round_boundary OR inherently rectangular projection)
    if !round_boundary || is_inherently_rectangular(proj) {
        if is_strictly_rectilinear(proj) {
            for &lon in &lon_values {
                if let Some(p_bot) = project_lonlat_shifted(lon, lat_min, proj, center_lon)
                    && in_bounds(p_bot)
                {
                    let (n, t) = rect_side_normal_and_tangent(0);
                    ticks.push(make_tick_label(
                        [p_bot[0], ymin],
                        lon,
                        true,
                        0,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
                if let Some(p_top) = project_lonlat_shifted(lon, lat_max, proj, center_lon)
                    && in_bounds(p_top)
                {
                    let (n, t) = rect_side_normal_and_tangent(1);
                    ticks.push(make_tick_label(
                        [p_top[0], ymax],
                        lon,
                        true,
                        1,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
            }
            for &lat in &lat_values {
                if lat.abs() >= 90.0 - 1e-6 {
                    continue;
                }
                if matches!(proj, GeoProjection::Mercator) && lat.abs() > 85.0 + 1e-6 {
                    continue;
                }
                if let Some(p_left) = project_lonlat_shifted(lon_min, lat, proj, center_lon)
                    && in_bounds(p_left)
                {
                    let (n, t) = rect_side_normal_and_tangent(2);
                    ticks.push(make_tick_label(
                        [xmin, p_left[1]],
                        lat,
                        false,
                        2,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
                if let Some(p_right) = project_lonlat_shifted(lon_max, lat, proj, center_lon)
                    && in_bounds(p_right)
                {
                    let (n, t) = rect_side_normal_and_tangent(3);
                    ticks.push(make_tick_label(
                        [xmax, p_right[1]],
                        lat,
                        false,
                        3,
                        dms,
                        n,
                        t,
                        false,
                    ));
                }
            }
            return ticks;
        }

        // Non-rectilinear projection clipped to a rectangular frame: bisect exact crossings
        let (scan_lon0, scan_lon1) = if lonlim.is_none() {
            (eff_clon - 180.0, eff_clon + 180.0)
        } else {
            // Pad slightly so curves exiting side edges of the bounding box are caught cleanly
            let pad = ((lon_max - lon_min) * 0.25).min(45.0);
            (
                (lon_min - pad).max(eff_clon - 180.0),
                (lon_max + pad).min(eff_clon + 180.0),
            )
        };
        let (scan_lat0, scan_lat1) = if latlim.is_none() {
            (lat_min, lat_max)
        } else {
            let (dmin, dmax) = default_lat_range(proj);
            let pad = ((lat_max - lat_min) * 0.25).min(20.0);
            ((lat_min - pad).max(dmin), (lat_max + pad).min(dmax))
        };
        let rect_lons = resolve_grid_values(lon_lines, lon_step, scan_lon0, scan_lon1);
        let rect_lats = resolve_grid_values(lat_lines, lat_step, scan_lat0, scan_lat1);
        let has_pos_180 = rect_lons
            .iter()
            .any(|&v| (normalize_lon_keep_180(v) - 180.0).abs() < 1e-6);

        for &lon in &rect_lons {
            if proj.is_polar()
                && lonlim.is_none()
                && has_pos_180
                && (normalize_lon_keep_180(lon) + 180.0).abs() < 1e-6
            {
                continue;
            }
            let hits = find_rect_boundary_intersections(
                |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                scan_lat0,
                scan_lat1,
                bounds,
                160,
            );
            for (p, side) in hits {
                let (n, t) = rect_side_normal_and_tangent(side);
                ticks.push(make_tick_label(p, lon, true, side, dms, n, t, false));
            }
        }
        for &lat in &rect_lats {
            if lat.abs() >= 90.0 - 1e-6 {
                continue;
            }
            let hits = find_rect_boundary_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                scan_lon0,
                scan_lon1,
                bounds,
                180,
            );
            for (p, side) in hits {
                let (n, t) = rect_side_normal_and_tangent(side);
                ticks.push(make_tick_label(p, lat, false, side, dms, n, t, false));
            }
        }
        return ticks;
    }

    // Mode 3: Global Circular Limb Projections (Orthographic, Geostationary, NearsidePerspective, etc.)
    if is_circular_limb_projection(proj) && lonlim.is_none() && latlim.is_none() {
        let radius = xmax.abs().max(1e-6);
        let is_equatorial_ortho = matches!(
            proj,
            GeoProjection::Orthographic { center_lat, .. }
                | GeoProjection::NearsidePerspective { center_lat, .. }
                | GeoProjection::Stereographic { center_lat, .. }
                | GeoProjection::Gnomonic { center_lat, .. }
                if center_lat.abs() < 1e-3
        ) || matches!(proj, GeoProjection::Geostationary { .. });

        let has_pos_180 = lon_values
            .iter()
            .any(|&v| (normalize_lon_keep_180(v) - 180.0).abs() < 1e-6);

        for &lon in &lon_values {
            if has_pos_180 && (normalize_lon_keep_180(lon) + 180.0).abs() < 1e-6 {
                continue;
            }
            if is_equatorial_ortho {
                // All visible meridians converge at the North & South poles (0, +/-R);
                // place meridian labels cleanly along the equator for readability.
                if let Some(p) = project_lonlat_shifted(lon, 0.0, proj, center_lon)
                    && p[0].hypot(p[1]) <= radius * 0.985
                {
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        0,
                        dms,
                        [0.0, -1.0],
                        [1.0, 0.0],
                        true,
                    ));
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        1,
                        dms,
                        [0.0, 1.0],
                        [1.0, 0.0],
                        true,
                    ));
                }
                continue;
            }

            let hits = find_circular_limb_intersections(
                |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                -90.0,
                90.0,
                radius,
                240,
            );
            for p in hits {
                let normal = [p[0] / radius, p[1] / radius];
                let tangent = [-normal[1], normal[0]];
                let side = if normal[1] <= 0.05 { 0 } else { 1 };
                ticks.push(make_tick_label(
                    p, lon, true, side, dms, normal, tangent, false,
                ));
            }
        }

        for &lat in &lat_values {
            if lat.abs() >= 90.0 - 1e-6 {
                continue;
            }
            let hits = find_circular_limb_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                eff_clon - 180.0,
                eff_clon + 180.0,
                radius,
                360,
            );
            for p in hits {
                let normal = [p[0] / radius, p[1] / radius];
                let tangent = [-normal[1], normal[0]];
                let side = if normal[0] <= 0.0 { 2 } else { 3 };
                ticks.push(make_tick_label(
                    p, lat, false, side, dms, normal, tangent, false,
                ));
            }
        }

        return ticks;
    }

    // Mode 4: Curved Pseudocylindrical, Conic, and Regional Curved Wedges (round_boundary == true)
    let measure_parallel_edge_span = |lat_edge: f64| -> f64 {
        let mut pts = Vec::with_capacity(7);
        for i in 0..=6 {
            let lon = lon_min + (lon_max - lon_min) * (i as f64) / 6.0;
            if let Some(p) = project_lonlat_shifted(lon, lat_edge, proj, center_lon) {
                pts.push(p);
            }
        }
        let mut max_d = 0.0_f64;
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                max_d = max_d.max((pts[i][0] - pts[j][0]).hypot(pts[i][1] - pts[j][1]));
            }
        }
        max_d
    };

    let bottom_collapsed = measure_parallel_edge_span(lat_min) < 1e-4 * diag;
    let top_collapsed = measure_parallel_edge_span(lat_max) < 1e-4 * diag;
    let global_poles_collapse =
        bottom_collapsed && top_collapsed && lonlim.is_none() && latlim.is_none();
    let d_lon = ((lon_max - lon_min) * 1e-3).clamp(1e-4, 0.25);
    let d_lat = ((lat_max - lat_min) * 1e-3).clamp(1e-4, 0.25);
    let d_in_lon = ((lon_max - lon_min) * 0.02).clamp(1e-3, 1.5);
    let d_in_lat = ((lat_max - lat_min) * 0.02).clamp(1e-3, 1.5);

    // Meridian ticks (bottom = 0, top = 1)
    for &lon in &lon_values {
        if global_poles_collapse {
            if let Some(p) = project_lonlat_shifted(lon, 0.0, proj, center_lon)
                && in_bounds(p)
            {
                ticks.push(make_tick_label(
                    p,
                    lon,
                    true,
                    0,
                    dms,
                    [0.0, -1.0],
                    [1.0, 0.0],
                    true,
                ));
                ticks.push(make_tick_label(
                    p,
                    lon,
                    true,
                    1,
                    dms,
                    [0.0, 1.0],
                    [1.0, 0.0],
                    true,
                ));
            }
            continue;
        }

        if !bottom_collapsed {
            if let Some(p) = project_lonlat_shifted(lon, lat_min, proj, center_lon)
                && in_bounds(p)
            {
                let la = (lon - d_lon).max(lon_min);
                let lb = (lon + d_lon).min(lon_max);
                let pa = project_lonlat_shifted(la, lat_min, proj, center_lon);
                let pb = project_lonlat_shifted(lb, lat_min, proj, center_lon);
                let pin = project_lonlat_shifted(
                    lon,
                    (lat_min + d_in_lat).min(lat_max),
                    proj,
                    center_lon,
                );
                let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [0.0, -1.0]);
                ticks.push(make_tick_label(p, lon, true, 0, dms, n, t, false));
            } else if is_circular_limb_projection(proj) {
                let radius = projection_bounds(proj).1.abs().max(1e-6);
                let hits = find_circular_limb_intersections(
                    |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                    lat_min,
                    lat_max,
                    radius,
                    120,
                );
                if let Some(&p) = hits.iter().min_by(|a, b| a[1].total_cmp(&b[1]))
                    && in_bounds(p)
                {
                    let n = normalize_vec2([p[0], p[1]], [0.0, -1.0]);
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        0,
                        dms,
                        n,
                        [-n[1], n[0]],
                        false,
                    ));
                }
            }
        }

        if !top_collapsed {
            if let Some(p) = project_lonlat_shifted(lon, lat_max, proj, center_lon)
                && in_bounds(p)
            {
                let la = (lon - d_lon).max(lon_min);
                let lb = (lon + d_lon).min(lon_max);
                let pa = project_lonlat_shifted(la, lat_max, proj, center_lon);
                let pb = project_lonlat_shifted(lb, lat_max, proj, center_lon);
                let pin = project_lonlat_shifted(
                    lon,
                    (lat_max - d_in_lat).max(lat_min),
                    proj,
                    center_lon,
                );
                let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [0.0, 1.0]);
                ticks.push(make_tick_label(p, lon, true, 1, dms, n, t, false));
            } else if is_circular_limb_projection(proj) {
                let radius = projection_bounds(proj).1.abs().max(1e-6);
                let hits = find_circular_limb_intersections(
                    |lat| project_lonlat_shifted(lon, lat, proj, center_lon),
                    lat_min,
                    lat_max,
                    radius,
                    120,
                );
                if let Some(&p) = hits.iter().max_by(|a, b| a[1].total_cmp(&b[1]))
                    && in_bounds(p)
                {
                    let n = normalize_vec2([p[0], p[1]], [0.0, 1.0]);
                    ticks.push(make_tick_label(
                        p,
                        lon,
                        true,
                        1,
                        dms,
                        n,
                        [-n[1], n[0]],
                        false,
                    ));
                }
            }
        }
    }

    // Parallel ticks (left = 2, right = 3)
    for &lat in &lat_values {
        if lat.abs() >= 90.0 - 1e-6 {
            continue;
        }
        if matches!(proj, GeoProjection::Mercator) && lat.abs() > 85.0 + 1e-6 {
            continue;
        }

        // Left curved boundary (lon = lon_min)
        if let Some(p) = project_lonlat_shifted(lon_min, lat, proj, center_lon)
            && in_bounds(p)
        {
            let fa = (lat - d_lat).max(lat_min);
            let fb = (lat + d_lat).min(lat_max);
            let pa = project_lonlat_shifted(lon_min, fa, proj, center_lon);
            let pb = project_lonlat_shifted(lon_min, fb, proj, center_lon);
            let pin =
                project_lonlat_shifted((lon_min + d_in_lon).min(lon_max), lat, proj, center_lon);
            let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [-1.0, 0.0]);
            ticks.push(make_tick_label(p, lat, false, 2, dms, n, t, false));
        } else if is_circular_limb_projection(proj) {
            let radius = projection_bounds(proj).1.abs().max(1e-6);
            let hits = find_circular_limb_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                lon_min,
                lon_max,
                radius,
                180,
            );
            if let Some(&p) = hits.iter().min_by(|a, b| a[0].total_cmp(&b[0]))
                && in_bounds(p)
            {
                let n = normalize_vec2([p[0], p[1]], [-1.0, 0.0]);
                ticks.push(make_tick_label(
                    p,
                    lat,
                    false,
                    2,
                    dms,
                    n,
                    [-n[1], n[0]],
                    false,
                ));
            }
        }

        // Right curved boundary (lon = lon_max)
        if let Some(p) = project_lonlat_shifted(lon_max, lat, proj, center_lon)
            && in_bounds(p)
        {
            let fa = (lat - d_lat).max(lat_min);
            let fb = (lat + d_lat).min(lat_max);
            let pa = project_lonlat_shifted(lon_max, fa, proj, center_lon);
            let pb = project_lonlat_shifted(lon_max, fb, proj, center_lon);
            let pin =
                project_lonlat_shifted((lon_max - d_in_lon).max(lon_min), lat, proj, center_lon);
            let (n, t) = edge_normal_and_tangent(p, pa, pb, pin, [1.0, 0.0]);
            ticks.push(make_tick_label(p, lat, false, 3, dms, n, t, false));
        } else if is_circular_limb_projection(proj) {
            let radius = projection_bounds(proj).1.abs().max(1e-6);
            let hits = find_circular_limb_intersections(
                |lon| project_lonlat_shifted(lon, lat, proj, center_lon),
                lon_min,
                lon_max,
                radius,
                180,
            );
            if let Some(&p) = hits.iter().max_by(|a, b| a[0].total_cmp(&b[0]))
                && in_bounds(p)
            {
                let n = normalize_vec2([p[0], p[1]], [1.0, 0.0]);
                ticks.push(make_tick_label(
                    p,
                    lat,
                    false,
                    3,
                    dms,
                    n,
                    [-n[1], n[0]],
                    false,
                ));
            }
        }
    }

    ticks
}
