use super::spec::WcsTickFormat;

/// A boundary tick placed along any of the 4 spines of a WCS axes.
#[derive(Debug, Clone)]
pub struct WcsSpineTick {
    /// Pixel coordinate along the spine (`px` for bottom/top spines, `py` for left/right spines).
    pub pixel_pos: f64,
    /// Formatted astronomical tick label (e.g. `"12h02m"` or `"+30°15'"`).
    pub label: String,
}

/// Computed curved celestial gridlines and spine-intersected astronomical ticks in pixel space.
#[derive(Debug, Clone, Default)]
pub struct WcsGridOverlay {
    /// Curved constant-lon and constant-lat polylines in pixel coordinates `(px, py)`.
    pub grid_polylines: Vec<Vec<(f64, f64)>>,
    pub bottom_ticks: Vec<WcsSpineTick>,
    pub top_ticks: Vec<WcsSpineTick>,
    pub left_ticks: Vec<WcsSpineTick>,
    pub right_ticks: Vec<WcsSpineTick>,
    /// True when sky-frame rotation > 45° caused constant-latitude lines to cross the top spine
    /// and constant-longitude lines to cross the right spine.
    pub swapped_top_right: bool,
}

/// Format right ascension (`lon_deg ∈ [0, 360)`) in compact sexagesimal (`HHhMMm` or `HHhMMmSSs`).
pub fn format_ra_sexagesimal(lon_deg: f64, step_deg: f64) -> String {
    let total_sec = (lon_deg.rem_euclid(360.0) * 240.0).round() as i64 % 86400;
    let h = total_sec / 3600;
    let m = (total_sec % 3600) / 60;
    let s = total_sec % 60;
    if step_deg >= 15.0 / 60.0 - 1e-6 && s == 0 {
        format!("{h:02}h{m:02}m")
    } else if step_deg >= 1.0 / 240.0 - 1e-6 {
        format!("{h:02}h{m:02}m{s:02}s")
    } else {
        let total_tenths = (lon_deg.rem_euclid(360.0) * 2400.0).round() as i64 % 864_000;
        let h_f = total_tenths / 36_000;
        let m_f = (total_tenths % 36_000) / 600;
        let s_f = (total_tenths % 600) as f64 / 10.0;
        format!("{h_f:02}h{m_f:02}m{s_f:04.1}s")
    }
}

/// Format declination (`lat_deg ∈ [-90, 90]`) in compact sexagesimal (`+DD°MM'` or `+DD°MM'SS"`).
pub fn format_dec_sexagesimal(lat_deg: f64, step_deg: f64) -> String {
    let abs_arcsec = (lat_deg.abs() * 3600.0).round() as i64;
    let sign = if lat_deg < -1e-9 && abs_arcsec > 0 {
        "-"
    } else {
        "+"
    };
    let d = abs_arcsec / 3600;
    let m = (abs_arcsec % 3600) / 60;
    let s = abs_arcsec % 60;
    if step_deg >= 1.0 - 1e-6 && m == 0 && s == 0 {
        format!("{sign}{d}\u{00B0}")
    } else if step_deg >= 1.0 / 60.0 - 1e-6 && s == 0 {
        format!("{sign}{d}\u{00B0}{m:02}'")
    } else {
        format!("{sign}{d}\u{00B0}{m:02}'{s:02}\"")
    }
}

/// Format galactic/ecliptic longitude or latitude in clean degrees.
pub fn format_deg_coord(val_deg: f64, step_deg: f64, signed: bool) -> String {
    let prec = if step_deg >= 1.0 - 1e-6 {
        0
    } else if step_deg >= 0.1 - 1e-6 {
        1
    } else {
        2
    };
    if signed {
        format!("{val_deg:+.prec$}\u{00B0}")
    } else {
        format!("{:.prec$}\u{00B0}", val_deg.rem_euclid(360.0))
    }
}

/// Format a sky angular length for scalebars (`1°`, `30'`, `15"`, etc.).
pub fn format_angular_length(deg: f64) -> String {
    let a = deg.abs();
    if a >= 1.0 - 1e-6 {
        if (a - a.round()).abs() < 1e-3 {
            format!("{:.0}\u{00B0}", a.round())
        } else {
            format!("{a:.1}\u{00B0}")
        }
    } else if a >= 1.0 / 60.0 - 1e-6 {
        let arcmin = a * 60.0;
        if (arcmin - arcmin.round()).abs() < 1e-2 {
            format!("{:.0}'", arcmin.round())
        } else {
            format!("{arcmin:.1}'")
        }
    } else {
        let arcsec = a * 3600.0;
        if (arcsec - arcsec.round()).abs() < 1e-2 {
            format!("{:.0}\"", arcsec.round())
        } else {
            format!("{arcsec:.1}\"")
        }
    }
}

pub(super) fn format_wcs_axis_tick(
    val_deg: f64,
    step_deg: f64,
    fmt: WcsTickFormat,
    is_lon: bool,
    is_equatorial: bool,
) -> String {
    match fmt {
        WcsTickFormat::Hms => format_ra_sexagesimal(val_deg, step_deg),
        WcsTickFormat::Dms => format_dec_sexagesimal(val_deg, step_deg),
        WcsTickFormat::DecimalDeg => format_deg_coord(val_deg, step_deg, !is_lon),
        WcsTickFormat::Auto => {
            if is_equatorial {
                if is_lon {
                    format_ra_sexagesimal(val_deg, step_deg)
                } else {
                    format_dec_sexagesimal(val_deg, step_deg)
                }
            } else {
                format_deg_coord(val_deg, step_deg, !is_lon)
            }
        }
    }
}

/// Pick a nice astronomical step in degrees for either RA (hours/min/sec) or Dec/degrees.
pub(super) fn choose_astro_step_deg(span_deg: f64, is_ra: bool, target: usize) -> f64 {
    let raw = (span_deg / target.max(2) as f64).max(1e-5);
    const RA_STEPS: &[f64] = &[
        1.0 / 2400.0,
        5.0 / 2400.0,
        1.0 / 240.0,
        5.0 / 240.0,
        10.0 / 240.0,
        15.0 / 240.0,
        30.0 / 240.0,
        0.25,
        0.5,
        1.25,
        2.5,
        3.75,
        7.5,
        15.0,
        30.0,
        45.0,
        60.0,
        90.0,
    ];
    const DEG_STEPS: &[f64] = &[
        1.0 / 3600.0,
        5.0 / 3600.0,
        10.0 / 3600.0,
        15.0 / 3600.0,
        30.0 / 3600.0,
        1.0 / 60.0,
        2.0 / 60.0,
        5.0 / 60.0,
        10.0 / 60.0,
        15.0 / 60.0,
        30.0 / 60.0,
        1.0,
        2.0,
        5.0,
        10.0,
        15.0,
        30.0,
        45.0,
    ];
    let table = if is_ra { RA_STEPS } else { DEG_STEPS };
    for &s in table {
        if s >= raw * 0.85 {
            return s;
        }
    }
    table.last().copied().unwrap_or(45.0)
}
