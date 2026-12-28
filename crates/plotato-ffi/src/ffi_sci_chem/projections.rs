use super::parse_opt_cycle_color;
use crate::prelude::*;
use crate::*;

/// Format an mhchem-like chemical formula or equation string (e.g. `"H2SO4"`,
/// `"Fe^3+"`, `"2 H2 + O2 -> 2 H2O"`) into Unicode typography.
///
/// Free the returned buffer with [`plotato_free_buffer`].
///
/// # Safety
/// - Any non-null C string pointer (`expr`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_format_chem_formula(expr: *const c_char) -> PlotatoBuffer {
    run_buffer(|| {
        let s = unsafe { cstr_optional(expr, "expr") }?
            .ok_or_else(|| "expr pointer is null".to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(format_chem_formula(&s)))
    })
}

/// Return all 51 canonical built-in geographic projection names separated by `"\n"`.
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub extern "C" fn plotato_geo_projection_names() -> PlotatoBuffer {
    run_buffer(|| {
        let joined = GeoProjection::builtin_names().join("\n");
        Ok(PlotatoBuffer::from_utf8_string(joined))
    })
}

/// Switch subplot `ax_idx` to a built-in geographic projection by name (all 51 projections,
/// including `"spilhaus"`, `"healpix"`, `"natural_earth"`, `"wagner4"`, `"bonne"`, etc.).
///
/// Pass `NaN` for `center_lon` and/or `center_lat` to use projection defaults.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`projection`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_geo(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    projection: *const c_char,
    center_lon: f64,
    center_lat: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if center_lon.is_infinite() || center_lat.is_infinite() {
            return Err("geo center_lon and center_lat must be finite or NaN".to_string());
        }
        let clon = (!center_lon.is_nan()).then_some(center_lon);
        let clat = (!center_lat.is_nan()).then_some(center_lat);
        if let Some(lat) = clat
            && !(-90.0..=90.0).contains(&lat)
        {
            return Err(format!("geo center_lat must be in [-90, 90], got {lat}"));
        }
        let name = unsafe { cstr_nonempty(projection, "projection") }?
            .ok_or_else(|| "projection must be non-null and non-empty".to_string())?;
        let proj = GeoProjection::from_name(&name, clon, clat)
            .ok_or_else(|| format!("unknown geographic projection: {name}"))?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        ax.projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
            show_rivers: false,
            center_lon: clon.unwrap_or(0.0),
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        Ok(())
    })
}

/// Configure an equal-area (`"schmidt"`) or equal-angle (`"wulff"`) stereonet grid on `ax_idx`.
/// Pass `grid_spacing_deg <= 0.0` or `NaN` for default (`10.0`).
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`kind`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stereonet_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    kind: *const c_char,
    grid_spacing_deg: f64,
    show_cardinals: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if grid_spacing_deg.is_infinite() {
            return Err("grid_spacing_deg must be finite or NaN".to_string());
        }
        let kind_str =
            unsafe { cstr_nonempty(kind, "kind") }?.unwrap_or_else(|| "schmidt".to_string());
        let parsed_kind = StereonetKind::from_name(&kind_str).map_err(|e| e.to_string())?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = StereonetConfig {
            kind: parsed_kind,
            show_cardinals: show_cardinals != 0,
            ..StereonetConfig::default()
        };
        if !grid_spacing_deg.is_nan() && grid_spacing_deg > 0.0 {
            cfg.grid_spacing_deg = grid_spacing_deg;
        }
        apply_stereonet_grid(ax, &cfg, &theme);
        Ok(())
    })
}

/// Project geological planes `(strikes_deg, dips_deg)` onto a stereonet on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`kind`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`strikes_deg`, `dips_deg`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stereonet_planes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    strikes_deg: *const f64,
    dips_deg: *const f64,
    n: usize,
    kind: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let strikes = unsafe { copy_f64_slice(strikes_deg, n, "strikes_deg") }?;
        let dips = unsafe { copy_f64_slice(dips_deg, n, "dips_deg") }?;
        let kind_str =
            unsafe { cstr_nonempty(kind, "kind") }?.unwrap_or_else(|| "schmidt".to_string());
        let parsed_kind = StereonetKind::from_name(&kind_str).map_err(|e| e.to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = StereonetPlanesConfig {
            kind: parsed_kind,
            color: parsed_color,
            ..StereonetPlanesConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_stereonet_planes(ax, &strikes, &dips, &cfg, &theme);
        Ok(())
    })
}

/// Project linear poles `(trends_deg, plunges_deg)` onto a stereonet on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`kind`, `color`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`trends_deg`, `plunges_deg`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stereonet_poles(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    trends_deg: *const f64,
    plunges_deg: *const f64,
    n: usize,
    kind: *const c_char,
    color: *const c_char,
    marker_size: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if marker_size.is_infinite() {
            return Err("marker_size must be finite or NaN".to_string());
        }
        let trends = unsafe { copy_f64_slice(trends_deg, n, "trends_deg") }?;
        let plunges = unsafe { copy_f64_slice(plunges_deg, n, "plunges_deg") }?;
        let kind_str =
            unsafe { cstr_nonempty(kind, "kind") }?.unwrap_or_else(|| "schmidt".to_string());
        let parsed_kind = StereonetKind::from_name(&kind_str).map_err(|e| e.to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = StereonetPolesConfig {
            kind: parsed_kind,
            color: parsed_color,
            ..StereonetPolesConfig::default()
        };
        if !marker_size.is_nan() && marker_size > 0.0 {
            cfg.markersize = marker_size;
        }
        apply_stereonet_poles(ax, &trends, &plunges, &cfg, &theme);
        Ok(())
    })
}

/// Configure an RF/microwave Smith Chart grid on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_smith_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    show_admittance: i32,
    show_vswr_circles: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = SmithConfig {
            admittance_grid: show_admittance != 0,
            ..SmithConfig::default()
        };
        if show_vswr_circles != 0 {
            cfg.vswr_circles = vec![1.5, 2.0, 3.0];
        }
        apply_smith_grid(ax, &cfg, &theme);
        Ok(())
    })
}

/// Plot complex impedance `(z_real, z_imag)` normalized by `z0` onto a Smith Chart on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`z_real`, `z_imag`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_smith_impedance(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    z_real: *const f64,
    z_imag: *const f64,
    n: usize,
    z0: f64,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let zr = unsafe { copy_f64_slice(z_real, n, "z_real") }?;
        let zi = unsafe { copy_f64_slice(z_imag, n, "z_imag") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = SmithImpedanceConfig {
            color: parsed_color,
            label: lbl_str,
            ..SmithImpedanceConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_smith_impedance(ax, &zr, &zi, z0, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Configure a Skew-T Log-P atmospheric sounding grid on `ax_idx`.
/// Pass `NaN` or `<= 0.0` for `p_top`/`p_bottom` or `NaN` for `tmin`/`tmax` for defaults.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_skewt_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    p_top: f64,
    p_bottom: f64,
    tmin: f64,
    tmax: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if p_top.is_infinite() || p_bottom.is_infinite() || tmin.is_infinite() || tmax.is_infinite()
        {
            return Err("skewt bounds must be finite or NaN".to_string());
        }
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = SkewTConfig::default();
        if !p_top.is_nan() && p_top > 0.0 {
            cfg.p_top = p_top;
        }
        if !p_bottom.is_nan() && p_bottom > 0.0 {
            cfg.p_bottom = p_bottom;
        }
        if !tmin.is_nan() && !tmax.is_nan() && tmin < tmax {
            cfg.tlim = (tmin, tmax);
        }
        apply_skewt_grid(ax, &cfg, &theme);
        Ok(())
    })
}

/// Plot an atmospheric Skew-T Log-P sounding `(pressure_hpa, temp_c, dewpoint_c)` on `ax_idx`.
/// `dewpoint_c` may be `NULL` to omit the dewpoint profile.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null input slice pointer (`pressure_hpa`, `temp_c`, `dewpoint_c`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_skewt_sounding(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    pressure_hpa: *const f64,
    temp_c: *const f64,
    dewpoint_c: *const f64,
    n: usize,
    show_parcel: i32,
    shade_cape_cin: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let p = unsafe { copy_f64_slice(pressure_hpa, n, "pressure_hpa") }?;
        let t = unsafe { copy_f64_slice(temp_c, n, "temp_c") }?;
        let td = if dewpoint_c.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(dewpoint_c, n, "dewpoint_c") }?)
        };
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = SkewTSoundingConfig {
            show_parcel: show_parcel != 0,
            shade_cape: shade_cape_cin != 0,
            shade_cin: shade_cape_cin != 0,
            show_lcl_marker: td.is_some() && show_parcel != 0,
            ..SkewTSoundingConfig::default()
        };
        apply_skewt_sounding(ax, &p, &t, td.as_deref(), &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Configure a Poincare hyperbolic disk grid on `ax_idx`.
/// Pass `tiling_p == 0 || tiling_q == 0` to omit hyperbolic `{p, q}` tessellation edges.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_poincare_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    show_rings: i32,
    tiling_p: u32,
    tiling_q: u32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = PoincareConfig::default();
        if show_rings == 0 {
            cfg.distance_rings.clear();
        }
        if tiling_p >= 3 && tiling_q >= 3 {
            cfg.tiling = Some(HyperbolicTiling {
                p: tiling_p as usize,
                q: tiling_q as usize,
                depth: 3,
                linewidth: 0.6,
                alpha: 0.45,
                ..HyperbolicTiling::default()
            });
        }
        apply_poincare_grid(ax, &cfg, &theme);
        Ok(())
    })
}

/// Configure a 3D projected quaternary tetrahedron composition frame on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`label_a`, `label_b`, `label_c`, `label_d`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_quaternary_frame(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    azim_deg: f64,
    elev_deg: f64,
    label_a: *const c_char,
    label_b: *const c_char,
    label_c: *const c_char,
    label_d: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if azim_deg.is_infinite() || elev_deg.is_infinite() {
            return Err("quaternary camera angles must be finite or NaN".to_string());
        }
        let mut cfg = QuaternaryConfig::default();
        if !azim_deg.is_nan() {
            cfg.azim_deg = azim_deg;
        }
        if !elev_deg.is_nan() {
            cfg.elev_deg = elev_deg;
        }
        let la = unsafe { cstr_nonempty(label_a, "label_a") }?;
        let lb = unsafe { cstr_nonempty(label_b, "label_b") }?;
        let lc = unsafe { cstr_nonempty(label_c, "label_c") }?;
        let ld = unsafe { cstr_nonempty(label_d, "label_d") }?;
        if let Some(s) = la {
            cfg.labels[0] = s;
        }
        if let Some(s) = lb {
            cfg.labels[1] = s;
        }
        if let Some(s) = lc {
            cfg.labels[2] = s;
        }
        if let Some(s) = ld {
            cfg.labels[3] = s;
        }
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        apply_quaternary_frame(ax, &cfg, &theme);
        Ok(())
    })
}
