//! FFI scientific projections and chemistry/spectroscopy entry points.

use crate::json_parse::*;
use crate::prelude::*;
use crate::*;

pub(crate) fn parse_opt_cycle_color(
    opt_str: Option<String>,
    ax: &AxesSpec,
    theme: &Theme,
) -> Result<Option<Color>, String> {
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    opt_str
        .as_deref()
        .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
        .transpose()
}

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

/// Add depth-sorted 3D scatter points `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`a`, `b`, `c`, `d`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_quaternary_scatter(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    a: *const f64,
    b: *const f64,
    c: *const f64,
    d: *const f64,
    n: usize,
    azim_deg: f64,
    elev_deg: f64,
    color: *const c_char,
    marker_size: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if azim_deg.is_infinite() || elev_deg.is_infinite() || marker_size.is_infinite() {
            return Err("quaternary scatter numeric options must be finite or NaN".to_string());
        }
        let va = unsafe { copy_f64_slice(a, n, "a") }?;
        let vb = unsafe { copy_f64_slice(b, n, "b") }?;
        let vc = unsafe { copy_f64_slice(c, n, "c") }?;
        let vd = unsafe { copy_f64_slice(d, n, "d") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let cfg = QuaternaryScatterConfig {
            azim_deg: if azim_deg.is_nan() {
                DEFAULT_AZIM_DEG
            } else {
                azim_deg
            },
            elev_deg: if elev_deg.is_nan() {
                DEFAULT_ELEV_DEG
            } else {
                elev_deg
            },
            color: parsed_color,
            marker_size: if marker_size.is_nan() || marker_size <= 0.0 {
                36.0
            } else {
                marker_size
            },
            label: lbl_str,
            ..QuaternaryScatterConfig::default()
        };
        apply_quaternary_scatter(ax, &va, &vb, &vc, &vd, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Configure `n` subplots (`axes_ids`) as a broken/split-scale X (`is_y == 0`) or Y (`is_y != 0`)
/// axis over segments `[seg_lo[i], seg_hi[i]]`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null input slice pointer (`axes_ids`, `seg_lo`, `seg_hi`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_configure_broken_axes(
    fig: *mut PlotatoFigure,
    axes_ids: *const u32,
    seg_lo: *const f64,
    seg_hi: *const f64,
    n: usize,
    is_y: i32,
    diagonal_slash_size: f64,
    apply_ratios: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if n == 0 {
            return Err("broken axes require at least 1 segment".to_string());
        }
        if axes_ids.is_null() {
            return Err("null pointer for `axes_ids`".to_string());
        }
        if n > MAX_SUBPLOTS {
            return Err(format!(
                "broken axes count {n} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if !diagonal_slash_size.is_finite() {
            return Err(format!(
                "diagonal_slash_size must be finite, got {diagonal_slash_size}"
            ));
        }
        let ids_raw: Vec<usize> = (0..n)
            .map(|i| unsafe { axes_ids.add(i).read_unaligned() } as usize)
            .collect();
        let los = unsafe { copy_f64_slice(seg_lo, n, "seg_lo") }?;
        let his = unsafe { copy_f64_slice(seg_hi, n, "seg_hi") }?;

        let mut seen = std::collections::HashSet::with_capacity(n);
        let mut temp_axes = Vec::with_capacity(n);
        for &id in &ids_raw {
            if !seen.insert(id) {
                return Err(format!("duplicate axes id {id} in broken axes"));
            }
            let ax = fig
                .spec
                .axes_ref(id)
                .ok_or_else(|| format!("unknown axes index {id}"))?;
            temp_axes.push(ax.clone());
        }
        let segments: Vec<AxisSegment> = los
            .into_iter()
            .zip(his)
            .map(|(lo, hi)| AxisSegment::new(lo, hi))
            .collect();

        let theme = fig.spec.effective_theme();
        if is_y != 0 {
            configure_broken_y_axes(&mut temp_axes, &segments, diagonal_slash_size, &theme);
        } else {
            configure_broken_x_axes(&mut temp_axes, &segments, diagonal_slash_size, &theme);
        }
        for &id in &ids_raw {
            if fig.spec.axes_ref(id).is_none() {
                return Err(format!("unknown axes index {id}"));
            }
        }
        for (&id, updated) in ids_raw.iter().zip(temp_axes) {
            let target = fig
                .spec
                .axes_mut(id)
                .ok_or_else(|| format!("unknown axes index {id}"))?;
            *target = updated;
        }
        if apply_ratios != 0 {
            let ratios = compute_segment_ratios(&segments);
            if is_y != 0 && ratios.len() == fig.spec.grid.nrows {
                fig.spec.grid.height_ratios = ratios;
            } else if is_y == 0 && ratios.len() == fig.spec.grid.ncols {
                fig.spec.grid.width_ratios = ratios;
            }
        }
        Ok(())
    })
}

/// Plot a 1D NMR spectrum `(ppm, intensity)` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`ppm`, `intensity`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_nmr_spectrum(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    ppm: *const f64,
    intensity: *const f64,
    n: usize,
    invert_x: i32,
    auto_pick_peaks: i32,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let p = unsafe { copy_f64_slice(ppm, n, "ppm") }?;
        let y = unsafe { copy_f64_slice(intensity, n, "intensity") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = NmrSpectrumConfig {
            invert_x: invert_x != 0,
            auto_pick_peaks: auto_pick_peaks != 0,
            color: parsed_color,
            label: lbl_str,
            ..NmrSpectrumConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_nmr_spectrum(ax, &p, &y, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot an infrared spectrum `(wavenumber_cm1, response)` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`wavenumber_cm1`, `response`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ir_spectrum(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    wavenumber_cm1: *const f64,
    response: *const f64,
    n: usize,
    transmittance: i32,
    show_bands: i32,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let wn = unsafe { copy_f64_slice(wavenumber_cm1, n, "wavenumber_cm1") }?;
        let resp = unsafe { copy_f64_slice(response, n, "response") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = IrSpectrumConfig {
            mode: if transmittance != 0 {
                IrMode::Transmittance
            } else {
                IrMode::Absorbance
            },
            show_functional_groups: show_bands != 0,
            color: parsed_color,
            label: lbl_str,
            ..IrSpectrumConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_ir_spectrum(ax, &wn, &resp, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a cyclic voltammogram `(potential, current)` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`potential`, `current`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_cyclic_voltammetry(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    potential: *const f64,
    current: *const f64,
    n: usize,
    iupac: i32,
    detect_peaks: i32,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let pot = unsafe { copy_f64_slice(potential, n, "potential") }?;
        let cur = unsafe { copy_f64_slice(current, n, "current") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = CyclicVoltammetryConfig {
            convention: if iupac != 0 {
                CvConvention::Iupac
            } else {
                CvConvention::Us
            },
            annotate_peaks: detect_peaks != 0,
            show_e_half: detect_peaks != 0,
            color: parsed_color,
            label: lbl_str,
            ..CyclicVoltammetryConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_cyclic_voltammetry(ax, &pot, &cur, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot an EIS Nyquist impedance curve `(z_real, z_imag)` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`z_real`, `z_imag`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_nyquist(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    z_real: *const f64,
    z_imag: *const f64,
    n: usize,
    fit_randles: i32,
    color: *const c_char,
    marker_size: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if marker_size.is_infinite() {
            return Err("marker_size must be finite or NaN".to_string());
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
        let mut cfg = NyquistConfig {
            fit_randles: fit_randles != 0,
            color: parsed_color,
            label: lbl_str,
            ..NyquistConfig::default()
        };
        if !marker_size.is_nan() && marker_size > 0.0 {
            cfg.markersize = marker_size;
        }
        apply_nyquist(ax, &zr, &zi, None, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot an Arrhenius kinetics regression `(temperatures_k, rate_constants)` on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`color`, `label`) must point to a valid NUL-terminated UTF-8 string.
/// - Any non-null input slice pointer (`temperatures_k`, `rate_constants`) must point to readable memory covering its corresponding length/dimension count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_arrhenius(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    temperatures_k: *const f64,
    rate_constants: *const f64,
    n: usize,
    log10_mode: i32,
    show_confidence_band: i32,
    show_celsius_top: i32,
    color: *const c_char,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let tk = unsafe { copy_f64_slice(temperatures_k, n, "temperatures_k") }?;
        let k = unsafe { copy_f64_slice(rate_constants, n, "rate_constants") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let cfg = ArrheniusConfig {
            mode: if log10_mode != 0 {
                ArrheniusMode::ArrheniusLog10
            } else {
                ArrheniusMode::ArrheniusLn
            },
            show_confidence_band: show_confidence_band != 0,
            show_top_celsius_axis: show_celsius_top != 0,
            color: parsed_color,
            data_label: lbl_str,
            ..ArrheniusConfig::default()
        };
        apply_arrhenius(ax, &tk, &k, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a binary isothermal tie-line with lever-rule phase brackets on `ax_idx`.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`alpha_name`, `beta_name`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_tie_line(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x_alpha: f64,
    x_beta: f64,
    temperature: f64,
    x0: f64,
    alpha_name: *const c_char,
    beta_name: *const c_char,
    show_brackets: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        let a_opt = unsafe { cstr_nonempty(alpha_name, "alpha_name") }?;
        let b_opt = unsafe { cstr_nonempty(beta_name, "beta_name") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = TieLineConfig {
            show_brackets: show_brackets != 0,
            ..TieLineConfig::default()
        };
        if let Some(s) = a_opt {
            cfg.alpha_phase_name = s;
        }
        if let Some(s) = b_opt {
            cfg.beta_phase_name = s;
        }
        apply_tie_line(ax, x_alpha, x_beta, temperature, x0, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Render a built-in 2D skeletal chemical structure (`"water"`, `"benzene"`, `"caffeine"`,
/// or `"aspirin"`) onto `ax_idx`. Pass `width <= 0.0` or `NaN` for direct full-axes layout.
///
/// # Safety
/// - `fig` must be a valid, uniquely borrowed handle returned by `plotato_figure_new` (or null, in which case an error is reported).
/// - Any non-null C string pointer (`name`) must point to a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_molecule2d_preset(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    name: *const c_char,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { with_fig_mut(fig) }?;
        if x.is_infinite() || y.is_infinite() || width.is_infinite() || height.is_infinite() {
            return Err("molecule2d box coordinates must be finite or NaN".to_string());
        }
        let mol_name = unsafe { cstr_nonempty(name, "name") }?
            .ok_or_else(|| "molecule name must be non-null and non-empty".to_string())?;
        let mol = match mol_name.trim().to_ascii_lowercase().as_str() {
            "water" | "h2o" => Molecule2D::water(),
            "benzene" | "c6h6" => Molecule2D::benzene(),
            "caffeine" => Molecule2D::caffeine(),
            "aspirin" => Molecule2D::aspirin(),
            other => {
                return Err(format!(
                    "unknown molecule2d preset: {other} (expected water, benzene, caffeine, or aspirin)"
                ));
            }
        };
        let placement = if !x.is_nan()
            && !y.is_nan()
            && !width.is_nan()
            && !height.is_nan()
            && width > 0.0
            && height > 0.0
        {
            MoleculePlacement::DataBox {
                x,
                y,
                width,
                height,
            }
        } else {
            MoleculePlacement::Direct
        };
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = Molecule2DConfig {
            placement,
            show_title: true,
            ..Molecule2DConfig::default()
        };
        apply_molecule2d(ax, &mol, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Scientific Projections (remaining 5)
// ---------------------------------------------------------------------------

mod extra;
pub use extra::*;
