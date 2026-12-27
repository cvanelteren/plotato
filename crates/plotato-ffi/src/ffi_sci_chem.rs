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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_geo(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    projection: *const c_char,
    center_lon: f64,
    center_lat: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stereonet_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    kind: *const c_char,
    grid_spacing_deg: f64,
    show_cardinals: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_smith_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    show_admittance: i32,
    show_vswr_circles: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_poincare_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    show_rings: i32,
    tiling_p: u32,
    tiling_q: u32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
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

/// Project a stereonet small circle around `(trend_deg, plunge_deg)` with half-angle
/// `half_angle_deg` onto `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stereonet_small_circle(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    trend_deg: f64,
    plunge_deg: f64,
    half_angle_deg: f64,
    kind: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !trend_deg.is_finite() || !plunge_deg.is_finite() || !half_angle_deg.is_finite() {
            return Err("trend_deg, plunge_deg, and half_angle_deg must be finite".to_string());
        }
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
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
        apply_stereonet_small_circle(ax, trend_deg, plunge_deg, half_angle_deg, &cfg, &theme);
        Ok(())
    })
}

/// Draw a cubic EBSD Inverse Pole Figure (IPF) standard triangle `[001]-[101]-[111]` on `ax_idx`.
/// `dirs_xyz` is a flat array of length `3 * n` (`[x0, y0, z0, ...]`). `labels` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ipf_triangle(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    dirs_xyz: *const f64,
    n: usize,
    kind: *const c_char,
    show_grid: i32,
    color_by_ipf: i32,
    color: *const c_char,
    marker_size: f64,
    labels: *const *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if marker_size.is_infinite() {
            return Err("marker_size must be finite or NaN".to_string());
        }
        let total = n
            .checked_mul(3)
            .ok_or_else(|| "ipf_triangle directions length overflow".to_string())?;
        let flat = unsafe { copy_f64_slice(dirs_xyz, total, "dirs_xyz") }?;
        let dirs: Vec<[f64; 3]> = flat.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        let kind_str =
            unsafe { cstr_nonempty(kind, "kind") }?.unwrap_or_else(|| "wulff".to_string());
        let parsed_kind = StereonetKind::from_name(&kind_str).map_err(|e| e.to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let dir_labels = if labels.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels, n, "labels") }?)
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = IpfTriangleConfig {
            kind: parsed_kind,
            show_grid: show_grid != 0,
            color_by_ipf: color_by_ipf != 0,
            color: parsed_color,
            direction_labels: dir_labels,
            ..IpfTriangleConfig::default()
        };
        if !marker_size.is_nan() && marker_size > 0.0 {
            cfg.markersize = marker_size;
        }
        apply_ipf_triangle(ax, &dirs, &cfg, &theme);
        Ok(())
    })
}

/// Plot hyperbolic geodesic arcs between point pairs in the Poincare unit disk on `ax_idx`.
/// `edges_xy` is a flat array of length `4 * n_edges` (`[x0, y0, x1, y1, ...]`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_poincare_geodesics(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    edges_xy: *const f64,
    n_edges: usize,
    color: *const c_char,
    linewidth: f64,
    alpha: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let parsed_alpha = parse_opt_alpha(alpha, 0.82)?;
        let total = n_edges
            .checked_mul(4)
            .ok_or_else(|| "poincare_geodesics edges length overflow".to_string())?;
        let flat = unsafe { copy_f64_slice(edges_xy, total, "edges_xy") }?;
        let edges: Vec<([f64; 2], [f64; 2])> = flat
            .chunks_exact(4)
            .map(|c| ([c[0], c[1]], [c[2], c[3]]))
            .collect();
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = PoincareGeodesicConfig {
            color: parsed_color,
            alpha: parsed_alpha,
            label: lbl_str,
            ..PoincareGeodesicConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_poincare_geodesics(ax, &edges, &cfg, &theme);
        Ok(())
    })
}

/// Plot nodes `(x, y)` and optional labels in the Poincare unit disk on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_poincare_nodes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    labels: *const *const c_char,
    color: *const c_char,
    marker_size: f64,
    scale_by_conformal: i32,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if marker_size.is_infinite() {
            return Err("marker_size must be finite or NaN".to_string());
        }
        let vx = unsafe { copy_f64_slice(x, n, "x") }?;
        let vy = unsafe { copy_f64_slice(y, n, "y") }?;
        let nodes: Vec<[f64; 2]> = vx.into_iter().zip(vy).map(|(a, b)| [a, b]).collect();
        let node_labels = if labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let mut cfg = PoincareNodesConfig {
            color: parsed_color,
            scale_by_conformal_factor: scale_by_conformal != 0,
            show_labels: !node_labels.is_empty(),
            label: lbl_str,
            ..PoincareNodesConfig::default()
        };
        if !marker_size.is_nan() && marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }
        apply_poincare_nodes(ax, &nodes, &node_labels, &cfg, &theme);
        Ok(())
    })
}

/// Plot a projected 3D path `(a, b, c, d)` inside a quaternary tetrahedron on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_quaternary_line(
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
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if azim_deg.is_infinite() || elev_deg.is_infinite() || linewidth.is_infinite() {
            return Err("quaternary line numeric options must be finite or NaN".to_string());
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
        let cfg = QuaternaryLineConfig {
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
            linewidth: if linewidth.is_nan() || linewidth <= 0.0 {
                1.5
            } else {
                linewidth
            },
            label: lbl_str,
            ..QuaternaryLineConfig::default()
        };
        apply_quaternary_line(ax, &va, &vb, &vc, &vd, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Chemistry & Spectroscopy (remaining 4)
// ---------------------------------------------------------------------------

/// Plot a reaction coordinate / Jablonski energy-level diagram from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_energy_diagram(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let parse_state = |sv: &mini_json::Value| -> Result<EnergyState, String> {
            let label = sv
                .get("label")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let energy = sv
                .get("energy")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "energy_diagram state missing numeric `energy`".to_string())?;
            let position = sv.get("position").and_then(|v| v.as_f64());
            let color = json_opt_color(sv.get("color"), ax, &theme)?;
            let sublabel = sv
                .get("sublabel")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let is_transition_state = sv
                .get("is_transition_state")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            Ok(EnergyState {
                label,
                energy,
                position,
                color,
                sublabel,
                is_transition_state,
            })
        };

        let mut pathways = Vec::new();
        if let Some(p_arr) = root.get("pathways").and_then(|v| v.as_array()) {
            for pv in p_arr {
                let s_arr = pv
                    .get("states")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "energy_diagram pathway missing `states` array".to_string())?;
                let mut states = Vec::with_capacity(s_arr.len());
                for sv in s_arr {
                    states.push(parse_state(sv)?);
                }
                let name = pv
                    .get("name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let color = json_opt_color(pv.get("color"), ax, &theme)?;
                let linestyle = match pv.get("linestyle").and_then(|v| v.as_str()) {
                    Some(ls) if !ls.is_empty() => LineStyle::from_str_spec(ls)
                        .ok_or_else(|| format!("unknown linestyle: {ls}"))?,
                    _ => LineStyle::Dashed,
                };
                pathways.push(EnergyPathway {
                    name,
                    states,
                    color,
                    linestyle,
                });
            }
        } else if let Some(s_arr) = root.get("states").and_then(|v| v.as_array()) {
            let mut states = Vec::with_capacity(s_arr.len());
            for sv in s_arr {
                states.push(parse_state(sv)?);
            }
            pathways.push(EnergyPathway {
                name: None,
                states,
                color: None,
                linestyle: LineStyle::Dashed,
            });
        } else {
            return Err("energy_diagram JSON must contain `pathways` or `states`".to_string());
        }

        let mut cfg = EnergyDiagramConfig::default();
        if let Some(cs) = root.get("connector_style").and_then(|v| v.as_str()) {
            cfg.connector_style = ConnectorStyle::from_name(cs).map_err(|e| e.to_string())?;
        }
        if let Some(lw) = root.get("level_width").and_then(|v| v.as_f64())
            && lw > 0.0
        {
            cfg.level_width = lw;
        }
        if let Some(b) = root.get("show_values").and_then(|v| v.as_bool()) {
            cfg.show_values = b;
        }
        if let Some(b) = root.get("show_labels").and_then(|v| v.as_bool()) {
            cfg.show_labels = b;
        }
        if let Some(b) = root.get("show_zero_line").and_then(|v| v.as_bool()) {
            cfg.show_zero_line = b;
        }
        if let Some(b) = root.get("show_legend").and_then(|v| v.as_bool()) {
            cfg.show_legend = b;
        }
        if let Some(u) = root.get("units") {
            if u.is_null() {
                cfg.units = None;
            } else if let Some(s) = u.as_str() {
                cfg.units = if s.is_empty() {
                    None
                } else {
                    Some(s.to_string())
                };
            }
        }
        if let Some(el) = root.get("energy_label").and_then(|v| v.as_str())
            && !el.is_empty()
        {
            cfg.energy_label = el.to_string();
        }
        if let Some(es) = root.get("energy_symbol").and_then(|v| v.as_str())
            && !es.is_empty()
        {
            cfg.energy_symbol = es.to_string();
        }
        if let Some(b_arr) = root.get("brackets").and_then(|v| v.as_array()) {
            for bv in b_arr {
                let from_state = bv
                    .get("from_state")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| "energy_diagram bracket missing `from_state`".to_string())?;
                let to_state = bv
                    .get("to_state")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| "energy_diagram bracket missing `to_state`".to_string())?;
                let pathway = bv.get("pathway").and_then(|v| v.as_usize()).unwrap_or(0);
                let label = bv
                    .get("label")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let x_offset = bv.get("x_offset").and_then(|v| v.as_f64()).unwrap_or(0.0);
                cfg.brackets.push(EnergyBracket {
                    from_state,
                    to_state,
                    pathway,
                    label,
                    x_offset,
                });
            }
        }

        apply_energy_diagram(ax, &pathways, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a head-to-tail mass-spectrometry mirror plot on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ms_mirror(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    query_mz: *const f64,
    query_int: *const f64,
    n_query: usize,
    ref_mz: *const f64,
    ref_int: *const f64,
    n_ref: usize,
    mz_tolerance: f64,
    show_cosine_badge: i32,
    show_peak_labels: i32,
    query_label: *const c_char,
    ref_label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if mz_tolerance.is_infinite() {
            return Err("mz_tolerance must be finite or NaN".to_string());
        }
        let qmz = unsafe { copy_f64_slice(query_mz, n_query, "query_mz") }?;
        let qi = unsafe { copy_f64_slice(query_int, n_query, "query_int") }?;
        let rmz = unsafe { copy_f64_slice(ref_mz, n_ref, "ref_mz") }?;
        let ri = unsafe { copy_f64_slice(ref_int, n_ref, "ref_int") }?;
        let qlbl = unsafe { cstr_nonempty(query_label, "query_label") }?;
        let rlbl = unsafe { cstr_nonempty(ref_label, "ref_label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = MsMirrorConfig {
            show_cosine_badge: show_cosine_badge != 0,
            show_peak_labels: show_peak_labels != 0,
            query_label: qlbl,
            ref_label: rlbl,
            ..MsMirrorConfig::default()
        };
        if !mz_tolerance.is_nan() && mz_tolerance > 0.0 {
            cfg.mz_tolerance = mz_tolerance;
        }
        apply_ms_mirror(ax, &qmz, &qi, &rmz, &ri, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot EIS Bode magnitude (`|Z|` vs frequency) on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bode_magnitude(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    frequencies: *const f64,
    z_real: *const f64,
    z_imag: *const f64,
    n: usize,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let freqs = unsafe { copy_f64_slice(frequencies, n, "frequencies") }?;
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
        let mut cfg = BodeConfig {
            color: parsed_color,
            label: lbl_str,
            ..BodeConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_bode_magnitude(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot EIS Bode phase angle (`phase` vs frequency) on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bode_phase(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    frequencies: *const f64,
    z_real: *const f64,
    z_imag: *const f64,
    n: usize,
    negate_phase: i32,
    show_45deg_line: i32,
    color: *const c_char,
    linewidth: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let freqs = unsafe { copy_f64_slice(frequencies, n, "frequencies") }?;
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
        let mut cfg = BodeConfig {
            color: parsed_color,
            label: lbl_str,
            negate_phase: negate_phase != 0,
            show_45deg_line: show_45deg_line != 0,
            ..BodeConfig::default()
        };
        if !linewidth.is_nan() && linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_bode_phase(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

#[cfg(test)]
mod broken_axes_tests {
    use super::*;
    use crate::{plotato_figure_free, plotato_figure_new, plotato_last_error};
    use std::ffi::CStr;

    fn last_error_string() -> String {
        let ptr = plotato_last_error();
        if ptr.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(ptr) }
                .to_string_lossy()
                .into_owned()
        }
    }

    #[test]
    fn broken_axes_rejects_duplicate_and_unknown_ids_without_partial_mutation() {
        let fig = plotato_figure_new(1, 2, 8.0, 3.0, 96.0);
        assert!(!fig.is_null());

        let before_json = unsafe { &*fig }
            .spec
            .to_json()
            .expect("serialize figure before broken axes");

        // Valid ID followed by unknown ID must fail and leave figure completely unmodified
        let unknown_ids = [0_u32, 99_u32];
        let seg_lo = [0.0, 90.0];
        let seg_hi = [10.0, 100.0];
        let rc_unknown = unsafe {
            plotato_configure_broken_axes(
                fig,
                unknown_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        };
        assert_eq!(rc_unknown, -1);
        assert!(last_error_string().contains("unknown axes index 99"));
        let after_unknown_json = unsafe { &*fig }.spec.to_json().unwrap();
        assert_eq!(before_json, after_unknown_json);

        // Duplicate IDs must fail and leave figure completely unmodified
        let dup_ids = [0_u32, 0_u32];
        let rc_dup = unsafe {
            plotato_configure_broken_axes(
                fig,
                dup_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        };
        assert_eq!(rc_dup, -1);
        assert!(last_error_string().contains("duplicate axes id 0 in broken axes"));
        let after_dup_json = unsafe { &*fig }.spec.to_json().unwrap();
        assert_eq!(before_json, after_dup_json);

        // Valid distinct IDs succeed and apply segment limits and width ratios
        let valid_ids = [0_u32, 1_u32];
        let rc_ok = unsafe {
            plotato_configure_broken_axes(
                fig,
                valid_ids.as_ptr(),
                seg_lo.as_ptr(),
                seg_hi.as_ptr(),
                2,
                0,
                8.0,
                1,
            )
        };
        assert_eq!(rc_ok, 0);
        let spec = &unsafe { &*fig }.spec;
        assert_eq!(spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(spec.axes[1].config.xlim, Some((90.0, 100.0)));
        assert_eq!(spec.grid.width_ratios.len(), 2);

        unsafe { plotato_figure_free(fig) };
    }
}
