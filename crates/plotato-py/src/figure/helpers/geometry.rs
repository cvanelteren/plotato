//! Numeric validation, grid configuration, array extraction, and geometry/layout helpers.

use super::prelude::*;

pub(in crate::figure) fn ensure_positive_finite(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be positive and finite"
        )));
    }
    Ok(())
}

pub(in crate::figure) fn ensure_non_negative_finite(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be non-negative and finite"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::figure) fn build_choropleth_config(
    colormap: Option<&str>,
    vmin: Option<f64>,
    vmax: Option<f64>,
    edgecolor: Option<&str>,
    edgewidth: Option<f64>,
    alpha: Option<f64>,
    missing_color: Option<&str>,
    missing_alpha: Option<f64>,
    zorder: Option<i32>,
    cycle: &ColorCycle,
) -> PyResult<ChoroplethConfig> {
    let mut cfg = ChoroplethConfig::default();
    if let Some(cm) = colormap {
        cfg.colormap = cm.to_string();
    }
    cfg.vmin = vmin;
    cfg.vmax = vmax;
    if let Some(ec) = edgecolor {
        cfg.edgecolor = Some(parse_color_spec(ec, Some(cycle))?);
    }
    if let Some(ew) = edgewidth {
        ensure_non_negative_finite(ew, "edgewidth")?;
        cfg.edgewidth = ew;
    }
    if let Some(a) = alpha {
        if !a.is_finite() {
            return Err(PyValueError::new_err("alpha must be finite"));
        }
        cfg.alpha = a as f32;
    }
    if let Some(mc) = missing_color {
        cfg.missing_color = Some(parse_color_spec(mc, Some(cycle))?);
    }
    if let Some(ma) = missing_alpha {
        if !ma.is_finite() {
            return Err(PyValueError::new_err("missing_alpha must be finite"));
        }
        cfg.missing_alpha = ma as f32;
    }
    if let Some(z) = zorder {
        cfg.zorder = z;
    }
    Ok(cfg)
}

pub(in crate::figure) fn set_projection_center_lon(proj: &mut GeoProjection, clon: f64) {
    match proj {
        GeoProjection::Orthographic { center_lon, .. }
        | GeoProjection::NorthPolarStereo { center_lon }
        | GeoProjection::SouthPolarStereo { center_lon }
        | GeoProjection::KavrayskiyVII { center_lon }
        | GeoProjection::WinkelTripel { center_lon }
        | GeoProjection::NorthPolarAeqd { center_lon }
        | GeoProjection::SouthPolarAeqd { center_lon }
        | GeoProjection::NorthPolarLaea { center_lon }
        | GeoProjection::SouthPolarLaea { center_lon }
        | GeoProjection::NorthPolarGnomonic { center_lon }
        | GeoProjection::SouthPolarGnomonic { center_lon }
        | GeoProjection::LambertConformal { center_lon, .. }
        | GeoProjection::AlbersEqualArea { center_lon, .. }
        | GeoProjection::LambertAzimuthalEqualArea { center_lon, .. }
        | GeoProjection::AzimuthalEquidistant { center_lon, .. }
        | GeoProjection::Stereographic { center_lon, .. }
        | GeoProjection::Gnomonic { center_lon, .. }
        | GeoProjection::TransverseMercator { center_lon, .. }
        | GeoProjection::Miller { center_lon }
        | GeoProjection::EquidistantConic { center_lon, .. }
        | GeoProjection::Geostationary { center_lon, .. }
        | GeoProjection::InterruptedGoodeHomolosine { center_lon }
        | GeoProjection::NearsidePerspective { center_lon, .. }
        | GeoProjection::EckertI { center_lon }
        | GeoProjection::EckertII { center_lon }
        | GeoProjection::EckertIII { center_lon }
        | GeoProjection::EckertV { center_lon }
        | GeoProjection::EckertVI { center_lon }
        | GeoProjection::Cassini { center_lon, .. }
        | GeoProjection::Polyconic { center_lon, .. }
        | GeoProjection::CylindricalEqualArea { center_lon, .. }
        | GeoProjection::Healpix { center_lon }
        | GeoProjection::ObliqueMercator { center_lon, .. }
        | GeoProjection::NaturalEarth { center_lon }
        | GeoProjection::NaturalEarthII { center_lon }
        | GeoProjection::WagnerIV { center_lon }
        | GeoProjection::WagnerVII { center_lon }
        | GeoProjection::Bonne { center_lon, .. } => {
            *center_lon = clon;
        }
        GeoProjection::PlateCarree
        | GeoProjection::Mercator
        | GeoProjection::Robinson
        | GeoProjection::Mollweide
        | GeoProjection::EqualEarth
        | GeoProjection::Hammer
        | GeoProjection::Aitoff
        | GeoProjection::Sinusoidal
        | GeoProjection::EckertIV
        | GeoProjection::RotatedPole { .. }
        | GeoProjection::UTM { .. }
        | GeoProjection::Spilhaus
        | GeoProjection::TwoPointEquidistant { .. } => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::figure) fn configure_figure_grid(
    mut spec: FigureSpec,
    width_ratios: Option<Vec<f64>>,
    height_ratios: Option<Vec<f64>>,
    ref_width_in: Option<f64>,
    ref_aspect: Option<f64>,
    share_x: Option<&Bound<'_, PyAny>>,
    share_y: Option<&Bound<'_, PyAny>>,
    span_x: bool,
    span_y: bool,
    size_in: Option<(f64, f64)>,
    dpi: f64,
    theme_name: Option<&str>,
    align_row_titles: Option<bool>,
    align_labels: Option<bool>,
    outer_pad_pt: Option<f64>,
    inner_pad_pt: Option<f64>,
    panel_pad_pt: Option<f64>,
) -> PyResult<FigureSpec> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(PyValueError::new_err("dpi must be positive and finite"));
    }
    if let Some((w, h)) = size_in
        && (!w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0)
    {
        return Err(PyValueError::new_err(
            "size_in values must be positive and finite",
        ));
    }
    let theme = match theme_name {
        Some(name) => Theme::by_name(name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown theme: {name}")))?,
        None => Theme::ultraplot(),
    };

    let nrows = spec.grid.nrows;
    let ncols = spec.grid.ncols;
    spec.theme = theme.clone();
    spec.grid = GridSpec::new(nrows, ncols, &theme);
    spec.dpi = dpi;
    spec.size_in = size_in;
    spec.grid.span_x = span_x;
    spec.grid.span_y = span_y;

    if let Some(wr) = width_ratios {
        if wr.len() != ncols {
            return Err(PyValueError::new_err(format!(
                "width_ratios length {} != ncols {}",
                wr.len(),
                ncols
            )));
        }
        if wr.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(PyValueError::new_err(
                "width_ratios must be positive and finite",
            ));
        }
        spec.grid.width_ratios = wr;
    }
    if let Some(hr) = height_ratios {
        if hr.len() != nrows {
            return Err(PyValueError::new_err(format!(
                "height_ratios length {} != nrows {}",
                hr.len(),
                nrows
            )));
        }
        if hr.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(PyValueError::new_err(
                "height_ratios must be positive and finite",
            ));
        }
        spec.grid.height_ratios = hr;
    }
    if let Some(rw) = ref_width_in {
        ensure_positive_finite(rw, "ref_width_in")?;
        spec.grid.ref_width_in = rw;
    }
    if let Some(ra) = ref_aspect {
        ensure_positive_finite(ra, "ref_aspect")?;
        spec.grid.ref_aspect = ra;
    }
    if let Some(sx) = share_x {
        spec.grid.share_x = parse_share_mode(sx)?;
    }
    if let Some(sy) = share_y {
        spec.grid.share_y = parse_share_mode(sy)?;
    }
    if let Some(align) = align_row_titles {
        spec.grid.align_row_titles = align;
    }
    if let Some(align) = align_labels {
        spec.grid.align_labels = align;
    }
    if let Some(op) = outer_pad_pt {
        ensure_non_negative_finite(op, "outer_pad_pt")?;
        spec.grid.outer_pad_pt = op;
    }
    if let Some(ip) = inner_pad_pt {
        ensure_non_negative_finite(ip, "inner_pad_pt")?;
        spec.grid.inner_pad_pt = ip;
    }
    if let Some(pp) = panel_pad_pt {
        ensure_non_negative_finite(pp, "panel_pad_pt")?;
        spec.grid.panel_pad_pt = Some(pp);
    }

    spec.validate()
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok(spec)
}

pub(in crate::figure) fn finite_minmax(vals: &[f64]) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if min_v.is_finite() && max_v.is_finite() {
        (min_v, max_v)
    } else {
        (0.0, 1.0)
    }
}

pub(in crate::figure) fn auto_contour_levels(z: &[f64], count: usize) -> Vec<f64> {
    let n = count.max(1);
    let (zmin, zmax) = finite_minmax(z);
    if (zmax - zmin).abs() < 1e-15 {
        return vec![zmin];
    }
    if n == 1 {
        return vec![0.5 * (zmin + zmax)];
    }
    (0..n)
        .map(|i| zmin + (zmax - zmin) * (i as f64) / ((n - 1) as f64))
        .collect()
}

pub(in crate::figure) fn extract_grouped_1d(
    groups_obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<f64>>> {
    let seq = groups_obj
        .cast::<PySequence>()
        .map_err(|_| PyValueError::new_err("groups must be a sequence of 1D arrays"))?;
    let len = seq.len()?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let item = seq.get_item(i)?;
        out.push(extract_1d_f64(&item)?);
    }
    Ok(out)
}

pub(in crate::figure) fn extract_grouped_2d(
    hue_groups_obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<Vec<f64>>>> {
    let seq = hue_groups_obj.cast::<PySequence>().map_err(|_| {
        PyValueError::new_err("hue_groups must be a sequence of per-hue category sample lists")
    })?;
    let len = seq.len()?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let item = seq.get_item(i)?;
        out.push(extract_grouped_1d(&item)?);
    }
    Ok(out)
}

pub(in crate::figure) fn extract_vertex_colors(
    obj: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<Color>> {
    if let Ok(strs) = obj.extract::<Vec<String>>() {
        let mut out = Vec::with_capacity(strs.len());
        for s in &strs {
            out.push(parse_color_spec(s, Some(cycle))?);
        }
        return Ok(out);
    }
    let (flat, nrows, ncols) = extract_2d_f64(obj)?;
    if nrows > 0 && ncols != 3 && ncols != 4 {
        return Err(PyValueError::new_err(format!(
            "vertex_colors 2D array must have 3 or 4 columns, got {ncols}"
        )));
    }
    let mut out = Vec::with_capacity(nrows);
    for chunk in flat.chunks_exact(ncols.max(1)) {
        let r = chunk[0] as f32;
        let g = chunk[1] as f32;
        let b = chunk[2] as f32;
        let a = if ncols == 4 { chunk[3] as f32 } else { 1.0 };
        out.push(Color::rgba(r, g, b, a));
    }
    Ok(out)
}

/// Convert Python scalar or 1D array-like barycentric `(t, l, r)` to Cartesian `(x, y)` via `plotato-core`.
pub fn py_barycentric_to_cartesian(
    py: Python<'_>,
    t: &Bound<'_, PyAny>,
    l: &Bound<'_, PyAny>,
    r: &Bound<'_, PyAny>,
    scale: Option<f64>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    if let (Ok(tf), Ok(lf), Ok(rf)) = (t.extract::<f64>(), l.extract::<f64>(), r.extract::<f64>()) {
        let (x, y) = core_barycentric_to_cartesian(tf, lf, rf, scale);
        return Ok((
            x.into_pyobject(py)?.into_any().unbind(),
            y.into_pyobject(py)?.into_any().unbind(),
        ));
    }

    let t_vec = extract_1d_f64(t).ok();
    let l_vec = extract_1d_f64(l).ok();
    let r_vec = extract_1d_f64(r).ok();
    let len = t_vec
        .as_ref()
        .map(Vec::len)
        .or_else(|| l_vec.as_ref().map(Vec::len))
        .or_else(|| r_vec.as_ref().map(Vec::len))
        .ok_or_else(|| {
            PyValueError::new_err("t, l, r must be scalars or 1D numeric sequences/arrays")
        })?;

    let tv = match t_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(t, len)?,
    };
    let lv = match l_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(l, len)?,
    };
    let rv = match r_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(r, len)?,
    };
    if tv.len() != len || lv.len() != len || rv.len() != len {
        return Err(PyValueError::new_err(format!(
            "barycentric_to_cartesian length mismatch: t={}, l={}, r={}",
            tv.len(),
            lv.len(),
            rv.len()
        )));
    }
    let (xs, ys) = barycentric_to_cartesian_slice(&tv, &lv, &rv, scale);
    Ok((
        PyArray1::from_vec(py, xs).into_any().unbind(),
        PyArray1::from_vec(py, ys).into_any().unbind(),
    ))
}

/// Convert Python scalar or 1D array-like Cartesian `(x, y)` back to barycentric `(t, l, r)` via `plotato-core`.
pub fn py_cartesian_to_barycentric(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    scale: f64,
) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
    if let (Ok(xf), Ok(yf)) = (x.extract::<f64>(), y.extract::<f64>()) {
        let (t, l, r) = core_cartesian_to_barycentric(xf, yf, scale);
        return Ok((
            t.into_pyobject(py)?.into_any().unbind(),
            l.into_pyobject(py)?.into_any().unbind(),
            r.into_pyobject(py)?.into_any().unbind(),
        ));
    }

    let x_vec = extract_1d_f64(x).ok();
    let y_vec = extract_1d_f64(y).ok();
    let len = x_vec
        .as_ref()
        .map(Vec::len)
        .or_else(|| y_vec.as_ref().map(Vec::len))
        .ok_or_else(|| {
            PyValueError::new_err("x and y must be scalars or 1D numeric sequences/arrays")
        })?;

    let xv = match x_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(x, len)?,
    };
    let yv = match y_vec {
        Some(v) => v,
        None => extract_scalar_or_1d_f64(y, len)?,
    };
    if xv.len() != len || yv.len() != len {
        return Err(PyValueError::new_err(format!(
            "cartesian_to_barycentric length mismatch: x={}, y={}",
            xv.len(),
            yv.len()
        )));
    }
    let (ts, ls, rs) = cartesian_to_barycentric_slice(&xv, &yv, scale);
    Ok((
        PyArray1::from_vec(py, ts).into_any().unbind(),
        PyArray1::from_vec(py, ls).into_any().unbind(),
        PyArray1::from_vec(py, rs).into_any().unbind(),
    ))
}

/// Compute deterministic beeswarm offsets via `plotato-core` and return a 1D NumPy `float64` array.
pub fn py_compute_beeswarm_offsets(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    max_width: f64,
    point_radius: f64,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    let offsets = py.detach(|| core_compute_beeswarm_offsets(&vals, max_width, point_radius));
    Ok(PyArray1::from_vec(py, offsets).into_any().unbind())
}

/// Compute deterministic elliptical beeswarm offsets via `plotato-core` and return a 1D NumPy `float64` array.
pub fn py_compute_beeswarm_offsets_elliptical(
    py: Python<'_>,
    values: &Bound<'_, PyAny>,
    half_width: f64,
    rx: f64,
    ry: f64,
    seed: u64,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    let offsets =
        py.detach(|| core_compute_beeswarm_offsets_elliptical(&vals, half_width, rx, ry, seed));
    Ok(PyArray1::from_vec(py, offsets).into_any().unbind())
}

/// Compute dodged center offsets and per-group width via `plotato-core`.
pub fn py_compute_dodged_offsets(n_groups: usize, total_width: f64) -> (Vec<f64>, f64) {
    core_compute_dodged_offsets(n_groups, total_width)
}

/// Compute dodged `[hue_idx][cat_idx]` positions via `plotato-core`.
pub fn py_compute_dodged_positions(
    n_categories: usize,
    n_hues: usize,
    group_width: f64,
) -> Vec<Vec<f64>> {
    core_compute_dodged_positions(n_categories, n_hues, group_width)
}
