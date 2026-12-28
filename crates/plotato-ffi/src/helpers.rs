//! Internal FFI slice marshaling, option parsing, and spec inspection helpers.

use std::borrow::Cow;

use crate::prelude::*;
use crate::{MAX_CSTR_ARRAY_LEN, MAX_F64_SLICE_LEN};

/// Borrow `n` `usize` lengths with zero heap allocation when aligned, or copy when unaligned.
pub(crate) unsafe fn borrow_usize_slice<'a>(
    ptr: *const usize,
    n: usize,
    max_len: usize,
    name: &str,
) -> Result<Cow<'a, [usize]>, String> {
    if n == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > max_len {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum ({max_len})"
        ));
    }
    if ptr.is_aligned() {
        Ok(Cow::Borrowed(unsafe { slice::from_raw_parts(ptr, n) }))
    } else {
        Ok(Cow::Owned(unsafe {
            copy_usize_slice(ptr, n, max_len, name)
        }?))
    }
}

/// Borrow `n` `f64` values with zero heap allocation when aligned, or copy when unaligned.
pub(crate) unsafe fn borrow_f64_slice<'a>(
    ptr: *const f64,
    n: usize,
    name: &str,
) -> Result<Cow<'a, [f64]>, String> {
    if n == 0 {
        return Ok(Cow::Borrowed(&[]));
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > MAX_F64_SLICE_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum addressable f64 slice length ({MAX_F64_SLICE_LEN})"
        ));
    }
    if ptr.is_aligned() {
        Ok(Cow::Borrowed(unsafe { slice::from_raw_parts(ptr, n) }))
    } else {
        Ok(Cow::Owned(unsafe { copy_f64_slice(ptr, n, name) }?))
    }
}

/// Borrow an optional NUL-terminated C string as `&str` without allocating.
pub(crate) unsafe fn cstr_optional_ref<'a>(
    ptr: *const c_char,
    name: &str,
) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 in `{name}`: {e}"))?;
    Ok(Some(s))
}

/// Borrow an optional non-empty NUL-terminated C string as `&str` without allocating.
pub(crate) unsafe fn cstr_nonempty_ref<'a>(
    ptr: *const c_char,
    name: &str,
) -> Result<Option<&'a str>, String> {
    Ok(unsafe { cstr_optional_ref(ptr, name) }?.filter(|s| !s.is_empty()))
}

/// Copy `n` `usize` lengths from a foreign pointer into an owned `Vec<usize>`.
pub(crate) unsafe fn copy_usize_slice(
    ptr: *const usize,
    n: usize,
    max_len: usize,
    name: &str,
) -> Result<Vec<usize>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > max_len {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum ({max_len})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} lengths for `{name}`"))?;
    if ptr.is_aligned() {
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    } else {
        for i in 0..n {
            out.push(unsafe { ptr.add(i).read_unaligned() });
        }
    }
    Ok(out)
}

/// Copy `n` `i32` values from a foreign pointer into an owned `Vec<i32>`.
pub(crate) unsafe fn copy_i32_slice(
    ptr: *const i32,
    n: usize,
    name: &str,
) -> Result<Vec<i32>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > MAX_F64_SLICE_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum ({MAX_F64_SLICE_LEN})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} i32 values for `{name}`"))?;
    if ptr.is_aligned() {
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    } else {
        for i in 0..n {
            out.push(unsafe { ptr.add(i).read_unaligned() });
        }
    }
    Ok(out)
}

/// Copy `n` optional C string pointers into owned UTF-8 `String`s (NULL entries become `""`).
pub(crate) unsafe fn copy_cstr_array(
    ptr: *const *const c_char,
    n: usize,
    name: &str,
) -> Result<Vec<String>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if n > MAX_CSTR_ARRAY_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum addressable string array length ({MAX_CSTR_ARRAY_LEN})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} strings for `{name}`"))?;
    if ptr.is_null() {
        out.resize_with(n, String::new);
        return Ok(out);
    }
    for i in 0..n {
        let elem = unsafe { ptr.add(i).read_unaligned() };
        let s = unsafe { cstr_optional(elem, name) }?.unwrap_or_default();
        out.push(s);
    }
    Ok(out)
}

/// Convert an optional NUL-terminated C string pointer into an owned UTF-8 `String`.
///
/// # Safety
/// If `ptr` is non-null, it must point to a valid NUL-terminated C string readable
/// for the duration of this call.
pub(crate) unsafe fn cstr_optional(
    ptr: *const c_char,
    name: &str,
) -> Result<Option<String>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|e| format!("invalid UTF-8 in `{name}`: {e}"))?;
    Ok(Some(s.to_owned()))
}

/// Convert an optional NUL-terminated C string pointer into an owned non-empty UTF-8 `String`.
///
/// # Safety
/// If `ptr` is non-null, it must point to a valid NUL-terminated C string readable
/// for the duration of this call.
pub(crate) unsafe fn cstr_nonempty(
    ptr: *const c_char,
    name: &str,
) -> Result<Option<String>, String> {
    Ok(unsafe { cstr_optional(ptr, name) }?.filter(|s| !s.is_empty()))
}

/// Copy `n` `f64` values from a foreign pointer into an owned `Vec<f64>`.
///
/// Unaligned pointers are read safely via `ptr::read_unaligned`.
///
/// # Safety
/// When `n > 0`, `ptr` must be valid for reads of `n * std::mem::size_of::<f64>()` bytes
/// for the duration of this call.
pub(crate) unsafe fn copy_f64_slice(
    ptr: *const f64,
    n: usize,
    name: &str,
) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        return Err(format!("null pointer for `{name}` with length {n}"));
    }
    if n > MAX_F64_SLICE_LEN {
        return Err(format!(
            "length {n} for `{name}` exceeds maximum addressable f64 slice length ({MAX_F64_SLICE_LEN})"
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| format!("failed to allocate {n} f64 values for `{name}`"))?;
    if ptr.is_aligned() {
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    } else {
        for i in 0..n {
            out.push(unsafe { ptr.add(i).read_unaligned() });
        }
    }
    Ok(out)
}

pub(crate) fn parse_side(s: &str) -> Result<Side, String> {
    Side::from_name(s).ok_or_else(|| format!("unknown colorbar side: {s}"))
}

pub(crate) fn parse_theme_name(name: &str) -> Result<Theme, String> {
    if let Some(theme) = Theme::by_name(name) {
        return Ok(theme);
    }
    match name.trim().to_ascii_lowercase().as_str() {
        "light" => Ok(Theme::ultraplot()),
        "paper" => Ok(Theme::publication()),
        "presentation" | "talk" | "slides" => {
            let mut t = Theme::ultraplot();
            t.name = "presentation".to_string();
            t.font_size = 13.0;
            t.title_size = 15.0;
            t.label_size = 13.0;
            t.tick_label_size = 11.5;
            t.suptitle_size = 16.0;
            t.legend_fontsize = 11.5;
            t.axes_linewidth = 1.0;
            t.line_width = 2.2;
            t.marker_size = 8.0;
            Ok(t)
        }
        _ => Err(format!("unknown theme: {name}")),
    }
}

pub(crate) fn parse_scale_name(name: &str) -> Result<ScaleKind, String> {
    ScaleKind::from_name(name).ok_or_else(|| format!("unknown scale kind: {name}"))
}

pub(crate) fn parse_step_mode(s: &str) -> Result<StepMode, String> {
    StepMode::from_name(s).ok_or_else(|| format!("unknown step mode: {s}"))
}

pub(crate) fn parse_interpolation(s: &str) -> Result<Interpolation, String> {
    Interpolation::from_name(s).ok_or_else(|| format!("unknown interpolation: {s}"))
}

pub(crate) fn parse_contour_extend(s: &str) -> Result<ColorbarExtend, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "neither" => Ok(ColorbarExtend::Neither),
        "min" => Ok(ColorbarExtend::Min),
        "max" => Ok(ColorbarExtend::Max),
        "both" => Ok(ColorbarExtend::Both),
        _ => Err(format!("unknown contour extend: {s}")),
    }
}

pub(crate) fn parse_opt_alpha(alpha: f64, default_alpha: f32) -> Result<f32, String> {
    if alpha.is_infinite() {
        return Err(format!("alpha must be finite or NaN, got {alpha}"));
    }
    if alpha.is_nan() || alpha <= 0.0 {
        Ok(default_alpha)
    } else {
        Ok((alpha as f32).clamp(0.0, 1.0))
    }
}

pub(crate) fn finite_minmax(vals: &[f64]) -> Option<(f64, f64)> {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            if v < lo {
                lo = v;
            }
            if v > hi {
                hi = v;
            }
        }
    }
    (lo.is_finite() && hi.is_finite()).then_some((lo, hi))
}

pub(crate) fn auto_contour_levels(z: &[f64], count: usize) -> Vec<f64> {
    let n = count.max(1);
    let (zmin, zmax) = finite_minmax(z).unwrap_or((0.0, 1.0));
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

pub(crate) type OptionalAxesBounds = (Option<(f64, f64)>, Option<(f64, f64)>);
pub(crate) fn axes_data_bounds(ax: &AxesSpec) -> OptionalAxesBounds {
    let mut xmin = f64::INFINITY;
    let mut xmax = f64::NEG_INFINITY;
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let mut push_x = |v: f64| {
        if v.is_finite() {
            xmin = xmin.min(v);
            xmax = xmax.max(v);
        }
    };
    let mut push_y = |v: f64| {
        if v.is_finite() {
            ymin = ymin.min(v);
            ymax = ymax.max(v);
        }
    };
    for s in &ax.series {
        match s {
            SeriesSpec::Line { x, y, .. }
            | SeriesSpec::Scatter { x, y, .. }
            | SeriesSpec::Quiver { x, y, .. }
            | SeriesSpec::HexBin { x, y, .. }
            | SeriesSpec::Stem { x, y, .. }
            | SeriesSpec::Barbs { x, y, .. }
            | SeriesSpec::TriColor { x, y, .. }
            | SeriesSpec::TriContour { x, y, .. }
            | SeriesSpec::ErrorBar { x, y, .. } => {
                for &v in x {
                    push_x(v);
                }
                for &v in y {
                    push_y(v);
                }
            }
            SeriesSpec::FillBetween { x, y1, y2, .. } => {
                for &v in x {
                    push_x(v);
                }
                for &v in y1 {
                    push_y(v);
                }
                for &v in y2 {
                    push_y(v);
                }
            }
            SeriesSpec::Bar {
                positions,
                heights,
                horizontal,
                ..
            } => {
                if *horizontal {
                    for &v in heights {
                        push_x(v);
                    }
                    for &v in positions {
                        push_y(v);
                    }
                } else {
                    for &v in positions {
                        push_x(v);
                    }
                    for &v in heights {
                        push_y(v);
                    }
                }
            }
            SeriesSpec::Histogram {
                values, horizontal, ..
            } => {
                for &v in values {
                    if *horizontal {
                        push_y(v);
                    } else {
                        push_x(v);
                    }
                }
            }
            SeriesSpec::Image {
                nrows,
                ncols,
                extent,
                ..
            } => {
                let [x0, x1, y0, y1] = extent.unwrap_or([0.0, *ncols as f64, 0.0, *nrows as f64]);
                push_x(x0);
                push_x(x1);
                push_y(y0);
                push_y(y1);
            }
            SeriesSpec::GeoRaster {
                x_bounds, y_bounds, ..
            } => {
                push_x(x_bounds.0);
                push_x(x_bounds.1);
                push_y(y_bounds.0);
                push_y(y_bounds.1);
            }
            SeriesSpec::Contour { x, y, .. } | SeriesSpec::StreamPlot { x, y, .. } => {
                for &v in x {
                    push_x(v);
                }
                for &v in y {
                    push_y(v);
                }
            }
            SeriesSpec::QuadMesh {
                x_edges, y_edges, ..
            } => {
                for &v in x_edges {
                    push_x(v);
                }
                for &v in y_edges {
                    push_y(v);
                }
            }
            SeriesSpec::GeoMesh { lons, lats, .. } => {
                for &v in lons {
                    push_x(v);
                }
                for &v in lats {
                    push_y(v);
                }
            }
            _ => {}
        }
    }
    let xb = (xmin.is_finite() && xmax.is_finite()).then_some((xmin, xmax));
    let yb = (ymin.is_finite() && ymax.is_finite()).then_some((ymin, ymax));
    (xb, yb)
}

pub(crate) fn extract_series_mappable(
    series: &SeriesSpec,
    default_cmap: &str,
) -> Option<(String, f64, f64, ColorbarExtend)> {
    match series {
        SeriesSpec::Image {
            data,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let (dmin, dmax) = finite_minmax(data).unwrap_or((0.0, 1.0));
            Some((
                colormap.clone(),
                vmin.unwrap_or(dmin),
                vmax.unwrap_or(dmax),
                ColorbarExtend::Neither,
            ))
        }
        SeriesSpec::GeoRaster {
            values,
            rgba,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            if rgba.is_some() {
                None
            } else {
                let (dmin, dmax) = finite_minmax(values).unwrap_or((0.0, 1.0));
                Some((
                    colormap.clone(),
                    vmin.unwrap_or(dmin),
                    vmax.unwrap_or(dmax),
                    ColorbarExtend::Neither,
                ))
            }
        }
        SeriesSpec::QuadMesh {
            z,
            colormap,
            vmin,
            vmax,
            ..
        }
        | SeriesSpec::GeoMesh {
            values: z,
            colormap,
            vmin,
            vmax,
            ..
        }
        | SeriesSpec::Surface3D {
            z,
            colormap,
            vmin,
            vmax,
            ..
        }
        | SeriesSpec::TriColor {
            z,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let (dmin, dmax) = finite_minmax(z).unwrap_or((0.0, 1.0));
            Some((
                colormap.clone(),
                vmin.unwrap_or(dmin),
                vmax.unwrap_or(dmax),
                ColorbarExtend::Neither,
            ))
        }
        SeriesSpec::Contour {
            z,
            levels,
            extend,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let (dmin, dmax) = finite_minmax(levels)
                .filter(|(a, b)| (b - a).abs() > 0.0)
                .or_else(|| finite_minmax(z))
                .unwrap_or((0.0, 1.0));
            Some((
                colormap.clone(),
                vmin.unwrap_or(dmin),
                vmax.unwrap_or(dmax),
                *extend,
            ))
        }
        SeriesSpec::TriContour {
            z,
            levels,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let (dmin, dmax) = finite_minmax(levels)
                .filter(|(a, b)| (b - a).abs() > 0.0)
                .or_else(|| finite_minmax(z))
                .unwrap_or((0.0, 1.0));
            Some((
                colormap.clone(),
                vmin.unwrap_or(dmin),
                vmax.unwrap_or(dmax),
                ColorbarExtend::Neither,
            ))
        }
        SeriesSpec::Scatter {
            c_values: Some(cv),
            colormap,
            vmin,
            vmax,
            ..
        }
        | SeriesSpec::Scatter3D {
            c_values: Some(cv),
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let (dmin, dmax) = finite_minmax(cv).unwrap_or((0.0, 1.0));
            let cmap = colormap.clone().unwrap_or_else(|| default_cmap.to_string());
            Some((
                cmap,
                vmin.unwrap_or(dmin),
                vmax.unwrap_or(dmax),
                ColorbarExtend::Neither,
            ))
        }
        SeriesSpec::HexBin {
            x,
            y,
            gridsize,
            colormap,
            vmin,
            vmax,
            ..
        } => {
            let (dmin, dmax) = if vmin.is_some() && vmax.is_some() {
                (0.0, 1.0)
            } else {
                let cells = compute_hexbin(x, y, *gridsize);
                let max_count = cells.iter().map(|c| c.count).max().unwrap_or(1) as f64;
                (0.0, max_count.max(1.0))
            };
            Some((
                colormap.clone(),
                vmin.unwrap_or(dmin),
                vmax.unwrap_or(dmax),
                ColorbarExtend::Neither,
            ))
        }
        SeriesSpec::StreamPlot {
            u,
            v,
            colormap: Some(cm),
            ..
        } => {
            let speeds: Vec<f64> = u
                .iter()
                .zip(v.iter())
                .map(|(ui, vi)| ui.hypot(*vi))
                .collect();
            let (dmin, dmax) = finite_minmax(&speeds).unwrap_or((0.0, 1.0));
            Some((cm.clone(), dmin, dmax, ColorbarExtend::Neither))
        }
        _ => None,
    }
}

pub(crate) fn parse_legend_location(s: &str) -> Result<LegendLocation, String> {
    LegendLocation::from_name(s).ok_or_else(|| format!("unknown legend location: {s}"))
}
