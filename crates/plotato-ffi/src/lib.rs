//! C ABI and foreign-language FFI layer for Plotato (`libplotato_ffi`).
//!
//! All exported symbols are null-checked and panic-safe (`std::panic::catch_unwind`).
//! Errors are stored in a thread-local buffer retrievable via [`plotato_last_error`].

use plotato_core::{
    AnnotationSpec, AxesSpec, BasemapPreset, BeeswarmConfig, BifurcationConfig, BlandAltmanConfig,
    CardSpec, ChordConfig, ChoroplethConfig, ColorbarExtend, CurvedQuiverConfig, FigureSpec,
    FixedPoint, FixedPointsConfig, ForestConfig, ForestEntry, FormatterSpec, GeoScalebarConfig,
    GreatCircleConfig, GroupedBoxConfig, GroupedViolinConfig, GuideSpec, GuideTarget,
    Interpolation, LegendLocation, NorthArrowConfig, ParallelCoordsConfig, QqPlotConfig,
    RadarConfig, RaincloudConfig, RidgelineConfig, SankeyConfig, SankeyFlow, ScaleKind,
    ScalebarUnit, SeriesSpec, Side, StabilityKind, StepMode, TernaryConfig, TissotConfig,
    TrajectoryConfig, TreemapConfig, VolcanoConfig, apply_beeswarm_with_theme, apply_bifurcation,
    apply_bland_altman, apply_card, apply_chord, apply_country_choropleth, apply_curved_quiver,
    apply_fixed_points, apply_forest, apply_geo_scalebar, apply_geojson_choropleth,
    apply_great_circle, apply_grouped_boxplot, apply_grouped_violin, apply_north_arrow,
    apply_parallel_coords, apply_qqplot, apply_radar, apply_raincloud, apply_ridgeline,
    apply_sankey, apply_ternary_frame, apply_tissot, apply_trajectory, apply_treemap,
    apply_volcano, barycentric_to_cartesian_slice, compute_hexbin, is_dark_theme,
};
use plotato_style::{
    HatchPattern, LineStyle, MarkerShape, TextAlign, Theme, parse_color_with_cycle,
};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::mem::ManuallyDrop;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::slice;

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

fn set_last_error(msg: impl AsRef<str>) {
    let sanitized = msg.as_ref().replace('\0', " ");
    let cstr = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("plotato error").expect("static CString"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal panic: {s}")
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal panic: {s}")
    } else {
        "internal panic: non-string payload".to_string()
    }
}

/// Opaque handle representing a Plotato figure owned by the caller until freed with
/// [`plotato_figure_free`].
pub struct PlotatoFigure {
    spec: FigureSpec,
}

impl PlotatoFigure {
    /// Borrow the underlying [`FigureSpec`].
    pub fn spec(&self) -> &FigureSpec {
        &self.spec
    }

    /// Mutably borrow the underlying [`FigureSpec`].
    pub fn spec_mut(&mut self) -> &mut FigureSpec {
        &mut self.spec
    }
}

/// Owned byte buffer returned across the C ABI.
///
/// Must be released with [`plotato_free_buffer`]. On error, `ptr` is null and `len == 0`.
/// For UTF-8 text outputs (`to_json`, `render_svg`, `render_html`), `len` is the exact
/// UTF-8 byte length and a trailing NUL byte is also placed at `ptr[len]` for C convenience.
#[repr(C)]
#[derive(Debug)]
pub struct PlotatoBuffer {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
}

impl PlotatoBuffer {
    #[inline]
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
        }
    }

    fn from_vec(mut bytes: Vec<u8>) -> Self {
        if bytes.capacity() == 0 {
            bytes.reserve(1);
        }
        let mut bytes = ManuallyDrop::new(bytes);
        Self {
            ptr: bytes.as_mut_ptr(),
            len: bytes.len(),
            cap: bytes.capacity(),
        }
    }

    fn from_utf8_string(s: String) -> Self {
        let mut bytes = s.into_bytes();
        let len = bytes.len();
        bytes.push(0);
        let mut bytes = ManuallyDrop::new(bytes);
        Self {
            ptr: bytes.as_mut_ptr(),
            len,
            cap: bytes.capacity(),
        }
    }
}

/// Optional styling overrides for [`plotato_add_line_styled`].
///
/// All pointer fields are nullable; `alpha <= 0.0` or `NaN` defaults to `1.0`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlotatoLineOpts {
    pub linestyle: *const c_char,
    pub marker: *const c_char,
    pub alpha: f64,
    pub step: *const c_char,
}

/// Optional styling overrides for [`plotato_add_scatter_styled`].
///
/// All pointer fields are nullable; `alpha <= 0.0` or `NaN` defaults to `1.0`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlotatoScatterOpts {
    pub marker: *const c_char,
    pub alpha: f64,
    pub c_values: *const f64,
    pub cmap: *const c_char,
}

/// Optional styling overrides for [`plotato_add_bar_styled`].
///
/// All pointer fields are nullable; `horizontal != 0` draws horizontal bars.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlotatoBarOpts {
    pub horizontal: i32,
    pub bottoms: *const f64,
    pub hatch: *const c_char,
    pub category_labels: *const *const c_char,
}

/// Optional styling overrides for [`plotato_add_heatmap_styled`].
///
/// Pass `NaN` for `vmin`/`vmax` to auto-scale; pass `has_extent != 0` to apply `extent`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PlotatoHeatmapOpts {
    pub vmin: f64,
    pub vmax: f64,
    pub has_extent: i32,
    pub extent: [f64; 4],
    pub origin_lower: i32,
    pub interpolation: *const c_char,
}

/// Upper bound on total subplots (`nrows * ncols`) accepted by [`plotato_figure_new`].
const MAX_SUBPLOTS: usize = 10_000;

/// Maximum number of `f64` elements whose total byte size fits within `isize::MAX`.
const MAX_F64_SLICE_LEN: usize = (isize::MAX as usize) / std::mem::size_of::<f64>();

/// Upper bound on categorical groups or `(n_hues * n_categories)` cells accepted across FFI.
const MAX_CATEGORICAL_CELLS: usize = 10_000;

/// Copy `n` `usize` lengths from a foreign pointer into an owned `Vec<usize>`.
unsafe fn copy_usize_slice(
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
unsafe fn copy_i32_slice(ptr: *const i32, n: usize, name: &str) -> Result<Vec<i32>, String> {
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
unsafe fn copy_cstr_array(
    ptr: *const *const c_char,
    n: usize,
    name: &str,
) -> Result<Vec<String>, String> {
    if n == 0 || ptr.is_null() {
        return Ok(vec![String::new(); n]);
    }
    let mut out = Vec::with_capacity(n);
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
unsafe fn cstr_optional(ptr: *const c_char, name: &str) -> Result<Option<String>, String> {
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
unsafe fn cstr_nonempty(ptr: *const c_char, name: &str) -> Result<Option<String>, String> {
    Ok(unsafe { cstr_optional(ptr, name) }?.filter(|s| !s.is_empty()))
}

/// Copy `n` `f64` values from a foreign pointer into an owned `Vec<f64>`.
///
/// Unaligned pointers are read safely via `ptr::read_unaligned`.
///
/// # Safety
/// When `n > 0`, `ptr` must be valid for reads of `n * std::mem::size_of::<f64>()` bytes
/// for the duration of this call.
unsafe fn copy_f64_slice(ptr: *const f64, n: usize, name: &str) -> Result<Vec<f64>, String> {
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

fn parse_side(s: &str) -> Result<Side, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "right" | "r" => Ok(Side::Right),
        "left" | "l" => Ok(Side::Left),
        "top" | "t" => Ok(Side::Top),
        "bottom" | "b" => Ok(Side::Bottom),
        _ => Err(format!("unknown colorbar side: {s}")),
    }
}

fn parse_theme_name(name: &str) -> Result<Theme, String> {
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

fn parse_scale_name(name: &str) -> Result<ScaleKind, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "linear" => Ok(ScaleKind::Linear),
        "log" | "log10" => Ok(ScaleKind::Log { base: 10.0 }),
        "log2" => Ok(ScaleKind::Log { base: 2.0 }),
        "ln" | "loge" => Ok(ScaleKind::Log {
            base: std::f64::consts::E,
        }),
        "symlog" => Ok(ScaleKind::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        }),
        "datetime" | "date" => Ok(ScaleKind::DateTime),
        "logit" => Ok(ScaleKind::Logit),
        "power" => Ok(ScaleKind::Power {
            gamma: 1.0,
            inverse: false,
        }),
        "inverse" => Ok(ScaleKind::Inverse),
        "sine" | "sinelat" | "sine_lat" | "sin" => Ok(ScaleKind::SineLat),
        "mercator" | "merclat" | "mercator_lat" | "merc" => {
            Ok(ScaleKind::MercatorLat { thresh: 85.0 })
        }
        "exp" => Ok(ScaleKind::Exp {
            a: std::f64::consts::E,
            b: 1.0,
            c: 1.0,
            inverse: false,
        }),
        "asinh" => Ok(ScaleKind::Asinh { linear_width: 1.0 }),
        _ => Err(format!("unknown scale kind: {name}")),
    }
}

fn parse_step_mode(s: &str) -> Result<StepMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "false" => Ok(StepMode::None),
        "pre" | "steps-pre" => Ok(StepMode::Pre),
        "mid" | "steps-mid" => Ok(StepMode::Mid),
        "post" | "steps" | "steps-post" => Ok(StepMode::Post),
        _ => Err(format!("unknown step mode: {s}")),
    }
}

fn parse_interpolation(s: &str) -> Result<Interpolation, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nearest" | "none" => Ok(Interpolation::Nearest),
        "bilinear" | "linear" => Ok(Interpolation::Bilinear),
        _ => Err(format!("unknown interpolation: {s}")),
    }
}

fn parse_contour_extend(s: &str) -> Result<ColorbarExtend, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "neither" => Ok(ColorbarExtend::Neither),
        "min" => Ok(ColorbarExtend::Min),
        "max" => Ok(ColorbarExtend::Max),
        "both" => Ok(ColorbarExtend::Both),
        _ => Err(format!("unknown contour extend: {s}")),
    }
}

fn parse_opt_alpha(alpha: f64, default_alpha: f32) -> Result<f32, String> {
    if alpha.is_infinite() {
        return Err(format!("alpha must be finite or NaN, got {alpha}"));
    }
    if alpha.is_nan() || alpha <= 0.0 {
        Ok(default_alpha)
    } else {
        Ok((alpha as f32).clamp(0.0, 1.0))
    }
}

fn finite_minmax(vals: &[f64]) -> Option<(f64, f64)> {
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

fn auto_contour_levels(z: &[f64], count: usize) -> Vec<f64> {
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

fn axes_data_bounds(ax: &AxesSpec) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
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
            _ => {}
        }
    }
    let xb = (xmin.is_finite() && xmax.is_finite()).then_some((xmin, xmax));
    let yb = (ymin.is_finite() && ymax.is_finite()).then_some((ymin, ymax));
    (xb, yb)
}

fn extract_series_mappable(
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
        SeriesSpec::QuadMesh {
            z,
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

fn parse_legend_location(s: &str) -> Result<LegendLocation, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ur" | "upper right" | "upper_right" | "upper-right" | "best" => {
            Ok(LegendLocation::UpperRight)
        }
        "ul" | "upper left" | "upper_left" | "upper-left" => Ok(LegendLocation::UpperLeft),
        "ll" | "lower left" | "lower_left" | "lower-left" => Ok(LegendLocation::LowerLeft),
        "lr" | "lower right" | "lower_right" | "lower-right" => Ok(LegendLocation::LowerRight),
        "uc" | "upper center" | "upper_center" | "upper-center" => Ok(LegendLocation::UpperCenter),
        "lc" | "lower center" | "lower_center" | "lower-center" => Ok(LegendLocation::LowerCenter),
        "cl" | "center left" | "center_left" | "center-left" => Ok(LegendLocation::CenterLeft),
        "cr" | "center right" | "center_right" | "center-right" => Ok(LegendLocation::CenterRight),
        "c" | "center" => Ok(LegendLocation::Center),
        "t" | "top" | "outer top" | "outer_top" | "outer-top" => Ok(LegendLocation::OuterTop),
        "b" | "bottom" | "outer bottom" | "outer_bottom" | "outer-bottom" => {
            Ok(LegendLocation::OuterBottom)
        }
        "l" | "left" | "outer left" | "outer_left" | "outer-left" => Ok(LegendLocation::OuterLeft),
        "r" | "right" | "outer right" | "outer_right" | "outer-right" => {
            Ok(LegendLocation::OuterRight)
        }
        _ => Err(format!("unknown legend location: {s}")),
    }
}

fn run_status<F: FnOnce() -> Result<(), String>>(f: F) -> i32 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => 0,
        Ok(Err(err)) => {
            set_last_error(err);
            -1
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            -1
        }
    }
}

fn run_count<F: FnOnce() -> Result<i32, String>>(f: F) -> i32 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(count)) => count,
        Ok(Err(err)) => {
            set_last_error(err);
            -1
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            -1
        }
    }
}

fn run_ptr<T, F: FnOnce() -> Result<*mut T, String>>(f: F) -> *mut T {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(p)) => p,
        Ok(Err(err)) => {
            set_last_error(err);
            ptr::null_mut()
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            ptr::null_mut()
        }
    }
}

fn run_buffer<F: FnOnce() -> Result<PlotatoBuffer, String>>(f: F) -> PlotatoBuffer {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(buf)) => buf,
        Ok(Err(err)) => {
            set_last_error(err);
            PlotatoBuffer::empty()
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            PlotatoBuffer::empty()
        }
    }
}

/// Return a NUL-terminated UTF-8 string describing the most recent error on the current
/// thread, or `NULL` if the previous call succeeded.
///
/// The returned pointer is borrowed from thread-local storage and remains valid until the
/// next Plotato FFI call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn plotato_last_error() -> *const c_char {
    match catch_unwind(|| {
        LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
            Some(cstr) => cstr.as_ptr(),
            None => ptr::null(),
        })
    }) {
        Ok(p) => p,
        Err(_) => ptr::null(),
    }
}

/// Create a new `nrows x ncols` figure handle.
///
/// Pass `width_in <= 0.0` and `height_in <= 0.0` for automatic UltraPlot sizing.
/// Pass `dpi == 0.0` to use the default DPI (`150.0`).
/// Returns `NULL` on invalid arguments; inspect [`plotato_last_error`] for details.
#[unsafe(no_mangle)]
pub extern "C" fn plotato_figure_new(
    nrows: u32,
    ncols: u32,
    width_in: f64,
    height_in: f64,
    dpi: f64,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if nrows == 0 || ncols == 0 {
            return Err(format!("nrows ({nrows}) and ncols ({ncols}) must be >= 1"));
        }
        let total_subplots = nrows
            .checked_mul(ncols)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("subplot count overflow: {nrows}x{ncols}"))?;
        if total_subplots > MAX_SUBPLOTS {
            return Err(format!(
                "subplot count {nrows}x{ncols} ({total_subplots}) exceeds maximum allowed ({MAX_SUBPLOTS})"
            ));
        }
        if !width_in.is_finite() || !height_in.is_finite() {
            return Err(format!(
                "width_in ({width_in}) and height_in ({height_in}) must be finite"
            ));
        }
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }

        let mut spec = FigureSpec::subplots(nrows as usize, ncols as usize);
        if width_in > 0.0 && height_in > 0.0 {
            spec = spec.with_size_in(width_in, height_in);
        } else if width_in > 0.0 || height_in > 0.0 {
            return Err(format!(
                "width_in ({width_in}) and height_in ({height_in}) must both be positive or both <= 0 for auto-sizing"
            ));
        }
        if dpi > 0.0 {
            spec = spec.with_dpi(dpi);
        }
        spec.validate().map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure { spec })))
    })
}

/// Deserialize a figure from a NUL-terminated UTF-8 JSON string matching [`FigureSpec`].
///
/// Returns `NULL` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_from_json(json_utf8: *const c_char) -> *mut PlotatoFigure {
    run_ptr(|| {
        if json_utf8.is_null() {
            return Err("json_utf8 pointer is null".to_string());
        }
        let s = unsafe { CStr::from_ptr(json_utf8) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in json_utf8: {e}"))?;
        let spec = FigureSpec::from_json(s).map_err(|e| format!("JSON parse error: {e}"))?;
        spec.validate().map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure { spec })))
    })
}

/// Serialize a figure to pretty-printed UTF-8 JSON.
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_to_json(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let json = fig
            .spec
            .to_json()
            .map_err(|e| format!("JSON serialize error: {e}"))?;
        Ok(PlotatoBuffer::from_utf8_string(json))
    })
}

/// Free a [`PlotatoFigure`] previously created by [`plotato_figure_new`] or
/// [`plotato_figure_from_json`]. Passing `NULL` is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_free(fig: *mut PlotatoFigure) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !fig.is_null() {
            unsafe {
                drop(Box::from_raw(fig));
            }
        }
    }));
}

/// Set the figure theme by name (`"light"`, `"dark"`, `"paper"`, `"presentation"`,
/// `"ultraplot"`, `"publication"`, `"nature"`, `"nature_minimal"`, etc.).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_theme(
    fig: *mut PlotatoFigure,
    theme_name: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let name = unsafe { cstr_nonempty(theme_name, "theme_name") }?
            .ok_or_else(|| "theme_name must be non-empty".to_string())?;
        let theme = parse_theme_name(&name)?;
        fig.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        fig.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        fig.spec.theme = theme;
        Ok(())
    })
}

/// Set or clear the figure-level super-title (`NULL` or `""` clears it).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_set_suptitle(
    fig: *mut PlotatoFigure,
    suptitle: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let title = unsafe { cstr_nonempty(suptitle, "suptitle") }?;
        fig.spec.suptitle = title;
        Ok(())
    })
}

/// Set subplot horizontal (`wspace_pt`) and vertical (`hspace_pt`) spacing in points.
/// Negative or `NaN` leaves the corresponding spacing unchanged.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_set_spacing(
    fig: *mut PlotatoFigure,
    wspace_pt: f64,
    hspace_pt: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if wspace_pt.is_infinite() || hspace_pt.is_infinite() {
            return Err(format!(
                "spacing must be finite or NaN, got wspace_pt={wspace_pt}, hspace_pt={hspace_pt}"
            ));
        }
        if !wspace_pt.is_nan() && wspace_pt >= 0.0 {
            fig.spec.grid.wspace_pt = Some(wspace_pt);
        }
        if !hspace_pt.is_nan() && hspace_pt >= 0.0 {
            fig.spec.grid.hspace_pt = Some(hspace_pt);
        }
        Ok(())
    })
}

/// Set explicit x and/or y axis data limits on subplot `ax_idx`.
/// Passing `NaN` for any bound leaves that bound unchanged.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_limits(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if xmin.is_infinite() || xmax.is_infinite() || ymin.is_infinite() || ymax.is_infinite() {
            return Err("axes limits must be finite or NaN".to_string());
        }
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let resolve_pair = |lo: f64,
                            hi: f64,
                            existing: Option<(f64, f64)>,
                            data_fallback: Option<(f64, f64)>,
                            axis_name: &str|
         -> Result<Option<(f64, f64)>, String> {
            match (lo.is_nan(), hi.is_nan()) {
                (true, true) => Ok(None),
                (false, false) => Ok(Some((lo, hi))),
                _ => {
                    let (base_lo, base_hi) = existing.or(data_fallback).ok_or_else(|| {
                        format!(
                            "cannot set single {axis_name} bound without existing {axis_name}lim or plotted data"
                        )
                    })?;
                    Ok(Some((
                        if lo.is_nan() { base_lo } else { lo },
                        if hi.is_nan() { base_hi } else { hi },
                    )))
                }
            }
        };

        let need_data = (xmin.is_nan() != xmax.is_nan() && ax.config.xlim.is_none())
            || (ymin.is_nan() != ymax.is_nan() && ax.config.ylim.is_none());
        let (dx, dy) = if need_data {
            axes_data_bounds(ax)
        } else {
            (None, None)
        };

        let new_x = resolve_pair(xmin, xmax, ax.config.xlim, dx, "x")?;
        let new_y = resolve_pair(ymin, ymax, ax.config.ylim, dy, "y")?;
        if let Some(lim) = new_x {
            ax.config.xlim = Some(lim);
        }
        if let Some(lim) = new_y {
            ax.config.ylim = Some(lim);
        }
        Ok(())
    })
}

/// Set Tufte-style x and/or y spine clipping bounds on subplot `ax_idx` without
/// altering data limits. Passing `NaN` for any bound leaves that bound unchanged.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_spine_bounds(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    xlo: f64,
    xhi: f64,
    ylo: f64,
    yhi: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if xlo.is_infinite() || xhi.is_infinite() || ylo.is_infinite() || yhi.is_infinite() {
            return Err("axes spine bounds must be finite or NaN".to_string());
        }
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let resolve_pair = |lo: f64,
                            hi: f64,
                            existing: Option<(f64, f64)>,
                            lim_fallback: Option<(f64, f64)>,
                            data_fallback: Option<(f64, f64)>,
                            axis_name: &str|
         -> Result<Option<(f64, f64)>, String> {
            match (lo.is_nan(), hi.is_nan()) {
                (true, true) => Ok(None),
                (false, false) => Ok(Some((lo, hi))),
                _ => {
                    let (base_lo, base_hi) = existing
                        .or(lim_fallback)
                        .or(data_fallback)
                        .ok_or_else(|| {
                            format!(
                                "cannot set single {axis_name} spine bound without existing spine bounds, {axis_name}lim, or plotted data"
                            )
                        })?;
                    Ok(Some((
                        if lo.is_nan() { base_lo } else { lo },
                        if hi.is_nan() { base_hi } else { hi },
                    )))
                }
            }
        };

        let existing_x = ax.config.x_bounds;
        let existing_y = ax.config.y_bounds;
        let need_data = (xlo.is_nan() != xhi.is_nan()
            && existing_x.is_none()
            && ax.config.xlim.is_none())
            || (ylo.is_nan() != yhi.is_nan() && existing_y.is_none() && ax.config.ylim.is_none());
        let (dx, dy) = if need_data {
            axes_data_bounds(ax)
        } else {
            (None, None)
        };

        let new_x = resolve_pair(xlo, xhi, existing_x, ax.config.xlim, dx, "x")?;
        let new_y = resolve_pair(ylo, yhi, existing_y, ax.config.ylim, dy, "y")?;
        if let Some(sb) = new_x {
            ax.config.x_bounds = Some(sb);
        }
        if let Some(sb) = new_y {
            ax.config.y_bounds = Some(sb);
        }
        Ok(())
    })
}

/// Enable (`inbounds != 0`) or disable (`inbounds == 0`) 1D in-bounds auto-scaling
/// on subplot `ax_idx`. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_inbounds(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    inbounds: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        ax.config.inbounds = inbounds != 0;
        Ok(())
    })
}

/// Register a single font file (`.ttf`, `.otf`, `.ttc`) at runtime across all backends.
/// Returns the number of newly registered fonts (`>= 0`) or `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_register_font_file(path: *const c_char) -> i32 {
    run_count(|| {
        let path_str = unsafe { cstr_nonempty(path, "path") }?
            .ok_or_else(|| "font path must not be null or empty".to_string())?;
        let count = plotato_style::register_font_file(&path_str).map_err(|e| e.to_string())?;
        Ok(i32::try_from(count).unwrap_or(i32::MAX))
    })
}

/// Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font files at runtime.
/// Returns the number of newly registered font files (`>= 0`) or `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_register_font_dir(dir: *const c_char) -> i32 {
    run_count(|| {
        let dir_str = unsafe { cstr_nonempty(dir, "dir") }?
            .ok_or_else(|| "font directory must not be null or empty".to_string())?;
        let count = plotato_style::register_font_dir(&dir_str).map_err(|e| e.to_string())?;
        Ok(i32::try_from(count).unwrap_or(i32::MAX))
    })
}

/// Set the x and/or y axis scale on subplot `ax_idx` (`"linear"`, `"log"`, `"symlog"`,
/// `"datetime"`, etc.). Passing `NULL` or `""` leaves the corresponding scale unchanged.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_scale(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    xscale: *const c_char,
    yscale: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let xs = unsafe { cstr_nonempty(xscale, "xscale") }?
            .map(|s| parse_scale_name(&s))
            .transpose()?;
        let ys = unsafe { cstr_nonempty(yscale, "yscale") }?
            .map(|s| parse_scale_name(&s))
            .transpose()?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        if let Some(s) = xs {
            ax.config.xscale = s;
        }
        if let Some(s) = ys {
            ax.config.yscale = s;
        }
        Ok(())
    })
}

/// Enable (`visible != 0`) or disable (`visible == 0`) major gridlines on subplot `ax_idx`.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_grid(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    visible: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let vis = visible != 0;
        ax.config.grid_x = Some(vis);
        ax.config.grid_y = Some(vis);
        Ok(())
    })
}

/// Configure a `DateTime` tick formatter on subplot `ax_idx` (`axis`: `0` = x, `1` = y).
///
/// `fmt` may be `NULL` or `""` for adaptive concise formatting.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_axes_date_format(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    axis: i32,
    fmt: *const c_char,
    tz_offset_secs: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if axis != 0 && axis != 1 {
            return Err(format!("axis must be 0 (x) or 1 (y), got {axis}"));
        }
        let fmt_opt = unsafe { cstr_nonempty(fmt, "fmt") }?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let spec = FormatterSpec::DateTime {
            format: fmt_opt,
            tz_offset_secs,
        };
        if axis == 0 {
            ax.config.x_formatter = Some(spec);
        } else {
            ax.config.y_formatter = Some(spec);
        }
        Ok(())
    })
}

/// Add a 2D line series to subplot `ax_idx`.
///
/// `label` and `color` may be `NULL` or empty for defaults. Pass `linewidth <= 0.0` to use
/// the theme default line width. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_line(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!("linewidth must be finite, got {linewidth}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let lw = if linewidth > 0.0 {
            linewidth
        } else {
            theme.line_width
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: lbl,
            color: resolved_color,
            linewidth: lw,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: theme.marker_size,
            alpha: 1.0,
            step: StepMode::None,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
        });
        Ok(())
    })
}

/// Add a 2D line series with optional [`PlotatoLineOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_line_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
    opts: *const PlotatoLineOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!("linewidth must be finite, got {linewidth}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let (linestyle, marker, alpha, step) =
            if let Some(o) = unsafe { opts.as_ref() } {
                let ls = match unsafe { cstr_nonempty(o.linestyle, "linestyle") }? {
                    Some(s) => LineStyle::from_str_spec(&s)
                        .ok_or_else(|| format!("unknown linestyle: {s}"))?,
                    None => LineStyle::Solid,
                };
                let mk = match unsafe { cstr_nonempty(o.marker, "marker") }? {
                    Some(s) => MarkerShape::from_str_spec(&s)
                        .ok_or_else(|| format!("unknown marker: {s}"))?,
                    None => MarkerShape::None,
                };
                let a = parse_opt_alpha(o.alpha, 1.0)?;
                let st = match unsafe { cstr_nonempty(o.step, "step") }? {
                    Some(s) => parse_step_mode(&s)?,
                    None => StepMode::None,
                };
                (ls, mk, a, st)
            } else {
                (LineStyle::Solid, MarkerShape::None, 1.0, StepMode::None)
            };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let lw = if linewidth > 0.0 {
            linewidth
        } else {
            theme.line_width
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: lbl,
            color: resolved_color,
            linewidth: lw,
            linestyle,
            marker,
            markersize: theme.marker_size,
            alpha,
            step,
            zorder,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
        });
        Ok(())
    })
}

/// Add a 2D scatter series to subplot `ax_idx`.
///
/// `size` is marker area in `pt^2` (pass `<= 0.0` for theme default). `label` and `color`
/// may be `NULL` or empty. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_scatter(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    size: f64,
    label: *const c_char,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !size.is_finite() {
            return Err(format!("scatter size must be finite, got {size}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let area = if size > 0.0 {
            size
        } else {
            theme.marker_size * theme.marker_size
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![area],
            color: resolved_color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: lbl,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D scatter series with optional [`PlotatoScatterOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_scatter_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    size: f64,
    label: *const c_char,
    color: *const c_char,
    opts: *const PlotatoScatterOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !size.is_finite() {
            return Err(format!("scatter size must be finite, got {size}"));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let (marker, alpha, c_values, colormap) = if let Some(o) = unsafe { opts.as_ref() } {
            let mk = match unsafe { cstr_nonempty(o.marker, "marker") }? {
                Some(s) => {
                    MarkerShape::from_str_spec(&s).ok_or_else(|| format!("unknown marker: {s}"))?
                }
                None => MarkerShape::Circle,
            };
            let a = parse_opt_alpha(o.alpha, 1.0)?;
            let cv = if o.c_values.is_null() {
                None
            } else {
                Some(unsafe { copy_f64_slice(o.c_values, n, "c_values") }?)
            };
            let cmap_opt = match unsafe { cstr_nonempty(o.cmap, "cmap") }? {
                Some(name) => {
                    fig.spec
                        .validate_colormap(&name)
                        .map_err(|e| e.to_string())?;
                    Some(name)
                }
                None => cv.as_ref().map(|_| theme.cmap_sequential.clone()),
            };
            (mk, a, cv, cmap_opt)
        } else {
            (MarkerShape::Circle, 1.0, None, None)
        };

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let area = if size > 0.0 {
            size
        } else {
            theme.marker_size * theme.marker_size
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![area],
            color: resolved_color,
            c_values,
            colormap,
            vmin: None,
            vmax: None,
            marker,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha,
            label: lbl,
            zorder,
        });
        Ok(())
    })
}

/// Add a vertical bar series to subplot `ax_idx`.
///
/// Pass `width <= 0.0` for default width (`0.8`). `label` and `color` may be `NULL` or empty.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    h: *const f64,
    n: usize,
    width: f64,
    label: *const c_char,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !width.is_finite() {
            return Err(format!("bar width must be finite, got {width}"));
        }
        let positions = unsafe { copy_f64_slice(x, n, "x") }?;
        let heights = unsafe { copy_f64_slice(h, n, "h") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let bar_w = if width > 0.0 { width } else { 0.8 };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms: None,
            width: bar_w,
            horizontal: false,
            color: resolved_color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: lbl,
            category_labels: None,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add a vertical or horizontal bar series with optional [`PlotatoBarOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bar_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    h: *const f64,
    n: usize,
    width: f64,
    label: *const c_char,
    color: *const c_char,
    opts: *const PlotatoBarOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !width.is_finite() {
            return Err(format!("bar width must be finite, got {width}"));
        }
        let positions = unsafe { copy_f64_slice(x, n, "x") }?;
        let heights = unsafe { copy_f64_slice(h, n, "h") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let (horizontal, bottoms, hatch, category_labels) =
            if let Some(o) = unsafe { opts.as_ref() } {
                let horiz = o.horizontal != 0;
                let bots = if o.bottoms.is_null() {
                    None
                } else {
                    Some(unsafe { copy_f64_slice(o.bottoms, n, "bottoms") }?)
                };
                let ht = match unsafe { cstr_nonempty(o.hatch, "hatch") }? {
                    Some(s) => HatchPattern::from_str_spec(&s)
                        .ok_or_else(|| format!("unknown hatch pattern: {s}"))?,
                    None => HatchPattern::None,
                };
                let cats = if o.category_labels.is_null() {
                    None
                } else {
                    Some(unsafe { copy_cstr_array(o.category_labels, n, "category_labels") }?)
                };
                (horiz, bots, ht, cats)
            } else {
                (false, None, HatchPattern::None, None)
            };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let bar_w = if width > 0.0 { width } else { 0.8 };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions,
            heights,
            bottoms,
            width: bar_w,
            horizontal,
            color: resolved_color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: lbl,
            category_labels,
            hatch,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D heatmap (`nrows * ncols` row-major values) to subplot `ax_idx`.
///
/// `cmap` may be `NULL` or empty to use the theme's default sequential colormap.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_heatmap(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "heatmap nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("heatmap dimensions overflow: {nrows}x{ncols}"))?;
        let data = unsafe { copy_f64_slice(z, total, "z") }?;

        let theme = fig.spec.effective_theme();
        let cmap_name = match unsafe { cstr_nonempty(cmap, "cmap") }? {
            Some(name) => name,
            None => theme.cmap_sequential.clone(),
        };
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent: None,
            colormap: cmap_name,
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D heatmap with optional [`PlotatoHeatmapOpts`] styling to subplot `ax_idx`.
///
/// `opts` may be `NULL` for defaults (`vmin`/`vmax` `NaN` = auto).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_heatmap_styled(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    cmap: *const c_char,
    opts: *const PlotatoHeatmapOpts,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "heatmap nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("heatmap dimensions overflow: {nrows}x{ncols}"))?;
        let data = unsafe { copy_f64_slice(z, total, "z") }?;

        let (vmin, vmax, extent, origin_lower, interpolation) =
            if let Some(o) = unsafe { opts.as_ref() } {
                if o.vmin.is_infinite() || o.vmax.is_infinite() {
                    return Err(format!(
                        "heatmap vmin/vmax must be finite or NaN, got ({}, {})",
                        o.vmin, o.vmax
                    ));
                }
                let vmin_opt = (!o.vmin.is_nan()).then_some(o.vmin);
                let vmax_opt = (!o.vmax.is_nan()).then_some(o.vmax);
                let ext = if o.has_extent != 0 {
                    if o.extent.iter().any(|v| !v.is_finite()) {
                        return Err("heatmap extent values must all be finite".to_string());
                    }
                    Some(o.extent)
                } else {
                    None
                };
                let interp = match unsafe { cstr_nonempty(o.interpolation, "interpolation") }? {
                    Some(s) => parse_interpolation(&s)?,
                    None => Interpolation::Nearest,
                };
                (vmin_opt, vmax_opt, ext, o.origin_lower != 0, interp)
            } else {
                (None, None, None, false, Interpolation::Nearest)
            };

        let theme = fig.spec.effective_theme();
        let cmap_name = match unsafe { cstr_nonempty(cmap, "cmap") }? {
            Some(name) => name,
            None => theme.cmap_sequential.clone(),
        };
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data,
            nrows,
            ncols,
            extent,
            colormap: cmap_name,
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Add a 1D histogram series to subplot `ax_idx`.
///
/// Pass `bins == 0` for automatic bin selection; `density != 0` normalizes to a probability density.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_hist(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    values: *const f64,
    n: usize,
    bins: usize,
    density: i32,
    label: *const c_char,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let vals = unsafe { copy_f64_slice(values, n, "values") }?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Histogram {
            values: vals,
            bins,
            range: None,
            density: density != 0,
            cumulative: false,
            horizontal: false,
            color: resolved_color,
            edgecolor: Some(theme.patch_edgecolor),
            alpha: 1.0,
            label: lbl,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add a 2D error-bar series to subplot `ax_idx`.
///
/// `yerr` may be `NULL` or an array of length `n`. Pass `linewidth <= 0.0` for theme default.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_errorbar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    yerr: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    linewidth: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!(
                "errorbar linewidth must be finite, got {linewidth}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let yerrs = if yerr.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(yerr, n, "yerr") }?)
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let lw = if linewidth > 0.0 {
            linewidth
        } else {
            theme.line_width
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::ErrorBar {
            x: xs,
            y: ys,
            xerr: None,
            yerr: yerrs,
            color: resolved_color,
            linewidth: lw,
            capsize: 3.0,
            marker: MarkerShape::Circle,
            markersize: theme.marker_size,
            alpha: 1.0,
            label: lbl,
            zorder,
        });
        Ok(())
    })
}

/// Add a shaded fill-between band between `y1` and `y2` along `x` to subplot `ax_idx`.
///
/// `y2` may be `NULL` to fill against `0.0`. Pass `alpha <= 0.0` or `NaN` for default (`0.35`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_fill_between(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y1: *const f64,
    y2: *const f64,
    n: usize,
    label: *const c_char,
    color: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let resolved_alpha = parse_opt_alpha(alpha, 0.35)?;
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let y1s = unsafe { copy_f64_slice(y1, n, "y1") }?;
        let y2s = if y2.is_null() {
            vec![0.0; n]
        } else {
            unsafe { copy_f64_slice(y2, n, "y2") }?
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::FillBetween {
            x: xs,
            y1: y1s,
            y2: y2s,
            color: resolved_color,
            alpha: resolved_alpha,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            label: lbl,
            hatch: HatchPattern::None,
            zorder,
        });
        Ok(())
    })
}

/// Add line (`filled == 0`) or filled (`filled != 0`) contours to subplot `ax_idx`.
///
/// `x` has length `ncols`, `y` has length `nrows`, and row-major `z` has length `nrows * ncols`.
/// If `levels` is `NULL`, `n_levels` auto-levels are computed (`n_levels == 0` defaults to 8).
/// `extend` accepts `NULL`/`""`/`"neither"`, `"min"`, `"max"`, or `"both"`.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_contour(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    z: *const f64,
    nrows: usize,
    ncols: usize,
    levels: *const f64,
    n_levels: usize,
    filled: i32,
    extend: *const c_char,
    cmap: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "contour nrows ({nrows}) and ncols ({ncols}) must be >= 1"
            ));
        }
        let resolved_alpha = parse_opt_alpha(alpha, 1.0)?;
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("contour dimensions overflow: {nrows}x{ncols}"))?;
        let xs = unsafe { copy_f64_slice(x, ncols, "x") }?;
        let ys = unsafe { copy_f64_slice(y, nrows, "y") }?;
        let zs = unsafe { copy_f64_slice(z, total, "z") }?;
        let levels_vec = if levels.is_null() {
            auto_contour_levels(&zs, if n_levels > 0 { n_levels } else { 8 })
        } else if n_levels == 0 {
            auto_contour_levels(&zs, 8)
        } else {
            unsafe { copy_f64_slice(levels, n_levels, "levels") }?
        };
        let parsed_extend = match unsafe { cstr_nonempty(extend, "extend") }? {
            Some(s) => parse_contour_extend(&s)?,
            None => ColorbarExtend::Neither,
        };
        let theme = fig.spec.effective_theme();
        let cmap_name = match unsafe { cstr_nonempty(cmap, "cmap") }? {
            Some(name) => name,
            None => theme.cmap_sequential.clone(),
        };
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Contour {
            x: xs,
            y: ys,
            z: zs,
            nrows,
            ncols,
            levels: levels_vec,
            filled: filled != 0,
            extend: parsed_extend,
            colormap: cmap_name,
            vmin: None,
            vmax: None,
            linewidth: 1.0,
            alpha: resolved_alpha,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Add a text annotation at data coordinates `(x, y)` on subplot `ax_idx`.
///
/// Pass `fontsize <= 0.0` for theme default font size; `color` may be `NULL` or empty.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_annotation(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    text: *const c_char,
    x: f64,
    y: f64,
    fontsize: f64,
    color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !x.is_finite() || !y.is_finite() {
            return Err(format!(
                "annotation coordinates must be finite, got ({x}, {y})"
            ));
        }
        if !fontsize.is_finite() {
            return Err(format!(
                "annotation fontsize must be finite, got {fontsize}"
            ));
        }
        let text_str = unsafe { cstr_optional(text, "text") }?
            .ok_or_else(|| "text pointer is null".to_string())?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                Some(parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?)
            }
            None => None,
        };
        ax.annotations.push(AnnotationSpec {
            text: text_str,
            x,
            y,
            color: resolved_color,
            font_size: (fontsize > 0.0).then_some(fontsize),
            align: TextAlign::Left,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
        });
        Ok(())
    })
}

/// Set optional `title`, `xlabel`, and `ylabel` on subplot `ax_idx`.
///
/// Passing `NULL` leaves the corresponding field unchanged; passing an empty string `""`
/// clears it. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_format_axes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    title: *const c_char,
    xlabel: *const c_char,
    ylabel: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let title_opt = unsafe { cstr_optional(title, "title") }?;
        let xlabel_opt = unsafe { cstr_optional(xlabel, "xlabel") }?;
        let ylabel_opt = unsafe { cstr_optional(ylabel, "ylabel") }?;

        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        if let Some(t) = title_opt {
            ax.config.title = if t.is_empty() { None } else { Some(t) };
        }
        if let Some(xl) = xlabel_opt {
            ax.config.xlabel = if xl.is_empty() { None } else { Some(xl) };
        }
        if let Some(yl) = ylabel_opt {
            ax.config.ylabel = if yl.is_empty() { None } else { Some(yl) };
        }
        Ok(())
    })
}

/// Add an automatic legend for subplot `ax_idx` at location `loc` (e.g. `"ur"`,
/// `"upper left"`, `"outer bottom"`). Passing `NULL` or empty defaults to `"upper right"`.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_legend(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    loc: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if fig.spec.axes_ref(ax_idx as usize).is_none() {
            return Err(format!("unknown axes index {ax_idx}"));
        }
        let parsed_loc = match unsafe { cstr_nonempty(loc, "loc") }? {
            Some(s) => parse_legend_location(&s)?,
            None => LegendLocation::UpperRight,
        };
        fig.spec
            .add_legend(GuideTarget::Axes(ax_idx as usize), parsed_loc, None, None);
        Ok(())
    })
}

/// Add a colorbar attached to subplot `ax_idx` on `side` (`"right"`, `"left"`, `"top"`,
/// `"bottom"` or `"r"`, `"l"`, `"t"`, `"b"`).
///
/// `side` and `cmap` may be `NULL`/empty for defaults (`"right"` and theme sequential cmap).
/// `label` may be `NULL` or empty. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_colorbar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    side: *const c_char,
    cmap: *const c_char,
    vmin: f64,
    vmax: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if fig.spec.axes_ref(ax_idx as usize).is_none() {
            return Err(format!("unknown axes index {ax_idx}"));
        }
        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(format!(
                "colorbar vmin ({vmin}) and vmax ({vmax}) must be finite"
            ));
        }
        let parsed_side = match unsafe { cstr_nonempty(side, "side") }? {
            Some(s) => parse_side(&s)?,
            None => Side::Right,
        };
        let theme = fig.spec.effective_theme();
        let cmap_name = match unsafe { cstr_nonempty(cmap, "cmap") }? {
            Some(s) => s,
            None => theme.cmap_sequential.clone(),
        };
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;
        let lbl = unsafe { cstr_nonempty(label, "label") }?;

        fig.spec.add_colorbar(
            GuideTarget::Axes(ax_idx as usize),
            parsed_side,
            cmap_name,
            vmin,
            vmax,
            lbl.as_deref(),
        );
        Ok(())
    })
}

/// Add a mappable-synced colorbar attached to subplot `ax_idx`.
///
/// Pass `series_idx < 0` to pick the last colormapped series on `ax_idx`, or a 0-based
/// index into `ax.series`. Automatically derives `colormap`, `vmin`, `vmax`, and contour `extend`.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_series_colorbar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    series_idx: i32,
    side: *const c_char,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let parsed_side = match unsafe { cstr_nonempty(side, "side") }? {
            Some(s) => parse_side(&s)?,
            None => Side::Right,
        };
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_ref(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let (cmap_name, vmin, vmax, extend) = if series_idx < 0 {
            ax.series
                .iter()
                .rev()
                .find_map(|s| extract_series_mappable(s, &theme.cmap_sequential))
                .ok_or_else(|| format!("no colormapped series found on axes {ax_idx}"))?
        } else {
            let idx = series_idx as usize;
            let series = ax.series.get(idx).ok_or_else(|| {
                format!(
                    "series index {idx} out of bounds for axes {ax_idx} (len {})",
                    ax.series.len()
                )
            })?;
            extract_series_mappable(series, &theme.cmap_sequential)
                .ok_or_else(|| format!("series {idx} on axes {ax_idx} is not colormapped"))?
        };

        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(format!(
                "derived colorbar vmin ({vmin}) and vmax ({vmax}) must be finite"
            ));
        }
        fig.spec
            .validate_colormap(&cmap_name)
            .map_err(|e| e.to_string())?;

        fig.spec.add_colorbar(
            GuideTarget::Axes(ax_idx as usize),
            parsed_side,
            cmap_name,
            vmin,
            vmax,
            lbl.as_deref(),
        );
        if extend != ColorbarExtend::Neither
            && let Some(GuideSpec::Colorbar { extend: cb_ext, .. }) = fig.spec.guides.last_mut()
        {
            *cb_ext = extend;
        }
        Ok(())
    })
}

/// Configure subplot `axes_id` as a native ternary simplex diagram.
///
/// Pass `scale <= 0.0` for default (`1.0`), `nticks == 0` for default (`5`).
/// `tlabel`, `llabel`, and `rlabel` may be `NULL` or empty to omit vertex labels.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_ternary(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    scale: f64,
    nticks: u32,
    tlabel: *const c_char,
    llabel: *const c_char,
    rlabel: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !scale.is_finite() {
            return Err(format!("ternary scale must be finite, got {scale}"));
        }
        let tl = unsafe { cstr_nonempty(tlabel, "tlabel") }?;
        let ll = unsafe { cstr_nonempty(llabel, "llabel") }?;
        let rl = unsafe { cstr_nonempty(rlabel, "rlabel") }?;

        let dark = is_dark_theme(&fig.spec.effective_theme());
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = TernaryConfig {
            scale: if scale > 0.0 { scale } else { 1.0 },
            nticks: if nticks > 0 { nticks as usize } else { 5 },
            tlabel: tl,
            llabel: ll,
            rlabel: rl,
            ..TernaryConfig::default()
        };
        apply_ternary_frame(ax, &cfg, dark);
        Ok(())
    })
}

/// Project barycentric `(t, l, r)` points of length `len` onto the equilateral ternary
/// simplex and add them as a scatter series on subplot `axes_id`.
///
/// `color` may be `NULL` or empty to use the next cycle color. Pass `size <= 0.0` for
/// the theme default marker area (`pt^2`). Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ternary_scatter(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    t: *const f64,
    l: *const f64,
    r: *const f64,
    len: usize,
    color: *const c_char,
    size: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !size.is_finite() {
            return Err(format!("ternary scatter size must be finite, got {size}"));
        }
        let ts = unsafe { copy_f64_slice(t, len, "t") }?;
        let ls = unsafe { copy_f64_slice(l, len, "l") }?;
        let rs = unsafe { copy_f64_slice(r, len, "r") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let (xs, ys) = barycentric_to_cartesian_slice(&ts, &ls, &rs, None);

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let resolved_color = match col_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?
            }
            None => ax.next_cycle_color(&theme),
        };
        let area = if size > 0.0 {
            size
        } else {
            theme.marker_size * theme.marker_size
        };
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes: vec![area],
            color: resolved_color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(())
    })
}

/// Add a rounded callout card with optional `title`, `body`, and `accent` color at
/// `(x, y, w, h)` on subplot `axes_id`.
///
/// `title`, `body`, and `accent` may be `NULL` or empty. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_card(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    title: *const c_char,
    body: *const c_char,
    accent: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
            return Err("card coordinates and dimensions must be finite".to_string());
        }
        let title_str = unsafe { cstr_nonempty(title, "title") }?;
        let body_str = unsafe { cstr_nonempty(body, "body") }?;
        let accent_str = unsafe { cstr_nonempty(accent, "accent") }?;

        let theme = fig.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let accent_color = match accent_str.as_deref() {
            Some(c) => {
                let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
                Some(parse_color_with_cycle(c, cycle).map_err(|e| e.to_string())?)
            }
            None => None,
        };
        let mut card = CardSpec::new(x, y, w, h);
        card.title = title_str;
        card.body = body_str;
        card.accent = accent_color;
        apply_card(ax, &card, dark);
        Ok(())
    })
}

/// Add a deterministic collision-avoiding beeswarm plot to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `max_width <= 0.0` for default (`0.72`), `marker_size <= 0.0` for default (`22.0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_beeswarm(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    max_width: f64,
    marker_size: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !max_width.is_finite() {
            return Err(format!("invalid max_width: {max_width}"));
        }
        if !marker_size.is_finite() {
            return Err(format!("invalid marker_size: {marker_size}"));
        }
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total beeswarm sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = BeeswarmConfig {
            horizontal: horizontal != 0,
            ..BeeswarmConfig::default()
        };
        if max_width > 0.0 {
            cfg.max_width = max_width;
        }
        if marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_beeswarm_with_theme(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a dodged grouped boxplot to subplot `axes_id`.
///
/// `cell_lens` has length `n_hues * n_categories` in hue-major order and `cell_values`
/// concatenates all samples in that order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_grouped_boxplot(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    category_labels: *const *const c_char,
    n_categories: usize,
    hue_labels: *const *const c_char,
    n_hues: usize,
    cell_values: *const f64,
    cell_lens: *const usize,
    group_width: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !group_width.is_finite() {
            return Err(format!("invalid group_width: {group_width}"));
        }
        let n_cells = n_hues
            .checked_mul(n_categories)
            .ok_or_else(|| "grouped boxplot cell count overflowed usize".to_string())?;
        let lens =
            unsafe { copy_usize_slice(cell_lens, n_cells, MAX_CATEGORICAL_CELLS, "cell_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total grouped boxplot sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(cell_values, total_len, "cell_values") }?;
        let cat_owned =
            unsafe { copy_cstr_array(category_labels, n_categories, "category_labels") }?;
        let hue_owned = unsafe { copy_cstr_array(hue_labels, n_hues, "hue_labels") }?;

        let cat_refs: Vec<&str> = cat_owned.iter().map(String::as_str).collect();
        let mut per_hue_slices: Vec<Vec<&[f64]>> = Vec::with_capacity(n_hues);
        let mut offset = 0usize;
        for h in 0..n_hues {
            let mut row = Vec::with_capacity(n_categories);
            for c in 0..n_categories {
                let len = lens[h * n_categories + c];
                row.push(&flat_vals[offset..offset + len]);
                offset += len;
            }
            per_hue_slices.push(row);
        }
        let hue_groups: Vec<(&str, &[&[f64]])> = hue_owned
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let mut cfg = GroupedBoxConfig {
            horizontal: horizontal != 0,
            ..GroupedBoxConfig::default()
        };
        if group_width > 0.0 {
            cfg.group_width = group_width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_grouped_boxplot(ax, &cat_refs, &hue_groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a dodged grouped violin plot to subplot `axes_id`.
///
/// `cell_lens` has length `n_hues * n_categories` in hue-major order and `cell_values`
/// concatenates all samples in that order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_grouped_violin(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    category_labels: *const *const c_char,
    n_categories: usize,
    hue_labels: *const *const c_char,
    n_hues: usize,
    cell_values: *const f64,
    cell_lens: *const usize,
    group_width: f64,
    horizontal: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !group_width.is_finite() {
            return Err(format!("invalid group_width: {group_width}"));
        }
        let n_cells = n_hues
            .checked_mul(n_categories)
            .ok_or_else(|| "grouped violin cell count overflowed usize".to_string())?;
        let lens =
            unsafe { copy_usize_slice(cell_lens, n_cells, MAX_CATEGORICAL_CELLS, "cell_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total grouped violin sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(cell_values, total_len, "cell_values") }?;
        let cat_owned =
            unsafe { copy_cstr_array(category_labels, n_categories, "category_labels") }?;
        let hue_owned = unsafe { copy_cstr_array(hue_labels, n_hues, "hue_labels") }?;

        let cat_refs: Vec<&str> = cat_owned.iter().map(String::as_str).collect();
        let mut per_hue_slices: Vec<Vec<&[f64]>> = Vec::with_capacity(n_hues);
        let mut offset = 0usize;
        for h in 0..n_hues {
            let mut row = Vec::with_capacity(n_categories);
            for c in 0..n_categories {
                let len = lens[h * n_categories + c];
                row.push(&flat_vals[offset..offset + len]);
                offset += len;
            }
            per_hue_slices.push(row);
        }
        let hue_groups: Vec<(&str, &[&[f64]])> = hue_owned
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let mut cfg = GroupedViolinConfig {
            horizontal: horizontal != 0,
            ..GroupedViolinConfig::default()
        };
        if group_width > 0.0 {
            cfg.group_width = group_width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_grouped_violin(ax, &cat_refs, &hue_groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a publication-grade raincloud plot (half-KDE cloud + compact quartile box
/// + deterministic beeswarm rain) to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `width <= 0.0` for default (`0.38`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_raincloud(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    horizontal: i32,
    width: f64,
    show_box: i32,
    show_means: i32,
    show_rain: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !width.is_finite() {
            return Err(format!("invalid raincloud width: {width}"));
        }
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total raincloud sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = RaincloudConfig {
            horizontal: horizontal != 0,
            show_box: show_box != 0,
            show_means: show_means != 0,
            show_rain: show_rain != 0,
            ..RaincloudConfig::default()
        };
        if width > 0.0 {
            cfg.width = width;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_raincloud(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Add a stacked overlapping KDE ridgeline (joy) plot to subplot `axes_id`.
///
/// `group_values` concatenates all `n_groups` sample groups according to `group_lens`.
/// `group_labels` may be `NULL`, or an array of `n_groups` optional UTF-8 strings.
/// Pass `overlap <= 0.0` for default (`1.5`), `bandwidth <= 0.0` for automatic Silverman
/// bandwidth, and `cmap == NULL`/empty for the active theme color cycle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ridgeline(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    group_values: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    overlap: f64,
    bandwidth: f64,
    show_medians: i32,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !overlap.is_finite() {
            return Err(format!("invalid ridgeline overlap: {overlap}"));
        }
        if !bandwidth.is_finite() {
            return Err(format!("invalid ridgeline bandwidth: {bandwidth}"));
        }
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let mut total_len = 0usize;
        for &len in &lens {
            total_len = total_len
                .checked_add(len)
                .ok_or_else(|| "total ridgeline sample count overflowed usize".to_string())?;
        }
        let flat_vals = unsafe { copy_f64_slice(group_values, total_len, "group_values") }?;
        let labels = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;
        let cmap_opt = unsafe { cstr_nonempty(cmap, "cmap") }?;

        let resolved_colors = if let Some(ref cmap_name) = cmap_opt {
            let cm = fig
                .spec
                .resolve_colormap(cmap_name)
                .map_err(|e| e.to_string())?;
            if n_groups > 0 {
                Some(
                    (0..n_groups)
                        .map(|i| {
                            let t = if n_groups == 1 {
                                0.5
                            } else {
                                0.08 + 0.84 * (i as f64 / (n_groups - 1) as f64)
                            };
                            cm.sample(t)
                        })
                        .collect(),
                )
            } else {
                None
            }
        } else {
            None
        };

        let mut groups: Vec<(&str, &[f64])> = Vec::with_capacity(n_groups);
        let mut offset = 0usize;
        for (i, &len) in lens.iter().enumerate() {
            groups.push((labels[i].as_str(), &flat_vals[offset..offset + len]));
            offset += len;
        }

        let mut cfg = RidgelineConfig {
            bandwidth: (bandwidth > 0.0).then_some(bandwidth),
            show_medians: show_medians != 0,
            colormap: cmap_opt,
            colors: resolved_colors,
            ..RidgelineConfig::default()
        };
        if overlap > 0.0 {
            cfg.overlap = overlap;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_ridgeline(ax, &groups, &cfg, &theme);
        Ok(())
    })
}

/// Render `fig` to publication vector SVG (UTF-8 bytes).
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_svg(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let svg = plotato_export_svg::render_svg(&fig.spec).map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(svg))
    })
}

/// Render `fig` to RGBA8 PNG bytes at `dpi` via the `wgpu` GPU renderer.
///
/// Pass `dpi == 0.0` to use `fig`'s configured DPI. Free the returned buffer with
/// Render `fig` to RGBA8 PNG bytes via `wgpu` at `dpi` (or `fig.spec.dpi` when `dpi == 0.0`).
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_png(fig: *const PlotatoFigure, dpi: f64) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let png =
            plotato_render_wgpu::render_png(&fig.spec, effective_dpi).map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_vec(png))
    })
}

/// Render `fig` to RGBA8 PNG bytes via the pure-Rust CPU rasterizer at `dpi`
/// (or `fig.spec.dpi` when `dpi == 0.0`), without initializing a GPU context.
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_png_cpu(
    fig: *const PlotatoFigure,
    dpi: f64,
) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let png = plotato_render_wgpu::render_png_cpu(&fig.spec, effective_dpi)
            .map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_vec(png))
    })
}

/// Render `fig` to publication vector PDF bytes via `krilla`.
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_pdf(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let pdf = plotato_export_pdf::render_pdf(&fig.spec).map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_vec(pdf))
    })
}

/// Render `fig` to a standalone interactive HTML5 document (UTF-8 bytes).
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_html(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let html = plotato_wasm::render_interactive_html(&fig.spec).map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(html))
    })
}

/// Render `fig` to a self-contained, collision-free embeddable HTML fragment (UTF-8 bytes,
/// with no `<!doctype html>`/`<html>`/`<body>` wrapper).
///
/// Free the returned buffer with [`plotato_free_buffer`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_render_embed_html(fig: *const PlotatoFigure) -> PlotatoBuffer {
    run_buffer(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let html = plotato_wasm::render_embed_html(&fig.spec).map_err(|e| e.to_string())?;
        Ok(PlotatoBuffer::from_utf8_string(html))
    })
}

/// Release a [`PlotatoBuffer`] previously returned by a Plotato FFI function.
///
/// Passing an empty/null buffer is a safe no-op.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_free_buffer(buf: PlotatoBuffer) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if buf.ptr.is_null() || buf.cap == 0 {
            return;
        }
        unsafe {
            // Reclaim capacity with len = 0 so `Vec::drop` frees the allocation without
            // assuming any bytes in the buffer remain initialized.
            let _ = Vec::from_raw_parts(buf.ptr, 0, buf.cap);
        }
    }));
}

/// Add a squarified treemap with `len` items to subplot `axes_id`.
///
/// `labels` may be `NULL` to omit text labels, or an array of `len` optional UTF-8 strings.
/// Pass `pad < 0.0` for the default inter-tile gap (`0.015`). Pass non-zero `show_values`
/// to display formatted values inside tiles. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_treemap(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    labels: *const *const c_char,
    values: *const f64,
    len: usize,
    pad: f64,
    show_values: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !pad.is_finite() {
            return Err(format!("treemap pad must be finite, got {pad}"));
        }
        let vals = unsafe { copy_f64_slice(values, len, "values") }?;
        let lbl_owned = if labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(labels, len, "labels") }?
        };
        let lbl_refs: Vec<&str> = lbl_owned.iter().map(String::as_str).collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let mut cfg = TreemapConfig {
            show_values: show_values != 0,
            ..TreemapConfig::default()
        };
        if pad >= 0.0 {
            cfg.pad = pad;
        }
        apply_treemap(ax, &lbl_refs, &vals, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a layered Sankey diagram with `len` directed edges `(sources[i], targets[i], values[i])`
/// to subplot `axes_id`.
///
/// Pass `node_width <= 0.0`, `node_pad < 0.0`, or `flow_alpha <= 0.0` to use defaults.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_sankey(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    sources: *const *const c_char,
    targets: *const *const c_char,
    values: *const f64,
    len: usize,
    node_width: f64,
    node_pad: f64,
    flow_alpha: f64,
    show_values: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !node_width.is_finite() || !node_pad.is_finite() || !flow_alpha.is_finite() {
            return Err("sankey numeric parameters must be finite".to_string());
        }
        if sources.is_null() || targets.is_null() {
            return Err("sankey `sources` and `targets` pointers must be non-null".to_string());
        }
        let srcs = unsafe { copy_cstr_array(sources, len, "sources") }?;
        let dsts = unsafe { copy_cstr_array(targets, len, "targets") }?;
        if srcs.iter().any(|s| s.is_empty()) || dsts.iter().any(|s| s.is_empty()) {
            return Err("sankey source and target node names must be non-empty".to_string());
        }
        let vals = unsafe { copy_f64_slice(values, len, "values") }?;

        let flows: Vec<SankeyFlow> = srcs
            .into_iter()
            .zip(dsts)
            .zip(vals)
            .map(|((s, t), v)| SankeyFlow::new(s, t, v))
            .collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let mut cfg = SankeyConfig {
            show_values: show_values != 0,
            ..SankeyConfig::default()
        };
        if node_width > 0.0 {
            cfg.node_width = node_width;
        }
        if node_pad >= 0.0 {
            cfg.node_pad = node_pad;
        }
        if flow_alpha > 0.0 {
            cfg.flow_alpha = (flow_alpha as f32).clamp(0.0, 1.0);
        }
        apply_sankey(ax, &flows, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a curved quiver vector field (RK4 streamline arrows) to subplot `axes_id`.
///
/// `x` has length `nx`, `y` has length `ny`, and row-major `u` and `v` each have `ny * nx`
/// entries. Pass `density <= 0.0` for default (`1.2`). `cmap` may be `NULL` or empty.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_curved_quiver(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    x: *const f64,
    nx: usize,
    y: *const f64,
    ny: usize,
    u: *const f64,
    v: *const f64,
    density: f64,
    cmap: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !density.is_finite() {
            return Err(format!(
                "curved_quiver density must be finite, got {density}"
            ));
        }
        let total = ny
            .checked_mul(nx)
            .ok_or_else(|| format!("curved_quiver grid dimensions overflow: {ny}x{nx}"))?;
        let xg = unsafe { copy_f64_slice(x, nx, "x") }?;
        let yg = unsafe { copy_f64_slice(y, ny, "y") }?;
        let u_grid = unsafe { copy_f64_slice(u, total, "u") }?;
        let v_grid = unsafe { copy_f64_slice(v, total, "v") }?;
        let cmap_opt = unsafe { cstr_nonempty(cmap, "cmap") }?;
        if let Some(ref cm) = cmap_opt {
            fig.spec.validate_colormap(cm).map_err(|e| e.to_string())?;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let mut cfg = CurvedQuiverConfig {
            colormap: cmap_opt,
            ..CurvedQuiverConfig::default()
        };
        if density > 0.0 {
            cfg.density = density;
        }
        apply_curved_quiver(ax, &xg, &yg, &u_grid, &v_grid, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`) to subplot `axes_id`.
///
/// `labels` may be `NULL` to omit gene/feature callouts, or an array of `len` optional UTF-8 strings.
/// Pass `fc_thresh < 0.0` for default (`1.0`); pass `p_thresh <= 0.0` for default (`0.05`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_volcano(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    log2fc: *const f64,
    pvalues: *const f64,
    labels: *const *const c_char,
    len: usize,
    fc_thresh: f64,
    p_thresh: f64,
    top_n_labels: usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !fc_thresh.is_finite() || !p_thresh.is_finite() {
            return Err("volcano thresholds must be finite".to_string());
        }
        let fcs = unsafe { copy_f64_slice(log2fc, len, "log2fc") }?;
        let pvals = unsafe { copy_f64_slice(pvalues, len, "pvalues") }?;
        let lbl_owned = if labels.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels, len, "labels") }?)
        };
        let lbl_refs: Option<Vec<&str>> = lbl_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = VolcanoConfig {
            fc_thresh: if fc_thresh >= 0.0 { fc_thresh } else { 1.0 },
            p_thresh: if p_thresh > 0.0 { p_thresh } else { 0.05 },
            top_n_labels,
            ..VolcanoConfig::default()
        };
        apply_volcano(ax, &fcs, &pvals, lbl_refs.as_deref(), &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a meta-analysis / effect-size forest plot with `len` entries to subplot `axes_id`.
///
/// `labels` may be `NULL` for automatic `"Study 1"`, ... labels. `weights` may be `NULL`
/// for automatic inverse-variance marker scaling. Pass non-zero `show_pooled` to append an
/// automatic fixed-effect pooled summary diamond at the bottom.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_forest(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    labels: *const *const c_char,
    estimates: *const f64,
    ci_low: *const f64,
    ci_high: *const f64,
    weights: *const f64,
    len: usize,
    null_value: f64,
    show_pooled: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !null_value.is_finite() {
            return Err(format!(
                "forest null_value must be finite, got {null_value}"
            ));
        }
        let ests = unsafe { copy_f64_slice(estimates, len, "estimates") }?;
        let lows = unsafe { copy_f64_slice(ci_low, len, "ci_low") }?;
        let highs = unsafe { copy_f64_slice(ci_high, len, "ci_high") }?;
        let wts = if weights.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(weights, len, "weights") }?)
        };
        let lbls = if labels.is_null() {
            (0..len).map(|i| format!("Study {}", i + 1)).collect()
        } else {
            unsafe { copy_cstr_array(labels, len, "labels") }?
        };

        let entries: Vec<ForestEntry> = (0..len)
            .map(|i| {
                let mut e = ForestEntry::new(lbls[i].clone(), ests[i], lows[i], highs[i]);
                if let Some(ref wv) = wts
                    && wv[i].is_finite()
                    && wv[i] > 0.0
                {
                    e.weight = Some(wv[i]);
                }
                e
            })
            .collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = ForestConfig {
            null_value,
            show_pooled: show_pooled != 0,
            ..ForestConfig::default()
        };
        apply_forest(ax, &entries, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a Normal Q-Q plot for `len` samples to subplot `axes_id`.
///
/// Pass non-zero `show_ci` to draw the pointwise normal confidence envelope.
/// Pass `ci_level <= 0.0` for default (`0.95`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_qqplot(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    samples: *const f64,
    len: usize,
    show_ci: i32,
    ci_level: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !ci_level.is_finite() {
            return Err(format!("qqplot ci_level must be finite, got {ci_level}"));
        }
        let vals = unsafe { copy_f64_slice(samples, len, "samples") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = QqPlotConfig {
            show_ci: show_ci != 0,
            ci_level: if ci_level > 0.0 { ci_level } else { 0.95 },
            ..QqPlotConfig::default()
        };
        apply_qqplot(ax, &vals, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a Bland-Altman method-comparison plot for paired arrays `m1` and `m2` of length `len`
/// to subplot `axes_id`.
///
/// Pass `loa_sd <= 0.0` for default (`1.96`). Pass non-zero `show_band` to shade the LOA region.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bland_altman(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    m1: *const f64,
    m2: *const f64,
    len: usize,
    loa_sd: f64,
    show_band: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !loa_sd.is_finite() {
            return Err(format!("bland_altman loa_sd must be finite, got {loa_sd}"));
        }
        let v1 = unsafe { copy_f64_slice(m1, len, "m1") }?;
        let v2 = unsafe { copy_f64_slice(m2, len, "m2") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        let cfg = BlandAltmanConfig {
            loa_sd: if loa_sd > 0.0 { loa_sd } else { 1.96 },
            show_band: show_band != 0,
            ..BlandAltmanConfig::default()
        };
        apply_bland_altman(ax, &v1, &v2, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a native circular chord diagram for a row-major `n * n` flow `matrix` to subplot `axes_id`.
///
/// `labels` may be `NULL` (defaults to `"N0"`, `"N1"`, ...), or an array of `n` optional UTF-8 strings.
/// Pass `gap_deg < 0.0` for default (`1.2`) and `alpha <= 0.0` for default (`0.52`).
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_chord(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    matrix: *const f64,
    n: usize,
    labels: *const *const c_char,
    gap_deg: f64,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !gap_deg.is_finite() {
            return Err(format!("chord gap_deg must be finite, got {gap_deg}"));
        }
        if !alpha.is_finite() {
            return Err(format!("chord alpha must be finite, got {alpha}"));
        }
        let total = n
            .checked_mul(n)
            .ok_or_else(|| format!("chord matrix dimensions overflow: {n}x{n}"))?;
        let mat = unsafe { copy_f64_slice(matrix, total, "matrix") }?;
        let lbl_owned = if labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let lbl_refs: Vec<&str> = lbl_owned.iter().map(String::as_str).collect();

        let mut cfg = ChordConfig::default();
        if gap_deg >= 0.0 {
            cfg.gap_deg = gap_deg;
        }
        if alpha > 0.0 {
            cfg.alpha = (alpha as f32).clamp(0.0, 1.0);
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_chord(ax, &mat, n, &lbl_refs, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a native parallel coordinates plot to subplot `axes_id`.
///
/// `columns` is an array of `n_cols` UTF-8 column names (`n_cols >= 2`).
/// `rows_flat` is a row-major `n_rows * n_cols` matrix of observation values.
/// `group_ids` may be `NULL` (all rows belong to group `0`), or an array of `n_rows` group indices.
/// `group_labels` may be `NULL` (no legend labels), or an array of `n_groups` UTF-8 strings.
/// Pass `normalize != 0` to normalize each column to `[0, 1]`; pass `curved != 0` for smooth
/// cubic Catmull-Rom curves. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_parallel_coords(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    columns: *const *const c_char,
    n_cols: usize,
    rows_flat: *const f64,
    n_rows: usize,
    group_ids: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    normalize: i32,
    curved: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if n_cols < 2 {
            return Err(format!(
                "parallel_coords requires at least 2 columns, got {n_cols}"
            ));
        }
        if columns.is_null() {
            return Err("parallel_coords `columns` pointer is null".to_string());
        }
        let col_owned = unsafe { copy_cstr_array(columns, n_cols, "columns") }?;
        let col_refs: Vec<&str> = col_owned.iter().map(String::as_str).collect();

        let total = n_rows.checked_mul(n_cols).ok_or_else(|| {
            format!("parallel_coords matrix dimensions overflow: {n_rows}x{n_cols}")
        })?;
        let flat = unsafe { copy_f64_slice(rows_flat, total, "rows_flat") }?;
        let row_slices: Vec<&[f64]> = (0..n_rows)
            .map(|r| &flat[r * n_cols..(r + 1) * n_cols])
            .collect();

        let gids = if group_ids.is_null() {
            Vec::new()
        } else {
            unsafe { copy_usize_slice(group_ids, n_rows, MAX_F64_SLICE_LEN, "group_ids") }?
        };
        let glbl_owned = if group_labels.is_null() || n_groups == 0 {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?
        };
        let glbl_refs: Vec<&str> = glbl_owned.iter().map(String::as_str).collect();

        let cfg = ParallelCoordsConfig {
            normalize: normalize != 0,
            curved: curved != 0,
            ..ParallelCoordsConfig::default()
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_parallel_coords(ax, &col_refs, &row_slices, &gids, &glbl_refs, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a native radar / spider chart to subplot `axes_id`.
///
/// `axes_labels` may be `NULL` (defaults to `"V0"`, `"V1"`, ...) or an array of `n_axes` (`>= 3`)
/// UTF-8 labels. `series_labels` may be `NULL` or an array of `n_series` UTF-8 labels.
/// `series_flat` is a row-major `n_series * n_axes` array of values.
/// Pass `n_rings == 0` for default (`4`), `circular != 0` for circular grid rings,
/// `fill_alpha < 0.0` for default (`0.24`), and `fill_alpha == 0.0` for outline-only series.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_radar(
    fig: *mut PlotatoFigure,
    axes_id: u32,
    axes_labels: *const *const c_char,
    n_axes: usize,
    series_labels: *const *const c_char,
    series_flat: *const f64,
    n_series: usize,
    n_rings: u32,
    circular: i32,
    fill_alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !fill_alpha.is_finite() {
            return Err(format!("radar fill_alpha must be finite, got {fill_alpha}"));
        }
        if n_axes < 3 {
            return Err(format!("radar requires at least 3 axes, got {n_axes}"));
        }
        let total = n_series
            .checked_mul(n_axes)
            .ok_or_else(|| format!("radar matrix dimensions overflow: {n_series}x{n_axes}"))?;
        let flat = unsafe { copy_f64_slice(series_flat, total, "series_flat") }?;

        let ax_lbl_owned = if axes_labels.is_null() {
            Vec::new()
        } else {
            unsafe { copy_cstr_array(axes_labels, n_axes, "axes_labels") }?
        };
        let ax_lbl_refs: Vec<&str> = ax_lbl_owned.iter().map(String::as_str).collect();

        let ser_lbl_owned = if series_labels.is_null() {
            vec![String::new(); n_series]
        } else {
            unsafe { copy_cstr_array(series_labels, n_series, "series_labels") }?
        };
        let series_vec: Vec<(&str, &[f64])> = (0..n_series)
            .map(|s| {
                (
                    ser_lbl_owned[s].as_str(),
                    &flat[s * n_axes..(s + 1) * n_axes],
                )
            })
            .collect();

        let mut cfg = RadarConfig {
            circular: circular != 0,
            ..RadarConfig::default()
        };
        if n_rings > 0 {
            cfg.n_rings = n_rings as usize;
        }
        if fill_alpha == 0.0 {
            cfg.fill = false;
            cfg.fill_alpha = 0.0;
        } else if fill_alpha > 0.0 {
            cfg.fill = true;
            cfg.fill_alpha = (fill_alpha as f32).clamp(0.0, 1.0);
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(axes_id as usize)
            .ok_or_else(|| format!("unknown axes index {axes_id}"))?;
        apply_radar(ax, &ax_lbl_refs, &series_vec, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add Strogatz-style equilibrium and bifurcation markers to subplot `ax_idx`.
///
/// `stability_codes`: `1=Stable`, `-1=Unstable`, `0=Saddle`, `2=Bifurcation`.
/// `labels` may be `NULL` or an array of `n` optional UTF-8 strings.
/// `color` may be `NULL`/empty; `marker_size <= 0.0` uses default (`48.0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_fixed_points(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    stability_codes: *const i32,
    labels: *const *const c_char,
    n: usize,
    color: *const c_char,
    marker_size: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !marker_size.is_finite() {
            return Err(format!(
                "fixed_points marker_size must be finite, got {marker_size}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let codes = unsafe { copy_i32_slice(stability_codes, n, "stability_codes") }?;
        let lbls = if labels.is_null() {
            vec![String::new(); n]
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut points = Vec::with_capacity(n);
        for i in 0..n {
            let stability = StabilityKind::from_code(codes[i]).map_err(|e| e.to_string())?;
            let mut pt = FixedPoint::new(xs[i], ys[i], stability);
            if !lbls[i].trim().is_empty() {
                pt.label = Some(lbls[i].clone());
            }
            points.push(pt);
        }

        let mut cfg = FixedPointsConfig {
            color: parsed_color,
            ..FixedPointsConfig::default()
        };
        if marker_size > 0.0 {
            cfg.marker_size = marker_size;
        }
        apply_fixed_points(ax, &points, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a bifurcation branch `(x, y)` partitioned by `stable_flags` (`!= 0` stable, `0` unstable)
/// with zero-gap transition midpoints to subplot `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_bifurcation(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    stable_flags: *const i32,
    n: usize,
    color: *const c_char,
    linewidth: f64,
    mark_bifurcations: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!(
                "bifurcation linewidth must be finite, got {linewidth}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let flags = unsafe { copy_i32_slice(stable_flags, n, "stable_flags") }?;
        let stable: Vec<bool> = flags.into_iter().map(|v| v != 0).collect();
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = BifurcationConfig {
            color: parsed_color,
            mark_bifurcations: mark_bifurcations != 0,
            ..BifurcationConfig::default()
        };
        if linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_bifurcation(ax, &xs, &ys, &stable, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a phase-space trajectory `(x, y)` with normalized arc-length directional arrowheads
/// to subplot `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_trajectory(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    color: *const c_char,
    linewidth: f64,
    n_arrows: usize,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!(
                "trajectory linewidth must be finite, got {linewidth}"
            ));
        }
        let xs = unsafe { copy_f64_slice(x, n, "x") }?;
        let ys = unsafe { copy_f64_slice(y, n, "y") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = TrajectoryConfig {
            color: parsed_color,
            n_arrows,
            label: lbl_str,
            ..TrajectoryConfig::default()
        };
        if linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_trajectory(ax, &xs, &ys, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Apply a curated cartographic basemap preset (`"physical"`, `"dark"`, `"minimal"`,
/// `"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) to subplot `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_set_basemap(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    preset: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let preset_name = unsafe { cstr_nonempty(preset, "preset") }?
            .ok_or_else(|| "basemap preset must be non-null and non-empty".to_string())?;
        let parsed = BasemapPreset::from_name(&preset_name).map_err(|e| e.to_string())?;
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        ax.apply_basemap(parsed);
        Ok(())
    })
}

/// Add a global country-level choropleth over the bundled Natural Earth 110m countries
/// to subplot `ax_idx`.
///
/// Pass `NaN` for `vmin` and/or `vmax` to auto-scale from finite values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_country_choropleth(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    codes: *const *const c_char,
    values: *const f64,
    n: usize,
    colormap: *const c_char,
    vmin: f64,
    vmax: f64,
    missing_color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if vmin.is_infinite() || vmax.is_infinite() {
            return Err(format!(
                "choropleth vmin/vmax must be finite or NaN, got ({vmin}, {vmax})"
            ));
        }
        if n > 0 && codes.is_null() {
            return Err(format!("null pointer for `codes` with length {n}"));
        }
        let code_strs = unsafe { copy_cstr_array(codes, n, "codes") }?;
        let vals = unsafe { copy_f64_slice(values, n, "values") }?;
        let cmap_opt = unsafe { cstr_nonempty(colormap, "colormap") }?;
        let missing_opt = unsafe { cstr_nonempty(missing_color, "missing_color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_missing = missing_opt
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = ChoroplethConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            missing_color: parsed_missing,
            ..ChoroplethConfig::default()
        };
        if let Some(cm) = cmap_opt {
            cfg.colormap = cm;
        }

        let pairs: Vec<(&str, f64)> = code_strs
            .iter()
            .zip(vals.iter())
            .map(|(c, &v)| (c.as_str(), v))
            .collect();
        apply_country_choropleth(ax, &pairs, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Parse a GeoJSON document and add a choropleth keyed by `value_property` to subplot `ax_idx`.
///
/// Pass `NaN` for `vmin` and/or `vmax` to auto-scale from finite feature values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_geojson_choropleth(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    geojson: *const c_char,
    value_property: *const c_char,
    colormap: *const c_char,
    vmin: f64,
    vmax: f64,
    missing_color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if vmin.is_infinite() || vmax.is_infinite() {
            return Err(format!(
                "choropleth vmin/vmax must be finite or NaN, got ({vmin}, {vmax})"
            ));
        }
        let geojson_str = unsafe { cstr_nonempty(geojson, "geojson") }?
            .ok_or_else(|| "geojson must be non-null and non-empty".to_string())?;
        let prop_str = unsafe { cstr_optional(value_property, "value_property") }?
            .ok_or_else(|| "value_property must be non-null".to_string())?;
        let cmap_opt = unsafe { cstr_nonempty(colormap, "colormap") }?;
        let missing_opt = unsafe { cstr_nonempty(missing_color, "missing_color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_missing = missing_opt
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = ChoroplethConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            missing_color: parsed_missing,
            ..ChoroplethConfig::default()
        };
        if let Some(cm) = cmap_opt {
            cfg.colormap = cm;
        }

        apply_geojson_choropleth(ax, &geojson_str, &prop_str, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add an antimeridian-safe spherical great-circle geodesic between `(lon0, lat0)`
/// and `(lon1, lat1)` to subplot `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_great_circle(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    lon0: f64,
    lat0: f64,
    lon1: f64,
    lat1: f64,
    color: *const c_char,
    linewidth: f64,
    n_arrows: usize,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !linewidth.is_finite() {
            return Err(format!(
                "great_circle linewidth must be finite, got {linewidth}"
            ));
        }
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let lbl_str = unsafe { cstr_nonempty(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let mut cfg = GreatCircleConfig {
            color: parsed_color,
            arrows: n_arrows,
            label: lbl_str,
            ..GreatCircleConfig::default()
        };
        if linewidth > 0.0 {
            cfg.linewidth = linewidth;
        }
        apply_great_circle(ax, lon0, lat0, lon1, lat1, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add Tissot's indicatrix spherical circles of radius `radius_km` centered at
/// `(lons[i], lats[i])` to subplot `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_tissot(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    lons: *const f64,
    lats: *const f64,
    n: usize,
    radius_km: f64,
    color: *const c_char,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let lon_vec = unsafe { copy_f64_slice(lons, n, "lons") }?;
        let lat_vec = unsafe { copy_f64_slice(lats, n, "lats") }?;
        let col_str = unsafe { cstr_nonempty(color, "color") }?;
        let parsed_alpha = parse_opt_alpha(alpha, TissotConfig::default().alpha)?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_color = col_str
            .as_deref()
            .map(|c| parse_color_with_cycle(c, cycle).map_err(|e| e.to_string()))
            .transpose()?;

        let cfg = TissotConfig {
            facecolor: parsed_color,
            alpha: parsed_alpha,
            ..TissotConfig::default()
        };
        apply_tissot(ax, &lon_vec, &lat_vec, radius_km, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a crisp two-tone cartographic North arrow overlay at axes-fraction `(x_frac, y_frac)`
/// with size `size_frac` to subplot `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_north_arrow(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x_frac: f64,
    y_frac: f64,
    size_frac: f64,
    label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !x_frac.is_finite() || !y_frac.is_finite() || !size_frac.is_finite() {
            return Err("north_arrow x_frac, y_frac, and size_frac must be finite".to_string());
        }
        let lbl_opt = unsafe { cstr_optional(label, "label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;

        let mut cfg = NorthArrowConfig {
            x: x_frac,
            y: y_frac,
            ..NorthArrowConfig::default()
        };
        if size_frac != 0.0 {
            cfg.size = size_frac;
        }
        if let Some(lbl) = lbl_opt {
            cfg.label = lbl;
        }
        apply_north_arrow(ax, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Add a latitude-aware alternating cartographic geodesic scalebar overlay anchored
/// at axes-fraction `(x_frac, y_frac)` on subplot `ax_idx`.
///
/// Pass `length_km <= 0.0` or `NaN` for automatic nice distance selection.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_geo_scalebar(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x_frac: f64,
    y_frac: f64,
    length_km: f64,
    units: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !x_frac.is_finite() || !y_frac.is_finite() || length_km.is_infinite() {
            return Err(
                "geo_scalebar x_frac/y_frac must be finite and length_km must not be infinite"
                    .to_string(),
            );
        }
        let units_opt = unsafe { cstr_nonempty(units, "units") }?;
        let unit = match units_opt.as_deref() {
            Some(u) => ScalebarUnit::from_name(u).map_err(|e| e.to_string())?,
            None => ScalebarUnit::Km,
        };
        let length = if length_km.is_nan() || length_km <= 0.0 {
            None
        } else {
            Some(length_km / unit.km_per_unit())
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = GeoScalebarConfig {
            x: x_frac,
            y: y_frac,
            unit,
            length,
            ..GeoScalebarConfig::default()
        };
        apply_geo_scalebar(ax, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cstr(s: &str) -> CString {
        CString::new(s).expect("valid CString")
    }

    fn take_buffer_bytes(buf: PlotatoBuffer) -> Vec<u8> {
        assert!(!buf.ptr.is_null(), "expected non-null buffer");
        assert!(buf.len > 0, "expected non-empty buffer");
        let bytes = unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec();
        unsafe { plotato_free_buffer(buf) };
        bytes
    }

    fn take_buffer_string(buf: PlotatoBuffer) -> String {
        assert!(!buf.ptr.is_null(), "expected non-null buffer");
        assert!(buf.len > 0, "expected non-empty buffer");
        // Verify trailing NUL convenience byte for text buffers
        assert_eq!(unsafe { *buf.ptr.add(buf.len) }, 0);
        let s = String::from_utf8(unsafe { slice::from_raw_parts(buf.ptr, buf.len) }.to_vec())
            .expect("valid UTF-8");
        unsafe { plotato_free_buffer(buf) };
        s
    }

    fn last_error_string() -> Option<String> {
        let p = plotato_last_error();
        if p.is_null() {
            None
        } else {
            Some(
                unsafe { CStr::from_ptr(p) }
                    .to_str()
                    .expect("UTF-8 error")
                    .to_string(),
            )
        }
    }

    #[test]
    fn full_c_abi_lifecycle_and_all_exporters() {
        let fig = plotato_figure_new(2, 2, 7.0, 5.0, 120.0);
        assert!(!fig.is_null());
        assert!(last_error_string().is_none());

        // Subplot 0: Line + Scatter + Legend
        let x_line = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y_line = [0.5, 1.8, 1.2, 2.7, 2.4];
        let lbl_line = cstr("Signal");
        let col_line = cstr("#2b5b84");
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    0,
                    x_line.as_ptr(),
                    y_line.as_ptr(),
                    x_line.len(),
                    lbl_line.as_ptr(),
                    col_line.as_ptr(),
                    1.6,
                )
            },
            0
        );

        let x_sc = [0.5, 1.5, 2.5, 3.5];
        let y_sc = [1.0, 1.6, 2.0, 2.6];
        let lbl_sc = cstr("Samples");
        let col_sc = cstr("crimson");
        assert_eq!(
            unsafe {
                plotato_add_scatter(
                    fig,
                    0,
                    x_sc.as_ptr(),
                    y_sc.as_ptr(),
                    x_sc.len(),
                    28.0,
                    lbl_sc.as_ptr(),
                    col_sc.as_ptr(),
                )
            },
            0
        );
        let t0 = cstr("Line & Scatter");
        let xl0 = cstr("Time (s)");
        let yl0 = cstr("Amplitude");
        assert_eq!(
            unsafe { plotato_format_axes(fig, 0, t0.as_ptr(), xl0.as_ptr(), yl0.as_ptr()) },
            0
        );
        let loc0 = cstr("upper left");
        assert_eq!(unsafe { plotato_add_legend(fig, 0, loc0.as_ptr()) }, 0);

        // Subplot 1: Bar
        let x_bar = [0.0, 1.0, 2.0, 3.0];
        let h_bar = [2.4, 4.1, 3.3, 5.0];
        let lbl_bar = cstr("Counts");
        assert_eq!(
            unsafe {
                plotato_add_bar(
                    fig,
                    1,
                    x_bar.as_ptr(),
                    h_bar.as_ptr(),
                    x_bar.len(),
                    0.6,
                    lbl_bar.as_ptr(),
                    ptr::null(),
                )
            },
            0
        );
        let t1 = cstr("Bar Chart");
        assert_eq!(
            unsafe { plotato_format_axes(fig, 1, t1.as_ptr(), ptr::null(), ptr::null()) },
            0
        );

        // Subplot 2: Heatmap + Colorbar
        let z_grid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let cmap = cstr("Viridis");
        assert_eq!(
            unsafe { plotato_add_heatmap(fig, 2, z_grid.as_ptr(), 3, 3, cmap.as_ptr()) },
            0
        );
        let side = cstr("right");
        let cb_lbl = cstr("Intensity");
        assert_eq!(
            unsafe {
                plotato_add_colorbar(
                    fig,
                    2,
                    side.as_ptr(),
                    cmap.as_ptr(),
                    0.0,
                    8.0,
                    cb_lbl.as_ptr(),
                )
            },
            0
        );

        // Subplot 3: Default color + default linewidth line
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    3,
                    x_line.as_ptr(),
                    y_line.as_ptr(),
                    x_line.len(),
                    ptr::null(),
                    ptr::null(),
                    0.0,
                )
            },
            0
        );

        // JSON round-trip
        let json = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
        assert!(json.contains("Line & Scatter"));
        let json_c = cstr(&json);
        let cloned = unsafe { plotato_figure_from_json(json_c.as_ptr()) };
        assert!(!cloned.is_null());
        assert!(last_error_string().is_none());

        // Export SVG
        let svg = take_buffer_string(unsafe { plotato_render_svg(cloned) });
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("Line &amp; Scatter"));

        // Export PNG
        let png = take_buffer_bytes(unsafe { plotato_render_png(cloned, 100.0) });
        assert!(png.len() > 200);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        // Export PDF
        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(cloned) });
        assert!(pdf.len() > 200);
        assert!(pdf.starts_with(b"%PDF-"));

        // Export HTML
        let html = take_buffer_string(unsafe { plotato_render_html(cloned) });
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("<svg "));

        // Export portable embed HTML fragment
        let embed = take_buffer_string(unsafe { plotato_render_embed_html(cloned) });
        assert!(
            embed
                .trim_start()
                .starts_with("<div class=\"plotato-embed\"")
        );
        assert!(!embed.to_ascii_lowercase().contains("<!doctype"));
        assert!(embed.contains("<svg "));
        assert!(embed.contains("data-mp-action=\"download-png\""));

        let null_embed = unsafe { plotato_render_embed_html(ptr::null()) };
        assert!(null_embed.ptr.is_null());
        assert_eq!(null_embed.len, 0);
        assert!(last_error_string().unwrap().contains("null"));
        unsafe { plotato_free_buffer(null_embed) };

        unsafe {
            plotato_figure_free(cloned);
            plotato_figure_free(fig);
        }
    }

    #[test]
    fn null_pointer_and_invalid_argument_error_handling() {
        // Invalid grid dimensions
        assert!(plotato_figure_new(0, 1, 0.0, 0.0, 0.0).is_null());
        assert!(last_error_string().unwrap().contains("nrows"));

        // Invalid half-specified figure size
        assert!(plotato_figure_new(1, 1, 5.0, 0.0, 150.0).is_null());
        assert!(last_error_string().unwrap().contains("width_in"));

        // Null JSON input
        assert!(unsafe { plotato_figure_from_json(ptr::null()) }.is_null());
        assert!(last_error_string().unwrap().contains("null"));

        // Malformed JSON input
        let bad_json = cstr("{invalid");
        assert!(unsafe { plotato_figure_from_json(bad_json.as_ptr()) }.is_null());
        assert!(last_error_string().unwrap().contains("JSON"));

        // Null figure handle on mutators & renderers
        let x = [0.0, 1.0];
        let y = [1.0, 2.0];
        assert_ne!(
            unsafe {
                plotato_add_line(
                    ptr::null_mut(),
                    0,
                    x.as_ptr(),
                    y.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    1.0,
                )
            },
            0
        );
        assert!(last_error_string().unwrap().contains("null"));

        let empty_svg = unsafe { plotato_render_svg(ptr::null()) };
        assert!(empty_svg.ptr.is_null());
        assert_eq!(empty_svg.len, 0);
        assert!(last_error_string().unwrap().contains("null"));
        // Freeing empty/null buffer and null figure are safe no-ops
        unsafe {
            plotato_free_buffer(empty_svg);
            plotato_figure_free(ptr::null_mut());
        }

        // Valid figure with invalid axes index, null data pointer, bad colormap, bad location
        let fig = plotato_figure_new(1, 1, 0.0, 0.0, 0.0);
        assert!(!fig.is_null());

        assert_ne!(
            unsafe {
                plotato_add_line(
                    fig,
                    99,
                    x.as_ptr(),
                    y.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    1.0,
                )
            },
            0
        );
        assert!(last_error_string().unwrap().contains("unknown axes"));

        assert_ne!(
            unsafe {
                plotato_add_scatter(
                    fig,
                    0,
                    ptr::null(),
                    y.as_ptr(),
                    2,
                    16.0,
                    ptr::null(),
                    ptr::null(),
                )
            },
            0
        );
        assert!(last_error_string().unwrap().contains("null pointer"));

        let bad_cmap = cstr("NotARealCmap");
        assert_ne!(
            unsafe { plotato_add_heatmap(fig, 0, x.as_ptr(), 1, 2, bad_cmap.as_ptr()) },
            0
        );
        assert!(last_error_string().is_some());

        let bad_loc = cstr("somewhere_nowhere");
        assert_ne!(unsafe { plotato_add_legend(fig, 0, bad_loc.as_ptr()) }, 0);
        assert!(
            last_error_string()
                .unwrap()
                .contains("unknown legend location")
        );

        let bad_side = cstr("diagonal");
        assert_ne!(
            unsafe {
                plotato_add_colorbar(
                    fig,
                    0,
                    bad_side.as_ptr(),
                    ptr::null(),
                    0.0,
                    1.0,
                    ptr::null(),
                )
            },
            0
        );
        assert!(
            last_error_string()
                .unwrap()
                .contains("unknown colorbar side")
        );

        let bad_png = unsafe { plotato_render_png(fig, -10.0) };
        assert!(bad_png.ptr.is_null());
        assert!(last_error_string().unwrap().contains("invalid dpi"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ternary_and_card_c_abi_roundtrip() {
        let fig = plotato_figure_new(1, 2, 8.0, 4.0, 120.0);
        assert!(!fig.is_null());

        let tl = cstr("Clay (%)");
        let ll = cstr("Silt (%)");
        let rl = cstr("Sand (%)");
        assert_eq!(
            unsafe { plotato_set_ternary(fig, 0, 100.0, 5, tl.as_ptr(), ll.as_ptr(), rl.as_ptr()) },
            0
        );

        let t = [70.0, 30.0, 20.0];
        let l = [20.0, 50.0, 20.0];
        let r = [10.0, 20.0, 60.0];
        let col = cstr("#e8a355");
        assert_eq!(
            unsafe {
                plotato_add_ternary_scatter(
                    fig,
                    0,
                    t.as_ptr(),
                    l.as_ptr(),
                    r.as_ptr(),
                    t.len(),
                    col.as_ptr(),
                    28.0,
                )
            },
            0
        );

        let card_title = cstr("Simplex Note");
        let card_body = cstr("Rendered natively from C ABI.");
        let card_accent = cstr("#2b5b84");
        assert_eq!(
            unsafe {
                plotato_add_card(
                    fig,
                    1,
                    0.1,
                    0.2,
                    0.8,
                    0.5,
                    card_title.as_ptr(),
                    card_body.as_ptr(),
                    card_accent.as_ptr(),
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Clay (%)"));
        assert!(svg.contains("Simplex Note"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn figure_new_rejects_huge_and_overflowing_grids() {
        // u32 multiplication overflow
        assert!(plotato_figure_new(u32::MAX, 2, 0.0, 0.0, 0.0).is_null());
        let err = last_error_string().expect("overflow error");
        assert!(err.contains("overflow"), "unexpected error: {err}");

        // Exceeds MAX_SUBPLOTS without overflowing u32
        assert!(plotato_figure_new(200, 200, 0.0, 0.0, 0.0).is_null());
        let err = last_error_string().expect("cap error");
        assert!(err.contains("exceeds maximum"), "unexpected error: {err}");
    }

    #[test]
    fn copy_f64_slice_handles_zero_len_null_huge_and_unaligned() {
        // Zero-length slice with null pointer is valid and returns empty Vec
        let empty = unsafe { copy_f64_slice(ptr::null(), 0, "empty") }.unwrap();
        assert!(empty.is_empty());

        // Non-zero length with null pointer is rejected
        let null_err = unsafe { copy_f64_slice(ptr::null(), 4, "null_data") }.unwrap_err();
        assert!(null_err.contains("null pointer"));

        // Length above MAX_F64_SLICE_LEN is rejected before dereferencing
        let dummy = 1.0_f64;
        let huge_err =
            unsafe { copy_f64_slice(&dummy as *const f64, MAX_F64_SLICE_LEN + 1, "huge") }
                .unwrap_err();
        assert!(huge_err.contains("exceeds maximum"));

        // Unaligned pointer is safely copied via ptr::read_unaligned
        let expected = [1.25_f64, -2.5_f64, 3.75_f64, std::f64::consts::PI];
        let mut raw = vec![0u8; 1 + expected.len() * std::mem::size_of::<f64>()];
        for (i, &v) in expected.iter().enumerate() {
            let offset = 1 + i * std::mem::size_of::<f64>();
            raw[offset..offset + 8].copy_from_slice(&v.to_ne_bytes());
        }
        let unaligned_ptr = unsafe { raw.as_ptr().add(1) } as *const f64;
        assert!(
            !unaligned_ptr.is_aligned(),
            "test setup must use an unaligned f64 pointer"
        );
        let copied = unsafe { copy_f64_slice(unaligned_ptr, expected.len(), "unaligned") }.unwrap();
        assert_eq!(copied, expected);
    }

    #[test]
    fn zero_length_series_and_buffer_free_guards() {
        // Zero-length slices with NULL data pointers succeed via C ABI
        let fig = plotato_figure_new(1, 1, 0.0, 0.0, 0.0);
        assert!(!fig.is_null());
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    0,
                    ptr::null(),
                    ptr::null(),
                    0,
                    ptr::null(),
                    ptr::null(),
                    0.0,
                )
            },
            0
        );
        unsafe { plotato_figure_free(fig) };

        // plotato_free_buffer ignores null ptr or zero capacity safely
        unsafe {
            plotato_free_buffer(PlotatoBuffer::empty());
            plotato_free_buffer(PlotatoBuffer {
                ptr: ptr::NonNull::<u8>::dangling().as_ptr(),
                len: 0,
                cap: 0,
            });
        }

        // plotato_free_buffer safely frees a real allocation using len = 0 even if buf.len differs
        let mut buf = PlotatoBuffer::from_vec(vec![1u8, 2, 3, 4]);
        buf.len = usize::MAX;
        unsafe { plotato_free_buffer(buf) };
    }

    #[test]
    fn categorical_beeswarm_and_grouped_box_violin_c_abi_roundtrip() {
        let fig = plotato_figure_new(1, 3, 10.5, 3.6, 120.0);
        assert!(!fig.is_null());

        // Subplot 0: Beeswarm
        let swarm_vals = [1.0, 1.05, 1.1, 1.5, 2.0, 2.02, 2.1, 2.6];
        let swarm_lens = [4usize, 4usize];
        let g0 = cstr("Ctrl");
        let g1 = cstr("Treated");
        let g_ptrs = [g0.as_ptr(), g1.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_beeswarm(
                    fig,
                    0,
                    swarm_vals.as_ptr(),
                    swarm_lens.as_ptr(),
                    g_ptrs.as_ptr(),
                    2,
                    0.72,
                    24.0,
                    0,
                )
            },
            0
        );

        // Subplot 1 & 2: Grouped boxplot & grouped violin (2 categories x 2 hues)
        let c0 = cstr("Baseline");
        let c1 = cstr("Followup");
        let cat_ptrs = [c0.as_ptr(), c1.as_ptr()];
        let h0 = cstr("Cohort A");
        let h1 = cstr("Cohort B");
        let hue_ptrs = [h0.as_ptr(), h1.as_ptr()];
        let cell_vals = [
            1.0, 1.5, 2.0, 2.5, // h0, c0
            2.0, 2.4, 2.9, 3.3, // h0, c1
            1.3, 1.8, 2.3, 2.8, // h1, c0
            2.3, 2.8, 3.4, 3.9, // h1, c1
        ];
        let cell_lens = [4usize, 4, 4, 4];

        assert_eq!(
            unsafe {
                plotato_add_grouped_boxplot(
                    fig,
                    1,
                    cat_ptrs.as_ptr(),
                    2,
                    hue_ptrs.as_ptr(),
                    2,
                    cell_vals.as_ptr(),
                    cell_lens.as_ptr(),
                    0.78,
                    0,
                )
            },
            0
        );
        let loc = cstr("upper left");
        assert_eq!(unsafe { plotato_add_legend(fig, 1, loc.as_ptr()) }, 0);

        assert_eq!(
            unsafe {
                plotato_add_grouped_violin(
                    fig,
                    2,
                    cat_ptrs.as_ptr(),
                    2,
                    hue_ptrs.as_ptr(),
                    2,
                    cell_vals.as_ptr(),
                    cell_lens.as_ptr(),
                    0.80,
                    1,
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("Ctrl"));
        assert!(svg.contains("Treated"));
        assert!(svg.contains("Baseline"));
        assert!(svg.contains("Cohort A"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn treemap_sankey_and_curved_quiver_c_abi_roundtrip() {
        let fig = plotato_figure_new(1, 3, 12.0, 4.0, 120.0);
        assert!(!fig.is_null());

        // 0: Treemap
        let l0 = cstr("Compute");
        let l1 = cstr("Storage");
        let l2 = cstr("Network");
        let lbl_ptrs = [l0.as_ptr(), l1.as_ptr(), l2.as_ptr()];
        let vals = [55.0, 30.0, 15.0];
        assert_eq!(
            unsafe {
                plotato_add_treemap(
                    fig,
                    0,
                    lbl_ptrs.as_ptr(),
                    vals.as_ptr(),
                    vals.len(),
                    0.015,
                    1,
                )
            },
            0
        );

        // 1: Sankey
        let s0 = cstr("Budget");
        let s1 = cstr("Budget");
        let s2 = cstr("R&D");
        let t0 = cstr("R&D");
        let t1 = cstr("Ops");
        let t2 = cstr("Launch");
        let src_ptrs = [s0.as_ptr(), s1.as_ptr(), s2.as_ptr()];
        let dst_ptrs = [t0.as_ptr(), t1.as_ptr(), t2.as_ptr()];
        let flow_vals = [6.0, 4.0, 6.0];
        assert_eq!(
            unsafe {
                plotato_add_sankey(
                    fig,
                    1,
                    src_ptrs.as_ptr(),
                    dst_ptrs.as_ptr(),
                    flow_vals.as_ptr(),
                    flow_vals.len(),
                    0.0,
                    -1.0,
                    0.0,
                    1,
                )
            },
            0
        );

        // 2: Curved quiver
        let n = 8usize;
        let xg: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let yg = xg.clone();
        let mut u = vec![0.0; n * n];
        let mut v = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                u[r * n + c] = -yg[r];
                v[r * n + c] = xg[c];
            }
        }
        let cmap = cstr("Viridis");
        assert_eq!(
            unsafe {
                plotato_add_curved_quiver(
                    fig,
                    2,
                    xg.as_ptr(),
                    n,
                    yg.as_ptr(),
                    n,
                    u.as_ptr(),
                    v.as_ptr(),
                    1.0,
                    cmap.as_ptr(),
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Compute"));
        assert!(svg.contains("Budget"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        // Cycle rejection sets last error cleanly
        let ca = cstr("A");
        let cb = cstr("B");
        let cyc_src = [ca.as_ptr(), cb.as_ptr()];
        let cyc_dst = [cb.as_ptr(), ca.as_ptr()];
        let cyc_val = [1.0, 1.0];
        assert_ne!(
            unsafe {
                plotato_add_sankey(
                    fig,
                    1,
                    cyc_src.as_ptr(),
                    cyc_dst.as_ptr(),
                    cyc_val.as_ptr(),
                    2,
                    0.0,
                    -1.0,
                    0.0,
                    0,
                )
            },
            0
        );
        assert!(
            last_error_string()
                .unwrap()
                .contains("directed acyclic graph")
        );

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn raincloud_and_ridgeline_c_abi_roundtrip_and_error_guards() {
        let fig = plotato_figure_new(1, 2, 10.0, 4.2, 120.0);
        assert!(!fig.is_null());

        let vals = [
            -1.0, -0.5, 0.0, 0.2, 0.6, 1.1, // Group 0
            0.5, 1.0, 1.3, 1.8, 2.2, 2.5, 2.9, // Group 1
            1.8, 2.1, 2.6, 3.0, 3.4, // Group 2
        ];
        let lens = [6usize, 7usize, 5usize];
        let l0 = cstr("Alpha");
        let l1 = cstr("Beta");
        let l2 = cstr("Gamma");
        let lbl_ptrs = [l0.as_ptr(), l1.as_ptr(), l2.as_ptr()];

        // 0: Raincloud
        assert_eq!(
            unsafe {
                plotato_add_raincloud(
                    fig,
                    0,
                    vals.as_ptr(),
                    lens.as_ptr(),
                    lbl_ptrs.as_ptr(),
                    lens.len(),
                    1,
                    0.38,
                    1,
                    1,
                    1,
                )
            },
            0
        );

        // 1: Ridgeline
        let cmap = cstr("Viridis");
        assert_eq!(
            unsafe {
                plotato_add_ridgeline(
                    fig,
                    1,
                    vals.as_ptr(),
                    lens.as_ptr(),
                    lbl_ptrs.as_ptr(),
                    lens.len(),
                    1.5,
                    0.0,
                    1,
                    cmap.as_ptr(),
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Alpha"));
        assert!(svg.contains("Gamma"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 100.0) });
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        // Error guards: null pointers, NaN width/overlap, invalid colormap, length overflow
        assert_ne!(
            unsafe {
                plotato_add_raincloud(
                    ptr::null_mut(),
                    0,
                    vals.as_ptr(),
                    lens.as_ptr(),
                    ptr::null(),
                    lens.len(),
                    1,
                    0.38,
                    1,
                    0,
                    1,
                )
            },
            0
        );
        assert!(last_error_string().unwrap().contains("null"));

        assert_ne!(
            unsafe {
                plotato_add_raincloud(
                    fig,
                    0,
                    vals.as_ptr(),
                    lens.as_ptr(),
                    ptr::null(),
                    lens.len(),
                    1,
                    f64::NAN,
                    1,
                    0,
                    1,
                )
            },
            0
        );

        let bad_cmap = cstr("NoSuchColormapXYZ");
        assert_ne!(
            unsafe {
                plotato_add_ridgeline(
                    fig,
                    1,
                    vals.as_ptr(),
                    lens.as_ptr(),
                    ptr::null(),
                    lens.len(),
                    1.5,
                    0.0,
                    0,
                    bad_cmap.as_ptr(),
                )
            },
            0
        );
        assert!(last_error_string().is_some());

        let overflow_lens = [usize::MAX, 1usize];
        assert_ne!(
            unsafe {
                plotato_add_ridgeline(
                    fig,
                    1,
                    vals.as_ptr(),
                    overflow_lens.as_ptr(),
                    ptr::null(),
                    overflow_lens.len(),
                    1.5,
                    0.0,
                    0,
                    ptr::null(),
                )
            },
            0
        );
        assert!(last_error_string().unwrap().contains("overflow"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn stat_pub_plots_c_abi_roundtrip() {
        let fig = plotato_figure_new(2, 2, 10.0, 8.0, 120.0);
        assert!(!fig.is_null());

        // 0: Volcano
        let fc = [-2.4, -1.3, 0.2, 1.5, 2.9];
        let pvals = [1e-5, 0.01, 0.4, 0.02, 1e-7];
        let g0 = cstr("GENE_A");
        let g1 = cstr("GENE_B");
        let g2 = cstr("GENE_C");
        let g3 = cstr("GENE_D");
        let g4 = cstr("GENE_E");
        let gene_ptrs = [
            g0.as_ptr(),
            g1.as_ptr(),
            g2.as_ptr(),
            g3.as_ptr(),
            g4.as_ptr(),
        ];
        assert_eq!(
            unsafe {
                plotato_add_volcano(
                    fig,
                    0,
                    fc.as_ptr(),
                    pvals.as_ptr(),
                    gene_ptrs.as_ptr(),
                    fc.len(),
                    1.0,
                    0.05,
                    3,
                )
            },
            0
        );
        let loc = cstr("upper left");
        assert_eq!(unsafe { plotato_add_legend(fig, 0, loc.as_ptr()) }, 0);

        // 1: Bland-Altman (top-right)
        let m1 = [10.0, 12.2, 14.5, 16.8, 19.0, 21.4];
        let m2 = [9.7, 11.9, 14.2, 16.2, 18.6, 20.9];
        assert_eq!(
            unsafe {
                plotato_add_bland_altman(fig, 1, m1.as_ptr(), m2.as_ptr(), m1.len(), 1.96, 1)
            },
            0
        );

        // 2: Forest (bottom-left so study yticklabels sit on the outer left edge)
        let s0 = cstr("Trial 1");
        let s1 = cstr("Trial 2");
        let s2 = cstr("Trial 3");
        let study_ptrs = [s0.as_ptr(), s1.as_ptr(), s2.as_ptr()];
        let ests = [1.42, 1.15, 1.60];
        let lows = [1.10, 0.90, 1.22];
        let highs = [1.74, 1.45, 2.08];
        let wts = [15.0, 25.0, 10.0];
        assert_eq!(
            unsafe {
                plotato_add_forest(
                    fig,
                    2,
                    study_ptrs.as_ptr(),
                    ests.as_ptr(),
                    lows.as_ptr(),
                    highs.as_ptr(),
                    wts.as_ptr(),
                    ests.len(),
                    1.0,
                    1,
                )
            },
            0
        );

        // 3: Q-Q Plot (bottom-right)
        let samples = [-1.9, -1.2, -0.7, -0.3, 0.0, 0.4, 0.8, 1.3, 1.8, 2.2];
        assert_eq!(
            unsafe { plotato_add_qqplot(fig, 3, samples.as_ptr(), samples.len(), 1, 0.95) },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("GENE_E"));
        assert!(svg.contains("Trial 1"));
        assert!(svg.contains("Theoretical Quantiles"));
        assert!(svg.contains("Mean:"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        // Error case: qqplot with < 2 samples sets last error cleanly
        let one = [1.0];
        assert_ne!(
            unsafe { plotato_add_qqplot(fig, 2, one.as_ptr(), 1, 1, 0.95) },
            0
        );
        assert!(last_error_string().unwrap().contains("at least 2"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn chord_parallel_coords_and_radar_c_abi_roundtrip() {
        let fig = plotato_figure_new(1, 3, 12.0, 4.0, 120.0);
        assert!(!fig.is_null());

        // 0: Chord diagram
        let c_mat = [
            0.0, 5.0, 2.0, //
            3.0, 0.0, 4.0, //
            1.0, 6.0, 0.0, //
        ];
        let n0 = cstr("Alpha");
        let n1 = cstr("Beta");
        let n2 = cstr("Gamma");
        let node_ptrs = [n0.as_ptr(), n1.as_ptr(), n2.as_ptr()];
        assert_eq!(
            unsafe { plotato_add_chord(fig, 0, c_mat.as_ptr(), 3, node_ptrs.as_ptr(), 1.5, 0.5) },
            0
        );

        // 1: Parallel coordinates
        let col0 = cstr("F1");
        let col1 = cstr("F2");
        let col2 = cstr("F3");
        let col_ptrs = [col0.as_ptr(), col1.as_ptr(), col2.as_ptr()];
        let rows_flat = [
            1.0, 10.0, 0.2, //
            2.0, 15.0, 0.4, //
            5.0, 30.0, 0.9, //
        ];
        let gids = [0usize, 0, 1];
        let g0 = cstr("Class A");
        let g1 = cstr("Class B");
        let glbl_ptrs = [g0.as_ptr(), g1.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_parallel_coords(
                    fig,
                    1,
                    col_ptrs.as_ptr(),
                    3,
                    rows_flat.as_ptr(),
                    3,
                    gids.as_ptr(),
                    glbl_ptrs.as_ptr(),
                    2,
                    1,
                    1,
                )
            },
            0
        );
        let loc = cstr("upper right");
        assert_eq!(unsafe { plotato_add_legend(fig, 1, loc.as_ptr()) }, 0);

        // 2: Radar chart
        let a0 = cstr("Speed");
        let a1 = cstr("Power");
        let a2 = cstr("Range");
        let a3 = cstr("Cost");
        let ax_ptrs = [a0.as_ptr(), a1.as_ptr(), a2.as_ptr(), a3.as_ptr()];
        let s0 = cstr("Run 1");
        let s1 = cstr("Run 2");
        let ser_ptrs = [s0.as_ptr(), s1.as_ptr()];
        let radar_flat = [
            0.8, 0.6, 0.9, 0.7, //
            0.5, 0.9, 0.6, 0.85, //
        ];
        assert_eq!(
            unsafe {
                plotato_add_radar(
                    fig,
                    2,
                    ax_ptrs.as_ptr(),
                    4,
                    ser_ptrs.as_ptr(),
                    radar_flat.as_ptr(),
                    2,
                    4,
                    0,
                    0.25,
                )
            },
            0
        );
        assert_eq!(unsafe { plotato_add_legend(fig, 2, loc.as_ptr()) }, 0);

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Alpha"));
        assert!(svg.contains("F1"));
        assert!(svg.contains("Class A"));
        assert!(svg.contains("Speed"));
        assert!(svg.contains("Run 1"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        // Validation error check: radar with < 3 axes returns -1 and populates last error
        assert_ne!(
            unsafe {
                plotato_add_radar(
                    fig,
                    2,
                    ax_ptrs.as_ptr(),
                    2,
                    ser_ptrs.as_ptr(),
                    radar_flat.as_ptr(),
                    1,
                    4,
                    0,
                    0.25,
                )
            },
            0
        );
        assert!(last_error_string().unwrap().contains("at least 3 axes"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn figure_and_axes_config_c_abi() {
        let fig = plotato_figure_new(2, 2, 8.0, 6.0, 120.0);
        assert!(!fig.is_null());

        // Themes: light, dark, paper, presentation + error on unknown
        for name in ["light", "paper", "presentation", "dark"] {
            let t = cstr(name);
            assert_eq!(unsafe { plotato_set_theme(fig, t.as_ptr()) }, 0);
        }
        assert_eq!(unsafe { (*fig).spec().theme.name.as_str() }, "dark");
        let bad_theme = cstr("cyberpunk_unknown");
        assert_ne!(unsafe { plotato_set_theme(fig, bad_theme.as_ptr()) }, 0);
        assert!(last_error_string().unwrap().contains("unknown theme"));

        // Suptitle set & clear
        let st = cstr("Wave 4B Overview");
        assert_eq!(unsafe { plotato_figure_set_suptitle(fig, st.as_ptr()) }, 0);
        assert_eq!(
            unsafe { (*fig).spec().suptitle.as_deref() },
            Some("Wave 4B Overview")
        );
        assert_eq!(unsafe { plotato_figure_set_suptitle(fig, ptr::null()) }, 0);
        assert!(unsafe { (*fig).spec().suptitle.is_none() });
        assert_eq!(unsafe { plotato_figure_set_suptitle(fig, st.as_ptr()) }, 0);

        // Spacing: positive sets, negative/NaN leaves unchanged, inf errors
        assert_eq!(unsafe { plotato_figure_set_spacing(fig, 12.0, 18.0) }, 0);
        assert_eq!(unsafe { (*fig).spec().grid.wspace_pt }, Some(12.0));
        assert_eq!(unsafe { (*fig).spec().grid.hspace_pt }, Some(18.0));
        assert_eq!(
            unsafe { plotato_figure_set_spacing(fig, -1.0, f64::NAN) },
            0
        );
        assert_eq!(unsafe { (*fig).spec().grid.wspace_pt }, Some(12.0));
        assert_eq!(unsafe { (*fig).spec().grid.hspace_pt }, Some(18.0));
        assert_ne!(
            unsafe { plotato_figure_set_spacing(fig, f64::INFINITY, 10.0) },
            0
        );

        // Limits: full set, NaN unchanged, partial single-bound override
        assert_eq!(
            unsafe { plotato_set_axes_limits(fig, 0, 0.0, 10.0, -5.0, 5.0) },
            0
        );
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.xlim },
            Some((0.0, 10.0))
        );
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.ylim },
            Some((-5.0, 5.0))
        );
        assert_eq!(
            unsafe { plotato_set_axes_limits(fig, 0, 2.0, f64::NAN, f64::NAN, 8.0) },
            0
        );
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.xlim },
            Some((2.0, 10.0))
        );
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.ylim },
            Some((-5.0, 8.0))
        );
        assert_ne!(
            unsafe { plotato_set_axes_limits(fig, 0, f64::INFINITY, 10.0, f64::NAN, f64::NAN) },
            0
        );

        // Scale: xscale, yscale, NULL/empty unchanged, bad scale error
        let s_log = cstr("log");
        let s_symlog = cstr("symlog");
        let s_dt = cstr("datetime");
        assert_eq!(
            unsafe { plotato_set_axes_scale(fig, 0, s_log.as_ptr(), s_symlog.as_ptr()) },
            0
        );
        assert_eq!(
            unsafe { &(*fig).spec().axes_ref(0).unwrap().config.xscale },
            &ScaleKind::Log { base: 10.0 }
        );
        assert!(matches!(
            unsafe { &(*fig).spec().axes_ref(0).unwrap().config.yscale },
            ScaleKind::Symlog { .. }
        ));
        assert_eq!(
            unsafe { plotato_set_axes_scale(fig, 1, s_dt.as_ptr(), ptr::null()) },
            0
        );
        assert_eq!(
            unsafe { &(*fig).spec().axes_ref(1).unwrap().config.xscale },
            &ScaleKind::DateTime
        );
        assert_eq!(
            unsafe { &(*fig).spec().axes_ref(1).unwrap().config.yscale },
            &ScaleKind::Linear
        );
        let bad_scale = cstr("warp_drive");
        assert_ne!(
            unsafe { plotato_set_axes_scale(fig, 1, bad_scale.as_ptr(), ptr::null()) },
            0
        );

        // Grid toggle
        assert_eq!(unsafe { plotato_set_axes_grid(fig, 0, 0) }, 0);
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.grid_x },
            Some(false)
        );
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.grid_y },
            Some(false)
        );
        assert_eq!(unsafe { plotato_set_axes_grid(fig, 0, 1) }, 0);
        assert_eq!(
            unsafe { (*fig).spec().axes_ref(0).unwrap().config.grid_x },
            Some(true)
        );

        // Date format (x=0, y=1, custom format + tz_offset, adaptive NULL format, bad axis)
        let dfmt = cstr("%Y-%m-%d");
        assert_eq!(
            unsafe { plotato_set_axes_date_format(fig, 1, 0, dfmt.as_ptr(), 3600) },
            0
        );
        assert_eq!(
            unsafe { &(*fig).spec().axes_ref(1).unwrap().config.x_formatter },
            &Some(FormatterSpec::DateTime {
                format: Some("%Y-%m-%d".to_string()),
                tz_offset_secs: 3600,
            })
        );
        assert_eq!(
            unsafe { plotato_set_axes_date_format(fig, 1, 1, ptr::null(), -18000) },
            0
        );
        assert_eq!(
            unsafe { &(*fig).spec().axes_ref(1).unwrap().config.y_formatter },
            &Some(FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: -18000,
            })
        );
        assert_ne!(
            unsafe { plotato_set_axes_date_format(fig, 1, 2, dfmt.as_ptr(), 0) },
            0
        );
        assert!(last_error_string().unwrap().contains("axis must be 0"));

        // Render datetime subplot to verify SVG output
        let t_x = [1_704_067_200.0, 1_704_153_600.0, 1_704_240_000.0];
        let t_y = [10.0, 14.0, 12.0];
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    1,
                    t_x.as_ptr(),
                    t_y.as_ptr(),
                    t_x.len(),
                    ptr::null(),
                    ptr::null(),
                    1.5,
                )
            },
            0
        );
        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("Wave 4B Overview"));
        assert!(svg.contains("2024-01-"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn core_series_annotations_styled_opts_and_series_colorbar_c_abi() {
        let fig = plotato_figure_new(2, 3, 12.0, 7.5, 110.0);
        assert!(!fig.is_null());

        // Subplot 0: hist + annotation
        let hvals = [-1.2, -0.4, 0.0, 0.2, 0.5, 0.8, 1.1, 1.5, 2.0, 0.3];
        let hlbl = cstr("Samples");
        let hcol = cstr("#3b82f6");
        assert_eq!(
            unsafe {
                plotato_add_hist(
                    fig,
                    0,
                    hvals.as_ptr(),
                    hvals.len(),
                    0,
                    1,
                    hlbl.as_ptr(),
                    hcol.as_ptr(),
                )
            },
            0
        );
        let note = cstr("Peak Density");
        assert_eq!(
            unsafe { plotato_add_annotation(fig, 0, note.as_ptr(), 0.4, 0.35, 9.5, hcol.as_ptr()) },
            0
        );
        // Null text rejected
        assert_ne!(
            unsafe { plotato_add_annotation(fig, 0, ptr::null(), 0.0, 0.0, 0.0, ptr::null()) },
            0
        );

        // Subplot 1: errorbar + fill_between + styled line
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y = [1.0, 2.2, 1.8, 3.1, 2.7];
        let yerr = [0.2, 0.3, 0.25, 0.35, 0.2];
        let ylo = [0.7, 1.8, 1.5, 2.7, 2.3];
        let yhi = [1.3, 2.6, 2.1, 3.5, 3.1];
        let fb_lbl = cstr("CI Band");
        let eb_lbl = cstr("Obs");
        assert_eq!(
            unsafe {
                plotato_add_fill_between(
                    fig,
                    1,
                    x.as_ptr(),
                    ylo.as_ptr(),
                    yhi.as_ptr(),
                    x.len(),
                    fb_lbl.as_ptr(),
                    ptr::null(),
                    0.3,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_errorbar(
                    fig,
                    1,
                    x.as_ptr(),
                    y.as_ptr(),
                    yerr.as_ptr(),
                    x.len(),
                    eb_lbl.as_ptr(),
                    ptr::null(),
                    1.4,
                )
            },
            0
        );
        let ls = cstr("--");
        let mk = cstr("^");
        let step = cstr("post");
        let line_opts = PlotatoLineOpts {
            linestyle: ls.as_ptr(),
            marker: mk.as_ptr(),
            alpha: 0.85,
            step: step.as_ptr(),
        };
        let sl_lbl = cstr("Step Fit");
        assert_eq!(
            unsafe {
                plotato_add_line_styled(
                    fig,
                    1,
                    x.as_ptr(),
                    y.as_ptr(),
                    x.len(),
                    sl_lbl.as_ptr(),
                    ptr::null(),
                    1.5,
                    &line_opts,
                )
            },
            0
        );

        // Subplot 2: styled scatter with c_values + series_colorbar (series_idx = -1)
        let sc_c = [10.0, 25.0, 40.0, 60.0, 80.0];
        let sc_mk = cstr("D");
        let sc_cmap = cstr("Viridis");
        let sc_opts = PlotatoScatterOpts {
            marker: sc_mk.as_ptr(),
            alpha: 0.9,
            c_values: sc_c.as_ptr(),
            cmap: sc_cmap.as_ptr(),
        };
        assert_eq!(
            unsafe {
                plotato_add_scatter_styled(
                    fig,
                    2,
                    x.as_ptr(),
                    y.as_ptr(),
                    x.len(),
                    36.0,
                    ptr::null(),
                    ptr::null(),
                    &sc_opts,
                )
            },
            0
        );
        let cb_lbl_sc = cstr("Score");
        assert_eq!(
            unsafe { plotato_add_series_colorbar(fig, 2, -1, ptr::null(), cb_lbl_sc.as_ptr()) },
            0
        );

        // Subplot 3: styled horizontal stacked bar with hatch + category labels
        let bx = [0.0, 1.0, 2.0];
        let bh = [3.0, 5.0, 4.0];
        let bbot = [0.5, 1.0, 0.2];
        let hatch = cstr("/");
        let cat0 = cstr("East");
        let cat1 = cstr("West");
        let cat2 = cstr("North");
        let cat_ptrs = [cat0.as_ptr(), cat1.as_ptr(), cat2.as_ptr()];
        let bar_opts = PlotatoBarOpts {
            horizontal: 1,
            bottoms: bbot.as_ptr(),
            hatch: hatch.as_ptr(),
            category_labels: cat_ptrs.as_ptr(),
        };
        assert_eq!(
            unsafe {
                plotato_add_bar_styled(
                    fig,
                    3,
                    bx.as_ptr(),
                    bh.as_ptr(),
                    bx.len(),
                    0.6,
                    ptr::null(),
                    ptr::null(),
                    &bar_opts,
                )
            },
            0
        );

        // Subplot 4: styled heatmap with explicit vmin/vmax, extent, origin_lower, bilinear + series_colorbar
        let hm_z = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let interp = cstr("bilinear");
        let hm_opts = PlotatoHeatmapOpts {
            vmin: -1.0,
            vmax: 9.0,
            has_extent: 1,
            extent: [0.0, 10.0, 0.0, 20.0],
            origin_lower: 1,
            interpolation: interp.as_ptr(),
        };
        let cmap_pl = cstr("Plasma");
        assert_eq!(
            unsafe {
                plotato_add_heatmap_styled(fig, 4, hm_z.as_ptr(), 3, 3, cmap_pl.as_ptr(), &hm_opts)
            },
            0
        );
        let hm_cb_lbl = cstr("Heat");
        assert_eq!(
            unsafe { plotato_add_series_colorbar(fig, 4, 0, ptr::null(), hm_cb_lbl.as_ptr()) },
            0
        );

        // Subplot 5: filled contour with extend="both" + series_colorbar
        let cx = [0.0, 1.0, 2.0, 3.0];
        let cy = [0.0, 1.0, 2.0];
        let cz = [
            0.0, 1.0, 2.0, 1.0, //
            1.0, 3.0, 4.0, 2.0, //
            0.5, 2.0, 3.0, 1.5, //
        ];
        let c_levels = [0.5, 1.5, 2.5, 3.5];
        let ext_both = cstr("both");
        assert_eq!(
            unsafe {
                plotato_add_contour(
                    fig,
                    5,
                    cx.as_ptr(),
                    cy.as_ptr(),
                    cz.as_ptr(),
                    cy.len(),
                    cx.len(),
                    c_levels.as_ptr(),
                    c_levels.len(),
                    1,
                    ext_both.as_ptr(),
                    sc_cmap.as_ptr(),
                    0.9,
                )
            },
            0
        );
        let c_cb_lbl = cstr("Elevation");
        assert_eq!(
            unsafe { plotato_add_series_colorbar(fig, 5, -1, ptr::null(), c_cb_lbl.as_ptr()) },
            0
        );

        // Verify series_colorbar derived exact ranges and contour extend
        let guides = unsafe { &(*fig).spec().guides };
        assert_eq!(guides.len(), 3);
        match &guides[0] {
            GuideSpec::Colorbar {
                colormap,
                vmin,
                vmax,
                ..
            } => {
                assert_eq!(colormap, "Viridis");
                assert_eq!(*vmin, 10.0);
                assert_eq!(*vmax, 80.0);
            }
            other => panic!("expected scatter colorbar, got {other:?}"),
        }
        match &guides[1] {
            GuideSpec::Colorbar {
                colormap,
                vmin,
                vmax,
                ..
            } => {
                assert_eq!(colormap, "Plasma");
                assert_eq!(*vmin, -1.0);
                assert_eq!(*vmax, 9.0);
            }
            other => panic!("expected heatmap colorbar, got {other:?}"),
        }
        match &guides[2] {
            GuideSpec::Colorbar {
                colormap,
                vmin,
                vmax,
                extend,
                ..
            } => {
                assert_eq!(colormap, "Viridis");
                assert_eq!(*vmin, 0.5);
                assert_eq!(*vmax, 3.5);
                assert_eq!(*extend, ColorbarExtend::Both);
            }
            other => panic!("expected contour colorbar, got {other:?}"),
        }

        // Error cases for series_colorbar & options
        assert_ne!(
            unsafe { plotato_add_series_colorbar(fig, 0, -1, ptr::null(), ptr::null()) },
            0
        );
        assert!(
            last_error_string()
                .unwrap()
                .contains("no colormapped series")
        );
        assert_ne!(
            unsafe { plotato_add_series_colorbar(fig, 0, 0, ptr::null(), ptr::null()) },
            0
        );
        assert!(last_error_string().unwrap().contains("not colormapped"));
        assert_ne!(
            unsafe { plotato_add_series_colorbar(fig, 0, 99, ptr::null(), ptr::null()) },
            0
        );
        assert!(last_error_string().unwrap().contains("out of bounds"));

        let bad_ext = cstr("invalid_extend");
        assert_ne!(
            unsafe {
                plotato_add_contour(
                    fig,
                    5,
                    cx.as_ptr(),
                    cy.as_ptr(),
                    cz.as_ptr(),
                    cy.len(),
                    cx.len(),
                    ptr::null(),
                    0,
                    1,
                    bad_ext.as_ptr(),
                    ptr::null(),
                    1.0,
                )
            },
            0
        );
        assert!(
            last_error_string()
                .unwrap()
                .contains("unknown contour extend")
        );

        // Render full 2x3 figure to SVG, PDF, and CPU PNG
        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Peak Density"));
        assert!(svg.contains("Score"));
        assert!(svg.contains("Heat"));
        assert!(svg.contains("Elevation"));
        assert!(svg.contains("East"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ffi_spine_bounds_inbounds_and_font_registration() {
        let fig = plotato_figure_new(1, 2, 8.0, 3.6, 120.0);
        assert!(!fig.is_null());

        // Subplot 0: Tufte spine bounds + partial NaN update
        let x = [0.0, 5.0, 10.0];
        let y = [0.0, 50.0, 100.0];
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    0,
                    x.as_ptr(),
                    y.as_ptr(),
                    x.len(),
                    ptr::null(),
                    ptr::null(),
                    0.0,
                )
            },
            0
        );
        assert_eq!(
            unsafe { plotato_set_axes_limits(fig, 0, 0.0, 10.0, 0.0, 100.0) },
            0
        );
        assert_eq!(
            unsafe { plotato_set_axes_spine_bounds(fig, 0, 2.0, 8.0, f64::NAN, f64::NAN) },
            0
        );
        assert_eq!(
            unsafe { plotato_set_axes_spine_bounds(fig, 0, f64::NAN, f64::NAN, 20.0, 80.0) },
            0
        );
        assert_eq!(
            unsafe { plotato_set_axes_spine_bounds(fig, 0, 1.0, f64::NAN, f64::NAN, 90.0) },
            0
        );
        let ax0 = unsafe { &(*fig).spec().axes[0] };
        assert_eq!(ax0.config.x_bounds, Some((1.0, 8.0)));
        assert_eq!(ax0.config.y_bounds, Some((20.0, 90.0)));
        assert_eq!(ax0.config.xlim, Some((0.0, 10.0)));
        assert_eq!(ax0.config.ylim, Some((0.0, 100.0)));

        // Non-finite spine bounds rejected
        assert_eq!(
            unsafe {
                plotato_set_axes_spine_bounds(fig, 0, f64::INFINITY, 8.0, f64::NAN, f64::NAN)
            },
            -1
        );
        assert!(last_error_string().unwrap().contains("finite"));

        // Subplot 1: 1D inbounds toggle
        let xs = [0.0, 2.0, 3.0, 4.0, 10.0];
        let ys = [-500.0, 10.0, 15.0, 20.0, 500.0];
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    1,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    xs.len(),
                    ptr::null(),
                    ptr::null(),
                    0.0,
                )
            },
            0
        );
        assert_eq!(
            unsafe { plotato_set_axes_limits(fig, 1, 2.0, 4.0, f64::NAN, f64::NAN) },
            0
        );
        assert_eq!(unsafe { plotato_set_axes_inbounds(fig, 1, 1) }, 0);
        assert!(unsafe { (*fig).spec().axes[1].config.inbounds });

        let svg_inbounds = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg_inbounds.contains("<svg"));
        assert!(!svg_inbounds.contains(">500</text>"));
        assert!(!svg_inbounds.contains(">-500</text>"));

        assert_eq!(unsafe { plotato_set_axes_inbounds(fig, 1, 0) }, 0);
        assert!(!unsafe { (*fig).spec().axes[1].config.inbounds });

        // Font registration FFI: null/empty/missing fail with -1, empty dir returns 0
        assert_eq!(unsafe { plotato_register_font_file(ptr::null()) }, -1);
        assert_eq!(unsafe { plotato_register_font_dir(ptr::null()) }, -1);
        let missing = cstr("/nonexistent/plotato_ffi_missing.ttf");
        assert_eq!(unsafe { plotato_register_font_file(missing.as_ptr()) }, -1);
        assert!(last_error_string().is_some());

        let empty_dir =
            std::env::temp_dir().join(format!("plotato_ffi_empty_fonts_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&empty_dir);
        let empty_dir_c = cstr(empty_dir.to_str().unwrap());
        assert_eq!(
            unsafe { plotato_register_font_dir(empty_dir_c.as_ptr()) },
            0
        );
        let _ = std::fs::remove_dir_all(&empty_dir);

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ffi_dynamical_systems_fixed_points_bifurcation_trajectory() {
        let fig = plotato_figure_new(1, 3, 11.0, 3.8, 120.0);
        assert!(!fig.is_null());

        // Subplot 0: fixed points across all 4 codes
        let fx = [-1.0, 0.0, 1.0, 2.0];
        let fy = [0.0, 0.0, 0.0, 0.5];
        let codes = [1_i32, -1, 0, 2];
        let l0 = cstr("Sink");
        let l1 = cstr("Source");
        let l2 = cstr("Saddle");
        let l3 = cstr("SN");
        let lbl_ptrs = [l0.as_ptr(), l1.as_ptr(), l2.as_ptr(), l3.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_fixed_points(
                    fig,
                    0,
                    fx.as_ptr(),
                    fy.as_ptr(),
                    codes.as_ptr(),
                    lbl_ptrs.as_ptr(),
                    fx.len(),
                    ptr::null(),
                    52.0,
                )
            },
            0
        );
        // Invalid stability code returns -1
        let bad_code = [9_i32];
        assert_eq!(
            unsafe {
                plotato_add_fixed_points(
                    fig,
                    0,
                    fx.as_ptr(),
                    fy.as_ptr(),
                    bad_code.as_ptr(),
                    ptr::null(),
                    1,
                    ptr::null(),
                    0.0,
                )
            },
            -1
        );
        assert!(
            last_error_string()
                .unwrap()
                .contains("invalid stability code")
        );

        // Subplot 1: bifurcation branch
        let bx = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let by = [0.0, 0.0, 0.0, 0.0, 0.0];
        let bstab = [1_i32, 1, 0, 0, 0];
        let bcol = cstr("#1e293b");
        assert_eq!(
            unsafe {
                plotato_add_bifurcation(
                    fig,
                    1,
                    bx.as_ptr(),
                    by.as_ptr(),
                    bstab.as_ptr(),
                    bx.len(),
                    bcol.as_ptr(),
                    2.2,
                    1,
                )
            },
            0
        );

        // Subplot 2: trajectory with directional arrows
        let tx = [0.0, 0.8, 1.4, 1.8, 2.0];
        let ty = [0.0, 0.9, 1.2, 0.8, 0.1];
        let tlbl = cstr("Orbit");
        let tcol = cstr("#2b5b84");
        assert_eq!(
            unsafe {
                plotato_add_trajectory(
                    fig,
                    2,
                    tx.as_ptr(),
                    ty.as_ptr(),
                    tx.len(),
                    tcol.as_ptr(),
                    1.8,
                    3,
                    tlbl.as_ptr(),
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Sink"));
        assert!(svg.contains("Saddle"));
        assert!(svg.contains("SN"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ffi_geo_basemap_choropleth_geodesic_tissot_north_arrow_scalebar() {
        let fig = plotato_figure_new(1, 2, 12.0, 4.8, 110.0);
        assert!(!fig.is_null());

        // Subplot 0: basemap + country choropleth + great circle + north arrow + auto scalebar
        let preset_phys = cstr("physical");
        assert_eq!(
            unsafe { plotato_set_basemap(fig, 0, preset_phys.as_ptr()) },
            0
        );
        let bad_preset = cstr("no_such_basemap");
        assert_eq!(
            unsafe { plotato_set_basemap(fig, 0, bad_preset.as_ptr()) },
            -1
        );
        assert!(last_error_string().unwrap().contains("invalid basemap"));

        let c_usa = cstr("USA");
        let c_fra = cstr("FRA");
        let c_jpn = cstr("JPN");
        let code_ptrs = [c_usa.as_ptr(), c_fra.as_ptr(), c_jpn.as_ptr()];
        let vals = [12.5, 45.0, 88.0];
        let cmap_v = cstr("Viridis");
        let miss_col = cstr("#d8d4cc");
        assert_eq!(
            unsafe {
                plotato_add_country_choropleth(
                    fig,
                    0,
                    code_ptrs.as_ptr(),
                    vals.as_ptr(),
                    vals.len(),
                    cmap_v.as_ptr(),
                    f64::NAN,
                    f64::NAN,
                    miss_col.as_ptr(),
                )
            },
            0
        );

        let route_col = cstr("#e11d48");
        let route_lbl = cstr("NYC -> Tokyo");
        assert_eq!(
            unsafe {
                plotato_add_great_circle(
                    fig,
                    0,
                    -74.006,
                    40.7128,
                    139.6917,
                    35.6895,
                    route_col.as_ptr(),
                    2.0,
                    2,
                    route_lbl.as_ptr(),
                )
            },
            0
        );
        let na_lbl = cstr("N");
        assert_eq!(
            unsafe { plotato_add_north_arrow(fig, 0, 0.92, 0.86, 0.10, na_lbl.as_ptr()) },
            0
        );
        let km_u = cstr("km");
        assert_eq!(
            unsafe { plotato_add_geo_scalebar(fig, 0, 0.08, 0.08, 0.0, km_u.as_ptr()) },
            0
        );

        // Subplot 1: voyager basemap + geojson choropleth + tissot + explicit miles scalebar
        let preset_voy = cstr("voyager");
        assert_eq!(
            unsafe { plotato_set_basemap(fig, 1, preset_voy.as_ptr()) },
            0
        );
        let gj = cstr(
            r#"{"type":"FeatureCollection","features":[{"type":"Feature","properties":{"val":25.0},"geometry":{"type":"Polygon","coordinates":[[[-15,35],[15,35],[15,55],[-15,55],[-15,35]]]}},{"type":"Feature","properties":{"val":75.0},"geometry":{"type":"Polygon","coordinates":[[[15,35],[45,35],[45,55],[15,55],[15,35]]]}}]}"#,
        );
        let prop = cstr("val");
        let cmap_p = cstr("Plasma");
        assert_eq!(
            unsafe {
                plotato_add_geojson_choropleth(
                    fig,
                    1,
                    gj.as_ptr(),
                    prop.as_ptr(),
                    cmap_p.as_ptr(),
                    0.0,
                    100.0,
                    ptr::null(),
                )
            },
            0
        );

        let tlons = [-60.0, 0.0, 60.0];
        let tlats = [-20.0, 0.0, 40.0];
        let tcol = cstr("#2563eb");
        assert_eq!(
            unsafe {
                plotato_add_tissot(
                    fig,
                    1,
                    tlons.as_ptr(),
                    tlats.as_ptr(),
                    tlons.len(),
                    500.0,
                    tcol.as_ptr(),
                    0.35,
                )
            },
            0
        );

        let mi_u = cstr("mi");
        assert_eq!(
            unsafe { plotato_add_geo_scalebar(fig, 1, 0.08, 0.08, 1000.0, mi_u.as_ptr()) },
            0
        );

        // Error checks: infinite vmin, bad units, bad radius_km
        assert_eq!(
            unsafe {
                plotato_add_country_choropleth(
                    fig,
                    0,
                    code_ptrs.as_ptr(),
                    vals.as_ptr(),
                    vals.len(),
                    ptr::null(),
                    f64::INFINITY,
                    f64::NAN,
                    ptr::null(),
                )
            },
            -1
        );
        let bad_unit = cstr("furlongs");
        assert_eq!(
            unsafe { plotato_add_geo_scalebar(fig, 1, 0.08, 0.08, 0.0, bad_unit.as_ptr()) },
            -1
        );
        assert_eq!(
            unsafe {
                plotato_add_tissot(
                    fig,
                    1,
                    tlons.as_ptr(),
                    tlats.as_ptr(),
                    tlons.len(),
                    -10.0,
                    ptr::null(),
                    0.35,
                )
            },
            -1
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("km"));
        assert!(svg.contains("mi"));

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        unsafe { plotato_figure_free(fig) };
    }
}
