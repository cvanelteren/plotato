//! C ABI and foreign-language FFI layer for Plotato (`libplotato_ffi`).
//!
//! All exported symbols are null-checked and panic-safe (`std::panic::catch_unwind`).
//! Errors are stored in a thread-local buffer retrievable via [`plotato_last_error`].

mod ffi_advanced_geo;
mod ffi_bio;
mod ffi_export_compose_cvd;
mod ffi_format_guides;
mod ffi_grammar;
mod ffi_sci_chem;
mod ffi_series;
mod ffi_streaming;
mod json_parse;
#[cfg(test)]
mod tests;

pub use ffi_advanced_geo::*;
pub use ffi_bio::*;
pub use ffi_export_compose_cvd::*;
pub use ffi_format_guides::*;
pub use ffi_grammar::*;
pub use ffi_sci_chem::*;
pub use ffi_series::*;
pub use ffi_streaming::*;

pub(crate) mod prelude {
    pub(crate) use plotato_core::{
        AbcConfig, AnnotationSpec, AxesProjection, AxesSpec, BasemapPreset, BeeswarmConfig,
        BifurcationConfig, BlandAltmanConfig, CardSpec, ChordConfig, ChoroplethConfig,
        ColorbarExtend, ComposeNode, ComposeOptions, CurvedQuiverConfig, DEFAULT_STREAM_MAX_POINTS,
        DatashadeAgg, DatashadeConfig, DatashadeHow, DownsampleMethod, FigureSpec, FixedPoint,
        FixedPointsConfig, ForestConfig, ForestEntry, FormatterSpec, GeoProjection,
        GeoRasterConfig, GeoRasterExtent, GeoScalebarConfig, GreatCircleConfig, GroupedBoxConfig,
        GroupedViolinConfig, GuideSpec, GuideTarget, Interpolation, LabelPlacementConfig,
        LabelPlacementInput, LegendLocation, NorthArrowConfig, ParallelCoordsConfig, QqPlotConfig,
        RadarConfig, RaincloudConfig, RasterInterp, RidgelineConfig, SankeyConfig, SankeyFlow,
        ScaleKind, ScalebarUnit, SeriesSpec, Side, StabilityKind, StepMode, StreamConfig,
        StreamRegistry, TernaryConfig, TissotConfig, TrajectoryConfig, TreemapConfig,
        VolcanoConfig, apply_adjust_text, apply_adjust_text_with_bounds, apply_beeswarm_with_theme,
        apply_bifurcation, apply_bland_altman, apply_card, apply_chord, apply_country_choropleth,
        apply_curved_quiver, apply_datashade_categorical, apply_datashade_lines,
        apply_datashade_points, apply_fixed_points, apply_forest, apply_geo_raster,
        apply_geo_scalebar, apply_geojson_choropleth, apply_great_circle, apply_grouped_boxplot,
        apply_grouped_violin, apply_north_arrow, apply_parallel_coords, apply_qqplot, apply_radar,
        apply_raincloud, apply_ridgeline, apply_sankey, apply_ternary_frame, apply_tissot,
        apply_trajectory, apply_treemap, apply_volcano, barycentric_to_cartesian_slice,
        bio::{
            AlterationKind, ChromosomeSpec, CircosConfig, CircosTrackKind, CircosTrackPoint,
            CircosTrackSpec, CoverageTrack, Cytoband, CytometryGateConfig, CytometryPlotMode,
            DendrogramOrientation, DistanceMetric, DoseCurveInput, DoseResponseConfig, Exon,
            ExonKind, GeneModel, GeneTrackConfig, KmConfig, KmGroupInput, LinkageMethod,
            LogicleParams, ManhattanConfig, MiamiConfig, OncoPrintConfig, PhyloConfig,
            PhyloLayoutKind, RamachandranConfig, RamachandranResidue, RecistResponse,
            ScRnaDotPlotConfig, SeqAlphabet, SeqLogoConfig, SpliceJunction, StatBracket,
            StatBracketConfig, Strand, SwimmerConfig, SwimmerEvent, SwimmerEventKind,
            SwimmerPatient, SyntenyRibbon, UpSetConfig, UpSetSortBy, WaterfallConfig,
            WaterfallEntry, apply_circos_ideogram, apply_cytometry_gate, apply_dendrogram,
            apply_dose_response, apply_gene_track, apply_kaplan_meier, apply_manhattan,
            apply_miami, apply_oncoprint, apply_phylo_tree, apply_ramachandran, apply_risk_table,
            apply_scrna_dotplot, apply_seqlogo, apply_stat_brackets, apply_swimmer,
            apply_upset_bars, apply_upset_matrix, apply_upset_set_sizes, apply_waterfall,
            compute_upset_intersections, hierarchical_cluster, mann_whitney_u_pvalue, parse_newick,
            welch_ttest_pvalue,
        },
        chem::{
            ArrheniusConfig, ArrheniusMode, BodeConfig, ConnectorStyle, CvConvention,
            CyclicVoltammetryConfig, EnergyBracket, EnergyDiagramConfig, EnergyPathway,
            EnergyState, IrMode, IrSpectrumConfig, Molecule2D, Molecule2DConfig, MoleculePlacement,
            MsMirrorConfig, NmrSpectrumConfig, NyquistConfig, TieLineConfig, apply_arrhenius,
            apply_bode_magnitude, apply_bode_phase, apply_cyclic_voltammetry, apply_energy_diagram,
            apply_ir_spectrum, apply_molecule2d, apply_ms_mirror, apply_nmr_spectrum,
            apply_nyquist, apply_tie_line,
        },
        compose_grid, compose_specs, compute_hexbin, is_dark_theme, parse_stream_color,
        sci_proj::{
            AxisSegment, DEFAULT_AZIM_DEG, DEFAULT_ELEV_DEG, HyperbolicTiling, IpfTriangleConfig,
            PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig, QuaternaryConfig,
            QuaternaryLineConfig, QuaternaryScatterConfig, SkewTConfig, SkewTSoundingConfig,
            SmithConfig, SmithImpedanceConfig, StereonetConfig, StereonetKind,
            StereonetPlanesConfig, StereonetPolesConfig, apply_ipf_triangle,
            apply_poincare_geodesics, apply_poincare_grid, apply_poincare_nodes,
            apply_quaternary_frame, apply_quaternary_line, apply_quaternary_scatter,
            apply_skewt_grid, apply_skewt_sounding, apply_smith_grid, apply_smith_impedance,
            apply_stereonet_grid, apply_stereonet_planes, apply_stereonet_poles,
            apply_stereonet_small_circle, compute_segment_ratios, configure_broken_x_axes,
            configure_broken_y_axes,
        },
    };
    pub(crate) use plotato_layout::{
        AxesLayout, CheckOptions, Rect, check_figure_with, solve_layout,
    };
    pub(crate) use plotato_style::{
        Color, CvdType, HatchPattern, JournalPreset, LineStyle, MarkerShape, TextAlign, Theme,
        format_chem_formula, parse_color_with_cycle, simulate_cvd_rgb, simulate_cvd_rgba_buffer,
    };
    pub(crate) use std::cell::RefCell;
    pub(crate) use std::ffi::{CStr, CString, c_char};
    pub(crate) use std::mem::ManuallyDrop;
    pub(crate) use std::panic::{AssertUnwindSafe, catch_unwind};
    pub(crate) use std::ptr;
    pub(crate) use std::slice;
}

use prelude::*;

thread_local! {
    pub(crate) static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub(crate) fn set_last_error(msg: impl AsRef<str>) {
    let sanitized = msg.as_ref().replace('\0', " ");
    let cstr = CString::new(sanitized)
        .unwrap_or_else(|_| CString::new("plotato error").expect("static CString"));
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(cstr);
    });
}

pub(crate) fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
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
    pub(crate) spec: FigureSpec,
    pub(crate) streams: StreamRegistry,
}

impl PlotatoFigure {
    /// Construct a new FFI figure handle from a [`FigureSpec`].
    pub(crate) fn from_spec(spec: FigureSpec) -> Self {
        Self {
            spec,
            streams: StreamRegistry::new(),
        }
    }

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

    pub(crate) fn from_vec(mut bytes: Vec<u8>) -> Self {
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

    pub(crate) fn from_utf8_string(s: String) -> Self {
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
pub(crate) const MAX_F64_SLICE_LEN: usize = (isize::MAX as usize) / std::mem::size_of::<f64>();

/// Maximum number of `String` elements whose total byte size fits within `isize::MAX`.
pub(crate) const MAX_CSTR_ARRAY_LEN: usize = (isize::MAX as usize) / std::mem::size_of::<String>();

/// Upper bound on categorical groups or `(n_hues * n_categories)` cells accepted across FFI.
pub(crate) const MAX_CATEGORICAL_CELLS: usize = 10_000;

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
    match s.trim().to_ascii_lowercase().as_str() {
        "right" | "r" => Ok(Side::Right),
        "left" | "l" => Ok(Side::Left),
        "top" | "t" => Ok(Side::Top),
        "bottom" | "b" => Ok(Side::Bottom),
        _ => Err(format!("unknown colorbar side: {s}")),
    }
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
        "logicle" | "biexp" | "biexponential" => Ok(ScaleKind::logicle_default()),
        _ => Err(format!("unknown scale kind: {name}")),
    }
}

pub(crate) fn parse_step_mode(s: &str) -> Result<StepMode, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "" | "none" | "false" => Ok(StepMode::None),
        "pre" | "steps-pre" => Ok(StepMode::Pre),
        "mid" | "steps-mid" => Ok(StepMode::Mid),
        "post" | "steps" | "steps-post" => Ok(StepMode::Post),
        _ => Err(format!("unknown step mode: {s}")),
    }
}

pub(crate) fn parse_interpolation(s: &str) -> Result<Interpolation, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nearest" | "none" => Ok(Interpolation::Nearest),
        "bilinear" | "linear" => Ok(Interpolation::Bilinear),
        _ => Err(format!("unknown interpolation: {s}")),
    }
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

pub(crate) fn axes_data_bounds(ax: &AxesSpec) -> (Option<(f64, f64)>, Option<(f64, f64)>) {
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

/// Borrow a non-null [`PlotatoFigure`] pointer immutably, returning an error if null.
///
/// # Safety
/// If `fig` is non-null, it must be properly aligned and valid for shared reads for `'a`.
#[inline]
pub(crate) unsafe fn with_fig<'a>(fig: *const PlotatoFigure) -> Result<&'a PlotatoFigure, String> {
    unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())
}

/// Borrow a non-null [`PlotatoFigure`] pointer mutably, returning an error if null.
///
/// # Safety
/// If `fig` is non-null, it must be properly aligned and exclusively accessible for `'a`.
#[inline]
pub(crate) unsafe fn with_fig_mut<'a>(
    fig: *mut PlotatoFigure,
) -> Result<&'a mut PlotatoFigure, String> {
    unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())
}

pub(crate) fn run_status<F: FnOnce() -> Result<(), String>>(f: F) -> i32 {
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

pub(crate) fn run_count<F: FnOnce() -> Result<i32, String>>(f: F) -> i32 {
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

pub(crate) fn run_ptr<T, F: FnOnce() -> Result<*mut T, String>>(f: F) -> *mut T {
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

pub(crate) fn run_buffer<F: FnOnce() -> Result<PlotatoBuffer, String>>(f: F) -> PlotatoBuffer {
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

#[cfg(test)]
mod bounds_tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn copy_cstr_array_handles_zero_null_mixed_invalid_utf8_unaligned_and_huge_bounds() {
        // Zero length returns empty regardless of pointer
        assert!(
            unsafe { copy_cstr_array(ptr::null(), 0, "labels") }
                .unwrap()
                .is_empty()
        );
        let dummy = CString::new("unused").unwrap();
        let dummy_ptr = dummy.as_ptr();
        assert!(
            unsafe { copy_cstr_array(&dummy_ptr, 0, "labels") }
                .unwrap()
                .is_empty()
        );

        // Null pointer with small n returns n empty strings
        assert_eq!(
            unsafe { copy_cstr_array(ptr::null(), 3, "labels") }.unwrap(),
            vec![String::new(), String::new(), String::new()]
        );

        // Oversized length rejects cleanly without panic or abort (both null and non-null)
        let err_max = unsafe { copy_cstr_array(ptr::null(), MAX_CSTR_ARRAY_LEN + 1, "labels") }
            .expect_err("length exceeding MAX_CSTR_ARRAY_LEN must fail");
        assert!(err_max.contains("exceeds maximum"));

        let err_usize_max = unsafe { copy_cstr_array(ptr::null(), usize::MAX, "labels") }
            .expect_err("usize::MAX must fail");
        assert!(err_usize_max.contains("exceeds maximum"));

        let err_non_null_huge =
            unsafe { copy_cstr_array(&dummy_ptr, MAX_CSTR_ARRAY_LEN + 1, "labels") }
                .expect_err("non-null oversized length must fail before reading");
        assert!(err_non_null_huge.contains("exceeds maximum"));

        // Allocator-rejected capacity inside MAX_CSTR_ARRAY_LEN fails via try_reserve_exact
        let err_oom = unsafe { copy_cstr_array(ptr::null(), MAX_CSTR_ARRAY_LEN, "labels") }
            .expect_err("MAX_CSTR_ARRAY_LEN allocation must fail via try_reserve_exact");
        assert!(err_oom.contains("failed to allocate"));

        // Mixed valid C strings and NULL entries preserve NULL as ""
        let s0 = CString::new("alpha").unwrap();
        let s2 = CString::new("gamma").unwrap();
        let arr = [s0.as_ptr(), ptr::null(), s2.as_ptr()];
        assert_eq!(
            unsafe { copy_cstr_array(arr.as_ptr(), arr.len(), "labels") }.unwrap(),
            vec!["alpha".to_string(), String::new(), "gamma".to_string()]
        );

        // Unaligned array of pointers reads safely via read_unaligned
        let elem_bytes = std::mem::size_of::<*const c_char>();
        let mut raw_buf = vec![0_u8; elem_bytes * 2 + 1];
        unsafe {
            let unaligned = raw_buf.as_mut_ptr().add(1) as *mut *const c_char;
            unaligned.write_unaligned(s0.as_ptr());
            unaligned.add(1).write_unaligned(s2.as_ptr());
            assert_eq!(
                copy_cstr_array(unaligned as *const *const c_char, 2, "unaligned").unwrap(),
                vec!["alpha".to_string(), "gamma".to_string()]
            );
        }

        // Invalid UTF-8 entry fails cleanly
        let bad = [0xff_u8, 0x00_u8];
        let bad_arr = [s0.as_ptr(), bad.as_ptr() as *const c_char];
        let err_utf8 = unsafe { copy_cstr_array(bad_arr.as_ptr(), bad_arr.len(), "labels") }
            .expect_err("invalid UTF-8 must fail");
        assert!(err_utf8.contains("invalid UTF-8"));
    }

    #[test]
    fn with_fig_and_with_fig_mut_reject_null_and_borrow_valid_handles() {
        let null_const: *const PlotatoFigure = ptr::null();
        let null_mut: *mut PlotatoFigure = ptr::null_mut();
        assert_eq!(
            unsafe { with_fig(null_const) }.err().as_deref(),
            Some("fig pointer is null")
        );
        assert_eq!(
            unsafe { with_fig_mut(null_mut) }.err().as_deref(),
            Some("fig pointer is null")
        );

        let mut fig = PlotatoFigure::from_spec(FigureSpec::default());
        let expected_axes = fig.spec().axes.len();
        let fig_ptr: *mut PlotatoFigure = &mut fig;
        assert_eq!(
            unsafe { with_fig(fig_ptr) }.unwrap().spec().axes.len(),
            expected_axes
        );
        unsafe { with_fig_mut(fig_ptr) }.unwrap().spec_mut().dpi = 144.0;
        assert_eq!(fig.spec().dpi, 144.0);
    }
}
