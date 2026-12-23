//! C ABI and foreign-language FFI layer for Plotato (`libplotato_ffi`).
//!
//! All exported symbols are null-checked and panic-safe (`std::panic::catch_unwind`).
//! Errors are stored in a thread-local buffer retrievable via [`plotato_last_error`].

use plotato_core::{
    AbcConfig, AnnotationSpec, AxesProjection, AxesSpec, BasemapPreset, BeeswarmConfig,
    BifurcationConfig, BlandAltmanConfig, CardSpec, ChordConfig, ChoroplethConfig, ColorbarExtend,
    ComposeNode, ComposeOptions, CurvedQuiverConfig, DatashadeAgg, DatashadeConfig, DatashadeHow,
    FigureSpec, FixedPoint, FixedPointsConfig, ForestConfig, ForestEntry, FormatterSpec,
    GeoProjection, GeoRasterConfig, GeoRasterExtent, GeoScalebarConfig, GreatCircleConfig,
    GroupedBoxConfig, GroupedViolinConfig, GuideSpec, GuideTarget, Interpolation,
    LabelPlacementConfig, LabelPlacementInput, LegendLocation, NorthArrowConfig,
    ParallelCoordsConfig, QqPlotConfig, RadarConfig, RaincloudConfig, RasterInterp,
    RidgelineConfig, SankeyConfig, SankeyFlow, ScaleKind, ScalebarUnit, SeriesSpec, Side,
    StabilityKind, StepMode, TernaryConfig, TissotConfig, TrajectoryConfig, TreemapConfig,
    VolcanoConfig, apply_adjust_text, apply_adjust_text_with_bounds, apply_beeswarm_with_theme,
    apply_bifurcation, apply_bland_altman, apply_card, apply_chord, apply_country_choropleth,
    apply_curved_quiver, apply_datashade_categorical, apply_datashade_lines,
    apply_datashade_points, apply_fixed_points, apply_forest, apply_geo_raster, apply_geo_scalebar,
    apply_geojson_choropleth, apply_great_circle, apply_grouped_boxplot, apply_grouped_violin,
    apply_north_arrow, apply_parallel_coords, apply_qqplot, apply_radar, apply_raincloud,
    apply_ridgeline, apply_sankey, apply_ternary_frame, apply_tissot, apply_trajectory,
    apply_treemap, apply_volcano, barycentric_to_cartesian_slice,
    bio::{
        AlterationKind, ChromosomeSpec, CircosConfig, CircosTrackKind, CircosTrackPoint,
        CircosTrackSpec, CoverageTrack, Cytoband, CytometryGateConfig, CytometryPlotMode,
        DendrogramOrientation, DistanceMetric, DoseCurveInput, DoseResponseConfig, Exon, ExonKind,
        GeneModel, GeneTrackConfig, KmConfig, KmGroupInput, LinkageMethod, LogicleParams,
        ManhattanConfig, MiamiConfig, OncoPrintConfig, PhyloConfig, PhyloLayoutKind,
        RamachandranConfig, RamachandranResidue, RecistResponse, ScRnaDotPlotConfig, SeqAlphabet,
        SeqLogoConfig, SpliceJunction, StatBracket, StatBracketConfig, Strand, SwimmerConfig,
        SwimmerEvent, SwimmerEventKind, SwimmerPatient, SyntenyRibbon, UpSetConfig, UpSetSortBy,
        WaterfallConfig, WaterfallEntry, apply_circos_ideogram, apply_cytometry_gate,
        apply_dendrogram, apply_dose_response, apply_gene_track, apply_kaplan_meier,
        apply_manhattan, apply_miami, apply_oncoprint, apply_phylo_tree, apply_ramachandran,
        apply_risk_table, apply_scrna_dotplot, apply_seqlogo, apply_stat_brackets, apply_swimmer,
        apply_upset_bars, apply_upset_matrix, apply_upset_set_sizes, apply_waterfall,
        compute_upset_intersections, hierarchical_cluster, mann_whitney_u_pvalue, parse_newick,
        welch_ttest_pvalue,
    },
    chem::{
        ArrheniusConfig, ArrheniusMode, BodeConfig, ConnectorStyle, CvConvention,
        CyclicVoltammetryConfig, EnergyBracket, EnergyDiagramConfig, EnergyPathway, EnergyState,
        IrMode, IrSpectrumConfig, Molecule2D, Molecule2DConfig, MoleculePlacement, MsMirrorConfig,
        NmrSpectrumConfig, NyquistConfig, TieLineConfig, apply_arrhenius, apply_bode_magnitude,
        apply_bode_phase, apply_cyclic_voltammetry, apply_energy_diagram, apply_ir_spectrum,
        apply_molecule2d, apply_ms_mirror, apply_nmr_spectrum, apply_nyquist, apply_tie_line,
    },
    compose_grid, compose_specs, compute_hexbin, is_dark_theme,
    sci_proj::{
        AxisSegment, DEFAULT_AZIM_DEG, DEFAULT_ELEV_DEG, HyperbolicTiling, IpfTriangleConfig,
        PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig, QuaternaryConfig,
        QuaternaryLineConfig, QuaternaryScatterConfig, SkewTConfig, SkewTSoundingConfig,
        SmithConfig, SmithImpedanceConfig, StereonetConfig, StereonetKind, StereonetPlanesConfig,
        StereonetPolesConfig, apply_ipf_triangle, apply_poincare_geodesics, apply_poincare_grid,
        apply_poincare_nodes, apply_quaternary_frame, apply_quaternary_line,
        apply_quaternary_scatter, apply_skewt_grid, apply_skewt_sounding, apply_smith_grid,
        apply_smith_impedance, apply_stereonet_grid, apply_stereonet_planes, apply_stereonet_poles,
        apply_stereonet_small_circle, compute_segment_ratios, configure_broken_x_axes,
        configure_broken_y_axes,
    },
};
use plotato_layout::{AxesLayout, CheckOptions, Rect, check_figure_with, solve_layout};
use plotato_style::{
    Color, CvdType, HatchPattern, JournalPreset, LineStyle, MarkerShape, TextAlign, Theme,
    format_chem_formula, parse_color_with_cycle, simulate_cvd_rgb, simulate_cvd_rgba_buffer,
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
        "logicle" | "biexp" | "biexponential" => Ok(ScaleKind::logicle_default()),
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

/// Atomically apply an RFC 6902 JSON Patch string to a figure in place.
///
/// If any operation fails or the resulting `FigureSpec` fails schema/invariant
/// validation, `fig` is left completely untouched and `-1` is returned with an
/// error diagnostic stored in [`plotato_last_error`].
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_apply_patch(
    fig: *mut PlotatoFigure,
    patch_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if patch_json.is_null() {
            return Err("patch_json pointer is null".to_string());
        }
        let patch_str = unsafe { CStr::from_ptr(patch_json) }
            .to_str()
            .map_err(|e| format!("invalid UTF-8 in patch_json: {e}"))?;
        fig.spec.apply_patch(patch_str).map_err(|e| e.to_string())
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
/// `"asinh"`, `"logicle"`, `"datetime"`, etc.). Passing `NULL` or `""` leaves the corresponding scale unchanged.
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
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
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
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            bounds_override: None,
            exclude_from_bounds: false,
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
            source_len: None,
            source_indices: None,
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
            source_len: None,
            source_indices: None,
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
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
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
            linestyles: None,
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
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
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
            source_len: None,
            source_indices: None,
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
        let png = match plotato_render_wgpu::render_png(&fig.spec, effective_dpi) {
            Ok(bytes) => bytes,
            Err(
                plotato_render_wgpu::WgpuError::NoAdapter
                | plotato_render_wgpu::WgpuError::Device(_),
            ) => plotato_render_wgpu::render_png_cpu(&fig.spec, effective_dpi)
                .map_err(|e| e.to_string())?,
            Err(e) => return Err(e.to_string()),
        };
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

/// Reproject a 2D geographic scalar raster (`nrows * ncols`, row-major) onto subplot `ax_idx`'s
/// map projection (all 51 projections) via inverse-projection scanlines and add a transparent-masked
/// raster series.
///
/// Pass `NaN` for `vmin`, `vmax`, and/or `nodata` to auto-scale / disable sentinel masking.
/// Pass `0` for `out_rows` or `out_cols` to use the default resolution (`256 x 512`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_geo_raster(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    values: *const f64,
    nrows: usize,
    ncols: usize,
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
    colormap: *const c_char,
    vmin: f64,
    vmax: f64,
    interp: *const c_char,
    nodata: f64,
    out_rows: usize,
    out_cols: usize,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if vmin.is_infinite() || vmax.is_infinite() {
            return Err(format!(
                "geo_raster vmin/vmax must be finite or NaN, got ({vmin}, {vmax})"
            ));
        }
        if nodata.is_infinite() {
            return Err(format!(
                "geo_raster nodata must be finite or NaN, got {nodata}"
            ));
        }
        if !alpha.is_finite() {
            return Err(format!("geo_raster alpha must be finite, got {alpha}"));
        }
        let n = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("geo_raster dimensions {nrows}x{ncols} overflow"))?;
        let data = unsafe { copy_f64_slice(values, n, "values") }?;
        let cmap_opt = unsafe { cstr_nonempty(colormap, "colormap") }?;
        let interp_opt = unsafe { cstr_nonempty(interp, "interp") }?;
        let parsed_interp = match interp_opt.as_deref() {
            Some(s) => RasterInterp::from_name(s)
                .ok_or_else(|| format!("unknown geo_raster interpolation `{s}`"))?,
            None => RasterInterp::Bilinear,
        };

        let mut cfg = GeoRasterConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            interp: parsed_interp,
            nodata: (!nodata.is_nan()).then_some(nodata),
            out_rows: if out_rows == 0 { 256 } else { out_rows },
            out_cols: if out_cols == 0 { 512 } else { out_cols },
            alpha: alpha.clamp(0.0, 1.0) as f32,
            ..GeoRasterConfig::default()
        };
        if let Some(cm) = cmap_opt {
            cfg.colormap = cm;
        }

        let extent = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        apply_geo_raster(ax, &data, nrows, ncols, extent, &cfg, &theme)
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

fn parse_opt_cycle_color(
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
        for &id in &ids_raw {
            if !seen.insert(id) {
                return Err(format!("duplicate axes id {id} in broken axes"));
            }
            if fig.spec.axes_ref(id).is_none() {
                return Err(format!("unknown axes index {id}"));
            }
        }
        let segments: Vec<AxisSegment> = los
            .into_iter()
            .zip(his)
            .map(|(lo, hi)| AxisSegment::new(lo, hi))
            .collect();

        let theme = fig.spec.effective_theme();
        let mut temp_axes: Vec<AxesSpec> = ids_raw
            .iter()
            .map(|&id| fig.spec.axes_ref(id).expect("checked").clone())
            .collect();
        if is_y != 0 {
            configure_broken_y_axes(&mut temp_axes, &segments, diagonal_slash_size, &theme);
        } else {
            configure_broken_x_axes(&mut temp_axes, &segments, diagonal_slash_size, &theme);
        }
        for (&id, updated) in ids_raw.iter().zip(temp_axes) {
            *fig.spec.axes_mut(id).expect("checked") = updated;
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

/// Compute two-sample Welch's t-test two-sided p-value (returns `NaN` if invalid/insufficient).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_welch_ttest_pvalue(
    a: *const f64,
    na: usize,
    b: *const f64,
    nb: usize,
) -> f64 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| -> Result<f64, String> {
        let va = unsafe { copy_f64_slice(a, na, "a") }?;
        let vb = unsafe { copy_f64_slice(b, nb, "b") }?;
        Ok(welch_ttest_pvalue(&va, &vb).unwrap_or(f64::NAN))
    })) {
        Ok(Ok(p)) => p,
        Ok(Err(err)) => {
            set_last_error(err);
            f64::NAN
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            f64::NAN
        }
    }
}

/// Compute two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value (returns `NaN` if invalid/insufficient).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_mann_whitney_u_pvalue(
    a: *const f64,
    na: usize,
    b: *const f64,
    nb: usize,
) -> f64 {
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(|| -> Result<f64, String> {
        let va = unsafe { copy_f64_slice(a, na, "a") }?;
        let vb = unsafe { copy_f64_slice(b, nb, "b") }?;
        Ok(mann_whitney_u_pvalue(&va, &vb).unwrap_or(f64::NAN))
    })) {
        Ok(Ok(p)) => p,
        Ok(Err(err)) => {
            set_last_error(err);
            f64::NAN
        }
        Err(payload) => {
            set_last_error(panic_payload_to_string(payload));
            f64::NAN
        }
    }
}

/// Add a statistical significance bracket spanning `[x1, x2]` on `ax_idx`.
/// Pass `NaN` for `y` to auto-stack above plotted data; pass `NaN` for `pvalue` to use `label`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_stat_bracket(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x1: f64,
    x2: f64,
    y: f64,
    label: *const c_char,
    pvalue: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !x1.is_finite() || !x2.is_finite() || y.is_infinite() || pvalue.is_infinite() {
            return Err(
                "stat_bracket x1/x2 must be finite and y/pvalue must not be infinite".to_string(),
            );
        }
        let lbl = unsafe { cstr_nonempty(label, "label") }?;
        let mut br = match (lbl, pvalue.is_nan()) {
            (Some(s), _) => StatBracket::with_label(x1, x2, s),
            (None, false) => StatBracket::with_pvalue(x1, x2, pvalue),
            (None, true) => StatBracket::new(x1, x2),
        };
        if !y.is_nan() {
            br = br.at_y(y);
        }
        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        apply_stat_brackets(ax, &[br], &StatBracketConfig::default(), &theme);
        Ok(())
    })
}

/// Plot Kaplan-Meier survival curves for `n_groups` concatenated in `(times, events)` on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_kaplan_meier(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    times: *const f64,
    events: *const i32,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    show_ci: i32,
    show_censors: i32,
    show_median: i32,
    show_pvalue: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let total_len: usize = lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| "kaplan_meier total sample count overflow".to_string())?;
        let all_t = unsafe { copy_f64_slice(times, total_len, "times") }?;
        let all_e = unsafe { copy_i32_slice(events, total_len, "events") }?;
        let lbls = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut offset = 0usize;
        let mut groups = Vec::with_capacity(n_groups);
        for (idx, &len) in lens.iter().enumerate() {
            let end = offset + len;
            let name = if lbls[idx].is_empty() {
                format!("Group {}", idx + 1)
            } else {
                lbls[idx].clone()
            };
            let ev_bool: Vec<bool> = all_e[offset..end].iter().map(|&v| v != 0).collect();
            groups.push(KmGroupInput::new(
                name,
                all_t[offset..end].to_vec(),
                ev_bool,
            ));
            offset = end;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = KmConfig {
            show_ci: show_ci != 0,
            show_censors: show_censors != 0,
            show_median: show_median != 0,
            show_pvalue: show_pvalue != 0,
            ..KmConfig::default()
        };
        apply_kaplan_meier(ax, &groups, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Fit and plot 4-parameter logistic (4PL) Hill dose-response curves for `n_groups` on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_dose_response(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    doses: *const f64,
    responses: *const f64,
    group_lens: *const usize,
    group_labels: *const *const c_char,
    n_groups: usize,
    show_ic50: i32,
    show_replicates: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let lens =
            unsafe { copy_usize_slice(group_lens, n_groups, MAX_CATEGORICAL_CELLS, "group_lens") }?;
        let total_len: usize = lens
            .iter()
            .try_fold(0usize, |acc, &l| acc.checked_add(l))
            .ok_or_else(|| "dose_response total sample count overflow".to_string())?;
        let all_d = unsafe { copy_f64_slice(doses, total_len, "doses") }?;
        let all_r = unsafe { copy_f64_slice(responses, total_len, "responses") }?;
        let lbls = unsafe { copy_cstr_array(group_labels, n_groups, "group_labels") }?;

        let mut offset = 0usize;
        let mut curves = Vec::with_capacity(n_groups);
        for (idx, &len) in lens.iter().enumerate() {
            let end = offset + len;
            let name = if lbls[idx].is_empty() {
                format!("Curve {}", idx + 1)
            } else {
                lbls[idx].clone()
            };
            curves.push(DoseCurveInput::new(
                name,
                all_d[offset..end].to_vec(),
                all_r[offset..end].to_vec(),
            ));
            offset = end;
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = DoseResponseConfig {
            show_ic50_lines: show_ic50 != 0,
            show_ic50_badge: show_ic50 != 0,
            show_replicates: show_replicates != 0,
            ..DoseResponseConfig::default()
        };
        apply_dose_response(ax, &curves, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a GWAS Manhattan plot (`chroms`, `positions`, `pvalues`) on `ax_idx`.
/// Pass `NaN` or `<= 0.0` for thresholds to use defaults (`5e-8`, `1e-5`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_manhattan(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    chroms: *const *const c_char,
    positions: *const f64,
    pvalues: *const f64,
    n: usize,
    genome_wide_p: f64,
    suggestive_p: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if genome_wide_p.is_infinite() || suggestive_p.is_infinite() {
            return Err("manhattan p-value thresholds must be finite or NaN".to_string());
        }
        if n > 0 && chroms.is_null() {
            return Err(format!("null pointer for `chroms` with length {n}"));
        }
        let chrom_strs = unsafe { copy_cstr_array(chroms, n, "chroms") }?;
        let pos_vec = unsafe { copy_f64_slice(positions, n, "positions") }?;
        let p_vec = unsafe { copy_f64_slice(pvalues, n, "pvalues") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = ManhattanConfig::default();
        if !genome_wide_p.is_nan() && genome_wide_p > 0.0 {
            cfg.genome_wide_p = genome_wide_p;
        }
        if !suggestive_p.is_nan() && suggestive_p > 0.0 {
            cfg.suggestive_p = Some(suggestive_p);
        }
        let chrom_refs: Vec<&str> = chrom_strs.iter().map(String::as_str).collect();
        apply_manhattan(ax, &chrom_refs, &pos_vec, &p_vec, None, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Parse a Newick string and render a phylogenetic tree (`"rectangular"`, `"slanted"`,
/// or `"circular"`) onto `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_phylo_tree(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    newick: *const c_char,
    layout: *const c_char,
    use_branch_lengths: i32,
    show_support: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let nwk = unsafe { cstr_nonempty(newick, "newick") }?
            .ok_or_else(|| "newick must be non-null and non-empty".to_string())?;
        let layout_str = unsafe { cstr_nonempty(layout, "layout") }?
            .unwrap_or_else(|| "rectangular".to_string());
        let parsed_layout = PhyloLayoutKind::from_name(&layout_str).map_err(|e| e.to_string())?;
        let tree = parse_newick(&nwk).map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = PhyloConfig {
            layout: parsed_layout,
            use_branch_lengths: use_branch_lengths != 0,
            show_support: show_support != 0,
            ..PhyloConfig::default()
        };
        apply_phylo_tree(ax, &tree, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a Shannon sequence logo from a row-major `(n_positions x K)` PWM onto `ax_idx`.
/// `alphabet` may be `"dna"`, `"rna"`, or `"protein"` (defaults to `"dna"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_seqlogo(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    pwm: *const f64,
    n_positions: usize,
    alphabet: *const c_char,
    sample_size: usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let alpha_str =
            unsafe { cstr_nonempty(alphabet, "alphabet") }?.unwrap_or_else(|| "dna".to_string());
        let seq_alpha = match alpha_str.trim().to_ascii_lowercase().as_str() {
            "dna" => SeqAlphabet::Dna,
            "rna" => SeqAlphabet::Rna,
            "protein" | "aa" | "amino" => SeqAlphabet::Protein,
            other => {
                return Err(format!(
                    "unknown seqlogo alphabet: {other} (expected 'dna', 'rna', or 'protein')"
                ));
            }
        };
        let k = seq_alpha.len();
        let total = n_positions
            .checked_mul(k)
            .ok_or_else(|| "seqlogo pwm size overflow".to_string())?;
        let pwm_vec = unsafe { copy_f64_slice(pwm, total, "pwm") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = SeqLogoConfig {
            alphabet: seq_alpha,
            sample_size: (sample_size > 0).then_some(sample_size),
            ..SeqLogoConfig::default()
        };
        apply_seqlogo(ax, &pwm_vec, n_positions, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

// ---------------------------------------------------------------------------
// Minimal zero-dependency RFC-8259 JSON parser for complex nested FFI specs
// ---------------------------------------------------------------------------

mod mini_json {
    use std::collections::BTreeMap;

    const MAX_DEPTH: usize = 64;

    #[derive(Debug, Clone)]
    pub enum Value {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<Value>),
        Object(BTreeMap<String, Value>),
    }

    impl Value {
        pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
            match self {
                Self::Object(m) => Some(m),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[Value]> {
            match self {
                Self::Array(v) => Some(v),
                _ => None,
            }
        }

        pub fn as_str(&self) -> Option<&str> {
            match self {
                Self::String(s) => Some(s),
                _ => None,
            }
        }

        pub fn as_f64(&self) -> Option<f64> {
            match self {
                Self::Number(x) => Some(*x),
                _ => None,
            }
        }

        pub fn as_usize(&self) -> Option<usize> {
            match self {
                Self::Number(x) if x.is_finite() && *x >= 0.0 && (*x <= (usize::MAX as f64)) => {
                    Some(*x as usize)
                }
                _ => None,
            }
        }

        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Self::Bool(b) => Some(*b),
                _ => None,
            }
        }

        pub fn is_null(&self) -> bool {
            matches!(self, Self::Null)
        }

        pub fn get(&self, key: &str) -> Option<&Value> {
            self.as_object()?.get(key)
        }
    }

    pub fn parse(input: &str) -> Result<Value, String> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        let val = p.parse_value(0)?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing characters in JSON at byte {}", p.pos));
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while let Some(&b) = self.bytes.get(self.pos) {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self, depth: usize) -> Result<Value, String> {
            if depth > MAX_DEPTH {
                return Err("JSON nesting exceeds maximum depth".to_string());
            }
            self.skip_ws();
            match self.peek() {
                Some(b'n') => self.parse_lit(b"null", Value::Null),
                Some(b't') => self.parse_lit(b"true", Value::Bool(true)),
                Some(b'f') => self.parse_lit(b"false", Value::Bool(false)),
                Some(b'"') => self.parse_string().map(Value::String),
                Some(b'[') => self.parse_array(depth + 1),
                Some(b'{') => self.parse_object(depth + 1),
                Some(b'-' | b'0'..=b'9') => self.parse_number(),
                Some(b) => Err(format!(
                    "unexpected byte '{}' in JSON at byte {}",
                    b as char, self.pos
                )),
                None => Err("unexpected end of JSON input".to_string()),
            }
        }

        fn parse_lit(&mut self, lit: &[u8], out: Value) -> Result<Value, String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(out)
            } else {
                Err(format!("invalid JSON literal at byte {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            if self.peek() != Some(b'"') {
                return Err(format!("expected '\"' at byte {}", self.pos));
            }
            self.pos += 1;
            let mut out = String::new();
            while let Some(&b) = self.bytes.get(self.pos) {
                if b == b'"' {
                    self.pos += 1;
                    return Ok(out);
                }
                if b == b'\\' {
                    self.pos += 1;
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated JSON escape".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(
                                        "unpaired UTF-16 high surrogate in JSON".to_string()
                                    );
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err("invalid UTF-16 low surrogate in JSON".to_string());
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                char::from_u32(cp)
                                    .ok_or_else(|| "invalid unicode scalar in JSON".to_string())?
                            } else {
                                char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid unicode escape in JSON".to_string())?
                            };
                            out.push(ch);
                        }
                        other => {
                            return Err(format!("invalid JSON escape '\\{}'", other as char));
                        }
                    }
                } else if b < 0x20 {
                    return Err(format!("unescaped control byte in JSON at {}", self.pos));
                } else {
                    let start = self.pos;
                    while let Some(&c) = self.bytes.get(self.pos) {
                        if c == b'"' || c == b'\\' || c < 0x20 {
                            break;
                        }
                        self.pos += 1;
                    }
                    let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                        .map_err(|e| format!("invalid UTF-8 in JSON string: {e}"))?;
                    out.push_str(chunk);
                }
            }
            Err("unterminated JSON string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            let slice = self
                .bytes
                .get(self.pos..self.pos + 4)
                .ok_or_else(|| "truncated \\u escape in JSON".to_string())?;
            let s = std::str::from_utf8(slice).map_err(|_| "invalid \\u escape".to_string())?;
            let v =
                u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex digits in \\u{s}"))?;
            self.pos += 4;
            Ok(v)
        }

        fn parse_number(&mut self) -> Result<Value, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            while matches!(
                self.peek(),
                Some(b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            ) {
                self.pos += 1;
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid UTF-8 in JSON number".to_string())?;
            let x: f64 = s
                .parse()
                .map_err(|_| format!("invalid JSON number '{s}' at byte {start}"))?;
            if !x.is_finite() {
                return Err(format!("non-finite JSON number '{s}'"));
            }
            Ok(Value::Number(x))
        }

        fn parse_array(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1; // '['
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(items));
            }
            loop {
                items.push(self.parse_value(depth)?);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(Value::Array(items));
                    }
                    _ => return Err(format!("expected ',' or ']' in JSON array at {}", self.pos)),
                }
            }
        }

        fn parse_object(&mut self, depth: usize) -> Result<Value, String> {
            self.pos += 1; // '{'
            let mut map = BTreeMap::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Object(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(format!("expected ':' after key '{key}' at {}", self.pos));
                }
                self.pos += 1;
                let val = self.parse_value(depth)?;
                map.insert(key, val);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => {
                        self.pos += 1;
                    }
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(Value::Object(map));
                    }
                    _ => {
                        return Err(format!(
                            "expected ',' or '}}' in JSON object at {}",
                            self.pos
                        ));
                    }
                }
            }
        }
    }
}

fn json_opt_color(
    val: Option<&mini_json::Value>,
    ax: &AxesSpec,
    theme: &Theme,
) -> Result<Option<Color>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let s = v
        .as_str()
        .ok_or_else(|| "color field in JSON must be a string or null".to_string())?;
    if s.trim().is_empty() {
        return Ok(None);
    }
    parse_opt_cycle_color(Some(s.to_string()), ax, theme)
}

unsafe fn copy_u64_slice(ptr: *const u64, n: usize, name: &str) -> Result<Vec<u64>, String> {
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
        .map_err(|_| format!("failed to allocate {n} u64 values for `{name}`"))?;
    if ptr.is_aligned() {
        out.extend_from_slice(unsafe { slice::from_raw_parts(ptr, n) });
    } else {
        for i in 0..n {
            out.push(unsafe { ptr.add(i).read_unaligned() });
        }
    }
    Ok(out)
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

// ---------------------------------------------------------------------------
// Biosciences & Clinical (remaining 12+)
// ---------------------------------------------------------------------------

/// Compute hierarchical clustering leaf order (0-based indices of length `n_rows`)
/// for a row-major `(n_rows x n_cols)` matrix `data`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_hierarchical_cluster_order(
    data: *const f64,
    n_rows: usize,
    n_cols: usize,
    metric: *const c_char,
    method: *const c_char,
    leaf_order_out: *mut usize,
) -> i32 {
    run_status(|| {
        if leaf_order_out.is_null() {
            return Err("leaf_order_out pointer is null".to_string());
        }
        let total = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| "hierarchical_cluster data size overflow".to_string())?;
        let vals = unsafe { copy_f64_slice(data, total, "data") }?;
        let metric_str =
            unsafe { cstr_nonempty(metric, "metric") }?.unwrap_or_else(|| "euclidean".to_string());
        let method_str =
            unsafe { cstr_nonempty(method, "method") }?.unwrap_or_else(|| "ward".to_string());
        let parsed_metric = DistanceMetric::from_name(&metric_str).map_err(|e| e.to_string())?;
        let parsed_method = LinkageMethod::from_name(&method_str).map_err(|e| e.to_string())?;
        let layout = hierarchical_cluster(&vals, n_rows, n_cols, parsed_metric, parsed_method)
            .map_err(|e| e.to_string())?;
        for (i, &idx) in layout.leaf_order.iter().enumerate() {
            unsafe { leaf_order_out.add(i).write_unaligned(idx) };
        }
        Ok(())
    })
}

/// Cluster rows of a row-major `(n_rows x n_cols)` matrix and render a dendrogram on `ax_idx`.
/// If `leaf_order_out` is non-NULL, writes the `n_rows` 0-based leaf indices into it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_dendrogram(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    data: *const f64,
    n_rows: usize,
    n_cols: usize,
    metric: *const c_char,
    method: *const c_char,
    orientation: *const c_char,
    color: *const c_char,
    linewidth: f64,
    leaf_order_out: *mut usize,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if linewidth.is_infinite() {
            return Err("linewidth must be finite or NaN".to_string());
        }
        let total = n_rows
            .checked_mul(n_cols)
            .ok_or_else(|| "dendrogram data size overflow".to_string())?;
        let vals = unsafe { copy_f64_slice(data, total, "data") }?;
        let metric_str =
            unsafe { cstr_nonempty(metric, "metric") }?.unwrap_or_else(|| "euclidean".to_string());
        let method_str =
            unsafe { cstr_nonempty(method, "method") }?.unwrap_or_else(|| "ward".to_string());
        let orient_str = unsafe { cstr_nonempty(orientation, "orientation") }?
            .unwrap_or_else(|| "top".to_string());
        let col_str = unsafe { cstr_nonempty(color, "color") }?;

        let parsed_metric = DistanceMetric::from_name(&metric_str).map_err(|e| e.to_string())?;
        let parsed_method = LinkageMethod::from_name(&method_str).map_err(|e| e.to_string())?;
        let parsed_orient =
            DendrogramOrientation::from_name(&orient_str).map_err(|e| e.to_string())?;
        let layout = hierarchical_cluster(&vals, n_rows, n_cols, parsed_metric, parsed_method)
            .map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let lw = if linewidth.is_nan() || linewidth <= 0.0 {
            1.0
        } else {
            linewidth
        };
        apply_dendrogram(ax, &layout, parsed_orient, parsed_color, lw, &theme);
        if !leaf_order_out.is_null() {
            for (i, &idx) in layout.leaf_order.iter().enumerate() {
                unsafe { leaf_order_out.add(i).write_unaligned(idx) };
            }
        }
        Ok(())
    })
}

/// Populate a number-at-risk table aligned to `eval_times` on `ax_idx`.
/// `counts` is a row-major `(n_groups x n_times)` array. `colors` may be `NULL`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_risk_table(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    group_names: *const *const c_char,
    n_groups: usize,
    eval_times: *const f64,
    n_times: usize,
    counts: *const usize,
    colors: *const *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if n_groups > 0 && group_names.is_null() {
            return Err("null pointer for `group_names`".to_string());
        }
        let names = unsafe { copy_cstr_array(group_names, n_groups, "group_names") }?;
        let times = unsafe { copy_f64_slice(eval_times, n_times, "eval_times") }?;
        let total = n_groups
            .checked_mul(n_times)
            .ok_or_else(|| "risk_table counts size overflow".to_string())?;
        let flat_counts =
            unsafe { copy_usize_slice(counts, total, MAX_CATEGORICAL_CELLS, "counts") }?;
        let counts_2d: Vec<Vec<usize>> = if n_times == 0 {
            vec![Vec::new(); n_groups]
        } else {
            flat_counts
                .chunks_exact(n_times)
                .map(|r| r.to_vec())
                .collect()
        };

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
        let parsed_colors: Vec<Color> = if colors.is_null() {
            (0..n_groups).map(|i| cycle.color_at(i)).collect()
        } else {
            let col_strs = unsafe { copy_cstr_array(colors, n_groups, "colors") }?;
            let mut out = Vec::with_capacity(n_groups);
            for (i, s) in col_strs.into_iter().enumerate() {
                if s.is_empty() {
                    out.push(cycle.color_at(i));
                } else {
                    out.push(parse_color_with_cycle(&s, cycle).map_err(|e| e.to_string())?);
                }
            }
            out
        };
        apply_risk_table(ax, &names, &times, &counts_2d, &parsed_colors, &theme);
        Ok(())
    })
}

/// Plot a mirrored two-trait GWAS Miami plot on `ax_idx`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_miami(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    chroms_top: *const *const c_char,
    pos_top: *const f64,
    p_top: *const f64,
    labels_top: *const *const c_char,
    n_top: usize,
    chroms_bottom: *const *const c_char,
    pos_bottom: *const f64,
    p_bottom: *const f64,
    labels_bottom: *const *const c_char,
    n_bottom: usize,
    genome_wide_p: f64,
    suggestive_p: f64,
    top_label: *const c_char,
    bottom_label: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if genome_wide_p.is_infinite() || suggestive_p.is_infinite() {
            return Err("miami p-value thresholds must be finite or NaN".to_string());
        }
        if n_top > 0 && chroms_top.is_null() {
            return Err(format!("null pointer for `chroms_top` with length {n_top}"));
        }
        if n_bottom > 0 && chroms_bottom.is_null() {
            return Err(format!(
                "null pointer for `chroms_bottom` with length {n_bottom}"
            ));
        }
        let ct = unsafe { copy_cstr_array(chroms_top, n_top, "chroms_top") }?;
        let pt = unsafe { copy_f64_slice(pos_top, n_top, "pos_top") }?;
        let pvt = unsafe { copy_f64_slice(p_top, n_top, "p_top") }?;
        let lt_owned = if labels_top.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels_top, n_top, "labels_top") }?)
        };
        let cb = unsafe { copy_cstr_array(chroms_bottom, n_bottom, "chroms_bottom") }?;
        let pb = unsafe { copy_f64_slice(pos_bottom, n_bottom, "pos_bottom") }?;
        let pvb = unsafe { copy_f64_slice(p_bottom, n_bottom, "p_bottom") }?;
        let lb_owned = if labels_bottom.is_null() {
            None
        } else {
            Some(unsafe { copy_cstr_array(labels_bottom, n_bottom, "labels_bottom") }?)
        };
        let top_lbl = unsafe { cstr_nonempty(top_label, "top_label") }?;
        let bot_lbl = unsafe { cstr_nonempty(bottom_label, "bottom_label") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = MiamiConfig {
            top_label: top_lbl,
            bottom_label: bot_lbl,
            ..MiamiConfig::default()
        };
        if !genome_wide_p.is_nan() && genome_wide_p > 0.0 {
            cfg.base.genome_wide_p = genome_wide_p;
        }
        if !suggestive_p.is_nan() && suggestive_p > 0.0 {
            cfg.base.suggestive_p = Some(suggestive_p);
        }
        let ct_refs: Vec<&str> = ct.iter().map(String::as_str).collect();
        let cb_refs: Vec<&str> = cb.iter().map(String::as_str).collect();
        let lt_refs: Option<Vec<&str>> = lt_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let lb_refs: Option<Vec<&str>> = lb_owned
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());

        apply_miami(
            ax,
            &ct_refs,
            &pt,
            &pvt,
            lt_refs.as_deref(),
            &cb_refs,
            &pb,
            &pvb,
            lb_refs.as_deref(),
            &cfg,
            &theme,
        )
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot an scRNA-seq marker dot plot on `ax_idx`.
/// `pct_expressed` and `mean_expr` are row-major `(n_groups x n_genes)` arrays.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_scrna_dotplot(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    groups: *const *const c_char,
    n_groups: usize,
    genes: *const *const c_char,
    n_genes: usize,
    pct_expressed: *const f64,
    mean_expr: *const f64,
    cmap: *const c_char,
    vmin: f64,
    vmax: f64,
    min_dot_size: f64,
    max_dot_size: f64,
    show_grid: i32,
    gene_label_rotation: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if vmin.is_infinite()
            || vmax.is_infinite()
            || min_dot_size.is_infinite()
            || max_dot_size.is_infinite()
            || gene_label_rotation.is_infinite()
        {
            return Err("scrna_dotplot numeric options must be finite or NaN".to_string());
        }
        if n_groups > 0 && groups.is_null() {
            return Err("null pointer for `groups`".to_string());
        }
        if n_genes > 0 && genes.is_null() {
            return Err("null pointer for `genes`".to_string());
        }
        let g_strs = unsafe { copy_cstr_array(groups, n_groups, "groups") }?;
        let gene_strs = unsafe { copy_cstr_array(genes, n_genes, "genes") }?;
        let total = n_groups
            .checked_mul(n_genes)
            .ok_or_else(|| "scrna_dotplot matrix size overflow".to_string())?;
        let pct = unsafe { copy_f64_slice(pct_expressed, total, "pct_expressed") }?;
        let expr = unsafe { copy_f64_slice(mean_expr, total, "mean_expr") }?;
        let cmap_str = unsafe { cstr_nonempty(cmap, "cmap") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = ScRnaDotPlotConfig {
            vmin: (!vmin.is_nan()).then_some(vmin),
            vmax: (!vmax.is_nan()).then_some(vmax),
            show_grid: show_grid != 0,
            ..ScRnaDotPlotConfig::default()
        };
        if let Some(c) = cmap_str {
            cfg.colormap = c;
        }
        if !min_dot_size.is_nan() && min_dot_size >= 0.0 {
            cfg.min_dot_size = min_dot_size;
        }
        if !max_dot_size.is_nan() && max_dot_size > 0.0 {
            cfg.max_dot_size = max_dot_size;
        }
        if !gene_label_rotation.is_nan() {
            cfg.gene_label_rotation = gene_label_rotation;
        }
        let g_refs: Vec<&str> = g_strs.iter().map(String::as_str).collect();
        let gene_refs: Vec<&str> = gene_strs.iter().map(String::as_str).collect();
        apply_scrna_dotplot(ax, &g_refs, &gene_refs, &pct, &expr, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

fn parse_upset_sort(s: Option<String>) -> Result<UpSetSortBy, String> {
    match s
        .as_deref()
        .unwrap_or("frequency")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "frequency" | "freq" | "count" => Ok(UpSetSortBy::Frequency),
        "degree" | "degree_asc" => Ok(UpSetSortBy::Degree),
        "degree_desc" | "degreedesc" => Ok(UpSetSortBy::DegreeDesc),
        other => Err(format!(
            "invalid upset sort_by {other:?}; expected 'frequency', 'degree', or 'degree_desc'"
        )),
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn add_upset_panel_impl(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
    panel: u8,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if n_sets > 0 && set_names.is_null() {
            return Err("null pointer for `set_names`".to_string());
        }
        let names = unsafe { copy_cstr_array(set_names, n_sets, "set_names") }?;
        let mask_vec = unsafe { copy_u64_slice(masks, n_items, "masks") }?;
        let sort_str = unsafe { cstr_nonempty(sort_by, "sort_by") }?;
        let cfg = UpSetConfig {
            sort_by: parse_upset_sort(sort_str)?,
            min_count: min_count.max(1),
            max_intersections: (max_intersections > 0).then_some(max_intersections),
            show_counts: show_counts != 0,
            ..UpSetConfig::default()
        };
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let data =
            compute_upset_intersections(&name_refs, &mask_vec, &cfg).map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        match panel {
            0 => apply_upset_bars(ax, &data, &cfg, &theme),
            1 => apply_upset_matrix(ax, &data, &cfg, &theme),
            _ => apply_upset_set_sizes(ax, &data, &cfg, &theme),
        }
        .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot the intersection-size bar panel of an UpSet diagram on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_upset_bars(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    unsafe {
        add_upset_panel_impl(
            fig,
            ax_idx,
            set_names,
            n_sets,
            masks,
            n_items,
            sort_by,
            min_count,
            max_intersections,
            show_counts,
            0,
        )
    }
}

/// Plot the membership dot-matrix panel of an UpSet diagram on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_upset_matrix(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    unsafe {
        add_upset_panel_impl(
            fig,
            ax_idx,
            set_names,
            n_sets,
            masks,
            n_items,
            sort_by,
            min_count,
            max_intersections,
            show_counts,
            1,
        )
    }
}

/// Plot the horizontal per-set totals panel of an UpSet diagram on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_upset_set_sizes(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    unsafe {
        add_upset_panel_impl(
            fig,
            ax_idx,
            set_names,
            n_sets,
            masks,
            n_items,
            sort_by,
            min_count,
            max_intersections,
            show_counts,
            2,
        )
    }
}

/// Populate all three UpSet panels across `(ax_bars, ax_matrix, ax_set_sizes)` in one call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_upset(
    fig: *mut PlotatoFigure,
    ax_bars: u32,
    ax_matrix: u32,
    ax_set_sizes: u32,
    set_names: *const *const c_char,
    n_sets: usize,
    masks: *const u64,
    n_items: usize,
    sort_by: *const c_char,
    min_count: usize,
    max_intersections: usize,
    show_counts: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if n_sets > 0 && set_names.is_null() {
            return Err("null pointer for `set_names`".to_string());
        }
        let names = unsafe { copy_cstr_array(set_names, n_sets, "set_names") }?;
        let mask_vec = unsafe { copy_u64_slice(masks, n_items, "masks") }?;
        let sort_str = unsafe { cstr_nonempty(sort_by, "sort_by") }?;
        let cfg = UpSetConfig {
            sort_by: parse_upset_sort(sort_str)?,
            min_count: min_count.max(1),
            max_intersections: (max_intersections > 0).then_some(max_intersections),
            show_counts: show_counts != 0,
            ..UpSetConfig::default()
        };
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let data =
            compute_upset_intersections(&name_refs, &mask_vec, &cfg).map_err(|e| e.to_string())?;

        let theme = fig.spec.effective_theme();
        let ax_b = fig
            .spec
            .axes_mut(ax_bars as usize)
            .ok_or_else(|| format!("unknown axes index {ax_bars}"))?;
        apply_upset_bars(ax_b, &data, &cfg, &theme).map_err(|e| e.to_string())?;

        let ax_m = fig
            .spec
            .axes_mut(ax_matrix as usize)
            .ok_or_else(|| format!("unknown axes index {ax_matrix}"))?;
        apply_upset_matrix(ax_m, &data, &cfg, &theme).map_err(|e| e.to_string())?;

        let ax_s = fig
            .spec
            .axes_mut(ax_set_sizes as usize)
            .ok_or_else(|| format!("unknown axes index {ax_set_sizes}"))?;
        apply_upset_set_sizes(ax_s, &data, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a gene structure / Sashimi exon-intron track from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_gene_track(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;

        let name = root
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("Gene")
            .to_string();
        let strand = match root.get("strand").and_then(|v| v.as_str()) {
            Some(s) => Strand::from_name(s).map_err(|e| e.to_string())?,
            None => Strand::Plus,
        };
        let exons_arr = root
            .get("exons")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "gene_track JSON missing `exons` array".to_string())?;
        let mut exons = Vec::with_capacity(exons_arr.len());
        for ev in exons_arr {
            let start = ev
                .get("start")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "gene_track exon missing `start`".to_string())?;
            let end = ev
                .get("end")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "gene_track exon missing `end`".to_string())?;
            let kind = match ev.get("kind").and_then(|v| v.as_str()) {
                Some(k) if k.trim().eq_ignore_ascii_case("utr") => ExonKind::Utr,
                _ => ExonKind::Cds,
            };
            exons.push(Exon { start, end, kind });
        }
        let gene = GeneModel {
            name,
            strand,
            exons,
        };

        let coverage = match root.get("coverage") {
            Some(cv) if !cv.is_null() => {
                let pos_arr = cv
                    .get("positions")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "gene_track coverage missing `positions`".to_string())?;
                let dep_arr = cv
                    .get("depth")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "gene_track coverage missing `depth`".to_string())?;
                let mut positions = Vec::with_capacity(pos_arr.len());
                for v in pos_arr {
                    positions.push(
                        v.as_f64()
                            .ok_or_else(|| "coverage position must be numeric".to_string())?,
                    );
                }
                let mut depth = Vec::with_capacity(dep_arr.len());
                for v in dep_arr {
                    depth.push(
                        v.as_f64()
                            .ok_or_else(|| "coverage depth must be numeric".to_string())?,
                    );
                }
                Some(CoverageTrack { positions, depth })
            }
            _ => None,
        };

        let mut junctions = Vec::new();
        if let Some(j_arr) = root.get("junctions").and_then(|v| v.as_array()) {
            for jv in j_arr {
                let start = jv
                    .get("start")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "gene_track junction missing `start`".to_string())?;
                let end = jv
                    .get("end")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "gene_track junction missing `end`".to_string())?;
                let count = jv
                    .get("count")
                    .and_then(|v| v.as_usize())
                    .ok_or_else(|| "gene_track junction missing `count`".to_string())?;
                let label = jv
                    .get("label")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                junctions.push(SpliceJunction {
                    start,
                    end,
                    count,
                    label,
                });
            }
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = GeneTrackConfig {
            exon_color: json_opt_color(root.get("exon_color"), ax, &theme)?,
            utr_color: json_opt_color(root.get("utr_color"), ax, &theme)?,
            intron_color: json_opt_color(root.get("intron_color"), ax, &theme)?,
            coverage_color: json_opt_color(root.get("coverage_color"), ax, &theme)?,
            junction_color: json_opt_color(root.get("junction_color"), ax, &theme)?,
            ..GeneTrackConfig::default()
        };
        if let Some(m) = root.get("min_junction_reads").and_then(|v| v.as_usize()) {
            cfg.min_junction_reads = m;
        }
        if let Some(b) = root.get("show_junction_labels").and_then(|v| v.as_bool()) {
            cfg.show_junction_labels = b;
        }
        if let Some(b) = root.get("show_gene_name").and_then(|v| v.as_bool()) {
            cfg.show_gene_name = b;
        }

        apply_gene_track(ax, &gene, coverage.as_ref(), &junctions, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot an oncology RECIST waterfall chart of best tumor-size change on `ax_idx`.
/// `responses` may be `NULL` (auto-inferred from `change_pct`) or an array of `n` strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_waterfall(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    patient_ids: *const *const c_char,
    change_pct: *const f64,
    responses: *const *const c_char,
    n: usize,
    sort_descending: i32,
    pd_threshold: f64,
    pr_threshold: f64,
    show_thresholds: i32,
    show_legend: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if pd_threshold.is_infinite() || pr_threshold.is_infinite() {
            return Err("waterfall thresholds must be finite or NaN".to_string());
        }
        if n > 0 && patient_ids.is_null() {
            return Err("null pointer for `patient_ids`".to_string());
        }
        let ids = unsafe { copy_cstr_array(patient_ids, n, "patient_ids") }?;
        let pcts = unsafe { copy_f64_slice(change_pct, n, "change_pct") }?;
        let resp_strs = if responses.is_null() {
            vec![String::new(); n]
        } else {
            unsafe { copy_cstr_array(responses, n, "responses") }?
        };
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let response = if resp_strs[i].trim().is_empty() {
                None
            } else {
                Some(RecistResponse::from_name(&resp_strs[i]).map_err(|e| e.to_string())?)
            };
            entries.push(WaterfallEntry {
                patient_id: ids[i].clone(),
                change_pct: pcts[i],
                response,
            });
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = WaterfallConfig {
            sort_descending: sort_descending != 0,
            show_thresholds: show_thresholds != 0,
            show_legend: show_legend != 0,
            ..WaterfallConfig::default()
        };
        if !pd_threshold.is_nan() {
            cfg.pd_threshold = pd_threshold;
        }
        if !pr_threshold.is_nan() {
            cfg.pr_threshold = pr_threshold;
        }
        apply_waterfall(ax, &entries, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a clinical swimmer lane timeline from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_swimmer(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;
        let p_arr = root
            .get("patients")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "swimmer JSON missing `patients` array".to_string())?;

        let mut patients = Vec::with_capacity(p_arr.len());
        for pv in p_arr {
            let patient_id = pv
                .get("patient_id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "swimmer patient missing `patient_id`".to_string())?
                .to_string();
            let start_time = pv.get("start_time").and_then(|v| v.as_f64()).unwrap_or(0.0);
            let duration = pv
                .get("duration")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "swimmer patient missing numeric `duration`".to_string())?;
            let cohort = pv
                .get("cohort")
                .and_then(|v| v.as_str())
                .unwrap_or("Cohort")
                .to_string();
            let ongoing = pv.get("ongoing").and_then(|v| v.as_bool()).unwrap_or(false);
            let mut events = Vec::new();
            if let Some(ev_arr) = pv.get("events").and_then(|v| v.as_array()) {
                for ev in ev_arr {
                    let time = ev
                        .get("time")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| "swimmer event missing `time`".to_string())?;
                    let kind_str = ev
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| "swimmer event missing `kind`".to_string())?;
                    let label = ev
                        .get("label")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    events.push(SwimmerEvent {
                        time,
                        kind: SwimmerEventKind::from_name(kind_str),
                        label,
                    });
                }
            }
            patients.push(SwimmerPatient {
                patient_id,
                start_time,
                duration,
                cohort,
                ongoing,
                events,
            });
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = SwimmerConfig::default();
        if let Some(b) = root.get("sort_by_duration").and_then(|v| v.as_bool()) {
            cfg.sort_by_duration = b;
        }
        if let Some(h) = root.get("bar_height").and_then(|v| v.as_f64())
            && h > 0.0
        {
            cfg.bar_height = h;
        }
        if let Some(b) = root.get("show_patient_labels").and_then(|v| v.as_bool()) {
            cfg.show_patient_labels = b;
        }
        if let Some(b) = root.get("show_legend").and_then(|v| v.as_bool()) {
            cfg.show_legend = b;
        }
        if let Some(u) = root.get("time_unit").and_then(|v| v.as_str())
            && !u.is_empty()
        {
            cfg.time_unit = u.to_string();
        }
        apply_swimmer(ax, &patients, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a genomic OncoPrint alteration matrix from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_oncoprint(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    spec_json: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let raw = unsafe { cstr_nonempty(spec_json, "spec_json") }?
            .ok_or_else(|| "spec_json must be non-null and non-empty".to_string())?;
        let root = mini_json::parse(&raw)?;

        let g_arr = root
            .get("gene_names")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "oncoprint JSON missing `gene_names`".to_string())?;
        let mut gene_names = Vec::with_capacity(g_arr.len());
        for v in g_arr {
            gene_names.push(
                v.as_str()
                    .ok_or_else(|| "oncoprint gene_name must be a string".to_string())?
                    .to_string(),
            );
        }

        let s_arr = root
            .get("sample_names")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "oncoprint JSON missing `sample_names`".to_string())?;
        let mut sample_names = Vec::with_capacity(s_arr.len());
        for v in s_arr {
            sample_names.push(
                v.as_str()
                    .ok_or_else(|| "oncoprint sample_name must be a string".to_string())?
                    .to_string(),
            );
        }

        let alt_rows = root
            .get("alterations")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "oncoprint JSON missing `alterations`".to_string())?;
        let mut alterations = Vec::with_capacity(alt_rows.len());
        for row_v in alt_rows {
            let row_arr = row_v
                .as_array()
                .ok_or_else(|| "oncoprint alterations row must be an array".to_string())?;
            let mut row = Vec::with_capacity(row_arr.len());
            for cell_v in row_arr {
                let mut cell = Vec::new();
                if let Some(arr) = cell_v.as_array() {
                    for kv in arr {
                        let s = kv.as_str().ok_or_else(|| {
                            "oncoprint alteration kind must be a string".to_string()
                        })?;
                        if !s.trim().is_empty() {
                            cell.push(AlterationKind::from_name(s).map_err(|e| e.to_string())?);
                        }
                    }
                } else if let Some(s) = cell_v.as_str()
                    && !s.trim().is_empty()
                {
                    cell.push(AlterationKind::from_name(s).map_err(|e| e.to_string())?);
                }
                row.push(cell);
            }
            alterations.push(row);
        }

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let mut cfg = OncoPrintConfig::default();
        if let Some(b) = root.get("sort_genes_by_freq").and_then(|v| v.as_bool()) {
            cfg.sort_genes_by_freq = b;
        }
        if let Some(b) = root.get("sort_samples_memo").and_then(|v| v.as_bool()) {
            cfg.sort_samples_memo = b;
        }
        if let Some(b) = root.get("show_frequency_labels").and_then(|v| v.as_bool()) {
            cfg.show_frequency_labels = b;
        }
        if let Some(b) = root.get("show_sample_labels").and_then(|v| v.as_bool()) {
            cfg.show_sample_labels = b;
        }
        if let Some(b) = root.get("show_legend").and_then(|v| v.as_bool()) {
            cfg.show_legend = b;
        }
        let g_refs: Vec<&str> = gene_names.iter().map(String::as_str).collect();
        let s_refs: Vec<&str> = sample_names.iter().map(String::as_str).collect();
        apply_oncoprint(ax, &g_refs, &s_refs, &alterations, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a protein backbone Ramachandran `(phi, psi)` torsion-angle diagram on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_ramachandran(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    phi: *const f64,
    psi: *const f64,
    labels: *const *const c_char,
    n: usize,
    show_crosshairs: i32,
    show_region_labels: i32,
    label_outliers: i32,
    show_legend: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let vphi = unsafe { copy_f64_slice(phi, n, "phi") }?;
        let vpsi = unsafe { copy_f64_slice(psi, n, "psi") }?;
        let lbls = if labels.is_null() {
            vec![String::new(); n]
        } else {
            unsafe { copy_cstr_array(labels, n, "labels") }?
        };
        let residues: Vec<RamachandranResidue> = (0..n)
            .map(|i| RamachandranResidue {
                phi: vphi[i],
                psi: vpsi[i],
                label: (!lbls[i].is_empty()).then(|| lbls[i].clone()),
            })
            .collect();

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let cfg = RamachandranConfig {
            show_crosshairs: show_crosshairs != 0,
            show_region_labels: show_region_labels != 0,
            label_outliers: label_outliers != 0,
            show_legend: show_legend != 0,
            ..RamachandranConfig::default()
        };
        apply_ramachandran(ax, &residues, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot a circular Circos chromosome ideogram with tracks and synteny ribbons
/// from a JSON specification on `ax_idx`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_add_circos_ideogram(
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

        let c_arr = root
            .get("chromosomes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "circos JSON missing `chromosomes` array".to_string())?;
        let mut chromosomes = Vec::with_capacity(c_arr.len());
        for cv in c_arr {
            let name = cv
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "circos chromosome missing `name`".to_string())?
                .to_string();
            let length = cv
                .get("length")
                .and_then(|v| v.as_f64())
                .ok_or_else(|| "circos chromosome missing numeric `length`".to_string())?;
            let color = json_opt_color(cv.get("color"), ax, &theme)?;
            let mut bands = Vec::new();
            if let Some(b_arr) = cv.get("bands").and_then(|v| v.as_array()) {
                for bv in b_arr {
                    let start = bv
                        .get("start")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| "circos cytoband missing `start`".to_string())?;
                    let end = bv
                        .get("end")
                        .and_then(|v| v.as_f64())
                        .ok_or_else(|| "circos cytoband missing `end`".to_string())?;
                    let bname = bv
                        .get("name")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    let bcol = json_opt_color(bv.get("color"), ax, &theme)?;
                    bands.push(Cytoband {
                        start,
                        end,
                        name: bname,
                        color: bcol,
                    });
                }
            }
            chromosomes.push(ChromosomeSpec {
                name,
                length,
                color,
                bands,
            });
        }

        let resolve_chrom = |v: Option<&mini_json::Value>, field: &str| -> Result<usize, String> {
            let val = v.ok_or_else(|| format!("circos missing `{field}`"))?;
            if let Some(idx) = val.as_usize() {
                Ok(idx)
            } else if let Some(name) = val.as_str() {
                chromosomes
                    .iter()
                    .position(|c| c.name == name)
                    .ok_or_else(|| format!("circos unknown chromosome `{name}` in `{field}`"))
            } else {
                Err(format!(
                    "circos `{field}` must be an integer index or chromosome name"
                ))
            }
        };

        let mut tracks = Vec::new();
        if let Some(t_arr) = root.get("tracks").and_then(|v| v.as_array()) {
            for tv in t_arr {
                let kind_str = tv.get("kind").and_then(|v| v.as_str()).unwrap_or("scatter");
                let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
                    "scatter" | "points" => CircosTrackKind::Scatter,
                    "bar" | "bars" | "hist" | "histogram" => CircosTrackKind::Bar,
                    "line" | "polyline" => CircosTrackKind::Line,
                    other => {
                        return Err(format!(
                            "unknown circos track kind {other:?}; expected 'scatter', 'bar', or 'line'"
                        ));
                    }
                };
                let r_inner = tv
                    .get("r_inner")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos track missing `r_inner`".to_string())?;
                let r_outer = tv
                    .get("r_outer")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos track missing `r_outer`".to_string())?;
                let mut points = Vec::new();
                if let Some(p_arr) = tv.get("points").and_then(|v| v.as_array()) {
                    for pv in p_arr {
                        let chrom_idx = resolve_chrom(
                            pv.get("chrom_idx").or_else(|| pv.get("chrom")),
                            "chrom_idx",
                        )?;
                        let pos = pv
                            .get("pos")
                            .and_then(|v| v.as_f64())
                            .ok_or_else(|| "circos track point missing `pos`".to_string())?;
                        let value = pv
                            .get("value")
                            .and_then(|v| v.as_f64())
                            .ok_or_else(|| "circos track point missing `value`".to_string())?;
                        let color = json_opt_color(pv.get("color"), ax, &theme)?;
                        points.push(CircosTrackPoint {
                            chrom_idx,
                            pos,
                            value,
                            color,
                        });
                    }
                }
                tracks.push(CircosTrackSpec {
                    kind,
                    points,
                    r_inner,
                    r_outer,
                    vmin: tv.get("vmin").and_then(|v| v.as_f64()),
                    vmax: tv.get("vmax").and_then(|v| v.as_f64()),
                    baseline: tv.get("baseline").and_then(|v| v.as_f64()),
                    color: json_opt_color(tv.get("color"), ax, &theme)?,
                    marker_size: tv
                        .get("marker_size")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(14.0),
                    bar_width_frac: tv
                        .get("bar_width_frac")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.72),
                    alpha: tv
                        .get("alpha")
                        .and_then(|v| v.as_f64())
                        .map(|a| (a as f32).clamp(0.0, 1.0))
                        .unwrap_or(0.85),
                    show_ring_guides: tv
                        .get("show_ring_guides")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true),
                    label: tv
                        .get("label")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(str::to_string),
                });
            }
        }

        let mut ribbons = Vec::new();
        if let Some(r_arr) = root.get("ribbons").and_then(|v| v.as_array()) {
            for rv in r_arr {
                let src_chrom = resolve_chrom(rv.get("src_chrom"), "src_chrom")?;
                let src_start = rv
                    .get("src_start")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `src_start`".to_string())?;
                let src_end = rv
                    .get("src_end")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `src_end`".to_string())?;
                let dst_chrom = resolve_chrom(rv.get("dst_chrom"), "dst_chrom")?;
                let dst_start = rv
                    .get("dst_start")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `dst_start`".to_string())?;
                let dst_end = rv
                    .get("dst_end")
                    .and_then(|v| v.as_f64())
                    .ok_or_else(|| "circos ribbon missing `dst_end`".to_string())?;
                let color = json_opt_color(rv.get("color"), ax, &theme)?;
                let alpha = rv
                    .get("alpha")
                    .and_then(|v| v.as_f64())
                    .map(|a| (a as f32).clamp(0.0, 1.0));
                let inverted = rv
                    .get("inverted")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                ribbons.push(SyntenyRibbon {
                    src_chrom,
                    src_start,
                    src_end,
                    dst_chrom,
                    dst_start,
                    dst_end,
                    color,
                    alpha,
                    inverted,
                });
            }
        }

        let mut cfg = CircosConfig::default();
        if let Some(g) = root.get("gap_deg").and_then(|v| v.as_f64()) {
            cfg.gap_deg = g;
        }
        if let Some(a) = root.get("start_angle_deg").and_then(|v| v.as_f64()) {
            cfg.start_angle_deg = a;
        }
        if let Some(a) = root.get("ribbon_alpha").and_then(|v| v.as_f64()) {
            cfg.ribbon_alpha = (a as f32).clamp(0.0, 1.0);
        }
        if let Some(b) = root.get("show_ticks").and_then(|v| v.as_bool()) {
            cfg.show_ticks = b;
        }
        if let Some(b) = root.get("show_labels").and_then(|v| v.as_bool()) {
            cfg.show_labels = b;
        }

        apply_circos_ideogram(ax, &chromosomes, &tracks, &ribbons, &cfg, &theme)
            .map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// Plot flow cytometry events `(x, y)` with a polygon gate `(gate_x, gate_y)` on `ax_idx`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_cytometry_gate(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    n: usize,
    gate_x: *const f64,
    gate_y: *const f64,
    n_gate: usize,
    gate_name: *const c_char,
    plot_mode: *const c_char,
    x_logicle: i32,
    y_logicle: i32,
    transform_gate_vertices: i32,
    show_counts: i32,
    show_legend: i32,
    gate_color: *const c_char,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let vx = unsafe { copy_f64_slice(x, n, "x") }?;
        let vy = unsafe { copy_f64_slice(y, n, "y") }?;
        let gx = unsafe { copy_f64_slice(gate_x, n_gate, "gate_x") }?;
        let gy = unsafe { copy_f64_slice(gate_y, n_gate, "gate_y") }?;
        let poly: Vec<[f64; 2]> = gx.into_iter().zip(gy).map(|(a, b)| [a, b]).collect();
        let name = unsafe { cstr_nonempty(gate_name, "gate_name") }?;
        let mode_str = unsafe { cstr_nonempty(plot_mode, "plot_mode") }?
            .unwrap_or_else(|| "scatter".to_string());
        let mode = match mode_str.trim().to_ascii_lowercase().as_str() {
            "scatter" | "points" => CytometryPlotMode::Scatter,
            "hexbin" | "hex" | "density" => CytometryPlotMode::HexBin,
            "overlay" | "overlay_only" | "gate_only" => CytometryPlotMode::OverlayOnly,
            other => {
                return Err(format!(
                    "unknown cytometry plot_mode {other:?}; expected 'scatter', 'hexbin', or 'overlay_only'"
                ));
            }
        };
        let col_str = unsafe { cstr_nonempty(gate_color, "gate_color") }?;

        let theme = fig.spec.effective_theme();
        let ax = fig
            .spec
            .axes_mut(ax_idx as usize)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_color = parse_opt_cycle_color(col_str, ax, &theme)?;
        let cfg = CytometryGateConfig {
            gate_name: name,
            plot_mode: mode,
            x_logicle: (x_logicle != 0).then(LogicleParams::default),
            y_logicle: (y_logicle != 0).then(LogicleParams::default),
            transform_gate_vertices: transform_gate_vertices != 0,
            gate_edgecolor: parsed_color,
            show_counts: show_counts != 0,
            show_legend: show_legend != 0,
            ..CytometryGateConfig::default()
        };
        apply_cytometry_gate(ax, &vx, &vy, &poly, &cfg, &theme).map_err(|e| e.to_string())?;
        Ok(())
    })
}

fn find_axes_layout_geom_ffi(
    axes: &[AxesLayout],
    target_id: usize,
) -> Option<(Rect, (f64, f64), (f64, f64))> {
    for al in axes {
        if al.axes_id == target_id {
            return Some((al.plot_box, al.x_bounds, al.y_bounds));
        }
        if let Some(tx) = al.twin_x.as_deref()
            && tx.axes_id == target_id
        {
            return Some((al.plot_box, al.x_bounds, tx.bounds));
        }
        if let Some(ty) = al.twin_y.as_deref()
            && ty.axes_id == target_id
        {
            return Some((al.plot_box, ty.bounds, al.y_bounds));
        }
        for twin in &al.extra_twins {
            if twin.axes_id == target_id {
                return match twin.kind.unwrap_or(plotato_core::TwinKind::TwinX) {
                    plotato_core::TwinKind::TwinX => Some((al.plot_box, al.x_bounds, twin.bounds)),
                    plotato_core::TwinKind::TwinY => Some((al.plot_box, twin.bounds, al.y_bounds)),
                };
            }
        }
        for panel in &al.panels {
            if let Some(found) =
                find_axes_layout_geom_ffi(std::slice::from_ref(panel.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
        for inset in &al.insets {
            if let Some(found) =
                find_axes_layout_geom_ffi(std::slice::from_ref(inset.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
    }
    None
}

/// Apply a curated publication journal layout preset (`"nature"`, `"science"`, `"pnas"`,
/// `"ieee"`, `"aps"`, `"cell"`, `"lancet"`, `"nejm"`) to `fig`.
///
/// Pass `aspect == 0.0` or `NaN` to use the preset's default aspect scaled to the grid.
/// Returns `0` on success, `-1` on error (leaving `fig` unmodified on error).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_apply_journal_preset(
    fig: *mut PlotatoFigure,
    name: *const c_char,
    columns: f64,
    aspect: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let name_str = unsafe { cstr_nonempty(name, "name") }?
            .ok_or_else(|| "journal preset name must be non-empty".to_string())?;
        let preset = JournalPreset::from_name(&name_str).ok_or_else(|| {
            format!(
                "unknown journal preset `{name_str}`; available: {}",
                JournalPreset::available_names().join(", ")
            )
        })?;
        let opt_aspect = if aspect.is_nan() || aspect == 0.0 {
            None
        } else {
            Some(aspect)
        };
        let sum_wr: f64 = if fig.spec.grid.width_ratios.is_empty() {
            fig.spec.grid.ncols.max(1) as f64
        } else {
            fig.spec
                .grid
                .width_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let sum_hr: f64 = if fig.spec.grid.height_ratios.is_empty() {
            fig.spec.grid.nrows.max(1) as f64
        } else {
            fig.spec
                .grid
                .height_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let (_, width_in, height_in) =
            preset.validate_dimensions(columns, opt_aspect, sum_hr / sum_wr)?;
        let theme = preset.to_theme();
        fig.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        fig.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        fig.spec.theme = theme;
        fig.spec.dpi = preset.dpi;
        fig.spec.size_in = Some((width_in, height_in));
        Ok(())
    })
}

/// Place non-overlapping point labels on subplot `ax_idx` with deterministic AABB
/// collision avoidance and optional leader/callout arrows.
///
/// Pass `obstacle_x = NULL, obstacle_y = NULL, n_obstacles = 0` to automatically
/// collect obstacle points from existing series on `ax_idx`.
/// Pass negative or `NaN` numeric options (or `max_iter == 0`) to use defaults.
/// Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_adjusted_labels(
    fig: *mut PlotatoFigure,
    ax_idx: u32,
    x: *const f64,
    y: *const f64,
    labels: *const *const c_char,
    n: usize,
    obstacle_x: *const f64,
    obstacle_y: *const f64,
    n_obstacles: usize,
    pad_pt: f64,
    point_pad_pt: f64,
    max_iter: usize,
    draw_arrows: i32,
    arrow_color: *const c_char,
    arrow_width: f64,
    min_arrow_len_pt: f64,
    font_size: f64,
    text_color: *const c_char,
    bold: i32,
    clamp_to_box: i32,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if n == 0 {
            return Ok(());
        }
        if labels.is_null() {
            return Err("labels pointer is null with non-zero length".to_string());
        }
        let vx = unsafe { copy_f64_slice(x, n, "x") }?;
        let vy = unsafe { copy_f64_slice(y, n, "y") }?;
        let lbls = unsafe { copy_cstr_array(labels, n, "labels") }?;

        let obstacles: Vec<(f64, f64)> = if n_obstacles > 0 {
            let ox = unsafe { copy_f64_slice(obstacle_x, n_obstacles, "obstacle_x") }?;
            let oy = unsafe { copy_f64_slice(obstacle_y, n_obstacles, "obstacle_y") }?;
            ox.into_iter().zip(oy).collect()
        } else {
            Vec::new()
        };

        let arrow_col_str = unsafe { cstr_nonempty(arrow_color, "arrow_color") }?;
        let text_col_str = unsafe { cstr_nonempty(text_color, "text_color") }?;

        let theme = fig.spec.effective_theme();
        let axes_id = ax_idx as usize;
        if fig.spec.axes_ref(axes_id).is_none() {
            return Err(format!("unknown axes index {ax_idx}"));
        }

        let layout_geom = solve_layout(&fig.spec)
            .ok()
            .and_then(|layout| find_axes_layout_geom_ffi(&layout.axes, axes_id));
        let fallback_size = fig
            .spec
            .size_in
            .map(|(w, h)| ((w * 72.0 * 0.78).max(72.0), (h * 72.0 * 0.75).max(72.0)))
            .unwrap_or((240.0, 180.0));

        let ax = fig
            .spec
            .axes_mut(axes_id)
            .ok_or_else(|| format!("unknown axes index {ax_idx}"))?;
        let parsed_arrow_col = parse_opt_cycle_color(arrow_col_str, ax, &theme)?;
        let parsed_text_col = parse_opt_cycle_color(text_col_str, ax, &theme)?;

        let eff_fs = if font_size.is_finite() && font_size > 0.0 {
            font_size
        } else {
            theme.font_size
        };
        let defaults = LabelPlacementConfig::default();
        let cfg = LabelPlacementConfig {
            pad_pt: if pad_pt.is_finite() && pad_pt >= 0.0 {
                pad_pt
            } else {
                defaults.pad_pt
            },
            point_pad_pt: if point_pad_pt.is_finite() && point_pad_pt >= 0.0 {
                point_pad_pt
            } else {
                defaults.point_pad_pt
            },
            max_iter: if max_iter > 0 {
                max_iter
            } else {
                defaults.max_iter
            },
            min_arrow_len_pt: if min_arrow_len_pt.is_finite() && min_arrow_len_pt >= 0.0 {
                min_arrow_len_pt
            } else {
                defaults.min_arrow_len_pt
            },
            draw_arrows: draw_arrows != 0,
            arrow_color: parsed_arrow_col,
            arrow_width: if arrow_width.is_finite() && arrow_width > 0.0 {
                arrow_width
            } else {
                defaults.arrow_width
            },
            text_color: parsed_text_col,
            font_size: eff_fs,
            bold: bold != 0,
            clamp_to_box: clamp_to_box != 0,
            ..defaults
        };

        let inputs: Vec<LabelPlacementInput> = vx
            .into_iter()
            .zip(vy)
            .zip(lbls)
            .map(|((xv, yv), txt)| LabelPlacementInput {
                x: xv,
                y: yv,
                text: txt,
                font_size: Some(eff_fs),
            })
            .collect();

        if let Some((pb, xb, yb)) = layout_geom
            && pb.width > 1.0
            && pb.height > 1.0
        {
            apply_adjust_text_with_bounds(
                ax, &inputs, &obstacles, xb, yb, pb.width, pb.height, &cfg,
            );
        } else {
            apply_adjust_text(
                ax,
                &inputs,
                &obstacles,
                fallback_size.0,
                fallback_size.1,
                &cfg,
            );
        }
        Ok(())
    })
}

/// Compose `n` figures horizontally (`figs[0] | figs[1] | ...`), non-destructively.
///
/// Any `NULL` entry in `figs` acts as an empty spacer cell.
/// Pass `width_ratios = NULL` for default proportional widths, or a pointer to `n`
/// finite positive `double`s.
///
/// # Safety
/// - `figs` must point to `n` readable `const PlotatoFigure *` elements (`n >= 1`).
/// - Each non-null element must point to a valid live [`PlotatoFigure`].
/// - If `width_ratios` is non-null, it must point to `n` readable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_compose_h(
    figs: *const *const PlotatoFigure,
    n: usize,
    width_ratios: *const f64,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if n == 0 {
            return Err("plotato_compose_h requires n >= 1".to_string());
        }
        if n > MAX_SUBPLOTS {
            return Err(format!(
                "plotato_compose_h count {n} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if figs.is_null() {
            return Err("null pointer for `figs` in plotato_compose_h".to_string());
        }
        let ratios = if width_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(width_ratios, n, "width_ratios") }?)
        };
        let mut children = Vec::with_capacity(n);
        for i in 0..n {
            let elem = unsafe { figs.add(i).read_unaligned() };
            if elem.is_null() {
                children.push(ComposeNode::Empty);
            } else {
                let fig_ref = unsafe { &*elem };
                children.push(ComposeNode::Figure(Box::new(fig_ref.spec.clone())));
            }
        }
        let root = ComposeNode::HStack { children, ratios };
        let spec = compose_specs(&root, &ComposeOptions::default()).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure { spec })))
    })
}

/// Compose `n` figures vertically (`figs[0] / figs[1] / ...`), non-destructively.
///
/// Any `NULL` entry in `figs` acts as an empty spacer cell.
/// Pass `height_ratios = NULL` for default proportional heights, or a pointer to `n`
/// finite positive `double`s.
///
/// # Safety
/// - `figs` must point to `n` readable `const PlotatoFigure *` elements (`n >= 1`).
/// - Each non-null element must point to a valid live [`PlotatoFigure`].
/// - If `height_ratios` is non-null, it must point to `n` readable `f64` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_compose_v(
    figs: *const *const PlotatoFigure,
    n: usize,
    height_ratios: *const f64,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if n == 0 {
            return Err("plotato_compose_v requires n >= 1".to_string());
        }
        if n > MAX_SUBPLOTS {
            return Err(format!(
                "plotato_compose_v count {n} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if figs.is_null() {
            return Err("null pointer for `figs` in plotato_compose_v".to_string());
        }
        let ratios = if height_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(height_ratios, n, "height_ratios") }?)
        };
        let mut children = Vec::with_capacity(n);
        for i in 0..n {
            let elem = unsafe { figs.add(i).read_unaligned() };
            if elem.is_null() {
                children.push(ComposeNode::Empty);
            } else {
                let fig_ref = unsafe { &*elem };
                children.push(ComposeNode::Figure(Box::new(fig_ref.spec.clone())));
            }
        }
        let root = ComposeNode::VStack { children, ratios };
        let spec = compose_specs(&root, &ComposeOptions::default()).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure { spec })))
    })
}

/// Compose an `nrows x ncols` row-major grid of figures non-destructively with optional
/// ratios, automatic panel lettering, super-title, and collected figure-level legend.
///
/// Any `NULL` entry in `figs` acts as an empty spacer cell.
/// Optional string arguments (`abc_style`, `suptitle`, `collect_legends_side`) may be
/// `NULL` or `""` to omit.
///
/// # Safety
/// - `figs` must point to `nrows * ncols` readable `const PlotatoFigure *` elements.
/// - Each non-null element must point to a valid live [`PlotatoFigure`].
/// - If `width_ratios` is non-null, it must point to `ncols` readable `f64` values.
/// - If `height_ratios` is non-null, it must point to `nrows` readable `f64` values.
/// - Optional C string pointers must be `NULL` or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_compose_grid(
    figs: *const *const PlotatoFigure,
    nrows: usize,
    ncols: usize,
    width_ratios: *const f64,
    height_ratios: *const f64,
    abc_style: *const c_char,
    suptitle: *const c_char,
    collect_legends_side: *const c_char,
) -> *mut PlotatoFigure {
    run_ptr(|| {
        if nrows == 0 || ncols == 0 {
            return Err(format!(
                "plotato_compose_grid requires nrows >= 1 and ncols >= 1, got {nrows}x{ncols}"
            ));
        }
        let total = nrows
            .checked_mul(ncols)
            .ok_or_else(|| format!("grid size overflow: {nrows}x{ncols}"))?;
        if total > MAX_SUBPLOTS {
            return Err(format!(
                "plotato_compose_grid cell count {total} exceeds maximum ({MAX_SUBPLOTS})"
            ));
        }
        if figs.is_null() {
            return Err("null pointer for `figs` in plotato_compose_grid".to_string());
        }
        let wr = if width_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(width_ratios, ncols, "width_ratios") }?)
        };
        let hr = if height_ratios.is_null() {
            None
        } else {
            Some(unsafe { copy_f64_slice(height_ratios, nrows, "height_ratios") }?)
        };
        let abc = unsafe { cstr_nonempty(abc_style, "abc_style") }?.map(|style| AbcConfig {
            style,
            ..AbcConfig::default()
        });
        let title = unsafe { cstr_nonempty(suptitle, "suptitle") }?;
        let collect_side =
            match unsafe { cstr_nonempty(collect_legends_side, "collect_legends_side") }? {
                Some(s) => Some(parse_side(&s)?),
                None => None,
            };

        let mut rows: Vec<Vec<Option<&FigureSpec>>> = Vec::with_capacity(nrows);
        for r in 0..nrows {
            let mut row = Vec::with_capacity(ncols);
            for c in 0..ncols {
                let elem = unsafe { figs.add(r * ncols + c).read_unaligned() };
                if elem.is_null() {
                    row.push(None);
                } else {
                    let fig_ref = unsafe { &*elem };
                    row.push(Some(&fig_ref.spec));
                }
            }
            rows.push(row);
        }

        let opts = ComposeOptions {
            abc,
            suptitle: title,
            collect_legends: collect_side,
            ..ComposeOptions::default()
        };
        let spec =
            compose_grid(&rows, wr.as_deref(), hr.as_deref(), &opts).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(PlotatoFigure { spec })))
    })
}

/// Return the 0-based axes ID covering 0-based grid cell `(row, col)` (including
/// spanning cells), or `-1` if `fig` is `NULL`, `(row, col)` is out of bounds, or
/// the cell is an empty spacer.
///
/// # Safety
/// `fig` must be `NULL` or a valid pointer to a live [`PlotatoFigure`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_axes_at_cell(
    fig: *const PlotatoFigure,
    row: u32,
    col: u32,
) -> i32 {
    run_count(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let r = row as usize;
        let c = col as usize;
        if r >= fig.spec.grid.nrows || c >= fig.spec.grid.ncols {
            return Err(format!(
                "grid cell ({r}, {c}) is out of bounds for {}x{} grid",
                fig.spec.grid.nrows, fig.spec.grid.ncols
            ));
        }
        for ax in &fig.spec.axes {
            let r_end = ax.cell.row.saturating_add(ax.cell.rowspan);
            let c_end = ax.cell.col.saturating_add(ax.cell.colspan);
            if r >= ax.cell.row && r < r_end && c >= ax.cell.col && c < c_end {
                return i32::try_from(ax.id)
                    .map_err(|_| format!("axes id {} overflows i32", ax.id));
            }
        }
        Err(format!("grid cell ({r}, {c}) is an empty spacer cell"))
    })
}

/// Lint `fig` with Plotato's pure-Rust publication & accessibility linter and return a
/// newly allocated NUL-terminated UTF-8 JSON `CheckReport` string, or `NULL` on error.
///
/// Pass `journal = NULL` for general publication checks, or a journal name (e.g. `"nature"`,
/// `"science"`, `"pnas"`, `"cell"`, `"ieee"`, `"aps"`, `"elsevier"`, `"agu"`).
/// Pass `min_font_pt == 0.0` or `NaN` to use the journal/default minimum font threshold.
/// Free the returned string with [`plotato_string_free`].
///
/// # Safety
/// `fig` and `journal` (when non-null) must be valid pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_check_json(
    fig: *const PlotatoFigure,
    journal: *const c_char,
    check_cvd: bool,
    min_font_pt: f64,
) -> *mut c_char {
    run_ptr(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        let journal_opt = if journal.is_null() {
            None
        } else {
            let s = unsafe { CStr::from_ptr(journal) }
                .to_str()
                .map_err(|_| "journal string is not valid UTF-8".to_string())?
                .trim();
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        };
        let min_font_opt = if min_font_pt.is_nan() || min_font_pt == 0.0 {
            None
        } else if min_font_pt.is_finite() && min_font_pt > 0.0 {
            Some(min_font_pt)
        } else {
            return Err(format!(
                "min_font_pt must be > 0.0, 0.0, or NaN, got {min_font_pt}"
            ));
        };
        let opts = CheckOptions {
            journal: journal_opt,
            cvd: check_cvd,
            min_font_pt: min_font_opt,
            ..CheckOptions::default()
        };
        let report = check_figure_with(&fig.spec, &opts).map_err(|e| e.to_string())?;
        let json = report.to_json().map_err(|e| e.to_string())?;
        let cstr = CString::new(json).map_err(|e| e.to_string())?;
        Ok(cstr.into_raw())
    })
}

/// Free a NUL-terminated UTF-8 string returned by [`plotato_figure_check_json`].
///
/// Safe no-op on `NULL`.
///
/// # Safety
/// `s` must be `NULL` or a pointer previously returned by [`plotato_figure_check_json`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_string_free(s: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if s.is_null() {
            return;
        }
        unsafe {
            let _ = CString::from_raw(s);
        }
    }));
}

/// Render `fig` at `dpi` (or `fig.spec.dpi` when `dpi == 0.0`) via the pure-Rust CPU
/// rasterizer and apply physiologically accurate CVD simulation (`cvd_type`:
/// `0=protanopia`, `1=deuteranopia`, `2=tritanopia`, `3=achromatopsia`; `severity` in `[0, 1]`).
///
/// Writes the PNG byte length to `*out_len` and returns a heap pointer freed with
/// [`plotato_bytes_free`], or `NULL` on error (`*out_len = 0`).
///
/// # Safety
/// `fig` and `out_len` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_figure_to_cvd_png(
    fig: *const PlotatoFigure,
    cvd_type: i32,
    severity: f64,
    dpi: f64,
    out_len: *mut usize,
) -> *mut u8 {
    if !out_len.is_null() {
        unsafe {
            *out_len = 0;
        }
    }
    run_ptr(|| {
        let fig = unsafe { fig.as_ref() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if out_len.is_null() {
            return Err("out_len pointer is null".to_string());
        }
        let cvd = CvdType::from_c_int(cvd_type).ok_or_else(|| {
            format!("invalid cvd_type {cvd_type}; expected 0..=3 (protanopia, deuteranopia, tritanopia, achromatopsia)")
        })?;
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(format!(
                "CVD severity must be finite and in [0.0, 1.0], got {severity}"
            ));
        }
        if !dpi.is_finite() || dpi < 0.0 {
            return Err(format!("invalid dpi: {dpi}"));
        }
        let effective_dpi = if dpi > 0.0 { dpi } else { fig.spec.dpi };
        let mut img = plotato_render_wgpu::render_rgba_cpu(&fig.spec, effective_dpi)
            .map_err(|e| e.to_string())?;
        simulate_cvd_rgba_buffer(&mut img.pixels, cvd, severity);
        let png = plotato_render_wgpu::encode_png(&img).map_err(|e| e.to_string())?;
        let boxed = png.into_boxed_slice();
        let len = boxed.len();
        let ptr = Box::into_raw(boxed) as *mut u8;
        unsafe {
            *out_len = len;
        }
        Ok(ptr)
    })
}

/// Free a byte buffer previously returned by [`plotato_figure_to_cvd_png`].
///
/// Safe no-op on `NULL` or `len == 0`.
///
/// # Safety
/// `(ptr, len)` must be `(NULL, _)` or an exact `(ptr, out_len)` pair returned by
/// [`plotato_figure_to_cvd_png`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_bytes_free(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if ptr.is_null() || len == 0 {
            return;
        }
        unsafe {
            let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = Box::from_raw(slice_ptr);
        }
    }));
}

/// Simulate Color Vision Deficiency on a single sRGB `(r, g, b)` color.
///
/// `cvd_type`: `0=protanopia`, `1=deuteranopia`, `2=tritanopia`, `3=achromatopsia`.
/// `severity`: finite value in `[0.0, 1.0]`.
/// Returns `0` on success, `-1` on error.
///
/// # Safety
/// `out_r`, `out_g`, and `out_b` must be valid non-null pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn plotato_simulate_cvd_rgb(
    r: u8,
    g: u8,
    b: u8,
    cvd_type: i32,
    severity: f64,
    out_r: *mut u8,
    out_g: *mut u8,
    out_b: *mut u8,
) -> i32 {
    run_status(|| {
        if out_r.is_null() || out_g.is_null() || out_b.is_null() {
            return Err("output channel pointer is null".to_string());
        }
        let cvd = CvdType::from_c_int(cvd_type).ok_or_else(|| {
            format!("invalid cvd_type {cvd_type}; expected 0..=3 (protanopia, deuteranopia, tritanopia, achromatopsia)")
        })?;
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(format!(
                "CVD severity must be finite and in [0.0, 1.0], got {severity}"
            ));
        }
        let [sr, sg, sb] = simulate_cvd_rgb([r, g, b], cvd, severity);
        unsafe {
            *out_r = sr;
            *out_g = sg;
            *out_b = sb;
        }
        Ok(())
    })
}

/// Shared helper to parse C99 datashade options and run point or line aggregation.
#[allow(clippy::too_many_arguments)]
unsafe fn add_datashade_common(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    values: *const f64,
    n: usize,
    nx: usize,
    ny: usize,
    agg: *const c_char,
    how: *const c_char,
    cmap: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
    lines: bool,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !alpha.is_finite() {
            return Err(format!("datashade alpha must be finite, got {alpha}"));
        }
        let x_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if x.is_null() {
                return Err("datashade x pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(x, n) }
        };
        let y_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if y.is_null() {
                return Err("datashade y pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(y, n) }
        };
        let values_opt: Option<&[f64]> = if values.is_null() {
            None
        } else if n == 0 {
            Some(&[])
        } else {
            Some(unsafe { slice::from_raw_parts(values, n) })
        };

        let agg_parsed = match unsafe { cstr_nonempty(agg, "agg") }? {
            Some(s) => s.parse::<DatashadeAgg>().map_err(|e| e.to_string())?,
            None => DatashadeAgg::Count,
        };
        let how_parsed = match unsafe { cstr_nonempty(how, "how") }? {
            Some(s) => s.parse::<DatashadeHow>().map_err(|e| e.to_string())?,
            None => DatashadeHow::EqHist,
        };
        let cmap_name =
            unsafe { cstr_nonempty(cmap, "cmap") }?.unwrap_or_else(|| "viridis".to_string());

        let cfg = DatashadeConfig {
            nx: if nx == 0 { 600 } else { nx },
            ny: if ny == 0 { 400 } else { ny },
            agg: agg_parsed,
            how: how_parsed,
            cmap: cmap_name,
            spread_px,
            dynspread,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            ..DatashadeConfig::default()
        };

        if lines {
            apply_datashade_lines(&mut fig.spec, axes_id, x_slice, y_slice, values_opt, &cfg)
                .map_err(|e| e.to_string())?;
        } else {
            apply_datashade_points(&mut fig.spec, axes_id, x_slice, y_slice, values_opt, &cfg)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    })
}

/// Aggregate and shade a 2D point cloud `(x, y)` (with optional `values`) onto subplot `axes_id`.
///
/// Pass `NULL` for `values`, `agg`, `how`, or `cmap` to use defaults (`count`, `eq_hist`, `viridis`).
/// Pass `0` for `nx` or `ny` to use default resolution (`600 x 400`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_datashade_points(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    values: *const f64,
    n: usize,
    nx: usize,
    ny: usize,
    agg: *const c_char,
    how: *const c_char,
    cmap: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
) -> i32 {
    unsafe {
        add_datashade_common(
            fig, axes_id, x, y, values, n, nx, ny, agg, how, cmap, spread_px, dynspread, alpha,
            false,
        )
    }
}

/// Aggregate and shade 2D polylines `(x, y)` (splitting on `NaN`/`Inf`) onto subplot `axes_id`.
///
/// Pass `NULL` for `values`, `agg`, `how`, or `cmap` to use defaults (`count`, `eq_hist`, `viridis`).
/// Pass `0` for `nx` or `ny` to use default resolution (`600 x 400`).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_datashade_lines(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    values: *const f64,
    n: usize,
    nx: usize,
    ny: usize,
    agg: *const c_char,
    how: *const c_char,
    cmap: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
) -> i32 {
    unsafe {
        add_datashade_common(
            fig, axes_id, x, y, values, n, nx, ny, agg, how, cmap, spread_px, dynspread, alpha,
            true,
        )
    }
}

/// Aggregate and shade a categorical 2D point cloud `(x, y, categories)` with per-category
/// color strings (`colors[0..n_colors]`, e.g. `"red"`, `"#0082c8"`, `"C0"`) onto subplot `axes_id`.
///
/// Pass `NULL` for `how` to use default `"eq_hist"`. Pass `0` for `nx` or `ny` to use `600 x 400`.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn plotato_add_datashade_categorical(
    fig: *mut PlotatoFigure,
    axes_id: usize,
    x: *const f64,
    y: *const f64,
    categories: *const u32,
    n: usize,
    colors: *const *const c_char,
    n_colors: usize,
    nx: usize,
    ny: usize,
    how: *const c_char,
    spread_px: usize,
    dynspread: bool,
    alpha: f64,
) -> i32 {
    run_status(|| {
        let fig = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
        if !alpha.is_finite() {
            return Err(format!("datashade alpha must be finite, got {alpha}"));
        }
        let x_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if x.is_null() {
                return Err("datashade x pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(x, n) }
        };
        let y_slice: &[f64] = if n == 0 {
            &[]
        } else {
            if y.is_null() {
                return Err("datashade y pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(y, n) }
        };
        let cat_slice: &[u32] = if n == 0 {
            &[]
        } else {
            if categories.is_null() {
                return Err("datashade categories pointer is null".to_string());
            }
            unsafe { slice::from_raw_parts(categories, n) }
        };

        let theme = fig.spec.effective_theme();
        let cycle = fig
            .spec
            .axes_ref(axes_id)
            .and_then(|ax| ax.config.cycle.as_ref())
            .unwrap_or(&theme.cycle);

        let mut palette: Vec<[u8; 4]> = Vec::with_capacity(n_colors);
        if n_colors > 0 {
            if colors.is_null() {
                return Err("datashade colors pointer is null".to_string());
            }
            let ptrs = unsafe { slice::from_raw_parts(colors, n_colors) };
            for (idx, &cptr) in ptrs.iter().enumerate() {
                let s = unsafe { cstr_nonempty(cptr, "color") }?
                    .ok_or_else(|| format!("datashade colors[{idx}] is null or empty"))?;
                let col = parse_color_with_cycle(&s, cycle)
                    .map_err(|e| format!("invalid datashade color '{s}': {e}"))?;
                palette.push(col.to_rgba8());
            }
        } else if n > 0 {
            let max_cat = cat_slice.iter().copied().max().unwrap_or(0) as usize;
            if max_cat >= 4096 {
                return Err(format!(
                    "datashade category index {max_cat} requires an explicit colors palette"
                ));
            }
            for idx in 0..=max_cat {
                palette.push(cycle.color_at(idx).to_rgba8());
            }
        }

        let how_parsed = match unsafe { cstr_nonempty(how, "how") }? {
            Some(s) => s.parse::<DatashadeHow>().map_err(|e| e.to_string())?,
            None => DatashadeHow::EqHist,
        };

        let cfg = DatashadeConfig {
            nx: if nx == 0 { 600 } else { nx },
            ny: if ny == 0 { 400 } else { ny },
            how: how_parsed,
            spread_px,
            dynspread,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            ..DatashadeConfig::default()
        };

        apply_datashade_categorical(
            &mut fig.spec,
            axes_id,
            x_slice,
            y_slice,
            cat_slice,
            &palette,
            &cfg,
        )
        .map_err(|e| e.to_string())?;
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
        let s_logicle = cstr("logicle");
        assert_eq!(
            unsafe { plotato_set_axes_scale(fig, 1, ptr::null(), s_logicle.as_ptr()) },
            0
        );
        assert_eq!(
            unsafe { &(*fig).spec().axes_ref(1).unwrap().config.yscale },
            &ScaleKind::logicle_default()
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

        // GeoRaster via C99 FFI on Robinson + Orthographic
        let fig_r = plotato_figure_new(1, 1, 6.0, 3.6, 96.0);
        let proj_robin = cstr("robinson");
        assert_eq!(
            unsafe { plotato_set_axes_geo(fig_r, 0, proj_robin.as_ptr(), f64::NAN, f64::NAN) },
            0
        );
        let rdata: Vec<f64> = (0..(18 * 36)).map(|i| (i as f64) * 0.01).collect();
        let interp_b = cstr("bilinear");
        assert_eq!(
            unsafe {
                plotato_add_geo_raster(
                    fig_r,
                    0,
                    rdata.as_ptr(),
                    18,
                    36,
                    -180.0,
                    180.0,
                    -90.0,
                    90.0,
                    cmap_v.as_ptr(),
                    f64::NAN,
                    f64::NAN,
                    interp_b.as_ptr(),
                    -9999.0,
                    48,
                    96,
                    1.0,
                )
            },
            0
        );
        // Invalid interp returns error
        let bad_interp = cstr("cubic_invalid");
        assert_eq!(
            unsafe {
                plotato_add_geo_raster(
                    fig_r,
                    0,
                    rdata.as_ptr(),
                    18,
                    36,
                    -180.0,
                    180.0,
                    -90.0,
                    90.0,
                    cmap_v.as_ptr(),
                    f64::NAN,
                    f64::NAN,
                    bad_interp.as_ptr(),
                    f64::NAN,
                    48,
                    96,
                    1.0,
                )
            },
            -1
        );
        let svg_r = take_buffer_string(unsafe { plotato_render_svg(fig_r) });
        assert!(svg_r.contains("<image href=\"data:image/png;base64,"));
        let pdf_r = take_buffer_bytes(unsafe { plotato_render_pdf(fig_r) });
        assert!(pdf_r.starts_with(b"%PDF-"));
        unsafe { plotato_figure_free(fig_r) };

        let pdf = take_buffer_bytes(unsafe { plotato_render_pdf(fig) });
        assert!(pdf.starts_with(b"%PDF-"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ffi_chem_formula_geo_projections_and_sci_helpers() {
        // 1. Chemical formula formatter (and null guard)
        let f_expr = cstr("H2SO4 + 2 NaOH -> Na2SO4 + 2 H2O");
        let f_out = take_buffer_string(unsafe { plotato_format_chem_formula(f_expr.as_ptr()) });
        assert!(f_out.contains("H₂SO₄"));
        assert!(f_out.contains("→"));

        let null_chem = unsafe { plotato_format_chem_formula(ptr::null()) };
        assert!(null_chem.ptr.is_null());
        assert!(last_error_string().unwrap().contains("null"));

        // 2. Geo projection names & setting geo projections (including new projections)
        let names = take_buffer_string(plotato_geo_projection_names());
        let name_list: Vec<&str> = names.lines().collect();
        assert!(name_list.len() >= 51);
        assert!(name_list.contains(&"spilhaus"));
        assert!(name_list.contains(&"healpix"));

        let fig = plotato_figure_new(2, 3, 12.0, 8.0, 100.0);
        assert!(!fig.is_null());

        let spil = cstr("spilhaus");
        assert_eq!(
            unsafe { plotato_set_axes_geo(fig, 0, spil.as_ptr(), f64::NAN, f64::NAN) },
            0
        );
        let bad_proj = cstr("not_a_projection");
        assert_eq!(
            unsafe { plotato_set_axes_geo(fig, 0, bad_proj.as_ptr(), 0.0, 0.0) },
            -1
        );

        // 3. Stereonet + Smith + NMR
        let schmidt = cstr("schmidt");
        assert_eq!(
            unsafe { plotato_add_stereonet_grid(fig, 1, schmidt.as_ptr(), 10.0, 1) },
            0
        );
        let strikes = [30.0, 140.0];
        let dips = [45.0, 60.0];
        assert_eq!(
            unsafe {
                plotato_add_stereonet_planes(
                    fig,
                    1,
                    strikes.as_ptr(),
                    dips.as_ptr(),
                    2,
                    schmidt.as_ptr(),
                    ptr::null(),
                    1.4,
                )
            },
            0
        );

        assert_eq!(unsafe { plotato_add_smith_grid(fig, 2, 1, 1) }, 0);
        let zr = [25.0, 50.0, 75.0];
        let zi = [-25.0, 0.0, 30.0];
        assert_eq!(
            unsafe {
                plotato_add_smith_impedance(
                    fig,
                    2,
                    zr.as_ptr(),
                    zi.as_ptr(),
                    3,
                    50.0,
                    ptr::null(),
                    1.6,
                    ptr::null(),
                )
            },
            0
        );

        let ppm: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        let inten: Vec<f64> = ppm
            .iter()
            .map(|&p| (-(p - 7.2).powi(2) / 0.04).exp())
            .collect();
        assert_eq!(
            unsafe {
                plotato_add_nmr_spectrum(
                    fig,
                    3,
                    ppm.as_ptr(),
                    inten.as_ptr(),
                    ppm.len(),
                    1,
                    1,
                    ptr::null(),
                    1.2,
                    ptr::null(),
                )
            },
            0
        );

        // 4. Kaplan-Meier + stat helpers + phylo tree
        let g1 = [1.0, 2.0, 3.0, 4.0];
        let g2 = [5.0, 6.0, 7.0, 8.0];
        let p_t = unsafe { plotato_welch_ttest_pvalue(g1.as_ptr(), 4, g2.as_ptr(), 4) };
        let p_u = unsafe { plotato_mann_whitney_u_pvalue(g1.as_ptr(), 4, g2.as_ptr(), 4) };
        assert!(p_t.is_finite() && p_t < 0.01);
        assert!(p_u.is_finite() && p_u < 0.05);

        let km_t = [2.0, 4.0, 6.0, 8.0, 3.0, 6.0, 9.0, 12.0];
        let km_e = [1_i32, 0, 1, 1, 1, 0, 0, 1];
        let km_lens = [4usize, 4usize];
        let c0 = cstr("Ctrl");
        let c1 = cstr("Drug");
        let km_lbls = [c0.as_ptr(), c1.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_kaplan_meier(
                    fig,
                    4,
                    km_t.as_ptr(),
                    km_e.as_ptr(),
                    km_lens.as_ptr(),
                    km_lbls.as_ptr(),
                    2,
                    1,
                    1,
                    1,
                    1,
                )
            },
            0
        );

        let nwk = cstr("((Human:0.2,Chimp:0.2)98:0.3,Mouse:0.5);");
        let rect = cstr("rectangular");
        assert_eq!(
            unsafe { plotato_add_phylo_tree(fig, 5, nwk.as_ptr(), rect.as_ptr(), 1, 1) },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Human"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 72.0) });
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn ffi_remaining_sci_chem_bio_helpers_roundtrip() {
        let fig = plotato_figure_new(2, 4, 16.0, 8.0, 96.0);
        assert!(!fig.is_null());

        // 0: Skew-T
        assert_eq!(
            unsafe { plotato_add_skewt_grid(fig, 0, 100.0, 1050.0, -40.0, 50.0) },
            0
        );
        let p = [1000.0, 850.0, 700.0, 500.0, 300.0];
        let t = [25.0, 15.0, 4.0, -14.0, -38.0];
        let td = [18.0, 10.0, -2.0, -22.0, -48.0];
        assert_eq!(
            unsafe {
                plotato_add_skewt_sounding(
                    fig,
                    0,
                    p.as_ptr(),
                    t.as_ptr(),
                    td.as_ptr(),
                    p.len(),
                    1,
                    1,
                )
            },
            0
        );

        // 1: Poincare + Stereonet poles
        assert_eq!(unsafe { plotato_add_poincare_grid(fig, 1, 1, 7, 3) }, 0);
        let trends = [45.0, 210.0];
        let plunges = [30.0, 55.0];
        assert_eq!(
            unsafe {
                plotato_add_stereonet_poles(
                    fig,
                    1,
                    trends.as_ptr(),
                    plunges.as_ptr(),
                    2,
                    ptr::null(),
                    ptr::null(),
                    32.0,
                )
            },
            0
        );

        // 2: Quaternary frame + scatter
        let la = cstr("A");
        let lb = cstr("B");
        let lc = cstr("C");
        let ld = cstr("D");
        assert_eq!(
            unsafe {
                plotato_add_quaternary_frame(
                    fig,
                    2,
                    -45.0,
                    20.0,
                    la.as_ptr(),
                    lb.as_ptr(),
                    lc.as_ptr(),
                    ld.as_ptr(),
                )
            },
            0
        );
        let qa = [0.4, 0.2];
        let qb = [0.3, 0.4];
        let qc = [0.2, 0.2];
        let qd = [0.1, 0.2];
        assert_eq!(
            unsafe {
                plotato_add_quaternary_scatter(
                    fig,
                    2,
                    qa.as_ptr(),
                    qb.as_ptr(),
                    qc.as_ptr(),
                    qd.as_ptr(),
                    2,
                    f64::NAN,
                    f64::NAN,
                    ptr::null(),
                    30.0,
                    ptr::null(),
                )
            },
            0
        );

        // 3: IR + CV
        let wn = [4000.0, 3400.0, 2900.0, 1715.0, 1000.0, 400.0];
        let resp = [98.0, 45.0, 62.0, 22.0, 75.0, 96.0];
        assert_eq!(
            unsafe {
                plotato_add_ir_spectrum(
                    fig,
                    3,
                    wn.as_ptr(),
                    resp.as_ptr(),
                    wn.len(),
                    1,
                    1,
                    ptr::null(),
                    1.2,
                    ptr::null(),
                )
            },
            0
        );

        // 4: Nyquist + Tie-line + Molecule2D
        let zr = [10.0, 20.0, 45.0, 70.0, 80.0];
        let zi = [-2.0, -28.0, -35.0, -25.0, -3.0];
        assert_eq!(
            unsafe {
                plotato_add_nyquist(
                    fig,
                    4,
                    zr.as_ptr(),
                    zi.as_ptr(),
                    zr.len(),
                    1,
                    ptr::null(),
                    4.5,
                    ptr::null(),
                )
            },
            0
        );

        // 5: Arrhenius + Tie-line
        let tk = [290.0, 300.0, 310.0, 320.0, 330.0];
        let rk = [0.012, 0.028, 0.061, 0.130, 0.270];
        assert_eq!(
            unsafe {
                plotato_add_arrhenius(
                    fig,
                    5,
                    tk.as_ptr(),
                    rk.as_ptr(),
                    tk.len(),
                    0,
                    1,
                    1,
                    ptr::null(),
                    ptr::null(),
                )
            },
            0
        );

        // 6: Molecule2D preset + stat bracket + tie line
        let caf = cstr("caffeine");
        assert_eq!(
            unsafe {
                plotato_add_molecule2d_preset(fig, 6, caf.as_ptr(), f64::NAN, f64::NAN, 0.0, 0.0)
            },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_tie_line(fig, 6, 0.2, 0.8, 0.5, 0.4, ptr::null(), ptr::null(), 1)
            },
            0
        );
        assert_eq!(
            unsafe { plotato_add_stat_bracket(fig, 6, 0.1, 0.9, f64::NAN, ptr::null(), 0.002) },
            0
        );

        // 7: Dose-response + Manhattan + SeqLogo + Broken axes
        let d_vals = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0];
        let r_vals = [98.0, 92.0, 68.0, 32.0, 8.0, 3.0];
        let dr_lens = [6usize];
        let dr_lbl = cstr("Drug X");
        let dr_lbls = [dr_lbl.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_dose_response(
                    fig,
                    7,
                    d_vals.as_ptr(),
                    r_vals.as_ptr(),
                    dr_lens.as_ptr(),
                    dr_lbls.as_ptr(),
                    1,
                    1,
                    1,
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));

        // Broken axes + Manhattan + SeqLogo on separate figure
        let fig2 = plotato_figure_new(1, 4, 14.0, 3.5, 96.0);
        assert!(!fig2.is_null());
        let b_ids = [0_u32, 1_u32];
        let b_lo = [0.0, 90.0];
        let b_hi = [10.0, 100.0];
        assert_eq!(
            unsafe {
                plotato_configure_broken_axes(
                    fig2,
                    b_ids.as_ptr(),
                    b_lo.as_ptr(),
                    b_hi.as_ptr(),
                    2,
                    0,
                    8.0,
                    1,
                )
            },
            0
        );
        let c1 = cstr("1");
        let c2 = cstr("2");
        let chrs = [c1.as_ptr(), c1.as_ptr(), c2.as_ptr()];
        let mpos = [100.0, 500.0, 250.0];
        let mpv = [1e-9, 1e-3, 1e-6];
        assert_eq!(
            unsafe {
                plotato_add_manhattan(
                    fig2,
                    2,
                    chrs.as_ptr(),
                    mpos.as_ptr(),
                    mpv.as_ptr(),
                    3,
                    f64::NAN,
                    f64::NAN,
                )
            },
            0
        );
        let pwm = [0.85, 0.05, 0.05, 0.05, 0.05, 0.85, 0.05, 0.05];
        let dna = cstr("dna");
        assert_eq!(
            unsafe { plotato_add_seqlogo(fig2, 3, pwm.as_ptr(), 2, dna.as_ptr(), 0) },
            0
        );
        let svg2 = take_buffer_string(unsafe { plotato_render_svg(fig2) });
        assert!(svg2.contains("<svg"));

        unsafe {
            plotato_figure_free(fig);
            plotato_figure_free(fig2);
        }
    }

    #[test]
    fn ffi_full_sci_proj_chem_and_bio_parity_roundtrip() {
        // Figure 1: Scientific projections (5) + Chemistry (4)
        let fig1 = plotato_figure_new(3, 3, 14.0, 11.0, 96.0);
        assert!(!fig1.is_null());

        // 0: Stereonet grid + small circle
        let schmidt = cstr("schmidt");
        assert_eq!(
            unsafe { plotato_add_stereonet_grid(fig1, 0, schmidt.as_ptr(), 15.0, 1) },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_stereonet_small_circle(
                    fig1,
                    0,
                    120.0,
                    40.0,
                    20.0,
                    schmidt.as_ptr(),
                    ptr::null(),
                    1.5,
                )
            },
            0
        );

        // 1: IPF triangle
        let dirs = [0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0];
        let il0 = cstr("G1");
        let il1 = cstr("G2");
        let il2 = cstr("G3");
        let il3 = cstr("G4");
        let il_ptrs = [il0.as_ptr(), il1.as_ptr(), il2.as_ptr(), il3.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_ipf_triangle(
                    fig1,
                    1,
                    dirs.as_ptr(),
                    4,
                    ptr::null(),
                    1,
                    1,
                    ptr::null(),
                    36.0,
                    il_ptrs.as_ptr(),
                )
            },
            0
        );

        // 2: Poincare grid + geodesics + nodes
        assert_eq!(unsafe { plotato_add_poincare_grid(fig1, 2, 1, 0, 0) }, 0);
        let p_edges = [-0.4, 0.0, 0.4, 0.3, 0.4, 0.3, -0.2, -0.5];
        assert_eq!(
            unsafe {
                plotato_add_poincare_geodesics(
                    fig1,
                    2,
                    p_edges.as_ptr(),
                    2,
                    ptr::null(),
                    1.3,
                    0.85,
                    ptr::null(),
                )
            },
            0
        );
        let pnx = [-0.4, 0.4, -0.2];
        let pny = [0.0, 0.3, -0.5];
        let pn0 = cstr("Root");
        let pn1 = cstr("LeafA");
        let pn2 = cstr("LeafB");
        let pn_ptrs = [pn0.as_ptr(), pn1.as_ptr(), pn2.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_poincare_nodes(
                    fig1,
                    2,
                    pnx.as_ptr(),
                    pny.as_ptr(),
                    3,
                    pn_ptrs.as_ptr(),
                    ptr::null(),
                    40.0,
                    1,
                    ptr::null(),
                )
            },
            0
        );

        // 3: Quaternary frame + line
        assert_eq!(
            unsafe {
                plotato_add_quaternary_frame(
                    fig1,
                    3,
                    -45.0,
                    20.0,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                )
            },
            0
        );
        let qa = [0.7, 0.4, 0.1];
        let qb = [0.1, 0.3, 0.5];
        let qc = [0.1, 0.2, 0.2];
        let qd = [0.1, 0.1, 0.2];
        assert_eq!(
            unsafe {
                plotato_add_quaternary_line(
                    fig1,
                    3,
                    qa.as_ptr(),
                    qb.as_ptr(),
                    qc.as_ptr(),
                    qd.as_ptr(),
                    3,
                    f64::NAN,
                    f64::NAN,
                    ptr::null(),
                    1.8,
                    ptr::null(),
                )
            },
            0
        );

        // 4: Energy diagram (JSON)
        let energy_json = cstr(
            r##"{
              "pathways": [
                {
                  "name": "Uncatalyzed",
                  "color": "#2b5b84",
                  "states": [
                    {"label": "R", "energy": 0.0},
                    {"label": "TS1", "energy": 22.0, "is_transition_state": true},
                    {"label": "P", "energy": -6.0}
                  ]
                }
              ],
              "brackets": [{"from_state": 0, "to_state": 1, "pathway": 0}],
              "connector_style": "smooth",
              "show_zero_line": true
            }"##,
        );
        assert_eq!(
            unsafe { plotato_add_energy_diagram(fig1, 4, energy_json.as_ptr()) },
            0
        );
        let loc_ur = cstr("upper right");
        assert_eq!(unsafe { plotato_add_legend(fig1, 4, loc_ur.as_ptr()) }, 0);

        // 5: MS Mirror
        let qmz = [55.05, 91.05, 119.08, 150.10];
        let qi = [30.0, 100.0, 45.0, 20.0];
        let rmz = [55.05, 91.06, 105.07, 150.10];
        let ri = [28.0, 95.0, 50.0, 18.0];
        assert_eq!(
            unsafe {
                plotato_add_ms_mirror(
                    fig1,
                    5,
                    qmz.as_ptr(),
                    qi.as_ptr(),
                    4,
                    rmz.as_ptr(),
                    ri.as_ptr(),
                    4,
                    0.02,
                    1,
                    1,
                    ptr::null(),
                    ptr::null(),
                )
            },
            0
        );

        // 6 & 7: Bode magnitude & phase
        let freqs = [0.1, 1.0, 10.0, 100.0, 1000.0];
        let bzr = [100.0, 95.0, 60.0, 20.0, 10.0];
        let bzi = [-5.0, -25.0, -45.0, -20.0, -2.0];
        assert_eq!(
            unsafe {
                plotato_add_bode_magnitude(
                    fig1,
                    6,
                    freqs.as_ptr(),
                    bzr.as_ptr(),
                    bzi.as_ptr(),
                    5,
                    ptr::null(),
                    1.6,
                    ptr::null(),
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_bode_phase(
                    fig1,
                    7,
                    freqs.as_ptr(),
                    bzr.as_ptr(),
                    bzi.as_ptr(),
                    5,
                    1,
                    1,
                    ptr::null(),
                    1.6,
                    ptr::null(),
                )
            },
            0
        );

        // 8: Dendrogram + cluster order
        let cl_data = [
            0.0, 0.1, 0.2, //
            0.1, 0.0, 0.1, //
            5.0, 5.1, 4.9, //
            5.2, 4.9, 5.1, //
        ];
        let mut leaf_order = [0usize; 4];
        assert_eq!(
            unsafe {
                plotato_hierarchical_cluster_order(
                    cl_data.as_ptr(),
                    4,
                    3,
                    ptr::null(),
                    ptr::null(),
                    leaf_order.as_mut_ptr(),
                )
            },
            0
        );
        let mut leaf_order2 = [0usize; 4];
        assert_eq!(
            unsafe {
                plotato_add_dendrogram(
                    fig1,
                    8,
                    cl_data.as_ptr(),
                    4,
                    3,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    1.2,
                    leaf_order2.as_mut_ptr(),
                )
            },
            0
        );
        assert_eq!(leaf_order, leaf_order2);

        let svg1 = take_buffer_string(unsafe { plotato_render_svg(fig1) });
        assert!(svg1.contains("<svg"));
        assert!(svg1.contains("Root"));
        assert!(svg1.contains("Uncatalyzed"));

        // Figure 2: Biosciences & Clinical (remaining 11 functions)
        let fig2 = plotato_figure_new(4, 3, 15.0, 15.0, 96.0);
        assert!(!fig2.is_null());

        // 0: Risk table
        let rg0 = cstr("Control");
        let rg1 = cstr("Treated");
        let rg_ptrs = [rg0.as_ptr(), rg1.as_ptr()];
        let rtimes = [0.0, 6.0, 12.0];
        let rcounts = [50usize, 32, 18, 50, 44, 35];
        assert_eq!(
            unsafe {
                plotato_add_risk_table(
                    fig2,
                    0,
                    rg_ptrs.as_ptr(),
                    2,
                    rtimes.as_ptr(),
                    3,
                    rcounts.as_ptr(),
                    ptr::null(),
                )
            },
            0
        );

        // 1: Miami plot
        let mc1 = cstr("1");
        let mc2 = cstr("2");
        let mchrs = [mc1.as_ptr(), mc1.as_ptr(), mc2.as_ptr()];
        let mpos = [100.0, 400.0, 200.0];
        let mpt = [1e-9, 1e-3, 1e-6];
        let mpb = [1e-2, 1e-8, 1e-4];
        let tl = cstr("Trait A");
        let bl = cstr("Trait B");
        assert_eq!(
            unsafe {
                plotato_add_miami(
                    fig2,
                    1,
                    mchrs.as_ptr(),
                    mpos.as_ptr(),
                    mpt.as_ptr(),
                    ptr::null(),
                    3,
                    mchrs.as_ptr(),
                    mpos.as_ptr(),
                    mpb.as_ptr(),
                    ptr::null(),
                    3,
                    f64::NAN,
                    f64::NAN,
                    tl.as_ptr(),
                    bl.as_ptr(),
                )
            },
            0
        );

        // 2: scRNA dotplot
        let sg0 = cstr("T cells");
        let sg1 = cstr("B cells");
        let sg_ptrs = [sg0.as_ptr(), sg1.as_ptr()];
        let ge0 = cstr("CD3D");
        let ge1 = cstr("MS4A1");
        let ge_ptrs = [ge0.as_ptr(), ge1.as_ptr()];
        let pct = [85.0, 5.0, 8.0, 92.0];
        let expr = [2.4, 0.2, 0.3, 3.1];
        assert_eq!(
            unsafe {
                plotato_add_scrna_dotplot(
                    fig2,
                    2,
                    sg_ptrs.as_ptr(),
                    2,
                    ge_ptrs.as_ptr(),
                    2,
                    pct.as_ptr(),
                    expr.as_ptr(),
                    ptr::null(),
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    f64::NAN,
                    1,
                    45.0,
                )
            },
            0
        );

        // 3, 4, 5: UpSet (all 3 panels)
        let us0 = cstr("Set A");
        let us1 = cstr("Set B");
        let us2 = cstr("Set C");
        let us_ptrs = [us0.as_ptr(), us1.as_ptr(), us2.as_ptr()];
        let masks = [1u64, 1, 2, 3, 3, 3, 5, 7, 7];
        assert_eq!(
            unsafe {
                plotato_add_upset(
                    fig2,
                    3,
                    4,
                    5,
                    us_ptrs.as_ptr(),
                    3,
                    masks.as_ptr(),
                    masks.len(),
                    ptr::null(),
                    1,
                    0,
                    1,
                )
            },
            0
        );

        // 6: Gene track (JSON)
        let gene_json = cstr(
            r#"{
              "name": "TP53",
              "strand": "+",
              "exons": [
                {"start": 100.0, "end": 220.0, "kind": "utr"},
                {"start": 220.0, "end": 420.0, "kind": "cds"},
                {"start": 650.0, "end": 880.0, "kind": "cds"}
              ],
              "coverage": {"positions": [100.0, 300.0, 500.0, 750.0], "depth": [4.0, 28.0, 2.0, 35.0]},
              "junctions": [{"start": 420.0, "end": 650.0, "count": 48}]
            }"#,
        );
        assert_eq!(
            unsafe { plotato_add_gene_track(fig2, 6, gene_json.as_ptr()) },
            0
        );

        // 7: Waterfall
        let wp0 = cstr("P1");
        let wp1 = cstr("P2");
        let wp2 = cstr("P3");
        let wp3 = cstr("P4");
        let wp_ptrs = [wp0.as_ptr(), wp1.as_ptr(), wp2.as_ptr(), wp3.as_ptr()];
        let wp_chg = [35.0, 5.0, -45.0, -100.0];
        assert_eq!(
            unsafe {
                plotato_add_waterfall(
                    fig2,
                    7,
                    wp_ptrs.as_ptr(),
                    wp_chg.as_ptr(),
                    ptr::null(),
                    4,
                    1,
                    20.0,
                    -30.0,
                    1,
                    1,
                )
            },
            0
        );

        // 8: Swimmer (JSON)
        let swim_json = cstr(
            r#"{
              "patients": [
                {"patient_id": "P01", "duration": 14.0, "cohort": "Arm A", "ongoing": true, "events": [{"time": 3.0, "kind": "PR"}, {"time": 8.0, "kind": "CR"}]},
                {"patient_id": "P02", "duration": 9.5, "cohort": "Arm B", "ongoing": false, "events": [{"time": 7.0, "kind": "PD"}]}
              ]
            }"#,
        );
        assert_eq!(
            unsafe { plotato_add_swimmer(fig2, 8, swim_json.as_ptr()) },
            0
        );

        // 9: OncoPrint (JSON)
        let onco_json = cstr(
            r#"{
              "gene_names": ["TP53", "KRAS"],
              "sample_names": ["S1", "S2", "S3"],
              "alterations": [
                [["missense"], ["truncating", "amp"], []],
                [[], ["missense"], ["del"]]
              ]
            }"#,
        );
        assert_eq!(
            unsafe { plotato_add_oncoprint(fig2, 9, onco_json.as_ptr()) },
            0
        );

        // 10: Ramachandran
        let phi = [-60.0, -120.0, 55.0, 90.0];
        let psi = [-45.0, 130.0, 45.0, -140.0];
        let rl0 = cstr("ALA12");
        let rl1 = cstr("GLY34");
        let rl2 = cstr("VAL56");
        let rl3 = cstr("PRO78");
        let rl_ptrs = [rl0.as_ptr(), rl1.as_ptr(), rl2.as_ptr(), rl3.as_ptr()];
        assert_eq!(
            unsafe {
                plotato_add_ramachandran(
                    fig2,
                    10,
                    phi.as_ptr(),
                    psi.as_ptr(),
                    rl_ptrs.as_ptr(),
                    4,
                    1,
                    1,
                    1,
                    1,
                )
            },
            0
        );

        // 11: Circos ideogram (JSON)
        let circos_json = cstr(
            r#"{
              "chromosomes": [
                {"name": "chr1", "length": 100.0},
                {"name": "chr2", "length": 80.0}
              ],
              "tracks": [
                {"kind": "scatter", "r_inner": 0.72, "r_outer": 0.85, "points": [{"chrom_idx": 0, "pos": 25.0, "value": 0.8}, {"chrom_idx": 1, "pos": 40.0, "value": 0.4}]}
              ],
              "ribbons": [
                {"src_chrom": "chr1", "src_start": 10.0, "src_end": 30.0, "dst_chrom": "chr2", "dst_start": 20.0, "dst_end": 45.0}
              ]
            }"#,
        );
        assert_eq!(
            unsafe { plotato_add_circos_ideogram(fig2, 11, circos_json.as_ptr()) },
            0
        );

        let svg2 = take_buffer_string(unsafe { plotato_render_svg(fig2) });
        assert!(svg2.contains("<svg"));
        assert!(svg2.contains("TP53"));
        assert!(svg2.contains("chr1"));

        // Figure 3: Cytometry gate + null-pointer safety checks
        let fig3 = plotato_figure_new(1, 1, 5.0, 4.0, 96.0);
        assert!(!fig3.is_null());
        let cx = [1.0, 2.0, 3.0, 4.0, 5.0, 8.0];
        let cy = [1.0, 2.5, 3.0, 3.5, 2.0, 8.0];
        let gx = [1.5, 5.5, 5.5, 1.5];
        let gy = [1.5, 1.5, 4.5, 4.5];
        let gname = cstr("CD4+ T");
        assert_eq!(
            unsafe {
                plotato_add_cytometry_gate(
                    fig3,
                    0,
                    cx.as_ptr(),
                    cy.as_ptr(),
                    cx.len(),
                    gx.as_ptr(),
                    gy.as_ptr(),
                    gx.len(),
                    gname.as_ptr(),
                    ptr::null(),
                    0,
                    0,
                    0,
                    1,
                    1,
                    ptr::null(),
                )
            },
            0
        );
        let svg3 = take_buffer_string(unsafe { plotato_render_svg(fig3) });
        assert!(svg3.contains("<svg"));
        assert!(svg3.contains("CD4+ T"));

        // Null-pointer & invalid JSON guards (must return -1 without panicking)
        assert_eq!(
            unsafe { plotato_add_energy_diagram(fig3, 0, ptr::null()) },
            -1
        );
        let bad_json = cstr("{bad json");
        assert_eq!(
            unsafe { plotato_add_swimmer(fig3, 0, bad_json.as_ptr()) },
            -1
        );
        assert_eq!(
            unsafe { plotato_add_gene_track(ptr::null_mut(), 0, gene_json.as_ptr()) },
            -1
        );
        assert_eq!(unsafe { plotato_add_oncoprint(fig3, 0, ptr::null()) }, -1);
        assert_eq!(
            unsafe { plotato_add_circos_ideogram(fig3, 0, bad_json.as_ptr()) },
            -1
        );
        assert_eq!(
            unsafe {
                plotato_add_stereonet_small_circle(
                    ptr::null_mut(),
                    0,
                    0.0,
                    0.0,
                    10.0,
                    ptr::null(),
                    ptr::null(),
                    1.0,
                )
            },
            -1
        );
        assert!(last_error_string().unwrap().contains("null"));

        unsafe {
            plotato_figure_free(fig1);
            plotato_figure_free(fig2);
            plotato_figure_free(fig3);
        }
    }

    #[test]
    fn journal_preset_and_adjusted_labels_c_abi() {
        let fig = plotato_figure_new(1, 1, 0.0, 0.0, 0.0);
        assert!(!fig.is_null());

        let jname = cstr("nature");
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 2.0, 1.8) },
            0
        );
        // Invalid journal, non-positive columns, overflow columns/aspect must return -1
        // without mutating the figure's size_in
        let saved_json = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
        let bad_j = cstr("nonexistent_journal");
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, bad_j.as_ptr(), 1.0, 0.0) },
            -1
        );
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 0.0, 0.0) },
            -1
        );
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), -1.0, 0.0) },
            -1
        );
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), f64::NAN, 0.0) },
            -1
        );
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 1e308, 0.0) },
            -1
        );
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 1.0, 1e308) },
            -1
        );
        assert_eq!(
            unsafe { plotato_apply_journal_preset(fig, jname.as_ptr(), 1.0, -1.0) },
            -1
        );
        let after_err_json = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
        assert_eq!(
            saved_json, after_err_json,
            "failed plotato_apply_journal_preset must leave FigureSpec unchanged"
        );

        let xs = [0.45, 0.48, 0.50, 0.52, 0.54, 0.56];
        let ys = [0.48, 0.50, 0.51, 0.52, 0.49, 0.53];
        assert_eq!(
            unsafe {
                plotato_add_scatter(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    xs.len(),
                    20.0,
                    ptr::null(),
                    ptr::null(),
                )
            },
            0
        );

        let lbls: Vec<CString> = (0..xs.len()).map(|i| cstr(&format!("G{i}"))).collect();
        let lbl_ptrs: Vec<*const c_char> = lbls.iter().map(|s| s.as_ptr()).collect();
        assert_eq!(
            unsafe {
                plotato_add_adjusted_labels(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    lbl_ptrs.as_ptr(),
                    xs.len(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    2.5,
                    4.0,
                    150,
                    1,
                    ptr::null(),
                    0.7,
                    6.0,
                    7.0,
                    ptr::null(),
                    0,
                    1,
                )
            },
            0
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("G0"));
        assert!(svg.contains("G5"));

        unsafe {
            plotato_figure_free(fig);
        }
    }

    #[test]
    fn patchwork_compose_c_abi_h_v_grid_and_errors() {
        let f1 = plotato_figure_new(1, 1, 0.0, 0.0, 120.0);
        let f2 = plotato_figure_new(1, 1, 0.0, 0.0, 120.0);
        let f3 = plotato_figure_new(1, 1, 0.0, 0.0, 120.0);
        assert!(!f1.is_null() && !f2.is_null() && !f3.is_null());

        let x = [0.0, 1.0, 2.0];
        let y1 = [1.0, 2.0, 1.5];
        let y2 = [2.0, 1.0, 2.5];
        let lbl_model = cstr("Model");
        let lbl_ctrl = cstr("Control");
        let loc_ur = cstr("upper right");
        assert_eq!(
            unsafe {
                plotato_add_line(
                    f1,
                    0,
                    x.as_ptr(),
                    y1.as_ptr(),
                    x.len(),
                    lbl_model.as_ptr(),
                    cstr("#1f77b4").as_ptr(),
                    1.5,
                )
            },
            0
        );
        assert_eq!(unsafe { plotato_add_legend(f1, 0, loc_ur.as_ptr()) }, 0);
        assert_eq!(
            unsafe {
                plotato_add_line(
                    f2,
                    0,
                    x.as_ptr(),
                    y2.as_ptr(),
                    x.len(),
                    lbl_model.as_ptr(),
                    cstr("#1f77b4").as_ptr(),
                    1.5,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_line(
                    f2,
                    0,
                    x.as_ptr(),
                    y1.as_ptr(),
                    x.len(),
                    lbl_ctrl.as_ptr(),
                    cstr("#d62728").as_ptr(),
                    1.5,
                )
            },
            0
        );
        assert_eq!(unsafe { plotato_add_legend(f2, 0, loc_ur.as_ptr()) }, 0);
        assert_eq!(
            unsafe {
                plotato_add_bar(
                    f3,
                    0,
                    x.as_ptr(),
                    y1.as_ptr(),
                    x.len(),
                    0.6,
                    ptr::null(),
                    ptr::null(),
                )
            },
            0
        );

        let f1_before = take_buffer_string(unsafe { plotato_figure_to_json(f1) });

        // compose_h with spacer NULL and ratios
        let row_ptrs = [
            f1 as *const PlotatoFigure,
            ptr::null(),
            f2 as *const PlotatoFigure,
        ];
        let wr = [2.0, 0.5, 1.0];
        let h_fig = unsafe { plotato_compose_h(row_ptrs.as_ptr(), 3, wr.as_ptr()) };
        assert!(!h_fig.is_null());
        // Verify plotato_figure_axes_at_cell resolves real axes and rejects empty spacer
        assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 0, 0) }, 0);
        assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 0, 1) }, -1);
        assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 0, 2) }, 1);
        assert_eq!(unsafe { plotato_figure_axes_at_cell(h_fig, 1, 0) }, -1);

        // compose_v stacking h_fig over f3
        let col_ptrs = [h_fig as *const PlotatoFigure, f3 as *const PlotatoFigure];
        let v_fig = unsafe { plotato_compose_v(col_ptrs.as_ptr(), 2, ptr::null()) };
        assert!(!v_fig.is_null());

        // Non-destructive check
        let f1_after = take_buffer_string(unsafe { plotato_figure_to_json(f1) });
        assert_eq!(f1_before, f1_after);

        // compose_grid with abc, suptitle, collect_legends
        let grid_ptrs = [
            f1 as *const PlotatoFigure,
            f2 as *const PlotatoFigure,
            f3 as *const PlotatoFigure,
            ptr::null(),
        ];
        let g_wr = [1.0, 1.5];
        let g_hr = [1.0, 1.0];
        let abc = cstr("(a)");
        let suptitle = cstr("C99 Composed Plate");
        let side = cstr("bottom");
        let g_fig = unsafe {
            plotato_compose_grid(
                grid_ptrs.as_ptr(),
                2,
                2,
                g_wr.as_ptr(),
                g_hr.as_ptr(),
                abc.as_ptr(),
                suptitle.as_ptr(),
                side.as_ptr(),
            )
        };
        assert!(!g_fig.is_null());
        let svg = take_buffer_string(unsafe { plotato_render_svg(g_fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("C99 Composed Plate"));
        assert!(svg.contains("(a)"));

        // Error cases return NULL and populate plotato_last_error
        assert!(unsafe { plotato_compose_h(ptr::null(), 2, ptr::null()) }.is_null());
        assert!(last_error_string().unwrap().contains("null"));
        assert!(unsafe { plotato_compose_h(row_ptrs.as_ptr(), 0, ptr::null()) }.is_null());
        let bad_wr = [1.0, -2.0, 1.0];
        assert!(unsafe { plotato_compose_h(row_ptrs.as_ptr(), 3, bad_wr.as_ptr()) }.is_null());
        let all_null = [ptr::null::<PlotatoFigure>(), ptr::null::<PlotatoFigure>()];
        assert!(unsafe { plotato_compose_v(all_null.as_ptr(), 2, ptr::null()) }.is_null());
        assert!(
            unsafe {
                plotato_compose_grid(
                    grid_ptrs.as_ptr(),
                    2,
                    2,
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    ptr::null(),
                    cstr("invalid_side").as_ptr(),
                )
            }
            .is_null()
        );

        unsafe {
            plotato_figure_free(g_fig);
            plotato_figure_free(v_fig);
            plotato_figure_free(h_fig);
            plotato_figure_free(f1);
            plotato_figure_free(f2);
            plotato_figure_free(f3);
        }
    }

    #[test]
    fn ffi_cvd_simulation_and_publication_linter_roundtrip_and_safety() {
        let fig = plotato_figure_new(1, 1, 5.0, 3.5, 120.0);
        assert!(!fig.is_null());
        let x = [0.0, 1.0, 2.0, 3.0];
        let y1 = [0.0, 1.0, 0.5, 2.0];
        let y2 = [0.5, 1.5, 1.0, 2.5];
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    0,
                    x.as_ptr(),
                    y1.as_ptr(),
                    x.len(),
                    cstr("Red").as_ptr(),
                    cstr("#dc1e1e").as_ptr(),
                    1.5,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    0,
                    x.as_ptr(),
                    y2.as_ptr(),
                    x.len(),
                    cstr("Green").as_ptr(),
                    cstr("#1ea028").as_ptr(),
                    1.5,
                )
            },
            0
        );

        // 1. plotato_figure_check_json flags cvd_palette_conflict
        let report_ptr = unsafe { plotato_figure_check_json(fig, ptr::null(), true, 0.0) };
        assert!(!report_ptr.is_null());
        let report_str = unsafe { CStr::from_ptr(report_ptr) }
            .to_str()
            .unwrap()
            .to_string();
        unsafe { plotato_string_free(report_ptr) };
        assert!(
            report_str.contains("cvd_palette_conflict"),
            "report={report_str}"
        );

        // Invalid journal returns NULL
        assert!(
            unsafe { plotato_figure_check_json(fig, cstr("unknown_journal").as_ptr(), true, 0.0) }
                .is_null()
        );
        // Null fig returns NULL
        assert!(
            unsafe { plotato_figure_check_json(ptr::null(), ptr::null(), true, 0.0) }.is_null()
        );
        // Negative min_font_pt returns NULL
        assert!(unsafe { plotato_figure_check_json(fig, ptr::null(), true, -2.0) }.is_null());
        // Null free is safe no-op
        unsafe { plotato_string_free(ptr::null_mut()) };

        // 2. plotato_figure_to_cvd_png produces valid PNG bytes
        let mut out_len: usize = 0;
        let png_ptr = unsafe { plotato_figure_to_cvd_png(fig, 1, 1.0, 96.0, &mut out_len) };
        assert!(!png_ptr.is_null());
        assert!(out_len > 200);
        let png_slice = unsafe { slice::from_raw_parts(png_ptr, out_len) };
        assert_eq!(&png_slice[..8], b"\x89PNG\r\n\x1a\n");
        unsafe { plotato_bytes_free(png_ptr, out_len) };

        // Error guards on plotato_figure_to_cvd_png
        assert!(
            unsafe { plotato_figure_to_cvd_png(ptr::null(), 1, 1.0, 96.0, &mut out_len) }.is_null()
        );
        assert_eq!(out_len, 0);
        assert!(unsafe { plotato_figure_to_cvd_png(fig, 99, 1.0, 96.0, &mut out_len) }.is_null());
        assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, 1.5, 96.0, &mut out_len) }.is_null());
        assert!(
            unsafe { plotato_figure_to_cvd_png(fig, 1, f64::NAN, 96.0, &mut out_len) }.is_null()
        );
        assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, 1.0, -5.0, &mut out_len) }.is_null());
        assert!(unsafe { plotato_figure_to_cvd_png(fig, 1, 1.0, 96.0, ptr::null_mut()) }.is_null());
        unsafe { plotato_bytes_free(ptr::null_mut(), 0) };

        // 3. plotato_simulate_cvd_rgb
        let (mut r, mut g, mut b) = (0u8, 0u8, 0u8);
        assert_eq!(
            unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, 0.0, &mut r, &mut g, &mut b) },
            0
        );
        assert_eq!((r, g, b), (220, 30, 30));
        assert_eq!(
            unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, 1.0, &mut r, &mut g, &mut b) },
            0
        );
        assert_ne!((r, g, b), (220, 30, 30));
        // Exact Machado (2009) 50% severity samples for pure red (255, 0, 0)
        for (code, expected) in [(0, (180, 86, 0)), (1, (195, 118, 0)), (2, (255, 0, 19))] {
            assert_eq!(
                unsafe { plotato_simulate_cvd_rgb(255, 0, 0, code, 0.5, &mut r, &mut g, &mut b) },
                0
            );
            assert_eq!((r, g, b), expected);
        }
        assert_eq!(
            unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 9, 1.0, &mut r, &mut g, &mut b) },
            -1
        );
        assert_eq!(
            unsafe { plotato_simulate_cvd_rgb(220, 30, 30, 1, -0.1, &mut r, &mut g, &mut b) },
            -1
        );
        assert_eq!(
            unsafe {
                plotato_simulate_cvd_rgb(220, 30, 30, 1, 1.0, ptr::null_mut(), &mut g, &mut b)
            },
            -1
        );

        unsafe { plotato_figure_free(fig) };
    }

    #[test]
    fn datashade_points_and_lines_ffi_roundtrip() {
        let fig = plotato_figure_new(1, 2, 7.0, 3.5, 100.0);
        assert!(!fig.is_null());

        let xs: Vec<f64> = (0..500).map(|i| (i as f64) * 0.02).collect();
        let ys: Vec<f64> = xs.iter().map(|&v| v.sin()).collect();
        let vals: Vec<f64> = xs.iter().map(|&v| v.cos()).collect();
        let agg_count = cstr("count");
        let agg_mean = cstr("mean");
        let how_eq = cstr("eq_hist");
        let cmap_fire = cstr("fire");

        assert_eq!(
            unsafe {
                plotato_add_datashade_points(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    ptr::null(),
                    xs.len(),
                    120,
                    80,
                    agg_count.as_ptr(),
                    how_eq.as_ptr(),
                    cmap_fire.as_ptr(),
                    1,
                    false,
                    1.0,
                )
            },
            0
        );
        assert_eq!(
            unsafe {
                plotato_add_datashade_lines(
                    fig,
                    1,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    vals.as_ptr(),
                    xs.len(),
                    120,
                    80,
                    agg_mean.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    true,
                    0.9,
                )
            },
            0
        );

        // Missing values for `mean` returns error cleanly.
        assert_eq!(
            unsafe {
                plotato_add_datashade_points(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    ptr::null(),
                    xs.len(),
                    64,
                    64,
                    agg_mean.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    0,
                    false,
                    1.0,
                )
            },
            -1
        );

        let svg = take_buffer_string(unsafe { plotato_render_svg(fig) });
        assert!(svg.contains("<svg"));
        assert!(svg.contains("data:image/png;base64,"));

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        unsafe {
            plotato_figure_free(fig);
        }
    }

    #[test]
    fn datashade_categorical_ffi_roundtrip_and_validation() {
        let fig = plotato_figure_new(1, 1, 4.0, 4.0, 100.0);
        assert!(!fig.is_null());

        let xs = [0.0, 1.0, 0.2, 0.8];
        let ys = [1.0, 0.0, 0.8, 0.2];
        let cats = [0u32, 1u32, 0u32, 1u32];
        let c0 = cstr("#ff0000");
        let c1 = cstr("#0000ff");
        let pal = [c0.as_ptr(), c1.as_ptr()];
        let how_lin = cstr("linear");

        assert_eq!(
            unsafe {
                plotato_add_datashade_categorical(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    cats.as_ptr(),
                    xs.len(),
                    pal.as_ptr(),
                    pal.len(),
                    32,
                    32,
                    how_lin.as_ptr(),
                    1,
                    false,
                    1.0,
                )
            },
            0
        );

        // Out-of-range category ID fails cleanly without panicking.
        let bad_cats = [0u32, 5u32, 0u32, 1u32];
        assert_eq!(
            unsafe {
                plotato_add_datashade_categorical(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    bad_cats.as_ptr(),
                    xs.len(),
                    pal.as_ptr(),
                    pal.len(),
                    32,
                    32,
                    ptr::null(),
                    0,
                    false,
                    1.0,
                )
            },
            -1
        );

        // Null categories with n > 0 fails cleanly.
        assert_eq!(
            unsafe {
                plotato_add_datashade_categorical(
                    fig,
                    0,
                    xs.as_ptr(),
                    ys.as_ptr(),
                    ptr::null(),
                    xs.len(),
                    pal.as_ptr(),
                    pal.len(),
                    32,
                    32,
                    ptr::null(),
                    0,
                    false,
                    1.0,
                )
            },
            -1
        );

        let png = take_buffer_bytes(unsafe { plotato_render_png_cpu(fig, 96.0) });
        assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

        unsafe {
            plotato_figure_free(fig);
        }
    }

    #[test]
    fn ffi_apply_patch_atomic_success_rollback_and_null_safety() {
        let fig = plotato_figure_new(1, 1, 5.0, 3.5, 120.0);
        assert!(!fig.is_null());
        let x = [0.0, 1.0, 2.0];
        let y = [1.0, 2.0, 1.5];
        assert_eq!(
            unsafe {
                plotato_add_line(
                    fig,
                    0,
                    x.as_ptr(),
                    y.as_ptr(),
                    x.len(),
                    cstr("Wave").as_ptr(),
                    ptr::null(),
                    1.5,
                )
            },
            0
        );

        let ok_patch = cstr(
            r#"[
                {"op": "test", "path": "/schema_version", "value": 1},
                {"op": "replace", "path": "/suptitle", "value": "Patched C99"},
                {"op": "replace", "path": "/axes/0/config/title", "value": "Axis Patched"},
                {"op": "add", "path": "/axes/0/series/0/Line/x/-", "value": 3.0},
                {"op": "add", "path": "/axes/0/series/0/Line/y/-", "value": 2.5}
            ]"#,
        );
        assert_eq!(
            unsafe { plotato_figure_apply_patch(fig, ok_patch.as_ptr()) },
            0
        );
        let after_ok = take_buffer_string(unsafe { plotato_figure_to_json(fig) });
        assert!(after_ok.contains("Patched C99"));
        assert!(after_ok.contains("Axis Patched"));

        // Invalid patch (mid-patch test failure) must leave figure 100% untouched
        let bad_test = cstr(
            r#"[
                {"op": "replace", "path": "/suptitle", "value": "Should Not Commit"},
                {"op": "test", "path": "/axes/0/config/title", "value": "Nope"}
            ]"#,
        );
        assert_eq!(
            unsafe { plotato_figure_apply_patch(fig, bad_test.as_ptr()) },
            -1
        );
        assert!(last_error_string().unwrap().contains("test"));
        assert_eq!(
            take_buffer_string(unsafe { plotato_figure_to_json(fig) }),
            after_ok
        );

        // Invalid schema_version must roll back atomically
        let bad_schema = cstr(
            r#"[
                {"op": "replace", "path": "/suptitle", "value": "Should Not Commit"},
                {"op": "replace", "path": "/schema_version", "value": 99}
            ]"#,
        );
        assert_eq!(
            unsafe { plotato_figure_apply_patch(fig, bad_schema.as_ptr()) },
            -1
        );
        assert_eq!(
            take_buffer_string(unsafe { plotato_figure_to_json(fig) }),
            after_ok
        );

        // Null pointer and invalid UTF-8 guards
        assert_eq!(
            unsafe { plotato_figure_apply_patch(ptr::null_mut(), ok_patch.as_ptr()) },
            -1
        );
        assert_eq!(unsafe { plotato_figure_apply_patch(fig, ptr::null()) }, -1);
        let bad_utf8: [u8; 3] = [0xff, 0xfe, 0x00];
        assert_eq!(
            unsafe { plotato_figure_apply_patch(fig, bad_utf8.as_ptr().cast()) },
            -1
        );

        unsafe { plotato_figure_free(fig) };
    }
}
