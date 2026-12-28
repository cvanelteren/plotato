//! C ABI and foreign-language FFI layer for Plotato (`libplotato_ffi`).
//!
//! All exported symbols are null-checked and panic-safe (`std::panic::catch_unwind`).
//! Errors are stored in a thread-local buffer retrievable via [`plotato_last_error`].

// C99 ABI extern "C" functions use flat parameter lists that cannot be grouped into structs.
#![allow(clippy::too_many_arguments)]

#[cfg(test)]
mod bounds_tests;
mod ffi_advanced_geo;
mod ffi_bio;
mod ffi_display_list;
mod ffi_export_compose_cvd;
mod ffi_format_guides;
mod ffi_grammar;
mod ffi_interactive;
mod ffi_layers;
mod ffi_sci_chem;
mod ffi_series;
mod ffi_streaming;
mod helpers;
mod json_parse;
#[cfg(test)]
mod tests;

pub use ffi_advanced_geo::*;
pub use ffi_bio::*;
pub use ffi_display_list::*;
pub use ffi_export_compose_cvd::*;
pub use ffi_format_guides::*;
pub use ffi_grammar::*;
pub use ffi_interactive::*;
pub use ffi_layers::*;
pub use ffi_sci_chem::*;
pub use ffi_series::*;
pub use ffi_streaming::*;
pub(crate) use helpers::*;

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
        AxesLayout, CheckOptions, LayoutResult, Rect, check_figure_with, solve_layout,
        solve_layout_with_text_mode,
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
    pub(crate) use std::sync::{Arc, RwLock};
}

use prelude::*;

thread_local! {
    pub(crate) static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

pub(crate) fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

pub(crate) fn set_last_error(msg: impl AsRef<str>) {
    let sanitized = msg.as_ref().replace('\0', " ");
    let cstr = CString::new(sanitized).unwrap_or_else(|_| c"plotato error".to_owned());
    LAST_ERROR.with(|slot| *slot.borrow_mut() = Some(cstr));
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

#[derive(Default)]
struct FfiLayoutSlots {
    native: Option<Arc<LayoutResult>>,
    raw_typst: Option<Arc<LayoutResult>>,
}

/// Opaque handle representing a Plotato figure owned by the caller until freed with
/// [`plotato_figure_free`].
pub struct PlotatoFigure {
    pub(crate) spec: FigureSpec,
    pub(crate) streams: StreamRegistry,
    layout_cache: RwLock<FfiLayoutSlots>,
}

impl PlotatoFigure {
    /// Construct a new FFI figure handle from a [`FigureSpec`].
    pub(crate) fn from_spec(spec: FigureSpec) -> Self {
        Self {
            spec,
            streams: StreamRegistry::new(),
            layout_cache: RwLock::new(FfiLayoutSlots::default()),
        }
    }

    #[inline]
    pub(crate) fn invalidate_layout_cache(&mut self) {
        if let Ok(slots) = self.layout_cache.get_mut() {
            slots.native = None;
            slots.raw_typst = None;
        } else if let Ok(mut slots) = self.layout_cache.write() {
            slots.native = None;
            slots.raw_typst = None;
        }
    }

    pub(crate) fn layout_cached(
        &self,
        use_native_fallback: bool,
    ) -> Result<Arc<LayoutResult>, String> {
        let is_raw_typst =
            !use_native_fallback && self.spec.text_mode == plotato_core::TextMode::Typst;
        if let Ok(guard) = self.layout_cache.read() {
            let hit = if is_raw_typst {
                guard.raw_typst.as_ref()
            } else {
                guard.native.as_ref()
            };
            if let Some(layout) = hit {
                return Ok(Arc::clone(layout));
            }
        }
        let eff_mode = if use_native_fallback {
            match self.spec.text_mode {
                plotato_core::TextMode::Typst => plotato_core::TextMode::Plain,
                other => other,
            }
        } else {
            self.spec.text_mode
        };
        let solved =
            Arc::new(solve_layout_with_text_mode(&self.spec, eff_mode).map_err(|e| e.to_string())?);
        if let Ok(mut guard) = self.layout_cache.write() {
            if is_raw_typst {
                guard.raw_typst = Some(Arc::clone(&solved));
            } else {
                guard.native = Some(Arc::clone(&solved));
            }
        }
        Ok(solved)
    }

    /// Borrow the underlying [`FigureSpec`].
    pub fn spec(&self) -> &FigureSpec {
        &self.spec
    }

    /// Mutably borrow the underlying [`FigureSpec`], invalidating the cached layout.
    pub fn spec_mut(&mut self) -> &mut FigureSpec {
        self.invalidate_layout_cache();
        &mut self.spec
    }

    #[cfg(test)]
    pub(crate) fn has_cached_layout(&self) -> bool {
        self.layout_cache
            .read()
            .is_ok_and(|g| g.native.is_some() || g.raw_typst.is_some())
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
    let f = unsafe { fig.as_mut() }.ok_or_else(|| "fig pointer is null".to_string())?;
    f.invalidate_layout_cache();
    Ok(f)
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
