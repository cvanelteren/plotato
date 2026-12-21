//! Modular PyO3 bindings for scientific projections, chemistry, and biosciences primitives.

use crate::figure::FigureHandle;
use crate::numpy_extract::{
    extract_1d_f64, extract_1d_or_2d_flat_f64, extract_2d_f64, extract_mesh_vertices,
    extract_points_2d,
};
use crate::parse::{
    parse_color_norm, parse_color_spec, parse_font_weight, parse_linestyle, parse_marker,
};
use plotato_core::bio::{
    AlterationKind, ChromosomeSpec, CircosConfig, CircosTrackKind, CircosTrackPoint,
    CircosTrackSpec, CladeHighlight, CoverageTrack, Cytoband, CytometryGateConfig,
    CytometryPlotMode, DendrogramLayout, DendrogramOrientation, DistanceMetric, DoseCurveInput,
    DoseResponseConfig, Exon, ExonKind, GeneModel, GeneTrackConfig, HillFit, KmConfig, KmCurve,
    KmGroupInput, LinkageMethod, LogicleParams, ManhattanConfig, MiamiConfig, OncoPrintConfig,
    PValueFormat, PhyloConfig, PhyloLayoutKind, RamachandranClass, RamachandranConfig,
    RamachandranResidue, RecistResponse, ScRnaDotPlotConfig, SeqAlphabet, SeqLogoConfig,
    SpliceJunction, StatBracket, StatBracketConfig, Strand, SwimmerConfig, SwimmerEvent,
    SwimmerEventKind, SwimmerPatient, SyntenyRibbon, UpSetConfig, UpSetData, UpSetSortBy,
    WaterfallConfig, WaterfallEntry, apply_circos_ideogram, apply_cytometry_gate, apply_dendrogram,
    apply_dose_response, apply_gene_track, apply_kaplan_meier, apply_manhattan, apply_miami,
    apply_oncoprint, apply_phylo_tree, apply_ramachandran, apply_risk_table, apply_scrna_dotplot,
    apply_seqlogo, apply_stat_brackets, apply_swimmer, apply_upset_bars, apply_upset_matrix,
    apply_upset_set_sizes, apply_waterfall, compute_upset_from_sets, compute_upset_intersections,
    fit_4pl_hill, hierarchical_cluster, kaplan_meier_estimate, log_rank_test,
    mann_whitney_u_pvalue as core_mann_whitney_u_pvalue, parse_newick,
    welch_ttest_pvalue as core_welch_ttest_pvalue,
};
use plotato_core::chem::{
    ArrheniusConfig, ArrheniusMode, Atom2D, BodeConfig, Bond2D, BondOrder, ConnectorStyle,
    CvConvention, CvPeak, CyclicVoltammetryConfig, EnergyBracket, EnergyDiagramConfig,
    EnergyPathway, EnergyState, IrBandRegion, IrMode, IrSpectrumConfig, LeverRuleResult,
    Molecule2D, Molecule2DConfig, MoleculePlacement, MsMirrorConfig, MsNeutralLoss,
    NmrIntegralRegion, NmrMultipletTree, NmrSpectrumConfig, NyquistConfig, TieLineConfig,
    apply_arrhenius, apply_bode_magnitude, apply_bode_phase, apply_cyclic_voltammetry,
    apply_energy_diagram, apply_ir_spectrum, apply_molecule2d, apply_ms_mirror, apply_nmr_spectrum,
    apply_nyquist, apply_ternary_tie_line, apply_tie_line,
};
use plotato_core::sci_proj::{
    AxisSegment, HorocycleSpec, HyperbolicTiling, IpfTriangleConfig, PoincareConfig,
    PoincareGeodesicConfig, PoincareNodesConfig, QuaternaryConfig, QuaternaryLineConfig,
    QuaternaryScatterConfig, SkewTConfig, SkewTSoundingConfig, SmithConfig, SmithFreqMarker,
    SmithImpedanceConfig, StereonetConfig, StereonetKind, StereonetPlanesConfig,
    StereonetPolesConfig, apply_ipf_triangle, apply_poincare_geodesics, apply_poincare_grid,
    apply_poincare_nodes, apply_quaternary_frame, apply_quaternary_line, apply_quaternary_scatter,
    apply_skewt_grid, apply_skewt_sounding, apply_smith_grid, apply_smith_impedance,
    apply_stereonet_grid, apply_stereonet_plane_poles, apply_stereonet_planes,
    apply_stereonet_poles, apply_stereonet_small_circle, compute_segment_ratios,
    configure_broken_x_axes, configure_broken_y_axes, split_xy_into_segments,
};
use plotato_core::{
    CoreError, LabelPlacementConfig, LabelPlacementInput, apply_adjust_text,
    apply_adjust_text_with_bounds,
};
use plotato_layout::{AxesLayout, Rect, solve_layout};
use plotato_style::{Color, ColorCycle, JournalPreset, Theme};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PySequence, PyTuple};
use std::collections::{BTreeMap, HashMap, HashSet};

// ============================================================================
// Declarative macros for PyDict building, dict/seq extraction, and config fns
// ============================================================================

/// Build a `Bound<'py, PyDict>` from `key => value` pairs.
macro_rules! py_dict {
    ($py:expr, { $($k:expr => $v:expr),* $(,)? }) => {{
        let d = PyDict::new($py);
        $(d.set_item($k, $v)?;)*
        d
    }};
}

/// Build a `PyResult<Py<PyAny>>` holding a `PyDict`.
macro_rules! py_dict_obj {
    ($py:expr, { $($k:expr => $v:expr),* $(,)? }) => {
        Ok(py_dict!($py, { $($k => $v),* }).into_any().unbind())
    };
}

/// Build a `Bound<'py, PyList>` of `PyDict`s from an iterator.
macro_rules! py_dict_list {
    ($py:expr, $iter:expr, |$item:ident| { $($k:expr => $v:expr),* $(,)? }) => {{
        let list = PyList::empty($py);
        for $item in $iter {
            list.append(py_dict!($py, { $($k => $v),* }))?;
        }
        list
    }};
}

/// Extract an optional value from a `PyDict` (supporting key aliases).
macro_rules! dict_opt {
    ($dict:expr, [$($key:expr),+ $(,)?]) => {
        match dict_get_any($dict, &[$($key),+])? {
            Some(v) => Some(v.extract()?),
            None => None,
        }
    };
    ($dict:expr, [$($key:expr),+ $(,)?] => $ty:ty) => {
        match dict_get_any($dict, &[$($key),+])? {
            Some(v) => Some(v.extract::<$ty>()?),
            None => None,
        }
    };
    ($dict:expr, $key:expr) => { dict_opt!($dict, [$key]) };
    ($dict:expr, $key:expr => $ty:ty) => { dict_opt!($dict, [$key] => $ty) };
}

/// Extract a required value from a `PyDict` (raising `PyValueError` if missing/None).
macro_rules! dict_req {
    ($dict:expr, [$($key:expr),+ $(,)?], $msg:expr) => {
        dict_get_any($dict, &[$($key),+])?.ok_or_else(|| val_err($msg))?.extract()?
    };
    ($dict:expr, [$($key:expr),+ $(,)?] => $ty:ty, $msg:expr) => {
        dict_get_any($dict, &[$($key),+])?.ok_or_else(|| val_err($msg))?.extract::<$ty>()?
    };
    ($dict:expr, $key:expr, $msg:expr) => { dict_req!($dict, [$key], $msg) };
    ($dict:expr, $key:expr => $ty:ty, $msg:expr) => { dict_req!($dict, [$key] => $ty, $msg) };
}

/// Overwrite non-optional struct fields from a `PyDict` whenever present and non-`None`.
macro_rules! dict_assign {
    ($dict:expr, $target:expr, { $($field:ident : $key:tt),* $(,)? }) => {
        $(if let Some(v) = dict_opt!($dict, $key) { $target.$field = v; })*
    };
}

/// Extract an optional element at `idx` from a `PySequence`.
macro_rules! seq_opt {
    ($seq:expr, $idx:expr => $ty:ty) => {
        if $idx < $seq.len()? {
            let obj = $seq.get_item($idx)?;
            if obj.is_none() {
                None
            } else {
                Some(obj.extract::<$ty>()?)
            }
        } else {
            None
        }
    };
}

/// Define a case-insensitive string-to-enum parser returning `PyResult<$ret>`.
macro_rules! str_enum_parser {
    ($fn_name:ident -> $ret:ty, $err_fmt:literal, { $($($pat:literal)|+ => $val:expr),+ $(,)? }) => {
        fn $fn_name(s: &str) -> PyResult<$ret> {
            match s.trim().to_ascii_lowercase().as_str() {
                $($($pat)|+ => Ok($val),)+
                _ => Err(val_err(format!($err_fmt, s))),
            }
        }
    };
}

/// Match a Python item as either a `PyDict` or one of several typed tuple variants.
macro_rules! parse_item_variants {
    (
        $item:expr, $err:expr,
        dict($d:ident) => $dict_expr:expr
        $(, ($pat:pat, $ty:ty) => $tup_expr:expr)* $(,)?
    ) => {
        if let Ok($d) = $item.cast::<PyDict>() {
            $dict_expr
        } $(else if let Ok($pat) = $item.extract::<$ty>() {
            $tup_expr
        })* else {
            Err(val_err($err))
        }
    };
}

/// Register a list of `#[pyfunction]`s on a `PyModule`.
macro_rules! register_pyfns {
    ($m:expr, $($f:ident),* $(,)?) => {{
        $($m.add_function(wrap_pyfunction!($f, $m)?)?;)*
        Ok(())
    }};
}

/// Generate a `FigureHandle::sci_add_*` method from a unified config field table,
/// avoiding duplicating 15–30 parameters between the function signature and `*Config` literal.
macro_rules! sci_cfg_fn {
    (
        fn $name:ident(&mut $self:ident, $py:ident : Python<'_>, $axes_id:ident : usize $(, $pre_p:ident : $pre_ty:ty)* $(,)?)
        $(suffix ($($suf_p:ident : $suf_ty:ty),+ $(,)?))?
        -> $ret:ty;
        $(pre { $($pre_stmt:tt)* })?
        cfg $cfg_ty:ident ($cycle:ident $(, $defaults:ident)?) [ $($spec:tt)* ]
        $(..$rest:expr;)?
        |$($bind:ident),+| $body:block
    ) => {
        sci_cfg_fn!(@munch
            ($name, $self, $axes_id, $ret, $cfg_ty, $cycle, ($($defaults)?), ($($($pre_stmt)*)?), ($($rest)?), ($($bind),+), $body)
            ($py : Python<'_>, $axes_id : usize, $($pre_p : $pre_ty,)*)
            ($($($suf_p : $suf_ty,)+)?)
            ()
            $($spec)*
        );
    };
    (
        fn $name:ident(&mut $self:ident, $axes_id:ident : usize $(, $pre_p:ident : $pre_ty:ty)* $(,)?)
        $(suffix ($($suf_p:ident : $suf_ty:ty),+ $(,)?))?
        -> $ret:ty;
        $(pre { $($pre_stmt:tt)* })?
        cfg $cfg_ty:ident ($cycle:ident $(, $defaults:ident)?) [ $($spec:tt)* ]
        $(..$rest:expr;)?
        |$($bind:ident),+| $body:block
    ) => {
        sci_cfg_fn!(@munch
            ($name, $self, $axes_id, $ret, $cfg_ty, $cycle, ($($defaults)?), ($($($pre_stmt)*)?), ($($rest)?), ($($bind),+), $body)
            ($axes_id : usize, $($pre_p : $pre_ty,)*)
            ($($($suf_p : $suf_ty,)+)?)
            ()
            $($spec)*
        );
    };

    // Grouped shorthands for consecutive same-tag or same-type fields
    (@munch $m:tt $p:tt $s:tt $fl:tt @color($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@color $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @1d_def($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@1d_def $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @str($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@str $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @def($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@def $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt @or_def($($f:ident),+ $(,)?) $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $(@or_def $f,)+ $($($t)*)?);
    };
    (@munch $m:tt $p:tt $s:tt $fl:tt ($($f:ident),+ $(,)?) : $ty:ty $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m $p $s $fl $($f : $ty,)+ $($($t)*)?);
    };

    // Single field spec arms
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @color $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_cy $m ($($p)* $f : Option<&str>,) $s ($($fl)*) $f opt_color $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @colors $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_cy $m ($($p)* $f : Option<Vec<String>>,) $s ($($fl)*) $f opt_color_vec $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @colors_empty $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_cy_empty $m ($($p)* $f : Option<Vec<String>>,) $s ($($fl)*) $f $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @line $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : parse_linestyle($f)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @marker $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : parse_marker($f)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @str $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : $f.to_string(),) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @1d_opt $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : Option<&Bound<'_, PyAny>>,) $s ($($fl)* $f : opt_1d_f64($f)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @1d_empty $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : Option<&Bound<'_, PyAny>>,) $s ($($fl)* $f : opt_1d_f64($f)?.unwrap_or_default(),) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @1d_def $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_def $m ($($p)* $f : Option<&Bound<'_, PyAny>>,) $s ($($fl)*) $f opt_1d_f64_or $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @def $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_def_method $m ($($p)* $f : Option<String>,) $s ($($fl)*) $f unwrap_or $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @or_def $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@push_def_method $m ($($p)* $f : Option<String>,) $s ($($fl)*) $f or $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) @enum($e:path) $f:ident $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : &str,) $s ($($fl)* $f : <$e>::from_name($f).map_err(core_err)?,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) $f:ident : $ty:ty => $e:expr $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : $ty,) $s ($($fl)* $f : $e,) $($($t)*)?);
    };
    (@munch $m:tt ($($p:tt)*) $s:tt ($($fl:tt)*) $f:ident : $ty:ty $(, $($t:tt)*)?) => {
        sci_cfg_fn!(@munch $m ($($p)* $f : $ty,) $s ($($fl)* $f,) $($($t)*)?);
    };

    // Helpers reading `cycle` / `defaults` from $m
    (@push_cy ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, $d:tt, $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $fn:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, $d, $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : $fn($f, &$cy)?,) $($t)*);
    };
    (@push_cy_empty ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, $d:tt, $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, $d, $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : opt_color_vec($f, &$cy)?.unwrap_or_default(),) $($t)*);
    };
    (@push_def ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, ($def:ident), $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $fn:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, ($def), $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : $fn($f, $def.$f)?,) $($t)*);
    };
    (@push_def_method ($n:ident, $sl:ident, $ax:ident, $r:ty, $ct:ident, $cy:ident, ($def:ident), $pr:tt, $rs:tt, $b:tt, $bd:block)
        $p:tt $s:tt ($($fl:tt)*) $f:ident $meth:ident $($t:tt)*) => {
        sci_cfg_fn!(@munch ($n, $sl, $ax, $r, $ct, $cy, ($def), $pr, $rs, $b, $bd)
            $p $s ($($fl)* $f : $f.$meth($def.$f),) $($t)*);
    };

    // Base cases: |ax, cfg, theme| (auto-borrows ax) and |cfg, theme| (multi-axes)
    (@munch ($name:ident, $self:ident, $axes_id:ident, $ret:ty, $cfg_ty:ident, $cycle:ident, ($($def:ident)?), ($($pre:tt)*), ($($rest:expr)?), ($ax:ident, $cfg:ident, $theme:ident), $body:block)
        ($($params:tt)*) ($($suf:tt)*) ($($fields:tt)*)) => {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(&mut $self, $($params)* $($suf)*) -> PyResult<$ret> {
            let ($theme, $cycle) = $self.sci_theme_and_cycle($axes_id)?;
            let _ = &$cycle;
            $(let $def = $cfg_ty::default();)?
            $($pre)*
            let $cfg = $cfg_ty { $($fields)* $(..$rest)? };
            let $ax = $self.axes_mut($axes_id)?;
            $body
        }
    };
    (@munch ($name:ident, $self:ident, $axes_id:ident, $ret:ty, $cfg_ty:ident, $cycle:ident, ($($def:ident)?), ($($pre:tt)*), ($($rest:expr)?), ($cfg:ident, $theme:ident), $body:block)
        ($($params:tt)*) ($($suf:tt)*) ($($fields:tt)*)) => {
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn $name(&mut $self, $($params)* $($suf)*) -> PyResult<$ret> {
            let ($theme, $cycle) = $self.sci_theme_and_cycle($axes_id)?;
            let _ = &$cycle;
            $(let $def = $cfg_ty::default();)?
            $($pre)*
            let $cfg = $cfg_ty { $($fields)* $(..$rest)? };
            $body
        }
    };
}

/// Shared generator for binary and ternary tie-line methods sharing the full `TieLineConfig`.
macro_rules! tie_line_fn {
    ($name:ident, ($($extra:ident : $ety:ty),+ $(,)?), |$ax:ident, $cfg:ident, $theme:ident| $call:expr) => {
        sci_cfg_fn! {
            fn $name(&mut self, py: Python<'_>, axes_id: usize, $($extra: $ety),+) -> Py<PyAny>;
            cfg TieLineConfig(cycle) [
                @color color, linewidth: f64, @line linestyle, alpha: f32, label: Option<String>,
                (show_endpoints, show_overall): bool, @color overall_color, marker_size: f64,
                show_brackets: bool, @color bracket_color,
                (bracket_offset, bracket_tick_height): f64, drop_y: Option<f64>,
                @str(alpha_phase_name, beta_phase_name), overall_label: Option<String>,
                percent_decimals: usize, font_size: f64, ternary_scale: Option<f64>,
                zorder: Option<i32>,
            ]
            |$ax, $cfg, $theme| {
                let res = $call.map_err(core_err)?;
                lever_rule_to_pydict(py, &res)
            }
        }
    };
}

// ============================================================================
// Shared parsing, extraction, and conversion helpers
// ============================================================================

#[inline]
fn core_err(e: CoreError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

#[inline]
fn val_err(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

fn opt_color(spec: Option<&str>, cycle: &ColorCycle) -> PyResult<Option<Color>> {
    spec.map(|c| parse_color_spec(c, Some(cycle))).transpose()
}

fn opt_color_vec(specs: Option<Vec<String>>, cycle: &ColorCycle) -> PyResult<Option<Vec<Color>>> {
    specs
        .map(|list| {
            list.iter()
                .map(|s| parse_color_spec(s, Some(cycle)))
                .collect()
        })
        .transpose()
}

fn opt_1d_f64(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    obj.filter(|o| !o.is_none()).map(extract_1d_f64).transpose()
}

fn opt_1d_f64_or(obj: Option<&Bound<'_, PyAny>>, default: Vec<f64>) -> PyResult<Vec<f64>> {
    Ok(opt_1d_f64(obj)?.unwrap_or(default))
}

fn check_same_len(a: usize, b: usize, a_name: &str, b_name: &str) -> PyResult<()> {
    if a != b {
        return Err(val_err(format!(
            "{a_name} ({a}) and {b_name} ({b}) must have the same length"
        )));
    }
    Ok(())
}

fn str_refs(v: &[String]) -> Vec<&str> {
    v.iter().map(String::as_str).collect()
}

fn opt_str_refs(v: &Option<Vec<String>>) -> Option<Vec<&str>> {
    v.as_ref().map(|s| str_refs(s))
}

fn extract_bool_1d(obj: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let v = item?;
        if let Ok(b) = v.extract::<bool>() {
            out.push(b);
        } else if let Ok(i) = v.extract::<i64>() {
            out.push(i != 0);
        } else if let Ok(f) = v.extract::<f64>() {
            out.push(f.is_finite() && f != 0.0);
        } else {
            out.push(v.is_truthy()?);
        }
    }
    Ok(out)
}

fn dict_get_any<'py>(
    dict: &Bound<'py, PyDict>,
    keys: &[&str],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    for &key in keys {
        if let Some(v) = dict.get_item(key)?
            && !v.is_none()
        {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

fn dict_opt_color(
    dict: &Bound<'_, PyDict>,
    key: &str,
    cycle: &ColorCycle,
) -> PyResult<Option<Color>> {
    dict_opt!(dict, key => String)
        .map(|s| parse_color_spec(&s, Some(cycle)))
        .transpose()
}

fn seq_opt_color(
    seq: &Bound<'_, PySequence>,
    idx: usize,
    cycle: &ColorCycle,
) -> PyResult<Option<Color>> {
    seq_opt!(seq, idx => String)
        .map(|s| parse_color_spec(&s, Some(cycle)))
        .transpose()
}

fn parse_py_seq<T>(
    obj: &Bound<'_, PyAny>,
    seq_err: &str,
    mut parse_item: impl FnMut(usize, &Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    let seq = obj.cast::<PySequence>().map_err(|_| val_err(seq_err))?;
    let len = seq.len()?;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        out.push(parse_item(i, &seq.get_item(i)?)?);
    }
    Ok(out)
}

fn parse_opt_py_seq<T>(
    obj: Option<&Bound<'_, PyAny>>,
    seq_err: &str,
    parse_item: impl FnMut(usize, &Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    match obj {
        Some(o) if !o.is_none() => parse_py_seq(o, seq_err, parse_item),
        _ => Ok(Vec::new()),
    }
}

fn parse_single_char(s: &str, context: &str) -> PyResult<char> {
    let mut it = s.chars();
    let ch = it
        .next()
        .ok_or_else(|| val_err(format!("{context} must be non-empty")))?;
    if it.next().is_some() {
        return Err(val_err(format!(
            "{context} must be a single character, got '{s}'"
        )));
    }
    Ok(ch)
}

str_enum_parser!(
    parse_upset_sort_by -> UpSetSortBy,
    "unknown UpSet sort_by: {} (expected 'frequency', 'degree', or 'degree_desc')",
    {
        "frequency" | "freq" | "count" | "size" => UpSetSortBy::Frequency,
        "degree" | "degree_asc" | "asc" => UpSetSortBy::Degree,
        "degree_desc" | "degreedesc" | "desc" => UpSetSortBy::DegreeDesc,
    }
);

str_enum_parser!(
    parse_exon_kind -> ExonKind,
    "unknown exon kind: {} (expected 'cds' or 'utr')",
    {
        "cds" | "coding" => ExonKind::Cds,
        "utr" | "noncoding" | "5utr" | "3utr" => ExonKind::Utr,
    }
);

str_enum_parser!(
    parse_circos_track_kind -> CircosTrackKind,
    "unknown circos track kind: {} (expected 'scatter', 'bar', or 'line')",
    {
        "scatter" | "points" | "dot" | "dots" => CircosTrackKind::Scatter,
        "bar" | "bars" | "hist" | "histogram" => CircosTrackKind::Bar,
        "line" | "lines" | "curve" => CircosTrackKind::Line,
    }
);

str_enum_parser!(
    parse_cytometry_plot_mode -> CytometryPlotMode,
    "unknown cytometry plot_mode: {} (expected 'scatter', 'hexbin', or 'overlay_only')",
    {
        "scatter" | "points" | "dot" => CytometryPlotMode::Scatter,
        "hexbin" | "hex" | "density" => CytometryPlotMode::HexBin,
        "overlay" | "overlay_only" | "overlay-only" | "gate_only" | "none" => {
            CytometryPlotMode::OverlayOnly
        }
    }
);

fn extract_axis_segments(obj: &Bound<'_, PyAny>) -> PyResult<Vec<AxisSegment>> {
    parse_py_seq(
        obj,
        "segments must be a sequence of (lo, hi), (lo, hi, weight), or dicts",
        |i, item| {
            parse_item_variants!(
                item,
                format!("invalid segment at index {i}: expected (lo, hi), (lo, hi, weight), or dict"),
                dict(d) => Ok(AxisSegment {
                    lo: dict_req!(d, "lo", "segment dict must contain 'lo'"),
                    hi: dict_req!(d, "hi", "segment dict must contain 'hi'"),
                    weight: dict_opt!(d, "weight"),
                }),
                ((lo, hi), (f64, f64)) => Ok(AxisSegment::new(lo, hi)),
                ((lo, hi, weight), (f64, f64, Option<f64>)) => Ok(AxisSegment { lo, hi, weight }),
            )
        },
    )
}

fn extract_edge_pairs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<([f64; 2], [f64; 2])>> {
    if let Ok((flat, _nrows, ncols)) = extract_2d_f64(obj)
        && ncols == 4
    {
        return Ok(flat
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| ([c[0], c[1]], [c[2], c[3]]))
            .collect());
    }
    parse_py_seq(
        obj,
        "edges must be a sequence of ((u0, u1), (v0, v1)) pairs or an (M, 4) array",
        |i, item| {
            if let Ok(((u0, u1), (v0, v1))) = item.extract::<((f64, f64), (f64, f64))>() {
                Ok(([u0, u1], [v0, v1]))
            } else if let Ok((u0, u1, v0, v1)) = item.extract::<(f64, f64, f64, f64)>() {
                Ok(([u0, u1], [v0, v1]))
            } else {
                Err(val_err(format!(
                    "invalid geodesic edge at index {i}: expected ((u0, u1), (v0, v1)) or (u0, u1, v0, v1)"
                )))
            }
        },
    )
}

fn parse_seq_alphabet(obj: Option<&Bound<'_, PyAny>>) -> PyResult<SeqAlphabet> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(SeqAlphabet::Dna);
    };
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "dna" => Ok(SeqAlphabet::Dna),
            "rna" => Ok(SeqAlphabet::Rna),
            "protein" | "aa" | "amino" | "amino_acid" => Ok(SeqAlphabet::Protein),
            _ => {
                let chars: Vec<char> = s.chars().collect();
                if chars.is_empty() {
                    return Err(val_err("custom alphabet must not be empty"));
                }
                Ok(SeqAlphabet::Custom(chars))
            }
        };
    }
    if let Ok(syms) = obj.extract::<Vec<String>>() {
        let chars: Vec<char> = syms
            .iter()
            .map(|sym| parse_single_char(sym, "alphabet symbol"))
            .collect::<PyResult<_>>()?;
        if chars.is_empty() {
            return Err(val_err("custom alphabet must not be empty"));
        }
        return Ok(SeqAlphabet::Custom(chars));
    }
    Err(val_err(
        "alphabet must be 'dna', 'rna', 'protein', or a sequence of single-character strings",
    ))
}

fn parse_logicle_params_obj(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<LogicleParams>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    if obj.is_instance_of::<PyBool>() {
        return Ok(obj.extract::<bool>()?.then(LogicleParams::default));
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut p = LogicleParams::default();
        dict_assign!(dict, p, { t: ["t", "T"], m: ["m", "M"], w: ["w", "W"], a: ["a", "A"] });
        return Ok(Some(p));
    }
    if let Ok(tup) = obj.cast::<PyTuple>() {
        let mut p = LogicleParams::default();
        if tup.len() >= 1 {
            p.t = tup.get_item(0)?.extract()?;
        }
        if tup.len() >= 2 {
            p.m = tup.get_item(1)?.extract()?;
        }
        if tup.len() >= 3 {
            p.w = tup.get_item(2)?.extract()?;
        }
        if tup.len() >= 4 {
            p.a = tup.get_item(3)?.extract()?;
        }
        return Ok(Some(p));
    }
    Err(val_err(
        "logicle params must be None, bool, dict ({t, m, w, a}), or tuple (t, m, w, a)",
    ))
}

fn parse_molecule_placement(obj: Option<&Bound<'_, PyAny>>) -> PyResult<MoleculePlacement> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(MoleculePlacement::Direct);
    };
    if let Ok(s) = obj.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "direct" => Ok(MoleculePlacement::Direct),
            _ => Err(val_err(format!(
                "unknown molecule placement string: {s} (use 'direct', dict, or tuple)"
            ))),
        };
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let kind = dict_opt!(dict, "kind" => String).unwrap_or_else(|| "direct".to_string());
        return match kind.trim().to_ascii_lowercase().as_str() {
            "direct" => Ok(MoleculePlacement::Direct),
            "data_box" | "databox" | "box" => Ok(MoleculePlacement::DataBox {
                x: dict_req!(dict, "x", "data_box placement requires 'x'"),
                y: dict_req!(dict, "y", "data_box placement requires 'y'"),
                width: dict_req!(dict, "width", "data_box placement requires 'width'"),
                height: dict_req!(dict, "height", "data_box placement requires 'height'"),
            }),
            "axes_inset" | "axesinset" | "inset" => Ok(MoleculePlacement::AxesInset {
                bounds_frac: dict_req!(
                    dict,
                    ["bounds_frac", "bounds"],
                    "axes_inset placement requires 'bounds_frac'"
                ),
            }),
            other => Err(val_err(format!("unknown molecule placement kind: {other}"))),
        };
    }
    if let Ok(tup) = obj.cast::<PyTuple>()
        && tup.len() >= 1
    {
        let kind: String = tup.get_item(0)?.extract()?;
        let extract_rect = |err: &str| -> PyResult<[f64; 4]> {
            match tup.len() {
                2 => Ok(tup.get_item(1)?.extract::<[f64; 4]>()?),
                5 => Ok([
                    tup.get_item(1)?.extract()?,
                    tup.get_item(2)?.extract()?,
                    tup.get_item(3)?.extract()?,
                    tup.get_item(4)?.extract()?,
                ]),
                _ => Err(val_err(err)),
            }
        };
        return match kind.trim().to_ascii_lowercase().as_str() {
            "direct" => Ok(MoleculePlacement::Direct),
            "data_box" | "databox" | "box" => {
                let [x, y, width, height] =
                    extract_rect("data_box tuple must be ('data_box', x, y, width, height)")?;
                Ok(MoleculePlacement::DataBox {
                    x,
                    y,
                    width,
                    height,
                })
            }
            "axes_inset" | "axesinset" | "inset" => Ok(MoleculePlacement::AxesInset {
                bounds_frac: extract_rect(
                    "axes_inset tuple must be ('axes_inset', [x0, y0, width, height])",
                )?,
            }),
            other => Err(val_err(format!("unknown molecule placement kind: {other}"))),
        };
    }
    Err(val_err(
        "placement must be None, 'direct', a dict, or a tuple",
    ))
}

fn parse_hyperbolic_tiling(
    tiling: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Option<HyperbolicTiling>> {
    let Some(obj) = tiling.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    parse_item_variants!(
        obj,
        "tiling must be a (p, q, depth) tuple or dict",
        dict(d) => {
            let mut t = HyperbolicTiling::default();
            dict_assign!(d, t, {
                p: "p", q: "q", depth: "depth", rotation_rad: "rotation_rad",
                linewidth: "linewidth", alpha: "alpha",
            });
            t.color = dict_opt_color(d, "color", cycle)?;
            Ok(Some(t))
        },
        ((p, q, depth), (usize, usize, usize)) => Ok(Some(HyperbolicTiling {
            p, q, depth, ..HyperbolicTiling::default()
        })),
    )
}

fn parse_energy_state(item: &Bound<'_, PyAny>, cycle: &ColorCycle) -> PyResult<EnergyState> {
    parse_item_variants!(
        item,
        "energy state must be a dict {label, energy, ...} or tuple (label, energy[, is_ts])",
        dict(d) => {
            let mut st = EnergyState::new(
                dict_opt!(d, "label" => String).unwrap_or_default(),
                dict_req!(d, "energy" => f64, "energy state dict requires 'energy'"),
            );
            st.position = dict_opt!(d, "position");
            st.color = dict_opt_color(d, "color", cycle)?;
            st.sublabel = dict_opt!(d, "sublabel");
            dict_assign!(d, st, { is_transition_state: ["is_transition_state", "ts"] });
            Ok(st)
        },
        ((label, energy), (String, f64)) => Ok(EnergyState::new(label, energy)),
        ((label, energy, is_ts), (String, f64, bool)) => {
            Ok(EnergyState::new(label, energy).as_transition_state(is_ts))
        },
    )
}

fn parse_energy_pathways(
    pathways: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<EnergyPathway>> {
    let seq = pathways
        .cast::<PySequence>()
        .map_err(|_| val_err("pathways must be a sequence"))?;
    if seq.len()? == 0 {
        return Ok(Vec::new());
    }
    let first = seq.get_item(0)?;
    let is_single = if let Ok(dict) = first.cast::<PyDict>() {
        dict.contains("energy")? && !dict.contains("states")?
    } else {
        first.extract::<(String, f64)>().is_ok() || first.extract::<(String, f64, bool)>().is_ok()
    };
    if is_single {
        let states = parse_py_seq(pathways, "pathways must be a sequence", |_, item| {
            parse_energy_state(item, cycle)
        })?;
        return Ok(vec![EnergyPathway::new(states)]);
    }
    parse_py_seq(pathways, "pathways must be a sequence", |i, item| {
        if let Ok(dict) = item.cast::<PyDict>() {
            let states_obj = dict
                .get_item("states")?
                .ok_or_else(|| val_err("pathway dict must contain 'states'"))?;
            let states = parse_py_seq(
                &states_obj,
                "pathway 'states' must be a sequence",
                |_, s| parse_energy_state(s, cycle),
            )?;
            let mut pw = EnergyPathway::new(states);
            pw.name = dict_opt!(dict, "name");
            pw.color = dict_opt_color(dict, "color", cycle)?;
            if let Some(ls) = dict_opt!(dict, "linestyle" => String) {
                pw.linestyle = parse_linestyle(&ls)?;
            }
            Ok(pw)
        } else if item.is_instance_of::<PySequence>() {
            let states = parse_py_seq(item, "pathway 'states' must be a sequence", |_, s| {
                parse_energy_state(s, cycle)
            })?;
            Ok(EnergyPathway::new(states))
        } else {
            Err(val_err(format!("invalid pathway at index {i}")))
        }
    })
}

fn parse_energy_brackets(brackets: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<EnergyBracket>> {
    parse_opt_py_seq(brackets, "brackets must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid energy bracket at index {i}"),
            dict(d) => {
                let mut br = EnergyBracket::new(
                    dict_req!(d, ["from_state", "from"], "bracket dict requires 'from_state'"),
                    dict_req!(d, ["to_state", "to"], "bracket dict requires 'to_state'"),
                );
                dict_assign!(d, br, { pathway: "pathway", x_offset: "x_offset" });
                br.label = dict_opt!(d, "label");
                Ok(br)
            },
            ((from_state, to_state), (usize, usize)) => Ok(EnergyBracket::new(from_state, to_state)),
            ((from_state, to_state, label), (usize, usize, Option<String>)) => {
                let mut br = EnergyBracket::new(from_state, to_state);
                br.label = label;
                Ok(br)
            },
        )
    })
}

fn parse_nmr_integrals(integrals: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NmrIntegralRegion>> {
    parse_opt_py_seq(integrals, "integrals must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid NMR integral at index {i}"),
            dict(d) => Ok(NmrIntegralRegion {
                lo_ppm: dict_req!(d, ["lo_ppm", "lo"], "integral dict requires 'lo_ppm'"),
                hi_ppm: dict_req!(d, ["hi_ppm", "hi"], "integral dict requires 'hi_ppm'"),
                label: dict_opt!(d, "label"),
            }),
            ((lo, hi), (f64, f64)) => Ok(NmrIntegralRegion::new(lo, hi)),
            ((lo_ppm, hi_ppm, label), (f64, f64, Option<String>)) => {
                Ok(NmrIntegralRegion { lo_ppm, hi_ppm, label })
            },
        )
    })
}

fn parse_nmr_multiplets(multiplets: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NmrMultipletTree>> {
    parse_opt_py_seq(multiplets, "multiplets must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid NMR multiplet at index {i}"),
            dict(d) => {
                let j_obj = d
                    .get_item("couplings_hz")?
                    .ok_or_else(|| val_err("multiplet dict requires 'couplings_hz'"))?;
                Ok(NmrMultipletTree {
                    center_ppm: dict_req!(d, "center_ppm", "multiplet dict requires 'center_ppm'"),
                    couplings_hz: extract_1d_f64(&j_obj)?,
                    spectrometer_mhz: dict_opt!(d, "spectrometer_mhz" => f64).unwrap_or(400.0),
                    label: dict_opt!(d, "label"),
                })
            },
            ((c, j, mhz), (f64, Vec<f64>, f64)) => Ok(NmrMultipletTree::new(c, j, mhz)),
            ((center_ppm, couplings_hz, spectrometer_mhz, label), (f64, Vec<f64>, f64, Option<String>)) => {
                Ok(NmrMultipletTree { center_ppm, couplings_hz, spectrometer_mhz, label })
            },
        )
    })
}

fn parse_ir_bands(
    functional_groups: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Option<Vec<IrBandRegion>>> {
    let Some(obj) = functional_groups.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    parse_py_seq(obj, "functional_groups must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid IR functional group band at index {i}"),
            dict(d) => Ok(IrBandRegion::new(
                dict_req!(d, ["lo_cm1", "lo"] => f64, "IR band dict requires 'lo_cm1'"),
                dict_req!(d, ["hi_cm1", "hi"] => f64, "IR band dict requires 'hi_cm1'"),
                dict_opt!(d, "label" => String).unwrap_or_default(),
                dict_opt_color(d, "color", cycle)?,
            )),
            ((lo, hi, lbl), (f64, f64, String)) => Ok(IrBandRegion::new(lo, hi, lbl, None)),
            ((lo, hi, lbl, col), (f64, f64, String, Option<String>)) => {
                Ok(IrBandRegion::new(lo, hi, lbl, opt_color(col.as_deref(), cycle)?))
            },
        )
    })
    .map(Some)
}

fn parse_ms_neutral_losses(losses: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<MsNeutralLoss>> {
    parse_opt_py_seq(losses, "neutral_losses must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid neutral_loss at index {i}"),
            dict(d) => {
                let mut nl = MsNeutralLoss::new(
                    dict_req!(d, "from_mz", "neutral_loss requires 'from_mz'"),
                    dict_req!(d, "to_mz", "neutral_loss requires 'to_mz'"),
                );
                nl.label = dict_opt!(d, "label");
                dict_assign!(d, nl, { on_query: "on_query" });
                Ok(nl)
            },
            ((from_mz, to_mz), (f64, f64)) => Ok(MsNeutralLoss::new(from_mz, to_mz)),
            ((from_mz, to_mz, label), (f64, f64, Option<String>)) => {
                let mut nl = MsNeutralLoss::new(from_mz, to_mz);
                nl.label = label;
                Ok(nl)
            },
        )
    })
}

fn parse_molecule2d(
    atoms: Option<&Bound<'_, PyAny>>,
    bonds: Option<&Bound<'_, PyAny>>,
    preset: Option<&str>,
    name: Option<String>,
    formula: Option<String>,
) -> PyResult<Molecule2D> {
    let mut mol = if let Some(p) = preset {
        match p.trim().to_ascii_lowercase().as_str() {
            "water" | "h2o" => Molecule2D::water(),
            "benzene" | "c6h6" => Molecule2D::benzene(),
            "caffeine" => Molecule2D::caffeine(),
            "aspirin" => Molecule2D::aspirin(),
            other => {
                return Err(val_err(format!(
                    "unknown molecule preset: {other} (expected 'water', 'benzene', 'caffeine', or 'aspirin')"
                )));
            }
        }
    } else {
        let atoms_obj = atoms
            .filter(|o| !o.is_none())
            .ok_or_else(|| val_err("either 'preset' or 'atoms' must be provided"))?;
        let parsed_atoms = parse_py_seq(atoms_obj, "atoms must be a sequence", |i, item| {
            parse_item_variants!(
                item,
                format!("invalid atom at index {i}: expected (element, x, y) or dict"),
                dict(d) => {
                    let mut atom = Atom2D::new(
                        dict_req!(d, "element" => String, "atom dict requires 'element'"),
                        dict_req!(d, "x", "atom dict requires 'x'"),
                        dict_req!(d, "y", "atom dict requires 'y'"),
                    );
                    atom.label = dict_opt!(d, "label");
                    atom.show_label = dict_opt!(d, "show_label");
                    dict_assign!(d, atom, { charge: "charge", explicit_hydrogens: "explicit_hydrogens" });
                    Ok(atom)
                },
                ((elem, x, y), (String, f64, f64)) => Ok(Atom2D::new(elem, x, y)),
            )
        })?;
        let parsed_bonds = parse_opt_py_seq(bonds, "bonds must be a sequence", |i, item| {
            parse_item_variants!(
                item,
                format!("invalid bond at index {i}: expected (from, to[, order]) or dict"),
                dict(d) => {
                    let order_s = dict_opt!(d, "order" => String).unwrap_or_else(|| "single".to_string());
                    Ok(Bond2D::new(
                        dict_req!(d, ["from", "src"], "bond dict requires 'from'"),
                        dict_req!(d, ["to", "dst"], "bond dict requires 'to'"),
                        BondOrder::from_name(&order_s).map_err(core_err)?,
                    ))
                },
                ((from, to), (usize, usize)) => Ok(Bond2D::new(from, to, BondOrder::Single)),
                ((from, to, order_s), (usize, usize, String)) => {
                    Ok(Bond2D::new(from, to, BondOrder::from_name(&order_s).map_err(core_err)?))
                },
                ((from, to, n), (usize, usize, u8)) => {
                    let order = match n {
                        1 => BondOrder::Single,
                        2 => BondOrder::Double,
                        3 => BondOrder::Triple,
                        _ => return Err(val_err(format!("unsupported numeric bond order: {n}"))),
                    };
                    Ok(Bond2D::new(from, to, order))
                },
            )
        })?;
        Molecule2D::new(parsed_atoms, parsed_bonds)
    };
    if let Some(n) = name {
        mol.name = Some(n);
    }
    if let Some(f) = formula {
        mol.formula = Some(f);
    }
    Ok(mol)
}

fn parse_stat_brackets(brackets: &Bound<'_, PyAny>) -> PyResult<Vec<StatBracket>> {
    parse_py_seq(brackets, "brackets must be a sequence", |i, item| {
        if let Ok(d) = item.cast::<PyDict>() {
            Ok(StatBracket {
                x1: dict_req!(d, "x1", "bracket dict requires 'x1'"),
                x2: dict_req!(d, "x2", "bracket dict requires 'x2'"),
                label: dict_opt!(d, "label"),
                pvalue: dict_opt!(d, ["pvalue", "p"]),
                y: dict_opt!(d, "y"),
            })
        } else if let Ok(tup) = item.cast::<PySequence>() {
            if !(3..=4).contains(&tup.len()?) {
                return Err(val_err(format!(
                    "bracket tuple at index {i} must have 3 or 4 items: (x1, x2, label_or_p[, y])"
                )));
            }
            let third = tup.get_item(2)?;
            let (label, pvalue) = if let Ok(s) = third.extract::<String>() {
                (Some(s), None)
            } else if let Ok(p) = third.extract::<f64>() {
                (None, Some(p))
            } else {
                return Err(val_err(format!(
                    "bracket third item at index {i} must be a label str or numeric p-value"
                )));
            };
            Ok(StatBracket {
                x1: tup.get_item(0)?.extract()?,
                x2: tup.get_item(1)?.extract()?,
                label,
                pvalue,
                y: seq_opt!(tup, 3 => f64),
            })
        } else {
            Err(val_err(format!("invalid stat bracket at index {i}")))
        }
    })
}

fn parse_km_groups(groups: &Bound<'_, PyAny>, cycle: &ColorCycle) -> PyResult<Vec<KmGroupInput>> {
    parse_py_seq(groups, "groups must be a sequence", |i, item| {
        if let Ok(d) = item.cast::<PyDict>() {
            let t_obj = d
                .get_item("times")?
                .ok_or_else(|| val_err("KM group dict requires 'times'"))?;
            let e_obj = d
                .get_item("events")?
                .ok_or_else(|| val_err("KM group dict requires 'events'"))?;
            Ok(KmGroupInput {
                label: dict_opt!(d, "label" => String)
                    .unwrap_or_else(|| format!("Group {}", i + 1)),
                times: extract_1d_f64(&t_obj)?,
                events: extract_bool_1d(&e_obj)?,
                color: dict_opt_color(d, "color", cycle)?,
            })
        } else if let Ok(tup) = item.cast::<PySequence>() {
            if !(3..=4).contains(&tup.len()?) {
                return Err(val_err(format!(
                    "KM group tuple at index {i} must be (label, times, events[, color])"
                )));
            }
            Ok(KmGroupInput {
                label: tup.get_item(0)?.extract()?,
                times: extract_1d_f64(&tup.get_item(1)?)?,
                events: extract_bool_1d(&tup.get_item(2)?)?,
                color: seq_opt_color(tup, 3, cycle)?,
            })
        } else {
            Err(val_err(format!("invalid KM group at index {i}")))
        }
    })
}

fn parse_dose_curves(
    curves: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<DoseCurveInput>> {
    parse_py_seq(curves, "curves must be a sequence", |i, item| {
        if let Ok(d) = item.cast::<PyDict>() {
            let d_obj = d
                .get_item("doses")?
                .ok_or_else(|| val_err("dose curve dict requires 'doses'"))?;
            let r_obj = d
                .get_item("responses")?
                .ok_or_else(|| val_err("dose curve dict requires 'responses'"))?;
            Ok(DoseCurveInput {
                label: dict_opt!(d, "label" => String)
                    .unwrap_or_else(|| format!("Compound {}", i + 1)),
                doses: extract_1d_f64(&d_obj)?,
                responses: extract_1d_f64(&r_obj)?,
                color: dict_opt_color(d, "color", cycle)?,
                marker: dict_opt!(d, "marker" => String)
                    .map(|m| parse_marker(&m))
                    .transpose()?,
            })
        } else if let Ok(tup) = item.cast::<PySequence>() {
            if !(3..=5).contains(&tup.len()?) {
                return Err(val_err(format!(
                    "dose curve tuple at index {i} must be (label, doses, responses[, color[, marker]])"
                )));
            }
            Ok(DoseCurveInput {
                label: tup.get_item(0)?.extract()?,
                doses: extract_1d_f64(&tup.get_item(1)?)?,
                responses: extract_1d_f64(&tup.get_item(2)?)?,
                color: seq_opt_color(tup, 3, cycle)?,
                marker: seq_opt!(tup, 4 => String)
                    .map(|m| parse_marker(&m))
                    .transpose()?,
            })
        } else {
            Err(val_err(format!("invalid dose curve at index {i}")))
        }
    })
}

fn parse_exons(exons: &Bound<'_, PyAny>) -> PyResult<Vec<Exon>> {
    parse_py_seq(exons, "exons must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid exon at index {i}: expected (start, end[, kind]) or dict"),
            dict(d) => Ok(Exon {
                start: dict_req!(d, "start", "exon dict requires 'start'"),
                end: dict_req!(d, "end", "exon dict requires 'end'"),
                kind: match dict_opt!(d, "kind" => String) {
                    Some(k) => parse_exon_kind(&k)?,
                    None => ExonKind::Cds,
                },
            }),
            ((start, end), (f64, f64)) => Ok(Exon::cds(start, end)),
            ((start, end, kind_s), (f64, f64, String)) => Ok(Exon {
                start, end, kind: parse_exon_kind(&kind_s)?,
            }),
        )
    })
}

fn parse_splice_junctions(junctions: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<SpliceJunction>> {
    parse_opt_py_seq(junctions, "junctions must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid splice junction at index {i}"),
            dict(d) => Ok(SpliceJunction {
                start: dict_req!(d, "start", "junction dict requires 'start'"),
                end: dict_req!(d, "end", "junction dict requires 'end'"),
                count: dict_req!(d, "count", "junction dict requires 'count'"),
                label: dict_opt!(d, "label"),
            }),
            ((start, end, count), (f64, f64, usize)) => Ok(SpliceJunction::new(start, end, count)),
            ((start, end, count, label), (f64, f64, usize, Option<String>)) => {
                Ok(SpliceJunction { start, end, count, label })
            },
        )
    })
}

fn parse_clade_highlights(
    clade_highlights: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Vec<CladeHighlight>> {
    parse_opt_py_seq(
        clade_highlights,
        "clade_highlights must be a sequence",
        |i, item| {
            parse_item_variants!(
                item,
                format!("invalid clade highlight at index {i}"),
                dict(d) => {
                    let tips_obj = dict_get_any(d, &["node_name_or_tips", "tips"])?.ok_or_else(|| {
                        val_err("clade highlight dict requires 'node_name_or_tips' or 'tips'")
                    })?;
                    let tips = if let Ok(s) = tips_obj.extract::<String>() {
                        vec![s]
                    } else {
                        tips_obj.extract::<Vec<String>>()?
                    };
                    Ok(CladeHighlight {
                        node_name_or_tips: tips,
                        color: dict_opt_color(d, "color", cycle)?.unwrap_or_else(|| cycle.color_at(i)),
                        label: dict_opt!(d, "label"),
                    })
                },
                ((tips, col_s), (Vec<String>, String)) => {
                    Ok(CladeHighlight::new(tips, parse_color_spec(&col_s, Some(cycle))?))
                },
                ((tips, col_s, label), (Vec<String>, String, Option<String>)) => Ok(CladeHighlight {
                    node_name_or_tips: tips,
                    color: parse_color_spec(&col_s, Some(cycle))?,
                    label,
                }),
            )
        },
    )
}

fn parse_swimmer_patients(patients: &Bound<'_, PyAny>) -> PyResult<Vec<SwimmerPatient>> {
    parse_py_seq(
        patients,
        "patients must be a sequence of dicts",
        |i, item| {
            let dict = item
                .cast::<PyDict>()
                .map_err(|_| val_err(format!("swimmer patient at index {i} must be a dict")))?;
            let events = parse_opt_py_seq(
                dict.get_item("events")?.as_ref(),
                "patient 'events' must be a sequence",
                |j, ev_item| {
                    parse_item_variants!(
                        ev_item,
                        format!("invalid swimmer event at patient {i}, event {j}"),
                        dict(ed) => {
                            let kind_s = dict_req!(ed, "kind" => String, "swimmer event dict requires 'kind'");
                            Ok(SwimmerEvent {
                                time: dict_req!(ed, "time", "swimmer event dict requires 'time'"),
                                kind: SwimmerEventKind::from_name(&kind_s),
                                label: dict_opt!(ed, "label"),
                            })
                        },
                        ((time, kind_s), (f64, String)) => {
                            Ok(SwimmerEvent::new(time, SwimmerEventKind::from_name(&kind_s)))
                        },
                        ((time, kind_s, label), (f64, String, Option<String>)) => Ok(SwimmerEvent {
                            time, kind: SwimmerEventKind::from_name(&kind_s), label,
                        }),
                    )
                },
            )?;
            Ok(SwimmerPatient {
                patient_id: dict_opt!(dict, ["patient_id", "id"] => String)
                    .unwrap_or_else(|| format!("P{}", i + 1)),
                start_time: dict_opt!(dict, "start_time" => f64).unwrap_or(0.0),
                duration: dict_req!(dict, "duration", "swimmer patient dict requires 'duration'"),
                cohort: dict_opt!(dict, "cohort" => String).unwrap_or_else(|| "Cohort".to_string()),
                ongoing: dict_opt!(dict, "ongoing" => bool).unwrap_or(false),
                events,
            })
        },
    )
}

fn parse_oncoprint_alterations(
    alterations: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<Vec<AlterationKind>>>> {
    let parse_tokens = |tokens: Vec<&str>| -> PyResult<Vec<AlterationKind>> {
        tokens
            .into_iter()
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| AlterationKind::from_name(t).map_err(core_err))
            .collect()
    };
    parse_py_seq(
        alterations,
        "alterations must be a 2D sequence [n_genes][n_samples]",
        |g, row_item| {
            parse_py_seq(
                row_item,
                &format!("alterations row {g} must be a sequence"),
                |s, cell| {
                    if cell.is_none() {
                        Ok(Vec::new())
                    } else if let Ok(st) = cell.extract::<String>() {
                        parse_tokens(st.split([';', ',']).collect())
                    } else if let Ok(list) = cell.extract::<Vec<String>>() {
                        parse_tokens(str_refs(&list))
                    } else {
                        Err(val_err(format!(
                            "invalid oncoprint cell at gene {g}, sample {s}"
                        )))
                    }
                },
            )
        },
    )
}

fn parse_circos_chroms(
    chromosomes: &Bound<'_, PyAny>,
    cycle: &ColorCycle,
) -> PyResult<Vec<ChromosomeSpec>> {
    parse_py_seq(chromosomes, "chromosomes must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid chromosome at index {i}"),
            dict(d) => {
                let bands = parse_opt_py_seq(
                    d.get_item("bands")?.as_ref(),
                    "chromosome 'bands' must be a sequence",
                    |j, bi| {
                        parse_item_variants!(
                            bi,
                            format!("invalid cytoband at chromosome {i}, band {j}"),
                            dict(bd) => Ok(Cytoband {
                                start: dict_req!(bd, "start", "cytoband dict requires 'start'"),
                                end: dict_req!(bd, "end", "cytoband dict requires 'end'"),
                                name: dict_opt!(bd, "name"),
                                color: dict_opt_color(bd, "color", cycle)?,
                            }),
                            ((start, end, col_s), (f64, f64, Option<String>)) => Ok(Cytoband {
                                start, end, name: None, color: opt_color(col_s.as_deref(), cycle)?,
                            }),
                        )
                    },
                )?;
                Ok(ChromosomeSpec {
                    name: dict_req!(d, "name", "chromosome dict requires 'name'"),
                    length: dict_req!(d, "length", "chromosome dict requires 'length'"),
                    color: dict_opt_color(d, "color", cycle)?,
                    bands,
                })
            },
            ((name, length), (String, f64)) => Ok(ChromosomeSpec::new(name, length)),
            ((name, length, col_s), (String, f64, Option<String>)) => Ok(ChromosomeSpec {
                name, length, color: opt_color(col_s.as_deref(), cycle)?, bands: Vec::new(),
            }),
        )
    })
}

fn parse_circos_tracks(
    tracks: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Vec<CircosTrackSpec>> {
    parse_opt_py_seq(tracks, "tracks must be a sequence of dicts", |i, item| {
        let dict = item
            .cast::<PyDict>()
            .map_err(|_| val_err(format!("circos track at index {i} must be a dict")))?;
        let kind_s = dict_opt!(dict, "kind" => String).unwrap_or_else(|| "scatter".to_string());
        let pts_obj = dict
            .get_item("points")?
            .ok_or_else(|| val_err("track dict requires 'points'"))?;
        let pts = parse_py_seq(&pts_obj, "track 'points' must be a sequence", |j, pi| {
            parse_item_variants!(
                pi,
                format!("invalid track point at track {i}, point {j}"),
                dict(pd) => Ok(CircosTrackPoint {
                    chrom_idx: dict_req!(pd, "chrom_idx", "track point dict requires 'chrom_idx'"),
                    pos: dict_req!(pd, "pos", "track point dict requires 'pos'"),
                    value: dict_req!(pd, "value", "track point dict requires 'value'"),
                    color: dict_opt_color(pd, "color", cycle)?,
                }),
                ((chrom_idx, pos, value), (usize, f64, f64)) => {
                    Ok(CircosTrackPoint::new(chrom_idx, pos, value))
                },
                ((chrom_idx, pos, value, col_s), (usize, f64, f64, Option<String>)) => {
                    Ok(CircosTrackPoint {
                        chrom_idx, pos, value, color: opt_color(col_s.as_deref(), cycle)?,
                    })
                },
            )
        })?;
        let mut tr = CircosTrackSpec::new(
            parse_circos_track_kind(&kind_s)?,
            dict_req!(dict, "r_inner", "track dict requires 'r_inner'"),
            dict_req!(dict, "r_outer", "track dict requires 'r_outer'"),
            pts,
        );
        tr.vmin = dict_opt!(dict, "vmin");
        tr.vmax = dict_opt!(dict, "vmax");
        tr.baseline = dict_opt!(dict, "baseline");
        tr.color = dict_opt_color(dict, "color", cycle)?;
        tr.label = dict_opt!(dict, "label");
        dict_assign!(dict, tr, {
            marker_size: "marker_size",
            bar_width_frac: "bar_width_frac",
            alpha: "alpha",
            show_ring_guides: "show_ring_guides",
        });
        Ok(tr)
    })
}

fn parse_circos_ribbons(
    ribbons: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Vec<SyntenyRibbon>> {
    parse_opt_py_seq(ribbons, "ribbons must be a sequence", |i, item| {
        parse_item_variants!(
            item,
            format!("invalid synteny ribbon at index {i}"),
            dict(d) => {
                let mut rib = SyntenyRibbon::new(
                    dict_req!(d, "src_chrom", "ribbon dict requires 'src_chrom'"),
                    dict_req!(d, "src_start", "ribbon dict requires 'src_start'"),
                    dict_req!(d, "src_end", "ribbon dict requires 'src_end'"),
                    dict_req!(d, "dst_chrom", "ribbon dict requires 'dst_chrom'"),
                    dict_req!(d, "dst_start", "ribbon dict requires 'dst_start'"),
                    dict_req!(d, "dst_end", "ribbon dict requires 'dst_end'"),
                );
                rib.color = dict_opt_color(d, "color", cycle)?;
                rib.alpha = dict_opt!(d, "alpha" => f32);
                dict_assign!(d, rib, { inverted: "inverted" });
                Ok(rib)
            },
            ((sc, ss, se, dc, ds, de), (usize, f64, f64, usize, f64, f64)) => {
                Ok(SyntenyRibbon::new(sc, ss, se, dc, ds, de))
            },
        )
    })
}

fn build_upset_data(
    set_names: &[String],
    masks: Option<&Bound<'_, PyAny>>,
    sets: Option<&Bound<'_, PyAny>>,
    cfg: &UpSetConfig,
) -> PyResult<UpSetData> {
    let name_refs = str_refs(set_names);
    if let Some(m_obj) = masks.filter(|o| !o.is_none()) {
        let mask_vec: Vec<u64> = m_obj
            .try_iter()?
            .map(|item| item?.extract::<u64>())
            .collect::<PyResult<_>>()?;
        return compute_upset_intersections(&name_refs, &mask_vec, cfg).map_err(core_err);
    }
    if let Some(s_obj) = sets.filter(|o| !o.is_none()) {
        let owned = parse_py_seq(
            s_obj,
            "sets must be a sequence of element iterables",
            |_, group| {
                group
                    .try_iter()?
                    .map(|item| {
                        let el = item?;
                        if let Ok(st) = el.extract::<String>() {
                            Ok(st)
                        } else {
                            Ok(el.str()?.to_string())
                        }
                    })
                    .collect::<PyResult<Vec<String>>>()
            },
        )?;
        let slices: Vec<&[String]> = owned.iter().map(Vec::as_slice).collect();
        return compute_upset_from_sets(&name_refs, &slices, cfg).map_err(core_err);
    }
    Err(val_err(
        "either 'masks' or 'sets' must be provided for UpSet computation",
    ))
}

fn upset_data_to_pydict(py: Python<'_>, data: &UpSetData) -> PyResult<Py<PyAny>> {
    py_dict_obj!(py, {
        "set_names" => data.set_names.clone(),
        "set_sizes" => data.set_sizes.clone(),
        "intersections" => py_dict_list!(py, &data.intersections, |inter| {
            "mask" => inter.mask, "count" => inter.count,
            "degree" => inter.degree, "member_sets" => inter.member_sets.clone(),
        }),
    })
}

fn km_curve_to_pydict(py: Python<'_>, curve: &KmCurve) -> PyResult<Py<PyAny>> {
    py_dict_obj!(py, {
        "times" => curve.times.clone(),
        "survival" => curve.survival.clone(),
        "ci_low" => curve.ci_low.clone(),
        "ci_high" => curve.ci_high.clone(),
        "censored_times" => curve.censored_times.clone(),
        "censored_survival" => curve.censored_survival.clone(),
        "median_survival" => curve.median_survival,
    })
}

fn hill_fit_to_pydict(py: Python<'_>, fit: &HillFit) -> PyResult<Py<PyAny>> {
    py_dict_obj!(py, {
        "bottom" => fit.bottom, "top" => fit.top, "ic50" => fit.ic50,
        "hill_slope" => fit.hill_slope, "r_squared" => fit.r_squared,
    })
}

fn lever_rule_to_pydict(py: Python<'_>, res: &LeverRuleResult) -> PyResult<Py<PyAny>> {
    py_dict_obj!(py, {
        "f_alpha" => res.f_alpha, "f_beta" => res.f_beta, "on_segment" => res.on_segment,
        "off_line_distance" => res.off_line_distance, "alpha_xy" => res.alpha_xy,
        "beta_xy" => res.beta_xy, "overall_xy" => res.overall_xy,
    })
}

// ============================================================================
// Pure #[pyfunction] bindings registered on plotato._plotato
// ============================================================================

/// Split `(x, y)` data into per-segment `(xs, ys)` chunks matching broken-axis segments.
#[pyfunction]
#[pyo3(signature = (x, y, segments))]
pub fn split_xy_segments(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    segments: &Bound<'_, PyAny>,
) -> PyResult<Vec<(Vec<f64>, Vec<f64>)>> {
    Ok(split_xy_into_segments(
        &extract_1d_f64(x)?,
        &extract_1d_f64(y)?,
        &extract_axis_segments(segments)?,
    ))
}

/// Compute normalized subplot width/height ratios from broken-axis segments.
#[pyfunction]
#[pyo3(signature = (segments))]
pub fn compute_segment_ratios_py(segments: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    Ok(compute_segment_ratios(&extract_axis_segments(segments)?))
}

/// Format an mhchem-like chemical formula or equation string into Unicode typography.
#[pyfunction]
#[pyo3(signature = (expr))]
pub fn format_chem_formula(expr: &str) -> String {
    plotato_style::format_chem_formula(expr)
}

/// Two-sample Welch's t-test two-sided p-value (returns `None` on insufficient/invalid input).
#[pyfunction]
#[pyo3(signature = (a, b))]
pub fn welch_ttest_pvalue(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    Ok(core_welch_ttest_pvalue(
        &extract_1d_f64(a)?,
        &extract_1d_f64(b)?,
    ))
}

/// Two-sided Mann-Whitney U (Wilcoxon rank-sum) p-value with tie correction.
#[pyfunction]
#[pyo3(signature = (a, b))]
pub fn mann_whitney_u_pvalue(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    Ok(core_mann_whitney_u_pvalue(
        &extract_1d_f64(a)?,
        &extract_1d_f64(b)?,
    ))
}

/// Hierarchical agglomerative clustering returning a dendrogram layout dict.
#[pyfunction]
#[pyo3(signature = (data, metric = "euclidean", method = "ward"))]
pub fn hierarchical_cluster_py(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    metric: &str,
    method: &str,
) -> PyResult<Py<PyAny>> {
    let (flat, n_rows, n_cols) = extract_2d_f64(data)?;
    let layout = hierarchical_cluster(
        &flat,
        n_rows,
        n_cols,
        DistanceMetric::from_name(metric).map_err(core_err)?,
        LinkageMethod::from_name(method).map_err(core_err)?,
    )
    .map_err(core_err)?;
    py_dict_obj!(py, {
        "leaf_order" => layout.leaf_order,
        "segments" => layout.segments,
        "max_height" => layout.max_height,
    })
}

/// Compute a Kaplan-Meier survival curve with Greenwood log-log confidence intervals.
#[pyfunction]
#[pyo3(signature = (times, events, alpha_ci = 0.05))]
pub fn kaplan_meier_py(
    py: Python<'_>,
    times: &Bound<'_, PyAny>,
    events: &Bound<'_, PyAny>,
    alpha_ci: f64,
) -> PyResult<Py<PyAny>> {
    let curve = kaplan_meier_estimate(&extract_1d_f64(times)?, &extract_bool_1d(events)?, alpha_ci)
        .map_err(core_err)?;
    km_curve_to_pydict(py, &curve)
}

/// Compute the k-sample Mantel-Cox log-rank test `(chi2, p_value)`.
#[pyfunction]
#[pyo3(signature = (groups))]
pub fn log_rank_test_py(groups: &Bound<'_, PyAny>) -> PyResult<Option<(f64, f64)>> {
    let owned = parse_py_seq(
        groups,
        "groups must be a sequence of (times, events) pairs",
        |_, item| {
            let pair = item
                .cast::<PySequence>()
                .map_err(|_| val_err("each group must be a (times, events) pair"))?;
            if pair.len()? != 2 {
                return Err(val_err("each group must be a 2-tuple (times, events)"));
            }
            Ok((
                extract_1d_f64(&pair.get_item(0)?)?,
                extract_bool_1d(&pair.get_item(1)?)?,
            ))
        },
    )?;
    let refs: Vec<(&[f64], &[bool])> = owned
        .iter()
        .map(|(t, e)| (t.as_slice(), e.as_slice()))
        .collect();
    Ok(log_rank_test(&refs))
}

/// Fit a 4-parameter logistic (4PL) Hill dose-response curve.
#[pyfunction]
#[pyo3(signature = (doses, responses))]
pub fn fit_4pl_hill_py(
    py: Python<'_>,
    doses: &Bound<'_, PyAny>,
    responses: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let fit =
        fit_4pl_hill(&extract_1d_f64(doses)?, &extract_1d_f64(responses)?).map_err(core_err)?;
    hill_fit_to_pydict(py, &fit)
}

/// Compute UpSet set intersections from bitmasks or per-set member sequences.
#[pyfunction]
#[pyo3(signature = (
    set_names,
    masks = None,
    sets = None,
    sort_by = "frequency",
    min_count = 1,
    min_degree = 1,
    max_intersections = None
))]
#[allow(clippy::too_many_arguments)]
pub fn compute_upset_py(
    py: Python<'_>,
    set_names: Vec<String>,
    masks: Option<&Bound<'_, PyAny>>,
    sets: Option<&Bound<'_, PyAny>>,
    sort_by: &str,
    min_count: usize,
    min_degree: usize,
    max_intersections: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let cfg = UpSetConfig {
        sort_by: parse_upset_sort_by(sort_by)?,
        min_count,
        min_degree,
        max_intersections,
        ..UpSetConfig::default()
    };
    upset_data_to_pydict(py, &build_upset_data(&set_names, masks, sets, &cfg)?)
}

/// Parse a Newick phylogenetic tree string into a structured Python dictionary.
#[pyfunction]
#[pyo3(signature = (newick))]
pub fn parse_newick_py(py: Python<'_>, newick: &str) -> PyResult<Py<PyAny>> {
    let tree = parse_newick(newick).map_err(core_err)?;
    py_dict_obj!(py, {
        "root" => tree.root,
        "leaf_ids" => tree.leaf_ids(),
        "leaf_count" => tree.leaf_count(),
        "nodes" => py_dict_list!(py, &tree.nodes, |node| {
            "id" => node.id, "name" => node.name.clone(),
            "branch_length" => node.branch_length, "support" => node.support,
            "children" => node.children.clone(), "parent" => node.parent,
            "is_leaf" => node.is_leaf(),
        }),
    })
}

/// Register all pure scientific `#[pyfunction]` helpers on the `_plotato` module.
pub fn register_sci_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_pyfns!(
        m,
        split_xy_segments,
        compute_segment_ratios_py,
        format_chem_formula,
        welch_ttest_pvalue,
        mann_whitney_u_pvalue,
        hierarchical_cluster_py,
        kaplan_meier_py,
        log_rank_test_py,
        fit_4pl_hill_py,
        compute_upset_py,
        parse_newick_py,
    )
}

// ============================================================================
// FigureHandle scientific implementations (forwarded by #[pymethods] in figure.rs)
// ============================================================================

impl FigureHandle {
    fn sci_theme_and_cycle(&self, axes_id: usize) -> PyResult<(Theme, ColorCycle)> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        Ok((theme, cycle))
    }

    fn sci_validate_colormap(&self, name: &str) -> PyResult<()> {
        self.spec.validate_colormap(name).map_err(core_err)
    }

    // ------------------------------------------------------------------------
    // Scientific Projections
    // ------------------------------------------------------------------------

    sci_cfg_fn! {
        fn sci_add_stereonet_grid(&mut self, axes_id: usize) -> ();
        cfg StereonetConfig(cycle) [
            @enum(StereonetKind) kind,
            grid_spacing_deg: f64,
            major_spacing_deg: Option<f64>,
            (show_grid, show_cardinals, show_azimuth_ticks): bool,
            azimuth_tick_spacing_deg: f64,
            n_pts: usize,
            @color primitive_color, primitive_linewidth: f64,
            @color grid_color, grid_linewidth: f64,
            (grid_alpha, major_grid_alpha): f32,
            cardinal_fontsize: f64,
            @color facecolor,
            zorder: i32,
        ]
        |ax, cfg, theme| { apply_stereonet_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_stereonet_planes(
            &mut self, axes_id: usize, strikes_deg: &Bound<'_, PyAny>, dips_deg: &Bound<'_, PyAny>,
        ) -> ();
        pre {
            let (strikes, dips) = (extract_1d_f64(strikes_deg)?, extract_1d_f64(dips_deg)?);
            check_same_len(strikes.len(), dips.len(), "strikes_deg", "dips_deg")?;
        }
        cfg StereonetPlanesConfig(cycle) [
            @enum(StereonetKind) kind, n_pts: usize, @color color, cycle_colors: bool,
            linewidth: f64, @line linestyle, alpha: f32, label: Option<String>,
            show_poles: bool, @marker pole_marker, pole_markersize: f64, zorder: i32,
        ]
        |ax, cfg, theme| { apply_stereonet_planes(ax, &strikes, &dips, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_stereonet_poles(
            &mut self, axes_id: usize, trends_deg: &Bound<'_, PyAny>, plunges_deg: &Bound<'_, PyAny>,
        ) suffix (from_strike_dip: bool) -> ();
        pre {
            let (a, b) = (extract_1d_f64(trends_deg)?, extract_1d_f64(plunges_deg)?);
            if a.len() != b.len() {
                return Err(val_err(format!("stereonet pole coordinate length mismatch: {} vs {}", a.len(), b.len())));
            }
            if let Some(ref cm) = colormap { self.sci_validate_colormap(cm)?; }
        }
        cfg StereonetPolesConfig(cycle) [
            @enum(StereonetKind) kind, @color color, @1d_opt c_values,
            colormap: Option<String>, (vmin, vmax): Option<f64>,
            @marker marker, markersize: f64, @color edgecolor, edgewidth: f64, alpha: f32,
            label: Option<String>, point_labels: Option<Vec<String>>, label_fontsize: f64, zorder: i32,
        ]
        |ax, cfg, theme| {
            if from_strike_dip {
                apply_stereonet_plane_poles(ax, &a, &b, &cfg, &theme);
            } else {
                apply_stereonet_poles(ax, &a, &b, &cfg, &theme);
            }
            Ok(())
        }
    }

    sci_cfg_fn! {
        fn sci_add_stereonet_small_circle(
            &mut self, axes_id: usize, trend_deg: f64, plunge_deg: f64, half_angle_deg: f64,
        ) -> ();
        cfg StereonetPlanesConfig(cycle) [
            @enum(StereonetKind) kind, n_pts: usize, @color color,
            linewidth: f64, @line linestyle, alpha: f32, label: Option<String>, zorder: i32,
        ] ..StereonetPlanesConfig::default();
        |ax, cfg, theme| {
            apply_stereonet_small_circle(ax, trend_deg, plunge_deg, half_angle_deg, &cfg, &theme);
            Ok(())
        }
    }

    sci_cfg_fn! {
        fn sci_add_ipf_triangle(
            &mut self, axes_id: usize, directions: Option<&Bound<'_, PyAny>>,
        ) -> ();
        pre {
            let dirs = directions
                .filter(|o| !o.is_none())
                .map(extract_mesh_vertices)
                .transpose()?
                .unwrap_or_default();
        }
        cfg IpfTriangleConfig(cycle) [
            @enum(StereonetKind) kind,
            show_grid: bool, grid_spacing_deg: f64, show_vertex_labels: bool,
            @str(label_001, label_101, label_111), n_arc_pts: usize,
            @color edge_color, edge_linewidth: f64,
            @color grid_color, grid_alpha: f32, @color facecolor, vertex_fontsize: f64,
            color_by_ipf: bool, @color color, @marker marker, markersize: f64,
            @color edgecolor, edgewidth: f64, alpha: f32, label: Option<String>,
            direction_labels: Option<Vec<String>>, label_fontsize: f64, zorder: i32,
        ]
        |ax, cfg, theme| { apply_ipf_triangle(ax, &dirs, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_smith_grid(&mut self, axes_id: usize) -> ();
        cfg SmithConfig(cycle, defaults) [
            @1d_def(resistance_circles, reactance_arcs),
            admittance_grid: bool, @1d_empty vswr_circles,
            (show_labels, show_vswr_labels): bool,
            @color border_color, border_linewidth: f64,
            @color grid_color, grid_linewidth: f64, grid_alpha: f32,
            @color admittance_color, admittance_linewidth: f64, @line admittance_linestyle, admittance_alpha: f32,
            @color vswr_color, vswr_linewidth: f64, @line vswr_linestyle, vswr_alpha: f32,
            @color label_color, label_fontsize: f64, curve_samples: usize,
        ]
        |ax, cfg, theme| { apply_smith_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_smith_impedance(
            &mut self, axes_id: usize, z_real: &Bound<'_, PyAny>, z_imag: &Bound<'_, PyAny>, z0: f64,
        ) -> Vec<(f64, f64)>;
        pre { let (zr, zi) = (extract_1d_f64(z_real)?, extract_1d_f64(z_imag)?); }
        cfg SmithImpedanceConfig(cycle) [
            @color color, linewidth: f64, @line linestyle, alpha: f32, label: Option<String>,
            @marker marker, markersize: f64,
            freq_markers: Option<Vec<(usize, String)>> => freq_markers
                .unwrap_or_default()
                .into_iter()
                .map(|(index, label)| SmithFreqMarker::new(index, label))
                .collect(),
            freq_marker_size: f64, @marker freq_marker_shape, freq_label_fontsize: f64,
            (show_start_marker, show_end_marker): bool, endpoint_marker_size: f64,
            (start_label, end_label): Option<String>, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let gammas = apply_smith_impedance(ax, &zr, &zi, z0, &cfg, &theme).map_err(core_err)?;
            Ok(gammas.into_iter().map(|g| (g[0], g[1])).collect())
        }
    }

    sci_cfg_fn! {
        fn sci_add_skewt_grid(&mut self, axes_id: usize) -> ();
        cfg SkewTConfig(cycle, defaults) [
            (p_bottom, p_top, p_ref, skew_deg): f64, tlim: (f64, f64),
            @1d_def(pressure_levels, isotherms, dry_adiabats, moist_adiabats, mixing_ratios),
            mixing_ratio_p_top: f64,
            (show_isobars, show_isotherms, highlight_zero_isotherm, show_dry_adiabats,
             show_moist_adiabats, show_mixing_ratios, show_labels): bool,
            curve_steps: usize,
            @color(isobar_color, isotherm_color, zero_isotherm_color,
                   dry_adiabat_color, moist_adiabat_color, mixing_ratio_color),
            label_fontsize: f64,
        ]
        |ax, cfg, theme| { apply_skewt_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_skewt_sounding(
            &mut self, py: Python<'_>, axes_id: usize,
            pressure_hpa: &Bound<'_, PyAny>, temp_c: &Bound<'_, PyAny>,
            dewpoint_c: Option<&Bound<'_, PyAny>>,
        ) -> Py<PyAny>;
        pre {
            let (p, t, td) = (extract_1d_f64(pressure_hpa)?, extract_1d_f64(temp_c)?, opt_1d_f64(dewpoint_c)?);
        }
        cfg SkewTSoundingConfig(cycle, defaults) [
            (p_ref, skew_deg): f64,
            @color(temp_color, dewpoint_color, parcel_color, cape_color, cin_color),
            (cape_alpha, cin_alpha): f32, (linewidth, parcel_linewidth): f64,
            (show_parcel, shade_cape, shade_cin, show_lcl_marker, show_legend): bool,
            @def(temp_label, dewpoint_label, parcel_label), zorder: i32,
        ]
        |ax, cfg, theme| {
            let s = apply_skewt_sounding(ax, &p, &t, td.as_deref(), &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "cape_j_kg" => s.cape_j_kg, "cin_j_kg" => s.cin_j_kg,
                "lcl_pressure_hpa" => s.lcl_pressure_hpa, "lcl_temp_c" => s.lcl_temp_c,
                "lfc_pressure_hpa" => s.lfc_pressure_hpa, "el_pressure_hpa" => s.el_pressure_hpa,
                "n_valid_levels" => s.n_valid_levels,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_poincare_grid(&mut self, axes_id: usize) -> ();
        cfg PoincareConfig(cycle, defaults) [
            @1d_def distance_rings, n_radial_rays: usize, show_ring_labels: bool,
            ring_label_angle_deg: f64, @color disk_facecolor, disk_face_alpha: f32,
            @color boundary_color, boundary_linewidth: f64, @color grid_color,
            grid_linewidth: f64, grid_alpha: f32, @line grid_linestyle,
            horocycles: Option<Vec<(f64, f64)>> => horocycles
                .unwrap_or_default()
                .into_iter()
                .map(|(a, r)| HorocycleSpec::new(a, r))
                .collect(),
            @color horocycle_color, horocycle_linewidth: f64, horocycle_alpha: f32,
            tiling: Option<&Bound<'_, PyAny>> => parse_hyperbolic_tiling(tiling, &cycle)?,
            origin: Option<(f64, f64)> => origin.map(|(x, y)| [x, y]),
            pad: f64, n_circle_pts: usize,
        ]
        |ax, cfg, theme| { apply_poincare_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_poincare_geodesics(
            &mut self, axes_id: usize, edges: &Bound<'_, PyAny>,
        ) -> ();
        pre { let edge_pairs = extract_edge_pairs(edges)?; }
        cfg PoincareGeodesicConfig(cycle) [
            @color color, @colors colors, linewidth: f64, @line linestyle, alpha: f32,
            n_pts: usize, origin: Option<(f64, f64)> => origin.map(|(x, y)| [x, y]),
            label: Option<String>, zorder: i32,
        ]
        |ax, cfg, theme| { apply_poincare_geodesics(ax, &edge_pairs, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_poincare_nodes(
            &mut self, axes_id: usize, nodes: &Bound<'_, PyAny>, labels: Option<Vec<String>>,
        ) -> ();
        pre { let (pts, lbls) = (extract_points_2d(nodes)?, labels.unwrap_or_default()); }
        cfg PoincareNodesConfig(cycle) [
            @color color, @colors colors, @marker marker, marker_size: f64,
            scale_by_conformal_factor: bool, min_marker_size: f64, @color edgecolor,
            edgewidth: f64, alpha: f32, label: Option<String>, show_labels: bool,
            label_fontsize: f64, @color label_color, label_offset: f64,
            origin: Option<(f64, f64)> => origin.map(|(x, y)| [x, y]), zorder: i32,
        ]
        |ax, cfg, theme| { apply_poincare_nodes(ax, &pts, &lbls, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_quaternary_frame(&mut self, axes_id: usize) -> ();
        cfg QuaternaryConfig(cycle, defaults) [
            (azim_deg, elev_deg): f64,
            labels: Option<[String; 4]> => labels.unwrap_or(defaults.labels),
            show_grid: bool, grid_steps: usize, @color edge_color,
            (front_edge_width, back_edge_width): f64, back_edge_alpha: f32,
            @color grid_color, grid_width: f64, grid_alpha: f32,
            @color label_color, (label_fontsize, pad_frac): f64,
        ]
        |ax, cfg, theme| { apply_quaternary_frame(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_quaternary_scatter(
            &mut self, axes_id: usize,
            a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>, d: &Bound<'_, PyAny>,
        ) -> usize;
        pre {
            let (va, vb, vc, vd) = (extract_1d_f64(a)?, extract_1d_f64(b)?, extract_1d_f64(c)?, extract_1d_f64(d)?);
            if let Some(ref cm) = colormap { self.sci_validate_colormap(cm)?; }
        }
        cfg QuaternaryScatterConfig(cycle) [
            (azim_deg, elev_deg): f64, @color color, @1d_opt c_values,
            colormap: Option<String>, (vmin, vmax): Option<f64>, @1d_opt sizes,
            marker_size: f64, @marker marker, @color edgecolor, edgewidth: f64, alpha: f32,
            label: Option<String>, drop_lines: bool, @color drop_line_color,
            drop_line_width: f64, @line drop_line_style, drop_line_alpha: f32,
            depth_size_scale: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_quaternary_scatter(ax, &va, &vb, &vc, &vd, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_quaternary_line(
            &mut self, axes_id: usize,
            a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>, d: &Bound<'_, PyAny>,
        ) -> usize;
        pre {
            let (va, vb, vc, vd) = (extract_1d_f64(a)?, extract_1d_f64(b)?, extract_1d_f64(c)?, extract_1d_f64(d)?);
        }
        cfg QuaternaryLineConfig(cycle) [
            (azim_deg, elev_deg): f64, @color color, linewidth: f64, @line linestyle,
            @marker marker, markersize: f64, alpha: f32, label: Option<String>, zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_quaternary_line(ax, &va, &vb, &vc, &vd, &cfg, &theme).map_err(core_err) }
    }

    pub(crate) fn sci_configure_broken_axes(
        &mut self,
        axes_ids: Vec<usize>,
        segments: &Bound<'_, PyAny>,
        axis: &str,
        diagonal_slash_size: f64,
        apply_ratios: bool,
    ) -> PyResult<Vec<f64>> {
        let segs = extract_axis_segments(segments)?;
        if axes_ids.is_empty() || segs.is_empty() {
            return Err(val_err("axes_ids and segments must not be empty"));
        }
        check_same_len(axes_ids.len(), segs.len(), "axes_ids", "segments")?;
        let mut seen = HashSet::with_capacity(axes_ids.len());
        for &id in &axes_ids {
            if !seen.insert(id) {
                return Err(val_err(format!(
                    "duplicate axes_id {id} in configure_broken_axes"
                )));
            }
        }
        let is_x = match axis.trim().to_ascii_lowercase().as_str() {
            "x" | "horizontal" | "horiz" => true,
            "y" | "vertical" | "vert" => false,
            other => {
                return Err(val_err(format!(
                    "unknown broken axis direction: {other} (expected 'x' or 'y')"
                )));
            }
        };

        let theme = self.spec.effective_theme();
        let mut temp_axes: Vec<_> = axes_ids
            .iter()
            .map(|&id| Ok(self.axes_ref(id)?.clone()))
            .collect::<PyResult<_>>()?;
        if is_x {
            configure_broken_x_axes(&mut temp_axes, &segs, diagonal_slash_size, &theme);
        } else {
            configure_broken_y_axes(&mut temp_axes, &segs, diagonal_slash_size, &theme);
        }
        for (&id, updated) in axes_ids.iter().zip(temp_axes) {
            *self.axes_mut(id)? = updated;
        }
        let ratios = compute_segment_ratios(&segs);
        if apply_ratios {
            if is_x && ratios.len() == self.spec.grid.ncols {
                self.spec.grid.width_ratios = ratios.clone();
            } else if !is_x && ratios.len() == self.spec.grid.nrows {
                self.spec.grid.height_ratios = ratios.clone();
            }
        }
        Ok(ratios)
    }

    // ------------------------------------------------------------------------
    // Chemistry & Spectroscopy
    // ------------------------------------------------------------------------

    sci_cfg_fn! {
        fn sci_add_energy_diagram(
            &mut self, axes_id: usize, pathways: &Bound<'_, PyAny>,
        ) -> ();
        pre { let parsed_pathways = parse_energy_pathways(pathways, &cycle)?; }
        cfg EnergyDiagramConfig(cycle) [
            brackets: Option<&Bound<'_, PyAny>> => parse_energy_brackets(brackets)?,
            @enum(ConnectorStyle) connector_style,
            (level_width, level_linewidth, connector_linewidth): f64,
            connector_alpha: f32, smooth_samples: usize,
            (show_values, show_labels): bool, value_decimals: usize, show_sign: bool,
            units: Option<String>, @str(energy_label, energy_symbol),
            (label_fontsize, value_fontsize, bracket_fontsize): f64,
            @color bracket_color, (bracket_linewidth, bracket_head_size): f64,
            (show_zero_line, show_transition_state_dagger, show_legend, clean_axes): bool,
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_energy_diagram(ax, &parsed_pathways, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_nmr_spectrum(
            &mut self, py: Python<'_>, axes_id: usize,
            ppm: &Bound<'_, PyAny>, intensity: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (ppm_v, int_v) = (extract_1d_f64(ppm)?, extract_1d_f64(intensity)?); }
        cfg NmrSpectrumConfig(cycle, defaults) [
            @color color, linewidth: f64, (invert_x, auto_pick_peaks): bool,
            (peak_prominence, peak_min_distance_ppm): Option<f64>,
            (max_peaks, peak_label_decimals): usize, peak_label_fontsize: f64, @color peak_color,
            integrals: Option<&Bound<'_, PyAny>> => parse_nmr_integrals(integrals)?,
            integral_reference_area: Option<f64>, @color integral_color,
            (integral_linewidth, integral_y_offset_frac, integral_height_frac): f64,
            multiplets: Option<&Bound<'_, PyAny>> => parse_nmr_multiplets(multiplets)?,
            @color multiplet_color, multiplet_linewidth: f64, show_baseline: bool,
            label: Option<String>, @or_def(xlabel, ylabel), zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_nmr_spectrum(ax, &ppm_v, &int_v, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "peak_indices" => res.peak_indices,
                "peak_label_ppm" => res.peak_label_ppm,
                "integrals" => res.integrals,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_ir_spectrum(
            &mut self, py: Python<'_>, axes_id: usize,
            wavenumber_cm1: &Bound<'_, PyAny>, response: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (wn, resp) = (extract_1d_f64(wavenumber_cm1)?, extract_1d_f64(response)?); }
        cfg IrSpectrumConfig(cycle, defaults) [
            @enum(IrMode) mode, @color color, linewidth: f64,
            (invert_x, show_functional_groups): bool,
            functional_groups: Option<&Bound<'_, PyAny>> => parse_ir_bands(functional_groups, &cycle)?,
            band_alpha: f32, auto_pick_peaks: bool,
            (peak_prominence, peak_min_distance_cm1): Option<f64>,
            max_peaks: usize, peak_label_fontsize: f64, @color peak_color,
            label: Option<String>, @or_def xlabel, ylabel: Option<String>, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_ir_spectrum(ax, &wn, &resp, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "peak_indices" => res.peak_indices,
                "peak_label_cm1" => res.peak_label_cm1,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_ms_mirror(
            &mut self, py: Python<'_>, axes_id: usize,
            query_mz: &Bound<'_, PyAny>, query_int: &Bound<'_, PyAny>,
            ref_mz: &Bound<'_, PyAny>, ref_int: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre {
            let (qmz, qint, rmz, rint) = (
                extract_1d_f64(query_mz)?, extract_1d_f64(query_int)?,
                extract_1d_f64(ref_mz)?, extract_1d_f64(ref_int)?,
            );
        }
        cfg MsMirrorConfig(cycle, defaults) [
            mz_tolerance: f64,
            @color(query_matched_color, query_unmatched_color, ref_matched_color, ref_unmatched_color),
            (matched_linewidth, unmatched_linewidth): f64, unmatched_alpha: f32,
            (show_cosine_badge, show_peak_labels): bool, max_labels_per_side: usize,
            min_label_rel_intensity: f64, peak_label_decimals: usize, peak_label_fontsize: f64,
            neutral_losses: Option<&Bound<'_, PyAny>> => parse_ms_neutral_losses(neutral_losses)?,
            @color neutral_loss_color,
            @or_def(query_label, ref_label, unmatched_label, xlabel, ylabel),
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_ms_mirror(ax, &qmz, &qint, &rmz, &rint, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "cosine_similarity" => res.cosine_similarity,
                "matched_peaks" => py_dict_list!(py, res.matched_peaks, |m| {
                    "query_idx" => m.query_idx, "ref_idx" => m.ref_idx,
                    "query_mz" => m.query_mz, "ref_mz" => m.ref_mz, "mz_error" => m.mz_error,
                }),
                "n_query_peaks" => res.n_query_peaks,
                "n_ref_peaks" => res.n_ref_peaks,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_cyclic_voltammetry(
            &mut self, py: Python<'_>, axes_id: usize,
            potential: &Bound<'_, PyAny>, current: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (pot, cur) = (extract_1d_f64(potential)?, extract_1d_f64(current)?); }
        cfg CyclicVoltammetryConfig(cycle) [
            @enum(CvConvention) convention, cathodic_positive: bool,
            @color color, linewidth: f64, alpha: f32, label: Option<String>,
            n_arrows_per_sweep: usize, @1d_opt arrow_positions, arrow_size: f64,
            (annotate_peaks, show_e_half, show_zero_line, show_summary_badge): bool,
            @str(potential_unit, current_unit), reference_electrode: Option<String>,
            label_fontsize: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_cyclic_voltammetry(ax, &pot, &cur, &cfg, &theme).map_err(core_err)?;
            let peak_to_dict = |pk: Option<CvPeak>| -> PyResult<Option<Py<PyAny>>> {
                pk.map(|p| {
                    py_dict_obj!(py, {
                        "potential" => p.potential, "current" => p.current, "index" => p.index,
                    })
                })
                .transpose()
            };
            py_dict_obj!(py, {
                "anodic_peak" => peak_to_dict(res.anodic_peak)?,
                "cathodic_peak" => peak_to_dict(res.cathodic_peak)?,
                "delta_ep" => res.delta_ep, "e_half" => res.e_half,
                "peak_current_ratio" => res.peak_current_ratio,
                "arrows_emitted" => res.arrows_emitted,
                "convention" => match res.convention {
                    CvConvention::Iupac => "iupac",
                    CvConvention::Us => "us",
                },
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_nyquist(
            &mut self, py: Python<'_>, axes_id: usize,
            z_real: &Bound<'_, PyAny>, z_imag: &Bound<'_, PyAny>,
            frequencies: Option<&Bound<'_, PyAny>>,
        ) -> Py<PyAny>;
        pre {
            let (zr, zi, freqs) = (extract_1d_f64(z_real)?, extract_1d_f64(z_imag)?, opt_1d_f64(frequencies)?);
        }
        cfg NyquistConfig(cycle) [
            negate_imag: bool, @color color, (linewidth, markersize): f64,
            @marker marker, alpha: f32, label: Option<String>,
            annotate_frequencies: bool, max_frequency_labels: usize,
            frequency_decade_tolerance: f64, fit_randles: bool,
            randles_fit_max_z_real: Option<f64>, @color fit_color,
            show_fit_badge: bool, @str unit, label_fontsize: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_nyquist(ax, &zr, &zi, freqs.as_deref(), &cfg, &theme).map_err(core_err)?;
            let randles_fit = res
                .randles_fit
                .map(|rf| -> PyResult<Py<PyAny>> {
                    py_dict_obj!(py, {
                        "r_s" => rf.r_s, "r_ct" => rf.r_ct, "c_dl" => rf.c_dl,
                        "center_x" => rf.center_x, "radius" => rf.radius, "r_squared" => rf.r_squared,
                    })
                })
                .transpose()?;
            py_dict_obj!(py, {
                "frequency_callouts" => py_dict_list!(py, res.frequency_callouts, |c| {
                    "index" => c.index, "frequency_hz" => c.frequency_hz,
                    "z_real" => c.z_real, "neg_z_imag" => c.neg_z_imag, "label" => c.label,
                }),
                "randles_fit" => randles_fit,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_bode(
            &mut self, py: Python<'_>, axes_id: usize,
            frequencies: &Bound<'_, PyAny>, z_real: &Bound<'_, PyAny>,
            z_imag: &Bound<'_, PyAny>, is_phase: bool,
        ) -> Py<PyAny>;
        pre {
            let (freqs, zr, zi) = (extract_1d_f64(frequencies)?, extract_1d_f64(z_real)?, extract_1d_f64(z_imag)?);
        }
        cfg BodeConfig(cycle) [
            @color color, linewidth: f64, @marker marker, markersize: f64,
            @line linestyle, alpha: f32, label: Option<String>,
            (negate_phase, show_45deg_line, show_grid): bool,
            @str impedance_unit, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            if is_phase {
                let res = apply_bode_phase(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(core_err)?;
                py_dict_obj!(py, {
                    "frequencies" => res.frequencies, "phase_deg" => res.phase_deg,
                    "peak_phase_deg" => res.peak_phase_deg, "peak_frequency_hz" => res.peak_frequency_hz,
                })
            } else {
                let res = apply_bode_magnitude(ax, &freqs, &zr, &zi, &cfg, &theme).map_err(core_err)?;
                py_dict_obj!(py, {
                    "frequencies" => res.frequencies, "magnitudes" => res.magnitudes,
                    "min_magnitude" => res.min_magnitude, "max_magnitude" => res.max_magnitude,
                })
            }
        }
    }

    sci_cfg_fn! {
        fn sci_add_arrhenius(
            &mut self, py: Python<'_>, axes_id: usize,
            temperatures_k: &Bound<'_, PyAny>, rate_constants: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let (tk, ks) = (extract_1d_f64(temperatures_k)?, extract_1d_f64(rate_constants)?); }
        cfg ArrheniusConfig(cycle) [
            @enum(ArrheniusMode) mode, @color(color, fit_color),
            (marker_size, linewidth): f64, show_confidence_band: bool,
            confidence_level: f64, band_alpha: f32,
            (show_badge, show_top_celsius_axis): bool, @1d_opt top_celsius_ticks,
            (data_label, fit_label): Option<String>, badge_fontsize: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_arrhenius(ax, &tk, &ks, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "mode" => match res.mode {
                    ArrheniusMode::ArrheniusLn => "arrhenius_ln",
                    ArrheniusMode::ArrheniusLog10 => "arrhenius_log10",
                    ArrheniusMode::Eyring => "eyring",
                },
                "n_points" => res.n_points, "slope" => res.slope, "intercept" => res.intercept,
                "ea_kj_mol" => res.ea_kj_mol, "ea_se_kj_mol" => res.ea_se_kj_mol,
                "pre_exponential" => res.pre_exponential, "delta_h_kj_mol" => res.delta_h_kj_mol,
                "delta_s_j_mol_k" => res.delta_s_j_mol_k, "r_squared" => res.r_squared,
                "top_celsius_ticks" => py_dict_list!(py, res.top_celsius_ticks, |t| {
                    "x_position" => t.x_position, "temp_c" => t.temp_c, "label" => t.label,
                }),
            })
        }
    }

    tie_line_fn!(
        sci_add_tie_line,
        (x_alpha: f64, x_beta: f64, temperature: f64, x0: f64),
        |ax, cfg, theme| apply_tie_line(ax, x_alpha, x_beta, temperature, x0, &cfg, &theme)
    );

    tie_line_fn!(
        sci_add_ternary_tie_line,
        (alpha_comp: (f64, f64, f64), beta_comp: (f64, f64, f64), overall_comp: (f64, f64, f64)),
        |ax, cfg, theme| apply_ternary_tie_line(ax, alpha_comp, beta_comp, overall_comp, &cfg, &theme)
    );

    sci_cfg_fn! {
        fn sci_add_molecule2d(
            &mut self, axes_id: usize,
            atoms: Option<&Bound<'_, PyAny>>, bonds: Option<&Bound<'_, PyAny>>,
            preset: Option<&str>, name: Option<String>, formula: Option<String>,
        ) -> ();
        pre { let mol = parse_molecule2d(atoms, bonds, preset, name, formula)?; }
        cfg Molecule2DConfig(cycle) [
            placement: Option<&Bound<'_, PyAny>> => parse_molecule_placement(placement)?,
            @color bond_color, (bond_width, bond_offset, wedge_half_width): f64,
            dash_count: usize, (label_trim, font_size): f64, @color halo_color, halo_width: f64,
            (show_terminal_carbons, show_all_carbons, cpk_coloring, color_bonds_by_atom, show_title): bool,
            @color(box_facecolor, box_edgecolor), (box_edgewidth, padding, scale): f64,
            offset: (f64, f64), auto_configure_axes: bool, alpha: f32, zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_molecule2d(ax, &mol, &cfg, &theme).map_err(core_err) }
    }

    // ------------------------------------------------------------------------
    // Biosciences, Genomics, Phylogeny, Survival, Clinical & Structural Biology
    // ------------------------------------------------------------------------

    sci_cfg_fn! {
        fn sci_add_stat_brackets(
            &mut self, axes_id: usize, brackets: &Bound<'_, PyAny>,
        ) -> ();
        pre { let parsed = parse_stat_brackets(brackets)?; }
        cfg StatBracketConfig(cycle) [
            @color(color, text_color), linewidth: f64, @line linestyle, fontsize: f64,
            font_weight: &str => parse_font_weight(font_weight)?,
            pvalue_format: &str => PValueFormat::from_name(pvalue_format).ok_or_else(|| {
                val_err(format!("unknown pvalue_format: {pvalue_format} (expected 'stars', 'scientific', or 'both')"))
            })?,
            (tip_height_frac, tier_step_frac, base_offset_frac, text_offset_frac, top_headroom_frac): f64,
            hide_ns: bool, alpha: f64, auto_expand_ylim: bool, y_base: Option<f64>, zorder: i32,
        ]
        |ax, cfg, theme| { apply_stat_brackets(ax, &parsed, &cfg, &theme); Ok(()) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sci_add_dendrogram(
        &mut self,
        axes_id: usize,
        layout_or_data: &Bound<'_, PyAny>,
        orientation: &str,
        color: Option<&str>,
        linewidth: f64,
        metric: &str,
        method: &str,
    ) -> PyResult<Vec<usize>> {
        let layout = if let Ok(dict) = layout_or_data.cast::<PyDict>() {
            DendrogramLayout {
                leaf_order: dict_req!(
                    dict,
                    "leaf_order",
                    "dendrogram layout dict needs 'leaf_order'"
                ),
                segments: dict_req!(dict, "segments", "dendrogram layout dict needs 'segments'"),
                max_height: dict_req!(
                    dict,
                    "max_height",
                    "dendrogram layout dict needs 'max_height'"
                ),
            }
        } else {
            let (flat, n_rows, n_cols) = extract_2d_f64(layout_or_data)?;
            hierarchical_cluster(
                &flat,
                n_rows,
                n_cols,
                DistanceMetric::from_name(metric).map_err(core_err)?,
                LinkageMethod::from_name(method).map_err(core_err)?,
            )
            .map_err(core_err)?
        };
        let orient = DendrogramOrientation::from_name(orientation).map_err(core_err)?;
        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let col = opt_color(color, &cycle)?;
        let order = layout.leaf_order.clone();
        apply_dendrogram(
            self.axes_mut(axes_id)?,
            &layout,
            orient,
            col,
            linewidth,
            &theme,
        );
        Ok(order)
    }

    sci_cfg_fn! {
        fn sci_add_kaplan_meier(
            &mut self, py: Python<'_>, axes_id: usize, groups: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let parsed_groups = parse_km_groups(groups, &cycle)?; }
        cfg KmConfig(cycle) [
            alpha_ci: f64, show_ci: bool, ci_alpha: f32, show_censors: bool, censor_size: f64,
            (show_median, show_pvalue): bool, (linewidth, fontsize): f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let summary = apply_kaplan_meier(ax, &parsed_groups, &cfg, &theme).map_err(core_err)?;
            let py_curves = PyList::empty(py);
            for c in &summary.curves {
                py_curves.append(km_curve_to_pydict(py, c)?)?;
            }
            let group_colors: Vec<String> = summary.group_colors.iter().map(|c| c.to_hex()).collect();
            py_dict_obj!(py, {
                "curves" => py_curves,
                "log_rank_chi2" => summary.log_rank_chi2,
                "log_rank_pvalue" => summary.log_rank_pvalue,
                "group_colors" => group_colors,
            })
        }
    }

    pub(crate) fn sci_add_risk_table(
        &mut self,
        axes_id: usize,
        group_names: Vec<String>,
        eval_times: &Bound<'_, PyAny>,
        counts: Vec<Vec<usize>>,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        let et = extract_1d_f64(eval_times)?;
        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let cols = opt_color_vec(colors, &cycle)?.unwrap_or_default();
        apply_risk_table(
            self.axes_mut(axes_id)?,
            &group_names,
            &et,
            &counts,
            &cols,
            &theme,
        );
        Ok(())
    }

    sci_cfg_fn! {
        fn sci_add_dose_response(
            &mut self, py: Python<'_>, axes_id: usize, curves: &Bound<'_, PyAny>,
        ) -> Vec<Py<PyAny>>;
        pre { let parsed = parse_dose_curves(curves, &cycle)?; }
        cfg DoseResponseConfig(cycle) [
            curve_points: usize,
            (show_replicates, show_errorbars, use_sem, show_ic50_lines, show_ic50_badge): bool,
            dose_unit: Option<String>,
            (linewidth, replicate_size, mean_marker_size, capsize, fontsize): f64,
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let fits = apply_dose_response(ax, &parsed, &cfg, &theme).map_err(core_err)?;
            fits.iter().map(|fit| hill_fit_to_pydict(py, fit)).collect()
        }
    }

    sci_cfg_fn! {
        fn sci_add_manhattan(
            &mut self, axes_id: usize, chroms: Vec<String>,
            positions: &Bound<'_, PyAny>, pvalues: &Bound<'_, PyAny>, labels: Option<Vec<String>>,
        ) -> ();
        pre { let (pos, pvals) = (extract_1d_f64(positions)?, extract_1d_f64(pvalues)?); }
        cfg ManhattanConfig(cycle) [
            chrom_order: Option<Vec<String>>, chrom_gap: Option<f64>,
            (chrom_gap_frac, min_p_clamp): f64, max_neg_log10_p: Option<f64>,
            genome_wide_p: f64, suggestive_p: Option<f64>, show_thresholds: bool,
            @colors_empty colors, highlight_significant: bool, @color highlight_color,
            (marker_size, sig_marker_size): f64, alpha: f32, top_n_labels: usize,
            label_p_thresh: Option<f64>, (clump_window_frac, label_fontsize, tick_rotation_x): f64,
        ]
        |ax, cfg, theme| {
            let (chrom_refs, lbl_refs) = (str_refs(&chroms), opt_str_refs(&labels));
            apply_manhattan(ax, &chrom_refs, &pos, &pvals, lbl_refs.as_deref(), &cfg, &theme)
                .map_err(core_err)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sci_add_miami(
        &mut self,
        axes_id: usize,
        chroms_top: Vec<String>,
        pos_top: &Bound<'_, PyAny>,
        p_top: &Bound<'_, PyAny>,
        chroms_bottom: Vec<String>,
        pos_bottom: &Bound<'_, PyAny>,
        p_bottom: &Bound<'_, PyAny>,
        labels_top: Option<Vec<String>>,
        labels_bottom: Option<Vec<String>>,
        chrom_order: Option<Vec<String>>,
        chrom_gap: Option<f64>,
        chrom_gap_frac: f64,
        min_p_clamp: f64,
        max_neg_log10_p: Option<f64>,
        genome_wide_p: f64,
        suggestive_p: Option<f64>,
        show_thresholds: bool,
        top_colors: Option<Vec<String>>,
        bottom_colors: Option<Vec<String>>,
        highlight_significant: bool,
        top_highlight_color: Option<&str>,
        bottom_highlight_color: Option<&str>,
        top_label: Option<String>,
        bottom_label: Option<String>,
        marker_size: f64,
        sig_marker_size: f64,
        alpha: f32,
        top_n_labels: usize,
        label_p_thresh: Option<f64>,
        clump_window_frac: f64,
        label_fontsize: f64,
        tick_rotation_x: f64,
    ) -> PyResult<()> {
        let (pt, pvt, pb, pvb) = (
            extract_1d_f64(pos_top)?,
            extract_1d_f64(p_top)?,
            extract_1d_f64(pos_bottom)?,
            extract_1d_f64(p_bottom)?,
        );
        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let cfg = MiamiConfig {
            base: ManhattanConfig {
                chrom_order,
                chrom_gap,
                chrom_gap_frac,
                min_p_clamp,
                max_neg_log10_p,
                genome_wide_p,
                suggestive_p,
                show_thresholds,
                colors: Vec::new(),
                highlight_significant,
                highlight_color: None,
                marker_size,
                sig_marker_size,
                alpha,
                top_n_labels,
                label_p_thresh,
                clump_window_frac,
                label_fontsize,
                tick_rotation_x,
            },
            top_colors: opt_color_vec(top_colors, &cycle)?.unwrap_or_default(),
            bottom_colors: opt_color_vec(bottom_colors, &cycle)?.unwrap_or_default(),
            top_highlight_color: opt_color(top_highlight_color, &cycle)?,
            bottom_highlight_color: opt_color(bottom_highlight_color, &cycle)?,
            top_label,
            bottom_label,
        };
        let (ct_refs, cb_refs) = (str_refs(&chroms_top), str_refs(&chroms_bottom));
        let (lt_refs, lb_refs) = (opt_str_refs(&labels_top), opt_str_refs(&labels_bottom));
        apply_miami(
            self.axes_mut(axes_id)?,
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
        .map_err(core_err)
    }

    sci_cfg_fn! {
        fn sci_add_scrna_dotplot(
            &mut self, axes_id: usize, groups: Vec<String>, genes: Vec<String>,
            pct_expressed: &Bound<'_, PyAny>, mean_expr: &Bound<'_, PyAny>,
        ) -> ();
        pre {
            let (pct, mean) = (extract_1d_or_2d_flat_f64(pct_expressed)?, extract_1d_or_2d_flat_f64(mean_expr)?);
            self.sci_validate_colormap(colormap)?;
        }
        cfg ScRnaDotPlotConfig(cycle) [
            @str colormap,
            color_norm: Option<&Bound<'_, PyAny>> => color_norm
                .filter(|o| !o.is_none())
                .map(parse_color_norm)
                .transpose()?
                .unwrap_or(plotato_core::ColorNorm::Linear),
            (vmin, vmax): Option<f64>, (min_dot_size, max_dot_size, min_pct_threshold): f64,
            @color edgecolor, edgewidth: f64, alpha: f32, show_grid: bool,
            gene_label_rotation: f64, label: Option<String>,
        ]
        |ax, cfg, theme| {
            let (g_refs, gene_refs) = (str_refs(&groups), str_refs(&genes));
            apply_scrna_dotplot(ax, &g_refs, &gene_refs, &pct, &mean, &cfg, &theme).map_err(core_err)
        }
    }

    sci_cfg_fn! {
        fn sci_add_upset_panels(
            &mut self, py: Python<'_>, bars_axes_id: usize, matrix_axes_id: usize,
            set_names: Vec<String>, masks: Option<&Bound<'_, PyAny>>,
            sets: Option<&Bound<'_, PyAny>>, set_sizes_axes_id: Option<usize>,
        ) -> Py<PyAny>;
        pre {
            let _ = self.axes_ref(matrix_axes_id)?;
            if let Some(sid) = set_sizes_axes_id { let _ = self.axes_ref(sid)?; }
        }
        cfg UpSetConfig(cycle) [
            sort_by: &str => parse_upset_sort_by(sort_by)?,
            (min_count, min_degree): usize, max_intersections: Option<usize>,
            @color(bar_color, set_size_color, active_dot_color, inactive_dot_color, stripe_color),
            stripe_alpha: f32, (dot_size, connector_linewidth, bar_width): f64,
            show_counts: bool, count_fontsize: f64,
            (invert_set_size_x, show_set_labels_on_matrix, show_set_labels_on_bars): bool,
        ]
        |cfg, theme| {
            let data = build_upset_data(&set_names, masks, sets, &cfg)?;
            apply_upset_bars(self.axes_mut(bars_axes_id)?, &data, &cfg, &theme).map_err(core_err)?;
            apply_upset_matrix(self.axes_mut(matrix_axes_id)?, &data, &cfg, &theme).map_err(core_err)?;
            if let Some(sid) = set_sizes_axes_id {
                apply_upset_set_sizes(self.axes_mut(sid)?, &data, &cfg, &theme).map_err(core_err)?;
            }
            upset_data_to_pydict(py, &data)
        }
    }

    sci_cfg_fn! {
        fn sci_add_gene_track(
            &mut self, axes_id: usize, gene_name: &str, exons: &Bound<'_, PyAny>, strand: &str,
            coverage_positions: Option<&Bound<'_, PyAny>>,
            coverage_depth: Option<&Bound<'_, PyAny>>,
            junctions: Option<&Bound<'_, PyAny>>,
        ) -> ();
        pre {
            let gene = GeneModel {
                name: gene_name.to_string(),
                strand: Strand::from_name(strand).map_err(core_err)?,
                exons: parse_exons(exons)?,
            };
            let coverage = match (
                coverage_positions.filter(|o| !o.is_none()),
                coverage_depth.filter(|o| !o.is_none()),
            ) {
                (Some(p), Some(d)) => Some(CoverageTrack {
                    positions: extract_1d_f64(p)?,
                    depth: extract_1d_f64(d)?,
                }),
                (None, None) => None,
                _ => return Err(val_err("coverage_positions and coverage_depth must both be provided together")),
            };
            let parsed_junctions = parse_splice_junctions(junctions)?;
        }
        cfg GeneTrackConfig(cycle) [
            @color(exon_color, utr_color, intron_color, coverage_color), coverage_alpha: f32,
            @color junction_color, junction_alpha: f32, min_junction_reads: usize,
            (min_arc_linewidth, max_arc_linewidth): f64, arc_samples: usize,
            chevron_spacing_frac: f64, (show_junction_labels, show_gene_name): bool, label_fontsize: f64,
        ]
        |ax, cfg, theme| {
            apply_gene_track(ax, &gene, coverage.as_ref(), &parsed_junctions, &cfg, &theme).map_err(core_err)
        }
    }

    sci_cfg_fn! {
        fn sci_add_seqlogo(&mut self, axes_id: usize, pwm: &Bound<'_, PyAny>) -> ();
        pre {
            let alpha_enum = parse_seq_alphabet(alphabet)?;
            let k = alpha_enum.len();
            let (flat, n_positions) = if let Ok((data, nrows, ncols)) = extract_2d_f64(pwm) {
                if ncols != k {
                    return Err(val_err(format!("PWM has {ncols} columns but alphabet has {k} symbols")));
                }
                (data, nrows)
            } else {
                let data = extract_1d_f64(pwm)?;
                if k == 0 || !data.len().is_multiple_of(k) {
                    return Err(val_err(format!(
                        "1D PWM length ({}) is not a multiple of alphabet size ({k})", data.len()
                    )));
                }
                let npos = data.len() / k;
                (data, npos)
            };
        }
        cfg SeqLogoConfig(cycle) [
            alphabet: Option<&Bound<'_, PyAny>> => alpha_enum,
            column_width: f64, start_position: i64, position_labels: Option<Vec<String>>,
            sample_size: Option<usize>, min_letter_height: f64,
            custom_colors: Option<HashMap<String, String>> => custom_colors
                .map(|map| {
                    map.into_iter()
                        .map(|(sym, col_str)| {
                            Ok((
                                parse_single_char(&sym, "custom_colors key")?,
                                parse_color_spec(&col_str, Some(&cycle))?,
                            ))
                        })
                        .collect::<PyResult<HashMap<_, _>>>()
                })
                .transpose()?,
            alpha: f32, show_grid: bool,
        ]
        |ax, cfg, theme| { apply_seqlogo(ax, &flat, n_positions, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_phylo_tree(
            &mut self, axes_id: usize, newick: &str,
        ) -> Vec<(String, f64, f64)>;
        pre { let tree = parse_newick(newick).map_err(core_err)?; }
        cfg PhyloConfig(cycle) [
            @enum(PhyloLayoutKind) layout, (ladderize, use_branch_lengths): bool,
            @color branch_color, branch_width: f64, show_tip_labels: bool, tip_fontsize: f64,
            @color tip_color, show_support: bool, (min_support, support_fontsize): f64,
            @color support_color,
            clade_highlights: Option<&Bound<'_, PyAny>> => parse_clade_highlights(clade_highlights, &cycle)?,
            highlight_alpha: f32, (align_tip_labels, show_scale_bar): bool,
            (circular_start_deg, circular_span_deg, circular_inner_radius): f64, zorder: i32,
        ]
        |ax, cfg, theme| { apply_phylo_tree(ax, &tree, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_waterfall(
            &mut self, py: Python<'_>, axes_id: usize,
            patient_ids: Vec<String>, change_pct: &Bound<'_, PyAny>,
            responses: Option<Vec<Option<String>>>,
        ) -> Py<PyAny>;
        pre {
            let pcts = extract_1d_f64(change_pct)?;
            check_same_len(patient_ids.len(), pcts.len(), "patient_ids", "change_pct")?;
            if let Some(ref resps) = responses {
                check_same_len(resps.len(), pcts.len(), "responses", "change_pct")?;
            }
            let entries: Vec<WaterfallEntry> = (0..pcts.len())
                .map(|i| {
                    let response = responses
                        .as_ref()
                        .and_then(|r| r[i].as_deref())
                        .map(|s| RecistResponse::from_name(s).map_err(core_err))
                        .transpose()?;
                    Ok(WaterfallEntry { patient_id: patient_ids[i].clone(), change_pct: pcts[i], response })
                })
                .collect::<PyResult<_>>()?;
        }
        cfg WaterfallConfig(cycle) [
            sort_descending: bool, bar_width: f64, alpha: f32, @color edgecolor,
            (edgewidth, pd_threshold, pr_threshold): f64,
            (show_thresholds, show_zero_line, show_threshold_labels): bool,
            show_patient_labels: Option<bool>, show_legend: bool, clamp_pct: Option<(f64, f64)>,
            @color(cr_color, pr_color, sd_color, pd_color), zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let l = apply_waterfall(ax, &entries, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "sorted_indices" => l.sorted_indices, "cr_count" => l.cr_count,
                "pr_count" => l.pr_count, "sd_count" => l.sd_count, "pd_count" => l.pd_count,
                "orr_pct" => l.orr_pct, "dcr_pct" => l.dcr_pct,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_swimmer(
            &mut self, py: Python<'_>, axes_id: usize, patients: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let parsed_patients = parse_swimmer_patients(patients)?; }
        cfg SwimmerConfig(cycle) [
            sort_by_duration: bool, bar_height: f64, alpha: f32,
            (edgewidth, marker_size, arrow_length_frac, arrow_head_length, arrow_head_width): f64,
            @colors cohort_colors, (show_patient_labels, show_legend): bool,
            @str time_unit, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let l = apply_swimmer(ax, &parsed_patients, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "sorted_indices" => l.sorted_indices, "cohorts" => l.cohorts,
                "ongoing_count" => l.ongoing_count, "max_end_time" => l.max_end_time,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_oncoprint(
            &mut self, py: Python<'_>, axes_id: usize,
            gene_names: Vec<String>, sample_names: Vec<String>, alterations: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre { let parsed_alts = parse_oncoprint_alterations(alterations)?; }
        cfg OncoPrintConfig(cycle) [
            (sort_genes_by_freq, sort_samples_memo): bool,
            (col_gap, row_gap, mutation_height_frac): f64,
            @color background_color, show_frequency_labels: bool, frequency_fontsize: f64,
            (show_sample_labels, show_legend): bool,
            custom_colors: Option<HashMap<String, String>> => {
                let mut custom_map = BTreeMap::new();
                if let Some(map) = custom_colors {
                    for (k, v) in map {
                        custom_map.insert(
                            AlterationKind::from_name(&k).map_err(core_err)?,
                            parse_color_spec(&v, Some(&cycle))?,
                        );
                    }
                }
                custom_map
            },
        ]
        |ax, cfg, theme| {
            let (g_refs, s_refs) = (str_refs(&gene_names), str_refs(&sample_names));
            let l = apply_oncoprint(ax, &g_refs, &s_refs, &parsed_alts, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "gene_order" => l.gene_order, "sample_order" => l.sample_order,
                "gene_frequencies" => l.gene_frequencies,
                "altered_sample_fraction" => l.altered_sample_fraction,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_ramachandran(
            &mut self, py: Python<'_>, axes_id: usize,
            phi: &Bound<'_, PyAny>, psi: &Bound<'_, PyAny>, labels: Option<Vec<Option<String>>>,
        ) -> Py<PyAny>;
        pre {
            let (phis, psis) = (extract_1d_f64(phi)?, extract_1d_f64(psi)?);
            check_same_len(phis.len(), psis.len(), "phi", "psi")?;
            if let Some(ref lbls) = labels { check_same_len(lbls.len(), phis.len(), "labels", "phi")?; }
            let residues: Vec<RamachandranResidue> = (0..phis.len())
                .map(|i| RamachandranResidue {
                    phi: phis[i], psi: psis[i], label: labels.as_ref().and_then(|l| l[i].clone()),
                })
                .collect();
        }
        cfg RamachandranConfig(cycle) [
            @color favored_region_color, favored_region_alpha: f32,
            @color allowed_region_color, allowed_region_alpha: f32,
            @color(favored_point_color, allowed_point_color, outlier_point_color),
            (marker_size, outlier_marker_size): f64, point_alpha: f32,
            (show_crosshairs, show_region_labels, label_outliers, show_legend): bool,
            zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let l = apply_ramachandran(ax, &residues, &cfg, &theme).map_err(core_err)?;
            let classes: Vec<Option<&'static str>> = l
                .classifications
                .iter()
                .map(|c| {
                    c.map(|k| match k {
                        RamachandranClass::Favored => "favored",
                        RamachandranClass::Allowed => "allowed",
                        RamachandranClass::Outlier => "outlier",
                    })
                })
                .collect();
            py_dict_obj!(py, {
                "favored_count" => l.favored_count, "allowed_count" => l.allowed_count,
                "outlier_count" => l.outlier_count, "total_valid" => l.total_valid,
                "favored_pct" => l.favored_pct, "allowed_pct" => l.allowed_pct,
                "outlier_pct" => l.outlier_pct, "classifications" => classes,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_circos_ideogram(
            &mut self, py: Python<'_>, axes_id: usize,
            chromosomes: &Bound<'_, PyAny>, tracks: Option<&Bound<'_, PyAny>>,
            ribbons: Option<&Bound<'_, PyAny>>,
        ) -> Py<PyAny>;
        pre {
            let parsed_chroms = parse_circos_chroms(chromosomes, &cycle)?;
            let parsed_tracks = parse_circos_tracks(tracks, &cycle)?;
            let parsed_ribbons = parse_circos_ribbons(ribbons, &cycle)?;
        }
        cfg CircosConfig(cycle) [
            (ideogram_r_inner, ideogram_r_outer, gap_deg, start_angle_deg): f64,
            ribbon_radius: Option<f64>, bezier_tension: f64, ribbon_alpha: f32,
            bezier_steps: usize, tick_step: Option<f64>,
            (show_ticks, show_labels): bool, (label_fontsize, tick_fontsize): f64,
        ]
        |ax, cfg, theme| {
            let l = apply_circos_ideogram(ax, &parsed_chroms, &parsed_tracks, &parsed_ribbons, &cfg, &theme)
                .map_err(core_err)?;
            py_dict_obj!(py, {
                "arcs" => py_dict_list!(py, l.arcs, |arc| {
                    "chrom_idx" => arc.chrom_idx, "name" => arc.name, "length" => arc.length,
                    "theta_start" => arc.theta_start, "theta_end" => arc.theta_end,
                }),
                "ribbon_count" => l.ribbon_count,
                "track_point_count" => l.track_point_count,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_cytometry_gate(
            &mut self, py: Python<'_>, axes_id: usize,
            x: &Bound<'_, PyAny>, y: &Bound<'_, PyAny>, gate_polygon: &Bound<'_, PyAny>,
        ) -> Py<PyAny>;
        pre {
            let (xs, ys, poly) = (extract_1d_f64(x)?, extract_1d_f64(y)?, extract_points_2d(gate_polygon)?);
            let mode = parse_cytometry_plot_mode(plot_mode)?;
            if matches!(mode, CytometryPlotMode::HexBin) { self.sci_validate_colormap(hexbin_colormap)?; }
        }
        cfg CytometryGateConfig(cycle) [
            gate_name: Option<String>,
            plot_mode: &str => mode,
            x_logicle: Option<&Bound<'_, PyAny>> => parse_logicle_params_obj(x_logicle)?,
            y_logicle: Option<&Bound<'_, PyAny>> => parse_logicle_params_obj(y_logicle)?,
            transform_gate_vertices: bool, @color(gate_edgecolor, gate_facecolor),
            gate_fill_alpha: f32, gate_linewidth: f64, @line gate_linestyle,
            @color(gated_color, ungated_color), marker_size: f64, point_alpha: f32,
            hexbin_gridsize: usize, @str hexbin_colormap, show_counts: bool,
            label_fontsize: f64, show_legend: bool, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let res = apply_cytometry_gate(ax, &xs, &ys, &poly, &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "total_events" => res.total_events, "gated_events" => res.gated_events,
                "gated_pct" => res.gated_pct, "centroid" => (res.centroid[0], res.centroid[1]),
                "inside_mask" => res.inside_mask,
            })
        }
    }

    pub(crate) fn sci_apply_journal_preset(
        &mut self,
        name: &str,
        columns: f64,
        aspect: Option<f64>,
    ) -> PyResult<(f64, f64, f64)> {
        let preset = JournalPreset::from_name(name).ok_or_else(|| {
            val_err(format!(
                "unknown journal preset {name:?}; available: {}",
                JournalPreset::available_names().join(", ")
            ))
        })?;
        let sum_wr: f64 = if self.spec.grid.width_ratios.is_empty() {
            self.spec.grid.ncols.max(1) as f64
        } else {
            self.spec
                .grid
                .width_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let sum_hr: f64 = if self.spec.grid.height_ratios.is_empty() {
            self.spec.grid.nrows.max(1) as f64
        } else {
            self.spec
                .grid
                .height_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let (_, width_in, height_in) = preset
            .validate_dimensions(columns, aspect, sum_hr / sum_wr)
            .map_err(val_err)?;
        let theme = preset.to_theme();
        self.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        self.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        self.spec.theme = theme;
        self.spec.dpi = preset.dpi;
        self.spec.size_in = Some((width_in, height_in));
        Ok((width_in, height_in, preset.dpi))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sci_add_adjusted_labels(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        labels: Vec<String>,
        obstacles: Option<&Bound<'_, PyAny>>,
        pad_pt: f64,
        point_pad_pt: f64,
        max_iter: usize,
        repel_force: f64,
        pull_force: f64,
        min_arrow_len_pt: f64,
        draw_arrows: bool,
        arrow_color: Option<&str>,
        arrow_width: f64,
        text_color: Option<&str>,
        font_size: Option<f64>,
        bold: bool,
        clamp_to_box: bool,
    ) -> PyResult<Py<PyAny>> {
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        if xs.len() != ys.len() || xs.len() != labels.len() {
            return Err(val_err(format!(
                "adjust_text: x ({}), y ({}), and labels ({}) must have identical lengths",
                xs.len(),
                ys.len(),
                labels.len()
            )));
        }
        let obs_pts: Vec<(f64, f64)> = if let Some(obs_obj) = obstacles {
            extract_points_2d(obs_obj)?
                .into_iter()
                .map(|p| (p[0], p[1]))
                .collect()
        } else {
            Vec::new()
        };

        let (theme, cycle) = self.sci_theme_and_cycle(axes_id)?;
        let parsed_arrow_color = arrow_color
            .map(|s| parse_color_spec(s, Some(&cycle)))
            .transpose()?;
        let parsed_text_color = text_color
            .map(|s| parse_color_spec(s, Some(&cycle)))
            .transpose()?;
        let eff_fs = font_size
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(theme.font_size);

        let inputs: Vec<LabelPlacementInput> = xs
            .into_iter()
            .zip(ys)
            .zip(labels)
            .map(|((xv, yv), txt)| LabelPlacementInput {
                x: xv,
                y: yv,
                text: txt,
                font_size: Some(eff_fs),
            })
            .collect();

        let cfg = LabelPlacementConfig {
            pad_pt,
            point_pad_pt,
            max_iter,
            repel_force,
            pull_force,
            min_arrow_len_pt,
            draw_arrows,
            arrow_color: parsed_arrow_color,
            arrow_width,
            text_color: parsed_text_color,
            font_size: eff_fs,
            bold,
            clamp_to_box,
        };

        let layout_geom = solve_layout(&self.spec)
            .ok()
            .and_then(|layout| find_axes_layout_geom_py(&layout.axes, axes_id));

        let fallback_size = self
            .spec
            .size_in
            .map(|(w, h)| ((w * 72.0 * 0.78).max(72.0), (h * 72.0 * 0.75).max(72.0)))
            .unwrap_or((240.0, 180.0));

        let ax = self.axes_mut(axes_id)?;
        let placed = if let Some((pb, xb, yb)) = layout_geom
            && pb.width > 1.0
            && pb.height > 1.0
        {
            apply_adjust_text_with_bounds(ax, &inputs, &obs_pts, xb, yb, pb.width, pb.height, &cfg)
        } else {
            apply_adjust_text(
                ax,
                &inputs,
                &obs_pts,
                fallback_size.0,
                fallback_size.1,
                &cfg,
            )
        };

        Ok(py_dict_list!(py, placed, |p| {
            "anchor_x" => p.anchor_x,
            "anchor_y" => p.anchor_y,
            "label_x" => p.label_x,
            "label_y" => p.label_y,
            "text" => p.text,
            "displaced_pt" => p.displaced_pt,
            "needs_arrow" => p.needs_arrow,
        })
        .into_any()
        .unbind())
    }
}

fn find_axes_layout_geom_py(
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
                find_axes_layout_geom_py(std::slice::from_ref(panel.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
        for inset in &al.insets {
            if let Some(found) =
                find_axes_layout_geom_py(std::slice::from_ref(inset.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
    }
    None
}
