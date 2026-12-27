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

#[macro_use]
mod macros;

mod biology;
mod chemistry;
mod layout;
mod projections;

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
    let dist_metric = DistanceMetric::from_name(metric).map_err(core_err)?;
    let linkage = LinkageMethod::from_name(method).map_err(core_err)?;
    let layout = py
        .detach(|| hierarchical_cluster(&flat, n_rows, n_cols, dist_metric, linkage))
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
}
