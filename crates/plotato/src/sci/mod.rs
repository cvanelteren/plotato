//! Ergonomic native Rust wrappers for Plotato scientific projections,
//! chemistry & spectroscopy, and biosciences primitives.

mod bio_genomics;
mod bio_stats;
mod chem_clinical;
mod projections;

use std::collections::HashSet;

use plotato_core::{
    AxesProjection, AxesSpec, CoreError, DatashadeConfig, DatashadeResult, GeoProjection,
    GeoRasterConfig, GeoRasterExtent, LabelPlacementConfig, LabelPlacementInput, PlacedLabel,
    ScaleKind, apply_adjust_text, apply_adjust_text_with_bounds, apply_datashade_categorical,
    apply_datashade_lines, apply_datashade_points, apply_geo_raster,
};
use plotato_layout::{AxesLayout, Rect, solve_layout};
use plotato_style::{Color, JournalPreset, parse_color_with_cycle};

use crate::{AxesHandle, Figure, PlotatoError};

pub use plotato_core::bio::*;
pub use plotato_core::chem::{
    ArrheniusConfig, ArrheniusMode, ArrheniusResult, Atom2D, BOLTZMANN_KB, BodeConfig, BodeData,
    BodeMagnitudeResult, BodePhaseResult, Bond2D, BondOrder, ConnectorStyle, CvConvention, CvPeak,
    CyclicVoltammetryConfig, CyclicVoltammetryResult, EnergyBracket, EnergyDiagramConfig,
    EnergyPathway, EnergyState, FrequencyCallout, GAS_CONSTANT_R, IrBandRegion, IrMode,
    IrSpectrumConfig, IrSpectrumResult, LeverRuleResult, Molecule2D, Molecule2DConfig,
    MoleculePlacement, MsMirrorConfig, MsMirrorResult, MsNeutralLoss, MsPeakMatch,
    NmrIntegralRegion, NmrMultipletTree, NmrSpectrumConfig, NmrSpectrumResult, NyquistConfig,
    NyquistResult, PLANCK_H, RandlesFit, TieLineConfig, apply_arrhenius, apply_bode_magnitude,
    apply_bode_phase, apply_cyclic_voltammetry, apply_energy_diagram, apply_ir_spectrum,
    apply_molecule2d, apply_ms_mirror, apply_nmr_spectrum, apply_nyquist, apply_ternary_tie_line,
    apply_tie_line, compute_arrhenius_celsius_ticks, compute_bode_data, compute_lever_rule,
    compute_ternary_lever_rule, cpk_color, deconflict_label_positions,
    default_ir_functional_groups, fit_randles_semicircle, format_frequency_hz, hermite_connector,
    match_ms_peaks, ms_cosine_similarity, pick_peaks, student_t_critical,
};
pub use plotato_core::sci_proj::{
    AxisSegment, CP_D, DEFAULT_AZIM_DEG, DEFAULT_ELEV_DEG, DEFAULT_REACTANCE_ARCS,
    DEFAULT_RESISTANCE_CIRCLES, EPSILON, HorocycleSpec, HyperbolicTiling, IpfTriangleConfig, KAPPA,
    LV0, P0_HPA, PoincareConfig, PoincareGeodesicConfig, PoincareNodesConfig, QuaternaryConfig,
    QuaternaryLineConfig, QuaternaryScatterConfig, RD, SkewTConfig, SkewTSoundingConfig,
    SkewTSoundingSummary, SmithConfig, SmithFreqMarker, SmithImpedanceConfig, StereonetConfig,
    StereonetKind, StereonetPlanesConfig, StereonetPolesConfig, TET_APEX_Z, TET_BASE_Z,
    TET_CIRCUMRADIUS, TET_EDGES, TET_FACES, TET_HEIGHT, TET_VERTICES, apply_ipf_triangle,
    apply_poincare_geodesics, apply_poincare_grid, apply_poincare_nodes, apply_quaternary_frame,
    apply_quaternary_line, apply_quaternary_scatter, apply_skewt_grid, apply_skewt_sounding,
    apply_smith_grid, apply_smith_impedance, apply_stereonet_grid, apply_stereonet_plane_poles,
    apply_stereonet_planes, apply_stereonet_poles, apply_stereonet_small_circle,
    barycentric4_to_3d, cartesian3d_to_barycentric4, classify_tet_edges, compute_segment_ratios,
    configure_broken_x_axes, configure_broken_y_axes, dewpoint_from_vapor_pressure_c,
    dry_adiabat_temp_c, gamma_radius_from_vswr, gamma_to_z, geodesic_circle, geodesic_points,
    horocycle_points, hyperbolic_distance, hyperbolic_tiling_edges, inv_skew_x, ipf_cubic_color,
    ipf_triangle_boundary, lcl, mixing_ratio_temp_c, mobius_inverse_translate, mobius_translate,
    moist_adiabat_profile, parcel_profile, plunge_trend_to_unit_vec, pole_to_plane,
    potential_temp_c, project_ipf_direction, project_plunge_trend, project_strike_dip_plane,
    project_tet_3d, reduce_cubic_direction, saturation_vapor_pressure_hpa, skew_x, small_circle,
    split_xy_into_segments, vswr_from_gamma, y_to_gamma, z_to_gamma,
};
pub use plotato_core::{bio, chem, sci_proj};
pub use plotato_style::{expand_mhchem_in_text, format_chem_formula};

/// Return all 51 canonical built-in geographic projection names supported by
/// [`GeoProjection::from_name`] and [`AxesHandle::geo_named`].
///
/// # Examples
/// ```
/// use plotato::builtin_geo_projections;
///
/// let names = builtin_geo_projections();
/// assert!(names.contains(&"robinson"));
/// assert!(names.contains(&"natural_earth"));
/// assert!(names.len() >= 50);
/// ```
pub fn builtin_geo_projections() -> &'static [&'static str] {
    GeoProjection::builtin_names()
}

/// Return all 8 canonical publication journal preset names supported by
/// [`JournalPreset::from_name`] and [`Figure::journal_preset`].
///
/// # Examples
/// ```
/// use plotato::available_journals;
///
/// let journals = available_journals();
/// assert!(journals.contains(&"nature"));
/// assert!(journals.contains(&"science"));
/// assert!(journals.len() >= 8);
/// ```
pub fn available_journals() -> &'static [&'static str] {
    JournalPreset::available_names()
}

type AxesLayoutGeom = (Rect, (f64, f64), (f64, f64));

fn find_axes_layout_geometry(axes: &[AxesLayout], target_id: usize) -> Option<AxesLayoutGeom> {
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
                find_axes_layout_geometry(std::slice::from_ref(panel.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
        for inset in &al.insets {
            if let Some(found) =
                find_axes_layout_geometry(std::slice::from_ref(inset.axes.as_ref()), target_id)
            {
                return Some(found);
            }
        }
    }
    None
}

fn configure_broken_axes_impl(
    fig: &mut Figure,
    axes_ids: &[usize],
    segments: &[AxisSegment],
    is_x: bool,
    diagonal_slash_size: f64,
    apply_ratios: bool,
) -> Result<Vec<f64>, PlotatoError> {
    if axes_ids.is_empty() || segments.is_empty() {
        return Err(CoreError::InvalidSpec(
            "broken axes require non-empty axes_ids and segments".to_string(),
        )
        .into());
    }
    if axes_ids.len() != segments.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "axes_ids length ({}) != segments length ({})",
            axes_ids.len(),
            segments.len()
        ))
        .into());
    }
    let mut seen = HashSet::with_capacity(axes_ids.len());
    for &id in axes_ids {
        if !seen.insert(id) {
            return Err(CoreError::InvalidSpec(format!(
                "duplicate axes id {id} in broken axis configuration"
            ))
            .into());
        }
        if fig.spec().axes_ref(id).is_none() {
            return Err(PlotatoError::InvalidAxes(id));
        }
    }

    let theme = fig.spec().effective_theme();
    let mut temp_axes = Vec::with_capacity(axes_ids.len());
    for &id in axes_ids {
        let ax = fig
            .spec()
            .axes_ref(id)
            .ok_or(PlotatoError::InvalidAxes(id))?;
        temp_axes.push(ax.clone());
    }

    if is_x {
        configure_broken_x_axes(&mut temp_axes, segments, diagonal_slash_size, &theme);
    } else {
        configure_broken_y_axes(&mut temp_axes, segments, diagonal_slash_size, &theme);
    }

    for (&id, updated) in axes_ids.iter().zip(temp_axes) {
        let slot = fig
            .spec_mut()
            .axes_mut(id)
            .ok_or(PlotatoError::InvalidAxes(id))?;
        *slot = updated;
    }

    let ratios = compute_segment_ratios(segments);
    if apply_ratios {
        if is_x && ratios.len() == fig.spec().grid.ncols {
            fig.spec_mut().grid.width_ratios = ratios.clone();
        } else if !is_x && ratios.len() == fig.spec().grid.nrows {
            fig.spec_mut().grid.height_ratios = ratios.clone();
        }
    }
    Ok(ratios)
}

impl Figure {
    /// Configure a sequence of subplot IDs (left-to-right) as a broken/split-scale X-axis
    /// and optionally apply normalized column width ratios.
    ///
    /// # Arguments
    /// - `axes_ids`: Ordered slice of subplot IDs forming the split horizontal axis left to right.
    /// - `segments`: Matching [`AxisSegment`] data ranges for each panel.
    /// - `diagonal_slash_size`: Length of diagonal axis-break slash marks in points.
    /// - `apply_ratios`: When `true`, updates `grid.width_ratios` proportionally to segment widths.
    ///
    /// # Examples
    /// ```
    /// use plotato::{AxisSegment, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// let segs = [AxisSegment::new(0.0, 12.0), AxisSegment::new(85.0, 100.0)];
    /// let ratios = fig.broken_x(&[0, 1], &segs, 8.0, true).unwrap();
    /// assert_eq!(ratios.len(), 2);
    /// ```
    pub fn broken_x(
        &mut self,
        axes_ids: &[usize],
        segments: &[AxisSegment],
        diagonal_slash_size: f64,
        apply_ratios: bool,
    ) -> Result<Vec<f64>, PlotatoError> {
        configure_broken_axes_impl(
            self,
            axes_ids,
            segments,
            true,
            diagonal_slash_size,
            apply_ratios,
        )
    }

    /// Configure a sequence of subplot IDs (top-to-bottom) as a broken/split-scale Y-axis
    /// and optionally apply normalized row height ratios.
    ///
    /// # Arguments
    /// - `axes_ids`: Ordered slice of subplot IDs forming the split vertical axis top to bottom.
    /// - `segments`: Matching [`AxisSegment`] data ranges for each panel.
    /// - `diagonal_slash_size`: Length of diagonal axis-break slash marks in points.
    /// - `apply_ratios`: When `true`, updates `grid.height_ratios` proportionally to segment heights.
    ///
    /// # Examples
    /// ```
    /// use plotato::{AxisSegment, subplots};
    ///
    /// let mut fig = subplots(2, 1);
    /// let segs = [AxisSegment::new(80.0, 100.0), AxisSegment::new(0.0, 15.0)];
    /// let ratios = fig.broken_y(&[0, 1], &segs, 8.0, true).unwrap();
    /// assert_eq!(ratios.len(), 2);
    /// ```
    pub fn broken_y(
        &mut self,
        axes_ids: &[usize],
        segments: &[AxisSegment],
        diagonal_slash_size: f64,
        apply_ratios: bool,
    ) -> Result<Vec<f64>, PlotatoError> {
        configure_broken_axes_impl(
            self,
            axes_ids,
            segments,
            false,
            diagonal_slash_size,
            apply_ratios,
        )
    }

    /// Configure all subplots in grid row `row` (left-to-right) as a broken X-axis.
    ///
    /// # Arguments
    /// - `row`: Zero-based grid row index whose subplots form the broken axis.
    /// - `segments`: Ordered [`AxisSegment`] intervals for each subplot in `row`.
    /// - `diagonal_slash_size`: Length of diagonal break marks in points.
    ///
    /// # Examples
    /// ```
    /// use plotato::{AxisSegment, subplots};
    ///
    /// let mut fig = subplots(1, 2);
    /// let segs = [AxisSegment::new(0.0, 10.0), AxisSegment::new(90.0, 100.0)];
    /// fig.broken_x_row(0, &segs, 8.0).unwrap();
    /// ```
    pub fn broken_x_row(
        &mut self,
        row: usize,
        segments: &[AxisSegment],
        diagonal_slash_size: f64,
    ) -> Result<Vec<f64>, PlotatoError> {
        let mut row_axes: Vec<(usize, usize)> = self
            .spec()
            .axes
            .iter()
            .filter(|ax| row >= ax.cell.row && row < ax.cell.row.saturating_add(ax.cell.rowspan))
            .map(|ax| (ax.cell.col, ax.id))
            .collect();
        row_axes.sort_by_key(|&(col, _)| col);
        let ids: Vec<usize> = row_axes.into_iter().map(|(_, id)| id).collect();
        self.broken_x(&ids, segments, diagonal_slash_size, true)
    }

    /// Configure all subplots in grid column `col` (top-to-bottom) as a broken Y-axis.
    ///
    /// # Arguments
    /// - `col`: Zero-based grid column index whose subplots form the broken axis.
    /// - `segments`: Ordered [`AxisSegment`] intervals for each subplot in `col`.
    /// - `diagonal_slash_size`: Length of diagonal break marks in points.
    ///
    /// # Examples
    /// ```
    /// use plotato::{AxisSegment, subplots};
    ///
    /// let mut fig = subplots(2, 1);
    /// let segs = [AxisSegment::new(75.0, 100.0), AxisSegment::new(0.0, 12.0)];
    /// fig.broken_y_col(0, &segs, 8.0).unwrap();
    /// ```
    pub fn broken_y_col(
        &mut self,
        col: usize,
        segments: &[AxisSegment],
        diagonal_slash_size: f64,
    ) -> Result<Vec<f64>, PlotatoError> {
        let mut col_axes: Vec<(usize, usize)> = self
            .spec()
            .axes
            .iter()
            .filter(|ax| col >= ax.cell.col && col < ax.cell.col.saturating_add(ax.cell.colspan))
            .map(|ax| (ax.cell.row, ax.id))
            .collect();
        col_axes.sort_by_key(|&(row, _)| row);
        let ids: Vec<usize> = col_axes.into_iter().map(|(_, id)| id).collect();
        self.broken_y(&ids, segments, diagonal_slash_size, true)
    }

    /// Apply a curated publication journal layout preset (`"nature"`, `"science"`, `"pnas"`,
    /// `"ieee"`, `"aps"`, `"cell"`, `"lancet"`, `"nejm"`) setting exact physical width
    /// (from `columns`, e.g. `1.0`, `1.5`, `2.0`), height (from `aspect` or grid ratio),
    /// print DPI (`300.0`), and journal typography/stroke theme in one call.
    ///
    /// # Arguments
    /// - `name`: Case-insensitive journal preset name (see [`available_journals`]).
    /// - `columns`: Target column span (`1.0` single column, `1.5`, or `2.0` full page width).
    /// - `aspect`: Optional explicit figure `width / height` ratio (`None` derives from grid ratios).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// fig.journal_preset("nature", 2.0, Some(2.1)).unwrap();
    /// assert_eq!(fig.spec().dpi, 300.0);
    /// ```
    pub fn journal_preset(
        &mut self,
        name: &str,
        columns: f64,
        aspect: Option<f64>,
    ) -> Result<&mut Self, PlotatoError> {
        let preset = JournalPreset::from_name(name).ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "unknown journal preset `{name}`; available: {}",
                JournalPreset::available_names().join(", ")
            ))
        })?;

        let sum_wr: f64 = if self.spec().grid.width_ratios.is_empty() {
            self.spec().grid.ncols.max(1) as f64
        } else {
            self.spec()
                .grid
                .width_ratios
                .iter()
                .copied()
                .filter(|v| v.is_finite() && *v > 0.0)
                .sum::<f64>()
                .max(1.0)
        };
        let sum_hr: f64 = if self.spec().grid.height_ratios.is_empty() {
            self.spec().grid.nrows.max(1) as f64
        } else {
            self.spec()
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
            .map_err(CoreError::InvalidSpec)?;

        let theme = preset.to_theme();
        self.spec_mut().grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        self.spec_mut().grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        self.spec_mut().theme = theme;
        self.spec_mut().dpi = preset.dpi;
        self.spec_mut().size_in = Some((width_in, height_in));
        Ok(self)
    }
}

pub(super) fn validate_logicle_params(t: f64, w: f64, m: f64, a: f64) -> Result<(), PlotatoError> {
    if !t.is_finite() || t <= 0.0 {
        return Err(
            CoreError::InvalidSpec(format!("logicle `t` must be finite and > 0, got {t}")).into(),
        );
    }
    if !m.is_finite() || m <= 0.0 {
        return Err(
            CoreError::InvalidSpec(format!("logicle `m` must be finite and > 0, got {m}")).into(),
        );
    }
    if !w.is_finite() || w < 0.0 || w >= m {
        return Err(CoreError::InvalidSpec(format!(
            "logicle `w` must be finite in [0, m), got w={w}, m={m}"
        ))
        .into());
    }
    if !a.is_finite() || a < -w || (m + a) <= 0.0 || (2.0 * w) >= (m + a) {
        return Err(CoreError::InvalidSpec(format!(
            "invalid logicle parameters (t={t}, w={w}, m={m}, a={a})"
        ))
        .into());
    }
    Ok(())
}

pub(super) fn parse_optional_color(
    ax: &AxesSpec,
    color: Option<&str>,
    theme: &plotato_style::Theme,
) -> Result<Option<Color>, PlotatoError> {
    let Some(c) = color else {
        return Ok(None);
    };
    let cycle = ax.config.cycle.as_ref().unwrap_or(&theme.cycle);
    Ok(Some(parse_color_with_cycle(c, cycle)?))
}

#[cfg(test)]
mod tests;
