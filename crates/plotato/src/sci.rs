//! Ergonomic native Rust wrappers for Plotato scientific projections,
//! chemistry & spectroscopy, and biosciences primitives.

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
pub fn builtin_geo_projections() -> &'static [&'static str] {
    GeoProjection::builtin_names()
}

/// Return all 8 canonical publication journal preset names supported by
/// [`JournalPreset::from_name`] and [`Figure::journal_preset`].
pub fn available_journals() -> &'static [&'static str] {
    JournalPreset::available_names()
}

fn find_axes_layout_geometry(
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

impl<'a> AxesHandle<'a> {
    // ── Geographic Projections & Logicle Scales ──────────────────────────────

    /// Parse a built-in geographic projection by name (all 51 projections, e.g.
    /// `"spilhaus"`, `"healpix"`, `"natural_earth"`, `"wagner4"`, `"bonne"`, etc.)
    /// with optional `(center_lon, center_lat)` overrides and enable geo mode.
    pub fn geo_named(
        &mut self,
        name: &str,
        center_lon: Option<f64>,
        center_lat: Option<f64>,
    ) -> Result<&mut Self, PlotatoError> {
        if let Some(clon) = center_lon
            && !clon.is_finite()
        {
            return Err(
                CoreError::InvalidSpec(format!("center_lon must be finite, got {clon}")).into(),
            );
        }
        if let Some(clat) = center_lat
            && (!clat.is_finite() || !(-90.0..=90.0).contains(&clat))
        {
            return Err(CoreError::InvalidSpec(format!(
                "center_lat must be finite in [-90, 90], got {clat}"
            ))
            .into());
        }
        let proj = GeoProjection::from_name(name, center_lon, center_lat).ok_or_else(|| {
            CoreError::InvalidSpec(format!("unknown geographic projection: {name}"))
        })?;
        self.geo(proj);
        if let Some(clon) = center_lon
            && let AxesProjection::Geo {
                center_lon: ref mut cl,
                ..
            } = self.spec_mut().projection
        {
            *cl = clon;
        }
        Ok(self)
    }

    /// Reproject a 2D geographic scalar raster (`nrows * ncols`, row-major) onto this
    /// axes' map projection (all 51 projections) via inverse-projection scanlines with
    /// transparent outside-limb/nodata masking.
    ///
    /// Returns the resolved `(vmin, vmax)` normalization bounds for colorbar binding.
    pub fn geo_raster(
        &mut self,
        values: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        extent: GeoRasterExtent,
        cfg: &GeoRasterConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_geo_raster(
            self.spec_mut(),
            values.as_ref(),
            nrows,
            ncols,
            extent,
            cfg,
            &theme,
        )?)
    }

    /// Aggregate and shade a large 2D point cloud `(x, y)` (with optional `values`) onto a
    /// transparent-background RGBA raster layer using Plotato's pure-Rust Datashader engine.
    pub fn datashade(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        values: Option<&[f64]>,
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeResult, PlotatoError> {
        Ok(apply_datashade_points(
            self.spec,
            self.axes_id,
            x.as_ref(),
            y.as_ref(),
            values,
            cfg,
        )?)
    }

    /// Rasterize and shade large 2D polylines `(x, y)` (splitting on `NaN`/`Inf`) onto a
    /// transparent-background RGBA raster layer.
    pub fn datashade_lines(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        values: Option<&[f64]>,
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeResult, PlotatoError> {
        Ok(apply_datashade_lines(
            self.spec,
            self.axes_id,
            x.as_ref(),
            y.as_ref(),
            values,
            cfg,
        )?)
    }

    /// Aggregate and shade a categorical 2D point cloud `(x, y, categories)` with per-category
    /// RGBA8 colors onto a transparent-background raster layer.
    pub fn datashade_categorical(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        categories: impl AsRef<[u32]>,
        colors: &[[u8; 4]],
        cfg: &DatashadeConfig,
    ) -> Result<DatashadeResult, PlotatoError> {
        Ok(apply_datashade_categorical(
            self.spec,
            self.axes_id,
            x.as_ref(),
            y.as_ref(),
            categories.as_ref(),
            colors,
            cfg,
        )?)
    }

    /// Set the x-axis to the default Parks-Moore-Roederer Logicle biexponential scale.
    pub fn logicle_x(&mut self) -> &mut Self {
        self.xscale(ScaleKind::logicle_default())
    }

    /// Set the y-axis to the default Parks-Moore-Roederer Logicle biexponential scale.
    pub fn logicle_y(&mut self) -> &mut Self {
        self.yscale(ScaleKind::logicle_default())
    }

    /// Set the x-axis to a parameterized Logicle biexponential scale `(t, w, m, a)`.
    pub fn logicle_x_with(
        &mut self,
        t: f64,
        w: f64,
        m: f64,
        a: f64,
    ) -> Result<&mut Self, PlotatoError> {
        validate_logicle_params(t, w, m, a)?;
        self.xscale(ScaleKind::Logicle { t, w, m, a });
        Ok(self)
    }

    /// Set the y-axis to a parameterized Logicle biexponential scale `(t, w, m, a)`.
    pub fn logicle_y_with(
        &mut self,
        t: f64,
        w: f64,
        m: f64,
        a: f64,
    ) -> Result<&mut Self, PlotatoError> {
        validate_logicle_params(t, w, m, a)?;
        self.yscale(ScaleKind::Logicle { t, w, m, a });
        Ok(self)
    }

    // ── Scientific Projections ───────────────────────────────────────────────

    /// Configure an equal-area (Schmidt) or equal-angle (Wulff) stereonet grid.
    pub fn stereonet_grid(&mut self, cfg: &StereonetConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Project geological planes `(strikes_deg, dips_deg)` onto a stereonet.
    pub fn stereonet_planes(
        &mut self,
        strikes_deg: impl AsRef<[f64]>,
        dips_deg: impl AsRef<[f64]>,
        cfg: &StereonetPlanesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_planes(
            self.spec_mut(),
            strikes_deg.as_ref(),
            dips_deg.as_ref(),
            cfg,
            &theme,
        );
        self
    }

    /// Project linear poles `(trends_deg, plunges_deg)` onto a stereonet.
    pub fn stereonet_poles(
        &mut self,
        trends_deg: impl AsRef<[f64]>,
        plunges_deg: impl AsRef<[f64]>,
        cfg: &StereonetPolesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_poles(
            self.spec_mut(),
            trends_deg.as_ref(),
            plunges_deg.as_ref(),
            cfg,
            &theme,
        );
        self
    }

    /// Project poles normal to geological planes `(strikes_deg, dips_deg)` onto a stereonet.
    pub fn stereonet_plane_poles(
        &mut self,
        strikes_deg: impl AsRef<[f64]>,
        dips_deg: impl AsRef<[f64]>,
        cfg: &StereonetPolesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_plane_poles(
            self.spec_mut(),
            strikes_deg.as_ref(),
            dips_deg.as_ref(),
            cfg,
            &theme,
        );
        self
    }

    /// Project a stereonet small circle around `(trend_deg, plunge_deg)` with half-angle.
    pub fn stereonet_small_circle(
        &mut self,
        trend_deg: f64,
        plunge_deg: f64,
        half_angle_deg: f64,
        cfg: &StereonetPlanesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stereonet_small_circle(
            self.spec_mut(),
            trend_deg,
            plunge_deg,
            half_angle_deg,
            cfg,
            &theme,
        );
        self
    }

    /// Draw a cubic EBSD Inverse Pole Figure (IPF) standard triangle `[001]-[101]-[111]`.
    pub fn ipf_triangle(&mut self, directions: &[[f64; 3]], cfg: &IpfTriangleConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_ipf_triangle(self.spec_mut(), directions, cfg, &theme);
        self
    }

    /// Configure an RF/microwave Smith Chart grid.
    pub fn smith_grid(&mut self, cfg: &SmithConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_smith_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Plot complex impedance `(z_real, z_imag)` normalized by `z0` onto a Smith Chart.
    pub fn smith_impedance(
        &mut self,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        z0: f64,
        cfg: &SmithImpedanceConfig,
    ) -> Result<Vec<[f64; 2]>, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_smith_impedance(
            self.spec_mut(),
            z_real.as_ref(),
            z_imag.as_ref(),
            z0,
            cfg,
            &theme,
        )?)
    }

    /// Configure a Skew-T Log-P atmospheric sounding diagram background grid.
    pub fn skewt_grid(&mut self, cfg: &SkewTConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_skewt_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Plot an atmospheric Skew-T Log-P sounding `(pressure_hpa, temp_c, dewpoint_c)`.
    pub fn skewt_sounding(
        &mut self,
        pressure_hpa: impl AsRef<[f64]>,
        temp_c: impl AsRef<[f64]>,
        dewpoint_c: Option<&[f64]>,
        cfg: &SkewTSoundingConfig,
    ) -> Result<SkewTSoundingSummary, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_skewt_sounding(
            self.spec_mut(),
            pressure_hpa.as_ref(),
            temp_c.as_ref(),
            dewpoint_c,
            cfg,
            &theme,
        )?)
    }

    /// Configure a Poincare hyperbolic disk background grid and optional `{p, q}` tiling.
    pub fn poincare_grid(&mut self, cfg: &PoincareConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_poincare_grid(self.spec_mut(), cfg, &theme);
        self
    }

    /// Plot hyperbolic geodesic arcs between point pairs in the Poincare unit disk.
    pub fn poincare_geodesics(
        &mut self,
        edges: &[([f64; 2], [f64; 2])],
        cfg: &PoincareGeodesicConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_poincare_geodesics(self.spec_mut(), edges, cfg, &theme);
        self
    }

    /// Plot nodes and labels in the Poincare unit disk.
    pub fn poincare_nodes(
        &mut self,
        nodes: &[[f64; 2]],
        labels: &[String],
        cfg: &PoincareNodesConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_poincare_nodes(self.spec_mut(), nodes, labels, cfg, &theme);
        self
    }

    /// Configure a 3D projected quaternary tetrahedron composition frame.
    pub fn quaternary_frame(&mut self, cfg: &QuaternaryConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_quaternary_frame(self.spec_mut(), cfg, &theme);
        self
    }

    /// Depth-sorted 3D scatter inside a quaternary composition tetrahedron.
    pub fn quaternary_scatter(
        &mut self,
        a: impl AsRef<[f64]>,
        b: impl AsRef<[f64]>,
        c: impl AsRef<[f64]>,
        d: impl AsRef<[f64]>,
        cfg: &QuaternaryScatterConfig,
    ) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_quaternary_scatter(
            self.spec_mut(),
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            d.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Projected 3D path inside a quaternary composition tetrahedron.
    pub fn quaternary_line(
        &mut self,
        a: impl AsRef<[f64]>,
        b: impl AsRef<[f64]>,
        c: impl AsRef<[f64]>,
        d: impl AsRef<[f64]>,
        cfg: &QuaternaryLineConfig,
    ) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_quaternary_line(
            self.spec_mut(),
            a.as_ref(),
            b.as_ref(),
            c.as_ref(),
            d.as_ref(),
            cfg,
            &theme,
        )?)
    }

    // ── Chemistry & Spectroscopy ─────────────────────────────────────────────

    /// Plot a reaction coordinate / Jablonski energy-level diagram.
    pub fn energy_diagram(
        &mut self,
        pathways: &[EnergyPathway],
        cfg: &EnergyDiagramConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_energy_diagram(self.spec_mut(), pathways, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a 1D NMR spectrum with chemical-shift inversion, peak picking, and integral curves.
    pub fn nmr_spectrum(
        &mut self,
        ppm: impl AsRef<[f64]>,
        intensity: impl AsRef<[f64]>,
        cfg: &NmrSpectrumConfig,
    ) -> Result<NmrSpectrumResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_nmr_spectrum(
            self.spec_mut(),
            ppm.as_ref(),
            intensity.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an infrared spectrum with functional-group shading and band callouts.
    pub fn ir_spectrum(
        &mut self,
        wavenumber_cm1: impl AsRef<[f64]>,
        response: impl AsRef<[f64]>,
        cfg: &IrSpectrumConfig,
    ) -> Result<IrSpectrumResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ir_spectrum(
            self.spec_mut(),
            wavenumber_cm1.as_ref(),
            response.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot a head-to-tail mass-spectrometry mirror plot with cosine similarity.
    pub fn ms_mirror(
        &mut self,
        query_mz: impl AsRef<[f64]>,
        query_int: impl AsRef<[f64]>,
        ref_mz: impl AsRef<[f64]>,
        ref_int: impl AsRef<[f64]>,
        cfg: &MsMirrorConfig,
    ) -> Result<MsMirrorResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ms_mirror(
            self.spec_mut(),
            query_mz.as_ref(),
            query_int.as_ref(),
            ref_mz.as_ref(),
            ref_int.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot a cyclic voltammogram (`I` vs `E`) with Randles/IUPAC peak detection.
    pub fn cyclic_voltammetry(
        &mut self,
        potential: impl AsRef<[f64]>,
        current: impl AsRef<[f64]>,
        cfg: &CyclicVoltammetryConfig,
    ) -> Result<CyclicVoltammetryResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_cyclic_voltammetry(
            self.spec_mut(),
            potential.as_ref(),
            current.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an EIS Nyquist impedance curve (`-Z''` vs `Z'`) with optional Randles semicircle fit.
    pub fn nyquist(
        &mut self,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        frequencies: Option<&[f64]>,
        cfg: &NyquistConfig,
    ) -> Result<NyquistResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_nyquist(
            self.spec_mut(),
            z_real.as_ref(),
            z_imag.as_ref(),
            frequencies,
            cfg,
            &theme,
        )?)
    }

    /// Plot EIS Bode magnitude (`|Z|` vs frequency).
    pub fn bode_magnitude(
        &mut self,
        frequencies: impl AsRef<[f64]>,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        cfg: &BodeConfig,
    ) -> Result<BodeMagnitudeResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_bode_magnitude(
            self.spec_mut(),
            frequencies.as_ref(),
            z_real.as_ref(),
            z_imag.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot EIS Bode phase angle (`phase` vs frequency).
    pub fn bode_phase(
        &mut self,
        frequencies: impl AsRef<[f64]>,
        z_real: impl AsRef<[f64]>,
        z_imag: impl AsRef<[f64]>,
        cfg: &BodeConfig,
    ) -> Result<BodePhaseResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_bode_phase(
            self.spec_mut(),
            frequencies.as_ref(),
            z_real.as_ref(),
            z_imag.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an Arrhenius or Eyring kinetics regression with activation energy extraction.
    pub fn arrhenius(
        &mut self,
        temperatures_k: impl AsRef<[f64]>,
        rate_constants: impl AsRef<[f64]>,
        cfg: &ArrheniusConfig,
    ) -> Result<ArrheniusResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_arrhenius(
            self.spec_mut(),
            temperatures_k.as_ref(),
            rate_constants.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot a binary isothermal tie-line with lever-rule phase fraction brackets.
    pub fn tie_line(
        &mut self,
        x_alpha: f64,
        x_beta: f64,
        temperature: f64,
        x0: f64,
        cfg: &TieLineConfig,
    ) -> Result<LeverRuleResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_tie_line(
            self.spec_mut(),
            x_alpha,
            x_beta,
            temperature,
            x0,
            cfg,
            &theme,
        )?)
    }

    /// Plot a ternary tie-line in barycentric coordinates with lever-rule brackets.
    pub fn ternary_tie_line(
        &mut self,
        alpha: (f64, f64, f64),
        beta: (f64, f64, f64),
        overall: (f64, f64, f64),
        cfg: &TieLineConfig,
    ) -> Result<LeverRuleResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ternary_tie_line(
            self.spec_mut(),
            alpha,
            beta,
            overall,
            cfg,
            &theme,
        )?)
    }

    /// Render a 2D skeletal chemical structure with CPK coloring and aromatic rings.
    pub fn molecule2d(
        &mut self,
        mol: &Molecule2D,
        cfg: &Molecule2DConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_molecule2d(self.spec_mut(), mol, cfg, &theme)?;
        Ok(self)
    }

    // ── Biosciences, Genomics, Clinical & Structural Biology ─────────────────

    /// Add pairwise statistical significance brackets (`*`, `**`, `p = ...`) with auto-stacking.
    pub fn stat_brackets(
        &mut self,
        brackets: &[StatBracket],
        cfg: &StatBracketConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_stat_brackets(self.spec_mut(), brackets, cfg, &theme);
        self
    }

    /// Render a hierarchical clustering dendrogram from a precomputed [`DendrogramLayout`].
    pub fn dendrogram(
        &mut self,
        layout: &DendrogramLayout,
        orientation: DendrogramOrientation,
        color: Option<&str>,
        linewidth: f64,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        let parsed_color = parse_optional_color(self.spec(), color, &theme)?;
        apply_dendrogram(
            self.spec_mut(),
            layout,
            orientation,
            parsed_color,
            linewidth,
            &theme,
        );
        Ok(self)
    }

    /// Plot Kaplan-Meier survival curves with Greenwood log-log CIs, censor ticks, and log-rank test.
    pub fn kaplan_meier(
        &mut self,
        groups: &[KmGroupInput],
        cfg: &KmConfig,
    ) -> Result<KmSummary, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_kaplan_meier(self.spec_mut(), groups, cfg, &theme)?)
    }

    /// Populate a number-at-risk table aligned to evaluation times beneath a survival plot.
    pub fn risk_table(
        &mut self,
        group_names: &[String],
        eval_times: &[f64],
        counts: &[Vec<usize>],
        colors: &[Color],
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_risk_table(
            self.spec_mut(),
            group_names,
            eval_times,
            counts,
            colors,
            &theme,
        );
        self
    }

    /// Fit and plot 4-parameter logistic (4PL) Hill dose-response curves.
    pub fn dose_response(
        &mut self,
        curves: &[DoseCurveInput],
        cfg: &DoseResponseConfig,
    ) -> Result<Vec<HillFit>, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_dose_response(self.spec_mut(), curves, cfg, &theme)?)
    }

    /// Plot a GWAS Manhattan plot (`-log10(p)` across chromosomes).
    pub fn manhattan(
        &mut self,
        chroms: &[&str],
        positions: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &ManhattanConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_manhattan(
            self.spec_mut(),
            chroms,
            positions.as_ref(),
            pvalues.as_ref(),
            labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot a mirrored two-trait GWAS Miami plot.
    #[allow(clippy::too_many_arguments)]
    pub fn miami(
        &mut self,
        chroms_top: &[&str],
        pos_top: impl AsRef<[f64]>,
        p_top: impl AsRef<[f64]>,
        labels_top: Option<&[&str]>,
        chroms_bottom: &[&str],
        pos_bottom: impl AsRef<[f64]>,
        p_bottom: impl AsRef<[f64]>,
        labels_bottom: Option<&[&str]>,
        cfg: &MiamiConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_miami(
            self.spec_mut(),
            chroms_top,
            pos_top.as_ref(),
            p_top.as_ref(),
            labels_top,
            chroms_bottom,
            pos_bottom.as_ref(),
            p_bottom.as_ref(),
            labels_bottom,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot an scRNA-seq marker dot plot encoding percent expressed and mean expression.
    pub fn scrna_dotplot(
        &mut self,
        groups: &[&str],
        genes: &[&str],
        pct_expressed: impl AsRef<[f64]>,
        mean_expr: impl AsRef<[f64]>,
        cfg: &ScRnaDotPlotConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_scrna_dotplot(
            self.spec_mut(),
            groups,
            genes,
            pct_expressed.as_ref(),
            mean_expr.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot the intersection-size bar panel of an UpSet diagram.
    pub fn upset_bars(
        &mut self,
        data: &UpSetData,
        cfg: &UpSetConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_upset_bars(self.spec_mut(), data, cfg, &theme)?;
        Ok(self)
    }

    /// Plot the membership dot-matrix panel of an UpSet diagram.
    pub fn upset_matrix(
        &mut self,
        data: &UpSetData,
        cfg: &UpSetConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_upset_matrix(self.spec_mut(), data, cfg, &theme)?;
        Ok(self)
    }

    /// Plot the horizontal per-set totals panel of an UpSet diagram.
    pub fn upset_set_sizes(
        &mut self,
        data: &UpSetData,
        cfg: &UpSetConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_upset_set_sizes(self.spec_mut(), data, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a gene structure / Sashimi exon-intron track with optional RNA-seq coverage.
    pub fn gene_track(
        &mut self,
        gene: &GeneModel,
        coverage: Option<&CoverageTrack>,
        junctions: &[SpliceJunction],
        cfg: &GeneTrackConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_gene_track(self.spec_mut(), gene, coverage, junctions, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a Shannon information-content sequence logo from a position weight matrix.
    pub fn seqlogo(
        &mut self,
        pwm: impl AsRef<[f64]>,
        n_positions: usize,
        cfg: &SeqLogoConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_seqlogo(self.spec_mut(), pwm.as_ref(), n_positions, cfg, &theme)?;
        Ok(self)
    }

    /// Render a phylogenetic tree (`Rectangular`, `Slanted`, or `Circular`) with optional clade highlights.
    pub fn phylo_tree(
        &mut self,
        tree: &PhyloTree,
        cfg: &PhyloConfig,
    ) -> Result<Vec<(String, f64, f64)>, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_phylo_tree(self.spec_mut(), tree, cfg, &theme)?)
    }

    /// Plot an oncology RECIST waterfall chart of best tumor-size change.
    pub fn waterfall(
        &mut self,
        entries: &[WaterfallEntry],
        cfg: &WaterfallConfig,
    ) -> Result<WaterfallLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_waterfall(self.spec_mut(), entries, cfg, &theme)?)
    }

    /// Plot a clinical swimmer lane timeline with patient events and ongoing arrows.
    pub fn swimmer(
        &mut self,
        patients: &[SwimmerPatient],
        cfg: &SwimmerConfig,
    ) -> Result<SwimmerLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_swimmer(self.spec_mut(), patients, cfg, &theme)?)
    }

    /// Plot a genomic OncoPrint alteration matrix across genes and patient samples.
    pub fn oncoprint(
        &mut self,
        gene_names: &[&str],
        sample_names: &[&str],
        alterations: &[Vec<Vec<AlterationKind>>],
        cfg: &OncoPrintConfig,
    ) -> Result<OncoPrintLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_oncoprint(
            self.spec_mut(),
            gene_names,
            sample_names,
            alterations,
            cfg,
            &theme,
        )?)
    }

    /// Plot a protein backbone Ramachandran $(\phi, \psi)$ torsion-angle diagram.
    pub fn ramachandran(
        &mut self,
        residues: &[RamachandranResidue],
        cfg: &RamachandranConfig,
    ) -> Result<RamachandranLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_ramachandran(self.spec_mut(), residues, cfg, &theme)?)
    }

    /// Plot a circular Circos chromosome ideogram with tracks and synteny ribbons.
    pub fn circos_ideogram(
        &mut self,
        chromosomes: &[ChromosomeSpec],
        tracks: &[CircosTrackSpec],
        ribbons: &[SyntenyRibbon],
        cfg: &CircosConfig,
    ) -> Result<CircosLayout, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_circos_ideogram(
            self.spec_mut(),
            chromosomes,
            tracks,
            ribbons,
            cfg,
            &theme,
        )?)
    }

    /// Plot flow cytometry events with a polygon gate and gated percentage badge.
    pub fn cytometry_gate(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        gate_polygon: &[[f64; 2]],
        cfg: &CytometryGateConfig,
    ) -> Result<CytometryGateResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_cytometry_gate(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            gate_polygon,
            cfg,
            &theme,
        )?)
    }
    /// Place non-overlapping point labels on this axes using Plotato's deterministic
    /// bounding-box collision-avoidance solver, emitting positioned annotations and
    /// optional leader/callout arrows.
    ///
    /// When `obstacles` is `None` or empty, obstacle points are automatically collected
    /// from the scatter/line series attached to this axes.
    pub fn adjust_text(
        &mut self,
        labels: &[LabelPlacementInput],
        obstacles: Option<&[(f64, f64)]>,
        cfg: &LabelPlacementConfig,
    ) -> Result<Vec<PlacedLabel>, PlotatoError> {
        if labels.is_empty() {
            return Ok(Vec::new());
        }
        let obs_slice = obstacles.unwrap_or(&[]);
        let ax_id = self.axes_id;

        if let Ok(layout) = solve_layout(self.spec)
            && let Some((plot_box, x_bounds, y_bounds)) =
                find_axes_layout_geometry(&layout.axes, ax_id)
            && plot_box.width > 1.0
            && plot_box.height > 1.0
        {
            let ax = self.spec_mut();
            return Ok(apply_adjust_text_with_bounds(
                ax,
                labels,
                obs_slice,
                x_bounds,
                y_bounds,
                plot_box.width,
                plot_box.height,
                cfg,
            ));
        }

        let (fallback_w, fallback_h) = self
            .spec
            .size_in
            .map(|(w, h)| ((w * 72.0 * 0.78).max(72.0), (h * 72.0 * 0.75).max(72.0)))
            .unwrap_or((240.0, 180.0));
        let ax = self.spec_mut();
        Ok(apply_adjust_text(
            ax, labels, obs_slice, fallback_w, fallback_h, cfg,
        ))
    }
}

fn validate_logicle_params(t: f64, w: f64, m: f64, a: f64) -> Result<(), PlotatoError> {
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

fn parse_optional_color(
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
mod tests {
    use super::*;
    use crate::subplots;

    #[test]
    fn sci_geo_named_and_projections_smoke() {
        assert!(builtin_geo_projections().len() >= 51);
        assert!(builtin_geo_projections().contains(&"spilhaus"));
        assert!(builtin_geo_projections().contains(&"healpix"));

        let mut fig = subplots(2, 2);
        fig.size_in(10.0, 8.0);

        fig.axes(0)
            .geo_named("natural_earth", Some(10.0), None)
            .expect("natural_earth")
            .title("Natural Earth");

        fig.axes(1)
            .stereonet_grid(&StereonetConfig::default())
            .stereonet_planes(
                &[30.0, 145.0],
                &[45.0, 60.0],
                &StereonetPlanesConfig::default(),
            )
            .stereonet_poles(
                &[120.0, 235.0],
                &[45.0, 30.0],
                &StereonetPolesConfig::default(),
            )
            .title("Stereonet");

        fig.axes(2)
            .smith_grid(&SmithConfig::default())
            .smith_impedance(
                &[25.0, 50.0, 75.0],
                &[-25.0, 0.0, 30.0],
                50.0,
                &SmithImpedanceConfig::default(),
            )
            .expect("smith");

        fig.axes(3)
            .poincare_grid(&PoincareConfig::default())
            .poincare_geodesics(
                &[([-0.4, 0.0], [0.4, 0.3])],
                &PoincareGeodesicConfig::default(),
            )
            .poincare_nodes(
                &[[-0.4, 0.0], [0.4, 0.3]],
                &["A".to_string(), "B".to_string()],
                &PoincareNodesConfig::default(),
            )
            .title("Poincare");

        // Error handling on invalid inputs
        assert!(
            fig.axes(0)
                .geo_named("not_a_projection", None, None)
                .is_err()
        );
        assert!(
            fig.axes(0)
                .geo_named("robinson", Some(f64::NAN), None)
                .is_err()
        );
        assert!(fig.axes(0).logicle_x_with(0.0, 0.5, 4.5, 0.0).is_err());

        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("<svg"));
        let png = fig.to_png_cpu(72.0).expect("png");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn sci_chemistry_and_biosciences_wrappers_smoke() {
        assert_eq!(format_chem_formula("H2SO4"), "H₂SO₄");
        assert_eq!(format_chem_formula("Fe^3+"), "Fe³⁺");

        let mut fig = subplots(2, 2);
        fig.size_in(11.0, 8.0);

        // NMR
        let ppm: Vec<f64> = (0..120).map(|i| 0.0 + (i as f64) * 0.1).collect();
        let inten: Vec<f64> = ppm
            .iter()
            .map(|&p| (-(p - 7.2).powi(2) / 0.04).exp() + 0.5 * (-(p - 2.1).powi(2) / 0.03).exp())
            .collect();
        let nmr = fig
            .axes(0)
            .nmr_spectrum(&ppm, &inten, &NmrSpectrumConfig::default())
            .expect("nmr");
        assert!(!nmr.peak_indices.is_empty());

        // Cyclic voltammetry
        let pot = [-0.4, -0.1, 0.2, 0.4, 0.2, -0.1, -0.4];
        let cur = [-1.0, 0.5, 5.0, 2.0, -3.5, -2.0, -1.2];
        let cv = fig
            .axes(1)
            .cyclic_voltammetry(&pot, &cur, &CyclicVoltammetryConfig::default())
            .expect("cv");
        assert!(cv.anodic_peak.is_some());

        // Kaplan-Meier
        let km = fig
            .axes(2)
            .kaplan_meier(
                &[
                    KmGroupInput::new(
                        "Control",
                        vec![2.0, 4.0, 6.0, 8.0],
                        vec![true, false, true, true],
                    ),
                    KmGroupInput::new(
                        "Treated",
                        vec![3.0, 6.0, 9.0, 12.0],
                        vec![true, false, false, true],
                    ),
                ],
                &KmConfig::default(),
            )
            .expect("km");
        assert_eq!(km.curves.len(), 2);

        // Molecule2D + stat brackets
        fig.axes(3)
            .molecule2d(&Molecule2D::benzene(), &Molecule2DConfig::default())
            .expect("benzene")
            .stat_brackets(
                &[StatBracket::with_pvalue(0.0, 1.0, 0.004)],
                &StatBracketConfig::default(),
            );

        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("<svg"));
        let pdf = fig.to_pdf().expect("pdf");
        assert!(pdf.starts_with(b"%PDF-"));
    }

    #[test]
    fn sci_broken_axis_wrapper_smoke() {
        let mut fig = subplots(1, 2);
        let segs = [AxisSegment::new(0.0, 10.0), AxisSegment::new(90.0, 100.0)];
        let ratios = fig.broken_x_row(0, &segs, 8.0).expect("broken_x_row");
        assert_eq!(ratios.len(), 2);
        assert_eq!(fig[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(fig[1].config.xlim, Some((90.0, 100.0)));

        let split = split_xy_into_segments(&[1.0, 5.0, 50.0, 95.0], &[2.0, 4.0, 6.0, 8.0], &segs);
        assert_eq!(split.len(), 2);
        assert_eq!(split[0].0, vec![1.0, 5.0, 10.0]);
        assert_eq!(split[1].0, vec![90.0, 95.0]);

        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("<svg"));
    }

    #[test]
    fn sci_adjust_text_and_journal_preset_smoke() {
        assert_eq!(available_journals().len(), 8);

        let mut fig = subplots(1, 2);
        fig.journal_preset("nature", 2.0, Some(2.2))
            .expect("nature 2-col");
        let (w_in, h_in) = fig.spec().size_in.expect("size_in set");
        assert!((w_in - 183.0 / 25.4).abs() < 1e-12);
        assert!((h_in - w_in / 2.2).abs() < 1e-12);
        assert!((fig.spec().dpi - 300.0).abs() < 1e-12);

        let xs: Vec<f64> = (0..12).map(|i| 0.4 + 0.02 * (i as f64)).collect();
        let ys: Vec<f64> = (0..12).map(|i| 0.5 + 0.015 * ((i % 4) as f64)).collect();
        let inputs: Vec<LabelPlacementInput> = xs
            .iter()
            .zip(ys.iter())
            .enumerate()
            .map(|(i, (&x, &y))| LabelPlacementInput::new(x, y, format!("G{i}")))
            .collect();

        let placed = fig
            .axes(0)
            .scatter(&xs, &ys, Some("Hits"))
            .xlim(0.0, 1.0)
            .ylim(0.0, 1.0)
            .adjust_text(&inputs, None, &LabelPlacementConfig::default())
            .expect("adjust_text");
        assert_eq!(placed.len(), 12);

        assert!(fig.journal_preset("nonexistent", 1.0, None).is_err());
        assert!(fig.journal_preset("nature", 0.0, None).is_err());
        let before_size = fig.spec().size_in;
        assert!(fig.journal_preset("nature", 1e308, None).is_err());
        assert!(fig.journal_preset("nature", 1.0, Some(1e308)).is_err());
        assert_eq!(
            fig.spec().size_in,
            before_size,
            "failed journal_preset must not mutate FigureSpec"
        );

        // Bare 5x3 axes: 6 coincident labels at (0.5, 0.5) separate cleanly across [0, 1],
        // and out-of-frame (10, 20) label clamps strictly inside [0, 1].
        let mut bare = subplots(1, 1);
        bare.size_in(5.0, 3.0);
        let bare_inputs: Vec<LabelPlacementInput> = (0..6)
            .map(|i| LabelPlacementInput::new(0.5, 0.5, format!("B{i}")))
            .collect();
        let bare_placed = bare
            .axes(0)
            .adjust_text(&bare_inputs, None, &LabelPlacementConfig::default())
            .expect("bare coincident");
        assert_eq!(bare_placed.len(), 6);
        let spread_x = bare_placed
            .iter()
            .map(|p| p.label_x)
            .fold(f64::NEG_INFINITY, f64::max)
            - bare_placed
                .iter()
                .map(|p| p.label_x)
                .fold(f64::INFINITY, f64::min);
        let spread_y = bare_placed
            .iter()
            .map(|p| p.label_y)
            .fold(f64::NEG_INFINITY, f64::max)
            - bare_placed
                .iter()
                .map(|p| p.label_y)
                .fold(f64::INFINITY, f64::min);
        assert!(
            spread_x.hypot(spread_y) > 0.05,
            "bare axes coincident labels must separate across solved [0, 1] bounds"
        );
        for p in &bare_placed {
            assert!((0.0..=1.0).contains(&p.label_x) && (0.0..=1.0).contains(&p.label_y));
        }

        let mut bare_oob = subplots(1, 1);
        bare_oob.size_in(5.0, 3.0);
        let oob_placed = bare_oob
            .axes(0)
            .adjust_text(
                &[LabelPlacementInput::new(10.0, 20.0, "Out")],
                None,
                &LabelPlacementConfig::default(),
            )
            .expect("bare oob");
        assert_eq!(oob_placed.len(), 1);
        assert!(
            (0.0..=1.0).contains(&oob_placed[0].label_x)
                && (0.0..=1.0).contains(&oob_placed[0].label_y),
            "bare axes out-of-frame label must clamp inside [0, 1], got ({}, {})",
            oob_placed[0].label_x,
            oob_placed[0].label_y
        );

        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("<svg"));
        assert!(svg.contains("G0"));
        let pdf = fig.to_pdf().expect("pdf");
        assert!(pdf.starts_with(b"%PDF-"));
    }

    #[test]
    fn sci_geo_raster_reprojection_renders_transparent_across_backends() {
        let rows = 36;
        let cols = 72;
        let mut field = vec![0.0; rows * cols];
        for r in 0..rows {
            let lat = 90.0 - ((r as f64 + 0.5) / rows as f64) * 180.0;
            for c in 0..cols {
                let lon = -180.0 + ((c as f64 + 0.5) / cols as f64) * 360.0;
                field[r * cols + c] = lat.to_radians().cos() * lon.to_radians().cos();
            }
        }
        field[5 * cols + 10] = -9999.0;

        let mut fig = subplots(1, 2);
        fig.size_in(10.0, 4.5);
        let cfg = GeoRasterConfig {
            colormap: "Viridis".to_string(),
            interp: plotato_core::RasterInterp::Bilinear,
            nodata: Some(-9999.0),
            out_rows: 64,
            out_cols: 128,
            ..GeoRasterConfig::default()
        };

        let (lo, hi) = fig
            .axes(0)
            .geo_named("robinson", None, None)
            .expect("robinson")
            .geo_raster(&field, rows, cols, GeoRasterExtent::global(), &cfg)
            .expect("robinson geo_raster");
        assert!(lo < hi);
        fig.axes(0)
            .colorbar(plotato_core::Side::Bottom, "Viridis", lo, hi, Some("Field"));

        fig.axes(1)
            .geo_named("orthographic", Some(0.0), Some(20.0))
            .expect("ortho")
            .geo_raster(&field, rows, cols, GeoRasterExtent::global(), &cfg)
            .expect("ortho geo_raster");

        let svg = fig.to_svg().expect("svg");
        assert!(svg.contains("<image href=\"data:image/png;base64,"));
        let pdf = fig.to_pdf().expect("pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        let png = fig.to_png_cpu(96.0).expect("cpu png");
        assert!(png.starts_with(&[0x89, 0x50, 0x4E, 0x47]));

        // Verify WGPU scene cache builds cleanly with BatchImage quads
        #[cfg(feature = "wgpu")]
        {
            let layout = plotato_layout::solve_layout(fig.spec()).expect("layout");
            let scene = plotato_render_wgpu::SceneCache::build(fig.spec(), &layout).expect("scene");
            assert!(!scene.items.is_empty());
        }
    }

    #[test]
    fn sci_datashade_points_lines_and_categorical_roundtrip() {
        let xs: Vec<f64> = (0..1000).map(|i| (i as f64) * 0.01).collect();
        let ys: Vec<f64> = xs.iter().map(|&v| v.sin()).collect();
        let cats: Vec<u32> = (0..1000).map(|i| (i % 3) as u32).collect();
        let colors = [[230, 25, 75, 255], [0, 130, 200, 255], [60, 180, 75, 255]];

        let mut fig = subplots(1, 3);
        fig.size_in(10.0, 3.5);

        let cfg = DatashadeConfig {
            nx: 120,
            ny: 80,
            cmap: "fire".to_string(),
            ..DatashadeConfig::default()
        };
        let r0 = fig.axes(0).datashade(&xs, &ys, None, &cfg).expect("points");
        assert_eq!(r0.total_binned, 1000);
        let r1 = fig
            .axes(1)
            .datashade_lines(&xs, &ys, None, &cfg)
            .expect("lines");
        assert!(r1.total_binned > 100);
        let r2 = fig
            .axes(2)
            .datashade_categorical(&xs, &ys, &cats, &colors, &cfg)
            .expect("categorical");
        assert_eq!(r2.total_binned, 1000);

        let layout = plotato_layout::solve_layout(fig.spec()).expect("layout");
        assert!(
            plotato_render_wgpu::can_render_direct_cpu(fig.spec(), &layout),
            "datashaded Cartesian figure should take fast direct CPU raster path"
        );
        assert!(
            fig.to_svg()
                .expect("svg")
                .contains("data:image/png;base64,")
        );
        assert!(fig.to_pdf().expect("pdf").starts_with(b"%PDF-"));
        assert!(
            fig.to_png_cpu(96.0)
                .expect("cpu png")
                .starts_with(b"\x89PNG\r\n\x1a\n")
        );
    }
}
