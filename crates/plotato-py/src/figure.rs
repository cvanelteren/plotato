//! PyO3 `FigureHandle` class wrapping `plotato_core::FigureSpec`.

use crate::numpy_extract::{
    borrow_1d_f64, borrow_1d_u32, extract_1d_f64, extract_1d_or_2d_flat_f64, extract_2d_f64,
    extract_mesh_indices, extract_mesh_vertices, extract_points_2d, extract_scalar_or_1d_f64,
};
use crate::parse::{
    GeoProjectionExtra, parse_abc_location, parse_aspect, parse_backend_kind, parse_color_norm,
    parse_color_spec, parse_cycle, parse_font_weight, parse_formatter_spec,
    parse_geo_projection_with_extra, parse_guide_target, parse_hatch, parse_interpolation,
    parse_legend_entries, parse_legend_location, parse_line_cap, parse_linestyle,
    parse_locator_spec, parse_marker, parse_scale_kind, parse_share_mode, parse_side, parse_spines,
    parse_step_mode, parse_text_align, parse_text_valign, parse_theme_override,
    parse_tick_direction,
};
use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1};
use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AxesConfig, AxesProjection, AxesSpec, BackendKind,
    BasemapPreset, BeeswarmConfig, BifurcationConfig, BlandAltmanConfig, BoxGroupData, Camera3D,
    CardSpec, CelestialFrame, ChordConfig, ChoroplethConfig, ColorNorm, ColorbarExtend,
    ColorbarInset, ColorbarInsetLoc, ComposeNode, ComposeOptions, CurvedQuiverConfig, DatashadeAgg,
    DatashadeConfig, DatashadeHow, FigureSpec, FixedPoint, FixedPointsConfig, ForestConfig,
    ForestEntry, FormatterSpec, GeoProjection, GeoRasterConfig, GeoRasterExtent, GeoScalebarConfig,
    GreatCircleConfig, GridCell, GridSpec, GroupedBoxConfig, GroupedViolinConfig, GuideAlign,
    GuideSpec, GuideTarget, InputCrs, InsetSpec, IntegratorKind, NorthArrowConfig, PanelSpec,
    ParallelCoordsConfig, PatchSpec, QqPlotConfig, RadarConfig, RaincloudConfig, RasterInterp,
    RenderOptions, RidgelineConfig, SankeyAlign, SankeyConfig, SankeyFlow, ScalebarUnit,
    SecondaryAxisSpec, SeriesSpec, ShareMode, Side, SpineOffset, StabilityKind, StepMode,
    TernaryConfig, TickLoc, TissotConfig, TrajectoryConfig, TreemapConfig, TwinKind,
    ViolinGroupData, VolcanoConfig, WcsBeamSpec, WcsOverlaySpec, WcsScalebarSpec, WcsSip, WcsSpec,
    WcsTickFormat, add_curved_arrow, add_rounded_rect, apply_beeswarm_with_theme,
    apply_bifurcation, apply_bland_altman, apply_card, apply_chord, apply_country_choropleth,
    apply_curved_quiver, apply_datashade_categorical_at_protected,
    apply_datashade_lines_at_protected, apply_datashade_points_at_protected, apply_fixed_points,
    apply_forest, apply_geo_raster, apply_geo_rgba_raster, apply_geo_scalebar,
    apply_geojson_choropleth, apply_great_circle, apply_grouped_boxplot, apply_grouped_violin,
    apply_north_arrow, apply_parallel_coords, apply_qqplot, apply_radar, apply_raincloud,
    apply_ridgeline, apply_sankey, apply_ternary_frame, apply_tissot, apply_trajectory,
    apply_treemap, apply_volcano, barycentric_to_cartesian as core_barycentric_to_cartesian,
    barycentric_to_cartesian_slice, cartesian_to_barycentric as core_cartesian_to_barycentric,
    cartesian_to_barycentric_slice, compose_grid as core_compose_grid,
    compose_specs as core_compose_specs, compute_beeswarm_offsets as core_compute_beeswarm_offsets,
    compute_beeswarm_offsets_elliptical as core_compute_beeswarm_offsets_elliptical,
    compute_curved_quiver as core_compute_curved_quiver,
    compute_dodged_offsets as core_compute_dodged_offsets,
    compute_dodged_positions as core_compute_dodged_positions, compute_hexbin,
    compute_sankey_layout as core_compute_sankey_layout, is_dark_theme,
    prune_unused_datashade_colormaps_with_protected, squarify_treemap as core_squarify_treemap,
};
use plotato_style::{Color, ColorCycle, HatchPattern, LineStyle, MarkerShape, Theme, inches_to_pt};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PySequence};
use std::collections::HashMap;

#[pyclass(name = "FigureHandle")]
#[derive(Debug, Clone)]
pub struct FigureHandle {
    pub spec: FigureSpec,
    pub next_colorbar_id: u64,
}

impl FigureHandle {
    pub fn from_spec(spec: FigureSpec) -> Self {
        let max_id = spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Colorbar { id, .. } => *id,
                _ => None,
            })
            .max()
            .unwrap_or(0);
        Self {
            spec,
            next_colorbar_id: max_id.saturating_add(1).max(1),
        }
    }

    fn sync_next_colorbar_id(&mut self) {
        let max_id = self
            .spec
            .guides
            .iter()
            .filter_map(|g| match g {
                GuideSpec::Colorbar { id, .. } => *id,
                _ => None,
            })
            .max()
            .unwrap_or(0);
        self.next_colorbar_id = self.next_colorbar_id.max(max_id.saturating_add(1)).max(1);
    }
    fn axes_ref_recursive(ax: &AxesSpec, id: usize) -> Option<&AxesSpec> {
        if ax.id == id {
            return Some(ax);
        }
        if let Some(tx) = &ax.twin_x
            && let Some(found) = Self::axes_ref_recursive(tx, id)
        {
            return Some(found);
        }
        if let Some(ty) = &ax.twin_y
            && let Some(found) = Self::axes_ref_recursive(ty, id)
        {
            return Some(found);
        }
        for twin in &ax.extra_twins {
            if let Some(found) = Self::axes_ref_recursive(twin, id) {
                return Some(found);
            }
        }
        for panel in &ax.panels {
            if let Some(found) = Self::axes_ref_recursive(&panel.axes, id) {
                return Some(found);
            }
        }
        for inset in &ax.insets {
            if let Some(found) = Self::axes_ref_recursive(&inset.axes, id) {
                return Some(found);
            }
        }
        None
    }

    fn axes_mut_recursive(ax: &mut AxesSpec, id: usize) -> Option<&mut AxesSpec> {
        if ax.id == id {
            return Some(ax);
        }
        if let Some(tx) = &mut ax.twin_x
            && let Some(found) = Self::axes_mut_recursive(tx, id)
        {
            return Some(found);
        }
        if let Some(ty) = &mut ax.twin_y
            && let Some(found) = Self::axes_mut_recursive(ty, id)
        {
            return Some(found);
        }
        for twin in &mut ax.extra_twins {
            if let Some(found) = Self::axes_mut_recursive(twin, id) {
                return Some(found);
            }
        }
        for panel in &mut ax.panels {
            if let Some(found) = Self::axes_mut_recursive(&mut panel.axes, id) {
                return Some(found);
            }
        }
        for inset in &mut ax.insets {
            if let Some(found) = Self::axes_mut_recursive(&mut inset.axes, id) {
                return Some(found);
            }
        }
        None
    }

    fn remove_axes_recursive(ax: &mut AxesSpec, target_id: usize) -> bool {
        let mut removed = false;
        if let Some(tx) = &mut ax.twin_x {
            if tx.id == target_id {
                ax.twin_x = None;
                removed = true;
            } else if Self::remove_axes_recursive(tx, target_id) {
                removed = true;
            }
        }
        if let Some(ty) = &mut ax.twin_y {
            if ty.id == target_id {
                ax.twin_y = None;
                removed = true;
            } else if Self::remove_axes_recursive(ty, target_id) {
                removed = true;
            }
        }
        let prev_twins = ax.extra_twins.len();
        ax.extra_twins.retain(|t| t.id != target_id);
        if ax.extra_twins.len() != prev_twins {
            removed = true;
        }
        for twin in &mut ax.extra_twins {
            if Self::remove_axes_recursive(twin, target_id) {
                removed = true;
            }
        }
        let prev_panels = ax.panels.len();
        ax.panels.retain(|p| p.axes.id != target_id);
        if ax.panels.len() != prev_panels {
            removed = true;
        }
        for panel in &mut ax.panels {
            if Self::remove_axes_recursive(&mut panel.axes, target_id) {
                removed = true;
            }
        }
        let prev_insets = ax.insets.len();
        ax.insets.retain(|ins| ins.axes.id != target_id);
        if ax.insets.len() != prev_insets {
            removed = true;
        }
        for inset in &mut ax.insets {
            if Self::remove_axes_recursive(&mut inset.axes, target_id) {
                removed = true;
            }
        }
        removed
    }

    fn has_labeled_mappable_or_panel_recursive(ax: &AxesSpec, in_panel: bool) -> bool {
        for ser in &ax.series {
            let Some(lbl) = ser.label() else {
                continue;
            };
            if lbl.is_empty() || lbl.starts_with('_') {
                continue;
            }
            if in_panel
                || matches!(
                    ser,
                    SeriesSpec::Contour { .. }
                        | SeriesSpec::QuadMesh { .. }
                        | SeriesSpec::Image { .. }
                        | SeriesSpec::GeoRaster { .. }
                )
            {
                return true;
            }
        }
        if let Some(tx) = &ax.twin_x
            && Self::has_labeled_mappable_or_panel_recursive(tx, in_panel)
        {
            return true;
        }
        if let Some(ty) = &ax.twin_y
            && Self::has_labeled_mappable_or_panel_recursive(ty, in_panel)
        {
            return true;
        }
        for panel in &ax.panels {
            if Self::has_labeled_mappable_or_panel_recursive(&panel.axes, true) {
                return true;
            }
        }
        for inset in &ax.insets {
            if Self::has_labeled_mappable_or_panel_recursive(&inset.axes, true) {
                return true;
            }
        }
        false
    }

    fn max_axes_id_in_ax(ax: &AxesSpec) -> usize {
        let mut max_id = ax.id;
        if let Some(tx) = &ax.twin_x {
            max_id = max_id.max(Self::max_axes_id_in_ax(tx));
        }
        if let Some(ty) = &ax.twin_y {
            max_id = max_id.max(Self::max_axes_id_in_ax(ty));
        }
        for twin in &ax.extra_twins {
            max_id = max_id.max(Self::max_axes_id_in_ax(twin));
        }
        for panel in &ax.panels {
            max_id = max_id.max(Self::max_axes_id_in_ax(&panel.axes));
        }
        for inset in &ax.insets {
            max_id = max_id.max(Self::max_axes_id_in_ax(&inset.axes));
        }
        max_id
    }

    fn next_axes_id(&self) -> usize {
        self.spec
            .axes
            .iter()
            .map(Self::max_axes_id_in_ax)
            .max()
            .map_or(0, |m| m + 1)
    }

    pub(crate) fn axes_ref(&self, axes_id: usize) -> PyResult<&AxesSpec> {
        self.spec
            .axes
            .iter()
            .find_map(|ax| Self::axes_ref_recursive(ax, axes_id))
            .ok_or_else(|| PyValueError::new_err(format!("unknown axes id: {axes_id}")))
    }

    pub(crate) fn axes_mut(&mut self, axes_id: usize) -> PyResult<&mut AxesSpec> {
        self.spec
            .axes
            .iter_mut()
            .find_map(|ax| Self::axes_mut_recursive(ax, axes_id))
            .ok_or_else(|| PyValueError::new_err(format!("unknown axes id: {axes_id}")))
    }

    fn resolve_axes_color(&self, axes_id: usize, color: Option<&str>) -> PyResult<Color> {
        let ax = self.axes_ref(axes_id)?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&self.spec.theme.cycle);
        match color {
            Some(c) => parse_color_spec(c, Some(cycle)),
            None => Ok(ax.next_cycle_color(&self.spec.theme)),
        }
    }

    fn resolve_axes_color_hex(
        &self,
        axes_id: usize,
        color: Option<&str>,
    ) -> PyResult<Option<String>> {
        let Some(c) = color else {
            return Ok(None);
        };
        let ax = self.axes_ref(axes_id)?;
        let cycle = ax.config.cycle.as_ref().unwrap_or(&self.spec.theme.cycle);
        Ok(Some(parse_color_spec(c, Some(cycle))?.to_hex()))
    }

    fn wcs_ref(&self, axes_id: usize) -> PyResult<&WcsSpec> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs),
            _ => Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a WCS projection"
            ))),
        }
    }

    fn wcs_mut(&mut self, axes_id: usize) -> PyResult<&mut WcsSpec> {
        let ax = self.axes_mut(axes_id)?;
        match &mut ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs),
            _ => Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a WCS projection"
            ))),
        }
    }

    fn ensure_3d_axes(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if matches!(ax.projection, AxesProjection::Cartesian2D) {
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
        }
        Ok(())
    }

    fn validate_colormap(&self, name: &str) -> PyResult<()> {
        self.spec
            .validate_colormap(name)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

fn ensure_positive_finite(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be positive and finite"
        )));
    }
    Ok(())
}

fn ensure_non_negative_finite(val: f64, name: &str) -> PyResult<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be non-negative and finite"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_choropleth_config(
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

fn set_projection_center_lon(proj: &mut GeoProjection, clon: f64) {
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
fn configure_figure_grid(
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

fn finite_minmax(vals: &[f64]) -> (f64, f64) {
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

fn auto_contour_levels(z: &[f64], count: usize) -> Vec<f64> {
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

fn extract_grouped_1d(groups_obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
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

fn extract_grouped_2d(hue_groups_obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<Vec<f64>>>> {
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

fn extract_vertex_colors(obj: &Bound<'_, PyAny>, cycle: &ColorCycle) -> PyResult<Vec<Color>> {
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

#[pymethods]
impl FigureHandle {
    #[new]
    #[pyo3(signature = (
        nrows = 1,
        ncols = 1,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        nrows: usize,
        ncols: usize,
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
    ) -> PyResult<Self> {
        Self::subplots(
            nrows,
            ncols,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )
    }

    #[staticmethod]
    #[pyo3(signature = (
        nrows = 1,
        ncols = 1,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn subplots(
        nrows: usize,
        ncols: usize,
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
    ) -> PyResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        let spec = configure_figure_grid(
            FigureSpec::subplots(nrows, ncols),
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )?;
        Ok(Self::from_spec(spec))
    }

    #[staticmethod]
    #[pyo3(signature = (
        nrows,
        ncols,
        cells,
        width_ratios = None,
        height_ratios = None,
        ref_width_in = None,
        ref_aspect = None,
        share_x = None,
        share_y = None,
        span_x = true,
        span_y = true,
        size_in = None,
        dpi = 150.0,
        theme_name = None,
        align_row_titles = None,
        align_labels = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_mosaic(
        nrows: usize,
        ncols: usize,
        cells: Vec<(usize, usize, usize, usize)>,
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
    ) -> PyResult<Self> {
        if nrows == 0 || ncols == 0 {
            return Err(PyValueError::new_err("nrows and ncols must be >= 1"));
        }
        if cells.is_empty() {
            return Err(PyValueError::new_err("mosaic cells must not be empty"));
        }
        let theme = Theme::ultraplot();
        let grid = GridSpec::new(nrows, ncols, &theme);
        let mut axes = Vec::with_capacity(cells.len());
        for (id, (row, col, rowspan, colspan)) in cells.into_iter().enumerate() {
            if rowspan == 0 || colspan == 0 {
                return Err(PyValueError::new_err(format!(
                    "mosaic cell {id} has zero rowspan or colspan"
                )));
            }
            if row + rowspan > nrows || col + colspan > ncols {
                return Err(PyValueError::new_err(format!(
                    "mosaic cell {id} ({row}, {col}, {rowspan}, {colspan}) exceeds {nrows}x{ncols} grid"
                )));
            }
            axes.push(AxesSpec::new(
                id,
                GridCell {
                    row,
                    col,
                    rowspan,
                    colspan,
                },
            ));
        }
        let base_spec = FigureSpec {
            schema_version: plotato_core::FIGURE_SPEC_SCHEMA_VERSION,
            theme,
            size_in: None,
            dpi,
            grid,
            axes,
            guides: Vec::new(),
            suptitle: None,
            abc: None,
            annotations: Vec::new(),
            custom_colormaps: Default::default(),
            theme_override: None,
            text_mode: plotato_core::TextMode::default(),
            typst_preamble: None,
        };
        let spec = configure_figure_grid(
            base_spec,
            width_ratios,
            height_ratios,
            ref_width_in,
            ref_aspect,
            share_x,
            share_y,
            span_x,
            span_y,
            size_in,
            dpi,
            theme_name,
            align_row_titles,
            align_labels,
            outer_pad_pt,
            inner_pad_pt,
            panel_pad_pt,
        )?;
        Ok(Self::from_spec(spec))
    }

    pub fn set_size_in(&mut self, width_in: f64, height_in: f64) -> PyResult<()> {
        if !width_in.is_finite() || !height_in.is_finite() || width_in <= 0.0 || height_in <= 0.0 {
            return Err(PyValueError::new_err(
                "size_in width and height must be positive and finite",
            ));
        }
        self.spec.size_in = Some((width_in, height_in));
        Ok(())
    }

    pub fn set_dpi(&mut self, dpi: f64) -> PyResult<()> {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        self.spec.dpi = dpi;
        Ok(())
    }

    pub fn set_theme(&mut self, theme_name: &str) -> PyResult<()> {
        let theme = Theme::by_name(theme_name)
            .ok_or_else(|| PyValueError::new_err(format!("unknown theme: {theme_name}")))?;
        self.spec.grid.inner_pad_pt = theme.inner_pad_em * theme.font_size;
        self.spec.grid.outer_pad_pt = theme.outer_pad_em * theme.font_size;
        self.spec.theme = theme;
        Ok(())
    }

    #[pyo3(signature = (title = None))]
    pub fn set_suptitle(&mut self, title: Option<String>) {
        self.spec.suptitle = title;
    }

    pub fn set_text_mode(&mut self, mode: &str) -> PyResult<()> {
        let parsed: plotato_core::TextMode = mode
            .parse()
            .map_err(|e: plotato_core::CoreError| PyValueError::new_err(e.to_string()))?;
        self.spec.text_mode = parsed;
        Ok(())
    }

    pub fn get_text_mode(&self) -> String {
        self.spec.text_mode.as_str().to_string()
    }

    #[pyo3(signature = (preamble = None))]
    pub fn set_typst_preamble(&mut self, preamble: Option<String>) {
        self.spec.typst_preamble = preamble.filter(|s| !s.trim().is_empty());
    }

    pub fn get_typst_preamble(&self) -> Option<String> {
        self.spec.typst_preamble.clone()
    }

    pub fn set_align_row_titles(&mut self, align: bool) {
        self.spec.grid.align_row_titles = align;
    }

    pub fn register_colormap(&mut self, name: String, lut: Vec<[u8; 4]>) -> PyResult<()> {
        if name.trim().is_empty() {
            return Err(PyValueError::new_err("colormap name must not be empty"));
        }
        if lut.is_empty() {
            return Err(PyValueError::new_err(
                "colormap LUT must contain at least one RGBA entry",
            ));
        }
        self.spec.custom_colormaps.insert(name, lut);
        Ok(())
    }

    pub fn set_theme_override(&mut self, overrides: &Bound<'_, PyAny>) -> PyResult<()> {
        let ov = parse_theme_override(overrides)?;
        if let Some(existing) = &mut self.spec.theme_override {
            if let Some(v) = ov.font_size {
                existing.font_size = Some(v);
            }
            if let Some(v) = ov.title_size {
                existing.title_size = Some(v);
            }
            if let Some(v) = ov.label_size {
                existing.label_size = Some(v);
            }
            if let Some(v) = ov.tick_label_size {
                existing.tick_label_size = Some(v);
            }
            if let Some(v) = ov.axes_linewidth {
                existing.axes_linewidth = Some(v);
            }
            if let Some(v) = ov.axes_edgecolor {
                existing.axes_edgecolor = Some(v);
            }
            if let Some(v) = ov.axes_facecolor {
                existing.axes_facecolor = Some(v);
            }
            if let Some(v) = ov.figure_facecolor {
                existing.figure_facecolor = Some(v);
            }
            if let Some(v) = ov.grid_color {
                existing.grid_color = Some(v);
            }
            if let Some(v) = ov.grid_alpha {
                existing.grid_alpha = Some(v);
            }
            if let Some(v) = ov.grid_linewidth {
                existing.grid_linewidth = Some(v);
            }
            if let Some(v) = ov.grid_minor_alpha {
                existing.grid_minor_alpha = Some(v);
            }
            if let Some(v) = ov.grid_linestyle {
                existing.grid_linestyle = Some(v);
            }
            if let Some(v) = ov.title_weight {
                existing.title_weight = Some(v);
            }
            if let Some(v) = ov.title_color {
                existing.title_color = Some(v);
            }
            if let Some(v) = ov.label_pad {
                existing.label_pad = Some(v);
            }
            if let Some(v) = ov.suptitle_size {
                existing.suptitle_size = Some(v);
            }
            if let Some(v) = ov.suptitle_weight {
                existing.suptitle_weight = Some(v);
            }
            if let Some(v) = ov.suptitle_pad {
                existing.suptitle_pad = Some(v);
            }
            if let Some(v) = ov.abc_size {
                existing.abc_size = Some(v);
            }
            if let Some(v) = ov.abc_weight {
                existing.abc_weight = Some(v);
            }
            if let Some(v) = ov.abc_color {
                existing.abc_color = Some(v);
            }
            if let Some(v) = ov.line_width {
                existing.line_width = Some(v);
            }
            if let Some(v) = ov.tick_major_size {
                existing.tick_major_size = Some(v);
            }
            if let Some(v) = ov.tick_minor_size {
                existing.tick_minor_size = Some(v);
            }
            if let Some(v) = ov.tick_minor_visible {
                existing.tick_minor_visible = Some(v);
            }
            if let Some(v) = ov.tick_direction {
                existing.tick_direction = Some(v);
            }
            if let Some(v) = ov.legend_frameon {
                existing.legend_frameon = Some(v);
            }
            if let Some(v) = ov.legend_font_size {
                existing.legend_font_size = Some(v);
            }
            if let Some(v) = ov.colorbar_width_pt {
                existing.colorbar_width_pt = Some(v);
            }
            if let Some(v) = ov.colorbar_pad_em {
                existing.colorbar_pad_em = Some(v);
            }
            if let Some(v) = ov.font_family {
                existing.font_family = Some(v);
            }
            if let Some(v) = ov.spines_top {
                existing.spines_top = Some(v);
            }
            if let Some(v) = ov.spines_right {
                existing.spines_right = Some(v);
            }
            if let Some(v) = ov.spines_bottom {
                existing.spines_bottom = Some(v);
            }
            if let Some(v) = ov.spines_left {
                existing.spines_left = Some(v);
            }
            if let Some(v) = ov.axes_grid {
                existing.axes_grid = Some(v);
            }
            if let Some(v) = ov.axes_grid_minor {
                existing.axes_grid_minor = Some(v);
            }
            if let Some(v) = ov.cycle {
                existing.cycle = Some(v);
            }
            if let Some(v) = ov.cmap_sequential {
                existing.cmap_sequential = Some(v);
            }
            if let Some(v) = ov.cmap_diverging {
                existing.cmap_diverging = Some(v);
            }
        } else {
            self.spec.theme_override = Some(ov);
        }
        Ok(())
    }

    #[pyo3(signature = (
        wspace_pt = None,
        hspace_pt = None,
        left_pad_pt = None,
        right_pad_pt = None,
        top_pad_pt = None,
        bottom_pad_pt = None,
        outer_pad_pt = None,
        inner_pad_pt = None,
        panel_pad_pt = None,
        align_labels = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_grid_spacing(
        &mut self,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        left_pad_pt: Option<f64>,
        right_pad_pt: Option<f64>,
        top_pad_pt: Option<f64>,
        bottom_pad_pt: Option<f64>,
        outer_pad_pt: Option<f64>,
        inner_pad_pt: Option<f64>,
        panel_pad_pt: Option<f64>,
        align_labels: Option<bool>,
    ) -> PyResult<()> {
        if let Some(v) = wspace_pt {
            ensure_non_negative_finite(v, "wspace_pt")?;
            self.spec.grid.wspace_pt = Some(v);
        }
        if let Some(v) = hspace_pt {
            ensure_non_negative_finite(v, "hspace_pt")?;
            self.spec.grid.hspace_pt = Some(v);
        }
        if let Some(v) = left_pad_pt {
            ensure_non_negative_finite(v, "left_pad_pt")?;
            self.spec.grid.left_pad_pt = Some(v);
        }
        if let Some(v) = right_pad_pt {
            ensure_non_negative_finite(v, "right_pad_pt")?;
            self.spec.grid.right_pad_pt = Some(v);
        }
        if let Some(v) = top_pad_pt {
            ensure_non_negative_finite(v, "top_pad_pt")?;
            self.spec.grid.top_pad_pt = Some(v);
        }
        if let Some(v) = bottom_pad_pt {
            ensure_non_negative_finite(v, "bottom_pad_pt")?;
            self.spec.grid.bottom_pad_pt = Some(v);
        }
        if let Some(v) = outer_pad_pt {
            ensure_non_negative_finite(v, "outer_pad_pt")?;
            self.spec.grid.outer_pad_pt = v;
        }
        if let Some(v) = inner_pad_pt {
            ensure_non_negative_finite(v, "inner_pad_pt")?;
            self.spec.grid.inner_pad_pt = v;
        }
        if let Some(v) = panel_pad_pt {
            ensure_non_negative_finite(v, "panel_pad_pt")?;
            self.spec.grid.panel_pad_pt = Some(v);
        }
        if let Some(v) = align_labels {
            self.spec.grid.align_labels = v;
        }
        Ok(())
    }

    #[pyo3(signature = (left = None, right = None, top = None, bottom = None))]
    pub fn set_grid_super_labels(
        &mut self,
        left: Option<Vec<String>>,
        right: Option<Vec<String>>,
        top: Option<Vec<String>>,
        bottom: Option<Vec<String>>,
    ) {
        if let Some(v) = left {
            self.spec.grid.left_labels = v;
        }
        if let Some(v) = right {
            self.spec.grid.right_labels = v;
        }
        if let Some(v) = top {
            self.spec.grid.top_labels = v;
        }
        if let Some(v) = bottom {
            self.spec.grid.bottom_labels = v;
        }
    }

    #[pyo3(signature = (share_x_level = None, share_y_level = None))]
    pub fn set_share_levels(&mut self, share_x_level: Option<u8>, share_y_level: Option<u8>) {
        if let Some(v) = share_x_level {
            self.spec.grid.share_x_level = Some(v);
        }
        if let Some(v) = share_y_level {
            self.spec.grid.share_y_level = Some(v);
        }
    }

    #[pyo3(signature = (style = Some("a".to_string()), loc = None))]
    pub fn set_abc(&mut self, style: Option<String>, loc: Option<&str>) -> PyResult<()> {
        match style {
            None => self.spec.abc = None,
            Some(s) if s.is_empty() => self.spec.abc = None,
            Some(s) => {
                let abc_loc = match loc {
                    Some(l) => parse_abc_location(l)?,
                    None => self
                        .spec
                        .abc
                        .as_ref()
                        .map(|a| a.loc)
                        .unwrap_or(AbcLocation::UpperLeftOuter),
                };
                self.spec.abc = Some(AbcConfig {
                    style: s,
                    loc: abc_loc,
                });
            }
        }
        Ok(())
    }

    #[pyo3(signature = (axes_id, elev = None, azim = None, distance = None, fov = None, orthographic = None))]
    pub fn set_axes_projection_3d(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        fov: Option<f64>,
        orthographic: Option<bool>,
    ) -> PyResult<()> {
        let mut cam = Camera3D::default();
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        if let Some(v) = fov {
            cam.fov_deg = v;
        }
        if let Some(v) = orthographic {
            cam.orthographic = v;
        }
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::ThreeD(cam);
        Ok(())
    }

    #[pyo3(signature = (axes_id, elev = None, azim = None, distance = None, fov = None, orthographic = None))]
    pub fn set_camera3d(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        fov: Option<f64>,
        orthographic: Option<bool>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        let mut cam = match &ax.projection {
            AxesProjection::ThreeD(c) => c.clone(),
            AxesProjection::Globe3D { camera, .. } => camera.clone(),
            AxesProjection::Cartesian2D
            | AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Wcs(_)
            | AxesProjection::Taylor { .. } => Camera3D::default(),
        };
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        if let Some(v) = fov {
            cam.fov_deg = v;
        }
        if let Some(v) = orthographic {
            cam.orthographic = v;
        }
        match &mut ax.projection {
            AxesProjection::Globe3D { camera, .. } => {
                *camera = cam;
            }
            _ => {
                ax.projection = AxesProjection::ThreeD(cam);
            }
        }
        Ok(())
    }

    pub fn set_axes_projection_polar(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Polar;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        theta0_deg = None,
        theta_dir = None,
        thetalim = None,
        r0 = None,
        r_label_pos_deg = None,
        show_r_border = None,
        r_scale_log = None,
        theta_step_deg = None,
        theta_label = None,
        r_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_polar(
        &mut self,
        axes_id: usize,
        theta0_deg: Option<f64>,
        theta_dir: Option<f64>,
        thetalim: Option<(f64, f64)>,
        r0: Option<f64>,
        r_label_pos_deg: Option<f64>,
        show_r_border: Option<bool>,
        r_scale_log: Option<bool>,
        theta_step_deg: Option<f64>,
        theta_label: Option<String>,
        r_label: Option<String>,
    ) -> PyResult<()> {
        if let Some(v) = theta0_deg
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("theta0_deg must be finite"));
        }
        if let Some(v) = theta_dir
            && (!v.is_finite() || v == 0.0)
        {
            return Err(PyValueError::new_err(
                "theta_dir must be finite and non-zero",
            ));
        }
        if let Some((a, b)) = thetalim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("thetalim values must be finite"));
        }
        if let Some(v) = r0
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("r0 must be finite"));
        }
        if let Some(v) = r_label_pos_deg
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("r_label_pos_deg must be finite"));
        }
        if let Some(v) = theta_step_deg {
            ensure_positive_finite(v, "theta_step_deg")?;
        }

        let ax = self.axes_mut(axes_id)?;
        let p = &mut ax.config.polar;
        if let Some(v) = theta0_deg {
            p.theta0_deg = v;
        }
        if let Some(v) = theta_dir {
            p.theta_dir = v;
        }
        if let Some(v) = thetalim {
            p.thetalim = Some(v);
        }
        if let Some(v) = r0 {
            p.r0 = Some(v);
        }
        if let Some(v) = r_label_pos_deg {
            p.r_label_pos_deg = v;
        }
        if let Some(v) = show_r_border {
            p.show_r_border = v;
        }
        if let Some(v) = r_scale_log {
            p.r_scale_log = v;
        }
        if let Some(v) = theta_step_deg {
            p.theta_step_deg = Some(v);
        }
        if let Some(v) = theta_label {
            p.theta_label = Some(v);
        }
        if let Some(v) = r_label {
            p.r_label = Some(v);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        projection = "robinson",
        center_lon = None,
        center_lat = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None,
        std_parallels = None,
        satellite_height = None,
        lonlim = None,
        latlim = None,
        boundinglat = None,
        lon_step = None,
        lat_step = None,
        show_labels = None,
        show_lon_labels = None,
        show_lat_labels = None,
        dms = None,
        show_lakes = None,
        round_boundary = None,
        show_minor_graticules = None,
        coast_color = None,
        border_color = None,
        river_color = None,
        lake_color = None,
        show_innerborders = None,
        innerborders_color = None,
        pole_lon = None,
        pole_lat = None,
        central_rotated_lon = None,
        zone = None,
        southern = None,
        std_parallel = None,
        azimuth_deg = None,
        lon1 = None,
        lat1 = None,
        lon2 = None,
        lat2 = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_geo(
        &mut self,
        axes_id: usize,
        projection: &str,
        center_lon: Option<f64>,
        center_lat: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
        std_parallels: Option<(f64, f64)>,
        satellite_height: Option<f64>,
        lonlim: Option<(f64, f64)>,
        latlim: Option<(f64, f64)>,
        boundinglat: Option<f64>,
        lon_step: Option<f64>,
        lat_step: Option<f64>,
        show_labels: Option<bool>,
        show_lon_labels: Option<bool>,
        show_lat_labels: Option<bool>,
        dms: Option<bool>,
        show_lakes: Option<bool>,
        round_boundary: Option<bool>,
        show_minor_graticules: Option<bool>,
        coast_color: Option<&str>,
        border_color: Option<&str>,
        river_color: Option<&str>,
        lake_color: Option<&str>,
        show_innerborders: Option<bool>,
        innerborders_color: Option<&str>,
        pole_lon: Option<f64>,
        pole_lat: Option<f64>,
        central_rotated_lon: Option<f64>,
        zone: Option<u8>,
        southern: Option<bool>,
        std_parallel: Option<f64>,
        azimuth_deg: Option<f64>,
        lon1: Option<f64>,
        lat1: Option<f64>,
        lon2: Option<f64>,
        lat2: Option<f64>,
    ) -> PyResult<()> {
        if let Some((a, b)) = lonlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("lonlim values must be finite"));
        }
        if let Some((a, b)) = latlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("latlim values must be finite"));
        }
        if let Some(b) = boundinglat
            && !b.is_finite()
        {
            return Err(PyValueError::new_err("boundinglat must be finite"));
        }
        if let Some(step) = lon_step {
            ensure_positive_finite(step, "lon_step")?;
        }
        if let Some(step) = lat_step {
            ensure_positive_finite(step, "lat_step")?;
        }

        let geo_proj = parse_geo_projection_with_extra(
            projection,
            center_lon,
            center_lat,
            std_parallels,
            satellite_height,
            GeoProjectionExtra {
                pole_lon,
                pole_lat,
                central_rotated_lon,
                zone,
                southern,
                std_parallel,
                azimuth_deg,
                lon1,
                lat1,
                lon2,
                lat2,
            },
        )?;
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ocean = ocean_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let land = land_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_coast = coast_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_border = border_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_river = river_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_lake = lake_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_innerborders = innerborders_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        ax.projection = AxesProjection::Geo {
            projection: geo_proj,
            show_coastlines: show_coastlines.unwrap_or(false),
            show_graticules: show_graticules.unwrap_or(true),
            ocean_color: ocean,
            land_color: land,
            show_borders: show_borders.unwrap_or(false),
            show_rivers: show_rivers.unwrap_or(false),
            center_lon: center_lon.unwrap_or(0.0),
            lonlim,
            latlim,
            boundinglat,
            lon_step,
            lat_step,
            show_labels: show_labels.unwrap_or(false),
            show_lon_labels,
            show_lat_labels,
            dms: dms.unwrap_or(false),
            show_lakes: show_lakes.unwrap_or(false),
            round_boundary: round_boundary.unwrap_or(true),
            show_minor_graticules,
            coast_color: parsed_coast,
            border_color: parsed_border,
            river_color: parsed_river,
            lake_color: parsed_lake,
            show_innerborders: show_innerborders.unwrap_or(false),
            innerborders_color: parsed_innerborders,
        };
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        center_lon = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None,
        lonlim = None,
        latlim = None,
        boundinglat = None,
        lon_step = None,
        lat_step = None,
        show_labels = None,
        show_lon_labels = None,
        show_lat_labels = None,
        dms = None,
        show_lakes = None,
        round_boundary = None,
        show_minor_graticules = None,
        coast_color = None,
        border_color = None,
        river_color = None,
        lake_color = None,
        innerborders = None,
        show_innerborders = None,
        innerborders_color = None,
        basemap = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_geo(
        &mut self,
        axes_id: usize,
        center_lon: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
        lonlim: Option<(f64, f64)>,
        latlim: Option<(f64, f64)>,
        boundinglat: Option<f64>,
        lon_step: Option<f64>,
        lat_step: Option<f64>,
        show_labels: Option<bool>,
        show_lon_labels: Option<bool>,
        show_lat_labels: Option<bool>,
        dms: Option<bool>,
        show_lakes: Option<bool>,
        round_boundary: Option<bool>,
        show_minor_graticules: Option<bool>,
        coast_color: Option<&str>,
        border_color: Option<&str>,
        river_color: Option<&str>,
        lake_color: Option<&str>,
        innerborders: Option<bool>,
        show_innerborders: Option<bool>,
        innerborders_color: Option<&str>,
        basemap: Option<&str>,
    ) -> PyResult<()> {
        if let Some(clon) = center_lon
            && !clon.is_finite()
        {
            return Err(PyValueError::new_err("center_lon must be finite"));
        }
        if let Some((a, b)) = lonlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("lonlim values must be finite"));
        }
        if let Some((a, b)) = latlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("latlim values must be finite"));
        }
        if let Some(b) = boundinglat
            && !b.is_finite()
        {
            return Err(PyValueError::new_err("boundinglat must be finite"));
        }
        if let Some(step) = lon_step {
            ensure_positive_finite(step, "lon_step")?;
        }
        if let Some(step) = lat_step {
            ensure_positive_finite(step, "lat_step")?;
        }
        let parsed_basemap = basemap
            .map(|name| {
                BasemapPreset::from_name(name).map_err(|e| PyValueError::new_err(e.to_string()))
            })
            .transpose()?;

        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        if !matches!(ax.projection, AxesProjection::Geo { .. }) {
            return Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a Geo projection"
            )));
        }
        let active_cycle = ax.config.cycle.clone().unwrap_or(theme_cycle);
        let parsed_ocean = ocean_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_land = land_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_coast = coast_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_border = border_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_river = river_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_lake = lake_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;
        let parsed_innerborders = innerborders_color
            .map(|c| parse_color_spec(c, Some(&active_cycle)))
            .transpose()?;

        if let Some(preset) = parsed_basemap {
            ax.apply_basemap(preset);
        }

        let AxesProjection::Geo {
            projection,
            show_coastlines: sc,
            show_graticules: sg,
            ocean_color: oc,
            land_color: lc,
            show_borders: sb,
            show_rivers: sr,
            center_lon: clon_field,
            lonlim: lonlim_field,
            latlim: latlim_field,
            boundinglat: blat_field,
            lon_step: lons_field,
            lat_step: lats_field,
            show_labels: sl_field,
            show_lon_labels: sllon_field,
            show_lat_labels: sllat_field,
            dms: dms_field,
            show_lakes: slakes_field,
            round_boundary: rb_field,
            show_minor_graticules: smg_field,
            coast_color: cc_field,
            border_color: bc_field,
            river_color: rc_field,
            lake_color: lk_field,
            show_innerborders: sib_field,
            innerborders_color: ibc_field,
        } = &mut ax.projection
        else {
            unreachable!("checked Geo projection above");
        };

        if let Some(clon) = center_lon {
            *clon_field = clon;
            set_projection_center_lon(projection, clon);
        }
        if let Some(v) = show_coastlines {
            *sc = v;
        }
        if let Some(v) = show_graticules {
            *sg = v;
        }
        if let Some(v) = parsed_ocean {
            *oc = Some(v);
        }
        if let Some(v) = parsed_land {
            *lc = Some(v);
        }
        if let Some(v) = show_borders {
            *sb = v;
        }
        if let Some(v) = show_rivers {
            *sr = v;
        }
        if let Some(v) = lonlim {
            *lonlim_field = Some(v);
        }
        if let Some(v) = latlim {
            *latlim_field = Some(v);
        }
        if let Some(v) = boundinglat {
            *blat_field = Some(v);
        }
        if let Some(v) = lon_step {
            *lons_field = Some(v);
        }
        if let Some(v) = lat_step {
            *lats_field = Some(v);
        }
        if let Some(v) = show_labels {
            *sl_field = v;
        }
        if let Some(v) = show_lon_labels {
            *sllon_field = Some(v);
        }
        if let Some(v) = show_lat_labels {
            *sllat_field = Some(v);
        }
        if let Some(v) = dms {
            *dms_field = v;
        }
        if let Some(v) = show_lakes {
            *slakes_field = v;
        }
        if let Some(v) = round_boundary {
            *rb_field = v;
        }
        if let Some(v) = show_minor_graticules {
            *smg_field = Some(v);
        }
        if let Some(v) = parsed_coast {
            *cc_field = Some(v);
        }
        if let Some(v) = parsed_border {
            *bc_field = Some(v);
        }
        if let Some(v) = parsed_river {
            *rc_field = Some(v);
        }
        if let Some(v) = parsed_lake {
            *lk_field = Some(v);
        }
        if let Some(v) = innerborders.or(show_innerborders) {
            *sib_field = v;
        }
        if let Some(v) = parsed_innerborders {
            *ibc_field = Some(v);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        elev = None,
        azim = None,
        distance = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_globe(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
    ) -> PyResult<()> {
        let mut cam = Camera3D::default();
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ocean = match ocean_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => Color::from_rgba8(216, 234, 246, 255),
        };
        let land = match land_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => Color::from_rgba8(213, 222, 200, 255),
        };
        ax.projection = AxesProjection::Globe3D {
            camera: cam,
            show_coastlines: show_coastlines.unwrap_or(true),
            show_graticules: show_graticules.unwrap_or(true),
            ocean_color: ocean,
            land_color: land,
            show_borders: show_borders.unwrap_or(false),
            show_rivers: show_rivers.unwrap_or(false),
        };
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        quadrant = 1,
        std_max = None,
        ref_std = None,
        show_rmsd = true,
        corr_ticks = None,
        theta_unit = None,
        corr_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_taylor(
        &mut self,
        axes_id: usize,
        quadrant: u8,
        std_max: Option<f64>,
        ref_std: Option<f64>,
        show_rmsd: bool,
        corr_ticks: Option<Vec<f64>>,
        theta_unit: Option<String>,
        corr_label: Option<String>,
    ) -> PyResult<()> {
        if !(1..=4).contains(&quadrant) {
            return Err(PyValueError::new_err(format!(
                "Taylor diagram quadrant must be in 1..=4, got {quadrant}"
            )));
        }
        if let Some(s) = std_max {
            ensure_positive_finite(s, "std_max")?;
        }
        if let Some(r) = ref_std {
            ensure_non_negative_finite(r, "ref_std")?;
        }
        if let Some(ref ticks) = corr_ticks
            && ticks
                .iter()
                .any(|&v| !v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Taylor corr_ticks values must be finite and in [-1.0, 1.0]",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks: corr_ticks.unwrap_or_default(),
            theta_unit,
            corr_label,
        };
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        quadrant = None,
        ref_std = None,
        show_rmsd = None,
        std_max = None,
        corr_ticks = None,
        theta_unit = None,
        corr_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_taylor(
        &mut self,
        axes_id: usize,
        quadrant: Option<u8>,
        ref_std: Option<f64>,
        show_rmsd: Option<bool>,
        std_max: Option<f64>,
        corr_ticks: Option<Vec<f64>>,
        theta_unit: Option<String>,
        corr_label: Option<String>,
    ) -> PyResult<()> {
        if let Some(q) = quadrant
            && !(1..=4).contains(&q)
        {
            return Err(PyValueError::new_err(format!(
                "Taylor diagram quadrant must be in 1..=4, got {q}"
            )));
        }
        if let Some(s) = std_max {
            ensure_positive_finite(s, "std_max")?;
        }
        if let Some(r) = ref_std {
            ensure_non_negative_finite(r, "ref_std")?;
        }
        if let Some(ref ticks) = corr_ticks
            && ticks
                .iter()
                .any(|&v| !v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Taylor corr_ticks values must be finite and in [-1.0, 1.0]",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        let AxesProjection::Taylor {
            quadrant: q_field,
            std_max: sm_field,
            ref_std: rs_field,
            show_rmsd: sr_field,
            corr_ticks: ct_field,
            theta_unit: tu_field,
            corr_label: cl_field,
        } = &mut ax.projection
        else {
            return Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a Taylor projection"
            )));
        };
        if let Some(q) = quadrant {
            *q_field = q;
        }
        if let Some(r) = ref_std {
            *rs_field = Some(r);
        }
        if let Some(sr) = show_rmsd {
            *sr_field = sr;
        }
        if let Some(s) = std_max {
            *sm_field = Some(s);
        }
        if let Some(ct) = corr_ticks {
            *ct_field = ct;
        }
        if let Some(tu) = theta_unit {
            *tu_field = Some(tu);
        }
        if let Some(cl) = corr_label {
            *cl_field = Some(cl);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        projection = "TAN",
        crpix = (128.0, 128.0),
        crval = (180.0, 30.0),
        cd = ((-0.01, 0.0), (0.0, 0.01)),
        frame = "ICRS",
        show_grid = true,
        grid_color = None,
        grid_alpha = 0.45,
        sip_a = None,
        sip_b = None,
        sip_ap = None,
        sip_bp = None,
        grid_linestyle = None,
        grid_linewidth = None,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_wcs_projection(
        &mut self,
        axes_id: usize,
        projection: &str,
        crpix: (f64, f64),
        crval: (f64, f64),
        cd: ((f64, f64), (f64, f64)),
        frame: &str,
        show_grid: bool,
        grid_color: Option<&str>,
        grid_alpha: f32,
        sip_a: Option<Vec<Vec<f64>>>,
        sip_b: Option<Vec<Vec<f64>>>,
        sip_ap: Option<Vec<Vec<f64>>>,
        sip_bp: Option<Vec<Vec<f64>>>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
    ) -> PyResult<()> {
        let proj = plotato_core::WcsProjection::from_ctype(projection).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unsupported native WCS projection '{projection}' (supported: TAN, SIN, ARC, STG, ZEA, AIT, MOL, CAR, NCP)"
            ))
        })?;
        if !grid_alpha.is_finite() {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        if let Some(lw) = grid_linewidth {
            ensure_positive_finite(lw, "grid_linewidth")?;
        }
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        let grid_color_hex = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let sip = if sip_a.is_some() || sip_b.is_some() || sip_ap.is_some() || sip_bp.is_some() {
            Some(WcsSip {
                a: sip_a.unwrap_or_default(),
                b: sip_b.unwrap_or_default(),
                ap: sip_ap.unwrap_or_default(),
                bp: sip_bp.unwrap_or_default(),
            })
        } else {
            None
        };
        let defaults = WcsSpec::default();
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Wcs(WcsSpec {
            projection: proj,
            crpix: [crpix.0, crpix.1],
            crval: [crval.0, crval.1],
            cd: [[cd.0.0, cd.0.1], [cd.1.0, cd.1.1]],
            frame: frame.to_string(),
            sip,
            show_grid,
            grid_color_hex,
            grid_alpha,
            grid_linestyle: grid_linestyle
                .map(ToString::to_string)
                .unwrap_or(defaults.grid_linestyle),
            grid_linewidth: grid_linewidth.unwrap_or(defaults.grid_linewidth),
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon: formatter_lon
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            formatter_lat: formatter_lat
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            ..defaults
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        show_grid = None,
        grid_color = None,
        grid_alpha = None,
        grid_linestyle = None,
        grid_linewidth = None,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None,
        ticklabel_visible_lon = None,
        ticklabel_visible_lat = None,
        tick_values_lon_deg = None,
        tick_values_lat_deg = None,
        ticklabel_position_lon = None,
        ticklabel_position_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_wcs(
        &mut self,
        axes_id: usize,
        show_grid: Option<bool>,
        grid_color: Option<&str>,
        grid_alpha: Option<f32>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
        ticklabel_visible_lon: Option<bool>,
        ticklabel_visible_lat: Option<bool>,
        tick_values_lon_deg: Option<Vec<f64>>,
        tick_values_lat_deg: Option<Vec<f64>>,
        ticklabel_position_lon: Option<String>,
        ticklabel_position_lat: Option<String>,
    ) -> PyResult<()> {
        if let Some(a) = grid_alpha
            && !a.is_finite()
        {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        if let Some(lw) = grid_linewidth {
            ensure_positive_finite(lw, "grid_linewidth")?;
        }
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        if let Some(ref vals) = tick_values_lon_deg
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err(
                "tick_values_lon_deg values must be finite",
            ));
        }
        if let Some(ref vals) = tick_values_lat_deg
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err(
                "tick_values_lat_deg values must be finite",
            ));
        }
        let parsed_color = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let wcs = self.wcs_mut(axes_id)?;
        if let Some(sg) = show_grid {
            wcs.show_grid = sg;
        }
        if let Some(col) = parsed_color {
            wcs.grid_color_hex = Some(col);
        }
        if let Some(a) = grid_alpha {
            wcs.grid_alpha = a;
        }
        if let Some(ls) = grid_linestyle {
            wcs.grid_linestyle = ls.to_string();
        }
        if let Some(lw) = grid_linewidth {
            wcs.grid_linewidth = lw;
        }
        if let Some(slon) = spacing_lon_deg {
            wcs.spacing_lon_deg = Some(slon);
            if tick_values_lon_deg.is_none() {
                wcs.tick_values_lon_deg = None;
            }
        }
        if let Some(slat) = spacing_lat_deg {
            wcs.spacing_lat_deg = Some(slat);
            if tick_values_lat_deg.is_none() {
                wcs.tick_values_lat_deg = None;
            }
        }
        if let Some(flon) = formatter_lon {
            wcs.formatter_lon = WcsTickFormat::from_spec(flon);
        }
        if let Some(flat) = formatter_lat {
            wcs.formatter_lat = WcsTickFormat::from_spec(flat);
        }
        if let Some(vlon) = ticklabel_visible_lon {
            wcs.ticklabel_visible_lon = vlon;
        }
        if let Some(vlat) = ticklabel_visible_lat {
            wcs.ticklabel_visible_lat = vlat;
        }
        if let Some(tv_lon) = tick_values_lon_deg {
            wcs.tick_values_lon_deg = if tv_lon.is_empty() {
                None
            } else {
                Some(tv_lon)
            };
        }
        if let Some(tv_lat) = tick_values_lat_deg {
            wcs.tick_values_lat_deg = if tv_lat.is_empty() {
                None
            } else {
                Some(tv_lat)
            };
        }
        if let Some(pos_lon) = ticklabel_position_lon {
            wcs.ticklabel_position_lon = Some(pos_lon.trim().to_ascii_lowercase());
        }
        if let Some(pos_lat) = ticklabel_position_lat {
            wcs.ticklabel_position_lat = Some(pos_lat.trim().to_ascii_lowercase());
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        frame,
        show_grid = true,
        grid_color = None,
        grid_alpha = 0.65,
        grid_linestyle = ":",
        grid_linewidth = 0.6,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None,
        show_top_ticks = true,
        show_right_ticks = true,
        label_lon = None,
        label_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_wcs_overlay(
        &mut self,
        axes_id: usize,
        frame: &str,
        show_grid: bool,
        grid_color: Option<&str>,
        grid_alpha: f32,
        grid_linestyle: &str,
        grid_linewidth: f64,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
        show_top_ticks: bool,
        show_right_ticks: bool,
        label_lon: Option<String>,
        label_lat: Option<String>,
    ) -> PyResult<usize> {
        if !grid_alpha.is_finite() {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        ensure_positive_finite(grid_linewidth, "grid_linewidth")?;
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        let grid_color_hex = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let wcs = self.wcs_mut(axes_id)?;
        let idx = wcs.overlays.len();
        wcs.overlays.push(WcsOverlaySpec {
            frame: frame.to_string(),
            show_grid,
            grid_color_hex,
            grid_alpha,
            grid_linestyle: grid_linestyle.to_string(),
            grid_linewidth,
            spacing_lon_deg,
            spacing_lat_deg,
            formatter_lon: formatter_lon
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            formatter_lat: formatter_lat
                .map(WcsTickFormat::from_spec)
                .unwrap_or_default(),
            show_top_ticks,
            show_right_ticks,
            label_lon,
            label_lat,
        });
        Ok(idx)
    }

    #[pyo3(signature = (
        axes_id,
        overlay_idx,
        frame = None,
        show_grid = None,
        grid_color = None,
        grid_alpha = None,
        grid_linestyle = None,
        grid_linewidth = None,
        spacing_lon_deg = None,
        spacing_lat_deg = None,
        formatter_lon = None,
        formatter_lat = None,
        show_top_ticks = None,
        show_right_ticks = None,
        label_lon = None,
        label_lat = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_wcs_overlay(
        &mut self,
        axes_id: usize,
        overlay_idx: usize,
        frame: Option<&str>,
        show_grid: Option<bool>,
        grid_color: Option<&str>,
        grid_alpha: Option<f32>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        spacing_lon_deg: Option<f64>,
        spacing_lat_deg: Option<f64>,
        formatter_lon: Option<&str>,
        formatter_lat: Option<&str>,
        show_top_ticks: Option<bool>,
        show_right_ticks: Option<bool>,
        label_lon: Option<String>,
        label_lat: Option<String>,
    ) -> PyResult<()> {
        if let Some(a) = grid_alpha
            && !a.is_finite()
        {
            return Err(PyValueError::new_err("grid_alpha must be finite"));
        }
        if let Some(lw) = grid_linewidth {
            ensure_positive_finite(lw, "grid_linewidth")?;
        }
        if let Some(slon) = spacing_lon_deg {
            ensure_positive_finite(slon, "spacing_lon_deg")?;
        }
        if let Some(slat) = spacing_lat_deg {
            ensure_positive_finite(slat, "spacing_lat_deg")?;
        }
        let parsed_color = self.resolve_axes_color_hex(axes_id, grid_color)?;
        let wcs = self.wcs_mut(axes_id)?;
        let overlay = wcs.overlays.get_mut(overlay_idx).ok_or_else(|| {
            PyValueError::new_err(format!("WCS overlay index {overlay_idx} out of range"))
        })?;
        if let Some(f) = frame {
            overlay.frame = f.to_string();
        }
        if let Some(sg) = show_grid {
            overlay.show_grid = sg;
        }
        if let Some(col) = parsed_color {
            overlay.grid_color_hex = Some(col);
        }
        if let Some(a) = grid_alpha {
            overlay.grid_alpha = a;
        }
        if let Some(ls) = grid_linestyle {
            overlay.grid_linestyle = ls.to_string();
        }
        if let Some(lw) = grid_linewidth {
            overlay.grid_linewidth = lw;
        }
        if let Some(slon) = spacing_lon_deg {
            overlay.spacing_lon_deg = Some(slon);
        }
        if let Some(slat) = spacing_lat_deg {
            overlay.spacing_lat_deg = Some(slat);
        }
        if let Some(flon) = formatter_lon {
            overlay.formatter_lon = WcsTickFormat::from_spec(flon);
        }
        if let Some(flat) = formatter_lat {
            overlay.formatter_lat = WcsTickFormat::from_spec(flat);
        }
        if let Some(stt) = show_top_ticks {
            overlay.show_top_ticks = stt;
        }
        if let Some(srt) = show_right_ticks {
            overlay.show_right_ticks = srt;
        }
        if let Some(llon) = label_lon {
            overlay.label_lon = Some(llon);
        }
        if let Some(llat) = label_lat {
            overlay.label_lat = Some(llat);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        major_deg,
        minor_deg,
        pa_deg = 0.0,
        corner = "bottom left",
        facecolor = None,
        edgecolor = None,
        frame = true,
        pad_frac = 0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_wcs_beam(
        &mut self,
        axes_id: usize,
        major_deg: f64,
        minor_deg: f64,
        pa_deg: f64,
        corner: &str,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        frame: bool,
        pad_frac: f64,
    ) -> PyResult<()> {
        ensure_positive_finite(major_deg, "major_deg")?;
        ensure_positive_finite(minor_deg, "minor_deg")?;
        if !pa_deg.is_finite() {
            return Err(PyValueError::new_err("pa_deg must be finite"));
        }
        ensure_non_negative_finite(pad_frac, "pad_frac")?;
        let facecolor_hex = self.resolve_axes_color_hex(axes_id, facecolor)?;
        let edgecolor_hex = self.resolve_axes_color_hex(axes_id, edgecolor)?;
        let wcs = self.wcs_mut(axes_id)?;
        wcs.beam = Some(WcsBeamSpec {
            major_deg,
            minor_deg,
            pa_deg,
            corner: corner.to_string(),
            facecolor_hex,
            edgecolor_hex,
            frame,
            pad_frac,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        length_deg,
        label = None,
        corner = "bottom right",
        color = None,
        linewidth = 1.8,
        frame = true,
        pad_frac = 0.05
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_wcs_scalebar(
        &mut self,
        axes_id: usize,
        length_deg: f64,
        label: Option<String>,
        corner: &str,
        color: Option<&str>,
        linewidth: f64,
        frame: bool,
        pad_frac: f64,
    ) -> PyResult<()> {
        ensure_positive_finite(length_deg, "length_deg")?;
        ensure_positive_finite(linewidth, "linewidth")?;
        ensure_non_negative_finite(pad_frac, "pad_frac")?;
        let color_hex = self.resolve_axes_color_hex(axes_id, color)?;
        let wcs = self.wcs_mut(axes_id)?;
        wcs.scalebar = Some(WcsScalebarSpec {
            length_deg,
            label,
            corner: corner.to_string(),
            color_hex,
            linewidth,
            frame,
            pad_frac,
        });
        Ok(())
    }

    /// Convert pixel `(px, py)` to sky `(ra_deg, dec_deg)` using the axes' native Rust WCS.
    pub fn wcs_pixel_to_world(
        &self,
        axes_id: usize,
        px: f64,
        py: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs.pixel_to_world(px, py)),
            _ => Ok(None),
        }
    }

    /// Convert sky `(ra_deg, dec_deg)` to pixel `(px, py)` using the axes' native Rust WCS.
    pub fn wcs_world_to_pixel(
        &self,
        axes_id: usize,
        ra: f64,
        dec: f64,
    ) -> PyResult<Option<(f64, f64)>> {
        let ax = self.axes_ref(axes_id)?;
        match &ax.projection {
            AxesProjection::Wcs(wcs) => Ok(wcs.world_to_pixel(ra, dec)),
            _ => Ok(None),
        }
    }

    /// Vectorized WCS transform from sky `(lon_deg, lat_deg)` arrays to `(px, py)` NumPy arrays.
    /// Out-of-domain coordinates produce `NaN`.
    #[pyo3(signature = (axes_id, lon, lat, frame = None))]
    pub fn wcs_world_to_pixel_batch<'py>(
        &self,
        py: Python<'py>,
        axes_id: usize,
        lon: PyReadonlyArray1<'py, f64>,
        lat: PyReadonlyArray1<'py, f64>,
        frame: Option<&str>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        let wcs = self.wcs_ref(axes_id)?;
        let lon_view = lon.as_array();
        let lat_view = lat.as_array();
        let n = lon_view.len();
        if lat_view.len() != n {
            return Err(PyValueError::new_err(format!(
                "lon length ({n}) != lat length ({})",
                lat_view.len()
            )));
        }
        let parsed_frame = frame.map(CelestialFrame::parse);
        let mut px_out = Vec::with_capacity(n);
        let mut py_out = Vec::with_capacity(n);
        for (&lo, &la) in lon_view.iter().zip(lat_view.iter()) {
            let res = match parsed_frame {
                Some(src_frame) => wcs.world_to_pixel_in_frame(lo, la, src_frame),
                None => wcs.world_to_pixel(lo, la),
            };
            match res {
                Some((px, py_val)) => {
                    px_out.push(px);
                    py_out.push(py_val);
                }
                None => {
                    px_out.push(f64::NAN);
                    py_out.push(f64::NAN);
                }
            }
        }
        Ok((
            PyArray1::from_vec(py, px_out).unbind(),
            PyArray1::from_vec(py, py_out).unbind(),
        ))
    }

    /// Vectorized WCS transform from pixel `(px, py)` arrays to `(lon_deg, lat_deg)` NumPy arrays.
    /// Out-of-domain coordinates produce `NaN`.
    #[pyo3(signature = (axes_id, px, py, frame = None))]
    pub fn wcs_pixel_to_world_batch<'py>(
        &self,
        py_ctx: Python<'py>,
        axes_id: usize,
        px: PyReadonlyArray1<'py, f64>,
        py: PyReadonlyArray1<'py, f64>,
        frame: Option<&str>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        let wcs = self.wcs_ref(axes_id)?;
        let px_view = px.as_array();
        let py_view = py.as_array();
        let n = px_view.len();
        if py_view.len() != n {
            return Err(PyValueError::new_err(format!(
                "px length ({n}) != py length ({})",
                py_view.len()
            )));
        }
        let parsed_frame = frame.map(CelestialFrame::parse);
        let mut lon_out = Vec::with_capacity(n);
        let mut lat_out = Vec::with_capacity(n);
        for (&px_val, &py_val) in px_view.iter().zip(py_view.iter()) {
            let res = match parsed_frame {
                Some(target_frame) => wcs.pixel_to_world_in_frame(px_val, py_val, target_frame),
                None => wcs.pixel_to_world(px_val, py_val),
            };
            match res {
                Some((lon, lat)) => {
                    lon_out.push(lon);
                    lat_out.push(lat);
                }
                None => {
                    lon_out.push(f64::NAN);
                    lat_out.push(f64::NAN);
                }
            }
        }
        Ok((
            PyArray1::from_vec(py_ctx, lon_out).unbind(),
            PyArray1::from_vec(py_ctx, lat_out).unbind(),
        ))
    }

    #[pyo3(signature = (axes_id, allow_multiple = None))]
    pub fn create_twin_x(
        &mut self,
        axes_id: usize,
        allow_multiple: Option<bool>,
    ) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        if let Some(existing) = &ax.twin_x {
            if allow_multiple == Some(true) {
                let mut twin = AxesSpec::new(new_id, ax.cell);
                twin.twin_kind = Some(TwinKind::TwinX);
                ax.extra_twins.push(twin);
                return Ok(new_id);
            }
            return Ok(existing.id);
        }
        let mut twin = AxesSpec::new(new_id, ax.cell);
        twin.twin_kind = Some(TwinKind::TwinX);
        ax.twin_x = Some(Box::new(twin));
        Ok(new_id)
    }

    #[pyo3(signature = (axes_id, allow_multiple = None))]
    pub fn create_twin_y(
        &mut self,
        axes_id: usize,
        allow_multiple: Option<bool>,
    ) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        if let Some(existing) = &ax.twin_y {
            if allow_multiple == Some(true) {
                let mut twin = AxesSpec::new(new_id, ax.cell);
                twin.twin_kind = Some(TwinKind::TwinY);
                ax.extra_twins.push(twin);
                return Ok(new_id);
            }
            return Ok(existing.id);
        }
        let mut twin = AxesSpec::new(new_id, ax.cell);
        twin.twin_kind = Some(TwinKind::TwinY);
        ax.twin_y = Some(Box::new(twin));
        Ok(new_id)
    }

    #[pyo3(signature = (axes_id, side, axes_frac = None, outward_pt = None))]
    pub fn set_spine_offset(
        &mut self,
        axes_id: usize,
        side: &str,
        axes_frac: Option<f64>,
        outward_pt: Option<f64>,
    ) -> PyResult<()> {
        let side_val = parse_side(side)?;
        if let Some(f) = axes_frac
            && !f.is_finite()
        {
            return Err(PyValueError::new_err("axes_frac must be finite"));
        }
        if let Some(pt) = outward_pt
            && !pt.is_finite()
        {
            return Err(PyValueError::new_err("outward_pt must be finite"));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.config.spine_offsets.retain(|o| o.side != side_val);
        if axes_frac.is_some() || outward_pt.is_some() {
            ax.config.spine_offsets.push(SpineOffset {
                side: side_val,
                axes_frac,
                outward_pt,
            });
        }
        Ok(())
    }

    #[pyo3(signature = (axes_id, side = "r", width_in = None, pad_pt = None, share = None))]
    pub fn create_panel(
        &mut self,
        axes_id: usize,
        side: &str,
        width_in: Option<f64>,
        pad_pt: Option<f64>,
        share: Option<bool>,
    ) -> PyResult<usize> {
        let side_val = parse_side(side)?;
        let w_in = width_in.unwrap_or(self.spec.theme.panel_width_in);
        if !w_in.is_finite() || w_in <= 0.0 {
            return Err(PyValueError::new_err(
                "panel width_in must be positive and finite",
            ));
        }
        let width_pt = inches_to_pt(w_in);
        let default_pad = self
            .spec
            .grid
            .panel_pad_pt
            .unwrap_or(self.spec.theme.panel_pad_em * self.spec.theme.font_size);
        let pad = match pad_pt {
            Some(p) => p,
            None if matches!(side_val, Side::Left) && self.spec.grid.panel_pad_pt.is_none() => {
                default_pad.max(9.0)
            }
            None => default_pad,
        };
        if !pad.is_finite() || pad < 0.0 {
            return Err(PyValueError::new_err(
                "panel pad_pt must be non-negative and finite",
            ));
        }
        let new_id = self.next_axes_id();
        let ax = self.axes_mut(axes_id)?;
        let panel_ax = AxesSpec::new(new_id, ax.cell);
        ax.panels.push(PanelSpec {
            side: side_val,
            width_pt,
            pad_pt: pad,
            axes: Box::new(panel_ax),
            share: share.unwrap_or(true),
        });
        Ok(new_id)
    }

    #[pyo3(signature = (
        axes_id,
        bounds,
        indicate_zoom = true,
        indicator_color = None,
        indicator_linewidth = None,
        indicator_facecolor = None,
        indicator_dashed = false
    ))]
    pub fn create_inset(
        &mut self,
        axes_id: usize,
        bounds: [f64; 4],
        indicate_zoom: bool,
        indicator_color: Option<&str>,
        indicator_linewidth: Option<f64>,
        indicator_facecolor: Option<&str>,
        indicator_dashed: bool,
    ) -> PyResult<usize> {
        if bounds.iter().any(|v| !v.is_finite()) || bounds[2] <= 0.0 || bounds[3] <= 0.0 {
            return Err(PyValueError::new_err(
                "inset bounds [x, y, width, height] must be finite with positive width and height",
            ));
        }
        let new_id = self.next_axes_id();
        let default_ind = self.spec.theme.axes_edgecolor;
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ind_col = match indicator_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => default_ind,
        };
        let ind_fc = match indicator_facecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(active_cycle))?)
            }
            _ => None,
        };
        let inset_ax = AxesSpec::new(new_id, ax.cell);
        ax.insets.push(InsetSpec {
            bounds_frac: bounds,
            indicate_zoom,
            indicator_color: ind_col,
            indicator_linewidth,
            indicator_facecolor: ind_fc,
            indicator_dashed,
            axes: Box::new(inset_ax),
        });
        Ok(new_id)
    }

    #[pyo3(signature = (axes_id, side, tick_values, tick_labels = Vec::new(), label = None))]
    pub fn add_secondary_axis(
        &mut self,
        axes_id: usize,
        side: &str,
        tick_values: Vec<f64>,
        tick_labels: Vec<String>,
        label: Option<String>,
    ) -> PyResult<()> {
        let side_val = parse_side(side)?;
        if tick_values.iter().any(|v| !v.is_finite()) {
            return Err(PyValueError::new_err(
                "secondary axis tick_values must be finite",
            ));
        }
        if !tick_labels.is_empty() && tick_labels.len() != tick_values.len() {
            return Err(PyValueError::new_err(format!(
                "secondary axis tick_labels length ({}) != tick_values length ({})",
                tick_labels.len(),
                tick_values.len()
            )));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.config.secondary_axes.push(SecondaryAxisSpec {
            side: side_val,
            tick_values,
            tick_labels,
            label,
        });
        Ok(())
    }

    pub fn inset_descendant_ids(&self, axes_id: usize) -> PyResult<Vec<usize>> {
        fn collect_subtree_ids(ax: &AxesSpec, out: &mut Vec<usize>) {
            out.push(ax.id);
            if let Some(tx) = &ax.twin_x {
                collect_subtree_ids(tx, out);
            }
            if let Some(ty) = &ax.twin_y {
                collect_subtree_ids(ty, out);
            }
            for twin in &ax.extra_twins {
                collect_subtree_ids(twin, out);
            }
            for panel in &ax.panels {
                collect_subtree_ids(&panel.axes, out);
            }
            for inset in &ax.insets {
                collect_subtree_ids(&inset.axes, out);
            }
        }
        let ax = self.axes_ref(axes_id)?;
        let mut out = Vec::new();
        for inset in &ax.insets {
            collect_subtree_ids(&inset.axes, &mut out);
        }
        Ok(out)
    }

    pub fn descendant_ids(&self, axes_id: usize) -> PyResult<Vec<usize>> {
        fn collect_descendant_ids(ax: &AxesSpec, out: &mut Vec<usize>) {
            if let Some(tx) = &ax.twin_x {
                out.push(tx.id);
                collect_descendant_ids(tx, out);
            }
            if let Some(ty) = &ax.twin_y {
                out.push(ty.id);
                collect_descendant_ids(ty, out);
            }
            for twin in &ax.extra_twins {
                out.push(twin.id);
                collect_descendant_ids(twin, out);
            }
            for panel in &ax.panels {
                out.push(panel.axes.id);
                collect_descendant_ids(&panel.axes, out);
            }
            for inset in &ax.insets {
                out.push(inset.axes.id);
                collect_descendant_ids(&inset.axes, out);
            }
        }
        let ax = self.axes_ref(axes_id)?;
        let mut out = Vec::new();
        collect_descendant_ids(ax, &mut out);
        Ok(out)
    }

    #[pyo3(signature = (axes_id, keep_colormaps = None))]
    pub fn clear_axes(
        &mut self,
        axes_id: usize,
        keep_colormaps: Option<Vec<String>>,
    ) -> PyResult<()> {
        let mut cleared_ids = self.descendant_ids(axes_id)?;
        cleared_ids.push(axes_id);
        {
            let ax = self.axes_mut(axes_id)?;
            ax.series.clear();
            ax.annotations.clear();
            ax.patches.clear();
            ax.insets.clear();
            ax.panels.clear();
            ax.twin_x = None;
            ax.twin_y = None;
            ax.extra_twins.clear();
            ax.external_image = None;
            ax.config = AxesConfig::default();
        }
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Colorbar {
                    target: GuideTarget::Axes(id),
                    ..
                } | GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    ..
                } if cleared_ids.contains(id)
            )
        });
        prune_unused_datashade_colormaps_with_protected(
            &mut self.spec,
            keep_colormaps.as_deref().unwrap_or(&[]),
        );
        Ok(())
    }

    #[pyo3(signature = (keep_colormaps = None))]
    pub fn prune_datashade_colormaps(&mut self, keep_colormaps: Option<Vec<String>>) {
        prune_unused_datashade_colormaps_with_protected(
            &mut self.spec,
            keep_colormaps.as_deref().unwrap_or(&[]),
        );
    }

    pub fn axes_count(&self) -> usize {
        self.spec.axes.len()
    }

    pub fn axes_ids(&self) -> Vec<usize> {
        self.spec.axes.iter().map(|a| a.id).collect()
    }

    pub fn next_cycle_color(&self, axes_id: usize) -> PyResult<String> {
        let ax = self.axes_ref(axes_id)?;
        Ok(ax.next_cycle_color(&self.spec.theme).to_hex())
    }

    #[pyo3(signature = (
        axes_id,
        ltitle = None,
        rtitle = None,
        ultitle = None,
        uctitle = None,
        urtitle = None,
        lltitle = None,
        lctitle = None,
        lrtitle = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_extra_titles(
        &mut self,
        axes_id: usize,
        ltitle: Option<String>,
        rtitle: Option<String>,
        ultitle: Option<String>,
        uctitle: Option<String>,
        urtitle: Option<String>,
        lltitle: Option<String>,
        lctitle: Option<String>,
        lrtitle: Option<String>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if let Some(v) = ltitle {
            ax.config.ltitle = Some(v);
        }
        if let Some(v) = rtitle {
            ax.config.rtitle = Some(v);
        }
        if let Some(v) = ultitle {
            ax.config.ultitle = Some(v);
        }
        if let Some(v) = uctitle {
            ax.config.uctitle = Some(v);
        }
        if let Some(v) = urtitle {
            ax.config.urtitle = Some(v);
        }
        if let Some(v) = lltitle {
            ax.config.lltitle = Some(v);
        }
        if let Some(v) = lctitle {
            ax.config.lctitle = Some(v);
        }
        if let Some(v) = lrtitle {
            ax.config.lrtitle = Some(v);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        title = None,
        title_align = None,
        xlabel = None,
        ylabel = None,
        zlabel = None,
        xlim = None,
        ylim = None,
        zlim = None,
        xscale = None,
        yscale = None,
        zscale = None,
        invert_x = None,
        invert_y = None,
        aspect = None,
        grid_x = None,
        grid_y = None,
        minor_ticks_x = None,
        minor_ticks_y = None,
        spines = None,
        xticks = None,
        yticks = None,
        xticklabels = None,
        yticklabels = None,
        tick_rotation_x = None,
        facecolor = None,
        margin_x = None,
        margin_y = None,
        cycle = None,
        color_norm = None,
        hatch = None,
        grid_minor_x = None,
        grid_minor_y = None,
        tick_rotation_y = None,
        x_tick_loc = None,
        y_tick_loc = None,
        tick_dir_x = None,
        tick_dir_y = None,
        x_bounds = None,
        y_bounds = None,
        x_spine_loc = None,
        y_spine_loc = None,
        xlabel_size = None,
        ylabel_size = None,
        xlabel_color = None,
        ylabel_color = None,
        xlabel_pos = None,
        ylabel_pos = None,
        tick_label_size_x = None,
        tick_label_size_y = None,
        abc = None,
        abcloc = None,
        x_locator = None,
        y_locator = None,
        x_formatter = None,
        y_formatter = None,
        x_color = None,
        y_color = None,
        xtick_len_pt = None,
        ytick_len_pt = None,
        xtick_width_pt = None,
        ytick_width_pt = None,
        title_pad_pt = None,
        title_above = None,
        title_border = None,
        title_bbox = None,
        abc_border = None,
        abc_bbox = None,
        x_spine_bounds = None,
        y_spine_bounds = None,
        inbounds = None,
        xtick_minor_len_pt = None,
        ytick_minor_len_pt = None,
        xtick_loc = None,
        ytick_loc = None,
        xtick_label_loc = None,
        ytick_label_loc = None,
        tick_label_weight_x = None,
        tick_label_weight_y = None,
        grid_linestyle = None,
        grid_linewidth = None,
        grid_alpha = None,
        title_weight = None,
        title_color = None,
        label_pad_x = None,
        label_pad_y = None,
        abc_size = None,
        abc_color = None,
        spine_linewidth = None,
        spine_lw_bottom = None,
        spine_lw_top = None,
        spine_lw_left = None,
        spine_lw_right = None,
        grid_linestyle_x = None,
        grid_linestyle_y = None,
        grid_linewidth_x = None,
        grid_linewidth_y = None,
        grid_alpha_x = None,
        grid_alpha_y = None,
        grid_color_x = None,
        grid_color_y = None,
        xlabel_rotation = None,
        ylabel_rotation = None,
        spine_color_bottom = None,
        spine_color_top = None,
        spine_color_left = None,
        spine_color_right = None,
        tick_color_x = None,
        tick_color_y = None,
        tick_minor_color_x = None,
        tick_minor_color_y = None,
        tick_label_color_x = None,
        tick_label_color_y = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn format_axes(
        &mut self,
        axes_id: usize,
        title: Option<String>,
        title_align: Option<&str>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zlabel: Option<String>,
        xlim: Option<(f64, f64)>,
        ylim: Option<(f64, f64)>,
        zlim: Option<(f64, f64)>,
        xscale: Option<&Bound<'_, PyAny>>,
        yscale: Option<&Bound<'_, PyAny>>,
        zscale: Option<&Bound<'_, PyAny>>,
        invert_x: Option<bool>,
        invert_y: Option<bool>,
        aspect: Option<&Bound<'_, PyAny>>,
        grid_x: Option<bool>,
        grid_y: Option<bool>,
        minor_ticks_x: Option<bool>,
        minor_ticks_y: Option<bool>,
        spines: Option<&Bound<'_, PyAny>>,
        xticks: Option<&Bound<'_, PyAny>>,
        yticks: Option<&Bound<'_, PyAny>>,
        xticklabels: Option<Vec<String>>,
        yticklabels: Option<Vec<String>>,
        tick_rotation_x: Option<f64>,
        facecolor: Option<&str>,
        margin_x: Option<f64>,
        margin_y: Option<f64>,
        cycle: Option<&Bound<'_, PyAny>>,
        color_norm: Option<&Bound<'_, PyAny>>,
        hatch: Option<&str>,
        grid_minor_x: Option<bool>,
        grid_minor_y: Option<bool>,
        tick_rotation_y: Option<f64>,
        x_tick_loc: Option<&str>,
        y_tick_loc: Option<&str>,
        tick_dir_x: Option<&str>,
        tick_dir_y: Option<&str>,
        x_bounds: Option<(f64, f64)>,
        y_bounds: Option<(f64, f64)>,
        x_spine_loc: Option<String>,
        y_spine_loc: Option<String>,
        xlabel_size: Option<f64>,
        ylabel_size: Option<f64>,
        xlabel_color: Option<&str>,
        ylabel_color: Option<&str>,
        xlabel_pos: Option<f64>,
        ylabel_pos: Option<f64>,
        tick_label_size_x: Option<f64>,
        tick_label_size_y: Option<f64>,
        abc: Option<String>,
        abcloc: Option<&str>,
        x_locator: Option<&Bound<'_, PyAny>>,
        y_locator: Option<&Bound<'_, PyAny>>,
        x_formatter: Option<&Bound<'_, PyAny>>,
        y_formatter: Option<&Bound<'_, PyAny>>,
        x_color: Option<&str>,
        y_color: Option<&str>,
        xtick_len_pt: Option<f64>,
        ytick_len_pt: Option<f64>,
        xtick_width_pt: Option<f64>,
        ytick_width_pt: Option<f64>,
        title_pad_pt: Option<f64>,
        title_above: Option<bool>,
        title_border: Option<bool>,
        title_bbox: Option<bool>,
        abc_border: Option<bool>,
        abc_bbox: Option<bool>,
        x_spine_bounds: Option<(f64, f64)>,
        y_spine_bounds: Option<(f64, f64)>,
        inbounds: Option<bool>,
        xtick_minor_len_pt: Option<f64>,
        ytick_minor_len_pt: Option<f64>,
        xtick_loc: Option<&str>,
        ytick_loc: Option<&str>,
        xtick_label_loc: Option<&str>,
        ytick_label_loc: Option<&str>,
        tick_label_weight_x: Option<&str>,
        tick_label_weight_y: Option<&str>,
        grid_linestyle: Option<&str>,
        grid_linewidth: Option<f64>,
        grid_alpha: Option<f64>,
        title_weight: Option<&str>,
        title_color: Option<&str>,
        label_pad_x: Option<f64>,
        label_pad_y: Option<f64>,
        abc_size: Option<f64>,
        abc_color: Option<&str>,
        spine_linewidth: Option<f64>,
        spine_lw_bottom: Option<f64>,
        spine_lw_top: Option<f64>,
        spine_lw_left: Option<f64>,
        spine_lw_right: Option<f64>,
        grid_linestyle_x: Option<&str>,
        grid_linestyle_y: Option<&str>,
        grid_linewidth_x: Option<f64>,
        grid_linewidth_y: Option<f64>,
        grid_alpha_x: Option<f64>,
        grid_alpha_y: Option<f64>,
        grid_color_x: Option<&str>,
        grid_color_y: Option<&str>,
        xlabel_rotation: Option<f64>,
        ylabel_rotation: Option<f64>,
        spine_color_bottom: Option<&str>,
        spine_color_top: Option<&str>,
        spine_color_left: Option<&str>,
        spine_color_right: Option<&str>,
        tick_color_x: Option<&str>,
        tick_color_y: Option<&str>,
        tick_minor_color_x: Option<&str>,
        tick_minor_color_y: Option<&str>,
        tick_label_color_x: Option<&str>,
        tick_label_color_y: Option<&str>,
    ) -> PyResult<()> {
        let default_spines = self.spec.effective_theme().axes_spines;
        let theme_cycle = self.spec.theme.cycle.clone();

        let parsed_title_align = title_align.map(parse_text_align).transpose()?;
        let parsed_xscale = xscale.map(parse_scale_kind).transpose()?;
        let parsed_yscale = yscale.map(parse_scale_kind).transpose()?;
        let parsed_zscale = zscale.map(parse_scale_kind).transpose()?;
        let parsed_aspect = aspect.map(parse_aspect).transpose()?;
        let parsed_xticks = xticks.map(extract_1d_f64).transpose()?;
        let parsed_yticks = yticks.map(extract_1d_f64).transpose()?;
        let parsed_cycle = cycle.map(parse_cycle).transpose()?;
        let parsed_norm = color_norm.map(parse_color_norm).transpose()?;
        let parsed_hatch = hatch.map(parse_hatch).transpose()?;
        let parsed_x_tick_loc = x_tick_loc.map(parse_side).transpose()?;
        let parsed_y_tick_loc = y_tick_loc.map(parse_side).transpose()?;
        let parse_tick_loc = |raw: &str, name: &str| -> PyResult<TickLoc> {
            TickLoc::from_str_spec(raw).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unknown {name}={raw:?}; expected 'bottom', 'top', 'left', 'right', 'both', or 'neither'"
                ))
            })
        };
        let parsed_xtick_loc = xtick_loc
            .map(|s| parse_tick_loc(s, "xtick_loc"))
            .transpose()?;
        let parsed_ytick_loc = ytick_loc
            .map(|s| parse_tick_loc(s, "ytick_loc"))
            .transpose()?;
        let parsed_xtick_label_loc = xtick_label_loc
            .map(|s| parse_tick_loc(s, "xtick_label_loc"))
            .transpose()?;
        let parsed_ytick_label_loc = ytick_label_loc
            .map(|s| parse_tick_loc(s, "ytick_label_loc"))
            .transpose()?;
        let parsed_tick_label_weight_x = tick_label_weight_x.map(parse_font_weight).transpose()?;
        let parsed_tick_label_weight_y = tick_label_weight_y.map(parse_font_weight).transpose()?;
        let parsed_grid_linestyle = grid_linestyle.map(parse_linestyle).transpose()?;
        let parsed_grid_linestyle_x = grid_linestyle_x.map(parse_linestyle).transpose()?;
        let parsed_grid_linestyle_y = grid_linestyle_y.map(parse_linestyle).transpose()?;
        let parsed_title_weight = title_weight.map(parse_font_weight).transpose()?;
        let parsed_tick_dir_x = tick_dir_x.map(parse_tick_direction).transpose()?;
        let parsed_tick_dir_y = tick_dir_y.map(parse_tick_direction).transpose()?;
        let parsed_abcloc = abcloc.map(parse_abc_location).transpose()?;
        let parsed_x_locator = x_locator.map(parse_locator_spec).transpose()?;
        let parsed_y_locator = y_locator.map(parse_locator_spec).transpose()?;
        let parsed_x_formatter = x_formatter.map(parse_formatter_spec).transpose()?;
        let parsed_y_formatter = y_formatter.map(parse_formatter_spec).transpose()?;

        if let Some(v) = xlabel_size {
            ensure_positive_finite(v, "xlabel_size")?;
        }
        if let Some(v) = ylabel_size {
            ensure_positive_finite(v, "ylabel_size")?;
        }
        if let Some(v) = tick_label_size_x {
            ensure_positive_finite(v, "tick_label_size_x")?;
        }
        if let Some(v) = tick_label_size_y {
            ensure_positive_finite(v, "tick_label_size_y")?;
        }
        if let Some((a, b)) = x_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("x_bounds values must be finite"));
        }
        if let Some((a, b)) = y_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("y_bounds values must be finite"));
        }
        if let Some((a, b)) = x_spine_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err(
                "x_spine_bounds values must be finite",
            ));
        }
        if let Some((a, b)) = y_spine_bounds
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err(
                "y_spine_bounds values must be finite",
            ));
        }

        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let parsed_facecolor = facecolor
            .map(|fc| parse_color_spec(fc, Some(active_cycle)))
            .transpose()?;
        let parsed_xlabel_color = xlabel_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_ylabel_color = ylabel_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_x_color = x_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_y_color = y_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_title_color = title_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_abc_color = abc_color
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_grid_color_x = grid_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_grid_color_y = grid_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_bottom = spine_color_bottom
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_top = spine_color_top
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_left = spine_color_left
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spine_color_right = spine_color_right
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_color_x = tick_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_color_y = tick_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_minor_color_x = tick_minor_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_minor_color_y = tick_minor_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_label_color_x = tick_label_color_x
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_tick_label_color_y = tick_label_color_y
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_spines = match spines {
            Some(sp) => Some(parse_spines(
                sp,
                ax.config.spines.unwrap_or(default_spines),
            )?),
            None => None,
        };

        if let Some((a, b)) = xlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("xlim values must be finite"));
        }
        if let Some((a, b)) = ylim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("ylim values must be finite"));
        }
        if let Some((a, b)) = zlim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("zlim values must be finite"));
        }

        if let Some(t) = title {
            ax.config.title = Some(t);
        }
        if let Some(ta) = parsed_title_align {
            ax.config.title_align = ta;
        }
        if let Some(xl) = xlabel {
            ax.config.xlabel = Some(xl);
        }
        if let Some(yl) = ylabel {
            ax.config.ylabel = Some(yl);
        }
        if let Some(zl) = zlabel {
            ax.config.zlabel = Some(zl);
        }
        if let Some(lim) = xlim {
            ax.config.xlim = Some(lim);
        }
        if let Some(lim) = ylim {
            ax.config.ylim = Some(lim);
        }
        if let Some(lim) = zlim {
            ax.config.zlim = Some(lim);
        }
        if let Some(xs) = parsed_xscale {
            ax.config.xscale = xs;
        }
        if let Some(ys) = parsed_yscale {
            ax.config.yscale = ys;
        }
        if let Some(zs) = parsed_zscale {
            ax.config.zscale = zs;
        }
        if let Some(ix) = invert_x {
            ax.config.invert_x = ix;
        }
        if let Some(iy) = invert_y {
            ax.config.invert_y = iy;
        }
        if let Some(asp) = parsed_aspect {
            ax.config.aspect = asp;
        }
        if let Some(gx) = grid_x {
            ax.config.grid_x = Some(gx);
        }
        if let Some(gy) = grid_y {
            ax.config.grid_y = Some(gy);
        }
        if let Some(mx) = minor_ticks_x {
            ax.config.minor_ticks_x = Some(mx);
        }
        if let Some(my) = minor_ticks_y {
            ax.config.minor_ticks_y = Some(my);
        }
        if let Some(sp) = parsed_spines {
            ax.config.spines = Some(sp);
        }
        let has_explicit_xticks = parsed_xticks.is_some();
        let has_explicit_yticks = parsed_yticks.is_some();
        let has_explicit_xticklabels = xticklabels.is_some();
        let has_explicit_yticklabels = yticklabels.is_some();
        if let Some(xt) = parsed_xticks {
            ax.config.xticks = Some(xt);
        }
        if let Some(yt) = parsed_yticks {
            ax.config.yticks = Some(yt);
        }
        if let Some(xtl) = xticklabels {
            ax.config.xticklabels = Some(xtl);
        }
        if let Some(ytl) = yticklabels {
            ax.config.yticklabels = Some(ytl);
        }
        if let Some(rot) = tick_rotation_x {
            ax.config.tick_rotation_x = rot;
        }
        if let Some(fc) = parsed_facecolor {
            ax.config.facecolor = Some(fc);
        }
        if let Some(mx) = margin_x {
            ax.config.margin_x = Some(mx);
        }
        if let Some(my) = margin_y {
            ax.config.margin_y = Some(my);
        }
        if let Some(c) = parsed_cycle {
            ax.config.cycle = Some(c);
        }
        if let Some(cn) = parsed_norm {
            ax.config.color_norm = cn;
        }
        if let Some(ht) = parsed_hatch {
            ax.config.hatch = ht;
        }
        if let Some(gmx) = grid_minor_x {
            ax.config.grid_minor_x = Some(gmx);
        }
        if let Some(gmy) = grid_minor_y {
            ax.config.grid_minor_y = Some(gmy);
        }
        if let Some(rot_y) = tick_rotation_y {
            ax.config.tick_rotation_y = rot_y;
        }
        if let Some(xtl) = parsed_x_tick_loc {
            ax.config.x_tick_loc = Some(xtl);
        }
        if let Some(ytl) = parsed_y_tick_loc {
            ax.config.y_tick_loc = Some(ytl);
        }
        if let Some(tl) = parsed_xtick_loc {
            ax.config.xtick_loc = Some(tl);
            match tl {
                TickLoc::Top => ax.config.x_tick_loc = Some(Side::Top),
                TickLoc::Bottom => ax.config.x_tick_loc = Some(Side::Bottom),
                _ => {}
            }
        }
        if let Some(tl) = parsed_ytick_loc {
            ax.config.ytick_loc = Some(tl);
            match tl {
                TickLoc::Right => ax.config.y_tick_loc = Some(Side::Right),
                TickLoc::Left => ax.config.y_tick_loc = Some(Side::Left),
                _ => {}
            }
        }
        if let Some(tl) = parsed_xtick_label_loc {
            ax.config.xtick_label_loc = Some(tl);
        }
        if let Some(tl) = parsed_ytick_label_loc {
            ax.config.ytick_label_loc = Some(tl);
        }
        if let Some(w) = parsed_tick_label_weight_x {
            ax.config.tick_label_weight_x = Some(w);
        }
        if let Some(w) = parsed_tick_label_weight_y {
            ax.config.tick_label_weight_y = Some(w);
        }
        if let Some(tdx) = parsed_tick_dir_x {
            ax.config.tick_dir_x = Some(tdx);
        }
        if let Some(tdy) = parsed_tick_dir_y {
            ax.config.tick_dir_y = Some(tdy);
        }
        if let Some(xb) = x_spine_bounds.or(x_bounds) {
            ax.config.x_bounds = Some(xb);
        }
        if let Some(yb) = y_spine_bounds.or(y_bounds) {
            ax.config.y_bounds = Some(yb);
        }
        if let Some(xsl) = x_spine_loc {
            ax.config.x_spine_loc = Some(xsl);
        }
        if let Some(ysl) = y_spine_loc {
            ax.config.y_spine_loc = Some(ysl);
        }
        if let Some(xs) = xlabel_size {
            ax.config.xlabel_size = Some(xs);
        }
        if let Some(ys) = ylabel_size {
            ax.config.ylabel_size = Some(ys);
        }
        if let Some(xc) = parsed_xlabel_color {
            ax.config.xlabel_color = Some(xc);
        }
        if let Some(yc) = parsed_ylabel_color {
            ax.config.ylabel_color = Some(yc);
        }
        if let Some(xp) = xlabel_pos
            && xp.is_finite()
        {
            ax.config.xlabel_pos = Some(xp);
        }
        if let Some(yp) = ylabel_pos
            && yp.is_finite()
        {
            ax.config.ylabel_pos = Some(yp);
        }
        if let Some(xr) = xlabel_rotation
            && xr.is_finite()
        {
            ax.config.xlabel_rotation = Some(xr);
        }
        if let Some(yr) = ylabel_rotation
            && yr.is_finite()
        {
            ax.config.ylabel_rotation = Some(yr);
        }
        if let Some(xc) = parsed_x_color {
            ax.config.x_color = Some(xc);
        }
        if let Some(yc) = parsed_y_color {
            ax.config.y_color = Some(yc);
        }
        if let Some(tlsx) = tick_label_size_x {
            ax.config.tick_label_size_x = Some(tlsx);
        }
        if let Some(tlsy) = tick_label_size_y {
            ax.config.tick_label_size_y = Some(tlsy);
        }
        if let Some(abc_str) = abc {
            ax.config.abc_override = if abc_str.is_empty() {
                None
            } else {
                Some(abc_str)
            };
        }
        if let Some(loc) = parsed_abcloc {
            ax.config.abc_loc_override = Some(loc);
        }
        if let Some(xl) = parsed_x_locator {
            ax.config.x_locator = Some(xl);
            if !has_explicit_xticks {
                ax.config.xticks = None;
                if !has_explicit_xticklabels {
                    ax.config.xticklabels = None;
                }
            }
        }
        if let Some(yl) = parsed_y_locator {
            ax.config.y_locator = Some(yl);
            if !has_explicit_yticks {
                ax.config.yticks = None;
                if !has_explicit_yticklabels {
                    ax.config.yticklabels = None;
                }
            }
        }
        if let Some(xf) = parsed_x_formatter {
            ax.config.x_formatter = Some(xf);
            if !has_explicit_xticklabels {
                ax.config.xticklabels = None;
            }
        }
        if let Some(yf) = parsed_y_formatter {
            ax.config.y_formatter = Some(yf);
            if !has_explicit_yticklabels {
                ax.config.yticklabels = None;
            }
        }
        if let Some(v) = xtick_len_pt {
            ensure_non_negative_finite(v, "xtick_len_pt")?;
            ax.config.xtick_len_pt = Some(v);
        }
        if let Some(v) = ytick_len_pt {
            ensure_non_negative_finite(v, "ytick_len_pt")?;
            ax.config.ytick_len_pt = Some(v);
        }
        if let Some(v) = xtick_minor_len_pt {
            ensure_non_negative_finite(v, "xtick_minor_len_pt")?;
            ax.config.xtick_minor_len_pt = Some(v);
        }
        if let Some(v) = ytick_minor_len_pt {
            ensure_non_negative_finite(v, "ytick_minor_len_pt")?;
            ax.config.ytick_minor_len_pt = Some(v);
        }
        if let Some(v) = xtick_width_pt {
            ensure_positive_finite(v, "xtick_width_pt")?;
            ax.config.xtick_width_pt = Some(v);
        }
        if let Some(v) = ytick_width_pt {
            ensure_positive_finite(v, "ytick_width_pt")?;
            ax.config.ytick_width_pt = Some(v);
        }
        if let Some(v) = title_pad_pt {
            ensure_non_negative_finite(v, "title_pad_pt")?;
            ax.config.title_pad_pt = Some(v);
        }
        if let Some(v) = title_above {
            ax.config.title_above = v;
        }
        if let Some(v) = title_border {
            ax.config.title_border = v;
        }
        if let Some(v) = title_bbox {
            ax.config.title_bbox = v;
        }
        if let Some(v) = abc_border {
            ax.config.abc_border = v;
        }
        if let Some(v) = abc_bbox {
            ax.config.abc_bbox = v;
        }
        if let Some(ib) = inbounds {
            ax.config.inbounds = ib;
        }
        if let Some(gls) = parsed_grid_linestyle {
            ax.config.grid_linestyle = Some(gls);
        }
        if let Some(v) = grid_linewidth {
            ensure_non_negative_finite(v, "grid_linewidth")?;
            ax.config.grid_linewidth = Some(v);
        }
        if let Some(v) = grid_alpha {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "grid_alpha must be in [0.0, 1.0], got {v}"
                )));
            }
            ax.config.grid_alpha = Some(v);
        }
        if let Some(tw) = parsed_title_weight {
            ax.config.title_weight = Some(tw);
        }
        if let Some(tc) = parsed_title_color {
            ax.config.title_color = Some(tc);
        }
        if let Some(v) = label_pad_x {
            ensure_non_negative_finite(v, "label_pad_x")?;
            ax.config.label_pad_x = Some(v);
        }
        if let Some(v) = label_pad_y {
            ensure_non_negative_finite(v, "label_pad_y")?;
            ax.config.label_pad_y = Some(v);
        }
        if let Some(v) = abc_size {
            ensure_positive_finite(v, "abc_size")?;
            ax.config.abc_size = Some(v);
        }
        if let Some(ac) = parsed_abc_color {
            ax.config.abc_color = Some(ac);
        }
        if let Some(v) = spine_linewidth {
            ensure_non_negative_finite(v, "spine_linewidth")?;
            ax.config.spine_linewidth = Some(v);
        }
        if let Some(v) = spine_lw_bottom {
            ensure_non_negative_finite(v, "spine_lw_bottom")?;
            ax.config.spine_lw_bottom = Some(v);
        }
        if let Some(v) = spine_lw_top {
            ensure_non_negative_finite(v, "spine_lw_top")?;
            ax.config.spine_lw_top = Some(v);
        }
        if let Some(v) = spine_lw_left {
            ensure_non_negative_finite(v, "spine_lw_left")?;
            ax.config.spine_lw_left = Some(v);
        }
        if let Some(v) = spine_lw_right {
            ensure_non_negative_finite(v, "spine_lw_right")?;
            ax.config.spine_lw_right = Some(v);
        }
        if let Some(gls) = parsed_grid_linestyle_x {
            ax.config.grid_linestyle_x = Some(gls);
        }
        if let Some(gls) = parsed_grid_linestyle_y {
            ax.config.grid_linestyle_y = Some(gls);
        }
        if let Some(v) = grid_linewidth_x {
            ensure_non_negative_finite(v, "grid_linewidth_x")?;
            ax.config.grid_linewidth_x = Some(v);
        }
        if let Some(v) = grid_linewidth_y {
            ensure_non_negative_finite(v, "grid_linewidth_y")?;
            ax.config.grid_linewidth_y = Some(v);
        }
        if let Some(v) = grid_alpha_x {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "grid_alpha_x must be in [0.0, 1.0], got {v}"
                )));
            }
            ax.config.grid_alpha_x = Some(v);
        }
        if let Some(v) = grid_alpha_y {
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                return Err(PyValueError::new_err(format!(
                    "grid_alpha_y must be in [0.0, 1.0], got {v}"
                )));
            }
            ax.config.grid_alpha_y = Some(v);
        }
        if let Some(c) = parsed_grid_color_x {
            ax.config.grid_color_x = Some(c);
        }
        if let Some(c) = parsed_grid_color_y {
            ax.config.grid_color_y = Some(c);
        }
        if let Some(c) = parsed_spine_color_bottom {
            ax.config.spine_color_bottom = Some(c);
        }
        if let Some(c) = parsed_spine_color_top {
            ax.config.spine_color_top = Some(c);
        }
        if let Some(c) = parsed_spine_color_left {
            ax.config.spine_color_left = Some(c);
        }
        if let Some(c) = parsed_spine_color_right {
            ax.config.spine_color_right = Some(c);
        }
        if let Some(c) = parsed_tick_color_x {
            ax.config.tick_color_x = Some(c);
        }
        if let Some(c) = parsed_tick_color_y {
            ax.config.tick_color_y = Some(c);
        }
        if let Some(c) = parsed_tick_minor_color_x {
            ax.config.tick_minor_color_x = Some(c);
        }
        if let Some(c) = parsed_tick_minor_color_y {
            ax.config.tick_minor_color_y = Some(c);
        }
        if let Some(c) = parsed_tick_label_color_x {
            ax.config.tick_label_color_x = Some(c);
        }
        if let Some(c) = parsed_tick_label_color_y {
            ax.config.tick_label_color_y = Some(c);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        label = None,
        color = None,
        linewidth = None,
        linestyle = None,
        marker = None,
        markersize = None,
        markerfacecolor = None,
        markeredgecolor = None,
        markeredgewidth = None,
        alpha = 1.0,
        step = None,
        zorder = None,
        dash_pattern = None,
        dash_offset = None,
        capstyle = None,
        bounds_override = None,
        exclude_from_bounds = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_line(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        label: Option<String>,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        marker: Option<&str>,
        markersize: Option<f64>,
        markerfacecolor: Option<&str>,
        markeredgecolor: Option<&str>,
        markeredgewidth: Option<f64>,
        alpha: f32,
        step: Option<&str>,
        zorder: Option<i32>,
        dash_pattern: Option<Vec<f64>>,
        dash_offset: Option<f64>,
        capstyle: Option<&str>,
        bounds_override: Option<([f64; 2], [f64; 2])>,
        exclude_from_bounds: bool,
    ) -> PyResult<usize> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Line: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle)
            .clone();
        let parse_opt_col = |raw: Option<&str>| -> PyResult<Option<Color>> {
            match raw {
                None => Ok(None),
                Some(s) => {
                    let t = s.trim();
                    if t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("transparent") {
                        Ok(Some(Color::TRANSPARENT))
                    } else {
                        Ok(Some(parse_color_spec(t, Some(&cycle))?))
                    }
                }
            }
        };
        let mfc = parse_opt_col(markerfacecolor)?;
        let mec = match parse_opt_col(markeredgecolor)? {
            Some(c) => Some(c),
            None if mfc.is_some() => Some(col),
            None => None,
        };
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::None);
        let st = step
            .map(parse_step_mode)
            .transpose()?
            .unwrap_or(StepMode::None);
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);
        let parsed_capstyle = capstyle.map(parse_line_cap).transpose()?;
        if let Some(ref pat) = dash_pattern
            && pat.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(PyValueError::new_err(
                "dash_pattern must contain only finite positive values",
            ));
        }
        if let Some(off) = dash_offset
            && !off.is_finite()
        {
            return Err(PyValueError::new_err("dash_offset must be finite"));
        }

        let ax = self.axes_mut(axes_id)?;
        let idx = ax.series.len();
        let z = zorder.unwrap_or(idx as i32);
        ax.series.push(SeriesSpec::Line {
            x: xv,
            y: yv,
            label,
            color: col,
            linewidth: lw,
            linestyle: ls,
            dash_pattern,
            dash_offset,
            capstyle: parsed_capstyle,
            marker: mk,
            markersize: ms,
            markerfacecolor: mfc,
            markeredgecolor: mec,
            markeredgewidth,
            alpha,
            step: st,
            zorder: z,
            bounds_override,
            exclude_from_bounds,
        });
        Ok(idx)
    }

    pub fn set_series_step(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        step: Option<&str>,
    ) -> PyResult<()> {
        let st = step
            .map(parse_step_mode)
            .transpose()?
            .unwrap_or(StepMode::None);
        let ax = self.axes_mut(axes_id)?;
        let Some(series) = ax.series.get_mut(series_idx) else {
            return Err(PyValueError::new_err(format!(
                "series index {series_idx} out of range"
            )));
        };
        if let SeriesSpec::Line { step: s, .. } = series {
            *s = st;
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        sizes = None,
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        marker = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_len = None,
        source_indices = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_scatter(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        sizes: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        source_len: Option<usize>,
        source_indices: Option<Vec<usize>>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Scatter: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        if let Some(slen) = source_len
            && slen < xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "Scatter: source_len ({slen}) < x length ({})",
                xv.len()
            )));
        }
        if let Some(ref idxs) = source_indices {
            if idxs.len() != xv.len() {
                return Err(PyValueError::new_err(format!(
                    "Scatter: source_indices length ({}) != x length ({})",
                    idxs.len(),
                    xv.len()
                )));
            }
            if let Some(slen) = source_len
                && idxs.iter().any(|&i| i >= slen)
            {
                return Err(PyValueError::new_err(format!(
                    "Scatter: source_indices contains index >= source_len ({slen})"
                )));
            }
        }
        let default_area = self.spec.theme.marker_size * self.spec.theme.marker_size;
        let sizes_vec = match sizes {
            Some(s_obj) => {
                if let Ok(scalar) = s_obj.extract::<f64>() {
                    vec![scalar]
                } else {
                    let v = extract_1d_f64(s_obj)?;
                    if !v.is_empty() && v.len() != 1 && v.len() != xv.len() {
                        return Err(PyValueError::new_err(format!(
                            "Scatter: sizes length ({}) incompatible with x length ({})",
                            v.len(),
                            xv.len()
                        )));
                    }
                    v
                }
            }
            None => vec![default_area],
        };
        let cv = c_values.map(extract_1d_f64).transpose()?;
        if let Some(ref cvec) = cv
            && cvec.len() != xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "Scatter: c_values length ({}) != x length ({})",
                cvec.len(),
                xv.len()
            )));
        }
        if let Some(ref cm) = colormap {
            self.validate_colormap(cm)?;
        }
        let resolved_cmap = if cv.is_some() {
            Some(colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone()))
        } else {
            colormap
        };
        let col = self.resolve_axes_color(axes_id, color)?;
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::Circle);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|s| parse_color_spec(s, Some(cycle)))
            .transpose()?;
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Scatter {
            x: xv,
            y: yv,
            sizes: sizes_vec,
            color: col,
            c_values: cv,
            colormap: resolved_cmap,
            vmin,
            vmax,
            marker: mk,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            label,
            zorder: z,
            source_len,
            source_indices,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        positions,
        heights,
        width = 0.8,
        bottoms = None,
        horizontal = false,
        color = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        category_labels = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bar(
        &mut self,
        axes_id: usize,
        positions: &Bound<'_, PyAny>,
        heights: &Bound<'_, PyAny>,
        width: f64,
        bottoms: Option<&Bound<'_, PyAny>>,
        horizontal: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        category_labels: Option<Vec<String>>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        let pos = extract_1d_f64(positions)?;
        let h = extract_1d_f64(heights)?;
        if pos.len() != h.len() {
            return Err(PyValueError::new_err(format!(
                "Bar: positions length ({}) != heights length ({})",
                pos.len(),
                h.len()
            )));
        }
        let bots = bottoms
            .map(|b| extract_scalar_or_1d_f64(b, h.len()))
            .transpose()?;
        if let Some(ref bvec) = bots
            && bvec.len() != h.len()
        {
            return Err(PyValueError::new_err(format!(
                "Bar: bottoms length ({}) != heights length ({})",
                bvec.len(),
                h.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let default_ec = Some(self.spec.theme.patch_edgecolor);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => Some(parse_color_spec(s, Some(cycle))?),
            None => default_ec,
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Bar {
            positions: pos,
            heights: h,
            bottoms: bots,
            width,
            horizontal,
            color: col,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            label,
            category_labels,
            hatch: ht,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        values,
        bins = None,
        range = None,
        density = false,
        cumulative = false,
        horizontal = false,
        color = None,
        edgecolor = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_histogram(
        &mut self,
        axes_id: usize,
        values: &Bound<'_, PyAny>,
        bins: Option<usize>,
        range: Option<(f64, f64)>,
        density: bool,
        cumulative: bool,
        horizontal: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        let vals = extract_1d_f64(values)?;
        let col = self.resolve_axes_color(axes_id, color)?;
        let default_ec = Some(self.spec.theme.patch_edgecolor);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => Some(parse_color_spec(s, Some(cycle))?),
            None => default_ec,
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Histogram {
            values: vals,
            bins: bins.unwrap_or(0),
            range,
            density,
            cumulative,
            horizontal,
            color: col,
            edgecolor: ec,
            alpha,
            label,
            hatch: ht,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        positions = None,
        width = 0.5,
        horizontal = false,
        show_fliers = true,
        show_means = false,
        color = None,
        edgecolor = None,
        alpha = 0.8,
        label = None,
        labels = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_boxplot(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        positions: Option<&Bound<'_, PyAny>>,
        width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        alpha: f32,
        label: Option<String>,
        labels: Option<Vec<Option<String>>>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => extract_1d_f64(p)?,
            None => (1..=n).map(|i| i as f64).collect(),
        };
        if pos.len() != n {
            return Err(PyValueError::new_err(format!(
                "BoxPlot: positions length ({}) != groups count ({n})",
                pos.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => parse_color_spec(s, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let box_groups = raw_groups
            .into_iter()
            .enumerate()
            .map(|(i, values)| BoxGroupData {
                label: labels.as_ref().and_then(|ls| ls.get(i).cloned().flatten()),
                values,
            })
            .collect();

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::BoxPlot {
            groups: box_groups,
            positions: pos,
            width,
            horizontal,
            show_fliers,
            show_means,
            color: col,
            edgecolor: ec,
            alpha,
            label,
            hatch: ht,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        positions = None,
        width = 0.7,
        horizontal = false,
        show_box = true,
        show_median = true,
        color = None,
        edgecolor = None,
        alpha = 0.75,
        label = None,
        labels = None,
        zorder = None,
        side = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_violinplot(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        positions: Option<&Bound<'_, PyAny>>,
        width: f64,
        horizontal: bool,
        show_box: bool,
        show_median: bool,
        color: Option<&str>,
        edgecolor: Option<&str>,
        alpha: f32,
        label: Option<String>,
        labels: Option<Vec<Option<String>>>,
        zorder: Option<i32>,
        side: Option<&str>,
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => extract_1d_f64(p)?,
            None => (1..=n).map(|i| i as f64).collect(),
        };
        if pos.len() != n {
            return Err(PyValueError::new_err(format!(
                "ViolinPlot: positions length ({}) != groups count ({n})",
                pos.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(s) => parse_color_spec(s, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let violin_groups = raw_groups
            .into_iter()
            .enumerate()
            .map(|(i, values)| ViolinGroupData {
                label: labels.as_ref().and_then(|ls| ls.get(i).cloned().flatten()),
                values,
            })
            .collect();

        let parsed_side = match side {
            Some(s) => plotato_core::ViolinSide::from_name(s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => plotato_core::ViolinSide::Both,
        };
        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::ViolinPlot {
            groups: violin_groups,
            positions: pos,
            width,
            horizontal,
            side: parsed_side,
            show_box,
            show_median,
            color: col,
            edgecolor: ec,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        labels = None,
        positions = None,
        max_width = 0.72,
        marker_size = 22.0,
        alpha = 0.85,
        horizontal = false,
        seed = 0,
        colors = None,
        edgecolor = None,
        edgewidth = 0.0,
        point_radius = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_beeswarm(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        positions: Option<&Bound<'_, PyAny>>,
        max_width: f64,
        marker_size: f64,
        alpha: f32,
        horizontal: bool,
        seed: u64,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        edgewidth: f64,
        point_radius: Option<f64>,
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => {
                let v = extract_1d_f64(p)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "Beeswarm: positions length ({}) != groups count ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let owned_labels: Vec<String> = match labels {
            Some(ls) => ls,
            None => vec![String::new(); n],
        };
        let group_refs: Vec<(&str, &[f64])> = raw_groups
            .iter()
            .enumerate()
            .map(|(i, vals)| {
                let lbl = owned_labels.get(i).map(String::as_str).unwrap_or("");
                (lbl, vals.as_slice())
            })
            .collect();

        let cfg = BeeswarmConfig {
            max_width,
            marker_size,
            alpha,
            point_radius,
            horizontal,
            seed,
            positions: pos,
            colors: parsed_colors,
            edgecolor: ec,
            edgewidth,
            ..BeeswarmConfig::default()
        };

        let ax = self.axes_mut(axes_id)?;
        apply_beeswarm_with_theme(ax, &group_refs, &cfg, &theme);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        labels = None,
        horizontal = true,
        width = 0.38,
        box_width = 0.10,
        cloud_offset = 0.07,
        rain_offset = 0.24,
        jitter = 0.10,
        cloud_alpha = 0.68,
        rain_alpha = 0.72,
        box_alpha = 0.92,
        marker_size = 14.0,
        show_cloud = true,
        show_box = true,
        show_rain = true,
        show_means = false,
        kde_points = 128,
        seed = 0,
        positions = None,
        colors = None,
        edgecolor = None,
        edgewidth = 1.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_raincloud(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        horizontal: bool,
        width: f64,
        box_width: f64,
        cloud_offset: f64,
        rain_offset: f64,
        jitter: f64,
        cloud_alpha: f32,
        rain_alpha: f32,
        box_alpha: f32,
        marker_size: f64,
        show_cloud: bool,
        show_box: bool,
        show_rain: bool,
        show_means: bool,
        kde_points: usize,
        seed: u64,
        positions: Option<&Bound<'_, PyAny>>,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        edgewidth: f64,
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let pos = match positions {
            Some(p) => {
                let v = extract_1d_f64(p)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "positions length ({}) != number of groups ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        if let Some(ref ls) = labels
            && ls.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "labels length ({}) != number of groups ({n})",
                ls.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = match edgecolor {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let owned_labels: Vec<String> = labels.unwrap_or_else(|| vec![String::new(); n]);
        let group_refs: Vec<(&str, &[f64])> = raw_groups
            .iter()
            .enumerate()
            .map(|(i, vals)| {
                let lbl = owned_labels.get(i).map(String::as_str).unwrap_or("");
                (lbl, vals.as_slice())
            })
            .collect();

        let cfg = RaincloudConfig {
            horizontal,
            width,
            box_width,
            cloud_offset,
            rain_offset,
            jitter,
            cloud_alpha,
            rain_alpha,
            box_alpha,
            marker_size,
            show_cloud,
            show_box,
            show_rain,
            show_means,
            kde_points,
            seed,
            positions: pos,
            colors: parsed_colors,
            edgecolor: ec,
            edgewidth,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_raincloud(ax, &group_refs, &cfg, &theme);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        labels = None,
        overlap = 1.5,
        bandwidth = None,
        show_medians = false,
        cmap = None,
        colors = None,
        alpha = 0.85,
        edgecolor = None,
        linewidth = 1.1,
        kde_points = 160,
        normalize_each = true,
        baseline_step = 1.0,
        positions = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ridgeline(
        &mut self,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        overlap: f64,
        bandwidth: Option<f64>,
        show_medians: bool,
        cmap: Option<&str>,
        colors: Option<Vec<String>>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: f64,
        kde_points: usize,
        normalize_each: bool,
        baseline_step: f64,
        positions: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let raw_groups = extract_grouped_1d(groups)?;
        let n = raw_groups.len();
        let has_any_finite = raw_groups.iter().any(|g| g.iter().any(|v| v.is_finite()));
        if n == 0 || !has_any_finite {
            return Err(PyValueError::new_err("No valid distributions to plot"));
        }
        if let Some(ref ls) = labels
            && ls.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "Number of labels ({}) must match number of distributions ({n})",
                ls.len()
            )));
        }
        let pos = match positions {
            Some(p) => {
                let v = extract_1d_f64(p)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "Number of positions ({}) must match number of distributions ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        if let Some(bw) = bandwidth
            && (!bw.is_finite() || bw <= 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "bandwidth must be a positive finite number, got {bw}"
            )));
        }
        if !overlap.is_finite() || overlap <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "overlap must be a positive finite number, got {overlap}"
            )));
        }

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let cmap_owned = cmap
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);
        if parsed_colors.is_none()
            && let Some(ref cm_name) = cmap_owned
        {
            let cm = self
                .spec
                .resolve_colormap(cm_name)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let cols = (0..n)
                .map(|i| {
                    let t = if n == 1 {
                        0.5
                    } else {
                        0.08 + 0.84 * (i as f64 / (n - 1) as f64)
                    };
                    cm.sample(t)
                })
                .collect();
            parsed_colors = Some(cols);
        }
        let ec = match edgecolor {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let owned_labels: Vec<String> = labels.unwrap_or_else(|| vec![String::new(); n]);
        let group_refs: Vec<(&str, &[f64])> = raw_groups
            .iter()
            .enumerate()
            .map(|(i, vals)| {
                let lbl = owned_labels.get(i).map(String::as_str).unwrap_or("");
                (lbl, vals.as_slice())
            })
            .collect();

        let cfg = RidgelineConfig {
            overlap,
            bandwidth,
            show_medians,
            colormap: cmap_owned,
            colors: parsed_colors,
            alpha,
            edgecolor: ec,
            linewidth,
            kde_points,
            normalize_each,
            baseline_step,
            positions: pos,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_ridgeline(ax, &group_refs, &cfg, &theme);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        categories,
        hue_labels,
        hue_groups,
        group_width = 0.78,
        horizontal = false,
        show_fliers = true,
        show_means = false,
        alpha = 0.8,
        category_centers = None,
        colors = None,
        edgecolor = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_grouped_boxplot(
        &mut self,
        axes_id: usize,
        categories: Vec<String>,
        hue_labels: Vec<String>,
        hue_groups: &Bound<'_, PyAny>,
        group_width: f64,
        horizontal: bool,
        show_fliers: bool,
        show_means: bool,
        alpha: f32,
        category_centers: Option<&Bound<'_, PyAny>>,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let raw_hues = extract_grouped_2d(hue_groups)?;
        if raw_hues.len() != hue_labels.len() {
            return Err(PyValueError::new_err(format!(
                "GroupedBoxPlot: hue_labels length ({}) != hue_groups count ({})",
                hue_labels.len(),
                raw_hues.len()
            )));
        }
        let centers = match category_centers {
            Some(c) => Some(extract_1d_f64(c)?),
            None => None,
        };
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);

        let cat_refs: Vec<&str> = categories.iter().map(String::as_str).collect();
        let per_hue_slices: Vec<Vec<&[f64]>> = raw_hues
            .iter()
            .map(|cat_list| cat_list.iter().map(Vec::as_slice).collect())
            .collect();
        let hue_refs: Vec<(&str, &[&[f64]])> = hue_labels
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let cfg = GroupedBoxConfig {
            group_width,
            horizontal,
            show_fliers,
            show_means,
            alpha,
            category_centers: centers,
            colors: parsed_colors,
            edgecolor: ec,
            hatch: ht,
            zorder,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_grouped_boxplot(ax, &cat_refs, &hue_refs, &cfg, &theme);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        categories,
        hue_labels,
        hue_groups,
        group_width = 0.80,
        horizontal = false,
        show_box = true,
        show_median = true,
        alpha = 0.75,
        category_centers = None,
        colors = None,
        edgecolor = None,
        zorder = None,
        side = None,
        split = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_grouped_violin(
        &mut self,
        axes_id: usize,
        categories: Vec<String>,
        hue_labels: Vec<String>,
        hue_groups: &Bound<'_, PyAny>,
        group_width: f64,
        horizontal: bool,
        show_box: bool,
        show_median: bool,
        alpha: f32,
        category_centers: Option<&Bound<'_, PyAny>>,
        colors: Option<Vec<String>>,
        edgecolor: Option<&str>,
        zorder: Option<i32>,
        side: Option<&str>,
        split: bool,
    ) -> PyResult<()> {
        let raw_hues = extract_grouped_2d(hue_groups)?;
        if raw_hues.len() != hue_labels.len() {
            return Err(PyValueError::new_err(format!(
                "GroupedViolinPlot: hue_labels length ({}) != hue_groups count ({})",
                hue_labels.len(),
                raw_hues.len()
            )));
        }
        let centers = match category_centers {
            Some(c) => Some(extract_1d_f64(c)?),
            None => None,
        };
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(cols) => {
                let mut out = Vec::with_capacity(cols.len());
                for c in &cols {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                Some(out)
            }
            None => None,
        };
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;

        let cat_refs: Vec<&str> = categories.iter().map(String::as_str).collect();
        let per_hue_slices: Vec<Vec<&[f64]>> = raw_hues
            .iter()
            .map(|cat_list| cat_list.iter().map(Vec::as_slice).collect())
            .collect();
        let hue_refs: Vec<(&str, &[&[f64]])> = hue_labels
            .iter()
            .zip(per_hue_slices.iter())
            .map(|(lbl, slices)| (lbl.as_str(), slices.as_slice()))
            .collect();

        let parsed_side = match side {
            Some(s) => plotato_core::ViolinSide::from_name(s)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            None => plotato_core::ViolinSide::Both,
        };
        let cfg = GroupedViolinConfig {
            group_width,
            horizontal,
            side: parsed_side,
            split,
            show_box,
            show_median,
            alpha,
            category_centers: centers,
            colors: parsed_colors,
            edgecolor: ec,
            zorder,
        };

        let ax = self.axes_mut(axes_id)?;
        apply_grouped_violin(ax, &cat_refs, &hue_refs, &cfg, &theme);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y1,
        y2 = None,
        color = None,
        alpha = 0.35,
        edgecolor = None,
        edgewidth = None,
        label = None,
        zorder = None,
        hatch = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_fill_between(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y1: &Bound<'_, PyAny>,
        y2: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
        hatch: Option<&str>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let y1v = extract_1d_f64(y1)?;
        let y2v = match y2 {
            Some(obj) => extract_scalar_or_1d_f64(obj, xv.len())?,
            None => vec![0.0; xv.len()],
        };
        if xv.len() != y1v.len() || xv.len() != y2v.len() {
            return Err(PyValueError::new_err(format!(
                "FillBetween: lengths x={}, y1={}, y2={} do not match",
                xv.len(),
                y1v.len(),
                y2v.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|s| parse_color_spec(s, Some(cycle)))
            .transpose()?;
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::FillBetween {
            x: xv,
            y1: y1v,
            y2: y2v,
            color: col,
            alpha,
            edgecolor: ec,
            edgewidth: ew,
            label,
            hatch: ht,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        xerr = None,
        yerr = None,
        color = None,
        linewidth = None,
        capsize = 3.0,
        marker = None,
        markersize = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        yerr_low = None,
        xerr_low = None,
        ecolor = None,
        elinewidth = None,
        capthick = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_errorbar(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        xerr: Option<&Bound<'_, PyAny>>,
        yerr: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        linewidth: Option<f64>,
        capsize: f64,
        marker: Option<&str>,
        markersize: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        yerr_low: Option<&Bound<'_, PyAny>>,
        xerr_low: Option<&Bound<'_, PyAny>>,
        ecolor: Option<&str>,
        elinewidth: Option<f64>,
        capthick: Option<f64>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let xe = xerr
            .map(|o| extract_scalar_or_1d_f64(o, xv.len()))
            .transpose()?;
        if let Some(ref xev) = xe
            && xev.len() != xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: xerr length ({}) != x length ({})",
                xev.len(),
                xv.len()
            )));
        }
        let ye = yerr
            .map(|o| extract_scalar_or_1d_f64(o, yv.len()))
            .transpose()?;
        if let Some(ref yev) = ye
            && yev.len() != yv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: yerr length ({}) != y length ({})",
                yev.len(),
                yv.len()
            )));
        }
        let xel = xerr_low
            .map(|o| extract_scalar_or_1d_f64(o, xv.len()))
            .transpose()?;
        if let Some(ref xev) = xel
            && xev.len() != xv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: xerr_low length ({}) != x length ({})",
                xev.len(),
                xv.len()
            )));
        }
        let yel = yerr_low
            .map(|o| extract_scalar_or_1d_f64(o, yv.len()))
            .transpose()?;
        if let Some(ref yev) = yel
            && yev.len() != yv.len()
        {
            return Err(PyValueError::new_err(format!(
                "ErrorBar: yerr_low length ({}) != y length ({})",
                yev.len(),
                yv.len()
            )));
        }
        if let Some(ew) = elinewidth {
            ensure_non_negative_finite(ew, "elinewidth")?;
        }
        if let Some(ct) = capthick {
            ensure_non_negative_finite(ct, "capthick")?;
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle)
            .clone();
        let parsed_ecolor = ecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let mk = marker
            .map(parse_marker)
            .transpose()?
            .unwrap_or(MarkerShape::Circle);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::ErrorBar {
            x: xv,
            y: yv,
            xerr: xe,
            yerr: ye,
            xerr_low: xel,
            yerr_low: yel,
            color: col,
            ecolor: parsed_ecolor,
            linewidth: lw,
            elinewidth,
            capsize,
            capthick,
            marker: mk,
            markersize: ms,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        data,
        extent = None,
        colormap = None,
        vmin = None,
        vmax = None,
        origin_lower = false,
        interpolation = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_image(
        &mut self,
        axes_id: usize,
        data: &Bound<'_, PyAny>,
        extent: Option<[f64; 4]>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        origin_lower: bool,
        interpolation: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let (flat, nrows, ncols) = extract_2d_f64(data)?;
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let interp = interpolation
            .map(parse_interpolation)
            .transpose()?
            .unwrap_or(plotato_core::Interpolation::Nearest);

        let ax = self.axes_mut(axes_id)?;
        let z = zorder.unwrap_or(0);
        ax.series.push(SeriesSpec::Image {
            data: flat,
            nrows,
            ncols,
            extent,
            colormap: cmap,
            vmin,
            vmax,
            origin_lower,
            interpolation: interp,
            alpha,
            label,
            zorder: z,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x_edges,
        y_edges,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        label = None,
        zorder = None,
        edgecolor = None,
        linewidth = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quadmesh(
        &mut self,
        axes_id: usize,
        x_edges: &Bound<'_, PyAny>,
        y_edges: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
    ) -> PyResult<()> {
        let xe = extract_1d_f64(x_edges)?;
        let ye = extract_1d_f64(y_edges)?;
        let (z_flat, nrows, ncols) = extract_2d_f64(z)?;
        if xe.len() != ncols + 1 || ye.len() != nrows + 1 {
            return Err(PyValueError::new_err(format!(
                "QuadMesh: expected x_edges len {} and y_edges len {}, got {} and {}",
                ncols + 1,
                nrows + 1,
                xe.len(),
                ye.len()
            )));
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        if let Some(lw) = linewidth
            && (!lw.is_finite() || lw < 0.0)
        {
            return Err(PyValueError::new_err(format!(
                "QuadMesh: linewidth must be finite and >= 0, got {lw}"
            )));
        }

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(0);
        ax.series.push(SeriesSpec::QuadMesh {
            x_edges: xe,
            y_edges: ye,
            z: z_flat,
            nrows,
            ncols,
            colormap: cmap,
            vmin,
            vmax,
            alpha,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        levels = None,
        filled = false,
        colormap = None,
        vmin = None,
        vmax = None,
        linewidth = 1.0,
        alpha = 1.0,
        label = None,
        zorder = None,
        extend = None,
        linestyles = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_contour(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        levels: Option<&Bound<'_, PyAny>>,
        filled: bool,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
        extend: Option<&str>,
        linestyles: Option<Vec<String>>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "Contour: incompatible x ({}), y ({}) for z shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        let levels_vec = match levels {
            None => auto_contour_levels(&zv, 8),
            Some(lobj) => {
                if !lobj.is_instance_of::<PyBool>()
                    && let Ok(count) = lobj.extract::<usize>()
                {
                    auto_contour_levels(&zv, count)
                } else {
                    extract_1d_f64(lobj)?
                }
            }
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let parsed_extend = extend
            .map(ColorbarExtend::from_name)
            .unwrap_or(ColorbarExtend::Neither);
        let parsed_linestyles = linestyles
            .map(|lss| {
                lss.iter()
                    .map(|s| parse_linestyle(s))
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(if filled { 0 } else { ax.series.len() as i32 });
        ax.series.push(SeriesSpec::Contour {
            x: xv,
            y: yv,
            z: zv,
            nrows,
            ncols,
            levels: levels_vec,
            filled,
            extend: parsed_extend,
            colormap: cmap,
            vmin,
            vmax,
            linewidth,
            linestyles: parsed_linestyles,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        color = None,
        scale = None,
        linewidth = None,
        head_length = 4.0,
        head_width = 3.0,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quiver(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        color: Option<&str>,
        scale: Option<f64>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let uv = extract_1d_or_2d_flat_f64(u)?;
        let vv = extract_1d_or_2d_flat_f64(v)?;
        if xv.len() != yv.len() || xv.len() != uv.len() || xv.len() != vv.len() {
            return Err(PyValueError::new_err(format!(
                "Quiver: x ({}), y ({}), u ({}), v ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                uv.len(),
                vv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Quiver {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            color: col,
            scale,
            linewidth: lw,
            head_length,
            head_width,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        color = None,
        length_pt = 14.0,
        linewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_barbs(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        color: Option<&str>,
        length_pt: f64,
        linewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let uv = extract_1d_or_2d_flat_f64(u)?;
        let vv = extract_1d_or_2d_flat_f64(v)?;
        if xv.len() != yv.len() || xv.len() != uv.len() || xv.len() != vv.len() {
            return Err(PyValueError::new_err(format!(
                "Barbs: x ({}), y ({}), u ({}), v ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                uv.len(),
                vv.len()
            )));
        }
        if !length_pt.is_finite() || length_pt <= 0.0 {
            return Err(PyValueError::new_err(
                "Barbs: length_pt must be positive and finite",
            ));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Barbs {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            color: col,
            length_pt,
            linewidth: lw,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        triangles = None,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tripcolor(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        triangles: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "TriColor: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let tris = triangles.map(extract_mesh_indices).transpose()?;
        if let Some(ref tri_vec) = tris {
            let n = xv.len();
            for tri in tri_vec {
                if tri.iter().any(|&idx| idx as usize >= n) {
                    return Err(PyValueError::new_err(format!(
                        "TriColor: triangle index out of bounds for {n} vertices"
                    )));
                }
            }
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = edgecolor
            .map(|s| parse_color_spec(s, Some(cycle)))
            .transpose()?;
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::TriColor {
            x: xv,
            y: yv,
            z: zv,
            triangles: tris,
            colormap: cmap,
            vmin,
            vmax,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        triangles = None,
        levels = None,
        filled = false,
        colormap = None,
        vmin = None,
        vmax = None,
        linewidth = 1.0,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tricontour(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        triangles: Option<&Bound<'_, PyAny>>,
        levels: Option<&Bound<'_, PyAny>>,
        filled: bool,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "TriContour: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let tris = triangles.map(extract_mesh_indices).transpose()?;
        if let Some(ref tri_vec) = tris {
            let n = xv.len();
            for tri in tri_vec {
                if tri.iter().any(|&idx| idx as usize >= n) {
                    return Err(PyValueError::new_err(format!(
                        "TriContour: triangle index out of bounds for {n} vertices"
                    )));
                }
            }
        }
        let levels_vec = match levels {
            None => auto_contour_levels(&zv, 8),
            Some(lobj) => {
                if !lobj.is_instance_of::<PyBool>()
                    && let Ok(count) = lobj.extract::<usize>()
                {
                    auto_contour_levels(&zv, count)
                } else {
                    extract_1d_f64(lobj)?
                }
            }
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::TriContour {
            x: xv,
            y: yv,
            z: zv,
            triangles: tris,
            levels: levels_vec,
            filled,
            colormap: cmap,
            vmin,
            vmax,
            linewidth,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        wireframe = false,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_surface3d(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        wireframe: bool,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "Surface3D: incompatible x ({}), y ({}) for z shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Surface3D {
            x: xv,
            y: yv,
            z: zv,
            nrows,
            ncols,
            colormap: cmap,
            vmin,
            vmax,
            wireframe,
            alpha,
            label,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        sizes = None,
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_scatter3d(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        sizes: Option<&Bound<'_, PyAny>>,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "Scatter3D: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let default_area = self.spec.theme.marker_size * self.spec.theme.marker_size;
        let sizes_vec = match sizes {
            Some(s_obj) => {
                if let Ok(scalar) = s_obj.extract::<f64>() {
                    vec![scalar]
                } else {
                    let v = extract_1d_f64(s_obj)?;
                    if !v.is_empty() && v.len() != 1 && v.len() != xv.len() {
                        return Err(PyValueError::new_err(
                            "Scatter3D: incompatible sizes length",
                        ));
                    }
                    v
                }
            }
            None => vec![default_area],
        };
        let cv = c_values.map(extract_1d_f64).transpose()?;
        if let Some(ref cvec) = cv
            && cvec.len() != xv.len()
        {
            return Err(PyValueError::new_err(
                "Scatter3D: c_values length != x length",
            ));
        }
        if let Some(ref cm) = colormap {
            self.validate_colormap(cm)?;
        }
        let resolved_cmap = if cv.is_some() {
            Some(colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone()))
        } else {
            colormap
        };
        let col = self.resolve_axes_color(axes_id, color)?;

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Scatter3D {
            x: xv,
            y: yv,
            z: zv,
            sizes: sizes_vec,
            color: col,
            c_values: cv,
            colormap: resolved_cmap,
            vmin,
            vmax,
            alpha,
            label,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        color = None,
        linewidth = None,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_line3d(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: Option<f64>,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        let zv = extract_1d_f64(z)?;
        if xv.len() != yv.len() || xv.len() != zv.len() {
            return Err(PyValueError::new_err(format!(
                "Line3D: x ({}), y ({}), z ({}) must have equal lengths",
                xv.len(),
                yv.len(),
                zv.len()
            )));
        }
        let col = self.resolve_axes_color(axes_id, color)?;
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Line3D {
            x: xv,
            y: yv,
            z: zv,
            color: col,
            linewidth: lw,
            alpha,
            label,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        vertices,
        indices,
        vertex_colors = None,
        face_color = None,
        alpha = 1.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_mesh3d(
        &mut self,
        axes_id: usize,
        vertices: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        vertex_colors: Option<&Bound<'_, PyAny>>,
        face_color: Option<&str>,
        alpha: f32,
        label: Option<String>,
    ) -> PyResult<()> {
        let verts = extract_mesh_vertices(vertices)?;
        let tris = extract_mesh_indices(indices)?;
        let n = verts.len();
        for tri in &tris {
            if tri.iter().any(|&idx| idx as usize >= n) {
                return Err(PyValueError::new_err(format!(
                    "Mesh3D: triangle index out of bounds for {n} vertices"
                )));
            }
        }
        let fc = self.resolve_axes_color(axes_id, face_color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let vc = vertex_colors
            .map(|o| extract_vertex_colors(o, cycle))
            .transpose()?;
        if let Some(ref vcol) = vc
            && vcol.len() != verts.len()
        {
            return Err(PyValueError::new_err(format!(
                "Mesh3D: vertex_colors length ({}) != vertices length ({n})",
                vcol.len()
            )));
        }

        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        ax.series.push(SeriesSpec::Mesh3D {
            vertices: verts,
            indices: tris,
            vertex_colors: vc,
            face_color: fc,
            alpha,
            label,
        });
        Ok(())
    }

    pub fn get_figure_facecolor_override(&self) -> Option<String> {
        self.spec
            .theme_override
            .as_ref()
            .and_then(|ov| ov.figure_facecolor)
            .map(|c| {
                if c.a <= 0.0 {
                    "none".to_string()
                } else {
                    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
                    if c.a < 0.999 {
                        let a = (c.a.clamp(0.0, 1.0) * 255.0).round() as u8;
                        format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
                    } else {
                        format!("#{r:02x}{g:02x}{b:02x}")
                    }
                }
            })
    }

    pub fn set_figure_facecolor_override(&mut self, color: Option<&str>) -> PyResult<()> {
        let parsed = match color {
            None => None,
            Some(raw) => {
                let low = raw.trim().to_ascii_lowercase();
                if low == "none" || low == "transparent" {
                    Some(Color::TRANSPARENT)
                } else {
                    Some(parse_color_spec(raw, None)?)
                }
            }
        };
        if let Some(existing) = &mut self.spec.theme_override {
            existing.figure_facecolor = parsed;
        } else if let Some(col) = parsed {
            self.spec.theme_override = Some(plotato_core::ThemeOverride {
                figure_facecolor: Some(col),
                ..Default::default()
            });
        }
        Ok(())
    }

    #[pyo3(signature = (
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_figure_annotation(
        &mut self,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
    ) -> PyResult<()> {
        let cycle = &self.spec.theme.cycle;
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_border_color = border_color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_facecolor = bbox_facecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_edgecolor = bbox_edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(plotato_style::TextAlign::Left);
        let tva = valign
            .map(parse_text_valign)
            .transpose()?
            .unwrap_or(plotato_style::TextVAlign::Baseline);
        let fw = font_weight
            .map(parse_font_weight)
            .transpose()?
            .unwrap_or(plotato_style::FontWeight::Normal);

        if let Some(ls) = linespacing {
            ensure_positive_finite(ls, "linespacing")?;
        }
        if let Some(bw) = border_width {
            ensure_non_negative_finite(bw, "border_width")?;
        }
        if let Some(bp) = bbox_pad {
            ensure_non_negative_finite(bp, "bbox_pad")?;
        }
        if let Some(br) = bbox_radius_pt {
            ensure_non_negative_finite(br, "bbox_radius_pt")?;
        }
        if let Some(blw) = bbox_linewidth {
            ensure_non_negative_finite(blw, "bbox_linewidth")?;
        }

        self.spec.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            valign: tva,
            font_weight: fw,
            linespacing,
            in_axes_fraction: true,
            rotation_deg: rotation_deg.unwrap_or(0.0),
            border_color: parsed_border_color,
            border_width: border_width.unwrap_or(0.0),
            bbox_facecolor: parsed_bbox_facecolor,
            bbox_edgecolor: parsed_bbox_edgecolor,
            bbox_pad: bbox_pad.unwrap_or(0.0),
            bbox_radius_pt,
            bbox_linewidth,
            italic,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        text,
        x,
        y,
        color = None,
        font_size = None,
        align = None,
        valign = None,
        font_weight = None,
        linespacing = None,
        in_axes_fraction = false,
        rotation_deg = None,
        border_color = None,
        border_width = None,
        bbox_facecolor = None,
        bbox_edgecolor = None,
        bbox_pad = None,
        bbox_radius_pt = None,
        bbox_linewidth = None,
        italic = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_annotation(
        &mut self,
        axes_id: usize,
        text: String,
        x: f64,
        y: f64,
        color: Option<&str>,
        font_size: Option<f64>,
        align: Option<&str>,
        valign: Option<&str>,
        font_weight: Option<&str>,
        linespacing: Option<f64>,
        in_axes_fraction: bool,
        rotation_deg: Option<f64>,
        border_color: Option<&str>,
        border_width: Option<f64>,
        bbox_facecolor: Option<&str>,
        bbox_edgecolor: Option<&str>,
        bbox_pad: Option<f64>,
        bbox_radius_pt: Option<f64>,
        bbox_linewidth: Option<f64>,
        italic: bool,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_border_color = border_color
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_facecolor = bbox_facecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let parsed_bbox_edgecolor = bbox_edgecolor
            .map(|c| parse_color_spec(c, Some(cycle)))
            .transpose()?;
        let ta = align
            .map(parse_text_align)
            .transpose()?
            .unwrap_or(plotato_style::TextAlign::Left);
        let tva = valign
            .map(parse_text_valign)
            .transpose()?
            .unwrap_or(plotato_style::TextVAlign::Center);
        let fw = font_weight
            .map(parse_font_weight)
            .transpose()?
            .unwrap_or(plotato_style::FontWeight::Normal);

        if let Some(ls) = linespacing {
            ensure_positive_finite(ls, "linespacing")?;
        }
        if let Some(bw) = border_width {
            ensure_non_negative_finite(bw, "border_width")?;
        }
        if let Some(bp) = bbox_pad {
            ensure_non_negative_finite(bp, "bbox_pad")?;
        }
        if let Some(br) = bbox_radius_pt {
            ensure_non_negative_finite(br, "bbox_radius_pt")?;
        }
        if let Some(blw) = bbox_linewidth {
            ensure_non_negative_finite(blw, "bbox_linewidth")?;
        }

        let ax = self.axes_mut(axes_id)?;
        ax.annotations.push(AnnotationSpec {
            text,
            x,
            y,
            color: col,
            font_size,
            align: ta,
            valign: tva,
            font_weight: fw,
            linespacing,
            in_axes_fraction,
            rotation_deg: rotation_deg.unwrap_or(0.0),
            border_color: parsed_border_color,
            border_width: border_width.unwrap_or(0.0),
            bbox_facecolor: parsed_bbox_facecolor,
            bbox_edgecolor: parsed_bbox_edgecolor,
            bbox_pad: bbox_pad.unwrap_or(0.0),
            bbox_radius_pt,
            bbox_linewidth,
            italic,
        });
        Ok(())
    }

    #[pyo3(signature = (
        target_kind = "axes",
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        side = "right",
        colormap = None,
        vmin = 0.0,
        vmax = 1.0,
        label = None,
        ticks = None,
        width_pt = None,
        pad_pt = None,
        extend = None,
        length = None,
        frameon = None,
        framealpha = None,
        norm = None,
        length_frac = None,
        draw_edges = None,
        reverse = None,
        tick_loc = None,
        locator = None,
        formatter = None,
        align = None,
        tick_len_pt = None,
        tick_dir = None,
        minor_ticks = None,
        label_loc = None,
        label_weight = None,
        label_rotation = None,
        extend_size_pt = None,
        extend_rect = None,
        label_size = None,
        tick_label_size = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_colorbar(
        &mut self,
        target_kind: &str,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        side: &str,
        colormap: Option<String>,
        vmin: f64,
        vmax: f64,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        width_pt: Option<f64>,
        pad_pt: Option<f64>,
        extend: Option<&str>,
        length: Option<f64>,
        frameon: Option<bool>,
        framealpha: Option<f64>,
        norm: Option<&Bound<'_, PyAny>>,
        length_frac: Option<f64>,
        draw_edges: Option<bool>,
        reverse: Option<bool>,
        tick_loc: Option<&str>,
        locator: Option<&Bound<'_, PyAny>>,
        formatter: Option<&Bound<'_, PyAny>>,
        align: Option<&str>,
        tick_len_pt: Option<f64>,
        tick_dir: Option<&str>,
        minor_ticks: Option<bool>,
        label_loc: Option<&str>,
        label_weight: Option<&str>,
        label_rotation: Option<f64>,
        extend_size_pt: Option<f64>,
        extend_rect: Option<bool>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
    ) -> PyResult<()> {
        if !vmin.is_finite() || !vmax.is_finite() {
            return Err(PyValueError::new_err("colorbar vmin/vmax must be finite"));
        }
        if let Some(lf) = length_frac {
            ensure_positive_finite(lf, "length_frac")?;
        }
        if let Some(v) = tick_len_pt {
            ensure_non_negative_finite(v, "tick_len_pt")?;
        }
        if let Some(v) = extend_size_pt {
            ensure_positive_finite(v, "extend_size_pt")?;
        }
        if let Some(v) = label_size {
            ensure_positive_finite(v, "label_size")?;
        }
        if let Some(v) = tick_label_size {
            ensure_positive_finite(v, "tick_label_size")?;
        }
        if let Some(v) = label_rotation
            && !v.is_finite()
        {
            return Err(PyValueError::new_err(
                "colorbar label_rotation must be finite",
            ));
        }
        let target =
            parse_guide_target(target_kind, axes_id, row_start, row_end, col_start, col_end)?;
        let (side_val, inset) = if let Some(loc) = ColorbarInsetLoc::from_name(side) {
            (
                Side::Bottom,
                Some(ColorbarInset {
                    loc,
                    length_frac: length.filter(|v| v.is_finite() && *v > 0.0),
                    frameon: frameon.unwrap_or(true),
                    framealpha: framealpha.unwrap_or(0.85) as f32,
                }),
            )
        } else {
            (parse_side(side)?, None)
        };
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;
        let parsed_norm = norm.map(parse_color_norm).transpose()?;
        let parsed_tick_loc = tick_loc.map(parse_side).transpose()?;
        let parsed_tick_dir = tick_dir.map(parse_tick_direction).transpose()?;
        let parsed_label_loc = label_loc.map(parse_side).transpose()?;
        let parsed_label_weight = label_weight.map(parse_font_weight).transpose()?;
        let parsed_locator = locator.map(parse_locator_spec).transpose()?;
        let parsed_formatter = formatter.map(parse_formatter_spec).transpose()?;
        let is_horizontal = inset.is_some() || matches!(side_val, Side::Top | Side::Bottom);
        let parsed_align = match align {
            Some(a) => GuideAlign::from_name(a, is_horizontal).map_err(PyValueError::new_err)?,
            None => GuideAlign::Center,
        };

        let cb_id = self.next_colorbar_id;
        self.next_colorbar_id = self.next_colorbar_id.saturating_add(1);

        self.spec.guides.push(GuideSpec::Colorbar {
            target,
            side: side_val,
            colormap: cmap,
            vmin,
            vmax,
            label,
            ticks: ticks_vec,
            width_pt,
            pad_pt,
            extend: extend.map(ColorbarExtend::from_name).unwrap_or_default(),
            inset,
            norm: parsed_norm,
            length_frac,
            draw_edges: draw_edges.unwrap_or(false),
            reverse: reverse.unwrap_or(false),
            tick_loc: parsed_tick_loc,
            locator: parsed_locator,
            formatter: parsed_formatter,
            align: parsed_align,
            tick_len_pt,
            tick_dir: parsed_tick_dir,
            minor_ticks: minor_ticks.unwrap_or(false),
            label_loc: parsed_label_loc,
            label_weight: parsed_label_weight,
            label_rotation,
            extend_size_pt,
            extend_rect: extend_rect.unwrap_or(false),
            label_size,
            tick_label_size,
            id: Some(cb_id),
        });
        Ok(())
    }

    pub fn last_colorbar_id(&self) -> Option<u64> {
        self.spec.guides.iter().rev().find_map(|g| match g {
            GuideSpec::Colorbar { id, .. } => *id,
            _ => None,
        })
    }

    pub fn next_colorbar_id(&self) -> u64 {
        self.next_colorbar_id
    }

    pub fn set_next_colorbar_id(&mut self, min_next: u64) {
        if min_next > self.next_colorbar_id {
            self.next_colorbar_id = min_next;
        }
    }

    #[pyo3(signature = (
        cb_id,
        label = None,
        ticks = None,
        ticklabels = None,
        label_size = None,
        tick_label_size = None,
        minor_ticks = None,
        vmin = None,
        vmax = None,
        colormap = None,
        norm = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_colorbar_by_id(
        &mut self,
        cb_id: u64,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        ticklabels: Option<Vec<String>>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
        minor_ticks: Option<bool>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        colormap: Option<String>,
        norm: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        if let Some(v) = label_size {
            ensure_positive_finite(v, "label_size")?;
        }
        if let Some(v) = tick_label_size {
            ensure_positive_finite(v, "tick_label_size")?;
        }
        if let Some(v) = vmin
            && !v.is_finite()
        {
            return Err(PyValueError::new_err(format!(
                "vmin must be finite, got {v}"
            )));
        }
        if let Some(v) = vmax
            && !v.is_finite()
        {
            return Err(PyValueError::new_err(format!(
                "vmax must be finite, got {v}"
            )));
        }
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;
        let parsed_norm = match norm {
            Some(n) => Some(parse_color_norm(n)?),
            None => None,
        };
        for guide in &mut self.spec.guides {
            if let GuideSpec::Colorbar {
                id,
                colormap: cb_colormap,
                vmin: cb_vmin,
                vmax: cb_vmax,
                norm: cb_norm,
                label: cb_label,
                ticks: cb_ticks,
                formatter: cb_formatter,
                label_size: cb_label_size,
                tick_label_size: cb_tick_label_size,
                minor_ticks: cb_minor_ticks,
                ..
            } = guide
                && *id == Some(cb_id)
            {
                if let Some(cm) = colormap {
                    *cb_colormap = cm;
                }
                if let Some(lo) = vmin {
                    *cb_vmin = lo;
                }
                if let Some(hi) = vmax {
                    *cb_vmax = hi;
                }
                if let Some(n) = parsed_norm {
                    *cb_norm = Some(n);
                }
                if let Some(lbl) = label {
                    *cb_label = Some(lbl);
                }
                if let Some(t) = ticks_vec {
                    *cb_ticks = Some(t);
                }
                if let Some(tl) = ticklabels {
                    *cb_formatter = Some(FormatterSpec::Fixed(tl));
                }
                if let Some(ls) = label_size {
                    *cb_label_size = Some(ls);
                }
                if let Some(ts) = tick_label_size {
                    *cb_tick_label_size = Some(ts);
                }
                if let Some(mt) = minor_ticks {
                    *cb_minor_ticks = mt;
                }
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn colorbar_count(&self) -> usize {
        self.spec
            .guides
            .iter()
            .filter(|g| matches!(g, GuideSpec::Colorbar { .. }))
            .count()
    }

    #[pyo3(signature = (
        index,
        label = None,
        ticks = None,
        ticklabels = None,
        label_size = None,
        tick_label_size = None,
        minor_ticks = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn update_colorbar(
        &mut self,
        index: usize,
        label: Option<String>,
        ticks: Option<&Bound<'_, PyAny>>,
        ticklabels: Option<Vec<String>>,
        label_size: Option<f64>,
        tick_label_size: Option<f64>,
        minor_ticks: Option<bool>,
    ) -> PyResult<()> {
        if let Some(v) = label_size {
            ensure_positive_finite(v, "label_size")?;
        }
        if let Some(v) = tick_label_size {
            ensure_positive_finite(v, "tick_label_size")?;
        }
        let ticks_vec = ticks.map(extract_1d_f64).transpose()?;
        let mut cb_idx = 0usize;
        for guide in &mut self.spec.guides {
            if let GuideSpec::Colorbar {
                label: cb_label,
                ticks: cb_ticks,
                formatter: cb_formatter,
                label_size: cb_label_size,
                tick_label_size: cb_tick_label_size,
                minor_ticks: cb_minor_ticks,
                ..
            } = guide
            {
                if cb_idx == index {
                    if let Some(lbl) = label {
                        *cb_label = Some(lbl);
                    }
                    if let Some(t) = ticks_vec {
                        *cb_ticks = Some(t);
                    }
                    if let Some(tl) = ticklabels {
                        *cb_formatter = Some(FormatterSpec::Fixed(tl));
                    }
                    if let Some(ls) = label_size {
                        *cb_label_size = Some(ls);
                    }
                    if let Some(ts) = tick_label_size {
                        *cb_tick_label_size = Some(ts);
                    }
                    if let Some(mt) = minor_ticks {
                        *cb_minor_ticks = mt;
                    }
                    return Ok(());
                }
                cb_idx += 1;
            }
        }
        Err(PyIndexError::new_err(format!(
            "colorbar index {index} out of range (count: {cb_idx})"
        )))
    }

    #[pyo3(signature = (
        target_kind = "axes",
        axes_id = None,
        row_start = None,
        row_end = None,
        col_start = None,
        col_end = None,
        loc = "ur",
        title = None,
        ncols = None,
        frameon = None,
        fontsize = None,
        auto_entries_from_axes_ids = None,
        entries = None,
        order = None,
        center = None,
        alphabetize = None,
        reverse = None,
        facecolor = None,
        edgecolor = None,
        frame_alpha = None,
        align = None,
        fancybox = None,
        shadow = None,
        columnspacing = None,
        pad = None,
        bbox_to_anchor = None,
        bbox_to_anchor_size = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_legend(
        &mut self,
        target_kind: &str,
        axes_id: Option<usize>,
        row_start: Option<usize>,
        row_end: Option<usize>,
        col_start: Option<usize>,
        col_end: Option<usize>,
        loc: &str,
        title: Option<String>,
        ncols: Option<usize>,
        frameon: Option<bool>,
        fontsize: Option<f64>,
        auto_entries_from_axes_ids: Option<Vec<usize>>,
        entries: Option<&Bound<'_, PyAny>>,
        order: Option<String>,
        center: Option<bool>,
        alphabetize: Option<bool>,
        reverse: Option<bool>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        frame_alpha: Option<f32>,
        align: Option<&str>,
        fancybox: Option<bool>,
        shadow: Option<bool>,
        columnspacing: Option<f64>,
        pad: Option<f64>,
        bbox_to_anchor: Option<(f64, f64)>,
        bbox_to_anchor_size: Option<(f64, f64)>,
    ) -> PyResult<()> {
        if let Some(cs) = columnspacing {
            ensure_non_negative_finite(cs, "columnspacing")?;
        }
        if let Some(p) = pad {
            ensure_non_negative_finite(p, "pad")?;
        }
        if let Some((ax_x, ax_y)) = bbox_to_anchor
            && (!ax_x.is_finite() || !ax_y.is_finite())
        {
            return Err(PyValueError::new_err(
                "bbox_to_anchor coordinates must be finite",
            ));
        }
        if let Some((aw, ah)) = bbox_to_anchor_size
            && (!aw.is_finite() || !ah.is_finite())
        {
            return Err(PyValueError::new_err(
                "bbox_to_anchor_size dimensions must be finite",
            ));
        }
        if let Some(fa) = frame_alpha
            && (!fa.is_finite() || !(0.0..=1.0).contains(&fa))
        {
            return Err(PyValueError::new_err(format!(
                "legend frame_alpha must be in [0.0, 1.0], got {fa}"
            )));
        }
        let target =
            parse_guide_target(target_kind, axes_id, row_start, row_end, col_start, col_end)?;
        let loc_val = parse_legend_location(loc)?;
        let active_cycle = match &target {
            GuideTarget::Axes(id) => self
                .axes_ref(*id)?
                .config
                .cycle
                .as_ref()
                .unwrap_or(&self.spec.theme.cycle),
            _ => &self.spec.theme.cycle,
        };
        let parsed_facecolor = facecolor
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let parsed_edgecolor = edgecolor
            .map(|c| parse_color_spec(c, Some(active_cycle)))
            .transpose()?;
        let resolved_entries = match entries {
            Some(seq) => parse_legend_entries(seq, active_cycle, self.spec.theme.line_width)?,
            None => match auto_entries_from_axes_ids {
                Some(ids) => {
                    let mut collected = Vec::new();
                    for id in ids {
                        let ax = self.axes_ref(id)?;
                        collected.extend(ax.auto_legend_entries());
                    }
                    collected
                }
                None => match &target {
                    GuideTarget::Axes(id) => self.axes_ref(*id)?.auto_legend_entries(),
                    _ => self.spec.auto_legend_entries(&target),
                },
            },
        };

        let parsed_align = match align {
            Some(a) => {
                let is_horizontal = matches!(
                    loc_val,
                    plotato_core::LegendLocation::OuterTop
                        | plotato_core::LegendLocation::OuterBottom
                );
                let is_vertical = matches!(
                    loc_val,
                    plotato_core::LegendLocation::OuterLeft
                        | plotato_core::LegendLocation::OuterRight
                );
                if is_horizontal || is_vertical {
                    GuideAlign::from_name(a, is_horizontal).map_err(PyValueError::new_err)?
                } else {
                    GuideAlign::from_name(a, true)
                        .or_else(|_| GuideAlign::from_name(a, false))
                        .map_err(PyValueError::new_err)?
                }
            }
            None => GuideAlign::Center,
        };

        self.spec.guides.push(GuideSpec::Legend {
            target,
            loc: loc_val,
            entries: resolved_entries,
            title,
            ncols,
            frameon,
            fontsize,
            order,
            center: center.unwrap_or(false),
            alphabetize: alphabetize.unwrap_or(false),
            reverse: reverse.unwrap_or(false),
            facecolor: parsed_facecolor,
            edgecolor: parsed_edgecolor,
            frame_alpha,
            align: parsed_align,
            fancybox,
            shadow: shadow.unwrap_or(false),
            columnspacing_pt: columnspacing,
            pad_pt: pad,
            bbox_to_anchor: bbox_to_anchor.map(|(x, y)| [x, y]),
            bbox_to_anchor_size: bbox_to_anchor_size.map(|(w, h)| [w, h]),
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        gridsize = 20,
        colormap = None,
        vmin = None,
        vmax = None,
        norm = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hexbin(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        gridsize: usize,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        norm: Option<&Bound<'_, PyAny>>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        if gridsize == 0 {
            return Err(PyValueError::new_err("HexBin: gridsize must be >= 1"));
        }
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "HexBin: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        let cmap = colormap.unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap)?;
        let parsed_norm = norm
            .map(parse_color_norm)
            .transpose()?
            .unwrap_or(ColorNorm::Linear);

        let (eff_vmin, eff_vmax) = match (vmin, vmax) {
            (Some(a), Some(b)) => (a, b),
            _ => {
                let cells = compute_hexbin(&xv, &yv, gridsize);
                let mut cmin = f64::INFINITY;
                let mut cmax = f64::NEG_INFINITY;
                for cell in &cells {
                    let c = cell.count as f64;
                    cmin = cmin.min(c);
                    cmax = cmax.max(c);
                }
                if !cmin.is_finite() || !cmax.is_finite() {
                    cmin = 0.0;
                    cmax = 1.0;
                }
                (vmin.unwrap_or(cmin), vmax.unwrap_or(cmax))
            }
        };

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::HexBin {
            x: xv,
            y: yv,
            gridsize,
            colormap: cmap,
            vmin,
            vmax,
            norm: parsed_norm,
            alpha,
            label,
            zorder: zo,
        });
        Ok((eff_vmin, eff_vmax))
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        baseline = 0.0,
        line_color = None,
        marker_color = None,
        linewidth = None,
        markersize = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stem(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        baseline: f64,
        line_color: Option<&str>,
        marker_color: Option<&str>,
        linewidth: Option<f64>,
        markersize: Option<f64>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_f64(x)?;
        let yv = extract_1d_f64(y)?;
        if xv.len() != yv.len() {
            return Err(PyValueError::new_err(format!(
                "Stem: x length ({}) != y length ({})",
                xv.len(),
                yv.len()
            )));
        }
        if !baseline.is_finite() {
            return Err(PyValueError::new_err("Stem: baseline must be finite"));
        }
        let lc = self.resolve_axes_color(axes_id, line_color)?;
        let mc = match marker_color {
            Some(s) => {
                let cycle = self
                    .axes_ref(axes_id)?
                    .config
                    .cycle
                    .as_ref()
                    .unwrap_or(&self.spec.theme.cycle);
                parse_color_spec(s, Some(cycle))?
            }
            None => lc,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ms = markersize.unwrap_or(self.spec.theme.marker_size);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Stem {
            x: xv,
            y: yv,
            baseline,
            line_color: lc,
            marker_color: mc,
            linewidth: lw,
            markersize: ms,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        values,
        labels = None,
        colors = None,
        explode = None,
        start_angle_deg = 90.0,
        show_pct = false,
        alpha = 1.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_pie(
        &mut self,
        axes_id: usize,
        values: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        colors: Option<Vec<String>>,
        explode: Option<&Bound<'_, PyAny>>,
        start_angle_deg: f64,
        show_pct: bool,
        alpha: f32,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let vals = extract_1d_f64(values)?;
        let lbls = labels.unwrap_or_default();
        if !lbls.is_empty() && lbls.len() != vals.len() {
            return Err(PyValueError::new_err(format!(
                "Pie: labels length ({}) != values length ({})",
                lbls.len(),
                vals.len()
            )));
        }
        let exp = explode.map(extract_1d_f64).transpose()?.unwrap_or_default();
        if !exp.is_empty() && exp.len() != vals.len() {
            return Err(PyValueError::new_err(format!(
                "Pie: explode length ({}) != values length ({})",
                exp.len(),
                vals.len()
            )));
        }
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle)
            .clone();
        let cols = match colors {
            Some(cs) => {
                if !cs.is_empty() && cs.len() != vals.len() {
                    return Err(PyValueError::new_err(format!(
                        "Pie: colors length ({}) != values length ({})",
                        cs.len(),
                        vals.len()
                    )));
                }
                let mut out = Vec::with_capacity(cs.len());
                for c in &cs {
                    out.push(parse_color_spec(c, Some(&cycle))?);
                }
                out
            }
            None => Vec::new(),
        };

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Pie {
            values: vals,
            labels: lbls,
            colors: cols,
            explode: exp,
            start_angle_deg,
            show_pct,
            alpha,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        u,
        v,
        density = 1.0,
        color = None,
        colormap = None,
        linewidth = None,
        arrow_size = 4.0,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_streamplot(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        density: f64,
        color: Option<&str>,
        colormap: Option<String>,
        linewidth: Option<f64>,
        arrow_size: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (uv, nrows, ncols) = extract_2d_f64(u)?;
        let (vv, vnrows, vncols) = extract_2d_f64(v)?;
        if nrows != vnrows || ncols != vncols {
            return Err(PyValueError::new_err(format!(
                "StreamPlot: u shape ({nrows}, {ncols}) != v shape ({vnrows}, {vncols})"
            )));
        }
        let ok_1d = xv.len() == ncols && yv.len() == nrows;
        let ok_2d = xv.len() == nrows * ncols && yv.len() == nrows * ncols;
        if !ok_1d && !ok_2d {
            return Err(PyValueError::new_err(format!(
                "StreamPlot: incompatible x ({}), y ({}) for u/v shape ({nrows}, {ncols})",
                xv.len(),
                yv.len()
            )));
        }
        if let Some(ref cm) = colormap {
            self.validate_colormap(cm)?;
        }
        let col = match (color, colormap.as_ref()) {
            (Some(c), _) => Some(self.resolve_axes_color(axes_id, Some(c))?),
            (None, None) => Some(self.resolve_axes_color(axes_id, None)?),
            (None, Some(_)) => None,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);

        let ax = self.axes_mut(axes_id)?;
        let zo = zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::StreamPlot {
            x: xv,
            y: yv,
            u: uv,
            v: vv,
            nrows,
            ncols,
            density,
            color: col,
            colormap,
            linewidth: lw,
            arrow_size,
            alpha,
            label,
            zorder: zo,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        y,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hline(
        &mut self,
        axes_id: usize,
        y: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HLine {
            y,
            xmin_frac,
            xmax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vline(
        &mut self,
        axes_id: usize,
        x: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ls = linestyle
            .map(parse_linestyle)
            .transpose()?
            .unwrap_or(LineStyle::Solid);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VLine {
            x,
            ymin_frac,
            ymax_frac,
            color: col,
            linewidth: lw,
            linestyle: ls,
            alpha,
            label,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        ymin,
        ymax,
        xmin_frac = 0.0,
        xmax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hspan(
        &mut self,
        axes_id: usize,
        ymin: f64,
        ymax: f64,
        xmin_frac: f64,
        xmax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            None => None,
            Some(c)
                if c.trim().eq_ignore_ascii_case("none")
                    || c.trim().eq_ignore_ascii_case("transparent") =>
            {
                Some(Color::TRANSPARENT)
            }
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::HSpan {
            ymin,
            ymax,
            xmin_frac,
            xmax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            linewidth,
            label,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        xmin,
        xmax,
        ymin_frac = 0.0,
        ymax_frac = 1.0,
        color = None,
        alpha = 0.25,
        edgecolor = None,
        linewidth = None,
        label = None,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vspan(
        &mut self,
        axes_id: usize,
        xmin: f64,
        xmax: f64,
        ymin_frac: f64,
        ymax_frac: f64,
        color: Option<&str>,
        alpha: f32,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let col = self.resolve_axes_color(axes_id, color)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            None => None,
            Some(c)
                if c.trim().eq_ignore_ascii_case("none")
                    || c.trim().eq_ignore_ascii_case("transparent") =>
            {
                Some(Color::TRANSPARENT)
            }
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
        };
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::VSpan {
            xmin,
            xmax,
            ymin_frac,
            ymax_frac,
            color: col,
            alpha,
            edgecolor: ec,
            linewidth,
            label,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Rect {
            x,
            y,
            width,
            height,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        cx,
        cy,
        radius,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_circle(
        &mut self,
        axes_id: usize,
        cx: f64,
        cy: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Circle {
            cx,
            cy,
            radius,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        points,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        hatch = None,
        zorder = None,
        exclude_from_bounds = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_polygon(
        &mut self,
        axes_id: usize,
        points: &Bound<'_, PyAny>,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        hatch: Option<&str>,
        zorder: Option<i32>,
        exclude_from_bounds: bool,
    ) -> PyResult<()> {
        let pts = extract_points_2d(points)?;
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ht = hatch
            .map(parse_hatch)
            .transpose()?
            .unwrap_or(HatchPattern::None);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Polygon {
            points: pts,
            facecolor: fc,
            edgecolor: ec,
            edgewidth: ew,
            alpha,
            hatch: ht,
            zorder,
            exclude_from_bounds,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        xytext,
        text = None,
        color = None,
        linewidth = None,
        head_length = 6.0,
        head_width = 4.0,
        font_size = None,
        clip_text = None,
        clip_ha = None,
        clip_va = None,
        clip_pad_pt = None,
        zorder = None,
        clip_rotation_deg = None,
        clip_bold = false,
        clip_italic = false,
        clip_linespacing = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_arrow(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        xytext: [f64; 2],
        text: Option<String>,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        font_size: Option<f64>,
        clip_text: Option<String>,
        clip_ha: Option<&str>,
        clip_va: Option<&str>,
        clip_pad_pt: Option<f64>,
        zorder: Option<i32>,
        clip_rotation_deg: Option<f64>,
        clip_bold: bool,
        clip_italic: bool,
        clip_linespacing: Option<f64>,
    ) -> PyResult<()> {
        let parsed_clip_ha = clip_ha.map(parse_text_align).transpose()?;
        let parsed_clip_va = clip_va.map(parse_text_valign).transpose()?;
        if let Some(pad) = clip_pad_pt {
            ensure_non_negative_finite(pad, "clip_pad_pt")?;
        }
        if let Some(ls) = clip_linespacing {
            ensure_positive_finite(ls, "clip_linespacing")?;
        }
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ax = self.axes_mut(axes_id)?;
        ax.patches.push(PatchSpec::Arrow {
            x,
            y,
            xytext,
            text,
            color: col,
            linewidth: lw,
            head_length,
            head_width,
            font_size,
            clip_text,
            clip_ha: parsed_clip_ha,
            clip_va: parsed_clip_va,
            clip_pad_pt,
            zorder,
            clip_rotation_deg,
            clip_bold,
            clip_italic,
            clip_linespacing,
        });
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        scale = 1.0,
        nticks = 5,
        grid = true,
        show_ticks = true,
        gridcolor = None,
        gridalpha = 0.32,
        edgecolor = None,
        tlabel = None,
        llabel = None,
        rlabel = None,
        facecolor = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_ternary(
        &mut self,
        axes_id: usize,
        scale: f64,
        nticks: usize,
        grid: bool,
        show_ticks: bool,
        gridcolor: Option<&str>,
        gridalpha: f32,
        edgecolor: Option<&str>,
        tlabel: Option<String>,
        llabel: Option<String>,
        rlabel: Option<String>,
        facecolor: Option<&str>,
    ) -> PyResult<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "ternary scale must be positive and finite, got {scale}"
            )));
        }
        let theme = self.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let grid_color = gridcolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let edge_color = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let face_color = facecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;

        let cfg = TernaryConfig {
            scale,
            nticks: nticks.max(2),
            grid,
            show_ticks,
            grid_color,
            grid_alpha: gridalpha,
            edge_color,
            tlabel,
            llabel,
            rlabel,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_ternary_frame(ax, &cfg, dark);
        if let Some(fc) = face_color {
            ax.config.facecolor = Some(fc);
        }
        Ok(())
    }

    #[staticmethod]
    #[pyo3(signature = (t, l, r, scale = None))]
    pub fn barycentric_to_cartesian(
        py: Python<'_>,
        t: &Bound<'_, PyAny>,
        l: &Bound<'_, PyAny>,
        r: &Bound<'_, PyAny>,
        scale: Option<f64>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        py_barycentric_to_cartesian(py, t, l, r, scale)
    }

    #[staticmethod]
    #[pyo3(signature = (x, y, scale = 1.0))]
    pub fn cartesian_to_barycentric(
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        scale: f64,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        py_cartesian_to_barycentric(py, x, y, scale)
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        title = None,
        body = None,
        subtitle = None,
        footer = None,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        accent = None,
        accent_left = true,
        divider = true,
        shadow = true,
        alpha = 0.96,
        title_size = 10.5,
        body_size = 8.5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_card(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        title: Option<String>,
        body: Option<String>,
        subtitle: Option<String>,
        footer: Option<String>,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        accent: Option<&str>,
        accent_left: bool,
        divider: bool,
        shadow: bool,
        alpha: f32,
        title_size: f32,
        body_size: f32,
    ) -> PyResult<()> {
        let theme = self.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let fc = facecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ec = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let ac = accent
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let card = CardSpec {
            x,
            y,
            width,
            height,
            title,
            body,
            subtitle,
            footer,
            radius,
            facecolor: fc,
            edgecolor: ec,
            accent: ac,
            accent_left,
            divider,
            shadow,
            alpha,
            title_size,
            body_size,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_card(ax, &card, dark);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        radius = 0.0,
        facecolor = None,
        edgecolor = None,
        edgewidth = None,
        alpha = 1.0,
        n_arc = 12
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_rounded_rect(
        &mut self,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        radius: f64,
        facecolor: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: f32,
        n_arc: usize,
    ) -> PyResult<()> {
        let fc = self.resolve_axes_color(axes_id, facecolor)?;
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let ec = match edgecolor {
            Some(c) => Some(parse_color_spec(c, Some(cycle))?),
            None => Some(self.spec.theme.patch_edgecolor),
        };
        let ew = edgewidth.unwrap_or(self.spec.theme.patch_linewidth);
        let ax = self.axes_mut(axes_id)?;
        add_rounded_rect(ax, x, y, width, height, radius, fc, ec, ew, alpha, n_arc);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        start,
        end,
        rad = 0.2,
        color = None,
        linewidth = None,
        head_length = 0.0,
        head_width = 0.0,
        alpha = 1.0,
        n_steps = 24
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_curved_arrow(
        &mut self,
        axes_id: usize,
        start: [f64; 2],
        end: [f64; 2],
        rad: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        head_length: f64,
        head_width: f64,
        alpha: f32,
        n_steps: usize,
    ) -> PyResult<()> {
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .as_ref()
            .unwrap_or(&self.spec.theme.cycle);
        let col = match color {
            Some(c) => parse_color_spec(c, Some(cycle))?,
            None => self.spec.theme.axes_edgecolor,
        };
        let lw = linewidth.unwrap_or(self.spec.theme.line_width);
        let ax = self.axes_mut(axes_id)?;
        add_curved_arrow(
            ax,
            (start[0], start[1]),
            (end[0], end[1]),
            rad,
            col,
            lw,
            head_length,
            head_width,
            alpha,
            n_steps,
        );
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        labels,
        values,
        pad = 0.015,
        alpha = 0.9,
        edgecolor = Some("#ffffff"),
        edgewidth = 1.2,
        fontsize = 8.0,
        show_values = false,
        colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_treemap(
        &mut self,
        axes_id: usize,
        labels: Vec<String>,
        values: &Bound<'_, PyAny>,
        pad: f64,
        alpha: f32,
        edgecolor: Option<&str>,
        edgewidth: f64,
        fontsize: f64,
        show_values: bool,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        let vals = extract_1d_f64(values)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let ec = match edgecolor {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let cfg = TreemapConfig {
            pad,
            alpha,
            edgecolor: ec,
            edgewidth,
            fontsize,
            show_values,
            colors: parsed_colors,
            ..TreemapConfig::default()
        };
        let lbl_refs: Vec<&str> = labels.iter().map(String::as_str).collect();
        let ax = self.axes_mut(axes_id)?;
        apply_treemap(ax, &lbl_refs, &vals, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        sources,
        targets,
        values,
        node_width = 0.035,
        node_pad = 0.04,
        margin = 0.06,
        align = "center",
        flow_alpha = 0.72,
        flow_curvature = 0.5,
        smooth_steps = 32,
        show_node_labels = true,
        show_flow_labels = false,
        show_values = false,
        fontsize = 8.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_sankey(
        &mut self,
        axes_id: usize,
        sources: Vec<String>,
        targets: Vec<String>,
        values: &Bound<'_, PyAny>,
        node_width: f64,
        node_pad: f64,
        margin: f64,
        align: &str,
        flow_alpha: f32,
        flow_curvature: f64,
        smooth_steps: usize,
        show_node_labels: bool,
        show_flow_labels: bool,
        show_values: bool,
        fontsize: f64,
    ) -> PyResult<()> {
        let vals = extract_1d_f64(values)?;
        if sources.len() != targets.len() || sources.len() != vals.len() {
            return Err(PyValueError::new_err(format!(
                "sankey length mismatch: sources={}, targets={}, values={}",
                sources.len(),
                targets.len(),
                vals.len()
            )));
        }
        let flows: Vec<SankeyFlow> = sources
            .into_iter()
            .zip(targets)
            .zip(vals)
            .map(|((s, t), v)| SankeyFlow::new(s, t, v))
            .collect();
        let cfg = SankeyConfig {
            node_width,
            node_pad,
            margin,
            align: parse_sankey_align(align)?,
            flow_alpha,
            flow_curvature,
            smooth_steps,
            show_node_labels,
            show_flow_labels,
            show_values,
            fontsize,
            ..SankeyConfig::default()
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        apply_sankey(ax, &flows, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        xg,
        yg,
        u,
        v,
        density = 1.2,
        grains = None,
        scale = 1.0,
        uniform_length = false,
        n_steps = 16,
        integrator = "rk4",
        arrow_at_end = true,
        arrow_size = 6.5,
        linewidth = 1.6,
        alpha = 1.0,
        color = None,
        cmap = None,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_curved_quiver(
        &mut self,
        axes_id: usize,
        xg: &Bound<'_, PyAny>,
        yg: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
        density: f64,
        grains: Option<(usize, usize)>,
        scale: f64,
        uniform_length: bool,
        n_steps: usize,
        integrator: &str,
        arrow_at_end: bool,
        arrow_size: f64,
        linewidth: f64,
        alpha: f32,
        color: Option<&str>,
        cmap: Option<String>,
        label: Option<String>,
    ) -> PyResult<()> {
        let x_vec = extract_1d_f64(xg)?;
        let y_vec = extract_1d_f64(yg)?;
        let (u_vec, u_rows, u_cols) = extract_2d_f64(u)?;
        let (v_vec, v_rows, v_cols) = extract_2d_f64(v)?;
        if (u_rows, u_cols) != (v_rows, v_cols) || u_rows != y_vec.len() || u_cols != x_vec.len() {
            return Err(PyValueError::new_err(format!(
                "curved_quiver shape mismatch: xg={}, yg={}, u=({u_rows},{u_cols}), v=({v_rows},{v_cols})",
                x_vec.len(),
                y_vec.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_color = color
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let cfg = CurvedQuiverConfig {
            density,
            grains,
            scale,
            uniform_length,
            n_steps,
            integrator: parse_integrator_kind(integrator)?,
            arrow_at_end,
            arrow_size,
            linewidth,
            alpha,
            color: parsed_color,
            colormap: cmap,
            label,
            ..CurvedQuiverConfig::default()
        };
        let ax = self.axes_mut(axes_id)?;
        apply_curved_quiver(ax, &x_vec, &y_vec, &u_vec, &v_vec, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        log2fc,
        pvalues,
        labels = None,
        fc_thresh = 1.0,
        p_thresh = 0.05,
        top_n_labels = 10,
        up_color = None,
        down_color = None,
        ns_color = None,
        marker_size = 22.0,
        ns_marker_size = 14.0,
        alpha = 0.88,
        ns_alpha = 0.50,
        show_thresholds = true,
        label_fontsize = 7.5,
        up_label = "Up",
        down_label = "Down",
        ns_label = "NS"
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_volcano(
        &mut self,
        axes_id: usize,
        log2fc: &Bound<'_, PyAny>,
        pvalues: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        fc_thresh: f64,
        p_thresh: f64,
        top_n_labels: usize,
        up_color: Option<&str>,
        down_color: Option<&str>,
        ns_color: Option<&str>,
        marker_size: f64,
        ns_marker_size: f64,
        alpha: f32,
        ns_alpha: f32,
        show_thresholds: bool,
        label_fontsize: f64,
        up_label: &str,
        down_label: &str,
        ns_label: &str,
    ) -> PyResult<()> {
        let fcs = extract_1d_f64(log2fc)?;
        let pvals = extract_1d_f64(pvalues)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = VolcanoConfig {
            fc_thresh,
            p_thresh,
            top_n_labels,
            up_color: up_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            down_color: down_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            ns_color: ns_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            ns_marker_size,
            alpha,
            ns_alpha,
            show_thresholds,
            label_fontsize,
            up_label: up_label.to_string(),
            down_label: down_label.to_string(),
            ns_label: ns_label.to_string(),
        };
        let lbl_refs: Option<Vec<&str>> = labels
            .as_ref()
            .map(|v| v.iter().map(String::as_str).collect());
        let ax = self.axes_mut(axes_id)?;
        apply_volcano(ax, &fcs, &pvals, lbl_refs.as_deref(), &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        labels,
        estimates,
        ci_low,
        ci_high,
        weights = None,
        is_summary = None,
        null_value = 0.0,
        show_null_line = true,
        show_ci_text = true,
        decimals = 2,
        show_pooled = false,
        pooled_label = "Overall",
        pooled_override = None,
        color = None,
        summary_color = None,
        min_marker_size = 24.0,
        max_marker_size = 120.0,
        whisker_linewidth = 1.3,
        capsize = 3.0,
        fontsize = 8.0,
        xlabel = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_forest(
        &mut self,
        axes_id: usize,
        labels: Vec<String>,
        estimates: &Bound<'_, PyAny>,
        ci_low: &Bound<'_, PyAny>,
        ci_high: &Bound<'_, PyAny>,
        weights: Option<&Bound<'_, PyAny>>,
        is_summary: Option<Vec<bool>>,
        null_value: f64,
        show_null_line: bool,
        show_ci_text: bool,
        decimals: usize,
        show_pooled: bool,
        pooled_label: &str,
        pooled_override: Option<(f64, f64, f64)>,
        color: Option<&str>,
        summary_color: Option<&str>,
        min_marker_size: f64,
        max_marker_size: f64,
        whisker_linewidth: f64,
        capsize: f64,
        fontsize: f64,
        xlabel: Option<String>,
    ) -> PyResult<()> {
        let ests = extract_1d_f64(estimates)?;
        let lows = extract_1d_f64(ci_low)?;
        let highs = extract_1d_f64(ci_high)?;
        let n = ests.len();
        if labels.len() != n || lows.len() != n || highs.len() != n {
            return Err(PyValueError::new_err(format!(
                "forest length mismatch: labels={}, estimates={}, ci_low={}, ci_high={}",
                labels.len(),
                n,
                lows.len(),
                highs.len()
            )));
        }
        let wts = match weights {
            Some(obj) => {
                let v = extract_1d_f64(obj)?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "forest weights length ({}) != estimates length ({n})",
                        v.len()
                    )));
                }
                Some(v)
            }
            None => None,
        };
        if let Some(ref flags) = is_summary
            && flags.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "forest is_summary length ({}) != estimates length ({n})",
                flags.len()
            )));
        }

        let entries: Vec<ForestEntry> = (0..n)
            .map(|i| ForestEntry {
                label: labels[i].clone(),
                estimate: ests[i],
                ci_low: lows[i],
                ci_high: highs[i],
                weight: wts.as_ref().and_then(|v| {
                    let w = v[i];
                    (w.is_finite() && w > 0.0).then_some(w)
                }),
                is_summary: is_summary.as_ref().is_some_and(|f| f[i]),
            })
            .collect();

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = ForestConfig {
            null_value,
            show_null_line,
            show_ci_text,
            decimals,
            show_pooled,
            pooled_label: pooled_label.to_string(),
            pooled_override,
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            summary_color: summary_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            min_marker_size,
            max_marker_size,
            whisker_linewidth,
            capsize,
            fontsize,
            xlabel,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_forest(ax, &entries, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        samples,
        quartile_line = true,
        show_ci = true,
        ci_level = 0.95,
        point_color = None,
        line_color = None,
        band_color = None,
        marker_size = 20.0,
        linewidth = 1.4,
        alpha = 0.82,
        band_alpha = 0.18
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_qqplot(
        &mut self,
        axes_id: usize,
        samples: &Bound<'_, PyAny>,
        quartile_line: bool,
        show_ci: bool,
        ci_level: f64,
        point_color: Option<&str>,
        line_color: Option<&str>,
        band_color: Option<&str>,
        marker_size: f64,
        linewidth: f64,
        alpha: f32,
        band_alpha: f32,
    ) -> PyResult<()> {
        let vals = extract_1d_f64(samples)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = QqPlotConfig {
            quartile_line,
            show_ci,
            ci_level,
            point_color: point_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            line_color: line_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            band_color: band_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            linewidth,
            alpha,
            band_alpha,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_qqplot(ax, &vals, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        m1,
        m2,
        loa_sd = 1.96,
        show_band = true,
        show_annotations = true,
        decimals = 2,
        point_color = None,
        mean_color = None,
        loa_color = None,
        band_color = None,
        marker_size = 24.0,
        alpha = 0.80,
        band_alpha = 0.10,
        fontsize = 7.8
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bland_altman(
        &mut self,
        axes_id: usize,
        m1: &Bound<'_, PyAny>,
        m2: &Bound<'_, PyAny>,
        loa_sd: f64,
        show_band: bool,
        show_annotations: bool,
        decimals: usize,
        point_color: Option<&str>,
        mean_color: Option<&str>,
        loa_color: Option<&str>,
        band_color: Option<&str>,
        marker_size: f64,
        alpha: f32,
        band_alpha: f32,
        fontsize: f64,
    ) -> PyResult<()> {
        let v1 = extract_1d_f64(m1)?;
        let v2 = extract_1d_f64(m2)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = BlandAltmanConfig {
            loa_sd,
            show_band,
            show_annotations,
            decimals,
            point_color: point_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            mean_color: mean_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            loa_color: loa_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            band_color: band_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            alpha,
            band_alpha,
            fontsize,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_bland_altman(ax, &v1, &v2, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        matrix,
        labels = None,
        colors = None,
        gap_deg = 1.2,
        alpha = 0.52,
        radius = 1.0,
        inner_radius = 0.94,
        fontsize = 8.2,
        show_labels = true,
        rotate_labels = false,
        start_angle_deg = 90.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_chord(
        &mut self,
        axes_id: usize,
        matrix: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        colors: Option<Vec<String>>,
        gap_deg: f64,
        alpha: f32,
        radius: f64,
        inner_radius: f64,
        fontsize: f64,
        show_labels: bool,
        rotate_labels: bool,
        start_angle_deg: f64,
    ) -> PyResult<()> {
        let (flat, nrows, ncols) = extract_2d_f64(matrix)?;
        if nrows != ncols {
            return Err(PyValueError::new_err(format!(
                "chord expects a square 2D matrix, got ({nrows}, {ncols})"
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let cfg = ChordConfig {
            gap_deg,
            radius,
            inner_radius,
            alpha,
            fontsize,
            show_labels,
            rotate_labels,
            start_angle_deg,
            colors: parsed_colors,
            ..ChordConfig::default()
        };
        let lbl_owned = labels.unwrap_or_default();
        let lbl_refs: Vec<&str> = lbl_owned.iter().map(String::as_str).collect();
        let ax = self.axes_mut(axes_id)?;
        apply_chord(ax, &flat, nrows, &lbl_refs, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        columns,
        rows,
        group_ids = None,
        group_labels = None,
        normalize = true,
        curved = false,
        curve_steps = 16,
        linewidth = 1.25,
        alpha = 0.65,
        show_bounds = true,
        colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_parallel_coords(
        &mut self,
        axes_id: usize,
        columns: Vec<String>,
        rows: &Bound<'_, PyAny>,
        group_ids: Option<Vec<usize>>,
        group_labels: Option<Vec<String>>,
        normalize: bool,
        curved: bool,
        curve_steps: usize,
        linewidth: f64,
        alpha: f32,
        show_bounds: bool,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        let (flat, nrows, ncols) = extract_2d_f64(rows)?;
        if ncols != columns.len() {
            return Err(PyValueError::new_err(format!(
                "parallel_coords columns length ({}) != rows width ({ncols})",
                columns.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let cfg = ParallelCoordsConfig {
            normalize,
            curved,
            curve_steps,
            linewidth,
            alpha,
            show_bounds,
            colors: parsed_colors,
            ..ParallelCoordsConfig::default()
        };
        let col_refs: Vec<&str> = columns.iter().map(String::as_str).collect();
        let row_slices: Vec<&[f64]> = (0..nrows)
            .map(|r| &flat[r * ncols..(r + 1) * ncols])
            .collect();
        let gids = group_ids.unwrap_or_default();
        let glbl_owned = group_labels.unwrap_or_default();
        let glbl_refs: Vec<&str> = glbl_owned.iter().map(String::as_str).collect();
        let ax = self.axes_mut(axes_id)?;
        apply_parallel_coords(ax, &col_refs, &row_slices, &gids, &glbl_refs, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        axes_labels,
        series_values,
        series_labels = None,
        n_rings = 4,
        circular = false,
        r_lim = None,
        fill = true,
        fill_alpha = 0.24,
        linewidth = 1.8,
        marker = "o",
        markersize = 3.8,
        start_angle_deg = 90.0,
        show_labels = true,
        show_ring_labels = true,
        fontsize = 8.2,
        bg_color = None,
        colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_radar(
        &mut self,
        axes_id: usize,
        axes_labels: Vec<String>,
        series_values: &Bound<'_, PyAny>,
        series_labels: Option<Vec<String>>,
        n_rings: usize,
        circular: bool,
        r_lim: Option<(f64, f64)>,
        fill: bool,
        fill_alpha: f32,
        linewidth: f64,
        marker: &str,
        markersize: f64,
        start_angle_deg: f64,
        show_labels: bool,
        show_ring_labels: bool,
        fontsize: f64,
        bg_color: Option<&str>,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        let (flat, n_series, n_axes) = extract_2d_f64(series_values)?;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let parsed_bg = match bg_color {
            Some(c) if !c.eq_ignore_ascii_case("none") => Some(parse_color_spec(c, Some(&cycle))?),
            _ => None,
        };
        let parsed_colors = match colors {
            Some(list) => Some(
                list.iter()
                    .map(|c| parse_color_spec(c, Some(&cycle)))
                    .collect::<PyResult<Vec<_>>>()?,
            ),
            None => None,
        };
        let parsed_marker = parse_marker(marker)?;
        let cfg = RadarConfig {
            n_rings,
            circular,
            r_lim,
            fill,
            fill_alpha,
            linewidth,
            marker: parsed_marker,
            markersize,
            start_angle_deg,
            show_labels,
            show_ring_labels,
            fontsize,
            bg_color: parsed_bg,
            colors: parsed_colors,
            ..RadarConfig::default()
        };
        let ax_lbl_refs: Vec<&str> = axes_labels.iter().map(String::as_str).collect();
        let ser_lbl_owned = series_labels.unwrap_or_else(|| vec![String::new(); n_series]);
        let series_vec: Vec<(&str, &[f64])> = (0..n_series)
            .map(|s| {
                let lbl = ser_lbl_owned.get(s).map(String::as_str).unwrap_or("");
                (lbl, &flat[s * n_axes..(s + 1) * n_axes])
            })
            .collect();
        let ax = self.axes_mut(axes_id)?;
        apply_radar(ax, &ax_lbl_refs, &series_vec, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        stability,
        labels = None,
        color = None,
        bifurcation_color = None,
        marker_size = 48.0,
        edge_width = 1.6,
        label_fontsize = 8.5,
        show_legend = false,
        stable_label = "Stable",
        unstable_label = "Unstable",
        saddle_label = "Saddle / half-stable",
        bifurcation_label = "Bifurcation",
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_fixed_points(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        stability: &Bound<'_, PyAny>,
        labels: Option<Vec<Option<String>>>,
        color: Option<&str>,
        bifurcation_color: Option<&str>,
        marker_size: f64,
        edge_width: f64,
        label_fontsize: f64,
        show_legend: bool,
        stable_label: &str,
        unstable_label: &str,
        saddle_label: &str,
        bifurcation_label: &str,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        let n = xs.len();
        if ys.len() != n {
            return Err(PyValueError::new_err(format!(
                "fixed_points length mismatch: x={n}, y={}",
                ys.len()
            )));
        }

        // Parse stability from a single broadcast value or a 1D sequence of str / bool / int.
        let parse_one_stability = |obj: &Bound<'_, PyAny>| -> PyResult<StabilityKind> {
            if obj.is_instance_of::<PyBool>() {
                let b: bool = obj.extract()?;
                return Ok(if b {
                    StabilityKind::Stable
                } else {
                    StabilityKind::Unstable
                });
            }
            if let Ok(s) = obj.extract::<String>() {
                return StabilityKind::from_name(&s)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
            if let Ok(code) = obj.extract::<i32>() {
                return StabilityKind::from_code(code)
                    .map_err(|e| PyValueError::new_err(e.to_string()));
            }
            // Handle numpy scalar bool / int / str via .item()
            if let Ok(item) = obj.call_method0("item") {
                if item.is_instance_of::<PyBool>() {
                    let b: bool = item.extract()?;
                    return Ok(if b {
                        StabilityKind::Stable
                    } else {
                        StabilityKind::Unstable
                    });
                }
                if let Ok(s) = item.extract::<String>() {
                    return StabilityKind::from_name(&s)
                        .map_err(|e| PyValueError::new_err(e.to_string()));
                }
                if let Ok(code) = item.extract::<i32>() {
                    return StabilityKind::from_code(code)
                        .map_err(|e| PyValueError::new_err(e.to_string()));
                }
            }
            Err(PyValueError::new_err(format!(
                "invalid stability entry {obj:?}; expected str, bool, or int code (1, -1, 0, 2)"
            )))
        };

        let stabilities: Vec<StabilityKind> = if stability.is_instance_of::<PyBool>()
            || stability.extract::<String>().is_ok()
            || stability.extract::<i32>().is_ok()
        {
            vec![parse_one_stability(stability)?; n]
        } else {
            let mut out = Vec::with_capacity(n);
            for item in stability.try_iter()? {
                out.push(parse_one_stability(&item?)?);
            }
            if out.len() != n {
                return Err(PyValueError::new_err(format!(
                    "fixed_points length mismatch: x={n}, stability={}",
                    out.len()
                )));
            }
            out
        };

        if let Some(ref lbls) = labels
            && lbls.len() != n
        {
            return Err(PyValueError::new_err(format!(
                "fixed_points length mismatch: x={n}, labels={}",
                lbls.len()
            )));
        }

        let mut points = Vec::with_capacity(n);
        for i in 0..n {
            let mut pt = FixedPoint::new(xs[i], ys[i], stabilities[i]);
            if let Some(ref lbls) = labels
                && let Some(ref s) = lbls[i]
                && !s.trim().is_empty()
            {
                pt.label = Some(s.clone());
            }
            points.push(pt);
        }

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = FixedPointsConfig {
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            bifurcation_color: bifurcation_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            marker_size,
            edge_width,
            label_fontsize,
            show_legend,
            stable_label: stable_label.to_string(),
            unstable_label: unstable_label.to_string(),
            saddle_label: saddle_label.to_string(),
            bifurcation_label: bifurcation_label.to_string(),
            zorder,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_fixed_points(ax, &points, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        stable,
        color = None,
        unstable_color = None,
        linewidth = 2.0,
        unstable_linestyle = "--",
        mark_bifurcations = true,
        bifurcation_color = None,
        bifurcation_size = 48.0,
        stable_label = Some("Stable".to_string()),
        unstable_label = Some("Unstable".to_string()),
        alpha = 1.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bifurcation(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        stable: &Bound<'_, PyAny>,
        color: Option<&str>,
        unstable_color: Option<&str>,
        linewidth: f64,
        unstable_linestyle: &str,
        mark_bifurcations: bool,
        bifurcation_color: Option<&str>,
        bifurcation_size: f64,
        stable_label: Option<String>,
        unstable_label: Option<String>,
        alpha: f32,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        let mut stab_vec = Vec::with_capacity(xs.len());
        for item in stable.try_iter()? {
            let obj = item?;
            stab_vec.push(obj.is_truthy()?);
        }

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = BifurcationConfig {
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            unstable_color: unstable_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            linewidth,
            unstable_linestyle: parse_linestyle(unstable_linestyle)?,
            mark_bifurcations,
            bifurcation_color: bifurcation_color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            bifurcation_size,
            stable_label,
            unstable_label,
            alpha,
            zorder,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_bifurcation(ax, &xs, &ys, &stab_vec, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        color = None,
        linewidth = 1.6,
        linestyle = "-",
        alpha = 0.9,
        n_arrows = 3,
        arrow_positions = None,
        arrow_size = 7.0,
        start_marker = false,
        end_marker = false,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_trajectory(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        n_arrows: usize,
        arrow_positions: Option<&Bound<'_, PyAny>>,
        arrow_size: f64,
        start_marker: bool,
        end_marker: bool,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        let xs = extract_1d_f64(x)?;
        let ys = extract_1d_f64(y)?;
        let pos_vec = match arrow_positions {
            Some(obj) => Some(extract_1d_f64(obj)?),
            None => None,
        };

        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = TrajectoryConfig {
            color: color
                .map(|c| parse_color_spec(c, Some(&cycle)))
                .transpose()?,
            linewidth,
            linestyle: parse_linestyle(linestyle)?,
            alpha,
            n_arrows,
            arrow_positions: pos_vec,
            arrow_size,
            start_marker,
            end_marker,
            label,
            zorder,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_trajectory(ax, &xs, &ys, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    pub fn set_basemap(&mut self, axes_id: usize, preset: &str) -> PyResult<()> {
        let parsed =
            BasemapPreset::from_name(preset).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ax = self.axes_mut(axes_id)?;
        ax.apply_basemap(parsed);
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        codes,
        values,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_country_choropleth(
        &mut self,
        axes_id: usize,
        codes: Vec<String>,
        values: Vec<f64>,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        if codes.len() != values.len() {
            return Err(PyValueError::new_err(format!(
                "country_choropleth codes ({}) and values ({}) must have equal length",
                codes.len(),
                values.len()
            )));
        }
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = build_choropleth_config(
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            zorder,
            &cycle,
        )?;
        let pairs: Vec<(&str, f64)> = codes
            .iter()
            .map(String::as_str)
            .zip(values.iter().copied())
            .collect();
        let ax = self.axes_mut(axes_id)?;
        apply_country_choropleth(ax, &pairs, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        geojson,
        value_property,
        colormap = None,
        vmin = None,
        vmax = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        missing_color = None,
        missing_alpha = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geojson_choropleth(
        &mut self,
        axes_id: usize,
        geojson: &str,
        value_property: &str,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        missing_color: Option<&str>,
        missing_alpha: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let cfg = build_choropleth_config(
            colormap,
            vmin,
            vmax,
            edgecolor,
            edgewidth,
            alpha,
            missing_color,
            missing_alpha,
            zorder,
            &cycle,
        )?;
        let ax = self.axes_mut(axes_id)?;
        apply_geojson_choropleth(ax, geojson, value_property, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        data,
        lon_min = -180.0,
        lon_max = 180.0,
        lat_min = -90.0,
        lat_max = 90.0,
        colormap = None,
        vmin = None,
        vmax = None,
        interp = "bilinear",
        nodata = None,
        out_rows = 256,
        out_cols = 512,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_crs = None,
        affine = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_raster(
        &mut self,
        axes_id: usize,
        data: &Bound<'_, PyAny>,
        lon_min: f64,
        lon_max: f64,
        lat_min: f64,
        lat_max: f64,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        interp: &str,
        nodata: Option<f64>,
        out_rows: usize,
        out_cols: usize,
        alpha: f64,
        label: Option<String>,
        zorder: Option<i32>,
        source_crs: Option<&str>,
        affine: Option<[f64; 6]>,
    ) -> PyResult<(f64, f64)> {
        let (values, nrows, ncols) = extract_2d_f64(data)?;
        let parsed_interp = RasterInterp::from_name(interp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown interp `{interp}`")))?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_crs = match source_crs {
            None => InputCrs::Geographic,
            Some(s) => InputCrs::parse(s).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unsupported built-in source_crs {s:?}; install `pyproj` for exotic projected CRSs"
                ))
            })?,
        };
        let mut cfg = GeoRasterConfig {
            vmin,
            vmax,
            interp: parsed_interp,
            nodata,
            out_rows,
            out_cols,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
            zorder: zorder.unwrap_or(1),
            source_crs: parsed_crs,
            affine,
            ..GeoRasterConfig::default()
        };
        if let Some(cm) = colormap {
            cfg.colormap = cm.to_string();
        }
        let extent = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        apply_geo_raster(ax, &values, nrows, ncols, extent, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        rgba,
        nrows,
        ncols,
        lon_min = -180.0,
        lon_max = 180.0,
        lat_min = -90.0,
        lat_max = 90.0,
        interp = "bilinear",
        out_rows = 256,
        out_cols = 512,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_crs = None,
        affine = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_rgba_raster(
        &mut self,
        axes_id: usize,
        rgba: &[u8],
        nrows: usize,
        ncols: usize,
        lon_min: f64,
        lon_max: f64,
        lat_min: f64,
        lat_max: f64,
        interp: &str,
        out_rows: usize,
        out_cols: usize,
        alpha: f64,
        label: Option<String>,
        zorder: Option<i32>,
        source_crs: Option<&str>,
        affine: Option<[f64; 6]>,
    ) -> PyResult<()> {
        let parsed_interp = RasterInterp::from_name(interp)
            .ok_or_else(|| PyValueError::new_err(format!("unknown interp `{interp}`")))?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_crs = match source_crs {
            None => InputCrs::Geographic,
            Some(s) => InputCrs::parse(s).ok_or_else(|| {
                PyValueError::new_err(format!(
                    "unsupported built-in source_crs {s:?}; install `pyproj` for exotic projected CRSs"
                ))
            })?,
        };
        let cfg = GeoRasterConfig {
            interp: parsed_interp,
            out_rows,
            out_cols,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
            zorder: zorder.unwrap_or(1),
            source_crs: parsed_crs,
            affine,
            ..GeoRasterConfig::default()
        };
        let extent = GeoRasterExtent::new(lon_min, lon_max, lat_min, lat_max);
        let ax = self.axes_mut(axes_id)?;
        apply_geo_rgba_raster(ax, rgba, nrows, ncols, extent, &cfg)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        values = None,
        nx = 600,
        ny = 400,
        x_range = None,
        y_range = None,
        vmin = None,
        vmax = None,
        agg = "count",
        how = "eq_hist",
        cmap = "viridis",
        spread_px = 0,
        dynspread = false,
        max_spread_px = 3,
        alpha = 1.0,
        min_alpha = 0.15,
        zorder = None,
        label = None,
        replace_idx = None,
        protected_colormaps = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_datashade_points(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        values: Option<&Bound<'_, PyAny>>,
        nx: usize,
        ny: usize,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        agg: &str,
        how: &str,
        cmap: &str,
        spread_px: usize,
        dynspread: bool,
        max_spread_px: usize,
        alpha: f64,
        min_alpha: f64,
        zorder: Option<i32>,
        label: Option<String>,
        replace_idx: Option<usize>,
        protected_colormaps: Option<Vec<String>>,
    ) -> PyResult<(f64, f64, u64, String, usize, bool)> {
        if !alpha.is_finite() || !min_alpha.is_finite() {
            return Err(PyValueError::new_err(
                "datashade alpha and min_alpha must be finite",
            ));
        }
        let x_buf = borrow_1d_f64(x)?;
        let y_buf = borrow_1d_f64(y)?;
        let v_buf = match values {
            Some(v) => Some(borrow_1d_f64(v)?),
            None => None,
        };
        let agg_parsed = agg
            .parse::<DatashadeAgg>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let how_parsed = how
            .parse::<DatashadeHow>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range,
            y_range,
            vmin,
            vmax,
            agg: agg_parsed,
            how: how_parsed,
            cmap: cmap.to_string(),
            spread_px,
            dynspread,
            max_spread_px,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            min_alpha: min_alpha.clamp(0.0, 1.0) as f32,
            zorder,
            label,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_points_at_protected(
            &mut self.spec,
            axes_id,
            x_buf.as_slice(),
            y_buf.as_slice(),
            v_buf.as_ref().map(|b| b.as_slice()),
            &cfg,
            replace_idx,
            protected_colormaps.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.vmin,
            res.vmax,
            res.total_binned,
            res.cmap,
            res.series_index,
            res.colorbar_log_scale,
        ))
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        values = None,
        nx = 600,
        ny = 400,
        x_range = None,
        y_range = None,
        vmin = None,
        vmax = None,
        agg = "count",
        how = "eq_hist",
        cmap = "viridis",
        spread_px = 0,
        dynspread = false,
        max_spread_px = 3,
        alpha = 1.0,
        min_alpha = 0.15,
        zorder = None,
        label = None,
        replace_idx = None,
        protected_colormaps = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_datashade_lines(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        values: Option<&Bound<'_, PyAny>>,
        nx: usize,
        ny: usize,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        agg: &str,
        how: &str,
        cmap: &str,
        spread_px: usize,
        dynspread: bool,
        max_spread_px: usize,
        alpha: f64,
        min_alpha: f64,
        zorder: Option<i32>,
        label: Option<String>,
        replace_idx: Option<usize>,
        protected_colormaps: Option<Vec<String>>,
    ) -> PyResult<(f64, f64, u64, String, usize, bool)> {
        if !alpha.is_finite() || !min_alpha.is_finite() {
            return Err(PyValueError::new_err(
                "datashade alpha and min_alpha must be finite",
            ));
        }
        let x_buf = borrow_1d_f64(x)?;
        let y_buf = borrow_1d_f64(y)?;
        let v_buf = match values {
            Some(v) => Some(borrow_1d_f64(v)?),
            None => None,
        };
        let agg_parsed = agg
            .parse::<DatashadeAgg>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let how_parsed = how
            .parse::<DatashadeHow>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range,
            y_range,
            vmin,
            vmax,
            agg: agg_parsed,
            how: how_parsed,
            cmap: cmap.to_string(),
            spread_px,
            dynspread,
            max_spread_px,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            min_alpha: min_alpha.clamp(0.0, 1.0) as f32,
            zorder,
            label,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_lines_at_protected(
            &mut self.spec,
            axes_id,
            x_buf.as_slice(),
            y_buf.as_slice(),
            v_buf.as_ref().map(|b| b.as_slice()),
            &cfg,
            replace_idx,
            protected_colormaps.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.vmin,
            res.vmax,
            res.total_binned,
            res.cmap,
            res.series_index,
            res.colorbar_log_scale,
        ))
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        categories,
        colors,
        nx = 600,
        ny = 400,
        x_range = None,
        y_range = None,
        how = "eq_hist",
        spread_px = 0,
        dynspread = false,
        max_spread_px = 3,
        alpha = 1.0,
        min_alpha = 0.15,
        zorder = None,
        label = None,
        replace_idx = None,
        protected_colormaps = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_datashade_categorical(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        categories: &Bound<'_, PyAny>,
        colors: Vec<[u8; 4]>,
        nx: usize,
        ny: usize,
        x_range: Option<(f64, f64)>,
        y_range: Option<(f64, f64)>,
        how: &str,
        spread_px: usize,
        dynspread: bool,
        max_spread_px: usize,
        alpha: f64,
        min_alpha: f64,
        zorder: Option<i32>,
        label: Option<String>,
        replace_idx: Option<usize>,
        protected_colormaps: Option<Vec<String>>,
    ) -> PyResult<(f64, f64, u64, String, usize, bool)> {
        if !alpha.is_finite() || !min_alpha.is_finite() {
            return Err(PyValueError::new_err(
                "datashade alpha and min_alpha must be finite",
            ));
        }
        let x_buf = borrow_1d_f64(x)?;
        let y_buf = borrow_1d_f64(y)?;
        let cat_buf = borrow_1d_u32(categories)?;
        let how_parsed = how
            .parse::<DatashadeHow>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cfg = DatashadeConfig {
            nx,
            ny,
            x_range,
            y_range,
            how: how_parsed,
            spread_px,
            dynspread,
            max_spread_px,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            min_alpha: min_alpha.clamp(0.0, 1.0) as f32,
            zorder,
            label,
            ..DatashadeConfig::default()
        };
        let res = apply_datashade_categorical_at_protected(
            &mut self.spec,
            axes_id,
            x_buf.as_slice(),
            y_buf.as_slice(),
            cat_buf.as_slice(),
            &colors,
            &cfg,
            replace_idx,
            protected_colormaps.as_deref().unwrap_or(&[]),
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((
            res.vmin,
            res.vmax,
            res.total_binned,
            res.cmap,
            res.series_index,
            res.colorbar_log_scale,
        ))
    }

    #[pyo3(signature = (
        axes_id,
        lon0,
        lat0,
        lon1,
        lat1,
        color = None,
        linewidth = None,
        linestyle = None,
        alpha = None,
        n_points = None,
        n_arrows = None,
        arrow_size = None,
        endpoint_markers = None,
        marker_size = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_great_circle(
        &mut self,
        axes_id: usize,
        lon0: f64,
        lat0: f64,
        lon1: f64,
        lat1: f64,
        color: Option<&str>,
        linewidth: Option<f64>,
        linestyle: Option<&str>,
        alpha: Option<f64>,
        n_points: Option<usize>,
        n_arrows: Option<usize>,
        arrow_size: Option<f64>,
        endpoint_markers: Option<bool>,
        marker_size: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<f64> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = GreatCircleConfig::default();
        if let Some(c) = color {
            cfg.color = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(lw) = linewidth {
            ensure_positive_finite(lw, "linewidth")?;
            cfg.linewidth = lw;
        }
        if let Some(ls) = linestyle {
            cfg.linestyle = parse_linestyle(ls)?;
        }
        if let Some(a) = alpha {
            if !a.is_finite() {
                return Err(PyValueError::new_err("alpha must be finite"));
            }
            cfg.alpha = a as f32;
        }
        if let Some(n) = n_points {
            cfg.n_points = n;
        }
        if let Some(n) = n_arrows {
            cfg.arrows = n;
        }
        if let Some(sz) = arrow_size {
            ensure_positive_finite(sz, "arrow_size")?;
            cfg.arrow_head_length = sz;
            cfg.arrow_head_width = sz * (5.5 / 7.5);
        }
        if let Some(show) = endpoint_markers {
            cfg.show_endpoints = show;
        }
        if let Some(ms) = marker_size {
            ensure_positive_finite(ms, "marker_size")?;
            cfg.endpoint_size = ms;
        }
        cfg.label = label;
        cfg.zorder = zorder;

        let ax = self.axes_mut(axes_id)?;
        apply_great_circle(ax, lon0, lat0, lon1, lat1, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        lons,
        lats,
        radius_km,
        color = None,
        edgecolor = None,
        edgewidth = None,
        alpha = None,
        n_points = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tissot(
        &mut self,
        axes_id: usize,
        lons: Vec<f64>,
        lats: Vec<f64>,
        radius_km: f64,
        color: Option<&str>,
        edgecolor: Option<&str>,
        edgewidth: Option<f64>,
        alpha: Option<f64>,
        n_points: Option<usize>,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        let _ = zorder;
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = TissotConfig::default();
        if let Some(c) = color {
            cfg.facecolor = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(ec) = edgecolor {
            cfg.edgecolor = Some(parse_color_spec(ec, Some(&cycle))?);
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
        if let Some(n) = n_points {
            cfg.n_points = n;
        }
        let ax = self.axes_mut(axes_id)?;
        apply_tissot(ax, &lons, &lats, radius_km, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        x_frac = None,
        y_frac = None,
        size_frac = None,
        label = None,
        color = None,
        accent_color = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_north_arrow(
        &mut self,
        axes_id: usize,
        x_frac: Option<f64>,
        y_frac: Option<f64>,
        size_frac: Option<f64>,
        label: Option<String>,
        color: Option<&str>,
        accent_color: Option<&str>,
    ) -> PyResult<()> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = NorthArrowConfig::default();
        if let Some(x) = x_frac {
            cfg.x = x;
        }
        if let Some(y) = y_frac {
            cfg.y = y;
        }
        if let Some(sz) = size_frac {
            cfg.size = sz;
        }
        if let Some(lbl) = label {
            cfg.label = lbl;
        }
        if let Some(c) = color {
            cfg.primary_color = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(ac) = accent_color {
            cfg.secondary_color = Some(parse_color_spec(ac, Some(&cycle))?);
        }
        let ax = self.axes_mut(axes_id)?;
        apply_north_arrow(ax, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        x_frac = None,
        y_frac = None,
        length = None,
        units = None,
        color = None,
        bg_color = None,
        segments = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_scalebar(
        &mut self,
        axes_id: usize,
        x_frac: Option<f64>,
        y_frac: Option<f64>,
        length: Option<f64>,
        units: Option<&str>,
        color: Option<&str>,
        bg_color: Option<&str>,
        segments: Option<usize>,
    ) -> PyResult<f64> {
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let mut cfg = GeoScalebarConfig::default();
        if let Some(x) = x_frac {
            cfg.x = x;
        }
        if let Some(y) = y_frac {
            cfg.y = y;
        }
        cfg.length = length;
        if let Some(u) = units {
            cfg.unit =
                ScalebarUnit::from_name(u).map_err(|e| PyValueError::new_err(e.to_string()))?;
        }
        if let Some(c) = color {
            cfg.primary_color = Some(parse_color_spec(c, Some(&cycle))?);
        }
        if let Some(bg) = bg_color {
            cfg.secondary_color = Some(parse_color_spec(bg, Some(&cycle))?);
        }
        if let Some(s) = segments {
            cfg.segments = s;
        }
        let ax = self.axes_mut(axes_id)?;
        apply_geo_scalebar(ax, &cfg, &theme).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    pub fn to_svg(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_export_svg::render_svg(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (backend = None))]
    pub fn to_svg_with_backend(&self, py: Python<'_>, backend: Option<&str>) -> PyResult<String> {
        let use_typst = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Typst),
            None => false,
        };
        let spec = &self.spec;
        py.detach(|| {
            if use_typst {
                plotato_export_typst::compile_typst_svg(spec).map_err(|e| e.to_string())
            } else {
                plotato_export_svg::render_svg(spec).map_err(|e| e.to_string())
            }
        })
        .map_err(PyRuntimeError::new_err)
    }

    pub fn to_typst(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_export_typst::render_typst(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (compress = true))]
    pub fn to_pdf<'py>(&self, py: Python<'py>, compress: bool) -> PyResult<Bound<'py, PyBytes>> {
        let spec = &self.spec;
        let bytes = py
            .detach(|| {
                plotato_export_pdf::render_pdf_with_compression(spec, compress)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (backend = None, compress = true))]
    pub fn to_pdf_with_backend(
        &self,
        py: Python<'_>,
        backend: Option<&str>,
        compress: bool,
    ) -> PyResult<Py<PyBytes>> {
        let use_typst = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Typst),
            None => false,
        };
        let spec = &self.spec;
        let bytes = py
            .detach(|| {
                if use_typst {
                    plotato_export_typst::compile_typst_pdf(spec).map_err(|e| e.to_string())
                } else {
                    plotato_export_pdf::render_pdf_with_compression(spec, compress)
                        .map_err(|e| e.to_string())
                }
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    #[pyo3(signature = (dpi = None))]
    pub fn to_png<'py>(&self, py: Python<'py>, dpi: Option<f64>) -> PyResult<Bound<'py, PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        let bytes = py
            .detach(|| plotato_render_wgpu::render_png(spec, eff_dpi).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (dpi = None, backend = None))]
    pub fn to_png_with_backend(
        &self,
        py: Python<'_>,
        dpi: Option<f64>,
        backend: Option<&str>,
    ) -> PyResult<Py<PyBytes>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        let opts = match backend {
            None => RenderOptions::quality(eff_dpi),
            Some(b) => match parse_backend_kind(b)? {
                BackendKind::Typst => {
                    let bytes = py
                        .detach(|| {
                            plotato_export_typst::compile_typst_png(spec, eff_dpi)
                                .map_err(|e| e.to_string())
                        })
                        .map_err(PyRuntimeError::new_err)?;
                    return Ok(PyBytes::new(py, &bytes).unbind());
                }
                BackendKind::Cpu => {
                    let bytes = py
                        .detach(|| {
                            plotato_render_wgpu::render_png_cpu(spec, eff_dpi)
                                .map_err(|e| e.to_string())
                        })
                        .map_err(PyRuntimeError::new_err)?;
                    return Ok(PyBytes::new(py, &bytes).unbind());
                }
                BackendKind::WgpuFast => RenderOptions::fast(eff_dpi),
                BackendKind::WgpuQuality | BackendKind::Auto => RenderOptions::quality(eff_dpi),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "backend '{b}' ({other:?}) does not produce raster PNG bytes"
                    )));
                }
            },
        };
        let bytes = py
            .detach(|| {
                plotato_render_wgpu::render_png_with_options(spec, &opts).map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes).unbind())
    }

    #[pyo3(signature = (dpi = None, fast = None, backend = None))]
    pub fn to_rgba<'py>(
        &self,
        py: Python<'py>,
        dpi: Option<f64>,
        fast: Option<bool>,
        backend: Option<&str>,
    ) -> PyResult<Bound<'py, PyArray3<u8>>> {
        let eff_dpi = dpi.unwrap_or(self.spec.dpi);
        if !eff_dpi.is_finite() || eff_dpi <= 0.0 {
            return Err(PyValueError::new_err("dpi must be positive and finite"));
        }
        let spec = &self.spec;
        let use_cpu = match backend {
            Some(b) => matches!(parse_backend_kind(b)?, BackendKind::Cpu),
            None => false,
        };
        let img = if use_cpu {
            py.detach(|| {
                plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi).map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?
        } else {
            let opts = if fast.unwrap_or(true) {
                RenderOptions::fast(eff_dpi)
            } else {
                RenderOptions::quality(eff_dpi)
            };
            py.detach(|| {
                plotato_render_wgpu::render_rgba_with_options(spec, &opts)
                    .map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?
        };
        let arr1 = PyArray1::from_vec(py, img.pixels);
        arr1.reshape([img.height as usize, img.width as usize, 4])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    pub fn to_html(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| plotato_wasm::render_interactive_html(spec).map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (include_js = true, facecolor = None, linked_brush = false))]
    pub fn to_embed_html(
        &self,
        py: Python<'_>,
        include_js: bool,
        facecolor: Option<&str>,
        linked_brush: bool,
    ) -> PyResult<String> {
        let parsed_fc = match facecolor {
            Some(s) => {
                let low = s.trim().to_ascii_lowercase();
                if low == "none" || low == "transparent" {
                    Some(Color::TRANSPARENT)
                } else {
                    Some(parse_color_spec(s, Some(&self.spec.theme.cycle))?)
                }
            }
            None => None,
        };
        let opts = plotato_wasm::EmbedHtmlOptions {
            include_js,
            facecolor: parsed_fc,
            linked_brush,
        };
        let spec = &self.spec;
        py.detach(|| {
            plotato_wasm::render_embed_html_with_options(spec, &opts).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Atomically apply an RFC 6902 JSON Patch string in place to this figure's `FigureSpec`.
    pub fn apply_patch(&mut self, patch_json: &str) -> PyResult<()> {
        self.spec
            .apply_patch(patch_json)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.sync_next_colorbar_id();
        Ok(())
    }

    /// Fast direct in-place mutation of series `x`, `y`, and/or `z` arrays without JSON
    /// serialization round-trips (for 60 FPS interactive slider callbacks).
    #[pyo3(signature = (axes_id, series_idx, x = None, y = None, z = None))]
    pub fn patch_series_data(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        x: Option<&Bound<'_, PyAny>>,
        y: Option<&Bound<'_, PyAny>>,
        z: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let x_vec = match x {
            Some(obj) => {
                let v = extract_1d_f64(obj)?;
                if v.iter().any(|val| !val.is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'x' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        let y_vec = match y {
            Some(obj) => {
                let v = extract_1d_f64(obj)?;
                if v.iter().any(|val| !val.is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'y' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some(v)
            }
            None => None,
        };
        let z_data = match z {
            Some(obj) => {
                let (flat, shape) = if let Ok((flat, nr, nc)) = extract_2d_f64(obj) {
                    (flat, Some((nr, nc)))
                } else {
                    (extract_1d_f64(obj)?, None)
                };
                if flat.iter().any(|val| !val.is_finite()) {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' contains non-finite values (NaN or Inf)",
                    ));
                }
                Some((flat, shape))
            }
            None => None,
        };

        let ax = self.axes_mut(axes_id)?;
        let n_series = ax.series.len();
        let ser = ax.series.get_mut(series_idx).ok_or_else(|| {
            PyIndexError::new_err(format!(
                "series_idx {series_idx} out of range for axes {axes_id} (has {n_series} series)"
            ))
        })?;

        match ser {
            SeriesSpec::Line { x: sx, y: sy, .. } | SeriesSpec::Stem { x: sx, y: sy, .. } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for 2D line/stem series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(sy.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched x ({new_x_len}) and y ({new_y_len}) lengths"
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
            }
            SeriesSpec::ErrorBar {
                x: sx,
                y: sy,
                xerr,
                yerr,
                xerr_low,
                yerr_low,
                ..
            } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for errorbar series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(sy.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched errorbar x ({new_x_len}) and y ({new_y_len}) lengths"
                    )));
                }
                for (name, opt_arr) in [
                    ("xerr", xerr.as_ref()),
                    ("yerr", yerr.as_ref()),
                    ("xerr_low", xerr_low.as_ref()),
                    ("yerr_low", yerr_low.as_ref()),
                ] {
                    if let Some(arr) = opt_arr
                        && arr.len() != new_x_len
                    {
                        return Err(PyValueError::new_err(format!(
                            "errorbar {name} length ({}) does not match updated data length ({new_x_len})",
                            arr.len()
                        )));
                    }
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
            }
            SeriesSpec::Scatter {
                x: sx,
                y: sy,
                sizes,
                c_values,
                source_len,
                source_indices,
                ..
            } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for 2D scatter series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(sy.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched scatter x ({new_x_len}) and y ({new_y_len}) lengths"
                    )));
                }
                if sizes.len() > 1 && sizes.len() != new_x_len {
                    return Err(PyValueError::new_err(format!(
                        "scatter sizes length ({}) does not match updated data length ({new_x_len})",
                        sizes.len()
                    )));
                }
                if let Some(cv) = c_values
                    && cv.len() != new_x_len
                {
                    return Err(PyValueError::new_err(format!(
                        "scatter c_values length ({}) does not match updated data length ({new_x_len})",
                        cv.len()
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
                *source_len = None;
                *source_indices = None;
            }
            SeriesSpec::Bar {
                positions,
                heights,
                bottoms,
                category_labels,
                ..
            } => {
                if z_data.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: 'z' is not supported for bar series",
                    ));
                }
                let new_x_len = x_vec.as_ref().map_or(positions.len(), Vec::len);
                let new_y_len = y_vec.as_ref().map_or(heights.len(), Vec::len);
                if new_x_len != new_y_len {
                    return Err(PyValueError::new_err(format!(
                        "mismatched bar positions ({new_x_len}) and heights ({new_y_len}) lengths"
                    )));
                }
                if let Some(b) = bottoms
                    && b.len() != new_x_len
                {
                    return Err(PyValueError::new_err(format!(
                        "bar bottoms length ({}) does not match updated data length ({new_x_len})",
                        b.len()
                    )));
                }
                if let Some(cl) = category_labels
                    && cl.len() != new_x_len
                {
                    return Err(PyValueError::new_err(format!(
                        "bar category_labels length ({}) does not match updated data length ({new_x_len})",
                        cl.len()
                    )));
                }
                if let Some(nx) = x_vec {
                    *positions = nx;
                }
                if let Some(ny) = y_vec {
                    *heights = ny;
                }
            }
            SeriesSpec::FillBetween { x: sx, y1, y2, .. } => {
                let z_vec = match z_data {
                    Some((v, None)) => Some(v),
                    Some((_, Some(_))) => {
                        return Err(PyValueError::new_err(
                            "patch_series_data: fill_between 'z' (y2) must be 1D",
                        ));
                    }
                    None => None,
                };
                let lx = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let ly1 = y_vec.as_ref().map_or(y1.len(), Vec::len);
                let ly2 = z_vec.as_ref().map_or(y2.len(), Vec::len);
                if lx != ly1 || lx != ly2 {
                    return Err(PyValueError::new_err(format!(
                        "mismatched fill_between lengths: x={lx}, y1={ly1}, y2={ly2}"
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *y1 = ny;
                }
                if let Some(nz) = z_vec {
                    *y2 = nz;
                }
            }
            SeriesSpec::Line3D {
                x: sx,
                y: sy,
                z: sz,
                ..
            } => {
                let z_vec = match z_data {
                    Some((v, None)) => Some(v),
                    Some((_, Some(_))) => {
                        return Err(PyValueError::new_err(
                            "patch_series_data: 3D line 'z' must be 1D",
                        ));
                    }
                    None => None,
                };
                let lx = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let ly = y_vec.as_ref().map_or(sy.len(), Vec::len);
                let lz = z_vec.as_ref().map_or(sz.len(), Vec::len);
                if lx != ly || lx != lz {
                    return Err(PyValueError::new_err(format!(
                        "mismatched 3D lengths: x={lx}, y={ly}, z={lz}"
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
                if let Some(nz) = z_vec {
                    *sz = nz;
                }
            }
            SeriesSpec::Scatter3D {
                x: sx,
                y: sy,
                z: sz,
                sizes,
                c_values,
                ..
            } => {
                let z_vec = match z_data {
                    Some((v, None)) => Some(v),
                    Some((_, Some(_))) => {
                        return Err(PyValueError::new_err(
                            "patch_series_data: 3D scatter 'z' must be 1D",
                        ));
                    }
                    None => None,
                };
                let lx = x_vec.as_ref().map_or(sx.len(), Vec::len);
                let ly = y_vec.as_ref().map_or(sy.len(), Vec::len);
                let lz = z_vec.as_ref().map_or(sz.len(), Vec::len);
                if lx != ly || lx != lz {
                    return Err(PyValueError::new_err(format!(
                        "mismatched 3D lengths: x={lx}, y={ly}, z={lz}"
                    )));
                }
                if sizes.len() > 1 && sizes.len() != lx {
                    return Err(PyValueError::new_err(format!(
                        "scatter3d sizes length ({}) does not match updated data length ({lx})",
                        sizes.len()
                    )));
                }
                if let Some(cv) = c_values
                    && cv.len() != lx
                {
                    return Err(PyValueError::new_err(format!(
                        "scatter3d c_values length ({}) does not match updated data length ({lx})",
                        cv.len()
                    )));
                }
                if let Some(nx) = x_vec {
                    *sx = nx;
                }
                if let Some(ny) = y_vec {
                    *sy = ny;
                }
                if let Some(nz) = z_vec {
                    *sz = nz;
                }
            }
            SeriesSpec::Image {
                data, nrows, ncols, ..
            } => {
                if x_vec.is_some() || y_vec.is_some() {
                    return Err(PyValueError::new_err(
                        "patch_series_data: Image series only accepts 'z' data",
                    ));
                }
                if let Some((flat, shape)) = z_data {
                    if let Some((nr, nc)) = shape {
                        if nr == 0 || nc == 0 {
                            return Err(PyValueError::new_err("Image z array must be non-empty"));
                        }
                        *nrows = nr;
                        *ncols = nc;
                        *data = flat;
                    } else {
                        if flat.len() != (*nrows) * (*ncols) {
                            return Err(PyValueError::new_err(format!(
                                "Image z length ({}) != nrows*ncols ({}*{})",
                                flat.len(),
                                *nrows,
                                *ncols
                            )));
                        }
                        *data = flat;
                    }
                }
            }
            SeriesSpec::Surface3D {
                x: sx,
                y: sy,
                z: sz,
                nrows,
                ncols,
                ..
            }
            | SeriesSpec::Contour {
                x: sx,
                y: sy,
                z: sz,
                nrows,
                ncols,
                ..
            } => {
                let target_nc = x_vec.as_ref().map_or(*ncols, Vec::len);
                let target_nr = y_vec.as_ref().map_or(*nrows, Vec::len);
                if let Some((flat, shape)) = z_data {
                    if let Some((nr, nc)) = shape
                        && (nr != target_nr || nc != target_nc)
                    {
                        return Err(PyValueError::new_err(format!(
                            "z shape ({nr}, {nc}) does not match expected ({target_nr}, {target_nc})"
                        )));
                    }
                    if flat.len() != target_nr * target_nc {
                        return Err(PyValueError::new_err(format!(
                            "z length ({}) != nrows*ncols ({}*{})",
                            flat.len(),
                            target_nr,
                            target_nc
                        )));
                    }
                    if let Some(nx) = x_vec {
                        *sx = nx;
                    }
                    if let Some(ny) = y_vec {
                        *sy = ny;
                    }
                    *nrows = target_nr;
                    *ncols = target_nc;
                    *sz = flat;
                } else {
                    if target_nr * target_nc != sz.len() {
                        return Err(PyValueError::new_err(format!(
                            "updated grid ({target_nr}*{target_nc}) does not match existing z length ({})",
                            sz.len()
                        )));
                    }
                    if let Some(nx) = x_vec {
                        *sx = nx;
                    }
                    if let Some(ny) = y_vec {
                        *sy = ny;
                    }
                    *nrows = target_nr;
                    *ncols = target_nc;
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "patch_series_data does not support series variant {:?}; use apply_patch instead",
                    std::mem::discriminant(other)
                )));
            }
        }
        Ok(())
    }

    pub fn to_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| spec.to_json().map_err(|e| e.to_string()))
            .map_err(PyRuntimeError::new_err)
    }

    pub fn clone_handle(&self) -> Self {
        self.clone()
    }

    pub fn dpi(&self) -> f64 {
        self.spec.dpi
    }

    pub fn has_suptitle(&self) -> bool {
        self.spec.suptitle.is_some()
    }

    pub fn axes_inversion(&self, axes_id: usize) -> PyResult<(bool, bool)> {
        let ax = self.axes_ref(axes_id)?;
        Ok((ax.config.invert_x, ax.config.invert_y))
    }

    pub fn axes_projection(&self, axes_id: usize) -> Option<&'static str> {
        let ax = self
            .spec
            .axes
            .iter()
            .find(|a| a.id == axes_id)
            .or_else(|| {
                self.spec
                    .axes
                    .iter()
                    .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            })?;
        Some(match &ax.projection {
            AxesProjection::Cartesian2D => "cartesian2d",
            AxesProjection::ThreeD(_) => "threed",
            AxesProjection::Polar => "polar",
            AxesProjection::Geo { .. } => "geo",
            AxesProjection::Globe3D { .. } => "globe3d",
            AxesProjection::Wcs(_) => "wcs",
            AxesProjection::Taylor { .. } => "taylor",
        })
    }

    pub fn axes_series_count(&self, axes_id: usize) -> usize {
        self.spec
            .axes
            .iter()
            .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            .map_or(0, |ax| ax.series.len())
    }

    pub fn axes_labels(&self, axes_id: usize) -> (Option<String>, Option<String>) {
        self.spec
            .axes
            .iter()
            .find_map(|a| Self::axes_ref_recursive(a, axes_id))
            .map_or((None, None), |ax| {
                (ax.config.xlabel.clone(), ax.config.ylabel.clone())
            })
    }

    pub fn axes_has_labeled_mappable_or_panel(&self, axes_ids: Vec<usize>) -> bool {
        for aid in axes_ids {
            if let Some(ax) = self
                .spec
                .axes
                .iter()
                .find_map(|a| Self::axes_ref_recursive(a, aid))
                && Self::has_labeled_mappable_or_panel_recursive(ax, false)
            {
                return true;
            }
        }
        false
    }

    /// Remove any existing `GuideSpec::Legend` attached to `GuideTarget::Axes(axes_id)`
    /// at the given location string without roundtripping the full spec through JSON.
    pub fn remove_axes_legend_at(&mut self, axes_id: usize, loc: &str) -> PyResult<bool> {
        let Ok(want_loc) = parse_legend_location(loc) else {
            return Ok(false);
        };
        let before = self.spec.guides.len();
        self.spec.guides.retain(|g| {
            !matches!(
                g,
                GuideSpec::Legend {
                    target: GuideTarget::Axes(id),
                    loc,
                    ..
                } if *id == axes_id && *loc == want_loc
            )
        });
        Ok(self.spec.guides.len() != before)
    }

    /// Apply cheap in-place pre-render fixups directly in Rust memory and report whether
    /// Python's full JSON-based `_sync_spec_for_render` still has work to do.
    pub fn apply_fast_render_sync(&mut self, is_mosaic: bool) -> bool {
        let n_axes = self.spec.axes.len();
        if n_axes == 0 {
            return false;
        }

        let sx_lvl = self
            .spec
            .grid
            .share_x_level
            .unwrap_or(match self.spec.grid.share_x {
                ShareMode::None => 0,
                _ => 3,
            });
        let sy_lvl = self
            .spec
            .grid
            .share_y_level
            .unwrap_or(match self.spec.grid.share_y {
                ShareMode::None => 0,
                _ => 3,
            });

        let mut needs_json = false;
        let mut all_x_top = n_axes > 1 && sx_lvl >= 3;
        let mut all_y_right = n_axes > 1 && sy_lvl >= 3;

        if n_axes > 1 && is_mosaic && self.spec.abc.as_ref().is_some_and(|a| !a.style.is_empty()) {
            needs_json = true;
        }

        for (idx, ax) in self.spec.axes.iter_mut().enumerate() {
            if !ax.panels.is_empty() || !ax.insets.is_empty() {
                needs_json = true;
            }
            if let AxesProjection::Geo {
                projection,
                show_coastlines,
                land_color,
                lonlim,
                latlim,
                ..
            } = &mut ax.projection
            {
                if *show_coastlines && land_color.is_none() {
                    *land_color = Some(Color::rgba(0.0, 0.0, 0.0, 0.0));
                }
                let is_rectilinear = matches!(
                    projection,
                    GeoProjection::PlateCarree | GeoProjection::Mercator
                );
                if is_rectilinear
                    && ((lonlim.is_some() && latlim.is_some() && self.spec.size_in.is_none())
                        || (n_axes > 1 && (sx_lvl >= 3 || sy_lvl >= 3)))
                {
                    needs_json = true;
                }
            }
            if n_axes > 1 {
                if idx > 0 && self.spec.abc.is_none() && ax.config.abc_override.is_some() {
                    needs_json = true;
                }
                if ax.config.x_tick_loc != Some(Side::Top) {
                    all_x_top = false;
                }
                if ax.config.y_tick_loc != Some(Side::Right) {
                    all_y_right = false;
                }
                if sx_lvl >= 1
                    && ax
                        .config
                        .xlabel
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                {
                    needs_json = true;
                }
                if sy_lvl >= 1
                    && ax
                        .config
                        .ylabel
                        .as_deref()
                        .is_some_and(|s| !s.trim().is_empty())
                {
                    needs_json = true;
                }
            }
        }

        needs_json || all_x_top || all_y_right
    }

    #[getter]
    pub fn schema_version(&self) -> u32 {
        self.spec.schema_version
    }

    #[staticmethod]
    pub fn from_json(py: Python<'_>, json: &str) -> PyResult<Self> {
        let spec = py
            .detach(|| {
                let spec = FigureSpec::from_json(json).map_err(|e| e.to_string())?;
                spec.validate().map_err(|e| e.to_string())?;
                Ok::<FigureSpec, String>(spec)
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self::from_spec(spec))
    }

    /// Return all axes IDs recursively (top-level axes, twins, panels, insets) in exact DFS order.
    pub fn all_axes_ids(&self) -> Vec<usize> {
        self.spec.all_axes_ids()
    }

    /// Return `(nrows, ncols, dpi, [(ax_id, (row, col, rowspan, colspan), is_3d, [(panel_side, panel_ax_id), ...]), ...])`
    /// for zero-JSON Python `Figure` construction after native Rust composition.
    #[allow(clippy::type_complexity)]
    pub fn compose_meta(
        &self,
    ) -> (
        usize,
        usize,
        f64,
        Vec<(
            usize,
            (usize, usize, usize, usize),
            bool,
            Vec<(String, usize)>,
        )>,
    ) {
        let axes_meta = self
            .spec
            .axes
            .iter()
            .map(|ax| {
                let is_3d = matches!(
                    ax.projection,
                    AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }
                );
                let panels: Vec<(String, usize)> = ax
                    .panels
                    .iter()
                    .map(|p| {
                        let side_str = match p.side {
                            Side::Left => "left",
                            Side::Right => "right",
                            Side::Top => "top",
                            Side::Bottom => "bottom",
                        };
                        (side_str.to_string(), p.axes.id)
                    })
                    .collect();
                (
                    ax.id,
                    (ax.cell.row, ax.cell.col, ax.cell.rowspan, ax.cell.colspan),
                    is_3d,
                    panels,
                )
            })
            .collect();
        (
            self.spec.grid.nrows,
            self.spec.grid.ncols,
            self.spec.dpi,
            axes_meta,
        )
    }

    /// Compose a recursive Python tree (`FigureHandle`, `None`, or `("h"|"v", children, ratios)`)
    /// directly in Rust without JSON serialization overhead.
    #[staticmethod]
    #[pyo3(signature = (
        tree,
        abc = None,
        abc_loc = None,
        suptitle = None,
        collect_legends = None,
        wspace_pt = None,
        hspace_pt = None,
        size_in = None,
        theme = None,
        align_labels = None,
        align_row_titles = None,
        share_x = None,
        share_y = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compose_tree(
        tree: &Bound<'_, PyAny>,
        abc: Option<String>,
        abc_loc: Option<String>,
        suptitle: Option<String>,
        collect_legends: Option<String>,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        size_in: Option<(f64, f64)>,
        theme: Option<String>,
        align_labels: Option<bool>,
        align_row_titles: Option<bool>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let root = extract_compose_node(tree)?;
        let opts = build_compose_options(
            abc,
            abc_loc,
            suptitle,
            collect_legends,
            wspace_pt,
            hspace_pt,
            size_in,
            theme,
            align_labels,
            align_row_titles,
            share_x,
            share_y,
        )?;
        let spec =
            core_compose_specs(&root, &opts).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self::from_spec(spec))
    }

    /// Compose a 2D list of rows of optional `FigureHandle`s (supports rectangular and jagged
    /// rows, with `None` as an empty spacer) directly in Rust.
    #[staticmethod]
    #[pyo3(signature = (
        handles_2d,
        width_ratios = None,
        height_ratios = None,
        abc = None,
        abc_loc = None,
        suptitle = None,
        collect_legends = None,
        wspace_pt = None,
        hspace_pt = None,
        size_in = None,
        theme = None,
        align_labels = None,
        align_row_titles = None,
        share_x = None,
        share_y = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn compose_grid(
        handles_2d: Vec<Vec<Option<PyRef<'_, FigureHandle>>>>,
        width_ratios: Option<Vec<f64>>,
        height_ratios: Option<Vec<f64>>,
        abc: Option<String>,
        abc_loc: Option<String>,
        suptitle: Option<String>,
        collect_legends: Option<String>,
        wspace_pt: Option<f64>,
        hspace_pt: Option<f64>,
        size_in: Option<(f64, f64)>,
        theme: Option<String>,
        align_labels: Option<bool>,
        align_row_titles: Option<bool>,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let rows: Vec<Vec<Option<&FigureSpec>>> = handles_2d
            .iter()
            .map(|r| {
                r.iter()
                    .map(|opt| opt.as_deref().map(|h| &h.spec))
                    .collect()
            })
            .collect();
        let opts = build_compose_options(
            abc,
            abc_loc,
            suptitle,
            collect_legends,
            wspace_pt,
            hspace_pt,
            size_in,
            theme,
            align_labels,
            align_row_titles,
            share_x,
            share_y,
        )?;
        let spec = core_compose_grid(
            &rows,
            width_ratios.as_deref(),
            height_ratios.as_deref(),
            &opts,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self::from_spec(spec))
    }

    /// Replace this handle's `FigureSpec` in place from JSON, preserving Python handle
    /// identity across all axes, twins, panels, and insets attached to the figure.
    pub fn restore_from_json(&mut self, py: Python<'_>, json: &str) -> PyResult<()> {
        let spec = py
            .detach(|| {
                let spec = FigureSpec::from_json(json).map_err(|e| e.to_string())?;
                spec.validate().map_err(|e| e.to_string())?;
                Ok::<FigureSpec, String>(spec)
            })
            .map_err(PyValueError::new_err)?;
        self.spec = spec;
        self.sync_next_colorbar_id();
        Ok(())
    }

    /// Remove annotations at the given 0-based indices on `axes_id` in place.
    pub fn remove_axes_annotations_at(
        &mut self,
        axes_id: usize,
        indices: Vec<usize>,
    ) -> PyResult<usize> {
        let ax = self.axes_mut(axes_id)?;
        let mut sorted = indices;
        sorted.sort_unstable();
        sorted.dedup();
        let mut removed = 0usize;
        for idx in sorted.into_iter().rev() {
            if idx < ax.annotations.len() {
                ax.annotations.remove(idx);
                removed += 1;
            }
        }
        Ok(removed)
    }

    pub fn layout_json(&self, py: Python<'_>) -> PyResult<String> {
        let spec = &self.spec;
        py.detach(|| {
            let layout = plotato_layout::solve_layout(spec).map_err(|e| e.to_string())?;
            serde_json::to_string_pretty(&layout).map_err(|e| e.to_string())
        })
        .map_err(PyRuntimeError::new_err)
    }

    #[pyo3(signature = (
        journal = None,
        cvd = true,
        cvd_severity = 1.0,
        min_font_pt = None,
        min_contrast = 3.0,
        min_cvd_delta_e = 12.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn check_json(
        &self,
        py: Python<'_>,
        journal: Option<String>,
        cvd: bool,
        cvd_severity: f64,
        min_font_pt: Option<f64>,
        min_contrast: f64,
        min_cvd_delta_e: f64,
    ) -> PyResult<String> {
        let opts = plotato_layout::CheckOptions {
            journal,
            cvd,
            cvd_severity,
            min_font_pt,
            min_contrast,
            min_cvd_delta_e,
        };
        let spec = &self.spec;
        let res = py.detach(|| plotato_layout::check_figure_with(spec, &opts));
        match res {
            Ok(report) => {
                serde_json::to_string(&report).map_err(|e| PyRuntimeError::new_err(e.to_string()))
            }
            Err(plotato_layout::LintError::UnknownJournal(msg))
            | Err(plotato_layout::LintError::InvalidOption(msg)) => Err(PyValueError::new_err(msg)),
            Err(plotato_layout::LintError::Layout(e)) => {
                Err(PyRuntimeError::new_err(e.to_string()))
            }
        }
    }

    #[pyo3(signature = (kind = "deuteranopia", severity = 1.0, dpi = None))]
    pub fn to_cvd_png<'py>(
        &self,
        py: Python<'py>,
        kind: &str,
        severity: f64,
        dpi: Option<f64>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let cvd = kind
            .parse::<plotato_style::CvdType>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(PyValueError::new_err(format!(
                "severity must be finite and in [0.0, 1.0], got {severity}"
            )));
        }
        let eff_dpi = match dpi {
            Some(d) => {
                if !d.is_finite() || d <= 0.0 {
                    return Err(PyValueError::new_err(format!(
                        "dpi must be finite and > 0.0, got {d}"
                    )));
                }
                d
            }
            None => self.spec.dpi,
        };
        let spec = &self.spec;
        let bytes = py
            .detach(|| -> Result<Vec<u8>, String> {
                let mut img = plotato_render_wgpu::render_rgba_cpu(spec, eff_dpi)
                    .map_err(|e| e.to_string())?;
                plotato_style::simulate_cvd_rgba_buffer(&mut img.pixels, cvd, severity);
                plotato_render_wgpu::encode_png(&img).map_err(|e| e.to_string())
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (severity = 1.0, dpi = 120.0))]
    pub fn cvd_preview(&self, py: Python<'_>, severity: f64, dpi: f64) -> PyResult<FigureHandle> {
        if !severity.is_finite() || !(0.0..=1.0).contains(&severity) {
            return Err(PyValueError::new_err(format!(
                "severity must be finite and in [0.0, 1.0], got {severity}"
            )));
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "dpi must be finite and > 0.0, got {dpi}"
            )));
        }
        let spec = &self.spec;
        let preview_spec = py
            .detach(|| -> Result<FigureSpec, String> {
                let base_img =
                    plotato_render_wgpu::render_rgba_cpu(spec, dpi).map_err(|e| e.to_string())?;
                let w = base_img.width as usize;
                let h = base_img.height as usize;
                if w == 0 || h == 0 {
                    return Err("rendered figure has zero dimensions".to_string());
                }

                let mut preview = FigureSpec::subplots(2, 2);
                preview.dpi = dpi;
                preview.grid.share_x = ShareMode::None;
                preview.grid.share_y = ShareMode::None;
                preview.grid.span_x = false;
                preview.grid.span_y = false;
                let aspect = (w as f64 / h as f64).clamp(0.25, 4.0);
                preview.grid.ref_aspect = aspect;
                let panel_w_in = (w as f64 / dpi).clamp(2.4, 5.5);
                preview.grid.ref_width_in = panel_w_in;
                preview.suptitle = Some(if (severity - 1.0).abs() < 1e-6 {
                    "Color Vision Deficiency (CVD) Preview".to_string()
                } else {
                    format!("Color Vision Deficiency (CVD) Preview (severity={severity:.2})")
                });

                let panels: [(&str, Option<plotato_style::CvdType>); 4] = [
                    ("Normal Vision", None),
                    ("Protanopia", Some(plotato_style::CvdType::Protanopia)),
                    ("Deuteranopia", Some(plotato_style::CvdType::Deuteranopia)),
                    ("Tritanopia", Some(plotato_style::CvdType::Tritanopia)),
                ];

                for (idx, (title, cvd_opt)) in panels.into_iter().enumerate() {
                    let mut pixels = base_img.pixels.clone();
                    if let Some(cvd) = cvd_opt {
                        plotato_style::simulate_cvd_rgba_buffer(&mut pixels, cvd, severity);
                    }
                    let ax = &mut preview.axes[idx];
                    ax.config.title = Some(title.to_string());
                    ax.config.spines = Some(plotato_style::SpineVisibility {
                        left: false,
                        right: false,
                        top: false,
                        bottom: false,
                    });
                    ax.config.xtick_loc = Some(TickLoc::Neither);
                    ax.config.ytick_loc = Some(TickLoc::Neither);
                    ax.config.xtick_label_loc = Some(TickLoc::Neither);
                    ax.config.ytick_label_loc = Some(TickLoc::Neither);
                    ax.config.grid_x = Some(false);
                    ax.config.grid_y = Some(false);
                    ax.config.margin_x = Some(0.0);
                    ax.config.margin_y = Some(0.0);
                    ax.config.aspect = Some(1.0);
                    ax.series.push(SeriesSpec::GeoRaster {
                        values: Vec::new(),
                        rgba: Some(pixels),
                        nrows: h,
                        ncols: w,
                        x_bounds: (0.0, w as f64),
                        y_bounds: (0.0, h as f64),
                        colormap: "Viridis".to_string(),
                        vmin: None,
                        vmax: None,
                        interpolation: plotato_core::Interpolation::Bilinear,
                        alpha: 1.0,
                        label: None,
                        zorder: 0,
                        source_crs: None,
                        affine: None,
                    });
                }
                Ok(preview)
            })
            .map_err(PyRuntimeError::new_err)?;
        Ok(FigureHandle::from_spec(preview_spec))
    }

    #[pyo3(signature = (title = None))]
    pub fn show(&self, py: Python<'_>, title: Option<&str>) -> PyResult<()> {
        #[cfg(feature = "in-process-window")]
        {
            let spec = self.spec.clone();
            let title_owned = title.map(str::to_owned);
            py.detach(move || plotato_window::show_figure(spec, title_owned.as_deref()))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
        }
        #[cfg(not(feature = "in-process-window"))]
        {
            let _ = (py, title);
            Err(PyRuntimeError::new_err(
                "in-process gpui window is disabled in _plotato (use fig.show() which launches standalone plotato-view, or build with --features in-process-window)",
            ))
        }
    }

    pub fn set_series_color(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        r: f32,
        g: f32,
        b: f32,
        a: f32,
    ) -> PyResult<bool> {
        if !r.is_finite() || !g.is_finite() || !b.is_finite() || !a.is_finite() {
            return Err(PyValueError::new_err(
                "RGBA color components must be finite",
            ));
        }
        let col = Color::rgba(
            r.clamp(0.0, 1.0),
            g.clamp(0.0, 1.0),
            b.clamp(0.0, 1.0),
            a.clamp(0.0, 1.0),
        );
        let ax = self.axes_mut(axes_id)?;
        let mut changed = false;
        for s_idx in series_indices {
            if let Some(ser) = ax.series.get_mut(s_idx) {
                match ser {
                    SeriesSpec::Line { color, .. }
                    | SeriesSpec::Scatter { color, .. }
                    | SeriesSpec::Bar { color, .. }
                    | SeriesSpec::Histogram { color, .. }
                    | SeriesSpec::BoxPlot { color, .. }
                    | SeriesSpec::ViolinPlot { color, .. }
                    | SeriesSpec::FillBetween { color, .. }
                    | SeriesSpec::ErrorBar { color, .. }
                    | SeriesSpec::Quiver { color, .. }
                    | SeriesSpec::Scatter3D { color, .. }
                    | SeriesSpec::Line3D { color, .. }
                    | SeriesSpec::Barbs { color, .. } => {
                        *color = col;
                        changed = true;
                    }
                    SeriesSpec::StreamPlot { color, .. } => {
                        *color = Some(col);
                        changed = true;
                    }
                    SeriesSpec::Stem {
                        line_color,
                        marker_color,
                        ..
                    } => {
                        *line_color = col;
                        *marker_color = col;
                        changed = true;
                    }
                    SeriesSpec::Mesh3D { face_color, .. } => {
                        *face_color = col;
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
        Ok(changed)
    }

    pub fn set_scatter_facecolors(
        &mut self,
        axes_id: usize,
        series_idx: usize,
        rgba: Vec<(f32, f32, f32, f32)>,
    ) -> PyResult<Option<(Vec<usize>, Option<Vec<Vec<usize>>>)>> {
        if rgba.is_empty() {
            return Ok(None);
        }
        for &(r, g, b, a) in &rgba {
            if !r.is_finite() || !g.is_finite() || !b.is_finite() || !a.is_finite() {
                return Err(PyValueError::new_err(
                    "RGBA color components must be finite",
                ));
            }
        }
        let quantize = |r: f32, g: f32, b: f32, a: f32| -> (u8, u8, u8, u8) {
            (
                (r.clamp(0.0, 1.0) * 255.0).round() as u8,
                (g.clamp(0.0, 1.0) * 255.0).round() as u8,
                (b.clamp(0.0, 1.0) * 255.0).round() as u8,
                (a.clamp(0.0, 1.0) * 255.0).round() as u8,
            )
        };
        let to_color = |(r, g, b, a): (f32, f32, f32, f32)| -> Color {
            Color::rgba(
                r.clamp(0.0, 1.0),
                g.clamp(0.0, 1.0),
                b.clamp(0.0, 1.0),
                a.clamp(0.0, 1.0),
            )
        };

        let ax = self.axes_mut(axes_id)?;
        let Some(entry) = ax.series.get(series_idx) else {
            return Ok(None);
        };
        if !matches!(entry, SeriesSpec::Scatter { .. }) {
            return Ok(None);
        }

        let first_key = quantize(rgba[0].0, rgba[0].1, rgba[0].2, rgba[0].3);
        let all_same = rgba
            .iter()
            .all(|&(r, g, b, a)| quantize(r, g, b, a) == first_key);
        if rgba.len() == 1 || all_same {
            if let SeriesSpec::Scatter { color, .. } = &mut ax.series[series_idx] {
                *color = to_color(rgba[0]);
            }
            return Ok(Some((vec![series_idx], None)));
        }

        let (
            xs,
            ys,
            sizes,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            zorder,
        ) = match &ax.series[series_idx] {
            SeriesSpec::Scatter {
                x,
                y,
                sizes,
                c_values,
                colormap,
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                label,
                zorder,
                ..
            } => (
                x.clone(),
                y.clone(),
                sizes.clone(),
                c_values.clone(),
                colormap.clone(),
                *vmin,
                *vmax,
                *marker,
                *edgecolor,
                *edgewidth,
                *alpha,
                label.clone(),
                *zorder,
            ),
            _ => unreachable!(),
        };

        let n_pts = xs.len();
        if rgba.len() != n_pts || n_pts == 0 {
            return Ok(None);
        }

        let mut groups: Vec<((u8, u8, u8, u8), Color, Vec<usize>)> = Vec::new();
        let mut group_pos: HashMap<(u8, u8, u8, u8), usize> = HashMap::new();
        for (i, &tup) in rgba.iter().enumerate() {
            let k = quantize(tup.0, tup.1, tup.2, tup.3);
            if let Some(&pos) = group_pos.get(&k) {
                groups[pos].2.push(i);
            } else {
                let pos = groups.len();
                group_pos.insert(k, pos);
                groups.push((k, to_color(tup), vec![i]));
            }
        }

        let mut new_entries = Vec::with_capacity(groups.len());
        let mut split_masks = Vec::with_capacity(groups.len());
        for (_, col, pt_idxs) in groups {
            let sub_x: Vec<f64> = pt_idxs.iter().map(|&i| xs[i]).collect();
            let sub_y: Vec<f64> = pt_idxs.iter().map(|&i| ys[i]).collect();
            let sub_sizes: Vec<f64> = if sizes.len() == n_pts {
                pt_idxs.iter().map(|&i| sizes[i]).collect()
            } else {
                sizes.clone()
            };
            let sub_c = c_values.as_ref().map(|cv| {
                if cv.len() == n_pts {
                    pt_idxs.iter().map(|&i| cv[i]).collect()
                } else {
                    cv.clone()
                }
            });
            let entry_label = if new_entries.is_empty() {
                label.clone()
            } else {
                None
            };
            new_entries.push(SeriesSpec::Scatter {
                x: sub_x,
                y: sub_y,
                sizes: sub_sizes,
                color: col,
                c_values: sub_c,
                colormap: colormap.clone(),
                vmin,
                vmax,
                marker,
                edgecolor,
                edgewidth,
                alpha,
                label: entry_label,
                zorder,
                source_len: None,
                source_indices: None,
            });
            split_masks.push(pt_idxs);
        }

        // Replace `series_idx` in place with group 0 and append groups 1.. so sibling
        // artist series indices on this axes never shift.
        let mut iter = new_entries.into_iter();
        let mut new_indices: Vec<usize> = Vec::new();
        if let Some(first) = iter.next() {
            ax.series[series_idx] = first;
            new_indices.push(series_idx);
            for extra in iter {
                new_indices.push(ax.series.len());
                ax.series.push(extra);
            }
        }
        Ok(Some((new_indices, Some(split_masks))))
    }

    #[pyo3(signature = (axes_id, series_indices, sizes, split_masks = None))]
    pub fn set_scatter_sizes(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        sizes: &Bound<'_, PyAny>,
        split_masks: Option<Vec<Vec<usize>>>,
    ) -> PyResult<bool> {
        let sz_vec = if let Ok(scalar) = sizes.extract::<f64>() {
            vec![scalar]
        } else {
            extract_1d_f64(sizes)?
        };
        if sz_vec.is_empty() {
            return Ok(false);
        }
        let ax = self.axes_mut(axes_id)?;
        let mut changed = false;
        for (grp_i, s_idx) in series_indices.into_iter().enumerate() {
            if let Some(SeriesSpec::Scatter {
                x, sizes: sc_sizes, ..
            }) = ax.series.get_mut(s_idx)
            {
                if let Some(ref masks) = split_masks
                    && grp_i < masks.len()
                    && sz_vec.len() > 1
                {
                    let pt_idxs = &masks[grp_i];
                    *sc_sizes = pt_idxs
                        .iter()
                        .map(|&i| sz_vec.get(i).copied().unwrap_or(sz_vec[0]))
                        .collect();
                    changed = true;
                } else if sz_vec.len() == 1 {
                    *sc_sizes = vec![sz_vec[0]];
                    changed = true;
                } else if sz_vec.len() == x.len() {
                    *sc_sizes = sz_vec.clone();
                    changed = true;
                }
            }
        }
        Ok(changed)
    }

    #[pyo3(signature = (axes_id, series_indices, offsets, split_masks = None))]
    pub fn set_scatter_offsets(
        &mut self,
        axes_id: usize,
        series_indices: Vec<usize>,
        offsets: &Bound<'_, PyAny>,
        split_masks: Option<Vec<Vec<usize>>>,
    ) -> PyResult<bool> {
        let (flat, nrows, ncols) = extract_2d_f64(offsets)?;
        if nrows > 0 && ncols < 2 {
            return Err(PyValueError::new_err(format!(
                "offsets must have at least 2 columns, got {ncols}"
            )));
        }
        let ax = self.axes_mut(axes_id)?;
        let mut changed = false;
        for (grp_i, s_idx) in series_indices.into_iter().enumerate() {
            if let Some(SeriesSpec::Scatter { x, y, .. }) = ax.series.get_mut(s_idx) {
                if let Some(ref masks) = split_masks
                    && grp_i < masks.len()
                {
                    let pt_idxs = &masks[grp_i];
                    let mut nx = Vec::with_capacity(pt_idxs.len());
                    let mut ny = Vec::with_capacity(pt_idxs.len());
                    for &i in pt_idxs {
                        if i < nrows {
                            nx.push(flat[i * ncols]);
                            ny.push(flat[i * ncols + 1]);
                        }
                    }
                    *x = nx;
                    *y = ny;
                    changed = true;
                } else if nrows == x.len() {
                    let mut nx = Vec::with_capacity(nrows);
                    let mut ny = Vec::with_capacity(nrows);
                    for i in 0..nrows {
                        nx.push(flat[i * ncols]);
                        ny.push(flat[i * ncols + 1]);
                    }
                    *x = nx;
                    *y = ny;
                    changed = true;
                }
            }
        }
        Ok(changed)
    }

    pub fn set_inset_bounds(
        &mut self,
        host_axes_id: usize,
        inset_axes_id: usize,
        bounds: [f64; 4],
    ) -> PyResult<bool> {
        if bounds.iter().any(|v| !v.is_finite()) || bounds[2] <= 0.0 || bounds[3] <= 0.0 {
            return Err(PyValueError::new_err(
                "inset bounds [x, y, width, height] must be finite with positive width and height",
            ));
        }
        let host = self.axes_mut(host_axes_id)?;
        for inset in &mut host.insets {
            if inset.axes.id == inset_axes_id {
                inset.bounds_frac = bounds;
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn inherit_geo_projection(
        &mut self,
        host_axes_id: usize,
        target_axes_id: usize,
    ) -> PyResult<bool> {
        let host_proj = self.axes_ref(host_axes_id)?.projection.clone();
        let mut cloned_geo = match host_proj {
            AxesProjection::Geo { .. } => host_proj,
            _ => return Ok(false),
        };
        if let AxesProjection::Geo {
            show_labels,
            show_lon_labels,
            show_lat_labels,
            show_minor_graticules,
            ..
        } = &mut cloned_geo
        {
            *show_labels = false;
            *show_lon_labels = Some(false);
            *show_lat_labels = Some(false);
            *show_minor_graticules = Some(false);
        }
        let target = self.axes_mut(target_axes_id)?;
        target.projection = cloned_geo;
        Ok(true)
    }

    pub fn axes_1d_series_colors_labels(
        &self,
        axes_id: usize,
    ) -> PyResult<Vec<(String, Option<String>)>> {
        let ax = self.axes_ref(axes_id)?;
        let mut out = Vec::new();
        for ser in &ax.series {
            let (color, label) = match ser {
                SeriesSpec::Line { color, label, .. }
                | SeriesSpec::Scatter { color, label, .. }
                | SeriesSpec::Bar { color, label, .. }
                | SeriesSpec::FillBetween { color, label, .. }
                | SeriesSpec::Histogram { color, label, .. }
                | SeriesSpec::ErrorBar { color, label, .. } => (*color, label.as_deref()),
                SeriesSpec::Stem {
                    line_color, label, ..
                } => (*line_color, label.as_deref()),
                _ => continue,
            };
            let clean_label = label
                .filter(|s| !s.is_empty() && !s.starts_with('_'))
                .map(str::to_string);
            out.push((color.to_hex(), clean_label));
        }
        Ok(out)
    }

    #[pyo3(signature = (share_x = None, share_y = None))]
    pub fn set_share_modes(
        &mut self,
        share_x: Option<&Bound<'_, PyAny>>,
        share_y: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if let Some(sx) = share_x {
            self.spec.grid.share_x = parse_share_mode(sx)?;
        }
        if let Some(sy) = share_y {
            self.spec.grid.share_y = parse_share_mode(sy)?;
        }
        Ok(())
    }

    pub fn remove_axes(&mut self, axes_id: usize) -> bool {
        fn collect_subtree_ids(ax: &AxesSpec, out: &mut std::collections::HashSet<usize>) {
            out.insert(ax.id);
            if let Some(tw) = &ax.twin_x {
                collect_subtree_ids(tw, out);
            }
            if let Some(tw) = &ax.twin_y {
                collect_subtree_ids(tw, out);
            }
            for tw in &ax.extra_twins {
                collect_subtree_ids(tw, out);
            }
            for p in &ax.panels {
                collect_subtree_ids(&p.axes, out);
            }
            for ins in &ax.insets {
                collect_subtree_ids(&ins.axes, out);
            }
        }
        let mut removed_ids = std::collections::HashSet::new();
        if let Ok(target_ax) = self.axes_ref(axes_id) {
            collect_subtree_ids(target_ax, &mut removed_ids);
        } else {
            removed_ids.insert(axes_id);
        }
        let mut removed = false;
        let prev_len = self.spec.axes.len();
        self.spec.axes.retain(|ax| ax.id != axes_id);
        if self.spec.axes.len() != prev_len {
            removed = true;
        }
        for ax in &mut self.spec.axes {
            if Self::remove_axes_recursive(ax, axes_id) {
                removed = true;
            }
        }
        self.spec.guides.retain(|g| {
            let target = match g {
                GuideSpec::Colorbar { target, .. } | GuideSpec::Legend { target, .. } => target,
            };
            !matches!(target, GuideTarget::Axes(id) if removed_ids.contains(id))
        });
        removed
    }

    pub fn set_axes_cell(
        &mut self,
        axes_id: usize,
        row: usize,
        col: usize,
        rowspan: usize,
        colspan: usize,
    ) -> PyResult<bool> {
        if rowspan == 0 || colspan == 0 {
            return Err(PyValueError::new_err("rowspan and colspan must be >= 1"));
        }
        if row + rowspan > self.spec.grid.nrows || col + colspan > self.spec.grid.ncols {
            return Err(PyValueError::new_err(format!(
                "cell ({row}, {col}, {rowspan}, {colspan}) exceeds {}x{} grid",
                self.spec.grid.nrows, self.spec.grid.ncols
            )));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.cell = GridCell {
            row,
            col,
            rowspan,
            colspan,
        };
        Ok(true)
    }

    // ------------------------------------------------------------------------
    // Scientific Projections, Chemistry & Biosciences (delegated to sci_bindings)
    // ------------------------------------------------------------------------

    #[pyo3(signature = (
        axes_id,
        kind = "schmidt",
        grid_spacing_deg = 10.0,
        major_spacing_deg = Some(30.0),
        show_grid = true,
        show_cardinals = true,
        show_azimuth_ticks = false,
        azimuth_tick_spacing_deg = 30.0,
        n_pts = 121,
        primitive_color = None,
        primitive_linewidth = 1.35,
        grid_color = None,
        grid_linewidth = 0.45,
        grid_alpha = 0.34,
        major_grid_alpha = 0.56,
        cardinal_fontsize = 10.0,
        facecolor = None,
        zorder = 2
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_grid(
        &mut self,
        axes_id: usize,
        kind: &str,
        grid_spacing_deg: f64,
        major_spacing_deg: Option<f64>,
        show_grid: bool,
        show_cardinals: bool,
        show_azimuth_ticks: bool,
        azimuth_tick_spacing_deg: f64,
        n_pts: usize,
        primitive_color: Option<&str>,
        primitive_linewidth: f64,
        grid_color: Option<&str>,
        grid_linewidth: f64,
        grid_alpha: f32,
        major_grid_alpha: f32,
        cardinal_fontsize: f64,
        facecolor: Option<&str>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stereonet_grid(
            axes_id,
            kind,
            grid_spacing_deg,
            major_spacing_deg,
            show_grid,
            show_cardinals,
            show_azimuth_ticks,
            azimuth_tick_spacing_deg,
            n_pts,
            primitive_color,
            primitive_linewidth,
            grid_color,
            grid_linewidth,
            grid_alpha,
            major_grid_alpha,
            cardinal_fontsize,
            facecolor,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        strikes_deg,
        dips_deg,
        kind = "schmidt",
        n_pts = 121,
        color = None,
        cycle_colors = false,
        linewidth = 1.35,
        linestyle = "-",
        alpha = 0.92,
        label = None,
        show_poles = false,
        pole_marker = "o",
        pole_markersize = 30.0,
        zorder = 8
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_planes(
        &mut self,
        axes_id: usize,
        strikes_deg: &Bound<'_, PyAny>,
        dips_deg: &Bound<'_, PyAny>,
        kind: &str,
        n_pts: usize,
        color: Option<&str>,
        cycle_colors: bool,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_poles: bool,
        pole_marker: &str,
        pole_markersize: f64,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stereonet_planes(
            axes_id,
            strikes_deg,
            dips_deg,
            kind,
            n_pts,
            color,
            cycle_colors,
            linewidth,
            linestyle,
            alpha,
            label,
            show_poles,
            pole_marker,
            pole_markersize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        trends_deg,
        plunges_deg,
        kind = "schmidt",
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        marker = "o",
        markersize = 36.0,
        edgecolor = None,
        edgewidth = 0.75,
        alpha = 0.95,
        label = None,
        point_labels = None,
        label_fontsize = 8.0,
        zorder = 10,
        from_strike_dip = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_poles(
        &mut self,
        axes_id: usize,
        trends_deg: &Bound<'_, PyAny>,
        plunges_deg: &Bound<'_, PyAny>,
        kind: &str,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        marker: &str,
        markersize: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        point_labels: Option<Vec<String>>,
        label_fontsize: f64,
        zorder: i32,
        from_strike_dip: bool,
    ) -> PyResult<()> {
        self.sci_add_stereonet_poles(
            axes_id,
            trends_deg,
            plunges_deg,
            kind,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            marker,
            markersize,
            edgecolor,
            edgewidth,
            alpha,
            label,
            point_labels,
            label_fontsize,
            zorder,
            from_strike_dip,
        )
    }

    #[pyo3(signature = (
        axes_id,
        trend_deg,
        plunge_deg,
        half_angle_deg,
        kind = "schmidt",
        n_pts = 121,
        color = None,
        linewidth = 1.35,
        linestyle = "--",
        alpha = 0.92,
        label = None,
        zorder = 8
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stereonet_small_circle(
        &mut self,
        axes_id: usize,
        trend_deg: f64,
        plunge_deg: f64,
        half_angle_deg: f64,
        kind: &str,
        n_pts: usize,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stereonet_small_circle(
            axes_id,
            trend_deg,
            plunge_deg,
            half_angle_deg,
            kind,
            n_pts,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        directions = None,
        kind = "wulff",
        show_grid = true,
        grid_spacing_deg = 15.0,
        show_vertex_labels = true,
        label_001 = "[001]",
        label_101 = "[101]",
        label_111 = "[111]",
        n_arc_pts = 96,
        edge_color = None,
        edge_linewidth = 1.35,
        grid_color = None,
        grid_alpha = 0.34,
        facecolor = None,
        vertex_fontsize = 10.0,
        color_by_ipf = true,
        color = None,
        marker = "o",
        markersize = 38.0,
        edgecolor = None,
        edgewidth = 0.75,
        alpha = 0.95,
        label = None,
        direction_labels = None,
        label_fontsize = 8.0,
        zorder = 4
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ipf_triangle(
        &mut self,
        axes_id: usize,
        directions: Option<&Bound<'_, PyAny>>,
        kind: &str,
        show_grid: bool,
        grid_spacing_deg: f64,
        show_vertex_labels: bool,
        label_001: &str,
        label_101: &str,
        label_111: &str,
        n_arc_pts: usize,
        edge_color: Option<&str>,
        edge_linewidth: f64,
        grid_color: Option<&str>,
        grid_alpha: f32,
        facecolor: Option<&str>,
        vertex_fontsize: f64,
        color_by_ipf: bool,
        color: Option<&str>,
        marker: &str,
        markersize: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        direction_labels: Option<Vec<String>>,
        label_fontsize: f64,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_ipf_triangle(
            axes_id,
            directions,
            kind,
            show_grid,
            grid_spacing_deg,
            show_vertex_labels,
            label_001,
            label_101,
            label_111,
            n_arc_pts,
            edge_color,
            edge_linewidth,
            grid_color,
            grid_alpha,
            facecolor,
            vertex_fontsize,
            color_by_ipf,
            color,
            marker,
            markersize,
            edgecolor,
            edgewidth,
            alpha,
            label,
            direction_labels,
            label_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        resistance_circles = None,
        reactance_arcs = None,
        admittance_grid = false,
        vswr_circles = None,
        show_labels = true,
        show_vswr_labels = true,
        border_color = None,
        border_linewidth = 1.25,
        grid_color = None,
        grid_linewidth = 0.65,
        grid_alpha = 0.65,
        admittance_color = None,
        admittance_linewidth = 0.55,
        admittance_linestyle = "--",
        admittance_alpha = 0.38,
        vswr_color = None,
        vswr_linewidth = 0.85,
        vswr_linestyle = "--",
        vswr_alpha = 0.78,
        label_color = None,
        label_fontsize = 7.8,
        curve_samples = 160
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_smith_grid(
        &mut self,
        axes_id: usize,
        resistance_circles: Option<&Bound<'_, PyAny>>,
        reactance_arcs: Option<&Bound<'_, PyAny>>,
        admittance_grid: bool,
        vswr_circles: Option<&Bound<'_, PyAny>>,
        show_labels: bool,
        show_vswr_labels: bool,
        border_color: Option<&str>,
        border_linewidth: f64,
        grid_color: Option<&str>,
        grid_linewidth: f64,
        grid_alpha: f32,
        admittance_color: Option<&str>,
        admittance_linewidth: f64,
        admittance_linestyle: &str,
        admittance_alpha: f32,
        vswr_color: Option<&str>,
        vswr_linewidth: f64,
        vswr_linestyle: &str,
        vswr_alpha: f32,
        label_color: Option<&str>,
        label_fontsize: f64,
        curve_samples: usize,
    ) -> PyResult<()> {
        self.sci_add_smith_grid(
            axes_id,
            resistance_circles,
            reactance_arcs,
            admittance_grid,
            vswr_circles,
            show_labels,
            show_vswr_labels,
            border_color,
            border_linewidth,
            grid_color,
            grid_linewidth,
            grid_alpha,
            admittance_color,
            admittance_linewidth,
            admittance_linestyle,
            admittance_alpha,
            vswr_color,
            vswr_linewidth,
            vswr_linestyle,
            vswr_alpha,
            label_color,
            label_fontsize,
            curve_samples,
        )
    }

    #[pyo3(signature = (
        axes_id,
        z_real,
        z_imag,
        z0 = 50.0,
        color = None,
        linewidth = 1.8,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        marker = "none",
        markersize = 4.0,
        freq_markers = None,
        freq_marker_size = 36.0,
        freq_marker_shape = "o",
        freq_label_fontsize = 7.8,
        show_start_marker = true,
        show_end_marker = true,
        endpoint_marker_size = 48.0,
        start_label = None,
        end_label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_smith_impedance(
        &mut self,
        axes_id: usize,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        z0: f64,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        marker: &str,
        markersize: f64,
        freq_markers: Option<Vec<(usize, String)>>,
        freq_marker_size: f64,
        freq_marker_shape: &str,
        freq_label_fontsize: f64,
        show_start_marker: bool,
        show_end_marker: bool,
        endpoint_marker_size: f64,
        start_label: Option<String>,
        end_label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Vec<(f64, f64)>> {
        self.sci_add_smith_impedance(
            axes_id,
            z_real,
            z_imag,
            z0,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            marker,
            markersize,
            freq_markers,
            freq_marker_size,
            freq_marker_shape,
            freq_label_fontsize,
            show_start_marker,
            show_end_marker,
            endpoint_marker_size,
            start_label,
            end_label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        p_bottom = 1050.0,
        p_top = 100.0,
        p_ref = 1000.0,
        skew_deg = 45.0,
        tlim = (-40.0, 50.0),
        pressure_levels = None,
        isotherms = None,
        dry_adiabats = None,
        moist_adiabats = None,
        mixing_ratios = None,
        mixing_ratio_p_top = 400.0,
        show_isobars = true,
        show_isotherms = true,
        highlight_zero_isotherm = true,
        show_dry_adiabats = true,
        show_moist_adiabats = true,
        show_mixing_ratios = true,
        show_labels = true,
        curve_steps = 80,
        isobar_color = None,
        isotherm_color = None,
        zero_isotherm_color = None,
        dry_adiabat_color = None,
        moist_adiabat_color = None,
        mixing_ratio_color = None,
        label_fontsize = 7.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_skewt_grid(
        &mut self,
        axes_id: usize,
        p_bottom: f64,
        p_top: f64,
        p_ref: f64,
        skew_deg: f64,
        tlim: (f64, f64),
        pressure_levels: Option<&Bound<'_, PyAny>>,
        isotherms: Option<&Bound<'_, PyAny>>,
        dry_adiabats: Option<&Bound<'_, PyAny>>,
        moist_adiabats: Option<&Bound<'_, PyAny>>,
        mixing_ratios: Option<&Bound<'_, PyAny>>,
        mixing_ratio_p_top: f64,
        show_isobars: bool,
        show_isotherms: bool,
        highlight_zero_isotherm: bool,
        show_dry_adiabats: bool,
        show_moist_adiabats: bool,
        show_mixing_ratios: bool,
        show_labels: bool,
        curve_steps: usize,
        isobar_color: Option<&str>,
        isotherm_color: Option<&str>,
        zero_isotherm_color: Option<&str>,
        dry_adiabat_color: Option<&str>,
        moist_adiabat_color: Option<&str>,
        mixing_ratio_color: Option<&str>,
        label_fontsize: f64,
    ) -> PyResult<()> {
        self.sci_add_skewt_grid(
            axes_id,
            p_bottom,
            p_top,
            p_ref,
            skew_deg,
            tlim,
            pressure_levels,
            isotherms,
            dry_adiabats,
            moist_adiabats,
            mixing_ratios,
            mixing_ratio_p_top,
            show_isobars,
            show_isotherms,
            highlight_zero_isotherm,
            show_dry_adiabats,
            show_moist_adiabats,
            show_mixing_ratios,
            show_labels,
            curve_steps,
            isobar_color,
            isotherm_color,
            zero_isotherm_color,
            dry_adiabat_color,
            moist_adiabat_color,
            mixing_ratio_color,
            label_fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        pressure_hpa,
        temp_c,
        dewpoint_c = None,
        p_ref = 1000.0,
        skew_deg = 45.0,
        temp_color = None,
        dewpoint_color = None,
        parcel_color = None,
        cape_color = None,
        cin_color = None,
        cape_alpha = 0.22,
        cin_alpha = 0.18,
        linewidth = 2.0,
        parcel_linewidth = 1.4,
        show_parcel = false,
        shade_cape = false,
        shade_cin = false,
        show_lcl_marker = false,
        show_legend = true,
        temp_label = None,
        dewpoint_label = None,
        parcel_label = None,
        zorder = 10
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_skewt_sounding(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        pressure_hpa: &Bound<'_, PyAny>,
        temp_c: &Bound<'_, PyAny>,
        dewpoint_c: Option<&Bound<'_, PyAny>>,
        p_ref: f64,
        skew_deg: f64,
        temp_color: Option<&str>,
        dewpoint_color: Option<&str>,
        parcel_color: Option<&str>,
        cape_color: Option<&str>,
        cin_color: Option<&str>,
        cape_alpha: f32,
        cin_alpha: f32,
        linewidth: f64,
        parcel_linewidth: f64,
        show_parcel: bool,
        shade_cape: bool,
        shade_cin: bool,
        show_lcl_marker: bool,
        show_legend: bool,
        temp_label: Option<String>,
        dewpoint_label: Option<String>,
        parcel_label: Option<String>,
        zorder: i32,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_skewt_sounding(
            py,
            axes_id,
            pressure_hpa,
            temp_c,
            dewpoint_c,
            p_ref,
            skew_deg,
            temp_color,
            dewpoint_color,
            parcel_color,
            cape_color,
            cin_color,
            cape_alpha,
            cin_alpha,
            linewidth,
            parcel_linewidth,
            show_parcel,
            shade_cape,
            shade_cin,
            show_lcl_marker,
            show_legend,
            temp_label,
            dewpoint_label,
            parcel_label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        distance_rings = None,
        n_radial_rays = 12,
        show_ring_labels = true,
        ring_label_angle_deg = 45.0,
        disk_facecolor = None,
        disk_face_alpha = 0.12,
        boundary_color = None,
        boundary_linewidth = 1.4,
        grid_color = None,
        grid_linewidth = 0.65,
        grid_alpha = 0.38,
        grid_linestyle = "--",
        horocycles = None,
        horocycle_color = None,
        horocycle_linewidth = 0.85,
        horocycle_alpha = 0.55,
        tiling = None,
        origin = None,
        pad = 0.08,
        n_circle_pts = 180
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_poincare_grid(
        &mut self,
        axes_id: usize,
        distance_rings: Option<&Bound<'_, PyAny>>,
        n_radial_rays: usize,
        show_ring_labels: bool,
        ring_label_angle_deg: f64,
        disk_facecolor: Option<&str>,
        disk_face_alpha: f32,
        boundary_color: Option<&str>,
        boundary_linewidth: f64,
        grid_color: Option<&str>,
        grid_linewidth: f64,
        grid_alpha: f32,
        grid_linestyle: &str,
        horocycles: Option<Vec<(f64, f64)>>,
        horocycle_color: Option<&str>,
        horocycle_linewidth: f64,
        horocycle_alpha: f32,
        tiling: Option<&Bound<'_, PyAny>>,
        origin: Option<(f64, f64)>,
        pad: f64,
        n_circle_pts: usize,
    ) -> PyResult<()> {
        self.sci_add_poincare_grid(
            axes_id,
            distance_rings,
            n_radial_rays,
            show_ring_labels,
            ring_label_angle_deg,
            disk_facecolor,
            disk_face_alpha,
            boundary_color,
            boundary_linewidth,
            grid_color,
            grid_linewidth,
            grid_alpha,
            grid_linestyle,
            horocycles,
            horocycle_color,
            horocycle_linewidth,
            horocycle_alpha,
            tiling,
            origin,
            pad,
            n_circle_pts,
        )
    }

    #[pyo3(signature = (
        axes_id,
        edges,
        color = None,
        colors = None,
        linewidth = 1.2,
        linestyle = "-",
        alpha = 0.82,
        n_pts = 48,
        origin = None,
        label = None,
        zorder = 10
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_poincare_geodesics(
        &mut self,
        axes_id: usize,
        edges: &Bound<'_, PyAny>,
        color: Option<&str>,
        colors: Option<Vec<String>>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        n_pts: usize,
        origin: Option<(f64, f64)>,
        label: Option<String>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_poincare_geodesics(
            axes_id, edges, color, colors, linewidth, linestyle, alpha, n_pts, origin, label,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        nodes,
        labels = None,
        color = None,
        colors = None,
        marker = "o",
        marker_size = 42.0,
        scale_by_conformal_factor = false,
        min_marker_size = 6.0,
        edgecolor = None,
        edgewidth = 0.8,
        alpha = 0.95,
        label = None,
        show_labels = true,
        label_fontsize = 8.0,
        label_color = None,
        label_offset = 0.045,
        origin = None,
        zorder = 15
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_poincare_nodes(
        &mut self,
        axes_id: usize,
        nodes: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        color: Option<&str>,
        colors: Option<Vec<String>>,
        marker: &str,
        marker_size: f64,
        scale_by_conformal_factor: bool,
        min_marker_size: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        show_labels: bool,
        label_fontsize: f64,
        label_color: Option<&str>,
        label_offset: f64,
        origin: Option<(f64, f64)>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_poincare_nodes(
            axes_id,
            nodes,
            labels,
            color,
            colors,
            marker,
            marker_size,
            scale_by_conformal_factor,
            min_marker_size,
            edgecolor,
            edgewidth,
            alpha,
            label,
            show_labels,
            label_fontsize,
            label_color,
            label_offset,
            origin,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        azim_deg = -45.0,
        elev_deg = 20.0,
        labels = None,
        show_grid = true,
        grid_steps = 5,
        edge_color = None,
        front_edge_width = 1.25,
        back_edge_width = 0.95,
        back_edge_alpha = 0.55,
        grid_color = None,
        grid_width = 0.55,
        grid_alpha = 0.24,
        label_color = None,
        label_fontsize = 9.5,
        pad_frac = 0.22
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quaternary_frame(
        &mut self,
        axes_id: usize,
        azim_deg: f64,
        elev_deg: f64,
        labels: Option<[String; 4]>,
        show_grid: bool,
        grid_steps: usize,
        edge_color: Option<&str>,
        front_edge_width: f64,
        back_edge_width: f64,
        back_edge_alpha: f32,
        grid_color: Option<&str>,
        grid_width: f64,
        grid_alpha: f32,
        label_color: Option<&str>,
        label_fontsize: f64,
        pad_frac: f64,
    ) -> PyResult<()> {
        self.sci_add_quaternary_frame(
            axes_id,
            azim_deg,
            elev_deg,
            labels,
            show_grid,
            grid_steps,
            edge_color,
            front_edge_width,
            back_edge_width,
            back_edge_alpha,
            grid_color,
            grid_width,
            grid_alpha,
            label_color,
            label_fontsize,
            pad_frac,
        )
    }

    #[pyo3(signature = (
        axes_id,
        a,
        b,
        c,
        d,
        azim_deg = -45.0,
        elev_deg = 20.0,
        color = None,
        c_values = None,
        colormap = None,
        vmin = None,
        vmax = None,
        sizes = None,
        marker_size = 36.0,
        marker = "o",
        edgecolor = None,
        edgewidth = 0.6,
        alpha = 0.9,
        label = None,
        drop_lines = false,
        drop_line_color = None,
        drop_line_width = 0.7,
        drop_line_style = ":",
        drop_line_alpha = 0.45,
        depth_size_scale = 0.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quaternary_scatter(
        &mut self,
        axes_id: usize,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        c: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        azim_deg: f64,
        elev_deg: f64,
        color: Option<&str>,
        c_values: Option<&Bound<'_, PyAny>>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        sizes: Option<&Bound<'_, PyAny>>,
        marker_size: f64,
        marker: &str,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        label: Option<String>,
        drop_lines: bool,
        drop_line_color: Option<&str>,
        drop_line_width: f64,
        drop_line_style: &str,
        drop_line_alpha: f32,
        depth_size_scale: f64,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        self.sci_add_quaternary_scatter(
            axes_id,
            a,
            b,
            c,
            d,
            azim_deg,
            elev_deg,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            sizes,
            marker_size,
            marker,
            edgecolor,
            edgewidth,
            alpha,
            label,
            drop_lines,
            drop_line_color,
            drop_line_width,
            drop_line_style,
            drop_line_alpha,
            depth_size_scale,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        a,
        b,
        c,
        d,
        azim_deg = -45.0,
        elev_deg = 20.0,
        color = None,
        linewidth = 1.5,
        linestyle = "-",
        marker = "none",
        markersize = 4.5,
        alpha = 1.0,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_quaternary_line(
        &mut self,
        axes_id: usize,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        c: &Bound<'_, PyAny>,
        d: &Bound<'_, PyAny>,
        azim_deg: f64,
        elev_deg: f64,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        marker: &str,
        markersize: f64,
        alpha: f32,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        self.sci_add_quaternary_line(
            axes_id, a, b, c, d, azim_deg, elev_deg, color, linewidth, linestyle, marker,
            markersize, alpha, label, zorder,
        )
    }

    #[pyo3(signature = (
        axes_ids,
        segments,
        axis = "x",
        diagonal_slash_size = 0.015,
        apply_ratios = true
    ))]
    pub fn configure_broken_axes(
        &mut self,
        axes_ids: Vec<usize>,
        segments: &Bound<'_, PyAny>,
        axis: &str,
        diagonal_slash_size: f64,
        apply_ratios: bool,
    ) -> PyResult<Vec<f64>> {
        self.sci_configure_broken_axes(axes_ids, segments, axis, diagonal_slash_size, apply_ratios)
    }

    #[pyo3(signature = (
        axes_id,
        pathways,
        brackets = None,
        connector_style = "dashed",
        level_width = 0.42,
        level_linewidth = 3.2,
        connector_linewidth = 1.35,
        connector_alpha = 0.85,
        smooth_samples = 32,
        show_values = true,
        show_labels = true,
        value_decimals = 1,
        show_sign = false,
        units = Some("kcal/mol".to_string()),
        energy_label = "Relative free energy",
        energy_symbol = r"\Delta G",
        label_fontsize = 8.5,
        value_fontsize = 8.0,
        bracket_fontsize = 8.0,
        bracket_color = None,
        bracket_linewidth = 1.0,
        bracket_head_size = 5.5,
        show_zero_line = false,
        show_transition_state_dagger = true,
        show_legend = true,
        clean_axes = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_energy_diagram(
        &mut self,
        axes_id: usize,
        pathways: &Bound<'_, PyAny>,
        brackets: Option<&Bound<'_, PyAny>>,
        connector_style: &str,
        level_width: f64,
        level_linewidth: f64,
        connector_linewidth: f64,
        connector_alpha: f32,
        smooth_samples: usize,
        show_values: bool,
        show_labels: bool,
        value_decimals: usize,
        show_sign: bool,
        units: Option<String>,
        energy_label: &str,
        energy_symbol: &str,
        label_fontsize: f64,
        value_fontsize: f64,
        bracket_fontsize: f64,
        bracket_color: Option<&str>,
        bracket_linewidth: f64,
        bracket_head_size: f64,
        show_zero_line: bool,
        show_transition_state_dagger: bool,
        show_legend: bool,
        clean_axes: bool,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.sci_add_energy_diagram(
            axes_id,
            pathways,
            brackets,
            connector_style,
            level_width,
            level_linewidth,
            connector_linewidth,
            connector_alpha,
            smooth_samples,
            show_values,
            show_labels,
            value_decimals,
            show_sign,
            units,
            energy_label,
            energy_symbol,
            label_fontsize,
            value_fontsize,
            bracket_fontsize,
            bracket_color,
            bracket_linewidth,
            bracket_head_size,
            show_zero_line,
            show_transition_state_dagger,
            show_legend,
            clean_axes,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        ppm,
        intensity,
        color = None,
        linewidth = 1.1,
        invert_x = true,
        auto_pick_peaks = true,
        peak_prominence = None,
        peak_min_distance_ppm = None,
        max_peaks = 12,
        peak_label_decimals = 2,
        peak_label_fontsize = 7.5,
        peak_color = None,
        integrals = None,
        integral_reference_area = None,
        integral_color = None,
        integral_linewidth = 1.2,
        integral_y_offset_frac = 0.08,
        integral_height_frac = 0.30,
        multiplets = None,
        multiplet_color = None,
        multiplet_linewidth = 0.9,
        show_baseline = true,
        label = None,
        xlabel = None,
        ylabel = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_nmr_spectrum(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        ppm: &Bound<'_, PyAny>,
        intensity: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        invert_x: bool,
        auto_pick_peaks: bool,
        peak_prominence: Option<f64>,
        peak_min_distance_ppm: Option<f64>,
        max_peaks: usize,
        peak_label_decimals: usize,
        peak_label_fontsize: f64,
        peak_color: Option<&str>,
        integrals: Option<&Bound<'_, PyAny>>,
        integral_reference_area: Option<f64>,
        integral_color: Option<&str>,
        integral_linewidth: f64,
        integral_y_offset_frac: f64,
        integral_height_frac: f64,
        multiplets: Option<&Bound<'_, PyAny>>,
        multiplet_color: Option<&str>,
        multiplet_linewidth: f64,
        show_baseline: bool,
        label: Option<String>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_nmr_spectrum(
            py,
            axes_id,
            ppm,
            intensity,
            color,
            linewidth,
            invert_x,
            auto_pick_peaks,
            peak_prominence,
            peak_min_distance_ppm,
            max_peaks,
            peak_label_decimals,
            peak_label_fontsize,
            peak_color,
            integrals,
            integral_reference_area,
            integral_color,
            integral_linewidth,
            integral_y_offset_frac,
            integral_height_frac,
            multiplets,
            multiplet_color,
            multiplet_linewidth,
            show_baseline,
            label,
            xlabel,
            ylabel,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        wavenumber_cm1,
        response,
        mode = "transmittance",
        color = None,
        linewidth = 1.2,
        invert_x = true,
        show_functional_groups = true,
        functional_groups = None,
        band_alpha = 0.13,
        auto_pick_peaks = true,
        peak_prominence = None,
        peak_min_distance_cm1 = None,
        max_peaks = 10,
        peak_label_fontsize = 7.5,
        peak_color = None,
        label = None,
        xlabel = None,
        ylabel = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ir_spectrum(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        wavenumber_cm1: &Bound<'_, PyAny>,
        response: &Bound<'_, PyAny>,
        mode: &str,
        color: Option<&str>,
        linewidth: f64,
        invert_x: bool,
        show_functional_groups: bool,
        functional_groups: Option<&Bound<'_, PyAny>>,
        band_alpha: f32,
        auto_pick_peaks: bool,
        peak_prominence: Option<f64>,
        peak_min_distance_cm1: Option<f64>,
        max_peaks: usize,
        peak_label_fontsize: f64,
        peak_color: Option<&str>,
        label: Option<String>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ir_spectrum(
            py,
            axes_id,
            wavenumber_cm1,
            response,
            mode,
            color,
            linewidth,
            invert_x,
            show_functional_groups,
            functional_groups,
            band_alpha,
            auto_pick_peaks,
            peak_prominence,
            peak_min_distance_cm1,
            max_peaks,
            peak_label_fontsize,
            peak_color,
            label,
            xlabel,
            ylabel,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        query_mz,
        query_int,
        ref_mz,
        ref_int,
        mz_tolerance = 0.02,
        query_matched_color = None,
        query_unmatched_color = None,
        ref_matched_color = None,
        ref_unmatched_color = None,
        matched_linewidth = 1.6,
        unmatched_linewidth = 1.0,
        unmatched_alpha = 0.55,
        show_cosine_badge = true,
        show_peak_labels = true,
        max_labels_per_side = 8,
        min_label_rel_intensity = 10.0,
        peak_label_decimals = 2,
        peak_label_fontsize = 7.5,
        neutral_losses = None,
        neutral_loss_color = None,
        query_label = None,
        ref_label = None,
        unmatched_label = None,
        xlabel = None,
        ylabel = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ms_mirror(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        query_mz: &Bound<'_, PyAny>,
        query_int: &Bound<'_, PyAny>,
        ref_mz: &Bound<'_, PyAny>,
        ref_int: &Bound<'_, PyAny>,
        mz_tolerance: f64,
        query_matched_color: Option<&str>,
        query_unmatched_color: Option<&str>,
        ref_matched_color: Option<&str>,
        ref_unmatched_color: Option<&str>,
        matched_linewidth: f64,
        unmatched_linewidth: f64,
        unmatched_alpha: f32,
        show_cosine_badge: bool,
        show_peak_labels: bool,
        max_labels_per_side: usize,
        min_label_rel_intensity: f64,
        peak_label_decimals: usize,
        peak_label_fontsize: f64,
        neutral_losses: Option<&Bound<'_, PyAny>>,
        neutral_loss_color: Option<&str>,
        query_label: Option<String>,
        ref_label: Option<String>,
        unmatched_label: Option<String>,
        xlabel: Option<String>,
        ylabel: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ms_mirror(
            py,
            axes_id,
            query_mz,
            query_int,
            ref_mz,
            ref_int,
            mz_tolerance,
            query_matched_color,
            query_unmatched_color,
            ref_matched_color,
            ref_unmatched_color,
            matched_linewidth,
            unmatched_linewidth,
            unmatched_alpha,
            show_cosine_badge,
            show_peak_labels,
            max_labels_per_side,
            min_label_rel_intensity,
            peak_label_decimals,
            peak_label_fontsize,
            neutral_losses,
            neutral_loss_color,
            query_label,
            ref_label,
            unmatched_label,
            xlabel,
            ylabel,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        potential,
        current,
        convention = "iupac",
        cathodic_positive = false,
        color = None,
        linewidth = 1.8,
        alpha = 0.95,
        label = None,
        n_arrows_per_sweep = 2,
        arrow_positions = None,
        arrow_size = 7.0,
        annotate_peaks = true,
        show_e_half = true,
        show_zero_line = true,
        show_summary_badge = true,
        potential_unit = "V",
        current_unit = "mA",
        reference_electrode = None,
        label_fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_cyclic_voltammetry(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        potential: &Bound<'_, PyAny>,
        current: &Bound<'_, PyAny>,
        convention: &str,
        cathodic_positive: bool,
        color: Option<&str>,
        linewidth: f64,
        alpha: f32,
        label: Option<String>,
        n_arrows_per_sweep: usize,
        arrow_positions: Option<&Bound<'_, PyAny>>,
        arrow_size: f64,
        annotate_peaks: bool,
        show_e_half: bool,
        show_zero_line: bool,
        show_summary_badge: bool,
        potential_unit: &str,
        current_unit: &str,
        reference_electrode: Option<String>,
        label_fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_cyclic_voltammetry(
            py,
            axes_id,
            potential,
            current,
            convention,
            cathodic_positive,
            color,
            linewidth,
            alpha,
            label,
            n_arrows_per_sweep,
            arrow_positions,
            arrow_size,
            annotate_peaks,
            show_e_half,
            show_zero_line,
            show_summary_badge,
            potential_unit,
            current_unit,
            reference_electrode,
            label_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        z_real,
        z_imag,
        frequencies = None,
        negate_imag = true,
        color = None,
        linewidth = 1.6,
        markersize = 4.5,
        marker = "o",
        alpha = 0.95,
        label = None,
        annotate_frequencies = true,
        max_frequency_labels = 7,
        frequency_decade_tolerance = 0.30,
        fit_randles = false,
        randles_fit_max_z_real = None,
        fit_color = None,
        show_fit_badge = true,
        unit = r"$\Omega$",
        label_fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_nyquist(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        frequencies: Option<&Bound<'_, PyAny>>,
        negate_imag: bool,
        color: Option<&str>,
        linewidth: f64,
        markersize: f64,
        marker: &str,
        alpha: f32,
        label: Option<String>,
        annotate_frequencies: bool,
        max_frequency_labels: usize,
        frequency_decade_tolerance: f64,
        fit_randles: bool,
        randles_fit_max_z_real: Option<f64>,
        fit_color: Option<&str>,
        show_fit_badge: bool,
        unit: &str,
        label_fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_nyquist(
            py,
            axes_id,
            z_real,
            z_imag,
            frequencies,
            negate_imag,
            color,
            linewidth,
            markersize,
            marker,
            alpha,
            label,
            annotate_frequencies,
            max_frequency_labels,
            frequency_decade_tolerance,
            fit_randles,
            randles_fit_max_z_real,
            fit_color,
            show_fit_badge,
            unit,
            label_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        frequencies,
        z_real,
        z_imag,
        color = None,
        linewidth = 1.6,
        marker = "o",
        markersize = 3.5,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        show_grid = true,
        impedance_unit = r"$\Omega$",
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bode_magnitude(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        frequencies: &Bound<'_, PyAny>,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        marker: &str,
        markersize: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_grid: bool,
        impedance_unit: &str,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_bode(
            py,
            axes_id,
            frequencies,
            z_real,
            z_imag,
            false,
            color,
            linewidth,
            marker,
            markersize,
            linestyle,
            alpha,
            label,
            true,
            false,
            show_grid,
            impedance_unit,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        frequencies,
        z_real,
        z_imag,
        color = None,
        linewidth = 1.6,
        marker = "o",
        markersize = 3.5,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        negate_phase = true,
        show_45deg_line = false,
        show_grid = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_bode_phase(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        frequencies: &Bound<'_, PyAny>,
        z_real: &Bound<'_, PyAny>,
        z_imag: &Bound<'_, PyAny>,
        color: Option<&str>,
        linewidth: f64,
        marker: &str,
        markersize: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        negate_phase: bool,
        show_45deg_line: bool,
        show_grid: bool,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_bode(
            py,
            axes_id,
            frequencies,
            z_real,
            z_imag,
            true,
            color,
            linewidth,
            marker,
            markersize,
            linestyle,
            alpha,
            label,
            negate_phase,
            show_45deg_line,
            show_grid,
            r"$\Omega$",
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        temperatures_k,
        rate_constants,
        mode = "arrhenius_ln",
        color = None,
        fit_color = None,
        marker_size = 38.0,
        linewidth = 1.8,
        show_confidence_band = true,
        confidence_level = 0.95,
        band_alpha = 0.20,
        show_badge = true,
        show_top_celsius_axis = true,
        top_celsius_ticks = None,
        data_label = None,
        fit_label = None,
        badge_fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_arrhenius(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        temperatures_k: &Bound<'_, PyAny>,
        rate_constants: &Bound<'_, PyAny>,
        mode: &str,
        color: Option<&str>,
        fit_color: Option<&str>,
        marker_size: f64,
        linewidth: f64,
        show_confidence_band: bool,
        confidence_level: f64,
        band_alpha: f32,
        show_badge: bool,
        show_top_celsius_axis: bool,
        top_celsius_ticks: Option<&Bound<'_, PyAny>>,
        data_label: Option<String>,
        fit_label: Option<String>,
        badge_fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_arrhenius(
            py,
            axes_id,
            temperatures_k,
            rate_constants,
            mode,
            color,
            fit_color,
            marker_size,
            linewidth,
            show_confidence_band,
            confidence_level,
            band_alpha,
            show_badge,
            show_top_celsius_axis,
            top_celsius_ticks,
            data_label,
            fit_label,
            badge_fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x_alpha,
        x_beta,
        temperature,
        x0,
        color = None,
        linewidth = 1.8,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        show_endpoints = true,
        show_overall = true,
        overall_color = None,
        marker_size = 42.0,
        show_brackets = true,
        bracket_color = None,
        bracket_offset = 0.06,
        bracket_tick_height = 0.024,
        drop_y = None,
        alpha_phase_name = r"\alpha",
        beta_phase_name = r"\beta",
        overall_label = None,
        percent_decimals = 1,
        font_size = 8.5,
        ternary_scale = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_tie_line(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x_alpha: f64,
        x_beta: f64,
        temperature: f64,
        x0: f64,
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_endpoints: bool,
        show_overall: bool,
        overall_color: Option<&str>,
        marker_size: f64,
        show_brackets: bool,
        bracket_color: Option<&str>,
        bracket_offset: f64,
        bracket_tick_height: f64,
        drop_y: Option<f64>,
        alpha_phase_name: &str,
        beta_phase_name: &str,
        overall_label: Option<String>,
        percent_decimals: usize,
        font_size: f64,
        ternary_scale: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_tie_line(
            py,
            axes_id,
            x_alpha,
            x_beta,
            temperature,
            x0,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            show_endpoints,
            show_overall,
            overall_color,
            marker_size,
            show_brackets,
            bracket_color,
            bracket_offset,
            bracket_tick_height,
            drop_y,
            alpha_phase_name,
            beta_phase_name,
            overall_label,
            percent_decimals,
            font_size,
            ternary_scale,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        alpha_comp,
        beta_comp,
        overall_comp,
        color = None,
        linewidth = 1.8,
        linestyle = "-",
        alpha = 0.95,
        label = None,
        show_endpoints = true,
        show_overall = true,
        overall_color = None,
        marker_size = 42.0,
        show_brackets = true,
        bracket_color = None,
        bracket_offset = 0.06,
        bracket_tick_height = 0.024,
        drop_y = None,
        alpha_phase_name = r"\alpha",
        beta_phase_name = r"\beta",
        overall_label = None,
        percent_decimals = 1,
        font_size = 8.5,
        ternary_scale = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ternary_tie_line(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        alpha_comp: (f64, f64, f64),
        beta_comp: (f64, f64, f64),
        overall_comp: (f64, f64, f64),
        color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        alpha: f32,
        label: Option<String>,
        show_endpoints: bool,
        show_overall: bool,
        overall_color: Option<&str>,
        marker_size: f64,
        show_brackets: bool,
        bracket_color: Option<&str>,
        bracket_offset: f64,
        bracket_tick_height: f64,
        drop_y: Option<f64>,
        alpha_phase_name: &str,
        beta_phase_name: &str,
        overall_label: Option<String>,
        percent_decimals: usize,
        font_size: f64,
        ternary_scale: Option<f64>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ternary_tie_line(
            py,
            axes_id,
            alpha_comp,
            beta_comp,
            overall_comp,
            color,
            linewidth,
            linestyle,
            alpha,
            label,
            show_endpoints,
            show_overall,
            overall_color,
            marker_size,
            show_brackets,
            bracket_color,
            bracket_offset,
            bracket_tick_height,
            drop_y,
            alpha_phase_name,
            beta_phase_name,
            overall_label,
            percent_decimals,
            font_size,
            ternary_scale,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        atoms = None,
        bonds = None,
        preset = None,
        name = None,
        formula = None,
        placement = None,
        bond_color = None,
        bond_width = 1.6,
        bond_offset = 0.15,
        wedge_half_width = 0.11,
        dash_count = 6,
        label_trim = 0.24,
        font_size = 10.0,
        halo_color = None,
        halo_width = 2.8,
        show_terminal_carbons = true,
        show_all_carbons = false,
        cpk_coloring = true,
        color_bonds_by_atom = false,
        show_title = false,
        box_facecolor = None,
        box_edgecolor = None,
        box_edgewidth = 0.9,
        padding = 0.16,
        scale = 1.0,
        offset = (0.0, 0.0),
        auto_configure_axes = true,
        alpha = 1.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_molecule2d(
        &mut self,
        axes_id: usize,
        atoms: Option<&Bound<'_, PyAny>>,
        bonds: Option<&Bound<'_, PyAny>>,
        preset: Option<&str>,
        name: Option<String>,
        formula: Option<String>,
        placement: Option<&Bound<'_, PyAny>>,
        bond_color: Option<&str>,
        bond_width: f64,
        bond_offset: f64,
        wedge_half_width: f64,
        dash_count: usize,
        label_trim: f64,
        font_size: f64,
        halo_color: Option<&str>,
        halo_width: f64,
        show_terminal_carbons: bool,
        show_all_carbons: bool,
        cpk_coloring: bool,
        color_bonds_by_atom: bool,
        show_title: bool,
        box_facecolor: Option<&str>,
        box_edgecolor: Option<&str>,
        box_edgewidth: f64,
        padding: f64,
        scale: f64,
        offset: (f64, f64),
        auto_configure_axes: bool,
        alpha: f32,
        zorder: Option<i32>,
    ) -> PyResult<()> {
        self.sci_add_molecule2d(
            axes_id,
            atoms,
            bonds,
            preset,
            name,
            formula,
            placement,
            bond_color,
            bond_width,
            bond_offset,
            wedge_half_width,
            dash_count,
            label_trim,
            font_size,
            halo_color,
            halo_width,
            show_terminal_carbons,
            show_all_carbons,
            cpk_coloring,
            color_bonds_by_atom,
            show_title,
            box_facecolor,
            box_edgecolor,
            box_edgewidth,
            padding,
            scale,
            offset,
            auto_configure_axes,
            alpha,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        brackets,
        color = None,
        text_color = None,
        linewidth = 0.9,
        linestyle = "-",
        fontsize = 8.5,
        font_weight = "normal",
        pvalue_format = "stars",
        tip_height_frac = 0.025,
        tier_step_frac = 0.09,
        base_offset_frac = 0.06,
        text_offset_frac = 0.015,
        top_headroom_frac = 0.08,
        hide_ns = false,
        alpha = 0.05,
        auto_expand_ylim = true,
        y_base = None,
        zorder = 15
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_stat_brackets(
        &mut self,
        axes_id: usize,
        brackets: &Bound<'_, PyAny>,
        color: Option<&str>,
        text_color: Option<&str>,
        linewidth: f64,
        linestyle: &str,
        fontsize: f64,
        font_weight: &str,
        pvalue_format: &str,
        tip_height_frac: f64,
        tier_step_frac: f64,
        base_offset_frac: f64,
        text_offset_frac: f64,
        top_headroom_frac: f64,
        hide_ns: bool,
        alpha: f64,
        auto_expand_ylim: bool,
        y_base: Option<f64>,
        zorder: i32,
    ) -> PyResult<()> {
        self.sci_add_stat_brackets(
            axes_id,
            brackets,
            color,
            text_color,
            linewidth,
            linestyle,
            fontsize,
            font_weight,
            pvalue_format,
            tip_height_frac,
            tier_step_frac,
            base_offset_frac,
            text_offset_frac,
            top_headroom_frac,
            hide_ns,
            alpha,
            auto_expand_ylim,
            y_base,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        layout_or_data,
        orientation = "top",
        color = None,
        linewidth = 1.0,
        metric = "euclidean",
        method = "ward"
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_dendrogram(
        &mut self,
        axes_id: usize,
        layout_or_data: &Bound<'_, PyAny>,
        orientation: &str,
        color: Option<&str>,
        linewidth: f64,
        metric: &str,
        method: &str,
    ) -> PyResult<Vec<usize>> {
        self.sci_add_dendrogram(
            axes_id,
            layout_or_data,
            orientation,
            color,
            linewidth,
            metric,
            method,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        alpha_ci = 0.05,
        show_ci = true,
        ci_alpha = 0.18,
        show_censors = true,
        censor_size = 28.0,
        show_median = true,
        show_pvalue = true,
        linewidth = 2.0,
        fontsize = 8.5,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_kaplan_meier(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        groups: &Bound<'_, PyAny>,
        alpha_ci: f64,
        show_ci: bool,
        ci_alpha: f32,
        show_censors: bool,
        censor_size: f64,
        show_median: bool,
        show_pvalue: bool,
        linewidth: f64,
        fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_kaplan_meier(
            py,
            axes_id,
            groups,
            alpha_ci,
            show_ci,
            ci_alpha,
            show_censors,
            censor_size,
            show_median,
            show_pvalue,
            linewidth,
            fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (axes_id, group_names, eval_times, counts, colors = None))]
    pub fn add_risk_table(
        &mut self,
        axes_id: usize,
        group_names: Vec<String>,
        eval_times: &Bound<'_, PyAny>,
        counts: Vec<Vec<usize>>,
        colors: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.sci_add_risk_table(axes_id, group_names, eval_times, counts, colors)
    }

    #[pyo3(signature = (
        axes_id,
        curves,
        curve_points = 200,
        show_replicates = true,
        show_errorbars = true,
        use_sem = false,
        show_ic50_lines = true,
        show_ic50_badge = true,
        dose_unit = None,
        linewidth = 2.0,
        replicate_size = 18.0,
        mean_marker_size = 5.0,
        capsize = 3.0,
        fontsize = 8.0,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_dose_response(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        curves: &Bound<'_, PyAny>,
        curve_points: usize,
        show_replicates: bool,
        show_errorbars: bool,
        use_sem: bool,
        show_ic50_lines: bool,
        show_ic50_badge: bool,
        dose_unit: Option<String>,
        linewidth: f64,
        replicate_size: f64,
        mean_marker_size: f64,
        capsize: f64,
        fontsize: f64,
        zorder: Option<i32>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        self.sci_add_dose_response(
            py,
            axes_id,
            curves,
            curve_points,
            show_replicates,
            show_errorbars,
            use_sem,
            show_ic50_lines,
            show_ic50_badge,
            dose_unit,
            linewidth,
            replicate_size,
            mean_marker_size,
            capsize,
            fontsize,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        chroms,
        positions,
        pvalues,
        labels = None,
        chrom_order = None,
        chrom_gap = None,
        chrom_gap_frac = 0.015,
        min_p_clamp = 1e-300,
        max_neg_log10_p = None,
        genome_wide_p = 5e-8,
        suggestive_p = Some(1e-5),
        show_thresholds = true,
        colors = None,
        highlight_significant = true,
        highlight_color = None,
        marker_size = 12.0,
        sig_marker_size = 20.0,
        alpha = 0.85,
        top_n_labels = 10,
        label_p_thresh = None,
        clump_window_frac = 0.04,
        label_fontsize = 7.5,
        tick_rotation_x = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_manhattan(
        &mut self,
        axes_id: usize,
        chroms: Vec<String>,
        positions: &Bound<'_, PyAny>,
        pvalues: &Bound<'_, PyAny>,
        labels: Option<Vec<String>>,
        chrom_order: Option<Vec<String>>,
        chrom_gap: Option<f64>,
        chrom_gap_frac: f64,
        min_p_clamp: f64,
        max_neg_log10_p: Option<f64>,
        genome_wide_p: f64,
        suggestive_p: Option<f64>,
        show_thresholds: bool,
        colors: Option<Vec<String>>,
        highlight_significant: bool,
        highlight_color: Option<&str>,
        marker_size: f64,
        sig_marker_size: f64,
        alpha: f32,
        top_n_labels: usize,
        label_p_thresh: Option<f64>,
        clump_window_frac: f64,
        label_fontsize: f64,
        tick_rotation_x: f64,
    ) -> PyResult<()> {
        self.sci_add_manhattan(
            axes_id,
            chroms,
            positions,
            pvalues,
            labels,
            chrom_order,
            chrom_gap,
            chrom_gap_frac,
            min_p_clamp,
            max_neg_log10_p,
            genome_wide_p,
            suggestive_p,
            show_thresholds,
            colors,
            highlight_significant,
            highlight_color,
            marker_size,
            sig_marker_size,
            alpha,
            top_n_labels,
            label_p_thresh,
            clump_window_frac,
            label_fontsize,
            tick_rotation_x,
        )
    }

    #[pyo3(signature = (
        axes_id,
        chroms_top,
        pos_top,
        p_top,
        chroms_bottom,
        pos_bottom,
        p_bottom,
        labels_top = None,
        labels_bottom = None,
        chrom_order = None,
        chrom_gap = None,
        chrom_gap_frac = 0.015,
        min_p_clamp = 1e-300,
        max_neg_log10_p = None,
        genome_wide_p = 5e-8,
        suggestive_p = Some(1e-5),
        show_thresholds = true,
        top_colors = None,
        bottom_colors = None,
        highlight_significant = true,
        top_highlight_color = None,
        bottom_highlight_color = None,
        top_label = None,
        bottom_label = None,
        marker_size = 12.0,
        sig_marker_size = 20.0,
        alpha = 0.85,
        top_n_labels = 10,
        label_p_thresh = None,
        clump_window_frac = 0.04,
        label_fontsize = 7.5,
        tick_rotation_x = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_miami(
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
        self.sci_add_miami(
            axes_id,
            chroms_top,
            pos_top,
            p_top,
            chroms_bottom,
            pos_bottom,
            p_bottom,
            labels_top,
            labels_bottom,
            chrom_order,
            chrom_gap,
            chrom_gap_frac,
            min_p_clamp,
            max_neg_log10_p,
            genome_wide_p,
            suggestive_p,
            show_thresholds,
            top_colors,
            bottom_colors,
            highlight_significant,
            top_highlight_color,
            bottom_highlight_color,
            top_label,
            bottom_label,
            marker_size,
            sig_marker_size,
            alpha,
            top_n_labels,
            label_p_thresh,
            clump_window_frac,
            label_fontsize,
            tick_rotation_x,
        )
    }

    #[pyo3(signature = (
        axes_id,
        groups,
        genes,
        pct_expressed,
        mean_expr,
        colormap = "Reds",
        color_norm = None,
        vmin = None,
        vmax = None,
        min_dot_size = 8.0,
        max_dot_size = 220.0,
        min_pct_threshold = 0.0,
        edgecolor = None,
        edgewidth = 0.55,
        alpha = 0.95,
        show_grid = true,
        gene_label_rotation = 45.0,
        label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_scrna_dotplot(
        &mut self,
        axes_id: usize,
        groups: Vec<String>,
        genes: Vec<String>,
        pct_expressed: &Bound<'_, PyAny>,
        mean_expr: &Bound<'_, PyAny>,
        colormap: &str,
        color_norm: Option<&Bound<'_, PyAny>>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        min_dot_size: f64,
        max_dot_size: f64,
        min_pct_threshold: f64,
        edgecolor: Option<&str>,
        edgewidth: f64,
        alpha: f32,
        show_grid: bool,
        gene_label_rotation: f64,
        label: Option<String>,
    ) -> PyResult<()> {
        self.sci_add_scrna_dotplot(
            axes_id,
            groups,
            genes,
            pct_expressed,
            mean_expr,
            colormap,
            color_norm,
            vmin,
            vmax,
            min_dot_size,
            max_dot_size,
            min_pct_threshold,
            edgecolor,
            edgewidth,
            alpha,
            show_grid,
            gene_label_rotation,
            label,
        )
    }

    #[pyo3(signature = (
        bars_axes_id,
        matrix_axes_id,
        set_names,
        masks = None,
        sets = None,
        set_sizes_axes_id = None,
        sort_by = "frequency",
        min_count = 1,
        min_degree = 1,
        max_intersections = None,
        bar_color = None,
        set_size_color = None,
        active_dot_color = None,
        inactive_dot_color = None,
        stripe_color = None,
        stripe_alpha = 0.08,
        dot_size = 52.0,
        connector_linewidth = 2.0,
        bar_width = 0.62,
        show_counts = true,
        count_fontsize = 7.5,
        invert_set_size_x = true,
        show_set_labels_on_matrix = true,
        show_set_labels_on_bars = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_upset_panels(
        &mut self,
        py: Python<'_>,
        bars_axes_id: usize,
        matrix_axes_id: usize,
        set_names: Vec<String>,
        masks: Option<&Bound<'_, PyAny>>,
        sets: Option<&Bound<'_, PyAny>>,
        set_sizes_axes_id: Option<usize>,
        sort_by: &str,
        min_count: usize,
        min_degree: usize,
        max_intersections: Option<usize>,
        bar_color: Option<&str>,
        set_size_color: Option<&str>,
        active_dot_color: Option<&str>,
        inactive_dot_color: Option<&str>,
        stripe_color: Option<&str>,
        stripe_alpha: f32,
        dot_size: f64,
        connector_linewidth: f64,
        bar_width: f64,
        show_counts: bool,
        count_fontsize: f64,
        invert_set_size_x: bool,
        show_set_labels_on_matrix: bool,
        show_set_labels_on_bars: bool,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_upset_panels(
            py,
            bars_axes_id,
            matrix_axes_id,
            set_names,
            masks,
            sets,
            set_sizes_axes_id,
            sort_by,
            min_count,
            min_degree,
            max_intersections,
            bar_color,
            set_size_color,
            active_dot_color,
            inactive_dot_color,
            stripe_color,
            stripe_alpha,
            dot_size,
            connector_linewidth,
            bar_width,
            show_counts,
            count_fontsize,
            invert_set_size_x,
            show_set_labels_on_matrix,
            show_set_labels_on_bars,
        )
    }

    #[pyo3(signature = (
        axes_id,
        gene_name,
        exons,
        strand = "+",
        coverage_positions = None,
        coverage_depth = None,
        junctions = None,
        exon_color = None,
        utr_color = None,
        intron_color = None,
        coverage_color = None,
        coverage_alpha = 0.40,
        junction_color = None,
        junction_alpha = 0.88,
        min_junction_reads = 1,
        min_arc_linewidth = 0.9,
        max_arc_linewidth = 3.4,
        arc_samples = 40,
        chevron_spacing_frac = 0.065,
        show_junction_labels = true,
        show_gene_name = true,
        label_fontsize = 7.5
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_gene_track(
        &mut self,
        axes_id: usize,
        gene_name: &str,
        exons: &Bound<'_, PyAny>,
        strand: &str,
        coverage_positions: Option<&Bound<'_, PyAny>>,
        coverage_depth: Option<&Bound<'_, PyAny>>,
        junctions: Option<&Bound<'_, PyAny>>,
        exon_color: Option<&str>,
        utr_color: Option<&str>,
        intron_color: Option<&str>,
        coverage_color: Option<&str>,
        coverage_alpha: f32,
        junction_color: Option<&str>,
        junction_alpha: f32,
        min_junction_reads: usize,
        min_arc_linewidth: f64,
        max_arc_linewidth: f64,
        arc_samples: usize,
        chevron_spacing_frac: f64,
        show_junction_labels: bool,
        show_gene_name: bool,
        label_fontsize: f64,
    ) -> PyResult<()> {
        self.sci_add_gene_track(
            axes_id,
            gene_name,
            exons,
            strand,
            coverage_positions,
            coverage_depth,
            junctions,
            exon_color,
            utr_color,
            intron_color,
            coverage_color,
            coverage_alpha,
            junction_color,
            junction_alpha,
            min_junction_reads,
            min_arc_linewidth,
            max_arc_linewidth,
            arc_samples,
            chevron_spacing_frac,
            show_junction_labels,
            show_gene_name,
            label_fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        pwm,
        alphabet = None,
        column_width = 0.86,
        start_position = 1,
        position_labels = None,
        sample_size = None,
        min_letter_height = 0.015,
        custom_colors = None,
        alpha = 0.96,
        show_grid = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_seqlogo(
        &mut self,
        axes_id: usize,
        pwm: &Bound<'_, PyAny>,
        alphabet: Option<&Bound<'_, PyAny>>,
        column_width: f64,
        start_position: i64,
        position_labels: Option<Vec<String>>,
        sample_size: Option<usize>,
        min_letter_height: f64,
        custom_colors: Option<HashMap<String, String>>,
        alpha: f32,
        show_grid: bool,
    ) -> PyResult<()> {
        self.sci_add_seqlogo(
            axes_id,
            pwm,
            alphabet,
            column_width,
            start_position,
            position_labels,
            sample_size,
            min_letter_height,
            custom_colors,
            alpha,
            show_grid,
        )
    }

    #[pyo3(signature = (
        axes_id,
        newick,
        layout = "rectangular",
        ladderize = true,
        use_branch_lengths = true,
        branch_color = None,
        branch_width = 1.25,
        show_tip_labels = true,
        tip_fontsize = 8.5,
        tip_color = None,
        show_support = true,
        min_support = 0.0,
        support_fontsize = 6.8,
        support_color = None,
        clade_highlights = None,
        highlight_alpha = 0.18,
        align_tip_labels = false,
        show_scale_bar = true,
        circular_start_deg = 90.0,
        circular_span_deg = 345.0,
        circular_inner_radius = 0.06,
        zorder = 4
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_phylo_tree(
        &mut self,
        axes_id: usize,
        newick: &str,
        layout: &str,
        ladderize: bool,
        use_branch_lengths: bool,
        branch_color: Option<&str>,
        branch_width: f64,
        show_tip_labels: bool,
        tip_fontsize: f64,
        tip_color: Option<&str>,
        show_support: bool,
        min_support: f64,
        support_fontsize: f64,
        support_color: Option<&str>,
        clade_highlights: Option<&Bound<'_, PyAny>>,
        highlight_alpha: f32,
        align_tip_labels: bool,
        show_scale_bar: bool,
        circular_start_deg: f64,
        circular_span_deg: f64,
        circular_inner_radius: f64,
        zorder: i32,
    ) -> PyResult<Vec<(String, f64, f64)>> {
        self.sci_add_phylo_tree(
            axes_id,
            newick,
            layout,
            ladderize,
            use_branch_lengths,
            branch_color,
            branch_width,
            show_tip_labels,
            tip_fontsize,
            tip_color,
            show_support,
            min_support,
            support_fontsize,
            support_color,
            clade_highlights,
            highlight_alpha,
            align_tip_labels,
            show_scale_bar,
            circular_start_deg,
            circular_span_deg,
            circular_inner_radius,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        patient_ids,
        change_pct,
        responses = None,
        sort_descending = true,
        bar_width = 0.78,
        alpha = 0.92,
        edgecolor = None,
        edgewidth = 0.45,
        pd_threshold = 20.0,
        pr_threshold = -30.0,
        show_thresholds = true,
        show_zero_line = true,
        show_threshold_labels = true,
        show_patient_labels = None,
        show_legend = true,
        clamp_pct = None,
        cr_color = None,
        pr_color = None,
        sd_color = None,
        pd_color = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_waterfall(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        patient_ids: Vec<String>,
        change_pct: &Bound<'_, PyAny>,
        responses: Option<Vec<Option<String>>>,
        sort_descending: bool,
        bar_width: f64,
        alpha: f32,
        edgecolor: Option<&str>,
        edgewidth: f64,
        pd_threshold: f64,
        pr_threshold: f64,
        show_thresholds: bool,
        show_zero_line: bool,
        show_threshold_labels: bool,
        show_patient_labels: Option<bool>,
        show_legend: bool,
        clamp_pct: Option<(f64, f64)>,
        cr_color: Option<&str>,
        pr_color: Option<&str>,
        sd_color: Option<&str>,
        pd_color: Option<&str>,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_waterfall(
            py,
            axes_id,
            patient_ids,
            change_pct,
            responses,
            sort_descending,
            bar_width,
            alpha,
            edgecolor,
            edgewidth,
            pd_threshold,
            pr_threshold,
            show_thresholds,
            show_zero_line,
            show_threshold_labels,
            show_patient_labels,
            show_legend,
            clamp_pct,
            cr_color,
            pr_color,
            sd_color,
            pd_color,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        patients,
        sort_by_duration = true,
        bar_height = 0.68,
        alpha = 0.86,
        edgewidth = 0.45,
        marker_size = 46.0,
        arrow_length_frac = 0.055,
        arrow_head_length = 6.8,
        arrow_head_width = 5.2,
        cohort_colors = None,
        show_patient_labels = true,
        show_legend = true,
        time_unit = "months",
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_swimmer(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        patients: &Bound<'_, PyAny>,
        sort_by_duration: bool,
        bar_height: f64,
        alpha: f32,
        edgewidth: f64,
        marker_size: f64,
        arrow_length_frac: f64,
        arrow_head_length: f64,
        arrow_head_width: f64,
        cohort_colors: Option<Vec<String>>,
        show_patient_labels: bool,
        show_legend: bool,
        time_unit: &str,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_swimmer(
            py,
            axes_id,
            patients,
            sort_by_duration,
            bar_height,
            alpha,
            edgewidth,
            marker_size,
            arrow_length_frac,
            arrow_head_length,
            arrow_head_width,
            cohort_colors,
            show_patient_labels,
            show_legend,
            time_unit,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        gene_names,
        sample_names,
        alterations,
        sort_genes_by_freq = true,
        sort_samples_memo = true,
        col_gap = 0.14,
        row_gap = 0.18,
        mutation_height_frac = 0.42,
        background_color = None,
        show_frequency_labels = true,
        frequency_fontsize = 8.2,
        show_sample_labels = false,
        show_legend = true,
        custom_colors = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_oncoprint(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        gene_names: Vec<String>,
        sample_names: Vec<String>,
        alterations: &Bound<'_, PyAny>,
        sort_genes_by_freq: bool,
        sort_samples_memo: bool,
        col_gap: f64,
        row_gap: f64,
        mutation_height_frac: f64,
        background_color: Option<&str>,
        show_frequency_labels: bool,
        frequency_fontsize: f64,
        show_sample_labels: bool,
        show_legend: bool,
        custom_colors: Option<HashMap<String, String>>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_oncoprint(
            py,
            axes_id,
            gene_names,
            sample_names,
            alterations,
            sort_genes_by_freq,
            sort_samples_memo,
            col_gap,
            row_gap,
            mutation_height_frac,
            background_color,
            show_frequency_labels,
            frequency_fontsize,
            show_sample_labels,
            show_legend,
            custom_colors,
        )
    }

    #[pyo3(signature = (
        axes_id,
        phi,
        psi,
        labels = None,
        favored_region_color = None,
        favored_region_alpha = 0.36,
        allowed_region_color = None,
        allowed_region_alpha = 0.20,
        favored_point_color = None,
        allowed_point_color = None,
        outlier_point_color = None,
        marker_size = 18.0,
        outlier_marker_size = 32.0,
        point_alpha = 0.82,
        show_crosshairs = true,
        show_region_labels = true,
        label_outliers = true,
        show_legend = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_ramachandran(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        phi: &Bound<'_, PyAny>,
        psi: &Bound<'_, PyAny>,
        labels: Option<Vec<Option<String>>>,
        favored_region_color: Option<&str>,
        favored_region_alpha: f32,
        allowed_region_color: Option<&str>,
        allowed_region_alpha: f32,
        favored_point_color: Option<&str>,
        allowed_point_color: Option<&str>,
        outlier_point_color: Option<&str>,
        marker_size: f64,
        outlier_marker_size: f64,
        point_alpha: f32,
        show_crosshairs: bool,
        show_region_labels: bool,
        label_outliers: bool,
        show_legend: bool,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_ramachandran(
            py,
            axes_id,
            phi,
            psi,
            labels,
            favored_region_color,
            favored_region_alpha,
            allowed_region_color,
            allowed_region_alpha,
            favored_point_color,
            allowed_point_color,
            outlier_point_color,
            marker_size,
            outlier_marker_size,
            point_alpha,
            show_crosshairs,
            show_region_labels,
            label_outliers,
            show_legend,
            zorder,
        )
    }

    #[pyo3(signature = (
        axes_id,
        chromosomes,
        tracks = None,
        ribbons = None,
        ideogram_r_inner = 0.90,
        ideogram_r_outer = 1.00,
        gap_deg = 2.5,
        start_angle_deg = 90.0,
        ribbon_radius = None,
        bezier_tension = 0.18,
        ribbon_alpha = 0.45,
        bezier_steps = 28,
        tick_step = None,
        show_ticks = true,
        show_labels = true,
        label_fontsize = 8.5,
        tick_fontsize = 6.2
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_circos_ideogram(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        chromosomes: &Bound<'_, PyAny>,
        tracks: Option<&Bound<'_, PyAny>>,
        ribbons: Option<&Bound<'_, PyAny>>,
        ideogram_r_inner: f64,
        ideogram_r_outer: f64,
        gap_deg: f64,
        start_angle_deg: f64,
        ribbon_radius: Option<f64>,
        bezier_tension: f64,
        ribbon_alpha: f32,
        bezier_steps: usize,
        tick_step: Option<f64>,
        show_ticks: bool,
        show_labels: bool,
        label_fontsize: f64,
        tick_fontsize: f64,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_circos_ideogram(
            py,
            axes_id,
            chromosomes,
            tracks,
            ribbons,
            ideogram_r_inner,
            ideogram_r_outer,
            gap_deg,
            start_angle_deg,
            ribbon_radius,
            bezier_tension,
            ribbon_alpha,
            bezier_steps,
            tick_step,
            show_ticks,
            show_labels,
            label_fontsize,
            tick_fontsize,
        )
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        gate_polygon,
        gate_name = None,
        plot_mode = "scatter",
        x_logicle = None,
        y_logicle = None,
        transform_gate_vertices = false,
        gate_edgecolor = None,
        gate_facecolor = None,
        gate_fill_alpha = 0.14,
        gate_linewidth = 1.7,
        gate_linestyle = "-",
        gated_color = None,
        ungated_color = None,
        marker_size = 8.0,
        point_alpha = 0.62,
        hexbin_gridsize = 40,
        hexbin_colormap = "viridis",
        show_counts = false,
        label_fontsize = 8.8,
        show_legend = true,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_cytometry_gate(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        gate_polygon: &Bound<'_, PyAny>,
        gate_name: Option<String>,
        plot_mode: &str,
        x_logicle: Option<&Bound<'_, PyAny>>,
        y_logicle: Option<&Bound<'_, PyAny>>,
        transform_gate_vertices: bool,
        gate_edgecolor: Option<&str>,
        gate_facecolor: Option<&str>,
        gate_fill_alpha: f32,
        gate_linewidth: f64,
        gate_linestyle: &str,
        gated_color: Option<&str>,
        ungated_color: Option<&str>,
        marker_size: f64,
        point_alpha: f32,
        hexbin_gridsize: usize,
        hexbin_colormap: &str,
        show_counts: bool,
        label_fontsize: f64,
        show_legend: bool,
        zorder: Option<i32>,
    ) -> PyResult<Py<PyAny>> {
        self.sci_add_cytometry_gate(
            py,
            axes_id,
            x,
            y,
            gate_polygon,
            gate_name,
            plot_mode,
            x_logicle,
            y_logicle,
            transform_gate_vertices,
            gate_edgecolor,
            gate_facecolor,
            gate_fill_alpha,
            gate_linewidth,
            gate_linestyle,
            gated_color,
            ungated_color,
            marker_size,
            point_alpha,
            hexbin_gridsize,
            hexbin_colormap,
            show_counts,
            label_fontsize,
            show_legend,
            zorder,
        )
    }

    #[pyo3(signature = (name, columns = 1.0, aspect = None))]
    pub fn apply_journal_preset(
        &mut self,
        name: &str,
        columns: f64,
        aspect: Option<f64>,
    ) -> PyResult<(f64, f64, f64)> {
        self.sci_apply_journal_preset(name, columns, aspect)
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        labels,
        obstacles = None,
        pad_pt = 2.5,
        point_pad_pt = 4.0,
        max_iter = 150,
        repel_force = 1.0,
        pull_force = 0.08,
        min_arrow_len_pt = 6.0,
        draw_arrows = true,
        arrow_color = None,
        arrow_width = 0.7,
        text_color = None,
        font_size = None,
        bold = false,
        clamp_to_box = true
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_adjusted_labels(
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
        self.sci_add_adjusted_labels(
            py,
            axes_id,
            x,
            y,
            labels,
            obstacles,
            pad_pt,
            point_pad_pt,
            max_iter,
            repel_force,
            pull_force,
            min_arrow_len_pt,
            draw_arrows,
            arrow_color,
            arrow_width,
            text_color,
            font_size,
            bold,
            clamp_to_box,
        )
    }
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
    let offsets = core_compute_beeswarm_offsets(&vals, max_width, point_radius);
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
    let offsets = core_compute_beeswarm_offsets_elliptical(&vals, half_width, rx, ry, seed);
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

fn parse_sankey_align(s: &str) -> PyResult<SankeyAlign> {
    match s.trim().to_ascii_lowercase().as_str() {
        "center" | "middle" => Ok(SankeyAlign::Center),
        "top" => Ok(SankeyAlign::Top),
        "bottom" => Ok(SankeyAlign::Bottom),
        other => Err(PyValueError::new_err(format!(
            "unknown sankey align `{other}`; expected 'center', 'top', or 'bottom'"
        ))),
    }
}

fn parse_integrator_kind(s: &str) -> PyResult<IntegratorKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "rk2" | "midpoint" => Ok(IntegratorKind::Rk2),
        "rk4" => Ok(IntegratorKind::Rk4),
        other => Err(PyValueError::new_err(format!(
            "unknown curved_quiver integrator `{other}`; expected 'rk2' or 'rk4'"
        ))),
    }
}

/// Compute squarified treemap rectangles `(index, x, y, width, height)` via `plotato-core`.
pub fn py_squarify_treemap(
    values: &Bound<'_, PyAny>,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
) -> PyResult<Vec<(usize, f64, f64, f64, f64)>> {
    let vals = extract_1d_f64(values)?;
    let rects = core_squarify_treemap(&vals, x, y, w, h);
    Ok(rects
        .into_iter()
        .map(|r| (r.index, r.x, r.y, r.width, r.height))
        .collect())
}

/// Compute layered Sankey layout (node boxes and cubic-Bezier ribbon polygons) via `plotato-core`.
#[allow(clippy::too_many_arguments)]
pub fn py_compute_sankey_layout(
    py: Python<'_>,
    sources: Vec<String>,
    targets: Vec<String>,
    values: &Bound<'_, PyAny>,
    node_width: f64,
    node_pad: f64,
    margin: f64,
    align: &str,
    flow_curvature: f64,
    smooth_steps: usize,
    explicit_nodes: Option<Vec<String>>,
    explicit_layers: Option<HashMap<String, usize>>,
) -> PyResult<Py<PyAny>> {
    let vals = extract_1d_f64(values)?;
    if sources.len() != targets.len() || sources.len() != vals.len() {
        return Err(PyValueError::new_err(format!(
            "compute_sankey_layout length mismatch: sources={}, targets={}, values={}",
            sources.len(),
            targets.len(),
            vals.len()
        )));
    }
    let flows: Vec<SankeyFlow> = sources
        .into_iter()
        .zip(targets)
        .zip(vals)
        .map(|((s, t), v)| SankeyFlow::new(s, t, v))
        .collect();
    let cfg = SankeyConfig {
        node_width,
        node_pad,
        margin,
        align: parse_sankey_align(align)?,
        flow_curvature,
        smooth_steps,
        ..SankeyConfig::default()
    };
    let explicit_node_refs: Option<Vec<&str>> = explicit_nodes
        .as_ref()
        .map(|v| v.iter().map(String::as_str).collect());
    let layout = core_compute_sankey_layout(
        &flows,
        &cfg,
        explicit_node_refs.as_deref(),
        explicit_layers.as_ref(),
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    let py_nodes = PyList::empty(py);
    for n in layout.nodes {
        py_nodes.append((n.id, n.layer, n.x, n.y, n.width, n.height, n.value))?;
    }
    let py_ribbons = PyList::empty(py);
    for r in layout.ribbons {
        py_ribbons.append((
            r.flow_index,
            r.source,
            r.target,
            r.value,
            r.polygon,
            (r.label_pos[0], r.label_pos[1]),
        ))?;
    }
    out.set_item("nodes", py_nodes)?;
    out.set_item("ribbons", py_ribbons)?;
    out.set_item("scale", layout.scale)?;
    out.set_item("num_layers", layout.num_layers)?;
    Ok(out.into_any().unbind())
}

/// Integrate curved quiver streamlines and arrowheads via `plotato-core`.
#[allow(clippy::too_many_arguments)]
pub fn py_compute_curved_quiver(
    py: Python<'_>,
    xg: &Bound<'_, PyAny>,
    yg: &Bound<'_, PyAny>,
    u: &Bound<'_, PyAny>,
    v: &Bound<'_, PyAny>,
    density: f64,
    grains: Option<(usize, usize)>,
    start_points: Option<&Bound<'_, PyAny>>,
    scale: f64,
    uniform_length: bool,
    n_steps: usize,
    integrator: &str,
    arrow_size: f64,
) -> PyResult<Py<PyAny>> {
    let x_vec = extract_1d_f64(xg)?;
    let y_vec = extract_1d_f64(yg)?;
    let (u_vec, u_rows, u_cols) = extract_2d_f64(u)?;
    let (v_vec, v_rows, v_cols) = extract_2d_f64(v)?;
    if (u_rows, u_cols) != (v_rows, v_cols) || u_rows != y_vec.len() || u_cols != x_vec.len() {
        return Err(PyValueError::new_err(format!(
            "compute_curved_quiver shape mismatch: xg={}, yg={}, u=({u_rows},{u_cols}), v=({v_rows},{v_cols})",
            x_vec.len(),
            y_vec.len()
        )));
    }
    let seeds = match start_points {
        Some(obj) => Some(extract_points_2d(obj)?),
        None => None,
    };
    let cfg = CurvedQuiverConfig {
        density,
        grains,
        start_points: seeds,
        scale,
        uniform_length,
        n_steps,
        integrator: parse_integrator_kind(integrator)?,
        arrow_size,
        ..CurvedQuiverConfig::default()
    };
    let result = core_compute_curved_quiver(&x_vec, &y_vec, &u_vec, &v_vec, &cfg)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    let py_trajs = PyList::empty(py);
    for traj in result.trajectories {
        let x_arr = PyArray1::from_vec(py, traj.x).into_any().unbind();
        let y_arr = PyArray1::from_vec(py, traj.y).into_any().unbind();
        let head = vec![traj.arrowhead[0], traj.arrowhead[1], traj.arrowhead[2]];
        py_trajs.append((
            x_arr,
            y_arr,
            (traj.end_tangent[0], traj.end_tangent[1]),
            traj.seed_speed,
            head,
        ))?;
    }
    out.set_item("trajectories", py_trajs)?;
    out.set_item("cell_len", result.cell_len)?;
    out.set_item("xmin", result.xmin)?;
    out.set_item("xmax", result.xmax)?;
    out.set_item("ymin", result.ymin)?;
    out.set_item("ymax", result.ymax)?;
    Ok(out.into_any().unbind())
}

fn extract_compose_node(obj: &Bound<'_, PyAny>) -> PyResult<ComposeNode> {
    if obj.is_none() {
        return Ok(ComposeNode::Empty);
    }
    if let Ok(handle) = obj.extract::<PyRef<'_, FigureHandle>>() {
        return Ok(ComposeNode::Figure(Box::new(handle.spec.clone())));
    }
    let seq = obj.cast::<PySequence>().map_err(|_| {
        PyValueError::new_err(
            "compose tree nodes must be FigureHandle, None, or (kind, children, ratios)",
        )
    })?;
    let len = seq.len()?;
    if len != 3 {
        return Err(PyValueError::new_err(format!(
            "compose group tuple must have 3 elements (kind, children, ratios), got {len}"
        )));
    }
    let kind: String = seq.get_item(0)?.extract()?;
    let children_any = seq.get_item(1)?;
    let children_seq = children_any
        .cast::<PySequence>()
        .map_err(|_| PyValueError::new_err("compose group children must be a sequence"))?;
    let n_children = children_seq.len()?;
    let mut children = Vec::with_capacity(n_children);
    for i in 0..n_children {
        children.push(extract_compose_node(&children_seq.get_item(i)?)?);
    }
    let ratios_any = seq.get_item(2)?;
    let ratios: Option<Vec<f64>> = if ratios_any.is_none() {
        None
    } else {
        Some(ratios_any.extract::<Vec<f64>>()?)
    };
    match kind.trim().to_ascii_lowercase().as_str() {
        "h" | "hstack" | "row" | "horizontal" => Ok(ComposeNode::HStack { children, ratios }),
        "v" | "vstack" | "col" | "vertical" => Ok(ComposeNode::VStack { children, ratios }),
        other => Err(PyValueError::new_err(format!(
            "unknown compose group kind {other:?}; expected 'h' or 'v'"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_compose_options(
    abc: Option<String>,
    abc_loc: Option<String>,
    suptitle: Option<String>,
    collect_legends: Option<String>,
    wspace_pt: Option<f64>,
    hspace_pt: Option<f64>,
    size_in: Option<(f64, f64)>,
    theme: Option<String>,
    align_labels: Option<bool>,
    align_row_titles: Option<bool>,
    share_x: Option<&Bound<'_, PyAny>>,
    share_y: Option<&Bound<'_, PyAny>>,
) -> PyResult<ComposeOptions> {
    let abc_cfg = match abc {
        Some(style) if !style.is_empty() => {
            let loc = match abc_loc {
                Some(ref l) if !l.trim().is_empty() => parse_abc_location(l)?,
                _ => AbcLocation::UpperLeftOuter,
            };
            Some(AbcConfig { style, loc })
        }
        _ => None,
    };
    let collect_side = match collect_legends {
        Some(ref s) if !s.trim().is_empty() => Some(parse_side(s)?),
        _ => None,
    };
    let parsed_theme = match theme {
        Some(ref name) if !name.trim().is_empty() => Some(
            Theme::by_name(name)
                .ok_or_else(|| PyValueError::new_err(format!("unknown theme {name:?}")))?,
        ),
        _ => None,
    };
    let sx = match share_x {
        Some(obj) if !obj.is_none() => Some(parse_share_mode(obj)?),
        _ => None,
    };
    let sy = match share_y {
        Some(obj) if !obj.is_none() => Some(parse_share_mode(obj)?),
        _ => None,
    };
    Ok(ComposeOptions {
        abc: abc_cfg,
        suptitle,
        collect_legends: collect_side,
        wspace_pt,
        hspace_pt,
        size_in,
        theme: parsed_theme,
        align_labels,
        align_row_titles,
        share_x: sx,
        share_y: sy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::{PyDict, PyList, PyString};

    #[test]
    fn wave4b_inplace_mutators_and_specs() {
        Python::initialize();
        Python::attach(|py| {
            let mut h = FigureHandle::from_spec(FigureSpec::subplots(2, 2));

            // Add 1D Line and Scatter on axes 0
            let xs = PyList::new(py, [0.0f64, 1.0, 2.0, 3.0]).unwrap();
            let ys = PyList::new(py, [1.0f64, 2.0, 3.0, 4.0]).unwrap();
            h.add_line(
                0,
                xs.as_any(),
                ys.as_any(),
                Some("L1".to_string()),
                Some("#112233"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1.0,
                None,
                None,
                None,
                None,
                None,
                None,
                false,
            )
            .unwrap();
            h.add_scatter(
                0,
                xs.as_any(),
                ys.as_any(),
                None,
                Some("#445566"),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                1.0,
                Some("_hidden".to_string()),
                None,
                None,
                None,
            )
            .unwrap();

            // 1. axes_1d_series_colors_labels
            let extracted = h.axes_1d_series_colors_labels(0).unwrap();
            assert_eq!(extracted.len(), 2);
            assert_eq!(
                extracted[0],
                ("#112233".to_string(), Some("L1".to_string()))
            );
            assert_eq!(extracted[1], ("#445566".to_string(), None));

            // 2. set_series_color
            assert!(h.set_series_color(0, vec![0], 1.0, 0.0, 0.0, 1.0).unwrap());
            let extracted2 = h.axes_1d_series_colors_labels(0).unwrap();
            assert_eq!(extracted2[0].0, "#ff0000");

            // 3. set_scatter_facecolors splitting into 2 groups
            let split = h
                .set_scatter_facecolors(
                    0,
                    1,
                    vec![
                        (1.0, 0.0, 0.0, 1.0),
                        (0.0, 0.0, 1.0, 1.0),
                        (1.0, 0.0, 0.0, 1.0),
                        (0.0, 0.0, 1.0, 1.0),
                    ],
                )
                .unwrap()
                .unwrap();
            assert_eq!(split.0, vec![1, 2]);
            let masks = split.1.unwrap();
            assert_eq!(masks, vec![vec![0, 2], vec![1, 3]]);
            assert_eq!(h.spec.axes[0].series.len(), 3);

            // 4. set_scatter_sizes with split_masks
            let sizes_obj = PyList::new(py, [10.0f64, 20.0, 30.0, 40.0]).unwrap();
            assert!(
                h.set_scatter_sizes(0, vec![1, 2], sizes_obj.as_any(), Some(masks.clone()))
                    .unwrap()
            );
            if let SeriesSpec::Scatter { sizes, .. } = &h.spec.axes[0].series[1] {
                assert_eq!(sizes, &vec![10.0, 30.0]);
            } else {
                panic!("expected Scatter at index 1");
            }
            if let SeriesSpec::Scatter { sizes, .. } = &h.spec.axes[0].series[2] {
                assert_eq!(sizes, &vec![20.0, 40.0]);
            } else {
                panic!("expected Scatter at index 2");
            }

            // 5. set_scatter_offsets with split_masks
            let offsets_obj = PyList::new(
                py,
                [
                    vec![10.0f64, 100.0],
                    vec![20.0, 200.0],
                    vec![30.0, 300.0],
                    vec![40.0, 400.0],
                ],
            )
            .unwrap();
            assert!(
                h.set_scatter_offsets(0, vec![1, 2], offsets_obj.as_any(), Some(masks))
                    .unwrap()
            );
            if let SeriesSpec::Scatter { x, y, .. } = &h.spec.axes[0].series[1] {
                assert_eq!(x, &vec![10.0, 30.0]);
                assert_eq!(y, &vec![100.0, 300.0]);
            } else {
                panic!("expected Scatter at index 1");
            }

            // 6. set_inset_bounds
            let ins_id = h
                .create_inset(0, [0.1, 0.1, 0.3, 0.3], false, None, None, None, false)
                .unwrap();
            assert!(h.set_inset_bounds(0, ins_id, [0.2, 0.3, 0.4, 0.5]).unwrap());
            assert_eq!(h.spec.axes[0].insets[0].bounds_frac, [0.2, 0.3, 0.4, 0.5]);

            // 7. inherit_geo_projection
            h.spec.axes[1].projection = AxesProjection::Geo {
                projection: GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: None,
                land_color: None,
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim: None,
                latlim: None,
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: true,
                show_lon_labels: Some(true),
                show_lat_labels: Some(true),
                dms: false,
                show_lakes: false,
                round_boundary: true,
                show_minor_graticules: Some(true),
                coast_color: None,
                border_color: None,
                river_color: None,
                lake_color: None,
                show_innerborders: false,
                innerborders_color: None,
            };
            let geo_ins_id = h
                .create_inset(1, [0.1, 0.1, 0.3, 0.3], false, None, None, None, false)
                .unwrap();
            assert!(h.inherit_geo_projection(1, geo_ins_id).unwrap());
            assert!(matches!(
                h.axes_ref(geo_ins_id).unwrap().projection,
                AxesProjection::Geo {
                    show_labels: false,
                    show_lon_labels: Some(false),
                    show_lat_labels: Some(false),
                    show_minor_graticules: Some(false),
                    ..
                }
            ));

            // 8. set_share_modes
            h.set_share_modes(
                Some(PyString::new(py, "row").as_any()),
                Some(PyString::new(py, "all").as_any()),
            )
            .unwrap();
            assert_eq!(h.spec.grid.share_x, ShareMode::Row);
            assert_eq!(h.spec.grid.share_y, ShareMode::All);

            // 9. add_contour with extend
            let cx = PyList::new(py, [0.0f64, 1.0, 2.0]).unwrap();
            let cy = PyList::new(py, [0.0f64, 1.0, 2.0]).unwrap();
            let cz = PyList::new(
                py,
                [
                    vec![0.0f64, 1.0, 2.0],
                    vec![1.0, 2.0, 3.0],
                    vec![2.0, 3.0, 4.0],
                ],
            )
            .unwrap();
            h.add_contour(
                2,
                cx.as_any(),
                cy.as_any(),
                cz.as_any(),
                None,
                true,
                None,
                None,
                None,
                1.0,
                1.0,
                None,
                None,
                Some("both"),
                None,
            )
            .unwrap();
            if let SeriesSpec::Contour { extend, .. } = &h.spec.axes[2].series[0] {
                assert_eq!(*extend, ColorbarExtend::Both);
            } else {
                panic!("expected Contour series");
            }

            // 10. configure_wcs with explicit tick values & ticklabel positions
            h.spec.axes[3].projection = AxesProjection::Wcs(WcsSpec::default());
            h.configure_wcs(
                3,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                Some(vec![179.5, 180.0, 180.5]),
                Some(vec![29.5, 30.0, 30.5]),
                Some("t".to_string()),
                Some("r".to_string()),
            )
            .unwrap();
            let wcs = h.wcs_ref(3).unwrap();
            assert_eq!(wcs.tick_values_lon_deg, Some(vec![179.5, 180.0, 180.5]));
            assert_eq!(wcs.tick_values_lat_deg, Some(vec![29.5, 30.0, 30.5]));
            assert_eq!(wcs.ticklabel_position_lon.as_deref(), Some("t"));
            assert_eq!(wcs.ticklabel_position_lat.as_deref(), Some("r"));

            // 11. set_axes_cell + remove_axes (nested inset and top-level + guides)
            assert!(h.remove_axes(ins_id));
            assert!(h.spec.axes[0].insets.is_empty());
            assert!(h.remove_axes(3));
            assert!(!h.remove_axes(999));
            assert!(h.set_axes_cell(2, 1, 0, 1, 2).unwrap());
            assert_eq!(h.axes_ref(2).unwrap().cell.colspan, 2);

            // 12. format_axes with DateTime locator & formatter
            let dt_loc = PyDict::new(py);
            dt_loc.set_item("kind", "datetime").unwrap();
            dt_loc.set_item("interval", "month").unwrap();
            let dt_fmt = PyDict::new(py);
            dt_fmt.set_item("kind", "datetime").unwrap();
            dt_fmt.set_item("format", "%b %Y").unwrap();
            dt_fmt.set_item("tz_offset_secs", 3600i32).unwrap();
            h.axes_mut(0).unwrap().config.xticklabels = Some(vec!["stale".to_string()]);
            h.axes_mut(0).unwrap().config.x_locator =
                Some(parse_locator_spec(dt_loc.as_any()).unwrap());
            h.axes_mut(0).unwrap().config.x_formatter =
                Some(parse_formatter_spec(dt_fmt.as_any()).unwrap());
            assert_eq!(
                h.axes_ref(0).unwrap().config.x_formatter,
                Some(plotato_core::FormatterSpec::DateTime {
                    format: Some("%b %Y".to_string()),
                    tz_offset_secs: 3600,
                })
            );
        });
    }
}
