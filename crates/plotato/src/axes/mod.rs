mod annotation;
mod distributions;
mod dynamics;
mod formatting;
mod geo;
mod mesh_geo;
mod sci_stats;
mod series_1d;
mod vectors;

use plotato_core::{
    AnnotationSpec, AxesProjection, AxesSpec, BarbFlip, BarbIncrements, BasemapPreset,
    BeeswarmConfig, BifurcationConfig, BivariateChoroplethConfig, BivariateChoroplethResult,
    BlandAltmanConfig, BoxGroupData, Camera3D, CardSpec, CartogramConfig, CartogramResult,
    ChordConfig, ChoroplethConfig, ColorbarExtend, CoreError, CurvedQuiverConfig,
    DrapeTerrainConfig, FigureSpec, FixedPoint, FixedPointsConfig, ForestConfig, ForestEntry,
    FormatterSpec, GeoInsetZoomConfig, GeoMeshConfig, GeoProjection, GeoRasterConfig,
    GeoRasterExtent, GeoScalebarConfig, GreatCircleConfig, GroupedBoxConfig, GroupedViolinConfig,
    GuideTarget, HealpixConfig, HillshadeConfig, InsetSpec, Interpolation, LegendLocation,
    LocatorSpec, NorthArrowConfig, PanelSpec, ParallelCoordsConfig, PatchSpec, PolarConfig,
    QqPlotConfig, RadarConfig, RaincloudConfig, RidgelineConfig, SankeyConfig, SankeyFlow,
    ScaleKind, SeriesSpec, Side, StepMode, StreamConfig, StreamSeries, TernaryConfig, TissotConfig,
    TrajectoryConfig, TreemapConfig, TwinKind, ViolinGroupData, VolcanoConfig, add_curved_arrow,
    add_rounded_rect, apply_beeswarm_with_theme, apply_bifurcation, apply_bland_altman, apply_card,
    apply_chord, apply_country_bivariate_choropleth, apply_country_cartogram,
    apply_country_choropleth, apply_curved_quiver, apply_curvilinear_quadmesh, apply_drape_terrain,
    apply_fixed_points, apply_forest, apply_geo_inset_zoom, apply_geo_mesh, apply_geo_mesh_rings,
    apply_geo_raster, apply_geo_scalebar, apply_geo_trimesh, apply_geojson_bivariate_choropleth,
    apply_geojson_cartogram, apply_geojson_choropleth, apply_great_circle, apply_grouped_boxplot,
    apply_grouped_violin, apply_healpix, apply_hillshade, apply_north_arrow, apply_parallel_coords,
    apply_qqplot, apply_radar, apply_raincloud, apply_ridgeline, apply_sankey, apply_ternary_frame,
    apply_tissot, apply_trajectory, apply_treemap, apply_volcano, barycentric_to_cartesian_slice,
    is_dark_theme,
};
use plotato_style::{
    Color, HatchPattern, LineStyle, MarkerShape, SpineVisibility, TextAlign, parse_color_with_cycle,
};

use crate::error::PlotatoError;

pub(super) fn naive_date_to_unix_secs(date: chrono::NaiveDate) -> f64 {
    date.and_hms_opt(0, 0, 0)
        .map_or(0.0, |dt| dt.and_utc().timestamp() as f64)
}

pub(super) fn datetime_to_unix_secs<Tz: chrono::TimeZone>(dt: &chrono::DateTime<Tz>) -> f64 {
    dt.timestamp() as f64 + f64::from(dt.timestamp_subsec_nanos()) * 1e-9
}

/// Configuration options for [`AxesHandle::quiver_with`].
///
/// Controls arrow scaling, head geometry, optional scalar colormap shading, and legend labeling.
///
/// # Examples
/// ```
/// use plotato::{QuiverConfig, subplots};
///
/// let cfg = QuiverConfig { scale: Some(1.2), linewidth: Some(1.5), ..QuiverConfig::default() };
/// let mut fig = subplots(1, 1);
/// fig.axes(0).quiver_with(&[-1.0, 0.0, 1.0], &[0.0, 0.5, 1.0], &[0.4, 0.8, 0.3], &[0.2, -0.3, 0.5], &cfg);
/// assert_eq!(fig.spec().axes.len(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct QuiverConfig {
    /// Optional explicit arrow stroke color (`None` uses the next active cycle color).
    pub color: Option<Color>,
    /// Optional data-to-length scale factor (`None` auto-scales arrows to grid spacing).
    pub scale: Option<f64>,
    /// Optional shaft stroke width in typographic points (`None` inherits theme `line_width`).
    pub linewidth: Option<f64>,
    /// Arrowhead length in typographic points.
    pub head_length: f64,
    /// Arrowhead width in typographic points.
    pub head_width: f64,
    /// Arrow composite opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Optional legend label for the vector field.
    pub label: Option<String>,
    /// Optional explicit drawing z-order (`None` appends after existing series).
    pub zorder: Option<i32>,
}

impl Default for QuiverConfig {
    fn default() -> Self {
        Self {
            color: None,
            scale: None,
            linewidth: None,
            head_length: 4.0,
            head_width: 3.0,
            alpha: 1.0,
            label: None,
            zorder: None,
        }
    }
}

/// Configuration options for [`AxesHandle::barbs_with`].
///
/// Controls meteorological wind-barb length, speed-flag thresholds, hemisphere orientation, and styling.
///
/// # Examples
/// ```
/// use plotato::{BarbsConfig, subplots};
///
/// let cfg = BarbsConfig { length_pt: 18.0, ..BarbsConfig::default() };
/// let mut fig = subplots(1, 1);
/// fig.axes(0).barbs_with(&[-5.0, 5.0], &[40.0, 48.0], &[20.0, 45.0], &[10.0, -15.0], &cfg);
/// assert_eq!(fig.spec().axes.len(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct BarbsConfig {
    /// Optional solid barb stroke color (`None` uses theme foreground ink).
    pub color: Option<Color>,
    /// Nominal barb staff length in typographic points.
    pub length_pt: f64,
    /// Optional staff and feather stroke width in typographic points.
    pub linewidth: Option<f64>,
    /// Barb composite opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Optional custom WMO speed increment thresholds `(half, full, flag)`.
    pub increments: Option<BarbIncrements>,
    /// Optional feather-side flip policy (hemisphere auto-flip, uniform, or per-station mask).
    pub flip_barb: Option<BarbFlip>,
    /// Optional per-station scalar values mapped through `colormap` when set.
    pub c_values: Option<Vec<f64>>,
    /// Optional colormap name used to color barbs by `c_values` or wind speed.
    pub colormap: Option<String>,
    /// Optional lower scalar normalization bound for `colormap`.
    pub vmin: Option<f64>,
    /// Optional upper scalar normalization bound for `colormap`.
    pub vmax: Option<f64>,
    /// Optional legend label for the wind-barb layer.
    pub label: Option<String>,
    /// Optional explicit drawing z-order.
    pub zorder: Option<i32>,
}

impl Default for BarbsConfig {
    fn default() -> Self {
        Self {
            color: None,
            length_pt: 14.0,
            linewidth: None,
            alpha: 1.0,
            increments: None,
            flip_barb: None,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            label: None,
            zorder: None,
        }
    }
}

/// Configuration options for [`AxesHandle::streamplot_with`] and [`AxesHandle::geo_streamplot`].
///
/// Controls streamline seeding density, RK4 integration step size, arrowhead styling, and speed coloring.
///
/// # Examples
/// ```
/// use plotato::{StreamPlotConfig, subplots};
///
/// let cfg = StreamPlotConfig { density: 1.5, colormap: Some("Plasma".into()), ..StreamPlotConfig::default() };
/// let mut fig = subplots(1, 1);
/// fig.axes(0).streamplot_with(&[-1.0, 1.0], &[-1.0, 1.0], &[1.0, 1.0, 1.0, 1.0], &[0.2, -0.2, 0.2, -0.2], 2, 2, &cfg);
/// assert_eq!(fig.spec().axes.len(), 1);
/// ```
#[derive(Debug, Clone)]
pub struct StreamPlotConfig {
    /// Streamline packing density multiplier (`1.0` = standard 30x30 occupancy grid).
    pub density: f64,
    /// Optional constant streamline color (`None` uses `colormap` or the next cycle color).
    pub color: Option<Color>,
    /// Optional colormap name coloring streamlines by local flow speed.
    pub colormap: Option<String>,
    /// Optional uniform streamline stroke width in typographic points.
    pub linewidth: Option<f64>,
    /// Optional `(min_pt, max_pt)` stroke width range mapped proportionally to speed or `linewidth_field`.
    pub linewidth_range: Option<(f64, f64)>,
    /// Optional flattened `nrows * ncols` scalar field controlling per-segment streamline width.
    pub linewidth_field: Option<Vec<f64>>,
    /// Directional arrowhead size in typographic points.
    pub arrow_size: f64,
    /// Optional lower scalar normalization bound for speed colormapping.
    pub vmin: Option<f64>,
    /// Optional upper scalar normalization bound for speed colormapping.
    pub vmax: Option<f64>,
    /// Streamline composite opacity in `[0.0, 1.0]`.
    pub alpha: f32,
    /// Optional legend label for the streamline layer.
    pub label: Option<String>,
    /// Optional explicit drawing z-order.
    pub zorder: Option<i32>,
}

impl Default for StreamPlotConfig {
    fn default() -> Self {
        Self {
            density: 1.0,
            color: None,
            colormap: None,
            linewidth: None,
            linewidth_range: None,
            linewidth_field: None,
            arrow_size: 4.5,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
            zorder: None,
        }
    }
}

/// Chainable mutable handle to a single subplot (or nested twin, panel, or inset)
/// within a [`Figure`](crate::Figure).
///
/// Obtained via [`Figure::axes`](crate::Figure::axes) or [`Figure::axes_by_id`](crate::Figure::axes_by_id)
/// to add 2D/3D/geographic/scientific series, configure scales and ticks, and place annotations.
///
/// # Examples
/// ```
/// use plotato::subplots;
///
/// let mut fig = subplots(1, 1);
/// fig.axes(0)
///     .plot(&[0.0, 0.5, 1.0, 1.5], &[1.0, 0.61, 0.37, 0.22], Some("Decay"))
///     .xlabel("Time ($t$, s)")
///     .ylabel("Amplitude ($A$)");
/// ```
pub struct AxesHandle<'a> {
    pub(crate) spec: &'a mut FigureSpec,
    pub(crate) axes_id: usize,
}

impl<'a> AxesHandle<'a> {
    /// Return the unique numeric axes ID targeted by this handle.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 2);
    /// let first_id = fig.axes(0).id();
    /// let second_id = fig.axes(1).id();
    /// assert_eq!((first_id, second_id), (0, 1));
    /// ```
    pub fn id(&self) -> usize {
        self.axes_id
    }

    /// Borrow the underlying [`AxesSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).title("Spectroscopy");
    /// assert_eq!(fig.axes(0).spec().config.title.as_deref(), Some("Spectroscopy"));
    /// ```
    pub fn spec(&self) -> &AxesSpec {
        self.spec
            .axes_ref(self.axes_id)
            .unwrap_or_else(|| panic!("AxesHandle references valid axes_id {}", self.axes_id))
    }

    /// Mutably borrow the underlying [`AxesSpec`].
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).spec_mut().config.invert_y = true;
    /// assert!(fig.axes(0).spec().config.invert_y);
    /// ```
    pub fn spec_mut(&mut self) -> &mut AxesSpec {
        self.spec
            .axes_mut(self.axes_id)
            .unwrap_or_else(|| panic!("AxesHandle references valid axes_id {}", self.axes_id))
    }

    pub(super) fn resolve_optional_color(&self, color: Option<&str>) -> Color {
        let theme = self.spec.effective_theme_cow();
        let cycle = self.spec().config.cycle.as_ref().unwrap_or(&theme.cycle);
        color
            .and_then(|s| parse_color_with_cycle(s, cycle).ok())
            .unwrap_or(theme.axes_edgecolor)
    }

    pub(super) fn ensure_3d_projection(&mut self) {
        if matches!(self.spec().projection, AxesProjection::Cartesian2D) {
            self.spec_mut().projection = AxesProjection::ThreeD(Camera3D::default());
        }
    }

    // ── Sub-axes & Projections ────────────────────────────────────────────────
}
