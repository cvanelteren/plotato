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

fn naive_date_to_unix_secs(date: chrono::NaiveDate) -> f64 {
    date.and_hms_opt(0, 0, 0)
        .expect("midnight is always a valid time")
        .and_utc()
        .timestamp() as f64
}

fn datetime_to_unix_secs<Tz: chrono::TimeZone>(dt: &chrono::DateTime<Tz>) -> f64 {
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
            .expect("AxesHandle references valid axes_id")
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
            .expect("AxesHandle references valid axes_id")
    }

    fn resolve_optional_color(&self, color: Option<&str>) -> Color {
        let theme = self.spec.effective_theme_cow();
        let cycle = self.spec().config.cycle.as_ref().unwrap_or(&theme.cycle);
        color
            .and_then(|s| parse_color_with_cycle(s, cycle).ok())
            .unwrap_or(theme.axes_edgecolor)
    }

    fn ensure_3d_projection(&mut self) {
        if matches!(self.spec().projection, AxesProjection::Cartesian2D) {
            self.spec_mut().projection = AxesProjection::ThreeD(Camera3D::default());
        }
    }

    // ── Sub-axes & Projections ────────────────────────────────────────────────

    /// Attach a twin-X axes (sharing this axes' x-axis with an independent y-axis)
    /// and return a chainable [`AxesHandle`] pointing to the newly created twin.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t = [0.0, 1.0, 2.0, 3.0];
    /// fig.axes(0).plot(&t, &[290.0, 302.0, 315.0, 322.0], Some("Temp")).ylabel("Temperature ($T$, K)");
    /// fig.axes(0).twinx().plot(&t, &[101.2, 99.8, 97.4, 96.1], Some("Pressure")).ylabel("Pressure ($p$, kPa)");
    /// ```
    pub fn twinx(&mut self) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let cell = self.spec().cell;
        let mut twin = AxesSpec::new(new_id, cell);
        twin.twin_kind = Some(TwinKind::TwinX);
        let ax = self.spec_mut();
        if ax.twin_x.is_none() {
            ax.twin_x = Some(Box::new(twin));
        } else {
            ax.extra_twins.push(twin);
        }
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Attach a twin-Y axes (sharing this axes' y-axis with an independent x-axis)
    /// and return a chainable [`AxesHandle`] pointing to the newly created twin.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[400.0, 500.0, 600.0], &[0.15, 0.85, 0.32], Some("Absorbance"));
    /// fig.axes(0).twiny().xlabel("Photon Energy ($E$, eV)").xlim(2.07, 3.10);
    /// ```
    pub fn twiny(&mut self) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let cell = self.spec().cell;
        let mut twin = AxesSpec::new(new_id, cell);
        twin.twin_kind = Some(TwinKind::TwinY);
        let ax = self.spec_mut();
        if ax.twin_y.is_none() {
            ax.twin_y = Some(Box::new(twin));
        } else {
            ax.extra_twins.push(twin);
        }
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Attach a marginal panel of width `width_in` inches on `side` of this subplot
    /// and return a chainable [`AxesHandle`] pointing to the panel axes.
    ///
    /// # Arguments
    /// - `side`: Edge of the parent axes where the panel docks (`Top`, `Bottom`, `Left`, or `Right`).
    /// - `width_in`: Physical panel thickness perpendicular to `side`, in inches.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let xs = [0.2, 0.5, 0.7, 1.1, 1.4, 1.8];
    /// let ys = [1.1, 1.9, 2.3, 2.8, 3.1, 3.6];
    /// fig.axes(0).scatter(&xs, &ys, Some("Samples"));
    /// fig.axes(0).panel(Side::Top, 0.6).histogram(&xs, 6, None);
    /// ```
    pub fn panel(&mut self, side: Side, width_in: f64) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let width_pt = width_in * 72.0;
        let default_pad = self.spec.grid.panel_pad_pt.unwrap_or_else(|| {
            let theme = self.spec.effective_theme_cow();
            theme.panel_pad_em * theme.font_size
        });
        let pad_pt = if matches!(side, Side::Left) && self.spec.grid.panel_pad_pt.is_none() {
            default_pad.max(9.0)
        } else {
            default_pad
        };
        let cell = self.spec().cell;
        let panel_ax = AxesSpec::new(new_id, cell);
        self.spec_mut().panels.push(PanelSpec {
            side,
            width_pt,
            pad_pt,
            axes: Box::new(panel_ax),
            share: true,
        });
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Attach an inset axes inside this subplot at fractional bounds `[x, y, w, h]`
    /// (with optional zoom indicator lines) and return a chainable [`AxesHandle`]
    /// pointing to the inset axes.
    ///
    /// # Arguments
    /// - `bounds_frac`: Normalized `[x, y, width, height]` rectangle in `[0.0, 1.0]` host-axes coordinates.
    /// - `zoom`: Whether to draw a zoom-region box and connector lines from the host axes.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t: Vec<f64> = (0..80).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|v| (-0.3 * v).exp() * (3.0 * v).sin()).collect();
    /// fig.axes(0).plot(&t, &y, Some("Full Trace"));
    /// fig.axes(0).inset([0.55, 0.55, 0.4, 0.38], true).plot(&t, &y, None).xlim(0.5, 2.0);
    /// ```
    pub fn inset(&mut self, bounds_frac: [f64; 4], zoom: bool) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let indicator_color = self.spec.effective_theme_cow().axes_edgecolor;
        let cell = self.spec().cell;
        let inset_ax = AxesSpec::new(new_id, cell);
        self.spec_mut().insets.push(InsetSpec {
            bounds_frac,
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: zoom,
            indicator_color,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Switch this subplot to a polar projection configured by `cfg`.
    ///
    /// # Arguments
    /// - `cfg`: Polar angular-zero, sweep direction, and radial-scale [`PolarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{PolarConfig, subplots};
    ///
    /// let theta: Vec<f64> = (0..90).map(|i| i as f64 * std::f64::consts::TAU / 89.0).collect();
    /// let gain: Vec<f64> = theta.iter().map(|t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).polar(PolarConfig::default()).plot(&theta, &gain, Some("Antenna Gain"));
    /// ```
    pub fn polar(&mut self, cfg: PolarConfig) -> &mut Self {
        let ax = self.spec_mut();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = cfg;
        self
    }

    /// Switch this subplot to a native geographic projection (`proj`) with coastlines and graticules enabled.
    ///
    /// # Arguments
    /// - `proj`: Geographic map projection ([`GeoProjection`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .title("Global Robinson Projection");
    /// ```
    pub fn geo(&mut self, proj: GeoProjection) -> &mut Self {
        self.spec_mut().projection = AxesProjection::Geo {
            projection: proj,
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
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        self
    }

    /// Switch this subplot to a 3D projection using `camera`.
    ///
    /// # Arguments
    /// - `camera`: Initial 3D orbit camera pose ([`Camera3D`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Camera3D, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .projection_3d(Camera3D::default())
    ///     .title("3D Orbital Scene");
    /// ```
    pub fn projection_3d(&mut self, camera: Camera3D) -> &mut Self {
        self.spec_mut().projection = AxesProjection::ThreeD(camera);
        self
    }

    // ── Geographic Basemaps, Choropleths & Cartographic Primitives ───────────

    /// Apply a curated cartographic [`BasemapPreset`] (`Physical`, `Dark`, `Minimal`,
    /// `Voyager`, `Ocean`, or `Blueprint`) to this subplot.
    ///
    /// # Arguments
    /// - `preset`: Built-in [`BasemapPreset`] palette and feature set.
    ///
    /// # Examples
    /// ```
    /// use plotato::{BasemapPreset, GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .basemap(BasemapPreset::Physical);
    /// ```
    pub fn basemap(&mut self, preset: BasemapPreset) -> &mut Self {
        self.spec_mut().apply_basemap(preset);
        self
    }

    /// Parse a basemap preset by name (e.g. `"physical"`, `"dark"`, `"minimal"`,
    /// `"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) and apply it to this subplot.
    ///
    /// # Arguments
    /// - `name`: Case-insensitive cartographic basemap preset name.
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .basemap_named("voyager")
    ///     .unwrap();
    /// ```
    pub fn basemap_named(&mut self, name: &str) -> Result<&mut Self, PlotatoError> {
        let preset = BasemapPreset::from_name(name)?;
        self.spec_mut().apply_basemap(preset);
        Ok(self)
    }

    /// Alias for [`AxesHandle::basemap_named`].
    ///
    /// # Arguments
    /// - `name`: Case-insensitive cartographic basemap preset name.
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .try_basemap_named("ocean")
    ///     .unwrap();
    /// ```
    pub fn try_basemap_named(&mut self, name: &str) -> Result<&mut Self, PlotatoError> {
        self.basemap_named(name)
    }

    /// Draw a global country-level choropleth over the bundled Natural Earth 110m countries
    /// using `(country_code_or_name, value)` pairs. Returns the normalized `(vmin, vmax)` bounds.
    ///
    /// # Arguments
    /// - `country_values`: Slice of `(iso_or_name, scalar_value)` country pairs.
    /// - `cfg`: Colormap, missing-value fill, and border styling [`ChoroplethConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ChoroplethConfig, GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let data = [("USA", 68.4), ("DEU", 54.2), ("JPN", 43.1), ("BRA", 18.7)];
    /// fig.axes(0).geo(GeoProjection::Robinson).choropleth_countries(&data, &ChoroplethConfig::default()).unwrap();
    /// ```
    pub fn choropleth_countries(
        &mut self,
        country_values: &[(&str, f64)],
        cfg: &ChoroplethConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        let bounds = apply_country_choropleth(self.spec_mut(), country_values, cfg, &theme)?;
        Ok(bounds)
    }

    /// Alias for [`AxesHandle::choropleth_countries`].
    ///
    /// # Arguments
    /// - `country_values`: Slice of `(iso_or_name, scalar_value)` country pairs.
    /// - `cfg`: Colormap, missing-value fill, and border styling [`ChoroplethConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ChoroplethConfig, GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let data = [("FRA", 49.0), ("ESP", 35.5), ("ITA", 41.2)];
    /// fig.axes(0).geo(GeoProjection::Robinson).try_choropleth_countries(&data, &ChoroplethConfig::default()).unwrap();
    /// ```
    pub fn try_choropleth_countries(
        &mut self,
        country_values: &[(&str, f64)],
        cfg: &ChoroplethConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        self.choropleth_countries(country_values, cfg)
    }

    /// Parse a GeoJSON string and draw a choropleth keyed by `value_property`.
    /// Returns the normalized `(vmin, vmax)` bounds.
    ///
    /// # Arguments
    /// - `geojson`: UTF-8 GeoJSON `FeatureCollection` string containing polygon geometries.
    /// - `value_property`: Feature property key mapped to scalar colors.
    /// - `cfg`: Colormap and styling [`ChoroplethConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{ChoroplethConfig, GeoProjection, subplots};
    ///
    /// fn draw_regions(geojson: &str) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).geo(GeoProjection::PlateCarree).choropleth_geojson(geojson, "density", &ChoroplethConfig::default()).unwrap();
    /// }
    /// ```
    pub fn choropleth_geojson(
        &mut self,
        geojson: &str,
        value_property: &str,
        cfg: &ChoroplethConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        let bounds =
            apply_geojson_choropleth(self.spec_mut(), geojson, value_property, cfg, &theme)?;
        Ok(bounds)
    }

    /// Alias for [`AxesHandle::choropleth_geojson`].
    ///
    /// # Arguments
    /// - `geojson`: UTF-8 GeoJSON `FeatureCollection` string containing polygon geometries.
    /// - `value_property`: Feature property key mapped to scalar colors.
    /// - `cfg`: Colormap and styling [`ChoroplethConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{ChoroplethConfig, GeoProjection, subplots};
    ///
    /// fn draw_regions(geojson: &str) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).geo(GeoProjection::PlateCarree).try_choropleth_geojson(geojson, "density", &ChoroplethConfig::default()).unwrap();
    /// }
    /// ```
    pub fn try_choropleth_geojson(
        &mut self,
        geojson: &str,
        value_property: &str,
        cfg: &ChoroplethConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        self.choropleth_geojson(geojson, value_property, cfg)
    }

    /// Draw an antimeridian-safe spherical great-circle geodesic between `(lon0, lat0)` and
    /// `(lon1, lat1)`. Returns the geodesic distance in kilometers.
    ///
    /// # Arguments
    /// - `lon0`: Starting longitude in degrees.
    /// - `lat0`: Starting latitude in degrees.
    /// - `lon1`: Ending longitude in degrees.
    /// - `lat1`: Ending latitude in degrees.
    /// - `cfg`: Sampling density and stroke styling [`GreatCircleConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, GreatCircleConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let dist_km = fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .great_circle(-73.98, 40.75, 139.69, 35.69, &GreatCircleConfig::default())
    ///     .unwrap();
    /// assert!(dist_km > 10_000.0);
    /// ```
    pub fn great_circle(
        &mut self,
        lon0: f64,
        lat0: f64,
        lon1: f64,
        lat1: f64,
        cfg: &GreatCircleConfig,
    ) -> Result<f64, PlotatoError> {
        let theme = self.spec.effective_theme();
        let dist_km = apply_great_circle(self.spec_mut(), lon0, lat0, lon1, lat1, cfg, &theme)?;
        Ok(dist_km)
    }

    /// Alias for [`AxesHandle::great_circle`].
    ///
    /// # Arguments
    /// - `lon0`: Starting longitude in degrees.
    /// - `lat0`: Starting latitude in degrees.
    /// - `lon1`: Ending longitude in degrees.
    /// - `lat1`: Ending latitude in degrees.
    /// - `cfg`: Sampling density and stroke styling [`GreatCircleConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, GreatCircleConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let km = fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .try_great_circle(-0.12, 51.50, -74.00, 40.71, &GreatCircleConfig::default())
    ///     .unwrap();
    /// assert!(km > 5_000.0);
    /// ```
    pub fn try_great_circle(
        &mut self,
        lon0: f64,
        lat0: f64,
        lon1: f64,
        lat1: f64,
        cfg: &GreatCircleConfig,
    ) -> Result<f64, PlotatoError> {
        self.great_circle(lon0, lat0, lon1, lat1, cfg)
    }

    /// Draw Tissot's indicatrix spherical circles of radius `radius_km` centered at each
    /// `(lons[i], lats[i])`. Returns the number of polygon patches emitted.
    ///
    /// # Arguments
    /// - `lons`: Circle center longitudes in degrees.
    /// - `lats`: Circle center latitudes in degrees matching `lons.len()`.
    /// - `radius_km`: Geodesic circle radius on the sphere in kilometers.
    /// - `cfg`: Fill, edge, and vertex resolution [`TissotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, TissotConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Mercator)
    ///     .tissot(&[-60.0, 0.0, 60.0], &[-30.0, 0.0, 45.0], 400.0, &TissotConfig::default())
    ///     .unwrap();
    /// ```
    pub fn tissot(
        &mut self,
        lons: &[f64],
        lats: &[f64],
        radius_km: f64,
        cfg: &TissotConfig,
    ) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        let count = apply_tissot(self.spec_mut(), lons, lats, radius_km, cfg, &theme)?;
        Ok(count)
    }

    /// Alias for [`AxesHandle::tissot`].
    ///
    /// # Arguments
    /// - `lons`: Circle center longitudes in degrees.
    /// - `lats`: Circle center latitudes in degrees matching `lons.len()`.
    /// - `radius_km`: Geodesic circle radius on the sphere in kilometers.
    /// - `cfg`: Fill, edge, and vertex resolution [`TissotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, TissotConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .try_tissot(&[-120.0, 0.0, 120.0], &[0.0, 30.0, -30.0], 500.0, &TissotConfig::default())
    ///     .unwrap();
    /// ```
    pub fn try_tissot(
        &mut self,
        lons: &[f64],
        lats: &[f64],
        radius_km: f64,
        cfg: &TissotConfig,
    ) -> Result<usize, PlotatoError> {
        self.tissot(lons, lats, radius_km, cfg)
    }

    /// Add a crisp two-tone cartographic compass North arrow overlay to this subplot.
    ///
    /// # Arguments
    /// - `cfg`: Corner placement, scale, and color [`NorthArrowConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, NorthArrowConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::PlateCarree)
    ///     .north_arrow(&NorthArrowConfig::default())
    ///     .unwrap();
    /// ```
    pub fn north_arrow(&mut self, cfg: &NorthArrowConfig) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_north_arrow(self.spec_mut(), cfg, &theme)?;
        Ok(self)
    }

    /// Alias for [`AxesHandle::north_arrow`].
    ///
    /// # Arguments
    /// - `cfg`: Corner placement, scale, and color [`NorthArrowConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, NorthArrowConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::PlateCarree)
    ///     .try_north_arrow(&NorthArrowConfig::default())
    ///     .unwrap();
    /// ```
    pub fn try_north_arrow(&mut self, cfg: &NorthArrowConfig) -> Result<&mut Self, PlotatoError> {
        self.north_arrow(cfg)
    }

    /// Add a latitude-aware alternating cartographic geodesic scalebar overlay to this subplot.
    /// Returns the chosen scalebar length in `cfg.unit` (`km` or `mi`).
    ///
    /// # Arguments
    /// - `cfg`: Corner placement, distance unit, and segment styling [`GeoScalebarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, GeoScalebarConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let len = fig.axes(0).geo(GeoProjection::PlateCarree).geo_scalebar(&GeoScalebarConfig::default()).unwrap();
    /// assert!(len > 0.0);
    /// ```
    pub fn geo_scalebar(&mut self, cfg: &GeoScalebarConfig) -> Result<f64, PlotatoError> {
        let theme = self.spec.effective_theme();
        let chosen_len = apply_geo_scalebar(self.spec_mut(), cfg, &theme)?;
        Ok(chosen_len)
    }

    /// Alias for [`AxesHandle::geo_scalebar`].
    ///
    /// # Arguments
    /// - `cfg`: Corner placement, distance unit, and segment styling [`GeoScalebarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, GeoScalebarConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let len = fig.axes(0).geo(GeoProjection::PlateCarree).try_geo_scalebar(&GeoScalebarConfig::default()).unwrap();
    /// assert!(len > 0.0);
    /// ```
    pub fn try_geo_scalebar(&mut self, cfg: &GeoScalebarConfig) -> Result<f64, PlotatoError> {
        self.geo_scalebar(cfg)
    }

    /// Plot a curvilinear 2D grid `(lon2d, lat2d, values)` (e.g., rotated-pole CORDEX or
    /// tripolar ocean grids) with automatic dateline-jump culling and degenerate-cell filtering.
    ///
    /// Accepts either `(nrows + 1) * (ncols + 1)` corner arrays or `nrows * ncols` cell-center
    /// arrays (extrapolated smoothly to corners). Returns the resolved `(vmin, vmax)` bounds.
    ///
    /// # Arguments
    /// - `lon2d`: Flattened 2D longitude grid in degrees.
    /// - `lat2d`: Flattened 2D latitude grid in degrees matching `lon2d.len()`.
    /// - `values`: Row-major `nrows * ncols` scalar field values.
    /// - `nrows`: Number of cell rows.
    /// - `ncols`: Number of cell columns.
    /// - `cfg`: Colormap, normalization, and edge styling [`GeoMeshConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoMeshConfig, GeoProjection, subplots};
    ///
    /// let lon = [-20.0, 0.0, 20.0, -18.0, 2.0, 22.0, -16.0, 4.0, 24.0];
    /// let lat = [30.0, 32.0, 34.0, 45.0, 47.0, 49.0, 60.0, 62.0, 64.0];
    /// let val = [14.2, 16.5, 11.8, 12.9];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).curvilinear_quadmesh(&lon, &lat, &val, 2, 2, &GeoMeshConfig::default()).unwrap();
    /// ```
    pub fn curvilinear_quadmesh(
        &mut self,
        lon2d: impl AsRef<[f64]>,
        lat2d: impl AsRef<[f64]>,
        values: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &GeoMeshConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_curvilinear_quadmesh(
            self.spec_mut(),
            lon2d.as_ref(),
            lat2d.as_ref(),
            values.as_ref(),
            nrows,
            ncols,
            cfg,
            &theme,
        )?)
    }

    /// Plot an unstructured spherical polygon/cell mesh (MPAS/Voronoi, ICON, H3, HEALPix cells)
    /// supplied in flat CSR layout `(lons, lats, cell_offsets, values)`.
    /// Returns the resolved `(vmin, vmax)` bounds.
    ///
    /// # Arguments
    /// - `lons`: Flat vertex longitudes in degrees.
    /// - `lats`: Flat vertex latitudes in degrees matching `lons.len()`.
    /// - `cell_offsets`: Monotonic CSR index offsets of length `values.len() + 1`.
    /// - `values`: Per-cell scalar values.
    /// - `cfg`: Colormap and edge styling [`GeoMeshConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoMeshConfig, GeoProjection, subplots};
    ///
    /// let lons = vec![-10.0, 10.0, 10.0, -10.0];
    /// let lats = vec![20.0, 20.0, 40.0, 40.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_mesh(lons, lats, vec![0, 4], vec![22.5], &GeoMeshConfig::default()).unwrap();
    /// ```
    pub fn geo_mesh(
        &mut self,
        lons: Vec<f64>,
        lats: Vec<f64>,
        cell_offsets: Vec<usize>,
        values: Vec<f64>,
        cfg: &GeoMeshConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_geo_mesh(
            self.spec_mut(),
            lons,
            lats,
            cell_offsets,
            values,
            cfg,
            &theme,
        )?)
    }

    /// Plot an unstructured spherical polygon/cell mesh from per-cell vertex rings
    /// `cells[i] = &[(lon_deg, lat_deg)]` and per-cell scalar `values`.
    ///
    /// # Arguments
    /// - `cells`: Slice of polygon vertex rings in `(lon_deg, lat_deg)` coordinates.
    /// - `values`: Per-cell scalar values matching `cells.len()`.
    /// - `cfg`: Colormap and edge styling [`GeoMeshConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoMeshConfig, GeoProjection, subplots};
    ///
    /// let cells = vec![vec![(-15.0, 10.0), (15.0, 10.0), (15.0, 35.0), (-15.0, 35.0)]];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_mesh_rings(&cells, &[18.4], &GeoMeshConfig::default()).unwrap();
    /// ```
    pub fn geo_mesh_rings(
        &mut self,
        cells: &[Vec<(f64, f64)>],
        values: impl AsRef<[f64]>,
        cfg: &GeoMeshConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_geo_mesh_rings(
            self.spec_mut(),
            cells,
            values.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot an unstructured triangular spherical mesh (e.g. ICON) with either per-face
    /// (`values.len() == triangles.len()`) or per-vertex (`values.len() == lons.len()`) values.
    ///
    /// # Arguments
    /// - `lons`: Vertex longitudes in degrees.
    /// - `lats`: Vertex latitudes in degrees matching `lons.len()`.
    /// - `triangles`: Zero-based `[i0, i1, i2]` triangle connectivity indices.
    /// - `values`: Scalar values per triangle face or per vertex.
    /// - `cfg`: Colormap and edge styling [`GeoMeshConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoMeshConfig, GeoProjection, subplots};
    ///
    /// let lons = [-20.0, 20.0, 0.0];
    /// let lats = [10.0, 10.0, 45.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_trimesh(&lons, &lats, &[[0, 1, 2]], &[289.5], &GeoMeshConfig::default()).unwrap();
    /// ```
    pub fn geo_trimesh(
        &mut self,
        lons: impl AsRef<[f64]>,
        lats: impl AsRef<[f64]>,
        triangles: &[[u32; 3]],
        values: impl AsRef<[f64]>,
        cfg: &GeoMeshConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_geo_trimesh(
            self.spec_mut(),
            lons.as_ref(),
            lats.as_ref(),
            triangles,
            values.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Plot a native pure-Rust HEALPix spherical map (`values.len() == 12 * nside^2`,
    /// RING or NESTED) via fast direct inverse-projection rasterization (`cfg.rasterize = true`)
    /// or projected spherical diamond cells (`cfg.rasterize = false`).
    ///
    /// # Arguments
    /// - `values`: HEALPix pixel array of length `12 * nside * nside`.
    /// - `cfg`: Ordering (`Ring`/`Nested`), colormap, and rasterization [`HealpixConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, HealpixConfig, subplots};
    ///
    /// let pixels: Vec<f64> = (0..48).map(|i| (i as f64 * 0.2).sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Mollweide).healpix(&pixels, &HealpixConfig::default()).unwrap();
    /// ```
    pub fn healpix(
        &mut self,
        values: impl AsRef<[f64]>,
        cfg: &HealpixConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        Ok(apply_healpix(
            self.spec_mut(),
            values.as_ref(),
            cfg,
            &theme,
        )?)
    }

    /// Reproject and display a geographic raster onto this axes' projection (ergonomic alias
    /// for [`AxesHandle::geo_raster`]).
    ///
    /// # Arguments
    /// - `values`: Row-major `nrows * ncols` scalar field values.
    /// - `nrows`: Number of latitude rows.
    /// - `ncols`: Number of longitude columns.
    /// - `extent`: Geographic bounding box [`GeoRasterExtent`].
    /// - `cfg`: Reprojection and colormap [`GeoRasterConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, GeoRasterConfig, GeoRasterExtent, subplots};
    ///
    /// let field: Vec<f64> = (0..18 * 36).map(|i| ((i % 36) as f64 * 0.17).cos()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_imshow(&field, 18, 36, GeoRasterExtent::global(), &GeoRasterConfig::default()).unwrap();
    /// ```
    pub fn geo_imshow(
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

    /// Render pure-Rust terrain hillshading (single-source Horn 1981 or Swiss multi-directional
    /// shaded relief with optional split sea-level hypsometric coloring) on either regular 2D
    /// axes or projected Geo axes. Returns the resolved `(vmin, vmax)` elevation bounds.
    ///
    /// # Arguments
    /// - `elevation`: Row-major `nrows * ncols` digital elevation model (meters).
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Illumination azimuth, altitude, vertical exaggeration, and hypsometry [`HillshadeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{HillshadeConfig, subplots};
    ///
    /// let dem: Vec<f64> = (0..16 * 16).map(|i| 800.0 * (((i / 16) as f64 - 7.5).hypot((i % 16) as f64 - 7.5) * -0.2).exp()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).hillshade(&dem, 16, 16, &HillshadeConfig::default()).unwrap();
    /// ```
    pub fn hillshade(
        &mut self,
        elevation: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &HillshadeConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        let bounds = apply_hillshade(
            self.spec_mut(),
            elevation.as_ref(),
            nrows,
            ncols,
            cfg,
            &custom_cmaps,
            &theme,
        )?;
        Ok(bounds)
    }

    /// Alias for [`AxesHandle::hillshade`].
    ///
    /// # Arguments
    /// - `elevation`: Row-major `nrows * ncols` digital elevation model.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Illumination and hypsometry [`HillshadeConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{HillshadeConfig, subplots};
    ///
    /// let dem: Vec<f64> = (0..12 * 12).map(|i| ((i / 12) as f64 * 0.4).sin() * 500.0).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_hillshade(&dem, 12, 12, &HillshadeConfig::default()).unwrap();
    /// ```
    pub fn try_hillshade(
        &mut self,
        elevation: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &HillshadeConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        self.hillshade(elevation, nrows, ncols, cfg)
    }

    /// Drape pure-Rust hillshaded hypsometric coloring onto a 3D surface mesh across SVG, PDF,
    /// CPU PNG, and WGPU outputs. Returns the resolved `(vmin, vmax)` elevation bounds.
    ///
    /// # Arguments
    /// - `x`: 1D grid x-coordinates (length `ncols`) or flattened 2D x-grid.
    /// - `y`: 1D grid y-coordinates (length `nrows`) or flattened 2D y-grid.
    /// - `z`: Row-major `nrows * ncols` elevation surface heights.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Hillshade lighting and colormap [`DrapeTerrainConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DrapeTerrainConfig, subplots};
    ///
    /// let xs: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
    /// let ys: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
    /// let zs: Vec<f64> = (0..64).map(|k| 400.0 * (-(k as f64 * 0.04)).exp()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).drape_terrain(&xs, &ys, &zs, 8, 8, &DrapeTerrainConfig::default()).unwrap();
    /// ```
    pub fn drape_terrain(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &DrapeTerrainConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        let bounds = apply_drape_terrain(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            z.as_ref(),
            nrows,
            ncols,
            cfg,
            &custom_cmaps,
            &theme,
        )?;
        Ok(bounds)
    }

    /// Alias for [`AxesHandle::drape_terrain`].
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates.
    /// - `y`: Grid y-coordinates.
    /// - `z`: Row-major `nrows * ncols` elevation heights.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Hillshade lighting and colormap [`DrapeTerrainConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{DrapeTerrainConfig, subplots};
    ///
    /// let xs: Vec<f64> = (0..6).map(|i| i as f64 * 0.4).collect();
    /// let ys: Vec<f64> = (0..6).map(|i| i as f64 * 0.4).collect();
    /// let zs: Vec<f64> = (0..36).map(|k| 250.0 + (k as f64 * 0.3).sin() * 80.0).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_drape_terrain(&xs, &ys, &zs, 6, 6, &DrapeTerrainConfig::default()).unwrap();
    /// ```
    pub fn try_drape_terrain(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &DrapeTerrainConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        self.drape_terrain(x, y, z, nrows, ncols, cfg)
    }

    /// Draw a country-level bivariate choropleth with automatic 3x3 / 4x4 diamond or square legend.
    ///
    /// # Arguments
    /// - `country_xy`: Slice of `(iso_or_name, x_value, y_value)` country tuples.
    /// - `cfg`: Bivariate palette, binning, and legend [`BivariateChoroplethConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BivariateChoroplethConfig, GeoProjection, subplots};
    ///
    /// let data = [("USA", 1.8, 0.72), ("DEU", 1.1, 0.85), ("IND", 0.4, 0.35), ("BRA", 0.9, 0.62)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).bivariate_choropleth_countries(&data, &BivariateChoroplethConfig::default()).unwrap();
    /// ```
    pub fn bivariate_choropleth_countries(
        &mut self,
        country_xy: &[(&str, f64, f64)],
        cfg: &BivariateChoroplethConfig,
    ) -> Result<BivariateChoroplethResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_country_bivariate_choropleth(
            self.spec_mut(),
            country_xy,
            cfg,
            &theme,
            plotato_core::NaturalEarthResolution::Res110m,
            None,
        )?;
        Ok(res)
    }

    /// Draw a GeoJSON or TopoJSON bivariate choropleth keyed by `x_property` and `y_property`.
    ///
    /// # Arguments
    /// - `geo_json`: UTF-8 GeoJSON or TopoJSON document string.
    /// - `x_property`: Feature property name for the first bivariate variable.
    /// - `y_property`: Feature property name for the second bivariate variable.
    /// - `cfg`: Bivariate palette, binning, and legend [`BivariateChoroplethConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{BivariateChoroplethConfig, GeoProjection, subplots};
    ///
    /// fn draw_bivar(geojson: &str) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).geo(GeoProjection::PlateCarree).bivariate_choropleth_geojson(geojson, "temp", "precip", &BivariateChoroplethConfig::default()).unwrap();
    /// }
    /// ```
    pub fn bivariate_choropleth_geojson(
        &mut self,
        geo_json: &str,
        x_property: &str,
        y_property: &str,
        cfg: &BivariateChoroplethConfig,
    ) -> Result<BivariateChoroplethResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_geojson_bivariate_choropleth(
            self.spec_mut(),
            geo_json,
            x_property,
            y_property,
            cfg,
            &theme,
        )?;
        Ok(res)
    }

    /// Draw a country-level Dorling or Contiguous area cartogram.
    ///
    /// # Arguments
    /// - `country_values`: Slice of `(iso_or_name, positive_area_value)` country pairs.
    /// - `country_color_values`: Optional secondary `(iso_or_name, color_value)` pairs for fill colormapping.
    /// - `cfg`: Cartogram algorithm, relaxation iterations, and colormap [`CartogramConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CartogramConfig, GeoProjection, subplots};
    ///
    /// let pop = [("USA", 331.0), ("DEU", 83.0), ("JPN", 125.0), ("BRA", 214.0)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).cartogram_countries(&pop, None, &CartogramConfig::default()).unwrap();
    /// ```
    pub fn cartogram_countries(
        &mut self,
        country_values: &[(&str, f64)],
        country_color_values: Option<&[(&str, f64)]>,
        cfg: &CartogramConfig,
    ) -> Result<CartogramResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_country_cartogram(
            self.spec_mut(),
            country_values,
            country_color_values,
            cfg,
            &theme,
            plotato_core::NaturalEarthResolution::Res110m,
            None,
        )?;
        Ok(res)
    }

    /// Draw a GeoJSON or TopoJSON Dorling or Contiguous area cartogram.
    ///
    /// # Arguments
    /// - `geo_json`: UTF-8 GeoJSON or TopoJSON document string.
    /// - `value_property`: Feature property name controlling scaled region area.
    /// - `color_property`: Optional secondary feature property name mapped to fill color.
    /// - `label_property`: Optional feature property name rendered as region labels.
    /// - `cfg`: Cartogram solver and styling [`CartogramConfig`].
    ///
    /// # Examples
    /// ```no_run
    /// use plotato::{CartogramConfig, GeoProjection, subplots};
    ///
    /// fn draw_cartogram(geojson: &str) {
    ///     let mut fig = subplots(1, 1);
    ///     fig.axes(0).geo(GeoProjection::PlateCarree).cartogram_geojson(geojson, "population", None, Some("code"), &CartogramConfig::default()).unwrap();
    /// }
    /// ```
    pub fn cartogram_geojson(
        &mut self,
        geo_json: &str,
        value_property: &str,
        color_property: Option<&str>,
        label_property: Option<&str>,
        cfg: &CartogramConfig,
    ) -> Result<CartogramResult, PlotatoError> {
        let theme = self.spec.effective_theme();
        let res = apply_geojson_cartogram(
            self.spec_mut(),
            geo_json,
            value_property,
            color_property,
            label_property,
            cfg,
            &theme,
        )?;
        Ok(res)
    }

    /// Add a regional geographic inset zoom callout with highlighted ROI box and leader lines.
    ///
    /// # Arguments
    /// - `cfg`: Region-of-interest bounds, inset placement, and styling [`GeoInsetZoomConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoInsetZoomConfig, GeoProjection, subplots};
    ///
    /// let cfg = GeoInsetZoomConfig::new([-10.0, 40.0, 35.0, 70.0], [0.62, 0.58, 0.34, 0.34]);
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_inset_zoom(&cfg).unwrap();
    /// assert_eq!(fig.spec().axes.len(), 1);
    /// ```
    pub fn geo_inset_zoom(&mut self, cfg: &GeoInsetZoomConfig) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        let next_id = self.spec.axes.len() + 100 + self.spec_mut().insets.len();
        let id = apply_geo_inset_zoom(self.spec_mut(), next_id, cfg, &theme)?;
        Ok(id)
    }

    // ── Core 2D & 3D Series Helpers ──────────────────────────────────────────

    /// Add a 2D line series using the next color in the active cycle.
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinates (`NaN` inserts a pen-up break).
    /// - `y`: Vertical values matching `x.len()`.
    /// - `label`: Optional legend label for this line series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let t: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|v| (-0.2 * v).exp() * (2.0 * v).sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&t, &y, Some("Damped Wave")).xlabel("Time ($t$, s)").ylabel("Amplitude ($A$)");
    /// ```
    pub fn plot(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_line(x.as_ref().to_vec(), y.as_ref().to_vec(), label, &theme);
        self
    }

    /// Add a 2D scatter series using the next color in the active cycle.
    ///
    /// # Arguments
    /// - `x`: Horizontal sample coordinates.
    /// - `y`: Vertical sample coordinates matching `x.len()`.
    /// - `label`: Optional legend label for this scatter series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let conc = [0.5, 1.2, 2.4, 4.1, 6.8];
    /// let signal = [0.18, 0.44, 0.89, 1.52, 2.41];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).scatter(&conc, &signal, Some("Calibration")).xlabel("Concentration ($c$, mM)").ylabel("Absorbance ($A$)");
    /// ```
    pub fn scatter(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_scatter(x.as_ref().to_vec(), y.as_ref().to_vec(), label, &theme);
        self
    }

    /// Add a vertical bar series with default bar width (`0.8`).
    ///
    /// # Arguments
    /// - `x`: Bar center positions along the horizontal axis.
    /// - `h`: Bar heights matching `x.len()`.
    /// - `label`: Optional legend label for this bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .bar(&[0.0, 1.0, 2.0, 3.0], &[18.4, 24.7, 31.2, 27.9], Some("Throughput"))
    ///     .ylabel("Rate ($r$, ops/s)");
    /// ```
    pub fn bar(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.bar_with_width(x, h, 0.8, label)
    }

    /// Add a vertical bar series with an explicit bar `width`.
    ///
    /// # Arguments
    /// - `x`: Bar center positions along the horizontal axis.
    /// - `h`: Bar heights matching `x.len()`.
    /// - `width`: Bar width in x-axis data units.
    /// - `label`: Optional legend label for this bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .bar_with_width(&[0.0, 1.0, 2.0], &[42.0, 58.5, 49.0], 0.55, Some("Batch A"))
    ///     .ylabel("Yield ($y$, %)");
    /// ```
    pub fn bar_with_width(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        width: f64,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().add_bar(
            x.as_ref().to_vec(),
            h.as_ref().to_vec(),
            width,
            label,
            &theme,
        );
        self
    }

    /// Add a horizontal bar series at vertical positions `y` with bar lengths `widths`.
    ///
    /// # Arguments
    /// - `y`: Vertical bar center positions.
    /// - `widths`: Horizontal bar lengths matching `y.len()`.
    /// - `label`: Optional legend label for this bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .barh(&[0.0, 1.0, 2.0], &[0.74, 0.88, 0.93], Some("F1 Score"))
    ///     .xlabel("Macro F1 ($F_1$)");
    /// ```
    pub fn barh(
        &mut self,
        y: impl AsRef<[f64]>,
        widths: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Bar {
            positions: y.as_ref().to_vec(),
            heights: widths.as_ref().to_vec(),
            bottoms: None,
            width: 0.8,
            horizontal: true,
            color,
            edgecolor: Some(theme.patch_edgecolor),
            edgewidth: theme.patch_linewidth,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            category_labels: None,
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    /// Add a staircase / step line series using `mode` (`StepMode::Pre`, `Mid`, or `Post`).
    ///
    /// # Arguments
    /// - `x`: Horizontal step coordinates.
    /// - `y`: Vertical step levels matching `x.len()`.
    /// - `mode`: Transition position between adjacent points ([`StepMode`]).
    /// - `label`: Optional legend label for this step series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StepMode, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .step(&[0.0, 2.0, 5.0, 9.0], &[1.0, 0.82, 0.61, 0.45], StepMode::Post, Some("Survival"))
    ///     .ylabel("Survival Probability ($S(t)$)");
    /// ```
    pub fn step(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        mode: StepMode,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Line {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            label: label.map(ToString::to_string),
            color,
            linewidth: theme.line_width,
            linestyle: LineStyle::Solid,
            marker: MarkerShape::None,
            markersize: theme.marker_size,
            alpha: 1.0,
            step: mode,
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
        self
    }

    /// Add a 2D error-bar series with symmetric vertical error bars `yerr`.
    ///
    /// # Arguments
    /// - `x`: Horizontal coordinates.
    /// - `y`: Central vertical values matching `x.len()`.
    /// - `yerr`: Symmetric vertical half-error extents matching `x.len()`.
    /// - `label`: Optional legend label for this error-bar series.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .errorbar(&[10.0, 20.0, 30.0, 40.0], &[1.4, 2.6, 3.9, 5.1], &[0.15, 0.22, 0.19, 0.28], Some("Mean +/- SD"))
    ///     .xlabel("Dose ($c$, uM)");
    /// ```
    pub fn errorbar(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        yerr: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::ErrorBar {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            xerr: None,
            yerr: Some(yerr.as_ref().to_vec()),
            color,
            linewidth: theme.line_width,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: theme.marker_size,
            alpha: 1.0,
            label: label.map(ToString::to_string),
            zorder,
        });
        self
    }

    /// Add a box-and-whisker series from pre-built [`BoxGroupData`] groups.
    ///
    /// # Arguments
    /// - `groups`: Vector of labeled sample distributions ([`BoxGroupData`]).
    /// - `label`: Optional legend label for the boxplot series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{BoxGroupData, subplots};
    ///
    /// let groups = vec![
    ///     BoxGroupData { label: Some("WT".into()), values: vec![4.1, 4.5, 4.8, 5.0, 5.3] },
    ///     BoxGroupData { label: Some("Mutant".into()), values: vec![5.8, 6.2, 6.6, 6.9, 7.4] },
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).boxplot(groups, None);
    /// ```
    pub fn boxplot(&mut self, groups: Vec<BoxGroupData>, label: Option<&str>) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        let positions: Vec<f64> = (1..=groups.len()).map(|i| i as f64).collect();
        ax.series.push(SeriesSpec::BoxPlot {
            groups,
            positions,
            width: 0.6,
            horizontal: false,
            show_fliers: true,
            show_means: false,
            color,
            edgecolor: theme.axes_edgecolor,
            alpha: 0.85,
            label: label.map(ToString::to_string),
            hatch: HatchPattern::None,
            zorder,
        });
        self
    }

    /// Convenience helper adding a boxplot from raw sample slices and corresponding group `labels`.
    ///
    /// # Arguments
    /// - `groups`: Slice of per-group observation slices.
    /// - `labels`: Categorical tick labels corresponding to `groups`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let a = [11.2, 12.4, 12.9, 13.5, 14.1];
    /// let b = [14.8, 15.6, 16.1, 16.9, 17.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).boxplot_values(&[&a, &b], &["Control", "Treated"]);
    /// ```
    pub fn boxplot_values(&mut self, groups: &[&[f64]], labels: &[&str]) -> &mut Self {
        let box_groups: Vec<BoxGroupData> = groups
            .iter()
            .enumerate()
            .map(|(i, vals)| BoxGroupData {
                label: labels.get(i).map(|s| (*s).to_string()),
                values: vals.to_vec(),
            })
            .collect();
        self.boxplot(box_groups, None)
    }

    /// Add a violin distribution series from pre-built [`ViolinGroupData`] groups.
    ///
    /// # Arguments
    /// - `groups`: Vector of labeled sample distributions ([`ViolinGroupData`]).
    /// - `label`: Optional legend label for the violin series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ViolinGroupData, subplots};
    ///
    /// let groups = vec![
    ///     ViolinGroupData { label: Some("Baseline".into()), values: vec![2.1, 2.5, 2.8, 3.0, 3.4, 3.7] },
    ///     ViolinGroupData { label: Some("Post".into()), values: vec![3.6, 4.1, 4.5, 4.8, 5.2, 5.6] },
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).violin(groups, None);
    /// ```
    pub fn violin(&mut self, groups: Vec<ViolinGroupData>, label: Option<&str>) -> &mut Self {
        self.violin_with_side(groups, plotato_core::ViolinSide::Both, label)
    }

    /// Add a violin distribution series drawing either both halves or a single half (`Low` / `High`).
    ///
    /// # Arguments
    /// - `groups`: Vector of labeled sample distributions ([`ViolinGroupData`]).
    /// - `side`: Half-violin selection ([`plotato_core::ViolinSide::Both`], `Low`, or `High`).
    /// - `label`: Optional legend label for the violin series.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ViolinGroupData, ViolinSide, subplots};
    ///
    /// let groups = vec![ViolinGroupData { label: Some("Cohort".into()), values: vec![1.2, 1.8, 2.1, 2.4, 2.9] }];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).violin_with_side(groups, ViolinSide::High, Some("Upper Half"));
    /// ```
    pub fn violin_with_side(
        &mut self,
        groups: Vec<ViolinGroupData>,
        side: plotato_core::ViolinSide,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let zorder = ax.series.len() as i32;
        let positions: Vec<f64> = (1..=groups.len()).map(|i| i as f64).collect();
        ax.series.push(SeriesSpec::ViolinPlot {
            groups,
            positions,
            width: 0.7,
            horizontal: false,
            side,
            show_box: true,
            show_median: true,
            color,
            edgecolor: theme.axes_edgecolor,
            alpha: 0.75,
            label: label.map(ToString::to_string),
            zorder,
        });
        self
    }

    /// Convenience helper adding a violin plot from raw sample slices and corresponding group `labels`.
    ///
    /// # Arguments
    /// - `groups`: Slice of per-group sample observation slices.
    /// - `labels`: Categorical tick labels corresponding to `groups`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let a = [0.8, 1.1, 1.4, 1.6, 1.9, 2.2];
    /// let b = [2.1, 2.5, 2.9, 3.1, 3.4, 3.8];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).violin_values(&[&a, &b], &["Group A", "Group B"]);
    /// ```
    pub fn violin_values(&mut self, groups: &[&[f64]], labels: &[&str]) -> &mut Self {
        let violin_groups: Vec<ViolinGroupData> = groups
            .iter()
            .enumerate()
            .map(|(i, vals)| ViolinGroupData {
                label: labels.get(i).map(|s| (*s).to_string()),
                values: vals.to_vec(),
            })
            .collect();
        self.violin(violin_groups, None)
    }

    /// Add a 2D line contour series over grid `(x, y)` and row-major `z` (`nrows * ncols`).
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates of length `ncols`.
    /// - `y`: Vertical grid coordinates of length `nrows`.
    /// - `z`: Row-major `nrows * ncols` scalar field values.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `levels`: Ascending contour iso-values to extract.
    /// - `cmap`: Colormap name used to stroke contour levels.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let y: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let mut z = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         z.push((-(xv * xv + yv * yv) / 2.0).exp());
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).contour(&x, &y, &z, 4, 4, &[0.2, 0.4, 0.6, 0.8], "Viridis");
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn contour(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        levels: impl AsRef<[f64]>,
        cmap: &str,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Contour {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            levels: levels.as_ref().to_vec(),
            filled: false,
            extend: ColorbarExtend::Neither,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            linewidth: theme.line_width,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a filled 2D contour (`contourf`) series over grid `(x, y)` and row-major `z` (`nrows * ncols`)
    /// with out-of-range extension mode `extend`.
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates of length `ncols`.
    /// - `y`: Vertical grid coordinates of length `nrows`.
    /// - `z`: Row-major `nrows * ncols` scalar field values.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `levels`: Ascending contour band thresholds.
    /// - `cmap`: Colormap name filling each level band.
    /// - `extend`: Out-of-range fill policy ([`ColorbarExtend`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{ColorbarExtend, subplots};
    ///
    /// let x: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let y: [f64; 4] = [-2.0, -0.5, 0.5, 2.0];
    /// let mut z = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         z.push((-(xv * xv + yv * yv) / 2.0).exp());
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).contourf(&x, &y, &z, 4, 4, &[0.1, 0.3, 0.5, 0.7, 0.9], "IceFire", ColorbarExtend::Both);
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn contourf(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        levels: impl AsRef<[f64]>,
        cmap: &str,
        extend: ColorbarExtend,
    ) -> &mut Self {
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Contour {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            levels: levels.as_ref().to_vec(),
            filled: true,
            extend,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            linewidth: 0.0,
            linestyles: None,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a 2D heatmap (`nrows * ncols` row-major values) rendered with colormap `cmap`.
    ///
    /// # Arguments
    /// - `z`: Row-major `nrows * ncols` scalar grid values.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `cmap`: Colormap name (e.g. `"Viridis"`, `"Magma"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let matrix = [0.95, 0.42, 0.15, 0.42, 0.98, 0.55, 0.15, 0.55, 0.92];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).heatmap(&matrix, 3, 3, "Viridis").title("Correlation Matrix");
    /// ```
    pub fn heatmap(
        &mut self,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: impl Into<String>,
    ) -> &mut Self {
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data: z.as_ref().to_vec(),
            nrows,
            ncols,
            extent: None,
            colormap: cmap.into(),
            vmin: None,
            vmax: None,
            origin_lower: false,
            interpolation: Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder,
        });
        self
    }

    /// Add a validated 2D heatmap (`nrows * ncols` row-major values) with full control over
    /// colormap, data limits, spatial `extent`, origin orientation, and `interpolation`.
    ///
    /// # Arguments
    /// - `z`: Row-major `nrows * ncols` scalar values.
    /// - `nrows`: Number of matrix rows.
    /// - `ncols`: Number of matrix columns.
    /// - `cmap`: Colormap name validated against built-in and custom colormaps.
    /// - `vmin`: Optional lower scalar bound for color normalization.
    /// - `vmax`: Optional upper scalar bound for color normalization.
    /// - `extent`: Optional spatial bounds `[xmin, xmax, ymin, ymax]`.
    /// - `origin_lower`: When `true`, row `0` sits at `ymin` instead of `ymax`.
    /// - `interpolation`: Resampling mode ([`Interpolation::Nearest`] or `Bilinear`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Interpolation, subplots};
    ///
    /// let grid = [0.2, 0.5, 0.8, 0.4, 0.9, 0.6];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .heatmap_with(&grid, 2, 3, "Magma", Some(0.0), Some(1.0), Some([0.0, 3.0, 0.0, 2.0]), true, Interpolation::Bilinear)
    ///     .unwrap();
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn heatmap_with(
        &mut self,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: &str,
        vmin: Option<f64>,
        vmax: Option<f64>,
        extent: Option<[f64; 4]>,
        origin_lower: bool,
        interpolation: Interpolation,
    ) -> Result<&mut Self, PlotatoError> {
        let data = z.as_ref();
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            CoreError::InvalidSpec(format!(
                "heatmap_with: nrows * ncols ({nrows} x {ncols}) overflows"
            ))
        })?;
        if data.len() != expected {
            return Err(CoreError::DataLengthMismatch(format!(
                "heatmap_with: z.len() ({}) != nrows * ncols ({expected})",
                data.len()
            ))
            .into());
        }
        self.spec.validate_colormap(cmap)?;
        let ax = self.spec_mut();
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Image {
            data: data.to_vec(),
            nrows,
            ncols,
            extent,
            colormap: cmap.to_string(),
            vmin,
            vmax,
            origin_lower,
            interpolation,
            alpha: 1.0,
            label: None,
            zorder,
        });
        Ok(self)
    }

    /// Add a 3D line series, automatically enabling [`AxesProjection::ThreeD`] if still 2D.
    ///
    /// # Arguments
    /// - `x`: X-coordinates along the 3D curve.
    /// - `y`: Y-coordinates along the 3D curve matching `x.len()`.
    /// - `z`: Z-coordinates along the 3D curve matching `x.len()`.
    /// - `label`: Optional legend label for this 3D line.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let t: Vec<f64> = (0..60).map(|i| i as f64 * 0.15).collect();
    /// let x: Vec<f64> = t.iter().map(|v| v.cos()).collect();
    /// let y: Vec<f64> = t.iter().map(|v| v.sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot3d(&x, &y, &t, Some("Helix"));
    /// ```
    pub fn plot3d(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.ensure_3d_projection();
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        ax.series.push(SeriesSpec::Line3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            color,
            linewidth: theme.line_width,
            alpha: 1.0,
            label: label.map(ToString::to_string),
        });
        self
    }

    /// Add a 3D scatter series, automatically enabling [`AxesProjection::ThreeD`] if still 2D.
    ///
    /// # Arguments
    /// - `x`: 3D point x-coordinates.
    /// - `y`: 3D point y-coordinates matching `x.len()`.
    /// - `z`: 3D point z-coordinates matching `x.len()`.
    /// - `label`: Optional legend label for this 3D scatter cloud.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .scatter3d(&[0.2, 1.4, -0.8, 0.9], &[0.5, -0.3, 1.2, 0.7], &[1.1, 2.3, 0.4, 1.9], Some("Atoms"))
    ///     .title("3D Atomic Coordinates");
    /// ```
    pub fn scatter3d(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.ensure_3d_projection();
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        let area = theme.marker_size * theme.marker_size;
        ax.series.push(SeriesSpec::Scatter3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            sizes: vec![area],
            color,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: label.map(ToString::to_string),
        });
        self
    }

    /// Add a 3D surface series over grid `(x, y)` and row-major `z` (`nrows * ncols`),
    /// automatically enabling [`AxesProjection::ThreeD`] if still 2D.
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `z`: Row-major `nrows * ncols` surface elevations.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cmap`: Colormap name shading surface height.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let xs: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
    /// let ys: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
    /// let mut zs = Vec::with_capacity(16);
    /// for &y in &ys {
    ///     for &x in &xs {
    ///         zs.push((-(x * x + y * y)).exp());
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).surface3d(&xs, &ys, &zs, 4, 4, "Viridis");
    /// ```
    pub fn surface3d(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: &str,
    ) -> &mut Self {
        self.ensure_3d_projection();
        self.spec_mut().series.push(SeriesSpec::Surface3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: None,
        });
        self
    }

    /// Add a 3D surface series with explicit pre-shaded per-vertex colors (`nrows * ncols`).
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `z`: Row-major `nrows * ncols` surface elevations.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cmap`: Fallback colormap name recorded in metadata.
    /// - `vertex_colors`: Pre-shaded RGBA [`Color`] for every vertex (`nrows * ncols`).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, subplots};
    ///
    /// let xs = [-1.0, 0.0, 1.0];
    /// let ys = [-1.0, 0.0, 1.0];
    /// let zs = [0.1, 0.4, 0.1, 0.4, 0.9, 0.4, 0.1, 0.4, 0.1];
    /// let cols = vec![Color::from_rgba8(64, 145, 198, 255); 9];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).surface3d_colored(&xs, &ys, &zs, 3, 3, "Viridis", cols).unwrap();
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn surface3d_colored(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        z: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cmap: &str,
        vertex_colors: Vec<Color>,
    ) -> Result<&mut Self, PlotatoError> {
        let expected = nrows.checked_mul(ncols).ok_or_else(|| {
            CoreError::InvalidSpec(format!("surface3d_colored: {nrows}x{ncols} overflows"))
        })?;
        if vertex_colors.len() != expected {
            return Err(CoreError::DataLengthMismatch(format!(
                "surface3d_colored: vertex_colors length ({}) != nrows*ncols ({expected})",
                vertex_colors.len()
            ))
            .into());
        }
        self.ensure_3d_projection();
        self.spec_mut().series.push(SeriesSpec::Surface3D {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            z: z.as_ref().to_vec(),
            nrows,
            ncols,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            wireframe: false,
            alpha: 1.0,
            label: None,
            vertex_colors: Some(vertex_colors),
        });
        Ok(self)
    }

    /// Add a histogram series with `bins` equal-width bins.
    ///
    /// # Arguments
    /// - `values`: Raw numeric observations to bin.
    /// - `bins`: Number of equal-width bins (`>= 1`).
    /// - `label`: Optional legend label for the histogram.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let samples = [12.1, 12.8, 13.0, 13.4, 13.7, 14.2, 14.5, 15.1, 13.6, 13.2];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).histogram(&samples, 6, Some("Residuals"));
    /// ```
    pub fn histogram(
        &mut self,
        values: impl AsRef<[f64]>,
        bins: usize,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut()
            .add_histogram(values.as_ref().to_vec(), bins, label, &theme);
        self
    }

    /// Add a shaded region between `y1` and `y2`.
    ///
    /// # Arguments
    /// - `x`: Shared horizontal coordinates.
    /// - `y1`: Lower (or first) bounding curve matching `x.len()`.
    /// - `y2`: Upper (or second) bounding curve matching `x.len()`.
    /// - `label`: Optional legend label for the shaded band.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x = [0.0, 1.0, 2.0, 3.0, 4.0];
    /// let lo = [0.8, 1.3, 1.6, 1.4, 1.0];
    /// let hi = [1.2, 1.9, 2.2, 2.0, 1.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).fill_between(&x, &lo, &hi, Some("95% CI"));
    /// ```
    pub fn fill_between(
        &mut self,
        x: impl AsRef<[f64]>,
        y1: impl AsRef<[f64]>,
        y2: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().add_fill_between(
            x.as_ref().to_vec(),
            y1.as_ref().to_vec(),
            y2.as_ref().to_vec(),
            label,
            &theme,
        );
        self
    }

    /// Append a fully customized [`SeriesSpec`] directly to this axes.
    ///
    /// # Arguments
    /// - `series`: Complete [`SeriesSpec`] variant to append to this subplot.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Color, SeriesSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).add_series(SeriesSpec::Stem {
    ///     x: vec![0.0, 0.5, 1.0, 1.5],
    ///     y: vec![1.0, -0.6, 0.35, -0.2],
    ///     baseline: 0.0,
    ///     line_color: Color::from_rgba8(37, 99, 235, 255),
    ///     marker_color: Color::from_rgba8(37, 99, 235, 255),
    ///     linewidth: 1.2,
    ///     markersize: 5.0,
    ///     alpha: 1.0,
    ///     label: Some("Impulse".into()),
    ///     zorder: 0,
    /// });
    /// ```
    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.spec_mut().add_series(series);
        self
    }

    // ── `chrono` DateTime Convenience Overloads ──────────────────────────────

    /// Plot a time-series line against [`chrono::NaiveDate`] values (UTC midnight),
    /// automatically setting the x-axis scale to [`ScaleKind::DateTime`].
    ///
    /// # Arguments
    /// - `dates`: Slice of calendar [`chrono::NaiveDate`] points.
    /// - `y`: Vertical time-series values matching `dates.len()`.
    /// - `label`: Optional legend label for the time series.
    ///
    /// # Examples
    /// ```
    /// use plotato::chrono::NaiveDate;
    /// use plotato::subplots;
    ///
    /// let dates = [
    ///     NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
    ///     NaiveDate::from_ymd_opt(2025, 2, 1).unwrap(),
    ///     NaiveDate::from_ymd_opt(2025, 3, 1).unwrap(),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot_dates(&dates, &[418.2, 420.5, 422.1], Some("CO2 (ppm)"));
    /// ```
    pub fn plot_dates(
        &mut self,
        dates: &[chrono::NaiveDate],
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let xs: Vec<f64> = dates.iter().copied().map(naive_date_to_unix_secs).collect();
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.plot(&xs, y, label)
    }

    /// Plot a time-series line against [`chrono::DateTime`] values in any timezone `Tz`,
    /// automatically setting the x-axis scale to [`ScaleKind::DateTime`].
    ///
    /// # Arguments
    /// - `times`: Slice of timezone-aware [`chrono::DateTime`] timestamps.
    /// - `y`: Vertical time-series values matching `times.len()`.
    /// - `label`: Optional legend label for the time series.
    ///
    /// # Examples
    /// ```
    /// use plotato::chrono::{TimeZone, Utc};
    /// use plotato::subplots;
    ///
    /// let times = [
    ///     Utc.with_ymd_and_hms(2025, 6, 1, 0, 0, 0).unwrap(),
    ///     Utc.with_ymd_and_hms(2025, 6, 1, 6, 0, 0).unwrap(),
    ///     Utc.with_ymd_and_hms(2025, 6, 1, 12, 0, 0).unwrap(),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot_datetimes(&times, &[14.2, 18.6, 23.4], Some("Temp (C)"));
    /// ```
    pub fn plot_datetimes<Tz: chrono::TimeZone>(
        &mut self,
        times: &[chrono::DateTime<Tz>],
        y: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        let xs: Vec<f64> = times.iter().map(datetime_to_unix_secs).collect();
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.plot(&xs, y, label)
    }

    /// Set x-axis limits from [`chrono::NaiveDate`] bounds (UTC midnight) and enable
    /// [`ScaleKind::DateTime`] on the x-axis.
    ///
    /// # Arguments
    /// - `start`: Lower calendar date bound.
    /// - `end`: Upper calendar date bound.
    ///
    /// # Examples
    /// ```
    /// use plotato::chrono::NaiveDate;
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).xlim_dates(
    ///     NaiveDate::from_ymd_opt(2025, 1, 1).unwrap(),
    ///     NaiveDate::from_ymd_opt(2025, 12, 31).unwrap(),
    /// );
    /// ```
    pub fn xlim_dates(&mut self, start: chrono::NaiveDate, end: chrono::NaiveDate) -> &mut Self {
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.xlim(naive_date_to_unix_secs(start), naive_date_to_unix_secs(end))
    }

    /// Configure the x-axis tick formatter as [`FormatterSpec::DateTime`] using `chrono`
    /// `strftime` syntax (e.g. `"%Y-%m-%d"`, `"%H:%M"`) and a UTC offset in seconds.
    ///
    /// # Arguments
    /// - `fmt`: `strftime` date/time format pattern (empty string selects automatic precision).
    /// - `tz_offset_secs`: Fixed UTC offset in seconds (`0` for UTC).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xdate_format("%Y-%m-%d", 0)
    ///     .xlabel("Observation Date ($t$)");
    /// ```
    pub fn xdate_format(&mut self, fmt: impl Into<String>, tz_offset_secs: i32) -> &mut Self {
        let fmt = fmt.into();
        self.spec_mut().config.x_formatter = Some(FormatterSpec::DateTime {
            format: if fmt.is_empty() { None } else { Some(fmt) },
            tz_offset_secs,
        });
        self
    }

    // ── Formatting, Ticks, Spines & Annotations ──────────────────────────────

    /// Set the subplot title displayed above the axes.
    ///
    /// # Arguments
    /// - `title`: Title text string.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .title("Phase Space Portrait")
    ///     .xlabel("Position ($q$, m)");
    /// ```
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        self.spec_mut().set_title(title);
        self
    }

    /// Set the horizontal x-axis label.
    ///
    /// # Arguments
    /// - `xlabel`: X-axis label text (e.g. `"Time ($t$, s)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlabel("Time ($t$, s)")
    ///     .ylabel("Displacement ($x$, mm)");
    /// ```
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_xlabel(xlabel);
        self
    }

    /// Set the vertical y-axis label.
    ///
    /// # Arguments
    /// - `ylabel`: Y-axis label text (e.g. `"Potential ($V$, mV)"`).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylabel("Potential ($V$, mV)")
    ///     .xlabel("Time ($t$, ms)");
    /// ```
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_ylabel(ylabel);
        self
    }

    /// Set explicit horizontal data limits `(lo, hi)`.
    ///
    /// # Arguments
    /// - `lo`: Lower x-axis limit in data units.
    /// - `hi`: Upper x-axis limit in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlim(0.0, 10.0)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_xlim(lo, hi);
        self
    }

    /// Set explicit vertical data limits `(lo, hi)`.
    ///
    /// # Arguments
    /// - `lo`: Lower y-axis limit in data units.
    /// - `hi`: Upper y-axis limit in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylim(-1.5, 1.5)
    ///     .ylabel("Normalized Amplitude ($A$)");
    /// ```
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_ylim(lo, hi);
        self
    }

    /// Set Tufte-style X spine clipping bounds `(lo, hi)` without altering data `xlim`.
    ///
    /// # Arguments
    /// - `lo`: Lower drawn x-spine bound in data units.
    /// - `hi`: Upper drawn x-spine bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlim(0.0, 12.0)
    ///     .xbounds(2.0, 10.0);
    /// ```
    pub fn xbounds(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().config.x_bounds = Some((lo, hi));
        self
    }

    /// Set Tufte-style Y spine clipping bounds `(lo, hi)` without altering data `ylim`.
    ///
    /// # Arguments
    /// - `lo`: Lower drawn y-spine bound in data units.
    /// - `hi`: Upper drawn y-spine bound in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylim(0.0, 100.0)
    ///     .ybounds(10.0, 90.0);
    /// ```
    pub fn ybounds(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().config.y_bounds = Some((lo, hi));
        self
    }

    /// Enable or disable 1D in-bounds auto-scaling when one axis has explicit limits.
    ///
    /// # Arguments
    /// - `enabled`: `true` to compute auto bounds strictly from in-bounds data points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlim(2.0, 5.0)
    ///     .inbounds(true);
    /// ```
    pub fn inbounds(&mut self, enabled: bool) -> &mut Self {
        self.spec_mut().config.inbounds = enabled;
        self
    }

    /// Set the x-axis scale (e.g. `ScaleKind::Linear`, `ScaleKind::Log { base: 10.0 }`).
    ///
    /// # Arguments
    /// - `scale`: Coordinate [`ScaleKind`] applied to the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xscale(ScaleKind::Log { base: 10.0 })
    ///     .xlabel("Frequency ($f$, Hz)");
    /// ```
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.xscale = scale;
        self
    }

    /// Set the y-axis scale.
    ///
    /// # Arguments
    /// - `scale`: Coordinate [`ScaleKind`] applied to the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{ScaleKind, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yscale(ScaleKind::Log { base: 10.0 })
    ///     .ylabel("Power Spectral Density ($S$)");
    /// ```
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.yscale = scale;
        self
    }

    /// Set a declarative tick locator on the x-axis.
    ///
    /// # Arguments
    /// - `loc`: Major tick placement [`LocatorSpec`] for the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LocatorSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlocator(LocatorSpec::Multiple { base: 2.0, offset: 0.0 })
    ///     .xlabel("Distance ($x$, m)");
    /// ```
    pub fn xlocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.spec_mut().config.x_locator = Some(loc);
        self
    }

    /// Set a declarative tick locator on the y-axis.
    ///
    /// # Arguments
    /// - `loc`: Major tick placement [`LocatorSpec`] for the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LocatorSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylocator(LocatorSpec::MaxN { nbins: 5 })
    ///     .ylabel("Conductance ($G$, mS)");
    /// ```
    pub fn ylocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.spec_mut().config.y_locator = Some(loc);
        self
    }

    /// Set a declarative tick formatter on the x-axis.
    ///
    /// # Arguments
    /// - `fmt`: Tick label [`FormatterSpec`] for the horizontal axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{FormatterSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xformatter(FormatterSpec::SigFig { sigfig: 3, base: 1.0, zerotrim: true })
    ///     .xlabel("Wavelength ($\\lambda$, nm)");
    /// ```
    pub fn xformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.spec_mut().config.x_formatter = Some(fmt);
        self
    }

    /// Set a declarative tick formatter on the y-axis.
    ///
    /// # Arguments
    /// - `fmt`: Tick label [`FormatterSpec`] for the vertical axis.
    ///
    /// # Examples
    /// ```
    /// use plotato::{FormatterSpec, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yformatter(FormatterSpec::Percent { xmax: 1.0, decimals: Some(0), symbol: "%".into() })
    ///     .ylabel("Efficiency ($\\eta$)");
    /// ```
    pub fn yformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.spec_mut().config.y_formatter = Some(fmt);
        self
    }

    /// Set explicit major tick positions on the x-axis.
    ///
    /// # Arguments
    /// - `ticks`: Horizontal tick locations in data coordinates.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xticks([0.0, 2.5, 5.0, 7.5, 10.0])
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn xticks(&mut self, ticks: impl Into<Vec<f64>>) -> &mut Self {
        self.spec_mut().config.xticks = Some(ticks.into());
        self
    }

    /// Set explicit major tick positions on the y-axis.
    ///
    /// # Arguments
    /// - `ticks`: Vertical tick locations in data coordinates.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ///     .ylabel("Probability ($P$)");
    /// ```
    pub fn yticks(&mut self, ticks: impl Into<Vec<f64>>) -> &mut Self {
        self.spec_mut().config.yticks = Some(ticks.into());
        self
    }

    /// Set explicit major tick labels on the x-axis.
    ///
    /// # Arguments
    /// - `labels`: Tick label strings matching `xticks`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xticks([0.0, 1.0, 2.0])
    ///     .xticklabels(["WT", "Het", "KO"]);
    /// ```
    pub fn xticklabels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec_mut().config.xticklabels = Some(labels.into_iter().map(Into::into).collect());
        self
    }

    /// Set explicit major tick labels on the y-axis.
    ///
    /// # Arguments
    /// - `labels`: Tick label strings matching `yticks`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .yticks([0.0, 0.5, 1.0])
    ///     .yticklabels(["Low", "Mid", "High"]);
    /// ```
    pub fn yticklabels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec_mut().config.yticklabels = Some(labels.into_iter().map(Into::into).collect());
        self
    }

    /// Invert the x-axis direction (high values on the left).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .xlabel("Chemical Shift ($\\delta$, ppm)")
    ///     .invert_x();
    /// ```
    pub fn invert_x(&mut self) -> &mut Self {
        self.spec_mut().config.invert_x = true;
        self
    }

    /// Invert the y-axis direction (high values at the bottom).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ylabel("Ocean Depth ($z$, m)")
    ///     .invert_y();
    /// ```
    pub fn invert_y(&mut self) -> &mut Self {
        self.spec_mut().config.invert_y = true;
        self
    }

    /// Set a fixed data aspect ratio (`dy / dx`, e.g. `1.0` for equal aspect).
    ///
    /// # Arguments
    /// - `ratio`: Target vertical-to-horizontal pixel-per-data-unit ratio.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .aspect(1.0)
    ///     .xlabel("Easting ($x$, km)");
    /// ```
    pub fn aspect(&mut self, ratio: f64) -> &mut Self {
        self.spec_mut().config.aspect = Some(ratio);
        self
    }

    /// Set explicit visibility for the top, right, bottom, and left axes spines.
    ///
    /// # Arguments
    /// - `top`: Whether to draw the top spine.
    /// - `right`: Whether to draw the right spine.
    /// - `bottom`: Whether to draw the bottom spine.
    /// - `left`: Whether to draw the left spine.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .spines(false, false, true, true)
    ///     .grid(true);
    /// ```
    pub fn spines(&mut self, top: bool, right: bool, bottom: bool, left: bool) -> &mut Self {
        self.spec_mut().config.spines = Some(SpineVisibility {
            top,
            right,
            bottom,
            left,
        });
        self
    }

    /// Toggle major grid lines on both x and y axes.
    ///
    /// # Arguments
    /// - `visible`: `true` to enable major gridlines, `false` to hide them.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .grid(true)
    ///     .xlabel("Time ($t$, s)");
    /// ```
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        let ax = self.spec_mut();
        ax.config.grid_x = Some(visible);
        ax.config.grid_y = Some(visible);
        self
    }

    /// Place a text annotation at data coordinates `(x, y)`.
    ///
    /// # Arguments
    /// - `x`: Horizontal anchor coordinate in data units.
    /// - `y`: Vertical anchor coordinate in data units.
    /// - `text`: Annotation text string.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .text(2.4, 0.92, "Resonance Peak ($f_0$)")
    ///     .xlim(0.0, 5.0);
    /// ```
    pub fn text(&mut self, x: f64, y: f64, text: impl Into<String>) -> &mut Self {
        self.spec_mut().annotations.push(AnnotationSpec {
            text: text.into(),
            x,
            y,
            color: None,
            font_size: None,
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
            clip_on: None,
        });
        self
    }

    /// Place an arrow annotation pointing to `xy` with label `text` positioned at `xytext`.
    ///
    /// # Arguments
    /// - `text`: Callout label text rendered at `xytext`.
    /// - `xy`: Arrow tip target coordinate `(x, y)` in data units.
    /// - `xytext`: Label origin coordinate `(x, y)` in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .annotate("Phase Transition", (3.2, 0.85), (4.5, 1.15))
    ///     .xlim(0.0, 6.0);
    /// ```
    pub fn annotate(
        &mut self,
        text: impl Into<String>,
        xy: (f64, f64),
        xytext: (f64, f64),
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        self.spec_mut().patches.push(PatchSpec::Arrow {
            x: xy.0,
            y: xy.1,
            xytext: [xytext.0, xytext.1],
            text: Some(text.into()),
            color: theme.axes_edgecolor,
            linewidth: theme.line_width,
            head_length: 6.0,
            head_width: 4.0,
            font_size: None,
            clip_text: None,
            clip_ha: None,
            clip_va: None,
            clip_pad_pt: None,
            zorder: None,
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
        });
        self
    }

    /// Draw a horizontal reference line across the subplot at data coordinate `y`.
    ///
    /// # Arguments
    /// - `y`: Vertical data coordinate of the horizontal line.
    /// - `color`: Optional hex or named color string (`None` inherits theme foreground).
    /// - `linewidth`: Stroke width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .axhline(0.0, Some("#64748b"), 0.9)
    ///     .ylabel("Residual ($r$)");
    /// ```
    pub fn axhline(&mut self, y: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        let col = self.resolve_optional_color(color);
        self.spec_mut().patches.push(PatchSpec::HLine {
            y,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: col,
            linewidth,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
        });
        self
    }

    /// Draw a vertical reference line across the subplot at data coordinate `x`.
    ///
    /// # Arguments
    /// - `x`: Horizontal data coordinate of the vertical line.
    /// - `color`: Optional hex or named color string (`None` inherits theme foreground).
    /// - `linewidth`: Stroke width in typographic points.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .axvline(1.0, Some("#dc2626"), 1.0)
    ///     .xlabel("Critical Parameter ($\\lambda$)");
    /// ```
    pub fn axvline(&mut self, x: f64, color: Option<&str>, linewidth: f64) -> &mut Self {
        let col = self.resolve_optional_color(color);
        self.spec_mut().patches.push(PatchSpec::VLine {
            x,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: col,
            linewidth,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
        });
        self
    }

    /// Attach an automatic legend for this subplot at `loc`.
    ///
    /// # Arguments
    /// - `loc`: Placement [`LegendLocation`] inside or outside this subplot.
    ///
    /// # Examples
    /// ```
    /// use plotato::{LegendLocation, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .plot(&[0.0, 2.0, 4.0], &[1.0, 0.5, 0.25], Some("Decay"))
    ///     .legend(LegendLocation::UpperRight);
    /// ```
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        let id = self.axes_id;
        self.spec.add_legend(GuideTarget::Axes(id), loc, None, None);
        self
    }

    /// Attach a colorbar to this subplot on `side`.
    ///
    /// # Arguments
    /// - `side`: Axes edge (`Top`, `Bottom`, `Left`, or `Right`) where the colorbar attaches.
    /// - `cmap`: Colormap name matching the colormapped series.
    /// - `vmin`: Minimum scalar value on the colorbar.
    /// - `vmax`: Maximum scalar value on the colorbar.
    /// - `label`: Optional physical quantity label alongside the colorbar.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .heatmap(&[0.1, 0.6, 0.4, 0.9], 2, 2, "Viridis")
    ///     .colorbar(Side::Right, "Viridis", 0.0, 1.0, Some("Flux ($F$)"));
    /// ```
    pub fn colorbar(
        &mut self,
        side: Side,
        cmap: impl Into<String>,
        vmin: f64,
        vmax: f64,
        label: Option<&str>,
    ) -> &mut Self {
        let id = self.axes_id;
        self.spec
            .add_colorbar(GuideTarget::Axes(id), side, cmap, vmin, vmax, label);
        self
    }

    // ── Specialized Scientific & Statistical Plots ───────────────────────────

    /// Configure this subplot as a native ternary simplex diagram using `cfg`.
    ///
    /// # Arguments
    /// - `cfg`: Vertex labels, scale, and grid styling [`TernaryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .title("Fe-Cr-Ni Phase Diagram");
    /// ```
    pub fn ternary(&mut self, cfg: TernaryConfig) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_ternary_frame(self.spec_mut(), &cfg, dark);
        self
    }

    /// Project barycentric `(t, l, r)` samples onto the equilateral simplex and plot as scatter points.
    ///
    /// # Arguments
    /// - `t`: Top-vertex component weights.
    /// - `l`: Lower-left-vertex component weights matching `t.len()`.
    /// - `r`: Lower-right-vertex component weights matching `t.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .ternary_scatter(&[0.6, 0.3], &[0.2, 0.5], &[0.2, 0.2]);
    /// ```
    pub fn ternary_scatter(
        &mut self,
        t: impl AsRef<[f64]>,
        l: impl AsRef<[f64]>,
        r: impl AsRef<[f64]>,
    ) -> &mut Self {
        let (x, y) = barycentric_to_cartesian_slice(t.as_ref(), l.as_ref(), r.as_ref(), None);
        self.scatter(&x, &y, None)
    }

    /// Project barycentric `(t, l, r)` coordinates onto the equilateral simplex and plot as a line.
    ///
    /// # Arguments
    /// - `t`: Top-vertex component weights along the trajectory.
    /// - `l`: Lower-left-vertex component weights matching `t.len()`.
    /// - `r`: Lower-right-vertex component weights matching `t.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::{TernaryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .ternary(TernaryConfig::default())
    ///     .ternary_plot(&[0.8, 0.5, 0.2], &[0.1, 0.3, 0.5], &[0.1, 0.2, 0.3]);
    /// ```
    pub fn ternary_plot(
        &mut self,
        t: impl AsRef<[f64]>,
        l: impl AsRef<[f64]>,
        r: impl AsRef<[f64]>,
    ) -> &mut Self {
        let (x, y) = barycentric_to_cartesian_slice(t.as_ref(), l.as_ref(), r.as_ref(), None);
        self.plot(&x, &y, None)
    }

    /// Draw a structured rounded callout card with `title` and `body` at `(x, y, w, h)`.
    ///
    /// # Arguments
    /// - `x`: Left coordinate of the card in data units.
    /// - `y`: Bottom coordinate of the card in data units.
    /// - `w`: Card width in data units.
    /// - `h`: Card height in data units.
    /// - `title`: Bold card header string.
    /// - `body`: Body text rendered inside the card.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .card(0.1, 0.5, 0.35, 0.3, "Fit Summary", "R^2 = 0.994")
    ///     .title("Calibration Summary");
    /// ```
    pub fn card(
        &mut self,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        title: impl Into<String>,
        body: impl Into<String>,
    ) -> &mut Self {
        let mut spec = CardSpec::new(x, y, w, h);
        let t = title.into();
        let b = body.into();
        if !t.is_empty() {
            spec.title = Some(t);
        }
        if !b.is_empty() {
            spec.body = Some(b);
        }
        self.card_spec(spec)
    }

    /// Draw a fully customized [`CardSpec`] callout card natively on this subplot.
    ///
    /// # Arguments
    /// - `card`: Complete [`CardSpec`] geometry, colors, and typography.
    ///
    /// # Examples
    /// ```
    /// use plotato::{CardSpec, subplots};
    ///
    /// let mut card = CardSpec::new(0.1, 0.5, 0.4, 0.3);
    /// card.title = Some("Telemetry".into());
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).card_spec(card);
    /// ```
    pub fn card_spec(&mut self, card: CardSpec) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_card(self.spec_mut(), &card, dark);
        self
    }

    /// Draw a rounded rectangle polygon patch using the next color in the active cycle.
    ///
    /// # Arguments
    /// - `x`: Left edge in data coordinates.
    /// - `y`: Bottom edge in data coordinates.
    /// - `w`: Rectangle width in data units.
    /// - `h`: Rectangle height in data units.
    /// - `radius`: Corner fillet radius in data units.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .rounded_rect(1.0, 0.5, 2.5, 1.4, 0.15)
    ///     .xlim(0.0, 5.0);
    /// ```
    pub fn rounded_rect(&mut self, x: f64, y: f64, w: f64, h: f64, radius: f64) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let fc = ax.next_cycle_color(&theme);
        add_rounded_rect(
            ax,
            x,
            y,
            w,
            h,
            radius,
            fc,
            Some(theme.patch_edgecolor),
            theme.patch_linewidth,
            0.9,
            12,
        );
        self
    }

    /// Draw a quadratic-Bezier curved arrow from `start` to `end` with curvature `rad`.
    ///
    /// # Arguments
    /// - `start`: Starting data coordinate `(x0, y0)`.
    /// - `end`: Arrowhead tip coordinate `(x1, y1)`.
    /// - `rad`: Signed curvature factor (`0.0` = straight, positive/negative bows left/right).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .curved_arrow((0.5, 0.4), (3.5, 1.8), 0.25)
    ///     .xlim(0.0, 4.0);
    /// ```
    pub fn curved_arrow(&mut self, start: (f64, f64), end: (f64, f64), rad: f64) -> &mut Self {
        let theme = self.spec.effective_theme();
        let ax = self.spec_mut();
        let color = ax.next_cycle_color(&theme);
        add_curved_arrow(
            ax,
            start,
            end,
            rad,
            color,
            theme.line_width,
            0.0,
            0.0,
            0.95,
            24,
        );
        self
    }

    /// Add a deterministic collision-avoiding beeswarm plot for labeled sample groups.
    ///
    /// # Arguments
    /// - `groups`: Slice of `(group_label, observations)` pairs.
    /// - `cfg`: Dot radius, jitter width, and orientation [`BeeswarmConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BeeswarmConfig, subplots};
    ///
    /// let a = [4.2, 4.5, 4.6, 4.9, 5.1];
    /// let b = [5.7, 6.0, 6.1, 6.4, 6.8];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).beeswarm(&[("Control", &a), ("Drug", &b)], &BeeswarmConfig::default());
    /// ```
    pub fn beeswarm(&mut self, groups: &[(&str, &[f64])], cfg: &BeeswarmConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_beeswarm_with_theme(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped boxplot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
    ///
    /// # Arguments
    /// - `categories`: Ordered primary category labels along the category axis.
    /// - `hue_groups`: Slice of `(hue_label, samples_per_category)` dodged series.
    /// - `cfg`: Dodging width, flier display, and styling [`GroupedBoxConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GroupedBoxConfig, subplots};
    ///
    /// let a1 = [1.2, 1.5, 1.8, 2.0];
    /// let a2 = [2.1, 2.4, 2.7, 3.0];
    /// let b1 = [1.9, 2.2, 2.5, 2.8];
    /// let b2 = [3.1, 3.5, 3.8, 4.1];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).grouped_boxplot(
    ///     &["Day 1", "Day 7"],
    ///     &[("Vehicle", &[&a1, &a2]), ("Active", &[&b1, &b2])],
    ///     &GroupedBoxConfig::default(),
    /// );
    /// ```
    pub fn grouped_boxplot(
        &mut self,
        categories: &[&str],
        hue_groups: &[(&str, &[&[f64]])],
        cfg: &GroupedBoxConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_grouped_boxplot(self.spec_mut(), categories, hue_groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped violin plot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
    ///
    /// # Arguments
    /// - `categories`: Ordered primary category labels.
    /// - `hue_groups`: Slice of `(hue_label, samples_per_category)` dodged series.
    /// - `cfg`: Split-violin, quartile overlay, and styling [`GroupedViolinConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GroupedViolinConfig, subplots};
    ///
    /// let a1 = [1.2, 1.5, 1.8, 2.1, 2.4];
    /// let a2 = [2.0, 2.3, 2.6, 2.9, 3.2];
    /// let b1 = [1.8, 2.2, 2.6, 3.0, 3.4];
    /// let b2 = [3.0, 3.4, 3.8, 4.1, 4.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).grouped_violin(
    ///     &["Pre", "Post"],
    ///     &[("Placebo", &[&a1, &a2]), ("Drug", &[&b1, &b2])],
    ///     &GroupedViolinConfig::default(),
    /// );
    /// ```
    pub fn grouped_violin(
        &mut self,
        categories: &[&str],
        hue_groups: &[(&str, &[&[f64]])],
        cfg: &GroupedViolinConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_grouped_violin(self.spec_mut(), categories, hue_groups, cfg, &theme);
        self
    }

    /// Add a publication-grade raincloud plot (half-KDE cloud + compact quartile boxplot + beeswarm rain).
    ///
    /// # Arguments
    /// - `groups`: Slice of `(group_label, observations)` pairs.
    /// - `cfg`: Cloud bandwidth, box offset, and rain styling [`RaincloudConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RaincloudConfig, subplots};
    ///
    /// let g1 = [14.2, 15.1, 15.8, 16.4, 17.0, 17.6];
    /// let g2 = [18.5, 19.2, 20.1, 20.8, 21.4, 22.3];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).raincloud(&[("Baseline", &g1), ("Follow-up", &g2)], &RaincloudConfig::default());
    /// ```
    pub fn raincloud(&mut self, groups: &[(&str, &[f64])], cfg: &RaincloudConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_raincloud(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a stacked overlapping KDE ridgeline (joy) plot.
    ///
    /// # Arguments
    /// - `groups`: Slice of `(row_label, observations)` pairs stacked vertically.
    /// - `cfg`: Overlap factor, colormap, and quantile lines [`RidgelineConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RidgelineConfig, subplots};
    ///
    /// let jan = [-2.1, -0.8, 0.4, 1.2, 2.0];
    /// let apr = [8.5, 10.2, 11.4, 12.6, 14.1];
    /// let jul = [19.4, 21.2, 22.8, 24.0, 25.6];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).ridgeline(&[("Jan", &jan), ("Apr", &apr), ("Jul", &jul)], &RidgelineConfig::default());
    /// ```
    pub fn ridgeline(&mut self, groups: &[(&str, &[f64])], cfg: &RidgelineConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        let mut resolved_cfg = cfg.clone();
        if resolved_cfg.colors.is_none()
            && let Some(ref cmap_name) = resolved_cfg.colormap
            && let Ok(cm) = self.spec.resolve_colormap(cmap_name)
            && !groups.is_empty()
        {
            let n = groups.len();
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
            resolved_cfg.colors = Some(cols);
        }
        apply_ridgeline(self.spec_mut(), groups, &resolved_cfg, &theme);
        self
    }

    /// Draw a squarified treemap with default styling on this subplot.
    ///
    /// # Arguments
    /// - `labels`: Category names rendered inside each tile.
    /// - `values`: Strictly positive finite area weights matching `labels.len()`.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .treemap(&["Solar", "Wind", "Hydro", "Nuclear"], &[38.0, 29.0, 19.0, 14.0])
    ///     .title("Clean Generation Mix");
    /// ```
    ///
    /// # Panics
    /// Panics if `values` contains negative entries or no positive finite values.
    /// Use [`AxesHandle::try_treemap`] for fallible error handling.
    pub fn treemap(&mut self, labels: &[&str], values: impl AsRef<[f64]>) -> &mut Self {
        self.treemap_config(labels, values, TreemapConfig::default())
    }

    /// Draw a squarified treemap with an explicit [`TreemapConfig`].
    ///
    /// # Arguments
    /// - `labels`: Category names rendered inside each tile.
    /// - `values`: Strictly positive finite area weights matching `labels.len()`.
    /// - `cfg`: Padding, border, and label formatting [`TreemapConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TreemapConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TreemapConfig::default();
    /// fig.axes(0).treemap_config(&["Metabolism", "Signaling", "Transport"], &[44.0, 33.0, 23.0], cfg);
    /// ```
    pub fn treemap_config(
        &mut self,
        labels: &[&str],
        values: impl AsRef<[f64]>,
        cfg: TreemapConfig,
    ) -> &mut Self {
        self.try_treemap(labels, values, &cfg)
            .expect("treemap specification must be valid")
    }

    /// Fallibly draw a squarified treemap on this subplot.
    ///
    /// # Arguments
    /// - `labels`: Category names rendered inside each tile.
    /// - `values`: Positive finite area weights matching `labels.len()`.
    /// - `cfg`: Padding, border, and label formatting [`TreemapConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TreemapConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TreemapConfig::default();
    /// fig.axes(0).try_treemap(&["Alpha", "Beta", "Gamma"], &[52.0, 31.0, 17.0], &cfg).unwrap();
    /// ```
    pub fn try_treemap(
        &mut self,
        labels: &[&str],
        values: impl AsRef<[f64]>,
        cfg: &TreemapConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_treemap(self.spec_mut(), labels, values.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a layered Sankey flow diagram with default styling on this subplot.
    ///
    /// # Arguments
    /// - `flows`: Directed weighted [`SankeyFlow`] edges forming a DAG.
    ///
    /// # Examples
    /// ```
    /// use plotato::{SankeyFlow, subplots};
    ///
    /// let flows = [
    ///     SankeyFlow::new("Primary", "Electricity", 42.0),
    ///     SankeyFlow::new("Primary", "Heat", 28.0),
    ///     SankeyFlow::new("Electricity", "Industry", 26.0),
    ///     SankeyFlow::new("Electricity", "Residential", 16.0),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).sankey(&flows);
    /// ```
    ///
    /// # Panics
    /// Panics if `flows` contains negative values, cycles, or no positive edges.
    /// Use [`AxesHandle::try_sankey`] for fallible error handling.
    pub fn sankey(&mut self, flows: &[SankeyFlow]) -> &mut Self {
        self.sankey_config(flows, SankeyConfig::default())
    }

    /// Draw a layered Sankey flow diagram with an explicit [`SankeyConfig`].
    ///
    /// # Arguments
    /// - `flows`: Directed weighted [`SankeyFlow`] edges forming a DAG.
    /// - `cfg`: Node width, alignment, and ribbon opacity [`SankeyConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SankeyConfig, SankeyFlow, subplots};
    ///
    /// let flows = [SankeyFlow::new("Intake", "Absorbed", 65.0), SankeyFlow::new("Intake", "Excreted", 35.0)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).sankey_config(&flows, SankeyConfig::default());
    /// ```
    pub fn sankey_config(&mut self, flows: &[SankeyFlow], cfg: SankeyConfig) -> &mut Self {
        self.try_sankey(flows, &cfg)
            .expect("sankey specification must be valid")
    }

    /// Fallibly draw a layered Sankey flow diagram on this subplot.
    ///
    /// # Arguments
    /// - `flows`: Directed weighted [`SankeyFlow`] edges forming a DAG.
    /// - `cfg`: Node width, alignment, and ribbon opacity [`SankeyConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{SankeyConfig, SankeyFlow, subplots};
    ///
    /// let flows = [SankeyFlow::new("Source", "Sink A", 48.0), SankeyFlow::new("Source", "Sink B", 32.0)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_sankey(&flows, &SankeyConfig::default()).unwrap();
    /// ```
    pub fn try_sankey(
        &mut self,
        flows: &[SankeyFlow],
        cfg: &SankeyConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_sankey(self.spec_mut(), flows, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a curved quiver vector field (RK4 streamline arrows) with default styling.
    ///
    /// `u` and `v` are row-major slices of length `y.len() * x.len()`.
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates.
    /// - `y`: Vertical grid coordinates.
    /// - `u`: Row-major `y.len() * x.len()` horizontal velocity component.
    /// - `v`: Row-major `y.len() * x.len()` vertical velocity component.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x = [-1.5, -0.5, 0.5, 1.5];
    /// let y = [-1.5, -0.5, 0.5, 1.5];
    /// let mut u = Vec::with_capacity(16);
    /// let mut v = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         u.push(-yv);
    ///         v.push(xv);
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).curved_quiver(&x, &y, &u, &v);
    /// ```
    ///
    /// # Panics
    /// Panics if grid dimensions are invalid or mismatched.
    /// Use [`AxesHandle::try_curved_quiver`] for fallible error handling.
    pub fn curved_quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.curved_quiver_config(x, y, u, v, CurvedQuiverConfig::default())
    }

    /// Draw a curved quiver vector field with an explicit [`CurvedQuiverConfig`].
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates.
    /// - `y`: Vertical grid coordinates.
    /// - `u`: Row-major horizontal velocity field.
    /// - `v`: Row-major vertical velocity field.
    /// - `cfg`: Integration length, density, and arrowhead [`CurvedQuiverConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CurvedQuiverConfig, subplots};
    ///
    /// let x = [-1.0, 0.0, 1.0];
    /// let y = [-1.0, 0.0, 1.0];
    /// let u = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0];
    /// let v = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).curved_quiver_config(&x, &y, &u, &v, CurvedQuiverConfig::default());
    /// ```
    pub fn curved_quiver_config(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: CurvedQuiverConfig,
    ) -> &mut Self {
        self.try_curved_quiver(x, y, u, v, &cfg)
            .expect("curved_quiver specification must be valid")
    }

    /// Fallibly draw a curved quiver vector field on this subplot.
    ///
    /// # Arguments
    /// - `x`: Horizontal grid coordinates.
    /// - `y`: Vertical grid coordinates.
    /// - `u`: Row-major horizontal velocity field.
    /// - `v`: Row-major vertical velocity field.
    /// - `cfg`: Integration length, density, and arrowhead [`CurvedQuiverConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{CurvedQuiverConfig, subplots};
    ///
    /// let x = [-1.0, 0.0, 1.0];
    /// let y = [-1.0, 0.0, 1.0];
    /// let u = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0];
    /// let v = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_curved_quiver(&x, &y, &u, &v, &CurvedQuiverConfig::default()).unwrap();
    /// ```
    pub fn try_curved_quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &CurvedQuiverConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_curved_quiver(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            u.as_ref(),
            v.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a 2D or projection-aware geographic vector arrow field (`quiver`) with default styling.
    ///
    /// On Geo axes, zonal/meridional `(u, v)` components are automatically rotated into the
    /// local projected map tangent frame using Plotato's pure-Rust geodesic Jacobian.
    ///
    /// # Arguments
    /// - `x`: Arrow tail x-coordinates (or longitudes on Geo axes).
    /// - `y`: Arrow tail y-coordinates (or latitudes on Geo axes).
    /// - `u`: Horizontal (or eastward zonal) vector components.
    /// - `v`: Vertical (or northward meridional) vector components.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .quiver(&[-1.0, 0.0, 1.0], &[0.0, 0.0, 0.0], &[0.4, 0.8, 0.4], &[0.6, 0.2, -0.5])
    ///     .title("Velocity Field ($\\vec{v}$)");
    /// ```
    pub fn quiver(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.quiver_with(x, y, u, v, &QuiverConfig::default())
    }

    /// Draw a 2D or geographic `quiver` arrow field with explicit [`QuiverConfig`].
    ///
    /// # Arguments
    /// - `x`: Arrow tail x-coordinates.
    /// - `y`: Arrow tail y-coordinates.
    /// - `u`: Horizontal vector components.
    /// - `v`: Vertical vector components.
    /// - `cfg`: Scale, head geometry, color, and linewidth [`QuiverConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QuiverConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = QuiverConfig::default();
    /// fig.axes(0).quiver_with(&[-1.0, 0.0, 1.0], &[0.0, 0.5, 1.0], &[0.5, 0.7, 0.3], &[0.3, -0.4, 0.6], &cfg);
    /// ```
    pub fn quiver_with(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &QuiverConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let default_col = cfg.color.unwrap_or_else(|| {
            let idx = self.spec().series.len();
            self.spec()
                .config
                .cycle
                .as_ref()
                .unwrap_or(&theme.cycle)
                .color_at(idx)
        });
        let lw = cfg.linewidth.unwrap_or(theme.line_width);
        let ax = self.spec_mut();
        let zo = cfg.zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Quiver {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            u: u.as_ref().to_vec(),
            v: v.as_ref().to_vec(),
            color: default_col,
            scale: cfg.scale,
            linewidth: lw,
            head_length: cfg.head_length,
            head_width: cfg.head_width,
            alpha: cfg.alpha,
            label: cfg.label.clone(),
            zorder: zo,
        });
        self
    }

    /// Draw WMO meteorological wind barbs (`barbs`) with default styling.
    ///
    /// On Geo axes, `(u, v)` vectors are automatically rotated into the projected map tangent
    /// frame and Southern Hemisphere stations (`lat < 0`) automatically flip feathers to the
    /// right of the wind per WMO convention.
    ///
    /// # Arguments
    /// - `x`: Station x-coordinates (or longitudes in degrees on Geo axes).
    /// - `y`: Station y-coordinates (or latitudes in degrees on Geo axes).
    /// - `u`: Eastward zonal wind components (knots).
    /// - `v`: Northward meridional wind components (knots).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .barbs(&[-10.0, 0.0, 10.0], &[45.0, 50.0, 55.0], &[15.0, 25.0, 35.0], &[5.0, -10.0, 12.0])
    ///     .title("Synoptic Wind Field");
    /// ```
    pub fn barbs(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
    ) -> &mut Self {
        self.barbs_with(x, y, u, v, &BarbsConfig::default())
    }

    /// Draw WMO meteorological wind barbs with explicit [`BarbsConfig`] (custom increments,
    /// flip control, and speed/scalar color-mapping).
    ///
    /// # Arguments
    /// - `x`: Station x-coordinates (or longitudes).
    /// - `y`: Station y-coordinates (or latitudes).
    /// - `u`: Eastward zonal wind components.
    /// - `v`: Northward meridional wind components.
    /// - `cfg`: Staff length, WMO increments, flip policy, and colormap [`BarbsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BarbsConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = BarbsConfig::default();
    /// fig.axes(0).barbs_with(&[-5.0, 5.0], &[40.0, 48.0], &[20.0, 45.0], &[10.0, -15.0], &cfg);
    /// ```
    pub fn barbs_with(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        cfg: &BarbsConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let default_col = cfg.color.unwrap_or(theme.axes_edgecolor);
        let lw = cfg.linewidth.unwrap_or(theme.line_width);
        let ax = self.spec_mut();
        let zo = cfg.zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::Barbs {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            u: u.as_ref().to_vec(),
            v: v.as_ref().to_vec(),
            color: default_col,
            length_pt: cfg.length_pt,
            linewidth: lw,
            alpha: cfg.alpha,
            label: cfg.label.clone(),
            zorder: zo,
            increments: cfg.increments,
            flip_barb: cfg.flip_barb.clone(),
            c_values: cfg.c_values.clone(),
            colormap: cfg.colormap.clone(),
            vmin: cfg.vmin,
            vmax: cfg.vmax,
        });
        self
    }

    /// Draw continuous streamlines (`streamplot`) on Cartesian or Geo axes.
    ///
    /// On Geo axes, streamlines integrate pole-safely via spherical RK4 on the unit sphere
    /// with projected-space density spacing and seamless antimeridian/pole continuation.
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `u`: Row-major `nrows * ncols` horizontal velocity field.
    /// - `v`: Row-major `nrows * ncols` vertical velocity field.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let x = [-2.0, -0.5, 0.5, 2.0];
    /// let y = [-2.0, -0.5, 0.5, 2.0];
    /// let mut u = Vec::with_capacity(16);
    /// let mut v = Vec::with_capacity(16);
    /// for &yv in &y {
    ///     for &xv in &x {
    ///         u.push(-yv);
    ///         v.push(xv);
    ///     }
    /// }
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).streamplot(&x, &y, &u, &v, 4, 4);
    /// ```
    pub fn streamplot(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
    ) -> &mut Self {
        self.streamplot_with(x, y, u, v, nrows, ncols, &StreamPlotConfig::default())
    }

    /// Draw continuous streamlines with explicit [`StreamPlotConfig`] (density, speed color map,
    /// variable linewidth by speed or 2D field, arrowheads).
    ///
    /// # Arguments
    /// - `x`: Grid x-coordinates (length `ncols`).
    /// - `y`: Grid y-coordinates (length `nrows`).
    /// - `u`: Row-major `nrows * ncols` horizontal velocity field.
    /// - `v`: Row-major `nrows * ncols` vertical velocity field.
    /// - `nrows`: Number of grid rows.
    /// - `ncols`: Number of grid columns.
    /// - `cfg`: Density, speed colormap, variable width, and arrowhead [`StreamPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamPlotConfig, subplots};
    ///
    /// let x = [-1.5, 0.0, 1.5];
    /// let y = [-1.5, 0.0, 1.5];
    /// let u = [1.5, 1.5, 1.5, 0.0, 0.0, 0.0, -1.5, -1.5, -1.5];
    /// let v = [-1.5, 0.0, 1.5, -1.5, 0.0, 1.5, -1.5, 0.0, 1.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).streamplot_with(&x, &y, &u, &v, 3, 3, &StreamPlotConfig::default());
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn streamplot_with(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &StreamPlotConfig,
    ) -> &mut Self {
        let theme = self.spec.effective_theme();
        let lw = cfg.linewidth.unwrap_or(theme.line_width);
        let col = match (cfg.color, cfg.colormap.as_ref()) {
            (Some(c), _) => Some(c),
            (None, Some(_)) => None,
            (None, None) => Some(
                self.spec()
                    .config
                    .cycle
                    .as_ref()
                    .unwrap_or(&theme.cycle)
                    .color_at(self.spec().series.len()),
            ),
        };
        let ax = self.spec_mut();
        let zo = cfg.zorder.unwrap_or(ax.series.len() as i32);
        ax.series.push(SeriesSpec::StreamPlot {
            x: x.as_ref().to_vec(),
            y: y.as_ref().to_vec(),
            u: u.as_ref().to_vec(),
            v: v.as_ref().to_vec(),
            nrows,
            ncols,
            density: cfg.density,
            color: col,
            colormap: cfg.colormap.clone(),
            linewidth: lw,
            arrow_size: cfg.arrow_size,
            alpha: cfg.alpha,
            label: cfg.label.clone(),
            zorder: zo,
            vmin: cfg.vmin,
            vmax: cfg.vmax,
            linewidth_range: cfg.linewidth_range,
            linewidth_field: cfg.linewidth_field.clone(),
        });
        self
    }

    /// Draw pole-safe spherical RK4 streamlines on a geographic map projection.
    ///
    /// If the axes is still Cartesian, switches it to `GeoProjection::PlateCarree` first.
    ///
    /// # Arguments
    /// - `lon`: 1D longitude grid in degrees (length `ncols`).
    /// - `lat`: 1D latitude grid in degrees (length `nrows`).
    /// - `u`: Row-major `nrows * ncols` eastward zonal velocity field.
    /// - `v`: Row-major `nrows * ncols` northward meridional velocity field.
    /// - `nrows`: Number of latitude rows.
    /// - `ncols`: Number of longitude columns.
    /// - `cfg`: Streamline density, colormap, and arrowhead [`StreamPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, StreamPlotConfig, subplots};
    ///
    /// let lon = [-120.0, 0.0, 120.0];
    /// let lat = [-45.0, 0.0, 45.0];
    /// let u = [12.0; 9];
    /// let v = [3.0; 9];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).geo(GeoProjection::Robinson).geo_streamplot(&lon, &lat, &u, &v, 3, 3, &StreamPlotConfig::default());
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn geo_streamplot(
        &mut self,
        lon: impl AsRef<[f64]>,
        lat: impl AsRef<[f64]>,
        u: impl AsRef<[f64]>,
        v: impl AsRef<[f64]>,
        nrows: usize,
        ncols: usize,
        cfg: &StreamPlotConfig,
    ) -> &mut Self {
        if !matches!(self.spec().projection, AxesProjection::Geo { .. }) {
            self.geo(GeoProjection::PlateCarree);
        }
        self.streamplot_with(lon, lat, u, v, nrows, ncols, cfg)
    }

    /// Draw a differential-expression volcano plot (`log2fc` vs `-log10(pvalues)`).
    ///
    /// # Arguments
    /// - `log2fc`: Log2 fold-change effect sizes per gene/feature.
    /// - `pvalues`: Statistical p-values in `(0, 1]` matching `log2fc.len()`.
    /// - `labels`: Optional gene/feature names for annotating significant hits.
    /// - `cfg`: Fold-change threshold, significance cutoff, and styling [`VolcanoConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{VolcanoConfig, subplots};
    ///
    /// let fc = [-2.6, -0.4, 0.2, 1.9, 3.1];
    /// let pv = [1.2e-7, 0.42, 0.65, 3.0e-4, 4.5e-9];
    /// let names = ["BRCA1", "ACTB", "GAPDH", "MYC", "TP53"];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).volcano(&fc, &pv, Some(&names), &VolcanoConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if inputs have mismatched lengths or invalid thresholds.
    /// Use [`AxesHandle::try_volcano`] for fallible error handling.
    pub fn volcano(
        &mut self,
        log2fc: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &VolcanoConfig,
    ) -> &mut Self {
        self.try_volcano(log2fc, pvalues, labels, cfg)
            .expect("volcano specification must be valid")
    }

    /// Fallibly draw a differential-expression volcano plot on this subplot.
    ///
    /// # Arguments
    /// - `log2fc`: Log2 fold-change effect sizes.
    /// - `pvalues`: Statistical p-values in `(0, 1]` matching `log2fc.len()`.
    /// - `labels`: Optional feature labels for top hits.
    /// - `cfg`: Threshold and styling [`VolcanoConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{VolcanoConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = VolcanoConfig::default();
    /// fig.axes(0).try_volcano(&[-2.2, 0.1, 2.8], &[1e-5, 0.7, 2e-8], None, &cfg).unwrap();
    /// ```
    pub fn try_volcano(
        &mut self,
        log2fc: impl AsRef<[f64]>,
        pvalues: impl AsRef<[f64]>,
        labels: Option<&[&str]>,
        cfg: &VolcanoConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_volcano(
            self.spec_mut(),
            log2fc.as_ref(),
            pvalues.as_ref(),
            labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a meta-analysis / effect-size forest plot for `entries`.
    ///
    /// # Arguments
    /// - `entries`: Slice of [`ForestEntry`] study effect estimates and confidence intervals.
    /// - `cfg`: Null-effect line, diamond summary, and formatting [`ForestConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ForestConfig, ForestEntry, subplots};
    ///
    /// let studies = [
    ///     ForestEntry::new("Trial A", 0.72, 0.55, 0.94),
    ///     ForestEntry::new("Trial B", 0.81, 0.64, 1.02),
    ///     ForestEntry::new("Pooled", 0.76, 0.65, 0.89).summary(),
    /// ];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).forest(&studies, &ForestConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `entries` is empty or contains non-finite values.
    /// Use [`AxesHandle::try_forest`] for fallible error handling.
    pub fn forest(&mut self, entries: &[ForestEntry], cfg: &ForestConfig) -> &mut Self {
        self.try_forest(entries, cfg)
            .expect("forest specification must be valid")
    }

    /// Fallibly draw a meta-analysis forest plot on this subplot.
    ///
    /// # Arguments
    /// - `entries`: Slice of [`ForestEntry`] study effect estimates and intervals.
    /// - `cfg`: Null-effect reference and styling [`ForestConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ForestConfig, ForestEntry, subplots};
    ///
    /// let entries = [ForestEntry::new("Cohort 1", 1.25, 0.95, 1.62)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_forest(&entries, &ForestConfig::default()).unwrap();
    /// ```
    pub fn try_forest(
        &mut self,
        entries: &[ForestEntry],
        cfg: &ForestConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_forest(self.spec_mut(), entries, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a Normal Q-Q plot with quartile/OLS reference line and optional 95% confidence band.
    ///
    /// # Arguments
    /// - `samples`: Numeric sample observations (at least 2 finite values).
    /// - `cfg`: Reference-line method, confidence band, and marker [`QqPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QqPlotConfig, subplots};
    ///
    /// let residuals = [-1.42, -0.85, -0.31, 0.04, 0.29, 0.74, 1.38];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).qqplot(&residuals, &QqPlotConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if fewer than 2 finite samples are provided or `ci_level` is out of `(0, 1)`.
    /// Use [`AxesHandle::try_qqplot`] for fallible error handling.
    pub fn qqplot(&mut self, samples: impl AsRef<[f64]>, cfg: &QqPlotConfig) -> &mut Self {
        self.try_qqplot(samples, cfg)
            .expect("qqplot specification must be valid")
    }

    /// Fallibly draw a Normal Q-Q plot on this subplot.
    ///
    /// # Arguments
    /// - `samples`: Numeric sample observations.
    /// - `cfg`: Reference-line and confidence-band [`QqPlotConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{QqPlotConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = QqPlotConfig::default();
    /// fig.axes(0).try_qqplot(&[-1.2, -0.4, 0.1, 0.6, 1.3], &cfg).unwrap();
    /// ```
    pub fn try_qqplot(
        &mut self,
        samples: impl AsRef<[f64]>,
        cfg: &QqPlotConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_qqplot(self.spec_mut(), samples.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a Bland-Altman method-comparison plot (`(m1 + m2) / 2` vs `m1 - m2`).
    ///
    /// # Arguments
    /// - `m1`: Measurements from the first instrument or method.
    /// - `m2`: Paired measurements from the second method matching `m1.len()`.
    /// - `cfg`: Limits-of-agreement multiplier and annotation [`BlandAltmanConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BlandAltmanConfig, subplots};
    ///
    /// let m1 = [98.2, 104.5, 112.0, 118.4, 125.1];
    /// let m2 = [97.8, 105.1, 111.4, 119.2, 124.6];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bland_altman(&m1, &m2, &BlandAltmanConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `m1` and `m2` have mismatched lengths or fewer than 2 finite pairs.
    /// Use [`AxesHandle::try_bland_altman`] for fallible error handling.
    pub fn bland_altman(
        &mut self,
        m1: impl AsRef<[f64]>,
        m2: impl AsRef<[f64]>,
        cfg: &BlandAltmanConfig,
    ) -> &mut Self {
        self.try_bland_altman(m1, m2, cfg)
            .expect("bland_altman specification must be valid")
    }

    /// Fallibly draw a Bland-Altman method-comparison plot on this subplot.
    ///
    /// # Arguments
    /// - `m1`: Measurements from method 1.
    /// - `m2`: Paired measurements from method 2 matching `m1.len()`.
    /// - `cfg`: Agreement-limit and styling [`BlandAltmanConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BlandAltmanConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = BlandAltmanConfig::default();
    /// fig.axes(0).try_bland_altman(&[5.1, 6.2, 7.4, 8.3], &[5.0, 6.4, 7.2, 8.5], &cfg).unwrap();
    /// ```
    pub fn try_bland_altman(
        &mut self,
        m1: impl AsRef<[f64]>,
        m2: impl AsRef<[f64]>,
        cfg: &BlandAltmanConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_bland_altman(self.spec_mut(), m1.as_ref(), m2.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Draw a native circular chord diagram from a row-major `n * n` flow matrix.
    ///
    /// # Arguments
    /// - `matrix`: Row-major `n * n` non-negative flow weights between sectors.
    /// - `n`: Number of sectors (matrix dimension).
    /// - `labels`: Sector labels of length `n`.
    /// - `cfg`: Angular gap, ribbon opacity, and palette [`ChordConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ChordConfig, subplots};
    ///
    /// let flows = [0.0, 18.0, 9.0, 12.0, 0.0, 14.0, 7.0, 11.0, 0.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).chord(&flows, 3, &["North", "Central", "South"], &ChordConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `matrix` length does not match `n * n`, contains negative entries, or `cfg` is invalid.
    /// Use [`AxesHandle::try_chord`] for fallible error handling.
    pub fn chord(
        &mut self,
        matrix: impl AsRef<[f64]>,
        n: usize,
        labels: &[&str],
        cfg: &ChordConfig,
    ) -> &mut Self {
        self.try_chord(matrix, n, labels, cfg)
            .expect("chord specification must be valid")
    }

    /// Fallibly draw a native circular chord diagram on this subplot.
    ///
    /// # Arguments
    /// - `matrix`: Row-major `n * n` non-negative flow matrix.
    /// - `n`: Number of sectors.
    /// - `labels`: Sector names of length `n`.
    /// - `cfg`: Layout and styling [`ChordConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ChordConfig, subplots};
    ///
    /// let flows = [0.0, 22.0, 8.0, 15.0, 0.0, 10.0, 5.0, 12.0, 0.0];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_chord(&flows, 3, &["A", "B", "C"], &ChordConfig::default()).unwrap();
    /// ```
    pub fn try_chord(
        &mut self,
        matrix: impl AsRef<[f64]>,
        n: usize,
        labels: &[&str],
        cfg: &ChordConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_chord(self.spec_mut(), matrix.as_ref(), n, labels, cfg, &theme)?;
        Ok(self)
    }

    /// Draw a native parallel coordinates plot across `columns` and observation `rows`.
    ///
    /// # Arguments
    /// - `columns`: Feature axis names (`>= 2`).
    /// - `rows`: Slice of observation slices, each of length `columns.len()`.
    /// - `group_ids`: Per-row integer class index into `group_labels`.
    /// - `group_labels`: Class legend names.
    /// - `cfg`: Normalization, curve smoothness, and alpha [`ParallelCoordsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ParallelCoordsConfig, subplots};
    ///
    /// let r0 = [5.1, 3.5, 1.4];
    /// let r1 = [6.4, 3.2, 4.5];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).parallel_coords(&["Sepal L", "Sepal W", "Petal L"], &[&r0, &r1], &[0, 1], &["Setosa", "Versicolor"], &ParallelCoordsConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if fewer than 2 columns are provided or row/group lengths mismatch.
    /// Use [`AxesHandle::try_parallel_coords`] for fallible error handling.
    pub fn parallel_coords(
        &mut self,
        columns: &[&str],
        rows: &[&[f64]],
        group_ids: &[usize],
        group_labels: &[&str],
        cfg: &ParallelCoordsConfig,
    ) -> &mut Self {
        self.try_parallel_coords(columns, rows, group_ids, group_labels, cfg)
            .expect("parallel_coords specification must be valid")
    }

    /// Fallibly draw a native parallel coordinates plot on this subplot.
    ///
    /// # Arguments
    /// - `columns`: Feature axis names (`>= 2`).
    /// - `rows`: Slice of observation slices matching `columns.len()`.
    /// - `group_ids`: Per-row integer class indices.
    /// - `group_labels`: Legend names for each class.
    /// - `cfg`: Normalization and stroke [`ParallelCoordsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{ParallelCoordsConfig, subplots};
    ///
    /// let r0 = [2.4, 8.1, 4.5];
    /// let r1 = [3.9, 6.2, 7.1];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_parallel_coords(&["F1", "F2", "F3"], &[&r0, &r1], &[0, 1], &["A", "B"], &ParallelCoordsConfig::default()).unwrap();
    /// ```
    pub fn try_parallel_coords(
        &mut self,
        columns: &[&str],
        rows: &[&[f64]],
        group_ids: &[usize],
        group_labels: &[&str],
        cfg: &ParallelCoordsConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_parallel_coords(
            self.spec_mut(),
            columns,
            rows,
            group_ids,
            group_labels,
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Draw a native radar / spider chart over `axes_labels` and named `series`.
    ///
    /// # Arguments
    /// - `axes_labels`: Spoke variable names (`>= 3`).
    /// - `series`: Slice of `(series_name, values)` pairs matching `axes_labels.len()`.
    /// - `cfg`: Radial range, grid rings, and fill opacity [`RadarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RadarConfig, subplots};
    ///
    /// let m1 = [0.92, 0.85, 0.78, 0.88];
    /// let m2 = [0.80, 0.91, 0.89, 0.75];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).radar(&["Speed", "Accuracy", "Recall", "Calibration"], &[("Model A", &m1), ("Model B", &m2)], &RadarConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if fewer than 3 axes are provided or any series length mismatches `axes_labels`.
    /// Use [`AxesHandle::try_radar`] for fallible error handling.
    pub fn radar(
        &mut self,
        axes_labels: &[&str],
        series: &[(&str, &[f64])],
        cfg: &RadarConfig,
    ) -> &mut Self {
        self.try_radar(axes_labels, series, cfg)
            .expect("radar specification must be valid")
    }

    /// Fallibly draw a native radar / spider chart on this subplot.
    ///
    /// # Arguments
    /// - `axes_labels`: Spoke variable names (`>= 3`).
    /// - `series`: Slice of `(series_name, values)` pairs.
    /// - `cfg`: Radial scale and styling [`RadarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{RadarConfig, subplots};
    ///
    /// let vals = [0.82, 0.76, 0.91, 0.84];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_radar(&["A", "B", "C", "D"], &[("Run 1", &vals)], &RadarConfig::default()).unwrap();
    /// ```
    pub fn try_radar(
        &mut self,
        axes_labels: &[&str],
        series: &[(&str, &[f64])],
        cfg: &RadarConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_radar(self.spec_mut(), axes_labels, series, cfg, &theme)?;
        Ok(self)
    }

    /// Plot Strogatz-style equilibrium and bifurcation markers on this subplot.
    ///
    /// # Arguments
    /// - `points`: Slice of [`FixedPoint`] coordinates and stability classifications.
    /// - `cfg`: Marker size, outline width, and color [`FixedPointsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{FixedPoint, FixedPointsConfig, StabilityKind, subplots};
    ///
    /// let pts = [FixedPoint::new(0.0, 0.0, StabilityKind::Unstable), FixedPoint::new(1.0, 0.0, StabilityKind::Stable)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).fixed_points(&pts, &FixedPointsConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `cfg` has invalid parameters (e.g. non-positive `marker_size`).
    /// Use [`AxesHandle::try_fixed_points`] for fallible error handling.
    pub fn fixed_points(&mut self, points: &[FixedPoint], cfg: &FixedPointsConfig) -> &mut Self {
        self.try_fixed_points(points, cfg)
            .expect("fixed_points specification must be valid")
    }

    /// Fallibly plot Strogatz-style equilibrium and bifurcation markers on this subplot.
    ///
    /// # Arguments
    /// - `points`: Slice of [`FixedPoint`] equilibria.
    /// - `cfg`: Marker styling [`FixedPointsConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{FixedPoint, FixedPointsConfig, StabilityKind, subplots};
    ///
    /// let pts = [FixedPoint::new(0.0, 0.0, StabilityKind::Saddle)];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).try_fixed_points(&pts, &FixedPointsConfig::default()).unwrap();
    /// ```
    pub fn try_fixed_points(
        &mut self,
        points: &[FixedPoint],
        cfg: &FixedPointsConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_fixed_points(self.spec_mut(), points, cfg, &theme)?;
        Ok(self)
    }

    /// Plot a bifurcation branch `(x, y)` partitioned by boolean `stable` flags into solid
    /// (stable) and dashed (unstable) segments with zero-gap transition midpoints.
    ///
    /// # Arguments
    /// - `x`: Control parameter values along the branch.
    /// - `y`: Equilibrium state values matching `x.len()`.
    /// - `stable`: Per-point stability booleans (`true` = solid stable, `false` = dashed unstable).
    /// - `cfg`: Linewidth, color, and legend [`BifurcationConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BifurcationConfig, subplots};
    ///
    /// let r = [-1.0, -0.5, 0.0, 0.5, 1.0];
    /// let eq = [0.0, 0.0, 0.0, 0.0, 0.0];
    /// let stable = [true, true, false, false, false];
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).bifurcation(&r, &eq, &stable, &BifurcationConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `x`, `y`, and `stable` lengths mismatch or `cfg.linewidth <= 0`.
    /// Use [`AxesHandle::try_bifurcation`] for fallible error handling.
    pub fn bifurcation(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        stable: impl AsRef<[bool]>,
        cfg: &BifurcationConfig,
    ) -> &mut Self {
        self.try_bifurcation(x, y, stable, cfg)
            .expect("bifurcation specification must be valid")
    }

    /// Fallibly plot a bifurcation branch on this subplot.
    ///
    /// # Arguments
    /// - `x`: Control parameter values.
    /// - `y`: Equilibrium state values matching `x.len()`.
    /// - `stable`: Per-point stability booleans matching `x.len()`.
    /// - `cfg`: Line styling [`BifurcationConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{BifurcationConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = BifurcationConfig::default();
    /// fig.axes(0).try_bifurcation(&[-0.5, 0.0, 0.5], &[0.0, 0.0, 0.0], &[true, false, false], &cfg).unwrap();
    /// ```
    pub fn try_bifurcation(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        stable: impl AsRef<[bool]>,
        cfg: &BifurcationConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_bifurcation(
            self.spec_mut(),
            x.as_ref(),
            y.as_ref(),
            stable.as_ref(),
            cfg,
            &theme,
        )?;
        Ok(self)
    }

    /// Plot a phase-space trajectory `(x, y)` with normalized arc-length directional arrowheads.
    ///
    /// # Arguments
    /// - `x`: Horizontal state coordinates along the orbit.
    /// - `y`: Vertical state coordinates matching `x.len()`.
    /// - `cfg`: Arrow spacing, start/end markers, and styling [`TrajectoryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TrajectoryConfig, subplots};
    ///
    /// let t: Vec<f64> = (0..40).map(|i| i as f64 * 0.15).collect();
    /// let x: Vec<f64> = t.iter().map(|v| (-0.1 * v).exp() * v.cos()).collect();
    /// let y: Vec<f64> = t.iter().map(|v| (-0.1 * v).exp() * v.sin()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).trajectory(&x, &y, &TrajectoryConfig::default());
    /// ```
    ///
    /// # Panics
    /// Panics if `x` and `y` lengths mismatch or `cfg` has invalid numeric parameters.
    /// Use [`AxesHandle::try_trajectory`] for fallible error handling.
    pub fn trajectory(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        cfg: &TrajectoryConfig,
    ) -> &mut Self {
        self.try_trajectory(x, y, cfg)
            .expect("trajectory specification must be valid")
    }

    /// Fallibly plot a phase-space trajectory on this subplot.
    ///
    /// # Arguments
    /// - `x`: Horizontal state coordinates.
    /// - `y`: Vertical state coordinates matching `x.len()`.
    /// - `cfg`: Arrow spacing and styling [`TrajectoryConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{TrajectoryConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = TrajectoryConfig::default();
    /// fig.axes(0).try_trajectory(&[1.0, 0.7, 0.2, -0.3], &[0.0, 0.6, 0.8, 0.5], &cfg).unwrap();
    /// ```
    pub fn try_trajectory(
        &mut self,
        x: impl AsRef<[f64]>,
        y: impl AsRef<[f64]>,
        cfg: &TrajectoryConfig,
    ) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_trajectory(self.spec_mut(), x.as_ref(), y.as_ref(), cfg, &theme)?;
        Ok(self)
    }

    /// Attach a fixed-capacity ring-buffer streaming line to this subplot.
    ///
    /// Returns a bound [`StreamSeries`] that can be pushed to with zero steady-state allocations
    /// and synced back into the owning [`Figure`](crate::Figure) via
    /// [`Figure::sync_stream`](crate::Figure::sync_stream).
    ///
    /// # Arguments
    /// - `capacity`: Maximum number of buffered samples retained in the ring buffer.
    /// - `window`: Optional sliding x-axis window width in data units (`None` keeps all retained points).
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let mut stream = fig.axes(0).stream_line(1024, Some(10.0)).unwrap();
    /// stream.push_batch(&[0.0, 0.2, 0.4], &[0.1, 0.5, 0.8]).unwrap();
    /// fig.sync_stream(&mut stream).unwrap();
    /// ```
    pub fn stream_line(
        &mut self,
        capacity: usize,
        window: Option<f64>,
    ) -> Result<StreamSeries, PlotatoError> {
        self.stream_line_with(StreamConfig::single(capacity, window))
    }

    /// Attach a ring-buffer streaming series configured by [`StreamConfig`] to this subplot.
    ///
    /// # Arguments
    /// - `config`: Full [`StreamConfig`] specifying capacity, sliding window, autoscale, and downsampling.
    ///
    /// # Examples
    /// ```
    /// use plotato::{StreamConfig, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let cfg = StreamConfig::single(2048, Some(20.0)).with_label("Sensor A");
    /// let mut stream = fig.axes(0).stream_line_with(cfg).unwrap();
    /// stream.push(0.0, 1.25).unwrap();
    /// fig.sync_stream(&mut stream).unwrap();
    /// ```
    pub fn stream_line_with(&mut self, config: StreamConfig) -> Result<StreamSeries, PlotatoError> {
        let mut stream = StreamSeries::try_new(1, self.axes_id, config)?;
        stream.attach_to_spec(self.spec)?;
        Ok(stream)
    }
}
