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
#[derive(Debug, Clone)]
pub struct QuiverConfig {
    pub color: Option<Color>,
    pub scale: Option<f64>,
    pub linewidth: Option<f64>,
    pub head_length: f64,
    pub head_width: f64,
    pub alpha: f32,
    pub label: Option<String>,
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
#[derive(Debug, Clone)]
pub struct BarbsConfig {
    pub color: Option<Color>,
    pub length_pt: f64,
    pub linewidth: Option<f64>,
    pub alpha: f32,
    pub increments: Option<BarbIncrements>,
    pub flip_barb: Option<BarbFlip>,
    pub c_values: Option<Vec<f64>>,
    pub colormap: Option<String>,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub label: Option<String>,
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
#[derive(Debug, Clone)]
pub struct StreamPlotConfig {
    pub density: f64,
    pub color: Option<Color>,
    pub colormap: Option<String>,
    pub linewidth: Option<f64>,
    pub linewidth_range: Option<(f64, f64)>,
    pub linewidth_field: Option<Vec<f64>>,
    pub arrow_size: f64,
    pub vmin: Option<f64>,
    pub vmax: Option<f64>,
    pub alpha: f32,
    pub label: Option<String>,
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
pub struct AxesHandle<'a> {
    pub(crate) spec: &'a mut FigureSpec,
    pub(crate) axes_id: usize,
}

impl<'a> AxesHandle<'a> {
    /// Return the unique numeric axes ID targeted by this handle.
    pub fn id(&self) -> usize {
        self.axes_id
    }

    /// Borrow the underlying [`AxesSpec`].
    pub fn spec(&self) -> &AxesSpec {
        self.spec
            .axes_ref(self.axes_id)
            .expect("AxesHandle references valid axes_id")
    }

    /// Mutably borrow the underlying [`AxesSpec`].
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
    pub fn polar(&mut self, cfg: PolarConfig) -> &mut Self {
        let ax = self.spec_mut();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = cfg;
        self
    }

    /// Switch this subplot to a native geographic projection (`proj`) with coastlines and graticules enabled.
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
    pub fn projection_3d(&mut self, camera: Camera3D) -> &mut Self {
        self.spec_mut().projection = AxesProjection::ThreeD(camera);
        self
    }

    // ── Geographic Basemaps, Choropleths & Cartographic Primitives ───────────

    /// Apply a curated cartographic [`BasemapPreset`] (`Physical`, `Dark`, `Minimal`,
    /// `Voyager`, `Ocean`, or `Blueprint`) to this subplot.
    pub fn basemap(&mut self, preset: BasemapPreset) -> &mut Self {
        self.spec_mut().apply_basemap(preset);
        self
    }

    /// Parse a basemap preset by name (e.g. `"physical"`, `"dark"`, `"minimal"`,
    /// `"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) and apply it to this subplot.
    pub fn basemap_named(&mut self, name: &str) -> Result<&mut Self, PlotatoError> {
        let preset = BasemapPreset::from_name(name)?;
        self.spec_mut().apply_basemap(preset);
        Ok(self)
    }

    /// Alias for [`AxesHandle::basemap_named`].
    pub fn try_basemap_named(&mut self, name: &str) -> Result<&mut Self, PlotatoError> {
        self.basemap_named(name)
    }

    /// Draw a global country-level choropleth over the bundled Natural Earth 110m countries
    /// using `(country_code_or_name, value)` pairs. Returns the normalized `(vmin, vmax)` bounds.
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
    pub fn try_choropleth_countries(
        &mut self,
        country_values: &[(&str, f64)],
        cfg: &ChoroplethConfig,
    ) -> Result<(f64, f64), PlotatoError> {
        self.choropleth_countries(country_values, cfg)
    }

    /// Parse a GeoJSON string and draw a choropleth keyed by `value_property`.
    /// Returns the normalized `(vmin, vmax)` bounds.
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
    pub fn north_arrow(&mut self, cfg: &NorthArrowConfig) -> Result<&mut Self, PlotatoError> {
        let theme = self.spec.effective_theme();
        apply_north_arrow(self.spec_mut(), cfg, &theme)?;
        Ok(self)
    }

    /// Alias for [`AxesHandle::north_arrow`].
    pub fn try_north_arrow(&mut self, cfg: &NorthArrowConfig) -> Result<&mut Self, PlotatoError> {
        self.north_arrow(cfg)
    }

    /// Add a latitude-aware alternating cartographic geodesic scalebar overlay to this subplot.
    /// Returns the chosen scalebar length in `cfg.unit` (`km` or `mi`).
    pub fn geo_scalebar(&mut self, cfg: &GeoScalebarConfig) -> Result<f64, PlotatoError> {
        let theme = self.spec.effective_theme();
        let chosen_len = apply_geo_scalebar(self.spec_mut(), cfg, &theme)?;
        Ok(chosen_len)
    }

    /// Alias for [`AxesHandle::geo_scalebar`].
    pub fn try_geo_scalebar(&mut self, cfg: &GeoScalebarConfig) -> Result<f64, PlotatoError> {
        self.geo_scalebar(cfg)
    }

    /// Plot a curvilinear 2D grid `(lon2d, lat2d, values)` (e.g., rotated-pole CORDEX or
    /// tripolar ocean grids) with automatic dateline-jump culling and degenerate-cell filtering.
    ///
    /// Accepts either `(nrows + 1) * (ncols + 1)` corner arrays or `nrows * ncols` cell-center
    /// arrays (extrapolated smoothly to corners). Returns the resolved `(vmin, vmax)` bounds.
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
    pub fn geo_inset_zoom(&mut self, cfg: &GeoInsetZoomConfig) -> Result<usize, PlotatoError> {
        let theme = self.spec.effective_theme();
        let next_id = self.spec.axes.len() + 100 + self.spec_mut().insets.len();
        let id = apply_geo_inset_zoom(self.spec_mut(), next_id, cfg, &theme)?;
        Ok(id)
    }

    // ── Core 2D & 3D Series Helpers ──────────────────────────────────────────

    /// Add a 2D line series using the next color in the active cycle.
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
    pub fn bar(
        &mut self,
        x: impl AsRef<[f64]>,
        h: impl AsRef<[f64]>,
        label: Option<&str>,
    ) -> &mut Self {
        self.bar_with_width(x, h, 0.8, label)
    }

    /// Add a vertical bar series with an explicit bar `width`.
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
    pub fn violin(&mut self, groups: Vec<ViolinGroupData>, label: Option<&str>) -> &mut Self {
        self.violin_with_side(groups, plotato_core::ViolinSide::Both, label)
    }

    /// Add a violin distribution series drawing either both halves or a single half (`Low` / `High`).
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

    /// Add a histogram series with `bins` bins.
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
    pub fn add_series(&mut self, series: SeriesSpec) -> &mut Self {
        self.spec_mut().add_series(series);
        self
    }

    // ── `chrono` DateTime Convenience Overloads ──────────────────────────────

    /// Plot a time-series line against [`chrono::NaiveDate`] values (UTC midnight),
    /// automatically setting the x-axis scale to [`ScaleKind::DateTime`].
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
    pub fn xlim_dates(&mut self, start: chrono::NaiveDate, end: chrono::NaiveDate) -> &mut Self {
        self.spec_mut().config.xscale = ScaleKind::DateTime;
        self.xlim(naive_date_to_unix_secs(start), naive_date_to_unix_secs(end))
    }

    /// Configure the x-axis tick formatter as [`FormatterSpec::DateTime`] using `chrono`
    /// `strftime` syntax (e.g. `"%Y-%m-%d"`, `"%H:%M"`) and a UTC offset in seconds.
    pub fn xdate_format(&mut self, fmt: impl Into<String>, tz_offset_secs: i32) -> &mut Self {
        let fmt = fmt.into();
        self.spec_mut().config.x_formatter = Some(FormatterSpec::DateTime {
            format: if fmt.is_empty() { None } else { Some(fmt) },
            tz_offset_secs,
        });
        self
    }

    // ── Formatting, Ticks, Spines & Annotations ──────────────────────────────

    /// Set the subplot title.
    pub fn title(&mut self, title: impl Into<String>) -> &mut Self {
        self.spec_mut().set_title(title);
        self
    }

    /// Set the x-axis label.
    pub fn xlabel(&mut self, xlabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_xlabel(xlabel);
        self
    }

    /// Set the y-axis label.
    pub fn ylabel(&mut self, ylabel: impl Into<String>) -> &mut Self {
        self.spec_mut().set_ylabel(ylabel);
        self
    }

    /// Set explicit x-axis limits `(lo, hi)`.
    pub fn xlim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_xlim(lo, hi);
        self
    }

    /// Set explicit y-axis limits `(lo, hi)`.
    pub fn ylim(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().set_ylim(lo, hi);
        self
    }

    /// Set Tufte-style X spine clipping bounds `(lo, hi)` without altering data `xlim`.
    pub fn xbounds(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().config.x_bounds = Some((lo, hi));
        self
    }

    /// Set Tufte-style Y spine clipping bounds `(lo, hi)` without altering data `ylim`.
    pub fn ybounds(&mut self, lo: f64, hi: f64) -> &mut Self {
        self.spec_mut().config.y_bounds = Some((lo, hi));
        self
    }

    /// Enable or disable 1D in-bounds auto-scaling when one axis has explicit limits.
    pub fn inbounds(&mut self, enabled: bool) -> &mut Self {
        self.spec_mut().config.inbounds = enabled;
        self
    }

    /// Set the x-axis scale (e.g. `ScaleKind::Linear`, `ScaleKind::Log { base: 10.0 }`).
    pub fn xscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.xscale = scale;
        self
    }

    /// Set the y-axis scale.
    pub fn yscale(&mut self, scale: ScaleKind) -> &mut Self {
        self.spec_mut().config.yscale = scale;
        self
    }

    /// Set a declarative tick locator on the x-axis.
    pub fn xlocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.spec_mut().config.x_locator = Some(loc);
        self
    }

    /// Set a declarative tick locator on the y-axis.
    pub fn ylocator(&mut self, loc: LocatorSpec) -> &mut Self {
        self.spec_mut().config.y_locator = Some(loc);
        self
    }

    /// Set a declarative tick formatter on the x-axis.
    pub fn xformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.spec_mut().config.x_formatter = Some(fmt);
        self
    }

    /// Set a declarative tick formatter on the y-axis.
    pub fn yformatter(&mut self, fmt: FormatterSpec) -> &mut Self {
        self.spec_mut().config.y_formatter = Some(fmt);
        self
    }

    /// Set explicit major tick positions on the x-axis.
    pub fn xticks(&mut self, ticks: impl Into<Vec<f64>>) -> &mut Self {
        self.spec_mut().config.xticks = Some(ticks.into());
        self
    }

    /// Set explicit major tick positions on the y-axis.
    pub fn yticks(&mut self, ticks: impl Into<Vec<f64>>) -> &mut Self {
        self.spec_mut().config.yticks = Some(ticks.into());
        self
    }

    /// Set explicit major tick labels on the x-axis.
    pub fn xticklabels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec_mut().config.xticklabels = Some(labels.into_iter().map(Into::into).collect());
        self
    }

    /// Set explicit major tick labels on the y-axis.
    pub fn yticklabels(
        &mut self,
        labels: impl IntoIterator<Item = impl Into<String>>,
    ) -> &mut Self {
        self.spec_mut().config.yticklabels = Some(labels.into_iter().map(Into::into).collect());
        self
    }

    /// Invert the x-axis direction.
    pub fn invert_x(&mut self) -> &mut Self {
        self.spec_mut().config.invert_x = true;
        self
    }

    /// Invert the y-axis direction.
    pub fn invert_y(&mut self) -> &mut Self {
        self.spec_mut().config.invert_y = true;
        self
    }

    /// Set a fixed data aspect ratio (`dy / dx`, e.g. `1.0` for equal aspect).
    pub fn aspect(&mut self, ratio: f64) -> &mut Self {
        self.spec_mut().config.aspect = Some(ratio);
        self
    }

    /// Set explicit visibility for the top, right, bottom, and left axes spines.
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
    pub fn grid(&mut self, visible: bool) -> &mut Self {
        let ax = self.spec_mut();
        ax.config.grid_x = Some(visible);
        ax.config.grid_y = Some(visible);
        self
    }

    /// Place a text annotation at data coordinates `(x, y)`.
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
    pub fn legend(&mut self, loc: LegendLocation) -> &mut Self {
        let id = self.axes_id;
        self.spec.add_legend(GuideTarget::Axes(id), loc, None, None);
        self
    }

    /// Attach a colorbar to this subplot on `side`.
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
    pub fn ternary(&mut self, cfg: TernaryConfig) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_ternary_frame(self.spec_mut(), &cfg, dark);
        self
    }

    /// Project barycentric `(t, l, r)` samples onto the equilateral simplex and plot as scatter points.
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
    pub fn card_spec(&mut self, card: CardSpec) -> &mut Self {
        let dark = is_dark_theme(&self.spec.effective_theme());
        apply_card(self.spec_mut(), &card, dark);
        self
    }

    /// Draw a rounded rectangle polygon patch using the next color in the active cycle.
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
    pub fn beeswarm(&mut self, groups: &[(&str, &[f64])], cfg: &BeeswarmConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_beeswarm_with_theme(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a dodged grouped boxplot across `categories` and `hue_groups` `(hue_label, per_category_samples)`.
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
    pub fn raincloud(&mut self, groups: &[(&str, &[f64])], cfg: &RaincloudConfig) -> &mut Self {
        let theme = self.spec.effective_theme();
        apply_raincloud(self.spec_mut(), groups, cfg, &theme);
        self
    }

    /// Add a stacked overlapping KDE ridgeline (joy) plot.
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
    /// # Panics
    /// Panics if `values` contains negative entries or no positive finite values.
    /// Use [`AxesHandle::try_treemap`] for fallible error handling.
    pub fn treemap(&mut self, labels: &[&str], values: impl AsRef<[f64]>) -> &mut Self {
        self.treemap_config(labels, values, TreemapConfig::default())
    }

    /// Draw a squarified treemap with an explicit [`TreemapConfig`].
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
    /// # Panics
    /// Panics if `flows` contains negative values, cycles, or no positive edges.
    /// Use [`AxesHandle::try_sankey`] for fallible error handling.
    pub fn sankey(&mut self, flows: &[SankeyFlow]) -> &mut Self {
        self.sankey_config(flows, SankeyConfig::default())
    }

    /// Draw a layered Sankey flow diagram with an explicit [`SankeyConfig`].
    pub fn sankey_config(&mut self, flows: &[SankeyFlow], cfg: SankeyConfig) -> &mut Self {
        self.try_sankey(flows, &cfg)
            .expect("sankey specification must be valid")
    }

    /// Fallibly draw a layered Sankey flow diagram on this subplot.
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
    /// # Panics
    /// Panics if `entries` is empty or contains non-finite values.
    /// Use [`AxesHandle::try_forest`] for fallible error handling.
    pub fn forest(&mut self, entries: &[ForestEntry], cfg: &ForestConfig) -> &mut Self {
        self.try_forest(entries, cfg)
            .expect("forest specification must be valid")
    }

    /// Fallibly draw a meta-analysis forest plot on this subplot.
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
    /// # Panics
    /// Panics if fewer than 2 finite samples are provided or `ci_level` is out of `(0, 1)`.
    /// Use [`AxesHandle::try_qqplot`] for fallible error handling.
    pub fn qqplot(&mut self, samples: impl AsRef<[f64]>, cfg: &QqPlotConfig) -> &mut Self {
        self.try_qqplot(samples, cfg)
            .expect("qqplot specification must be valid")
    }

    /// Fallibly draw a Normal Q-Q plot on this subplot.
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
    /// # Panics
    /// Panics if `cfg` has invalid parameters (e.g. non-positive `marker_size`).
    /// Use [`AxesHandle::try_fixed_points`] for fallible error handling.
    pub fn fixed_points(&mut self, points: &[FixedPoint], cfg: &FixedPointsConfig) -> &mut Self {
        self.try_fixed_points(points, cfg)
            .expect("fixed_points specification must be valid")
    }

    /// Fallibly plot Strogatz-style equilibrium and bifurcation markers on this subplot.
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
    pub fn stream_line(
        &mut self,
        capacity: usize,
        window: Option<f64>,
    ) -> Result<StreamSeries, PlotatoError> {
        self.stream_line_with(StreamConfig::single(capacity, window))
    }

    /// Attach a ring-buffer streaming series configured by [`StreamConfig`] to this subplot.
    pub fn stream_line_with(&mut self, config: StreamConfig) -> Result<StreamSeries, PlotatoError> {
        let mut stream = StreamSeries::try_new(1, self.axes_id, config)?;
        stream.attach_to_spec(self.spec)?;
        Ok(stream)
    }
}
