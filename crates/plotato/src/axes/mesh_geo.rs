#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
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
}
