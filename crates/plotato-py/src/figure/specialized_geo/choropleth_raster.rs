//! Basemaps, choropleths, geographic rasters, hillshade, and draped terrain methods.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
        elevation,
        colormap = None,
        vmin = None,
        vmax = None,
        color_norm = None,
        azdeg = 315.0,
        altdeg = 45.0,
        multidirectional = true,
        lights = None,
        blend_mode = "soft",
        vert_exag = 1.0,
        dx = 1.0,
        dy = 1.0,
        fraction = 1.0,
        extent = None,
        origin_lower = false,
        interp = "bilinear",
        nodata = None,
        out_rows = 256,
        out_cols = 512,
        alpha = 1.0,
        label = None,
        zorder = None,
        source_crs = None,
        affine = None,
        hsv_min_val = 0.0,
        hsv_max_val = 1.0,
        hsv_min_sat = 1.0,
        hsv_max_sat = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_hillshade(
        &mut self,
        axes_id: usize,
        elevation: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        color_norm: Option<&Bound<'_, PyAny>>,
        azdeg: f64,
        altdeg: f64,
        multidirectional: bool,
        lights: Option<Vec<(f64, f64, f64)>>,
        blend_mode: &str,
        vert_exag: f64,
        dx: f64,
        dy: f64,
        fraction: f64,
        extent: Option<[f64; 4]>,
        origin_lower: bool,
        interp: &str,
        nodata: Option<f64>,
        out_rows: usize,
        out_cols: usize,
        alpha: f64,
        label: Option<String>,
        zorder: Option<i32>,
        source_crs: Option<&str>,
        affine: Option<[f64; 6]>,
        hsv_min_val: f64,
        hsv_max_val: f64,
        hsv_min_sat: f64,
        hsv_max_sat: f64,
    ) -> PyResult<(f64, f64)> {
        let (values, nrows, ncols) = extract_2d_f64(elevation)?;
        let parsed_blend = BlendMode::from_name(blend_mode).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
            ))
        })?;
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
        let parsed_norm = match color_norm {
            Some(n) if !n.is_none() => Some(parse_color_norm(n)?),
            _ => None,
        };
        if let Some(ref cm) = colormap
            && !cm.trim().is_empty()
        {
            self.validate_colormap(cm)?;
        }
        let mut light = if let Some(ls) = lights {
            let dls = ls
                .into_iter()
                .map(|(az, alt, w)| DirectionalLight::new(az, alt, w))
                .collect();
            LightSource::with_lights(dls)
        } else if multidirectional {
            LightSource::swiss(azdeg, altdeg)
        } else {
            LightSource::new(azdeg, altdeg)
        };
        light.hsv_min_val = hsv_min_val;
        light.hsv_max_val = hsv_max_val;
        light.hsv_min_sat = hsv_min_sat;
        light.hsv_max_sat = hsv_max_sat;

        let cfg = HillshadeConfig {
            colormap,
            vmin,
            vmax,
            color_norm: parsed_norm,
            light,
            blend_mode: parsed_blend,
            vert_exag,
            dx,
            dy,
            fraction,
            extent,
            origin_lower,
            interp: parsed_interp,
            nodata,
            out_rows,
            out_cols,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
            zorder: zorder.unwrap_or(1),
            source_crs: parsed_crs,
            affine,
        };
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        let ax = self.axes_mut(axes_id)?;
        apply_hillshade(ax, &values, nrows, ncols, &cfg, &custom_cmaps, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        x,
        y,
        z,
        colormap = None,
        vmin = None,
        vmax = None,
        color_norm = None,
        azdeg = 315.0,
        altdeg = 45.0,
        multidirectional = true,
        lights = None,
        blend_mode = "soft",
        vert_exag = 1.0,
        dx = None,
        dy = None,
        fraction = 1.0,
        wireframe = false,
        alpha = 1.0,
        label = None,
        hsv_min_val = 0.0,
        hsv_max_val = 1.0,
        hsv_min_sat = 1.0,
        hsv_max_sat = 0.0
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_drape_terrain(
        &mut self,
        axes_id: usize,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        z: &Bound<'_, PyAny>,
        colormap: Option<String>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        color_norm: Option<&Bound<'_, PyAny>>,
        azdeg: f64,
        altdeg: f64,
        multidirectional: bool,
        lights: Option<Vec<(f64, f64, f64)>>,
        blend_mode: &str,
        vert_exag: f64,
        dx: Option<f64>,
        dy: Option<f64>,
        fraction: f64,
        wireframe: bool,
        alpha: f64,
        label: Option<String>,
        hsv_min_val: f64,
        hsv_max_val: f64,
        hsv_min_sat: f64,
        hsv_max_sat: f64,
    ) -> PyResult<(f64, f64)> {
        let xv = extract_1d_or_2d_flat_f64(x)?;
        let yv = extract_1d_or_2d_flat_f64(y)?;
        let (zv, nrows, ncols) = extract_2d_f64(z)?;
        let parsed_blend = BlendMode::from_name(blend_mode).ok_or_else(|| {
            PyValueError::new_err(format!(
                "unknown blend_mode {blend_mode:?}; expected 'hsv', 'overlay', 'soft', or 'multiply'"
            ))
        })?;
        if !alpha.is_finite() {
            return Err(PyValueError::new_err(format!(
                "alpha must be finite, got {alpha}"
            )));
        }
        let parsed_norm = match color_norm {
            Some(n) if !n.is_none() => Some(parse_color_norm(n)?),
            _ => None,
        };
        if let Some(ref cm) = colormap
            && !cm.trim().is_empty()
        {
            self.validate_colormap(cm)?;
        }
        let mut light = if let Some(ls) = lights {
            let dls = ls
                .into_iter()
                .map(|(az, alt, w)| DirectionalLight::new(az, alt, w))
                .collect();
            LightSource::with_lights(dls)
        } else if multidirectional {
            LightSource::swiss(azdeg, altdeg)
        } else {
            LightSource::new(azdeg, altdeg)
        };
        light.hsv_min_val = hsv_min_val;
        light.hsv_max_val = hsv_max_val;
        light.hsv_min_sat = hsv_min_sat;
        light.hsv_max_sat = hsv_max_sat;

        let cfg = DrapeTerrainConfig {
            colormap,
            vmin,
            vmax,
            color_norm: parsed_norm,
            light,
            blend_mode: parsed_blend,
            vert_exag,
            dx,
            dy,
            fraction,
            wireframe,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            label,
        };
        let theme = self.spec.effective_theme();
        let custom_cmaps = self.spec.custom_colormaps.clone();
        self.ensure_3d_axes(axes_id)?;
        let ax = self.axes_mut(axes_id)?;
        apply_drape_terrain(ax, &xv, &yv, &zv, nrows, ncols, &cfg, &custom_cmaps, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}
