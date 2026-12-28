//! Geo meshes, HEALPix, geo inset zoom, vector transforms, and barycentric transforms.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        lons,
        lats,
        cell_offsets,
        values,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        edgecolor = None,
        linewidth = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_mesh(
        &mut self,
        axes_id: usize,
        lons: &Bound<'_, PyAny>,
        lats: &Bound<'_, PyAny>,
        cell_offsets: Vec<usize>,
        values: &Bound<'_, PyAny>,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f64,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("geo_mesh alpha must be finite"));
        }
        let lon_v = extract_1d_f64(lons)?;
        let lat_v = extract_1d_f64(lats)?;
        let val_v = extract_1d_f64(values)?;
        let cmap_str = colormap
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap_str)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        let cfg = plotato_core::GeoMeshConfig {
            colormap: cmap_str,
            vmin,
            vmax,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zorder.unwrap_or(1),
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        plotato_core::apply_geo_mesh(ax, lon_v, lat_v, cell_offsets, val_v, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        lons,
        lats,
        triangles,
        values,
        colormap = None,
        vmin = None,
        vmax = None,
        alpha = 1.0,
        edgecolor = None,
        linewidth = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_trimesh(
        &mut self,
        axes_id: usize,
        lons: &Bound<'_, PyAny>,
        lats: &Bound<'_, PyAny>,
        triangles: &Bound<'_, PyAny>,
        values: &Bound<'_, PyAny>,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        alpha: f64,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("geo_trimesh alpha must be finite"));
        }
        let lon_v = extract_1d_f64(lons)?;
        let lat_v = extract_1d_f64(lats)?;
        let tris = extract_mesh_indices(triangles)?;
        let val_v = extract_1d_f64(values)?;
        let cmap_str = colormap
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap_str)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        let cfg = plotato_core::GeoMeshConfig {
            colormap: cmap_str,
            vmin,
            vmax,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zorder.unwrap_or(1),
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        plotato_core::apply_geo_trimesh(ax, &lon_v, &lat_v, &tris, &val_v, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        values,
        nest = false,
        colormap = None,
        vmin = None,
        vmax = None,
        rasterize = true,
        out_rows = 256,
        out_cols = 512,
        boundary_step = 2,
        nodata = None,
        alpha = 1.0,
        edgecolor = None,
        linewidth = None,
        label = None,
        zorder = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_healpix(
        &mut self,
        axes_id: usize,
        values: &Bound<'_, PyAny>,
        nest: bool,
        colormap: Option<&str>,
        vmin: Option<f64>,
        vmax: Option<f64>,
        rasterize: bool,
        out_rows: usize,
        out_cols: usize,
        boundary_step: usize,
        nodata: Option<f64>,
        alpha: f64,
        edgecolor: Option<&str>,
        linewidth: Option<f64>,
        label: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<(f64, f64)> {
        if !alpha.is_finite() {
            return Err(PyValueError::new_err("healpix alpha must be finite"));
        }
        let val_v = extract_1d_f64(values)?;
        let cmap_str = colormap
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| self.spec.theme.cmap_sequential.clone());
        self.validate_colormap(&cmap_str)?;
        let parsed_ec = match edgecolor.map(str::trim) {
            None | Some("") => None,
            Some(s) if s.eq_ignore_ascii_case("none") || s.eq_ignore_ascii_case("transparent") => {
                None
            }
            Some(s) => Some(parse_color_spec(s, None)?),
        };
        let cfg = plotato_core::HealpixConfig {
            order: if nest {
                plotato_core::HealpixOrder::Nested
            } else {
                plotato_core::HealpixOrder::Ring
            },
            colormap: cmap_str,
            vmin,
            vmax,
            rasterize,
            out_rows,
            out_cols,
            boundary_step,
            nodata,
            alpha: alpha.clamp(0.0, 1.0) as f32,
            edgecolor: parsed_ec,
            linewidth,
            label,
            zorder: zorder.unwrap_or(1),
        };
        let theme = self.spec.effective_theme();
        let ax = self.axes_mut(axes_id)?;
        plotato_core::apply_healpix(ax, &val_v, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyo3(signature = (
        axes_id,
        extent,
        bounds,
        inset_projection = None,
        edgecolor = None,
        facecolor = None,
        fill_alpha = 0.14,
        linewidth = 1.2,
        dashed = false,
        show_connectors = true,
        title = None,
        copy_parent_layers = true,
        show_coastlines = None,
        show_borders = None,
        show_graticules = None,
        show_labels = false
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_geo_inset_zoom(
        &mut self,
        axes_id: usize,
        extent: [f64; 4],
        bounds: [f64; 4],
        inset_projection: Option<&str>,
        edgecolor: Option<&str>,
        facecolor: Option<&str>,
        fill_alpha: f64,
        linewidth: f64,
        dashed: bool,
        show_connectors: bool,
        title: Option<String>,
        copy_parent_layers: bool,
        show_coastlines: Option<bool>,
        show_borders: Option<bool>,
        show_graticules: Option<bool>,
        show_labels: bool,
    ) -> PyResult<usize> {
        let new_id = self.next_axes_id();
        let theme = self.spec.effective_theme();
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());

        let parsed_proj = match inset_projection {
            Some(name) if !name.trim().is_empty() => {
                let clon = 0.5 * (extent[0] + extent[1]);
                let clat = 0.5 * (extent[2] + extent[3]);
                let p = parse_geo_projection_with_extra(
                    name,
                    Some(clon),
                    Some(clat),
                    None,
                    None,
                    GeoProjectionExtra::default(),
                )?;
                Some(p)
            }
            _ => None,
        };
        let ec = match edgecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };
        let fc = match facecolor {
            Some(c) if !c.trim().eq_ignore_ascii_case("none") => {
                Some(parse_color_spec(c, Some(&cycle))?)
            }
            _ => None,
        };

        let mut cfg = GeoInsetZoomConfig::new(extent, bounds);
        cfg.inset_projection = parsed_proj;
        cfg.edgecolor = ec;
        cfg.facecolor = fc;
        cfg.fill_alpha = fill_alpha.clamp(0.0, 1.0) as f32;
        cfg.linewidth = linewidth;
        cfg.dashed = dashed;
        cfg.show_connectors = show_connectors;
        cfg.title = title;
        cfg.copy_parent_layers = copy_parent_layers;
        cfg.show_coastlines = show_coastlines;
        cfg.show_borders = show_borders;
        cfg.show_graticules = show_graticules;
        cfg.show_labels = show_labels;

        let ax = self.axes_mut(axes_id)?;
        apply_geo_inset_zoom(ax, new_id, &cfg, &theme)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Transform zonal/meridional vectors `(u, v)` at `(lon, lat)` into the projected map
    /// tangent frame of Geo axes `axes_id`.
    pub fn transform_vectors_axes(
        &self,
        axes_id: usize,
        lon: &Bound<'_, PyAny>,
        lat: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        v: &Bound<'_, PyAny>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        let ax = self.axes_ref(axes_id)?;
        let (projection, center_lon) = match ax.projection {
            plotato_core::AxesProjection::Geo {
                projection,
                center_lon,
                ..
            } => (projection, center_lon),
            _ => (plotato_geo::GeoProjection::PlateCarree, 0.0),
        };
        let lon_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(lon)?;
        let lat_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(lat)?;
        let u_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(u)?;
        let v_v = crate::numpy_extract::extract_1d_or_2d_flat_f64(v)?;
        if lon_v.len() != lat_v.len() || lon_v.len() != u_v.len() || lon_v.len() != v_v.len() {
            return Err(PyValueError::new_err(format!(
                "transform_vectors: lon ({}), lat ({}), u ({}), v ({}) must have equal lengths",
                lon_v.len(),
                lat_v.len(),
                u_v.len(),
                v_v.len()
            )));
        }
        Ok(plotato_geo::transform_vectors(
            &lon_v, &lat_v, &u_v, &v_v, projection, center_lon,
        ))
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
}
