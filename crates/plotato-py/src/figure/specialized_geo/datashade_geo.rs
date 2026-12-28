//! Datashader aggregations, great circles, Tissot indicatrices, north arrow, and scalebar.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
}
