//! Astronomical WCS projection, overlays, beams, scalebars, and coordinate transforms.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
    #[allow(clippy::type_complexity)]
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
    #[allow(clippy::type_complexity)]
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
}
