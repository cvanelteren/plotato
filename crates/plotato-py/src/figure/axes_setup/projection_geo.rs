//! Geographic projection setup and configuration.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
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
        lat2 = None,
        lon_label_sides = None,
        lat_label_sides = None,
        rotate_labels = None,
        lon_lines = None,
        lat_lines = None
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
        lon_label_sides: Option<&str>,
        lat_label_sides: Option<&str>,
        rotate_labels: Option<bool>,
        lon_lines: Option<Vec<f64>>,
        lat_lines: Option<Vec<f64>>,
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
        let parsed_lon_sides = match lon_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => None,
            Some(s) => Some(
                plotato_core::GeoLabelSides::from_side_str(s, true).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lon_label_sides: {s:?}"))
                })?,
            ),
            None => None,
        };
        let parsed_lat_sides = match lat_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => None,
            Some(s) => Some(
                plotato_core::GeoLabelSides::from_side_str(s, false).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lat_label_sides: {s:?}"))
                })?,
            ),
            None => None,
        };
        if let Some(ref vals) = lon_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lon_lines values must be finite"));
        }
        if let Some(ref vals) = lat_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lat_lines values must be finite"));
        }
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
            lon_label_sides: parsed_lon_sides,
            lat_label_sides: parsed_lat_sides,
            rotate_labels: rotate_labels.unwrap_or(false),
            lon_lines,
            lat_lines,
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
        basemap = None,
        lon_label_sides = None,
        lat_label_sides = None,
        rotate_labels = None,
        lon_lines = None,
        lat_lines = None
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
        lon_label_sides: Option<&str>,
        lat_label_sides: Option<&str>,
        rotate_labels: Option<bool>,
        lon_lines: Option<Vec<f64>>,
        lat_lines: Option<Vec<f64>>,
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

        let parsed_lon_sides = match lon_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => {
                Some(None)
            }
            Some(s) => Some(Some(
                plotato_core::GeoLabelSides::from_side_str(s, true).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lon_label_sides: {s:?}"))
                })?,
            )),
            None => None,
        };
        let parsed_lat_sides = match lat_label_sides {
            Some(s) if matches!(s.trim().to_ascii_lowercase().as_str(), "default" | "auto") => {
                Some(None)
            }
            Some(s) => Some(Some(
                plotato_core::GeoLabelSides::from_side_str(s, false).ok_or_else(|| {
                    PyValueError::new_err(format!("invalid lat_label_sides: {s:?}"))
                })?,
            )),
            None => None,
        };
        if let Some(ref vals) = lon_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lon_lines values must be finite"));
        }
        if let Some(ref vals) = lat_lines
            && vals.iter().any(|v| !v.is_finite())
        {
            return Err(PyValueError::new_err("lat_lines values must be finite"));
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
            lon_label_sides: lls_field,
            lat_label_sides: lats_sides_field,
            rotate_labels: rot_lbl_field,
            lon_lines: lon_lines_field,
            lat_lines: lat_lines_field,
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
        if let Some(sides_opt) = parsed_lon_sides {
            *lls_field = sides_opt;
        }
        if let Some(sides_opt) = parsed_lat_sides {
            *lats_sides_field = sides_opt;
        }
        if let Some(v) = rotate_labels {
            *rot_lbl_field = v;
        }
        if let Some(vals) = lon_lines {
            *lon_lines_field = if vals.is_empty() { None } else { Some(vals) };
        } else if lon_step.is_some() {
            *lon_lines_field = None;
        }
        if let Some(vals) = lat_lines {
            *lat_lines_field = if vals.is_empty() { None } else { Some(vals) };
        } else if lat_step.is_some() {
            *lat_lines_field = None;
        }
        Ok(())
    }
}
