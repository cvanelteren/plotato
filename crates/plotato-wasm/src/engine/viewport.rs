use super::geometry::{
    collect_all_axes_ids, collect_layout_axes_order, compute_taylor_readout, effective_hit_rect,
    find_layout_axes, svg_to_data,
};
use super::{CameraState3D, GeoCoord, Orbit3DEvent, PlotatoEngine, TaylorReadout, ViewportEvent};
use crate::WasmError;
use crate::datashade::{DatashadeBufferOutput, datashade_scatter_with_options_json};
use plotato_core::reactive::{resolve_axis_link_peers, resolve_camera_link_peers};
use plotato_core::{AxesProjection, AxesSpec, scale_forward, scale_inverse};
use plotato_export_svg::render_svg_with_layout;
use plotato_geo::inverse_project_lonlat_shifted;
use plotato_layout::{AxesLayout, solve_layout};

impl PlotatoEngine {
    /// Set the data viewport `(x_min, x_max, y_min, y_max)` for `axes_id` and re-render SVG.
    ///
    /// For `Geo` axes, updates `lonlim` / `latlim` (clamped to `[-180, 180]` and `[-90, 90]`).
    pub fn set_viewport(
        &mut self,
        axes_id: usize,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
    ) -> Result<ViewportEvent, WasmError> {
        if !x_min.is_finite() || !x_max.is_finite() || !y_min.is_finite() || !y_max.is_finite() {
            return Err(WasmError::InvalidViewport(
                "viewport bounds must be finite".to_string(),
            ));
        }
        if (x_max - x_min).abs() < 1e-15 || (y_max - y_min).abs() < 1e-15 {
            return Err(WasmError::InvalidViewport(
                "viewport span must be non-zero".to_string(),
            ));
        }
        let lo_x = x_min.min(x_max);
        let hi_x = x_min.max(x_max);
        let lo_y = y_min.min(y_max);
        let hi_y = y_min.max(y_max);

        let mut next_spec = self.spec.clone();
        let ax = next_spec
            .axes_mut(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;

        let (lonlim_out, latlim_out) = match &mut ax.projection {
            AxesProjection::Geo { lonlim, latlim, .. } => {
                let lon_lo = lo_x.clamp(-180.0, 180.0);
                let lon_hi = hi_x.clamp(-180.0, 180.0);
                let lat_lo = lo_y.clamp(-90.0, 90.0);
                let lat_hi = hi_y.clamp(-90.0, 90.0);
                if (lon_hi - lon_lo).abs() < 1e-9 || (lat_hi - lat_lo).abs() < 1e-9 {
                    return Err(WasmError::InvalidViewport(
                        "geo viewport lon/lat bounds must have non-zero extent".to_string(),
                    ));
                }
                *lonlim = Some((lon_lo, lon_hi));
                *latlim = Some((lat_lo, lat_hi));
                (Some([lon_lo, lon_hi]), Some([lat_lo, lat_hi]))
            }
            AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. } => {
                ax.config.xlim = Some((lo_x, hi_x));
                ax.config.ylim = Some((lo_y, hi_y));
                (None, None)
            }
            _ => {
                ax.config.xlim = Some((lo_x, hi_x));
                ax.config.ylim = Some((lo_y, hi_y));
                (None, None)
            }
        };

        if next_spec.interactive.is_some() {
            let peers = resolve_axis_link_peers(&next_spec, axes_id);
            for (peer_id, link_x, link_y) in peers {
                if let Some(peer_ax) = next_spec.axes_mut(peer_id) {
                    if link_x {
                        peer_ax.config.xlim = Some((lo_x, hi_x));
                    }
                    if link_y {
                        peer_ax.config.ylim = Some((lo_y, hi_y));
                    }
                }
            }
        }

        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let next_value = serde_json::to_value(&next_spec)?;

        let al = find_layout_axes(&next_layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let xlim = [al.x_bounds.0, al.x_bounds.1];
        let ylim = [al.y_bounds.0, al.y_bounds.1];

        self.spec = next_spec;
        self.spec_value = next_value;
        self.layout = next_layout;
        self.active_transition = None;

        Ok(ViewportEvent {
            axes_id,
            xlim,
            ylim,
            lonlim: lonlim_out,
            latlim: latlim_out,
            reset: false,
            svg,
        })
    }

    /// Zoom the viewport of `axes_id` by `factor` (`> 1` zooms in, `< 1` zooms out) around
    /// SVG point `(center_x_pt, center_y_pt)`.
    pub fn zoom_viewport(
        &mut self,
        axes_id: usize,
        factor: f64,
        center_x_pt: f64,
        center_y_pt: f64,
    ) -> Result<ViewportEvent, WasmError> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(WasmError::InvalidViewport(format!(
                "zoom factor must be finite and > 0, got {factor}"
            )));
        }
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;

        if let AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            ..
        } = &ax.projection
        {
            let (lon0, lon1) = lonlim.unwrap_or((-180.0, 180.0));
            let (lat0, lat1) = latlim.unwrap_or((-90.0, 90.0));
            let (dx, dy) = svg_to_data(ax, al, center_x_pt, center_y_pt);
            let (clon, clat) = inverse_project_lonlat_shifted(dx, dy, *projection, *center_lon)
                .unwrap_or((0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)));
            let inv = 1.0 / factor;
            let new_lon0 = (clon - (clon - lon0) * inv).clamp(-180.0, 180.0);
            let new_lon1 = (clon + (lon1 - clon) * inv).clamp(-180.0, 180.0);
            let new_lat0 = (clat - (clat - lat0) * inv).clamp(-90.0, 90.0);
            let new_lat1 = (clat + (lat1 - clat) * inv).clamp(-90.0, 90.0);
            return self.set_viewport(axes_id, new_lon0, new_lon1, new_lat0, new_lat1);
        }

        let (cx_data, cy_data) = svg_to_data(ax, al, center_x_pt, center_y_pt);
        let inv = 1.0 / factor;
        let fx0 = scale_forward(al.x_bounds.0, &ax.config.xscale);
        let fx1 = scale_forward(al.x_bounds.1, &ax.config.xscale);
        let fcx = scale_forward(cx_data, &ax.config.xscale);
        let fy0 = scale_forward(al.y_bounds.0, &ax.config.yscale);
        let fy1 = scale_forward(al.y_bounds.1, &ax.config.yscale);
        let fcy = scale_forward(cy_data, &ax.config.yscale);

        let nx0 = scale_inverse(fcx - (fcx - fx0) * inv, &ax.config.xscale);
        let nx1 = scale_inverse(fcx + (fx1 - fcx) * inv, &ax.config.xscale);
        let ny0 = scale_inverse(fcy - (fcy - fy0) * inv, &ax.config.yscale);
        let ny1 = scale_inverse(fcy + (fy1 - fcy) * inv, &ax.config.yscale);

        self.set_viewport(axes_id, nx0, nx1, ny0, ny1)
    }

    /// Pan the viewport of `axes_id` by `(dx_pt, dy_pt)` in SVG points.
    pub fn pan_viewport(
        &mut self,
        axes_id: usize,
        dx_pt: f64,
        dy_pt: f64,
    ) -> Result<ViewportEvent, WasmError> {
        if !dx_pt.is_finite() || !dy_pt.is_finite() {
            return Err(WasmError::InvalidViewport(
                "pan deltas must be finite".to_string(),
            ));
        }
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let pb = al.plot_box;

        if let AxesProjection::Geo { lonlim, latlim, .. } = &ax.projection {
            let (lon0, lon1) = lonlim.unwrap_or((-180.0, 180.0));
            let (lat0, lat1) = latlim.unwrap_or((-90.0, 90.0));
            let dlon = -(dx_pt / pb.width.max(1.0)) * (lon1 - lon0);
            let dlat = (dy_pt / pb.height.max(1.0)) * (lat1 - lat0);
            let span_lon = lon1 - lon0;
            let span_lat = lat1 - lat0;
            let new_lon0 = (lon0 + dlon).clamp(-180.0, 180.0 - span_lon.min(360.0));
            let new_lat0 = (lat0 + dlat).clamp(-90.0, 90.0 - span_lat.min(180.0));
            return self.set_viewport(
                axes_id,
                new_lon0,
                (new_lon0 + span_lon).min(180.0),
                new_lat0,
                (new_lat0 + span_lat).min(90.0),
            );
        }

        let frac_x = -dx_pt / pb.width.max(1.0);
        let frac_y = dy_pt / pb.height.max(1.0);
        let fx0 = scale_forward(al.x_bounds.0, &ax.config.xscale);
        let fx1 = scale_forward(al.x_bounds.1, &ax.config.xscale);
        let fy0 = scale_forward(al.y_bounds.0, &ax.config.yscale);
        let fy1 = scale_forward(al.y_bounds.1, &ax.config.yscale);
        let sign_x = if ax.config.invert_x { -1.0 } else { 1.0 };
        let sign_y = if ax.config.invert_y { -1.0 } else { 1.0 };
        let dfx = sign_x * frac_x * (fx1 - fx0);
        let dfy = sign_y * frac_y * (fy1 - fy0);

        let nx0 = scale_inverse(fx0 + dfx, &ax.config.xscale);
        let nx1 = scale_inverse(fx1 + dfx, &ax.config.xscale);
        let ny0 = scale_inverse(fy0 + dfy, &ax.config.yscale);
        let ny1 = scale_inverse(fy1 + dfy, &ax.config.yscale);

        self.set_viewport(axes_id, nx0, nx1, ny0, ny1)
    }

    /// Reset viewport (and 3D camera) for `axes_id` (or all axes when `None`) to initial limits.
    pub fn reset_viewport(
        &mut self,
        axes_id: Option<usize>,
    ) -> Result<Vec<ViewportEvent>, WasmError> {
        let mut next_spec = self.spec.clone();
        let target_ids: Vec<usize> = match axes_id {
            Some(id) => {
                if next_spec.axes_ref(id).is_none() {
                    return Err(WasmError::InvalidAxes(id));
                }
                vec![id]
            }
            None => {
                let mut ids = Vec::new();
                collect_all_axes_ids(&next_spec, &mut ids);
                ids
            }
        };

        for &id in &target_ids {
            if let (Some(ax), Some(init)) = (next_spec.axes_mut(id), self.initial_limits.get(&id)) {
                ax.config.xlim = init.xlim;
                ax.config.ylim = init.ylim;
                match &mut ax.projection {
                    AxesProjection::Geo { lonlim, latlim, .. } => {
                        *lonlim = init.lonlim;
                        *latlim = init.latlim;
                    }
                    AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                        if let Some(init_cam) = init.camera_3d.as_ref() {
                            *cam = init_cam.clone();
                        }
                    }
                    _ => {}
                }
            }
        }

        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let next_value = serde_json::to_value(&next_spec)?;

        self.spec = next_spec;
        self.spec_value = next_value;
        self.layout = next_layout;
        self.active_transition = None;

        let mut events = Vec::with_capacity(target_ids.len());
        for &id in &target_ids {
            if let (Some(ax), Some(al)) =
                (self.spec.axes_ref(id), find_layout_axes(&self.layout, id))
            {
                let (lonlim, latlim) = match &ax.projection {
                    AxesProjection::Geo { lonlim, latlim, .. } => {
                        (lonlim.map(|(a, b)| [a, b]), latlim.map(|(a, b)| [a, b]))
                    }
                    _ => (None, None),
                };
                events.push(ViewportEvent {
                    axes_id: id,
                    xlim: [al.x_bounds.0, al.x_bounds.1],
                    ylim: [al.y_bounds.0, al.y_bounds.1],
                    lonlim,
                    latlim,
                    reset: true,
                    svg: svg.clone(),
                });
            }
        }
        Ok(events)
    }

    /// Update 3D or Globe3D camera elevation, azimuth, and optional distance on `axes_id`,
    /// re-rendering crisp vector SVG.
    pub fn orbit_3d(
        &mut self,
        axes_id: usize,
        elev_deg: f64,
        azim_deg: f64,
        distance: Option<f64>,
    ) -> Result<Orbit3DEvent, WasmError> {
        if !elev_deg.is_finite() || !azim_deg.is_finite() {
            return Err(WasmError::InvalidCameraAngle { elev_deg, azim_deg });
        }
        if let Some(d) = distance
            && (!d.is_finite() || d <= 0.1)
        {
            return Err(WasmError::InvalidViewport(format!(
                "3D camera distance must be finite and > 0.1, got {d}"
            )));
        }

        let mut next_spec = self.spec.clone();
        let ax = next_spec
            .axes_mut(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let camera_state = match &mut ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                cam.elev_deg = elev_deg.clamp(-90.0, 90.0);
                cam.azim_deg = azim_deg;
                if let Some(d) = distance {
                    cam.distance = d.clamp(0.5, 20.0);
                }
                CameraState3D::from(&*cam)
            }
            _ => return Err(WasmError::NotThreeD(axes_id)),
        };

        if next_spec.interactive.is_some() {
            let peers = resolve_camera_link_peers(&next_spec, axes_id);
            for (peer_id, sync_dist, sync_fov) in peers {
                if let Some(peer_ax) = next_spec.axes_mut(peer_id) {
                    match &mut peer_ax.projection {
                        AxesProjection::ThreeD(cam)
                        | AxesProjection::Globe3D { camera: cam, .. } => {
                            cam.elev_deg = camera_state.elev_deg;
                            cam.azim_deg = camera_state.azim_deg;
                            if sync_dist {
                                cam.distance = camera_state.distance;
                            }
                            if sync_fov {
                                cam.fov_deg = camera_state.fov_deg;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        next_spec.validate()?;
        let next_layout = solve_layout(&next_spec)?;
        let svg = render_svg_with_layout(&next_spec, &next_layout)?;
        let next_value = serde_json::to_value(&next_spec)?;

        self.spec = next_spec;
        self.spec_value = next_value;
        self.layout = next_layout;
        self.active_transition = None;

        Ok(Orbit3DEvent {
            axes_id,
            camera: camera_state,
            reset: false,
            svg,
        })
    }

    /// Inverse-project a figure SVG point `(x_pt, y_pt)` on a `Geo` axes to `(lon, lat)` degrees.
    pub fn unproject_geo(
        &self,
        axes_id: usize,
        x_pt: f64,
        y_pt: f64,
    ) -> Result<Option<GeoCoord>, WasmError> {
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } = &ax.projection
        else {
            return Err(WasmError::InvalidProjection {
                axes_id,
                expected: "Geo",
            });
        };
        let (dx, dy) = svg_to_data(ax, al, x_pt, y_pt);
        Ok(
            inverse_project_lonlat_shifted(dx, dy, *projection, *center_lon)
                .map(|(lon, lat)| GeoCoord { lon, lat }),
        )
    }

    /// Compute Taylor diagram correlation, standard deviation, and optional RMSD readout
    /// at a figure SVG point `(x_pt, y_pt)` on a `Taylor` axes.
    pub fn taylor_readout(
        &self,
        axes_id: usize,
        x_pt: f64,
        y_pt: f64,
    ) -> Result<Option<TaylorReadout>, WasmError> {
        let ax = self
            .spec
            .axes_ref(axes_id)
            .ok_or(WasmError::InvalidAxes(axes_id))?;
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let AxesProjection::Taylor { ref_std, .. } = &ax.projection else {
            return Err(WasmError::InvalidProjection {
                axes_id,
                expected: "Taylor",
            });
        };
        let (dx, dy) = svg_to_data(ax, al, x_pt, y_pt);
        Ok(compute_taylor_readout(dx, dy, *ref_std))
    }

    /// Aggregate a point cloud into an RGBA8 Datashader pixel buffer using the axes' current
    /// viewport bounds unless explicit `x_range` / `y_range` are supplied in `options_json`.
    #[allow(clippy::too_many_arguments)]
    pub fn datashade_on_axes(
        &self,
        axes_id: usize,
        xs: &[f64],
        ys: &[f64],
        width: usize,
        height: usize,
        colormap: &str,
        options_json: Option<&str>,
    ) -> Result<DatashadeBufferOutput, WasmError> {
        let al = find_layout_axes(&self.layout, axes_id).ok_or(WasmError::InvalidAxes(axes_id))?;
        let mut opts = match options_json.map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => serde_json::from_str::<crate::datashade::ClientDatashadeOptions>(raw)?,
            None => crate::datashade::ClientDatashadeOptions::default(),
        };
        if opts.x_range.is_none() {
            opts.x_range = Some([al.x_bounds.0, al.x_bounds.1]);
        }
        if opts.y_range.is_none() {
            opts.y_range = Some([al.y_bounds.0, al.y_bounds.1]);
        }
        let merged = serde_json::to_string(&opts)?;
        datashade_scatter_with_options_json(xs, ys, width, height, colormap, Some(&merged))
    }

    pub(super) fn find_axes_at(&self, x_pt: f64, y_pt: f64) -> Option<(&AxesSpec, &AxesLayout)> {
        let mut flat = Vec::new();
        for al in &self.layout.axes {
            collect_layout_axes_order(al, &mut flat);
        }
        for al in flat.into_iter().rev() {
            let Some(ax) = self.spec.axes_ref(al.axes_id) else {
                continue;
            };
            let hit_rect = effective_hit_rect(ax, al);
            if x_pt >= hit_rect.x
                && x_pt <= hit_rect.right()
                && y_pt >= hit_rect.y
                && y_pt <= hit_rect.bottom()
            {
                return Some((ax, al));
            }
        }
        None
    }
}
