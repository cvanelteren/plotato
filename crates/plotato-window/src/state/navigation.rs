use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use plotato_core::reactive::ReactiveRuntime;
use plotato_core::{AxesProjection, FigureSpec};
use plotato_layout::{LayoutResult, Rect, solve_layout};

use super::bounds::{
    capture_spec_snapshot, inverse_project_geo, pan_bounds_scaled, write_coord, zoom_bounds_scaled,
};
use super::{HoveredPoint, ViewerState};
#[cfg(test)]
use crate::WindowError;
use crate::camera::{
    orbit_camera_arcball, propagate_camera_links, zoom_camera_distance, zoom_camera_fov,
};
#[cfg(test)]
use crate::export::export_spec_to_path_bytes;
use crate::export::{ExportFormat, export_clean_json_to_dir, export_spec_format};
use crate::selection::canvas_to_data_2d;

impl ViewerState {
    #[cfg(test)]
    /// Apply a drag delta to a locked `axes_id` without running `solve_layout` (`O(1)` per event).
    pub fn drag_locked(&mut self, axes_id: usize, pb: Rect, dx_pt: f64, dy_pt: f64) -> bool {
        let cx = pb.center_x();
        let cy = pb.center_y();
        self.drag_locked_from(axes_id, pb, (cx, cy), (cx + dx_pt, cy + dy_pt))
    }

    /// Apply a pointer drag from `prev_pt` to `cur_pt` on a locked `axes_id` without running
    /// `solve_layout`, using Shoemake arcball orbit for 3D/Globe3D and propagating linked views.
    pub(crate) fn drag_locked_from(
        &mut self,
        axes_id: usize,
        pb: Rect,
        prev_pt: (f64, f64),
        cur_pt: (f64, f64),
    ) -> bool {
        let dx_pt = cur_pt.0 - prev_pt.0;
        let dy_pt = cur_pt.1 - prev_pt.1;
        if !dx_pt.is_finite() || !dy_pt.is_finite() || (dx_pt.abs() < 1e-9 && dy_pt.abs() < 1e-9) {
            return false;
        }
        let fallback_bounds = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.x_bounds, a.y_bounds));
        let Some((fallback_x, fallback_y)) = fallback_bounds else {
            return false;
        };

        let mut is_3d = false;
        let changed = {
            let Some(ax) = self.current_spec.axes_mut(axes_id) else {
                return false;
            };
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    is_3d = true;
                    orbit_camera_arcball(cam, pb, prev_pt, cur_pt)
                }
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if pb.width <= 0.0 || pb.height <= 0.0 {
                        return false;
                    }
                    let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                    let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                    let mut dtx = -dx_pt / pb.width;
                    let mut dty = dy_pt / pb.height;
                    if ax.config.invert_x {
                        dtx = -dtx;
                    }
                    if ax.config.invert_y {
                        dty = -dty;
                    }
                    let new_x = pan_bounds_scaled(x_bounds, dtx, &ax.config.xscale);
                    let new_y = pan_bounds_scaled(y_bounds, dty, &ax.config.yscale);
                    if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                        ax.config.xlim = Some(xlim);
                        ax.config.ylim = Some(ylim);
                        true
                    } else {
                        false
                    }
                }
                AxesProjection::Polar
                | AxesProjection::Geo { .. }
                | AxesProjection::Taylor { .. } => false,
            }
        };

        if changed {
            if is_3d {
                propagate_camera_links(&mut self.current_spec, axes_id);
            } else {
                self.propagate_axis_links(axes_id);
            }
            self.invalidate_render(true);
        }
        changed
    }

    /// Return the `axes_id` whose `plot_box` contains canvas point `(x_pt, y_pt)`.
    pub(crate) fn hit_test_axes(&self, x_pt: f64, y_pt: f64) -> Option<usize> {
        if !x_pt.is_finite() || !y_pt.is_finite() {
            return None;
        }
        self.layout.axes.iter().find_map(|al| {
            let pb = al.plot_box;
            if pb.width > 0.0
                && pb.height > 0.0
                && x_pt >= pb.x
                && x_pt <= pb.right()
                && y_pt >= pb.y
                && y_pt <= pb.bottom()
            {
                Some(al.axes_id)
            } else {
                None
            }
        })
    }

    /// Update `cursor_readout` and `hovered_point` for canvas point `(x_pt, y_pt)`.
    pub(crate) fn update_cursor(&mut self, x_pt: f64, y_pt: f64) {
        let _ = self.update_cursor_changed(x_pt, y_pt);
    }

    /// Update `cursor_readout` and `hovered_point`, returning `true` when either changed.
    /// Reuses the `cursor_readout` buffer across hover events to avoid per-move allocations.
    pub(crate) fn update_cursor_changed(&mut self, x_pt: f64, y_pt: f64) -> bool {
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            let changed = self.cursor_readout.is_some() || self.hovered_point.is_some();
            self.cursor_readout = None;
            self.hovered_point = None;
            return changed;
        };
        let Some(al) = self.layout.axes.iter().find(|a| a.axes_id == axes_id) else {
            let changed = self.cursor_readout.is_some() || self.hovered_point.is_some();
            self.cursor_readout = None;
            self.hovered_point = None;
            return changed;
        };
        let Some(ax) = self.current_spec.axes_ref(axes_id) else {
            let changed = self.cursor_readout.is_some() || self.hovered_point.is_some();
            self.cursor_readout = None;
            self.hovered_point = None;
            return changed;
        };

        let mut next_hovered: Option<HoveredPoint> = None;
        let mut buf = self.cursor_readout.take().unwrap_or_default();
        let prev_len = buf.len();
        let prev_hash = if prev_len > 0 {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &b in buf.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            Some(h)
        } else {
            None
        };
        buf.clear();

        let has_readout = match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                let _ = write!(
                    buf,
                    "elev={:.1}°, azim={:.1}°, dist={:.2}",
                    cam.elev_deg, cam.azim_deg, cam.distance
                );
                true
            }
            AxesProjection::Cartesian2D => {
                if let Some((x, y)) = canvas_to_data_2d(al, ax, x_pt, y_pt) {
                    let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
                    let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
                    let x_span = (x_bounds.1 - x_bounds.0).abs();
                    let y_span = (y_bounds.1 - y_bounds.0).abs();
                    next_hovered = self.nearest_data_point(axes_id, x, y, x_span, y_span);
                    buf.push_str("x=");
                    write_coord(&mut buf, x);
                    buf.push_str(", y=");
                    write_coord(&mut buf, y);
                    true
                } else {
                    false
                }
            }
            AxesProjection::Wcs(wcs) => {
                if let Some((px, py)) = canvas_to_data_2d(al, ax, x_pt, y_pt) {
                    if let Some((ra, dec)) = wcs.pixel_to_world(px, py) {
                        if wcs.is_equatorial() {
                            let _ = write!(
                                buf,
                                "RA={}, Dec={}  (px={:.1}, {:.1})",
                                plotato_core::format_ra_sexagesimal(ra, 1.0 / 240.0),
                                plotato_core::format_dec_sexagesimal(dec, 1.0 / 3600.0),
                                px,
                                py
                            );
                        } else {
                            let _ =
                                write!(buf, "lon={ra:.3}°, lat={dec:+.3}°  (px={px:.1}, {py:.1})");
                        }
                    } else {
                        let _ = write!(buf, "px={px:.1}, py={py:.1}");
                    }
                    true
                } else {
                    false
                }
            }
            AxesProjection::Polar => {
                let pb = al.plot_box;
                let dx = x_pt - pb.center_x();
                let dy = pb.center_y() - y_pt;
                let radius = (0.5 * pb.width.min(pb.height) * 0.80).max(1.0);
                let r_frac = (dx.hypot(dy) / radius).clamp(0.0, 2.0);
                let (r_min, r_max) = ax.config.ylim.unwrap_or(al.y_bounds);
                let r = r_min + r_frac * (r_max - r_min);
                let theta0_rad = ax.config.polar.theta0_deg.to_radians();
                let theta_dir = if ax.config.polar.theta_dir < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                let theta_deg = ((dy.atan2(dx) - theta0_rad) * theta_dir)
                    .to_degrees()
                    .rem_euclid(360.0);
                buf.push_str("r=");
                write_coord(&mut buf, r);
                let _ = write!(buf, ", θ={theta_deg:.1}°");
                true
            }
            AxesProjection::Geo {
                projection,
                center_lon,
                lonlim,
                latlim,
                boundinglat,
                ..
            } => {
                let pb = al.plot_box;
                if pb.width <= 0.0 || pb.height <= 0.0 {
                    false
                } else {
                    let mut tx = (x_pt - pb.x) / pb.width;
                    let mut ty = 1.0 - (y_pt - pb.y) / pb.height;
                    if ax.config.invert_x {
                        tx = 1.0 - tx;
                    }
                    if ax.config.invert_y {
                        ty = 1.0 - ty;
                    }
                    let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
                    let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
                    let mx = x_bounds.0 + tx * (x_bounds.1 - x_bounds.0);
                    let my = y_bounds.0 + ty * (y_bounds.1 - y_bounds.0);
                    let proj_name = projection.canonical_name();
                    if let Some((lon, lat)) = inverse_project_geo(
                        mx,
                        my,
                        *projection,
                        *center_lon,
                        *lonlim,
                        *latlim,
                        *boundinglat,
                    ) {
                        let _ = write!(buf, "lon={lon:.2}°, lat={lat:+.2}° ({proj_name})");
                    } else {
                        buf.push_str("x=");
                        write_coord(&mut buf, mx);
                        buf.push_str(", y=");
                        write_coord(&mut buf, my);
                        let _ = write!(buf, " ({proj_name})");
                    }
                    true
                }
            }
            AxesProjection::Taylor {
                quadrant, std_max, ..
            } => {
                let (cx, cy, outer_r) =
                    plotato_render_wgpu::taylor_circle_geometry(al.plot_box, *quadrant);
                let smax = std_max
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or_else(|| al.y_bounds.1.abs().max(1e-12));
                if outer_r > 0.0 {
                    let dx = x_pt - cx;
                    let dy = cy - y_pt;
                    let dist = dx.hypot(dy);
                    let r_data = (dist / outer_r) * smax;
                    let corr = if dist > 1e-12 {
                        let c = (dx / dist).clamp(-1.0, 1.0);
                        if *quadrant == 1 { c.max(0.0) } else { c }
                    } else {
                        1.0
                    };
                    buf.push_str("r (std)=");
                    write_coord(&mut buf, r_data);
                    let _ = write!(buf, ", corr={corr:.3}");
                    true
                } else {
                    false
                }
            }
        };

        let readout_changed = if has_readout {
            let mut next_hash = 0xcbf2_9ce4_8422_2325u64;
            for &b in buf.as_bytes() {
                next_hash ^= u64::from(b);
                next_hash = next_hash.wrapping_mul(0x0100_0000_01b3);
            }
            let same = prev_hash == Some(next_hash) && prev_len == buf.len();
            self.cursor_readout = Some(buf);
            !same
        } else {
            self.cursor_readout = None;
            prev_hash.is_some()
        };
        let hovered_changed = self.hovered_point != next_hovered;
        self.hovered_point = next_hovered;
        readout_changed || hovered_changed
    }

    /// Shift+Scroll FOV zoom on 3D / Globe3D subplots without running `solve_layout`.
    pub(crate) fn zoom_fov_at_fast(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
            return false;
        }
        let factor = factor.clamp(0.1, 10.0);
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            return false;
        };
        let changed = match self.current_spec.axes_mut(axes_id) {
            Some(ax) => match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    zoom_camera_fov(cam, factor)
                }
                _ => false,
            },
            None => false,
        };
        if changed {
            propagate_camera_links(&mut self.current_spec, axes_id);
            self.invalidate_render(false);
        }
        changed
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor` without running `solve_layout`.
    pub(crate) fn zoom_at_fast(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 || (factor - 1.0).abs() < 1e-9 {
            return false;
        }
        let factor = factor.clamp(0.1, 10.0);
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            return false;
        };
        let Some((pb, fallback_x, fallback_y)) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| (a.plot_box, a.x_bounds, a.y_bounds))
        else {
            return false;
        };

        let mut is_3d = false;
        let mut is_2d = false;
        let changed = {
            let Some(ax) = self.current_spec.axes_mut(axes_id) else {
                return false;
            };
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    is_3d = true;
                    zoom_camera_distance(cam, factor)
                }
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                    if pb.width <= 0.0 || pb.height <= 0.0 {
                        return false;
                    }
                    let x_bounds = ax.config.xlim.unwrap_or(fallback_x);
                    let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                    let mut tx = ((x_pt - pb.x) / pb.width).clamp(0.0, 1.0);
                    let mut ty = (1.0 - (y_pt - pb.y) / pb.height).clamp(0.0, 1.0);
                    if ax.config.invert_x {
                        tx = 1.0 - tx;
                    }
                    if ax.config.invert_y {
                        ty = 1.0 - ty;
                    }
                    let new_x = zoom_bounds_scaled(x_bounds, tx, factor, &ax.config.xscale);
                    let new_y = zoom_bounds_scaled(y_bounds, ty, factor, &ax.config.yscale);
                    if let (Some(xlim), Some(ylim)) = (new_x, new_y) {
                        ax.config.xlim = Some(xlim);
                        ax.config.ylim = Some(ylim);
                        is_2d = true;
                        true
                    } else {
                        false
                    }
                }
                AxesProjection::Polar => {
                    let y_bounds = ax.config.ylim.unwrap_or(fallback_y);
                    let r_max = (y_bounds.1 * factor).clamp(1e-6, 1e12);
                    ax.config.ylim = Some((y_bounds.0.min(0.0), r_max));
                    true
                }
                AxesProjection::Geo { .. } | AxesProjection::Taylor { .. } => false,
            }
        };

        if changed {
            if is_3d {
                propagate_camera_links(&mut self.current_spec, axes_id);
            } else if is_2d {
                self.propagate_axis_links(axes_id);
            }
            self.invalidate_render(true);
        }
        changed
    }

    #[cfg(test)]
    /// Zoom the subplot under `(x_pt, y_pt)` by `factor`, pushing undo history and re-solving layout.
    pub fn zoom_at(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        let before = self.capture_view_snapshot();
        if !self.zoom_at_fast(x_pt, y_pt, factor) {
            return false;
        }
        self.push_snapshot_internal(before);
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
            self.layout_dirty = false;
        }
        self.update_cursor(x_pt, y_pt);
        true
    }

    #[cfg(test)]
    /// Drag interaction starting at `(start_x_pt, start_y_pt)` with delta `(dx_pt, dy_pt)`.
    pub fn drag(&mut self, start_x_pt: f64, start_y_pt: f64, dx_pt: f64, dy_pt: f64) -> bool {
        let Some(axes_id) = self.hit_test_axes(start_x_pt, start_y_pt) else {
            return false;
        };
        let Some(pb) = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == axes_id)
            .map(|a| a.plot_box)
        else {
            return false;
        };
        let before = self.capture_view_snapshot();
        if !self.drag_locked_from(
            axes_id,
            pb,
            (start_x_pt, start_y_pt),
            (start_x_pt + dx_pt, start_y_pt + dy_pt),
        ) {
            return false;
        }
        self.push_snapshot_internal(before);
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
            self.layout_dirty = false;
        }
        self.update_cursor(start_x_pt + dx_pt, start_y_pt + dy_pt);
        true
    }

    #[cfg(test)]
    /// Replace the active figure specification with `new_spec` (e.g. from `--watch` or IPC).
    pub fn replace_spec(&mut self, new_spec: FigureSpec) -> Result<(), WindowError> {
        let layout = solve_layout(&new_spec)?;
        self.replace_spec_with_layout(new_spec, layout);
        Ok(())
    }

    pub(crate) fn replace_spec_with_layout(&mut self, new_spec: FigureSpec, layout: LayoutResult) {
        self.reactive = ReactiveRuntime::new(new_spec.clone()).ok();
        self.original_spec = new_spec.clone();
        self.current_spec = new_spec;
        self.layout = layout;
        self.cursor_readout = None;
        self.hovered_point = None;
        self.selection.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.applied_controls.clear();
        self.layout_dirty = false;
        self.invalidate_data_and_render(false);
        self.status_message = Some("Live updated".to_string());
    }

    /// Restore `current_spec` back to `original_spec`.
    pub(crate) fn reset_view(&mut self) {
        let before = self.capture_view_snapshot();
        let original_snap = capture_spec_snapshot(&self.original_spec);
        if before != original_snap {
            self.push_snapshot_internal(before);
        }
        self.current_spec = self.original_spec.clone();
        if let Some(ref mut rt) = self.reactive {
            let _ = rt.reset();
        }
        self.applied_controls.clear();
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
            self.layout_dirty = false;
        }
        self.invalidate_data_and_render(false);
        self.hovered_point = None;
        self.selection.clear();
        self.status_message = Some("View reset".to_string());
    }

    /// Toggle between `wgpu-fast` and `wgpu-quality`.
    pub(crate) fn toggle_quality(&mut self) {
        self.fast_mode = !self.fast_mode;
        self.invalidate_render(false);
        self.status_message = Some(format!("Mode: {}", self.backend_label()));
    }

    /// Toggle `grid_x`/`grid_y` on all 2D, WCS, and Polar axes.
    pub(crate) fn toggle_grid(&mut self) {
        let next = !self.is_grid_enabled();
        let mut changed = false;
        for ax in &mut self.current_spec.axes {
            match ax.projection {
                AxesProjection::Cartesian2D | AxesProjection::Wcs(_) | AxesProjection::Polar => {
                    ax.config.grid_x = Some(next);
                    ax.config.grid_y = Some(next);
                    changed = true;
                }
                AxesProjection::ThreeD(_)
                | AxesProjection::Geo { .. }
                | AxesProjection::Globe3D { .. }
                | AxesProjection::Taylor { .. } => {}
            }
        }
        if changed {
            if let Ok(layout) = solve_layout(&self.current_spec) {
                self.layout = layout;
                self.layout_dirty = false;
            }
            self.invalidate_render(false);
        }
        self.status_message = Some(if next { "Grid: ON" } else { "Grid: OFF" }.to_string());
    }

    #[cfg(test)]
    /// Export the current figure view in `format` into `dir` using a non-clobbering filename.
    pub fn export_current_view(
        &mut self,
        format: ExportFormat,
        dir: &Path,
    ) -> Result<PathBuf, String> {
        self.export_current_view_with_bytes(format, dir)
            .map(|(path, _)| path)
    }

    /// Export the current figure view in `format` into `dir`, returning `(path, bytes_written)`.
    pub(crate) fn export_current_view_with_bytes(
        &mut self,
        format: ExportFormat,
        dir: &Path,
    ) -> Result<(PathBuf, usize), String> {
        match export_spec_format(&self.current_spec, format, dir, self.dpi) {
            Ok((path, bytes, toast)) => {
                self.status_message = Some(toast);
                Ok((path, bytes))
            }
            Err(err) => {
                let msg = err.to_string();
                self.status_message = Some(format!("Export error: {msg}"));
                Err(msg)
            }
        }
    }

    /// Export a clean archival `FigureSpec` JSON (interactive metadata stripped) into `dir`.
    pub(crate) fn export_clean_json(&mut self, dir: &Path) -> Result<(PathBuf, usize), String> {
        match export_clean_json_to_dir(&self.current_spec, dir) {
            Ok((path, bytes, toast)) => {
                self.status_message = Some(toast);
                Ok((path, bytes))
            }
            Err(err) => {
                let msg = err.to_string();
                self.status_message = Some(format!("Export error: {msg}"));
                Err(msg)
            }
        }
    }

    #[cfg(test)]
    fn default_export_dir(&self) -> PathBuf {
        self.export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    }

    #[cfg(test)]
    pub fn export_default_png(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Png, &dir)
    }

    #[cfg(test)]
    pub fn export_default_svg(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Svg, &dir)
    }

    #[cfg(test)]
    pub fn export_default_pdf(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Pdf, &dir)
    }

    #[cfg(test)]
    /// Export the current figure to `.svg`, `.pdf`, `.typ`, `.tif`/`.tiff`, `.html`, `.png`, or `.json`.
    pub fn export_to_path(&self, path: &Path) -> Result<String, WindowError> {
        let bytes_written = export_spec_to_path_bytes(&self.current_spec, path, self.dpi, None)?;
        Ok(format!(
            "Saved {} ({:.1} KB)",
            path.display(),
            bytes_written as f64 / 1024.0
        ))
    }
}
