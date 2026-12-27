//! Pure-Rust, display-independent interactive state engine for the Plotato desktop viewer.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use plotato_core::reactive::{
    ParamValue, ReactiveEffect, ReactiveRuntime, UpdateTier, resolve_axis_link_peers,
};
use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, GeoProjection, RenderOptions, ScaleKind, SeriesSpec,
    StreamDeltaBatch, apply_json_patch_spec, scale_forward, scale_inverse,
};
use plotato_geo::inverse_project_lonlat;
use plotato_layout::{LayoutResult, Rect, solve_layout};
use plotato_render_wgpu::RgbaImage;

use crate::WindowError;
use crate::camera::{
    orbit_camera_arcball, propagate_camera_links, zoom_camera_distance, zoom_camera_fov,
};
pub use crate::export::{ExportFormat, next_available_export_path};
use crate::export::{export_clean_json_to_dir, export_spec_format, export_spec_to_path_bytes};
use crate::ipc::apply_stream_delta_batch;
use crate::selection::{InteractionTool, SelectionState, canvas_to_data_2d};

/// Default interactive rendering DPI (200 DPI for crisp HiDPI publication text & lines).
pub const DEFAULT_VIEWER_DPI: f64 = 200.0;

/// Default maximum number of view snapshots retained in the undo/redo history stacks.
pub const DEFAULT_VIEW_HISTORY_CAP: usize = 64;

/// Default normalized screen tolerance (3% of axis span) for snapping hover tooltips to data points.
pub const DEFAULT_HOVER_SNAP_TOLERANCE: f64 = 0.03;

/// Per-axes view snapshot stored in the navigation history stack.
#[derive(Debug, Clone, PartialEq)]
pub struct AxesViewSnapshot {
    pub axes_id: usize,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub camera: Option<Camera3D>,
}

/// Complete figure view snapshot (all subplot limits and 3D cameras) for undo/redo navigation.
#[derive(Debug, Clone, PartialEq)]
pub struct ViewSnapshot {
    pub axes: Vec<AxesViewSnapshot>,
}

/// Nearest data point snapped to the cursor on a 2D subplot.
#[derive(Debug, Clone, PartialEq)]
pub struct HoveredPoint {
    pub axes_id: usize,
    pub series_index: usize,
    pub series_label: Option<String>,
    pub point_index: usize,
    pub x: f64,
    pub y: f64,
    /// Normalized Euclidean distance in axis-span units.
    pub normalized_distance: f64,
}

impl HoveredPoint {
    /// Format a compact HUD readout such as `Signal[2]: (2.0000, 1.8000)`.
    pub fn format_readout(&self) -> String {
        let label = self
            .series_label
            .as_deref()
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("series {}", self.series_index));
        format!(
            "{label}[{}]: ({}, {})",
            self.point_index,
            format_coord(self.x),
            format_coord(self.y)
        )
    }
}

/// Pure-Rust interactive viewer state engine.
///
/// Manages the original and modified [`FigureSpec`], cached [`LayoutResult`],
/// [`ReactiveRuntime`] control state, [`InteractionTool`] / [`SelectionState`],
/// linked 2D axes & 3D cameras, undo/redo navigation history, and multi-format
/// publication export without requiring a windowing display.
#[derive(Debug, Clone)]
pub struct ViewerState {
    pub original_spec: FigureSpec,
    pub current_spec: FigureSpec,
    pub layout: LayoutResult,
    pub fast_mode: bool,
    pub dpi: f64,
    pub last_render_ms: f64,
    pub status_message: Option<String>,
    pub cursor_readout: Option<String>,
    pub hovered_point: Option<HoveredPoint>,
    pub export_dir: Option<PathBuf>,
    pub tool: InteractionTool,
    pub selection: SelectionState,
    reactive: Option<ReactiveRuntime>,
    undo_stack: VecDeque<ViewSnapshot>,
    redo_stack: VecDeque<ViewSnapshot>,
    history_cap: usize,
}

impl ViewerState {
    /// Construct a new viewer state from a [`FigureSpec`], solving its initial layout.
    pub fn new(spec: FigureSpec) -> Result<Self, WindowError> {
        let layout = solve_layout(&spec)?;
        let reactive = ReactiveRuntime::new(spec.clone()).ok();
        Ok(Self {
            original_spec: spec.clone(),
            current_spec: spec,
            layout,
            fast_mode: false,
            dpi: DEFAULT_VIEWER_DPI,
            last_render_ms: 0.0,
            status_message: None,
            cursor_readout: None,
            hovered_point: None,
            export_dir: None,
            tool: InteractionTool::PanOrbit,
            selection: SelectionState::new(),
            reactive,
            undo_stack: VecDeque::new(),
            redo_stack: VecDeque::new(),
            history_cap: DEFAULT_VIEW_HISTORY_CAP,
        })
    }

    /// Configure a custom directory for quick default exports.
    pub fn with_export_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.export_dir = Some(dir.into());
        self
    }

    /// Configure the maximum number of snapshots retained in the undo/redo stacks.
    pub fn with_history_cap(mut self, cap: usize) -> Self {
        self.set_history_cap(cap);
        self
    }

    /// Update the maximum number of snapshots retained in the undo/redo stacks.
    pub fn set_history_cap(&mut self, cap: usize) {
        self.history_cap = cap;
        while self.undo_stack.len() > cap {
            self.undo_stack.pop_front();
        }
        while self.redo_stack.len() > cap {
            self.redo_stack.pop_front();
        }
    }

    pub fn history_cap(&self) -> usize {
        self.history_cap
    }

    pub fn undo_len(&self) -> usize {
        self.undo_stack.len()
    }

    pub fn redo_len(&self) -> usize {
        self.redo_stack.len()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    /// Capture a snapshot of all subplot view limits and 3D cameras in `current_spec`.
    pub fn capture_view_snapshot(&self) -> ViewSnapshot {
        capture_spec_snapshot(&self.current_spec)
    }

    /// Push the current view state onto the undo stack and clear the redo stack.
    pub fn push_view_snapshot(&mut self) {
        let snapshot = self.capture_view_snapshot();
        self.push_snapshot_internal(snapshot);
    }

    pub(crate) fn push_snapshot_before_mutation(&mut self, snapshot: ViewSnapshot) {
        self.push_snapshot_internal(snapshot);
    }

    fn push_snapshot_internal(&mut self, snapshot: ViewSnapshot) {
        if self.history_cap == 0 {
            return;
        }
        if self.undo_stack.back() == Some(&snapshot) {
            return;
        }
        while self.undo_stack.len() >= self.history_cap {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(snapshot);
        self.redo_stack.clear();
    }

    fn apply_view_snapshot(&mut self, snapshot: &ViewSnapshot) {
        for entry in &snapshot.axes {
            let Some(ax) = self.current_spec.axes_mut(entry.axes_id) else {
                continue;
            };
            ax.config.xlim = entry.xlim;
            ax.config.ylim = entry.ylim;
            if let Some(ref cam) = entry.camera {
                match &mut ax.projection {
                    AxesProjection::ThreeD(existing)
                    | AxesProjection::Globe3D {
                        camera: existing, ..
                    } => {
                        *existing = cam.clone();
                    }
                    _ => {}
                }
            }
        }
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
    }

    /// Restore the most recent prior view from the undo stack.
    pub fn undo_view(&mut self) -> bool {
        let Some(prev) = self.undo_stack.pop_back() else {
            return false;
        };
        let current = self.capture_view_snapshot();
        if self.history_cap > 0 {
            while self.redo_stack.len() >= self.history_cap {
                self.redo_stack.pop_front();
            }
            self.redo_stack.push_back(current);
        }
        self.apply_view_snapshot(&prev);
        self.hovered_point = None;
        self.status_message = Some("View: Back".to_string());
        true
    }

    /// Re-apply the most recently undone view from the redo stack.
    pub fn redo_view(&mut self) -> bool {
        let Some(next) = self.redo_stack.pop_back() else {
            return false;
        };
        let current = self.capture_view_snapshot();
        if self.history_cap > 0 {
            while self.undo_stack.len() >= self.history_cap {
                self.undo_stack.pop_front();
            }
            self.undo_stack.push_back(current);
        }
        self.apply_view_snapshot(&next);
        self.hovered_point = None;
        self.status_message = Some("View: Forward".to_string());
        true
    }

    pub fn cursor_readout(&self) -> Option<&str> {
        self.cursor_readout.as_deref()
    }

    pub fn hovered_point(&self) -> Option<&HoveredPoint> {
        self.hovered_point.as_ref()
    }

    pub fn status_message(&self) -> Option<&str> {
        self.status_message.as_deref()
    }

    /// Return `true` when the active figure defines at least one declarative interactive control.
    pub fn has_controls(&self) -> bool {
        self.current_spec
            .interactive
            .as_ref()
            .is_some_and(|i| !i.controls.is_empty())
    }

    /// Return the active [`ParamValue`] for `control_id`, if registered in `ReactiveRuntime`.
    pub fn control_value(&self, control_id: &str) -> Option<&ParamValue> {
        self.reactive
            .as_ref()
            .and_then(|rt| rt.get_param(control_id))
    }

    /// Evaluate a declarative control update via [`ReactiveRuntime`] and update `current_spec`.
    pub fn set_control_value(
        &mut self,
        control_id: &str,
        value: ParamValue,
    ) -> Result<ReactiveEffect, WindowError> {
        let rt = self.reactive.as_mut().ok_or_else(|| {
            WindowError::Window("figure has no reactive interactive runtime".to_string())
        })?;
        let effect = rt
            .set_param(control_id, value)
            .map_err(|e| WindowError::Window(format!("reactive update failed: {e}")))?;
        self.current_spec = effect.spec.clone();
        if effect.tier == UpdateTier::FullLayoutAndRebuild
            && let Ok(layout) = solve_layout(&self.current_spec)
        {
            self.layout = layout;
        }
        self.hovered_point = None;
        Ok(effect)
    }

    /// Apply RFC 6902 JSON Patch operations pushed from a host callback or `--stdio-ipc` peer.
    pub fn apply_json_patch_ops(
        &mut self,
        ops: &[serde_json::Value],
        layout_invariant: bool,
    ) -> Result<UpdateTier, WindowError> {
        let patch_val = serde_json::Value::Array(ops.to_vec());
        let mut patched = self.current_spec.clone();
        apply_json_patch_spec(&mut patched, &patch_val)
            .map_err(|e| WindowError::Window(format!("ipc patch failed: {e}")))?;
        let tier = if layout_invariant {
            UpdateTier::DataOnlyLayoutInvariant
        } else {
            let layout = solve_layout(&patched)?;
            self.layout = layout;
            UpdateTier::FullLayoutAndRebuild
        };
        self.current_spec = patched;
        self.hovered_point = None;
        Ok(tier)
    }

    /// Apply an incoming [`StreamDeltaBatch`] pushed over `--stdio-ipc` or callbacks.
    pub fn apply_stream_delta(
        &mut self,
        batch: &StreamDeltaBatch,
    ) -> Result<UpdateTier, WindowError> {
        let layout_dirty = apply_stream_delta_batch(&mut self.current_spec, batch);
        let tier = if layout_dirty {
            let layout = solve_layout(&self.current_spec)?;
            self.layout = layout;
            UpdateTier::FullLayoutAndRebuild
        } else {
            UpdateTier::DataOnlyLayoutInvariant
        };
        self.hovered_point = None;
        Ok(tier)
    }

    /// Switch the active pointer interaction tool (`PanOrbit`, `BoxSelect`, `LassoSelect`).
    pub fn set_tool(&mut self, tool: InteractionTool) {
        self.tool = tool;
        self.status_message = Some(match tool {
            InteractionTool::PanOrbit => "Tool: Pan / Orbit".to_string(),
            InteractionTool::BoxSelect => "Tool: Box Select (B)".to_string(),
            InteractionTool::LassoSelect => "Tool: Lasso Select (L)".to_string(),
        });
    }

    /// Clear any active selection marquee or committed selection highlights.
    pub fn clear_selection(&mut self) {
        self.selection.clear();
    }

    /// Find the nearest data point on subplot `axes_id` within [`DEFAULT_HOVER_SNAP_TOLERANCE`].
    pub fn nearest_data_point(
        &self,
        axes_id: usize,
        data_x: f64,
        data_y: f64,
        x_span: f64,
        y_span: f64,
    ) -> Option<HoveredPoint> {
        self.nearest_data_point_within(
            axes_id,
            data_x,
            data_y,
            x_span,
            y_span,
            DEFAULT_HOVER_SNAP_TOLERANCE,
        )
    }

    /// Find the nearest data point on subplot `axes_id` within `tolerance`.
    pub fn nearest_data_point_within(
        &self,
        axes_id: usize,
        data_x: f64,
        data_y: f64,
        x_span: f64,
        y_span: f64,
        tolerance: f64,
    ) -> Option<HoveredPoint> {
        if !data_x.is_finite()
            || !data_y.is_finite()
            || !x_span.is_finite()
            || !y_span.is_finite()
            || !tolerance.is_finite()
            || x_span <= 0.0
            || y_span <= 0.0
            || tolerance < 0.0
        {
            return None;
        }
        let ax = self.current_spec.axes_ref(axes_id)?;
        let mut best: Option<HoveredPoint> = None;

        let mut consider = |series_index: usize,
                            series_label: Option<&str>,
                            point_index: usize,
                            px: f64,
                            py: f64| {
            if !px.is_finite() || !py.is_finite() {
                return;
            }
            let nx = (px - data_x) / x_span;
            let ny = (py - data_y) / y_span;
            let dist = nx.hypot(ny);
            if dist <= tolerance
                && best
                    .as_ref()
                    .is_none_or(|curr| dist < curr.normalized_distance)
            {
                best = Some(HoveredPoint {
                    axes_id,
                    series_index,
                    series_label: series_label.map(|s| s.to_string()),
                    point_index,
                    x: px,
                    y: py,
                    normalized_distance: dist,
                });
            }
        };

        for (series_index, series) in ax.series.iter().enumerate() {
            match series {
                SeriesSpec::Line { x, y, label, .. }
                | SeriesSpec::Scatter { x, y, label, .. }
                | SeriesSpec::ErrorBar { x, y, label, .. }
                | SeriesSpec::Stem { x, y, label, .. } => {
                    let n = x.len().min(y.len());
                    for i in 0..n {
                        consider(series_index, label.as_deref(), i, x[i], y[i]);
                    }
                }
                SeriesSpec::Bar {
                    positions,
                    heights,
                    bottoms,
                    horizontal,
                    label,
                    ..
                } => {
                    let n = positions.len().min(heights.len());
                    for i in 0..n {
                        let base = bottoms
                            .as_ref()
                            .and_then(|b| b.get(i).copied())
                            .unwrap_or(0.0);
                        let tip = base + heights[i];
                        let (px, py) = if *horizontal {
                            (tip, positions[i])
                        } else {
                            (positions[i], tip)
                        };
                        consider(series_index, label.as_deref(), i, px, py);
                    }
                }
                _ => {}
            }
        }

        best
    }

    /// Return `true` if any 2D, WCS, or Polar axes currently has grid lines enabled.
    pub fn is_grid_enabled(&self) -> bool {
        let default_2d = self.current_spec.effective_theme().axes_grid;
        self.current_spec.axes.iter().any(|ax| match ax.projection {
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                ax.config.grid_x.unwrap_or(default_2d) || ax.config.grid_y.unwrap_or(default_2d)
            }
            AxesProjection::Polar => {
                ax.config.grid_x.unwrap_or(true) || ax.config.grid_y.unwrap_or(true)
            }
            AxesProjection::ThreeD(_)
            | AxesProjection::Geo { .. }
            | AxesProjection::Globe3D { .. }
            | AxesProjection::Taylor { .. } => false,
        })
    }

    pub fn render_options(&self) -> RenderOptions {
        let dpi = if self.dpi.is_finite() && self.dpi > 0.0 {
            self.dpi
        } else {
            DEFAULT_VIEWER_DPI
        };
        if self.fast_mode {
            RenderOptions::fast(dpi)
        } else {
            RenderOptions::quality(dpi)
        }
    }

    pub fn backend_label(&self) -> &'static str {
        if self.fast_mode {
            "wgpu-fast"
        } else {
            "wgpu-quality"
        }
    }

    /// Render the current figure spec via `wgpu`, updating `layout` and `last_render_ms`.
    pub fn render_frame(&mut self) -> Result<RgbaImage, WindowError> {
        let t0 = Instant::now();
        let layout = solve_layout(&self.current_spec)?;
        let opts = self.render_options();
        let img = plotato_render_wgpu::render_rgba_with_layout_and_options(
            &self.current_spec,
            &layout,
            &opts,
        )?;
        self.layout = layout;
        self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(img)
    }

    /// Propagate `source_axes_id`'s updated 2D `xlim`/`ylim` to all linked peer axes.
    pub fn propagate_axis_links(&mut self, source_axes_id: usize) -> Vec<usize> {
        let peers = resolve_axis_link_peers(&self.current_spec, source_axes_id);
        if peers.is_empty() {
            return Vec::new();
        }
        let fallback = self
            .layout
            .axes
            .iter()
            .find(|a| a.axes_id == source_axes_id)
            .map(|a| (a.x_bounds, a.y_bounds));
        let Some(src) = self.current_spec.axes_ref(source_axes_id) else {
            return Vec::new();
        };
        let src_xlim = src.config.xlim.or_else(|| fallback.map(|f| f.0));
        let src_ylim = src.config.ylim.or_else(|| fallback.map(|f| f.1));

        let mut updated = Vec::with_capacity(peers.len());
        for (peer_id, link_x, link_y) in peers {
            let Some(peer) = self.current_spec.axes_mut(peer_id) else {
                continue;
            };
            let mut touched = false;
            if link_x && let Some(xl) = src_xlim {
                peer.config.xlim = Some(xl);
                touched = true;
            }
            if link_y && let Some(yl) = src_ylim {
                peer.config.ylim = Some(yl);
                touched = true;
            }
            if touched {
                updated.push(peer_id);
            }
        }
        updated
    }

    /// Apply a drag delta to a locked `axes_id` without running `solve_layout` (`O(1)` per event).
    pub fn drag_locked(&mut self, axes_id: usize, pb: Rect, dx_pt: f64, dy_pt: f64) -> bool {
        let cx = pb.center_x();
        let cy = pb.center_y();
        self.drag_locked_from(axes_id, pb, (cx, cy), (cx + dx_pt, cy + dy_pt))
    }

    /// Apply a pointer drag from `prev_pt` to `cur_pt` on a locked `axes_id` without running
    /// `solve_layout`, using Shoemake arcball orbit for 3D/Globe3D and propagating linked views.
    pub fn drag_locked_from(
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
        }
        changed
    }

    /// Return the `axes_id` whose `plot_box` contains canvas point `(x_pt, y_pt)`.
    pub fn hit_test_axes(&self, x_pt: f64, y_pt: f64) -> Option<usize> {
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
    pub fn update_cursor(&mut self, x_pt: f64, y_pt: f64) {
        let Some(axes_id) = self.hit_test_axes(x_pt, y_pt) else {
            self.cursor_readout = None;
            self.hovered_point = None;
            return;
        };
        let Some(al) = self.layout.axes.iter().find(|a| a.axes_id == axes_id) else {
            self.cursor_readout = None;
            self.hovered_point = None;
            return;
        };
        let Some(ax) = self.current_spec.axes_ref(axes_id) else {
            self.cursor_readout = None;
            self.hovered_point = None;
            return;
        };

        let mut next_hovered: Option<HoveredPoint> = None;
        self.cursor_readout = match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                Some(format!(
                    "elev={:.1}°, azim={:.1}°, dist={:.2}",
                    cam.elev_deg, cam.azim_deg, cam.distance
                ))
            }
            AxesProjection::Cartesian2D => canvas_to_data_2d(al, ax, x_pt, y_pt).map(|(x, y)| {
                let x_bounds = ax.config.xlim.unwrap_or(al.x_bounds);
                let y_bounds = ax.config.ylim.unwrap_or(al.y_bounds);
                let x_span = (x_bounds.1 - x_bounds.0).abs();
                let y_span = (y_bounds.1 - y_bounds.0).abs();
                next_hovered = self.nearest_data_point(axes_id, x, y, x_span, y_span);
                format!("x={}, y={}", format_coord(x), format_coord(y))
            }),
            AxesProjection::Wcs(wcs) => canvas_to_data_2d(al, ax, x_pt, y_pt).map(|(px, py)| {
                if let Some((ra, dec)) = wcs.pixel_to_world(px, py) {
                    if wcs.is_equatorial() {
                        format!(
                            "RA={}, Dec={}  (px={:.1}, {:.1})",
                            plotato_core::format_ra_sexagesimal(ra, 1.0 / 240.0),
                            plotato_core::format_dec_sexagesimal(dec, 1.0 / 3600.0),
                            px,
                            py
                        )
                    } else {
                        format!("lon={ra:.3}°, lat={dec:+.3}°  (px={px:.1}, {py:.1})")
                    }
                } else {
                    format!("px={px:.1}, py={py:.1}")
                }
            }),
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
                Some(format!("r={}, θ={:.1}°", format_coord(r), theta_deg))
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
                    None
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
                        Some(format!("lon={lon:.2}°, lat={lat:+.2}° ({proj_name})"))
                    } else {
                        Some(format!(
                            "x={}, y={} ({proj_name})",
                            format_coord(mx),
                            format_coord(my)
                        ))
                    }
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
                    Some(format!(
                        "r (std)={}, corr={:.3}",
                        format_coord(r_data),
                        corr
                    ))
                } else {
                    None
                }
            }
        };
        self.hovered_point = next_hovered;
    }

    /// Shift+Scroll FOV zoom on 3D / Globe3D subplots without running `solve_layout`.
    pub fn zoom_fov_at_fast(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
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
        }
        changed
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor` without running `solve_layout`.
    pub fn zoom_at_fast(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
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
        }
        changed
    }

    /// Zoom the subplot under `(x_pt, y_pt)` by `factor`, pushing undo history and re-solving layout.
    pub fn zoom_at(&mut self, x_pt: f64, y_pt: f64, factor: f64) -> bool {
        let before = self.capture_view_snapshot();
        if !self.zoom_at_fast(x_pt, y_pt, factor) {
            return false;
        }
        self.push_snapshot_internal(before);
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
        self.update_cursor(x_pt, y_pt);
        true
    }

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
        }
        self.update_cursor(start_x_pt + dx_pt, start_y_pt + dy_pt);
        true
    }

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
        self.status_message = Some("Live updated".to_string());
    }

    /// Restore `current_spec` back to `original_spec`.
    pub fn reset_view(&mut self) {
        let before = self.capture_view_snapshot();
        let original_snap = capture_spec_snapshot(&self.original_spec);
        if before != original_snap {
            self.push_snapshot_internal(before);
        }
        self.current_spec = self.original_spec.clone();
        if let Some(ref mut rt) = self.reactive {
            let _ = rt.reset();
        }
        if let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
        self.hovered_point = None;
        self.selection.clear();
        self.status_message = Some("View reset".to_string());
    }

    /// Toggle between `wgpu-fast` and `wgpu-quality`.
    pub fn toggle_quality(&mut self) {
        self.fast_mode = !self.fast_mode;
        self.status_message = Some(format!("Mode: {}", self.backend_label()));
    }

    /// Toggle `grid_x`/`grid_y` on all 2D, WCS, and Polar axes.
    pub fn toggle_grid(&mut self) {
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
        if changed && let Ok(layout) = solve_layout(&self.current_spec) {
            self.layout = layout;
        }
        self.status_message = Some(if next { "Grid: ON" } else { "Grid: OFF" }.to_string());
    }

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
    pub fn export_current_view_with_bytes(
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
    pub fn export_clean_json(&mut self, dir: &Path) -> Result<(PathBuf, usize), String> {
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

    fn default_export_dir(&self) -> PathBuf {
        self.export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
    }

    pub fn export_default_png(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Png, &dir)
    }

    pub fn export_default_svg(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Svg, &dir)
    }

    pub fn export_default_pdf(&mut self) -> Result<PathBuf, String> {
        let dir = self.default_export_dir();
        self.export_current_view(ExportFormat::Pdf, &dir)
    }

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

fn capture_spec_snapshot(spec: &FigureSpec) -> ViewSnapshot {
    let axes = spec
        .axes
        .iter()
        .map(|ax| {
            let camera = match &ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    Some(cam.clone())
                }
                _ => None,
            };
            AxesViewSnapshot {
                axes_id: ax.id,
                xlim: ax.config.xlim,
                ylim: ax.config.ylim,
                camera,
            }
        })
        .collect();
    ViewSnapshot { axes }
}

fn transformed_domain_bounds(scale: &ScaleKind) -> Option<(Option<f64>, Option<f64>)> {
    match scale {
        ScaleKind::Logit => Some((
            Some(scale_forward(1e-6, scale)),
            Some(scale_forward(1.0 - 1e-6, scale)),
        )),
        ScaleKind::SineLat => Some((
            Some(scale_forward(-90.0, scale)),
            Some(scale_forward(90.0, scale)),
        )),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            Some((
                Some(scale_forward(-bound, scale)),
                Some(scale_forward(bound, scale)),
            ))
        }
        ScaleKind::Inverse => Some((None, Some(-1e-12))),
        ScaleKind::Exp { inverse: false, .. } => Some((Some(1e-12), None)),
        ScaleKind::Linear
        | ScaleKind::Log { .. }
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: true, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => None,
    }
}

fn finalize_scaled_bounds(v0: f64, v1: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    if !v0.is_finite() || !v1.is_finite() {
        return None;
    }
    let (v0, v1) = match scale {
        ScaleKind::Logit => (v0.clamp(1e-6, 1.0 - 1e-6), v1.clamp(1e-6, 1.0 - 1e-6)),
        ScaleKind::SineLat => (v0.clamp(-90.0, 90.0), v1.clamp(-90.0, 90.0)),
        ScaleKind::MercatorLat { thresh } => {
            let bound = if thresh.is_finite() {
                thresh.abs().clamp(1.0, 89.999)
            } else {
                85.0
            };
            (v0.clamp(-bound, bound), v1.clamp(-bound, bound))
        }
        ScaleKind::Log { .. } | ScaleKind::Inverse | ScaleKind::Exp { inverse: true, .. } => {
            if v0 <= 0.0 || v1 <= 0.0 {
                return None;
            }
            (v0, v1)
        }
        ScaleKind::Linear
        | ScaleKind::Symlog { .. }
        | ScaleKind::Categorical(_)
        | ScaleKind::DateTime
        | ScaleKind::Power { .. }
        | ScaleKind::Exp { inverse: false, .. }
        | ScaleKind::Cutoff { .. }
        | ScaleKind::Asinh { .. }
        | ScaleKind::Logicle { .. } => (v0, v1),
    };
    if !v0.is_finite() || !v1.is_finite() || v1 <= v0 {
        None
    } else {
        Some((v0, v1))
    }
}

fn zoom_bounds_scaled(
    bounds: (f64, f64),
    anchor_t: f64,
    factor: f64,
    scale: &ScaleKind,
) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let fc = f0 + anchor_t * (f1 - f0);
    let mut nf0 = fc - (fc - f0) * factor;
    let mut nf1 = fc + (f1 - fc) * factor;
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        if let Some(lo) = fmin {
            nf0 = nf0.max(lo);
        }
        if let Some(hi) = fmax {
            let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                (f1 * 0.05).min(hi)
            } else {
                hi
            };
            nf1 = nf1.min(eff_hi);
        }
    }
    let v0 = scale_inverse(nf0, scale);
    let v1 = scale_inverse(nf1, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

fn pan_bounds_scaled(bounds: (f64, f64), delta_t: f64, scale: &ScaleKind) -> Option<(f64, f64)> {
    let f0 = scale_forward(bounds.0, scale);
    let f1 = scale_forward(bounds.1, scale);
    if !f0.is_finite() || !f1.is_finite() || (f1 - f0).abs() < 1e-30 {
        return None;
    }
    let mut shift = delta_t * (f1 - f0);
    if let Some((fmin, fmax)) = transformed_domain_bounds(scale) {
        let lo_shift = fmin
            .map(|lo| (lo - f0).min(0.0))
            .unwrap_or(f64::NEG_INFINITY);
        let hi_shift = fmax
            .map(|hi| {
                let eff_hi = if matches!(scale, ScaleKind::Inverse) {
                    (f1 * 0.05).min(hi)
                } else {
                    hi
                };
                (eff_hi - f1).max(0.0)
            })
            .unwrap_or(f64::INFINITY);
        shift = shift.clamp(lo_shift, hi_shift);
    }
    let v0 = scale_inverse(f0 + shift, scale);
    let v1 = scale_inverse(f1 + shift, scale);
    finalize_scaled_bounds(v0, v1, scale)
}

fn format_coord(v: f64) -> String {
    let v = if v.abs() < 1e-12 { 0.0 } else { v };
    let abs = v.abs();
    if abs != 0.0 && !(1e-3..1e5).contains(&abs) {
        format!("{v:.3e}")
    } else if abs >= 100.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

fn wrap_lon_180(lon_deg: f64) -> f64 {
    let mut lon = (lon_deg + 180.0).rem_euclid(360.0) - 180.0;
    if lon == -180.0 && lon_deg > 0.0 {
        lon = 180.0;
    }
    lon
}

/// Invert projected map coordinates `(mx, my)` back to `(lon_deg, lat_deg)` for any [`GeoProjection`].
pub fn inverse_project_geo(
    mx: f64,
    my: f64,
    proj: GeoProjection,
    center_lon: f64,
    _lonlim: Option<(f64, f64)>,
    _latlim: Option<(f64, f64)>,
    _boundinglat: Option<f64>,
) -> Option<(f64, f64)> {
    if !mx.is_finite() || !my.is_finite() || !center_lon.is_finite() {
        return None;
    }

    let (lon, lat) = inverse_project_lonlat(mx, my, proj)?;
    if !lon.is_finite() || !lat.is_finite() {
        return None;
    }
    let out_lon = if proj.has_own_center_lon() || center_lon == 0.0 {
        wrap_lon_180(lon)
    } else {
        wrap_lon_180(lon + center_lon)
    };
    Some((out_lon, lat.clamp(-90.0, 90.0)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{
        AxisChannel, AxisLinkSpec, ControlBinding, ControlSpec, DropdownOption, KeyframeEasing,
        KeyframeSeriesDelta, KeyframeStop, KeyframeTrackSpec,
    };
    use plotato_style::{Color, MarkerShape};
    use std::collections::BTreeMap;

    fn make_2d_state() -> ViewerState {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("History & Hover Test");
        fig.add_line(
            0,
            vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            vec![1.0, 3.0, 2.0, 5.0, 4.0, 7.0],
            Some("Signal"),
        )
        .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ViewerState::new(fig).unwrap()
    }

    #[test]
    fn view_history_2d_undo_redo_and_branch_clear() {
        let mut state = make_2d_state();
        assert!(!state.can_undo());
        assert!(!state.can_redo());
        assert!(!state.undo_view());
        assert!(!state.redo_view());
        assert_eq!(state.history_cap(), DEFAULT_VIEW_HISTORY_CAP);

        let pb = state.layout.axes[0].plot_box;
        let cx = pb.center_x();
        let cy = pb.center_y();

        assert!(state.zoom_at(cx, cy, 0.5));
        assert_eq!(state.undo_len(), 1);
        let z1_xlim = state.current_spec.axes[0].config.xlim.unwrap();

        assert!(state.drag(cx, cy, pb.width * 0.2, 0.0));
        assert_eq!(state.undo_len(), 2);
        let p1_xlim = state.current_spec.axes[0].config.xlim.unwrap();
        assert!((p1_xlim.0 - 1.5).abs() < 1e-6 && (p1_xlim.1 - 6.5).abs() < 1e-6);

        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some(z1_xlim));
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert!(state.redo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some(z1_xlim));
        assert!(state.zoom_at(cx, cy, 0.5));
        assert!(!state.can_redo());
    }

    #[test]
    fn view_history_3d_and_globe_camera_undo_redo() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 25.0,
            azim_deg: -45.0,
            distance: 2.5,
            ..Camera3D::default()
        });
        fig.axes[1].projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 15.0,
                azim_deg: 10.0,
                distance: 3.0,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#2b5b84").unwrap(),
            land_color: Color::from_hex("#7ea870").unwrap(),
            show_borders: false,
            show_rivers: false,
        };

        let mut state = ViewerState::new(fig).unwrap();
        let pb0 = state.layout.axes[0].plot_box;
        let pb1 = state.layout.axes[1].plot_box;

        assert!(state.drag(pb0.center_x(), pb0.center_y(), 20.0, 10.0));
        let orbited_cam = match &state.current_spec.axes[0].projection {
            AxesProjection::ThreeD(c) => c.clone(),
            _ => panic!("expected ThreeD"),
        };
        assert!(orbited_cam.azim_deg < -45.0 && orbited_cam.elev_deg > 25.0);

        assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.8));
        assert!(state.drag(pb1.center_x(), pb1.center_y(), -10.0, 5.0));
        assert_eq!(state.undo_len(), 3);

        assert!(state.undo_view());
        if let AxesProjection::Globe3D { camera, .. } = &state.current_spec.axes[1].projection {
            assert!((camera.azim_deg - 10.0).abs() < 1e-6);
            assert!((camera.elev_deg - 15.0).abs() < 1e-6);
        } else {
            panic!("expected Globe3D");
        }

        assert!(state.undo_view());
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.distance - 2.5).abs() < 1e-6);
            assert!((cam.azim_deg - orbited_cam.azim_deg).abs() < 1e-6);
        } else {
            panic!("expected ThreeD");
        }

        assert!(state.undo_view());
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.azim_deg - (-45.0)).abs() < 1e-6);
            assert!((cam.elev_deg - 25.0).abs() < 1e-6);
        } else {
            panic!("expected ThreeD");
        }

        assert!(state.redo_view());
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.azim_deg - orbited_cam.azim_deg).abs() < 1e-6);
            assert!((cam.elev_deg - orbited_cam.elev_deg).abs() < 1e-6);
        } else {
            panic!("expected ThreeD");
        }
    }

    #[test]
    fn axis_links_propagate_2d_pan_and_zoom_and_undo_atomically() {
        // 1. Explicit AxisLinkSpec (link_x=true, link_y=false) with grid auto-sharing disabled
        let mut fig = FigureSpec::subplots(1, 2);
        fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        fig.add_line(1, vec![0.0, 10.0], vec![0.0, 100.0], None)
            .unwrap();
        fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 100.0);
        fig.interactive_mut().layout.link_shared_grid_axes = false;
        fig.interactive_mut().axis_links.push(AxisLinkSpec {
            id: "sync_x".to_string(),
            axes_ids: vec![0, 1],
            link_x: true,
            link_y: false,
        });

        let mut state = ViewerState::new(fig).unwrap();
        let pb0 = state.layout.axes[0].plot_box;

        // Zoom subplot 0 -> peer 1's xlim follows, while peer 1's ylim remains independent
        assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.5));
        let xl0 = state.current_spec.axes[0].config.xlim.unwrap();
        let xl1 = state.current_spec.axes[1].config.xlim.unwrap();
        let yl1 = state.current_spec.axes[1].config.ylim.unwrap();
        assert!((xl0.0 - 2.5).abs() < 1e-6 && (xl0.1 - 7.5).abs() < 1e-6);
        assert_eq!(xl1, xl0);
        assert_eq!(yl1, (0.0, 100.0));

        // Undo restores both axes in one atomic step
        assert!(state.undo_view());
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(state.current_spec.axes[1].config.xlim, Some((0.0, 10.0)));

        // 2. Implicit GridSpec share_y propagation when link_shared_grid_axes=true (default)
        let mut shared_fig = FigureSpec::subplots(1, 2);
        shared_fig
            .add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        shared_fig
            .add_line(1, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        shared_fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        shared_fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        let mut shared_state = ViewerState::new(shared_fig).unwrap();
        let spb0 = shared_state.layout.axes[0].plot_box;
        assert!(shared_state.zoom_at(spb0.center_x(), spb0.center_y(), 0.5));
        assert_eq!(
            shared_state.current_spec.axes[1].config.ylim,
            shared_state.current_spec.axes[0].config.ylim
        );
    }

    #[test]
    fn reactive_controls_route_slider_toggle_dropdown_and_keyframes() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Wave"))
            .unwrap();
        fig.axes[0].set_xlim(0.0, 1.0).set_ylim(0.5, 10.0);

        let inter = fig.interactive_mut();
        inter.keyframes.push(KeyframeTrackSpec {
            id: "sim".to_string(),
            frames: vec![
                KeyframeStop {
                    at: 0.0,
                    key: None,
                    label: None,
                    series_deltas: vec![KeyframeSeriesDelta {
                        axes_id: 0,
                        series_index: 0,
                        x: None,
                        y: Some(vec![1.0, 2.0]),
                        z: None,
                        sizes: None,
                        c_values: None,
                        heights: None,
                        alpha: None,
                    }],
                    axes_deltas: Vec::new(),
                    patch: Vec::new(),
                },
                KeyframeStop {
                    at: 10.0,
                    key: None,
                    label: None,
                    series_deltas: vec![KeyframeSeriesDelta {
                        axes_id: 0,
                        series_index: 0,
                        x: None,
                        y: Some(vec![3.0, 6.0]),
                        z: None,
                        sizes: None,
                        c_values: None,
                        heights: None,
                        alpha: None,
                    }],
                    axes_deltas: Vec::new(),
                    patch: Vec::new(),
                },
            ],
            easing: KeyframeEasing::Linear,
            lock_bounds: true,
        });
        inter.controls.push(ControlSpec::Slider {
            id: "t".to_string(),
            label: "Time".to_string(),
            min: 0.0,
            max: 10.0,
            step: 0.5,
            value: 0.0,
            unit: Some("s".to_string()),
            format: None,
            play: None,
            bindings: vec![ControlBinding::KeyframeTrack {
                track_id: "sim".to_string(),
                interpolate: true,
            }],
            throttle_ms: 33,
            host_callback: false,
        });
        inter.controls.push(ControlSpec::Toggle {
            id: "log_y".to_string(),
            label: "Log Y".to_string(),
            value: false,
            bindings: vec![ControlBinding::AxisScale {
                axes_id: 0,
                axis: AxisChannel::Y,
                when_true: ScaleKind::Log { base: 10.0 },
                when_false: ScaleKind::Linear,
            }],
            host_callback: false,
        });
        inter.controls.push(ControlSpec::Toggle {
            id: "show_wave".to_string(),
            label: "Show Wave".to_string(),
            value: true,
            bindings: vec![ControlBinding::SeriesVisibility {
                axes_id: 0,
                series_indices: vec![0],
                invert: false,
            }],
            host_callback: false,
        });
        inter.controls.push(ControlSpec::Dropdown {
            id: "mode".to_string(),
            label: "Mode".to_string(),
            options: vec![
                DropdownOption {
                    value: "a".to_string(),
                    label: "Alpha".to_string(),
                },
                DropdownOption {
                    value: "b".to_string(),
                    label: "Beta".to_string(),
                },
            ],
            selected: "a".to_string(),
            bindings: vec![ControlBinding::JsonPatchTemplate {
                ops: vec![plotato_core::PatchTemplateOp {
                    op: "replace".to_string(),
                    path: "/axes/0/config/title".to_string(),
                    value: Some(plotato_core::PatchTemplateValue::Map {
                        cases: BTreeMap::from([
                            ("a".to_string(), serde_json::json!("Mode A")),
                            ("b".to_string(), serde_json::json!("Mode B")),
                        ]),
                        default: None,
                    }),
                }],
                layout_invariant: true,
            }],
            host_callback: false,
        });

        let mut state = ViewerState::new(fig).unwrap();
        assert!(state.has_controls());

        // 1. Keyframe slider midpoint interpolation (lock_bounds=true -> DataOnlyLayoutInvariant)
        let eff = state
            .set_control_value("t", ParamValue::Number(5.0))
            .expect("slider update");
        assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
        if let SeriesSpec::Line { y, .. } = &state.current_spec.axes[0].series[0] {
            assert!((y[0] - 2.0).abs() < 1e-6 && (y[1] - 4.0).abs() < 1e-6);
        } else {
            panic!("expected Line");
        }

        // 2. Series visibility toggle -> VisibilityOnly
        let eff = state
            .set_control_value("show_wave", ParamValue::Bool(false))
            .expect("visibility toggle");
        assert_eq!(eff.tier, UpdateTier::VisibilityOnly);
        if let SeriesSpec::Line { alpha, .. } = &state.current_spec.axes[0].series[0] {
            assert_eq!(*alpha, 0.0);
        }

        // 3. Axis scale toggle -> FullLayoutAndRebuild
        let eff = state
            .set_control_value("log_y", ParamValue::Bool(true))
            .expect("scale toggle");
        assert_eq!(eff.tier, UpdateTier::FullLayoutAndRebuild);
        assert!(matches!(
            state.current_spec.axes[0].config.yscale,
            ScaleKind::Log { .. }
        ));

        // 4. Dropdown JSON patch template -> DataOnlyLayoutInvariant
        let eff = state
            .set_control_value("mode", ParamValue::Text("b".to_string()))
            .expect("dropdown update");
        assert_eq!(eff.tier, UpdateTier::DataOnlyLayoutInvariant);
        assert_eq!(
            state.current_spec.axes[0].config.title.as_deref(),
            Some("Mode B")
        );
    }

    #[test]
    fn nearest_data_point_scans_all_five_series_kinds() {
        let mut fig = FigureSpec::subplots(1, 2);
        let c = Color::from_hex("#2b5b84").unwrap();
        fig.add_line(0, vec![1.0, 2.0], vec![1.0, 2.0], Some("LineA"))
            .unwrap();
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![4.0],
            y: vec![4.0],
            sizes: vec![20.0],
            color: c,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        fig.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![6.0],
            heights: vec![3.0],
            bottoms: Some(vec![1.5]),
            width: 0.8,
            horizontal: false,
            color: c,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("VertBar".to_string()),
            category_labels: None,
            hatch: Default::default(),
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::Bar {
            positions: vec![8.0],
            heights: vec![2.5],
            bottoms: Some(vec![5.0]),
            width: 0.8,
            horizontal: true,
            color: c,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: Some("HorizBar".to_string()),
            category_labels: None,
            hatch: Default::default(),
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::ErrorBar {
            x: vec![2.5],
            y: vec![7.5],
            xerr: None,
            yerr: Some(vec![0.4]),
            color: c,
            linewidth: 1.5,
            capsize: 3.0,
            xerr_low: None,
            yerr_low: None,
            ecolor: None,
            elinewidth: None,
            capthick: None,
            marker: MarkerShape::Circle,
            markersize: 4.0,
            alpha: 1.0,
            label: Some("ErrSeries".to_string()),
            zorder: 2,
        });
        fig.axes[0].add_series(SeriesSpec::Stem {
            x: vec![9.0],
            y: vec![2.0],
            baseline: 0.0,
            line_color: c,
            marker_color: c,
            linewidth: 1.2,
            markersize: 5.0,
            alpha: 1.0,
            label: Some("StemSeries".to_string()),
            zorder: 2,
        });
        fig.axes[0].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        fig.add_line(1, vec![5.0], vec![5.0], Some("OtherSubplot"))
            .unwrap();
        fig.axes[1].set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

        let state = ViewerState::new(fig).unwrap();
        assert_eq!(
            state
                .nearest_data_point(0, 2.05, 1.98, 10.0, 10.0)
                .unwrap()
                .series_label
                .as_deref(),
            Some("LineA")
        );
        assert_eq!(
            state
                .nearest_data_point(0, 4.1, 4.0, 10.0, 10.0)
                .unwrap()
                .format_readout(),
            "series 1[0]: (4.0000, 4.0000)"
        );
        assert_eq!(
            state
                .nearest_data_point(0, 6.0, 4.55, 10.0, 10.0)
                .unwrap()
                .y,
            4.5
        );
        assert_eq!(
            state
                .nearest_data_point(0, 7.55, 8.0, 10.0, 10.0)
                .unwrap()
                .x,
            7.5
        );
        assert!(state.nearest_data_point(0, 5.0, 5.0, 10.0, 10.0).is_none());
        assert!(state.nearest_data_point(1, 5.0, 5.0, 10.0, 10.0).is_some());
    }
}
