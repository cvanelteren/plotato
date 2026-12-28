//! Pure-Rust, display-independent interactive state engine for the Plotato desktop viewer.

mod bounds;
mod navigation;
mod spatial;
#[cfg(test)]
mod tests;

pub use crate::export::{ExportFormat, next_available_export_path};
pub use bounds::inverse_project_geo;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Instant;

use bounds::{capture_spec_snapshot, format_coord};
use plotato_core::reactive::{
    ParamValue, ReactiveEffect, ReactiveRuntime, UpdateTier, resolve_axis_link_peers,
};
use plotato_core::{
    AxesProjection, Camera3D, FigureSpec, RenderOptions, StreamDeltaBatch, apply_json_patch_spec,
};
use plotato_layout::{LayoutResult, solve_layout};
use plotato_render_wgpu::RgbaImage;
use spatial::SpatialHoverCache;

use crate::WindowError;
use crate::ipc::apply_stream_delta_batch;
use crate::selection::{InteractionTool, SelectionState};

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

#[derive(Debug, Clone)]
struct CachedRenderFrame {
    dpi_bits: u64,
    fast_mode: bool,
    view_snapshot: ViewSnapshot,
    image: RgbaImage,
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
    pub(super) reactive: Option<ReactiveRuntime>,
    pub(super) undo_stack: VecDeque<ViewSnapshot>,
    pub(super) redo_stack: VecDeque<ViewSnapshot>,
    pub(super) history_cap: usize,
    spatial_cache: SpatialHoverCache,
    pub(super) applied_controls: HashMap<String, ParamValue>,
    pub(super) layout_dirty: bool,
    pub(super) render_dirty: bool,
    cached_frame: Option<CachedRenderFrame>,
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
            spatial_cache: SpatialHoverCache::new(),
            applied_controls: HashMap::new(),
            layout_dirty: false,
            render_dirty: true,
            cached_frame: None,
        })
    }

    pub(super) fn invalidate_render(&mut self, layout_dirty: bool) {
        self.render_dirty = true;
        if layout_dirty {
            self.layout_dirty = true;
        }
        self.cached_frame = None;
    }

    pub(super) fn invalidate_data_and_render(&mut self, layout_dirty: bool) {
        self.spatial_cache = SpatialHoverCache::new();
        self.invalidate_render(layout_dirty);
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

    pub(super) fn push_snapshot_internal(&mut self, snapshot: ViewSnapshot) {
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

    pub(super) fn apply_view_snapshot(&mut self, snapshot: &ViewSnapshot) {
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
            self.layout_dirty = false;
        }
        self.render_dirty = true;
        self.cached_frame = None;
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
        if self.applied_controls.get(control_id) == Some(&value) {
            return Ok(ReactiveEffect {
                spec: self.current_spec.clone(),
                tier: UpdateTier::UniformViewOnly,
                touched_axes: Vec::new(),
            });
        }
        let rt = self.reactive.as_mut().ok_or_else(|| {
            WindowError::Window("figure has no reactive interactive runtime".to_string())
        })?;
        let effect = rt
            .set_param(control_id, value.clone())
            .map_err(|e| WindowError::Window(format!("reactive update failed: {e}")))?;
        self.current_spec = effect.spec.clone();
        self.applied_controls.insert(control_id.to_string(), value);
        if effect.tier == UpdateTier::FullLayoutAndRebuild
            && let Ok(layout) = solve_layout(&self.current_spec)
        {
            self.layout = layout;
            self.layout_dirty = false;
        }
        self.invalidate_data_and_render(false);
        self.hovered_point = None;
        Ok(effect)
    }

    /// Evaluate a control update without cloning `FigureSpec` twice, returning `Ok(None)` when
    /// `control_id` was already applied at `value`.
    pub(crate) fn set_control_value_if_changed(
        &mut self,
        control_id: &str,
        value: ParamValue,
    ) -> Result<Option<UpdateTier>, WindowError> {
        if self.applied_controls.get(control_id) == Some(&value) {
            return Ok(None);
        }
        let rt = self.reactive.as_mut().ok_or_else(|| {
            WindowError::Window("figure has no reactive interactive runtime".to_string())
        })?;
        let effect = rt
            .set_param(control_id, value.clone())
            .map_err(|e| WindowError::Window(format!("reactive update failed: {e}")))?;
        let tier = effect.tier;
        self.current_spec = effect.spec;
        self.applied_controls.insert(control_id.to_string(), value);
        if tier == UpdateTier::FullLayoutAndRebuild
            && let Ok(layout) = solve_layout(&self.current_spec)
        {
            self.layout = layout;
            self.layout_dirty = false;
        }
        self.invalidate_data_and_render(false);
        self.hovered_point = None;
        Ok(Some(tier))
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
            self.layout_dirty = false;
            UpdateTier::FullLayoutAndRebuild
        };
        self.current_spec = patched;
        self.applied_controls.clear();
        self.invalidate_data_and_render(false);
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
            self.layout_dirty = false;
            UpdateTier::FullLayoutAndRebuild
        } else {
            UpdateTier::DataOnlyLayoutInvariant
        };
        self.invalidate_data_and_render(false);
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
        self.spatial_cache.nearest_data_point_within(
            ax,
            axes_id,
            (data_x, data_y),
            (x_span, y_span),
            tolerance,
        )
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
    ///
    /// Skips full re-layout and GPU re-tessellation when the figure state, view limits,
    /// camera, DPI, and quality mode are unchanged since the last rendered frame (for
    /// example on hover-only cursor moves).
    pub fn render_frame(&mut self) -> Result<RgbaImage, WindowError> {
        let t0 = Instant::now();
        let opts = self.render_options();
        let dpi_bits = opts.dpi.to_bits();
        let view_snapshot = capture_spec_snapshot(&self.current_spec);
        if !self.render_dirty
            && let Some(ref cached) = self.cached_frame
            && cached.dpi_bits == dpi_bits
            && cached.fast_mode == self.fast_mode
            && cached.view_snapshot == view_snapshot
        {
            self.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return Ok(cached.image.clone());
        }
        if self.layout_dirty
            || self
                .cached_frame
                .as_ref()
                .is_some_and(|c| c.view_snapshot != view_snapshot)
        {
            self.layout = solve_layout(&self.current_spec)?;
            self.layout_dirty = false;
        }
        let img = plotato_render_wgpu::render_rgba_with_layout_and_options(
            &self.current_spec,
            &self.layout,
            &opts,
        )?;
        self.render_dirty = false;
        self.cached_frame = Some(CachedRenderFrame {
            dpi_bits,
            fast_mode: self.fast_mode,
            view_snapshot,
            image: img.clone(),
        });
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
}
