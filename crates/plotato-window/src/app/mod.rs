//! Native desktop interactive figure viewer powered by Zed's standalone `gpui 0.3`
//! backed by a non-blocking `RetainedGpuScene` background render pipeline.

mod actions;
mod editor_actions;
mod editor_controls;
mod editor_panel;
mod hud;
mod overlays;
mod render;
mod runner;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use crate::worker::bgra_to_render_image;
pub(crate) use hud::HudPalette;
#[cfg(test)]
pub(crate) use hud::hud_palette_for_spec;
pub(crate) use runner::show_figure;
pub use runner::{
    show_figure_watching, show_figure_with_callbacks, show_figure_with_editor, show_figure_with_ipc,
};

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gpui::{Context, FocusHandle, RenderImage, Window};
use hud::WatchSessionGuard;
use plotato_core::{AxesProjection, ControlSpec, FigureSpec, ParamValue};
use plotato_layout::Rect;

use crate::editor_client::EditorConnectionConfig;
use crate::editor_state::EditorPanelState;
use crate::ipc::{HostCommand, IPC_PROTOCOL_VERSION, InteractiveEvent, InteractiveEventSink};
use crate::state::ViewerState;
use crate::widgets::{PlaybackState, SliderTrackBoundsMap, snap_slider_value};
use crate::worker::{CompletedFrame, RenderWorker};

/// Interactive `gpui` view hosting a live `wgpu`-rendered Plotato figure, docked reactive
/// widgets, box/lasso selection overlays, hover inspector, 1-click Publish menu, and IPC.
pub(crate) struct FigureView {
    state: ViewerState,
    worker: RenderWorker,
    _watch_guard: Option<WatchSessionGuard>,
    ipc_sink: Option<Arc<dyn InteractiveEventSink>>,
    focus_handle: FocusHandle,
    render_image: Option<Arc<RenderImage>>,
    drag_target: Option<(usize, Rect)>,
    drag_snapshot_pushed: bool,
    last_mouse_pt: Option<(f64, f64)>,
    temp_box_select_active: bool,
    dirty_hq: bool,
    view_gen: u64,
    last_hover_notify: Instant,
    scroll_settle_gen: u64,
    scroll_gesture_active: bool,
    publish_menu_open: bool,
    widget_dock_collapsed: bool,
    open_dropdown_id: Option<String>,
    playback: PlaybackState,
    playback_gen: u64,
    slider_tracks: SliderTrackBoundsMap,
    active_slider_drag: Option<(String, f64, f64, f64)>,
    last_ipc_control_emit: HashMap<String, Instant>,
    editor: EditorPanelState,
}

impl FigureView {
    #[allow(clippy::too_many_arguments)]
    fn new(
        state: ViewerState,
        worker: RenderWorker,
        rx: async_channel::Receiver<CompletedFrame>,
        initial_image: Arc<RenderImage>,
        watch_rx: Option<async_channel::Receiver<FigureSpec>>,
        watch_guard: Option<WatchSessionGuard>,
        ipc_rx: Option<async_channel::Receiver<HostCommand>>,
        ipc_sink: Option<Arc<dyn InteractiveEventSink>>,
        editor_config: Option<EditorConnectionConfig>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        cx.spawn_in(window, async move |weak, cx| {
            while let Ok(mut latest) = rx.recv().await {
                let mut latest_replace = latest.replaced_spec.take();
                while let Ok(mut newer) = rx.try_recv() {
                    if let Some(rep) = newer.replaced_spec.take() {
                        latest_replace = Some(rep);
                    }
                    latest = newer;
                }
                let alive = weak
                    .update_in(cx, |this, window, cx| {
                        if let Some((new_spec, new_layout)) = latest_replace {
                            this.state.replace_spec_with_layout(new_spec, new_layout);
                            this.drag_target = None;
                            this.drag_snapshot_pushed = false;
                            this.last_mouse_pt = None;
                            this.scroll_gesture_active = false;
                            this.playback.stop_all();
                        }
                        match latest.image {
                            Ok(rendered) => {
                                this.set_render_image(rendered, window);
                                this.state.last_render_ms = latest.render_ms;
                                if let Some(layout) = latest.layout
                                    && latest.frame_gen == this.view_gen
                                {
                                    this.state.layout = layout;
                                }
                                if latest.is_hq && latest.frame_gen == this.view_gen {
                                    this.dirty_hq = false;
                                }
                            }
                            Err(err) => {
                                this.state.status_message = Some(format!("Render error: {err}"));
                            }
                        }
                        cx.notify();
                    })
                    .is_ok();
                if !alive {
                    break;
                }
            }
        })
        .detach();

        if let Some(watch_rx) = watch_rx {
            cx.spawn_in(window, async move |weak, cx| {
                while let Ok(mut latest_spec) = watch_rx.recv().await {
                    while let Ok(newer) = watch_rx.try_recv() {
                        latest_spec = newer;
                    }
                    let alive = weak
                        .update_in(cx, |this, _window, cx| {
                            this.request_replace_spec(latest_spec, cx);
                        })
                        .is_ok();
                    if !alive {
                        break;
                    }
                }
            })
            .detach();
        }

        if let Some(ipc_rx) = ipc_rx {
            cx.spawn_in(window, async move |weak, cx| {
                while let Ok(cmd) = ipc_rx.recv().await {
                    let alive = weak
                        .update_in(cx, |this, window, cx| {
                            this.handle_host_command(cmd, window, cx);
                        })
                        .is_ok();
                    if !alive {
                        break;
                    }
                }
            })
            .detach();
        }

        if let Some(ref sink) = ipc_sink {
            sink.emit(InteractiveEvent::Ready {
                version: IPC_PROTOCOL_VERSION,
            });
        }

        let past = Instant::now() - Duration::from_millis(100);
        let editor = EditorPanelState::from_config(editor_config);
        let mut view = Self {
            state,
            worker,
            _watch_guard: watch_guard,
            ipc_sink,
            focus_handle,
            render_image: Some(initial_image),
            drag_target: None,
            drag_snapshot_pushed: false,
            last_mouse_pt: None,
            temp_box_select_active: false,
            dirty_hq: false,
            view_gen: 0,
            last_hover_notify: past,
            scroll_settle_gen: 0,
            scroll_gesture_active: false,
            publish_menu_open: false,
            widget_dock_collapsed: false,
            open_dropdown_id: None,
            playback: PlaybackState::default(),
            playback_gen: 0,
            slider_tracks: Arc::new(Mutex::new(HashMap::new())),
            active_slider_drag: None,
            last_ipc_control_emit: HashMap::new(),
            editor,
        };
        if view.editor.is_available() {
            cx.observe_window_activation(window, |this, window, cx| {
                if !window.is_window_active() {
                    this.cancel_editor_drag(cx);
                }
            })
            .detach();
            view.fetch_initial_editor_state(window, cx);
        }
        view
    }

    pub(super) fn emit_ipc(&self, event: InteractiveEvent) {
        if let Some(ref sink) = self.ipc_sink {
            sink.emit(event);
        }
    }

    pub(super) fn emit_viewport_or_camera_event(&self, axes_id: usize) {
        let Some(ax) = self.state.current_spec.axes_ref(axes_id) else {
            return;
        };
        match &ax.projection {
            AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                self.emit_ipc(InteractiveEvent::Camera {
                    axes_id,
                    elev_deg: cam.elev_deg,
                    azim_deg: cam.azim_deg,
                    distance: cam.distance,
                });
            }
            AxesProjection::Cartesian2D | AxesProjection::Wcs(_) => {
                if let (Some(xlim), Some(ylim)) = (ax.config.xlim, ax.config.ylim) {
                    self.emit_ipc(InteractiveEvent::Viewport {
                        axes_id,
                        xlim,
                        ylim,
                    });
                }
            }
            _ => {}
        }
    }

    pub(super) fn handle_host_command(
        &mut self,
        cmd: HostCommand,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        match cmd {
            HostCommand::Patch {
                ops,
                layout_invariant,
            } => match self.state.apply_json_patch_ops(&ops, layout_invariant) {
                Ok(tier) => {
                    self.request_apply_reactive(tier);
                    cx.notify();
                }
                Err(err) => {
                    self.state.status_message = Some(format!("IPC patch error: {err}"));
                    cx.notify();
                }
            },
            HostCommand::StreamDelta { batch } => match self.state.apply_stream_delta(&batch) {
                Ok(tier) => {
                    self.request_apply_reactive(tier);
                    cx.notify();
                }
                Err(err) => {
                    self.state.status_message = Some(format!("IPC stream error: {err}"));
                    cx.notify();
                }
            },
            HostCommand::ReplaceSpec { spec } => {
                self.request_replace_spec(*spec, cx);
            }
            HostCommand::SetControl { id, value } => {
                self.apply_control_update_internal(&id, value, true, false, cx);
            }
            HostCommand::Close => {
                window.remove_window();
            }
        }
    }

    pub(crate) fn control_value(&self, id: &str) -> Option<&ParamValue> {
        self.state.control_value(id)
    }

    pub(crate) fn slider_track_bounds(&self) -> SliderTrackBoundsMap {
        Arc::clone(&self.slider_tracks)
    }

    pub(crate) fn is_slider_playing(&self, id: &str) -> bool {
        self.playback.is_playing(id)
    }

    pub(crate) fn open_dropdown_id(&self) -> Option<&str> {
        self.open_dropdown_id.as_deref()
    }

    pub(crate) fn toggle_widget_dock_collapsed(&mut self, cx: &mut Context<Self>) {
        self.widget_dock_collapsed = !self.widget_dock_collapsed;
        self.open_dropdown_id = None;
        cx.notify();
    }

    pub(crate) fn toggle_dropdown_open(&mut self, id: &str, cx: &mut Context<Self>) {
        if self.open_dropdown_id.as_deref() == Some(id) {
            self.open_dropdown_id = None;
        } else {
            self.open_dropdown_id = Some(id.to_string());
        }
        self.publish_menu_open = false;
        cx.notify();
    }

    pub(crate) fn select_dropdown_option(&mut self, id: &str, value: &str, cx: &mut Context<Self>) {
        self.open_dropdown_id = None;
        self.apply_control_update(id, ParamValue::Text(value.to_string()), true, cx);
    }

    pub(crate) fn begin_slider_drag(
        &mut self,
        id: &str,
        min: f64,
        max: f64,
        step: f64,
        mouse_x: f32,
        cx: &mut Context<Self>,
    ) {
        self.playback.stop(id);
        self.open_dropdown_id = None;
        self.publish_menu_open = false;
        self.active_slider_drag = Some((id.to_string(), min, max, step));
        self.update_slider_drag(mouse_x, false, cx);
    }

    pub(super) fn update_slider_drag(
        &mut self,
        mouse_x: f32,
        is_final: bool,
        cx: &mut Context<Self>,
    ) {
        let Some((id, min, max, step)) = self.active_slider_drag.clone() else {
            return;
        };
        let bounds = self
            .slider_tracks
            .lock()
            .ok()
            .and_then(|m| m.get(&id).copied());
        let Some((ox, w)) = bounds else {
            return;
        };
        if w <= 1.0 {
            return;
        }
        let frac = ((mouse_x - ox) / w).clamp(0.0, 1.0) as f64;
        let snapped = snap_slider_value(min + frac * (max - min), min, max, step);
        let next_val = ParamValue::Number(snapped);
        if !is_final && self.state.control_value(&id) == Some(&next_val) {
            return;
        }
        self.apply_control_update(&id, next_val, is_final, cx);
    }

    pub(crate) fn apply_control_update(
        &mut self,
        id: &str,
        value: ParamValue,
        is_final: bool,
        cx: &mut Context<Self>,
    ) {
        self.apply_control_update_internal(id, value, is_final, true, cx);
    }

    pub(super) fn apply_control_update_internal(
        &mut self,
        id: &str,
        value: ParamValue,
        is_final: bool,
        emit_ipc: bool,
        cx: &mut Context<Self>,
    ) {
        let (throttle_ms, host_cb) = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .and_then(|i| i.control(id))
            .map(|c| match c {
                ControlSpec::Slider {
                    throttle_ms,
                    host_callback,
                    ..
                } => (*throttle_ms, *host_callback),
                other => (0, other.host_callback()),
            })
            .unwrap_or((33, false));

        let mut changed = false;
        if let Ok(Some(tier)) = self.state.set_control_value_if_changed(id, value.clone()) {
            self.request_apply_reactive(tier);
            changed = true;
        }

        if emit_ipc && (self.ipc_sink.is_some() || host_cb) {
            let should_emit = if is_final {
                true
            } else if !changed || throttle_ms == 0 {
                false
            } else {
                self.last_ipc_control_emit
                    .get(id)
                    .is_none_or(|t| t.elapsed() >= Duration::from_millis(throttle_ms as u64))
            };
            if should_emit {
                self.last_ipc_control_emit
                    .insert(id.to_string(), Instant::now());
                self.emit_ipc(InteractiveEvent::ControlChange {
                    id: id.to_string(),
                    value,
                    is_final,
                });
            }
        }
        if changed || is_final {
            cx.notify();
        }
    }
}
