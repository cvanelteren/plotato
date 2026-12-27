//! Native desktop interactive figure viewer powered by Zed's standalone `gpui 0.3`
//! backed by a non-blocking `RetainedGpuScene` background render pipeline.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use gpui::{
    App, Bounds, Context, FocusHandle, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ObjectFit, PathBuilder, Pixels, Point, Render, RenderImage, ScrollDelta,
    ScrollEvent, TitlebarOptions, Window, WindowBounds, WindowOptions, canvas, div, img, point,
    prelude::*, px, rgb, rgba, size,
};
use plotato_core::{AxesProjection, ControlDock, ControlSpec, FigureSpec, ParamValue, UpdateTier};
use plotato_layout::Rect;
use plotato_render_wgpu::RetainedGpuScene;
use plotato_style::Color;

use crate::WindowError;
use crate::export::ExportFormat;
use crate::ipc::{
    CallbackEventSink, HostCommand, IPC_PROTOCOL_VERSION, InteractiveEvent, InteractiveEventSink,
    spawn_stdio_ipc_reader, stdio_event_sink,
};
use crate::selection::{InteractionTool, data_to_canvas_2d};
use crate::state::ViewerState;
use crate::widgets::{
    PlaybackState, SliderTrackBoundsMap, advance_playback_step, dock_insets, effective_dock,
    render_widget_dock, snap_slider_value,
};
pub(crate) use crate::worker::bgra_to_render_image;
use crate::worker::{CompletedFrame, RenderJob, RenderWorker, snapshot_axes_views};

const TOP_HUD_HEIGHT_PX: f32 = 34.0;
const BOTTOM_HUD_HEIGHT_PX: f32 = 28.0;
const VIEWPORT_PAD_PX: f32 = 8.0;
const HOVER_THROTTLE_MS: u64 = 16;
const IDLE_CURSOR_HINT: &str =
    "Drag to pan/orbit | Scroll zoom | B/L select | [ / ] history | R reset";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HudPalette {
    pub(crate) canvas_bg: u32,
    pub(crate) frame_border: u32,
    pub(crate) bar_bg: u32,
    pub(crate) bar_border: u32,
    pub(crate) text_primary: u32,
    pub(crate) text_muted: u32,
    pub(crate) btn_bg: u32,
    pub(crate) btn_hover: u32,
    pub(crate) btn_active: u32,
    pub(crate) btn_border: u32,
    pub(crate) btn_disabled_text: u32,
    pub(crate) btn_toggled_bg: u32,
    pub(crate) btn_toggled_hover: u32,
    pub(crate) btn_toggled_border: u32,
    pub(crate) btn_toggled_text: u32,
    pub(crate) snap_badge_bg: u32,
    pub(crate) snap_badge_border: u32,
    pub(crate) snap_badge_text: u32,
    pub(crate) badge_quality_bg: u32,
    pub(crate) badge_quality_text: u32,
    pub(crate) badge_fast_bg: u32,
    pub(crate) badge_fast_text: u32,
    pub(crate) toast_ok: u32,
    pub(crate) toast_err: u32,
    pub(crate) divider: u32,
}

fn color_to_rgb_hex(c: Color) -> u32 {
    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

pub(crate) fn hud_palette_for_spec(spec: &FigureSpec) -> HudPalette {
    let bg = spec.effective_theme().figure_facecolor;
    let lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if lum < 0.45 {
        HudPalette {
            canvas_bg: color_to_rgb_hex(bg),
            frame_border: 0x2D3748,
            bar_bg: 0x111827,
            bar_border: 0x1F2937,
            text_primary: 0xF1F5F9,
            text_muted: 0x94A3B8,
            btn_bg: 0x1E293B,
            btn_hover: 0x334155,
            btn_active: 0x475569,
            btn_border: 0x334155,
            btn_disabled_text: 0x475569,
            btn_toggled_bg: 0x0C4A6E,
            btn_toggled_hover: 0x075985,
            btn_toggled_border: 0x38BDF8,
            btn_toggled_text: 0xBAE6FD,
            snap_badge_bg: 0x1E293B,
            snap_badge_border: 0x38BDF8,
            snap_badge_text: 0x7DD3FC,
            badge_quality_bg: 0x064E3B,
            badge_quality_text: 0x6EE7B7,
            badge_fast_bg: 0x78350F,
            badge_fast_text: 0xFDE68A,
            toast_ok: 0x5EEAD4,
            toast_err: 0xFCA5A5,
            divider: 0x334155,
        }
    } else {
        HudPalette {
            canvas_bg: 0xF0F0F0,
            frame_border: 0xD4D8DF,
            bar_bg: 0xF5F5F5,
            bar_border: 0xDCDCDC,
            text_primary: 0x1E293B,
            text_muted: 0x64748B,
            btn_bg: 0xFAFAFA,
            btn_hover: 0xEAEAEA,
            btn_active: 0xDFDFDF,
            btn_border: 0xCCCCCC,
            btn_disabled_text: 0x94A3B8,
            btn_toggled_bg: 0xE0F2FE,
            btn_toggled_hover: 0xBAE6FD,
            btn_toggled_border: 0x38BDF8,
            btn_toggled_text: 0x0369A1,
            snap_badge_bg: 0xEFF6FF,
            snap_badge_border: 0x60A5FA,
            snap_badge_text: 0x1D4ED8,
            badge_quality_bg: 0xDCFCE7,
            badge_quality_text: 0x166534,
            badge_fast_bg: 0xFEF3C7,
            badge_fast_text: 0x92400E,
            toast_ok: 0x0F766E,
            toast_err: 0xDC2626,
            divider: 0xCCCCCC,
        }
    }
}

struct WatchSessionGuard {
    stop: Arc<AtomicBool>,
    cleanup_path: Option<PathBuf>,
}

impl Drop for WatchSessionGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(ref path) = self.cleanup_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn file_signature(path: &Path) -> Option<(Option<SystemTime>, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok(), meta.len()))
}

fn spawn_spec_watcher(
    path: PathBuf,
    initial_spec: FigureSpec,
    stop: Arc<AtomicBool>,
    tx: async_channel::Sender<FigureSpec>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("plotato-spec-watcher".to_string())
        .spawn(move || {
            let mut last_sig: Option<(Option<SystemTime>, u64)> = None;
            let mut last_json: Option<String> = None;
            let mut needs_retry = false;

            if let Some(sig) = file_signature(&path)
                && let Ok(json) = std::fs::read_to_string(&path)
                && let Ok(parsed) = FigureSpec::from_json(&json)
            {
                last_sig = Some(sig);
                last_json = Some(json);
                if parsed != initial_spec && tx.send_blocking(parsed).is_err() {
                    return;
                }
            }

            while !stop.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(40));
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let Some(sig) = file_signature(&path) else {
                    continue;
                };
                if !needs_retry && last_sig.as_ref() == Some(&sig) {
                    continue;
                }
                let Ok(json) = std::fs::read_to_string(&path) else {
                    needs_retry = true;
                    continue;
                };
                if last_json.as_deref() == Some(json.as_str()) {
                    last_sig = Some(sig);
                    needs_retry = false;
                    continue;
                }
                let Ok(parsed) = FigureSpec::from_json(&json) else {
                    needs_retry = true;
                    continue;
                };
                last_sig = Some(sig);
                last_json = Some(json);
                needs_retry = false;
                if tx.send_blocking(parsed).is_err() {
                    break;
                }
            }
        })
        .expect("failed to spawn plotato spec watcher thread")
}

/// Interactive `gpui` view hosting a live `wgpu`-rendered Plotato figure, docked reactive
/// widgets, box/lasso selection overlays, hover inspector, 1-click Publish menu, and IPC.
pub struct FigureView {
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
}

impl FigureView {
    #[allow(clippy::too_many_arguments)]
    fn new(
        state: ViewerState,
        retained: RetainedGpuScene,
        initial_image: Arc<RenderImage>,
        watch_rx: Option<async_channel::Receiver<FigureSpec>>,
        watch_guard: Option<WatchSessionGuard>,
        ipc_rx: Option<async_channel::Receiver<HostCommand>>,
        ipc_sink: Option<Arc<dyn InteractiveEventSink>>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        let (tx, rx) = async_channel::bounded::<CompletedFrame>(4);
        let worker = RenderWorker::spawn(
            state.original_spec.clone(),
            state.layout.clone(),
            state.fast_mode,
            retained,
            tx,
        );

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
        Self {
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
        }
    }

    fn emit_ipc(&self, event: InteractiveEvent) {
        if let Some(ref sink) = self.ipc_sink {
            sink.emit(event);
        }
    }

    fn emit_viewport_or_camera_event(&self, axes_id: usize) {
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

    fn handle_host_command(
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

    fn update_slider_drag(&mut self, mouse_x: f32, is_final: bool, cx: &mut Context<Self>) {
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
        self.apply_control_update(&id, ParamValue::Number(snapped), is_final, cx);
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

    fn apply_control_update_internal(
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

        if let Ok(effect) = self.state.set_control_value(id, value.clone()) {
            self.request_apply_reactive(effect.tier);
        }

        if emit_ipc && (self.ipc_sink.is_some() || host_cb) {
            let should_emit = if is_final {
                true
            } else if throttle_ms == 0 {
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
        cx.notify();
    }

    pub(crate) fn toggle_slider_playback(
        &mut self,
        id: &str,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self.playback.toggle(id) {
            cx.notify();
            return;
        }
        let fps = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .and_then(|i| i.control(id))
            .and_then(|c| match c {
                ControlSpec::Slider { play: Some(p), .. } => Some(p.fps.clamp(1.0, 120.0)),
                _ => None,
            })
            .unwrap_or(24.0);
        self.playback_gen = self.playback_gen.wrapping_add(1);
        let my_gen = self.playback_gen;
        let control_id = id.to_string();
        let interval = Duration::from_secs_f64(1.0 / fps);

        cx.spawn_in(window, async move |weak, cx| {
            loop {
                cx.background_executor().timer(interval).await;
                let keep_going = weak
                    .update_in(cx, |this, _window, cx| {
                        if this.playback_gen != my_gen || !this.playback.is_playing(&control_id) {
                            return false;
                        }
                        let Some((min, max, step, mode, cur)) = this
                            .state
                            .current_spec
                            .interactive
                            .as_ref()
                            .and_then(|i| i.control(&control_id))
                            .and_then(|c| match c {
                                ControlSpec::Slider {
                                    min,
                                    max,
                                    step,
                                    value,
                                    play: Some(p),
                                    ..
                                } => {
                                    let cur = this
                                        .state
                                        .control_value(&control_id)
                                        .and_then(ParamValue::as_f64)
                                        .unwrap_or(*value);
                                    Some((*min, *max, *step, p.loop_mode, cur))
                                }
                                _ => None,
                            })
                        else {
                            this.playback.stop(&control_id);
                            return false;
                        };
                        let dir = this
                            .playback
                            .playing
                            .entry(control_id.clone())
                            .or_insert(1.0);
                        let (next_val, cont) =
                            advance_playback_step(cur, min, max, step, mode, dir);
                        if !cont {
                            this.playback.stop(&control_id);
                        }
                        this.apply_control_update(
                            &control_id,
                            ParamValue::Number(next_val),
                            !cont,
                            cx,
                        );
                        cont
                    })
                    .unwrap_or(false);
                if !keep_going {
                    break;
                }
            }
        })
        .detach();
        cx.notify();
    }

    /// Compute the fitted figure sheet rect `(origin_x, origin_y, img_w, img_h, scale)` inside
    /// the viewport, subtracting HUD bars, active widget dock insets, padding, and frame border.
    fn fitted_sheet_rect(&self, window: &Window) -> (f64, f64, f64, f64, f64) {
        let vp = window.viewport_size();
        let vp_w: f32 = vp.width.into();
        let vp_h: f32 = vp.height.into();
        let (dock_top, dock_right, dock_bottom, dock_left) = dock_insets(
            self.state.current_spec.interactive.as_ref(),
            self.widget_dock_collapsed,
        );
        let avail_w = (vp_w - dock_left - dock_right - 2.0 * VIEWPORT_PAD_PX - 2.0).max(1.0) as f64;
        let avail_h = (vp_h
            - TOP_HUD_HEIGHT_PX
            - BOTTOM_HUD_HEIGHT_PX
            - dock_top
            - dock_bottom
            - 2.0 * VIEWPORT_PAD_PX
            - 2.0)
            .max(1.0) as f64;
        let fig_w = self.state.layout.figure_width_pt.max(1.0);
        let fig_h = self.state.layout.figure_height_pt.max(1.0);
        let scale = (avail_w / fig_w).min(avail_h / fig_h);
        let img_w = fig_w * scale;
        let img_h = fig_h * scale;
        let origin_x = (dock_left + VIEWPORT_PAD_PX) as f64 + 1.0 + 0.5 * (avail_w - img_w);
        let origin_y =
            (TOP_HUD_HEIGHT_PX + dock_top + VIEWPORT_PAD_PX) as f64 + 1.0 + 0.5 * (avail_h - img_h);
        (origin_x, origin_y, img_w, img_h, scale)
    }

    fn window_pos_to_canvas_pt(&self, pos: Point<Pixels>, window: &Window) -> (f64, f64) {
        let (origin_x, origin_y, _, _, scale) = self.fitted_sheet_rect(window);
        let px_x: f32 = pos.x.into();
        let px_y: f32 = pos.y.into();
        (
            (px_x as f64 - origin_x) / scale,
            (px_y as f64 - origin_y) / scale,
        )
    }

    fn set_render_image(&mut self, next: Arc<RenderImage>, window: &mut Window) {
        if let Some(old) = self.render_image.replace(next) {
            let _ = window.drop_image(old);
        }
    }

    fn request_replace_spec(&mut self, spec: FigureSpec, _cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        self.drag_target = None;
        self.drag_snapshot_pushed = false;
        self.dirty_hq = false;
        self.view_gen = self.view_gen.wrapping_add(1);
        self.worker.submit(RenderJob::ReplaceSpec {
            spec: Box::new(spec),
            generation: self.view_gen,
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
    }

    fn request_apply_reactive(&mut self, tier: UpdateTier) {
        self.view_gen = self.view_gen.wrapping_add(1);
        self.dirty_hq = tier == UpdateTier::UniformViewOnly;
        self.worker.submit(RenderJob::ApplyReactive {
            frame_gen: self.view_gen,
            spec: Box::new(self.state.current_spec.clone()),
            tier,
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
    }

    fn request_interactive(&mut self) {
        self.view_gen = self.view_gen.wrapping_add(1);
        self.dirty_hq = true;
        self.worker.submit(RenderJob::Interactive {
            frame_gen: self.view_gen,
            updates: snapshot_axes_views(&self.state.current_spec),
        });
    }

    fn request_hq_settle(&mut self) {
        self.view_gen = self.view_gen.wrapping_add(1);
        self.worker.submit(RenderJob::SettleHq {
            frame_gen: self.view_gen,
            updates: snapshot_axes_views(&self.state.current_spec),
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
    }

    fn request_undo(&mut self, cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        if self.state.undo_view() {
            self.request_hq_settle();
            cx.notify();
        }
    }

    fn request_redo(&mut self, cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        if self.state.redo_view() {
            self.request_hq_settle();
            cx.notify();
        }
    }

    fn request_reset(&mut self, cx: &mut Context<Self>) {
        self.scroll_gesture_active = false;
        self.playback.stop_all();
        self.state.reset_view();
        self.view_gen = self.view_gen.wrapping_add(1);
        self.dirty_hq = false;
        self.worker.submit(RenderJob::Reset {
            frame_gen: self.view_gen,
            dpi: self.state.dpi,
            fast_mode: self.state.fast_mode,
        });
        cx.notify();
    }

    fn toggle_quality(&mut self, cx: &mut Context<Self>) {
        self.state.toggle_quality();
        self.request_hq_settle();
        cx.notify();
    }

    fn toggle_grid(&mut self, cx: &mut Context<Self>) {
        self.state.toggle_grid();
        self.request_hq_settle();
        cx.notify();
    }

    fn toggle_tool(&mut self, target: InteractionTool, cx: &mut Context<Self>) {
        let next = if self.state.tool == target {
            InteractionTool::PanOrbit
        } else {
            target
        };
        self.state.set_tool(next);
        self.publish_menu_open = false;
        cx.notify();
    }

    fn export_format(&mut self, format: ExportFormat, cx: &mut Context<Self>) {
        self.publish_menu_open = false;
        let dir = self
            .state
            .export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        if let Ok((path, bytes)) = self.state.export_current_view_with_bytes(format, &dir) {
            self.emit_ipc(InteractiveEvent::Exported {
                format: format.ipc_name().to_string(),
                path: path.display().to_string(),
                bytes,
            });
        }
        cx.notify();
    }

    fn export_clean_json(&mut self, cx: &mut Context<Self>) {
        self.publish_menu_open = false;
        let dir = self
            .state
            .export_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        if let Ok((path, bytes)) = self.state.export_clean_json(&dir) {
            self.emit_ipc(InteractiveEvent::Exported {
                format: "json".to_string(),
                path: path.display().to_string(),
                bytes,
            });
        }
        cx.notify();
    }

    fn handle_key_down(
        &mut self,
        event: &KeyDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let mods = &event.keystroke.modifiers;
        let key = event.keystroke.key.to_ascii_lowercase();
        let primary_mod = mods.platform || mods.control;

        if primary_mod && !mods.alt && !mods.function {
            match key.as_str() {
                "z" if mods.shift => self.request_redo(cx),
                "z" => self.request_undo(cx),
                "s" if !mods.shift => self.export_format(ExportFormat::Svg, cx),
                _ => {}
            }
            return;
        }
        if mods.control || mods.alt || mods.platform || mods.function {
            return;
        }

        match key.as_str() {
            "escape" => {
                self.publish_menu_open = false;
                self.open_dropdown_id = None;
                self.state.clear_selection();
                self.state.set_tool(InteractionTool::PanOrbit);
                cx.notify();
            }
            "backspace" | "[" => self.request_undo(cx),
            "]" => self.request_redo(cx),
            "r" | "home" => self.request_reset(cx),
            "q" => self.toggle_quality(cx),
            "g" => self.toggle_grid(cx),
            "b" => self.toggle_tool(InteractionTool::BoxSelect, cx),
            "l" => self.toggle_tool(InteractionTool::LassoSelect, cx),
            "w" => self.toggle_widget_dock_collapsed(cx),
            "s" => self.export_format(ExportFormat::Svg, cx),
            "d" | "e" => self.export_format(ExportFormat::Pdf, cx),
            "p" => self.export_format(ExportFormat::Png, cx),
            "t" if mods.shift => self.export_format(ExportFormat::Tiff600, cx),
            "t" => self.export_format(ExportFormat::Tiff300, cx),
            "h" => self.export_format(ExportFormat::Html, cx),
            _ => {}
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hud_button(
        &self,
        id: &'static str,
        label: impl Into<String>,
        toggled: bool,
        disabled: bool,
        palette: HudPalette,
        on_click: impl Fn(&mut Self, &gpui::ClickEvent, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (bg, hover_bg, border, text) = if disabled {
            (
                palette.btn_bg,
                palette.btn_bg,
                palette.btn_border,
                palette.btn_disabled_text,
            )
        } else if toggled {
            (
                palette.btn_toggled_bg,
                palette.btn_toggled_hover,
                palette.btn_toggled_border,
                palette.btn_toggled_text,
            )
        } else {
            (
                palette.btn_bg,
                palette.btn_hover,
                palette.btn_border,
                palette.text_primary,
            )
        };
        let mut el = div()
            .id(id)
            .px_2()
            .py(px(2.0))
            .bg(rgb(bg))
            .border_1()
            .border_color(rgb(border))
            .rounded_sm()
            .text_xs()
            .text_color(rgb(text))
            .child(label.into());
        if !disabled {
            el = el
                .hover(move |style| style.bg(rgb(hover_bg)))
                .active(move |style| style.bg(rgb(palette.btn_active)))
                .cursor_pointer()
                .on_click(cx.listener(on_click));
        }
        el
    }

    fn render_publish_menu(&self, palette: HudPalette, cx: &mut Context<Self>) -> gpui::Div {
        const ITEMS: [(&str, &str, Option<ExportFormat>); 7] = [
            (
                "pub-pdf",
                "Publication PDF (Vector)",
                Some(ExportFormat::Pdf),
            ),
            (
                "pub-svg",
                "Publication SVG (Vector)",
                Some(ExportFormat::Svg),
            ),
            (
                "pub-typst",
                "Publication Typst (.typ)",
                Some(ExportFormat::Typst),
            ),
            (
                "pub-tiff300",
                "Journal TIFF 300 DPI (Lossless LZW)",
                Some(ExportFormat::Tiff300),
            ),
            (
                "pub-tiff600",
                "Journal TIFF 600 DPI (Lossless LZW)",
                Some(ExportFormat::Tiff600),
            ),
            (
                "pub-html",
                "Interactive Web App (.html, Zero-JS)",
                Some(ExportFormat::Html),
            ),
            ("pub-json", "Clean FigureSpec (.json, stripped)", None),
        ];

        let mut menu = div()
            .absolute()
            .top(px(TOP_HUD_HEIGHT_PX - 2.0))
            .left(px(340.0))
            .w(px(230.0))
            .p_1()
            .rounded_sm()
            .bg(rgb(palette.bar_bg))
            .border_1()
            .border_color(rgb(palette.btn_border))
            .flex()
            .flex_col()
            .gap(px(2.0));
        for (id, text, fmt_opt) in ITEMS {
            menu = menu.child(
                div()
                    .id(id)
                    .px_2()
                    .py(px(3.0))
                    .rounded_sm()
                    .text_xs()
                    .text_color(rgb(palette.text_primary))
                    .cursor_pointer()
                    .hover(move |s| s.bg(rgb(palette.btn_hover)))
                    .on_click(cx.listener(move |this, _, _, cx| match fmt_opt {
                        Some(fmt) => this.export_format(fmt, cx),
                        None => this.export_clean_json(cx),
                    }))
                    .child(text),
            );
        }
        menu
    }

    fn render_sheet_overlays(
        &self,
        scale: f64,
        img_w: f64,
        img_h: f64,
        palette: HudPalette,
    ) -> Vec<gpui::AnyElement> {
        let mut overlays: Vec<gpui::AnyElement> = Vec::new();

        // 1. Box marquee during drag
        if let Some((x0, y0, x1, y1)) = self.state.selection.draft_box_pt {
            let left = (x0.min(x1) * scale) as f32;
            let top = (y0.min(y1) * scale) as f32;
            let w = ((x1 - x0).abs() * scale).max(1.0) as f32;
            let h = ((y1 - y0).abs() * scale).max(1.0) as f32;
            overlays.push(
                div()
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .w(px(w))
                    .h(px(h))
                    .bg(rgba(0x38BDF82E))
                    .border_1()
                    .border_color(rgb(0x0284C7))
                    .into_any_element(),
            );
        }

        // 2. Lasso freehand polyline during drag
        if self.state.selection.draft_lasso_pt.len() >= 2 {
            let pts: Vec<(f32, f32)> = self
                .state
                .selection
                .draft_lasso_pt
                .iter()
                .map(|&(x, y)| ((x * scale) as f32, (y * scale) as f32))
                .collect();
            overlays.push(
                canvas(
                    |_, _, _| {},
                    move |bounds, (), window, _cx| {
                        let ox: f32 = bounds.origin.x.into();
                        let oy: f32 = bounds.origin.y.into();
                        let mut stroke = PathBuilder::stroke(px(1.5));
                        stroke.move_to(point(px(ox + pts[0].0), px(oy + pts[0].1)));
                        for &(x, y) in &pts[1..] {
                            stroke.line_to(point(px(ox + x), px(oy + y)));
                        }
                        stroke.close();
                        if let Ok(path) = stroke.build() {
                            window.paint_path(path, rgb(0x0284C7));
                        }
                    },
                )
                .absolute()
                .size_full()
                .into_any_element(),
            );
        }

        // 3. Committed + linked selected point highlight rings (zero GPU retessellation)
        for pt in self
            .state
            .selection
            .committed_points
            .iter()
            .chain(self.state.selection.linked_points.iter())
            .take(512)
        {
            if let Some(al) = self
                .state
                .layout
                .axes
                .iter()
                .find(|a| a.axes_id == pt.axes_id)
                && let Some(ax) = self.state.current_spec.axes_ref(pt.axes_id)
                && let Some((cx_pt, cy_pt)) = data_to_canvas_2d(al, ax, pt.x, pt.y)
            {
                let sx = (cx_pt * scale) as f32;
                let sy = (cy_pt * scale) as f32;
                overlays.push(
                    div()
                        .absolute()
                        .left(px(sx - 4.0))
                        .top(px(sy - 4.0))
                        .w(px(8.0))
                        .h(px(8.0))
                        .rounded_full()
                        .bg(rgba(0xF59E0B55))
                        .border_1()
                        .border_color(rgb(0xD97706))
                        .into_any_element(),
                );
            }
        }

        // 4. Floating hover inspector crosshair + pill card near snapped point
        let hover_enabled = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .is_none_or(|i| i.layout.hover_inspector);
        if hover_enabled
            && !self.state.selection.is_drafting()
            && let Some(hovered) = self.state.hovered_point()
            && let Some(al) = self
                .state
                .layout
                .axes
                .iter()
                .find(|a| a.axes_id == hovered.axes_id)
            && let Some(ax) = self.state.current_spec.axes_ref(hovered.axes_id)
            && let Some((cx_pt, cy_pt)) = data_to_canvas_2d(al, ax, hovered.x, hovered.y)
        {
            let pb = al.plot_box;
            let sx = (cx_pt * scale) as f32;
            let sy = (cy_pt * scale) as f32;
            let pb_left = (pb.x * scale) as f32;
            let pb_top = (pb.y * scale) as f32;
            let pb_w = (pb.width * scale).max(1.0) as f32;
            let pb_h = (pb.height * scale).max(1.0) as f32;

            // Clipped vertical + horizontal hairlines
            overlays.push(
                div()
                    .absolute()
                    .left(px(sx))
                    .top(px(pb_top))
                    .w(px(1.0))
                    .h(px(pb_h))
                    .bg(rgba(0x38BDF866))
                    .into_any_element(),
            );
            overlays.push(
                div()
                    .absolute()
                    .left(px(pb_left))
                    .top(px(sy))
                    .w(px(pb_w))
                    .h(px(1.0))
                    .bg(rgba(0x38BDF866))
                    .into_any_element(),
            );

            // Snapped marker ring + floating readout pill
            overlays.push(
                div()
                    .absolute()
                    .left(px(sx - 4.0))
                    .top(px(sy - 4.0))
                    .w(px(8.0))
                    .h(px(8.0))
                    .rounded_full()
                    .bg(rgb(palette.snap_badge_border))
                    .border_1()
                    .border_color(rgb(palette.bar_bg))
                    .into_any_element(),
            );
            let card_left = if (sx as f64) + 180.0 > img_w {
                (sx - 172.0).max(4.0)
            } else {
                sx + 10.0
            };
            let card_top = if (sy as f64) - 26.0 < 4.0 {
                (sy + 10.0).min((img_h - 24.0).max(4.0) as f32)
            } else {
                sy - 26.0
            };
            overlays.push(
                div()
                    .absolute()
                    .left(px(card_left))
                    .top(px(card_top))
                    .px_2()
                    .py(px(2.0))
                    .rounded_sm()
                    .bg(rgb(palette.snap_badge_bg))
                    .border_1()
                    .border_color(rgb(palette.snap_badge_border))
                    .text_xs()
                    .text_color(rgb(palette.snap_badge_text))
                    .child(hovered.format_readout())
                    .into_any_element(),
            );
        }

        overlays
    }
}

impl Render for FigureView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = hud_palette_for_spec(&self.state.current_spec);
        let grid_on = self.state.is_grid_enabled();
        let (badge_label, badge_bg, badge_text) = if self.state.fast_mode {
            ("Fast", palette.badge_fast_bg, palette.badge_fast_text)
        } else {
            (
                "Quality",
                palette.badge_quality_bg,
                palette.badge_quality_text,
            )
        };

        let can_undo = self.state.can_undo();
        let can_redo = self.state.can_redo();
        let box_active = self.state.tool == InteractionTool::BoxSelect;
        let lasso_active = self.state.tool == InteractionTool::LassoSelect;

        let top_hud = div()
            .h(px(TOP_HUD_HEIGHT_PX))
            .w_full()
            .px_2()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .bg(rgb(palette.bar_bg))
            .border_b_1()
            .border_color(rgb(palette.bar_border))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_1()
                    .child(self.hud_button(
                        "btn-undo",
                        "<",
                        false,
                        !can_undo,
                        palette,
                        |this, _, _, cx| this.request_undo(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-redo",
                        ">",
                        false,
                        !can_redo,
                        palette,
                        |this, _, _, cx| this.request_redo(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-reset",
                        "Reset (R)",
                        false,
                        false,
                        palette,
                        |this, _, _, cx| this.request_reset(cx),
                        cx,
                    ))
                    .child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                    .child(self.hud_button(
                        "btn-box-select",
                        "Box (B)",
                        box_active,
                        false,
                        palette,
                        |this, _, _, cx| this.toggle_tool(InteractionTool::BoxSelect, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-lasso-select",
                        "Lasso (L)",
                        lasso_active,
                        false,
                        palette,
                        |this, _, _, cx| this.toggle_tool(InteractionTool::LassoSelect, cx),
                        cx,
                    ))
                    .child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                    .child(self.hud_button(
                        "btn-quality",
                        "Quality (Q)",
                        !self.state.fast_mode,
                        false,
                        palette,
                        |this, _, _, cx| this.toggle_quality(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-grid",
                        "Grid (G)",
                        grid_on,
                        false,
                        palette,
                        |this, _, _, cx| this.toggle_grid(cx),
                        cx,
                    ))
                    .child(div().mx_1().w(px(1.0)).h(px(16.0)).bg(rgb(palette.divider)))
                    .child(self.hud_button(
                        "btn-svg",
                        "SVG (S)",
                        false,
                        false,
                        palette,
                        |this, _, _, cx| this.export_format(ExportFormat::Svg, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-pdf",
                        "PDF (E)",
                        false,
                        false,
                        palette,
                        |this, _, _, cx| this.export_format(ExportFormat::Pdf, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-png",
                        "PNG (P)",
                        false,
                        false,
                        palette,
                        |this, _, _, cx| this.export_format(ExportFormat::Png, cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-publish",
                        "Publish...",
                        self.publish_menu_open,
                        false,
                        palette,
                        |this, _, _, cx| {
                            this.publish_menu_open = !this.publish_menu_open;
                            this.open_dropdown_id = None;
                            cx.notify();
                        },
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .px_2()
                            .py(px(1.0))
                            .rounded_sm()
                            .bg(rgb(badge_bg))
                            .text_xs()
                            .text_color(rgb(badge_text))
                            .child(badge_label),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(palette.text_muted))
                            .child(format!("{:.1} ms", self.state.last_render_ms)),
                    ),
            );

        let mut viewport = div()
            .id("plot-viewport")
            .flex_1()
            .size_full()
            .flex()
            .items_center()
            .justify_center()
            .p(px(VIEWPORT_PAD_PX))
            .bg(rgb(palette.canvas_bg))
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    this.focus_handle.focus(window, cx);
                    this.publish_menu_open = false;
                    this.open_dropdown_id = None;
                    this.scroll_gesture_active = false;
                    let pt = this.window_pos_to_canvas_pt(event.position, window);
                    if event.click_count >= 2 && this.state.tool == InteractionTool::PanOrbit {
                        this.drag_target = None;
                        this.drag_snapshot_pushed = false;
                        this.last_mouse_pt = None;
                        this.request_reset(cx);
                        return;
                    }
                    let effective_tool =
                        if this.state.tool == InteractionTool::PanOrbit && event.modifiers.shift {
                            this.temp_box_select_active = true;
                            InteractionTool::BoxSelect
                        } else {
                            this.temp_box_select_active = false;
                            this.state.tool
                        };
                    match effective_tool {
                        InteractionTool::BoxSelect => {
                            if let Some(axes_id) = this.state.hit_test_axes(pt.0, pt.1) {
                                this.state
                                    .selection
                                    .begin_box(axes_id, pt.0, pt.1, "brush_0");
                            }
                            this.drag_target = None;
                            cx.notify();
                        }
                        InteractionTool::LassoSelect => {
                            if let Some(axes_id) = this.state.hit_test_axes(pt.0, pt.1) {
                                this.state
                                    .selection
                                    .begin_lasso(axes_id, pt.0, pt.1, "brush_0");
                            }
                            this.drag_target = None;
                            cx.notify();
                        }
                        InteractionTool::PanOrbit => {
                            this.drag_target =
                                this.state.hit_test_axes(pt.0, pt.1).and_then(|id| {
                                    this.state
                                        .layout
                                        .axes
                                        .iter()
                                        .find(|a| a.axes_id == id)
                                        .map(|a| (id, a.plot_box))
                                });
                            this.drag_snapshot_pushed = false;
                            this.last_mouse_pt = Some(pt);
                            this.state.update_cursor(pt.0, pt.1);
                            cx.notify();
                        }
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _event: &MouseUpEvent, _window, cx| {
                    if this.state.selection.is_drafting() {
                        if this
                            .state
                            .selection
                            .commit(&this.state.current_spec, &this.state.layout)
                        {
                            let count = this.state.selection.committed_points.len();
                            this.state.status_message = Some(format!("Selected {count} point(s)"));
                            if let Some(axes_id) = this.state.selection.active_axes_id {
                                this.emit_ipc(InteractiveEvent::Selection {
                                    brush_id: this.state.selection.brush_id.clone(),
                                    axes_id,
                                    mode: this.state.selection.mode,
                                    indices: this.state.selection.committed_indices.clone(),
                                    points: this.state.selection.committed_points.clone(),
                                    bounds: this.state.selection.data_bounds,
                                });
                            }
                        }
                        this.temp_box_select_active = false;
                        cx.notify();
                        return;
                    }
                    let finished_axes = this.drag_target.map(|(id, _)| id);
                    this.drag_target = None;
                    this.drag_snapshot_pushed = false;
                    this.last_mouse_pt = None;
                    if this.dirty_hq {
                        this.request_hq_settle();
                        if let Some(aid) = finished_axes {
                            this.emit_viewport_or_camera_event(aid);
                        }
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                let pt = this.window_pos_to_canvas_pt(event.position, window);
                if event.dragging() {
                    if this.state.selection.is_drafting() {
                        if this.state.selection.draft_box_pt.is_some() {
                            this.state.selection.update_box(pt.0, pt.1);
                        } else {
                            this.state.selection.push_lasso_point(pt.0, pt.1);
                        }
                        cx.notify();
                        return;
                    }
                    if let (Some((axes_id, pb)), Some(prev)) =
                        (this.drag_target, this.last_mouse_pt)
                    {
                        let pre_drag_snap = if !this.drag_snapshot_pushed {
                            Some(this.state.capture_view_snapshot())
                        } else {
                            None
                        };
                        if this.state.drag_locked_from(axes_id, pb, prev, pt) {
                            if let Some(before) = pre_drag_snap {
                                let after = this.state.capture_view_snapshot();
                                if before != after {
                                    this.state.push_snapshot_before_mutation(before);
                                    this.drag_snapshot_pushed = true;
                                }
                            }
                            this.last_mouse_pt = Some(pt);
                            this.request_interactive();
                            return;
                        }
                    }
                } else {
                    if this.dirty_hq && this.drag_target.is_some() {
                        this.request_hq_settle();
                    }
                    this.drag_target = None;
                    this.drag_snapshot_pushed = false;
                    this.last_mouse_pt = None;
                }
                if this.last_hover_notify.elapsed() >= Duration::from_millis(HOVER_THROTTLE_MS) {
                    this.last_hover_notify = Instant::now();
                    this.state.update_cursor(pt.0, pt.1);
                    cx.notify();
                }
            }))
            .on_scroll(cx.listener(|this, event: &ScrollEvent, window, cx| {
                let dy = match event.delta {
                    ScrollDelta::Lines(delta) => delta.y as f64,
                    ScrollDelta::Pixels(delta) => {
                        let py: f32 = delta.y.into();
                        (py as f64) / 24.0
                    }
                };
                if dy.abs() < 1e-6 {
                    return;
                }
                let factor = (-dy * 0.12).exp().clamp(0.5, 2.0);
                let pt = this.window_pos_to_canvas_pt(event.position, window);
                let pre_scroll_snap = if !this.scroll_gesture_active {
                    Some(this.state.capture_view_snapshot())
                } else {
                    None
                };
                let changed = if event.modifiers.shift {
                    this.state.zoom_fov_at_fast(pt.0, pt.1, factor)
                        || this.state.zoom_at_fast(pt.0, pt.1, factor)
                } else {
                    this.state.zoom_at_fast(pt.0, pt.1, factor)
                };
                if changed {
                    let scrolled_axes = this.state.hit_test_axes(pt.0, pt.1);
                    if let Some(before) = pre_scroll_snap {
                        this.state.push_snapshot_before_mutation(before);
                        this.scroll_gesture_active = true;
                    }
                    this.request_interactive();
                    this.scroll_settle_gen = this.scroll_settle_gen.wrapping_add(1);
                    let my_gen = this.scroll_settle_gen;
                    cx.spawn_in(window, async move |weak, cx| {
                        cx.background_executor()
                            .timer(Duration::from_millis(120))
                            .await;
                        let _ = weak.update_in(cx, |this, _window, cx| {
                            if this.scroll_settle_gen == my_gen {
                                this.scroll_gesture_active = false;
                                if this.dirty_hq {
                                    this.request_hq_settle();
                                    if let Some(aid) = scrolled_axes {
                                        this.emit_viewport_or_camera_event(aid);
                                    }
                                }
                                cx.notify();
                            }
                        });
                    })
                    .detach();
                }
            }));

        if let Some(rendered) = &self.render_image {
            let (_, _, img_w, img_h, scale) = self.fitted_sheet_rect(window);
            let overlays = self.render_sheet_overlays(scale, img_w, img_h, palette);
            let mut sheet = div()
                .relative()
                .w(px(img_w as f32 + 2.0))
                .h(px(img_h as f32 + 2.0))
                .border_1()
                .border_color(rgb(palette.frame_border))
                .overflow_hidden()
                .child(
                    img(rendered.clone())
                        .size_full()
                        .object_fit(ObjectFit::Contain),
                );
            for ov in overlays {
                sheet = sheet.child(ov);
            }
            viewport = viewport.child(sheet);
        }

        // Compose viewport + optional docked reactive widget bar
        let widget_dock = self
            .state
            .current_spec
            .interactive
            .as_ref()
            .filter(|i| !i.controls.is_empty())
            .map(|inter| {
                let dock = effective_dock(inter);
                let el =
                    render_widget_dock(inter, dock, self.widget_dock_collapsed, palette, self, cx);
                (dock, el)
            });

        let main_area = match widget_dock {
            Some((ControlDock::Top, dock_el)) => {
                if self.widget_dock_collapsed {
                    viewport.into_any_element()
                } else {
                    div()
                        .flex_1()
                        .w_full()
                        .flex()
                        .flex_col()
                        .child(dock_el)
                        .child(viewport)
                        .into_any_element()
                }
            }
            Some((ControlDock::Bottom | ControlDock::Auto, dock_el)) => {
                if self.widget_dock_collapsed {
                    viewport.into_any_element()
                } else {
                    div()
                        .flex_1()
                        .w_full()
                        .flex()
                        .flex_col()
                        .child(viewport)
                        .child(dock_el)
                        .into_any_element()
                }
            }
            Some((ControlDock::Right, dock_el)) => div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .child(viewport)
                .child(dock_el)
                .into_any_element(),
            Some((ControlDock::Left, dock_el)) => div()
                .flex_1()
                .w_full()
                .flex()
                .flex_row()
                .child(dock_el)
                .child(viewport)
                .into_any_element(),
            None => viewport.into_any_element(),
        };

        let (cursor_text, cursor_color) = match self.state.cursor_readout() {
            Some(readout) => (readout.to_string(), palette.text_primary),
            None => (IDLE_CURSOR_HINT.to_string(), palette.text_muted),
        };
        let status_toast = self.state.status_message().unwrap_or("");
        let toast_color = if status_toast.starts_with("Export error")
            || status_toast.starts_with("Render error")
            || status_toast.starts_with("IPC")
        {
            palette.toast_err
        } else {
            palette.toast_ok
        };

        let mut cursor_group = div()
            .flex()
            .flex_row()
            .items_center()
            .gap_2()
            .child(div().text_color(rgb(cursor_color)).child(cursor_text));
        if let Some(hovered) = self.state.hovered_point() {
            cursor_group = cursor_group.child(
                div()
                    .px_2()
                    .py(px(1.0))
                    .rounded_sm()
                    .bg(rgb(palette.snap_badge_bg))
                    .border_1()
                    .border_color(rgb(palette.snap_badge_border))
                    .text_color(rgb(palette.snap_badge_text))
                    .child(hovered.format_readout()),
            );
        }

        let bottom_hud = div()
            .h(px(BOTTOM_HUD_HEIGHT_PX))
            .w_full()
            .px_3()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .bg(rgb(palette.bar_bg))
            .border_t_1()
            .border_color(rgb(palette.bar_border))
            .text_xs()
            .child(cursor_group)
            .child(
                div()
                    .text_color(rgb(toast_color))
                    .child(status_toast.to_string()),
            );

        let mut root = div()
            .id("plotato-viewer-root")
            .relative()
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _window, cx| {
                if this.active_slider_drag.is_some() && event.dragging() {
                    let mx: f32 = event.position.x.into();
                    this.update_slider_drag(mx, false, cx);
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, _window, cx| {
                    if this.active_slider_drag.is_some() {
                        let mx: f32 = event.position.x.into();
                        this.update_slider_drag(mx, true, cx);
                        this.active_slider_drag = None;
                    }
                }),
            )
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(palette.canvas_bg))
            .child(top_hud)
            .child(main_area)
            .child(bottom_hud);

        if self.publish_menu_open {
            root = root.child(self.render_publish_menu(palette, cx));
        }
        root
    }
}

/// Launch the interactive native desktop figure viewer window for `spec`.
pub fn show_figure(spec: FigureSpec, title: Option<&str>) -> Result<(), WindowError> {
    show_figure_with_ipc(spec, title, None, false, false)
}

/// Launch the interactive native desktop figure viewer window for `spec`, optionally
/// watching `watch_path` on disk for live `FigureSpec` JSON updates.
pub fn show_figure_watching(
    spec: FigureSpec,
    title: Option<&str>,
    watch_path: Option<PathBuf>,
    cleanup_on_exit: bool,
) -> Result<(), WindowError> {
    show_figure_with_ipc(spec, title, watch_path, cleanup_on_exit, false)
}

/// Launch the interactive native desktop viewer with optional `--watch` and `--stdio-ipc`.
pub fn show_figure_with_ipc(
    spec: FigureSpec,
    title: Option<&str>,
    watch_path: Option<PathBuf>,
    cleanup_on_exit: bool,
    stdio_ipc: bool,
) -> Result<(), WindowError> {
    let (ipc_rx, ipc_sink, ipc_stop, ipc_handle) = if stdio_ipc {
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = async_channel::unbounded::<HostCommand>();
        let handle = spawn_stdio_ipc_reader(tx, Arc::clone(&stop));
        (Some(rx), Some(stdio_event_sink()), Some(stop), Some(handle))
    } else {
        (None, None, None, None)
    };
    let result = run_viewer_window(spec, title, watch_path, cleanup_on_exit, ipc_rx, ipc_sink);
    if let Some(stop) = ipc_stop {
        stop.store(true, Ordering::Relaxed);
    }
    drop(ipc_handle);
    result
}

/// Launch the interactive native desktop viewer with an in-process Rust event callback.
pub fn show_figure_with_callbacks(
    spec: FigureSpec,
    title: Option<&str>,
    on_event: impl Fn(InteractiveEvent) -> Option<HostCommand> + Send + 'static,
) -> Result<(), WindowError> {
    let (tx, rx) = async_channel::unbounded::<HostCommand>();
    let sink: Arc<dyn InteractiveEventSink> = Arc::new(CallbackEventSink::new(on_event, tx));
    run_viewer_window(spec, title, None, false, Some(rx), Some(sink))
}

fn run_viewer_window(
    spec: FigureSpec,
    title: Option<&str>,
    watch_path: Option<PathBuf>,
    cleanup_on_exit: bool,
    ipc_rx: Option<async_channel::Receiver<HostCommand>>,
    ipc_sink: Option<Arc<dyn InteractiveEventSink>>,
) -> Result<(), WindowError> {
    let t0 = Instant::now();
    let mut state = ViewerState::new(spec)?;
    let opts = state.render_options();
    let retained = RetainedGpuScene::build(&state.current_spec, &state.layout, &opts)?;
    let initial_bgra =
        retained.render_interactive(&state.current_spec, opts.dpi, opts.msaa, true)?;
    state.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let initial_image = bgra_to_render_image(initial_bgra)?;

    let (dock_top, dock_right, dock_bottom, dock_left) =
        dock_insets(state.current_spec.interactive.as_ref(), false);
    let raw_w = (state.layout.figure_width_pt * (4.0 / 3.0)) as f32;
    let raw_h = (state.layout.figure_height_pt * (4.0 / 3.0)) as f32;
    let scale = (1360.0 / raw_w.max(1.0))
        .min(840.0 / raw_h.max(1.0))
        .min(1.0);
    let display_w = (raw_w * scale).max(320.0);
    let display_h = (raw_h * scale).max(240.0);

    let win_w = (display_w + dock_left + dock_right + 2.0 * VIEWPORT_PAD_PX + 2.0).max(760.0);
    let win_h = display_h
        + TOP_HUD_HEIGHT_PX
        + BOTTOM_HUD_HEIGHT_PX
        + dock_top
        + dock_bottom
        + 2.0 * VIEWPORT_PAD_PX
        + 2.0;
    let window_title = title.unwrap_or("Plotato Viewer").to_string();

    let cleanup_path = if cleanup_on_exit {
        watch_path.clone()
    } else {
        None
    };

    let (watch_rx, watch_guard, watcher_stop, watcher_handle) = if let Some(path) = watch_path {
        let stop = Arc::new(AtomicBool::new(false));
        let (watch_tx, watch_rx) = async_channel::bounded::<FigureSpec>(4);
        let handle = spawn_spec_watcher(
            path,
            state.original_spec.clone(),
            Arc::clone(&stop),
            watch_tx,
        );
        let guard = WatchSessionGuard {
            stop: Arc::clone(&stop),
            cleanup_path: cleanup_path.clone(),
        };
        (Some(watch_rx), Some(guard), Some(stop), Some(handle))
    } else {
        (None, None, None, None)
    };

    let on_close_stop = watcher_stop.clone();
    let on_close_cleanup = cleanup_path.clone();

    gpui_platform::application().run(move |cx: &mut App| {
        cx.on_window_closed(move |cx, _| {
            if cx.windows().is_empty() {
                if let Some(ref stop) = on_close_stop {
                    stop.store(true, Ordering::Relaxed);
                }
                if let Some(ref path) = on_close_cleanup {
                    let _ = std::fs::remove_file(path);
                }
                cx.quit();
            }
        })
        .detach();

        let bounds = Bounds::centered(None, size(px(win_w), px(win_h)), cx);
        let options = WindowOptions {
            window_bounds: Some(WindowBounds::Windowed(bounds)),
            titlebar: Some(TitlebarOptions {
                title: Some(window_title.into()),
                ..Default::default()
            }),
            app_id: Some("plotato-viewer".to_string()),
            ..Default::default()
        };

        let open_task = cx.open_window(options, move |window, cx| {
            cx.new(move |cx| {
                FigureView::new(
                    state,
                    retained,
                    initial_image,
                    watch_rx,
                    watch_guard,
                    ipc_rx,
                    ipc_sink,
                    window,
                    cx,
                )
            })
        });
        cx.spawn(async move |cx| {
            if let Err(err) = open_task.await {
                eprintln!("[plotato-window] open_window failed: {err:?}");
                cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true);
    });

    if let Some(stop) = watcher_stop {
        stop.store(true, Ordering::Relaxed);
    }
    if let Some(handle) = watcher_handle {
        let _ = handle.join();
    }
    if let Some(path) = cleanup_path {
        let _ = std::fs::remove_file(path);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_watcher_detects_updates_ignores_invalid_json_and_deduplicates() {
        let tmp = std::env::temp_dir().join(format!(
            "plotato_watch_test_{}_{}.json",
            std::process::id(),
            Instant::now().elapsed().as_nanos()
        ));

        let mut fig1 = FigureSpec::subplots(1, 1);
        fig1.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Initial"))
            .unwrap();
        let json1 = serde_json::to_string(&fig1).unwrap();
        std::fs::write(&tmp, &json1).unwrap();

        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = async_channel::bounded::<FigureSpec>(4);
        let handle = spawn_spec_watcher(tmp.clone(), fig1.clone(), Arc::clone(&stop), tx);

        std::thread::sleep(Duration::from_millis(80));
        assert!(rx.try_recv().is_err());

        std::fs::write(&tmp, "{not valid json").unwrap();
        std::thread::sleep(Duration::from_millis(80));
        assert!(rx.try_recv().is_err());

        let mut fig2 = fig1.clone();
        fig2.add_line(0, vec![0.0, 2.0], vec![2.0, 4.0], Some("Added"))
            .unwrap();
        let json2 = serde_json::to_string(&fig2).unwrap();
        std::fs::write(&tmp, &json2).unwrap();

        let deadline = Instant::now() + Duration::from_secs(2);
        let received = loop {
            if let Ok(spec) = rx.try_recv() {
                break Some(spec);
            }
            if Instant::now() >= deadline {
                break None;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let received = received.expect("watcher should deliver updated FigureSpec");
        assert_eq!(received.axes[0].series.len(), 2);

        std::thread::sleep(Duration::from_millis(20));
        std::fs::write(&tmp, &json2).unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(rx.try_recv().is_err());

        stop.store(true, Ordering::Relaxed);
        handle.join().expect("watcher thread should exit cleanly");
        let _ = std::fs::remove_file(&tmp);
    }
}
