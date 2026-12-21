//! Native desktop interactive figure viewer powered by Zed's standalone `gpui 0.3`
//! backed by a non-blocking `RetainedGpuScene` background render pipeline.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    App, Bounds, Context, FocusHandle, KeyDownEvent, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, ObjectFit, Pixels, Point, Render, RenderImage, ScrollDelta, ScrollEvent,
    TitlebarOptions, Window, WindowBounds, WindowOptions, div, img, prelude::*, px, rgb, size,
};
use image::{Frame, RgbaImage as ImageRgbaBuffer};
use plotato_core::{AxesProjection, Camera3D, FigureSpec, RenderOptions};
use plotato_layout::{LayoutResult, solve_layout};
use plotato_render_wgpu::{RetainedGpuScene, RgbaImage};
use plotato_style::Color;
use smallvec::SmallVec;

use crate::WindowError;
use crate::state::{ExportFormat, ViewerState};

const TOP_HUD_HEIGHT_PX: f32 = 32.0;
const BOTTOM_HUD_HEIGHT_PX: f32 = 28.0;
const VIEWPORT_PAD_PX: f32 = 8.0;
const INTERACTIVE_DPI: f64 = 110.0;
const IDLE_CURSOR_HINT: &str = "Drag to pan · Scroll to zoom · [ / ] history · R to reset";

#[derive(Clone, Copy)]
struct HudPalette {
    canvas_bg: u32,
    bar_bg: u32,
    bar_border: u32,
    text_primary: u32,
    text_muted: u32,
    btn_bg: u32,
    btn_hover: u32,
    btn_active: u32,
    btn_border: u32,
    btn_disabled_text: u32,
    btn_toggled_bg: u32,
    btn_toggled_hover: u32,
    btn_toggled_border: u32,
    btn_toggled_text: u32,
    snap_badge_bg: u32,
    snap_badge_border: u32,
    snap_badge_text: u32,
    badge_quality_bg: u32,
    badge_quality_text: u32,
    badge_fast_bg: u32,
    badge_fast_text: u32,
    toast_ok: u32,
    toast_err: u32,
    divider: u32,
}

fn color_to_rgb_hex(c: Color) -> u32 {
    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u32;
    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u32;
    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u32;
    (r << 16) | (g << 8) | b
}

fn hud_palette_for_spec(spec: &FigureSpec) -> HudPalette {
    let bg = spec.effective_theme().figure_facecolor;
    let canvas_bg = color_to_rgb_hex(bg);
    let lum = 0.2126 * bg.r + 0.7152 * bg.g + 0.0722 * bg.b;
    if lum < 0.45 {
        HudPalette {
            canvas_bg,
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
            canvas_bg,
            bar_bg: 0xF8FAFC,
            bar_border: 0xE2E8F0,
            text_primary: 0x1E293B,
            text_muted: 0x64748B,
            btn_bg: 0xFFFFFF,
            btn_hover: 0xF1F5F9,
            btn_active: 0xE2E8F0,
            btn_border: 0xCBD5E1,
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
            divider: 0xCBD5E1,
        }
    }
}

/// Wrap a Plotato BGRA8 framebuffer directly into a `gpui::RenderImage` with zero allocation
/// and zero channel swizzling.
pub(crate) fn bgra_to_render_image(src: RgbaImage) -> Result<Arc<RenderImage>, WindowError> {
    let expected = (src.width as usize)
        .checked_mul(src.height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| WindowError::Window("image dimensions overflow".to_string()))?;
    if src.pixels.len() != expected || src.width == 0 || src.height == 0 {
        return Err(WindowError::Window(format!(
            "invalid framebuffer {}x{} ({} bytes)",
            src.width,
            src.height,
            src.pixels.len()
        )));
    }
    let buffer = ImageRgbaBuffer::from_raw(src.width, src.height, src.pixels).ok_or_else(|| {
        WindowError::Window("failed to construct BGRA image buffer for gpui".to_string())
    })?;
    let frame = Frame::new(buffer);
    Ok(Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1))))
}

#[derive(Clone)]
struct AxesViewState {
    axes_id: usize,
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
    grid_x: Option<bool>,
    grid_y: Option<bool>,
    camera: Option<Camera3D>,
}

fn snapshot_axes_views(spec: &FigureSpec) -> Vec<AxesViewState> {
    spec.axes
        .iter()
        .map(|ax| {
            let camera = match &ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    Some(cam.clone())
                }
                _ => None,
            };
            AxesViewState {
                axes_id: ax.id,
                xlim: ax.config.xlim,
                ylim: ax.config.ylim,
                grid_x: ax.config.grid_x,
                grid_y: ax.config.grid_y,
                camera,
            }
        })
        .collect()
}

fn apply_axes_views(spec: &mut FigureSpec, updates: &[AxesViewState]) {
    for u in updates {
        let Some(ax) = spec.axes_mut(u.axes_id) else {
            continue;
        };
        ax.config.xlim = u.xlim;
        ax.config.ylim = u.ylim;
        ax.config.grid_x = u.grid_x;
        ax.config.grid_y = u.grid_y;
        if let Some(ref new_cam) = u.camera {
            match &mut ax.projection {
                AxesProjection::ThreeD(cam) | AxesProjection::Globe3D { camera: cam, .. } => {
                    *cam = new_cam.clone();
                }
                _ => {}
            }
        }
    }
}

enum RenderJob {
    Interactive {
        frame_gen: u64,
        updates: Vec<AxesViewState>,
    },
    SettleHq {
        frame_gen: u64,
        updates: Vec<AxesViewState>,
        dpi: f64,
        fast_mode: bool,
    },
    Reset {
        frame_gen: u64,
        dpi: f64,
        fast_mode: bool,
    },
    Shutdown,
}

struct CompletedFrame {
    frame_gen: u64,
    image: Result<Arc<RenderImage>, String>,
    render_ms: f64,
    layout: Option<LayoutResult>,
    is_hq: bool,
}

struct RenderMailbox {
    pending: Option<RenderJob>,
}

struct RenderWorker {
    mailbox: Arc<(Mutex<RenderMailbox>, Condvar)>,
}

impl RenderWorker {
    fn spawn(
        original_spec: FigureSpec,
        retained: RetainedGpuScene,
        tx: async_channel::Sender<CompletedFrame>,
    ) -> Self {
        let mailbox = Arc::new((Mutex::new(RenderMailbox { pending: None }), Condvar::new()));
        let worker_box = Arc::clone(&mailbox);

        std::thread::Builder::new()
            .name("plotato-gpu-worker".to_string())
            .spawn(move || {
                let mut worker_spec = original_spec.clone();
                let mut retained = retained;
                let (lock, cvar) = &*worker_box;

                loop {
                    let job = {
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                        while guard.pending.is_none() {
                            guard = match cvar.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                        guard.pending.take().unwrap()
                    };

                    match job {
                        RenderJob::Shutdown => return,
                        RenderJob::Interactive { frame_gen, updates } => {
                            let t0 = Instant::now();
                            apply_axes_views(&mut worker_spec, &updates);
                            let image = retained
                                .render_interactive(&worker_spec, INTERACTIVE_DPI, false, true)
                                .map_err(|e| e.to_string())
                                .and_then(|bgra| {
                                    bgra_to_render_image(bgra).map_err(|e| e.to_string())
                                });
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen,
                                    image,
                                    render_ms,
                                    layout: None,
                                    is_hq: false,
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        RenderJob::SettleHq {
                            frame_gen,
                            updates,
                            dpi,
                            fast_mode,
                        } => {
                            // If a newer drag/scroll already arrived, skip HQ settle immediately.
                            if lock.lock().map(|g| g.pending.is_some()).unwrap_or(false) {
                                continue;
                            }
                            let t0 = Instant::now();
                            apply_axes_views(&mut worker_spec, &updates);
                            let opts = if fast_mode {
                                RenderOptions::fast(dpi)
                            } else {
                                RenderOptions::quality(dpi)
                            };
                            let outcome = solve_layout(&worker_spec)
                                .map_err(|e| e.to_string())
                                .and_then(|layout| {
                                    let next_retained =
                                        RetainedGpuScene::build(&worker_spec, &layout, &opts)
                                            .map_err(|e| e.to_string())?;
                                    let bgra = next_retained
                                        .render_interactive(&worker_spec, dpi, !fast_mode, true)
                                        .map_err(|e| e.to_string())?;
                                    let img =
                                        bgra_to_render_image(bgra).map_err(|e| e.to_string())?;
                                    retained = next_retained;
                                    Ok((img, layout))
                                });
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let (image, layout) = match outcome {
                                Ok((img, lay)) => (Ok(img), Some(lay)),
                                Err(e) => (Err(e), None),
                            };
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen,
                                    image,
                                    render_ms,
                                    layout,
                                    is_hq: true,
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        RenderJob::Reset {
                            frame_gen,
                            dpi,
                            fast_mode,
                        } => {
                            let t0 = Instant::now();
                            worker_spec = original_spec.clone();
                            let opts = if fast_mode {
                                RenderOptions::fast(dpi)
                            } else {
                                RenderOptions::quality(dpi)
                            };
                            let outcome = solve_layout(&worker_spec)
                                .map_err(|e| e.to_string())
                                .and_then(|layout| {
                                    let next_retained =
                                        RetainedGpuScene::build(&worker_spec, &layout, &opts)
                                            .map_err(|e| e.to_string())?;
                                    let bgra = next_retained
                                        .render_interactive(&worker_spec, dpi, !fast_mode, true)
                                        .map_err(|e| e.to_string())?;
                                    let img =
                                        bgra_to_render_image(bgra).map_err(|e| e.to_string())?;
                                    retained = next_retained;
                                    Ok((img, layout))
                                });
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let (image, layout) = match outcome {
                                Ok((img, lay)) => (Ok(img), Some(lay)),
                                Err(e) => (Err(e), None),
                            };
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen,
                                    image,
                                    render_ms,
                                    layout,
                                    is_hq: true,
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                }
            })
            .expect("failed to spawn plotato GPU render worker thread");

        Self { mailbox }
    }

    fn submit(&self, job: RenderJob) {
        let (lock, cvar) = &*self.mailbox;
        if let Ok(mut guard) = lock.lock() {
            guard.pending = Some(job);
            cvar.notify_one();
        }
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        self.submit(RenderJob::Shutdown);
    }
}

/// Interactive `gpui` view hosting a live `wgpu`-rendered Plotato figure.
pub struct FigureView {
    state: ViewerState,
    worker: RenderWorker,
    focus_handle: FocusHandle,
    render_image: Option<Arc<RenderImage>>,
    drag_target: Option<(usize, plotato_layout::Rect)>,
    drag_snapshot_pushed: bool,
    last_mouse_pt: Option<(f64, f64)>,
    dirty_hq: bool,
    view_gen: u64,
    last_hover_notify: Instant,
    scroll_settle_gen: u64,
    scroll_gesture_active: bool,
}

impl FigureView {
    fn new(
        state: ViewerState,
        retained: RetainedGpuScene,
        initial_image: Arc<RenderImage>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let focus_handle = cx.focus_handle();
        focus_handle.focus(window, cx);

        let (tx, rx) = async_channel::bounded::<CompletedFrame>(4);
        let worker = RenderWorker::spawn(state.original_spec.clone(), retained, tx);

        // Background async receiver pumping ready BGRA frames onto the GPUI view with zero stalls.
        cx.spawn_in(window, async move |weak, cx| {
            while let Ok(mut latest) = rx.recv().await {
                // Drain any superseded frames so we always display the freshest render.
                while let Ok(newer) = rx.try_recv() {
                    latest = newer;
                }
                let alive = weak
                    .update_in(cx, |this, window, cx| {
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

        let past = Instant::now() - Duration::from_millis(100);
        Self {
            state,
            worker,
            focus_handle,
            render_image: Some(initial_image),
            drag_target: None,
            drag_snapshot_pushed: false,
            last_mouse_pt: None,
            dirty_hq: false,
            view_gen: 0,
            last_hover_notify: past,
            scroll_settle_gen: 0,
            scroll_gesture_active: false,
        }
    }

    /// Map window coordinates to figure canvas points (`pt`), accounting for `ObjectFit::Contain`.
    fn window_pos_to_canvas_pt(&self, pos: Point<Pixels>, window: &Window) -> (f64, f64) {
        let vp = window.viewport_size();
        let vp_w: f32 = vp.width.into();
        let vp_h: f32 = vp.height.into();
        let avail_w = (vp_w - 2.0 * VIEWPORT_PAD_PX).max(1.0) as f64;
        let avail_h = (vp_h - TOP_HUD_HEIGHT_PX - BOTTOM_HUD_HEIGHT_PX - 2.0 * VIEWPORT_PAD_PX)
            .max(1.0) as f64;
        let fig_w = self.state.layout.figure_width_pt.max(1.0);
        let fig_h = self.state.layout.figure_height_pt.max(1.0);
        let scale = (avail_w / fig_w).min(avail_h / fig_h);
        let img_w = fig_w * scale;
        let img_h = fig_h * scale;
        let origin_x = VIEWPORT_PAD_PX as f64 + 0.5 * (avail_w - img_w);
        let origin_y = (TOP_HUD_HEIGHT_PX + VIEWPORT_PAD_PX) as f64 + 0.5 * (avail_h - img_h);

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

    fn export_format(&mut self, format: ExportFormat, cx: &mut Context<Self>) {
        let dir = self.state.export_dir.clone().unwrap_or_else(|| {
            std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."))
        });
        let _ = self.state.export_current_view(format, &dir);
        cx.notify();
    }

    fn export_png(&mut self, cx: &mut Context<Self>) {
        self.export_format(ExportFormat::Png, cx);
    }

    fn export_svg(&mut self, cx: &mut Context<Self>) {
        self.export_format(ExportFormat::Svg, cx);
    }

    fn export_pdf(&mut self, cx: &mut Context<Self>) {
        self.export_format(ExportFormat::Pdf, cx);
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
                "s" if !mods.shift => self.export_svg(cx),
                _ => {}
            }
            return;
        }

        if mods.control || mods.alt || mods.platform || mods.function {
            return;
        }

        match key.as_str() {
            "backspace" | "[" => self.request_undo(cx),
            "]" => self.request_redo(cx),
            "r" | "home" => self.request_reset(cx),
            "q" => self.toggle_quality(cx),
            "g" => self.toggle_grid(cx),
            "s" => self.export_svg(cx),
            "d" | "e" => self.export_pdf(cx),
            "p" => self.export_png(cx),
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
}

impl Render for FigureView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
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
                        "◀",
                        false,
                        !can_undo,
                        palette,
                        |this, _, _, cx| this.request_undo(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-redo",
                        "▶",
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
                        |this, _, _, cx| this.export_svg(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-pdf",
                        "PDF (E)",
                        false,
                        false,
                        palette,
                        |this, _, _, cx| this.export_pdf(cx),
                        cx,
                    ))
                    .child(self.hud_button(
                        "btn-png",
                        "PNG (P)",
                        false,
                        false,
                        palette,
                        |this, _, _, cx| this.export_png(cx),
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
            .w_full()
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
                    this.scroll_gesture_active = false;
                    let pt = this.window_pos_to_canvas_pt(event.position, window);
                    if event.click_count >= 2 {
                        this.drag_target = None;
                        this.drag_snapshot_pushed = false;
                        this.last_mouse_pt = None;
                        this.request_reset(cx);
                    } else {
                        this.drag_target = this.state.hit_test_axes(pt.0, pt.1).and_then(|id| {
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
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _event: &MouseUpEvent, _window, cx| {
                    this.drag_target = None;
                    this.drag_snapshot_pushed = false;
                    this.last_mouse_pt = None;
                    if this.dirty_hq {
                        this.request_hq_settle();
                        cx.notify();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                let pt = this.window_pos_to_canvas_pt(event.position, window);
                if event.dragging() {
                    if let (Some((axes_id, pb)), Some(prev)) =
                        (this.drag_target, this.last_mouse_pt)
                    {
                        let dx = pt.0 - prev.0;
                        let dy = pt.1 - prev.1;
                        let pre_drag_snap = if !this.drag_snapshot_pushed {
                            Some(this.state.capture_view_snapshot())
                        } else {
                            None
                        };
                        if this.state.drag_locked(axes_id, pb, dx, dy) {
                            if pre_drag_snap.is_some() {
                                // Push pre-drag view once per continuous drag gesture.
                                let after = this.state.capture_view_snapshot();
                                if let Some(before) = pre_drag_snap
                                    && before != after
                                {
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
                if this.last_hover_notify.elapsed() >= Duration::from_millis(33) {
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
                if this.state.zoom_at_fast(pt.0, pt.1, factor) {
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
                                }
                                cx.notify();
                            }
                        });
                    })
                    .detach();
                }
            }));

        if let Some(rendered) = &self.render_image {
            viewport = viewport.child(
                img(rendered.clone())
                    .size_full()
                    .object_fit(ObjectFit::Contain),
            );
        }

        let (cursor_text, cursor_color) = match self.state.cursor_readout() {
            Some(readout) => (readout.to_string(), palette.text_primary),
            None => (IDLE_CURSOR_HINT.to_string(), palette.text_muted),
        };

        let status_toast = self.state.status_message().unwrap_or("");
        let toast_color = if status_toast.starts_with("Export error")
            || status_toast.starts_with("Render error")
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
                    .child(format!("● {}", hovered.format_readout())),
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

        div()
            .id("plotato-viewer-root")
            .track_focus(&self.focus_handle)
            .on_key_down(cx.listener(Self::handle_key_down))
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(palette.canvas_bg))
            .child(top_hud)
            .child(viewport)
            .child(bottom_hud)
    }
}

/// Launch the interactive native desktop figure viewer window for `spec`.
pub fn show_figure(spec: FigureSpec, title: Option<&str>) -> Result<(), WindowError> {
    let t0 = Instant::now();
    let mut state = ViewerState::new(spec)?;
    let opts = state.render_options();
    let retained = RetainedGpuScene::build(&state.current_spec, &state.layout, &opts)?;
    let initial_bgra =
        retained.render_interactive(&state.current_spec, opts.dpi, opts.msaa, true)?;
    state.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let initial_image = bgra_to_render_image(initial_bgra)?;

    let raw_w = (state.layout.figure_width_pt * (4.0 / 3.0)) as f32;
    let raw_h = (state.layout.figure_height_pt * (4.0 / 3.0)) as f32;
    let scale = (1360.0 / raw_w.max(1.0))
        .min(840.0 / raw_h.max(1.0))
        .min(1.0);
    let display_w = (raw_w * scale).max(320.0);
    let display_h = (raw_h * scale).max(240.0);

    let win_w = (display_w + 2.0 * VIEWPORT_PAD_PX).max(660.0);
    let win_h = display_h + TOP_HUD_HEIGHT_PX + BOTTOM_HUD_HEIGHT_PX + 2.0 * VIEWPORT_PAD_PX;
    let window_title = title.unwrap_or("Plotato Viewer").to_string();

    gpui_platform::application().run(move |cx: &mut App| {
        cx.on_window_closed(|cx, _| {
            if cx.windows().is_empty() {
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
            cx.new(move |cx| FigureView::new(state, retained, initial_image, window, cx))
        });
        cx.spawn(async move |cx| {
            if let Err(err) = open_task.await {
                eprintln!("[plotato-window] open_window failed: {err:?}");
                let _ = cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true);
    });

    Ok(())
}
