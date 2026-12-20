//! Native desktop interactive figure viewer powered by Zed's standalone `gpui 0.3`
//! backed by a non-blocking `RetainedGpuScene` background render pipeline.

use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use gpui::{
    App, Bounds, Context, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit,
    Pixels, Point, Render, RenderImage, ScrollDelta, ScrollEvent, TitlebarOptions, Window,
    WindowBounds, WindowOptions, div, img, prelude::*, px, rgb, size,
};
use image::{Frame, RgbaImage as ImageRgbaBuffer};
use megaplot_core::{AxesProjection, Camera3D, FigureSpec, RenderOptions};
use megaplot_layout::{LayoutResult, solve_layout};
use megaplot_render_wgpu::{RetainedGpuScene, RgbaImage};
use smallvec::SmallVec;

use crate::WindowError;
use crate::state::ViewerState;

const TOOLBAR_HEIGHT_PX: f32 = 36.0;
const STATUSBAR_HEIGHT_PX: f32 = 26.0;
const VIEWPORT_PAD_PX: f32 = 8.0;
const INTERACTIVE_DPI: f64 = 110.0;

/// Wrap a MegaPlot BGRA8 framebuffer directly into a `gpui::RenderImage` with zero allocation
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

/// Convert a MegaPlot RGBA8 framebuffer into a `gpui::RenderImage` (BGRA8 format) in-place.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn rgba_to_render_image(mut src: RgbaImage) -> Result<Arc<RenderImage>, WindowError> {
    for px_bytes in src.pixels.chunks_exact_mut(4) {
        px_bytes.swap(0, 2);
    }
    bgra_to_render_image(src)
}

#[derive(Clone)]
struct AxesViewState {
    axes_id: usize,
    xlim: Option<(f64, f64)>,
    ylim: Option<(f64, f64)>,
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
            .name("megaplot-gpu-worker".to_string())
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
                                    let img = bgra_to_render_image(bgra)
                                        .map_err(|e| e.to_string())?;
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
                                    let img = bgra_to_render_image(bgra)
                                        .map_err(|e| e.to_string())?;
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
            .expect("failed to spawn megaplot GPU render worker thread");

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

/// Interactive `gpui` view hosting a live `wgpu`-rendered MegaPlot figure.
pub struct FigureView {
    state: ViewerState,
    worker: RenderWorker,
    render_image: Option<Arc<RenderImage>>,
    drag_target: Option<(usize, megaplot_layout::Rect)>,
    last_mouse_pt: Option<(f64, f64)>,
    dirty_hq: bool,
    view_gen: u64,
    last_hover_notify: Instant,
    scroll_settle_gen: u64,
}

impl FigureView {
    fn new(
        state: ViewerState,
        retained: RetainedGpuScene,
        initial_image: Arc<RenderImage>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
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
                                this.state.status_message = format!("Render error: {err}");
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
            render_image: Some(initial_image),
            drag_target: None,
            last_mouse_pt: None,
            dirty_hq: false,
            view_gen: 0,
            last_hover_notify: past,
            scroll_settle_gen: 0,
        }
    }

    /// Map window coordinates to figure canvas points (`pt`), accounting for `ObjectFit::Contain`.
    fn window_pos_to_canvas_pt(&self, pos: Point<Pixels>, window: &Window) -> (f64, f64) {
        let vp = window.viewport_size();
        let vp_w: f32 = vp.width.into();
        let vp_h: f32 = vp.height.into();
        let avail_w = (vp_w - 2.0 * VIEWPORT_PAD_PX).max(1.0) as f64;
        let avail_h =
            (vp_h - TOOLBAR_HEIGHT_PX - STATUSBAR_HEIGHT_PX - 2.0 * VIEWPORT_PAD_PX).max(1.0)
                as f64;
        let fig_w = self.state.layout.figure_width_pt.max(1.0);
        let fig_h = self.state.layout.figure_height_pt.max(1.0);
        let scale = (avail_w / fig_w).min(avail_h / fig_h);
        let img_w = fig_w * scale;
        let img_h = fig_h * scale;
        let origin_x = VIEWPORT_PAD_PX as f64 + 0.5 * (avail_w - img_w);
        let origin_y = (TOOLBAR_HEIGHT_PX + VIEWPORT_PAD_PX) as f64 + 0.5 * (avail_h - img_h);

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

    fn request_reset(&mut self, cx: &mut Context<Self>) {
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

    fn export_default(&mut self, ext: &str, cx: &mut Context<Self>) {
        let filename = format!("./megaplot_export.{ext}");
        match self.state.export_to_path(Path::new(&filename)) {
            Ok(msg) => self.state.status_message = msg,
            Err(err) => self.state.status_message = format!("Export error: {err}"),
        }
        cx.notify();
    }

    fn toolbar_button(
        &self,
        id: &'static str,
        label: impl Into<String>,
        on_click: impl Fn(&mut Self, &gpui::ClickEvent, &mut Window, &mut Context<Self>) + 'static,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        div()
            .id(id)
            .px_2()
            .py_1()
            .bg(rgb(0xFFFFFF))
            .hover(|style| style.bg(rgb(0xF1F5F9)))
            .active(|style| style.bg(rgb(0xE2E8F0)))
            .border_1()
            .border_color(rgb(0xCBD5E1))
            .rounded_sm()
            .text_xs()
            .text_color(rgb(0x1E293B))
            .cursor_pointer()
            .child(label.into())
            .on_click(cx.listener(on_click))
    }
}

impl Render for FigureView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let mode_btn_label = if self.state.fast_mode {
            "Fast (1x SDF)"
        } else {
            "Quality (4x MSAA)"
        };

        let toolbar = div()
            .h(px(TOOLBAR_HEIGHT_PX))
            .w_full()
            .px_2()
            .flex()
            .flex_row()
            .items_center()
            .gap_2()
            .bg(rgb(0xF8FAFC))
            .border_b_1()
            .border_color(rgb(0xE2E8F0))
            .child(self.toolbar_button(
                "btn-reset",
                "Reset",
                |this, _, _, cx| {
                    this.request_reset(cx);
                },
                cx,
            ))
            .child(self.toolbar_button(
                "btn-quality",
                mode_btn_label,
                |this, _, _, cx| {
                    this.state.toggle_quality();
                    this.request_hq_settle();
                    cx.notify();
                },
                cx,
            ))
            .child(div().w(px(1.0)).h(px(18.0)).bg(rgb(0xCBD5E1)))
            .child(self.toolbar_button(
                "btn-svg",
                "Save SVG",
                |this, _, _, cx| this.export_default("svg", cx),
                cx,
            ))
            .child(self.toolbar_button(
                "btn-pdf",
                "Save PDF",
                |this, _, _, cx| this.export_default("pdf", cx),
                cx,
            ))
            .child(self.toolbar_button(
                "btn-typst",
                "Save Typst",
                |this, _, _, cx| this.export_default("typ", cx),
                cx,
            ))
            .child(self.toolbar_button(
                "btn-png",
                "Save PNG",
                |this, _, _, cx| this.export_default("png", cx),
                cx,
            ))
            .child(self.toolbar_button(
                "btn-html",
                "Save HTML",
                |this, _, _, cx| this.export_default("html", cx),
                cx,
            ));

        let mut viewport = div()
            .id("plot-viewport")
            .flex_1()
            .w_full()
            .flex()
            .items_center()
            .justify_center()
            .p(px(VIEWPORT_PAD_PX))
            .bg(rgb(0xFFFFFF))
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, window, cx| {
                    let pt = this.window_pos_to_canvas_pt(event.position, window);
                    if event.click_count >= 2 {
                        this.drag_target = None;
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
                        this.last_mouse_pt = Some(pt);
                        this.state.update_cursor(pt.0, pt.1);
                        cx.notify();
                    }
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _event: &MouseUpEvent, _window, _cx| {
                    this.drag_target = None;
                    this.last_mouse_pt = None;
                    if this.dirty_hq {
                        this.request_hq_settle();
                    }
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                let pt = this.window_pos_to_canvas_pt(event.position, window);
                if event.dragging() {
                    if let (Some((axes_id, pb)), Some(prev)) = (this.drag_target, this.last_mouse_pt)
                    {
                        let dx = pt.0 - prev.0;
                        let dy = pt.1 - prev.1;
                        if this.state.drag_locked(axes_id, pb, dx, dy) {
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
                if this.state.zoom_at_fast(pt.0, pt.1, factor) {
                    this.request_interactive();
                    this.scroll_settle_gen = this.scroll_settle_gen.wrapping_add(1);
                    let my_gen = this.scroll_settle_gen;
                    cx.spawn_in(window, async move |weak, cx| {
                        cx.background_executor()
                            .timer(Duration::from_millis(120))
                            .await;
                        let _ = weak.update_in(cx, |this, _window, _cx| {
                            if this.scroll_settle_gen == my_gen && this.dirty_hq {
                                this.request_hq_settle();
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

        let cursor_text = self
            .state
            .cursor_readout
            .clone()
            .unwrap_or_else(|| "Drag: pan/orbit | Scroll: zoom | Double-click: reset".to_string());

        let right_status = format!(
            "{} | {:.2} ms | {}",
            self.state.backend_label(),
            self.state.last_render_ms,
            self.state.status_message
        );

        let statusbar = div()
            .h(px(STATUSBAR_HEIGHT_PX))
            .w_full()
            .px_3()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .bg(rgb(0xF8FAFC))
            .border_t_1()
            .border_color(rgb(0xE2E8F0))
            .text_xs()
            .text_color(rgb(0x334155))
            .child(cursor_text)
            .child(right_status);

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(rgb(0xFFFFFF))
            .child(toolbar)
            .child(viewport)
            .child(statusbar)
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
    let win_h = display_h + TOOLBAR_HEIGHT_PX + STATUSBAR_HEIGHT_PX + 2.0 * VIEWPORT_PAD_PX;
    let window_title = title.unwrap_or("MegaPlot Viewer").to_string();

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
            app_id: Some("megaplot-viewer".to_string()),
            ..Default::default()
        };

        let open_task = cx.open_window(options, move |window, cx| {
            cx.new(move |cx| FigureView::new(state, retained, initial_image, window, cx))
        });
        cx.spawn(async move |cx| {
            if let Err(err) = open_task.await {
                eprintln!("[megaplot-window] open_window failed: {err:?}");
                let _ = cx.update(|cx| cx.quit());
            }
        })
        .detach();
        cx.activate(true);
    });

    Ok(())
}
