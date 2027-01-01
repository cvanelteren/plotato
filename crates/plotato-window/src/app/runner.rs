use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use gpui::{App, Bounds, TitlebarOptions, WindowBounds, WindowOptions, prelude::*, px, size};
use plotato_core::FigureSpec;
use plotato_render_wgpu::RetainedGpuScene;

use super::FigureView;
use super::hud::{
    BOTTOM_HUD_HEIGHT_PX, TOP_HUD_HEIGHT_PX, VIEWPORT_PAD_PX, WatchSessionGuard, spawn_spec_watcher,
};
use crate::WindowError;
use crate::editor_client::{EditorClient, EditorConnectionConfig};
use crate::editor_state::EDITOR_PANEL_WIDTH_PX;
use crate::ipc::{
    CallbackEventSink, HostCommand, InteractiveEvent, InteractiveEventSink, spawn_stdio_ipc_reader,
    stdio_event_sink,
};
use crate::state::ViewerState;
use crate::widgets::dock_insets;
use crate::worker::{CompletedFrame, RenderWorker, bgra_to_render_image};

/// Launch the interactive native desktop figure viewer window for `spec`.
pub(crate) fn show_figure(spec: FigureSpec, title: Option<&str>) -> Result<(), WindowError> {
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
    show_figure_with_editor(spec, title, watch_path, cleanup_on_exit, stdio_ipc, None)
}

/// Launch the interactive native desktop viewer with optional live edit server connection.
pub fn show_figure_with_editor(
    spec: FigureSpec,
    title: Option<&str>,
    watch_path: Option<PathBuf>,
    cleanup_on_exit: bool,
    stdio_ipc: bool,
    editor_config: Option<EditorConnectionConfig>,
) -> Result<(), WindowError> {
    let (ipc_rx, ipc_sink, ipc_stop, ipc_handle) = if stdio_ipc {
        let stop = Arc::new(AtomicBool::new(false));
        let (tx, rx) = async_channel::unbounded::<HostCommand>();
        let handle = spawn_stdio_ipc_reader(tx, Arc::clone(&stop))?;
        (Some(rx), Some(stdio_event_sink()), Some(stop), Some(handle))
    } else {
        (None, None, None, None)
    };
    let result = run_viewer_window(
        spec,
        title,
        watch_path,
        cleanup_on_exit,
        ipc_rx,
        ipc_sink,
        editor_config,
    );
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
    run_viewer_window(spec, title, None, false, Some(rx), Some(sink), None)
}

fn run_viewer_window(
    spec: FigureSpec,
    title: Option<&str>,
    watch_path: Option<PathBuf>,
    cleanup_on_exit: bool,
    ipc_rx: Option<async_channel::Receiver<HostCommand>>,
    ipc_sink: Option<Arc<dyn InteractiveEventSink>>,
    editor_config: Option<EditorConnectionConfig>,
) -> Result<(), WindowError> {
    let t0 = Instant::now();
    let mut state = ViewerState::new(spec)?;
    let opts = state.render_options();
    let retained = RetainedGpuScene::build(&state.current_spec, &state.layout, &opts)?;
    let initial_bgra =
        retained.render_interactive(&state.current_spec, opts.dpi, opts.msaa, true)?;
    state.last_render_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let initial_image = bgra_to_render_image(initial_bgra)?;
    let (frame_tx, frame_rx) = async_channel::bounded::<CompletedFrame>(4);
    let worker = RenderWorker::spawn(
        state.original_spec.clone(),
        state.layout.clone(),
        state.fast_mode,
        retained,
        frame_tx,
    )?;

    let (dock_top, dock_right, dock_bottom, dock_left) =
        dock_insets(state.current_spec.interactive.as_ref(), false);
    let raw_w = (state.layout.figure_width_pt * (4.0 / 3.0)) as f32;
    let raw_h = (state.layout.figure_height_pt * (4.0 / 3.0)) as f32;
    let scale = (1360.0 / raw_w.max(1.0))
        .min(840.0 / raw_h.max(1.0))
        .min(1.0);
    let display_w = (raw_w * scale).max(320.0);
    let display_h = (raw_h * scale).max(240.0);

    let editor_extra_w = if editor_config.is_some() {
        EDITOR_PANEL_WIDTH_PX
    } else {
        0.0
    };
    let win_w = (display_w + dock_left + dock_right + editor_extra_w + 2.0 * VIEWPORT_PAD_PX + 2.0)
        .max(if editor_config.is_some() {
            1040.0
        } else {
            760.0
        });
    let win_h = (display_h
        + TOP_HUD_HEIGHT_PX
        + BOTTOM_HUD_HEIGHT_PX
        + dock_top
        + dock_bottom
        + 2.0 * VIEWPORT_PAD_PX
        + 2.0)
        .max(if editor_config.is_some() {
            640.0
        } else {
            320.0
        });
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
        )?;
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
    let on_close_editor = editor_config.clone();

    gpui_platform::application().run(move |cx: &mut App| {
        cx.on_window_closed(move |cx, _| {
            if cx.windows().is_empty() {
                if let Some(ref stop) = on_close_stop {
                    stop.store(true, Ordering::Relaxed);
                }
                if let Some(ref path) = on_close_cleanup {
                    let _ = std::fs::remove_file(path);
                }
                if let Some(ref ed_cfg) = on_close_editor {
                    let cfg = ed_cfg.clone();
                    let _ = std::thread::Builder::new()
                        .name("plotato-editor-shutdown".to_string())
                        .spawn(move || {
                            EditorClient::new(cfg).shutdown();
                        });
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
                    worker,
                    frame_rx,
                    initial_image,
                    watch_rx,
                    watch_guard,
                    ipc_rx,
                    ipc_sink,
                    editor_config,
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
