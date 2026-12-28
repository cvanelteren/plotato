//! Non-blocking background `wgpu` render worker, mailbox coalescing, and safe `SettleHq`.

use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use gpui::RenderImage;
use image::{Frame, RgbaImage as ImageRgbaBuffer};
use plotato_core::{AxesProjection, Camera3D, FigureSpec, RenderOptions, UpdateTier};
use plotato_layout::{LayoutResult, solve_layout};
use plotato_render_wgpu::{RetainedGpuScene, RgbaImage};
use smallvec::SmallVec;

use crate::WindowError;
use crate::camera::collect_3d_octants;

/// Interactive preview DPI used during active pointer pan/zoom/orbit and slider scrubs.
pub(crate) const INTERACTIVE_DPI: f64 = 110.0;

/// Enabled now that GPU Wave 3 PR-A (`axes_3d_frame.rs`) renders dynamic per-frame 3D chrome
/// and dynamically re-sorts translucent triangles on camera changes.
///
/// Same-octant 3D `SettleHq` transitions can therefore skip redundant `RetainedGpuScene::build`
/// work while cross-octant transitions and `fast_mode` toggles still trigger a full rebuild.
pub(crate) const ALLOW_SAME_OCTANT_3D_SETTLE_SKIP: bool = true;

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

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct AxesViewState {
    pub(crate) axes_id: usize,
    pub(crate) xlim: Option<(f64, f64)>,
    pub(crate) ylim: Option<(f64, f64)>,
    pub(crate) grid_x: Option<bool>,
    pub(crate) grid_y: Option<bool>,
    pub(crate) camera: Option<Camera3D>,
}

pub(crate) fn snapshot_axes_views(spec: &FigureSpec) -> Vec<AxesViewState> {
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

pub(crate) fn apply_axes_views(spec: &mut FigureSpec, updates: &[AxesViewState]) {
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

pub(crate) enum RenderJob {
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
    ApplyReactive {
        frame_gen: u64,
        spec: Box<FigureSpec>,
        tier: UpdateTier,
        dpi: f64,
        fast_mode: bool,
    },
    Reset {
        frame_gen: u64,
        dpi: f64,
        fast_mode: bool,
    },
    ReplaceSpec {
        spec: Box<FigureSpec>,
        generation: u64,
        dpi: f64,
        fast_mode: bool,
    },
    Shutdown,
}

pub(crate) struct CompletedFrame {
    pub(crate) frame_gen: u64,
    pub(crate) image: Result<Arc<RenderImage>, String>,
    pub(crate) render_ms: f64,
    pub(crate) layout: Option<LayoutResult>,
    pub(crate) replaced_spec: Option<(FigureSpec, LayoutResult)>,
    pub(crate) is_hq: bool,
}

pub(crate) struct RenderMailbox {
    pub(crate) pending: Option<RenderJob>,
}

/// Coalesce an incoming [`RenderJob`] into the single-slot mailbox.
///
/// Returns `true` if `pending` was updated and the worker should be notified.
pub(crate) fn coalesce_render_job(
    pending: &mut Option<RenderJob>,
    mut incoming: RenderJob,
) -> bool {
    match (&*pending, &incoming) {
        (Some(RenderJob::Shutdown), _) => return false,
        (
            Some(RenderJob::ReplaceSpec { .. }),
            RenderJob::Interactive { .. } | RenderJob::SettleHq { .. },
        ) => return false,
        (
            Some(RenderJob::ApplyReactive {
                tier: existing_tier,
                ..
            }),
            RenderJob::ApplyReactive { .. },
        ) => {
            // Preserve the highest required UpdateTier when coalescing rapid reactive scrubs.
            let prev_tier = *existing_tier;
            if let RenderJob::ApplyReactive { ref mut tier, .. } = incoming {
                *tier = prev_tier.combine(*tier);
            }
        }
        _ => {}
    }
    *pending = Some(incoming);
    true
}

/// Detect whether the transition from `before` to `after` only changed 3D/Globe3D camera
/// parameters without crossing any back-pane eye octant boundary or mutating 2D limits/grids.
#[cfg(test)]
pub(crate) fn is_same_octant_3d_only_change(
    before: &FigureSpec,
    after: &FigureSpec,
    retained_octants: &HashMap<usize, (bool, bool, bool)>,
) -> bool {
    if before.axes.len() != after.axes.len() {
        return false;
    }
    let mut saw_3d_axes = false;
    for (a, b) in before.axes.iter().zip(after.axes.iter()) {
        if a.id != b.id {
            return false;
        }
        if a.config.xlim != b.config.xlim
            || a.config.ylim != b.config.ylim
            || a.config.grid_x != b.config.grid_x
            || a.config.grid_y != b.config.grid_y
        {
            return false;
        }
        match (&a.projection, &b.projection) {
            (AxesProjection::ThreeD(_), AxesProjection::ThreeD(cam_b))
            | (AxesProjection::Globe3D { .. }, AxesProjection::Globe3D { camera: cam_b, .. }) => {
                saw_3d_axes = true;
                let Some(&prev_octant) = retained_octants.get(&a.id) else {
                    return false;
                };
                let next_octant = crate::camera::camera_eye_octant(cam_b);
                if prev_octant != next_octant {
                    return false;
                }
            }
            _ => {}
        }
    }
    saw_3d_axes
}

/// Zero-clone check of whether applying `updates` to `before` only changes 3D/Globe3D camera
/// parameters within the same eye octant without mutating 2D limits or grid visibility.
fn is_same_octant_3d_only_updates(
    before: &FigureSpec,
    updates: &[AxesViewState],
    retained_octants: &HashMap<usize, (bool, bool, bool)>,
) -> bool {
    let mut saw_3d_axes = false;
    for u in updates {
        let Some(a) = before.axes_ref(u.axes_id) else {
            return false;
        };
        if a.config.xlim != u.xlim
            || a.config.ylim != u.ylim
            || a.config.grid_x != u.grid_x
            || a.config.grid_y != u.grid_y
        {
            return false;
        }
        match (&a.projection, &u.camera) {
            (AxesProjection::ThreeD(_), Some(cam_b))
            | (AxesProjection::Globe3D { .. }, Some(cam_b)) => {
                saw_3d_axes = true;
                let Some(&prev_octant) = retained_octants.get(&a.id) else {
                    return false;
                };
                if prev_octant != crate::camera::camera_eye_octant(cam_b) {
                    return false;
                }
            }
            (AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }, None) => return false,
            _ => {}
        }
    }
    saw_3d_axes
}

fn axes_views_equal_to_spec(spec: &FigureSpec, updates: &[AxesViewState]) -> bool {
    for u in updates {
        let Some(ax) = spec.axes_ref(u.axes_id) else {
            return false;
        };
        if ax.config.xlim != u.xlim
            || ax.config.ylim != u.ylim
            || ax.config.grid_x != u.grid_x
            || ax.config.grid_y != u.grid_y
        {
            return false;
        }
        match (&ax.projection, &u.camera) {
            (AxesProjection::ThreeD(cam), Some(new_cam))
            | (AxesProjection::Globe3D { camera: cam, .. }, Some(new_cam)) => {
                if cam != new_cam {
                    return false;
                }
            }
            (AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }, None) => return false,
            _ => {}
        }
    }
    true
}

/// Guarded predicate deciding whether 3D `SettleHq` may skip `RetainedGpuScene::build`.
///
/// Returns `true` for same-octant 3D-only camera updates when `fast_mode` has not changed and
/// [`ALLOW_SAME_OCTANT_3D_SETTLE_SKIP`] is enabled; returns `false` on octant flips, 2D limit or
/// grid changes, or `fast_mode` changes.
#[cfg(test)]
pub(crate) fn should_skip_3d_settle_build(
    before: &FigureSpec,
    after: &FigureSpec,
    retained_octants: &HashMap<usize, (bool, bool, bool)>,
    fast_mode_changed: bool,
) -> bool {
    if !ALLOW_SAME_OCTANT_3D_SETTLE_SKIP || fast_mode_changed {
        return false;
    }
    is_same_octant_3d_only_change(before, after, retained_octants)
}

pub(crate) struct RenderWorker {
    mailbox: Arc<(Mutex<RenderMailbox>, Condvar)>,
}

impl RenderWorker {
    pub(crate) fn spawn(
        mut original_spec: FigureSpec,
        initial_layout: LayoutResult,
        initial_fast_mode: bool,
        retained: RetainedGpuScene,
        tx: async_channel::Sender<CompletedFrame>,
    ) -> Self {
        let mailbox = Arc::new((Mutex::new(RenderMailbox { pending: None }), Condvar::new()));
        let worker_box = Arc::clone(&mailbox);

        std::thread::Builder::new()
            .name("plotato-gpu-worker".to_string())
            .spawn(move || {
                let mut worker_spec = original_spec.clone();
                let mut cached_layout = initial_layout;
                let mut retained_3d_octants = collect_3d_octants(&worker_spec);
                let mut last_built_fast_mode = initial_fast_mode;
                let mut last_rendered_interactive = false;
                let mut retained = retained;
                let (lock, cvar) = &*worker_box;

                loop {
                    let job = {
                        let mut guard = match lock.lock() {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                        loop {
                            if let Some(job) = guard.pending.take() {
                                break job;
                            }
                            guard = match cvar.wait(guard) {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                        }
                    };

                    match job {
                        RenderJob::Shutdown => return,
                        RenderJob::Interactive { frame_gen, updates } => {
                            if last_rendered_interactive
                                && axes_views_equal_to_spec(&worker_spec, &updates)
                            {
                                continue;
                            }
                            let t0 = Instant::now();
                            apply_axes_views(&mut worker_spec, &updates);
                            let image = retained
                                .render_interactive(&worker_spec, INTERACTIVE_DPI, false, true)
                                .map_err(|e| e.to_string())
                                .and_then(|bgra| {
                                    bgra_to_render_image(bgra).map_err(|e| e.to_string())
                                });
                            last_rendered_interactive = image.is_ok();
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen,
                                    image,
                                    render_ms,
                                    layout: None,
                                    replaced_spec: None,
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
                            if lock.lock().map(|g| g.pending.is_some()).unwrap_or(false) {
                                continue;
                            }
                            let t0 = Instant::now();
                            let fast_mode_changed = fast_mode != last_built_fast_mode;
                            let skip_rebuild = ALLOW_SAME_OCTANT_3D_SETTLE_SKIP
                                && !fast_mode_changed
                                && is_same_octant_3d_only_updates(
                                    &worker_spec,
                                    &updates,
                                    &retained_3d_octants,
                                );
                            apply_axes_views(&mut worker_spec, &updates);
                            last_rendered_interactive = false;

                            let (image, layout) = if skip_rebuild {
                                let img = retained
                                    .render_interactive(&worker_spec, dpi, !fast_mode, true)
                                    .map_err(|e| e.to_string())
                                    .and_then(|bgra| {
                                        bgra_to_render_image(bgra).map_err(|e| e.to_string())
                                    });
                                (img, None)
                            } else {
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
                                        cached_layout = layout.clone();
                                        retained_3d_octants = collect_3d_octants(&worker_spec);
                                        last_built_fast_mode = fast_mode;
                                        Ok((img, layout))
                                    });
                                match outcome {
                                    Ok((img, lay)) => (Ok(img), Some(lay)),
                                    Err(e) => (Err(e), None),
                                }
                            };
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen,
                                    image,
                                    render_ms,
                                    layout,
                                    replaced_spec: None,
                                    is_hq: true,
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        RenderJob::ApplyReactive {
                            frame_gen,
                            spec,
                            tier,
                            dpi,
                            fast_mode,
                        } => {
                            last_rendered_interactive = false;
                            let t0 = Instant::now();
                            worker_spec = *spec;
                            let opts = if fast_mode {
                                RenderOptions::fast(dpi)
                            } else {
                                RenderOptions::quality(dpi)
                            };
                            let (image, layout, is_hq) = match tier {
                                UpdateTier::UniformViewOnly => {
                                    let img = retained
                                        .render_interactive(
                                            &worker_spec,
                                            INTERACTIVE_DPI,
                                            false,
                                            true,
                                        )
                                        .map_err(|e| e.to_string())
                                        .and_then(|bgra| {
                                            bgra_to_render_image(bgra).map_err(|e| e.to_string())
                                        });
                                    (img, None, false)
                                }
                                UpdateTier::VisibilityOnly
                                | UpdateTier::DataOnlyLayoutInvariant => {
                                    let outcome = RetainedGpuScene::build(
                                        &worker_spec,
                                        &cached_layout,
                                        &opts,
                                    )
                                    .map_err(|e| e.to_string())
                                    .and_then(
                                        |next_retained| {
                                            let bgra = next_retained
                                                .render_interactive(
                                                    &worker_spec,
                                                    dpi,
                                                    !fast_mode,
                                                    true,
                                                )
                                                .map_err(|e| e.to_string())?;
                                            let img = bgra_to_render_image(bgra)
                                                .map_err(|e| e.to_string())?;
                                            retained = next_retained;
                                            retained_3d_octants = collect_3d_octants(&worker_spec);
                                            last_built_fast_mode = fast_mode;
                                            Ok(img)
                                        },
                                    );
                                    (outcome, None, true)
                                }
                                UpdateTier::FullLayoutAndRebuild => {
                                    let outcome = solve_layout(&worker_spec)
                                        .map_err(|e| e.to_string())
                                        .and_then(|layout| {
                                            let next_retained = RetainedGpuScene::build(
                                                &worker_spec,
                                                &layout,
                                                &opts,
                                            )
                                            .map_err(|e| e.to_string())?;
                                            let bgra = next_retained
                                                .render_interactive(
                                                    &worker_spec,
                                                    dpi,
                                                    !fast_mode,
                                                    true,
                                                )
                                                .map_err(|e| e.to_string())?;
                                            let img = bgra_to_render_image(bgra)
                                                .map_err(|e| e.to_string())?;
                                            retained = next_retained;
                                            cached_layout = layout.clone();
                                            retained_3d_octants = collect_3d_octants(&worker_spec);
                                            last_built_fast_mode = fast_mode;
                                            Ok((img, layout))
                                        });
                                    match outcome {
                                        Ok((img, lay)) => (Ok(img), Some(lay), true),
                                        Err(e) => (Err(e), None, true),
                                    }
                                }
                            };
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen,
                                    image,
                                    render_ms,
                                    layout,
                                    replaced_spec: None,
                                    is_hq,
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
                            last_rendered_interactive = false;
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
                                    cached_layout = layout.clone();
                                    retained_3d_octants = collect_3d_octants(&worker_spec);
                                    last_built_fast_mode = fast_mode;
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
                                    replaced_spec: None,
                                    is_hq: true,
                                })
                                .is_err()
                            {
                                return;
                            }
                        }
                        RenderJob::ReplaceSpec {
                            spec,
                            generation,
                            dpi,
                            fast_mode,
                        } => {
                            last_rendered_interactive = false;
                            let spec = *spec;
                            let t0 = Instant::now();
                            let opts = if fast_mode {
                                RenderOptions::fast(dpi)
                            } else {
                                RenderOptions::quality(dpi)
                            };
                            let outcome =
                                solve_layout(&spec)
                                    .map_err(|e| e.to_string())
                                    .and_then(|layout| {
                                        let next_retained =
                                            RetainedGpuScene::build(&spec, &layout, &opts)
                                                .map_err(|e| e.to_string())?;
                                        let bgra = next_retained
                                            .render_interactive(&spec, dpi, !fast_mode, true)
                                            .map_err(|e| e.to_string())?;
                                        let img = bgra_to_render_image(bgra)
                                            .map_err(|e| e.to_string())?;
                                        retained = next_retained;
                                        cached_layout = layout.clone();
                                        original_spec = spec.clone();
                                        worker_spec = spec.clone();
                                        retained_3d_octants = collect_3d_octants(&spec);
                                        last_built_fast_mode = fast_mode;
                                        Ok((img, layout))
                                    });
                            let render_ms = t0.elapsed().as_secs_f64() * 1000.0;
                            let (image, replaced_spec) = match outcome {
                                Ok((img, lay)) => (Ok(img), Some((spec, lay))),
                                Err(e) => (Err(e), None),
                            };
                            if tx
                                .send_blocking(CompletedFrame {
                                    frame_gen: generation,
                                    image,
                                    render_ms,
                                    layout: None,
                                    replaced_spec,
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
            .unwrap_or_else(|e| panic!("failed to spawn plotato GPU render worker thread: {e}"));

        Self { mailbox }
    }

    pub(crate) fn submit(&self, job: RenderJob) {
        let (lock, cvar) = &*self.mailbox;
        if let Ok(mut guard) = lock.lock()
            && coalesce_render_job(&mut guard.pending, job)
        {
            cvar.notify_one();
        }
    }
}

impl Drop for RenderWorker {
    fn drop(&mut self) {
        self.submit(RenderJob::Shutdown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mailbox_coalesces_reactive_jobs_preserving_max_tier_and_respects_shutdown() {
        let mut pending: Option<RenderJob> = None;
        let fig = FigureSpec::subplots(1, 1);

        assert!(coalesce_render_job(
            &mut pending,
            RenderJob::ApplyReactive {
                frame_gen: 1,
                spec: Box::new(fig.clone()),
                tier: UpdateTier::FullLayoutAndRebuild,
                dpi: 200.0,
                fast_mode: false,
            }
        ));
        assert!(coalesce_render_job(
            &mut pending,
            RenderJob::ApplyReactive {
                frame_gen: 2,
                spec: Box::new(fig.clone()),
                tier: UpdateTier::UniformViewOnly,
                dpi: 200.0,
                fast_mode: false,
            }
        ));
        match pending.as_ref().unwrap() {
            RenderJob::ApplyReactive {
                frame_gen, tier, ..
            } => {
                assert_eq!(*frame_gen, 2);
                assert_eq!(*tier, UpdateTier::FullLayoutAndRebuild);
            }
            _ => panic!("expected coalesced ApplyReactive"),
        }

        // Shutdown cannot be overwritten
        assert!(coalesce_render_job(&mut pending, RenderJob::Shutdown));
        assert!(!coalesce_render_job(
            &mut pending,
            RenderJob::Interactive {
                frame_gen: 3,
                updates: Vec::new(),
            }
        ));
        assert!(matches!(pending, Some(RenderJob::Shutdown)));
    }

    #[test]
    fn same_octant_3d_settle_skips_rebuild_while_cross_octant_rebuilds() {
        const { assert!(ALLOW_SAME_OCTANT_3D_SETTLE_SKIP) };

        let mut before = FigureSpec::subplots(1, 1);
        before.axes[0].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 25.0,
            azim_deg: 30.0,
            distance: 2.6,
            ..Camera3D::default()
        });
        let octants = collect_3d_octants(&before);

        let mut after_same = before.clone();
        if let AxesProjection::ThreeD(ref mut cam) = after_same.axes[0].projection {
            cam.azim_deg = 45.0; // still in (+, +, +) octant
        }
        assert!(is_same_octant_3d_only_change(
            &before,
            &after_same,
            &octants
        ));
        assert!(
            should_skip_3d_settle_build(&before, &after_same, &octants, false),
            "same-octant 3D settle should skip RetainedGpuScene::build when fast_mode is unchanged"
        );
        assert!(
            !should_skip_3d_settle_build(&before, &after_same, &octants, true),
            "fast_mode change must still trigger a full rebuild"
        );

        let mut after_flip = before.clone();
        if let AxesProjection::ThreeD(ref mut cam) = after_flip.axes[0].projection {
            cam.azim_deg = 135.0; // flipped into (-, +, +) octant
        }
        assert!(!is_same_octant_3d_only_change(
            &before,
            &after_flip,
            &octants
        ));
        assert!(
            !should_skip_3d_settle_build(&before, &after_flip, &octants, false),
            "cross-octant 3D settle must still trigger a full rebuild"
        );
    }
}
