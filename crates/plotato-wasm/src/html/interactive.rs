//! Two-tier zero-JS standalone HTML compiler for declarative [`InteractiveSpec`].
//!
//! - **Fast Path A (`NumericDelta`)**: flat numeric/limit/title/camera arrays interpolated at
//!   60 FPS directly in `embed_controls.js` without SVG re-rendering.
//! - **Fast Path B (`SvgLayerSnapshots`)**: deduplicated pre-rendered vector SVG snapshots for
//!   structural changes (`AxisScale`, `GridVisibility`, complex series, general JSON patches).

use super::payload::{
    CameraMeta, HexColor, HtmlAxesDelta, HtmlBrushMeta, HtmlControlAction, HtmlControlMeta,
    HtmlNumericStop, HtmlPlaybackMeta, HtmlSeriesDelta, HtmlSnapshotAxesState, HtmlSnapshotStop,
    ScaleMeta,
};
use super::svg_annotate::annotate_and_scope_svg;
use crate::WasmError;
use plotato_core::reactive::{ParamValue, ReactiveRuntime};
use plotato_core::{
    AxesProjection, AxisLinkSpec, BrushMode, CameraLinkSpec, ControlBinding, ControlDock,
    ControlSpec, FigureSpec, InteractiveSpec, KeyframeAxesDelta, KeyframeEasing,
    KeyframeSeriesDelta, KeyframeTrackSpec, LoopMode, PlaybackSpec, SelectionBrushSpec, SeriesSpec,
};
use plotato_export_svg::{render_svg_with_layout, render_svg_with_layout_adaptive_chrome};
use plotato_layout::{AxesLayout, LayoutResult, solve_layout};
use serde::Serialize;
use serde_json::Value;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

/// Hard upper bound on compiled states per HTML track to bound standalone file size.
pub const MAX_COMPILED_HTML_STATES: usize = 120;

const CONTINUOUS_SLIDER_SAMPLE_STATES: usize = 60;

#[derive(Debug, Serialize)]
pub(super) struct InteractiveHtmlMeta<'a> {
    pub(super) dock: &'static str,
    pub(super) controls: Vec<HtmlControlMeta>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub(super) axis_links: &'a [AxisLinkSpec],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub(super) camera_links: &'a [CameraLinkSpec],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) brush_config: Option<HtmlBrushMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) tracks: Vec<CompiledHtmlTrack<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) state_cap_warning: Option<String>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum CompiledHtmlTrack<'a> {
    NumericDelta {
        id: &'a str,
        easing: &'static str,
        lock_bounds: bool,
        stops: Vec<HtmlNumericStop<'a>>,
    },
    SvgLayerSnapshots {
        id: String,
        stops: Vec<HtmlSnapshotStop>,
        snapshots: Vec<String>,
    },
}

fn playback_meta(p: &PlaybackSpec) -> HtmlPlaybackMeta {
    HtmlPlaybackMeta {
        fps: p.fps,
        loop_mode: match p.loop_mode {
            LoopMode::Once => "once",
            LoopMode::Loop => "loop",
            LoopMode::PingPong => "ping_pong",
        },
        autoplay: p.autoplay,
    }
}

fn brush_meta(b: &SelectionBrushSpec) -> HtmlBrushMeta {
    let mode_str = |m: BrushMode| match m {
        BrushMode::Box => "box",
        BrushMode::Lasso => "lasso",
    };
    HtmlBrushMeta {
        id: b.id.clone(),
        axes_ids: b.axes_ids.clone(),
        modes: b.modes.iter().copied().map(mode_str).collect(),
        default_mode: mode_str(b.default_mode),
        linked: b.linked,
        unselected_alpha: b.unselected_alpha,
        highlight_color: b.highlight_color.map(HexColor::from_color),
        host_callback: b.host_callback,
    }
}

pub(super) fn resolve_dock_str(inter: &InteractiveSpec) -> &'static str {
    match inter.layout.dock {
        ControlDock::Auto if inter.controls.len() <= 3 => "bottom",
        ControlDock::Auto | ControlDock::Right => "right",
        ControlDock::Bottom => "bottom",
        ControlDock::Top => "top",
        ControlDock::Left => "left",
    }
}

fn easing_str(easing: KeyframeEasing) -> &'static str {
    match easing {
        KeyframeEasing::Linear => "linear",
        KeyframeEasing::QuadOut => "quad_out",
        KeyframeEasing::CubicInOut => "cubic_in_out",
        KeyframeEasing::ExpOut => "exp_out",
        KeyframeEasing::Spring => "spring",
    }
}

/// Compile `spec.interactive` into a self-contained [`InteractiveHtmlMeta`] payload.
pub(super) fn compile_interactive_html<'a>(
    spec: &'a FigureSpec,
    uid: &str,
    adaptive: bool,
) -> Result<Option<InteractiveHtmlMeta<'a>>, WasmError> {
    let Some(inter) = spec.interactive.as_ref().filter(|i| !i.is_empty()) else {
        return Ok(None);
    };

    // Lazily construct ReactiveRuntime only if a snapshot track actually needs it.
    let mut runtime: Option<ReactiveRuntime> = None;
    let mut tracks = Vec::new();
    let mut seen_tracks = HashSet::new();
    let mut warning = None;
    let mut controls = Vec::with_capacity(inter.controls.len());

    for ctrl in &inter.controls {
        let mut actions = Vec::new();
        for (b_idx, binding) in ctrl.bindings().iter().enumerate() {
            match binding {
                ControlBinding::SeriesVisibility {
                    axes_id,
                    series_indices,
                    invert,
                } => actions.push(HtmlControlAction::SeriesVisibility {
                    axes_id: *axes_id,
                    series_indices: series_indices.clone(),
                    invert: *invert,
                }),
                ControlBinding::CameraPreset { axes_id, presets } => {
                    actions.push(HtmlControlAction::CameraPreset {
                        axes_id: *axes_id,
                        presets: presets
                            .iter()
                            .map(|(k, cam)| (k.clone(), CameraMeta::from(cam)))
                            .collect(),
                    });
                }
                ControlBinding::KeyframeTrack {
                    track_id,
                    interpolate,
                } => {
                    if seen_tracks.insert(track_id.clone())
                        && let Some(track) = inter.keyframe_track(track_id)
                    {
                        tracks.push(compile_keyframe_track(
                            spec,
                            track,
                            ctrl,
                            &mut runtime,
                            uid,
                            adaptive,
                            &mut warning,
                        )?);
                    }
                    actions.push(HtmlControlAction::Track {
                        track_id: track_id.clone(),
                        interpolate: *interpolate,
                    });
                }
                ControlBinding::AxisScale { .. }
                | ControlBinding::GridVisibility { .. }
                | ControlBinding::SliceIndex { .. }
                | ControlBinding::JsonPatchTemplate { .. } => {
                    let track_id = format!("__ctrl_{}_b{b_idx}", ctrl.id());
                    if seen_tracks.insert(track_id.clone()) {
                        let samples = sample_control_states(ctrl, &mut warning);
                        if !samples.is_empty() {
                            let rt = get_or_init_runtime(&mut runtime, spec)?;
                            tracks.push(compile_snapshot_track(
                                &track_id,
                                ctrl.id(),
                                &samples,
                                rt,
                                uid,
                                adaptive,
                            )?);
                            actions.push(HtmlControlAction::Track {
                                track_id,
                                interpolate: false,
                            });
                        }
                    }
                }
            }
        }
        controls.push(build_control_meta(ctrl, actions));
    }

    Ok(Some(InteractiveHtmlMeta {
        dock: resolve_dock_str(inter),
        controls,
        axis_links: &inter.axis_links,
        camera_links: &inter.camera_links,
        brush_config: inter.brushes.first().map(brush_meta),
        tracks,
        state_cap_warning: warning,
    }))
}

fn get_or_init_runtime<'r>(
    slot: &'r mut Option<ReactiveRuntime>,
    spec: &FigureSpec,
) -> Result<&'r mut ReactiveRuntime, WasmError> {
    if slot.is_none() {
        *slot = Some(ReactiveRuntime::new(spec.clone())?);
    }
    match slot.as_mut() {
        Some(rt) => Ok(rt),
        None => Err(WasmError::InvalidViewport(
            "failed to initialize reactive runtime".to_string(),
        )),
    }
}

fn build_control_meta(ctrl: &ControlSpec, actions: Vec<HtmlControlAction>) -> HtmlControlMeta {
    let mut base = HtmlControlMeta {
        id: ctrl.id().to_string(),
        label: ctrl.label().to_string(),
        actions,
        host_callback: ctrl.host_callback(),
        ..HtmlControlMeta::default()
    };
    match ctrl {
        ControlSpec::Slider {
            min,
            max,
            step,
            value,
            unit,
            format,
            play,
            ..
        } => {
            base.kind = "slider";
            base.min = Some(*min);
            base.max = Some(*max);
            base.step = Some(*step);
            base.value = Some(Value::from(*value));
            base.unit = unit.clone();
            base.format = format.clone();
            base.play = play.as_ref().map(playback_meta);
        }
        ControlSpec::Toggle { value, .. } => {
            base.kind = "toggle";
            base.value = Some(Value::Bool(*value));
        }
        ControlSpec::Dropdown {
            options, selected, ..
        } => {
            base.kind = "dropdown";
            base.options = Some(options.clone());
            base.selected = Some(selected.clone());
        }
        ControlSpec::Custom {
            plugin_kind,
            value,
            config,
            ..
        } => {
            base.kind = "custom";
            base.plugin_kind = Some(plugin_kind.clone());
            base.value = Some(value.clone());
            base.config = Some(config.clone());
        }
        _ => {
            base.kind = "custom";
            base.plugin_kind = Some("unknown".to_string());
        }
    }
    base
}

fn downsample_indices(total: usize, max_count: usize) -> Vec<usize> {
    if total <= max_count {
        return (0..total).collect();
    }
    if max_count <= 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(max_count);
    let denom = (max_count - 1) as f64;
    let last = (total - 1) as f64;
    for i in 0..max_count {
        let idx = ((i as f64 / denom) * last).round() as usize;
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    if out.last().copied() != Some(total - 1)
        && let Some(slot) = out.last_mut()
    {
        *slot = total - 1;
    }
    out
}

fn fast_path_series_kind(series: &SeriesSpec) -> Option<&'static str> {
    match series {
        SeriesSpec::Line { .. } => Some("line"),
        SeriesSpec::Scatter { .. } => Some("scatter"),
        SeriesSpec::Bar { .. } => Some("bar"),
        SeriesSpec::FillBetween { .. } => Some("fill_between"),
        SeriesSpec::ErrorBar { .. } => Some("error_bar"),
        SeriesSpec::Stem { .. } => Some("stem"),
        _ => None,
    }
}

fn is_keyframe_fast_path_eligible(spec: &FigureSpec, track: &KeyframeTrackSpec) -> bool {
    track.frames.iter().all(|stop| {
        stop.patch.is_empty()
            && stop.series_deltas.iter().all(|sd| {
                if sd.c_values.is_some() || sd.z.is_some() {
                    return false;
                }
                let Some(series) = spec
                    .axes_ref(sd.axes_id)
                    .and_then(|ax| ax.series.get(sd.series_index))
                else {
                    return false;
                };
                let alpha_only = sd.x.is_none()
                    && sd.y.is_none()
                    && sd.sizes.is_none()
                    && sd.heights.is_none()
                    && sd.alpha.is_some();
                alpha_only || fast_path_series_kind(series).is_some()
            })
    })
}

fn build_html_series_delta<'a>(
    spec: &FigureSpec,
    sd: &'a KeyframeSeriesDelta,
) -> HtmlSeriesDelta<'a> {
    let series = spec
        .axes_ref(sd.axes_id)
        .and_then(|ax| ax.series.get(sd.series_index));
    let (bar_width, bar_horizontal) = match series {
        Some(SeriesSpec::Bar {
            width, horizontal, ..
        }) => (Some(*width), *horizontal),
        _ => (None, false),
    };
    HtmlSeriesDelta {
        axes_id: sd.axes_id,
        series_idx: sd.series_index,
        series_kind: series.and_then(fast_path_series_kind).unwrap_or("generic"),
        x: sd.x.as_deref(),
        y: sd.y.as_deref(),
        sizes: sd.sizes.as_deref(),
        heights: sd.heights.as_deref(),
        alpha: sd.alpha,
        bar_width,
        bar_horizontal,
    }
}

fn build_html_axes_delta<'a>(ad: &'a KeyframeAxesDelta) -> HtmlAxesDelta<'a> {
    HtmlAxesDelta {
        axes_id: ad.axes_id,
        xlim: ad.xlim.map(|(a, b)| [a, b]),
        ylim: ad.ylim.map(|(a, b)| [a, b]),
        title: ad.title.as_deref(),
        camera: ad.camera.as_ref().map(CameraMeta::from),
    }
}

fn compile_keyframe_track<'a>(
    spec: &'a FigureSpec,
    track: &'a KeyframeTrackSpec,
    ctrl: &ControlSpec,
    runtime: &mut Option<ReactiveRuntime>,
    uid: &str,
    adaptive: bool,
    warning: &mut Option<String>,
) -> Result<CompiledHtmlTrack<'a>, WasmError> {
    let total = track.frames.len();
    let indices = downsample_indices(total, MAX_COMPILED_HTML_STATES);
    if total > MAX_COMPILED_HTML_STATES && warning.is_none() {
        *warning = Some(format!(
            "Track '{}' had {total} states; sampled {} stops (cap {MAX_COMPILED_HTML_STATES}).",
            track.id,
            indices.len()
        ));
    }

    if is_keyframe_fast_path_eligible(spec, track) {
        let stops = indices
            .into_iter()
            .map(|i| {
                let f = &track.frames[i];
                HtmlNumericStop {
                    at: f.at,
                    key: f.key.as_deref(),
                    label: f.label.as_deref(),
                    series: f
                        .series_deltas
                        .iter()
                        .map(|sd| build_html_series_delta(spec, sd))
                        .collect(),
                    axes: f.axes_deltas.iter().map(build_html_axes_delta).collect(),
                }
            })
            .collect();
        return Ok(CompiledHtmlTrack::NumericDelta {
            id: &track.id,
            easing: easing_str(track.easing),
            lock_bounds: track.lock_bounds,
            stops,
        });
    }

    let samples: Vec<_> = indices
        .into_iter()
        .map(|i| {
            let f = &track.frames[i];
            let val = f
                .key
                .as_ref()
                .map(|k| ParamValue::Text(k.clone()))
                .unwrap_or(ParamValue::Number(f.at));
            (f.at, f.key.clone(), f.label.clone(), val)
        })
        .collect();
    let rt = get_or_init_runtime(runtime, spec)?;
    compile_snapshot_track(&track.id, ctrl.id(), &samples, rt, uid, adaptive)
}

type ControlSample = (f64, Option<String>, Option<String>, ParamValue);

fn sample_control_states(ctrl: &ControlSpec, warning: &mut Option<String>) -> Vec<ControlSample> {
    match ctrl {
        ControlSpec::Toggle { .. } => vec![
            (0.0, Some("false".into()), None, ParamValue::Bool(false)),
            (1.0, Some("true".into()), None, ParamValue::Bool(true)),
        ],
        ControlSpec::Dropdown { id, options, .. } => {
            let indices = downsample_indices(options.len(), MAX_COMPILED_HTML_STATES);
            if options.len() > MAX_COMPILED_HTML_STATES && warning.is_none() {
                *warning = Some(format!(
                    "Dropdown '{id}' had {} options; sampled {} states (cap {MAX_COMPILED_HTML_STATES}).",
                    options.len(),
                    indices.len()
                ));
            }
            indices
                .into_iter()
                .map(|i| {
                    let o = &options[i];
                    (
                        i as f64,
                        Some(o.value.clone()),
                        Some(o.label.clone()),
                        ParamValue::Text(o.value.clone()),
                    )
                })
                .collect()
        }
        ControlSpec::Slider {
            id, min, max, step, ..
        } => {
            let span = (max - min).max(0.0);
            let raw = if *step > 0.0 && span > 0.0 {
                (span / *step).floor() as usize + 1
            } else {
                1
            };
            if raw <= MAX_COMPILED_HTML_STATES {
                let mut out: Vec<_> = (0..raw)
                    .map(|i| {
                        let v = (min + (i as f64) * *step).min(*max);
                        (v, None, None, ParamValue::Number(v))
                    })
                    .collect();
                if out
                    .last()
                    .is_none_or(|(lv, _, _, _)| (*max - *lv).abs() > step * 1e-6)
                    && out.len() < MAX_COMPILED_HTML_STATES
                {
                    out.push((*max, None, None, ParamValue::Number(*max)));
                }
                out
            } else {
                let n = CONTINUOUS_SLIDER_SAMPLE_STATES.min(MAX_COMPILED_HTML_STATES);
                if warning.is_none() {
                    *warning = Some(format!(
                        "Slider '{id}' had {raw} steps; sampled {n} states (cap {MAX_COMPILED_HTML_STATES})."
                    ));
                }
                let denom = (n.saturating_sub(1)).max(1) as f64;
                (0..n)
                    .map(|i| {
                        let v = min + (i as f64 / denom) * span;
                        (v, None, None, ParamValue::Number(v))
                    })
                    .collect()
            }
        }
        _ => Vec::new(),
    }
}

fn compile_snapshot_track<'a>(
    track_id: &str,
    control_id: &str,
    samples: &[(f64, Option<String>, Option<String>, ParamValue)],
    runtime: &mut ReactiveRuntime,
    uid: &str,
    adaptive: bool,
) -> Result<CompiledHtmlTrack<'a>, WasmError> {
    let mut snapshots: Vec<String> = Vec::new();
    let mut dedup_hashes: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut stops = Vec::with_capacity(samples.len());

    for (at, key, label, val) in samples {
        let effect = runtime.set_param(control_id, val.clone())?;
        let st_layout = solve_layout(&effect.spec)?;
        let raw_svg = if adaptive {
            render_svg_with_layout_adaptive_chrome(&effect.spec, &st_layout)?
        } else {
            render_svg_with_layout(&effect.spec, &st_layout)?
        };
        let annotated = annotate_and_scope_svg(&effect.spec, &st_layout, &raw_svg, uid)?;
        let inner = extract_svg_inner(&annotated);
        let mut hasher = DefaultHasher::new();
        inner.hash(&mut hasher);
        let h = hasher.finish();
        let existing = dedup_hashes
            .get(&h)
            .and_then(|bucket| bucket.iter().copied().find(|&i| snapshots[i] == inner));
        let snapshot_idx = if let Some(idx) = existing {
            idx
        } else {
            let idx = snapshots.len();
            snapshots.push(inner.to_string());
            dedup_hashes.entry(h).or_default().push(idx);
            idx
        };
        stops.push(HtmlSnapshotStop {
            at: *at,
            key: key.clone(),
            label: label.clone(),
            snapshot_idx,
            axes_state: collect_snapshot_axes_state(&effect.spec, &st_layout),
        });
    }

    let _ = runtime.reset();
    Ok(CompiledHtmlTrack::SvgLayerSnapshots {
        id: track_id.to_string(),
        stops,
        snapshots,
    })
}

fn collect_snapshot_axes_state(
    spec: &FigureSpec,
    layout: &LayoutResult,
) -> Vec<HtmlSnapshotAxesState> {
    fn visit(spec: &FigureSpec, al: &AxesLayout, out: &mut Vec<HtmlSnapshotAxesState>) {
        if let Some(ax) = spec.axes_ref(al.axes_id)
            && !matches!(
                ax.projection,
                AxesProjection::ThreeD(_) | AxesProjection::Globe3D { .. }
            )
        {
            out.push(HtmlSnapshotAxesState {
                axes_id: al.axes_id,
                x_bounds: [al.x_bounds.0, al.x_bounds.1],
                y_bounds: [al.y_bounds.0, al.y_bounds.1],
                xscale: ScaleMeta::from(&ax.config.xscale),
                yscale: ScaleMeta::from(&ax.config.yscale),
            });
        }
        for p in &al.panels {
            visit(spec, &p.axes, out);
        }
        for ins in &al.insets {
            visit(spec, &ins.axes, out);
        }
    }
    let mut out = Vec::new();
    for al in &layout.axes {
        visit(spec, al, &mut out);
    }
    out
}

fn extract_svg_inner(svg: &str) -> &str {
    let Some(open_pos) = svg.find("<svg") else {
        return svg;
    };
    let Some(rel_gt) = svg[open_pos..].find('>') else {
        return svg;
    };
    let start = open_pos + rel_gt + 1;
    match svg.rfind("</svg>") {
        Some(end) if end >= start => &svg[start..end],
        _ => &svg[start..],
    }
}
