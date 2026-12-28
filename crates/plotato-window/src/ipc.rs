//! Zero-extra-crate bidirectional newline-delimited JSON (`--stdio-ipc`) protocol
//! and in-process callback sink for `plotato-window`.

use std::io::{BufRead, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use plotato_core::{BrushMode, FigureSpec, ParamValue, SeriesSpec, StreamDeltaBatch};
use serde_json::{Value, json};

use crate::selection::{SelectedDataPoint, SelectionBounds};

/// Current `--stdio-ipc` protocol version.
pub const IPC_PROTOCOL_VERSION: u32 = 1;

/// Events emitted by the native desktop viewer to a host process (`stdout`) or in-process callback.
#[derive(Debug, Clone, PartialEq)]
pub enum InteractiveEvent {
    Ready {
        version: u32,
    },
    ControlChange {
        id: String,
        value: ParamValue,
        is_final: bool,
    },
    Selection {
        brush_id: String,
        axes_id: usize,
        mode: BrushMode,
        indices: Vec<usize>,
        points: Vec<SelectedDataPoint>,
        bounds: Option<SelectionBounds>,
    },
    Viewport {
        axes_id: usize,
        xlim: (f64, f64),
        ylim: (f64, f64),
    },
    Camera {
        axes_id: usize,
        elev_deg: f64,
        azim_deg: f64,
        distance: f64,
    },
    Exported {
        format: String,
        path: String,
        bytes: usize,
    },
}

impl InteractiveEvent {
    /// Serialize this event into a single-line JSON string (without trailing newline).
    pub fn to_json_line(&self) -> Result<String, String> {
        let val = match self {
            Self::Ready { version } => json!({
                "type": "ready",
                "version": version,
            }),
            Self::ControlChange {
                id,
                value,
                is_final,
            } => json!({
                "type": "control_change",
                "id": id,
                "value": value.to_json_value(),
                "final": is_final,
            }),
            Self::Selection {
                brush_id,
                axes_id,
                mode,
                indices,
                points,
                bounds,
            } => {
                let mode_str = match mode {
                    BrushMode::Box => "box",
                    BrushMode::Lasso => "lasso",
                };
                let pts: Vec<Value> = points
                    .iter()
                    .map(|p| {
                        json!({
                            "axes_id": p.axes_id,
                            "series_index": p.series_index,
                            "point_index": p.point_index,
                            "x": p.x,
                            "y": p.y,
                            "series_label": p.series_label,
                        })
                    })
                    .collect();
                let bounds_val = bounds.map(|b| {
                    json!({
                        "xmin": b.xmin,
                        "xmax": b.xmax,
                        "ymin": b.ymin,
                        "ymax": b.ymax,
                    })
                });
                json!({
                    "type": "selection",
                    "brush_id": brush_id,
                    "axes_id": axes_id,
                    "mode": mode_str,
                    "indices": indices,
                    "points": pts,
                    "bounds": bounds_val,
                })
            }
            Self::Viewport {
                axes_id,
                xlim,
                ylim,
            } => json!({
                "type": "viewport",
                "axes_id": axes_id,
                "xlim": [xlim.0, xlim.1],
                "ylim": [ylim.0, ylim.1],
            }),
            Self::Camera {
                axes_id,
                elev_deg,
                azim_deg,
                distance,
            } => json!({
                "type": "camera",
                "axes_id": axes_id,
                "elev_deg": elev_deg,
                "azim_deg": azim_deg,
                "distance": distance,
            }),
            Self::Exported {
                format,
                path,
                bytes,
            } => json!({
                "type": "exported",
                "format": format,
                "path": path,
                "bytes": bytes,
            }),
        };
        serde_json::to_string(&val).map_err(|e| format!("failed to serialize event: {e}"))
    }

    /// Parse a single JSONL line into an [`InteractiveEvent`].
    pub fn from_json_line(line: &str) -> Result<Self, String> {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("invalid event JSON: {e}"))?;
        let kind = v
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| "missing string 'type' field".to_string())?;
        match kind {
            "ready" => Ok(Self::Ready {
                version: v.get("version").and_then(|x| x.as_u64()).unwrap_or(1) as u32,
            }),
            "control_change" => {
                let id = v
                    .get("id")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| "control_change missing 'id'".to_string())?
                    .to_string();
                let raw_val = v.get("value").cloned().unwrap_or(Value::Null);
                let value: ParamValue = serde_json::from_value(raw_val)
                    .map_err(|e| format!("invalid control value: {e}"))?;
                let is_final = v.get("final").and_then(|x| x.as_bool()).unwrap_or(true);
                Ok(Self::ControlChange {
                    id,
                    value,
                    is_final,
                })
            }
            "selection" => {
                let brush_id = v
                    .get("brush_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("brush_0")
                    .to_string();
                let axes_id = v.get("axes_id").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let mode = match v.get("mode").and_then(|x| x.as_str()) {
                    Some("lasso") => BrushMode::Lasso,
                    _ => BrushMode::Box,
                };
                let indices = v
                    .get("indices")
                    .and_then(|x| x.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|n| n.as_u64().map(|u| u as usize))
                            .collect()
                    })
                    .unwrap_or_default();
                let points = v
                    .get("points")
                    .and_then(|x| x.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|p| {
                                Some(SelectedDataPoint {
                                    axes_id: p.get("axes_id")?.as_u64()? as usize,
                                    series_index: p.get("series_index")?.as_u64()? as usize,
                                    point_index: p.get("point_index")?.as_u64()? as usize,
                                    x: p.get("x")?.as_f64()?,
                                    y: p.get("y")?.as_f64()?,
                                    series_label: p
                                        .get("series_label")
                                        .and_then(|s| s.as_str())
                                        .map(ToString::to_string),
                                })
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let bounds = v.get("bounds").and_then(|b| {
                    Some(SelectionBounds {
                        xmin: b.get("xmin")?.as_f64()?,
                        xmax: b.get("xmax")?.as_f64()?,
                        ymin: b.get("ymin")?.as_f64()?,
                        ymax: b.get("ymax")?.as_f64()?,
                    })
                });
                Ok(Self::Selection {
                    brush_id,
                    axes_id,
                    mode,
                    indices,
                    points,
                    bounds,
                })
            }
            "viewport" => {
                let axes_id = v.get("axes_id").and_then(|x| x.as_u64()).unwrap_or(0) as usize;
                let xlim = parse_pair(v.get("xlim"), "xlim")?;
                let ylim = parse_pair(v.get("ylim"), "ylim")?;
                Ok(Self::Viewport {
                    axes_id,
                    xlim,
                    ylim,
                })
            }
            "camera" => Ok(Self::Camera {
                axes_id: v.get("axes_id").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
                elev_deg: v
                    .get("elev_deg")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| "camera missing 'elev_deg'".to_string())?,
                azim_deg: v
                    .get("azim_deg")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| "camera missing 'azim_deg'".to_string())?,
                distance: v
                    .get("distance")
                    .and_then(|x| x.as_f64())
                    .ok_or_else(|| "camera missing 'distance'".to_string())?,
            }),
            "exported" => Ok(Self::Exported {
                format: v
                    .get("format")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                path: v
                    .get("path")
                    .and_then(|x| x.as_str())
                    .unwrap_or("")
                    .to_string(),
                bytes: v.get("bytes").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
            }),
            other => Err(format!("unknown interactive event type {other:?}")),
        }
    }
}

/// Commands pushed from a host process (`stdin`) or in-process callback into the viewer.
#[derive(Debug, Clone, PartialEq)]
pub enum HostCommand {
    Patch {
        ops: Vec<Value>,
        layout_invariant: bool,
    },
    StreamDelta {
        batch: StreamDeltaBatch,
    },
    ReplaceSpec {
        spec: Box<FigureSpec>,
    },
    SetControl {
        id: String,
        value: ParamValue,
    },
    Close,
}

impl HostCommand {
    /// Serialize this command into a single-line JSON string (without trailing newline).
    pub fn to_json_line(&self) -> Result<String, String> {
        let val = match self {
            Self::Patch {
                ops,
                layout_invariant,
            } => json!({
                "type": "patch",
                "ops": ops,
                "layout_invariant": layout_invariant,
            }),
            Self::StreamDelta { batch } => json!({
                "type": "stream_delta",
                "batch": serde_json::to_value(batch)
                    .map_err(|e| format!("failed to serialize stream_delta batch: {e}"))?,
            }),
            Self::ReplaceSpec { spec } => json!({
                "type": "replace_spec",
                "spec": serde_json::to_value(spec.as_ref())
                    .map_err(|e| format!("failed to serialize replace_spec: {e}"))?,
            }),
            Self::SetControl { id, value } => json!({
                "type": "set_control",
                "id": id,
                "value": value.to_json_value(),
            }),
            Self::Close => json!({ "type": "close" }),
        };
        serde_json::to_string(&val).map_err(|e| format!("failed to serialize command: {e}"))
    }

    /// Parse a single JSONL line into a [`HostCommand`].
    pub fn from_json_line(line: &str) -> Result<Self, String> {
        let v: Value =
            serde_json::from_str(line).map_err(|e| format!("invalid command JSON: {e}"))?;
        let kind = v
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| "missing string 'type' field".to_string())?;
        match kind {
            "patch" => {
                let ops = v
                    .get("ops")
                    .and_then(|x| x.as_array())
                    .cloned()
                    .ok_or_else(|| "patch command missing array 'ops'".to_string())?;
                let layout_invariant = v
                    .get("layout_invariant")
                    .and_then(|x| x.as_bool())
                    .unwrap_or(false);
                Ok(Self::Patch {
                    ops,
                    layout_invariant,
                })
            }
            "stream_delta" => {
                let raw = v
                    .get("batch")
                    .cloned()
                    .ok_or_else(|| "stream_delta missing 'batch'".to_string())?;
                let batch: StreamDeltaBatch = serde_json::from_value(raw)
                    .map_err(|e| format!("invalid stream_delta batch: {e}"))?;
                Ok(Self::StreamDelta { batch })
            }
            "replace_spec" => {
                let raw = v
                    .get("spec")
                    .cloned()
                    .ok_or_else(|| "replace_spec missing 'spec'".to_string())?;
                let spec: FigureSpec = serde_json::from_value(raw)
                    .map_err(|e| format!("invalid replace_spec payload: {e}"))?;
                Ok(Self::ReplaceSpec {
                    spec: Box::new(spec),
                })
            }
            "set_control" => {
                let id = v
                    .get("id")
                    .and_then(|x| x.as_str())
                    .ok_or_else(|| "set_control missing 'id'".to_string())?
                    .to_string();
                let raw_val = v.get("value").cloned().unwrap_or(Value::Null);
                let value: ParamValue = serde_json::from_value(raw_val)
                    .map_err(|e| format!("invalid set_control value: {e}"))?;
                Ok(Self::SetControl { id, value })
            }
            "close" => Ok(Self::Close),
            other => Err(format!("unknown host command type {other:?}")),
        }
    }
}

fn parse_pair(val: Option<&Value>, name: &str) -> Result<(f64, f64), String> {
    let arr = val
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 2)
        .ok_or_else(|| format!("missing 2-element array '{name}'"))?;
    let a = arr[0]
        .as_f64()
        .ok_or_else(|| format!("non-numeric '{name}[0]'"))?;
    let b = arr[1]
        .as_f64()
        .ok_or_else(|| format!("non-numeric '{name}[1]'"))?;
    Ok((a, b))
}

/// Sink receiving [`InteractiveEvent`]s emitted by the desktop viewer.
pub trait InteractiveEventSink: Send + Sync {
    fn emit(&self, event: InteractiveEvent);
}

/// Thread-safe JSONL event sink writing flushed lines to any [`Write`] (typically `stdout`).
pub struct WriterEventSink<W: Write + Send> {
    writer: Mutex<W>,
}

impl<W: Write + Send> WriterEventSink<W> {
    pub fn new(writer: W) -> Self {
        Self {
            writer: Mutex::new(writer),
        }
    }

    pub fn into_inner(self) -> W {
        self.writer.into_inner().unwrap_or_else(|e| e.into_inner())
    }
}

impl<W: Write + Send> InteractiveEventSink for WriterEventSink<W> {
    fn emit(&self, event: InteractiveEvent) {
        let Ok(line) = event.to_json_line() else {
            return;
        };
        if let Ok(mut guard) = self.writer.lock() {
            let _ = writeln!(guard, "{line}");
            let _ = guard.flush();
        }
    }
}

/// Event sink wiring an in-process Rust callback directly into the viewer command channel.
pub struct CallbackEventSink<F>
where
    F: Fn(InteractiveEvent) -> Option<HostCommand> + Send + 'static,
{
    callback: Mutex<F>,
    cmd_tx: async_channel::Sender<HostCommand>,
}

impl<F> CallbackEventSink<F>
where
    F: Fn(InteractiveEvent) -> Option<HostCommand> + Send + 'static,
{
    pub fn new(callback: F, cmd_tx: async_channel::Sender<HostCommand>) -> Self {
        Self {
            callback: Mutex::new(callback),
            cmd_tx,
        }
    }
}

impl<F> InteractiveEventSink for CallbackEventSink<F>
where
    F: Fn(InteractiveEvent) -> Option<HostCommand> + Send + 'static,
{
    fn emit(&self, event: InteractiveEvent) {
        let response = match self.callback.lock() {
            Ok(cb) => (cb)(event),
            Err(_) => None,
        };
        if let Some(cmd) = response {
            let _ = self.cmd_tx.send_blocking(cmd);
        }
    }
}

/// Read newline-delimited [`HostCommand`] lines from `reader` and forward valid commands to `tx`.
pub fn read_commands_from_bufread<R: BufRead>(
    mut reader: R,
    tx: &async_channel::Sender<HostCommand>,
    stop: &AtomicBool,
) {
    let mut line = String::new();
    while !stop.load(Ordering::Relaxed) {
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(cmd) = HostCommand::from_json_line(trimmed) {
                    let is_close = matches!(cmd, HostCommand::Close);
                    if tx.send_blocking(cmd).is_err() || is_close {
                        break;
                    }
                }
            }
            Err(_) => break,
        }
    }
}

/// Spawn a dedicated `plotato-ipc-reader` thread streaming JSONL [`HostCommand`]s from `stdin`.
pub fn spawn_stdio_ipc_reader(
    tx: async_channel::Sender<HostCommand>,
    stop: Arc<AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("plotato-ipc-reader".to_string())
        .spawn(move || {
            let stdin = std::io::stdin();
            let locked = stdin.lock();
            read_commands_from_bufread(locked, &tx, &stop);
        })
        .unwrap_or_else(|e| panic!("failed to spawn plotato-ipc-reader thread: {e}"))
}

/// Create a stdout JSONL sink for `--stdio-ipc` sessions.
pub fn stdio_event_sink() -> Arc<dyn InteractiveEventSink> {
    Arc::new(WriterEventSink::new(std::io::stdout()))
}

/// Apply an incoming [`StreamDeltaBatch`] directly onto `spec`, returning `true` when layout
/// bounds need re-solving.
pub fn apply_stream_delta_batch(spec: &mut FigureSpec, batch: &StreamDeltaBatch) -> bool {
    let mut layout_dirty = batch.layout_dirty;
    for stream in &batch.streams {
        layout_dirty |= stream.layout_dirty;
        let Some(ax) = spec.axes_mut(stream.axes_id) else {
            continue;
        };
        if let Some(xlim) = stream.xlim {
            ax.config.xlim = Some(xlim);
        }
        if let Some(ylim) = stream.ylim {
            ax.config.ylim = Some(ylim);
        }
        for ch in &stream.channels {
            let idx = ch.series_idx.unwrap_or(ch.channel_index);
            let Some(series) = ax.series.get_mut(idx) else {
                continue;
            };
            match series {
                SeriesSpec::Line { x, y, .. }
                | SeriesSpec::Scatter { x, y, .. }
                | SeriesSpec::ErrorBar { x, y, .. }
                | SeriesSpec::Stem { x, y, .. } => {
                    *x = ch.x.clone();
                    *y = ch.y.clone();
                }
                _ => {}
            }
        }
    }
    layout_dirty
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::streaming::{StreamChannelDelta, StreamFrameDelta};
    use std::io::Cursor;

    #[test]
    fn interactive_events_round_trip_jsonl() {
        let events = [
            InteractiveEvent::Ready {
                version: IPC_PROTOCOL_VERSION,
            },
            InteractiveEvent::ControlChange {
                id: "freq".to_string(),
                value: ParamValue::Number(2.5),
                is_final: false,
            },
            InteractiveEvent::Selection {
                brush_id: "main".to_string(),
                axes_id: 0,
                mode: BrushMode::Lasso,
                indices: vec![1, 4, 7],
                points: vec![SelectedDataPoint {
                    axes_id: 0,
                    series_index: 0,
                    point_index: 1,
                    x: 1.5,
                    y: 2.5,
                    series_label: Some("Signal".to_string()),
                }],
                bounds: Some(SelectionBounds {
                    xmin: 1.0,
                    xmax: 4.0,
                    ymin: 2.0,
                    ymax: 5.0,
                }),
            },
            InteractiveEvent::Viewport {
                axes_id: 0,
                xlim: (1.0, 5.0),
                ylim: (-2.0, 3.0),
            },
            InteractiveEvent::Camera {
                axes_id: 1,
                elev_deg: 30.0,
                azim_deg: -45.0,
                distance: 2.4,
            },
            InteractiveEvent::Exported {
                format: "tiff300".to_string(),
                path: "plotato_publication_300dpi.tiff".to_string(),
                bytes: 421_888,
            },
        ];

        for ev in events {
            let line = ev.to_json_line().expect("serialize event");
            assert!(!line.contains('\n'));
            let parsed = InteractiveEvent::from_json_line(&line).expect("parse event");
            assert_eq!(parsed, ev);
        }
    }

    #[test]
    fn host_commands_round_trip_and_reader_handles_malformed_lines() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("Wave"))
            .unwrap();

        let batch = StreamDeltaBatch {
            protocol_version: 1,
            generation: 3,
            layout_dirty: false,
            streams: vec![StreamFrameDelta {
                stream_id: 1,
                axes_id: 0,
                generation: 3,
                layout_dirty: false,
                total_pushed: 3,
                len: 2,
                capacity: 16,
                xlim: Some((0.0, 5.0)),
                ylim: Some((0.0, 10.0)),
                channels: vec![StreamChannelDelta {
                    channel_index: 0,
                    series_idx: Some(0),
                    label: Some("Wave".to_string()),
                    color: None,
                    x: vec![0.0, 5.0],
                    y: vec![2.0, 8.0],
                }],
            }],
        };

        let cmds = [
            HostCommand::Patch {
                ops: vec![
                    json!({"op": "replace", "path": "/axes/0/config/title", "value": "Patched"}),
                ],
                layout_invariant: true,
            },
            HostCommand::StreamDelta {
                batch: batch.clone(),
            },
            HostCommand::ReplaceSpec {
                spec: Box::new(fig.clone()),
            },
            HostCommand::SetControl {
                id: "freq".to_string(),
                value: ParamValue::Number(3.0),
            },
            HostCommand::Close,
        ];

        let mut payload = String::new();
        payload.push_str("\n{not valid json}\n");
        for cmd in &cmds {
            payload.push_str(&cmd.to_json_line().unwrap());
            payload.push('\n');
        }

        let (tx, rx) = async_channel::unbounded();
        let stop = AtomicBool::new(false);
        read_commands_from_bufread(Cursor::new(payload.as_bytes()), &tx, &stop);

        let mut received = Vec::new();
        while let Ok(c) = rx.try_recv() {
            received.push(c);
        }
        assert_eq!(received, cmds);

        // Apply stream delta batch directly onto FigureSpec
        let dirty = apply_stream_delta_batch(&mut fig, &batch);
        assert!(!dirty);
        assert_eq!(fig.axes[0].config.xlim, Some((0.0, 5.0)));
        if let SeriesSpec::Line { x, y, .. } = &fig.axes[0].series[0] {
            assert_eq!(x, &vec![0.0, 5.0]);
            assert_eq!(y, &vec![2.0, 8.0]);
        } else {
            panic!("expected Line series");
        }
    }

    #[test]
    fn callback_sink_forwards_returned_command() {
        let (tx, rx) = async_channel::unbounded();
        let sink = CallbackEventSink::new(
            |ev| match ev {
                InteractiveEvent::ControlChange { id, .. } if id == "freq" => {
                    Some(HostCommand::SetControl {
                        id: "gain".to_string(),
                        value: ParamValue::Number(4.0),
                    })
                }
                _ => None,
            },
            tx,
        );
        sink.emit(InteractiveEvent::ControlChange {
            id: "freq".to_string(),
            value: ParamValue::Number(2.0),
            is_final: true,
        });
        assert_eq!(
            rx.try_recv().unwrap(),
            HostCommand::SetControl {
                id: "gain".to_string(),
                value: ParamValue::Number(4.0),
            }
        );
    }
}
