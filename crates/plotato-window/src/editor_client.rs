//! Minimal stdlib HTTP/1.1 loopback client for Plotato's live Python editor server.

use std::fmt;
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

use serde_json::Value;

const CONNECT_TIMEOUT: Duration = Duration::from_millis(1500);
const TOTAL_REQUEST_TIMEOUT: Duration = Duration::from_millis(6000);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(600);

/// Connection settings for Plotato's loopback-only interactive editor server.
#[derive(Clone, PartialEq, Eq)]
pub struct EditorConnectionConfig {
    pub port: u16,
    pub token: String,
}

impl fmt::Debug for EditorConnectionConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EditorConnectionConfig")
            .field("port", &self.port)
            .field("token", &"[REDACTED]")
            .finish()
    }
}

/// Bounding box in figure point coordinates (`0..figure_width_pt`, `0..figure_height_pt`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EditRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl EditRect {
    /// Return `true` when `(px, py)` lies within this rect expanded by `pad_pt`.
    pub fn contains_padded(&self, px: f64, py: f64, pad_pt: f64) -> bool {
        px >= self.x - pad_pt
            && px <= self.x + self.width + pad_pt
            && py >= self.y - pad_pt
            && py <= self.y + self.height + pad_pt
    }

    pub fn area(&self) -> f64 {
        self.width.max(0.0) * self.height.max(0.0)
    }
}

/// Serializable metadata for a single tracked artist returned by `/api/state` and `/api/update`.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackedArtistInfo {
    pub artist_id: String,
    pub kind: String,
    pub axes_id: Option<usize>,
    pub call_method: String,
    pub source_file: Option<String>,
    pub source_line: Option<usize>,
    pub text: Option<String>,
    pub x: Option<f64>,
    pub y: Option<f64>,
    pub xytext: Option<(f64, f64)>,
    pub xlim: Option<(f64, f64)>,
    pub ylim: Option<(f64, f64)>,
    pub fontsize: Option<f64>,
    pub color: Option<String>,
    pub ha: Option<String>,
    pub va: Option<String>,
    pub loc: Option<String>,
    pub coord_space: String,
    pub draggable: bool,
    pub drag_axis: Option<String>,
    pub x_pt: f64,
    pub y_pt: f64,
    pub target_pt: Option<(f64, f64)>,
    pub rect: Option<EditRect>,
    pub is_dirty: bool,
}

impl TrackedArtistInfo {
    /// Short display summary shown inside the compact GPUI artist list.
    pub fn summary_label(&self) -> String {
        if let Some(ref t) = self.text
            && !t.is_empty()
        {
            return t.clone();
        }
        if self.kind == "xlim"
            && let Some((lo, hi)) = self.xlim
        {
            return format!("[{lo:.2}, {hi:.2}]");
        }
        if self.kind == "ylim"
            && let Some((lo, hi)) = self.ylim
        {
            return format!("[{lo:.2}, {hi:.2}]");
        }
        if self.kind == "legend" {
            let loc = self.loc.as_deref().unwrap_or("ur");
            return format!("loc={loc}");
        }
        self.artist_id.clone()
    }

    /// Compact uppercase kind tag for the GPUI inspector list.
    pub fn kind_badge(&self) -> &'static str {
        match self.kind.as_str() {
            "suptitle" => "SUP",
            "title" => "TITLE",
            "xlabel" => "XLAB",
            "ylabel" => "YLAB",
            "xlim" => "XLIM",
            "ylim" => "YLIM",
            "text" => "TEXT",
            "annotate" => "ANNO",
            "legend" => "LEG",
            "patch" => "PATCH",
            _ => "ITEM",
        }
    }
}

/// Unified diff block for either a Python source file or a `*.tweaks.json` sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffBlock {
    pub file_name: String,
    pub diff: String,
    pub is_sidecar: bool,
    pub count: usize,
}

/// Routing diagnostic explaining whether a field rewrites Python source or falls back to sidecar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EditDiagnosticInfo {
    pub artist_id: String,
    pub field: String,
    pub mode: String,
    pub reason: String,
}

/// Snapshot of live editor state fetched from the loopback Python server.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct EditorSnapshot {
    pub session_id: String,
    pub revision: u64,
    pub artists: Vec<TrackedArtistInfo>,
    pub script_name: String,
    pub sidecar_name: String,
    pub pending_count: usize,
    pub can_undo: bool,
    pub external_change: bool,
    pub diffs: Vec<DiffBlock>,
    pub diagnostics: Vec<EditDiagnosticInfo>,
    pub spec_json: Option<String>,
}

/// Synchronous loopback-only HTTP/1.1 client for `_editor_server.py`.
#[derive(Clone)]
pub struct EditorClient {
    config: EditorConnectionConfig,
}

impl fmt::Debug for EditorClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EditorClient")
            .field("config", &self.config)
            .finish()
    }
}

impl EditorClient {
    pub fn new(config: EditorConnectionConfig) -> Self {
        Self { config }
    }

    pub fn fetch_state(&self) -> Result<EditorSnapshot, String> {
        let val = self.request("GET", "/api/state?include_spec=1", None)?;
        Ok(parse_snapshot(&val))
    }

    pub fn update_artist(&self, artist_id: &str, changes: Value) -> Result<EditorSnapshot, String> {
        let body = serde_json::json!({
            "artist_id": artist_id,
            "changes": changes,
            "include_spec": true,
        });
        let val = self.request("POST", "/api/update", Some(&body))?;
        Ok(parse_snapshot(&val))
    }

    pub fn save(&self, mode: &str) -> Result<(EditorSnapshot, String), String> {
        let body = serde_json::json!({
            "mode": mode,
            "include_spec": true,
        });
        let val = self.request("POST", "/api/save", Some(&body))?;
        let snap = parse_snapshot(&val);
        let mut names: Vec<String> = Vec::new();
        for key in ["saved_files", "sidecar_files"] {
            if let Some(arr) = val.get(key).and_then(Value::as_array) {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        names.push(s.to_string());
                    }
                }
            }
        }
        let msg = if names.is_empty() {
            "No changes to save".to_string()
        } else {
            format!("Saved {}", names.join(", "))
        };
        Ok((snap, msg))
    }

    pub fn undo(&self) -> Result<(EditorSnapshot, String), String> {
        let body = serde_json::json!({ "include_spec": true });
        let val = self.request("POST", "/api/undo", Some(&body))?;
        let snap = parse_snapshot(&val);
        let names: Vec<String> = val
            .get("restored_files")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(ToString::to_string)
                    .collect()
            })
            .unwrap_or_default();
        let msg = if names.is_empty() {
            "Undid last save".to_string()
        } else {
            format!("Restored {}", names.join(", "))
        };
        Ok((snap, msg))
    }

    pub fn reset(&self) -> Result<EditorSnapshot, String> {
        let body = serde_json::json!({ "include_spec": true });
        let val = self.request("POST", "/api/reset", Some(&body))?;
        Ok(parse_snapshot(&val))
    }

    pub fn shutdown(&self) {
        let body = serde_json::json!({});
        let _ = self.request_with_timeout("POST", "/api/shutdown", Some(&body), SHUTDOWN_TIMEOUT);
    }

    fn request(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value, String> {
        self.request_with_timeout(method, path, body, TOTAL_REQUEST_TIMEOUT)
    }

    fn request_with_timeout(
        &self,
        method: &str,
        path: &str,
        body: Option<&Value>,
        total_timeout: Duration,
    ) -> Result<Value, String> {
        let deadline = Instant::now() + total_timeout;
        let rem_connect = deadline
            .saturating_duration_since(Instant::now())
            .min(CONNECT_TIMEOUT);
        if rem_connect.is_zero() {
            return Err("Editor server request timed out before connect".to_string());
        }
        let addr: SocketAddr = ([127, 0, 0, 1], self.config.port).into();
        let mut stream = TcpStream::connect_timeout(&addr, rem_connect)
            .map_err(|e| format!("Editor server connect failed: {e}"))?;

        let rem_write = deadline.saturating_duration_since(Instant::now());
        if rem_write.is_zero() {
            return Err("Editor server request timed out before write".to_string());
        }
        stream
            .set_write_timeout(Some(rem_write))
            .map_err(|e| format!("Failed to set socket write timeout: {e}"))?;
        stream
            .set_read_timeout(Some(rem_write))
            .map_err(|e| format!("Failed to set socket read timeout: {e}"))?;

        let body_bytes = match body {
            Some(v) => serde_json::to_vec(v).map_err(|e| format!("JSON encode error: {e}"))?,
            None => Vec::new(),
        };
        let origin = format!("http://127.0.0.1:{}", self.config.port);
        let header = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: {origin}\r\nX-Plotato-Token: {tok}\r\nContent-Type: application/json\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n",
            port = self.config.port,
            tok = self.config.token,
            len = body_bytes.len(),
        );
        let mut req_buf = header.into_bytes();
        req_buf.extend_from_slice(&body_bytes);
        stream
            .write_all(&req_buf)
            .and_then(|()| stream.flush())
            .map_err(|e| format!("Editor server write failed: {e}"))?;

        let mut raw = Vec::new();
        let mut chunk = [0u8; 4096];
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err("Editor server read timed out".to_string());
            }
            stream
                .set_read_timeout(Some(rem))
                .map_err(|e| format!("Failed to update socket read timeout: {e}"))?;
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => raw.extend_from_slice(&chunk[..n]),
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("Editor server read failed: {e}")),
            }
        }
        parse_http_json_response(&raw)
    }
}

pub(crate) fn parse_http_json_response(raw: &[u8]) -> Result<Value, String> {
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or_else(|| "Malformed HTTP response from editor server".to_string())?;
    let head = std::str::from_utf8(&raw[..sep])
        .map_err(|e| format!("Invalid UTF-8 in HTTP headers: {e}"))?;
    let body = &raw[sep + 4..];

    let status_line = head.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);

    let parsed: Value = serde_json::from_slice(body)
        .map_err(|e| format!("Invalid JSON response (HTTP {status_code}): {e}"))?;
    if !(200..300).contains(&status_code) {
        let msg = parsed
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("Request rejected");
        return Err(format!("HTTP {status_code}: {msg}"));
    }
    Ok(parsed)
}

fn parse_pair(val: Option<&Value>) -> Option<(f64, f64)> {
    let arr = val?.as_array()?;
    if arr.len() < 2 {
        return None;
    }
    Some((arr[0].as_f64()?, arr[1].as_f64()?))
}

pub(crate) fn parse_snapshot(val: &Value) -> EditorSnapshot {
    let dirty_map = val.get("dirty_changes").and_then(Value::as_object);
    let pending_count: usize = dirty_map
        .map(|m| {
            m.values()
                .filter_map(Value::as_object)
                .map(serde_json::Map::len)
                .sum()
        })
        .unwrap_or(0);

    let mut artists = Vec::new();
    if let Some(arr) = val.get("artists").and_then(Value::as_array) {
        for item in arr {
            let Some(artist_id) = item.get("artist_id").and_then(Value::as_str) else {
                continue;
            };
            let props = item.get("props").and_then(Value::as_object);
            let geom = item.get("geometry").and_then(Value::as_object);
            let prov = item.get("provenance").and_then(Value::as_object);
            let rect = geom
                .and_then(|g| g.get("rect"))
                .and_then(Value::as_object)
                .and_then(|r| {
                    Some(EditRect {
                        x: r.get("x")?.as_f64()?,
                        y: r.get("y")?.as_f64()?,
                        width: r.get("width")?.as_f64()?,
                        height: r.get("height")?.as_f64()?,
                    })
                });
            let target_pt = geom.and_then(|g| {
                Some((
                    g.get("target_x_pt")?.as_f64()?,
                    g.get("target_y_pt")?.as_f64()?,
                ))
            });
            let is_dirty = dirty_map
                .and_then(|m| m.get(artist_id))
                .and_then(Value::as_object)
                .is_some_and(|ch| !ch.is_empty());

            artists.push(TrackedArtistInfo {
                artist_id: artist_id.to_string(),
                kind: item
                    .get("kind")
                    .and_then(Value::as_str)
                    .unwrap_or("text")
                    .to_string(),
                axes_id: item
                    .get("axes_id")
                    .and_then(Value::as_u64)
                    .map(|v| v as usize),
                call_method: item
                    .get("call_method")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                source_file: prov
                    .and_then(|p| p.get("file_name"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string),
                source_line: prov
                    .and_then(|p| p.get("lineno"))
                    .and_then(Value::as_u64)
                    .map(|v| v as usize),
                text: props
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                x: props.and_then(|p| p.get("x")).and_then(Value::as_f64),
                y: props.and_then(|p| p.get("y")).and_then(Value::as_f64),
                xytext: parse_pair(props.and_then(|p| p.get("xytext"))),
                xlim: parse_pair(props.and_then(|p| p.get("xlim"))),
                ylim: parse_pair(props.and_then(|p| p.get("ylim"))),
                fontsize: props
                    .and_then(|p| p.get("fontsize"))
                    .and_then(Value::as_f64),
                color: props
                    .and_then(|p| p.get("color"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                ha: props
                    .and_then(|p| p.get("ha"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                va: props
                    .and_then(|p| p.get("va"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                loc: props
                    .and_then(|p| p.get("loc"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                coord_space: geom
                    .and_then(|g| g.get("coord_space"))
                    .and_then(Value::as_str)
                    .or_else(|| {
                        props
                            .and_then(|p| p.get("coord_space"))
                            .and_then(Value::as_str)
                    })
                    .unwrap_or("data")
                    .to_string(),
                draggable: geom
                    .and_then(|g| g.get("draggable"))
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
                drag_axis: geom
                    .and_then(|g| g.get("drag_axis"))
                    .and_then(Value::as_str)
                    .map(ToString::to_string),
                x_pt: geom
                    .and_then(|g| g.get("x_pt"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                y_pt: geom
                    .and_then(|g| g.get("y_pt"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                target_pt,
                rect,
                is_dirty,
            });
        }
    }

    let mut diffs = Vec::new();
    let mut diagnostics = Vec::new();
    if let Some(prev) = val.get("preview").and_then(Value::as_object) {
        if let Some(src_arr) = prev.get("source_diffs").and_then(Value::as_array) {
            for sf in src_arr {
                if let (Some(name), Some(diff)) = (
                    sf.get("name").and_then(Value::as_str),
                    sf.get("diff").and_then(Value::as_str),
                ) && !diff.is_empty()
                {
                    diffs.push(DiffBlock {
                        file_name: name.to_string(),
                        diff: diff.to_string(),
                        is_sidecar: false,
                        count: sf.get("applied_count").and_then(Value::as_u64).unwrap_or(1)
                            as usize,
                    });
                }
            }
        }
        if let Some(sc) = prev.get("sidecar").and_then(Value::as_object)
            && let (Some(name), Some(diff)) = (
                sc.get("name").and_then(Value::as_str),
                sc.get("diff").and_then(Value::as_str),
            )
            && !diff.is_empty()
        {
            diffs.push(DiffBlock {
                file_name: name.to_string(),
                diff: diff.to_string(),
                is_sidecar: true,
                count: sc.get("count").and_then(Value::as_u64).unwrap_or(1) as usize,
            });
        }
        if let Some(diag_arr) = prev.get("diagnostics").and_then(Value::as_array) {
            for d in diag_arr {
                if let (Some(aid), Some(field), Some(mode), Some(reason)) = (
                    d.get("artist_id").and_then(Value::as_str),
                    d.get("field").and_then(Value::as_str),
                    d.get("mode").and_then(Value::as_str),
                    d.get("reason").and_then(Value::as_str),
                ) {
                    diagnostics.push(EditDiagnosticInfo {
                        artist_id: aid.to_string(),
                        field: field.to_string(),
                        mode: mode.to_string(),
                        reason: reason.to_string(),
                    });
                }
            }
        }
    }

    EditorSnapshot {
        session_id: val
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        revision: val.get("revision").and_then(Value::as_u64).unwrap_or(0),
        artists,
        script_name: val
            .get("script_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        sidecar_name: val
            .get("sidecar_name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        pending_count,
        can_undo: val
            .get("can_undo")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        external_change: val
            .get("external_change")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        diffs,
        diagnostics,
        spec_json: val
            .get("spec_json")
            .and_then(Value::as_str)
            .map(ToString::to_string),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn loopback_client_sends_token_and_roundtrips_update_save_and_403() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind loopback");
        let port = listener.local_addr().expect("local addr").port();

        let server = std::thread::spawn(move || {
            for expected_idx in 0..3 {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut raw = Vec::new();
                let mut chunk = [0u8; 2048];
                loop {
                    let n = stream.read(&mut chunk).expect("read req");
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&chunk[..n]);
                    if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..sep]);
                        let cl: usize = head
                            .lines()
                            .find_map(|l| {
                                l.to_ascii_lowercase()
                                    .strip_prefix("content-length:")
                                    .and_then(|v| v.trim().parse().ok())
                            })
                            .unwrap_or(0);
                        if raw.len() >= sep + 4 + cl {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&raw).to_string();
                let tok_ok = req.contains("X-Plotato-Token: secret-tok");
                let (status, body) = if !tok_ok {
                    (
                        "403 Forbidden",
                        serde_json::json!({"error": "Invalid token"}),
                    )
                } else if expected_idx == 0 {
                    (
                        "200 OK",
                        serde_json::json!({
                            "script_name": "loopback_demo.py",
                            "can_undo": false,
                            "dirty_changes": {},
                            "artists": [],
                            "preview": { "source_diffs": [], "diagnostics": [] }
                        }),
                    )
                } else {
                    assert!(req.contains("\"include_spec\":true"));
                    (
                        "200 OK",
                        serde_json::json!({
                            "script_name": "loopback_demo.py",
                            "can_undo": true,
                            "saved_files": ["loopback_demo.py"],
                            "dirty_changes": { "ax0_text_0": { "fontsize": 12.0 } },
                            "artists": [],
                            "preview": { "source_diffs": [], "diagnostics": [] }
                        }),
                    )
                };
                let body_s = body.to_string();
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body_s}",
                    body_s.len()
                );
                stream.write_all(resp.as_bytes()).expect("write resp");
            }
        });

        let ok_client = EditorClient::new(EditorConnectionConfig {
            port,
            token: "secret-tok".to_string(),
        });
        let snap = ok_client.fetch_state().expect("fetch_state");
        assert_eq!(snap.script_name, "loopback_demo.py");

        let (saved_snap, msg) = ok_client.save("code").expect("save");
        assert!(saved_snap.can_undo);
        assert!(msg.contains("loopback_demo.py"));

        let bad_client = EditorClient::new(EditorConnectionConfig {
            port,
            token: "wrong-tok".to_string(),
        });
        let err = bad_client.fetch_state().expect_err("wrong token must fail");
        assert!(err.contains("403"));

        server.join().expect("server thread");
    }

    #[test]
    fn debug_impls_redact_editor_token() {
        let cfg = EditorConnectionConfig {
            port: 43210,
            token: "super-secret-bearer-token".to_string(),
        };
        let cfg_dbg = format!("{cfg:?}");
        assert!(!cfg_dbg.contains("super-secret-bearer-token"));
        assert!(cfg_dbg.contains("[REDACTED]"));

        let client = EditorClient::new(cfg);
        let cli_dbg = format!("{client:?}");
        assert!(!cli_dbg.contains("super-secret-bearer-token"));
        assert!(cli_dbg.contains("[REDACTED]"));
    }
}
