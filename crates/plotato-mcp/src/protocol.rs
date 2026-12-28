use std::io::{self, BufRead, Write};

use serde_json::{Map, Value, json};

use crate::cache::FigureCache;
use crate::cli::ServerConfig;
use crate::tools::{ToolError, call_tool, tool_definitions, tool_definitions_compact};

/// Supported MCP protocol versions, newest preferred first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

/// Stateful zero-Python native Rust MCP JSON-RPC 2.0 server.
#[derive(Debug)]
pub struct McpServer {
    config: ServerConfig,
    protocol_version: Option<String>,
    cache: FigureCache,
}

impl McpServer {
    /// Construct a new [`McpServer`] with the supplied [`ServerConfig`].
    pub fn new(config: ServerConfig) -> Self {
        let cap = config.max_figures;
        Self {
            config,
            protocol_version: None,
            cache: FigureCache::new(cap),
        }
    }

    /// Borrow the active server configuration.
    pub fn config(&self) -> &ServerConfig {
        &self.config
    }

    /// Return the negotiated MCP protocol version, if `initialize` has completed.
    pub fn protocol_version(&self) -> Option<&str> {
        self.protocol_version.as_deref()
    }

    /// Return the number of currently cached figures.
    pub fn cached_figure_count(&self) -> usize {
        self.cache.len()
    }

    /// Parse and dispatch a raw JSON text frame, returning `None` for notifications or empty frames.
    pub fn handle_json_str(&mut self, raw: &str) -> Option<Value> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        match serde_json::from_str::<Value>(trimmed) {
            Ok(payload) => self.handle_payload(&payload),
            Err(err) => Some(jsonrpc_error(
                Value::Null,
                -32700,
                format!("Parse error: {err}"),
            )),
        }
    }

    /// Dispatch an already-decoded JSON-RPC 2.0 value (single request or batch array).
    pub fn handle_payload(&mut self, payload: &Value) -> Option<Value> {
        if let Value::Array(items) = payload {
            if items.is_empty() {
                return Some(jsonrpc_error(
                    Value::Null,
                    -32600,
                    "Invalid Request: empty JSON-RPC batch array.",
                ));
            }
            if self.protocol_version.as_deref() == Some("2025-06-18") {
                return Some(jsonrpc_error(
                    Value::Null,
                    -32600,
                    "Invalid Request: JSON-RPC batching is not supported in MCP protocol version 2025-06-18.",
                ));
            }
            let mut replies = Vec::with_capacity(items.len());
            for item in items {
                if let Some(reply) = self.handle_request(item) {
                    replies.push(reply);
                }
            }
            return if replies.is_empty() {
                None
            } else {
                Some(Value::Array(replies))
            };
        }
        self.handle_request(payload)
    }

    /// Dispatch a single JSON-RPC 2.0 request object, returning `None` for valid notifications.
    pub fn handle_request(&mut self, request: &Value) -> Option<Value> {
        let Some(obj) = request.as_object() else {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "Invalid JSON-RPC 2.0 request: expected JSON object.",
            ));
        };

        if obj.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(jsonrpc_error(
                Value::Null,
                -32600,
                "Invalid JSON-RPC 2.0 request: missing or unsupported jsonrpc version.",
            ));
        }

        let (has_id, req_id) = if let Some(raw_id) = obj.get("id") {
            if !is_valid_jsonrpc_id(raw_id) {
                return Some(jsonrpc_error(
                    Value::Null,
                    -32600,
                    "Invalid Request: id must be a string, number, or null.",
                ));
            }
            (true, raw_id.clone())
        } else {
            (false, Value::Null)
        };

        let Some(method) = obj.get("method").and_then(Value::as_str) else {
            return Some(jsonrpc_error(
                if has_id { req_id } else { Value::Null },
                -32600,
                "Invalid Request: method must be a non-empty string.",
            ));
        };
        if method.is_empty() {
            return Some(jsonrpc_error(
                if has_id { req_id } else { Value::Null },
                -32600,
                "Invalid Request: method must be a non-empty string.",
            ));
        }

        // Strict params envelope validation:
        // - For `tools/call`: params MUST be a JSON object.
        // - For `initialize`, `ping`, `tools/list`, and notifications: params may be omitted,
        //   null, or a JSON object.
        let params_opt = obj.get("params");
        if method == "tools/call" && has_id {
            if !matches!(params_opt, Some(Value::Object(_))) {
                return Some(jsonrpc_error(
                    req_id,
                    -32602,
                    "Invalid params: tools/call requires params to be a JSON object.",
                ));
            }
        } else if let Some(p) = params_opt
            && !matches!(p, Value::Null | Value::Object(_))
        {
            return Some(jsonrpc_error(
                if has_id { req_id } else { Value::Null },
                if has_id { -32602 } else { -32600 },
                "Invalid params: params must be a JSON object or null when provided.",
            ));
        }

        // Valid JSON-RPC notifications (no `id` key) must NOT emit a response.
        if !has_id {
            return None;
        }

        let params_obj: Option<&Map<String, Value>> = params_opt.and_then(Value::as_object);

        match method {
            "initialize" => {
                let requested = params_obj
                    .and_then(|m| m.get("protocolVersion"))
                    .and_then(Value::as_str);
                let negotiated = match requested {
                    Some(v) if SUPPORTED_PROTOCOL_VERSIONS.contains(&v) => v,
                    _ => SUPPORTED_PROTOCOL_VERSIONS[0],
                };
                self.protocol_version = Some(negotiated.to_string());
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": negotiated,
                        "capabilities": {
                            "tools": {}
                        },
                        "serverInfo": {
                            "name": "plotato-mcp",
                            "version": env!("CARGO_PKG_VERSION")
                        },
                        "instructions": if self.config.compact_tools {
                            "Compact 3-tool mode: use plotato_schema (with optional lang) to discover FigureSpec/grammar/layer/control/display_list fields, plotato_exec to render spec/grammar/display_list/compose or apply incremental RFC 6902 patch ops to a cached figure_id, and plotato_inspect for concise layout + publication/CVD QA."
                        } else {
                            "Use plotato_schema (with optional lang) or list_journal_presets to inspect FigureSpec 1.0 fields, layers, controls, display lists, geo projections, grammar specs, palettes, and QA rules; plotato_exec to render spec/grammar/display_list/compose or incrementally patch a cached figure_id; plotato_inspect or check_figure_qa for publication QA and CVD checks; and plotato_render/plotato_compose/plotato_render_grammar for dedicated workflows."
                        }
                    }
                }))
            }
            "ping" => Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {}
            })),
            "tools/list" => Some(json!({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": if self.config.compact_tools {
                        tool_definitions_compact()
                    } else {
                        tool_definitions()
                    }
                }
            })),
            "tools/call" => {
                let Some(p) = params_obj else {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "Invalid params: tools/call requires params to be a JSON object.",
                    ));
                };
                let Some(tool_name) = p.get("name").and_then(Value::as_str) else {
                    return Some(jsonrpc_error(
                        req_id,
                        -32602,
                        "Invalid params: tools/call requires params.name string.",
                    ));
                };
                let empty_args = Map::new();
                let tool_args = match p.get("arguments") {
                    None | Some(Value::Null) => &empty_args,
                    Some(Value::Object(m)) => m,
                    Some(_) => {
                        return Some(jsonrpc_error(
                            req_id,
                            -32602,
                            "Invalid params: tools/call params.arguments must be a JSON object.",
                        ));
                    }
                };

                match call_tool(
                    tool_name,
                    tool_args,
                    &mut self.cache,
                    self.config.allow_output_dir.as_deref(),
                ) {
                    Ok(output) => Some(json!({
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": output.content,
                            "isError": false
                        }
                    })),
                    Err(ToolError::UnknownTool(msg)) => Some(jsonrpc_error(req_id, -32602, msg)),
                    Err(ToolError::Execution {
                        error_type,
                        message,
                    }) => {
                        let err_text = serde_json::to_string(&json!({
                            "error": message,
                            "error_type": error_type
                        }))
                        .unwrap_or_else(|_| "{\"error\":\"internal error\"}".to_string());
                        Some(json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": {
                                "content": [{"type": "text", "text": err_text}],
                                "isError": true
                            }
                        }))
                    }
                }
            }
            other => Some(jsonrpc_error(
                req_id,
                -32601,
                format!("Method not found: {other:?}"),
            )),
        }
    }
}

fn is_valid_jsonrpc_id(v: &Value) -> bool {
    matches!(v, Value::String(_) | Value::Number(_) | Value::Null)
}

fn jsonrpc_error(id: Value, code: i64, message: impl Into<String>) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message.into()
        }
    })
}

/// Classification of a single streamed line with respect to LSP/MCP `Content-Length` framing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FramingHeaderKind {
    None,
    ContentType,
    ContentLength(usize),
    InvalidContentLength,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HeaderScanPhase {
    LeadingWs,
    Name,
    AfterNameWs,
    ClLeadingWs,
    ClDigits,
    ClTrailingWs,
    ContentTypeValue,
    NotFramingHeader,
    InvalidContentLength,
}

/// O(1)-memory streaming parser for `Content-Length` / `Content-Type` framing header lines.
///
/// Used identically for both normal and oversized lines so whitespace before/after `:` and
/// `Content-Length` values are parsed with the exact same rules regardless of line length.
struct HeaderLineScanner {
    phase: HeaderScanPhase,
    name_buf: [u8; 16],
    name_len: usize,
    cl_val: usize,
    is_blank: bool,
}

impl HeaderLineScanner {
    fn new() -> Self {
        Self {
            phase: HeaderScanPhase::LeadingWs,
            name_buf: [0u8; 16],
            name_len: 0,
            cl_val: 0,
            is_blank: true,
        }
    }

    #[inline]
    fn is_horizontal_ws(b: u8) -> bool {
        b == b' ' || b == b'\t'
    }

    fn feed(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if !b.is_ascii_whitespace() {
                self.is_blank = false;
            }
            match self.phase {
                HeaderScanPhase::LeadingWs => {
                    if b.is_ascii_whitespace() {
                        continue;
                    }
                    if b.is_ascii_alphabetic() || b == b'-' {
                        self.name_buf[0] = b.to_ascii_lowercase();
                        self.name_len = 1;
                        self.phase = HeaderScanPhase::Name;
                    } else {
                        self.phase = HeaderScanPhase::NotFramingHeader;
                    }
                }
                HeaderScanPhase::Name => {
                    if b == b':' {
                        self.phase = match &self.name_buf[..self.name_len] {
                            b"content-length" => HeaderScanPhase::ClLeadingWs,
                            b"content-type" => HeaderScanPhase::ContentTypeValue,
                            _ => HeaderScanPhase::NotFramingHeader,
                        };
                    } else if Self::is_horizontal_ws(b) {
                        if matches!(
                            &self.name_buf[..self.name_len],
                            b"content-length" | b"content-type"
                        ) {
                            self.phase = HeaderScanPhase::AfterNameWs;
                        } else {
                            self.phase = HeaderScanPhase::NotFramingHeader;
                        }
                    } else if (b.is_ascii_alphabetic() || b == b'-') && self.name_len < 16 {
                        self.name_buf[self.name_len] = b.to_ascii_lowercase();
                        self.name_len += 1;
                    } else {
                        self.phase = HeaderScanPhase::NotFramingHeader;
                    }
                }
                HeaderScanPhase::AfterNameWs => {
                    if Self::is_horizontal_ws(b) {
                        continue;
                    }
                    if b == b':' {
                        self.phase = match &self.name_buf[..self.name_len] {
                            b"content-length" => HeaderScanPhase::ClLeadingWs,
                            b"content-type" => HeaderScanPhase::ContentTypeValue,
                            _ => HeaderScanPhase::NotFramingHeader,
                        };
                    } else {
                        self.phase = HeaderScanPhase::NotFramingHeader;
                    }
                }
                HeaderScanPhase::ClLeadingWs => {
                    if b.is_ascii_whitespace() {
                        continue;
                    }
                    if b.is_ascii_digit() {
                        self.cl_val = (b - b'0') as usize;
                        self.phase = HeaderScanPhase::ClDigits;
                    } else {
                        self.phase = HeaderScanPhase::InvalidContentLength;
                    }
                }
                HeaderScanPhase::ClDigits => {
                    if b.is_ascii_digit() {
                        match self
                            .cl_val
                            .checked_mul(10)
                            .and_then(|v| v.checked_add((b - b'0') as usize))
                        {
                            Some(v) => self.cl_val = v,
                            None => self.phase = HeaderScanPhase::InvalidContentLength,
                        }
                    } else if b.is_ascii_whitespace() {
                        self.phase = HeaderScanPhase::ClTrailingWs;
                    } else {
                        self.phase = HeaderScanPhase::InvalidContentLength;
                    }
                }
                HeaderScanPhase::ClTrailingWs => {
                    if !b.is_ascii_whitespace() {
                        self.phase = HeaderScanPhase::InvalidContentLength;
                    }
                }
                HeaderScanPhase::ContentTypeValue
                | HeaderScanPhase::NotFramingHeader
                | HeaderScanPhase::InvalidContentLength => {}
            }
        }
    }

    fn finish(self) -> (FramingHeaderKind, bool) {
        let kind = match self.phase {
            HeaderScanPhase::ClDigits | HeaderScanPhase::ClTrailingWs => {
                FramingHeaderKind::ContentLength(self.cl_val)
            }
            HeaderScanPhase::ClLeadingWs | HeaderScanPhase::InvalidContentLength => {
                FramingHeaderKind::InvalidContentLength
            }
            HeaderScanPhase::ContentTypeValue => FramingHeaderKind::ContentType,
            HeaderScanPhase::LeadingWs
            | HeaderScanPhase::Name
            | HeaderScanPhase::AfterNameWs
            | HeaderScanPhase::NotFramingHeader => FramingHeaderKind::None,
        };
        (kind, self.is_blank)
    }
}

enum BoundedLine {
    Eof,
    Line {
        bytes: Vec<u8>,
        header: FramingHeaderKind,
        is_blank: bool,
    },
    /// Line exceeded `max_bytes`; carries the O(1)-memory header classification so framing
    /// headers (even with arbitrary whitespace padding) are handled identically to normal lines.
    TooLong {
        header: FramingHeaderKind,
        is_blank: bool,
    },
}

/// Read one `\n`-terminated line without ever buffering more than `max_bytes` bytes in memory.
/// Runs [`HeaderLineScanner`] across every byte (even when exceeding `max_bytes`) so oversized
/// `Content-Length` and `Content-Type` headers are classified consistently with normal lines.
fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<BoundedLine> {
    let mut buf = Vec::new();
    let mut scanner = HeaderLineScanner::new();
    let mut exceeded = false;

    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            let (header, is_blank) = scanner.finish();
            return if exceeded {
                Ok(BoundedLine::TooLong { header, is_blank })
            } else if buf.is_empty() {
                Ok(BoundedLine::Eof)
            } else {
                Ok(BoundedLine::Line {
                    bytes: buf,
                    header,
                    is_blank,
                })
            };
        }

        if let Some(nl_pos) = available.iter().position(|&b| b == b'\n') {
            let chunk = &available[..=nl_pos];
            scanner.feed(chunk);
            if !exceeded {
                if buf.len() + chunk.len() > max_bytes {
                    exceeded = true;
                    buf.clear();
                } else {
                    buf.extend_from_slice(chunk);
                }
            }
            let consume_len = nl_pos + 1;
            reader.consume(consume_len);
            let (header, is_blank) = scanner.finish();
            return if exceeded {
                Ok(BoundedLine::TooLong { header, is_blank })
            } else {
                Ok(BoundedLine::Line {
                    bytes: buf,
                    header,
                    is_blank,
                })
            };
        }

        let avail_len = available.len();
        scanner.feed(available);
        if !exceeded {
            if buf.len() + avail_len > max_bytes {
                exceeded = true;
                buf.clear();
            } else {
                buf.extend_from_slice(available);
            }
        }
        reader.consume(avail_len);
    }
}

fn apply_header_kind(
    kind: FramingHeaderKind,
    content_len: &mut Option<usize>,
    invalid_hdr: &mut bool,
) {
    match kind {
        FramingHeaderKind::ContentLength(n) => {
            if let Some(prev) = *content_len
                && prev != n
            {
                *invalid_hdr = true;
            } else {
                *content_len = Some(n);
            }
        }
        FramingHeaderKind::InvalidContentLength => {
            *invalid_hdr = true;
        }
        FramingHeaderKind::ContentType | FramingHeaderKind::None => {}
    }
}

/// Drain exact `count` bytes from `reader` without allocating a large buffer.
fn discard_exact<R: BufRead>(reader: &mut R, mut remaining: usize) -> io::Result<()> {
    while remaining > 0 {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(());
        }
        let take = available.len().min(remaining);
        reader.consume(take);
        remaining -= take;
    }
    Ok(())
}

fn write_framed_response<W: Write>(
    writer: &mut W,
    resp: &Value,
    content_length_framed: bool,
) -> io::Result<()> {
    let encoded = serde_json::to_string(resp).map_err(io::Error::other)?;
    if content_length_framed {
        write!(
            writer,
            "Content-Length: {}\r\n\r\n{}",
            encoded.len(),
            encoded
        )?;
    } else {
        writer.write_all(encoded.as_bytes())?;
        writer.write_all(b"\n")?;
    }
    writer.flush()
}

/// Handle a `Content-Length` / `Content-Type` framed header block (starting after its first
/// header line has already been read).
///
/// Returns `Ok(true)` if the stream remains synchronized for subsequent messages, or `Ok(false)`
/// if framing synchronization was lost / EOF reached and the server loop should exit cleanly.
fn handle_framed_message<R: BufRead, W: Write>(
    server: &mut McpServer,
    reader: &mut R,
    writer: &mut W,
    max_bytes: usize,
    first_header: FramingHeaderKind,
    first_oversized: bool,
) -> io::Result<bool> {
    let mut content_len: Option<usize> = None;
    let mut invalid_hdr = false;
    let mut oversized_hdr = first_oversized;

    apply_header_kind(first_header, &mut content_len, &mut invalid_hdr);

    // Drain remaining header lines until the blank separator line, tracking any valid
    // Content-Length even when an individual header line exceeds `max_bytes`.
    loop {
        match read_bounded_line(reader, max_bytes)? {
            BoundedLine::Eof => {
                let err = jsonrpc_error(
                    Value::Null,
                    -32600,
                    "Invalid framing: unexpected EOF inside Content-Length headers.",
                );
                write_framed_response(writer, &err, true)?;
                return Ok(false);
            }
            BoundedLine::TooLong { header, is_blank } => {
                oversized_hdr = true;
                if is_blank {
                    break;
                }
                apply_header_kind(header, &mut content_len, &mut invalid_hdr);
            }
            BoundedLine::Line {
                header, is_blank, ..
            } => {
                if is_blank {
                    break;
                }
                apply_header_kind(header, &mut content_len, &mut invalid_hdr);
            }
        }
    }

    let valid_len = content_len.filter(|_| !invalid_hdr);

    if oversized_hdr {
        let err = jsonrpc_error(
            Value::Null,
            -32600,
            format!("Header line exceeds maximum line size of {max_bytes} bytes."),
        );
        write_framed_response(writer, &err, true)?;
        return if let Some(len) = valid_len {
            // Body boundary is known unambiguously: drain it so pipelined or subsequent
            // requests on the same connection stay synchronized.
            discard_exact(reader, len)?;
            Ok(true)
        } else {
            // Body boundary is unknown or ambiguous: terminate cleanly so unconsumed body
            // bytes are never mis-dispatched as a separate newline JSON-RPC request.
            Ok(false)
        };
    }

    let Some(content_len) = valid_len else {
        let err = jsonrpc_error(
            Value::Null,
            -32600,
            "Invalid or missing Content-Length header.",
        );
        write_framed_response(writer, &err, true)?;
        return Ok(false);
    };

    if content_len > max_bytes {
        // Emit and flush the error immediately BEFORE draining so interactive clients
        // never block waiting for a reply, then drain the declared bytes so any
        // subsequent valid framed request stays synchronized.
        let err = jsonrpc_error(
            Value::Null,
            -32600,
            format!(
                "Content-Length payload ({content_len} bytes) exceeds maximum size of {max_bytes} bytes."
            ),
        );
        write_framed_response(writer, &err, true)?;
        discard_exact(reader, content_len)?;
        return Ok(true);
    }

    let mut body = vec![0u8; content_len];
    if let Err(e) = reader.read_exact(&mut body) {
        if e.kind() == io::ErrorKind::UnexpectedEof {
            let err = jsonrpc_error(
                Value::Null,
                -32700,
                "Parse error: truncated Content-Length frame at EOF.",
            );
            write_framed_response(writer, &err, true)?;
            return Ok(false);
        }
        return Err(e);
    }

    let resp = match std::str::from_utf8(&body) {
        Ok(body_str) => server.handle_json_str(body_str),
        Err(_) => Some(jsonrpc_error(
            Value::Null,
            -32700,
            "Parse error: framed payload is not valid UTF-8.",
        )),
    };
    if let Some(reply) = resp {
        write_framed_response(writer, &reply, true)?;
    }
    Ok(true)
}

/// Serve JSON-RPC 2.0 MCP requests over arbitrary `BufRead` / `Write` streams.
///
/// Supports both newline-delimited JSON-RPC (standard MCP stdio) and `Content-Length` framed
/// stdio messages, enforcing `server.config().max_line_bytes` strictly before allocating.
pub fn serve_io<R: BufRead, W: Write>(
    server: &mut McpServer,
    reader: &mut R,
    writer: &mut W,
) -> io::Result<()> {
    let max_bytes = server.config().max_line_bytes;

    loop {
        match read_bounded_line(reader, max_bytes)? {
            BoundedLine::Eof => break,
            BoundedLine::TooLong { header, .. } => {
                if header != FramingHeaderKind::None {
                    if !handle_framed_message(server, reader, writer, max_bytes, header, true)? {
                        break;
                    }
                } else {
                    let err = jsonrpc_error(
                        Value::Null,
                        -32600,
                        format!("Request exceeds maximum line size of {max_bytes} bytes."),
                    );
                    write_framed_response(writer, &err, false)?;
                }
            }
            BoundedLine::Line {
                bytes: raw_bytes,
                header,
                is_blank,
            } => {
                if is_blank {
                    continue;
                }

                if header != FramingHeaderKind::None {
                    if !handle_framed_message(server, reader, writer, max_bytes, header, false)? {
                        break;
                    }
                    continue;
                }

                let Ok(line) = std::str::from_utf8(&raw_bytes) else {
                    let err = jsonrpc_error(
                        Value::Null,
                        -32700,
                        "Parse error: input line is not valid UTF-8.",
                    );
                    write_framed_response(writer, &err, false)?;
                    continue;
                };

                if let Some(reply) = server.handle_json_str(line.trim()) {
                    write_framed_response(writer, &reply, false)?;
                }
            }
        }
    }

    Ok(())
}

/// Run the MCP server on process stdin/stdout.
pub fn serve_stdio(config: ServerConfig) -> io::Result<()> {
    let mut server = McpServer::new(config);
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = io::BufReader::new(stdin.lock());
    let mut writer = io::BufWriter::new(stdout.lock());
    serve_io(&mut server, &mut reader, &mut writer)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(line: &[u8]) -> (FramingHeaderKind, bool) {
        let mut s = HeaderLineScanner::new();
        // Feed in tiny chunks to exercise streaming state transitions across chunk boundaries.
        for chunk in line.chunks(7) {
            s.feed(chunk);
        }
        s.finish()
    }

    #[test]
    fn header_line_scanner_handles_arbitrary_padding_and_invalid_values() {
        assert_eq!(scan(b"   \t\r\n"), (FramingHeaderKind::None, true));
        assert_eq!(
            scan(b"Content-Length: 42\r\n"),
            (FramingHeaderKind::ContentLength(42), false)
        );
        let padded_before = format!(
            "{}Content-Length{}:{}42\r\n",
            " ".repeat(200),
            " ".repeat(120),
            " ".repeat(1500)
        );
        assert_eq!(
            scan(padded_before.as_bytes()),
            (FramingHeaderKind::ContentLength(42), false)
        );
        let padded_ct = format!(
            "{}CoNTenT-Type{}: application/json\r\n",
            "\t".repeat(100),
            " ".repeat(80)
        );
        assert_eq!(
            scan(padded_ct.as_bytes()),
            (FramingHeaderKind::ContentType, false)
        );
        assert_eq!(
            scan(b"Content-Length:   \r\n"),
            (FramingHeaderKind::InvalidContentLength, false)
        );
        assert_eq!(
            scan(b"Content-Length: -1\r\n"),
            (FramingHeaderKind::InvalidContentLength, false)
        );
        assert_eq!(
            scan(b"Content-Length: 12 34\r\n"),
            (FramingHeaderKind::InvalidContentLength, false)
        );
        assert_eq!(
            scan(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"ping\"}\n"),
            (FramingHeaderKind::None, false)
        );
    }
}
