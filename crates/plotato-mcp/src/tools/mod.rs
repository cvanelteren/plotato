mod compose;
mod definitions;
mod exec;
mod fast_patch;
mod grammar;
mod qa;
mod render;

pub use definitions::{tool_definitions, tool_definitions_compact};
pub use exec::apply_patch_to_spec;
pub use qa::inspect_spec_value;

use std::path::Path;

use serde_json::{Map, Value};

use crate::cache::FigureCache;
use compose::handle_compose;
use exec::handle_exec;
use grammar::handle_render_grammar;
use qa::{
    handle_check_figure_qa, handle_inspect, handle_list_journal_presets, handle_render_figure_svg,
    handle_validate_figure_spec,
};
use render::{handle_render, handle_schema};

/// Maximum UTF-8 byte length permitted for a single `FigureSpec` JSON string (20 MiB).
pub const MAX_SPEC_BYTES: usize = 20 * 1024 * 1024;

/// Maximum inline text payload size returned directly in JSON responses (8 MiB).
pub const MAX_INLINE_TEXT_BYTES: usize = 8 * 1024 * 1024;

/// Maximum PNG rasterization DPI accepted by `plotato_render` and `plotato_inspect`.
pub const MAX_DPI: f64 = 1200.0;

/// Default rasterization DPI.
pub const DEFAULT_DPI: f64 = 150.0;

/// Structured outcome of an MCP `tools/call` invocation.
#[derive(Debug, Clone)]
pub struct ToolOutput {
    pub content: Vec<Value>,
}

/// Error returned by tool dispatch.
#[derive(Debug, Clone)]
pub enum ToolError {
    /// Unknown tool name (mapped to JSON-RPC `-32602`).
    UnknownTool(String),
    /// Validation or runtime execution error (mapped to MCP `isError: true`).
    Execution {
        error_type: &'static str,
        message: String,
    },
}

impl ToolError {
    pub fn validation(msg: impl Into<String>) -> Self {
        Self::Execution {
            error_type: "ValidationError",
            message: msg.into(),
        }
    }

    pub fn not_found(msg: impl Into<String>) -> Self {
        Self::Execution {
            error_type: "NotFoundError",
            message: msg.into(),
        }
    }

    pub fn permission(msg: impl Into<String>) -> Self {
        Self::Execution {
            error_type: "PermissionError",
            message: msg.into(),
        }
    }

    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Execution {
            error_type: "RenderError",
            message: msg.into(),
        }
    }
}

/// Dispatch one MCP tool invocation against the server's figure cache and output sandbox.
pub fn call_tool(
    name: &str,
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    match name {
        "plotato_schema" => handle_schema(args),
        "plotato_exec" => handle_exec(args, cache, allow_output_dir),
        "plotato_render" => handle_render(args, cache, allow_output_dir),
        "plotato_compose" => handle_compose(args, cache, allow_output_dir),
        "plotato_inspect" => handle_inspect(args, cache),
        "validate_figure_spec" => handle_validate_figure_spec(args),
        "check_figure_qa" => handle_check_figure_qa(args, cache),
        "render_figure_svg" => handle_render_figure_svg(args, cache, allow_output_dir),
        "list_journal_presets" => handle_list_journal_presets(args),
        "plotato_render_grammar" => handle_render_grammar(args, cache, allow_output_dir),
        other => Err(ToolError::UnknownTool(format!("Unknown tool: {other:?}"))),
    }
}

// ---------------------------------------------------------------------------
// Strict argument validation helpers
// ---------------------------------------------------------------------------

pub(super) fn reject_unknown_keys(
    args: &Map<String, Value>,
    allowed: &[&str],
    tool: &str,
) -> Result<(), ToolError> {
    let mut extra: Vec<&str> = args
        .keys()
        .map(String::as_str)
        .filter(|k| !allowed.contains(k))
        .collect();
    if !extra.is_empty() {
        extra.sort_unstable();
        return Err(ToolError::validation(format!(
            "Unexpected argument(s) for {tool}: {}",
            extra.join(", ")
        )));
    }
    Ok(())
}

pub(super) fn require_bool_default(
    args: &Map<String, Value>,
    key: &str,
    default: bool,
) -> Result<bool, ToolError> {
    match args.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be a boolean, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn require_optional_str<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be a string or null, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn require_f64_default(
    args: &Map<String, Value>,
    key: &str,
    default: f64,
) -> Result<f64, ToolError> {
    match args.get(key) {
        None => Ok(default),
        Some(Value::Number(n)) => {
            let v = n
                .as_f64()
                .ok_or_else(|| ToolError::validation(format!("{key} must be a finite number")))?;
            if !v.is_finite() {
                return Err(ToolError::validation(format!("{key} must be finite")));
            }
            Ok(v)
        }
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be a number, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn require_optional_f64(
    args: &Map<String, Value>,
    key: &str,
) -> Result<Option<f64>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_f64()
                .ok_or_else(|| ToolError::validation(format!("{key} must be a finite number")))?;
            if !v.is_finite() {
                return Err(ToolError::validation(format!("{key} must be finite")));
            }
            Ok(Some(v))
        }
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be a number or null, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn require_dpi(args: &Map<String, Value>) -> Result<f64, ToolError> {
    let dpi = require_f64_default(args, "dpi", DEFAULT_DPI)?;
    if !dpi.is_finite() || dpi <= 0.0 || dpi > MAX_DPI {
        return Err(ToolError::validation(format!(
            "dpi must be finite and in (0, {MAX_DPI}], got {dpi}"
        )));
    }
    Ok(dpi)
}

pub(super) fn require_usize_default(
    args: &Map<String, Value>,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, ToolError> {
    match args.get(key) {
        None => Ok(default),
        Some(Value::Number(n)) => {
            let Some(u) = n.as_u64() else {
                return Err(ToolError::validation(format!(
                    "{key} must be an integer in [{min}, {max}]"
                )));
            };
            let v = usize::try_from(u).map_err(|_| {
                ToolError::validation(format!("{key} must be an integer in [{min}, {max}]"))
            })?;
            if v < min || v > max {
                return Err(ToolError::validation(format!(
                    "{key} must be in [{min}, {max}], got {v}"
                )));
            }
            Ok(v)
        }
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be an integer in [{min}, {max}], got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}
