use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use plotato::Figure;
use plotato_core::{
    AbcConfig, AbcLocation, ComposeNode, ComposeOptions, FigureSpec, ShareMode, Side, compose_grid,
    compose_specs, figure_spec_json_schema, validate_figure_spec_json,
};
use plotato_grammar::{GrammarSpec, Table, compile_grammar};
use plotato_layout::{
    CheckOptions, DEFAULT_MIN_CONTRAST, DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_SERIES_CONTRAST,
    JournalQaSpec, check_figure_with, list_journal_qa_presets, resolve_journal_qa_spec,
    solve_layout,
};
use plotato_style::{Color, CvdType};
use serde_json::{Map, Value, json};

use crate::cache::FigureCache;
use crate::sandbox::write_sandboxed_file;
use crate::schema::{SCHEMA_TOPICS, query_schema};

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

/// Return MCP `tools/list` definitions for all 9 pure-Rust Plotato tools.
pub fn tool_definitions() -> Vec<Value> {
    let mut topic_enum: Vec<Value> = SCHEMA_TOPICS.iter().map(|t| json!(t)).collect();
    topic_enum.push(Value::Null);

    vec![
        json!({
            "name": "plotato_schema",
            "description": "Inspect Plotato's live FigureSpec 1.0 JSON schema, series/scale variants, built-in themes, publication journals, colormaps, curated Sanzo Wada/editorial/hypsometric palettes, Next-Gen Geo capabilities, declarative Arrow grammar, compose trees, datashade, streaming, WASM interactive export, CVD modes, and all 13 publication QA rules.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": ["string", "null"],
                        "enum": topic_enum,
                        "description": format!("Schema topic ({}). Defaults to 'overview'.", SCHEMA_TOPICS.join(", "))
                    },
                    "query": {
                        "type": ["string", "null"],
                        "description": "Keyword search across all schema topics, themes, journals, color cycles, and built-in colormaps."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 50,
                        "description": "Maximum number of colormap or search items returned."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "plotato_render",
            "description": "Render a declarative FigureSpec JSON (schema_version=1) or cached figure_id directly in native Rust (zero Python) to PNG (fast CPU), SVG, PDF, HTML, embeddable HTML fragment, Typst, or canonical JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {
                        "oneOf": [{"type": "object"}, {"type": "string"}],
                        "description": "Declarative FigureSpec JSON object or JSON string. Mutually exclusive with figure_id."
                    },
                    "figure_id": {
                        "type": "string",
                        "description": "Cached figure_id returned by an earlier plotato_render or plotato_compose call. Mutually exclusive with spec."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["png", "svg", "pdf", "html", "embed", "typst", "json"],
                        "default": "png",
                        "description": "Output format (default 'png')."
                    },
                    "dpi": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1200,
                        "default": 150.0,
                        "description": "Rasterization DPI in (0, 1200] (default 150.0)."
                    },
                    "transparent": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, render with a transparent figure background."
                    },
                    "output_path": {
                        "type": ["string", "null"],
                        "description": "Optional file path inside --allow-output-dir to write the rendered output atomically."
                    },
                    "return_content": {
                        "type": "boolean",
                        "default": true,
                        "description": "When false, omit inline base64/image/text payload and return metadata only."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "plotato_compose",
            "description": "Non-destructively compose cached figure_ids, inline FigureSpecs, and null spacers (1D list, 2D grid, or nested hstack/vstack tree) into a unified publication plate, cache it under a new figure_id, and render it.",
            "inputSchema": {
                "type": "object",
                "required": ["figures"],
                "properties": {
                    "figures": {
                        "description": "1D array of items (hstack), 2D array of rows (grid), or recursive tree object {hstack|vstack: [...], ratios?: [...]}. Items may be figure_id strings, inline FigureSpec objects, nested tree objects, or null (Spacer)."
                    },
                    "direction": {
                        "type": "string",
                        "enum": ["horizontal", "vertical"],
                        "default": "horizontal",
                        "description": "Stacking direction when figures is a 1D array."
                    },
                    "abc": {
                        "oneOf": [{"type": "string"}, {"type": "object"}, {"type": "null"}],
                        "description": "Automatic panel lettering style (e.g. '(a)', 'A.') or {style, loc}."
                    },
                    "suptitle": {
                        "type": ["string", "null"],
                        "description": "Optional super-title for the composed plate."
                    },
                    "collect_legends": {
                        "type": ["string", "null"],
                        "enum": ["top", "bottom", "left", "right", null],
                        "description": "Collect and deduplicate child legends into a single outer legend on this side."
                    },
                    "wspace_pt": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": "Horizontal spacing between subplot columns in points."
                    },
                    "hspace_pt": {
                        "type": ["number", "null"],
                        "minimum": 0,
                        "description": "Vertical spacing between subplot rows in points."
                    },
                    "width_ratios": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "exclusiveMinimum": 0},
                        "description": "Relative column width ratios."
                    },
                    "height_ratios": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "exclusiveMinimum": 0},
                        "description": "Relative row height ratios."
                    },
                    "size_in": {
                        "type": ["array", "null"],
                        "items": {"type": "number", "exclusiveMinimum": 0},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "Explicit composed figure dimensions [width_in, height_in]."
                    },
                    "share_x": {
                        "type": ["string", "null"],
                        "enum": ["none", "auto", "all", "row", "col", null]
                    },
                    "share_y": {
                        "type": ["string", "null"],
                        "enum": ["none", "auto", "all", "row", "col", null]
                    },
                    "format": {
                        "type": "string",
                        "enum": ["png", "svg", "pdf", "html", "embed", "typst", "json"],
                        "default": "png"
                    },
                    "dpi": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1200,
                        "default": 150.0
                    },
                    "transparent": {
                        "type": "boolean",
                        "default": false
                    },
                    "output_path": {
                        "type": ["string", "null"]
                    },
                    "return_content": {
                        "type": "boolean",
                        "default": true
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "plotato_inspect",
            "description": "Solve layout geometry and run all 13 pure-Rust publication QA & CVD accessibility rules on a cached figure_id or inline FigureSpec. Optionally renders a simulated CVD PNG preview.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "figure_id": {
                        "type": ["string", "null"],
                        "description": "Cached figure_id from plotato_render or plotato_compose. Mutually exclusive with spec."
                    },
                    "spec": {
                        "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                        "description": "Inline FigureSpec JSON object or string. Mutually exclusive with figure_id."
                    },
                    "cvd": {
                        "type": "boolean",
                        "default": true,
                        "description": "Run CVD palette separability and rainbow colormap checks (default true)."
                    },
                    "cvd_severity": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 1.0,
                        "description": "CVD simulation severity in [0.0, 1.0] (default 1.0)."
                    },
                    "journal": {
                        "type": ["string", "null"],
                        "description": "Optional target journal or page preset (nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu, a4, single_col, double_col)."
                    },
                    "custom_journal": {
                        "type": ["object", "null"],
                        "description": "Optional custom JournalQaSpec object ({name, col1_mm, col2_mm, col15_mm?, max_height_mm?, min_font_pt?, min_dpi?})."
                    },
                    "strict": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, warning-severity findings also fail ok."
                    },
                    "min_font_pt": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "maximum": 200,
                        "description": "Optional minimum readable font size in points (0, 200]."
                    },
                    "min_contrast": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 21.0,
                        "default": DEFAULT_MIN_CONTRAST,
                        "description": "Minimum WCAG 2.1 text contrast ratio (default 3.0)."
                    },
                    "min_series_contrast": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 21.0,
                        "default": DEFAULT_MIN_SERIES_CONTRAST,
                        "description": "Minimum WCAG 2.1 contrast ratio for series vs axes background (default 1.5)."
                    },
                    "min_cvd_delta_e": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 150,
                        "default": DEFAULT_MIN_CVD_DELTA_E,
                        "description": "Minimum CIEDE2000 delta-E between categorical colors under CVD (0, 150] (default 12.0)."
                    },
                    "simulate_cvd": {
                        "type": ["string", "null"],
                        "enum": ["protanopia", "deuteranopia", "tritanopia", "achromatopsia", null],
                        "description": "When set, renders and returns a simulated CVD PNG image block alongside lint diagnostics."
                    },
                    "dpi": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1200,
                        "default": 150.0,
                        "description": "DPI used when simulate_cvd renders a preview PNG (default 150.0)."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "validate_figure_spec",
            "description": "Validate a FigureSpec 1.0 JSON object or JSON string against Plotato's versioned schema, structural/data invariants, and canonical round-trip serialization.",
            "inputSchema": {
                "type": "object",
                "required": ["spec"],
                "properties": {
                    "spec": {
                        "oneOf": [{"type": "object"}, {"type": "string"}],
                        "description": "FigureSpec 1.0 JSON object or JSON string to validate."
                    },
                    "include_schema": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, include the formal JSON Schema (Draft 2020-12) for FigureSpec 1.0."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "check_figure_qa",
            "description": "Run Plotato's pure-Rust Publication QA engine on a FigureSpec 1.0 JSON or cached figure_id to check text/tick/legend/annotation overlaps, canvas clipping, minimum readable font sizes, WCAG 2.1 text and series contrast, CVD accessibility, and journal/page dimension presets.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "figure_id": {
                        "type": ["string", "null"],
                        "description": "Cached figure_id from plotato_render, render_figure_svg, or plotato_compose. Mutually exclusive with spec."
                    },
                    "spec": {
                        "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                        "description": "Inline FigureSpec 1.0 JSON object or string. Mutually exclusive with figure_id."
                    },
                    "journal": {
                        "type": ["string", "null"],
                        "description": "Optional target journal or page preset (nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu, a4, single_col, double_col)."
                    },
                    "custom_journal": {
                        "type": ["object", "null"],
                        "description": "Optional custom JournalQaSpec object ({name, col1_mm, col2_mm, col15_mm?, max_height_mm?, min_font_pt?, min_dpi?})."
                    },
                    "strict": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, warning-severity findings also cause ok=false."
                    },
                    "cvd": {
                        "type": "boolean",
                        "default": true,
                        "description": "Run CVD palette separability and rainbow colormap checks (default true)."
                    },
                    "cvd_severity": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 1.0
                    },
                    "min_font_pt": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "maximum": 200
                    },
                    "min_contrast": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 21.0,
                        "default": DEFAULT_MIN_CONTRAST
                    },
                    "min_series_contrast": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 21.0,
                        "default": DEFAULT_MIN_SERIES_CONTRAST
                    },
                    "min_cvd_delta_e": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 150,
                        "default": DEFAULT_MIN_CVD_DELTA_E
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "render_figure_svg",
            "description": "Render a FigureSpec 1.0 JSON or cached figure_id directly to publication vector SVG in pure Rust and cache the figure under figure_id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {
                        "oneOf": [{"type": "object"}, {"type": "string"}],
                        "description": "Declarative FigureSpec 1.0 JSON object or string. Mutually exclusive with figure_id."
                    },
                    "figure_id": {
                        "type": "string",
                        "description": "Cached figure_id. Mutually exclusive with spec."
                    },
                    "transparent": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, render with a transparent figure background."
                    },
                    "output_path": {
                        "type": ["string", "null"],
                        "description": "Optional file path inside --allow-output-dir to write the rendered SVG atomically."
                    },
                    "return_content": {
                        "type": "boolean",
                        "default": true,
                        "description": "When false, omit inline SVG text and return metadata only."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "list_journal_presets",
            "description": "List all built-in publication journal and page/column dimension presets (nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu, a4, single_col, double_col) or inspect a single preset by name.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": ["string", "null"],
                        "description": "Optional preset name or alias to inspect (e.g. 'nature', 'a4', 'single_col')."
                    }
                },
                "additionalProperties": false
            }
        }),
        json!({
            "name": "plotato_render_grammar",
            "description": "Compile a declarative Arrow-compatible GrammarSpec JSON (aes, layers, facet, scales, labels, theme) and inline column-oriented JSON table into a FigureSpec 1.0, render directly in native Rust to PNG, SVG, PDF, HTML, embeddable HTML, Typst, or canonical JSON, cache under figure_id, and optionally attach a publication QA summary.",
            "inputSchema": {
                "type": "object",
                "required": ["grammar"],
                "properties": {
                    "grammar": {
                        "oneOf": [{"type": "object"}, {"type": "string"}],
                        "description": "Declarative GrammarSpec JSON object or JSON string (aes, layers, facet, scales, labels, theme, optional inline data)."
                    },
                    "data": {
                        "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                        "description": "Inline column-oriented JSON table (e.g. {\"x\": [1, 2], \"y\": [3, 4], \"group\": [\"A\", \"B\"]}) or typed JsonColumn map. Optional when grammar.data is provided."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["png", "svg", "pdf", "html", "embed", "typst", "json"],
                        "default": "png",
                        "description": "Output format (default 'png')."
                    },
                    "dpi": {
                        "type": ["number", "null"],
                        "exclusiveMinimum": 0,
                        "maximum": 1200,
                        "default": 150.0,
                        "description": "Rasterization DPI in (0, 1200] (defaults to grammar.theme.dpi if set, else 150.0)."
                    },
                    "transparent": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, render with a transparent figure background."
                    },
                    "output_path": {
                        "type": ["string", "null"],
                        "description": "Optional file path inside --allow-output-dir to write the rendered output atomically."
                    },
                    "return_content": {
                        "type": "boolean",
                        "default": true,
                        "description": "When false, omit inline base64/image/text payload and return metadata only."
                    },
                    "check": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, run Plotato's pure-Rust publication QA engine on the compiled figure and attach a `qa` summary in the metadata."
                    },
                    "journal": {
                        "type": ["string", "null"],
                        "description": "Optional target journal or page preset for QA checking (nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu, a4, single_col, double_col)."
                    },
                    "strict": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true (with QA checking enabled), warning-severity findings also cause qa.ok=false."
                    },
                    "cvd": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include CVD accessibility checks when QA checking is enabled (default true)."
                    }
                },
                "additionalProperties": false
            }
        }),
    ]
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

fn reject_unknown_keys(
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

fn require_bool_default(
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

fn require_optional_str<'a>(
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

fn require_f64_default(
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

fn require_optional_f64(args: &Map<String, Value>, key: &str) -> Result<Option<f64>, ToolError> {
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

fn require_dpi(args: &Map<String, Value>) -> Result<f64, ToolError> {
    let dpi = require_f64_default(args, "dpi", DEFAULT_DPI)?;
    if !dpi.is_finite() || dpi <= 0.0 || dpi > MAX_DPI {
        return Err(ToolError::validation(format!(
            "dpi must be finite and in (0, {MAX_DPI}], got {dpi}"
        )));
    }
    Ok(dpi)
}

fn require_usize_default(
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

fn json_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    Png,
    Svg,
    Pdf,
    Html,
    Embed,
    Typst,
    Json,
}

impl OutputFormat {
    fn parse(args: &Map<String, Value>) -> Result<Self, ToolError> {
        let raw = match args.get("format") {
            None => "png",
            Some(Value::String(s)) => s.as_str(),
            Some(other) => {
                return Err(ToolError::validation(format!(
                    "format must be a string, got {}",
                    json_type_name(other)
                )));
            }
        };
        match raw.trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "svg" => Ok(Self::Svg),
            "pdf" => Ok(Self::Pdf),
            "html" => Ok(Self::Html),
            "embed" | "embed_html" => Ok(Self::Embed),
            "typst" | "typ" => Ok(Self::Typst),
            "json" => Ok(Self::Json),
            other => Err(ToolError::validation(format!(
                "Unsupported format {other:?}; expected one of: png, svg, pdf, html, embed, typst, json"
            ))),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Svg => "svg",
            Self::Pdf => "pdf",
            Self::Html => "html",
            Self::Embed => "embed",
            Self::Typst => "typst",
            Self::Json => "json",
        }
    }

    fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Svg => "image/svg+xml",
            Self::Pdf => "application/pdf",
            Self::Html | Self::Embed => "text/html",
            Self::Typst => "text/plain",
            Self::Json => "application/json",
        }
    }
}

fn parse_figure_spec_value(val: &Value) -> Result<FigureSpec, ToolError> {
    let spec = match val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "FigureSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            let decoded: Value = serde_json::from_str(s).map_err(|e| {
                ToolError::validation(format!("Invalid FigureSpec JSON string: {e}"))
            })?;
            if !decoded.is_object() {
                return Err(ToolError::validation(
                    "FigureSpec JSON must decode to a JSON object.",
                ));
            }
            serde_json::from_value::<FigureSpec>(decoded)
                .map_err(|e| ToolError::validation(format!("Invalid FigureSpec: {e}")))?
        }
        Value::Object(_) => {
            let serialized = serde_json::to_string(val).map_err(|e| {
                ToolError::validation(format!("Failed to serialize FigureSpec object: {e}"))
            })?;
            if serialized.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "FigureSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            serde_json::from_str::<FigureSpec>(&serialized)
                .map_err(|e| ToolError::validation(format!("Invalid FigureSpec: {e}")))?
        }
        other => {
            return Err(ToolError::validation(format!(
                "spec must be a JSON object or JSON string, got {}",
                json_type_name(other)
            )));
        }
    };
    spec.validate()
        .map_err(|e| ToolError::validation(format!("FigureSpec validation failed: {e}")))?;
    Ok(spec)
}

fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        Some((w, h))
    } else {
        None
    }
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn apply_transparent_background(spec: &mut FigureSpec) {
    let clear = Color::rgba(0.0, 0.0, 0.0, 0.0);
    spec.theme.figure_facecolor = clear;
    if let Some(ref mut ov) = spec.theme_override {
        ov.figure_facecolor = Some(clear);
    }
}

// ---------------------------------------------------------------------------
// Tool 1: plotato_schema
// ---------------------------------------------------------------------------

fn handle_schema(args: &Map<String, Value>) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(args, &["topic", "query", "limit"], "plotato_schema")?;
    let topic = require_optional_str(args, "topic")?;
    let query = require_optional_str(args, "query")?;
    let limit = require_usize_default(args, "limit", 50, 1, 200)?;

    let doc = query_schema(topic, query, limit).map_err(ToolError::validation)?;
    Ok(ToolOutput {
        content: vec![json!({
            "type": "text",
            "text": serde_json::to_string(&doc).unwrap_or_else(|_| "{}".to_string())
        })],
    })
}

// ---------------------------------------------------------------------------
// Shared render helper for plotato_render and plotato_compose
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn render_and_package(
    spec: &FigureSpec,
    figure_id: String,
    format: OutputFormat,
    dpi: f64,
    transparent: bool,
    output_path: Option<&str>,
    return_content: bool,
    allow_output_dir: Option<&Path>,
    extra_meta: Option<Map<String, Value>>,
) -> Result<ToolOutput, ToolError> {
    let t0 = Instant::now();

    let mut render_spec = spec.clone();
    if transparent {
        apply_transparent_background(&mut render_spec);
    }

    let layout =
        solve_layout(&render_spec).map_err(|e| ToolError::runtime(format!("Layout error: {e}")))?;
    let width_in = round3(layout.figure_width_pt / 72.0);
    let height_in = round3(layout.figure_height_pt / 72.0);

    let fig = Figure::from_spec(render_spec);

    enum RenderedPayload {
        Png {
            bytes: Vec<u8>,
            width_px: u32,
            height_px: u32,
        },
        Pdf(Vec<u8>),
        Text(String),
    }

    let payload = match format {
        OutputFormat::Png => {
            let bytes = fig
                .to_png_cpu(dpi)
                .map_err(|e| ToolError::runtime(format!("PNG render failed: {e}")))?;
            let (w_px, h_px) = png_dimensions(&bytes).unwrap_or((0, 0));
            RenderedPayload::Png {
                bytes,
                width_px: w_px,
                height_px: h_px,
            }
        }
        OutputFormat::Svg => {
            let svg = fig
                .to_svg()
                .map_err(|e| ToolError::runtime(format!("SVG render failed: {e}")))?;
            RenderedPayload::Text(svg)
        }
        OutputFormat::Pdf => {
            let pdf = fig
                .to_pdf()
                .map_err(|e| ToolError::runtime(format!("PDF render failed: {e}")))?;
            RenderedPayload::Pdf(pdf)
        }
        OutputFormat::Html => {
            let html = fig
                .to_html()
                .map_err(|e| ToolError::runtime(format!("HTML render failed: {e}")))?;
            RenderedPayload::Text(html)
        }
        OutputFormat::Embed => {
            let fc = if transparent {
                Some(Color::rgba(0.0, 0.0, 0.0, 0.0))
            } else {
                None
            };
            let embed = fig
                .to_embed_html_with_options(true, fc)
                .map_err(|e| ToolError::runtime(format!("Embed HTML render failed: {e}")))?;
            RenderedPayload::Text(embed)
        }
        OutputFormat::Typst => {
            let typst = fig
                .to_typst()
                .map_err(|e| ToolError::runtime(format!("Typst render failed: {e}")))?;
            RenderedPayload::Text(typst)
        }
        OutputFormat::Json => {
            let json_text = fig
                .to_json()
                .map_err(|e| ToolError::runtime(format!("JSON serialization failed: {e}")))?;
            RenderedPayload::Text(json_text)
        }
    };

    let raw_bytes: &[u8] = match &payload {
        RenderedPayload::Png { bytes, .. } | RenderedPayload::Pdf(bytes) => bytes.as_slice(),
        RenderedPayload::Text(s) => s.as_bytes(),
    };
    let byte_len = raw_bytes.len();

    let saved_path = if let Some(out_p) = output_path {
        let written = write_sandboxed_file(out_p, raw_bytes, allow_output_dir)
            .map_err(ToolError::permission)?;
        Some(written.to_string_lossy().into_owned())
    } else {
        None
    };

    let render_ms = round3(t0.elapsed().as_secs_f64() * 1000.0);

    let mut meta = Map::new();
    meta.insert("ok".to_string(), json!(true));
    meta.insert("figure_id".to_string(), json!(figure_id));
    meta.insert("format".to_string(), json!(format.as_str()));
    meta.insert("mime_type".to_string(), json!(format.mime_type()));
    meta.insert("width_in".to_string(), json!(width_in));
    meta.insert("height_in".to_string(), json!(height_in));
    meta.insert("dpi".to_string(), json!(dpi));
    meta.insert("transparent".to_string(), json!(transparent));
    meta.insert("bytes".to_string(), json!(byte_len));
    meta.insert("render_ms".to_string(), json!(render_ms));
    meta.insert("spec_version".to_string(), json!(spec.spec_version));
    meta.insert("schema_version".to_string(), json!(spec.schema_version));

    if let Some(p) = saved_path {
        meta.insert("output_path".to_string(), json!(p));
    }
    if let Some(extra) = extra_meta {
        for (k, v) in extra {
            meta.insert(k, v);
        }
    }

    let mut content = Vec::with_capacity(2);
    match payload {
        RenderedPayload::Png {
            bytes,
            width_px,
            height_px,
        } => {
            meta.insert("width_px".to_string(), json!(width_px));
            meta.insert("height_px".to_string(), json!(height_px));
            content.push(json!({
                "type": "text",
                "text": serde_json::to_string(&Value::Object(meta)).unwrap_or_else(|_| "{}".to_string())
            }));
            if return_content {
                content.push(json!({
                    "type": "image",
                    "data": BASE64_STD.encode(&bytes),
                    "mimeType": "image/png"
                }));
            }
        }
        RenderedPayload::Pdf(bytes) => {
            if return_content {
                if bytes.len() <= MAX_INLINE_TEXT_BYTES {
                    meta.insert("data_base64".to_string(), json!(BASE64_STD.encode(&bytes)));
                } else {
                    meta.insert("truncated".to_string(), json!(true));
                    meta.insert(
                        "truncation_note".to_string(),
                        json!(format!(
                            "PDF output ({} bytes) exceeded inline limit ({MAX_INLINE_TEXT_BYTES} bytes); pass output_path with --allow-output-dir to write full file.",
                            bytes.len()
                        )),
                    );
                }
            }
            content.push(json!({
                "type": "text",
                "text": serde_json::to_string(&Value::Object(meta)).unwrap_or_else(|_| "{}".to_string())
            }));
        }
        RenderedPayload::Text(text) => {
            if return_content {
                if text.len() <= MAX_INLINE_TEXT_BYTES {
                    meta.insert("text".to_string(), json!(text));
                } else {
                    // Truncate safely on a UTF-8 char boundary.
                    let mut end = MAX_INLINE_TEXT_BYTES;
                    while end > 0 && !text.is_char_boundary(end) {
                        end -= 1;
                    }
                    meta.insert("text".to_string(), json!(&text[..end]));
                    meta.insert("truncated".to_string(), json!(true));
                }
            }
            content.push(json!({
                "type": "text",
                "text": serde_json::to_string(&Value::Object(meta)).unwrap_or_else(|_| "{}".to_string())
            }));
        }
    }

    Ok(ToolOutput { content })
}

// ---------------------------------------------------------------------------
// Tool 2: plotato_render
// ---------------------------------------------------------------------------

fn handle_render(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "spec",
            "figure_id",
            "format",
            "dpi",
            "transparent",
            "output_path",
            "return_content",
        ],
        "plotato_render",
    )?;

    let spec_arg = args.get("spec").filter(|v| !v.is_null());
    let fig_id_arg = require_optional_str(args, "figure_id")?;

    if spec_arg.is_some() == fig_id_arg.is_some() {
        return Err(ToolError::validation(
            "Provide exactly one of `spec` or `figure_id`.",
        ));
    }

    let format = OutputFormat::parse(args)?;
    let dpi = require_dpi(args)?;
    let transparent = require_bool_default(args, "transparent", false)?;
    let output_path = require_optional_str(args, "output_path")?;
    let return_content = require_bool_default(args, "return_content", true)?;

    let (spec, figure_id, insert_on_success) = if let Some(raw_spec) = spec_arg {
        let parsed = parse_figure_spec_value(raw_spec)?;
        let provisional_id = cache.peek_next_id();
        (parsed, provisional_id, true)
    } else {
        let fid = fig_id_arg.expect("checked mutually exclusive");
        let cached = cache
            .peek(fid)
            .ok_or_else(|| ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}")))?
            .clone();
        (cached, fid.to_string(), false)
    };

    let output = render_and_package(
        &spec,
        figure_id.clone(),
        format,
        dpi,
        transparent,
        output_path,
        return_content,
        allow_output_dir,
        None,
    )?;

    // Defer cache mutation until rendering AND any sandboxed output_path write have succeeded,
    // so a failed write never evicts an existing valid handle or leaves an unreturned handle.
    if insert_on_success {
        let actual_id = cache.insert(spec);
        debug_assert_eq!(actual_id, figure_id);
    } else {
        cache.touch(&figure_id);
    }

    Ok(output)
}

// ---------------------------------------------------------------------------
// Tool 3: plotato_compose
// ---------------------------------------------------------------------------

fn parse_side(s: &str, field: &str) -> Result<Side, ToolError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "top" => Ok(Side::Top),
        "bottom" => Ok(Side::Bottom),
        "left" => Ok(Side::Left),
        "right" => Ok(Side::Right),
        other => Err(ToolError::validation(format!(
            "Invalid {field} {other:?}; expected 'top', 'bottom', 'left', or 'right'"
        ))),
    }
}

fn parse_share_mode(s: &str, field: &str) -> Result<ShareMode, ToolError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(ShareMode::None),
        "auto" => Ok(ShareMode::Auto),
        "all" => Ok(ShareMode::All),
        "row" | "rows" => Ok(ShareMode::Row),
        "col" | "cols" | "column" | "columns" => Ok(ShareMode::Col),
        other => Err(ToolError::validation(format!(
            "Invalid {field} {other:?}; expected 'none', 'auto', 'all', 'row', or 'col'"
        ))),
    }
}

fn parse_abc_location(s: &str) -> Result<AbcLocation, ToolError> {
    match s
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "upper_left_outer" | "ul_outer" => Ok(AbcLocation::UpperLeftOuter),
        "center_outer" => Ok(AbcLocation::CenterOuter),
        "upper_right_outer" | "ur_outer" => Ok(AbcLocation::UpperRightOuter),
        "outer_left" => Ok(AbcLocation::OuterLeft),
        "outer_right" => Ok(AbcLocation::OuterRight),
        "upper_left_inner" | "upper_left" | "ul" => Ok(AbcLocation::UpperLeftInner),
        "upper_center_inner" | "upper_center" | "uc" => Ok(AbcLocation::UpperCenterInner),
        "upper_right_inner" | "upper_right" | "ur" => Ok(AbcLocation::UpperRightInner),
        "lower_left_inner" | "lower_left" | "ll" => Ok(AbcLocation::LowerLeftInner),
        "lower_center_inner" | "lower_center" | "lc" => Ok(AbcLocation::LowerCenterInner),
        "lower_right_inner" | "lower_right" | "lr" => Ok(AbcLocation::LowerRightInner),
        other => Err(ToolError::validation(format!("Invalid abc.loc {other:?}"))),
    }
}

fn parse_abc(val: Option<&Value>) -> Result<Option<AbcConfig>, ToolError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                return Err(ToolError::validation("abc style string must be non-empty."));
            }
            Ok(Some(AbcConfig {
                style: s.clone(),
                ..AbcConfig::default()
            }))
        }
        Some(Value::Object(obj)) => {
            reject_unknown_keys(obj, &["style", "loc"], "plotato_compose.abc")?;
            let style = obj
                .get("style")
                .and_then(Value::as_str)
                .ok_or_else(|| ToolError::validation("abc.style must be a non-empty string."))?;
            if style.trim().is_empty() {
                return Err(ToolError::validation("abc.style must be non-empty."));
            }
            let loc = match obj.get("loc") {
                None | Some(Value::Null) => AbcLocation::UpperLeftOuter,
                Some(Value::String(s)) => parse_abc_location(s)?,
                Some(other) => {
                    return Err(ToolError::validation(format!(
                        "abc.loc must be a string, got {}",
                        json_type_name(other)
                    )));
                }
            };
            Ok(Some(AbcConfig {
                style: style.to_string(),
                loc,
            }))
        }
        Some(other) => Err(ToolError::validation(format!(
            "abc must be a string, object, or null, got {}",
            json_type_name(other)
        ))),
    }
}

fn parse_positive_ratio_vec(val: Option<&Value>, key: &str) -> Result<Option<Vec<f64>>, ToolError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err(ToolError::validation(format!("{key} must not be empty.")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let n = item.as_f64().ok_or_else(|| {
                    ToolError::validation(format!("{key}[{idx}] must be a positive number"))
                })?;
                if !n.is_finite() || n <= 0.0 {
                    return Err(ToolError::validation(format!(
                        "{key}[{idx}] must be finite and > 0, got {n}"
                    )));
                }
                out.push(n);
            }
            Ok(Some(out))
        }
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be an array of positive numbers or null, got {}",
            json_type_name(other)
        ))),
    }
}

fn parse_size_in(val: Option<&Value>) -> Result<Option<(f64, f64)>, ToolError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) if arr.len() == 2 => {
            let w = arr[0].as_f64().ok_or_else(|| {
                ToolError::validation("size_in[0] must be a finite positive number")
            })?;
            let h = arr[1].as_f64().ok_or_else(|| {
                ToolError::validation("size_in[1] must be a finite positive number")
            })?;
            if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 || w > 1000.0 || h > 1000.0
            {
                return Err(ToolError::validation(format!(
                    "size_in must be two finite values in (0, 1000], got [{w}, {h}]"
                )));
            }
            Ok(Some((w, h)))
        }
        Some(other) => Err(ToolError::validation(format!(
            "size_in must be a 2-element array [width_in, height_in] or null, got {}",
            json_type_name(other)
        ))),
    }
}

fn is_tree_node_object(obj: &Map<String, Value>) -> bool {
    obj.contains_key("hstack")
        || obj.contains_key("vstack")
        || obj.contains_key("figure_id")
        || obj.contains_key("spec")
        || obj.contains_key("empty")
}

fn parse_compose_leaf_spec(
    val: &Value,
    cache: &FigureCache,
    used_ids: &mut Vec<String>,
) -> Result<Option<FigureSpec>, ToolError> {
    match val {
        Value::Null => Ok(None),
        Value::String(fid) => {
            let cached = cache
                .peek(fid)
                .ok_or_else(|| {
                    ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
                })?
                .clone();
            used_ids.push(fid.clone());
            Ok(Some(cached))
        }
        Value::Object(obj) => {
            if obj.contains_key("empty") {
                reject_unknown_keys(obj, &["empty"], "plotato_compose.node")?;
                let flag = obj.get("empty").and_then(Value::as_bool).ok_or_else(|| {
                    ToolError::validation("compose node `empty` must be boolean true")
                })?;
                if !flag {
                    return Err(ToolError::validation("compose node `empty` must be true"));
                }
                return Ok(None);
            }
            if obj.contains_key("figure_id") {
                reject_unknown_keys(obj, &["figure_id"], "plotato_compose.node")?;
                let fid = obj
                    .get("figure_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ToolError::validation("compose node `figure_id` must be a string")
                    })?;
                let cached = cache
                    .peek(fid)
                    .ok_or_else(|| {
                        ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
                    })?
                    .clone();
                used_ids.push(fid.to_string());
                return Ok(Some(cached));
            }
            if obj.contains_key("spec") {
                reject_unknown_keys(obj, &["spec"], "plotato_compose.node")?;
                let inner = obj.get("spec").expect("key present");
                return Ok(Some(parse_figure_spec_value(inner)?));
            }
            Ok(Some(parse_figure_spec_value(val)?))
        }
        other => Err(ToolError::validation(format!(
            "Compose figure entry must be a figure_id string, FigureSpec object, or null spacer, got {}",
            json_type_name(other)
        ))),
    }
}

fn parse_compose_node(
    val: &Value,
    cache: &FigureCache,
    used_ids: &mut Vec<String>,
    depth: usize,
) -> Result<ComposeNode, ToolError> {
    if depth > 32 {
        return Err(ToolError::validation(
            "Compose tree nesting exceeds maximum depth of 32.",
        ));
    }
    match val {
        Value::Null => Ok(ComposeNode::Empty),
        Value::String(fid) => {
            let cached = cache
                .peek(fid)
                .ok_or_else(|| {
                    ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
                })?
                .clone();
            used_ids.push(fid.clone());
            Ok(ComposeNode::figure(cached))
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err(ToolError::validation("Compose list must not be empty."));
            }
            let mut children = Vec::with_capacity(items.len());
            for item in items {
                children.push(parse_compose_node(item, cache, used_ids, depth + 1)?);
            }
            Ok(ComposeNode::hstack(children))
        }
        Value::Object(obj) => {
            if obj.contains_key("hstack") && obj.contains_key("vstack") {
                return Err(ToolError::validation(
                    "Compose tree node cannot specify both `hstack` and `vstack`.",
                ));
            }
            if let Some(arr_val) = obj.get("hstack") {
                reject_unknown_keys(obj, &["hstack", "ratios"], "plotato_compose.hstack")?;
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| ToolError::validation("hstack must be an array"))?;
                if arr.is_empty() {
                    return Err(ToolError::validation("hstack must not be empty."));
                }
                let mut children = Vec::with_capacity(arr.len());
                for item in arr {
                    children.push(parse_compose_node(item, cache, used_ids, depth + 1)?);
                }
                let ratios = parse_positive_ratio_vec(obj.get("ratios"), "ratios")?;
                return Ok(ComposeNode::HStack { children, ratios });
            }
            if let Some(arr_val) = obj.get("vstack") {
                reject_unknown_keys(obj, &["vstack", "ratios"], "plotato_compose.vstack")?;
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| ToolError::validation("vstack must be an array"))?;
                if arr.is_empty() {
                    return Err(ToolError::validation("vstack must not be empty."));
                }
                let mut children = Vec::with_capacity(arr.len());
                for item in arr {
                    children.push(parse_compose_node(item, cache, used_ids, depth + 1)?);
                }
                let ratios = parse_positive_ratio_vec(obj.get("ratios"), "ratios")?;
                return Ok(ComposeNode::VStack { children, ratios });
            }
            match parse_compose_leaf_spec(val, cache, used_ids)? {
                Some(spec) => Ok(ComposeNode::figure(spec)),
                None => Ok(ComposeNode::Empty),
            }
        }
        other => Err(ToolError::validation(format!(
            "Invalid compose node type: {}",
            json_type_name(other)
        ))),
    }
}

fn handle_compose(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "figures",
            "direction",
            "abc",
            "suptitle",
            "collect_legends",
            "wspace_pt",
            "hspace_pt",
            "width_ratios",
            "height_ratios",
            "size_in",
            "share_x",
            "share_y",
            "format",
            "dpi",
            "transparent",
            "output_path",
            "return_content",
        ],
        "plotato_compose",
    )?;

    let figures_val = args
        .get("figures")
        .ok_or_else(|| ToolError::validation("`figures` is required for plotato_compose."))?;

    let direction = match args.get("direction") {
        None => "horizontal",
        Some(Value::String(s)) => s.as_str(),
        Some(other) => {
            return Err(ToolError::validation(format!(
                "direction must be 'horizontal' or 'vertical', got {}",
                json_type_name(other)
            )));
        }
    };
    let vertical_1d = match direction.trim().to_ascii_lowercase().as_str() {
        "horizontal" | "h" => false,
        "vertical" | "v" => true,
        other => {
            return Err(ToolError::validation(format!(
                "Invalid direction {other:?}; expected 'horizontal' or 'vertical'"
            )));
        }
    };

    let abc = parse_abc(args.get("abc"))?;
    let suptitle = require_optional_str(args, "suptitle")?.map(ToOwned::to_owned);
    let collect_legends = match require_optional_str(args, "collect_legends")? {
        Some(s) => Some(parse_side(s, "collect_legends")?),
        None => None,
    };
    let wspace_pt = require_optional_f64(args, "wspace_pt")?;
    if let Some(w) = wspace_pt
        && w < 0.0
    {
        return Err(ToolError::validation(format!(
            "wspace_pt must be >= 0, got {w}"
        )));
    }
    let hspace_pt = require_optional_f64(args, "hspace_pt")?;
    if let Some(h) = hspace_pt
        && h < 0.0
    {
        return Err(ToolError::validation(format!(
            "hspace_pt must be >= 0, got {h}"
        )));
    }
    let width_ratios = parse_positive_ratio_vec(args.get("width_ratios"), "width_ratios")?;
    let height_ratios = parse_positive_ratio_vec(args.get("height_ratios"), "height_ratios")?;
    let size_in = parse_size_in(args.get("size_in"))?;
    let share_x = match require_optional_str(args, "share_x")? {
        Some(s) => Some(parse_share_mode(s, "share_x")?),
        None => None,
    };
    let share_y = match require_optional_str(args, "share_y")? {
        Some(s) => Some(parse_share_mode(s, "share_y")?),
        None => None,
    };

    let format = OutputFormat::parse(args)?;
    let dpi = require_dpi(args)?;
    let transparent = require_bool_default(args, "transparent", false)?;
    let output_path = require_optional_str(args, "output_path")?;
    let return_content = require_bool_default(args, "return_content", true)?;

    let opts = ComposeOptions {
        abc,
        suptitle,
        collect_legends,
        wspace_pt,
        hspace_pt,
        size_in,
        theme: None,
        align_labels: None,
        align_row_titles: None,
        share_x,
        share_y,
    };

    let mut used_ids: Vec<String> = Vec::new();
    let composed_spec: FigureSpec = match figures_val {
        Value::Array(outer) => {
            if outer.is_empty() {
                return Err(ToolError::validation("`figures` array must not be empty."));
            }
            let all_rows = outer.iter().all(Value::is_array);
            let any_rows = outer.iter().any(Value::is_array);
            if all_rows {
                // 2D grid composition.
                let has_nested_tree = outer.iter().any(|row| {
                    row.as_array().is_some_and(|cells| {
                        cells.iter().any(|c| {
                            c.is_array()
                                || c.as_object().is_some_and(|m| {
                                    m.contains_key("hstack") || m.contains_key("vstack")
                                })
                        })
                    })
                });
                if has_nested_tree {
                    let mut row_nodes = Vec::with_capacity(outer.len());
                    for row_val in outer {
                        let cells = row_val.as_array().expect("all_rows checked");
                        if cells.is_empty() {
                            return Err(ToolError::validation("Grid row must not be empty."));
                        }
                        let mut children = Vec::with_capacity(cells.len());
                        for cell in cells {
                            children.push(parse_compose_node(cell, cache, &mut used_ids, 1)?);
                        }
                        row_nodes.push(ComposeNode::HStack {
                            children,
                            ratios: width_ratios.clone(),
                        });
                    }
                    let root = ComposeNode::VStack {
                        children: row_nodes,
                        ratios: height_ratios,
                    };
                    compose_specs(&root, &opts)
                        .map_err(|e| ToolError::validation(format!("Composition failed: {e}")))?
                } else {
                    let mut owned_rows: Vec<Vec<Option<FigureSpec>>> =
                        Vec::with_capacity(outer.len());
                    for row_val in outer {
                        let cells = row_val.as_array().expect("all_rows checked");
                        let mut row_specs = Vec::with_capacity(cells.len());
                        for cell in cells {
                            row_specs.push(parse_compose_leaf_spec(cell, cache, &mut used_ids)?);
                        }
                        owned_rows.push(row_specs);
                    }
                    let ref_rows: Vec<Vec<Option<&FigureSpec>>> = owned_rows
                        .iter()
                        .map(|r| r.iter().map(|opt| opt.as_ref()).collect())
                        .collect();
                    compose_grid(
                        &ref_rows,
                        width_ratios.as_deref(),
                        height_ratios.as_deref(),
                        &opts,
                    )
                    .map_err(|e| ToolError::validation(format!("Grid composition failed: {e}")))?
                }
            } else if any_rows {
                return Err(ToolError::validation(
                    "Mixed 1D and 2D entries in `figures` array; use a uniform 2D array or explicit {hstack/vstack} tree.",
                ));
            } else {
                // 1D stack (horizontal by default, or vertical when direction='vertical').
                if !vertical_1d && height_ratios.is_some() {
                    return Err(ToolError::validation(
                        "height_ratios is not applicable to a 1D horizontal stack; use width_ratios or direction='vertical'.",
                    ));
                }
                if vertical_1d && width_ratios.is_some() {
                    return Err(ToolError::validation(
                        "width_ratios is not applicable to a 1D vertical stack; use height_ratios or direction='horizontal'.",
                    ));
                }
                let mut children = Vec::with_capacity(outer.len());
                for item in outer {
                    children.push(parse_compose_node(item, cache, &mut used_ids, 1)?);
                }
                let root = if vertical_1d {
                    ComposeNode::VStack {
                        children,
                        ratios: height_ratios,
                    }
                } else {
                    ComposeNode::HStack {
                        children,
                        ratios: width_ratios,
                    }
                };
                compose_specs(&root, &opts)
                    .map_err(|e| ToolError::validation(format!("Composition failed: {e}")))?
            }
        }
        Value::Object(obj) if is_tree_node_object(obj) => {
            let mut root = parse_compose_node(figures_val, cache, &mut used_ids, 0)?;
            match &mut root {
                ComposeNode::HStack { children, ratios } => {
                    if height_ratios.is_some() {
                        return Err(ToolError::validation(
                            "height_ratios is not applicable to a root hstack tree; use ratios on nested vstack nodes or pass a 2D grid.",
                        ));
                    }
                    if let Some(wr) = width_ratios {
                        if ratios.is_some() {
                            return Err(ToolError::validation(
                                "Specify either node-local `ratios` or top-level `width_ratios` on a root hstack, not both.",
                            ));
                        }
                        if wr.len() != children.len() {
                            return Err(ToolError::validation(format!(
                                "width_ratios length ({}) must match root hstack child count ({}).",
                                wr.len(),
                                children.len()
                            )));
                        }
                        *ratios = Some(wr);
                    }
                }
                ComposeNode::VStack { children, ratios } => {
                    if width_ratios.is_some() {
                        return Err(ToolError::validation(
                            "width_ratios is not applicable to a root vstack tree; use ratios on nested hstack nodes or pass a 2D grid.",
                        ));
                    }
                    if let Some(hr) = height_ratios {
                        if ratios.is_some() {
                            return Err(ToolError::validation(
                                "Specify either node-local `ratios` or top-level `height_ratios` on a root vstack, not both.",
                            ));
                        }
                        if hr.len() != children.len() {
                            return Err(ToolError::validation(format!(
                                "height_ratios length ({}) must match root vstack child count ({}).",
                                hr.len(),
                                children.len()
                            )));
                        }
                        *ratios = Some(hr);
                    }
                }
                ComposeNode::Figure(_) | ComposeNode::Empty => {
                    if width_ratios.is_some() || height_ratios.is_some() {
                        return Err(ToolError::validation(
                            "width_ratios/height_ratios require an hstack, vstack, or array of figures.",
                        ));
                    }
                }
            }
            compose_specs(&root, &opts)
                .map_err(|e| ToolError::validation(format!("Composition failed: {e}")))?
        }
        other => {
            return Err(ToolError::validation(format!(
                "`figures` must be a 1D/2D array or compose tree object ({{hstack|vstack: ...}}), got {}",
                json_type_name(other)
            )));
        }
    };

    composed_spec
        .validate()
        .map_err(|e| ToolError::runtime(format!("Composed figure failed validation: {e}")))?;

    let axes_count = composed_spec.axes.len();
    let grid_nrows = composed_spec.grid.nrows;
    let grid_ncols = composed_spec.grid.ncols;
    let provisional_id = cache.peek_next_id();

    let mut extra = Map::new();
    extra.insert("axes_count".to_string(), json!(axes_count));
    extra.insert(
        "grid".to_string(),
        json!({"nrows": grid_nrows, "ncols": grid_ncols}),
    );

    let output = render_and_package(
        &composed_spec,
        provisional_id.clone(),
        format,
        dpi,
        transparent,
        output_path,
        return_content,
        allow_output_dir,
        Some(extra),
    )?;

    // Defer source LRU promotions and plate insertion until rendering AND output_path write succeed.
    for fid in &used_ids {
        cache.touch(fid);
    }
    let actual_id = cache.insert(composed_spec);
    debug_assert_eq!(actual_id, provisional_id);

    Ok(output)
}

// ---------------------------------------------------------------------------
// Tool 4: plotato_inspect
// ---------------------------------------------------------------------------

fn count_axes_series_recursive(ax: &plotato_core::AxesSpec) -> usize {
    let mut count = ax.series.len();
    if let Some(ref tx) = ax.twin_x {
        count += count_axes_series_recursive(tx);
    }
    if let Some(ref ty) = ax.twin_y {
        count += count_axes_series_recursive(ty);
    }
    for extra in &ax.extra_twins {
        count += count_axes_series_recursive(extra);
    }
    for panel in &ax.panels {
        count += count_axes_series_recursive(&panel.axes);
    }
    for inset in &ax.insets {
        count += count_axes_series_recursive(&inset.axes);
    }
    count
}

fn parse_custom_journal(args: &Map<String, Value>) -> Result<Option<JournalQaSpec>, ToolError> {
    match args.get("custom_journal") {
        None | Some(Value::Null) => Ok(None),
        Some(val @ Value::Object(_)) => {
            let spec: JournalQaSpec = serde_json::from_value(val.clone()).map_err(|e| {
                ToolError::validation(format!("Invalid custom_journal specification: {e}"))
            })?;
            spec.validate()
                .map_err(|e| ToolError::validation(e.to_string()))?;
            Ok(Some(spec))
        }
        Some(other) => Err(ToolError::validation(format!(
            "custom_journal must be an object or null, got {}",
            json_type_name(other)
        ))),
    }
}

fn parse_qa_check_options(args: &Map<String, Value>) -> Result<CheckOptions, ToolError> {
    let strict = require_bool_default(args, "strict", false)?;
    let cvd = require_bool_default(args, "cvd", true)?;
    let cvd_severity = require_f64_default(args, "cvd_severity", 1.0)?;
    if !(0.0..=1.0).contains(&cvd_severity) {
        return Err(ToolError::validation(format!(
            "cvd_severity must be in [0.0, 1.0], got {cvd_severity}"
        )));
    }
    let journal = require_optional_str(args, "journal")?.map(ToOwned::to_owned);
    let journal_spec = parse_custom_journal(args)?;
    let min_font_pt = require_optional_f64(args, "min_font_pt")?;
    if let Some(mf) = min_font_pt
        && (mf <= 0.0 || mf > 200.0)
    {
        return Err(ToolError::validation(format!(
            "min_font_pt must be in (0.0, 200.0], got {mf}"
        )));
    }
    let min_contrast = require_f64_default(args, "min_contrast", DEFAULT_MIN_CONTRAST)?;
    if !(1.0..=21.0).contains(&min_contrast) {
        return Err(ToolError::validation(format!(
            "min_contrast must be in [1.0, 21.0], got {min_contrast}"
        )));
    }
    let min_series_contrast =
        require_f64_default(args, "min_series_contrast", DEFAULT_MIN_SERIES_CONTRAST)?;
    if !(1.0..=21.0).contains(&min_series_contrast) {
        return Err(ToolError::validation(format!(
            "min_series_contrast must be in [1.0, 21.0], got {min_series_contrast}"
        )));
    }
    let min_cvd_delta_e = require_f64_default(args, "min_cvd_delta_e", DEFAULT_MIN_CVD_DELTA_E)?;
    if min_cvd_delta_e <= 0.0 || min_cvd_delta_e > 150.0 {
        return Err(ToolError::validation(format!(
            "min_cvd_delta_e must be in (0.0, 150.0], got {min_cvd_delta_e}"
        )));
    }
    Ok(CheckOptions {
        journal,
        journal_spec,
        strict,
        cvd,
        cvd_severity,
        min_font_pt,
        min_contrast,
        min_series_contrast,
        min_cvd_delta_e,
    })
}

fn handle_inspect(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "figure_id",
            "spec",
            "strict",
            "cvd",
            "cvd_severity",
            "journal",
            "custom_journal",
            "min_font_pt",
            "min_contrast",
            "min_series_contrast",
            "min_cvd_delta_e",
            "simulate_cvd",
            "dpi",
        ],
        "plotato_inspect",
    )?;

    let spec_arg = args.get("spec").filter(|v| !v.is_null());
    let fig_id_arg = require_optional_str(args, "figure_id")?;

    if spec_arg.is_some() == fig_id_arg.is_some() {
        return Err(ToolError::validation(
            "Provide exactly one of `figure_id` or `spec`.",
        ));
    }

    let check_opts = parse_qa_check_options(args)?;
    let simulate_cvd = match require_optional_str(args, "simulate_cvd")? {
        Some(raw) => Some(CvdType::from_str(raw).map_err(|e| {
            ToolError::validation(format!(
                "Invalid simulate_cvd {raw:?}: {e} (expected protanopia, deuteranopia, tritanopia, or achromatopsia)"
            ))
        })?),
        None => None,
    };
    let dpi = require_dpi(args)?;

    let (spec, fig_id_opt) = if let Some(raw_spec) = spec_arg {
        (parse_figure_spec_value(raw_spec)?, None)
    } else {
        let fid = fig_id_arg.expect("checked mutually exclusive");
        let cached = cache
            .peek(fid)
            .ok_or_else(|| ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}")))?
            .clone();
        (cached, Some(fid.to_string()))
    };

    let t0 = Instant::now();
    let cvd_severity = check_opts.cvd_severity;
    let report = check_figure_with(&spec, &check_opts)
        .map_err(|e| ToolError::validation(format!("Inspection failed: {e}")))?;
    let layout =
        solve_layout(&spec).map_err(|e| ToolError::runtime(format!("Layout solve failed: {e}")))?;

    let total_series: usize = spec.axes.iter().map(count_axes_series_recursive).sum();
    let axes_summary: Vec<Value> = layout
        .axes
        .iter()
        .map(|ax_l| {
            let ax_spec = spec.axes_ref(ax_l.axes_id);
            json!({
                "axes_id": ax_l.axes_id,
                "title": ax_spec.and_then(|a| a.config.title.as_deref()),
                "xlabel": ax_spec.and_then(|a| a.config.xlabel.as_deref()),
                "ylabel": ax_spec.and_then(|a| a.config.ylabel.as_deref()),
                "series_count": ax_spec.map(count_axes_series_recursive).unwrap_or(0),
                "x_bounds": [ax_l.x_bounds.0, ax_l.x_bounds.1],
                "y_bounds": [ax_l.y_bounds.0, ax_l.y_bounds.1],
                "plot_box_pt": {
                    "x": round3(ax_l.plot_box.x),
                    "y": round3(ax_l.plot_box.y),
                    "width": round3(ax_l.plot_box.width),
                    "height": round3(ax_l.plot_box.height)
                },
                "outer_box_pt": {
                    "x": round3(ax_l.outer_box.x),
                    "y": round3(ax_l.outer_box.y),
                    "width": round3(ax_l.outer_box.width),
                    "height": round3(ax_l.outer_box.height)
                }
            })
        })
        .collect();

    let mut payload = json!({
        "ok": report.ok,
        "strict": report.strict,
        "score": report.score,
        "error_count": report.error_count,
        "warning_count": report.warning_count,
        "info_count": report.info_count,
        "journal": report.journal,
        "spec_version": spec.spec_version,
        "schema_version": spec.schema_version,
        "layout": {
            "figure_width_pt": round3(layout.figure_width_pt),
            "figure_height_pt": round3(layout.figure_height_pt),
            "width_in": round3(layout.figure_width_pt / 72.0),
            "height_in": round3(layout.figure_height_pt / 72.0),
            "dpi": layout.dpi,
            "grid": {
                "nrows": spec.grid.nrows,
                "ncols": spec.grid.ncols
            },
            "axes_count": layout.axes.len(),
            "series_count": total_series,
            "colorbar_count": layout.colorbars.len(),
            "legend_count": layout.legends.len(),
            "axes": axes_summary
        },
        "findings": report.findings,
        "issues": report.findings,
        "summary": report.summary
    });

    if let Some(ref fid) = fig_id_opt {
        payload["figure_id"] = json!(fid);
    }

    let mut content = Vec::with_capacity(2);
    let mut cvd_image_block: Option<Value> = None;

    if let Some(cvd_mode) = simulate_cvd {
        let fig = Figure::from_spec(spec);
        let png = fig
            .to_cvd_png(cvd_mode, cvd_severity, dpi)
            .map_err(|e| ToolError::runtime(format!("CVD PNG simulation failed: {e}")))?;
        let (w_px, h_px) = png_dimensions(&png).unwrap_or((0, 0));
        payload["simulated_cvd"] = json!({
            "mode": cvd_mode.as_str(),
            "severity": cvd_severity,
            "dpi": dpi,
            "bytes": png.len(),
            "width_px": w_px,
            "height_px": h_px
        });
        cvd_image_block = Some(json!({
            "type": "image",
            "data": BASE64_STD.encode(&png),
            "mimeType": "image/png"
        }));
    }

    // Only promote cached figure recency after all inspection & optional CVD rendering succeed.
    if let Some(ref fid) = fig_id_opt {
        cache.touch(fid);
    }

    payload["inspect_ms"] = json!(round3(t0.elapsed().as_secs_f64() * 1000.0));

    content.push(json!({
        "type": "text",
        "text": serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
    }));
    if let Some(img) = cvd_image_block {
        content.push(img);
    }

    Ok(ToolOutput { content })
}

// ---------------------------------------------------------------------------
// Tool 5: validate_figure_spec
// ---------------------------------------------------------------------------

fn handle_validate_figure_spec(args: &Map<String, Value>) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(args, &["spec", "include_schema"], "validate_figure_spec")?;
    let spec_val = args
        .get("spec")
        .ok_or_else(|| ToolError::validation("`spec` is required for validate_figure_spec."))?;
    let include_schema = require_bool_default(args, "include_schema", false)?;

    let raw_json = match spec_val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "FigureSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            s.clone()
        }
        Value::Object(_) => {
            let s = serde_json::to_string(spec_val).map_err(|e| {
                ToolError::validation(format!("Failed to serialize FigureSpec object: {e}"))
            })?;
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "FigureSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            s
        }
        other => {
            return Err(ToolError::validation(format!(
                "spec must be a JSON object or JSON string, got {}",
                json_type_name(other)
            )));
        }
    };

    let report = validate_figure_spec_json(&raw_json);
    let mut payload = serde_json::to_value(&report).unwrap_or_else(|_| json!({}));
    if include_schema {
        payload["json_schema"] = figure_spec_json_schema();
    }

    Ok(ToolOutput {
        content: vec![json!({
            "type": "text",
            "text": serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
        })],
    })
}

// ---------------------------------------------------------------------------
// Tool 6: check_figure_qa
// ---------------------------------------------------------------------------

fn handle_check_figure_qa(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "figure_id",
            "spec",
            "journal",
            "custom_journal",
            "strict",
            "cvd",
            "cvd_severity",
            "min_font_pt",
            "min_contrast",
            "min_series_contrast",
            "min_cvd_delta_e",
        ],
        "check_figure_qa",
    )?;

    let spec_arg = args.get("spec").filter(|v| !v.is_null());
    let fig_id_arg = require_optional_str(args, "figure_id")?;

    if spec_arg.is_some() == fig_id_arg.is_some() {
        return Err(ToolError::validation(
            "Provide exactly one of `figure_id` or `spec`.",
        ));
    }

    let check_opts = parse_qa_check_options(args)?;
    let (spec, fig_id_opt) = if let Some(raw_spec) = spec_arg {
        (parse_figure_spec_value(raw_spec)?, None)
    } else {
        let fid = fig_id_arg.expect("checked mutually exclusive");
        let cached = cache
            .peek(fid)
            .ok_or_else(|| ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}")))?
            .clone();
        (cached, Some(fid.to_string()))
    };

    let t0 = Instant::now();
    let report = check_figure_with(&spec, &check_opts)
        .map_err(|e| ToolError::validation(format!("QA check failed: {e}")))?;

    if let Some(ref fid) = fig_id_opt {
        cache.touch(fid);
    }

    let summary_text = report.summary_text();
    let mut payload = json!({
        "ok": report.ok,
        "strict": report.strict,
        "score": report.score,
        "error_count": report.error_count,
        "warning_count": report.warning_count,
        "info_count": report.info_count,
        "journal": report.journal,
        "spec_version": spec.spec_version,
        "schema_version": spec.schema_version,
        "issues": report.findings,
        "findings": report.findings,
        "summary": report.summary,
        "summary_text": summary_text,
        "qa_ms": round3(t0.elapsed().as_secs_f64() * 1000.0)
    });
    if let Some(ref fid) = fig_id_opt {
        payload["figure_id"] = json!(fid);
    }

    Ok(ToolOutput {
        content: vec![json!({
            "type": "text",
            "text": serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
        })],
    })
}

// ---------------------------------------------------------------------------
// Tool 7: render_figure_svg
// ---------------------------------------------------------------------------

fn handle_render_figure_svg(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "spec",
            "figure_id",
            "transparent",
            "output_path",
            "return_content",
        ],
        "render_figure_svg",
    )?;

    let spec_arg = args.get("spec").filter(|v| !v.is_null());
    let fig_id_arg = require_optional_str(args, "figure_id")?;

    if spec_arg.is_some() == fig_id_arg.is_some() {
        return Err(ToolError::validation(
            "Provide exactly one of `spec` or `figure_id`.",
        ));
    }

    let transparent = require_bool_default(args, "transparent", false)?;
    let output_path = require_optional_str(args, "output_path")?;
    let return_content = require_bool_default(args, "return_content", true)?;

    let (spec, figure_id, insert_on_success) = if let Some(raw_spec) = spec_arg {
        let parsed = parse_figure_spec_value(raw_spec)?;
        let provisional_id = cache.peek_next_id();
        (parsed, provisional_id, true)
    } else {
        let fid = fig_id_arg.expect("checked mutually exclusive");
        let cached = cache
            .peek(fid)
            .ok_or_else(|| ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}")))?
            .clone();
        (cached, fid.to_string(), false)
    };

    let output = render_and_package(
        &spec,
        figure_id.clone(),
        OutputFormat::Svg,
        spec.dpi,
        transparent,
        output_path,
        return_content,
        allow_output_dir,
        None,
    )?;

    if insert_on_success {
        let actual_id = cache.insert(spec);
        debug_assert_eq!(actual_id, figure_id);
    } else {
        cache.touch(&figure_id);
    }

    Ok(output)
}

// ---------------------------------------------------------------------------
// Tool 8: list_journal_presets
// ---------------------------------------------------------------------------

fn handle_list_journal_presets(args: &Map<String, Value>) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(args, &["name"], "list_journal_presets")?;
    let name_opt = require_optional_str(args, "name")?;

    let payload = if let Some(raw_name) = name_opt {
        let trimmed = raw_name.trim();
        if trimmed.is_empty() {
            let presets = list_journal_qa_presets();
            json!({
                "count": presets.len(),
                "presets": presets
            })
        } else {
            let preset = resolve_journal_qa_spec(trimmed).ok_or_else(|| {
                ToolError::not_found(format!(
                    "Unknown journal preset {trimmed:?} (supported: nature, science, pnas, cell, ieee, aps, lancet, nejm, elsevier, agu, a4, single_col, double_col)"
                ))
            })?;
            json!({
                "preset": preset
            })
        }
    } else {
        let presets = list_journal_qa_presets();
        json!({
            "count": presets.len(),
            "presets": presets
        })
    };

    Ok(ToolOutput {
        content: vec![json!({
            "type": "text",
            "text": serde_json::to_string(&payload).unwrap_or_else(|_| "{}".to_string())
        })],
    })
}

// ---------------------------------------------------------------------------
// Tool 9: plotato_render_grammar
// ---------------------------------------------------------------------------

fn parse_grammar_spec_value(val: &Value) -> Result<GrammarSpec, ToolError> {
    match val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "GrammarSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            let decoded: Value = serde_json::from_str(s).map_err(|e| {
                ToolError::validation(format!("Invalid GrammarSpec JSON string: {e}"))
            })?;
            if !decoded.is_object() {
                return Err(ToolError::validation(
                    "GrammarSpec JSON must decode to a JSON object.",
                ));
            }
            serde_json::from_value::<GrammarSpec>(decoded)
                .map_err(|e| ToolError::validation(format!("Invalid GrammarSpec: {e}")))
        }
        Value::Object(_) => {
            let serialized = serde_json::to_string(val).map_err(|e| {
                ToolError::validation(format!("Failed to serialize GrammarSpec object: {e}"))
            })?;
            if serialized.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "GrammarSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            serde_json::from_str::<GrammarSpec>(&serialized)
                .map_err(|e| ToolError::validation(format!("Invalid GrammarSpec: {e}")))
        }
        other => Err(ToolError::validation(format!(
            "grammar must be a JSON object or JSON string, got {}",
            json_type_name(other)
        ))),
    }
}

fn parse_grammar_table_value(val: &Value) -> Result<Table, ToolError> {
    let decoded_owned: Value;
    let table_val = match val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "Table data JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            decoded_owned = serde_json::from_str(s).map_err(|e| {
                ToolError::validation(format!("Invalid table data JSON string: {e}"))
            })?;
            if !decoded_owned.is_object() {
                return Err(ToolError::validation(
                    "Table data JSON must decode to a column-oriented JSON object.",
                ));
            }
            &decoded_owned
        }
        Value::Object(_) => {
            let serialized = serde_json::to_string(val).map_err(|e| {
                ToolError::validation(format!("Failed to serialize table data object: {e}"))
            })?;
            if serialized.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "Table data JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            val
        }
        other => {
            return Err(ToolError::validation(format!(
                "data must be a column-oriented JSON object, JSON string, or null, got {}",
                json_type_name(other)
            )));
        }
    };

    Table::from_json_value(table_val)
        .map_err(|e| ToolError::validation(format!("Invalid columnar data table: {e}")))
}

fn handle_render_grammar(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "grammar",
            "data",
            "format",
            "dpi",
            "transparent",
            "output_path",
            "return_content",
            "check",
            "journal",
            "strict",
            "cvd",
        ],
        "plotato_render_grammar",
    )?;

    let grammar_val = args
        .get("grammar")
        .filter(|v| !v.is_null())
        .ok_or_else(|| {
            ToolError::validation("`grammar` is required for plotato_render_grammar.")
        })?;
    let grammar_spec = parse_grammar_spec_value(grammar_val)?;

    let table = if let Some(data_val) = args.get("data").filter(|v| !v.is_null()) {
        parse_grammar_table_value(data_val)?
    } else if let Some(ref inline_data) = grammar_spec.data {
        Table::from_json_value(inline_data)
            .map_err(|e| ToolError::validation(format!("Invalid inline grammar.data table: {e}")))?
    } else {
        return Err(ToolError::validation(
            "Provide columnar `data` (either as top-level `data` argument or inline `grammar.data`).",
        ));
    };

    let format = OutputFormat::parse(args)?;
    let transparent = require_bool_default(args, "transparent", false)?;
    let output_path = require_optional_str(args, "output_path")?;
    let return_content = require_bool_default(args, "return_content", true)?;
    let explicit_check = match args.get("check") {
        None => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(other) => {
            return Err(ToolError::validation(format!(
                "check must be a boolean, got {}",
                json_type_name(other)
            )));
        }
    };
    let journal = require_optional_str(args, "journal")?.map(ToOwned::to_owned);
    let strict = require_bool_default(args, "strict", false)?;
    let cvd = require_bool_default(args, "cvd", true)?;

    let compiled_spec = compile_grammar(&table, &grammar_spec)
        .map_err(|e| ToolError::validation(format!("Grammar compilation failed: {e}")))?;
    compiled_spec
        .validate()
        .map_err(|e| ToolError::runtime(format!("Compiled FigureSpec failed validation: {e}")))?;

    let dpi = match args.get("dpi") {
        None | Some(Value::Null) => {
            if compiled_spec.dpi.is_finite()
                && compiled_spec.dpi > 0.0
                && compiled_spec.dpi <= MAX_DPI
            {
                compiled_spec.dpi
            } else {
                DEFAULT_DPI
            }
        }
        Some(_) => require_dpi(args)?,
    };

    let run_qa = explicit_check.unwrap_or(journal.is_some() || strict);
    let qa_summary = if run_qa {
        let qa_opts = CheckOptions {
            journal,
            strict,
            cvd,
            ..CheckOptions::default()
        };
        let report = check_figure_with(&compiled_spec, &qa_opts)
            .map_err(|e| ToolError::validation(format!("QA check failed: {e}")))?;
        Some(json!({
            "ok": report.ok,
            "strict": report.strict,
            "score": report.score,
            "error_count": report.error_count,
            "warning_count": report.warning_count,
            "info_count": report.info_count,
            "journal": report.journal,
            "findings": report.findings,
            "summary": report.summary,
            "summary_text": report.summary_text()
        }))
    } else {
        None
    };

    let provisional_id = cache.peek_next_id();
    let mut extra = Map::new();
    extra.insert("table_rows".to_string(), json!(table.nrows()));
    extra.insert("table_cols".to_string(), json!(table.ncols()));
    extra.insert("layer_count".to_string(), json!(grammar_spec.layers.len()));
    extra.insert("axes_count".to_string(), json!(compiled_spec.axes.len()));
    extra.insert(
        "grid".to_string(),
        json!({
            "nrows": compiled_spec.grid.nrows,
            "ncols": compiled_spec.grid.ncols
        }),
    );
    if let Some(qa) = qa_summary {
        extra.insert("qa".to_string(), qa);
    }

    let output = render_and_package(
        &compiled_spec,
        provisional_id.clone(),
        format,
        dpi,
        transparent,
        output_path,
        return_content,
        allow_output_dir,
        Some(extra),
    )?;

    // Defer cache insertion until compilation, QA, rendering, and any sandboxed write succeed.
    let actual_id = cache.insert(compiled_spec);
    debug_assert_eq!(actual_id, provisional_id);

    Ok(output)
}
