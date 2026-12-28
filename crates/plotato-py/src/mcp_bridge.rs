//! Thin PyO3 bridge exposing `plotato-mcp`'s unified pure-Rust schema, patch,
//! exec, and inspection core to `plotato.codemode`.

use std::path::Path;

use plotato_core::FigureSpec;
use plotato_layout::CheckOptions;
use plotato_mcp::{
    FigureCache, ToolError, apply_patch_to_spec, call_tool, inspect_spec_value,
    query_schema_with_lang, tool_definitions, tool_definitions_compact,
};
use pyo3::exceptions::{PyKeyError, PyPermissionError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::{Map, Value, json};

fn map_tool_err(err: ToolError) -> PyErr {
    match err {
        ToolError::UnknownTool(msg) => PyValueError::new_err(msg),
        ToolError::Execution {
            error_type,
            message,
        } => match error_type {
            "ValidationError" => PyValueError::new_err(message),
            "NotFoundError" => PyKeyError::new_err(message),
            "PermissionError" => PyPermissionError::new_err(message),
            _ => PyRuntimeError::new_err(message),
        },
    }
}

/// Query Plotato's unified auto-derived Rust MCP schema with optional language idioms.
///
/// Parameters
/// ----------
/// topic : str or None, optional
///     Schema topic name (e.g. ``"overview"``, ``"spec"``, ``"series"``, ``"layers"``,
///     ``"controls"``, ``"display_list"``, ``"geo"``, ``"grammar"``, ``"lint"``).
/// query : str or None, optional
///     Case-insensitive keyword search across all schema topics, variants, projections,
///     themes, journals, palettes, cycles, and colormaps.
/// limit : int, default 50
///     Maximum number of search or colormap items returned (clamped to ``1..=200``).
/// lang : str or None, optional
///     Optional target language for compact idioms (``"json"``, ``"python"``, ``"rust"``,
///     ``"julia"``, ``"r"``, ``"ts"``).
///
/// Returns
/// -------
/// str
///     JSON-encoded schema payload produced by ``plotato-mcp``.
#[pyfunction]
#[pyo3(signature = (topic = None, query = None, limit = 50, lang = None))]
pub(crate) fn mcp_query_schema_json(
    topic: Option<&str>,
    query: Option<&str>,
    limit: usize,
    lang: Option<&str>,
) -> PyResult<String> {
    let clamped = limit.clamp(1, 200);
    let doc = query_schema_with_lang(topic, query, clamped, lang).map_err(PyValueError::new_err)?;
    serde_json::to_string(&doc).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Apply an RFC 6902 JSON Patch (array of ops or single op object) to a ``FigureSpec`` JSON string.
///
/// Parameters
/// ----------
/// spec_json : str
///     Serialized ``FigureSpec 1.0`` JSON document to patch.
/// patch_json : str
///     Serialized RFC 6902 JSON Patch array or single operation object.
///
/// Returns
/// -------
/// str
///     Canonical validated ``FigureSpec 1.0`` JSON string after applying the patch.
#[pyfunction]
pub(crate) fn mcp_apply_patch_json(spec_json: &str, patch_json: &str) -> PyResult<String> {
    let mut spec = FigureSpec::from_json(spec_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid FigureSpec JSON: {e}")))?;
    let patch_val: Value = serde_json::from_str(patch_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid patch JSON: {e}")))?;
    apply_patch_to_spec(&mut spec, &patch_val).map_err(map_tool_err)?;
    spec.validate()
        .map_err(|e| PyValueError::new_err(format!("Patched FigureSpec validation failed: {e}")))?;
    spec.to_json()
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Inspect a ``FigureSpec 1.0`` JSON string using ``plotato-mcp``'s canonical Rust layout and QA engine.
///
/// Parameters
/// ----------
/// spec_json : str
///     Serialized ``FigureSpec 1.0`` JSON document.
/// cvd : bool, default True
///     When ``True``, run CVD palette separability and rainbow colormap checks.
/// journal : str or None, optional
///     Optional target journal preset (e.g. ``"nature"``, ``"science"``, ``"pnas"``).
/// strict : bool, default False
///     When ``True``, warnings also fail ``ok``.
/// compact : bool, default False
///     When ``True``, return the concise token-efficient inspection payload.
///
/// Returns
/// -------
/// str
///     JSON-encoded inspection report containing solved layout geometry and QA findings.
#[pyfunction]
#[pyo3(signature = (spec_json, cvd = true, journal = None, strict = false, compact = false))]
pub(crate) fn mcp_inspect_spec_json(
    spec_json: &str,
    cvd: bool,
    journal: Option<&str>,
    strict: bool,
    compact: bool,
) -> PyResult<String> {
    let spec = FigureSpec::from_json(spec_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid FigureSpec JSON: {e}")))?;
    spec.validate()
        .map_err(|e| PyValueError::new_err(format!("FigureSpec validation failed: {e}")))?;
    let opts = CheckOptions {
        journal: journal.map(ToOwned::to_owned),
        strict,
        cvd,
        ..CheckOptions::default()
    };
    let payload = inspect_spec_value(&spec, &opts, compact).map_err(map_tool_err)?;
    serde_json::to_string(&payload).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Execute a stateless ``plotato_exec`` tool call directly in ``plotato-mcp``'s pure-Rust core.
///
/// Parameters
/// ----------
/// args_json : str
///     JSON object string matching ``plotato_exec`` arguments (``spec``, ``grammar`` + ``data``,
///     ``display_list``, ``compose``, ``patch``, ``fmt``, ``dpi``, ``include_qa``, etc.).
/// allow_output_dir : str or None, optional
///     Optional sandbox root directory permitting ``output_path`` atomic writes.
///
/// Returns
/// -------
/// str
///     JSON string containing ``{"content": [...], "spec_json": "..."}`` for the executed figure.
#[pyfunction]
#[pyo3(signature = (args_json, allow_output_dir = None))]
pub(crate) fn mcp_exec_json(args_json: &str, allow_output_dir: Option<&str>) -> PyResult<String> {
    let decoded: Value = serde_json::from_str(args_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid args_json: {e}")))?;
    let Some(args_map): Option<&Map<String, Value>> = decoded.as_object() else {
        return Err(PyValueError::new_err(
            "args_json must decode to a JSON object.",
        ));
    };
    let mut cache = FigureCache::new(1);
    let allow_path = allow_output_dir.map(Path::new);
    let output =
        call_tool("plotato_exec", args_map, &mut cache, allow_path).map_err(map_tool_err)?;
    let spec_json = cache.peek("fig_1").and_then(|spec| spec.to_json().ok());
    let envelope = json!({
        "content": output.content,
        "spec_json": spec_json
    });
    serde_json::to_string(&envelope).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Return ``plotato-mcp``'s canonical JSON tool definitions as a JSON array string.
///
/// Parameters
/// ----------
/// compact : bool, default False
///     When ``True``, return only the 3 compact tools (``plotato_schema``, ``plotato_exec``,
///     ``plotato_inspect``); otherwise return all 10 native tools.
///
/// Returns
/// -------
/// str
///     JSON array string of MCP tool definition objects.
#[pyfunction]
#[pyo3(signature = (compact = false))]
pub(crate) fn mcp_tool_definitions_json(compact: bool) -> PyResult<String> {
    let defs = if compact {
        tool_definitions_compact()
    } else {
        tool_definitions()
    };
    serde_json::to_string(&defs).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

pub(crate) fn register_mcp_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mcp_query_schema_json, m)?)?;
    m.add_function(wrap_pyfunction!(mcp_apply_patch_json, m)?)?;
    m.add_function(wrap_pyfunction!(mcp_inspect_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(mcp_exec_json, m)?)?;
    m.add_function(wrap_pyfunction!(mcp_tool_definitions_json, m)?)?;
    Ok(())
}
