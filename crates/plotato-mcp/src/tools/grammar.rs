use std::path::Path;

use plotato_grammar::{GrammarSpec, Table, compile_grammar};
use plotato_layout::{CheckOptions, check_figure_with};
use serde_json::{Map, Value, json};

use super::render::{OutputFormat, render_and_package};
use super::{
    DEFAULT_DPI, MAX_DPI, MAX_SPEC_BYTES, ToolError, ToolOutput, json_type_name,
    reject_unknown_keys, require_bool_default, require_dpi, require_optional_str,
};
use crate::cache::FigureCache;

// ---------------------------------------------------------------------------
// Tool 9: plotato_render_grammar
// ---------------------------------------------------------------------------

pub(super) fn parse_grammar_spec_value(val: &Value) -> Result<GrammarSpec, ToolError> {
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

pub(super) fn parse_grammar_table_value(val: &Value) -> Result<Table, ToolError> {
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

pub(super) fn handle_render_grammar(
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
