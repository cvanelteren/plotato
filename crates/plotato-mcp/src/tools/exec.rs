//! Unified token-efficient `plotato_exec` tool supporting `spec`, `grammar`,
//! `display_list`, `compose`, and incremental RFC 6902 `patch` + `figure_id`.

use std::path::Path;

use plotato::Figure;
use plotato_core::{DisplayList, FigureSpec, apply_json_patch_spec};
use plotato_grammar::{Table, compile_grammar};
use plotato_layout::{CheckOptions, check_figure_with};
use serde::Deserialize as _;
use serde_json::{Map, Value, json};

use super::compose::build_composed_spec;
use super::fast_patch::try_apply_patch_ops_fast;
use super::grammar::{parse_grammar_spec_value, parse_grammar_table_value};
use super::render::{OutputFormat, parse_figure_spec_value, render_and_package_figure};
use super::{
    DEFAULT_DPI, MAX_DPI, MAX_SPEC_BYTES, ToolError, ToolOutput, json_type_name,
    reject_unknown_keys, require_bool_default, require_dpi, require_optional_str,
    require_usize_default,
};
use crate::cache::FigureCache;

/// Normalize a patch `Value` (array of ops, single op object, or JSON string) and apply it
/// to a borrowed [`FigureSpec`], returning `(patched_spec, op_count)` with at most a single
/// `FigureSpec` clone on the fast path.
fn apply_patch_to_borrowed_spec(
    spec: &FigureSpec,
    patch_val: &Value,
) -> Result<(FigureSpec, usize), ToolError> {
    let owned_decoded: Value;
    let ops_slice: &[Value];
    let patch_arr_owned: Value;
    let patch_arr_ref: &Value;

    match patch_val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "patch JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            owned_decoded = serde_json::from_str(s)
                .map_err(|e| ToolError::validation(format!("Invalid patch JSON string: {e}")))?;
            match &owned_decoded {
                Value::Array(ops) => {
                    if ops.is_empty() {
                        return Err(ToolError::validation(
                            "patch array must contain at least one RFC 6902 operation.",
                        ));
                    }
                    ops_slice = ops.as_slice();
                    patch_arr_ref = &owned_decoded;
                }
                Value::Object(_) => {
                    patch_arr_owned = Value::Array(vec![owned_decoded]);
                    ops_slice = patch_arr_owned.as_array().map_or(&[], Vec::as_slice);
                    patch_arr_ref = &patch_arr_owned;
                }
                other => {
                    return Err(ToolError::validation(format!(
                        "patch must decode to a JSON array or single op object, got {}",
                        json_type_name(other)
                    )));
                }
            }
        }
        Value::Array(ops) => {
            if ops.is_empty() {
                return Err(ToolError::validation(
                    "patch array must contain at least one RFC 6902 operation.",
                ));
            }
            ops_slice = ops.as_slice();
            patch_arr_ref = patch_val;
        }
        Value::Object(_) => {
            patch_arr_owned = Value::Array(vec![patch_val.clone()]);
            ops_slice = patch_arr_owned.as_array().map_or(&[], Vec::as_slice);
            patch_arr_ref = &patch_arr_owned;
        }
        other => {
            return Err(ToolError::validation(format!(
                "patch must be an RFC 6902 array of ops, a single op object, or a JSON string, got {}",
                json_type_name(other)
            )));
        }
    }

    let op_count = ops_slice.len();
    if let Some(patched) = try_apply_patch_ops_fast(spec, ops_slice) {
        return Ok((patched, op_count));
    }

    let mut cloned = spec.clone();
    apply_json_patch_spec(&mut cloned, patch_arr_ref)
        .map_err(|e| ToolError::validation(format!("JSON Patch failed: {e}")))?;
    Ok((cloned, op_count))
}

/// Normalize and apply an RFC 6902 JSON Patch (array of ops, single op object, or JSON string)
/// to a [`FigureSpec`], returning the number of patch operations applied.
pub fn apply_patch_to_spec(spec: &mut FigureSpec, patch_val: &Value) -> Result<usize, ToolError> {
    let (patched, op_count) = apply_patch_to_borrowed_spec(spec, patch_val)?;
    *spec = patched;
    Ok(op_count)
}

fn parse_display_list_value(val: &Value) -> Result<DisplayList, ToolError> {
    let dl: DisplayList = match val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "display_list JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            serde_json::from_str(s)
                .map_err(|e| ToolError::validation(format!("Invalid DisplayList JSON: {e}")))?
        }
        Value::Object(_) => DisplayList::deserialize(val)
            .map_err(|e| ToolError::validation(format!("Invalid DisplayList: {e}")))?,
        other => {
            return Err(ToolError::validation(format!(
                "display_list must be a JSON object or string, got {}",
                json_type_name(other)
            )));
        }
    };
    dl.validate()
        .map_err(|e| ToolError::validation(format!("DisplayList validation failed: {e}")))?;
    Ok(dl)
}

fn build_compose_from_exec(
    compose_val: &Value,
    cache: &FigureCache,
) -> Result<(FigureSpec, Vec<String>), ToolError> {
    match compose_val {
        Value::Object(obj) if obj.contains_key("figures") => {
            reject_unknown_keys(
                obj,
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
                ],
                "plotato_exec.compose",
            )?;
            build_composed_spec(obj, cache)
        }
        Value::Array(_) | Value::Object(_) => {
            let mut wrapper = Map::new();
            wrapper.insert("figures".to_string(), compose_val.clone());
            build_composed_spec(&wrapper, cache)
        }
        other => Err(ToolError::validation(format!(
            "compose must be an array, tree object, or compose options object, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn handle_exec(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "spec",
            "grammar",
            "data",
            "display_list",
            "axes_id",
            "display_list_label",
            "compose",
            "patch",
            "figure_id",
            "fmt",
            "format",
            "dpi",
            "transparent",
            "output_path",
            "return_content",
            "include_qa",
            "journal",
            "strict",
            "cvd",
        ],
        "plotato_exec",
    )?;

    let spec_arg = args.get("spec").filter(|v| !v.is_null());
    let grammar_arg = args.get("grammar").filter(|v| !v.is_null());
    let compose_arg = args.get("compose").filter(|v| !v.is_null());
    let dl_arg = args.get("display_list").filter(|v| !v.is_null());
    let patch_arg = args.get("patch").filter(|v| !v.is_null());
    let fig_id_arg = require_optional_str(args, "figure_id")?;

    let primary_count = usize::from(spec_arg.is_some())
        + usize::from(grammar_arg.is_some())
        + usize::from(compose_arg.is_some())
        + usize::from(fig_id_arg.is_some());

    if primary_count > 1 {
        return Err(ToolError::validation(
            "Provide at most one primary input among `spec`, `grammar`, `compose`, and `figure_id`.",
        ));
    }
    if primary_count == 0 && dl_arg.is_none() {
        return Err(ToolError::validation(
            "Provide one of `spec`, `grammar`, `compose`, `display_list`, or `figure_id` (optionally with `patch`).",
        ));
    }
    if args.get("data").is_some_and(|v| !v.is_null()) && grammar_arg.is_none() {
        return Err(ToolError::validation(
            "`data` is only valid alongside `grammar`.",
        ));
    }

    let format = OutputFormat::parse_fmt_or_format(args)?;
    let transparent = require_bool_default(args, "transparent", false)?;
    let output_path = require_optional_str(args, "output_path")?;
    let return_content = require_bool_default(args, "return_content", true)?;
    let include_qa = require_bool_default(args, "include_qa", false)?;
    let journal = require_optional_str(args, "journal")?.map(ToOwned::to_owned);
    let strict = require_bool_default(args, "strict", false)?;
    let cvd = require_bool_default(args, "cvd", true)?;
    let axes_id = require_usize_default(args, "axes_id", 0, 0, 1024)?;
    let dl_label = require_optional_str(args, "display_list_label")?.map(ToOwned::to_owned);

    // Zero-clone fast path for unmodified cached `figure_id` re-renders (reuses cached LayoutResult).
    if let Some(fid) = fig_id_arg
        && patch_arg.is_none()
        && dl_arg.is_none()
    {
        let dpi = match args.get("dpi") {
            None | Some(Value::Null) => DEFAULT_DPI,
            Some(_) => require_dpi(args)?,
        };
        let output = {
            let cached_fig = cache.peek_figure(fid).ok_or_else(|| {
                ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
            })?;
            let spec = cached_fig.spec();
            let mut extra = Map::new();
            extra.insert("mode".to_string(), json!("render"));
            let run_qa = include_qa || journal.is_some() || strict;
            if run_qa {
                let qa_opts = CheckOptions {
                    journal,
                    strict,
                    cvd,
                    ..CheckOptions::default()
                };
                let report = check_figure_with(spec, &qa_opts)
                    .map_err(|e| ToolError::validation(format!("QA check failed: {e}")))?;
                extra.insert(
                    "qa".to_string(),
                    json!({
                        "ok": report.ok,
                        "score": report.score,
                        "errors": report.error_count,
                        "warnings": report.warning_count,
                        "info": report.info_count,
                        "journal": report.journal,
                        "findings": report.findings,
                        "summary_text": report.summary_text()
                    }),
                );
            }
            extra.insert("axes_count".to_string(), json!(spec.axes.len()));
            extra.insert(
                "grid".to_string(),
                json!({"nrows": spec.grid.nrows, "ncols": spec.grid.ncols}),
            );
            render_and_package_figure(
                cached_fig,
                fid.to_string(),
                format,
                dpi,
                transparent,
                output_path,
                return_content,
                allow_output_dir,
                Some(extra),
            )?
        };
        cache.touch(fid);
        return Ok(output);
    }

    let mut extra = Map::new();
    let mut touched_ids: Vec<String> = Vec::new();
    let mut needs_validate = false;
    let mut patch_applied = false;

    let mut spec: FigureSpec = if let Some(raw_spec) = spec_arg {
        extra.insert("mode".to_string(), json!("spec"));
        parse_figure_spec_value(raw_spec)?
    } else if let Some(raw_grammar) = grammar_arg {
        let g_spec = parse_grammar_spec_value(raw_grammar)?;
        let table = if let Some(data_val) = args.get("data").filter(|v| !v.is_null()) {
            parse_grammar_table_value(data_val)?
        } else if let Some(ref inline_data) = g_spec.data {
            Table::from_json_value(inline_data).map_err(|e| {
                ToolError::validation(format!("Invalid inline grammar.data table: {e}"))
            })?
        } else {
            return Err(ToolError::validation(
                "Provide columnar `data` (either top-level `data` or inline `grammar.data`).",
            ));
        };
        let compiled = compile_grammar(&table, &g_spec)
            .map_err(|e| ToolError::validation(format!("Grammar compilation failed: {e}")))?;
        extra.insert("mode".to_string(), json!("grammar"));
        extra.insert("table_rows".to_string(), json!(table.nrows()));
        extra.insert("table_cols".to_string(), json!(table.ncols()));
        extra.insert("layer_count".to_string(), json!(g_spec.layers.len()));
        compiled
    } else if let Some(raw_compose) = compose_arg {
        let (composed, used_ids) = build_compose_from_exec(raw_compose, cache)?;
        touched_ids.extend(used_ids);
        extra.insert("mode".to_string(), json!("compose"));
        needs_validate = true;
        composed
    } else if let Some(fid) = fig_id_arg {
        let cached = cache.peek(fid).ok_or_else(|| {
            ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
        })?;
        touched_ids.push(fid.to_string());
        extra.insert("parent_figure_id".to_string(), json!(fid));
        if let (Some(raw_patch), None) = (patch_arg, dl_arg) {
            // Single-clone path: apply patch directly from the borrowed cached spec.
            let (patched, ops) = apply_patch_to_borrowed_spec(cached, raw_patch)?;
            extra.insert("mode".to_string(), json!("patch"));
            extra.insert("patch_ops".to_string(), json!(ops));
            patch_applied = true;
            patched
        } else {
            extra.insert(
                "mode".to_string(),
                json!(if patch_arg.is_some() {
                    "patch"
                } else {
                    "display_list"
                }),
            );
            cached.clone()
        }
    } else {
        extra.insert("mode".to_string(), json!("display_list"));
        let mut fresh = FigureSpec::subplots(1, 1);
        fresh.size_in = Some((4.5, 3.2));
        fresh.dpi = DEFAULT_DPI;
        needs_validate = true;
        fresh
    };

    if let Some(raw_dl) = dl_arg {
        let dl = parse_display_list_value(raw_dl)?;
        let cmd_count = dl.commands.len();
        let axes_len = spec.axes.len();
        let ax = spec.axes_mut(axes_id).ok_or_else(|| {
            ToolError::validation(format!(
                "axes_id {axes_id} not found in figure (axes count: {axes_len})."
            ))
        })?;
        ax.add_display_list(dl, dl_label.as_deref(), None);
        extra.insert("display_list_commands".to_string(), json!(cmd_count));
        extra.insert("display_list_axes_id".to_string(), json!(axes_id));
        needs_validate = true;
    }

    if !patch_applied && let Some(raw_patch) = patch_arg {
        let ops = apply_patch_to_spec(&mut spec, raw_patch)?;
        extra.insert("patch_ops".to_string(), json!(ops));
        needs_validate = false;
    }

    if needs_validate {
        spec.validate()
            .map_err(|e| ToolError::validation(format!("FigureSpec validation failed: {e}")))?;
    }

    let dpi = match args.get("dpi") {
        None | Some(Value::Null) => {
            if grammar_arg.is_some()
                && spec.dpi.is_finite()
                && spec.dpi > 0.0
                && spec.dpi <= MAX_DPI
            {
                spec.dpi
            } else {
                DEFAULT_DPI
            }
        }
        Some(_) => require_dpi(args)?,
    };

    let run_qa = include_qa || journal.is_some() || strict;
    if run_qa {
        let qa_opts = CheckOptions {
            journal,
            strict,
            cvd,
            ..CheckOptions::default()
        };
        let report = check_figure_with(&spec, &qa_opts)
            .map_err(|e| ToolError::validation(format!("QA check failed: {e}")))?;
        extra.insert(
            "qa".to_string(),
            json!({
                "ok": report.ok,
                "score": report.score,
                "errors": report.error_count,
                "warnings": report.warning_count,
                "info": report.info_count,
                "journal": report.journal,
                "findings": report.findings,
                "summary_text": report.summary_text()
            }),
        );
    }

    extra.insert("axes_count".to_string(), json!(spec.axes.len()));
    extra.insert(
        "grid".to_string(),
        json!({"nrows": spec.grid.nrows, "ncols": spec.grid.ncols}),
    );

    let figure_id = cache.peek_next_id();
    let fig = Figure::from_spec(spec);

    let output = render_and_package_figure(
        &fig,
        figure_id.clone(),
        format,
        dpi,
        transparent,
        output_path,
        return_content,
        allow_output_dir,
        Some(extra),
    )?;

    for tid in &touched_ids {
        cache.touch(tid);
    }
    let actual = cache.insert_figure(fig);
    debug_assert_eq!(actual, figure_id);

    Ok(output)
}
