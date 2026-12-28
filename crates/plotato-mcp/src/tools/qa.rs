use std::borrow::Cow;
use std::path::Path;
use std::str::FromStr;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use plotato::{CachedLayoutExt as _, Figure};
use plotato_core::{figure_spec_json_schema, validate_figure_spec_json};
use plotato_layout::{
    CheckOptions, DEFAULT_MIN_CONTRAST, DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_SERIES_CONTRAST,
    JournalQaSpec, LayoutResult, check_figure_with, list_journal_qa_presets,
    resolve_journal_qa_spec, solve_layout,
};
use plotato_style::CvdType;
use serde_json::{Map, Value, json};

use super::render::{
    OutputFormat, parse_figure_spec_value, png_dimensions, render_and_package_figure, round3,
};
use super::{
    MAX_SPEC_BYTES, ToolError, ToolOutput, json_type_name, reject_unknown_keys,
    require_bool_default, require_dpi, require_f64_default, require_optional_f64,
    require_optional_str,
};
use crate::cache::FigureCache;

// ---------------------------------------------------------------------------
// Tool 4: plotato_inspect
// ---------------------------------------------------------------------------

pub(super) fn count_axes_series_recursive(ax: &plotato_core::AxesSpec) -> usize {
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

pub(super) fn parse_custom_journal(
    args: &Map<String, Value>,
) -> Result<Option<JournalQaSpec>, ToolError> {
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

pub(super) fn parse_qa_check_options(args: &Map<String, Value>) -> Result<CheckOptions, ToolError> {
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

/// Run canonical Rust layout solving and publication/CVD QA on a validated [`FigureSpec`],
/// returning a structured JSON payload (full or token-efficient `compact` form).
pub fn inspect_spec_value(
    spec: &plotato_core::FigureSpec,
    check_opts: &CheckOptions,
    compact: bool,
) -> Result<Value, ToolError> {
    let layout =
        solve_layout(spec).map_err(|e| ToolError::runtime(format!("Layout solve failed: {e}")))?;
    inspect_spec_value_with_layout(spec, &layout, check_opts, compact)
}

fn inspect_spec_value_with_layout(
    spec: &plotato_core::FigureSpec,
    layout: &LayoutResult,
    check_opts: &CheckOptions,
    compact: bool,
) -> Result<Value, ToolError> {
    let report = check_figure_with(spec, check_opts)
        .map_err(|e| ToolError::validation(format!("Inspection failed: {e}")))?;

    let total_series: usize = spec.axes.iter().map(count_axes_series_recursive).sum();
    let width_in = round3(layout.figure_width_pt / 72.0);
    let height_in = round3(layout.figure_height_pt / 72.0);

    if compact {
        let axes_compact: Vec<Value> = layout
            .axes
            .iter()
            .map(|ax_l| {
                let ax_spec = spec.axes_ref(ax_l.axes_id);
                let mut m = Map::new();
                m.insert("id".to_string(), json!(ax_l.axes_id));
                if let Some(title) = ax_spec.and_then(|a| a.config.title.as_deref()) {
                    m.insert("title".to_string(), json!(title));
                }
                m.insert(
                    "series".to_string(),
                    json!(ax_spec.map(count_axes_series_recursive).unwrap_or(0)),
                );
                m.insert("x".to_string(), json!([ax_l.x_bounds.0, ax_l.x_bounds.1]));
                m.insert("y".to_string(), json!([ax_l.y_bounds.0, ax_l.y_bounds.1]));
                Value::Object(m)
            })
            .collect();

        let mut payload = json!({
            "ok": report.ok,
            "score": report.score,
            "errors": report.error_count,
            "warnings": report.warning_count,
            "info": report.info_count,
            "size_in": [width_in, height_in],
            "axes_count": layout.axes.len(),
            "series_count": total_series,
            "axes": axes_compact,
            "summary": report.summary,
            "summary_text": report.summary_text()
        });
        if let Some(ref j) = report.journal {
            payload["journal"] = json!(j);
        }
        if !report.findings.is_empty() {
            payload["findings"] = json!(report.findings);
        }
        return Ok(payload);
    }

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

    Ok(json!({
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
            "width_in": width_in,
            "height_in": height_in,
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
        "summary": report.summary,
        "summary_text": report.summary_text()
    }))
}

pub(super) fn handle_inspect(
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
            "compact",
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
    let compact = require_bool_default(args, "compact", false)?;
    let simulate_cvd = match require_optional_str(args, "simulate_cvd")? {
        Some(raw) => Some(CvdType::from_str(raw).map_err(|e| {
            ToolError::validation(format!(
                "Invalid simulate_cvd {raw:?}: {e} (expected protanopia, deuteranopia, tritanopia, or achromatopsia)"
            ))
        })?),
        None => None,
    };
    let dpi = require_dpi(args)?;

    let t0 = Instant::now();
    let cvd_severity = check_opts.cvd_severity;

    let (mut payload, cvd_image_block) = {
        let fig_cow: Cow<'_, Figure> = if let Some(raw_spec) = spec_arg {
            Cow::Owned(Figure::from_spec(parse_figure_spec_value(raw_spec)?))
        } else if let Some(fid) = fig_id_arg {
            let cached = cache.peek_figure(fid).ok_or_else(|| {
                ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
            })?;
            Cow::Borrowed(cached)
        } else {
            return Err(ToolError::validation(
                "Provide exactly one of `figure_id` or `spec`.",
            ));
        };

        let layout = fig_cow
            .cached_layout()
            .map_err(|e| ToolError::runtime(format!("Layout solve failed: {e}")))?;
        let mut payload =
            inspect_spec_value_with_layout(fig_cow.spec(), &layout, &check_opts, compact)?;

        if let Some(fid) = fig_id_arg {
            payload["figure_id"] = json!(fid);
        }

        let mut cvd_image_block: Option<Value> = None;
        if let Some(cvd_mode) = simulate_cvd {
            let png = fig_cow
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
        (payload, cvd_image_block)
    };

    // Only promote cached figure recency after all inspection & optional CVD rendering succeed.
    if let Some(fid) = fig_id_arg {
        cache.touch(fid);
    }

    payload["inspect_ms"] = json!(round3(t0.elapsed().as_secs_f64() * 1000.0));

    let mut content = Vec::with_capacity(2);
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

pub(super) fn handle_validate_figure_spec(
    args: &Map<String, Value>,
) -> Result<ToolOutput, ToolError> {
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

pub(super) fn handle_check_figure_qa(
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
    let t0 = Instant::now();
    let mut payload = {
        let spec_cow: Cow<'_, plotato_core::FigureSpec> = if let Some(raw_spec) = spec_arg {
            Cow::Owned(parse_figure_spec_value(raw_spec)?)
        } else if let Some(fid) = fig_id_arg {
            let cached = cache.peek(fid).ok_or_else(|| {
                ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
            })?;
            Cow::Borrowed(cached)
        } else {
            return Err(ToolError::validation(
                "Provide exactly one of `figure_id` or `spec`.",
            ));
        };

        let report = check_figure_with(&spec_cow, &check_opts)
            .map_err(|e| ToolError::validation(format!("QA check failed: {e}")))?;

        let summary_text = report.summary_text();
        json!({
            "ok": report.ok,
            "strict": report.strict,
            "score": report.score,
            "error_count": report.error_count,
            "warning_count": report.warning_count,
            "info_count": report.info_count,
            "journal": report.journal,
            "spec_version": spec_cow.spec_version,
            "schema_version": spec_cow.schema_version,
            "issues": report.findings,
            "findings": report.findings,
            "summary": report.summary,
            "summary_text": summary_text,
            "qa_ms": round3(t0.elapsed().as_secs_f64() * 1000.0)
        })
    };

    if let Some(fid) = fig_id_arg {
        cache.touch(fid);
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

pub(super) fn handle_render_figure_svg(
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

    if let Some(raw_spec) = spec_arg {
        let fig = Figure::from_spec(parse_figure_spec_value(raw_spec)?);
        let figure_id = cache.peek_next_id();
        let dpi = fig.spec().dpi;
        let output = render_and_package_figure(
            &fig,
            figure_id.clone(),
            OutputFormat::Svg,
            dpi,
            transparent,
            output_path,
            return_content,
            allow_output_dir,
            None,
        )?;
        let actual_id = cache.insert_figure(fig);
        debug_assert_eq!(actual_id, figure_id);
        Ok(output)
    } else if let Some(fid) = fig_id_arg {
        let output = {
            let cached = cache.peek_figure(fid).ok_or_else(|| {
                ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
            })?;
            render_and_package_figure(
                cached,
                fid.to_string(),
                OutputFormat::Svg,
                cached.spec().dpi,
                transparent,
                output_path,
                return_content,
                allow_output_dir,
                None,
            )?
        };
        cache.touch(fid);
        Ok(output)
    } else {
        Err(ToolError::validation(
            "Provide exactly one of `spec` or `figure_id`.",
        ))
    }
}

// ---------------------------------------------------------------------------
// Tool 8: list_journal_presets
// ---------------------------------------------------------------------------

pub(super) fn handle_list_journal_presets(
    args: &Map<String, Value>,
) -> Result<ToolOutput, ToolError> {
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
