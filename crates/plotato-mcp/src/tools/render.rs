use std::borrow::Cow;
use std::path::Path;
use std::time::Instant;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use plotato::{CachedLayoutExt as _, Figure};
use plotato_core::{FigureSpec, TiffCompression, TiffEncodeOptions, encode_rgba_tiff_bytes};
use plotato_style::Color;
use serde::Deserialize as _;
use serde_json::{Map, Value, json};

use super::{
    MAX_INLINE_TEXT_BYTES, MAX_SPEC_BYTES, ToolError, ToolOutput, json_type_name,
    reject_unknown_keys, require_bool_default, require_dpi, require_optional_str,
    require_usize_default,
};
use crate::cache::FigureCache;
use crate::sandbox::write_sandboxed_file;
use crate::schema::query_schema_with_lang;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OutputFormat {
    Png,
    Svg,
    Pdf,
    Html,
    Embed,
    Typst,
    Tiff,
    Json,
}

impl OutputFormat {
    pub(super) fn parse_str(raw: &str) -> Result<Self, ToolError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "png" => Ok(Self::Png),
            "svg" => Ok(Self::Svg),
            "pdf" => Ok(Self::Pdf),
            "html" => Ok(Self::Html),
            "embed" | "embed_html" => Ok(Self::Embed),
            "typst" | "typ" => Ok(Self::Typst),
            "tiff" | "tif" => Ok(Self::Tiff),
            "json" => Ok(Self::Json),
            other => Err(ToolError::validation(format!(
                "Unsupported format {other:?}; expected one of: png, svg, pdf, html, embed, typst, tiff, json"
            ))),
        }
    }

    pub(super) fn parse(args: &Map<String, Value>) -> Result<Self, ToolError> {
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
        Self::parse_str(raw)
    }

    pub(super) fn parse_fmt_or_format(args: &Map<String, Value>) -> Result<Self, ToolError> {
        let fmt_val = args.get("fmt").filter(|v| !v.is_null());
        let format_val = args.get("format").filter(|v| !v.is_null());
        if fmt_val.is_some() && format_val.is_some() {
            return Err(ToolError::validation(
                "Provide at most one of `fmt` or `format`, not both.",
            ));
        }
        let chosen = fmt_val.or(format_val);
        let raw = match chosen {
            None => "png",
            Some(Value::String(s)) => s.as_str(),
            Some(other) => {
                return Err(ToolError::validation(format!(
                    "fmt must be a string, got {}",
                    json_type_name(other)
                )));
            }
        };
        Self::parse_str(raw)
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Svg => "svg",
            Self::Pdf => "pdf",
            Self::Html => "html",
            Self::Embed => "embed",
            Self::Typst => "typst",
            Self::Tiff => "tiff",
            Self::Json => "json",
        }
    }

    pub(super) fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Svg => "image/svg+xml",
            Self::Pdf => "application/pdf",
            Self::Html | Self::Embed => "text/html",
            Self::Typst => "text/plain",
            Self::Tiff => "image/tiff",
            Self::Json => "application/json",
        }
    }
}

/// Estimate the compact JSON serialized byte length of `val`, short-circuiting as soon as
/// `limit` is exceeded so large JSON object payloads can be bounds-checked without serializing
/// them to a `String`.
pub(super) fn json_value_exceeds_bytes(val: &Value, limit: usize) -> bool {
    fn walk(v: &Value, rem: &mut usize) -> bool {
        let cost = match v {
            Value::Null => 4,
            Value::Bool(true) => 4,
            Value::Bool(false) => 5,
            Value::Number(_) => 8,
            Value::String(s) => s.len().saturating_add(2),
            Value::Array(arr) => {
                if *rem < 2 {
                    return true;
                }
                *rem -= 2;
                for (i, elem) in arr.iter().enumerate() {
                    if i > 0 {
                        if *rem == 0 {
                            return true;
                        }
                        *rem -= 1;
                    }
                    if walk(elem, rem) {
                        return true;
                    }
                }
                return false;
            }
            Value::Object(map) => {
                if *rem < 2 {
                    return true;
                }
                *rem -= 2;
                for (i, (k, elem)) in map.iter().enumerate() {
                    let overhead = k.len().saturating_add(3 + usize::from(i > 0));
                    if *rem < overhead {
                        return true;
                    }
                    *rem -= overhead;
                    if walk(elem, rem) {
                        return true;
                    }
                }
                return false;
            }
        };
        if *rem < cost {
            true
        } else {
            *rem -= cost;
            false
        }
    }
    let mut rem = limit;
    walk(val, &mut rem)
}

pub(super) fn parse_figure_spec_value(val: &Value) -> Result<FigureSpec, ToolError> {
    let spec = match val {
        Value::String(s) => {
            if s.len() > MAX_SPEC_BYTES {
                return Err(ToolError::validation(format!(
                    "FigureSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            let trimmed = s.trim_start();
            if !trimmed.starts_with('{') {
                // Verify whether it is valid non-object JSON or syntax error for exact diagnostics.
                serde_json::from_str::<Value>(s).map_err(|e| {
                    ToolError::validation(format!("Invalid FigureSpec JSON string: {e}"))
                })?;
                return Err(ToolError::validation(
                    "FigureSpec JSON must decode to a JSON object.",
                ));
            }
            serde_json::from_str::<FigureSpec>(s)
                .map_err(|e| ToolError::validation(format!("Invalid FigureSpec: {e}")))?
        }
        Value::Object(_) => {
            if json_value_exceeds_bytes(val, MAX_SPEC_BYTES) {
                return Err(ToolError::validation(format!(
                    "FigureSpec JSON exceeds maximum allowed size ({MAX_SPEC_BYTES} bytes)."
                )));
            }
            FigureSpec::deserialize(val)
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

pub(super) fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() >= 24 && &bytes[..8] == b"\x89PNG\r\n\x1a\n" {
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        Some((w, h))
    } else {
        None
    }
}

pub(super) fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub(super) fn apply_transparent_background(spec: &mut FigureSpec) {
    let clear = Color::rgba(0.0, 0.0, 0.0, 0.0);
    spec.theme.figure_facecolor = clear;
    if let Some(ref mut ov) = spec.theme_override {
        ov.figure_facecolor = Some(clear);
    }
}

// ---------------------------------------------------------------------------
// Tool 1: plotato_schema
// ---------------------------------------------------------------------------

pub(super) fn handle_schema(args: &Map<String, Value>) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(args, &["topic", "query", "limit", "lang"], "plotato_schema")?;
    let topic = require_optional_str(args, "topic")?;
    let query = require_optional_str(args, "query")?;
    let limit = require_usize_default(args, "limit", 50, 1, 200)?;
    let lang = require_optional_str(args, "lang")?;

    let doc = query_schema_with_lang(topic, query, limit, lang).map_err(ToolError::validation)?;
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
pub(super) fn render_and_package_figure(
    fig: &Figure,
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

    let render_fig: Cow<'_, Figure> = if transparent {
        let mut cloned = fig.spec().clone();
        apply_transparent_background(&mut cloned);
        Cow::Owned(Figure::from_spec(cloned))
    } else {
        Cow::Borrowed(fig)
    };

    let layout = render_fig
        .cached_layout()
        .map_err(|e| ToolError::runtime(format!("Layout error: {e}")))?;
    let width_in = round3(layout.figure_width_pt / 72.0);
    let height_in = round3(layout.figure_height_pt / 72.0);
    let spec = fig.spec();

    enum RenderedPayload {
        Png {
            bytes: Vec<u8>,
            width_px: u32,
            height_px: u32,
        },
        Binary {
            bytes: Vec<u8>,
            label: &'static str,
            width_px: Option<u32>,
            height_px: Option<u32>,
        },
        Text(String),
    }

    let payload = match format {
        OutputFormat::Png => {
            let bytes = render_fig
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
            let svg = render_fig
                .to_svg()
                .map_err(|e| ToolError::runtime(format!("SVG render failed: {e}")))?;
            RenderedPayload::Text(svg)
        }
        OutputFormat::Pdf => {
            let pdf = render_fig
                .to_pdf()
                .map_err(|e| ToolError::runtime(format!("PDF render failed: {e}")))?;
            RenderedPayload::Binary {
                bytes: pdf,
                label: "PDF",
                width_px: None,
                height_px: None,
            }
        }
        OutputFormat::Html => {
            let html = render_fig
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
            let embed = render_fig
                .to_embed_html_with_options(true, fc)
                .map_err(|e| ToolError::runtime(format!("Embed HTML render failed: {e}")))?;
            RenderedPayload::Text(embed)
        }
        OutputFormat::Typst => {
            let typst = render_fig
                .to_typst()
                .map_err(|e| ToolError::runtime(format!("Typst render failed: {e}")))?;
            RenderedPayload::Text(typst)
        }
        OutputFormat::Tiff => {
            let rgba = render_fig
                .to_rgba_cpu(dpi)
                .map_err(|e| ToolError::runtime(format!("TIFF rasterization failed: {e}")))?;
            let tiff_opts = TiffEncodeOptions {
                dpi,
                compression: TiffCompression::Deflate,
                include_alpha: transparent,
            };
            let tiff = encode_rgba_tiff_bytes(
                &rgba.pixels,
                rgba.width as usize,
                rgba.height as usize,
                tiff_opts,
            )
            .map_err(|e| ToolError::runtime(format!("TIFF encoding failed: {e}")))?;
            RenderedPayload::Binary {
                bytes: tiff,
                label: "TIFF",
                width_px: Some(rgba.width),
                height_px: Some(rgba.height),
            }
        }
        OutputFormat::Json => {
            let json_text = render_fig
                .to_json()
                .map_err(|e| ToolError::runtime(format!("JSON serialization failed: {e}")))?;
            RenderedPayload::Text(json_text)
        }
    };

    let raw_bytes: &[u8] = match &payload {
        RenderedPayload::Png { bytes, .. } | RenderedPayload::Binary { bytes, .. } => {
            bytes.as_slice()
        }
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
        RenderedPayload::Binary {
            bytes,
            label,
            width_px,
            height_px,
        } => {
            if let Some(w) = width_px {
                meta.insert("width_px".to_string(), json!(w));
            }
            if let Some(h) = height_px {
                meta.insert("height_px".to_string(), json!(h));
            }
            if return_content {
                if bytes.len() <= MAX_INLINE_TEXT_BYTES {
                    meta.insert("data_base64".to_string(), json!(BASE64_STD.encode(&bytes)));
                } else {
                    meta.insert("truncated".to_string(), json!(true));
                    meta.insert(
                        "truncation_note".to_string(),
                        json!(format!(
                            "{label} output ({} bytes) exceeded inline limit ({MAX_INLINE_TEXT_BYTES} bytes); pass output_path with --allow-output-dir to write full file.",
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

pub(super) fn handle_render(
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

    if let Some(raw_spec) = spec_arg {
        let fig = Figure::from_spec(parse_figure_spec_value(raw_spec)?);
        let figure_id = cache.peek_next_id();
        let output = render_and_package_figure(
            &fig,
            figure_id.clone(),
            format,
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
                format,
                dpi,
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
