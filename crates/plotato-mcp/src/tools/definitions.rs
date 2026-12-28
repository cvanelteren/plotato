use plotato_layout::{DEFAULT_MIN_CONTRAST, DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_SERIES_CONTRAST};
use serde_json::{Value, json};

use crate::schema::{SCHEMA_TOPICS, SUPPORTED_SCHEMA_LANGS};

fn schema_tool_def() -> Value {
    let mut topic_enum: Vec<Value> = SCHEMA_TOPICS.iter().map(|t| json!(t)).collect();
    topic_enum.push(Value::Null);
    let mut lang_enum: Vec<Value> = SUPPORTED_SCHEMA_LANGS.iter().map(|l| json!(l)).collect();
    lang_enum.push(Value::Null);

    json!({
        "name": "plotato_schema",
        "description": "Inspect Plotato's auto-derived FigureSpec 1.0 schema, series/layer/control/display_list/scale variants, built-in themes, journals, colormaps, curated palettes, geo projections, grammar, compose, datashade, streaming, WASM, CVD, and QA rules with optional multi-language idioms.",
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
                    "description": "Keyword search across schema topics, variants, projections, themes, journals, palettes, cycles, and colormaps."
                },
                "lang": {
                    "type": ["string", "null"],
                    "enum": lang_enum,
                    "description": "Optional target language for compact idioms ('json' default, 'python', 'rust', 'julia', 'r', 'ts')."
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
    })
}

fn exec_tool_def() -> Value {
    json!({
        "name": "plotato_exec",
        "description": "Unified token-efficient execution tool: render a FigureSpec 1.0 (`spec`), Arrow grammar (`grammar` + `data`), 2D `display_list`, patchwork `compose` tree, or incremental RFC 6902 `patch` on a cached `figure_id` to png, svg, pdf, typst, html, embed, tiff, or json with optional QA.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {
                    "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                    "description": "Declarative FigureSpec 1.0 JSON object or string."
                },
                "grammar": {
                    "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                    "description": "Declarative GrammarSpec JSON object or string."
                },
                "data": {
                    "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                    "description": "Columnar JSON table paired with `grammar` (optional when `grammar.data` is set)."
                },
                "display_list": {
                    "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                    "description": "DisplayList JSON appended onto `axes_id` (standalone or layered onto spec/grammar/compose/figure_id)."
                },
                "axes_id": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 1024,
                    "default": 0,
                    "description": "Target axes ID when attaching `display_list` (default 0)."
                },
                "display_list_label": {
                    "type": ["string", "null"],
                    "description": "Optional legend label for an attached `display_list`."
                },
                "compose": {
                    "description": "Patchwork compose layout: 1D/2D array, {hstack|vstack} tree, or options object {figures, abc?, suptitle?, collect_legends?, ...}."
                },
                "patch": {
                    "oneOf": [{"type": "array"}, {"type": "object"}, {"type": "string"}, {"type": "null"}],
                    "description": "RFC 6902 JSON Patch array of ops (or single op object) applied to `figure_id` or the created spec."
                },
                "figure_id": {
                    "type": ["string", "null"],
                    "description": "Cached figure_id to re-render or incrementally update with `patch` / `display_list`."
                },
                "fmt": {
                    "type": "string",
                    "enum": ["png", "svg", "pdf", "html", "embed", "typst", "tiff", "json"],
                    "default": "png",
                    "description": "Output format (default 'png'). Alias: `format`."
                },
                "format": {
                    "type": "string",
                    "enum": ["png", "svg", "pdf", "html", "embed", "typst", "tiff", "json"],
                    "description": "Alias for `fmt`."
                },
                "dpi": {
                    "type": ["number", "null"],
                    "exclusiveMinimum": 0,
                    "maximum": 1200,
                    "default": 150.0,
                    "description": "Rasterization DPI in (0, 1200] (default 150.0)."
                },
                "transparent": {
                    "type": "boolean",
                    "default": false
                },
                "output_path": {
                    "type": ["string", "null"],
                    "description": "Optional file path inside --allow-output-dir."
                },
                "return_content": {
                    "type": "boolean",
                    "default": true
                },
                "include_qa": {
                    "type": "boolean",
                    "default": false,
                    "description": "When true, run publication/CVD QA and attach a concise `qa` block."
                },
                "journal": {
                    "type": ["string", "null"],
                    "description": "Optional target journal preset when QA is enabled."
                },
                "strict": {
                    "type": "boolean",
                    "default": false
                },
                "cvd": {
                    "type": "boolean",
                    "default": true
                }
            },
            "additionalProperties": false
        }
    })
}

fn inspect_tool_def() -> Value {
    json!({
        "name": "plotato_inspect",
        "description": "Solve layout geometry and run all 13 pure-Rust publication QA & CVD accessibility rules on a cached figure_id or inline FigureSpec. Optionally renders a simulated CVD PNG preview.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "figure_id": {
                    "type": ["string", "null"],
                    "description": "Cached figure_id from plotato_exec, plotato_render, or plotato_compose. Mutually exclusive with spec."
                },
                "spec": {
                    "oneOf": [{"type": "object"}, {"type": "string"}, {"type": "null"}],
                    "description": "Inline FigureSpec JSON object or string. Mutually exclusive with figure_id."
                },
                "compact": {
                    "type": "boolean",
                    "default": false,
                    "description": "When true, return a concise token-efficient layout + QA summary."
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
    })
}

/// Return MCP `tools/list` definitions for the default token-efficient 3-tool mode.
pub fn tool_definitions_compact() -> Vec<Value> {
    vec![schema_tool_def(), exec_tool_def(), inspect_tool_def()]
}

/// Return MCP `tools/list` definitions for all 10 pure-Rust Plotato tools (`--all-tools`).
pub fn tool_definitions() -> Vec<Value> {
    vec![
        schema_tool_def(),
        exec_tool_def(),
        json!({
            "name": "plotato_render",
            "description": "Render a declarative FigureSpec JSON (schema_version=1) or cached figure_id directly in native Rust (zero Python) to PNG (fast CPU), SVG, PDF, HTML, embeddable HTML fragment, Typst, TIFF, or canonical JSON.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "spec": {
                        "oneOf": [{"type": "object"}, {"type": "string"}],
                        "description": "Declarative FigureSpec JSON object or JSON string. Mutually exclusive with figure_id."
                    },
                    "figure_id": {
                        "type": "string",
                        "description": "Cached figure_id returned by an earlier plotato_render, plotato_exec, or plotato_compose call. Mutually exclusive with spec."
                    },
                    "format": {
                        "type": "string",
                        "enum": ["png", "svg", "pdf", "html", "embed", "typst", "tiff", "json"],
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
                        "enum": ["png", "svg", "pdf", "html", "embed", "typst", "tiff", "json"],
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
        inspect_tool_def(),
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
                        "enum": ["png", "svg", "pdf", "html", "embed", "typst", "tiff", "json"],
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
