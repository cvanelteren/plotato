//! JSON Schema 2020-12 export and round-trip validation for `FigureSpec` 1.0.

use super::{FIGURE_SPEC_SCHEMA_VERSION, FIGURE_SPEC_VERSION, FigureSpec};
use crate::CoreError;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Single schema or structural validation error for a serialized `FigureSpec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecValidationIssue {
    /// JSON Pointer or field path describing where validation failed (e.g. `"/spec_version"`, `"$"`).
    pub path: String,
    /// Human-readable diagnostic message.
    pub message: String,
}

/// Structured validation report produced by [`validate_figure_spec_json`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecValidationReport {
    /// Whether the input JSON is a valid, round-trippable `FigureSpec` 1.0 document.
    pub valid: bool,
    /// Declared or resolved `spec_version` string (e.g. `"1.0"`).
    pub spec_version: Option<String>,
    /// Declared or resolved integer `schema_version` (e.g. `1`).
    pub schema_version: Option<u32>,
    /// Validation errors (empty when `valid == true`).
    pub errors: Vec<SpecValidationIssue>,
    /// Number of top-level axes in the validated figure (0 if invalid).
    pub axes_count: usize,
    /// Total number of series across all axes and nested twins/panels/insets (0 if invalid).
    pub series_count: usize,
    /// Number of top-level guides (legends and colorbars) in the validated figure (0 if invalid).
    pub guide_count: usize,
}

impl SpecValidationReport {
    /// Serialize this report to compact JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string(self)
    }

    /// Serialize this report to pretty-printed JSON.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

fn count_series_recursive(ax: &super::AxesSpec) -> usize {
    let mut n = ax.series.len();
    if let Some(ref tx) = ax.twin_x {
        n += count_series_recursive(tx);
    }
    if let Some(ref ty) = ax.twin_y {
        n += count_series_recursive(ty);
    }
    for et in &ax.extra_twins {
        n += count_series_recursive(et);
    }
    for p in &ax.panels {
        n += count_series_recursive(&p.axes);
    }
    for i in &ax.insets {
        n += count_series_recursive(&i.axes);
    }
    n
}

/// Export a formal JSON Schema (Draft 2020-12) describing `FigureSpec` 1.0.
pub fn figure_spec_json_schema() -> Value {
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://plotato.dev/schemas/figure-spec-1.0.schema.json",
        "title": "Plotato FigureSpec 1.0",
        "description": "Declarative, versioned scene-graph specification for a Plotato publication figure.",
        "type": "object",
        "required": ["theme", "dpi", "grid", "axes", "guides"],
        "properties": {
            "spec_version": {
                "type": "string",
                "const": FIGURE_SPEC_VERSION,
                "default": FIGURE_SPEC_VERSION,
                "description": "Semantic FigureSpec format version string (\"1.0\")."
            },
            "schema_version": {
                "type": "integer",
                "const": FIGURE_SPEC_SCHEMA_VERSION,
                "default": FIGURE_SPEC_SCHEMA_VERSION,
                "description": "Integer schema version matching FigureSpec 1.0 (1)."
            },
            "theme": {
                "$ref": "#/$defs/Theme"
            },
            "size_in": {
                "oneOf": [
                    { "type": "null" },
                    {
                        "type": "array",
                        "prefixItems": [
                            { "type": "number", "exclusiveMinimum": 0 },
                            { "type": "number", "exclusiveMinimum": 0 }
                        ],
                        "minItems": 2,
                        "maxItems": 2
                    }
                ],
                "description": "Optional explicit figure dimensions [width_in, height_in] in inches."
            },
            "dpi": {
                "type": "number",
                "exclusiveMinimum": 0,
                "description": "Default rasterization resolution in dots per inch."
            },
            "grid": {
                "$ref": "#/$defs/GridSpec"
            },
            "axes": {
                "type": "array",
                "items": { "$ref": "#/$defs/AxesSpec" },
                "description": "Top-level subplot axes in the figure."
            },
            "guides": {
                "type": "array",
                "items": { "$ref": "#/$defs/GuideSpec" },
                "description": "Legends and colorbars attached to axes, grid spans, or the figure."
            },
            "suptitle": {
                "type": ["string", "null"],
                "description": "Optional figure-level super-title."
            },
            "suptitle_color": {
                "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/Color" }]
            },
            "suptitle_x": { "type": ["number", "null"] },
            "suptitle_y": { "type": ["number", "null"] },
            "suptitle_ha": { "type": ["string", "null"] },
            "suptitle_va": { "type": ["string", "null"] },
            "abc": {
                "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/AbcConfig" }]
            },
            "annotations": {
                "type": "array",
                "items": { "$ref": "#/$defs/AnnotationSpec" },
                "default": [],
                "description": "Figure-level text annotations in normalized figure coordinates."
            },
            "custom_colormaps": {
                "type": "object",
                "additionalProperties": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": { "type": "integer", "minimum": 0, "maximum": 255 },
                        "minItems": 4,
                        "maxItems": 4
                    }
                },
                "default": {}
            },
            "theme_override": {
                "oneOf": [{ "type": "null" }, { "type": "object" }]
            },
            "text_mode": {
                "type": "string",
                "enum": ["mathtext", "typst", "plain"],
                "default": "mathtext"
            },
            "typst_preamble": {
                "type": ["string", "null"]
            },
            "interactive": {
                "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/InteractiveSpec" }],
                "description": "Optional declarative interactive controls, links, selection brushes, and keyframe tracks."
            }
        },
        "$defs": {
            "Color": {
                "type": "object",
                "required": ["r", "g", "b", "a"],
                "properties": {
                    "r": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "g": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "b": { "type": "number", "minimum": 0.0, "maximum": 1.0 },
                    "a": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                },
                "additionalProperties": false
            },
            "Theme": {
                "type": "object",
                "description": "Resolved Plotato typography, color cycle, and axes styling theme."
            },
            "ShareMode": {
                "type": "string",
                "enum": ["None", "Auto", "All", "Row", "Col"]
            },
            "GridSpec": {
                "type": "object",
                "required": ["nrows", "ncols", "width_ratios", "height_ratios", "ref_width_in", "ref_aspect", "share_x", "share_y", "span_x", "span_y", "inner_pad_pt", "outer_pad_pt"],
                "properties": {
                    "nrows": { "type": "integer", "minimum": 1 },
                    "ncols": { "type": "integer", "minimum": 1 },
                    "width_ratios": {
                        "type": "array",
                        "items": { "type": "number", "exclusiveMinimum": 0 }
                    },
                    "height_ratios": {
                        "type": "array",
                        "items": { "type": "number", "exclusiveMinimum": 0 }
                    },
                    "ref_width_in": { "type": "number", "exclusiveMinimum": 0 },
                    "ref_aspect": { "type": "number", "exclusiveMinimum": 0 },
                    "share_x": { "$ref": "#/$defs/ShareMode" },
                    "share_y": { "$ref": "#/$defs/ShareMode" },
                    "span_x": { "type": "boolean" },
                    "span_y": { "type": "boolean" },
                    "inner_pad_pt": { "type": "number" },
                    "outer_pad_pt": { "type": "number" }
                }
            },
            "GridCell": {
                "type": "object",
                "required": ["row", "col", "rowspan", "colspan"],
                "properties": {
                    "row": { "type": "integer", "minimum": 0 },
                    "col": { "type": "integer", "minimum": 0 },
                    "rowspan": { "type": "integer", "minimum": 1 },
                    "colspan": { "type": "integer", "minimum": 1 }
                }
            },
            "AxesSpec": {
                "type": "object",
                "required": ["id", "cell", "config", "series"],
                "properties": {
                    "id": { "type": "integer", "minimum": 0 },
                    "cell": { "$ref": "#/$defs/GridCell" },
                    "config": { "type": "object" },
                    "series": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/SeriesSpec" }
                    },
                    "patches": { "type": "array" },
                    "annotations": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/AnnotationSpec" }
                    },
                    "projection": {}
                }
            },
            "SeriesSpec": {
                "type": "object",
                "description": "Externally-tagged serde enum of supported 1D/2D/3D/scientific series variants."
            },
            "GuideSpec": {
                "type": "object",
                "description": "Externally-tagged serde enum (`Legend` or `Colorbar`)."
            },
            "AbcConfig": {
                "type": "object",
                "required": ["style", "loc"],
                "properties": {
                    "style": { "type": "string", "minLength": 1 },
                    "loc": { "type": "string" }
                }
            },
            "AnnotationSpec": {
                "type": "object",
                "required": ["text", "x", "y"],
                "properties": {
                    "text": { "type": "string" },
                    "x": { "type": "number" },
                    "y": { "type": "number" },
                    "color": { "oneOf": [{ "type": "null" }, { "$ref": "#/$defs/Color" }] },
                    "font_size": { "type": ["number", "null"], "exclusiveMinimum": 0 },
                    "in_axes_fraction": { "type": "boolean" },
                    "rotation_deg": { "type": "number" },
                    "clip_on": { "type": ["boolean", "null"] }
                }
            },
            "InteractiveSpec": {
                "type": "object",
                "description": "Declarative interactive controls, synchronized links, selection brushes, and keyframe tracks.",
                "properties": {
                    "controls": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/ControlSpec" },
                        "default": []
                    },
                    "axis_links": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/AxisLinkSpec" },
                        "default": []
                    },
                    "camera_links": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/CameraLinkSpec" },
                        "default": []
                    },
                    "brushes": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/SelectionBrushSpec" },
                        "default": []
                    },
                    "keyframes": {
                        "type": "array",
                        "items": { "$ref": "#/$defs/KeyframeTrackSpec" },
                        "default": []
                    },
                    "layout": {
                        "type": "object",
                        "properties": {
                            "dock": { "type": "string", "enum": ["auto", "bottom", "top", "right", "left"] },
                            "show_toolbar": { "type": "boolean" },
                            "hover_inspector": { "type": "boolean" },
                            "link_shared_grid_axes": { "type": "boolean" }
                        }
                    }
                }
            },
            "ControlSpec": {
                "type": "object",
                "required": ["kind", "id", "label"],
                "properties": {
                    "kind": { "type": "string", "enum": ["slider", "toggle", "dropdown", "custom"] },
                    "id": { "type": "string", "minLength": 1 },
                    "label": { "type": "string" }
                }
            },
            "AxisLinkSpec": {
                "type": "object",
                "required": ["id", "axes_ids"],
                "properties": {
                    "id": { "type": "string", "minLength": 1 },
                    "axes_ids": { "type": "array", "items": { "type": "integer", "minimum": 0 }, "minItems": 2 },
                    "link_x": { "type": "boolean" },
                    "link_y": { "type": "boolean" }
                }
            },
            "CameraLinkSpec": {
                "type": "object",
                "required": ["id", "axes_ids"],
                "properties": {
                    "id": { "type": "string", "minLength": 1 },
                    "axes_ids": { "type": "array", "items": { "type": "integer", "minimum": 0 }, "minItems": 2 },
                    "sync_distance": { "type": "boolean" },
                    "sync_fov": { "type": "boolean" }
                }
            },
            "SelectionBrushSpec": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string", "minLength": 1 },
                    "axes_ids": { "type": "array", "items": { "type": "integer", "minimum": 0 } },
                    "modes": { "type": "array", "items": { "type": "string", "enum": ["box", "lasso"] } },
                    "default_mode": { "type": "string", "enum": ["box", "lasso"] },
                    "linked": { "type": "boolean" },
                    "unselected_alpha": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
                }
            },
            "KeyframeTrackSpec": {
                "type": "object",
                "required": ["id", "frames"],
                "properties": {
                    "id": { "type": "string", "minLength": 1 },
                    "frames": { "type": "array", "minItems": 1 },
                    "easing": { "type": "string", "enum": ["linear", "quad_out", "cubic_in_out", "exp_out", "spring"] },
                    "lock_bounds": { "type": "boolean" }
                }
            }
        }
    })
}

/// Parse, structurally validate, and round-trip verify a JSON [`FigureSpec`] string.
pub fn validate_figure_spec_json(json: &str) -> SpecValidationReport {
    let raw_val: Value = match serde_json::from_str(json) {
        Ok(v) => v,
        Err(err) => {
            return SpecValidationReport {
                valid: false,
                spec_version: None,
                schema_version: None,
                errors: vec![SpecValidationIssue {
                    path: "$".to_string(),
                    message: format!("invalid JSON syntax: {err}"),
                }],
                axes_count: 0,
                series_count: 0,
                guide_count: 0,
            };
        }
    };

    let Some(obj) = raw_val.as_object() else {
        return SpecValidationReport {
            valid: false,
            spec_version: None,
            schema_version: None,
            errors: vec![SpecValidationIssue {
                path: "$".to_string(),
                message: "FigureSpec JSON root must be a JSON object".to_string(),
            }],
            axes_count: 0,
            series_count: 0,
            guide_count: 0,
        };
    };

    let raw_spec_ver = obj
        .get("spec_version")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let raw_schema_ver = obj
        .get("schema_version")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());

    let mut errors: Vec<SpecValidationIssue> = Vec::new();
    if let Some(sv) = obj.get("spec_version") {
        match sv.as_str() {
            Some(s) if s == FIGURE_SPEC_VERSION => {}
            Some(s) => errors.push(SpecValidationIssue {
                path: "/spec_version".to_string(),
                message: format!(
                    "unsupported FigureSpec spec_version {s:?} (expected {FIGURE_SPEC_VERSION:?})"
                ),
            }),
            None => errors.push(SpecValidationIssue {
                path: "/spec_version".to_string(),
                message: format!("spec_version must be string {FIGURE_SPEC_VERSION:?}"),
            }),
        }
    }
    if let Some(sv) = obj.get("schema_version") {
        match sv.as_u64() {
            Some(v) if v == u64::from(FIGURE_SPEC_SCHEMA_VERSION) => {}
            Some(v) => errors.push(SpecValidationIssue {
                path: "/schema_version".to_string(),
                message: format!(
                    "unsupported FigureSpec schema_version {v} (supported: 1..={FIGURE_SPEC_SCHEMA_VERSION})"
                ),
            }),
            None => errors.push(SpecValidationIssue {
                path: "/schema_version".to_string(),
                message: format!("schema_version must be integer {FIGURE_SPEC_SCHEMA_VERSION}"),
            }),
        }
    }

    if !errors.is_empty() {
        return SpecValidationReport {
            valid: false,
            spec_version: raw_spec_ver,
            schema_version: raw_schema_ver,
            errors,
            axes_count: 0,
            series_count: 0,
            guide_count: 0,
        };
    }

    let spec: FigureSpec = match serde_json::from_value(raw_val) {
        Ok(s) => s,
        Err(err) => {
            return SpecValidationReport {
                valid: false,
                spec_version: raw_spec_ver,
                schema_version: raw_schema_ver,
                errors: vec![SpecValidationIssue {
                    path: "$".to_string(),
                    message: format!("FigureSpec deserialization failed: {err}"),
                }],
                axes_count: 0,
                series_count: 0,
                guide_count: 0,
            };
        }
    };

    if let Err(err) = spec.validate() {
        return SpecValidationReport {
            valid: false,
            spec_version: Some(spec.spec_version),
            schema_version: Some(spec.schema_version),
            errors: vec![SpecValidationIssue {
                path: "$".to_string(),
                message: err.to_string(),
            }],
            axes_count: spec.axes.len(),
            series_count: spec.axes.iter().map(count_series_recursive).sum(),
            guide_count: spec.guides.len(),
        };
    }

    // Verify canonical round-trip serialization succeeds cleanly.
    if let Err(err) = spec
        .to_json()
        .and_then(|re_json| FigureSpec::from_json(&re_json))
    {
        return SpecValidationReport {
            valid: false,
            spec_version: Some(spec.spec_version),
            schema_version: Some(spec.schema_version),
            errors: vec![SpecValidationIssue {
                path: "$".to_string(),
                message: format!("FigureSpec round-trip verification failed: {err}"),
            }],
            axes_count: spec.axes.len(),
            series_count: spec.axes.iter().map(count_series_recursive).sum(),
            guide_count: spec.guides.len(),
        };
    }

    SpecValidationReport {
        valid: true,
        spec_version: Some(spec.spec_version),
        schema_version: Some(spec.schema_version),
        errors: Vec::new(),
        axes_count: spec.axes.len(),
        series_count: spec.axes.iter().map(count_series_recursive).sum(),
        guide_count: spec.guides.len(),
    }
}

impl FigureSpec {
    /// Export the formal JSON Schema (Draft 2020-12) for `FigureSpec` 1.0 as pretty JSON.
    pub fn json_schema_string() -> String {
        serde_json::to_string_pretty(&figure_spec_json_schema())
            .unwrap_or_else(|_| "{}".to_string())
    }

    /// Export the formal JSON Schema (Draft 2020-12) for `FigureSpec` 1.0.
    pub fn json_schema() -> Value {
        figure_spec_json_schema()
    }

    /// Serialize this figure to canonical pretty-printed `FigureSpec` 1.0 JSON.
    pub fn to_spec_json(&self) -> Result<String, serde_json::Error> {
        self.to_json()
    }

    /// Deserialize and validate a `FigureSpec` 1.0 JSON string.
    pub fn from_spec_json(json: &str) -> Result<Self, CoreError> {
        let spec = Self::from_json(json)?;
        spec.validate()?;
        Ok(spec)
    }

    /// Parse, validate, and verify round-trip serialization of a JSON `FigureSpec` string.
    pub fn validate_json(json: &str) -> SpecValidationReport {
        validate_figure_spec_json(json)
    }
}
