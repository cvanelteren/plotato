mod derived;
mod lang_idioms;
mod search;
#[cfg(test)]
mod tests;
mod topics;

pub use derived::{
    control_variant_name, geo_projection_variant_name, layer_variant_name, paint_cmd_variant_name,
    scale_variant_name, series_variant_name,
};
pub use lang_idioms::{SUPPORTED_SCHEMA_LANGS, SchemaLang};

use derived::{
    CONTROL_VARIANTS, LAYER_VARIANTS, PAINT_CMD_VARIANTS, SERIES_VARIANTS,
    derived_geo_projection_names, topic_controls, topic_display_list, topic_layers,
};
use lang_idioms::idioms_for_topic;
use plotato_core::{
    FIGURE_SPEC_SCHEMA_VERSION, FIGURE_SPEC_VERSION, FigureSpec, SeriesSpec,
    figure_spec_json_schema,
};
use plotato_layout::list_journal_qa_presets;
use plotato_style::{
    Color, ColorCycle, Colormap, HYPSOMETRIC_COLORMAP_NAMES, JournalPreset, LineStyle, MarkerShape,
    all_palettes,
};
use search::{
    search_schema, topic_compose, topic_cvd, topic_datashade, topic_lint, topic_streaming,
    topic_wasm,
};
use serde_json::{Value, json};
use topics::{
    topic_colormaps, topic_geo, topic_grammar, topic_journals, topic_palettes, topic_scales,
    topic_series, topic_themes,
};

/// Canonical topic names supported by `plotato_schema`.
pub const SCHEMA_TOPICS: &[&str] = &[
    "overview",
    "spec",
    "series",
    "layers",
    "controls",
    "display_list",
    "scales",
    "themes",
    "journals",
    "colormaps",
    "palettes",
    "geo",
    "grammar",
    "compose",
    "datashade",
    "streaming",
    "wasm",
    "cvd",
    "lint",
];

/// Built-in theme names matching `Theme::by_name`.
pub const BUILTIN_THEME_NAMES: &[&str] = &[
    "ultraplot",
    "nature_minimal",
    "dark",
    "publication",
    "nature",
];

pub(super) struct TopicEntry {
    pub(super) name: &'static str,
    pub(super) summary: &'static str,
    pub(super) keywords: &'static [&'static str],
}

pub(super) const TOPIC_CATALOG: &[TopicEntry] = &[
    TopicEntry {
        name: "overview",
        summary: "Server capabilities, unified plotato_exec & compact 3-tool mode, output formats, and workflow",
        keywords: &[
            "mcp", "tools", "exec", "patch", "render", "grammar", "compose", "inspect", "schema",
            "formats", "compact",
        ],
    },
    TopicEntry {
        name: "spec",
        summary: "FigureSpec JSON schema_version, top-level fields, and minimal working example",
        keywords: &[
            "figurespec",
            "json",
            "schema_version",
            "axes",
            "grid",
            "guides",
            "annotations",
            "patch",
        ],
    },
    TopicEntry {
        name: "series",
        summary: "All 27 SeriesSpec variants (Line, Scatter, Bar, Image, GeoRaster, Contour, 3D, DisplayList, Layer)",
        keywords: &[
            "line",
            "scatter",
            "bar",
            "histogram",
            "boxplot",
            "violinplot",
            "fillbetween",
            "errorbar",
            "image",
            "georaster",
            "quadmesh",
            "contour",
            "quiver",
            "surface3d",
            "scatter3d",
            "line3d",
            "mesh3d",
            "hexbin",
            "stem",
            "pie",
            "streamplot",
            "barbs",
            "tricolor",
            "tricontour",
            "displaylist",
            "layer",
            "marker",
            "markershape",
            "hline",
            "vline",
        ],
    },
    TopicEntry {
        name: "layers",
        summary: "Unified 3D & multidimensional LayerSpec kinds (mesh, points, volume, isosurface, cube)",
        keywords: &[
            "layer",
            "layerspec",
            "mesh",
            "points",
            "points3d",
            "volume",
            "isosurface",
            "cube",
            "image_cube",
            "raymarch",
            "3d",
        ],
    },
    TopicEntry {
        name: "controls",
        summary: "Declarative interactive ControlSpec kinds (slider, toggle, dropdown, custom) and axis/camera links",
        keywords: &[
            "control",
            "controls",
            "interactive",
            "slider",
            "toggle",
            "dropdown",
            "custom",
            "binding",
            "link_axes",
            "link_cameras",
        ],
    },
    TopicEntry {
        name: "display_list",
        summary: "Backend-agnostic 2D DisplayList and all 11 PaintCmd primitives for recipes and plugins",
        keywords: &[
            "display_list",
            "displaylist",
            "paintcmd",
            "polyline",
            "polygon",
            "circle",
            "arc",
            "wedge",
            "rect",
            "text",
            "raster",
            "clip",
            "recipe",
        ],
    },
    TopicEntry {
        name: "scales",
        summary: "Axis coordinate scales (Linear, Log, Symlog, Categorical, DateTime, Logit, Logicle, etc.)",
        keywords: &[
            "linear",
            "log",
            "symlog",
            "categorical",
            "datetime",
            "logit",
            "power",
            "inverse",
            "sinelat",
            "mercatorlat",
            "exp",
            "cutoff",
            "asinh",
            "logicle",
        ],
    },
    TopicEntry {
        name: "themes",
        summary: "Built-in Theme names, ThemeOverride keys, and ColorCycle palettes",
        keywords: &[
            "ultraplot",
            "nature",
            "nature_minimal",
            "dark",
            "publication",
            "cycle",
            "colorblind",
        ],
    },
    TopicEntry {
        name: "journals",
        summary: "Publication journal and page/column presets with exact physical column widths (mm), max height, typography, and DPI",
        keywords: &[
            "nature",
            "science",
            "pnas",
            "cell",
            "ieee",
            "aps",
            "lancet",
            "nejm",
            "elsevier",
            "agu",
            "a4",
            "single_col",
            "double_col",
        ],
    },
    TopicEntry {
        name: "colormaps",
        summary: "Built-in perceptual, diverging, hypsometric, and cyclic colormaps plus _r/_s modifiers",
        keywords: &[
            "cmap",
            "viridis",
            "fire",
            "burd",
            "twilight",
            "plasma",
            "inferno",
            "magma",
            "reversed",
            "shifted",
            "hypsometric",
        ],
    },
    TopicEntry {
        name: "palettes",
        summary: "Curated Sanzo Wada (15 wada_*), editorial (6 editorial_*), and split sea-level hypsometric (4) palettes",
        keywords: &[
            "wada",
            "sanzo",
            "editorial",
            "hypsometric",
            "bathymetry",
            "topo_hypsometric",
            "swiss_relief",
            "ocean_bathy",
            "etopo_editorial",
            "sealevel",
            "colorblind",
        ],
    },
    TopicEntry {
        name: "geo",
        summary: "Next-Gen Geo: cyclic [0, 360] wrapping, curved graticules, HEALPix/ICON/MPAS/H3 meshes, WMO barbs, spherical RK4 streamlines, Horn/Swiss hillshading, SeaLevelNorm, 3D draped relief, bivariate choropleths, cartograms, inset zoom, Natural Earth, TopoJSON/GeoTIFF/WKB",
        keywords: &[
            "geo",
            "map",
            "projection",
            "cyclic",
            "antimeridian",
            "graticule",
            "curvilinear",
            "healpix",
            "icon",
            "mpas",
            "h3",
            "geo_imshow",
            "geomesh",
            "georaster",
            "barbs",
            "wmo",
            "quiver",
            "streamlines",
            "rk4",
            "hillshade",
            "swiss",
            "horn",
            "sealevel",
            "hypsometry",
            "relief",
            "bivariate",
            "choropleth",
            "cartogram",
            "dorling",
            "gastner",
            "inset",
            "natural_earth",
            "topojson",
            "geotiff",
            "wkb",
        ],
    },
    TopicEntry {
        name: "grammar",
        summary: "Declarative Arrow-compatible Grammar of Graphics, FacetGrid/FacetWrap compilation, and plotato_render_grammar usage",
        keywords: &[
            "grammar",
            "arrow",
            "table",
            "aes",
            "geom",
            "facet",
            "facetgrid",
            "facetwrap",
            "smooth",
            "loess",
            "ols",
            "plotato_render_grammar",
        ],
    },
    TopicEntry {
        name: "compose",
        summary: "Patchwork multi-panel composition (1D/2D grids, nested hstack/vstack trees, spacers, ComposeOptions)",
        keywords: &[
            "patchwork",
            "hstack",
            "vstack",
            "grid",
            "spacer",
            "abc",
            "collect_legends",
            "ratios",
        ],
    },
    TopicEntry {
        name: "datashade",
        summary: "Datashader-style raster aggregation config (DatashadeConfig, DatashadeAgg, DatashadeHow)",
        keywords: &[
            "raster",
            "eq_hist",
            "count",
            "mean",
            "sum",
            "std",
            "dynspread",
            "spread_px",
        ],
    },
    TopicEntry {
        name: "streaming",
        summary: "60-120 FPS zero-allocation ring-buffer telemetry engine (RingBuffer, AutoscaleY, MinMax/LTTB, StreamDeltaBatch)",
        keywords: &[
            "streaming",
            "ringbuffer",
            "telemetry",
            "realtime",
            "live",
            "lttb",
            "minmax",
            "autoscale",
            "hysteresis",
            "delta",
        ],
    },
    TopicEntry {
        name: "wasm",
        summary: "@plotato/wasm client-side interactive engine, standalone/embeddable HTML5 export, JSON-Patch updates, and adaptive Geo/Polar/Taylor/3D embeds",
        keywords: &[
            "wasm",
            "html",
            "embed",
            "interactive",
            "jupyter",
            "marimo",
            "quarto",
            "astro",
            "json_patch",
            "orbit",
            "brush",
        ],
    },
    TopicEntry {
        name: "cvd",
        summary: "Color Vision Deficiency simulation (Machado 2009), WCAG contrast, and CIEDE2000",
        keywords: &[
            "protanopia",
            "deuteranopia",
            "tritanopia",
            "achromatopsia",
            "accessibility",
            "colorblind",
            "wcag",
        ],
    },
    TopicEntry {
        name: "lint",
        summary: "Pure-Rust publication QA & accessibility engine (CheckOptions, QaReport, all 13 rules)",
        keywords: &[
            "check",
            "qa",
            "strict",
            "font_too_small",
            "low_text_contrast",
            "low_series_contrast",
            "canvas_clipping",
            "text_overlap",
            "cvd_palette_conflict",
            "cvd_colormap_risk",
            "missing_axis_labels",
            "tick_label_overlap",
            "legend_duplicate_or_unlabeled",
            "journal_width_mismatch",
            "journal_height_exceeded",
            "panel_overlap",
        ],
    },
];

/// Build a minimal valid [`FigureSpec`] with one line series for live schema examples.
pub fn sample_minimal_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((4.0, 3.0));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    ax.config.title = Some("Sample".to_string());
    ax.config.xlabel = Some("Time ($t$)".to_string());
    ax.config.ylabel = Some("Signal ($y$)".to_string());
    ax.series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0, 3.0],
        y: vec![0.0, 1.0, 1.6, 2.8],
        label: Some("Series A".to_string()),
        color: Color::from_srgb_u8(0x00, 0x72, 0xb2),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 4.0,
        alpha: 1.0,
        step: plotato_core::StepMode::None,
        zorder: 1,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    spec
}

/// Dispatch `plotato_schema` for an optional `topic`, `query`, and result `limit`.
pub fn query_schema(
    topic: Option<&str>,
    query: Option<&str>,
    limit: usize,
) -> Result<Value, String> {
    query_schema_with_lang(topic, query, limit, None)
}

/// Dispatch `plotato_schema` with optional language-specific compact idioms (`lang`).
pub fn query_schema_with_lang(
    topic: Option<&str>,
    query: Option<&str>,
    limit: usize,
    lang: Option<&str>,
) -> Result<Value, String> {
    let parsed_lang = match lang {
        None => SchemaLang::Json,
        Some(raw) if raw.trim().is_empty() => SchemaLang::Json,
        Some(raw) => SchemaLang::parse(raw)?,
    };

    if let Some(q) = query {
        let trimmed = q.trim();
        if !trimmed.is_empty() {
            let mut res = search_schema(trimmed, limit);
            if let Some(obj) = res.as_object_mut() {
                obj.insert("lang".to_string(), json!(parsed_lang.as_str()));
                if lang.is_some() {
                    obj.insert(
                        "idioms".to_string(),
                        idioms_for_topic("overview", parsed_lang),
                    );
                }
            }
            return Ok(res);
        }
    }

    let topic_key = topic
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "overview".to_string());

    let canonical_topic = match topic_key.as_str() {
        "interactive" => "controls",
        other => other,
    };

    let mut doc = match canonical_topic {
        "overview" => topic_overview(),
        "spec" => topic_spec(),
        "series" => topic_series(),
        "layers" => topic_layers(),
        "controls" => topic_controls(),
        "display_list" => topic_display_list(),
        "scales" => topic_scales(),
        "themes" => topic_themes(),
        "journals" => topic_journals(),
        "colormaps" => topic_colormaps(limit),
        "palettes" => topic_palettes(),
        "geo" => topic_geo(),
        "grammar" => topic_grammar(),
        "compose" => topic_compose(),
        "datashade" => topic_datashade(),
        "streaming" => topic_streaming(),
        "wasm" => topic_wasm(),
        "cvd" => topic_cvd(),
        "lint" => topic_lint(),
        other => {
            return Err(format!(
                "Unknown schema topic {other:?}. Valid topics: {}",
                SCHEMA_TOPICS.join(", ")
            ));
        }
    };

    if let Some(obj) = doc.as_object_mut() {
        obj.insert("lang".to_string(), json!(parsed_lang.as_str()));
        obj.insert(
            "idioms".to_string(),
            idioms_for_topic(canonical_topic, parsed_lang),
        );
    }
    Ok(doc)
}

fn topic_overview() -> Value {
    let tools = vec![
        json!({
            "name": "plotato_schema",
            "purpose": "Inspect auto-derived FigureSpec 1.0 schema, series/layer/control/display_list/scale variants, themes, journals, colormaps, palettes, geo projections, grammar, compose, and QA rules with optional multi-language idioms (lang)."
        }),
        json!({
            "name": "plotato_exec",
            "purpose": "Unified token-efficient execution tool: render spec, grammar+data, display_list, compose tree, or incremental RFC 6902 patch on a cached figure_id to png/svg/pdf/typst/html/embed/tiff/json with optional QA."
        }),
        json!({
            "name": "plotato_render",
            "purpose": "Render a FigureSpec JSON or cached figure_id to png (fast CPU), svg, pdf, html, embed, typst, tiff, or json."
        }),
        json!({
            "name": "plotato_compose",
            "purpose": "Compose cached figure_ids, inline FigureSpecs, and null spacers into a unified multi-panel plate."
        }),
        json!({
            "name": "plotato_inspect",
            "purpose": "Solve figure layout, run all 13 pure-Rust publication QA & CVD rules, and optionally render a simulated CVD PNG."
        }),
        json!({
            "name": "validate_figure_spec",
            "purpose": "Validate a FigureSpec 1.0 JSON string/object against schema and round-trip invariants."
        }),
        json!({
            "name": "check_figure_qa",
            "purpose": "Run the Publication QA engine (overlap, clipping, font size, WCAG contrast, CVD, journal/page presets, strict mode)."
        }),
        json!({
            "name": "render_figure_svg",
            "purpose": "Render a FigureSpec 1.0 JSON or cached figure_id directly to publication vector SVG."
        }),
        json!({
            "name": "list_journal_presets",
            "purpose": "List all built-in publication journal and page/column dimension presets (nature, science, pnas, a4, single_col, double_col, etc.)."
        }),
        json!({
            "name": "plotato_render_grammar",
            "purpose": "Compile a declarative Arrow-compatible GrammarSpec JSON + inline columnar JSON table via plotato-grammar into FigureSpec 1.0, render to png/svg/pdf/html/embed/typst/tiff/json, cache under figure_id, and optionally attach a QA summary."
        }),
    ];
    let tool_count = tools.len();
    json!({
        "topic": "overview",
        "server": "plotato-mcp",
        "version": env!("CARGO_PKG_VERSION"),
        "spec_version": FIGURE_SPEC_VERSION,
        "schema_version": FIGURE_SPEC_SCHEMA_VERSION,
        "runtime": "native-rust-zero-python",
        "tool_count": tool_count,
        "compact_tools": ["plotato_schema", "plotato_exec", "plotato_inspect"],
        "supported_langs": SUPPORTED_SCHEMA_LANGS,
        "tools": tools,
        "topics": TOPIC_CATALOG
            .iter()
            .map(|t| json!({"name": t.name, "summary": t.summary}))
            .collect::<Vec<_>>(),
        "formats": ["png", "svg", "pdf", "html", "embed", "typst", "tiff", "json"],
        "builtin_counts": {
            "tools": tool_count,
            "schema_topics": SCHEMA_TOPICS.len(),
            "series_variants": SERIES_VARIANTS.len(),
            "layer_variants": LAYER_VARIANTS.len(),
            "control_variants": CONTROL_VARIANTS.len(),
            "paint_commands": PAINT_CMD_VARIANTS.len(),
            "geo_projections": derived_geo_projection_names().len(),
            "colormaps": Colormap::builtin_names().len(),
            "color_cycles": ColorCycle::builtin_names().len(),
            "curated_palettes": all_palettes().len(),
            "hypsometric_colormaps": HYPSOMETRIC_COLORMAP_NAMES.len(),
            "themes": BUILTIN_THEME_NAMES.len(),
            "journals": JournalPreset::available_names().len(),
            "qa_presets": list_journal_qa_presets().len(),
            "lint_rules": 13
        }
    })
}

fn topic_spec() -> Value {
    let example = sample_minimal_spec();
    let example_val = serde_json::to_value(&example).unwrap_or_else(|_| json!({}));

    let mut top_keys: Vec<&str> = example_val
        .as_object()
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();
    for opt in ["text_mode", "typst_preamble"] {
        if !top_keys.contains(&opt) {
            top_keys.push(opt);
        }
    }

    let mut axes_keys: Vec<&str> = example_val
        .get("axes")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.as_object())
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();
    for opt in [
        "twin_kind",
        "external_image",
        "share_group_x",
        "share_group_y",
    ] {
        if !axes_keys.contains(&opt) {
            axes_keys.push(opt);
        }
    }

    let mut config_keys: Vec<&str> = example_val
        .get("axes")
        .and_then(|v| v.as_array())
        .and_then(|a| a.first())
        .and_then(|v| v.get("config"))
        .and_then(|v| v.as_object())
        .map(|m| m.keys().map(String::as_str).collect())
        .unwrap_or_default();
    for opt in [
        "xlabel_rotation",
        "ylabel_rotation",
        "spine_color_bottom",
        "spine_color_top",
        "spine_color_left",
        "spine_color_right",
        "tick_color_x",
        "tick_color_y",
        "tick_minor_color_x",
        "tick_minor_color_y",
        "tick_label_color_x",
        "tick_label_color_y",
    ] {
        if !config_keys.contains(&opt) {
            config_keys.push(opt);
        }
    }

    json!({
        "topic": "spec",
        "spec_version": FIGURE_SPEC_VERSION,
        "schema_version": FIGURE_SPEC_SCHEMA_VERSION,
        "supported_spec_versions": [FIGURE_SPEC_VERSION],
        "supported_schema_versions": [FIGURE_SPEC_SCHEMA_VERSION],
        "top_level_keys": top_keys,
        "axes_keys": axes_keys,
        "axes_config_keys": config_keys,
        "text_modes": ["mathtext", "typst", "plain"],
        "notes": [
            "Pass a FigureSpec 1.0 JSON object or JSON string to plotato_render, render_figure_svg, validate_figure_spec, check_figure_qa, or plotato_inspect.",
            "spec_version must be \"1.0\" and schema_version must be 1 (or omitted for legacy payloads, which default to 1.0 / 1).",
            "Typeset mathematical symbols in axis labels in math mode inside parentheses, e.g. 'Time ($t$)'."
        ],
        "json_schema": figure_spec_json_schema(),
        "minimal_example": example_val
    })
}
