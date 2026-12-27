mod search;
#[cfg(test)]
mod tests;
mod topics;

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
        summary: "Server capabilities, 9 pure-Rust MCP tools, output formats, and workflow",
        keywords: &[
            "mcp", "tools", "render", "grammar", "compose", "inspect", "schema", "formats",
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
        ],
    },
    TopicEntry {
        name: "series",
        summary: "All SeriesSpec variants (Line, Scatter, Bar, Image, GeoRaster, Contour, 3D, etc.)",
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
            "marker",
            "markershape",
            "hline",
            "vline",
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
    if let Some(q) = query {
        let trimmed = q.trim();
        if !trimmed.is_empty() {
            return Ok(search_schema(trimmed, limit));
        }
    }

    let topic_key = topic
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "overview".to_string());

    match topic_key.as_str() {
        "overview" => Ok(topic_overview()),
        "spec" => Ok(topic_spec()),
        "series" => Ok(topic_series()),
        "scales" => Ok(topic_scales()),
        "themes" => Ok(topic_themes()),
        "journals" => Ok(topic_journals()),
        "colormaps" => Ok(topic_colormaps(limit)),
        "palettes" => Ok(topic_palettes()),
        "geo" => Ok(topic_geo()),
        "grammar" => Ok(topic_grammar()),
        "compose" => Ok(topic_compose()),
        "datashade" => Ok(topic_datashade()),
        "streaming" => Ok(topic_streaming()),
        "wasm" => Ok(topic_wasm()),
        "cvd" => Ok(topic_cvd()),
        "lint" => Ok(topic_lint()),
        other => Err(format!(
            "Unknown schema topic {other:?}. Valid topics: {}",
            SCHEMA_TOPICS.join(", ")
        )),
    }
}

fn topic_overview() -> Value {
    let tools = vec![
        json!({
            "name": "plotato_schema",
            "purpose": "Inspect FigureSpec 1.0 JSON schema, series/scales, themes, journals, colormaps, curated palettes, Next-Gen Geo, declarative grammar, compose, datashade, streaming, WASM, CVD, and QA rules."
        }),
        json!({
            "name": "plotato_render",
            "purpose": "Render a FigureSpec JSON or cached figure_id to png (fast CPU), svg, pdf, html, embed, typst, or json."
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
            "purpose": "Compile a declarative Arrow-compatible GrammarSpec JSON + inline columnar JSON table via plotato-grammar into FigureSpec 1.0, render to png/svg/pdf/html/embed/typst/json, cache under figure_id, and optionally attach a QA summary."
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
        "tools": tools,
        "topics": TOPIC_CATALOG
            .iter()
            .map(|t| json!({"name": t.name, "summary": t.summary}))
            .collect::<Vec<_>>(),
        "formats": ["png", "svg", "pdf", "html", "embed", "typst", "json"],
        "builtin_counts": {
            "tools": tool_count,
            "schema_topics": SCHEMA_TOPICS.len(),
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
