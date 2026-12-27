use plotato_core::{
    FIGURE_SPEC_SCHEMA_VERSION, FIGURE_SPEC_VERSION, FigureSpec, MAX_COMPOSED_GRID_DIM,
    MAX_DATASHADE_DIM, MIN_DATASHADE_DIM, SeriesSpec, figure_spec_json_schema,
};
use plotato_layout::{
    DEFAULT_MIN_CONTRAST, DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_FONT_PT,
    DEFAULT_MIN_SERIES_CONTRAST, list_journal_qa_presets,
};
use plotato_style::{Color, ColorCycle, Colormap, CvdType, JournalPreset, LineStyle, MarkerShape};
use serde_json::{Value, json};

/// Canonical topic names supported by `plotato_schema`.
pub const SCHEMA_TOPICS: &[&str] = &[
    "overview",
    "spec",
    "series",
    "scales",
    "themes",
    "journals",
    "colormaps",
    "compose",
    "datashade",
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

struct TopicEntry {
    name: &'static str,
    summary: &'static str,
    keywords: &'static [&'static str],
}

const TOPIC_CATALOG: &[TopicEntry] = &[
    TopicEntry {
        name: "overview",
        summary: "Server capabilities, 4 pure-Rust MCP tools, output formats, and workflow",
        keywords: &[
            "mcp", "tools", "render", "compose", "inspect", "schema", "formats",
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
        summary: "Built-in perceptual, diverging, and cyclic colormaps plus _r/_s modifiers",
        keywords: &[
            "cmap", "viridis", "fire", "burd", "twilight", "plasma", "inferno", "magma",
            "reversed", "shifted",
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
        "compose" => Ok(topic_compose()),
        "datashade" => Ok(topic_datashade()),
        "cvd" => Ok(topic_cvd()),
        "lint" => Ok(topic_lint()),
        other => Err(format!(
            "Unknown schema topic {other:?}. Valid topics: {}",
            SCHEMA_TOPICS.join(", ")
        )),
    }
}

fn topic_overview() -> Value {
    json!({
        "topic": "overview",
        "server": "plotato-mcp",
        "version": env!("CARGO_PKG_VERSION"),
        "spec_version": FIGURE_SPEC_VERSION,
        "schema_version": FIGURE_SPEC_SCHEMA_VERSION,
        "runtime": "native-rust-zero-python",
        "tools": [
            {
                "name": "plotato_schema",
                "purpose": "Inspect FigureSpec 1.0 JSON schema, series/scales, themes, journals, colormaps, compose, datashade, CVD, and QA rules."
            },
            {
                "name": "plotato_render",
                "purpose": "Render a FigureSpec JSON or cached figure_id to png (fast CPU), svg, pdf, html, embed, typst, or json."
            },
            {
                "name": "plotato_compose",
                "purpose": "Compose cached figure_ids, inline FigureSpecs, and null spacers into a unified multi-panel plate."
            },
            {
                "name": "plotato_inspect",
                "purpose": "Solve figure layout, run all pure-Rust publication QA & CVD rules, and optionally render a simulated CVD PNG."
            },
            {
                "name": "validate_figure_spec",
                "purpose": "Validate a FigureSpec 1.0 JSON string/object against schema and round-trip invariants."
            },
            {
                "name": "check_figure_qa",
                "purpose": "Run the Publication QA engine (overlap, clipping, font size, WCAG contrast, CVD, journal/page presets, strict mode)."
            },
            {
                "name": "render_figure_svg",
                "purpose": "Render a FigureSpec 1.0 JSON or cached figure_id directly to publication vector SVG."
            },
            {
                "name": "list_journal_presets",
                "purpose": "List all built-in publication journal and page/column dimension presets (nature, science, pnas, a4, single_col, double_col, etc.)."
            }
        ],
        "topics": TOPIC_CATALOG
            .iter()
            .map(|t| json!({"name": t.name, "summary": t.summary}))
            .collect::<Vec<_>>(),
        "formats": ["png", "svg", "pdf", "html", "embed", "typst", "json"],
        "builtin_counts": {
            "colormaps": Colormap::builtin_names().len(),
            "color_cycles": ColorCycle::builtin_names().len(),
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

fn topic_series() -> Value {
    json!({
        "topic": "series",
        "schema_version": FIGURE_SPEC_SCHEMA_VERSION,
        "encoding": "Externally-tagged serde enum: { \"<Variant>\": { ...fields } }",
        "variants": [
            {"name": "Line", "key_fields": ["x", "y", "label", "color", "linewidth", "linestyle", "dash_pattern", "dash_offset", "capstyle", "marker", "markersize", "markerfacecolor", "markeredgecolor", "markeredgewidth", "alpha", "step", "zorder", "bounds_override", "exclude_from_bounds"]},
            {"name": "Scatter", "key_fields": ["x", "y", "sizes", "color", "c_values", "colormap", "vmin", "vmax", "marker", "edgecolor", "edgewidth", "alpha", "label", "zorder"]},
            {"name": "Bar", "key_fields": ["positions", "heights", "bottoms", "width", "horizontal", "color", "edgecolor", "edgewidth", "alpha", "label", "category_labels", "hatch", "zorder"]},
            {"name": "Histogram", "key_fields": ["values", "bins", "range", "density", "cumulative", "horizontal", "color", "edgecolor", "alpha", "label", "hatch", "zorder"]},
            {"name": "BoxPlot", "key_fields": ["groups", "positions", "width", "horizontal", "show_fliers", "show_means", "color", "edgecolor", "alpha", "label", "hatch", "zorder"]},
            {"name": "ViolinPlot", "key_fields": ["groups", "positions", "width", "horizontal", "side", "show_box", "show_median", "color", "edgecolor", "alpha", "label", "zorder"]},
            {"name": "FillBetween", "key_fields": ["x", "y1", "y2", "color", "alpha", "edgecolor", "edgewidth", "label", "hatch", "zorder"]},
            {"name": "ErrorBar", "key_fields": ["x", "y", "xerr", "yerr", "xerr_low", "yerr_low", "color", "ecolor", "linewidth", "elinewidth", "capsize", "capthick", "marker", "markersize", "alpha", "label", "zorder"]},
            {"name": "Image", "key_fields": ["data", "nrows", "ncols", "extent", "colormap", "vmin", "vmax", "origin_lower", "interpolation", "alpha", "label", "zorder"]},
            {"name": "GeoRaster", "key_fields": ["values", "rgba", "nrows", "ncols", "x_bounds", "y_bounds", "colormap", "vmin", "vmax", "interpolation", "alpha", "label", "zorder", "source_crs", "affine"]},
            {"name": "QuadMesh", "key_fields": ["x_edges", "y_edges", "z", "nrows", "ncols", "colormap", "vmin", "vmax", "alpha", "edgecolor", "linewidth", "label", "zorder"]},
            {"name": "GeoMesh", "key_fields": ["lons", "lats", "cell_offsets", "values", "colormap", "vmin", "vmax", "alpha", "edgecolor", "linewidth", "label", "zorder"]},
            {"name": "Contour", "key_fields": ["x", "y", "z", "nrows", "ncols", "levels", "filled", "extend", "colormap", "vmin", "vmax", "linewidth", "linestyles", "alpha", "label", "zorder"]},
            {"name": "Quiver", "key_fields": ["x", "y", "u", "v", "color", "scale", "linewidth", "head_length", "head_width", "alpha", "label", "zorder"]},
            {"name": "Surface3D", "key_fields": ["x", "y", "z", "nrows", "ncols", "colormap", "vmin", "vmax", "wireframe", "alpha", "label"]},
            {"name": "Scatter3D", "key_fields": ["x", "y", "z", "sizes", "color", "c_values", "colormap", "vmin", "vmax", "alpha", "label"]},
            {"name": "Line3D", "key_fields": ["x", "y", "z", "color", "linewidth", "alpha", "label"]},
            {"name": "Mesh3D", "key_fields": ["vertices", "indices", "vertex_colors", "face_color", "alpha", "label"]},
            {"name": "HexBin", "key_fields": ["x", "y", "gridsize", "colormap", "vmin", "vmax", "norm", "alpha", "label", "zorder"]},
            {"name": "Stem", "key_fields": ["x", "y", "baseline", "line_color", "marker_color", "linewidth", "markersize", "alpha", "label", "zorder"]},
            {"name": "Pie", "key_fields": ["values", "labels", "colors", "explode", "start_angle_deg", "show_pct", "alpha", "zorder"]},
            {"name": "StreamPlot", "key_fields": ["x", "y", "u", "v", "nrows", "ncols", "density", "color", "colormap", "linewidth", "arrow_size", "alpha", "label", "zorder"]},
            {"name": "Barbs", "key_fields": ["x", "y", "u", "v", "color", "length_pt", "linewidth", "alpha", "label", "zorder"]},
            {"name": "TriColor", "key_fields": ["x", "y", "z", "triangles", "colormap", "vmin", "vmax", "edgecolor", "edgewidth", "alpha", "label", "zorder"]},
            {"name": "TriContour", "key_fields": ["x", "y", "z", "triangles", "levels", "filled", "colormap", "vmin", "vmax", "linewidth", "alpha", "label", "zorder"]}
        ],
        "marker_shapes": [
            {"json": "None", "aliases": ["", "none"], "stroke_only": false},
            {"json": "Circle", "aliases": ["o", "circle"], "stroke_only": false},
            {"json": "Square", "aliases": ["s", "square"], "stroke_only": false},
            {"json": "TriangleUp", "aliases": ["^", "triangle_up"], "stroke_only": false},
            {"json": "TriangleDown", "aliases": ["v", "triangle_down"], "stroke_only": false},
            {"json": "TriangleRight", "aliases": [">", "triangle_right"], "stroke_only": false},
            {"json": "TriangleLeft", "aliases": ["<", "triangle_left"], "stroke_only": false},
            {"json": "Diamond", "aliases": ["D", "d", "diamond"], "stroke_only": false},
            {"json": "Plus", "aliases": ["+", "plus"], "stroke_only": true},
            {"json": "PlusFilled", "aliases": ["P", "plus_filled"], "stroke_only": false},
            {"json": "Cross", "aliases": ["x", "cross"], "stroke_only": true},
            {"json": "XFilled", "aliases": ["X", "x_filled"], "stroke_only": false},
            {"json": "Star", "aliases": ["*", "star"], "stroke_only": false},
            {"json": "Pentagon", "aliases": ["p", "pentagon"], "stroke_only": false},
            {"json": "Hexagon", "aliases": ["h", "H", "hexagon"], "stroke_only": false},
            {"json": "Octagon", "aliases": ["8", "octagon"], "stroke_only": false},
            {"json": "Point", "aliases": [".", "point"], "stroke_only": false},
            {"json": "Pixel", "aliases": [",", "pixel"], "stroke_only": false},
            {"json": "HalfCircleLeft", "aliases": ["half", "half_circle_left"], "stroke_only": false},
            {"json": "HLine", "aliases": ["_", "hline", "h_line", "h-line"], "stroke_only": true},
            {"json": "VLine", "aliases": ["|", "vline", "v_line", "v-line"], "stroke_only": true},
            {"json": "TriDown", "aliases": ["1", "tri_down"], "stroke_only": true},
            {"json": "TriUp", "aliases": ["2", "tri_up"], "stroke_only": true},
            {"json": "TriLeft", "aliases": ["3", "tri_left"], "stroke_only": true},
            {"json": "TriRight", "aliases": ["4", "tri_right"], "stroke_only": true}
        ],
        "color_format": {"r": 0.0, "g": 0.447, "b": 0.698, "a": 1.0}
    })
}

fn topic_scales() -> Value {
    json!({
        "topic": "scales",
        "variants": [
            {"name": "Linear", "json": "Linear", "domain": "(-inf, +inf)"},
            {"name": "Log", "json": {"Log": {"base": 10.0}}, "domain": "(0, +inf)"},
            {"name": "Symlog", "json": {"Symlog": {"linthresh": 1.0, "linscale": 1.0, "base": 10.0}}, "domain": "(-inf, +inf)"},
            {"name": "Categorical", "json": {"Categorical": ["A", "B", "C"]}, "domain": "discrete"},
            {"name": "DateTime", "json": "DateTime", "domain": "Unix timestamps in UTC seconds"},
            {"name": "Logit", "json": "Logit", "domain": "(0, 1)"},
            {"name": "Power", "json": {"Power": {"gamma": 0.5, "inverse": false}}, "domain": "(-inf, +inf)"},
            {"name": "Inverse", "json": "Inverse", "domain": "(0, +inf)"},
            {"name": "SineLat", "json": "SineLat", "domain": "[-90, 90] deg"},
            {"name": "MercatorLat", "json": {"MercatorLat": {"thresh": 85.0}}, "domain": "(-thresh, +thresh) deg"},
            {"name": "Exp", "json": {"Exp": {"a": std::f64::consts::E, "b": 1.0, "c": 1.0, "inverse": false}}, "domain": "(-inf, +inf)"},
            {"name": "Cutoff", "json": {"Cutoff": {"thresholds": [10.0, 100.0], "scales": [1.0, 0.2, 1.0]}}, "domain": "piecewise"},
            {"name": "Asinh", "json": {"Asinh": {"linear_width": 1.0}}, "domain": "(-inf, +inf)"},
            {"name": "Logicle", "json": {"Logicle": {"t": 262144.0, "w": 0.5, "m": 4.5, "a": 0.0}}, "domain": "biexponential flow cytometry"}
        ]
    })
}

fn topic_themes() -> Value {
    json!({
        "topic": "themes",
        "builtin_themes": BUILTIN_THEME_NAMES,
        "theme_aliases": {"default": "ultraplot", "minimal": "nature_minimal"},
        "builtin_color_cycles": ColorCycle::builtin_names(),
        "theme_override_fields": [
            "font_size", "title_size", "label_size", "tick_label_size", "axes_linewidth",
            "axes_edgecolor", "axes_facecolor", "figure_facecolor", "grid_color", "grid_alpha",
            "grid_linewidth", "grid_minor_alpha", "grid_linestyle", "title_weight", "title_color",
            "label_pad", "suptitle_size", "suptitle_weight", "suptitle_pad", "suptitle_color", "abc_size",
            "abc_weight", "abc_color", "line_width", "tick_major_size", "tick_minor_size",
            "tick_minor_visible", "tick_direction", "legend_frameon", "legend_font_size",
            "colorbar_width_pt", "colorbar_pad_em", "font_family", "spines_top", "spines_right",
            "spines_bottom", "spines_left", "axes_grid", "axes_grid_minor", "cycle",
            "cmap_sequential", "cmap_diverging"
        ]
    })
}

fn topic_journals() -> Value {
    let presets: Vec<Value> = JournalPreset::available_names()
        .iter()
        .filter_map(|name| JournalPreset::from_name(name))
        .map(|p| {
            json!({
                "name": p.name,
                "display_name": p.display_name,
                "col1_mm": p.col1_mm,
                "col15_mm": p.col15_mm,
                "col2_mm": p.col2_mm,
                "font_family": p.font_family,
                "font_size_pt": p.font_size,
                "dpi": p.dpi
            })
        })
        .collect();

    let qa_presets = list_journal_qa_presets();

    json!({
        "topic": "journals",
        "presets": presets,
        "qa_presets": qa_presets,
        "lint_extra_journals": [
            {"name": "elsevier", "col1_mm": 90.0, "col15_mm": 140.0, "col2_mm": 190.0, "max_height_mm": 240.0, "min_font_pt": 6.0},
            {"name": "agu", "col1_mm": 95.0, "col15_mm": null, "col2_mm": 190.0, "max_height_mm": 230.0, "min_font_pt": 6.0},
            {"name": "a4", "col1_mm": 89.0, "col15_mm": 170.0, "col2_mm": 210.0, "max_height_mm": 297.0, "min_font_pt": 6.0},
            {"name": "single_col", "col1_mm": 89.0, "col15_mm": null, "col2_mm": 89.0, "max_height_mm": 230.0, "min_font_pt": 6.0},
            {"name": "double_col", "col1_mm": 180.0, "col15_mm": null, "col2_mm": 180.0, "max_height_mm": 240.0, "min_font_pt": 6.0}
        ]
    })
}

fn topic_colormaps(limit: usize) -> Value {
    let all = Colormap::builtin_names();
    let sample: Vec<&str> = all.iter().copied().take(limit).collect();
    json!({
        "topic": "colormaps",
        "total": all.len(),
        "returned": sample.len(),
        "modifiers": {
            "_r": "Reverse colormap LUT (case-insensitive)",
            "_s": "180-degree cyclic shift (for cyclic colormaps like twilight_s, phase_s)"
        },
        "recommended_cvd_safe": ["Viridis", "Cividis", "Inferno", "Plasma", "Magma", "Fire", "BuRd", "PuOr", "twilight"],
        "names": sample
    })
}

fn topic_compose() -> Value {
    json!({
        "topic": "compose",
        "max_composed_grid_dim": MAX_COMPOSED_GRID_DIM,
        "figures_shapes": {
            "1d_array": "[\"fig_1\", \"fig_2\", null] -> horizontal stack (or vertical with direction='vertical'); null inserts a Spacer",
            "2d_grid": "[[\"fig_1\", \"fig_2\"], [\"fig_3\", null]] -> 2D grid via compose_grid with optional width_ratios & height_ratios",
            "tree": "{\"vstack\": [{\"hstack\": [\"fig_1\", \"fig_2\"], \"ratios\": [2, 1]}, \"fig_3\"], \"ratios\": [1, 1.5]}"
        },
        "compose_options": {
            "abc": "string (e.g. '(a)', 'A.') or {style, loc}",
            "suptitle": "optional string",
            "collect_legends": "optional side: 'top' | 'bottom' | 'left' | 'right'",
            "wspace_pt": "optional non-negative number",
            "hspace_pt": "optional non-negative number",
            "width_ratios": "optional array of positive numbers",
            "height_ratios": "optional array of positive numbers",
            "size_in": "optional [width_in, height_in]",
            "share_x": "optional 'none' | 'auto' | 'all' | 'row' | 'col'",
            "share_y": "optional 'none' | 'auto' | 'all' | 'row' | 'col'"
        }
    })
}

fn topic_datashade() -> Value {
    json!({
        "topic": "datashade",
        "dimensions": {"min": MIN_DATASHADE_DIM, "max": MAX_DATASHADE_DIM, "default_nx": 600, "default_ny": 400},
        "aggregations": ["count", "sum", "mean", "min", "max", "std", "any"],
        "transfer_functions": ["eq_hist", "log", "cbrt", "linear", "power(<gamma>)"],
        "config_fields": {
            "nx": "usize (default 600)",
            "ny": "usize (default 400)",
            "x_range": "Option<[f64; 2]>",
            "y_range": "Option<[f64; 2]>",
            "vmin": "Option<f64>",
            "vmax": "Option<f64>",
            "agg": "DatashadeAgg (default 'count')",
            "how": "DatashadeHow (default 'eq_hist')",
            "cmap": "string (default 'viridis')",
            "spread_px": "usize (default 0)",
            "dynspread": "bool (default false)",
            "max_spread_px": "usize (default 3)",
            "alpha": "f32 in [0, 1] (default 1.0)",
            "min_alpha": "f32 in [0, 1] (default 0.15)",
            "xscale": "ScaleKind (default 'Linear')",
            "yscale": "ScaleKind (default 'Linear')"
        },
        "spec_representation": "Datashaded rasters serialize inside FigureSpec as SeriesSpec::GeoRaster with transparent empty cells [0, 0, 0, 0]."
    })
}

fn topic_cvd() -> Value {
    let modes: Vec<Value> = CvdType::all()
        .iter()
        .map(|m| json!({"name": m.as_str(), "display_name": m.display_name()}))
        .collect();
    json!({
        "topic": "cvd",
        "model": "Machado, Oliveira & Fernandes (2009) 11-point linear-RGB matrices + BT.709 luminance for achromatopsia",
        "modes": modes,
        "severity_range": [0.0, 1.0],
        "defaults": {
            "min_contrast_wcag": DEFAULT_MIN_CONTRAST,
            "min_cvd_delta_e_ciede2000": DEFAULT_MIN_CVD_DELTA_E
        },
        "inspect_usage": "Call plotato_inspect with cvd=true and simulate_cvd='deuteranopia' (or protanopia/tritanopia/achromatopsia) to receive both lint findings and a simulated CVD PNG image block."
    })
}

fn topic_lint() -> Value {
    json!({
        "topic": "lint",
        "options": {
            "strict": {"type": "boolean", "default": false},
            "cvd": {"type": "boolean", "default": true},
            "cvd_severity": {"type": "number", "range": [0.0, 1.0], "default": 1.0},
            "journal": {"type": "string | null", "default": null},
            "custom_journal": {"type": "object | null", "default": null},
            "min_font_pt": {"type": "number | null", "default": DEFAULT_MIN_FONT_PT},
            "min_contrast": {"type": "number", "default": DEFAULT_MIN_CONTRAST},
            "min_series_contrast": {"type": "number", "default": DEFAULT_MIN_SERIES_CONTRAST},
            "min_cvd_delta_e": {"type": "number", "default": DEFAULT_MIN_CVD_DELTA_E},
            "simulate_cvd": {"type": "string | null", "values": ["protanopia", "deuteranopia", "tritanopia", "achromatopsia"]}
        },
        "rules": [
            {"code": "font_too_small", "category": "typography", "summary": "Text smaller than min_font_pt or target journal minimum"},
            {"code": "low_text_contrast", "category": "accessibility", "summary": "Text contrast ratio below min_contrast (WCAG 2.1)"},
            {"code": "low_series_contrast", "category": "accessibility", "summary": "Data series contrast ratio against axes background below min_series_contrast (WCAG 2.1)"},
            {"code": "canvas_clipping", "category": "layout", "summary": "Text, annotation, tick label, legend, or axes element extends outside figure canvas"},
            {"code": "text_overlap", "category": "layout", "summary": "Overlapping text, annotation, title, suptitle, or legend bounding boxes"},
            {"code": "cvd_palette_conflict", "category": "accessibility", "summary": "Categorical series colors collapse under protanopia/deuteranopia/tritanopia (CIEDE2000 < min_cvd_delta_e)"},
            {"code": "cvd_colormap_risk", "category": "accessibility", "summary": "Non-perceptual rainbow/red-green colormap (e.g. jet, rainbow, RdYlGn) detected"},
            {"code": "missing_axis_labels", "category": "completeness", "summary": "Data-bearing axes missing x or y label"},
            {"code": "tick_label_overlap", "category": "layout", "summary": "Adjacent tick labels collide along an axis"},
            {"code": "legend_duplicate_or_unlabeled", "category": "completeness", "summary": "Duplicate legend labels or unlabeled multi-series legend"},
            {"code": "journal_width_mismatch", "category": "journal", "summary": "Figure width does not match target journal/page column width"},
            {"code": "journal_height_exceeded", "category": "journal", "summary": "Figure height exceeds target journal/page maximum height"},
            {"code": "panel_overlap", "category": "layout", "summary": "Subplot plot boxes, colorbars, or legend rectangles overlap"}
        ]
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum SearchBucket {
    Themes,
    Journals,
    Colormaps,
    ColorCycles,
    Topics,
}

fn match_rank(candidate: &str, needle: &str) -> Option<u8> {
    let lower = candidate.to_ascii_lowercase();
    if lower == needle {
        Some(0)
    } else if lower.starts_with(needle) {
        Some(1)
    } else if lower.contains(needle) {
        Some(2)
    } else {
        None
    }
}

fn search_schema(query: &str, limit: usize) -> Value {
    let needle = query.to_ascii_lowercase();

    // Rank all candidate matches globally across categories and apply `limit` as an overall cap.
    let mut ranked: Vec<(u8, SearchBucket, usize, Value)> = Vec::new();

    for (idx, name) in BUILTIN_THEME_NAMES.iter().copied().enumerate() {
        if let Some(rank) = match_rank(name, &needle) {
            ranked.push((rank, SearchBucket::Themes, idx, json!(name)));
        }
    }

    for (idx, name) in JournalPreset::available_names()
        .iter()
        .copied()
        .chain(["elsevier", "agu", "a4", "single_col", "double_col"])
        .enumerate()
    {
        if let Some(rank) = match_rank(name, &needle) {
            ranked.push((rank, SearchBucket::Journals, idx, json!(name)));
        }
    }

    for (idx, name) in Colormap::builtin_names().iter().copied().enumerate() {
        if let Some(rank) = match_rank(name, &needle) {
            ranked.push((rank, SearchBucket::Colormaps, idx, json!(name)));
        }
    }

    for (idx, name) in ColorCycle::builtin_names().iter().copied().enumerate() {
        if let Some(rank) = match_rank(name, &needle) {
            ranked.push((rank, SearchBucket::ColorCycles, idx, json!(name)));
        }
    }

    for (idx, entry) in TOPIC_CATALOG.iter().enumerate() {
        let rank = if entry.name == needle {
            Some(0)
        } else if entry.name.starts_with(&needle) {
            Some(1)
        } else if entry.name.contains(&needle) || entry.keywords.contains(&needle.as_str()) {
            Some(2)
        } else if entry.summary.to_ascii_lowercase().contains(&needle)
            || entry.keywords.iter().any(|k| k.contains(&needle))
        {
            Some(3)
        } else {
            None
        };
        if let Some(r) = rank {
            ranked.push((
                r,
                SearchBucket::Topics,
                idx,
                json!({"topic": entry.name, "summary": entry.summary}),
            ));
        }
    }

    ranked.sort_by_key(|(rank, bucket, idx, _)| (*rank, *bucket, *idx));

    let mut topic_matches = Vec::new();
    let mut theme_matches = Vec::new();
    let mut journal_matches = Vec::new();
    let mut cycle_matches = Vec::new();
    let mut colormap_matches = Vec::new();

    for (_, bucket, _, item) in ranked.into_iter().take(limit) {
        match bucket {
            SearchBucket::Topics => topic_matches.push(item),
            SearchBucket::Themes => theme_matches.push(item),
            SearchBucket::Journals => journal_matches.push(item),
            SearchBucket::ColorCycles => cycle_matches.push(item),
            SearchBucket::Colormaps => colormap_matches.push(item),
        }
    }

    json!({
        "query": query,
        "matches": {
            "topics": topic_matches,
            "themes": theme_matches,
            "journals": journal_matches,
            "color_cycles": cycle_matches,
            "colormaps": colormap_matches
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_schema_topics_succeed_and_stay_synced() {
        for topic in SCHEMA_TOPICS {
            let val = query_schema(Some(topic), None, 25)
                .unwrap_or_else(|e| panic!("topic {topic} failed: {e}"));
            assert_eq!(val["topic"], *topic);
        }

        let spec_doc = query_schema(Some("spec"), None, 25).unwrap();
        assert_eq!(spec_doc["schema_version"], FIGURE_SPEC_SCHEMA_VERSION);
        let example_str = serde_json::to_string(&spec_doc["minimal_example"]).unwrap();
        let parsed = FigureSpec::from_json(&example_str).expect("minimal_example must parse");
        parsed.validate().expect("minimal_example must validate");

        // Ensure optional non-default keys are advertised in topic="spec"
        let top_keys = spec_doc["top_level_keys"].as_array().unwrap();
        assert!(top_keys.iter().any(|v| v == "text_mode"));
        assert!(top_keys.iter().any(|v| v == "typst_preamble"));
        let cfg_keys = spec_doc["axes_config_keys"].as_array().unwrap();
        assert!(cfg_keys.iter().any(|v| v == "xlabel_rotation"));
        assert!(cfg_keys.iter().any(|v| v == "tick_color_x"));

        let cmaps = query_schema(Some("colormaps"), None, 10).unwrap();
        assert_eq!(cmaps["total"], Colormap::builtin_names().len());
        assert_eq!(cmaps["returned"], 10);

        let search = query_schema(None, Some("viridis"), 20).unwrap();
        let cm_hits = search["matches"]["colormaps"].as_array().unwrap();
        assert!(cm_hits.iter().any(|v| {
            v.as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("viridis"))
        }));

        // Overall limit cap applies across all buckets combined
        let lim1 = query_schema(None, Some("a"), 1).unwrap();
        let total_hits: usize = lim1["matches"]
            .as_object()
            .unwrap()
            .values()
            .map(|v| v.as_array().unwrap().len())
            .sum();
        assert_eq!(total_hits, 1);

        assert!(query_schema(Some("nonexistent_topic"), None, 20).is_err());
    }

    #[test]
    fn all_25_advertised_series_variants_deserialize_and_validate() {
        let doc = query_schema(Some("series"), None, 50).unwrap();
        let variants = doc["variants"].as_array().unwrap();
        assert_eq!(variants.len(), 25);

        let color = json!({"r": 0.1, "g": 0.4, "b": 0.8, "a": 1.0});
        for variant in variants {
            let name = variant["name"].as_str().unwrap();
            let keys: Vec<&str> = variant["key_fields"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();

            let mut fields = serde_json::Map::new();
            for &k in &keys {
                let val = match (name, k) {
                    ("Surface3D", "x") => json!([0.0, 1.0, 0.0, 1.0]),
                    ("Surface3D", "y") => json!([0.0, 0.0, 1.0, 1.0]),
                    ("TriColor" | "TriContour", "x") => json!([0.0, 1.0, 0.0]),
                    ("TriColor" | "TriContour", "y") => json!([0.0, 0.0, 1.0]),
                    ("TriColor" | "TriContour", "z") => json!([1.0, 2.0, 3.0]),
                    ("Quiver" | "Barbs", "u" | "v") => json!([1.0, 2.0]),
                    ("GeoRaster", "values") => json!([]),
                    ("GeoMesh", "lons") => json!([0.0, 1.0, 0.5]),
                    ("GeoMesh", "lats") => json!([0.0, 0.0, 1.0]),
                    ("GeoMesh", "cell_offsets") => json!([0, 3]),
                    ("GeoMesh", "values") => json!([1.0]),
                    ("Histogram", "density") => json!(false),
                    ("StreamPlot", "density") => json!(1.0),
                    (_, "x" | "y" | "y1" | "y2" | "positions" | "heights" | "sizes") => {
                        json!([0.0, 1.0])
                    }
                    ("Line3D" | "Scatter3D", "z") => json!([0.0, 1.0]),
                    (_, "z" | "data" | "u" | "v") => json!([1.0, 2.0, 3.0, 4.0]),
                    (_, "values") => json!([1.0, 2.0]),
                    (_, "x_edges" | "y_edges") => json!([0.0, 1.0, 2.0]),
                    (_, "groups") => json!([{"label": "G1", "values": [1.0, 2.0, 3.0]}]),
                    (_, "nrows" | "ncols") => json!(2),
                    (_, "bins" | "gridsize") => json!(4),
                    (
                        _,
                        "width" | "linewidth" | "edgewidth" | "markersize" | "capsize"
                        | "head_length" | "head_width" | "arrow_size" | "length_pt",
                    ) => json!(1.0),
                    (_, "baseline" | "start_angle_deg") => json!(0.0),
                    (_, "alpha") => json!(1.0),
                    (_, "zorder") => json!(1),
                    (
                        _,
                        "horizontal"
                        | "cumulative"
                        | "show_fliers"
                        | "show_means"
                        | "show_box"
                        | "show_median"
                        | "origin_lower"
                        | "filled"
                        | "wireframe"
                        | "show_pct"
                        | "exclude_from_bounds",
                    ) => json!(false),
                    (_, "color" | "edgecolor" | "line_color" | "marker_color" | "face_color") => {
                        color.clone()
                    }
                    (_, "colors") => json!([color, color]),
                    (_, "labels") => json!(["A", "B"]),
                    (_, "explode") => json!([0.0, 0.0]),
                    (_, "linestyle") => json!("Solid"),
                    (_, "marker") => json!("None"),
                    (_, "step") => json!("None"),
                    (_, "hatch") => json!("None"),
                    (_, "side") => json!("both"),
                    (_, "interpolation") => json!("Nearest"),
                    (_, "extend") => json!("Neither"),
                    (_, "norm") => json!("Linear"),
                    (_, "colormap") => json!("Viridis"),
                    (_, "x_bounds" | "y_bounds") => json!([0.0, 1.0]),
                    (_, "extent") => json!([0.0, 1.0, 0.0, 1.0]),
                    (_, "levels") => json!([1.5, 2.5]),
                    (_, "rgba") => json!([
                        255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 0, 255
                    ]),
                    (_, "vertices") => {
                        json!([[0.0, 0.0, 1.0], [1.0, 0.0, 2.0], [0.0, 1.0, 3.0]])
                    }
                    (_, "indices" | "triangles") => json!([[0, 1, 2]]),
                    (_, "label") => json!("Series"),
                    (
                        _,
                        "bottoms" | "c_values" | "vmin" | "vmax" | "range" | "category_labels"
                        | "xerr" | "yerr" | "xerr_low" | "yerr_low" | "ecolor" | "elinewidth"
                        | "capthick" | "scale" | "dash_pattern" | "dash_offset" | "capstyle"
                        | "markerfacecolor" | "markeredgecolor" | "markeredgewidth"
                        | "bounds_override" | "source_crs" | "affine" | "linestyles"
                        | "vertex_colors",
                    ) => Value::Null,
                    other => panic!("Unhandled field {other:?} in SeriesSpec test"),
                };
                fields.insert(k.to_string(), val);
            }

            let wrapped = json!({ name: Value::Object(fields) });
            let parsed: SeriesSpec = serde_json::from_value(wrapped)
                .unwrap_or_else(|e| panic!("SeriesSpec::{name} failed deserialization: {e}"));

            let mut fig = sample_minimal_spec();
            fig.axes[0].series = vec![parsed];
            fig.validate()
                .unwrap_or_else(|e| panic!("SeriesSpec::{name} failed FigureSpec::validate: {e}"));
        }

        let marker_shapes = doc["marker_shapes"].as_array().unwrap();
        assert_eq!(marker_shapes.len(), 25);
        for ms in marker_shapes {
            let parsed: MarkerShape =
                serde_json::from_value(ms["json"].clone()).unwrap_or_else(|e| {
                    panic!("MarkerShape {:?} failed deserialization: {e}", ms["json"])
                });
            assert_eq!(
                parsed.is_stroke_only(),
                ms["stroke_only"].as_bool().unwrap()
            );
            for alias in ms["aliases"].as_array().unwrap() {
                let a = alias.as_str().unwrap();
                assert_eq!(
                    MarkerShape::from_str_spec(a),
                    Some(parsed),
                    "alias {a:?} did not resolve to {parsed:?}"
                );
            }
        }
        assert!(marker_shapes.iter().any(|m| m["json"] == "HLine"));
        assert!(marker_shapes.iter().any(|m| m["json"] == "VLine"));
    }
}
