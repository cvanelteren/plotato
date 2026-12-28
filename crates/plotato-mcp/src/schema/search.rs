use super::derived::{
    CONTROL_VARIANTS, LAYER_VARIANTS, PAINT_CMD_VARIANTS, SCALE_VARIANTS, SERIES_VARIANTS,
    derived_geo_projection_names,
};
use super::{BUILTIN_THEME_NAMES, TOPIC_CATALOG};
use plotato_core::{
    DEFAULT_STREAM_MAX_POINTS, DEFAULT_Y_HYSTERESIS, DEFAULT_Y_PAD_FRAC, FigureSpec,
    MAX_COMPOSED_GRID_DIM, MAX_DATASHADE_DIM, MIN_DATASHADE_DIM, SeriesSpec,
};
use plotato_layout::{
    DEFAULT_MIN_CONTRAST, DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_FONT_PT, DEFAULT_MIN_SERIES_CONTRAST,
};
use plotato_style::{
    Color, ColorCycle, Colormap, CvdType, JournalPreset, LineStyle, MarkerShape, all_palettes,
};
use serde_json::{Value, json};

pub(super) fn sample_streaming_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((5.0, 2.6));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    ax.config.title = Some("Telemetry Ring-Buffer Snapshot".to_string());
    ax.config.xlabel = Some("Time ($t$)".to_string());
    ax.config.ylabel = Some("Voltage ($V$)".to_string());
    ax.series.push(SeriesSpec::Line {
        x: vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        y: vec![1.02, 1.18, 1.11, 1.35, 1.29, 1.44],
        label: Some("Channel 1".to_string()),
        color: Color::from_srgb_u8(0x16, 0x4a, 0x86),
        linewidth: 1.4,
        linestyle: LineStyle::Solid,
        marker: MarkerShape::None,
        markersize: 3.0,
        alpha: 1.0,
        step: plotato_core::StepMode::None,
        zorder: 2,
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

pub(super) fn topic_streaming() -> Value {
    json!({
        "topic": "streaming",
        "description": "60-120 FPS zero-allocation ring-buffer telemetry core for live scientific plotting.",
        "primitives": [
            "RingBuffer<T>: fixed-capacity circular buffer with zero steady-state heap allocations",
            "StreamSeries / StreamRegistry: generation-tracked dirty flags and multi-channel synchronization",
            "AutoscaleY: sliding-window auto-ranging with hysteresis to prevent Y-axis jitter",
            "DownsampleMethod: automatic MinMax and LTTB decimation above max_points",
            "StreamDeltaBatch: compact incremental frame deltas for native/WASM live viewers"
        ],
        "defaults": {
            "max_points": DEFAULT_STREAM_MAX_POINTS,
            "y_pad_frac": DEFAULT_Y_PAD_FRAC,
            "y_hysteresis": DEFAULT_Y_HYSTERESIS
        },
        "example_figure_spec": serde_json::to_value(sample_streaming_spec()).unwrap_or_else(|_| json!({}))
    })
}

pub(super) fn sample_wasm_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((4.6, 3.2));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    ax.config.title = Some("Interactive Embed Scatter".to_string());
    ax.config.xlabel = Some("Feature ($x$)".to_string());
    ax.config.ylabel = Some("Score ($y$)".to_string());
    ax.series.push(SeriesSpec::Scatter {
        x: vec![0.2, 0.8, 1.5, 2.1, 2.9],
        y: vec![1.1, 1.9, 2.4, 3.2, 3.8],
        sizes: vec![28.0; 5],
        color: Color::from_srgb_u8(0xd6, 0x54, 0x22),
        c_values: Some(vec![0.1, 0.3, 0.5, 0.7, 0.9]),
        colormap: Some("wada_fjord".to_string()),
        vmin: Some(0.0),
        vmax: Some(1.0),
        marker: MarkerShape::Circle,
        edgecolor: Some(Color::WHITE),
        edgewidth: 0.6,
        alpha: 0.92,
        label: Some("Samples".to_string()),
        zorder: 2,
        source_len: None,
        source_indices: None,
    });
    spec
}

pub(super) fn topic_wasm() -> Value {
    json!({
        "topic": "wasm",
        "package": "@plotato/wasm",
        "description": "Zero-dependency standalone interactive HTML5 & WebAssembly rendering engine with adaptive readouts for Cartesian, Geo, Polar, Taylor, and 3D figures.",
        "mcp_render_formats": {
            "html": "Full self-contained interactive HTML5 document (<!doctype html>...)",
            "embed": "Collision-free embeddable HTML fragment (<div class=\"plotato-embed\">...) for Jupyter, Marimo, Quarto, and Astro"
        },
        "engine_capabilities": [
            "PlotatoEngine: client-side SVG/layout engine with RFC 6902 JSON-Patch incremental updates (apply_json_patch)",
            "ViewportEvent & BrushSelection: interactive pan, wheel zoom, reset, and rectangular brush selection",
            "HitTestResult: spatial nearest-point hover tooltips across scatter/line series",
            "Orbit3DEvent: interactive 3D camera azimuth/elevation orbiting",
            "Adaptive readouts: GeoCoord (lon/lat), PolarReadout (r/theta), and TaylorReadout (std/corr/RMSD)",
            "Client-side datashading: datashade_scatter_with_options_json for large browser point clouds"
        ],
        "example_figure_spec": serde_json::to_value(sample_wasm_spec()).unwrap_or_else(|_| json!({}))
    })
}

pub(super) fn topic_compose() -> Value {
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

pub(super) fn topic_datashade() -> Value {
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

pub(super) fn topic_cvd() -> Value {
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

pub(super) fn topic_lint() -> Value {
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
    Palettes,
    Projections,
    Variants,
    Topics,
}

pub(super) fn match_rank(candidate: &str, needle: &str) -> Option<u8> {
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

pub(super) fn search_schema(query: &str, limit: usize) -> Value {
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

    for (idx, pal) in all_palettes().iter().enumerate() {
        if let Some(rank) = match_rank(pal.name, &needle) {
            ranked.push((rank, SearchBucket::Palettes, idx, json!(pal.name)));
        }
    }

    for (idx, name) in derived_geo_projection_names().iter().copied().enumerate() {
        if let Some(rank) = match_rank(name, &needle) {
            ranked.push((rank, SearchBucket::Projections, idx, json!(name)));
        }
    }

    let mut variant_idx = 0usize;
    for (category, list) in [
        ("series", SERIES_VARIANTS),
        ("layer", LAYER_VARIANTS),
        ("control", CONTROL_VARIANTS),
        ("paint_cmd", PAINT_CMD_VARIANTS),
    ] {
        for v in list {
            if let Some(rank) = match_rank(v.name, &needle) {
                ranked.push((
                    rank,
                    SearchBucket::Variants,
                    variant_idx,
                    json!({"category": category, "name": v.name, "summary": v.summary}),
                ));
            }
            variant_idx += 1;
        }
    }
    for s in SCALE_VARIANTS {
        if let Some(rank) = match_rank(s.name, &needle) {
            ranked.push((
                rank,
                SearchBucket::Variants,
                variant_idx,
                json!({"category": "scale", "name": s.name, "domain": s.domain}),
            ));
        }
        variant_idx += 1;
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
    let mut palette_matches = Vec::new();
    let mut projection_matches = Vec::new();
    let mut variant_matches = Vec::new();

    for (_, bucket, _, item) in ranked.into_iter().take(limit) {
        match bucket {
            SearchBucket::Topics => topic_matches.push(item),
            SearchBucket::Themes => theme_matches.push(item),
            SearchBucket::Journals => journal_matches.push(item),
            SearchBucket::ColorCycles => cycle_matches.push(item),
            SearchBucket::Colormaps => colormap_matches.push(item),
            SearchBucket::Palettes => palette_matches.push(item),
            SearchBucket::Projections => projection_matches.push(item),
            SearchBucket::Variants => variant_matches.push(item),
        }
    }

    json!({
        "query": query,
        "matches": {
            "topics": topic_matches,
            "themes": theme_matches,
            "journals": journal_matches,
            "color_cycles": cycle_matches,
            "colormaps": colormap_matches,
            "palettes": palette_matches,
            "projections": projection_matches,
            "variants": variant_matches
        }
    })
}
