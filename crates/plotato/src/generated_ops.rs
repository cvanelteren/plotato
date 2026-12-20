// AUTO-GENERATED from schema/api_ops.json by tools/gen_bindings.py — DO NOT EDIT.

//! Metadata describing cross-language Plotato API operations from `schema/api_ops.json`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeneratedOpMeta {
    pub name: &'static str,
    pub julia_name: &'static str,
    pub c_symbol: &'static str,
    pub doc: &'static str,
}

pub const GENERATED_OP_SCHEMA_VERSION: &str = "0.3.0";

pub const GENERATED_OPS: &[GeneratedOpMeta] = &[
    GeneratedOpMeta {
        name: "plot",
        julia_name: "plot!",
        c_symbol: "plotato_axes_plot",
        doc: "Draw a 1D line series on an axes.",
    },
    GeneratedOpMeta {
        name: "scatter",
        julia_name: "scatter!",
        c_symbol: "plotato_axes_scatter",
        doc: "Draw a 2D scatter series on an axes.",
    },
    GeneratedOpMeta {
        name: "bar",
        julia_name: "bar!",
        c_symbol: "plotato_axes_bar",
        doc: "Draw vertical bars at x positions with given heights.",
    },
    GeneratedOpMeta {
        name: "heatmap",
        julia_name: "heatmap!",
        c_symbol: "plotato_axes_heatmap",
        doc: "Draw a 2D colormapped matrix heatmap.",
    },
    GeneratedOpMeta {
        name: "histogram",
        julia_name: "histogram!",
        c_symbol: "plotato_axes_histogram",
        doc: "Compute and draw a 1D histogram in Rust.",
    },
    GeneratedOpMeta {
        name: "curved_quiver",
        julia_name: "curved_quiver!",
        c_symbol: "plotato_axes_curved_quiver",
        doc: "Draw RK4 streamline-integrated curved vector arrows.",
    },
    GeneratedOpMeta {
        name: "ternary_scatter",
        julia_name: "ternary_scatter!",
        c_symbol: "plotato_axes_ternary_scatter",
        doc: "Project barycentric (t, l, r) points onto an equilateral ternary simplex and plot as scatter markers.",
    },
    GeneratedOpMeta {
        name: "card",
        julia_name: "card!",
        c_symbol: "plotato_axes_card",
        doc: "Draw a rounded callout card with optional shadow, accent bar, title, and wrapped body.",
    },
];
