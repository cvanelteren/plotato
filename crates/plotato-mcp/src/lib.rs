//! Standalone zero-Python native Rust MCP (Model Context Protocol) JSON-RPC 2.0 stdio server
//! for Plotato.
//!
//! Exposes 9 pure-Rust figure authoring, grammar compilation, validation, QA, and rendering
//! tools over newline-delimited (and `Content-Length`-framed) stdio:
//! - `plotato_schema`: Live `FigureSpec` 1.0 JSON schema, series/scales, themes, journals,
//!   colormaps, curated palettes, Next-Gen Geo, declarative Arrow grammar, compose trees,
//!   datashade, streaming, WASM interactive export, CVD modes, and publication QA rules.
//! - `plotato_render`: Render a `FigureSpec` JSON or cached `figure_id` to PNG (fast CPU),
//!   SVG, PDF, HTML, embeddable HTML, Typst, or canonical JSON.
//! - `plotato_render_grammar`: Compile a declarative `GrammarSpec` JSON + columnar JSON table
//!   via `plotato-grammar` into a `FigureSpec`, render to PNG/SVG/PDF/HTML/Typst/JSON, cache
//!   under `figure_id`, and optionally attach a publication QA summary.
//! - `plotato_compose`: Non-destructively compose cached `figure_id`s, inline `FigureSpec`s,
//!   and `null` spacers into a unified plate.
//! - `plotato_inspect`: Solve figure layout, run all publication QA & CVD checks, and
//!   optionally render a simulated CVD PNG preview.
//! - `validate_figure_spec`: Validate a `FigureSpec` 1.0 JSON string/object against schema
//!   and round-trip invariants.
//! - `check_figure_qa`: Run the pure-Rust Publication QA engine with journal/page presets,
//!   custom specs, WCAG contrast, overlap/clipping detection, and strict mode.
//! - `render_figure_svg`: Render a `FigureSpec` 1.0 JSON or cached `figure_id` directly to SVG.
//! - `list_journal_presets`: List all built-in journal and page/column dimension presets.

pub mod cache;
pub mod cli;
pub mod protocol;
pub mod sandbox;
pub mod schema;
pub mod tools;

pub use cache::FigureCache;
pub use cli::{
    CliAction, DEFAULT_MAX_FIGURES, DEFAULT_MAX_LINE_BYTES, MIN_MAX_LINE_BYTES, ServerConfig,
    help_text, parse_cli_args, version_string,
};
pub use protocol::{McpServer, SUPPORTED_PROTOCOL_VERSIONS, serve_io, serve_stdio};
pub use sandbox::write_sandboxed_file;
pub use schema::{BUILTIN_THEME_NAMES, SCHEMA_TOPICS, query_schema, sample_minimal_spec};
pub use tools::{ToolError, ToolOutput, call_tool, tool_definitions};
