//! Standalone zero-Python native Rust MCP (Model Context Protocol) JSON-RPC 2.0 stdio server
//! for Plotato.
//!
//! Exposes 10 pure-Rust tools in default mode — or 3 token-efficient unified tools
//! (`plotato_schema`, `plotato_exec`, `plotato_inspect`) under `--compact-tools`:
//! - `plotato_schema`: Auto-derived `FigureSpec` 1.0 schema, series/layer/control/display_list/scale
//!   variants, themes, journals, colormaps, curated palettes, 51 geo projections, declarative Arrow
//!   grammar, compose trees, datashade, streaming, WASM export, CVD modes, and publication QA rules
//!   with optional multi-language idioms (`lang`).
//! - `plotato_exec`: Unified token-efficient execution tool accepting `spec`, `grammar` + `data`,
//!   `display_list`, `compose`, or incremental RFC 6902 `patch` + `figure_id`, outputting `png`,
//!   `svg`, `pdf`, `html`, `embed`, `typst`, `tiff`, or `json` with optional `include_qa`.
//! - `plotato_render`, `plotato_render_grammar`, `plotato_compose`, `plotato_inspect`,
//!   `validate_figure_spec`, `check_figure_qa`, `render_figure_svg`, `list_journal_presets`:
//!   100% backward-compatible specialized tools.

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
pub use schema::{
    BUILTIN_THEME_NAMES, SCHEMA_TOPICS, SUPPORTED_SCHEMA_LANGS, SchemaLang, query_schema,
    query_schema_with_lang, sample_minimal_spec,
};
pub use tools::{
    ToolError, ToolOutput, apply_patch_to_spec, call_tool, inspect_spec_value, tool_definitions,
    tool_definitions_compact,
};
