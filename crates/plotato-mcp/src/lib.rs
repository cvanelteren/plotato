//! Standalone zero-Python native Rust MCP (Model Context Protocol) JSON-RPC 2.0 stdio server
//! for Plotato.
//!
//! Exposes four pure-Rust tools over newline-delimited (and `Content-Length`-framed) stdio:
//! - `plotato_schema`: Live `FigureSpec` v1 schema, series/scales, themes, journals, colormaps,
//!   compose trees, datashade config, CVD modes, and all 10 publication lint rules.
//! - `plotato_render`: Render a `FigureSpec` JSON or cached `figure_id` to PNG (fast CPU),
//!   SVG, PDF, HTML, embeddable HTML, Typst, or canonical JSON.
//! - `plotato_compose`: Non-destructively compose cached `figure_id`s, inline `FigureSpec`s,
//!   and `null` spacers into a unified plate.
//! - `plotato_inspect`: Solve figure layout, run all 10 publication & CVD lint rules, and
//!   optionally render a simulated CVD PNG preview.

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
