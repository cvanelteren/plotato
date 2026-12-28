# Plotato Native Rust MCP Server (`plotato-mcp`)

`plotato-mcp` is a standalone, zero-Python Model Context Protocol (MCP) JSON-RPC 2.0 stdio server written in Rust (`crates/plotato-mcp`). It provides a single language-independent, token-efficient core for schema discovery, figure execution (`FigureSpec 1.0`, declarative Arrow grammar, `DisplayList`, patchwork `compose`, and incremental RFC 6902 `patch` updates), CVD/WCAG publication QA, and multi-format rendering.

## Installation

Install from crates.io or build from a local checkout:

```bash
# Prebuilt crate install
cargo install plotato-mcp

# Or build a slim CPU-only binary from source (zero wgpu/naga/gpui dependency)
cargo build --release --no-default-features -p plotato-mcp
```

The locally built binary lives at `target/release/plotato-mcp`.

## MCP Client Configuration

Disk writes via `output_path` stay disabled by default. Pass `--allow-output-dir DIR` to permit atomic file writes strictly inside one existing directory (path traversal, symlinks escaping the root, and writing to the directory itself are rejected). By default `tools/list` advertises only the 3 token-efficient unified tools (`plotato_schema`, `plotato_exec`, `plotato_inspect`). Pass `--all-tools` (alias `--legacy-tools`) to advertise all 10 tools. Every legacy tool name stays callable through `tools/call` in both modes:

```json
{
  "mcpServers": {
    "plotato-native": {
      "command": "plotato-mcp",
      "args": ["--allow-output-dir", "./figures"]
    }
  }
}
```

### CLI Flags

| Flag | Default | Description |
| --- | --- | --- |
| `--compact-tools` | On | Advertise only the 3 unified tools (`plotato_schema`, `plotato_exec`, `plotato_inspect`) in `tools/list` |
| `--all-tools`, `--legacy-tools` | Off | Advertise all 10 tools in `tools/list` (legacy tools stay callable either way) |
| `--allow-output-dir DIR` | Disabled | Allow sandboxed atomic writes inside existing directory `DIR` |
| `--max-figures N` | `64` | LRU cache size for rendered `figure_id` handles (minimum `1`) |
| `--max-line-bytes N` | `33554432` | Maximum stdio JSON-RPC frame size in bytes (minimum `1024`) |
| `-V`, `--version` | - | Print the server version and exit |
| `-h`, `--help` | - | Print CLI usage help and exit |

## Unified 3-Tool Mode (Default)

1. **`plotato_schema(topic?, query?, lang?, limit?)`**:
   - Auto-derives themes, colormaps, curated palettes, journal presets, all 51 geographic projections, 14 scales, 27 `SeriesSpec` variants, 5 3D `LayerSpec` kinds (`mesh`, `points`, `volume`, `isosurface`, `cube`), 4 interactive `ControlSpec` kinds (`slider`, `toggle`, `dropdown`, `custom`), and 11 `DisplayList` `PaintCmd` primitives directly from `plotato-core`, `plotato-style`, and `plotato-geo` registries.
   - Accepts an optional `lang` parameter (`"json"` default, `"python"`, `"rust"`, `"julia"`, `"r"`, `"ts"`) returning compact, token-efficient idioms for that language from the same single schema source.
2. **`plotato_exec(spec? | grammar? + data? | display_list? | compose? | figure_id? + patch?, fmt?, dpi?, output_path?, include_qa?)`**:
   - Accepts `spec` (`FigureSpec 1.0`), `grammar` + columnar JSON `data`, `display_list` (standalone or layered onto `axes_id`), patchwork `compose` trees of cached `figure_id` handles, or incremental RFC 6902 `patch` ops applied to a cached `figure_id`.
   - Renders directly in Rust to `png` (native MCP `image` block), `svg`, `pdf`, `typst`, `html`, `embed`, `tiff`, or `json`, with optional `include_qa: true` publication and CVD checks.
3. **`plotato_inspect(figure_id? | spec?, compact?, cvd?, journal?, strict?, simulate_cvd?, dpi?)`**:
   - Solves layout geometry in typographic points, runs all 13 pure-Rust publication QA & WCAG/CVD checks, and optionally returns a simulated CVD PNG preview. Pass `compact: true` for a minimal token-efficient summary.

### Incremental Patch Iteration (~15 Tokens per Turn)

Instead of resending an entire `FigureSpec` on every edit, pass a tiny RFC 6902 JSON Patch alongside the cached `figure_id`:

```json
{
  "figure_id": "fig_1",
  "patch": [
    {"op": "replace", "path": "/axes/0/config/title", "value": "Updated Title"}
  ],
  "fmt": "svg",
  "include_qa": true
}
```

The original `fig_1` stays immutable in the LRU cache (safe for side-by-side comparison or `compose`), and the response returns the new `figure_id` along with `"parent_figure_id": "fig_1"`.

## All 10 Tools (`--all-tools`)

With `--all-tools` (or `--legacy-tools`), `tools/list` exposes `plotato_exec` alongside all 9 specialized tools for full backward compatibility:

| Tool | Purpose |
| --- | --- |
| `plotato_schema` | Inspect auto-derived schema topics (`overview`, `spec`, `series`, `layers`, `controls`, `display_list`, `scales`, `themes`, `journals`, `colormaps`, `palettes`, `geo`, `grammar`, `compose`, `datashade`, `streaming`, `wasm`, `cvd`, `lint`) with optional `lang` idioms. |
| `plotato_exec` | Unified token-efficient tool for `spec`, `grammar`, `display_list`, `compose`, and incremental `patch` + `figure_id` workflows across all output formats including `tiff`. |
| `plotato_render` | Render a `FigureSpec 1.0` JSON or cached `figure_id` to `png`, `svg`, `pdf`, `html`, `embed`, `typst`, `tiff`, or `json`. |
| `plotato_render_grammar` | Compile a declarative `GrammarSpec` JSON + columnar JSON table via `plotato-grammar`, render, cache under `figure_id`, and optionally attach QA. |
| `plotato_compose` | Non-destructively assemble cached `figure_id` handles, inline `FigureSpec` objects, and `null` spacers into a multi-panel plate. |
| `plotato_inspect` | Solve layout geometry, run publication and CVD QA rules (optionally with `compact: true`), and render an optional simulated CVD PNG preview. |
| `validate_figure_spec` | Validate a `FigureSpec 1.0` JSON string or object against schema and round-trip invariants. |
| `check_figure_qa` | Run the Publication QA engine with journal column/font presets, WCAG 2.1 contrast, overlap/clipping detection, and `strict` mode. |
| `render_figure_svg` | Render a `FigureSpec 1.0` JSON or cached `figure_id` directly to vector SVG. |
| `list_journal_presets` | List built-in journal and page/column dimension presets (Nature, Science, IEEE, PNAS, Cell, A4, and others). |

For Python sandboxed snippet execution and live Python API introspection over this same Rust core, see [`docs/CODEMODE.md`](./CODEMODE.md).
