# Plotato Native Rust MCP Server (`plotato-mcp`)

`plotato-mcp` is a standalone, zero-Python Model Context Protocol (MCP) JSON-RPC 2.0 stdio server written in Rust (`crates/plotato-mcp`). It exposes nine pure-Rust tools for schema discovery, declarative Arrow grammar compilation, patchwork figure composition, `FigureSpec 1.0` validation, CVD and WCAG publication QA, and multi-format rendering.

## Installation

Install from crates.io or build from a local checkout:

```bash
# Prebuilt crate install
cargo install plotato-mcp

# Or build a slim CPU-only binary from source (zero wgpu dependency)
cargo build --release --no-default-features -p plotato-mcp
```

The locally built binary lives at `target/release/plotato-mcp`.

## MCP Client Configuration

Disk writes via `output_path` stay disabled by default. Pass `--allow-output-dir DIR` to permit atomic file writes strictly inside one existing directory (path traversal, symlinks escaping the root, and writing to the directory itself are rejected):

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
| `--allow-output-dir DIR` | Disabled | Allow sandboxed atomic writes inside existing directory `DIR` |
| `--max-figures N` | `64` | LRU cache size for rendered `figure_id` handles (minimum `1`) |
| `--max-line-bytes N` | `33554432` | Maximum stdio JSON-RPC frame size in bytes (minimum `1024`) |
| `-V`, `--version` | - | Print the server version and exit |
| `-h`, `--help` | - | Print CLI usage help and exit |

## The 9 Native Tools

| Tool | Purpose |
| --- | --- |
| `plotato_schema` | Return live `FigureSpec 1.0` schema topics: series variants, scales, themes, journals, colormaps, curated Sanzo Wada and editorial palettes, Next-Gen Geo, declarative grammar specs, compose trees, datashade, streaming, WASM export, CVD modes, and publication QA rules. |
| `plotato_render` | Render a `FigureSpec 1.0` JSON document or cached `figure_id` to `png` (returned as a native MCP `image` block), `svg`, `pdf`, `html`, `embed`, `typst`, or canonical `json`. |
| `plotato_render_grammar` | Compile a declarative `GrammarSpec` JSON + columnar JSON table through `plotato-grammar` into a `FigureSpec`, render to `png`, `svg`, `pdf`, `html`, `typst`, or `json`, cache under `figure_id`, and optionally attach a QA report. |
| `plotato_compose` | Non-destructively assemble cached `figure_id` handles, inline `FigureSpec` objects, and `null` spacers into a unified multi-panel patchwork plate and cache the composed `figure_id`. |
| `plotato_inspect` | Solve layout geometry in typographic points, run all publication and CVD QA rules, and optionally render a simulated Protanopia, Deuteranopia, or Tritanopia PNG preview. |
| `validate_figure_spec` | Validate a `FigureSpec 1.0` JSON string or object against schema and round-trip invariants before rendering. |
| `check_figure_qa` | Run the pure-Rust Publication QA engine with journal column/font presets, WCAG 2.1 luminance contrast, overlap/clipping detection, and `strict` error gating. |
| `render_figure_svg` | Render a `FigureSpec 1.0` JSON or cached `figure_id` directly to grouped vector SVG. |
| `list_journal_presets` | List all built-in journal and column dimension presets (Nature, Science, IEEE, PNAS, Cell, and others). |

## Typical Agent Workflow

1. Call `list_journal_presets` or `plotato_schema` to retrieve valid `FigureSpec 1.0` fields, curated palettes (`wada_*`, `editorial_*`), and target column widths.
2. Call `plotato_render_grammar` (from columnar JSON data) or `plotato_render` (from `FigureSpec 1.0` JSON) to render and cache a `figure_id` with a native PNG preview.
3. Combine multiple cached `figure_id` panels into a manuscript plate with `plotato_compose`.
4. Call `check_figure_qa` or `plotato_inspect` to verify WCAG contrast, label overlaps, and colorblind separability, then export final vector `svg` or `pdf` artifacts into `--allow-output-dir`.

For Python subprocess execution inside MCP (`plotato_schema`, `plotato_exec`, `plotato_inspect`), see [`docs/CODEMODE.md`](./CODEMODE.md).
