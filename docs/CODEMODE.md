# Plotato Code Mode and MCP Server (`plotato.codemode`)

`plotato.codemode` is a thin, backward-compatible Python adapter layered over Plotato's unified Rust MCP core (`crates/plotato-mcp`). Backend schema derivation, `FigureSpec` JSON patching, Arrow grammar compilation, `DisplayList` overlays, patchwork composition, and publication QA delegate directly to Rust, while Python adds sandboxed snippet execution and live Python API introspection.

## The Three Unified Tools

1. `plotato_schema(topic=None, *, query=None, search=None, lang=None, detail="compact", limit=25)`
   - Auto-scans live `plt.__all__`, `Figure`, `Axes`, and submodules (`bio`, `chem`, `sci_proj`) on `search=` / `query=` so newly added public APIs are immediately discoverable without catalog edits.
   - Delegates `topic="spec"`, backend schema topics (`series`, `layers`, `controls`, `display_list`, `scales`, `palettes`, `journals`, `lint`), and multi-language `lang=` (`"json"`, `"python"`, `"rust"`, `"julia"`, `"r"`, `"ts"`) directly to Rust `plotato-mcp`.
2. `plotato_exec(code=None, *, spec=None, patch=None, grammar=None, display_list=None, compose=None, output_format="png", fmt=None, dpi=150.0, include_qa=False, ...)`
   - Executes either a sandboxed Python snippet (`code=`) in an isolated subprocess, or delegates declarative `spec`, `grammar` + `data`, `display_list`, `compose`, and incremental RFC 6902 `patch` + `figure_id` workflows directly to Rust.
   - Supports `png`, `svg`, `pdf`, `html`, `typst`, `tiff`, and `json`.
3. `plotato_inspect(target, *, check_overlaps=True, cvd=False, journal=None, strict=False, compact=False)`
   - Runs Plotato's Rust layout solver and publication/CVD QA engine on a live `Figure`, `FigureSpec` JSON, or cached `figure_id`. Pass `compact=True` for the concise token-efficient Rust payload.

## Run as an MCP Server (stdio)

Start the Python Code Mode MCP server over stdio (supports MCP `2025-06-18`, `2025-03-26` including batches, and `2024-11-05`):

```bash
python -m plotato.codemode --output-dir ./figures
```

For zero-Python native Rust deployments (advertising the compact 3-tool set by default), run the standalone `plotato-mcp` binary — see [`docs/MCP_SERVER.md`](./MCP_SERVER.md).

Example MCP client configuration:

```json
{
  "mcpServers": {
    "plotato": {
      "command": "python",
      "args": ["-m", "plotato.codemode", "--output-dir", "./figures"]
    }
  }
}
```

### CLI Flags (`python -m plotato.codemode`)

- `--output-dir DIR`: restrict `output_path` writes to files inside `DIR`.
- `--no-file-write`: disable all `output_path` disk writes.
- `--timeout SECONDS`: set default subprocess timeout in seconds for `plotato_exec` (default `15`).
- `--allow-unsafe`: disable AST and builtin restrictions for trusted local scripts.
- `--version`: print the server version and exit.

## Python API Examples

```python
from plotato.codemode import CodeModeServer, plotato_exec, plotato_inspect, plotato_schema

# 1. Discover live Python APIs or multi-language idioms from the unified Rust schema
hits = plotato_schema(search="isosurface")
rust_layers = plotato_schema(topic="layers", lang="rust")

# 2. Execute Python plotting code in an isolated subprocess
server = CodeModeServer(allow_file_write=False)
res = server.call_tool(
    "plotato_exec",
    {
        "code": (
            "fig, ax = plt.subplots(figsize=(5, 3.2))\n"
            "x = np.linspace(0, 2 * np.pi, 200)\n"
            'ax.plot(x, np.sin(x), label="sin")\n'
            'ax.format(xlabel="Phase ($x$)", ylabel="Amplitude ($y$)", title="Wave")\n'
            "ax.legend()"
        ),
        "output_format": "svg",
    },
)

# 3. Iterate incrementally with RFC 6902 patch + figure_id (delegated to Rust)
patched = server.call_tool(
    "plotato_exec",
    {
        "figure_id": res["figure_id"],
        "patch": [{"op": "replace", "path": "/axes/0/config/title", "value": "Refined Wave"}],
        "fmt": "svg",
        "include_qa": True,
    },
)

# 4. Compact Rust layout + WCAG/CVD QA inspection
qa = server.call_tool(
    "plotato_inspect",
    {"figure_id": patched["figure_id"], "cvd": True, "compact": True},
)
```

## Security Model

In default restricted mode (`allow_unsafe=False`), `plotato_exec(code=...)` combines:

- Static AST screening that allows only safe scientific imports and blocks dunder attributes, frame introspection, and direct file I/O helpers.
- Restricted builtins and disabled `Figure.save()` inside the worker.
- A fresh subprocess per call with a clean temporary working directory, stripped environment variables, CPU limits (on POSIX), and a hard wall-clock timeout.
- Host-side `output_path` resolution that enforces `--output-dir` and blocks symlink escapes and directory targets.

For untrusted external input, prefer declarative Rust `plotato_exec(spec=...)` / `grammar=...` / `patch=...` or the standalone zero-Python `plotato-mcp` binary (compact 3-tool mode by default).
