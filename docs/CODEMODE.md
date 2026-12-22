# Plotato Code Mode and MCP Server (`plotato.codemode`)

`plotato.codemode` exposes Plotato to AI coding agents and Model Context Protocol (MCP) clients through three compact tools instead of dozens of per-plot tools.

## The three tools

1. `plotato_schema(topic=None, query=None, detail="compact", limit=25)`
   Lists plotting topics, searches live public Plotato signatures, inspects `rc` keys, and returns a `FigureSpec` JSON field inventory with a working minimal example.
2. `plotato_exec(code=None, spec=None, output_format="png", dpi=150.0, ...)`
   Renders either a declarative `FigureSpec` JSON document directly in Rust (no Python `exec`) or a Python plotting snippet in an isolated subprocess. Supports `png`, `svg`, `pdf`, `html`, `typst`, and `json`.
3. `plotato_inspect(target, check_overlaps=True)`
   Runs Plotato's Rust layout solver on a `Figure` or `FigureSpec` JSON (string or dict) and returns solved bounds, overlap/clipping warnings, and a plain-English summary. Through `CodeModeServer` or MCP, `plotato_inspect` also accepts a cached `figure_id` returned by `plotato_exec`.

## Run as an MCP server (stdio)

Start the zero-dependency JSON-RPC 2.0 MCP server over stdio (supports MCP `2025-06-18`, `2025-03-26` including JSON-RPC batches, and `2024-11-05`):

```bash
python -m plotato.codemode
# or, after installing the package:
plotato-mcp --output-dir ./figures
```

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

Available CLI flags:

- `--output-dir DIR`: restrict `output_path` writes to files inside `DIR`.
- `--no-file-write`: disable all `output_path` disk writes.
- `--timeout SECONDS`: set default subprocess timeout in seconds for `plotato_exec` (default `15`).
- `--allow-unsafe`: disable AST and builtin restrictions for trusted local scripts.
- `--version`: print the server version and exit.

When `plotato_exec` returns a PNG over MCP, the server emits a JSON metadata text block and a native MCP `image` content block so vision-capable clients can inspect the rendered figure directly.

## Python API

```python
from plotato.codemode import plotato_schema, plotato_exec, plotato_inspect

# 1. Discover compact signatures on demand
info = plotato_schema(topic="1d")
sig = plotato_schema(topic="Axes.pcolormesh", detail="full")

# 2. Execute Python plotting code in an isolated subprocess
res = plotato_exec(
    code='''
fig, ax = plt.subplots(figsize=(5, 3.2))
x = np.linspace(0, 2 * np.pi, 200)
ax.plot(x, np.sin(x), label="sin")
ax.format(xlabel="Phase ($x$)", ylabel="Amplitude ($y$)", title="Wave")
ax.legend()
''',
    output_format="png",
    dpi=150,
    include_spec=True,
)
print(res["inspect"]["summary"])

# 3. Re-render declarative FigureSpec JSON directly in Rust (no Python exec)
svg_res = plotato_exec(spec=res["spec_json"], output_format="svg")

# 4. Inspect any Figure or FigureSpec JSON
report = plotato_inspect(res["spec_json"])
```

## Security model

In default restricted mode (`allow_unsafe=False`), `plotato_exec(code=...)` combines:

- Static AST screening that allows only safe scientific imports and blocks dunder attributes, frame introspection, and direct file I/O helpers.
- Restricted builtins and disabled `Figure.save()` inside the worker.
- A fresh subprocess per call with a clean temporary working directory, stripped environment variables, CPU limits (on POSIX), and a hard wall-clock timeout.
- Host-side `output_path` resolution that enforces `--output-dir` and blocks symlink escapes and directory targets.

This design provides defense-in-depth for agent plotting workflows and protects host `plt.rc` state. It is not an OS-level VM or container sandbox for hostile multi-tenant code. For untrusted external input, prefer declarative `plotato_exec(spec=...)` or run the server inside a container.
