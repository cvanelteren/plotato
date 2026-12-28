"""Thin 3-tool Code Mode and MCP wrapper for Plotato.

Exposes three token-efficient tools for AI coding agents and Model Context
Protocol (MCP) clients:

1. :func:`plotato_schema` — compact, live-introspected Python API signatures,
   topic directory, ``rc`` keys, and ``FigureSpec`` field inventory + example.
2. :func:`plotato_exec` — renders either declarative ``FigureSpec`` JSON
   directly in Rust (no Python ``exec``) or a Plotato Python script inside an
   isolated subprocess with AST screening, restricted builtins, and a hard
   timeout.
3. :func:`plotato_inspect` — inspects a ``Figure`` or ``FigureSpec`` JSON via
   Plotato's real Rust layout solver and reports bounds, geometry, layout
   warnings, and an accessible summary. Through :class:`CodeModeServer` / MCP,
   it also accepts a cached ``figure_id`` returned by ``plotato_exec``.

Security note
-------------
In default restricted mode (``allow_unsafe=False``), ``plotato_exec(code=...)``
provides defense-in-depth (static AST allowlist, restricted builtins, no dunder
or frame-introspection attribute access, blocked ``Figure.save()``, clean
environment, and an isolated subprocess with a hard timeout). It is intended
for trusted/semi-trusted agent plotting workflows, not as an OS-level VM or
container boundary for hostile multi-tenant code.

Run as an MCP JSON-RPC 2.0 server over stdio::

    python -m plotato.codemode
    plotato-mcp --output-dir ./figures
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TextIO

import plotato as plt

from ._codemode_catalog import _BANNED_AST_ATTRS as _BANNED_AST_ATTRS
from ._codemode_catalog import _BANNED_AST_NAMES as _BANNED_AST_NAMES
from ._codemode_catalog import _BARE_TOP_LEVEL_PRIORITY as _BARE_TOP_LEVEL_PRIORITY
from ._codemode_catalog import _MAX_CODE_BYTES as _MAX_CODE_BYTES
from ._codemode_catalog import _MAX_SPEC_BYTES as _MAX_SPEC_BYTES
from ._codemode_catalog import _SPECIAL_TOPICS as _SPECIAL_TOPICS
from ._codemode_catalog import _TOPIC_SPECS as _TOPIC_SPECS
from ._codemode_catalog import _VALID_OUTPUT_FORMATS as _VALID_OUTPUT_FORMATS
from ._codemode_catalog import (
    SUPPORTED_PROTOCOL_VERSIONS as SUPPORTED_PROTOCOL_VERSIONS,
)
from ._codemode_catalog import CodeModeExecError as CodeModeExecError
from ._codemode_catalog import _CachedFigure as _CachedFigure
from ._codemode_catalog import _UnknownToolError as _UnknownToolError
from ._codemode_exec import _execute_plot as _execute_plot
from ._codemode_exec import _png_dimensions as _png_dimensions
from ._codemode_exec import _render_spec_in_process as _render_spec_in_process
from ._codemode_exec import _validate_output_path as _validate_output_path
from ._codemode_exec import _worker_env as _worker_env
from ._codemode_exec import _write_output_file as _write_output_file
from ._codemode_exec import plotato_exec as plotato_exec
from ._codemode_inspect import _inspect_from_docs as _inspect_from_docs
from ._codemode_inspect import plotato_inspect as plotato_inspect
from ._codemode_measure import _check_rect_in_canvas as _check_rect_in_canvas
from ._codemode_measure import _map_axis_value_to_frac as _map_axis_value_to_frac
from ._codemode_measure import _measure_text_pt as _measure_text_pt
from ._codemode_measure import _positioned_text_rect as _positioned_text_rect
from ._codemode_measure import _projection_name as _projection_name
from ._codemode_measure import _rect_intersection_area as _rect_intersection_area
from ._codemode_measure import _series_kind as _series_kind
from ._codemode_measure import _validate_code_ast as _validate_code_ast
from ._codemode_schema import _build_rc_schema as _build_rc_schema
from ._codemode_schema import _build_spec_schema_doc as _build_spec_schema_doc
from ._codemode_schema import _build_submodule_schema as _build_submodule_schema
from ._codemode_schema import _compact_signature as _compact_signature
from ._codemode_schema import _describe_symbol as _describe_symbol
from ._codemode_schema import _first_doc_line as _first_doc_line
from ._codemode_schema import _require_bool as _require_bool
from ._codemode_schema import _require_dict_or_none as _require_dict_or_none
from ._codemode_schema import _require_str_or_none as _require_str_or_none
from ._codemode_schema import _resolve_exact_symbol as _resolve_exact_symbol
from ._codemode_schema import _resolve_target as _resolve_target
from ._codemode_schema import _resolve_topic_entries as _resolve_topic_entries
from ._codemode_schema import _safe_getattr as _safe_getattr
from ._codemode_schema import _search_symbols as _search_symbols
from ._codemode_schema import plotato_schema as plotato_schema
from ._codemode_server import MCP_TOOLS as MCP_TOOLS
from ._codemode_server import CodeModeServer as CodeModeServer
from ._codemode_server import _is_valid_mcp_request_id as _is_valid_mcp_request_id


def serve_mcp(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    server: CodeModeServer | None = None,
) -> int:
    """Run the Plotato Code Mode MCP server over newline-delimited JSON-RPC stdio.

    Parameters
    ----------
    stdin : TextIO, optional
        Input text stream supplying newline-delimited JSON-RPC messages (defaults to ``sys.stdin``).
    stdout : TextIO, optional
        Output text stream receiving newline-delimited JSON-RPC responses (defaults to ``sys.stdout``).
    server : CodeModeServer, optional
        Pre-configured :class:`CodeModeServer` instance (creates a default server when ``None``).

    Returns
    -------
    int
        Process exit status code (``0`` on clean EOF).
    """
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    srv = server if server is not None else CodeModeServer()

    for line in in_stream:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
        except json.JSONDecodeError as exc:
            resp: dict[str, object] | list[dict[str, object]] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            resp = srv.handle_payload(req)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m plotato.codemode`` and ``plotato-mcp``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line argument vector overriding ``sys.argv[1:]`` when supplied.

    Returns
    -------
    int
        Process exit status code returned by :func:`serve_mcp`.
    """
    parser = argparse.ArgumentParser(
        prog="plotato-mcp",
        description="Plotato Code Mode MCP server (3 tools: schema, exec, inspect) over stdio.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Restrict output_path writes to files inside this directory.",
    )
    parser.add_argument(
        "--no-file-write",
        action="store_true",
        help="Disallow writing rendered figures to disk via output_path.",
    )
    parser.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Disable AST and builtin restrictions in plotato_exec (trusted code only).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Default subprocess timeout in seconds for plotato_exec (default: 15).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"plotato-codemode {plt.version()}",
    )
    args = parser.parse_args(argv)
    server = CodeModeServer(
        allowed_output_dir=args.output_dir,
        allow_file_write=not args.no_file_write,
        allow_unsafe=args.allow_unsafe,
        default_timeout_s=args.timeout,
    )
    return serve_mcp(server=server)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MCP_TOOLS",
    "CodeModeExecError",
    "CodeModeServer",
    "main",
    "plotato_exec",
    "plotato_inspect",
    "plotato_schema",
    "serve_mcp",
]
