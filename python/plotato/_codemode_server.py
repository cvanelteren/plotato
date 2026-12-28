"""MCP tool registry and JSON-RPC CodeModeServer implementation."""

from __future__ import annotations

import collections
import copy
import json
import math
import os
from typing import Any

import plotato as plt
from plotato.figure import Figure

from ._codemode_catalog import (
    SUPPORTED_PROTOCOL_VERSIONS,
    _CachedFigure,
    _UnknownToolError,
)
from ._codemode_exec import _execute_plot
from ._codemode_inspect import _inspect_from_docs, plotato_inspect
from ._codemode_schema import _require_bool, _require_str_or_none, plotato_schema

MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "plotato_schema",
        "description": (
            "Discover Plotato's live Python API signatures, topics, rc keys, "
            "colormaps, projections, or FigureSpec field inventory on demand."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": (
                        "Topic name (figure, axes, 1d, 2d, stats, dynamical, geo, 3d, "
                        "bio, chem, sci_proj, formatting, guides, colormaps, themes, "
                        "backends, animation, rc, spec) or exact symbol like Axes.plot."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": "Keyword search across public Plotato symbols, rc keys, and colormaps.",
                },
                "detail": {
                    "type": "string",
                    "enum": ["compact", "full"],
                    "default": "compact",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 25,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "plotato_exec",
        "description": (
            "Render a Plotato figure from either a sandboxed Python snippet "
            "(with plt, np, math, and optional data) or a declarative FigureSpec JSON."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python snippet using plt (plotato) and np (numpy). Mutually exclusive with spec.",
                },
                "spec": {
                    "oneOf": [{"type": "string"}, {"type": "object"}],
                    "description": "Declarative FigureSpec JSON string or object. Mutually exclusive with code.",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["png", "svg", "pdf", "html", "typst", "json"],
                    "default": "png",
                },
                "dpi": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 1200,
                    "default": 150.0,
                },
                "backend": {
                    "type": "string",
                    "description": "Optional render backend override (cpu, wgpu, wgpu-quality, typst, svg, pdf).",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional path to save the rendered artifact.",
                },
                "return_base64": {"type": "boolean", "default": True},
                "include_inspect": {"type": "boolean", "default": True},
                "include_spec": {"type": "boolean", "default": False},
                "timeout_s": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 300.0,
                    "default": 15.0,
                },
                "data": {
                    "type": "object",
                    "description": "Optional JSON object injected as `data` in Python code mode.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "plotato_inspect",
        "description": (
            "Inspect a FigureSpec JSON or cached figure_id from plotato_exec and "
            "return solved layout bounds, overlap/clipping warnings, and an accessible summary."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {
                    "oneOf": [{"type": "string"}, {"type": "object"}],
                    "description": "FigureSpec JSON string or object. Mutually exclusive with figure_id.",
                },
                "figure_id": {
                    "type": "string",
                    "description": "Cached figure_id returned by an earlier plotato_exec call.",
                },
                "check_overlaps": {"type": "boolean", "default": True},
                "cvd": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "When true, runs Plotato's pure-Rust publication & CVD accessibility linter "
                        "(palette separability, rainbow colormap risk, WCAG contrast, fonts, overlaps)."
                    ),
                },
                "journal": {
                    "type": ["string", "null"],
                    "description": (
                        "Optional target journal preset name (e.g. 'nature', 'science', 'pnas', "
                        "'cell', 'ieee', 'aps', 'elsevier', 'agu') for width and font size checks."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
)


def _is_valid_mcp_request_id(val: Any) -> bool:
    return isinstance(val, str) or (isinstance(val, int) and not isinstance(val, bool))


class CodeModeServer:
    """Stateful 3-tool MCP JSON-RPC 2.0 server for Plotato Code Mode.

    Maintains a bounded LRU cache of recently rendered ``FigureSpec`` + solved
    layout pairs so agents can inspect figures by ``figure_id`` instantly
    without resending full JSON specs.

    Parameters
    ----------
    allowed_output_dir : str or os.PathLike, optional
        Optional directory confining ``output_path`` file writes from ``plotato_exec``.
    allow_file_write : bool, default True
        Allow writing rendered artifacts to disk when ``output_path`` is supplied.
    allow_unsafe : bool, default False
        Disable AST and builtin restrictions in ``plotato_exec`` subprocess execution.
    default_timeout_s : float, default 15.0
        Default hard subprocess wall-clock timeout in seconds (must lie in ``[0.1, 300.0]``).
    max_cached_figures : int, default 16
        Maximum number of rendered figures kept in the LRU cache for ``figure_id`` inspection.
    """

    def __init__(
        self,
        *,
        allowed_output_dir: str | os.PathLike[str] | None = None,
        allow_file_write: bool = True,
        allow_unsafe: bool = False,
        default_timeout_s: float = 15.0,
        max_cached_figures: int = 16,
    ) -> None:
        self.allowed_output_dir = allowed_output_dir
        self.allow_file_write = _require_bool(allow_file_write, "allow_file_write")
        self.allow_unsafe = _require_bool(allow_unsafe, "allow_unsafe")
        if (
            not isinstance(default_timeout_s, (int, float))
            or isinstance(default_timeout_s, bool)
            or not math.isfinite(float(default_timeout_s))
            or not (0.1 <= float(default_timeout_s) <= 300.0)
        ):
            raise ValueError(
                f"default_timeout_s must be in [0.1, 300], got {default_timeout_s!r}"
            )
        self.default_timeout_s = float(default_timeout_s)
        self.max_cached_figures = max(1, int(max_cached_figures))
        self.protocol_version: str | None = None
        self._figures: collections.OrderedDict[str, _CachedFigure] = (
            collections.OrderedDict()
        )
        self._next_id = 1

    def list_tools(self) -> list[dict[str, Any]]:
        """Return deep copies of the registered MCP tool definitions with live server defaults.

        Returns
        -------
        list of dict
            List of MCP tool specification dictionaries for ``plotato_schema``,
            ``plotato_exec``, and ``plotato_inspect``.
        """
        tools = [copy.deepcopy(t) for t in MCP_TOOLS]
        for tool in tools:
            if tool["name"] == "plotato_exec":
                tool["inputSchema"]["properties"]["timeout_s"]["default"] = (
                    self.default_timeout_s
                )
        return tools

    def _cache_figure(self, cached: _CachedFigure) -> str:
        fig_id = f"fig_{self._next_id}"
        self._next_id += 1
        self._figures[fig_id] = cached
        self._figures.move_to_end(fig_id)
        while len(self._figures) > self.max_cached_figures:
            self._figures.popitem(last=False)
        return fig_id

    def get_cached_spec(self, figure_id: str) -> str:
        """Retrieve the compact serialized ``FigureSpec`` JSON for a cached ``figure_id``.

        Parameters
        ----------
        figure_id : str
            Identifier returned by an earlier ``plotato_exec`` call on this server.

        Returns
        -------
        str
            Compact JSON string representing the cached ``FigureSpec`` document.
        """
        cached = self._get_cached_figure(figure_id)
        return json.dumps(cached.spec_doc, separators=(",", ":"))

    def _get_cached_figure(self, figure_id: str) -> _CachedFigure:
        if figure_id not in self._figures:
            raise KeyError(f"Unknown or evicted figure_id: {figure_id!r}")
        self._figures.move_to_end(figure_id)
        return self._figures[figure_id]

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Dispatch a single Plotato Code Mode tool call by name.

        Parameters
        ----------
        name : {'plotato_schema', 'plotato_exec', 'plotato_inspect'}
            Registered MCP tool name to execute.
        arguments : dict of str to Any, optional
            JSON object of keyword arguments validated against the tool's input schema.

        Returns
        -------
        dict of str to Any
            Structured JSON-serializable tool output dictionary.
        """
        args = arguments if arguments is not None else {}
        if not isinstance(args, dict):
            raise TypeError("Tool arguments must be a JSON object.")

        if name == "plotato_schema":
            allowed = {"topic", "query", "detail", "limit"}
            extra = set(args) - allowed
            if extra:
                raise ValueError(
                    f"Unexpected arguments for plotato_schema: {sorted(extra)}"
                )
            detail = args.get("detail")
            limit = args.get("limit")
            if limit is not None and (
                isinstance(limit, bool)
                or not isinstance(limit, int)
                or not (1 <= limit <= 100)
            ):
                raise ValueError(f"limit must be an integer in [1, 100], got {limit!r}")
            return plotato_schema(
                topic=args.get("topic"),
                query=args.get("query"),
                detail="compact" if detail is None else detail,
                limit=25 if limit is None else limit,
            )

        if name == "plotato_exec":
            allowed = {
                "code",
                "spec",
                "output_format",
                "dpi",
                "backend",
                "output_path",
                "return_base64",
                "include_inspect",
                "include_spec",
                "timeout_s",
                "data",
            }
            extra = set(args) - allowed
            if extra:
                raise ValueError(
                    f"Unexpected arguments for plotato_exec: {sorted(extra)}"
                )
            raw_inc_spec = args.get("include_spec")
            user_wants_spec = (
                False
                if raw_inc_spec is None
                else _require_bool(raw_inc_spec, "include_spec")
            )
            out_fmt = args.get("output_format")
            dpi = args.get("dpi")
            ret_b64 = args.get("return_base64")
            inc_insp = args.get("include_inspect")
            timeout_s = args.get("timeout_s")
            res, cached = _execute_plot(
                code=args.get("code"),
                spec=args.get("spec"),
                output_format="png" if out_fmt is None else out_fmt,
                dpi=150.0 if dpi is None else dpi,
                backend=args.get("backend"),
                output_path=args.get("output_path"),
                return_base64=(
                    True if ret_b64 is None else _require_bool(ret_b64, "return_base64")
                ),
                include_inspect=(
                    True
                    if inc_insp is None
                    else _require_bool(inc_insp, "include_inspect")
                ),
                include_spec=user_wants_spec,
                timeout_s=self.default_timeout_s if timeout_s is None else timeout_s,
                allow_unsafe=self.allow_unsafe,
                data=args.get("data"),
                allowed_output_dir=self.allowed_output_dir,
                allow_file_write=self.allow_file_write,
            )
            res["figure_id"] = self._cache_figure(cached)
            return res

        if name == "plotato_inspect":
            allowed = {"spec", "figure_id", "check_overlaps", "cvd", "journal"}
            extra = set(args) - allowed
            if extra:
                raise ValueError(
                    f"Unexpected arguments for plotato_inspect: {sorted(extra)}"
                )
            spec = args.get("spec")
            figure_id = _require_str_or_none(args.get("figure_id"), "figure_id")
            if (spec is None) == (figure_id is None):
                raise ValueError("Provide exactly one of `spec` or `figure_id`.")
            chk_raw = args.get("check_overlaps")
            chk = True if chk_raw is None else _require_bool(chk_raw, "check_overlaps")
            cvd_flag = _require_bool(args["cvd"], "cvd") if "cvd" in args else False
            journal_name = _require_str_or_none(args.get("journal"), "journal")
            if figure_id is not None:
                cached = self._get_cached_figure(figure_id)
                out = _inspect_from_docs(
                    cached.spec_doc,
                    cached.layout_doc,
                    check_overlaps=chk,
                    render_dpi=cached.render_dpi,
                )
                if cvd_flag or journal_name is not None:
                    fig_cached = Figure.from_json(
                        json.dumps(cached.spec_doc, separators=(",", ":"))
                    )
                    report = fig_cached.check(journal=journal_name, cvd=cvd_flag)
                    out["check"] = report.to_dict()
                    if not report.ok:
                        out["ok"] = False
                        out["status"] = "errors"
                    elif report.warning_count > 0 and out["status"] == "ok":
                        out["status"] = "warnings"
                    out["summary"] = (
                        f"{out['summary']} Publication check: score={report.score}/100 "
                        f"({report.error_count} errors, {report.warning_count} warnings, {report.info_count} info)."
                    )
                out["figure_id"] = figure_id
                return out
            assert spec is not None
            return plotato_inspect(
                spec,
                check_overlaps=chk,
                cvd=cvd_flag,
                journal=journal_name,
            )

        raise _UnknownToolError(f"Unknown tool: {name!r}")

    def handle_request(self, request: Any) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict and return a response dict (or ``None`` for notifications).

        Parameters
        ----------
        request : dict or Any
            Decoded JSON-RPC 2.0 request object containing ``jsonrpc``, ``method``,
            optional ``id``, and optional ``params`` mapping.

        Returns
        -------
        dict of str to Any or None
            JSON-RPC 2.0 response dictionary (result or structured error), or ``None``
            when ``request`` is a valid notification without an ``id``.
        """
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }

        has_id = "id" in request
        req_id = request.get("id")
        if has_id and not _is_valid_mcp_request_id(req_id):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: id must be a string or integer.",
                },
            }

        method = request.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: method must be a non-empty string.",
                },
            }

        params = request.get("params")
        if "params" in request and not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {
                    "code": -32602 if has_id else -32600,
                    "message": "params must be a JSON object when provided.",
                },
            }

        # Valid notifications (no id) require no response.
        if not has_id:
            return None

        if method == "initialize":
            client_proto = (
                params.get("protocolVersion") if isinstance(params, dict) else None
            )
            proto = (
                client_proto
                if isinstance(client_proto, str)
                and client_proto in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[0]
            )
            self.protocol_version = proto
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "plotato-codemode",
                        "version": plt.version(),
                    },
                    "instructions": (
                        "Use plotato_schema to look up compact Plotato signatures or FigureSpec "
                        "keys, plotato_exec to render Python or FigureSpec JSON figures, and "
                        "plotato_inspect to check layout bounds and overlaps."
                    ),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "tools/call requires params.name string.",
                    },
                }
            tool_name = params["name"]
            tool_args = params.get("arguments")
            if tool_args is not None and not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "tools/call params.arguments must be an object.",
                    },
                }
            try:
                tool_res = self.call_tool(tool_name, tool_args)
            except _UnknownToolError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:  # plotato-broad-except: MCP tool boundary
                err_payload: dict[str, Any] = {
                    "error": str(exc),
                    "error_type": getattr(exc, "error_type", type(exc).__name__),
                }
                cm_stdout = getattr(exc, "codemode_stdout", "")
                cm_stderr = getattr(exc, "codemode_stderr", "")
                cm_tb = getattr(exc, "codemode_traceback", "")
                if cm_stdout:
                    err_payload["stdout"] = cm_stdout
                if cm_stderr:
                    err_payload["stderr"] = cm_stderr
                if cm_tb:
                    err_payload["traceback"] = cm_tb
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload)}],
                        "isError": True,
                    },
                }

            content: list[dict[str, Any]] = []
            if (
                tool_name == "plotato_exec"
                and tool_res.get("output_format") == "png"
                and "data_base64" in tool_res
            ):
                b64 = tool_res["data_base64"]
                meta = {k: v for k, v in tool_res.items() if k != "data_base64"}
                content.append({"type": "text", "text": json.dumps(meta)})
                content.append({"type": "image", "data": b64, "mimeType": "image/png"})
            else:
                content.append({"type": "text", "text": json.dumps(tool_res)})

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": False},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    def handle_payload(
        self, payload: Any
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Handle a decoded JSON-RPC message or batch (per negotiated MCP version).

        Parameters
        ----------
        payload : dict, list of dict, or Any
            Decoded JSON-RPC 2.0 single request object or batch array parsed from a
            client message frame.

        Returns
        -------
        dict, list of dict, or None
            Single JSON-RPC response, list of batch responses (for protocol versions
            permitting batching), or ``None`` if only notifications were received.
        """
        if isinstance(payload, list):
            if self.protocol_version == "2025-06-18" or len(payload) == 0:
                return {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: JSON-RPC batching is not supported for this message or protocol version.",
                    },
                }
            replies: list[dict[str, Any]] = []
            for item in payload:
                reply = self.handle_request(item)
                if reply is not None:
                    replies.append(reply)
            return replies if replies else None
        return self.handle_request(payload)
