"""Isolated subprocess worker for ``plotato.codemode.plotato_exec``.

Reads a single JSON payload from stdin, executes user plotting code with
captured stdout/stderr (and optional restricted AST/builtin guards), renders the
resulting Plotato ``Figure``, and writes a single JSON response to the real
stdout stream.
"""

from __future__ import annotations

import base64
import builtins as _builtins
import contextlib
import io
import json
import math
import struct
import sys
import time
import traceback
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

# Safe builtin allowlist when running in restricted codemode (`allow_unsafe=False`).
_SAFE_BUILTIN_NAMES: tuple[str, ...] = (
    "abs",
    "all",
    "any",
    "ascii",
    "bin",
    "bool",
    "bytearray",
    "bytes",
    "callable",
    "chr",
    "complex",
    "dict",
    "divmod",
    "enumerate",
    "filter",
    "float",
    "format",
    "frozenset",
    "hash",
    "hex",
    "id",
    "int",
    "isinstance",
    "issubclass",
    "iter",
    "len",
    "list",
    "map",
    "max",
    "min",
    "next",
    "oct",
    "ord",
    "pow",
    "print",
    "range",
    "repr",
    "reversed",
    "round",
    "set",
    "slice",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    # Common exception types for clean try/except inside plotting scripts
    "ArithmeticError",
    "AssertionError",
    "AttributeError",
    "Exception",
    "IndexError",
    "KeyError",
    "LookupError",
    "NotImplementedError",
    "RuntimeError",
    "StopIteration",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
)

SAFE_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "plotato",
        "numpy",
        "math",
        "statistics",
        "datetime",
        "decimal",
        "fractions",
        "itertools",
        "functools",
        "collections",
        "json",
        "re",
        "random",
        "colorsys",
        "dataclasses",
        "typing",
        "numbers",
        "bisect",
        "heapq",
        "string",
        "textwrap",
        "pandas",
        "polars",
        "scipy",
        "xarray",
    }
)

BLOCKED_SUBMODULES: frozenset[str] = frozenset(
    {
        "plotato.codemode",
        "plotato._codemode_worker",
        "plotato.viewer",
        "plotato.geo_io",
        "plotato.magic",
        "plotato.sphinx_ext",
        "plotato.external",
        "scipy.io",
        "pandas.io",
    }
)


def _is_allowed_import(name: str) -> bool:
    if not name or name.startswith("_"):
        return False
    root = name.split(".", 1)[0]
    if root not in SAFE_IMPORT_ROOTS:
        return False
    for blocked in BLOCKED_SUBMODULES:
        if name == blocked or name.startswith(blocked + "."):
            return False
    return True


def _make_restricted_builtins() -> dict[str, object]:
    safe: dict[str, object] = {
        name: getattr(_builtins, name)
        for name in _SAFE_BUILTIN_NAMES
        if hasattr(_builtins, name)
    }

    def _safe_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if level != 0:
            raise ImportError("Relative imports are disabled in restricted codemode.")
        if not _is_allowed_import(name):
            raise ImportError(
                f"Import of {name!r} is not allowed in restricted codemode."
            )
        if fromlist:
            for item in fromlist:
                if isinstance(item, str) and item.startswith("_"):
                    raise ImportError(
                        f"Importing private attribute {item!r} is not allowed in restricted codemode."
                    )
                if isinstance(item, str) and not _is_allowed_import(f"{name}.{item}"):
                    raise ImportError(
                        f"Import of '{name}.{item}' is not allowed in restricted codemode."
                    )
        return _builtins.__import__(name, globals, locals, fromlist, level)

    safe["__import__"] = _safe_import
    return safe


def _png_dimensions(png_bytes: bytes) -> tuple[int | None, int | None]:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return None, None


def _render_figure(
    fig: Figure | _FigureMixinHost,
    *,
    output_format: str,
    dpi: float,
    backend: str | None,
) -> dict[str, object]:
    fmt = output_format.lower().strip()
    eff_backend = backend
    if fmt == "png":
        if eff_backend is None and getattr(fig, "text_mode", "mathtext") != "typst":
            eff_backend = "cpu"
        raw = fig.to_png(dpi=dpi, backend=eff_backend)
        w_px, h_px = _png_dimensions(raw)
        return {
            "output_format": "png",
            "mime_type": "image/png",
            "size_bytes": len(raw),
            "width_px": w_px,
            "height_px": h_px,
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    if fmt == "svg":
        text = fig.to_svg(backend=eff_backend)
        return {
            "output_format": "svg",
            "mime_type": "image/svg+xml",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    if fmt == "pdf":
        raw = fig.to_pdf(backend=eff_backend)
        return {
            "output_format": "pdf",
            "mime_type": "application/pdf",
            "size_bytes": len(raw),
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    if fmt == "html":
        text = fig.to_embed_html()
        return {
            "output_format": "html",
            "mime_type": "text/html",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    if fmt == "typst":
        text = fig.to_typst()
        return {
            "output_format": "typst",
            "mime_type": "text/plain",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    if fmt == "tiff":
        raw = fig.to_tiff(dpi=dpi)
        return {
            "output_format": "tiff",
            "mime_type": "image/tiff",
            "size_bytes": len(raw),
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    if fmt == "json":
        text = fig.to_json()
        return {
            "output_format": "json",
            "mime_type": "application/json",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    raise ValueError(f"Unsupported output_format: {output_format!r}")


def _apply_posix_limits(timeout_s: float) -> None:
    try:
        import resource

        cpu_limit = max(2, math.ceil(timeout_s) + 2)
        soft, hard = resource.getrlimit(resource.RLIMIT_CPU)
        new_soft = (
            cpu_limit if soft in (-1, resource.RLIM_INFINITY) else min(soft, cpu_limit)
        )
        new_hard = hard
        if hard not in (-1, resource.RLIM_INFINITY) and new_soft > hard:
            new_soft = hard
        resource.setrlimit(resource.RLIMIT_CPU, (new_soft, new_hard))
    except (ImportError, OSError, ValueError):
        return


def _run_payload(payload: dict[str, Any]) -> dict[str, object]:
    t0 = time.perf_counter()
    code: str = payload["code"]
    output_format: str = payload.get("output_format", "png")
    dpi: float = float(payload.get("dpi", 150.0))
    backend: str | None = payload.get("backend")
    allow_unsafe: bool = bool(payload.get("allow_unsafe", False))
    timeout_s: float = float(payload.get("timeout_s", 15.0))
    user_data = payload.get("data")

    _apply_posix_limits(timeout_s)

    import numpy as np

    import plotato as plt
    from plotato.axes import Axes
    from plotato.figure import Figure

    created_figures: list[Figure] = []
    shown_figures: list[Figure] = []
    orig_init = Figure.__init__
    orig_save = Figure.save
    orig_show = Figure.show

    def _tracked_init(self: Figure, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        created_figures.append(self)

    def _blocked_save(self: Figure, *args: object, **kwargs: object) -> None:
        raise PermissionError(
            "Direct file writes via Figure.save() are disabled in restricted codemode; "
            "pass output_path to plotato_exec instead."
        )

    def _noop_show(
        self: Figure,
        title: str | None = None,
        window: bool | None = None,
        block: bool | None = None,
    ) -> Figure:
        del title, window, block
        if self not in created_figures:
            created_figures.append(self)
        shown_figures.append(self)
        return self

    Figure.__init__ = _tracked_init  # type: ignore[method-assign]
    if not allow_unsafe:
        Figure.save = _blocked_save  # type: ignore[method-assign]
    Figure.show = _noop_show  # type: ignore[method-assign]

    exec_globals: dict[str, object] = {
        "__name__": "__plotato_codemode__",
        "plt": plt,
        "plotato": plt,
        "np": np,
        "math": math,
    }
    if user_data is not None:
        exec_globals["data"] = user_data
    if allow_unsafe:
        exec_globals["__builtins__"] = _builtins
    else:
        exec_globals["__builtins__"] = _make_restricted_builtins()

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        with (
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            compiled = compile(code, "<plotato_codemode>", "exec")
            exec(compiled, exec_globals, exec_globals)  # noqa: S102
    except Exception as exc:  # plotato-broad-except: arbitrary user snippet execution
        tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
        return {
            "ok": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": "".join(tb_lines)[-4000:],
            "stdout": stdout_buf.getvalue()[:4096],
            "stderr": stderr_buf.getvalue()[:4096],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        Figure.__init__ = orig_init  # type: ignore[method-assign]
        Figure.save = orig_save  # type: ignore[method-assign]
        Figure.show = orig_show  # type: ignore[method-assign]

    # Resolve the target Figure created by the script (including FacetGrid via `.fig`).
    target_fig: Figure | None = None
    for candidate_name in ("result", "fig", "figure"):
        val = exec_globals.get(candidate_name)
        if isinstance(val, Figure):
            target_fig = val
            break
        nested_fig = getattr(val, "fig", None)
        if isinstance(nested_fig, Figure):
            target_fig = nested_fig
            break
    if target_fig is None and shown_figures:
        target_fig = shown_figures[-1]
    if target_fig is None and created_figures:
        target_fig = created_figures[-1]
    if target_fig is None:
        for candidate_name in ("ax", "axes"):
            val = exec_globals.get(candidate_name)
            if isinstance(val, Axes):
                target_fig = val.figure
                break

    if target_fig is None:
        return {
            "ok": False,
            "error": (
                "No Plotato Figure was created. Call plt.subplots() or plt.figure() "
                "(or assign a Figure to `fig`)."
            ),
            "error_type": "ValueError",
            "stdout": stdout_buf.getvalue()[:4096],
            "stderr": stderr_buf.getvalue()[:4096],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        rendered = _render_figure(
            target_fig,
            output_format=output_format,
            dpi=dpi,
            backend=backend,
        )
        spec_json = target_fig.to_json()
        layout_json = target_fig.layout_json()
    except Exception as exc:  # plotato-broad-except: worker user figure render
        tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
        return {
            "ok": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
            "traceback": "".join(tb_lines)[-4000:],
            "stdout": stdout_buf.getvalue()[:4096],
            "stderr": stderr_buf.getvalue()[:4096],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    out: dict[str, object] = {
        "ok": True,
        **rendered,
        "spec_json": spec_json,
        "layout_json": layout_json,
        "stdout": stdout_buf.getvalue()[:4096],
        "stderr": stderr_buf.getvalue()[:4096],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    return out


def main() -> int:
    raw_in = sys.stdin.read()
    try:
        payload = json.loads(raw_in)
        result = _run_payload(payload)
    except Exception as exc:  # plotato-broad-except: worker top-level JSON boundary
        result = {
            "ok": False,
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
