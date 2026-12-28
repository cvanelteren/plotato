"""Sandboxed snippet execution and rendering helpers for code mode."""

from __future__ import annotations

import base64
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import plotato as plt
from plotato.figure import Figure

from ._codemode_catalog import (
    _MAX_CODE_BYTES,
    _MAX_SPEC_BYTES,
    _VALID_OUTPUT_FORMATS,
    CodeModeExecError,
    _CachedFigure,
)
from ._codemode_inspect import _inspect_from_docs
from ._codemode_measure import _validate_code_ast
from ._codemode_schema import _require_bool, _require_dict_or_none, _require_str_or_none


def _png_dimensions(png_bytes: bytes) -> tuple[int | None, int | None]:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return None, None


def _validate_output_path(
    output_path: str | os.PathLike[str],
    *,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> Path:
    if not allow_file_write:
        raise PermissionError("File output is disabled by server configuration.")
    raw_str = os.fspath(output_path)
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise ValueError("output_path must be a non-empty file path.")
    if raw_str.endswith("/") or (os.sep != "/" and raw_str.endswith(os.sep)):
        raise IsADirectoryError(f"output_path {raw_str!r} refers to a directory.")
    resolved = Path(raw_str).expanduser().resolve()
    if allowed_output_dir is not None:
        root = Path(allowed_output_dir).expanduser().resolve()
        if resolved == root:
            raise IsADirectoryError(
                f"output_path {str(resolved)!r} cannot be the allowed output directory itself."
            )
        if not resolved.is_relative_to(root):
            raise PermissionError(
                f"output_path {str(resolved)!r} escapes allowed output directory {str(root)!r}."
            )
    if resolved.exists() and resolved.is_dir():
        raise IsADirectoryError(f"output_path {str(resolved)!r} is a directory.")
    return resolved


def _write_output_file(
    output_path: str | os.PathLike[str],
    rendered: dict[str, Any],
    *,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> str:
    resolved = _validate_output_path(
        output_path,
        allowed_output_dir=allowed_output_dir,
        allow_file_write=allow_file_write,
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if "data_base64" in rendered:
        resolved.write_bytes(base64.b64decode(rendered["data_base64"]))
    elif "text" in rendered:
        resolved.write_text(rendered["text"], encoding="utf-8")
    else:
        raise RuntimeError("Rendered payload contains neither binary nor text content.")
    return str(resolved)


def _worker_env() -> dict[str, str]:
    """Build a minimal environment for the isolated execution subprocess."""
    env: dict[str, str] = {"PLOTATO_NO_RC": "1", "PYTHONNOUSERSITE": "1"}
    for key in (
        "PATH",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "FONTCONFIG_FILE",
        "FONTCONFIG_PATH",
        "XDG_CACHE_HOME",
        "XDG_DATA_DIRS",
        "SYSTEMROOT",
        "WINDIR",
    ):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    # Ensure the worker resolves the exact same `plotato` package as the host process.
    pkg_parent = str(Path(plt.__file__).resolve().parents[1])
    path_parts: list[str] = [pkg_parent]
    for entry in sys.path:
        if entry and entry not in path_parts:
            path_parts.append(entry)
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    return env


def _render_spec_in_process(
    spec: str | dict[str, object],
    *,
    output_format: str,
    dpi: float,
    backend: str | None,
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    if isinstance(spec, dict):
        spec_str = json.dumps(spec, separators=(",", ":"))
    elif isinstance(spec, str):
        spec_str = spec
        spec_doc = json.loads(spec)
        if not isinstance(spec_doc, dict):
            raise TypeError("spec JSON must decode to a JSON object.")
    else:
        raise TypeError(
            f"spec must be a JSON string or dict, got {type(spec).__name__}"
        )

    if len(spec_str.encode("utf-8")) > _MAX_SPEC_BYTES:
        raise ValueError("FigureSpec JSON exceeds maximum allowed size (20 MiB).")

    fig = Figure.from_json(spec_str)
    eff_backend = backend
    if output_format == "png":
        if eff_backend is None and getattr(fig, "text_mode", "mathtext") != "typst":
            eff_backend = "cpu"
        raw = fig.to_png(dpi=dpi, backend=eff_backend)
        w_px, h_px = _png_dimensions(raw)
        rendered: dict[str, object] = {
            "output_format": "png",
            "mime_type": "image/png",
            "size_bytes": len(raw),
            "width_px": w_px,
            "height_px": h_px,
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    elif output_format == "svg":
        text = fig.to_svg(backend=eff_backend)
        rendered = {
            "output_format": "svg",
            "mime_type": "image/svg+xml",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    elif output_format == "pdf":
        raw = fig.to_pdf(backend=eff_backend)
        rendered = {
            "output_format": "pdf",
            "mime_type": "application/pdf",
            "size_bytes": len(raw),
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    elif output_format == "html":
        text = fig.to_embed_html()
        rendered = {
            "output_format": "html",
            "mime_type": "text/html",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    elif output_format == "typst":
        text = fig.to_typst()
        rendered = {
            "output_format": "typst",
            "mime_type": "text/plain",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    elif output_format == "tiff":
        raw = fig.to_tiff(dpi=dpi)
        rendered = {
            "output_format": "tiff",
            "mime_type": "image/tiff",
            "size_bytes": len(raw),
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    elif output_format == "json":
        text = fig.to_json()
        rendered = {
            "output_format": "json",
            "mime_type": "application/json",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    else:
        raise ValueError(f"Unsupported output_format: {output_format!r}")

    layout_doc = json.loads(fig.layout_json())
    canonical_spec_doc = json.loads(fig.to_json())
    return rendered, canonical_spec_doc, layout_doc


def _apply_rust_patch(
    spec: str | dict[str, object],
    patch: str | list[dict[str, object]] | dict[str, object],
) -> tuple[str, int]:
    from plotato._plotato import mcp_apply_patch_json

    if isinstance(spec, dict):
        spec_str = json.dumps(spec, separators=(",", ":"))
    elif isinstance(spec, str):
        spec_str = spec
    else:
        raise TypeError(
            f"spec must be a JSON string or dict, got {type(spec).__name__}"
        )

    if isinstance(patch, str):
        decoded = json.loads(patch)
        patch_str = patch
    elif isinstance(patch, (list, dict)):
        decoded = patch
        patch_str = json.dumps(patch, separators=(",", ":"))
    else:
        raise TypeError(
            f"patch must be an RFC 6902 list, op dict, or JSON string, got {type(patch).__name__}"
        )

    op_count = len(decoded) if isinstance(decoded, list) else 1
    patched_spec_str = mcp_apply_patch_json(spec_str, patch_str)
    return patched_spec_str, op_count


def _build_spec_via_rust_exec(
    *,
    spec: str | dict[str, object] | None = None,
    grammar: str | dict[str, object] | None = None,
    data: dict[str, object] | None = None,
    display_list: str | dict[str, object] | None = None,
    axes_id: int = 0,
    display_list_label: str | None = None,
    compose: object = None,
    patch: str | list[dict[str, object]] | dict[str, object] | None = None,
) -> tuple[str, dict[str, object]]:
    """Compile grammar/display_list/compose/patch directly via Rust `plotato-mcp`."""
    from plotato._plotato import mcp_exec_json

    exec_args: dict[str, object] = {"fmt": "json", "return_content": True}
    if spec is not None:
        exec_args["spec"] = spec
    if grammar is not None:
        exec_args["grammar"] = grammar
        if data is not None:
            exec_args["data"] = data
    if display_list is not None:
        exec_args["display_list"] = display_list
        exec_args["axes_id"] = int(axes_id)
        if display_list_label is not None:
            exec_args["display_list_label"] = display_list_label
    if compose is not None:
        exec_args["compose"] = compose
    if patch is not None:
        exec_args["patch"] = patch

    envelope = json.loads(mcp_exec_json(json.dumps(exec_args, separators=(",", ":"))))
    spec_json = envelope.get("spec_json")
    content = envelope.get("content") or []
    meta = json.loads(content[0]["text"]) if content else {}
    if not isinstance(spec_json, str):
        spec_json = meta.get("text", "")
    if not isinstance(spec_json, str) or not spec_json:
        raise RuntimeError("Rust plotato_exec did not produce a FigureSpec.")
    return spec_json, meta


def _execute_plot(
    code: str | None = None,
    *,
    spec: str | dict[str, object] | None = None,
    patch: str | list[dict[str, object]] | dict[str, object] | None = None,
    grammar: str | dict[str, object] | None = None,
    display_list: str | dict[str, object] | None = None,
    axes_id: int = 0,
    display_list_label: str | None = None,
    compose: object = None,
    output_format: Literal[
        "png", "svg", "pdf", "html", "typst", "tiff", "json"
    ] = "png",
    fmt: str | None = None,
    dpi: float = 150.0,
    backend: str | None = None,
    output_path: str | os.PathLike[str] | None = None,
    return_base64: bool = True,
    include_inspect: bool = True,
    include_spec: bool = False,
    include_qa: bool = False,
    journal: str | None = None,
    strict: bool = False,
    cvd: bool = True,
    timeout_s: float = 15.0,
    allow_unsafe: bool = False,
    data: dict[str, object] | None = None,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> tuple[dict[str, Any], _CachedFigure]:
    t0 = time.perf_counter()

    has_rust_declarative = (
        spec is not None
        or grammar is not None
        or display_list is not None
        or compose is not None
    )
    if code is not None and has_rust_declarative:
        raise ValueError(
            "Provide either `code` or a declarative Rust input (`spec`, `grammar`, `display_list`, `compose`), not both."
        )
    if code is None and not has_rust_declarative:
        raise ValueError(
            "Provide exactly one of `code`, `spec`, `grammar`, `display_list`, or `compose`."
        )
    if patch is not None and code is not None:
        raise ValueError(
            "`patch` cannot be combined with `code`; use `spec` or `figure_id`."
        )

    raw_fmt = fmt if fmt is not None else output_format
    if not isinstance(raw_fmt, str):
        raise TypeError(f"output_format must be a string, got {type(raw_fmt).__name__}")
    eff_fmt = raw_fmt.strip().lower()
    if eff_fmt not in _VALID_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output_format {raw_fmt!r}; expected one of {sorted(_VALID_OUTPUT_FORMATS)}."
        )

    if (
        not isinstance(dpi, (int, float))
        or isinstance(dpi, bool)
        or not math.isfinite(float(dpi))
        or not (1.0 <= float(dpi) <= 1200.0)
    ):
        raise ValueError(f"dpi must be a finite number in [1, 1200], got {dpi!r}")
    dpi_f = float(dpi)

    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        or not math.isfinite(float(timeout_s))
        or not (0.1 <= float(timeout_s) <= 300.0)
    ):
        raise ValueError(f"timeout_s must be in [0.1, 300], got {timeout_s!r}")
    timeout_f = float(timeout_s)

    backend_str = _require_str_or_none(backend, "backend")
    ret_b64 = _require_bool(return_base64, "return_base64")
    inc_inspect = _require_bool(include_inspect, "include_inspect")
    inc_spec = _require_bool(include_spec, "include_spec")
    inc_qa = _require_bool(include_qa, "include_qa")
    strict_flag = _require_bool(strict, "strict")
    cvd_flag = _require_bool(cvd, "cvd")
    journal_str = _require_str_or_none(journal, "journal")
    unsafe_flag = _require_bool(allow_unsafe, "allow_unsafe")
    file_write_flag = _require_bool(allow_file_write, "allow_file_write")
    data_dict = _require_dict_or_none(data, "data")

    # Validate output_path permissions and directory constraints up front before execution.
    if output_path is not None:
        if not isinstance(output_path, (str, os.PathLike)):
            raise TypeError(
                f"output_path must be a string or path, got {type(output_path).__name__}"
            )
        _validate_output_path(
            output_path,
            allowed_output_dir=allowed_output_dir,
            allow_file_write=file_write_flag,
        )

    stdout_text = ""
    stderr_text = ""
    patch_ops_applied: int | None = None

    if has_rust_declarative:
        if grammar is not None or display_list is not None or compose is not None:
            resolved_spec_str, rust_meta = _build_spec_via_rust_exec(
                spec=spec,
                grammar=grammar,
                data=data_dict,
                display_list=display_list,
                axes_id=axes_id,
                display_list_label=display_list_label,
                compose=compose,
                patch=patch,
            )
            if "patch_ops" in rust_meta and isinstance(
                rust_meta["patch_ops"], (int, float)
            ):
                patch_ops_applied = int(rust_meta["patch_ops"])
            target_spec: str | dict[str, object] = resolved_spec_str
        elif patch is not None:
            assert spec is not None
            target_spec, patch_ops_applied = _apply_rust_patch(spec, patch)
        else:
            assert spec is not None
            target_spec = spec
        rendered, spec_doc, layout_doc = _render_spec_in_process(
            target_spec,
            output_format=eff_fmt,
            dpi=dpi_f,
            backend=backend_str,
        )
    else:
        assert code is not None
        if not isinstance(code, str) or not code.strip():
            raise ValueError("`code` must be a non-empty Python source string.")
        if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
            raise ValueError("`code` exceeds maximum allowed size (256 KiB).")
        if not unsafe_flag:
            _validate_code_ast(code)

        worker_payload = {
            "code": code,
            "output_format": eff_fmt,
            "dpi": dpi_f,
            "backend": backend_str,
            "allow_unsafe": unsafe_flag,
            "timeout_s": timeout_f,
            "data": data_dict,
        }
        payload_bytes = json.dumps(worker_payload).encode("utf-8")

        with tempfile.TemporaryDirectory(prefix="plotato_codemode_") as tmp_dir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "plotato._codemode_worker"],
                    input=payload_bytes,
                    capture_output=True,
                    cwd=tmp_dir,
                    env=_worker_env(),
                    timeout=timeout_f,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(
                    f"plotato_exec timed out after {timeout_f:.1f}s."
                ) from exc

        raw_out = proc.stdout.decode("utf-8", errors="replace").strip()
        if not raw_out:
            raw_err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise CodeModeExecError(
                f"plotato_exec worker exited with code {proc.returncode}: {raw_err[:1000]}",
                stderr=raw_err[:4096],
            )
        worker_res = json.loads(raw_out)
        if not worker_res.get("ok"):
            err_type = str(worker_res.get("error_type", "RuntimeError"))
            err_msg = str(worker_res.get("error", "Unknown error"))
            w_stdout = str(worker_res.get("stdout", ""))[:4096]
            w_stderr = str(worker_res.get("stderr", ""))[:4096]
            w_tb = str(worker_res.get("traceback", ""))[:4000]
            exc_obj: Exception
            if err_type == "PermissionError":
                exc_obj = PermissionError(err_msg)
            elif err_type == "SyntaxError":
                exc_obj = SyntaxError(err_msg)
            elif err_type == "ValueError":
                exc_obj = ValueError(err_msg)
            else:
                exc_obj = CodeModeExecError(
                    f"{err_type}: {err_msg}",
                    error_type=err_type,
                    stdout=w_stdout,
                    stderr=w_stderr,
                    traceback_text=w_tb,
                )
            for attr, val in (
                ("codemode_stdout", w_stdout),
                ("codemode_stderr", w_stderr),
                ("codemode_traceback", w_tb),
            ):
                setattr(exc_obj, attr, val)
            raise exc_obj

        spec_doc = json.loads(worker_res["spec_json"])
        layout_doc = json.loads(worker_res["layout_json"])
        stdout_text = worker_res.get("stdout", "")
        stderr_text = worker_res.get("stderr", "")
        rendered = {
            k: v
            for k, v in worker_res.items()
            if k
            in (
                "output_format",
                "mime_type",
                "size_bytes",
                "width_px",
                "height_px",
                "data_base64",
                "text",
            )
        }

    saved_path: str | None = None
    if output_path is not None:
        saved_path = _write_output_file(
            output_path,
            rendered,
            allowed_output_dir=allowed_output_dir,
            allow_file_write=file_write_flag,
        )

    render_dpi = dpi_f if eff_fmt in ("png", "tiff") else None
    result: dict[str, object] = {
        "ok": True,
        "output_format": rendered["output_format"],
        "mime_type": rendered["mime_type"],
        "size_bytes": rendered["size_bytes"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if patch_ops_applied is not None:
        result["patch_ops"] = patch_ops_applied
    if "width_px" in rendered:
        result["width_px"] = rendered["width_px"]
    if "height_px" in rendered:
        result["height_px"] = rendered["height_px"]
    if "text" in rendered:
        result["text"] = rendered["text"]
    if "data_base64" in rendered and ret_b64:
        result["data_base64"] = rendered["data_base64"]
    if saved_path is not None:
        result["output_path"] = saved_path
    if stdout_text:
        result["stdout"] = stdout_text
    if stderr_text:
        result["stderr"] = stderr_text
    if inc_spec:
        result["spec_json"] = json.dumps(spec_doc, separators=(",", ":"))
    if inc_inspect:
        result["inspect"] = _inspect_from_docs(
            spec_doc,
            layout_doc,
            check_overlaps=True,
            render_dpi=render_dpi,
        )
    if inc_qa or journal_str is not None or strict_flag:
        from plotato._plotato import mcp_inspect_spec_json

        qa_raw = mcp_inspect_spec_json(
            json.dumps(spec_doc, separators=(",", ":")),
            cvd=cvd_flag,
            journal=journal_str,
            strict=strict_flag,
            compact=True,
        )
        result["qa"] = json.loads(qa_raw)
    return result, _CachedFigure(
        spec_doc=spec_doc, layout_doc=layout_doc, render_dpi=render_dpi
    )


def plotato_exec(
    code: str | None = None,
    *,
    spec: str | dict[str, object] | None = None,
    patch: str | list[dict[str, object]] | dict[str, object] | None = None,
    grammar: str | dict[str, object] | None = None,
    display_list: str | dict[str, object] | None = None,
    axes_id: int = 0,
    display_list_label: str | None = None,
    compose: object = None,
    output_format: Literal[
        "png", "svg", "pdf", "html", "typst", "tiff", "json"
    ] = "png",
    fmt: str | None = None,
    dpi: float = 150.0,
    backend: str | None = None,
    output_path: str | os.PathLike[str] | None = None,
    return_base64: bool = True,
    include_inspect: bool = True,
    include_spec: bool = False,
    include_qa: bool = False,
    journal: str | None = None,
    strict: bool = False,
    cvd: bool = True,
    timeout_s: float = 15.0,
    allow_unsafe: bool = False,
    data: dict[str, object] | None = None,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> dict[str, object]:
    """Execute a Plotato script or declarative Rust figure workflow and render output.

    Parameters
    ----------
    code : str, optional
        Python plotting snippet. Pre-bound globals include ``plt`` (``plotato``),
        ``np`` (``numpy``), ``math``, and ``data`` (when passed). Mutually
        exclusive with declarative Rust inputs.
    spec : str or dict, optional
        Declarative ``FigureSpec`` JSON string or dict rendered directly via
        Rust without invoking Python ``exec``.
    patch : list of dict, dict, or str, optional
        RFC 6902 JSON Patch ops applied to ``spec`` (or to a cached ``figure_id``
        when called through :class:`CodeModeServer`) via Rust ``plotato-mcp``.
    grammar : str or dict, optional
        Declarative ``GrammarSpec`` JSON compiled via Rust ``plotato-grammar``.
    display_list : str or dict, optional
        Backend-agnostic ``DisplayList`` JSON appended onto ``axes_id``.
    axes_id : int, default 0
        Target axes index when attaching ``display_list``.
    display_list_label : str, optional
        Optional legend label for an attached ``display_list``.
    compose : list or dict, optional
        Patchwork composition layout delegated directly to Rust ``plotato-mcp``.
    output_format : {"png", "svg", "pdf", "html", "typst", "tiff", "json"}, default "png"
        Output artifact format.
    fmt : str, optional
        Compact alias for ``output_format``.
    dpi : float, default 150.0
        Raster resolution for PNG/TIFF output (must be in ``(0, 1200]``).
    backend : str, optional
        Backend override (e.g. ``"cpu"``, ``"wgpu"``, ``"typst"``). Defaults to
        ``"cpu"`` for headless PNG unless the figure uses ``text_mode="typst"``.
    output_path : str or PathLike, optional
        If provided, writes the rendered artifact to this path from the host
        process (subject to ``allowed_output_dir`` and ``allow_file_write``).
    return_base64 : bool, default True
        When False, omits ``data_base64`` for binary outputs (useful when
        writing to ``output_path``).
    include_inspect : bool, default True
        Include layout diagnostics from :func:`plotato_inspect`.
    include_spec : bool, default False
        Include the compact serialized ``spec_json`` string in the result.
    include_qa : bool, default False
        Include a concise Rust publication/CVD QA summary under ``"qa"``.
    journal : str, optional
        Optional target journal preset when QA checking is enabled.
    strict : bool, default False
        When True, QA warnings also fail ``qa["ok"]``.
    cvd : bool, default True
        Include CVD checks when QA checking is enabled.
    timeout_s : float, default 15.0
        Hard subprocess wall-clock timeout in seconds (``0 < timeout_s <= 300``).
    allow_unsafe : bool, default False
        Disable AST and builtin restrictions in the subprocess worker. Keep
        False unless executing trusted code.
    data : dict, optional
        JSON-serializable dictionary injected as ``data`` in Python snippets or
        passed as columnar table data for ``grammar``.
    allowed_output_dir : str or PathLike, optional
        If set, restricts ``output_path`` writes to files inside this directory.
    allow_file_write : bool, default True
        When False, rejects any ``output_path`` argument.

    Returns
    -------
    dict of str to Any
        Execution result containing ``output_format``, encoded payload (``data_base64``
        or text), output dimensions, optional ``output_path``, and optional ``inspect``,
        ``qa``, and ``spec_json`` diagnostics.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.codemode import plotato_exec
    >>> x = np.linspace(0.0, 5.0, 30)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.cos(x))
    >>> res = plotato_exec(spec=fig.to_json(), output_format="svg")
    >>> assert "<svg" in res["text"]
    """
    result, _ = _execute_plot(
        code=code,
        spec=spec,
        patch=patch,
        grammar=grammar,
        display_list=display_list,
        axes_id=axes_id,
        display_list_label=display_list_label,
        compose=compose,
        output_format=output_format,
        fmt=fmt,
        dpi=dpi,
        backend=backend,
        output_path=output_path,
        return_base64=return_base64,
        include_inspect=include_inspect,
        include_spec=include_spec,
        include_qa=include_qa,
        journal=journal,
        strict=strict,
        cvd=cvd,
        timeout_s=timeout_s,
        allow_unsafe=allow_unsafe,
        data=data,
        allowed_output_dir=allowed_output_dir,
        allow_file_write=allow_file_write,
    )
    return result
