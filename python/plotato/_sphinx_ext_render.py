"""Sphinx HTML embed formatting, caching, and block rendering helpers."""

from __future__ import annotations

import logging

import hashlib
import html as _html
import json
import os
import re
import sys
import traceback
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

from ._sphinx_ext_options import (
    _ALIGN_VALUES,
    _CACHE_DIR_NAME,
    _CACHE_SCHEMA_VERSION,
    _EMBED_UID_COUNTER,
    _RE_EMBED_UID,
    _RE_HTML_ID,
    _STATIC_FORMATS,
    DEFAULT_PRE_CODE,
    PlotatoDirectiveError,
    PlotatoFigureArtifact,
    PlotatoRenderResult,
    _parse_context_option,
    _sanitize_docname,
    _unwrap_figure,
    _validate_dpi,
    execute_plotato_snippet,
    parse_formats,
    resolve_script_path,
)

_LOGGER = logging.getLogger("plotato")


def _sanitize_css_dimension(value: str | None) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s):
        return f"{s}px"
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:%|px|em|rem|in|cm|mm|pt|vw|vh)", s):
        return s
    return None


def _uniquify_embed_html(raw_html: str) -> str:
    """Rewrite container, JSON script, SVG, and init IDs to a fresh per-insertion UID."""
    new_uid = f"sp-fig-{next(_EMBED_UID_COUNTER)}-{uuid.uuid4().hex[:8]}"
    out = raw_html
    match = _RE_EMBED_UID.search(out)
    if match is not None:
        old_uid = match.group(1)
        if old_uid and old_uid != new_uid:
            out = out.replace(old_uid, new_uid)

    # Also rewrite any stray IDs that did not derive from `old_uid` (e.g. external SVG slots).
    extra_ids = [
        found_id
        for found_id in dict.fromkeys(_RE_HTML_ID.findall(out))
        if new_uid not in found_id
    ]
    for old_id in extra_ids:
        new_id = f"{new_uid}-{old_id}"
        out = out.replace(f'id="{old_id}"', f'id="{new_id}"')
        out = out.replace(f"url(#{old_id})", f"url(#{new_id})")
        out = out.replace(f'href="#{old_id}"', f'href="#{new_id}"')
        out = out.replace(f"#{old_id}", f"#{new_id}")
    return out


def format_sphinx_html_embed(
    figures: Sequence[Any],
    *,
    include_runtime: bool = False,
    alt: str | None = None,
    width: str | None = None,
    align: str | None = None,
    classes: Sequence[str] = (),
    caption: str | None = None,
    facecolor: str | None = None,
) -> str:
    """Format one or more Plotato figures (or raw embed HTML strings) for Sphinx HTML.

    Each figure is rendered via ``fig.to_embed_html(include_js=False)`` so the
    shared JS runtime is never duplicated across figures. Pass
    ``include_runtime=True`` on the first interactive block when emitting inline
    HTML without Sphinx's ``app.add_js_file`` asset loader.

    Parameters
    ----------
    figures : sequence of Figure, FacetGrid, or str
        Plotato figures, facet grids, or pre-rendered interactive embed HTML strings
        to wrap into a Sphinx HTML container.
    include_runtime : bool, default False
        Prepend an inline ``<script>`` tag containing Plotato's interactive embed JS
        runtime before the figure container.
    alt : str, optional
        Accessible alternative text emitted as ``aria-label`` on the container element.
    width : str, optional
        Sanitized CSS width value (for example ``"600px"`` or ``"80%"``) applied to the
        figure wrapper.
    align : {'left', 'center', 'right'}, optional
        Horizontal alignment class and CSS margin rule applied to the container.
    classes : sequence of str, default ()
        Additional CSS class names appended to the wrapper element.
    caption : str, optional
        Caption text rendered inside a ``<figcaption>`` element when provided.
    facecolor : str, optional
        Background color override forwarded to ``fig.to_embed_html(...)``.

    Returns
    -------
    str
        Complete HTML fragment ready for insertion into a Sphinx HTML page.
    """
    from .figure import embed_html_runtime_js

    parts: list[str] = []
    if include_runtime and figures:
        parts.append(
            '<script data-plotato-embed-runtime="1">\n'
            f"{embed_html_runtime_js()}\n"
            "</script>"
        )

    class_tokens = ["plotato-sphinx-embed"]
    if align and align in _ALIGN_VALUES:
        class_tokens.append(f"align-{align}")
    for cls in classes:
        clean_cls = re.sub(r"[^A-Za-z0-9_-]+", "", str(cls))
        if clean_cls and clean_cls not in class_tokens:
            class_tokens.append(clean_cls)

    style_parts: list[str] = []
    css_w = _sanitize_css_dimension(width)
    if css_w is not None:
        style_parts.append(f"width: {css_w}; max-width: 100%;")
    if align == "center":
        style_parts.append("margin-left: auto; margin-right: auto;")
    elif align == "right":
        style_parts.append("margin-left: auto;")

    class_attr = f' class="{_html.escape(" ".join(class_tokens), quote=True)}"'
    style_attr = (
        f' style="{_html.escape(" ".join(style_parts), quote=True)}"'
        if style_parts
        else ""
    )
    aria_attr = (
        f' role="img" aria-label="{_html.escape(str(alt), quote=True)}"' if alt else ""
    )

    body_fragments: list[str] = []
    for item in figures:
        if isinstance(item, str):
            raw_html = _uniquify_embed_html(item)
        else:
            fig = _unwrap_figure(item)
            if fig is None:
                raise TypeError(
                    f"format_sphinx_html_embed expects Figure, FacetGrid, or str; got {type(item).__name__}"
                )
            raw_html = _uniquify_embed_html(
                fig.to_embed_html(include_js=False, facecolor=facecolor)
            )
        body_fragments.append(raw_html)

    inner = "\n".join(body_fragments)
    if caption:
        parts.append(
            f"<figure{class_attr}{style_attr}{aria_attr}>\n"
            f"{inner}\n"
            f"<figcaption>{_html.escape(str(caption))}</figcaption>\n"
            "</figure>"
        )
    else:
        parts.append(f"<div{class_attr}{style_attr}{aria_attr}>\n{inner}\n</div>")

    return "\n".join(parts)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=repr, separators=(",", ":"))


def _compute_cache_key(
    *,
    pre_code: str,
    code: str,
    context_history: Sequence[str],
    close_previous_figs: bool,
    formats: tuple[str, ...],
    dpi: float,
    rcparams: Mapping[str, Any] | None,
    interactive: bool,
    nofigs: bool,
) -> str:
    from . import __version__ as plotato_version

    payload = {
        "schema": _CACHE_SCHEMA_VERSION,
        "plotato_version": plotato_version,
        "pre_code": pre_code,
        "code": code,
        "context_history": list(context_history),
        "close_previous_figs": bool(close_previous_figs),
        "formats": list(formats),
        "dpi": float(dpi),
        "rcparams": dict(rcparams) if rcparams else {},
        "interactive": bool(interactive),
        "nofigs": bool(nofigs),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:16]


def _render_single_format(
    fig: Figure | _FigureMixinHost, fmt: str, dpi: float, dest: Path
) -> None:
    if fmt == "svg":
        dest.write_text(fig.to_svg(), encoding="utf-8")
    elif fmt == "png":
        dest.write_bytes(fig.to_png(dpi=dpi))
    elif fmt == "pdf":
        dest.write_bytes(fig.to_pdf())
    else:
        raise ValueError(f"Unsupported static image format {fmt!r}")


def _format_error_message(
    exc: BaseException,
    *,
    source_file: str | None,
    source_line: int | None,
    script_path: Path | None,
) -> tuple[str, str]:
    loc_parts: list[str] = []
    if source_file:
        if source_line is not None:
            loc_parts.append(f"{source_file}:{source_line}")
        else:
            loc_parts.append(str(source_file))
    if script_path is not None:
        loc_parts.append(f"script={script_path}")
    location = ", ".join(loc_parts) if loc_parts else "<plotato>"
    tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    msg = f"Plotato directive error at {location}: {type(exc).__name__}: {exc}"
    return msg, tb_text


def render_plotato_block(
    code: str | None = None,
    *,
    script_path: str | os.PathLike[str] | None = None,
    source_dir: str | os.PathLike[str] | None = None,
    base_dir: str | os.PathLike[str] | None = None,
    output_dir: str | os.PathLike[str],
    docname: str = "index",
    formats: str | Sequence[Any] = ("svg", "pdf"),
    dpi: float = 150.0,
    pre_code: str = DEFAULT_PRE_CODE,
    rcparams: Mapping[str, Any] | None = None,
    interactive: bool = False,
    include_source: bool = False,
    nofigs: bool = False,
    context: str | bool | None = None,
    context_store: dict[str, dict[str, Any]] | None = None,
    alt: str | None = None,
    width: str | None = None,
    align: str | None = None,
    classes: Sequence[str] = (),
    caption: str | None = None,
    source_file: str | None = None,
    source_line: int | None = None,
    fail_on_error: bool = True,
    runtime_emitted: bool = False,
    inline_runtime_js: bool = True,
) -> PlotatoRenderResult:
    """Execute, cache, and render a ``.. plotato::`` block into deterministic artifacts.

    Pure-Python core used by :class:`PlotatoDirective` and directly testable
    without Sphinx.

    Parameters
    ----------
    code : str, optional
        Inline Python plotting source code to execute (mutually exclusive with ``script_path``).
    script_path : str or os.PathLike, optional
        Path to an external Python plotting script resolved within ``source_dir``.
    source_dir : str or os.PathLike, optional
        Documentation root directory bounding external script resolution.
    base_dir : str or os.PathLike, optional
        Current document directory used to resolve relative ``script_path`` entries.
    output_dir : str or os.PathLike
        Directory where deterministic rendered figure artifacts and cache manifests are written.
    docname : str, default 'index'
        Sphinx document identifier used to namespace output filenames and persistent context state.
    formats : str or sequence of str, default ('svg', 'pdf')
        Output artifact formats (``"svg"``, ``"png"``, ``"pdf"``, ``"html"``).
    dpi : float, default 150.0
        Raster resolution in dots per inch used when rendering PNG artifacts.
    pre_code : str, default DEFAULT_PRE_CODE
        Prelude Python snippet executed before the block body in each fresh namespace.
    rcparams : Mapping of str to Any, optional
        Temporary Plotato ``rc`` configuration overrides applied during block execution.
    interactive : bool, default False
        Emit interactive HTML figure embeds in addition to any static image formats.
    include_source : bool, default False
        Record executed source code in the returned result for literal-block inclusion.
    nofigs : bool, default False
        Execute the code block for side effects or shared context without emitting figures.
    context : str, bool, or None, optional
        Persistent namespace mode across blocks in the same document: ``None``/``False``
        for isolated execution, ``True``/``"keep"`` to retain namespace, ``"reset"`` to
        clear state first, or ``"close-figs"`` to drop previously created figures.
    context_store : dict of str to dict, optional
        Mutable per-document context store passed across consecutive ``render_plotato_block`` calls.
    alt : str, optional
        Accessible alternative text propagated to interactive HTML embeds and image metadata.
    width : str, optional
        CSS width string applied to rendered image or interactive embed elements.
    align : {'left', 'center', 'right'}, optional
        Horizontal alignment applied to rendered output containers.
    classes : sequence of str, default ()
        Additional CSS class names attached to the output container.
    caption : str, optional
        Caption text attached to the rendered figure block.
    source_file : str, optional
        Source document file path included in formatted diagnostic messages on failure.
    source_line : int, optional
        1-based source line number included in formatted diagnostic messages on failure.
    fail_on_error : bool, default True
        Raise :class:`PlotatoDirectiveError` on script execution failure when ``True``;
        otherwise capture the error details in the returned result.
    runtime_emitted : bool, default False
        Indicate whether the interactive embed JS runtime has already been emitted on
        the current HTML page.
    inline_runtime_js : bool, default True
        Inline the interactive JS runtime into the first interactive block when ``True``
        (set ``False`` when Sphinx serves the runtime as a separate static JS file).

    Returns
    -------
    PlotatoRenderResult
        Structured render summary containing cache key, cache-hit flag, written artifact
        paths, interactive HTML snippet, and optional error diagnostics.
    """
    resolved_script: Path | None = None
    source_code = ""
    try:
        eff_dpi = _validate_dpi(dpi)
        parsed_formats = parse_formats(formats)
        is_interactive = bool(interactive) or ("html" in parsed_formats)
        static_formats = tuple(f for f in parsed_formats if f in _STATIC_FORMATS)
        if is_interactive and "html" not in parsed_formats:
            eff_formats = ("html", *static_formats)
        else:
            eff_formats = parsed_formats

        if script_path is not None and str(script_path).strip():
            if code is not None and code.strip():
                raise ValueError(
                    "Specify either an external script path or inline code for "
                    ".. plotato::, not both."
                )
            eff_src_dir = (
                Path(source_dir)
                if source_dir is not None
                else (Path(base_dir) if base_dir is not None else Path.cwd())
            )
            resolved_script = resolve_script_path(
                script_path,
                source_dir=eff_src_dir,
                base_dir=base_dir,
            )
            source_code = resolved_script.read_text(encoding="utf-8")
        else:
            source_code = "" if code is None else str(code)

        # Normalize context mode
        ctx_mode: str | None
        if context is None or context is False:
            ctx_mode = None
        elif context is True:
            ctx_mode = "keep"
        else:
            ctx_mode = _parse_context_option(str(context))

        # Per-document context state (isolated by docname)
        ctx_entry: dict[str, Any] | None = None
        context_history: list[str] = []
        close_prev = ctx_mode == "close-figs"

        if ctx_mode is not None:
            if context_store is None:
                context_store = {}
            if ctx_mode == "reset" or docname not in context_store:
                context_store[docname] = {
                    "namespace": {},
                    "history": [],
                    "pending": [],
                }
            ctx_entry = context_store[docname]
            context_history = list(ctx_entry["history"])

        cache_key = _compute_cache_key(
            pre_code=pre_code,
            code=source_code,
            context_history=context_history,
            close_previous_figs=close_prev,
            formats=eff_formats,
            dpi=eff_dpi,
            rcparams=rcparams,
            interactive=is_interactive,
            nofigs=bool(nofigs),
        )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cache_dir = out_dir / _CACHE_DIR_NAME
        cache_dir.mkdir(parents=True, exist_ok=True)

        safe_doc = _sanitize_docname(docname)
        base_stem = f"plotato_{safe_doc}_{cache_key}"
        manifest_path = cache_dir / f"{base_stem}.json"

        # Attempt incremental cache hit
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("version") == _CACHE_SCHEMA_VERSION:
                    cached_artifacts: list[PlotatoFigureArtifact] = []
                    all_ok = True
                    for item in manifest.get("artifacts", []):
                        idx = int(item["index"])
                        stem = str(item["stem"])
                        files_map: dict[str, Path] = {}
                        for fmt_name, fname in item.get("files", {}).items():
                            fpath = out_dir / str(fname)
                            if not fpath.is_file():
                                all_ok = False
                                break
                            files_map[str(fmt_name)] = fpath
                        if not all_ok:
                            break
                        raw_html = item.get("raw_html")
                        if is_interactive and not isinstance(raw_html, str):
                            all_ok = False
                            break
                        cached_artifacts.append(
                            PlotatoFigureArtifact(
                                index=idx,
                                stem=stem,
                                files=files_map,
                                raw_html=raw_html,
                            )
                        )
                    if all_ok:
                        if ctx_entry is not None:
                            history_tag = "close-figs:" if close_prev else "keep:"
                            ctx_entry["history"].append(f"{history_tag}{source_code}")
                            ctx_entry["pending"].append(
                                (
                                    source_code,
                                    str(resolved_script or source_file or "<plotato>"),
                                    close_prev,
                                )
                            )

                        html_embed: str | None = None
                        emitted_now = bool(runtime_emitted)
                        if is_interactive and cached_artifacts and not nofigs:
                            raw_fragments = [
                                a.raw_html
                                for a in cached_artifacts
                                if a.raw_html is not None
                            ]
                            need_rt = bool(inline_runtime_js and not runtime_emitted)
                            html_embed = format_sphinx_html_embed(
                                raw_fragments,
                                include_runtime=need_rt,
                                alt=alt,
                                width=width,
                                align=align,
                                classes=classes,
                                caption=caption,
                            )
                            if need_rt:
                                emitted_now = True

                        return PlotatoRenderResult(
                            ok=True,
                            source_code=source_code,
                            cache_key=cache_key,
                            artifacts=[] if nofigs else cached_artifacts,
                            formats=eff_formats,
                            interactive=is_interactive,
                            include_source=bool(include_source),
                            nofigs=bool(nofigs),
                            cached=True,
                            html_embed=html_embed,
                            runtime_emitted=emitted_now,
                            script_path=resolved_script,
                        )
            except (OSError, ValueError, KeyError, TypeError) as _exc:
                _LOGGER.debug(
                    "_sphinx_ext_render.render_plotato_block: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )  # Corrupt cache entry -> regenerate cleanly

        _sphinx_mod = sys.modules.get("plotato.sphinx_ext")
        _exec_snippet = getattr(
            _sphinx_mod, "execute_plotato_snippet", execute_plotato_snippet
        )

        # Cache miss: replay any lazily skipped `:context:` code first
        exec_ns: dict[str, Any] | None = None
        if ctx_entry is not None:
            exec_ns = ctx_entry["namespace"]
            if ctx_entry["pending"]:
                for pending_code, pending_file, pending_close in ctx_entry["pending"]:
                    _exec_snippet(
                        pending_code,
                        pre_code=pre_code,
                        namespace=exec_ns,
                        rcparams=rcparams,
                        filename=pending_file,
                        close_previous_figs=pending_close,
                    )
                ctx_entry["pending"].clear()

        exec_filename = (
            str(resolved_script)
            if resolved_script is not None
            else (
                f"{source_file}:{source_line}"
                if source_file and source_line is not None
                else (source_file or "<plotato>")
            )
        )

        figures, updated_ns = _exec_snippet(
            source_code,
            pre_code=pre_code,
            namespace=exec_ns,
            rcparams=rcparams,
            filename=exec_filename,
            close_previous_figs=close_prev,
        )

        if ctx_entry is not None:
            ctx_entry["namespace"] = updated_ns
            history_tag = "close-figs:" if close_prev else "keep:"
            ctx_entry["history"].append(f"{history_tag}{source_code}")

        artifacts: list[PlotatoFigureArtifact] = []
        manifest_items: list[dict[str, Any]] = []

        if not nofigs:
            for idx, fig in enumerate(figures):
                stem = base_stem if idx == 0 else f"{base_stem}_{idx}"
                files_map: dict[str, Path] = {}
                files_manifest: dict[str, str] = {}
                for fmt_name in static_formats:
                    fname = f"{stem}.{fmt_name}"
                    dest = out_dir / fname
                    _render_single_format(fig, fmt_name, eff_dpi, dest)
                    files_map[fmt_name] = dest
                    files_manifest[fmt_name] = fname
                raw_html = (
                    fig.to_embed_html(include_js=False) if is_interactive else None
                )
                artifacts.append(
                    PlotatoFigureArtifact(
                        index=idx,
                        stem=stem,
                        files=files_map,
                        raw_html=raw_html,
                    )
                )
                manifest_items.append(
                    {
                        "index": idx,
                        "stem": stem,
                        "files": files_manifest,
                        "raw_html": raw_html,
                    }
                )

        manifest_data = {
            "version": _CACHE_SCHEMA_VERSION,
            "cache_key": cache_key,
            "artifacts": manifest_items,
        }
        manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")

        html_embed = None
        emitted_now = bool(runtime_emitted)
        if is_interactive and artifacts and not nofigs:
            raw_fragments = [a.raw_html for a in artifacts if a.raw_html is not None]
            need_rt = bool(inline_runtime_js and not runtime_emitted)
            html_embed = format_sphinx_html_embed(
                raw_fragments,
                include_runtime=need_rt,
                alt=alt,
                width=width,
                align=align,
                classes=classes,
                caption=caption,
            )
            if need_rt:
                emitted_now = True

        return PlotatoRenderResult(
            ok=True,
            source_code=source_code,
            cache_key=cache_key,
            artifacts=artifacts,
            formats=eff_formats,
            interactive=is_interactive,
            include_source=bool(include_source),
            nofigs=bool(nofigs),
            cached=False,
            html_embed=html_embed,
            runtime_emitted=emitted_now,
            script_path=resolved_script,
        )
    except Exception as exc:  # plotato-broad-except: Sphinx directive boundary
        msg, tb_text = _format_error_message(
            exc,
            source_file=source_file,
            source_line=source_line,
            script_path=resolved_script,
        )
        if fail_on_error:
            if isinstance(exc, PlotatoDirectiveError):
                raise PlotatoDirectiveError(msg) from exc
            raise PlotatoDirectiveError(msg) from exc
        return PlotatoRenderResult(
            ok=False,
            source_code=source_code,
            cache_key="",
            interactive=bool(interactive),
            include_source=bool(include_source),
            nofigs=bool(nofigs),
            script_path=resolved_script,
            error_message=msg,
            error_traceback=tb_text,
        )
