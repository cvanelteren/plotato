"""Native Sphinx extension (``.. plotato::``) for Plotato with zero Matplotlib dependency.

Features
--------
- Inline Python snippets or external script files (``.. plotato:: scripts/demo.py``)
  with path-traversal protection and automatic Sphinx dependency tracking.
- Multi-format rendering (``svg``, ``png``, ``pdf``, ``html``/``embed``) supporting
  Sphinx HTML, LaTeX, Typst, and text builders.
- Content-hashed deterministic output filenames and incremental build caching.
- Per-directive ``plotato.rc`` isolation restored in ``finally`` even on exceptions.
- Per-document ``:context:`` namespace persistence (``:context:``, ``:context: reset``,
  ``:context: close-figs``) that never leaks across documents and stays safe for
  parallel Sphinx builds (``parallel_read_safe=True``, ``parallel_write_safe=True``).
- Interactive HTML embeds (``:interactive:``) that emit ``fig.to_embed_html(include_js=False)``
  and load ``plotato.embed_html_runtime_js()`` once per HTML page via
  ``app.add_js_file("plotato-embed-runtime.js")``.

Can be imported cleanly even when ``sphinx`` or ``docutils`` are not installed.
"""

from __future__ import annotations

import builtins as _builtins
import copy
import hashlib
import html as _html
import importlib
import itertools
import json
import math
import os
import re
import sys
import traceback
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

try:
    from docutils import nodes
    from docutils.parsers.rst import Directive, directives

    HAS_DOCUTILS = True
except ImportError:  # pragma: no cover - optional dependency
    nodes = None  # type: ignore[assignment]
    Directive = object  # type: ignore[assignment,misc]
    directives = None  # type: ignore[assignment]
    HAS_DOCUTILS = False

try:
    import sphinx
    from sphinx import addnodes
    from sphinx.errors import ExtensionError
    from sphinx.util import logging as sphinx_logging
    from sphinx.util.docutils import SphinxDirective

    HAS_SPHINX = True
except ImportError:  # pragma: no cover - optional dependency
    sphinx = None  # type: ignore[assignment]
    addnodes = None  # type: ignore[assignment]
    ExtensionError = RuntimeError  # type: ignore[assignment,misc]
    sphinx_logging = None  # type: ignore[assignment]
    SphinxDirective = Directive  # type: ignore[assignment,misc]
    HAS_SPHINX = False


__all__ = [
    "DEFAULT_PRE_CODE",
    "HAS_DOCUTILS",
    "HAS_SPHINX",
    "RUNTIME_JS_FILENAME",
    "PlotatoDirective",
    "PlotatoDirectiveError",
    "PlotatoFigureArtifact",
    "PlotatoRenderResult",
    "execute_plotato_snippet",
    "format_sphinx_html_embed",
    "parse_formats",
    "render_plotato_block",
    "resolve_script_path",
    "setup",
]

DEFAULT_PRE_CODE = "import numpy as np\nimport plotato as plt\n"
RUNTIME_JS_FILENAME = "plotato-embed-runtime.js"
_CACHE_DIR_NAME = ".plotato_cache"
_VALID_FORMATS = frozenset({"svg", "png", "pdf", "html"})
_FORMAT_ALIASES: dict[str, str] = {
    "svg": "svg",
    "png": "png",
    "pdf": "pdf",
    "html": "html",
    "embed": "html",
    "interactive": "html",
}
_STATIC_FORMATS = frozenset({"svg", "png", "pdf"})
_ALIGN_VALUES = frozenset({"left", "center", "right", "top", "middle", "bottom"})
_CACHE_SCHEMA_VERSION = 1
_EMBED_UID_COUNTER = itertools.count(1)
_RE_EMBED_UID = re.compile(r'data-plotato-uid="([^"]+)"')
_RE_HTML_ID = re.compile(r'\bid="([^"]+)"')


class PlotatoDirectiveError(ExtensionError):  # type: ignore[misc]
    """Raised when a ``.. plotato::`` directive fails and ``plotato_fail_on_error`` is True."""


@dataclass
class PlotatoFigureArtifact:
    """Rendered artifacts for a single captured Plotato figure."""

    index: int
    stem: str
    files: dict[str, Path] = field(default_factory=dict)
    raw_html: str | None = None


@dataclass
class PlotatoRenderResult:
    """Structured result returned by :func:`render_plotato_block`."""

    ok: bool
    source_code: str
    cache_key: str
    artifacts: list[PlotatoFigureArtifact] = field(default_factory=list)
    formats: tuple[str, ...] = ()
    interactive: bool = False
    include_source: bool = False
    nofigs: bool = False
    cached: bool = False
    html_embed: str | None = None
    runtime_emitted: bool = False
    script_path: Path | None = None
    error_message: str | None = None
    error_traceback: str | None = None


def _get_logger() -> Any:
    if HAS_SPHINX and sphinx_logging is not None:
        return sphinx_logging.getLogger(__name__)
    return None


def _sanitize_docname(docname: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(docname).strip("/\\"))
    return cleaned.strip("_") or "doc"


def parse_formats(raw_formats: str | Sequence[Any] | None) -> tuple[str, ...]:
    """Normalize ``plotato_formats`` or ``:format:`` into an ordered tuple of formats.

    Parameters
    ----------
    raw_formats : str, sequence of str or tuple, or None
        Comma- or whitespace-separated format string (for example ``"svg, pdf"``),
        a sequence of format names (or ``(format, dpi)`` tuples whose first element is
        a format name), or ``None`` to use the default ``("svg", "pdf")``.

    Returns
    -------
    tuple of str
        Deduplicated canonical format identifiers in the order specified (each one of
        ``"svg"``, ``"png"``, ``"pdf"``, or ``"html"``).
    """
    if raw_formats is None:
        return ("svg", "pdf")
    tokens: list[str] = []
    if isinstance(raw_formats, str):
        for part in re.split(r"[,\s]+", raw_formats.strip()):
            if part:
                tokens.append(part)
    elif isinstance(raw_formats, Sequence):
        for item in raw_formats:
            if isinstance(item, (tuple, list)) and item:
                tokens.append(str(item[0]))
            elif isinstance(item, str):
                for part in re.split(r"[,\s]+", item.strip()):
                    if part:
                        tokens.append(part)
            else:
                raise ValueError(
                    f"Unsupported plotato format entry {item!r}; expected format string."
                )
    else:
        raise TypeError(
            f"plotato formats must be a str or sequence of str, got {type(raw_formats).__name__}"
        )

    out: list[str] = []
    for tok in tokens:
        key = tok.strip().lower().lstrip(".")
        if key not in _FORMAT_ALIASES:
            raise ValueError(
                f"Unknown plotato format {tok!r}; expected one of "
                f"{sorted(_FORMAT_ALIASES)}."
            )
        canon = _FORMAT_ALIASES[key]
        if canon not in out:
            out.append(canon)
    if not out:
        raise ValueError("plotato formats cannot be empty.")
    return tuple(out)


def _validate_dpi(value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError(f"plotato dpi must be a positive finite number, got {value!r}")
    try:
        dpi = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"plotato dpi must be a positive finite number, got {value!r}"
        ) from exc
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError(f"plotato dpi must be a positive finite number, got {value!r}")
    return dpi


def _parse_bool_flag(argument: str | None) -> bool:
    """Docutils option converter accepting empty flag (True) or explicit boolean string."""
    if argument is None or not str(argument).strip():
        return True
    low = str(argument).strip().lower()
    if low in ("true", "yes", "on", "1"):
        return True
    if low in ("false", "no", "off", "0"):
        return False
    raise ValueError(f"Invalid boolean flag value {argument!r}; expected true/false.")


def _parse_context_option(argument: str | None) -> str:
    """Docutils option converter for ``:context:`` (empty, ``reset``, ``close-figs``)."""
    if argument is None or not str(argument).strip():
        return "keep"
    low = str(argument).strip().lower().replace("_", "-")
    if low in ("keep", "true", "yes", "on", "1"):
        return "keep"
    if low == "reset":
        return "reset"
    if low == "close-figs":
        return "close-figs"
    raise ValueError(
        f"Invalid :context: option {argument!r}; expected empty, 'reset', or 'close-figs'."
    )


def _parse_align_option(argument: str) -> str:
    low = str(argument).strip().lower()
    if low not in _ALIGN_VALUES:
        raise ValueError(
            f"Invalid :align: option {argument!r}; expected one of {sorted(_ALIGN_VALUES)}."
        )
    return low


def resolve_script_path(
    script_path: str | os.PathLike[str],
    *,
    source_dir: str | os.PathLike[str],
    base_dir: str | os.PathLike[str] | None = None,
) -> Path:
    """Resolve an external ``.. plotato::`` script path inside ``source_dir``.

    Rejects path traversal (``..``) and symlink escapes outside ``source_dir``.

    Parameters
    ----------
    script_path : str or os.PathLike
        Relative or documentation-root-anchored path to the external Python plotting script.
    source_dir : str or os.PathLike
        Root documentation source directory confining allowed script paths.
    base_dir : str or os.PathLike, optional
        Directory of the current reStructuredText/MyST document used to anchor relative
        paths (defaults to ``source_dir`` when ``None``).

    Returns
    -------
    Path
        Canonical resolved filesystem path to the external plotting script inside
        ``source_dir``.
    """
    raw = os.fspath(script_path).strip()
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid external plotato script path: {script_path!r}")

    root = Path(source_dir).resolve()
    if raw.startswith(("/", "\\")):
        candidate_raw = root / raw.lstrip("/\\")
    else:
        anchor = Path(base_dir).resolve() if base_dir is not None else root
        candidate_raw = anchor / raw

    resolved = candidate_raw.resolve()
    try:
        inside = resolved.is_relative_to(root)
    except AttributeError:  # pragma: no cover - Python <3.9 guard
        inside = str(resolved).startswith(str(root) + os.sep) or resolved == root

    if not inside:
        raise PlotatoDirectiveError(
            f"External plotato script path {raw!r} escapes documentation source directory {str(root)!r}."
        )
    if not resolved.exists():
        raise FileNotFoundError(
            f"External plotato script not found: {raw!r} (resolved to {str(resolved)!r})"
        )
    if not resolved.is_file():
        raise PlotatoDirectiveError(
            f"External plotato script path is not a file: {raw!r}"
        )
    return resolved


def _get_figure_module() -> Any:
    return importlib.import_module(".figure", __package__ or "plotato")


def _snapshot_plotato_state() -> dict[str, Any]:
    _fig_mod = _get_figure_module()
    from .rc import rc

    quarto_mod = sys.modules.get("plotato.quarto")
    quarto_state = (
        copy.deepcopy(quarto_mod._QUARTO_STATE) if quarto_mod is not None else None
    )

    return {
        "rc_values": copy.deepcopy(dict(rc)),
        "rc_explicit": set(rc._explicit),
        "backend": _fig_mod.get_backend(),
        "notebook_format": _fig_mod.get_notebook_format(),
        "show_mode": _fig_mod.get_show_mode(),
        "current_figure": _fig_mod._CURRENT_FIGURE,
        "quarto_state": quarto_state,
    }


def _restore_plotato_state(snapshot: dict[str, Any]) -> None:
    _fig_mod = _get_figure_module()
    from .rc import rc

    dict.clear(rc)
    dict.update(rc, copy.deepcopy(snapshot["rc_values"]))
    rc._explicit = set(snapshot["rc_explicit"])
    object.__setattr__(rc, "_theme_override_cache", None)
    _fig_mod.set_backend(snapshot["backend"])
    _fig_mod.set_notebook_format(snapshot["notebook_format"])
    _fig_mod.set_show_mode(snapshot["show_mode"])
    _fig_mod._CURRENT_FIGURE = snapshot["current_figure"]

    quarto_mod = sys.modules.get("plotato.quarto")
    if quarto_mod is not None:
        saved_q = snapshot.get("quarto_state")
        if saved_q is None:
            quarto_mod._reset_quarto_state_defaults()
        else:
            quarto_mod._QUARTO_STATE.clear()
            quarto_mod._QUARTO_STATE.update(copy.deepcopy(saved_q))


def _unwrap_figure(obj: Any) -> Any:
    from .figure import Figure

    if isinstance(obj, Figure):
        return obj
    nested = getattr(obj, "fig", None)
    if isinstance(nested, Figure):
        return nested
    return None


def _collect_namespace_figure_ids(ns: Mapping[str, Any]) -> set[int]:
    """Collect IDs of all Plotato Figure objects reachable from a context namespace."""
    from .axes import Axes
    from .figure import AxesGrid, Figure

    found: set[int] = set()
    for key, val in ns.items():
        if key == "__plotato_closed_figs__":
            continue
        if isinstance(val, Figure):
            found.add(id(val))
        elif isinstance(val, (Axes, AxesGrid)) and val.figure is not None:
            found.add(id(val.figure))
        else:
            nested = getattr(val, "fig", None)
            if isinstance(nested, Figure):
                found.add(id(nested))
    return found


def execute_plotato_snippet(
    code: str,
    *,
    pre_code: str = DEFAULT_PRE_CODE,
    namespace: dict[str, Any] | None = None,
    rcparams: Mapping[str, Any] | None = None,
    filename: str = "<plotato>",
    close_previous_figs: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    """Execute a Plotato Python snippet with full ``rc`` isolation and figure capture.

    Parameters
    ----------
    code : str
        Python source code to execute.
    pre_code : str, default ``DEFAULT_PRE_CODE``
        Setup code executed once when initializing a fresh execution namespace.
    namespace : dict, optional
        Existing execution namespace (used for ``:context:``). When ``None``, a
        fresh isolated namespace is created.
    rcparams : Mapping, optional
        Temporary ``plotato.rc`` overrides applied for this execution only.
    filename : str, default ``"<plotato>"``
        Filename shown in Python tracebacks on execution errors.
    close_previous_figs : bool, default False
        When ``True``, close and permanently clear figures from earlier
        ``:context:`` blocks so subsequent blocks do not re-emit them.

    Returns
    -------
    tuple[list[Figure], dict[str, Any]]
        Captured open ``Figure`` instances in creation order, and the updated
        execution namespace.
    """
    _fig_mod = _get_figure_module()
    from .axes import Axes
    from .figure import Figure
    from .rc import rc

    ns: dict[str, Any] = {} if namespace is None else namespace
    ns.setdefault("__builtins__", _builtins)
    ns.setdefault("__name__", "__plotato_sphinx__")
    prior_closed_ids: set[int] = ns.setdefault("__plotato_closed_figs__", set())

    if close_previous_figs:
        prior_closed_ids.update(_collect_namespace_figure_ids(ns))
        ns["__plotato_last_figure__"] = None

    created_figures: list[Figure] = []
    shown_figures: list[Figure] = []
    closed_ids: set[int] = set()

    orig_init = Figure.__init__
    orig_show = Figure.show
    orig_fig_close = Figure.close
    orig_mod_close = _fig_mod.close

    def _tracked_init(self: Figure, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        created_figures.append(self)

    def _tracked_show(
        self: Figure,
        title: str | None = None,
        window: bool | None = None,
        block: bool | None = None,
    ) -> Figure:
        del title, window, block
        if self not in shown_figures:
            shown_figures.append(self)
        return self

    def _tracked_fig_close(self: Figure) -> None:
        closed_ids.add(id(self))
        prior_closed_ids.add(id(self))
        orig_fig_close(self)

    def _tracked_mod_close(fig: Any = None) -> None:
        if fig is None or fig == "all":
            for existing in created_figures:
                closed_ids.add(id(existing))
                prior_closed_ids.add(id(existing))
            for existing in shown_figures:
                closed_ids.add(id(existing))
                prior_closed_ids.add(id(existing))
            prior_closed_ids.update(_collect_namespace_figure_ids(ns))
            if _fig_mod._CURRENT_FIGURE is not None:
                closed_ids.add(id(_fig_mod._CURRENT_FIGURE))
                prior_closed_ids.add(id(_fig_mod._CURRENT_FIGURE))
        else:
            unwrapped = _unwrap_figure(fig)
            if unwrapped is not None:
                closed_ids.add(id(unwrapped))
                prior_closed_ids.add(id(unwrapped))
        orig_mod_close(fig)

    snapshot = _snapshot_plotato_state()
    pre_hash = hashlib.sha256((pre_code or "").encode("utf-8")).hexdigest()

    # Isolate the ambient outer figure so implicit calls (e.g. `plt.legend()`)
    # inside a snippet never mutate a caller's active Figure.
    if namespace is not None and not close_previous_figs:
        ctx_cur = ns.get("__plotato_last_figure__")
        if isinstance(ctx_cur, Figure) and id(ctx_cur) not in prior_closed_ids:
            _fig_mod._CURRENT_FIGURE = ctx_cur
        else:
            _fig_mod._CURRENT_FIGURE = None
    else:
        _fig_mod._CURRENT_FIGURE = None

    Figure.__init__ = _tracked_init  # type: ignore[method-assign]
    Figure.show = _tracked_show  # type: ignore[method-assign]
    Figure.close = _tracked_fig_close  # type: ignore[method-assign]
    _fig_mod.close = _tracked_mod_close  # type: ignore[assignment]
    try:
        if rcparams:
            rc.update(rcparams)
        if pre_code and ns.get("__plotato_pre_code_hash__") != pre_hash:
            exec(compile(pre_code, "<plotato_pre_code>", "exec"), ns, ns)  # noqa: S102
            ns["__plotato_pre_code_hash__"] = pre_hash
        if code and code.strip():
            exec(compile(code, filename, "exec"), ns, ns)  # noqa: S102
    finally:
        last_in_snippet = _fig_mod._CURRENT_FIGURE
        if (
            isinstance(last_in_snippet, Figure)
            and id(last_in_snippet) not in closed_ids
            and id(last_in_snippet) not in prior_closed_ids
        ):
            ns["__plotato_last_figure__"] = last_in_snippet
        else:
            ns["__plotato_last_figure__"] = None
        Figure.__init__ = orig_init  # type: ignore[method-assign]
        Figure.show = orig_show  # type: ignore[method-assign]
        Figure.close = orig_fig_close  # type: ignore[method-assign]
        _fig_mod.close = orig_mod_close  # type: ignore[assignment]
        _restore_plotato_state(snapshot)

    captured: list[Figure] = []
    seen_ids: set[int] = set()

    for fig in created_figures:
        fid = id(fig)
        if fid not in closed_ids and fid not in seen_ids:
            captured.append(fig)
            seen_ids.add(fid)

    for fig in shown_figures:
        fid = id(fig)
        if fid not in closed_ids and fid not in seen_ids:
            captured.append(fig)
            seen_ids.add(fid)

    excluded_fallback = closed_ids | prior_closed_ids
    if not captured and not close_previous_figs:
        for var_name in ("result", "fig", "figure"):
            if var_name in ns:
                cand = _unwrap_figure(ns[var_name])
                if cand is not None and id(cand) not in excluded_fallback:
                    captured.append(cand)
                    seen_ids.add(id(cand))
                    break
        if not captured:
            for var_name in ("ax", "axes"):
                val = ns.get(var_name)
                if (
                    isinstance(val, Axes)
                    and val.figure is not None
                    and id(val.figure) not in excluded_fallback
                ):
                    captured.append(val.figure)
                    seen_ids.add(id(val.figure))
                    break

    return captured, ns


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


def _render_single_format(fig: Any, fmt: str, dpi: float, dest: Path) -> None:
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
            except (OSError, ValueError, KeyError, TypeError):
                pass  # Corrupt cache entry -> regenerate cleanly

        # Cache miss: replay any lazily skipped `:context:` code first
        exec_ns: dict[str, Any] | None = None
        if ctx_entry is not None:
            exec_ns = ctx_entry["namespace"]
            if ctx_entry["pending"]:
                for pending_code, pending_file, pending_close in ctx_entry["pending"]:
                    execute_plotato_snippet(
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

        figures, updated_ns = execute_plotato_snippet(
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
    except Exception as exc:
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


def _sphinx_image_uri(artifact: PlotatoFigureArtifact, srcdir: Path) -> str:
    """Compute a Sphinx root-relative URI for ``nodes.image`` (wildcard ``.*`` when multi-format)."""
    if not artifact.files:
        raise ValueError("Cannot build Sphinx image URI for artifact with no files.")
    first_path = next(iter(artifact.files.values())).resolve()
    parent_dir = first_path.parent
    src_root = srcdir.resolve()
    if len(artifact.files) > 1:
        target = parent_dir / f"{artifact.stem}.*"
    else:
        target = first_path
    rel = os.path.relpath(target, src_root).replace(os.sep, "/")
    return f"/{rel}"


def _resolve_sphinx_output_dir(app: Any) -> Path:
    configured = getattr(app.config, "plotato_output_dir", None)
    if configured:
        p = Path(configured)
        if not p.is_absolute():
            p = Path(app.outdir) / p
        return p
    doctreedir = getattr(app, "doctreedir", None)
    if doctreedir:
        return Path(doctreedir) / "plotato_images"
    return Path(app.outdir) / "_images"


if HAS_DOCUTILS:

    class PlotatoDirective(SphinxDirective):  # type: ignore[misc]
        """Sphinx directive ``.. plotato:: [script_path]`` rendering Plotato figures."""

        has_content = True
        required_arguments = 0
        optional_arguments = 1
        final_argument_whitespace = True
        option_spec: ClassVar[dict[str, Any]] = {
            "include-source": _parse_bool_flag,
            "format": directives.unchanged,
            "dpi": _validate_dpi,
            "caption": directives.unchanged,
            "alt": directives.unchanged,
            "width": directives.unchanged,
            "align": _parse_align_option,
            "class": directives.class_option,
            "context": _parse_context_option,
            "nofigs": directives.flag,
            "interactive": _parse_bool_flag,
        }

        def run(self) -> list[Any]:
            env = self.env
            config = env.config
            docname = env.docname
            srcdir = Path(env.srcdir)
            doc_path = Path(env.doc2path(docname))
            source_file, source_line = self.state_machine.get_source_and_line(
                self.lineno
            )

            script_arg = self.arguments[0].strip() if self.arguments else None
            inline_code = "\n".join(self.content) if self.content else None

            raw_formats = self.options.get("format", config.plotato_formats)
            eff_dpi = self.options.get("dpi", config.plotato_dpi)
            eff_include_source = self.options.get(
                "include-source", bool(config.plotato_include_source)
            )
            eff_interactive = self.options.get(
                "interactive", bool(config.plotato_interactive)
            )
            eff_nofigs = "nofigs" in self.options
            eff_context = self.options.get("context", None)
            caption = self.options.get("caption")
            alt = self.options.get("alt")
            width = self.options.get("width")
            align = self.options.get("align")
            classes = tuple(self.options.get("class", ()))
            fail_on_error = bool(config.plotato_fail_on_error)

            # Per-document transient context store (cleared automatically between docs).
            context_store = env.temp_data.setdefault("_plotato_context_store", {})
            resolved_out = getattr(env, "plotato_resolved_output_dir", None)
            if resolved_out:
                output_dir = Path(resolved_out)
            else:
                output_dir = Path(env.doctreedir) / "plotato_images"

            result = render_plotato_block(
                code=inline_code,
                script_path=script_arg,
                source_dir=srcdir,
                base_dir=doc_path.parent,
                output_dir=output_dir,
                docname=docname,
                formats=raw_formats,
                dpi=eff_dpi,
                pre_code=config.plotato_pre_code,
                rcparams=config.plotato_rcparams,
                interactive=eff_interactive,
                include_source=eff_include_source,
                nofigs=eff_nofigs,
                context=eff_context,
                context_store=context_store,
                alt=alt,
                width=width,
                align=align,
                classes=classes,
                caption=caption,
                source_file=source_file or str(doc_path),
                source_line=source_line,
                fail_on_error=fail_on_error,
                # Sphinx loads the shared runtime JS once via app.add_js_file.
                inline_runtime_js=False,
            )

            if result.script_path is not None:
                env.note_dependency(str(result.script_path))

            out_nodes: list[Any] = []

            if result.include_source and result.source_code:
                lit = nodes.literal_block(result.source_code, result.source_code)
                lit["language"] = "python"
                lit["classes"].append("plotato-source")
                out_nodes.append(lit)

            if not result.ok:
                logger = _get_logger()
                if logger is not None:
                    logger.warning(
                        result.error_message or "Plotato directive failed.",
                        location=(docname, source_line),
                    )
                err_text = result.error_message or "Plotato directive failed."
                warn_node = nodes.warning()
                warn_node += nodes.paragraph(text=err_text)
                if result.error_traceback:
                    tb_block = nodes.literal_block(
                        result.error_traceback, result.error_traceback
                    )
                    tb_block["language"] = "text"
                    warn_node += tb_block
                out_nodes.append(warn_node)
                return out_nodes

            if result.nofigs or not result.artifacts:
                return out_nodes

            if result.interactive:
                interactive_docs: set[str] = getattr(
                    env, "plotato_interactive_docs", set()
                )
                interactive_docs.add(docname)
                env.plotato_interactive_docs = interactive_docs

                html_str = result.html_embed or ""
                raw_html_node = nodes.raw("", html_str, format="html")
                if HAS_SPHINX and addnodes is not None:
                    html_only = addnodes.only(expr="html")
                    html_only += raw_html_node
                    out_nodes.append(html_only)
                else:
                    out_nodes.append(raw_html_node)

                # Static fallback for LaTeX / Typst / text builders
                static_nodes = self._build_image_nodes(
                    result.artifacts,
                    srcdir=srcdir,
                    alt=alt,
                    width=width,
                    align=align,
                    classes=classes,
                    caption=caption,
                )
                if static_nodes:
                    if HAS_SPHINX and addnodes is not None:
                        non_html_only = addnodes.only(expr="not html")
                        non_html_only.extend(static_nodes)
                        out_nodes.append(non_html_only)
                    else:
                        out_nodes.extend(static_nodes)
                elif caption or alt:
                    fallback_parts = [
                        part
                        for part in (
                            str(caption).strip() if caption else "",
                            f"[image: {str(alt).strip()}]" if alt else "",
                        )
                        if part
                    ]
                    fallback_para = nodes.paragraph(text=" ".join(fallback_parts))
                    if HAS_SPHINX and addnodes is not None:
                        non_html_only = addnodes.only(expr="not html")
                        non_html_only += fallback_para
                        out_nodes.append(non_html_only)
                    else:
                        out_nodes.append(fallback_para)
                return out_nodes

            out_nodes.extend(
                self._build_image_nodes(
                    result.artifacts,
                    srcdir=srcdir,
                    alt=alt,
                    width=width,
                    align=align,
                    classes=classes,
                    caption=caption,
                )
            )
            return out_nodes

        def _build_image_nodes(
            self,
            artifacts: Sequence[PlotatoFigureArtifact],
            *,
            srcdir: Path,
            alt: str | None,
            width: str | None,
            align: str | None,
            classes: Sequence[str],
            caption: str | None,
        ) -> list[Any]:
            built: list[Any] = []
            for artifact in artifacts:
                if not artifact.files:
                    continue
                uri = _sphinx_image_uri(artifact, srcdir)
                img_kwargs: dict[str, Any] = {"uri": uri}
                if alt is not None:
                    img_kwargs["alt"] = alt
                if width is not None:
                    img_kwargs["width"] = width
                if align is not None and not caption:
                    img_kwargs["align"] = align
                img_node = nodes.image(**img_kwargs)
                if classes and not caption:
                    img_node["classes"].extend(classes)
                if caption:
                    fig_node = nodes.figure("", img_node)
                    if align is not None:
                        fig_node["align"] = align
                    if classes:
                        fig_node["classes"].extend(classes)
                    fig_node["classes"].append("plotato-figure")
                    cap_node = nodes.caption("", str(caption))
                    fig_node += cap_node
                    built.append(fig_node)
                else:
                    built.append(img_node)
            return built

else:  # pragma: no cover - optional dependency

    class PlotatoDirective:  # type: ignore[no-redef]
        """Placeholder when ``docutils`` / ``sphinx`` are not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "PlotatoDirective requires 'sphinx' and 'docutils' to be installed."
            )


def _write_runtime_js_asset(app: Any) -> Path | None:
    """Write ``_static/plotato-embed-runtime.js`` once into the HTML build directory."""
    outdir = getattr(app, "outdir", None)
    if not outdir:
        return None
    static_dir = Path(outdir) / "_static"
    static_dir.mkdir(parents=True, exist_ok=True)
    dest = static_dir / RUNTIME_JS_FILENAME

    from .figure import embed_html_runtime_js

    js_text = embed_html_runtime_js()
    if dest.is_file():
        try:
            if dest.read_text(encoding="utf-8") == js_text:
                return dest
        except OSError:
            pass
    dest.write_text(js_text, encoding="utf-8")
    return dest


def _on_builder_inited(app: Any) -> None:
    env = getattr(app, "env", None)
    if env is not None:
        env.plotato_resolved_output_dir = str(_resolve_sphinx_output_dir(app))


def _on_env_purge_doc(app: Any, env: Any, docname: str) -> None:
    del app
    docs = getattr(env, "plotato_interactive_docs", None)
    if isinstance(docs, set):
        docs.discard(docname)


def _on_env_merge_info(app: Any, env: Any, docnames: Sequence[str], other: Any) -> None:
    del app, docnames
    other_docs = getattr(other, "plotato_interactive_docs", None)
    if isinstance(other_docs, set) and other_docs:
        current = getattr(env, "plotato_interactive_docs", set())
        current.update(other_docs)
        env.plotato_interactive_docs = current


def _on_html_page_context(
    app: Any,
    pagename: str,
    templatename: str,
    context: dict[str, Any],
    doctree: Any,
) -> None:
    del templatename, context, doctree
    env = getattr(app, "env", None)
    interactive_docs = getattr(env, "plotato_interactive_docs", None)
    if not interactive_docs:
        return
    builder_name = getattr(getattr(app, "builder", None), "name", "")
    needs_runtime = (pagename in interactive_docs) or (
        builder_name == "singlehtml" and bool(interactive_docs)
    )
    if needs_runtime:
        _write_runtime_js_asset(app)
        app.add_js_file(RUNTIME_JS_FILENAME)


def _on_build_finished(app: Any, exception: Exception | None) -> None:
    if exception is not None:
        return
    builder = getattr(app, "builder", None)
    builder_format = getattr(builder, "format", "")
    env = getattr(app, "env", None)
    interactive_docs = getattr(env, "plotato_interactive_docs", None)
    if builder_format == "html" and interactive_docs:
        _write_runtime_js_asset(app)


def setup(app: Any) -> dict[str, Any]:
    """Sphinx extension entry point registering ``.. plotato::`` and config values.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Active Sphinx application instance on which configuration values, directives
        (``plotato`` and ``plotato-plot``), and build lifecycle event hooks are registered.

    Returns
    -------
    dict of str to Any
        Sphinx extension metadata dictionary containing ``version``,
        ``parallel_read_safe``, and ``parallel_write_safe``.
    """
    from . import __version__ as plotato_version

    app.add_config_value("plotato_formats", ["svg", "pdf"], "env")
    app.add_config_value("plotato_dpi", 150, "env")
    app.add_config_value("plotato_include_source", False, "env")
    app.add_config_value("plotato_pre_code", DEFAULT_PRE_CODE, "env")
    app.add_config_value("plotato_rcparams", {}, "env")
    app.add_config_value("plotato_interactive", False, "env")
    app.add_config_value("plotato_fail_on_error", True, "env")
    app.add_config_value("plotato_output_dir", None, "env")

    app.add_directive("plotato", PlotatoDirective)
    app.add_directive("plotato-plot", PlotatoDirective)

    if hasattr(app, "connect"):
        app.connect("builder-inited", _on_builder_inited)
        app.connect("env-purge-doc", _on_env_purge_doc)
        app.connect("env-merge-info", _on_env_merge_info)
        app.connect("html-page-context", _on_html_page_context)
        app.connect("build-finished", _on_build_finished)

    return {
        "version": plotato_version,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
