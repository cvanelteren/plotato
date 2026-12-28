"""Sphinx extension constants, option parsers, and snippet execution helpers."""

from __future__ import annotations

import builtins as _builtins
import copy
import hashlib
import importlib
import itertools
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost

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

    def _tracked_mod_close(fig: Figure | _FigureMixinHost | None = None) -> None:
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
