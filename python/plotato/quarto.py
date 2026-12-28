"""Native Quarto integration for Plotato figures and ``FacetGrid`` objects.

Supports:
- Automatic parsing and strict validation of Quarto's ``QUARTO_FIG_WIDTH``,
  ``QUARTO_FIG_HEIGHT``, ``QUARTO_FIG_DPI``, and ``QUARTO_FIG_FORMAT``
  environment variables (:func:`quarto_figure_options`).
- One-line Quarto session setup (:func:`enable_quarto`) with optional journal
  presets and interactive HTML mode.
- Multi-target rich MIME display (:func:`quarto_embed`) that emits the shared
  interactive JS runtime (:func:`plotato.embed_html_runtime_js`) once per
  rendered Quarto HTML document while falling back cleanly to vector PDF/SVG
  or raster PNG for PDF, Typst, and DOCX outputs.
"""

from __future__ import annotations

import copy
import html as _html
import json
import math
import os
import re
import struct
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

__all__ = [
    "QuartoEmbed",
    "disable_quarto",
    "enable_quarto",
    "is_quarto_enabled",
    "quarto_embed",
    "quarto_figure_options",
    "reset_quarto_runtime",
]

_VALID_QUARTO_FORMATS: dict[str, str] = {
    "auto": "auto",
    "svg": "svg",
    "png": "png",
    "retina": "retina",
    "png2x": "retina",
    "pdf": "pdf",
    "html": "html",
    "embed": "html",
    "interactive": "html",
    "wasm": "html",
}

_QUARTO_STATE: dict[str, Any] = {
    "enabled": False,
    "interactive": False,
    "include_js_once": True,
    "runtime_emitted": False,
    "format": None,
    "dpi": None,
    "width": None,
    "height": None,
    "saved_state": None,
}


def _reset_quarto_state_defaults() -> None:
    _QUARTO_STATE.clear()
    _QUARTO_STATE.update(
        {
            "enabled": False,
            "interactive": False,
            "include_js_once": True,
            "runtime_emitted": False,
            "format": None,
            "dpi": None,
            "width": None,
            "height": None,
            "saved_state": None,
        }
    )


def _parse_positive_float_env(name: str, raw: str | None) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid {name}={raw!r}; expected a positive finite number."
        ) from exc
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Invalid {name}={raw!r}; expected a positive finite number.")
    return val


def _normalize_quarto_format(
    raw: str | None, *, source_name: str = "format"
) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError(f"{source_name} must be a str, got {type(raw).__name__}")
    text = raw.strip().lower()
    if not text:
        return None
    if text not in _VALID_QUARTO_FORMATS:
        raise ValueError(
            f"Invalid {source_name}={raw!r}; expected one of "
            f"{sorted(_VALID_QUARTO_FORMATS)}."
        )
    return _VALID_QUARTO_FORMATS[text]


def _validate_positive_float_arg(name: str, val: Any) -> float:
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a positive finite number, got {val!r}")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a positive finite number, got {val!r}"
        ) from exc
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {val!r}")
    return fval


def quarto_figure_options(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Read and validate active Quarto figure environment variables.

    Inspects ``QUARTO_FIG_WIDTH``, ``QUARTO_FIG_HEIGHT``, ``QUARTO_FIG_DPI``,
    and ``QUARTO_FIG_FORMAT`` from ``os.environ`` (or the provided ``env``
    mapping). Empty strings are treated as unset. Invalid, non-positive, or
    non-finite values raise :class:`ValueError`.

    Parameters
    ----------
    env : Mapping of str to str, optional
        Environment mapping to read Quarto figure variables from (defaults to ``os.environ``).

    Returns
    -------
    dict[str, Any]
        Dictionary with keys ``"width"``, ``"height"``, ``"dpi"``, ``"format"``,
        and ``"figsize"`` (``(width, height)`` when both dimensions are set,
        otherwise ``None``).
    """
    src = os.environ if env is None else env
    width = _parse_positive_float_env("QUARTO_FIG_WIDTH", src.get("QUARTO_FIG_WIDTH"))
    height = _parse_positive_float_env(
        "QUARTO_FIG_HEIGHT", src.get("QUARTO_FIG_HEIGHT")
    )
    dpi = _parse_positive_float_env("QUARTO_FIG_DPI", src.get("QUARTO_FIG_DPI"))
    fmt = _normalize_quarto_format(
        src.get("QUARTO_FIG_FORMAT"), source_name="QUARTO_FIG_FORMAT"
    )
    figsize = (width, height) if (width is not None and height is not None) else None
    return {
        "width": width,
        "height": height,
        "dpi": dpi,
        "format": fmt,
        "figsize": figsize,
    }


def reset_quarto_runtime() -> None:
    """Reset the per-document interactive JS runtime emission flag.

    Call this between rendered documents (or in tests) so the next
    :func:`quarto_embed` or interactive Quarto figure emits the shared
    ``plotato.embed_html_runtime_js()`` script tag once again.
    """
    _QUARTO_STATE["runtime_emitted"] = False


def is_quarto_enabled() -> bool:
    """Return whether :func:`enable_quarto` is currently active.

    Returns
    -------
    bool
        ``True`` when Quarto integration is enabled in the active session.
    """
    return bool(_QUARTO_STATE["enabled"])


def _should_use_quarto_html_once() -> bool:
    return bool(
        _QUARTO_STATE["enabled"]
        and _QUARTO_STATE["interactive"]
        and _QUARTO_STATE["include_js_once"]
    )


def _quarto_figure_size() -> tuple[float | None, float | None]:
    """Return active Quarto default `(width_in, height_in)` when enabled."""
    if not _QUARTO_STATE["enabled"]:
        return (None, None)
    return (_QUARTO_STATE["width"], _QUARTO_STATE["height"])


def _quarto_allows_mime(
    mime: str,
    *,
    is_3d_or_html_backend: bool = False,
) -> bool:
    """Return True if a per-MIME `_repr_*_()` method should emit under active Quarto settings."""
    if not _QUARTO_STATE["enabled"]:
        return True
    fmt = _QUARTO_STATE["format"]
    if fmt in ("png", "retina"):
        return mime == "image/png"
    if fmt == "svg":
        return mime == "image/svg+xml"
    if fmt == "pdf":
        return mime == "application/pdf"
    if fmt == "html":
        return mime in ("text/html", "image/svg+xml", "image/png")
    if fmt == "auto":
        if mime in ("image/svg+xml", "image/png"):
            return True
        if mime == "text/html":
            return bool(is_3d_or_html_backend)
        return False
    return True


def _render_figure_html_with_once_runtime(
    fig: Figure | _FigureMixinHost,
    *,
    facecolor: str | None = None,
) -> str:
    from .figure import embed_html_script_tag

    fragment = fig.to_embed_html(include_js=False, facecolor=facecolor)
    if not _QUARTO_STATE["runtime_emitted"]:
        _QUARTO_STATE["runtime_emitted"] = True
        return f"{embed_html_script_tag()}\n{fragment}"
    return fragment


def enable_quarto(
    format: str | None = None,
    dpi: float | None = None,
    interactive: bool = False,
    include_js_once: bool = True,
    journal: str | None = None,
    *,
    columns: float = 1.0,
    width: float | None = None,
    height: float | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Configure Plotato's rich display and default figure sizing for Quarto.

    Automatically reads ``QUARTO_FIG_FORMAT``, ``QUARTO_FIG_DPI``,
    ``QUARTO_FIG_WIDTH``, and ``QUARTO_FIG_HEIGHT`` from the environment when
    not overridden by explicit arguments.

    Parameters
    ----------
    format : str, optional
        Display format (``"svg"``, ``"png"``, ``"retina"``, ``"pdf"``, ``"html"``,
        ``"auto"``). Defaults to ``"html"`` when ``interactive=True``, else
        ``QUARTO_FIG_FORMAT``, else ``"svg"``.
    dpi : float, optional
        Output DPI override (defaults to ``QUARTO_FIG_DPI`` or journal DPI).
    interactive : bool, default False
        When ``True``, emit interactive HTML embeds (with vector SVG and PNG
        fallbacks in ``_repr_mimebundle_`` for PDF/Typst/DOCX targets).
    include_js_once : bool, default True
        When ``True`` in interactive mode, emit the shared Plotato JS runtime
        once per rendered document instead of duplicating it in every figure.
    journal : str, optional
        Optional Plotato journal preset name (e.g. ``"nature"``, ``"ieee"``,
        ``"science"``) applied to ``rc`` typography and sizing defaults.
    columns : float, default 1.0
        Column span passed to :func:`plotato.journal_preset` when ``journal``
        is specified.
    width, height : float, optional
        Explicit figure width / height in inches overriding ``QUARTO_FIG_WIDTH``
        and ``QUARTO_FIG_HEIGHT``.
    env : Mapping[str, str], optional
        Optional environment mapping used instead of ``os.environ`` (useful for
        testing).

    Returns
    -------
    dict[str, Any]
        Summary dictionary of the resolved Quarto configuration.
    """
    from .figure import (
        get_notebook_format,
        get_show_mode,
        journal_preset,
        set_notebook_format,
        set_show_mode,
    )
    from .rc import rc

    # Validate inputs before mutating any global state.
    env_opts = quarto_figure_options(env=env)
    explicit_fmt = _normalize_quarto_format(format, source_name="format")
    explicit_dpi = _validate_positive_float_arg("dpi", dpi) if dpi is not None else None
    explicit_w = (
        _validate_positive_float_arg("width", width) if width is not None else None
    )
    explicit_h = (
        _validate_positive_float_arg("height", height) if height is not None else None
    )

    journal_info: dict[str, Any] | None = None
    if journal is not None:
        journal_info = journal_preset(journal, columns=columns)

    # Save pre-Quarto state once so `disable_quarto()` restores cleanly.
    if _QUARTO_STATE["saved_state"] is None:
        _QUARTO_STATE["saved_state"] = {
            "rc_values": copy.deepcopy(dict(rc)),
            "rc_explicit": set(rc._explicit),
            "notebook_format": get_notebook_format(),
            "show_mode": get_show_mode(),
        }

    eff_dpi = (
        explicit_dpi
        if explicit_dpi is not None
        else (
            env_opts["dpi"]
            if env_opts["dpi"] is not None
            else (float(journal_info["dpi"]) if journal_info is not None else None)
        )
    )
    eff_w = (
        explicit_w
        if explicit_w is not None
        else (
            env_opts["width"]
            if env_opts["width"] is not None
            else (float(journal_info["width_in"]) if journal_info is not None else None)
        )
    )
    eff_h = (
        explicit_h
        if explicit_h is not None
        else (
            env_opts["height"]
            if env_opts["height"] is not None
            else (
                float(journal_info["height_in"])
                if (
                    journal_info is not None
                    and explicit_w is None
                    and env_opts["width"] is None
                )
                else None
            )
        )
    )

    if explicit_fmt is not None:
        eff_fmt = explicit_fmt
    elif interactive:
        eff_fmt = "html"
    elif env_opts["format"] is not None:
        eff_fmt = env_opts["format"]
    else:
        eff_fmt = "svg"

    eff_interactive = bool(interactive) or eff_fmt == "html"

    # Apply journal typography defaults first so explicit/Quarto sizing wins.
    if journal_info is not None:
        rc["font.size"] = float(journal_info["font_size"])
        rc["axes.labelsize"] = float(journal_info["label_size"])
        rc["axes.titlesize"] = float(journal_info["title_size"])
        rc["xtick.labelsize"] = float(journal_info["tick_label_size"])
        rc["ytick.labelsize"] = float(journal_info["tick_label_size"])
        rc["legend.fontsize"] = float(journal_info["legend_fontsize"])
        rc["lines.linewidth"] = float(journal_info["linewidth"])
        rc["axes.linewidth"] = float(journal_info["axes_linewidth"])

    if eff_dpi is not None:
        rc["dpi"] = float(eff_dpi)
        rc["savefig.dpi"] = float(eff_dpi)

    if eff_w is not None and eff_h is not None:
        rc["figure.figsize"] = [float(eff_w), float(eff_h)]

    rc["inlineformat"] = eff_fmt
    nb_fmt = "png" if eff_fmt == "retina" else eff_fmt
    set_notebook_format(nb_fmt)
    set_show_mode("inline")

    _QUARTO_STATE["enabled"] = True
    _QUARTO_STATE["interactive"] = eff_interactive
    _QUARTO_STATE["include_js_once"] = bool(include_js_once)
    _QUARTO_STATE["runtime_emitted"] = False
    _QUARTO_STATE["format"] = eff_fmt
    _QUARTO_STATE["dpi"] = eff_dpi
    _QUARTO_STATE["width"] = float(eff_w) if eff_w is not None else None
    _QUARTO_STATE["height"] = float(eff_h) if eff_h is not None else None

    return {
        "enabled": True,
        "format": eff_fmt,
        "dpi": eff_dpi,
        "width": eff_w,
        "height": eff_h,
        "figsize": (eff_w, eff_h)
        if (eff_w is not None and eff_h is not None)
        else None,
        "interactive": eff_interactive,
        "include_js_once": bool(include_js_once),
        "journal": journal_info["name"] if journal_info is not None else None,
    }


def disable_quarto() -> None:
    """Disable Quarto display mode and restore the pre-``enable_quarto`` ``rc`` state."""
    from .figure import set_notebook_format, set_show_mode
    from .rc import rc

    saved = _QUARTO_STATE.get("saved_state")
    if saved is not None:
        dict.clear(rc)
        dict.update(rc, copy.deepcopy(saved["rc_values"]))
        rc._explicit = set(saved["rc_explicit"])
        object.__setattr__(rc, "_theme_override_cache", None)
        set_notebook_format(saved["notebook_format"])
        set_show_mode(saved["show_mode"])

    _reset_quarto_state_defaults()


def _unwrap_quarto_figure(obj: Any) -> Any:
    from .figure import Figure

    if isinstance(obj, Figure):
        return obj
    nested = getattr(obj, "fig", None)
    if isinstance(nested, Figure):
        return nested
    raise TypeError(
        f"quarto_embed() expects a Plotato Figure or FacetGrid, got {type(obj).__name__}"
    )


def _format_css_dim(name: str, value: float | str | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"Invalid CSS {name}: {value!r}")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval <= 0:
            raise ValueError(f"CSS {name} must be positive and finite, got {value!r}")
        if float(fval).is_integer():
            return f"{int(fval)}px"
        return f"{fval:g}px"
    s = str(value).strip()
    if not s:
        return None
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s):
        return f"{s}px"
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?(?:%|px|em|rem|in|cm|mm|pt|vw|vh)", s):
        return s
    raise ValueError(
        f"Invalid CSS {name}={value!r}; expected a positive number or CSS length "
        "(e.g. 600, '100%', '6in')."
    )


class QuartoEmbed:
    """IPython/Quarto display wrapper with single-runtime HTML and vector fallbacks.

    Parameters
    ----------
    fig : Figure or FacetGrid
        Plotato figure or facet grid to wrap for multi-target Quarto display.
    include_js : bool or None, optional
        ``None`` (default) emits the shared JS runtime once per session; ``True``
        always inlines the runtime; ``False`` omits it.
    facecolor : str, optional
        Optional container background color override for the HTML embed stage.
    width : float or str, optional
        Optional CSS width for the HTML wrapper (numbers are interpreted as pixels).
    height : float or str, optional
        Optional CSS height for the HTML wrapper (numbers are interpreted as pixels).
    dpi : float, optional
        Raster resolution in dots per inch for PNG/retina fallbacks.
    """

    def __init__(
        self,
        fig: Figure,
        *,
        include_js: bool | None = None,
        facecolor: str | None = None,
        width: float | str | None = None,
        height: float | str | None = None,
        dpi: float | None = None,
    ) -> None:
        self.fig = _unwrap_quarto_figure(fig)
        self.include_js = include_js
        self.facecolor = facecolor
        self.width = _format_css_dim("width", width)
        self.height = _format_css_dim("height", height)
        self.dpi = _validate_positive_float_arg("dpi", dpi) if dpi is not None else None

    def _effective_dpi(self) -> float:
        if self.dpi is not None:
            return self.dpi
        if _QUARTO_STATE["enabled"] and _QUARTO_STATE["dpi"] is not None:
            return float(_QUARTO_STATE["dpi"])
        env_dpi = _parse_positive_float_env(
            "QUARTO_FIG_DPI", os.environ.get("QUARTO_FIG_DPI")
        )
        if env_dpi is not None:
            return env_dpi
        return float(self.fig._effective_repr_dpi())

    def _effective_format(self) -> str | None:
        if _QUARTO_STATE["enabled"] and _QUARTO_STATE["format"] is not None:
            return str(_QUARTO_STATE["format"])
        raw_env_fmt = os.environ.get("QUARTO_FIG_FORMAT")
        if raw_env_fmt and raw_env_fmt.strip():
            return _normalize_quarto_format(
                raw_env_fmt, source_name="QUARTO_FIG_FORMAT"
            )
        return None

    def _wrap_html(self, fragment: str) -> str:
        style_parts: list[str] = []
        if self.width is not None:
            style_parts.append(f"width: {self.width}; max-width: 100%;")
        if self.height is not None:
            style_parts.append(f"height: {self.height};")
        if not style_parts:
            return fragment
        style_attr = _html.escape(" ".join(style_parts), quote=True)
        return f'<div class="plotato-quarto-embed" style="{style_attr}">\n{fragment}\n</div>'

    def _render_html_direct(self) -> str:
        if self.include_js is True:
            raw = self.fig.to_embed_html(include_js=True, facecolor=self.facecolor)
            return self._wrap_html(raw)
        if self.include_js is False:
            raw = self.fig.to_embed_html(include_js=False, facecolor=self.facecolor)
            return self._wrap_html(raw)
        # Default (`include_js=None`): emit shared JS runtime ONCE per Quarto document.
        raw = _render_figure_html_with_once_runtime(self.fig, facecolor=self.facecolor)
        return self._wrap_html(raw)

    def _repr_html_(self) -> str | None:
        if self.include_js is None and self._effective_format() in (
            "png",
            "retina",
            "svg",
            "pdf",
        ):
            return None
        return self._render_html_direct()

    def _repr_svg_(self) -> str:
        return self.fig.to_svg()

    def _repr_png_(self) -> bytes:
        return self.fig.to_png(dpi=self._effective_dpi())

    def _repr_pdf_(self) -> bytes:
        return self.fig.to_pdf()

    def _repr_mimebundle_(
        self,
        include: Sequence[str] | set[str] | str | None = None,
        exclude: Sequence[str] | set[str] | str | None = None,
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        include_set: set[str] | None = (
            {include}
            if isinstance(include, str)
            else (set(include) if include is not None else None)
        )
        exclude_set: set[str] = (
            {exclude}
            if isinstance(exclude, str)
            else (set(exclude) if exclude is not None else set())
        )

        def _allowed(mime: str) -> bool:
            if mime in exclude_set:
                return False
            return include_set is None or mime in include_set

        eff_fmt = self._effective_format()

        if eff_fmt == "retina":
            bundle: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            if _allowed("image/png"):
                eff_dpi = self._effective_dpi()
                png_bytes = self.fig.to_png(dpi=2.0 * eff_dpi)
                if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
                    img_w, img_h = struct.unpack(">II", png_bytes[16:24])
                    w_px = max(1, img_w // 2)
                    h_px = max(1, img_h // 2)
                else:
                    layout = json.loads(self.fig.layout_json())
                    w_px = max(
                        1, round(float(layout["figure_width_pt"]) / 72.0 * eff_dpi)
                    )
                    h_px = max(
                        1, round(float(layout["figure_height_pt"]) / 72.0 * eff_dpi)
                    )
                bundle["image/png"] = png_bytes
                metadata["image/png"] = {"width": w_px, "height": h_px}
            if _allowed("text/plain"):
                bundle["text/plain"] = repr(self)
            return bundle, metadata

        if eff_fmt == "pdf":
            candidates = ["application/pdf", "image/svg+xml", "image/png", "text/plain"]
            if include_set is not None and "text/html" in include_set:
                candidates.insert(0, "text/html")
        elif eff_fmt == "svg":
            candidates = ["image/svg+xml", "image/png", "text/plain"]
            if include_set is not None and "text/html" in include_set:
                candidates.insert(0, "text/html")
        elif eff_fmt == "png":
            candidates = ["image/png", "text/plain"]
            if include_set is not None and "text/html" in include_set:
                candidates.insert(0, "text/html")
        else:
            # HTML / auto / unset: interactive HTML + vector SVG + raster PNG fallbacks
            candidates = [
                "text/html",
                "image/svg+xml",
                "image/png",
                "text/plain",
            ]
            if include_set is not None and "application/pdf" in include_set:
                candidates.append("application/pdf")

        bundle = {}
        for mime in candidates:
            if not _allowed(mime):
                continue
            if mime == "text/html":
                bundle[mime] = self._render_html_direct()
            elif mime == "image/svg+xml":
                bundle[mime] = self._repr_svg_()
            elif mime == "image/png":
                bundle[mime] = self._repr_png_()
            elif mime == "application/pdf":
                bundle[mime] = self._repr_pdf_()
            elif mime == "text/plain":
                bundle[mime] = repr(self)
        return bundle

    def __repr__(self) -> str:
        return f"QuartoEmbed({self.fig!r})"


def quarto_embed(
    fig: Figure,
    *,
    include_js: bool | None = None,
    facecolor: str | None = None,
    width: float | str | None = None,
    height: float | str | None = None,
    dpi: float | None = None,
) -> QuartoEmbed:
    """Wrap a Plotato ``Figure`` or ``FacetGrid`` for multi-target Quarto display.

    Emits ``plotato.embed_html_runtime_js()`` once per Quarto HTML document
    (when ``include_js=None``) and provides vector SVG, PDF, and raster PNG
    representations for PDF, Typst, and DOCX renders.

    Parameters
    ----------
    fig : Figure or FacetGrid
        Plotato figure or facet grid to display.
    include_js : bool, optional
        ``None`` (default) emits the shared JS runtime on the first embed in the
        session and skips it on subsequent embeds. Pass ``True`` to always
        inline the runtime or ``False`` to omit it.
    facecolor : str or color, optional
        Optional container background color override (e.g. ``"transparent"``).
    width, height : int, float, or str, optional
        Optional CSS dimensions for the HTML wrapper (e.g. ``"100%"``, ``640``).
    dpi : float, optional
        DPI used for raster PNG fallbacks (defaults to ``QUARTO_FIG_DPI`` or
        the figure DPI).

    Returns
    -------
    QuartoEmbed
        IPython-displayable wrapper object.
    """
    return QuartoEmbed(
        fig,
        include_js=include_js,
        facecolor=facecolor,
        width=width,
        height=height,
        dpi=dpi,
    )
