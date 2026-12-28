"""Legend constants, label color helpers, and slot sequence registry."""

from __future__ import annotations

import logging

import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

import numpy as np

from .rc import rc

_LOGGER = logging.getLogger("plotato")

_VALID_KINDS = frozenset({"line", "marker", "patch", "scatter", "bar"})


_MARKER_ALIASES: dict[str, str] = {
    ".": "o",
}


_ENTRY_STYLE_KEYS = frozenset(
    {
        "alpha",
        "edgecolor",
        "ec",
        "linestyle",
        "ls",
        "linewidth",
        "lw",
        "marker",
        "markers",
        "markersize",
        "ms",
        "hatch",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
        "fill",
        "joinstyle",
    }
)


_TARGET_SPAN_KEYS = frozenset({"span", "row", "col", "rows", "cols", "ax"})


_GEO_SHORTHANDS = frozenset(
    {
        "triangle",
        "hexagon",
        "square",
        "circle",
        "diamond",
        "pentagon",
        "octagon",
        "star",
        "rectangle",
        "polygon",
        "line",
        "point",
    }
)


def _resolve_country_geometry(code: str) -> object:
    """Resolve an ISO country code (e.g. `'AU'`) via Cartopy's local Natural Earth cache."""
    norm_code = str(code).strip().upper()
    try:
        import cartopy.io.shapereader as shpreader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(f"Unknown country shorthand: {code!r}") from exc
    try:
        shp_path = shpreader.natural_earth(
            resolution="110m", category="cultural", name="admin_0_countries"
        )
        reader = shpreader.Reader(shp_path)
        for rec in reader.records():
            attrs = rec.attributes
            for field in ("ISO_A2", "ISO_A2_EH", "ADM0_A3", "ISO_A3", "NAME", "ADMIN"):
                val = str(attrs.get(field, "")).strip().upper()
                if val == norm_code:
                    return rec.geometry
    except (
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise ValueError(f"Unknown country shorthand: {code!r}") from exc
    raise ValueError(f"Unknown country shorthand: {code!r}")


def _active_country_resolver() -> Callable[[str], object]:
    mp_mod = sys.modules.get("plotato")
    leg_obj = getattr(mp_mod, "legend", None) if mp_mod is not None else None
    custom_fn = (
        getattr(leg_obj, "_resolve_country_geometry", None)
        if leg_obj is not None
        else None
    )
    if callable(custom_fn):
        return custom_fn
    return _resolve_country_geometry


def _is_geometry_spec(val: object) -> bool:
    if isinstance(val, str):
        low = val.strip().lower()
        return low in _GEO_SHORTHANDS or low.startswith("country:")
    if hasattr(val, "geom_type") or hasattr(val, "vertices"):
        return True
    return False


class _LegendTextProxy:
    """Lightweight Matplotlib Text stand-in for legend labels and titles.

    When bound to a legend (`on_color_change`), `set_color(...)` validates the color and
    persists it immediately to the Rust legend guide (or the pending queued legend slot).
    """

    def __init__(
        self,
        text: str,
        color: str | None = None,
        on_color_change: Callable[[str], None] | None = None,
    ) -> None:
        self._text = str(text)
        self._color: object = color
        self._on_color_change = on_color_change

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: object) -> None:
        self._text = str(s)

    def get_color(self) -> object:
        return self._color

    def set_color(self, color: ColorLike | ColorSequence) -> None:
        from .colors import _normalize_color_string

        norm = _normalize_color_string(color)
        self._color = norm
        if self._on_color_change is not None:
            self._on_color_change(norm)

    def __repr__(self) -> str:
        return f"_LegendTextProxy({self._text!r})"


_LABELCOLOR_SWATCH_MODES: dict[str, str] = {
    "linecolor": "linecolor",
    "markerfacecolor": "mfc",
    "mfc": "mfc",
    "markeredgecolor": "mec",
    "mec": "mec",
}


def _is_rgb_tuple(obj: object) -> bool:
    return (
        isinstance(obj, (tuple, list, np.ndarray))
        and len(obj) in (3, 4)
        and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in obj
        )
    )


def _parse_labelcolor(labelcolor: ColorLike) -> tuple[Any, ...] | None:
    """Normalize a Matplotlib `labelcolor` value.

    Returns `None` (no override), `("single", hex)`, `("seq", [hex, ...])`, or
    `(mode,)` with `mode` in `{"linecolor", "mfc", "mec"}`. Raises `ValueError` for
    invalid colors.
    """
    from .colors import _normalize_color_string

    if labelcolor is None:
        return None
    if isinstance(labelcolor, str):
        low = labelcolor.strip().lower()
        if low in ("", "none"):
            return None
        mode = _LABELCOLOR_SWATCH_MODES.get(low)
        if mode is not None:
            return (mode,)
        return ("single", _normalize_color_string(labelcolor))
    if isinstance(labelcolor, bytes):
        raise ValueError(f"Invalid labelcolor: {labelcolor!r}")
    if isinstance(labelcolor, np.ndarray):
        if labelcolor.ndim == 0:
            raise ValueError(f"Invalid labelcolor (0-D array): {labelcolor!r}")
        labelcolor = labelcolor.tolist()
    if _is_rgb_tuple(labelcolor):
        return ("single", _normalize_color_string(tuple(labelcolor)))
    if isinstance(labelcolor, Iterable):
        cols = [
            _normalize_color_string(
                tuple(c)
                if isinstance(c, Sequence)
                and not isinstance(c, str)
                and _is_rgb_tuple(c)
                else c
            )
            for c in labelcolor
        ]
        if not cols:
            return None
        return ("seq", cols)
    return ("single", _normalize_color_string(labelcolor))


def _rc_modified(key: str) -> tuple[bool, Any]:
    try:
        return rc._is_modified(key)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False, None


def _effective_labelcolor(explicit: Any) -> tuple[Any, ...] | None:
    """Resolve legend text color: explicit `labelcolor` > modified `rc['legend.labelcolor']`
    (unless `None`/`'none'`) > modified `rc['text.color']` > `None`."""
    if explicit is not None:
        return _parse_labelcolor(explicit)
    mod, val = _rc_modified("legend.labelcolor")
    if (
        mod
        and val is not None
        and not (isinstance(val, str) and val.strip().lower() in ("none", ""))
    ):
        try:
            spec = _parse_labelcolor(val)
        except ValueError:
            spec = None
        if spec is not None:
            return spec
    mod, val = _rc_modified("text.color")
    if mod and val is not None:
        try:
            return _parse_labelcolor(val)
        except ValueError:
            return None
    return None


def _labelcolor_item_colors(
    spec: tuple[Any, ...], info: Mapping[str, Any]
) -> list[str]:
    """Per-display-item text colors for a `seq` / swatch-derived `labelcolor` spec."""
    n = len(info.get("labels") or ())
    if n == 0:
        return []
    mode = spec[0]
    if mode == "seq":
        cols = list(spec[1])
        return [cols[i % len(cols)] for i in range(n)]
    base = list(info.get("entry_colors") or [None] * n)
    if mode == "mfc":
        alt = list(info.get("entry_markerfacecolors") or [None] * n)
    elif mode == "mec":
        alt = list(info.get("entry_edgecolors") or [None] * n)
    else:
        alt = [None] * n
    out: list[str] = []
    for i in range(n):
        c = alt[i] if i < len(alt) and alt[i] is not None else base[i]
        out.append(str(c) if c is not None else "#000000")
    return out


def _empty_text_colors() -> dict[str, Any]:
    return {"label": None, "title": None, "spec": None, "items": {}}


def _copy_text_colors(tc: object) -> Any:
    """Detached copy of a queued legend slot's pending text-color state."""
    if not isinstance(tc, Mapping):
        return tc
    spec = tc.get("spec")
    if isinstance(spec, tuple) and spec and spec[0] == "seq":
        spec = ("seq", list(spec[1]))
    return {
        "label": tc.get("label"),
        "title": tc.get("title"),
        "spec": spec,
        "items": dict(tc.get("items") or {}),
    }


def _entry_tokens(info: Mapping[str, Any]) -> list[Any]:
    """Stable per-entry tokens, in display order, for a `legend_text_info` payload.

    An entry's token is its provenance key (`entry_sources`): `"s:<axes>:<series>"` for an
    auto-collected series entry or `"q:<n>"` for a queued explicit entry. Both survive
    inserted entries, re-sorting, reversal, duplicate labels and removal of other series.
    Entries without a provenance key (legacy payloads) fall back to `(label, k)` where `k`
    counts earlier entries in insertion order sharing the label.
    """
    labels = [str(lbl) for lbl in (info.get("labels") or ())]
    sources = list(info.get("entry_sources") or [None] * len(labels))
    order = list(info.get("order") or range(len(labels)))
    orig: list[str | None] = [None] * len(labels)
    for disp, oi in enumerate(order):
        if 0 <= int(oi) < len(orig):
            orig[int(oi)] = labels[disp]
    seen: dict[str, int] = {}
    tok_by_orig: list[tuple[str, int]] = []
    for lbl in orig:
        key = "" if lbl is None else lbl
        k = seen.get(key, 0)
        seen[key] = k + 1
        tok_by_orig.append((key, k))
    return [
        sources[d]
        if d < len(sources) and sources[d] is not None
        else (
            tok_by_orig[int(oi)] if 0 <= int(oi) < len(tok_by_orig) else (labels[d], 0)
        )
        for d, oi in enumerate(order)
    ]


def _set_item_color(
    handle: Any, info: Mapping[str, Any], i: int, color: str, query: Mapping[str, Any]
) -> bool:
    """Color display item `i` of the legend described by `info`, by its stable entry id."""
    eids = info.get("entry_ids") or ()
    eid = eids[i] if i < len(eids) else None
    if eid is not None:
        return bool(handle.set_legend_text_color(color, entry_id=int(eid), **query))
    return bool(handle.set_legend_text_color(color, item_index=i, **query))


def _apply_slot_text_colors(
    handle: Any,
    text_colors: Mapping[str, Any] | None,
    query: Mapping[str, Any],
) -> None:
    """Apply a queued slot's pending text colors to the just-emitted legend guide."""
    if not text_colors:
        return
    if text_colors.get("label") is not None:
        handle.set_legend_text_color(text_colors["label"], **query)
    if text_colors.get("title") is not None:
        handle.set_legend_text_color(text_colors["title"], is_title=True, **query)
    spec = text_colors.get("spec")
    items = text_colors.get("items") or {}
    if spec is not None or items:
        info = handle.legend_text_info(**query)
        if info is None:
            return
        if spec is not None:
            for i, c in enumerate(_labelcolor_item_colors(spec, info)):
                handle.set_legend_text_color(c, item_index=i, **query)
        if items:
            for i, tok in enumerate(_entry_tokens(info)):
                c = items.get(tok)
                if c is not None:
                    _set_item_color(handle, info, i, c, query)


def _next_legend_seq(fig: Figure | _FigureMixinHost) -> int:
    seq = int(getattr(fig, "_legend_seq", 0) or 0) + 1
    try:
        fig._legend_seq = seq
    except (AttributeError, TypeError) as _exc:
        _LOGGER.debug(
            "_legends_registry._next_legend_seq: suppressed %s: %s",
            type(_exc).__name__,
            _exc,
        )
    return seq


def _legend_seq_map(fig: Figure | _FigureMixinHost) -> dict[int, int]:
    """`legend_id -> creation sequence` for legends created (or flushed) on `fig`."""
    m = getattr(fig, "_legend_seq_by_id", None)
    if not isinstance(m, dict):
        m = {}
        try:
            fig._legend_seq_by_id = m
        except (AttributeError, TypeError) as _exc:
            _LOGGER.debug(
                "_legends_registry._legend_seq_map: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return m


def _token_axes_id(token: object) -> int | None:
    if isinstance(token, str) and token[:2] in ("s:", "p:"):
        try:
            return int(token.split(":", 2)[1])
        except (IndexError, ValueError):
            return None
    return None


def _token_generation(fig: Figure | _FigureMixinHost, token: object) -> int:
    """Clear generation of the axes a series / patch provenance token belongs to."""
    aid = _token_axes_id(token)
    if aid is None:
        return 0
    gens = getattr(fig, "_axes_clear_gen", None)
    return int(gens.get(aid, 0)) if isinstance(gens, dict) else 0


def _forget_cleared_axes(fig: Figure | _FigureMixinHost, axes_ids: Any) -> None:
    """Called by `Axes.cla()`: bump the clear generation of `axes_ids` (invalidating saved
    pre-clear text handles) and drop pending queued per-entry colors of their series."""
    ids = {int(a) for a in axes_ids}
    if not ids or fig is None:
        return
    gens = getattr(fig, "_axes_clear_gen", None)
    if not isinstance(gens, dict):
        gens = {}
        fig._axes_clear_gen = gens
    for aid in ids:
        gens[aid] = int(gens.get(aid, 0)) + 1
    for slot in (getattr(fig, "_guide_queue", None) or {}).values():
        tc = slot.get("text_colors") if isinstance(slot, dict) else None
        items = tc.get("items") if isinstance(tc, dict) else None
        if isinstance(items, dict):
            for tok in [t for t in items if _token_axes_id(t) in ids]:
                items.pop(tok, None)
