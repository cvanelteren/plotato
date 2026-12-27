"""Semantic legend builders for Plotato following UltraPlot 2.7 conventions."""

from __future__ import annotations

import inspect
import json
import math
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .colors import (
    _NAMED_COLORS,
    Colormap,
    Cycle,
    parse_color_rgba,
    rgba_to_hex,
)
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes
    from .figure import Figure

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


from ._axes_helpers import _normalize_guide_loc as _normalize_loc
from ._spec_tree import find_axes_spec as _find_axes_spec_by_id


def _resolve_country_geometry(code: str) -> Any:
    """Resolve an ISO country code (e.g. `'AU'`) via Cartopy's local Natural Earth cache."""
    norm_code = str(code).strip().upper()
    try:
        import cartopy.io.shapereader as shpreader  # type: ignore[import-not-found]
    except Exception as exc:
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
    except Exception as exc:
        raise ValueError(f"Unknown country shorthand: {code!r}") from exc
    raise ValueError(f"Unknown country shorthand: {code!r}")


def _active_country_resolver() -> Callable[[str], Any]:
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


def _is_geometry_spec(val: Any) -> bool:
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
        self._color: Any = color
        self._on_color_change = on_color_change

    def get_text(self) -> str:
        return self._text

    def set_text(self, s: Any) -> None:
        self._text = str(s)

    def get_color(self) -> Any:
        return self._color

    def set_color(self, color: Any) -> None:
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


def _is_rgb_tuple(obj: Any) -> bool:
    return (
        isinstance(obj, (tuple, list, np.ndarray))
        and len(obj) in (3, 4)
        and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in obj
        )
    )


def _parse_labelcolor(labelcolor: Any) -> tuple[Any, ...] | None:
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
            _normalize_color_string(tuple(c) if _is_rgb_tuple(c) else c)
            for c in labelcolor
        ]
        if not cols:
            return None
        return ("seq", cols)
    return ("single", _normalize_color_string(labelcolor))


def _rc_modified(key: str) -> tuple[bool, Any]:
    try:
        return rc._is_modified(key)
    except Exception:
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


def _copy_text_colors(tc: Any) -> Any:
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


def _next_legend_seq(fig: Any) -> int:
    seq = int(getattr(fig, "_legend_seq", 0) or 0) + 1
    try:
        fig._legend_seq = seq
    except Exception:
        pass
    return seq


def _legend_seq_map(fig: Any) -> dict[int, int]:
    """`legend_id -> creation sequence` for legends created (or flushed) on `fig`."""
    m = getattr(fig, "_legend_seq_by_id", None)
    if not isinstance(m, dict):
        m = {}
        try:
            fig._legend_seq_by_id = m
        except Exception:
            pass
    return m


def _token_axes_id(token: Any) -> int | None:
    if isinstance(token, str) and token[:2] in ("s:", "p:"):
        try:
            return int(token.split(":", 2)[1])
        except (IndexError, ValueError):
            return None
    return None


def _token_generation(fig: Any, token: Any) -> int:
    """Clear generation of the axes a series / patch provenance token belongs to."""
    aid = _token_axes_id(token)
    if aid is None:
        return 0
    gens = getattr(fig, "_axes_clear_gen", None)
    return int(gens.get(aid, 0)) if isinstance(gens, dict) else 0


def _forget_cleared_axes(fig: Any, axes_ids: Any) -> None:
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


class _LegendRef:
    """Live reference to one legend: bound to its stable Rust `legend_id`, or to a pending
    `queue=True` slot (until that slot is flushed).

    A reference never retargets: once its legend is removed or replaced, every getter
    returns nothing and every setter is a no-op returning `False`.
    """

    def __init__(
        self,
        owner: Any,
        *,
        legend_id: int | None = None,
        slot: dict[str, Any] | None = None,
        target_key: tuple[Any, ...] | None = None,
        figure: Any = None,
        new_call: bool = True,
    ) -> None:
        self._owner = owner
        self.legend_id: int | None = None if legend_id is None else int(legend_id)
        self._flushed_eids: dict[Any, int] | None = None
        self._slot = slot
        self._target_key = target_key
        self._figure = figure
        if slot is not None:
            slot.setdefault("text_colors", _empty_text_colors())
            if new_call and figure is not None:
                # Creation order across emitted and queued legends (survivor discovery).
                slot["seq"] = _next_legend_seq(figure)
            # Registry of refs bound to still-queued slots (a failed export rolls their
            # binding back; discovery reuses them). Kept off the slot so slots stay plain.
            if figure is not None:
                reg = [
                    r
                    for r in getattr(figure, "_queued_legend_refs", None) or ()
                    if r.is_queued()
                ]
                reg.append(self)
                try:
                    figure._queued_legend_refs = reg
                except Exception:
                    pass
            ref = self

            def _on_flush(emitted_idx: int, _slot: dict[str, Any] = slot) -> None:
                if ref._slot is not _slot:
                    return
                try:
                    info = ref._handle.legend_text_info(guide_index=int(emitted_idx))
                except Exception:
                    info = None
                if info is not None and info.get("legend_id") is not None:
                    ref.legend_id = int(info["legend_id"])
                    # Bind every queued token to its emitted entry id once: later edits
                    # address that exact entry and never re-match a copied provenance key.
                    eids = list(info.get("entry_ids") or ())
                    ref._flushed_eids = {
                        tok: eids[i]
                        for i, tok in enumerate(_entry_tokens(info))
                        if i < len(eids) and eids[i] is not None
                    }
                    seq = _slot.get("seq")
                    if seq is not None and ref._figure is not None:
                        _legend_seq_map(ref._figure)[ref.legend_id] = seq

            slot.setdefault("on_flush", []).append(_on_flush)

    @classmethod
    def for_last_added(
        cls, owner: Any, before_id: int | None, figure: Any = None
    ) -> _LegendRef:
        """Bind to the legend just added to `owner._handle` (ids are strictly monotonic)."""
        try:
            after = owner._handle.last_legend_id()
        except Exception:
            after = None
        new_id = (
            after
            if after is not None and (before_id is None or after > before_id)
            else None
        )
        if new_id is not None and figure is not None:
            _legend_seq_map(figure)[int(new_id)] = _next_legend_seq(figure)
        return cls(owner, legend_id=new_id, figure=figure)

    @property
    def _handle(self) -> Any:
        return self._owner._handle

    def is_queued(self) -> bool:
        if self._slot is None:
            return False
        queue = getattr(self._figure, "_guide_queue", None)
        return isinstance(queue, Mapping) and any(
            v is self._slot for v in queue.values()
        )

    def is_alive(self) -> bool:
        return self.info() is not None

    def _queued_info(self) -> dict[str, Any] | None:
        fig = self._figure
        if fig is None or self._target_key is None:
            return None
        try:
            return fig._preview_legend_slot(self._target_key, self._slot)
        except Exception:
            return None

    def info(self) -> dict[str, Any] | None:
        if self.is_queued():
            return self._queued_info()
        if self.legend_id is None:
            return None
        try:
            return self._handle.legend_text_info(legend_id=self.legend_id)
        except Exception:
            return None

    def set_text_color(
        self, color: Any, item_index: int | None = None, is_title: bool = False
    ) -> bool:
        from .colors import _normalize_color_string

        col = _normalize_color_string(color)
        if self.is_queued():
            tc = self._slot.setdefault("text_colors", _empty_text_colors())  # type: ignore[union-attr]
            if is_title:
                tc["title"] = col
            elif item_index is not None:
                info = self._queued_info() or {}
                tokens = _entry_tokens(info)
                idx = int(item_index)
                if not 0 <= idx < len(tokens):
                    raise IndexError(
                        f"legend item index {idx} out of range for {len(tokens)} entries"
                    )
                tc.setdefault("items", {})[tokens[idx]] = col
            else:
                tc["label"] = col
                tc["spec"] = None
                tc["items"] = {}
            return True
        if self.legend_id is None:
            return False
        return bool(
            self._handle.set_legend_text_color(
                col,
                item_index=item_index,
                is_title=bool(is_title),
                legend_id=self.legend_id,
            )
        )

    def set_entry_color(self, key: tuple[Any, ...], color: Any) -> bool:
        """Color one entry by its stable identity: `("eid", entry_id)` for an emitted
        entry or `("tok", token)` (see `_entry_tokens`) for an entry first seen queued.

        A removed entry makes this a no-op returning `False`; it never recolors another.
        """
        from .colors import _normalize_color_string

        col = _normalize_color_string(color)
        kind, val = key[0], key[1]
        if (
            kind == "tok"
            and len(key) > 2
            and key[2] != _token_generation(self._figure, val)
        ):
            # The series / patch behind this token was cleared (`cla()`): never let the
            # handle reach a replacement that reuses the same provenance key.
            return False
        if self.is_queued():
            if kind != "tok":
                return False
            tc = self._slot.setdefault("text_colors", _empty_text_colors())  # type: ignore[union-attr]
            tc.setdefault("items", {})[val] = col
            return True
        if self.legend_id is None:
            return False
        if kind == "eid":
            return bool(
                self._handle.set_legend_text_color(
                    col, entry_id=int(val), legend_id=self.legend_id
                )
            )
        if self._flushed_eids is not None:
            eid = self._flushed_eids.get(val)
            if eid is None:
                return False
            return bool(
                self._handle.set_legend_text_color(
                    col, entry_id=int(eid), legend_id=self.legend_id
                )
            )
        info = self.info()
        if info is None:
            return False
        tokens = _entry_tokens(info)
        if val not in tokens:
            return False
        return _set_item_color(
            self._handle, info, tokens.index(val), col, {"legend_id": self.legend_id}
        )

    def apply_labelcolor(self, spec: tuple[Any, ...] | None) -> None:
        """Apply a parsed `labelcolor` spec (any form) as the latest legend-wide choice."""
        if spec is None:
            return
        if spec[0] == "single":
            self.set_text_color(spec[1])
            return
        if self.is_queued():
            tc = self._slot.setdefault("text_colors", _empty_text_colors())  # type: ignore[union-attr]
            tc["spec"] = spec
            tc["items"] = {}
            return
        info = self.info()
        if info is None:
            return
        for i, c in enumerate(_labelcolor_item_colors(spec, info)):
            self._handle.set_legend_text_color(
                c, item_index=i, legend_id=self.legend_id
            )

    def remove(self) -> bool:
        """Remove the referenced legend (or drop its pending queued slot)."""
        removed = False
        if self.is_queued():
            queue = self._figure._guide_queue
            for k, v in list(queue.items()):
                if v is self._slot:
                    queue.pop(k)
                    removed = True
        elif self.legend_id is not None:
            try:
                removed = bool(self._handle.remove_legend(self.legend_id))
            except Exception:
                removed = False
        self._slot = None
        self.legend_id = None
        return removed

    def effective_item_color(self, info: Mapping[str, Any], i: int) -> Any:
        tcs = info.get("text_colors") or ()
        c = tcs[i] if i < len(tcs) else None
        return c if c is not None else info.get("label_color")

    def texts(self, proxy_cls: Callable[..., Any] | None = None) -> list[Any] | None:
        info = self.info()
        if info is None:
            return None
        cls = proxy_cls or _LegendTextProxy
        out: list[Any] = []
        queued = self.is_queued()
        tokens = _entry_tokens(info)
        eids = list(info.get("entry_ids") or ())
        for i, lbl in enumerate(info.get("labels") or ()):
            eid = eids[i] if i < len(eids) else None
            key: tuple[Any, ...] = (
                ("tok", tokens[i], _token_generation(self._figure, tokens[i]))
                if queued or eid is None
                else ("eid", int(eid))
            )

            def _cb(c: str, _key: tuple[Any, ...] = key) -> None:
                self.set_entry_color(_key, c)

            prox = cls(str(lbl))
            prox._color = self.effective_item_color(info, i)
            prox._on_color_change = _cb
            out.append(prox)
        return out

    def title(self) -> _LegendTextProxy | None:
        info = self.info()
        if info is None:
            return None
        return _LegendTextProxy(
            info.get("title") or "",
            color=info.get("title_color") or info.get("label_color"),
            on_color_change=lambda c: self.set_text_color(c, is_title=True),
        )


def _legend_ref_for(owner: Any) -> _LegendRef | None:
    """Return the tracked live legend reference of an `Axes` / `Figure`, else discover the
    most recent legend on it (figure owners see `Figure` and grid-span legends)."""
    ref = getattr(owner, "_last_legend_ref", None)
    if isinstance(ref, _LegendRef) and ref.info() is not None:
        return ref
    handle = getattr(owner, "_handle", None)
    if handle is None or not hasattr(handle, "legend_text_info"):
        return None
    is_fig = hasattr(owner, "_axes")
    fig = owner if is_fig else getattr(owner, "_figure", None)
    try:
        if is_fig:
            emitted = list(handle.legend_ids(target_kind="figure_or_span"))
        else:
            axes_id = getattr(owner, "_id", None)
            if axes_id is None:
                return None
            emitted = list(handle.legend_ids(target_kind="axes", axes_id=int(axes_id)))
    except Exception:
        return None
    # The most recently created surviving legend wins, whether it is emitted or still
    # queued, so discovery agrees before and after a flush. Legends without a recorded
    # creation order (loaded / composed) rank by id, below any recorded one.
    seqs = _legend_seq_map(fig) if fig is not None else {}
    best: tuple[tuple[int, int, int], Any] | None = None
    for lid in emitted:
        rank = (int(seqs.get(int(lid), 0)), 1, int(lid))
        if best is None or rank > best[0]:
            best = (rank, ("emitted", int(lid)))
    for n, (seq, target_key, norm_loc, slot) in enumerate(
        _queued_slots_for(owner, fig)
    ):
        rank = (seq, 0, n)
        if best is None or rank > best[0]:
            best = (rank, ("queued", (target_key, norm_loc, slot)))
    if best is None:
        return None
    kind, val = best[1]
    if kind == "emitted":
        return _LegendRef(owner, legend_id=val, figure=fig)
    return _ref_for_slot(owner, fig, *val)


def _queued_slots_for(owner: Any, fig: Any) -> list[tuple[int, Any, Any, Any]]:
    """`(seq, target_key, norm_loc, slot)` of every queued legend slot targeting `owner`, in
    queue order."""
    queue = getattr(fig, "_guide_queue", None)
    if not isinstance(queue, Mapping):
        return []
    is_fig = hasattr(owner, "_axes")
    axes_id = None if is_fig else getattr(owner, "_id", None)
    out = []
    for qk, slot in queue.items():
        if not (isinstance(qk, tuple) and len(qk) == 3 and qk[0] == "legend"):
            continue
        target_key, norm_loc = qk[1], qk[2]
        kind = target_key[0] if isinstance(target_key, tuple) and target_key else None
        if (is_fig and kind != "axes") or (
            not is_fig and kind == "axes" and target_key[1] == axes_id
        ):
            out.append((int(slot.get("seq") or 0), target_key, norm_loc, slot))
    return out


def _ref_for_slot(owner: Any, fig: Any, target_key: Any, norm_loc: Any, slot: Any):
    for ref in getattr(fig, "_queued_legend_refs", None) or ():
        if ref._owner is owner and ref._slot is slot:
            return ref
    return _LegendRef(
        owner,
        slot=slot,
        target_key=(target_key, norm_loc),
        figure=fig,
        new_call=False,
    )


def _legend_proxy_for(owner: Any) -> _LegendProxy | None:
    """Build a live `_LegendProxy` for the legend tracked on `owner` (or `None`)."""
    ref = _legend_ref_for(owner)
    if ref is None:
        return None
    info = ref.info() or {}
    labels = list(info.get("labels") or ())
    colors = list(info.get("entry_colors") or [])
    kinds = list(info.get("entry_kinds") or [])
    entries: list[LegendEntry] = []
    for i, lbl in enumerate(labels):
        kind = kinds[i] if i < len(kinds) else "line"
        if kind not in _VALID_KINDS:
            kind = "patch" if kind == "tuple" else "line"
        col = colors[i] if i < len(colors) and colors[i] else "#1f77b4"
        try:
            entries.append(LegendEntry(str(lbl), color=col, kind=kind))
        except Exception:
            entries.append(LegendEntry(str(lbl)))
    return _LegendProxy(owner, entries, ref=ref, title=info.get("title"))


def _entry_to_mpl_handle(entry: LegendEntry) -> Any:
    try:
        import matplotlib.lines as mlines
        import matplotlib.patches as mpatches
    except Exception:
        return entry
    try:
        fc_rgba = parse_color_rgba(entry.color) if entry.color else (0.0, 0.0, 0.0, 0.0)
    except Exception:
        fc_rgba = (0.12, 0.47, 0.71, 1.0)
    ec_rgba: Any = "none"
    if entry.edgecolor is not None:
        try:
            ec_rgba = parse_color_rgba(entry.edgecolor)
        except Exception:
            ec_rgba = entry.edgecolor
    if entry.kind in ("patch", "bar"):
        return mpatches.Patch(
            facecolor=fc_rgba,
            edgecolor=ec_rgba,
            linewidth=entry.linewidth if entry.linewidth is not None else 1.0,
            linestyle=entry.linestyle or "-",
            hatch=entry.hatch,
            alpha=entry.alpha,
            label=entry.label,
        )
    return mlines.Line2D(
        [],
        [],
        color=fc_rgba,
        marker=entry.marker,
        markersize=entry.markersize if entry.markersize is not None else 6.0,
        linestyle=entry.linestyle
        if entry.linestyle is not None
        else ("None" if entry.kind == "marker" else "-"),
        linewidth=entry.linewidth if entry.linewidth is not None else 1.5,
        alpha=entry.alpha,
        label=entry.label,
    )


class _LegendProxy:
    """Matplotlib-compatible Legend wrapper returned by semantic legend helpers.

    When bound to a live legend reference, `get_texts()[i].set_color(...)` and
    `get_title().set_color(...)` update that legend guide immediately.
    """

    def __init__(
        self,
        target: Any,
        entries: Sequence[LegendEntry],
        ref: _LegendRef | None = None,
        title: str | None = None,
    ) -> None:
        self._target = target
        self._entries = list(entries)
        self._ref = ref
        self._title = title
        self._texts = [_LegendTextProxy(e.label) for e in self._entries]
        self.legend_handles = [_entry_to_mpl_handle(e) for e in self._entries]

    def get_texts(self) -> list[_LegendTextProxy]:
        if self._ref is not None:
            live = self._ref.texts()
            if live is not None:
                return live
        return list(self._texts)

    def get_title(self) -> _LegendTextProxy:
        if self._ref is not None:
            live = self._ref.title()
            if live is not None:
                return live
        return _LegendTextProxy(self._title or "")

    def remove(self) -> None:
        """Remove the bound legend (Matplotlib `Legend.remove()`).

        Removing an already-removed or replaced legend is a no-op: it never touches
        another guide.
        """
        ref = self._ref
        if ref is None:
            return
        removed = ref.remove()
        if getattr(self._target, "_last_legend_ref", None) is ref:
            self._target._last_legend_ref = None
            if removed:
                self._target._last_legend_entries = None
        self._ref = None

    def get_lines(self) -> list[Any]:
        return [h for h in self.legend_handles if not hasattr(h, "get_facecolor")]

    def get_patches(self) -> list[Any]:
        return [h for h in self.legend_handles if hasattr(h, "get_facecolor")]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


@dataclass
class LegendEntry:
    """Declarative specification for a single semantic legend swatch and label.

    Parameters
    ----------
    label : str
        Text label displayed next to the swatch in the legend.
    color : str or tuple[float, ...], default: "#1f77b4"
        Primary swatch color (hex string, named color, or RGB/RGBA tuple).
    kind : {"line", "marker", "patch", "fill"}, default: "line"
        Visual handle primitive rendered for this entry.
    linestyle : str, optional
        Line dash style (for example ``"-"``, ``"--"``, ``":"``, ``"-."``).
    linewidth : float, optional
        Stroke width in points for line or patch outlines.
    marker : str, optional
        Marker glyph specification (for example ``"o"``, ``"s"``, ``"^"``).
    markersize : float, optional
        Marker diameter in points.
    alpha : float, default: 1.0
        Opacity in ``[0.0, 1.0]`` applied to the swatch color.
    edgecolor : str or tuple[float, ...], optional
        Outline color for marker or patch swatches.
    hatch : str, optional
        Hatching pattern string (for example ``"//"``, ``"xx"``) for patch entries.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 120)
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(x, np.exp(-0.4 * x), color="#1f77b4")
    >>> ax.plot(x, np.exp(-0.9 * x), color="#d62728", linestyle="--")
    >>> entries = [
    ...     plt.LegendEntry.line("Slow decay", color="#1f77b4", linestyle="-"),
    ...     plt.LegendEntry.line("Fast decay", color="#d62728", linestyle="--"),
    ... ]
    >>> plt.entrylegend(ax, entries, title="Regime")
    >>> svg = fig.to_svg()
    """

    label: str
    color: str = "#1f77b4"
    kind: str = "line"
    linestyle: str | None = None
    linewidth: float | None = None
    marker: str | None = None
    markersize: float | None = None
    alpha: float = 1.0
    edgecolor: str | None = None
    hatch: str | None = None

    def __post_init__(self) -> None:
        self.label = str(self.label)
        norm_kind = str(self.kind).strip().lower()
        if norm_kind not in _VALID_KINDS:
            raise ValueError(
                f"LegendEntry kind must be one of {sorted(_VALID_KINDS)}, got {self.kind!r}"
            )
        self.kind = norm_kind

        alpha_val = float(self.alpha)
        if not math.isfinite(alpha_val) or not (0.0 <= alpha_val <= 1.0):
            raise ValueError(
                f"LegendEntry alpha must be in [0.0, 1.0], got {self.alpha!r}"
            )
        self.alpha = alpha_val

        if not isinstance(self.color, str):
            self.color = rgba_to_hex(parse_color_rgba(self.color), include_alpha=True)
        if self.edgecolor is not None and not isinstance(self.edgecolor, str):
            self.edgecolor = rgba_to_hex(
                parse_color_rgba(self.edgecolor), include_alpha=True
            )
        if self.marker is not None:
            self.marker = _MARKER_ALIASES.get(self.marker, self.marker)
        if self.linewidth is not None:
            self.linewidth = float(self.linewidth)
        if self.markersize is not None:
            self.markersize = float(self.markersize)

    @classmethod
    def line(
        cls,
        label: str,
        color: str = "#1f77b4",
        *,
        linestyle: str | None = None,
        ls: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
    ) -> LegendEntry:
        """Construct a line-kind ``LegendEntry``.

        Parameters
        ----------
        label : str
            Legend label string.
        color : str, default: "#1f77b4"
            Line color string (hex or named color).
        linestyle : str, optional
            Line style (``"-"``, ``"--"``, ``":"``, ``"-."``).
        ls : str, optional
            Shorthand alias for ``linestyle``.
        linewidth : float, optional
            Line width in points.
        lw : float, optional
            Shorthand alias for ``linewidth``.
        marker : str, optional
            Optional marker drawn at the midpoint of the line swatch.
        markersize : float, optional
            Optional marker size in points.
        ms : float, optional
            Shorthand alias for ``markersize``.
        alpha : float, default: 1.0
            Swatch opacity in ``[0.0, 1.0]``.

        Returns
        -------
        LegendEntry
            Configured line-kind legend entry.
        """
        return cls(
            label=label,
            color=color,
            kind="line",
            linestyle=linestyle if linestyle is not None else ls,
            linewidth=linewidth if linewidth is not None else lw,
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            alpha=alpha,
        )

    @classmethod
    def from_marker(
        cls,
        label: str,
        color: str = "#1f77b4",
        *,
        marker: str = "o",
        markersize: float | None = None,
        ms: float | None = None,
        edgecolor: str | None = None,
        mec: str | None = None,
        alpha: float = 1.0,
    ) -> LegendEntry:
        """Construct a marker-kind ``LegendEntry``.

        Parameters
        ----------
        label : str
            Legend label string.
        color : str, default: "#1f77b4"
            Marker fill color string.
        marker : str, default: "o"
            Marker symbol (for example ``"o"``, ``"s"``, ``"^"``, ``"D"``).
        markersize : float, optional
            Marker size in points.
        ms : float, optional
            Shorthand alias for ``markersize``.
        edgecolor : str, optional
            Marker outline color string.
        mec : str, optional
            Shorthand alias for ``edgecolor``.
        alpha : float, default: 1.0
            Swatch opacity in ``[0.0, 1.0]``.

        Returns
        -------
        LegendEntry
            Configured marker-kind legend entry.
        """
        return cls(
            label=label,
            color=color,
            kind="marker",
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            edgecolor=edgecolor if edgecolor is not None else mec,
            alpha=alpha,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this ``LegendEntry`` to a schema dict accepted by Rust ``parse_legend_entries``.

        Returns
        -------
        dict[str, Any]
            Dictionary with keys ``label``, ``color``, ``kind``, ``linestyle``,
            ``linewidth``, ``marker``, ``markersize``, ``alpha``, ``edgecolor``,
            and ``hatch``.
        """
        return {
            "label": self.label,
            "color": _resolve_entry_color_with_alpha(self.color, self.alpha),
            "kind": self.kind,
            "linestyle": self.linestyle,
            "linewidth": self.linewidth,
            "marker": self.marker,
            "markersize": self.markersize,
            "alpha": self.alpha,
            "edgecolor": self.edgecolor,
            "hatch": self.hatch,
        }


def _is_single_color_sequence(obj: Any) -> bool:
    if isinstance(obj, (tuple, list)) and len(obj) in (3, 4):
        return all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in obj
        )
    return False


def _color_to_hex(color: Any) -> str:
    if isinstance(color, str):
        return color
    return rgba_to_hex(parse_color_rgba(color), include_alpha=True)


def _resolve_entry_color_with_alpha(color: Any, alpha: float) -> str:
    if alpha >= 1.0 and isinstance(color, str):
        return color
    r, g, b, a = parse_color_rgba(color)
    return rgba_to_hex((r, g, b, min(1.0, max(0.0, a * alpha))), include_alpha=True)


def _resolve_target_cycle(target: Any, axes_id: int | None = None) -> Cycle:
    """Resolve the active color cycle for `target` (respecting axes/theme overrides)."""
    handle = getattr(target, "_handle", None)
    if handle is not None and (
        hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json")
    ):
        try:
            raw_json = (
                handle.spec_meta_json()
                if hasattr(handle, "spec_meta_json")
                else handle.to_json()
            )
            spec = json.loads(raw_json)
            if axes_id is not None:
                for ax in spec.get("axes", ()):
                    if int(ax.get("id", -1)) == axes_id:
                        ax_cycle = (ax.get("config") or {}).get("cycle")
                        if ax_cycle and ax_cycle.get("colors"):
                            return Cycle(
                                [
                                    rgba_to_hex(
                                        (c["r"], c["g"], c["b"], c.get("a", 1.0))
                                    )
                                    for c in ax_cycle["colors"]
                                ]
                            )
                        break
            theme_cycle = ((spec.get("theme") or {}).get("cycle") or {}).get("colors")
            if theme_cycle:
                return Cycle(
                    [
                        rgba_to_hex((c["r"], c["g"], c["b"], c.get("a", 1.0)))
                        for c in theme_cycle
                    ]
                )
        except Exception:
            pass
    return Cycle(rc["cycle"])


def _resolve_colors_for_count(
    colors: Sequence[Any] | str | Cycle | Colormap | None,
    count: int,
    target: Any,
    axes_id: int | None = None,
) -> list[str]:
    if count <= 0:
        return []

    if colors is None:
        cyc = _resolve_target_cycle(target, axes_id=axes_id)
        return [cyc.color_at(i) for i in range(count)]

    if isinstance(colors, Cycle):
        return [colors.color_at(i) for i in range(count)]

    if isinstance(colors, Colormap):
        return colors.colors(count)

    if isinstance(colors, str):
        s = colors.strip()
        low = s.lower()
        is_single = (
            s.startswith("#")
            or low in _NAMED_COLORS
            or low in ("none", "transparent")
            or (len(s) >= 2 and s[0] in ("c", "C") and s[1:].isdigit())
        )
        if not is_single:
            try:
                cyc = Cycle(s)
                return [cyc.color_at(i) for i in range(count)]
            except Exception:
                pass
        # Validate single color (including matplotlib named colors)
        parse_color_rgba(s)
        return [s] * count

    if _is_single_color_sequence(colors):
        hex_col = rgba_to_hex(parse_color_rgba(colors), include_alpha=True)
        return [hex_col] * count

    if isinstance(colors, Sequence) or isinstance(colors, Iterable):
        seq = [_color_to_hex(c) for c in colors]
        if not seq:
            raise ValueError("colors sequence must not be empty")
        return [seq[i % len(seq)] for i in range(count)]

    raise TypeError(f"Unsupported colors specification: {type(colors).__name__}")


def _format_numeric_value(val: float, fmt: str | Callable[[float], str]) -> str:
    clean_val = 0.0 if val == 0.0 else float(val)
    if callable(fmt):
        return str(fmt(clean_val))
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be a str or callable, got {type(fmt).__name__}")
    if "{" in fmt:
        return fmt.format(clean_val)
    if "%" in fmt:
        return fmt % clean_val
    return format(clean_val, fmt)


def _coerce_entry(
    item: LegendEntry | Mapping[str, Any] | tuple[str, Any], default_kind: str = "line"
) -> LegendEntry:
    if isinstance(item, LegendEntry):
        return item
    if isinstance(item, Mapping):
        data = dict(item)
        data.setdefault("kind", default_kind)
        return LegendEntry(**data)
    if isinstance(item, tuple) and len(item) == 2:
        return LegendEntry(label=str(item[0]), color=item[1], kind=default_kind)
    raise TypeError(
        f"Expected LegendEntry, dict, or (label, color) tuple, got {type(item).__name__}"
    )


def _normalize_entries(
    entries: Sequence[LegendEntry | Mapping[str, Any] | tuple[str, Any]]
    | Mapping[str, Any],
    default_kind: str = "line",
) -> list[LegendEntry]:
    if isinstance(entries, Mapping):
        out: list[LegendEntry] = []
        for label, val in entries.items():
            if isinstance(val, Mapping):
                spec = dict(val)
                spec.setdefault("label", str(label))
                spec.setdefault("kind", default_kind)
                out.append(LegendEntry(**spec))
            else:
                out.append(LegendEntry(label=str(label), color=val, kind=default_kind))
        return out
    return [_coerce_entry(item, default_kind=default_kind) for item in entries]


def _resolve_target(
    target: Any,
    span_kwargs: dict[str, Any],
) -> tuple[Any, str, int | None, int | None, int | None, int | None, int | None]:
    """Return `(handle, target_kind, axes_id, r0, r1, c0, c1)` for an `Axes` or `Figure`."""
    handle = getattr(target, "_handle", None)
    if handle is None:
        raise TypeError(
            f"legend target must be a Plotato Axes or Figure, got {type(target).__name__}"
        )

    if hasattr(target, "_id"):
        if span_kwargs:
            unknown = ", ".join(sorted(span_kwargs))
            raise TypeError(
                f"Axes target does not accept figure span arguments: {unknown}"
            )
        return handle, "axes", int(target._id), None, None, None, None

    if hasattr(target, "_resolve_guide_target") and span_kwargs:
        target_kind, axes_id, r0, r1, c0, c1 = target._resolve_guide_target(
            span=span_kwargs.get("span"),
            row=span_kwargs.get("row"),
            col=span_kwargs.get("col"),
            rows=span_kwargs.get("rows"),
            cols=span_kwargs.get("cols"),
            ax=span_kwargs.get("ax"),
        )
        return handle, target_kind, axes_id, r0, r1, c0, c1

    if hasattr(handle, "axes_ids"):
        return handle, "figure", None, None, None, None, None

    raise TypeError(
        f"legend target must be a Plotato Axes or Figure, got {type(target).__name__}"
    )


_LEGEND_STYLE_KEYS = frozenset(
    {
        "ncol",
        "frame",
        "order",
        "center",
        "alphabetize",
        "reverse",
        "facecolor",
        "frame_alpha",
        "framealpha",
        "frame_edgecolor",
        "fancybox",
        "shadow",
        "align",
        "queue",
        "handlelength",
        "handleheight",
        "labelcolor",
        "label_color",
    }
)


def _split_entry_and_legend_kwargs(
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    span_kwargs: dict[str, Any] = {}
    entry_kwargs: dict[str, Any] = {}
    legend_kwargs: dict[str, Any] = {}

    for key, val in kwargs.items():
        if key in _TARGET_SPAN_KEYS:
            span_kwargs[key] = val
        elif key in _LEGEND_STYLE_KEYS:
            if key == "framealpha":
                legend_kwargs["frame_alpha"] = val
            elif key == "frame_edgecolor":
                legend_kwargs["edgecolor"] = val
            else:
                legend_kwargs[key] = val
        elif key in _ENTRY_STYLE_KEYS:
            if key == "ec":
                entry_kwargs.setdefault("edgecolor", val)
            elif key == "ls":
                entry_kwargs.setdefault("linestyle", val)
            elif key == "lw":
                entry_kwargs.setdefault("linewidth", val)
            elif key == "ms":
                entry_kwargs.setdefault("markersize", val)
            else:
                entry_kwargs[key] = val
        else:
            raise TypeError(f"Unexpected keyword argument: {key!r}")

    return span_kwargs, entry_kwargs, legend_kwargs


def _resolve_per_label_style(
    spec: Any, label: str, idx: int, default: Any = None
) -> Any:
    if spec is None:
        return default
    if isinstance(spec, Mapping):
        return spec.get(label, default)
    if isinstance(spec, str):
        return spec
    if isinstance(spec, Sequence):
        return spec[idx % len(spec)] if len(spec) > 0 else default
    return spec


def entrylegend(
    target: Axes | Figure,
    entries: Sequence[LegendEntry | Mapping[str, Any] | tuple[str, Any]]
    | Mapping[str, Any],
    *,
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    ncol: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    order: str | None = None,
    center: bool | None = None,
    alphabetize: bool | None = None,
    reverse: bool | None = None,
    facecolor: Any = None,
    edgecolor: Any = None,
    frame_alpha: float | None = None,
    fancybox: bool | None = None,
    shadow: bool | None = None,
    align: str | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a legend constructed from explicit ``LegendEntry`` items to an ``Axes`` or ``Figure``.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the legend.
    entries : Sequence[LegendEntry | Mapping | tuple[str, Any]] or Mapping[str, Any]
        Explicit legend entries as ``LegendEntry`` instances, style dicts,
        ``(label, color)`` tuples, or a ``{label: color_or_dict}`` mapping.
    loc : str, default: "ur"
        Legend location code (for example ``"ur"``, ``"ul"``, ``"lr"``, ``"ll"``,
        ``"top"``, ``"bottom"``, ``"right"``, ``"left"``, or ``"best"``).
    title : str, optional
        Optional legend title displayed above the entries.
    ncols : int, optional
        Number of legend columns.
    ncol : int, optional
        Matplotlib-compatible alias for ``ncols``.
    frameon : bool, optional
        Whether to draw a frame box around the legend.
    fontsize : float, optional
        Legend label font size in points.
    order : {"C", "F"}, optional
        Entry fill order across rows (``"C"``) or columns (``"F"``).
    center : bool, optional
        If ``True``, center legend rows horizontally when multi-column.
    alphabetize : bool, optional
        If ``True``, sort legend entries alphabetically by label.
    reverse : bool, optional
        If ``True``, reverse the display order of entries.
    facecolor : str or tuple[float, ...], optional
        Legend background fill color (hex string, named color, ``"none"``, or RGB/RGBA tuple).
    edgecolor : str or tuple[float, ...], optional
        Legend border stroke color (hex string, named color, ``"none"``, or RGB/RGBA tuple).
    frame_alpha : float, optional
        Opacity in ``[0.0, 1.0]`` for the legend background frame.
    fancybox : bool, optional
        If ``True``, render rounded corners on the legend frame.
    shadow : bool, optional
        If ``True``, draw a subtle drop shadow behind the legend box.
    align : {"left", "center", "right"}, optional
        Horizontal alignment of the legend title and entries inside the box.
    add : bool, default: True
        If ``True``, attach the legend to ``target`` and return a legend proxy;
        if ``False``, return ``(entry_list, labels)`` without mutating ``target``.
    **kwargs : Any
        Optional figure-span placement keys (``span``, ``row``, ``col``,
        ``rows``, ``cols``, ``ax``) and styling aliases (``frame``,
        ``framealpha``, ``labelcolor``, ``label_color``).

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    span_kwargs: dict[str, Any] = {}
    extra_frame = kwargs.pop("frame", None)
    extra_frame_alpha = kwargs.pop("framealpha", None)
    labelcolor = kwargs.pop("labelcolor", None)
    alias_labelcolor = kwargs.pop("label_color", None)
    if labelcolor is None:
        labelcolor = alias_labelcolor
    for k in ("queue", "handlelength", "handleheight"):
        kwargs.pop(k, None)
    for k in list(kwargs):
        if k in _TARGET_SPAN_KEYS:
            span_kwargs[k] = kwargs.pop(k)
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"entrylegend() got unexpected keyword argument(s): {unknown}")

    entry_list = _normalize_entries(entries)
    if not add:
        return entry_list, [e.label for e in entry_list]

    eff_loc = _normalize_loc(loc, "ur")
    eff_frameon = frameon if frameon is not None else extra_frame
    eff_frame_alpha = frame_alpha if frame_alpha is not None else extra_frame_alpha
    cols = ncols if ncols is not None else ncol
    eff_facecolor = _color_to_hex(facecolor) if facecolor is not None else None
    eff_edgecolor = _color_to_hex(edgecolor) if edgecolor is not None else None

    handle, target_kind, axes_id, r0, r1, c0, c1 = _resolve_target(target, span_kwargs)
    lc_spec = _effective_labelcolor(labelcolor)

    extra_legend_kw: dict[str, Any] = {}
    try:
        add_leg_params = inspect.signature(handle.add_legend).parameters
    except (TypeError, ValueError):
        add_leg_params = {}
    candidate_extra = {
        "order": str(order) if order is not None else None,
        "center": bool(center) if center is not None else None,
        "alphabetize": bool(alphabetize) if alphabetize is not None else None,
        "reverse": bool(reverse) if reverse is not None else None,
        "facecolor": eff_facecolor,
        "edgecolor": eff_edgecolor,
        "frame_alpha": float(eff_frame_alpha) if eff_frame_alpha is not None else None,
        "fancybox": bool(fancybox) if fancybox is not None else None,
        "shadow": bool(shadow) if shadow is not None else None,
        "align": str(align) if align is not None else None,
    }
    if lc_spec is not None and lc_spec[0] == "single":
        candidate_extra["label_color"] = lc_spec[1]
    for ek, ev in candidate_extra.items():
        if ev is not None and (not add_leg_params or ek in add_leg_params):
            extra_legend_kw[ek] = ev

    try:
        before_id = handle.last_legend_id()
    except Exception:
        before_id = None
    handle.add_legend(
        target_kind=target_kind,
        axes_id=axes_id,
        row_start=r0,
        row_end=r1,
        col_start=c0,
        col_end=c1,
        loc=eff_loc,
        title=title,
        ncols=cols,
        frameon=eff_frameon,
        fontsize=fontsize,
        entries=[e.to_dict() for e in entry_list],
        **extra_legend_kw,
    )
    ref: _LegendRef | None = None
    if hasattr(handle, "legend_text_info"):
        fig_obj = (
            target if hasattr(target, "_axes") else getattr(target, "_figure", None)
        )
        ref = _LegendRef.for_last_added(target, before_id, figure=fig_obj)
        if lc_spec is not None and lc_spec[0] != "single":
            ref.apply_labelcolor(lc_spec)
        try:
            target._last_legend_ref = ref
        except Exception:
            pass
    return _LegendProxy(target, entry_list, ref=ref, title=title)


def catlegend(
    target: Axes | Figure,
    labels: Sequence[str] | Mapping[str, Any],
    colors: Sequence[Any] | Mapping[str, Any] | str | Cycle | Colormap | None = None,
    *,
    kind: str = "marker",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    color: Any = None,
    line: bool | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a categorical legend mapping ``labels`` (or a ``dict[label, color]``) to swatches.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the categorical legend.
    labels : Sequence[str] or Mapping[str, Any]
        Ordered category labels, or a ``{label: color}`` dictionary supplying
        both category names and colors.
    colors : Sequence[Any], Mapping[str, Any], str, Cycle, Colormap, or None, optional
        Color source mapped onto ``labels`` (sequence, per-label dict, palette
        or cycle name, ``Cycle``, ``Colormap``, or single color). Defaults to
        the target's active color cycle.
    kind : {"marker", "line", "patch", "fill"}, default: "marker"
        Swatch primitive type drawn for each category.
    loc : str, default: "ur"
        Legend location code.
    title : str, optional
        Optional legend title.
    ncols : int, optional
        Number of legend columns.
    frameon : bool, optional
        Whether to draw a frame box around the legend (defaults to ``False``).
    fontsize : float, optional
        Legend label font size in points.
    color : Any, optional
        Alias for ``colors`` when ``colors`` is ``None``.
    line : bool, optional
        If ``True`` and ``kind == "marker"``, switch swatch kind to ``"line"``.
    handle_kw : Mapping[str, Any], optional
        Optional per-handle style dictionary (for example ``marker``,
        ``markersize``, ``linewidth``, ``edgecolor``, ``alpha``).
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
    **kwargs : Any
        Additional entry-style, legend-frame, or figure-span keyword arguments.

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    _, _, axes_id, _, _, _, _ = _resolve_target(target, span_kwargs)
    if frameon is None:
        frameon = False
    if line is True and kind == "marker":
        kind = "line"

    eff_colors = colors if colors is not None else color
    markers_spec = entry_kwargs.pop("markers", entry_kwargs.pop("marker", None))

    if isinstance(labels, Mapping):
        label_list = [str(k) for k in labels.keys()]
        if isinstance(eff_colors, Mapping):
            resolved_colors = [
                _color_to_hex(eff_colors.get(lbl, v))
                for lbl, v in zip(label_list, labels.values())
            ]
        elif eff_colors is not None:
            resolved_colors = _resolve_colors_for_count(
                eff_colors, len(label_list), target, axes_id=axes_id
            )
        else:
            resolved_colors = [_color_to_hex(v) for v in labels.values()]
    else:
        label_list = [str(lbl) for lbl in labels]
        if isinstance(eff_colors, Mapping):
            fallback = _resolve_colors_for_count(
                None, len(label_list), target, axes_id=axes_id
            )
            resolved_colors = [
                _color_to_hex(eff_colors[lbl]) if lbl in eff_colors else fallback[i]
                for i, lbl in enumerate(label_list)
            ]
        else:
            resolved_colors = _resolve_colors_for_count(
                eff_colors, len(label_list), target, axes_id=axes_id
            )

    entries: list[LegendEntry] = []
    for i, (lbl, col) in enumerate(zip(label_list, resolved_colors)):
        per_kw = dict(entry_kwargs)
        per_kw.pop("fill", None)
        per_kw.pop("joinstyle", None)
        mec_val = per_kw.pop("markeredgecolor", per_kw.pop("mec", None))
        per_kw.pop("markeredgewidth", None)
        per_kw.pop("mew", None)
        mfc_val = per_kw.pop("markerfacecolor", per_kw.pop("mfc", None))
        if mec_val is not None and "edgecolor" not in per_kw:
            per_kw["edgecolor"] = _resolve_per_label_style(
                mec_val, lbl, i, default=None
            )
        if mfc_val is not None:
            resolved_mfc = _resolve_per_label_style(mfc_val, lbl, i, default=None)
            if resolved_mfc is not None:
                col = _color_to_hex(resolved_mfc)
        for style_k in (
            "markersize",
            "linewidth",
            "linestyle",
            "alpha",
            "edgecolor",
            "hatch",
        ):
            if style_k in per_kw:
                raw_v = per_kw[style_k]
                if isinstance(raw_v, (list, tuple, Mapping)) and not isinstance(
                    raw_v, (str, bytes)
                ):
                    per_kw[style_k] = _resolve_per_label_style(
                        raw_v, lbl, i, default=None
                    )
        mk = _resolve_per_label_style(markers_spec, lbl, i, default=None)
        if mk is not None:
            per_kw["marker"] = mk
        entries.append(LegendEntry(label=lbl, color=col, kind=kind, **per_kw))

    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def _normalize_scalar(
    val: float,
    lo: float,
    hi: float,
    norm: Any = None,
) -> float:
    if not math.isfinite(val):
        return 0.0
    if norm is not None:
        kind = getattr(norm, "kind", None)
        if kind == "log":
            if val <= 0.0 or lo <= 0.0 or hi <= 0.0:
                raise ValueError("LogNorm requires strictly positive values and bounds")
            lmin = math.log(lo)
            lmax = math.log(hi)
            if lmax <= lmin:
                return 0.5
            return min(1.0, max(0.0, (math.log(val) - lmin) / (lmax - lmin)))
        if kind == "twoslope":
            vc = float(norm.vcenter)
            if val <= vc:
                return (
                    0.5
                    if vc <= lo
                    else min(0.5, max(0.0, 0.5 * (val - lo) / (vc - lo)))
                )
            return (
                0.5
                if hi <= vc
                else min(1.0, max(0.5, 0.5 + 0.5 * (val - vc) / (hi - vc)))
            )
        if kind == "boundary":
            bounds = list(norm.boundaries)
            if len(bounds) < 2:
                return 0.5
            nbins = len(bounds) - 1
            if val <= bounds[0]:
                idx = 0
            elif val >= bounds[-1]:
                idx = nbins - 1
            else:
                idx = 0
                for b_idx in range(nbins):
                    if bounds[b_idx] <= val < bounds[b_idx + 1]:
                        idx = b_idx
                        break
            return 0.5 if nbins <= 1 else idx / float(nbins - 1)
        if callable(norm):
            t = float(norm(val))
            return 0.0 if not math.isfinite(t) else min(1.0, max(0.0, t))

    if hi <= lo:
        return 0.5
    return min(1.0, max(0.0, (val - lo) / (hi - lo)))


def numlegend(
    target: Axes | Figure,
    values: Sequence[float] | np.ndarray | None = None,
    *,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    n: int = 5,
    fmt: str | Callable[[float], str] = "{:.2g}",
    kind: str = "patch",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a discrete numeric-level legend sampling ``Colormap(cmap)`` across ``values`` or ``[vmin, vmax]``.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the numeric legend.
    values : Sequence[float] or numpy.ndarray, optional
        Explicit numeric levels to sample and label. When ``None``, generates
        ``n`` levels across ``[vmin, vmax]`` (or from the target's last mappable).
    cmap : str or Colormap, optional
        Colormap name or ``Colormap`` instance sampled for swatch colors.
        Defaults to the target's last mappable colormap or ``"Viridis"``.
    vmin : float, optional
        Lower normalization bound mapped to the start of ``cmap``.
    vmax : float, optional
        Upper normalization bound mapped to the end of ``cmap``.
    n : int, default: 5
        Number of sampled levels when ``values`` is omitted (clamped to ``>= 2``).
    fmt : str or Callable[[float], str], default: "{:.2g}"
        Format string or callable converting numeric values into tick labels.
    kind : {"patch", "marker", "line", "fill"}, default: "patch"
        Swatch primitive type drawn for each numeric level.
    loc : str, default: "ur"
        Legend location code.
    title : str, optional
        Optional legend title.
    ncols : int, optional
        Number of legend columns.
    frameon : bool, optional
        Whether to draw a frame box around the legend.
    fontsize : float, optional
        Legend label font size in points.
    handle_kw : Mapping[str, Any], optional
        Optional swatch style dictionary forwarded to each ``LegendEntry``.
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
    **kwargs : Any
        Additional options including ``norm`` (normalization descriptor),
        ``labels`` (explicit label overrides), legend-frame styling, or figure
        span keys.

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    norm = kwargs.pop("norm", None)
    explicit_labels = kwargs.pop("labels", None)
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    for drop_k in (
        "markers",
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)

    last_mappable = getattr(target, "_last_mappable", None)
    if cmap is None:
        eff_cmap: str | Colormap = (
            last_mappable.colormap
            if last_mappable is not None and getattr(last_mappable, "colormap", None)
            else "Viridis"
        )
    else:
        eff_cmap = cmap

    if values is None:
        if norm is not None and hasattr(norm, "boundaries"):
            vals = [float(b) for b in norm.boundaries]
        else:
            lo_samp = (
                float(vmin)
                if vmin is not None
                else (
                    float(norm.vmin)
                    if norm is not None and getattr(norm, "vmin", None) is not None
                    else (
                        float(last_mappable.vmin) if last_mappable is not None else 0.0
                    )
                )
            )
            hi_samp = (
                float(vmax)
                if vmax is not None
                else (
                    float(norm.vmax)
                    if norm is not None and getattr(norm, "vmax", None) is not None
                    else (
                        float(last_mappable.vmax) if last_mappable is not None else 1.0
                    )
                )
            )
            count = max(2, int(n))
            if getattr(norm, "kind", None) == "log" and lo_samp > 0.0 and hi_samp > 0.0:
                sampled = np.geomspace(lo_samp, hi_samp, count)
            else:
                sampled = np.linspace(lo_samp, hi_samp, count)
            vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12) for v in sampled
            ]
    else:
        arr = np.asarray(values, dtype=np.float64).ravel()
        vals = [float(v) for v in arr]

    if explicit_labels is not None:
        lbl_list = [str(lbl) for lbl in explicit_labels]
        if len(lbl_list) != len(vals):
            raise ValueError(
                f"labels length ({len(lbl_list)}) does not match values length ({len(vals)})"
            )
    else:
        lbl_list = [_format_numeric_value(v, fmt) for v in vals]

    finite_vals = [v for v in vals if math.isfinite(v)]
    if vmin is not None:
        lo = float(vmin)
    elif norm is not None and getattr(norm, "vmin", None) is not None:
        lo = float(norm.vmin)
    else:
        lo = min(finite_vals) if finite_vals else 0.0

    if vmax is not None:
        hi = float(vmax)
    elif norm is not None and getattr(norm, "vmax", None) is not None:
        hi = float(norm.vmax)
    else:
        hi = max(finite_vals) if finite_vals else 1.0

    cm = eff_cmap if isinstance(eff_cmap, Colormap) else Colormap(eff_cmap)

    entries = [
        LegendEntry(
            label=lbl,
            color=cm.sample(_normalize_scalar(v, lo, hi, norm=norm)),
            kind=kind,
            **entry_kwargs,
        )
        for v, lbl in zip(vals, lbl_list)
    ]
    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def sizelegend(
    target: Axes | Figure,
    sizes: Sequence[float] | np.ndarray | None = None,
    *,
    values: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    smin: float | None = None,
    smax: float | None = None,
    scale: float | None = None,
    area: bool = True,
    area_size: bool | None = None,
    absolute_size: bool | None = None,
    minsize: float | None = None,
    n: int = 4,
    color: Any = "#1f77b4",
    marker: str = "o",
    fmt: str | Callable[[float], str] = "{:g}",
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    **kwargs: Any,
) -> Any:
    """Add a marker-size legend showing scaled markers for each size or data value.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the size legend.
    sizes : Sequence[float] or numpy.ndarray, optional
        Explicit marker sizes (areas in ``pt^2`` when ``area=True`` or diameters
        in points when ``area=False``).
    values : Sequence[float] or numpy.ndarray, optional
        Data values mapped into ``[smin, smax]`` to compute corresponding marker
        sizes and labels.
    labels : Sequence[str], optional
        Explicit text labels overriding formatted ``values`` or ``sizes``.
    vmin : float, optional
        Lower data bound used when scaling ``values`` into ``[smin, smax]``.
    vmax : float, optional
        Upper data bound used when scaling ``values`` into ``[smin, smax]``.
    smin : float, optional
        Minimum marker size corresponding to ``vmin``.
    smax : float, optional
        Maximum marker size corresponding to ``vmax``.
    scale : float, optional
        Multiplicative scaling factor applied to marker sizes.
    area : bool, default: True
        If ``True``, interpret sizes as marker areas (``pt^2``) matching
        ``Axes.scatter(s=...)``; if ``False``, interpret sizes as diameters.
    area_size : bool, optional
        Optional alias overriding ``area``.
    absolute_size : bool, optional
        If ``True``, treat ``sizes`` directly as absolute marker sizes without
        rescaling to ``[smin, smax]``.
    minsize : float, optional
        Minimum displayed marker size floor in points.
    n : int, default: 4
        Number of representative levels sampled automatically when ``sizes`` and
        ``values`` are both omitted.
    color : Any, default: "#1f77b4"
        Marker fill color used across size legend entries.
    marker : str, default: "o"
        Marker glyph drawn for all size entries.
    fmt : str or Callable[[float], str], default: "{:g}"
        Format string or callable formatting numeric level labels.
    loc : str, default: "ur"
        Legend location code.
    title : str, optional
        Optional legend title.
    ncols : int, optional
        Number of legend columns.
    frameon : bool, optional
        Whether to draw a frame box around the legend.
    fontsize : float, optional
        Legend label font size in points.
    handle_kw : Mapping[str, Any], optional
        Optional swatch style dictionary forwarded to each ``LegendEntry``.
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
    **kwargs : Any
        Additional entry-style, legend-frame, or figure-span keyword arguments.

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    entry_kwargs.pop("marker", None)
    entry_kwargs.pop("markers", None)
    entry_kwargs.pop("markersize", None)
    for drop_k in (
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)

    src = values if values is not None else sizes
    if src is None:
        if vmin is not None or vmax is not None:
            lo_v = float(vmin) if vmin is not None else 0.0
            hi_v = float(vmax) if vmax is not None else 1.0
            size_vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12)
                for v in np.linspace(lo_v, hi_v, max(2, int(n)))
            ]
        elif smin is not None or smax is not None:
            lo_s = float(smin) if smin is not None else 16.0
            hi_s = float(smax) if smax is not None else 144.0
            size_vals = [
                0.0 if abs(float(v)) < 1e-12 else round(float(v), 12)
                for v in np.linspace(lo_s, hi_s, max(2, int(n)))
            ]
        else:
            raise ValueError("sizelegend() requires `sizes`/`values` or `vmin`/`vmax`")
    else:
        size_vals = [float(s) for s in np.asarray(src, dtype=np.float64).ravel()]

    has_size_mapping = smin is not None or smax is not None
    for s in size_vals:
        if not math.isfinite(s) or (not has_size_mapping and s < 0.0):
            raise ValueError(f"sizelegend sizes must be finite and >= 0, got {s!r}")

    if labels is not None:
        lbl_list = [str(lbl) for lbl in labels]
        if len(lbl_list) != len(size_vals):
            raise ValueError(
                f"labels length ({len(lbl_list)}) does not match sizes length ({len(size_vals)})"
            )
    else:
        lbl_list = [_format_numeric_value(s, fmt) for s in size_vals]

    if has_size_mapping and size_vals:
        v_lo = float(vmin) if vmin is not None else min(size_vals)
        v_hi = float(vmax) if vmax is not None else max(size_vals)
        s_lo = float(smin) if smin is not None else 16.0
        s_hi = float(smax) if smax is not None else 144.0
        eff_sizes = [
            max(
                0.0,
                s_lo
                + ((v - v_lo) / (v_hi - v_lo) if v_hi > v_lo else 0.5) * (s_hi - s_lo),
            )
            for v in size_vals
        ]
    else:
        eff_sizes = [max(0.0, v) for v in size_vals]

    if scale is not None:
        sc = float(scale)
        eff_sizes = [max(0.0, s * sc) for s in eff_sizes]

    markersizes = [math.sqrt(s) if area else s for s in eff_sizes]

    hex_color = _color_to_hex(color)
    resolved_marker = _MARKER_ALIASES.get(marker, marker)

    entries = [
        LegendEntry(
            label=lbl,
            color=hex_color,
            kind="marker",
            marker=resolved_marker,
            markersize=ms,
            **entry_kwargs,
        )
        for ms, lbl in zip(markersizes, lbl_list)
    ]
    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


def geolegend(
    target: Axes | Figure,
    entries_or_labels: Sequence[LegendEntry | Mapping[str, Any] | tuple[str, Any] | str]
    | Mapping[str, Any],
    colors: Sequence[Any] | str | Cycle | Colormap | None = None,
    *,
    labels: Sequence[str] | None = None,
    hatches: Sequence[str | None] | str | None = None,
    facecolor: Any = None,
    country_reso: str = "110m",
    country_territories: bool = False,
    country_proj: Any = None,
    handlesize: float | None = None,
    handle_kw: Mapping[str, Any] | None = None,
    add: bool = True,
    loc: str = "ur",
    title: str | None = None,
    ncols: int | None = None,
    frameon: bool | None = None,
    fontsize: float | None = None,
    **kwargs: Any,
) -> Any:
    """Add a geographic or choropleth patch legend supporting facecolors, hatches, and geometry shorthands.

    Parameters
    ----------
    target : Axes or Figure
        Destination ``Axes`` or ``Figure`` receiving the geographic legend.
    entries_or_labels : Sequence[LegendEntry | Mapping | tuple[str, Any] | str] or Mapping[str, Any]
        Category labels, ``LegendEntry`` items, ``(label, color)`` tuples, or a
        ``{label: color_or_style}`` mapping describing map classes.
    colors : Sequence[Any], str, Cycle, Colormap, or None, optional
        Fill color source mapped onto labels when not supplied directly in
        ``entries_or_labels``.
    labels : Sequence[str], optional
        Optional explicit label overrides.
    hatches : Sequence[str | None] or str, optional
        Hatching pattern(s) (for example ``"//"``, ``"\\\\"``, ``".."``) applied
        across patch swatches.
    facecolor : Any, optional
        Default fallback patch fill color when ``colors`` is omitted.
    country_reso : str, default: "110m"
        Natural Earth resolution string (``"110m"``, ``"50m"``, ``"10m"``) used
        when resolving country-silhouette legend handles.
    country_territories : bool, default: False
        Whether to include overseas territories when resolving country handles.
    country_proj : Any, optional
        Optional geographic projection applied to country silhouette swatches.
    handlesize : float, optional
        Optional custom handle box size in points.
    handle_kw : Mapping[str, Any], optional
        Optional swatch style dictionary forwarded to each ``LegendEntry``.
    add : bool, default: True
        If ``True``, attach the legend to ``target``; if ``False``, return
        ``(entries, labels)`` without mutating ``target``.
    loc : str, default: "ur"
        Legend location code.
    title : str, optional
        Optional legend title.
    ncols : int, optional
        Number of legend columns.
    frameon : bool, optional
        Whether to draw a frame box around the legend.
    fontsize : float, optional
        Legend label font size in points.
    **kwargs : Any
        Additional entry-style, legend-frame, or figure-span keyword arguments.

    Returns
    -------
    Any
        Legend proxy handle when ``add=True``, or ``(entries, labels)`` when
        ``add=False``.
    """
    merged_kw = dict(handle_kw) if handle_kw is not None else {}
    merged_kw.update(kwargs)
    span_kwargs, entry_kwargs, legend_kwargs = _split_entry_and_legend_kwargs(merged_kw)
    for drop_k in (
        "markers",
        "fill",
        "joinstyle",
        "markeredgecolor",
        "mec",
        "markeredgewidth",
        "mew",
        "markerfacecolor",
        "mfc",
    ):
        entry_kwargs.pop(drop_k, None)
    _, _, axes_id, _, _, _, _ = _resolve_target(target, span_kwargs)

    # Note: legend_kwargs["facecolor"] is for the legend box only when not passed for patches;
    # in geolegend, `facecolor=` is a patch entry style (e.g. `facecolor="none"`).
    eff_patch_fc = _color_to_hex(facecolor) if facecolor is not None else None

    def _resolve_hatch(idx: int) -> str | None:
        if hatches is None:
            return entry_kwargs.get("hatch")
        if isinstance(hatches, str):
            return hatches
        hatch_seq = list(hatches)
        if not hatch_seq:
            return entry_kwargs.get("hatch")
        return hatch_seq[idx % len(hatch_seq)]

    def _resolve_geo_spec(spec_val: Any) -> None:
        if isinstance(spec_val, str) and spec_val.strip().lower().startswith(
            "country:"
        ):
            code = spec_val.split(":", 1)[1].strip()
            _active_country_resolver()(code)

    if isinstance(entries_or_labels, Mapping):
        items = list(entries_or_labels.items())
        override_colors = (
            _resolve_colors_for_count(colors, len(items), target, axes_id=axes_id)
            if colors is not None
            else None
        )
        entries: list[LegendEntry] = []
        for i, (label, val) in enumerate(items):
            if isinstance(val, Mapping):
                spec = dict(entry_kwargs)
                spec.update(val)
                spec.setdefault("label", str(label))
                spec.setdefault("kind", "patch")
                if override_colors is not None:
                    spec["color"] = override_colors[i]
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(**spec))
            elif _is_geometry_spec(val):
                _resolve_geo_spec(val)
                col = (
                    override_colors[i]
                    if override_colors is not None
                    else (eff_patch_fc or "none")
                )
                spec = dict(entry_kwargs)
                spec.setdefault("hatch", _resolve_hatch(i))
                entries.append(
                    LegendEntry(label=str(label), color=col, kind="patch", **spec)
                )
            else:
                col = (
                    override_colors[i]
                    if override_colors is not None
                    else _color_to_hex(val)
                )
                spec = dict(entry_kwargs)
                spec.setdefault("hatch", _resolve_hatch(i))
                entries.append(
                    LegendEntry(label=str(label), color=col, kind="patch", **spec)
                )
    else:
        raw_items = list(entries_or_labels)
        are_structured = any(
            isinstance(x, (LegendEntry, Mapping, tuple)) for x in raw_items
        )
        if are_structured:
            override_colors = (
                _resolve_colors_for_count(
                    colors, len(raw_items), target, axes_id=axes_id
                )
                if colors is not None
                else None
            )
            entries = []
            for i, raw_item in enumerate(raw_items):
                if (
                    isinstance(raw_item, tuple)
                    and len(raw_item) in (2, 3)
                    and _is_geometry_spec(raw_item[1])
                ):
                    lbl = str(raw_item[0])
                    _resolve_geo_spec(raw_item[1])
                    col = (
                        override_colors[i]
                        if override_colors is not None
                        else (eff_patch_fc or "none")
                    )
                    spec = dict(entry_kwargs)
                    spec.setdefault("hatch", _resolve_hatch(i))
                    entries.append(
                        LegendEntry(label=lbl, color=col, kind="patch", **spec)
                    )
                    continue
                e = _coerce_entry(raw_item, default_kind="patch")
                entries.append(
                    LegendEntry(
                        label=e.label,
                        color=override_colors[i]
                        if override_colors is not None
                        else e.color,
                        kind=e.kind,
                        linestyle=e.linestyle,
                        linewidth=e.linewidth,
                        marker=e.marker,
                        markersize=e.markersize,
                        alpha=e.alpha
                        if "alpha" not in entry_kwargs
                        else entry_kwargs["alpha"],
                        edgecolor=e.edgecolor
                        if e.edgecolor is not None
                        else entry_kwargs.get("edgecolor"),
                        hatch=e.hatch if e.hatch is not None else _resolve_hatch(i),
                    )
                )
        elif raw_items and all(_is_geometry_spec(x) for x in raw_items):
            for x in raw_items:
                _resolve_geo_spec(x)
            lbls = (
                [str(l) for l in labels]
                if labels is not None
                else [str(x) for x in raw_items]
            )
            resolved_colors = (
                _resolve_colors_for_count(colors, len(lbls), target, axes_id=axes_id)
                if colors is not None
                else [eff_patch_fc or "none"] * len(lbls)
            )
            entries = []
            for i, (lbl, col) in enumerate(zip(lbls, resolved_colors)):
                spec = dict(entry_kwargs)
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(label=lbl, color=col, kind="patch", **spec))
        else:
            label_list = [str(lbl) for lbl in raw_items]
            resolved_colors = _resolve_colors_for_count(
                colors, len(label_list), target, axes_id=axes_id
            )
            entries = []
            for i, (lbl, col) in enumerate(zip(label_list, resolved_colors)):
                spec = dict(entry_kwargs)
                if spec.get("hatch") is None:
                    spec["hatch"] = _resolve_hatch(i)
                entries.append(LegendEntry(label=lbl, color=col, kind="patch", **spec))

    return entrylegend(
        target,
        entries,
        loc=loc,
        title=title,
        ncols=ncols,
        frameon=frameon,
        fontsize=fontsize,
        add=add,
        **span_kwargs,
        **legend_kwargs,
    )


# ----------------------------------------------------------------------
# Handle & Series Extraction Helpers (shared by Figure.legend & Axes.legend)
# ----------------------------------------------------------------------

_RUST_LINESTYLE_MAP: dict[str, str] = {
    "solid": "-",
    "dashed": "--",
    "dotted": ":",
    "dashdot": "-.",
    "dash_dot": "-.",
}

_RUST_MARKER_MAP: dict[str, str] = {
    "circle": "o",
    "square": "s",
    "triangleup": "^",
    "triangle_up": "^",
    "triangledown": "v",
    "triangle_down": "v",
    "triangleright": ">",
    "triangle_right": ">",
    "triangleleft": "<",
    "triangle_left": "<",
    "diamond": "D",
    "plus": "+",
    "plusfilled": "P",
    "plus_filled": "P",
    "cross": "x",
    "xfilled": "X",
    "x_filled": "X",
    "star": "*",
    "pentagon": "p",
    "hexagon": "h",
    "octagon": "8",
    "point": ".",
    "pixel": ",",
    "tridown": "1",
    "tri_down": "1",
    "triup": "2",
    "tri_up": "2",
    "trileft": "3",
    "tri_left": "3",
    "triright": "4",
    "tri_right": "4",
    "halfcircleleft": "half",
    "half_circle_left": "half",
    "hline": "_",
    "h_line": "_",
    "vline": "|",
    "v_line": "|",
}


def _rgba_dict_to_hex(col: Any) -> str | None:
    """Convert a Rust `Color` JSON dict `{r, g, b, a}` or color string to hex."""
    if col is None:
        return None
    if isinstance(col, str):
        return col
    if isinstance(col, Mapping) and {"r", "g", "b"}.issubset(col):
        a = float(col.get("a", 1.0))
        return rgba_to_hex(
            (float(col["r"]), float(col["g"]), float(col["b"]), a),
            include_alpha=(a < 0.999),
        )
    return None


def _coerce_handle_color(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        return val
    if isinstance(val, Mapping) and {"r", "g", "b"}.issubset(val):
        return _rgba_dict_to_hex(val)
    if isinstance(val, np.ndarray):
        if val.ndim == 2 and val.shape[0] > 0:
            val = val[0]
        if val.ndim == 1 and val.size in (3, 4):
            vals = tuple(float(x) for x in val)
            return rgba_to_hex(vals, include_alpha=(len(vals) == 4 and vals[3] < 0.999))
        return None
    if isinstance(val, (tuple, list)):
        if len(val) in (3, 4) and all(
            isinstance(v, (int, float, np.number)) and not isinstance(v, bool)
            for v in val
        ):
            vals = tuple(float(x) for x in val)
            return rgba_to_hex(vals, include_alpha=(len(vals) == 4 and vals[3] < 0.999))
        if len(val) > 0:
            return _coerce_handle_color(val[0])
    return None


def _extract_mappable_color(
    cmap_name: Any,
    custom_cmaps: Mapping[str, Any] | None = None,
) -> str:
    """Extract a representative legend swatch hex color for a colormap or monochrome contour cmap."""
    if isinstance(cmap_name, str) and cmap_name:
        if cmap_name.startswith("__mono_dash_") or cmap_name.startswith(
            "__mono_solid_"
        ):
            raw_hex = cmap_name.rsplit("_", 1)[-1]
            if len(raw_hex) in (6, 8):
                return f"#{raw_hex}"
        if custom_cmaps and cmap_name in custom_cmaps:
            lut = custom_cmaps[cmap_name]
            if isinstance(lut, Sequence) and len(lut) > 0:
                mid = lut[len(lut) // 2]
                if isinstance(mid, Sequence) and len(mid) >= 3:
                    r, g, b = (
                        float(mid[0]) / 255.0,
                        float(mid[1]) / 255.0,
                        float(mid[2]) / 255.0,
                    )
                    a = float(mid[3]) / 255.0 if len(mid) >= 4 else 1.0
                    return rgba_to_hex((r, g, b, a), include_alpha=(a < 0.999))
        try:
            return Colormap(cmap_name).sample(0.5)
        except Exception:
            pass
    return "#1f77b4"


_HATCH_NAME_TO_SYMBOL = {
    "slash": "/",
    "backslash": "\\",
    "cross": "x",
    "plus": "+",
    "horizontal": "-",
    "vertical": "|",
    "dots": ".",
}


def _patch_variant_to_entry(
    pat: Any,
    custom_cmaps: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Convert a serialized labeled `PatchSpec` (`HSpan`/`VSpan`/`HLine`/`VLine`) into a
    legend entry dict exactly like the native `PatchSpec::legend_entry`: the swatch uses the
    patch's base color (the artist `alpha` is not folded in) and its hatch symbol."""
    if not isinstance(pat, Mapping) or len(pat) != 1:
        return None
    pvar, pinner = next(iter(pat.items()))
    if not isinstance(pinner, Mapping):
        return None
    if pvar in ("HSpan", "VSpan"):
        keep = ("label", "color", "edgecolor", "hatch")
        variant = "FillBetween"
    elif pvar in ("HLine", "VLine"):
        keep = ("label", "color", "linewidth", "linestyle")
        variant = "Line"
    else:
        return None
    return _series_variant_to_entry(
        {variant: {k: pinner[k] for k in keep if k in pinner}},
        custom_cmaps=custom_cmaps,
    )


def _series_variant_to_entry(
    ser: Any,
    custom_cmaps: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Convert a serialized Rust `SeriesSpec` dict into a legend entry dict."""
    if not isinstance(ser, Mapping) or len(ser) != 1:
        return None
    variant, inner = next(iter(ser.items()))
    if not isinstance(inner, Mapping):
        return None
    vlow = str(variant).strip().lower()
    entry: dict[str, Any] = {}

    if vlow == "contour":
        is_filled = bool(inner.get("filled", False))
        entry["kind"] = "patch" if is_filled else "line"
        entry["color"] = _extract_mappable_color(inner.get("colormap"), custom_cmaps)
        if not is_filled and inner.get("linewidth") is not None:
            entry["linewidth"] = float(inner["linewidth"])
    elif vlow in ("quadmesh", "image", "heatmap"):
        entry["kind"] = "patch"
        entry["color"] = _extract_mappable_color(inner.get("colormap"), custom_cmaps)
    elif vlow in ("fillbetween", "bar", "histogram", "boxplot", "violinplot"):
        entry["kind"] = "patch"
        col = _rgba_dict_to_hex(inner.get("color"))
        if col is not None:
            entry["color"] = col
    elif vlow == "scatter":
        entry["kind"] = "marker"
        col = _rgba_dict_to_hex(inner.get("color"))
        if col is not None:
            entry["color"] = col
    else:
        entry["kind"] = "line"
        col = _rgba_dict_to_hex(inner.get("color"))
        if col is not None:
            entry["color"] = col

    lbl = inner.get("label")
    if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
        entry["label"] = str(lbl)
    if inner.get("linewidth") is not None and entry["kind"] == "line":
        entry["linewidth"] = float(inner["linewidth"])
    ls = inner.get("linestyle")
    if isinstance(ls, str):
        mapped_ls = _RUST_LINESTYLE_MAP.get(ls.strip().lower())
        if mapped_ls is not None:
            entry["linestyle"] = mapped_ls
    mk = inner.get("marker")
    if isinstance(mk, str) and mk.strip().lower() != "none":
        entry["marker"] = _RUST_MARKER_MAP.get(mk.strip().lower(), mk)
    if inner.get("markersize") is not None:
        entry["markersize"] = float(inner["markersize"])
    ec = _rgba_dict_to_hex(inner.get("edgecolor"))
    if ec is None:
        ec = _rgba_dict_to_hex(inner.get("markeredgecolor"))
    if ec is not None:
        entry["edgecolor"] = ec
    mfc = _rgba_dict_to_hex(inner.get("markerfacecolor"))
    if mfc is not None:
        entry["markerfacecolor"] = mfc
    if inner.get("markeredgewidth") is not None:
        entry["markeredgewidth"] = float(inner["markeredgewidth"])
    ht = inner.get("hatch")
    if isinstance(ht, str) and ht and ht.strip().lower() != "none":
        # Serialized specs carry `HatchPattern` variant names ("Cross"); entry dicts use
        # Matplotlib hatch symbols ("x").
        entry["hatch"] = _HATCH_NAME_TO_SYMBOL.get(ht.strip().lower(), ht)
    al = inner.get("alpha")
    if isinstance(al, (int, float, np.number)):
        entry["alpha"] = float(al)
    return entry


def _resolve_artist_handle_from_spec(
    h: Any,
    figure_spec_cache: dict[str, Any],
) -> dict[str, Any]:
    """Recover resolved Rust cycle color and style for an `_ArtistHandle` whose `color` is `None`."""
    by_handle = figure_spec_cache.setdefault("by_handle", {})
    hid = id(h)
    if hid in by_handle:
        return dict(by_handle[hid])

    ax = getattr(h, "_ax", None)
    handle = getattr(ax, "_handle", None) if ax is not None else None
    ax_id = getattr(ax, "_id", None) if ax is not None else None
    if (
        handle is None
        or ax_id is None
        or not (hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json"))
    ):
        return {}

    docs_cache = figure_spec_cache.setdefault("docs", {})
    handle_key = id(handle)
    spec_doc = docs_cache.get(handle_key)
    if spec_doc is None:
        try:
            raw_json = (
                handle.spec_meta_json()
                if hasattr(handle, "spec_meta_json")
                else handle.to_json()
            )
            spec_doc = json.loads(raw_json)
        except Exception:
            spec_doc = {}
        docs_cache[handle_key] = spec_doc

    ax_cache = figure_spec_cache.setdefault("ax_series", {})
    ax_key = (handle_key, int(ax_id))
    series_entries = ax_cache.get(ax_key)
    if series_entries is None:
        ax_spec = _find_axes_spec_by_id(spec_doc, int(ax_id))
        custom_cmaps = (
            spec_doc.get("custom_colormaps") if isinstance(spec_doc, Mapping) else None
        )
        series_entries = []
        if isinstance(ax_spec, Mapping):
            for ser in ax_spec.get("series", ()):
                ent = _series_variant_to_entry(ser, custom_cmaps=custom_cmaps)
                if ent is not None:
                    series_entries.append(ent)
        ax_cache[ax_key] = series_entries

    if not series_entries:
        return {}

    used_series = figure_spec_cache.setdefault("used_series", set())
    h_kind = getattr(h, "kind", None)
    h_lbl = getattr(h, "label", None)
    if h_lbl is not None:
        h_lbl = str(h_lbl)
        if not h_lbl or h_lbl.startswith("_"):
            h_lbl = None

    chosen_idx: int | None = None
    if h_lbl is not None:
        # First pass: unused series with exact (label, kind) match
        for idx, ent in enumerate(series_entries):
            if (
                (ax_key, idx) not in used_series
                and ent.get("label") == h_lbl
                and (h_kind is None or ent.get("kind") == h_kind)
            ):
                chosen_idx = idx
                break
        # Second pass: unused series with matching label
        if chosen_idx is None:
            for idx, ent in enumerate(series_entries):
                if (ax_key, idx) not in used_series and ent.get("label") == h_lbl:
                    chosen_idx = idx
                    break
        # Third pass: any series with matching label (even if previously used)
        if chosen_idx is None:
            for idx, ent in enumerate(series_entries):
                if ent.get("label") == h_lbl:
                    chosen_idx = idx
                    break
    else:
        # Unlabeled handle: match next unused series of same kind (e.g. fill_between / line / bar)
        for idx, ent in enumerate(series_entries):
            if (ax_key, idx) not in used_series and (
                h_kind is None or ent.get("kind") == h_kind
            ):
                chosen_idx = idx
                break
        if chosen_idx is None:
            for idx, ent in enumerate(series_entries):
                if (ax_key, idx) not in used_series:
                    chosen_idx = idx
                    break

    if chosen_idx is None:
        return {}

    used_series.add((ax_key, chosen_idx))
    resolved = dict(series_entries[chosen_idx])
    by_handle[hid] = resolved
    return dict(resolved)


def _extract_axes_last_series_entry(
    ax: Any,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cache = figure_spec_cache if figure_spec_cache is not None else {}
    handle = getattr(ax, "_handle", None)
    ax_id = getattr(ax, "_id", None)
    if handle is None or ax_id is None:
        return {"kind": "line"}
    docs_cache = cache.setdefault("docs", {})
    hkey = id(handle)
    spec_doc = docs_cache.get(hkey)
    if spec_doc is None:
        try:
            spec_doc = json.loads(handle.to_json())
        except Exception:
            spec_doc = {}
        docs_cache[hkey] = spec_doc
    ax_spec = _find_axes_spec_by_id(spec_doc, int(ax_id))
    if isinstance(ax_spec, Mapping):
        series_list = ax_spec.get("series") or []
        custom_cmaps = (
            spec_doc.get("custom_colormaps") if isinstance(spec_doc, Mapping) else None
        )
        for ser in reversed(series_list):
            ent = _series_variant_to_entry(ser, custom_cmaps=custom_cmaps)
            if ent is not None:
                return ent
    return {"kind": "line"}


def _is_artist_handle_obj(obj: Any) -> bool:
    return type(obj).__name__ == "_ArtistHandle" and hasattr(obj, "_ax")


class _LegendEntriesList(list):
    """`list` subclass carrying optional centered multi-row metadata for `Figure._emit_legend_from_kw`."""

    def __init__(
        self,
        items: Iterable[dict[str, Any]] = (),
        *,
        auto_center: bool = False,
        multi_row_ncols: int | None = None,
    ) -> None:
        super().__init__(items)
        self._auto_center = bool(auto_center)
        self._multi_row_ncols = (
            int(multi_row_ncols) if multi_row_ncols is not None else None
        )


def _unwrap_single_handle(item: Any) -> Any:
    while isinstance(item, list) and len(item) == 1:
        item = item[0]
    return item


def _flatten_legend_handles(
    handles: Sequence[Any],
) -> tuple[list[Any], bool, int | None]:
    """Flatten nested lists / `_ArtistList`s into handles while preserving composite `tuple`s.

    Returns `(flat_handles, had_multi_row_sublists, max_row_len)`.
    """
    out: list[Any] = []
    had_multi_sublist = False
    max_row_len: int | None = None

    def _visit(item: Any) -> None:
        nonlocal had_multi_sublist
        if item is None or isinstance(item, np.ndarray):
            return
        if isinstance(item, list):
            if len(item) > 1:
                had_multi_sublist = True
            for sub in item:
                _visit(sub)
            return
        if isinstance(item, tuple):
            # A hist() return tuple `(counts_ndarray, bins_ndarray, patches)` contains ndarrays;
            # extract its non-ndarray artist elements rather than treating it as a composite swatch.
            if any(isinstance(sub, np.ndarray) for sub in item):
                for sub in item:
                    if not isinstance(sub, np.ndarray):
                        _visit(sub)
                return
            out.append(item)
            return
        out.append(item)

    if isinstance(handles, tuple) and any(
        isinstance(sub, np.ndarray) for sub in handles
    ):
        _visit(handles)
    else:
        row_lens: list[int] = []
        for item in handles:
            before = len(out)
            _visit(item)
            added = len(out) - before
            if added > 0:
                row_lens.append(added)
        if had_multi_sublist and len(row_lens) >= 2:
            max_row_len = max(row_lens)
    return out, had_multi_sublist, max_row_len


def _handle_to_entry_dict(
    h: Any,
    *,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert any artist handle, tuple of handles, Mappable, Axes, or LegendEntry to a Rust entry dict."""
    cache = figure_spec_cache if figure_spec_cache is not None else {}
    h = _unwrap_single_handle(h)

    if isinstance(h, tuple):
        flat_subs: list[Any] = []
        for sub in h:
            if sub is None or isinstance(sub, np.ndarray):
                continue
            if isinstance(sub, list):
                for inner in sub:
                    if inner is not None and not isinstance(inner, np.ndarray):
                        flat_subs.append(inner)
            else:
                flat_subs.append(sub)
        sub_entries = [
            _handle_to_entry_dict(sub, figure_spec_cache=cache) for sub in flat_subs
        ]
        if not sub_entries:
            return {"kind": "line"}
        primary = dict(sub_entries[0])
        if not primary.get("label"):
            for sub_d in sub_entries[1:]:
                if sub_d.get("label"):
                    primary["label"] = sub_d["label"]
                    break
        primary["kind"] = "tuple"
        primary["swatches"] = sub_entries
        primary["tuple_entries"] = sub_entries
        return primary

    if hasattr(h, "to_dict") and callable(h.to_dict):
        return dict(h.to_dict())
    if isinstance(h, Mapping):
        return dict(h)
    if type(h).__name__ == "Mappable" or (
        hasattr(h, "colormap") and hasattr(h, "vmin") and hasattr(h, "vmax")
    ):
        col = _extract_mappable_color(getattr(h, "colormap", None))
        d: dict[str, Any] = {"color": col, "kind": "patch"}
        lbl = getattr(h, "label", None)
        if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
            d["label"] = str(lbl)
        return d
    if hasattr(h, "_handle") and hasattr(h, "_id") and hasattr(h, "plot"):
        return _extract_axes_last_series_entry(h, figure_spec_cache=cache)

    d = {}
    is_mp_artist = _is_artist_handle_obj(h)
    spec_fallback: dict[str, Any] = {}
    if is_mp_artist:
        spec_fallback = _resolve_artist_handle_from_spec(h, cache)

    kind_val = getattr(h, "kind", None)
    if isinstance(kind_val, str):
        d["kind"] = kind_val
    elif "kind" in spec_fallback:
        d["kind"] = spec_fallback["kind"]

    # Prefer explicit h.color; for Plotato _ArtistHandle with color=None, recover the real
    # Rust cycle color from FigureSpec BEFORE falling back to get_color() (which defaults to C0).
    col = _coerce_handle_color(getattr(h, "color", None))
    if col is None and "color" in spec_fallback:
        col = spec_fallback["color"]
    if (
        col is None
        and not is_mp_artist
        and hasattr(h, "get_color")
        and callable(h.get_color)
    ):
        col = _coerce_handle_color(h.get_color())
    if (
        col is None
        and not is_mp_artist
        and hasattr(h, "get_facecolor")
        and callable(h.get_facecolor)
    ):
        col = _coerce_handle_color(h.get_facecolor())
        d.setdefault("kind", "patch")
    if (
        col is None
        and is_mp_artist
        and hasattr(h, "get_color")
        and callable(h.get_color)
    ):
        col = _coerce_handle_color(h.get_color())
    if col is not None:
        d["color"] = col

    ec = _coerce_handle_color(getattr(h, "edgecolor", None))
    if ec is None and "edgecolor" in spec_fallback:
        ec = spec_fallback["edgecolor"]
    if ec is None and hasattr(h, "get_edgecolor") and callable(h.get_edgecolor):
        ec = _coerce_handle_color(h.get_edgecolor())
    if ec is None:
        ec = _coerce_handle_color(getattr(h, "markeredgecolor", None))
    if (
        ec is None
        and hasattr(h, "get_markeredgecolor")
        and callable(h.get_markeredgecolor)
    ):
        ec = _coerce_handle_color(h.get_markeredgecolor())
    if ec is not None:
        d["edgecolor"] = ec

    mfc = _coerce_handle_color(getattr(h, "markerfacecolor", None))
    if mfc is None and "markerfacecolor" in spec_fallback:
        mfc = spec_fallback["markerfacecolor"]
    if (
        mfc is None
        and hasattr(h, "get_markerfacecolor")
        and callable(h.get_markerfacecolor)
    ):
        mfc = _coerce_handle_color(h.get_markerfacecolor())
    if mfc is not None:
        d["markerfacecolor"] = mfc
        if "edgecolor" not in d and "color" in d:
            d["edgecolor"] = d["color"]

    mew = getattr(h, "markeredgewidth", None)
    if mew is None and "markeredgewidth" in spec_fallback:
        mew = spec_fallback["markeredgewidth"]
    if (
        mew is None
        and hasattr(h, "get_markeredgewidth")
        and callable(h.get_markeredgewidth)
    ):
        mew = h.get_markeredgewidth()
    if isinstance(mew, (int, float, np.number)):
        d["markeredgewidth"] = float(mew)

    ls = getattr(h, "linestyle", None)
    if ls is None and "linestyle" in spec_fallback:
        ls = spec_fallback["linestyle"]
    if ls is None and hasattr(h, "get_linestyle") and callable(h.get_linestyle):
        ls = h.get_linestyle()
    if isinstance(ls, str) and ls.lower() != "none":
        d["linestyle"] = ls

    lw = getattr(h, "linewidth", None)
    if lw is None and "linewidth" in spec_fallback:
        lw = spec_fallback["linewidth"]
    if lw is None and hasattr(h, "get_linewidth") and callable(h.get_linewidth):
        lw = h.get_linewidth()
    if isinstance(lw, (int, float, np.number)):
        d["linewidth"] = float(lw)

    mk = getattr(h, "marker", None)
    if mk is None and "marker" in spec_fallback:
        mk = spec_fallback["marker"]
    if mk is None and hasattr(h, "get_marker") and callable(h.get_marker):
        mk = h.get_marker()
    if isinstance(mk, str) and mk.lower() != "none":
        d["marker"] = mk

    ms = getattr(h, "markersize", None)
    if ms is None and "markersize" in spec_fallback:
        ms = spec_fallback["markersize"]
    if ms is None and hasattr(h, "get_markersize") and callable(h.get_markersize):
        ms = h.get_markersize()
    if isinstance(ms, (int, float, np.number)):
        d["markersize"] = float(ms)

    ht = getattr(h, "hatch", None)
    if ht is None and "hatch" in spec_fallback:
        ht = spec_fallback["hatch"]
    if ht is None and hasattr(h, "get_hatch") and callable(h.get_hatch):
        ht = h.get_hatch()
    if isinstance(ht, str) and ht:
        d["hatch"] = ht

    al = getattr(h, "alpha", None)
    if al is None and "alpha" in spec_fallback:
        al = spec_fallback["alpha"]
    if al is None and hasattr(h, "get_alpha") and callable(h.get_alpha):
        al = h.get_alpha()
    if isinstance(al, (int, float, np.number)):
        d["alpha"] = float(al)

    lbl = getattr(h, "label", None)
    if (
        lbl is None or not str(lbl) or str(lbl).startswith("_")
    ) and "label" in spec_fallback:
        lbl = spec_fallback["label"]
    if (
        (lbl is None or not str(lbl) or str(lbl).startswith("_"))
        and hasattr(h, "get_label")
        and callable(h.get_label)
    ):
        lbl = h.get_label()
    if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
        d["label"] = str(lbl)

    if "kind" not in d and "marker" in d and "linestyle" not in d:
        d["kind"] = "marker"
    return d


def _build_legend_entries(
    handles: Sequence[Any] | None = None,
    labels: Sequence[Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Build Rust-compatible legend entry dicts from handles and/or labels without leaking object reprs."""
    if handles is None and labels is None:
        return None
    cache: dict[str, Any] = {}
    entries: list[dict[str, Any]] = []
    auto_center = False
    multi_row_ncols: int | None = None

    if handles is not None and labels is not None:
        raw_handles = (
            list(handles)
            if not isinstance(handles, tuple)
            or not any(isinstance(sub, np.ndarray) for sub in handles)
            else _flatten_legend_handles(handles)[0]
        )
        raw_labels = list(labels)
        if len(raw_handles) == len(raw_labels):
            paired_handles = [_unwrap_single_handle(h) for h in raw_handles]
        else:
            paired_handles, had_multi, max_row = _flatten_legend_handles(raw_handles)
            if had_multi and max_row is not None:
                auto_center = True
                multi_row_ncols = max_row
        for idx, (h, lbl) in enumerate(zip(paired_handles, raw_labels)):
            if h is None or isinstance(h, np.ndarray):
                continue
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if lbl is not None:
                d["label"] = str(lbl)
            elif not d.get("label"):
                d["label"] = f"Series {idx + 1}"
            entries.append(d)
    elif handles is not None:
        flat_handles, had_multi, max_row = _flatten_legend_handles(handles)
        if had_multi and max_row is not None:
            auto_center = True
            multi_row_ncols = max_row
        for idx, h in enumerate(flat_handles):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if not d.get("label"):
                if isinstance(h, (str, int, float, np.number)) and not isinstance(
                    h, bool
                ):
                    d["label"] = str(h)
                else:
                    d["label"] = f"Series {idx + 1}"
            entries.append(d)
    elif labels is not None:
        for idx, lbl in enumerate(labels):
            if lbl is None or isinstance(lbl, np.ndarray):
                continue
            if hasattr(lbl, "to_dict") and callable(lbl.to_dict):
                entries.append(dict(lbl.to_dict()))
            elif isinstance(lbl, Mapping):
                entries.append(dict(lbl))
            elif isinstance(lbl, (str, int, float, np.number)) and not isinstance(
                lbl, bool
            ):
                entries.append({"label": str(lbl)})
            else:
                # Defensive: if an artist handle or list was accidentally passed in `labels`,
                # extract its entry cleanly instead of str(lbl) repr.
                for sub_h in _flatten_legend_handles([lbl])[0]:
                    d = _handle_to_entry_dict(sub_h, figure_spec_cache=cache)
                    if not d.get("label"):
                        d["label"] = f"Series {idx + 1}"
                    entries.append(d)
    if auto_center:
        return _LegendEntriesList(
            entries,
            auto_center=True,
            multi_row_ncols=multi_row_ncols,
        )
    return entries


__all__ = [
    "LegendEntry",
    "entrylegend",
    "catlegend",
    "numlegend",
    "sizelegend",
    "geolegend",
]
