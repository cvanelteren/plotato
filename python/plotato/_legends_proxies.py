"""Legend reference and matplotlib-compatible proxy objects."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast

from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost
    from .figure import Figure

from ._bridge import FigureBridge, figure_bridge
from ._legends_entries import LegendEntry
from ._legends_registry import (
    _VALID_KINDS,
    _empty_text_colors,
    _entry_tokens,
    _labelcolor_item_colors,
    _legend_seq_map,
    _LegendTextProxy,
    _next_legend_seq,
    _set_item_color,
    _token_generation,
)
from .colors import parse_color_rgba

_LOGGER = logging.getLogger("plotato")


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
        self._flushed_eids: dict[object, int] | None = None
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
                except (AttributeError, TypeError) as _exc:
                    _LOGGER.debug(
                        "_legends_proxies.__init__: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
            ref = self

            def _on_flush(emitted_idx: int, _slot: dict[str, Any] = slot) -> None:
                if ref._slot is not _slot:
                    return
                try:
                    info = ref._bridge().legend_text_info(guide_index=int(emitted_idx))
                except (
                    AttributeError,
                    KeyError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ) as exc:
                    _LOGGER.debug("Failed to bind emitted legend_id: %s", exc)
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
        """Bind to the legend just added to ``owner`` (ids are strictly monotonic)."""
        try:
            after = figure_bridge(owner).last_legend_id()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query last_legend_id after legend add: %s", exc)
            after = None
        new_id = (
            after
            if after is not None and (before_id is None or after > before_id)
            else None
        )
        if new_id is not None and figure is not None:
            _legend_seq_map(figure)[int(new_id)] = _next_legend_seq(figure)
        return cls(owner, legend_id=new_id, figure=figure)

    def _bridge(self) -> FigureBridge:
        return figure_bridge(self._owner)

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
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to preview queued legend slot: %s", exc)
            return None

    def info(self) -> dict[str, Any] | None:
        if self.is_queued():
            return self._queued_info()
        if self.legend_id is None:
            return None
        try:
            return self._bridge().legend_text_info(legend_id=self.legend_id)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query legend_text_info: %s", exc)
            return None

    def set_text_color(
        self,
        color: ColorLike | ColorSequence,
        item_index: int | None = None,
        is_title: bool = False,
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
            self._bridge().set_legend_text_color(
                col,
                item_index=item_index,
                is_title=bool(is_title),
                legend_id=self.legend_id,
            )
        )

    def set_entry_color(
        self, key: tuple[Any, ...], color: ColorLike | ColorSequence
    ) -> bool:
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
                self._bridge().set_legend_text_color(
                    col, entry_id=int(val), legend_id=self.legend_id
                )
            )
        if self._flushed_eids is not None:
            eid = self._flushed_eids.get(val)
            if eid is None:
                return False
            return bool(
                self._bridge().set_legend_text_color(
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
            self._bridge(), info, tokens.index(val), col, {"legend_id": self.legend_id}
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
            self._bridge().set_legend_text_color(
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
                removed = bool(self._bridge().remove_legend(self.legend_id))
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to remove legend %s: %s", self.legend_id, exc)
                removed = False
        self._slot = None
        self.legend_id = None
        return removed

    def effective_item_color(self, info: Mapping[str, Any], i: int) -> object:
        tcs = info.get("text_colors") or ()
        c = tcs[i] if i < len(tcs) else None
        return c if c is not None else info.get("label_color")

    def texts(self, proxy_cls: Callable[..., Any] | None = None) -> list[Any] | None:
        info = self.info()
        if info is None:
            return None
        cls = proxy_cls or _LegendTextProxy
        out = []
        queued = self.is_queued()
        tokens = _entry_tokens(info)
        eids = list(info.get("entry_ids") or ())
        for i, lbl in enumerate(info.get("labels") or ()):
            eid = eids[i] if i < len(eids) else None
            key = (
                ("tok", tokens[i], _token_generation(self._figure, tokens[i]))
                if queued or eid is None
                else ("eid", int(eid))
            )

            def _cb(c: str, _key: tuple[object, ...] = key) -> None:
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
            on_color_change=lambda c: (self.set_text_color(c, is_title=True), None)[1],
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
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to query emitted legend_ids: %s", exc)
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


def _queued_slots_for(
    owner: object, fig: Figure | _FigureMixinHost | None
) -> list[tuple[int, Any, Any, Any]]:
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


def _ref_for_slot(
    owner: Any,
    fig: Figure | _FigureMixinHost | None,
    target_key: Any,
    norm_loc: Any,
    slot: Any,
):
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
        except (KeyError, TypeError, ValueError):
            entries.append(LegendEntry(str(lbl)))
    return _LegendProxy(owner, entries, ref=ref, title=info.get("title"))


def _entry_to_mpl_handle(entry: LegendEntry) -> Any:
    try:
        import matplotlib.lines as mlines
        import matplotlib.patches as mpatches
    except ImportError:
        return entry
    try:
        fc_rgba = parse_color_rgba(entry.color) if entry.color else (0.0, 0.0, 0.0, 0.0)
    except (KeyError, TypeError, ValueError):
        fc_rgba = (0.12, 0.47, 0.71, 1.0)
    ec_rgba = "none"
    if entry.edgecolor is not None:
        try:
            ec_rgba = parse_color_rgba(entry.edgecolor)
        except (KeyError, TypeError, ValueError):
            ec_rgba = entry.edgecolor
    if entry.kind in ("patch", "bar"):
        return mpatches.Patch(
            facecolor=fc_rgba,
            edgecolor=ec_rgba,
            linewidth=entry.linewidth if entry.linewidth is not None else 1.0,
            linestyle=cast(Any, entry.linestyle or "-"),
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
        linestyle=cast(
            Any,
            entry.linestyle
            if entry.linestyle is not None
            else ("None" if entry.kind == "marker" else "-"),
        ),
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
        target: object,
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
            setattr(self._target, "_last_legend_ref", None)
            if removed:
                setattr(self._target, "_last_legend_entries", None)
        self._ref = None

    def get_lines(self) -> list[object]:
        return [h for h in self.legend_handles if not hasattr(h, "get_facecolor")]

    def get_patches(self) -> list[object]:
        return [h for h in self.legend_handles if hasattr(h, "get_facecolor")]

    def __getattr__(self, name: str) -> object:
        return getattr(self._target, name)
