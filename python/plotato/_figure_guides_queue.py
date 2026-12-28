"""Guide target resolution and legend/colorbar queue flushing helpers for Plotato Figure."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast

import numpy as np
from ._figure_grid import AxesGrid
from ._figure_helpers import (
    _norm_index,
    _parse_1based_span_range,
    _parse_span_range,
)
from ._axes_helpers import (
    _INSET_COLORBAR_LOCS,
    _normalize_guide_loc,
)
from .axes import Axes
from .colors import parse_color_rgba, resolve_cmap_name
from .legends import (
    _series_variant_to_entry,
)
from .rc import rc

if TYPE_CHECKING:
    from .figure import Figure
from ._figure_guides_proxies import _ColorbarProxy


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FigureGuidesQueueMixin(_MixinBase):
    """Guide target resolution and legend/colorbar queue flushing helpers for Plotato Figure."""

    def _cell_map_by_id(self) -> dict[int, tuple[int, int, int, int]]:
        cell_by_id: dict[int, tuple[int, int, int, int]] = {}
        if self._grid is not None and self._grid._cells is not None:
            for a, cell in zip(self._axes, self._grid._cells):
                cell_by_id[a._id] = cell
        elif len(self._axes) == self._nrows * self._ncols:
            for idx, a in enumerate(self._axes):
                cell_by_id[a._id] = (idx // self._ncols, idx % self._ncols, 1, 1)
        else:
            parsed = json.loads(self._handle.spec_meta_json())
            for ax_spec in parsed.get("axes", []):
                c = ax_spec.get("cell", {})
                cell_by_id[int(ax_spec["id"])] = (
                    int(c.get("row", 0)),
                    int(c.get("col", 0)),
                    int(c.get("rowspan", 1)),
                    int(c.get("colspan", 1)),
                )
        return cell_by_id

    def _resolve_guide_target(
        self,
        span: Any = None,
        row: object = None,
        col: Any = None,
        rows: object = None,
        cols: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        *,
        one_based: bool = False,
    ) -> tuple[str, int | None, int | None, int | None, int | None, int | None]:
        if ax is not None:
            if isinstance(ax, AxesGrid):
                ax_items = ax.flat
            elif isinstance(ax, (Sequence, np.ndarray)) and not isinstance(
                ax, (str, bytes)
            ):
                ax_items = list(ax)
            else:
                ax_id = ax._id if isinstance(ax, Axes) else int(ax)
                return ("axes", ax_id, None, None, None, None)

            if len(ax_items) == 0:
                raise ValueError("ax sequence must not be empty")
            if len(ax_items) == 1:
                first = ax_items[0]
                ax_id = first._id if isinstance(first, Axes) else int(first)
                return ("axes", ax_id, None, None, None, None)

            cell_by_id = self._cell_map_by_id()
            r0 = self._nrows - 1
            r1 = 0
            c0 = self._ncols - 1
            c1 = 0
            for item in ax_items:
                aid = item._id if isinstance(item, Axes) else int(item)
                if aid not in cell_by_id:
                    raise ValueError(
                        f"cannot infer grid span for unknown axes id {aid}"
                    )
                r, c, rs, cs = cell_by_id[aid]
                r0 = min(r0, r)
                r1 = max(r1, r + rs - 1)
                c0 = min(c0, c)
                c1 = max(c1, c + cs - 1)
            return ("span", None, r0, r1, c0, c1)
        if span is not None:
            if isinstance(span, Axes):
                return ("axes", span._id, None, None, None, None)
            if isinstance(span, Sequence) and not isinstance(span, (str, bytes)):
                if len(span) == 4:
                    r0 = _norm_index(int(span[0]), self._nrows)
                    r1 = _norm_index(int(span[1]), self._nrows)
                    c0 = _norm_index(int(span[2]), self._ncols)
                    c1 = _norm_index(int(span[3]), self._ncols)
                    return (
                        "span",
                        None,
                        min(r0, r1),
                        max(r0, r1),
                        min(c0, c1),
                        max(c0, c1),
                    )
                if len(span) == 2:
                    r0, r1 = _parse_span_range(span[0], self._nrows)
                    c0, c1 = _parse_span_range(span[1], self._ncols)
                    return ("span", None, r0, r1, c0, c1)
            raise ValueError(f"invalid span specification: {span!r}")
        if any(v is not None for v in (row, col, rows, cols)):
            span_parser = _parse_1based_span_range if one_based else _parse_span_range
            r0, r1 = span_parser(rows if rows is not None else row, self._nrows)
            c0, c1 = span_parser(cols if cols is not None else col, self._ncols)
            return ("span", None, r0, r1, c0, c1)
        return ("figure", None, None, None, None, None)

    def _emit_legend_from_kw(
        self,
        target_key: tuple[Any, ...],
        leg_kw: dict[str, Any],
    ) -> None:
        target_kind, axes_id, r0, r1, c0, c1 = target_key
        emit_kw = dict(leg_kw)
        raw_entries = emit_kw.get("entries")
        if raw_entries is None:
            auto_ids = emit_kw.get("auto_entries_from_axes_ids")
            if auto_ids is not None:
                cand_ids = [int(i) for i in auto_ids]
            elif target_kind == "axes" and axes_id is not None:
                cand_ids = [int(axes_id)]
            elif target_kind == "span" and None not in (r0, r1, c0, c1):
                cell_by_id = self._cell_map_by_id()
                cand_ids = [
                    a._id
                    for a in self._axes
                    if (
                        r0 <= cell_by_id.get(a._id, (0, 0, 1, 1))[0] <= r1
                        and c0 <= cell_by_id.get(a._id, (0, 0, 1, 1))[1] <= c1
                    )
                ]
            else:
                cand_ids = [a._id for a in self._axes]
            if cand_ids and self._auto_legend_needs_python_collection(cand_ids):
                collected = self._collect_auto_entries_for_axes_ids(cand_ids)
                if collected:
                    emit_kw["entries"] = collected
                    raw_entries = collected
                    emit_kw.pop("auto_entries_from_axes_ids", None)

        if raw_entries is not None:
            if (
                getattr(raw_entries, "_auto_center", False)
                and emit_kw.get("center") is None
            ):
                emit_kw["center"] = True
            multi_ncols = getattr(raw_entries, "_multi_row_ncols", None)
            if multi_ncols is not None and emit_kw.get("ncols") is None:
                emit_kw["ncols"] = int(multi_ncols)
            merged_entries = list(raw_entries)
            emit_kw["entries"] = merged_entries
            self._last_legend_entries = merged_entries
            if target_kind == "axes" and axes_id is not None:
                for ax_obj in self._axes:
                    if ax_obj._id == axes_id:
                        ax_obj._last_legend_entries = merged_entries
                        break

        # UltraPlot outer horizontal legend wrapping: avoid wide single-row overflow
        # or trailing empty columns under `order="F"` when `ncols` is omitted.
        norm_loc = _normalize_guide_loc(emit_kw.get("loc"), "ur")
        if norm_loc in ("t", "b") and emit_kw.get("ncols") is None:
            n_ent = len(emit_kw["entries"]) if emit_kw.get("entries") is not None else 0
            if emit_kw.get("center") is True and n_ent >= 4:
                emit_kw["ncols"] = 3
            elif n_ent > 6:
                emit_kw["ncols"] = 3 if n_ent <= 9 else 4

        self._handle.add_legend(
            target_kind=target_kind,
            axes_id=axes_id,
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
            **emit_kw,
        )

    def _emit_colorbar_from_kw(
        self,
        target_key: tuple[Any, ...],
        cb_kw: dict[str, Any],
    ) -> int | None:
        target_kind, axes_id, r0, r1, c0, c1 = target_key
        self._handle.add_colorbar(
            target_kind=target_kind,
            axes_id=axes_id,
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
            **cb_kw,
        )
        return self._handle.last_colorbar_id()

    def _merge_legend_slot(
        self,
        slot: dict[str, Any],
        leg_kw: dict[str, Any],
        auto_axes_id: int | None,
    ) -> None:
        new_entries = leg_kw.get("entries")
        if new_entries is not None:
            for ent in new_entries:
                if isinstance(ent, dict) and ent.get("source") is None:
                    self._legend_entry_token = (
                        getattr(self, "_legend_entry_token", 0) + 1
                    )
                    ent = {**ent, "source": f"q:{self._legend_entry_token}"}
                slot["entries"].append(ent)
        elif leg_kw.get("auto_entries_from_axes_ids") is not None:
            slot["include_auto"] = True
            for aid in leg_kw["auto_entries_from_axes_ids"]:
                if aid not in slot["auto_axes_ids"]:
                    slot["auto_axes_ids"].append(aid)
        else:
            slot["include_auto"] = True
            if auto_axes_id is not None and auto_axes_id not in slot["auto_axes_ids"]:
                slot["auto_axes_ids"].append(auto_axes_id)

        if leg_kw.get("label_color") is not None:
            # A later explicit scalar labelcolor supersedes earlier queued per-entry,
            # sequence or line/marker-mode colors.
            tc = slot.get("text_colors")
            if isinstance(tc, dict):
                tc["label"] = None
                tc["spec"] = None
                tc["items"] = {}
        merged_kw = slot["kw"]
        for k, v in leg_kw.items():
            if k in ("entries", "auto_entries_from_axes_ids"):
                continue
            if v is not None or k not in merged_kw:
                if v is not None:
                    merged_kw[k] = v
                elif k not in merged_kw:
                    merged_kw[k] = v

    def _auto_legend_needs_python_collection(self, axes_ids: Sequence[int]) -> bool:
        """Return True when target axes contain labeled panel/contour/pcolormesh series missed by Rust auto-collect."""
        try:
            return bool(
                self._handle.axes_has_labeled_mappable_or_panel(
                    [int(aid) for aid in axes_ids]
                )
            )
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query axes_has_labeled_mappable_or_panel: %s", exc)
            return False

    def _collect_auto_entries_for_axes_ids(
        self,
        axes_ids: Sequence[int],
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, object]] = []
        id_set = set(int(i) for i in axes_ids)
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "Failed to read spec_meta_json while collecting legend entries: %s", exc
            )
            return collected
        custom_cmaps = (
            spec_doc.get("custom_colormaps") if isinstance(spec_doc, dict) else None
        )

        from .legends import _patch_variant_to_entry

        def _scan_ax(ax_dict: dict[str, Any], force_collect: bool = False) -> None:
            aid = int(ax_dict.get("id", -1))
            active = force_collect or (aid in id_set)
            if active:
                for si, ser in enumerate(ax_dict.get("series", ())):
                    ent = _series_variant_to_entry(ser, custom_cmaps=custom_cmaps)
                    if ent is not None and ent.get("label"):
                        # Same provenance key as the native auto-collection so queued
                        # per-entry text colors follow their series.
                        ent.setdefault("source", f"s:{aid}:{si}")
                        collected.append(ent)
                # Labeled axhspan / axvspan / axhline / axvline patches, exactly like the
                # native `AxesSpec::auto_legend_entries` (series first, then patches).
                for pi, pat in enumerate(ax_dict.get("patches", ())):
                    ent = _patch_variant_to_entry(pat, custom_cmaps=custom_cmaps)
                    if ent is not None and ent.get("label"):
                        ent.setdefault("source", f"p:{aid}:{pi}")
                        collected.append(ent)
            for twin_k in ("twin_x", "twin_y"):
                if isinstance(ax_dict.get(twin_k), dict):
                    _scan_ax(ax_dict[twin_k], force_collect=active)
            # Follow UltraPlot `ax._iter_axes()` order: insets precede panels.
            for ins in ax_dict.get("insets", ()):
                if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                    _scan_ax(ins["axes"], force_collect=active)
            for p in ax_dict.get("panels", ()):
                if isinstance(p, dict) and isinstance(p.get("axes"), dict):
                    _scan_ax(p["axes"], force_collect=active)

        for ax_d in spec_doc.get("axes", ()):
            _scan_ax(ax_d, force_collect=False)
        return collected

    def _flush_legend_slot(
        self,
        target_key: tuple[Any, ...],
        slot: dict[str, Any],
    ) -> None:
        kw = dict(slot["kw"])
        entries = list(slot["entries"])
        auto_ids = list(slot["auto_axes_ids"])
        if entries:
            if slot["include_auto"]:
                target_ids = (
                    auto_ids
                    if auto_ids
                    else (
                        [target_key[1]]
                        if target_key[0] == "axes" and target_key[1] is not None
                        else [a._id for a in self._axes]
                    )
                )
                auto_entries = self._collect_auto_entries_for_axes_ids(target_ids)
                entries = auto_entries + entries
            kw["entries"] = entries
        elif auto_ids and target_key[0] != "axes":
            kw["auto_entries_from_axes_ids"] = auto_ids
        callbacks = slot.get("on_flush")
        text_colors = slot.get("text_colors")
        has_text_colors = bool(text_colors) and any(
            text_colors.get(k) for k in ("label", "title", "spec", "items")
        )
        emitted_idx = (
            len(json.loads(self._handle.spec_meta_json()).get("guides", []))
            if callbacks or has_text_colors
            else None
        )
        self._emit_legend_from_kw(target_key, kw)
        if emitted_idx is not None:
            after_len = len(json.loads(self._handle.spec_meta_json()).get("guides", []))
            if after_len > emitted_idx:
                if has_text_colors:
                    from .legends import _apply_slot_text_colors

                    _apply_slot_text_colors(
                        self._handle, text_colors, {"guide_index": emitted_idx}
                    )
                for cb in callbacks or ():
                    cb(emitted_idx)

    def _handle_legend_queue(
        self,
        target_key: tuple[Any, ...],
        norm_loc: str,
        *,
        queue: bool,
        leg_kw: dict[str, Any],
        auto_axes_id: int | None = None,
    ) -> None:
        qkey = ("legend", target_key, norm_loc)
        if queue:
            slot = self._guide_queue.get(qkey)
            if slot is None:
                slot = {
                    "entries": [],
                    "include_auto": False,
                    "auto_axes_ids": [],
                    "kw": {},
                }
                self._guide_queue[qkey] = slot
            self._merge_legend_slot(slot, leg_kw, auto_axes_id)
            return

        slot = self._guide_queue.pop(qkey, None)
        if slot is not None:
            self._merge_legend_slot(slot, leg_kw, auto_axes_id)
            self._flush_legend_slot(target_key, slot)
        else:
            self._emit_legend_from_kw(target_key, leg_kw)

    def _merge_colorbar_slot(
        self,
        slot: dict[str, Any],
        cb_kw: dict[str, Any],
        *,
        explicit_cmap: bool,
        explicit_vmin: bool,
        explicit_vmax: bool,
    ) -> None:
        cur = slot["kw"]
        if not cur:
            slot["kw"] = dict(cb_kw)
            slot["explicit_vmin"] = explicit_vmin
            slot["explicit_vmax"] = explicit_vmax
            return
        if not explicit_vmin and not slot.get("explicit_vmin"):
            cur["vmin"] = min(float(cur["vmin"]), float(cb_kw["vmin"]))
        elif explicit_vmin:
            cur["vmin"] = float(cb_kw["vmin"])
            slot["explicit_vmin"] = True
        if not explicit_vmax and not slot.get("explicit_vmax"):
            cur["vmax"] = max(float(cur["vmax"]), float(cb_kw["vmax"]))
        elif explicit_vmax:
            cur["vmax"] = float(cb_kw["vmax"])
            slot["explicit_vmax"] = True
        if explicit_cmap and cb_kw.get("colormap") is not None:
            cur["colormap"] = cb_kw["colormap"]
        for k, v in cb_kw.items():
            if k in ("vmin", "vmax", "colormap"):
                continue
            if v is not None:
                cur[k] = v

    def _find_axes_obj(self, axes_id: int) -> Axes | None:
        for ax in self._axes:
            if ax._id == axes_id:
                return ax
            pdict = getattr(ax, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    for pax in plist:
                        if pax._id == axes_id:
                            return pax
        return None

    def _extract_1d_series_for_colorbar(
        self,
        axes_id: int,
    ) -> list[tuple[str, str | None]]:
        """Return `[(hex_color, label_or_None), ...]` for 1D artist series on `axes_id`."""
        try:
            return list(self._handle.axes_1d_series_colors_labels(int(axes_id)))
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to query axes_1d_series_colors_labels: %s", exc)
            return []

    def _register_discrete_colors_cmap(self, colors: Sequence[str]) -> str:
        """Register a crisp 256-entry step LUT colormap for discrete artist colors and return its name."""
        rgba8: list[tuple[int, int, int, int]] = []
        for c in colors:
            r, g, b, a = parse_color_rgba(c)
            rgba8.append(
                (
                    int(round(max(0.0, min(1.0, r)) * 255.0)),
                    int(round(max(0.0, min(1.0, g)) * 255.0)),
                    int(round(max(0.0, min(1.0, b)) * 255.0)),
                    int(round(max(0.0, min(1.0, a)) * 255.0)),
                )
            )
        if not rgba8:
            return resolve_cmap_name(rc["cmap"]) or "Fire"
        n = len(rgba8)
        lut = [rgba8[min(n - 1, (i * n) // 256)] for i in range(256)]
        sig = "_".join(f"{r:02x}{g:02x}{b:02x}" for r, g, b, _ in rgba8[:12])
        name = f"__discrete_artists_{n}_{abs(hash(tuple(rgba8))) % 1000000}_{sig[:32]}"
        self._handle.register_colormap(name, lut)
        return name

    def _handle_colorbar_queue(
        self,
        target_key: tuple[Any, ...],
        norm_loc: str,
        *,
        queue: bool,
        cb_kw: dict[str, Any],
        explicit_cmap: bool,
        explicit_vmin: bool,
        explicit_vmax: bool,
    ) -> tuple[int | None, dict[str, object] | None]:
        # On-the-fly 1D artist colorbars (e.g. `ax.plot(..., colorbar='b')` or `ax.colorbar(hs, ...)`)
        # have no explicit cmap and no 2D mappable on the target axes. Defer & merge repeated calls
        # on the same `(target_key, norm_loc)` so we build a single discrete colorbar from the real
        # 1D series colors and labels at flush time.
        target_kind, axes_id = target_key[0], target_key[1]
        pkey = (target_key, norm_loc)
        if not explicit_cmap and target_kind == "axes" and axes_id is not None:
            ax_obj = self._find_axes_obj(int(axes_id))
            if ax_obj is not None and getattr(ax_obj, "_last_mappable", None) is None:
                series_1d = self._extract_1d_series_for_colorbar(int(axes_id))
                if series_1d:
                    slot = self._pending_1d_colorbars.get(pkey)
                    if slot is None:
                        slot = {
                            "kw": dict(cb_kw),
                            "explicit_vmin": explicit_vmin,
                            "explicit_vmax": explicit_vmax,
                            "explicit_norm": cb_kw.get("norm") is not None,
                        }
                        self._pending_1d_colorbars[pkey] = slot
                    else:
                        cur = slot["kw"]
                        for k, v in cb_kw.items():
                            if k in ("colormap", "vmin", "vmax"):
                                continue
                            if v is not None:
                                cur[k] = v
                        if explicit_vmin:
                            cur["vmin"] = cb_kw["vmin"]
                            slot["explicit_vmin"] = True
                        if explicit_vmax:
                            cur["vmax"] = cb_kw["vmax"]
                            slot["explicit_vmax"] = True
                        if cb_kw.get("norm") is not None:
                            slot["explicit_norm"] = True
                    return (None, slot)

        # Pop and merge any pending 1D colorbar on the same slot so a subsequent 2D mappable
        # (or explicit cmap colorbar) replaces/merges it cleanly instead of emitting duplicates.
        pending_1d = self._pending_1d_colorbars.pop(pkey, None)
        carried_proxies: list[_ColorbarProxy] = []
        merged_cb_kw = dict(cb_kw)
        if pending_1d is not None:
            carried_proxies.extend(pending_1d.get("proxies", ()))
            for k, v in pending_1d["kw"].items():
                if k in (
                    "colormap",
                    "vmin",
                    "vmax",
                    "norm",
                    "extend",
                    "ticks",
                    "locator",
                    "formatter",
                ):
                    continue
                if merged_cb_kw.get(k) is None and v is not None:
                    merged_cb_kw[k] = v

        qkey = ("colorbar", target_key, norm_loc)
        if queue:
            slot = self._guide_queue.get(qkey)
            if slot is None:
                slot = {
                    "kw": {},
                    "explicit_vmin": False,
                    "explicit_vmax": False,
                    "proxies": [],
                }
                self._guide_queue[qkey] = slot
            if carried_proxies:
                slot.setdefault("proxies", []).extend(carried_proxies)
                for p in carried_proxies:
                    p._slot_ref = slot
            self._merge_colorbar_slot(
                slot,
                merged_cb_kw,
                explicit_cmap=explicit_cmap,
                explicit_vmin=explicit_vmin,
                explicit_vmax=explicit_vmax,
            )
            return (None, slot)

        slot = self._guide_queue.pop(qkey, None)
        if slot is not None:
            carried_proxies.extend(slot.get("proxies", ()))
            self._merge_colorbar_slot(
                slot,
                merged_cb_kw,
                explicit_cmap=explicit_cmap,
                explicit_vmin=explicit_vmin,
                explicit_vmax=explicit_vmax,
            )
            cb_id = self._emit_colorbar_from_kw(target_key, slot["kw"])
        else:
            cb_id = self._emit_colorbar_from_kw(target_key, merged_cb_kw)
        for p in carried_proxies:
            p._bind_id(cb_id)
        return (cb_id, None)

    def _make_colorbar_proxy(
        self,
        cb_id: int | None,
        slot_ref: dict[str, Any] | None,
        *,
        host_ax: Any = None,
        fallback: Any = None,
    ) -> _ColorbarProxy:
        proxy = _ColorbarProxy(
            cast("Figure", self),
            cb_id,
            slot_ref=slot_ref,
            host_ax=host_ax,
            fallback=fallback if fallback is not None else self,
        )
        if cb_id is None and slot_ref is not None:
            slot_ref.setdefault("proxies", []).append(proxy)
        return proxy

    def _flush_1d_colorbar_slot(
        self,
        target_key: tuple[Any, ...],
        slot: dict[str, Any],
    ) -> None:
        cb_kw = dict(slot["kw"])
        axes_id = target_key[1]
        if axes_id is not None:
            series_1d = self._extract_1d_series_for_colorbar(int(axes_id))
            if series_1d:
                colors = [c for c, _ in series_1d]
                labels = [lbl for _, lbl in series_1d]
                n = len(colors)
                cb_kw["colormap"] = self._register_discrete_colors_cmap(colors)
                if not slot.get("explicit_norm") and cb_kw.get("norm") is None:
                    edges = [float(i) - 0.5 for i in range(n + 1)]
                    cb_kw["norm"] = {"kind": "boundary", "boundaries": edges}
                    if not slot.get("explicit_vmin"):
                        cb_kw["vmin"] = float(edges[0])
                    if not slot.get("explicit_vmax"):
                        cb_kw["vmax"] = float(edges[-1])
                if (
                    cb_kw.get("ticks") is None
                    and cb_kw.get("formatter") is None
                    and cb_kw.get("locator") is None
                ):
                    if all(lbl is not None for lbl in labels):
                        lbl_strs = [str(lbl) for lbl in labels]
                        cb_kw["ticks"] = [float(i) for i in range(n)]
                        cb_kw["formatter"] = {"kind": "fixed", "labels": lbl_strs}
                    else:
                        is_inset = (
                            str(cb_kw.get("side", "")).strip().lower()
                            in _INSET_COLORBAR_LOCS
                        )
                        if n <= 6:
                            cb_kw["ticks"] = [float(i) for i in range(n)]
                        elif is_inset:
                            step = max(2, int(round(n / 2.0)))
                            cb_kw["ticks"] = [float(i) for i in range(0, n, step)]
                        else:
                            step = 2 if n <= 12 else max(2, n // 5)
                            cb_kw["ticks"] = [float(i) for i in range(0, n, step)]
        cb_id = self._emit_colorbar_from_kw(target_key, cb_kw)
        for p in slot.get("proxies", ()):
            p._bind_id(cb_id)
