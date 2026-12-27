"""Colorbar proxies and figure-level guide placement mixin for Plotato Figure."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._figure_grid import AxesGrid
from ._figure_helpers import (
    _ABC_START_TEMPLATES,
    _VALID_EXTEND,
    _coerce_color_arg,
    _coerce_spacing_pt,
    _format_abc_style,
    _norm_index,
    _parse_1based_span_range,
    _parse_geo_side_flags,
    _parse_span_range,
)
from ._typing import LegendLoc
from .axes import (
    _INSET_COLORBAR_LOCS,
    Axes,
    Mappable,
    _ArtistHandle,
    _coerce_colorbar_length,
    _coerce_colorbar_width_pt,
    _coerce_fontsize_pt,
    _coerce_unit_pt,
    _normalize_guide_loc,
)
from .colors import Colormap, parse_color_rgba, resolve_cmap_name, to_hex
from .legends import (
    LegendEntry,
    _build_legend_entries,
    _handle_to_entry_dict,
    _series_variant_to_entry,
)
from .rc import rc
from .units import units

if TYPE_CHECKING:
    from .figure import Figure


class _ColorbarOutlineProxy:
    """Lightweight Matplotlib-compatible colorbar outline proxy."""

    def set_linewidth(self, lw: float) -> None:
        self._linewidth = float(lw)

    def set_edgecolor(self, color: Any) -> None:
        self._edgecolor = color

    def set_visible(self, v: bool) -> None:
        self._visible = bool(v)


class _ColorbarAxesProxy:
    """Proxy for `cb.ax` routing colorbar tick/label mutations to the backing Rust colorbar."""

    def __init__(self, cb: _ColorbarProxy, host_ax: Any) -> None:
        self._cb = cb
        self._host_ax = host_ax

    def tick_params(
        self, axis: str = "both", which: str = "major", **kwargs: Any
    ) -> _ColorbarAxesProxy:
        which_norm = str(which).strip().lower()
        labelsize = kwargs.get("labelsize")
        if labelsize is not None:
            self._cb._update(tick_label_size=_coerce_fontsize_pt(labelsize))
        length = kwargs.get("length")
        if which_norm in ("minor", "both") and length is not None:
            if float(length) == 0.0:
                self._cb.minorticks_off()
            elif float(length) > 0.0:
                self._cb.minorticks_on()
        return self

    def set_yticks(
        self,
        ticks: Sequence[float],
        labels: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticks(ticks, labels=labels, **kwargs)
        return self

    def set_xticks(
        self,
        ticks: Sequence[float],
        labels: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticks(ticks, labels=labels, **kwargs)
        return self

    def set_yticklabels(
        self, labels: Sequence[Any], **kwargs: Any
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticklabels(labels, **kwargs)
        return self

    def set_xticklabels(
        self, labels: Sequence[Any], **kwargs: Any
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticklabels(labels, **kwargs)
        return self

    def minorticks_off(self) -> _ColorbarAxesProxy:
        self._cb.minorticks_off()
        return self

    def minorticks_on(self) -> _ColorbarAxesProxy:
        self._cb.minorticks_on()
        return self

    def set_ylabel(self, label: str, **kwargs: Any) -> None:
        self._cb.set_label(label, **kwargs)

    def set_xlabel(self, label: str, **kwargs: Any) -> None:
        self._cb.set_label(label, **kwargs)

    def format(self, **kwargs: Any) -> _ColorbarAxesProxy:
        lbl = kwargs.get("label", kwargs.get("ylabel", kwargs.get("xlabel")))
        ticks = kwargs.get("ticks", kwargs.get("yticks", kwargs.get("xticks")))
        ticklabels = kwargs.get(
            "ticklabels",
            kwargs.get("yticklabels", kwargs.get("xticklabels")),
        )
        labelsize = kwargs.get("labelsize")
        ticklabelsize = kwargs.get("ticklabelsize")
        minor = kwargs.get("minorticks", kwargs.get("tickminor", kwargs.get("minor")))
        self._cb._update(
            label=str(lbl) if lbl is not None else None,
            ticks=[float(v) for v in ticks] if ticks is not None else None,
            ticklabels=[str(s) for s in ticklabels] if ticklabels is not None else None,
            label_size=_coerce_fontsize_pt(labelsize)
            if labelsize is not None
            else None,
            tick_label_size=_coerce_fontsize_pt(ticklabelsize)
            if ticklabelsize is not None
            else None,
            minor_ticks=bool(minor) if minor is not None else None,
        )
        return self

    def __getattr__(self, name: str) -> Any:
        if self._host_ax is not None:
            return getattr(self._host_ax, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


class _ColorbarProxy:
    """Functional Matplotlib/UltraPlot colorbar handle backed by stable Rust colorbar IDs."""

    def __init__(
        self,
        fig: Figure,
        cb_id: int | None,
        *,
        slot_ref: dict[str, Any] | None = None,
        host_ax: Any = None,
        fallback: Any = None,
    ) -> None:
        self._fig = fig
        self._cb_id: int | None = cb_id
        self._slot_ref: dict[str, Any] | None = slot_ref
        self._fallback = fallback if fallback is not None else fig
        self.ax = _ColorbarAxesProxy(self, host_ax)
        self.outline = _ColorbarOutlineProxy()

    def _bind_id(self, cb_id: int | None) -> None:
        self._cb_id = cb_id
        self._slot_ref = None

    def _update(
        self,
        *,
        label: str | None = None,
        ticks: Sequence[float] | None = None,
        ticklabels: Sequence[str] | None = None,
        label_size: float | None = None,
        tick_label_size: float | None = None,
        minor_ticks: bool | None = None,
    ) -> None:
        if self._cb_id is not None:
            self._fig._handle.update_colorbar_by_id(
                self._cb_id,
                label=label,
                ticks=list(ticks) if ticks is not None else None,
                ticklabels=list(ticklabels) if ticklabels is not None else None,
                label_size=label_size,
                tick_label_size=tick_label_size,
                minor_ticks=minor_ticks,
            )
            return
        if self._slot_ref is not None:
            kw = self._slot_ref.setdefault("kw", {})
            if label is not None:
                kw["label"] = label
            if ticks is not None:
                kw["ticks"] = list(ticks)
            if ticklabels is not None:
                kw["formatter"] = {"kind": "fixed", "labels": list(ticklabels)}
            if label_size is not None:
                kw["label_size"] = label_size
            if tick_label_size is not None:
                kw["tick_label_size"] = tick_label_size
            if minor_ticks is not None:
                kw["minor_ticks"] = minor_ticks

    def set_label(
        self,
        label: str,
        *,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        **kw: Any,
    ) -> None:
        ls = (
            fontsize
            if fontsize is not None
            else (size if size is not None else kw.get("labelsize"))
        )
        ls_pt = _coerce_fontsize_pt(ls) if ls is not None else None
        self._update(label=str(label), label_size=ls_pt)

    def set_ticks(
        self,
        vals: Sequence[float],
        *,
        labels: Sequence[Any] | None = None,
        **kw: Any,
    ) -> None:
        tick_list = [float(v) for v in vals]
        str_labels = [str(s) for s in labels] if labels is not None else None
        self._update(ticks=tick_list, ticklabels=str_labels)

    def set_ticklabels(self, labels: Sequence[Any], **kw: Any) -> None:
        str_labels = [str(s) for s in labels]
        ts = kw.get("fontsize", kw.get("size"))
        ts_pt = _coerce_fontsize_pt(ts) if ts is not None else None
        self._update(ticklabels=str_labels, tick_label_size=ts_pt)

    def minorticks_off(self) -> None:
        self._update(minor_ticks=False)

    def minorticks_on(self) -> None:
        self._update(minor_ticks=True)

    def update_normal(self, m: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fallback, name)


class _FigureGuidesMixin:
    """Figure-level guide queue, colorbar, and legend placement methods."""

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
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        *,
        one_based: bool = False,
    ) -> tuple[str, int | None, int | None, int | None, int | None, int | None]:
        if ax is not None:
            if isinstance(ax, AxesGrid):
                ax_items: list[Any] = ax.flat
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
        except Exception:
            return False

    def _collect_auto_entries_for_axes_ids(
        self,
        axes_ids: Sequence[int],
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        id_set = set(int(i) for i in axes_ids)
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
        except Exception:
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
        except Exception:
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
    ) -> tuple[int | None, dict[str, Any] | None]:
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
            self,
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

    def _sync_spec_for_render(self) -> None:
        """Synchronize Python-side format metadata, ABC templates, and sharing masks into Rust `FigureSpec`."""
        if not self._axes:
            return

        # 1. Propagate suptitle/figtitle set via `ax.format(..., suptitle=...)` via typed setter
        if not self._handle.has_suptitle():
            for a in self._axes:
                meta = getattr(a, "_format_meta", None)
                if isinstance(meta, dict):
                    st = meta.get("suptitle", meta.get("figtitle"))
                    if st is not None and str(st):
                        self._handle.set_suptitle(str(st))
                        break

        # 2. Propagate per-axes `xticklabelloc` / `yticklabelloc` via `spec_meta_json()` + typed `format_axes`
        tick_label_loc_axes = [
            a
            for a in self._axes
            if isinstance(getattr(a, "_format_meta", None), dict)
            and (
                a._format_meta.get("xticklabelloc") is not None
                or a._format_meta.get("yticklabelloc") is not None
            )
        ]
        if tick_label_loc_axes:
            try:
                meta_doc = json.loads(self._handle.spec_meta_json())
            except Exception:
                meta_doc = None
            if isinstance(meta_doc, dict) and isinstance(meta_doc.get("axes"), list):
                meta_by_id = {
                    int(ax_s.get("id", -1)): ax_s
                    for ax_s in meta_doc["axes"]
                    if isinstance(ax_s, dict)
                }
                xtl_map = {
                    "t": "top",
                    "top": "top",
                    "b": "bottom",
                    "bottom": "bottom",
                    "both": "both",
                    "all": "both",
                    "neither": "neither",
                    "none": "neither",
                    "off": "neither",
                    "false": "neither",
                    "": "neither",
                }
                ytl_map = {
                    "l": "left",
                    "left": "left",
                    "r": "right",
                    "right": "right",
                    "both": "both",
                    "all": "both",
                    "neither": "neither",
                    "none": "neither",
                    "off": "neither",
                    "false": "neither",
                    "": "neither",
                }
                for a in tick_label_loc_axes:
                    ax_spec = meta_by_id.get(int(a._id))
                    if ax_spec is None:
                        continue
                    cfg = ax_spec.get("config") or {}
                    meta = a._format_meta
                    fmt_kw: dict[str, Any] = {}
                    xtl = meta.get("xticklabelloc")
                    if xtl is not None and cfg.get("xtick_label_loc") is None:
                        xtl_s = (
                            str(xtl).strip().lower()
                            if not isinstance(xtl, bool)
                            else ("bottom" if xtl else "neither")
                        )
                        mapped_x = xtl_map.get(xtl_s)
                        if mapped_x is not None:
                            fmt_kw["xtick_label_loc"] = mapped_x
                            if mapped_x == "top" and cfg.get("x_tick_loc") is None:
                                fmt_kw["x_tick_loc"] = "top"
                    ytl = meta.get("yticklabelloc")
                    if ytl is not None and cfg.get("ytick_label_loc") is None:
                        ytl_s = (
                            str(ytl).strip().lower()
                            if not isinstance(ytl, bool)
                            else ("left" if ytl else "neither")
                        )
                        mapped_y = ytl_map.get(ytl_s)
                        if mapped_y is not None:
                            fmt_kw["ytick_label_loc"] = mapped_y
                            if mapped_y == "right" and cfg.get("y_tick_loc") is None:
                                fmt_kw["y_tick_loc"] = "right"
                    if fmt_kw:
                        self._handle.format_axes(int(a._id), **fmt_kw)

        # Fast path: apply cheap in-place Rust fixups and check whether sections 3..6
        # (ABC / geo labels / sharing / panels / insets) require a JSON spec pass.
        py_needs_json = False
        for a in self._axes:
            meta = getattr(a, "_format_meta", None)
            if isinstance(meta, dict) and (
                "_raw_geo_labels" in meta
                or "_raw_geo_lonlabels" in meta
                or "_raw_geo_latlabels" in meta
            ):
                py_needs_json = True
                break
            gl = getattr(a, "_gridlines_major", None)
            if gl is not None and (
                gl.right_labels
                or (
                    len(self._axes) > 1
                    and (gl.top_labels or gl.bottom_labels or gl.left_labels)
                )
            ):
                py_needs_json = True
                break

        is_mosaic = bool(self._grid is not None and self._grid._is_mosaic)
        rust_needs_json = bool(self._handle.apply_fast_render_sync(is_mosaic))
        if py_needs_json or rust_needs_json:
            self._sync_complex_layout_rules_json()

        # 7. Refresh custom styled arrows in place via `spec_meta_json()` + typed patch setters
        if getattr(self, "_custom_arrow_axes", None) or any(
            getattr(a, "_custom_arrows", None) for a in self._axes
        ):
            from .annotate_helpers import sync_custom_arrows_in_handle

            arrow_meta_doc = json.loads(self._handle.spec_meta_json())
            sync_custom_arrows_in_handle(self, arrow_meta_doc)

        # 8. Refresh live FancyArrowPatch geometry in place via `spec_meta_json()` + typed patch setters
        if getattr(self, "_fancy_arrow_axes", None) or any(
            getattr(a, "_fancy_arrows", None) for a in self._axes
        ):
            from .patches import sync_fancy_arrows_in_handle

            fa_meta_doc = json.loads(self._handle.spec_meta_json())
            sync_fancy_arrows_in_handle(self, fa_meta_doc)

        # 9. Refresh blended-transform annotations (get_xaxis_transform / get_yaxis_transform)
        if getattr(self, "_blended_annotation_axes", None) or any(
            getattr(a, "_blended_annotations", None) for a in self._axes
        ):
            from .annotate_helpers import sync_blended_annotations_in_spec

            ba_spec_doc = json.loads(self._handle.to_json())
            if sync_blended_annotations_in_spec(self, ba_spec_doc):
                self._handle.restore_from_json(json.dumps(ba_spec_doc))

        # 10. Refresh non-data-transform patches & lines (transAxes / transFigure / blended)
        if getattr(self, "_transformed_patch_axes", None) or any(
            getattr(a, "_transformed_patches", None) for a in self._axes
        ):
            from .patches import sync_transformed_patches_in_spec

            tp_spec_doc = json.loads(self._handle.to_json())
            if sync_transformed_patches_in_spec(self, tp_spec_doc):
                self._handle.restore_from_json(json.dumps(tp_spec_doc))

    def _sync_complex_layout_rules_json(self) -> None:
        """Apply multi-axes ABC, geo-label, sharing, panel-clearance, and inset-margin rules."""
        try:
            spec_doc = json.loads(self._handle.to_json())
        except Exception:
            return
        if not isinstance(spec_doc, dict):
            return
        axes_specs = spec_doc.get("axes")
        if not isinstance(axes_specs, list) or not axes_specs:
            return

        ax_by_id: dict[int, Axes] = {a._id: a for a in self._axes}
        dirty = False

        # 3. ABC deduplication (per-axes `abc="a."` -> `"a.", "b."`) & mosaic array-order ABC
        abc_cfg = spec_doc.get("abc")
        if abc_cfg is None and len(axes_specs) > 1:
            for idx, ax_spec in enumerate(axes_specs):
                if idx == 0:
                    continue
                cfg = ax_spec.get("config") or {}
                ov = cfg.get("abc_override")
                if isinstance(ov, str) and ov.strip() in _ABC_START_TEMPLATES:
                    formatted = _format_abc_style(ov.strip(), idx)
                    if formatted != ov:
                        cfg["abc_override"] = formatted
                        dirty = True
        elif isinstance(abc_cfg, dict) and abc_cfg.get("style") and len(axes_specs) > 1:
            if self._grid is not None and self._grid._is_mosaic:
                # Rust orders figure-level ABC by `(row, col)`; UltraPlot orders mosaic ABC
                # by subplot array number (creation order in `axes_specs`).
                cells_rc = [
                    (
                        int((a.get("cell") or {}).get("row", 0)),
                        int((a.get("cell") or {}).get("col", 0)),
                        i,
                    )
                    for i, a in enumerate(axes_specs)
                ]
                sorted_order = [t[2] for t in sorted(cells_rc)]
                if sorted_order != list(range(len(axes_specs))):
                    style_str = str(abc_cfg["style"])
                    abc_loc_name = str(abc_cfg.get("loc", "UpperLeftOuter"))
                    loc_to_title_key = {
                        "UpperLeftInner": "ultitle",
                        "UpperCenterInner": "uctitle",
                        "UpperRightInner": "urtitle",
                        "LowerLeftInner": "lltitle",
                        "LowerCenterInner": "lctitle",
                        "LowerRightInner": "lrtitle",
                        "UpperLeftOuter": "ltitle",
                        "UpperRightOuter": "rtitle",
                    }
                    for idx, ax_spec in enumerate(axes_specs):
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("abc_override") is None:
                            formatted = _format_abc_style(style_str, idx)
                            # Rust's `is_abc_style_template` re-formats single-alnum templates
                            # ('a', 'A', '1') using row-major order, which would turn idx==0
                            # ("A.") into "B." when subplot 0 is not at (0, 0). Route idx==0
                            # through the matching title slot so it renders verbatim as "A.".
                            if (
                                idx == 0
                                and sorted_order[0] != 0
                                and formatted.strip() in _ABC_START_TEMPLATES
                            ):
                                title_key = loc_to_title_key.get(abc_loc_name)
                                if title_key is not None and cfg.get(title_key) is None:
                                    cfg["abc_override"] = ""
                                    cfg[title_key] = formatted
                                    dirty = True
                                else:
                                    cfg["abc_override"] = formatted
                                    dirty = True
                            else:
                                cfg["abc_override"] = formatted
                                dirty = True

        grid = spec_doc.setdefault("grid", {})
        raw_sx_lvl = grid.get("share_x_level")
        raw_sy_lvl = grid.get("share_y_level")
        sx_lvl = (
            int(raw_sx_lvl)
            if raw_sx_lvl is not None
            else (0 if str(grid.get("share_x", "Auto")) == "None" else 3)
        )
        sy_lvl = (
            int(raw_sy_lvl)
            if raw_sy_lvl is not None
            else (0 if str(grid.get("share_y", "Auto")) == "None" else 3)
        )
        border_axes = self._get_border_axes()
        top_ids = {a._id for a in border_axes.get("top", ())}
        bottom_ids = {a._id for a in border_axes.get("bottom", ())}
        left_ids = {a._id for a in border_axes.get("left", ())}
        right_ids = {a._id for a in border_axes.get("right", ())}
        cell_by_id = self._cell_map_by_id()
        spec_by_id = {int(a.get("id", -1)): a for a in axes_specs}

        # 3b. Geo projection polish:
        #   - Transparent land fill when `coast=True` without `land=True` (avoids solid black fill)
        #   - Auto-sync `ref_aspect` from zoomed rectilinear `lonlim`/`latlim`
        #   - Per-side `lonlabels`/`latlabels` propagation, `share="all"` interior culling,
        #     and right-panel latitude tick handoff (`test_geo_with_panels`).
        geo_rectilinear_names = {"PlateCarree", "Mercator"}
        ref_ax_idx = max(0, min(len(axes_specs) - 1, int(self._refnum) - 1))
        for idx, ax_spec in enumerate(axes_specs):
            proj_obj = ax_spec.get("projection")
            if not (
                isinstance(proj_obj, dict) and isinstance(proj_obj.get("Geo"), dict)
            ):
                continue
            geo = proj_obj["Geo"]
            aid = int(ax_spec.get("id", -1))
            ax_obj = ax_by_id.get(aid)

            # Coastlines without explicit land fill -> transparent land (outline only)
            if geo.get("show_coastlines") and geo.get("land_color") is None:
                geo["land_color"] = {"r": 0.0, "g": 0.0, "b": 0.0, "a": 0.0}
                dirty = True

            # Determine projection variant name
            gproj = geo.get("projection")
            gproj_name = (
                gproj
                if isinstance(gproj, str)
                else (next(iter(gproj.keys()), "") if isinstance(gproj, dict) else "")
            )
            is_rectilinear = gproj_name in geo_rectilinear_names

            # Sync grid ref_aspect from zoomed rectilinear lonlim/latlim when not user-fixed
            if (
                idx == ref_ax_idx
                and is_rectilinear
                and not self._refaspect_explicit
                and spec_doc.get("size_in") is None
            ):
                lonlim = geo.get("lonlim")
                latlim = geo.get("latlim")
                if (
                    isinstance(lonlim, (list, tuple))
                    and len(lonlim) == 2
                    and isinstance(latlim, (list, tuple))
                    and len(latlim) == 2
                ):
                    lon_span = abs(float(lonlim[1]) - float(lonlim[0]))
                    lat_span = abs(float(latlim[1]) - float(latlim[0]))
                    if lon_span > 1e-6 and lat_span > 1e-6:
                        geo_ar = max(0.25, min(4.0, lon_span / lat_span))
                        cell = ax_spec.get("cell") or {}
                        r0_c = int(cell.get("row", 0))
                        c0_c = int(cell.get("col", 0))
                        rs_c = int(cell.get("rowspan", 1))
                        cs_c = int(cell.get("colspan", 1))
                        wrs = grid.get("width_ratios") or [1.0] * max(1, self._ncols)
                        hrs = grid.get("height_ratios") or [1.0] * max(1, self._nrows)
                        wr_s = (
                            sum(
                                float(wrs[c])
                                for c in range(c0_c, min(len(wrs), c0_c + cs_c))
                            )
                            or 1.0
                        )
                        hr_s = (
                            sum(
                                float(hrs[r])
                                for r in range(r0_c, min(len(hrs), r0_c + rs_c))
                            )
                            or 1.0
                        )
                        target_ra = geo_ar * (hr_s / max(wr_s, 1e-12))
                        cur_ra = float(grid.get("ref_aspect", 1.0))
                        if abs(cur_ra - target_ra) > 1e-3:
                            grid["ref_aspect"] = target_ra
                            dirty = True

            # Per-side lonlabels / latlabels propagation & interior culling
            meta = getattr(ax_obj, "_format_meta", None) if ax_obj is not None else None
            has_raw_geo_lbls = isinstance(meta, dict) and any(
                k in meta
                for k in ("_raw_geo_labels", "_raw_geo_lonlabels", "_raw_geo_latlabels")
            )
            gl = (
                getattr(ax_obj, "gridlines_major", None) if ax_obj is not None else None
            )
            if has_raw_geo_lbls or gl is not None:
                if has_raw_geo_lbls and isinstance(meta, dict):
                    top_on, bot_on, left_on, right_on = _parse_geo_side_flags(
                        labels=meta.get("_raw_geo_labels"),
                        lonlabels=meta.get("_raw_geo_lonlabels"),
                        latlabels=meta.get("_raw_geo_latlabels"),
                    )
                else:
                    top_on = bool(getattr(gl, "top_labels", False))
                    bot_on = bool(getattr(gl, "bottom_labels", False))
                    left_on = bool(getattr(gl, "left_labels", False))
                    right_on = bool(getattr(gl, "right_labels", False))

                if len(axes_specs) > 1 and is_rectilinear:
                    if sx_lvl >= 3:
                        if top_on and aid not in top_ids:
                            top_on = False
                        if bot_on and aid not in bottom_ids:
                            bot_on = False
                    if sy_lvl >= 3:
                        if left_on and aid not in left_ids:
                            left_on = False
                        if right_on and aid not in right_ids:
                            right_on = False

                if gl is not None:
                    gl.top_labels = top_on
                    gl.bottom_labels = bot_on
                    gl.left_labels = left_on
                    gl.right_labels = right_on

                # Check if right-side lat labels should hand off to an attached right panel
                right_panels = [
                    p
                    for p in (ax_spec.get("panels") or [])
                    if isinstance(p, dict) and p.get("side") == "Right"
                ]
                if right_panels and right_on and not left_on:
                    rp = right_panels[-1]
                    rp_ax = rp.get("axes")
                    if isinstance(rp_ax, dict):
                        rp_cfg = rp_ax.setdefault("config", {})
                        if rp_cfg.get("y_tick_loc") != "Right":
                            rp_cfg["y_tick_loc"] = "Right"
                            dirty = True
                        if rp_cfg.get("y_formatter") is None:
                            rp_cfg["y_formatter"] = {
                                "Degree": {
                                    "dms": bool(geo.get("dms", False)),
                                    "is_lon": False,
                                }
                            }
                            dirty = True
                        # When a Cartesian panel attached to a GeoAxes has its own series data,
                        # unshare its y-axis in the render spec so it shows its own lat range
                        # and right-side latitude tick labels (matching UltraPlot).
                        if rp_ax.get("series") and rp.get("share", True):
                            rp["share"] = False
                            dirty = True
                        if (
                            len(axes_specs) > 1
                            and sx_lvl >= 3
                            and aid not in bottom_ids
                        ):
                            if rp_cfg.get("x_formatter") is None:
                                rp_cfg["x_formatter"] = "Null"
                                dirty = True
                    right_on = False

                if has_raw_geo_lbls or (
                    len(axes_specs) > 1
                    and is_rectilinear
                    and (sx_lvl >= 3 or sy_lvl >= 3)
                ):
                    want_lon = bool(top_on or bot_on)
                    want_lat = bool(left_on or right_on)
                    want_any = bool(want_lon or want_lat)
                    if geo.get("show_lon_labels") != want_lon:
                        geo["show_lon_labels"] = want_lon
                        dirty = True
                    if geo.get("show_lat_labels") != want_lat:
                        geo["show_lat_labels"] = want_lat
                        dirty = True
                    if geo.get("show_labels") != want_any:
                        geo["show_labels"] = want_any
                        dirty = True
                    # Sync per-side masks unless this is a polar rim with default all-around labels
                    proj_val = geo.get("projection")
                    proj_key = (
                        next(iter(proj_val.keys()), "")
                        if isinstance(proj_val, dict)
                        else str(proj_val or "")
                    )
                    is_polar_rim = (
                        "Polar" in proj_key
                        and geo.get("lonlim") is None
                        and geo.get("latlim") is None
                        and bool(geo.get("round_boundary", True))
                    )
                    if not (is_polar_rim and geo.get("lon_label_sides") is None):
                        want_lon_sides = {
                            "bottom": bool(bot_on),
                            "top": bool(top_on),
                            "left": bool(
                                (geo.get("lon_label_sides") or {}).get("left", False)
                            ),
                            "right": bool(
                                (geo.get("lon_label_sides") or {}).get("right", False)
                            ),
                        }
                        if geo.get("lon_label_sides") != want_lon_sides:
                            geo["lon_label_sides"] = want_lon_sides
                            dirty = True
                    want_lat_sides = {
                        "bottom": bool(
                            (geo.get("lat_label_sides") or {}).get("bottom", False)
                        ),
                        "top": bool(
                            (geo.get("lat_label_sides") or {}).get("top", False)
                        ),
                        "left": bool(left_on),
                        "right": bool(right_on),
                    }
                    if geo.get("lat_label_sides") != want_lat_sides:
                        geo["lat_label_sides"] = want_lat_sides
                        dirty = True

        # 4. Top/right tick-label sharing masks & share=1..4 interior xlabel/ylabel suppression
        if len(axes_specs) > 1:
            # 4a. Top x-tick-label sharing: keep limits shared (level 2) & mask non-top axes
            top_tick_axes = [
                a
                for a in axes_specs
                if (a.get("config") or {}).get("x_tick_loc") == "Top"
            ]
            if sx_lvl >= 3 and len(top_tick_axes) == len(axes_specs):
                if grid.get("share_x_level") != 2:
                    grid["share_x_level"] = 2
                    dirty = True
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in top_ids:
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("x_formatter") is None:
                            cfg["x_formatter"] = "Null"
                            dirty = True

            # 4b. Right y-tick-label sharing: keep limits shared (level 2) & mask non-right axes
            right_tick_axes = [
                a
                for a in axes_specs
                if (a.get("config") or {}).get("y_tick_loc") == "Right"
            ]
            if sy_lvl >= 3 and len(right_tick_axes) == len(axes_specs):
                if grid.get("share_y_level") != 2:
                    grid["share_y_level"] = 2
                    dirty = True
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in right_ids:
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("y_formatter") is None:
                            cfg["y_formatter"] = "Null"
                            dirty = True

            # 4c. Interior xlabel / ylabel suppression for share >= 1 (levels 1..4)
            # Keep the outer label when an interior axes has a different one.
            span_y = bool(grid.get("span_y", True))

            if sx_lvl >= 1:
                for ax_spec in axes_specs:
                    if ax_spec.get("projection", "Cartesian2D") != "Cartesian2D":
                        continue
                    aid = int(ax_spec.get("id", -1))
                    if aid in bottom_ids:
                        continue
                    cfg = ax_spec.get("config") or {}
                    xl = cfg.get("xlabel")
                    if xl is not None and str(xl).strip():
                        r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        best_bid: int | None = None
                        best_row = -1
                        for bid in bottom_ids:
                            br, bc, brs, bcs = cell_by_id.get(bid, (0, 0, 1, 1))
                            if bc < c + cs and bc + bcs > c and br > best_row:
                                best_row = br
                                best_bid = bid
                        bspec = (
                            spec_by_id.get(best_bid) if best_bid is not None else None
                        )
                        if (
                            bspec is not None
                            and bspec.get("projection", "Cartesian2D") != "Cartesian2D"
                        ):
                            continue
                        b_xl = (
                            (bspec.get("config") or {}).get("xlabel")
                            if bspec is not None
                            else None
                        )
                        if b_xl is None or not str(b_xl).strip():
                            continue
                        cfg["xlabel"] = None
                        ax_obj = ax_by_id.get(aid)
                        if ax_obj is not None:
                            ax_obj._xlabel_visible = False
                        dirty = True

            if sy_lvl >= 1:
                for ax_spec in axes_specs:
                    if ax_spec.get("projection", "Cartesian2D") != "Cartesian2D":
                        continue
                    aid = int(ax_spec.get("id", -1))
                    if aid in left_ids:
                        continue
                    cfg = ax_spec.get("config") or {}
                    yl = cfg.get("ylabel")
                    if yl is not None and str(yl).strip():
                        r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        best_lid: int | None = None
                        best_col = 10**9
                        for lid in left_ids:
                            lr, lc, lrs, lcs = cell_by_id.get(lid, (0, 0, 1, 1))
                            if lr < r + rs and lr + lrs > r and lc < best_col:
                                best_col = lc
                                best_lid = lid
                        lspec = (
                            spec_by_id.get(best_lid) if best_lid is not None else None
                        )
                        if (
                            lspec is not None
                            and lspec.get("projection", "Cartesian2D") != "Cartesian2D"
                        ):
                            continue
                        l_yl = (
                            (lspec.get("config") or {}).get("ylabel")
                            if lspec is not None
                            else None
                        )
                        if l_yl is None or not str(l_yl).strip():
                            continue
                        cfg["ylabel"] = None
                        ax_obj = ax_by_id.get(aid)
                        if ax_obj is not None:
                            ax_obj._ylabel_visible = False
                        dirty = True

            # 4d. Mosaic heterogeneous-rowspan ylabel preservation:
            # Rust's `detect_span_labels` suppresses `ylabel` whenever ANY overlapping-row
            # axes exists to the left (even with a different rowspan, e.g. `[[2,1,4],[2,3,5]]`).
            # When `span_y=False` and `sy_lvl >= 1`, apply exact `(row, rowspan)` y-sharing
            # in Python and disable Rust's overlapping-row ylabel cull so border axes like
            # `A.` and `C.` keep their aligned ylabels.
            if (
                self._grid is not None
                and self._grid._is_mosaic
                and not span_y
                and sy_lvl >= 1
            ):
                needs_rowspan_y_preserve = False
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in left_ids:
                        continue
                    yl = (ax_spec.get("config") or {}).get("ylabel")
                    if not (isinstance(yl, str) and yl.strip()):
                        continue
                    r, c, rs, _cs = cell_by_id.get(aid, (0, 0, 1, 1))
                    for other in axes_specs:
                        oid = int(other.get("id", -1))
                        if oid == aid:
                            continue
                        or_, oc, ors, ocs = cell_by_id.get(oid, (0, 0, 1, 1))
                        oyl = (other.get("config") or {}).get("ylabel")
                        if (
                            isinstance(oyl, str)
                            and oyl.strip()
                            and oc + ocs <= c
                            and or_ < r + rs
                            and or_ + ors > r
                            and not (or_ == r and ors == rs)
                        ):
                            needs_rowspan_y_preserve = True
                            break
                    if needs_rowspan_y_preserve:
                        break

                if needs_rowspan_y_preserve:
                    by_row_span: dict[
                        tuple[int, int], list[tuple[int, dict[str, Any]]]
                    ] = {}
                    for ax_spec in axes_specs:
                        if ax_spec.get("projection") != "Cartesian2D":
                            continue
                        aid = int(ax_spec.get("id", -1))
                        r, c, rs, _cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        by_row_span.setdefault((r, rs), []).append((c, ax_spec))
                    for group in by_row_span.values():
                        if len(group) < 2:
                            continue
                        group.sort(key=lambda t: t[0])
                        shared_ylim = None
                        for _c, g_ax in group:
                            glim = (g_ax.get("config") or {}).get("ylim")
                            if glim is not None:
                                shared_ylim = glim
                                break
                        for g_idx, (_c, g_ax) in enumerate(group):
                            gcfg = g_ax.setdefault("config", {})
                            if (
                                sy_lvl >= 2
                                and shared_ylim is not None
                                and gcfg.get("ylim") is None
                            ):
                                gcfg["ylim"] = shared_ylim
                                dirty = True
                            if g_idx > 0:
                                if gcfg.get("ylabel") is not None:
                                    gcfg["ylabel"] = None
                                    dirty = True
                                if sy_lvl >= 3 and gcfg.get("y_formatter") is None:
                                    gcfg["y_formatter"] = "Null"
                                    dirty = True
                    grid["share_y_level"] = 0
                    grid["share_y"] = "None"
                    sy_lvl = 0
                    dirty = True

        # 5. Unshared Left/Bottom panel clearance for host `ylabel` / `xlabel`
        # Rust's `compute_panel_gap_pt` reserves `ytick_space` / `xtick_space` for unshared
        # panels but omits `ylabel_space` / `xlabel_space`, causing host axis labels to collide
        # with unshared left/bottom panels (`test_panels_without_sharing_1`, `test_align_labels`).
        for ax_spec in axes_specs:
            panels = ax_spec.get("panels")
            if not isinstance(panels, list) or not panels:
                continue
            aid = int(ax_spec.get("id", -1))
            cfg = ax_spec.get("config") or {}
            has_ylabel = isinstance(cfg.get("ylabel"), str) and bool(
                cfg["ylabel"].strip()
            )
            keeps_ylabel = has_ylabel and (
                len(axes_specs) == 1 or sy_lvl == 0 or aid in left_ids
            )
            has_xlabel = isinstance(cfg.get("xlabel"), str) and bool(
                cfg["xlabel"].strip()
            )
            keeps_xlabel = has_xlabel and (
                len(axes_specs) == 1 or sx_lvl == 0 or aid in bottom_ids
            )
            for panel in panels:
                if not isinstance(panel, dict) or panel.get("share", True):
                    continue
                cur_pad = float(panel.get("pad_pt", 0.0))
                if cur_pad <= 0.0:
                    continue
                if (
                    panel.get("side") == "Left"
                    and keeps_ylabel
                    and cfg.get("y_tick_loc") != "Right"
                ):
                    min_gap = 38.0
                    if cur_pad < min_gap:
                        panel["pad_pt"] = min_gap
                        dirty = True
                elif (
                    panel.get("side") == "Bottom"
                    and keeps_xlabel
                    and cfg.get("x_tick_loc") != "Top"
                ):
                    min_gap = 34.0
                    if cur_pad < min_gap:
                        panel["pad_pt"] = min_gap
                        dirty = True

        # 6. Overhanging inset margin expansion (`test_auto_legend` inset at `(-0.2, 0.8, 0.5, 0.5)`)
        ref_w_pt = float(grid.get("ref_width_in", 2.7)) * 72.0
        ref_ar = max(1e-3, float(grid.get("ref_aspect", 1.0)))
        ref_h_pt = ref_w_pt / ref_ar
        wrs_g = grid.get("width_ratios") or [1.0] * max(1, self._ncols)
        hrs_g = grid.get("height_ratios") or [1.0] * max(1, self._nrows)
        req_left = float(
            grid.get("left_pad_pt")
            if grid.get("left_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_right = float(
            grid.get("right_pad_pt")
            if grid.get("right_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_top = float(
            grid.get("top_pad_pt")
            if grid.get("top_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_bottom = float(
            grid.get("bottom_pad_pt")
            if grid.get("bottom_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        orig_pads = (req_left, req_right, req_top, req_bottom)
        for ax_spec in axes_specs:
            insets = ax_spec.get("insets")
            if not isinstance(insets, list) or not insets:
                continue
            aid = int(ax_spec.get("id", -1))
            r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
            host_w_pt = ref_w_pt * (
                sum(float(wrs_g[cc]) for cc in range(c, min(len(wrs_g), c + cs))) or 1.0
            )
            host_h_pt = ref_h_pt * (
                sum(float(hrs_g[rr]) for rr in range(r, min(len(hrs_g), r + rs))) or 1.0
            )
            for ins in insets:
                if isinstance(ins, dict) and ins.get("bounds_in_figure"):
                    continue
                bf = ins.get("bounds_frac") if isinstance(ins, dict) else None
                if not (isinstance(bf, (list, tuple)) and len(bf) == 4):
                    continue
                bx, by, bw, bh = (float(v) for v in bf)
                if bx < 0.0 and (aid in left_ids or len(axes_specs) == 1):
                    # Subtract ~18 pt already reserved by host's left ytick gutter, add ~24 pt for inset's own yticks
                    need_l = (-bx) * host_w_pt + 14.0
                    req_left = max(req_left, need_l)
                if bx + bw > 1.0 and (aid in right_ids or len(axes_specs) == 1):
                    need_r = (bx + bw - 1.0) * host_w_pt + 8.0
                    req_right = max(req_right, need_r)
                if by + bh > 1.0 and (aid in top_ids or len(axes_specs) == 1):
                    need_t = (by + bh - 1.0) * host_h_pt + 8.0
                    req_top = max(req_top, need_t)
                if by < 0.0 and (aid in bottom_ids or len(axes_specs) == 1):
                    need_b = (-by) * host_h_pt + 14.0
                    req_bottom = max(req_bottom, need_b)
        if (req_left, req_right, req_top, req_bottom) != orig_pads:
            if req_left > orig_pads[0]:
                grid["left_pad_pt"] = req_left
            if req_right > orig_pads[1]:
                grid["right_pad_pt"] = req_right
            if req_top > orig_pads[2]:
                grid["top_pad_pt"] = req_top
            if req_bottom > orig_pads[3]:
                grid["bottom_pad_pt"] = req_bottom
            dirty = True

        if dirty:
            self._handle.restore_from_json(json.dumps(spec_doc))

    def _collect_live_datashade_colormaps(self) -> list[str]:
        """Return `__datashade_*` colormap names referenced by queued guides and live datashade layer inputs."""
        keep: list[str] = []
        for (guide_kind, _target_key, _loc), slot in self._guide_queue.items():
            if guide_kind == "colorbar":
                cm = slot.get("kw", {}).get("colormap")
                if isinstance(cm, str) and cm.strip().lower().startswith(
                    "__datashade_"
                ):
                    keep.append(cm)
        for slot in self._pending_1d_colorbars.values():
            cm = slot.get("kw", {}).get("colormap")
            if isinstance(cm, str) and cm.strip().lower().startswith("__datashade_"):
                keep.append(cm)
        for ax in self._datashade_axes.values():
            for layer in getattr(ax, "_datashade_layers", ()):
                cm = layer.get("cmap")
                if isinstance(cm, str) and cm.strip().lower().startswith(
                    "__datashade_"
                ):
                    keep.append(cm)
        return keep

    def _flush_guide_queue(self) -> None:
        if getattr(self, "_has_streams", False):
            raw = getattr(self._handle, "_raw", self._handle)
            raw.stream_sync(None)
        if self._guide_queue:
            pending = list(self._guide_queue.items())
            for qkey, slot in pending:
                guide_kind, target_key, _ = qkey
                if guide_kind == "legend":
                    self._flush_legend_slot(target_key, slot)
                elif guide_kind == "colorbar":
                    cb_id = self._emit_colorbar_from_kw(target_key, slot["kw"])
                    for p in slot.get("proxies", ()):
                        p._bind_id(cb_id)
                self._guide_queue.pop(qkey, None)
        if self._pending_1d_colorbars:
            pending_1d = list(self._pending_1d_colorbars.items())
            for pkey, slot in pending_1d:
                target_key, _ = pkey
                self._flush_1d_colorbar_slot(target_key, slot)
                self._pending_1d_colorbars.pop(pkey, None)
        self._sync_spec_for_render()
        # For spanning mosaic reference subplots with explicit `refwidth`, solve figure
        # dimensions automatically so the spanning ref subplot preserves exact `refaspect`
        # (compensating for inter-row/inter-column spacing inside the spanned cell).
        if (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and self._grid is not None
            and self._grid._is_mosaic
            and 1 <= self._refnum <= len(self._axes)
        ):
            ref_ax = self._axes[self._refnum - 1]
            r, c, rs, cs = self._cell_map_by_id().get(ref_ax._id, (0, 0, 1, 1))
            if rs > 1 or cs > 1:
                self._solve_ref_target_size()

    def _solve_ref_target_size(self) -> None:
        """Iteratively solve figure `(w, h)` so the reference subplot hits `(_refwidth_target, _refheight_target)`."""
        if not (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and 1 <= self._refnum <= len(self._axes)
        ):
            return
        ref_id = self._axes[self._refnum - 1]._id
        target_w = float(self._refwidth_target)
        target_h = (
            float(self._refheight_target)
            if self._refheight_target is not None and self._refheight_target > 0.0
            else (target_w / max(float(self._refaspect_target), 1e-6))
        )

        def _measure() -> tuple[float, float, float, float] | None:
            layout = json.loads(self._handle.layout_json())
            fw = float(layout.get("figure_width_pt", 0.0)) / 72.0
            fh = float(layout.get("figure_height_pt", 0.0)) / 72.0
            for ax_item in layout.get("axes", ()):
                if ax_item.get("axes_id") == ref_id:
                    pb = ax_item.get("plot_box")
                    if isinstance(pb, dict) and fw > 0.0 and fh > 0.0:
                        return (
                            fw,
                            fh,
                            float(pb.get("width", 0.0)) / 72.0,
                            float(pb.get("height", 0.0)) / 72.0,
                        )
            return None

        m0 = _measure()
        if m0 is None:
            return
        fw0, fh0, rw0, rh0 = m0
        need_w = rw0 > 1e-6 and abs(target_w - rw0) > 1e-4 * target_w
        need_h = rh0 > 1e-6 and abs(target_h - rh0) > 1e-4 * target_h
        if not (need_w or need_h):
            return
        fw1 = max(0.5, fw0 * (target_w / rw0)) if need_w else fw0
        fh1 = max(0.5, fh0 * (target_h / rh0)) if need_h else fh0
        self._handle.set_size_in(fw1, fh1)
        prev_fw, prev_fh, prev_rw, prev_rh = fw0, fh0, rw0, rh0
        for _ in range(12):
            m1 = _measure()
            if m1 is None:
                break
            cur_fw, cur_fh, rw1, rh1 = m1
            w_ok = abs(target_w - rw1) <= 1e-4 * target_w
            h_ok = abs(target_h - rh1) <= 1e-4 * target_h
            if w_ok and h_ok:
                break
            if w_ok:
                next_fw = cur_fw
            else:
                dw = rw1 - prev_rw
                if abs(dw) > 1e-7 and abs(cur_fw - prev_fw) > 1e-7:
                    next_fw = cur_fw + (target_w - rw1) * ((cur_fw - prev_fw) / dw)
                else:
                    next_fw = cur_fw + (target_w - rw1)
            if h_ok:
                next_fh = cur_fh
            else:
                dh = rh1 - prev_rh
                if abs(dh) > 1e-7 and abs(cur_fh - prev_fh) > 1e-7:
                    next_fh = cur_fh + (target_h - rh1) * ((cur_fh - prev_fh) / dh)
                else:
                    next_fh = cur_fh + (target_h - rh1)
            next_fw = max(0.5, min(200.0, next_fw))
            next_fh = max(0.5, min(200.0, next_fh))
            prev_fw, prev_fh, prev_rw, prev_rh = cur_fw, cur_fh, rw1, rh1
            self._handle.set_size_in(next_fw, next_fh)

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        cax: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        cmap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        ticks: Any = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        length_frac: float | None = None,
        draw_edges: bool | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tick_loc: str | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        labelloc: str | None = None,
        labelsize: float | str | None = None,
        ticklabelsize: float | str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: Any = None,
        norm: Any = None,
        locator: Any = None,
        formatter: Any = None,
        format: Any = None,
        align: str | None = None,
        queue: bool = False,
        **extra_cb_kw: Any,
    ) -> Any:
        """Add a figure-level, spanning, or inset colorbar (auto-discrete for ``contourf``).

        Parameters
        ----------
        mappable : Mappable, str, sequence, or ScalarMappable, optional
            Color-mapped artist returned by ``imshow`` / ``pcolormesh`` / ``contourf`` /
            ``scatter``, a colormap name or :class:`Colormap`, a sequence of colors or
            artist handles for a discrete swatch bar, or a Matplotlib ``ScalarMappable``.
            Defaults to the most recent mappable on the figure's axes when omitted.
        cax : Axes or None, optional
            Optional target axes placeholder accepted for Matplotlib compatibility.
        ax : Axes, int, sequence of (Axes or int), or AxesGrid, optional
            Subplot or collection of subplots that the outer colorbar aligns with.
        loc : str, default 'r'
            Placement side (``"r"``, ``"l"``, ``"t"``, ``"b"``) or inset corner
            (``"ur"``, ``"ul"``, ``"lr"``, ``"ll"``, ``"uc"``, ``"lc"``).
        side : str, optional
            Explicit side override taking precedence over ``loc``.
        span : int or tuple of (int, int), optional
            One-based grid row/column index or inclusive ``(start, stop)`` span along
            the colorbar's long axis.
        row : int or tuple of (int, int), optional
            One-based grid row index or inclusive ``(start, stop)`` row span for the
            colorbar.
        col : int or tuple of (int, int), optional
            One-based grid column index or inclusive ``(start, stop)`` column span for
            the colorbar.
        rows : int or tuple of (int, int), optional
            Alias for ``row`` specifying the grid row span.
        cols : int or tuple of (int, int), optional
            Alias for ``col`` specifying the grid column span.
        cmap : str, Colormap, or sequence of color, optional
            Colormap name, :class:`Colormap` instance, or explicit color sequence
            overriding ``mappable.colormap``.
        vmin : float, optional
            Lower scalar data limit overriding ``mappable.vmin``.
        vmax : float, optional
            Upper scalar data limit overriding ``mappable.vmax``.
        label : str, optional
            Colorbar axis label text (supports Plotato mathtext and Typst markup).
        ticks : sequence of float, optional
            Explicit numeric tick locations along the colorbar axis.
        ticklabels : sequence of str, optional
            Explicit string labels corresponding to ``ticks``.
        width : float or str, optional
            Bar thickness in points or unit string (for example ``"0.18in"`` or ``"12pt"``).
        pad : float or str, optional
            Gap between the colorbar and adjacent axes in points or unit string.
        extend : {'neither', 'min', 'max', 'both'}, optional
            Draw pointed or rectangular out-of-range end caps.
        length : float or str, optional
            Bar length as a fraction of the host axis span (outer) or explicit unit length.
        shrink : float or str, optional
            Matplotlib-compatible alias for ``length``.
        length_frac : float, optional
            Explicit normalized bar length fraction in ``(0, 1]`` for outer colorbars.
        draw_edges : bool, optional
            Draw dividing borders between discrete color bins.
        drawedges : bool, optional
            Matplotlib/UltraPlot alias for ``draw_edges``.
        reverse : bool, optional
            When ``True``, reverse the orientation of the colorbar scale and ticks.
        tick_loc : {'left', 'right', 'top', 'bottom', 'both', 'none'}, optional
            Side of the colorbar where ticks and tick labels are drawn.
        tickloc : str, optional
            UltraPlot alias for ``tick_loc``.
        ticklen : float or str, optional
            Major tick length in points or unit string.
        tickdir : {'in', 'out', 'inout'}, optional
            Direction of colorbar tick marks relative to the bar border.
        minorticks : bool, optional
            Enable or suppress minor ticks along the colorbar scale.
        labelloc : {'left', 'right', 'top', 'bottom'}, optional
            Side of the colorbar on which ``label`` is positioned.
        labelsize : float or str, optional
            Font size in points or named size for the colorbar axis label.
        ticklabelsize : float or str, optional
            Font size in points or named size for the colorbar tick labels.
        labelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for the colorbar label.
        labelrotation : float, optional
            Rotation angle in degrees for the colorbar label.
        extendsize : float or str, optional
            Length of out-of-range extension caps in points or unit string.
        extendfrac : float, optional
            Extension cap length expressed as a fraction of bar length (converted to points).
        extendrect : bool, optional
            When ``True``, draw rectangular rather than triangular extension caps.
        frame : bool, optional
            Draw a background frame around inset colorbars.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        framealpha : float, optional
            Opacity in ``[0, 1]`` for the inset colorbar background frame.
        discrete : bool, optional
            Force discrete boundary bins (``True``) or continuous shading (``False``).
        levels : int or sequence of float, optional
            Number of discrete bins or explicit monotonic boundary edges.
        norm : Norm or dict, optional
            Plotato normalization object (such as ``LogNorm``, ``DivergingNorm``,
            ``BoundaryNorm``) or native norm spec dictionary.
        locator : Locator, str, or dict, optional
            Tick locator instance, preset name (``"auto"``, ``"null"``, ``"log"``),
            or native locator spec dict.
        formatter : Formatter, str, or dict, optional
            Tick formatter instance, preset name (``"sci"``, ``"percent"``, ``"deg"``),
            or native formatter spec dict.
        format : Formatter, str, or dict, optional
            Matplotlib-compatible alias for ``formatter``.
        align : {'center', 'top', 'bottom', 'left', 'right'}, optional
            Alignment of a shortened colorbar along its spanning edge.
        queue : bool, default False
            When ``True``, queue multiple colorbar calls targeting the same edge and
            flush them together before layout/export.
        **extra_cb_kw : Any
            Additional Matplotlib compatibility options such as ``orientation="horizontal"``.

        Returns
        -------
        ColorbarProxy
            Live colorbar proxy bound to the mappable (supporting ``set_label``,
            ``set_ticks``, ``ax``, and figure chaining).

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(-2.5, 2.5, 40)
        >>> y = np.linspace(-2.5, 2.5, 40)
        >>> X, Y = np.meshgrid(x, y)
        >>> Z = np.exp(-0.5 * (X ** 2 + Y ** 2)) * np.cos(2.0 * X)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.2))
        >>> m0 = axs[0].pcolormesh(X, Y, Z, cmap="viridis", vmin=-1.0, vmax=1.0)
        >>> axs[1].pcolormesh(X, Y, -Z, cmap="viridis", vmin=-1.0, vmax=1.0)
        >>> fig.colorbar(m0, loc="r", label=r"Potential ($\\Phi$, V)", extend="both")
        >>> assert len(fig.to_svg()) > 0
        """
        if "orientation" in extra_cb_kw and side is None and loc == "r":
            ori = str(extra_cb_kw.pop("orientation")).strip().lower()
            if ori.startswith("h"):
                loc = "b"
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        artist_discrete_colors: list[str] | None = None
        artist_discrete_labels: list[str | None] | None = None
        if isinstance(mappable, str) or hasattr(mappable, "to_plotato_name"):
            if cmap is None:
                cmap = mappable
            mappable = None
        elif isinstance(mappable, (list, tuple)):
            if len(mappable) == 0:
                mappable = None
            elif all(
                isinstance(v, str)
                or (
                    isinstance(v, (tuple, list))
                    and len(v) in (3, 4)
                    and all(
                        isinstance(x, (int, float, np.number))
                        and not isinstance(x, bool)
                        for x in v
                    )
                )
                for v in mappable
            ):
                if cmap is None:
                    artist_discrete_colors = [
                        v if isinstance(v, str) else to_hex(v, keep_alpha=True)
                        for v in mappable
                    ]
                mappable = None
            else:
                first_m = next((v for v in mappable if isinstance(v, Mappable)), None)
                if first_m is not None:
                    mappable = first_m
                else:
                    cache: dict[str, Any] = {}
                    cols: list[str] = []
                    lbls: list[str | None] = []
                    for item in mappable:
                        ent = _handle_to_entry_dict(item, figure_spec_cache=cache)
                        c = ent.get("color")
                        if c is not None:
                            cols.append(str(c))
                            lbls.append(ent.get("label"))
                    if cols and cmap is None:
                        artist_discrete_colors = cols
                        artist_discrete_labels = lbls
                    mappable = None
        if mappable is not None and not isinstance(mappable, Mappable):
            if isinstance(mappable, _ArtistHandle):
                ent = _handle_to_entry_dict(mappable)
                if ent.get("color") is not None and cmap is None:
                    artist_discrete_colors = [str(ent["color"])]
                    artist_discrete_labels = [ent.get("label")]
                mappable = None
            else:
                # Matplotlib ScalarMappable (e.g., from Seaborn `sns.heatmap`)
                if cmap is None and hasattr(mappable, "get_cmap"):
                    try:
                        cmap = mappable.get_cmap()
                    except Exception:
                        pass
                if (vmin is None or vmax is None) and hasattr(mappable, "get_clim"):
                    try:
                        c0_v, c1_v = mappable.get_clim()
                        if vmin is None and c0_v is not None:
                            vmin = float(c0_v)
                        if vmax is None and c1_v is not None:
                            vmax = float(c1_v)
                    except Exception:
                        pass
                mappable = None
        if mappable is None and artist_discrete_colors is None:
            for a in self._axes:
                if a._last_mappable is not None:
                    mappable = a._last_mappable
                    break
        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            ax=ax,
            one_based=True,
        )
        cmap_obj: Colormap | None = None
        if artist_discrete_colors is not None:
            resolved_cmap = self._register_discrete_colors_cmap(artist_discrete_colors)
            n_art = len(artist_discrete_colors)
            if norm is None and levels is None:
                norm = {
                    "kind": "boundary",
                    "boundaries": [float(i) - 0.5 for i in range(n_art + 1)],
                }
                if vmin is None:
                    vmin = -0.5
                if vmax is None:
                    vmax = float(n_art) - 0.5
            if (
                ticks is None
                and ticklabels is None
                and formatter is None
                and format is None
                and artist_discrete_labels is not None
                and all(lbl is not None for lbl in artist_discrete_labels)
            ):
                ticks = [float(i) for i in range(n_art)]
                ticklabels = [str(lbl) for lbl in artist_discrete_labels]
        elif isinstance(cmap, Colormap):
            cmap_obj = cmap
        elif isinstance(cmap, (list, tuple)):
            cmap_obj = Colormap(cmap)
        elif isinstance(cmap, str):
            from .colors import _lookup_custom_cmap

            cmap_obj = _lookup_custom_cmap(cmap.strip())

        if artist_discrete_colors is not None:
            pass
        elif cmap_obj is not None:
            resolved_cmap = cmap_obj.to_plotato_name()
            if cmap_obj.is_custom_or_sliced() and resolved_cmap is not None:
                lut = [tuple(entry) for entry in cmap_obj.to_lut(256)]
                self._handle.register_colormap(resolved_cmap, lut)
        else:
            resolved_cmap = (
                resolve_cmap_name(cmap)
                if cmap is not None
                else (
                    mappable.colormap
                    if mappable is not None
                    else (resolve_cmap_name(rc["cmap"]) or "Fire")
                )
            )

        resolved_vmin = (
            float(vmin)
            if vmin is not None
            else (mappable.vmin if mappable is not None else 0.0)
        )
        resolved_vmax = (
            float(vmax)
            if vmax is not None
            else (mappable.vmax if mappable is not None else 1.0)
        )
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        eff_length = _coerce_colorbar_length(
            length if length is not None else shrink, is_inset=is_inset
        )
        eff_length_frac = (
            float(length_frac)
            if length_frac is not None
            else (eff_length if (not is_inset and eff_length is not None) else None)
        )
        eff_frame = frameon if frameon is not None else frame
        eff_draw_edges = draw_edges if draw_edges is not None else drawedges
        eff_tick_loc = tick_loc if tick_loc is not None else tickloc

        cb_norm: Any = (
            norm.to_plotato_spec()
            if (norm is not None and hasattr(norm, "to_plotato_spec"))
            else norm
        )
        if cb_norm is None:
            if levels is not None:
                if isinstance(levels, (int, np.integer)):
                    edges = np.linspace(
                        resolved_vmin, resolved_vmax, max(2, int(levels)) + 1
                    ).tolist()
                else:
                    edges = [
                        float(v)
                        for v in np.asarray(levels, dtype=np.float64).ravel()
                        if np.isfinite(v)
                    ]
                if len(edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is True:
                edges = (
                    mappable.levels
                    if (
                        mappable is not None
                        and mappable.levels is not None
                        and len(mappable.levels) >= 2
                    )
                    else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
                )
                cb_norm = {"kind": "boundary", "boundaries": edges}
            elif (
                discrete is not False
                and mappable is not None
                and mappable.levels is not None
                and len(mappable.levels) >= 2
            ):
                cb_norm = {"kind": "boundary", "boundaries": mappable.levels}
            elif mappable is not None and mappable.norm is not None:
                cb_norm = (
                    mappable.norm.to_plotato_spec()
                    if hasattr(mappable.norm, "to_plotato_spec")
                    else mappable.norm
                )

        eff_ticks = ticks
        cb_locator: Any = None
        loc_obj: Any = None
        if locator is not None:
            if isinstance(locator, dict):
                cb_locator = locator
            elif isinstance(locator, str) and locator.strip().lower() in (
                "auto",
                "null",
                "none",
                "log",
            ):
                cb_locator = locator.strip().lower()
                from .tickers import Locator as _Locator

                loc_obj = _Locator(cb_locator)
            else:
                from .tickers import BaseLocator as _BaseLocator
                from .tickers import Locator as _Locator

                loc_obj = (
                    locator
                    if (
                        isinstance(locator, _BaseLocator)
                        or hasattr(locator, "to_plotato_spec")
                    )
                    else _Locator(locator)
                )
                spec = (
                    loc_obj.to_plotato_spec()
                    if hasattr(loc_obj, "to_plotato_spec")
                    else None
                )
                if spec is not None:
                    cb_locator = spec
                elif eff_ticks is None and hasattr(loc_obj, "tick_values"):
                    eff_ticks = [
                        float(v)
                        for v in loc_obj.tick_values(resolved_vmin, resolved_vmax)
                    ]

        eff_formatter = formatter if formatter is not None else format
        cb_formatter: Any = None
        if eff_formatter is None and ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}
        elif eff_formatter is not None:
            if isinstance(eff_formatter, dict):
                cb_formatter = eff_formatter
            elif isinstance(eff_formatter, str) and eff_formatter.strip().lower() in (
                "auto",
                "null",
                "none",
                "simple",
                "sci",
                "scientific",
                "sigfig",
                "percent",
                "pct",
                "deg",
                "degree",
                "lon",
                "deglon",
                "lat",
                "deglat",
                "dms",
                "dmslon",
                "dmslat",
            ):
                cb_formatter = eff_formatter.strip().lower()
            else:
                from .tickers import AutoLocator as _AutoLocator
                from .tickers import BaseFormatter as _BaseFormatter
                from .tickers import Formatter as _Formatter

                fmt_obj = (
                    eff_formatter
                    if (
                        isinstance(eff_formatter, _BaseFormatter)
                        or hasattr(eff_formatter, "to_plotato_spec")
                    )
                    else _Formatter(eff_formatter)
                )
                spec = (
                    fmt_obj.to_plotato_spec()
                    if hasattr(fmt_obj, "to_plotato_spec")
                    else None
                )
                if spec is not None:
                    cb_formatter = spec
                else:
                    if eff_ticks is None:
                        fallback_loc = (
                            loc_obj
                            if (loc_obj is not None and hasattr(loc_obj, "tick_values"))
                            else _AutoLocator()
                        )
                        eff_ticks = [
                            float(v)
                            for v in fallback_loc.tick_values(
                                resolved_vmin, resolved_vmax
                            )
                        ]
                    if hasattr(fmt_obj, "format_ticks"):
                        labels = fmt_obj.format_ticks(eff_ticks)
                    else:
                        labels = [str(fmt_obj(v)) for v in eff_ticks]
                    cb_formatter = {"kind": "fixed", "labels": labels}

        cb_extra_kw: dict[str, Any] = {}
        if cb_locator is not None:
            cb_extra_kw["locator"] = cb_locator
        if cb_formatter is not None:
            cb_extra_kw["formatter"] = cb_formatter

        eff_extend = (
            extend
            if extend is not None
            else (getattr(mappable, "extend", None) if mappable is not None else None)
        )
        eff_label = (
            label
            if label is not None
            else (
                getattr(mappable, "cbar_label", None) if mappable is not None else None
            )
        )
        cb_kw: dict[str, Any] = {
            "side": eff_side,
            "colormap": resolved_cmap,
            "vmin": resolved_vmin,
            "vmax": resolved_vmax,
            "label": eff_label,
            "ticks": eff_ticks,
            "width_pt": _coerce_colorbar_width_pt(width),
            "pad_pt": _coerce_unit_pt(pad),
            "extend": str(eff_extend).strip().lower()
            if eff_extend is not None
            else None,
            "length": eff_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": eff_length_frac,
            "draw_edges": bool(eff_draw_edges) if eff_draw_edges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": str(eff_tick_loc) if eff_tick_loc is not None else None,
            "tick_len_pt": _coerce_unit_pt(ticklen),
            "tick_dir": str(tickdir) if tickdir is not None else None,
            "minor_ticks": bool(minorticks) if minorticks is not None else None,
            "label_loc": str(labelloc) if labelloc is not None else None,
            "label_size": _coerce_fontsize_pt(labelsize),
            "tick_label_size": _coerce_fontsize_pt(ticklabelsize),
            "label_weight": str(labelweight) if labelweight is not None else None,
            "label_rotation": float(labelrotation)
            if labelrotation is not None
            else None,
            "extend_size_pt": _coerce_unit_pt(extendsize)
            if extendsize is not None
            else (float(extendfrac) * 72.0 if extendfrac is not None else None),
            "extend_rect": bool(extendrect) if extendrect is not None else None,
            "align": str(align) if align is not None else None,
            **cb_extra_kw,
        }
        target_key = (target_kind, axes_id, r0, r1, c0, c1)
        cb_id, slot_ref = self._handle_colorbar_queue(
            target_key=target_key,
            norm_loc=_normalize_guide_loc(eff_side, "r"),
            queue=bool(queue),
            cb_kw=cb_kw,
            explicit_cmap=(cmap is not None),
            explicit_vmin=(vmin is not None),
            explicit_vmax=(vmax is not None),
        )
        cb_ax = (
            self._axes[axes_id]
            if (axes_id is not None and 0 <= axes_id < len(self._axes))
            else (self._axes[0] if self._axes else None)
        )
        proxy = self._make_colorbar_proxy(cb_id, slot_ref, host_ax=cb_ax, fallback=self)
        if isinstance(mappable, Mappable):
            mappable._bind_colorbar(
                proxy,
                explicit_cmap=(cmap is not None),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
                explicit_norm=(norm is not None or levels is not None),
            )
        return proxy

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str = "b",
        handles: Sequence[Any] | None = None,
        labels: Sequence[Any] | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        axes_ids: Sequence[int] | None = None,
        order: str | None = None,
        center: bool | None = None,
        alphabetize: bool | None = None,
        reverse: bool | None = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        frame_alpha: float | None = None,
        framealpha: float | None = None,
        fancybox: bool | None = None,
        shadow: bool | None = None,
        align: str | None = None,
        columnspacing: float | str | None = None,
        pad: float | str | None = None,
        bbox_to_anchor: tuple[float, float]
        | tuple[float, float, float, float]
        | None = None,
        queue: bool = False,
        labelcolor: Any = None,
        **extra_kwargs: Any,
    ) -> Figure:
        """Add a figure-level or spanning legend across one or more subplots.

        Parameters
        ----------
        *args : Any
            Optional Matplotlib-style positional shorthands: ``(loc,)``, ``(handles,)``,
            ``(labels,)``, or ``(handles, labels)``.
        loc : LegendLoc or str, default 'b'
            Outer placement side (``"b"``, ``"t"``, ``"l"``, ``"r"``) or inset corner.
        handles : sequence, optional
            Explicit artist handles, :class:`Mappable`, :class:`Axes`, or
            :class:`LegendEntry` objects (auto-collected from subplots if omitted).
        labels : sequence of str, optional
            Override legend labels aligned with ``handles``.
        span : int or tuple of (int, int), optional
            Zero-based grid row/column index or inclusive span along the legend's edge.
        row : int or tuple of (int, int), optional
            Zero-based grid row index or inclusive row span for the legend.
        col : int or tuple of (int, int), optional
            Zero-based grid column index or inclusive column span for the legend.
        rows : int or tuple of (int, int), optional
            Alias for ``row`` specifying the legend's grid row span.
        cols : int or tuple of (int, int), optional
            Alias for ``col`` specifying the legend's grid column span.
        ax : Axes, int, sequence of (Axes or int), or AxesGrid, optional
            Subplot(s) to align the outer legend with and collect auto entries from.
        title : str, optional
            Optional header title displayed above the legend entries.
        ncols : int, optional
            Number of columns in the legend grid.
        ncol : int, optional
            Matplotlib-compatible alias for ``ncols``.
        frame : bool, optional
            Draw a background box and border around the legend.
        frameon : bool, optional
            Matplotlib-compatible alias for ``frame``.
        fontsize : float, optional
            Font size in points for legend labels.
        axes_ids : sequence of int, optional
            Explicit native axes IDs to collect labeled series entries from.
        order : {'C', 'F'}, optional
            Fill order for multi-column legends (row-major ``"C"`` or column-major ``"F"``).
        center : bool, optional
            Center incomplete final rows horizontally in multi-column legends.
        alphabetize : bool, optional
            Sort legend entries alphabetically by label text.
        reverse : bool, optional
            Reverse the order of legend entries.
        facecolor : str or RGBA tuple, optional
            Background fill color of the legend frame (hex/CSS string or RGBA tuple).
        edgecolor : str or RGBA tuple, optional
            Border stroke color of the legend frame (hex/CSS string or RGBA tuple).
        frame_alpha : float, optional
            Opacity in ``[0, 1]`` for the legend background frame.
        framealpha : float, optional
            Matplotlib-compatible alias for ``frame_alpha``.
        fancybox : bool, optional
            Use rounded corners on the legend frame when ``True``.
        shadow : bool, optional
            Draw a subtle drop shadow behind the legend box.
        align : {'center', 'left', 'right', 'top', 'bottom'}, optional
            Alignment of the outer legend along its edge.
        columnspacing : float or str, optional
            Horizontal spacing between legend columns in ems (numeric) or unit string.
        pad : float or str, optional
            Padding between the legend and adjacent axes in points or unit string.
        bbox_to_anchor : tuple of 2 or 4 floats, optional
            Explicit Matplotlib-style anchor point ``(x, y)`` or box ``(x, y, w, h)``.
        queue : bool, default False
            When ``True``, queue multiple legend calls targeting the same edge and
            merge their entries before layout/export.
        labelcolor : str, color, or sequence of color, optional
            Legend text color (Matplotlib semantics): a single color, one color per entry,
            or ``"linecolor"`` / ``"markerfacecolor"`` (``"mfc"``) /
            ``"markeredgecolor"`` (``"mec"``). Defaults to ``rc["legend.labelcolor"]``,
            then ``rc["text.color"]`` when modified.
        **extra_kwargs : Any
            Additional compatibility options such as ``label_color``.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 10.0, 120)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.0))
        >>> axs[0].plot(t, np.exp(-0.2 * t), color="#2563eb", label="Model A")
        >>> axs[1].plot(t, np.exp(-0.4 * t), color="#dc2626", label="Model B")
        >>> fig.legend(loc="b", ncols=2, frameon=False)
        >>> assert len(fig.to_svg()) > 0
        """
        from . import legends as _legends_mod

        alias_labelcolor = extra_kwargs.pop("label_color", None)
        if labelcolor is None:
            labelcolor = alias_labelcolor
        lc_spec = _legends_mod._effective_labelcolor(labelcolor)
        if len(args) == 1:
            if isinstance(args[0], str):
                loc = args[0]
            elif isinstance(args[0], (_ArtistHandle, Mappable, Axes, LegendEntry)):
                handles = [args[0]]
            elif (
                isinstance(args[0], (list, tuple))
                and len(args[0]) > 0
                and not all(isinstance(v, str) for v in args[0])
            ):
                handles = args[0]
            else:
                labels = args[0]
        elif len(args) == 2:
            handles, labels = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(
                f"legend() expected at most 2 positional arguments, got {len(args)}"
            )

        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            ax=ax,
            one_based=False,
        )
        cols_val = ncols if ncols is not None else ncol
        eff_frame = frameon if frameon is not None else frame
        eff_alpha = frame_alpha if frame_alpha is not None else framealpha

        entries = _build_legend_entries(handles=handles, labels=labels)
        if entries is not None:
            self._last_legend_entries = entries

        eff_leg_fs = (
            float(fontsize)
            if fontsize is not None
            else float(rc.get("legend.fontsize", rc["font.size"]))
        )
        eff_colspacing: float | None = None
        if columnspacing is not None:
            eff_colspacing = float(
                units(columnspacing, numeric="em", dest="pt", fontsize=eff_leg_fs)
            )
        eff_pad = _coerce_spacing_pt(pad)
        eff_bbox_anchor: tuple[float, float] | None = None
        eff_bbox_anchor_size: tuple[float, float] | None = None
        if bbox_to_anchor is not None:
            if isinstance(bbox_to_anchor, (tuple, list, np.ndarray)):
                arr_ba = list(bbox_to_anchor)
                if len(arr_ba) == 2:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                elif len(arr_ba) == 4:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                    eff_bbox_anchor_size = (float(arr_ba[2]), float(arr_ba[3]))
                else:
                    raise ValueError(
                        f"bbox_to_anchor must be a 2-tuple or 4-tuple, got length {len(arr_ba)}"
                    )
            else:
                raise TypeError(
                    f"bbox_to_anchor must be a 2-tuple or 4-tuple, got {type(bbox_to_anchor).__name__}"
                )

        leg_kw: dict[str, Any] = {
            "loc": loc,
            "title": title,
            "ncols": cols_val,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "fontsize": float(fontsize) if fontsize is not None else None,
            "auto_entries_from_axes_ids": list(axes_ids)
            if axes_ids is not None
            else None,
            "entries": entries,
            "order": str(order) if order is not None else None,
            "center": bool(center) if center is not None else None,
            "alphabetize": bool(alphabetize) if alphabetize is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "facecolor": _coerce_color_arg(facecolor),
            "edgecolor": _coerce_color_arg(edgecolor),
            "frame_alpha": float(eff_alpha) if eff_alpha is not None else None,
            "fancybox": bool(fancybox) if fancybox is not None else None,
            "shadow": bool(shadow) if shadow is not None else None,
            "align": str(align) if align is not None else None,
            "columnspacing": eff_colspacing,
            "pad": eff_pad,
            "bbox_to_anchor": eff_bbox_anchor,
            "bbox_to_anchor_size": eff_bbox_anchor_size,
        }
        if lc_spec is not None and lc_spec[0] == "single":
            leg_kw["label_color"] = lc_spec[1]
        target_key = (target_kind, axes_id, r0, r1, c0, c1)
        norm_loc = _normalize_guide_loc(loc, "b")
        try:
            before_id = self._handle.last_legend_id()
        except Exception:
            before_id = None
        self._handle_legend_queue(
            target_key=target_key,
            norm_loc=norm_loc,
            queue=bool(queue),
            leg_kw=leg_kw,
            auto_axes_id=axes_id,
        )
        if hasattr(self._handle, "legend_text_info"):
            queued_slot = (
                self._guide_queue.get(("legend", target_key, norm_loc))
                if queue
                else None
            )
            if queued_slot is not None:
                ref = _legends_mod._LegendRef(
                    self,
                    slot=queued_slot,
                    target_key=(target_key, norm_loc),
                    figure=self,
                )
            else:
                ref = _legends_mod._LegendRef.for_last_added(
                    self, before_id, figure=self
                )
            if lc_spec is not None and (lc_spec[0] != "single" or queued_slot):
                ref.apply_labelcolor(lc_spec)
            self._last_legend_ref = ref
        return self

    def get_texts(self) -> list[Any]:
        """Return live text proxies of the last figure legend's labels in display order.

        For example, ``fig.legend(); fig.get_texts()[0].set_color("w")`` recolors
        that legend entry directly in the figure specification.

        Returns
        -------
        list of LegendTextProxy
            Ordered text proxies for each label in the most recently added figure legend
            (empty list if no figure legend has been added).
        """
        from . import legends as _legends_mod

        ref = _legends_mod._legend_ref_for(self)
        if ref is None:
            return []
        return ref.texts() or []

    def get_legend(self) -> Any:
        """Return a live Matplotlib-style proxy of the last figure legend, or ``None``.

        Returns
        -------
        LegendProxy or None
            Proxy exposing ``get_texts()`` and legend styling hooks, or ``None`` if
            the figure has no figure-level legend yet.
        """
        from . import legends as _legends_mod

        return _legends_mod._legend_proxy_for(self)

    def entrylegend(self, entries: Any, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning legend from explicit :class:`LegendEntry` items.

        Parameters
        ----------
        entries : sequence of (LegendEntry or mapping)
            Explicit legend entry specifications defining label, color, marker, line
            style, hatch, or swatch geometry for each item.
        **kwargs : Any
            Placement and styling options forwarded to :meth:`Figure.legend`
            (such as ``loc``, ``ncols``, ``title``, ``frameon``, ``span``).

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.entrylegend(self, entries, **kwargs)  # type: ignore[return-value]

    def catlegend(self, labels: Any, colors: Any = None, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning categorical swatch legend.

        Parameters
        ----------
        labels : sequence of str or mapping
            Category label strings (or a ``dict[str, color]`` mapping labels directly
            to fill/stroke colors).
        colors : sequence of color, str, or Colormap, optional
            Explicit per-category colors or colormap name sampled across ``labels``.
        **kwargs : Any
            Additional legend builder options (``kind``, ``loc``, ``ncols``, ``title``,
            ``frameon``, ``handle_kw``) forwarded to :func:`plotato.legends.catlegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.catlegend(self, labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def numlegend(self, values: Any = None, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning numeric-level legend.

        Parameters
        ----------
        values : sequence of float, Mappable, or None, optional
            Numeric levels to sample colors/markers for, or a :class:`Mappable` whose
            scalar range and colormap are sampled automatically.
        **kwargs : Any
            Additional options (``n``, ``cmap``, ``fmt``, ``kind``, ``loc``, ``title``)
            forwarded to :func:`plotato.legends.numlegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.numlegend(self, values, **kwargs)  # type: ignore[return-value]

    def sizelegend(self, sizes: Any = None, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning marker-size legend.

        Parameters
        ----------
        sizes : sequence of float or None, optional
            Representative data or marker sizes to display in the legend (inferred
            automatically from scatter series when omitted).
        **kwargs : Any
            Additional options (``color``, ``marker``, ``fmt``, ``loc``, ``title``)
            forwarded to :func:`plotato.legends.sizelegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.sizelegend(self, sizes, **kwargs)  # type: ignore[return-value]

    def geolegend(
        self, entries_or_labels: Any, colors: Any = None, **kwargs: Any
    ) -> Figure:
        """Add a figure-level or spanning geographic or choropleth patch legend.

        Parameters
        ----------
        entries_or_labels : sequence of str, sequence of LegendEntry, or mapping
            Region/class names, ``LegendEntry`` items, or ``{label: color}`` mapping
            for choropleth or hatched geographic map classes.
        colors : sequence of color or str, optional
            Fill colors aligned with ``entries_or_labels`` when not embedded in entries.
        **kwargs : Any
            Additional options (``hatches``, ``loc``, ``ncols``, ``title``, ``frameon``)
            forwarded to :func:`plotato.legends.geolegend`.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        from . import legends as _legends

        return _legends.geolegend(self, entries_or_labels, colors=colors, **kwargs)  # type: ignore[return-value]
