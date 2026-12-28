"""Legend entry serialization from handles and axes specifications."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._legends_handles import (
    _coerce_handle_color,
    _extract_axes_last_series_entry,
    _extract_mappable_color,
    _flatten_legend_handles,
    _is_artist_handle_obj,
    _LegendEntriesList,
    _resolve_artist_handle_from_spec,
    _unwrap_single_handle,
)


def _handle_to_entry_dict(
    h: Any,
    *,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert any artist handle, tuple of handles, Mappable, Axes, or LegendEntry to a Rust entry dict."""
    cache = figure_spec_cache if figure_spec_cache is not None else {}
    h = _unwrap_single_handle(h)

    if isinstance(h, tuple):
        flat_subs = []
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

    to_dict_fn = getattr(h, "to_dict", None)
    if callable(to_dict_fn):
        raw_d = to_dict_fn()
        if isinstance(raw_d, Mapping):
            return dict(raw_d)
    if isinstance(h, Mapping):
        return dict(h)
    if type(h).__name__ == "Mappable" or (
        hasattr(h, "colormap") and hasattr(h, "vmin") and hasattr(h, "vmax")
    ):
        col = _extract_mappable_color(getattr(h, "colormap", None))
        d = {"color": col, "kind": "patch"}
        lbl = getattr(h, "label", None)
        if lbl is not None and str(lbl) and not str(lbl).startswith("_"):
            d["label"] = str(lbl)
        return d
    if hasattr(h, "_handle") and hasattr(h, "_id") and hasattr(h, "plot"):
        return _extract_axes_last_series_entry(h, figure_spec_cache=cache)

    d = {}
    is_mp_artist = _is_artist_handle_obj(h)
    spec_fallback = {}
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
    handles: Sequence[object] | None = None,
    labels: Sequence[object] | None = None,
) -> list[dict[str, Any]] | None:
    """Build Rust-compatible legend entry dicts from handles and/or labels without leaking object reprs."""
    if handles is None and labels is None:
        return None
    cache: dict[str, object] = {}
    entries = []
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
            to_dict_fn = getattr(lbl, "to_dict", None)
            if callable(to_dict_fn):
                raw_d = to_dict_fn()
                if isinstance(raw_d, Mapping):
                    entries.append(dict(raw_d))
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
