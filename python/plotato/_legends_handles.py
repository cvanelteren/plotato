"""Artist handle extraction and flattening helpers for legends."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._spec_tree import find_axes_spec as _find_axes_spec_by_id
from .colors import Colormap, rgba_to_hex

_LOGGER = logging.getLogger("plotato")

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


def _rgba_dict_to_hex(col: object) -> str | None:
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
    cmap_name: object,
    custom_cmaps: Mapping[str, object] | None = None,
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
        except (KeyError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_legends_handles._extract_mappable_color: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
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
    pat: object,
    custom_cmaps: Mapping[str, object] | None = None,
) -> dict[str, object] | None:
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
    ser: object,
    custom_cmaps: Mapping[str, object] | None = None,
) -> dict[str, object] | None:
    """Convert a serialized Rust `SeriesSpec` dict into a legend entry dict."""
    if not isinstance(ser, Mapping) or len(ser) != 1:
        return None
    variant, inner = next(iter(ser.items()))
    if not isinstance(inner, Mapping):
        return None
    vlow = str(variant).strip().lower()
    entry: dict[str, object] = {}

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
    elif isinstance(ht, Mapping) and isinstance(ht.get("Custom"), Mapping):
        hc = ht["Custom"]
        sym = (
            "/" * int(hc.get("slash", 0))
            + "\\" * int(hc.get("backslash", 0))
            + "-" * int(hc.get("horizontal", 0))
            + "|" * int(hc.get("vertical", 0))
            + "." * int(hc.get("dots", 0))
        )
        if sym:
            entry["hatch"] = sym
    al = inner.get("alpha")
    if isinstance(al, (int, float, np.number)):
        entry["alpha"] = float(al)
    return entry


def _resolve_artist_handle_from_spec(
    h: Any,
    figure_spec_cache: dict[str, Any],
) -> dict[str, object]:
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
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to decode spec metadata for legend handles: %s", exc)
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
    ax: Axes | _AxesMixinHost,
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
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to decode figure spec for legend extraction: %s", exc)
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


def _is_artist_handle_obj(obj: object) -> bool:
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


def _unwrap_single_handle(item: object) -> object:
    while isinstance(item, list) and len(item) == 1:
        item = item[0]
    return item


def _flatten_legend_handles(
    handles: Sequence[object],
) -> tuple[list[object], bool, int | None]:
    """Flatten nested lists / `_ArtistList`s into handles while preserving composite `tuple`s.

    Returns `(flat_handles, had_multi_row_sublists, max_row_len)`.
    """
    out: list[object] = []
    had_multi_sublist = False
    max_row_len: int | None = None

    def _visit(item: object) -> None:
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
