"""Matplotlib-compatible ``LineCollection`` rendering and live-mutation sync helpers."""

from __future__ import annotations

import logging
import math
from typing import Any, TYPE_CHECKING

import numpy as np

from ._bridge import axes_bridge, figure_bridge
from ._patches_coerce import (
    _coerce_color,
    _is_none_color,
    _needs_point_transform,
    _normalize_linestyle,
    _transform_points,
)
from ._patches_emit import (
    _coerce_zorder,
    _extract_artist_transform,
    _is_visible,
    _record_label,
)
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_with_host

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

_LOGGER = logging.getLogger("plotato")
_BATCH_UNIFORM_THRESHOLD = 256
_DEFAULT_LINE_COLOR = "#1f77b4"


def _is_line_collection(obj: object) -> bool:
    """Return whether ``obj`` is a Matplotlib ``LineCollection`` or duck-typed equivalent."""
    if obj is None:
        return False
    cls = type(obj)
    if cls.__name__ == "LineCollection":
        return True
    if any(base.__name__ == "LineCollection" for base in cls.__mro__):
        return True
    return callable(getattr(obj, "get_segments", None))


def _coerce_capstyle(raw: object) -> str | None:
    """Normalize Matplotlib ``capstyle`` to Plotato's accepted string spec."""
    if raw is None:
        return None
    s = str(raw).strip().lower()
    if s in ("butt", "round", "square", "projecting"):
        return s
    return None


def _capstyle_to_serde(cap: str | None) -> str | None:
    """Map normalized capstyle string to Rust ``LineCap`` serde variant."""
    if cap is None:
        return None
    s = cap.strip().lower()
    if s == "round":
        return "Round"
    if s in ("square", "projecting"):
        return "Square"
    if s == "butt":
        return "Butt"
    return None


def _linestyle_to_serde(ls: str | None) -> str:
    """Map Plotato linestyle token to Rust ``LineStyle`` serde variant."""
    if ls is None or ls == "-":
        return "Solid"
    if ls == "--":
        return "Dashed"
    if ls == ":":
        return "Dotted"
    if ls == "-.":
        return "DashDot"
    if ls == "none":
        return "None"
    return "Solid"


def _resolve_segment_linestyle(
    raw_ls: object,
) -> tuple[str, list[float] | None, float | None]:
    """Decode a single Matplotlib ``LineCollection`` linestyle entry.

    Returns ``(linestyle_token, dash_pattern_pt, dash_offset_pt)``.
    """
    if raw_ls is None:
        return ("-", None, None)
    if isinstance(raw_ls, str):
        norm = _normalize_linestyle(raw_ls)
        return (norm if norm is not None else "-", None, None)
    if isinstance(raw_ls, (tuple, list)) and len(raw_ls) == 2:
        offset, dashes = raw_ls
        if dashes is None:
            return ("-", None, None)
        if isinstance(dashes, (tuple, list, np.ndarray)):
            pat = [
                float(v)
                for v in np.asarray(dashes, dtype=np.float64).ravel()
                if math.isfinite(float(v)) and float(v) > 0.0
            ]
            if not pat:
                return ("-", None, None)
            off_val: float | None = None
            try:
                off_f = float(offset)
                if math.isfinite(off_f) and abs(off_f) > 1e-9:
                    off_val = off_f
            except (TypeError, ValueError):
                off_val = None
            return ("--", pat, off_val)
    return ("-", None, None)


def _rgba_to_hex_and_alpha(
    rgba: tuple[float, float, float, float],
) -> tuple[str, float]:
    r = round(float(np.clip(rgba[0], 0.0, 1.0)) * 255.0)
    g = round(float(np.clip(rgba[1], 0.0, 1.0)) * 255.0)
    b = round(float(np.clip(rgba[2], 0.0, 1.0)) * 255.0)
    a = float(np.clip(rgba[3], 0.0, 1.0))
    return (f"#{r:02x}{g:02x}{b:02x}", a)


def _resolve_collection_colors(
    collection: Any, n_segments: int
) -> list[tuple[str, float]]:
    """Resolve per-segment ``(hex_rgb, alpha)`` pairs for a ``LineCollection``."""
    from .colors import parse_color_rgba

    get_alpha = getattr(collection, "get_alpha", None)
    raw_alpha = (
        get_alpha() if callable(get_alpha) else getattr(collection, "alpha", None)
    )
    coll_alpha: float | None = None
    if raw_alpha is not None:
        a_arr = np.asarray(raw_alpha, dtype=np.float64).ravel()
        if a_arr.size == 1 and math.isfinite(float(a_arr[0])):
            coll_alpha = float(np.clip(float(a_arr[0]), 0.0, 1.0))

    # 1. For Matplotlib collections, `update_scalarmappable()` applies exact Matplotlib
    # precedence across `set_array` / `set_cmap` / `set_clim` / `set_norm` / `set_color`
    # / `set_alpha` directly into `get_colors()`.
    update_sm = getattr(collection, "update_scalarmappable", None)
    if callable(update_sm):
        try:
            update_sm()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "_patches_collections._resolve_collection_colors: update_scalarmappable suppressed %s: %s",
                type(exc).__name__,
                exc,
            )
    else:
        # Duck-typed ScalarMappable fallback without `update_scalarmappable()`.
        get_arr = getattr(collection, "get_array", None)
        arr_raw = get_arr() if callable(get_arr) else None
        if arr_raw is not None:
            arr_np = (
                np.ma.asarray(arr_raw)
                if isinstance(arr_raw, np.ma.MaskedArray)
                else np.asarray(arr_raw)
            )
            if arr_np.size > 0:
                to_rgba_fn = getattr(collection, "to_rgba", None)
                if callable(to_rgba_fn):
                    rgba_arr = np.asarray(
                        to_rgba_fn(arr_np, alpha=coll_alpha), dtype=np.float64
                    ).reshape(-1, 4)
                    if rgba_arr.shape[0] > 0:
                        palette = [
                            _rgba_to_hex_and_alpha(
                                (
                                    float(row[0]),
                                    float(row[1]),
                                    float(row[2]),
                                    float(row[3]),
                                )
                            )
                            for row in rgba_arr
                        ]
                        return [palette[i % len(palette)] for i in range(n_segments)]

    # 2. Read resolved colors / edgecolors.
    raw_cols: Any = None
    for getter_name in ("get_colors", "get_edgecolors", "get_color", "get_edgecolor"):
        getter = getattr(collection, getter_name, None)
        if callable(getter):
            cand: Any = getter()
            if cand is not None:
                try:
                    if len(cand) > 0:
                        raw_cols = cand
                        break
                except TypeError:
                    raw_cols = cand
                    break

    is_mpl_collection = callable(getattr(collection, "is_transform_set", None))
    palette_explicit: list[tuple[str, float]] = []

    if raw_cols is not None:
        if isinstance(raw_cols, str):
            raw_list: list[object] = [raw_cols]
        elif isinstance(raw_cols, np.ndarray):
            if raw_cols.ndim == 2 and raw_cols.shape[1] in (3, 4):
                for row in raw_cols:
                    r_f = float(row[0])
                    g_f = float(row[1])
                    b_f = float(row[2])
                    a_f = float(row[3]) if raw_cols.shape[1] == 4 else 1.0
                    if raw_cols.shape[1] == 3 and coll_alpha is not None:
                        a_f *= coll_alpha
                    elif (
                        raw_cols.shape[1] == 4
                        and not is_mpl_collection
                        and coll_alpha is not None
                    ):
                        a_f *= coll_alpha
                    palette_explicit.append(
                        _rgba_to_hex_and_alpha((r_f, g_f, b_f, a_f))
                    )
                raw_list = []
            elif raw_cols.ndim == 1 and raw_cols.size in (3, 4):
                raw_list = [raw_cols]
            else:
                raw_list = list(raw_cols)
        elif isinstance(raw_cols, (list, tuple)):
            if len(raw_cols) in (3, 4) and all(
                isinstance(v, (int, float, np.number)) for v in raw_cols
            ):
                raw_list = [raw_cols]
            else:
                raw_list = list(raw_cols)
        else:
            raw_list = [raw_cols]

        for item in raw_list:
            if isinstance(item, (tuple, list, np.ndarray)):
                arr_c = np.asarray(item, dtype=np.float64).ravel()
                if arr_c.size in (3, 4):
                    a_f = float(arr_c[3]) if arr_c.size == 4 else 1.0
                    if arr_c.size == 3 and coll_alpha is not None:
                        a_f *= coll_alpha
                    elif (
                        arr_c.size == 4
                        and not is_mpl_collection
                        and coll_alpha is not None
                    ):
                        a_f *= coll_alpha
                    palette_explicit.append(
                        _rgba_to_hex_and_alpha(
                            (float(arr_c[0]), float(arr_c[1]), float(arr_c[2]), a_f)
                        )
                    )
                    continue
            cs = _coerce_color(item)
            if cs is None or _is_none_color(cs):
                palette_explicit.append(("none", 0.0))
            else:
                r, g, b, base_a = parse_color_rgba(cs)
                eff_a = base_a if coll_alpha is None else base_a * coll_alpha
                palette_explicit.append(_rgba_to_hex_and_alpha((r, g, b, eff_a)))

    if not palette_explicit:
        eff_a = 1.0 if coll_alpha is None else coll_alpha
        palette_explicit = [(_DEFAULT_LINE_COLOR, eff_a)]

    return [palette_explicit[i % len(palette_explicit)] for i in range(n_segments)]


def _resolve_collection_linewidths(collection: Any, n_segments: int) -> list[float]:
    raw_lws: Any = None
    for getter_name in ("get_linewidths", "get_linewidth"):
        getter = getattr(collection, getter_name, None)
        if callable(getter):
            raw_lws = getter()
            break
    if raw_lws is None:
        return [1.5] * n_segments
    arr = np.asarray(raw_lws, dtype=np.float64).ravel()
    vals = [float(v) for v in arr if math.isfinite(float(v))]
    if not vals:
        vals = [1.5]
    return [vals[i % len(vals)] for i in range(n_segments)]


def _resolve_collection_linestyles(
    collection: Any, n_segments: int
) -> list[tuple[str, list[float] | None, float | None]]:
    raw_ls: Any = None
    for getter_name in ("get_linestyles", "get_linestyle"):
        getter = getattr(collection, getter_name, None)
        if callable(getter):
            raw_ls = getter()
            break
    if raw_ls is None:
        return [("-", None, None)] * n_segments
    if isinstance(raw_ls, str):
        parsed = [_resolve_segment_linestyle(raw_ls)]
    elif (
        isinstance(raw_ls, tuple)
        and len(raw_ls) == 2
        and isinstance(raw_ls[0], (int, float, np.number))
    ):
        parsed = [_resolve_segment_linestyle(raw_ls)]
    else:
        parsed = [_resolve_segment_linestyle(item) for item in raw_ls]
    if not parsed:
        parsed = [("-", None, None)]
    return [parsed[i % len(parsed)] for i in range(n_segments)]


def _transform_segment_points(
    ax: Axes | _AxesMixinHost,
    seg_arr: np.ndarray,
    transform: Any,
    needs_tf: bool,
) -> tuple[list[float], list[float]]:
    """Extract NaN-safe ``(xs, ys)`` lists for one segment, applying ``transform`` if set."""
    if not needs_tf:
        xs = [float(v) for v in seg_arr[:, 0]]
        ys = [float(v) for v in seg_arr[:, 1]]
        return (xs, ys)
    xs_out: list[float] = []
    ys_out: list[float] = []
    finite_idx: list[int] = []
    finite_pts: list[tuple[float, float]] = []
    for i in range(seg_arr.shape[0]):
        xv = float(seg_arr[i, 0])
        yv = float(seg_arr[i, 1])
        if math.isfinite(xv) and math.isfinite(yv):
            finite_idx.append(i)
            finite_pts.append((xv, yv))
        xs_out.append(math.nan)
        ys_out.append(math.nan)
    if finite_pts:
        mapped = _transform_points(ax, finite_pts, transform)
        for idx, (mx, my) in zip(finite_idx, mapped):
            xs_out[idx] = float(mx)
            ys_out[idx] = float(my)
    return (xs_out, ys_out)


def _extract_line_collection_specs(
    ax: Axes | _AxesMixinHost,
    collection: Any,
    *,
    autolim: bool,
) -> tuple[list[dict[str, Any]], tuple[Any, ...]]:
    """Build resolved per-segment line specs and a compact equality signature."""
    visible = _is_visible(collection)
    get_segs = getattr(collection, "get_segments", None)
    raw_segs_obj: Any = get_segs() if callable(get_segs) else []
    raw_segs: list[Any] = list(raw_segs_obj) if raw_segs_obj is not None else []
    n_segs = len(raw_segs)

    transform = _extract_artist_transform(collection)
    needs_tf = _needs_point_transform(ax, transform)
    exclude_bounds = needs_tf or (not autolim)

    get_z = getattr(collection, "get_zorder", None)
    raw_z = get_z() if callable(get_z) else getattr(collection, "zorder", 2)
    zorder = _coerce_zorder(raw_z)
    if zorder is None:
        zorder = 2

    get_cap = getattr(collection, "get_capstyle", None)
    capstyle = _coerce_capstyle(
        get_cap() if callable(get_cap) else getattr(collection, "capstyle", None)
    )

    if n_segs == 0:
        sig = (visible, 0, zorder, capstyle, exclude_bounds)
        return ([], sig)

    colors = _resolve_collection_colors(collection, n_segs)
    lws = _resolve_collection_linewidths(collection, n_segs)
    lss = _resolve_collection_linestyles(collection, n_segs)

    specs: list[dict[str, Any]] = []
    sig_items: list[tuple[Any, ...]] = []
    for i, seg in enumerate(raw_segs):
        seg_arr = np.asarray(seg, dtype=np.float64)
        if seg_arr.ndim != 2 or seg_arr.shape[1] < 2 or seg_arr.shape[0] < 2:
            xs, ys = [], []
        else:
            xs, ys = _transform_segment_points(ax, seg_arr, transform, needs_tf)
            if not any(math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys)):
                xs, ys = [], []

        col_hex, eff_alpha = colors[i]
        lw = lws[i]
        ls_tok, dash_pat, dash_off = lss[i]

        seg_visible = (
            visible
            and len(xs) >= 2
            and not _is_none_color(col_hex)
            and eff_alpha > 0.0
            and lw > 0.0
            and ls_tok != "none"
        )
        emit_x = xs if seg_visible else []
        emit_y = ys if seg_visible else []

        specs.append(
            {
                "x": emit_x,
                "y": emit_y,
                "color": col_hex
                if not _is_none_color(col_hex)
                else _DEFAULT_LINE_COLOR,
                "linewidth": lw if lw > 0.0 else 0.0,
                "linestyle": ls_tok,
                "dash_pattern": dash_pat,
                "dash_offset": dash_off,
                "capstyle": capstyle,
                "alpha": eff_alpha,
                "zorder": zorder,
                "exclude_from_bounds": exclude_bounds,
            }
        )
        sig_items.append(
            (
                tuple(None if not math.isfinite(v) else round(v, 9) for v in emit_x),
                tuple(None if not math.isfinite(v) else round(v, 9) for v in emit_y),
                col_hex,
                round(lw, 6),
                ls_tok,
                tuple(round(v, 6) for v in dash_pat) if dash_pat else None,
                None if dash_off is None else round(dash_off, 6),
                capstyle,
                round(eff_alpha, 6),
                zorder,
                exclude_bounds,
            )
        )

    # Batch large uniform-style collections into a single NaN-separated series for speed.
    if len(specs) > _BATCH_UNIFORM_THRESHOLD:
        first_style = (
            specs[0]["color"],
            specs[0]["linewidth"],
            specs[0]["linestyle"],
            tuple(specs[0]["dash_pattern"]) if specs[0]["dash_pattern"] else None,
            specs[0]["dash_offset"],
            specs[0]["capstyle"],
            specs[0]["alpha"],
            specs[0]["zorder"],
            specs[0]["exclude_from_bounds"],
        )
        all_same = all(
            (
                s["color"],
                s["linewidth"],
                s["linestyle"],
                tuple(s["dash_pattern"]) if s["dash_pattern"] else None,
                s["dash_offset"],
                s["capstyle"],
                s["alpha"],
                s["zorder"],
                s["exclude_from_bounds"],
            )
            == first_style
            for s in specs[1:]
        )
        if all_same:
            bx: list[float] = []
            by: list[float] = []
            for s in specs:
                if s["x"]:
                    if bx:
                        bx.append(math.nan)
                        by.append(math.nan)
                    bx.extend(s["x"])
                    by.extend(s["y"])
            batched = dict(specs[0])
            batched["x"] = bx
            batched["y"] = by
            specs = [batched]

    return (specs, (visible, needs_tf, tuple(sig_items)))


def _spec_entry_to_line_json(spec: dict[str, Any]) -> dict[str, Any]:
    """Build a Rust ``Series::Line`` JSON object from a resolved segment spec."""
    from .colors import parse_color_rgba

    r, g, b, _ = parse_color_rgba(spec["color"])
    line_dict: dict[str, Any] = {
        "x": [None if not math.isfinite(v) else float(v) for v in spec["x"]],
        "y": [None if not math.isfinite(v) else float(v) for v in spec["y"]],
        "label": None,
        "color": {"r": float(r), "g": float(g), "b": float(b), "a": 1.0},
        "linewidth": float(spec["linewidth"]),
        "linestyle": _linestyle_to_serde(spec["linestyle"]),
        "dash_pattern": spec["dash_pattern"],
        "dash_offset": spec["dash_offset"],
        "capstyle": _capstyle_to_serde(spec["capstyle"]),
        "marker": "None",
        "markersize": 6.0,
        "markerfacecolor": None,
        "markeredgecolor": None,
        "markeredgewidth": None,
        "alpha": float(spec["alpha"]),
        "step": "None",
        "zorder": int(spec["zorder"]),
    }
    if spec["exclude_from_bounds"]:
        line_dict["exclude_from_bounds"] = True
    return {"Line": line_dict}


def _draw_line_collection(
    ax: Axes | _AxesMixinHost,
    collection: Any,
    *,
    autolim: bool = True,
) -> Any:
    """Emit a ``LineCollection`` onto ``ax`` and register it for live post-hoc sync."""
    _record_label(ax, collection)
    specs, sig = _extract_line_collection_specs(ax, collection, autolim=autolim)
    bridge = axes_bridge(ax)
    series_indices: list[int] = []
    for sp in specs:
        idx = bridge.add_line(
            sp["x"],
            sp["y"],
            label=None,
            color=sp["color"],
            linewidth=sp["linewidth"],
            linestyle=sp["linestyle"],
            dash_pattern=sp["dash_pattern"],
            dash_offset=sp["dash_offset"],
            capstyle=sp["capstyle"],
            alpha=sp["alpha"],
            zorder=sp["zorder"],
            exclude_from_bounds=sp["exclude_from_bounds"],
        )
        series_indices.append(int(idx))

    record = {
        "collection": collection,
        "autolim": bool(autolim),
        "owner_handle": bridge.current_handle(),
        "series_indices": series_indices,
        "last_signature": sig,
    }
    live_list = getattr(ax, "_live_line_collections", None)
    if live_list is None:
        live_list = []
        setattr(ax, "_live_line_collections", live_list)
    live_list.append(record)

    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_live_collection_axes", None)
        if tracked is None:
            tracked = []
            fig._live_collection_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)
    return collection


def sync_line_collections_in_spec(fig: Any) -> bool:
    """Synchronize post-hoc mutations on live ``LineCollection`` artists into Rust ``FigureSpec``."""
    fb = figure_bridge(fig)
    raw_fig_handle = fb.raw_handle()
    if raw_fig_handle is None:
        return False

    candidates: list[Any] = []
    seen_ids: set[int] = set()
    for group in (
        getattr(fig, "_live_collection_axes", None) or (),
        getattr(fig, "_axes", None) or (),
    ):
        for ax in group:
            if id(ax) not in seen_ids and getattr(ax, "_live_line_collections", None):
                seen_ids.add(id(ax))
                candidates.append(ax)
    if not candidates:
        return False

    updates: list[
        tuple[Any, dict[str, Any], list[dict[str, Any]], tuple[Any, ...]]
    ] = []
    for ax in candidates:
        for rec in getattr(ax, "_live_line_collections", ()):
            rec_raw = getattr(rec.get("owner_handle"), "_raw", rec.get("owner_handle"))
            if rec_raw is not raw_fig_handle:
                continue
            new_specs, new_sig = _extract_line_collection_specs(
                ax, rec["collection"], autolim=bool(rec["autolim"])
            )
            if new_sig != rec.get("last_signature"):
                updates.append((ax, rec, new_specs, new_sig))

    if not updates:
        return False

    try:
        spec_doc = fb.spec_dict()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode spec JSON for LineCollection sync: %s", exc)
        return False

    changed = False
    for ax, rec, new_specs, new_sig in updates:
        ax_spec, _, _ = _find_axes_spec_with_host(spec_doc, int(ax._id))
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        if not isinstance(series_list, list):
            series_list = []
            ax_spec["series"] = series_list

        indices: list[int] = rec["series_indices"]
        for i, sp in enumerate(new_specs):
            line_obj = _spec_entry_to_line_json(sp)
            if i < len(indices) and 0 <= indices[i] < len(series_list):
                series_list[indices[i]] = line_obj
            else:
                new_idx = len(series_list)
                series_list.append(line_obj)
                indices.append(new_idx)
            changed = True

        # Blank out any leftover slots if segment count shrank or collection became empty.
        for j in range(len(new_specs), len(indices)):
            slot_idx = indices[j]
            if (
                0 <= slot_idx < len(series_list)
                and isinstance(series_list[slot_idx], dict)
                and isinstance(series_list[slot_idx].get("Line"), dict)
            ):
                series_list[slot_idx]["Line"]["x"] = []
                series_list[slot_idx]["Line"]["y"] = []
                changed = True

        rec["last_signature"] = new_sig

    if changed:
        fb.restore_spec_dict(spec_doc)
    return changed
