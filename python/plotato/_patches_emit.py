"""Low-level patch style extraction, index allocation, and polygon emission."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._patches_base import Patch
from ._patches_coerce import (
    _coerce_color,
    _is_none_color,
    _normalize_hatch,
    _normalize_linestyle,
)
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_and_host

_LOGGER = logging.getLogger("plotato")

# ---------------------------------------------------------------------------
# Style extraction and low-level backend emission
# ---------------------------------------------------------------------------


def _coerce_zorder(raw_z: Any) -> int | None:
    """Normalize a patch zorder to an integer layer (matching `SeriesSpec.zorder: i32`)."""
    if raw_z is None:
        return None
    try:
        z = float(raw_z)
        if math.isfinite(z):
            return round(z)
    except (TypeError, ValueError) as _exc:
        _LOGGER.debug(
            "_patches_emit._coerce_zorder: suppressed %s: %s", type(_exc).__name__, _exc
        )
    return None


def _extract_artist_transform(artist: object) -> Any:
    """Extract a user-configured coordinate transform from a Plotato or Matplotlib artist.

    Matplotlib ``Patch`` subclasses return an unset internal transform (e.g.
    ``CompositeGenericTransform`` / ``Affine2D`` / ``IdentityTransform``) from
    ``get_transform()`` even when ``is_transform_set()`` is ``False``, and compose
    ``get_patch_transform() + get_data_transform()`` when a transform IS set.
    Prefer ``get_data_transform()`` when available and treat unset or identity
    transforms as ``None`` (data coordinates).
    """
    is_tf_set = getattr(artist, "is_transform_set", None)
    if callable(is_tf_set) and not is_tf_set():
        return None
    get_data_tf = getattr(artist, "get_data_transform", None)
    if callable(get_data_tf):
        tf = get_data_tf()
    else:
        get_tf = getattr(artist, "get_transform", None)
        tf = get_tf() if callable(get_tf) else getattr(artist, "transform", None)
    if tf is None:
        return None
    if type(tf).__name__ == "IdentityTransform":
        return None
    return tf


def _extract_patch_style(patch: Any) -> dict[str, Any]:
    """Extract normalized styling from a Plotato Patch or duck-typed Matplotlib Patch."""
    if isinstance(patch, Patch):
        fill = patch._fill
        fc = "none" if not fill else _coerce_color(patch._facecolor)
        ec = _coerce_color(patch._edgecolor)
        lw = patch._linewidth
        ls = _normalize_linestyle(patch._linestyle)
        raw_alpha = patch._alpha
        if raw_alpha is None:
            alpha = 1.0
        else:
            alpha = 0.0 if raw_alpha < 0.0 else (1.0 if raw_alpha > 1.0 else raw_alpha)
        hatch = _normalize_hatch(patch._hatch)
        raw_z = patch._zorder
        zorder = round(raw_z) if (raw_z is not None and math.isfinite(raw_z)) else 1
        transform = patch._transform
        if transform is not None and type(transform).__name__ == "IdentityTransform":
            transform = None
        if ls == "none" or (lw is not None and lw <= 0.0):
            ec = "none"
            lw = 0.0
        return {
            "fill": fill,
            "facecolor": fc,
            "edgecolor": ec,
            "linewidth": lw,
            "linestyle": ls,
            "alpha": alpha,
            "hatch": hatch,
            "zorder": zorder,
            "transform": transform,
        }

    get_fill = getattr(patch, "get_fill", None)
    fill = (
        bool(get_fill()) if callable(get_fill) else bool(getattr(patch, "fill", True))
    )

    get_fc = getattr(patch, "get_facecolor", None)
    raw_fc = get_fc() if callable(get_fc) else getattr(patch, "facecolor", None)
    fc = "none" if not fill else _coerce_color(raw_fc)

    get_ec = getattr(patch, "get_edgecolor", None)
    raw_ec = get_ec() if callable(get_ec) else getattr(patch, "edgecolor", None)
    ec = _coerce_color(raw_ec)

    get_lw = getattr(patch, "get_linewidth", None)
    raw_lw = get_lw() if callable(get_lw) else getattr(patch, "linewidth", None)
    lw = None if raw_lw is None else float(np.asarray(raw_lw, dtype=np.float64))

    get_ls = getattr(patch, "get_linestyle", None)
    raw_ls = get_ls() if callable(get_ls) else getattr(patch, "linestyle", None)
    ls = _normalize_linestyle(raw_ls)

    get_alpha = getattr(patch, "get_alpha", None)
    raw_alpha = get_alpha() if callable(get_alpha) else getattr(patch, "alpha", None)
    alpha = (
        1.0
        if raw_alpha is None
        else float(np.clip(float(np.asarray(raw_alpha, dtype=np.float64)), 0.0, 1.0))
    )

    # Matplotlib `Patch.get_facecolor()` and `Patch.get_edgecolor()` already fold the
    # artist's scalar `alpha` into channel 3 of their RGBA 4-tuple return values.
    # Avoid multiplying alpha a second time in the Rust backend.
    if (
        callable(getattr(patch, "is_transform_set", None))
        and isinstance(raw_fc, (tuple, list, np.ndarray))
        and len(raw_fc) == 4
        and isinstance(raw_ec, (tuple, list, np.ndarray))
        and len(raw_ec) == 4
    ):
        alpha = 1.0

    get_hatch = getattr(patch, "get_hatch", None)
    raw_hatch = get_hatch() if callable(get_hatch) else getattr(patch, "hatch", None)
    hatch = _normalize_hatch(raw_hatch)

    get_zorder = getattr(patch, "get_zorder", None)
    raw_z = get_zorder() if callable(get_zorder) else getattr(patch, "zorder", None)
    zorder = _coerce_zorder(raw_z)
    if zorder is None:
        zorder = 1

    transform = _extract_artist_transform(patch)

    if ls == "none" or (lw is not None and lw <= 0.0):
        ec = "none"
        lw = 0.0

    return {
        "fill": fill,
        "facecolor": fc,
        "edgecolor": ec,
        "linewidth": lw,
        "linestyle": ls,
        "alpha": alpha,
        "hatch": hatch,
        "zorder": zorder,
        "transform": transform,
    }


def _next_patch_idx(ax: Axes | _AxesMixinHost) -> int | None:
    handle = getattr(ax, "_handle", None)
    if handle is None or not (
        hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json")
    ):
        return None
    try:
        import json as _json

        raw_json = (
            handle.spec_meta_json()
            if hasattr(handle, "spec_meta_json")
            else handle.to_json()
        )
        cur_spec = _json.loads(raw_json)
        ax_entry, _, _ = _find_axes_spec_and_host(cur_spec, int(ax._id))
        if ax_entry is not None and isinstance(ax_entry.get("patches"), list):
            return len(ax_entry["patches"])
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to count axes patches from spec metadata: %s", exc)
        return None
    return None


def _next_series_idx(ax: Axes | _AxesMixinHost) -> int | None:
    handle = getattr(ax, "_handle", None)
    if handle is None or not (
        hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json")
    ):
        return None
    try:
        import json as _json

        raw_json = (
            handle.spec_meta_json()
            if hasattr(handle, "spec_meta_json")
            else handle.to_json()
        )
        cur_spec = _json.loads(raw_json)
        ax_entry, _, _ = _find_axes_spec_and_host(cur_spec, int(ax._id))
        if ax_entry is not None and isinstance(ax_entry.get("series"), list):
            return len(ax_entry["series"])
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to count axes series from spec metadata: %s", exc)
        return None
    return None


def _register_transformed_patch_record(
    ax: Axes | _AxesMixinHost, record: dict[str, object]
) -> None:
    """Attach a live non-data-transform patch/line record on ``ax`` for post-layout sync."""
    if not hasattr(ax, "_transformed_patches"):
        ax._transformed_patches = []
    ax._transformed_patches.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_transformed_patch_axes", None)
        if tracked is None:
            tracked = []
            fig._transformed_patch_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _emit_closed_polygon(
    ax: Axes | _AxesMixinHost,
    pts: Sequence[tuple[float, float]],
    style: dict[str, Any],
    *,
    raw_pts: Sequence[tuple[float, float]] | None = None,
    exclude_from_bounds: bool = False,
) -> None:
    if len(pts) < 3:
        return
    arr = np.asarray(pts, dtype=np.float64)
    ls = style["linestyle"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    fc = style["facecolor"]
    alpha = style["alpha"]
    hatch = style["hatch"]

    dashed = (
        ls not in (None, "-", "none")
        and not _is_none_color(ec)
        and (lw is None or lw > 0.0)
    )
    patch_idx: int | None = None
    line_idx: int | None = None
    bridge = axes_bridge(ax)
    if not dashed:
        if exclude_from_bounds and raw_pts is not None:
            patch_idx = _next_patch_idx(ax)
        bridge.add_polygon(
            arr,
            facecolor=fc,
            edgecolor=ec,
            edgewidth=lw,
            alpha=alpha,
            hatch=hatch,
            zorder=style["zorder"],
            exclude_from_bounds=exclude_from_bounds,
        )
        if exclude_from_bounds and raw_pts is not None and patch_idx is not None:
            _register_transformed_patch_record(
                ax,
                {
                    "owner_handle": getattr(ax, "_handle", None),
                    "layout_key": None,
                    "raw_pts": [(float(p[0]), float(p[1])) for p in raw_pts],
                    "transform": style["transform"],
                    "patch_idx": patch_idx,
                    "line_idx": None,
                    "closed_line": False,
                },
            )
        return

    # Non-solid edge: draw fill-only polygon (if filled/hatched) + dashed closed border.
    if not _is_none_color(fc) or hatch is not None:
        if exclude_from_bounds and raw_pts is not None:
            patch_idx = _next_patch_idx(ax)
        bridge.add_polygon(
            arr,
            facecolor=fc,
            edgecolor="none",
            edgewidth=0.0,
            alpha=alpha,
            hatch=hatch,
            zorder=style["zorder"],
            exclude_from_bounds=exclude_from_bounds,
        )
    closed_x = np.append(arr[:, 0], arr[0, 0])
    closed_y = np.append(arr[:, 1], arr[0, 1])
    line_idx = bridge.add_line(
        closed_x,
        closed_y,
        label=None,
        color=ec if ec is not None else "#000000",
        linewidth=lw if lw is not None else 1.0,
        linestyle=ls,
        alpha=alpha,
        zorder=style["zorder"] if style["zorder"] is not None else 1,
        exclude_from_bounds=exclude_from_bounds,
    )
    if (
        exclude_from_bounds
        and raw_pts is not None
        and (patch_idx is not None or line_idx is not None)
    ):
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": [(float(p[0]), float(p[1])) for p in raw_pts],
                "transform": style["transform"],
                "patch_idx": patch_idx,
                "line_idx": line_idx,
                "closed_line": True,
            },
        )


def _artist_label_str(artist: object) -> object:
    if isinstance(artist, Patch):
        return artist._label
    get_lbl = getattr(artist, "get_label", None)
    return get_lbl() if callable(get_lbl) else getattr(artist, "label", None)


def _record_label(ax: Axes | _AxesMixinHost, artist: Any) -> None:
    lbl = _artist_label_str(artist)
    if (
        isinstance(lbl, str)
        and lbl
        and not lbl.startswith("_")
        and hasattr(ax, "_labeled_handles")
        and not any(existing is artist for existing in ax._labeled_handles)
    ):
        ax._labeled_handles.append(artist)


def _record_collection(
    ax: Axes | _AxesMixinHost, artist: object, *, is_line: bool = False
) -> None:
    attr = "lines" if is_line else "patches"
    container = getattr(ax, attr, None)
    if isinstance(container, list):
        if container and container[-1] is artist:
            return
        if not any(existing is artist for existing in container):
            container.append(artist)


def _is_visible(artist: object) -> bool:
    if isinstance(artist, Patch):
        return artist._visible
    get_vis = getattr(artist, "get_visible", None)
    if callable(get_vis):
        return bool(get_vis())
    return bool(getattr(artist, "visible", True))
