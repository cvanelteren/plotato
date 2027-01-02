"""Live axes tracking and spec synchronization for custom arrows and blended annotations."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost, _FigureMixinHost
    from .axes import Axes
    from .figure import Figure

import numpy as np

from ._annotate_helpers_clip import _compute_custom_arrow_geometry
from ._annotate_helpers_coords import (
    _find_axes_layout,
    _frac_to_data_coord,
    _get_axes_bounds,
    _resolve_axis_coord,
)
from ._annotate_helpers_style import (
    _active_font_family_for_axes,
    _active_text_mode_for_axes,
)
from ._bridge import figure_bridge
from ._spec_tree import find_axes_spec as _find_axes_spec_entry
from ._spec_tree import iter_live_axes as _iter_live_axes

_LOGGER = logging.getLogger("plotato")


def _collect_tracked_live_axes(
    fig: Figure | _FigureMixinHost,
    tracked_attr: str,
    record_attr: str,
) -> list[object]:
    """Return live Axes on ``fig`` carrying ``record_attr`` while pruning stale tracked refs."""
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return []
    tracked = getattr(fig, tracked_attr, None)
    if isinstance(tracked, list):
        setattr(
            fig,
            tracked_attr,
            [
                a
                for a in tracked
                if getattr(a, "_handle", None) is fig_handle
                and getattr(a, "_figure", None) is fig
                and getattr(a, record_attr, None)
            ],
        )
    live = _iter_live_axes(fig, extra_fig_attrs=(tracked_attr,), match_handle=True)
    return [a for a in live if getattr(a, record_attr, None)]


def _register_custom_arrow_record(
    ax: Axes | _AxesMixinHost, record: dict[str, object]
) -> None:
    """Attach a live custom styled-arrow record on ``ax`` and register ``ax`` on its figure."""
    if not hasattr(ax, "_custom_arrows"):
        ax._custom_arrows = []
    ax._custom_arrows.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_custom_arrow_axes", None)
        if tracked is None:
            tracked = []
            fig._custom_arrow_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _collect_custom_arrow_axes(fig: Figure | _FigureMixinHost) -> list[Any]:
    """Return all live Axes (main, panels, twins, insets) attached to ``fig`` with custom arrows."""
    return _collect_tracked_live_axes(fig, "_custom_arrow_axes", "_custom_arrows")


def _register_blended_annotation_record(
    ax: Axes | _AxesMixinHost, record: dict[str, object]
) -> None:
    """Attach a live blended-transform annotation record on ``ax`` for post-layout sync."""
    if not hasattr(ax, "_blended_annotations"):
        ax._blended_annotations = []
    ax._blended_annotations.append(record)
    fig = getattr(ax, "_figure", None)
    if fig is not None:
        tracked = getattr(fig, "_blended_annotation_axes", None)
        if tracked is None:
            tracked = []
            fig._blended_annotation_axes = tracked
        if not any(existing is ax for existing in tracked):
            tracked.append(ax)


def _collect_blended_annotation_axes(fig: Figure | _FigureMixinHost) -> list[Any]:
    return _collect_tracked_live_axes(
        fig, "_blended_annotation_axes", "_blended_annotations"
    )


def sync_blended_annotations_in_spec(fig: Figure, spec_doc: dict[str, Any]) -> bool:
    """Recompute blended-transform annotations in ``spec_doc`` against final limits and scales.

    Updates annotations placed with ``ax.get_xaxis_transform()`` or
    ``ax.get_yaxis_transform()`` after automatic layout and scale bounds settle.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` owning the tracked blended annotations and layout handle.
    spec_doc : dict[str, Any]
        Mutable serialized figure specification dictionary updated in place.

    Returns
    -------
    bool
        ``True`` if at least one annotation coordinate in ``spec_doc`` was
        updated, ``False`` otherwise.
    """
    tracked_axes = _collect_blended_annotation_axes(fig)
    if not tracked_axes:
        return False
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    try:
        layout = json.loads(fig_handle.layout_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode layout_json during arrow sync: %s", exc)
        return False

    from ._axes_helpers import _find_axes_layout_and_bounds
    from .patches import _extract_cartesian_transform_state

    dirty = False
    for ax in tracked_axes:
        records = getattr(ax, "_blended_annotations", None)
        if not records:
            continue
        ax_id = int(ax._id)
        ax_spec = _find_axes_spec_entry(spec_doc, ax_id)
        if ax_spec is None:
            continue
        anns = ax_spec.get("annotations")
        if not isinstance(anns, list):
            continue

        state = _extract_cartesian_transform_state(spec_doc, layout, ax_id)
        if state is not None:
            x0, x1 = state["x0"], state["x1"]
            y0, y1 = state["y0"], state["y1"]
            xscale, yscale = state["xscale"], state["yscale"]
            inv_x, inv_y = state["invert_x"], state["invert_y"]
            cur_key = state["layout_key"]
        else:
            found = _find_axes_layout_and_bounds(layout, ax_id)
            if found is None:
                continue
            _, xb, yb = found
            x0, x1 = float(xb[0]), float(xb[1])
            y0, y1 = float(yb[0]), float(yb[1])
            xscale, yscale = "Linear", "Linear"
            inv_x = bool(getattr(ax, "_invert_x", False))
            inv_y = bool(getattr(ax, "_invert_y", False))
            cur_key = (
                round(x0, 9),
                round(x1, 9),
                round(y0, 9),
                round(y1, 9),
                inv_x,
                inv_y,
            )

        for rec in records:
            if rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("layout_key") == cur_key:
                continue
            ann_idx = rec.get("ann_idx")
            if not (isinstance(ann_idx, int) and 0 <= ann_idx < len(anns)):
                continue
            ann = anns[ann_idx]
            if not isinstance(ann, dict):
                continue
            kind = rec.get("kind")
            coord_updated = False
            if kind == "xaxis":
                new_y = _frac_to_data_coord(
                    float(rec["raw_y"]),
                    y1 if inv_y else y0,
                    y0 if inv_y else y1,
                    scale_spec=yscale,
                    inverted=inv_y,
                )
                if math.isfinite(new_y):
                    ann["y"] = float(new_y)
                    dirty = True
                    coord_updated = True
            elif kind == "yaxis":
                new_x = _frac_to_data_coord(
                    float(rec["raw_x"]),
                    x1 if inv_x else x0,
                    x0 if inv_x else x1,
                    scale_spec=xscale,
                    inverted=inv_x,
                )
                if math.isfinite(new_x):
                    ann["x"] = float(new_x)
                    dirty = True
                    coord_updated = True
            elif kind == "offset_points" and state is not None:
                width_pt = float(state["width_pt"])
                height_pt = float(state["height_pt"])
                dpi = float(getattr(fig, "_dpi", 150.0))
                lo_x = x1 if inv_x else x0
                hi_x = x0 if inv_x else x1
                lo_y = y1 if inv_y else y0
                hi_y = y0 if inv_y else y1
                new_x = _resolve_axis_coord(
                    float(rec["raw_x"]),
                    str(rec.get("x_coord", "offset points")),
                    lo_x,
                    hi_x,
                    width_pt,
                    dpi,
                    float(rec["ref_x"]),
                    scale_spec=xscale,
                    inverted=inv_x,
                )
                new_y = _resolve_axis_coord(
                    float(rec["raw_y"]),
                    str(rec.get("y_coord", "offset points")),
                    lo_y,
                    hi_y,
                    height_pt,
                    dpi,
                    float(rec["ref_y"]),
                    scale_spec=yscale,
                    inverted=inv_y,
                )
                if math.isfinite(new_x) and math.isfinite(new_y):
                    ann["x"] = float(new_x)
                    ann["y"] = float(new_y)
                    dirty = True
                    coord_updated = True
            if coord_updated:
                rec["resolved_x"] = float(ann.get("x", 0.0))
                rec["resolved_y"] = float(ann.get("y", 0.0))
            rec["layout_key"] = cur_key

    return dirty


def _resolve_sync_geom_args(
    rec: Mapping[str, Any],
    cur_key: tuple[object, ...],
    active_ff: str,
    active_tm: str,
) -> tuple[dict[str, Any], object] | None:
    cross_src = rec.get("cross_source")
    if isinstance(cross_src, Mapping):
        from .annotate_helpers import (
            _data_to_axes_frac,
            _get_axes_scale_and_inversion,
            _get_layout_metrics_pt,
            resolve_coord as _resolve_coord,
        )

        host_ax = cross_src["host_ax"]
        b_l, b_b, b_w, b_h, f_w, f_h, _ = _get_layout_metrics_pt(host_ax)
        (hx0, hx1), (hy0, hy1) = _get_axes_bounds(host_ax)
        hxs, hys, hix, hiy = _get_axes_scale_and_inversion(host_ax)
        d_end = _resolve_coord(host_ax, cross_src["xy"], cross_src["xycoords"])
        d_start = (
            _resolve_coord(
                host_ax,
                cross_src["xytext"],
                cross_src["textcoords"],
                ref_xy=d_end,
            )
            if cross_src["xytext"] is not None
            else d_end
        )
        ue = _data_to_axes_frac(d_end[0], hx0, hx1, hxs, hix)
        ve = _data_to_axes_frac(d_end[1], hy0, hy1, hys, hiy)
        us = _data_to_axes_frac(d_start[0], hx0, hx1, hxs, hix)
        vs = _data_to_axes_frac(d_start[1], hy0, hy1, hys, hiy)
        new_end = ((b_l + ue * b_w) / f_w, (b_b + ve * b_h) / f_h)
        new_start = ((b_l + us * b_w) / f_w, (b_b + vs * b_h) / f_h)
        target_key: object = (
            cur_key,
            round(new_end[0], 6),
            round(new_end[1], 6),
            round(new_start[0], 6),
            round(new_start[1], 6),
        )
        if rec.get("layout_key") == target_key:
            return None
        sync_geom_args = dict(rec["geom_args"])
        sync_geom_args["tx_end"] = new_end[0]
        sync_geom_args["ty_end"] = new_end[1]
        sync_geom_args["tx_start"] = new_start[0]
        sync_geom_args["ty_start"] = new_start[1]
    else:
        if rec.get("layout_key") == cur_key:
            return None
        sync_geom_args = dict(rec["geom_args"])
        target_key = cur_key
    sync_geom_args["font_family"] = active_ff
    sync_geom_args["text_mode"] = active_tm
    return sync_geom_args, target_key


def sync_custom_arrows_in_spec(fig: Figure, spec_doc: Mapping[str, object]) -> bool:
    """Recompute custom styled-arrow shaft and head geometry in ``spec_doc``.

    Synchronizes point-space curved/bar arrow paths and shrink margins whenever
    the axes plot-box dimensions or data limits change.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` containing axes with custom styled arrows.
    spec_doc : dict[str, Any]
        Mutable serialized figure specification dictionary updated in place.

    Returns
    -------
    bool
        ``True`` if any custom arrow geometry in ``spec_doc`` changed, else ``False``.
    """
    tracked_axes = _collect_custom_arrow_axes(fig)
    if not tracked_axes:
        return False

    try:
        layout = figure_bridge(fig).layout()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode figure layout during annotation sync: %s", exc)
        return False

    dirty = False
    for ax in tracked_axes:
        records = getattr(ax, "_custom_arrows", None)
        if not records:
            continue
        ax_lay = _find_axes_layout(layout, int(ax._id))
        if ax_lay is None or not isinstance(ax_lay.get("plot_box"), Mapping):
            continue
        pb = ax_lay["plot_box"]
        width_pt = float(pb.get("width", 0.0))
        height_pt = float(pb.get("height", 0.0))
        if not (
            math.isfinite(width_pt)
            and width_pt > 0.0
            and math.isfinite(height_pt)
            and height_pt > 0.0
        ):
            continue
        (x0, x1), (y0, y1) = _get_axes_bounds(ax)
        active_ff = _active_font_family_for_axes(ax, spec_doc)
        active_tm = _active_text_mode_for_axes(ax, spec_doc)
        cur_key = (
            round(width_pt, 4),
            round(height_pt, 4),
            round(x0, 9),
            round(x1, 9),
            round(y0, 9),
            round(y1, 9),
            active_ff,
            active_tm,
        )
        ax_spec = _find_axes_spec_entry(spec_doc, int(ax._id))
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        anns_list = ax_spec.get("annotations")

        for rec in records:
            resolved = _resolve_sync_geom_args(rec, cur_key, active_ff, active_tm)
            if resolved is None:
                continue
            sync_geom_args, target_key = resolved
            shaft_data, end_head_data, start_head_data, _, _ = (
                _compute_custom_arrow_geometry(
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    **sync_geom_args,
                )
            )
            ann_idx = rec.get("ann_idx")
            if (
                isinstance(ann_idx, int)
                and isinstance(anns_list, list)
                and 0 <= ann_idx < len(anns_list)
                and isinstance(anns_list[ann_idx], dict)
            ):
                new_ax = float(sync_geom_args["tx_start"])
                new_ay = float(sync_geom_args["ty_start"])
                if math.isfinite(new_ax) and math.isfinite(new_ay):
                    anns_list[ann_idx]["x"] = new_ax
                    anns_list[ann_idx]["y"] = new_ay
                    dirty = True
            s_idx = rec.get("series_idx")
            if (
                s_idx is not None
                and isinstance(series_list, list)
                and 0 <= s_idx < len(series_list)
                and isinstance(series_list[s_idx], dict)
                and isinstance(series_list[s_idx].get("Line"), dict)
            ):
                line_body = series_list[s_idx]["Line"]
                if shaft_data is not None and shaft_data.shape[0] >= 2:
                    line_body["x"] = [float(v) for v in shaft_data[:, 0]]
                    line_body["y"] = [float(v) for v in shaft_data[:, 1]]
                else:
                    line_body["x"] = []
                    line_body["y"] = []
                dirty = True

            for p_key, head_pts in (
                ("end_patch_idx", end_head_data),
                ("start_patch_idx", start_head_data),
            ):
                p_idx = rec.get(p_key)
                if (
                    p_idx is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_idx < len(patches_list)
                    and isinstance(patches_list[p_idx], dict)
                    and isinstance(patches_list[p_idx].get("Polygon"), dict)
                ):
                    poly_body = patches_list[p_idx]["Polygon"]
                    if head_pts is not None and head_pts.shape[0] >= 3:
                        poly_body["points"] = [
                            [float(pt[0]), float(pt[1])] for pt in head_pts
                        ]
                    else:
                        poly_body["points"] = []
                    dirty = True

            rec["layout_key"] = target_key

    return dirty


def sync_custom_arrows_in_handle(
    fig: Figure, spec_meta_doc: Mapping[str, object]
) -> bool:
    """Recompute custom styled-arrow shaft and head geometry directly in the Rust handle.

    Avoids full JSON round-trips by patching updated arrow polylines and heads
    directly through the native ``Figure`` handle.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` whose native Rust handle is updated in place.
    spec_meta_doc : dict[str, Any]
        Specification metadata dictionary supplying active font family and text
        mode settings for text-box shrink calculations.

    Returns
    -------
    bool
        ``True`` if any arrow geometry was pushed to the Rust handle, else ``False``.
    """
    tracked_axes = _collect_custom_arrow_axes(fig)
    if not tracked_axes:
        return False

    fig_bridge = figure_bridge(fig)
    try:
        layout = fig_bridge.layout()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode figure layout during blended sync: %s", exc)
        return False

    dirty = False
    for ax in tracked_axes:
        records = getattr(ax, "_custom_arrows", None)
        if not records:
            continue
        ax_id = int(ax._id)
        ax_lay = _find_axes_layout(layout, ax_id)
        if ax_lay is None or not isinstance(ax_lay.get("plot_box"), Mapping):
            continue
        pb = ax_lay["plot_box"]
        width_pt = float(pb.get("width", 0.0))
        height_pt = float(pb.get("height", 0.0))
        if not (
            math.isfinite(width_pt)
            and width_pt > 0.0
            and math.isfinite(height_pt)
            and height_pt > 0.0
        ):
            continue
        (x0, x1), (y0, y1) = _get_axes_bounds(ax)
        active_ff = _active_font_family_for_axes(ax, spec_meta_doc)
        active_tm = _active_text_mode_for_axes(ax, spec_meta_doc)
        cur_key = (
            round(width_pt, 4),
            round(height_pt, 4),
            round(x0, 9),
            round(x1, 9),
            round(y0, 9),
            round(y1, 9),
            active_ff,
            active_tm,
        )
        ax_spec = _find_axes_spec_entry(spec_meta_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        anns_list = ax_spec.get("annotations")

        for rec in records:
            resolved = _resolve_sync_geom_args(rec, cur_key, active_ff, active_tm)
            if resolved is None:
                continue
            sync_geom_args, target_key = resolved
            shaft_data, end_head_data, start_head_data, _, _ = (
                _compute_custom_arrow_geometry(
                    x0=x0,
                    x1=x1,
                    y0=y0,
                    y1=y1,
                    width_pt=width_pt,
                    height_pt=height_pt,
                    **sync_geom_args,
                )
            )
            ann_idx = rec.get("ann_idx")
            if (
                isinstance(ann_idx, int)
                and isinstance(anns_list, list)
                and 0 <= ann_idx < len(anns_list)
                and isinstance(anns_list[ann_idx], dict)
            ):
                new_ax = float(sync_geom_args["tx_start"])
                new_ay = float(sync_geom_args["ty_start"])
                if math.isfinite(new_ax) and math.isfinite(new_ay):
                    fig_bridge.patch_annotation_pos(ax_id, int(ann_idx), new_ax, new_ay)
                    dirty = True
            s_idx = rec.get("series_idx")
            if (
                s_idx is not None
                and isinstance(series_list, list)
                and 0 <= s_idx < len(series_list)
                and isinstance(series_list[s_idx], dict)
                and isinstance(series_list[s_idx].get("Line"), dict)
            ):
                if (
                    shaft_data is not None
                    and shaft_data.shape[0] >= 2
                    and bool(np.all(np.isfinite(shaft_data)))
                ):
                    fig_bridge.patch_series_data(
                        ax_id,
                        int(s_idx),
                        x=np.ascontiguousarray(shaft_data[:, 0], dtype=np.float64),
                        y=np.ascontiguousarray(shaft_data[:, 1], dtype=np.float64),
                    )
                else:
                    fig_bridge.patch_series_data(ax_id, int(s_idx), x=[], y=[])
                dirty = True

            for p_key, head_pts in (
                ("end_patch_idx", end_head_data),
                ("start_patch_idx", start_head_data),
            ):
                p_idx = rec.get(p_key)
                if (
                    p_idx is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_idx < len(patches_list)
                    and isinstance(patches_list[p_idx], dict)
                    and isinstance(patches_list[p_idx].get("Polygon"), dict)
                ):
                    if (
                        head_pts is not None
                        and head_pts.shape[0] >= 3
                        and bool(np.all(np.isfinite(head_pts)))
                    ):
                        fig_bridge.patch_patch_geometry(
                            ax_id,
                            int(p_idx),
                            points=np.ascontiguousarray(head_pts, dtype=np.float64),
                        )
                    else:
                        fig_bridge.patch_patch_geometry(ax_id, int(p_idx), points=[])
                    dirty = True

            rec["layout_key"] = target_key

    return dirty
