"""Live figure spec and handle synchronization for patches and fancy arrows."""

from __future__ import annotations

import logging
import math
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from .figure import Figure

from ._bridge import figure_bridge
from ._patches_coerce import _transform_points_with_state
from ._patches_path_arrow import (
    _apply_path_arrow_to_spec,
    _extract_path_arrow_live_state,
    _presync_path_arrow_data_bounds,
)
from ._patches_path_geom import _compute_path_arrow_display_geometry
from ._patches_scale_bridge import (
    _collect_live_figure_axes,
    _compute_fancy_arrow_display_geometry,
    _extract_cartesian_transform_state,
)
from ._spec_tree import find_axes_layout_with_host as _find_axes_layout_with_host
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_and_host

_LOGGER = logging.getLogger("plotato")


def sync_transformed_patches_in_spec(fig: Figure, spec_doc: dict[str, Any]) -> bool:
    """Recompute non-data-transform patch, line, and scatter vertices against solved limits and scales.

    Updates polygon, polyline, and scatter marker coordinates in ``spec_doc``
    for artists positioned in axes, figure, or blended transform coordinates
    after autoscale and layout settle.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` owning the axes with tracked transformed artists.
    spec_doc : dict[str, Any]
        Mutable serialized figure specification dictionary updated in place.

    Returns
    -------
    bool
        ``True`` if at least one artist geometry in ``spec_doc`` changed, else
        ``False``.
    """
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    candidates = [
        a
        for a in _collect_live_figure_axes(fig)
        if getattr(a, "_transformed_patches", None)
    ]
    if not candidates:
        return False

    import copy as _copy
    import json as _json

    # If any axes has transformed Scatter series (which lack a native exclude_from_bounds
    # flag in Rust), solve layout on a clean clone with those scatter coords blanked and
    # any temporary scatter-bounds pin lifted so transformed scatter markers NEVER pollute
    # autoscale even across repeated renders or late plot() calls.
    has_scatter_recs = any(
        any(
            rec.get("owner_handle") is fig_handle and rec.get("scatter_idx") is not None
            for rec in (getattr(ax, "_transformed_patches", None) or ())
        )
        for ax in candidates
    )

    clean_spec_for_layout = None
    if has_scatter_recs and hasattr(fig_handle, "clone_handle"):
        clean_spec_for_layout = _copy.deepcopy(spec_doc)
        for ax in candidates:
            if getattr(ax, "_handle", None) is not fig_handle:
                continue
            records = getattr(ax, "_transformed_patches", None) or ()
            s_recs = [
                r
                for r in records
                if r.get("owner_handle") is fig_handle
                and r.get("scatter_idx") is not None
            ]
            if not s_recs:
                continue
            c_ax_spec, _, _ = _find_axes_spec_and_host(
                clean_spec_for_layout, int(ax._id)
            )
            if c_ax_spec is None:
                continue
            c_series = c_ax_spec.get("series")
            if isinstance(c_series, list):
                for rec in s_recs:
                    s_idx = rec.get("scatter_idx")
                    if (
                        isinstance(s_idx, int)
                        and 0 <= s_idx < len(c_series)
                        and isinstance(c_series[s_idx], dict)
                        and isinstance(c_series[s_idx].get("Scatter"), dict)
                    ):
                        sc_body = c_series[s_idx]["Scatter"]
                        n_sc = len(rec.get("raw_pts") or ())
                        sc_body["x"] = [None] * n_sc
                        sc_body["y"] = [None] * n_sc
            c_cfg = c_ax_spec.get("config")
            if isinstance(c_cfg, dict):
                pin_x = getattr(ax, "_scatter_pinned_xlim", None)
                if (
                    not getattr(ax, "_user_xlim", False)
                    and pin_x is not None
                    and c_cfg.get("xlim") == pin_x
                ):
                    c_cfg["xlim"] = None
                pin_y = getattr(ax, "_scatter_pinned_ylim", None)
                if (
                    not getattr(ax, "_user_ylim", False)
                    and pin_y is not None
                    and c_cfg.get("ylim") == pin_y
                ):
                    c_cfg["ylim"] = None

    try:
        if clean_spec_for_layout is not None:
            tmp_h = fig_handle.clone_handle()
            tmp_h.restore_from_json(_json.dumps(clean_spec_for_layout))
            layout_doc = _json.loads(tmp_h.layout_json())
        else:
            layout_doc = _json.loads(fig_handle.layout_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode layout_json during patch sync: %s", exc)
        return False

    dirty = False
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        records = getattr(ax, "_transformed_patches", None)
        if not records:
            continue
        ax_id = int(ax._id)
        spec_for_state = (
            clean_spec_for_layout if clean_spec_for_layout is not None else spec_doc
        )
        state = _extract_cartesian_transform_state(spec_for_state, layout_doc, ax_id)
        if state is None:
            continue
        ax_spec, _, _ = _find_axes_spec_and_host(spec_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        ax_lay, host_lay, _ = _find_axes_layout_with_host(layout_doc, ax_id)
        pb_ref = (
            (host_lay.get("plot_box") if host_lay is not None else None)
            or (ax_lay.get("plot_box") if ax_lay is not None else None)
            or {}
        )
        cur_key = (
            state["layout_key"],
            round(float(layout_doc.get("figure_width_pt", 0.0)), 4),
            round(float(layout_doc.get("figure_height_pt", 0.0)), 4),
            round(float(pb_ref.get("x", 0.0)), 4),
            round(float(pb_ref.get("y", 0.0)), 4),
        )

        ax_has_scatter = False
        for rec in records:
            if rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("scatter_idx") is not None:
                ax_has_scatter = True
            if rec.get("layout_key") == cur_key:
                continue
            raw_pts = rec.get("raw_pts")
            tf = rec.get("transform")
            if not raw_pts:
                continue
            pts = _transform_points_with_state(
                ax, raw_pts, tf, state=state, layout_doc=layout_doc
            )
            if not all(math.isfinite(p[0]) and math.isfinite(p[1]) for p in pts):
                continue

            p_idx = rec.get("patch_idx")
            if (
                p_idx is not None
                and isinstance(patches_list, list)
                and 0 <= p_idx < len(patches_list)
                and isinstance(patches_list[p_idx], dict)
                and isinstance(patches_list[p_idx].get("Polygon"), dict)
            ):
                poly_body = patches_list[p_idx]["Polygon"]
                poly_body["points"] = [[float(p[0]), float(p[1])] for p in pts]
                dirty = True

            l_idx = rec.get("line_idx")
            if (
                l_idx is not None
                and isinstance(series_list, list)
                and 0 <= l_idx < len(series_list)
                and isinstance(series_list[l_idx], dict)
                and isinstance(series_list[l_idx].get("Line"), dict)
            ):
                line_body = series_list[l_idx]["Line"]
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                if rec.get("closed_line") and pts:
                    xs.append(float(pts[0][0]))
                    ys.append(float(pts[0][1]))
                line_body["x"] = xs
                line_body["y"] = ys
                dirty = True

            s_idx = rec.get("scatter_idx")
            if (
                s_idx is not None
                and isinstance(series_list, list)
                and 0 <= s_idx < len(series_list)
                and isinstance(series_list[s_idx], dict)
                and isinstance(series_list[s_idx].get("Scatter"), dict)
            ):
                sc_body = series_list[s_idx]["Scatter"]
                sc_body["x"] = [float(p[0]) for p in pts]
                sc_body["y"] = [float(p[1]) for p in pts]
                dirty = True

            rec["layout_key"] = cur_key

        if ax_has_scatter:
            cfg = ax_spec.get("config")
            if isinstance(cfg, dict):
                cur_xlim = cfg.get("xlim")
                pin_x = getattr(ax, "_scatter_pinned_xlim", None)
                if not getattr(ax, "_user_xlim", False) and (
                    cur_xlim is None or (pin_x is not None and cur_xlim == pin_x)
                ):
                    clean_xlim = [float(state["x0"]), float(state["x1"])]
                    if cur_xlim != clean_xlim:
                        cfg["xlim"] = clean_xlim
                        dirty = True
                    ax._scatter_pinned_xlim = clean_xlim
                cur_ylim = cfg.get("ylim")
                pin_y = getattr(ax, "_scatter_pinned_ylim", None)
                if not getattr(ax, "_user_ylim", False) and (
                    cur_ylim is None or (pin_y is not None and cur_ylim == pin_y)
                ):
                    clean_ylim = [float(state["y0"]), float(state["y1"])]
                    if cur_ylim != clean_ylim:
                        cfg["ylim"] = clean_ylim
                        dirty = True
                    ax._scatter_pinned_ylim = clean_ylim

    return dirty


def sync_fancy_arrows_in_spec(fig: Figure, spec_doc: dict[str, Any]) -> bool:
    """Recompute live ``FancyArrowPatch`` shaft, head, and endpoint geometry against the solved layout.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` owning axes with tracked ``FancyArrowPatch`` artists.
    spec_doc : dict[str, Any]
        Mutable serialized figure specification dictionary updated in place.

    Returns
    -------
    bool
        ``True`` if any arrow geometry in ``spec_doc`` was modified, else ``False``.
    """
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    candidates = [
        a for a in _collect_live_figure_axes(fig) if getattr(a, "_fancy_arrows", None)
    ]
    if not candidates:
        return False

    try:
        import json as _json

        if _presync_path_arrow_data_bounds(fig, candidates, fig_handle):
            refreshed = _json.loads(fig_handle.to_json())
            spec_doc.clear()
            spec_doc.update(refreshed)
        layout_doc = _json.loads(fig_handle.layout_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode layout_json during fancy arrow sync: %s", exc)
        return False

    dirty = False
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        records = getattr(ax, "_fancy_arrows", None)
        if not records:
            continue
        ax_id = int(ax._id)
        state = _extract_cartesian_transform_state(spec_doc, layout_doc, ax_id)
        if state is None:
            continue
        ax_spec, _, _ = _find_axes_spec_and_host(spec_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        ax_lay, host_lay, _ = _find_axes_layout_with_host(layout_doc, ax_id)
        pb_ref = (
            (host_lay.get("plot_box") if host_lay is not None else None)
            or (ax_lay.get("plot_box") if ax_lay is not None else None)
            or {}
        )
        cur_key = (
            state["layout_key"],
            round(float(layout_doc.get("figure_width_pt", 0.0)), 4),
            round(float(layout_doc.get("figure_height_pt", 0.0)), 4),
            round(float(pb_ref.get("x", 0.0)), 4),
            round(float(pb_ref.get("y", 0.0)), 4),
        )

        for rec in records:
            if rec.get("detached") or rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("mode") == "path_arrow":
                artist = rec.get("artist")
                live = (
                    _extract_path_arrow_live_state(
                        ax,
                        artist,
                        fallback_verts=rec["path_verts"],
                        fallback_codes=rec.get("path_codes"),
                    )
                    if artist is not None
                    else None
                )
                if live is None:
                    continue
                style_changed = live["style_sig"] != rec.get("style_sig")
                layout_changed = rec.get("layout_key") != cur_key
                if not style_changed and not layout_changed:
                    continue
                geom = (
                    _compute_path_arrow_display_geometry(
                        path_verts=live["path_verts"],
                        path_codes=live["path_codes"],
                        is_axes_transform=live["is_axes_tf"],
                        head_a=live["head_a"],
                        head_b=live["head_b"],
                        filled=live["filled"],
                        hl_pt=live["hl_pt"],
                        hw_half_pt=live["hw_half_pt"],
                        shrink_a=live["shrink_a"],
                        shrink_b=live["shrink_b"],
                        state=state,
                        transform=live["transform"]
                        if live["needs_tf"] and not live["is_axes_tf"]
                        else None,
                        ax=ax,
                        shaft_pullback_factor=live["pullback"],
                    )
                    if live["visible"]
                    else None
                )
                if _apply_path_arrow_to_spec(ax_spec, rec, live, geom):
                    dirty = True
                rec["style_sig"] = live["style_sig"]
                rec["layout_key"] = cur_key
                continue

            if rec.get("layout_key") == cur_key:
                continue
            geom = _compute_fancy_arrow_display_geometry(
                pos_a=rec["pos_a"],
                pos_b=rec["pos_b"],
                is_axes_transform=rec["is_axes_transform"],
                rad=rec["rad"],
                head_a=rec["head_a"],
                head_b=rec["head_b"],
                filled=rec["filled"],
                hl_pt=rec["hl_pt"],
                hw_half_pt=rec["hw_half_pt"],
                shrink_a=rec["shrink_a"],
                shrink_b=rec["shrink_b"],
                state=state,
                transform=rec.get("transform"),
                ax=ax,
            )
            if geom is None:
                continue

            if rec["mode"] == "straight_arrow":
                sa_d = geom["sa_data"]
                sb_d = geom["sb_data"]
                mid_d = geom["mid_data"]
                p_b = rec.get("arrow_b_patch_idx")
                p_a = rec.get("arrow_a_patch_idx")
                if (
                    p_b is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_b < len(patches_list)
                    and isinstance(patches_list[p_b], dict)
                    and isinstance(patches_list[p_b].get("Arrow"), dict)
                ):
                    arr_body = patches_list[p_b]["Arrow"]
                    tail = mid_d if p_a is not None else sa_d
                    if all(math.isfinite(v) for v in (*sb_d, *tail)):
                        arr_body["x"] = float(sb_d[0])
                        arr_body["y"] = float(sb_d[1])
                        arr_body["xytext"] = [float(tail[0]), float(tail[1])]
                        dirty = True
                if (
                    p_a is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_a < len(patches_list)
                    and isinstance(patches_list[p_a], dict)
                    and isinstance(patches_list[p_a].get("Arrow"), dict)
                ):
                    arr_body = patches_list[p_a]["Arrow"]
                    tail = mid_d if p_b is not None else sb_d
                    if all(math.isfinite(v) for v in (*sa_d, *tail)):
                        arr_body["x"] = float(sa_d[0])
                        arr_body["y"] = float(sa_d[1])
                        arr_body["xytext"] = [float(tail[0]), float(tail[1])]
                        dirty = True
            else:
                s_idx = rec.get("shaft_series_idx")
                shaft_d = geom["shaft_data"]
                if (
                    s_idx is not None
                    and len(shaft_d) >= 2
                    and isinstance(series_list, list)
                    and 0 <= s_idx < len(series_list)
                    and isinstance(series_list[s_idx], dict)
                    and isinstance(series_list[s_idx].get("Line"), dict)
                ):
                    line_body = series_list[s_idx]["Line"]
                    if (
                        line_body.get("bounds_override") is not None
                        or line_body.get("exclude_from_bounds") is True
                    ):
                        line_body["x"] = [float(p[0]) for p in shaft_d]
                        line_body["y"] = [float(p[1]) for p in shaft_d]
                        dirty = True

                for key_patch, key_line, head_pts in (
                    ("head_b_patch_idx", "head_b_series_idx", geom["head_b_data"]),
                    ("head_a_patch_idx", "head_a_series_idx", geom["head_a_data"]),
                ):
                    if head_pts is None or len(head_pts) < 3:
                        continue
                    p_idx = rec.get(key_patch)
                    if (
                        p_idx is not None
                        and isinstance(patches_list, list)
                        and 0 <= p_idx < len(patches_list)
                        and isinstance(patches_list[p_idx], dict)
                        and isinstance(patches_list[p_idx].get("Polygon"), dict)
                    ):
                        poly_body = patches_list[p_idx]["Polygon"]
                        if poly_body.get("exclude_from_bounds") is True:
                            poly_body["points"] = [
                                [float(p[0]), float(p[1])] for p in head_pts
                            ]
                            dirty = True
                    l_idx = rec.get(key_line)
                    if (
                        l_idx is not None
                        and isinstance(series_list, list)
                        and 0 <= l_idx < len(series_list)
                        and isinstance(series_list[l_idx], dict)
                        and isinstance(series_list[l_idx].get("Line"), dict)
                    ):
                        head_line_body = series_list[l_idx]["Line"]
                        if head_line_body.get("exclude_from_bounds") is True:
                            head_line_body["x"] = [float(p[0]) for p in head_pts]
                            head_line_body["y"] = [float(p[1]) for p in head_pts]
                            dirty = True

            rec["layout_key"] = cur_key

    return dirty


def sync_fancy_arrows_in_handle(fig: Figure, spec_meta_doc: dict[str, Any]) -> bool:
    """Recompute live ``FancyArrowPatch`` geometry directly in Rust without full JSON round-trips.

    Parameters
    ----------
    fig : Figure
        Plotato ``Figure`` whose native Rust handle is updated in place.
    spec_meta_doc : dict[str, Any]
        Specification metadata dictionary providing axis limits, scales, and
        inversion flags.

    Returns
    -------
    bool
        ``True`` if any arrow geometry was pushed to the Rust handle, else ``False``.
    """
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    candidates = [
        a for a in _collect_live_figure_axes(fig) if getattr(a, "_fancy_arrows", None)
    ]
    if not candidates:
        return False

    try:
        import json as _json

        if _presync_path_arrow_data_bounds(fig, candidates, fig_handle):
            raw_meta = (
                fig_handle.spec_meta_json()
                if hasattr(fig_handle, "spec_meta_json")
                else fig_handle.to_json()
            )
            spec_meta_doc = _json.loads(raw_meta)
        layout_doc = _json.loads(fig_handle.layout_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode layout_json during fancy arrow sync: %s", exc)
        return False

    dirty = False
    json_path_updates: list[
        tuple[int, dict[str, Any], dict[str, Any], dict[str, Any] | None, object]
    ] = []
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        records = getattr(ax, "_fancy_arrows", None)
        if not records:
            continue
        ax_id = int(ax._id)
        state = _extract_cartesian_transform_state(spec_meta_doc, layout_doc, ax_id)
        if state is None:
            continue
        ax_spec, _, _ = _find_axes_spec_and_host(spec_meta_doc, ax_id)
        if ax_spec is None:
            continue
        series_list = ax_spec.get("series")
        patches_list = ax_spec.get("patches")
        ax_lay, host_lay, _ = _find_axes_layout_with_host(layout_doc, ax_id)
        pb_ref = (
            (host_lay.get("plot_box") if host_lay is not None else None)
            or (ax_lay.get("plot_box") if ax_lay is not None else None)
            or {}
        )
        cur_key = (
            state["layout_key"],
            round(float(layout_doc.get("figure_width_pt", 0.0)), 4),
            round(float(layout_doc.get("figure_height_pt", 0.0)), 4),
            round(float(pb_ref.get("x", 0.0)), 4),
            round(float(pb_ref.get("y", 0.0)), 4),
        )

        for rec in records:
            if rec.get("detached") or rec.get("owner_handle") is not fig_handle:
                continue
            if rec.get("mode") == "path_arrow":
                artist = rec.get("artist")
                live = (
                    _extract_path_arrow_live_state(
                        ax,
                        artist,
                        fallback_verts=rec["path_verts"],
                        fallback_codes=rec.get("path_codes"),
                    )
                    if artist is not None
                    else None
                )
                if live is None:
                    continue
                style_changed = live["style_sig"] != rec.get("style_sig")
                layout_changed = rec.get("layout_key") != cur_key
                if not style_changed and not layout_changed:
                    continue
                geom = (
                    _compute_path_arrow_display_geometry(
                        path_verts=live["path_verts"],
                        path_codes=live["path_codes"],
                        is_axes_transform=live["is_axes_tf"],
                        head_a=live["head_a"],
                        head_b=live["head_b"],
                        filled=live["filled"],
                        hl_pt=live["hl_pt"],
                        hw_half_pt=live["hw_half_pt"],
                        shrink_a=live["shrink_a"],
                        shrink_b=live["shrink_b"],
                        state=state,
                        transform=live["transform"]
                        if live["needs_tf"] and not live["is_axes_tf"]
                        else None,
                        ax=ax,
                        shaft_pullback_factor=live["pullback"],
                    )
                    if live["visible"]
                    else None
                )
                shaft_has_nan = geom is not None and any(
                    not (math.isfinite(float(p[0])) and math.isfinite(float(p[1])))
                    for p in geom["shaft_data"]
                )
                if (
                    style_changed
                    or not live["visible"]
                    or geom is None
                    or shaft_has_nan
                ):
                    json_path_updates.append((ax_id, rec, live, geom, cur_key))
                    continue
            else:
                if rec.get("layout_key") == cur_key:
                    continue
                geom = _compute_fancy_arrow_display_geometry(
                    pos_a=rec["pos_a"],
                    pos_b=rec["pos_b"],
                    is_axes_transform=rec["is_axes_transform"],
                    rad=rec["rad"],
                    head_a=rec["head_a"],
                    head_b=rec["head_b"],
                    filled=rec["filled"],
                    hl_pt=rec["hl_pt"],
                    hw_half_pt=rec["hw_half_pt"],
                    shrink_a=rec["shrink_a"],
                    shrink_b=rec["shrink_b"],
                    state=state,
                    transform=rec.get("transform"),
                    ax=ax,
                )
                if geom is None:
                    continue

            if rec["mode"] == "straight_arrow":
                sa_d = geom["sa_data"]
                sb_d = geom["sb_data"]
                mid_d = geom["mid_data"]
                p_b = rec.get("arrow_b_patch_idx")
                p_a = rec.get("arrow_a_patch_idx")
                if (
                    p_b is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_b < len(patches_list)
                    and isinstance(patches_list[p_b], dict)
                    and isinstance(patches_list[p_b].get("Arrow"), dict)
                ):
                    tail = mid_d if p_a is not None else sa_d
                    if all(math.isfinite(v) for v in (*sb_d, *tail)):
                        fig_handle.patch_patch_geometry(
                            ax_id,
                            int(p_b),
                            arrow_xy=(float(sb_d[0]), float(sb_d[1])),
                            arrow_xytext=(float(tail[0]), float(tail[1])),
                        )
                        dirty = True
                if (
                    p_a is not None
                    and isinstance(patches_list, list)
                    and 0 <= p_a < len(patches_list)
                    and isinstance(patches_list[p_a], dict)
                    and isinstance(patches_list[p_a].get("Arrow"), dict)
                ):
                    tail = mid_d if p_b is not None else sb_d
                    if all(math.isfinite(v) for v in (*sa_d, *tail)):
                        fig_handle.patch_patch_geometry(
                            ax_id,
                            int(p_a),
                            arrow_xy=(float(sa_d[0]), float(sa_d[1])),
                            arrow_xytext=(float(tail[0]), float(tail[1])),
                        )
                        dirty = True
            else:
                s_idx = rec.get("shaft_series_idx")
                shaft_d = geom["shaft_data"]
                if (
                    s_idx is not None
                    and len(shaft_d) >= 2
                    and isinstance(series_list, list)
                    and 0 <= s_idx < len(series_list)
                    and isinstance(series_list[s_idx], dict)
                    and isinstance(series_list[s_idx].get("Line"), dict)
                ):
                    line_body = series_list[s_idx]["Line"]
                    if (
                        line_body.get("bounds_override") is not None
                        or line_body.get("exclude_from_bounds") is True
                    ) and all(
                        math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                        for p in shaft_d
                    ):
                        fig_handle.patch_series_data(
                            ax_id,
                            int(s_idx),
                            x=[float(p[0]) for p in shaft_d],
                            y=[float(p[1]) for p in shaft_d],
                        )
                        dirty = True

                for key_patch, key_line, head_pts in (
                    ("head_b_patch_idx", "head_b_series_idx", geom["head_b_data"]),
                    ("head_a_patch_idx", "head_a_series_idx", geom["head_a_data"]),
                ):
                    if head_pts is None or len(head_pts) < 3:
                        continue
                    if not all(
                        math.isfinite(float(p[0])) and math.isfinite(float(p[1]))
                        for p in head_pts
                    ):
                        continue
                    p_idx = rec.get(key_patch)
                    if (
                        p_idx is not None
                        and isinstance(patches_list, list)
                        and 0 <= p_idx < len(patches_list)
                        and isinstance(patches_list[p_idx], dict)
                        and isinstance(patches_list[p_idx].get("Polygon"), dict)
                    ):
                        poly_body = patches_list[p_idx]["Polygon"]
                        if poly_body.get("exclude_from_bounds") is True:
                            fig_handle.patch_patch_geometry(
                                ax_id,
                                int(p_idx),
                                points=[[float(p[0]), float(p[1])] for p in head_pts],
                            )
                            dirty = True
                    l_idx = rec.get(key_line)
                    if (
                        l_idx is not None
                        and isinstance(series_list, list)
                        and 0 <= l_idx < len(series_list)
                        and isinstance(series_list[l_idx], dict)
                        and isinstance(series_list[l_idx].get("Line"), dict)
                    ):
                        head_line_body = series_list[l_idx]["Line"]
                        if head_line_body.get("exclude_from_bounds") is True:
                            fig_handle.patch_series_data(
                                ax_id,
                                int(l_idx),
                                x=[float(p[0]) for p in head_pts],
                                y=[float(p[1]) for p in head_pts],
                            )
                            dirty = True

            rec["layout_key"] = cur_key

    if json_path_updates:
        fb = figure_bridge(fig)
        try:
            full_spec = fb.spec_dict()
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "Failed to decode spec JSON for live path arrow sync: %s", exc
            )
            return dirty
        spec_dirty = False
        for ax_id_u, rec_u, live_u, geom_u, key_u in json_path_updates:
            ax_sp_u, _, _ = _find_axes_spec_and_host(full_spec, ax_id_u)
            if ax_sp_u is not None and _apply_path_arrow_to_spec(
                ax_sp_u, rec_u, live_u, geom_u
            ):
                spec_dirty = True
            rec_u["style_sig"] = live_u["style_sig"]
            rec_u["layout_key"] = key_u
        if spec_dirty:
            fb.restore_spec_dict(full_spec)
            dirty = True

    return dirty
