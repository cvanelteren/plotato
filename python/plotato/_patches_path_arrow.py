"""Path-only FancyArrowPatch drawing and live-mutation spec synchronization."""

from __future__ import annotations

import logging
import math
from typing import Any, TYPE_CHECKING

import numpy as np

from ._bridge import axes_bridge, figure_bridge
from ._patches_coerce import (
    _axes_limits,
    _coerce_color,
    _is_axes_transform,
    _is_none_color,
    _needs_point_transform,
    _transform_points,
)
from ._patches_curves import _parse_arrowstyle, _parse_arrowstyle_tail_width
from ._patches_emit import _extract_patch_style, _is_visible
from ._patches_fancy import FancyArrowPatch
from ._patches_path_geom import (
    _compute_path_arrow_display_geometry,
    _extract_path_vertices_codes,
    _is_finite_pt,
    _sample_path_subpaths,
)
from ._patches_scale_bridge import (
    _extract_cartesian_transform_state,
    _register_fancy_arrow_record,
)
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_and_host

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

_LOGGER = logging.getLogger("plotato")


def _fallback_path_cartesian_state(
    ax: Axes | _AxesMixinHost,
    p_min: tuple[float, float],
    p_max: tuple[float, float],
) -> dict[str, Any]:
    x0, x1 = _axes_limits(ax, "x")
    y0, y1 = _axes_limits(ax, "y")
    if abs(x1 - x0) <= 1e-12:
        x0, x1 = p_min[0], p_max[0]
        if abs(x1 - x0) <= 1e-12:
            x0, x1 = 0.0, 1.0
    if abs(y1 - y0) <= 1e-12:
        y0, y1 = p_min[1], p_max[1]
        if abs(y1 - y0) <= 1e-12:
            y0, y1 = 0.0, 1.0
    fig = getattr(ax, "_figure", None)
    w_pt, h_pt = 240.0, 180.0
    if fig is not None and callable(getattr(fig, "get_size_inches", None)):
        try:
            fw, fh = fig.get_size_inches()
            if math.isfinite(fw) and math.isfinite(fh) and fw > 0.0 and fh > 0.0:
                w_pt = max(36.0, float(fw) * 72.0 * 0.78)
                h_pt = max(36.0, float(fh) * 72.0 * 0.78)
        except (AttributeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "_patches_path_arrow._fallback_path_cartesian_state: suppressed %s: %s",
                type(exc).__name__,
                exc,
            )
    lo_x, hi_x = min(x0, x1), max(x0, x1)
    lo_y, hi_y = min(y0, y1), max(y0, y1)
    return {
        "width_pt": w_pt,
        "height_pt": h_pt,
        "x0": lo_x,
        "x1": hi_x,
        "y0": lo_y,
        "y1": hi_y,
        "fx0": lo_x,
        "fx1": hi_x,
        "fy0": lo_y,
        "fy1": hi_y,
        "xscale": "Linear",
        "yscale": "Linear",
        "invert_x": x0 > x1,
        "invert_y": y0 > y1,
        "layout_key": None,
    }


def _compute_path_data_bounds(
    path_verts: list[tuple[float, float]],
    path_codes: list[int] | None,
) -> tuple[list[float], list[float]] | None:
    sampled = _sample_path_subpaths(path_verts, path_codes, linear_subdiv=2)
    flat = [p for sub in sampled for p in sub if _is_finite_pt(p)]
    if len(flat) < 2:
        return None
    xs = [p[0] for p in flat]
    ys = [p[1] for p in flat]
    return ([min(xs), max(xs)], [min(ys), max(ys)])


def _extract_path_arrow_live_state(
    ax: Axes | _AxesMixinHost,
    patch: Any,
    *,
    fallback_verts: list[tuple[float, float]] | None = None,
    fallback_codes: list[int] | None = None,
) -> dict[str, Any] | None:
    """Read current live style, path, visibility, and arrowhead parameters from ``patch``."""
    raw_path = getattr(patch, "_path_original", None)
    if raw_path is None:
        raw_path = getattr(patch, "path", None)
    if raw_path is None and callable(getattr(patch, "get_path", None)):
        raw_path = patch.get_path()
    extracted = _extract_path_vertices_codes(raw_path)
    if extracted is not None:
        path_verts, path_codes = extracted
    elif fallback_verts is not None:
        path_verts, path_codes = fallback_verts, fallback_codes
    else:
        return None

    style = _extract_patch_style(patch)
    visible = _is_visible(patch)
    is_axes_tf = _is_axes_transform(ax, style["transform"])
    needs_tf = is_axes_tf or _needs_point_transform(ax, style["transform"])

    arrowstyle = (
        patch.get_arrowstyle()
        if callable(getattr(patch, "get_arrowstyle", None))
        else getattr(patch, "_arrowstyle", "->")
    )
    mscale = float(
        patch.get_mutation_scale()
        if callable(getattr(patch, "get_mutation_scale", None))
        else getattr(patch, "_mutation_scale", 1.0)
    )
    shrink_a = max(0.0, float(getattr(patch, "shrinkA", 0.0)))
    shrink_b = max(0.0, float(getattr(patch, "shrinkB", 0.0)))
    head_a, head_b, filled, hl_scale, hw_scale = _parse_arrowstyle(arrowstyle)
    tail_w_scale = _parse_arrowstyle_tail_width(arrowstyle)

    ec = style["edgecolor"]
    fc = style["facecolor"]
    if ec is not None and not _is_none_color(ec):
        col = ec
    elif fc is not None and not _is_none_color(fc):
        col = fc
    else:
        col = "#000000"

    # Distinguish explicit `facecolor="none"` (hollow head) from unset facecolor.
    explicit_none_fc = False
    has_explicit_fc = fc is not None and not _is_none_color(fc)
    if isinstance(patch, FancyArrowPatch):
        raw_fc_attr = getattr(patch, "_facecolor", None)
        if not style["fill"] or (
            raw_fc_attr is not None and _is_none_color(_coerce_color(raw_fc_attr))
        ):
            explicit_none_fc = True
            has_explicit_fc = False
    else:
        orig_fc = getattr(patch, "_original_facecolor", "sentinel")
        if orig_fc is None:
            has_explicit_fc = False
        elif not style["fill"] or _is_none_color(_coerce_color(orig_fc)):
            explicit_none_fc = True
            has_explicit_fc = False

    if not filled or explicit_none_fc:
        head_fc = "none"
    elif has_explicit_fc and fc is not None:
        head_fc = fc
    else:
        head_fc = col
    head_ec = col

    alpha = float(style["alpha"])
    lw = float(style["linewidth"]) if style["linewidth"] is not None else 1.2
    ls = style["linestyle"]
    eff_lw = max(0.5, tail_w_scale * mscale) if tail_w_scale is not None else lw
    is_hollow = filled and _is_none_color(head_fc)
    head_ew = lw if is_hollow else 0.5
    pullback = 0.95 if (is_hollow or tail_w_scale is not None) else 0.55

    hl_pt = max(0.5, mscale * hl_scale)
    hw_half_pt = max(0.25, mscale * hw_scale)
    drawable = visible and ls != "none" and eff_lw > 0.0
    data_bounds = (
        _compute_path_data_bounds(path_verts, path_codes)
        if (drawable and not needs_tf)
        else None
    )
    bounds_sig = (
        drawable,
        needs_tf,
        None
        if data_bounds is None
        else (
            tuple(round(v, 9) for v in data_bounds[0]),
            tuple(round(v, 9) for v in data_bounds[1]),
        ),
    )

    path_sig = (
        tuple(
            (
                None if not math.isfinite(p[0]) else round(p[0], 9),
                None if not math.isfinite(p[1]) else round(p[1], 9),
            )
            for p in path_verts
        ),
        tuple(path_codes) if path_codes is not None else None,
    )
    style_sig = (
        drawable,
        col,
        head_fc,
        head_ec,
        round(lw, 6),
        round(eff_lw, 6),
        round(head_ew, 6),
        ls,
        round(alpha, 6),
        int(style["zorder"]),
        head_a,
        head_b,
        filled,
        round(hl_pt, 6),
        round(hw_half_pt, 6),
        round(shrink_a, 6),
        round(shrink_b, 6),
        round(pullback, 6),
        is_axes_tf,
        needs_tf,
        path_sig,
    )

    return {
        "path_verts": path_verts,
        "path_codes": path_codes,
        "visible": drawable,
        "col": col,
        "head_fc": head_fc,
        "head_ec": head_ec,
        "head_ew": head_ew,
        "lw": lw,
        "eff_lw": eff_lw,
        "ls": ls,
        "alpha": alpha,
        "zorder": int(style["zorder"]),
        "transform": style["transform"],
        "is_axes_tf": is_axes_tf,
        "needs_tf": needs_tf,
        "head_a": head_a,
        "head_b": head_b,
        "filled": filled,
        "hl_pt": hl_pt,
        "hw_half_pt": hw_half_pt,
        "shrink_a": shrink_a,
        "shrink_b": shrink_b,
        "pullback": pullback,
        "data_bounds": data_bounds,
        "bounds_sig": bounds_sig,
        "style_sig": style_sig,
    }


def _color_to_serde(color: str) -> dict[str, float]:
    from .colors import parse_color_rgba

    if _is_none_color(color):
        return {"r": 0.0, "g": 0.0, "b": 0.0, "a": 0.0}
    r, g, b, a = parse_color_rgba(color)
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}


def _ls_to_serde(ls: str | None) -> str:
    if ls == "--":
        return "Dashed"
    if ls == ":":
        return "Dotted"
    if ls == "-.":
        return "DashDot"
    if ls == "none":
        return "None"
    return "Solid"


def _apply_path_arrow_to_spec(
    ax_spec: dict[str, Any],
    rec: dict[str, Any],
    live: dict[str, Any],
    geom: dict[str, Any] | None,
) -> bool:
    """Update shaft and arrowhead series/patches in ``ax_spec`` for a path-only arrow."""
    series_list = ax_spec.get("series")
    if not isinstance(series_list, list):
        series_list = []
        ax_spec["series"] = series_list
    patches_list = ax_spec.get("patches")
    if not isinstance(patches_list, list):
        patches_list = []
        ax_spec["patches"] = patches_list

    visible = bool(live["visible"]) and geom is not None
    shaft_d: list[tuple[float, float]] = (
        geom["shaft_data"] if (visible and geom is not None) else []
    )
    s_idx = rec.get("shaft_series_idx")
    if (
        s_idx is not None
        and 0 <= s_idx < len(series_list)
        and isinstance(series_list[s_idx], dict)
        and isinstance(series_list[s_idx].get("Line"), dict)
    ):
        line_body = series_list[s_idx]["Line"]
        line_body["x"] = [
            None if not math.isfinite(p[0]) else float(p[0]) for p in shaft_d
        ]
        line_body["y"] = [
            None if not math.isfinite(p[1]) else float(p[1]) for p in shaft_d
        ]
        line_body["color"] = _color_to_serde(live["col"])
        line_body["linewidth"] = float(live["eff_lw"])
        line_body["linestyle"] = _ls_to_serde(live["ls"])
        line_body["alpha"] = float(live["alpha"])
        line_body["zorder"] = int(live["zorder"])
        line_body["exclude_from_bounds"] = bool(live["needs_tf"] or not visible)
        data_bounds = live.get("data_bounds")
        if visible and not live["needs_tf"] and data_bounds is not None:
            line_body["bounds_override"] = [list(data_bounds[0]), list(data_bounds[1])]
        else:
            line_body.pop("bounds_override", None)

    for head_flag, key_patch, key_line, head_key in (
        ("head_b", "head_b_patch_idx", "head_b_series_idx", "head_b_data"),
        ("head_a", "head_a_patch_idx", "head_a_series_idx", "head_a_data"),
    ):
        head_pts = (
            geom[head_key]
            if (visible and geom is not None and live[head_flag])
            else None
        )
        p_idx = rec.get(key_patch)
        l_idx = rec.get(key_line)

        if (
            head_pts is not None
            and len(head_pts) >= 3
            and all(_is_finite_pt(p) for p in head_pts)
        ):
            if live["filled"]:
                poly_obj = {
                    "Polygon": {
                        "points": [[float(p[0]), float(p[1])] for p in head_pts],
                        "facecolor": _color_to_serde(live["head_fc"]),
                        "edgecolor": _color_to_serde(live["head_ec"]),
                        "edgewidth": float(live["head_ew"]),
                        "alpha": float(live["alpha"]),
                        "hatch": "None",
                        "zorder": int(live["zorder"]),
                        "exclude_from_bounds": True,
                    }
                }
                if p_idx is not None and 0 <= p_idx < len(patches_list):
                    patches_list[p_idx] = poly_obj
                else:
                    rec[key_patch] = len(patches_list)
                    patches_list.append(poly_obj)
                if (
                    l_idx is not None
                    and 0 <= l_idx < len(series_list)
                    and isinstance(series_list[l_idx], dict)
                    and isinstance(series_list[l_idx].get("Line"), dict)
                ):
                    series_list[l_idx]["Line"]["x"] = []
                    series_list[l_idx]["Line"]["y"] = []
            else:
                line_obj = {
                    "Line": {
                        "x": [float(p[0]) for p in head_pts],
                        "y": [float(p[1]) for p in head_pts],
                        "label": None,
                        "color": _color_to_serde(live["col"]),
                        "linewidth": float(live["lw"]),
                        "linestyle": "Solid",
                        "dash_pattern": None,
                        "dash_offset": None,
                        "capstyle": None,
                        "marker": "None",
                        "markersize": 6.0,
                        "markerfacecolor": None,
                        "markeredgecolor": None,
                        "markeredgewidth": None,
                        "alpha": float(live["alpha"]),
                        "step": "None",
                        "zorder": int(live["zorder"]),
                        "exclude_from_bounds": True,
                    }
                }
                if l_idx is not None and 0 <= l_idx < len(series_list):
                    series_list[l_idx] = line_obj
                else:
                    rec[key_line] = len(series_list)
                    series_list.append(line_obj)
                if (
                    p_idx is not None
                    and 0 <= p_idx < len(patches_list)
                    and isinstance(patches_list[p_idx], dict)
                    and isinstance(patches_list[p_idx].get("Polygon"), dict)
                ):
                    patches_list[p_idx]["Polygon"]["points"] = []
        else:
            if (
                p_idx is not None
                and 0 <= p_idx < len(patches_list)
                and isinstance(patches_list[p_idx], dict)
                and isinstance(patches_list[p_idx].get("Polygon"), dict)
            ):
                patches_list[p_idx]["Polygon"]["points"] = []
            if (
                l_idx is not None
                and 0 <= l_idx < len(series_list)
                and isinstance(series_list[l_idx], dict)
                and isinstance(series_list[l_idx].get("Line"), dict)
            ):
                series_list[l_idx]["Line"]["x"] = []
                series_list[l_idx]["Line"]["y"] = []
    return True


def _draw_path_fancy_arrow(
    ax: Axes | _AxesMixinHost,
    patch: Any,
    style: dict[str, Any],
    path_verts: list[tuple[float, float]],
    path_codes: list[int] | None,
) -> None:
    """Render a path-only ``FancyArrowPatch(path=...)`` onto ``ax`` with live resync."""
    del style
    live = _extract_path_arrow_live_state(
        ax, patch, fallback_verts=path_verts, fallback_codes=path_codes
    )
    if live is None:
        return

    bridge = axes_bridge(ax)
    state = None
    is_live_cartesian = False
    patch_count_before: int | None = None
    if bridge.has_method("layout_json") and (
        bridge.has_method("spec_meta_json") or bridge.has_method("to_json")
    ):
        try:
            cur_spec = bridge.spec_meta()
            ax_entry, _, _ = _find_axes_spec_and_host(cur_spec, int(ax._id))
            if ax_entry is not None and isinstance(ax_entry.get("patches"), list):
                patch_count_before = len(ax_entry["patches"])
            if (
                ax_entry is not None
                and ax_entry.get("projection", "Cartesian2D") == "Cartesian2D"
            ):
                is_live_cartesian = True
                cur_layout = bridge.layout()
                state = _extract_cartesian_transform_state(
                    cur_spec, cur_layout, int(ax._id)
                )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "Failed to read cartesian transform state before path arrow emit: %s",
                exc,
            )
            state = None

    sampled_raw = _sample_path_subpaths(
        live["path_verts"], live["path_codes"], linear_subdiv=2
    )
    flat_raw = [p for sub in sampled_raw for p in sub if _is_finite_pt(p)]
    if len(flat_raw) < 2 and live["visible"]:
        return

    if state is None and len(flat_raw) >= 2:
        xs_raw = [p[0] for p in flat_raw]
        ys_raw = [p[1] for p in flat_raw]
        state = _fallback_path_cartesian_state(
            ax, (min(xs_raw), min(ys_raw)), (max(xs_raw), max(ys_raw))
        )

    geom: dict[str, Any] | None = None
    if live["visible"] and state is not None:
        geom = _compute_path_arrow_display_geometry(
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
        if geom is None and len(flat_raw) >= 2:
            fb_pts = _transform_points(ax, flat_raw, live["transform"])
            geom = {
                "shaft_data": fb_pts,
                "head_b_data": [fb_pts[-1], fb_pts[0], fb_pts[-1]]
                if live["head_b"]
                else None,
                "head_a_data": [fb_pts[0], fb_pts[-1], fb_pts[0]]
                if live["head_a"]
                else None,
            }

    shaft_bounds_override: tuple[list[float], list[float]] | None = None
    if live["visible"] and not live["needs_tf"] and len(flat_raw) >= 2:
        xs_raw = [p[0] for p in flat_raw]
        ys_raw = [p[1] for p in flat_raw]
        shaft_bounds_override = (
            [min(xs_raw), max(xs_raw)],
            [min(ys_raw), max(ys_raw)],
        )

    shaft_data = geom["shaft_data"] if (live["visible"] and geom is not None) else []
    shaft_series_idx = bridge.add_line(
        [p[0] for p in shaft_data],
        [p[1] for p in shaft_data],
        label=None,
        color=live["col"],
        linewidth=live["eff_lw"],
        linestyle=live["ls"],
        alpha=live["alpha"],
        zorder=live["zorder"],
        bounds_override=shaft_bounds_override,
        exclude_from_bounds=bool(live["needs_tf"] or not live["visible"]),
    )

    head_b_patch_idx: int | None = None
    head_b_series_idx: int | None = None
    head_a_patch_idx: int | None = None
    head_a_series_idx: int | None = None

    if live["visible"] and geom is not None:
        if live["head_b"] and geom["head_b_data"] is not None:
            hb = geom["head_b_data"]
            if live["filled"]:
                bridge.add_polygon(
                    np.asarray(hb, dtype=np.float64),
                    facecolor=live["head_fc"],
                    edgecolor=live["head_ec"],
                    edgewidth=live["head_ew"],
                    alpha=live["alpha"],
                    zorder=live["zorder"],
                    exclude_from_bounds=True,
                )
                if patch_count_before is not None:
                    head_b_patch_idx = patch_count_before
                    patch_count_before += 1
            else:
                head_b_series_idx = bridge.add_line(
                    [p[0] for p in hb],
                    [p[1] for p in hb],
                    label=None,
                    color=live["col"],
                    linewidth=live["lw"],
                    linestyle="-",
                    alpha=live["alpha"],
                    zorder=live["zorder"],
                    exclude_from_bounds=True,
                )

        if live["head_a"] and geom["head_a_data"] is not None:
            ha = geom["head_a_data"]
            if live["filled"]:
                bridge.add_polygon(
                    np.asarray(ha, dtype=np.float64),
                    facecolor=live["head_fc"],
                    edgecolor=live["head_ec"],
                    edgewidth=live["head_ew"],
                    alpha=live["alpha"],
                    zorder=live["zorder"],
                    exclude_from_bounds=True,
                )
                if patch_count_before is not None:
                    head_a_patch_idx = patch_count_before
                    patch_count_before += 1
            else:
                head_a_series_idx = bridge.add_line(
                    [p[0] for p in ha],
                    [p[1] for p in ha],
                    label=None,
                    color=live["col"],
                    linewidth=live["lw"],
                    linestyle="-",
                    alpha=live["alpha"],
                    zorder=live["zorder"],
                    exclude_from_bounds=True,
                )

    if is_live_cartesian:
        _register_fancy_arrow_record(
            ax,
            {
                "mode": "path_arrow",
                "artist": patch,
                "detached": False,
                "owner_handle": bridge.current_handle(),
                "layout_key": None,
                "style_sig": live["style_sig"],
                "bounds_sig": live["bounds_sig"],
                "path_verts": live["path_verts"],
                "path_codes": live["path_codes"],
                "is_axes_transform": live["is_axes_tf"],
                "transform": live["transform"]
                if live["needs_tf"] and not live["is_axes_tf"]
                else None,
                "head_a": live["head_a"],
                "head_b": live["head_b"],
                "filled": live["filled"],
                "hl_pt": live["hl_pt"],
                "hw_half_pt": live["hw_half_pt"],
                "shrink_a": live["shrink_a"],
                "shrink_b": live["shrink_b"],
                "pullback": live["pullback"],
                "shaft_series_idx": shaft_series_idx,
                "head_b_patch_idx": head_b_patch_idx,
                "head_b_series_idx": head_b_series_idx,
                "head_a_patch_idx": head_a_patch_idx,
                "head_a_series_idx": head_a_series_idx,
            },
        )


def _presync_path_arrow_data_bounds(
    fig: object, candidates: list[Any], fig_handle: object
) -> bool:
    """Restore or clear untrimmed data bounds for path arrows whose visibility/bounds changed.

    Runs before display geometry resolution so revealing an initially ``visible=False``
    arrow on autoscaled axes settles final limits before arrowhead points are computed.
    """
    pending: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for ax in candidates:
        if getattr(ax, "_handle", None) is not fig_handle:
            continue
        ax_id = int(ax._id)
        for rec in getattr(ax, "_fancy_arrows", ()):
            if (
                rec.get("detached")
                or rec.get("owner_handle") is not fig_handle
                or rec.get("mode") != "path_arrow"
            ):
                continue
            artist = rec.get("artist")
            if artist is None:
                continue
            live = _extract_path_arrow_live_state(
                ax,
                artist,
                fallback_verts=rec["path_verts"],
                fallback_codes=rec.get("path_codes"),
            )
            if live is None:
                continue
            if live["bounds_sig"] != rec.get("bounds_sig"):
                pending.append((ax_id, rec, live))
    if not pending:
        return False

    fb = figure_bridge(fig)
    try:
        spec_doc = fb.spec_dict()
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug(
            "Failed to decode spec JSON for path arrow bounds pre-sync: %s", exc
        )
        return False

    changed = False
    for ax_id, rec, live in pending:
        ax_sp, _, _ = _find_axes_spec_and_host(spec_doc, ax_id)
        if ax_sp is None:
            continue
        series_list = ax_sp.get("series")
        s_idx = rec.get("shaft_series_idx")
        if (
            s_idx is not None
            and isinstance(series_list, list)
            and 0 <= s_idx < len(series_list)
            and isinstance(series_list[s_idx], dict)
            and isinstance(series_list[s_idx].get("Line"), dict)
        ):
            line_body = series_list[s_idx]["Line"]
            data_bounds = live.get("data_bounds")
            if live["visible"] and not live["needs_tf"] and data_bounds is not None:
                line_body["bounds_override"] = [
                    list(data_bounds[0]),
                    list(data_bounds[1]),
                ]
                line_body["exclude_from_bounds"] = False
                if not line_body.get("x"):
                    line_body["x"] = list(data_bounds[0])
                    line_body["y"] = list(data_bounds[1])
            else:
                line_body.pop("bounds_override", None)
                line_body["exclude_from_bounds"] = True
                if not live["visible"]:
                    line_body["x"] = []
                    line_body["y"] = []
            rec["bounds_sig"] = live["bounds_sig"]
            rec["layout_key"] = None
            changed = True

    if changed:
        fb.restore_spec_dict(spec_doc)
    return changed
