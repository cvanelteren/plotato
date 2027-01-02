"""FancyArrowPatch and Line2D drawing helpers."""

from __future__ import annotations

import logging
import math
from typing import Any, TYPE_CHECKING, cast


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._patches_coerce import (
    _apply_alpha_to_color,
    _axes_limits,
    _coerce_color,
    _is_axes_transform,
    _is_none_color,
    _needs_point_transform,
    _normalize_linestyle,
    _normalize_marker,
    _transform_points,
)
from ._patches_curves import _parse_arrowstyle, _parse_connectionstyle
from ._patches_emit import (
    _coerce_zorder,
    _extract_artist_transform,
    _extract_patch_style,
    _is_visible,
    _register_transformed_patch_record,
)
from ._patches_fancy import FancyArrowPatch
from ._patches_path_arrow import _draw_path_fancy_arrow
from ._patches_path_geom import _extract_path_vertices_codes
from ._patches_scale_bridge import (
    _compute_fancy_arrow_display_geometry,
    _extract_cartesian_transform_state,
    _register_fancy_arrow_record,
)
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_and_host

_LOGGER = logging.getLogger("plotato")


def _fallback_cartesian_state(
    ax: Axes | _AxesMixinHost,
    p_a: tuple[float, float],
    p_b: tuple[float, float],
) -> dict[str, Any]:
    """Fallback linear transform state for non-Cartesian projections (e.g. Taylor/polar)."""
    x0, x1 = _axes_limits(ax, "x")
    y0, y1 = _axes_limits(ax, "y")
    span_x = abs(x1 - x0)
    span_y = abs(y1 - y0)
    if span_x <= 1e-12:
        x0, x1 = min(p_a[0], p_b[0]), max(p_a[0], p_b[0])
        if abs(x1 - x0) <= 1e-12:
            x0, x1 = 0.0, 1.0
    if span_y <= 1e-12:
        y0, y1 = min(p_a[1], p_b[1]), max(p_a[1], p_b[1])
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
        except (AttributeError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_patches_draw_arrow._fallback_cartesian_state: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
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


def _conn_coord_for_axes(coords: Any, owner_ax: Any) -> Any:
    if isinstance(coords, str):
        key = coords.strip().lower().replace("_", " ")
        if owner_ax is not None:
            if key == "data":
                return owner_ax.transData
            if key in ("axes fraction", "axes"):
                return owner_ax.transAxes
        return coords
    return coords


def _draw_connection_patch(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    if not _is_visible(patch):
        return
    style = _extract_patch_style(patch)
    xy1 = getattr(patch, "xy1", None)
    xy2 = getattr(patch, "xy2", None)
    if xy1 is None or xy2 is None or len(xy1) < 2 or len(xy2) < 2:
        return
    coords1 = getattr(patch, "coords1", "data")
    coords2 = getattr(patch, "coords2", coords1)
    axes_a = getattr(patch, "axesA", None)
    axes_b = getattr(patch, "axesB", None)
    if axes_a is None and not getattr(ax, "_is_figure_overlay", False):
        axes_a = ax
    if axes_b is None:
        axes_b = axes_a

    fig = getattr(ax, "_figure", None) or getattr(axes_b, "_figure", None)
    if fig is None and axes_a is not None:
        fig = getattr(axes_a, "_figure", None)
    overlay_ax = (
        ax
        if getattr(ax, "_is_figure_overlay", False) or fig is None
        else fig._ensure_figure_overlay_axes()
    )
    host_ax = (
        axes_b if axes_b is not None else (axes_a if axes_a is not None else overlay_ax)
    )
    textcoords_tf = _conn_coord_for_axes(coords1, axes_a)
    xycoords_tf = _conn_coord_for_axes(coords2, axes_b)

    from .annotate_helpers import (
        _data_to_axes_frac,
        _get_axes_bounds,
        _get_axes_scale_and_inversion,
        _get_layout_metrics_pt,
        draw_styled_arrow as _draw_styled_arrow,
        resolve_coord as _resolve_coord,
    )

    b_l, b_b, b_w, b_h, f_w, f_h, _ = _get_layout_metrics_pt(host_ax)
    (hx0, hx1), (hy0, hy1) = _get_axes_bounds(host_ax)
    hxs, hys, hix, hiy = _get_axes_scale_and_inversion(host_ax)
    pt1 = (float(xy1[0]), float(xy1[1]))
    pt2 = (float(xy2[0]), float(xy2[1]))
    d_end = _resolve_coord(host_ax, pt2, xycoords_tf)
    d_start = _resolve_coord(host_ax, pt1, textcoords_tf, ref_xy=d_end)
    ue = _data_to_axes_frac(d_end[0], hx0, hx1, hxs, hix)
    ve = _data_to_axes_frac(d_end[1], hy0, hy1, hys, hiy)
    us = _data_to_axes_frac(d_start[0], hx0, hx1, hxs, hix)
    vs = _data_to_axes_frac(d_start[1], hy0, hy1, hys, hiy)
    xy_end_fig = ((b_l + ue * b_w) / f_w, (b_b + ve * b_h) / f_h)
    xy_start_fig = ((b_l + us * b_w) / f_w, (b_b + vs * b_h) / f_h)

    arrowstyle = (
        patch.get_arrowstyle()
        if callable(getattr(patch, "get_arrowstyle", None))
        else getattr(patch, "_arrowstyle", "->")
    )
    connstyle = (
        patch.get_connectionstyle()
        if callable(getattr(patch, "get_connectionstyle", None))
        else getattr(patch, "_connectionstyle", "arc3,rad=0.0")
    )
    mscale = float(
        patch.get_mutation_scale()
        if callable(getattr(patch, "get_mutation_scale", None))
        else getattr(patch, "_mutation_scale", 10.0)
    )
    shrink_a = max(0.0, float(getattr(patch, "shrinkA", 0.0)))
    shrink_b = max(0.0, float(getattr(patch, "shrinkB", 0.0)))
    head_a, head_b, filled, hl_scale, hw_scale = _parse_arrowstyle(arrowstyle)
    _conn_kind, rad = _parse_connectionstyle(connstyle)
    if head_a and head_b:
        arrowstyle_str = "<|-|>" if filled else "<->"
    elif head_b:
        arrowstyle_str = "-|>" if filled else "->"
    elif head_a:
        arrowstyle_str = "<|-" if filled else "<-"
    else:
        arrowstyle_str = "-"

    ec = style["edgecolor"]
    fc = style["facecolor"]
    if ec is not None and not _is_none_color(ec):
        col = ec
    elif fc is not None and not _is_none_color(fc):
        col = fc
    else:
        col = "#000000"
    lw = style["linewidth"] if style["linewidth"] is not None else 1.2
    ls = style["linestyle"]
    if ls == "none" or lw <= 0.0:
        return
    hl_pt = max(2.0, mscale * hl_scale)
    hw_pt = max(1.5, 2.0 * mscale * hw_scale)
    props: dict[str, Any] = {
        "arrowstyle": arrowstyle_str,
        "connectionstyle": f"arc3,rad={rad}",
        "color": col,
        "edgecolor": col,
        "facecolor": col,
        "linewidth": lw,
        "linestyle": ls if ls is not None else "-",
        "alpha": style["alpha"],
        "shrinkA": shrink_a,
        "shrinkB": shrink_b,
        "head_length": hl_pt,
        "head_width": hw_pt,
    }
    _draw_styled_arrow(
        cast("Axes", overlay_ax),
        xy_end_fig,
        xy_start_fig,
        props,
        text=None,
        linewidth=float(lw),
        force_custom=True,
    )
    if hasattr(overlay_ax, "_custom_arrows") and overlay_ax._custom_arrows:
        overlay_ax._custom_arrows[-1]["cross_source"] = {
            "host_ax": host_ax,
            "xy": pt2,
            "xycoords": xycoords_tf,
            "xytext": pt1,
            "textcoords": textcoords_tf,
        }


def _draw_fancy_arrow(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    if type(patch).__name__ == "ConnectionPatch" or (
        hasattr(patch, "xy1") and hasattr(patch, "xy2") and hasattr(patch, "coords1")
    ):
        _draw_connection_patch(ax, patch)
        return
    style = _extract_patch_style(patch)
    pair = getattr(patch, "_posA_posB", None)
    if pair is None or len(pair) < 2 or pair[0] is None or pair[1] is None:
        raw_path = getattr(patch, "_path_original", None)
        if raw_path is None:
            raw_path = getattr(patch, "path", None)
        if raw_path is None and callable(getattr(patch, "get_path", None)):
            raw_path = patch.get_path()
        extracted = _extract_path_vertices_codes(raw_path)
        if extracted is None:
            return
        _draw_path_fancy_arrow(ax, patch, style, extracted[0], extracted[1])
        return
    if not _is_visible(patch):
        return
    raw_a = (float(pair[0][0]), float(pair[0][1]))
    raw_b = (float(pair[1][0]), float(pair[1][1]))
    tf = style["transform"]
    is_axes_tf = tf is not None and _is_axes_transform(ax, tf)
    needs_tf = is_axes_tf or (tf is not None and _needs_point_transform(ax, tf))

    if not needs_tf and math.hypot(raw_b[0] - raw_a[0], raw_b[1] - raw_a[1]) <= 1e-12:
        return
    if needs_tf and math.hypot(raw_b[0] - raw_a[0], raw_b[1] - raw_a[1]) <= 1e-12:
        return

    arrowstyle = (
        patch.get_arrowstyle()
        if callable(getattr(patch, "get_arrowstyle", None))
        else getattr(patch, "_arrowstyle", "->")
    )
    connstyle = (
        patch.get_connectionstyle()
        if callable(getattr(patch, "get_connectionstyle", None))
        else getattr(patch, "_connectionstyle", "arc3,rad=0.0")
    )
    mscale = float(
        patch.get_mutation_scale()
        if callable(getattr(patch, "get_mutation_scale", None))
        else getattr(patch, "_mutation_scale", 1.0)
    )
    shrink_a = max(0.0, float(getattr(patch, "shrinkA", 0.0)))
    shrink_b = max(0.0, float(getattr(patch, "shrinkB", 0.0)))

    head_a, head_b, filled, hl_scale, hw_scale = _parse_arrowstyle(arrowstyle)
    _conn_kind, rad = _parse_connectionstyle(connstyle)

    # Resolve arrow color: prefer edgecolor, then facecolor, then black.
    ec = style["edgecolor"]
    fc = style["facecolor"]
    if ec is not None and not _is_none_color(ec):
        col = ec
    elif fc is not None and not _is_none_color(fc):
        col = fc
    else:
        col = "#000000"

    # For filled arrowheads (e.g. "-|>", "fancy", "simple"), honor an explicit distinct
    # facecolor on the head polygon while keeping shaft/outline on `col`.
    has_explicit_fc = fc is not None and not _is_none_color(fc)
    if has_explicit_fc and not isinstance(patch, FancyArrowPatch):
        # Matplotlib Patch stores `_original_facecolor`; when None, `get_facecolor()` is
        # Matplotlib's default C0 blue rather than a user-specified fill color.
        orig_fc = getattr(patch, "_original_facecolor", "sentinel")
        if orig_fc is None:
            has_explicit_fc = False
    head_fc = fc if (filled and has_explicit_fc) else col
    head_ec = col

    alpha = style["alpha"]
    lw = style["linewidth"] if style["linewidth"] is not None else 1.2
    ls = style["linestyle"]
    if ls == "none" or lw <= 0.0:
        return

    is_curved = abs(rad) > 1e-9
    dashed = ls not in (None, "-", "none")
    hl_pt = max(0.5, mscale * hl_scale)
    hw_half_pt = max(0.25, mscale * hw_scale)
    hl_arrow_pt = max(1.0, hl_pt)
    hw_arrow_pt = max(1.0, 2.0 * hw_half_pt)

    # Straight, solid, uniform-color filled arrows with zero shrink in data coordinates
    # use native Rust `add_arrow` directly. Open chevron styles (`->`, `<-`, `<->`) and
    # distinct-facecolor filled heads route through the unified shaft + head path below so
    # straight and curved arrows share identical head fill and open/filled geometry.
    use_native_arrow = (
        not is_curved
        and not dashed
        and (head_a or head_b)
        and filled
        and head_fc == col
    )
    bridge = axes_bridge(ax)
    if use_native_arrow and shrink_a <= 0.0 and shrink_b <= 0.0 and not needs_tf:
        col_alpha = _apply_alpha_to_color(col, alpha)
        if head_b and not head_a:
            bridge.add_arrow(
                raw_b[0],
                raw_b[1],
                [raw_a[0], raw_a[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            return
        if head_a and not head_b:
            bridge.add_arrow(
                raw_a[0],
                raw_a[1],
                [raw_b[0], raw_b[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            return
        mx = 0.5 * (raw_a[0] + raw_b[0])
        my = 0.5 * (raw_a[1] + raw_b[1])
        bridge.add_arrow(
            raw_b[0],
            raw_b[1],
            [mx, my],
            color=col_alpha,
            linewidth=lw,
            head_length=hl_arrow_pt,
            head_width=hw_arrow_pt,
            zorder=style["zorder"],
        )
        bridge.add_arrow(
            raw_a[0],
            raw_a[1],
            [mx, my],
            color=col_alpha,
            linewidth=lw,
            head_length=hl_arrow_pt,
            head_width=hw_arrow_pt,
            zorder=style["zorder"],
        )
        return

    # Inspect live Cartesian transform state (falls back cleanly for non-Cartesian axes)
    state = None
    is_live_cartesian = False
    patch_count_before: int | None = None
    handle = getattr(ax, "_handle", None)
    if (
        handle is not None
        and (hasattr(handle, "spec_meta_json") or hasattr(handle, "to_json"))
        and hasattr(handle, "layout_json")
    ):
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
                patch_count_before = len(ax_entry["patches"])
            if (
                ax_entry is not None
                and ax_entry.get("projection", "Cartesian2D") == "Cartesian2D"
            ):
                is_live_cartesian = True
                cur_layout = _json.loads(handle.layout_json())
                state = _extract_cartesian_transform_state(
                    cur_spec, cur_layout, int(ax._id)
                )
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "Failed to read cartesian transform state before fancy arrow emit: %s",
                exc,
            )
            state = None

    if state is None:
        state = _fallback_cartesian_state(ax, raw_a, raw_b)

    geom = _compute_fancy_arrow_display_geometry(
        pos_a=raw_a,
        pos_b=raw_b,
        is_axes_transform=is_axes_tf,
        rad=rad,
        head_a=head_a,
        head_b=head_b,
        filled=filled,
        hl_pt=hl_pt,
        hw_half_pt=hw_half_pt,
        shrink_a=shrink_a,
        shrink_b=shrink_b,
        state=state,
        transform=style["transform"] if needs_tf and not is_axes_tf else None,
        ax=ax,
    )
    if geom is None:
        # Placeholder geometry when coordinates are outside current default limits (e.g. log
        # scale or limits set after add_patch); sync_fancy_arrows_in_spec will recompute on render.
        sa_fb, sb_fb = (
            _transform_points(ax, [raw_a, raw_b], tf)
            if tf is not None
            else (raw_a, raw_b)
        )
        geom = {
            "sa_data": sa_fb,
            "sb_data": sb_fb,
            "mid_data": (0.5 * (sa_fb[0] + sb_fb[0]), 0.5 * (sa_fb[1] + sb_fb[1])),
            "shaft_data": [sa_fb, sb_fb],
            "head_b_data": [sb_fb, sa_fb, sb_fb] if head_b else None,
            "head_a_data": [sa_fb, sb_fb, sa_fb] if head_a else None,
        }

    # Straight solid uniform-color filled arrows with shrinkA/shrinkB or axes transform:
    # use PatchSpec::Arrow with live endpoint sync.
    if use_native_arrow:
        sa_d = geom["sa_data"]
        sb_d = geom["sb_data"]
        mid_d = geom["mid_data"]
        col_alpha = _apply_alpha_to_color(col, alpha)
        arrow_b_idx: int | None = None
        arrow_a_idx: int | None = None

        if head_b and not head_a:
            bridge.add_arrow(
                sb_d[0],
                sb_d[1],
                [sa_d[0], sa_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            if patch_count_before is not None:
                arrow_b_idx = patch_count_before
        elif head_a and not head_b:
            bridge.add_arrow(
                sa_d[0],
                sa_d[1],
                [sb_d[0], sb_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            if patch_count_before is not None:
                arrow_a_idx = patch_count_before
        else:
            bridge.add_arrow(
                sb_d[0],
                sb_d[1],
                [mid_d[0], mid_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            bridge.add_arrow(
                sa_d[0],
                sa_d[1],
                [mid_d[0], mid_d[1]],
                color=col_alpha,
                linewidth=lw,
                head_length=hl_arrow_pt,
                head_width=hw_arrow_pt,
                zorder=style["zorder"],
            )
            if patch_count_before is not None:
                arrow_b_idx = patch_count_before
                arrow_a_idx = patch_count_before + 1

        if is_live_cartesian and (arrow_b_idx is not None or arrow_a_idx is not None):
            _register_fancy_arrow_record(
                ax,
                {
                    "mode": "straight_arrow",
                    "owner_handle": bridge.current_handle(),
                    "layout_key": None,
                    "pos_a": raw_a,
                    "pos_b": raw_b,
                    "is_axes_transform": is_axes_tf,
                    "transform": style["transform"]
                    if needs_tf and not is_axes_tf
                    else None,
                    "rad": rad,
                    "head_a": head_a,
                    "head_b": head_b,
                    "filled": filled,
                    "hl_pt": hl_pt,
                    "hw_half_pt": hw_half_pt,
                    "shrink_a": shrink_a,
                    "shrink_b": shrink_b,
                    "arrow_b_patch_idx": arrow_b_idx,
                    "arrow_a_patch_idx": arrow_a_idx,
                },
            )
        return

    # Curved shaft (arc3), headless "-", or dashed shaft.
    # Decouple autolimits from curved Bezier bulge and arrowhead polygons so repeated renders
    # converge in 1 pass to an exact fixed point (using only fixed user endpoints posA/posB).
    shaft_bounds_override: tuple[list[float], list[float]] | None = None
    shaft_exclude_bounds = needs_tf
    if not needs_tf:
        shaft_bounds_override = (
            [min(raw_a[0], raw_b[0]), max(raw_a[0], raw_b[0])],
            [min(raw_a[1], raw_b[1]), max(raw_a[1], raw_b[1])],
        )

    shaft_data = geom["shaft_data"]
    shaft_series_idx = bridge.add_line(
        [p[0] for p in shaft_data],
        [p[1] for p in shaft_data],
        label=None,
        color=col,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=style["zorder"],
        bounds_override=shaft_bounds_override,
        exclude_from_bounds=shaft_exclude_bounds,
    )

    head_b_patch_idx: int | None = None
    head_b_series_idx: int | None = None
    head_a_patch_idx: int | None = None
    head_a_series_idx: int | None = None

    if head_b and geom["head_b_data"] is not None:
        hb = geom["head_b_data"]
        if filled:
            bridge.add_polygon(
                np.asarray(hb, dtype=np.float64),
                facecolor=head_fc,
                edgecolor=head_ec,
                edgewidth=0.5,
                alpha=alpha,
                zorder=style["zorder"],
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
                color=col,
                linewidth=lw,
                linestyle="-",
                alpha=alpha,
                zorder=style["zorder"],
                exclude_from_bounds=True,
            )

    if head_a and geom["head_a_data"] is not None:
        ha = geom["head_a_data"]
        if filled:
            bridge.add_polygon(
                np.asarray(ha, dtype=np.float64),
                facecolor=head_fc,
                edgecolor=head_ec,
                edgewidth=0.5,
                alpha=alpha,
                zorder=style["zorder"],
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
                color=col,
                linewidth=lw,
                linestyle="-",
                alpha=alpha,
                zorder=style["zorder"],
                exclude_from_bounds=True,
            )

    if is_live_cartesian:
        _register_fancy_arrow_record(
            ax,
            {
                "mode": "curved_poly",
                "owner_handle": bridge.current_handle(),
                "layout_key": None,
                "pos_a": raw_a,
                "pos_b": raw_b,
                "is_axes_transform": is_axes_tf,
                "transform": style["transform"]
                if needs_tf and not is_axes_tf
                else None,
                "rad": rad,
                "head_a": head_a,
                "head_b": head_b,
                "filled": filled,
                "hl_pt": hl_pt,
                "hw_half_pt": hw_half_pt,
                "shrink_a": shrink_a,
                "shrink_b": shrink_b,
                "shaft_series_idx": shaft_series_idx,
                "head_b_patch_idx": head_b_patch_idx,
                "head_b_series_idx": head_b_series_idx,
                "head_a_patch_idx": head_a_patch_idx,
                "head_a_series_idx": head_a_series_idx,
            },
        )


def _draw_line2d(ax: Axes | _AxesMixinHost, line: Any) -> None:
    xdata = (
        line.get_xdata()
        if callable(getattr(line, "get_xdata", None))
        else getattr(line, "_xdata", [])
    )
    ydata = (
        line.get_ydata()
        if callable(getattr(line, "get_ydata", None))
        else getattr(line, "_ydata", [])
    )
    x_arr = np.asarray(xdata, dtype=np.float64).ravel()
    y_arr = np.asarray(ydata, dtype=np.float64).ravel()
    n = min(x_arr.size, y_arr.size)
    if n == 0:
        return
    x_arr = x_arr[:n]
    y_arr = y_arr[:n]

    transform = _extract_artist_transform(line)
    needs_tf = _needs_point_transform(ax, transform)
    raw_pts = [(float(xv), float(yv)) for xv, yv in zip(x_arr, y_arr)]
    if needs_tf:
        pts = _transform_points(ax, raw_pts, transform)
        x_arr = np.asarray([p[0] for p in pts], dtype=np.float64)
        y_arr = np.asarray([p[1] for p in pts], dtype=np.float64)

    get_col = getattr(line, "get_color", None)
    col = _coerce_color(
        get_col() if callable(get_col) else getattr(line, "color", None)
    )

    get_lw = getattr(line, "get_linewidth", None)
    raw_lw = get_lw() if callable(get_lw) else getattr(line, "linewidth", None)
    lw = None if raw_lw is None else float(np.asarray(raw_lw, dtype=np.float64))

    get_ls = getattr(line, "get_linestyle", None)
    ls = _normalize_linestyle(
        get_ls() if callable(get_ls) else getattr(line, "linestyle", None)
    )

    get_mk = getattr(line, "get_marker", None)
    marker = _normalize_marker(
        get_mk() if callable(get_mk) else getattr(line, "marker", None)
    )

    get_ms = getattr(line, "get_markersize", None)
    raw_ms = get_ms() if callable(get_ms) else getattr(line, "markersize", None)
    ms = None if raw_ms is None else float(np.asarray(raw_ms, dtype=np.float64))

    get_mfc = getattr(line, "get_markerfacecolor", None)
    mfc = _coerce_color(
        get_mfc() if callable(get_mfc) else getattr(line, "markerfacecolor", None)
    )

    get_mec = getattr(line, "get_markeredgecolor", None)
    mec = _coerce_color(
        get_mec() if callable(get_mec) else getattr(line, "markeredgecolor", None)
    )

    get_mew = getattr(line, "get_markeredgewidth", None)
    raw_mew = get_mew() if callable(get_mew) else getattr(line, "markeredgewidth", None)
    mew = None if raw_mew is None else float(np.asarray(raw_mew, dtype=np.float64))

    get_ds = getattr(line, "get_drawstyle", None)
    raw_ds = get_ds() if callable(get_ds) else getattr(line, "drawstyle", None)
    step = None if raw_ds is None else str(raw_ds)

    get_alpha = getattr(line, "get_alpha", None)
    raw_alpha = get_alpha() if callable(get_alpha) else getattr(line, "alpha", 1.0)
    alpha = (
        1.0
        if raw_alpha is None
        else float(np.clip(float(np.asarray(raw_alpha, dtype=np.float64)), 0.0, 1.0))
    )

    get_z = getattr(line, "get_zorder", None)
    raw_z = get_z() if callable(get_z) else getattr(line, "zorder", None)
    zorder = _coerce_zorder(raw_z)

    get_lbl = getattr(line, "get_label", None)
    raw_lbl = get_lbl() if callable(get_lbl) else getattr(line, "label", None)
    lbl = (
        raw_lbl
        if isinstance(raw_lbl, str) and raw_lbl and not raw_lbl.startswith("_")
        else None
    )

    line_idx = axes_bridge(ax).add_line(
        x_arr,
        y_arr,
        label=lbl,
        color=col,
        linewidth=lw,
        linestyle=ls,
        marker=marker,
        markersize=ms,
        markerfacecolor=mfc,
        markeredgecolor=mec,
        markeredgewidth=mew,
        alpha=alpha,
        step=step,
        zorder=zorder,
        exclude_from_bounds=needs_tf,
    )
    if needs_tf and line_idx is not None:
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": raw_pts,
                "transform": transform,
                "patch_idx": None,
                "line_idx": line_idx,
                "closed_line": False,
            },
        )
