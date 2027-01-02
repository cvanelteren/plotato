"""Shape-specific drawing helpers for standard patches and fancy boxes."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._patches_base import Rectangle
from ._patches_coerce import (
    _coerce_color,
    _is_none_color,
    _needs_point_transform,
    _normalize_hatch,
    _transform_points,
)
from ._patches_curves import _ellipse_points, _fancy_bbox_vertices, _wedge_vertices
from ._patches_emit import (
    _emit_closed_polygon,
    _extract_patch_style,
    _next_patch_idx,
    _register_transformed_patch_record,
)
from ._patches_shapes import RegularPolygon

# ---------------------------------------------------------------------------
# Per-primitive renderers
# ---------------------------------------------------------------------------


def _draw_rectangle(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    if (
        type(patch) is Rectangle
        and patch._transform is None
        and patch._angle == 0.0
        and patch._linestyle in (None, "-", "solid")
    ):
        fc = "none" if not patch._fill else _coerce_color(patch._facecolor)
        ec = _coerce_color(patch._edgecolor)
        lw = patch._linewidth
        if lw is not None and lw <= 0.0:
            ec = "none"
            lw = 0.0
        raw_alpha = patch._alpha
        alpha = (
            1.0
            if raw_alpha is None
            else (0.0 if raw_alpha < 0.0 else (1.0 if raw_alpha > 1.0 else raw_alpha))
        )
        raw_z = patch._zorder
        zorder = round(raw_z) if (raw_z is not None and math.isfinite(raw_z)) else 1
        axes_bridge(ax).add_rect(
            float(patch._x0),
            float(patch._y0),
            patch._width,
            patch._height,
            facecolor=fc,
            edgecolor=ec,
            edgewidth=lw,
            alpha=alpha,
            hatch=_normalize_hatch(patch._hatch, strict=True)
            if patch._hatch is not None
            else None,
            zorder=zorder,
        )
        return

    style = _extract_patch_style(patch)
    if type(patch) is Rectangle:
        rx = patch._x0
        ry = patch._y0
        w = patch._width
        h = patch._height
        angle = patch._angle
    else:
        if callable(getattr(patch, "get_xy", None)):
            rx, ry = patch.get_xy()
        else:
            rx, ry = getattr(patch, "xy", (0.0, 0.0))
        w = float(
            patch.get_width()
            if callable(getattr(patch, "get_width", None))
            else getattr(patch, "width", 0.0)
        )
        h = float(
            patch.get_height()
            if callable(getattr(patch, "get_height", None))
            else getattr(patch, "height", 0.0)
        )
        angle = float(
            patch.get_angle()
            if callable(getattr(patch, "get_angle", None))
            else getattr(patch, "angle", 0.0)
        )

    ls = style["linestyle"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    dashed = (
        ls not in (None, "-", "none")
        and not _is_none_color(ec)
        and (lw is None or lw > 0.0)
    )

    tf_raw = style["transform"]
    if tf_raw is None and abs(angle % 360.0) <= 1e-12 and not dashed:
        axes_bridge(ax).add_rect(
            float(rx),
            float(ry),
            w,
            h,
            facecolor=style["facecolor"],
            edgecolor=ec,
            edgewidth=lw,
            alpha=style["alpha"],
            hatch=style["hatch"],
            zorder=style["zorder"],
        )
        return

    needs_tf = _needs_point_transform(ax, style["transform"])
    if abs(angle % 360.0) <= 1e-12 and not dashed and not needs_tf:
        p0, p1 = _transform_points(
            ax,
            [(float(rx), float(ry)), (float(rx) + w, float(ry) + h)],
            style["transform"],
        )
        axes_bridge(ax).add_rect(
            p0[0],
            p0[1],
            p1[0] - p0[0],
            p1[1] - p0[1],
            facecolor=style["facecolor"],
            edgecolor=ec,
            edgewidth=lw,
            alpha=style["alpha"],
            hatch=style["hatch"],
            zorder=style["zorder"],
        )
        return

    if isinstance(patch, Rectangle):
        raw_corners = patch.get_corners()
    elif callable(getattr(patch, "get_corners", None)):
        raw_corners = [
            (float(pt[0]), float(pt[1]))
            for pt in np.asarray(patch.get_corners(), dtype=np.float64).reshape(-1, 2)
        ]
    else:
        x0, y0 = float(rx), float(ry)
        raw_pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
        if abs(angle % 360.0) > 1e-12:
            rad = math.radians(angle)
            ca, sa = math.cos(rad), math.sin(rad)
            raw_corners = [
                (
                    x0 + (px - x0) * ca - (py - y0) * sa,
                    y0 + (px - x0) * sa + (py - y0) * ca,
                )
                for px, py in raw_pts
            ]
        else:
            raw_corners = raw_pts
    corners = _transform_points(ax, raw_corners, style["transform"])
    _emit_closed_polygon(
        ax,
        corners,
        style,
        raw_pts=raw_corners if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_circle(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = (
        patch.get_center()
        if callable(getattr(patch, "get_center", None))
        else getattr(patch, "center", (0.0, 0.0))
    )
    radius = float(
        patch.get_radius()
        if callable(getattr(patch, "get_radius", None))
        else getattr(patch, "radius", 5.0)
    )
    cx, cy = float(center[0]), float(center[1])
    ls = style["linestyle"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    dashed = (
        ls not in (None, "-", "none")
        and not _is_none_color(ec)
        and (lw is None or lw > 0.0)
    )
    needs_tf = _needs_point_transform(ax, style["transform"])

    if not dashed and not needs_tf:
        axes_bridge(ax).add_circle(
            cx,
            cy,
            radius,
            facecolor=style["facecolor"],
            edgecolor=ec,
            edgewidth=lw,
            alpha=style["alpha"],
            hatch=style["hatch"],
            zorder=style["zorder"],
        )
        return

    raw_pts = _ellipse_points(cx, cy, 2.0 * radius, 2.0 * radius, closed_full=True)
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_ellipse(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = (
        patch.get_center()
        if callable(getattr(patch, "get_center", None))
        else getattr(patch, "center", (0.0, 0.0))
    )
    width = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "width", 1.0)
    )
    height = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "height", 1.0)
    )
    angle = float(
        patch.get_angle()
        if callable(getattr(patch, "get_angle", None))
        else getattr(patch, "angle", 0.0)
    )
    raw_pts = _ellipse_points(
        float(center[0]),
        float(center[1]),
        width,
        height,
        angle=angle,
        closed_full=True,
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_polygon(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    raw_xy = (
        patch.get_xy()
        if callable(getattr(patch, "get_xy", None))
        else getattr(patch, "xy", [])
    )
    arr = np.asarray(raw_xy, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] < 2:
        return
    closed = bool(
        patch.get_closed()
        if callable(getattr(patch, "get_closed", None))
        else getattr(patch, "closed", True)
    )

    raw_pts = [(float(row[0]), float(row[1])) for row in arr]
    # Matplotlib Polygon.get_xy() appends the closing vertex when closed=True.
    if (
        closed
        and len(raw_pts) > 3
        and math.hypot(raw_pts[-1][0] - raw_pts[0][0], raw_pts[-1][1] - raw_pts[0][1])
        <= 1e-12
    ):
        raw_pts.pop()
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])

    if closed:
        _emit_closed_polygon(
            ax,
            pts,
            style,
            raw_pts=raw_pts if needs_tf else None,
            exclude_from_bounds=needs_tf,
        )
        return

    # Open polygon: optionally fill interior (if fill=True) and stroke open polyline.
    fc = style["facecolor"]
    ec = style["edgecolor"]
    lw = style["linewidth"]
    ls = style["linestyle"]
    alpha = style["alpha"]
    patch_idx: int | None = None
    line_idx: int | None = None
    bridge = axes_bridge(ax)
    if len(pts) >= 3 and (not _is_none_color(fc) or style["hatch"] is not None):
        if needs_tf:
            patch_idx = _next_patch_idx(ax)
        bridge.add_polygon(
            np.asarray(pts, dtype=np.float64),
            facecolor=fc,
            edgecolor="none",
            edgewidth=0.0,
            alpha=alpha,
            hatch=style["hatch"],
            zorder=style["zorder"],
            exclude_from_bounds=needs_tf,
        )
    if not _is_none_color(ec) and ls != "none" and (lw is None or lw > 0.0):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        line_idx = bridge.add_line(
            xs,
            ys,
            label=None,
            color=ec if ec is not None else "#000000",
            linewidth=lw if lw is not None else 1.0,
            linestyle=ls,
            alpha=alpha,
            zorder=style["zorder"] if style["zorder"] is not None else 1,
            exclude_from_bounds=needs_tf,
        )
    if needs_tf and (patch_idx is not None or line_idx is not None):
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": raw_pts,
                "transform": style["transform"],
                "patch_idx": patch_idx,
                "line_idx": line_idx,
                "closed_line": False,
            },
        )


def _draw_regular_polygon(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    if isinstance(patch, RegularPolygon):
        raw_pts = patch.get_verts()
    else:
        xy = getattr(patch, "xy", (0.0, 0.0))
        n = max(3, int(getattr(patch, "numVertices", 5)))
        r = float(getattr(patch, "radius", 5.0))
        orient = float(getattr(patch, "orientation", 0.0))
        base = 0.5 * math.pi + orient
        step = 2.0 * math.pi / n
        raw_pts = [
            (
                float(xy[0]) + r * math.cos(base + k * step),
                float(xy[1]) + r * math.sin(base + k * step),
            )
            for k in range(n)
        ]
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_wedge(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = getattr(patch, "center", (0.0, 0.0))
    r = float(getattr(patch, "r", 1.0))
    theta1 = float(getattr(patch, "theta1", 0.0))
    theta2 = float(getattr(patch, "theta2", 360.0))
    width = getattr(patch, "width", None)
    raw_pts = _wedge_vertices(
        float(center[0]),
        float(center[1]),
        r,
        theta1,
        theta2,
        width=None if width is None else float(width),
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )


def _draw_arc(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    center = (
        patch.get_center()
        if callable(getattr(patch, "get_center", None))
        else getattr(patch, "center", (0.0, 0.0))
    )
    width = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "width", 1.0)
    )
    height = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "height", 1.0)
    )
    angle = float(
        patch.get_angle()
        if callable(getattr(patch, "get_angle", None))
        else getattr(patch, "angle", 0.0)
    )
    theta1 = float(getattr(patch, "theta1", 0.0))
    theta2 = float(getattr(patch, "theta2", 360.0))

    raw_pts = _ellipse_points(
        float(center[0]),
        float(center[1]),
        width,
        height,
        angle=angle,
        theta1=theta1,
        theta2=theta2,
        closed_full=False,
        polar_angles=True,
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    if len(pts) < 2:
        return

    ec = style["edgecolor"]
    if _is_none_color(ec):
        return
    ls = style["linestyle"]
    lw = style["linewidth"]
    if ls == "none" or (lw is not None and lw <= 0.0):
        return

    line_idx = axes_bridge(ax).add_line(
        [p[0] for p in pts],
        [p[1] for p in pts],
        label=None,
        color=ec if ec is not None else "#000000",
        linewidth=lw if lw is not None else 1.2,
        linestyle=ls,
        alpha=style["alpha"],
        zorder=style["zorder"],
        exclude_from_bounds=needs_tf,
    )
    if needs_tf and line_idx is not None:
        _register_transformed_patch_record(
            ax,
            {
                "owner_handle": getattr(ax, "_handle", None),
                "layout_key": None,
                "raw_pts": raw_pts,
                "transform": style["transform"],
                "patch_idx": None,
                "line_idx": line_idx,
                "closed_line": False,
            },
        )


def _draw_fancy_bbox(ax: Axes | _AxesMixinHost, patch: Any) -> None:
    style = _extract_patch_style(patch)
    x = float(
        patch.get_x()
        if callable(getattr(patch, "get_x", None))
        else getattr(patch, "_x0", 0.0)
    )
    y = float(
        patch.get_y()
        if callable(getattr(patch, "get_y", None))
        else getattr(patch, "_y0", 0.0)
    )
    w = float(
        patch.get_width()
        if callable(getattr(patch, "get_width", None))
        else getattr(patch, "_width", 1.0)
    )
    h = float(
        patch.get_height()
        if callable(getattr(patch, "get_height", None))
        else getattr(patch, "_height", 1.0)
    )
    boxstyle = (
        patch.get_boxstyle()
        if callable(getattr(patch, "get_boxstyle", None))
        else getattr(patch, "_boxstyle", "round,pad=0.04,rounding_size=0.08")
    )
    mscale = float(
        patch.get_mutation_scale()
        if callable(getattr(patch, "get_mutation_scale", None))
        else getattr(patch, "_mutation_scale", 1.0)
    )
    maspect = float(
        patch.get_mutation_aspect()
        if callable(getattr(patch, "get_mutation_aspect", None))
        else getattr(patch, "_mutation_aspect", 1.0)
    )
    raw_pts = _fancy_bbox_vertices(
        x,
        y,
        w,
        h,
        boxstyle,
        mutation_scale=mscale,
        mutation_aspect=maspect,
    )
    needs_tf = _needs_point_transform(ax, style["transform"])
    pts = _transform_points(ax, raw_pts, style["transform"])
    _emit_closed_polygon(
        ax,
        pts,
        style,
        raw_pts=raw_pts if needs_tf else None,
        exclude_from_bounds=needs_tf,
    )
