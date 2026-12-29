"""Path-only FancyArrowPatch sampling, display-space geometry, and drawing helpers."""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

import numpy as np

from ._bridge import axes_bridge
from ._patches_coerce import (
    _axes_limits,
    _is_axes_transform,
    _is_none_color,
    _needs_point_transform,
    _transform_points,
)
from ._patches_curves import _parse_arrowstyle
from ._patches_fancy import FancyArrowPatch
from ._patches_scale_bridge import (
    _data_to_display_pt,
    _display_to_data_pt,
    _extract_cartesian_transform_state,
    _register_fancy_arrow_record,
)
from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_and_host
from ._typing import TransformLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

_LOGGER = logging.getLogger("plotato")

_CODE_STOP = 0
_CODE_MOVETO = 1
_CODE_LINETO = 2
_CODE_CURVE3 = 3
_CODE_CURVE4 = 4
_CODE_CLOSEPOLY = 79


def _extract_path_vertices_codes(
    path_obj: object,
) -> tuple[list[tuple[float, float]], list[int] | None] | None:
    """Extract ``(vertices, codes)`` from a Matplotlib ``Path`` or duck-typed path object."""
    if path_obj is None:
        return None
    raw_verts = getattr(path_obj, "vertices", None)
    if raw_verts is None:
        return None
    verts_arr = np.asarray(raw_verts, dtype=np.float64)
    if verts_arr.ndim != 2 or verts_arr.shape[1] < 2 or verts_arr.shape[0] < 2:
        return None
    verts = [(float(row[0]), float(row[1])) for row in verts_arr]
    raw_codes = getattr(path_obj, "codes", None)
    codes: list[int] | None
    if raw_codes is None:
        codes = None
    else:
        codes_arr = np.asarray(raw_codes, dtype=np.int64).ravel()
        if codes_arr.size < len(verts):
            return None
        codes = [int(c) for c in codes_arr[: len(verts)]]
    return (verts, codes)


def _sample_path_subpaths(
    verts: Sequence[tuple[float, float]],
    codes: Sequence[int] | None,
    *,
    linear_subdiv: int = 2,
    quad_steps: int = 64,
    cubic_steps: int = 72,
) -> list[list[tuple[float, float]]]:
    """Sample a Matplotlib-style ``(vertices, codes)`` path into dense polylines per subpath."""
    n = len(verts)
    if n < 2:
        return []
    eff_codes = (
        [_CODE_MOVETO] + [_CODE_LINETO] * (n - 1) if codes is None else list(codes)
    )

    subpaths: list[list[tuple[float, float]]] = []
    cur_sub: list[tuple[float, float]] = []
    sub_start: tuple[float, float] | None = None
    cur_pt: tuple[float, float] | None = None

    def _push_pt(pt: tuple[float, float]) -> None:
        if not cur_sub:
            cur_sub.append(pt)
            return
        prev = cur_sub[-1]
        if math.hypot(pt[0] - prev[0], pt[1] - prev[1]) > 1e-15:
            cur_sub.append(pt)

    i = 0
    while i < n:
        code = eff_codes[i]
        if code == _CODE_STOP:
            break
        if code == _CODE_MOVETO:
            if len(cur_sub) >= 2:
                subpaths.append(cur_sub)
            pt = verts[i]
            cur_sub = [pt]
            sub_start = pt
            cur_pt = pt
            i += 1
            continue
        if code == _CODE_LINETO:
            p1 = verts[i]
            if cur_pt is None:
                cur_sub = [p1]
                sub_start = p1
            else:
                steps = max(1, int(linear_subdiv))
                p0 = cur_pt
                for k in range(1, steps + 1):
                    t = k / steps
                    _push_pt(
                        (
                            p0[0] + (p1[0] - p0[0]) * t,
                            p0[1] + (p1[1] - p0[1]) * t,
                        )
                    )
            cur_pt = p1
            i += 1
            continue
        if code == _CODE_CURVE3:
            if i + 1 >= n or cur_pt is None:
                break
            p0 = cur_pt
            p1 = verts[i]
            p2 = verts[i + 1]
            steps = max(4, int(quad_steps))
            for k in range(1, steps + 1):
                t = k / steps
                u = 1.0 - t
                _push_pt(
                    (
                        u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0],
                        u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1],
                    )
                )
            cur_pt = p2
            i += 2
            continue
        if code == _CODE_CURVE4:
            if i + 2 >= n or cur_pt is None:
                break
            p0 = cur_pt
            p1 = verts[i]
            p2 = verts[i + 1]
            p3 = verts[i + 2]
            steps = max(4, int(cubic_steps))
            for k in range(1, steps + 1):
                t = k / steps
                u = 1.0 - t
                u2 = u * u
                t2 = t * t
                _push_pt(
                    (
                        u2 * u * p0[0]
                        + 3.0 * u2 * t * p1[0]
                        + 3.0 * u * t2 * p2[0]
                        + t2 * t * p3[0],
                        u2 * u * p0[1]
                        + 3.0 * u2 * t * p1[1]
                        + 3.0 * u * t2 * p2[1]
                        + t2 * t * p3[1],
                    )
                )
            cur_pt = p3
            i += 3
            continue
        if code == _CODE_CLOSEPOLY:
            if cur_pt is not None and sub_start is not None:
                p0 = cur_pt
                p1 = sub_start
                if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 1e-12:
                    steps = max(1, int(linear_subdiv))
                    for k in range(1, steps + 1):
                        t = k / steps
                        _push_pt(
                            (
                                p0[0] + (p1[0] - p0[0]) * t,
                                p0[1] + (p1[1] - p0[1]) * t,
                            )
                        )
                cur_pt = sub_start
            i += 1
            continue
        i += 1

    if len(cur_sub) >= 2:
        subpaths.append(cur_sub)
    return subpaths


def _interp_polyline_pt(
    pts: Sequence[tuple[float, float]],
    cum: np.ndarray,
    s: float,
) -> tuple[float, float]:
    """Interpolate a point at arc length ``s`` along a display-space polyline."""
    total = float(cum[-1])
    if s <= 0.0 or total <= 1e-15:
        return pts[0]
    if s >= total:
        return pts[-1]
    idx = int(np.searchsorted(cum, s, side="right")) - 1
    idx = max(0, min(idx, len(pts) - 2))
    s0 = float(cum[idx])
    s1 = float(cum[idx + 1])
    frac = 0.0 if s1 - s0 <= 1e-15 else (s - s0) / (s1 - s0)
    p0 = pts[idx]
    p1 = pts[idx + 1]
    return (p0[0] + (p1[0] - p0[0]) * frac, p0[1] + (p1[1] - p0[1]) * frac)


def _slice_polyline(
    pts: Sequence[tuple[float, float]],
    cum: np.ndarray,
    s_start: float,
    s_end: float,
) -> list[tuple[float, float]]:
    """Slice a display-space polyline cleanly to arc-length interval ``[s_start, s_end]``."""
    total = float(cum[-1])
    a = max(0.0, min(total, float(s_start)))
    b = max(0.0, min(total, float(s_end)))
    if b <= a + 1e-9:
        return [_interp_polyline_pt(pts, cum, a), _interp_polyline_pt(pts, cum, b)]
    out: list[tuple[float, float]] = [_interp_polyline_pt(pts, cum, a)]
    for idx in range(len(pts)):
        si = float(cum[idx])
        if a + 1e-9 < si < b - 1e-9:
            out.append(pts[idx])
    out.append(_interp_polyline_pt(pts, cum, b))
    return out


def _compute_path_arrow_display_geometry(
    *,
    path_verts: Sequence[tuple[float, float]],
    path_codes: Sequence[int] | None,
    is_axes_transform: bool,
    head_a: bool,
    head_b: bool,
    filled: bool,
    hl_pt: float,
    hw_half_pt: float,
    shrink_a: float,
    shrink_b: float,
    state: dict[str, Any],
    transform: TransformLike | None = None,
    ax: Axes | _AxesMixinHost | None = None,
) -> dict[str, Any] | None:
    """Compute display-point shaft polyline, arc-length shrink, and tangent-aligned arrowheads."""
    nonlinear = state["xscale"] not in (None, "Linear") or state["yscale"] not in (
        None,
        "Linear",
    )
    raw_subpaths = _sample_path_subpaths(
        path_verts,
        path_codes,
        linear_subdiv=16 if nonlinear else 2,
    )
    if not raw_subpaths:
        return None

    disp_subpaths: list[tuple[list[tuple[float, float]], np.ndarray]] = []
    for sub in raw_subpaths:
        mapped: list[tuple[float, float]] = []
        for xv, yv in sub:
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            dp = _data_to_display_pt(
                xv,
                yv,
                state,
                is_axes_transform=is_axes_transform,
                transform=transform,
                ax=ax,
            )
            if math.isfinite(dp[0]) and math.isfinite(dp[1]):
                mapped.append(dp)
        if len(mapped) < 2:
            continue
        xs = np.asarray([p[0] for p in mapped], dtype=np.float64)
        ys = np.asarray([p[1] for p in mapped], dtype=np.float64)
        seg_lens = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
        if float(cum[-1]) <= 1e-9:
            continue
        disp_subpaths.append((mapped, cum))

    if not disp_subpaths:
        return None

    def _head_pts_data(
        tip_pt: tuple[float, float], tan_raw: tuple[float, float]
    ) -> list[tuple[float, float]] | None:
        mag = math.hypot(tan_raw[0], tan_raw[1])
        if mag <= 1e-12:
            return None
        ux = tan_raw[0] / mag
        uy = tan_raw[1] / mag
        px = -uy
        py = ux
        left_pt = (
            tip_pt[0] - ux * hl_pt + px * hw_half_pt,
            tip_pt[1] - uy * hl_pt + py * hw_half_pt,
        )
        right_pt = (
            tip_pt[0] - ux * hl_pt - px * hw_half_pt,
            tip_pt[1] - uy * hl_pt - py * hw_half_pt,
        )
        pts_pt = [tip_pt, left_pt, right_pt] if filled else [left_pt, tip_pt, right_pt]
        pts_d = [_display_to_data_pt(p[0], p[1], state) for p in pts_pt]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts_d):
            return None
        return pts_d

    def _tangent_at_start(
        pts: Sequence[tuple[float, float]], cum: np.ndarray, s_start: float
    ) -> tuple[float, float]:
        total = float(cum[-1])
        tip = _interp_polyline_pt(pts, cum, s_start)
        step = max(1e-3, min(0.5, 0.01 * total))
        nxt = _interp_polyline_pt(pts, cum, min(total, s_start + step))
        return (tip[0] - nxt[0], tip[1] - nxt[1])

    def _tangent_at_end(
        pts: Sequence[tuple[float, float]], cum: np.ndarray, s_end: float
    ) -> tuple[float, float]:
        total = float(cum[-1])
        tip = _interp_polyline_pt(pts, cum, s_end)
        step = max(1e-3, min(0.5, 0.01 * total))
        prv = _interp_polyline_pt(pts, cum, max(0.0, s_end - step))
        return (tip[0] - prv[0], tip[1] - prv[1])

    shaft_data: list[tuple[float, float]] = []
    head_a_data: list[tuple[float, float]] | None = None
    head_b_data: list[tuple[float, float]] | None = None
    n_subs = len(disp_subpaths)

    for sub_idx, (pts_pt, cum) in enumerate(disp_subpaths):
        total_len = float(cum[-1])
        is_first = sub_idx == 0
        is_last = sub_idx == n_subs - 1
        sa = max(0.0, shrink_a) if is_first else 0.0
        sb = max(0.0, shrink_b) if is_last else 0.0
        if sa + sb > 0.85 * total_len:
            sc = (0.85 * total_len) / (sa + sb)
            sa *= sc
            sb *= sc
        s_start = sa
        s_end = total_len - sb
        trimmed_len = max(0.0, s_end - s_start)

        if is_first and head_a:
            tip_a = _interp_polyline_pt(pts_pt, cum, s_start)
            tan_a = _tangent_at_start(pts_pt, cum, s_start)
            head_a_data = _head_pts_data(tip_a, tan_a)
        if is_last and head_b:
            tip_b = _interp_polyline_pt(pts_pt, cum, s_end)
            tan_b = _tangent_at_end(pts_pt, cum, s_end)
            head_b_data = _head_pts_data(tip_b, tan_b)

        s_shaft_start = s_start + (
            min(0.55 * hl_pt, 0.35 * trimmed_len)
            if (is_first and filled and head_a)
            else 0.0
        )
        s_shaft_end = s_end - (
            min(0.55 * hl_pt, 0.35 * trimmed_len)
            if (is_last and filled and head_b)
            else 0.0
        )
        sub_shaft_pt = _slice_polyline(pts_pt, cum, s_shaft_start, s_shaft_end)
        sub_shaft_d = [
            _display_to_data_pt(p[0], p[1], state)
            for p in sub_shaft_pt
            if math.isfinite(p[0]) and math.isfinite(p[1])
        ]
        sub_shaft_d = [
            (x, y) for x, y in sub_shaft_d if math.isfinite(x) and math.isfinite(y)
        ]
        if len(sub_shaft_d) >= 2:
            if shaft_data:
                shaft_data.append((math.nan, math.nan))
            shaft_data.extend(sub_shaft_d)

    if len(shaft_data) < 2:
        return None

    return {
        "shaft_data": shaft_data,
        "head_a_data": head_a_data,
        "head_b_data": head_b_data,
    }


def _fallback_path_cartesian_state(
    ax: Axes | _AxesMixinHost,
    p_min: tuple[float, float],
    p_max: tuple[float, float],
) -> dict[str, Any]:
    """Fallback linear transform state for non-Cartesian axes."""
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


def _draw_path_fancy_arrow(
    ax: Axes | _AxesMixinHost,
    patch: Any,
    style: dict[str, Any],
    path_verts: list[tuple[float, float]],
    path_codes: list[int] | None,
) -> None:
    """Render a path-only ``FancyArrowPatch(path=...)`` onto ``ax`` with live resync."""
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

    ec = style["edgecolor"]
    fc = style["facecolor"]
    if ec is not None and not _is_none_color(ec):
        col = ec
    elif fc is not None and not _is_none_color(fc):
        col = fc
    else:
        col = "#000000"

    has_explicit_fc = fc is not None and not _is_none_color(fc)
    if has_explicit_fc and not isinstance(patch, FancyArrowPatch):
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

    hl_pt = max(0.5, mscale * hl_scale)
    hw_half_pt = max(0.25, mscale * hw_scale)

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

    sampled_raw = _sample_path_subpaths(path_verts, path_codes, linear_subdiv=2)
    flat_raw = [
        p
        for sub in sampled_raw
        for p in sub
        if math.isfinite(p[0]) and math.isfinite(p[1])
    ]
    if len(flat_raw) < 2:
        return

    if state is None:
        xs_raw = [p[0] for p in flat_raw]
        ys_raw = [p[1] for p in flat_raw]
        state = _fallback_path_cartesian_state(
            ax, (min(xs_raw), min(ys_raw)), (max(xs_raw), max(ys_raw))
        )

    geom = _compute_path_arrow_display_geometry(
        path_verts=path_verts,
        path_codes=path_codes,
        is_axes_transform=is_axes_tf,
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
        fb_pts = _transform_points(ax, flat_raw, style["transform"])
        geom = {
            "shaft_data": fb_pts,
            "head_b_data": [fb_pts[-1], fb_pts[0], fb_pts[-1]] if head_b else None,
            "head_a_data": [fb_pts[0], fb_pts[-1], fb_pts[0]] if head_a else None,
        }

    shaft_bounds_override: tuple[list[float], list[float]] | None = None
    if not needs_tf:
        xs_raw = [p[0] for p in flat_raw]
        ys_raw = [p[1] for p in flat_raw]
        shaft_bounds_override = (
            [min(xs_raw), max(xs_raw)],
            [min(ys_raw), max(ys_raw)],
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
        exclude_from_bounds=needs_tf,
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
                "mode": "path_arrow",
                "owner_handle": bridge.current_handle(),
                "layout_key": None,
                "path_verts": path_verts,
                "path_codes": path_codes,
                "is_axes_transform": is_axes_tf,
                "transform": style["transform"]
                if needs_tf and not is_axes_tf
                else None,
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
