"""Path sampling and display-space geometry helpers for path-only FancyArrowPatch and LineCollection."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING

import numpy as np

from ._patches_scale_bridge import _data_to_display_pt, _display_to_data_pt
from ._typing import TransformLike

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

_CODE_STOP = 0
_CODE_MOVETO = 1
_CODE_LINETO = 2
_CODE_CURVE3 = 3
_CODE_CURVE4 = 4
_CODE_CLOSEPOLY = 79


def _is_finite_pt(pt: tuple[float, float]) -> bool:
    return math.isfinite(pt[0]) and math.isfinite(pt[1])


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


def _sample_path_subpaths_with_closed(
    verts: Sequence[tuple[float, float]],
    codes: Sequence[int] | None,
    *,
    linear_subdiv: int = 2,
    quad_steps: int = 64,
    cubic_steps: int = 72,
) -> list[tuple[list[tuple[float, float]], bool]]:
    """Sample a ``(vertices, codes)`` path into ``(polyline, is_closed)`` subpaths."""
    n = len(verts)
    if n < 2:
        return []
    eff_codes = (
        [_CODE_MOVETO] + [_CODE_LINETO] * (n - 1) if codes is None else list(codes)
    )

    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    cur_sub: list[tuple[float, float]] = []
    sub_start: tuple[float, float] | None = None
    cur_pt: tuple[float, float] | None = None
    cur_closed = False

    def _flush_sub() -> None:
        nonlocal cur_sub, sub_start, cur_pt, cur_closed
        if len(cur_sub) >= 2:
            subpaths.append((cur_sub, cur_closed))
        cur_sub = []
        sub_start = None
        cur_pt = None
        cur_closed = False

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
            _flush_sub()
            pt = verts[i]
            if _is_finite_pt(pt):
                cur_sub = [pt]
                sub_start = pt
                cur_pt = pt
            i += 1
            continue
        if code == _CODE_LINETO:
            p1 = verts[i]
            if not _is_finite_pt(p1):
                _flush_sub()
            elif cur_pt is None:
                cur_sub = [p1]
                sub_start = p1
                cur_pt = p1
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
            if i + 1 >= n:
                break
            p1 = verts[i]
            p2 = verts[i + 1]
            if cur_pt is None or not (_is_finite_pt(p1) and _is_finite_pt(p2)):
                _flush_sub()
                i += 2
                continue
            p0 = cur_pt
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
            if i + 2 >= n:
                break
            p1 = verts[i]
            p2 = verts[i + 1]
            p3 = verts[i + 2]
            if cur_pt is None or not (
                _is_finite_pt(p1) and _is_finite_pt(p2) and _is_finite_pt(p3)
            ):
                _flush_sub()
                i += 3
                continue
            p0 = cur_pt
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
            cur_closed = True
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

    _flush_sub()
    return subpaths


def _sample_path_subpaths(
    verts: Sequence[tuple[float, float]],
    codes: Sequence[int] | None,
    *,
    linear_subdiv: int = 2,
    quad_steps: int = 64,
    cubic_steps: int = 72,
) -> list[list[tuple[float, float]]]:
    """Sample a ``(vertices, codes)`` path into finite polylines, splitting on MOVETO and NaN gaps."""
    return [
        pts
        for pts, _ in _sample_path_subpaths_with_closed(
            verts,
            codes,
            linear_subdiv=linear_subdiv,
            quad_steps=quad_steps,
            cubic_steps=cubic_steps,
        )
    ]


def _interp_polyline_pt(
    pts: Sequence[tuple[float, float]],
    cum: np.ndarray,
    s: float,
) -> tuple[float, float]:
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


def _append_disp_run(
    disp_subpaths: list[tuple[list[tuple[float, float]], np.ndarray]],
    run: list[tuple[float, float]],
) -> None:
    if len(run) < 2:
        return
    xs = np.asarray([p[0] for p in run], dtype=np.float64)
    ys = np.asarray([p[1] for p in run], dtype=np.float64)
    cum = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))))
    if float(cum[-1]) > 1e-9:
        disp_subpaths.append((run, cum))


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
    shaft_pullback_factor: float = 0.55,
) -> dict[str, Any] | None:
    """Compute display-point shaft polyline, arc-length shrink, and tangent-aligned arrowheads.

    Plotato honors explicit ``shrinkA``/``shrinkB`` point trimming on path-only arrows
    (capped at 85% of subpath arc length so heads never invert).
    """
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
        cur_mapped: list[tuple[float, float]] = []
        for xv, yv in sub:
            if not (math.isfinite(xv) and math.isfinite(yv)):
                _append_disp_run(disp_subpaths, cur_mapped)
                cur_mapped = []
                continue
            dp = _data_to_display_pt(
                xv,
                yv,
                state,
                is_axes_transform=is_axes_transform,
                transform=transform,
                ax=ax,
            )
            if _is_finite_pt(dp):
                cur_mapped.append(dp)
            else:
                _append_disp_run(disp_subpaths, cur_mapped)
                cur_mapped = []
        _append_disp_run(disp_subpaths, cur_mapped)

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
        if not all(_is_finite_pt(p) for p in pts_d):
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
    pull_cap = 0.48 if shaft_pullback_factor > 0.7 else 0.35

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
            min(shaft_pullback_factor * hl_pt, pull_cap * trimmed_len)
            if (is_first and filled and head_a)
            else 0.0
        )
        s_shaft_end = s_end - (
            min(shaft_pullback_factor * hl_pt, pull_cap * trimmed_len)
            if (is_last and filled and head_b)
            else 0.0
        )
        sub_shaft_pt = _slice_polyline(pts_pt, cum, s_shaft_start, s_shaft_end)
        sub_shaft_d = [
            _display_to_data_pt(p[0], p[1], state)
            for p in sub_shaft_pt
            if _is_finite_pt(p)
        ]
        sub_shaft_d = [p for p in sub_shaft_d if _is_finite_pt(p)]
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
