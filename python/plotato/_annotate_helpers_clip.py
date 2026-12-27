"""Arrow start clipping and custom arrow geometry computation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from ._annotate_helpers_coords import _BEZIER_SAMPLES
from ._annotate_helpers_style import (
    _bezier_tangent,
    _build_bar_polyline,
    _default_text_align,
    _estimate_rust_text_size_pt,
    _has_visual_bbox,
    _is_bold_font_weight,
    _make_arrowhead_triangle,
    _normalize_vec,
    _polyline_arclengths,
    _sample_quadratic_bezier,
    _trim_polyline,
)


def _clip_polyline_start_to_text_bbox(
    pts_pt: np.ndarray,
    text_str: str,
    *,
    fs_pt: float,
    ha: str,
    va: str,
    sy_sign: float,
    sx_sign: float = 1.0,
    bold: bool = False,
    italic: bool = False,
    rotation_deg: float = 0.0,
    linespacing: float | None = None,
    pad_pt: float = 2.5,
    font_family: str = "",
    text_mode: str = "mathtext",
) -> float:
    """Return arc-length to trim from the start of `pts_pt` so the shaft starts outside the text box."""
    if pts_pt.shape[0] < 2:
        return 0.0
    text_w, text_h = _estimate_rust_text_size_pt(
        text_str,
        fs_pt,
        bold=bold,
        italic=italic,
        linespacing=linespacing,
        font_family=font_family,
        text_mode=text_mode,
    )
    if text_w <= 0.0:
        return 0.0

    p0 = pts_pt[0]
    ha_k = ha.strip().lower()
    if ha_k in ("center", "c"):
        min_x = -0.5 * text_w - pad_pt
        max_x = 0.5 * text_w + pad_pt
    elif ha_k in ("right", "r"):
        min_x = -text_w - pad_pt
        max_x = pad_pt
    else:  # left
        min_x = -pad_pt
        max_x = text_w + pad_pt

    # Match Rust `valign_center_y_with_linespacing(0.0, va, fs_pt, n_lines, ls)` in screen Y-down
    n_lines = max(1, len(text_str.split("\n")))
    ls = (
        float(linespacing)
        if (linespacing is not None and float(linespacing) > 0.0)
        else 1.22
    )
    line_height = float(fs_pt) * ls
    total_h = float(n_lines) * line_height
    va_k = va.strip().lower()
    if va_k in ("center", "c", "center_baseline"):
        cy_off = 0.0
    elif va_k in ("top", "t"):
        cy_off = 0.5 * total_h
    elif va_k == "baseline":
        cy_off = -0.34 * float(fs_pt) - 0.5 * float(max(0, n_lines - 1)) * line_height
    else:  # bottom
        cy_off = -0.5 * total_h
    min_y = cy_off - 0.5 * text_h - pad_pt
    max_y = cy_off + 0.5 * text_h + pad_pt

    x_dir = 1.0 if sx_sign >= 0.0 else -1.0
    y_down_dir = -1.0 if sy_sign >= 0.0 else 1.0
    rot = float(rotation_deg) if math.isfinite(float(rotation_deg)) else 0.0
    use_rot = abs(rot) > 1e-6
    if use_rot:
        rad_r = math.radians(rot)
        sin_r = math.sin(rad_r)
        cos_r = math.cos(rad_r)
    else:
        sin_r = 0.0
        cos_r = 1.0

    def _inside(pt: np.ndarray) -> bool:
        dx_scr = (float(pt[0]) - float(p0[0])) * x_dir
        dy_scr = (float(pt[1]) - float(p0[1])) * y_down_dir
        if use_rot:
            lx = dx_scr * cos_r + dy_scr * sin_r
            ly = -dx_scr * sin_r + dy_scr * cos_r
        else:
            lx = dx_scr
            ly = dy_scr
        return min_x <= lx <= max_x and min_y <= ly <= max_y

    if not _inside(pts_pt[0]):
        return 0.0

    cum = _polyline_arclengths(pts_pt)
    total = float(cum[-1])
    if total <= 1e-9:
        return 0.0

    for i in range(pts_pt.shape[0] - 1):
        a = pts_pt[i]
        b = pts_pt[i + 1]
        if not _inside(b):
            # Binary search exact exit parameter along segment [a, b]
            lo_t = 0.0
            hi_t = 1.0
            for _ in range(18):
                mid_t = 0.5 * (lo_t + hi_t)
                probe = a + mid_t * (b - a)
                if _inside(probe):
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            seg_len = float(cum[i + 1] - cum[i])
            return min(total * 0.85, float(cum[i]) + hi_t * seg_len)

    return total * 0.85


def _compute_custom_arrow_geometry(
    *,
    tx_start: float,
    ty_start: float,
    tx_end: float,
    ty_end: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    width_pt: float,
    height_pt: float,
    conn_name: str,
    conn_params: Mapping[str, float],
    rad: float,
    head_at_start: bool,
    head_at_end: bool,
    hl: float,
    hw: float,
    shrink_a: float,
    shrink_b: float,
    shrink_frac: float,
    text_str: str | None,
    eff_fs: float | None,
    ha: str | None,
    va: str | None,
    font_weight: str | None,
    linespacing: float | None,
    norm_bbox: Mapping[str, Any],
    font_family: str = "",
    text_mode: str = "mathtext",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str, str]:
    """Compute custom styled-arrow shaft and arrowhead coordinates in data space for a live layout."""
    sx = width_pt / (x1 - x0)
    sy = height_pt / (y1 - y0)

    def _to_pt(xd: float, yd: float) -> np.ndarray:
        return np.array([(xd - x0) * sx, (yd - y0) * sy], dtype=np.float64)

    def _to_data_pts(pts_pt: np.ndarray) -> np.ndarray:
        return np.column_stack((x0 + pts_pt[:, 0] / sx, y0 + pts_pt[:, 1] / sy))

    p_start = _to_pt(tx_start, ty_start)
    p_end = _to_pt(tx_end, ty_end)
    dx_pt = float(p_end[0] - p_start[0])
    dy_pt = float(p_end[1] - p_start[1])
    chord = math.hypot(dx_pt, dy_pt)

    eff_custom_align = ha if ha is not None else _default_text_align(dx_pt)
    eff_custom_va = va if va is not None else "bottom"
    eff_custom_fs = eff_fs if eff_fs is not None else 9.0
    eff_custom_bold = _is_bold_font_weight(font_weight)
    eff_custom_italic = bool(norm_bbox.get("italic", False))
    eff_custom_rot_deg = float(norm_bbox.get("rotation_deg", 0.0) or 0.0)
    if _has_visual_bbox(norm_bbox):
        bbox_lw = float(norm_bbox.get("bbox_linewidth") or 0.0)
        eff_custom_pad = float(norm_bbox.get("bbox_pad", 3.0)) + max(
            1.5, 0.5 * bbox_lw + 1.0
        )
    else:
        eff_custom_pad = 2.5

    shaft_data: np.ndarray | None = None
    end_head_data: np.ndarray | None = None
    start_head_data: np.ndarray | None = None

    if chord > 1e-6:
        if conn_name == "bar":
            raw_poly = _build_bar_polyline(p_start, p_end, conn_params)
            total_len = float(_polyline_arclengths(raw_poly)[-1])
            text_clip_a = (
                _clip_polyline_start_to_text_bbox(
                    raw_poly,
                    text_str,
                    fs_pt=eff_custom_fs,
                    ha=eff_custom_align,
                    va=eff_custom_va,
                    sy_sign=sy,
                    sx_sign=sx,
                    bold=eff_custom_bold,
                    italic=eff_custom_italic,
                    rotation_deg=eff_custom_rot_deg,
                    linespacing=linespacing,
                    pad_pt=eff_custom_pad,
                    font_family=font_family,
                    text_mode=text_mode,
                )
                if text_str is not None
                else 0.0
            )
            s_a = max(shrink_a + shrink_frac * total_len, text_clip_a)
            s_b = shrink_b + shrink_frac * total_len
            trimmed = _trim_polyline(raw_poly, s_a, s_b)
            trimmed_len = float(_polyline_arclengths(trimmed)[-1])

            max_hl = trimmed_len * (0.45 if (head_at_start and head_at_end) else 0.7)
            eff_hl = (
                max(2.0, min(hl, max_hl)) if trimmed_len > 2.0 else trimmed_len * 0.5
            )
            eff_hw = max(1.5, hw)

            tip_end = trimmed[-1]
            tip_start = trimmed[0]
            dir_end = _normalize_vec(trimmed[-1] - trimmed[-2])
            dir_start = _normalize_vec(trimmed[0] - trimmed[1])

            shaft_trim_a = eff_hl * 0.85 if head_at_start else 0.0
            shaft_trim_b = eff_hl * 0.85 if head_at_end else 0.0
            shaft_pt = _trim_polyline(trimmed, shaft_trim_a, shaft_trim_b)
        else:
            # Quadratic Bezier ("arc3", straight or curved)
            mid = 0.5 * (p_start + p_end)
            ctrl = np.array(
                [mid[0] + rad * dy_pt, mid[1] - rad * dx_pt], dtype=np.float64
            )
            t_dense = np.linspace(0.0, 1.0, 129)
            dense_pts = _sample_quadratic_bezier(p_start, ctrl, p_end, t_dense)
            cum = _polyline_arclengths(dense_pts)
            total_len = float(cum[-1])

            text_clip_a = (
                _clip_polyline_start_to_text_bbox(
                    dense_pts,
                    text_str,
                    fs_pt=eff_custom_fs,
                    ha=eff_custom_align,
                    va=eff_custom_va,
                    sy_sign=sy,
                    sx_sign=sx,
                    bold=eff_custom_bold,
                    italic=eff_custom_italic,
                    rotation_deg=eff_custom_rot_deg,
                    linespacing=linespacing,
                    pad_pt=eff_custom_pad,
                    font_family=font_family,
                    text_mode=text_mode,
                )
                if text_str is not None
                else 0.0
            )
            s_a = min(
                max(shrink_a + shrink_frac * total_len, text_clip_a),
                total_len * 0.85,
            )
            s_b = min(shrink_b + shrink_frac * total_len, total_len * 0.45)
            s_start = max(0.0, s_a)
            s_end = max(s_start, total_len - s_b)
            trimmed_len = s_end - s_start

            t_start = float(np.interp(s_start, cum, t_dense))
            t_end = float(np.interp(s_end, cum, t_dense))

            max_hl = trimmed_len * (0.45 if (head_at_start and head_at_end) else 0.7)
            eff_hl = (
                max(2.0, min(hl, max_hl)) if trimmed_len > 2.0 else trimmed_len * 0.5
            )
            eff_hw = max(1.5, hw)

            tip_start = _sample_quadratic_bezier(
                p_start, ctrl, p_end, np.array([t_start])
            )[0]
            tip_end = _sample_quadratic_bezier(p_start, ctrl, p_end, np.array([t_end]))[
                0
            ]
            dir_end = _normalize_vec(_bezier_tangent(p_start, ctrl, p_end, t_end))
            dir_start = _normalize_vec(-_bezier_tangent(p_start, ctrl, p_end, t_start))

            s_shaft_start = s_start + (eff_hl * 0.85 if head_at_start else 0.0)
            s_shaft_end = s_end - (eff_hl * 0.85 if head_at_end else 0.0)
            if s_shaft_end > s_shaft_start + 1e-6:
                ts0 = float(np.interp(s_shaft_start, cum, t_dense))
                ts1 = float(np.interp(s_shaft_end, cum, t_dense))
                t_samples = np.linspace(ts0, ts1, _BEZIER_SAMPLES)
                shaft_pt = _sample_quadratic_bezier(p_start, ctrl, p_end, t_samples)
            else:
                shaft_pt = np.empty((0, 2), dtype=np.float64)

        if shaft_pt.shape[0] >= 2:
            shaft_data = _to_data_pts(shaft_pt)
        if head_at_end and dir_end is not None and eff_hl > 1e-6:
            tri_pt = _make_arrowhead_triangle(tip_end, dir_end, eff_hl, eff_hw)
            end_head_data = _to_data_pts(tri_pt)
        if head_at_start and dir_start is not None and eff_hl > 1e-6:
            tri_pt = _make_arrowhead_triangle(tip_start, dir_start, eff_hl, eff_hw)
            start_head_data = _to_data_pts(tri_pt)

    return (shaft_data, end_head_data, start_head_data, eff_custom_align, eff_custom_va)
