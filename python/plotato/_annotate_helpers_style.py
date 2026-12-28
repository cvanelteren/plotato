"""Text style, bbox normalization, and polyline geometry helpers for annotations."""

from __future__ import annotations

import contextlib
import logging
import math
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes

import numpy as np

from ._annotate_helpers_coords import _NAMED_FONTSIZES_PT
from ._bridge import axes_bridge
from .colors import parse_color_rgba, rgba_to_hex

_LOGGER = logging.getLogger("plotato")


def _coerce_color_str(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        s = value.strip()
        return s if s else None
    if isinstance(value, Sequence) and len(value) in (3, 4):
        with contextlib.suppress(TypeError, ValueError):
            rgba = (
                float(value[0]),
                float(value[1]),
                float(value[2]),
                float(value[3]) if len(value) == 4 else 1.0,
            )
            return rgba_to_hex(rgba, include_alpha=len(value) == 4)
    return str(value)


def _coerce_fontsize_pt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        tok = value.strip().lower()
        if tok in _NAMED_FONTSIZES_PT:
            return _NAMED_FONTSIZES_PT[tok]
        if tok.endswith("pt"):
            return float(tok[:-2].strip())
    return float(value)


def _parse_style_spec(spec: object, default_name: str) -> tuple[str, dict[str, float]]:
    """Parse Matplotlib style strings like ``'arc3,rad=0.25'`` or ``'->,head_length=8'``."""
    if spec is None:
        return default_name, {}
    raw = str(spec).strip()
    if not raw:
        return default_name, {}
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        return default_name, {}
    name = parts[0].strip().lower()
    params: dict[str, float] = {}
    for item in parts[1:]:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        k_norm = k.strip().lower()
        try:
            params[k_norm] = float(v.strip())
        except ValueError as _exc:
            _LOGGER.debug(
                "_annotate_helpers_style._parse_style_spec: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
            continue
    return name, params


_BBOX_VISUAL_KEYS = (
    "bbox_facecolor",
    "bbox_edgecolor",
    "bbox_pad",
    "bbox_radius_pt",
    "bbox_linewidth",
)


def _has_visual_bbox(norm_bbox: Mapping[str, object]) -> bool:
    return any(norm_bbox.get(k) is not None for k in _BBOX_VISUAL_KEYS)


def _normalize_bbox_kw(
    bbox_kw: Mapping[str, Any] | None, *, fontsize: float | None = None
) -> dict[str, Any]:
    """Normalize either Plotato ``add_annotation`` style kwargs or Matplotlib ``bbox`` dicts."""
    if not bbox_kw:
        return {}
    out = {}

    for direct_key in (
        "rotation_deg",
        "italic",
        "border_color",
        "border_width",
        "bbox_facecolor",
        "bbox_edgecolor",
        "bbox_pad",
        "bbox_radius_pt",
        "bbox_linewidth",
    ):
        if direct_key in bbox_kw and bbox_kw[direct_key] is not None:
            val = bbox_kw[direct_key]
            if direct_key == "italic":
                if bool(val):
                    out[direct_key] = True
            elif direct_key in (
                "rotation_deg",
                "border_width",
                "bbox_pad",
                "bbox_radius_pt",
                "bbox_linewidth",
            ):
                out[direct_key] = float(val)
            else:
                out[direct_key] = _coerce_color_str(val)

    if "bbox_facecolor" not in out:
        fc = bbox_kw.get("facecolor", bbox_kw.get("fc"))
        if fc is not None:
            out["bbox_facecolor"] = _coerce_color_str(fc)
    if "bbox_edgecolor" not in out:
        ec = bbox_kw.get("edgecolor", bbox_kw.get("ec"))
        if ec is not None:
            out["bbox_edgecolor"] = _coerce_color_str(ec)

    bs_name: str | None = None
    bs_params: dict[str, float] = {}
    if bbox_kw.get("boxstyle") is not None:
        bs_name, bs_params = _parse_style_spec(bbox_kw.get("boxstyle"), "square")

    eff_fs = (
        float(fontsize) if (fontsize is not None and float(fontsize) > 0.0) else 9.0
    )
    if "bbox_pad" not in out:
        if bbox_kw.get("pad") is not None:
            out["bbox_pad"] = float(bbox_kw["pad"])
        elif "pad" in bs_params:
            out["bbox_pad"] = max(0.0, float(bs_params["pad"]) * eff_fs)

    if "bbox_radius_pt" not in out:
        if bbox_kw.get("radius") is not None:
            out["bbox_radius_pt"] = max(0.0, float(bbox_kw["radius"]))
        elif bs_name is not None:
            if bs_name in ("square", "sawtooth", "none", ""):
                out["bbox_radius_pt"] = 0.0
            elif bs_name in ("round", "round4", "roundtooth", "circle"):
                if "rounding_size" in bs_params:
                    out["bbox_radius_pt"] = max(
                        0.0, float(bs_params["rounding_size"]) * eff_fs
                    )
                else:
                    out["bbox_radius_pt"] = 0.25 * eff_fs

    if "bbox_linewidth" not in out:
        raw_lw = bbox_kw.get("linewidth", bbox_kw.get("lw"))
        if raw_lw is not None:
            out["bbox_linewidth"] = float(raw_lw)

    alpha = bbox_kw.get("alpha")
    if alpha is not None and out.get("bbox_facecolor") is not None:
        with contextlib.suppress(TypeError, ValueError):
            r, g, b, _ = parse_color_rgba(out["bbox_facecolor"])
            out["bbox_facecolor"] = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, float(alpha)))), include_alpha=True
            )

    return out


def _polyline_arclengths(pts: np.ndarray) -> np.ndarray:
    if pts.shape[0] <= 1:
        return np.zeros(pts.shape[0], dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate(([0.0], np.cumsum(seg)))


def _trim_polyline(pts: np.ndarray, trim_start: float, trim_end: float) -> np.ndarray:
    """Trim ``trim_start`` from the start and ``trim_end`` from the end by arc length."""
    if pts.shape[0] < 2:
        return pts.copy()
    cum = _polyline_arclengths(pts)
    total = float(cum[-1])
    if total <= 1e-9:
        return pts.copy()

    s0 = max(0.0, min(trim_start, total))
    s1 = max(s0, min(total, total - max(0.0, trim_end)))
    if s1 - s0 <= 1e-9:
        mid = 0.5 * (s0 + s1)
        mx = float(np.interp(mid, cum, pts[:, 0]))
        my = float(np.interp(mid, cum, pts[:, 1]))
        return np.array([[mx, my], [mx, my]], dtype=np.float64)

    p_start = np.array(
        [float(np.interp(s0, cum, pts[:, 0])), float(np.interp(s0, cum, pts[:, 1]))],
        dtype=np.float64,
    )
    p_end = np.array(
        [float(np.interp(s1, cum, pts[:, 0])), float(np.interp(s1, cum, pts[:, 1]))],
        dtype=np.float64,
    )
    interior_mask = (cum > s0 + 1e-9) & (cum < s1 - 1e-9)
    if np.any(interior_mask):
        return np.vstack([p_start, pts[interior_mask], p_end])
    return np.vstack([p_start, p_end])


def _sample_quadratic_bezier(
    p0: np.ndarray, ctrl: np.ndarray, p2: np.ndarray, t: np.ndarray
) -> np.ndarray:
    omt = 1.0 - t
    x = (omt**2) * p0[0] + 2.0 * omt * t * ctrl[0] + (t**2) * p2[0]
    y = (omt**2) * p0[1] + 2.0 * omt * t * ctrl[1] + (t**2) * p2[1]
    return np.column_stack((x, y))


def _bezier_tangent(
    p0: np.ndarray, ctrl: np.ndarray, p2: np.ndarray, t: float
) -> np.ndarray:
    return 2.0 * (1.0 - t) * (ctrl - p0) + 2.0 * t * (p2 - ctrl)


def _normalize_vec(vec: np.ndarray) -> np.ndarray | None:
    norm = float(math.hypot(float(vec[0]), float(vec[1])))
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    return np.array([float(vec[0]) / norm, float(vec[1]) / norm], dtype=np.float64)


def _build_bar_polyline(
    p0: np.ndarray, p1: np.ndarray, params: Mapping[str, float]
) -> np.ndarray:
    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    dist = math.hypot(dx, dy)
    if dist <= 1e-9:
        return np.vstack([p0, p1])

    fraction = float(params.get("fraction", 0.3))
    arm_a = params.get("arma")
    arm_b = params.get("armb")
    angle = params.get("angle")

    if angle is not None:
        theta = math.radians(float(angle))
        perp = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
        len_a = float(arm_a) if arm_a is not None else fraction * dist
        len_b = float(arm_b) if arm_b is not None else len_a
        c1 = p0 + perp * len_a
        c2 = p1 + perp * len_b
        return np.vstack([p0, c1, c2, p1])

    ux, uy = -dy / dist, dx / dist
    len_a = float(arm_a) if arm_a is not None else fraction * dist
    len_b = float(arm_b) if arm_b is not None else len_a
    c1 = np.array([p0[0] + ux * len_a, p0[1] + uy * len_a], dtype=np.float64)
    c2 = np.array([p1[0] + ux * len_b, p1[1] + uy * len_b], dtype=np.float64)
    return np.vstack([p0, c1, c2, p1])


def _make_arrowhead_triangle(
    tip: np.ndarray, unit_dir: np.ndarray, head_length: float, head_width: float
) -> np.ndarray:
    perp = np.array([-unit_dir[1], unit_dir[0]], dtype=np.float64)
    base = tip - unit_dir * head_length
    half_w = 0.5 * head_width
    left = base + perp * half_w
    right = base - perp * half_w
    return np.vstack([tip, left, right])


def _default_text_align(dx_pt: float) -> str:
    if dx_pt > 2.0:
        return "right"
    if dx_pt < -2.0:
        return "left"
    return "center"


def _is_bold_font_weight(weight: object) -> bool:
    if weight is None:
        return False
    s = str(weight).strip().lower()
    if s in ("bold", "semibold", "demibold", "heavy", "black", "ultrabold"):
        return True
    try:
        return float(s) >= 600.0
    except ValueError:
        return False


def _estimate_rust_text_size_pt(
    text_str: str,
    fs_pt: float,
    *,
    bold: bool = False,
    italic: bool = False,
    linespacing: float | None = None,
    font_family: str = "",
    text_mode: str = "mathtext",
) -> tuple[float, float]:
    """Match `crates/plotato-style/src/lib.rs` `measure_text_size_for_mode_styled`."""
    try:
        from ._plotato import measure_text_size_pt

        ls_arg = (
            float(linespacing)
            if (linespacing is not None and float(linespacing) > 0.0)
            else None
        )
        w, h = measure_text_size_pt(
            text_str,
            float(fs_pt),
            bool(bold),
            ls_arg,
            str(font_family),
            bool(italic),
            str(text_mode or "mathtext"),
        )
        return (float(w), float(h))
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug(
            "Native text measurement unavailable; using heuristic fallback: %s", exc
        )
    lines = text_str.splitlines()
    if not lines:
        return (0.0, fs_pt)
    bold_factor = 1.06 if bold else 1.0
    ls = (
        float(linespacing)
        if (linespacing is not None and float(linespacing) > 0.0)
        else 1.22
    )
    narrow = frozenset("ilI!|.,:;' ")
    med_narrow = frozenset("fjrt()[]-")
    wide = frozenset("mwMW")
    max_line_w = 0.0
    for line in lines:
        w = 0.0
        for ch in line:
            if unicodedata.combining(ch) != 0:
                continue
            if ch in narrow:
                adv = 0.28
            elif ch in med_narrow:
                adv = 0.36
            elif ch in wide:
                adv = 0.84
            elif "A" <= ch <= "Z":
                adv = 0.68
            elif "0" <= ch <= "9":
                adv = 0.56
            elif ch in "°¹²³":
                adv = 0.38
            else:
                adv = 0.55
            w += adv * fs_pt * bold_factor
        if w > max_line_w:
            max_line_w = w
    height = max(1, len(lines)) * fs_pt * ls
    return (max_line_w, height)


def _active_font_family_for_axes(
    ax: Axes | _AxesMixinHost, spec_doc: Mapping[str, object] | None = None
) -> str:
    """Resolve the active font family stack for `ax` (`theme_override.font_family` -> rc -> base theme)."""
    doc = spec_doc
    if doc is None:
        try:
            doc = axes_bridge(ax).spec_meta()
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read axes spec_meta for font family: %s", exc)
    if isinstance(doc, Mapping):
        t_ov = doc.get("theme_override")
        if isinstance(t_ov, Mapping):
            ff = t_ov.get("font_family")
            if isinstance(ff, str) and ff.strip():
                return ff.strip()
    with contextlib.suppress(
        ImportError, AttributeError, KeyError, TypeError, ValueError
    ):
        from .rc import rc

        ov = rc.to_theme_override()
        ff = ov.get("font_family")
        if isinstance(ff, str) and ff.strip():
            return ff.strip()
    if isinstance(doc, Mapping):
        theme = doc.get("theme")
        if isinstance(theme, Mapping):
            fams = theme.get("font_families")
            if isinstance(fams, list) and fams:
                parts = [str(f).strip() for f in fams if str(f).strip()]
                if parts:
                    return ", ".join(parts)
    return ""


def _active_text_mode_for_axes(
    ax: Axes | _AxesMixinHost, spec_doc: Mapping[str, object] | None = None
) -> str:
    """Resolve the active `text_mode` (`"mathtext"`, `"typst"`, or `"plain"`) for `ax`."""
    if isinstance(spec_doc, Mapping):
        tm = spec_doc.get("text_mode")
        if isinstance(tm, str) and tm.strip():
            return tm.strip().lower()
    try:
        tm = axes_bridge(ax).get_text_mode()
        if isinstance(tm, str) and tm.strip():
            return tm.strip().lower()
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to read axes text mode; defaulting to mathtext: %s", exc)
    return "mathtext"
