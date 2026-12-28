"""AST validation and layout/text geometry measurement helpers for inspection."""

from __future__ import annotations

import ast
import logging
import math
from typing import Any

from ._typing import ArrayLike

from plotato._codemode_worker import BLOCKED_SUBMODULES, SAFE_IMPORT_ROOTS

from ._codemode_catalog import _BANNED_AST_ATTRS, _BANNED_AST_NAMES

_LOGGER = logging.getLogger("plotato")


def _validate_code_ast(code: str) -> None:
    """Static AST pre-check for restricted codemode (``allow_unsafe=False``)."""
    try:
        tree = ast.parse(code, filename="<plotato_codemode>", mode="exec")
    except SyntaxError as exc:
        raise SyntaxError(f"Syntax error in codemode snippet: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                root = mod.split(".", 1)[0]
                if root not in SAFE_IMPORT_ROOTS or any(
                    mod == b or mod.startswith(b + ".") for b in BLOCKED_SUBMODULES
                ):
                    raise PermissionError(
                        f"Import of {mod!r} is blocked in restricted codemode."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise PermissionError(
                    "Relative imports are blocked in restricted codemode."
                )
            mod = node.module
            root = mod.split(".", 1)[0]
            if root not in SAFE_IMPORT_ROOTS or any(
                mod == b or mod.startswith(b + ".") for b in BLOCKED_SUBMODULES
            ):
                raise PermissionError(
                    f"Import from {mod!r} is blocked in restricted codemode."
                )
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    raise PermissionError(
                        f"Importing {alias.name!r} from {mod!r} is blocked in restricted codemode."
                    )
                full = f"{mod}.{alias.name}"
                if any(
                    full == b or full.startswith(b + ".") for b in BLOCKED_SUBMODULES
                ):
                    raise PermissionError(
                        f"Import of {full!r} is blocked in restricted codemode."
                    )
        elif isinstance(node, ast.Name) and node.id in _BANNED_AST_NAMES:
            raise PermissionError(
                f"Reference to {node.id!r} is blocked in restricted codemode."
            )
        elif isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in _BANNED_AST_ATTRS
        ):
            raise PermissionError(
                f"Attribute access {node.attr!r} is blocked in restricted codemode."
            )


def _rect_intersection_area(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax0 = float(a.get("x", 0.0))
    ay0 = float(a.get("y", 0.0))
    ax1 = ax0 + max(0.0, float(a.get("width", 0.0)))
    ay1 = ay0 + max(0.0, float(a.get("height", 0.0)))
    bx0 = float(b.get("x", 0.0))
    by0 = float(b.get("y", 0.0))
    bx1 = bx0 + max(0.0, float(b.get("width", 0.0)))
    by1 = by0 + max(0.0, float(b.get("height", 0.0)))
    ix = min(ax1, bx1) - max(ax0, bx0)
    iy = min(ay1, by1) - max(ay0, by0)
    if ix <= 0.0 or iy <= 0.0:
        return 0.0
    return ix * iy


def _check_rect_in_canvas(
    rect: dict[str, Any],
    fig_w: float,
    fig_h: float,
    *,
    tol: float = 1.5,
) -> bool:
    x = float(rect.get("x", 0.0))
    y = float(rect.get("y", 0.0))
    w = float(rect.get("width", 0.0))
    h = float(rect.get("height", 0.0))
    return x >= -tol and y >= -tol and (x + w) <= fig_w + tol and (y + h) <= fig_h + tol


def _measure_text_pt(
    text: str,
    font_size_pt: float,
    *,
    bold: bool = False,
    italic: bool = False,
    font_family: str = "",
    text_mode: str = "mathtext",
) -> tuple[float, float]:
    if not text:
        return 0.0, font_size_pt
    try:
        from plotato._plotato import measure_text_size_pt

        w, h = measure_text_size_pt(
            text,
            float(font_size_pt),
            bool(bold),
            None,
            str(font_family),
            bool(italic),
            str(text_mode).lower(),
        )
        return float(w), float(h)
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug(
            "Native text measurement unavailable in codemode; using fallback: %s", exc
        )
        return len(text) * 0.55 * font_size_pt, font_size_pt * 1.2


def _positioned_text_rect(
    text_obj: dict[str, Any],
    *,
    font_family: str,
    text_mode: str,
) -> dict[str, float] | None:
    text = text_obj.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    x = float(text_obj.get("x", 0.0))
    y = float(text_obj.get("y", 0.0))
    fs = float(text_obj.get("font_size", 9.0))
    weight = str(text_obj.get("weight", "Normal"))
    align = str(text_obj.get("align", "Center"))
    rot_deg = float(text_obj.get("rotation_deg", 0.0) or 0.0)

    w, h = _measure_text_pt(
        text,
        fs,
        bold=(weight.lower() == "bold"),
        italic=False,
        font_family=font_family,
        text_mode=text_mode,
    )
    if align == "Left":
        x0, x1 = x, x + w
    elif align == "Right":
        x0, x1 = x - w, x
    else:
        x0, x1 = x - 0.5 * w, x + 0.5 * w
    y0, y1 = y - 0.5 * h, y + 0.5 * h

    if abs(rot_deg) > 1e-3:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        xs: list[float] = []
        ys: list[float] = []
        for cx, cy in corners:
            dx, dy = cx - x, cy - y
            xs.append(x + dx * c - dy * s)
            ys.append(y + dx * s + dy * c)
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)

    return {"x": x0, "y": y0, "width": max(0.0, x1 - x0), "height": max(0.0, y1 - y0)}


def _map_axis_value_to_frac(
    val: float,
    lo: float,
    hi: float,
    scale_spec: object,
    *,
    invert: bool = False,
) -> float | None:
    if not (math.isfinite(val) and math.isfinite(lo) and math.isfinite(hi)):
        return None
    if lo == hi:
        return None

    frac: float | None = None
    if isinstance(scale_spec, dict) and "Log" in scale_spec:
        if val > 0.0 and lo > 0.0 and hi > 0.0:
            llo = math.log(lo)
            lhi = math.log(hi)
            if lhi != llo:
                frac = (math.log(val) - llo) / (lhi - llo)
    elif isinstance(scale_spec, dict) and "Logit" in scale_spec:
        if 0.0 < val < 1.0 and 0.0 < lo < 1.0 and 0.0 < hi < 1.0:

            def _logit(v: float) -> float:
                return math.log(v / (1.0 - v))

            llo, lhi = _logit(lo), _logit(hi)
            if lhi != llo:
                frac = (_logit(val) - llo) / (lhi - llo)
    elif scale_spec == "Logit":
        if 0.0 < val < 1.0 and 0.0 < lo < 1.0 and 0.0 < hi < 1.0:
            llo = math.log(lo / (1.0 - lo))
            lhi = math.log(hi / (1.0 - hi))
            if lhi != llo:
                frac = (math.log(val / (1.0 - val)) - llo) / (lhi - llo)
    elif isinstance(scale_spec, dict) and "Symlog" in scale_spec:
        cfg = scale_spec["Symlog"]
        lt = float(cfg.get("linthresh", 1.0)) if isinstance(cfg, dict) else 1.0
        ls = float(cfg.get("linscale", 1.0)) if isinstance(cfg, dict) else 1.0
        base = float(cfg.get("base", 10.0)) if isinstance(cfg, dict) else 10.0
        if lt > 0.0 and ls > 0.0 and base > 1.0:
            ln_base = math.log(base)

            def _symlog(v: float) -> float:
                av = abs(v)
                if av <= lt:
                    return (v / lt) * ls
                return math.copysign(ls + math.log(av / lt) / ln_base, v)

            slo, shi = _symlog(lo), _symlog(hi)
            if shi != slo:
                frac = (_symlog(val) - slo) / (shi - slo)

    if frac is None:
        frac = (val - lo) / (hi - lo)
    if invert:
        frac = 1.0 - frac
    return frac


def _projection_name(proj: object) -> str:
    if isinstance(proj, str):
        return proj
    if isinstance(proj, dict) and proj:
        return next(iter(proj.keys()))
    return "Cartesian2D"


def _series_kind(series: ArrayLike) -> str:
    if isinstance(series, dict) and series:
        return next(iter(series.keys()))
    return str(type(series).__name__)
