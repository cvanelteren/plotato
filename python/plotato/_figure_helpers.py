"""Shared unit, spacing, indexing, and formatting helpers for Plotato Figure."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any
from ._typing import ColorLike, ColorSequence, LabelLike

import numpy as np

from .axes import Axes
from .colors import parse_color_rgba, to_hex
from .rc import rc
from .units import units

_ABC_START_TEMPLATES = frozenset(
    {
        "a",
        "a.",
        "(a)",
        "[a]",
        "a)",
        "A",
        "A.",
        "(A)",
        "[A]",
        "A)",
        "1",
        "1.",
        "(1)",
        "[1]",
        "1)",
    }
)


def _index_to_alpha(idx: int, upper: bool) -> str:
    n = int(idx)
    base = ord("A") if upper else ord("a")
    chars: list[str] = []
    while True:
        chars.append(chr(base + (n % 26)))
        if n < 26:
            break
        n = n // 26 - 1
    return "".join(reversed(chars))


def _format_abc_style(style: str, idx: int) -> str:
    if "a" in style:
        return style.replace("a", _index_to_alpha(idx, False), 1)
    if "A" in style:
        return style.replace("A", _index_to_alpha(idx, True), 1)
    if "1" in style:
        return style.replace("1", str(idx + 1), 1)
    return f"{style}{_index_to_alpha(idx, False)}"


_VALID_EXTEND = frozenset({"neither", "min", "max", "both"})


JOURNAL_SIZES: dict[str, float] = {
    "nat1": 3.5039,
    "nat2": 7.2047,
    "aaas1": 2.1654,
    "aaas2": 4.7244,
    "agu1": 3.7402,
    "agu2": 7.4803,
    "agu3": 3.7402,
    "agu4": 7.4803,
    "ams1": 3.2,
    "ams2": 4.5,
    "ams3": 5.5,
    "ams4": 6.5,
    "pnas1": 3.4252,
    "pnas2": 4.4882,
    "pnas3": 7.0079,
    "jas1": 3.2,
    "jas2": 5.5,
    "jgr1": 3.7402,
    "jgr2": 7.4803,
}


def _coerce_unit_in(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        return float(
            units(value, numeric="in", dest="in", fontsize=float(rc["font.size"]))
        )
    return float(value)


def _coerce_spacing_pt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            return None
        if len(value) == 1:
            value = value[0]
        else:
            pts = [
                float(
                    units(v, numeric="em", dest="pt", fontsize=float(rc["font.size"]))
                )
                for v in value
            ]
            return float(sum(pts) / len(pts))
    elif isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.size == 1:
            value = value.item()
        else:
            pts = [
                float(
                    units(v, numeric="em", dest="pt", fontsize=float(rc["font.size"]))
                )
                for v in value.ravel()
            ]
            return float(sum(pts) / len(pts))
    return float(units(value, numeric="em", dest="pt", fontsize=float(rc["font.size"])))


def _coerce_label_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _opt_bool(val: object) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _coerce_color_arg(color: ColorLike | ColorSequence | None) -> str | None:
    if color is None:
        return None
    if isinstance(color, str):
        return color
    return to_hex(color, keep_alpha=True)


def _format_figure_facecolor_rgba(r: float, g: float, b: float, a: float) -> str:
    """Format an sRGB ``[0, 1]`` RGBA color identically to Rust ``get_figure_facecolor_override``."""
    if a <= 0.0:
        return "none"
    ri = int(round(max(0.0, min(1.0, r)) * 255.0))
    gi = int(round(max(0.0, min(1.0, g)) * 255.0))
    bi = int(round(max(0.0, min(1.0, b)) * 255.0))
    ai = int(round(max(0.0, min(1.0, a)) * 255.0))
    if ai == 0:
        return "none"
    if a < 0.999 and ai < 255:
        return f"#{ri:02x}{gi:02x}{bi:02x}{ai:02x}"
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _normalize_figure_facecolor(
    color: ColorLike | ColorSequence | None,
) -> str | None:
    """Validate and normalize a figure facecolor specification to hex, ``'none'``, or ``None``."""

    def _coerce_unit_float(val: object, context: object) -> float:
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"Invalid figure facecolor component {val!r} in {context!r}"
            )
        try:
            fv = float(val)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(
                f"Invalid figure facecolor component {val!r} in {context!r}"
            ) from exc
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            raise ValueError(
                f"Figure facecolor RGB(A) components must be finite and in [0, 1], got {context!r}"
            )
        return fv

    def _parse_rgba(
        spec: object, *, allow_pair: bool = True
    ) -> tuple[float, float, float, float] | str | None:
        if spec is None:
            return None
        if isinstance(spec, str):
            raw = spec.strip()
            if not raw:
                raise ValueError("Invalid figure facecolor: empty string")
            low = raw.lower()
            if low in ("none", "transparent"):
                return "none"
            if raw.startswith("#"):
                body = raw[1:]
                if len(body) not in (3, 4, 6, 8) or any(
                    ch not in "0123456789abcdefABCDEF" for ch in body
                ):
                    raise ValueError(f"Invalid figure facecolor hex color: {spec!r}")
            try:
                r, g, b, a = parse_color_rgba(raw)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid figure facecolor: {spec!r}") from exc
            return (float(r), float(g), float(b), float(a))
        if isinstance(spec, (tuple, list, np.ndarray)):
            if isinstance(spec, np.ndarray) and spec.ndim != 1:
                raise ValueError(
                    f"Invalid figure facecolor array with shape {spec.shape}; "
                    "expected 1D RGB or RGBA sequence"
                )
            n = len(spec)
            if n == 2 and allow_pair:
                base_color, alpha_raw = spec[0], spec[1]
                if base_color is None:
                    raise ValueError(f"Invalid figure facecolor: {spec!r}")
                alpha_val = _coerce_unit_float(alpha_raw, spec)
                base_parsed = _parse_rgba(base_color, allow_pair=False)
                if base_parsed is None:
                    raise ValueError(f"Invalid figure facecolor: {spec!r}")
                if isinstance(base_parsed, str):
                    return "none"
                r, g, b, _ = base_parsed
                return (r, g, b, alpha_val)
            if n in (3, 4):
                comps = [_coerce_unit_float(v, spec) for v in spec]
                r, g, b = comps[0], comps[1], comps[2]
                a = comps[3] if n == 4 else 1.0
                return (r, g, b, a)
            raise ValueError(
                f"Invalid figure facecolor sequence of length {n}; expected length 3 or 4"
            )
        raise ValueError(f"Invalid figure facecolor: {spec!r}")

    parsed = _parse_rgba(color)
    if parsed is None:
        return None
    if isinstance(parsed, str):
        return "none"
    r, g, b, a = parsed
    return _format_figure_facecolor_rgba(r, g, b, a)


def _parse_share_arg(val: object) -> tuple[object, int | None]:
    """Return `(share_mode_for_rust, share_level_u8_or_None)` from bool, int 0..4, or str."""
    if val is None:
        return None, None
    if isinstance(val, bool):
        return val, (3 if val else 0)
    if isinstance(val, (int, np.integer)):
        lvl = int(val)
        if lvl < 0 or lvl > 4:
            raise ValueError(f"share level integer must be in 0..=4, got {lvl}")
        mode = "none" if lvl < 2 else "auto"
        return mode, lvl
    if isinstance(val, str):
        key = val.strip().lower()
        str_levels: dict[str, tuple[str, int | None]] = {
            "none": ("none", 0),
            "false": ("none", 0),
            "0": ("none", 0),
            "labels": ("none", 1),
            "label": ("none", 1),
            "labs": ("none", 1),
            "1": ("none", 1),
            "limits": ("auto", 2),
            "limit": ("auto", 2),
            "lims": ("auto", 2),
            "2": ("auto", 2),
            "auto": ("auto", 3),
            "true": ("auto", 3),
            "3": ("auto", 3),
            "all": ("all", 3),
            "4": ("auto", 4),
            "panels": ("auto", 4),
            "row": ("row", None),
            "rows": ("row", None),
            "col": ("col", None),
            "cols": ("col", None),
        }
        if key in str_levels:
            return str_levels[key]
        raise ValueError(f"Unknown share mode {val!r}")
    raise TypeError(f"share must be bool, int (0..4), or str, got {type(val).__name__}")


def _is_ax_index_key(key: object) -> bool:
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return True
    if isinstance(key, tuple) and len(key) > 0:
        return all(
            isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in key
        )
    return False


def _is_per_axes_dict(val: object) -> bool:
    return (
        isinstance(val, dict) and len(val) > 0 and all(_is_ax_index_key(k) for k in val)
    )


def _parse_geo_side_flags(
    labels: LabelLike | None = None,
    lonlabels: bool | str | Sequence[bool] | None = None,
    latlabels: bool | str | Sequence[bool] | None = None,
    *,
    init: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> tuple[bool, bool, bool, bool]:
    """Parse UltraPlot geo `(labels, lonlabels, latlabels)` into `(top, bottom, left, right)` booleans."""
    top_on, bot_on, left_on, right_on = init

    def _apply_side_str(
        tok: str, default_sides: tuple[str, ...]
    ) -> tuple[bool | None, bool | None, bool | None, bool | None]:
        t = tok.strip().lower()
        if t in ("", "none", "false", "off", "neither"):
            return (
                False if "t" in default_sides else None,
                False if "b" in default_sides else None,
                False if "l" in default_sides else None,
                False if "r" in default_sides else None,
            )
        if t in ("both", "all"):
            return (
                True if "t" in default_sides else None,
                True if "b" in default_sides else None,
                True if "l" in default_sides else None,
                True if "r" in default_sides else None,
            )
        if t in ("true", "on"):
            return (
                None,
                True if "b" in default_sides else None,
                True if "l" in default_sides else None,
                None,
            )
        word_map = {"top": "t", "bottom": "b", "left": "l", "right": "r"}
        chars = word_map.get(t, t)
        has_t = "t" in chars
        has_b = "b" in chars
        has_l = "l" in chars
        has_r = "r" in chars
        return (
            True if has_t else (False if "t" in default_sides else None),
            True if has_b else (False if "b" in default_sides else None),
            True if has_l else (False if "l" in default_sides else None),
            True if has_r else (False if "r" in default_sides else None),
        )

    if labels is not None:
        if isinstance(labels, bool):
            if labels:
                bot_on = True
                left_on = True
            else:
                top_on = bot_on = left_on = right_on = False
        elif isinstance(labels, str):
            st, sb, sl, sr = _apply_side_str(labels, ("t", "b", "l", "r"))
            if st is not None:
                top_on = st
            if sb is not None:
                bot_on = sb
            if sl is not None:
                left_on = sl
            if sr is not None:
                right_on = sr
        elif isinstance(labels, (tuple, list)) and len(labels) == 4:
            left_on, right_on, bot_on, top_on = (bool(v) for v in labels)
        elif bool(labels):
            bot_on = True
            left_on = True
        else:
            top_on = bot_on = left_on = right_on = False

    if lonlabels is not None:
        if isinstance(lonlabels, bool):
            if lonlabels:
                bot_on = True
            else:
                top_on = bot_on = False
        elif isinstance(lonlabels, str):
            st, sb, sl, sr = _apply_side_str(lonlabels, ("t", "b"))
            if st is not None:
                top_on = st
            if sb is not None:
                bot_on = sb
            if sl is not None:
                left_on = sl
            if sr is not None:
                right_on = sr
        elif bool(lonlabels):
            bot_on = True
        else:
            top_on = bot_on = False

    if latlabels is not None:
        if isinstance(latlabels, bool):
            if latlabels:
                left_on = True
            else:
                left_on = right_on = False
        elif isinstance(latlabels, str):
            st, sb, sl, sr = _apply_side_str(latlabels, ("l", "r"))
            if st is not None:
                top_on = st
            if sb is not None:
                bot_on = sb
            if sl is not None:
                left_on = sl
            if sr is not None:
                right_on = sr
        elif bool(latlabels):
            left_on = True
        else:
            left_on = right_on = False

    return top_on, bot_on, left_on, right_on


def _format_axes_list(axes_list: Sequence[Axes], kwargs: Mapping[str, Any]) -> None:
    if not axes_list or not kwargs:
        return
    shared_kw = {}
    per_axes_kw = [{} for _ in axes_list]
    n_axes = len(axes_list)

    for k, v in kwargs.items():
        if _is_per_axes_dict(v):
            flat_ints: list[int] = []
            for raw_key in v.keys():
                if isinstance(raw_key, tuple):
                    flat_ints.extend(int(x) for x in raw_key)
                else:
                    flat_ints.append(int(raw_key))
            zero_based = 0 in flat_ints
            for raw_key, item_val in v.items():
                indices = (
                    [int(x) for x in raw_key]
                    if isinstance(raw_key, tuple)
                    else [int(raw_key)]
                )
                for idx in indices:
                    if zero_based or idx < 0:
                        ax_i = idx if idx >= 0 else n_axes + idx
                    else:
                        ax_i = idx - 1
                    if not (0 <= ax_i < n_axes):
                        raise IndexError(
                            f"per-axes format index {idx} out of range for {n_axes} axes"
                        )
                    per_axes_kw[ax_i][k] = item_val
        else:
            shared_kw[k] = v

    for ax, p_kw in zip(axes_list, per_axes_kw):
        if shared_kw or p_kw:
            merged = {**shared_kw, **p_kw} if p_kw else dict(shared_kw)
            meta = getattr(ax, "_format_meta", None)
            if isinstance(meta, dict):
                if "labels" in merged and merged["labels"] is not None:
                    meta["_raw_geo_labels"] = merged["labels"]
                if "lonlabels" in merged and merged["lonlabels"] is not None:
                    meta["_raw_geo_lonlabels"] = merged["lonlabels"]
                if "latlabels" in merged and merged["latlabels"] is not None:
                    meta["_raw_geo_latlabels"] = merged["latlabels"]
                if "ocean" in merged and merged["ocean"] is not None:
                    meta["_geo_ocean_enabled"] = bool(merged["ocean"])
                if "land" in merged and merged["land"] is not None:
                    meta["_geo_land_enabled"] = bool(merged["land"])
                # In UltraPlot, `oceancolor` / `landcolor` only style the fill when
                # `ocean=True` / `land=True` is also enabled.
                if (
                    "oceancolor" in merged
                    and merged.get("ocean") is None
                    and not meta.get("_geo_ocean_enabled", False)
                ):
                    merged.pop("oceancolor", None)
                if (
                    "landcolor" in merged
                    and merged.get("land") is None
                    and not meta.get("_geo_land_enabled", False)
                ):
                    merged.pop("landcolor", None)
            ax.format(**merged)


def _norm_index(idx: int, length: int) -> int:
    i = int(idx)
    if i < 0:
        i += length
    if i < 0 or i >= length:
        raise IndexError(f"index {idx} out of bounds for axis with size {length}")
    return i


def _slice_indices(spec: object, length: int) -> list[int]:
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        return [_norm_index(int(spec), length)]
    if isinstance(spec, slice):
        return list(range(*spec.indices(length)))
    if isinstance(spec, np.ndarray):
        if spec.dtype == bool:
            if spec.ndim != 1 or len(spec) != length:
                raise IndexError(f"boolean index length {len(spec)} != size {length}")
            return [i for i, flag in enumerate(spec) if bool(flag)]
        return [_norm_index(int(i), length) for i in spec.ravel()]
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        items = list(spec)
        if items and all(isinstance(x, (bool, np.bool_)) for x in items):
            if len(items) != length:
                raise IndexError(f"boolean index length {len(items)} != size {length}")
            return [i for i, flag in enumerate(items) if bool(flag)]
        return [_norm_index(int(i), length) for i in items]
    raise TypeError(f"invalid grid index type: {type(spec).__name__}")


def _parse_span_range(spec: object, length: int) -> tuple[int, int]:
    if spec is None:
        return 0, length - 1
    if isinstance(spec, (int, np.integer)):
        idx = _norm_index(int(spec), length)
        return idx, idx
    if isinstance(spec, slice):
        idxs = list(range(*spec.indices(length)))
        if not idxs:
            raise ValueError("empty span slice")
        return idxs[0], idxs[-1]
    if isinstance(spec, Sequence) and len(spec) == 2:
        a = _norm_index(int(spec[0]), length)
        b = _norm_index(int(spec[1]), length)
        return (min(a, b), max(a, b))
    raise TypeError(f"invalid span range specification: {spec!r}")


def _norm_1based_index(idx: int, length: int) -> int:
    """Normalize an UltraPlot 1-based row/column index (`1..=length` or `-length..-1`) to 0-based."""
    i = int(idx)
    if i == 0:
        raise IndexError(
            f"1-based grid index cannot be 0 (expected 1..={length} or -{length}..-1)"
        )
    zero_based = (i - 1) if i > 0 else (length + i)
    if zero_based < 0 or zero_based >= length:
        raise IndexError(
            f"1-based grid index {idx} out of bounds for axis with size {length}"
        )
    return zero_based


def _parse_1based_span_range(spec: object, length: int) -> tuple[int, int]:
    """Parse an UltraPlot 1-based `row=`/`rows=`/`col=`/`cols=` span into 0-based inclusive `(lo, hi)`."""
    if spec is None:
        return 0, length - 1
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        idx = _norm_1based_index(int(spec), length)
        return idx, idx
    if isinstance(spec, slice):
        start = 0 if spec.start is None else _norm_1based_index(int(spec.start), length)
        stop = (
            length - 1
            if spec.stop is None
            else _norm_1based_index(int(spec.stop), length)
        )
        return (min(start, stop), max(start, stop))
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) == 1:
            idx = _norm_1based_index(int(spec[0]), length)
            return idx, idx
        if len(spec) == 2:
            a = _norm_1based_index(int(spec[0]), length)
            b = _norm_1based_index(int(spec[1]), length)
            return (min(a, b), max(a, b))
    raise TypeError(f"invalid 1-based span range specification: {spec!r}")
