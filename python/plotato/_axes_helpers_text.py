"""Text style, guide location, legend entry, and duck-array helpers for Plotato Axes."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from . import data as _mp_data
from .colors import Colormap, parse_color_rgba, rgba_to_hex
from .rc import rc

if TYPE_CHECKING:
    from .axes import Axes
from ._axes_helpers_artists import _ArtistHandle
from ._axes_helpers_coercion import _color_obj_to_hex
from ._axes_helpers_mappable import Mappable

_LOGGER = logging.getLogger("plotato")


def _coerce_mpl_rotation_to_svg_deg(rotation: object) -> float:
    """Convert Matplotlib CCW-positive ``rotation`` (or ``'vertical'``/``'horizontal'``)
    to Plotato's screen-space CW-positive ``rotation_deg`` (matching SVG ``rotate()``)."""
    if isinstance(rotation, str):
        s = rotation.strip().lower()
        if s == "vertical":
            val = 90.0
        elif s == "horizontal":
            val = 0.0
        else:
            val = float(s)
    else:
        val = float(np.asarray(rotation, dtype=np.float64))
    return 0.0 if val == 0.0 else -val


def _coerce_font_family(
    fontfamily: str | Sequence[str] | None = None,
    family: str | Sequence[str] | None = None,
) -> str | None:
    """Normalize explicit ``fontfamily`` / ``family`` argument to a trimmed font stack string."""
    raw = fontfamily if fontfamily is not None else family
    if raw is None:
        return None
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or None
    if isinstance(raw, Sequence):
        parts = [str(item).strip() for item in raw if str(item).strip()]
        return ", ".join(parts) if parts else None
    cleaned = str(raw).strip()
    return cleaned or None


def _coerce_fontstyle_italic(
    fontstyle: str | None = None,
    style: str | None = None,
) -> bool:
    raw = fontstyle if fontstyle is not None else style
    if raw is None:
        return False
    s = str(raw).strip().lower()
    if s in ("italic", "oblique", "slanted"):
        return True
    if s in ("normal", "roman", "regular", "upright", ""):
        return False
    raise ValueError(
        f"Unsupported fontstyle {raw!r}; expected 'normal', 'italic', or 'oblique'"
    )


def _resolve_text_style(
    *,
    rotation: float | str | None = None,
    rotation_deg: float | None = None,
    fontstyle: str | None = None,
    style: str | None = None,
    border: bool | None = None,
    bordercolor: str | None = None,
    borderwidth: float | None = None,
    bbox: bool | dict[str, Any] | None = None,
    bboxcolor: str | None = None,
    bboxalpha: float | None = None,
    bboxpad: float | None = None,
    fontsize: float | None = None,
) -> dict[str, Any]:
    eff_rot = (
        float(rotation_deg)
        if rotation_deg is not None
        else (
            _coerce_mpl_rotation_to_svg_deg(rotation) if rotation is not None else None
        )
    )
    eff_italic = _coerce_fontstyle_italic(fontstyle=fontstyle, style=style)
    if border is False:
        b_col: str | None = None
        b_w: float | None = 0.0
    elif border is True or bordercolor is not None or borderwidth is not None:
        b_col = str(bordercolor) if bordercolor is not None else "white"
        b_w = float(borderwidth) if borderwidth is not None else 2.0
    else:
        b_col = None
        b_w = None

    fc: str | None = None
    ec: str | None = None
    pad: float | None = None
    radius_pt: float | None = None
    bbox_lw: float | None = None
    ba: float | None = bboxalpha
    eff_fs = (
        float(fontsize)
        if (fontsize is not None and float(fontsize) > 0.0)
        else float(rc.get("font.size", 9.0))
    )
    if isinstance(bbox, dict):
        raw_fc = bbox.get("facecolor", bbox.get("fc", bboxcolor))
        raw_ec = bbox.get("edgecolor", bbox.get("ec"))
        raw_pad = bbox.get("pad", bboxpad)
        ba = bbox.get("alpha", bboxalpha)
        fc_s = str(raw_fc).strip() if raw_fc is not None else None
        ec_s = str(raw_ec).strip() if raw_ec is not None else None
        fc = fc_s if (fc_s and fc_s.lower() != "none") else None
        ec = ec_s if (ec_s and ec_s.lower() != "none") else None

        bs_raw = bbox.get("boxstyle")
        bs_shape: str | None = None
        bs_params: dict[str, float] = {}
        if bs_raw is not None:
            bs_parts = [p.strip() for p in str(bs_raw).split(",") if p.strip()]
            if bs_parts:
                bs_shape = bs_parts[0].lower()
                for item in bs_parts[1:]:
                    if "=" not in item:
                        continue
                    k_s, v_s = item.split("=", 1)
                    try:
                        bs_params[k_s.strip().lower()] = float(v_s.strip())
                    except ValueError as _exc:
                        _LOGGER.debug(
                            "_axes_helpers_text._resolve_text_style: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
                        continue

        if raw_pad is not None:
            pad = float(raw_pad)
        elif "pad" in bs_params:
            pad = max(0.0, float(bs_params["pad"]) * eff_fs)
        else:
            pad = 2.0

        raw_rad = bbox.get("bbox_radius_pt", bbox.get("radius"))
        if raw_rad is not None:
            radius_pt = max(0.0, float(raw_rad))
        elif bs_shape is not None:
            if bs_shape in ("square", "sawtooth", "none", ""):
                radius_pt = 0.0
            elif bs_shape in ("round", "round4", "roundtooth", "circle"):
                if "rounding_size" in bs_params:
                    radius_pt = max(0.0, float(bs_params["rounding_size"]) * eff_fs)
                else:
                    radius_pt = 0.25 * eff_fs

        raw_blw = bbox.get("bbox_linewidth", bbox.get("linewidth", bbox.get("lw")))
        if raw_blw is not None:
            bbox_lw = float(raw_blw)
    elif bbox is True or bboxcolor is not None or bboxpad is not None:
        fc = str(bboxcolor) if bboxcolor is not None else "white"
        ec = "#333333" if bbox is True else None
        pad = float(bboxpad) if bboxpad is not None else 2.0

    if fc is not None and ba is not None:
        try:
            r, g, b, _ = parse_color_rgba(fc)
            fc = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, float(ba)))), include_alpha=True
            )
        except (KeyError, TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_axes_helpers_text._resolve_text_style: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

    return {
        "rotation_deg": eff_rot,
        "italic": eff_italic,
        "border_color": b_col,
        "border_width": b_w,
        "bbox_facecolor": fc,
        "bbox_edgecolor": ec,
        "bbox_pad": pad,
        "bbox_radius_pt": radius_pt,
        "bbox_linewidth": bbox_lw,
    }


def _normalize_guide_loc(loc: str | None, default: str = "ur") -> str:
    if loc is None:
        return default
    key = str(loc).strip().lower()
    aliases = {
        "upper right": "ur",
        "upper_right": "ur",
        "upper-right": "ur",
        "best": "ur",
        "upper left": "ul",
        "upper_left": "ul",
        "upper-left": "ul",
        "lower left": "ll",
        "lower_left": "ll",
        "lower-left": "ll",
        "lower right": "lr",
        "lower_right": "lr",
        "lower-right": "lr",
        "upper center": "uc",
        "upper_center": "uc",
        "upper-center": "uc",
        "lower center": "lc",
        "lower_center": "lc",
        "lower-center": "lc",
        "center left": "cl",
        "center_left": "cl",
        "center-left": "cl",
        "center right": "cr",
        "center_right": "cr",
        "center-right": "cr",
        "center": "c",
        "top": "t",
        "outer top": "t",
        "outer_top": "t",
        "outer-top": "t",
        "bottom": "b",
        "outer bottom": "b",
        "outer_bottom": "b",
        "outer-bottom": "b",
        "left": "l",
        "outer left": "l",
        "outer_left": "l",
        "outer-left": "l",
        "right": "r",
        "outer right": "r",
        "outer_right": "r",
        "outer-right": "r",
    }
    return aliases.get(key, key)


def _coerce_handle_color(val: Any, *, allow_none: bool = False) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.lower() in ("none", "transparent"):
            return "none" if allow_none else None
        try:
            g = float(s)
        except ValueError:
            g = -1.0
        if 0.0 <= g <= 1.0:
            return rgba_to_hex((g, g, g, 1.0), include_alpha=False)
        return s
    if isinstance(val, np.ndarray):
        if val.ndim == 2 and val.shape[0] > 0:
            val = val[0]
        if val.ndim == 1 and val.size in (3, 4):
            return rgba_to_hex(tuple(float(x) for x in val), include_alpha=True)
        return None
    if isinstance(val, (tuple, list)):
        if len(val) in (3, 4) and all(
            isinstance(v, (int, float, np.number)) for v in val
        ):
            return rgba_to_hex(tuple(float(x) for x in val), include_alpha=True)
        if len(val) > 0:
            return _coerce_handle_color(val[0])
    return None


def _extract_axes_last_series_entry(
    ax: Axes,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    spec_doc = None
    if figure_spec_cache is not None and "doc" in figure_spec_cache:
        spec_doc = figure_spec_cache["doc"]
    else:
        try:
            spec_doc = json.loads(ax._handle.to_json())
            if figure_spec_cache is not None:
                figure_spec_cache["doc"] = spec_doc
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to decode figure spec_doc for legend lookup: %s", exc)
            spec_doc = None
    if isinstance(spec_doc, dict):
        for ax_spec in spec_doc.get("axes", ()):
            if int(ax_spec.get("id", -1)) == ax._id:
                series_list = ax_spec.get("series") or []
                if series_list:
                    last = series_list[-1]
                    if isinstance(last, dict) and len(last) == 1:
                        variant, inner = next(iter(last.items()))
                        d: dict[str, object] = {}
                        vlow = str(variant).lower()
                        if vlow in (
                            "fillbetween",
                            "bar",
                            "histogram",
                            "boxplot",
                            "violinplot",
                        ):
                            d["kind"] = "patch"
                        elif vlow == "scatter":
                            d["kind"] = "marker"
                        else:
                            d["kind"] = "line"
                        if isinstance(inner, dict):
                            col = _color_obj_to_hex(inner.get("color"))
                            if col is not None:
                                d["color"] = col
                            if inner.get("label"):
                                d["label"] = str(inner["label"])
                            if inner.get("linewidth") is not None:
                                d["linewidth"] = float(inner["linewidth"])
                            if (
                                inner.get("marker") is not None
                                and inner.get("marker") != "None"
                            ):
                                d["marker"] = str(inner["marker"])
                            if inner.get("alpha") is not None:
                                d["alpha"] = float(inner["alpha"])
                        return d
    return {"kind": "line"}


def _handle_to_entry_dict(
    h: Any,
    *,
    figure_spec_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(h, tuple):
        sub_entries = [
            _handle_to_entry_dict(sub, figure_spec_cache=figure_spec_cache)
            for sub in h
            if sub is not None
        ]
        if not sub_entries:
            return {"kind": "line"}
        primary = dict(sub_entries[0])
        if not primary.get("label"):
            for sub_d in sub_entries[1:]:
                if sub_d.get("label"):
                    primary["label"] = sub_d["label"]
                    break
        primary["kind"] = "tuple"
        primary["swatches"] = sub_entries
        primary["tuple_entries"] = sub_entries
        return primary
    to_dict_fn = getattr(h, "to_dict", None)
    if callable(to_dict_fn):
        raw_d = to_dict_fn()
        if isinstance(raw_d, Mapping):
            return dict(raw_d)
    if isinstance(h, dict):
        return dict(h)
    if isinstance(h, Mappable):
        try:
            col = Colormap(h.colormap).sample(0.5)
        except (KeyError, TypeError, ValueError):
            col = "#1f77b4"
        return {"color": col, "kind": "patch"}
    from .axes import Axes

    if isinstance(h, Axes):
        return _extract_axes_last_series_entry(h, figure_spec_cache=figure_spec_cache)

    d = {}
    kind_val = getattr(h, "kind", None)
    if isinstance(kind_val, str):
        d["kind"] = kind_val
    col = _coerce_handle_color(getattr(h, "color", None))
    if col is None and hasattr(h, "get_color") and callable(h.get_color):
        col = _coerce_handle_color(h.get_color())
    if col is None and hasattr(h, "get_facecolor") and callable(h.get_facecolor):
        col = _coerce_handle_color(h.get_facecolor())
        d.setdefault("kind", "patch")
    if col is not None:
        d["color"] = col
    ec = _coerce_handle_color(getattr(h, "edgecolor", None), allow_none=True)
    if ec is None and hasattr(h, "get_edgecolor") and callable(h.get_edgecolor):
        ec = _coerce_handle_color(h.get_edgecolor(), allow_none=True)
    if ec is None:
        ec = _coerce_handle_color(getattr(h, "markeredgecolor", None), allow_none=True)
    if (
        ec is None
        and hasattr(h, "get_markeredgecolor")
        and callable(h.get_markeredgecolor)
    ):
        ec = _coerce_handle_color(h.get_markeredgecolor(), allow_none=True)
    if ec is not None:
        d["edgecolor"] = ec
    mfc = _coerce_handle_color(getattr(h, "markerfacecolor", None), allow_none=True)
    if (
        mfc is None
        and hasattr(h, "get_markerfacecolor")
        and callable(h.get_markerfacecolor)
    ):
        mfc = _coerce_handle_color(h.get_markerfacecolor(), allow_none=True)
    if mfc is not None:
        d["markerfacecolor"] = mfc
        if "edgecolor" not in d and "color" in d:
            d["edgecolor"] = d["color"]
    mew = getattr(h, "markeredgewidth", None)
    if (
        mew is None
        and hasattr(h, "get_markeredgewidth")
        and callable(h.get_markeredgewidth)
    ):
        mew = h.get_markeredgewidth()
    if isinstance(mew, (int, float, np.number)):
        d["markeredgewidth"] = float(mew)
    ls = getattr(h, "linestyle", None)
    if ls is None and hasattr(h, "get_linestyle") and callable(h.get_linestyle):
        ls = h.get_linestyle()
    if isinstance(ls, str) and ls.lower() != "none":
        d["linestyle"] = ls
    lw = getattr(h, "linewidth", None)
    if lw is None and hasattr(h, "get_linewidth") and callable(h.get_linewidth):
        lw = h.get_linewidth()
    if isinstance(lw, (int, float, np.number)):
        d["linewidth"] = float(lw)
    mk = getattr(h, "marker", None)
    if mk is None and hasattr(h, "get_marker") and callable(h.get_marker):
        mk = h.get_marker()
    if isinstance(mk, str) and mk.lower() != "none":
        d["marker"] = mk
    ms = getattr(h, "markersize", None)
    if ms is None and hasattr(h, "get_markersize") and callable(h.get_markersize):
        ms = h.get_markersize()
    if isinstance(ms, (int, float, np.number)):
        d["markersize"] = float(ms)
    ht = getattr(h, "hatch", None)
    if ht is None and hasattr(h, "get_hatch") and callable(h.get_hatch):
        ht = h.get_hatch()
    if isinstance(ht, str) and ht:
        d["hatch"] = ht
    al = getattr(h, "alpha", None)
    if al is None and hasattr(h, "get_alpha") and callable(h.get_alpha):
        al = h.get_alpha()
    if isinstance(al, (int, float, np.number)):
        d["alpha"] = float(al)
    lbl = getattr(h, "label", None)
    if lbl is None and hasattr(h, "get_label") and callable(h.get_label):
        lbl = h.get_label()
    if lbl is not None and not str(lbl).startswith("_"):
        d["label"] = str(lbl)
    if "kind" not in d and "marker" in d and "linestyle" not in d:
        d["kind"] = "marker"
    return d


def _build_legend_entries(
    handles: Sequence[object] | None = None,
    labels: Sequence[object] | None = None,
) -> list[dict[str, Any]] | None:
    if handles is None and labels is None:
        return None
    cache: dict[str, object] = {}
    entries = []
    if handles is not None and labels is not None:
        for h, lbl in zip(handles, labels):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if lbl is not None:
                d["label"] = str(lbl)
            entries.append(d)
    elif handles is not None:
        from .axes import Axes

        for idx, h in enumerate(handles):
            d = _handle_to_entry_dict(h, figure_spec_cache=cache)
            if "label" not in d or not d["label"]:
                d["label"] = (
                    f"Series {idx + 1}"
                    if isinstance(h, (tuple, dict, Axes, Mappable, _ArtistHandle))
                    else str(h)
                )
            entries.append(d)
    elif labels is not None:
        for lbl in labels:
            to_dict_fn = getattr(lbl, "to_dict", None)
            if callable(to_dict_fn):
                raw_d = to_dict_fn()
                if isinstance(raw_d, Mapping):
                    entries.append(dict(raw_d))
            elif isinstance(lbl, dict):
                entries.append(dict(lbl))
            else:
                entries.append({"label": str(lbl)})
    return entries


def _is_duck_xarray_dataarray(obj: object) -> bool:
    return (
        not isinstance(obj, Mapping)
        and hasattr(obj, "dims")
        and hasattr(obj, "coords")
        and hasattr(obj, "values")
        and not hasattr(obj, "data_vars")
    )


def _format_xarray_label(obj: object, fallback: str | None = None) -> str | None:
    attrs = getattr(obj, "attrs", None)
    if not isinstance(attrs, Mapping):
        attrs = {}
    name = (
        attrs.get("long_name")
        or attrs.get("standard_name")
        or getattr(obj, "name", None)
        or fallback
    )
    units_val = attrs.get("units")
    if name and units_val:
        return f"{name} [{units_val}]"
    if name:
        return str(name)
    if units_val:
        return f"[{units_val}]"
    return None


def _to_float_array(obj: Any) -> np.ndarray:
    """Convert array-like (including MaskedArray, Polars/Narwhals/PyArrow) to float64 with masked entries as NaN."""
    if _mp_data._is_narwhals_object(obj):
        native = obj.to_native()
        if native is not obj:
            return _to_float_array(native)
    if isinstance(obj, np.ma.MaskedArray):
        return np.asarray(np.ma.filled(obj, np.nan), dtype=np.float64)
    if (
        not isinstance(obj, np.ndarray)
        and hasattr(obj, "to_numpy")
        and callable(obj.to_numpy)
    ):
        try:
            arr = obj.to_numpy()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            arr = obj.to_numpy(zero_copy_only=False)
        return np.asarray(arr, dtype=np.float64)
    return np.asarray(obj, dtype=np.float64)


def _format_pint_label(obj: object) -> str | None:
    u = getattr(obj, "units", None)
    if u is None:
        return None
    if isinstance(u, str):
        u_str = u.strip()
        return f"[{u_str}]" if u_str else None
    ufmt = rc.get("unitformat", None) if rc.is_explicit("unitformat") else None
    if isinstance(ufmt, str) and ufmt.strip():
        fmt_s = ufmt.strip()
        try:
            u_str = format(u, fmt_s)
        except (AttributeError, TypeError, ValueError):
            try:
                u_str = f"{u:~}"
            except (AttributeError, TypeError, ValueError):
                u_str = str(u)
        u_str = u_str.strip()
        return u_str if u_str else None
    try:
        u_str = f"{u:~}"
    except (AttributeError, TypeError, ValueError):
        u_str = str(u)
    u_str = u_str.strip()
    return f"[{u_str}]" if u_str else None


def _map_text_align_spec(ha: object) -> str:
    """Normalize horizontal alignment to Rust ``TextAlign`` serde variant."""
    tok = str(ha).strip().lower()
    if tok in ("center", "centre", "c", "middle"):
        return "Center"
    if tok in ("right", "r"):
        return "Right"
    return "Left"


def _map_text_valign_spec(va: object) -> str:
    """Normalize vertical alignment to Rust ``TextVAlign`` serde variant."""
    tok = str(va).strip().lower()
    if tok in ("top", "t"):
        return "Top"
    if tok in ("bottom", "b"):
        return "Bottom"
    if tok == "baseline":
        return "Baseline"
    return "Center"


def _map_font_weight_spec(weight: object) -> str:
    """Normalize font weight to Rust ``FontWeight`` serde variant."""
    tok = str(weight).strip().lower()
    if tok in (
        "bold",
        "semibold",
        "demibold",
        "demi",
        "heavy",
        "black",
        "extra bold",
        "extrabold",
        "ultrabold",
        "600",
        "700",
        "800",
        "900",
    ):
        return "Bold"
    if tok in ("medium", "roman", "500"):
        return "Medium"
    try:
        num = float(tok)
    except ValueError:
        return "Normal"
    if num >= 600.0:
        return "Bold"
    if num >= 500.0:
        return "Medium"
    return "Normal"


def _rgba_dict_from_color(
    color: Any, alpha_override: float | None = None
) -> dict[str, float] | None:
    """Convert a Plotato/Matplotlib color spec to a Rust ``Color`` JSON dict."""
    from ._axes_helpers_coercion import _coerce_single_color

    col_str = _coerce_single_color(color)
    if col_str is None:
        return None
    r, g, b, base_a = parse_color_rgba(col_str)
    eff_a = (
        base_a
        if alpha_override is None
        else max(0.0, min(1.0, base_a * float(alpha_override)))
    )
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(eff_a)}


def _sync_dirty_text_proxies_in_spec(fig: Any) -> bool:
    """Propagate post-hoc mutations on live ``_TextProxy`` instances into Rust ``FigureSpec``."""
    from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_with_host

    dirty_list = getattr(fig, "_dirty_text_proxies", None)
    if not dirty_list:
        return False
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    raw_fig_handle = getattr(fig_handle, "_raw", fig_handle)

    pending = [
        p
        for p in dirty_list
        if p._dirty_fields
        and p._bind_ann_idx is not None
        and getattr(p._bind_handle, "_raw", p._bind_handle) is raw_fig_handle
    ]
    fig._dirty_text_proxies = []
    if not pending:
        return False

    try:
        spec_doc = json.loads(fig_handle.to_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode spec JSON for text proxy sync: %s", exc)
        return False

    changed = False
    for proxy in pending:
        idx = proxy._bind_ann_idx
        if idx is None:
            continue
        ann_list: list[Any] | None = None
        if proxy._bind_kind == "figure":
            raw_list = spec_doc.get("annotations")
            if isinstance(raw_list, list):
                ann_list = raw_list
        elif proxy._bind_kind == "axes" and proxy._bind_axes_id is not None:
            ax_spec, _, _ = _find_axes_spec_with_host(spec_doc, proxy._bind_axes_id)
            if ax_spec is not None and isinstance(ax_spec.get("annotations"), list):
                ann_list = ax_spec["annotations"]
        if ann_list is not None and 0 <= idx < len(ann_list):
            ann_entry = ann_list[idx]
            if isinstance(ann_entry, dict) and proxy._apply_to_annotation_spec(
                ann_entry
            ):
                changed = True
        proxy._dirty_fields.clear()

    if changed:
        fig_handle.restore_from_json(json.dumps(spec_doc))
    return changed
