"""Scale transforms, color formatting, and coordinate helpers for the live editor."""

from __future__ import annotations

import json
import math
from typing import Any

from ._spec_tree import find_axes_spec as _find_axes_spec
from .colors import rgba_to_hex

_SPEC_TO_LEGEND_LOC: dict[str, str] = {
    "UpperRight": "ur",
    "UpperLeft": "ul",
    "LowerLeft": "ll",
    "LowerRight": "lr",
    "UpperCenter": "uc",
    "LowerCenter": "lc",
    "CenterLeft": "cl",
    "CenterRight": "cr",
    "Center": "c",
    "OuterTop": "t",
    "OuterBottom": "b",
    "OuterLeft": "l",
    "OuterRight": "r",
}


def _rgba_dict_to_hex(color_obj: object) -> str | None:
    """Convert a serialized Rust RGBA dict into a CSS hex color string."""
    if isinstance(color_obj, str):
        return color_obj
    if not isinstance(color_obj, dict):
        return None
    r = float(color_obj.get("r", 0.0))
    g = float(color_obj.get("g", 0.0))
    b = float(color_obj.get("b", 0.0))
    a = float(color_obj.get("a", 1.0))
    return rgba_to_hex((r, g, b, a), include_alpha=(a < 0.999))


def _find_axes_layout(
    layout_doc: dict[str, Any], axes_id: int
) -> dict[str, Any] | None:
    """Find the layout dict for ``axes_id`` inside ``layout_json()``."""
    for ax_l in layout_doc.get("axes") or ():
        if isinstance(ax_l, dict) and int(ax_l.get("axes_id", -1)) == int(axes_id):
            return ax_l
    return None


def _scale_forward(v: float, scale: object) -> float | None:
    """Forward-transform a data scalar through a serialized Rust ``ScaleKind``."""
    if not math.isfinite(v):
        return None
    if scale is None or scale == "Linear":
        return v
    if isinstance(scale, dict):
        if "Log" in scale:
            if v <= 0.0:
                return None
            base = float(scale["Log"].get("base", 10.0))
            if base <= 0.0 or base == 1.0:
                return None
            return math.log(v, base)
        if "SymLog" in scale:
            cfg = scale["SymLog"]
            linthresh = abs(float(cfg.get("linthresh", 1.0)))
            base = float(cfg.get("base", 10.0))
            linscale = max(1e-12, float(cfg.get("linscale", 1.0)))
            if linthresh <= 0.0 or base <= 0.0 or base == 1.0:
                return v
            if abs(v) <= linthresh:
                return (v / linthresh) * linscale
            sign = 1.0 if v >= 0.0 else -1.0
            return sign * (linscale + math.log(abs(v) / linthresh, base))
        if "Logit" in scale:
            if v <= 0.0 or v >= 1.0:
                return None
            return math.log(v / (1.0 - v))
        if "Power" in scale:
            gamma = float(scale["Power"].get("gamma", 1.0))
            if v < 0.0:
                return -((-v) ** gamma)
            return v**gamma
        if "Asinh" in scale:
            lw = max(1e-12, abs(float(scale["Asinh"].get("linear_width", 1.0))))
            return math.asinh(v / lw)
    return v


def _scale_inverse(fv: float, scale: object) -> float | None:
    """Inverse-transform a scaled coordinate back to data space."""
    if not math.isfinite(fv):
        return None
    if scale is None or scale == "Linear":
        return fv
    if isinstance(scale, dict):
        if "Log" in scale:
            base = float(scale["Log"].get("base", 10.0))
            try:
                out = base**fv
            except OverflowError:
                return None
            return out if math.isfinite(out) else None
        if "SymLog" in scale:
            cfg = scale["SymLog"]
            linthresh = abs(float(cfg.get("linthresh", 1.0)))
            base = float(cfg.get("base", 10.0))
            linscale = max(1e-12, float(cfg.get("linscale", 1.0)))
            if abs(fv) <= linscale:
                return (fv / linscale) * linthresh
            sign = 1.0 if fv >= 0.0 else -1.0
            return sign * linthresh * (base ** (abs(fv) - linscale))
        if "Logit" in scale:
            try:
                return 1.0 / (1.0 + math.exp(-fv))
            except OverflowError:
                return 0.0 if fv < 0.0 else 1.0
        if "Power" in scale:
            gamma = float(scale["Power"].get("gamma", 1.0))
            if abs(gamma) < 1e-12:
                return None
            inv_g = 1.0 / gamma
            return -((-fv) ** inv_g) if fv < 0.0 else (fv**inv_g)
        if "Asinh" in scale:
            lw = max(1e-12, abs(float(scale["Asinh"].get("linear_width", 1.0))))
            return lw * math.sinh(fv)
    return fv


def _normalize_scaled(v: float, lo: float, hi: float, scale: object) -> float | None:
    flo = _scale_forward(lo, scale)
    fhi = _scale_forward(hi, scale)
    fv = _scale_forward(v, scale)
    if flo is None or fhi is None or fv is None:
        return None
    span = fhi - flo
    if abs(span) < 1e-12:
        return 0.5
    return (fv - flo) / span


def _unnormalize_scaled(t: float, lo: float, hi: float, scale: object) -> float | None:
    flo = _scale_forward(lo, scale)
    fhi = _scale_forward(hi, scale)
    if flo is None or fhi is None:
        return None
    return _scale_inverse(flo + t * (fhi - flo), scale)


def _data_to_svg_pt(
    x: float,
    y: float,
    *,
    coord_space: str,
    plot_box: dict[str, Any] | None,
    x_bounds: list[float] | None,
    y_bounds: list[float] | None,
    fig_w: float,
    fig_h: float,
    xscale: object = "Linear",
    yscale: object = "Linear",
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[float, float]:
    """Project an artist coordinate into SVG point coordinates, honoring scales and inversions."""
    if coord_space == "figure":
        return (float(x) * fig_w, (1.0 - float(y)) * fig_h)
    if plot_box is None:
        return (fig_w * 0.5, fig_h * 0.5)
    bx = float(plot_box["x"])
    by = float(plot_box["y"])
    bw = float(plot_box["width"])
    bh = float(plot_box["height"])
    if coord_space == "axes":
        return (bx + float(x) * bw, by + (1.0 - float(y)) * bh)
    if x_bounds and y_bounds and len(x_bounds) == 2 and len(y_bounds) == 2:
        x0, x1 = float(x_bounds[0]), float(x_bounds[1])
        y0, y1 = float(y_bounds[0]), float(y_bounds[1])
        u = _normalize_scaled(float(x), x0, x1, xscale)
        v = _normalize_scaled(float(y), y0, y1, yscale)
        if u is None:
            u = 0.5
        if v is None:
            v = 0.5
        if invert_x:
            u = 1.0 - u
        if invert_y:
            v = 1.0 - v
        return (bx + u * bw, by + (1.0 - v) * bh)
    return (bx + 0.5 * bw, by + 0.5 * bh)


def _svg_pt_to_data(
    px: float,
    py: float,
    *,
    plot_box: dict[str, Any],
    x_bounds: list[float],
    y_bounds: list[float],
    xscale: object = "Linear",
    yscale: object = "Linear",
    invert_x: bool = False,
    invert_y: bool = False,
) -> tuple[float, float] | None:
    """Convert SVG point coordinates back to data coordinates honoring scales and inversions."""
    bw = float(plot_box["width"])
    bh = float(plot_box["height"])
    if bw <= 0.0 or bh <= 0.0:
        return None
    u = (px - float(plot_box["x"])) / bw
    v = 1.0 - (py - float(plot_box["y"])) / bh
    if invert_x:
        u = 1.0 - u
    if invert_y:
        v = 1.0 - v
    dx = _unnormalize_scaled(u, float(x_bounds[0]), float(x_bounds[1]), xscale)
    dy = _unnormalize_scaled(v, float(y_bounds[0]), float(y_bounds[1]), yscale)
    if dx is None or dy is None:
        return None
    return (dx, dy)


def _ordered_bounds(raw_bounds: object, *, inverted: bool) -> list[float]:
    """Return a 2-element axis limit list preserving inverted ordering."""
    if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2:
        lo, hi = float(raw_bounds[0]), float(raw_bounds[1])
        if inverted and lo < hi:
            return [hi, lo]
        return [lo, hi]
    return [1.0, 0.0] if inverted else [0.0, 1.0]


def validate_limits_for_scale(lo: float, hi: float, scale: object, field: str) -> None:
    """Validate that axis bounds ``(lo, hi)`` lie within the domain of ``scale``."""
    if isinstance(scale, dict):
        if "Log" in scale:
            if lo <= 0.0 or hi <= 0.0:
                raise ValueError(
                    f"{field} bounds on a log axis must be strictly positive, got ({lo}, {hi})"
                )
        elif "Logit" in scale:
            if not (0.0 < lo < 1.0 and 0.0 < hi < 1.0):
                raise ValueError(
                    f"{field} bounds on a logit axis must lie strictly in (0, 1), got ({lo}, {hi})"
                )


def _candidate_kind_matches(
    idx: int,
    expected_kind: str | None,
    ann_meta_by_idx: dict[int, dict[str, Any]] | None,
    text_indices: set[int] | None,
) -> bool:
    """Enforce strict kind compatibility between plain texts and arrowless annotations."""
    if expected_kind not in ("text", "annotate"):
        return True
    in_ann = bool(ann_meta_by_idx and idx in ann_meta_by_idx)
    in_txt = bool(text_indices and idx in text_indices)
    if expected_kind == "text":
        if in_ann:
            return False
        if text_indices is not None:
            return in_txt
        return True
    if in_txt:
        return False
    if ann_meta_by_idx is not None:
        return in_ann
    return True


def collect_annotation_slot_metadata(
    fig: Any,
    is_fig_ann: bool,
    ax_id: int | None,
    find_axes_fn: Any,
) -> tuple[dict[str, list[int]], dict[int, dict[str, Any]], set[int]]:
    """Collect per-slot gid map, arrowless annotation metadata, and plain-text proxy indices."""
    gid_map: dict[str, list[int]] = {}
    text_indices: set[int] = set()
    proxies: list[Any] = []
    if is_fig_ann:
        for pr in getattr(fig, "texts", ()):
            if getattr(pr, "_bind_kind", "figure") == "figure":
                proxies.append(pr)
        for ax_w in getattr(fig, "_axes", ()):
            for pr in getattr(ax_w, "texts", ()):
                if getattr(pr, "_bind_kind", None) == "figure":
                    proxies.append(pr)
    elif ax_id is not None:
        target_ax = find_axes_fn(fig, int(ax_id))
        if target_ax is not None:
            for pr in getattr(target_ax, "texts", ()):
                if getattr(pr, "_bind_kind", "axes") == "axes" and getattr(
                    pr, "_bind_axes_id", int(ax_id)
                ) == int(ax_id):
                    proxies.append(pr)
        for ax_w in getattr(fig, "_axes", ()):
            if ax_w is target_ax:
                continue
            for pr in getattr(ax_w, "texts", ()):
                if getattr(pr, "_bind_kind", "axes") == "axes" and getattr(
                    pr, "_bind_axes_id", None
                ) == int(ax_id):
                    proxies.append(pr)
        for pr in getattr(fig, "texts", ()):
            if getattr(pr, "_bind_kind", None) == "axes" and getattr(
                pr, "_bind_axes_id", None
            ) == int(ax_id):
                proxies.append(pr)
    for pr in proxies:
        pidx = getattr(pr, "_bind_ann_idx", None)
        if isinstance(pidx, int):
            text_indices.add(pidx)
            pgid = getattr(pr, "_gid", None)
            if isinstance(pgid, str) and pgid:
                idxs = gid_map.setdefault(pgid, [])
                if pidx not in idxs:
                    idxs.append(pidx)
    ax_ann_meta: dict[int, dict[str, Any]] = {}
    if not is_fig_ann and ax_id is not None:
        ann_meta_all = getattr(fig, "_editor_ann_meta", None)
        if isinstance(ann_meta_all, dict):
            raw_meta = ann_meta_all.get(int(ax_id), {})
            if isinstance(raw_meta, dict):
                ax_ann_meta = {
                    int(k): v for k, v in raw_meta.items() if isinstance(v, dict)
                }
        for idx_m, meta_m in ax_ann_meta.items():
            mgid = meta_m.get("gid")
            if isinstance(mgid, str) and mgid:
                idxs = gid_map.setdefault(mgid, [])
                if idx_m not in idxs:
                    idxs.append(idx_m)
    return (gid_map, ax_ann_meta, text_indices)


def match_candidate_identity(
    cand: object,
    match_info: dict[str, Any],
    *,
    is_arrow: bool = False,
    expected_kind: str | None = None,
    ann_meta: dict[str, Any] | None = None,
) -> bool:
    """Return ``True`` when a native spec artist matches a persisted sidecar identity."""
    if not isinstance(cand, dict):
        return False
    if is_arrow:
        arr = cand.get("Arrow") if "Arrow" in cand else cand
        if not isinstance(arr, dict):
            return False
        if "text" in match_info:
            cand_txt = str(arr.get("text") or arr.get("clip_text") or "")
            if cand_txt != str(match_info["text"]):
                return False
        xy = match_info.get("xy")
        if isinstance(xy, (list, tuple)) and len(xy) == 2:
            cx, cy = float(arr.get("x", 0.0)), float(arr.get("y", 0.0))
            if abs(cx - float(xy[0])) > 1e-4 or abs(cy - float(xy[1])) > 1e-4:
                return False
        return True

    if expected_kind == "text" and ann_meta is not None:
        return False
    if expected_kind == "annotate" and ann_meta is None:
        return False

    if "text" in match_info:
        if str(cand.get("text", "")) != str(match_info["text"]):
            return False

    # Arrowless annotate metadata: compare anchor xy against anchor xy,
    # coord_space against coord_space, and xytext/offset in its native space.
    if ann_meta is not None:
        m_cs = match_info.get("coord_space")
        if isinstance(m_cs, str) and m_cs and ann_meta.get("coord_space") != m_cs:
            return False
        m_xy = match_info.get("xy")
        if isinstance(m_xy, (list, tuple)) and len(m_xy) == 2:
            a_xy = ann_meta.get("xy")
            if not (isinstance(a_xy, (list, tuple)) and len(a_xy) == 2):
                return False
            if (
                abs(float(a_xy[0]) - float(m_xy[0])) > 1e-4
                or abs(float(a_xy[1]) - float(m_xy[1])) > 1e-4
            ):
                return False
        m_xyt = match_info.get("xytext")
        if isinstance(m_xyt, (list, tuple)) and len(m_xyt) == 2:
            a_xyt = ann_meta.get("xytext")
            if not (isinstance(a_xyt, (list, tuple)) and len(a_xyt) == 2):
                return False
            if (
                abs(float(a_xyt[0]) - float(m_xyt[0])) > 1e-4
                or abs(float(a_xyt[1]) - float(m_xyt[1])) > 1e-4
            ):
                return False
        if "x" in match_info and "y" in match_info:
            cx, cy = float(cand.get("x", 0.0)), float(cand.get("y", 0.0))
            if (
                abs(cx - float(match_info["x"])) > 1e-4
                or abs(cy - float(match_info["y"])) > 1e-4
            ):
                return False
        return True

    # Non-annotate candidate (plain ax.text) must never match an offset_points annotation
    if match_info.get("coord_space") == "offset_points":
        return False
    if "x" in match_info and "y" in match_info:
        cx, cy = float(cand.get("x", 0.0)), float(cand.get("y", 0.0))
        if (
            abs(cx - float(match_info["x"])) > 1e-4
            or abs(cy - float(match_info["y"])) > 1e-4
        ):
            return False
    elif (
        isinstance(match_info.get("xytext"), (list, tuple))
        and len(match_info["xytext"]) == 2
    ):
        cx, cy = float(cand.get("x", 0.0)), float(cand.get("y", 0.0))
        if (
            abs(cx - float(match_info["xytext"][0])) > 1e-4
            or abs(cy - float(match_info["xytext"][1])) > 1e-4
        ):
            return False
    elif isinstance(match_info.get("xy"), (list, tuple)) and len(match_info["xy"]) == 2:
        cx, cy = float(cand.get("x", 0.0)), float(cand.get("y", 0.0))
        if (
            abs(cx - float(match_info["xy"][0])) > 1e-4
            or abs(cy - float(match_info["xy"][1])) > 1e-4
        ):
            return False
    return True


def resolve_validated_slot(
    candidates: list[Any],
    hinted_idx: int | None,
    match_info: dict[str, Any] | None,
    *,
    is_arrow: bool = False,
    expected_kind: str | None = None,
    gid_to_indices: dict[str, list[int]] | None = None,
    ann_meta_by_idx: dict[int, dict[str, Any]] | None = None,
    text_indices: set[int] | None = None,
) -> tuple[int | None, str | None]:
    """Resolve and validate a target artist slot uniquely against persisted sidecar identity."""
    if match_info is not None and isinstance(match_info.get("custom_gid"), str):
        cgid = match_info["custom_gid"]
        if gid_to_indices and cgid in gid_to_indices:
            indices = [i for i in gid_to_indices[cgid] if 0 <= i < len(candidates)]
            if len(indices) == 1:
                if not _candidate_kind_matches(
                    indices[0], expected_kind, ann_meta_by_idx, text_indices
                ):
                    return (
                        None,
                        f"Custom gid {cgid!r} resolved to a different artist kind; skipped.",
                    )
                return (indices[0], None)
            if len(indices) > 1:
                return (
                    None,
                    f"Duplicate custom gid {cgid!r} matched {len(indices)} artists ambiguously; skipped.",
                )

    if match_info is None:
        if isinstance(hinted_idx, int) and 0 <= hinted_idx < len(candidates):
            if not _candidate_kind_matches(
                hinted_idx, expected_kind, ann_meta_by_idx, text_indices
            ):
                return (None, "Target artist slot kind mismatch; skipped.")
            return (hinted_idx, None)
        return (None, "Target artist index out of range; skipped.")

    # Never let hinted_idx bypass uniqueness: scan every candidate so identical
    # copies inserted at the old slot are always reported as ambiguous.
    matches = [
        idx
        for idx, cand in enumerate(candidates)
        if _candidate_kind_matches(idx, expected_kind, ann_meta_by_idx, text_indices)
        and match_candidate_identity(
            cand,
            match_info,
            is_arrow=is_arrow,
            expected_kind=expected_kind,
            ann_meta=ann_meta_by_idx.get(idx) if ann_meta_by_idx else None,
        )
    ]
    if len(matches) == 1:
        return (matches[0], None)
    if len(matches) == 0:
        return (
            None,
            "Persisted sidecar identity did not match any artist on replay; skipped.",
        )
    return (
        None,
        "Persisted sidecar identity matched multiple artists ambiguously; skipped.",
    )


def capture_proxy_defaults(fig: Any) -> None:
    """Record original inherited defaults on live ``_TextProxy`` instances before mutations."""
    proxies: list[Any] = list(getattr(fig, "texts", ()))
    for ax in getattr(fig, "_axes", ()):
        proxies.extend(getattr(ax, "texts", ()))
    for proxy in proxies:
        if not hasattr(proxy, "_editor_default_fontsize"):
            proxy._editor_default_fontsize = getattr(proxy, "_fontsize", 8.5)
        if not hasattr(proxy, "_editor_default_color"):
            proxy._editor_default_color = getattr(proxy, "_color", None)
        if not hasattr(proxy, "_editor_default_ha"):
            proxy._editor_default_ha = getattr(proxy, "_ha", "left")
        if not hasattr(proxy, "_editor_default_va"):
            proxy._editor_default_va = getattr(proxy, "_va", "center")


def sync_live_text_proxies(fig: Any) -> None:
    """Synchronize live Python ``ax.texts`` and ``fig.texts`` proxies from native spec."""
    capture_proxy_defaults(fig)
    spec_doc: dict[str, Any] = json.loads(fig.to_json())
    fig_anns = spec_doc.get("annotations") or []

    def _sync_list(proxies: Any, ax_anns: list[Any]) -> None:
        for proxy in proxies:
            ann_idx = getattr(proxy, "_bind_ann_idx", None)
            bind_kind = getattr(proxy, "_bind_kind", None)
            if not isinstance(ann_idx, int):
                continue
            src_list = fig_anns if bind_kind == "figure" else ax_anns
            if not (0 <= ann_idx < len(src_list)):
                continue
            ann = src_list[ann_idx]
            if not isinstance(ann, dict):
                continue
            if "text" in ann:
                proxy._text = str(ann["text"])
            if "x" in ann and "y" in ann:
                proxy._position = (float(ann["x"]), float(ann["y"]))
            proxy._fontsize = (
                float(ann["font_size"])
                if ann.get("font_size") is not None
                else getattr(proxy, "_editor_default_fontsize", 8.5)
            )
            proxy._ha = (
                str(ann["align"]).lower()
                if ann.get("align") is not None
                else getattr(proxy, "_editor_default_ha", "left")
            )
            proxy._va = (
                str(ann["valign"]).lower()
                if ann.get("valign") is not None
                else getattr(proxy, "_editor_default_va", "center")
            )
            if isinstance(ann.get("color"), dict):
                c = ann["color"]
                proxy._color = rgba_to_hex(
                    (
                        float(c.get("r", 0.0)),
                        float(c.get("g", 0.0)),
                        float(c.get("b", 0.0)),
                        float(c.get("a", 1.0)),
                    ),
                    include_alpha=(float(c.get("a", 1.0)) < 0.999),
                )
            else:
                proxy._color = getattr(proxy, "_editor_default_color", None)

    _sync_list(getattr(fig, "texts", ()), [])
    for ax in getattr(fig, "_axes", ()):
        ax_spec = _find_axes_spec(spec_doc, int(ax._id))
        ax_anns = (
            (ax_spec.get("annotations") or []) if isinstance(ax_spec, dict) else []
        )
        _sync_list(getattr(ax, "texts", ()), ax_anns)


def resolve_tweaks_against_spec(
    fig: Any,
    tweaks_map: dict[str, Any],
    resolve_id_fn: Any,
    find_axes_fn: Any,
) -> tuple[
    list[tuple[str, dict[str, Any], dict[str, Any], str | None, int | None]],
    list[dict[str, str]],
]:
    """Resolve every sidecar entry uniquely against the immutable pre-mutation figure spec."""
    pre_spec: dict[str, Any] = json.loads(fig.to_json())
    resolved_plan: list[
        tuple[str, dict[str, Any], dict[str, Any], str | None, int | None]
    ] = []
    claimed_slots: dict[tuple[str, int | None, int], list[str]] = {}
    skipped: list[dict[str, str]] = []

    for artist_id, entry in tweaks_map.items():
        aid_s = str(artist_id)
        if not isinstance(entry, dict):
            skipped.append({"artist_id": aid_s, "reason": "Malformed tweak entry"})
            continue
        changes = entry.get("changes")
        if not isinstance(changes, dict) or not changes:
            continue
        binding = (
            dict(entry["binding"]) if isinstance(entry.get("binding"), dict) else {}
        )
        match_fp = (
            dict(entry["match"]) if isinstance(entry.get("match"), dict) else None
        )
        parsed_kind, parsed_ax, parsed_idx = resolve_id_fn(aid_s)
        eff_kind = entry.get("kind") or binding.get("kind") or parsed_kind
        eff_ax_id = (
            binding.get("axes_id")
            if binding.get("axes_id") is not None
            else (
                entry.get("axes_id") if entry.get("axes_id") is not None else parsed_ax
            )
        )
        if not binding and parsed_kind is None:
            skipped.append(
                {
                    "artist_id": aid_s,
                    "reason": f"Ambiguous custom artist_id {aid_s!r} without persisted native binding; skipped.",
                }
            )
            continue

        slot_kind = binding.get("slot_kind")
        if eff_kind == "text":
            is_fig_ann = bool(
                binding.get(
                    "is_figure_ann",
                    slot_kind == "figure_annotation" or eff_ax_id is None,
                )
            )
            ann_list = (
                pre_spec.get("annotations")
                if is_fig_ann
                else (
                    (_find_axes_spec(pre_spec, int(eff_ax_id)) or {}).get("annotations")
                    if eff_ax_id is not None
                    else None
                )
            )
            if not isinstance(ann_list, list):
                skipped.append(
                    {"artist_id": aid_s, "reason": "Target text container not found."}
                )
                continue
            hint = (
                binding.get("ann_idx")
                if isinstance(binding.get("ann_idx"), int)
                else parsed_idx
            )
            gid_map, ax_ann_meta, txt_idxs = collect_annotation_slot_metadata(
                fig, is_fig_ann, eff_ax_id, find_axes_fn
            )
            res_idx, skip_msg = resolve_validated_slot(
                ann_list,
                hint,
                match_fp,
                expected_kind="text",
                gid_to_indices=gid_map,
                ann_meta_by_idx=ax_ann_meta,
                text_indices=txt_idxs,
            )
            if res_idx is None:
                skipped.append(
                    {
                        "artist_id": aid_s,
                        "reason": skip_msg or "Unmatched text target.",
                    }
                )
                continue
            binding["ann_idx"] = res_idx
            binding["is_figure_ann"] = is_fig_ann
            slot_ax: int | None = (
                None if (is_fig_ann or eff_ax_id is None) else int(eff_ax_id)
            )
            claimed_slots.setdefault(("ann", slot_ax, res_idx), []).append(aid_s)
        elif eff_kind == "annotate" and eff_ax_id is not None:
            ax_sp = _find_axes_spec(pre_spec, int(eff_ax_id)) or {}
            if slot_kind == "axes_annotation":
                anns = ax_sp.get("annotations") or []
                hint = (
                    binding.get("ann_idx")
                    if isinstance(binding.get("ann_idx"), int)
                    else parsed_idx
                )
                gid_map, ax_ann_meta, txt_idxs = collect_annotation_slot_metadata(
                    fig, False, eff_ax_id, find_axes_fn
                )
                res_idx, skip_msg = resolve_validated_slot(
                    anns,
                    hint,
                    match_fp,
                    expected_kind="annotate",
                    gid_to_indices=gid_map,
                    ann_meta_by_idx=ax_ann_meta,
                    text_indices=txt_idxs,
                )
                if res_idx is None:
                    skipped.append(
                        {
                            "artist_id": aid_s,
                            "reason": skip_msg or "Unmatched annotation target.",
                        }
                    )
                    continue
                binding["ann_idx"] = res_idx
                claimed_slots.setdefault(("ann", int(eff_ax_id), res_idx), []).append(
                    aid_s
                )
            else:
                patches = ax_sp.get("patches") or []
                hint = (
                    binding.get("patch_idx")
                    if isinstance(binding.get("patch_idx"), int)
                    else None
                )
                if hint is None and parsed_idx is not None:
                    arr_idxs = [
                        i
                        for i, p in enumerate(patches)
                        if isinstance(p, dict) and "Arrow" in p
                    ]
                    hint = (
                        arr_idxs[parsed_idx]
                        if 0 <= parsed_idx < len(arr_idxs)
                        else None
                    )
                arr_gids_raw = getattr(fig, "_editor_arrow_gids", None)
                arr_gid_map: dict[str, list[int]] = {}
                if isinstance(arr_gids_raw, dict):
                    for pidx_g, gstr in arr_gids_raw.get(int(eff_ax_id), ()):
                        arr_gid_map.setdefault(gstr, []).append(pidx_g)
                res_pidx, skip_msg = resolve_validated_slot(
                    patches,
                    hint,
                    match_fp,
                    is_arrow=True,
                    gid_to_indices=arr_gid_map,
                )
                if res_pidx is None:
                    skipped.append(
                        {
                            "artist_id": aid_s,
                            "reason": skip_msg or "Unmatched arrow target.",
                        }
                    )
                    continue
                binding["patch_idx"] = res_pidx
                claimed_slots.setdefault(
                    ("arrow", int(eff_ax_id), res_pidx), []
                ).append(aid_s)

        resolved_plan.append((aid_s, changes, binding, eff_kind, eff_ax_id))

    colliding = {
        aid_c
        for owners in claimed_slots.values()
        if len(owners) > 1
        for aid_c in owners
    }
    for aid_c in sorted(colliding):
        skipped.append(
            {
                "artist_id": aid_c,
                "reason": "Multiple tweak entries resolved to the same artist slot; skipped.",
            }
        )
    final_plan = [item for item in resolved_plan if item[0] not in colliding]
    return (final_plan, skipped)
