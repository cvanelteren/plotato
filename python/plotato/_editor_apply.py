"""Live in-place Figure mutation, validation, proxy sync, and tweaks-sidecar application."""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from ._editor_capture import TrackedArtist, edit_mode
from ._editor_geometry import (
    _data_to_svg_pt,
    _find_axes_layout,
    _svg_pt_to_data,
    ensure_tracked_artists_for_editor as ensure_tracked_artists_for_editor,
    serialize_editor_artists as serialize_editor_artists,
)
from ._editor_scales import (
    capture_proxy_defaults as capture_proxy_defaults,
    collect_annotation_slot_metadata,
    resolve_tweaks_against_spec,
    resolve_validated_slot,
    sync_live_text_proxies as sync_live_text_proxies,
    validate_limits_for_scale,
)
from ._spec_tree import find_axes_spec as _find_axes_spec
from .colors import parse_color_rgba

_LOGGER = logging.getLogger("plotato")

_LEGEND_LOC_TO_SPEC: dict[str, str] = {
    "ur": "UpperRight",
    "upper right": "UpperRight",
    "upper_right": "UpperRight",
    "best": "UpperRight",
    "ul": "UpperLeft",
    "upper left": "UpperLeft",
    "upper_left": "UpperLeft",
    "ll": "LowerLeft",
    "lower left": "LowerLeft",
    "lower_left": "LowerLeft",
    "lr": "LowerRight",
    "lower right": "LowerRight",
    "lower_right": "LowerRight",
    "uc": "UpperCenter",
    "upper center": "UpperCenter",
    "upper_center": "UpperCenter",
    "lc": "LowerCenter",
    "lower center": "LowerCenter",
    "lower_center": "LowerCenter",
    "cl": "CenterLeft",
    "center left": "CenterLeft",
    "center_left": "CenterLeft",
    "cr": "CenterRight",
    "center right": "CenterRight",
    "center_right": "CenterRight",
    "c": "Center",
    "center": "Center",
    "t": "OuterTop",
    "top": "OuterTop",
    "outer top": "OuterTop",
    "b": "OuterBottom",
    "bottom": "OuterBottom",
    "outer bottom": "OuterBottom",
    "l": "OuterLeft",
    "left": "OuterLeft",
    "outer left": "OuterLeft",
    "r": "OuterRight",
    "right": "OuterRight",
    "outer right": "OuterRight",
}

_HA_TO_SPEC: dict[str, str] = {
    "left": "Left",
    "l": "Left",
    "center": "Center",
    "c": "Center",
    "right": "Right",
    "r": "Right",
}

_VA_TO_SPEC: dict[str, str] = {
    "bottom": "Bottom",
    "b": "Bottom",
    "center": "Center",
    "c": "Center",
    "top": "Top",
    "t": "Top",
    "baseline": "Baseline",
}

_ARTIST_ID_RE = re.compile(
    r"^(?:ax(?P<ax>\d+)|(?P<fig>fig))_(?P<kind>[a-z]+)(?:_(?P<idx>\d+))?$"
)


def _hex_to_rgba_dict(color: str) -> dict[str, float]:
    """Parse any Plotato/CSS color string into a Rust RGBA JSON dict."""
    r, g, b, a = parse_color_rgba(str(color))
    return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}


def _find_axes_wrapper(fig: Any, axes_id: int | None) -> Any | None:
    """Locate the live ``Axes`` wrapper on ``fig`` matching ``axes_id``."""
    if axes_id is None:
        return None
    target = int(axes_id)
    for ax in getattr(fig, "_axes", ()):
        if int(getattr(ax, "_id", -1)) == target:
            return ax
    for ax in getattr(fig, "_added_axes", ()):
        if int(getattr(ax, "_id", -1)) == target:
            return ax
    for ax in getattr(fig, "_live_axes_wrappers", ()):
        if int(getattr(ax, "_id", -1)) == target:
            return ax
    return None


def _require_finite_float(val: object, field_name: str) -> float:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Field {field_name!r} must be a finite number, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Field {field_name!r} must be finite, got {val!r}")
    return fval


def _require_finite_pair(val: object, field_name: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"Field {field_name!r} must be a 2-element numeric pair")
    a = _require_finite_float(val[0], f"{field_name}[0]")
    b = _require_finite_float(val[1], f"{field_name}[1]")
    return [a, b]


def validate_changes(kind: str, changes: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize an incoming change mapping before mutating any live figure state.

    Raises
    ------
    ValueError
        If any field value is ``None``, non-finite, collapsed, or unrecognized.
    """
    if not isinstance(changes, dict) or not changes:
        raise ValueError("changes must be a non-empty dictionary")
    clean: dict[str, Any] = {}
    for k, v in changes.items():
        if k in ("x", "y"):
            clean[k] = _require_finite_float(v, k)
        elif k == "fontsize":
            fs = _require_finite_float(v, "fontsize")
            if fs <= 0.0:
                raise ValueError(f"fontsize must be positive, got {fs}")
            clean[k] = fs
        elif k in ("xy", "xytext"):
            clean[k] = _require_finite_pair(v, k)
        elif k in ("xlim", "ylim"):
            lo, hi = _require_finite_pair(v, k)
            if abs(hi - lo) <= 1e-12:
                raise ValueError(f"{k} bounds must not be collapsed: ({lo}, {hi})")
            clean[k] = [lo, hi]
        elif k == "color":
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"color must be a non-empty string, got {v!r}")
            parse_color_rgba(v.strip())
            clean[k] = v.strip()
        elif k == "ha":
            if not isinstance(v, str) or v.strip().lower() not in _HA_TO_SPEC:
                raise ValueError(f"Unsupported horizontal alignment {v!r}")
            clean[k] = v.strip().lower()
        elif k == "va":
            if not isinstance(v, str) or v.strip().lower() not in _VA_TO_SPEC:
                raise ValueError(f"Unsupported vertical alignment {v!r}")
            clean[k] = v.strip().lower()
        elif k == "loc":
            if not isinstance(v, str) or v.strip().lower() not in _LEGEND_LOC_TO_SPEC:
                raise ValueError(f"Unsupported legend location {v!r}")
            clean[k] = v.strip().lower()
        elif k in ("text", "title"):
            if v is None:
                raise ValueError(f"Field {k!r} cannot be None")
            clean[k] = str(v)
        else:
            raise ValueError(f"Unsupported editable field {k!r} for {kind!r}")
    return clean


def _resolve_target_from_id(
    artist_id: str,
) -> tuple[str | None, int | None, int | None]:
    """Parse a deterministic artist ID such as ``ax0_text_1`` into ``(kind, axes_id, idx)``."""
    m = _ARTIST_ID_RE.match(artist_id)
    if not m:
        return (None, None, None)
    ax_s = m.group("ax")
    idx_s = m.group("idx")
    return (
        m.group("kind"),
        int(ax_s) if ax_s is not None else None,
        int(idx_s) if idx_s is not None else None,
    )


def _offset_points_to_data_xytext(
    fig: Any, axes_id: int, xy_data: list[float], offset_pt: list[float]
) -> list[float] | None:
    """Convert ``textcoords='offset points'`` coordinates into axes data space for live arrow sync."""
    layout_doc: dict[str, Any] = json.loads(fig.layout_json())
    spec_doc: dict[str, Any] = json.loads(fig.to_json())
    ax_l = _find_axes_layout(layout_doc, axes_id)
    ax_spec = _find_axes_spec(spec_doc, axes_id)
    if not isinstance(ax_l, dict) or not isinstance(ax_spec, dict):
        return None
    pb = ax_l.get("plot_box")
    xb = ax_l.get("x_bounds")
    yb = ax_l.get("y_bounds")
    if not (isinstance(pb, dict) and isinstance(xb, list) and isinstance(yb, list)):
        return None
    cfg = ax_spec.get("config") or {}
    xs = cfg.get("xscale", "Linear")
    ys = cfg.get("yscale", "Linear")
    inv_x = bool(cfg.get("invert_x", False))
    inv_y = bool(cfg.get("invert_y", False))
    tx, ty = _data_to_svg_pt(
        float(xy_data[0]),
        float(xy_data[1]),
        coord_space="data",
        plot_box=pb,
        x_bounds=xb,
        y_bounds=yb,
        fig_w=float(layout_doc.get("figure_width_pt", 400.0)),
        fig_h=float(layout_doc.get("figure_height_pt", 300.0)),
        xscale=xs,
        yscale=ys,
        invert_x=inv_x,
        invert_y=inv_y,
    )
    res = _svg_pt_to_data(
        tx + float(offset_pt[0]),
        ty - float(offset_pt[1]),
        plot_box=pb,
        x_bounds=xb,
        y_bounds=yb,
        xscale=xs,
        yscale=ys,
        invert_x=inv_x,
        invert_y=inv_y,
    )
    return [res[0], res[1]] if res is not None else None


def apply_artist_changes_to_figure(
    fig: Any,
    artist_id: str,
    changes: dict[str, Any],
    *,
    kind: str | None = None,
    axes_id: int | None = None,
    binding_override: dict[str, Any] | None = None,
    match_override: dict[str, Any] | None = None,
    ignore_tracked_lookup: bool = False,
) -> bool:
    """Validate and apply a dictionary of edited properties to ``fig`` in place.

    Parameters
    ----------
    fig : Figure
        Target figure instance to mutate in place.
    artist_id : str
        Identifier of the tracked (or deterministic) artist.
    changes : dict of str to Any
        Editable property updates (e.g. ``text``, ``x``, ``y``, ``xytext``,
        ``fontsize``, ``color``, ``ha``, ``va``, ``xlim``, ``ylim``, ``loc``).
    kind : str, optional
        Fallback artist kind when ``artist_id`` is not in ``fig._tracked_artists``.
    axes_id : int, optional
        Fallback axes ID when ``artist_id`` is not in ``fig._tracked_artists``.
    binding_override : dict, optional
        Persisted native slot binding from a ``*.tweaks.json`` sidecar entry.

    Returns
    -------
    bool
        ``True`` if at least one property was applied to ``fig``.
    """
    if not changes:
        return False
    tracked = getattr(fig, "_tracked_artists_store", None)
    rec: TrackedArtist | None = (
        None
        if ignore_tracked_lookup
        else (tracked.get(artist_id) if isinstance(tracked, dict) else None)
    )
    parsed_kind, parsed_ax, parsed_idx = _resolve_target_from_id(artist_id)
    eff_kind = rec.kind if rec is not None else (kind or parsed_kind)
    if eff_kind is None:
        return False
    validated = validate_changes(eff_kind, changes)

    binding: dict[str, Any] = (
        dict(rec.binding)
        if rec is not None
        else (dict(binding_override) if isinstance(binding_override, dict) else {})
    )
    eff_ax_id = (
        rec.axes_id
        if rec is not None
        else (
            binding.get("axes_id")
            if binding.get("axes_id") is not None
            else (axes_id if axes_id is not None else parsed_ax)
        )
    )
    slot_kind = binding.get("slot_kind")

    with edit_mode(False):
        capture_proxy_defaults(fig)
        if (
            eff_kind in ("xlim", "ylim")
            and eff_ax_id is not None
            and eff_kind in validated
        ):
            lo, hi = float(validated[eff_kind][0]), float(validated[eff_kind][1])
            ax_sp = _find_axes_spec(json.loads(fig.to_json()), int(eff_ax_id)) or {}
            sc_key = "xscale" if eff_kind == "xlim" else "yscale"
            validate_limits_for_scale(
                lo, hi, (ax_sp.get("config") or {}).get(sc_key), eff_kind
            )
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is not None:
                (ax.set_xlim if eff_kind == "xlim" else ax.set_ylim)(lo, hi)
                if rec is not None:
                    rec.props[eff_kind] = [lo, hi]
                return True
            return False

        if eff_kind == "title" and eff_ax_id is not None:
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is None:
                return False
            cur_text = validated.get(
                "text", (rec.props.get("text") if rec else None) or ax.get_title()
            )
            kw: dict[str, Any] = {}
            if "fontsize" in validated:
                kw["fontsize"] = float(validated["fontsize"])
            if "color" in validated:
                kw["color"] = str(validated["color"])
            ax.set_title(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(validated)
            return True

        if eff_kind == "xlabel" and eff_ax_id is not None:
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is None:
                return False
            cur_text = validated.get(
                "text", (rec.props.get("text") if rec else None) or ax.get_xlabel()
            )
            kw = {}
            if "fontsize" in validated:
                kw["fontsize"] = float(validated["fontsize"])
            if "color" in validated:
                kw["color"] = str(validated["color"])
            if "x" in validated:
                kw["x"] = float(validated["x"])
            ax.set_xlabel(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(validated)
            return True

        if eff_kind == "ylabel" and eff_ax_id is not None:
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is None:
                return False
            cur_text = validated.get(
                "text", (rec.props.get("text") if rec else None) or ax.get_ylabel()
            )
            kw = {}
            if "fontsize" in validated:
                kw["fontsize"] = float(validated["fontsize"])
            if "color" in validated:
                kw["color"] = str(validated["color"])
            if "y" in validated:
                kw["y"] = float(validated["y"])
            ax.set_ylabel(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(validated)
            return True

        if eff_kind == "suptitle":
            spec_doc = json.loads(fig.to_json())
            cur_text = validated.get(
                "text",
                (rec.props.get("text") if rec else None)
                or spec_doc.get("suptitle")
                or "",
            )
            kw = {}
            for fk in ("fontsize", "color", "x", "y", "ha", "va"):
                if fk in validated:
                    kw[fk] = validated[fk]
            fig.suptitle(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(validated)
            return True

        spec_doc = json.loads(fig.to_json())
        mutated = False

        if eff_kind == "text":
            is_fig_ann = bool(
                binding.get(
                    "is_figure_ann",
                    slot_kind == "figure_annotation" or eff_ax_id is None,
                )
            )
            ann_idx = binding.get("ann_idx")
            if ann_idx is None and binding_override is None and rec is None:
                ann_idx = parsed_idx
            ann_list = (
                spec_doc.get("annotations")
                if is_fig_ann
                else (
                    (_find_axes_spec(spec_doc, int(eff_ax_id)) or {}).get("annotations")
                    if eff_ax_id is not None
                    else None
                )
            )
            if isinstance(ann_list, list):
                gid_map, ax_ann_meta, txt_idxs = collect_annotation_slot_metadata(
                    fig, is_fig_ann, eff_ax_id, _find_axes_wrapper
                )
                eff_match = (
                    match_override if (rec is None or ignore_tracked_lookup) else None
                )
                res_idx, skip_msg = resolve_validated_slot(
                    ann_list,
                    ann_idx if isinstance(ann_idx, int) else None,
                    eff_match,
                    is_figure_ann=is_fig_ann,
                    expected_kind="text",
                    gid_to_indices=gid_map,
                    ann_meta_by_idx=ax_ann_meta,
                    text_indices=txt_idxs,
                )
                if res_idx is None:
                    if skip_msg and eff_match is not None:
                        raise ValueError(skip_msg)
                else:
                    ann = ann_list[res_idx]
                    if "text" in validated:
                        ann["text"] = str(validated["text"])
                    if "x" in validated:
                        ann["x"] = float(validated["x"])
                    if "y" in validated:
                        ann["y"] = float(validated["y"])
                    if "fontsize" in validated:
                        ann["font_size"] = float(validated["fontsize"])
                    if "color" in validated:
                        ann["color"] = _hex_to_rgba_dict(str(validated["color"]))
                    if "ha" in validated:
                        ann["align"] = _HA_TO_SPEC[validated["ha"]]
                    if "va" in validated:
                        ann["valign"] = _VA_TO_SPEC[validated["va"]]
                    mutated = True

        elif eff_kind == "annotate" and eff_ax_id is not None:
            ax_spec = _find_axes_spec(spec_doc, int(eff_ax_id))
            if ax_spec is not None:
                eff_match = (
                    match_override if (rec is None or ignore_tracked_lookup) else None
                )
                patches = ax_spec.get("patches") or []
                patch_idx = binding.get("patch_idx")
                if (
                    patch_idx is None
                    and slot_kind != "axes_annotation"
                    and binding_override is None
                    and rec is None
                    and parsed_idx is not None
                ):
                    arrow_indices = [
                        i
                        for i, p in enumerate(patches)
                        if isinstance(p, dict) and "Arrow" in p
                    ]
                    if 0 <= parsed_idx < len(arrow_indices):
                        patch_idx = arrow_indices[parsed_idx]
                if slot_kind != "axes_annotation":
                    arr_gids_raw = getattr(fig, "_editor_arrow_gids", None)
                    arr_gid_map: dict[str, list[int]] = {}
                    if isinstance(arr_gids_raw, dict):
                        for pidx_g, gstr in arr_gids_raw.get(int(eff_ax_id), ()):
                            arr_gid_map.setdefault(gstr, []).append(pidx_g)
                    arr_meta_all = getattr(fig, "_editor_arrow_meta", None)
                    ax_arr_meta = (
                        arr_meta_all.get(int(eff_ax_id), {})
                        if isinstance(arr_meta_all, dict)
                        else {}
                    )
                    res_pidx, skip_p = resolve_validated_slot(
                        patches,
                        patch_idx if isinstance(patch_idx, int) else None,
                        eff_match,
                        is_arrow=True,
                        gid_to_indices=arr_gid_map,
                        ann_meta_by_idx=ax_arr_meta if ax_arr_meta else None,
                    )
                    if res_pidx is None and skip_p and eff_match is not None:
                        raise ValueError(skip_p)
                    patch_idx = res_pidx

                cs = str(
                    (rec.props.get("coord_space") if rec else None)
                    or binding.get("coord_space")
                    or (match_override.get("coord_space") if match_override else None)
                    or "data"
                )
                eff_xytext_data: list[float] | None = None
                if "xytext" in validated:
                    if cs == "offset_points":
                        xy_anchor = (
                            (
                                list(rec.props["xy"])
                                if rec and rec.props.get("xy")
                                else None
                            )
                            or (
                                list(binding["xy"])
                                if isinstance(binding.get("xy"), (list, tuple))
                                else None
                            )
                            or (
                                list(match_override["xy"])
                                if match_override
                                and isinstance(match_override.get("xy"), (list, tuple))
                                else None
                            )
                        )
                        if (
                            xy_anchor is None
                            and isinstance(patch_idx, int)
                            and 0 <= patch_idx < len(patches)
                            and isinstance(patches[patch_idx], dict)
                            and "Arrow" in patches[patch_idx]
                        ):
                            arr0 = patches[patch_idx]["Arrow"]
                            xy_anchor = [
                                float(arr0.get("x", 0.0)),
                                float(arr0.get("y", 0.0)),
                            ]
                        eff_xytext_data = (
                            _offset_points_to_data_xytext(
                                fig, int(eff_ax_id), xy_anchor, validated["xytext"]
                            )
                            if xy_anchor is not None
                            else list(validated["xytext"])
                        )
                    else:
                        eff_xytext_data = list(validated["xytext"])

                if isinstance(patch_idx, int) and 0 <= patch_idx < len(patches):
                    p_item = patches[patch_idx]
                    if isinstance(p_item, dict) and "Arrow" in p_item:
                        arr = p_item["Arrow"]
                        if "text" in validated:
                            if (
                                arr.get("text") is not None
                                or arr.get("clip_text") is None
                            ):
                                arr["text"] = str(validated["text"])
                            else:
                                arr["clip_text"] = str(validated["text"])
                        if eff_xytext_data is not None:
                            arr["xytext"] = [
                                float(eff_xytext_data[0]),
                                float(eff_xytext_data[1]),
                            ]
                        if "xy" in validated:
                            arr["x"] = float(validated["xy"][0])
                            arr["y"] = float(validated["xy"][1])
                        if "fontsize" in validated:
                            arr["font_size"] = float(validated["fontsize"])
                        if "color" in validated:
                            arr["color"] = _hex_to_rgba_dict(str(validated["color"]))
                        if "ha" in validated:
                            arr["clip_ha"] = _HA_TO_SPEC[validated["ha"]]
                        if "va" in validated:
                            arr["clip_va"] = _VA_TO_SPEC[validated["va"]]
                        mutated = True

                ann_idx = binding.get("ann_idx")
                anns = ax_spec.get("annotations") or []
                if slot_kind == "axes_annotation" and isinstance(anns, list):
                    gid_map, ax_ann_meta, txt_idxs = collect_annotation_slot_metadata(
                        fig, False, eff_ax_id, _find_axes_wrapper
                    )
                    res_aidx, skip_a = resolve_validated_slot(
                        anns,
                        ann_idx if isinstance(ann_idx, int) else None,
                        eff_match,
                        expected_kind="annotate",
                        gid_to_indices=gid_map,
                        ann_meta_by_idx=ax_ann_meta,
                        text_indices=txt_idxs,
                    )
                    if res_aidx is None and skip_a and eff_match is not None:
                        raise ValueError(skip_a)
                    ann_idx = res_aidx
                if isinstance(ann_idx, int) and 0 <= ann_idx < len(anns):
                    ann = anns[ann_idx]
                    if "text" in validated:
                        ann["text"] = str(validated["text"])
                    if eff_xytext_data is not None:
                        ann["x"] = float(eff_xytext_data[0])
                        ann["y"] = float(eff_xytext_data[1])
                    if "fontsize" in validated:
                        ann["font_size"] = float(validated["fontsize"])
                    if "color" in validated:
                        ann["color"] = _hex_to_rgba_dict(str(validated["color"]))
                    if "ha" in validated:
                        ann["align"] = _HA_TO_SPEC[validated["ha"]]
                    if "va" in validated:
                        ann["valign"] = _VA_TO_SPEC[validated["va"]]
                    mutated = True

        elif eff_kind == "legend":
            guides = spec_doc.get("guides") or []
            target_leg_id = binding.get("legend_id")
            guide_idx = binding.get("guide_idx")
            chosen = None
            for idx_g, g in enumerate(guides):
                if not isinstance(g, dict) or "Legend" not in g:
                    continue
                leg = g["Legend"]
                if target_leg_id is not None and leg.get("id") == target_leg_id:
                    chosen = leg
                    break
                if guide_idx is not None and idx_g == guide_idx:
                    chosen = leg
                    break
                if target_leg_id is None and guide_idx is None:
                    tgt = leg.get("target")
                    if isinstance(tgt, dict) and tgt.get("Axes") == eff_ax_id:
                        chosen = leg
                        break
            if chosen is not None:
                if "loc" in validated:
                    chosen["loc"] = _LEGEND_LOC_TO_SPEC[validated["loc"]]
                    chosen["bbox_to_anchor"] = None
                if "title" in validated:
                    raw_t = validated["title"]
                    chosen["title"] = str(raw_t) if raw_t else None
                if "fontsize" in validated:
                    chosen["fontsize"] = float(validated["fontsize"])
                mutated = True

        if mutated:
            fig._restore_spec_json(json.dumps(spec_doc))
            sync_live_text_proxies(fig)
            if rec is not None:
                rec.props.update(validated)
            return True
    return False


def apply_tweaks(fig: Any, path: str | Path) -> int:
    """Load a ``*.tweaks.json`` sidecar file and apply all validated tweaks to ``fig``.

    Uses persisted native slot bindings when present so custom ``gid`` artists,
    arrowless annotations, and mixed text/annotation lists replay unambiguously
    even when edit capture is inactive. Skipped or ambiguous entries are
    recorded on ``fig._last_tweaks_skipped``.

    Parameters
    ----------
    fig : Figure
        Target figure instance to update in place.
    path : str or Path
        Filesystem path to a ``*.tweaks.json`` sidecar file created by the
        interactive editor.

    Returns
    -------
    int
        Number of artist tweak records successfully applied to ``fig``.

    Examples
    --------
    >>> import tempfile, json
    >>> from pathlib import Path
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> ax.plot([0.0, 1.0], [0.0, 1.0])
    >>> ax.text(0.5, 0.5, "Old")
    >>> with tempfile.TemporaryDirectory() as td:
    ...     p = Path(td) / "demo.tweaks.json"
    ...     _ = p.write_text(json.dumps({"version": 1, "tweaks": {"ax0_text_0": {"kind": "text", "axes_id": 0, "changes": {"text": "New"}}}}), encoding="utf-8")
    ...     count = plt.apply_tweaks(fig, p)
    >>> assert count == 1
    """
    sidecar_path = Path(path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Tweaks sidecar file not found: {sidecar_path}")
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    tweaks_map = payload.get("tweaks") if isinstance(payload, dict) else None
    if not isinstance(tweaks_map, dict):
        raise ValueError(f"Invalid tweaks sidecar format in {sidecar_path}")

    resolved_plan, skipped = resolve_tweaks_against_spec(
        fig, tweaks_map, _resolve_target_from_id, _find_axes_wrapper
    )
    for item in skipped:
        _LOGGER.warning("Skipping tweak for %s: %s", item["artist_id"], item["reason"])

    tracked = getattr(fig, "_tracked_artists_store", None)
    applied = 0
    for aid_s, changes, binding, eff_kind, eff_ax_id in resolved_plan:
        try:
            ok = apply_artist_changes_to_figure(
                fig,
                aid_s,
                changes,
                kind=eff_kind,
                axes_id=eff_ax_id,
                binding_override=binding,
                match_override=None,
                ignore_tracked_lookup=True,
            )
        except ValueError as exc:
            _LOGGER.warning("Skipping tweak for %s: %s", aid_s, exc)
            skipped.append({"artist_id": aid_s, "reason": str(exc)})
            continue
        if ok:
            applied += 1
            if isinstance(tracked, dict):
                for rec in tracked.values():
                    if rec.kind != eff_kind or rec.axes_id != eff_ax_id:
                        continue
                    rb = rec.binding
                    same_slot = (
                        (
                            eff_kind == "text"
                            and rb.get("ann_idx") == binding.get("ann_idx")
                            and bool(rb.get("is_figure_ann"))
                            == bool(binding.get("is_figure_ann"))
                        )
                        or (
                            eff_kind == "annotate"
                            and binding.get("slot_kind") == "axes_annotation"
                            and rb.get("slot_kind") == "axes_annotation"
                            and rb.get("ann_idx") == binding.get("ann_idx")
                        )
                        or (
                            eff_kind == "annotate"
                            and binding.get("slot_kind") != "axes_annotation"
                            and rb.get("patch_idx") is not None
                            and rb.get("patch_idx") == binding.get("patch_idx")
                        )
                        or (
                            eff_kind
                            in ("title", "xlabel", "ylabel", "xlim", "ylim", "suptitle")
                        )
                        or (
                            eff_kind == "legend"
                            and (
                                (
                                    rb.get("legend_id") is not None
                                    and rb.get("legend_id") == binding.get("legend_id")
                                )
                                or rb.get("guide_idx") == binding.get("guide_idx")
                            )
                        )
                    )
                    if same_slot:
                        rb["sidecar_key"] = aid_s
                        rec.props.update(changes)
                        break
        else:
            skipped.append(
                {
                    "artist_id": aid_s,
                    "reason": "Target artist binding not found on figure.",
                }
            )
    setattr(fig, "_last_tweaks_skipped", skipped)
    return applied
