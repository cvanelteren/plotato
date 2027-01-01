"""Live in-place Figure mutation, geometry synthesis, and tweaks-sidecar application."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ._editor_capture import TrackedArtist, edit_mode
from ._editor_geometry import (
    ensure_tracked_artists_for_editor as ensure_tracked_artists_for_editor,
    serialize_editor_artists as serialize_editor_artists,
)
from ._spec_tree import find_axes_spec as _find_axes_spec
from .colors import parse_color_rgba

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

_ARTIST_ID_RE = re.compile(r"^(?:ax(?P<ax>\d+)|(?P<fig>fig))_(?P<kind>[a-z]+)(?:_(?P<idx>\d+))?$")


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



def _resolve_target_from_id(artist_id: str) -> tuple[str | None, int | None, int | None]:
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


def apply_artist_changes_to_figure(
    fig: Any,
    artist_id: str,
    changes: dict[str, Any],
    *,
    kind: str | None = None,
    axes_id: int | None = None,
) -> bool:
    """Apply a dictionary of edited properties to ``fig`` in place.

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

    Returns
    -------
    bool
        ``True`` if at least one property was applied to ``fig``.
    """
    if not changes:
        return False
    tracked = getattr(fig, "_tracked_artists", None)
    rec: TrackedArtist | None = (
        tracked.get(artist_id) if isinstance(tracked, dict) else None
    )
    parsed_kind, parsed_ax, parsed_idx = _resolve_target_from_id(artist_id)
    eff_kind = rec.kind if rec is not None else (kind or parsed_kind)
    eff_ax_id = rec.axes_id if rec is not None else (axes_id if axes_id is not None else parsed_ax)
    binding = rec.binding if rec is not None else {}

    with edit_mode(False):
        if eff_kind == "xlim" and eff_ax_id is not None and "xlim" in changes:
            lo, hi = float(changes["xlim"][0]), float(changes["xlim"][1])
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is not None:
                ax.set_xlim(lo, hi)
                if rec is not None:
                    rec.props["xlim"] = [lo, hi]
                return True
            return False

        if eff_kind == "ylim" and eff_ax_id is not None and "ylim" in changes:
            lo, hi = float(changes["ylim"][0]), float(changes["ylim"][1])
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is not None:
                ax.set_ylim(lo, hi)
                if rec is not None:
                    rec.props["ylim"] = [lo, hi]
                return True
            return False

        if eff_kind == "title" and eff_ax_id is not None:
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is None:
                return False
            cur_text = changes.get("text", (rec.props.get("text") if rec else None) or ax.get_title())
            kw: dict[str, Any] = {}
            if "fontsize" in changes and changes["fontsize"] is not None:
                kw["fontsize"] = float(changes["fontsize"])
            if "color" in changes and changes["color"] is not None:
                kw["color"] = str(changes["color"])
            ax.set_title(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(changes)
            return True

        if eff_kind == "xlabel" and eff_ax_id is not None:
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is None:
                return False
            cur_text = changes.get("text", (rec.props.get("text") if rec else None) or ax.get_xlabel())
            kw = {}
            if "fontsize" in changes and changes["fontsize"] is not None:
                kw["fontsize"] = float(changes["fontsize"])
            if "color" in changes and changes["color"] is not None:
                kw["color"] = str(changes["color"])
            if "x" in changes and changes["x"] is not None:
                kw["x"] = float(changes["x"])
            ax.set_xlabel(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(changes)
            return True

        if eff_kind == "ylabel" and eff_ax_id is not None:
            ax = _find_axes_wrapper(fig, eff_ax_id)
            if ax is None:
                return False
            cur_text = changes.get("text", (rec.props.get("text") if rec else None) or ax.get_ylabel())
            kw = {}
            if "fontsize" in changes and changes["fontsize"] is not None:
                kw["fontsize"] = float(changes["fontsize"])
            if "color" in changes and changes["color"] is not None:
                kw["color"] = str(changes["color"])
            if "y" in changes and changes["y"] is not None:
                kw["y"] = float(changes["y"])
            ax.set_ylabel(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(changes)
            return True

        if eff_kind == "suptitle":
            spec_doc = json.loads(fig.to_json())
            cur_text = changes.get(
                "text",
                (rec.props.get("text") if rec else None) or spec_doc.get("suptitle") or "",
            )
            kw = {}
            if "fontsize" in changes and changes["fontsize"] is not None:
                kw["fontsize"] = float(changes["fontsize"])
            if "color" in changes and changes["color"] is not None:
                kw["color"] = str(changes["color"])
            if "x" in changes and changes["x"] is not None:
                kw["x"] = float(changes["x"])
            if "y" in changes and changes["y"] is not None:
                kw["y"] = float(changes["y"])
            if "ha" in changes and changes["ha"] is not None:
                kw["ha"] = str(changes["ha"])
            if "va" in changes and changes["va"] is not None:
                kw["va"] = str(changes["va"])
            fig.suptitle(str(cur_text), **kw)
            if rec is not None:
                rec.props.update(changes)
            return True

        # Spec-level mutations (text, annotate, legend, patch)
        spec_doc = json.loads(fig.to_json())
        mutated = False

        if eff_kind == "text":
            is_fig_ann = bool(binding.get("is_figure_ann", eff_ax_id is None))
            ann_idx = binding.get("ann_idx", parsed_idx)
            ann_list = (
                spec_doc.get("annotations")
                if is_fig_ann
                else ((_find_axes_spec(spec_doc, int(eff_ax_id)) or {}).get("annotations") if eff_ax_id is not None else None)
            )
            if isinstance(ann_list, list) and isinstance(ann_idx, int) and 0 <= ann_idx < len(ann_list):
                ann = ann_list[ann_idx]
                if "text" in changes and changes["text"] is not None:
                    ann["text"] = str(changes["text"])
                if "x" in changes and changes["x"] is not None:
                    ann["x"] = float(changes["x"])
                if "y" in changes and changes["y"] is not None:
                    ann["y"] = float(changes["y"])
                if "fontsize" in changes and changes["fontsize"] is not None:
                    ann["font_size"] = float(changes["fontsize"])
                if "color" in changes and changes["color"] is not None:
                    ann["color"] = _hex_to_rgba_dict(str(changes["color"]))
                if "ha" in changes and changes["ha"] is not None:
                    ann["align"] = _HA_TO_SPEC.get(str(changes["ha"]).strip().lower(), "Left")
                if "va" in changes and changes["va"] is not None:
                    ann["valign"] = _VA_TO_SPEC.get(str(changes["va"]).strip().lower(), "Center")
                mutated = True

        elif eff_kind == "annotate" and eff_ax_id is not None:
            ax_spec = _find_axes_spec(spec_doc, int(eff_ax_id))
            if ax_spec is not None:
                patch_idx = binding.get("patch_idx")
                patches = ax_spec.get("patches") or []
                if patch_idx is None and parsed_idx is not None:
                    arrow_indices = [i for i, p in enumerate(patches) if isinstance(p, dict) and "Arrow" in p]
                    if 0 <= parsed_idx < len(arrow_indices):
                        patch_idx = arrow_indices[parsed_idx]
                if isinstance(patch_idx, int) and 0 <= patch_idx < len(patches):
                    p_item = patches[patch_idx]
                    if isinstance(p_item, dict) and "Arrow" in p_item:
                        arr = p_item["Arrow"]
                        if "text" in changes and changes["text"] is not None:
                            if arr.get("text") is not None or arr.get("clip_text") is None:
                                arr["text"] = str(changes["text"])
                            else:
                                arr["clip_text"] = str(changes["text"])
                        if "xytext" in changes and changes["xytext"] is not None:
                            arr["xytext"] = [float(changes["xytext"][0]), float(changes["xytext"][1])]
                        if "xy" in changes and changes["xy"] is not None:
                            arr["x"] = float(changes["xy"][0])
                            arr["y"] = float(changes["xy"][1])
                        if "fontsize" in changes and changes["fontsize"] is not None:
                            arr["font_size"] = float(changes["fontsize"])
                        if "color" in changes and changes["color"] is not None:
                            arr["color"] = _hex_to_rgba_dict(str(changes["color"]))
                        if "ha" in changes and changes["ha"] is not None:
                            arr["clip_ha"] = str(changes["ha"]).strip().lower()
                        if "va" in changes and changes["va"] is not None:
                            arr["clip_va"] = str(changes["va"]).strip().lower()
                        mutated = True

                ann_idx = binding.get("ann_idx")
                anns = ax_spec.get("annotations") or []
                if isinstance(ann_idx, int) and 0 <= ann_idx < len(anns):
                    ann = anns[ann_idx]
                    if "text" in changes and changes["text"] is not None:
                        ann["text"] = str(changes["text"])
                    if "xytext" in changes and changes["xytext"] is not None:
                        ann["x"] = float(changes["xytext"][0])
                        ann["y"] = float(changes["xytext"][1])
                    if "fontsize" in changes and changes["fontsize"] is not None:
                        ann["font_size"] = float(changes["fontsize"])
                    if "color" in changes and changes["color"] is not None:
                        ann["color"] = _hex_to_rgba_dict(str(changes["color"]))
                    if "ha" in changes and changes["ha"] is not None:
                        ann["align"] = _HA_TO_SPEC.get(str(changes["ha"]).strip().lower(), "Left")
                    if "va" in changes and changes["va"] is not None:
                        ann["valign"] = _VA_TO_SPEC.get(str(changes["va"]).strip().lower(), "Center")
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
                if "loc" in changes and changes["loc"] is not None:
                    loc_key = str(changes["loc"]).strip().lower()
                    if loc_key in _LEGEND_LOC_TO_SPEC:
                        chosen["loc"] = _LEGEND_LOC_TO_SPEC[loc_key]
                        chosen["bbox_to_anchor"] = None
                if "title" in changes:
                    raw_t = changes["title"]
                    chosen["title"] = str(raw_t) if raw_t else None
                if "fontsize" in changes and changes["fontsize"] is not None:
                    chosen["fontsize"] = float(changes["fontsize"])
                mutated = True

        if mutated:
            fig._restore_spec_json(json.dumps(spec_doc))
            if rec is not None:
                rec.props.update(changes)
            return True
    return False


def apply_tweaks(fig: Any, path: str | Path) -> int:
    """Load a ``*.tweaks.json`` sidecar file and apply all recorded tweaks to ``fig``.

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
    """
    sidecar_path = Path(path)
    if not sidecar_path.is_file():
        raise FileNotFoundError(f"Tweaks sidecar file not found: {sidecar_path}")
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    tweaks_map = payload.get("tweaks") if isinstance(payload, dict) else None
    if not isinstance(tweaks_map, dict):
        raise ValueError(f"Invalid tweaks sidecar format in {sidecar_path}")
    applied = 0
    for artist_id, entry in tweaks_map.items():
        if not isinstance(entry, dict):
            continue
        changes = entry.get("changes")
        if not isinstance(changes, dict) or not changes:
            continue
        ok = apply_artist_changes_to_figure(
            fig,
            str(artist_id),
            changes,
            kind=entry.get("kind"),
            axes_id=entry.get("axes_id"),
        )
        if ok:
            applied += 1
    return applied
