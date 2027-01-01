"""Geometry projection and untracked-artist synthesis for Plotato's live editor."""

from __future__ import annotations

import json
from typing import Any

from ._editor_capture import TrackedArtist, _ensure_tracking_containers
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

def _rgba_dict_to_hex(color_obj: Any) -> str | None:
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



def _find_axes_layout(layout_doc: dict[str, Any], axes_id: int) -> dict[str, Any] | None:
    """Find the layout dict for ``axes_id`` inside ``layout_json()``."""
    for ax_l in layout_doc.get("axes") or ():
        if isinstance(ax_l, dict) and int(ax_l.get("axes_id", -1)) == int(axes_id):
            return ax_l
    return None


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
) -> tuple[float, float]:
    """Project an artist coordinate into SVG point coordinates."""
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
        u = (float(x) - x0) / (x1 - x0) if abs(x1 - x0) > 1e-12 else 0.5
        v = (float(y) - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.5
        return (bx + u * bw, by + (1.0 - v) * bh)
    return (bx + 0.5 * bw, by + 0.5 * bh)


def ensure_tracked_artists_for_editor(fig: Any) -> dict[str, TrackedArtist]:
    """Populate any missing tracked artists from ``fig.to_json()`` so all visible items are editable.

    Existing provenance-tracked entries captured during ``edit_mode()`` or
    ``PLOTATO_EDIT=1`` are preserved untouched; untracked elements are synthesized
    with ``provenance=None`` (routed cleanly to ``*.tweaks.json``).

    Parameters
    ----------
    fig : Figure
        Target figure instance.

    Returns
    -------
    dict of str to TrackedArtist
        Complete mapping of editable artists on ``fig``.
    """
    tracked, _ = _ensure_tracking_containers(fig)
    spec_doc = json.loads(fig.to_json())
    layout_doc = json.loads(fig.layout_json())

    # Suptitle
    if spec_doc.get("suptitle") and "fig_suptitle" not in tracked:
        sup_l = layout_doc.get("suptitle") or {}
        tracked["fig_suptitle"] = TrackedArtist(
            artist_id="fig_suptitle",
            kind="suptitle",
            axes_id=None,
            call_method="suptitle",
            provenance=None,
            props={
                "text": str(spec_doc["suptitle"]),
                "fontsize": float(sup_l.get("font_size", 10.8)),
                "color": _rgba_dict_to_hex(sup_l.get("color")) or "#000000",
                "ha": str(sup_l.get("align", "Center")).lower(),
                "x": 0.5,
                "y": 0.96,
            },
            binding={},
        )

    # Axes-level items
    for ax_spec in spec_doc.get("axes") or ():
        if not isinstance(ax_spec, dict) or "id" not in ax_spec:
            continue
        aid = int(ax_spec["id"])
        cfg = ax_spec.get("config") or {}
        ax_l = _find_axes_layout(layout_doc, aid) or {}

        if cfg.get("title") and f"ax{aid}_title" not in tracked:
            t_l = ax_l.get("title") or {}
            tracked[f"ax{aid}_title"] = TrackedArtist(
                artist_id=f"ax{aid}_title",
                kind="title",
                axes_id=aid,
                call_method="set_title",
                provenance=None,
                props={
                    "text": str(cfg["title"]),
                    "fontsize": float(t_l.get("font_size", 10.0)),
                    "color": _rgba_dict_to_hex(cfg.get("title_color"))
                    or _rgba_dict_to_hex(t_l.get("color"))
                    or "#000000",
                },
                binding={"axes_id": aid},
            )
        if cfg.get("xlabel") and f"ax{aid}_xlabel" not in tracked:
            xl_l = ax_l.get("xlabel") or {}
            tracked[f"ax{aid}_xlabel"] = TrackedArtist(
                artist_id=f"ax{aid}_xlabel",
                kind="xlabel",
                axes_id=aid,
                call_method="set_xlabel",
                provenance=None,
                props={
                    "text": str(cfg["xlabel"]),
                    "fontsize": float(cfg.get("xlabel_size") or xl_l.get("font_size", 9.0)),
                    "color": _rgba_dict_to_hex(cfg.get("xlabel_color"))
                    or _rgba_dict_to_hex(xl_l.get("color"))
                    or "#000000",
                    "x": float(cfg.get("xlabel_pos") if cfg.get("xlabel_pos") is not None else 0.5),
                },
                binding={"axes_id": aid},
            )
        if cfg.get("ylabel") and f"ax{aid}_ylabel" not in tracked:
            yl_l = ax_l.get("ylabel") or {}
            tracked[f"ax{aid}_ylabel"] = TrackedArtist(
                artist_id=f"ax{aid}_ylabel",
                kind="ylabel",
                axes_id=aid,
                call_method="set_ylabel",
                provenance=None,
                props={
                    "text": str(cfg["ylabel"]),
                    "fontsize": float(cfg.get("ylabel_size") or yl_l.get("font_size", 9.0)),
                    "color": _rgba_dict_to_hex(cfg.get("ylabel_color"))
                    or _rgba_dict_to_hex(yl_l.get("color"))
                    or "#000000",
                    "y": float(cfg.get("ylabel_pos") if cfg.get("ylabel_pos") is not None else 0.5),
                },
                binding={"axes_id": aid},
            )

        # Always expose xlim/ylim for every axes so bounds are inspectable/editable
        x_b = ax_l.get("x_bounds") or cfg.get("xlim") or [0.0, 1.0]
        y_b = ax_l.get("y_bounds") or cfg.get("ylim") or [0.0, 1.0]
        if f"ax{aid}_xlim" not in tracked:
            tracked[f"ax{aid}_xlim"] = TrackedArtist(
                artist_id=f"ax{aid}_xlim",
                kind="xlim",
                axes_id=aid,
                call_method="set_xlim",
                provenance=None,
                props={"xlim": [float(x_b[0]), float(x_b[1])]},
                binding={"axes_id": aid},
            )
        if f"ax{aid}_ylim" not in tracked:
            tracked[f"ax{aid}_ylim"] = TrackedArtist(
                artist_id=f"ax{aid}_ylim",
                kind="ylim",
                axes_id=aid,
                call_method="set_ylim",
                provenance=None,
                props={"ylim": [float(y_b[0]), float(y_b[1])]},
                binding={"axes_id": aid},
            )

        # Axes annotations not already bound
        bound_ann_indices = {
            rec.binding.get("ann_idx")
            for rec in tracked.values()
            if rec.axes_id == aid and rec.kind in ("text", "annotate") and rec.binding.get("ann_idx") is not None
        }
        for idx, ann in enumerate(ax_spec.get("annotations") or ()):
            if idx in bound_ann_indices or not isinstance(ann, dict):
                continue
            cand_id = f"ax{aid}_text_{idx}"
            if cand_id not in tracked:
                tracked[cand_id] = TrackedArtist(
                    artist_id=cand_id,
                    kind="text",
                    axes_id=aid,
                    call_method="text",
                    provenance=None,
                    props={
                        "text": str(ann.get("text", "")),
                        "x": float(ann.get("x", 0.0)),
                        "y": float(ann.get("y", 0.0)),
                        "fontsize": float(ann.get("font_size") or 9.0),
                        "color": _rgba_dict_to_hex(ann.get("color")) or "#000000",
                        "ha": str(ann.get("align", "Left")).lower(),
                        "va": str(ann.get("valign", "Center")).lower(),
                        "coord_space": "axes" if ann.get("in_axes_fraction") else "data",
                    },
                    binding={"axes_id": aid, "ann_idx": idx, "is_figure_ann": False},
                )

        # Arrow patches not already bound
        bound_patch_indices = {
            rec.binding.get("patch_idx")
            for rec in tracked.values()
            if rec.axes_id == aid and rec.binding.get("patch_idx") is not None
        }
        for pidx, p_obj in enumerate(ax_spec.get("patches") or ()):
            if pidx in bound_patch_indices or not isinstance(p_obj, dict):
                continue
            if "Arrow" in p_obj and isinstance(p_obj["Arrow"], dict):
                arr = p_obj["Arrow"]
                cand_id = f"ax{aid}_annotate_{pidx}"
                if cand_id not in tracked:
                    xyt = arr.get("xytext") or [arr.get("x", 0.0), arr.get("y", 0.0)]
                    tracked[cand_id] = TrackedArtist(
                        artist_id=cand_id,
                        kind="annotate",
                        axes_id=aid,
                        call_method="annotate",
                        provenance=None,
                        props={
                            "text": str(arr.get("text") or arr.get("clip_text") or ""),
                            "xy": [float(arr.get("x", 0.0)), float(arr.get("y", 0.0))],
                            "xytext": [float(xyt[0]), float(xyt[1])],
                            "fontsize": float(arr.get("font_size") or 9.0),
                            "color": _rgba_dict_to_hex(arr.get("color")) or "#000000",
                            "ha": str(arr.get("clip_ha") or "left").lower(),
                            "va": str(arr.get("clip_va") or "center").lower(),
                            "coord_space": "data",
                        },
                        binding={"axes_id": aid, "patch_idx": pidx},
                    )

    # Legends
    bound_legend_ids = {
        rec.binding.get("legend_id")
        for rec in tracked.values()
        if rec.kind == "legend" and rec.binding.get("legend_id") is not None
    }
    for g_idx, guide in enumerate(spec_doc.get("guides") or ()):
        if not isinstance(guide, dict) or "Legend" not in guide:
            continue
        leg = guide["Legend"]
        leg_id = leg.get("id")
        if leg_id in bound_legend_ids:
            continue
        target = leg.get("target") or {}
        aid = target.get("Axes") if isinstance(target, dict) else None
        cand_id = f"ax{aid}_legend_{g_idx}" if aid is not None else f"fig_legend_{g_idx}"
        if cand_id not in tracked:
            tracked[cand_id] = TrackedArtist(
                artist_id=cand_id,
                kind="legend",
                axes_id=int(aid) if aid is not None else None,
                call_method="legend",
                provenance=None,
                props={
                    "loc": _SPEC_TO_LEGEND_LOC.get(str(leg.get("loc", "UpperRight")), "ur"),
                    "title": leg.get("title") or "",
                    "fontsize": float(leg.get("fontsize") or 8.6),
                },
                binding={"legend_id": leg_id, "guide_idx": g_idx, "axes_id": aid},
            )

    return tracked


def serialize_editor_artists(fig: Any, layout_doc: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Serialize all editable artists on ``fig`` enriched with exact SVG point geometry.

    Parameters
    ----------
    fig : Figure
        Target figure instance.
    layout_doc : dict, optional
        Pre-parsed ``layout_json()`` dictionary to avoid recomputing layout.

    Returns
    -------
    list of dict
        List of artist descriptors ready for the interactive web editor UI.
    """
    if layout_doc is None:
        layout_doc = json.loads(fig.layout_json())
    spec_doc = json.loads(fig.to_json())
    tracked = ensure_tracked_artists_for_editor(fig)
    fig_w = float(layout_doc.get("figure_width_pt", 400.0))
    fig_h = float(layout_doc.get("figure_height_pt", 300.0))
    legend_layouts = list(layout_doc.get("legends") or ())

    # Map guide_idx -> legend layout index
    leg_guide_order: list[int] = []
    for g_idx, guide in enumerate(spec_doc.get("guides") or ()):
        if isinstance(guide, dict) and "Legend" in guide:
            leg_guide_order.append(g_idx)

    out: list[dict[str, Any]] = []
    for rec in tracked.values():
        item = rec.to_public_dict()
        props = dict(item["props"])
        ax_l = _find_axes_layout(layout_doc, rec.axes_id) if rec.axes_id is not None else None
        plot_box = ax_l.get("plot_box") if ax_l else None
        x_bounds = ax_l.get("x_bounds") if ax_l else None
        y_bounds = ax_l.get("y_bounds") if ax_l else None

        geom: dict[str, Any] = {
            "draggable": False,
            "coord_space": props.get("coord_space", "data"),
        }

        if rec.kind == "text":
            ax_spec = _find_axes_spec(spec_doc, rec.axes_id) if rec.axes_id is not None else None
            ann_idx = rec.binding.get("ann_idx")
            ann = None
            if rec.binding.get("is_figure_ann"):
                anns = spec_doc.get("annotations") or []
                if isinstance(ann_idx, int) and 0 <= ann_idx < len(anns):
                    ann = anns[ann_idx]
            elif ax_spec is not None and isinstance(ann_idx, int):
                anns = ax_spec.get("annotations") or []
                if 0 <= ann_idx < len(anns):
                    ann = anns[ann_idx]
            if isinstance(ann, dict):
                props["text"] = str(ann.get("text", props.get("text", "")))
                props["x"] = float(ann.get("x", props.get("x", 0.0)))
                props["y"] = float(ann.get("y", props.get("y", 0.0)))
                if ann.get("font_size") is not None:
                    props["fontsize"] = float(ann["font_size"])
                c_hex = _rgba_dict_to_hex(ann.get("color"))
                if c_hex is not None:
                    props["color"] = c_hex
                props["ha"] = str(ann.get("align", props.get("ha", "left"))).lower()
                props["va"] = str(ann.get("valign", props.get("va", "center"))).lower()
                props["coord_space"] = (
                    "figure"
                    if rec.binding.get("is_figure_ann")
                    else ("axes" if ann.get("in_axes_fraction") else "data")
                )
            px, py = _data_to_svg_pt(
                float(props.get("x", 0.0)),
                float(props.get("y", 0.0)),
                coord_space=str(props.get("coord_space", "data")),
                plot_box=plot_box,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                fig_w=fig_w,
                fig_h=fig_h,
            )
            fs = float(props.get("fontsize", 9.0))
            est_w = max(28.0, len(str(props.get("text", ""))) * fs * 0.56 + 10.0)
            est_h = max(14.0, fs * 1.45 + 4.0)
            ha = str(props.get("ha", "left")).lower()
            ox = px if ha == "left" else (px - est_w * 0.5 if ha == "center" else px - est_w)
            geom.update(
                {
                    "draggable": True,
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {"x": ox - 3.0, "y": py - est_h * 0.5, "width": est_w + 6.0, "height": est_h},
                    "coord_space": props.get("coord_space", "data"),
                }
            )
        elif rec.kind == "annotate":
            xyt = props.get("xytext") or props.get("xy") or [0.0, 0.0]
            xy = props.get("xy") or xyt
            cs = str(props.get("coord_space", "data"))
            px, py = _data_to_svg_pt(
                float(xyt[0]),
                float(xyt[1]),
                coord_space=cs,
                plot_box=plot_box,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                fig_w=fig_w,
                fig_h=fig_h,
            )
            tx, ty = _data_to_svg_pt(
                float(xy[0]),
                float(xy[1]),
                coord_space=cs,
                plot_box=plot_box,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                fig_w=fig_w,
                fig_h=fig_h,
            )
            fs = float(props.get("fontsize", 9.0))
            est_w = max(32.0, len(str(props.get("text", ""))) * fs * 0.56 + 10.0)
            est_h = max(14.0, fs * 1.45 + 4.0)
            geom.update(
                {
                    "draggable": True,
                    "x_pt": px,
                    "y_pt": py,
                    "target_x_pt": tx,
                    "target_y_pt": ty,
                    "rect": {"x": px - est_w * 0.5, "y": py - est_h * 0.5, "width": est_w, "height": est_h},
                    "coord_space": cs,
                }
            )
        elif rec.kind == "title" and ax_l and isinstance(ax_l.get("title"), dict):
            tl = ax_l["title"]
            fs = float(tl.get("font_size", 10.0))
            est_w = max(44.0, len(str(props.get("text", tl.get("text", "")))) * fs * 0.56 + 12.0)
            est_h = max(14.0, fs * 1.45)
            px, py = float(tl["x"]), float(tl["y"])
            geom.update(
                {
                    "draggable": False,
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {"x": px - est_w * 0.5, "y": py - est_h * 0.5, "width": est_w, "height": est_h},
                }
            )
        elif rec.kind == "xlabel" and ax_l and isinstance(ax_l.get("xlabel"), dict):
            xl = ax_l["xlabel"]
            fs = float(xl.get("font_size", 9.0))
            est_w = max(40.0, len(str(props.get("text", xl.get("text", "")))) * fs * 0.56 + 12.0)
            est_h = max(14.0, fs * 1.45)
            px, py = float(xl["x"]), float(xl["y"])
            geom.update(
                {
                    "draggable": True,
                    "drag_axis": "x",
                    "coord_space": "axes",
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {"x": px - est_w * 0.5, "y": py - est_h * 0.5, "width": est_w, "height": est_h},
                }
            )
        elif rec.kind == "ylabel" and ax_l and isinstance(ax_l.get("ylabel"), dict):
            yl = ax_l["ylabel"]
            fs = float(yl.get("font_size", 9.0))
            est_h = max(40.0, len(str(props.get("text", yl.get("text", "")))) * fs * 0.56 + 12.0)
            est_w = max(14.0, fs * 1.45)
            px, py = float(yl["x"]), float(yl["y"])
            geom.update(
                {
                    "draggable": True,
                    "drag_axis": "y",
                    "coord_space": "axes",
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {"x": px - est_w * 0.5, "y": py - est_h * 0.5, "width": est_w, "height": est_h},
                }
            )
        elif rec.kind == "suptitle" and isinstance(layout_doc.get("suptitle"), dict):
            sl = layout_doc["suptitle"]
            fs = float(sl.get("font_size", 10.8))
            est_w = max(60.0, len(str(props.get("text", sl.get("text", "")))) * fs * 0.58 + 16.0)
            est_h = max(16.0, fs * 1.45)
            px, py = float(sl["x"]), float(sl["y"])
            geom.update(
                {
                    "draggable": True,
                    "coord_space": "figure",
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {"x": px - est_w * 0.5, "y": py - est_h * 0.5, "width": est_w, "height": est_h},
                }
            )
        elif rec.kind == "legend":
            leg_rect = None
            target_leg_id = rec.binding.get("legend_id")
            for idx_l, g_idx in enumerate(leg_guide_order):
                g_leg = spec_doc["guides"][g_idx]["Legend"]
                matches = (
                    (target_leg_id is not None and g_leg.get("id") == target_leg_id)
                    or (target_leg_id is None and rec.binding.get("guide_idx") == g_idx)
                    or (
                        target_leg_id is None
                        and isinstance(g_leg.get("target"), dict)
                        and g_leg["target"].get("Axes") == rec.axes_id
                    )
                )
                if matches and idx_l < len(legend_layouts):
                    leg_rect = legend_layouts[idx_l].get("box_rect")
                    props["loc"] = _SPEC_TO_LEGEND_LOC.get(
                        str(g_leg.get("loc", "UpperRight")), props.get("loc", "ur")
                    )
                    break
            if isinstance(leg_rect, dict):
                geom.update(
                    {
                        "draggable": True,
                        "drag_mode": "legend_snap",
                        "coord_space": "axes",
                        "x_pt": float(leg_rect["x"]) + float(leg_rect["width"]) * 0.5,
                        "y_pt": float(leg_rect["y"]) + float(leg_rect["height"]) * 0.5,
                        "rect": dict(leg_rect),
                    }
                )
        elif rec.kind in ("xlim", "ylim") and ax_l:
            if rec.kind == "xlim" and x_bounds:
                props["xlim"] = [float(x_bounds[0]), float(x_bounds[1])]
            if rec.kind == "ylim" and y_bounds:
                props["ylim"] = [float(y_bounds[0]), float(y_bounds[1])]
            if plot_box:
                geom["plot_box"] = dict(plot_box)

        item["props"] = props
        item["geometry"] = geom
        out.append(item)
    return out


