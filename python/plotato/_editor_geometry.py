"""Geometry projection and untracked-artist synthesis for the live editor."""

from __future__ import annotations

import json
from typing import Any

from ._editor_capture import TrackedArtist, _ensure_tracking_containers
from ._editor_scales import (
    _SPEC_TO_LEGEND_LOC,
    _data_to_svg_pt,
    _find_axes_layout,
    _ordered_bounds,
    _rgba_dict_to_hex,
    _svg_pt_to_data,
)
from ._spec_tree import find_axes_spec as _find_axes_spec

__all__ = [
    "_data_to_svg_pt",
    "_svg_pt_to_data",
    "ensure_tracked_artists_for_editor",
    "serialize_editor_artists",
]


def ensure_tracked_artists_for_editor(fig: Any) -> dict[str, TrackedArtist]:
    """Populate any missing tracked artists from ``fig.to_json()`` so all visible items are editable.

    Existing provenance-tracked entries captured during ``edit_mode()`` or
    ``PLOTATO_EDIT=1`` are preserved untouched and deduplicated by native
    binding so custom ``gid`` artists never produce duplicate entries.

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
    spec_doc: dict[str, Any] = json.loads(fig.to_json())
    layout_doc: dict[str, Any] = json.loads(fig.layout_json())

    has_suptitle = any(rec.kind == "suptitle" for rec in tracked.values())
    if spec_doc.get("suptitle") and not has_suptitle:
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
            binding={"slot_kind": "suptitle"},
        )

    # Synthesize uncaptured figure-level text annotations
    bound_fig_anns = {
        rec.binding.get("ann_idx")
        for rec in tracked.values()
        if rec.binding.get("is_figure_ann") and rec.binding.get("ann_idx") is not None
    }
    for f_idx, f_ann in enumerate(spec_doc.get("annotations") or ()):
        if f_idx in bound_fig_anns or not isinstance(f_ann, dict):
            continue
        cand_id = f"fig_text_{f_idx}"
        if cand_id not in tracked:
            tracked[cand_id] = TrackedArtist(
                artist_id=cand_id,
                kind="text",
                axes_id=None,
                call_method="text",
                provenance=None,
                props={
                    "text": str(f_ann.get("text", "")),
                    "x": float(f_ann.get("x", 0.5)),
                    "y": float(f_ann.get("y", 0.5)),
                    "fontsize": float(f_ann.get("font_size") or 9.0),
                    "color": _rgba_dict_to_hex(f_ann.get("color")) or "#000000",
                    "ha": str(f_ann.get("align", "Left")).lower(),
                    "va": str(f_ann.get("valign", "Center")).lower(),
                    "coord_space": "figure",
                },
                binding={
                    "slot_kind": "figure_annotation",
                    "axes_id": None,
                    "ann_idx": f_idx,
                    "is_figure_ann": True,
                },
            )

    existing_ax_singletons = {
        (rec.axes_id, rec.kind)
        for rec in tracked.values()
        if rec.axes_id is not None
        and rec.kind in ("title", "xlabel", "ylabel", "xlim", "ylim")
    }

    for ax_spec in spec_doc.get("axes") or ():
        if not isinstance(ax_spec, dict) or "id" not in ax_spec:
            continue
        aid = int(ax_spec["id"])
        cfg = ax_spec.get("config") or {}
        ax_l = _find_axes_layout(layout_doc, aid) or {}
        inv_x = bool(cfg.get("invert_x", False))
        inv_y = bool(cfg.get("invert_y", False))

        if cfg.get("title") and (aid, "title") not in existing_ax_singletons:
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
                binding={"slot_kind": "axes_config", "axes_id": aid, "kind": "title"},
            )
        if cfg.get("xlabel") and (aid, "xlabel") not in existing_ax_singletons:
            xl_l = ax_l.get("xlabel") or {}
            raw_x_pos = cfg.get("xlabel_pos")
            x_pos = float(raw_x_pos) if isinstance(raw_x_pos, (int, float)) else 0.5
            raw_xl_sz = cfg.get("xlabel_size")
            xl_sz = (
                float(raw_xl_sz)
                if isinstance(raw_xl_sz, (int, float))
                else float(xl_l.get("font_size", 9.0))
            )
            tracked[f"ax{aid}_xlabel"] = TrackedArtist(
                artist_id=f"ax{aid}_xlabel",
                kind="xlabel",
                axes_id=aid,
                call_method="set_xlabel",
                provenance=None,
                props={
                    "text": str(cfg["xlabel"]),
                    "fontsize": xl_sz,
                    "color": _rgba_dict_to_hex(cfg.get("xlabel_color"))
                    or _rgba_dict_to_hex(xl_l.get("color"))
                    or "#000000",
                    "x": x_pos,
                },
                binding={"slot_kind": "axes_config", "axes_id": aid, "kind": "xlabel"},
            )
        if cfg.get("ylabel") and (aid, "ylabel") not in existing_ax_singletons:
            yl_l = ax_l.get("ylabel") or {}
            raw_y_pos = cfg.get("ylabel_pos")
            y_pos = float(raw_y_pos) if isinstance(raw_y_pos, (int, float)) else 0.5
            raw_yl_sz = cfg.get("ylabel_size")
            yl_sz = (
                float(raw_yl_sz)
                if isinstance(raw_yl_sz, (int, float))
                else float(yl_l.get("font_size", 9.0))
            )
            tracked[f"ax{aid}_ylabel"] = TrackedArtist(
                artist_id=f"ax{aid}_ylabel",
                kind="ylabel",
                axes_id=aid,
                call_method="set_ylabel",
                provenance=None,
                props={
                    "text": str(cfg["ylabel"]),
                    "fontsize": yl_sz,
                    "color": _rgba_dict_to_hex(cfg.get("ylabel_color"))
                    or _rgba_dict_to_hex(yl_l.get("color"))
                    or "#000000",
                    "y": y_pos,
                },
                binding={"slot_kind": "axes_config", "axes_id": aid, "kind": "ylabel"},
            )

        x_b = _ordered_bounds(ax_l.get("x_bounds") or cfg.get("xlim"), inverted=inv_x)
        y_b = _ordered_bounds(ax_l.get("y_bounds") or cfg.get("ylim"), inverted=inv_y)
        if (aid, "xlim") not in existing_ax_singletons:
            tracked[f"ax{aid}_xlim"] = TrackedArtist(
                artist_id=f"ax{aid}_xlim",
                kind="xlim",
                axes_id=aid,
                call_method="set_xlim",
                provenance=None,
                props={"xlim": x_b},
                binding={"slot_kind": "axes_config", "axes_id": aid, "kind": "xlim"},
            )
        if (aid, "ylim") not in existing_ax_singletons:
            tracked[f"ax{aid}_ylim"] = TrackedArtist(
                artist_id=f"ax{aid}_ylim",
                kind="ylim",
                axes_id=aid,
                call_method="set_ylim",
                provenance=None,
                props={"ylim": y_b},
                binding={"slot_kind": "axes_config", "axes_id": aid, "kind": "ylim"},
            )

        bound_ann_indices = {
            rec.binding.get("ann_idx")
            for rec in tracked.values()
            if rec.axes_id == aid
            and not rec.binding.get("is_figure_ann")
            and rec.kind in ("text", "annotate")
            and rec.binding.get("ann_idx") is not None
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
                        "coord_space": "axes"
                        if ann.get("in_axes_fraction")
                        else "data",
                    },
                    binding={
                        "slot_kind": "axes_annotation",
                        "axes_id": aid,
                        "ann_idx": idx,
                        "is_figure_ann": False,
                    },
                )

        patches_list = ax_spec.get("patches") or ()
        arrow_patch_indices = [
            i
            for i, p in enumerate(patches_list)
            if isinstance(p, dict) and "Arrow" in p
        ]
        bound_patch_indices: set[int] = set()
        for rec in tracked.values():
            if rec.axes_id != aid:
                continue
            pidx_b = rec.binding.get("patch_idx")
            if isinstance(pidx_b, int) and 0 <= pidx_b < len(patches_list):
                bound_patch_indices.add(pidx_b)
            else:
                aseq_b = rec.binding.get("arrow_seq")
                if isinstance(aseq_b, int) and 0 <= aseq_b < len(arrow_patch_indices):
                    resolved_pidx = arrow_patch_indices[aseq_b]
                    if resolved_pidx not in bound_patch_indices:
                        rec.binding["patch_idx"] = resolved_pidx
                        bound_patch_indices.add(resolved_pidx)
        for pidx, p_obj in enumerate(patches_list):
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
                        binding={
                            "slot_kind": "arrow_patch",
                            "axes_id": aid,
                            "patch_idx": pidx,
                        },
                    )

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
        aid_opt = target.get("Axes") if isinstance(target, dict) else None
        cand_id = (
            f"ax{aid_opt}_legend_{g_idx}"
            if aid_opt is not None
            else f"fig_legend_{g_idx}"
        )
        if cand_id not in tracked:
            tracked[cand_id] = TrackedArtist(
                artist_id=cand_id,
                kind="legend",
                axes_id=int(aid_opt) if aid_opt is not None else None,
                call_method="legend",
                provenance=None,
                props={
                    "loc": _SPEC_TO_LEGEND_LOC.get(
                        str(leg.get("loc", "UpperRight")), "ur"
                    ),
                    "title": leg.get("title") or "",
                    "fontsize": float(leg.get("fontsize") or 8.6),
                },
                binding={
                    "slot_kind": "legend",
                    "legend_id": leg_id,
                    "guide_idx": g_idx,
                    "axes_id": aid_opt,
                },
            )

    return tracked


def serialize_editor_artists(
    fig: Any, layout_doc: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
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
        List of artist descriptors ready for the interactive editor UI.
    """
    layout_map: dict[str, Any] = (
        json.loads(fig.layout_json()) if layout_doc is None else layout_doc
    )
    spec_doc: dict[str, Any] = json.loads(fig.to_json())
    tracked = ensure_tracked_artists_for_editor(fig)
    fig_w = float(layout_map.get("figure_width_pt", 400.0))
    fig_h = float(layout_map.get("figure_height_pt", 300.0))
    legend_layouts = list(layout_map.get("legends") or ())

    leg_guide_order: list[int] = []
    for g_idx, guide in enumerate(spec_doc.get("guides") or ()):
        if isinstance(guide, dict) and "Legend" in guide:
            leg_guide_order.append(g_idx)

    out: list[dict[str, Any]] = []
    for rec in tracked.values():
        item = rec.to_public_dict()
        props = dict(item["props"])
        ax_l = (
            _find_axes_layout(layout_map, rec.axes_id)
            if rec.axes_id is not None
            else None
        )
        ax_spec = (
            _find_axes_spec(spec_doc, rec.axes_id) if rec.axes_id is not None else None
        )
        ax_cfg = (ax_spec.get("config") or {}) if isinstance(ax_spec, dict) else {}
        xscale = ax_cfg.get("xscale", "Linear")
        yscale = ax_cfg.get("yscale", "Linear")
        invert_x = bool(ax_cfg.get("invert_x", False))
        invert_y = bool(ax_cfg.get("invert_y", False))
        plot_box = ax_l.get("plot_box") if isinstance(ax_l, dict) else None
        x_bounds = ax_l.get("x_bounds") if isinstance(ax_l, dict) else None
        y_bounds = ax_l.get("y_bounds") if isinstance(ax_l, dict) else None

        geom: dict[str, Any] = {
            "draggable": False,
            "coord_space": props.get("coord_space", "data"),
            "xscale": xscale,
            "yscale": yscale,
            "invert_x": invert_x,
            "invert_y": invert_y,
        }

        if rec.kind == "text":
            ann_idx = rec.binding.get("ann_idx")
            ann: dict[str, Any] | None = None
            if rec.binding.get("is_figure_ann"):
                anns = spec_doc.get("annotations") or []
                if isinstance(ann_idx, int) and 0 <= ann_idx < len(anns):
                    cand = anns[ann_idx]
                    ann = cand if isinstance(cand, dict) else None
            elif ax_spec is not None and isinstance(ann_idx, int):
                anns = ax_spec.get("annotations") or []
                if 0 <= ann_idx < len(anns):
                    cand = anns[ann_idx]
                    ann = cand if isinstance(cand, dict) else None
            if ann is not None:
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
                xscale=xscale,
                yscale=yscale,
                invert_x=invert_x,
                invert_y=invert_y,
            )
            fs = float(props.get("fontsize", 9.0))
            est_w = max(28.0, len(str(props.get("text", ""))) * fs * 0.56 + 10.0)
            est_h = max(14.0, fs * 1.45 + 4.0)
            ha = str(props.get("ha", "left")).lower()
            ox = (
                px
                if ha == "left"
                else (px - est_w * 0.5 if ha == "center" else px - est_w)
            )
            geom.update(
                {
                    "draggable": True,
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {
                        "x": ox - 3.0,
                        "y": py - est_h * 0.5,
                        "width": est_w + 6.0,
                        "height": est_h,
                    },
                    "coord_space": props.get("coord_space", "data"),
                }
            )
        elif rec.kind == "annotate":
            xyt = props.get("xytext") or props.get("xy") or [0.0, 0.0]
            xy = props.get("xy") or xyt
            cs = str(props.get("coord_space", "data"))
            tx, ty = _data_to_svg_pt(
                float(xy[0]),
                float(xy[1]),
                coord_space="data" if cs == "offset_points" else cs,
                plot_box=plot_box,
                x_bounds=x_bounds,
                y_bounds=y_bounds,
                fig_w=fig_w,
                fig_h=fig_h,
                xscale=xscale,
                yscale=yscale,
                invert_x=invert_x,
                invert_y=invert_y,
            )
            if cs == "offset_points":
                px = tx + float(xyt[0])
                py = ty - float(xyt[1])
            else:
                px, py = _data_to_svg_pt(
                    float(xyt[0]),
                    float(xyt[1]),
                    coord_space=cs,
                    plot_box=plot_box,
                    x_bounds=x_bounds,
                    y_bounds=y_bounds,
                    fig_w=fig_w,
                    fig_h=fig_h,
                    xscale=xscale,
                    yscale=yscale,
                    invert_x=invert_x,
                    invert_y=invert_y,
                )
            fs = float(props.get("fontsize", 9.0))
            est_w = max(32.0, len(str(props.get("text", ""))) * fs * 0.56 + 10.0)
            est_h = max(14.0, fs * 1.45 + 4.0)
            geom.update(
                {
                    "draggable": cs != "custom",
                    "x_pt": px,
                    "y_pt": py,
                    "target_x_pt": tx,
                    "target_y_pt": ty,
                    "rect": {
                        "x": px - est_w * 0.5,
                        "y": py - est_h * 0.5,
                        "width": est_w,
                        "height": est_h,
                    },
                    "coord_space": cs,
                }
            )
        elif rec.kind == "title" and ax_l and isinstance(ax_l.get("title"), dict):
            tl = ax_l["title"]
            fs = float(tl.get("font_size", 10.0))
            est_w = max(
                44.0, len(str(props.get("text", tl.get("text", "")))) * fs * 0.56 + 12.0
            )
            est_h = max(14.0, fs * 1.45)
            px, py = float(tl["x"]), float(tl["y"])
            geom.update(
                {
                    "draggable": False,
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {
                        "x": px - est_w * 0.5,
                        "y": py - est_h * 0.5,
                        "width": est_w,
                        "height": est_h,
                    },
                }
            )
        elif rec.kind == "xlabel" and ax_l and isinstance(ax_l.get("xlabel"), dict):
            xl = ax_l["xlabel"]
            fs = float(xl.get("font_size", 9.0))
            est_w = max(
                40.0, len(str(props.get("text", xl.get("text", "")))) * fs * 0.56 + 12.0
            )
            est_h = max(14.0, fs * 1.45)
            px, py = float(xl["x"]), float(xl["y"])
            geom.update(
                {
                    "draggable": True,
                    "drag_axis": "x",
                    "coord_space": "axes",
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {
                        "x": px - est_w * 0.5,
                        "y": py - est_h * 0.5,
                        "width": est_w,
                        "height": est_h,
                    },
                }
            )
        elif rec.kind == "ylabel" and ax_l and isinstance(ax_l.get("ylabel"), dict):
            yl = ax_l["ylabel"]
            fs = float(yl.get("font_size", 9.0))
            est_h = max(
                40.0, len(str(props.get("text", yl.get("text", "")))) * fs * 0.56 + 12.0
            )
            est_w = max(14.0, fs * 1.45)
            px, py = float(yl["x"]), float(yl["y"])
            geom.update(
                {
                    "draggable": True,
                    "drag_axis": "y",
                    "coord_space": "axes",
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {
                        "x": px - est_w * 0.5,
                        "y": py - est_h * 0.5,
                        "width": est_w,
                        "height": est_h,
                    },
                }
            )
        elif rec.kind == "suptitle" and isinstance(layout_map.get("suptitle"), dict):
            sl = layout_map["suptitle"]
            fs = float(sl.get("font_size", 10.8))
            est_w = max(
                60.0, len(str(props.get("text", sl.get("text", "")))) * fs * 0.58 + 16.0
            )
            est_h = max(16.0, fs * 1.45)
            px, py = float(sl["x"]), float(sl["y"])
            geom.update(
                {
                    "draggable": True,
                    "coord_space": "figure",
                    "x_pt": px,
                    "y_pt": py,
                    "rect": {
                        "x": px - est_w * 0.5,
                        "y": py - est_h * 0.5,
                        "width": est_w,
                        "height": est_h,
                    },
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
                props["xlim"] = _ordered_bounds(x_bounds, inverted=invert_x)
            if rec.kind == "ylim" and y_bounds:
                props["ylim"] = _ordered_bounds(y_bounds, inverted=invert_y)
            if plot_box:
                geom["plot_box"] = dict(plot_box)

        item["props"] = props
        item["geometry"] = geom
        out.append(item)
    return out
