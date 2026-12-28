"""Figure specification inspection and diagnostic checks for code mode."""

from __future__ import annotations

import json
import math
from typing import Any

from plotato.figure import Figure

from ._codemode_catalog import _MAX_SPEC_BYTES
from ._codemode_measure import (
    _check_rect_in_canvas,
    _map_axis_value_to_frac,
    _measure_text_pt,
    _positioned_text_rect,
    _projection_name,
    _rect_intersection_area,
    _series_kind,
)
from ._codemode_schema import _require_bool, _require_str_or_none


def _inspect_from_docs(
    spec_doc: dict[str, Any],
    layout_doc: dict[str, Any],
    *,
    check_overlaps: bool = True,
    render_dpi: float | None = None,
) -> dict[str, Any]:
    fig_w = float(layout_doc.get("figure_width_pt", 0.0))
    fig_h = float(layout_doc.get("figure_height_pt", 0.0))
    spec_dpi = float(layout_doc.get("dpi", spec_doc.get("dpi", 150.0)))
    raw_size_in = spec_doc.get("size_in")
    size_in = (
        list(raw_size_in)
        if isinstance(raw_size_in, list)
        else [round(fig_w / 72.0, 3), round(fig_h / 72.0, 3)]
    )
    theme_raw = spec_doc.get("theme", "ultraplot")
    theme_name = (
        theme_raw.get("name", "custom")
        if isinstance(theme_raw, dict)
        else str(theme_raw)
    )
    text_mode_raw = str(spec_doc.get("text_mode", "MathText"))
    text_mode_norm = text_mode_raw.lower()
    theme_layout = layout_doc.get("theme") or {}
    font_families = theme_layout.get("font_families") or []
    font_stack = (
        ", ".join(str(f) for f in font_families)
        if isinstance(font_families, list)
        else ""
    )

    suptitle_obj = layout_doc.get("suptitle")
    suptitle_text = suptitle_obj.get("text") if isinstance(suptitle_obj, dict) else None

    spec_axes = spec_doc.get("axes") or []
    layout_axes = layout_doc.get("axes") or []
    legends = layout_doc.get("legends") or []
    colorbars = layout_doc.get("colorbars") or []

    warnings: list[dict[str, Any]] = []
    axes_summaries: list[dict[str, Any]] = []

    if not layout_axes:
        warnings.append(
            {
                "code": "empty_figure",
                "severity": "warning",
                "message": "Figure contains no axes.",
            }
        )

    if (
        check_overlaps
        and fig_w > 0.0
        and fig_h > 0.0
        and isinstance(suptitle_obj, dict)
    ):
        sup_rect = _positioned_text_rect(
            suptitle_obj, font_family=font_stack, text_mode=text_mode_norm
        )
        if sup_rect and not _check_rect_in_canvas(sup_rect, fig_w, fig_h, tol=1.5):
            warnings.append(
                {
                    "code": "canvas_overflow",
                    "severity": "warning",
                    "element": "suptitle",
                    "message": "Figure suptitle extends outside figure canvas.",
                }
            )

    for idx, al in enumerate(layout_axes):
        ax_id = int(al.get("axes_id", idx))
        ax_spec = spec_axes[idx] if idx < len(spec_axes) else {}
        cfg = ax_spec.get("config") or {}
        proj_raw = ax_spec.get("projection", "Cartesian2D")
        proj_name = _projection_name(proj_raw)
        series_list = ax_spec.get("series") or []
        patches_list = ax_spec.get("patches") or []
        ann_list = ax_spec.get("annotations") or []
        plot_box = al.get("plot_box") or {}
        outer_box = al.get("outer_box") or {}
        x_bounds = al.get("x_bounds")
        y_bounds = al.get("y_bounds")
        z_bounds = al.get("z_bounds")
        x_major = (al.get("x_ticks") or {}).get("major") or []
        y_major = (al.get("y_ticks") or {}).get("major") or []

        title_obj = al.get("title")
        xlabel_obj = al.get("xlabel")
        ylabel_obj = al.get("ylabel")
        title_text = title_obj.get("text") if isinstance(title_obj, dict) else None
        xlabel_text = xlabel_obj.get("text") if isinstance(xlabel_obj, dict) else None
        ylabel_text = ylabel_obj.get("text") if isinstance(ylabel_obj, dict) else None

        axes_summaries.append(
            {
                "axes_id": ax_id,
                "projection": proj_name,
                "plot_box_pt": {
                    "x": round(float(plot_box.get("x", 0.0)), 2),
                    "y": round(float(plot_box.get("y", 0.0)), 2),
                    "width": round(float(plot_box.get("width", 0.0)), 2),
                    "height": round(float(plot_box.get("height", 0.0)), 2),
                },
                "x_bounds": list(x_bounds) if isinstance(x_bounds, list) else x_bounds,
                "y_bounds": list(y_bounds) if isinstance(y_bounds, list) else y_bounds,
                "z_bounds": list(z_bounds) if isinstance(z_bounds, list) else z_bounds,
                "title": title_text,
                "xlabel": xlabel_text,
                "ylabel": ylabel_text,
                "series_count": len(series_list),
                "series_kinds": [_series_kind(s) for s in series_list],
                "patch_count": len(patches_list),
                "annotation_count": len(ann_list),
                "x_tick_count": len(x_major),
                "y_tick_count": len(y_major),
                "has_twin_x": al.get("twin_x") is not None,
                "has_twin_y": al.get("twin_y") is not None,
                "inset_count": len(al.get("insets") or []),
            }
        )

        pw = float(plot_box.get("width", 0.0))
        ph = float(plot_box.get("height", 0.0))
        if pw <= 0.0 or ph <= 0.0:
            warnings.append(
                {
                    "code": "collapsed_plot_box",
                    "severity": "error",
                    "axes_id": ax_id,
                    "message": f"Axes {ax_id} plot box collapsed to {pw:.1f}x{ph:.1f} pt.",
                }
            )
        elif pw < 24.0 or ph < 24.0:
            warnings.append(
                {
                    "code": "tiny_plot_box",
                    "severity": "warning",
                    "axes_id": ax_id,
                    "message": (
                        f"Axes {ax_id} plot box is very small ({pw:.1f}x{ph:.1f} pt); "
                        "consider increasing figsize or reducing margins."
                    ),
                }
            )

        has_twins = al.get("twin_x") is not None or al.get("twin_y") is not None
        is_geo_like = proj_name in ("Geo", "Globe3D", "Polar", "Taylor")
        if (
            len(series_list) == 0
            and len(patches_list) == 0
            and len(ann_list) == 0
            and not has_twins
            and not is_geo_like
        ):
            warnings.append(
                {
                    "code": "empty_axes",
                    "severity": "warning",
                    "axes_id": ax_id,
                    "message": f"Axes {ax_id} has no series, patches, or annotations.",
                }
            )

        for axis_name, bnd in (("x", x_bounds), ("y", y_bounds), ("z", z_bounds)):
            if isinstance(bnd, list) and len(bnd) == 2:
                lo, hi = bnd[0], bnd[1]
                if (
                    lo is None
                    or hi is None
                    or not (
                        isinstance(lo, (int, float))
                        and isinstance(hi, (int, float))
                        and math.isfinite(lo)
                        and math.isfinite(hi)
                    )
                ):
                    warnings.append(
                        {
                            "code": "nonfinite_bounds",
                            "severity": "error",
                            "axes_id": ax_id,
                            "message": f"Axes {ax_id} has non-finite {axis_name}_bounds: {bnd!r}.",
                        }
                    )
                elif lo == hi and len(series_list) > 0:
                    warnings.append(
                        {
                            "code": "degenerate_bounds",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "message": f"Axes {ax_id} has degenerate {axis_name}_bounds [{lo}, {hi}].",
                        }
                    )

        if check_overlaps:
            if fig_w > 0.0 and fig_h > 0.0:
                if plot_box and not _check_rect_in_canvas(plot_box, fig_w, fig_h):
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "element": "plot_box",
                            "message": f"Axes {ax_id} plot box extends outside figure canvas.",
                        }
                    )
                if outer_box and not _check_rect_in_canvas(
                    outer_box, fig_w, fig_h, tol=2.5
                ):
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "element": "outer_box",
                            "message": f"Axes {ax_id} outer bounds extend outside figure canvas.",
                        }
                    )
                for elem_name, txt_obj in (
                    ("title", title_obj),
                    ("xlabel", xlabel_obj),
                    ("ylabel", ylabel_obj),
                ):
                    if isinstance(txt_obj, dict):
                        t_rect = _positioned_text_rect(
                            txt_obj,
                            font_family=font_stack,
                            text_mode=text_mode_norm,
                        )
                        if t_rect and not _check_rect_in_canvas(
                            t_rect, fig_w, fig_h, tol=1.5
                        ):
                            warnings.append(
                                {
                                    "code": "canvas_overflow",
                                    "severity": "warning",
                                    "axes_id": ax_id,
                                    "element": elem_name,
                                    "message": f"Axes {ax_id} {elem_name} extends outside figure canvas.",
                                }
                            )

            # Position- and glyph-width-aware horizontal x-tick crowding check
            show_x = bool(al.get("show_x_ticklabels", True))
            rot_x = abs(float(al.get("tick_rotation_x", 0.0) or 0.0))
            if (
                show_x
                and len(x_major) >= 2
                and rot_x < 15.0
                and pw > 0.0
                and isinstance(x_bounds, list)
                and len(x_bounds) == 2
                and isinstance(x_bounds[0], (int, float))
                and isinstance(x_bounds[1], (int, float))
            ):
                tick_fs = float(
                    al.get("tick_label_size_x")
                    or theme_layout.get("tick_label_size", 8.6)
                )
                tick_weight = str(al.get("tick_label_weight_x") or "Normal")
                xscale = cfg.get("xscale", "Linear")
                invert_x = bool(cfg.get("invert_x", False))
                pb_x = float(plot_box.get("x", 0.0))
                positioned_ticks: list[tuple[float, float, str]] = []
                for t in x_major:
                    if not isinstance(t, dict):
                        continue
                    t_val = t.get("value")
                    t_lbl = str(t.get("label", ""))
                    if not isinstance(t_val, (int, float)) or not t_lbl.strip():
                        continue
                    frac = _map_axis_value_to_frac(
                        float(t_val),
                        float(x_bounds[0]),
                        float(x_bounds[1]),
                        xscale,
                        invert=invert_x,
                    )
                    if frac is None:
                        continue
                    w_pt, _ = _measure_text_pt(
                        t_lbl,
                        tick_fs,
                        bold=(tick_weight.lower() == "bold"),
                        font_family=font_stack,
                        text_mode=text_mode_norm,
                    )
                    positioned_ticks.append((pb_x + frac * pw, w_pt, t_lbl))

                positioned_ticks.sort(key=lambda item: item[0])
                colliding_pairs = 0
                for i in range(len(positioned_ticks) - 1):
                    px_a, w_a, _ = positioned_ticks[i]
                    px_b, w_b, _ = positioned_ticks[i + 1]
                    if (px_a + 0.5 * w_a) > (px_b - 0.5 * w_b) - 0.5:
                        colliding_pairs += 1
                if colliding_pairs > 0:
                    warnings.append(
                        {
                            "code": "crowded_x_ticks",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "colliding_pairs": colliding_pairs,
                            "message": (
                                f"Axes {ax_id} has {colliding_pairs} overlapping adjacent "
                                "x-tick label pair(s); consider fewer ticks or xrotation."
                            ),
                        }
                    )

    if check_overlaps:
        # Pairwise top-level axes plot_box overlap check
        for i in range(len(layout_axes)):
            pb_i = layout_axes[i].get("plot_box") or {}
            for j in range(i + 1, len(layout_axes)):
                pb_j = layout_axes[j].get("plot_box") or {}
                area = _rect_intersection_area(pb_i, pb_j)
                if area > 4.0:
                    warnings.append(
                        {
                            "code": "axes_overlap",
                            "severity": "warning",
                            "axes_ids": [
                                int(layout_axes[i].get("axes_id", i)),
                                int(layout_axes[j].get("axes_id", j)),
                            ],
                            "overlap_area_pt2": round(area, 1),
                            "message": (
                                f"Axes {i} and {j} plot boxes overlap ({area:.1f} pt^2)."
                            ),
                        }
                    )

        # Guide canvas overflow and pairwise legend/colorbar overlaps
        guide_rects: list[tuple[str, dict[str, Any]]] = []
        for idx, leg in enumerate(legends):
            rect = leg.get("box_rect")
            if isinstance(rect, dict):
                guide_rects.append((f"legend[{idx}]", rect))
                overflow = (
                    fig_w > 0.0
                    and fig_h > 0.0
                    and not _check_rect_in_canvas(rect, fig_w, fig_h, tol=2.0)
                )
                if not overflow and fig_w > 0.0:
                    leg_fs = float(
                        leg.get("fontsize") or theme_layout.get("legend_fontsize", 8.6)
                    )
                    for item in leg.get("items") or []:
                        lbl = (item.get("entry") or {}).get("label", "")
                        lx = item.get("label_x")
                        if (
                            isinstance(lbl, str)
                            and lbl
                            and isinstance(lx, (int, float))
                        ):
                            lw_pt, _ = _measure_text_pt(
                                lbl,
                                leg_fs,
                                font_family=font_stack,
                                text_mode=text_mode_norm,
                            )
                            if float(lx) < -1.5 or float(lx) + lw_pt > fig_w + 1.5:
                                overflow = True
                                break
                if overflow:
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "element": f"legend[{idx}]",
                            "message": f"Legend {idx} extends outside figure canvas.",
                        }
                    )
        for idx, cb in enumerate(colorbars):
            rect = cb.get("frame_rect") or cb.get("bar_rect")
            if isinstance(rect, dict):
                guide_rects.append((f"colorbar[{idx}]", rect))
                if (
                    fig_w > 0.0
                    and fig_h > 0.0
                    and not _check_rect_in_canvas(rect, fig_w, fig_h, tol=2.0)
                ):
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "element": f"colorbar[{idx}]",
                            "message": f"Colorbar {idx} extends outside figure canvas.",
                        }
                    )
        for i in range(len(guide_rects)):
            name_i, r_i = guide_rects[i]
            for j in range(i + 1, len(guide_rects)):
                name_j, r_j = guide_rects[j]
                area = _rect_intersection_area(r_i, r_j)
                if area > 4.0:
                    warnings.append(
                        {
                            "code": "guide_overlap",
                            "severity": "warning",
                            "elements": [name_i, name_j],
                            "overlap_area_pt2": round(area, 1),
                            "message": f"{name_i} and {name_j} overlap ({area:.1f} pt^2).",
                        }
                    )

    error_count = sum(1 for w in warnings if w.get("severity") == "error")
    warn_count = sum(1 for w in warnings if w.get("severity") == "warning")
    status = "errors" if error_count else ("warnings" if warn_count else "ok")

    total_series = sum(a["series_count"] for a in axes_summaries)
    titles = [a["title"] for a in axes_summaries if a["title"]]
    title_note = f", titled {', '.join(repr(t) for t in titles[:3])}" if titles else ""
    dpi_desc = (
        f"spec {spec_dpi:.0f} DPI, rendered {render_dpi:.0f} DPI"
        if render_dpi is not None and abs(render_dpi - spec_dpi) > 1e-3
        else f"{spec_dpi:.0f} DPI"
    )
    summary = (
        f"Figure ({size_in[0]:.2f}x{size_in[1]:.2f} in at {dpi_desc}, theme={theme_name}) "
        f"with {len(axes_summaries)} axes and {total_series} series{title_note}. "
        f"Layout check: {status} ({error_count} errors, {warn_count} warnings)."
    )

    figure_info: dict[str, Any] = {
        "schema_version": int(spec_doc.get("schema_version", 1)),
        "size_in": size_in,
        "size_pt": [round(fig_w, 2), round(fig_h, 2)],
        "dpi": spec_dpi,
        "spec_dpi": spec_dpi,
        "theme": theme_name,
        "text_mode": text_mode_raw,
        "axes_count": len(axes_summaries),
        "legend_count": len(legends),
        "colorbar_count": len(colorbars),
        "suptitle": suptitle_text,
    }
    if render_dpi is not None:
        figure_info["render_dpi"] = render_dpi

    return {
        "ok": error_count == 0,
        "status": status,
        "figure": figure_info,
        "axes": axes_summaries,
        "warnings": warnings,
        "summary": summary,
    }


def plotato_inspect(
    target: Figure | str | dict[str, Any],
    *,
    check_overlaps: bool = True,
    cvd: bool = False,
    journal: str | None = None,
    strict: bool = False,
    compact: bool = False,
) -> dict[str, Any]:
    """Inspect a Plotato ``Figure`` or ``FigureSpec`` JSON via the Rust layout solver.

    Parameters
    ----------
    target : Figure, str, or dict
        A live :class:`plotato.Figure`, a ``FigureSpec`` JSON string, or a
        parsed ``FigureSpec`` dict. (Cached ``figure_id`` strings are resolved
        through :class:`CodeModeServer` / MCP ``plotato_inspect``.)
    check_overlaps : bool, default True
        When True, checks canvas clipping, axes/guide overlaps, and x-tick crowding.
    cvd : bool, default False
        When True, runs the pure-Rust publication & CVD accessibility linter
        (:meth:`Figure.check`) and attaches the structured ``check`` report.
    journal : str, optional
        Optional target journal name (e.g. ``"nature"``, ``"science"``, ``"pnas"``,
        ``"cell"``, ``"ieee"``, ``"aps"``, ``"elsevier"``, ``"agu"``) for width
        and minimum font size validation via :meth:`Figure.check`.
    strict : bool, default False
        When True, warnings from Rust publication QA also fail ``ok``.
    compact : bool, default False
        When True, delegates directly to Rust ``plotato-mcp``'s concise token-efficient
        layout + QA inspection response.

    Returns
    -------
    dict of str to Any
        Structured layout inspection report containing ``ok``, ``status``, ``figure``,
        ``axes``, ``warnings``, ``summary``, and optional ``check`` QA details
        (or the concise Rust payload when ``compact=True``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.codemode import plotato_inspect
    >>> x = np.linspace(0.0, 6.0, 40)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x))
    >>> info = plotato_inspect(fig)
    >>> assert info["figure"]["axes_count"] == 1
    """
    chk = _require_bool(check_overlaps, "check_overlaps")
    cvd_flag = _require_bool(cvd, "cvd")
    strict_flag = _require_bool(strict, "strict")
    compact_flag = _require_bool(compact, "compact")
    journal_name = _require_str_or_none(journal, "journal")

    if isinstance(target, Figure):
        snap = target._snapshot_flushed_handle()
        spec_json = snap.to_json()
        if compact_flag:
            from plotato._plotato import mcp_inspect_spec_json

            return json.loads(
                mcp_inspect_spec_json(
                    spec_json,
                    cvd=cvd_flag,
                    journal=journal_name,
                    strict=strict_flag,
                    compact=True,
                )
            )
        spec_doc = json.loads(spec_json)
        layout_doc = json.loads(snap.layout_json())
        out = _inspect_from_docs(spec_doc, layout_doc, check_overlaps=chk)
        if cvd_flag or journal_name is not None or strict_flag:
            from .cvd import CheckReport

            report = CheckReport.from_json(
                snap.check_json(journal=journal_name, cvd=cvd_flag, strict=strict_flag)
            )
            out["check"] = report.to_dict()
            if not report.ok:
                out["ok"] = False
                out["status"] = "errors"
            elif report.warning_count > 0 and out["status"] == "ok":
                out["status"] = "warnings"
            out["summary"] = (
                f"{out['summary']} Publication check: score={report.score}/100 "
                f"({report.error_count} errors, {report.warning_count} warnings, {report.info_count} info)."
            )
        return out
    elif isinstance(target, dict):
        spec_str = json.dumps(target, separators=(",", ":"))
        if len(spec_str.encode("utf-8")) > _MAX_SPEC_BYTES:
            raise ValueError("FigureSpec JSON exceeds maximum allowed size (20 MiB).")
        if compact_flag:
            from plotato._plotato import mcp_inspect_spec_json

            return json.loads(
                mcp_inspect_spec_json(
                    spec_str,
                    cvd=cvd_flag,
                    journal=journal_name,
                    strict=strict_flag,
                    compact=True,
                )
            )
        fig = Figure.from_json(spec_str)
        spec_doc = json.loads(fig.to_json())
    elif isinstance(target, str):
        if len(target.encode("utf-8")) > _MAX_SPEC_BYTES:
            raise ValueError("FigureSpec JSON exceeds maximum allowed size (20 MiB).")
        spec_doc = json.loads(target)
        if not isinstance(spec_doc, dict):
            raise TypeError("FigureSpec JSON must decode to a JSON object.")
        if compact_flag:
            from plotato._plotato import mcp_inspect_spec_json

            return json.loads(
                mcp_inspect_spec_json(
                    target,
                    cvd=cvd_flag,
                    journal=journal_name,
                    strict=strict_flag,
                    compact=True,
                )
            )
        fig = Figure.from_json(target)
        spec_doc = json.loads(fig.to_json())
    else:
        raise TypeError(
            f"target must be a Figure, JSON str, or dict, got {type(target).__name__}"
        )

    layout_doc = json.loads(fig.layout_json())
    out = _inspect_from_docs(spec_doc, layout_doc, check_overlaps=chk)
    if cvd_flag or journal_name is not None or strict_flag:
        report = fig.check(journal=journal_name, cvd=cvd_flag, strict=strict_flag)
        out["check"] = report.to_dict()
        if not report.ok:
            out["ok"] = False
            out["status"] = "errors"
        elif report.warning_count > 0 and out["status"] == "ok":
            out["status"] = "warnings"
        out["summary"] = (
            f"{out['summary']} Publication check: score={report.score}/100 "
            f"({report.error_count} errors, {report.warning_count} warnings, {report.info_count} info)."
        )
    return out
