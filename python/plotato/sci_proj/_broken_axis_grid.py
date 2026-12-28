"""Grid configuration, break-slash placement, and data helpers for broken axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._bridge import FigureBridge, axes_bridge, figure_bridge
from .._spec_tree import find_axes_spec as _find_ax_spec_by_id
from .._axes_helpers import _to_float_array
from ..axes import Axes
from ..colors import rgba_to_hex
from ..figure import AxesGrid
from ._broken_axis_segments import AxisSegment, _resolve_slash_font_size


def _apply_despine_to_grid(axs: AxesGrid, despine: bool | None) -> None:
    if despine is True:
        for ax in axs.flat:
            ax.format(spines={"top": False, "right": False})
    elif despine is False:
        for ax in axs.flat:
            ax.format(spines=True)


def _apply_custom_tilt_slashes(
    bridge: FigureBridge,
    axs: AxesGrid,
    x_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    y_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    *,
    slash_d: float,
    tilt: float,
) -> None:
    fs = _resolve_slash_font_size(slash_d)
    if fs is None:
        return
    spec_doc = bridge.spec_meta()
    theme_doc = spec_doc.get("theme") or {}
    default_spines = theme_doc.get("axes_spines") or {
        "left": True,
        "right": True,
        "top": True,
        "bottom": True,
    }
    raw_ec = theme_doc.get("axes_edgecolor")
    if isinstance(raw_ec, Mapping):
        rgba = (
            float(raw_ec.get("r", 0)),
            float(raw_ec.get("g", 0)),
            float(raw_ec.get("b", 0)),
            float(raw_ec.get("a", 1)),
        )
        ec_hex = rgba_to_hex(rgba, include_alpha=(rgba[3] < 0.999))
    elif isinstance(raw_ec, str):
        ec_hex = raw_ec
    else:
        ec_hex = "#000000"

    nrows, ncols = axs.shape
    rot_x = 45.0 - float(tilt)
    rot_y = 75.0 - float(tilt)

    for r in range(nrows):
        for c in range(ncols):
            ax = axs[r, c]
            ax_doc = _find_ax_spec_by_id(spec_doc, ax._id) or {}
            spines = (ax_doc.get("config") or {}).get("spines") or default_spines
            if x_tuples is not None and ncols > 1:
                for has_gap, along in ((c + 1 < ncols, 1.0), (c > 0, 0.0)):
                    if not has_gap:
                        continue
                    for visible, across in (
                        (bool(spines.get("bottom", True)), 0.0),
                        (bool(spines.get("top", True)), 1.0),
                    ):
                        if visible:
                            axes_bridge(ax).add_annotation(
                                "/",
                                along,
                                across,
                                color=ec_hex,
                                font_size=fs,
                                align="center",
                                valign="center",
                                in_axes_fraction=True,
                                rotation_deg=rot_x,
                            )
            if y_tuples is not None and nrows > 1:
                for has_gap, along in ((r + 1 < nrows, 0.0), (r > 0, 1.0)):
                    if not has_gap:
                        continue
                    for visible, across in (
                        (bool(spines.get("left", True)), 0.0),
                        (bool(spines.get("right", True)), 1.0),
                    ):
                        if visible:
                            axes_bridge(ax).add_annotation(
                                "/",
                                across,
                                along,
                                color=ec_hex,
                                font_size=fs,
                                align="center",
                                valign="center",
                                in_axes_fraction=True,
                                rotation_deg=rot_y,
                            )


def _configure_grid_broken_axes(
    bridge: FigureBridge,
    axs: AxesGrid,
    x_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    y_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    *,
    diagonal_slash_size: float,
    apply_ratios: bool,
) -> None:
    nrows, ncols = axs.shape

    def _cfg(axis: str, slash: float, ratios: bool) -> None:
        tuples = x_tuples if axis == "x" else y_tuples
        assert tuples is not None
        for i in range(nrows if axis == "x" else ncols):
            ids = (
                [axs[i, c]._id for c in range(ncols)]
                if axis == "x"
                else [axs[r, i]._id for r in range(nrows)]
            )
            bridge.call(
                "configure_broken_axes",
                ids,
                tuples,
                axis=axis,
                diagonal_slash_size=slash,
                apply_ratios=(i == 0 and ratios),
            )

    if x_tuples is not None and y_tuples is not None:
        _cfg("x", 0.0, apply_ratios)
        _cfg("y", diagonal_slash_size, apply_ratios)
        _cfg("x", diagonal_slash_size, False)
    elif x_tuples is not None:
        _cfg("x", diagonal_slash_size, apply_ratios)
    elif y_tuples is not None:
        _cfg("y", diagonal_slash_size, apply_ratios)


def _snapshot_axes_annotations(
    bridge: FigureBridge, axs: AxesGrid
) -> dict[int, list[dict[str, object]]]:
    spec_doc = bridge.spec_meta()
    out: dict[int, list[dict[str, object]]] = {}
    for ax in axs.flat:
        ax_doc = _find_ax_spec_by_id(spec_doc, ax._id)
        anns = ax_doc.get("annotations") if isinstance(ax_doc, dict) else None
        out[ax._id] = list(anns) if isinstance(anns, list) else []
    return out


def _configure_broken_grid_with_options(
    bridge_or_owner: object,
    axs: AxesGrid,
    x_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    y_tuples: list[tuple[float, float] | tuple[float, float, float]] | None,
    *,
    slash_d: float,
    tilt: float | None,
    despine: bool | None,
    apply_ratios: bool,
) -> dict[int, list[dict[str, object]]]:
    bridge = figure_bridge(bridge_or_owner)
    _apply_despine_to_grid(axs, despine)
    pre_counts: dict[int, int] | None = None
    if slash_d > 0.0:
        pre_anns = _snapshot_axes_annotations(bridge, axs)
        pre_counts = {aid: len(anns) for aid, anns in pre_anns.items()}
    if tilt is not None:
        _configure_grid_broken_axes(
            bridge,
            axs,
            x_tuples,
            y_tuples,
            diagonal_slash_size=0.0,
            apply_ratios=apply_ratios,
        )
        _apply_custom_tilt_slashes(
            bridge, axs, x_tuples, y_tuples, slash_d=slash_d, tilt=tilt
        )
    else:
        _configure_grid_broken_axes(
            bridge,
            axs,
            x_tuples,
            y_tuples,
            diagonal_slash_size=slash_d,
            apply_ratios=apply_ratios,
        )
    if pre_counts is None:
        return {ax._id: [] for ax in axs.flat}
    post_anns = _snapshot_axes_annotations(bridge, axs)
    return {
        ax._id: list(post_anns.get(ax._id, ())[pre_counts.get(ax._id, 0) :])
        for ax in axs.flat
    }


def _is_tabular_data_obj(obj: object) -> bool:
    return obj is not None and (
        hasattr(obj, "data_vars")
        or (
            hasattr(obj, "columns")
            and (hasattr(obj, "iloc") or hasattr(obj, "get_column"))
        )
    )


def _resolve_2d_labels(raw_y: Any, eff_label: Any, n_cols: int) -> list[str | None]:
    if isinstance(eff_label, (list, tuple)):
        return [str(v) if v is not None else None for v in eff_label]
    if eff_label is None and hasattr(raw_y, "columns"):
        return [str(cn) for cn in raw_y.columns]
    return [
        str(eff_label) if (eff_label is not None and i == 0) else None
        for i in range(n_cols)
    ]


def _resolve_scatter_sizes(
    eff_s: object,
    *,
    area_size: bool | None,
    absolute_size: bool | None,
    smin: float | None,
    smax: float | None,
    default_ms: float,
) -> tuple[Any, bool]:
    if eff_s is None:
        return default_ms**2, True
    s_arr = _to_float_array(eff_s)
    eff_area = True if area_size is None else bool(area_size)
    finite_s = s_arr[np.isfinite(s_arr)]
    s_min_d = float(np.min(finite_s)) if finite_s.size else 0.0
    s_max_d = float(np.max(finite_s)) if finite_s.size else 0.0
    if absolute_size is not None:
        rescale = (not bool(absolute_size)) or (smin is not None) or (smax is not None)
    elif smin is not None or smax is not None:
        rescale = True
    elif not eff_area:
        rescale = False
    else:
        rescale = s_arr.size > 1 and s_max_d <= 1.0 + 1e-12 and s_min_d >= 0.0
    if rescale and finite_s.size and s_max_d > s_min_d:
        lo_s = 1.0 if smin is None else float(smin)
        hi_s = (
            (default_ms**2 if eff_area else default_ms) if smax is None else float(smax)
        )
        s_arr = lo_s + (s_arr - s_min_d) / (s_max_d - s_min_d) * (hi_s - lo_s)
    if not eff_area:
        s_arr = np.square(s_arr)
    return s_arr, np.ndim(s_arr) == 0


def _map_frac_span_to_segments(
    f_lo: float, f_hi: float, ratios: Sequence[float]
) -> list[tuple[int, float, float]]:
    lo, hi = max(0.0, min(1.0, float(f_lo))), max(0.0, min(1.0, float(f_hi)))
    if hi < lo:
        lo, hi = hi, lo
    total = float(sum(ratios))
    if total <= 0.0:
        return []
    out: list[tuple[int, float, float]] = []
    acc = 0.0
    for idx, r in enumerate(ratios):
        span = float(r) / total
        seg_start, seg_end = acc, acc + span
        acc = seg_end
        if span <= 0.0:
            continue
        ov_lo, ov_hi = max(lo, seg_start), min(hi, seg_end)
        if ov_hi > ov_lo or (
            ov_hi == ov_lo and hi == lo and seg_start <= lo <= seg_end
        ):
            out.append(
                (
                    idx,
                    max(0.0, min(1.0, (ov_lo - seg_start) / span)),
                    max(0.0, min(1.0, (ov_hi - seg_start) / span)),
                )
            )
    return out


def _sync_python_axes_limits(
    axs: AxesGrid,
    x_segs: list[AxisSegment] | None,
    y_segs: list[AxisSegment] | None,
    *,
    x_dt: bool,
    y_dt: bool,
) -> None:
    def _apply_axis(ax: Axes, seg: AxisSegment, is_dt: bool, axis: str) -> None:
        lo, hi = seg.bounds
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        ax._format_meta[f"{axis}lim"] = (lo, hi)
        setattr(ax, f"_user_{axis}lim", True)
        setattr(ax, f"_invert_{axis}", seg.is_descending)
        setattr(ax, f"_user_invert_{axis}", True)
        setattr(ax, f"_auto_inverted_{axis}", False)
        if is_dt:
            setattr(ax, f"_is_datetime_{axis}", True)
            axes_bridge(ax).format(**{f"{axis}scale": "datetime"})

    nrows, ncols = axs.shape
    for r in range(nrows):
        for c_idx in range(ncols):
            ax = axs[r, c_idx]
            if x_segs is not None:
                _apply_axis(ax, x_segs[c_idx], x_dt, "x")
            if y_segs is not None:
                _apply_axis(ax, y_segs[r], y_dt, "y")
