"""Circos genomic ideograms and flow-cytometry polygon gating wrappers for Plotato.

High-level, NumPy/Pandas/Polars-friendly Python interfaces backed by
``plotato._plotato`` Rust core primitives (``add_circos_ideogram`` and
``add_cytometry_gate``), ensuring identical rendering across all backends.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, TypedDict

import numpy as np
from numpy.typing import NDArray

from ..colors import resolve_cmap_name
from ..data import _is_pandas_dataframe, _is_polars_dataframe, _to_numpy_1d
from ._common import (
    apply_axes_post,
    coerce_1d_float64,
    dataframe_to_records,
    normalize_color_str,
    opt_float,
    opt_int,
    opt_str,
    pick_first_present,
    unwrap_axes,
    unwrap_container,
)

__all__ = [
    "CircosArcLayout",
    "CircosLayout",
    "CircosTrackKind",
    "CytometryGateResult",
    "CytometryPlotMode",
    "LogicleParams",
    "circos",
    "cytometry_gate",
]

CircosTrackKind = Literal["scatter", "bar", "line"]
CytometryPlotMode = Literal["scatter", "hexbin", "overlay_only"]


class LogicleParams(TypedDict, total=False):
    """Parameters for the Parks / Moore / Roederer Logicle biexponential transform."""

    t: float
    m: float
    w: float
    a: float


class CircosArcLayout(TypedDict):
    """Computed angular span for one chromosome sector in a Circos plot."""

    chrom_idx: int
    name: str
    length: float
    theta_start: float
    theta_end: float


class CircosLayout(TypedDict):
    """Layout summary returned by :func:`circos`."""

    arcs: list[CircosArcLayout]
    ribbon_count: int
    track_point_count: int


class CytometryGateResult(TypedDict):
    """Summary statistics and boolean membership mask returned by :func:`cytometry_gate`."""

    total_events: int
    gated_events: int
    gated_pct: float
    centroid: tuple[float, float]
    inside_mask: NDArray[np.bool_]


def _norm_color(color: Any) -> str | None:
    return normalize_color_str(color, strip_empty=True)


def _norm_float_1d(
    values: Any, *, data: Any = None, name: str = "values"
) -> NDArray[np.float64]:
    return coerce_1d_float64(
        values, data=data, name=name, allow_scalar=True, ravel_nd=True
    )


def _normalize_polygon_2d(polygon: Any) -> NDArray[np.float64]:
    """Coerce polygon vertices (ndarray, sequence of pairs, DataFrame, or dict) to ``(N, 2)`` float64."""
    if polygon is None:
        raise ValueError("'polygon' must not be None")
    polygon = unwrap_container(polygon, unwrap_pint=False)

    if isinstance(polygon, Mapping):
        if "x" in polygon and "y" in polygon:
            xs = _norm_float_1d(polygon["x"], name="polygon['x']")
            ys = _norm_float_1d(polygon["y"], name="polygon['y']")
            if xs.size != ys.size:
                raise ValueError(
                    f"polygon x length ({xs.size}) != y length ({ys.size})"
                )
            return np.ascontiguousarray(np.column_stack((xs, ys)), dtype=np.float64)
        raise ValueError("polygon mapping must contain 'x' and 'y' sequences")

    if _is_polars_dataframe(polygon) or _is_pandas_dataframe(polygon):
        cols = list(polygon.columns)
        if "x" in cols and "y" in cols:
            xs = _norm_float_1d("x", data=polygon, name="polygon['x']")
            ys = _norm_float_1d("y", data=polygon, name="polygon['y']")
            return np.ascontiguousarray(np.column_stack((xs, ys)), dtype=np.float64)
        if len(cols) == 2:
            return np.ascontiguousarray(polygon.to_numpy(), dtype=np.float64)
        raise ValueError(
            f"polygon DataFrame must have 2 columns or 'x'/'y' columns, got {cols!r}"
        )

    arr = np.asarray(polygon, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"polygon vertices must have shape (N, 2), got {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _normalize_bands(
    bands: Any,
) -> list[dict[str, Any] | tuple[float, float, str | None]]:
    if bands is None:
        return []
    records = dataframe_to_records(bands)
    items = records if records is not None else bands
    out: list[dict[str, Any] | tuple[float, float, str | None]] = []
    for item in items:
        if isinstance(item, Mapping):
            entry: dict[str, Any] = {
                "start": float(item["start"]),
                "end": float(item["end"]),
            }
            if item.get("name") is not None:
                entry["name"] = str(item["name"])
            if (col := _norm_color(item.get("color"))) is not None:
                entry["color"] = col
            out.append(entry)
        elif isinstance(item, (tuple, list)):
            if len(item) == 2:
                out.append((float(item[0]), float(item[1]), None))
            elif len(item) == 3:
                out.append((float(item[0]), float(item[1]), _norm_color(item[2])))
            elif len(item) >= 4:
                out.append(
                    {
                        "start": float(item[0]),
                        "end": float(item[1]),
                        "name": opt_str(item[2]),
                        "color": _norm_color(item[3]),
                    }
                )
            else:
                raise ValueError(f"invalid cytoband tuple length {len(item)}")
        else:
            raise TypeError(f"unsupported cytoband entry type: {type(item).__name__}")
    return out


def _chrom_entry(
    name: str, length: float, color: Any = None, bands: Any = None
) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": name, "length": length}
    if (col := _norm_color(color)) is not None:
        entry["color"] = col
    if bands is not None:
        entry["bands"] = _normalize_bands(bands)
    return entry


def _normalize_chromosomes(
    chromosomes: Any,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[int, float]]:
    if chromosomes is None:
        return [], {}, {}

    parsed: list[dict[str, Any]] = []
    if isinstance(chromosomes, Mapping):
        for name, spec in chromosomes.items():
            if isinstance(spec, Mapping):
                length = float(pick_first_present(spec, ("length", "size", "len")))
                parsed.append(
                    _chrom_entry(
                        str(name), length, spec.get("color"), spec.get("bands")
                    )
                )
            elif isinstance(spec, (tuple, list)):
                parsed.append(
                    _chrom_entry(
                        str(name),
                        float(spec[0]),
                        spec[1] if len(spec) >= 2 else None,
                        spec[2] if len(spec) >= 3 else None,
                    )
                )
            else:
                parsed.append({"name": str(name), "length": float(spec)})
    else:
        records = dataframe_to_records(chromosomes)
        items = records if records is not None else chromosomes
        for idx, item in enumerate(items):
            if isinstance(item, Mapping):
                raw_name = pick_first_present(
                    item, ("name", "chrom", "chr", "chromosome", "sector")
                )
                raw_len = pick_first_present(item, ("length", "size", "len"))
                if raw_name is None or raw_len is None:
                    raise ValueError(
                        f"chromosome mapping at index {idx} requires 'name' and 'length'"
                    )
                parsed.append(
                    _chrom_entry(
                        str(raw_name),
                        float(raw_len),
                        item.get("color"),
                        item.get("bands"),
                    )
                )
            elif isinstance(item, (tuple, list)):
                if len(item) < 2:
                    raise ValueError(
                        f"chromosome tuple at index {idx} requires at least (name, length)"
                    )
                parsed.append(
                    _chrom_entry(
                        str(item[0]),
                        float(item[1]),
                        item[2] if len(item) >= 3 else None,
                        item[3] if len(item) >= 4 else None,
                    )
                )
            else:
                raise TypeError(
                    f"unsupported chromosome item at index {idx}: {type(item).__name__}"
                )

    name_to_idx: dict[str, int] = {}
    len_by_idx: dict[int, float] = {}
    for idx, ch in enumerate(parsed):
        name_to_idx.setdefault(ch["name"], idx)
        len_by_idx[idx] = float(ch["length"])
    return parsed, name_to_idx, len_by_idx


def _resolve_chrom_ref(ref: Any, name_to_idx: Mapping[str, int]) -> int | None:
    if isinstance(ref, bool):
        return None
    if isinstance(ref, (int, np.integer)):
        return int(ref) if int(ref) >= 0 else None
    if isinstance(ref, str):
        return name_to_idx.get(ref)
    if isinstance(ref, (float, np.floating)):
        return (
            int(ref)
            if np.isfinite(ref) and float(ref).is_integer() and ref >= 0
            else None
        )
    return name_to_idx.get(str(ref))


def _is_single_color(obj: Any) -> bool:
    if obj is None or isinstance(obj, str):
        return True
    if isinstance(obj, (tuple, list, np.ndarray)) and len(obj) in (3, 4):
        return all(isinstance(v, (int, float, np.number)) for v in obj)
    return False


def _point_from_mapping(
    row: Mapping[str, Any], name_to_idx: Mapping[str, int]
) -> tuple[int, float, float] | tuple[int, float, float, str | None] | None:
    c_idx = _resolve_chrom_ref(
        pick_first_present(row, ("chrom_idx", "chrom", "chr", "chromosome")),
        name_to_idx,
    )
    pos = pick_first_present(row, ("pos", "position", "start", "x"))
    val = pick_first_present(row, ("value", "val", "score", "y"))
    if c_idx is None or pos is None or val is None:
        return None
    col = _norm_color(row.get("color"))
    return (
        (c_idx, float(pos), float(val), col)
        if col is not None
        else (c_idx, float(pos), float(val))
    )


def _normalize_track_points(
    trk: Mapping[str, Any],
    name_to_idx: Mapping[str, int],
    len_by_idx: Mapping[int, float],
) -> list[tuple[int, float, float] | tuple[int, float, float, str | None]]:
    out: list[tuple[int, float, float] | tuple[int, float, float, str | None]] = []
    raw_source = trk["points"] if "points" in trk else trk.get("data")
    if raw_source is None and (
        any(k in trk for k in ("chrom_idx", "chrom", "chr"))
        and "pos" in trk
        and "value" in trk
    ):
        trk_col = trk.get("color")
        raw_source = {
            "chrom": pick_first_present(trk, ("chrom_idx", "chrom", "chr")),
            "pos": trk["pos"],
            "value": trk["value"],
            "color": None if _is_single_color(trk_col) else trk_col,
        }
    if raw_source is None:
        return out

    records = dataframe_to_records(raw_source)
    if records is not None:
        return [
            pt
            for row in records
            if (pt := _point_from_mapping(row, name_to_idx)) is not None
        ]

    if isinstance(raw_source, Mapping):
        if "pos" in raw_source and "value" in raw_source:
            chroms = _to_numpy_1d(
                pick_first_present(raw_source, ("chrom_idx", "chrom", "chr"))
            )
            poss = _norm_float_1d(raw_source["pos"], name="pos")
            vals = _norm_float_1d(raw_source["value"], name="value")
            col_arr = (
                _to_numpy_1d(raw_source["color"])
                if raw_source.get("color") is not None
                else None
            )
            for i in range(min(len(chroms), len(poss), len(vals))):
                c_idx = _resolve_chrom_ref(chroms[i], name_to_idx)
                if c_idx is None:
                    continue
                if col_arr is not None and i < len(col_arr) and col_arr[i] is not None:
                    out.append(
                        (c_idx, float(poss[i]), float(vals[i]), _norm_color(col_arr[i]))
                    )
                else:
                    out.append((c_idx, float(poss[i]), float(vals[i])))
            return out

        for c_ref, item in raw_source.items():
            c_idx = _resolve_chrom_ref(c_ref, name_to_idx)
            if c_idx is None:
                continue
            if isinstance(item, tuple) and len(item) == 2:
                poss = _norm_float_1d(item[0], name="pos")
                vals = _norm_float_1d(item[1], name="value")
            else:
                vals = _norm_float_1d(item, name="value")
                c_len = len_by_idx.get(c_idx, 1.0)
                poss = (
                    np.array([0.5 * c_len], dtype=np.float64)
                    if vals.size <= 1
                    else np.linspace(
                        0.0, c_len, vals.size, endpoint=True, dtype=np.float64
                    )
                )
            for i in range(min(poss.size, vals.size)):
                out.append((c_idx, float(poss[i]), float(vals[i])))
        return out

    for pt in raw_source:
        if isinstance(pt, Mapping):
            if (parsed := _point_from_mapping(pt, name_to_idx)) is not None:
                out.append(parsed)
        elif isinstance(pt, (tuple, list)) and len(pt) >= 3:
            c_idx = _resolve_chrom_ref(pt[0], name_to_idx)
            if c_idx is None:
                continue
            if len(pt) >= 4 and pt[3] is not None:
                out.append((c_idx, float(pt[1]), float(pt[2]), _norm_color(pt[3])))
            else:
                out.append((c_idx, float(pt[1]), float(pt[2])))
        else:
            raise TypeError(f"unsupported track point type: {type(pt).__name__}")
    return out


def _normalize_tracks(
    tracks: Sequence[Mapping[str, Any]] | None,
    name_to_idx: Mapping[str, int],
    len_by_idx: Mapping[int, float],
    ideogram_r_inner: float,
) -> list[dict[str, Any]] | None:
    if tracks is None:
        return None

    r_cursor = float(ideogram_r_inner) - 0.03
    out: list[dict[str, Any]] = []
    for trk in tracks:
        if not isinstance(trk, Mapping):
            raise TypeError(
                f"each circos track must be a mapping, got {type(trk).__name__}"
            )
        height = float(trk.get("height", 0.13))
        if trk.get("radius") is not None:
            r_inner, r_outer = float(trk["radius"][0]), float(trk["radius"][1])
        elif "r_inner" in trk and "r_outer" in trk:
            r_inner, r_outer = float(trk["r_inner"]), float(trk["r_outer"])
        elif "r_outer" in trk:
            r_outer = float(trk["r_outer"])
            r_inner = max(0.05, r_outer - height)
        elif "r_inner" in trk:
            r_inner = float(trk["r_inner"])
            r_outer = r_inner + height
        else:
            r_outer = max(0.08, r_cursor)
            r_inner = max(0.05, r_outer - height)
        r_cursor = r_inner - 0.025

        norm_trk: dict[str, Any] = {
            "kind": str(trk.get("kind", trk.get("type", "scatter"))).strip().lower(),
            "r_inner": r_inner,
            "r_outer": r_outer,
            "points": _normalize_track_points(trk, name_to_idx, len_by_idx),
        }
        for key in ("vmin", "vmax", "baseline", "bar_width_frac", "alpha"):
            if trk.get(key) is not None:
                norm_trk[key] = float(trk[key])
        if (ms := trk.get("marker_size", trk.get("s"))) is not None:
            norm_trk["marker_size"] = float(ms)
        if (
            _is_single_color(trk.get("color"))
            and (col := _norm_color(trk.get("color"))) is not None
        ):
            norm_trk["color"] = col
        if trk.get("show_ring_guides") is not None:
            norm_trk["show_ring_guides"] = bool(trk["show_ring_guides"])
        if trk.get("label") is not None:
            norm_trk["label"] = str(trk["label"])
        out.append(norm_trk)
    return out


def _normalize_ribbons(
    ribbons: Any, name_to_idx: Mapping[str, int]
) -> list[dict[str, Any]] | None:
    if ribbons is None:
        return None
    records = dataframe_to_records(ribbons)
    items = records if records is not None else ribbons
    out: list[dict[str, Any]] = []

    for idx, item in enumerate(items):
        if isinstance(item, Mapping):
            sc = _resolve_chrom_ref(
                pick_first_present(item, ("src_chrom", "chrom1", "source", "src")),
                name_to_idx,
            )
            dc = _resolve_chrom_ref(
                pick_first_present(item, ("dst_chrom", "chrom2", "target", "dst")),
                name_to_idx,
            )
            ss = pick_first_present(item, ("src_start", "start1"))
            se = pick_first_present(item, ("src_end", "end1"))
            ds = pick_first_present(item, ("dst_start", "start2"))
            de = pick_first_present(item, ("dst_end", "end2"))
            if sc is None or dc is None or None in (ss, se, ds, de):
                continue
            col, alpha_v, inv_v = (
                item.get("color"),
                item.get("alpha"),
                item.get("inverted"),
            )
        elif isinstance(item, (tuple, list)):
            if len(item) < 6:
                raise ValueError(
                    f"synteny ribbon tuple at index {idx} requires at least 6 items"
                )
            sc = _resolve_chrom_ref(item[0], name_to_idx)
            dc = _resolve_chrom_ref(item[3], name_to_idx)
            if sc is None or dc is None:
                continue
            ss, se, ds, de = item[1], item[2], item[4], item[5]
            col = item[6] if len(item) >= 7 else None
            alpha_v = item[7] if len(item) >= 8 else None
            inv_v = item[8] if len(item) >= 9 else None
        else:
            raise TypeError(
                f"unsupported synteny ribbon at index {idx}: {type(item).__name__}"
            )

        rib: dict[str, Any] = {
            "src_chrom": sc,
            "src_start": float(ss),
            "src_end": float(se),
            "dst_chrom": dc,
            "dst_start": float(ds),
            "dst_end": float(de),
        }
        if (norm_col := _norm_color(col)) is not None:
            rib["color"] = norm_col
        if alpha_v is not None:
            rib["alpha"] = float(alpha_v)
        if inv_v is not None:
            rib["inverted"] = bool(inv_v)
        out.append(rib)
    return out


def _normalize_logicle_spec(
    spec: bool | Mapping[str, float] | Sequence[float] | None,
) -> bool | dict[str, float] | tuple[float, ...] | None:
    if spec is None or spec is False:
        return None
    if spec is True:
        return True
    if isinstance(spec, Mapping):
        return {str(k): float(v) for k, v in spec.items() if v is not None}
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        return tuple(float(v) for v in spec)
    raise TypeError(
        "logicle specification must be bool, Mapping ({t, m, w, a}), or tuple (t, m, w, a)"
    )


def circos(
    ax: Any,
    chromosomes: Any,
    *,
    tracks: Sequence[Mapping[str, Any]] | None = None,
    ribbons: Any = None,
    ideogram_r_inner: float = 0.90,
    ideogram_r_outer: float = 1.00,
    gap_deg: float = 2.5,
    start_angle_deg: float = 90.0,
    ribbon_radius: float | None = None,
    bezier_tension: float = 0.18,
    ribbon_alpha: float = 0.45,
    bezier_steps: int = 28,
    tick_step: float | None = None,
    show_ticks: bool = True,
    show_labels: bool = True,
    label_fontsize: float = 8.5,
    tick_fontsize: float = 6.2,
    legend: bool = False,
) -> CircosLayout:
    """Render a circular genomic Circos ideogram with concentric tracks and synteny ribbons."""
    handle, axes_id = unwrap_axes(ax)
    parsed_chroms, name_to_idx, len_by_idx = _normalize_chromosomes(chromosomes)
    parsed_tracks = _normalize_tracks(
        tracks, name_to_idx, len_by_idx, float(ideogram_r_inner)
    )
    parsed_ribbons = _normalize_ribbons(ribbons, name_to_idx)

    layout = handle.add_circos_ideogram(
        axes_id,
        parsed_chroms,
        tracks=parsed_tracks,
        ribbons=parsed_ribbons,
        ideogram_r_inner=float(ideogram_r_inner),
        ideogram_r_outer=float(ideogram_r_outer),
        gap_deg=float(gap_deg),
        start_angle_deg=float(start_angle_deg),
        ribbon_radius=opt_float(ribbon_radius),
        bezier_tension=float(bezier_tension),
        ribbon_alpha=float(ribbon_alpha),
        bezier_steps=int(bezier_steps),
        tick_step=opt_float(tick_step),
        show_ticks=bool(show_ticks),
        show_labels=bool(show_labels),
        label_fontsize=float(label_fontsize),
        tick_fontsize=float(tick_fontsize),
    )

    if legend and parsed_tracks and any(t.get("label") for t in parsed_tracks):
        ax.legend()

    return layout


def cytometry_gate(
    ax: Any,
    x: Any,
    y: Any,
    polygon: Any,
    *,
    data: Any = None,
    label: str | None = None,
    logicle: bool | Mapping[str, float] | Sequence[float] = False,
    x_logicle: bool | Mapping[str, float] | Sequence[float] | None = None,
    y_logicle: bool | Mapping[str, float] | Sequence[float] | None = None,
    transform_gate_vertices: bool = False,
    plot_mode: CytometryPlotMode | str = "scatter",
    gate_edgecolor: Any = None,
    gate_facecolor: Any = None,
    gate_fill_alpha: float = 0.14,
    gate_linewidth: float = 1.7,
    gate_linestyle: str = "-",
    gated_color: Any = None,
    ungated_color: Any = None,
    marker_size: float = 8.0,
    point_alpha: float = 0.62,
    hexbin_gridsize: int = 40,
    hexbin_colormap: Any = "viridis",
    show_counts: bool = False,
    label_fontsize: float = 8.8,
    show_legend: bool = True,
    zorder: int | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
) -> CytometryGateResult:
    """Plot flow-cytometry events with a polygon gate and gated percentage annotation."""
    handle, axes_id = unwrap_axes(ax)
    res = handle.add_cytometry_gate(
        axes_id,
        _norm_float_1d(x, data=data, name="x"),
        _norm_float_1d(y, data=data, name="y"),
        _normalize_polygon_2d(polygon),
        gate_name=opt_str(label),
        plot_mode=str(plot_mode),
        x_logicle=_normalize_logicle_spec(logicle if x_logicle is None else x_logicle),
        y_logicle=_normalize_logicle_spec(logicle if y_logicle is None else y_logicle),
        transform_gate_vertices=bool(transform_gate_vertices),
        gate_edgecolor=_norm_color(gate_edgecolor),
        gate_facecolor=_norm_color(gate_facecolor),
        gate_fill_alpha=float(gate_fill_alpha),
        gate_linewidth=float(gate_linewidth),
        gate_linestyle=str(gate_linestyle),
        gated_color=_norm_color(gated_color),
        ungated_color=_norm_color(ungated_color),
        marker_size=float(marker_size),
        point_alpha=float(point_alpha),
        hexbin_gridsize=int(hexbin_gridsize),
        hexbin_colormap=resolve_cmap_name(hexbin_colormap) or "viridis",
        show_counts=bool(show_counts),
        label_fontsize=float(label_fontsize),
        show_legend=bool(show_legend),
        zorder=opt_int(zorder),
    )

    apply_axes_post(ax, xlabel=xlabel, ylabel=ylabel, title=title)
    return {
        "total_events": int(res["total_events"]),
        "gated_events": int(res["gated_events"]),
        "gated_pct": float(res["gated_pct"]),
        "centroid": (float(res["centroid"][0]), float(res["centroid"][1])),
        "inside_mask": np.asarray(res["inside_mask"], dtype=np.bool_),
    }
