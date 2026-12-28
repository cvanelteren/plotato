"""Circos genomic ideogram normalization and plotting helpers for Plotato."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from .._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from ..axes import Axes

import numpy as np

from ..data import _to_numpy_1d
from ._common import (
    dataframe_to_records,
    opt_float,
    opt_str,
    pick_first_present,
    unwrap_axes,
)
from ._cytometry_circos_types import CircosLayout, _norm_color, _norm_float_1d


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
    name: str,
    length: float,
    color: ColorLike | ColorSequence | None = None,
    bands: Any = None,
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


def circos(
    ax: Axes,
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
    """Render a circular genomic Circos ideogram with concentric tracks and synteny ribbons.

    Arranges chromosome sectors around a unit circle with optional cytoband
    annotations, stacks inward concentric quantitative tracks (scatter, bar, or
    line), and connects inter- or intra-chromosomal genomic intervals with
    quadratic Bezier synteny or translocation ribbons.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the circular ideogram is rendered.
    chromosomes : Mapping, sequence, or DataFrame
        Chromosome/sector definitions in any of these formats:

        - ``{name: length}`` or ``{name: (length[, color[, bands]])}`` or
          ``{name: {"length": ..., "color": ..., "bands": ...}}``.
        - Sequence of ``(name, length[, color[, bands]])`` tuples or dicts with
          ``name``/``chrom`` and ``length``/``size`` keys.
        - pandas or Polars DataFrame with ``name``/``chrom`` and ``length``/``size``
          columns (and optional ``color``/``bands``).
    tracks : sequence of Mapping, optional
        Concentric inward data tracks. Each mapping accepts ``kind``
        (``'scatter'``, ``'bar'``, or ``'line'``), radial placement via
        ``radius=(r_inner, r_outer)``, ``r_inner``/``r_outer``, or auto-stacked
        ``height``, styling keys (``color``, ``alpha``, ``vmin``, ``vmax``,
        ``baseline``, ``marker_size``, ``bar_width_frac``, ``show_ring_guides``,
        ``label``), and data via ``points``/``data`` (records, DataFrame,
        ``(chrom, pos, value[, color])`` tuples, or ``{chrom: values}`` mapping).
    ribbons : sequence, DataFrame, or None, optional
        Synteny or structural-variant ribbons as dicts with keys
        ``src_chrom``/``chrom1``, ``src_start``/``start1``, ``src_end``/``end1``,
        ``dst_chrom``/``chrom2``, ``dst_start``/``start2``, ``dst_end``/``end2``
        (plus optional ``color``, ``alpha``, ``inverted``), or 6-to-9-element
        tuples ``(src_chrom, src_start, src_end, dst_chrom, dst_start, dst_end[, color[, alpha[, inverted]]])``.
    ideogram_r_inner : float, default 0.90
        Inner radius of the outer chromosome ideogram ring in normalized units.
    ideogram_r_outer : float, default 1.00
        Outer radius of the chromosome ideogram ring in normalized units.
    gap_deg : float, default 2.5
        Angular gap in degrees inserted between adjacent chromosome arcs.
    start_angle_deg : float, default 90.0
        Starting polar angle in degrees for the first chromosome (``90.0``
        begins at 12 o'clock).
    ribbon_radius : float, optional
        Anchor radius at which synteny ribbon endpoints attach. Defaults to
        just inside the innermost track (or ``ideogram_r_inner`` if no tracks).
    bezier_tension : float, default 0.18
        Radial control-point tension in ``[0, 1]`` controlling how tightly
        ribbons pull toward the circle center.
    ribbon_alpha : float, default 0.45
        Default fill opacity in ``[0, 1]`` for synteny ribbons.
    bezier_steps : int, default 28
        Number of segments used to discretize each Bezier ribbon boundary.
    tick_step : float, optional
        Coordinate interval between ideogram tick marks (auto-chosen when ``None``).
    show_ticks : bool, default True
        Whether to draw radial coordinate ticks along the outer ideogram ring.
    show_labels : bool, default True
        Whether to display chromosome names outside each ideogram arc.
    label_fontsize : float, default 8.5
        Font size in points for chromosome sector labels.
    tick_fontsize : float, default 6.2
        Font size in points for ideogram coordinate tick labels.
    legend : bool, default False
        Whether to display a legend when one or more tracks carry a ``label``.

    Returns
    -------
    CircosLayout
        TypedDict containing per-chromosome ``arcs``, ``ribbon_count``, and
        ``track_point_count``.

    Raises
    ------
    ValueError
        If chromosome or ribbon specifications lack required fields or tuple lengths.
    TypeError
        If track, chromosome, or ribbon entries have unsupported types.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(15)
    >>> chroms = [
    ...     ("chr1", 249.0, "#4E79A7"),
    ...     ("chr2", 243.0, "#F28E2B"),
    ...     ("chr3", 198.0, "#59A14F"),
    ...     ("chr4", 190.0, "#E15759"),
    ... ]
    >>> cnv_track = {
    ...     "kind": "bar",
    ...     "label": "Copy number log2 ratio",
    ...     "color": "#0072B2",
    ...     "data": {name: rng.normal(0.15, 0.55, 24) for name, _, _ in chroms},
    ... }
    >>> ribbons = [
    ...     ("chr1", 30.0, 75.0, "chr3", 50.0, 95.0, "#E15759"),
    ...     ("chr2", 110.0, 155.0, "chr4", 40.0, 82.0, "#59A14F"),
    ... ]
    >>> fig, ax = plt.subplots(figsize=(5.6, 5.6))
    >>> layout = plt.bio.circos(
    ...     ax,
    ...     chroms,
    ...     tracks=[cnv_track],
    ...     ribbons=ribbons,
    ...     gap_deg=3.5,
    ...     legend=True,
    ... )
    >>> fig.save("genomic_circos.svg")
    """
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
