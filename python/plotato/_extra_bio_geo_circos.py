"""Circos plot and BED sector helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._extra_helpers import (
    _annular_sector_poly,
    _arc_pts,
    _pick_colors,
    _quad_bezier_pts,
)
from .colors import Colormap
from .data import finite_runs as _finite_runs

_GEO_PROJECTION_ALIASES: dict[str, str] = {
    "pcarree": "platecarree",
    "cyl": "platecarree",
    "platecarree": "platecarree",
    "plate_carree": "platecarree",
    "plate-carree": "platecarree",
    "equirectangular": "platecarree",
    "merc": "mercator",
    "mercator": "mercator",
    "robin": "robinson",
    "robinson": "robinson",
    "moll": "mollweide",
    "mollweide": "mollweide",
    "ortho": "orthographic",
    "orthographic": "orthographic",
    "eqearth": "equal_earth",
    "equal_earth": "equal_earth",
    "equalearth": "equal_earth",
    "equal-earth": "equal_earth",
    "hammer": "hammer",
    "aitoff": "aitoff",
    "sinu": "sinusoidal",
    "sinusoidal": "sinusoidal",
    "eck4": "eckert4",
    "eckert4": "eckert4",
    "eckert_iv": "eckert4",
    "npstere": "npstere",
    "spstere": "spstere",
    "globe": "globe",
}


def _normalize_sectors(sectors: Any) -> list[tuple[str, float]]:
    if isinstance(sectors, Mapping):
        out = [(str(k), float(v)) for k, v in sectors.items()]
    else:
        out = []
        for item in sectors:
            if isinstance(item, Mapping):
                name = str(item["name"])
                length = float(
                    item.get("length", item.get("size", item.get("end", 1.0)))
                )
                out.append((name, length))
            else:
                out.append((str(item[0]), float(item[1])))
    return [(nm, max(0.0, ln)) for nm, ln in out]


def _parse_bed_record(rec: Any) -> tuple[str, float, float, str, float, str | None]:
    if isinstance(rec, Mapping):
        chrom = str(rec.get("chrom", rec.get("sector", rec.get("chr", ""))))
        start = float(rec["start"])
        end = float(rec["end"])
        name = str(rec.get("name", ""))
        score = float(rec.get("score", 1.0))
        color = str(rec["color"]) if rec.get("color") is not None else None
        return chrom, start, end, name, score, color
    chrom = str(rec[0])
    start = float(rec[1])
    end = float(rec[2])
    name = str(rec[3]) if len(rec) >= 4 and rec[3] is not None else ""
    score = float(rec[4]) if len(rec) >= 5 and rec[4] is not None else 1.0
    color = (
        str(rec[5])
        if len(rec) >= 6 and isinstance(rec[5], str) and rec[5].startswith("#")
        else None
    )
    return chrom, start, end, name, score, color


def circos(
    ax: Axes,
    sectors: Any,
    tracks: Sequence[Mapping[str, Any]] | None = None,
    links: Sequence[Any] | None = None,
    gap_deg: float = 3.0,
    colors: ColorLike | ColorSequence | None = None,
    fontsize: float = 8.0,
) -> object:
    """Draw a circular multi-sector genomic Circos plot with ideogram, tracks, and Bezier links.

    Renders an outer colored chromosome/sector ideogram ring, stacks optional
    concentric inward tracks (``'line'``, ``'scatter'``, ``'bar'``,
    ``'heatmap'``, or ``'bed'``), and connects genomic positions or intervals
    with inner quadratic-Bezier curves or filled ribbons.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the circular Circos diagram is rendered.
    sectors : Mapping, sequence of (name, length), or sequence of dict
        Chromosome or genomic sector definitions in any of these formats:

        - ``Mapping[str, float]`` mapping sector name to non-negative length
          (for example ``{"chr1": 249.0, "chr2": 243.0}``).
        - Sequence of ``(name, length)`` pairs.
        - Sequence of dicts with ``'name'`` and ``'length'`` (or ``'size'``/``'end'``).
    tracks : sequence of Mapping, optional
        Concentric inward data tracks. Each dict supports ``type`` in
        ``{'line', 'scatter', 'bar', 'heatmap', 'bed'}``, ``data`` (either
        ``{sector: values}``, ``{sector: (positions, values)}``, or BED records
        for ``type='bed'``), optional radial bounds ``r_inner``/``r_outer`` or
        ``height``, value limits ``vmin``/``vmax``, and styling keys
        (``color``, ``cmap``, ``alpha``, ``s``, ``lw``/``linewidth``).
    links : sequence of tuple or Mapping, optional
        Inner quadratic-Bezier links connecting positions or intervals across
        sectors. Accepts 4-to-6-tuples ``(s1, p1, s2, p2[, color[, alpha]])``
        for curves, 6-to-8-tuples ``(s1, p1_lo, p1_hi, s2, p2_lo, p2_hi[, color[, alpha]])``
        for ribbons, or dicts with ``source``/``chrom1``, ``target``/``chrom2``,
        ``start1``/``pos1``, ``end1``, ``start2``/``pos2``, ``end2``, ``color``,
        and ``alpha``.
    gap_deg : float, default 3.0
        Angular gap in degrees separating adjacent chromosome ideogram arcs.
    colors : sequence of color-like or str, optional
        Custom color palette assigned to sectors (hex strings, named colors,
        or RGB/RGBA tuples). Defaults to the active Plotato color cycle.
    fontsize : float, default 8.0
        Font size in points for outer sector name labels.

    Returns
    -------
    Axes
        The target axes formatted with equal aspect and hidden Cartesian spines.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(13)
    >>> sectors = {"chr1": 249.0, "chr2": 243.0, "chr3": 198.0, "chr4": 190.0}
    >>> tracks = [
    ...     {"type": "bar", "data": {k: rng.uniform(0.2, 1.0, 20) for k in sectors}},
    ...     {"type": "heatmap", "cmap": "Viridis", "data": {k: rng.normal(0.0, 1.0, 20) for k in sectors}},
    ... ]
    >>> links = [
    ...     ("chr1", 30.0, 70.0, "chr3", 45.0, 85.0, "#E15759", 0.55),
    ...     ("chr2", 120.0, 155.0, "chr4", 55.0, 95.0, "#4E79A7", 0.55),
    ... ]
    >>> fig, ax = plt.subplots(figsize=(5.6, 5.6))
    >>> ax.circos(sectors, tracks=tracks, links=links, gap_deg=4.0)
    >>> fig.save("extra_circos.svg")
    """
    sec_list = _normalize_sectors(sectors)
    n = len(sec_list)
    if n == 0:
        return ax

    total_len = sum(ln for _, ln in sec_list)
    if total_len <= 0.0:
        return ax

    gap_rad = math.radians(max(0.0, float(gap_deg)))
    total_gap = gap_rad * n
    if total_gap >= 1.8 * math.pi:
        gap_rad = (0.5 * math.pi) / n
        total_gap = gap_rad * n
    usable_rad = 2.0 * math.pi - total_gap

    cursor = 0.5 * math.pi
    sec_map: dict[str, tuple[float, float, float, str]] = {}
    palette = _pick_colors(n, colors=colors)
    for i, (name, length) in enumerate(sec_list):
        span = usable_rad * (length / total_len)
        t0 = cursor
        t1 = cursor - span
        sec_map[name] = (t0, t1, max(1e-12, length), palette[i])
        cursor = t1 - gap_rad

    def _to_angle(sector_name: str, pos: float) -> float:
        t0, t1, length, _ = sec_map[sector_name]
        frac = min(1.0, max(0.0, float(pos) / length))
        return t0 + (t1 - t0) * frac

    # Outer ideogram ring
    r_ideo_in, r_ideo_out = 0.90, 1.00
    for name, (t0, t1, _, col) in sec_map.items():
        if abs(t0 - t1) > 1e-9:
            ax.add_polygon(
                _annular_sector_poly(r_ideo_in, r_ideo_out, t0, t1),
                facecolor=col,
                edgecolor="#FFFFFF",
                edgewidth=0.6,
                alpha=0.95,
            )
        tm = 0.5 * (t0 + t1)
        ha = (
            "center"
            if abs(math.cos(tm)) < 0.2
            else ("left" if math.cos(tm) > 0.0 else "right")
        )
        ax.text(
            1.11 * math.cos(tm),
            1.11 * math.sin(tm),
            name,
            fontsize=float(fontsize),
            ha=ha,
            color="#22252A",
        )

    # Concentric tracks moving inward from ideogram
    r_cur = r_ideo_in - 0.03
    track_h_default = 0.13
    track_gap = 0.025
    for trk in tracks or ():
        ttype = str(trk.get("type", "line")).strip().lower()
        height = float(trk.get("height", track_h_default))
        r_hi = float(trk.get("r_outer", r_cur))
        r_lo = float(trk.get("r_inner", max(0.18, r_hi - height)))
        r_cur = r_lo - track_gap
        trk_alpha = float(trk.get("alpha", 0.82))
        trk_color = trk.get("color")
        trk_data = trk.get("data", {})

        # Subtle background arc bands per sector
        for name, (t0, t1, _, _) in sec_map.items():
            if abs(t0 - t1) > 1e-9:
                ax.add_polygon(
                    _annular_sector_poly(r_lo, r_hi, t0, t1),
                    facecolor="#F3F4F6",
                    edgecolor="#D0D4D9",
                    edgewidth=0.35,
                    alpha=0.55,
                )

        if ttype == "bed":
            records = (
                trk_data
                if not isinstance(trk_data, Mapping)
                else [r for lst in trk_data.values() for r in lst]
            )
            for rec in records:
                chrom, s, e, _nm, _sc, rec_col = _parse_bed_record(rec)
                if chrom not in sec_map:
                    continue
                a0 = _to_angle(chrom, s)
                a1 = _to_angle(chrom, e)
                if abs(a0 - a1) < 1e-4:
                    a1 = a0 - 0.008
                use_col = (
                    rec_col
                    if rec_col is not None
                    else (trk_color if trk_color is not None else sec_map[chrom][3])
                )
                ax.add_polygon(
                    _annular_sector_poly(r_lo, r_hi, a0, a1, min_steps=4),
                    facecolor=use_col,
                    edgecolor="none",
                    edgewidth=0.0,
                    alpha=trk_alpha,
                )
            continue

        # Normalize per-sector numeric tracks (`{sec: vals}` or `{sec: (pos, vals)}`)
        per_sec: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        all_vals: list[np.ndarray] = []
        if isinstance(trk_data, Mapping):
            for sec_name, item in trk_data.items():
                if sec_name not in sec_map:
                    continue
                _, _, sec_len, _ = sec_map[sec_name]
                if isinstance(item, tuple) and len(item) == 2:
                    p_arr = np.asarray(item[0], dtype=np.float64).ravel()
                    v_arr = np.asarray(item[1], dtype=np.float64).ravel()
                else:
                    v_arr = np.asarray(item, dtype=np.float64).ravel()
                    p_arr = (
                        np.linspace(0.0, sec_len, v_arr.size)
                        if v_arr.size > 1
                        else np.array([0.5 * sec_len])
                    )
                per_sec[sec_name] = (p_arr, v_arr)
                fin = v_arr[np.isfinite(v_arr)]
                if fin.size > 0:
                    all_vals.append(fin)
        if not all_vals:
            continue
        concat_v = np.concatenate(all_vals)
        vmin = float(trk["vmin"]) if "vmin" in trk else float(np.min(concat_v))
        vmax = float(trk["vmax"]) if "vmax" in trk else float(np.max(concat_v))
        vspan = vmax - vmin if vmax > vmin else 1.0

        if ttype == "heatmap":
            cm = Colormap(trk.get("cmap", "Viridis"))
            for sec_name, (p_arr, v_arr) in per_sec.items():
                _, _, sec_len, _ = sec_map[sec_name]
                k = v_arr.size
                if k == 0:
                    continue
                edges = np.linspace(0.0, sec_len, k + 1)
                for j in range(k):
                    val = float(v_arr[j])
                    if not math.isfinite(val):
                        continue
                    t_norm = (val - vmin) / vspan
                    a0 = _to_angle(sec_name, float(edges[j]))
                    a1 = _to_angle(sec_name, float(edges[j + 1]))
                    ax.add_polygon(
                        _annular_sector_poly(r_lo, r_hi, a0, a1, min_steps=3),
                        facecolor=cm.sample(t_norm),
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=trk_alpha,
                    )
        elif ttype == "bar":
            for sec_name, (p_arr, v_arr) in per_sec.items():
                _, _, sec_len, sec_col = sec_map[sec_name]
                use_col = trk_color if trk_color is not None else sec_col
                k = v_arr.size
                if k == 0:
                    continue
                edges = np.linspace(0.0, sec_len, k + 1)
                for j in range(k):
                    val = float(v_arr[j])
                    if not math.isfinite(val):
                        continue
                    frac = min(1.0, max(0.0, (val - vmin) / vspan))
                    r_top = r_lo + frac * (r_hi - r_lo)
                    if r_top <= r_lo + 1e-6:
                        continue
                    a0 = _to_angle(sec_name, float(edges[j]))
                    a1 = _to_angle(sec_name, float(edges[j + 1]))
                    ax.add_polygon(
                        _annular_sector_poly(r_lo, r_top, a0, a1, min_steps=3),
                        facecolor=use_col,
                        edgecolor="none",
                        edgewidth=0.0,
                        alpha=trk_alpha,
                    )
        elif ttype == "scatter":
            ms = float(trk.get("s", 10.0))
            for sec_name, (p_arr, v_arr) in per_sec.items():
                use_col = trk_color if trk_color is not None else sec_map[sec_name][3]
                angs = np.array([_to_angle(sec_name, float(p)) for p in p_arr])
                fracs = np.clip((v_arr - vmin) / vspan, 0.0, 1.0)
                rs = r_lo + fracs * (r_hi - r_lo)
                valid = np.isfinite(rs)
                if np.any(valid):
                    ax.scatter(
                        rs[valid] * np.cos(angs[valid]),
                        rs[valid] * np.sin(angs[valid]),
                        s=ms,
                        color=use_col,
                        alpha=trk_alpha,
                        edgewidth=0.0,
                    )
        else:  # "line"
            lw = float(trk.get("lw", trk.get("linewidth", 1.1)))
            for sec_name, (p_arr, v_arr) in per_sec.items():
                use_col = trk_color if trk_color is not None else sec_map[sec_name][3]
                angs = np.array([_to_angle(sec_name, float(p)) for p in p_arr])
                fracs = np.clip((v_arr - vmin) / vspan, 0.0, 1.0)
                rs = r_lo + fracs * (r_hi - r_lo)
                valid = np.isfinite(rs)
                for s_i, e_i in _finite_runs(valid):
                    if e_i - s_i >= 2:
                        ax.plot(
                            rs[s_i:e_i] * np.cos(angs[s_i:e_i]),
                            rs[s_i:e_i] * np.sin(angs[s_i:e_i]),
                            color=use_col,
                            linewidth=lw,
                            alpha=trk_alpha,
                        )

    # Inner quadratic-Bezier links
    r_link = max(0.14, r_cur)
    for lk in links or ():
        if isinstance(lk, Mapping):
            s1 = str(lk.get("source", lk.get("chrom1", "")))
            s2 = str(lk.get("target", lk.get("chrom2", "")))
            p1_lo = float(lk.get("start1", lk.get("pos1", 0.0)))
            p1_hi = float(lk.get("end1", p1_lo))
            p2_lo = float(lk.get("start2", lk.get("pos2", 0.0)))
            p2_hi = float(lk.get("end2", p2_lo))
            l_col = lk.get("color")
            l_alpha = float(lk.get("alpha", 0.55))
        elif (
            len(lk) >= 6
            and isinstance(lk[4], (int, float, np.number))
            and isinstance(lk[5], (int, float, np.number))
        ):
            s1, p1_lo, p1_hi, s2, p2_lo, p2_hi = (
                str(lk[0]),
                float(lk[1]),
                float(lk[2]),
                str(lk[3]),
                float(lk[4]),
                float(lk[5]),
            )
            l_col = lk[6] if len(lk) >= 7 else None
            l_alpha = float(lk[7]) if len(lk) >= 8 else 0.55
        else:
            s1, p1_lo, s2, p2_lo = str(lk[0]), float(lk[1]), str(lk[2]), float(lk[3])
            p1_hi, p2_hi = p1_lo, p2_lo
            l_col = lk[4] if len(lk) >= 5 else None
            l_alpha = float(lk[5]) if len(lk) >= 6 else 0.55

        if s1 not in sec_map or s2 not in sec_map:
            continue
        use_col = str(l_col) if l_col is not None else sec_map[s1][3]
        if p1_hi > p1_lo and p2_hi > p2_lo:
            a0, a1 = _to_angle(s1, p1_lo), _to_angle(s1, p1_hi)
            b0, b1 = _to_angle(s2, p2_lo), _to_angle(s2, p2_hi)
            c1 = _quad_bezier_pts(
                (r_link * math.cos(a1), r_link * math.sin(a1)),
                (0.0, 0.0),
                (r_link * math.cos(b0), r_link * math.sin(b0)),
                steps=20,
            )
            arc_b = _arc_pts(r_link, b0, b1, min_steps=4)
            c2 = _quad_bezier_pts(
                (r_link * math.cos(b1), r_link * math.sin(b1)),
                (0.0, 0.0),
                (r_link * math.cos(a0), r_link * math.sin(a0)),
                steps=20,
            )
            arc_a = _arc_pts(r_link, a0, a1, min_steps=4)
            poly = np.vstack([c1, arc_b[1:], c2[1:], arc_a[1:-1]])
            ax.add_polygon(
                poly, facecolor=use_col, edgecolor="none", edgewidth=0.0, alpha=l_alpha
            )
        else:
            a = _to_angle(s1, p1_lo)
            b = _to_angle(s2, p2_lo)
            curve = _quad_bezier_pts(
                (r_link * math.cos(a), r_link * math.sin(a)),
                (0.0, 0.0),
                (r_link * math.cos(b), r_link * math.sin(b)),
                steps=26,
            )
            ax.plot(
                curve[:, 0], curve[:, 1], color=use_col, linewidth=1.2, alpha=l_alpha
            )

    ax.format(
        xlim=(-1.35, 1.35),
        ylim=(-1.30, 1.30),
        aspect="equal",
        grid=False,
        spines=False,
        xticks=[],
        yticks=[],
    )
    return ax


def circos_bed(
    ax: Axes,
    sectors: Any,
    bed_records: Any,
    links: Sequence[Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Convenience Circos wrapper rendering one or more BED interval tracks.

    Wraps :func:`circos` by converting either a single sequence of BED interval
    records or a ``{track_name: records}`` mapping into concentric ``type='bed'``
    tracks alongside optional synteny/translocation ``links``.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the Circos BED diagram is rendered.
    sectors : Mapping, sequence of (name, length), or sequence of dict
        Chromosome or sector definitions forwarded directly to :func:`circos`
        (for example ``{"chr1": 249.0, "chr2": 243.0}``).
    bed_records : sequence of BED records or Mapping of str to sequence of BED records
        Genomic interval records for one track (list/sequence) or multiple
        named concentric tracks (dict). Each record is a tuple
        ``(chrom, start, end[, name[, score[, color]]])`` or a dict with
        ``chrom``/``sector``/``chr``, ``start``, ``end``, and optional
        ``name``, ``score``, and ``color``.
    links : sequence of tuple or Mapping, optional
        Optional inner quadratic-Bezier links or ribbons forwarded to :func:`circos`.
    **kwargs : Any
        Additional keyword arguments forwarded to :func:`circos` (such as
        ``gap_deg``, ``colors``, and ``fontsize``).

    Returns
    -------
    Axes
        The target axes with the Circos ideogram, BED tracks, and links rendered.

    Examples
    --------
    >>> import plotato as plt
    >>> sectors = {"chr1": 250.0, "chr2": 220.0, "chr3": 195.0}
    >>> bed_tracks = {
    ...     "Enhancers": [("chr1", 20.0, 55.0, "E1"), ("chr2", 80.0, 125.0, "E2"), ("chr3", 40.0, 75.0, "E3")],
    ...     "Promoters": [("chr1", 130.0, 165.0, "P1"), ("chr2", 35.0, 65.0, "P2"), ("chr3", 120.0, 150.0, "P3")],
    ... }
    >>> links = [("chr1", 30.0, 50.0, "chr3", 125.0, 145.0, "#D55E00", 0.5)]
    >>> fig, ax = plt.subplots(figsize=(5.4, 5.4))
    >>> ax.circos_bed(sectors, bed_tracks, links=links, gap_deg=4.0)
    >>> fig.save("circos_bed_tracks.svg")
    """
    if isinstance(bed_records, Mapping):
        tracks = [
            {"type": "bed", "name": str(k), "data": v} for k, v in bed_records.items()
        ]
    else:
        tracks = [{"type": "bed", "data": list(bed_records)}]
    return circos(ax, sectors, tracks=tracks, links=links, **kwargs)
