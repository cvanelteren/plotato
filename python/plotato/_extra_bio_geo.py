"""Circos/BED genomics, choropleth, hawkeye, and curved/aligned text helpers for :mod:`plotato.extra_plots`."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ._extra_helpers import (
    _annular_sector_poly,
    _arc_pts,
    _find_axes_bounds_from_layout,
    _find_axes_layout_entry,
    _pick_colors,
    _quad_bezier_pts,
)
from .axes import Mappable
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
    ax: Any,
    sectors: Any,
    tracks: Sequence[Mapping[str, Any]] | None = None,
    links: Sequence[Any] | None = None,
    gap_deg: float = 3.0,
    colors: Any = None,
    fontsize: float = 8.0,
) -> Any:
    """Draw a circular multi-sector genomic Circos plot with ideogram, tracks, and Bezier links."""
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
    ax: Any,
    sectors: Any,
    bed_records: Any,
    links: Sequence[Any] | None = None,
    **kwargs: Any,
) -> Any:
    """Convenience Circos wrapper rendering one or more BED interval tracks."""
    if isinstance(bed_records, Mapping):
        tracks = [
            {"type": "bed", "name": str(k), "data": v} for k, v in bed_records.items()
        ]
    else:
        tracks = [{"type": "bed", "data": list(bed_records)}]
    return circos(ax, sectors, tracks=tracks, links=links, **kwargs)


def bed(
    ax: Any,
    bed_records: Sequence[Any],
    *,
    color: str | None = None,
    colors: Any = None,
    row_height: float = 0.6,
    alpha: float = 0.88,
    edgecolor: str = "#22252A",
    fontsize: float = 7.5,
    show_labels: bool = True,
) -> Any:
    """Plot linear genomic BED interval tracks grouped by chromosome."""
    parsed = [_parse_bed_record(rec) for rec in bed_records]
    if not parsed:
        return ax

    chroms: list[str] = []
    chrom_idx: dict[str, int] = {}
    for ch, *_ in parsed:
        if ch not in chrom_idx:
            chrom_idx[ch] = len(chroms)
            chroms.append(ch)

    palette = _pick_colors(len(chroms), colors=colors if colors is not None else color)
    rh = max(0.1, float(row_height))
    half_h = 0.5 * rh

    for ch, start, end, name, _score, rec_col in parsed:
        row = float(chrom_idx[ch])
        w = max(1e-6, end - start)
        use_col = rec_col if rec_col is not None else palette[chrom_idx[ch]]
        ax.add_rect(
            start,
            row - half_h,
            w,
            rh,
            facecolor=use_col,
            edgecolor=edgecolor,
            edgewidth=0.6,
            alpha=float(alpha),
        )
        if show_labels and name:
            ax.text(
                start + 0.5 * w,
                row + half_h + 0.08,
                name,
                fontsize=float(fontsize),
                ha="center",
                color="#22252A",
            )

    ax.format(
        yticks=[float(i) for i in range(len(chroms))],
        yticklabels=chroms,
        ylim=(-0.7, len(chroms) - 0.1),
        grid=False,
    )
    return ax


def _extract_geo_rings(geom: Any) -> list[np.ndarray]:
    """Extract exterior `(N, 2)` polygon rings from GeoJSON dicts, `__geo_interface__`, or arrays."""
    if hasattr(geom, "__geo_interface__"):
        geom = geom.__geo_interface__
    if isinstance(geom, Mapping):
        gtype = str(geom.get("type", ""))
        if gtype == "Feature":
            return _extract_geo_rings(geom["geometry"])
        if gtype == "Polygon":
            coords = geom.get("coordinates", ())
            return [np.asarray(coords[0], dtype=np.float64)] if coords else []
        if gtype == "MultiPolygon":
            rings: list[np.ndarray] = []
            for poly_coords in geom.get("coordinates", ()):
                if poly_coords:
                    rings.append(np.asarray(poly_coords[0], dtype=np.float64))
            return rings
        return []

    arr_like = geom
    if isinstance(arr_like, np.ndarray):
        if arr_like.ndim == 2 and arr_like.shape[1] == 2:
            return [arr_like.astype(np.float64, copy=False)]
        if arr_like.ndim == 3 and arr_like.shape[2] == 2:
            return [
                arr_like[i].astype(np.float64, copy=False)
                for i in range(arr_like.shape[0])
            ]
    if (
        isinstance(arr_like, Sequence)
        and not isinstance(arr_like, (str, bytes))
        and len(arr_like) > 0
    ):
        first = arr_like[0]
        if (
            isinstance(first, (Sequence, np.ndarray))
            and not isinstance(first, (str, bytes))
            and len(first) == 2
            and isinstance(first[0], (int, float, np.number))
        ):
            return [np.asarray(arr_like, dtype=np.float64)]
        rings = []
        for sub in arr_like:
            rings.extend(_extract_geo_rings(sub))
        return rings
    return []


def choropleth(
    ax: Any,
    geometries: Any,
    values: Any = None,
    cmap: Any = "Viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    edgecolor: str | None = None,
    edgewidth: float | None = None,
    alpha: float | None = None,
    colorbar: bool | str = True,
    label: str | None = None,
    *,
    country: bool = False,
    layer: str | None = None,
    crs: Any = None,
    missing_kw: Mapping[str, Any] | None = None,
    colorbar_kw: Mapping[str, Any] | None = None,
    zorder: int | None = None,
    linewidth: float | None = None,
) -> Mappable:
    """Plot a choropleth map from country codes, GeoJSON, TopoJSON, Shapefile, GeoPackage, GeoParquet, GeoDataFrame, or polygon rings.

    When ``country=True`` or when ``geometries`` is a GeoJSON/Shapefile/GeoPackage/
    GeoParquet/TopoJSON string or path with a property name in ``values``, rendering
    executes directly in Plotato's pure-Rust cartographic engine (zero Cartopy/Shapely
    dependency).
    """
    cm = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
    cmap_name = cm.to_plotato_name()
    eff_edgewidth = (
        float(edgewidth)
        if edgewidth is not None
        else (float(linewidth) if linewidth is not None else None)
    )
    mk = dict(missing_kw) if missing_kw is not None else {}
    miss_color_raw = mk.get("facecolor", mk.get("color"))
    miss_color = str(miss_color_raw) if miss_color_raw is not None else None
    miss_alpha_raw = mk.get("alpha")
    miss_alpha = float(miss_alpha_raw) if miss_alpha_raw is not None else None

    def _finalize_choropleth(lo: float, hi: float) -> Mappable:
        mappable = Mappable(cmap_name, float(lo), float(hi), ax._id)
        ax._last_mappable = mappable
        if getattr(ax, "projection", "cartesian") == "cartesian":
            ax.format(aspect="equal", grid=False)
        if colorbar:
            cb_kw: dict[str, Any] = dict(colorbar_kw) if colorbar_kw is not None else {}
            if label is not None and "label" not in cb_kw:
                cb_kw["label"] = label
            if isinstance(colorbar, str) and "loc" not in cb_kw:
                cb_kw["loc"] = colorbar
            ax.colorbar(mappable, **cb_kw)
        return mappable

    if country:
        if isinstance(geometries, Mapping):
            codes = [str(k) for k in geometries.keys()]
            vals = [float(v) for v in geometries.values()]
        else:
            codes = [str(n) for n in geometries]
            if values is None:
                vals = [float("nan")] * len(codes)
            else:
                vals = [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]
        dmin, dmax = ax._handle.add_country_choropleth(
            ax._id,
            codes,
            vals,
            colormap=cmap_name,
            vmin=float(vmin) if vmin is not None else None,
            vmax=float(vmax) if vmax is not None else None,
            edgecolor=str(edgecolor) if edgecolor is not None else None,
            edgewidth=eff_edgewidth,
            alpha=float(alpha) if alpha is not None else None,
            missing_color=miss_color,
            missing_alpha=miss_alpha,
            zorder=int(zorder) if zorder is not None else None,
        )
        return _finalize_choropleth(dmin, dmax)

    if isinstance(geometries, (str, Path)):
        import json as _json

        s_geom = str(geometries)
        is_inline_json = isinstance(geometries, str) and s_geom.lstrip().startswith("{")
        suffix = "" if is_inline_json else Path(geometries).suffix.lower()
        is_vector_file = suffix in (
            ".shp",
            ".gpkg",
            ".parquet",
            ".geoparquet",
            ".topojson",
        )
        if isinstance(values, str):
            if is_vector_file or (crs is not None and suffix in (".geojson", ".json")):
                from . import geo_io as _geo_io

                fc = _geo_io.load_geo_vector(geometries, layer=layer, crs=crs)
                geojson_text = _json.dumps(fc)
            elif isinstance(geometries, Path):
                geojson_text = geometries.read_text(encoding="utf-8")
            elif is_inline_json:
                geojson_text = geometries
            elif suffix in (".geojson", ".json"):
                geojson_text = Path(geometries).read_text(encoding="utf-8")
            else:
                geojson_text = geometries
            dmin, dmax = ax._handle.add_geojson_choropleth(
                ax._id,
                geojson_text,
                values,
                colormap=cmap_name,
                vmin=float(vmin) if vmin is not None else None,
                vmax=float(vmax) if vmax is not None else None,
                edgecolor=str(edgecolor) if edgecolor is not None else None,
                edgewidth=eff_edgewidth,
                alpha=float(alpha) if alpha is not None else None,
                missing_color=miss_color,
                missing_alpha=miss_alpha,
                zorder=int(zorder) if zorder is not None else None,
            )
            return _finalize_choropleth(dmin, dmax)
        if is_vector_file or suffix in (".geojson", ".json") or is_inline_json:
            from . import geo_io as _geo_io

            geometries = _geo_io.load_geo_vector(geometries, layer=layer, crs=crs)

    geom_list: list[Any]
    raw_vals: Any = values
    geom_obj: Any = geometries

    if isinstance(geom_obj, Mapping) and geom_obj.get("type") == "FeatureCollection":
        features = list(geom_obj.get("features", ()))
        geom_list = [f["geometry"] for f in features]
        if isinstance(raw_vals, str):
            raw_vals = [
                f.get("properties", {}).get(raw_vals, float("nan")) for f in features
            ]
    elif hasattr(geom_obj, "geometry"):
        geom_list = list(geom_obj.geometry)
        if isinstance(raw_vals, str) and hasattr(geom_obj, "__getitem__"):
            raw_vals = list(geom_obj[raw_vals])
    else:
        geom_list = list(geom_obj)

    val_arr = np.asarray(raw_vals, dtype=np.float64).ravel()
    if len(geom_list) != val_arr.size:
        raise ValueError(
            f"geometries count ({len(geom_list)}) != values count ({val_arr.size})"
        )

    finite = val_arr[np.isfinite(val_arr)]
    dmin = float(np.min(finite)) if finite.size > 0 else 0.0
    dmax = float(np.max(finite)) if finite.size > 0 else 1.0
    eff_vmin = float(vmin) if vmin is not None else dmin
    eff_vmax = float(vmax) if vmax is not None else dmax
    span = eff_vmax - eff_vmin if eff_vmax > eff_vmin else 1.0

    poly_ec = str(edgecolor) if edgecolor is not None else "#22252A"
    poly_ew = float(eff_edgewidth) if eff_edgewidth is not None else 0.5
    poly_alpha = float(alpha) if alpha is not None else 0.9

    miss_fc = miss_color if miss_color is not None else "#e5e7eb"
    miss_ec = str(mk.get("edgecolor", poly_ec))
    miss_ew = float(mk.get("edgewidth", mk.get("linewidth", poly_ew)))
    miss_al = float(miss_alpha) if miss_alpha is not None else poly_alpha
    miss_hatch = mk.get("hatch")

    for geom, v in zip(geom_list, val_arr):
        rings = _extract_geo_rings(geom)
        if not rings:
            continue
        is_fin = math.isfinite(float(v))
        col = cm.sample((float(v) - eff_vmin) / span) if is_fin else miss_fc
        ec = poly_ec if is_fin else miss_ec
        ew = poly_ew if is_fin else miss_ew
        al = poly_alpha if is_fin else miss_al
        ht = None if is_fin else miss_hatch
        for ring in rings:
            if ring.ndim == 2 and ring.shape[0] >= 3 and ring.shape[1] >= 2:
                pts = ring[:, :2]
                valid = np.all(np.isfinite(pts), axis=1)
                if np.count_nonzero(valid) >= 3:
                    ax.add_polygon(
                        pts[valid],
                        facecolor=col,
                        edgecolor=ec,
                        edgewidth=ew,
                        alpha=al,
                        hatch=ht,
                    )

    return _finalize_choropleth(eff_vmin, eff_vmax)


def _anchor_to_bounds(
    anchor: str | Sequence[float], size: float | Sequence[float]
) -> list[float]:
    if isinstance(size, Sequence) and not isinstance(size, (str, bytes)):
        w, h = float(size[0]), float(size[1])
    else:
        w = h = float(size)
    if isinstance(anchor, Sequence) and not isinstance(anchor, (str, bytes)):
        return [float(anchor[0]), float(anchor[1]), w, h]
    key = str(anchor).strip().lower()
    pad = 0.03
    if key in ("ur", "upper right"):
        return [1.0 - w - pad, 1.0 - h - pad, w, h]
    if key in ("ul", "upper left"):
        return [pad, 1.0 - h - pad, w, h]
    if key in ("ll", "lower left"):
        return [pad, pad, w, h]
    if key in ("lr", "lower right"):
        return [1.0 - w - pad, pad, w, h]
    if key in ("uc", "upper center"):
        return [0.5 - 0.5 * w, 1.0 - h - pad, w, h]
    if key in ("lc", "lower center"):
        return [0.5 - 0.5 * w, pad, w, h]
    return [1.0 - w - pad, 1.0 - h - pad, w, h]


def hawkeye(
    ax: Any,
    extent: Sequence[float],
    bounds: Sequence[float] | None = None,
    proj: str = "pcarree",
    box_color: str = "#d62728",
    box_lw: float = 1.5,
    *,
    size: float | Sequence[float] = 0.25,
    anchor: str | Sequence[float] = "ur",
    connector: bool = True,
    shape: str = "box",
    target: str = "box",
    indicator_kw: Mapping[str, Any] | None = None,
    overview_extent: Sequence[float] | None = None,
) -> Any:
    """Add an inset geographic overview map highlighting a region `(lon0, lon1, lat0, lat1)` or point `(lon, lat)`."""
    arg_vals = [float(v) for v in extent]
    if len(arg_vals) not in (2, 4):
        raise ValueError(
            f"hawkeye() expects a 4-tuple (lon0, lon1, lat0, lat1) or 2-tuple (lon, lat), got {extent!r}"
        )

    ind_kw = dict(indicator_kw) if indicator_kw is not None else {}
    ind_col = str(ind_kw.get("color", ind_kw.get("edgecolor", box_color)))
    ind_lw = float(ind_kw.get("linewidth", ind_kw.get("lw", box_lw)))

    proj_key = str(proj).strip().lower()
    canon_proj = _GEO_PROJECTION_ALIASES.get(proj_key)
    if canon_proj is None:
        raise ValueError(f"Unknown geo projection for hawkeye(): {proj!r}")

    if len(arg_vals) == 4:
        lon0, lon1, lat0, lat1 = arg_vals
        eff_bounds = list(bounds) if bounds is not None else [0.03, 0.03, 0.28, 0.24]
        center_lon = 0.5 * (lon0 + lon1) if canon_proj == "orthographic" else None
        center_lat = 0.5 * (lat0 + lat1) if canon_proj == "orthographic" else None
    else:
        tx, ty = arg_vals[0], arg_vals[1]
        eff_bounds = (
            list(bounds) if bounds is not None else _anchor_to_bounds(anchor, size)
        )
        center_lon = tx if canon_proj == "orthographic" else None
        center_lat = ty if canon_proj == "orthographic" else None

    inset = ax.inset_axes([float(b) for b in eff_bounds], indicate_zoom=False)
    inset._handle.set_axes_projection_geo(
        inset._id,
        projection=canon_proj,
        center_lon=center_lon,
        center_lat=center_lat,
        show_coastlines=True,
        show_graticules=True,
        ocean_color="#dcebf8",
        land_color="#ebe6dc",
        show_borders=False,
        show_rivers=False,
    )

    if len(arg_vals) == 4:
        if str(target).strip().lower() == "circle":
            cx, cy = 0.5 * (lon0 + lon1), 0.5 * (lat0 + lat1)
            rx, ry = 0.5 * abs(lon1 - lon0), 0.5 * abs(lat1 - lat0)
            th = np.linspace(0.0, 2.0 * np.pi, 65)
            inset.plot(
                cx + rx * np.cos(th),
                cy + ry * np.sin(th),
                color=ind_col,
                linewidth=ind_lw,
            )
        else:
            n_edge = 24
            bottom_lon = np.linspace(lon0, lon1, n_edge)
            bottom_lat = np.full(n_edge, lat0)
            right_lon = np.full(n_edge, lon1)
            right_lat = np.linspace(lat0, lat1, n_edge)
            top_lon = np.linspace(lon1, lon0, n_edge)
            top_lat = np.full(n_edge, lat1)
            left_lon = np.full(n_edge, lon0)
            left_lat = np.linspace(lat1, lat0, n_edge)
            box_lon = np.concatenate(
                [bottom_lon, right_lon[1:], top_lon[1:], left_lon[1:]]
            )
            box_lat = np.concatenate(
                [bottom_lat, right_lat[1:], top_lat[1:], left_lat[1:]]
            )
            inset.plot(box_lon, box_lat, color=ind_col, linewidth=ind_lw)
    else:
        tx, ty = arg_vals[0], arg_vals[1]
        if overview_extent is not None and len(overview_extent) == 4:
            e0, e1, e2, e3 = (float(v) for v in overview_extent)
            inset.format(lonlim=(e0, e1), latlim=(e2, e3))
        else:
            inset.format(lonlim=(-180.0, 180.0), latlim=(-85.0, 85.0))

        if str(target).strip().lower() == "circle":
            th = np.linspace(0.0, 2.0 * np.pi, 49)
            inset.plot(
                tx + 8.0 * np.cos(th),
                ty + 8.0 * np.sin(th),
                color=ind_col,
                linewidth=ind_lw,
            )
            inset.scatter([tx], [ty], s=18.0, color=ind_col)
        else:
            dx, dy = 8.0, 6.0
            inset.plot(
                [tx - dx, tx + dx, tx + dx, tx - dx, tx - dx],
                [ty - dy, ty - dy, ty + dy, ty + dy, ty - dy],
                color=ind_col,
                linewidth=ind_lw,
            )
            inset.scatter([tx], [ty], s=16.0, color=ind_col)

        if str(shape).strip().lower() == "circle":
            th = np.linspace(0.0, 2.0 * np.pi, 65)
            inset.plot(
                tx + 170.0 * np.cos(th),
                np.clip(ty + 80.0 * np.sin(th), -85.0, 85.0),
                color="#6B7280",
                linewidth=0.7,
                alpha=0.5,
            )

        if connector:
            host_bounds = _find_axes_bounds_from_layout(ax)
            if host_bounds is not None:
                (hx0, hx1), (hy0, hy1) = host_bounds
                bx, by, bw, bh = (float(v) for v in eff_bounds)
                cx_box = hx0 + (bx + 0.5 * bw) * (hx1 - hx0)
                cy_box = hy0 + (by + 0.5 * bh) * (hy1 - hy0)
                ax.plot(
                    [tx, cx_box],
                    [ty, cy_box],
                    color=ind_col,
                    linewidth=max(0.7, ind_lw * 0.75),
                    linestyle="--",
                    alpha=0.7,
                )
            ax.scatter([tx], [ty], s=20.0, color=ind_col)

    return inset


def _find_axes_display_scale(
    ax: Any,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
) -> tuple[float, float]:
    """Return `(sx, sy)` mapping data `(dx, dy)` to canvas display deltas `(dx*sx, dy*sy)`."""
    found_entry = _find_axes_layout_entry(ax)
    if found_entry is None:
        return 1.0, -1.0

    pb = found_entry.get("plot_box") or {}
    xb = found_entry.get("x_bounds")
    yb = found_entry.get("y_bounds")
    pw = float(pb.get("width", 1.0))
    ph = float(pb.get("height", 1.0))
    if pw <= 0.0:
        pw = 1.0
    if ph <= 0.0:
        ph = 1.0

    x_span = float(xb[1]) - float(xb[0]) if xb is not None else 1.0
    y_span = float(yb[1]) - float(yb[0]) if yb is not None else 1.0
    if (
        xb is not None
        and yb is not None
        and xb == [0.0, 1.0]
        and yb == [0.0, 1.0]
        and (
            float(np.min(x_arr)) < 0.0
            or float(np.max(x_arr)) > 1.0
            or float(np.min(y_arr)) < 0.0
            or float(np.max(y_arr)) > 1.0
        )
    ):
        x_span = float(np.ptp(x_arr)) or 1.0
        y_span = float(np.ptp(y_arr)) or 1.0

    sx = pw / x_span if abs(x_span) > 1e-12 else 1.0
    sy = -ph / y_span if abs(y_span) > 1e-12 else -1.0
    return sx, sy


def _emit_curved_text_item(
    ax: Any,
    px: float,
    py: float,
    text_str: str,
    fontsize: float,
    color: str,
    rotation_deg: float,
    border: bool,
    bordercolor: str,
    borderwidth: float,
) -> None:
    text_fn = ax.text
    try:
        params = inspect.signature(text_fn).parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        supports_rot = "rotation_deg" in params or has_varkw
        supports_border = "border" in params or has_varkw
    except (TypeError, ValueError):
        supports_rot = False
        supports_border = False

    if supports_rot:
        kw: dict[str, Any] = {
            "fontsize": fontsize,
            "color": color,
            "ha": "center",
            "rotation_deg": rotation_deg,
        }
        if supports_border and border:
            kw["border"] = True
            kw["bordercolor"] = bordercolor
            kw["borderwidth"] = float(borderwidth)
        text_fn(px, py, text_str, **kw)
        return

    handle = getattr(ax, "_handle", None)
    if handle is not None and hasattr(handle, "add_annotation") and hasattr(ax, "_id"):
        handle.add_annotation(
            ax._id,
            text_str,
            px,
            py,
            color=color,
            font_size=fontsize,
            align="center",
            in_axes_fraction=False,
            rotation_deg=rotation_deg,
            border_color=bordercolor if border else None,
            border_width=float(borderwidth) if border else None,
        )
        return

    text_fn(px, py, text_str, fontsize=fontsize, color=color, ha="center")


def curvedtext(
    ax: Any,
    x: Any,
    y: Any,
    text: str,
    fontsize: float = 8.5,
    color: str = "#22252A",
    offset: float = 0.0,
    upright: bool = True,
    border: bool = False,
    bordercolor: str = "#FFFFFF",
    borderwidth: float = 1.5,
    **kwargs: Any,
) -> Any:
    """Place tangent-rotated characters spaced by arc length along polyline `(x, y)`."""
    s_text = str(text)
    if not s_text:
        return ax
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.size != y_arr.size:
        raise ValueError(
            f"curvedtext() x length ({x_arr.size}) != y length ({y_arr.size})"
        )
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[valid]
    y_arr = y_arr[valid]
    if x_arr.size < 2:
        raise ValueError("curvedtext() requires at least 2 finite polyline points")

    ds = np.hypot(np.diff(x_arr), np.diff(y_arr))
    arc = np.concatenate([[0.0], np.cumsum(ds)])
    total_len = float(arc[-1])
    fs = float(fontsize)
    if total_len <= 1e-12:
        _emit_curved_text_item(
            ax,
            float(x_arr[0]),
            float(y_arr[0]),
            s_text,
            fs,
            color,
            0.0,
            bool(border),
            str(bordercolor),
            float(borderwidth),
        )
        return ax

    n_chars = len(s_text)
    # Keep character spacing balanced along the curve while staying inside endpoints.
    default_step = max(
        total_len * 0.015,
        min(total_len * 0.9 / max(1, n_chars), total_len * 0.045 * (fs / 8.5)),
    )
    step_len = float(kwargs.pop("spacing", default_step))
    total_text_len = step_len * max(0, n_chars - 1)
    if total_text_len > 0.94 * total_len and n_chars > 1:
        step_len = (0.94 * total_len) / float(n_chars - 1)
        total_text_len = step_len * float(n_chars - 1)

    start_s = 0.5 * (total_len - total_text_len)
    off = float(offset)
    sx, sy = _find_axes_display_scale(ax, x_arr, y_arr)

    for i, ch in enumerate(s_text):
        if ch.isspace():
            continue
        sk = start_s + float(i) * step_len
        seg = int(np.searchsorted(arc, sk, side="right")) - 1
        seg = max(0, min(x_arr.size - 2, seg))
        seg_len = float(ds[seg])
        frac = (sk - float(arc[seg])) / seg_len if seg_len > 1e-12 else 0.0
        dx = float(x_arr[seg + 1] - x_arr[seg])
        dy = float(y_arr[seg + 1] - y_arr[seg])
        px = float(x_arr[seg]) + frac * dx
        py = float(y_arr[seg]) + frac * dy
        if off != 0.0 and seg_len > 1e-12:
            tx = dx / seg_len
            ty = dy / seg_len
            px += -ty * off
            py += tx * off

        if seg_len > 1e-12:
            angle = math.degrees(math.atan2(dy * sy, dx * sx))
            if upright:
                if angle > 90.0:
                    angle -= 180.0
                elif angle < -90.0:
                    angle += 180.0
        else:
            angle = 0.0

        _emit_curved_text_item(
            ax,
            px,
            py,
            ch,
            fs,
            color,
            angle,
            bool(border),
            str(bordercolor),
            float(borderwidth),
        )
    return ax


def align_text(
    ax: Any,
    texts_or_points: Sequence[Any] | None = None,
    *,
    x: Sequence[float] | np.ndarray | None = None,
    y: Sequence[float] | np.ndarray | None = None,
    labels: Sequence[str] | None = None,
    max_iter: int = 60,
    pad: float = 0.03,
    arrow: bool = True,
    fontsize: float = 8.0,
    color: str = "#22252A",
) -> Any:
    """Iteratively repel overlapping text labels and draw subtle leader arrows to anchor points."""
    anchors: list[tuple[float, float]] = []
    texts: list[str] = []

    if texts_or_points is not None:
        items = list(texts_or_points)
        for i, item in enumerate(items):
            if isinstance(item, Mapping):
                anchors.append((float(item["x"]), float(item["y"])))
                texts.append(str(item.get("text", item.get("label", ""))))
            elif len(item) >= 3:
                anchors.append((float(item[0]), float(item[1])))
                texts.append(str(item[2]))
            elif len(item) == 2:
                anchors.append((float(item[0]), float(item[1])))
                if labels is not None and i < len(labels):
                    texts.append(str(labels[i]))
                else:
                    raise ValueError(
                        "align_text() requires `labels=` when passing (x, y) pairs"
                    )
            else:
                raise ValueError(f"Unsupported entry in texts_or_points: {item!r}")
    elif x is not None and y is not None:
        xs = np.asarray(x, dtype=np.float64).ravel()
        ys = np.asarray(y, dtype=np.float64).ravel()
        if xs.size != ys.size:
            raise ValueError(
                f"align_text() x length ({xs.size}) != y length ({ys.size})"
            )
        if labels is None:
            raise ValueError("align_text() requires `labels=` when passing x and y")
        lbl_list = list(labels)
        if len(lbl_list) != xs.size:
            raise ValueError(
                f"align_text() labels length ({len(lbl_list)}) != points ({xs.size})"
            )
        for xi, yi, lbl in zip(xs, ys, lbl_list):
            if math.isfinite(float(xi)) and math.isfinite(float(yi)):
                anchors.append((float(xi), float(yi)))
                texts.append(str(lbl))
    else:
        return ax

    n = len(anchors)
    if n == 0:
        return ax

    anc = np.asarray(anchors, dtype=np.float64)
    bounds = _find_axes_bounds_from_layout(ax)
    if bounds is not None:
        (xmin, xmax), (ymin, ymax) = bounds
    else:
        xmin, xmax = float(np.min(anc[:, 0])), float(np.max(anc[:, 0]))
        ymin, ymax = float(np.min(anc[:, 1])), float(np.max(anc[:, 1]))

    x_span = (
        xmax - xmin if (xmax - xmin) > 1e-12 else max(1.0, float(np.ptp(anc[:, 0])))
    )
    y_span = (
        ymax - ymin if (ymax - ymin) > 1e-12 else max(1.0, float(np.ptp(anc[:, 1])))
    )

    # Normalized isotropic coordinates in [0, 1] x [0, 1]
    ax_n = np.column_stack([(anc[:, 0] - xmin) / x_span, (anc[:, 1] - ymin) / y_span])
    pos_n = ax_n.copy()

    # Deterministic small spiral nudge for coincident anchors so repulsion has a gradient.
    for i in range(n):
        for j in range(i):
            if (
                abs(pos_n[i, 0] - pos_n[j, 0]) < 1e-6
                and abs(pos_n[i, 1] - pos_n[j, 1]) < 1e-6
            ):
                ang = 2.399963229728653 * float(i)  # golden angle
                pos_n[i, 0] += 0.015 * math.cos(ang)
                pos_n[i, 1] += 0.015 * math.sin(ang)

    fs_scale = float(fontsize) / 8.0
    half_pad = 0.5 * float(pad)
    hw = np.array(
        [max(0.025, 0.0085 * max(1, len(t)) * fs_scale) + half_pad for t in texts],
        dtype=np.float64,
    )
    hh = np.array(
        [max(0.020, 0.019 * fs_scale) + half_pad for _ in texts], dtype=np.float64
    )

    for _ in range(max(1, int(max_iter))):
        forces = np.zeros_like(pos_n)
        any_overlap = False
        for i in range(n):
            for j in range(i + 1, n):
                dx = float(pos_n[i, 0] - pos_n[j, 0])
                dy = float(pos_n[i, 1] - pos_n[j, 1])
                ox = float(hw[i] + hw[j]) - abs(dx)
                oy = float(hh[i] + hh[j]) - abs(dy)
                if ox > 0.0 and oy > 0.0:
                    any_overlap = True
                    sx = 1.0 if dx >= 0.0 else -1.0
                    sy = 1.0 if dy >= 0.0 else -1.0
                    if ox < oy:
                        push_x = 0.52 * ox * sx
                        push_y = 0.14 * oy * sy
                    else:
                        push_x = 0.14 * ox * sx
                        push_y = 0.52 * oy * sy
                    forces[i, 0] += push_x
                    forces[j, 0] -= push_x
                    forces[i, 1] += push_y
                    forces[j, 1] -= push_y

        # Gentle tether toward each anchor point
        forces += 0.08 * (ax_n - pos_n)
        pos_n += forces
        pos_n = np.clip(pos_n, -0.05, 1.05)
        if not any_overlap:
            break

    final_x = xmin + pos_n[:, 0] * x_span
    final_y = ymin + pos_n[:, 1] * y_span

    for i in range(n):
        lx, ly = float(final_x[i]), float(final_y[i])
        ax_x, ax_y = float(anc[i, 0]), float(anc[i, 1])
        disp = math.hypot(
            float(pos_n[i, 0] - ax_n[i, 0]), float(pos_n[i, 1] - ax_n[i, 1])
        )
        if arrow and disp > 0.012:
            ax.annotate(
                "",
                xy=(ax_x, ax_y),
                xytext=(lx, ly),
                arrowprops={
                    "color": "#7a8288",
                    "lw": 0.65,
                    "head_length": 3.5,
                    "head_width": 2.4,
                },
            )
        ax.text(lx, ly, texts[i], fontsize=float(fontsize), color=color, ha="center")
    return ax
