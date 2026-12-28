"""Genomic BED track and choropleth plotting helpers for Plotato."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TYPE_CHECKING
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, TransformLike

if TYPE_CHECKING:
    from .axes import Axes

import numpy as np

from ._bridge import axes_bridge
from ._extra_bio_geo_circos import _parse_bed_record
from ._extra_helpers import _pick_colors
from .axes import Mappable
from .colors import Colormap


def bed(
    ax: Axes,
    bed_records: Sequence[object],
    *,
    color: str | None = None,
    colors: ColorLike | ColorSequence | None = None,
    row_height: float = 0.6,
    alpha: float = 0.88,
    edgecolor: str = "#22252A",
    fontsize: float = 7.5,
    show_labels: bool = True,
) -> Any:
    """Plot linear genomic BED interval tracks grouped by chromosome.

    Groups BED intervals onto horizontal chromosome rows in first-seen order,
    draws filled feature rectangles, and optionally annotates each interval
    with its feature name.

    Parameters
    ----------
    ax : Axes
        Target Plotato axes onto which the linear BED tracks are rendered.
    bed_records : sequence of tuple or Mapping
        Genomic interval records formatted either as tuples
        ``(chrom, start, end[, name[, score[, color]]])`` or dicts with keys
        ``chrom`` (or ``sector``/``chr``), ``start``, ``end``, and optional
        ``name``, ``score``, and ``color``.
    color : str, optional
        Uniform fill color applied to all chromosome rows when ``colors`` is
        omitted and individual records do not specify a per-feature color.
    colors : sequence of color-like or str, optional
        Per-chromosome color palette overriding ``color`` (hex strings, named
        CSS colors, or RGB/RGBA tuples).
    row_height : float, default 0.6
        Vertical height of each interval rectangle in chromosome-row units
        (clamped to at least ``0.1``).
    alpha : float, default 0.88
        Rectangle fill opacity in ``[0, 1]``.
    edgecolor : str, default '#22252A'
        Border stroke color around each BED interval rectangle.
    fontsize : float, default 7.5
        Font size in points for feature name labels when ``show_labels=True``.
    show_labels : bool, default True
        Whether to print each record's ``name`` centered above its rectangle.

    Returns
    -------
    Axes
        The target axes formatted with chromosome y-ticks and interval tracks.

    Examples
    --------
    >>> import plotato as plt
    >>> peaks = [
    ...     ("chr1", 12.0, 28.0, "MYC_enh", 92.0, "#0072B2"),
    ...     ("chr1", 46.0, 64.0, "MYC_prom", 98.0, "#0072B2"),
    ...     ("chr2", 18.0, 39.0, "SOX2_enh", 85.0, "#009E73"),
    ...     ("chr2", 58.0, 74.0, "SOX2_tss", 94.0, "#009E73"),
    ...     ("chr3", 22.0, 50.0, "TP53_reg", 89.0, "#D55E00"),
    ... ]
    >>> fig, ax = plt.subplots(figsize=(6.4, 3.0))
    >>> ax.bed(peaks, row_height=0.55)
    >>> ax.format(title="ATAC-seq Chromatin Peak Intervals", xlabel="Genomic position (kb)")
    >>> fig.save("linear_bed_peaks.svg")
    """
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
    ax: Axes,
    geometries: Any,
    values: ArrayLike | None = None,
    cmap: ColormapLike = "Viridis",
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
    crs: TransformLike | None = None,
    missing_kw: Mapping[str, Any] | None = None,
    colorbar_kw: Mapping[str, object] | None = None,
    zorder: int | None = None,
    linewidth: float | None = None,
) -> Mappable:
    """Plot a choropleth map from country codes, vector files, GeoDataFrames, or polygon rings.

    When ``country=True`` or when ``geometries`` is a GeoJSON, Shapefile,
    GeoPackage, GeoParquet, or TopoJSON string/path with a property name in
    ``values``, rendering executes directly in Plotato's pure-Rust cartographic
    engine with zero Cartopy or Shapely dependency.

    Parameters
    ----------
    ax : Axes
        Target Cartesian or geographic Plotato axes onto which the polygons are drawn.
    geometries : Mapping, sequence, str, Path, or GeoDataFrame
        Spatial geometries to fill:

        - With ``country=True``: a ``{iso_or_name: value}`` mapping or sequence
          of ISO country codes / country names paired with ``values``.
        - File path or inline string for GeoJSON, TopoJSON, Shapefile (``.shp``),
          GeoPackage (``.gpkg``), or GeoParquet (``.parquet``/``.geoparquet``).
        - GeoJSON ``FeatureCollection`` dict, GeoDataFrame with a ``.geometry``
          column, or sequence of GeoJSON/``__geo_interface__``/``(N, 2)`` rings.
    values : array-like of float, str, or None, optional
        Numeric value per geometry controlling fill color, or a feature property
        column name when ``geometries`` is a GeoJSON/vector file, FeatureCollection,
        or GeoDataFrame. Ignored when ``country=True`` and ``geometries`` is a mapping.
    cmap : str or Colormap, default 'Viridis'
        Colormap name or Plotato :class:`Colormap` mapping numeric values to colors.
    vmin : float, optional
        Lower bound of the color normalization scale; defaults to finite minimum.
    vmax : float, optional
        Upper bound of the color normalization scale; defaults to finite maximum.
    edgecolor : str, optional
        Polygon boundary stroke color (defaults to ``'#22252A'`` in Python fallback).
    edgewidth : float, optional
        Polygon boundary stroke width in points (overrides ``linewidth``).
    alpha : float, optional
        Polygon fill opacity in ``[0, 1]``.
    colorbar : bool or str, default True
        Whether to attach a colorbar automatically, or a placement string
        (``'r'``, ``'l'``, ``'t'``, ``'b'``) forwarded as ``loc``.
    label : str, optional
        Colorbar title label applied when ``colorbar`` is enabled.
    country : bool, default False
        If ``True``, resolve ``geometries`` against Plotato's built-in Natural Earth
        country boundaries in pure Rust.
    layer : str, optional
        Optional layer name when reading multi-layer GeoPackage (``.gpkg``) files.
    crs : str or Any, optional
        Optional source coordinate reference system override forwarded to the
        vector loader for reprojection to WGS84 lon/lat.
    missing_kw : Mapping of str to Any, optional
        Styling overrides for geometries with ``NaN``/missing values (keys
        ``facecolor``/``color``, ``edgecolor``, ``edgewidth``/``linewidth``,
        ``alpha``, and ``hatch``).
    colorbar_kw : Mapping of str to Any, optional
        Additional keyword arguments forwarded to ``ax.colorbar``.
    zorder : int, optional
        Drawing layer order for the rendered choropleth polygons.
    linewidth : float, optional
        Alias for ``edgewidth`` used when ``edgewidth`` is ``None``.

    Returns
    -------
    Mappable
        Color-mapped handle referencing the choropleth scale for colorbar reuse.

    Raises
    ------
    ValueError
        If the number of geometries does not match the length of ``values``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(33)
    >>> polys = [
    ...     np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
    ...     np.array([[1.0, 0.0], [2.2, 0.0], [2.2, 1.0], [1.0, 1.0]]),
    ...     np.array([[0.0, 1.0], [1.1, 1.0], [1.1, 2.0], [0.0, 2.0]]),
    ...     np.array([[1.1, 1.0], [2.2, 1.0], [2.2, 2.0], [1.1, 2.0]]),
    ... ]
    >>> scores = rng.uniform(12.0, 48.0, size=len(polys))
    >>> fig, ax = plt.subplots(figsize=(5.2, 4.2))
    >>> ax.choropleth(polys, scores, cmap="YlGnBu", label="Incidence per 100k")
    >>> ax.format(title="Regional Disease Incidence Choropleth")
    >>> fig.save("regional_choropleth.svg")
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
        dmin, dmax = axes_bridge(ax).call_axes(
            "add_country_choropleth",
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
            dmin, dmax = axes_bridge(ax).call_axes(
                "add_geojson_choropleth",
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
        geom_list = list(getattr(geom_obj, "geometry"))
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
