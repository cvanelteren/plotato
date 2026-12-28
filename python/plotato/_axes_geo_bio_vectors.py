"""Geographic vector, GeoJSON, and basemap methods for Plotato Axes."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, TYPE_CHECKING, cast
from ._typing import (
    ColorLike,
    ColorSequence,
    ColormapLike,
    GuidePlacement,
    TransformLike,
)
import numpy as np
from ._axes_helpers import Mappable
from ._typing import BasemapName
from .colors import Colormap, parse_color_rgba, rgba_to_hex

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioVectorsMixin(_MixinBase):
    """Geographic vector, GeoJSON, and basemap methods for Plotato Axes."""

    def geo_vector(
        self,
        source: Any,
        *,
        layer: str | None = None,
        crs: TransformLike | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        linewidth: float = 0.8,
        alpha: float | None = None,
        color: ColorLike | ColorSequence | None = None,
        size: float = 24.0,
        marker: str = "o",
        column: str | None = None,
        cmap: ColormapLike = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        missing_color: Any = None,
        colorbar: GuidePlacement = False,
        colorbar_kw: Mapping[str, object] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: object,
    ) -> Mappable | Axes:
        """Plot geographic vector overlays (GeoJSON, TopoJSON, Shapefile, GeoPackage, GeoParquet, or ``__geo_interface__``).

        Projects Polygons, MultiPolygons, LineStrings, MultiLineStrings, Points, and
        MultiPoints cleanly across all 51 built-in geographic projections with antimeridian
        seam handling and zero mandatory ``geopandas``/``shapely``/``fiona`` dependency.

        Parameters
        ----------
        source : Path, str, dict, or __geo_interface__ object
            Path to ``.geojson``/``.json``, ``.topojson``, ``.shp`` (ESRI Shapefile),
            ``.gpkg`` (OGC GeoPackage), or ``.parquet``/``.geoparquet`` (GeoParquet);
            a GeoJSON dict or string; or any object implementing ``__geo_interface__``
            (e.g. ``GeoDataFrame``, ``shapely`` geometries).
        layer : str, optional
            Feature layer name when reading a multi-layer GeoPackage (``.gpkg``).
        crs : str, Mapping, or CRS-like, optional
            Explicit source CRS overriding any CRS embedded in a Shapefile ``.prj``,
            GeoParquet metadata, or ``__geo_interface__`` object. Coordinates are
            reprojected exactly once from ``crs`` to WGS84 (built-in CRSs in pure Rust;
            exotic CRSs via ``pyproj`` when installed).
        facecolor, edgecolor : color-like, optional
            Fill and stroke colors for polygon geometries.
        linewidth : float, default 0.8
            Stroke width in points for polygon edges and polylines.
        alpha : float, optional
            Opacity in ``[0, 1]``.
        color : color-like, optional
            Convenience uniform color for lines/points (and polygon fill if ``facecolor``
            is omitted).
        size : float, default 24.0
            Marker area in points² for Point/MultiPoint geometries.
        marker : str, default "o"
            Marker shape for Point/MultiPoint geometries.
        column : str, optional
            Feature attribute column name for continuous choropleth coloring.
        cmap : str or Colormap, default "Viridis"
            Colormap used when ``column`` is specified.
        vmin, vmax : float, optional
            Explicit normalization bounds when ``column`` is specified.
        missing_color : color-like, optional
            Fallback color for features with missing / ``NaN`` attribute values.
        colorbar : bool or str, default False
            If truthy and ``column`` is specified, attach a colorbar.
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional legend label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable or Axes
            Returns a ``Mappable`` when ``column`` is provided, otherwise ``self``.

        Examples
        --------
        >>> import plotato as plt
        >>> fc = {
        ...     "type": "FeatureCollection",
        ...     "features": [
        ...         {"type": "Feature", "properties": {"score": 0.82}, "geometry": {"type": "Polygon", "coordinates": [[[-20.0, 20.0], [10.0, 20.0], [10.0, 45.0], [-20.0, 45.0], [-20.0, 20.0]]]}},
        ...         {"type": "Feature", "properties": {"score": 0.35}, "geometry": {"type": "Polygon", "coordinates": [[[10.0, 20.0], [40.0, 20.0], [40.0, 45.0], [10.0, 45.0], [10.0, 20.0]]]}},
        ...     ],
        ... }
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.4)
        >>> m = ax.geo_vector(fc, column="score", cmap="Plasma", colorbar="b", label="Score ($s$)")
        >>> assert "<svg" in fig.to_svg()
        """
        import json as _json

        from . import geo_io as _geo_io

        fc = _geo_io.load_geo_vector(source, crs=crs, layer=layer)
        raw_features = fc.get("features", [])

        def _coerce_hex(col_val: object) -> str | None:
            if col_val is None:
                return None
            if isinstance(col_val, str):
                low = col_val.strip().lower()
                if low in ("none", "transparent", ""):
                    return "none"
                return col_val
            return rgba_to_hex(parse_color_rgba(col_val), include_alpha=True)

        def _extract_val(props: Mapping[str, Any], col_name: str) -> float:
            raw_v = props.get(col_name)
            if raw_v is None or isinstance(raw_v, bool):
                return float("nan")
            try:
                v = float(raw_v)
                return v if np.isfinite(v) else float("nan")
            except (TypeError, ValueError):
                return float("nan")

        def _iter_atomic_geoms(geom: object) -> list[dict[str, Any]]:
            if not isinstance(geom, Mapping):
                return []
            gt = geom.get("type")
            if gt == "GeometryCollection":
                out_g: list[dict[str, object]] = []
                for sub in geom.get("geometries", []):
                    out_g.extend(_iter_atomic_geoms(sub))
                return out_g
            return [dict(geom)]

        poly_features = []
        line_entries: list[tuple[list[list[float]], float]] = []
        point_xs: list[float] = []
        point_ys: list[float] = []
        point_vals: list[float] = []
        all_col_vals: list[float] = []

        for feat in raw_features:
            props = feat.get("properties") or {}
            geom = feat.get("geometry")
            if geom is None:
                continue
            val = _extract_val(props, column) if column is not None else float("nan")
            if column is not None and np.isfinite(val):
                all_col_vals.append(val)

            for ag in _iter_atomic_geoms(geom):
                gt = ag.get("type")
                coords = ag.get("coordinates")
                if not coords:
                    continue
                if gt in ("Polygon", "MultiPolygon"):
                    poly_features.append(
                        {
                            "type": "Feature",
                            "geometry": ag,
                            "properties": {
                                "__plotato_val__": (val if np.isfinite(val) else None)
                            },
                        }
                    )
                elif gt == "LineString":
                    line_entries.append((coords, val))
                elif gt == "MultiLineString":
                    for sub_line in coords:
                        if sub_line:
                            line_entries.append((sub_line, val))
                elif gt == "Point":
                    if len(coords) >= 2:
                        point_xs.append(float(coords[0]))
                        point_ys.append(float(coords[1]))
                        point_vals.append(val)
                elif gt == "MultiPoint":
                    for pt in coords:
                        if len(pt) >= 2:
                            point_xs.append(float(pt[0]))
                            point_ys.append(float(pt[1]))
                            point_vals.append(val)

        eff_edge = _coerce_hex(edgecolor)
        eff_missing = _coerce_hex(missing_color)
        eff_zorder = int(zorder) if zorder is not None else None

        if column is not None:
            val_arr = np.asarray(all_col_vals, dtype=np.float64)
            mappable = self._resolve_2d_style(
                val_arr if val_arr.size > 0 else np.asarray([0.0, 1.0]),
                cmap=cmap,
                colormap=kwargs.pop("colormap", None),
                vmin=vmin,
                vmax=vmax,
                norm=kwargs.pop("norm", None),
                default_discrete=False,
            )
            mappable.cbar_label = str(column)
            lo, hi = float(mappable.vmin), float(mappable.vmax)
            cm_obj = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
            span = (hi - lo) if abs(hi - lo) > 1e-15 else 1.0
            miss_hex = (
                eff_missing
                if (eff_missing is not None and eff_missing != "none")
                else "#d1d5db"
            )

            if poly_features:
                poly_fc = {
                    "type": "FeatureCollection",
                    "features": poly_features,
                }
                self._handle.add_geojson_choropleth(
                    self._id,
                    _json.dumps(poly_fc),
                    "__plotato_val__",
                    colormap=mappable.colormap,
                    vmin=lo,
                    vmax=hi,
                    edgecolor=None if eff_edge == "none" else eff_edge,
                    edgewidth=0.0 if eff_edge == "none" else float(linewidth),
                    alpha=float(alpha) if alpha is not None else 0.9,
                    missing_color=miss_hex,
                    zorder=eff_zorder,
                )

            if line_entries:
                line_alpha = float(alpha) if alpha is not None else 0.9
                for idx_l, (coords_l, v_l) in enumerate(line_entries):
                    xs = [float(p[0]) for p in coords_l if len(p) >= 2]
                    ys = [float(p[1]) for p in coords_l if len(p) >= 2]
                    if len(xs) < 2:
                        continue
                    if np.isfinite(v_l):
                        t = float(np.clip((v_l - lo) / span, 0.0, 1.0))
                        c_hex = rgba_to_hex(cm_obj.sample_rgba(t), include_alpha=False)
                    else:
                        c_hex = miss_hex
                    self.plot(
                        xs,
                        ys,
                        color=c_hex,
                        linewidth=float(linewidth),
                        alpha=line_alpha,
                        label=label if (idx_l == 0 and not poly_features) else None,
                        zorder=eff_zorder,
                    )

            if point_xs:
                pt_alpha = float(alpha) if alpha is not None else 0.95
                self.scatter(
                    point_xs,
                    point_ys,
                    c=point_vals,
                    cmap=cmap,
                    vmin=lo,
                    vmax=hi,
                    s=float(size),
                    marker=marker,
                    edgecolor=None if eff_edge == "none" else eff_edge,
                    alpha=pt_alpha,
                    label=label if (not poly_features and not line_entries) else None,
                    zorder=eff_zorder,
                )

            self._last_mappable = mappable
            self._maybe_add_guides(
                mappable,
                colorbar=colorbar,
                colorbar_kw=colorbar_kw,
            )
            return mappable

        # Uniform styling mode (column is None)
        if poly_features:
            eff_face = _coerce_hex(facecolor if facecolor is not None else color)
            if eff_face is None:
                eff_face = "#4c78a8"
            poly_alpha = float(alpha) if alpha is not None else 0.65
            if eff_face == "none":
                fill_col = "#000000"
                fill_alpha = 0.0
            else:
                fill_col = eff_face
                fill_alpha = poly_alpha
            poly_edge = eff_edge if eff_edge is not None else "#1f2937"
            poly_fc = {
                "type": "FeatureCollection",
                "features": poly_features,
            }
            self._handle.add_geojson_choropleth(
                self._id,
                _json.dumps(poly_fc),
                "__plotato_missing_prop__",
                colormap="Viridis",
                edgecolor=None if poly_edge == "none" else poly_edge,
                edgewidth=0.0 if poly_edge == "none" else float(linewidth),
                alpha=fill_alpha,
                missing_color=fill_col,
                missing_alpha=fill_alpha,
                zorder=eff_zorder,
            )

        if line_entries:
            eff_line = _coerce_hex(
                color
                if color is not None
                else (edgecolor if edgecolor is not None else "#1f2937")
            )
            if eff_line is None or eff_line == "none":
                eff_line = "#1f2937"
            line_alpha = float(alpha) if alpha is not None else 0.9
            # Batch polylines with NaN separators into a single line series for speed
            bx: list[float] = []
            by: list[float] = []
            for coords_l, _ in line_entries:
                pts = [(float(p[0]), float(p[1])) for p in coords_l if len(p) >= 2]
                if len(pts) < 2:
                    continue
                if bx:
                    bx.append(float("nan"))
                    by.append(float("nan"))
                for px, py in pts:
                    bx.append(px)
                    by.append(py)
            if bx:
                self.plot(
                    bx,
                    by,
                    color=eff_line,
                    linewidth=float(linewidth),
                    alpha=line_alpha,
                    label=label if not poly_features else None,
                    zorder=eff_zorder,
                )

        if point_xs:
            eff_pt = _coerce_hex(
                color
                if color is not None
                else (facecolor if facecolor is not None else "#e45756")
            )
            if eff_pt is None or eff_pt == "none":
                eff_pt = "#e45756"
            pt_alpha = float(alpha) if alpha is not None else 0.92
            self.scatter(
                point_xs,
                point_ys,
                color=eff_pt,
                s=float(size),
                marker=marker,
                edgecolor=None if eff_edge == "none" else eff_edge,
                alpha=pt_alpha,
                label=label if (not poly_features and not line_entries) else None,
                zorder=eff_zorder,
            )

        return cast("Axes", self)

    def geojson(
        self,
        source: object,
        *,
        layer: str | None = None,
        crs: TransformLike | None = None,
        facecolor: ColorLike | ColorSequence | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        linewidth: float = 0.8,
        alpha: float | None = None,
        color: ColorLike | ColorSequence | None = None,
        size: float = 24.0,
        marker: str = "o",
        column: str | None = None,
        cmap: ColormapLike = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        missing_color: object = None,
        colorbar: GuidePlacement = False,
        colorbar_kw: dict[str, object] | None = None,
        label: str | None = None,
        zorder: int | None = None,
        **kwargs: object,
    ) -> Mappable | Axes:
        """Plot a GeoJSON, TopoJSON, Shapefile (``.shp``), GeoPackage (``.gpkg``), or GeoParquet vector layer.

        Auto-dispatches by file extension (``.geojson``, ``.json``, ``.topojson``,
        ``.shp``, ``.gpkg``, ``.parquet``, ``.geoparquet``) and delegates to
        :meth:`geo_vector` across all 51 geographic projections and Cartesian axes.

        Parameters
        ----------
        source : Path, str, dict, or __geo_interface__ object
            Path to a vector GIS file, GeoJSON/TopoJSON string or dict, or
            ``__geo_interface__`` object.
        layer : str, optional
            Layer name when reading a multi-layer GeoPackage (``.gpkg``).
        crs : str, Mapping, or CRS-like, optional
            Explicit source CRS overriding embedded metadata.
        facecolor, edgecolor, color : color-like, optional
            Uniform fill, stroke, or marker/line colors.
        linewidth : float, default 0.8
            Stroke width in points for polygon edges and polylines.
        alpha : float, optional
            Opacity in ``[0, 1]``.
        size : float, default 24.0
            Marker area in points² for Point/MultiPoint geometries.
        marker : str, default "o"
            Marker shape for Point/MultiPoint geometries.
        column : str, optional
            Feature attribute column name for continuous choropleth coloring.
        cmap : str or Colormap, default "Viridis"
            Colormap used when ``column`` is specified.
        vmin, vmax : float, optional
            Explicit normalization bounds when ``column`` is specified.
        missing_color : color-like, optional
            Fallback color for features with missing / ``NaN`` values.
        colorbar : bool or str, default False
            If truthy and ``column`` is specified, attach a colorbar.
        colorbar_kw : dict, optional
            Extra keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str, optional
            Optional legend label.
        zorder : int, optional
            Drawing layer order.

        Returns
        -------
        Mappable or Axes
            Returns a ``Mappable`` when ``column`` is provided, otherwise ``self``.

        Examples
        --------
        >>> import plotato as plt
        >>> fc = {
        ...     "type": "FeatureCollection",
        ...     "features": [
        ...         {"type": "Feature", "properties": {"name": "Zone A"}, "geometry": {"type": "Polygon", "coordinates": [[[-15.0, 30.0], [20.0, 30.0], [20.0, 55.0], [-15.0, 55.0], [-15.0, 30.0]]]}},
        ...     ],
        ... }
        >>> fig, ax = plt.subplots(proj="robinson", refwidth=4.4)
        >>> ax.basemap("minimal")
        >>> ax.geojson(fc, facecolor="#4c78a8", edgecolor="white", linewidth=0.9)
        >>> assert "<svg" in fig.to_svg()
        """
        return self.geo_vector(
            source,
            layer=layer,
            crs=crs,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=linewidth,
            alpha=alpha,
            color=color,
            size=size,
            marker=marker,
            column=column,
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            missing_color=missing_color,
            colorbar=colorbar,
            colorbar_kw=colorbar_kw,
            label=label,
            zorder=zorder,
            **kwargs,
        )

    def basemap(self, preset: BasemapName | str = "physical") -> Axes:
        """Apply a curated cartographic basemap theme to a geographic axes.

        Coordinates land, ocean, coastlines, borders, lakes, rivers, graticules,
        canvas facecolor, and frame contrast in a single call.

        Parameters
        ----------
        preset : {"physical", "dark", "minimal", "voyager", "ocean", "blueprint"} or str, default "physical"
            Named basemap preset (also accepts common aliases).

        Returns
        -------
        Axes
            This axes for method chaining.

        Examples
        --------
        >>> import plotato as plt
        >>> fig, ax = plt.subplots(proj="eqearth", refwidth=4.6)
        >>> ax.basemap("dark")
        >>> ax.format(title="Equal Earth Dark Basemap")
        >>> svg = fig.to_svg()
        >>> assert "<svg" in svg
        """
        self._handle.set_basemap(self._id, str(preset))
        return cast("Axes", self)
