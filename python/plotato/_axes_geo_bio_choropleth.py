"""Bivariate choropleth and cartogram methods for Plotato Axes."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, ColorLike, ColorSequence, ColormapLike, LabelLike
import numpy as np
from ._axes_helpers import Mappable, _coerce_single_color
from .colors import Colormap

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesGeoBioChoroplethMixin(_MixinBase):
    """Bivariate choropleth and cartogram methods for Plotato Axes."""

    def bivariate_choropleth(
        self,
        geometries: Any,
        x_values: Any = None,
        y_values: Any = None,
        *,
        n_bins: int = 3,
        palette: str = "stevens_blue_pink",
        custom_colors: Sequence[Sequence[str]] | None = None,
        binning: str = "quantile",
        x_breaks: Sequence[float] | None = None,
        y_breaks: Sequence[float] | None = None,
        country: bool = False,
        resolution: str = "110m",
        cache_dir: Any = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        edgewidth: float | None = None,
        alpha: float | None = None,
        missing_color: Any = None,
        missing_alpha: float | None = None,
        legend: bool = True,
        legend_shape: str = "diamond",
        legend_bounds: Sequence[float] | None = None,
        legend_loc: str = "lower left",
        legend_size: float = 0.26,
        x_label: str = "X",
        y_label: str = "Y",
        legend_fontsize: float | None = None,
        legend_bg_color: Any = None,
        zorder: int | None = None,
    ) -> dict[str, object]:
        """Draw a 3x3 or 4x4 bivariate choropleth map with an automatic diamond or square 2D legend.

        Supports Natural Earth country codes (with `country=True`), GeoJSON, TopoJSON,
        GeoParquet, Shapefiles, GeoDataFrames, and raw polygon rings.

        Parameters
        ----------
        geometries : Mapping, str, Path, GeoDataFrame, or sequence of polygon rings
            Country-to-(x, y) mapping or code sequence (when ``country=True``),
            GeoJSON/TopoJSON/GeoParquet/Shapefile path or string, or polygon rings.
        x_values, y_values : array-like of float, str, or None, optional
            Numeric arrays per feature for the horizontal and vertical bivariate
            axes, or feature property/column names when ``geometries`` is a
            vector dataset (omitted when ``geometries`` maps codes to ``(x, y)``).
        n_bins : int, default 3
            Grid dimension along each axis (3 for 3x3, 4 for 4x4; valid range 2..5).
        palette : str, default "stevens_blue_pink"
            Built-in bivariate palette: "stevens_blue_pink", "joshua_teal_purple",
            "brown_teal", or "custom" (paired with ``custom_colors``).
        custom_colors : sequence of sequence of str or None, optional
            Explicit ``n_bins x n_bins`` matrix of hex color strings used when
            ``palette="custom"``.
        binning : {"quantile", "equal", "manual"}, default "quantile"
            2D binning strategy along X and Y.
        x_breaks : sequence of float or None, optional
            Explicit monotonically increasing bin edges along X used when
            ``binning="manual"``.
        y_breaks : sequence of float or None, optional
            Explicit monotonically increasing bin edges along Y used when
            ``binning="manual"``.
        country : bool, default False
            When ``True``, match keys or codes in ``geometries`` against
            Natural Earth country polygons.
        resolution : {'110m', '50m', '10m'}, default '110m'
            Natural Earth country boundary scale used when ``country=True``.
        cache_dir : str, PathLike, or None, optional
            Filesystem directory path containing cached high-resolution Natural
            Earth boundaries for ``'50m'`` or ``'10m'`` country maps.
        edgecolor : str, tuple, or None, optional
            Polygon outline color specification (hex/CSS color or RGB/RGBA tuple)
            drawn around every choropleth region.
        edgewidth : float or None, optional
            Polygon border stroke width in points.
        alpha : float or None, optional
            Polygon fill opacity in ``[0.0, 1.0]``.
        missing_color : str, tuple, or None, optional
            Fill color specification applied to geometries with missing or NaN
            X/Y values.
        missing_alpha : float or None, optional
            Fill opacity in ``[0.0, 1.0]`` for regions with missing values.
        legend : bool, default True
            Attach an automatic 2D inset legend with directional axis arrows and labels.
        legend_shape : {"diamond", "square"}, default "diamond"
            Draw the 2D legend rotated 45 degrees as a diamond or upright as a square.
        legend_bounds : sequence of 4 floats or None, optional
            Explicit ``[x, y, width, height]`` placement box for the 2D inset
            legend in axes-fraction coordinates.
        legend_loc : str, default "lower left"
            Named corner anchor for the 2D inset legend when ``legend_bounds``
            is not given.
        legend_size : float, default 0.26
            Relative width/height fraction of the 2D inset legend box.
        x_label : str, default "X"
            Axis label printed along the X direction of the 2D bivariate legend.
        y_label : str, default "Y"
            Axis label printed along the Y direction of the 2D bivariate legend.
        legend_fontsize : float or None, optional
            Font size in points for the 2D bivariate legend axis labels.
        legend_bg_color : str, tuple, or None, optional
            Background fill color specification for the 2D bivariate legend
            card (hex/CSS name or RGBA tuple).
        zorder : int or None, optional
            Drawing order layer for the choropleth polygons.

        Returns
        -------
        dict
            Dictionary with ``n_bins``, ``x_edges``, ``y_edges``, ``bins``, and ``palette``.

        Examples
        --------
        >>> import plotato as plt
        >>> data = {
        ...     "USA": (0.82, 0.74),
        ...     "CAN": (0.79, 0.88),
        ...     "BRA": (0.45, 0.62),
        ...     "DEU": (0.86, 0.81),
        ...     "IND": (0.38, 0.41),
        ...     "AUS": (0.84, 0.77),
        ... }
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.6)
        >>> res = ax.bivariate_choropleth(data, country=True, x_label="GDP ($x$)", y_label="HDI ($y$)")
        >>> assert res["n_bins"] == 3 and "<svg" in fig.to_svg()
        """
        import os

        from . import geo_io as _geo_io

        eff_custom = (
            [[str(c) for c in row] for row in custom_colors]
            if custom_colors is not None
            else None
        )
        eff_x_breaks = [float(v) for v in x_breaks] if x_breaks is not None else None
        eff_y_breaks = [float(v) for v in y_breaks] if y_breaks is not None else None
        eff_bounds = (
            [float(v) for v in legend_bounds] if legend_bounds is not None else None
        )
        if eff_bounds is not None and len(eff_bounds) != 4:
            raise ValueError(
                f"legend_bounds must have 4 elements [x, y, w, h], got {len(eff_bounds)}"
            )

        common_kw = {
            "n_bins": int(n_bins),
            "palette": str(palette),
            "custom_colors": eff_custom,
            "binning": str(binning),
            "x_breaks": eff_x_breaks,
            "y_breaks": eff_y_breaks,
            "edgecolor": _coerce_single_color(edgecolor),
            "edgewidth": float(edgewidth) if edgewidth is not None else None,
            "alpha": float(alpha) if alpha is not None else None,
            "missing_color": _coerce_single_color(missing_color),
            "missing_alpha": float(missing_alpha)
            if missing_alpha is not None
            else None,
            "show_legend": bool(legend),
            "legend_shape": str(legend_shape),
            "legend_bounds": eff_bounds,
            "legend_loc": str(legend_loc),
            "legend_size": float(legend_size),
            "x_label": str(x_label),
            "y_label": str(y_label),
            "legend_fontsize": float(legend_fontsize)
            if legend_fontsize is not None
            else None,
            "legend_bg_color": _coerce_single_color(legend_bg_color),
            "zorder": int(zorder) if zorder is not None else None,
        }

        if country:
            if isinstance(geometries, Mapping):
                codes = [str(k) for k in geometries.keys()]
                xs_c = [float(v[0]) for v in geometries.values()]
                ys_c = [float(v[1]) for v in geometries.values()]
            else:
                codes = [str(k) for k in geometries]
                xs_c = [
                    float(v) for v in np.asarray(x_values, dtype=np.float64).ravel()
                ]
                ys_c = [
                    float(v) for v in np.asarray(y_values, dtype=np.float64).ravel()
                ]
            res = self._handle.add_country_bivariate_choropleth(
                self._id,
                codes,
                xs_c,
                ys_c,
                resolution=str(resolution),
                cache_dir=os.fspath(cache_dir) if cache_dir is not None else None,
                **common_kw,
            )
            return dict(res)

        # Vector file / GeoJSON / TopoJSON / GeoParquet / __geo_interface__ with property names
        if isinstance(x_values, str) and isinstance(y_values, str):
            if isinstance(geometries, str) and geometries.lstrip().startswith("{"):
                geo_text = geometries
            else:
                fc = _geo_io.load_geo_vector(geometries)
                geo_text = json.dumps(fc)
            res = self._handle.add_geojson_bivariate_choropleth(
                self._id,
                geo_text,
                x_values,
                y_values,
                **common_kw,
            )
            return dict(res)

        # Arbitrary vector features or raw polygon rings with explicit x_values & y_values arrays
        from ._extra_bio_geo import _extract_geo_rings

        if (
            isinstance(geometries, (str, os.PathLike))
            or hasattr(geometries, "__geo_interface__")
            or (isinstance(geometries, Mapping) and "type" in geometries)
        ):
            fc = _geo_io.load_geo_vector(geometries)
            geom_list = [f.get("geometry") for f in fc.get("features", [])]
        else:
            geom_list = list(geometries)

        rings_per_feat: list[list[list[tuple[float, float]]]] = []
        for g in geom_list:
            arr_rings = _extract_geo_rings(g)
            rings_per_feat.append(
                [
                    [(float(p[0]), float(p[1])) for p in r[:, :2]]
                    for r in arr_rings
                    if r.ndim == 2 and r.shape[0] >= 3 and r.shape[1] >= 2
                ]
            )
        xs_arr = [float(v) for v in np.asarray(x_values, dtype=np.float64).ravel()]
        ys_arr = [float(v) for v in np.asarray(y_values, dtype=np.float64).ravel()]
        res = self._handle.add_rings_bivariate_choropleth(
            self._id,
            rings_per_feat,
            xs_arr,
            ys_arr,
            **common_kw,
        )
        return dict(res)

    def cartogram(
        self,
        geometries: Any,
        values: ArrayLike | None = None,
        *,
        kind: str = "dorling",
        color_values: Any = None,
        labels: bool | LabelLike | None = None,
        country: bool = False,
        resolution: str = "110m",
        cache_dir: Any = None,
        cmap: ColormapLike = "Viridis",
        vmin: float | None = None,
        vmax: float | None = None,
        edgecolor: ColorLike | ColorSequence | None = None,
        edgewidth: float | None = None,
        alpha: float | None = None,
        max_iter: int = 450,
        padding: float = 0.0,
        area_scale: float = 0.24,
        show_background: bool = True,
        show_labels: bool = False,
        label_fontsize: float = 7.0,
        grid_size: int = 48,
        diffusion_passes: int = 3,
        colorbar: bool | str = False,
        colorbar_kw: Mapping[str, object] | None = None,
        label: str | None = None,
        zorder: int | None = None,
    ) -> dict[str, object]:
        """Draw a pure-Rust Dorling (non-overlapping circle) or Contiguous area cartogram.

        Parameters
        ----------
        geometries : Mapping, str, Path, GeoDataFrame, or sequence of polygon rings
            Country mapping/codes (with ``country=True``), GeoJSON/TopoJSON/GeoParquet/Shapefile,
            or raw polygon rings.
        values : array-like of float, str, or None, optional
            Positive area-proportional scalar values per region, or a property
            name when ``geometries`` is a vector dataset (omitted when
            ``geometries`` maps country codes to values).
        kind : {"dorling", "contiguous"}, default "dorling"
            "dorling" computes a force-directed non-overlapping circle cartogram;
            "contiguous" computes a Gastner-Newman 2D diffusion density-equalizing cartogram.
        color_values : array-like, Mapping, str, or None, optional
            Optional second scalar variable controlling fill color across
            regions (defaults to ``values`` when omitted).
        labels : sequence of str, str, or None, optional
            Optional region label strings (or GeoJSON property name) printed
            inside Dorling circles when ``show_labels=True``.
        country : bool, default False
            When ``True``, match keys or codes in ``geometries`` against
            Natural Earth country polygons.
        resolution : {'110m', '50m', '10m'}, default '110m'
            Natural Earth country boundary scale used when ``country=True``.
        cache_dir : str, PathLike, or None, optional
            Filesystem directory path storing cached Natural Earth country
            boundaries for ``'50m'`` or ``'10m'`` maps.
        cmap : str or Colormap, default "Viridis"
            Colormap name or ``Colormap`` instance applied to circles or
            deformed polygons.
        vmin : float or None, optional
            Lower color-normalization bound (auto-scaled from data when ``None``).
        vmax : float or None, optional
            Upper color-normalization bound (auto-scaled from data when ``None``).
        edgecolor : str, tuple, or None, optional
            Outline color specification (hex/CSS color or RGB/RGBA tuple) for
            Dorling circles or deformed region polygons.
        edgewidth : float or None, optional
            Outline stroke width in points.
        alpha : float or None, optional
            Fill opacity in ``[0.0, 1.0]``.
        max_iter : int, default 450
            Maximum force-relaxation iterations for ``kind="dorling"``.
        padding : float, default 0.0
            Minimum clearance gap between neighboring Dorling circles in
            projected coordinate units.
        area_scale : float, default 0.24
            Overall radius scaling factor controlling Dorling circle sizes
            relative to the map extent.
        show_background : bool, default True
            When ``True``, render faint reference outlines of the undeformed
            geography beneath the cartogram.
        show_labels : bool, default False
            When ``True``, draw region labels centered on each Dorling circle.
        label_fontsize : float, default 7.0
            Font size in points for region labels when ``show_labels=True``.
        grid_size : int, default 48
            Diffusion grid resolution along each axis for ``kind="contiguous"``.
        diffusion_passes : int, default 3
            Number of Gastner-Newman density-equalizing diffusion passes for
            ``kind="contiguous"``.
        colorbar : bool or str, default False
            Attach a colorbar when ``True`` or a location string such as ``"b"``
            or ``"r"``.
        colorbar_kw : Mapping or None, optional
            Additional keyword arguments forwarded to ``ax.colorbar(...)``.
        label : str or None, optional
            Colorbar title string applied when ``colorbar`` is enabled.
        zorder : int or None, optional
            Drawing order layer for the cartogram artists.

        Returns
        -------
        dict
            Dictionary with ``kind``, ``mappable``, ``vmin``, ``vmax``, ``circles``,
            ``max_overlap``, ``initial_area_error``, ``final_area_error``,
            ``deformed_areas``, and ``target_areas``.

        Examples
        --------
        >>> import plotato as plt
        >>> pop_m = {"USA": 335.0, "BRA": 216.0, "DEU": 84.0, "FRA": 68.0, "IND": 1428.0, "JPN": 124.0}
        >>> fig, ax = plt.subplots(proj="robin", refwidth=4.6)
        >>> res = ax.cartogram(pop_m, country=True, kind="dorling", cmap="Viridis", colorbar="b", label="Population ($N$, M)")
        >>> assert res["kind"] == "dorling" and "<svg" in fig.to_svg()
        """
        import os

        from . import geo_io as _geo_io

        cm = cmap if isinstance(cmap, Colormap) else Colormap(cmap)
        cmap_name = cm.to_plotato_name()

        common_kw = {
            "kind": str(kind),
            "colormap": cmap_name,
            "vmin": float(vmin) if vmin is not None else None,
            "vmax": float(vmax) if vmax is not None else None,
            "edgecolor": _coerce_single_color(edgecolor),
            "edgewidth": float(edgewidth) if edgewidth is not None else None,
            "alpha": float(alpha) if alpha is not None else None,
            "max_iter": int(max_iter),
            "padding": float(padding),
            "area_scale": float(area_scale),
            "show_background": bool(show_background),
            "show_labels": bool(show_labels),
            "label_fontsize": float(label_fontsize),
            "grid_size": int(grid_size),
            "diffusion_passes": int(diffusion_passes),
            "zorder": int(zorder) if zorder is not None else None,
        }

        if country:
            if isinstance(geometries, Mapping):
                codes = [str(k) for k in geometries.keys()]
                vals = [float(v) for v in geometries.values()]
            else:
                codes = [str(k) for k in geometries]
                vals = [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]
            col_codes: list[str] | None = None
            col_vals: list[float] | None = None
            if isinstance(color_values, Mapping):
                col_codes = [str(k) for k in color_values.keys()]
                col_vals = [float(v) for v in color_values.values()]
            elif color_values is not None:
                col_codes = list(codes)
                col_vals = [
                    float(v) for v in np.asarray(color_values, dtype=np.float64).ravel()
                ]
            res = dict(
                self._handle.add_country_cartogram(
                    self._id,
                    codes,
                    vals,
                    color_codes=col_codes,
                    color_values=col_vals,
                    resolution=str(resolution),
                    cache_dir=os.fspath(cache_dir) if cache_dir is not None else None,
                    **common_kw,
                )
            )
        elif isinstance(values, str):
            if isinstance(geometries, str) and geometries.lstrip().startswith("{"):
                geo_text = geometries
            else:
                fc = _geo_io.load_geo_vector(geometries)
                geo_text = json.dumps(fc)
            res = dict(
                self._handle.add_geojson_cartogram(
                    self._id,
                    geo_text,
                    values,
                    color_property=str(color_values)
                    if isinstance(color_values, str)
                    else None,
                    label_property=str(labels) if isinstance(labels, str) else None,
                    **common_kw,
                )
            )
        else:
            from ._extra_bio_geo import _extract_geo_rings

            if (
                isinstance(geometries, (str, os.PathLike))
                or hasattr(geometries, "__geo_interface__")
                or (isinstance(geometries, Mapping) and "type" in geometries)
            ):
                fc = _geo_io.load_geo_vector(geometries)
                geom_list = [f.get("geometry") for f in fc.get("features", [])]
            else:
                geom_list = list(geometries)
            rings_per_feat: list[list[list[tuple[float, float]]]] = []
            for g in geom_list:
                arr_rings = _extract_geo_rings(g)
                rings_per_feat.append(
                    [
                        [(float(p[0]), float(p[1])) for p in r[:, :2]]
                        for r in arr_rings
                        if r.ndim == 2 and r.shape[0] >= 3 and r.shape[1] >= 2
                    ]
                )
            vals_arr = [float(v) for v in np.asarray(values, dtype=np.float64).ravel()]
            cvals_arr = (
                [float(v) for v in np.asarray(color_values, dtype=np.float64).ravel()]
                if color_values is not None
                else None
            )
            lbls_arr = (
                [str(s) for s in labels]
                if isinstance(labels, Sequence) and not isinstance(labels, str)
                else None
            )
            res = dict(
                self._handle.add_rings_cartogram(
                    self._id,
                    rings_per_feat,
                    vals_arr,
                    color_values=cvals_arr,
                    labels=lbls_arr,
                    **common_kw,
                )
            )

        mappable = Mappable(cmap_name, float(res["vmin"]), float(res["vmax"]), self._id)
        self._last_mappable = mappable
        res["mappable"] = mappable
        if colorbar:
            cb_kw = dict(colorbar_kw) if colorbar_kw is not None else {}
            if label is not None and "label" not in cb_kw:
                cb_kw["label"] = label
            if isinstance(colorbar, str) and "loc" not in cb_kw:
                cb_kw["loc"] = colorbar
            self.colorbar(mappable, **cb_kw)
        return res
